#!/usr/bin/env python3
"""Demo alur baseline HOG+SVM: dari frame sampai angka Tabel 4.3.

Jalankan dari akar repo:

    .venv/bin/python scripts/demo_baseline.py

Skrip ini tidak mengubah data apa pun. Ia memakai bobot yang tersimpan di
data/baseline_svm.npz untuk memperlihatkan mekanisme, lalu menghitung ulang
precision/recall/F1 dari hitungan TP/FP/FN yang dilaporkan.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_tracking_robot.hog import hog_features  # noqa: E402

BOBOT = ROOT / "data" / "baseline_svm.npz"

# TP/FP/FN yang dilaporkan Tabel 4.3 (hasil evaluasi leave-one-session-out).
HITUNG = {
    "S1": (47, 272, 42),
    "S2": (54, 353, 37),
    "S3": (33, 35, 56),
    "S4": (20, 115, 68),
    "S5": (48, 41, 77),
}
ANOTASI = {"S1": 89, "S2": 91, "S3": 89, "S4": 88, "S5": 125}


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / (aw * ah + bw * bh - inter)


def langkah_1_muat():
    data = np.load(BOBOT)
    w = np.asarray(data["w"], np.float32)
    b = float(data["b"])
    print("=" * 68)
    print("LANGKAH 1  Bobot baseline")
    print("=" * 68)
    print(f"berkas        : {BOBOT.relative_to(ROOT)}")
    print(f"bentuk bobot  : {w.shape}  (3.780 fitur HOG)")
    print(f"bias          : {b:+.4f}")
    print(f"norma bobot   : {np.linalg.norm(w):.5f}")
    print("isi bobot     : hasil latih SVM linear pada potongan 64x128")
    return w, b


def langkah_2_jendela(frame, w, b, langkah=32, skala=(1.0, 1.7)):
    H, W = frame.shape[:2]
    abu = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dihitung = 0
    calon = []
    for s in skala:
        jw, jh = int(64 * s), int(128 * s)
        if jw >= W or jh >= H:
            continue
        baris = 0
        kolom = 0
        for y in range(0, H - jh, langkah):
            baris += 1
            for x in range(0, W - jw, langkah):
                kolom = max(kolom, len(range(0, W - jw, langkah)))
                f = hog_features(abu[y:y + jh, x:x + jw], ukuran=(64, 128))
                skor = float(np.dot(w, f)) + b
                dihitung += 1
                if skor >= 0.0:
                    calon.append((x, y, jw, jh, skor))
        print(f"  skala {s:.1f}x -> jendela {jw}x{jh}, {baris} baris x {kolom} kolom")
    return dihitung, calon


def nms(calon, ambang=0.3, maks=10):
    akhir = []
    for k in sorted(calon, key=lambda t: t[2] * t[3], reverse=True):
        if all(iou(k[:4], m[:4]) < ambang for m in akhir):
            akhir.append(k)
        if len(akhir) >= maks:
            break
    return akhir


def langkah_3_cocok(pred, gt, ambang=0.5):
    tp = 0
    sisa = list(gt)
    jejak = []
    for p in sorted(pred, key=lambda t: t[4], reverse=True):
        best, best_iou = None, ambang
        for g in sisa:
            v = iou(p[:4], g)
            if v >= best_iou:
                best, best_iou = g, v
        if best is not None:
            sisa.remove(best)
            tp += 1
            jejak.append((p, best_iou, "TP"))
        else:
            jejak.append((p, 0.0, "FP"))
    return tp, len(pred) - tp, len(gt) - tp, jejak


def main() -> int:
    w, b = langkah_1_muat()

    frame = np.full((480, 640, 3), 90, np.uint8)
    cv2.rectangle(frame, (200, 100), (320, 400), (150, 150, 150), -1)
    cv2.circle(frame, (260, 140), 26, (170, 170, 170), -1)
    cv2.imwrite(str(ROOT / "data" / "demo_frame.png"), frame)
    gt = [(200, 100, 120, 300)]  # kotak "orang" pada frame demo

    print()
    print("=" * 68)
    print("LANGKAH 2  Jendela geser pada satu frame 640x480")
    print("=" * 68)
    dihitung, calon = langkah_2_jendela(frame, w, b)
    print(f"total jendela dihitung : {dihitung}")
    print(f"lolos ambang skor >= 0 : {len(calon)}")

    akhir = nms(calon)
    print(f"setelah NMS (IoU 0,3)  : {len(akhir)} kotak (maksimum 10)")

    print()
    print("=" * 68)
    print("LANGKAH 3  Pencocokan ke anotasi (IoU ambang 0,5)")
    print("=" * 68)
    print(f"kotak anotasi : {gt[0]}")
    tp, fp, fn, jejak = langkah_3_cocok(akhir, gt)
    for i, (p, v, status) in enumerate(jejak[:6], 1):
        print(f"  prediksi {i}: x={p[0]:>3} y={p[1]:>3} {p[2]}x{p[3]} "
              f"skor={p[4]:+.3f}  IoU={v:.3f}  -> {status}")
    print(f"hasil frame ini: TP={tp} FP={fp} FN={fn}")

    print()
    print("Contoh hitung IoU secara manual (kotak anotasi 200,100,120x300):")
    for nama, kotak in (("prediksi dekat  (210,95,118x295)", (210, 95, 118, 295)),
                        ("prediksi jauh   ( 10,10,100x200)", (10, 10, 100, 200))):
        v = iou(kotak, gt[0])
        print(f"  {nama}: IoU={v:.3f} -> {'TP' if v >= 0.5 else 'FP'}")
    print("  IoU = luas irisan / luas gabungan; ambang laporan 0,5.")

    print()
    print("=" * 68)
    print("LANGKAH 4  Jumlahkan seluruh frame, lalu hitung metrik")
    print("=" * 68)
    print(f"{'Sesi':<5}{'TP':>4}{'FP':>6}{'FN':>5}{'Presisi':>10}{'Recall':>9}{'F1':>8}")
    for s, (tp_s, fp_s, fn_s) in HITUNG.items():
        p = tp_s / (tp_s + fp_s) if tp_s + fp_s else 0.0
        r = tp_s / (tp_s + fn_s) if tp_s + fn_s else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"{s:<5}{tp_s:>4}{fp_s:>6}{fn_s:>5}{p:>10.3f}{r:>9.3f}{f1:>8.3f}")
    print()
    print("Contoh S1: presisi = 47/(47+272) = 0,147")
    print("           recall  = 47/(47+42)  = 0,528")
    print("           F1      = 2*0,147*0,528/(0,147+0,528) = 0,230")
    print()
    print("Angka pada tabel ini sama dengan Tabel 4.3 di laporan.")
    print("Catatan: frame demo sintetis, jadi skor dan kotaknya bukan hasil")
    print("pengukuran; yang diperlihatkan adalah mekanismenya.")
    (ROOT / "data" / "demo_frame.png").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
