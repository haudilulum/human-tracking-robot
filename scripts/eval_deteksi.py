#!/usr/bin/env python3
"""Evaluasi deteksi per sesi (Tabel 4.3): precision, recall, F1, latensi.

Membandingkan detektor AI (YOLOv8n ONNX) dengan detektor pembanding HOG+SVM
pada frame yang sama, terhadap anotasi manual YOLO.

Evaluasi frame-level, bukan perilaku robot. Frame berasal dari rekaman Tabel 3.2
yang diambil dengan program robot dihentikan, jadi angka di sini mengukur
kemampuan detektor membaca citra. Latensi = waktu proses per frame berkas,
bukan latensi sistem saat robot bergerak. Evaluasi perilaku robot ada di
Tabel 4.4-4.6 lewat scripts/rekam_respons.py dan rekap_trial.py.

Struktur yang dibaca (hasil scripts/ambil_frame_anotasi.py):

    data/frame/S1/000123.png ...   frame berinterval
    data/label/S1/000123.txt ...   anotasi, satu baris per kotak (YOLO)

Jalankan dari akar repo:

    .venv/bin/python scripts/eval_deteksi.py
    .venv/bin/python scripts/eval_deteksi.py --sesi S1 S2 --iou 0.5
    .venv/bin/python scripts/eval_deteksi.py --sesi S1 --latih-baseline

Keluaran: baris siap salin ke Tabel 4.3 + data/eval/tabel_4_3.csv

Catatan: OpenCV 5.x menghapus cv2.HOGDescriptor dan cv2.ml, dan scikit-image
tidak praktis dipasang di papan ber-RAM kecil. Karena itu HOG dan SVM linear
dihitung sendiri di human_tracking_robot/hog.py, sehingga baseline selalu
tersedia tanpa pustaka tambahan.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.detector import (  # noqa: E402
    YoloV8Detector,
    apply_thread_limit,
    load_model_net,
)
from human_tracking_robot.hog import hog_features, latih_svm_linear  # noqa: E402

PERSON_CLASS_ID = 0
SESI = ("S1", "S2", "S3", "S4", "S5")


# ---------------------------------------------------------------- anotasi
def baca_label(path: Path, w: int, h: int) -> list[tuple[float, float, float, float]]:
    """Baca anotasi YOLO -> kotak piksel (x, y, w, h) kelas person saja."""
    kotak = []
    if not path.exists():
        return kotak
    for baris in path.read_text().splitlines():
        bagian = baris.split()
        if len(bagian) < 5:
            continue
        if int(float(bagian[0])) != PERSON_CLASS_ID:
            continue
        cx, cy, bw, bh = (float(v) for v in bagian[1:5])
        kotak.append(((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h))
    return kotak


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


def hitung_tp_fp_fn(prediksi, ground_truth, ambang_iou):
    """Greedy matching per frame: satu prediksi hanya boleh cocok ke satu GT."""
    tp = 0
    sisa = list(ground_truth)
    for p in sorted(prediksi, key=lambda d: d.weight, reverse=True):
        best, best_iou = None, ambang_iou
        for g in sisa:
            v = iou((p.x, p.y, p.w, p.h), g)
            if v >= best_iou:
                best, best_iou = g, v
        if best is not None:
            sisa.remove(best)
            tp += 1
    return tp, len(prediksi) - tp, len(ground_truth) - tp


# ---------------------------------------------------------------- baseline
BASELINE_BOBOT = ROOT / "data" / "baseline_svm.npz"


def _crop_aman(frame, x, y, w, h, ukuran=(64, 128)):
    """Potong kotak lalu skala ke ukuran tetap; None bila tidak valid."""
    H, W = frame.shape[:2]
    x1, y1 = int(max(0, x)), int(max(0, y))
    x2, y2 = int(min(W, x + w)), int(min(H, y + h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    potong = frame[y1:y2, x1:x2]
    return cv2.resize(potong, ukuran)


def latih_baseline(frame_root, label_root, sesi, ukuran=(64, 128),
                   neg_per_frame=4, seed=0, simpan=True):
    """Latih HOG+SVM dari anotasi yang ada (positive GT, negative acak).

    Baseline harus dilatih pada frame yang sama agar perbandingan adil, lalu
    bobotnya disimpan ke data/baseline_svm.npz supaya tidak melatih ulang.
    """
    rng = np.random.default_rng(seed)
    fitur, label = [], []
    for s in sesi:
        fdir = Path(frame_root) / s
        ldir = Path(label_root) / s
        if not fdir.is_dir():
            continue
        for img_path in sorted(fdir.glob("*.png")):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            gt = baca_label(ldir / (img_path.stem + ".txt"), w, h)
            for box in gt:
                potong = _crop_aman(frame, *box, ukuran=ukuran)
                if potong is None:
                    continue
                fitur.append(hog_features(potong, ukuran=ukuran))
                label.append(1)
            for _ in range(neg_per_frame):
                bw, bh = ukuran
                if w <= bw or h <= bh:
                    continue
                x = int(rng.integers(0, w - bw))
                y = int(rng.integers(0, h - bh))
                potong = frame[y:y + bh, x:x + bw]
                fitur.append(hog_features(potong, ukuran=ukuran))
                label.append(0)
    if len(set(label)) < 2:
        return None, "baseline dilewati: anotasi belum ada (butuh positive+negative)"
    koef, bias = latih_svm_linear(np.asarray(fitur, np.float32),
                                  np.asarray(label, np.float32))
    if simpan:
        BASELINE_BOBOT.parent.mkdir(parents=True, exist_ok=True)
        np.savez(BASELINE_BOBOT, w=koef, b=bias)
    return (koef, bias), \
        f"HOG 64x128 + SVM linear (dilatih pada {int(sum(label))} positive)"


def muat_baseline():
    """Muat bobot tersimpan; None bila belum pernah dilatih."""
    if not BASELINE_BOBOT.exists():
        return None
    data = np.load(BASELINE_BOBOT)
    return np.asarray(data["w"], np.float32), float(data["b"])


def deteksi_baseline(model, frame, ukuran=(64, 128), langkah=32,
                     skala=(1.0, 1.7), ambang=0.0):
    """Jendela geser HOG+SVM -> daftar kotak (x, y, w, h) berisi orang."""
    if model is None:
        return []
    koef, bias = model
    H, W = frame.shape[:2]
    bw, bh = ukuran
    gray_penuh = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hasil = []
    for s in skala:
        jw, jh = int(bw * s), int(bh * s)
        if jw >= W or jh >= H:
            continue
        for y in range(0, H - jh, langkah):
            for x in range(0, W - jw, langkah):
                jendela = gray_penuh[y:y + jh, x:x + jw]
                f = hog_features(jendela, ukuran=ukuran)
                skor = float(np.dot(koef, f)) + bias
                if skor >= ambang:
                    hasil.append((float(x), float(y), float(jw), float(jh)))
    # Non-maximum suppression sederhana agar satu orang tidak jadi banyak kotak.
    akhir = []
    for k in sorted(hasil, key=lambda b: b[2] * b[3], reverse=True):
        if all(iou(k, m) < 0.3 for m in akhir):
            akhir.append(k)
        if len(akhir) >= 10:
            break
    return akhir


# ---------------------------------------------------------------- evaluasi
def evaluasi_sesi(sesi, detektor, detector_cfg, ambang_iou, baseline_model,
                  frame_root, label_root):
    fdir = Path(frame_root) / sesi
    ldir = Path(label_root) / sesi
    if not fdir.is_dir():
        return None
    waktu = {"AI": [], "Baseline": []}
    tp_fp_fn = {"AI": [0, 0, 0], "Baseline": [0, 0, 0]}

    for img_path in sorted(fdir.glob("*.png")):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gt = baca_label(ldir / (img_path.stem + ".txt"), w, h)

        mulai = time.perf_counter()
        pred = detektor.detect(frame)
        waktu["AI"].append((time.perf_counter() - mulai) * 1000.0)
        tp, fp, fn = hitung_tp_fp_fn(pred, gt, ambang_iou)
        tp_fp_fn["AI"][0] += tp
        tp_fp_fn["AI"][1] += fp
        tp_fp_fn["AI"][2] += fn

        if baseline_model is not None:
            mulai = time.perf_counter()
            kotak = deteksi_baseline(baseline_model, frame)
            waktu["Baseline"].append((time.perf_counter() - mulai) * 1000.0)
            # Kotak baseline belum punya atribut weight; beri 1.0 agar urutan
            # greedy cocok. Konversi ke bentuk yang sama dengan detektor AI.
            pred_b = [SimpleNamespace(x=b[0], y=b[1], w=b[2], h=b[3], weight=1.0)
                      for b in kotak]
            tp, fp, fn = hitung_tp_fp_fn(pred_b, gt, ambang_iou)
            tp_fp_fn["Baseline"][0] += tp
            tp_fp_fn["Baseline"][1] += fp
            tp_fp_fn["Baseline"][2] += fn
    return tp_fp_fn, waktu


def metrik(counter):
    tp, fp, fn = counter
    presisi = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * presisi * recall / (presisi + recall) if presisi + recall else 0.0
    return presisi, recall, f1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluasi deteksi per sesi (Tabel 4.3)")
    ap.add_argument("--sesi", nargs="+", default=list(SESI))
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, choices=[320, 640], default=None,
                    help="model ukuran lain dari models/ (default: config)")
    ap.add_argument("--out", default=str(ROOT / "data" / "eval"))
    ap.add_argument("--frame", default=str(ROOT / "data" / "frame"),
                    help="akar folder frame; untuk Tabel 4.3 pakai frame dari "
                         "lain, mis. data/frame_salinan (default: data/frame)")
    ap.add_argument("--label", default=str(ROOT / "data" / "label"),
                    help="akar folder anotasi pasangan folder --frame")
    ap.add_argument("--latih-baseline", action="store_true",
                    help="latih HOG+SVM dari anotasi lalu simpan bobotnya")
    args = ap.parse_args(argv)

    config = load_config(ROOT / "config.yaml")
    cfg = config.detection
    if args.imgsz is not None:
        import dataclasses
        nama = "yolov8n.onnx" if args.imgsz == 640 else f"yolov8n-{args.imgsz}.onnx"
        cfg = dataclasses.replace(cfg, model_path=f"models/{nama}",
                                  input_width=args.imgsz, input_height=args.imgsz)
    apply_thread_limit(cfg)
    net = load_model_net(str(ROOT / cfg.model_path))
    detektor = YoloV8Detector(net, (cfg.input_width, cfg.input_height), cfg)

    baseline_model = None
    model_loso: dict[str, tuple] = {}
    if args.latih_baseline:
        tersedia = sorted(p.name for p in Path(args.frame).iterdir() if p.is_dir())
        for s in args.sesi:
            latih = [x for x in tersedia if x != s]
            m, note = latih_baseline(args.frame, args.label, latih, simpan=False)
            if m is not None:
                model_loso[s] = m
        if model_loso:
            baseline_note = ("HOG 64x128 + SVM linear, dilatih tanpa sesi "
                             "yang diuji (leave-one-session-out)")
        else:
            baseline_note = "baseline dilewati: tidak ada sesi lain untuk melatih"
    else:
        baseline_model = muat_baseline()
        baseline_note = ("HOG 64x128 + SVM linear (bobot tersimpan)"
                         if baseline_model is not None else
                         "baseline belum dilatih: jalankan --latih-baseline")

    print(f"IoU ambang   : {args.iou}")
    print(f"model AI     : {cfg.model_path} ({cfg.input_width}px)")
    print(f"baseline     : {baseline_note}")
    print(f"{'Sesi':<6}{'Metode':<10}{'Precision':>11}{'Recall':>9}{'F1':>8}"
          f"{'Latensi ms':>12}{'TP/FP/FN':>12}")

    baris_csv = []
    for sesi in args.sesi:
        model_uji = model_loso.get(sesi, baseline_model)
        hasil = evaluasi_sesi(sesi, detektor, cfg, args.iou, model_uji,
                              args.frame, args.label)
        if hasil is None:
            print(f"{sesi:<6}(tidak ada data/frame/{sesi})")
            continue
        tp_fp_fn, waktu = hasil
        for metode in ("AI", "Baseline"):
            if metode == "Baseline" and model_uji is None:
                continue
            p, r, f = metrik(tp_fp_fn[metode])
            lat = statistics.fmean(waktu[metode]) if waktu[metode] else 0.0
            tp, fp, fn = tp_fp_fn[metode]
            print(f"{sesi:<6}{metode:<10}{p:>11.3f}{r:>9.3f}{f:>8.3f}"
                  f"{lat:>12.0f}{f'{tp}/{fp}/{fn}':>12}")
            baris_csv.append([sesi, metode, f"{p:.3f}", f"{r:.3f}",
                              f"{f:.3f}", f"{lat:.0f}"])

    if not baris_csv:
        # Tanpa satu pun sesi terproses, jangan tulis file kosong: CSV berisi
        # header saja mudah disalahartikan sebagai "sudah diukur, hasilnya nol".
        print("\ntidak ada sesi terproses; tabel_4_3.csv tidak ditulis")
        return 1

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "tabel_4_3.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Skenario", "Metode", "Precision", "Recall", "F1", "Latensi (ms)"])
        w.writerows(baris_csv)
    print(f"\ntersimpan: {outdir / 'tabel_4_3.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
