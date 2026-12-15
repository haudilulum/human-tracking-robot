#!/usr/bin/env python3
"""Hitung durasi, jumlah frame, dan jumlah anotasi tiap sesi (Tabel 3.2).

Jalankan dari akar repo, di mana pun (Pi atau laptop):

    .venv/bin/python scripts/hitung_dataset.py
    .venv/bin/python scripts/hitung_dataset.py --durasi-nyata 180

Struktur yang dibaca:

    data/video/S1.mp4 ... S5.mp4      rekaman mentah per sesi
    data/label/S1/*.txt ... S5/*.txt  anotasi YOLO, satu berkas per frame

Satu baris anotasi YOLO = satu kotak pembatas, jadi "jumlah anotasi" dihitung
dari total baris seluruh berkas .txt pada sesi tersebut, bukan dari jumlah
berkas. Keluarannya langsung berupa baris tabel siap disalin ke laporan.

--durasi-nyata dipakai untuk rekaman lama yang fps metadatanya salah: kamera
MJPG sering mengabaikan cap.set(CAP_PROP_FPS, 15), sehingga berkas 180 detik
tercatat 260 detik. Dengan menyebut durasi jam dinding sebenarnya, skrip
menghitung fps efektif = jumlah frame / durasi, dan durasi dilaporkan apa
adanya. Isi frame tidak berubah, jadi anotasi dan evaluasi tetap sah.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def video_stats(path: Path) -> tuple[float, int, float]:
    """Kembalikan (durasi_detik, jumlah_frame, fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"tidak bisa membuka {path}")
    frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    cap.release()
    durasi = frame / fps if fps else 0.0
    return durasi, frame, fps


def hitung_anotasi(label_dir: Path, frame_dir: Path | None = None) -> tuple[int, int, int]:
    """Kembalikan (berkas beranotasi, jumlah kotak, berkas yatim).

    Berkas yatim adalah .txt yang frame-nya sudah tidak ada, misalnya sisa
    ekstraksi dengan --interval berbeda. Berkas seperti itu tidak dihitung,
    karena kalau ikut dihitung jumlah anotasi pada Tabel 3.2 menjadi lebih
    besar daripada jumlah frame yang benar-benar dievaluasi.
    """
    berkas = 0
    kotak = 0
    yatim = 0
    if not label_dir.is_dir():
        return 0, 0, 0
    for txt in sorted(label_dir.glob("*.txt")):
        if frame_dir is not None and frame_dir.is_dir():
            ada = any((frame_dir / f"{txt.stem}{ext}").exists()
                      for ext in (".jpg", ".jpeg", ".png", ".bmp"))
            if not ada:
                yatim += 1
                continue
        baris = [ln.strip() for ln in txt.read_text().splitlines() if ln.strip()]
        if baris:
            berkas += 1
            kotak += len(baris)
    return berkas, kotak, yatim


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "data" / "video"))
    ap.add_argument("--label", default=str(ROOT / "data" / "label"))
    ap.add_argument("--frame", default=str(ROOT / "data" / "frame"),
                    help="dipakai untuk memastikan label punya frame pasangannya")
    ap.add_argument("--durasi-nyata", type=float, default=None,
                    help="durasi jam dinding rekaman (detik) untuk berkas "
                         "dengan fps metadata salah; mis. 180")
    args = ap.parse_args()

    vdir = Path(args.video)
    ldir = Path(args.label)
    fdir = Path(args.frame) if args.frame else None
    videos = sorted(vdir.glob("*.mp4"))
    if not videos:
        print(f"tidak ada berkas .mp4 di {vdir}")
        return 1

    print(f"{'Sesi':<6}{'Durasi':>9}{'Frame':>9}{'Anotasi':>10}"
          f"{'Frame teranotasi':>19}{'fps':>8}")
    total_f = total_a = 0
    for v in videos:
        kode = v.stem
        durasi, frame, fps = video_stats(v)
        if args.durasi_nyata:
            durasi = args.durasi_nyata
            fps = frame / durasi if durasi else 0.0
        n_berkas, n_kotak, n_yatim = hitung_anotasi(ldir / kode,
                                                   fdir / kode if fdir else None)
        total_f += frame
        total_a += n_kotak
        if n_yatim:
            print(f"  !! {kode}: {n_yatim} berkas label tanpa frame (dilewati; "
                  f"hapus atau ekstrak ulang framenya)")
        print(f"{kode:<6}{durasi:>7.0f} s{frame:>9}{n_kotak:>10}{n_berkas:>19}"
              f"{fps:>8.1f}")
    print(f"{'total':<6}{'':>9}{total_f:>9}{total_a:>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
