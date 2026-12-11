#!/usr/bin/env python3
"""Ambil frame berinterval dari video sesi untuk dianotasi manual.

    .venv/bin/python scripts/ambil_frame_anotasi.py --kode S1 --interval 15

Mengambil 1 frame tiap 15 frame (pada 15 fps berarti 1 frame per detik) dari
data/video/S1.mp4 dan menyimpannya sebagai data/frame/S1/000123.png, dengan
nomor mengikuti nomor frame aslinya. Nama berkas inilah yang dipakai sebagai
nama berkas anotasi (data/label/S1/000123.txt), sehingga frame dan anotasi
selalu bisa dipasangkan kembali.

Alat anotasi yang bisa dipakai: labelImg (format YOLO), CVAT, atau Roboflow.
Yang penting hasilnya berupa .txt dengan format
`kelas x_tengah y_tengah lebar tinggi` bernilai 0..1.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kode", required=True)
    ap.add_argument("--interval", type=int, default=15,
                    help="ambil 1 frame tiap N frame")
    ap.add_argument("--video", default=str(ROOT / "data" / "video"))
    ap.add_argument("--out", default=str(ROOT / "data" / "frame"))
    args = ap.parse_args()

    src = Path(args.video) / f"{args.kode}.mp4"
    if not src.exists():
        print("tidak ada:", src)
        return 1
    dst = Path(args.out) / args.kode
    dst.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    n = 0
    simpan = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % args.interval == 0:
            cv2.imwrite(str(dst / f"{n:06d}.png"), frame)
            simpan += 1
        n += 1
    cap.release()
    print(f"{args.kode}: {simpan} frame dari {n} frame -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
