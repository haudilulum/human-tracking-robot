#!/usr/bin/env python3
"""Hitung durasi, jumlah frame, dan jumlah anotasi tiap sesi (Tabel 3.2).

Jalankan dari akar repo, di mana pun (Pi atau laptop):

    .venv/bin/python scripts/hitung_dataset.py

Struktur yang dibaca:

    data/video/S1.mp4 ... S5.mp4      rekaman mentah per sesi
    data/label/S1/*.txt ... S5/*.txt  anotasi YOLO, satu berkas per frame

Satu baris anotasi YOLO = satu kotak pembatas, jadi "jumlah anotasi" dihitung
dari total baris seluruh berkas .txt pada sesi tersebut, bukan dari jumlah
berkas. Keluarannya langsung berupa baris tabel siap disalin ke laporan.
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


def hitung_anotasi(label_dir: Path) -> tuple[int, int]:
    """Kembalikan (jumlah berkas beranotasi, jumlah kotak)."""
    berkas = 0
    kotak = 0
    if not label_dir.is_dir():
        return 0, 0
    for txt in sorted(label_dir.glob("*.txt")):
        baris = [ln.strip() for ln in txt.read_text().splitlines() if ln.strip()]
        if baris:
            berkas += 1
            kotak += len(baris)
    return berkas, kotak


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "data" / "video"))
    ap.add_argument("--label", default=str(ROOT / "data" / "label"))
    args = ap.parse_args()

    vdir = Path(args.video)
    ldir = Path(args.label)
    videos = sorted(vdir.glob("*.mp4"))
    if not videos:
        print(f"tidak ada berkas .mp4 di {vdir}")
        return 1

    print(f"{'Sesi':<6}{'Durasi':>9}{'Frame':>9}{'Anotasi':>10}{'Frame teranotasi':>19}")
    total_f = total_a = 0
    for v in videos:
        kode = v.stem
        durasi, frame, fps = video_stats(v)
        n_berkas, n_kotak = hitung_anotasi(ldir / kode)
        total_f += frame
        total_a += n_kotak
        print(f"{kode:<6}{durasi:>7.0f} s{frame:>9}{n_kotak:>10}{n_berkas:>19}"
              f"   (fps {fps:.1f})")
    print(f"{'total':<6}{'':>9}{total_f:>9}{total_a:>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
