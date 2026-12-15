#!/usr/bin/env python3
"""Pra-anotasi kotak person memakai detektor AI (bahan awal Tabel 4.3).

Menjalankan detektor pada `data/frame/<sesi>/*.jpg` lalu menulis anotasi YOLO
ke `data/label/<sesi>/<nama>.txt`. Ini HANYA titik awal: setiap kotak wajib
diperiksa manusia sebelum `eval_deteksi.py` dipakai, karena ground truth yang
berasal dari model yang sedang diuji membuat precision dan recall mengukur
kesepakatan model dengan dirinya sendiri.

Kotak yang perlu dicurigai saat memeriksa:
- satu orang terdeteksi dua kali (kotak tumpang tindih) -> hapus salah satu
- dua orang tetapi hanya satu terdeteksi (khas S5) -> tambahkan manual
- orang terpotong tepi frame tidak terdeteksi -> tambahkan manual
- kotak terlalu pendek (di bawah tinggi minimum) memang dibuang model

Pakai DI PI:

    .venv/bin/python scripts/pra_anotasi.py --kode S1
    .venv/bin/python scripts/pra_anotasi.py --kode S1 S2 S3 S4 S5 --timpa

Tanpa `--timpa`, berkas .txt yang sudah ada tidak ditimpa supaya koreksi
manual tidak hilang saat skrip dijalankan ulang.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.detector import (  # noqa: E402
    YoloV8Detector,
    apply_thread_limit,
    load_model_net,
)


def anotasi_satu_sesi(detector: YoloV8Detector, kode: str, frame_dir: Path,
                      label_dir: Path, timpa: bool) -> tuple[int, int, int, int]:
    """Tulis anotasi satu sesi; kembalikan (gambar, kotak, kosong, dilewati)."""
    label_dir.mkdir(parents=True, exist_ok=True)
    gambar = kotak = kosong = dilewati = 0
    for path in sorted(frame_dir.glob("*.jpg")) + sorted(frame_dir.glob("*.png")):
        tujuan = label_dir / (path.stem + ".txt")
        gambar += 1
        if tujuan.exists() and not timpa:
            dilewati += 1
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"  !! tidak terbaca: {path.name}")
            continue
        h, w = frame.shape[:2]
        dets = detector.detect(frame)
        baris = []
        for d in dets:
            cx = (d.x + d.w / 2.0) / w
            cy = (d.y + d.h / 2.0) / h
            baris.append(f"0 {cx:.6f} {cy:.6f} {d.w / w:.6f} {d.h / h:.6f}")
        tujuan.write_text("\n".join(baris) + ("\n" if baris else ""))
        kotak += len(baris)
        if not baris:
            kosong += 1
        if gambar % 20 == 0:
            print(f"  {kode}: {gambar} frame, {kotak} kotak", flush=True)
    return gambar, kotak, kosong, dilewati


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pra-anotasi YOLO dari detektor AI")
    ap.add_argument("--kode", nargs="+", required=True, help="sesi, mis. S1 S2")
    ap.add_argument("--frame", default=str(ROOT / "data" / "frame"))
    ap.add_argument("--label", default=str(ROOT / "data" / "label"))
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--timpa", action="store_true",
                    help="timpa .txt yang sudah dikoreksi manual")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    threads = apply_thread_limit(config.detection)
    net = load_model_net(config.detection.model_path)
    detector = YoloV8Detector(
        net,
        (config.detection.input_width, config.detection.input_height),
        config.detection,
    )
    print(f"model {config.detection.model_path} "
          f"({config.detection.input_width}px), {threads} thread")

    total_gambar = total_kotak = total_kosong = total_lewat = 0
    for kode in args.kode:
        frame_dir = Path(args.frame) / kode
        if not frame_dir.is_dir():
            print(f"{kode}: direktori frame tidak ada ({frame_dir}), dilewati")
            continue
        n = len(list(frame_dir.glob('*.jpg'))) + len(list(frame_dir.glob('*.png')))
        print(f"{kode}: {n} frame -> {Path(args.label) / kode}")
        g, k, ko, l = anotasi_satu_sesi(detector, kode, frame_dir,
                                        Path(args.label) / kode, args.timpa)
        print(f"  {kode}: {g} frame, {k} kotak, {ko} frame tanpa kotak, "
              f"{l} dilewati (sudah ada)")
        total_gambar += g
        total_kotak += k
        total_kosong += ko
        total_lewat += l

    print(f"total: {total_gambar} frame, {total_kotak} kotak, "
          f"{total_kosong} tanpa kotak, {total_lewat} dilewati")
    if total_kosong:
        print("!! ada frame tanpa kotak: periksa apakah memang tidak ada orang, "
              "atau model melewatkannya (tambahkan kotak manual)")
    print("Ingat: ini pra-anotasi, bukan ground truth. Periksa setiap kotak "
          "sebelum eval_deteksi.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
