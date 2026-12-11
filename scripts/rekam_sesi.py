#!/usr/bin/env python3
"""Rekam satu sesi video dataset evaluasi (bahan Tabel 3.2).

Jalankan DI PI, dari akar repo:

    .venv/bin/python scripts/rekam_sesi.py --kode S1 --detik 180

Hasil:
    data/video/S1.mp4     rekaman 640x480, laju bingkai tetap
    (ringkasan fps/frame/durasi dicetak di akhir; bisa juga dibaca ulang
     oleh scripts/hitung_dataset.py)

Layanan robot sebaiknya dihentikan dulu supaya kamera tidak dipakai
bersamaan:

    sudo systemctl stop human-tracking-robot

Tekan Ctrl+C untuk berhenti lebih awal; berkas tetap diselesaikan.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def open_camera(device: int, width: int, height: int, fps: float) -> cv2.VideoCapture:
    """Buka kamera dengan setelan yang sama seperti layanan robot (MJPG/V4L2)."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        return cap
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kode", required=True, help="kode sesi, mis. S1")
    ap.add_argument("--detik", type=float, default=180.0, help="lama rekaman (detik)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--lebar", type=int, default=640)
    ap.add_argument("--tinggi", type=int, default=480)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--out", default=str(ROOT / "data" / "video"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.kode}.mp4"

    cap = open_camera(args.device, args.lebar, args.tinggi, args.fps)
    if not cap.isOpened():
        print(f"kamera /dev/video{args.device} tidak bisa dibuka")
        return 1

    # cap.set(CAP_PROP_FPS) hanya permintaan; webcam MJPG sering mengabaikannya
    # dan mengirim lebih cepat. Kalau penulis memakai 15 fps sementara kamera
    # memberi 22 fps, durasi berkas jadi 260 s untuk rekaman 180 s dan video
    # diputar lambat. Ukur laju nyata dulu, lalu pakai angka itu.
    probe_frames = 0
    probe_start = time.time()
    while time.time() - probe_start < 1.0:
        ok, _ = cap.read()
        if ok:
            probe_frames += 1
    probe_elapsed = time.time() - probe_start
    real_fps = probe_frames / probe_elapsed if probe_elapsed > 0 else args.fps
    real_fps = max(1.0, real_fps)
    print(f"laju kamera terukur: {real_fps:.1f} fps (diminta {args.fps:g})")

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             real_fps, (args.lebar, args.tinggi))
    if not writer.isOpened():
        print("gagal membuka penulis video:", path)
        cap.release()
        return 1

    print(f"merekam {args.kode} -> {path} "
          f"({args.lebar}x{args.tinggi}, {real_fps:.1f} fps nyata, {args.detik:g} s)")
    print("Ctrl+C untuk berhenti lebih awal")

    frames = 0
    t0 = time.time()
    try:
        while time.time() - t0 < args.detik:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            if frame.shape[1] != args.lebar or frame.shape[0] != args.tinggi:
                frame = cv2.resize(frame, (args.lebar, args.tinggi))
            writer.write(frame)
            frames += 1
            if frames % int(args.fps * 10) == 0:
                print(f"  {frames} frame  ({time.time() - t0:.0f} s)")
    except KeyboardInterrupt:
        print("\ndihentikan pengguna")
    finally:
        writer.release()
        cap.release()

    durasi = frames / real_fps if real_fps else 0.0
    print(f"selesai: {frames} frame, {durasi:.1f} s, berkas {path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
