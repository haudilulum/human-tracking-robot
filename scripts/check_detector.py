#!/usr/bin/env python3
"""Diagnosa deteksi: apakah model benar-benar melihat orang?

Skrip ini memisahkan tiga hal yang sering tertukar saat deteksi kosong:
kamera, model, dan ambang. Ia membuka kamera dengan setelan yang sama
seperti aplikasi (V4L2 + MJPG), menjalankan detektor dengan ambang sangat
rendah (0.01), lalu mencetak skor orang tertinggi yang ditemukan.

Pemakaian di Raspberry Pi:
    python3 scripts/check_detector.py --config config.yaml
    python3 scripts/check_detector.py --config config.yaml --image foto.jpg

Hasil berupa ringkasan di terminal plus gambar beranotasi di
/tmp/detect_check.jpg supaya bisa diperiksa langsung.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.detector import YoloV8Detector, load_model_net  # noqa: E402


def open_camera(cfg) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cfg.camera.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(cfg.camera.device)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.capture_height)
        cap.set(cv2.CAP_PROP_FPS, cfg.camera.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def grab_frame(cap: cv2.VideoCapture, tries: int = 20):
    """Ambil frame terakhir; buang beberapa frame awal agar eksposur stabil."""
    frame = None
    for _ in range(tries):
        ok, f = cap.read()
        if ok:
            frame = f
        time.sleep(0.05)
    return frame


def annotate(frame: np.ndarray, dets) -> np.ndarray:
    out = frame.copy()
    for det in dets:
        p1 = (int(det.x), int(det.y))
        p2 = (int(det.x + det.w), int(det.y + det.h))
        cv2.rectangle(out, p1, p2, (0, 255, 0), 2)
        cv2.putText(out, f"{det.weight:.2f}", (p1[0], max(p1[1] - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image", help="uji dengan file gambar, bukan kamera")
    parser.add_argument("--out", default="/tmp/detect_check.jpg")
    args = parser.parse_args()

    cfg = load_config(args.config)
    det_cfg = cfg.detection

    model = Path(det_cfg.model_path)
    if not model.is_absolute():
        model = ROOT / model
    print(f"model          : {model}")
    print(f"model ada      : {model.exists()}"
          + (f" ({model.stat().st_size / 1e6:.1f} MB)" if model.exists() else ""))
    if not model.exists():
        print("-> unduh dulu: python3 scripts/download_model.py")
        return 2

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"gagal membaca gambar: {args.image}")
            return 2
        print(f"gambar         : {args.image} {frame.shape[1]}x{frame.shape[0]}")
    else:
        cap = open_camera(cfg)
        print(f"kamera dibuka  : {cap.isOpened()}")
        if not cap.isOpened():
            return 2
        frame = grab_frame(cap)
        cap.release()
        if frame is None:
            print("kamera terbuka tetapi tidak menghasilkan frame")
            return 2
        print(f"frame kamera   : {frame.shape[1]}x{frame.shape[0]}")

    frame = cv2.resize(frame, (cfg.camera.process_width, cfg.camera.process_height))
    print(f"frame proses   : {frame.shape[1]}x{frame.shape[0]} "
          f"| rata-rata piksel: {frame.mean():.1f}")

    net = load_model_net(str(model))
    detector = YoloV8Detector(net, (det_cfg.input_width, det_cfg.input_height), det_cfg)

    started = time.monotonic()
    normal = detector.detect(frame)
    elapsed = (time.monotonic() - started) * 1000.0
    print(f"inferensi      : {elapsed:.0f} ms")

    # Ulangi dengan ambang sangat rendah untuk melihat skor mentah.
    loose_cfg = dataclasses.replace(det_cfg, confidence=0.01, min_height_px=0)
    loose = YoloV8Detector(net, (det_cfg.input_width, det_cfg.input_height), loose_cfg)
    candidates = loose.detect(frame)

    print(f"deteksi (conf {det_cfg.confidence}) : {len(normal)} orang")
    for det in normal:
        print(f"   x={det.x:.0f} y={det.y:.0f} w={det.w:.0f} h={det.h:.0f} "
              f"skor={det.weight:.3f}")
    print(f"kandidat (conf 0.01) : {len(candidates)}")
    for det in candidates[:5]:
        print(f"   skor={det.weight:.3f} h={det.h:.0f}px")

    cv2.imwrite(args.out, annotate(frame, candidates))
    print(f"gambar anotasi : {args.out}")

    if not candidates:
        print("\nTidak ada kandidat sama sekali -> model tidak mengenali isi frame.")
        print("Periksa: posisi kamera, pencahayaan, dan apakah model ONNX utuh.")
        return 1
    if not normal:
        print("\nAda kandidat tetapi di bawah ambang -> turunkan detection.confidence "
              "atau dekatkan target ke kamera.")
        return 1
    print("\nDeteksi berjalan normal.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
