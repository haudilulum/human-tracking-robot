#!/usr/bin/env python3
"""Ukur kecepatan deteksi di mesin ini (Pi/laptop) tanpa menjalankan robot.

Jalankan DI PI:

    cd /human-tracking-robot && export PYTHONPATH=src
    .venv/bin/python scripts/bench_detect.py

Contoh keluaran:

    model   : models/yolov8n-416.onnx (13.0 MB)
    input   : 416x416 | threads OpenCV: 3
    frame   : 480x360 (proses) dari kamera 640x480
    deteksi 1 : 1743 ms  orang=1
    ...
    rata-rata : 1751 ms  -> 0.57 deteksi/detik

Angka ini yang menentukan `control.target_timeout_s` dan pilihan ukuran model:
416 (~1,75 s) -> 2.5, 320 (~1,0 s) -> 1.5, 640 (~4,1 s) -> 6.0.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_tracking_robot.camera import CameraService  # noqa: E402
from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.detector import (  # noqa: E402
    YoloV8Detector,
    apply_thread_limit,
    load_model_net,
)


def synthetic_frame(width: int, height: int) -> np.ndarray:
    """Frame abu-abu berpola supaya biaya pra-proses mirip frame kamera asli."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    step = max(8, width // 20)
    for y in range(0, height, step):
        for x in range(0, width, step):
            if (x // step + y // step) % 2 == 0:
                frame[y:y + step, x:x + step] = 160
    return frame


def grab_frame(config, use_camera: bool) -> tuple[np.ndarray, str]:
    width = config.camera.process_width
    height = config.camera.process_height
    if not use_camera:
        return synthetic_frame(width, height), f"sintetis {width}x{height}"

    camera = CameraService(config, mock=False)
    camera.start()
    deadline = time.monotonic() + 5.0
    jpeg = None
    while time.monotonic() < deadline:
        # snapshot() mengembalikan JPEG siap kirim (bukan array BGR).
        jpeg, _ = camera.snapshot()
        if jpeg:
            break
        time.sleep(0.1)
    camera.stop()
    if not jpeg:
        raise SystemExit("Kamera tidak memberi frame dalam 5 s. "
                         "Pakai --synthetic untuk mengukur tanpa kamera.")
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise SystemExit("Frame kamera gagal didekode. Pakai --synthetic.")
    return frame, f"kamera {frame.shape[1]}x{frame.shape[0]}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark deteksi YOLOv8n ONNX")
    parser.add_argument("--frames", type=int, default=5, help="jumlah inferensi (default 5)")
    parser.add_argument("--synthetic", action="store_true",
                        help="pakai frame sintetis (tanpa kamera)")
    parser.add_argument("--threads", type=int, default=None,
                        help="paksa jumlah thread OpenCV (mis. 4/3/2/1)")
    args = parser.parse_args(argv)

    config = load_config(ROOT / "config.yaml")
    cfg = config.detection
    if args.threads is not None:
        cv2.setNumThreads(args.threads)
    threads = apply_thread_limit(cfg) if args.threads is None else cv2.getNumThreads()
    model = Path(cfg.model_path)

    net = load_model_net(str(model))
    detector = YoloV8Detector(net, (cfg.input_width, cfg.input_height), cfg)
    frame, source = grab_frame(config, use_camera=not args.synthetic)

    print(f"model   : {model} ({model.stat().st_size / 1e6:.1f} MB)")
    print(f"input   : {cfg.input_width}x{cfg.input_height} | threads OpenCV: {threads}")
    print(f"frame   : {source}")

    times = []
    for index in range(max(1, args.frames)):
        started = time.perf_counter()
        detections = detector.detect(frame)
        elapsed = (time.perf_counter() - started) * 1000.0
        times.append(elapsed)
        print(f"deteksi {index + 1} : {elapsed:.0f} ms  orang={len(detections)}")

    mean = sum(times) / len(times)
    print(f"\nrata-rata : {mean:.0f} ms  -> {1000.0 / mean:.2f} deteksi/detik")
    print(f"saran target_timeout_s: {max(1.5, round(mean / 1000.0 * 1.5, 1))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
