#!/usr/bin/env python3
"""Ukur latensi, FPS, CPU, dan RAM deteksi untuk Tabel 4.5 dan 4.6.

Dua tabel, dua pertanyaan:

    Tabel 4.5  perbandingan dua ukuran masukan model (320 vs 640) pada frame
               yang sama -> jalankan dua kali dengan --imgsz 320 lalu --imgsz 640
    Tabel 4.6  angka setelan aktif dari config.yaml -> jalankan tanpa --imgsz

Ukur di Pi dengan kamera sungguhan (tanpa --synthetic) supaya angka masuk akal
untuk laporan. --synthetic hanya untuk memeriksa skrip jalan.

Menjalankan detektor pada frame kamera (atau sintetis bila kamera tidak ada)
beberapa kali, lalu melaporkan rerata dan simpangan baku. Metrik CPU dan RAM
dibaca dari /proc (tanpa psutil) supaya jalan di Pi yang pasangannya minimal.

Jalankan dari akar repo:

    .venv/bin/python scripts/ukur_komputasi.py                # setelan aktif
    .venv/bin/python scripts/ukur_komputasi.py --frames 30
    .venv/bin/python scripts/ukur_komputasi.py --synthetic     # tanpa kamera

Untuk Tabel 4.5 (320 vs 640 piksel), model kedua ukuran harus ada di
models/ dan diukur bergantian:

    .venv/bin/python scripts/ukur_komputasi.py --imgsz 320
    .venv/bin/python scripts/ukur_komputasi.py --imgsz 640

Keluaran: data/eval/tabel_4_5.json (perbandingan 320 vs 640) dan
data/eval/tabel_4_6.json (setelan aktif dari config.yaml, tanpa --imgsz)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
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

HALAMAN = os.sysconf("SC_PAGE_SIZE")


def baca_stat_proses() -> tuple[float, float]:
    """Kembalikan (CPU persen proses sejak start, RSS MB) dari /proc."""
    with open("/proc/self/stat") as fh:
        kolom = fh.read().split()
    utime, stime = int(kolom[13]), int(kolom[14])
    ticks = os.sysconf("SC_CLK_TCK")
    starttime = int(kolom[21]) / ticks
    with open("/proc/uptime") as fh:
        uptime = float(fh.read().split()[0])
    berjalan = max(uptime - starttime, 1e-6)
    cpu = (utime + stime) / ticks / berjalan * 100.0
    with open("/proc/self/statm") as fh:
        rss = int(fh.read().split()[1]) * HALAMAN / (1024 * 1024)
    return cpu, rss


def frame_uji(config, synthetic: bool) -> tuple[np.ndarray, str]:
    if synthetic:
        w, h = config.camera.process_width, config.camera.process_height
        return np.full((h, w, 3), 128, dtype=np.uint8), f"sintetis {w}x{h}"
    cam = CameraService(config, mock=False)
    cam.start()
    deadline = time.monotonic() + 5.0
    jpeg = None
    while time.monotonic() < deadline:
        jpeg, _ = cam.snapshot()
        if jpeg:
            break
        time.sleep(0.1)
    cam.stop()
    if not jpeg:
        raise SystemExit("kamera tidak memberi frame dalam 5 s; pakai --synthetic")
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    return frame, f"kamera {frame.shape[1]}x{frame.shape[0]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ukur waktu inferensi, CPU, dan RAM")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--imgsz", type=int, choices=[320, 640], default=None,
                    help="model ukuran lain dari models/ (default: config)")
    ap.add_argument("--out", default=str(ROOT / "data" / "eval"))
    args = ap.parse_args(argv)

    config = load_config(ROOT / "config.yaml")
    cfg = config.detection
    import dataclasses
    if args.imgsz is not None:
        nama = "yolov8n.onnx" if args.imgsz == 640 else f"yolov8n-{args.imgsz}.onnx"
        cfg = dataclasses.replace(cfg, model_path=f"models/{nama}",
                                  input_width=args.imgsz, input_height=args.imgsz)
    threads = apply_thread_limit(cfg)
    net = load_model_net(str(ROOT / cfg.model_path))
    detektor = YoloV8Detector(net, (cfg.input_width, cfg.input_height), cfg)
    frame, sumber = frame_uji(config, args.synthetic)

    detektor.detect(frame)  # pemanasan: alokasi pertama bukan hasil ukur

    latensi, cpu, ram = [], [], []
    for _ in range(max(1, args.frames)):
        c, r = baca_stat_proses()
        t0 = time.perf_counter()
        detektor.detect(frame)
        latensi.append((time.perf_counter() - t0) * 1000.0)
        c2, r2 = baca_stat_proses()
        cpu.append(c2)
        ram.append(r2)

    rata = statistics.fmean(latensi)
    sd = statistics.pstdev(latensi) if len(latensi) > 1 else 0.0
    fps = 1000.0 / rata if rata else 0.0
    hasil = {
        "imgsz": cfg.input_width,
        "model": cfg.model_path,
        "sumber": sumber,
        "threads": threads,
        "n": len(latensi),
        "latensi_ms": {"rerata": round(rata, 1), "sd": round(sd, 1),
                       "min": round(min(latensi), 1), "max": round(max(latensi), 1)},
        "fps": round(fps, 2),
        "cpu_persen": round(statistics.fmean(cpu), 1),
        "ram_mb": round(statistics.fmean(ram), 1),
        # Sampel mentah: Tabel 4.6 meminta rerata +/- SD dengan interval
        # kepercayaan 95 % dan uji Mann-Whitney antara 320 dan 640 - keduanya
        # tidak bisa dihitung dari ringkasan saja.
        "latensi_semua": [round(v, 1) for v in latensi],
        "cpu_semua": [round(v, 1) for v in cpu],
        "ram_semua": [round(v, 1) for v in ram],
    }
    print(f"model      : {cfg.model_path} ({cfg.input_width}px)")
    print(f"frame      : {sumber} | threads {threads}")
    print(f"inferensi  : {rata:.0f} ± {sd:.0f} ms  (min {min(latensi):.0f}, "
          f"max {max(latensi):.0f}, n={len(latensi)})")
    print(f"FPS efektif: {fps:.2f}")
    print(f"CPU        : {hasil['cpu_persen']:.1f} %")
    print(f"RAM        : {hasil['ram_mb']:.1f} MB")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    # Tabel 4.5 membandingkan ukuran masukan, jadi SEMUA hasil masuk ke satu
    # berkas, dikunci per imgsz. Dulu berkasnya dipilih dari --imgsz, sehingga
    # pemanggilan tanpa flag (setelan aktif 320) menulis ke tabel_4_6.json dan
    # 640 ke tabel_4_5.json - dua ukuran yang seharusnya berdampingan malah
    # terpisah dan tidak pernah bisa dibandingkan.
    path = outdir / "tabel_4_5.json"
    lama = json.loads(path.read_text()) if path.exists() else {}
    lama[str(cfg.input_width)] = hasil
    path.write_text(json.dumps(lama, indent=2, ensure_ascii=False))
    print(f"\ntersimpan: {path}")
    # Tabel 4.6 merangkum setelan aktif saja; hanya ditulis saat pengukuran
    # memakai model yang tertulis di config.yaml (tanpa --imgsz).
    if args.imgsz is None:
        ringkas = outdir / "tabel_4_6.json"
        ringkas.write_text(json.dumps(hasil, indent=2, ensure_ascii=False))
        print(f"tersimpan: {ringkas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
