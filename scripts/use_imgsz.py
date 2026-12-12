#!/usr/bin/env python3
"""Pindah ukuran model deteksi lewat `config.local.yaml`.

Tiga nilai harus berubah bersama-sama: `model_path`, `input_width/height`, dan
`target_timeout_s`. Jumlah anchor ditanam di graph ONNX, jadi input yang tidak
sama dengan ukuran export membuat deteksi selalu kosong tanpa pesan error —
kesalahan yang sulit dilacak. Skrip ini menulis ketiganya sekaligus ke
`config.local.yaml` (tidak di-track git, tidak tertimpa rsync), lalu mencetak
setelan efektif hasil `load_config`.

    python3 scripts/use_imgsz.py 640      # pindah ke model 640
    python3 scripts/use_imgsz.py 320      # balik ke default repo
    python3 scripts/use_imgsz.py --show   # lihat setelan efektif sekarang
    python3 scripts/use_imgsz.py --reset  # hapus override ukuran model

Model harus sudah ada di `models/`. Export dilakukan di laptop:

    python3 scripts/download_model.py --imgsz 320
    scp models/yolov8n-320.onnx pi@raspberrypi.local:~/human-tracking-robot/models/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from human_tracking_robot.config import load_config  # noqa: E402

# Waktu inferensi terukur di Pi 3B+ (4 thread OpenCV) -> timeout 1,5x.
MEASURED = {
    320: (1.03, 1.5),  # default repo
    416: (1.30, 2.0),
    640: (4.10, 6.0),
}
MODEL_KEYS = ("model_path", "input_width", "input_height")


def model_file(imgsz: int) -> Path:
    """File model untuk ukuran tertentu; 640 memakai nama resmi Ultralytics."""
    if imgsz == 640:
        return REPO / "models" / "yolov8n.onnx"
    return REPO / "models" / f"yolov8n-{imgsz}.onnx"


def read_local(path: Path) -> dict:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def write_local(path: Path, data: dict) -> None:
    if data:
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    elif path.exists():
        path.unlink()


def show_effective(config_path: Path) -> None:
    config = load_config(config_path)
    print(f"model   : {config.detection.model_path}")
    print(f"input   : {config.detection.input_width}x{config.detection.input_height}")
    print(f"timeout : {config.control.target_timeout_s}")
    print(f"threads : {config.detection.threads}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Pindah ukuran model deteksi")
    parser.add_argument("imgsz", nargs="?", type=int, choices=sorted(MEASURED),
                        help="Ukuran input model (320/416/640)")
    parser.add_argument("--show", action="store_true", help="Cetak setelan efektif")
    parser.add_argument("--reset", action="store_true",
                        help="Hapus override ukuran model dari config.local.yaml")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Paksa target_timeout_s (default: 1,5x waktu terukur)")
    args = parser.parse_args(argv)

    config_path = REPO / "config.yaml"
    local_path = REPO / "config.local.yaml"

    if args.show:
        show_effective(config_path)
        return 0

    local = read_local(local_path)

    if args.reset:
        detection = dict(local.get("detection") or {})
        for key in MODEL_KEYS:
            detection.pop(key, None)
        if detection:
            local["detection"] = detection
        else:
            local.pop("detection", None)
        control = dict(local.get("control") or {})
        control.pop("target_timeout_s", None)
        if control:
            local["control"] = control
        else:
            local.pop("control", None)
        write_local(local_path, local)
        print("Override ukuran model dihapus. Setelan efektif sekarang:")
        show_effective(config_path)
        return 0

    if args.imgsz is None:
        parser.error("berikan ukuran (320/416/640), atau --show / --reset")

    imgsz = args.imgsz
    model = model_file(imgsz)
    if not model.exists():
        infer_s, _ = MEASURED[imgsz]
        print(f"Model belum ada: {model}")
        print(f"Export sekali di laptop (butuh ultralytics), ~{infer_s:.2f} s/frame di Pi 3B+:")
        print(f"  python3 scripts/download_model.py --imgsz {imgsz}")
        print(f"  scp {model.name} pi@raspberrypi.local:~/human-tracking-robot/models/")
        return 1

    infer_s, timeout = MEASURED[imgsz]
    timeout = args.timeout if args.timeout is not None else timeout

    detection = dict(local.get("detection") or {})
    detection["model_path"] = f"models/{model.name}"
    detection["input_width"] = imgsz
    detection["input_height"] = imgsz
    local["detection"] = detection

    control = dict(local.get("control") or {})
    control["target_timeout_s"] = timeout
    local["control"] = control

    write_local(local_path, local)
    size_mb = model.stat().st_size / (1024 * 1024)
    print(f"config.local.yaml diperbarui -> {model.name} ({size_mb:.1f} MB)")
    print(f"acuan Pi 3B+: ~{infer_s:.2f} s/frame, timeout {timeout}")
    print("setelan efektif:")
    show_effective(config_path)
    print("Jalankan ulang robot supaya model baru dipakai.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
