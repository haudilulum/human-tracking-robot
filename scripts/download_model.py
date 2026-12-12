#!/usr/bin/env python3
"""Unduh atau export model deteksi orang YOLOv8n (COCO, ONNX).

Model tidak disimpan di git karena berukuran ~13 MB.

Default repo memakai 320 (models/yolov8n-320.onnx): di Raspberry Pi 3B+ model
640 butuh ~4,1 s/frame, sedangkan 320 ~1,03 s. File resmi Ultralytics hanya
tersedia dalam 640, jadi 320 dibuat sekali dengan export:

    # di laptop (butuh pip install ultralytics), lalu salin ke Pi
    yolo export model=yolov8n.pt format=onnx imgsz=320

atau di mesin yang punya ultralytics:

    python3 scripts/download_model.py --imgsz 320

Untuk model 640 resmi tanpa export (butuh CPU lebih kuat, atau naikkan
control.target_timeout_s ke 6.0):

    python3 scripts/download_model.py

Model asal: Ultralytics YOLOv8n (AGPL-3.0), file ONNX resmi dari rilis
https://github.com/ultralytics/assets (cari "yolov8n.onnx").
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

MODEL_URLS = [
    # Rilis resmi Ultralytics assets.
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.onnx",
    # Cadangan di Hugging Face (mirror).
    "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
]
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_DEST = MODELS_DIR / "yolov8n.onnx"
MIN_BYTES = 10 * 1024 * 1024  # ~13 MB; di bawah ini berarti unduhan rusak
UA = "Mozilla/5.0 (X11; Linux x86_64)"
OFFICIAL_IMGSZ = 640
REPO_IMGSZ = 320  # ukuran yang dipakai config.yaml di repo

EXPORT_HINT = """\
Export ukuran selain 640 butuh ultralytics + torch (berat untuk Pi 3B+).
Cara yang lebih praktis: export di laptop, lalu salin hasilnya ke Pi.
    pip install ultralytics
    yolo export model=yolov8n.pt format=onnx imgsz=320
    scp yolov8n.onnx pi@<ip-pi>:~/human-tracking-robot/models/yolov8n-320.onnx
""".strip()


def target_path(imgsz: int) -> Path:
    return MODELS_DIR / f"yolov8n-{imgsz}.onnx"


def download(dest: Path = DEFAULT_DEST) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= MIN_BYTES:
        print(f"Model sudah ada: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for url in MODEL_URLS:
        print(f"Mengunduh {url}")
        print(f"  -> {dest}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
                total = 0
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
            if total < MIN_BYTES:
                last_err = RuntimeError(f"Unduhan terlalu kecil ({total} byte)")
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(dest)
            print(f"Selesai: {total / 1e6:.1f} MB")
            return dest
        except Exception as exc:  # noqa: BLE001 - coba mirror berikutnya
            last_err = exc
            tmp.unlink(missing_ok=True)

    raise RuntimeError(f"Semua sumber gagal. Terakhir: {last_err}")


def export_onnx(imgsz: int, dest: Path) -> Path:
    """Export model dari checkpoint Ultralytics bila paketnya tersedia."""
    if dest.exists() and dest.stat().st_size >= MIN_BYTES:
        print(f"Model sudah ada: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:  # noqa: BLE001 - ultralytics opsional
        raise RuntimeError(f"ultralytics tidak tersedia ({exc})." + chr(10) + EXPORT_HINT) from exc

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Export yolov8n.pt ke ONNX imgsz={imgsz} ...")
    exported = Path(YOLO("yolov8n.pt").export(format="onnx", imgsz=imgsz))
    if exported.resolve() != dest.resolve():
        shutil.move(str(exported), dest)
    print(f"Selesai: {dest} ({dest.stat().st_size / 1e6:.1f} MB")
    return dest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Unduh/export model deteksi orang YOLOv8n ONNX")
    parser.add_argument(
    "--imgsz",
    type=int,
    default=REPO_IMGSZ,
        help="Ukuran input model. 640 = file resmi (unduh), 320 = export "
             "(butuh ultralytics) dan dipakai default repo.",
    )
    args = parser.parse_args(argv)

    try:
        if args.imgsz == OFFICIAL_IMGSZ:
            download()
            print("Catatan: config.yaml default memakai model 320. Untuk itu jalankan")
            print("  python3 scripts/download_model.py --imgsz 320")
            print("atau export di laptop lalu salin sebagai models/yolov8n-320.onnx.")
        else:
            export_onnx(args.imgsz, target_path(args.imgsz))
    except Exception as exc:  # pragma: no cover - bergantung jaringan/tool
        print(f"Gagal menyiapkan model: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
