#!/usr/bin/env python3
"""Unduh model deteksi orang YOLOv8n (COCO, ONNX).

Model tidak disimpan di git karena berukuran ~13 MB. Jalankan sekali setelah
clone:

    python3 scripts/download_model.py

Model asal: Ultralytics YOLOv8n (AGPL-3.0) — file ONNX resmi dari
https://github.com/ultralytics/assets/releases (kalau tautan berubah, cari
"yolov8n.onnx" di rilis tersebut).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MODEL_URLS = [
    # Rilis resmi Ultralytics assets.
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.onnx",
    # Cadangan di Hugging Face (mirror).
    "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
]
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "models" / "yolov8n.onnx"
MIN_BYTES = 10 * 1024 * 1024  # ~13 MB; di bawah ini berarti unduhan rusak
UA = "Mozilla/5.0 (X11; Linux x86_64)"


def download(dest: Path = DEFAULT_DEST) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= MIN_BYTES:
        print(f"Model sudah ada: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for url in MODEL_URLS:
        print(f"Mengunduh {url}\n  -> {dest}")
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


if __name__ == "__main__":
    try:
        download()
    except Exception as exc:  # pragma: no cover - network path
        print(f"Gagal mengunduh model: {exc}", file=sys.stderr)
        sys.exit(1)
