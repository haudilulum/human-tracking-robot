"""Deteksi orang dengan model YOLOv8n (ONNX) via OpenCV DNN.

YOLOv8n dilatih pada COCO: mendeteksi orang yang terpotong atau hanya tampak
setengah badan jauh lebih baik daripada HOG, dan tidak bergantung pada
``cv2.HOGDescriptor`` yang dihapus di OpenCV 5.x. Model ~13 MB, tetapi biaya
inferensi di CPU Pi 3B+ harus diukur (lihat README).

Format keluaran model (satu tensor):
    predictions (1, 84, N): [x_center, y_center, w, h, class_0 .. class_79]
    Tidak ada objectness; skor orang adalah baris 4 (COCO person = 0).
Koordinat dalam ruang input model (mis. 640x640), bukan piksel frame.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from .config import DetectionConfig
from .control import Detection

PERSON_CLASS_ID = 0  # COCO person = 0 pada YOLOv8
DEFAULT_NMS_OVERLAP = 0.45


class DetectorUnavailableError(RuntimeError):
    """Model deteksi tidak tersedia sehingga deteksi tidak bisa berjalan."""


def apply_thread_limit(cfg: DetectionConfig) -> int:
    """Batasi thread OpenCV sesuai config dan kembalikan jumlah thread aktif.

    cv2.dnn memakai seluruh core secara default. Di Pi 3B+ itu membuat thread
    capture kalah berebut CPU sehingga stream MJPEG tersendat, jadi sisakan
    satu core (``detection.threads: 3``).
    """
    threads = int(getattr(cfg, "threads", 0) or 0)
    if threads > 0:
        cv2.setNumThreads(threads)
    return cv2.getNumThreads()


def load_model_net(model_path: str) -> cv2.dnn.Net:
    """Muat model ONNX; munculkan error jelas jika file belum diunduh."""
    path = Path(model_path)
    if not path.exists():
        raise DetectorUnavailableError(
            f"Model deteksi tidak ditemukan: {path}\n"
            "Siapkan model sesuai config.yaml (default 416):\n"
            "    python3 scripts/download_model.py --imgsz 416\n"
            "Model 640 resmi: python3 scripts/download_model.py, lalu ubah "
            "model_path/input_* dan target_timeout_s ke 6.0.\n"
            "Atau export di laptop (yolo export model=yolov8n.pt format=onnx "
            "imgsz=416) dan salin sebagai models/yolov8n-416.onnx."
        )
    net = cv2.dnn.readNetFromONNX(str(path))
    if net.empty():
        raise DetectorUnavailableError(f"Gagal memuat model ONNX: {path}")
    return net


class YoloV8Detector:
    """YOLOv8n ONNX via OpenCV DNN (output tunggal: predictions)."""

    def __init__(self, net: cv2.dnn.Net, input_size: Tuple[int, int],
                 cfg: DetectionConfig) -> None:
        self.net = net
        self.input_size = input_size
        self.cfg = cfg

    def detect(self, frame: np.ndarray) -> List[Detection]:
        blob = cv2.dnn.blobFromImage(
            frame,
            1.0 / 255.0,
            self.input_size,
            (0, 0, 0),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        raw = self.net.forward(self.net.getUnconnectedOutLayersNames()[0])[0]
        return decode_yolov8(raw, frame.shape[1], frame.shape[0],
                             self.input_size, self.cfg)


def decode_yolov8(raw: np.ndarray, frame_w: int, frame_h: int,
                  input_size: Tuple[int, int],
                  cfg: DetectionConfig) -> List[Detection]:
    """Decode output YOLOv8 (84, N) menjadi Detection dalam koordinat frame."""
    out = np.asarray(raw)
    confs = out[PERSON_CLASS_ID + 4, :].reshape(-1)
    order = np.argsort(confs)[::-1]

    mh, mw = input_size
    scale_x = frame_w / mw
    scale_y = frame_h / mh

    candidates: List[Detection] = []
    # Ambil kandidat lebih banyak dari max_targets supaya NMS masih punya
    # pilihan setelah kotak duplikat dibuang.
    limit = max(cfg.max_targets * 5, 50)
    for i in order:
        sc = float(confs[i])
        if sc < cfg.confidence:
            break
        cx = float(out[0, i]) * scale_x
        cy = float(out[1, i]) * scale_y
        bw = float(out[2, i]) * scale_x
        bh = float(out[3, i]) * scale_y
        x = min(max(cx - bw * 0.5, 0.0), float(frame_w))
        y = min(max(cy - bh * 0.5, 0.0), float(frame_h))
        bw = min(bw, float(frame_w) - x)
        bh = min(bh, float(frame_h) - y)
        if bh < cfg.min_height_px or bw <= 0 or bh <= 0:
            continue
        candidates.append(Detection(x, y, bw, bh, sc))
        if len(candidates) >= limit:
            break

    if not candidates:
        return []

    # NMS: satu orang menghasilkan banyak prediksi hampir identik.
    idxs = cv2.dnn.NMSBoxes(
        [[float(d.x), float(d.y), float(d.w), float(d.h)] for d in candidates],
        [float(d.weight) for d in candidates],
        cfg.confidence,
        DEFAULT_NMS_OVERLAP,
    )
    if len(idxs):
        keep = sorted(int(i) for i in np.array(idxs).flatten())
        dets = [candidates[i] for i in keep]
    else:
        dets = candidates

    dets.sort(key=lambda d: d.weight, reverse=True)
    return dets[: cfg.max_targets]
