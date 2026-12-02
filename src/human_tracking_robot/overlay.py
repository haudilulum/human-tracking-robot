"""Menggambar kotak deteksi dan penanda target terkunci pada frame.

Label di kotak hanya memuat **confidence score** YOLO dalam skala 0–1 seperti
keluaran model: ``orang 0.87``. Target yang dikunci berwarna oranye, bersudut
tebal, dan berlabel ``TARGET 0.91``.

Ukuran bounding box (tinggi px), rentang berhenti, dan aksi robot TIDAK
digambar di kotak — angka itu ada di dashboard (baris "Kotak target"), supaya
label di frame tetap pendek dan tidak terpotong di tepi.

Fungsi di sini murni gambar (tanpa state), jadi mudah diuji tanpa kamera.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

DETECTION_COLOR = (0, 200, 0)   # BGR hijau
TARGET_COLOR = (0, 140, 255)    # BGR oranye
TEXT_COLOR = (255, 255, 255)
LABEL_BG_COLOR = (0, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45
FONT_THICKNESS = 1


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union dua kotak ``(x, y, w, h)``."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    inter = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def pick_marked(detections: Sequence, mark_box: Optional[Sequence[float]],
                threshold: float = 0.5) -> Optional[int]:
    """Indeks deteksi yang dianggap target terkunci (IoU tertinggi)."""
    if mark_box is None or not detections:
        return None
    best_index: Optional[int] = None
    best_iou = threshold
    for index, det in enumerate(detections):
        overlap = iou((det.x, det.y, det.w, det.h), mark_box)
        if overlap >= best_iou:
            best_index = index
            best_iou = overlap
    return best_index


def label_for(det, marked: bool) -> str:
    """Label kotak: confidence score mentah 0–1, mis. ``orang 0.87``.

    Skala 0–1 dipakai apa adanya seperti keluaran YOLO (dan seperti ambang
    ``detection.confidence`` di config), bukan persen, supaya mudah dibanding
    langsung dengan ambang itu.

    Tinggi kotak dan aksi robot sengaja tidak dimasukkan ke sini; keduanya
    hanya untuk target dan ditampilkan di dashboard.
    """
    confidence = float(getattr(det, "weight", 0.0) or 0.0)
    confidence = max(0.0, min(1.0, confidence))
    return f"{'TARGET' if marked else 'orang'} {confidence:.2f}"


def _draw_label(frame: np.ndarray, text: str, x: int, y: int) -> None:
    (tw, th), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
    top = y - th - baseline - 4
    if top < 0:
        top = y + 2
    bottom = top + th + baseline + 4
    right = min(frame.shape[1] - 1, x + tw + 6)
    left = max(0, x - 2)
    cv2.rectangle(frame, (left, top), (right, bottom), LABEL_BG_COLOR, -1)
    cv2.putText(frame, text, (left + 3, bottom - baseline - 1),
                FONT, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)


def draw(frame: np.ndarray, detections: Sequence,
         mark_box: Optional[Sequence[float]] = None) -> np.ndarray:
    """Gambar semua deteksi; target terkunci ditandai oranye + label TARGET."""
    marked_index = pick_marked(detections, mark_box)
    h, w = frame.shape[:2]
    for index, det in enumerate(detections):
        marked = index == marked_index
        x, y = int(round(det.x)), int(round(det.y))
        x2, y2 = int(round(det.x + det.w)), int(round(det.y + det.h))
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x or y2 <= y:
            continue
        color = TARGET_COLOR if marked else DETECTION_COLOR
        cv2.rectangle(frame, (x, y), (x2, y2), color, 3 if marked else 2)
        if marked:
            # Sudut tebal supaya tetap terlihat saat frame kecil/JPEG buram.
            arm = max(8, min(x2 - x, y2 - y) // 6)
            for corner_x, corner_y, dx, dy in (
                (x, y, 1, 1), (x2, y, -1, 1), (x, y2, 1, -1), (x2, y2, -1, -1),
            ):
                cv2.line(frame, (corner_x, corner_y),
                         (corner_x + dx * arm, corner_y), color, 4)
                cv2.line(frame, (corner_x, corner_y),
                         (corner_x, corner_y + dy * arm), color, 4)
        _draw_label(frame, label_for(det, marked), x, y)
    return frame
