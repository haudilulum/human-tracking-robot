"""Tanda tangan penampilan (appearance signature) untuk gating target.

Lock target hanya memakai posisi: selama titik pusat kotak lama berada di dalam
kotak kandidat, kandidat itu dianggap target yang sama. Akibatnya orang lain
yang lewat tepat di posisi tersebut bisa "mencuri" lock.

Histogram HSV pada bagian torso dipakai sebagai gerbang murah (~1-2 ms) yang
menolak kandidat dengan warna/pakaian berbeda. Cukup untuk 1 GB RAM Pi 3B+,
tanpa model re-ID tambahan. Batasannya: dua orang berpakaian sangat mirip tetap
bisa tertukar, dan pencahayaan ekstrem menurunkan akurasi.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

# Histogram 2D: hue 8 bin x saturation 4 bin = 32 nilai.
HUE_BINS = 8
SAT_BINS = 4

# Torso diambil dari bagian atas kotak: kepala/rambut dan kaki terlalu banyak
# berubah bentuk saat orang berjalan, sedangkan badan relatif stabil.
TORSO_TOP = 0.15
TORSO_BOTTOM = 0.65
TORSO_LEFT = 0.20
TORSO_RIGHT = 0.80

Signature = Tuple[float, ...]

_EMPTY: Optional[Signature] = None


def _torso_region(frame: np.ndarray, box: Sequence[float]) -> Optional[np.ndarray]:
    x, y, w, h = (float(v) for v in box)
    if w <= 1 or h <= 1:
        return None
    x0 = int(round(x + w * TORSO_LEFT))
    x1 = int(round(x + w * TORSO_RIGHT))
    y0 = int(round(y + h * TORSO_TOP))
    y1 = int(round(y + h * TORSO_BOTTOM))
    height, width = frame.shape[:2]
    x0 = max(0, min(x0, width - 1))
    x1 = max(x0 + 1, min(x1, width))
    y0 = max(0, min(y0, height - 1))
    y1 = max(y0 + 1, min(y1, height))
    region = frame[y0:y1, x0:x1]
    if region.size == 0:
        return None
    return region


def color_signature(frame: np.ndarray, box: Sequence[float]) -> Optional[Signature]:
    """Histogram HSV torso yang sudah dinormalisasi, atau None bila kotak invalid."""
    region = _torso_region(frame, box)
    if region is None:
        return None
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [HUE_BINS, SAT_BINS],
                        [0, 180, 0, 256])
    total = float(hist.sum())
    if total <= 0:
        return None
    hist = (hist / total).reshape(-1)
    return tuple(float(v) for v in hist)


def signature_similarity(a: Optional[Signature], b: Optional[Signature]) -> float:
    """Kemiripan 0..1 (1 = identik) berbasis Bhattacharyya."""
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.sum() <= 0 or vb.sum() <= 0:
        return 0.0
    distance = float(cv2.compareHist(va, vb, cv2.HISTCMP_BHATTACHARYYA))
    return max(0.0, min(1.0, 1.0 - distance))


def blend_signature(old: Optional[Signature], new: Optional[Signature],
                    weight_new: float = 0.25) -> Optional[Signature]:
    """Perbarui tanda tangan perlahan agar tidak "menempel" ke penampilan lama.

    Bobot baru kecil supaya satu deteksi keliru tidak langsung menggeser
    identitas target, tetapi pakaian yang berubah karena cahaya tetap terikuti.
    """
    if old is None:
        return new
    if new is None or len(old) != len(new):
        return old
    blended = (1.0 - weight_new) * np.asarray(old, dtype=np.float32) + \
        weight_new * np.asarray(new, dtype=np.float32)
    total = float(blended.sum())
    if total <= 0:
        return old
    return tuple(float(v) for v in (blended / total))
