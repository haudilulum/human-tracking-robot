"""HOG dan SVM linear tanpa ketergantungan pustaka tambahan.

Dipakai detektor pembanding pada eval_deteksi.py. OpenCV 5.x menghapus
cv2.HOGDescriptor dan cv2.ml, sedangkan memasang scikit-image/scikit-learn di
papan ber-RAM kecil tidak praktis, jadi perhitungannya ditulis langsung dengan
NumPy. Hasilnya tetap HOG yang sama: sel 8x8, blok 2x2, 9 bin orientasi,
normalisasi L2-Hys, sehingga dimensi fitur 3.780 untuk jendela 64x128.

SVM linear dilatih dengan Pegasos (subgradient descent pada hinge loss).
"""
from __future__ import annotations

import cv2
import numpy as np


def hog_features(gray: np.ndarray, ukuran: tuple[int, int] = (64, 128),
                 cell: int = 8, bins: int = 9) -> np.ndarray:
    """Vektor HOG untuk satu jendela; citra diskalakan ke `ukuran` (lebar, tinggi)."""
    lebar, tinggi = ukuran
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] != lebar or gray.shape[0] != tinggi:
        gray = cv2.resize(gray, (lebar, tinggi), interpolation=cv2.INTER_AREA)
    g = gray.astype(np.float32)

    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    n_cx, n_cy = lebar // cell, tinggi // cell
    n_cell = n_cx * n_cy

    # Sebar magnitudo ke dua bin terdekat secara bilinear.
    pos = ang / (180.0 / bins) - 0.5
    bawah = np.floor(pos)
    frac = (pos - bawah).astype(np.float32)
    lo = (bawah.astype(np.int32) % bins).ravel()
    hi = ((bawah.astype(np.int32) + 1) % bins).ravel()
    frac = frac.ravel()
    mag_f = mag.ravel()
    bobot_lo = mag_f * (1.0 - frac)
    bobot_hi = mag_f * frac

    cy = (np.arange(tinggi) // cell)[:, None]
    cx = (np.arange(lebar) // cell)[None, :]
    cell_id = (cy * n_cx + cx).ravel() * bins

    # Dua bincount untuk seluruh citra, bukan satu per bin.
    hist = (np.bincount(cell_id + lo, weights=bobot_lo,
                        minlength=n_cell * bins)
            + np.bincount(cell_id + hi, weights=bobot_hi,
                          minlength=n_cell * bins))
    hist = hist.reshape(n_cy, n_cx, bins).astype(np.float32)

    # Blok 2x2 sel dengan langkah satu sel, dinormalisasi L2-Hys sekaligus.
    blok = np.lib.stride_tricks.sliding_window_view(hist, (2, 2, bins))
    blok = blok.reshape(-1, 4 * bins)
    norma = np.sqrt((blok * blok).sum(axis=1, keepdims=True) + 1e-6)
    blok = np.minimum(blok / norma, 0.2)
    norma = np.sqrt((blok * blok).sum(axis=1, keepdims=True) + 1e-6)
    return (blok / norma).ravel().astype(np.float32)


def latih_svm_linear(x: np.ndarray, y: np.ndarray, lam: float = 1e-3,
                     epoch: int = 12, seed: int = 0) -> tuple[np.ndarray, float]:
    """Pegasos: kembalikan (w, b) untuk pemisah linear skor = w.x + b."""
    rng = np.random.default_rng(seed)
    y = np.where(y > 0, 1.0, -1.0).astype(np.float32)
    n, d = x.shape
    w = np.zeros(d + 1, np.float32)          # elemen terakhir = bias
    xa = np.hstack([x, np.ones((n, 1), np.float32)])
    t = 1
    for _ in range(epoch):
        for i in rng.permutation(n):
            lr = 1.0 / (lam * t)
            if y[i] * float(np.dot(w, xa[i])) < 1.0:
                w = (1.0 - lr * lam) * w + lr * y[i] * xa[i]
            else:
                w = (1.0 - lr * lam) * w
            t += 1
    return w[:-1].astype(np.float32), float(w[-1])
