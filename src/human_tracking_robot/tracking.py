"""Pelacak kotak antar-deteksi dengan sparse optical flow (Lucas-Kanade).

YOLOv8n di CPU hanya menghasilkan kotak baru sekitar sekali per detik. Tanpa
pelacakan, kotak di layar "diam" selama satu detik itu dan kontrol memakai
posisi basi. Optical flow menggeser kotak pada setiap frame kamera (15 FPS)
sehingga stream dan kontrol jauh lebih responsif.

Optical flow dijalankan pada frame skala 1/2 supaya biayanya ~4 ms/frame untuk
beberapa kotak sekaligus (Pi 3B+ hanya punya 4 inti Cortex-A53). Pergeseran
yang didapat dikalikan dua sebelum diterapkan ke kotak skala penuh.

Yang dilacak hanya translasi. Ukuran kotak baru diperbarui saat detektor
memberi hasil baru (sekali per detik), sehingga target yang mendekat/menjauh
tetap terdeteksi dengan benar.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .control import Detection

# Skala kerja flow: 0.5 = setengah resolusi proses.
FLOW_SCALE = 0.5

LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
)

# Pergeseran per frame dibatasi supaya flow yang salah tidak "melempar" kotak.
MAX_SHIFT_PX = 60.0

# Hanya kotak paling yakini yang dilacak: biaya flow tumbuh linear terhadap
# jumlah kotak, dan kotak skor rendah biasanya bukan target.
MAX_FLOW_BOXES = 4


def _median(values: np.ndarray) -> float:
    """Median cepat untuk larik kecil (n <= puluhan)."""
    ordered = np.sort(values)
    count = ordered.size
    if count == 0:
        return 0.0
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return float(0.5 * (ordered[middle - 1] + ordered[middle]))


def catch_up_boxes(boxes: Sequence[Detection], grays: Sequence[np.ndarray],
                   scale: float = FLOW_SCALE,
                   max_shift_px: float = 240.0) -> List[Detection]:
    """Geser kotak dari frame inferensi ke frame kamera terbaru.

    Inferensi lambat (~1,7 s di Pi 3B+), jadi kotak yang baru selesai dihitung
    sebenarnya menggambarkan orang 1,7 s lalu. Fungsi ini merambatkan kotak
    melewati frame-frame yang terekam selama inferensi (Lucas-Kanade
    berantai), sehingga saat terbit kotak sudah berada di posisi sekarang.
    Tanpa ini target terlihat tertinggal jauh di belakang orangnya.

    ``grays`` harus berurutan dari frame yang diinferensi sampai frame
    terbaru, semuanya pada skala ``scale``.
    """
    if not boxes or len(grays) < 2:
        return list(boxes)

    first = grays[0]
    height, width = first.shape[:2]
    frame_w = width / scale if scale > 0 else float(width)
    frame_h = height / scale if scale > 0 else float(height)
    results: List[Detection] = []

    for box in boxes:
        mask = np.zeros(first.shape, dtype=np.uint8)
        x0 = max(0, int(box.x * scale))
        y0 = max(0, int(box.y * scale))
        x1 = min(width, int((box.x + box.w) * scale))
        y1 = min(height, int((box.y + box.h) * scale))
        if x1 - x0 < 3 or y1 - y0 < 3:
            results.append(box)
            continue
        mask[y0:y1, x0:x1] = 255
        seeded = cv2.goodFeaturesToTrack(
            first, maxCorners=8, qualityLevel=0.01,
            minDistance=max(2, int(5 * scale)), mask=mask,
        )
        if seeded is None or len(seeded) < 4:
            results.append(box)
            continue

        current = seeded.reshape(-1, 2).astype(np.float32)
        origin = current.copy()
        previous = first
        lost = False
        for gray in grays[1:]:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(
                previous, gray, current.reshape(-1, 1, 2), None, **LK_PARAMS
            )
            if nxt is None or status is None:
                lost = True
                break
            ok = status.reshape(-1) == 1
            if int(ok.sum()) < 4:
                lost = True
                break
            current = nxt.reshape(-1, 2)[ok]
            origin = origin[ok]
            previous = gray
        if lost or len(current) < 4:
            results.append(box)
            continue

        delta = current - origin
        dx = _median(delta[:, 0]) / scale
        dy = _median(delta[:, 1]) / scale
        dx = max(-max_shift_px, min(max_shift_px, dx))
        dy = max(-max_shift_px, min(max_shift_px, dy))
        moved = Detection(box.x + dx, box.y + dy, box.w, box.h, box.weight, box.hist)
        results.append(BoxFlowTracker._clamp_box(moved, int(frame_w), int(frame_h)))
    return results


class BoxFlowTracker:
    def __init__(self, enabled: bool = True, max_points: int = 8,
                 min_points: int = 4, scale: float = FLOW_SCALE) -> None:
        self.enabled = enabled
        self.max_points = max(1, int(max_points))
        self.min_points = max(1, int(min_points))
        self.scale = scale if 0 < scale <= 1 else 1.0
        self._prev_gray: Optional[np.ndarray] = None
        self._boxes: List[Detection] = []
        self._points: List[np.ndarray] = []
        self._frame_size: Tuple[int, int] = (0, 0)

    def reset(self, frame: np.ndarray, detections: Sequence[Detection]) -> List[Detection]:
        """Mulai pelacakan dari hasil detektor terbaru."""
        height, width = frame.shape[:2]
        self._frame_size = (width, height)
        self._boxes = [
            self._clamp_box(Detection(d.x, d.y, d.w, d.h, d.weight, d.hist), width, height)
            for d in detections
        ]
        gray = self._to_gray(frame)
        self._prev_gray = gray
        order = sorted(range(len(self._boxes)), key=lambda i: self._boxes[i].weight,
                       reverse=True)
        tracked = set(order[:MAX_FLOW_BOXES])
        self._points = [
            self._seed_points(gray, box) if index in tracked
            else np.empty((0, 1, 2), dtype=np.float32)
            for index, box in enumerate(self._boxes)
        ]
        return list(self._boxes)

    def has_boxes(self) -> bool:
        """Ada kotak yang sedang dilacak? Dipakai menahan kotak saat deteksi
        meleset satu-dua siklus."""
        return bool(self._boxes)

    def update(self, frame: np.ndarray) -> List[Detection]:
        """Geser kotak mengikuti flow; kembalikan kotak terbaru."""
        if not self._boxes:
            return []
        gray = self._to_gray(frame)
        previous = self._prev_gray
        self._prev_gray = gray
        if not self.enabled or previous is None or previous.shape != gray.shape:
            return list(self._boxes)

        tracked: List[Detection] = []
        next_points: List[np.ndarray] = []
        for box, points in zip(self._boxes, self._points):
            shifted, kept = self._shift_box(previous, gray, box, points)
            tracked.append(shifted)
            next_points.append(kept)
        self._boxes = tracked
        self._points = next_points
        return list(tracked)

    def current_gray(self) -> Optional[np.ndarray]:
        """Gray skala kerja untuk frame terakhir (dipakai ring catch-up)."""
        return self._prev_gray

    @staticmethod
    def _clamp_box(box: Detection, width: int, height: int) -> Detection:
        w = min(float(box.w), float(width))
        h = min(float(box.h), float(height))
        x = min(max(float(box.x), 0.0), max(float(width) - w, 0.0))
        y = min(max(float(box.y), 0.0), max(float(height) - h, 0.0))
        return Detection(x, y, w, h, box.weight, box.hist)

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.scale >= 1.0:
            return gray
        return cv2.resize(gray, None, fx=self.scale, fy=self.scale,
                          interpolation=cv2.INTER_AREA)

    def _seed_points(self, gray: np.ndarray, box: Detection) -> np.ndarray:
        mask = np.zeros(gray.shape, dtype=np.uint8)
        x0 = max(0, int(box.x * self.scale))
        y0 = max(0, int(box.y * self.scale))
        x1 = min(gray.shape[1], int((box.x + box.w) * self.scale))
        y1 = min(gray.shape[0], int((box.y + box.h) * self.scale))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return np.empty((0, 1, 2), dtype=np.float32)
        mask[y0:y1, x0:x1] = 255
        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_points, qualityLevel=0.01,
            minDistance=max(2, int(5 * self.scale)), mask=mask,
        )
        if points is None:
            return np.empty((0, 1, 2), dtype=np.float32)
        return points.astype(np.float32)

    def _shift_box(self, previous: np.ndarray, gray: np.ndarray, box: Detection,
                   points: np.ndarray, ) -> tuple[Detection, np.ndarray]:
        if points is None or len(points) < self.min_points:
            return box, points if points is not None else np.empty((0, 1, 2), np.float32)

        nxt, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **LK_PARAMS)
        if nxt is None or status is None:
            return box, points
        status = status.reshape(-1)
        good_new = nxt.reshape(-1, 2)[status == 1]
        good_old = points.reshape(-1, 2)[status == 1]
        if len(good_new) < self.min_points:
            return box, good_new.reshape(-1, 1, 2).astype(np.float32)

        delta = good_new - good_old
        # Median manual: np.median memicu pemeriksaan NaN yang mahal (~27 us
        # per panggilan) dan di sini dipanggil 2x per kotak per frame.
        dx = _median(delta[:, 0]) / self.scale
        dy = _median(delta[:, 1]) / self.scale
        dx = max(-MAX_SHIFT_PX, min(MAX_SHIFT_PX, dx))
        dy = max(-MAX_SHIFT_PX, min(MAX_SHIFT_PX, dy))

        frame_w, frame_h = self._frame_size
        if frame_w <= 0 or frame_h <= 0:
            frame_h, frame_w = gray.shape[:2]
        moved = self._clamp_box(
            Detection(box.x + dx, box.y + dy, box.w, box.h, box.weight, box.hist),
            frame_w, frame_h,
        )
        return moved, good_new.reshape(-1, 1, 2).astype(np.float32)
