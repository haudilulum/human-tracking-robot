"""Camera capture and human detection using OpenCV HOG + SVM people detector.

The detector runs on a single background thread so the HTTP layer can serve
MJPEG frames and the control loop can read the latest detections without
blocking on camera I/O.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional

import cv2
import numpy as np

from .config import AppConfig
from .control import Detection


class CameraService:
    def __init__(self, config: AppConfig, mock: bool = False) -> None:
        self.config = config
        self.mock = mock
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._detections: List[Detection] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[str] = None
        self._hog = None
        self._cap = None

        if not mock:
            self._init_hog()

    def _init_hog(self) -> None:
        hog_cls = getattr(cv2, "HOGDescriptor", None)
        default_detector = getattr(cv2, "HOGDescriptor_getDefaultPeopleDetector", None)
        if hog_cls is None or default_detector is None:
            raise RuntimeError(
                "OpenCV ini tidak menyediakan HOG people detector "
                "(diperlukan deteksi orang). Install opencv-python versi 4.x: "
                "pip install 'opencv-python>=4.9,<5'"
            )
        self._hog = hog_cls()
        self._hog.setSVMDetector(default_detector())

    def start(self) -> None:
        if self._running:
            return
        if not self.mock:
            self._cap = cv2.VideoCapture(self.config.camera.device)
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open camera device {self.config.camera.device}")
            self._cap.set(cv2.CAP_PROP_FPS, self.config.camera.fps)
        self._running = True
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _run(self) -> None:
        interval = 1.0 / max(self.config.camera.fps, 1)
        while self._running:
            start = time.monotonic()
            try:
                self._tick()
                self._error = None
            except Exception as exc:  # pragma: no cover - hardware path
                self._error = str(exc)
            elapsed = time.monotonic() - start
            if elapsed < interval:
                time.sleep(interval - elapsed)

    def _tick(self) -> None:
        target_w = self.config.camera.process_width
        target_h = self.config.camera.process_height
        if self.mock:
            frame = self._synthetic_frame()
        else:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return
            # Resize captured frame to the process resolution so the browser
            # stream, click coordinates, and detection boxes share the same
            # coordinate space regardless of the webcam's native resolution.
            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        detections = self._detect(frame)
        jpeg = self._encode(frame, detections)
        with self._lock:
            self._latest_frame = frame
            self._latest_jpeg = jpeg
            self._detections = detections

    def _synthetic_frame(self) -> np.ndarray:
        w = self.config.camera.process_width
        h = self.config.camera.process_height
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)
        cv2.rectangle(frame, (w // 2 - 40, h // 3), (w // 2 + 40, h - 10), (80, 180, 80), -1)
        return frame

    def _detect(self, frame: np.ndarray) -> List[Detection]:
        if self._hog is None:
            return []
        scale = self.config.detection.scale
        stride = tuple(self.config.detection.win_stride)
        padding = tuple(self.config.detection.padding)
        rects, weights = self._hog.detectMultiScale(
            frame,
            winStride=stride,
            padding=padding,
            scale=scale,
            hitThreshold=self.config.detection.hit_threshold,
        )
        detections: List[Detection] = []
        cfg = self.config.detection
        paired = list(zip(rects, weights)) if len(rects) else []
        paired.sort(key=lambda pair: float(pair[1]), reverse=True)
        for (x, y, w, h), weight in paired[: cfg.max_targets]:
            weight = float(weight)
            if weight < cfg.min_weight or h < cfg.min_height_px:
                continue
            detections.append(Detection(float(x), float(y), float(w), float(h), weight))
        return self._nms(detections)

    @staticmethod
    def _nms(detections: List[Detection], overlap: float = 0.35) -> List[Detection]:
        if not detections:
            return []
        boxes = [(d.x, d.y, d.w, d.h) for d in detections]
        scores = [d.weight for d in detections]
        idxs = list(cv2.dnn.NMSBoxes(boxes, scores, 0.0, overlap))
        keep = {int(i) for i in np.array(idxs).flatten()} if len(idxs) else set(range(len(detections)))
        return [d for i, d in enumerate(detections) if i in keep]

    def _encode(self, frame: np.ndarray, detections: List[Detection]) -> bytes:
        annotated = frame.copy()
        for det in detections:
            x, y, w, h = int(det.x), int(det.y), int(det.w), int(det.h)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(annotated, (x + w // 2, y + h // 2), 4, (0, 0, 255), -1)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return b""
        return buf.tobytes()

    def snapshot(self) -> tuple[Optional[bytes], List[Detection]]:
        with self._lock:
            return self._latest_jpeg, list(self._detections)

    def last_error(self) -> Optional[str]:
        return self._error
