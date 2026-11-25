"""Capture kamera, deteksi orang (YOLOv8n) dan streaming MJPEG.

Capture dan inferensi dipisah ke dua thread:

* Thread capture membaca kamera, mengecilkan frame ke resolusi proses, dan
  langsung meng-encode JPEG memakai kotak deteksi terakhir. Stream tetap
  lancar walau inferensi lambat (YOLOv8n di CPU Pi 3B+ ~1 detik/frame).
* Thread deteksi mengambil frame terbaru dan menjalankan model secepat yang
  mampu; hasilnya dipakai untuk overlay berikutnya dan oleh control loop.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional

import cv2
import numpy as np

from .appearance import color_signature
from .config import AppConfig
from .control import Detection
from .detector import YoloV8Detector, load_model_net
from . import overlay
from .tracking import BoxFlowTracker


class CameraService:
    def __init__(self, config: AppConfig, mock: bool = False) -> None:
        self.config = config
        self.mock = mock
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._pending_frame: Optional[np.ndarray] = None
        self._detections: List[Detection] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._detect_thread: Optional[threading.Thread] = None
        self._error: Optional[str] = None
        self._last_frame_at: float = 0.0
        # Kotak target yang sedang dikunci; diisikan oleh web/control loop
        # supaya overlay bisa membedakan target dari orang lain.
        self._mark_box: Optional[tuple[float, float, float, float]] = None
        self._cap = None
        self._detector: Optional[YoloV8Detector] = None
        # Hasil detektor terbaru (kotak "resmi") dan pelacak flow yang
        # menggesernya di antara dua inferensi.
        self._detected: List[Detection] = []
        self._detected_seq = 0
        self._tracked_seq = -1
        self._tracker = BoxFlowTracker(
            enabled=getattr(config.camera, "flow_enabled", True)
        )

        if not mock:
            self._init_detector()

    def _init_detector(self) -> None:
        cfg = self.config.detection
        net = load_model_net(cfg.model_path)
        input_size = (cfg.input_width, cfg.input_height)
        self._detector = YoloV8Detector(net, input_size, cfg)

    def _open_capture(self) -> cv2.VideoCapture:
        """Buka kamera lewat V4L2 dengan MJPG.

        Backend default (GStreamer) gagal negosiasi format pada banyak webcam
        UVC: "module v4l2src0 reported: Internal data stream error". Karena itu
        V4L2 dipaksa lebih dulu, lalu MJPG diminta SEBELUM resolusi diatur,
        sebab kebanyakan kamera hanya menyediakan resolusi tinggi pada MJPG
        (YUYV biasanya terbatas 640x480 atau lebih kecil).
        """
        cfg = self.config.camera
        cap = cv2.VideoCapture(cfg.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(cfg.device)
        if not cap.isOpened():
            return cap
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.capture_height)
        cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        # Buffer minimal supaya frame yang dibaca tidak basi saat inferensi lambat.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self) -> None:
        if self._running:
            return
        if not self.mock:
            self._cap = self._open_capture()
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open camera device {self.config.camera.device}")
        self._running = True
        self._detect_thread = threading.Thread(
            target=self._detect_loop, name="detector", daemon=True
        )
        self._detect_thread.start()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        for thread in (self._thread, self._detect_thread):
            if thread is not None:
                thread.join(timeout=2.0)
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

    def _ensure_flow(self) -> None:
        """Siapkan state pelacak; aman untuk objek yang dibuat tanpa __init__."""
        if getattr(self, "_tracker", None) is None:
            self._tracker = BoxFlowTracker(
                enabled=getattr(self.config.camera, "flow_enabled", True)
            )
        if not hasattr(self, "_detected"):
            self._detected = []
        if not hasattr(self, "_detected_seq"):
            self._detected_seq = 0
        if not hasattr(self, "_tracked_seq"):
            self._tracked_seq = -1

    def _tick(self) -> None:
        target_w = self.config.camera.process_width
        target_h = self.config.camera.process_height
        if self.mock:
            frame = self._synthetic_frame()
            # Mode mock harus bisa diuji penuh lewat web: sediakan satu
            # "orang" sintetis supaya klik pada frame benar-benar bisa lock.
            detections = [self._mock_person(frame)]
        else:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return
            # Resize captured frame to the process resolution so the browser
            # stream, click coordinates, and detection boxes share the same
            # coordinate space regardless of the webcam's native resolution.
            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            # Kotak detektor hanya diperbarui ~1x/detik; di antaranya kotak
            # digeser optical flow supaya overlay dan kontrol tidak basi.
            self._ensure_flow()
            with self._lock:
                seq = self._detected_seq
                detected = list(self._detected)
            if seq != self._tracked_seq:
                self._tracked_seq = seq
                detections = self._tracker.reset(frame, detected)
            else:
                detections = self._tracker.update(frame)
            detections = [
                Detection(d.x, d.y, d.w, d.h, d.weight, color_signature(frame, (d.x, d.y, d.w, d.h)))
                for d in detections
            ]
        jpeg = self._encode(frame, detections)
        self._last_frame_at = time.monotonic()
        with self._lock:
            self._latest_frame = frame
            self._latest_jpeg = jpeg
            self._pending_frame = frame.copy()
            # Kontrol membaca deteksi lewat snapshot(); simpan hasil yang sudah
            # digeser flow, bukan kotak basi dari inferensi terakhir.
            self._detections = detections

    def _detect_loop(self) -> None:
        while self._running:
            self._detect_once()
            # Inferensi sendiri sudah menjadi pembatas laju. Beri jeda kecil
            # agar thread capture sempat menukar frame dan CPU tetap adil.
            time.sleep(0.01)

    def _detect_once(self) -> None:
        if self._detector is None:
            return
        with self._lock:
            frame = self._pending_frame
            self._pending_frame = None
        if frame is None:
            return
        try:
            detections = self._detector.detect(frame)
        except Exception as exc:  # pragma: no cover - hardware/model path
            self._error = f"deteksi gagal: {exc}"
            return
        with self._lock:
            self._ensure_flow()
            self._detected = detections
            self._detected_seq += 1
            # Jangan publish ke self._detections di sini: kotak detektor belum
            # digeser optical flow dan belum punya tanda tangan warna. _tick()
            # yang menerbitkan versi siap pakai, jadi kontrol tidak pernah
            # membaca kotak mentah tanpa gating penampilan.

    def _synthetic_frame(self) -> np.ndarray:
        w = self.config.camera.process_width
        h = self.config.camera.process_height
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)
        cv2.rectangle(frame, (w // 2 - 40, h // 3), (w // 2 + 40, h - 10), (80, 180, 80), -1)
        return frame

    def _mock_person(self, frame: np.ndarray) -> Detection:
        """Kotak "orang" sintetis untuk mode mock (sama dengan gambar frame)."""
        h, w = frame.shape[:2]
        x, y = w // 2 - 40, h // 3
        box = (x, y, 80, h - 10 - y)
        return Detection(*box, 0.99, color_signature(frame, box))

    def _detect(self, frame: np.ndarray) -> List[Detection]:
        """Deteksi sinkron; dipakai tes dan pemakaian satu frame."""
        if self._detector is None:
            return []
        return self._detector.detect(frame)

    def mark(self, box: Optional[tuple[float, float, float, float]]) -> None:
        """Tandai kotak target terkunci agar digambar berbeda di stream."""
        with self._lock:
            self._mark_box = tuple(box) if box else None

    def clear_mark(self) -> None:
        self.mark(None)

    def marked_box(self) -> Optional[tuple[float, float, float, float]]:
        with self._lock:
            return self._mark_box

    def _encode(self, frame: np.ndarray, detections: List[Detection]) -> bytes:
        mark = getattr(self, "_mark_box", None)
        annotated = overlay.draw(frame.copy(), detections, mark)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return b""
        return buf.tobytes()

    def frame_age(self, now: Optional[float] = None) -> Optional[float]:
        """Usia frame terakhir dalam detik; ``None`` bila belum ada frame.

        Kontrol memakai ini sebagai watchdog: kalau kamera berhenti membaca,
        kotak terakhir tetap "cocok" dengan target terkunci selamanya sehingga
        ``fresh()`` tidak pernah kedaluwarsa tanpa pemeriksaan tambahan.
        """
        last = getattr(self, "_last_frame_at", 0.0)
        if not last:
            return None
        return (time.monotonic() if now is None else now) - last

    def is_detector_busy(self) -> bool:
        return self._pending_frame is None

    def snapshot(self) -> tuple[Optional[bytes], List[Detection]]:
        with self._lock:
            return self._latest_jpeg, list(self._detections)

    def last_error(self) -> Optional[str]:
        return self._error
