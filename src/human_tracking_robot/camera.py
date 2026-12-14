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
from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from .appearance import color_signature
from .config import AppConfig
from .control import Detection
from .detector import YoloV8Detector, load_model_net
from . import overlay
from .tracking import FLOW_SCALE, BoxFlowTracker, catch_up_boxes

# Berapa frame kamera disimpan untuk catch-up. 90 frame ~ 6 detik pada 15 FPS;
# cukup menutup inferensi 640 di Pi (4,1 s) tanpa memakan RAM berarti, karena
# yang disimpan hanya citra grayscale skala 1/2 (~43 KB/frame).
RING_FRAMES = 90


def _ema(old: float, new: float, alpha: float = 0.2) -> float:
    """Rata-rata bergerak eksponensial untuk angka FPS/latensi."""
    if old <= 0:
        return float(new)
    return (1.0 - alpha) * old + alpha * new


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
        # Berapa kali berturut-turut detektor mengembalikan kosong sementara
        # kotak lama masih ditahan (lihat dropout_cycles).
        self._dropout = 0
        self._tracker = BoxFlowTracker(
            enabled=getattr(config.camera, "flow_enabled", True)
        )
        # Ring grayscale: kotak hasil inferensi digeser lewat frame-frame yang
        # terekam selama inferensi supaya tidak tampil tertinggal.
        self._ring: Deque[Tuple[int, np.ndarray]] = deque(maxlen=RING_FRAMES)
        self._frame_seq = 0
        self._pending_seq: Optional[int] = None
        self._pending_at: float = 0.0
        # Statistik ringkas untuk dashboard/diagnosa (diisi sambil jalan).
        self._metrics = {
            "stream_fps": 0.0,
            "detect_fps": 0.0,
            "infer_ms": 0.0,
            "catch_up_ms": 0.0,
            "frame_age_ms": 0.0,
            "ring_frames": 0,
        }
        self._last_tick_at = 0.0
        self._last_detect_at = 0.0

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

    def _ensure_ring(self) -> None:
        """Siapkan ring catch-up dan metrik; aman untuk objek tanpa __init__."""
        if getattr(self, "_ring", None) is None:
            self._ring = deque(maxlen=RING_FRAMES)
        if not hasattr(self, "_frame_seq"):
            self._frame_seq = 0
        if not hasattr(self, "_pending_seq"):
            self._pending_seq = None
        if not hasattr(self, "_pending_at"):
            self._pending_at = 0.0
        if not hasattr(self, "_metrics"):
            self._metrics = {
                "stream_fps": 0.0, "detect_fps": 0.0, "infer_ms": 0.0,
                "catch_up_ms": 0.0, "frame_age_ms": 0.0, "ring_frames": 0,
            }
        if not hasattr(self, "_last_tick_at"):
            self._last_tick_at = 0.0
        if not hasattr(self, "_last_detect_at"):
            self._last_detect_at = 0.0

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
        self._ensure_ring()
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
                # Deteksi meleset satu-dua siklus bukan berarti orangnya
                # hilang: model 320 px sering gagal saat orang menoleh,
                # membungkuk, atau sesaat blur. Dulu daftar kosong langsung
                # mengosongkan kotak, target dianggap hilang setelah 1,5 s,
                # lalu robot memulai sapuan mencari 44 detik - hanya karena
                # satu frame.
                # Sekarang kotak terakhir dilepas HANYA setelah beberapa
                # siklus berturut-turut kosong; di antaranya tetap digeser
                # optical flow.
                batas = int(getattr(self.config.detection, "dropout_cycles", 0))
                lewat = getattr(self, "_dropout", 0)
                if not detected and lewat < batas and self._tracker.has_boxes():
                    self._dropout = lewat + 1
                    detections = self._tracker.update(frame)
                else:
                    self._dropout = 0
                    detections = self._tracker.reset(frame, detected)
            else:
                detections = self._tracker.update(frame)
            detections = [
                Detection(d.x, d.y, d.w, d.h, d.weight, color_signature(frame, (d.x, d.y, d.w, d.h)))
                for d in detections
            ]
        jpeg = self._encode(frame, detections)
        now = time.monotonic()
        self._last_frame_at = now
        gray = None
        if not self.mock:
            tracker = getattr(self, "_tracker", None)
            if tracker is not None:
                gray = tracker.current_gray()
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if FLOW_SCALE < 1.0:
                gray = cv2.resize(gray, None, fx=FLOW_SCALE, fy=FLOW_SCALE,
                                  interpolation=cv2.INTER_AREA)
        with self._lock:
            self._frame_seq += 1
            self._ring.append((self._frame_seq, gray))
            self._latest_frame = frame
            self._latest_jpeg = jpeg
            # Simpan frame + waktunya: hasil inferensi nanti digeser lewat
            # frame-frame berikutnya sampai frame terbaru (catch-up).
            self._pending_frame = frame.copy()
            self._pending_seq = self._frame_seq
            self._pending_at = now
            # Kontrol membaca deteksi lewat snapshot(); simpan hasil yang sudah
            # digeser flow, bukan kotak basi dari inferensi terakhir.
            self._detections = detections
            self._metrics["ring_frames"] = len(self._ring)
            if self._last_tick_at:
                dt = now - self._last_tick_at
                if dt > 0:
                    self._metrics["stream_fps"] = _ema(self._metrics["stream_fps"], 1.0 / dt)
            self._last_tick_at = now

    def _detect_loop(self) -> None:
        while self._running:
            self._detect_once()
            # Inferensi sendiri sudah menjadi pembatas laju. Beri jeda kecil
            # agar thread capture sempat menukar frame dan CPU tetap adil.
            time.sleep(0.01)

    def _catch_up(self, detections: List[Detection], seq: Optional[int]) -> List[Detection]:
        """Geser kotak hasil inferensi ke frame kamera terbaru.

        Hanya dipakai bila flow aktif dan frame inferensi masih tersimpan di
        ring; jika tidak, kotak dibiarkan apa adanya (lebih baik tertinggal
        daripada digeser berdasarkan data yang salah).
        """
        if not detections or seq is None:
            return detections
        camera_cfg = self.config.camera
        if not getattr(camera_cfg, "catch_up", True):
            return detections
        if not getattr(camera_cfg, "flow_enabled", True):
            return detections
        with self._lock:
            if not self._ring or self._ring[0][0] > seq:
                return detections
            grays = [gray for number, gray in self._ring if number >= seq]
        if len(grays) < 2:
            return detections
        return catch_up_boxes(detections, grays, FLOW_SCALE)

    def metrics(self) -> dict:
        """Statistik ringkas: FPS stream, biaya inferensi, dan catch-up."""
        self._ensure_ring()
        with self._lock:
            values = dict(self._metrics)
        values["stream_fps"] = round(values["stream_fps"], 1)
        values["detect_fps"] = round(values["detect_fps"], 2)
        for key in ("infer_ms", "catch_up_ms", "frame_age_ms"):
            values[key] = round(values[key], 1)
        for key, value in list(values.items()):
            if isinstance(value, float):
                values[key] = round(value, 1)
        return values

    def _detect_once(self) -> None:
        if self._detector is None:
            return
        self._ensure_ring()
        with self._lock:
            frame = self._pending_frame
            seq = self._pending_seq
            pending_at = self._pending_at
            self._pending_frame = None
        if frame is None:
            return
        started = time.monotonic()
        try:
            detections = self._detector.detect(frame)
        except Exception as exc:  # pragma: no cover - hardware/model path
            self._error = f"deteksi gagal: {exc}"
            return
        inferred_at = time.monotonic()
        # Kotak masih menggambarkan frame saat inferensi dimulai. Geser lewat
        # frame yang terekam selama inferensi supaya tidak tertinggal ~1,7 s.
        detections = self._catch_up(detections, seq)
        finished = time.monotonic()
        with self._lock:
            self._ensure_flow()
            self._detected = detections
            self._detected_seq += 1
            self._metrics["infer_ms"] = (inferred_at - started) * 1000.0
            self._metrics["catch_up_ms"] = (finished - inferred_at) * 1000.0
            # Usia frame yang kotaknya baru terbit (sebelum catch-up); setelah
            # catch-up kotak sudah sejajar frame terbaru.
            self._metrics["frame_age_ms"] = (finished - pending_at) * 1000.0
            if self._last_detect_at:
                interval = finished - self._last_detect_at
                if interval > 0:
                    self._metrics["detect_fps"] = _ema(
                        self._metrics["detect_fps"], 1.0 / interval
                    )
            self._last_detect_at = finished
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

    def snapshot(self) -> tuple[Optional[bytes], List[Detection]]:
        with self._lock:
            return self._latest_jpeg, list(self._detections)

    def last_error(self) -> Optional[str]:
        return self._error
