"""Tes pemisahan capture/stream dari inferensi deteksi.

Inferensi YOLOv8n di CPU (Raspberry Pi 3B+) memakan ~1 detik per frame.
Kalau capture menunggu deteksi, stream MJPEG ikut tersendat dan browser
terasa berat. Capture harus publish frame secepat kamera, sementara deteksi
jalan di thread sendiri.
"""
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from human_tracking_robot.camera import CameraService
from human_tracking_robot.config import load_config
from human_tracking_robot.control import Detection

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


class SlowDetector:
    """Detektor palsu yang lambat, meniru inferensi CPU."""

    def __init__(self, delay: float = 0.30) -> None:
        self.delay = delay
        self.calls = 0
        self.result = [Detection(10, 20, 30, 40, 0.9)]

    def detect(self, frame):
        self.calls += 1
        time.sleep(self.delay)
        return list(self.result)


def make_service(detector=None):
    config = load_config(CONFIG_PATH)
    service = CameraService.__new__(CameraService)
    service.config = config
    service.mock = False
    service._lock = threading.Lock()
    service._latest_frame = None
    service._latest_jpeg = None
    service._pending_frame = None
    service._detections = []
    service._running = False
    service._thread = None
    service._detect_thread = None
    service._error = None
    service._cap = None
    service._detector = detector
    native = np.zeros((480, 640, 3), dtype=np.uint8)
    fake_cap = MagicMock()
    fake_cap.read.return_value = (True, native)
    service._cap = fake_cap
    return service


class CaptureIndependentOfInferenceTest(unittest.TestCase):
    def test_tick_publishes_frame_without_waiting_for_detector(self):
        detector = SlowDetector(delay=0.30)
        service = make_service(detector)
        with patch.object(service, "_encode", return_value=b"jpeg"):
            start = time.monotonic()
            service._tick()
            elapsed = time.monotonic() - start

        self.assertLess(elapsed, 0.15, "capture tidak boleh menunggu inferensi")
        self.assertEqual(detector.calls, 0, "tick tidak memanggil detektor")
        self.assertIsNotNone(service._latest_frame)

    def test_tick_reuses_last_known_detections_for_overlay(self):
        service = make_service(SlowDetector())
        service._detected = [Detection(1, 2, 3, 4, 0.5)]
        service._detected_seq = 1

        captured = {}

        def fake_encode(frame, detections):
            captured["dets"] = list(detections)
            return b"jpeg"

        with patch.object(service, "_encode", side_effect=fake_encode):
            service._tick()

        self.assertEqual(len(captured["dets"]), 1)
        self.assertAlmostEqual(captured["dets"][0].weight, 0.5)

    def test_detect_once_updates_detections_from_latest_frame(self):
        detector = SlowDetector(delay=0.0)
        service = make_service(detector)
        service._pending_frame = np.zeros((360, 480, 3), dtype=np.uint8)

        service._detect_once()

        self.assertEqual(detector.calls, 1)
        self.assertEqual(len(service._detections), 1)
        self.assertAlmostEqual(service._detections[0].weight, 0.9)

    def test_detect_once_without_detector_is_noop(self):
        service = make_service(None)
        service._pending_frame = np.zeros((360, 480, 3), dtype=np.uint8)
        service._detect_once()
        self.assertEqual(service._detections, [])

    def test_detect_error_is_recorded_not_raised(self):
        detector = MagicMock()
        detector.detect.side_effect = RuntimeError("boom")
        service = make_service(detector)
        service._pending_frame = np.zeros((360, 480, 3), dtype=np.uint8)

        service._detect_once()

        self.assertIn("boom", service._error)


class FlowBetweenDetectionsTest(unittest.TestCase):
    """Kotak harus ikut bergerak di antara dua inferensi."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.frame = rng.integers(0, 255, (360, 480, 3), dtype=np.uint8)
        self.frame = cv2.GaussianBlur(self.frame, (5, 5), 0)

    def _shifted(self, dx, dy):
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(self.frame, matrix, (self.frame.shape[1], self.frame.shape[0]))

    def _run_tick(self, service, frame):
        service._cap.read.return_value = (True, frame)
        with patch.object(service, "_encode", return_value=b"jpeg"):
            service._tick()

    def test_boxes_follow_motion_and_signature_is_attached(self):
        service = make_service(SlowDetector(delay=0))
        det = Detection(100, 80, 120, 200, 0.9)
        service._detected = [det]
        service._detected_seq = 1

        self._run_tick(service, self.frame.copy())
        first = service.snapshot()[1][0]
        self.assertIsNotNone(first.hist)
        self.assertEqual(len(first.hist), 32)

        self._run_tick(service, self._shifted(9, 6))
        second = service.snapshot()[1][0]
        self.assertAlmostEqual(second.x, first.x + 9, delta=2.5)
        self.assertAlmostEqual(second.y, first.y + 6, delta=2.5)

    def test_control_sees_fresh_boxes_without_new_detection(self):
        service = make_service(SlowDetector(delay=0))
        service._detected = [Detection(100, 80, 120, 200, 0.9)]
        service._detected_seq = 1

        self._run_tick(service, self.frame.copy())
        for step in range(1, 4):
            self._run_tick(service, self._shifted(9 * step, 0))

        _, detections = service.snapshot()
        self.assertAlmostEqual(detections[0].x, 100 + 27, delta=3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
