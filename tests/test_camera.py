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
        service._detections = [Detection(1, 2, 3, 4, 0.5)]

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
