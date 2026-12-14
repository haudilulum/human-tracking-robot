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


class DropoutToleranceTest(unittest.TestCase):
    """Satu deteksi meleset tidak boleh menghapus target.

    Model 320 px sering gagal sesaat (orang menoleh/membungkuk). Dulu daftar
    kosong langsung mengosongkan kotak, target dianggap hilang, dan robot
    memulai sapuan mencari 44 detik hanya karena satu frame.
    """

    def _service(self, batas=2):
        service = make_service(SlowDetector())
        service.config.detection.dropout_cycles = batas
        service._detected = [Detection(10, 10, 60, 120, 0.9)]
        service._detected_seq = 1
        return service

    def _tick(self, service):
        terbit = {}

        def fake_encode(frame, detections):
            terbit["dets"] = list(detections)
            return b"jpeg"

        with patch.object(service, "_encode", side_effect=fake_encode):
            service._tick()
        return terbit["dets"]

    def test_single_missed_detection_keeps_target(self):
        service = self._service(batas=2)
        self.assertEqual(len(self._tick(service)), 1)
        service._detected = []
        service._detected_seq += 1
        dets = self._tick(service)
        self.assertEqual(len(dets), 1,
                         "satu kali meleset tidak boleh menghapus target")

    def test_repeated_miss_clears_target(self):
        service = self._service(batas=2)
        self.assertEqual(len(self._tick(service)), 1)
        dets = []
        for _ in range(3):
            service._detected = []
            service._detected_seq += 1
            dets = self._tick(service)
        self.assertEqual(dets, [], "setelah batas terlampaui kotak harus dilepas")


class CaptureIndependentOfInferenceTest(unittest.TestCase):
    def test_tick_publishes_frame_without_waiting_for_detector(self):
        detector = SlowDetector(delay=0.30)
        service = make_service(detector)
        with patch.object(service, "_encode", return_value=b"jpeg"):
            start = time.monotonic()
            service._tick()
            elapsed = time.monotonic() - start

        # Ambang relatif: capture harus jauh lebih cepat daripada inferensi.
        # Ambang absolut (0,15 s) rapuh saat mesin sibuk — pengambilan frame
        # sendiri bisa melewatinya tanpa ada regresi.
        self.assertLess(elapsed, detector.delay, "capture tidak boleh menunggu inferensi")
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

    def test_detect_once_stores_raw_boxes_without_publishing(self):
        detector = SlowDetector(delay=0.0)
        service = make_service(detector)
        service._pending_frame = np.zeros((360, 480, 3), dtype=np.uint8)

        service._detect_once()

        self.assertEqual(detector.calls, 1)
        self.assertEqual(len(service._detected), 1)
        self.assertEqual(service._detected_seq, 1)
        # Kotak mentah belum punya tanda tangan warna dan belum digeser flow,
        # jadi kontrol hanya boleh melihat versi dari _tick().
        self.assertEqual(service._detections, [])

    def test_detect_once_does_not_regress_published_boxes(self):
        detector = SlowDetector(delay=0.0)
        service = make_service(detector)
        published = Detection(5, 6, 7, 8, 0.4, (0.1,) * 32)
        service._detections = [published]
        service._pending_frame = np.zeros((360, 480, 3), dtype=np.uint8)

        service._detect_once()

        self.assertEqual(service.snapshot()[1], [published])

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


class MockCameraTest(unittest.TestCase):
    def test_mock_frame_exposes_lockable_person(self):
        config = load_config(CONFIG_PATH)
        service = CameraService(config, mock=True)
        with patch.object(service, "_encode", return_value=b"jpeg"):
            service._tick()

        detections = service.snapshot()[1]
        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertGreater(det.h, 0)
        self.assertIsNotNone(det.hist, "mock harus punya tanda tangan warna")
        # Titik tengah kotak harus berada di dalam frame agar bisa diklik.
        self.assertLess(det.x + det.w / 2, config.camera.process_width)
        self.assertLess(det.y + det.h / 2, config.camera.process_height)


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


class FrameWatchdogTest(unittest.TestCase):
    """Kamera berhenti harus mematikan motor, bukan menahan perintah terakhir."""

    class OneShotDriver:
        def __init__(self, event):
            self.event = event
            self.commands = []

        def apply(self, cmd):
            self.commands.append(cmd)
            self.event.set()

        def stop(self):
            pass

    class MultiShotDriver:
        """Driver yang menerima N perintah lalu menghentikan loop."""

        def __init__(self, event, shots):
            self.event = event
            self.commands = []
            self.shots = shots

        def apply(self, cmd):
            self.commands.append(cmd)
            if len(self.commands) >= self.shots:
                self.event.set()

        def stop(self):
            pass

    def _run_one_iteration(self, frame_age):
        from unittest.mock import MagicMock
        from human_tracking_robot.control import TargetController
        from human_tracking_robot.web import run_control_loop

        config = load_config(CONFIG_PATH)
        controller = TargetController(config.control)
        controller.lock(560, 100, 80, 200)   # target di kanan frame
        controller.last_seen_at = 0.0        # sudah lama tidak terlihat

        camera = MagicMock()
        camera.snapshot.return_value = (None, [Detection(560, 100, 80, 200, 1.0)])
        camera.frame_age.return_value = frame_age

        stop = threading.Event()
        driver = self.OneShotDriver(stop)
        run_control_loop(camera, controller, driver, config, stop)
        return driver.commands[0]

    def test_stale_frame_is_treated_as_no_detection(self):
        cmd = self._run_one_iteration(frame_age=99.0)
        self.assertEqual(cmd.left, 0)
        self.assertEqual(cmd.right, 0)

    def test_fresh_frame_still_drives_motors(self):
        # Satu iterasi bisa menghasilkan 0: belok dibatasi laju sudut, jadi
        # PWM yang diizinkan di bawah lantai stall dan pulsa lantai baru keluar
        # setelah akumulator penuh beberapa periode. Yang diuji: frame segar
        # TIDAK membuat perintah terkunci nol selamanya.
        from unittest.mock import MagicMock
        from human_tracking_robot.control import TargetController
        from human_tracking_robot.web import run_control_loop

        config = load_config(CONFIG_PATH)
        controller = TargetController(config.control)
        controller.lock(560, 100, 80, 200)
        controller.last_seen_at = 0.0

        camera = MagicMock()
        camera.snapshot.return_value = (None, [Detection(560, 100, 80, 200, 1.0)])
        camera.frame_age.return_value = 0.0

        stop = threading.Event()
        driver = self.MultiShotDriver(stop, 15)
        run_control_loop(camera, controller, driver, config, stop)
        self.assertNotEqual(driver.commands, [])

    def test_frame_age_is_none_before_first_frame(self):
        config = load_config(CONFIG_PATH)
        service = CameraService(config, mock=True)
        self.assertIsNone(service.frame_age())
        with patch.object(service, "_encode", return_value=b"jpeg"):
            service._tick()
        age = service.frame_age()
        self.assertIsNotNone(age)
        self.assertLess(age, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
