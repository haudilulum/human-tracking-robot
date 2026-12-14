"""Tes endpoint /lock: lock harus menolak frame basi dan memilih kotak tepat.

Dua bug lapangan yang dijaga di sini:

1. Lock dari frame basi: kotak yang diklik sudah tidak ada di depan kamera,
   tetapi endpoint menerimanya. `lock()` juga mengisi last_seen_at, jadi
   kotak hantu dianggap segar 2,5 detik dan robot berbelok ke posisi lama.
2. Kotak bertumpuk: endpoint memilih kotak PERTAMA yang mengandung klik,
   sehingga klik pada orang kanan bisa mengunci orang kiri. Kotak terkecil
   (paling spesifik) yang benar.
"""

import unittest

from human_tracking_robot.config import load_config
from human_tracking_robot.control import Detection, TargetController
from human_tracking_robot.hardware import MockDriver
from human_tracking_robot.web import create_app

CONFIG_PATH = "config.yaml"


class FakeCamera:
    """Kamera tiruan: snapshot statis + umur frame yang bisa diatur."""

    def __init__(self, detections, age=0.05):
        self.detections = list(detections)
        self.age = age
        self.marked = None
        self.error = None

    def snapshot(self):
        return b"jpeg", list(self.detections)

    def frame_age(self, now=None):  # noqa: ARG002 - API kamera asli
        return self.age

    def last_error(self):
        return self.error

    def mark(self, box):
        self.marked = box

    def clear_mark(self):
        self.marked = None

    def metrics(self):
        return {}


class LockEndpointTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_PATH)
        self.controller = TargetController(self.config.control)
        self.driver = MockDriver(self.config.control, self.config.hardware)

    def client(self, camera):
        app = create_app(self.config, camera, self.controller, self.driver,
                         mock=True)
        return app.test_client()

    def test_stale_frame_refused(self):
        """Frame 10 detik tidak boleh dipakai mengunci target."""
        camera = FakeCamera([Detection(180, 60, 80, 200, 0.9, None)], age=10.0)
        response = self.client(camera).post("/lock", json={"x": 220, "y": 150})
        self.assertEqual(response.status_code, 409)
        self.assertFalse(self.controller.is_locked(),
                         "target terkunci dari frame basi")

    def test_fresh_frame_accepted(self):
        camera = FakeCamera([Detection(180, 60, 80, 200, 0.9, None)])
        response = self.client(camera).post("/lock", json={"x": 220, "y": 150})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.controller.is_locked())

    def test_smallest_overlapping_box_wins(self):
        """Klik di area tumpang tindih harus mengunci kotak terkecil."""
        besar = Detection(100, 60, 160, 220, 0.9, None)   # 35200 px2
        kecil = Detection(170, 60, 80, 200, 0.95, None)   # 16000 px2
        camera = FakeCamera([besar, kecil])
        response = self.client(camera).post("/lock", json={"x": 200, "y": 150})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.controller.locked_box, (170.0, 60.0, 80.0, 200.0))

    def test_click_outside_detection_refused(self):
        camera = FakeCamera([Detection(180, 60, 80, 200, 0.9, None)])
        response = self.client(camera).post("/lock", json={"x": 5, "y": 5})
        self.assertEqual(response.status_code, 404)
        self.assertFalse(self.controller.is_locked())


if __name__ == "__main__":
    unittest.main()
