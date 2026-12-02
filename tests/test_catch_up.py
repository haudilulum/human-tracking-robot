"""Tes catch-up: kotak hasil inferensi digeser ke frame kamera terbaru."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.control import Detection
from human_tracking_robot.tracking import catch_up_boxes

ROOT = Path(__file__).resolve().parents[1]
STEP = 8          # px pergeseran per frame
BOX = (60, 80, 50, 70)


def textured_frame(width=320, height=240, offset=0):
    """Frame grayscale dengan pola kotak-kotak (banyak sudut untuk LK)."""
    frame = np.zeros((height, width), dtype=np.uint8)
    x0 = BOX[0] + offset
    y0 = BOX[1]
    for y in range(y0, min(y0 + BOX[3], height)):
        for x in range(x0, min(x0 + BOX[2], width)):
            if ((x - x0) // 5 + (y - y0) // 5) % 2 == 0:
                frame[y, x] = 255
    return frame


class CatchUpTest(unittest.TestCase):
    def test_shifts_box_by_total_motion(self):
        grays = [textured_frame(offset=i * STEP) for i in range(5)]
        det = Detection(*BOX, 0.9)
        moved = catch_up_boxes([det], grays, scale=1.0)
        self.assertEqual(len(moved), 1)
        self.assertAlmostEqual(moved[0].x, BOX[0] + 4 * STEP, delta=2.0)
        self.assertAlmostEqual(moved[0].y, BOX[1], delta=2.0)
        # Ukuran kotak tidak berubah, hanya bergeser.
        self.assertAlmostEqual(moved[0].w, BOX[2])
        self.assertAlmostEqual(moved[0].h, BOX[3])

    def test_returns_boxes_when_not_enough_frames(self):
        det = Detection(*BOX, 0.9)
        self.assertEqual(catch_up_boxes([det], [], scale=1.0), [det])
        self.assertEqual(catch_up_boxes([det], [textured_frame()], scale=1.0), [det])

    def test_empty_detections_stay_empty(self):
        self.assertEqual(catch_up_boxes([], [textured_frame()], scale=1.0), [])

    def test_static_scene_does_not_move_box(self):
        grays = [textured_frame() for _ in range(4)]
        moved = catch_up_boxes([Detection(*BOX, 0.9)], grays, scale=1.0)
        self.assertAlmostEqual(moved[0].x, BOX[0], delta=1.0)
        self.assertAlmostEqual(moved[0].y, BOX[1], delta=1.0)

    def test_shift_is_clamped(self):
        grays = [textured_frame(offset=i * 40) for i in range(8)]
        moved = catch_up_boxes([Detection(*BOX, 0.9)], grays, scale=1.0,
                               max_shift_px=50.0)
        self.assertLessEqual(moved[0].x - BOX[0], 50.0)


class CameraCatchUpSwitchTest(unittest.TestCase):
    def _camera(self):
        from human_tracking_robot.camera import CameraService
        from human_tracking_robot.config import load_config

        cfg = load_config(ROOT / "config.yaml")
        return cfg, CameraService(cfg, mock=True)

    def test_disabled_returns_detections_untouched(self):
        cfg, camera = self._camera()
        cfg.camera.catch_up = False
        det = Detection(*BOX, 0.9)
        self.assertEqual(camera._catch_up([det], 1), [det])

    def test_missing_frame_in_ring_returns_untouched(self):
        cfg, camera = self._camera()
        det = Detection(*BOX, 0.9)
        self.assertEqual(camera._catch_up([det], 99), [det])

    def test_metrics_start_at_zero_and_are_reported(self):
        cfg, camera = self._camera()
        metrics = camera.metrics()
        for key in ("stream_fps", "detect_fps", "infer_ms", "catch_up_ms", "frame_age_ms"):
            self.assertIn(key, metrics)
        self.assertEqual(metrics["infer_ms"], 0.0)


class StateMetricsTest(unittest.TestCase):
    def test_state_exposes_metrics(self):
        from human_tracking_robot.config import load_config
        from human_tracking_robot.camera import CameraService
        from human_tracking_robot.control import TargetController
        from human_tracking_robot.hardware import build_driver
        from human_tracking_robot.web import create_app

        cfg = load_config(ROOT / "config.yaml")
        camera = CameraService(cfg, mock=True)
        controller = TargetController(cfg.control)
        driver = build_driver(cfg.control, cfg.hardware, mock=True)
        client = create_app(cfg, camera, controller, driver).test_client()
        state = client.get("/state").get_json()
        self.assertIn("metrics", state)
        self.assertIn("stream_fps", state["metrics"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
