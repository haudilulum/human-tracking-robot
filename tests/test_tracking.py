"""Tes optical flow antar-deteksi.

YOLOv8n hanya memberi kotak baru ~1x per detik. Optical flow menggeser kotak
terakhir pada setiap frame kamera (15 FPS) sehingga kontrol tidak menunggu
deteksi berikutnya dan kotak tidak "diam" saat orang berjalan.
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.tracking import BoxFlowTracker

SHIFT = (7, 5)  # dx, dy


def textured_frame(size=(240, 320), seed=1):
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    return cv2.GaussianBlur(frame, (5, 5), 0)


def shifted(frame, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]))


class BoxFlowTrackerTest(unittest.TestCase):
    def test_box_follows_translation_between_detections(self):
        from human_tracking_robot.control import Detection

        frame = textured_frame()
        tracker = BoxFlowTracker()
        tracker.reset(frame, [Detection(60, 50, 80, 100, 0.9)])

        tracked = tracker.update(shifted(frame, *SHIFT))

        self.assertEqual(len(tracked), 1)
        self.assertAlmostEqual(tracked[0].x, 60 + SHIFT[0], delta=2.0)
        self.assertAlmostEqual(tracked[0].y, 50 + SHIFT[1], delta=2.0)
        self.assertAlmostEqual(tracked[0].w, 80, delta=2.0)
        self.assertAlmostEqual(tracked[0].h, 100, delta=2.0)

    def test_update_without_reset_returns_nothing(self):
        tracker = BoxFlowTracker()
        self.assertEqual(tracker.update(textured_frame()), [])

    def test_box_is_clipped_to_frame(self):
        from human_tracking_robot.control import Detection

        frame = textured_frame()
        tracker = BoxFlowTracker()
        tracker.reset(frame, [Detection(170, 250, 60, 40, 0.9)])
        tracked = tracker.update(shifted(frame, 40, 40))
        box = tracked[0]
        self.assertGreaterEqual(box.x, 0)
        self.assertLessEqual(box.x + box.w, frame.shape[1] + 0.001)
        self.assertLessEqual(box.y + box.h, frame.shape[0] + 0.001)

    def test_flow_can_be_disabled(self):
        from human_tracking_robot.control import Detection

        frame = textured_frame()
        tracker = BoxFlowTracker(enabled=False)
        tracker.reset(frame, [Detection(60, 50, 80, 100, 0.9)])
        tracked = tracker.update(shifted(frame, *SHIFT))
        self.assertEqual(tracked[0].x, 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
