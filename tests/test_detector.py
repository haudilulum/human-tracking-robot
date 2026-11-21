"""Unit tests decoding output YOLOv8n (ONNX) menjadi Detection.

Format keluaran model:
    predictions (1, 84, N): [x_center, y_center, w, h, class_0 .. class_79]
    Tidak ada objectness; person = kelas 0 (baris 4).
Koordinat relatif terhadap ukuran input model (640x640).
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.config import load_config
from human_tracking_robot.detector import decode_yolov8

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def raw_predictions(boxes, person_scores, other=None):
    """boxes: [(cx, cy, w, h)], person_scores: [p], other: {(row, idx): score}."""
    n = len(boxes)
    raw = np.zeros((84, n), dtype=np.float32)
    for i, (cx, cy, w, h) in enumerate(boxes):
        raw[0:4, i] = [cx, cy, w, h]
    for i, p in enumerate(person_scores):
        raw[4, i] = p
    for (row, idx), sc in (other or {}).items():
        raw[row, idx] = sc
    return raw


class DecodeYoloV8Test(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(CONFIG_PATH).detection

    def test_person_box_scaled_from_model_input_to_frame(self):
        raw = raw_predictions([(320, 320, 100, 200)], [0.9])
        det = decode_yolov8(raw, 480, 360, (640, 640), self.cfg)[0]
        self.assertAlmostEqual(det.x, (320 - 50) * 480 / 640, places=3)
        self.assertAlmostEqual(det.y, (320 - 100) * 360 / 640, places=3)
        self.assertAlmostEqual(det.w, 100 * 480 / 640, places=3)
        self.assertAlmostEqual(det.h, 200 * 360 / 640, places=3)
        self.assertAlmostEqual(det.weight, 0.9, places=3)

    def test_duplicate_predictions_collapse_to_one_box(self):
        # Model mengeluarkan beberapa prediksi hampir identik untuk satu orang.
        boxes = [(320, 320, 100, 200), (322, 321, 101, 201), (318, 319, 99, 199)]
        raw = raw_predictions(boxes, [0.92, 0.88, 0.85])
        dets = decode_yolov8(raw, 480, 360, (640, 640), self.cfg)
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0].weight, 0.92, places=3)

    def test_low_confidence_is_filtered(self):
        raw = raw_predictions([(320, 320, 100, 200)], [0.1])
        self.assertEqual(decode_yolov8(raw, 480, 360, (640, 640), self.cfg), [])

    def test_other_classes_are_ignored(self):
        # Bicycle kelas 1 dengan skor tinggi tidak boleh dianggap orang.
        raw = raw_predictions([(320, 320, 100, 200)], [0.05], other={(5, 0): 0.95})
        self.assertEqual(decode_yolov8(raw, 480, 360, (640, 640), self.cfg), [])

    def test_tiny_detection_filtered_by_min_height(self):
        # h = 40 * 360/640 = 22.5 px < min_height_px (50).
        raw = raw_predictions([(320, 320, 40, 40)], [0.9])
        self.assertEqual(decode_yolov8(raw, 480, 360, (640, 640), self.cfg), [])

    def test_boxes_clamped_to_frame(self):
        # Kotak melewati tepi frame (orang setengah keluar layar).
        raw = raw_predictions([(10, 180, 200, 360)], [0.9])
        det = decode_yolov8(raw, 480, 360, (640, 640), self.cfg)[0]
        self.assertGreaterEqual(det.x, 0)
        self.assertGreaterEqual(det.y, 0)
        self.assertLessEqual(det.x + det.w, 480 + 1e-6)
        self.assertLessEqual(det.y + det.h, 360 + 1e-6)

    def test_max_targets_limits_results(self):
        from dataclasses import replace

        cfg = replace(self.cfg, max_targets=2)
        boxes = [(60 + 120 * i, 320, 60, 240) for i in range(5)]
        raw = raw_predictions(boxes, [0.9] * 5)
        dets = decode_yolov8(raw, 480, 360, (640, 640), cfg)
        self.assertEqual(len(dets), 2)

    def test_empty_predictions(self):
        raw = np.zeros((84, 0), dtype=np.float32)
        self.assertEqual(decode_yolov8(raw, 480, 360, (640, 640), self.cfg), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
