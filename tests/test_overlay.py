"""Tes overlay: warna/label target terkunci dan akurasi deteksi."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot import overlay
from human_tracking_robot.control import Detection


class IouTest(unittest.TestCase):
    def test_identical_boxes_overlap_fully(self):
        self.assertAlmostEqual(overlay.iou((10, 10, 50, 100), (10, 10, 50, 100)), 1.0)

    def test_disjoint_boxes_have_zero_overlap(self):
        self.assertEqual(overlay.iou((0, 0, 10, 10), (50, 50, 10, 10)), 0.0)


class PickMarkedTest(unittest.TestCase):
    def test_matches_box_by_overlap(self):
        dets = [Detection(0, 0, 20, 40, 0.9), Detection(100, 50, 30, 60, 0.8)]
        self.assertEqual(overlay.pick_marked(dets, (104, 54, 28, 58)), 1)

    def test_returns_none_without_mark_or_detections(self):
        dets = [Detection(0, 0, 20, 40, 0.9)]
        self.assertIsNone(overlay.pick_marked(dets, None))
        self.assertIsNone(overlay.pick_marked([], (0, 0, 20, 40)))

    def test_unrelated_box_is_not_marked(self):
        dets = [Detection(0, 0, 20, 40, 0.9)]
        self.assertIsNone(overlay.pick_marked(dets, (300, 300, 20, 40)))


class LabelTest(unittest.TestCase):
    def test_plain_detection_shows_confidence_score(self):
        # Di kotak hanya confidence score 0–1; ukuran kotak ada di dashboard.
        self.assertEqual(overlay.label_for(Detection(0, 0, 10, 230.4, 0.873), False), "orang 0.87")

    def test_locked_target_label_is_target_confidence(self):
        self.assertEqual(overlay.label_for(Detection(0, 0, 10, 220, 0.5), True), "TARGET 0.50")

    def test_confidence_is_not_percent(self):
        text = overlay.label_for(Detection(0, 0, 10, 220, 0.91), False)
        self.assertNotIn("%", text)
        self.assertIn("0.91", text)

    def test_confidence_clamped_to_unit_range(self):
        self.assertEqual(overlay.label_for(Detection(0, 0, 10, 20, 1.4), False), "orang 1.00")
        self.assertEqual(overlay.label_for(Detection(0, 0, 10, 20, -0.2), False), "orang 0.00")

    def test_label_has_no_box_size_or_action(self):
        text = overlay.label_for(Detection(0, 0, 10, 220, 0.91), True)
        self.assertNotIn("px", text)
        for action in ("MAJU", "MUNDUR", "BERHENTI", "BELOK"):
            self.assertNotIn(action, text)


class BoxActionTest(unittest.TestCase):
    """Keputusan gerak dari bounding box (sama dengan yang dipakai kontroler)."""

    def setUp(self):
        from human_tracking_robot.config import load_config
        from pathlib import Path
        self.control = load_config(Path(__file__).resolve().parents[1] / "config.yaml").control
        # config repo: target 300 px, toleransi 25 -> berhenti 275..325 px
        self.W = 480.0
        self.CX = self.W / 2

    def action(self, h, cx=None):
        from human_tracking_robot.control import box_action
        return box_action(h, self.CX if cx is None else cx, self.W, self.control)

    def test_band_matches_config(self):
        from human_tracking_robot.control import distance_band
        self.assertEqual(distance_band(self.control), (275, 325))

    def test_decisions_by_height(self):
        self.assertEqual(self.action(220), "MAJU")
        self.assertEqual(self.action(274), "MAJU")
        self.assertEqual(self.action(275), "BERHENTI")
        self.assertEqual(self.action(300), "BERHENTI")
        self.assertEqual(self.action(325), "BERHENTI")
        self.assertEqual(self.action(340), "MUNDUR")

    def test_off_center_turns_first(self):
        self.assertEqual(self.action(300, cx=self.CX + 0.3 * self.W), "BELOK")

    def test_overlay_label_matches_controller_command(self):
        # Label BERHENTI harus berarti motor benar-benar nol, dst.
        from human_tracking_robot.control import TargetController
        for h, expected in ((160, "MAJU"), (300, "BERHENTI"), (345, "MUNDUR")):
            ctrl = TargetController(self.control)
            det = Detection(self.CX - 40, 20, 80, h, 0.9)
            ctrl.lock(det.x, det.y, det.w, det.h)
            # Perintah jarak dipulsa dan dibatasi burst, jadi satu periode bisa
            # nol. Yang harus cocok dengan label adalah arah gerak sepanjang
            # beberapa periode, bukan nilai sesaat.
            arah = set()
            for i in range(12):
                cmd, _ = ctrl.command([det], int(self.W), now=1000.0 + i * 0.08)
                arah.add(0 if cmd.left == 0 else (1 if cmd.left > 0 else -1))
            self.assertEqual(self.action(h), expected)
            if expected == "BERHENTI":
                self.assertEqual(arah, {0})
            elif expected == "MAJU":
                self.assertTrue(arah <= {0, 1} and 1 in arah)
            else:
                self.assertTrue(arah <= {0, -1} and -1 in arah)


class DrawTest(unittest.TestCase):
    BOX = (20, 20, 40, 60)

    def _frame(self):
        return np.zeros((100, 100, 3), dtype=np.uint8)

    def _top_border(self, frame):
        # Beberapa baris di sekitar garis atas kotak (OpenCV menggambar garis
        # ber-thickness ke dalam, jadi jangan bergantung pada satu baris saja).
        x = self.BOX[0] + self.BOX[2] // 2
        return [tuple(int(v) for v in frame[y, x])
                for y in range(self.BOX[1] - 2, self.BOX[1] + 4)]

    def test_unmarked_detection_uses_green(self):
        frame = overlay.draw(self._frame(), [Detection(*self.BOX, 0.9)])
        self.assertIn(overlay.DETECTION_COLOR, self._top_border(frame))
        self.assertNotIn(overlay.TARGET_COLOR, self._top_border(frame))

    def test_marked_detection_uses_target_color(self):
        frame = overlay.draw(self._frame(), [Detection(*self.BOX, 0.9)], mark_box=self.BOX)
        self.assertIn(overlay.TARGET_COLOR, self._top_border(frame))

    def test_only_one_box_is_marked(self):
        dets = [Detection(0, 0, 20, 20, 0.9), Detection(60, 60, 20, 20, 0.8)]
        frame = overlay.draw(self._frame(), dets, mark_box=(61, 61, 18, 18))
        top_left = [tuple(int(v) for v in frame[y, 10]) for y in range(0, 5)]
        top_right = [tuple(int(v) for v in frame[y, 70]) for y in range(59, 66)]
        self.assertIn(overlay.DETECTION_COLOR, top_left)
        self.assertIn(overlay.TARGET_COLOR, top_right)

    def test_label_is_drawn_above_box(self):
        frame = overlay.draw(self._frame(), [Detection(*self.BOX, 0.9)])
        # Area label (di atas kotak) tidak boleh tetap hitam total.
        label_region = frame[max(0, self.BOX[1] - 20):self.BOX[1] - 2, self.BOX[0]:self.BOX[0] + 40]
        self.assertGreater(int(label_region.sum()), 0)


class CameraMarkTest(unittest.TestCase):
    def test_mark_and_clear(self):
        from human_tracking_robot.config import load_config
        from human_tracking_robot.camera import CameraService

        cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
        camera = CameraService(cfg, mock=True)
        self.assertIsNone(camera.marked_box())
        camera.mark((1, 2, 3, 4))
        self.assertEqual(camera.marked_box(), (1, 2, 3, 4))
        camera.clear_mark()
        self.assertIsNone(camera.marked_box())

    def test_encode_uses_mark_from_camera_state(self):
        from human_tracking_robot.config import load_config
        from human_tracking_robot.camera import CameraService
        import cv2

        cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
        camera = CameraService(cfg, mock=True)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        dets = [Detection(20, 20, 40, 60, 0.9)]
        camera.mark((20, 20, 40, 60))
        jpeg = camera._encode(frame, dets)
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        # JPEG lossy, jadi bandingkan kanal dominan, bukan nilai persis.
        pixel = decoded[20, 40]
        self.assertGreater(int(pixel[2]), int(pixel[1]))  # oranye: R > G


if __name__ == "__main__":
    unittest.main(verbosity=2)
