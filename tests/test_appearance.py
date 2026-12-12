"""Tes appearance gating: target tidak boleh tertukar dengan orang lain.

Lock hanya memakai titik pusat kotak, sehingga orang lain yang muncul tepat di
posisi itu langsung dianggap target yang sama. Tanda tangan warna (histogram
HSV torso) dipakai sebagai gerbang tambahan: kandidat harus mirip secara
penampilan, bukan hanya secara posisi.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.appearance import color_signature, signature_similarity
from human_tracking_robot.config import load_config
from human_tracking_robot.control import Detection, TargetController

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"

BOX = (20, 20, 160, 200)


def solid_frame(bgr, size=(240, 200)):
    h, w = size
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = bgr
    return frame


def noisy_frame(bgr_a, bgr_b, size=(240, 200), seed=0):
    """Tekstur dua warna supaya histogram punya sebaran, bukan 1 bin."""
    h, w = size
    rng = np.random.default_rng(seed)
    mask = rng.random((h, w)) > 0.5
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = bgr_a
    frame[mask] = bgr_b
    return frame


class ColorSignatureTest(unittest.TestCase):
    def test_same_appearance_is_highly_similar(self):
        frame_a = noisy_frame((40, 40, 200), (60, 60, 160))
        frame_b = noisy_frame((40, 40, 200), (60, 60, 160), seed=99)
        sim = signature_similarity(
            color_signature(frame_a, BOX), color_signature(frame_b, BOX)
        )
        self.assertGreater(sim, 0.9)

    def test_different_appearance_is_rejected(self):
        red = noisy_frame((40, 40, 200), (30, 30, 170))
        blue = noisy_frame((200, 40, 40), (170, 30, 30))
        sim = signature_similarity(color_signature(red, BOX), color_signature(blue, BOX))
        self.assertLess(sim, 0.5)

    def test_signature_is_json_safe_tuple_of_floats(self):
        sig = color_signature(noisy_frame((40, 40, 200), (60, 60, 160)), BOX)
        self.assertIsInstance(sig, tuple)
        self.assertTrue(all(isinstance(v, float) for v in sig))
        self.assertAlmostEqual(sum(sig), 1.0, places=5)

    def test_signature_of_empty_box_is_none(self):
        frame = solid_frame((10, 10, 10))
        self.assertIsNone(color_signature(frame, (10, 10, 0, 0)))

    def test_box_outside_frame_is_clipped(self):
        frame = solid_frame((10, 10, 10))
        sig = color_signature(frame, (-50, -50, 400, 400))
        self.assertIsNotNone(sig)


class ControllerAppearanceGateTest(unittest.TestCase):
    def setUp(self):
        self.control = load_config(CONFIG_PATH).control
        self.red = color_signature(noisy_frame((40, 40, 200), (30, 30, 170)), BOX)
        self.blue = color_signature(noisy_frame((200, 40, 40), (170, 30, 30)), BOX)

    def _locked(self):
        controller = TargetController(self.control)
        controller.lock(200, 100, 120, 300, hist=self.red)
        return controller

    def test_other_person_with_different_appearance_is_not_accepted(self):
        controller = self._locked()
        cmd, selected = controller.command(
            [Detection(190, 90, 140, 320, 0.9, hist=self.blue)],
            frame_width=480,
            now=controller.last_seen_at + 0.1,
        )
        self.assertIsNone(selected)
        self.assertEqual(controller.locked_box, (200.0, 100.0, 120.0, 300.0))

    def test_same_appearance_is_accepted_and_box_follows(self):
        controller = self._locked()
        _, selected = controller.command(
            [Detection(190, 90, 140, 320, 0.9, hist=self.red)],
            frame_width=480,
            now=controller.last_seen_at + 0.1,
        )
        self.assertIsNotNone(selected)
        self.assertEqual(controller.locked_box, (190.0, 90.0, 140.0, 320.0))

    def test_missing_signature_falls_back_to_position_only(self):
        controller = self._locked()
        _, selected = controller.command(
            [Detection(190, 90, 140, 320, 0.9)],
            frame_width=480,
            now=controller.last_seen_at + 0.1,
        )
        self.assertIsNotNone(selected)

    def test_rejected_candidate_does_not_refresh_freshness(self):
        controller = self._locked()
        controller.last_seen_at = 0.0
        cmd, selected = controller.command(
            [Detection(190, 90, 140, 320, 0.9, hist=self.blue)],
            frame_width=480,
            now=self.control.target_timeout_s + 0.5,
        )
        self.assertIsNone(selected)
        # Kandidat ditolak tidak menyegarkan target; robot lanjut mencari
        # dengan roda maju semua, sisi kiri (luar) lebih cepat.
        self.assertGreater(cmd.left, cmd.right)


if __name__ == "__main__":
    unittest.main(verbosity=2)
