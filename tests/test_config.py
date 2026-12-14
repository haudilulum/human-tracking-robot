import tempfile
import unittest
from pathlib import Path

import yaml

from human_tracking_robot.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


class ConfigOverlayTest(unittest.TestCase):
    def test_without_overlay_uses_tracked_values(self):
        config = load_config(CONFIG_PATH)
        # Default yang di-track = setelan terukur di Pi 3B+.
        self.assertEqual(config.detection.input_width, 320)
        self.assertEqual(config.detection.input_height, 320)
        # 2,5 s: harus lebih lama dari selang deteksi nyata (1,52-1,70 s).
        self.assertEqual(config.control.target_timeout_s, 2.5)
        self.assertTrue(str(config.detection.model_path).endswith("yolov8n-320.onnx"))

    def test_overlay_replaces_only_listed_keys(self):
        base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        overlay = {
            "detection": {
                "model_path": "models/yolov8n.onnx",
                "input_width": 640,
                "input_height": 640,
            },
            "control": {"target_timeout_s": 6.0},
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "config.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
            (tmp_path / "config.local.yaml").write_text(yaml.safe_dump(overlay), encoding="utf-8")

            tracked = load_config(tmp_path / "config.yaml")
            overlaid = load_config(tmp_path / "config.yaml")

        self.assertEqual(overlaid.detection.input_width, 640)
        self.assertEqual(overlaid.detection.input_height, 640)
        self.assertEqual(overlaid.control.target_timeout_s, 6.0)
        # untouched keys still come from the tracked file
        self.assertEqual(overlaid.detection.confidence, tracked.detection.confidence)
        self.assertEqual(overlaid.control.max_pwm, tracked.control.max_pwm)
        self.assertEqual(overlaid.camera.capture_width, tracked.camera.capture_width)
        # model path is resolved relative to the config directory
        self.assertTrue(str(overlaid.detection.model_path).endswith("yolov8n.onnx"))

    def test_overlay_can_be_disabled(self):
        base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "config.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
            (tmp_path / "config.local.yaml").write_text(
                yaml.safe_dump({"detection": {"input_width": 320}}), encoding="utf-8"
            )
            overlaid = load_config(tmp_path / "config.yaml")
            plain = load_config(tmp_path / "config.yaml", overlay=False)

        self.assertEqual(overlaid.detection.input_width, 320)
        self.assertEqual(plain.detection.input_width, 320)


class DistanceBandTest(unittest.TestCase):
    """Rentang berhenti harus muat di frame, kalau tidak robot tak bisa mundur."""

    def _write(self, tmp, target, tol):
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        raw["control"]["distance_target_height_px"] = target
        raw["control"]["distance_tolerance_px"] = tol
        path = Path(tmp) / "config.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return path

    def test_repo_setting_is_closest_reasonable(self):
        control = load_config(CONFIG_PATH, overlay=False).control
        self.assertEqual(control.distance_target_height_px, 300)
        self.assertEqual(control.distance_tolerance_px, 30)

    def test_band_reaching_frame_height_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                load_config(self._write(tmp, 350, 35), overlay=False)
            self.assertIn("tidak akan pernah mundur", str(ctx.exception))

    def test_band_just_below_frame_height_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(self._write(tmp, 330, 29), overlay=False)
            self.assertEqual(cfg.control.distance_target_height_px, 330)


if __name__ == "__main__":
    unittest.main()
