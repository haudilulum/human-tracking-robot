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
        self.assertEqual(config.detection.input_width, 416)
        self.assertEqual(config.detection.input_height, 416)
        self.assertEqual(config.control.target_timeout_s, 2.5)
        self.assertTrue(str(config.detection.model_path).endswith("yolov8n-416.onnx"))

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
        self.assertEqual(plain.detection.input_width, 416)


if __name__ == "__main__":
    unittest.main()
