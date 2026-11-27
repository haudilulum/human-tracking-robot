"""Unit tests untuk modul pengaman jarak (DistanceGuard)."""

import tempfile
import unittest
from pathlib import Path

import yaml

from human_tracking_robot.config import load_config
from human_tracking_robot.hardware import Command
from human_tracking_robot.safety import DistanceGuard

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


class _FakeSensor:
    def __init__(self, value):
        self.value = value
        self.closed = False

    def read_cm(self):
        return self.value

    def close(self):
        self.closed = True


class TestDistanceGuard(unittest.TestCase):
    def test_pass_through_when_clear(self):
        guard = DistanceGuard([_FakeSensor(50.0)], stop_distance_cm=25.0)
        cmd = Command(100, 100)
        self.assertEqual(guard.apply(cmd, now=1.0), cmd)
        self.assertFalse(guard.blocked(now=1.0))

    def test_forces_zero_when_too_close(self):
        guard = DistanceGuard([_FakeSensor(20.0)], stop_distance_cm=25.0)
        out = guard.apply(Command(100, 100), now=1.0)
        self.assertEqual(out.left, 0)
        self.assertEqual(out.right, 0)
        self.assertTrue(guard.blocked(now=1.0))

    def test_holds_stop_for_hold_duration(self):
        sensor = _FakeSensor(20.0)
        guard = DistanceGuard([sensor], stop_distance_cm=25.0, hold_s=0.5)
        # Deteksi halangan di t=1.0
        guard.apply(Command(100, 100), now=1.0)
        # Halangan langsung hilang di t=1.2, tapi masih dalam hold
        sensor.value = 100.0
        out = guard.apply(Command(100, 100), now=1.2)
        self.assertEqual((out.left, out.right), (0, 0))
        # Setelah hold selesai di t=1.6, motor boleh jalan lagi
        out2 = guard.apply(Command(100, 100), now=1.6)
        self.assertEqual((out2.left, out2.right), (100, 100))

    def test_uses_minimum_across_multiple_sensors(self):
        # Kiri jauh (80 cm), tengah dekat (15 cm), kanan tak ada gema (None)
        s1 = _FakeSensor(80.0)
        s2 = _FakeSensor(15.0)
        s3 = _FakeSensor(None)
        guard = DistanceGuard([s1, s2, s3], stop_distance_cm=25.0)
        out = guard.apply(Command(100, 100), now=1.0)
        self.assertEqual((out.left, out.right), (0, 0))
        self.assertEqual(guard.last_distance_cm, 15.0)

    def test_none_does_not_block(self):
        guard = DistanceGuard([_FakeSensor(None)], stop_distance_cm=25.0)
        out = guard.apply(Command(100, 100), now=1.0)
        self.assertEqual((out.left, out.right), (100, 100))
        self.assertIsNone(guard.last_distance_cm)

    def test_close_forwards_to_sensors(self):
        s = _FakeSensor(50.0)
        guard = DistanceGuard([s], stop_distance_cm=25.0)
        guard.close()
        self.assertTrue(s.closed)

    def test_status_payload(self):
        guard = DistanceGuard([_FakeSensor(18.34)], stop_distance_cm=25.0)
        guard.apply(Command(10, 10), now=1.0)
        st = guard.status(now=1.0)
        self.assertTrue(st["enabled"])
        self.assertTrue(st["blocked"])
        self.assertEqual(st["distance_cm"], 18.3)
        self.assertEqual(st["sensors"], 1)


class TestSensorConfig(unittest.TestCase):
    def test_tracked_config_keeps_guard_disabled(self):
        # Default repo harus aman di board tanpa sensor terpasang.
        config = load_config(CONFIG_PATH)
        self.assertFalse(config.sensors.enabled)

    def test_enabled_requires_matching_pins(self):
        base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        base["sensors"] = {"enabled": True, "trig_pins": [12], "echo_pins": []}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump(base), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_enabled_parses_pins_as_tuples(self):
        base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        base["sensors"] = {
            "enabled": True,
            "stop_distance_cm": 20,
            "trig_pins": [12, 20],
            "echo_pins": [16, 21],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump(base), encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config.sensors.trig_pins, (12, 20))
            self.assertEqual(config.sensors.echo_pins, (16, 21))
            self.assertEqual(config.sensors.stop_distance_cm, 20.0)


if __name__ == "__main__":
    unittest.main()
