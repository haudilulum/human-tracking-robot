"""Unit tests untuk modul pengaman jarak (DistanceGuard)."""

import tempfile
import threading
import time
import unittest
from pathlib import Path

import yaml

from human_tracking_robot.config import load_config
from human_tracking_robot.hardware import Command
from human_tracking_robot.safety import AVOID_RAMP_S, DistanceGuard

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

    def test_avoid_pwm_ramps_instead_of_jumping(self):
        """Menghindar harus naik bertahap, bukan PWM penuh sejak langkah awal.

        PWM penuh seketika membuat robot berputar lebih cepat daripada laju
        deteksi, sehingga target keluar bidang pandang dan lock hilang.
        """
        sensor = _FakeSensor(20.0)
        guard = DistanceGuard([sensor], stop_distance_cm=25.0, hold_s=0.4,
                              avoid_pwm=55, turn_pwm_floor=40)
        guard.apply(Command(100, 100), now=1.0)          # mulai berhenti
        awal = guard.apply(Command(100, 100), now=1.5)   # mulai menghindar
        self.assertTrue(guard.avoiding())
        self.assertLess(abs(awal.left), 55)              # belum PWM penuh
        self.assertGreaterEqual(abs(awal.left), 40)      # tapi sudah bergerak
        penuh = guard.apply(Command(100, 100), now=3.0)  # ramp selesai
        self.assertEqual(abs(penuh.left), 55)

    def test_avoid_floor_prevents_dead_motor(self):
        """Ramp tidak boleh turun di bawah turn_pwm_floor (motor jadi diam)."""
        guard = DistanceGuard([_FakeSensor(20.0)], stop_distance_cm=25.0,
                              hold_s=0.1, avoid_pwm=80, turn_pwm_floor=40)
        guard.apply(Command(100, 100), now=1.0)
        out = guard.apply(Command(100, 100), now=1.15)
        self.assertGreaterEqual(abs(out.left), 40)

    def test_status_payload(self):
        guard = DistanceGuard([_FakeSensor(18.34)], stop_distance_cm=25.0)
        guard.apply(Command(10, 10), now=1.0)
        st = guard.status(now=1.0)
        self.assertTrue(st["enabled"])
        self.assertTrue(st["blocked"])
        self.assertEqual(st["distance_cm"], 18.3)
        self.assertEqual(st["sensors"], 1)


class TestThreeSensors(unittest.TestCase):
    """Tiga sensor kiri/tengah/kanan dengan ambang per sensor."""

    def make(self, kiri, tengah, kanan, **kwargs):
        sensors = [_FakeSensor(kiri), _FakeSensor(tengah), _FakeSensor(kanan)]
        guard = DistanceGuard(sensors, stop_distance_cm=25.0,
                              stop_distances_cm=[18, 25, 18],
                              inter_read_s=0, **kwargs)
        return guard, sensors

    def test_side_threshold_smaller_than_center(self):
        # 22 cm di samping masih di atas ambang samping (18) -> jalan terus.
        guard, _ = self.make(22.0, 80.0, 22.0)
        out = guard.apply(Command(100, 100), now=1.0)
        self.assertEqual((out.left, out.right), (100, 100))
        # 22 cm di tengah sudah di bawah ambang tengah (25) -> stop.
        guard, _ = self.make(80.0, 22.0, 80.0)
        out = guard.apply(Command(100, 100), now=1.0)
        self.assertEqual((out.left, out.right), (0, 0))
        self.assertEqual(guard.triggered_by, "tengah")

    def test_reports_which_sensor_triggered(self):
        guard, _ = self.make(80.0, 90.0, 12.0)
        guard.apply(Command(100, 100), now=1.0)
        st = guard.status(now=1.0)
        self.assertTrue(st["blocked"])
        self.assertEqual(st["triggered_by"], "kanan")
        self.assertEqual(st["order"], ["kiri", "tengah", "kanan"])
        self.assertEqual(st["distances"], {"kiri": 80.0, "tengah": 90.0, "kanan": 12.0})
        self.assertEqual(st["thresholds_cm"], {"kiri": 18.0, "tengah": 25.0, "kanan": 18.0})

    def test_reverse_allowed_but_turn_blocked(self):
        guard, _ = self.make(80.0, 10.0, 80.0)
        back = guard.apply(Command(-90, -90), now=1.0)
        self.assertEqual((back.left, back.right), (-90, -90))
        spin = guard.apply(Command(-85, 85), now=1.0)
        self.assertEqual((spin.left, spin.right), (0, 0))

    def test_reverse_can_be_blocked_too(self):
        guard, _ = self.make(80.0, 10.0, 80.0, allow_reverse=False)
        back = guard.apply(Command(-90, -90), now=1.0)
        self.assertEqual((back.left, back.right), (0, 0))

    def test_threshold_count_must_match_sensors(self):
        with self.assertRaises(ValueError):
            DistanceGuard([_FakeSensor(50.0)] * 3, 25.0, stop_distances_cm=[18, 25])

    def test_sensor_exception_reported_not_fatal(self):
        class Broken:
            def read_cm(self):
                raise OSError("gpio busy")

        guard = DistanceGuard([_FakeSensor(80.0), Broken(), _FakeSensor(80.0)],
                              25.0, inter_read_s=0)
        out = guard.apply(Command(100, 100), now=1.0)
        self.assertEqual((out.left, out.right), (100, 100))
        self.assertIn("tengah", guard.status(now=1.0)["error"])

    def test_stale_readings_force_stop(self):
        # Thread "jalan" tapi tidak pernah memperbarui -> data basi -> stop.
        guard, _ = self.make(80.0, 80.0, 80.0)
        guard.poll(now=1.0)
        # Tanpa poll baru: masih segar 0,2 s kemudian, basi setelah >0,5 s.
        self.assertFalse(guard.stale(now=1.2))
        self.assertTrue(guard.stale(now=2.0))
        self.assertTrue(guard.status(now=2.0)["stale"])

    def test_apply_with_thread_uses_cache_and_stops_when_stale(self):
        # Thread pembaca macet: apply tidak boleh membaca sendiri dan harus stop
        # begitu data basi.
        guard, sensors = self.make(80.0, 80.0, 80.0)
        guard.poll(now=1.0)
        guard._thread = threading.Thread(target=lambda: None)
        try:
            sensors[1].value = 5.0  # tidak terbaca karena apply tidak poll
            out = guard.apply(Command(100, 100), now=1.2)
            self.assertEqual((out.left, out.right), (100, 100))
            out = guard.apply(Command(100, 100), now=2.0)
            self.assertEqual((out.left, out.right), (0, 0))
        finally:
            guard._thread = None

    def test_background_thread_updates_readings(self):
        guard, sensors = self.make(80.0, 80.0, 80.0)
        guard.start()
        try:
            deadline = time.monotonic() + 1.0
            sensors[1].value = 10.0
            while time.monotonic() < deadline and guard.triggered_by != "tengah":
                time.sleep(0.01)
            self.assertEqual(guard.triggered_by, "tengah")
            out = guard.apply(Command(100, 100))
            self.assertEqual((out.left, out.right), (0, 0))
        finally:
            guard.close()
        self.assertTrue(all(s.closed for s in sensors))


class TestSensorConfig(unittest.TestCase):
    def test_tracked_config_enables_guard(self):
        # Sensor sudah terpasang + dites di Pi; pengaman aktif secara default.
        config = load_config(CONFIG_PATH)
        self.assertTrue(config.sensors.enabled)

    def test_tracked_config_describes_three_sensors(self):
        sensors = load_config(CONFIG_PATH).sensors
        self.assertEqual(sensors.labels, ("kiri", "tengah", "kanan"))
        self.assertEqual(len(sensors.trig_pins), 3)
        self.assertEqual(len(sensors.echo_pins), 3)
        self.assertEqual(len(sensors.stop_distances_cm), 3)

    def _load_with(self, sensors_block):
        base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        base["sensors"] = sensors_block
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.yaml"
        path.write_text(yaml.safe_dump(base), encoding="utf-8")
        return load_config(path)

    def test_tracked_three_sensor_block_is_valid_when_enabled(self):
        base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        block = dict(base["sensors"], enabled=True)
        sensors = self._load_with(block).sensors
        self.assertEqual(sensors.trig_pins, (12, 20, 26))
        self.assertEqual(sensors.echo_pins, (16, 21, 25))

    def test_rejects_pin_used_by_motor(self):
        with self.assertRaises(ValueError) as ctx:
            self._load_with({"enabled": True, "trig_pins": [17, 20, 26],
                             "echo_pins": [16, 21, 25]})
        self.assertIn("17", str(ctx.exception))

    def test_rejects_duplicate_pins(self):
        with self.assertRaises(ValueError):
            self._load_with({"enabled": True, "trig_pins": [12, 20, 26],
                             "echo_pins": [16, 21, 12]})

    def test_rejects_threshold_count_mismatch(self):
        with self.assertRaises(ValueError):
            self._load_with({"enabled": True, "trig_pins": [12, 20, 26],
                             "echo_pins": [16, 21, 25], "stop_distances_cm": [18, 25]})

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



class TestAvoidance(unittest.TestCase):
    """Setelah hold_s, robot menghindar (belok sisi bebas), bukan diam terus."""

    def make(self, kiri, tengah, kanan, **kwargs):
        sensors = [_FakeSensor(kiri), _FakeSensor(tengah), _FakeSensor(kanan)]
        kwargs.setdefault("hold_s", 0.2)
        kwargs.setdefault("avoid_pwm", 70)
        kwargs.setdefault("turn_pwm_floor", 40)
        guard = DistanceGuard(sensors, stop_distance_cm=25.0,
                              stop_distances_cm=[18, 25, 18],
                              inter_read_s=0, **kwargs)
        return guard, sensors

    def advance(self, guard, cmd, start, detik):
        """Maju bertahap seperti loop kontrol nyata (langkah < hold_s).

        apply() memanggil poll() yang memperbarui _blocked_until; lompatan
        waktu besar membuat hold terpicu ulang dan ramp menghindar mulai dari
        nol lagi. Loop nyata memanggil tiap ~0,08 s, jadi uji pun begitu.
        """
        out = cmd
        t = start
        while t < start + detik - 1e-9:
            t = min(t + 0.1, start + detik)
            out = guard.apply(cmd, now=t)
        return out, t

    def test_stop_first_then_avoid_toward_free_side(self):
        guard, _ = self.make(80.0, 15.0, 70.0)
        # Halangan di tengah: berhenti dulu selama hold_s.
        out = guard.apply(Command(100, 100), now=1.0)
        self.assertEqual((out.left, out.right), (0, 0))
        self.assertFalse(guard.avoiding())
        # Setelah hold lewat: mulai menghindar, arah kiri (sisi lebih bebas),
        # tapi PWM masih naik bertahap (ramp), belum 70.
        out, t = self.advance(guard, Command(100, 100), 1.2, 0.1)
        self.assertTrue(guard.avoiding())
        self.assertLess(out.left, 0)          # kiri mundur = belok kiri
        self.assertGreater(out.right, 0)
        self.assertLess(abs(out.left), 70)    # belum PWM penuh
        # Ramp selesai (AVOID_RAMP_S): baru PWM penuh.
        out, _ = self.advance(guard, Command(100, 100), t, AVOID_RAMP_S + 0.1)
        self.assertEqual((out.left, out.right), (-70, 70))

    def test_turns_right_when_right_is_freer(self):
        guard, _ = self.make(10.0, 15.0, 80.0)
        guard.apply(Command(100, 100), now=1.0)
        out, _ = self.advance(guard, Command(100, 100), 1.0, 0.2 + AVOID_RAMP_S + 0.1)
        self.assertEqual((out.left, out.right), (70, -70))

    def test_avoid_persists_until_front_clear(self):
        # Halangan tengah bergeser ke 30 cm: di atas ambang (25) tapi di bawah
        # ambang + margin (35) -> tetap menghindar, jangan langsung maju lagi.
        guard, sensors = self.make(80.0, 15.0, 70.0)
        guard.apply(Command(100, 100), now=1.0)
        _, penuh = self.advance(guard, Command(100, 100), 1.0,
                                0.2 + AVOID_RAMP_S + 0.1)
        sensors[1].value = 30.0
        out, _ = self.advance(guard, Command(100, 100), penuh, 0.3)
        self.assertEqual((out.left, out.right), (-70, 70))
        # Tengah 40 cm > 35 -> jalur depan bersih -> kontrol normal lagi.
        sensors[1].value = 40.0
        out = guard.apply(Command(100, 100), now=1.8)
        self.assertEqual((out.left, out.right), (100, 100))
        self.assertFalse(guard.avoiding())

    def test_dead_end_reverses_away(self):
        guard, _ = self.make(5.0, 10.0, 5.0)
        guard.apply(Command(100, 100), now=1.0)
        out, _ = self.advance(guard, Command(100, 100), 1.0, 0.2 + AVOID_RAMP_S + 0.1)
        self.assertEqual((out.left, out.right), (-70, -70))

    def test_dead_end_without_reverse_stops(self):
        guard, _ = self.make(5.0, 10.0, 5.0, allow_reverse=False)
        guard.apply(Command(100, 100), now=1.0)
        out = guard.apply(Command(100, 100), now=1.3)
        self.assertEqual((out.left, out.right), (0, 0))

    def test_missing_echo_counts_as_free_side(self):
        # Kiri tidak bergema (None = jauh), kanan masih tertutup -> belok kiri.
        guard, _ = self.make(None, 15.0, 12.0)
        guard.apply(Command(100, 100), now=1.0)
        out, _ = self.advance(guard, Command(100, 100), 1.0, 0.2 + AVOID_RAMP_S + 0.1)
        self.assertEqual((out.left, out.right), (-70, 70))

    def test_stale_data_never_turns(self):
        # Data basi lebih berbahaya daripada diam: stop, jangan belok buta.
        guard, _ = self.make(80.0, 15.0, 70.0)
        guard.apply(Command(100, 100), now=1.0)
        guard._thread = threading.Thread(target=lambda: None)  # apply tidak poll
        try:
            guard._last_poll = 0.0  # paksa data basi
            out = guard.apply(Command(100, 100), now=2.0)
            self.assertEqual((out.left, out.right), (0, 0))
        finally:
            guard._thread = None

    def test_no_avoidance_without_forward_intent(self):
        # Kontroler memerintahkan berhenti -> guard tidak perlu menghindar.
        guard, _ = self.make(80.0, 15.0, 70.0)
        out = guard.apply(Command(0, 0), now=1.0)
        self.assertEqual((out.left, out.right), (0, 0))
        out = guard.apply(Command(0, 0), now=1.3)
        self.assertEqual((out.left, out.right), (0, 0))
        self.assertFalse(guard.avoiding())

    def test_status_reports_mode(self):
        guard, _ = self.make(80.0, 15.0, 70.0)
        self.assertEqual(guard.status(now=1.0)["mode"], "aman")
        guard.apply(Command(100, 100), now=1.0)
        self.assertEqual(guard.status(now=1.0)["mode"], "berhenti")
        guard.apply(Command(100, 100), now=1.3)
        self.assertEqual(guard.status(now=1.3)["mode"], "menghindar")

if __name__ == "__main__":
    unittest.main()
