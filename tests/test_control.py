import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.config import load_config
from human_tracking_robot.control import Detection, TargetController
from human_tracking_robot.hardware import Command, MockDriver, apply_command


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def build_controller():
    config = load_config(CONFIG_PATH)
    return TargetController(config.control, config.servo)


class ApplyCommandTest(unittest.TestCase):
    def setUp(self):
        self.control = load_config(CONFIG_PATH).control
        self.servo = load_config(CONFIG_PATH).servo

    def test_zero_stops_motor(self):
        state = apply_command(Command(), self.control, self.servo, 90)
        self.assertEqual((0, 0, 0, 0, 0, 0, 0, 0, 90), state)

    def test_small_pwm_is_preserved(self):
        state = apply_command(Command(left=1, right=1), self.control, self.servo, 90)
        # Human tracking memakai duty yang diperintahkan; deadband ditentukan
        # oleh motor/driver, bukan dipaksakan oleh software.
        self.assertEqual(state[0], 1)  # left-front duty
        self.assertEqual(state[2], 1)  # left-rear duty
        self.assertEqual(state[4], 1)  # right-front duty
        self.assertEqual(state[6], 1)  # right-rear duty
        self.assertEqual(state[1], 0)
        self.assertEqual(state[3], 0)
        self.assertEqual(state[5], 0)
        self.assertEqual(state[7], 0)

    def test_negative_drives_backward(self):
        state = apply_command(Command(left=-120, right=-120), self.control, self.servo, 90)
        self.assertEqual(state[0], 120)
        self.assertEqual(state[1], 1)  # left-front backward
        self.assertEqual(state[2], 120)
        self.assertEqual(state[3], 1)  # left-rear backward
        self.assertEqual(state[4], 120)
        self.assertEqual(state[5], 1)  # right-front backward
        self.assertEqual(state[6], 120)
        self.assertEqual(state[7], 1)  # right-rear backward

    def test_duty_never_exceeds_max(self):
        state = apply_command(Command(left=10_000, right=10_000), self.control, self.servo, 90)
        self.assertEqual(state[0], self.control.max_pwm)
        self.assertEqual(state[4], self.control.max_pwm)

    def test_invert_flips_direction(self):
        forward = apply_command(Command(left=120), self.control, self.servo, 90)
        control_inverted = load_config(CONFIG_PATH).control
        control_inverted.left_invert = True
        inverted = apply_command(Command(left=120), control_inverted, self.servo, 90)
        self.assertEqual(inverted[1], 1 - forward[1])

    def test_servo_angle_is_clamped(self):
        state = apply_command(Command(servo_angle=999), self.control, self.servo, 90)
        self.assertEqual(state[8], self.servo.max_angle)
        state = apply_command(Command(servo_angle=-50), self.control, self.servo, 90)
        self.assertEqual(state[8], self.servo.min_angle)


class TargetControllerTest(unittest.TestCase):
    def test_no_lock_no_command(self):
        controller = build_controller()
        cmd, target = controller.command([], frame_width=640, now=0.0)
        self.assertEqual(cmd.left, 0)
        self.assertEqual(cmd.right, 0)
        self.assertIsNone(target)

    def test_lost_target_stops_motors(self):
        controller = build_controller()
        controller.lock(200, 100, 80, 200)
        controller.last_seen_at = 0.0
        cmd, _ = controller.command([], frame_width=640, now=10.0)
        self.assertEqual(cmd.left, 0)
        self.assertEqual(cmd.right, 0)
        self.assertIsNotNone(cmd.servo_angle)

    def test_target_left_of_center_turns_left(self):
        controller = build_controller()
        controller.lock(30, 100, 80, 200)
        cmd, target = controller.command(
            [Detection(30, 100, 80, 200, 1.0)], frame_width=640, now=controller.last_seen_at + 0.1
        )
        self.assertLess(cmd.left, 0)
        self.assertGreater(cmd.right, 0)
        self.assertIsNotNone(target)

    def test_target_right_of_center_turns_right(self):
        controller = build_controller()
        controller.lock(560, 100, 80, 200)
        cmd, _ = controller.command(
            [Detection(560, 100, 80, 200, 1.0)], frame_width=640, now=controller.last_seen_at + 0.1
        )
        self.assertGreater(cmd.left, 0)
        self.assertLess(cmd.right, 0)

    def test_target_too_close_backs_off(self):
        controller = build_controller()
        # centered horizontally, but very tall -> too close
        controller.lock(280, 0, 80, 600)
        cmd, _ = controller.command(
            [Detection(280, 0, 80, 600, 1.0)],
            frame_width=640,
            now=controller.last_seen_at + 0.1,
        )
        self.assertLess(cmd.left, 0)
        self.assertEqual(cmd.left, cmd.right)

    def test_unlock_stops(self):
        controller = build_controller()
        driver = MockDriver(load_config(CONFIG_PATH).control,
                            load_config(CONFIG_PATH).hardware,
                            load_config(CONFIG_PATH).servo)
        controller.lock(200, 100, 80, 200)
        controller.unlock()
        driver.stop()
        self.assertEqual(driver.state[0], 0)
        self.assertEqual(driver.state[2], 0)

    def test_captured_frame_is_resized_to_process_resolution(self):
        import numpy as np
        from unittest.mock import MagicMock, patch
        from human_tracking_robot.camera import CameraService

        config = load_config(CONFIG_PATH)
        # Bypass __init__ (which builds a real detector) and inject fakes.
        service = CameraService.__new__(CameraService)
        service.config = config
        service.mock = False
        service._detector = None  # skip real detection
        import threading
        service._lock = threading.Lock()
        service._latest_frame = None
        service._latest_jpeg = None
        service._detections = []
        native = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = MagicMock()
        fake_cap.read.return_value = (True, native)
        service._cap = fake_cap
        with patch.object(service, "_encode", return_value=b""):
            service._tick()
        frame = service._latest_frame
        self.assertEqual(frame.shape, (config.camera.process_height, config.camera.process_width, 3))


class ServoPanTest(unittest.TestCase):
    def test_servo_turns_toward_target_side(self):
        controller = build_controller()
        controller.lock(560, 100, 80, 200)  # target di kanan frame
        cmd, _ = controller.command(
            [Detection(560, 100, 80, 200, 1.0)],
            frame_width=640,
            now=controller.last_seen_at + 0.1,
        )
        self.assertIsNotNone(cmd.servo_angle)
        self.assertGreater(cmd.servo_angle, controller.servo.center_angle)

        left = build_controller()
        left.lock(30, 100, 80, 200)
        cmd_left, _ = left.command(
            [Detection(30, 100, 80, 200, 1.0)],
            frame_width=640,
            now=left.last_seen_at + 0.1,
        )
        self.assertLess(cmd_left.servo_angle, left.servo.center_angle)

    def test_servo_moves_one_step_per_command(self):
        controller = build_controller()
        controller.lock(600, 100, 40, 200)  # jauh di kanan -> sudut maksimum
        step = controller.servo.degrees_per_frame
        cmd, _ = controller.command(
            [Detection(600, 100, 40, 200, 1.0)],
            frame_width=640,
            now=controller.last_seen_at + 0.1,
        )
        self.assertLessEqual(cmd.servo_angle, controller.servo.center_angle + step)

    def test_servo_returns_to_center_after_target_lost(self):
        controller = build_controller()
        controller.lock(600, 100, 40, 200)
        controller.servo_angle = controller.servo.max_angle
        controller.last_seen_at = 0.0
        cmd, _ = controller.command([], frame_width=640, now=10.0)
        self.assertEqual(cmd.left, 0)
        self.assertGreaterEqual(cmd.servo_angle, controller.servo.max_angle - controller.servo.degrees_per_frame)

    def test_servo_invert_flips_direction(self):
        config = load_config(CONFIG_PATH)
        config.servo.invert = True
        controller = TargetController(config.control, config.servo)
        controller.lock(560, 100, 80, 200)
        cmd, _ = controller.command(
            [Detection(560, 100, 80, 200, 1.0)],
            frame_width=640,
            now=controller.last_seen_at + 0.1,
        )
        self.assertLess(cmd.servo_angle, controller.servo.center_angle)


class MockDriverTest(unittest.TestCase):
    def test_stop_increments_counter(self):
        config = load_config(CONFIG_PATH)
        driver = MockDriver(config.control, config.hardware, config.servo)
        driver.apply(Command(left=1, right=1))
        # Duty kecil tetap dipertahankan apa adanya.
        self.assertEqual(driver.state[0], 1)
        self.assertEqual(driver.state[2], 1)
        self.assertEqual(driver.state[4], 1)
        self.assertEqual(driver.state[6], 1)
        driver.stop()
        self.assertEqual(driver.stops, 1)
        self.assertEqual(driver.state, (0, 0, 0, 0, 0, 0, 0, 0, 90))


class EntryPointTest(unittest.TestCase):
    def test_mock_motors_keeps_real_camera(self):
        from human_tracking_robot.__main__ import parse_args

        args = parse_args(["--mock-motors", "--camera", "1"])
        self.assertTrue(args.mock_motors)
        self.assertFalse(args.mock)
        self.assertEqual(args.camera, 1)


class DetectorModelAvailabilityTest(unittest.TestCase):
    def test_missing_model_raises_actionable_error(self):
        import human_tracking_robot.detector as detector_module

        missing = "/tmp/definitely-missing-person-detector.onnx"
        with self.assertRaises(detector_module.DetectorUnavailableError) as ctx:
            detector_module.load_model_net(missing)

        message = str(ctx.exception)
        self.assertIn("Model deteksi tidak ditemukan", message)
        self.assertIn("download_model.py", message)


class ConfigTest(unittest.TestCase):
    def test_load_default(self):
        config = load_config(CONFIG_PATH)
        self.assertEqual(config.hardware.left_front_pwm_pin, 17)
        self.assertEqual(config.hardware.left_front_dir_pin, 27)
        self.assertEqual(config.hardware.left_rear_pwm_pin, 22)
        self.assertEqual(config.hardware.left_rear_dir_pin, 23)
        self.assertEqual(config.hardware.right_front_pwm_pin, 5)
        self.assertEqual(config.hardware.right_front_dir_pin, 6)
        self.assertEqual(config.hardware.right_rear_pwm_pin, 13)
        self.assertEqual(config.hardware.right_rear_dir_pin, 19)
        self.assertEqual(config.servo.pin, 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
