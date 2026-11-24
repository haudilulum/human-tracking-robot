"""Tes unit terisolasi untuk jalur GPIO motor tanpa menggerakkan servo."""
import sys
import types
import unittest
from pathlib import Path

from human_tracking_robot.config import load_config
from human_tracking_robot.hardware import Command, LgpioDriver, MockDriver


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


class FakeLgpio(types.ModuleType):
    def __init__(self):
        super().__init__("lgpio")
        self.claimed = []
        self.pwm = []
        self.writes = []
        self.closed = 0

    def gpiochip_open(self, chip):
        return chip

    def gpio_claim_output(self, chip, pin, level):
        self.claimed.append(pin)

    def gpio_write(self, chip, pin, level):
        self.writes.append((pin, level))

    def tx_pwm(self, chip, pin, freq, duty):
        self.pwm.append((pin, freq, duty))

    def gpiochip_close(self, chip):
        self.closed += 1


class MotorOnlyDriverTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeLgpio()
        self._saved = sys.modules.get("lgpio")
        sys.modules["lgpio"] = self.fake
        self.config = load_config(CONFIG_PATH)

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("lgpio", None)
        else:
            sys.modules["lgpio"] = self._saved

    def test_motor_only_driver_does_not_claim_or_drive_servo_pin(self):
        driver = LgpioDriver(self.config.control, self.config.hardware,
                             self.config.servo, use_servo=False)
        self.assertNotIn(self.config.hardware.servo_pin, self.fake.claimed)
        self.assertFalse(any(pin == self.config.hardware.servo_pin
                             for pin, _, _ in self.fake.pwm))

        driver.apply(Command(60, 60, servo_angle=170))
        self.assertFalse(any(pin == self.config.hardware.servo_pin
                             for pin, _, _ in self.fake.pwm))

    def test_motor_only_driver_still_drives_four_motor_channels(self):
        driver = LgpioDriver(self.config.control, self.config.hardware,
                             self.config.servo, use_servo=False)
        driver.apply(Command(60, 60))
        pins = {pin for pin, _, _ in self.fake.pwm}
        self.assertEqual(
            pins,
            {
                self.config.hardware.left_front_pwm_pin,
                self.config.hardware.left_rear_pwm_pin,
                self.config.hardware.right_front_pwm_pin,
                self.config.hardware.right_rear_pwm_pin,
            },
        )

    def test_default_driver_keeps_existing_servo_behaviour(self):
        LgpioDriver(self.config.control, self.config.hardware, self.config.servo)
        self.assertIn(self.config.hardware.servo_pin, self.fake.claimed)
        self.assertTrue(any(pin == self.config.hardware.servo_pin
                            for pin, _, _ in self.fake.pwm))

    def test_mock_motor_only_does_not_change_servo_angle(self):
        driver = MockDriver(self.config.control, self.config.hardware,
                            self.config.servo, use_servo=False)
        driver.apply(Command(50, 50, servo_angle=170))
        self.assertEqual(driver.state[8], self.config.servo.center_angle)
        self.assertEqual(driver.state[0], 50)


if __name__ == "__main__":
    unittest.main()
