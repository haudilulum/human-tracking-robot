"""Tes unit driver GPIO: hanya delapan pin MX1508, tanpa pin servo."""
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


class MotorDriverTest(unittest.TestCase):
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

    def _expected_pins(self):
        hw = self.config.hardware
        return {
            hw.left_front_pwm_pin,
            hw.left_front_dir_pin,
            hw.left_rear_pwm_pin,
            hw.left_rear_dir_pin,
            hw.right_front_pwm_pin,
            hw.right_front_dir_pin,
            hw.right_rear_pwm_pin,
            hw.right_rear_dir_pin,
        }

    def test_driver_claims_exactly_the_motor_pins(self):
        LgpioDriver(self.config.control, self.config.hardware)
        self.assertEqual(sorted(self.fake.claimed), sorted(self._expected_pins()))
        self.assertEqual(len(self.fake.claimed), 8)

    def test_no_servo_pin_is_claimed_or_given_pwm(self):
        # Pin 12 dulu dipakai servo; sekarang tidak boleh disentuh sama sekali.
        driver = LgpioDriver(self.config.control, self.config.hardware)
        self.assertNotIn(12, self.fake.claimed)
        driver.apply(Command(60, 60))
        self.assertFalse(any(pin == 12 for pin, _, _ in self.fake.pwm))

    def test_driver_drives_four_motor_channels(self):
        driver = LgpioDriver(self.config.control, self.config.hardware)
        driver.apply(Command(60, 60))
        pins = {pin for pin, _, _ in self.fake.pwm}
        hw = self.config.hardware
        self.assertEqual(
            pins,
            {
                hw.left_front_pwm_pin,
                hw.left_rear_pwm_pin,
                hw.right_front_pwm_pin,
                hw.right_rear_pwm_pin,
            },
        )

    def test_mock_driver_state_has_no_servo_angle(self):
        driver = MockDriver(self.config.control, self.config.hardware)
        driver.apply(Command(50, 50))
        self.assertEqual(len(driver.state), 8)
        self.assertEqual(driver.state[0], 50)
        self.assertEqual(driver.state[4], 50)


if __name__ == "__main__":
    unittest.main()
