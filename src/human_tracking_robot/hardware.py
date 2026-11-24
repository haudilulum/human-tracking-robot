"""Hardware abstractions for MX1508 (no ENA/ENB) and SG90 pan servo.

Each MX1508 module drives two channels, so two modules cover four motors.
The module has no ENA/ENB pins and no current limiting, so PWM is applied
directly to the directional pin IN1 (left) / IN3 (right). The paired pin
IN2 / IN4 is a plain digital output that selects direction:

    forward  : IN1 = PWM(duty), IN2 = LOW
    backward : IN1 = LOW,       IN2 = PWM(duty)
    stop     : IN1 = LOW,       IN2 = LOW

The SG90 is driven by a 50 Hz PWM signal; a 0-180 deg angle maps to a
2.5%..12.5% duty cycle (0.5 ms .. 2.5 ms pulse).

The real driver uses ``lgpio`` (pre-installed on recent Raspberry Pi OS).
``--mock`` uses :class:`MockDriver` for web/control testing without GPIO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import ControlConfig, HardwareConfig, ServoConfig


@dataclass
class Command:
    left: int = 0
    right: int = 0
    servo_angle: Optional[int] = None


def constrain(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _signed_magnitude(value: int, invert: bool) -> int:
    return -value if invert else value


def apply_command(cmd: Command, control: ControlConfig, servo_cfg: ServoConfig,
                  current_angle: int) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Return ``(lf_duty, lf_b, lr_duty, lr_b, rf_duty, rf_b, rr_duty, rr_b, angle)``.

    Dengan dua modul MX1508, tiap motor punya kanal sendiri:
    ``lf`` = kiri-depan, ``lr`` = kiri-belakang, ``rf`` = kanan-depan,
    ``rr`` = kanan-belakang. ``*_duty`` adalah PWM 0..255 ke pin IN ganjil,
    ``*_b`` adalah 0/1 untuk pin IN berpasangan (0 = maju, 1 = mundur).
    ``angle`` adalah sudut servo yang sudah di-clamp.
    """
    left_signed = _signed_magnitude(cmd.left, control.left_invert)
    right_signed = _signed_magnitude(cmd.right, control.right_invert)

    def resolve(signed: int) -> tuple[int, int]:
        if signed == 0:
            return 0, 0
        magnitude = constrain(abs(signed), 0, control.max_pwm)
        backward = 1 if signed < 0 else 0
        return magnitude, backward

    # Kiri-depan & kiri-belakang menerima perintah sisi kiri; kanan idem.
    lf_duty, lf_b = resolve(left_signed)
    lr_duty, lr_b = resolve(left_signed)
    rf_duty, rf_b = resolve(right_signed)
    rr_duty, rr_b = resolve(right_signed)

    angle = current_angle
    if cmd.servo_angle is not None:
        angle = constrain(int(round(cmd.servo_angle)), servo_cfg.min_angle, servo_cfg.max_angle)
    return lf_duty, lf_b, lr_duty, lr_b, rf_duty, rf_b, rr_duty, rr_b, angle


def servo_duty_percent(angle: int, servo_cfg: ServoConfig) -> float:
    angle = constrain(int(angle), servo_cfg.min_angle, servo_cfg.max_angle)
    span = servo_cfg.max_angle - servo_cfg.min_angle
    if span <= 0:
        return 7.5
    return 2.5 + (angle - servo_cfg.min_angle) / span * 10.0


def servo_pulse_ms(angle: int, servo_cfg: ServoConfig) -> float:
    return servo_duty_percent(angle, servo_cfg) / 100.0 * (1000.0 / servo_cfg.frequency_hz)


class LgpioDriver:
    """Real driver using ``lgpio`` on Raspberry Pi OS Bookworm or newer.

    ``use_servo=False`` dipakai program tes motor: pin servo tidak diklaim dan
    tidak diberi PWM, jadi SG90 tidak ikut bergerak saat hanya MX1508 diuji.
    """

    def __init__(self, control: ControlConfig, hardware: HardwareConfig,
                 servo_cfg: ServoConfig, use_servo: bool = True) -> None:
        import lgpio  # type: ignore

        self._lgpio = lgpio
        self.control = control
        self.hardware = hardware
        self.servo_cfg = servo_cfg
        self.use_servo = use_servo
        self.current_angle = servo_cfg.center_angle

        self._chip = lgpio.gpiochip_open(0)
        pins = [
            hardware.left_front_pwm_pin,
            hardware.left_front_dir_pin,
            hardware.left_rear_pwm_pin,
            hardware.left_rear_dir_pin,
            hardware.right_front_pwm_pin,
            hardware.right_front_dir_pin,
            hardware.right_rear_pwm_pin,
            hardware.right_rear_dir_pin,
        ]
        if use_servo:
            pins.append(hardware.servo_pin)
        for pin in pins:
            lgpio.gpio_claim_output(self._chip, pin, 0)
        if use_servo:
            lgpio.tx_pwm(self._chip, hardware.servo_pin, servo_cfg.frequency_hz,
                         servo_duty_percent(self.current_angle, servo_cfg))

    def apply(self, cmd: Command) -> Command:
        lg = self._lgpio
        lf_d, lf_b, lr_d, lr_b, rf_d, rf_b, rr_d, rr_b, angle = apply_command(
            cmd, self.control, self.servo_cfg, self.current_angle
        )
        hw = self.hardware
        freq = hw.pwm_frequency_hz
        # Arah tiap motor (pin IN berpasangan).
        lg.gpio_write(self._chip, hw.left_front_dir_pin, lf_b)
        lg.gpio_write(self._chip, hw.left_rear_dir_pin, lr_b)
        lg.gpio_write(self._chip, hw.right_front_dir_pin, rf_b)
        lg.gpio_write(self._chip, hw.right_rear_dir_pin, rr_b)
        # PWM tiap motor.
        for pin, duty in (
            (hw.left_front_pwm_pin, lf_d),
            (hw.left_rear_pwm_pin, lr_d),
            (hw.right_front_pwm_pin, rf_d),
            (hw.right_rear_pwm_pin, rr_d),
        ):
            lg.tx_pwm(self._chip, pin, freq, duty * 100 / 255 if duty > 0 else 0)
        if self.use_servo and cmd.servo_angle is not None:
            self.current_angle = angle
            lg.tx_pwm(self._chip, hw.servo_pin,
                      self.servo_cfg.frequency_hz,
                      servo_duty_percent(angle, self.servo_cfg))
        return cmd

    def stop(self) -> None:
        lg = self._lgpio
        hw = self.hardware
        for pin in (hw.left_front_pwm_pin, hw.left_rear_pwm_pin,
                    hw.right_front_pwm_pin, hw.right_rear_pwm_pin):
            lg.tx_pwm(self._chip, pin, hw.pwm_frequency_hz, 0)
        for pin in (hw.left_front_dir_pin, hw.left_rear_dir_pin,
                    hw.right_front_dir_pin, hw.right_rear_dir_pin):
            lg.gpio_write(self._chip, pin, 0)

    def close(self) -> None:
        self.stop()
        self._lgpio.gpiochip_close(self._chip)


class MockDriver:
    """In-memory driver used for web testing without GPIO hardware."""

    def __init__(self, control: ControlConfig, hardware: HardwareConfig,
                 servo_cfg: ServoConfig, use_servo: bool = True) -> None:
        self.control = control
        self.hardware = hardware
        self.servo_cfg = servo_cfg
        self.use_servo = use_servo
        self.current_angle = servo_cfg.center_angle
        self.last: Command = Command()
        self.state: tuple[int, ...] = (
            0, 0, 0, 0, 0, 0, 0, 0, servo_cfg.center_angle
        )
        self.stops = 0

    def apply(self, cmd: Command) -> Command:
        effective = cmd if self.use_servo else Command(cmd.left, cmd.right)
        self.state = apply_command(effective, self.control, self.servo_cfg, self.current_angle)
        self.current_angle = self.state[8]
        self.last = cmd
        return cmd

    def stop(self) -> None:
        self.stops += 1
        self.state = (0, 0, 0, 0, 0, 0, 0, 0, self.current_angle)
        self.last = Command(servo_angle=self.current_angle)

    def close(self) -> None:
        self.stop()


def build_driver(control: ControlConfig, hardware: HardwareConfig,
                 servo_cfg: ServoConfig, mock: bool, use_servo: bool = True):
    if mock:
        return MockDriver(control, hardware, servo_cfg, use_servo=use_servo)
    try:
        return LgpioDriver(control, hardware, servo_cfg, use_servo=use_servo)
    except Exception as exc:  # pragma: no cover - depends on hardware
        raise RuntimeError(
            "Failed to initialise GPIO hardware. Install lgpio "
            "(sudo apt install python3-lgpio), run on a Raspberry Pi, "
            f"or pass --mock. Original error: {exc}"
        ) from exc
