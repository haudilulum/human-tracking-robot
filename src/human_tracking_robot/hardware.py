"""Kontrol perangkat keras untuk empat motor DC lewat dua modul MX1508.

Each MX1508 module drives two channels, so two modules cover four motors.
The module has no ENA/ENB pins and no current limiting, so PWM is applied
directly to the directional pin IN1 (left) / IN3 (right). The paired pin
IN2 / IN4 is a plain digital output that selects direction:

    forward  : IN1 = PWM(duty), IN2 = LOW
    backward : IN1 = LOW,       IN2 = PWM(duty)
    stop     : IN1 = LOW,       IN2 = LOW

Robot ini tidak memakai servo; tidak ada pin servo yang diklaim atau diberi
PWM, jadi seluruh GPIO yang dipakai hanya delapan pin MX1508.

The real driver uses ``lgpio`` (pre-installed on recent Raspberry Pi OS).
``MockDriver`` dipakai untuk pengujian web/kontrol tanpa GPIO.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ControlConfig, HardwareConfig


@dataclass
class Command:
    left: int = 0
    right: int = 0


def constrain(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _signed_magnitude(value: int, invert: bool) -> int:
    return -value if invert else value


def apply_command(cmd: Command, control: ControlConfig) -> tuple[int, int, int, int, int, int, int, int]:
    """Return ``(lf_duty, lf_b, lr_duty, lr_b, rf_duty, rf_b, rr_duty, rr_b)``.

    Dengan dua modul MX1508, tiap motor punya kanal sendiri:
    ``lf`` = kiri-depan, ``lr`` = kiri-belakang, ``rf`` = kanan-depan,
    ``rr`` = kanan-belakang. ``*_duty`` adalah PWM 0..255 ke pin IN ganjil,
    ``*_b`` adalah 0/1 untuk pin IN berpasangan (0 = maju, 1 = mundur).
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
    return lf_duty, lf_b, lr_duty, lr_b, rf_duty, rf_b, rr_duty, rr_b


class LgpioDriver:
    """Real driver using ``lgpio`` on Raspberry Pi OS Bookworm or newer."""

    def __init__(self, control: ControlConfig, hardware: HardwareConfig) -> None:
        import lgpio  # type: ignore

        self._lgpio = lgpio
        self.control = control
        self.hardware = hardware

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
        for pin in pins:
            lgpio.gpio_claim_output(self._chip, pin, 0)
        # Cermin keadaan terakhir (duty, arah) per kanal, urutan sama dengan
        # MockDriver.state. Dipakai skrip verifikasi fungsional: lgpio tidak
        # menyediakan pembacaan balik duty PWM, jadi nilai yang diperintahkan
        # dicatat di sini dan pin arah tetap dibaca sungguhan lewat gpio_read.
        self.state: tuple[int, int, int, int, int, int, int, int] = (0,) * 8

    def apply(self, cmd: Command) -> Command:
        lg = self._lgpio
        lf_d, lf_b, lr_d, lr_b, rf_d, rf_b, rr_d, rr_b = apply_command(
            cmd, self.control
        )
        hw = self.hardware
        freq = hw.pwm_frequency_hz
        # URUTAN PENTING: PWM ke nol DULU, baru arah, baru PWM baru.
        # Menulis arah selagi PWM lama masih menyala membuat H-bridge MX1508
        # sempat menerima arah baru dengan duty lama - arus rem mendadak dan
        # roda bisa macet. Gejalanya "satu roda tidak mau maju", dan roda mana
        # yang macet tergantung arah terakhirnya.
        for pin in (hw.left_front_pwm_pin, hw.left_rear_pwm_pin,
                    hw.right_front_pwm_pin, hw.right_rear_pwm_pin):
            lg.tx_pwm(self._chip, pin, freq, 0)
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
        self.state = (lf_d, lf_b, lr_d, lr_b, rf_d, rf_b, rr_d, rr_b)
        return cmd

    def dir_levels(self) -> tuple[int, int, int, int]:
        """Baca balik pin arah (kiri-depan, kiri-belakang, kanan-depan, kanan-belakang)."""
        hw = self.hardware
        return tuple(  # type: ignore[return-value]
            self._lgpio.gpio_read(self._chip, pin)
            for pin in (hw.left_front_dir_pin, hw.left_rear_dir_pin,
                        hw.right_front_dir_pin, hw.right_rear_dir_pin)
        )

    def apply_wheel(self, wheel: str, duty: int) -> None:
        """Nyalakan SATU roda saja. Untuk melacak roda yang tidak bergerak.

        apply_command selalu memberi nilai identik ke roda depan dan
        belakang pada sisi yang sama, jadi roda mati di satu sisi mustahil
        dibedakan lewat Command(left, right). Di sini tiap kanal ditulis
        sendiri.
        """
        lg = self._lgpio
        hw = self.hardware
        pins = {
            "kiri-depan": (hw.left_front_pwm_pin, hw.left_front_dir_pin),
            "kiri-belakang": (hw.left_rear_pwm_pin, hw.left_rear_dir_pin),
            "kanan-depan": (hw.right_front_pwm_pin, hw.right_front_dir_pin),
            "kanan-belakang": (hw.right_rear_pwm_pin, hw.right_rear_dir_pin),
        }
        pwm_pin, dir_pin = pins[wheel]
        magnitude = constrain(abs(duty), 0, self.control.max_pwm)
        freq = hw.pwm_frequency_hz
        lg.tx_pwm(self._chip, pwm_pin, freq, 0)
        lg.gpio_write(self._chip, dir_pin, 1 if duty < 0 else 0)
        lg.tx_pwm(self._chip, pwm_pin, freq, magnitude * 100 / 255)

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

    def __init__(self, control: ControlConfig, hardware: HardwareConfig) -> None:
        self.control = control
        self.hardware = hardware
        self.last: Command = Command()
        self.state: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
        self.stops = 0

    def apply(self, cmd: Command) -> Command:
        self.state = apply_command(cmd, self.control)
        self.last = cmd
        return cmd

    def stop(self) -> None:
        self.stops += 1
        self.state = (0, 0, 0, 0, 0, 0, 0, 0)
        self.last = Command()

    def close(self) -> None:
        self.stop()


def build_driver(control: ControlConfig, hardware: HardwareConfig, mock: bool):
    if mock:
        return MockDriver(control, hardware)
    try:
        return LgpioDriver(control, hardware)
    except Exception as exc:  # pragma: no cover - depends on hardware
        raise RuntimeError(
            "Failed to initialise GPIO hardware. Install lgpio "
            "(sudo apt install python3-lgpio), run on a Raspberry Pi, "
            f"or pass --mock. Original error: {exc}"
        ) from exc
