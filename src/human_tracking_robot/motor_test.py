"""Program uji manual untuk motor MX1508 dan servo.

Jalankan langsung di Raspberry Pi, bukan layanan tracking:
    sudo .venv/bin/python -m src.human_tracking_robot.motor_test --help
    sudo .venv/bin/python -m src.human_tracking_robot.motor_test --motor forward

Setiap langkah gerak berdurasi singkat lalu ada jeda netral. Ctrl+C langsung
mengirim perintah berhenti. Jalankan roda menggantung / robot di atas penyangga.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Protocol

from .config import load_config
from .hardware import Command, LgpioDriver, MockDriver


@dataclass(frozen=True)
class Step:
    label: str
    left: int = 0
    right: int = 0
    seconds: float = 0.25
    servo_angle: Optional[int] = None


class Driver(Protocol):
    def apply(self, cmd: Command) -> Command: ...
    def stop(self) -> None: ...


def build_steps(kind: str, duty: int, seconds: float, pause: float,
                max_pwm: int) -> list[Step]:
    """Bangun urutan tes yang dibatasi waktunya, berakhir dalam kondisi stop."""
    if duty < 1:
        raise ValueError("duty minimal 1")
    duty = min(duty, max_pwm)  # jangan pernah melebihi batas PWM config
    if seconds <= 0 or pause < 0:
        raise ValueError("durasi harus > 0 dan jeda tidak boleh negatif")

    patterns = {
        "forward": [("maju", duty, duty)],
        "backward": [("mundur", -duty, -duty)],
        "left": [("roda kiri", duty, 0)],
        "right": [("roda kanan", 0, duty)],
        "spin-left": [("putar kiri", -duty, duty)],
        "spin-right": [("putar kanan", duty, -duty)],
        "all": [
            ("maju", duty, duty),
            ("roda kiri", duty, 0),
            ("roda kanan", 0, duty),
            ("putar kanan", duty, -duty),
            ("putar kiri", -duty, duty),
            ("mundur", -duty, -duty),
        ],
    }
    if kind not in patterns:
        raise ValueError(f"jenis tes tidak dikenal: {kind}")

    result: list[Step] = []
    for label, left, right in patterns[kind]:
        result.append(Step(label, left, right, seconds))
        result.append(Step("berhenti", 0, 0, pause))
    return result


def servo_steps(min_angle: int, max_angle: int, center_angle: int,
                seconds: float) -> list[Step]:
    if not min_angle <= center_angle <= max_angle:
        raise ValueError("center_angle harus berada di antara min_angle dan max_angle")
    if seconds <= 0:
        raise ValueError("durasi servo harus > 0")
    return [
        Step("servo tengah", 0, 0, seconds, center_angle),
        Step("servo minimum", 0, 0, seconds, min_angle),
        Step("servo maksimum", 0, 0, seconds, max_angle),
        Step("servo kembali tengah", 0, 0, seconds, center_angle),
    ]


def run(steps: Iterable[Step], driver: Driver,
        sleep: Callable[[float], None] = time.sleep,
        notify: Callable[[str], None] = print) -> None:
    """Jalankan langkah dan pastikan motor dihentikan saat selesai/interupsi."""
    try:
        for step in steps:
            notify(f"{step.label}: kiri={step.left:+d} kanan={step.right:+d}"
                   + (f" servo={step.servo_angle}°" if step.servo_angle is not None else ""))
            driver.apply(Command(step.left, step.right, step.servo_angle))
            sleep(step.seconds)
    finally:
        try:
            driver.apply(Command(0, 0))
        finally:
            driver.stop()
        notify("STOP: semua motor dihentikan")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tes manual motor MX1508 / servo SG90")
    parser.add_argument("--config", default="config.yaml", help="file konfigurasi robot")
    parser.add_argument("--motor", choices=("forward", "backward", "left", "right", "spin-left", "spin-right", "all"),
                        help="uji arah motor; default hanya stop")
    parser.add_argument("--servo", action="store_true", help="sweep servo di batas config")
    parser.add_argument("--duty", type=int, default=50, help="PWM awal 1..max_pwm (default 50)")
    parser.add_argument("--seconds", type=float, default=0.5, help="durasi tiap gerak (default 0.5 s)")
    parser.add_argument("--pause", type=float, default=0.5, help="jeda netral antar gerak")
    parser.add_argument("--yes", action="store_true", help="lewati konfirmasi, pakai hanya saat aman")
    parser.add_argument("--mock", action="store_true", help="cetak urutan tanpa menyentuh GPIO")
    args = parser.parse_args(argv)

    if not args.motor and not args.servo:
        parser.print_help()
        print("\nTanpa --motor/--servo, tidak ada gerakan.")
        return 0
    if args.seconds <= 0 or args.pause < 0:
        parser.error("--seconds harus > 0 dan --pause tidak boleh negatif")

    cfg = load_config(args.config)
    if args.motor and not 1 <= args.duty <= cfg.control.max_pwm:
        parser.error(f"--duty harus 1..{cfg.control.max_pwm}")

    steps: list[Step] = []
    if args.motor:
        steps.extend(build_steps(args.motor, args.duty, args.seconds, args.pause,
                                 cfg.control.max_pwm))
    if args.servo:
        steps.extend(servo_steps(cfg.servo.min_angle, cfg.servo.max_angle,
                                 cfg.servo.center_angle, args.seconds))

    total = sum(s.seconds for s in steps)
    print("PERINGATAN: lepas kabel daya motor bila cek GPIO saja; saat motor diuji,")
    print("angkat roda dari lantai, pastikan jalur bebas, dan siap putus baterai.")
    print(f"Tes {len(steps)} langkah, duty={args.duty}, total paling lama {total:.1f}s.")
    if not args.yes:
        try:
            if input("Ketik 'MULAI' untuk melanjutkan: ").strip() != "MULAI":
                print("Dibatalkan; motor tidak bergerak.")
                return 1
        except EOFError:
            print("Tidak ada input interaktif; dibatalkan. Pakai --yes hanya bila aman.")
            return 1

    mock_driver: Optional[MockDriver] = None
    if args.mock:
        mock_driver = MockDriver(cfg.control, cfg.hardware, cfg.servo)
        driver: Driver = mock_driver
    else:
        driver = LgpioDriver(cfg.control, cfg.hardware, cfg.servo)
    try:
        run(steps, driver)
    except KeyboardInterrupt:
        print("\nTes dihentikan oleh pengguna.")
    finally:
        driver.stop()
    if mock_driver is not None:
        lf, lf_b, lr, lr_b, rf, rf_b, rr, rr_b, angle = mock_driver.state
        print(f"state mock: LF={lf} LR={lr} RF={rf} RR={rr} servo={angle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
