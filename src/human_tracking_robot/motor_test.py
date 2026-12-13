"""Program uji manual motor MX1508 lewat GPIO Raspberry Pi.

Jalankan langsung di Raspberry Pi, bukan layanan tracking:
    sudo .venv/bin/python -m src.human_tracking_robot.motor_test --motor forward
    sudo .venv/bin/python -m src.human_tracking_robot.motor_test --motor all

PWM dan arah dikirim ke pin IN tiap kanal MX1508 lewat lgpio. Urutan bisa
diulang terus dengan --loop agar keempat roda terlihat maju/mundur bergantian;
Ctrl+C langsung mengirim perintah berhenti. Angkat roda dari lantai / taruh
robot di atas penyangga.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Protocol

from .config import load_config
from .hardware import Command, LgpioDriver


@dataclass(frozen=True)
class Step:
    label: str
    left: int = 0
    right: int = 0
    seconds: float = 0.25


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
        "maju-mundur": [("maju", duty, duty), ("mundur", -duty, -duty)],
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


def build_ramp(kind: str, low: int, high: int, step: int, seconds: float,
               pause: float, max_pwm: int) -> list[Step]:
    """Tangga PWM naik bertahap untuk mencari deadzone satu arah.

    Deadzone MX1508 + gearbox tidak simetris: PWM yang sudah membuat robot
    menggelinding mundur bisa hanya membuatnya berdengung saat maju (keluhan
    lapangan "mundur jalan tapi maju tidak gerak"). Tanpa angka deadzone per
    arah, satu `move_min_pwm` memaksa kompromi - maju merayap terlalu lambat
    atau mundur melesat.

    Tangga ini naik dari `low` ke `high` lalu turun lagi, dengan jeda netral
    di antaranya, supaya mata bisa menandai PWM terkecil yang roda benar-benar
    menggelinding (bukan sekadar bergetar).
    """
    if kind not in ("maju", "mundur"):
        raise ValueError(f"arah tidak dikenal: {kind}")
    if low < 1 or high < low or step < 1 or seconds <= 0 or pause < 0:
        raise ValueError("rentang PWM tidak masuk akal")
    nilai = list(range(low, min(high, max_pwm) + 1, step))
    if not nilai:
        raise ValueError("rentang PWM kosong")
    tanda = -1 if kind == "mundur" else 1
    hasil: list[Step] = []
    for duty in nilai + list(reversed(nilai)):
        d = tanda * min(duty, max_pwm)
        hasil.append(Step(f"{kind} pwm {duty}", d, d, seconds))
        hasil.append(Step("berhenti", 0, 0, pause))
    return hasil


def measure_ramp(direction: str, pwms: list[int], seconds: float,
                 drive: Callable[[int], None], read_cm: Callable[[], Optional[float]],
                 sleep: Callable[[float], None] = time.sleep,
                 notify: Callable[[str], None] = print,
                 settle_s: float = 0.4) -> list[tuple[int, float]]:
    """Ukur cm yang ditempuh robot pada tiap PWM - bukan menebak dari mata.

    Deadzone per arah tidak bisa dibaca dari "roda mulai berputar": roda bisa
    berputar di udara atau selip di lantai. Sensor ultrasonik memberi angka
    cm/detik, sehingga PWM yang benar-benar menggerakkan robot bisa dibedakan
    dari PWM yang hanya memutar roda.
    """
    if direction not in ("maju", "mundur"):
        raise ValueError(f"arah tidak dikenal: {direction}")
    if seconds <= 0:
        raise ValueError("durasi harus > 0")
    tanda = -1 if direction == "mundur" else 1
    hasil: list[tuple[int, float]] = []
    for duty in pwms:
        awal = read_cm()
        drive(tanda * duty)
        sleep(seconds)
        drive(0)
        sleep(settle_s)
        akhir = read_cm()
        if awal is None or akhir is None:
            notify(f"{direction} pwm {duty:3d}: sensor tidak membaca gema, dilewati")
            continue
        geser = akhir - awal
        hasil.append((duty, geser))
        notify(f"{direction} pwm {duty:3d}: {geser:+7.1f} cm dalam {seconds:.1f}s "
               f"({geser / seconds:+6.1f} cm/s)")
    return hasil


def run(steps: Iterable[Step], driver: Driver,
        sleep: Callable[[float], None] = time.sleep,
        notify: Callable[[str], None] = print,
        repeat: int = 1) -> int:
    """Jalankan langkah; repeat=0 berarti ulang terus sampai Ctrl+C.

    Motor selalu dihentikan saat urutan selesai, gagal, atau diinterupsi.
    Mengembalikan jumlah siklus yang dijalankan.
    """
    cycle = 0
    try:
        while repeat == 0 or cycle < repeat:
            cycle += 1
            if repeat == 0:
                notify(f"--- siklus {cycle}: ulang terus, tekan Ctrl+C untuk berhenti")
            elif repeat > 1:
                notify(f"--- siklus {cycle} dari {repeat}")
            for step in steps:
                notify(f"{step.label}: kiri={step.left:+d} kanan={step.right:+d}")
                driver.apply(Command(step.left, step.right))
                sleep(step.seconds)
    finally:
        try:
            driver.apply(Command(0, 0))
        finally:
            driver.stop()
        notify("STOP: semua motor dihentikan")
    return cycle


def _run_wheel(cfg, wheel: str, args) -> int:
    """Putar SATU roda saja, bergantian maju/mundur, untuk melacak roda mati."""
    if not args.yes:
        try:
            if input("Ketik 'MULAI' untuk melanjutkan: ").strip() != "MULAI":
                print("Dibatalkan; motor tidak bergerak.")
                return 1
        except EOFError:
            print("Tidak ada input interaktif; dibatalkan. Pakai --yes hanya bila aman.")
            return 1
    driver = LgpioDriver(cfg.control, cfg.hardware)
    repeat = 0 if args.loop else max(args.repeat, 1)
    try:
        cycle = 0
        while repeat == 0 or cycle < repeat:
            cycle += 1
            for duty in (args.duty, -args.duty, 0):
                arah = "maju" if duty > 0 else "mundur" if duty < 0 else "berhenti"
                print(f"{wheel}: {arah} duty={duty:+d}")
                driver.apply_wheel(wheel, duty)
                time.sleep(args.seconds)
    finally:
        driver.apply_wheel(wheel, 0)
        driver.stop()
        print("STOP: motor dihentikan")
    return 0


def _run_measure(cfg, args) -> int:
    """Ukur cm/detik pada tiap PWM memakai sensor ultrasonik tengah.

    Robot harus menghadap dinding/kotak datar pada jarak 40-200 cm, dan
    sensor TIDAK boleh terhalang. Arah maju memperkecil jarak, mundur
    memperbesar. Selisihnya dibagi durasi = kecepatan cm/s untuk PWM itu.
    """
    sensors = cfg.sensors
    if not getattr(sensors, "enabled", False) or len(sensors.trig_pins) < 1:
        print("Sensor ultrasonik tidak aktif di config; mode --measure butuh sensor.")
        return 1
    if not args.yes:
        try:
            if input("Ketik 'MULAI' untuk melanjutkan: ").strip() != "MULAI":
                print("Dibatalkan; motor tidak bergerak.")
                return 1
        except EOFError:
            print("Tidak ada input interaktif; dibatalkan. Pakai --yes hanya bila aman.")
            return 1

    from .safety import DistanceSensor

    idx = min(1, len(sensors.trig_pins) - 1)  # sensor tengah
    sensor = DistanceSensor(sensors.trig_pins[idx], sensors.echo_pins[idx])
    driver = LgpioDriver(cfg.control, cfg.hardware)
    pwms = list(range(args.ramp_from, min(args.ramp_to, cfg.control.max_pwm) + 1,
                      args.ramp_step))
    print(f"Ukur {args.measure}: PWM {args.ramp_from}..{args.ramp_to} langkah "
          f"{args.ramp_step}, tiap langkah {args.seconds:.1f}s.")
    print("Hadapkan robot ke dinding datar, jarak 40-200 cm, jalur kosong.")
    awal = sensor.read_cm()
    print(f"Jarak awal: {awal:.1f} cm" if awal is not None else "Jarak awal: tidak ada gema")
    try:
        def drive(duty: int) -> None:
            driver.apply(Command(duty, duty))

        hasil = measure_ramp(
            args.measure, pwms, args.seconds,
            drive=drive,
            read_cm=sensor.read_cm,
        )
    finally:
        driver.apply(Command(0, 0))
        driver.stop()
        sensor.close()
        print("STOP: motor dihentikan")
    if hasil:
        jalan = [(p, g) for p, g in hasil if abs(g) >= 2.0]
        if jalan:
            print(f"PWM terkecil yang benar-benar menggerakkan robot: {jalan[0][0]}")
        else:
            print("Tidak ada PWM yang menggerakkan robot >= 2 cm.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tes GPIO motor MX1508 pada Raspberry Pi")
    parser.add_argument("--config", default="config.yaml", help="file konfigurasi robot")
    parser.add_argument("--motor", required=False,
                        choices=("forward", "backward", "maju-mundur", "left", "right",
                                 "spin-left", "spin-right", "all"),
                        help="pola gerak yang diuji")
    parser.add_argument("--duty", type=int, default=50, help="PWM awal 1..max_pwm (default 50)")
    parser.add_argument("--seconds", type=float, default=0.5, help="durasi tiap gerak (default 0.5 s)")
    parser.add_argument("--pause", type=float, default=0.5, help="jeda netral antar gerak")
    parser.add_argument("--loop", action="store_true",
                        help="ulangi pola terus-menerus sampai Ctrl+C")
    parser.add_argument("--repeat", type=int, default=1,
                        help="jumlah siklus bila tidak memakai --loop (default 1)")
    parser.add_argument("--yes", action="store_true", help="lewati konfirmasi, pakai hanya saat aman")
    parser.add_argument("--ramp", choices=("maju", "mundur"),
                        help="cari deadzone: tangga PWM naik-turun untuk satu arah")
    parser.add_argument("--ramp-from", type=int, default=20, help="PWM awal tangga (default 20)")
    parser.add_argument("--ramp-to", type=int, default=70, help="PWM akhir tangga (default 70)")
    parser.add_argument("--ramp-step", type=int, default=5, help="kenaikan PWM per langkah (default 5)")
    parser.add_argument("--measure", choices=("maju", "mundur"),
                        help="ukur cm/detik tiap PWM dengan sensor ultrasonik")
    parser.add_argument("--wheel", choices=("kiri-depan", "kiri-belakang",
                                            "kanan-depan", "kanan-belakang"),
                        help="uji SATU roda saja - untuk melacak roda yang tidak bergerak")
    args = parser.parse_args(argv)

    if args.seconds <= 0 or args.pause < 0:
        parser.error("--seconds harus > 0 dan --pause tidak boleh negatif")
    if args.repeat < 0:
        parser.error("--repeat tidak boleh negatif")
    repeat = 0 if args.loop else args.repeat

    cfg = load_config(args.config)
    if not 1 <= args.duty <= cfg.control.max_pwm:
        parser.error(f"--duty harus 1..{cfg.control.max_pwm}")

    wheel = getattr(args, "wheel", None)
    if wheel is not None:
        return _run_wheel(cfg, wheel, args)

    if args.measure is not None:
        return _run_measure(cfg, args)

    if args.ramp is not None:
        steps = build_ramp(args.ramp, args.ramp_from, args.ramp_to, args.ramp_step,
                           args.seconds, args.pause, cfg.control.max_pwm)
        print(f"Tangga PWM {args.ramp}: {args.ramp_from}..{args.ramp_to} langkah "
              f"{args.ramp_step}. Catat PWM terkecil saat roda MULAI menggelinding.")
    else:
        steps = build_steps(args.motor, args.duty, args.seconds, args.pause,
                            cfg.control.max_pwm)

    hw = cfg.hardware
    print("Tes MX1508 lewat GPIO Raspberry Pi.")
    print(f"Pin PWM  : kiri-depan={hw.left_front_pwm_pin} kiri-belakang={hw.left_rear_pwm_pin} "
          f"kanan-depan={hw.right_front_pwm_pin} kanan-belakang={hw.right_rear_pwm_pin}")
    print(f"Pin arah : {hw.left_front_dir_pin}/{hw.left_rear_dir_pin}/"
          f"{hw.right_front_dir_pin}/{hw.right_rear_dir_pin}, PWM {hw.pwm_frequency_hz} Hz")
    print("Angkat roda dari lantai, jalur harus kosong, siapkan pemutus daya motor.")
    total = sum(s.seconds for s in steps)
    if repeat == 0:
        print(f"Tes {len(steps)} langkah, duty={args.duty}, ulang terus sampai Ctrl+C.")
    elif repeat == 1 and args.ramp is not None:
        print(f"Tes {len(steps)} langkah, total paling lama {total:.1f}s.")
    elif repeat == 1:
        print(f"Tes {len(steps)} langkah, duty={args.duty}, total paling lama {total:.1f}s.")
    else:
        print(f"Tes {len(steps)} langkah x {repeat} siklus, duty={args.duty}, "
              f"total paling lama {total * repeat:.1f}s.")
    if not args.yes:
        try:
            if input("Ketik 'MULAI' untuk melanjutkan: ").strip() != "MULAI":
                print("Dibatalkan; motor tidak bergerak.")
                return 1
        except EOFError:
            print("Tidak ada input interaktif; dibatalkan. Pakai --yes hanya bila aman.")
            return 1

    driver: Driver = LgpioDriver(cfg.control, cfg.hardware)
    try:
        cycles = run(steps, driver, repeat=repeat)
        if repeat != 0:
            print(f"Selesai {cycles} siklus. Motor sudah berhenti.")
    except KeyboardInterrupt:
        print("\nTes dihentikan oleh pengguna; semua motor berhenti.")
    finally:
        driver.stop()
        close = getattr(driver, "close", None)
        if close is not None:
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
