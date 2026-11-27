#!/usr/bin/env python3
"""Uji sensor jarak HC-SR04 tanpa menjalankan robot.

Membaca pin dari `config.yaml` (blok `sensors:`) lalu mencetak jarak tiap
sensor 5 kali per detik. Jalankan sebelum menyalakan `sensors.enabled: true`
supaya kesalahan wiring ketahuan tanpa membuat motor ikut bergerak.

    sudo -E .venv/bin/python scripts/test_distance.py
    sudo -E .venv/bin/python scripts/test_distance.py --stop 25
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.safety import DistanceSensor  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Baca sensor jarak HC-SR04")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config.yaml"))
    parser.add_argument("--stop", type=float, default=None,
                        help="Tampilkan status STOP bila jarak <= nilai ini (cm)")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    pins = list(zip(config.sensors.trig_pins, config.sensors.echo_pins))
    if not pins:
        print("Tidak ada sensor di config: isi sensors.trig_pins/echo_pins dulu.")
        return 2

    threshold = args.stop if args.stop is not None else config.sensors.stop_distance_cm
    print(f"{len(pins)} sensor | ambang STOP: {threshold:.0f} cm | {args.seconds:.0f} s")

    sensors = []
    try:
        for trig, echo in pins:
            sensors.append(DistanceSensor(trig, echo))
            print(f"  TRIG GPIO{trig}  ECHO GPIO{echo}  siap")
    except Exception as exc:  # noqa: BLE001
        print(f"Gagal membuka GPIO: {type(exc).__name__}: {exc}")
        for sensor in sensors:
            sensor.close()
        return 1

    deadline = time.monotonic() + args.seconds
    try:
        while time.monotonic() < deadline:
            readings = []
            for index, sensor in enumerate(sensors, start=1):
                try:
                    d = sensor.read_cm()
                except Exception as exc:  # noqa: BLE001
                    d = None
                    print(f"  sensor {index}: error {type(exc).__name__}: {exc}")
                readings.append(d)
            shown = ", ".join(
                "?" if d is None else f"{d:5.1f} cm" for d in readings
            )
            valid = [d for d in readings if d is not None]
            nearest = min(valid) if valid else None
            flag = ""
            if nearest is not None and nearest <= threshold:
                flag = "  <-- STOP"
            print(f"jarak: {shown}{flag}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        for sensor in sensors:
            sensor.close()
    print("selesai, GPIO ditutup")
    return 0


if __name__ == "__main__":
    sys.exit(main())
