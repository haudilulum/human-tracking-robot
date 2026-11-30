#!/usr/bin/env python3
"""Uji sensor jarak HC-SR04 tanpa menjalankan robot.

Membaca pin, label, dan ambang dari `config.yaml` (blok `sensors:`) lalu
mencetak jarak tiap sensor 5 kali per detik. Jalankan sebelum menyalakan
`sensors.enabled: true` supaya kesalahan wiring ketahuan tanpa membuat motor
ikut bergerak.

    sudo -E .venv/bin/python scripts/test_distance.py
    sudo -E .venv/bin/python scripts/test_distance.py --only tengah
    sudo -E .venv/bin/python scripts/test_distance.py --stop 25

Cara cek wiring tiga sensor: tutup satu sensor dengan telapak tangan (~10 cm),
hanya kolom sensor itu yang boleh turun. Kalau kolom lain yang berubah, kabel
TRIG/ECHO tertukar.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.safety import DistanceSensor, label_for  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Baca sensor jarak HC-SR04")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config.yaml"))
    parser.add_argument("--stop", type=float, default=None,
                        help="Paksa satu ambang STOP (cm) untuk semua sensor")
    parser.add_argument("--only", default=None,
                        help="Uji satu sensor saja, mis. kiri / tengah / kanan")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args(argv)

    cfg = load_config(args.config).sensors
    pins = list(zip(cfg.trig_pins, cfg.echo_pins))
    if not pins:
        print("Tidak ada sensor di config: isi sensors.trig_pins/echo_pins dulu.")
        return 2

    labels = [label_for(i, cfg.labels) for i in range(len(pins))]
    if args.stop is not None:
        thresholds = [args.stop] * len(pins)
    elif cfg.stop_distances_cm and len(cfg.stop_distances_cm) == len(pins):
        thresholds = list(cfg.stop_distances_cm)
    else:
        thresholds = [cfg.stop_distance_cm] * len(pins)

    chosen = list(range(len(pins)))
    if args.only is not None:
        if args.only not in labels:
            print(f"Sensor '{args.only}' tidak ada. Pilihan: {', '.join(labels)}")
            return 2
        chosen = [labels.index(args.only)]

    print(f"{len(chosen)} sensor | {args.seconds:.0f} s | jeda antar sensor {cfg.inter_read_s * 1000:.0f} ms")
    sensors = {}
    try:
        for i in chosen:
            trig, echo = pins[i]
            sensors[i] = DistanceSensor(trig, echo)
            print(f"  {labels[i]:>6}: TRIG GPIO{trig}  ECHO GPIO{echo}  STOP <= {thresholds[i]:.0f} cm")
    except Exception as exc:  # noqa: BLE001
        print(f"Gagal membuka GPIO: {type(exc).__name__}: {exc}")
        for sensor in sensors.values():
            sensor.close()
        return 1

    never_echo = {i: True for i in chosen}
    deadline = time.monotonic() + args.seconds
    try:
        while time.monotonic() < deadline:
            cells, hits = [], []
            for n, i in enumerate(chosen):
                if n and cfg.inter_read_s > 0:
                    time.sleep(cfg.inter_read_s)  # sama dengan robot: cegah gema silang
                try:
                    d = sensors[i].read_cm()
                except Exception as exc:  # noqa: BLE001
                    d = None
                    print(f"  {labels[i]}: error {type(exc).__name__}: {exc}")
                if d is not None:
                    never_echo[i] = False
                    if d <= thresholds[i]:
                        hits.append(labels[i])
                cells.append(f"{labels[i]} " + ("    ?" if d is None else f"{d:5.1f}"))
            flag = f"  <-- STOP ({', '.join(hits)})" if hits else ""
            print(" | ".join(cells) + " cm" + flag)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        for sensor in sensors.values():
            sensor.close()

    silent = [labels[i] for i, flag in never_echo.items() if flag]
    if silent:
        print(f"!! tidak pernah ada gema dari: {', '.join(silent)} — cek VCC 5 V, GND, "
              "divider ECHO, dan apakah TRIG/ECHO tertukar")
    print("selesai, GPIO ditutup")
    return 1 if silent else 0


if __name__ == "__main__":
    sys.exit(main())
