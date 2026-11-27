"""Pengaman halangan berbasis sensor jarak.

Model deteksi hanya mengenali kelas `person`, jadi kursi, tembok, kabel, atau
kucing tidak pernah menjadi alasan untuk berhenti. Modul ini menambahkan satu
aturan keras yang tidak bisa dilanggar oleh kontroler target:

    jarak terukur <= stop_distance_cm  ->  perintah motor dipaksa 0

Aturannya sengaja diletakkan di jalur perintah (bukan di dalam kontroler PID)
supaya tetap berlaku walau logika tracking berubah, dan supaya bisa diuji
tanpa GPIO sama sekali.
"""

from __future__ import annotations

import time
from typing import Optional, Protocol, Sequence

from .hardware import Command

# Kecepatan bunyi di udara kering ~20 C, cm/detik.
SPEED_OF_SOUND_CM_S = 34300.0


class DistanceSensorProtocol(Protocol):
    def read_cm(self) -> Optional[float]: ...


class DistanceSensor:
    """HC-SR04 lewat lgpio: pulsa TRIG 10 us, ukur lebar pulsa ECHO.

    `read_cm` mengembalikan None bila tidak ada gema dalam timeout (tidak ada
    benda di depan, atau sensor salah pasang). None diperlakukan sebagai
    "tidak menghalangi" — bukan alasan menghentikan robot selamanya, tetapi
    error-nya dicatat di `DistanceGuard.error` supaya kelihatan di dashboard.
    """

    def __init__(self, trig_pin: int, echo_pin: int, chip: int = 0,
                 timeout_s: float = 0.025) -> None:
        import lgpio  # type: ignore[import-not-found,import-untyped]

        self._lgpio = lgpio
        self._chip = lgpio.gpiochip_open(chip)
        lgpio.gpio_claim_output(self._chip, trig_pin, 0)
        lgpio.gpio_claim_input(self._chip, echo_pin)
        self.trig_pin = trig_pin
        self.echo_pin = echo_pin
        self.timeout_s = timeout_s

    def read_cm(self) -> Optional[float]:
        lgpio = self._lgpio
        lgpio.gpio_write(self._chip, self.trig_pin, 1)
        time.sleep(0.00001)  # 10 us sesuai datasheet
        lgpio.gpio_write(self._chip, self.trig_pin, 0)

        deadline = time.monotonic() + self.timeout_s
        while lgpio.gpio_read(self._chip, self.echo_pin) == 0:
            if time.monotonic() > deadline:
                return None
        started = time.monotonic()
        while lgpio.gpio_read(self._chip, self.echo_pin) == 1:
            if time.monotonic() > deadline:
                return None
        width_s = time.monotonic() - started
        return width_s * SPEED_OF_SOUND_CM_S / 2.0

    def close(self) -> None:
        self._lgpio.gpiochip_close(self._chip)


class DistanceGuard:
    """Membungkus perintah motor dengan hard-stop berdasarkan jarak."""

    def __init__(self, sensors: Sequence[DistanceSensorProtocol],
                 stop_distance_cm: float, hold_s: float = 0.4) -> None:
        self._sensors = list(sensors)
        self.stop_distance_cm = float(stop_distance_cm)
        self.hold_s = float(hold_s)
        self.last_distance_cm: Optional[float] = None
        self.error: Optional[str] = None
        self._blocked_until = 0.0

    @property
    def sensor_count(self) -> int:
        return len(self._sensors)

    def read_distance(self) -> Optional[float]:
        """Jarak terdekat dari semua sensor; None bila tak satu pun bergema."""
        values: list[float] = []
        for sensor in self._sensors:
            try:
                distance = sensor.read_cm()
            except Exception as exc:  # noqa: BLE001 - hardware apa pun
                self.error = f"{type(exc).__name__}: {exc}"
                continue
            if distance is not None:
                values.append(distance)
        self.last_distance_cm = min(values) if values else None
        if values:
            self.error = None
        return self.last_distance_cm

    def apply(self, cmd: Command, now: Optional[float] = None) -> Command:
        now = time.monotonic() if now is None else now
        distance = self.read_distance()
        if distance is not None and distance <= self.stop_distance_cm:
            self._blocked_until = now + self.hold_s
        if now < self._blocked_until:
            return Command(0, 0)
        return cmd

    def blocked(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        return now < self._blocked_until

    def status(self, now: Optional[float] = None) -> dict:
        return {
            "enabled": True,
            "blocked": self.blocked(now),
            "distance_cm": None if self.last_distance_cm is None
            else round(self.last_distance_cm, 1),
            "stop_distance_cm": self.stop_distance_cm,
            "sensors": len(self._sensors),
            "error": self.error,
        }

    def close(self) -> None:
        for sensor in self._sensors:
            close = getattr(sensor, "close", None)
            if close is not None:
                close()


def build_guard(config) -> Optional[DistanceGuard]:
    """Bangun guard dari config; None bila `sensors.enabled` false."""
    cfg = config.sensors
    if not cfg.enabled:
        return None
    sensors = [
        DistanceSensor(trig, echo)
        for trig, echo in zip(cfg.trig_pins, cfg.echo_pins)
    ]
    return DistanceGuard(sensors, cfg.stop_distance_cm, cfg.hold_s)
