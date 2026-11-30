"""Pengaman halangan berbasis sensor jarak (HC-SR04 kiri/tengah/kanan).

Model deteksi hanya mengenali kelas `person`, jadi kursi, tembok, kabel, atau
kucing tidak pernah menjadi alasan untuk berhenti. Modul ini menambahkan satu
aturan keras yang tidak bisa dilanggar oleh kontroler target:

    jarak sensor mana pun <= ambangnya  ->  maju/belok dipaksa 0

Aturannya sengaja diletakkan di jalur perintah (bukan di dalam kontroler)
supaya tetap berlaku walau logika tracking berubah, dan supaya bisa diuji
tanpa GPIO sama sekali.

Tiga sensor dibaca bergantian (bukan serentak) agar gema sensor satu tidak
tertangkap sensor lain. Satu putaran bisa ~60 ms, hampir sama dengan
`control_period_s`, jadi pembacaan berjalan di thread sendiri (`start()`) dan
`apply()` hanya memakai hasil terakhir — loop kontrol tidak pernah menunggu
gema.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Protocol, Sequence

from .hardware import Command

# Kecepatan bunyi di udara kering ~20 C, cm/detik.
SPEED_OF_SOUND_CM_S = 34300.0

# Label default sesuai urutan pin di config.
DEFAULT_LABELS = ("kiri", "tengah", "kanan")

# Hasil baca dianggap basi setelah ini. Thread sensor yang macet tidak boleh
# membuat robot terus berjalan berdasarkan angka lama.
STALE_AFTER_S = 0.5


class DistanceSensorProtocol(Protocol):
    def read_cm(self) -> Optional[float]: ...


def label_for(index: int, labels: Sequence[str]) -> str:
    """Label sensor ke-index; di luar daftar dipakai nomor urut."""
    if index < len(labels):
        return labels[index]
    return f"sensor{index + 1}"


class DistanceSensor:
    """HC-SR04 lewat lgpio: pulsa TRIG 10 us, ukur lebar pulsa ECHO.

    `read_cm` mengembalikan None bila tidak ada gema dalam timeout (tidak ada
    benda dalam jangkauan, atau sensor salah pasang). None diperlakukan
    sebagai "tidak menghalangi"; sensor yang tidak pernah bergema terlihat di
    dashboard sebagai `?`.

    `timeout_s` 0,018 s ≈ 3 m. Lebih pendek dari 0,025 s (4,3 m) supaya tiga
    sensor selesai satu putaran lebih cepat; halangan yang relevan untuk robot
    ini jauh lebih dekat dari 3 m.
    """

    def __init__(self, trig_pin: int, echo_pin: int, chip: int = 0,
                 timeout_s: float = 0.018) -> None:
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
    """Membungkus perintah motor dengan hard-stop berdasarkan jarak.

    - `stop_distances_cm`: ambang per sensor (urutan sama dengan pin). Sensor
      samping biasanya diberi ambang lebih kecil supaya robot masih bisa lewat
      pintu/lorong tanpa berhenti terus.
    - `allow_reverse`: sensor menghadap depan, jadi mundur lurus (kedua sisi
      <= 0) menjauhi halangan dan tetap diizinkan. Belok di tempat tetap
      diblok karena bodi bisa menyerempet halangan di samping.
    """

    def __init__(self, sensors: Sequence[DistanceSensorProtocol],
                 stop_distance_cm: float, hold_s: float = 0.4,
                 labels: Sequence[str] = DEFAULT_LABELS,
                 stop_distances_cm: Optional[Sequence[float]] = None,
                 inter_read_s: float = 0.01,
                 allow_reverse: bool = True) -> None:
        self._sensors = list(sensors)
        self.stop_distance_cm = float(stop_distance_cm)
        if stop_distances_cm:
            self.thresholds = [float(v) for v in stop_distances_cm]
        else:
            self.thresholds = [self.stop_distance_cm] * len(self._sensors)
        if len(self.thresholds) != len(self._sensors):
            raise ValueError("stop_distances_cm harus sepanjang jumlah sensor")
        self.hold_s = float(hold_s)
        self.labels = tuple(labels)
        self.inter_read_s = float(inter_read_s)
        self.allow_reverse = bool(allow_reverse)

        self.readings: List[Optional[float]] = [None] * len(self._sensors)
        self.last_distance_cm: Optional[float] = None
        self.triggered_by: Optional[str] = None
        self.error: Optional[str] = None
        self._blocked_until = 0.0
        self._last_poll: Optional[float] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    @property
    def sensor_count(self) -> int:
        return len(self._sensors)

    def label(self, index: int) -> str:
        return label_for(index, self.labels)

    def poll(self, now: Optional[float] = None) -> Optional[float]:
        """Baca semua sensor sekali, berurutan, lalu perbarui state."""
        readings: List[Optional[float]] = []
        error: Optional[str] = None
        for index, sensor in enumerate(self._sensors):
            if index and self.inter_read_s > 0:
                time.sleep(self.inter_read_s)  # tunggu gema sensor sebelumnya habis
            try:
                readings.append(sensor.read_cm())
            except Exception as exc:  # noqa: BLE001 - hardware apa pun
                readings.append(None)
                error = f"{self.label(index)}: {type(exc).__name__}: {exc}"
        now = time.monotonic() if now is None else now

        valid = [value for value in readings if value is not None]
        nearest = min(valid) if valid else None
        hit: Optional[str] = None
        closest_margin: Optional[float] = None
        for index, value in enumerate(readings):
            if value is None or value > self.thresholds[index]:
                continue
            margin = value - self.thresholds[index]
            if closest_margin is None or margin < closest_margin:
                closest_margin, hit = margin, self.label(index)

        with self._lock:
            self.readings = readings
            self.last_distance_cm = nearest
            self.error = error
            self._last_poll = now
            if hit is not None:
                self._blocked_until = now + self.hold_s
                self.triggered_by = hit
            elif now >= self._blocked_until:
                self.triggered_by = None
        return nearest

    def start(self) -> None:
        """Mulai thread pembacaan supaya loop kontrol tidak pernah menunggu."""
        if self._thread is not None or not self._sensors:
            return
        self._stop_event.clear()

        def loop() -> None:
            while not self._stop_event.is_set():
                self.poll()
                self._stop_event.wait(0.02)

        self._thread = threading.Thread(target=loop, name="distance", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=1.0)

    def apply(self, cmd: Command, now: Optional[float] = None) -> Command:
        """Nolkan perintah bila ada halangan atau data sensor basi."""
        if self._thread is None:
            self.poll(now)
        now = time.monotonic() if now is None else now
        if self.allow_reverse and cmd.left <= 0 and cmd.right <= 0:
            return cmd
        if self.blocked(now) or self.stale(now):
            return Command(0, 0)
        return cmd

    def blocked(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            return now < self._blocked_until

    def stale(self, now: Optional[float] = None) -> bool:
        """True bila belum ada pembacaan baru — thread sensor macet/mati."""
        now = time.monotonic() if now is None else now
        with self._lock:
            last = self._last_poll
        return last is None or (now - last) > STALE_AFTER_S

    def distances(self) -> Dict[str, Optional[float]]:
        with self._lock:
            readings = list(self.readings)
        return {
            self.label(index): None if value is None else round(value, 1)
            for index, value in enumerate(readings)
        }

    def status(self, now: Optional[float] = None) -> dict:
        with self._lock:
            nearest = self.last_distance_cm
            error = self.error
            triggered = self.triggered_by
        return {
            "enabled": True,
            "blocked": self.blocked(now),
            "stale": self.stale(now),
            "distance_cm": None if nearest is None else round(nearest, 1),
            "distances": self.distances(),
            # JSON dict diurutkan alfabet oleh Flask; urutan fisik kiri->kanan
            # dikirim terpisah supaya dashboard tidak menampilkan kanan dulu.
            "order": [self.label(i) for i in range(len(self._sensors))],
            "thresholds_cm": {
                self.label(i): t for i, t in enumerate(self.thresholds)
            },
            "triggered_by": triggered,
            "stop_distance_cm": self.stop_distance_cm,
            "sensors": len(self._sensors),
            "error": error,
        }

    def close(self) -> None:
        self.stop()
        for sensor in self._sensors:
            close = getattr(sensor, "close", None)
            if close is not None:
                close()


def build_guard(config) -> Optional[DistanceGuard]:
    """Bangun guard dari config; None bila `sensors.enabled` false."""
    cfg = config.sensors
    if not cfg.enabled:
        return None
    sensors: List[DistanceSensor] = []
    try:
        for trig, echo in zip(cfg.trig_pins, cfg.echo_pins):
            sensors.append(DistanceSensor(trig, echo))
    except Exception:
        for sensor in sensors:
            sensor.close()
        raise
    return DistanceGuard(
        sensors,
        cfg.stop_distance_cm,
        cfg.hold_s,
        labels=cfg.labels or DEFAULT_LABELS,
        stop_distances_cm=cfg.stop_distances_cm or None,
        inter_read_s=cfg.inter_read_s,
        allow_reverse=cfg.allow_reverse,
    )
