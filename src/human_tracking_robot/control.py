"""Target lock, pan servo dan kontrol diferensial.

Kontroler sengaja konservatif: motor hanya diperintah saat target terkunci
masih terlihat baru-baru ini. Selain itu keluaran motor nol dan servo pan
kembali ke sudut tengah dengan laju terbatas.

Servo pan mengikuti posisi horizontal target, tetapi tidak melompat: per
pemanggilan ``command()`` sudutnya bergeser maksimum ``servo.degrees_per_frame``
sehingga kamera tidak bergetar saat kotak deteksi sedikit bergoyang.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .appearance import Signature, blend_signature, signature_similarity
from .config import ControlConfig, ServoConfig
from .hardware import Command


@dataclass
class Detection:
    x: float
    y: float
    w: float
    h: float
    weight: float
    # Tanda tangan warna torso; None berarti gating penampilan tidak dipakai.
    hist: Optional[Sequence[float]] = None


def contains(detection: Detection, x: float, y: float) -> bool:
    return (
        detection.x <= x <= detection.x + detection.w
        and detection.y <= y <= detection.y + detection.h
    )


class TargetController:
    def __init__(self, control: ControlConfig,
                 servo: Optional[ServoConfig] = None) -> None:
        self.control = control
        self.servo = servo
        self.locked_box: Optional[tuple[float, float, float, float]] = None
        self.last_seen_at: float = 0.0
        self.last_height: Optional[float] = None
        self.appearance: Optional[Signature] = None
        # Sudut servo saat ini; sumber kebenaran untuk pembatasan laju.
        self.servo_angle: int = (
            servo.center_angle if servo is not None
            else control.center_angle_default
        )

    def lock(self, x: float, y: float, w: float, h: float,
             hist: Optional[Sequence[float]] = None) -> None:
        self.locked_box = (float(x), float(y), float(w), float(h))
        self.last_height = float(h)
        self.last_seen_at = time.monotonic()
        self.appearance = tuple(hist) if hist else None

    def unlock(self) -> None:
        self.locked_box = None
        self.last_height = None
        self.appearance = None

    def is_locked(self) -> bool:
        return self.locked_box is not None

    def _center(self) -> tuple[float, float]:
        assert self.locked_box is not None
        x, y, w, h = self.locked_box
        return x + w / 2.0, y + h / 2.0

    def select(self, detections: list[Detection]) -> Optional[Detection]:
        if self.locked_box is None:
            return None
        cx, cy = self._center()
        best: Optional[Detection] = None
        best_distance = float("inf")
        for det in detections:
            if not contains(det, cx, cy):
                continue
            # Gerbang penampilan: orang lain yang berada di posisi sama tetap
            # ditolak kalau warna/pakaiannya berbeda dari target terkunci.
            if self.appearance is not None and det.hist is not None:
                similarity = signature_similarity(self.appearance, det.hist)
                if similarity < self.control.appearance_threshold:
                    continue
            distance = abs(det.x + det.w / 2.0 - cx) + abs(det.y + det.h / 2.0 - cy)
            if distance < best_distance:
                best = det
                best_distance = distance
        return best

    def update(self, detection: Optional[Detection], now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        if detection is not None:
            self.locked_box = (detection.x, detection.y, detection.w, detection.h)
            self.last_height = detection.h
            self.last_seen_at = now
            if detection.hist is not None:
                self.appearance = blend_signature(self.appearance, detection.hist)

    def _slew_servo(self, desired: Optional[float]) -> Optional[int]:
        """Geser sudut servo ke arah ``desired`` dengan laju terbatas.

        ``degrees_per_frame`` <= 0 berarti tanpa batas laju (langsung).
        Tanpa konfigurasi servo (mis. unit test kontrol murni) tidak ada
        perintah sudut, supaya perilaku motor tidak berubah.
        """
        servo = self.servo
        if servo is None:
            return None
        if desired is None:
            desired = float(servo.center_angle)
        step = float(getattr(servo, "degrees_per_frame", 0.0) or 0.0)
        current = float(self.servo_angle)
        if step > 0:
            desired = max(current - step, min(current + step, desired))
        desired = max(float(servo.min_angle), min(float(servo.max_angle), desired))
        self.servo_angle = int(round(desired))
        return self.servo_angle

    def pan_target(self, dx: float) -> Optional[float]:
        """Sudut servo yang membawa target (offset ``dx`` -0.5..0.5) ke tengah.

        Offset positif (target di kanan frame) menaikkan sudut. Kalau arah
        putaran servo terbalik terhadap gambar, set ``servo.invert: true``
        di config alih-alih mengubah kode.
        """
        servo = self.servo
        if servo is None:
            return None
        mid = float(servo.center_angle)
        span = min(mid - float(servo.min_angle), float(servo.max_angle) - mid)
        desired = mid + max(-1.0, min(1.0, dx * 2.0)) * span
        if getattr(servo, "invert", False):
            desired = 2.0 * mid - desired
        return desired

    def fresh(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        return (
            self.locked_box is not None
            and (now - self.last_seen_at) <= self.control.target_timeout_s
        )

    def command(self, detections: list[Detection], frame_width: int,
                now: Optional[float] = None) -> tuple[Command, Optional[Detection]]:
        """Return (motor/servo command, currently-selected detection)."""
        now = time.monotonic() if now is None else now
        control = self.control

        if self.locked_box is None:
            return Command(), None

        target = self.select(detections)
        if target is not None:
            self.update(target, now)

        if not self.fresh(now):
            # Target hilang: motor berhenti, kamera kembali ke tengah pelan-pelan.
            return Command(servo_angle=self._slew_servo(None)), target

        target_cx = self.locked_box[0] + self.locked_box[2] / 2.0
        dx = (target_cx - frame_width / 2.0) / frame_width  # -0.5 .. 0.5
        servo_angle = self._slew_servo(self.pan_target(dx))

        if self.last_height is not None:
            distance_error = self.last_height - control.distance_target_height_px
        else:
            distance_error = 0.0

        if abs(dx) > control.center_tolerance:
            direction = -1.0 if dx < 0 else 1.0
            magnitude = control.turn_pwm + int(abs(dx) * control.proportional_turn)
            magnitude = min(magnitude, control.max_pwm)
            if direction < 0:
                left, right = -magnitude, magnitude
            else:
                left, right = magnitude, -magnitude
        elif abs(distance_error) > control.distance_tolerance_px:
            magnitude = int(abs(distance_error) * control.proportional_distance)
            magnitude = min(magnitude, control.max_pwm)
            if distance_error > 0:
                # target taller than desired -> robot is too close -> back off
                left = right = -magnitude
            else:
                left = right = magnitude
        else:
            left = right = 0

        return Command(left=left, right=right, servo_angle=servo_angle), target
