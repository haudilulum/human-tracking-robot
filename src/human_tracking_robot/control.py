"""Target lock dan kontrol diferensial.

Kontroler sengaja konservatif: motor hanya diperintah saat target terkunci
masih terlihat baru-baru ini. Selain itu keluaran motor nol.

Robot ini tidak memakai servo pan: arah hadap kamera tetap, jadi target yang
bergeser ke samping hanya mengubah perintah putar (diferensial) kedua roda.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

from .appearance import Signature, blend_signature, signature_similarity
from .config import ControlConfig
from .hardware import Command


def distance_band(control: ControlConfig) -> tuple[float, float]:
    """Rentang tinggi bounding box (px) tempat robot berhenti maju/mundur."""
    return (
        control.distance_target_height_px - control.distance_tolerance_px,
        control.distance_target_height_px + control.distance_tolerance_px,
    )


def box_action(box_h: float, box_cx: float, frame_width: float,
               control: ControlConfig) -> str:
    """Keputusan gerak dari bounding box: BELOK / MAJU / MUNDUR / BERHENTI.

    Dipakai kontroler dan dashboard (baris "Kotak target") sekaligus, supaya
    aksi yang tampil selalu sama dengan perintah yang dikirim ke motor.
    """
    dx = (box_cx - frame_width / 2.0) / frame_width if frame_width else 0.0
    if abs(dx) > control.center_tolerance:
        return "BELOK"
    low, high = distance_band(control)
    if box_h > high:
        return "MUNDUR"
    if box_h < low:
        return "MAJU"
    return "BERHENTI"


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
    def __init__(self, control: ControlConfig) -> None:
        self.control = control
        self.locked_box: Optional[tuple[float, float, float, float]] = None
        self.last_seen_at: float = 0.0
        self.last_height: Optional[float] = None
        self.appearance: Optional[Signature] = None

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

    def fresh(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        return (
            self.locked_box is not None
            and (now - self.last_seen_at) <= self.control.target_timeout_s
        )

    def command(self, detections: list[Detection], frame_width: int,
                now: Optional[float] = None) -> tuple[Command, Optional[Detection]]:
        """Return (perintah motor, deteksi yang terpilih saat ini)."""
        now = time.monotonic() if now is None else now
        control = self.control

        if self.locked_box is None:
            return Command(), None

        target = self.select(detections)
        if target is not None:
            self.update(target, now)

        if not self.fresh(now):
            # Target hilang: motor berhenti.
            return Command(), target

        target_cx = self.locked_box[0] + self.locked_box[2] / 2.0
        dx = (target_cx - frame_width / 2.0) / frame_width  # -0.5 .. 0.5

        if self.last_height is not None:
            distance_error = self.last_height - control.distance_target_height_px
        else:
            distance_error = 0.0

        # Aksi dihitung lewat box_action supaya label overlay dan perintah
        # motor tidak bisa berbeda; cabang di bawah hanya menghitung besarnya.
        action = box_action(self.last_height if self.last_height is not None
                            else control.distance_target_height_px,
                            target_cx, frame_width, control)

        if action == "BELOK":
            direction = -1.0 if dx < 0 else 1.0
            magnitude = control.turn_pwm + int(abs(dx) * control.proportional_turn)
            magnitude = min(magnitude, control.max_pwm)
            if direction < 0:
                left, right = -magnitude, magnitude
            else:
                left, right = magnitude, -magnitude
        elif action in ("MAJU", "MUNDUR"):
            magnitude = int(abs(distance_error) * control.proportional_distance)
            magnitude = min(magnitude, control.max_pwm)
            # MUNDUR = kotak lebih tinggi dari rentang berhenti (terlalu dekat).
            left = right = -magnitude if action == "MUNDUR" else magnitude
        else:
            left = right = 0

        return Command(left=left, right=right), target
