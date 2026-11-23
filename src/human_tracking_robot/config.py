from dataclasses import dataclass
from typing import List

import yaml


@dataclass
class CameraConfig:
    device: int
    fps: int
    process_width: int
    process_height: int
    # Resolusi yang diminta ke kamera (MJPG). Lebih besar dari process_* supaya
    # crop re-ID masih tajam walau inferensi memakai frame kecil.
    capture_width: int = 640
    capture_height: int = 480
    # Geser kotak dengan optical flow di antara dua inferensi.
    flow_enabled: bool = True


@dataclass
class DetectionConfig:
    model_path: str
    input_width: int
    input_height: int
    confidence: float
    min_height_px: int
    max_targets: int


@dataclass
class ControlConfig:
    target_timeout_s: float
    control_period_s: float
    center_tolerance: float
    distance_target_height_px: int
    distance_tolerance_px: int
    forward_pwm: int
    reverse_pwm: int
    turn_pwm: int
    max_pwm: int
    proportional_turn: float
    proportional_distance: float
    left_invert: bool
    right_invert: bool
    center_angle_default: int = 90
    # Ambang kemiripan penampilan (0..1) saat memilih ulang target.
    appearance_threshold: float = 0.55


@dataclass
class ServoConfig:
    pin: int
    min_angle: int
    max_angle: int
    center_angle: int
    # Laju maksimum servo per pemanggilan kontrol (derajat).
    degrees_per_frame: float
    frequency_hz: int = 50
    # Balik arah pan kalau putaran servo berlawanan dengan arah gambar.
    invert: bool = False


@dataclass
class HardwareConfig:
    left_front_pwm_pin: int
    left_front_dir_pin: int
    left_rear_pwm_pin: int
    left_rear_dir_pin: int
    right_front_pwm_pin: int
    right_front_dir_pin: int
    right_rear_pwm_pin: int
    right_rear_dir_pin: int
    servo_pin: int
    pwm_frequency_hz: int
    servo_frequency_hz: int


@dataclass
class AppConfig:
    host: str
    port: int
    camera: CameraConfig
    detection: DetectionConfig
    control: ControlConfig
    servo: ServoConfig
    hardware: HardwareConfig


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override into base without mutating either argument."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return raw


def load_config(path, overlay: bool = True) -> AppConfig:
    """Load a config file, then apply config.local.yaml next to it if present.

    The overlay is machine-local and untracked, so a repo update (git pull or
    rsync) never overwrites board-specific values such as the ONNX model size
    or target_timeout_s. Only the keys listed in the overlay change; everything
    else keeps following the tracked config.
    """
    from pathlib import Path

    path = Path(path).resolve()
    raw = _read_yaml(path)
    if overlay:
        local = path.with_name("config.local.yaml")
        if local.exists():
            raw = _deep_merge(raw, _read_yaml(local))

    detection_raw = dict(raw["detection"])
    model_path = Path(detection_raw["model_path"])
    if not model_path.is_absolute():
        model_path = path.parent / model_path
    detection_raw["model_path"] = str(model_path)

    control = ControlConfig(**raw["control"])
    if control.max_pwm > 255:
        raise ValueError("max_pwm must be <= 255")
    for name, value in (
        ("forward_pwm", control.forward_pwm),
        ("reverse_pwm", control.reverse_pwm),
        ("turn_pwm", control.turn_pwm),
    ):
        if not (0 <= value <= control.max_pwm):
            raise ValueError(f"{name} must be within 0..max_pwm")

    return AppConfig(
        host=str(raw["server"]["host"]),
        port=int(raw["server"]["port"]),
        camera=CameraConfig(**raw["camera"]),
        detection=DetectionConfig(**detection_raw),
        control=control,
        servo=ServoConfig(**raw["servo"]),
        hardware=HardwareConfig(**raw["hardware"]),
    )


def default_config_path() -> str:
    import os
    from pathlib import Path

    return os.environ.get("HTR_CONFIG", str(Path(__file__).resolve().parents[2] / "config.yaml"))
