from dataclasses import dataclass, field
from typing import Tuple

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
    # Geser kotak hasil inferensi melewati frame selama inferensi berjalan
    # (catch-up), supaya kotak tidak tertinggal ~1,7 s di belakang orang.
    catch_up: bool = True


@dataclass
class DetectionConfig:
    model_path: str
    input_width: int
    input_height: int
    confidence: float
    min_height_px: int
    max_targets: int
    # Batas thread OpenCV (dnn + operasi gambar). 0 = biarkan OpenCV memakai
    # semua core; 3 menyisakan satu core untuk capture/encode di Pi 3B+.
    threads: int = 0
    # Berapa siklus deteksi kosong yang masih ditoleransi sebelum kotak lama
    # dilepas. 2 = satu kali meleset tidak menghapus target; tiga kali
    # berturut-turut baru dianggap benar-benar hilang.
    dropout_cycles: int = 2


@dataclass
class ControlConfig:
    # Kotak dianggap basi setelah ini. HARUS lebih lama dari selang deteksi
    # (terukur 1,52-1,70 s) + jitter: dengan 1,5 target dinyatakan hilang
    # tepat sebelum deteksi berikutnya datang, jadi robot sempat memulai
    # sapuan mencari padahal orangnya masih di depan kamera.
    target_timeout_s: float = 2.5
    control_period_s: float = 0.08
    center_tolerance: float = 0.06
    distance_target_height_px: int = 300
    distance_tolerance_px: int = 30
    # PWM belok minimum agar motor bergerak; besarnya sudut diatur
    # proportional_turn. Nilai ini LANTAI, bukan tambahan tetap.
    # 60 (bukan 40): di bawah beban MX1508 + gearbox menyeret lantai dan
    # motor berdengung tanpa menggelinding - "status BELOK tapi robot diam".
    turn_pwm: int = 85
    # Durasi minimum satu pulsa belok (detik). Satu periode kendali 0,08 s
    # hanya membuat motor berkedut: gesekan statis gearbox belum kalah, roda
    # tidak menggelinding, robot diam walau PWM di atas lantai. Mode
    # pencarian tidak terkena karena menembak kontinu 0,25 s.
    turn_pulse_s: float = 0.16
    # Batas atas perpanjangan pulsa saat laju putar terukur lebih lambat dari
    # dugaan (turn_gain < 1). Terlalu panjang = menyapu jauh melewati target
    # sebelum kamera sempat memperbarui posisi.
    # Batas atas pemendekan/pemanjangan pulsa. 0,32 s pulsa dasar menyapu
    # 10,9 derajat; batas 0,45 memberi ruang untuk koreksi galat besar.
    turn_pulse_max_s: float = 0.45
    max_pwm: int = 180
    # Jarak jauh: bila tinggi kotak <= move_far_height_px (target 300, jadi
    # di bawah separuh), robot berjalan TANPA jeda burst (duty 100%).
    # PWM-nya TETAP dibatasi max_pwm - tidak ada plafon khusus jarak jauh.
    move_far_height_px: int = 120
    proportional_turn: float = 110.0
    proportional_distance: float = 1.10
    # Batas gain px per (PWM*detik) hasil belajar. Tanpa batas, satu pengukuran
    # buruk (robot mentok sehingga tinggi kotak tidak berubah) bisa membuat
    # gain anjlok -> rem prediktif mengizinkan kecepatan penuh padahal sudah
    # dekat pita -> robot menembus pita. Batas atas menjaga sebaliknya:
    # gain membengkak -> robot merayap tak berujung.
    px_gain_min: float = 0.05
    px_gain_max: float = 5.0
    left_invert: bool = False
    right_invert: bool = False
    # Batas PWM khusus belok, terpisah dari max_pwm (yang dipakai maju/mundur).
    # Belok terlalu cepat membuat target keluar bidang pandang sebelum koreksi
    # berikutnya datang, jadi belok dibatasi lebih rendah dari max_pwm.
    turn_max_pwm: int = 110
    # Sudut pandang horizontal kamera (derajat). Dipakai menghitung berapa
    # derajat robot harus berputar untuk memusatkan target: |dx| * fov_deg.
    fov_deg: float = 53.0
    # Laju putar per satuan PWM (derajat per detik per PWM). Dipakai mengubah
    # PWM yang diperintahkan menjadi sudut yang ditempuh, supaya robot berhenti
    # berbelok begitu sudut yang dibutuhkan sudah tercapai - bukan terus
    # berbelok sampai deteksi berikutnya tiba.
    # Hasil ukur lantai: PWM 100 selama 2 s menempuh 20 derajat pada satu roda
    # -> 0,1. Berbelok memakai poros (dua roda berlawanan) -> 0,2.
    # Skala kerja jalur BELOK. Bukan laju fisik: jalur belok punya loop
    # belajar gain yang menyesuaikan sendiri terhadap laju nyata, dan 1,0
    # adalah angka yang terbukti stabil di lantai. Jangan diubah tanpa
    # mengukur ulang perilaku belok.
    deg_per_pwm: float = 1.0
    # Laju putar FISIK hasil ukur lantai, dipakai HANYA oleh sapuan mencari:
    # PWM 100 selama 2 s = 20 derajat pada satu roda; poros memakai dua roda
    # berlawanan -> 0,2 derajat per PWM-detik.
    search_deg_per_pwm: float = 0.2
    # Belok dilakukan dalam burst pendek, lalu robot WAJIB diam selama
    # turn_settle_s supaya kamera dan pelacakan optik sempat memperbarui posisi
    # target. Tanpa jeda ini sudut yang benar-benar ditempuh tidak pernah
    # terukur, dan koreksi berikutnya menumpuk di atas koreksi yang belum
    # selesai - itu sumber overshoot.
    turn_burst_s: float = 0.20
    # Jeda minimum antar pulsa belok. HARUS lebih pendek dari turn_pulse_s:
    # kalau lebih panjang, pulsa 0,24 s on disusul 0,30 s diam -> duty 44%
    # dan robot bergerak tersendat. 0,10 s cukup untuk membaca ulang kotak.
    turn_settle_s: float = 0.10
    # Batas gain belajar. Gain menyesuaikan selisih antara deg_per_pwm tertulis
    # dan laju putar sebenarnya, jadi kalibrasi manual cukup mendekati.
    turn_gain_min: float = 0.25
    turn_gain_max: float = 3.0
    # Laju putar belok, derajat per detik. Ini batas SEBENARNYA, bukan PWM:
    # PWM yang boleh dipakai dihitung dari sini, jadi salah kalibrasi
    # deg_per_pwm tidak lagi membuat robot menyapu frame dalam sepersekian
    # detik. Acuan: lebar frame 53 derajat dan inferensi ~1 detik, jadi ~25
    # derajat/detik = satu koreksi penuh per frame - kamera selalu sempat
    # melihat target sebelum robot berbelok lagi.
    # Batas laju sudut. 22 deg/s dulu dipilih saat pulsa hanya 0,08 s (satu
    # periode), jadi overshoot per pulsa kecil. Sekarang pulsa di-latch 0,20 s
    # sehingga satu pulsa menempuh ~24 derajat - batas laju rendah membuat
    # desired jatuh ke 11 PWM, di bawah lantai 60, dan akumulator butuh enam
    # periode untuk satu pulsa: duty 33% terbaca sebagai robot tersendat.
    # Overshoot sudah dijaga anggaran sudut + latch, jadi batas laju boleh
    # dinaikkan.
    turn_rate_max_dps: float = 45.0
    # Satu koreksi belok harus selesai dalam waktu ini (detik), supaya
    # kecepatan putar sebanding galat: galat 5 derajat berputar 5 derajat
    # per detik, galat 40 derajat 40 per detik (dibatasi turn_rate_max_dps).
    # Satu siklus inferensi di Pi 3B+ ~1,0 detik.
    turn_correction_s: float = 1.0
    # Jumlah pulsa yang boleh keluar untuk satu anggaran sudut sebelum robot
    # memutus kunci "anggaran habis". Kalau target tidak bergeser sama sekali
    # setelah sekian pulsa, kalibrasi deg_per_pwm jelas meleset jauh dan
    # melanjutkan blokir hanya membuat robot diam permanen. 6 pulsa x 0,08 s
    # = 0,5 detik perintah; masih di bawah satu siklus inferensi.
    # Batas umur acuan sudut sebelum membuka koreksi baru (detik). Sebelumnya
    # memakai jumlah pulsa, TAPI cabang "anggaran habis" tidak pernah
    # memancarkan pulsa sehingga penghitung tidak pernah naik -> robot diam
    # permanen dengan status BELOK. Waktu selalu maju, jadi aman.
    turn_give_up_s: float = 1.0
    # Umur maksimum kotak target sebelum belok berhenti menunggu deteksi baru
    # (detik). Deteksi di Pi 1,6-1,7 s, jadi 2,0 = menunggu hampir sepanjang
    # satu selang deteksi. Naikkan bila kamera lebih lambat lagi.
    turn_wait_fresh_s: float = 2.0
    # Histeresis pita berhenti jarak (px tinggi kotak). Target harus keluar
    # pita sejauh ini sebelum robot bergerak lagi, kalau tidak robot berhenti-
    # maju-berhenti di sekitar batas pita karena noise tinggi kotak.
    distance_hysteresis_px: float = 20.0
    # Lama satu burst maju/mundur dan jeda sesudahnya. Sama alasannya dengan
    # burst belok: deteksi ~1 s sedangkan periode kendali 0,08 s, sehingga
    # perintah yang sama diulang ~12 kali dan robot menembus pita berhenti.
    move_burst_s: float = 0.60
    move_settle_s: float = 0.10
    # PWM terendah yang benar-benar menggerakkan robot maju/mundur (stall).
    # Perintah di bawah ini menghasilkan PWM 0, bukan dipaksa naik ke lantai:
    # memaksa lantai untuk galat kecil itulah yang membuat robot menembus
    # pita berhenti lalu mundur menembusnya lagi (oskilosi).
    move_min_pwm: int = 80
    # Lantai PWM untuk PULSA BELOK, terpisah dari move_min_pwm.
    # Maju butuh 80 baru menggelinding, tapi pulsa belok yang dipendekkan
    # sebanding galat harus tetap boleh turun sampai 45 - kalau ikut lantai
    # maju, galat kecil dan galat besar sama-sama 80 dan overshoot kembali.
    turn_min_pwm: int = 80
    # Selang deteksi (detik): berapa lama robot bergerak BUTA sebelum kamera
    # memberi posisi baru. Dipakai rem prediktif supaya robot tidak melaju
    # penuh melewati pita berhenti. Ukur dari UI ("Deteksi ... ms"): 1520 ms
    # -> 1,52. Naikkan bila inferensi makin lambat.
    detect_latency_s: float = 1.70
    # Setelah sekian detik tanpa deteksi baru, perintah belok diredam bertahap
    # sampai nol pada target_timeout_s. Mencegah perintah lama diulang terus
    # saat inferensi lambat sehingga robot berputar melewati target.
    stale_turn_s: float = 0.6
    # Ambang kemiripan penampilan (0..1) saat memilih ulang target.
    appearance_threshold: float = 0.55
    # Mencari ulang target yang hilang: berputar di tempat dengan PWM pelan
    # ke sisi terakhir target terlihat, dibatasi waktu supaya tidak muter terus.
    # HARUS >= turn_pwm. Kalau turn_pwm 60 dan search_pwm 40, sapuan
    # pencarian justru lebih lemah daripada belok biasa -> motor diam saat
    # mencari walau status "mencari" tampil.
    search_pwm: int = 60
    # Sapuan POROS pada burst 9 derajat / jeda 1,2 detik menyapu ~7 derajat
    # per detik, jadi 360 derajat butuh ~52 detik. Timeout harus memberi
    # ruang untuk itu; kalau tidak robot menyerah sebelum menyelesaikan
    # satu putaran penuh.
    # Sapuan pencarian berhenti tepat setelah satu putaran penuh, dihitung
    # dari sudut PWM yang benar-benar keluar. Timer buta berhenti di ~320
    # derajat karena cap burst_s + jeda tidak pernah menyapu 360.
    search_full_deg: float = 450.0
    search_timeout_s: float = 90.0
    # Mencari target yang hilang tidak boleh berputar terus-menerus: kamera
    # bergerak => gambar blur => model tidak menemukan apa pun, jadi robot
    # berputar makin cepat tanpa henti. Putar sebentar, lalu DIAM cukup lama
    # supaya setidaknya satu frame tajam sempat diproses (inferensi ~1 s di
    # Pi 3B+). Rerata kecepatan putar jadi jauh lebih rendah daripada
    # search_pwm, tapi setiap putaran pasti menghasilkan frame yang bisa
    # dipakai.
    # Siklus 1,0 detik: putar 0,30 detik, diam 0,70 detik. Duty 30% dari
    # search_pwm, jadi putaran lambat tapi setiap jeda pasti menghasilkan
    # frame tajam. Dengan 30% x 55 PWM kira-kira 16 derajat per detik,
    # sapuan penuh 360 derajat butuh ~22 detik -> search_timeout_s 20.
    search_burst_s: float = 0.20
    # Jeda diam setelah sapuan pencarian. HARUS lebih panjang daripada satu
    # siklus inferensi: dengan model 320 di Pi, inferensi ~1,7 detik. 1,20
    # detik berarti robot sudah berputar lagi SEBELUM deteksi dari sapuan
    # pertama selesai diproses - target baru muncul di frame sementara robot
    # sudah berbelok melewatinya. Acuan: 2x waktu inferensi.
    search_settle_s: float = 3.50
    # Sudut yang disapu dalam SATU burst pencarian, derajat. Burst yang terlalu
    # panjang membuat kamera blur sepanjang sapuan; 9 derajat cukup untuk
    # menggeser bidang pandang tanpa mengaburkan seluruh frame. Durasi burst
    # dihitung dari angka ini, bukan ditulis tetap.
    # 9 derajat terlalu sedikit: satu burst menyapu 9 derajat lalu diam 3,5
    # detik = duty 3%, sapuan penuh 360 derajat butuh ~4 menit. 30 derajat
    # per burst memberi duty yang masuk akal dan masih jauh di bawah lebar
    # frame (53) supaya kamera tidak blur sepanjang sapuan.
    search_burst_deg: float = 10.0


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
    pwm_frequency_hz: int


@dataclass
class SensorConfig:
    """Pengaman halangan berbasis sensor jarak (HC-SR04).

    Visi hanya mendeteksi manusia, jadi tembok/kursi/kabel tidak pernah
    menjadi alasan berhenti. Bila sensor mengukur jarak <= stop_distance_cm,
    perintah motor dipaksa nol — aturan ini tidak bisa dilanggar kontroler.
    """

    enabled: bool = False
    # Ambang umum; dipakai semua sensor bila stop_distances_cm kosong.
    stop_distance_cm: float = 25.0
    # Motor tetap berhenti selama hold_s setelah halangan terakhir terlihat,
    # supaya sensor berderit sesaat tidak membuat robot menyentak.
    hold_s: float = 0.4
    # Urutan pin = urutan sensor (default kiri, tengah, kanan).
    trig_pins: Tuple[int, ...] = ()
    echo_pins: Tuple[int, ...] = ()
    labels: Tuple[str, ...] = ("kiri", "tengah", "kanan")
    # Ambang per sensor (cm), sepanjang jumlah sensor. Kosong = semua pakai
    # stop_distance_cm.
    stop_distances_cm: Tuple[float, ...] = ()
    # Jeda antar sensor supaya gema satu sensor tidak tertangkap sensor lain.
    inter_read_s: float = 0.01
    # PWM belok saat menghindar (0..max_pwm), dan margin di atas ambang yang
    # dianggap "jalur depan benar-benar bersih" sebelum kontrol normal kembali.
    avoid_pwm: int = 70
    clear_margin_cm: float = 10.0
    # Sensor menghadap depan: mundur lurus menjauhi halangan tetap diizinkan.
    allow_reverse: bool = True


@dataclass
class AppConfig:
    host: str
    port: int
    camera: CameraConfig
    detection: DetectionConfig
    control: ControlConfig
    hardware: HardwareConfig
    sensors: SensorConfig = field(default_factory=SensorConfig)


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
        ("turn_pwm", control.turn_pwm),
        ("search_pwm", control.search_pwm),
    ):
        if not (0 <= value <= control.max_pwm):
            raise ValueError(f"{name} must be within 0..max_pwm")
    # Tinggi kotak tidak bisa melebihi tinggi frame kerja. Kalau batas atas
    # rentang berhenti >= process_height, kondisi "terlalu dekat -> mundur"
    # mustahil tercapai: robot terus mendekat dan tidak pernah mundur.
    process_height = int(raw["camera"]["process_height"])
    band_high = control.distance_target_height_px + control.distance_tolerance_px
    if band_high >= process_height:
        raise ValueError(
            "distance_target_height_px + distance_tolerance_px "
            f"({band_high}) harus < camera.process_height ({process_height}); "
            "kalau tidak, robot tidak akan pernah mundur"
        )

    sensors_raw = dict(raw.get("sensors") or {})
    for key in ("trig_pins", "echo_pins"):
        sensors_raw[key] = tuple(int(v) for v in (sensors_raw.get(key) or ()))
    if "labels" in sensors_raw:
        sensors_raw["labels"] = tuple(str(v) for v in (sensors_raw["labels"] or ()))
    sensors_raw["stop_distances_cm"] = tuple(
        float(v) for v in (sensors_raw.get("stop_distances_cm") or ())
    )
    sensors = SensorConfig(**sensors_raw)
    if sensors.enabled:
        _validate_sensors(sensors, HardwareConfig(**raw["hardware"]))

    return AppConfig(
        host=str(raw["server"]["host"]),
        port=int(raw["server"]["port"]),
        camera=CameraConfig(**raw["camera"]),
        detection=DetectionConfig(**detection_raw),
        control=control,
        hardware=HardwareConfig(**raw["hardware"]),
        sensors=sensors,
    )


def _validate_sensors(sensors: SensorConfig, hardware: HardwareConfig) -> None:
    """Tolak start bila pengaman dinyalakan tapi wiring di config tidak masuk akal.

    Lebih baik gagal jelas di awal daripada robot berjalan dengan pengaman
    yang dikira aktif.
    """
    count = len(sensors.trig_pins)
    if not count or count != len(sensors.echo_pins):
        raise ValueError("sensors.enabled but trig_pins/echo_pins are empty or mismatched")
    if sensors.stop_distance_cm <= 0:
        raise ValueError("sensors.stop_distance_cm must be > 0")
    if sensors.stop_distances_cm:
        if len(sensors.stop_distances_cm) != count:
            raise ValueError("sensors.stop_distances_cm must have one value per sensor")
        if any(v <= 0 for v in sensors.stop_distances_cm):
            raise ValueError("sensors.stop_distances_cm values must be > 0")
    pins = list(sensors.trig_pins) + list(sensors.echo_pins)
    if len(set(pins)) != len(pins):
        raise ValueError("sensors: every TRIG/ECHO pin must be unique")
    motor_pins = {value for value in vars(hardware).values()
                  if isinstance(value, int) and not isinstance(value, bool)}
    motor_pins.discard(hardware.pwm_frequency_hz)
    clash = sorted(set(pins) & motor_pins)
    if clash:
        raise ValueError(f"sensors: pins {clash} are already used by the motor driver")


def default_config_path() -> str:
    import os
    from pathlib import Path

    return os.environ.get("HTR_CONFIG", str(Path(__file__).resolve().parents[2] / "config.yaml"))
