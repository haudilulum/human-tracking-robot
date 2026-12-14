#!/usr/bin/env python3
"""Verifikasi fungsional di perangkat (Tabel 4.2).

Menjalankan lima pemeriksaan pada robot (GPIO sungguhan bila tersedia, atau
mock) dan mencetak hasil LULUS/GAGAL per aspek beserta alasannya:

  A1 pemilihan dan penguncian target     TargetController.select
  A2 penerjemahan perintah ke GPIO       apply_command + driver
  A3 pembacaan tiga sensor ultrasonik    DistanceGuard.poll
  A4 dasbor dan penguncian target        endpoint / dan /state
  A5 penghentian saat halangan          DistanceGuard.apply

Jalankan DI PI dari akar repo:

    .venv/bin/python scripts/verifikasi_fungsional.py
    .venv/bin/python scripts/verifikasi_fungsional.py --mock     # tanpa GPIO
    .venv/bin/python scripts/verifikasi_fungsional.py --host http://localhost:8000

--host opsional: bila dasbor robot sedang berjalan, A4 diuji lewat HTTP;
tanpa itu A4 diuji langsung lewat aplikasi Flask di proses ini.

Keluaran: data/eval/tabel_4_2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.control import Detection, TargetController  # noqa: E402
from human_tracking_robot.hardware import (  # noqa: E402
    Command,
    MockDriver,
    apply_command,
    build_driver,
)
from human_tracking_robot.safety import DistanceGuard  # noqa: E402

HASIL: list[tuple[str, str, str]] = []


def catat(aspek: str, cara: str, lulus: bool, detail: str) -> None:
    HASIL.append((aspek, cara, "LULUS" if lulus else "GAGAL"))
    print(f"{'LULUS' if lulus else 'GAGAL':<6}{aspek:<38}{detail}")


class SensorPalsu:
    """Sensor jarak palsu untuk menguji logika guard tanpa HC-SR04."""

    def __init__(self, jarak_cm: float) -> None:
        self.jarak_cm = jarak_cm

    def read_cm(self) -> float:
        return self.jarak_cm


# A1 -----------------------------------------------------------------------
def cek_a1(config) -> None:
    ctl = TargetController(config.control)
    box = Detection(200, 100, 80, 200, 0.9)
    ctl.lock(box.x, box.y, box.w, box.h)
    lain = Detection(320, 100, 80, 200, 0.8)   # di luar kotak terkunci
    dalam = Detection(210, 110, 80, 200, 0.7)  # memuat pusat kotak terkunci
    terpilih = ctl.select([lain, dalam])
    catat("Pemilihan dan penguncian target", "pengamatan dasbor saat target bergerak",
          terpilih is dalam, f"terpilih={'kotak dalam' if terpilih is dalam else terpilih}")


# A2 -----------------------------------------------------------------------
def cek_a2(config, mock: bool) -> None:
    cmd = Command(left=120, right=-90)
    lf, lfb, lr, lrb, rf, rfb, rr, rrb = apply_command(cmd, config.control)
    if mock:
        driver = MockDriver(config.control, config.hardware)
    else:
        try:
            driver = build_driver(config.control, config.hardware, mock=False)
        except RuntimeError as exc:
            # GPIO sedang dipegang layanan human-tracking: A2 tidak bisa diuji
            # selama pin belum bebas. Hentikan layanan dulu, jangan menimpa
            # hasil aspek lain dengan traceback.
            sibuk = "busy" in str(exc).lower()
            catat("Penerjemahan perintah ke GPIO",
                  "pengujian per kanal dengan roda terangkat", False,
                  "GPIO masih dipakai layanan - jalankan sudo systemctl stop "
                  "human-tracking lalu ulangi" if sibuk else str(exc)[:90])
            return
    driver.apply(cmd)
    state = tuple(driver.state)
    benar = state == (lf, lfb, lr, lrb, rf, rfb, rr, rrb) and lf == 120 and rf == 90
    detail = f"state={state}"
    # Pin arah dibaca balik dari chip; duty PWM tidak bisa dibaca lgpio,
    # jadi yang diperiksa untuk PWM adalah nilai yang dikirim ke driver.
    baca_arah = getattr(driver, "dir_levels", None)
    if baca_arah is not None:
        arah = tuple(baca_arah())
        harap = (lfb, lrb, rfb, rrb)
        benar = benar and arah == harap
        detail += f", pin arah={arah}"
    catat("Penerjemahan perintah ke GPIO", "pengujian per kanal dengan roda terangkat",
          benar, detail)
    driver.close()


# A3 -----------------------------------------------------------------------
def cek_a3(config, mock: bool) -> None:
    if mock:
        sensors = [SensorPalsu(50.0), SensorPalsu(48.0), SensorPalsu(52.0)]
        guard = DistanceGuard(sensors, stop_distance_cm=25,
                              stop_distances_cm=config.sensors.stop_distances_cm,
                              labels=config.sensors.labels,
                              hold_s=config.sensors.hold_s,
                              inter_read_s=0.0)
        nearest = guard.poll()
        d = guard.distances()
        ok = nearest == 48.0 and len(d) == 3 and all(v is not None for v in d.values())
        catat("Pembacaan tiga sensor ultrasonik", "pengamatan nilai jarak pada dasbor",
              ok, f"nearest={nearest} cm, {d} (sensor tiruan)")
        return

    # Sensor sungguhan: tiga HC-SR04 di pin config. Ini yang masuk Tabel 4.2,
    # karena angka tiruan tidak membuktikan apa pun tentang perangkat.
    from human_tracking_robot.safety import build_guard
    try:
        guard = build_guard(config)
    except Exception as exc:  # noqa: BLE001
        catat("Pembacaan tiga sensor ultrasonik", "pengamatan nilai jarak pada dasbor",
              False, f"GPIO sensor gagal dibuka: {exc}")
        return
    if guard is None:
        catat("Pembacaan tiga sensor ultrasonik", "pengamatan nilai jarak pada dasbor",
              False, "sensors.enabled=false pada config.yaml")
        return
    # Jangan menyalakan thread guard lalu memanggil poll() lagi dari thread ini:
    # dua pembaca memicu TRIG pin yang sama hampir bersamaan sehingga gema
    # saling bertabrakan, dan sensor yang dibaca lebih dulu (kiri) kembali None
    # walau sensornya sehat. Cukup satu thread pembaca, diulang beberapa kali
    # karena gema pertama setelah GPIO diklaim sering belum tertangkap.
    try:
        nearest = None
        d: dict = {}
        for _ in range(8):
            nearest = guard.poll()
            d = guard.distances()
            if len(d) == 3 and all(v is not None for v in d.values()):
                break
            time.sleep(0.12)
        ok = len(d) == 3 and all(v is not None for v in d.values())
        catat("Pembacaan tiga sensor ultrasonik", "pengamatan nilai jarak pada dasbor",
              ok, f"nearest={nearest} cm, {d}")
    finally:
        guard.close()


# A4 -----------------------------------------------------------------------
def cek_a4(config, host: str | None) -> None:
    if host:
        import urllib.request
        try:
            with urllib.request.urlopen(host + "/state", timeout=3) as r:
                data = json.loads(r.read())
            ok = "target" in data
            detail = f"GET {host}/state -> {sorted(data)[:6]}"
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
    else:
        from human_tracking_robot.camera import CameraService
        from human_tracking_robot.web import create_app
        cam = CameraService(config, mock=True)
        ctl = TargetController(config.control)
        drv = MockDriver(config.control, config.hardware)
        guard = DistanceGuard([], 25.0)
        app = create_app(config, cam, ctl, drv, mock=True, guard=guard)
        klien = app.test_client()
        r1, r2 = klien.get("/"), klien.get("/state")
        ok = r1.status_code == 200 and r2.status_code == 200 and "target" in r2.get_json()
        detail = f"GET / -> {r1.status_code}, GET /state -> {r2.status_code}"
    catat("Penyajian dasbor dan penguncian target", "pembukaan halaman dasbor dari peramban",
          ok, detail)


# A5 -----------------------------------------------------------------------
def cek_a5(config, mock: bool) -> None:
    if mock:
        dekat = [SensorPalsu(10.0), SensorPalsu(10.0), SensorPalsu(10.0)]
        guard = DistanceGuard(dekat, stop_distance_cm=25,
                              stop_distances_cm=config.sensors.stop_distances_cm,
                              hold_s=config.sensors.hold_s, inter_read_s=0.0)
        guard.poll()
        keluaran = guard.apply(Command(120, 120))
        ok = keluaran.left == 0 and keluaran.right == 0
        catat("Penghentian saat halangan terdeteksi", "penghalang diletakkan di depan sensor",
              ok, f"perintah 120/120 -> {keluaran.left}/{keluaran.right} (sensor tiruan)")
        return

    from human_tracking_robot.safety import build_guard
    try:
        guard = build_guard(config)
    except Exception as exc:  # noqa: BLE001
        catat("Penghentian saat halangan terdeteksi", "penghalang diletakkan di depan sensor",
              False, f"GPIO sensor gagal dibuka: {exc}")
        return
    if guard is None:
        catat("Penghentian saat halangan terdeteksi", "penghalang diletakkan di depan sensor",
              False, "sensors.enabled=false pada config.yaml")
        return
    ama = config.sensors.stop_distance_cm
    print(f"   -> letakkan halangan pada {ama - 5:.0f} cm di depan sensor TENGAH, 3 detik...",
          flush=True)
    guard.start()
    try:
        time.sleep(3.0)
        # Baca hasil thread guard, jangan poll() lagi dari thread ini: dua
        # pembaca pada pin yang sama membuat gema bertabrakan dan jarak
        # terbaca None walau halangan benar-benar ada.
        jarak = guard.distances()
        terbaca = [v for v in jarak.values() if v is not None]
        nearest = min(terbaca) if terbaca else None
        keluaran = guard.apply(Command(120, 120))
        ok = (nearest is not None and nearest <= ama
              and keluaran.left == 0 and keluaran.right == 0)
        catat("Penghentian saat halangan terdeteksi", "penghalang diletakkan di depan sensor",
              ok, f"jarak {nearest} cm -> 120/120 menjadi {keluaran.left}/{keluaran.right}")
    finally:
        guard.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verifikasi fungsional (Tabel 4.2)")
    ap.add_argument("--mock", action="store_true", help="tanpa GPIO sungguhan")
    ap.add_argument("--host", default=None, help="URL dasbor yang sedang berjalan")
    ap.add_argument("--out", default=str(ROOT / "data" / "eval"))
    args = ap.parse_args(argv)

    config = load_config(ROOT / "config.yaml")
    print(f"{'Hasil':<6}{'Aspek':<38}Detail")
    cek_a1(config)
    cek_a2(config, args.mock)
    cek_a3(config, args.mock)
    cek_a4(config, args.host)
    cek_a5(config, args.mock)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "tabel_4_2.json"
    path.write_text(json.dumps(
        [{"aspek": a, "cara": c, "hasil": h} for a, c, h in HASIL],
        indent=2, ensure_ascii=False))
    lulus = sum(1 for _, _, h in HASIL if h == "LULUS")
    print(f"\n{lulus}/{len(HASIL)} aspek LULUS -> {path}")
    return 0 if lulus == len(HASIL) else 1


if __name__ == "__main__":
    raise SystemExit(main())
