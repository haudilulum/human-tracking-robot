#!/usr/bin/env python3
"""Rekam respons kendali dan gambar grafiknya (Gambar 4.2).

Menjalankan loop kendali yang sama dengan robot (TargetController + pengaman)
lalu mencatat setiap siklus: waktu, tinggi kotak target, galat arah, dan PWM
kiri/kanan. Keluarannya CSV mentah plus grafik PNG siap dipasang di laporan.

Jalankan dari akar repo:

    # di Pi, kamera + GPIO sungguhan (robot bergerak)
    .venv/bin/python scripts/rekam_respons.py --kode S1 --detik 20

    # tanpa hardware (uji skrip / contoh bentuk grafik)
    .venv/bin/python scripts/rekam_respons.py --kode S1 --detik 20 --mock

    # gambar ulang grafik dari CSV yang sudah ada
    .venv/bin/python scripts/rekam_respons.py --plot data/respons/S1.csv

Keluaran:
    data/respons/S1.csv   t_s, tinggi_px, galat_arah, pwm_kiri, pwm_kanan
    data/respons/S1.png   grafik tiga panel (tinggi, galat, PWM) terhadap waktu

--mock mensimulasikan target yang mendekat dan bergeser ke samping, jadi
bentuk grafiknya menunjukkan perilaku kontroler tanpa robot. Angka grafik
laporan harus berasal dari percobaan sungguhan (tanpa --mock).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_tracking_robot.camera import CameraService  # noqa: E402
from human_tracking_robot.config import load_config  # noqa: E402
from human_tracking_robot.control import TargetController  # noqa: E402
from human_tracking_robot.hardware import MockDriver, build_driver  # noqa: E402
from human_tracking_robot.safety import build_guard  # noqa: E402

KOLOM = ["t_s", "tinggi_px", "galat_arah", "pwm_kiri", "pwm_kanan"]
BAND = 12  # jumlah sampel di tepi grafik untuk rerata baseline


def rekam(config, kode: str, detik: float, mock: bool, outdir: Path,
          pilih: float | None = None) -> Path:
    camera = CameraService(config, mock=mock)
    camera.start()
    controller = TargetController(config.control)
    driver = MockDriver(config.control, config.hardware) if mock else build_driver(
        config.control, config.hardware, mock=False)
    guard = None if mock else build_guard(config)
    if guard is not None:
        guard.start()

    frame_w = config.camera.process_width
    period = max(config.control.control_period_s, 0.02)
    baris = []
    t0 = time.monotonic()
    try:
        # Tunggu deteksi pertama lalu kunci target awal. Bawaannya kotak
        # TERBESAR, yaitu orang terdekat: mengambil dets[0] bisa mengunci orang
        # lain yang kebetulan terdeteksi lebih dulu. Pada skenario dua orang,
        # kotak terbesar belum tentu orang yang dituju, jadi --pilih bisa
        # menetapkan posisi x sasaran (0..1 lebar frame).
        deadline = time.monotonic() + 10.0
        target = None
        while time.monotonic() < deadline and target is None:
            _, dets = camera.snapshot()
            if dets and pilih is None:
                target = max(dets, key=lambda d: d.w * d.h)
            elif dets:
                sasaran_x = pilih * frame_w
                target = min(dets, key=lambda d: abs(d.x + d.w / 2.0 - sasaran_x))
            else:
                time.sleep(0.05)
        if target is None:
            raise SystemExit("tidak ada deteksi; periksa kamera/model atau pakai --mock")
        controller.lock(target.x, target.y, target.w, target.h, target.hist)
        cara = "kotak terbesar" if pilih is None else f"terdekat ke x={pilih:.2f} lebar frame"
        print(f"target dikunci ({cara}): tinggi {target.h:.0f} px, "
              f"pusat x {target.x + target.w / 2:.0f} px dari {frame_w} px")

        while time.monotonic() - t0 < detik:
            mulai = time.monotonic()
            if mock:
                # Target mendekat dan bergeser: tinggi 150 -> 340 px, geser sinus.
                f = (mulai - t0) / max(detik, 1e-6)
                tinggi = 150 + 190 * f
                lebar = tinggi * 0.4
                cx = frame_w / 2 + 90 * np.sin(2 * np.pi * 0.5 * f * 2)
                from human_tracking_robot.control import Detection
                det = Detection(cx - lebar / 2, 360 - tinggi, lebar, tinggi, 0.9)
                dets = [det]
            else:
                _, dets = camera.snapshot()
            cmd, chosen = controller.command(dets, frame_w, now=mulai)
            if guard is not None:
                cmd = guard.apply(cmd, now=mulai)
            driver.apply(cmd)
            box = controller.locked_box
            if box is not None:
                tinggi = box[3]
                galat = (box[0] + box[2] / 2.0 - frame_w / 2.0) / frame_w
                baris.append([f"{mulai - t0:.3f}", f"{tinggi:.1f}",
                              f"{galat:.4f}", cmd.left, cmd.right])
            sisa = period - (time.monotonic() - mulai)
            if sisa > 0:
                time.sleep(sisa)
    finally:
        driver.stop()
        driver.close()
        if guard is not None:
            guard.close()
        camera.stop()

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{kode}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(KOLOM)
        w.writerows(baris)
    print(f"{len(baris)} sampel -> {path}")
    return path


def plot(path: Path) -> Path | None:
    try:
        import matplotlib
    except ModuleNotFoundError:
        # Pi sering tidak punya matplotlib. CSV tetap tersimpan dan tetap sah
        # untuk hitung_hasil_trial.py; grafiknya bisa dibuat di komputer lain:
        #   .venv/bin/python scripts/rekam_respons.py --plot data/respons/S1-01.csv
        print("matplotlib tidak terpasang - PNG dilewati, CSV tetap tersimpan")
        print(f"  grafik bisa dibuat di komputer lain: --plot {path}")
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, tinggi, galat, kiri, kanan = [], [], [], [], []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            t.append(float(r["t_s"]))
            tinggi.append(float(r["tinggi_px"]))
            galat.append(float(r["galat_arah"]))
            kiri.append(int(r["pwm_kiri"]))
            kanan.append(int(r["pwm_kanan"]))
    if not t:
        raise SystemExit(f"{path} kosong")

    kode = path.stem
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True,
                           gridspec_kw={"height_ratios": [2, 2, 2]})
    ax[0].plot(t, tinggi, color="tab:blue")
    ax[0].axhline(300, color="tab:red", ls="--", lw=1, label="target 300 px")
    ax[0].axhspan(275, 325, color="tab:red", alpha=0.12, label="pita 275-325")
    ax[0].set_ylabel("Tinggi kotak (px)")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].plot(t, galat, color="tab:orange")
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].axhspan(-0.10, 0.10, color="tab:green", alpha=0.10, label="toleransi 0,10")
    ax[1].set_ylabel("Galat arah")
    ax[1].legend(loc="upper left", fontsize=8)
    ax[2].plot(t, kiri, label="PWM kiri", color="tab:green")
    ax[2].plot(t, kanan, label="PWM kanan", color="tab:purple")
    ax[2].axhline(0, color="gray", lw=0.8)
    ax[2].set_ylabel("PWM")
    ax[2].set_xlabel("Waktu (s)")
    ax[2].legend(loc="upper left", fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"Respons kendali - {kode}")
    fig.tight_layout()
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"grafik -> {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Rekam respons kendali (Gambar 4.2)")
    ap.add_argument("--kode", default="S1", help="kode skenario untuk nama berkas")
    ap.add_argument("--detik", type=float, default=20.0)
    ap.add_argument("--mock", action="store_true", help="tanpa kamera/GPIO")
    ap.add_argument("--pilih", type=float, default=None,
                    help="pilih kotak terdekat ke posisi x ini (0..1 lebar frame), "
                         "mis. 0.75 untuk orang di kanan; bawaan kotak terbesar")
    ap.add_argument("--plot", default=None, help="gambar ulang dari CSV yang ada")
    ap.add_argument("--out", default=str(ROOT / "data" / "respons"))
    args = ap.parse_args(argv)

    if args.plot:
        plot(Path(args.plot))
        return 0

    config = load_config(ROOT / "config.yaml")
    path = rekam(config, args.kode, args.detik, args.mock, Path(args.out),
                 pilih=args.pilih)
    plot(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
