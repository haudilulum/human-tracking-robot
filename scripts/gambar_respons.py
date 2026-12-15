#!/usr/bin/env python3
"""Susun Gambar 4.2: lima panel respons kendali, satu panel per skenario.

    python3 scripts/gambar_respons.py
    python3 scripts/gambar_respons.py --trial S1-01 S2-03 S3-02 S4-06 S5-04
    python3 scripts/gambar_respons.py --dir data/respons --out gambar_4_2.png

Tanpa --trial, dipakai trial pertama (alfabetis) dari tiap skenario yang
CSV-nya ada. Tiap panel memuat tiga baris: tinggi kotak terhadap target dan
pita berhenti kendali, galat arah, serta PWM roda kiri dan kanan.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SKENARIO = ("S1", "S2", "S3", "S4", "S5")
JUDUL = {
    "S1": "S1 pencahayaan terang",
    "S2": "S2 pencahayaan redup",
    "S3": "S3 jarak awal 1-3 m",
    "S4": "S4 kecepatan bertingkat",
    "S5": "S5 dua orang",
}


def baca(path: Path):
    t, tinggi, galat, kiri, kanan = [], [], [], [], []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if not r.get("t_s"):
                continue
            t.append(float(r["t_s"]))
            tinggi.append(float(r["tinggi_px"]))
            galat.append(float(r["galat_arah"]))
            kiri.append(int(r["pwm_kiri"]))
            kanan.append(int(r["pwm_kanan"]))
    return t, tinggi, galat, kiri, kanan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(ROOT / "data" / "respons"))
    ap.add_argument("--trial", nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "data" / "respons" / "gambar_4_2.png"))
    args = ap.parse_args()

    folder = Path(args.dir)
    pilihan: list[Path] = []
    if args.trial:
        pilihan = [folder / f"{kode}.csv" for kode in args.trial]
    else:
        for s in SKENARIO:
            kandidat = sorted(folder.glob(f"{s}-*.csv"))
            if kandidat:
                pilihan.append(kandidat[0])
    pilihan = [p for p in pilihan if p.exists()]
    if not pilihan:
        print(f"tidak ada CSV respons di {folder}")
        return 1

    n = len(pilihan)
    fig, ax = plt.subplots(n, 3, figsize=(10.0, 2.35 * n), sharex="col",
                           squeeze=False)
    for i, path in enumerate(pilihan):
        kode = path.stem
        sesi = kode.split("-")[0]
        t, tinggi, galat, kiri, kanan = baca(path)
        a0, a1, a2 = ax[i][0], ax[i][1], ax[i][2]
        a0.plot(t, tinggi, color="tab:blue", lw=1.0)
        a0.axhline(300, color="tab:red", ls="--", lw=0.9)
        a0.axhspan(250, 350, color="tab:red", alpha=0.10)
        a0.set_ylim(0, max(380, max(tinggi) * 1.05))
        a0.set_title(f"{JUDUL.get(sesi, sesi)} - {kode}", fontsize=8.5, loc="left")
        a1.plot(t, galat, color="tab:orange", lw=1.0)
        a1.axhline(0, color="gray", lw=0.7)
        a1.axhspan(-0.10, 0.10, color="tab:green", alpha=0.10)
        a2.plot(t, kiri, label="kiri", color="tab:green", lw=0.9)
        a2.plot(t, kanan, label="kanan", color="tab:purple", lw=0.9)
        a2.axhline(0, color="gray", lw=0.7)
        a2.set_xlabel("Waktu (s)", fontsize=8)
        if i == 0:
            a0.set_title("Tinggi kotak (px)\n" + a0.get_title(), fontsize=8.5, loc="left")
            a1.set_title("Galat arah", fontsize=8.5, loc="left")
            a2.set_title("PWM kiri dan kanan", fontsize=8.5, loc="left")
        else:
            a1.set_title("", fontsize=8)
            a2.set_title("", fontsize=8)
        for a in (a0, a1, a2):
            a.grid(alpha=0.25)
            a.tick_params(labelsize=7.5)
    ax[0][2].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"gambar -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
