#!/usr/bin/env python3
"""Catat satu trial robot-level ke CSV (Tabel 4.4).

Satu baris per trial: 5 skenario x 10 pengulangan = 50 baris.
Trial diberi nama unik: <skenario>-<nomor>, mis. S1-01.

Metode tidak dicatat: hanya metode usulan yang mengendalikan robot. Baseline
HOG+SVM terlalu lambat untuk real-time (6x detektor AI), jadi hanya dipakai di
evaluasi frame-level Tabel 4.3 yang tidak menuntut waktu nyata.

Format berkas:
    Trial,Skenario,RMSE,FPS,Latency (ms),Sukses

Dua cara pakai:

1. Otomatis dari log trial (JSON yang dicatat dasbor/skrip percobaan):
       .venv/bin/python scripts/rekap_trial.py --log data/trial/S1-01.json
   Log berisi minimal:
       {"galat_px": [12, 9, 15, ...],   # galat posisi tiap sampel
        "fps": 11.2, "latency_ms": 89, "sukses": 1}
   RMSE dihitung dari galat_px; kolom lain dibaca langsung.

2. Manual (satu trial, isi tangan):
       .venv/bin/python scripts/rekap_trial.py --trial S1-01 --rmse 14.2 \\
           --fps 11.2 --latency 89 --sukses 1

Keluaran: data/trial/tabel_4_4.csv (baris sama digabung ulang, bukan duplikat),
plus ringkasan per skenario yang dipakai Tabel 4.6.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KOLOM = ["Trial", "Skenario", "RMSE", "FPS", "Latency (ms)", "Sukses"]


def parse_trial(kode: str) -> tuple[str, str]:
    """'S1-01' -> ('S1-01', 'S1'). Metode tidak ikut: hanya metode usulan
    yang mengendalikan robot. Baseline HOG hanya dipakai di Tabel 4.3."""
    bagian = kode.split("-")
    if len(bagian) != 2 or not bagian[0].startswith("S") or not bagian[1].isdigit():
        raise SystemExit(f"nama trial tidak valid: {kode} (contoh: S1-01)")
    skenario, nomor = bagian
    return f"{skenario}-{nomor}", skenario


def dari_log(path: Path) -> dict:
    data = json.loads(path.read_text())
    galat = data.get("galat_px") or []
    rmse = math.sqrt(sum(e * e for e in galat) / len(galat)) if galat else data.get("rmse", 0.0)
    return {
        "RMSE": f"{rmse:.2f}",
        "FPS": f"{data.get('fps', 0):.1f}",
        "Latency (ms)": f"{data.get('latency_ms', 0):.0f}",
        "Sukses": str(int(bool(data.get("sukses", 0)))),
    }


def baca_csv(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {r["Trial"]: r for r in csv.DictReader(fh)}


def ringkas(baris: dict[str, dict]) -> None:
    """Rerata dan SD per skenario (bahan Tabel 4.6)."""
    grup: dict[str, list[dict]] = {}
    for r in baris.values():
        grup.setdefault(r["Skenario"], []).append(r)
    print(f"\n{'Skenario':<10}{'n':>4}{'RMSE':>14}{'FPS':>14}"
          f"{'Latency':>14}{'Sukses %':>10}")
    for sk, rows in sorted(grup.items()):
        def stat(kolom, angka=True):
            vals = [float(r[kolom]) for r in rows]
            rata = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - rata) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
            return (f"{rata:.1f} ± {sd:.1f}" if angka else f"{rata * 100:.0f}")
        print(f"{sk:<10}{len(rows):>4}{stat('RMSE'):>14}{stat('FPS'):>14}"
              f"{stat('Latency (ms)'):>14}{stat('Sukses', False):>10}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Rekap trial robot-level (Tabel 4.4/4.6)")
    ap.add_argument("--trial", help="kode trial, mis. S1-01")
    ap.add_argument("--log", help="berkas JSON log trial")
    ap.add_argument("--rmse", type=float)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--latency", type=float)
    ap.add_argument("--sukses", type=int, choices=[0, 1])
    ap.add_argument("--out", default=str(ROOT / "data" / "trial"))
    args = ap.parse_args(argv)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "tabel_4_4.csv"
    baris = baca_csv(path)

    if args.log:
        kode = Path(args.log).stem
        nilai = dari_log(Path(args.log))
    elif args.trial:
        kode = args.trial
        nilai = {
            "RMSE": f"{args.rmse:.2f}" if args.rmse is not None else "",
            "FPS": f"{args.fps:.1f}" if args.fps is not None else "",
            "Latency (ms)": f"{args.latency:.0f}" if args.latency is not None else "",
            "Sukses": str(args.sukses) if args.sukses is not None else "",
        }
    else:
        ap.error("berikan --log atau --trial")

    trial, skenario = parse_trial(kode)
    baris[trial] = {"Trial": trial, "Skenario": skenario, **nilai}

    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KOLOM)
        w.writeheader()
        for k in sorted(baris, key=lambda s: (s.split("-")[0], int(s.split("-")[1]))):
            w.writerow(baris[k])
    print(f"tercatat {trial}: {nilai}")
    print(f"{len(baris)} baris -> {path}")
    if len(baris) > 1:
        ringkas(baris)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
