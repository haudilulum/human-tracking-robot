#!/usr/bin/env python3
"""Catat satu trial robot-level ke CSV (Tabel 4.4).

Satu baris per trial: 2 metode x 5 skenario x 10 pengulangan = 100 baris.
Trial diberi nama unik: <skenario>-<metode>-<nomor>, mis. S1-AI-01.

Format berkas:
    Trial,Metode,Skenario,RMSE,FPS,Latency (ms),Sukses

Dua cara pakai:

1. Otomatis dari log trial (JSON yang dicatat dasbor/skrip percobaan):
       .venv/bin/python scripts/rekap_trial.py --log data/trial/S1-AI-01.json
   Log berisi minimal:
       {"galat_px": [12, 9, 15, ...],   # galat posisi tiap sampel
        "fps": 11.2, "latency_ms": 89, "sukses": 1}
   RMSE dihitung dari galat_px; kolom lain dibaca langsung.

2. Manual (satu trial, isi tangan):
       .venv/bin/python scripts/rekap_trial.py --trial S1-AI-01 --rmse 14.2 \\
           --fps 11.2 --latency 89 --sukses 1

Keluaran: data/trial/tabel_4_4.csv (baris sama digabung ulang, bukan duplikat),
plus ringkasan per skenario x metode yang dipakai Tabel 4.6.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KOLOM = ["Trial", "Metode", "Skenario", "RMSE", "FPS", "Latency (ms)", "Sukses"]


def parse_trial(kode: str) -> tuple[str, str, str]:
    """'S1-AI-01' -> ('S1-AI-01', 'AI', 'S1')."""
    bagian = kode.split("-")
    if len(bagian) != 3 or bagian[1] not in ("AI", "Baseline"):
        raise SystemExit(f"nama trial tidak valid: {kode} (contoh: S1-AI-01)")
    skenario, metode, nomor = bagian
    return f"{skenario}-{metode}-{nomor}", metode, skenario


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
    """Rerata dan SD per skenario x metode (bahan Tabel 4.6)."""
    grup: dict[tuple[str, str], list[dict]] = {}
    for r in baris.values():
        grup.setdefault((r["Skenario"], r["Metode"]), []).append(r)
    print(f"\n{'Skenario':<10}{'Metode':<10}{'n':>4}{'RMSE':>12}{'FPS':>12}"
          f"{'Latency':>12}{'Sukses %':>10}")
    for (sk, me), rows in sorted(grup.items()):
        def stat(kolom, angka=True):
            vals = [float(r[kolom]) for r in rows]
            rata = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - rata) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
            return (f"{rata:.1f} ± {sd:.1f}" if angka else f"{rata * 100:.0f}")
        print(f"{sk:<10}{me:<10}{len(rows):>4}{stat('RMSE'):>12}{stat('FPS'):>12}"
              f"{stat('Latency (ms)'):>12}{stat('Sukses', False):>10}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Rekap trial robot-level (Tabel 4.4/4.6)")
    ap.add_argument("--trial", help="kode trial, mis. S1-AI-01")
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

    trial, metode, skenario = parse_trial(kode)
    baris[trial] = {"Trial": trial, "Metode": metode, "Skenario": skenario, **nilai}

    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KOLOM)
        w.writeheader()
        for k in sorted(baris, key=lambda s: (s.split("-")[0], s.split("-")[1], s)):
            w.writerow(baris[k])
    print(f"tercatat {trial}: {nilai}")
    print(f"{len(baris)} baris -> {path}")
    if len(baris) > 1:
        ringkas(baris)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
