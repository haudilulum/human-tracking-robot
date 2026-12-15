#!/usr/bin/env python3
"""Periksa kelas pada berkas anotasi YOLO.

Semua kotak harus berkelas 0 (person). Kalau labelImg sempat memakai nama
kelas lain, indeksnya bisa jadi 1 atau lebih dan baca_label di eval_deteksi.py
akan mengabaikannya sehingga kotak itu dianggap tidak ada.

    python3 scripts/cek_kelas.py
    python3 scripts/cek_kelas.py hasil-pi/label     # folder hasil tarikan laptop
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    import sys
    if len(sys.argv) > 1:
        akar = Path(sys.argv[1]).expanduser()
    elif (ROOT / "data" / "label").is_dir():
        akar = ROOT / "data" / "label"
    else:
        akar = ROOT / "hasil-pi" / "label"
    if not akar.is_dir():
        print(f"tidak ada folder {akar}")
        return 1
    total = Counter()
    aneh = []
    for sesi in sorted(p for p in akar.iterdir() if p.is_dir()):
        for txt in sorted(sesi.glob("*.txt")):
            for baris in txt.read_text().splitlines():
                bagian = baris.split()
                if len(bagian) < 5:
                    continue
                kls = bagian[0]
                total[kls] += 1
                if kls != "0":
                    aneh.append(f"{sesi.name}/{txt.name} kelas {kls}")
    print("kelas terpakai :", dict(total) or "(tidak ada kotak)")
    if aneh:
        print(f"!! {len(aneh)} baris berkelas selain 0:")
        for a in aneh[:10]:
            print("  ", a)
        return 1
    print("semua kotak berkelas 0 - aman")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
