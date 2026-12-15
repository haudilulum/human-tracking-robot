#!/usr/bin/env python3
"""Perbaiki labelImg yang crash karena PyQt5 menolak nilai float.

Gejalanya di Python 3.10 + PyQt5 baru:

    TypeError: setValue(self, int): argument 1 has unexpected type 'float'
    TypeError: arguments did not match any overloaded call: drawLine(...)

Penyebabnya labelImg 1.8.6 menghitung posisi gulir dan garis dengan float,
sedangkan PyQt5 versi baru mewajibkan int. Skrip ini memasang int(...) di
keempat tempat itu pada labelImg yang terpasang (tidak menyentuh kode repo).

Jalankan dari mana saja:

    python3 perbaiki_labelimg.py
    python3 perbaiki_labelimg.py --dir ~/.local/lib/python3.10/site-packages

Setelah itu labelImg dijalankan ulang seperti biasa.
"""
from __future__ import annotations

import argparse
import py_compile
import sys
from pathlib import Path

GANTI = [
    ("bar.setValue(bar.value() + bar.singleStep() * units)",
     "bar.setValue(int(bar.value() + bar.singleStep() * units))"),
    ("h_bar.setValue(new_h_bar_value)",
     "h_bar.setValue(int(round(new_h_bar_value)))"),
    ("v_bar.setValue(new_v_bar_value)",
     "v_bar.setValue(int(round(new_v_bar_value)))"),
    ("p.drawRect(left_top.x(), left_top.y(), rect_width, rect_height)",
     "p.drawRect(int(left_top.x()), int(left_top.y()), int(rect_width), int(rect_height))"),
    ("p.drawLine(self.prev_point.x(), 0, self.prev_point.x(), self.pixmap.height())",
     "p.drawLine(int(self.prev_point.x()), 0, int(self.prev_point.x()), self.pixmap.height())"),
    ("p.drawLine(0, self.prev_point.y(), self.pixmap.width(), self.prev_point.y())",
     "p.drawLine(0, int(self.prev_point.y()), self.pixmap.width(), int(self.prev_point.y()))"),
]


def cari_paket(mulai: Path) -> list[Path]:
    """Temukan labelImg.py dan canvas.py dari folder site-packages."""
    hasil = []
    for rel in ("labelImg/labelImg.py", "labelImg.py"):
        p = mulai / rel
        if p.exists():
            hasil.append(p)
    for rel in ("libs/canvas.py", "labelImg/libs/canvas.py"):
        p = mulai / rel
        if p.exists():
            hasil.append(p)
    return hasil


def patch(path: Path) -> int:
    teks = path.read_text()
    jumlah = 0
    for lama, baru in GANTI:
        if lama in teks:
            teks = teks.replace(lama, baru)
            jumlah += 1
    if jumlah:
        path.write_text(teks)
        py_compile.compile(str(path), doraise=False)
    return jumlah


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=None,
                    help="folder site-packages tempat labelImg terpasang")
    args = ap.parse_args()

    if args.dir:
        kandidat = [Path(args.dir).expanduser()]
    else:
        kandidat = []
        for d in sys.path:
            p = Path(d or ".").expanduser()
            if p.is_dir() and (p / "labelImg").is_dir():
                kandidat.append(p)
        import site
        try:
            kandidat.append(Path(site.getusersitepackages()))
        except Exception:
            pass

    disentuh = 0
    for sp in kandidat:
        for berkas in cari_paket(sp):
            n = patch(berkas)
            if n:
                print(f"{berkas}: {n} tempat diperbaiki")
                disentuh += 1
    if not disentuh:
        print("tidak menemukan labelImg yang perlu diperbaiki; "
              "coba sebutkan lokasinya lewat --dir")
        return 1
    print("selesai - jalankan ulang labelImg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
