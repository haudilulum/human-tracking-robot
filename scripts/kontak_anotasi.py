#!/usr/bin/env python3
"""Lembar kontak anotasi: tempel banyak frame berlabel ke satu gambar.

Dipakai untuk memeriksa hasil pra-anotasi dengan cepat: buka satu PNG berisi
20 frame, lihat frame mana yang kotaknya kurang atau berlebih, baru buka frame
itu satu per satu di labelImg. Jauh lebih cepat daripada membuka 100 frame.

Kotak digambar dari berkas .txt YOLO yang sudah ada, jadi yang terlihat adalah
apa yang benar-benar akan dinilai eval_deteksi.py, bukan tebakan ulang model.

Jalankan (laptop atau Pi):

    .venv/bin/python scripts/kontak_anotasi.py --kode S5
    .venv/bin/python scripts/kontak_anotasi.py --kode S5 --daftar s5_satu_kotak.txt
    .venv/bin/python scripts/kontak_anotasi.py --kode S5 --kolom 4 --baris 4

Hasil: data/kontak/<sesi>_<n>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def baca_kotak(path_label: Path, lebar: int, tinggi: int):
    """Kembalikan list (x1, y1, x2, y2) dalam piksel dari .txt YOLO."""
    kotak = []
    if not path_label.exists():
        return kotak
    for baris in path_label.read_text().splitlines():
        bagian = baris.split()
        if len(bagian) < 5:
            continue
        _, cx, cy, w, h = (float(v) for v in bagian[:5])
        x1 = int((cx - w / 2) * lebar)
        y1 = int((cy - h / 2) * tinggi)
        x2 = int((cx + w / 2) * lebar)
        y2 = int((cy + h / 2) * tinggi)
        kotak.append((x1, y1, x2, y2))
    return kotak


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Lembar kontak frame berlabel")
    ap.add_argument("--kode", nargs="+", required=True, help="sesi, mis. S5")
    ap.add_argument("--frame", default=str(ROOT / "data" / "frame"))
    ap.add_argument("--label", default=str(ROOT / "data" / "label"))
    ap.add_argument("--out", default=str(ROOT / "data" / "kontak"))
    ap.add_argument("--daftar", default=None,
                    help="berkas berisi nama frame (tanpa ekstensi), satu per baris")
    ap.add_argument("--kolom", type=int, default=5)
    ap.add_argument("--baris", type=int, default=4)
    ap.add_argument("--lebar", type=int, default=320, help="lebar tiap sel (piksel)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_lembar = max(1, args.kolom * args.baris)

    daftar_pilih = None
    if args.daftar:
        daftar_pilih = {b.strip() for b in Path(args.daftar).read_text().split() if b.strip()}

    for kode in args.kode:
        frame_dir = Path(args.frame) / kode
        label_dir = Path(args.label) / kode
        if not frame_dir.is_dir():
            print(f"{kode}: direktori frame tidak ada ({frame_dir})")
            continue
        frames = sorted(p for p in frame_dir.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
        if daftar_pilih is not None:
            frames = [p for p in frames if p.stem in daftar_pilih]
        if not frames:
            print(f"{kode}: tidak ada frame yang cocok")
            continue

        print(f"{kode}: {len(frames)} frame -> {per_lembar} per lembar")
        for awal in range(0, len(frames), per_lembar):
            batch = frames[awal:awal + per_lembar]
            sel = []
            for path in batch:
                img = cv2.imread(str(path))
                if img is None:
                    continue
                kotak = baca_kotak(label_dir / (path.stem + ".txt"), img.shape[1], img.shape[0])
                for (x1, y1, x2, y2) in kotak:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
                gen = img.shape[1]
                skala = args.lebar / gen
                kecil = cv2.resize(img, (args.lebar, int(img.shape[0] * skala)))
                cv2.putText(kecil, f"{path.stem} ({len(kotak)})", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(kecil, f"{path.stem} ({len(kotak)})", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                sel.append(kecil)

            if not sel:
                continue
            tinggi_sel = max(s.shape[0] for s in sel)
            lebar_sel = max(s.shape[1] for s in sel)
            kanvas = np.full((args.baris * tinggi_sel, args.kolom * lebar_sel, 3), 30, dtype=np.uint8)
            for i, s in enumerate(sel):
                r, c = divmod(i, args.kolom)
                kanvas[r * tinggi_sel:r * tinggi_sel + s.shape[0],
                       c * lebar_sel:c * lebar_sel + s.shape[1]] = s
            nomor = awal // per_lembar + 1
            tujuan = out_dir / f"{kode}_{nomor:02d}.png"
            cv2.imwrite(str(tujuan), kanvas)
            print(f"  {tujuan} ({len(sel)} frame)")
    print("selesai")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
