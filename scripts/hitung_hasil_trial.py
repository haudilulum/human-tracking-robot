#!/usr/bin/env python3
"""Hitung Tabel 4.4 dan 4.6 dari CSV respons trial (data/respons/*.csv).

Satu baris Tabel 4.4 per trial, plus ringkasan rerata +- SD, interval
kepercayaan 95 %, success rate per skenario, dan uji Mann-Whitney antara
latensi 320 dan 640 (kalau tabel_4_5.json memuat kedua ukuran).

Kriteria sukses mengikuti Tabel 3.4:
    S1, S2  target tidak hilang lebih dari 3 detik
    S3, S4  berhenti pada pita berhenti 250-350 piksel (rerata 3 detik terakhir)
    S5      target tidak tertukar - dinilai manual, daftar trial yang GAGAL
            diberikan lewat --s5-gagal S5-03,S5-07

Jalankan dari akar repo, setelah trial selesai:

    .venv/bin/python scripts/hitung_hasil_trial.py
    .venv/bin/python scripts/hitung_hasil_trial.py --s5-gagal S5-04,S5-09
    .venv/bin/python scripts/hitung_hasil_trial.py --kunci-arah px

Keluaran:
    data/trial/tabel_4_4.csv    satu baris per trial
    data/trial/tabel_4_6.json   ringkasan siap dipasang ke laporan
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAND = (250.0, 350.0)      # pita berhenti kendali: 300 +- 30 ditambah histeresis +- 20
HILANG_S = 3.0             # target dianggap hilang bila tidak ada sampel selama ini
EKOR_S = 3.0               # jendela penilaian pita berhenti di akhir trial


def baca(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return [r for r in csv.DictReader(fh) if r.get("t_s")]


def nilai_trial(baris: list[dict], lebar: int) -> dict | None:
    if not baris:
        return None
    t = [float(r["t_s"]) for r in baris]
    galat_px = [float(r["galat_arah"]) * lebar for r in baris]
    tinggi = [float(r["tinggi_px"]) for r in baris]
    rmse = math.sqrt(sum(g * g for g in galat_px) / len(galat_px))
    # Loncatan waktu = selang tanpa kotak target. Deteksi ~1 s, jadi celah
    # 3 s berarti target benar-benar lepas, bukan sekadar satu frame meleset.
    celah = max((b - a for a, b in zip(t, t[1:])), default=0.0)
    ekor = [h for tt, h in zip(t, tinggi) if tt >= t[-1] - EKOR_S]
    rerata_ekor = statistics.fmean(ekor) if ekor else float("nan")
    return {
        "n": len(baris),
        "rmse_px": rmse,
        "celah_maks_s": celah,
        "hilang": celah > HILANG_S,
        "ekor_px": rerata_ekor,
        "di_pita": BAND[0] <= rerata_ekor <= BAND[1],
        "durasi_s": t[-1],
    }


def sukses(skenario: str, v: dict, gagal_manual: set[str]) -> int:
    if skenario in ("S1", "S2"):
        return 0 if v["hilang"] else 1
    if skenario in ("S3", "S4"):
        return 0 if (v["hilang"] or not v["di_pita"]) else 1
    return 0  # S5 dinilai manual lewat --s5-gagal


def ci95(nilai: list[float]) -> tuple[float, float]:
    if len(nilai) < 2:
        return (nilai[0], nilai[0]) if nilai else (0.0, 0.0)
    m = statistics.fmean(nilai)
    sd = statistics.stdev(nilai)
    h = 1.96 * sd / math.sqrt(len(nilai))
    return m - h, m + h


def mann_whitney(a: list[float], b: list[float]) -> dict:
    """Uji Mann-Whitney dua sisi, pendekatan normal (tanpa scipy).

    Cukup untuk n=30 per kelompok; nilai z dan p dilaporkan apa adanya.
    """
    gab = [(v, 0) for v in a] + [(v, 1) for v in b]
    gab.sort()
    rank = [0.0] * len(gab)
    i = 0
    while i < len(gab):
        j = i
        while j + 1 < len(gab) and gab[j + 1][0] == gab[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            rank[k] = r
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(rank, gab) if g == 0)
    n1, n2 = len(a), len(b)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    z = (u1 - mu) / sd if sd else 0.0
    # p dua sisi dari fungsi galat (aproksimasi normal baku).
    p = math.erfc(abs(z) / math.sqrt(2.0))
    # p disimpan apa adanya: pengaruh 320 vs 640 sangat besar sehingga
    # pembulatan 4 desimal menjadikannya 0,0 dan menyulitkan pelaporan.
    return {"U": round(u1, 1), "z": round(z, 2), "p": p}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "respons"))
    ap.add_argument("--out", default=str(ROOT / "data" / "trial"))
    ap.add_argument("--lebar", type=int, default=480)
    ap.add_argument("--s5-gagal", default="", help="mis. S5-03,S5-07")
    ap.add_argument("--rinci", action="store_true",
                    help="cetak satu baris per trial: durasi, celah maksimum, "
                         "rerata tinggi 3 detik terakhir, dan status pita")
    ap.add_argument("--komputasi", default=str(ROOT / "data" / "eval" / "tabel_4_5.json"))
    args = ap.parse_args()

    gagal = {s.strip() for s in args.s5_gagal.split(",") if s.strip()}
    folder = Path(args.dir)
    berkas = sorted(folder.glob("*.csv"))
    if not berkas:
        print(f"tidak ada CSV di {folder}")
        return 1

    # Latensi/FPS/CPU/RAM dari pengukuran komputasi (sama untuk semua trial).
    lat, fps, cpu, ram = 0.0, 0.0, 0.0, 0.0
    mentah: dict = {}
    berkas_komp = Path(args.komputasi)
    if not berkas_komp.exists():
        # Jalur cadangan: pengukuran tanpa --imgsz hanya menulis tabel_4_6.json.
        cadangan = berkas_komp.with_name("tabel_4_6.json")
        if cadangan.exists():
            berkas_komp = cadangan
    if berkas_komp.exists():
        d = json.loads(berkas_komp.read_text())
        # tabel_4_5.json berkunci per ukuran ("320"/"640"); tabel_4_6.json
        # berisi satu entri tanpa kunci.
        if all(isinstance(v, dict) and "latensi_ms" in v for v in d.values()):
            mentah = d
            kunci = sorted(d, key=lambda k: int(k))[0]
            entri = d[kunci]
        else:
            entri = d
        lat = entri["latensi_ms"]["rerata"]
        fps = entri["fps"]
        cpu = entri["cpu_persen"]
        ram = entri["ram_mb"]
    else:
        print("peringatan: tabel komputasi tidak ditemukan; kolom latency/FPS "
              "diisi 0 - jalankan ukur_komputasi.py lebih dulu")

    baris_out, per_skenario = [], {}
    for path in berkas:
        kode = path.stem
        skenario = kode.split("-")[0]
        v = nilai_trial(baca(path), args.lebar)
        if v is None:
            print(f"lewati {kode}: tidak ada sampel")
            continue
        if skenario == "S5":
            ok = 0 if kode in gagal else 1
        else:
            ok = sukses(skenario, v, gagal)
        baris_out.append([kode, skenario, f"{v['rmse_px']:.1f}", f"{fps:.2f}",
                          f"{lat:.0f}", ok])
        per_skenario.setdefault(skenario, []).append((v, ok))
        if args.rinci:
            print(f"{kode}  durasi {v['durasi_s']:5.1f} s  celah {v['celah_maks_s']:4.1f} s"
                  f"  ekor {v['ekor_px']:6.1f} px  pita {'ya' if v['di_pita'] else 'tidak'}"
                  f"  sukses {ok}")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "tabel_4_4.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Trial", "Skenario", "RMSE", "FPS", "Latency (ms)", "Sukses"])
        w.writerows(baris_out)

    semua_rmse = [v["rmse_px"] for grup in per_skenario.values() for v, _ in grup]
    semua_ok = [ok for grup in per_skenario.values() for _, ok in grup]
    lo, hi = ci95(semua_rmse)
    ringkas = {
        "n_trial": len(baris_out),
        "rmse": {"rerata": round(statistics.fmean(semua_rmse), 1),
                 "sd": round(statistics.pstdev(semua_rmse), 1) if len(semua_rmse) > 1 else 0.0,
                 "ci95": [round(lo, 1), round(hi, 1)]},
        "success_rate": round(100.0 * sum(semua_ok) / len(semua_ok), 1),
        "latency_ms": lat, "fps": fps, "cpu": cpu, "ram": ram,
        "per_skenario": {
            s: {"n": len(g),
                "rmse_rerata": round(statistics.fmean(v["rmse_px"] for v, _ in g), 1),
                "sukses": sum(ok for _, ok in g)}
            for s, g in sorted(per_skenario.items())
        },
    }
    if "320" in mentah and "640" in mentah:
        ringkas["mann_whitney_latensi"] = mann_whitney(
            mentah["320"].get("latensi_semua", []),
            mentah["640"].get("latensi_semua", []))

    json_path = outdir / "tabel_4_6.json"
    json_path.write_text(json.dumps(ringkas, indent=2, ensure_ascii=False))

    print(f"{len(baris_out)} trial -> {csv_path}")
    for s, g in sorted(per_skenario.items()):
        print(f"  {s}: {sum(ok for _, ok in g)}/{len(g)} sukses, "
              f"RMSE rerata {statistics.fmean(v['rmse_px'] for v, _ in g):.1f} px")
    print(f"ringkasan -> {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
