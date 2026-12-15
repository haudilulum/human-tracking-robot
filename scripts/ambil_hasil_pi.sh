#!/usr/bin/env bash
# Ambil hasil pengujian dari Pi ke laptop. Kebalikan deploy_pi.sh, dan hanya
# untuk data - kode tetap dikirim lewat deploy_pi.sh satu arah.
#
# Jalankan DI LAPTOP, dari folder repo:
#     scripts/ambil_hasil_pi.sh                     # hasil uji ke ./hasil-pi
#     PI=pi@10.40.47.20 scripts/ambil_hasil_pi.sh   # kalau mDNS tidak jalan
#     OUT=~/unduhan/hasil scripts/ambil_hasil_pi.sh
#     scripts/ambil_hasil_pi.sh --semua             # ikut frame dan video
#
# Yang diambil (relatif terhadap data/ di Pi):
#   eval/     tabel_4_2.json, tabel_4_3.csv, tabel_4_6.json
#   respons/  <kode>.csv + <kode>.png  -> Tabel 4.4 dan Gambar 4.2
#   trial/    tabel_4_4.csv
#   label/    anotasi YOLO (kecil, perlu untuk Tabel 4.3)
#   kontak/   lembar kontak anotasi (PNG kecil, hasil kontak_anotasi.py)
# frame/ dan video/ hanya dengan --semua, karena bisa ratusan MB.
#
# Tidak memakai --delete: berkas di laptop hanya ditambah atau ditimpa, tidak
# ada yang dihapus, dan tidak ada apa pun di Pi yang berubah.
set -euo pipefail

SEMUA=0
for arg in "$@"; do
  case "$arg" in
    --semua) SEMUA=1 ;;
    *) echo "argumen tidak dikenal: $arg (pakai --semua untuk ikut frame/video)" >&2; exit 2 ;;
  esac
done

PI="${PI:-pi@raspberrypi.local}"
DEST="${DEST:-~/human-tracking-robot}"
OUT="${OUT:-hasil-pi}"
SSH_OPTS="${SSH_OPTS:--o ConnectTimeout=10}"

echo "== cek ssh ke $PI"
if ! ssh $SSH_OPTS "$PI" true 2>/dev/null; then
  echo "!! tidak bisa ssh ke $PI" >&2
  echo "   Kalau raspberrypi.local tidak resolve, pakai IP langsung:" >&2
  echo "     PI=pi@<ip-pi> scripts/ambil_hasil_pi.sh" >&2
  exit 3
fi

mkdir -p "$OUT"
SUMBER=(eval respons trial label kontak)
[ "$SEMUA" = 1 ] && SUMBER+=(frame video)

for sub in "${SUMBER[@]}"; do
  # --ignore-missing-args: folder yang belum ada di Pi dilewati tanpa error.
  rsync -az --human-readable --ignore-missing-args -e "ssh $SSH_OPTS" \
    "$PI:$DEST/data/$sub" "$OUT/"
done

echo "== hasil di $OUT ($(du -sh "$OUT" | cut -f1))"
find "$OUT" -maxdepth 2 -type f \( -name '*.csv' -o -name '*.json' -o -name '*.png' \) \
  -printf '%10s  %p\n' | sort -k2
