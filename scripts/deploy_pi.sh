#!/usr/bin/env bash
# Kirim versi terbaru ke Raspberry Pi tanpa git di Pi.
#
# Jalankan DI LAPTOP, dari folder repo:
#     scripts/deploy_pi.sh              # git pull lalu kirim
#     scripts/deploy_pi.sh --no-pull    # hanya kirim (dipakai hook post-merge)
#     PI=pi@10.40.47.20 scripts/deploy_pi.sh   # kalau mDNS tidak jalan
#     DEST=/home/pi/human-tracking-robot scripts/deploy_pi.sh
#
# Default target: pi@raspberrypi.local:~/human-tracking-robot
# Nama .local dipakai karena IP DHCP Pi sering berubah setelah reboot; ganti
# dengan PI=pi@<ip> bila jaringan tidak punya mDNS/avahi.
# Yang tidak dikirim/terhapus di Pi: .git, .venv, config.local.yaml, data/,
# *.csv, *.log. Model ONNX di models/ ikut tersalin (sekali ~13 MB; sesudahnya
# rsync hanya mengirim bila file berubah), karena model tidak ada di git dan
# tanpa file ini program langsung gagal start di Pi. data/ dikecualikan karena
# isinya rekaman dan anotasi yang hanya ada di Pi — menyalinnya dari laptop
# akan menimpa sesi yang sudah direkam.
set -euo pipefail

PULL=1
for arg in "$@"; do
  case "$arg" in
    --no-pull) PULL=0 ;;
    *) echo "argumen tidak dikenal: $arg (pakai --no-pull)" >&2; exit 2 ;;
  esac
done

PI="${PI:-pi@raspberrypi.local}"
DEST="${DEST:-~/human-tracking-robot}"
SSH_OPTS="${SSH_OPTS:--o ConnectTimeout=10}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$REPO"
echo "== repo: $REPO"
if [ "$PULL" = 1 ]; then
  echo "== tarik commit dari origin"
  git fetch --prune origin
  git pull --ff-only
fi
echo "== HEAD: $(git rev-parse --short HEAD) $(git log -1 --pretty=%s)"

# Cek koneksi dulu: tanpa ini rsync gagal dengan pesan ssh yang membingungkan
# dan hook hanya melaporkan "status 255".
echo "== cek ssh ke $PI"
if ! ssh $SSH_OPTS "$PI" true 2>/dev/null; then
  echo "!! tidak bisa ssh ke $PI" >&2
  echo "   Default sekarang memakai mDNS (raspberrypi.local)." >&2
  echo "   Kalau nama itu tidak resolve, pakai IP langsung:" >&2
  echo "     (jalankan hostname -I di Pi untuk melihat IP-nya)" >&2
  echo "     PI=pi@<ip-pi> scripts/deploy_pi.sh" >&2
  echo "   Cek cepat: ping -c1 raspberrypi.local; ssh pi@raspberrypi.local true" >&2
  exit 3
fi

EXCLUDES=(
  --exclude ".git"
  --exclude ".venv"
  --exclude "__pycache__"
  --exclude "*.pyc"
  --exclude "models/*.part"
  --exclude "config.local.yaml"
  # data/ berisi rekaman dan anotasi yang hanya ada di Pi. Tanpa exclude ini
  # rsync menimpa data sesi di Pi dengan folder kosong milik laptop.
  --exclude "data"
  --exclude "*.csv"
  --exclude "*.log"
  --exclude ".DS_Store"
)

echo "== kirim ke $PI:$DEST"
rsync -av --human-readable -e "ssh $SSH_OPTS" "${EXCLUDES[@]}" ./ "$PI:$DEST/"

echo "== cek setelan efektif di Pi"
ssh $SSH_OPTS "$PI" "cd $DEST && PYTHONPATH=src python3 -c \"from human_tracking_robot.config import load_config; c = load_config('config.yaml'); print(f'model={c.detection.model_path} input={c.detection.input_width} timeout={c.control.target_timeout_s}')\""

echo "== cek model di Pi"
ssh $SSH_OPTS "$PI" "ls -lh $DEST/models/*.onnx 2>/dev/null || echo '!! model belum ada di Pi: jalankan scripts/download_model.py --imgsz 320 (atau salin hasil export dari laptop) lalu ulangi deploy'" || true

echo "== selesai. Restart layanan di Pi:"
echo "   ssh $PI sudo systemctl restart human-tracking-robot"
