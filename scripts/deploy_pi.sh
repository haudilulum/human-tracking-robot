#!/usr/bin/env bash
# Kirim versi terbaru ke Raspberry Pi tanpa git di Pi.
#
# Jalankan DI LAPTOP (folder repo ini):
#     scripts/deploy_pi.sh
#     PI=pi@192.168.1.20 scripts/deploy_pi.sh
#     DEST=/home/pi/human-tracking-robot PI=pi@namapi.local scripts/deploy_pi.sh
#
# Pi tidak perlu akses GitHub: laptop yang menarik commit, lalu rsync menyalin
# isi repo. File khusus mesin (config.local.yaml), venv, model, dan log tidak
# ikut terkirim maupun terhapus.
set -euo pipefail

PI="${PI:-pi@raspberrypi.local}"
DEST="${DEST:-~/human-tracking-robot}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$REPO"
echo "== repo: $REPO"
echo "== tarik commit dari origin"
git fetch --prune origin
git pull --ff-only
echo "== HEAD: $(git rev-parse --short HEAD) $(git log -1 --pretty=%s)"

EXCLUDES=(
  --exclude ".git"
  --exclude ".venv"
  --exclude "__pycache__"
  --exclude "*.pyc"
  --exclude "models"
  --exclude "config.local.yaml"
  --exclude "*.csv"
  --exclude "*.log"
  --exclude ".DS_Store"
)

echo "== kirim ke $PI:$DEST"
rsync -av --human-readable "${EXCLUDES[@]}" ./ "$PI:$DEST/"

echo "== cek setelan efektif di Pi"
ssh "$PI" "cd $DEST && PYTHONPATH=src python3 -c \"from human_tracking_robot.config import load_config; c = load_config('config.yaml'); print(f'model={c.detection.model_path} input={c.detection.input_width} timeout={c.control.target_timeout_s}')\""

echo "== selesai. Restart layanan di Pi:"
echo "   ssh $PI sudo systemctl restart human-tracking-robot"
