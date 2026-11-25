#!/usr/bin/env bash
# Kirim versi terbaru ke Raspberry Pi tanpa git di Pi.
#
# Jalankan DI LAPTOP, dari folder repo:
#     scripts/deploy_pi.sh              # git pull lalu kirim
#     scripts/deploy_pi.sh --no-pull    # hanya kirim (dipakai hook post-merge)
#     PI=pi@10.40.47.20 scripts/deploy_pi.sh
#     DEST=/home/pi/human-tracking-robot scripts/deploy_pi.sh
#
# Default target: pi@10.40.47.20:~/human-tracking-robot
# Yang tidak dikirim/terhapus di Pi: .git, .venv, config.local.yaml, *.csv,
# *.log. Model ONNX di models/ ikut tersalin (sekali ~13 MB; sesudahnya rsync
# hanya mengirim bila file berubah), karena model tidak ada di git dan tanpa
# file ini program langsung gagal start di Pi.
set -euo pipefail

PULL=1
for arg in "$@"; do
  case "$arg" in
    --no-pull) PULL=0 ;;
    *) echo "argumen tidak dikenal: $arg (pakai --no-pull)" >&2; exit 2 ;;
  esac
done

PI="${PI:-pi@10.40.47.20}"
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

EXCLUDES=(
  --exclude ".git"
  --exclude ".venv"
  --exclude "__pycache__"
  --exclude "*.pyc"
  --exclude "models/*.part"
  --exclude "config.local.yaml"
  --exclude "*.csv"
  --exclude "*.log"
  --exclude ".DS_Store"
)

echo "== kirim ke $PI:$DEST"
rsync -av --human-readable -e "ssh $SSH_OPTS" "${EXCLUDES[@]}" ./ "$PI:$DEST/"

echo "== cek setelan efektif di Pi"
ssh $SSH_OPTS "$PI" "cd $DEST && PYTHONPATH=src python3 -c \"from human_tracking_robot.config import load_config; c = load_config('config.yaml'); print(f'model={c.detection.model_path} input={c.detection.input_width} timeout={c.control.target_timeout_s}')\""

echo "== cek model di Pi"
ssh $SSH_OPTS "$PI" "ls -lh $DEST/models/*.onnx 2>/dev/null || echo '!! model belum ada di Pi: jalankan scripts/download_model.py --imgsz 416 (atau salin hasil export dari laptop) lalu ulangi deploy'" || true

echo "== selesai. Restart layanan di Pi:"
echo "   ssh $PI sudo systemctl restart human-tracking-robot"
