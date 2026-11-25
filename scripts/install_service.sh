#!/usr/bin/env bash
# Pasang layanan systemd supaya robot jalan otomatis saat Pi menyala.
#
# Jalankan DI PI (dari folder repo):
#     scripts/install_service.sh
#     scripts/install_service.sh --mock-motors    # uji web+kamera tanpa GPIO
#     scripts/install_service.sh --dry-run        # cetak unit saja, tidak pasang
#
# Setelah terpasang:
#     sudo systemctl restart human-tracking-robot
#     sudo systemctl status  human-tracking-robot
#     journalctl -u human-tracking-robot -f
set -euo pipefail

ARGS=()
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --mock-motors) ARGS+=(--mock-motors) ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "argumen tidak dikenal: $arg" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venv/bin/python"
UNIT="${UNIT:-/etc/systemd/system/human-tracking-robot.service}"

if [ ! -x "$PY" ]; then
  echo "venv tidak ditemukan: $PY" >&2
  echo "Buat dulu: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# Layanan berjalan sebagai root: akses /dev/gpiochip* dan kamera tidak selalu
# tersedia untuk user biasa, dan robot ini tidak menangani input jaringan tak
# tepercaya selain dashboard lokal.
UNIT_TEXT="[Unit]
Description=Human tracking robot (kamera + deteksi YOLO + driver MX1508)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=$REPO
Environment=PYTHONPATH=src
Environment=PYTHONUNBUFFERED=1
ExecStart=$PY -m human_tracking_robot ${ARGS[*]:-}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target"

if [ "$DRY_RUN" = 1 ]; then
  echo "$UNIT_TEXT"
  exit 0
fi

TMP="$(mktemp)"
printf '%s\n' "$UNIT_TEXT" > "$TMP"
if [ -w "$(dirname "$UNIT")" ]; then
  install -m 644 "$TMP" "$UNIT"
else
  sudo install -m 644 "$TMP" "$UNIT"
fi
rm -f "$TMP"

sudo systemctl daemon-reload
sudo systemctl enable --now human-tracking-robot
sleep 2
systemctl --no-pager --lines=10 status human-tracking-robot || true
echo
echo "Log langsung: journalctl -u human-tracking-robot -f"
