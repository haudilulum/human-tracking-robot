#!/usr/bin/env bash
# Pasang hook git di LAPTOP: setiap `git pull` yang sukses langsung
# menyalin repo ke Pi lewat scripts/deploy_pi.sh --no-pull.
#
#     scripts/install_deploy_hook.sh
#     PI=pi@10.40.47.20 scripts/install_deploy_hook.sh   # bila tanpa mDNS
#
# Hapus lagi:  rm .git/hooks/post-merge
set -euo pipefail

# raspberrypi.local lebih tahan reboot daripada IP DHCP.
PI="${PI:-pi@raspberrypi.local}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [ ! -d .git ]; then
  echo "Bukan repo git: $REPO" >&2
  exit 1
fi

HOOK=".git/hooks/post-merge"
# Heredoc dikutip: tanpa itu $... dan $(...) dieksekusi saat hook ditulis.
cat > "$HOOK" <<'HOOK_EOF'
#!/usr/bin/env bash
# Dipasang oleh scripts/install_deploy_hook.sh — jangan edit manual.
repo="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
[ -n "$repo" ] || exit 0
export PI="${PI:-__PI_TARGET__}"
# BatchMode: hook tidak boleh menggantung menunggu password.
export SSH_OPTS="${SSH_OPTS:--o ConnectTimeout=10 -o BatchMode=yes}"
log=/tmp/deploy_pi_hook.log
echo "== $(date +%H:%M:%S) post-merge" >>"$log"
"$repo/scripts/deploy_pi.sh" --no-pull >>"$log" 2>&1
status=$?
if [ $status -ne 0 ]; then
  echo "deploy ke Pi gagal (status $status), lihat $log" >&2
fi
exit 0
HOOK_EOF
sed -i "s|__PI_TARGET__|$PI|g" "$HOOK"
chmod +x "$HOOK"

echo "Hook terpasang: $HOOK"
echo "Target Pi      : $PI:~/human-tracking-robot"
echo "Log            : /tmp/deploy_pi_hook.log"
