#!/usr/bin/env bash
# Pasang hook git di LAPTOP: setiap `git pull` yang sukses langsung
# menyalin repo ke Pi lewat scripts/deploy_pi.sh --no-pull.
#
#     scripts/install_deploy_hook.sh
#     PI=pi@10.40.47.20 scripts/install_deploy_hook.sh   # bila tanpa mDNS
#
# Hapus lagi:  rm .git/hooks/post-merge
#
# Penting: tanpa argumen PI, hook TIDAK menyimpan alamat apa pun. Ia memakai
# default scripts/deploy_pi.sh (pi@raspberrypi.local), sehingga perubahan
# alamat di masa depan cukup lewat git pull, tidak perlu memasang hook ulang.
# Alamat IP yang ditulis mati di hook pernah membuat deploy terus gagal
# setelah Pi mendapat IP baru dari DHCP.
set -euo pipefail

# Kosong = ikut default deploy_pi.sh (mDNS).
PI="${PI:-}"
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
# PI hanya diisi bila saat instalasi diberi PI=...; kalau tidak, deploy_pi.sh
# memakai default pi@raspberrypi.local.
__PI_EXPORT__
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

if [ -n "$PI" ]; then
  # Ganti penanda dengan export PI; karakter | dipakai sebagai pemisah sed.
  python3 - "$HOOK" "$PI" <<'PY_EOF'
import sys
path, target = sys.argv[1], sys.argv[2].replace("|", "\\|")
with open(path, encoding="utf-8") as f:
    text = f.read()
text = text.replace("__PI_EXPORT__", f'export PI="{target}"')
with open(path, "w", encoding="utf-8") as f:
    f.write(text)
PY_EOF
else
  sed -i '/__PI_EXPORT__/d' "$HOOK"
fi
chmod +x "$HOOK"

echo "Hook terpasang: $HOOK"
if [ -n "$PI" ]; then
  echo "Target Pi      : $PI (tertulis mati di hook)"
else
  echo "Target Pi      : default scripts/deploy_pi.sh (pi@raspberrypi.local)"
fi
echo "Log            : /tmp/deploy_pi_hook.log"
