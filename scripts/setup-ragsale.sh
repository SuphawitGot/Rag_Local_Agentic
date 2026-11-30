#!/usr/bin/env bash
# Set up RagSale on the office PC, once (nobody maintains it afterwards):
#   - the "RagSale" desktop icon: it opens a window that runs RagSale; closing the window stops it,
#     and the window restarts RagSale by itself 15 s after a crash (scripts/start-ragsale.sh),
#   - Qwen pinned under RagSale's own name, so a later `ollama pull` cannot change it,
#   - the admin page's password (asked once, if none is set),
#   - a backup every day at 12:30 (a day the PC was off runs at the next login), the last 10 kept.
# 2026-11-26: RagSale ran as a background service with a "Stop RagSale" icon for a few hours; the
# user chose the window instead. This script removes that service if it is installed.
# Run once from the RagSale folder:  bash scripts/setup-ragsale.sh
# Undo the daily backup:              bash scripts/setup-ragsale.sh --remove
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNITS="$HOME/.config/systemd/user"
PORT="${RAGSALE_PORT:-8000}"

remove_old_service() {
    if [ -f "$UNITS/ragsale.service" ]; then
        systemctl --user stop ragsale.service 2>/dev/null || true
        systemctl --user disable ragsale.service 2>/dev/null || true
        rm -f "$UNITS/ragsale.service"
        systemctl --user daemon-reload
        echo "Removed the background RagSale service. RagSale now runs in its window."
    fi
    rm -f "$HOME/Desktop/Stop RagSale.desktop" "$HOME/.local/share/applications/Stop RagSale.desktop"
}

if [ "${1:-}" = "--remove" ]; then
    remove_old_service
    systemctl --user disable --now ragsale-backup.timer 2>/dev/null || true
    rm -f "$UNITS/ragsale-backup.service" "$UNITS/ragsale-backup.timer"
    systemctl --user daemon-reload
    echo "Removed the daily backup. Back up by hand with:  uv run python -m ragsale.backup"
    exit 0
fi

UV="$(command -v uv || true)"
[ -n "$UV" ] || { echo "Cannot find uv; run this from the terminal you use for RagSale."; exit 1; }
[ -f "$ROOT/frontend/dist/index.html" ] || { echo "The website is not built: run  pnpm --dir frontend build  first."; exit 1; }
systemctl is-enabled --quiet ollama 2>/dev/null || echo "Note: the Ollama service is not enabled; run  sudo systemctl enable ollama"

remove_old_service

# Qwen under RagSale's own name, so a later `ollama pull qwen3:14b` cannot change the model it uses.
if ! ollama show ragsale-qwen3-14b >/dev/null 2>&1; then
    ollama show qwen3:14b >/dev/null 2>&1 || { echo "Qwen is missing: run  ollama pull qwen3:14b  first."; exit 1; }
    ollama cp qwen3:14b ragsale-qwen3-14b
fi

# The admin page (/admin: remove/restore files, projects) needs one password, held by one person.
if ! "$UV" run --frozen --offline python -m ragsale.admin --status | grep -q "is set"; then
    echo "Choose the admin password for the admin page (http://<this PC>:$PORT/admin)."
    echo "Give it to the person who will look after RagSale's files; reset it any time with:"
    echo "    uv run python -m ragsale.admin --set-password"
    "$UV" run --frozen --offline python -m ragsale.admin --set-password || exit 1
fi

mkdir -p "$UNITS"
# The backup runs whether RagSale is running or not (uploads wait while it copies).
cat > "$UNITS/ragsale-backup.service" <<EOF
[Unit]
Description=RagSale daily backup

[Service]
Type=oneshot
WorkingDirectory=$ROOT
Environment=HF_HUB_OFFLINE=1
Environment=TRANSFORMERS_OFFLINE=1
ExecStart=$UV run --frozen --offline python -m ragsale.backup
EOF

cat > "$UNITS/ragsale-backup.timer" <<EOF
[Unit]
Description=RagSale backup every day at 12:30 (or at the next login if the PC was off)

[Timer]
OnCalendar=*-*-* 12:30:00
Persistent=true

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now ragsale-backup.timer
bash "$ROOT/scripts/install-launcher.sh" || echo "Could not make the desktop icon; run  bash scripts/install-launcher.sh"
echo "Taking a first backup now (later ones every day at 12:30)..."
systemctl --user start --no-block ragsale-backup.service
echo
echo "Done. Double-click \"RagSale\" on the desktop to start it; close its window to stop it."
