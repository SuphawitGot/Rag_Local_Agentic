#!/usr/bin/env bash
# Start RagSale for the team with one click (the desktop icon runs this; see install-launcher.sh).
# One process serves the website and the API on port 8000, in this window:
#   - close this window (or Ctrl+C) to stop RagSale,
#   - if RagSale crashes, this window starts it again after 15 s.
# (2026-11-26: the user chose this over a background service with a "Stop RagSale" icon.)
set -u
cd "$(dirname "$0")/.." || exit 1
PORT="${RAGSALE_PORT:-8000}"
LOCAL="http://localhost:$PORT"
TEAM="http://$(hostname -I | awk '{print $1}'):$PORT"
RESTART_SECONDS=15
# Keep Qwen in the GPU all day: Ollama's default unloads it after 30 idle minutes, and the
# next question then waits for it to load again (up to 80 s).
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-24h}"
# Offline: the models are already on disk. Without these, a start would ask Hugging Face and
# PaddleX for newer files, and a changed or missing download could change the answers.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# The browser gets its own session (setsid -f): started from this window, a browser that was not
# yet open belonged to it, and closing the window to stop RagSale closed Microsoft Edge too.
open_browser() {
    [ -n "${RAGSALE_NO_BROWSER:-}" ] || setsid -f xdg-open "$LOCAL" >/dev/null 2>&1 </dev/null
}
pause() { read -rp "Press Enter to close this window."; }
# The address colleagues type is what people come to this window for: boxed, bold and green.
if [ -t 1 ]; then BOLD=$'\e[1m'; LINK=$'\e[1;32m'; RESET=$'\e[0m'; else BOLD=''; LINK=''; RESET=''; fi
show_team_link() {
    local label='Link for your team:' line
    line=$(printf '─%.0s' $(seq $(( ${#label} + ${#TEAM} + 6 ))))
    echo "  ┌${line}┐"
    echo "  │  ${BOLD}${label}${RESET}  ${LINK}${TEAM}${RESET}  │"
    echo "  └${line}┘"
}

echo "RagSale"
echo "======="
if curl -sf -m 2 "$LOCAL/api/health" >/dev/null; then
    echo "RagSale is already running (in another window)."
    echo
    show_team_link
    open_browser
    sleep 4
    exit 0
fi
if ! systemctl is-active --quiet ollama; then
    echo "Ollama (it runs the Qwen model) is not running. Start it with:"
    echo "    sudo systemctl start ollama"
    pause
    exit 1
fi
# Rebuild the website only when its code is newer than the built copy (or there is none).
if [ ! -f frontend/dist/index.html ] || \
   [ -n "$(find frontend/src frontend/index.html -newer frontend/dist/index.html -print -quit)" ]; then
    echo "Building the website..."
    if ! pnpm --dir frontend build >/dev/null; then
        echo "The website build failed (see the message above)."
        pause
        exit 1
    fi
fi

# Closing the window sends a hang-up to this script and to RagSale: stop, never restart.
trap 'exit 0' HUP INT TERM
first=1
while true; do
    if [ "$first" = 1 ]; then
        echo "Starting... this takes a minute or two (loading the models)."
    fi
    (
        "$(dirname "$0")/warm-up.sh"
        echo
        echo "${BOLD}Ready.${RESET}"
        echo
        show_team_link
        echo "  On this PC:  $LOCAL"
        echo "  Close this window to stop RagSale."
        echo
        [ "$first" = 1 ] && open_browser
    ) &
    # No --reload: editing code must not restart the server under your team.
    uv run --frozen --offline uvicorn ragsale.api.main:app --host 0.0.0.0 --port "$PORT"
    code=$?
    first=0
    # 0: stopped on purpose; 129 / 130 / 143: hang-up (window closed), Ctrl+C, terminate.
    case "$code" in 0|129|130|143) exit 0 ;; esac
    echo
    echo "RagSale stopped unexpectedly (exit code $code). It starts again in $RESTART_SECONDS s."
    echo "Close this window to stop it instead."
    sleep "$RESTART_SECONDS"
done
