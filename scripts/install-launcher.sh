#!/usr/bin/env bash
# Put a "RagSale" icon on the desktop (and in the applications menu) that runs
# start-ragsale.sh. Run once:  bash scripts/install-launcher.sh
# Desktop icons do not read your terminal settings, so the current PATH (where uv, pnpm
# and node are found) is written into the icon.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
chmod +x "$ROOT/scripts/start-ragsale.sh"
for tool in uv pnpm node; do
    command -v "$tool" >/dev/null || { echo "Cannot find $tool on PATH; run this from the terminal you use for RagSale."; exit 1; }
done
ENTRY="[Desktop Entry]
Type=Application
Name=RagSale
Comment=Start RagSale for the team (close its window to stop it)
Exec=env PATH=$PATH $ROOT/scripts/start-ragsale.sh
Path=$ROOT
Icon=system-search
Terminal=true
Categories=Office;"
for target in "$HOME/Desktop/RagSale.desktop" "$HOME/.local/share/applications/RagSale.desktop"; do
    mkdir -p "$(dirname "$target")"
    printf '%s\n' "$ENTRY" > "$target"
    chmod +x "$target"
    gio set "$target" metadata::trusted true 2>/dev/null || true  # Cinnamon: allow double-click.
done
# The window is the switch: closing it stops RagSale. An earlier "Stop RagSale" icon (from the
# background service, 2026-11-26) is removed.
rm -f "$HOME/Desktop/Stop RagSale.desktop" "$HOME/.local/share/applications/Stop RagSale.desktop"
echo "Installed: a RagSale icon on the desktop and in the applications menu (close its window to stop RagSale)."
