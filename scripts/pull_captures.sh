#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-./captures}"
REMOTE_DIR="/sdcard/Android/data/org.anyisp.capture/files/sessions"

mkdir -p "$DEST"
echo "Pulling AnyISP capture sessions from $REMOTE_DIR -> $DEST ..."
adb pull "$REMOTE_DIR/." "$DEST/"
echo "Done. Inspecting pulled sessions:"
python3 "$(dirname "$0")/inspect_capture.py" "$DEST"
