#!/bin/zsh
set -euo pipefail

ROOT_DIR="${0:A:h}"
PY_EXE="$ROOT_DIR/.venv/bin/python"
REQ_FILE="$ROOT_DIR/requirements.txt"
STAMP_FILE="$ROOT_DIR/.venv/.unicorn_setup_complete"

NEEDS_SETUP=1
if [[ -x "$PY_EXE" && -f "$STAMP_FILE" && -f "$REQ_FILE" ]]; then
  REQ_SHA="$(shasum -a 256 "$REQ_FILE" | awk '{print tolower($1)}')"
  STAMP_SHA="$(tr -d '[:space:]' < "$STAMP_FILE" | tr '[:upper:]' '[:lower:]')"
  if [[ -n "$REQ_SHA" && "$REQ_SHA" == "$STAMP_SHA" ]]; then
    NEEDS_SETUP=0
  fi
fi

if [[ "$NEEDS_SETUP" -eq 1 ]]; then
  exec "$ROOT_DIR/scripts/setup_macos.command" "$@"
fi

exec "$PY_EXE" -B "$ROOT_DIR/view_eeg.py" "$@"
