#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "${0:A:h}/.." && pwd)"
REQ_FILE="$ROOT_DIR/requirements.txt"
VENV_DIR="$ROOT_DIR/.venv"
PY_EXE="$VENV_DIR/bin/python"
STAMP_FILE="$VENV_DIR/.unicorn_setup_complete"

if [[ ! -w "$ROOT_DIR" ]]; then
  echo "ERROR: Cannot run setup inside a read-only folder ($ROOT_DIR)." >&2
  echo "If you opened Unicorn Viewer directly from the mounted .dmg disk image," >&2
  echo "drag the entire 'Unicorn Viewer' folder to Applications or another writable folder first," >&2
  echo "then re-run scripts/setup_macos.command from the copied folder." >&2
  exit 1
fi

if [[ ! -f "$REQ_FILE" ]]; then
  echo "ERROR: Missing requirements.txt at $REQ_FILE" >&2
  exit 1
fi

REQ_SHA="$(shasum -a 256 "$REQ_FILE" | awk '{print tolower($1)}')"

verify_deps() {
  [[ -x "$PY_EXE" ]] && "$PY_EXE" -c "import PySide6, pyqtgraph, numpy, scipy, gpype, gtec_unicorn"
}

STAMP_MATCHES=0
if [[ -x "$PY_EXE" && -f "$STAMP_FILE" ]]; then
  EXISTING_SHA="$(tr -d '[:space:]' < "$STAMP_FILE" | tr '[:upper:]' '[:lower:]')"
  if [[ -n "$REQ_SHA" && "$EXISTING_SHA" == "$REQ_SHA" ]] && verify_deps >/dev/null 2>&1; then
    STAMP_MATCHES=1
  fi
fi

if [[ "$STAMP_MATCHES" -eq 0 ]]; then
  echo "=== Unicorn Viewer — macOS First-Time Setup ==="
  echo "Installing Python dependencies directly from PyPI into .venv."
  echo "Note: gpype 4.2.0 and gtec-unicorn 2.0.0 are governed by g.tec's Non-Commercial License (GNCL)."
  echo "No separate Unicorn Hybrid Black device license code is required."
  echo ""

  rm -f "$STAMP_FILE"
  cd "$ROOT_DIR"

  if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$PY_EXE" || ! -f "$VENV_DIR/pyvenv.cfg" ]]; then
      uv venv "$VENV_DIR" --python 3.12
    fi
    uv pip install --python "$PY_EXE" -r "$REQ_FILE"
  else
    if [[ ! -x "$PY_EXE" || ! -f "$VENV_DIR/pyvenv.cfg" ]]; then
      python3 -m venv "$VENV_DIR"
    fi
    "$PY_EXE" -m pip install --upgrade pip
    "$PY_EXE" -m pip install -r "$REQ_FILE"
  fi

  echo "Verifying installed Python dependencies..."
  if ! verify_deps; then
    echo "ERROR: Dependency import check failed (PySide6, pyqtgraph, numpy, scipy, gpype, gtec_unicorn)." >&2
    exit 1
  fi

  printf '%s\n' "$REQ_SHA" > "$STAMP_FILE"
  echo ""
  echo "Setup complete!"
fi

if [[ "${UNICORN_SETUP_NO_LAUNCH:-0}" == "1" ]]; then
  exit 0
fi

echo "Launching Unicorn Viewer..."
if [[ $# -gt 0 ]]; then
  exec "$PY_EXE" "$ROOT_DIR/view_eeg.py" "$@"
fi
open "$ROOT_DIR/Unicorn-Viewer.app" || exec "$PY_EXE" "$ROOT_DIR/view_eeg.py"
