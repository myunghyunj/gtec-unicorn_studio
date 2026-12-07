#!/bin/zsh
set -euo pipefail

ROOT_DIR="${0:A:h:h}"
REQ_FILE="$ROOT_DIR/requirements.txt"
BUNDLED=0
if [[ "${1:-}" == "--bundle-python" ]]; then
  BUNDLED=1
  shift
fi

if [[ ! -f "$REQ_FILE" ]]; then
  echo "ERROR: Missing requirements.txt at $REQ_FILE" >&2
  exit 1
fi
REQ_SHA="$(/usr/bin/shasum -a 256 "$REQ_FILE" | /usr/bin/awk '{print tolower($1)}')"
if [[ "$BUNDLED" == 1 ]]; then
  # Finder does not load the interactive shell profile. Include the standard
  # installer, Homebrew and uv locations even on its minimal PATH.
  export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/Current/bin"
  export PYTHONDONTWRITEBYTECODE=1
  support="$HOME/Library/Application Support/Unicorn Viewer"
  env_root="$support/environments/$REQ_SHA"
  umask 077
  mkdir -p "$env_root"
  # Reserve stdout for the native launcher's response; retain installers'
  # messages, including stderr, after Finder closes.
  exec 3>&1 >>"$support/setup.log" 2>&1
  VENV_DIR="$env_root/.venv"
  touch "$env_root/setup.lock"
  zmodload zsh/system
  zsystem flock -f setup_lock "$env_root/setup.lock"
else
  VENV_DIR="$ROOT_DIR/.venv"
  if [[ ! -w "$ROOT_DIR" ]]; then
    echo "ERROR: Cannot run source checkout setup inside a read-only folder ($ROOT_DIR). Copy the project to a writable folder first." >&2
    exit 1
  fi
fi
PY_EXE="$VENV_DIR/bin/python"
STAMP_FILE="$VENV_DIR/.unicorn_setup_complete"

verify_deps() {
  [[ -x "$PY_EXE" ]] && "$PY_EXE" -c "import PySide6, pyqtgraph, numpy, scipy, gpype, gtec_unicorn"
}

is_ready() {
  [[ -x "$PY_EXE" && -f "$STAMP_FILE" && "$(<"$STAMP_FILE")" == "$REQ_SHA" ]] || return 1
  # The packaged marker is in a requirements-specific environment; imports
  # were checked before writing it. Reopening the app should work offline.
  [[ "$BUNDLED" == 1 ]] || verify_deps
}

if ! is_ready; then
  echo "=== Unicorn Viewer — macOS dependency setup ($(date)) ==="
  echo "Installing dependencies from PyPI. gpype and gtec-unicorn use g.tec's Non-Commercial License (GNCL)."
  if [[ "$BUNDLED" == 1 ]]; then
    /usr/bin/osascript -e 'display notification "Installing dependencies. The viewer will open when setup finishes." with title "Unicorn Viewer"' || true
  fi
  rm -f "$STAMP_FILE"
  if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$PY_EXE" || ! -f "$VENV_DIR/pyvenv.cfg" ]]; then
      uv venv "$VENV_DIR" --python 3.12
    fi
    uv pip install --python "$PY_EXE" -r "$REQ_FILE"
  else
    if [[ ! -x "$PY_EXE" || ! -f "$VENV_DIR/pyvenv.cfg" ]]; then
      # The Apple /usr/bin/python3 shim may prompt for developer tools.
      # Prefer an installed Python over that shim on GUI launches.
      base_python=""
      for candidate in python3.12 python3.13 python3.14 python3.11 python3.10 python3; do
        candidate_path="$(command -v "$candidate" || true)"
        if [[ -n "$candidate_path" ]] && "$candidate_path" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
          base_python="$candidate_path"
          break
        fi
      done
      if [[ -z "$base_python" ]]; then
        echo "Install uv or Python 3.12, then reopen Unicorn Viewer." >&2
        exit 1
      fi
      "$base_python" -m venv "$VENV_DIR"
    fi
    "$PY_EXE" -m pip install --upgrade pip
    "$PY_EXE" -m pip install -r "$REQ_FILE"
  fi
  echo "Verifying installed Python dependencies..."
  verify_deps
  printf '%s\n' "$REQ_SHA" > "$STAMP_FILE"
  echo "Setup complete."
fi

if [[ "$BUNDLED" == 1 ]]; then
  printf '%s' "$PY_EXE" >&3
  exit 0
fi
if [[ "${UNICORN_SETUP_NO_LAUNCH:-0}" == "1" ]]; then
  exit 0
fi

echo "Launching Unicorn Viewer..."
if [[ $# -gt 0 ]]; then
  exec "$PY_EXE" "$ROOT_DIR/view_eeg.py" "$@"
fi
open "$ROOT_DIR/Unicorn-Viewer.app" || exec "$PY_EXE" "$ROOT_DIR/view_eeg.py"
