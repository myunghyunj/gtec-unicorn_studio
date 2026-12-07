#!/usr/bin/env bash
# Exercise a standalone Finder installation with a fresh per-user environment.
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
scratch="$(mktemp -d)"
mount_dir="$scratch/mount"
installed="$scratch/Installed Applications"
app="$installed/Unicorn-Viewer.app"
test_home="$scratch/Test User"
mounted=0
cleanup() {
  if [[ "$mounted" == 1 ]]; then hdiutil detach "$mount_dir" || return; fi
  chmod -R u+w "$installed" 2>/dev/null || true
  rm -rf "$scratch"
}
trap cleanup EXIT
mkdir "$mount_dir" "$installed" "$test_home"

hdiutil attach -readonly -nobrowse -mountpoint "$mount_dir" "$1"
mounted=1
ditto "$mount_dir/Unicorn-Viewer.app" "$app"
hdiutil detach "$mount_dir"
mounted=0
chmod -R a-w "$installed"
codesign --verify --deep --strict "$app"
support="$test_home/Library/Application Support/Unicorn Viewer"

# open -W can return success even when the app exits early. Require evidence from the app.
finder_launch() {
  local timeout="$1" name="$2" expected="$3"
  shift 3
  local out="$scratch/$name.log" err="$scratch/$name.err"
  touch "$out" "$err"
  if ! python3 -c 'import subprocess, sys; sys.exit(subprocess.run(sys.argv[2:], timeout=int(sys.argv[1])).returncode)' \
      "$timeout" /usr/bin/open -n -g -W -a "$app" --env "HOME=$test_home" --env "PATH=$PATH" \
      --env QT_QPA_PLATFORM=cocoa --stdout "$out" --stderr "$err" --args "$@" ||
      ! grep -Fq -- "$expected" "$out"; then
    cat "$out" "$err" >&2
    if [[ -f "$support/setup.log" ]]; then cat "$support/setup.log" >&2; fi
    return 1
  fi
  cat "$out"
}

# Bootstrap on first open after eject, then exercise the real Cocoa window and stream.
finder_launch 600 first '--simulate' --help
finder_launch 120 gui 'Installed viewer displayed the window and received EEG frames (cocoa).' \
  --simulate --plugin "$repo_dir/tests/macos_launch_probe.py" --open-plugin doodle_jump

payload="$app/Contents/Resources/runtime"
requirements_sha="$(shasum -a 256 "$payload/requirements.txt" | cut -d ' ' -f 1)"
venv="$support/environments/$requirements_sha/.venv"
env HOME="$test_home" "$venv/bin/python" -I -B -W error::ResourceWarning \
  "$repo_dir/scripts/smoke_guided_payload.py" "$payload"
codesign --verify --deep --strict "$app"
