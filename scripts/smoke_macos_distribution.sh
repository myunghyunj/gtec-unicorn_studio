#!/usr/bin/env bash
# Exercise a standalone Finder installation with a fresh per-user environment.
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
scratch="$(mktemp -d)"
mount_dir="$scratch/mount"
installed="$scratch/Installed Applications"
app="$installed/gtec-Unicorn-Studio.app"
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
ditto "$mount_dir/gtec-Unicorn-Studio.app" "$app"
hdiutil detach "$mount_dir"
mounted=0
chmod -R a-w "$installed"
codesign --verify --deep --strict "$app"
support="$test_home/Library/Application Support/gtec-Unicorn Studio"

# Launch Services may return while the app is still running its first-time setup.
# Wait for the viewer itself to report the first simulated frames on a visible Cocoa window.
finder_launch() {
  local name="$1" timeout="$2" deadline=$((SECONDS + $2))
  local out="$scratch/$name.log" err="$scratch/$name.err" result="$scratch/$name.result"
  touch "$out" "$err"
  if /usr/bin/open -n -g -a "$app" --env "HOME=$test_home" --env "PATH=$PATH" \
      --env "UNICORN_SMOKE_RESULT=$result" --env QT_QPA_PLATFORM=cocoa \
      --stdout "$out" --stderr "$err" --args --simulate \
      --plugin "$repo_dir/tests/macos_launch_probe.py" --open-plugin doodle_jump; then
    while [[ ! -f "$result" && $SECONDS -lt $deadline ]]; do sleep 1; done
    if [[ -f "$result" ]] && grep -Fxq 'Visible viewer received EEG frames (cocoa).' "$result"; then
      echo "$name launch: $(cat "$result")"
      return 0
    fi
  fi
  echo "Failed $name Finder launch (timeout ${timeout}s). App output and setup log follow." >&2
  cat "$out" "$err" >&2
  if [[ -f "$result" ]]; then cat "$result" >&2; fi
  if [[ -f "$support/setup.log" ]]; then cat "$support/setup.log" >&2; fi
  return 1
}

finder_launch first 600
finder_launch repeat 120

payload="$app/Contents/Resources/runtime"
requirements_sha="$(shasum -a 256 "$payload/requirements.txt" | cut -d ' ' -f 1)"
venv="$support/environments/$requirements_sha/.venv"
env HOME="$test_home" "$venv/bin/python" -I -B -W error::ResourceWarning \
  "$repo_dir/scripts/smoke_installed_payload.py" "$payload"
codesign --verify --deep --strict "$app"
