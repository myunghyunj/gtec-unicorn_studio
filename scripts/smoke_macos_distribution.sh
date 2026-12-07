#!/usr/bin/env bash
# Exercise first setup, repeat launch and the guided workflow in the folder copied from the DMG.
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
scratch="$(mktemp -d)"
mount_dir="$scratch/mount"
mounted=0
mkdir "$mount_dir"
cleanup() {
  if [[ "$mounted" == 1 ]]; then hdiutil detach "$mount_dir" || return; fi
  rm -rf "$scratch"
}
trap cleanup EXIT

hdiutil attach -readonly -nobrowse -mountpoint "$mount_dir" "$1"
mounted=1
ditto "$mount_dir/Unicorn Viewer" "$scratch/installed"
hdiutil detach "$mount_dir"
mounted=0
package="$scratch/installed"
codesign --verify --deep --strict "$package/Unicorn-Viewer.app"
UNICORN_SETUP_NO_LAUNCH=1 "$package/scripts/setup_macos.command"
for launch in 1 2; do "$package/Unicorn-Viewer.app/Contents/MacOS/UnicornViewer" --help; done
"$package/.venv/bin/python" -I -W error::ResourceWarning "$repo_dir/scripts/smoke_guided_payload.py" "$package"
