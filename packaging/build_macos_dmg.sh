#!/bin/zsh
# Build a GNCL-compliant macOS ARM64 .dmg containing Unicorn-Viewer.app and MIT source.
#
# - Compiles and ad-hoc signs Unicorn-Viewer.app inside /private/tmp to avoid
#   Finder/iCloud extended attributes (Apple QA1940), targeting arm64 + minos 14.0.
# - Stages ONLY an explicit, audited runtime allowlist (ZERO wildcard root copies,
#   ZERO g.tec GNCL vendor binaries, ZERO .venv, ZERO private .gteg/.mp4/.mov files).
# - Verifies lipo archs (arm64), vtool minos (14.0), codesign strictness, and
#   strict staged payload allowlist audit.
# - Produces dist/macos/unicorn-viewer-<version>-macos-arm64.dmg (+ .sha256).
set -euo pipefail

REPO_ROOT="$(cd "${0:A:h}/.." && pwd)"
SOURCE_ROOT="${UNICORN_SOURCE_ROOT:-$REPO_ROOT}"
ARCH="${UNICORN_ARCH:-arm64}"
MIN_MACOS="${UNICORN_MIN_MACOS:-14.0}"

OUT_DIR="$REPO_ROOT/dist/macos"
STAGE_ONLY_DIR=""
SKIP_APP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage-only)
      STAGE_ONLY_DIR="$2"
      shift 2
      ;;
    --source-root)
      SOURCE_ROOT="$2"
      shift 2
      ;;
    --skip-app-build)
      SKIP_APP_BUILD=1
      shift
      ;;
    --help|-h)
      echo "Usage: $0 [OUT_DIR] [--source-root DIR] [--stage-only DIR] [--skip-app-build]"
      exit 0
      ;;
    *)
      OUT_DIR="$1"
      shift
      ;;
  esac
done

read_project_version() {
  local pyproject="$1"
  python3 - "$pyproject" <<'PY'
import pathlib, re, sys

pyproject = pathlib.Path(sys.argv[1])
text = pyproject.read_text(encoding="utf-8")
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    tomllib = None

if tomllib is not None:
    print(tomllib.loads(text)["project"]["version"])
    raise SystemExit(0)

in_project = False
for raw_line in text.splitlines():
    line = raw_line.split("#", 1)[0].strip()
    if not line:
        continue
    if line.startswith("[") and line.endswith("]"):
        in_project = line == "[project]"
        continue
    if in_project:
        m = re.match(r'^version\s*=\s*["\']([^"\']+)["\']\s*$', line)
        if m:
            print(m.group(1))
            raise SystemExit(0)

raise SystemExit(f"Could not find [project] version in {pyproject}")
PY
}

verify_macho_target() {
  local bin_path="$1"
  if [[ ! -f "$bin_path" ]]; then
    echo "ERROR: Missing Mach-O executable: $bin_path" >&2
    exit 1
  fi
  local archs
  archs="$(lipo -archs "$bin_path")"
  if [[ "$archs" != "$ARCH" ]]; then
    echo "ERROR: $bin_path has archs='$archs', expected '$ARCH'" >&2
    exit 1
  fi
  local build_info minos
  build_info="$(vtool -show-build "$bin_path")"
  minos="$(printf '%s\n' "$build_info" | awk '$1 == "minos" { print $2; exit }')"
  if [[ "$minos" != "$MIN_MACOS" ]]; then
    echo "ERROR: $bin_path has minos='$minos', expected '$MIN_MACOS'" >&2
    printf '%s\n' "$build_info" >&2
    exit 1
  fi
}

ALLOWLIST_FILES=(
  # Allowlisted runtime Python modules (root entry point + src/)
  "view_eeg.py"
  "src/analyze_unicorn_check.py"
  "src/eeg_band_guide.py"
  "src/eeg_band_panel.py"
  "src/eeg_canvas.py"
  "src/eeg_channel_dsp.py"
  "src/eeg_colormaps.py"
  "src/eeg_controls.py"
  "src/eeg_cursor.py"
  "src/eeg_detail.py"
  "src/eeg_detail_widgets.py"
  "src/eeg_glass.py"
  "src/eeg_gteg_import.py"
  "src/eeg_materials.py"
  "src/eeg_montage.py"
  "src/eeg_motion.py"
  "src/eeg_nf_dsp.py"
  "src/eeg_plugin_catalog.py"
  "src/eeg_plugin_host.py"
  "src/eeg_plugin_sdk.py"
  "src/eeg_record_control.py"
  "src/eeg_recording.py"
  "src/eeg_spectrum.py"
  "src/eeg_stream.py"
  "src/eeg_toolbar.py"
  "src/eeg_typography.py"
  "src/eeg_updates.py"
  "src/eeg_window.py"
  "src/eeg_workspace_widgets.py"
  "src/gteg_format.py"
  "src/nf_doodle_engine.py"
  "src/nf_doodle_plugin.py"
  "src/nf_doodle_replay.py"
  "src/unicorn_hardware_check.py"
  # Documentation, notices, and project metadata
  "LICENSE"
  "README.md"
  "pyproject.toml"
  "requirements.txt"
  "docs/CONTRIBUTING.md"
  "docs/CUSTOM_PLUGINS.md"
  "docs/DOODLE_PLUGIN_SPEC.md"
  "docs/GUIDED_DEMO.md"
  "docs/PLUGIN_ARCHITECTURE.md"
  "docs/THIRD_PARTY_NOTICES.md"
  "docs/USER_GUIDE.md"
  # macOS launcher & setup scripts
  "Unicorn-Viewer.command"
  "scripts/setup_macos.command"
  "scripts/build_macos_app.sh"
  # Assets, documentation preview screenshots & built-in plugins
  "assets/logo.png"
  "docs/previews/doodle-guided-demo.png"
  "docs/previews/doodle-guided-trace.png"
  "docs/previews/liquid-glass-inspector-dark.png"
  "docs/previews/liquid-glass-inspector.png"
  "docs/previews/liquid-glass-window-dark.png"
  "docs/previews/liquid-glass-window.png"
  "docs/previews/plugin-alpha-calm-dark.png"
  "docs/previews/plugin-alpha-calm-light.png"
  "docs/previews/plugin-doodle-jump-dark.png"
  "docs/previews/plugin-motor-node-calibrator-dark.png"
  "docs/previews/raw-traces-window-dark.png"
  "docs/previews/viewer-settings-dark.png"
  "docs/previews/viewer-settings-light.png"
  "plugins/__init__.py"
  "plugins/alpha_bar_trainer.py"
  "plugins/doodle_jump/__init__.py"
  "plugins/doodle_jump/archive_timeline.py"
  "plugins/doodle_jump/canvas.py"
  "plugins/doodle_jump/engine.py"
  "plugins/doodle_jump/hud_widgets.py"
  "plugins/doodle_jump/plugin.json"
  "plugins/doodle_jump/plugin.py"
  "plugins/doodle_jump/protocol_adapter.py"
  "plugins/doodle_jump/protocol_analysis.py"
  "plugins/doodle_jump/protocol_core.py"
  "plugins/doodle_jump/session_tape.py"
  "plugins/doodle_jump/workspace.py"
)

validate_macos_inputs() {
  local src_root="$1"
  local rel src
  for rel in "${ALLOWLIST_FILES[@]}"; do
    src="$src_root/$rel"
    if [[ ! -f "$src" ]]; then
      echo "ERROR: Missing required allowlisted file: $src" >&2
      exit 1
    fi
  done

  local src_app="$src_root/Unicorn-Viewer.app"
  for rel in \
    "Contents/Info.plist" \
    "Contents/MacOS/UnicornViewer" \
    "Contents/Resources/launcher.c"
  do
    if [[ ! -f "$src_app/$rel" ]]; then
      echo "ERROR: Missing required Unicorn-Viewer.app file: $src_app/$rel" >&2
      exit 1
    fi
  done
}

assert_safe_empty_destination() {
  local src_root="$1"
  local bundle_root="$2"
  if [[ -z "$bundle_root" ]]; then
    echo "ERROR: Staging destination must not be empty." >&2
    exit 1
  fi
  local abs_src="${src_root:A}"
  local abs_dst="${bundle_root:A}"
  if [[ "$abs_dst" == "/" || "$abs_dst" == "${HOME:A}" || "$abs_dst" == "$abs_src" ]]; then
    echo "ERROR: Refusing unsafe staging destination: $bundle_root" >&2
    exit 1
  fi
  if [[ -L "$bundle_root" || -f "$bundle_root" ]]; then
    echo "ERROR: Staging destination exists and is not a directory: $bundle_root" >&2
    exit 1
  fi
  if [[ -d "$bundle_root" ]]; then
    local -a existing_entries=("$bundle_root"/*(ND))
    if (( ${#existing_entries[@]} > 0 )); then
      echo "ERROR: Staging destination already exists and is not empty: $bundle_root" >&2
      exit 1
    fi
  fi
}

stage_macos_payload() {
  local src_root="$1"
  local bundle_root="$2"

  assert_safe_empty_destination "$src_root" "$bundle_root"
  validate_macos_inputs "$src_root"

  local temp_stage
  temp_stage="$(mktemp -d /private/tmp/unicorn-macos-stage.XXXXXX)"
  local temp_bundle="$temp_stage/payload"
  mkdir -p "$temp_bundle"

  {
    local rel src dst
    for rel in "${ALLOWLIST_FILES[@]}"; do
      src="$src_root/$rel"
      dst="$temp_bundle/$rel"
      mkdir -p "$(dirname "$dst")"
      cp -p "$src" "$dst"
    done

    # Stage ONLY allowlisted files inside Unicorn-Viewer.app
    local src_app="$src_root/Unicorn-Viewer.app"
    local dst_app="$temp_bundle/Unicorn-Viewer.app"
    mkdir -p "$dst_app/Contents/MacOS" "$dst_app/Contents/Resources"
    for rel in \
      "Contents/Info.plist" \
      "Contents/MacOS/UnicornViewer" \
      "Contents/Resources/launcher.c"
    do
      cp -p "$src_app/$rel" "$dst_app/$rel"
    done
    if [[ -f "$src_app/Contents/Resources/AppIcon.icns" ]]; then
      cp -p "$src_app/Contents/Resources/AppIcon.icns" "$dst_app/Contents/Resources/AppIcon.icns"
    fi

    if command -v cc >/dev/null 2>&1; then
      cc -arch "$ARCH" -mmacosx-version-min="$MIN_MACOS" -Os \
        "$dst_app/Contents/Resources/launcher.c" \
        -o "$dst_app/Contents/MacOS/UnicornViewer"
    fi

    chmod +x \
      "$temp_bundle/Unicorn-Viewer.command" \
      "$temp_bundle/scripts/setup_macos.command" \
      "$temp_bundle/scripts/build_macos_app.sh" \
      "$dst_app/Contents/MacOS/UnicornViewer"

    xattr -cr "$dst_app" 2>/dev/null || true
    for version_key in CFBundleVersion CFBundleShortVersionString; do
      if [[ "$(plutil -extract "$version_key" raw "$dst_app/Contents/Info.plist")" != "$VERSION" ]]; then
        echo "ERROR: Staged $version_key must equal $VERSION" >&2
        exit 1
      fi
    done
    codesign --force --deep --sign - "$dst_app"
    codesign --verify --deep --strict "$dst_app"
    verify_macho_target "$dst_app/Contents/MacOS/UnicornViewer"

    # Strict allowlist + GNCL non-redistribution + zero private/scratch audit
    python3 "$REPO_ROOT/packaging/build_windows.py" --audit-stage "$temp_bundle" --audit-target macos
    if find "$temp_bundle" \( \
        -iname "*gpype*" -o -iname "*gtec_unicorn*" -o -iname "*.dylib" -o -iname "*.so" \
        -o -iname "*.gteg" -o -iname "*.mp4" -o -iname "*.mov" \
        -o -iname "AGENT_SYNC.md" -o -iname "unicorn-lsl.zip" \
        -o -name ".venv" -o -name "__pycache__" \
      \) | grep -q .; then
      echo "ERROR: Staged macOS payload check failed: forbidden files found in $temp_bundle!" >&2
      rm -rf "$temp_stage"
      exit 1
    fi

    mkdir -p "$bundle_root"
    cp -Rp "$temp_bundle/." "$bundle_root/"
  } always {
    rm -rf "$temp_stage"
  }
}

VERSION="$(read_project_version "$SOURCE_ROOT/pyproject.toml")"

if [[ -n "$STAGE_ONLY_DIR" ]]; then
  assert_safe_empty_destination "$SOURCE_ROOT" "$STAGE_ONLY_DIR"
fi

if [[ "$SKIP_APP_BUILD" -eq 0 ]]; then
  UNICORN_ARCH="$ARCH" UNICORN_MIN_MACOS="$MIN_MACOS" "$SOURCE_ROOT/scripts/build_macos_app.sh"
fi

if [[ -n "$STAGE_ONLY_DIR" ]]; then
  stage_macos_payload "$SOURCE_ROOT" "$STAGE_ONLY_DIR"
  echo "Staged and verified clean macOS payload at $STAGE_ONLY_DIR"
  exit 0
fi

DMG_NAME="unicorn-viewer-${VERSION}-macos-arm64.dmg"
DMG_PATH="$OUT_DIR/$DMG_NAME"

BUILD_ROOT="$(mktemp -d /private/tmp/unicorn-viewer-dmg.XXXXXX)"
cleanup() { rm -rf "$BUILD_ROOT"; }
trap cleanup EXIT

STAGE_ROOT="$BUILD_ROOT/volume"
BUNDLE_ROOT="$STAGE_ROOT/Unicorn Viewer"
mkdir -p "$OUT_DIR" "$STAGE_ROOT"
stage_macos_payload "$SOURCE_ROOT" "$BUNDLE_ROOT"

volume_name="Unicorn Viewer ${VERSION}"
image="$BUILD_ROOT/$DMG_NAME"
if LC_ALL=C hdiutil create -volname "$volume_name" -srcfolder "$STAGE_ROOT" \
    -ov -format UDZO "$image" 2>"$BUILD_ROOT/create.log"; then
  cat "$BUILD_ROOT/create.log" >&2
else
  create_status=$?
  cat "$BUILD_ROOT/create.log" >&2
  if ! grep -Fxq 'hdiutil: create failed - Device not configured' "$BUILD_ROOT/create.log"; then
    exit "$create_status"
  fi
  # Some native build environments cannot attach a virtual disk. This route
  # writes HFS+ metadata and the same compressed UDZO format without mounting.
  echo "Building HFS+ image without a virtual disk device (makehybrid + convert)."
  hdiutil makehybrid -hfs -hfs-volume-name "$volume_name" \
    -o "$BUILD_ROOT/payload.hfs.dmg" "$STAGE_ROOT"
  hdiutil convert "$BUILD_ROOT/payload.hfs.dmg" -ov -format UDZO -o "$image"
fi

hdiutil verify "$image"
mv -f "$image" "$DMG_PATH"
(cd "$OUT_DIR" && shasum -a 256 "$DMG_NAME" > "${DMG_NAME}.sha256")
echo "Built and verified $DMG_PATH"
cat "${DMG_PATH}.sha256"
