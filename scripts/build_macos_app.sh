#!/usr/bin/env bash
# Build and ad-hoc sign gtec-Unicorn-Studio.app in an unsynced staging directory
# (avoids macOS iCloud/FileProvider FinderInfo xattr errors per Apple QA1940).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_BUNDLE="${ROOT_DIR}/gtec-Unicorn-Studio.app"
LAUNCHER_SRC="${APP_BUNDLE}/Contents/Resources/launcher.c"
ARCH="${UNICORN_ARCH:-arm64}"
MIN_MACOS="${UNICORN_MIN_MACOS:-14.0}"

if [[ ! -f "${LAUNCHER_SRC}" ]]; then
    echo "Error: missing ${LAUNCHER_SRC}" >&2
    exit 1
fi

verify_macho_target() {
    local bin_path="$1"
    local archs build_info minos
    archs="$(lipo -archs "${bin_path}")"
    if [[ "${archs}" != "${ARCH}" ]]; then
        echo "Error: ${bin_path} archs='${archs}', expected '${ARCH}'" >&2
        exit 1
    fi
    build_info="$(vtool -show-build "${bin_path}")"
    minos="$(printf '%s\n' "${build_info}" | awk '$1 == "minos" { print $2; exit }')"
    if [[ "${minos}" != "${MIN_MACOS}" ]]; then
        echo "Error: ${bin_path} minos='${minos}', expected '${MIN_MACOS}'" >&2
        printf '%s\n' "${build_info}" >&2
        exit 1
    fi
}

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gtec-unicorn-studio-build.XXXXXX")"
trap 'rm -rf "${STAGE_DIR}"' EXIT

STAGED_APP="${STAGE_DIR}/gtec-Unicorn-Studio.app"
mkdir -p "${STAGED_APP}/Contents/MacOS" "${STAGED_APP}/Contents/Resources"
cp "${APP_BUNDLE}/Contents/Info.plist" "${STAGED_APP}/Contents/Info.plist"
cp "${APP_BUNDLE}/Contents/Resources/launcher.c" "${STAGED_APP}/Contents/Resources/launcher.c"
if [[ -f "${APP_BUNDLE}/Contents/Resources/AppIcon.icns" ]]; then
    cp "${APP_BUNDLE}/Contents/Resources/AppIcon.icns" "${STAGED_APP}/Contents/Resources/AppIcon.icns"
fi

# Check the metadata that will actually be signed, against the shipped project version.
PYTHONPATH="${ROOT_DIR}/src" python3 -B - "${ROOT_DIR}" "${STAGED_APP}" <<'PYTHON'
import plistlib
import sys
from pathlib import Path
from eeg_updates import _pyproject_version

expected = _pyproject_version(Path(sys.argv[1]))
with (Path(sys.argv[2]) / "Contents" / "Info.plist").open("rb") as stream:
    info = plistlib.load(stream)
if not expected or any(info.get(key) != expected for key in ("CFBundleVersion", "CFBundleShortVersionString")):
    raise SystemExit(f"CFBundleVersion and CFBundleShortVersionString must both equal {expected!r}")
PYTHON

xattr -cr "${STAGED_APP}"
cc -arch "${ARCH}" -mmacosx-version-min="${MIN_MACOS}" -Os \
    "${STAGED_APP}/Contents/Resources/launcher.c" \
    -o "${STAGED_APP}/Contents/MacOS/UnicornStudio"
chmod 755 "${STAGED_APP}/Contents/MacOS/UnicornStudio"
verify_macho_target "${STAGED_APP}/Contents/MacOS/UnicornStudio"

codesign --force --deep -s - "${STAGED_APP}"
codesign --verify --deep --strict "${STAGED_APP}"

mkdir -p "${APP_BUNDLE}/Contents/MacOS"
cp -p "${STAGED_APP}/Contents/MacOS/UnicornStudio" "${APP_BUNDLE}/Contents/MacOS/.UnicornStudio.tmp"
mv "${APP_BUNDLE}/Contents/MacOS/.UnicornStudio.tmp" "${APP_BUNDLE}/Contents/MacOS/UnicornStudio"
rm -rf "${APP_BUNDLE}/Contents/_CodeSignature"
cp -R "${STAGED_APP}/Contents/_CodeSignature" "${APP_BUNDLE}/Contents/_CodeSignature"
xattr -cr "${APP_BUNDLE}" 2>/dev/null || true

verify_macho_target "${APP_BUNDLE}/Contents/MacOS/UnicornStudio"
codesign --verify --verbose=2 "${APP_BUNDLE}"

LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [[ -x "${LSREGISTER}" ]]; then
    "${LSREGISTER}" -f "${APP_BUNDLE}" >/dev/null 2>&1 || true
fi

echo "Built and verified ${APP_BUNDLE} (arch=${ARCH}, minos=${MIN_MACOS})"
