"""Check the release ref and the versioned files passed to the publisher."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
from build_windows import project_version  # noqa: E402


def validate_release_ref(ref: str, ref_name: str, version: str) -> None:
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?", version):
        raise ValueError(f"Invalid application version {version!r}")
    if ref.startswith("refs/tags/") and (ref != f"refs/tags/v{version}" or ref_name != f"v{version}"):
        raise ValueError(f"Release ref {ref!r} ({ref_name!r}) must match v{version}")


def validate_assets(directory: Path, version: str) -> None:
    prefix = f"gtec-unicorn-studio-{version}-"
    payloads = {prefix + suffix for suffix in ("macos-arm64.dmg", "windows-x64-setup.exe", "windows-x64.zip")}
    expected = payloads | {name + ".sha256" for name in payloads}
    entries = list(directory.iterdir())
    actual = {entry.name for entry in entries}
    if actual != expected or any(entry.is_symlink() or not entry.is_file() for entry in entries):
        raise ValueError(f"Expected exactly six release files. Missing {expected - actual}, extra {actual - expected}")
    for name in sorted(payloads):
        raw_sidecar = (directory / (name + ".sha256")).read_bytes()
        try:
            sidecar = raw_sidecar.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"The checksum sidecar for {name!r} must be ASCII") from exc
        if not re.fullmatch(r"[0-9a-fA-F]{64}  " + re.escape(name) + r"\n", sidecar):
            raise ValueError(f"The checksum sidecar must be LF-terminated and name {name!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="Check final publication directory and sidecar filenames")
    args = parser.parse_args()
    version = project_version()
    validate_release_ref(os.environ.get("GITHUB_REF", ""), os.environ.get("GITHUB_REF_NAME", ""), version)
    if args.assets:
        validate_assets(args.assets, version)
    print(f"Canonical application version {version}")
