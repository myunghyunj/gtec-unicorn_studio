#!/usr/bin/env python3
"""Generate Windows .ico and macOS .icns application icons from assets/logo.png."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
LOGO = REPO / "assets" / "logo.png"
DEFAULT_ICO = REPO / "packaging" / "UnicornStudio.ico"
DEFAULT_ICNS = REPO / "gtec-Unicorn-Studio.app" / "Contents" / "Resources" / "AppIcon.icns"
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
ICNS_ENTRIES = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)


def build_ico(src: Path = LOGO, dst: Path = DEFAULT_ICO) -> Path:
    if not src.is_file():
        raise FileNotFoundError(f"Logo PNG not found: {src}")
    im = Image.open(src).convert("RGBA")
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="ICO", sizes=ICO_SIZES)
    return dst


def build_icns(src: Path = LOGO, dst: Path = DEFAULT_ICNS) -> Path:
    """Build macOS AppIcon.icns from assets/logo.png using Apple's iconutil."""
    if not src.is_file():
        raise FileNotFoundError(f"Logo PNG not found: {src}")
    iconutil = shutil.which("iconutil")
    if not iconutil:
        raise RuntimeError("iconutil is required on macOS to build AppIcon.icns")
    im = Image.open(src).convert("RGBA")
    # Place the logo inside a clean 1024x1024 canvas with macOS HIG ~8% safe margin
    canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    inner = int(round(1024 * 0.86))
    resized = im.resize((inner, inner), Image.Resampling.LANCZOS)
    offset = (1024 - inner) // 2
    canvas.paste(resized, (offset, offset), resized)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="unicorn-iconset-") as td:
        iconset = Path(td) / "AppIcon.iconset"
        iconset.mkdir()
        for fname, px in ICNS_ENTRIES:
            canvas.resize((px, px), Image.Resampling.LANCZOS).save(iconset / fname, "PNG")
        subprocess.run([iconutil, "-c", "icns", str(iconset), "-o", str(dst)], check=True)
    return dst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build application icons from assets/logo.png.")
    parser.add_argument("--src", type=Path, default=LOGO)
    parser.add_argument("--ico", type=Path, default=DEFAULT_ICO)
    parser.add_argument("--icns", type=Path, default=None, help="Optional output path for macOS .icns")
    args = parser.parse_args(argv)
    out = build_ico(args.src, args.ico)
    print(f"Generated {out} ({out.stat().st_size} bytes)")
    if args.icns is not None or (sys.platform == "darwin" and shutil.which("iconutil")):
        icns_target = args.icns or DEFAULT_ICNS
        out_icns = build_icns(args.src, icns_target)
        print(f"Generated {out_icns} ({out_icns.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
