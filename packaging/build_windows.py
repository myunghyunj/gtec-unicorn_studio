#!/usr/bin/env python3
"""Build and verify GNCL-compliant Windows x64 portable .zip and NSIS -setup.exe.

Modeled after nd2wsi-viewer's packaging/build_windows.py:
- Compiles the thin native Win64 GUI launcher (`gtec-Unicorn-Studio.exe`) with MSVC.
- Verifies the PE machine header is AMD64 (0x8664).
- Stages ONLY MIT-licensed project files + launchers (enforces ZERO g.tec GNCL
  vendor binaries or `.venv` files inside the distributable payload).
- Writes SHA-256 digests beside every release archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import zipfile

REPO = Path(__file__).resolve().parents[1]
PE_MACHINE_AMD64 = 0x8664

# Explicit, audited runtime allowlist (NEVER wildcard-copy repo root or subdirs).
ALLOWLISTED_ROOT_PYTHON_MODULES = ("view_eeg.py",)

ALLOWLISTED_SRC_MODULES = (
    "src/analyze_unicorn_check.py",
    "src/eeg_band_guide.py",
    "src/eeg_band_panel.py",
    "src/eeg_canvas.py",
    "src/eeg_channel_dsp.py",
    "src/eeg_colormaps.py",
    "src/eeg_controls.py",
    "src/eeg_cursor.py",
    "src/eeg_detail.py",
    "src/eeg_detail_widgets.py",
    "src/eeg_glass.py",
    "src/eeg_gteg_import.py",
    "src/eeg_materials.py",
    "src/eeg_montage.py",
    "src/eeg_motion.py",
    "src/eeg_nf_dsp.py",
    "src/eeg_plugin_catalog.py",
    "src/eeg_plugin_host.py",
    "src/eeg_plugin_sdk.py",
    "src/eeg_record_control.py",
    "src/eeg_recording.py",
    "src/eeg_spectrum.py",
    "src/eeg_stream.py",
    "src/eeg_toolbar.py",
    "src/eeg_typography.py",
    "src/eeg_updates.py",
    "src/eeg_window.py",
    "src/eeg_workspace_widgets.py",
    "src/gteg_format.py",
    "src/nf_doodle_engine.py",
    "src/nf_doodle_plugin.py",
    "src/nf_doodle_replay.py",
    "src/unicorn_hardware_check.py",
)

ALLOWLISTED_PYTHON_MODULES = (
    *ALLOWLISTED_SRC_MODULES,
    *ALLOWLISTED_ROOT_PYTHON_MODULES,
)

SHIPPED_COMMON_TOP_FILES = (
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
)

SHIPPED_TOP_FILES = (
    *SHIPPED_COMMON_TOP_FILES,
    "gtec-Unicorn-Studio.bat",
)

ALLOWLISTED_COMMON_NESTED_FILES = (
    *ALLOWLISTED_SRC_MODULES,
    "assets/logo.png",
    "docs/ALPHA_RING_RUNNER_SPEC.md",
    "docs/CONTRIBUTING.md",
    "docs/CUSTOM_PLUGINS.md",
    "docs/DOODLE_PLUGIN_SPEC.md",
    "docs/PLUGIN_ARCHITECTURE.md",
    "docs/THIRD_PARTY_NOTICES.md",
    "docs/USER_GUIDE.md",
    "docs/previews/liquid-glass-inspector-dark.png",
    "docs/previews/liquid-glass-inspector.png",
    "docs/previews/liquid-glass-window-dark.png",
    "docs/previews/liquid-glass-window.png",
    "docs/previews/plugin-alpha-calm-dark.png",
    "docs/previews/plugin-alpha-calm-light.png",
    "docs/previews/plugin-doodle-jump-dark.png",
    "docs/previews/plugin-motor-node-calibrator-dark.png",
    "docs/previews/raw-traces-window-dark.png",
    "docs/previews/viewer-settings-dark.png",
    "docs/previews/viewer-settings-light.png",
    "plugins/__init__.py",
    "plugins/alpha_bar_trainer.py",
    "plugins/alpha_ring_runner/__init__.py",
    "plugins/alpha_ring_runner/canvas_widgets.py",
    "plugins/alpha_ring_runner/engine.py",
    "plugins/alpha_ring_runner/experiment_store.py",
    "plugins/alpha_ring_runner/plugin.json",
    "plugins/alpha_ring_runner/plugin.py",
    "plugins/alpha_ring_runner/spectrogram_buffer.py",
    "plugins/alpha_ring_runner/workspace.py",
    "plugins/doodle_jump/__init__.py",
    "plugins/doodle_jump/archive_timeline.py",
    "plugins/doodle_jump/canvas.py",
    "plugins/doodle_jump/engine.py",
    "plugins/doodle_jump/hud_widgets.py",
    "plugins/doodle_jump/plugin.json",
    "plugins/doodle_jump/plugin.py",
    "plugins/doodle_jump/session_tape.py",
    "plugins/doodle_jump/workspace.py",
)

ALLOWLISTED_WINDOWS_NESTED_FILES = (
    *ALLOWLISTED_COMMON_NESTED_FILES,
    "scripts/setup_windows.ps1",
)

ALLOWLISTED_MACOS_NESTED_FILES = (
    *ALLOWLISTED_COMMON_NESTED_FILES,
    "scripts/setup_macos.command",
)

ALLOWLISTED_WINDOWS_ROOT_FILES = frozenset(
    {
        *ALLOWLISTED_ROOT_PYTHON_MODULES,
        *SHIPPED_TOP_FILES,
        "READ-ME.txt",
        "gtec-Unicorn-Studio.exe",
    }
)

ALLOWLISTED_MACOS_RUNTIME_FILES = frozenset({
    *ALLOWLISTED_ROOT_PYTHON_MODULES,
    *SHIPPED_COMMON_TOP_FILES,
    *ALLOWLISTED_MACOS_NESTED_FILES,
})

ALLOWLISTED_WINDOWS_ROOT_DIRS = frozenset({"assets", "docs", "plugins", "scripts", "src"})
ALLOWLISTED_MACOS_ROOT_DIRS = frozenset({"gtec-Unicorn-Studio.app"})

REQUIRED_MACOS_APP_FILES = frozenset(
    {
        "gtec-Unicorn-Studio.app/Contents/Info.plist",
        "gtec-Unicorn-Studio.app/Contents/MacOS/UnicornStudio",
        "gtec-Unicorn-Studio.app/Contents/Resources/launcher.c",
        "gtec-Unicorn-Studio.app/Contents/_CodeSignature/CodeResources",
        *(f"gtec-Unicorn-Studio.app/Contents/Resources/runtime/{rel}" for rel in ALLOWLISTED_MACOS_RUNTIME_FILES),
    }
)

ALLOWLISTED_MACOS_APP_FILES = REQUIRED_MACOS_APP_FILES | {"gtec-Unicorn-Studio.app/Contents/Resources/AppIcon.icns"}

FORBIDDEN_GNCL_PATTERNS = (
    "gpype",
    "gtec_unicorn",
    "gtec_licensing",
    "unicorn.dll",
    "libunicorn",
    ".venv",
    "__pycache__",
)

FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".gteg",
        ".mp4",
        ".mov",
        ".pyd",
        ".dll",
        ".so",
        ".dylib",
        ".pyc",
        ".pyo",
    }
)

FORBIDDEN_EXACT_NAMES = frozenset(
    {
        "agent_sync.md",
        "unicorn-lsl.zip",
        ".ds_store",
        ".git",
        ".github",
        ".venv",
        "__pycache__",
        "runs",
        "tests",
        "fixtures",
        "qt_plugins_mirror",
    }
)


def project_version(repo_root: Path = REPO) -> str:
    """Read `[project].version` from `pyproject.toml` (Python 3.10+ compatible)."""
    pyproject = repo_root / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        tomllib = None
    if tomllib is not None:
        return str(tomllib.loads(text)["project"]["version"])

    in_project = False
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_project = line == "[project]"
            continue
        if in_project:
            match = re.match(r'^version\s*=\s*["\']([^"\']+)["\']\s*$', line)
            if match:
                return match.group(1)
    raise ValueError(f"Could not locate [project] version in {pyproject}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(path: Path) -> Path:
    digest = sha256_file(path)
    sidecar = path.with_name(path.name + ".sha256")
    sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    return sidecar


def verify_pe_amd64(exe_path: Path) -> None:
    raw = exe_path.read_bytes()
    if raw[:2] != b"MZ":
        raise ValueError(f"{exe_path} is not a valid PE executable (missing MZ header)")
    pe_offset = struct.unpack_from("<I", raw, 0x3C)[0]
    if raw[pe_offset : pe_offset + 4] != b"PE\x00\x00":
        raise ValueError(f"{exe_path} is missing PE signature")
    machine = struct.unpack_from("<H", raw, pe_offset + 4)[0]
    if machine != PE_MACHINE_AMD64:
        raise ValueError(f"{exe_path} machine=0x{machine:04x}, expected AMD64 (0x8664)")


def assert_clean_staged_payload(
    stage_dir: Path, *, target: str = "windows", require_exe: bool = False
) -> None:
    """Enforce strict allowlist, completeness, GNCL non-redistribution & zero private artifacts."""
    if target not in {"windows", "macos"}:
        raise ValueError(f"Unsupported staging audit target: {target!r}")
    if not stage_dir.is_dir():
        raise RuntimeError(
            f"Staged payload audit failed ({target}); directory does not exist: {stage_dir}"
        )

    allowed_root_files = (
        ALLOWLISTED_WINDOWS_ROOT_FILES if target == "windows" else frozenset()
    )
    allowed_root_dirs = (
        ALLOWLISTED_WINDOWS_ROOT_DIRS if target == "windows" else ALLOWLISTED_MACOS_ROOT_DIRS
    )
    allowed_nested_files = frozenset(
        ALLOWLISTED_WINDOWS_NESTED_FILES if target == "windows" else ()
    )

    offenders: list[str] = []

    for entry in sorted(stage_dir.iterdir(), key=lambda p: p.name):
        name_low = entry.name.lower()
        if name_low in FORBIDDEN_EXACT_NAMES or entry.suffix.lower() in FORBIDDEN_EXTENSIONS:
            offenders.append(f"forbidden:{entry.name}")
            continue
        if entry.is_dir():
            if entry.name not in allowed_root_dirs:
                offenders.append(f"unknown_root_dir:{entry.name}")
        else:
            if entry.name not in allowed_root_files:
                offenders.append(f"unknown_root_file:{entry.name}")

    for p in sorted(stage_dir.rglob("*")):
        rel = p.relative_to(stage_dir).as_posix()
        parts_low = [part.lower() for part in p.relative_to(stage_dir).parts]
        low = rel.lower()
        if any(tok in low for tok in FORBIDDEN_GNCL_PATTERNS) or re.search(
            r"(^|/)gtec-unicorn(?!-studio\b)", low
        ):
            offenders.append(f"gncl:{rel}")
            continue
        if any(part in FORBIDDEN_EXACT_NAMES for part in parts_low):
            offenders.append(f"forbidden:{rel}")
            continue
        if p.suffix.lower() in FORBIDDEN_EXTENSIONS:
            offenders.append(f"forbidden_ext:{rel}")
            continue
        if p.is_symlink() or p.is_file():
            if "/" not in rel:
                if rel not in allowed_root_files:
                    offenders.append(f"unlisted_root:{rel}")
            elif target == "macos" and rel.startswith("gtec-Unicorn-Studio.app/"):
                if rel not in ALLOWLISTED_MACOS_APP_FILES:
                    offenders.append(f"unlisted_app_file:{rel}")
            elif rel not in allowed_nested_files:
                offenders.append(f"unlisted_file:{rel}")

    if offenders:
        deduped = list(dict.fromkeys(offenders))
        raise RuntimeError(
            f"Staged payload audit failed ({target}); disallowed files in payload: {deduped[:15]}"
        )

    required_files = set(allowed_root_files) | set(allowed_nested_files)
    if target == "windows" and not require_exe:
        required_files.discard("gtec-Unicorn-Studio.exe")
    if target == "macos":
        required_files |= REQUIRED_MACOS_APP_FILES

    missing = [
        rel
        for rel in sorted(required_files)
        if (stage_dir / rel).is_symlink() or not (stage_dir / rel).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"Staged payload audit failed ({target}); missing required files ({len(missing)}): {missing[:15]}"
        )


def assert_gncl_clean_payload(stage_dir: Path) -> None:
    """Guarantee ZERO g.tec GNCL vendor libraries, private recordings, or unlisted files enter the release."""
    assert_clean_staged_payload(stage_dir, target="windows")


def compile_windows_launcher(build_dir: Path) -> Path:
    from make_icons import build_ico

    ico_path = build_ico(REPO / "assets" / "logo.png", REPO / "packaging" / "UnicornStudio.ico")
    build_dir.mkdir(parents=True, exist_ok=True)
    res_path = build_dir / "unicorn_studio.res"
    exe_path = build_dir / "gtec-Unicorn-Studio.exe"

    rc_exe = shutil.which("rc")
    cl_exe = shutil.which("cl")
    if not rc_exe or not cl_exe:
        raise RuntimeError(
            "MSVC rc.exe and cl.exe are required on PATH (use ilammy/msvc-dev-cmd on GitHub Actions)."
        )

    subprocess.run(
        [rc_exe, "/nologo", f"/i{ico_path.parent}", f"/fo{res_path}", str(REPO / "packaging" / "unicorn_studio.rc")],
        cwd=REPO,
        check=True,
    )
    subprocess.run(
        [
            cl_exe,
            "/nologo",
            "/O2",
            "/W4",
            "/DUNICODE",
            "/D_UNICODE",
            f"/Fo{build_dir}\\",
            f"/Fe{exe_path}",
            str(REPO / "packaging" / "launcher_win.c"),
            str(res_path),
            "user32.lib",
            "shell32.lib",
            "ole32.lib",
            "uuid.lib",
            "bcrypt.lib",
            "/link",
            "/SUBSYSTEM:WINDOWS",
        ],
        cwd=REPO,
        check=True,
    )
    verify_pe_amd64(exe_path)
    version = project_version()
    # Read the compiled VERSIONINFO resource using the native Windows API via .NET.
    probe = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "$v = (Get-Item -LiteralPath $env:UNICORN_BUILT_LAUNCHER).VersionInfo; "
         "@{file=$v.FileVersion; product=$v.ProductVersion; "
         "file_numeric=(@($v.FileMajorPart,$v.FileMinorPart,$v.FileBuildPart,$v.FilePrivatePart) -join '.'); "
         "product_numeric=(@($v.ProductMajorPart,$v.ProductMinorPart,$v.ProductBuildPart,$v.ProductPrivatePart) -join '.')}"
         " | ConvertTo-Json -Compress"],
        env={**os.environ, "UNICORN_BUILT_LAUNCHER": str(exe_path)},
        capture_output=True, text=True, check=True,
    )
    expected = {"file": version + ".0", "product": version,
                "file_numeric": version + ".0", "product_numeric": version + ".0"}
    if json.loads(probe.stdout) != expected:
        raise RuntimeError(f"Compiled Windows launcher version mismatch: {probe.stdout.strip()} (expected {expected})")
    return exe_path


def _copy_required_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Required allowlisted release file is missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _assert_safe_windows_stage_dir(stage_dir: Path, repo_root: Path) -> None:
    resolved = stage_dir.expanduser().resolve()
    repo_resolved = repo_root.expanduser().resolve()
    home_resolved = Path.home().expanduser().resolve()
    if (
        resolved == Path(resolved.anchor)
        or resolved == home_resolved
        or resolved == repo_resolved
        or resolved in repo_resolved.parents
    ):
        raise RuntimeError(f"Refusing unsafe staging destination: {stage_dir}")
    if stage_dir.is_symlink() or (stage_dir.exists() and not stage_dir.is_dir()):
        raise RuntimeError(f"Staging destination exists and is not a directory: {stage_dir}")
    if stage_dir.is_dir() and any(stage_dir.iterdir()):
        raise RuntimeError(
            f"Refusing to overwrite non-empty staging destination: {stage_dir}"
        )


def _validate_windows_inputs(repo_root: Path, exe_path: Path | None) -> None:
    required_sources = [
        *(repo_root / rel for rel in ALLOWLISTED_ROOT_PYTHON_MODULES),
        *(repo_root / rel for rel in SHIPPED_TOP_FILES),
        repo_root / "packaging" / "WINDOWS-README.txt",
        *(repo_root / rel for rel in ALLOWLISTED_WINDOWS_NESTED_FILES),
    ]
    if exe_path is not None:
        required_sources.append(exe_path)
    for src in required_sources:
        if not src.is_file():
            raise FileNotFoundError(f"Required allowlisted release file is missing: {src}")


def stage_payload(stage_dir: Path, exe_path: Path | None, *, repo_root: Path = REPO) -> Path:
    _assert_safe_windows_stage_dir(stage_dir, repo_root)
    _validate_windows_inputs(repo_root, exe_path)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for rel in (*ALLOWLISTED_ROOT_PYTHON_MODULES, *SHIPPED_TOP_FILES):
        _copy_required_file(repo_root / rel, stage_dir / rel)

    _copy_required_file(repo_root / "packaging" / "WINDOWS-README.txt", stage_dir / "READ-ME.txt")

    for rel in ALLOWLISTED_WINDOWS_NESTED_FILES:
        _copy_required_file(repo_root / rel, stage_dir / rel)

    if exe_path is not None:
        _copy_required_file(exe_path, stage_dir / "gtec-Unicorn-Studio.exe")

    assert_clean_staged_payload(stage_dir, target="windows", require_exe=exe_path is not None)
    return stage_dir


def create_portable_zip(stage_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(stage_dir.rglob("*")):
            if file_path.is_file():
                arcname = f"gtec-Unicorn-Studio/{file_path.relative_to(stage_dir).as_posix()}"
                zf.write(file_path, arcname)
    write_sha256_sidecar(zip_path)
    return zip_path


def build_nsis_installer(stage_dir: Path, out_exe: Path, version: str) -> Path:
    makensis = shutil.which("makensis")
    if not makensis:
        for cand in (
            Path(r"C:\Program Files (x86)\NSIS\makensis.exe"),
            Path(r"C:\Program Files\NSIS\makensis.exe"),
        ):
            if cand.is_file():
                makensis = str(cand)
                break
    if not makensis:
        raise FileNotFoundError(
            "NSIS makensis not found on PATH or in Program Files. "
            "Install NSIS or pass --skip-installer explicitly."
        )
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    ico_path = REPO / "packaging" / "UnicornStudio.ico"
    subprocess.run(
        [
            makensis,
            "/V2",
            f"/DAPP_VERSION={version}",
            f"/DPAYLOAD_DIR={stage_dir}",
            f"/DOUTPUT_FILE={out_exe}",
            f"/DICON_FILE={ico_path}",
            str(REPO / "packaging" / "windows-installer.nsi"),
        ],
        cwd=REPO / "packaging",
        check=True,
    )
    write_sha256_sidecar(out_exe)
    return out_exe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build GNCL-compliant Windows x64 gtec-Unicorn Studio distribution.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "dist" / "windows")
    parser.add_argument(
        "--skip-installer",
        "--skip-nsis",
        dest="skip_installer",
        action="store_true",
        help="Skip building the NSIS -setup.exe installer.",
    )
    parser.add_argument("--stage-only", action="store_true", help="Stage and audit payload without compiling MSVC exe.")
    parser.add_argument(
        "--audit-stage",
        type=Path,
        default=None,
        help="Audit an existing staged directory against the strict allowlist and exit.",
    )
    parser.add_argument(
        "--audit-target",
        choices=("windows", "macos"),
        default="windows",
        help="Target layout for --audit-stage (default: windows).",
    )
    args = parser.parse_args(argv)

    if args.audit_stage is not None:
        assert_clean_staged_payload(args.audit_stage.resolve(), target=args.audit_target)
        print(f"Verified clean {args.audit_target} staged payload: {args.audit_stage}")
        return 0

    version = project_version()
    out_dir = args.out_dir.resolve()
    build_dir = REPO / "build" / "windows"
    stage_dir = out_dir / "gtec-Unicorn-Studio"

    exe_path = None if args.stage_only else compile_windows_launcher(build_dir)
    stage_payload(stage_dir, exe_path)
    if args.stage_only:
        print(f"Staged and verified Windows source payload (stage-only): {stage_dir}")
        return 0

    zip_path = create_portable_zip(stage_dir, out_dir / f"gtec-unicorn-studio-{version}-windows-x64.zip")
    print(f"Built portable archive: {zip_path}")

    if not args.stage_only and not args.skip_installer:
        try:
            setup_exe = build_nsis_installer(
                stage_dir, out_dir / f"gtec-unicorn-studio-{version}-windows-x64-setup.exe", version
            )
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"Built NSIS installer: {setup_exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
