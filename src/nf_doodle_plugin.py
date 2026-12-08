#!/usr/bin/env python3
"""Backwards-compatible facade & standalone CLI for the Doodle Jump Neurofeedback plugin.

The modular implementation lives in `plugins/doodle_jump/`:
- `plugins/doodle_jump/plugin.json`        — zero-import catalog manifest (`id="doodle_jump"`)
- `plugins/doodle_jump/protocol.py`        — concentric ring `[R_in, R_out]` math & chronological run store
- `plugins/doodle_jump/spectrogram_buffer.py` — 10 Hz STFT `8–12 Hz` pulse-train buffer & archive cache
- `plugins/doodle_jump/hud_widgets.py`     — macOS-style docked inspector sections, posterior bars & spectrogram widget
- `plugins/doodle_jump/canvas.py`          — 60 fps QPainter viewport, flush bottom-right Target Alpha Bandpower ring & HUD pill
- `plugins/doodle_jump/archive_timeline.py` — O(log N) `.gteg` state/calibration/spectrogram seeker
- `plugins/doodle_jump/workspace.py`       — `DoodleJumpWorkspace` (calibration, trials, tick, replay, video)
- `plugins/doodle_jump/plugin.py`          — `DoodleJumpPlugin`, `_PopoutWindow`, `create_plugin`
"""

from __future__ import annotations

import argparse
import atexit
from datetime import datetime
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time
from typing import Any, Optional

_SRC_DIR: Path = Path(__file__).resolve().parent
WORKSPACE_DIR: Path = (
    _SRC_DIR.parent
    if _SRC_DIR.name == "src" and ((_SRC_DIR.parent / "plugins").is_dir() or (_SRC_DIR.parent / "view_eeg.py").is_file())
    else _SRC_DIR
)
for _p in (_SRC_DIR, WORKSPACE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_VALID_GUARD_MODES: tuple[str, ...] = ("dry_cap", "standard", "dropout_only")
_VALID_SENSITIVITY_PRESETS: tuple[str, ...] = ("easy", "balanced", "challenge")
_QT_PLUGIN_TEMP_DIR: Optional[tempfile.TemporaryDirectory[str]] = None
_QT_EXPORT_CACHE: dict[str, Any] = {}

_DJ_EXPORT_NAMES: tuple[str, ...] = (
    "ArchiveStftCache", "ButtonPressEvent", "ChronologicalRunStore",
    "DoodleJumpCanvas", "DoodleJumpPlugin", "DoodleJumpWorkspace", "DoodleRunRecord",
    "PLUGIN_ENTRY", "PLUGIN_ID", "PLUGIN_NAME", "PLUGIN_SHORTCUT", "POSTERIOR_BAR_COLORS",
    "PosteriorAlphaHud", "PulseSpectrogramBuffer", "PulseSpectrogramWidget",
    "REPLAY_BADGE_TEXT", "REPLAY_FILL_HEX", "REPLAY_INK_HEX", "VALID_SENSITIVITY_PRESETS",
    "_ArchiveTimeline", "_CanvasHudOverlay", "_DockedGlassSurface", "_PopoutWindow",
    "_PosteriorBarsWidget", "_plugin_stylesheet", "create_plugin",
)
_LAZY_EXPORT_NAMES: frozenset[str] = frozenset(
    (*_DJ_EXPORT_NAMES, "GlassSurface", "QFileDialog", "QMessageBox", "VALID_GUARD_MODES")
)

# Top-level literal manifest so zero-import AST discovery deduplicates with `plugins/doodle_jump/plugin.json`
PLUGIN_MANIFEST: dict[str, Any] = {
    "id": "doodle_jump", "name": "Doodle Jump Neurofeedback",
    "menu_title": "Open Doodle Jump Neurofeedback", "segment_label": "Doodle",
    "shortcut": "Ctrl+3", "order": 10, "version": "1.3.0",
    "description": "Posterior 8–12 Hz alpha neurofeedback game with flush bottom-right Target Alpha Bandpower ring, chronological Without-Aid / With-Aid runs, pulse-train spectrogram, and .gteg/.mp4 replay.",
    "entrypoint": "create_plugin",
}


def _ensure_temp_qt_plugin_path() -> Optional[Path]:
    """Configure macOS Qt plugins inside a writable temporary directory (never under repo/package dir)."""
    global _QT_PLUGIN_TEMP_DIR
    if sys.platform != "darwin" or os.environ.get("QT_PLUGIN_PATH"):
        return None
    spec = importlib.util.find_spec("PySide6")
    if spec is None or not spec.submodule_search_locations:
        return None
    src_qt = Path(spec.submodule_search_locations[0]).resolve() / "Qt"
    src_plugins = src_qt / "plugins"
    if not src_plugins.is_dir():
        return None

    mirror = tempfile.TemporaryDirectory(prefix="unicorn-qt-doodle-", ignore_cleanup_errors=True)
    _QT_PLUGIN_TEMP_DIR = mirror
    atexit.register(lambda m=mirror: m.cleanup() if m is not None else None)
    root = Path(mirror.name)
    if (src_qt / "lib").is_dir():
        os.symlink(str(src_qt / "lib"), str(root / "lib"))
    uf_hidden = getattr(stat, "UF_HIDDEN", 0)
    for plugin_dylib in src_plugins.glob("*/*.dylib"):
        link = root / "plugins" / plugin_dylib.parent.name / plugin_dylib.name
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(str(plugin_dylib), str(link))
        if uf_hidden and hasattr(os, "lchflags"):
            flags = getattr(os.lstat(link), "st_flags", 0)
            if flags & uf_hidden:
                os.lchflags(link, flags & ~uf_hidden)
    plugins_dir = root / "plugins"
    os.environ["QT_PLUGIN_PATH"] = str(plugins_dir)
    return plugins_dir


def _ensure_qt_loaded() -> dict[str, Any]:
    """Lazily bootstrap Qt plugins into a temp dir and cache PySide6 + plugin facade symbols."""
    if not _QT_EXPORT_CACHE:
        _ensure_temp_qt_plugin_path()
        from PySide6.QtCore import QEventLoop, Qt
        from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox
        from eeg_glass import GlassSurface, prepare_glass_window
        from eeg_materials import material_palette, material_tokens
        from eeg_nf_dsp import VALID_GUARD_MODES
        from eeg_typography import apply_viewer_font

        dj = importlib.import_module("plugins.doodle_jump")
        _QT_EXPORT_CACHE.update(
            QEventLoop=QEventLoop, Qt=Qt, QApplication=QApplication, QFileDialog=QFileDialog,
            QMainWindow=QMainWindow, QMessageBox=QMessageBox, GlassSurface=GlassSurface,
            prepare_glass_window=prepare_glass_window, material_palette=material_palette,
            material_tokens=material_tokens, VALID_GUARD_MODES=VALID_GUARD_MODES,
            apply_viewer_font=apply_viewer_font,
            **{name: getattr(dj, name) for name in _DJ_EXPORT_NAMES},
        )
    for k, v in _QT_EXPORT_CACHE.items():
        if k not in globals():
            globals()[k] = v
    return _QT_EXPORT_CACHE


def _resolve_no_clobber_path(path: Path) -> Path:
    """Return ``path`` when unused, else a unique sibling ``<stem>_001.gteg`` (never clobbering)."""
    candidate = Path(path)
    if not os.path.lexists(candidate):
        return candidate
    stem, suffix, parent = candidate.stem, candidate.suffix or ".gteg", candidate.parent
    for idx in range(1, 10_000):
        alt = parent / f"{stem}_{idx:03d}{suffix}"
        if not os.path.lexists(alt):
            return alt
    return parent / f"{stem}_{datetime.now():%Y%m%d_%H%M%S_%f}{suffix}"


# ---------------------------------------------------------------------------
# Standalone / Mounted CLI Launcher
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Launch gtec-Unicorn Studio with the Doodle Jump "
            "Neurofeedback plugin mounted (or replay a recorded .gteg session offline)."
        )
    )
    parser.add_argument("--simulate", action="store_true", help="Use simulated EEG stream (no Bluetooth headset required).")
    parser.add_argument("--serial", type=str, default=None, help="Optional Unicorn serial (e.g., UN-XXXX.XX.XX).")
    parser.add_argument("--replay", type=Path, default=None, help="Open directly in standalone .gteg replay mode (no headset/Bluetooth).")
    parser.add_argument("--popout", action="store_true", help="Launch Doodle Jump plugin popped out in a companion window.")
    parser.add_argument("--notch", choices=("60", "50", "off"), default="60", help="Viewer spectrum notch filter in Hz (default: 60).")
    parser.add_argument("--frame-size", type=int, default=10, help="Acquisition frame size in samples (default: 10 = 40 ms @ 250 Hz).")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for session artifacts (1 Hz debug_telemetry.log + default session.gteg).")
    parser.add_argument("--auto-record", type=Path, default=None, help="Automatically start recording to this .gteg file on the first live raw frame.")
    parser.add_argument("--guard", choices=_VALID_GUARD_MODES, default="dry_cap", help="Artifact guard preset: dry_cap (default), standard, or dropout_only.")
    parser.add_argument("--sensitivity", choices=_VALID_SENSITIVITY_PRESETS, default="balanced", help="Alpha boost sensitivity preset: easy, balanced (default), or challenge.")
    parser.add_argument("--overwrite", action="store_true", default=False, help="Allow overwriting an existing .gteg auto-record destination instead of choosing a unique filename.")
    args = parser.parse_args(argv)
    if args.frame_size < 1:
        parser.error("--frame-size must be >= 1.")
    if args.replay is not None:
        if args.simulate or args.serial is not None:
            parser.error("--replay cannot be combined with --simulate or --serial.")
        if args.auto_record is not None or args.popout:
            parser.error("--replay cannot be combined with --auto-record or --popout.")
        if Path(args.replay).suffix.lower() != ".gteg":
            parser.error("--replay file must end in .gteg.")
        if not Path(args.replay).is_file():
            parser.error(f"--replay file not found: {args.replay}")
    if args.log_dir is not None and Path(args.log_dir).exists() and not Path(args.log_dir).is_dir():
        parser.error(f"--log-dir must be a directory path, not an existing file: {args.log_dir}")
    if args.auto_record is not None:
        if Path(args.auto_record).exists() and Path(args.auto_record).is_dir():
            parser.error(f"--auto-record cannot be a directory: {args.auto_record}")
        if Path(args.auto_record).suffix.lower() != ".gteg":
            parser.error("--auto-record must end in .gteg.")
    if args.replay is None:
        if args.log_dir is not None and args.auto_record is None:
            default_dest = Path(args.log_dir) / "session.gteg"
            args.auto_record = default_dest if args.overwrite else _resolve_no_clobber_path(default_dest)
        elif args.auto_record is not None and not args.overwrite:
            args.auto_record = _resolve_no_clobber_path(Path(args.auto_record))
    return args


def _build_restart_argv(
    script_path: str,
    args: argparse.Namespace,
    *,
    simulate: bool,
    timestamp: Optional[str] = None,
) -> list[str]:
    """Build clean `os.execv` argv for Reconnect (`simulate=False`) or Open Simulation (`simulate=True`)."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "sim" if simulate else "retry"
    cmd: list[str] = [
        str(script_path),
        "--notch", str(args.notch),
        "--frame-size", str(args.frame_size),
        "--guard", str(args.guard),
        "--sensitivity", str(args.sensitivity),
    ]
    if args.popout:
        cmd.append("--popout")
    if simulate:
        cmd.append("--simulate")
    elif args.serial:
        cmd.extend(["--serial", str(args.serial)])
    if args.log_dir is not None:
        cmd.extend(["--log-dir", str(Path(args.log_dir))])
    if args.auto_record is not None:
        rec = Path(args.auto_record)
        base_stem = re.sub(r"_(?:retry|sim)_\d{8}_\d{6}$", "", rec.stem)
        cmd.extend(["--auto-record", str(rec.with_name(f"{base_stem}_{mode_tag}_{stamp}.gteg"))])
    return cmd


def _run_standalone_replay(
    gteg_path: Path,
    *,
    guard_mode: str = "dry_cap",
    sensitivity: str = "balanced",
    log_dir: Optional[Path] = None,
) -> int:
    rt = _ensure_qt_loaded()
    QApplication, QMainWindow, Qt = rt["QApplication"], rt["QMainWindow"], rt["Qt"]
    app = QApplication.instance() or QApplication(sys.argv)
    rt["apply_viewer_font"](app)
    hints = app.styleHints()
    is_light = bool(hints is not None and hasattr(hints, "colorScheme") and hints.colorScheme() == Qt.ColorScheme.Light)
    win = QMainWindow()
    win.setWindowTitle(f"{rt['PLUGIN_NAME']} — {rt['REPLAY_BADGE_TEXT']}")
    win.resize(960, 760)
    rt["prepare_glass_window"](win)
    win.setPalette(rt["material_palette"](rt["material_tokens"](is_light)))
    debug_log = (Path(log_dir) / "debug_telemetry.log") if log_dir is not None else None
    ws = rt["DoodleJumpWorkspace"](guard_mode=guard_mode, sensitivity=sensitivity, debug_log_path=debug_log)
    ws._standalone_replay_only = True
    ws.popout_button.setEnabled(False)
    ws.replay_exit_btn.setEnabled(False)
    win.setCentralWidget(ws)
    ws.set_light(is_light)
    ws.load_replay_gteg(gteg_path)
    win.show()
    try:
        return int(app.exec())
    finally:
        ws._tick_timer.stop()
        ws.shutdown_background_tasks()
        for surface in (
            ws.alpha_hud,
            ws.controls_card,
            getattr(ws, "runs_card", None),
            getattr(ws, "side_container", None),
            ws.replay_bar,
        ):
            surf_timer = getattr(surface, "_timer", None) if surface is not None else None
            if surf_timer is not None and callable(getattr(surf_timer, "stop", None)):
                surf_timer.stop()
        ws.close_debug_log()


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    rt = _ensure_qt_loaded()
    if args.replay is not None:
        return _run_standalone_replay(
            args.replay, guard_mode=args.guard, sensitivity=args.sensitivity, log_dir=args.log_dir,
        )

    import view_eeg

    QApplication, QEventLoop, Qt = rt["QApplication"], rt["QEventLoop"], rt["Qt"]
    DoodleJumpPluginCls = rt["DoodleJumpPlugin"]
    viewer_argv: list[str] = ["--notch", str(args.notch), "--frame-size", str(args.frame_size)]
    if args.simulate:
        viewer_argv.append("--simulate")
    if args.serial:
        viewer_argv.extend(["--serial", str(args.serial)])

    viewer_args = view_eeg.parse_args(viewer_argv)
    app, pipeline = view_eeg.build_pipeline(viewer_args)
    plugin_kwargs: dict[str, Any] = dict(
        log_dir=args.log_dir, auto_record_path=args.auto_record,
        guard_mode=args.guard, sensitivity=args.sensitivity, frame_size=args.frame_size,
    )
    if "overwrite" in inspect.signature(DoodleJumpPluginCls.__init__).parameters:
        plugin_kwargs["overwrite"] = bool(args.overwrite)
    plugin = DoodleJumpPluginCls(**plugin_kwargs)
    plugin.mount(app.viewer, app.viewer.buffer)
    if args.popout:
        plugin.pop_out()
    else:
        plugin.activate_page()

    connection = view_eeg.ConnectionThread(viewer_args, pipeline)
    connection.failed.connect(app.viewer.set_connection_error, Qt.ConnectionType.QueuedConnection)
    if not (
        plugin._used_native_register_plugin
        and callable(getattr(getattr(app.viewer, "plugin_host", None), "notify_connection_error", None))
    ):
        connection.failed.connect(plugin.on_connection_failed, Qt.ConnectionType.QueuedConnection)
    connection.startup_error.connect(app._show_failure, Qt.ConnectionType.QueuedConnection)
    pipeline.add_error_handler(connection.handle_failure)

    restart_argv: Optional[list[str]] = None
    script_path = str(Path(__file__).resolve())

    def _request_restart(simulate: bool) -> None:
        nonlocal restart_argv
        rec_c = getattr(app.viewer, "recording", None)
        buf_r = getattr(app.viewer.buffer, "recorder", None)
        if getattr(buf_r, "pending", False) or getattr(rec_c, "worker", None) is not None:
            return
        restart_argv = _build_restart_argv(script_path, args, simulate=simulate)
        if plugin.workspace is not None:
            plugin.workspace.log_debug_event(
                "RESTART_REQUESTED", f"simulate={simulate} argv={' '.join(restart_argv)}"
            )
        app.end_run()

    def _on_main_settled(ok: bool) -> None:
        nonlocal restart_argv
        if not ok:
            restart_argv = None

    rec_ctrl_main = getattr(app.viewer, "recording", None)
    if rec_ctrl_main is not None and hasattr(rec_ctrl_main, "settled"):
        rec_ctrl_main.settled.connect(_on_main_settled)
    if hasattr(app.viewer, "retryRequested"):
        app.viewer.retryRequested.connect(lambda: _request_restart(False))
    if hasattr(app.viewer, "simulationRequested"):
        app.viewer.simulationRequested.connect(lambda: _request_restart(True))

    quit_guard = view_eeg.RecordingQuitGuard(app.viewer)
    connection.start()
    try:
        result = int(app.run())
    finally:
        try:
            try:
                connection.shutdown()
            except Exception as exc:  # noqa: BLE001
                if restart_argv is None:
                    raise
                if plugin.workspace is not None:
                    plugin.workspace.log_debug_event("BT_SHUTDOWN_ERROR", str(exc))
        finally:
            qapp = QApplication.instance()
            rec_ctrl = getattr(app.viewer, "recording", None)
            if qapp is not None and rec_ctrl is not None:
                deadline = time.monotonic() + 10.0
                while getattr(rec_ctrl, "worker", None) is not None and time.monotonic() < deadline:
                    qapp.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents, 15)
            if qapp is not None:
                qapp.removeEventFilter(quit_guard)
            plugin.unmount()

    if restart_argv is not None:
        for tmp_dir in (getattr(view_eeg, "_plugin_directory", None), _QT_PLUGIN_TEMP_DIR):
            if tmp_dir is not None:
                os.environ.pop("QT_PLUGIN_PATH", None)
                try:
                    tmp_dir.cleanup()
                except OSError:
                    pass
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, *restart_argv])
    return result


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORT_NAMES:
        val = _ensure_qt_loaded()[name]
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "ArchiveStftCache", "ButtonPressEvent", "ChronologicalRunStore",
    "DoodleJumpCanvas", "DoodleJumpPlugin", "DoodleJumpWorkspace", "DoodleRunRecord",
    "GlassSurface", "PLUGIN_ENTRY", "PLUGIN_ID", "PLUGIN_MANIFEST", "PLUGIN_NAME",
    "PLUGIN_SHORTCUT", "POSTERIOR_BAR_COLORS", "PosteriorAlphaHud",
    "PulseSpectrogramBuffer", "PulseSpectrogramWidget", "QFileDialog", "QMessageBox",
    "REPLAY_BADGE_TEXT", "_ArchiveTimeline", "_PopoutWindow",
    "_build_restart_argv", "_resolve_no_clobber_path", "create_plugin", "main", "parse_args",
]


if __name__ == "__main__":
    raise SystemExit(main())
