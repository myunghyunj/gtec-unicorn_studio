#!/usr/bin/env python3
"""Real-time g.tec Unicorn Hybrid Black EEG studio & waveform viewer using g.Pype 4.2+.

Streams synchronized EEG and motion into a shared, bounded viewer buffer.
"""

from __future__ import annotations

import argparse
import atexit
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from threading import Event

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

HYBRID_BLACK_SAMPLING_RATE = 250.0
_plugin_directory = None
_qt_runtime_cache: dict[str, object] = {}


def _locate_pyside6_qt_dir() -> Path | None:
    spec = importlib.util.find_spec("PySide6")
    if spec is not None and spec.submodule_search_locations:
        cand = Path(spec.submodule_search_locations[0]).resolve() / "Qt"
        if (cand / "plugins").is_dir():
            return cand
    platlib = sysconfig.get_path("platlib")
    if platlib:
        cand = Path(platlib) / "PySide6" / "Qt"
        if (cand / "plugins").is_dir():
            return cand
    return None


def configure_qt_plugins():
    """Expose hidden macOS venv plugins through a writable temp directory (never package dir)."""
    global _plugin_directory
    if sys.platform != "darwin" or os.environ.get("QT_PLUGIN_PATH"):
        return _plugin_directory
    qt = _locate_pyside6_qt_dir()
    if qt is None:
        return None
    mirror = tempfile.TemporaryDirectory(prefix="unicorn-qt-", ignore_cleanup_errors=True)

    def _cleanup_mirror() -> None:
        try:
            mirror.cleanup()
        except OSError:
            pass

    atexit.register(_cleanup_mirror)
    root = Path(mirror.name)
    if (qt / "lib").exists():
        (root / "lib").symlink_to(qt / "lib")
    for plugin in (qt / "plugins").glob("*/*.dylib"):
        link = root / "plugins" / plugin.parent.name / plugin.name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(plugin)
    os.environ["QT_PLUGIN_PATH"] = str(root / "plugins")
    _plugin_directory = mirror
    return mirror


def _ensure_qt_plugins_configured():
    if _plugin_directory is None and not os.environ.get("QT_PLUGIN_PATH"):
        configure_qt_plugins()
    return _plugin_directory


class _MacQtPluginFinder:
    """Lazily configure QT_PLUGIN_PATH only when PySide6 is actually imported."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "PySide6" or fullname.startswith("PySide6."):
            if self in sys.meta_path:
                sys.meta_path.remove(self)
            _ensure_qt_plugins_configured()
        return None


if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH") and "PySide6" not in sys.modules:
    sys.meta_path.insert(0, _MacQtPluginFinder())
elif (
    sys.platform == "win32"
    and os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    and not os.environ.get("QT_QPA_FONTDIR")
):
    _win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if _win_fonts.is_dir():
        os.environ["QT_QPA_FONTDIR"] = str(_win_fonts)


def headset_read_failed(entry):
    """Identify the terminal HybridBlack read error reported by g.Pype 4.2."""
    source = entry["source"] or {}
    return (source.get("class_name") == "HybridBlack"
            and "the amplifier stopped delivering data" in str(entry["message"]))


def headset_open_failed(error):
    if isinstance(error, ConnectionError):
        return True
    try:
        from gtec_unicorn.exceptions import DeviceError, ErrorCode
    except (ImportError, OSError):
        return False
    return isinstance(error, DeviceError) and error.error in {
        ErrorCode.BLUETOOTH_INIT_FAILED, ErrorCode.BLUETOOTH_SOCKET_FAILED,
        ErrorCode.OPEN_DEVICE_FAILED, ErrorCode.CONNECTION_PROBLEM,
    }


def _ensure_qt_runtime() -> dict[str, object]:
    """Import gpype/PySide6 and cache runtime Qt classes once (never before parse_args)."""
    if not _qt_runtime_cache:
        _ensure_qt_plugins_configured()
        import gpype as _gp
        from PySide6.QtCore import (
            QCoreApplication,
            QEvent,
            QEventLoop,
            QObject,
            QThread,
            Qt,
            QTimer,
            Signal,
        )

        class ViewerApp(_gp.MainApp):
            def _show_failure(self, entry):
                # MainApp.run() attaches its own presenter in addition to the public
                # pipeline error handler. Only the recoverable headset loss is already
                # presented inline; keep g.Pype's diagnostics for other node failures.
                if not headset_read_failed(entry):
                    super()._show_failure(entry)

        class RecordingQuitGuard(QObject):
            """Keep the GUI available until every accepted frame has been saved."""

            def __init__(self, viewer):
                super().__init__(viewer)
                self.control = viewer.recording
                self.window = viewer.window_handle
                self.requested = False
                self.control.settled.connect(self.save_settled)
                if hasattr(self.control, "recordingStarted"):
                    self.control.recordingStarted.connect(self._clear_requested)
                if hasattr(self.control, "button") and hasattr(self.control.button, "clicked"):
                    self.control.button.clicked.connect(self._after_record_button_clicked)
                QCoreApplication.instance().installEventFilter(self)

            def _clear_requested(self, *_args):
                self.requested = False

            def _after_record_button_clicked(self, *_args):
                if self.requested and self.control.save_failed and self.control.worker is None:
                    self.requested = False

            def eventFilter(self, obj, event):
                if (event.type() == QEvent.Type.Quit and obj is QCoreApplication.instance()
                        and (self.control.recorder.pending or self.control.worker is not None)):
                    event.ignore()
                    self.requested = True
                    if self.control.save_failed:
                        self.show_window()
                    else:
                        self.control.finish()
                    return True
                return super().eventFilter(obj, event)

            def save_settled(self, success):
                if self.requested:
                    if success:
                        self.requested = False
                        QTimer.singleShot(0, QCoreApplication.quit)
                    else:
                        if not self.control.recorder.pending:
                            self.requested = False
                        self.show_window()

            def show_window(self):
                self.window.show()
                self.window.raise_()
                self.window.activateWindow()

        class ConnectionThread(QThread):
            """Open the device while the main thread services Qt and IOBluetooth."""

            failed = Signal(str)
            startup_error = Signal(object)

            def __init__(self, args, pipeline):
                super().__init__()
                self.args = args
                self.pipeline = pipeline
                self.stop_requested = Event()
                self.cleanup_error = None

            def run(self):
                try:
                    if not self.args.simulate and not self.args.serial:
                        from gtec_unicorn import Amplifier

                        if not Amplifier.get_connected_devices(rescan=True):
                            raise ConnectionError(
                                "No Unicorn Hybrid Black found. Turn on the headset nearby "
                                "and check Bluetooth access."
                            )
                    if not self.stop_requested.is_set():
                        self.pipeline.start()
                except Exception as error:
                    message = str(error) or type(error).__name__
                    if not self.args.simulate and headset_open_failed(error):
                        self.report(message)
                    else:
                        self.startup_error.emit({"message": message, "source": {}})
                self.stop_requested.wait()
                try:
                    try:
                        self.pipeline.stop()
                    finally:
                        self.pipeline.close()
                except Exception as error:
                    self.cleanup_error = error

            def handle_failure(self, entry):
                if headset_read_failed(entry) and not self.stop_requested.is_set():
                    self.report(str(entry["message"]))

            def report(self, message):
                print(f"Unicorn stream failed: {message}", file=sys.stderr, flush=True)
                self.failed.emit(message)

            def shutdown(self):
                self.stop_requested.set()
                # Both opening and releasing an RFCOMM handle can need callbacks on the
                # macOS main thread, even after the last viewer window has closed.
                while not self.wait(15):
                    QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
                if self.cleanup_error is not None:
                    raise self.cleanup_error

        _qt_runtime_cache.update(
            {
                "gp": _gp,
                "QCoreApplication": QCoreApplication,
                "Qt": Qt,
                "ViewerApp": ViewerApp,
                "RecordingQuitGuard": RecordingQuitGuard,
                "ConnectionThread": ConnectionThread,
            }
        )

    return _qt_runtime_cache


def _runtime_symbol(name: str):
    g = globals()
    if name in g:
        return g[name]
    return _ensure_qt_runtime()[name]


def __getattr__(name: str):
    if name in {"gp", "ViewerApp", "RecordingQuitGuard", "ConnectionThread", "QCoreApplication", "Qt"}:
        return _ensure_qt_runtime()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _validate_startup_plugin_specs(args: argparse.Namespace) -> None:
    raw_specs = list(getattr(args, "plugin", None) or ())
    open_spec = getattr(args, "open_plugin", None)
    if open_spec is not None:
        raw_specs.append(open_spec)
    if not raw_specs:
        return
    specs = []
    for spec in raw_specs:
        if spec is None:
            continue
        if not str(spec).strip():
            raise ValueError("Plugin identifier or path must not be empty.")
        specs.append(spec)
    if not specs:
        return
    from eeg_plugin_catalog import discover_plugin_catalog, inspect_plugin_metadata, normalize_plugin_id

    base_dir = Path(__file__).resolve().parent
    extra_dirs = getattr(args, "plugin_dir", None) or ()
    catalog_ids = {
        m.id for m in discover_plugin_catalog(base_dir=base_dir, extra_dirs=extra_dirs)
    }
    for spec in specs:
        raw = str(spec).strip()
        has_path_syntax = (
            os.sep in raw
            or "/" in raw
            or (os.altsep is not None and os.altsep in raw)
            or raw.endswith((".py", ".json"))
            or raw in (".", "..")
            or raw.startswith("~")
        )
        if not has_path_syntax and normalize_plugin_id(raw) in catalog_ids:
            continue
        cand = Path(raw).expanduser()
        if has_path_syntax or cand.exists():
            resolved = cand.resolve()
            if resolved.is_dir() or (resolved.is_file() and resolved.name == "plugin.json"):
                pkg_dir = resolved if resolved.is_dir() else resolved.parent
                if not pkg_dir.is_dir() or inspect_plugin_metadata(pkg_dir) is None:
                    raise FileNotFoundError(f"Plugin folder invalid or not found: {pkg_dir}")
            elif not resolved.is_file():
                raise FileNotFoundError(f"Plugin file not found: {resolved}")
        else:
            raise ValueError(f"Unknown plugin ID or path: {spec!r}")


def build_pipeline(args: argparse.Namespace):
    _validate_startup_plugin_specs(args)
    gp_mod = _runtime_symbol("gp")
    viewer_app_cls = _runtime_symbol("ViewerApp")
    qcore_app = _runtime_symbol("QCoreApplication")
    from PySide6.QtWidgets import QApplication, QToolTip
    from eeg_stream import CsvRecordSink, DemoHeadset, DisplaySink
    from eeg_typography import ui_font
    from eeg_window import install_view

    if args.simulate:
        source = DemoHeadset(args.frame_size)
    else:
        source = gp_mod.HybridBlack(
            serial=args.serial, frame_size=args.frame_size, test_signal=args.test_signal,
            include_accel=True, include_gyro=True, include_aux=True,
        )
    # Name the Qt application before g.Pype constructs windows and menus.
    app_name = "gtec-Unicorn Studio"
    qcore_app.setApplicationName(app_name)
    QApplication.setApplicationDisplayName(app_name)
    app = viewer_app_cls(caption=app_name, app=QApplication.instance(), theme="system")
    # Qt creates native menus, form labels and tooltips outside the workspace's widget tree.
    QApplication.setFont(ui_font(13))
    QToolTip.setFont(ui_font(12))
    pipeline = gp_mod.Pipeline()
    split = gp_mod.Router(output_channels={"eeg": list(range(8)), "aux": list(range(8, 17))})
    pipeline.connect(source, split)

    spec_notch = getattr(args, "spectrum_notch", None)
    initial_display_notch = spec_notch if spec_notch in ("60", "50", "off") else ("off" if args.raw else args.notch)
    display = DisplaySink(max(60, args.window, args.epoch), gp_mod.HybridBlack.SAMPLING_RATE,
                          initial_display_notch)
    pipeline.connect(split["eeg"], display["eeg"])
    pipeline.connect(split["aux"], display["telemetry"])
    csv_writer = None
    if args.record:
        csv_notch = getattr(args, "csv_notch", None)
        if csv_notch not in ("60", "50", "off"):
            csv_notch = "off" if args.raw else args.notch
        csv_writer = CsvRecordSink(
            file_name=args.record,
            sample_rate=gp_mod.HybridBlack.SAMPLING_RATE,
            raw=bool(args.raw),
            bandpass=args.bandpass,
            notch=csv_notch,
        )
        pipeline.connect(split["eeg"], csv_writer["eeg"])
        pipeline.connect(split["aux"], csv_writer["telemetry"])

    app.viewer = install_view(app, args, display)
    if hasattr(app.viewer, "set_csv_writer"):
        app.viewer.set_csv_writer(csv_writer)
    else:
        app.viewer.csv_writer = csv_writer
    plugin_host = getattr(app.viewer, "plugin_host", None)
    if plugin_host is not None:
        try:
            extra_dirs = getattr(args, "plugin_dir", None) or ()
            if extra_dirs:
                plugin_host.add_plugin_dirs(extra_dirs)
            for plugin_spec in getattr(args, "plugin", None) or ():
                if plugin_spec:
                    plugin_host.open_plugin(plugin_spec, activate=False)
            open_spec = getattr(args, "open_plugin", None)
            if open_spec:
                plugin_host.open_plugin(open_spec, activate=True)
        except Exception:
            try:
                plugin_host.unmount_all()
            except Exception as exc:  # noqa: BLE001
                print(f"Error unmounting plugins during startup cleanup: {exc}", file=sys.stderr, flush=True)
            try:
                app.viewer.timer.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                app.viewer.window_handle.close()
            except Exception:  # noqa: BLE001
                pass
            pipeline.close()
            raise
    return app, pipeline


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="View live Unicorn Hybrid Black EEG with g.Pype.")
    parser.add_argument("--serial", default=None, help="Unicorn serial number (e.g., UN-2024.01.01).")
    parser.add_argument("--all-sensors", action="store_true", help="Expand sensor details where available; motion and battery are acquired by default.")
    parser.add_argument("--test-signal", action="store_true", help="Stream Unicorn's built-in test signal.")
    parser.add_argument("--simulate", action="store_true", help="Use synthetic gp.Generator instead of hardware.")
    parser.add_argument("--raw", action="store_true", help="Start with spectrum notch off and record unfiltered EEG.")
    parser.add_argument(
        "--bandpass",
        nargs=2,
        type=float,
        default=[1.0, 30.0],
        metavar=("F_LO", "F_HI"),
        help="CSV recording bandpass cutoffs in Hz (default: 1.0 30.0).",
    )
    parser.add_argument(
        "--notch",
        choices=["60", "50", "off"],
        default="60",
        help="Initial spectrum and CSV recording notch in Hz (default: 60).",
    )
    parser.add_argument(
        "--spectrum-notch",
        choices=["60", "50", "off"],
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--csv-notch",
        choices=["60", "50", "off"],
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--amplitude", type=float, default=None, help="Initial fixed EEG half-range in µV (default: automatic).")
    parser.add_argument("--window", type=float, default=10., help="Raw trace window in seconds (0.1..300, default: 10).")
    parser.add_argument("--epoch", type=float, default=2., help="FFT epoch in seconds (0.25..60, default: 2).")
    parser.add_argument("--frame-size", type=int, default=10, help="Samples per frame (default: 10 = 40 ms @ 250 Hz).")
    parser.add_argument("--record", default=None, help="Optional CSV output path (must end with .csv).")
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="ID_OR_PATH",
        help="Mount plugin(s) by ID, .py file, or plugin folder at startup (repeatable).",
    )
    parser.add_argument(
        "--open-plugin",
        default=None,
        metavar="ID_OR_PATH",
        help="Mount and immediately open the specified plugin workspace at startup.",
    )
    parser.add_argument(
        "--plugin-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="Additional directory to scan for viewer plugins (repeatable).",
    )
    parser.add_argument(
        "--check-updates",
        action="store_true",
        help="Check GitHub Releases for a newer OS/CPU-compatible build and print JSON summary.",
    )
    args = parser.parse_args(argv)
    if args.simulate and args.test_signal:
        parser.error("--simulate and --test-signal cannot be used together.")
    if not math.isfinite(args.window) or not (0.1 <= args.window <= 300.0):
        parser.error("--window must be finite and between 0.1 and 300 seconds.")
    if not math.isfinite(args.epoch) or not (0.25 <= args.epoch <= 60.0):
        parser.error("--epoch must be finite and between 0.25 and 60 seconds.")
    if args.amplitude is not None and (not math.isfinite(args.amplitude) or args.amplitude <= 0):
        parser.error("--amplitude must be positive and finite.")
    if args.frame_size < 1:
        parser.error("--frame-size must be at least 1.")
    if not 0 < args.bandpass[0] < args.bandpass[1] < HYBRID_BLACK_SAMPLING_RATE / 2:
        parser.error("--bandpass cutoffs must satisfy 0 < F_LO < F_HI < 125 Hz.")
    if args.record:
        rec_path = Path(args.record).expanduser()
        if rec_path.exists() and rec_path.is_dir():
            parser.error("--record path must not be an existing directory.")
        if rec_path.suffix.lower() != ".csv":
            parser.error("--record must end in .csv.")
        if not rec_path.parent.is_dir():
            parser.error(f"--record parent directory does not exist: {rec_path.parent}")
        args.record = str(rec_path)
    normalized_plugin_dirs: list[str] = []
    for pdir in args.plugin_dir:
        expanded_pdir = Path(pdir).expanduser()
        if not expanded_pdir.is_dir():
            parser.error(f"--plugin-dir directory does not exist: {pdir}")
        normalized_plugin_dirs.append(str(expanded_pdir))
    args.plugin_dir = normalized_plugin_dirs
    return args


def restart_viewer(argv):
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.flush()
            except OSError:
                pass
    if sys.platform == "win32" and getattr(os.execv, "__module__", "") in ("nt", "posix", "os"):
        win_launcher = Path(__file__).resolve().parent / "gtec-Unicorn-Studio.exe"
        exe_lower = Path(sys.executable).name.lower()
        if win_launcher.is_file() and exe_lower == "pythonw.exe":
            subprocess.Popen([str(win_launcher), *argv[1:]])
            raise SystemExit(0)
        if any(" " in str(part) for part in (sys.executable, *argv)):
            subprocess.Popen([sys.executable, *argv])
            raise SystemExit(0)
    project = Path(__file__).resolve().parent
    if project.match("*.app/Contents/Resources/runtime"):
        contents = project.parents[1]
    else:
        contents = project / "gtec-Unicorn-Studio.app" / "Contents"
    launcher = contents / "MacOS" / "UnicornStudio"
    bundle_opt = (
        sys._xoptions.get("unicorn_studio_bundle")
        or sys._xoptions.get("unicorn_viewer_bundle")
    )
    if bundle_opt == str(launcher) and launcher.is_file():
        os.execv(launcher, [str(launcher), *argv[1:]])
    os.execv(sys.executable, [sys.executable, *argv])


def _iter_raw_dirs(raw_dirs) -> list[str]:
    if not raw_dirs:
        return []
    items = (raw_dirs,) if isinstance(raw_dirs, (str, os.PathLike)) else raw_dirs
    return [s for item in items if (s := str(item or "").strip())]


def _unique_resolved_dirs(raw_dirs) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for s_dir in _iter_raw_dirs(raw_dirs):
        res = Path(s_dir).expanduser().resolve()
        if res not in seen:
            seen.add(res)
            out.append(res)
    return out


def _append_plugin_dir_flags(out: list[str], args, plugin_host) -> None:
    seen_resolved: set[Path] = set()
    sources = [
        _iter_raw_dirs(getattr(args, "plugin_dir", None)),
        _iter_raw_dirs(getattr(plugin_host, "plugin_dirs", ())) if plugin_host is not None else [],
    ]
    for group in sources:
        for s_dir in group:
            res = Path(s_dir).expanduser().resolve()
            if res not in seen_resolved:
                seen_resolved.add(res)
                out.extend(["--plugin-dir", s_dir])


def _query_reloadable_active_spec(plugin_host) -> str | None:
    active_fn = getattr(plugin_host, "active_plugin_spec", None)
    if not callable(active_fn):
        return None
    try:
        raw_active = active_fn(reloadable_only=True)
    except TypeError:
        raw_active = active_fn()
    return str(raw_active).strip() if raw_active else None


def _append_plugin_state_flags(out: list[str], args, plugin_host) -> None:
    if plugin_host is not None:
        mounted_fn = getattr(plugin_host, "mounted_plugin_specs", None)
        open_target = _query_reloadable_active_spec(plugin_host)
        raw_specs = list(mounted_fn()) if callable(mounted_fn) else []
    else:
        raw_open = getattr(args, "open_plugin", None)
        open_target = str(raw_open).strip() if raw_open else None
        raw_specs = list(getattr(args, "plugin", None) or ())

    seen_plugins: set[str] = set()
    for spec in raw_specs:
        s_spec = str(spec or "").strip()
        if s_spec and s_spec not in seen_plugins and s_spec != open_target:
            seen_plugins.add(s_spec)
            out.extend(["--plugin", s_spec])
    if open_target:
        out.extend(["--open-plugin", open_target])


def _strip_cli_value_flags(tokens: list[str], flags: set[str]) -> list[str]:
    """Remove repeated single-value options (`--opt val` or `--opt=val`) from argv[1:]."""
    out: list[str] = []
    idx = 0
    count = len(tokens)
    while idx < count:
        tok = tokens[idx]
        if tok == "--":
            out.extend(tokens[idx:])
            break
        if tok in flags:
            idx += 2
            continue
        if any(tok.startswith(f"{flag}=") for flag in flags):
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


def _canonical_spec_key(spec: str | None) -> str | None:
    if not spec:
        return None
    raw = str(spec).strip()
    if not raw:
        return None
    looks_like_path = (
        os.sep in raw
        or "/" in raw
        or raw.endswith((".py", ".json"))
        or raw.startswith("~")
    )
    if looks_like_path:
        resolved = Path(raw).expanduser().resolve()
        if not resolved.is_dir() and resolved.name == "plugin.json":
            resolved = resolved.parent
        return str(resolved)
    return raw.lower()


def _live_viewer_display_state(args, viewer) -> tuple[str, float, float, float | None]:
    startup_spec_notch = getattr(args, "spectrum_notch", None)
    default_notch = (
        startup_spec_notch
        if startup_spec_notch in ("60", "50", "off")
        else ("off" if getattr(args, "raw", False) else str(getattr(args, "notch", "60") or "60"))
    )
    default_window = float(getattr(args, "window", 10.0) if getattr(args, "window", None) is not None else 10.0)
    default_epoch = float(getattr(args, "epoch", 2.0) if getattr(args, "epoch", None) is not None else 2.0)
    default_amp = getattr(args, "amplitude", None)
    default_amp_f = float(default_amp) if default_amp is not None else None
    if viewer is None:
        return default_notch, default_window, default_epoch, default_amp_f

    cur_notch = str(getattr(viewer, "notch", default_notch) or default_notch)
    cur_window = float(getattr(viewer, "seconds", default_window))
    cur_epoch = float(getattr(viewer, "epoch_seconds", default_epoch))
    auto_gain = getattr(viewer, "auto_gain", None)
    if auto_gain is not None and callable(getattr(auto_gain, "isChecked", None)):
        if auto_gain.isChecked():
            cur_amp = None
        else:
            manual_scale = getattr(viewer, "_manual_scale", None)
            if manual_scale is None and hasattr(viewer, "scale") and callable(getattr(viewer.scale, "value", None)):
                manual_scale = viewer.scale.value()
            cur_amp = float(manual_scale) * 2.0 if manual_scale is not None else default_amp_f
    else:
        cur_amp = default_amp_f

    startup_state = getattr(viewer, "_startup_display_state", None)
    if isinstance(startup_state, tuple) and len(startup_state) == 4:
        init_notch, init_window, init_epoch, init_amp = startup_state
        notch = cur_notch if cur_notch != init_notch else default_notch
        window = cur_window if not math.isclose(cur_window, init_window, rel_tol=0.0, abs_tol=1e-9) else default_window
        epoch = cur_epoch if not math.isclose(cur_epoch, init_epoch, rel_tol=0.0, abs_tol=1e-9) else default_epoch
        amp_changed = (cur_amp is None) != (init_amp is None) or (
            cur_amp is not None and init_amp is not None and not math.isclose(cur_amp, init_amp, rel_tol=1e-9, abs_tol=1e-9)
        )
        amplitude = cur_amp if amp_changed else default_amp_f
        return notch, window, epoch, amplitude
    return cur_notch, cur_window, cur_epoch, cur_amp


def _build_simulation_restart_argv(argv, args, viewer=None) -> list[str]:
    """Build `--simulate` restart argv preserving live display/DSP settings, plugin dirs, and plugin state."""
    prog = argv[0] if argv else sys.argv[0]
    out = [prog, "--simulate"]

    if getattr(args, "all_sensors", False):
        out.append("--all-sensors")
    notch, window, epoch, amplitude = _live_viewer_display_state(args, viewer)
    if getattr(args, "raw", False) and notch == "off":
        out.append("--raw")
        arg_notch = str(getattr(args, "notch", "60") or "60")
        if arg_notch != "60":
            out.extend(["--notch", arg_notch])
    elif notch != "60":
        out.extend(["--notch", str(notch)])
    if amplitude is not None:
        out.extend(["--amplitude", f"{amplitude:g}"])
    if not math.isclose(window, 10.0, rel_tol=0.0, abs_tol=1e-9):
        out.extend(["--window", f"{window:g}"])
    if not math.isclose(epoch, 2.0, rel_tol=0.0, abs_tol=1e-9):
        out.extend(["--epoch", f"{epoch:g}"])
    frame_size = getattr(args, "frame_size", 10)
    if frame_size is not None and int(frame_size) != 10:
        out.extend(["--frame-size", str(int(frame_size))])

    plugin_host = getattr(viewer, "plugin_host", None) if viewer is not None else None
    _append_plugin_dir_flags(out, args, plugin_host)
    _append_plugin_state_flags(out, args, plugin_host)
    return out


def _build_reconnect_restart_argv(argv, args, viewer=None) -> list[str]:
    """Preserve `argv` verbatim when runtime plugin & display state match startup; else rebuild cleanly."""
    plugin_host = getattr(viewer, "plugin_host", None) if viewer is not None else None
    st_notch, st_window, st_epoch, st_amp = _live_viewer_display_state(args, None)
    rt_notch, rt_window, rt_epoch, rt_amp = _live_viewer_display_state(args, viewer)
    amp_same = (st_amp is None and rt_amp is None) or (
        st_amp is not None and rt_amp is not None and math.isclose(st_amp, rt_amp, rel_tol=1e-9, abs_tol=1e-9)
    )
    display_same = (
        st_notch == rt_notch
        and math.isclose(st_window, rt_window, rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(st_epoch, rt_epoch, rel_tol=0.0, abs_tol=1e-9)
        and amp_same
    )
    if plugin_host is None and display_same:
        return list(argv)

    if plugin_host is not None:
        startup_dirs = _unique_resolved_dirs(getattr(args, "plugin_dir", None))
        runtime_dirs = _unique_resolved_dirs(getattr(plugin_host, "plugin_dirs", ()))

        mounted_fn = getattr(plugin_host, "mounted_plugin_specs", None)
        runtime_active = _query_reloadable_active_spec(plugin_host)
        runtime_mounted = list(mounted_fn()) if callable(mounted_fn) else []

        startup_open_key = _canonical_spec_key(getattr(args, "open_plugin", None))
        runtime_open_key = _canonical_spec_key(runtime_active)

        startup_mounted_keys: list[str] = []
        for spec in [*(getattr(args, "plugin", None) or ()), *([getattr(args, "open_plugin", None)] if getattr(args, "open_plugin", None) else [])]:
            key = _canonical_spec_key(spec)
            if key and key not in startup_mounted_keys:
                startup_mounted_keys.append(key)

        runtime_mounted_keys: list[str] = []
        for spec in [*runtime_mounted, *([runtime_active] if runtime_active else [])]:
            key = _canonical_spec_key(spec)
            if key and key not in runtime_mounted_keys:
                runtime_mounted_keys.append(key)

        if (
            display_same
            and startup_dirs == runtime_dirs
            and startup_open_key == runtime_open_key
            and startup_mounted_keys == runtime_mounted_keys
        ):
            return list(argv)

    prog = argv[0] if argv else sys.argv[0]
    stripped = _strip_cli_value_flags(
        list(argv[1:]),
        {
            "--plugin-dir",
            "--plugin",
            "--open-plugin",
            "--notch",
            "--spectrum-notch",
            "--csv-notch",
            "--window",
            "--epoch",
            "--amplitude",
        },
    )
    out = [prog, *stripped]
    has_record = bool(getattr(args, "record", None))
    is_raw = bool(getattr(args, "raw", False))
    orig_csv_notch = getattr(args, "csv_notch", None)
    if orig_csv_notch not in ("60", "50", "off"):
        orig_csv_notch = "off" if is_raw else str(getattr(args, "notch", "60") or "60")

    if has_record:
        if not is_raw and orig_csv_notch != "60":
            out.extend(["--notch", orig_csv_notch])
        out.extend(["--csv-notch", orig_csv_notch])
        if rt_notch != ("off" if is_raw else orig_csv_notch):
            out.extend(["--spectrum-notch", rt_notch])
    else:
        if is_raw:
            if rt_notch != "off":
                out.extend(["--spectrum-notch", rt_notch])
        elif rt_notch != "60":
            out.extend(["--notch", rt_notch])

    if rt_amp is not None:
        out.extend(["--amplitude", f"{rt_amp:g}"])
    if not math.isclose(rt_window, 10.0, rel_tol=0.0, abs_tol=1e-9):
        out.extend(["--window", f"{rt_window:g}"])
    if not math.isclose(rt_epoch, 2.0, rel_tol=0.0, abs_tol=1e-9):
        out.extend(["--epoch", f"{rt_epoch:g}"])

    _append_plugin_dir_flags(out, args, plugin_host)
    _append_plugin_state_flags(out, args, plugin_host)
    return out


def main() -> int:
    args = parse_args()
    if args.check_updates:
        import json as _json
        from eeg_updates import check_for_updates

        res = check_for_updates(open_download=False)
        print(_json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    conn_cls = _runtime_symbol("ConnectionThread")
    quit_guard_cls = _runtime_symbol("RecordingQuitGuard")
    qt_ns = _runtime_symbol("Qt")
    qcore_app = _runtime_symbol("QCoreApplication")
    app, pipeline = build_pipeline(args)
    connection = conn_cls(args, pipeline)
    connection.failed.connect(app.viewer.set_connection_error, qt_ns.ConnectionType.QueuedConnection)
    connection.startup_error.connect(app._show_failure, qt_ns.ConnectionType.QueuedConnection)
    pipeline.add_error_handler(connection.handle_failure)
    restart_argv = None

    def restart(simulate):
        nonlocal restart_argv
        if app.viewer.buffer.recorder.pending or app.viewer.recording.worker is not None:
            return
        # A demo opened after a failed hardware session must never inherit its CSV path.
        restart_argv = (
            _build_simulation_restart_argv(sys.argv, args, app.viewer)
            if simulate
            else _build_reconnect_restart_argv(sys.argv, args, app.viewer)
        )
        app.end_run()

    def _clear_restart_on_failed_save(success):
        nonlocal restart_argv
        if not success:
            restart_argv = None

    app.viewer.recording.settled.connect(_clear_restart_on_failed_save)
    app.viewer.retryRequested.connect(lambda: restart(False))
    app.viewer.simulationRequested.connect(lambda: restart(True))
    quit_guard = quit_guard_cls(app.viewer)
    connection.start()
    try:
        result = app.run()
    finally:
        try:
            qcore_app.instance().removeEventFilter(quit_guard)
        except Exception as exc:  # noqa: BLE001
            print(f"Error removing quit guard: {exc}", file=sys.stderr, flush=True)
        try:
            timer = getattr(app.viewer, "timer", None)
            if timer is not None:
                timer.stop()
        except Exception as exc:  # noqa: BLE001
            print(f"Error stopping viewer timer: {exc}", file=sys.stderr, flush=True)
        try:
            plugin_host = getattr(app.viewer, "plugin_host", None)
            if plugin_host is not None:
                plugin_host.unmount_all()
        except Exception as exc:  # noqa: BLE001
            print(f"Error unmounting plugins: {exc}", file=sys.stderr, flush=True)
        finally:
            try:
                connection.shutdown()
            except Exception as exc:  # noqa: BLE001
                if restart_argv is None:
                    raise
                print(f"Error shutting down connection before restart: {exc}", file=sys.stderr, flush=True)
    if restart_argv is not None:
        if _plugin_directory is not None:
            os.environ.pop("QT_PLUGIN_PATH", None)
            _plugin_directory.cleanup()
        restart_viewer(restart_argv)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
