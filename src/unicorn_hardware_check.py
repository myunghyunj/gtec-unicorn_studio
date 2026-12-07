#!/usr/bin/env python3
"""Direct macOS Unicorn Hybrid Black hardware check, live 8-ch + 10 Hz alpha viewer,
and 60-second audible EO/EC protocol runner via official g.Pype 4.2.0.

Architecture (honoring all 17 Unicorn Hybrid Black channels):
    gp.HybridBlack (serial pinned, 17 ch @ 250 Hz, raw unfiltered, test_signal=False)
      ├──► RawEegLogger(gp.INode)             [upstream of ALL filters; raw_eeg.csv + snapshot()]
      └──► gp.Router
            ├── ["EEG"] (0..7) ──► ChannelLabeler(Fz..PO8) ──► Bandpass(1–30) ──► [Notch]
            │                        ──► PosteriorScrollingScope(gp.Scope)   [Grid 1..9, 75% H]
            ├── ["ALPHA_IN"] ([5,6,7,15,16]) ──► LiveAlphaPowerNode(gp.IONode)
            │                        ├─► live_alpha_10hz.csv (exact 25-sample hop / 10 Hz)
            │                        └─► AlphaPowerScope(gp.Scope)           [Grid 10..11, 25% H]
            └── ["MOTION"] (8..13) ──► SensorStatusWidget(gp.INode, gp.Widget) [Grid 12, 25% H]
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional
import weakref

import numpy as np
from scipy import signal as sp_signal

# ---------------------------------------------------------------------------
# Workspace & macOS Qt Plugin Mirror Bootstrap (MUST run BEFORE Qt / gpype)
# ---------------------------------------------------------------------------

_HERE_DIR: Path = Path(__file__).resolve().parent
WORKSPACE_DIR: Path = (
    _HERE_DIR.parent
    if _HERE_DIR.name == "src" and ((_HERE_DIR.parent / "pyproject.toml").is_file() or (_HERE_DIR.parent / "view_eeg.py").is_file())
    else _HERE_DIR
)


def _default_qt_mirror_dir() -> Path:
    env_tag = hashlib.sha256(os.path.realpath(sys.prefix).encode("utf-8")).hexdigest()[:12]
    uid_part = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
    return Path(tempfile.gettempdir()) / f"unicorn-qt-mirror{uid_part}-{env_tag}"


def _is_installed_package_dir(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    return "site-packages" in parts or "dist-packages" in parts


def _is_writable_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not os.access(path, os.W_OK | os.X_OK):
        return False
    if os.name != "nt":
        try:
            st = os.stat(path)
            if (st.st_mode & 0o222) == 0:
                return False
        except OSError:
            return False
    return True


def _resolve_default_runs_root(workspace_dir: Path | str | None = None) -> Path:
    """Use `<workspace>/runs` for writable checkouts, else user Documents data directory."""
    ws = Path(workspace_dir) if workspace_dir is not None else WORKSPACE_DIR
    user_runs = Path.home() / "Documents" / "gtec-Unicorn Studio" / "runs"
    if ws.match("*.app/Contents/Resources/runtime") or _is_installed_package_dir(ws) or not _is_writable_dir(ws):
        return user_runs
    runs_dir = ws / "runs"
    if runs_dir.exists() and not _is_writable_dir(runs_dir):
        return user_runs
    return runs_dir


DEFAULT_QT_MIRROR_DIR: Path = _default_qt_mirror_dir()
DEFAULT_RUNS_ROOT: Path = _resolve_default_runs_root()


def _clear_uf_hidden(path: Path) -> None:
    """Clear macOS BSD UF_HIDDEN flag strictly on the path entry itself (never following symlinks)."""
    if sys.platform != "darwin":
        return
    uf_hidden = getattr(stat, "UF_HIDDEN", 0)
    if not uf_hidden or not hasattr(os, "lchflags"):
        return
    st = os.lstat(path)
    flags = getattr(st, "st_flags", 0)
    if flags & uf_hidden:
        os.lchflags(path, flags & ~uf_hidden)


def _ensure_symlink(link_path: Path, target_path: Path) -> None:
    """Ensure ``link_path`` is a symlink whose resolved realpath equals ``target_path``."""
    expected_real = os.path.realpath(target_path)
    needs_create = True

    try:
        st = os.lstat(link_path)
    except FileNotFoundError:
        st = None

    if st is not None:
        if stat.S_ISLNK(st.st_mode):
            if os.path.realpath(link_path) == expected_real:
                needs_create = False
            else:
                link_path.unlink()
        elif stat.S_ISDIR(st.st_mode):
            shutil.rmtree(link_path)
        else:
            link_path.unlink()

    if needs_create:
        os.symlink(str(target_path), str(link_path))

    _clear_uf_hidden(link_path)


def ensure_qt_plugin_path(mirror_dir: Path | str | None = None) -> Path:
    """Create/validate a non-hidden Qt plugin mirror in a writable temp/cache dir and set ``QT_PLUGIN_PATH``.

    Discovers ``PySide6`` pre-import via ``importlib.util.find_spec("PySide6")``,
    mirrors ``PySide6/Qt/lib`` and all files under ``PySide6/Qt/plugins`` as
    symlinks validated via ``os.path.realpath``, clears ``stat.UF_HIDDEN``
    strictly via ``os.lstat`` / ``os.lchflags`` (never ``os.stat``), exports
    ``os.environ["QT_PLUGIN_PATH"]``, and returns ``mirror_dir / "plugins"``.
    """
    global _ACTIVE_QT_PLUGIN_PATH
    spec = importlib.util.find_spec("PySide6")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "PySide6 could not be located via importlib.util.find_spec('PySide6')."
        )

    pyside_dir = Path(spec.submodule_search_locations[0]).resolve()
    src_qt_dir = pyside_dir / "Qt"
    src_lib_dir = src_qt_dir / "lib"
    src_plugins_dir = src_qt_dir / "plugins"

    if not src_plugins_dir.is_dir():
        raise RuntimeError(f"PySide6 Qt plugins directory not found: {src_plugins_dir}")

    if sys.platform != "darwin" and mirror_dir is None:
        os.environ.setdefault("QT_PLUGIN_PATH", str(src_plugins_dir))
        _ACTIVE_QT_PLUGIN_PATH = src_plugins_dir
        return src_plugins_dir

    mirror_root = Path(mirror_dir) if mirror_dir is not None else DEFAULT_QT_MIRROR_DIR
    mirror_root.mkdir(parents=True, exist_ok=True)
    _clear_uf_hidden(mirror_root)

    if src_lib_dir.is_dir():
        _ensure_symlink(mirror_root / "lib", src_lib_dir)

    plugins_root = mirror_root / "plugins"
    plugins_root.mkdir(parents=True, exist_ok=True)
    _clear_uf_hidden(plugins_root)

    expected_links: set[Path] = set()
    for dirpath, _dirnames, filenames in os.walk(src_plugins_dir):
        rel = Path(dirpath).relative_to(src_plugins_dir)
        dst_dir = plugins_root / rel
        dst_dir.mkdir(parents=True, exist_ok=True)
        _clear_uf_hidden(dst_dir)

        for fname in filenames:
            src_file = Path(dirpath) / fname
            dst_link = dst_dir / fname
            _ensure_symlink(dst_link, src_file)
            expected_links.add(dst_link)

    # Prune any stale symlinks left behind from older PySide6 installations
    for dirpath, _dirnames, filenames in os.walk(plugins_root):
        cur_dir = Path(dirpath)
        _clear_uf_hidden(cur_dir)
        for fname in filenames:
            entry = cur_dir / fname
            try:
                st = os.lstat(entry)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode) and entry not in expected_links:
                entry.unlink()

    os.environ["QT_PLUGIN_PATH"] = str(plugins_root)
    _ACTIVE_QT_PLUGIN_PATH = plugins_root
    return plugins_root


# Do NOT create a Qt plugin mirror or touch Qt at import time (so `--help` works
# cleanly inside read-only installed package directories). Configure lazily only
# when PySide6 is actually imported or when main() runs after parse_args().
_ACTIVE_QT_PLUGIN_PATH: Optional[Path] = None


class _MacQtPluginFinder:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "PySide6" or fullname.startswith("PySide6."):
            if self in sys.meta_path:
                sys.meta_path.remove(self)
            if not os.environ.get("QT_PLUGIN_PATH"):
                ensure_qt_plugin_path()
        return None


if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH") and "PySide6" not in sys.modules:
    sys.meta_path.insert(0, _MacQtPluginFinder())

import gpype as gp  # noqa: E402

for _p in (_HERE_DIR, WORKSPACE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eeg_recording import RawRecorder  # noqa: E402
from gteg_format import ALPHA_10HZ_COLUMNS, read_gteg, write_gteg  # noqa: E402

# ---------------------------------------------------------------------------
# Protocol, Channel, and CSV Schema Constants
# ---------------------------------------------------------------------------

PORT_IN: str = gp.Constants.Defaults.PORT_IN
PORT_OUT: str = gp.Constants.Defaults.PORT_OUT

SAMPLING_RATE_HZ: float = 250.0
EXPECTED_CHANNEL_COUNT: int = 17
EEG_CHANNEL_COUNT: int = 8

EEG_LABELS: tuple[str, ...] = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
POSTERIOR_LABELS: tuple[str, ...] = ("PO7", "Oz", "PO8")
POSTERIOR_INDICES: tuple[int, ...] = (5, 6, 7)
ACCEL_INDICES: tuple[int, ...] = (8, 9, 10)
GYRO_INDICES: tuple[int, ...] = (11, 12, 13)
BATTERY_INDEX: int = 14
COUNTER_INDEX: int = 15
VALIDATION_INDEX: int = 16

EXPECTED_DEVICE_CHANNEL_NAMES: tuple[str, ...] = (
    "EEG 1",
    "EEG 2",
    "EEG 3",
    "EEG 4",
    "EEG 5",
    "EEG 6",
    "EEG 7",
    "EEG 8",
    "Accelerometer X",
    "Accelerometer Y",
    "Accelerometer Z",
    "Gyroscope X",
    "Gyroscope Y",
    "Gyroscope Z",
    "Battery Level",
    "Counter",
    "Validation Indicator",
)

CHANNEL_CSV_LABELS: tuple[str, ...] = (
    "Fz",
    "C3",
    "Cz",
    "C4",
    "Pz",
    "PO7",
    "Oz",
    "PO8",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
    "gyro_x_dps",
    "gyro_y_dps",
    "gyro_z_dps",
    "battery_pct",
    "counter",
    "validation",
)

RAW_CSV_COLUMNS: tuple[str, ...] = (
    "sample_index",
    "frame_id",
    "frame_arrival_mono_s",
    "frame_wall_utc_iso",
    "Fz_uV",
    "C3_uV",
    "Cz_uV",
    "C4_uV",
    "Pz_uV",
    "PO7_uV",
    "Oz_uV",
    "PO8_uV",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
    "gyro_x_dps",
    "gyro_y_dps",
    "gyro_z_dps",
    "battery_pct",
    "counter",
    "validation",
)

LIVE_ALPHA_CSV_COLUMNS: tuple[str, ...] = (
    "estimate_index",
    "segment_id",
    "window_start_sample_index",
    "window_end_sample_index",
    "delta_samples_in_segment",
    "window_end_mono_s",
    "po7_alpha_uv2",
    "oz_alpha_uv2",
    "po8_alpha_uv2",
)

EVENTS_CSV_COLUMNS: tuple[str, ...] = (
    "event_id",
    "phase",
    "condition",
    "block_index",
    "scheduled_elapsed_s",
    "actual_elapsed_s",
    "mono_s",
    "wall_utc_iso",
    "sample_index",
    "hardware_counter",
    "cue_sound",
    "cue_speech",
)

PROTOCOL_SCHEDULE: tuple[tuple[float, str, str, int, str, str, str], ...] = (
    (0.0, "EYES_OPEN_1", "EO", 1, "/System/Library/Sounds/Glass.aiff", "Eyes open", "#00D4FF"),
    (15.0, "EYES_CLOSED_1", "EC", 2, "/System/Library/Sounds/Submarine.aiff", "Eyes closed", "#FFD166"),
    (30.0, "EYES_OPEN_2", "EO", 3, "/System/Library/Sounds/Glass.aiff", "Eyes open", "#00D4FF"),
    (45.0, "EYES_CLOSED_2", "EC", 4, "/System/Library/Sounds/Submarine.aiff", "Eyes closed", "#FFD166"),
    (
        60.0,
        "PROTOCOL_END",
        "END",
        5,
        "/System/Library/Sounds/Hero.aiff",
        "Recording complete. You may open your eyes.",
        "#4ADE80",
    ),
)

MONTAGE_PROVENANCE: str = (
    "Unicorn Hybrid Black standard 8-ch cap montage (Fz,C3,Cz,C4,Pz,PO7,Oz,PO8); "
    "firmware reports generic EEG 1..EEG 8; Oz=idx 6 matches lsl_oz.py OZ_INDEX=6"
)


# ---------------------------------------------------------------------------
# General Helpers: Weak Qt Slot, Timestamps, Formatting, RFC-8259 JSON, Alpha
# ---------------------------------------------------------------------------


def _weak_slot(method: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a bound method in a weakref slot so Qt senders never leak or crash on GC."""
    ref = weakref.WeakMethod(method)
    params = inspect.signature(method).parameters.values()
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        count: Optional[int] = None
    else:
        count = sum(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in params
        )

    def _slot(*args: Any) -> Any:
        bound = ref()
        if bound is None:
            return None
        return bound(*(args if count is None else args[:count]))

    return _slot


def _utc_iso_ms() -> str:
    """Return current UTC timestamp in ISO-8601 format with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _fmt_float32_lossless(val: float) -> str:
    """Format a float32 scalar with ``%.9g`` for lossless IEEE-754 float32 round-trip."""
    f = float(np.float32(val))
    return f"{f:.9g}"


def _fmt_int_or_float32(val: float) -> str:
    """Format exact integer counters/flags as ``%.0f``, else lossless ``%.9g``."""
    f = float(val)
    if math.isfinite(f) and f.is_integer():
        return f"{0.0 if f == 0.0 else f:.0f}"
    return _fmt_float32_lossless(f)


def _sanitize_json(obj: Any) -> Any:
    """Recursively sanitize a Python object for strict RFC-8259 JSON (``allow_nan=False``)."""
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write strict RFC-8259 JSON atomically (temp file + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n"
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _compute_alpha_power_uv2(samples: np.ndarray, sampling_rate: float = SAMPLING_RATE_HZ) -> float:
    """Compute exact ``lsl_oz.py`` 8–12 Hz integrated alpha power (µV²).

    Uses ``scipy.signal.periodogram(..., window="hann", detrend="constant",
    scaling="density", return_onesided=True)``, inclusive ``(f >= 8.0) & (f <= 12.0)``,
    and Riemann sum ``float(density[alpha_mask].sum() * df)``.
    """
    frequency, density = sp_signal.periodogram(
        np.asarray(samples, dtype=np.float64),
        fs=float(sampling_rate),
        window="hann",
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    df = float(frequency[1] - frequency[0])
    alpha_mask = (frequency >= 8.0) & (frequency <= 12.0)
    return float(density[alpha_mask].sum() * df)


def build_relaunch_script(
    args: argparse.Namespace,
    resolved_serial: Optional[str],
    qt_plugin_path: Path | str,
    run_dir: Path | str,
    python_executable: Optional[str] = None,
    script_path: Path | str | None = None,
    analyzer_path: Path | str | None = None,
) -> str:
    """Serialize an executable relaunch script dynamically via ``shlex.quote``."""
    py_exe = python_executable or sys.executable
    recorder = Path(script_path) if script_path is not None else Path(__file__).resolve()
    analyzer = (
        Path(analyzer_path)
        if analyzer_path is not None
        else _HERE_DIR / "analyze_unicorn_check.py"
    )
    run_path = Path(run_dir)

    cmd: list[str] = [str(py_exe), str(recorder)]
    if resolved_serial:
        cmd.extend(["--serial", str(resolved_serial)])
    cmd.extend(["--frame-size", str(args.frame_size)])
    cmd.extend(["--window", str(args.window)])
    cmd.extend(["--amplitude", f"{float(args.amplitude):g}"])
    cmd.extend(["--notch", str(args.notch)])
    cmd.extend(["--countdown", f"{float(args.countdown):g}"])
    cmd.extend(["--runs-root", str(args.runs_root)])
    if getattr(args, "auto_start", False):
        cmd.append("--auto-start")
    if getattr(args, "keep_open", False):
        cmd.append("--keep-open")
    if getattr(args, "no_audio", False):
        cmd.append("--no-audio")

    record_screen = bool(getattr(args, "record_screen", False))
    screen_device = str(getattr(args, "screen_device", "auto"))
    screen_fps = int(getattr(args, "screen_fps", 30))
    render_mp4 = bool(getattr(args, "render_mp4", False))

    if record_screen:
        cmd.append("--record-screen")
        cmd.extend(["--screen-device", screen_device])
        cmd.extend(["--screen-fps", str(screen_fps)])
    else:
        if screen_device != "auto":
            cmd.extend(["--screen-device", screen_device])
        if screen_fps != 30:
            cmd.extend(["--screen-fps", str(screen_fps)])
    if render_mp4:
        cmd.append("--render-mp4")

    analyze_cmd: list[str] = [
        str(py_exe),
        str(analyzer),
        "--run-dir",
        str(run_path),
    ]
    if render_mp4:
        analyze_cmd.append("--render-mp4")

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"export QT_PLUGIN_PATH={shlex.quote(str(qt_plugin_path))}",
        "",
        "# Exact relaunch of live Unicorn Hybrid Black hardware check:",
        " ".join(shlex.quote(tok) for tok in cmd),
        "",
        "# Re-run standalone offline analysis on this run bundle:",
        "# " + " ".join(shlex.quote(tok) for tok in analyze_cmd),
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Non-Blocking macOS Screen / Game MP4 Recorder (FFmpeg avfoundation)
# ---------------------------------------------------------------------------


def find_ffmpeg_binary() -> Optional[str]:
    """Locate ``ffmpeg`` via ``PATH`` or standard Homebrew locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def parse_avfoundation_screen_devices(stderr_text: str) -> list[tuple[str, str]]:
    """Parse ``Capture screen`` entries from ``ffmpeg -f avfoundation -list_devices true`` stderr.

    Returns a list of ``(index_str, device_name)`` tuples from the video devices section only.
    """
    devices: list[tuple[str, str]] = []
    in_video_section: Optional[bool] = None
    pat = re.compile(r"\[(\d+)\]\s+(Capture\s+screen[^\r\n]*)", flags=re.IGNORECASE)

    for line in stderr_text.splitlines():
        lower = line.lower()
        if "avfoundation video devices:" in lower:
            in_video_section = True
            continue
        if "avfoundation audio devices:" in lower:
            in_video_section = False
            continue
        if in_video_section is False:
            continue
        match = pat.search(line)
        if match:
            devices.append((match.group(1), match.group(2).strip()))
    return devices


def build_ffmpeg_screen_cmd(
    ffmpeg_bin: str | Path,
    screen_idx: str | int,
    fps: int,
    out_path: Path | str,
    encoder: str = "h264_videotoolbox",
) -> list[str]:
    """Build the FFmpeg command to capture macOS screen via ``avfoundation`` into faststart H.264 MP4."""
    base = [
        str(ffmpeg_bin),
        "-y",
        "-f",
        "avfoundation",
        "-framerate",
        str(int(fps)),
        "-capture_cursor",
        "1",
        "-i",
        f"{screen_idx}:none",
    ]
    if encoder == "h264_videotoolbox":
        codec_args = [
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "6M",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
    else:
        codec_args = [
            "-c:v",
            str(encoder),
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
    return [*base, *codec_args, os.fspath(out_path)]


def _format_screen_ffmpeg_error(stderr_tail: str, fallback: str) -> str:
    """Attach concise macOS Screen Recording guidance when FFmpeg stderr indicates capture failure."""
    base = stderr_tail.strip() or fallback
    lower = base.lower()
    if any(
        tok in lower
        for tok in (
            "not authorized",
            "permission",
            "denied",
            "avfoundation",
            "capture screen",
            "could not find",
            "input/output error",
        )
    ):
        guidance = (
            " (Ensure macOS System Settings -> Privacy & Security -> Screen & System Audio "
            "Recording is enabled for your Terminal / IDE, then quit and reopen it.)"
        )
        if guidance.strip() not in base:
            return base + guidance
    return base


class ScreenVideoRecorder:
    """Non-blocking FFmpeg screen/game MP4 archiver anchored to ``RawEegLogger.snapshot()``.

    Failures (missing ``ffmpeg``, denied macOS Screen Recording permission, encoder errors)
    are strictly non-fatal and NEVER disrupt 250 Hz Bluetooth EEG acquisition or ``app.run()``.
    """

    def __init__(
        self,
        out_path: Path | str,
        *,
        screen_device: str = "auto",
        fps: int = 30,
        enabled: bool = False,
        raw_logger: Optional["RawEegLogger"] = None,
        event_logger: Optional[Callable[..., None]] = None,
        ffmpeg_bin: Optional[str] = None,
        encoder: str = "h264_videotoolbox",
        popen_factory: Optional[Callable[..., Any]] = None,
        cmd_builder: Optional[Callable[..., list[str]]] = None,
        list_devices_runner: Optional[Callable[..., Any]] = None,
    ):
        self._base_out_path: Path = Path(out_path)
        self._out_path: Path = Path(out_path)
        self._screen_device: str = str(screen_device)
        self._resolved_device: Optional[str] = None
        self._fps: int = int(fps)
        self._enabled: bool = bool(enabled)
        self._raw_logger = raw_logger
        self._event_logger = event_logger
        self._ffmpeg_bin: Optional[str] = (
            ffmpeg_bin if ffmpeg_bin is not None else find_ffmpeg_binary()
        )
        self._encoder: str = str(encoder)
        self._popen_factory = popen_factory or subprocess.Popen
        self._cmd_builder = cmd_builder
        self._list_devices_runner = list_devices_runner or subprocess.run

        self._lock = threading.Lock()
        self._proc: Optional[Any] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._tried_fallback: bool = False
        self._last_cmd: list[str] = []
        self._take_index: int = 0
        self._takes: list[dict[str, Any]] = []

        self._status: str = "idle" if self._enabled else "disabled"
        self._start_mono_s: Optional[float] = None
        self._start_wall_utc_iso: Optional[str] = None
        self._start_sample_index: Optional[int] = None
        self._start_counter: Optional[float] = None
        self._stop_mono_s: Optional[float] = None
        self._error: Optional[str] = None
        self._stop_event_logged: bool = False

    @property
    def status(self) -> str:
        return self._status

    @property
    def is_recording(self) -> bool:
        return self._status == "recording" and self._proc is not None and self._proc.poll() is None

    @property
    def last_cmd(self) -> list[str]:
        return list(self._last_cmd)

    def _drain_stderr(self, stream: Any) -> None:
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, b"" if hasattr(stream, "read1") else ""):
                if not raw_line:
                    break
                if isinstance(raw_line, bytes):
                    text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                else:
                    text = str(raw_line).rstrip("\r\n")
                if text:
                    with self._lock:
                        self._stderr_lines.append(text)
        except Exception:  # noqa: BLE001
            pass

    def _stderr_tail(self, max_lines: int = 8) -> str:
        with self._lock:
            lines = list(self._stderr_lines)[-max_lines:]
        return " | ".join(lines)

    def _resolve_device_index(self) -> Optional[str]:
        if self._cmd_builder is not None:
            return self._screen_device if self._screen_device != "auto" else "custom"
        if self._screen_device != "auto":
            return self._screen_device
        if not self._ffmpeg_bin:
            return None
        try:
            proc = self._list_devices_runner(
                [self._ffmpeg_bin, "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5.0,
            )
            stderr_text = proc.stderr or ""
        except Exception as exc:  # noqa: BLE001
            self._error = _format_screen_ffmpeg_error(
                str(exc), "Failed to enumerate avfoundation capture screens."
            )
            return None

        screens = parse_avfoundation_screen_devices(stderr_text)
        if not screens:
            self._error = _format_screen_ffmpeg_error(
                stderr_text[-400:],
                "No avfoundation 'Capture screen' device found.",
            )
            return None
        return screens[0][0]

    def _emit_video_event(
        self,
        phase: str,
        sample_index: int,
        counter: Optional[float],
        mono_s: float,
        wall_iso: str,
        detail: str,
    ) -> None:
        if self._event_logger is None:
            return
        try:
            self._event_logger(
                phase=phase,
                sample_index=sample_index,
                hardware_counter=counter,
                mono_s=mono_s,
                wall_iso=wall_iso,
                detail=detail,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Failed logging {phase}: {exc}", file=sys.stderr, flush=True)

    def _launch_process(self, screen_idx: str, encoder: str) -> bool:
        assert self._ffmpeg_bin is not None
        self._out_path.parent.mkdir(parents=True, exist_ok=True)
        if self._cmd_builder is not None:
            cmd = self._cmd_builder(
                self._ffmpeg_bin, screen_idx, self._fps, self._out_path, encoder
            )
        else:
            cmd = build_ffmpeg_screen_cmd(
                self._ffmpeg_bin, screen_idx, self._fps, self._out_path, encoder=encoder
            )
        self._last_cmd = list(cmd)
        with self._lock:
            self._stderr_lines.clear()

        try:
            proc = self._popen_factory(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            self._error = _format_screen_ffmpeg_error(str(exc), f"Failed launching {cmd[0]}.")
            self._status = "failed"
            return False

        self._proc = proc
        self._encoder = encoder
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(getattr(proc, "stderr", None),),
            name="ScreenVideoStderrDrain",
            daemon=True,
        )
        self._stderr_thread.start()
        return True

    def _allocate_take_path(self) -> tuple[int, Path]:
        self._take_index += 1
        if self._take_index == 1 and not self._takes:
            return 1, self._base_out_path
        stem = self._base_out_path.stem
        suffix = self._base_out_path.suffix or ".mp4"
        parent = self._base_out_path.parent
        idx = self._take_index
        while True:
            cand = parent / f"{stem}_take{idx:02d}{suffix}"
            if not cand.exists():
                self._take_index = idx
                return idx, cand
            idx += 1

    def _record_finished_take(self, size_bytes: int) -> None:
        self._takes.append(
            {
                "take_index": int(self._take_index),
                "path": str(self._out_path),
                "status": self._status,
                "start_mono_s": self._start_mono_s,
                "start_wall_utc_iso": self._start_wall_utc_iso,
                "start_sample_index": self._start_sample_index,
                "start_counter": self._start_counter,
                "stop_mono_s": self._stop_mono_s,
                "size_bytes": int(size_bytes),
                "error": self._error,
            }
        )

    def start(self) -> bool:
        """Start non-blocking FFmpeg MP4 screen recording anchored to ``RawEegLogger``."""
        if self.is_recording:
            return True

        self._enabled = True
        self._error = None
        self._stop_mono_s = None
        self._tried_fallback = False
        self._stop_event_logged = False

        if not self._ffmpeg_bin:
            self._status = "failed"
            self._error = (
                "ffmpeg not found in PATH or /opt/homebrew/bin/ffmpeg; "
                "screen MP4 recording skipped (EEG acquisition unaffected)."
            )
            return False

        screen_idx = self._resolve_device_index()
        if screen_idx is None:
            self._status = "failed"
            if not self._error:
                self._error = _format_screen_ffmpeg_error("", "No avfoundation screen device found.")
            return False
        self._resolved_device = screen_idx

        take_idx, take_path = self._allocate_take_path()
        self._out_path = take_path

        snap = self._raw_logger.snapshot() if self._raw_logger is not None else None
        mono_s = float(time.monotonic())
        wall_iso = _utc_iso_ms()
        sample_idx = int(snap["total_samples"]) if snap is not None else 0
        counter = snap["last_counter"] if snap is not None else None

        if not self._launch_process(screen_idx, self._encoder):
            return False

        self._status = "recording"
        self._start_mono_s = mono_s
        self._start_wall_utc_iso = wall_iso
        self._start_sample_index = sample_idx
        self._start_counter = counter

        self._emit_video_event(
            "VIDEO_RECORD_START",
            sample_idx,
            counter,
            mono_s,
            wall_iso,
            f"take={take_idx} file={self._out_path.name} screen={screen_idx} fps={self._fps} encoder={self._encoder}",
        )
        return True

    def poll_status(self) -> str:
        """Non-blocking health check; triggers one-shot ``libx264`` fallback if VideoToolbox fails."""
        if self._status != "recording" or self._proc is None:
            return self._status

        rc = self._proc.poll()
        if rc is None:
            return self._status

        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=0.5)
        stderr_pipe = getattr(self._proc, "stderr", None)
        if stderr_pipe is not None:
            try:
                stderr_pipe.close()
            except OSError:
                pass

        tail = self._stderr_tail()
        lower = tail.lower()
        if (
            rc != 0
            and self._encoder == "h264_videotoolbox"
            and not self._tried_fallback
            and self._resolved_device is not None
            and any(
                tok in lower
                for tok in (
                    "videotoolbox",
                    "unknown encoder",
                    "cannot load",
                    "error initializing output stream",
                )
            )
        ):
            self._tried_fallback = True
            if self._launch_process(self._resolved_device, "libx264"):
                return self._status

        stop_mono_s = float(time.monotonic())
        stop_wall_iso = _utc_iso_ms()
        snap = self._raw_logger.snapshot() if self._raw_logger is not None else None
        stop_sample_idx = int(snap["total_samples"]) if snap is not None else 0
        stop_counter = snap["last_counter"] if snap is not None else None

        self._stop_mono_s = stop_mono_s
        size_bytes = self._out_path.stat().st_size if self._out_path.exists() else 0
        if rc == 0 and size_bytes > 0:
            self._status = "stopped"
        else:
            self._status = "failed"
            self._error = _format_screen_ffmpeg_error(
                tail, f"ffmpeg exited unexpectedly with code {rc}."
            )
        self._proc = None
        self._record_finished_take(size_bytes)
        if not self._stop_event_logged:
            self._stop_event_logged = True
            self._emit_video_event(
                "VIDEO_RECORD_STOP",
                stop_sample_idx,
                stop_counter,
                stop_mono_s,
                stop_wall_iso,
                f"take={self._take_index} file={self._out_path.name} status={self._status} size_bytes={size_bytes}",
            )
        return self._status

    def stop(self) -> dict[str, Any]:
        """Gracefully finalize MP4 (``q\\n`` -> ``SIGINT`` -> ``terminate``) and log stop marker."""
        self.poll_status()
        proc = self._proc
        if proc is None:
            return self.metadata()

        snap = self._raw_logger.snapshot() if self._raw_logger is not None else None
        stop_mono_s = float(time.monotonic())
        stop_wall_iso = _utc_iso_ms()
        stop_sample_idx = int(snap["total_samples"]) if snap is not None else 0
        stop_counter = snap["last_counter"] if snap is not None else None

        if proc.poll() is None:
            stdin = getattr(proc, "stdin", None)
            if stdin is not None:
                try:
                    stdin.write(b"q\n")
                    stdin.flush()
                    stdin.close()
                except TypeError:
                    try:
                        stdin.write("q\n")
                        stdin.flush()
                        stdin.close()
                    except OSError:
                        pass
                except OSError:
                    pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.send_signal(signal.SIGINT)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)

        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
        stderr_pipe = getattr(proc, "stderr", None)
        if stderr_pipe is not None:
            try:
                stderr_pipe.close()
            except OSError:
                pass

        rc = proc.poll()
        self._proc = None
        self._stop_mono_s = stop_mono_s

        size_bytes = self._out_path.stat().st_size if self._out_path.exists() else 0
        clean_rcs = (0, 255, -int(signal.SIGINT))
        if rc in clean_rcs and size_bytes > 0:
            self._status = "stopped"
            self._error = None
        else:
            self._status = "failed"
            self._error = _format_screen_ffmpeg_error(
                self._stderr_tail(),
                f"Screen MP4 failed to finalize cleanly (rc={rc}, size={size_bytes} B).",
            )

        self._record_finished_take(size_bytes)
        if not self._stop_event_logged:
            self._stop_event_logged = True
            self._emit_video_event(
                "VIDEO_RECORD_STOP",
                stop_sample_idx,
                stop_counter,
                stop_mono_s,
                stop_wall_iso,
                f"take={self._take_index} file={self._out_path.name} status={self._status} size_bytes={size_bytes}",
            )
        return self.metadata()

    def metadata(self) -> dict[str, Any]:
        """Return ``metadata_qc.json['video_archive']['screen_mp4']`` dict."""
        size_bytes = self._out_path.stat().st_size if self._out_path.exists() else 0
        return {
            "enabled": bool(self._enabled),
            "path": str(self._out_path),
            "take_index": int(self._take_index),
            "takes": [dict(t) for t in self._takes],
            "status": self._status,
            "screen_device": (
                self._resolved_device if self._resolved_device is not None else self._screen_device
            ),
            "fps": int(self._fps),
            "encoder": self._encoder,
            "start_mono_s": self._start_mono_s,
            "start_wall_utc_iso": self._start_wall_utc_iso,
            "start_sample_index": self._start_sample_index,
            "start_counter": self._start_counter,
            "stop_mono_s": self._stop_mono_s,
            "size_bytes": int(size_bytes),
            "error": self._error,
        }


# ---------------------------------------------------------------------------
# Node 1: RawEegLogger(gp.INode) — Delegates to ChatGPT's eeg_recording.RawRecorder
# ---------------------------------------------------------------------------


def _parse_iso_utc(iso_text: Optional[str]) -> Optional[datetime]:
    if not iso_text or not isinstance(iso_text, str):
        return None
    s = iso_text.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(s)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _load_events_csv(events_path: Path) -> list[dict[str, Any]]:
    """Load ``events.csv`` rows into typed event dicts for ``events.json`` in `.gteg`."""
    if not events_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    standard = set(EVENTS_CSV_COLUMNS)
    with open(events_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        extra_cols = [c for c in reader.fieldnames if c and c not in standard]
        for row_num, row in enumerate(reader, start=1):
            phase = (row.get("phase") or "").strip()
            if not phase and not any((row.get(c) or "").strip() for c in reader.fieldnames if c):
                continue

            def _to_int(val: Optional[str]) -> Optional[int]:
                s = (val or "").strip()
                if not s:
                    return None
                try:
                    return int(s)
                except ValueError:
                    try:
                        f = float(s)
                        return int(f) if math.isfinite(f) and f.is_integer() else None
                    except ValueError:
                        return None

            def _to_float(val: Optional[str]) -> Optional[float]:
                s = (val or "").strip()
                if not s:
                    return None
                try:
                    f = float(s)
                    return f if math.isfinite(f) else None
                except ValueError:
                    return None

            hw_cnt_f = _to_float(row.get("hardware_counter"))
            hw_cnt: int | float | None = (
                int(hw_cnt_f)
                if hw_cnt_f is not None and hw_cnt_f.is_integer()
                else hw_cnt_f
            )
            ev: dict[str, Any] = {
                "event_id": _to_int(row.get("event_id")) or row_num,
                "phase": phase,
                "condition": (row.get("condition") or "").strip(),
                "block_index": _to_int(row.get("block_index")),
                "scheduled_elapsed_s": _to_float(row.get("scheduled_elapsed_s")),
                "actual_elapsed_s": _to_float(row.get("actual_elapsed_s")),
                "mono_s": _to_float(row.get("mono_s")),
                "wall_utc_iso": (row.get("wall_utc_iso") or "").strip(),
                "sample_index": _to_int(row.get("sample_index")),
                "hardware_counter": hw_cnt,
                "cue_sound": (row.get("cue_sound") or "").strip(),
                "cue_speech": (row.get("cue_speech") or "").strip(),
            }
            for col in extra_cols:
                raw_val = row.get(col)
                ev[col] = None if raw_val in (None, "") else raw_val
            events.append(ev)
    return events


def _load_alpha_10hz_csv(alpha_path: Path) -> Optional[np.ndarray]:
    """Load ``live_alpha_10hz.csv`` into float64 ``(M, 8)`` matching ``ALPHA_10HZ_COLUMNS``."""
    if not alpha_path.is_file():
        return None
    with open(alpha_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return None
        field_set = set(reader.fieldnames)
        if any(col not in field_set for col in ALPHA_10HZ_COLUMNS):
            return None
        rows: list[list[float]] = []
        for row in reader:
            if not any((row.get(c) or "").strip() for c in ALPHA_10HZ_COLUMNS):
                continue
            vals: list[float] = []
            for col in ALPHA_10HZ_COLUMNS:
                s = (row.get(col) or "").strip()
                if not s:
                    vals.append(math.nan)
                else:
                    try:
                        vals.append(float(s))
                    except ValueError:
                        vals.append(math.nan)
            rows.append(vals)
    if not rows:
        return None
    return np.asarray(rows, dtype=np.float64)


def finalize_run_gteg(
    gteg_path: Path | str,
    *,
    events: Sequence[Mapping[str, Any]] | Path | str | None = None,
    alpha_10hz_csv: Path | str | None = None,
    metadata_qc: Mapping[str, Any] | Path | str | None = None,
    game_state: Sequence[Mapping[str, Any]] | None = None,
) -> Path:
    """Enrich a ``RawRecorder``-saved `.gteg` archive with events, 10 Hz alpha, and run metadata.

    Preserves all raw ``float32`` samples, monotonic timestamps, and ``RawRecorder`` provenance
    while embedding synchronized protocol/video events, ``alpha_10hz.npy``, device firmware/ADC
    ranges, and ``video_archive`` references with freshly verified SHA-256 member checksums.
    """
    target = Path(gteg_path)
    session = read_gteg(target, verify_checksums=True)

    # Start from RawRecorder's manifest, dropping auto-computed reserved keys
    reserved = {"format", "version", "sample_count", "optional_members", "sha256"}
    manifest_extra: dict[str, Any] = {
        k: v for k, v in session.manifest.items() if k not in reserved
    }
    manifest_extra["raw_recorder_backend"] = "eeg_recording.RawRecorder"

    # Resolve events (list of dicts or events.csv path)
    if events is None:
        final_events: list[dict[str, Any]] = list(session.events)
    elif isinstance(events, (Path, str)):
        final_events = _load_events_csv(Path(events))
    else:
        final_events = [dict(ev) for ev in events]

    # Resolve optional live_alpha_10hz.csv -> float64 (M, 8)
    alpha_arr: Optional[np.ndarray] = session.alpha_10hz
    if alpha_10hz_csv is not None:
        loaded_alpha = _load_alpha_10hz_csv(Path(alpha_10hz_csv))
        if loaded_alpha is not None:
            alpha_arr = loaded_alpha
            manifest_extra["alpha_10hz_columns"] = list(ALPHA_10HZ_COLUMNS)

    # Resolve optional metadata_qc (dict or metadata_qc.json path)
    meta_dict: Optional[Mapping[str, Any]] = None
    if isinstance(metadata_qc, (Path, str)):
        meta_path = Path(metadata_qc)
        if meta_path.is_file():
            meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    elif isinstance(metadata_qc, Mapping):
        meta_dict = metadata_qc

    if meta_dict is not None:
        dev_in = meta_dict.get("device")
        if isinstance(dev_in, Mapping):
            dev_out = dict(manifest_extra.get("device") or {})
            serial_val = dev_in.get("serial_number") or dev_in.get("serial")
            if serial_val and serial_val != "UNKNOWN":
                dev_out["serial"] = str(serial_val)
            for key in ("firmware_version", "device_version", "pcb_version", "enclosure_version"):
                if dev_in.get(key) is not None:
                    dev_out[key] = _sanitize_json(dev_in[key])
            channels_list = dev_in.get("channels")
            if isinstance(channels_list, Sequence) and not isinstance(channels_list, (str, bytes)):
                adc_ranges: dict[str, list[float]] = {}
                for ch_entry in channels_list:
                    if not isinstance(ch_entry, Mapping):
                        continue
                    lbl = str(ch_entry.get("label") or "")
                    rng = ch_entry.get("range")
                    if lbl in EEG_LABELS and isinstance(rng, Sequence) and len(rng) == 2:
                        adc_ranges[lbl] = [float(rng[0]), float(rng[1])]
                if adc_ranges:
                    dev_out["adc_ranges"] = adc_ranges
            manifest_extra["device"] = dev_out

        video_arch = meta_dict.get("video_archive")
        if isinstance(video_arch, Mapping):
            vid_out = dict(manifest_extra.get("video") or {})
            screen_info = video_arch.get("screen_mp4")
            if isinstance(screen_info, Mapping):
                screen_ok = (
                    bool(screen_info.get("path"))
                    and screen_info.get("enabled") is not False
                    and screen_info.get("status") not in ("disabled", "idle", "failed")
                    and (screen_info.get("size_bytes") is None or int(screen_info.get("size_bytes") or 0) > 0)
                )
                if screen_ok:
                    vid_out["screen_mp4"] = str(screen_info["path"])
                    if screen_info.get("start_mono_s") is not None:
                        vid_out["video_start_mono_s"] = screen_info["start_mono_s"]
                    if screen_info.get("start_wall_utc_iso") is not None:
                        vid_out["video_start_wall_utc_iso"] = screen_info["start_wall_utc_iso"]
                else:
                    vid_out.pop("screen_mp4", None)
                    vid_out.pop("video_start_mono_s", None)
                    vid_out.pop("video_start_wall_utc_iso", None)
            replay_info = video_arch.get("replay_mp4")
            if isinstance(replay_info, Mapping):
                replay_ok = (
                    bool(replay_info.get("path"))
                    and replay_info.get("created") is not False
                    and not replay_info.get("error")
                )
                if replay_ok:
                    vid_out["replay_mp4"] = str(replay_info["path"])
                else:
                    vid_out.pop("replay_mp4", None)
            if vid_out:
                manifest_extra["video"] = vid_out
            else:
                manifest_extra.pop("video", None)
            manifest_extra["video_archive"] = _sanitize_json(video_arch)

        if isinstance(meta_dict.get("acquisition_config"), Mapping):
            manifest_extra["acquisition_config"] = _sanitize_json(meta_dict["acquisition_config"])
        if isinstance(meta_dict.get("run_info"), Mapping):
            manifest_extra["run_info"] = _sanitize_json(meta_dict["run_info"])

    final_game_state = game_state if game_state is not None else session.game_state
    return write_gteg(
        target,
        session.raw_eeg,
        session.timestamps,
        final_events,
        manifest_extra=manifest_extra,
        alpha_10hz=alpha_arr,
        game_state=final_game_state,
        counters_u32=session.counters_u32,
        extra_members=session.extra_members,
    )


class RawEegLogger(gp.INode):
    """Upstream unfiltered 17-channel logger delegating raw capture to ChatGPT's ``RawRecorder``.

    Strips any ``Constants.ChannelRoles.TIMESTAMP`` column first via ``channel_roles``
    and asserts remaining width ``== 17``. Delegates every raw frame directly to
    ``eeg_recording.RawRecorder.capture(block[:, :8], block[:, 8:17], time.monotonic())``,
    exposes read-only ``.recorder``, maintains a lightweight thread-safe ``.snapshot()``,
    and on ``stop()`` / ``close()`` seals and finalizes the `.gteg` archive before
    materializing lossless ``%.9g`` ``raw_eeg.csv`` from the saved `.gteg`.
    """

    def __init__(
        self,
        csv_path: str | Path,
        *,
        gteg_path: str | Path | None = None,
        sampling_rate: float = SAMPLING_RATE_HZ,
        serial: Optional[str] = None,
        simulated: bool = False,
        test_signal: bool = False,
        **kwargs: Any,
    ):
        input_ports = kwargs.pop(
            "input_ports",
            [gp.IPort.Configuration(name=PORT_IN, timing=gp.Constants.Timing.INHERITED)],
        )
        super().__init__(input_ports=input_ports, **kwargs)
        self._csv_path: Path = Path(csv_path)
        if gteg_path is not None:
            resolved_gteg = Path(gteg_path)
        else:
            parent_name = self._csv_path.parent.name or self._csv_path.stem
            resolved_gteg = self._csv_path.parent / f"{parent_name}.gteg"
        if resolved_gteg.suffix.lower() != ".gteg":
            resolved_gteg = resolved_gteg.with_suffix(".gteg")
        self._gteg_path: Path = resolved_gteg
        self._sampling_rate: float = float(sampling_rate)
        self._serial: Optional[str] = serial
        self._simulated: bool = bool(simulated)
        self._test_signal: bool = bool(test_signal)

        self._recorder: RawRecorder = RawRecorder(sample_rate=self._sampling_rate)
        self._saved_gteg_path: Optional[Path] = None
        self._keep_indices: Optional[list[int]] = None

        self._lock = threading.Lock()
        self._writer_started: bool = False
        self._writer_stopped: bool = False
        self._write_error: Optional[Exception] = None

        # Live QC & sample-clock snapshot state (single source of truth)
        self._total_samples: int = 0
        self._valid_samples: int = 0
        self._frame_count: int = 0
        self._first_frame_mono_s: Optional[float] = None
        self._first_frame_samples: int = 0
        self._last_frame_mono_s: Optional[float] = None
        self._last_valid_frame_mono_s: Optional[float] = None
        self._last_frame_wall_iso: Optional[str] = None
        self._recent_frames: deque[tuple[float, int]] = deque(maxlen=125)

        self._invalid_count: int = 0
        self._driver_gap_fill_count: int = 0
        self._underrun_zero_frame_count: int = 0
        self._counter_gap_events: int = 0
        self._counter_missing_samples: int = 0
        self._counter_non_monotonic: int = 0
        self._last_nonzero_counter: Optional[float] = None
        self._last_counter: Optional[float] = None
        self._last_validation: Optional[float] = None
        self._last_battery_pct: Optional[float] = None
        self._bytes_written: int = 0

    @property
    def recorder(self) -> RawRecorder:
        """Read-only handle to the underlying ``eeg_recording.RawRecorder``."""
        return self._recorder

    @property
    def gteg_path(self) -> Path:
        return self._gteg_path

    @property
    def saved_gteg_path(self) -> Optional[Path]:
        return self._saved_gteg_path

    def set_serial(self, serial: Optional[str]) -> None:
        self._serial = serial

    def _reset_counters(self) -> None:
        self._total_samples = 0
        self._frame_count = 0
        self._first_frame_mono_s = None
        self._first_frame_samples = 0
        self._last_frame_mono_s = None
        self._last_valid_frame_mono_s: Optional[float] = None
        self._last_frame_wall_iso = None
        self._recent_frames.clear()
        self._valid_samples = 0
        self._invalid_count = 0
        self._driver_gap_fill_count = 0
        self._underrun_zero_frame_count = 0
        self._counter_gap_events = 0
        self._counter_missing_samples = 0
        self._counter_non_monotonic = 0
        self._last_nonzero_counter = None
        self._last_counter = None
        self._last_validation = None
        self._last_battery_pct = None
        self._bytes_written = 0

    def _start_recorder(self) -> None:
        with self._lock:
            if self._writer_started and not self._writer_stopped:
                return
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._gteg_path.parent.mkdir(parents=True, exist_ok=True)
            self._recorder.start(
                self._gteg_path,
                simulated=self._simulated,
                test_signal=self._test_signal,
                serial=self._serial,
                overwrite=True,
            )
            self._saved_gteg_path = None
            self._write_error = None
            self._writer_started = True
            self._writer_stopped = False

    def _materialize_raw_csv_from_gteg(self, saved_gteg: Optional[Path]) -> None:
        """Materialize lossless ``%.9g`` ``raw_eeg.csv`` from the ``RawRecorder``-saved `.gteg`."""
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._csv_path.with_name(
            f".{self._csv_path.name}.tmp.{os.getpid()}.{time.monotonic_ns()}"
        )

        try:
            if saved_gteg is None or not saved_gteg.is_file():
                with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
                    fh.write(",".join(RAW_CSV_COLUMNS) + "\n")
                    fh.flush()
                os.replace(tmp_path, self._csv_path)
                return

            session = read_gteg(saved_gteg, verify_checksums=False)
            raw = session.raw_eeg  # float32 (N, 17)
            stamps = session.timestamps  # float64 (N, 2) -> [frame_id, arrival_mono_s]
            manifest = session.manifest

            start_wall_dt = _parse_iso_utc(manifest.get("start_wall_utc_iso"))
            start_mono_val = manifest.get("start_mono_s")
            start_mono = (
                float(start_mono_val)
                if start_mono_val is not None and math.isfinite(float(start_mono_val))
                else None
            )
            fallback_wall_iso = (
                str(manifest.get("start_wall_utc_iso"))
                if manifest.get("start_wall_utc_iso")
                else _utc_iso_ms()
            )

            wall_cache: dict[int, tuple[str, str]] = {}
            total_bytes = 0
            n_rows = int(raw.shape[0])

            with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
                header = ",".join(RAW_CSV_COLUMNS) + "\n"
                fh.write(header)
                total_bytes += len(header.encode("utf-8"))

                chunk_lines: list[str] = []
                for idx in range(n_rows):
                    raw_fid = float(stamps[idx, 0])
                    f_id = int(round(raw_fid)) if math.isfinite(raw_fid) else idx
                    cached = wall_cache.get(f_id)
                    if cached is None:
                        mono_s = float(stamps[idx, 1])
                        mono_str = f"{mono_s:.6f}"
                        if start_wall_dt is not None and start_mono is not None and math.isfinite(mono_s):
                            wall_dt = start_wall_dt + timedelta(seconds=(mono_s - start_mono))
                            wall_iso = wall_dt.isoformat(timespec="milliseconds")
                        else:
                            wall_iso = fallback_wall_iso
                        cached = (mono_str, wall_iso)
                        wall_cache[f_id] = cached
                    mono_str, wall_iso = cached

                    row = raw[idx]
                    parts = [str(idx), str(f_id), mono_str, wall_iso]
                    for col_i in range(15):
                        parts.append(_fmt_float32_lossless(float(row[col_i])))
                    parts.append(_fmt_int_or_float32(float(row[COUNTER_INDEX])))
                    parts.append(_fmt_int_or_float32(float(row[VALIDATION_INDEX])))
                    chunk_lines.append(",".join(parts) + "\n")

                    if len(chunk_lines) >= 1000:
                        payload = "".join(chunk_lines)
                        fh.write(payload)
                        total_bytes += len(payload.encode("utf-8"))
                        chunk_lines.clear()

                if chunk_lines:
                    payload = "".join(chunk_lines)
                    fh.write(payload)
                    total_bytes += len(payload.encode("utf-8"))
                fh.flush()

            os.replace(tmp_path, self._csv_path)
            with self._lock:
                self._bytes_written = total_bytes
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def start(self) -> None:
        with self._lock:
            self._reset_counters()
        self._start_recorder()
        try:
            super().start()
        except ValueError as exc:
            # Allow standalone unit-test calls to start() outside a gp.Pipeline
            # where INHERITED port timing has not been resolved by a connected upstream port.
            if "INHERITED timing not allowed" not in str(exc):
                raise

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        ctx = port_context_in[PORT_IN]
        roles = ctx.get(gp.Constants.Keys.CHANNEL_ROLES)
        channel_count = ctx.get(gp.Constants.Keys.CHANNEL_COUNT)
        if roles is not None:
            keep = [
                idx
                for idx, role in enumerate(roles)
                if role != gp.Constants.ChannelRoles.TIMESTAMP
            ]
        elif channel_count is not None:
            keep = list(range(int(channel_count)))
        else:
            raise ValueError("RawEegLogger requires channel_count in input context.")

        if len(keep) != EXPECTED_CHANNEL_COUNT:
            raise ValueError(
                f"RawEegLogger expected exactly {EXPECTED_CHANNEL_COUNT} non-TIMESTAMP "
                f"channels, got {len(keep)} (roles={roles})."
            )
        self._keep_indices = keep
        return super().setup(data, port_context_in)

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        block = data.get(PORT_IN)
        if block is None:
            return {}
        arr = np.asarray(block)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = int(arr.shape[0])
        if n == 0:
            return {}

        # Propagate any RawRecorder spool / writer failure immediately.
        rec_err = self._recorder.error
        with self._lock:
            if rec_err and self._write_error is None:
                self._write_error = OSError(rec_err)
            err = self._write_error
            started = self._writer_started
            stopped = self._writer_stopped
        if err is not None:
            raise err
        if not started and not stopped:
            self._start_recorder()

        if self._keep_indices is None:
            if arr.shape[1] != EXPECTED_CHANNEL_COUNT:
                raise ValueError(
                    f"RawEegLogger expected width {EXPECTED_CHANNEL_COUNT}, got {arr.shape[1]}."
                )
            self._keep_indices = list(range(EXPECTED_CHANNEL_COUNT))

        raw_slice = arr[:, self._keep_indices]
        if raw_slice.shape[1] != EXPECTED_CHANNEL_COUNT:
            raise ValueError(
                f"RawEegLogger sliced width mismatch: expected {EXPECTED_CHANNEL_COUNT}, "
                f"got {raw_slice.shape[1]}."
            )
        eeg_f32 = np.ascontiguousarray(raw_slice[:, :8], dtype=np.float32)
        tel_exact = np.ascontiguousarray(raw_slice[:, 8:17])

        # Unified time.monotonic() basis matching eeg_recording.RawRecorder.start()
        mono_s = float(time.monotonic())
        wall_iso = _utc_iso_ms()

        # Delegate raw 17-channel capture preserving full integer/float64 counter precision
        self._recorder.capture(eeg_f32, tel_exact, mono_s)

        post_err = self._recorder.error
        if post_err:
            exc = OSError(post_err)
            with self._lock:
                if self._write_error is None:
                    self._write_error = exc
            raise exc

        cnt_col = np.asarray(raw_slice[:, COUNTER_INDEX], dtype=np.float64)
        val_col = np.asarray(raw_slice[:, VALIDATION_INDEX], dtype=np.float64)
        bat_col = np.asarray(raw_slice[:, BATTERY_INDEX], dtype=np.float64)
        eeg_finite_rows = np.isfinite(eeg_f32).all(axis=1)

        with self._lock:
            self._frame_count += 1
            self._total_samples += n
            if self._first_frame_mono_s is None:
                self._first_frame_mono_s = mono_s
                self._first_frame_samples = n
            self._last_frame_mono_s = mono_s
            self._last_frame_wall_iso = wall_iso
            self._recent_frames.append((mono_s, n))
            # RawRecorder binary spool size: 17 * float32 (68 B) + 2 * float64 (16 B) = 84 B/sample
            self._bytes_written = self._total_samples * 84

            valid_in_frame = 0
            for i in range(n):
                cnt = float(cnt_col[i])
                val = float(val_col[i])
                bat = float(bat_col[i])

                row_valid = (
                    val == 1.0
                    and math.isfinite(cnt)
                    and cnt >= 0.0
                    and bool(eeg_finite_rows[i])
                )
                if not row_valid:
                    self._invalid_count += 1
                    if val != 1.0 and cnt == 0.0:
                        self._underrun_zero_frame_count += 1
                    else:
                        self._driver_gap_fill_count += 1
                else:
                    valid_in_frame += 1

                # Counter diff math strictly excludes counter == 0 underrun frames (val != 1.0)
                # while retaining valid counter == 0 (DemoHeadset start or uint32 rollover).
                if math.isfinite(cnt) and (cnt > 0.0 or (cnt == 0.0 and val == 1.0)):
                    if self._last_nonzero_counter is not None:
                        raw_dc = cnt - self._last_nonzero_counter
                        if raw_dc <= 0.0:
                            is_rollover = (
                                self._last_nonzero_counter >= (2**32 - 10_000)
                                and cnt < 10_000
                            )
                            if is_rollover:
                                dc = raw_dc + float(2**32)
                            else:
                                self._counter_non_monotonic += 1
                                dc = raw_dc
                        else:
                            dc = raw_dc
                        if dc > 1.0:
                            self._counter_gap_events += 1
                            self._counter_missing_samples += int(round(dc - 1.0))
                    self._last_nonzero_counter = cnt

                if math.isfinite(cnt):
                    self._last_counter = cnt
                if math.isfinite(val):
                    self._last_validation = val
                if math.isfinite(bat):
                    self._last_battery_pct = bat

            if valid_in_frame > 0:
                self._valid_samples += valid_in_frame
                self._last_valid_frame_mono_s = mono_s

        return {}

    def _drain_and_close(self) -> None:
        with self._lock:
            if not self._writer_started or self._writer_stopped:
                err = self._write_error
                if err is not None:
                    raise err
                return
            self._writer_stopped = True

        pre_err = self._recorder.error
        self._recorder.seal()

        saved_gteg: Optional[Path] = None
        try:
            saved_gteg = self._recorder.stop(overwrite=True)
            self._saved_gteg_path = saved_gteg
            self._materialize_raw_csv_from_gteg(saved_gteg)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._write_error is None:
                    self._write_error = exc

        if pre_err:
            with self._lock:
                if self._write_error is None:
                    self._write_error = OSError(pre_err)

        with self._lock:
            err = self._write_error
        if err is not None:
            raise err

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self._drain_and_close()

    def close(self) -> None:
        """Idempotently seal/finalize ``RawRecorder``, materialize ``raw_eeg.csv``, and propagate errors."""
        self._drain_and_close()

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe live QC and sample-counter snapshot."""
        rec_err = self._recorder.error
        with self._lock:
            if rec_err and self._write_error is None:
                self._write_error = OSError(rec_err)
            total = self._total_samples
            frames = self._frame_count
            t0 = self._first_frame_mono_s
            t1 = self._last_frame_mono_s
            obs_rate: Optional[float] = None
            if frames >= 2 and t0 is not None and t1 is not None and t1 > t0:
                obs_rate = (total - self._first_frame_samples) / (t1 - t0)

            recent_rate: Optional[float] = None
            if len(self._recent_frames) >= 2:
                rt0, rn0 = self._recent_frames[0]
                rt1, _ = self._recent_frames[-1]
                if rt1 > rt0:
                    r_total = sum(cnt for _, cnt in self._recent_frames)
                    recent_rate = (r_total - rn0) / (rt1 - rt0)

            invalid_pct = (100.0 * self._invalid_count / total) if total > 0 else 0.0
            valid_pct = 100.0 - invalid_pct if total > 0 else 0.0

            return {
                "total_samples": total,
                "valid_samples": self._valid_samples,
                "sample_count": total,
                "frame_count": frames,
                "first_frame_mono_s": t0,
                "last_frame_mono_s": t1,
                "last_valid_frame_mono_s": self._last_valid_frame_mono_s,
                "last_arrival_mono_s": t1,
                "last_frame_wall_utc_iso": self._last_frame_wall_iso,
                "observed_rate_hz": obs_rate,
                "recent_rate_hz": recent_rate,
                "battery_pct": self._last_battery_pct,
                "last_counter": self._last_counter,
                "last_validation": self._last_validation,
                "invalid_count": self._invalid_count,
                "invalid_pct": invalid_pct,
                "valid_pct": valid_pct,
                "driver_gap_fill_count": self._driver_gap_fill_count,
                "underrun_zero_frame_count": self._underrun_zero_frame_count,
                "counter_gap_events": self._counter_gap_events,
                "counter_missing_samples": self._counter_missing_samples,
                "counter_non_monotonic": self._counter_non_monotonic,
                "bytes_written": self._bytes_written,
                "write_error": self._write_error,
            }


# ---------------------------------------------------------------------------
# Node 2: LiveAlphaPowerNode(gp.IONode) — Sample-Count-Driven 10 Hz Alpha
# ---------------------------------------------------------------------------


class LiveAlphaPowerNode(gp.IONode):
    """Sample-count-driven 10 Hz (25-sample hop, 95% overlap) posterior alpha power node.

    Receives a single 5-channel port ``[PO7, Oz, PO8, Counter, Validation]`` from
    ``Router["ALPHA_IN"]`` strictly upstream of all display filters. Outputs a 3-channel
    ``SYNC`` stream ``[PO7, Oz, PO8]`` (``uV^2`` at ``10.0 Hz``) with ``decimation_factor=1``.

    Returns ``None`` during the initial 500-sample warmup, post-gap reset warmup, and
    between 25-sample hops. Resets cleanly on ``validation != 1.0``, ``counter <= 0``,
    non-finite values, or counter jumps (retaining a valid finite post-jump sample as
    sample 1 of the new segment). Writes every estimate to ``live_alpha_10hz.csv``.
    """

    WIN_SAMPLES: int = 500
    HOP_SAMPLES: int = 25
    LABELS: tuple[str, ...] = POSTERIOR_LABELS

    def __init__(
        self,
        csv_path: str | Path | None = None,
        win_samples: int = WIN_SAMPLES,
        hop_samples: int = HOP_SAMPLES,
        sampling_rate: float = SAMPLING_RATE_HZ,
        **kwargs: Any,
    ):
        if win_samples < 2:
            raise ValueError("win_samples must be >= 2.")
        if hop_samples < 1:
            raise ValueError("hop_samples must be >= 1.")

        input_ports = kwargs.pop(
            "input_ports",
            [gp.IPort.Configuration(name=PORT_IN, timing=gp.Constants.Timing.INHERITED)],
        )
        output_ports = kwargs.pop(
            "output_ports",
            [gp.OPort.Configuration(name=PORT_OUT, timing=gp.Constants.Timing.SYNC)],
        )
        # Never pass decimation_factor=25; count exact samples row-by-row inside step().
        kwargs.pop("decimation_factor", None)
        super().__init__(
            input_ports=input_ports,
            output_ports=output_ports,
            decimation_factor=1,
            **kwargs,
        )

        self._csv_path: Optional[Path] = Path(csv_path) if csv_path is not None else None
        self._win_samples: int = int(win_samples)
        self._hop_samples: int = int(hop_samples)
        self._fs: float = float(sampling_rate)
        self._keep_indices: Optional[list[int]] = None

        self._lock = threading.Lock()
        self._queue: queue.Queue[Optional[tuple[Any, ...]]] = queue.Queue()
        self._writer_thread: Optional[threading.Thread] = None
        self._file: Optional[Any] = None
        self._writer_started: bool = False
        self._writer_stopped: bool = False
        self._write_error: Optional[Exception] = None

        # Sample-count-driven rolling window state
        self._buf: deque[np.ndarray] = deque(maxlen=self._win_samples)
        self._idx_buf: deque[int] = deque(maxlen=self._win_samples)
        self._segment_id: int = 1
        self._last_buf_counter: Optional[float] = None
        self._segment_has_emitted: bool = False
        self._samples_since_emit: int = 0
        self._last_emit_end_idx: Optional[int] = None
        self._total_samples_seen: int = 0
        self._estimate_count: int = 0
        self._last_alpha_uv2: Optional[tuple[float, float, float]] = None
        self._segment_origin_s: Optional[float] = None
        self._segment_sample_offset: int = 0
        self._last_sample_mono_s: Optional[float] = None

    def _reset_state(self) -> None:
        self._buf = deque(maxlen=self._win_samples)
        self._idx_buf = deque(maxlen=self._win_samples)
        self._segment_id = 1
        self._last_buf_counter = None
        self._segment_has_emitted = False
        self._samples_since_emit = 0
        self._last_emit_end_idx = None
        self._total_samples_seen = 0
        self._estimate_count = 0
        self._last_alpha_uv2 = None
        self._segment_origin_s = None
        self._segment_sample_offset = 0
        self._last_sample_mono_s = None

    def _start_writer(self) -> None:
        if self._csv_path is None:
            return
        with self._lock:
            if self._writer_started and not self._writer_stopped:
                return
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self._csv_path, "w", encoding="utf-8", newline="")
            fh.write(",".join(LIVE_ALPHA_CSV_COLUMNS) + "\n")
            fh.flush()
            self._file = fh
            self._queue = queue.Queue()
            self._write_error = None
            self._writer_started = True
            self._writer_stopped = False
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="LiveAlphaPowerWriter",
                daemon=True,
            )
            self._writer_thread.start()

    def _write_row(self, record: tuple[Any, ...]) -> None:
        assert self._file is not None
        (
            est_idx,
            seg_id,
            win_start_idx,
            win_end_idx,
            delta_in_seg,
            mono_s,
            p_po7,
            p_oz,
            p_po8,
        ) = record
        delta_str = "" if delta_in_seg is None else str(int(delta_in_seg))
        line = (
            f"{est_idx},{seg_id},{win_start_idx},{win_end_idx},{delta_str},"
            f"{mono_s:.6f},{p_po7:.9g},{p_oz:.9g},{p_po8:.9g}\n"
        )
        self._file.write(line)

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                self._write_row(item)
            if self._file is not None and not self._file.closed:
                self._file.flush()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._write_error is None:
                    self._write_error = exc
        finally:
            try:
                if self._file is not None and not self._file.closed:
                    self._file.flush()
                    self._file.close()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if self._write_error is None:
                        self._write_error = exc

    def start(self) -> None:
        with self._lock:
            self._reset_state()
        self._start_writer()
        try:
            super().start()
        except ValueError as exc:
            # Allow standalone unit-test calls to start() outside a gp.Pipeline
            # where INHERITED port timing has not been resolved by a connected upstream port.
            if "INHERITED timing not allowed" not in str(exc):
                raise

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        port_context_out = super().setup(data, port_context_in)
        ctx_in = port_context_in[PORT_IN]

        roles = ctx_in.get(gp.Constants.Keys.CHANNEL_ROLES)
        channel_count = ctx_in.get(gp.Constants.Keys.CHANNEL_COUNT)
        if roles is not None:
            keep = [
                idx
                for idx, role in enumerate(roles)
                if role != gp.Constants.ChannelRoles.TIMESTAMP
            ]
        elif channel_count is not None:
            keep = list(range(int(channel_count)))
        else:
            raise ValueError("LiveAlphaPowerNode requires channel_count in input context.")

        if len(keep) != 5:
            raise ValueError(
                f"LiveAlphaPowerNode expects 5 input channels [PO7, Oz, PO8, Counter, Validation], "
                f"got {len(keep)}."
            )
        self._keep_indices = keep

        sr = ctx_in.get(gp.Constants.Keys.SAMPLING_RATE)
        if sr is not None and float(sr) > 0.0:
            self._fs = float(sr)

        with self._lock:
            self._reset_state()

        ctx_out = port_context_out[PORT_OUT]
        ctx_out[gp.Constants.Keys.CHANNEL_COUNT] = 3
        ctx_out[gp.Constants.Keys.SAMPLING_RATE] = self._fs / float(self._hop_samples)
        ctx_out[gp.Constants.Keys.FRAME_SIZE] = 1
        ctx_out[gp.Constants.Keys.CHANNEL_LABELS] = list(self.LABELS)
        ctx_out[gp.Constants.Keys.CHANNEL_UNITS] = ["uV^2", "uV^2", "uV^2"]
        ctx_out[gp.Constants.Keys.CHANNEL_ROLES] = [gp.Constants.ChannelRoles.SIGNAL] * 3

        # Clear inherited per-channel/rate metadata that no longer matches the 3-ch 10 Hz output.
        for stale_key in (
            gp.Constants.Keys.SAMPLING_RATE_EXACT,
            gp.Constants.Keys.FRAME_RATE,
            gp.Constants.Keys.SPECTRUM_WINDOW,
            gp.Constants.Keys.CHANNEL_TYPES,
            gp.Constants.Keys.CHANNEL_GAINS,
            gp.Constants.Keys.CHANNEL_OFFSETS,
            gp.Constants.Keys.CHANNEL_CLIPPING,
            gp.Constants.Keys.CHANNEL_FILTERS,
            gp.Constants.Keys.MONTAGE_SYSTEM,
        ):
            ctx_out.pop(stale_key, None)

        return port_context_out

    def step(self, data: dict[str, np.ndarray]) -> Optional[dict[str, np.ndarray]]:
        block = data.get(PORT_IN)
        if block is None:
            return None
        arr = np.asarray(block)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = int(arr.shape[0])
        if n == 0:
            return None

        with self._lock:
            err = self._write_error
            started = self._writer_started
            stopped = self._writer_stopped
        if err is not None:
            raise err
        if self._csv_path is not None and not started and not stopped:
            self._start_writer()

        if self._keep_indices is None:
            if arr.shape[1] != 5:
                raise ValueError(
                    f"LiveAlphaPowerNode expects 5 input columns [PO7, Oz, PO8, Counter, Validation], "
                    f"got {arr.shape[1]}."
                )
            self._keep_indices = [0, 1, 2, 3, 4]

        sliced = arr[:, self._keep_indices]
        mono_now = float(time.monotonic())
        dt_sample = 1.0 / float(self._fs)
        block_start_mono = mono_now - float(n - 1) * dt_sample
        if (
            self._last_sample_mono_s is not None
            and block_start_mono < self._last_sample_mono_s + dt_sample
        ):
            block_start_mono = self._last_sample_mono_s + dt_sample
        emitted_rows: list[list[float]] = []

        for r in range(n):
            sample_idx = self._total_samples_seen
            self._total_samples_seen += 1
            sample_mono_s = block_start_mono + float(r) * dt_sample
            self._last_sample_mono_s = sample_mono_s

            eeg = np.asarray(sliced[r, :3], dtype=np.float64)
            cnt = float(sliced[r, 3])
            val = float(sliced[r, 4])

            # 1. Validity / underrun / non-finite gate
            if not math.isfinite(val) or val != 1.0 or not math.isfinite(cnt) or cnt < 0.0 or not np.all(np.isfinite(eeg)):
                if len(self._buf) > 0:
                    self._segment_id += 1
                self._buf.clear()
                self._idx_buf.clear()
                self._last_buf_counter = None
                self._segment_has_emitted = False
                self._samples_since_emit = 0
                self._last_emit_end_idx = None
                self._segment_origin_s = None
                self._segment_sample_offset = 0
                continue

            # 2. Counter continuity gate (checked strictly when len(buf) > 0, allowing uint32 wrap).
            if len(self._buf) > 0 and self._last_buf_counter is not None:
                raw_dc = cnt - self._last_buf_counter
                is_rollover = (
                    self._last_buf_counter >= (2**32 - 10_000)
                    and cnt < 10_000
                    and ((cnt + float(2**32)) - self._last_buf_counter) == 1.0
                )
                if raw_dc != 1.0 and not is_rollover:
                    self._segment_id += 1
                    self._buf.clear()
                    self._idx_buf.clear()
                    self._segment_has_emitted = False
                    self._samples_since_emit = 0
                    self._last_emit_end_idx = None
                    self._segment_origin_s = None
                    self._segment_sample_offset = 0

            # 3. Append valid finite sample
            self._buf.append(eeg)
            self._idx_buf.append(sample_idx)
            self._last_buf_counter = cnt
            if self._segment_has_emitted:
                self._samples_since_emit += 1

            # 4. Exact sample-count emission trigger (first at 500, then every 25 samples)
            if len(self._buf) == self._win_samples and (
                not self._segment_has_emitted or self._samples_since_emit == self._hop_samples
            ):
                win = np.asarray(self._buf, dtype=np.float64)
                p_po7 = _compute_alpha_power_uv2(win[:, 0], self._fs)
                p_oz = _compute_alpha_power_uv2(win[:, 1], self._fs)
                p_po8 = _compute_alpha_power_uv2(win[:, 2], self._fs)

                win_start_idx = int(self._idx_buf[0])
                win_end_idx = int(sample_idx)
                delta_in_seg = (
                    None
                    if self._last_emit_end_idx is None
                    else int(win_end_idx - self._last_emit_end_idx)
                )

                self._segment_has_emitted = True
                self._samples_since_emit = 0
                self._last_emit_end_idx = win_end_idx

                est_idx = self._estimate_count
                self._estimate_count += 1

                with self._lock:
                    self._last_alpha_uv2 = (p_po7, p_oz, p_po8)

                if self._csv_path is not None:
                    self._queue.put(
                        (
                            est_idx,
                            self._segment_id,
                            win_start_idx,
                            win_end_idx,
                            delta_in_seg,
                            sample_mono_s,
                            p_po7,
                            p_oz,
                            p_po8,
                        )
                    )
                emitted_rows.append([p_po7, p_oz, p_po8])

        if not emitted_rows:
            return None

        return {PORT_OUT: np.asarray(emitted_rows, dtype=gp.Constants.DATA_TYPE)}

    def _drain_and_close(self) -> None:
        if self._csv_path is None:
            return
        with self._lock:
            if not self._writer_started or self._writer_stopped:
                err = self._write_error
                if err is not None:
                    raise err
                return
            self._writer_stopped = True
            thread = self._writer_thread
            self._writer_thread = None

        if thread is not None:
            self._queue.put(None)
            thread.join(timeout=5.0)
            if thread.is_alive():
                with self._lock:
                    if self._write_error is None:
                        self._write_error = TimeoutError(
                            "LiveAlphaPowerNode writer thread did not finish within 5.0 s."
                        )

        if self._file is not None and not self._file.closed:
            try:
                self._file.flush()
                self._file.close()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if self._write_error is None:
                        self._write_error = exc

        with self._lock:
            err = self._write_error
        if err is not None:
            raise err

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self._drain_and_close()

    def close(self) -> None:
        """Idempotently drain live alpha CSV writer and propagate any write error."""
        self._drain_and_close()

    def snapshot(self) -> dict[str, Any]:
        """Return thread-safe summary of live alpha estimation progress."""
        with self._lock:
            return {
                "estimate_count": self._estimate_count,
                "segment_id": self._segment_id,
                "buffer_fill": len(self._buf),
                "win_samples": self._win_samples,
                "hop_samples": self._hop_samples,
                "last_alpha_uv2": self._last_alpha_uv2,
                "write_error": self._write_error,
            }


# ---------------------------------------------------------------------------
# Widget 1: PosteriorScrollingScope(gp.Scope) — 10 s 8-Ch EEG Scrolling Scope
# ---------------------------------------------------------------------------


class PosteriorScrollingScope(gp.Scope):
    """True right-to-left scrolling 8-channel µV EEG scope with posterior highlights.

    Highlights ``PO7`` (cyan), ``Oz`` (gold), and ``PO8`` (coral) with thicker lines and
    a borderless translucent horizontal band, renders scrolling vertical cue markers,
    and hosts the top protocol banner, amplitude scale selector, and single-shot Start button.
    """

    AMPLITUDE_PRESETS: tuple[float, ...] = (25.0, 50.0, 100.0, 200.0)
    POSTERIOR_STYLE: dict[int, tuple[str, float]] = {
        5: ("#00D4FF", 2.2),  # PO7
        6: ("#FFD166", 2.5),  # Oz
        7: ("#FF5C8A", 2.2),  # PO8
    }
    OTHER_STYLE: tuple[str, float] = ("#94A3B8", 1.2)

    def __init__(
        self,
        time_window: float = 10.0,
        amplitude_limit: float = 50.0,
        on_start_protocol: Optional[Callable[[], None]] = None,
        name: str = "Live 8-Ch EEG (10 s Scrolling, µV)",
        refresh_rate: float = 20.0,
        **kwargs: Any,
    ):
        input_ports = kwargs.pop(
            "input_ports",
            [gp.IPort.Configuration(name=PORT_IN, timing=gp.Constants.Timing.INHERITED)],
        )
        super().__init__(
            input_ports=input_ports,
            name=name,
            refresh_rate=refresh_rate,
            **kwargs,
        )

        self._time_window: float = float(time_window)
        self._amplitude_limit: float = float(amplitude_limit)
        self._on_start_protocol: Optional[Callable[[], None]] = on_start_protocol

        self._lock = threading.Lock()
        self._sampling_rate: float = SAMPLING_RATE_HZ
        self._channel_count: int = EEG_CHANNEL_COUNT
        self._buf_len: int = max(2, int(round(self._time_window * self._sampling_rate)))
        self._ring: Optional[np.ndarray] = None
        self._write_pos: int = 0
        self._filled: int = 0
        self._latest_sample_index: int = 0
        self._new_data: bool = False
        self._event_markers: list[dict[str, Any]] = []

        self._banner: Optional[Any] = None
        self._phase_label: Optional[Any] = None
        self._start_button: Optional[Any] = None
        self._amp_buttons: dict[float, Any] = {}
        self._protocol_triggered: bool = False
        self._posterior_region: Optional[Any] = None

        if self.widget is not None:
            self._build_banner()

    def _build_banner(self) -> None:
        from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

        banner = QWidget()
        layout = QHBoxLayout(banner)
        layout.setContentsMargins(6, 2, 6, 4)
        layout.setSpacing(8)

        phase_label = QLabel("PREVIEW — Waiting for live EEG samples...")
        phase_label.setStyleSheet(
            "QLabel { background-color: #1E293B; color: #E2E8F0; font-weight: 600; "
            "padding: 5px 10px; border-radius: 4px; font-size: 13px; }"
        )
        layout.addWidget(phase_label, stretch=1)

        scale_lbl = QLabel("Scale:")
        scale_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        layout.addWidget(scale_lbl)

        for preset in self.AMPLITUDE_PRESETS:
            btn = QPushButton(f"±{preset:g} µV")
            btn.setCheckable(True)
            btn.setChecked(math.isclose(preset, self._amplitude_limit, rel_tol=1e-6))
            btn.clicked.connect(self._make_amp_callback(preset))
            layout.addWidget(btn)
            self._amp_buttons[preset] = btn

        start_btn = QPushButton("Start 60 s EO/EC Check")
        start_btn.setEnabled(False)
        start_btn.setToolTip("Waiting for >= 250 live samples (1.0 s) before starting.")
        start_btn.setStyleSheet(
            "QPushButton { background-color: #2563EB; color: #FFFFFF; font-weight: 700; "
            "padding: 6px 14px; border-radius: 4px; font-size: 13px; }"
            "QPushButton:disabled { background-color: #334155; color: #94A3B8; }"
            "QPushButton:hover:!disabled { background-color: #1D4ED8; }"
        )
        start_btn.clicked.connect(_weak_slot(self._handle_start_clicked))
        layout.addWidget(start_btn)

        self._banner = banner
        self._phase_label = phase_label
        self._start_button = start_btn
        self._layout.insertWidget(0, banner)

    def _make_amp_callback(self, preset: float) -> Callable[[], None]:
        weak_self = weakref.ref(self)

        def _cb() -> None:
            inst = weak_self()
            if inst is not None:
                inst.set_amplitude_limit(preset)

        return _cb

    def _handle_start_clicked(self) -> None:
        if self._protocol_triggered:
            return
        if self._on_start_protocol is not None:
            self._on_start_protocol()

    def set_start_callback(self, callback: Callable[[], None]) -> None:
        self._on_start_protocol = callback

    def set_amplitude_limit(self, amp_uv: float) -> None:
        with self._lock:
            self._amplitude_limit = float(amp_uv)
            self._new_data = True
        for preset, btn in self._amp_buttons.items():
            btn.setChecked(math.isclose(preset, amp_uv, rel_tol=1e-6))
        if self._plot_item is not None and self._curves is not None:
            self.set_labels(
                "Time relative to now (s)",
                f"Channels (±{self._amplitude_limit:g} µV / lane)",
            )

    def set_phase_banner(self, text: str, bg_hex: str = "#1E293B", fg_hex: str = "#F8FAFC") -> None:
        if self._phase_label is not None:
            self._phase_label.setText(text)
            self._phase_label.setStyleSheet(
                f"QLabel {{ background-color: {bg_hex}; color: {fg_hex}; font-weight: 700; "
                "padding: 5px 10px; border-radius: 4px; font-size: 13px; }"
            )

    def set_start_enabled(self, enabled: bool, tooltip: str = "") -> None:
        if self._start_button is not None and not self._protocol_triggered:
            self._start_button.setEnabled(bool(enabled))
            if tooltip:
                self._start_button.setToolTip(tooltip)

    def mark_protocol_started(self, button_text: str = "Protocol Running...") -> None:
        self._protocol_triggered = True
        if self._start_button is not None:
            self._start_button.setEnabled(False)
            self._start_button.setText(button_text)

    def add_event_marker(self, sample_index: int, label: str, color: str = "#FFD166") -> None:
        """Register a scrolling event marker at ``sample_index`` (GUI thread)."""
        self._event_markers.append(
            {
                "sample_index": int(sample_index),
                "label": str(label),
                "color": str(color),
                "line": None,
            }
        )

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        ctx = port_context_in[PORT_IN]
        sr = float(ctx.get(gp.Constants.Keys.SAMPLING_RATE) or SAMPLING_RATE_HZ)
        ch_count = int(ctx.get(gp.Constants.Keys.CHANNEL_COUNT) or EEG_CHANNEL_COUNT)
        labels = self._resolve_channel_labels(ctx)
        buf_len = max(2, int(round(self._time_window * sr)))

        with self._lock:
            self._sampling_rate = sr
            self._channel_count = ch_count
            self._channel_labels = labels
            self._buf_len = buf_len
            self._ring = np.zeros((buf_len, ch_count), dtype=np.float64)
            self._write_pos = 0
            self._filled = 0
            self._latest_sample_index = 0
            self._new_data = False

        return super().setup(data, port_context_in)

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        block = data.get(PORT_IN)
        if block is None:
            return {}
        arr = np.asarray(block, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = int(arr.shape[0])
        if n == 0:
            return {}

        with self._lock:
            if self._ring is None:
                self._channel_count = int(arr.shape[1])
                self._buf_len = max(2, int(round(self._time_window * self._sampling_rate)))
                self._ring = np.zeros((self._buf_len, self._channel_count), dtype=np.float64)

            ch = min(self._channel_count, int(arr.shape[1]))
            if n >= self._buf_len:
                self._ring[:, :ch] = arr[-self._buf_len :, :ch]
                self._write_pos = 0
                self._filled = self._buf_len
            else:
                end = self._write_pos + n
                if end <= self._buf_len:
                    self._ring[self._write_pos : end, :ch] = arr[:, :ch]
                else:
                    first = self._buf_len - self._write_pos
                    self._ring[self._write_pos :, :ch] = arr[:first, :ch]
                    self._ring[: n - first, :ch] = arr[first:, :ch]
                self._write_pos = end % self._buf_len
                self._filled = min(self._buf_len, self._filled + n)

            self._latest_sample_index += n
            self._new_data = True
        return {}

    def _update(self) -> None:
        if self._plot_item is None:
            return

        with self._lock:
            if not self._new_data or self._ring is None or self._filled == 0:
                return
            buf_len = self._buf_len
            ch_count = self._channel_count
            sr = self._sampling_rate
            amp_limit = self._amplitude_limit
            filled = self._filled
            write_pos = self._write_pos
            latest_idx = self._latest_sample_index
            if filled < buf_len:
                ordered = self._ring[:filled, :].copy()
            else:
                ordered = np.concatenate(
                    (self._ring[write_pos:, :], self._ring[:write_pos, :]),
                    axis=0,
                )
            self._new_data = False

        import pyqtgraph as pg
        from PySide6.QtCore import Qt

        if self._curves is None:
            # Borderless translucent band highlighting posterior lanes PO7/Oz/PO8 (y = 0..3)
            region = pg.LinearRegionItem(
                values=(0.0, 3.0),
                orientation="horizontal",
                movable=False,
                brush=(255, 209, 102, 24),
                pen=pg.mkPen(None),
            )
            region.setZValue(-10)
            self._plot_item.addItem(region)
            self._posterior_region = region

            ticks: list[tuple[float, str]] = []
            for ch_i in range(ch_count):
                color_hex, width_px = self.POSTERIOR_STYLE.get(ch_i, self.OTHER_STYLE)
                pen = pg.mkPen(color=color_hex, width=width_px)
                curve = self.add_curve(pen=pen)
                curve.opts["antialias"] = False

                base_name = self._channel_label(ch_i)
                if ch_i in self.POSTERIOR_STYLE:
                    tick_label = f"★ {base_name} (Ch{ch_i + 1})"
                else:
                    tick_label = f"{base_name} (Ch{ch_i + 1})"
                ticks.append((ch_count - ch_i - 0.5, tick_label))

            self._plot_item.getAxis("left").setTicks([ticks])
            self.set_labels(
                "Time relative to now (s)",
                f"Channels (±{amp_limit:g} µV / lane)",
            )
            self._plot_item.setXRange(-self._time_window, 0.0, padding=0.0)
            self._plot_item.setYRange(0.0, float(ch_count), padding=0.02)

        t_vec = -np.arange(filled, 0, -1, dtype=np.float64) / sr
        denom = max(1e-6, 2.0 * amp_limit)
        for ch_i in range(ch_count):
            lane_center = ch_count - ch_i - 0.5
            scaled = np.clip(ordered[:, ch_i] / denom, -0.49, 0.49)
            y_vec = lane_center + scaled
            self._curves[ch_i].setData(t_vec, y_vec, antialias=False)

        # Update & prune scrolling cue markers
        kept_markers: list[dict[str, Any]] = []
        for mk in self._event_markers:
            x_pos = -(latest_idx - mk["sample_index"]) / sr
            if x_pos < -self._time_window:
                if mk["line"] is not None:
                    self._plot_item.removeItem(mk["line"])
                continue
            if mk["line"] is None:
                line = pg.InfiniteLine(
                    pos=x_pos,
                    angle=90,
                    movable=False,
                    pen=pg.mkPen(color=mk["color"], width=1.6, style=Qt.PenStyle.DashLine),
                    label=mk["label"],
                    labelOpts={"position": 0.95, "color": mk["color"]},
                )
                self._plot_item.addItem(line)
                mk["line"] = line
            else:
                mk["line"].setValue(x_pos)
            kept_markers.append(mk)
        self._event_markers = kept_markers


# ---------------------------------------------------------------------------
# Widget 2: AlphaPowerScope(gp.Scope) — Live 10 Hz Posterior Alpha Scope
# ---------------------------------------------------------------------------


class AlphaPowerScope(gp.Scope):
    """Live 10 Hz posterior alpha power (8–12 Hz, 95% overlap) scope connected to
    ``LiveAlphaPowerNode``.

    Makes ``_plot_item`` visible immediately in ``__init__`` with a clear warmup
    banner because ``SYNC`` downstream ``setup()`` runs upon the first 500-sample
    emission (~2.0 s after acquisition starts).
    """

    CURVE_SPECS: tuple[tuple[str, str], ...] = (
        ("PO7", "#00D4FF"),
        ("Oz", "#FFD166"),
        ("PO8", "#FF5C8A"),
    )

    def __init__(
        self,
        time_window: float = 30.0,
        name: str = "Live 10 Hz Posterior Alpha (8–12 Hz, 95% Overlap)",
        refresh_rate: float = 10.0,
        **kwargs: Any,
    ):
        input_ports = kwargs.pop(
            "input_ports",
            [gp.IPort.Configuration(name=PORT_IN, timing=gp.Constants.Timing.INHERITED)],
        )
        super().__init__(
            input_ports=input_ports,
            name=name,
            refresh_rate=refresh_rate,
            **kwargs,
        )

        self._time_window: float = float(time_window)
        self._sampling_rate: float = 10.0
        self._buf_len: int = max(2, int(round(self._time_window * self._sampling_rate)))

        self._lock = threading.Lock()
        self._ring: np.ndarray = np.zeros((self._buf_len, 3), dtype=np.float64)
        self._write_pos: int = 0
        self._filled: int = 0
        self._new_data: bool = False
        self._status_label: Optional[Any] = None

        if self.widget is not None and self._plot_item is not None:
            from PySide6.QtWidgets import QLabel

            lbl = QLabel("Warming up 500-sample (2.0 s) window...")
            lbl.setStyleSheet(
                "QLabel { color: #CBD5E1; font-size: 12px; font-weight: 600; padding: 2px 6px; }"
            )
            self._status_label = lbl
            self._layout.insertWidget(0, lbl)

            # Reveal immediately during 2.0 s SYNC warmup
            self._plot_item.setVisible(True)
            self.set_labels("Time relative to now (s)", "8–12 Hz Power (µV²)")
            self._plot_item.setXRange(-self._time_window, 0.0, padding=0.0)
            self._plot_item.setYRange(0.0, 10.0, padding=0.05)

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        ctx = port_context_in[PORT_IN]
        sr = float(ctx.get(gp.Constants.Keys.SAMPLING_RATE) or 10.0)
        buf_len = max(2, int(round(self._time_window * sr)))
        with self._lock:
            self._sampling_rate = sr
            self._buf_len = buf_len
            self._ring = np.zeros((buf_len, 3), dtype=np.float64)
            self._write_pos = 0
            self._filled = 0
            self._new_data = False
        return super().setup(data, port_context_in)

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        block = data.get(PORT_IN)
        if block is None:
            return {}
        arr = np.asarray(block, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = int(arr.shape[0])
        if n == 0 or arr.shape[1] < 3:
            return {}

        with self._lock:
            if n >= self._buf_len:
                self._ring[:, :] = arr[-self._buf_len :, :3]
                self._write_pos = 0
                self._filled = self._buf_len
            else:
                end = self._write_pos + n
                if end <= self._buf_len:
                    self._ring[self._write_pos : end, :] = arr[:, :3]
                else:
                    first = self._buf_len - self._write_pos
                    self._ring[self._write_pos :, :] = arr[:first, :3]
                    self._ring[: n - first, :] = arr[first:, :3]
                self._write_pos = end % self._buf_len
                self._filled = min(self._buf_len, self._filled + n)
            self._new_data = True
        return {}

    def _update(self) -> None:
        if self._plot_item is None:
            return

        with self._lock:
            if not self._new_data or self._filled == 0:
                return
            filled = self._filled
            buf_len = self._buf_len
            write_pos = self._write_pos
            sr = self._sampling_rate
            if filled < buf_len:
                ordered = self._ring[:filled, :].copy()
            else:
                ordered = np.concatenate(
                    (self._ring[write_pos:, :], self._ring[:write_pos, :]),
                    axis=0,
                )
            self._new_data = False

        import pyqtgraph as pg

        if self._curves is None:
            self._plot_item.addLegend(offset=(8, 6))
            for ch_name, color_hex in self.CURVE_SPECS:
                pen = pg.mkPen(color=color_hex, width=2.0)
                curve = self.add_curve(pen=pen)
                curve.opts["antialias"] = False
                curve.opts["name"] = ch_name
                if self._plot_item.legend is not None:
                    self._plot_item.legend.addItem(curve, ch_name)

        t_vec = -np.arange(filled, 0, -1, dtype=np.float64) / sr
        for idx in range(3):
            self._curves[idx].setData(t_vec, ordered[:, idx], antialias=False)

        finite = ordered[np.isfinite(ordered)]
        ymax = max(10.0, float(np.max(finite)) * 1.15) if finite.size > 0 else 10.0
        self._plot_item.setYRange(0.0, ymax, padding=0.04)

        latest = ordered[-1]
        if self._status_label is not None:
            self._status_label.setText(
                f"Live 10 Hz Alpha (8–12 Hz, 95% overlap): "
                f"PO7={latest[0]:.2f} | Oz={latest[1]:.2f} | PO8={latest[2]:.2f} µV²"
            )


# ---------------------------------------------------------------------------
# Widget 3: SensorStatusWidget(gp.INode, gp.Widget) — Compact Sensor/QC Panel
# ---------------------------------------------------------------------------


class SensorStatusWidget(gp.INode, gp.Widget):
    """Compact live Unicorn sensor & QC status panel.

    Receives ``Router["MOTION"]`` (3-axis Accel ``g`` + 3-axis Gyro ``deg/s``) and
    reads ``RawEegLogger.snapshot()`` as single source of truth for Battery, Valid %,
    Observed Rate, Counter Gaps, and Underrun Zero-Frames.
    """

    CAPTION: str = "Unicorn Sensors & Live QC"

    def __init__(
        self,
        raw_logger: Optional[RawEegLogger] = None,
        serial_label: str = "—",
        screen_recorder: Optional[ScreenVideoRecorder] = None,
        name: Optional[str] = None,
        refresh_rate: float = 4.0,
        **kwargs: Any,
    ):
        from gpype.backend.core._private import assembly
        from gpype.frontend.widgets.base.widget import _require_qt_application

        headless = not assembly.builds_core_for(kwargs.get(gp.Constants.Keys.EDGE_ID))
        if not headless:
            from PySide6.QtWidgets import QWidget

            _require_qt_application(type(self).__name__)
            root_widget: Optional[Any] = QWidget()
        else:
            root_widget = None

        caption = self.CAPTION if name is None else name
        if name is not None:
            kwargs["name"] = name

        input_ports = kwargs.pop(
            "input_ports",
            [gp.IPort.Configuration(name=PORT_IN, timing=gp.Constants.Timing.INHERITED)],
        )

        gp.Widget.__init__(
            self,
            widget=root_widget,
            name=caption,
            refresh_rate=refresh_rate,
        )
        gp.INode.__init__(
            self,
            input_ports=input_ports,
            **kwargs,
        )

        self._raw_logger = raw_logger
        self._serial_label = str(serial_label)
        self._screen_recorder: Optional[ScreenVideoRecorder] = screen_recorder
        self._lock = threading.Lock()
        self._accel_mag_ring: deque[float] = deque(maxlen=250)
        self._gyro_sq_ring: deque[float] = deque(maxlen=250)
        self._stage_text: str = "Stage 2B — Waiting for stream..."
        self._labels: dict[str, Any] = {}
        self._rec_button: Optional[Any] = None

        if self.widget is not None:
            self._build_ui()

    def _build_ui(self) -> None:
        from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton

        grid = QGridLayout()
        grid.setContentsMargins(6, 4, 6, 4)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)

        rows = (
            ("serial", "Headset:", self._serial_label),
            ("battery", "Battery:", "—"),
            ("rate", "Delivery Rate:", "—"),
            ("valid", "Valid Samples:", "—"),
            ("gaps", "Counter Gaps:", "0 (non-mono: 0)"),
            ("underruns", "Underruns (0,0):", "0"),
            ("accel", "Accel |a| / σ:", "—"),
            ("gyro", "Gyro RMS:", "—"),
            ("file", "Raw CSV:", "0.00 MB"),
            ("screen_mp4", "Screen MP4:", "Off"),
            ("stage", "Status:", self._stage_text),
        )

        for row_idx, (key, title, initial) in enumerate(rows):
            k_lbl = QLabel(title)
            k_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
            v_lbl = QLabel(initial)
            v_lbl.setStyleSheet("color: #F1F5F9; font-weight: 600; font-size: 12px;")
            grid.addWidget(k_lbl, row_idx, 0)
            grid.addWidget(v_lbl, row_idx, 1)
            self._labels[key] = v_lbl

        rec_btn = QPushButton("Rec Screen MP4")
        rec_btn.setEnabled(self._screen_recorder is not None)
        rec_btn.setStyleSheet(
            "QPushButton { background-color: #334155; color: #F8FAFC; font-weight: 600; "
            "padding: 4px 8px; border-radius: 4px; font-size: 12px; }"
            "QPushButton:hover:!disabled { background-color: #475569; }"
            "QPushButton:disabled { background-color: #1E293B; color: #64748B; }"
        )
        rec_btn.clicked.connect(_weak_slot(self._on_toggle_screen_rec))
        grid.addWidget(rec_btn, len(rows), 0, 1, 2)
        self._rec_button = rec_btn

        self._layout.addLayout(grid)

    def set_screen_recorder(self, recorder: Optional[ScreenVideoRecorder]) -> None:
        self._screen_recorder = recorder
        if self._rec_button is not None:
            self._rec_button.setEnabled(recorder is not None)
        self._refresh_screen_mp4_ui()

    def _on_toggle_screen_rec(self) -> None:
        rec = self._screen_recorder
        if rec is None:
            return
        if rec.is_recording:
            rec.stop()
        else:
            rec.start()
        self._refresh_screen_mp4_ui()

    def _refresh_screen_mp4_ui(self) -> None:
        lbl = self._labels.get("screen_mp4")
        btn = self._rec_button
        rec = self._screen_recorder
        if lbl is None:
            return
        if rec is None:
            lbl.setText("Off")
            lbl.setStyleSheet("color: #94A3B8; font-weight: 600; font-size: 12px;")
            if btn is not None:
                btn.setText("Rec Screen MP4")
                btn.setEnabled(False)
            return

        status = rec.poll_status()
        meta = rec.metadata()
        if status == "recording":
            lbl.setText(f"REC ({meta['fps']} fps)")
            lbl.setStyleSheet("color: #F87171; font-weight: 700; font-size: 12px;")
            lbl.setToolTip(f"Recording to {meta['path']}")
            if btn is not None:
                btn.setText("Stop Screen MP4")
        elif status == "stopped":
            mb = meta["size_bytes"] / (1024.0 * 1024.0)
            lbl.setText(f"Saved ({mb:.1f} MB)")
            lbl.setStyleSheet("color: #4ADE80; font-weight: 600; font-size: 12px;")
            lbl.setToolTip(f"Saved {meta['path']}")
            if btn is not None:
                btn.setText("Rec Screen MP4")
        elif status == "failed":
            lbl.setText("Failed (non-fatal)")
            lbl.setStyleSheet("color: #FBBF24; font-weight: 700; font-size: 12px;")
            lbl.setToolTip(str(meta.get("error") or "Screen recording failed"))
            if btn is not None:
                btn.setText("Retry Screen MP4")
        else:
            lbl.setText("Off")
            lbl.setStyleSheet("color: #94A3B8; font-weight: 600; font-size: 12px;")
            lbl.setToolTip("Click 'Rec Screen MP4' or pass --record-screen.")
            if btn is not None:
                btn.setText("Rec Screen MP4")

    def set_stage_text(self, text: str) -> None:
        self._stage_text = str(text)
        lbl = self._labels.get("stage")
        if lbl is not None:
            lbl.setText(self._stage_text)

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        block = data.get(PORT_IN)
        if block is None:
            return {}
        arr = np.asarray(block, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0 or arr.shape[1] < 6:
            return {}

        accel = arr[:, 0:3]
        gyro = arr[:, 3:6]
        a_mag = np.linalg.norm(accel, axis=1)
        g_sq = np.mean(np.square(gyro), axis=1)

        with self._lock:
            for val in a_mag:
                if math.isfinite(float(val)):
                    self._accel_mag_ring.append(float(val))
            for val in g_sq:
                if math.isfinite(float(val)):
                    self._gyro_sq_ring.append(float(val))
        return {}

    def _update(self) -> None:
        if not self._labels:
            return

        if self._raw_logger is not None:
            snap = self._raw_logger.snapshot()
            bat = snap["battery_pct"]
            if bat is not None:
                bat_color = "#4ADE80" if bat >= 25.0 else ("#FBBF24" if bat >= 15.0 else "#F87171")
                self._labels["battery"].setText(f"{bat:.0f}%")
                self._labels["battery"].setStyleSheet(
                    f"color: {bat_color}; font-weight: 700; font-size: 12px;"
                )

            obs = snap["observed_rate_hz"]
            rec = snap["recent_rate_hz"]
            if obs is not None and rec is not None:
                self._labels["rate"].setText(f"{rec:.1f} Hz (avg {obs:.2f})")
            elif obs is not None:
                self._labels["rate"].setText(f"{obs:.2f} Hz")

            total = snap["total_samples"]
            if total > 0:
                valid_pct = snap["valid_pct"]
                inv = snap["invalid_count"]
                v_color = "#4ADE80" if snap["invalid_pct"] < 1.0 else (
                    "#FBBF24" if snap["invalid_pct"] <= 5.0 else "#F87171"
                )
                self._labels["valid"].setText(
                    f"{valid_pct:.2f}% (val=0: {inv}, n={total})"
                )
                self._labels["valid"].setStyleSheet(
                    f"color: {v_color}; font-weight: 700; font-size: 12px;"
                )

            self._labels["gaps"].setText(
                f"{snap['counter_gap_events']} (miss: {snap['counter_missing_samples']}, "
                f"non-mono: {snap['counter_non_monotonic']})"
            )
            self._labels["underruns"].setText(
                f"{snap['underrun_zero_frame_count']} (gap-fill: {snap['driver_gap_fill_count']})"
            )

            mb = snap["bytes_written"] / (1024.0 * 1024.0)
            elapsed = 0.0
            if snap["first_frame_mono_s"] is not None and snap["last_frame_mono_s"] is not None:
                elapsed = max(0.0, snap["last_frame_mono_s"] - snap["first_frame_mono_s"])
            self._labels["file"].setText(f"{mb:.2f} MB ({elapsed:.0f} s)")

        with self._lock:
            a_vals = np.asarray(self._accel_mag_ring, dtype=np.float64)
            g_vals = np.asarray(self._gyro_sq_ring, dtype=np.float64)

        if a_vals.size > 0:
            a_mean = float(np.mean(a_vals))
            a_std = float(np.std(a_vals))
            self._labels["accel"].setText(f"{a_mean:.2f} g (σ={a_std:.3f} g)")
        if g_vals.size > 0:
            g_rms = float(math.sqrt(max(0.0, float(np.mean(g_vals)))))
            self._labels["gyro"].setText(f"{g_rms:.1f} deg/s")

        self._refresh_screen_mp4_ui()


# ---------------------------------------------------------------------------
# Stage 3 Controller: Non-Blocking Audible EO/EC Protocol & Watchdogs
# ---------------------------------------------------------------------------


class ProtocolController:
    """GUI-thread controller for Stage 2B timeout, live-data start gate, 60-s audible
    EO/EC cues, 2.5 s stream-stall watchdog, and async pipeline error handling."""

    FIRST_SAMPLE_TIMEOUT_S: float = 10.0
    LIVE_GATE_MIN_SAMPLES: int = 250
    LIVE_GATE_MAX_FRAME_AGE_S: float = 0.5
    PROTOCOL_STALL_TIMEOUT_S: float = 2.5
    POST_END_MIN_WAIT_S: float = 3.5
    POST_END_MAX_WAIT_S: float = 5.0

    def __init__(
        self,
        *,
        app: gp.MainApp,
        pipeline: gp.Pipeline,
        raw_logger: RawEegLogger,
        eeg_scope: PosteriorScrollingScope,
        sensor_widget: SensorStatusWidget,
        events_csv_path: Path,
        countdown_s: float = 5.0,
        auto_start: bool = False,
        keep_open: bool = False,
        no_audio: bool = False,
    ):
        from PySide6.QtCore import QObject, Qt, QTimer, Signal

        self._app = app
        self._pipeline = pipeline
        self._raw_logger = raw_logger
        self._eeg_scope = eeg_scope
        self._sensor_widget = sensor_widget
        self._events_csv_path = Path(events_csv_path)
        self._countdown_s = float(countdown_s)
        self._auto_start = bool(auto_start)
        self._keep_open = bool(keep_open)
        self._no_audio = bool(no_audio)

        # Write events.csv header immediately so partial/aborted runs always have valid CSV
        self._events_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._events_csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(EVENTS_CSV_COLUMNS)

        self._event_lock = threading.Lock()
        self._event_id: int = 0
        self._start_wall_mono_s: Optional[float] = None
        self._first_sample_seen: bool = False
        self._protocol_active: bool = False
        self._protocol_completed: bool = False
        self._aborted: bool = False
        self._t0_mono: Optional[float] = None
        self._next_step_idx: int = 0
        self._end_mono: Optional[float] = None
        self._last_banner_update_mono: float = 0.0
        self._current_phase_label: str = "PREVIEW"
        self._current_phase_end_s: float = 0.0
        self._current_phase_bg: str = "#1E293B"
        self._current_phase_fg: str = "#F8FAFC"

        self.last_successful_stage: str = "Stage 2A"
        self.failed_stage: Optional[str] = None
        self.error_type: Optional[str] = None
        self.error_message: Optional[str] = None

        self._audio_procs: list[subprocess.Popen[Any]] = []
        self._final_say_proc: Optional[subprocess.Popen[Any]] = None
        self._final_say_launched: bool = False

        # Cross-thread Qt signal relay for pipeline.add_error_handler(...)
        class _ErrorRelay(QObject):
            failed = Signal(object)

        self._error_relay = self._eeg_scope._delete_with_tree(_ErrorRelay())
        self._error_relay.failed.connect(
            _weak_slot(self._on_pipeline_error),
            Qt.ConnectionType.QueuedConnection,
        )
        self._pipeline.add_error_handler(self._error_relay.failed.emit)

        # 200 ms watchdog / live-gate timer (also pumps Python for prompt SIGINT delivery)
        self._watchdog_timer = self._eeg_scope._delete_with_tree(QTimer())
        self._watchdog_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._watchdog_timer.timeout.connect(_weak_slot(self._on_watchdog_tick))

        # 20 ms precise protocol cue scheduler
        self._protocol_timer = self._eeg_scope._delete_with_tree(QTimer())
        self._protocol_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._protocol_timer.timeout.connect(_weak_slot(self._on_protocol_tick))

        # 100 ms post-PROTOCOL_END completion wait timer
        self._finish_timer = self._eeg_scope._delete_with_tree(QTimer())
        self._finish_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._finish_timer.timeout.connect(_weak_slot(self._on_finish_tick))

        self._eeg_scope.set_start_callback(self.trigger_protocol)

    @property
    def protocol_completed(self) -> bool:
        return self._protocol_completed

    @property
    def aborted(self) -> bool:
        return self._aborted

    def start_monitoring(self, on_started: Optional[Callable[[], None]] = None) -> None:
        """Start Stage 2B first-sample & live-data gate monitoring immediately before app.run()."""
        from PySide6.QtCore import QTimer

        self._start_wall_mono_s = float(time.monotonic())
        self._watchdog_timer.start(200)
        if on_started is not None:
            QTimer.singleShot(0, on_started)

    def stop_timers(self) -> None:
        self._watchdog_timer.stop()
        self._protocol_timer.stop()
        self._finish_timer.stop()

    def _prune_audio_procs(self) -> None:
        self._audio_procs = [p for p in self._audio_procs if p.poll() is None]

    def _spawn_audio(self, cmd: list[str], *, is_final_say: bool = False) -> None:
        if self._no_audio or self._aborted:
            if is_final_say:
                self._final_say_launched = True
            return
        self._prune_audio_procs()
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._audio_procs.append(proc)
            if is_final_say:
                self._final_say_proc = proc
                self._final_say_launched = True
        except OSError as exc:
            print(f"[WARN] Audio cue failed ({cmd[0]}): {exc}", file=sys.stderr, flush=True)
            if is_final_say:
                self._final_say_launched = True

    def _log_event(
        self,
        *,
        phase: str,
        condition: str,
        block_index: int,
        scheduled_elapsed_s: float,
        actual_elapsed_s: float,
        mono_s: float,
        wall_iso: str,
        sample_index: int,
        hardware_counter: Optional[float],
        cue_sound: str,
        cue_speech: str,
    ) -> None:
        with self._event_lock:
            self._event_id += 1
            cnt_str = "" if hardware_counter is None else _fmt_int_or_float32(hardware_counter)
            row = [
                self._event_id,
                phase,
                condition,
                block_index,
                f"{scheduled_elapsed_s:.3f}",
                f"{actual_elapsed_s:.6f}",
                f"{mono_s:.6f}",
                wall_iso,
                int(sample_index),
                cnt_str,
                cue_sound,
                cue_speech,
            ]
            with open(self._events_csv_path, "a", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(row)
                fh.flush()

    def log_video_event(
        self,
        *,
        phase: str,
        sample_index: int,
        hardware_counter: Optional[float],
        mono_s: float,
        wall_iso: str,
        detail: str = "",
    ) -> None:
        """Log ``VIDEO_RECORD_START`` / ``VIDEO_RECORD_STOP`` with ``block_index=0``."""
        elapsed = (mono_s - self._t0_mono) if self._t0_mono is not None else 0.0
        self._log_event(
            phase=phase,
            condition="VIDEO",
            block_index=0,
            scheduled_elapsed_s=0.0,
            actual_elapsed_s=elapsed,
            mono_s=mono_s,
            wall_iso=wall_iso,
            sample_index=sample_index,
            hardware_counter=hardware_counter,
            cue_sound="",
            cue_speech=detail,
        )

    def _abort_with_error(self, stage: str, error_type: str, message: str) -> None:
        if self._aborted or self._protocol_completed:
            return
        self._aborted = True
        self.stop_timers()
        self.failed_stage = stage
        self.error_type = error_type
        self.error_message = message

        if self._protocol_active:
            snap = self._raw_logger.snapshot()
            mono_now = float(time.monotonic())
            elapsed = (mono_now - self._t0_mono) if self._t0_mono is not None else 0.0
            self._log_event(
                phase="PROTOCOL_ABORTED",
                condition="ABORT",
                block_index=-1,
                scheduled_elapsed_s=elapsed,
                actual_elapsed_s=elapsed,
                mono_s=mono_now,
                wall_iso=_utc_iso_ms(),
                sample_index=int(snap["total_samples"]),
                hardware_counter=snap["last_counter"],
                cue_sound="",
                cue_speech=message,
            )

        self._eeg_scope.set_phase_banner(f"ABORTED ({stage}): {message}", "#7F1D1D", "#FEE2E2")
        self._sensor_widget.set_stage_text(f"ABORTED @ {stage}")
        if self._app.window is not None:
            self._app.window.statusBar().showMessage(f"ABORTED at {stage}: {message}")
        gp.MainApp.end_run()

    def _on_pipeline_error(self, entry: Any) -> None:
        msg = "Pipeline reported an error."
        if isinstance(entry, dict):
            msg = str(entry.get("message") or entry)
        elif entry is not None:
            msg = str(entry)
        stage = "Stage 3" if self._protocol_active else "Stage 2B"
        self._abort_with_error(stage, "PipelineError", msg)

    def _on_watchdog_tick(self) -> None:
        if self._aborted:
            return

        now = float(time.monotonic())
        snap = self._raw_logger.snapshot()

        if snap["write_error"] is not None:
            stage = "Stage 3" if self._protocol_active else "Stage 2B"
            err = snap["write_error"]
            self._abort_with_error(stage, type(err).__name__, str(err))
            return

        # Stage 2B first-sample check (10.0 s timeout — requires >= 1 validated device scan)
        valid_samples = int(snap.get("valid_samples", 0))
        last_valid_t = snap.get("last_valid_frame_mono_s")
        if not self._first_sample_seen:
            if valid_samples > 0:
                self._first_sample_seen = True
                self.last_successful_stage = "Stage 2B"
                self._sensor_widget.set_stage_text("Stage 2B — Live stream active")
            elif (
                self._start_wall_mono_s is not None
                and (now - self._start_wall_mono_s) > self.FIRST_SAMPLE_TIMEOUT_S
            ):
                self._abort_with_error(
                    "Stage 2B",
                    "TimeoutError",
                    f"No validated live EEG samples arrived within {self.FIRST_SAMPLE_TIMEOUT_S:.1f} s.",
                )
                return

        # Protocol stream-stall check (2.5 s no-valid-frame watchdog)
        if self._protocol_active and not self._protocol_completed:
            last_t = last_valid_t if last_valid_t is not None else snap["last_frame_mono_s"]
            if last_t is None or (now - last_t) > self.PROTOCOL_STALL_TIMEOUT_S:
                age = (now - last_t) if last_t is not None else float("inf")
                self._abort_with_error(
                    "Stage 3",
                    "StreamStallError",
                    f"Bluetooth stream stalled for {age:.2f} s (> {self.PROTOCOL_STALL_TIMEOUT_S:.1f} s).",
                )
                return

        # Pre-start live-data gate (>= 250 validated samples & latest valid frame < 0.5 s old)
        if not self._protocol_active and not self._protocol_completed:
            fresh = last_valid_t is not None and (now - last_valid_t) < self.LIVE_GATE_MAX_FRAME_AGE_S
            ready = valid_samples >= self.LIVE_GATE_MIN_SAMPLES and fresh
            if ready:
                self._eeg_scope.set_start_enabled(
                    True,
                    "Live EEG verified — click to start the 60 s audible EO/EC check.",
                )
                self._eeg_scope.set_phase_banner(
                    "READY — Fit PO7/Oz/PO8, use Mac speakers or wired headphones (no BT audio), then click Start",
                    "#0F4C5C",
                    "#F8FAFC",
                )
                self._sensor_widget.set_stage_text("Ready — Preview active")
                if self._auto_start:
                    self.trigger_protocol()
            else:
                self._eeg_scope.set_start_enabled(
                    False,
                    f"Waiting for valid live EEG ({valid_samples}/{self.LIVE_GATE_MIN_SAMPLES} valid samples).",
                )

    def trigger_protocol(self) -> None:
        """Start the single-shot 60-second audible EO/EC protocol (GUI thread)."""
        if self._protocol_active or self._protocol_completed or self._aborted:
            return

        now = float(time.monotonic())
        snap = self._raw_logger.snapshot()
        valid_samples = int(snap.get("valid_samples", 0))
        last_valid_t = snap.get("last_valid_frame_mono_s")
        if (
            valid_samples < self.LIVE_GATE_MIN_SAMPLES
            or last_valid_t is None
            or (now - last_valid_t) >= self.LIVE_GATE_MAX_FRAME_AGE_S
        ):
            return

        self._protocol_active = True
        self._eeg_scope.mark_protocol_started("Protocol Running...")
        self._t0_mono = now + self._countdown_s
        self._next_step_idx = 0

        if self._countdown_s > 0.0:
            if math.isclose(self._countdown_s, 5.0, abs_tol=1e-6):
                speech = "Starting in five seconds. Fix your gaze ahead and keep still."
            else:
                speech = (
                    f"Starting in {int(round(self._countdown_s))} seconds. "
                    "Fix your gaze ahead and keep still."
                )
            self._log_event(
                phase="COUNTDOWN_START",
                condition="PRE",
                block_index=0,
                scheduled_elapsed_s=-self._countdown_s,
                actual_elapsed_s=now - self._t0_mono,
                mono_s=now,
                wall_iso=_utc_iso_ms(),
                sample_index=int(snap["total_samples"]),
                hardware_counter=snap["last_counter"],
                cue_sound="",
                cue_speech=speech,
            )
            self._eeg_scope.add_event_marker(int(snap["total_samples"]), "COUNTDOWN", "#94A3B8")
            self._current_phase_label = "COUNTDOWN — Fix gaze ahead"
            self._current_phase_end_s = 0.0
            self._current_phase_bg = "#334155"
            self._current_phase_fg = "#F8FAFC"
            self._sensor_widget.set_stage_text("Stage 3 — Countdown")
            self._spawn_audio(["/usr/bin/say", "-r", "200", speech])

        self._protocol_timer.start(20)
        self._on_protocol_tick()

    def _on_protocol_tick(self) -> None:
        if self._aborted or self._t0_mono is None:
            return

        from PySide6.QtCore import QTimer

        now = float(time.monotonic())
        elapsed = now - self._t0_mono

        max_cue_lateness_s = getattr(self, "MAX_CUE_LATENESS_S", 2.0)
        while self._next_step_idx < len(PROTOCOL_SCHEDULE):
            sched_s, phase, condition, block_idx, sound_path, speech, color = PROTOCOL_SCHEDULE[
                self._next_step_idx
            ]
            if elapsed < sched_s:
                break

            lateness_s = elapsed - sched_s
            if lateness_s > max_cue_lateness_s:
                self._abort_with_error(
                    "Stage 3",
                    "ProtocolCueMissedError",
                    f"Scheduled cue {phase} ({sched_s:.1f} s) missed by {lateness_s:.2f} s "
                    f"(> {max_cue_lateness_s:.1f} s schedule tolerance).",
                )
                return

            snap = self._raw_logger.snapshot()
            callback_sample_idx = int(snap["total_samples"])
            ref_t = snap.get("last_valid_frame_mono_s")
            if ref_t is None:
                ref_t = snap.get("last_frame_mono_s")
            if ref_t is not None and 0.0 < (now - ref_t) <= self.PROTOCOL_STALL_TIMEOUT_S:
                sample_idx = callback_sample_idx + int(
                    round((now - ref_t) * SAMPLING_RATE_HZ)
                )
            else:
                sample_idx = callback_sample_idx
            wall_iso = _utc_iso_ms()
            sound_name = Path(sound_path).name

            self._log_event(
                phase=phase,
                condition=condition,
                block_index=block_idx,
                scheduled_elapsed_s=sched_s,
                actual_elapsed_s=elapsed,
                mono_s=now,
                wall_iso=wall_iso,
                sample_index=sample_idx,
                hardware_counter=snap["last_counter"],
                cue_sound=sound_name,
                cue_speech=speech,
            )
            self._eeg_scope.add_event_marker(sample_idx, phase, color)

            is_end = phase == "PROTOCOL_END"
            self._spawn_audio(["/usr/bin/afplay", sound_path])
            # Launch spoken cue +250 ms after chime without blocking GUI/CFRunLoop
            weak_self = weakref.ref(self)

            def _delayed_say(sp: str = speech, final_flag: bool = is_end) -> None:
                inst = weak_self()
                if inst is not None and not inst._aborted:
                    inst._spawn_audio(["/usr/bin/say", "-r", "210", sp], is_final_say=final_flag)

            QTimer.singleShot(250, _delayed_say)

            if is_end:
                self._protocol_completed = True
                self.last_successful_stage = "Stage 3"
                self._end_mono = now
                self._protocol_timer.stop()
                self._eeg_scope.mark_protocol_started("Protocol Complete")
                if self._keep_open:
                    self._eeg_scope.set_phase_banner(
                        "COMPLETE — 60 s EO/EC recorded (close window when ready to run analysis)",
                        "#14532D",
                        "#DCFCE7",
                    )
                    self._sensor_widget.set_stage_text("Stage 3 Complete (kept open)")
                else:
                    self._eeg_scope.set_phase_banner(
                        "COMPLETE — Finishing final cue, then closing for analysis...",
                        "#14532D",
                        "#DCFCE7",
                    )
                    self._sensor_widget.set_stage_text("Stage 3 Complete — Closing...")
                    self._finish_timer.start(100)
                if self._app.window is not None:
                    self._app.window.statusBar().showMessage(
                        f"Protocol complete at sample_index={sample_idx}."
                    )
            else:
                next_s = PROTOCOL_SCHEDULE[self._next_step_idx + 1][0]
                self._current_phase_end_s = next_s
                if condition == "EO":
                    self._current_phase_label = f"EYES OPEN ({block_idx // 2 + 1}/2) — Gaze fixed ahead"
                    self._current_phase_bg = "#1E3A8A"
                    self._current_phase_fg = "#EFF6FF"
                else:
                    self._current_phase_label = f"EYES CLOSED ({block_idx // 2}/2) — Keep relaxed & still"
                    self._current_phase_bg = "#78350F"
                    self._current_phase_fg = "#FEF3C7"
                self._sensor_widget.set_stage_text(f"Stage 3 — {phase}")
                if self._app.window is not None:
                    self._app.window.statusBar().showMessage(
                        f"Cue: {phase} | sample_index={sample_idx} | t={elapsed:.2f} s"
                    )

            self._next_step_idx += 1

        # Refresh countdown text ~5 Hz while active
        if not self._protocol_completed and (now - self._last_banner_update_mono) >= 0.2:
            self._last_banner_update_mono = now
            rem = max(0.0, self._current_phase_end_s - elapsed)
            self._eeg_scope.set_phase_banner(
                f"{self._current_phase_label}  |  {rem:4.1f} s remaining",
                self._current_phase_bg,
                self._current_phase_fg,
            )

    def _on_finish_tick(self) -> None:
        if self._aborted or self._end_mono is None:
            return
        elapsed_after_end = float(time.monotonic()) - self._end_mono
        final_say_done = (
            self._no_audio
            or (
                self._final_say_launched
                and (self._final_say_proc is None or self._final_say_proc.poll() is not None)
            )
        )
        if (elapsed_after_end >= self.POST_END_MIN_WAIT_S and final_say_done) or (
            elapsed_after_end >= self.POST_END_MAX_WAIT_S
        ):
            self._finish_timer.stop()
            gp.MainApp.end_run()

    def reap_audio_processes(self) -> None:
        """Wait up to 3.0 s per audio subprocess, falling back to terminate()/kill()."""
        for proc in self._audio_procs:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        self._audio_procs.clear()


# ---------------------------------------------------------------------------
# Metadata, Failure-Mode Reporting, CLI Parsing & Main Entry Point
# ---------------------------------------------------------------------------


def _build_environment_metadata(qt_plugin_path: Path) -> dict[str, Any]:
    import gtec_unicorn as gu

    try:
        dep_report = gp.deployment_report()
    except Exception as exc:  # noqa: BLE001
        dep_report = {"error": str(exc)}

    try:
        native_api = str(gu.Amplifier.get_api_version())
    except Exception as exc:  # noqa: BLE001
        native_api = f"error: {exc}"

    return {
        "os": platform.system(),
        "macos_version": platform.mac_ver()[0] or platform.release(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "gpype_version": str(gp.__version__),
        "gpype_api_version": str(gp.API_VERSION),
        "gtec_unicorn_version": str(gu.__version__),
        "native_api_version": native_api,
        "deployment_report": dep_report,
        "qt_plugin_path": str(qt_plugin_path),
    }


def _create_run_dir(runs_root: Path) -> tuple[str, Path]:
    runs_root.mkdir(parents=True, exist_ok=True)
    base_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_unicorn_check"
    candidate = runs_root / base_id
    suffix = 1
    while candidate.exists():
        candidate = runs_root / f"{base_id}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate.name, candidate


def _write_failure_summary(
    run_dir: Path,
    *,
    last_successful_stage: str,
    failed_stage: str,
    error_type: str,
    error_message: str,
    next_action: str,
    exit_code: int,
) -> None:
    md = (
        "# Unicorn Hybrid Black Hardware Check — Failure-Mode Report\n\n"
        f"- **Last successful step:** {last_successful_stage}\n"
        f"- **Failed step:** {failed_stage}\n"
        f"- **Exact error:** `{error_type}` (exit code `{exit_code}`): {error_message}\n"
        f"- **Next physical or permission action required from the user:** {next_action}\n"
    )
    (run_dir / "summary_findings.md").write_text(md, encoding="utf-8")
    print("\n" + md, file=sys.stderr, flush=True)


def _next_action_for_stage(failed_stage: str, error_message: str) -> str:
    if failed_stage in ("Stage 1A", "Stage 1B"):
        return (
            "Confirm Unicorn Hybrid Black is powered on (blinking blue LED, not connected to "
            "another host or open viewer), confirm Bluetooth is enabled, and confirm Bluetooth "
            "permission is granted for Terminal / IDE under System Settings -> Privacy & Security -> Bluetooth."
        )
    if failed_stage == "Stage 2A":
        return (
            "Ensure no other process (such as s3e2_hybrid_black.py or view_eeg.py) is holding "
            "the Unicorn RFCOMM session, power-cycle the headset if needed, and retry."
        )
    if failed_stage in ("Stage 2B", "Stage 3"):
        return (
            "Check headset battery and proximity to the Mac, disable Bluetooth audio headphones "
            "(use built-in Mac speakers or wired headphones), ensure the headset stayed powered on, "
            f"and relaunch via relaunch_command.sh. (Detail: {error_message})"
        )
    return "Inspect metadata_qc.json and stderr logs, then re-run analyze_unicorn_check.py."


def _invoke_offline_analysis(run_dir: Path, *, render_mp4: bool = False) -> dict[str, Any]:
    """Import and invoke ``analyze_unicorn_check.analyze_run_dir`` (with ``analyze_run`` fallback)."""
    for _p in (_HERE_DIR, WORKSPACE_DIR):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import analyze_unicorn_check

    fn = getattr(analyze_unicorn_check, "analyze_run_dir", None) or getattr(
        analyze_unicorn_check, "analyze_run", None
    )
    if fn is None:
        raise RuntimeError(
            "analyze_unicorn_check.py exports neither analyze_run_dir nor analyze_run."
        )
    sig = inspect.signature(fn)
    if "render_mp4" in sig.parameters:
        return fn(run_dir, render_mp4=bool(render_mp4))
    return fn(run_dir)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Direct macOS Unicorn Hybrid Black live viewer (8-ch EEG + 10 Hz alpha + sensors) "
            "and 60-second audible EO/EC hardware check."
        )
    )
    parser.add_argument(
        "--serial",
        type=str,
        default=None,
        help="Optional Unicorn serial (e.g., UN-XXXX.XX.XX). Auto-scans if omitted.",
    )
    parser.add_argument(
        "--frame-size",
        type=int,
        default=10,
        help="Samples per frame (1..250; default 10 = 40 ms @ 250 Hz).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=10,
        help="Scrolling EEG display window in seconds (2..60; default 10).",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=50.0,
        help="Initial EEG display ±µV scale (5.0..1000.0; default 50.0).",
    )
    parser.add_argument(
        "--notch",
        choices=("60", "50", "both", "off"),
        default="60",
        help="Display-only power-line notch filter (default: 60).",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="Automatically start 60 s EO/EC protocol once live-data gate passes.",
    )
    parser.add_argument(
        "--countdown",
        type=float,
        default=5.0,
        help="Spoken countdown seconds before EYES_OPEN_1 (0.0..30.0; default 5.0).",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep viewer window open after protocol completion instead of auto-closing.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=_resolve_default_runs_root(),
        help=(
            "Parent folder for timestamped run bundles "
            "(default: <workspace>/runs when writable, else ~/Documents/gtec-Unicorn Studio/runs)."
        ),
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Suppress afplay/say cues (automated debugging only; do NOT use for human EC runs).",
    )
    parser.add_argument(
        "--record-screen",
        action="store_true",
        help="Record live Mac screen (EEG viewer + any game window) to <run_dir>/session_screen.mp4.",
    )
    parser.add_argument(
        "--screen-device",
        type=str,
        default="auto",
        help="FFmpeg avfoundation screen device index (default: 'auto' picks first Capture screen).",
    )
    parser.add_argument(
        "--screen-fps",
        type=int,
        default=30,
        help="Screen MP4 frame rate (5..60; default 30).",
    )
    parser.add_argument(
        "--render-mp4",
        action="store_true",
        help="Also render offline raw-trace + 10 Hz alpha replay to <run_dir>/raw_trace_replay.mp4 on exit.",
    )

    args = parser.parse_args(argv)

    if not (1 <= args.frame_size <= 250):
        parser.error(f"--frame-size must be between 1 and 250, got {args.frame_size}.")
    if not (2 <= args.window <= 60):
        parser.error(f"--window must be between 2 and 60, got {args.window}.")
    if not (5.0 <= args.amplitude <= 1000.0):
        parser.error(f"--amplitude must be between 5.0 and 1000.0, got {args.amplitude}.")
    if not (0.0 <= args.countdown <= 30.0):
        parser.error(f"--countdown must be between 0.0 and 30.0, got {args.countdown}.")
    if not (5 <= args.screen_fps <= 60):
        parser.error(f"--screen-fps must be between 5 and 60, got {args.screen_fps}.")

    return args


def _read_device_metadata_pre_start(
    source: gp.HybridBlack,
    resolved_serial: str,
) -> dict[str, Any]:
    """Open ``source`` via ``open_for_attestation()`` BEFORE ``p.start()`` and inspect metadata.

    Avoids macOS ``amp._lock`` AB-BA deadlock against ``_acquisition_thread`` and guarantees
    the device handle is released via ``source.stop()`` if any metadata read or assertion fails.
    """
    import gtec_unicorn as gu

    source.open_for_attestation()
    try:
        amp = getattr(source, "_device", None)
        if amp is None:
            cause = getattr(source, "_connect_failure", None)
            if cause is not None:
                raise ConnectionError(
                    f"Failed to open Unicorn {resolved_serial}: {cause}"
                ) from cause
            raise ConnectionError(f"Failed to open Unicorn {resolved_serial}: device handle is None.")

        sr = int(amp.sampling_rate)
        if sr != int(SAMPLING_RATE_HZ):
            raise RuntimeError(f"Unexpected sampling_rate={sr}; expected 250 Hz.")

        eeg_ch = int(amp.eeg_channel_count)
        if eeg_ch != EEG_CHANNEL_COUNT:
            raise RuntimeError(f"Unexpected eeg_channel_count={eeg_ch}; expected 8.")

        cfg = amp.get_configuration()
        if len(cfg) != EXPECTED_CHANNEL_COUNT:
            raise RuntimeError(
                f"Expected {EXPECTED_CHANNEL_COUNT} channels from amp.get_configuration(), got {len(cfg)}."
            )

        channels_meta: list[dict[str, Any]] = []
        for idx, ch in enumerate(cfg):
            if not ch.enabled:
                raise RuntimeError(
                    f"Channel {idx} ({ch.name}) is disabled; all 17 Unicorn channels must be enabled."
                )
            expected_name = EXPECTED_DEVICE_CHANNEL_NAMES[idx]
            if ch.name != expected_name:
                raise RuntimeError(
                    f"Channel order mismatch at index {idx}: got {ch.name!r}, expected {expected_name!r}."
                )
            channels_meta.append(
                {
                    "index": idx,
                    "device_name": str(ch.name),
                    "label": CHANNEL_CSV_LABELS[idx],
                    "unit": str(ch.unit),
                    "range": [float(ch.range[0]), float(ch.range[1])],
                    "enabled": bool(ch.enabled),
                }
            )

        try:
            bt_adapter = gu.Amplifier.get_bluetooth_adapter_info()._asdict()
        except Exception:  # noqa: BLE001
            bt_adapter = None

        pcb_raw = getattr(amp, "pcb_version", None)
        enc_raw = getattr(amp, "enclosure_version", None)
        pcb_version = [int(v) for v in pcb_raw] if pcb_raw is not None else []
        enclosure_version = [int(v) for v in enc_raw] if enc_raw is not None else []

        return {
            "source_type": "gp.HybridBlack",
            "local_mac_bluetooth": sys.platform == "darwin",
            "serial_number": str(amp.serial_number),
            "firmware_version": str(amp.firmware_version)
            if amp.firmware_version is not None
            else None,
            "device_version": str(amp.device_version)
            if amp.device_version is not None
            else None,
            "pcb_version": pcb_version,
            "enclosure_version": enclosure_version,
            "sampling_rate_hz": sr,
            "eeg_channel_count": eeg_ch,
            "adc_range_from_device": True,
            "bluetooth_adapter": bt_adapter,
            "montage_provenance": MONTAGE_PROVENANCE,
            "channels": channels_meta,
        }
    except Exception:
        try:
            source.stop()
        except Exception:  # noqa: BLE001
            pass
        raise


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    qt_plugin_path = ensure_qt_plugin_path()

    import gtec_unicorn as gu

    run_id, run_dir = _create_run_dir(Path(args.runs_root))
    env_meta = _build_environment_metadata(qt_plugin_path)
    metadata_path = run_dir / "metadata_qc.json"
    relaunch_path = run_dir / "relaunch_command.sh"
    gteg_path = run_dir / f"{run_dir.name}.gteg"

    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "run_info": {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "gteg_path": str(gteg_path),
            "created_utc": _utc_iso_ms(),
            "argv": [Path(__file__).name, *(argv if argv is not None else sys.argv[1:])],
            "relaunch_script": str(relaunch_path),
        },
        "environment": env_meta,
        "device": {
            "source_type": "gp.HybridBlack",
            "local_mac_bluetooth": sys.platform == "darwin",
            "serial_number": args.serial or "UNKNOWN",
            "firmware_version": None,
            "device_version": None,
            "pcb_version": [],
            "enclosure_version": [],
            "sampling_rate_hz": int(SAMPLING_RATE_HZ),
            "eeg_channel_count": EEG_CHANNEL_COUNT,
            "adc_range_from_device": False,
            "bluetooth_adapter": None,
            "montage_provenance": MONTAGE_PROVENANCE,
            "channels": [],
        },
        "acquisition_config": {
            "raw_recorder_backend": "eeg_recording.RawRecorder",
            "gteg_path": str(gteg_path),
            "frame_size": int(args.frame_size),
            "window_s": int(args.window),
            "amplitude_limit_uv": float(args.amplitude),
            "display_bandpass_hz": [1.0, 30.0],
            "display_notch": str(args.notch),
            "test_signal": False,
            "enable_oscar": False,
            "event_margin_ms": 0.0,
            "countdown_s": float(args.countdown),
            "block_duration_s": 15.0,
            "exclude_transition_s": 2.0,
        },
        "stage_status": {
            "last_successful_stage": "Stage 1A",
            "failed_stage": None,
            "error_type": None,
            "error_message": None,
            "protocol_completed": False,
        },
    }

    # -----------------------------------------------------------------------
    # Stage 1B: Warm macOS Bluetooth device cache (rescan=True) & resolve serial
    # -----------------------------------------------------------------------
    print("Scanning Bluetooth for Unicorn Hybrid Black (rescan=True)...", flush=True)
    try:
        discovered = [str(d) for d in (gu.Amplifier.get_connected_devices(rescan=True) or [])]
    except Exception as exc:  # noqa: BLE001
        metadata["stage_status"].update(
            {
                "last_successful_stage": "Stage 1A",
                "failed_stage": "Stage 1B",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
        _write_json_atomic(metadata_path, metadata)
        _write_failure_summary(
            run_dir,
            last_successful_stage="Stage 1A",
            failed_stage="Stage 1B",
            error_type=type(exc).__name__,
            error_message=str(exc),
            next_action=_next_action_for_stage("Stage 1B", str(exc)),
            exit_code=1,
        )
        return 1

    print(f"Discovered Unicorn device(s): {discovered}", flush=True)

    if args.serial is None:
        if len(discovered) == 0:
            msg = "No Unicorn Hybrid Black devices found during Bluetooth scan (rescan=True)."
            metadata["stage_status"].update(
                {
                    "last_successful_stage": "Stage 1A",
                    "failed_stage": "Stage 1B",
                    "error_type": "ConnectionError",
                    "error_message": msg,
                }
            )
            _write_json_atomic(metadata_path, metadata)
            _write_failure_summary(
                run_dir,
                last_successful_stage="Stage 1A",
                failed_stage="Stage 1B",
                error_type="ConnectionError",
                error_message=msg,
                next_action=_next_action_for_stage("Stage 1B", msg),
                exit_code=1,
            )
            return 1
        if len(discovered) > 1:
            msg = (
                f"Multiple Unicorn devices discovered ({discovered}); "
                "re-run with --serial <SERIAL> to select one unambiguously."
            )
            metadata["stage_status"].update(
                {
                    "last_successful_stage": "Stage 1A",
                    "failed_stage": "Stage 1B",
                    "error_type": "RuntimeError",
                    "error_message": msg,
                }
            )
            _write_json_atomic(metadata_path, metadata)
            _write_failure_summary(
                run_dir,
                last_successful_stage="Stage 1A",
                failed_stage="Stage 1B",
                error_type="RuntimeError",
                error_message=msg,
                next_action="Power off extra headsets or pass --serial <SERIAL>.",
                exit_code=1,
            )
            return 1
        resolved_serial = discovered[0]
    else:
        resolved_serial = str(args.serial)
        if resolved_serial not in discovered:
            print(
                f"[WARN] Requested serial {resolved_serial} was not listed in scan {discovered}; "
                "attempting direct open.",
                file=sys.stderr,
                flush=True,
            )

    metadata["stage_status"]["last_successful_stage"] = "Stage 1B"

    # -----------------------------------------------------------------------
    # Stage 2A: Construct MainApp FIRST, build Pipeline, open_for_attestation() BEFORE p.start()
    # -----------------------------------------------------------------------
    app = gp.MainApp(
        caption=f"Unicorn Hybrid Black — {resolved_serial}",
        position=[40, 40, 1500, 960],
        grid_size=[4, 3],
        prevent_sleep=True,
        theme="dark",
    )

    pipeline = gp.Pipeline()
    pipeline.event_margin_ms = 0.0

    source = gp.HybridBlack(
        serial=resolved_serial,
        frame_size=args.frame_size,
        include_accel=True,
        include_gyro=True,
        include_aux=True,
        test_signal=False,
        enable_oscar=False,
    )

    raw_logger = RawEegLogger(
        csv_path=run_dir / "raw_eeg.csv",
        gteg_path=gteg_path,
        sampling_rate=SAMPLING_RATE_HZ,
        serial=resolved_serial,
        simulated=False,
        test_signal=False,
        name="raw_eeg_logger",
    )
    router = gp.Router(
        input_channels=gp.Router.ALL,
        output_channels={
            "EEG": list(range(8)),
            "ALPHA_IN": [5, 6, 7, 15, 16],
            "MOTION": [8, 9, 10, 11, 12, 13],
        },
    )
    labeler = gp.ChannelLabeler(labels=list(EEG_LABELS))
    bandpass = gp.Bandpass(f_lo=1.0, f_hi=30.0)

    notch_nodes: list[gp.Bandstop] = []
    if args.notch == "60":
        notch_nodes.append(gp.Bandstop(f_lo=58.0, f_hi=62.0))
    elif args.notch == "50":
        notch_nodes.append(gp.Bandstop(f_lo=48.0, f_hi=52.0))
    elif args.notch == "both":
        notch_nodes.append(gp.Bandstop(f_lo=48.0, f_hi=52.0))
        notch_nodes.append(gp.Bandstop(f_lo=58.0, f_hi=62.0))

    eeg_scope = PosteriorScrollingScope(
        time_window=args.window,
        amplitude_limit=args.amplitude,
        name=f"Live 8-Ch EEG ({args.window} s Scrolling, µV)",
        refresh_rate=20.0,
    )
    alpha_node = LiveAlphaPowerNode(
        csv_path=run_dir / "live_alpha_10hz.csv",
        name="live_alpha_10hz",
    )
    alpha_scope = AlphaPowerScope(time_window=30.0, refresh_rate=10.0)
    sensor_widget = SensorStatusWidget(
        raw_logger=raw_logger,
        serial_label=resolved_serial,
        refresh_rate=4.0,
    )

    # Connect multi-node pipeline
    pipeline.connect(source, raw_logger)
    pipeline.connect(source, router)

    pipeline.connect(router["EEG"], labeler)
    eeg_tail: Any = labeler
    pipeline.connect(eeg_tail, bandpass)
    eeg_tail = bandpass
    for bs in notch_nodes:
        pipeline.connect(eeg_tail, bs)
        eeg_tail = bs
    pipeline.connect(eeg_tail, eeg_scope)

    pipeline.connect(router["ALPHA_IN"], alpha_node)
    pipeline.connect(alpha_node, alpha_scope)
    pipeline.connect(router["MOTION"], sensor_widget)

    # Generous window layout: 75% vertical height for 8-ch EEG, 25% for 10 Hz alpha + sensors
    app.add_widget(eeg_scope, grid_positions=[1, 9])
    app.add_widget(alpha_scope, grid_positions=[10, 11])
    app.add_widget(sensor_widget, grid_positions=[12])

    if app.window is not None:
        grid = app.window.centralWidget().layout()
        if grid is not None:
            for r in range(4):
                grid.setRowStretch(r, 1)
            grid.setColumnStretch(0, 2)
            grid.setColumnStretch(1, 2)
            grid.setColumnStretch(2, 1)
        app.window.statusBar().showMessage(
            f"Run: {run_dir.name} | Serial: {resolved_serial} | 250 Hz | "
            f"Display: 1–30 Hz, notch={args.notch} | Raw CSV: UNFILTERED 17 ch"
        )

    # Open device and read live configuration BEFORE p.start() (zero macOS amp._lock deadlock)
    print(f"Opening Unicorn {resolved_serial} pre-start for metadata verification...", flush=True)
    try:
        device_meta = _read_device_metadata_pre_start(source, resolved_serial)
    except Exception as exc:  # noqa: BLE001
        metadata["stage_status"].update(
            {
                "last_successful_stage": "Stage 1B",
                "failed_stage": "Stage 2A",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
        _write_json_atomic(metadata_path, metadata)
        _write_failure_summary(
            run_dir,
            last_successful_stage="Stage 1B",
            failed_stage="Stage 2A",
            error_type=type(exc).__name__,
            error_message=str(exc),
            next_action=_next_action_for_stage("Stage 2A", str(exc)),
            exit_code=1,
        )
        try:
            pipeline.close()
        except Exception:  # noqa: BLE001
            pass
        return 1

    resolved_serial = device_meta["serial_number"]
    raw_logger.set_serial(resolved_serial)
    metadata["device"] = device_meta
    metadata["stage_status"]["last_successful_stage"] = "Stage 2A"
    _write_json_atomic(metadata_path, metadata)

    # Write executable relaunch_command.sh
    relaunch_text = build_relaunch_script(
        args=args,
        resolved_serial=resolved_serial,
        qt_plugin_path=qt_plugin_path,
        run_dir=run_dir,
    )
    relaunch_path.write_text(relaunch_text, encoding="utf-8")
    os.chmod(relaunch_path, 0o755)

    controller = ProtocolController(
        app=app,
        pipeline=pipeline,
        raw_logger=raw_logger,
        eeg_scope=eeg_scope,
        sensor_widget=sensor_widget,
        events_csv_path=run_dir / "events.csv",
        countdown_s=args.countdown,
        auto_start=args.auto_start,
        keep_open=args.keep_open,
        no_audio=args.no_audio,
    )

    screen_recorder = ScreenVideoRecorder(
        out_path=run_dir / "session_screen.mp4",
        screen_device=args.screen_device,
        fps=args.screen_fps,
        enabled=args.record_screen,
        raw_logger=raw_logger,
        event_logger=controller.log_video_event,
    )
    sensor_widget.set_screen_recorder(screen_recorder)
    metadata["video_archive"] = {"screen_mp4": screen_recorder.metadata()}
    _write_json_atomic(metadata_path, metadata)

    # Install SIGINT handler triggering gp.MainApp.end_run() cleanly
    interrupted_by_sigint = False

    def _handle_sigint(_sig: int, _frame: Any) -> None:
        nonlocal interrupted_by_sigint
        interrupted_by_sigint = True
        gp.MainApp.end_run()

    prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)

    # -----------------------------------------------------------------------
    # Stage 2B & Stage 3: p.start() immediately followed by app.run()
    # -----------------------------------------------------------------------
    writer_error: Optional[Exception] = None
    start_error: Optional[Exception] = None

    try:
        controller.start_monitoring(
            on_started=screen_recorder.start if args.record_screen else None
        )
        pipeline.start()
        # ZERO blocking work between pipeline.start() and app.run() on macOS!
        app.run()
    except Exception as exc:  # noqa: BLE001
        start_error = exc
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        controller.stop_timers()
        controller.reap_audio_processes()
        try:
            screen_recorder.stop()
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Screen MP4 stop error (non-fatal): {exc}", file=sys.stderr, flush=True)
        try:
            pipeline.stop()
        except Exception as exc:  # noqa: BLE001
            if writer_error is None:
                writer_error = exc
        finally:
            try:
                pipeline.close()
            except Exception as exc:  # noqa: BLE001
                if writer_error is None:
                    writer_error = exc
        for node in (raw_logger, alpha_node):
            try:
                node.close()
            except Exception as exc:  # noqa: BLE001
                if writer_error is None:
                    writer_error = exc

    # -----------------------------------------------------------------------
    # Inspect failure state, update metadata_qc.json, and hand off to Stage 4/5
    # -----------------------------------------------------------------------
    p_failure = getattr(pipeline, "failure", None)
    snap = raw_logger.snapshot()

    if start_error is not None:
        metadata["stage_status"].update(
            {
                "last_successful_stage": controller.last_successful_stage,
                "failed_stage": "Stage 2B",
                "error_type": type(start_error).__name__,
                "error_message": str(start_error),
                "protocol_completed": False,
            }
        )
    elif controller.aborted:
        metadata["stage_status"].update(
            {
                "last_successful_stage": controller.last_successful_stage,
                "failed_stage": controller.failed_stage,
                "error_type": controller.error_type,
                "error_message": controller.error_message,
                "protocol_completed": False,
            }
        )
    elif writer_error is not None:
        metadata["stage_status"].update(
            {
                "last_successful_stage": controller.last_successful_stage,
                "failed_stage": "Stage 3" if controller.protocol_completed else "Stage 2B",
                "error_type": type(writer_error).__name__,
                "error_message": str(writer_error),
                "protocol_completed": controller.protocol_completed,
            }
        )
    elif p_failure is not None:
        f_msg = str(p_failure.get("message") if isinstance(p_failure, dict) else p_failure)
        metadata["stage_status"].update(
            {
                "last_successful_stage": controller.last_successful_stage,
                "failed_stage": "Stage 3" if controller.protocol_completed else "Stage 2B",
                "error_type": "PipelineFailure",
                "error_message": f_msg,
                "protocol_completed": controller.protocol_completed,
            }
        )
    else:
        metadata["stage_status"].update(
            {
                "last_successful_stage": controller.last_successful_stage,
                "failed_stage": None,
                "error_type": None,
                "error_message": None,
                "protocol_completed": controller.protocol_completed,
            }
        )

    metadata["video_archive"] = {"screen_mp4": screen_recorder.metadata()}
    _write_json_atomic(metadata_path, metadata)

    # Enrich RawRecorder-saved .gteg with events.csv, live_alpha_10hz.csv, and device/video metadata
    if gteg_path.is_file():
        try:
            finalize_run_gteg(
                gteg_path,
                events=run_dir / "events.csv",
                alpha_10hz_csv=run_dir / "live_alpha_10hz.csv",
                metadata_qc=metadata,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Failed enriching .gteg archive (raw samples preserved): {exc}", file=sys.stderr, flush=True)

    if snap["total_samples"] > 0 and start_error is None:
        print(
            f"\nAcquisition stopped cleanly ({snap['total_samples']} samples recorded). "
            f"Running offline analysis on {run_dir}...",
            flush=True,
        )
        try:
            _invoke_offline_analysis(run_dir, render_mp4=args.render_mp4)
            if metadata["stage_status"]["failed_stage"] is None and not interrupted_by_sigint:
                # Re-load merged metadata to avoid clobbering analyzer fields
                if metadata_path.exists():
                    merged = json.loads(metadata_path.read_text(encoding="utf-8"))
                    merged.setdefault("stage_status", {})["last_successful_stage"] = "Stage 5"
                    _write_json_atomic(metadata_path, merged)
                    # Update .gteg video metadata if replay_mp4 was generated
                    if gteg_path.is_file() and args.render_mp4:
                        try:
                            finalize_run_gteg(
                                gteg_path,
                                events=run_dir / "events.csv",
                                alpha_10hz_csv=run_dir / "live_alpha_10hz.csv",
                                metadata_qc=merged,
                            )
                        except Exception as exc:  # noqa: BLE001
                            print(
                                f"[WARN] Failed updating .gteg with replay_mp4 metadata: {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
        except Exception as exc:  # noqa: BLE001
            metadata["stage_status"].update(
                {
                    "failed_stage": "Stage 4",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )
            _write_json_atomic(metadata_path, metadata)
            _write_failure_summary(
                run_dir,
                last_successful_stage=metadata["stage_status"]["last_successful_stage"],
                failed_stage="Stage 4",
                error_type=type(exc).__name__,
                error_message=str(exc),
                next_action=_next_action_for_stage("Stage 4", str(exc)),
                exit_code=1,
            )
            return 1

    if interrupted_by_sigint:
        print(f"\nInterrupted via SIGINT; partial bundle flushed at {run_dir}", flush=True)
        return 130

    if metadata["stage_status"]["failed_stage"] is not None:
        _write_failure_summary(
            run_dir,
            last_successful_stage=str(metadata["stage_status"]["last_successful_stage"]),
            failed_stage=str(metadata["stage_status"]["failed_stage"]),
            error_type=str(metadata["stage_status"]["error_type"] or "RuntimeError"),
            error_message=str(metadata["stage_status"]["error_message"] or "Unknown failure"),
            next_action=_next_action_for_stage(
                str(metadata["stage_status"]["failed_stage"]),
                str(metadata["stage_status"]["error_message"] or ""),
            ),
            exit_code=1,
        )
        return 1

    print(f"Hardware check bundle complete: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
