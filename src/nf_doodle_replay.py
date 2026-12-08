#!/usr/bin/env python3
"""Deterministic Offscreen Original Qt UI Replay MP4 Renderer & Session Summary.

Reads a SHA-256-verified `.gteg` v1.0 archive enriched with Doodle Jump
neurofeedback gameplay (`raw_eeg.npy`, `timestamps.npy`, `events.json`,
optional `alpha_10hz.npy`, optional `game_state.jsonl`, and `manifest["game"]`)
and produces:
  1. An authentic offscreen-rendered H.264 (`yuv420p`, `+faststart`) MP4 of the
     REAL `ViewerWindow` + `DoodleJumpPlugin` Qt UI (`1280x720` default) via
     `QImage` -> `ffmpeg` RGBA pipe (`h264_videotoolbox` hardware encoding on
     Apple Silicon with automatic `libx264` fallback; zero macOS Screen
     Recording permissions required).
  2. Strict RFC-8259 JSON-safe session summary (`allow_nan=False`).

Top-level module imports remain 100% pure Python + NumPy (zero top-level Qt /
PySide6 / gpype imports) so `summarize_doodle_session()` runs anywhere with
zero GUI bootstrap overhead.
"""

from __future__ import annotations

import argparse
import atexit
import importlib.util
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_REPO_DIR = (
    _SRC_DIR.parent
    if _SRC_DIR.name == "src" and ((_SRC_DIR.parent / "plugins").is_dir() or (_SRC_DIR.parent / "view_eeg.py").is_file())
    else _SRC_DIR
)
for _p in (_SRC_DIR, _REPO_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from eeg_nf_dsp import (
        FS_HZ,
        HOP_SAMPLES,
        POSTERIOR_LABELS,
        UNICORN_CHANNEL_NAMES,
        WIN_SAMPLES,
        PosteriorAlphaTracker,
        compute_max_raw_ptp_uv_from_raw,
        count_dropout_resets_from_raw,
    )
    from gteg_format import (
        ALPHA_10HZ_COLUMNS,
        GtegSession,
        _atomic_write_text,
        read_gteg,
        sanitize_for_json,
    )
    from nf_doodle_engine import ALPHA_UPDRAFT_THRESHOLD
except ImportError:  # pragma: no cover - fallback when invoked from another cwd
    if str(_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(_REPO_DIR))
    from eeg_nf_dsp import (
        FS_HZ,
        HOP_SAMPLES,
        POSTERIOR_LABELS,
        UNICORN_CHANNEL_NAMES,
        WIN_SAMPLES,
        PosteriorAlphaTracker,
        compute_max_raw_ptp_uv_from_raw,
        count_dropout_resets_from_raw,
    )
    from gteg_format import (
        ALPHA_10HZ_COLUMNS,
        GtegSession,
        _atomic_write_text,
        read_gteg,
        sanitize_for_json,
    )
    from nf_doodle_engine import ALPHA_UPDRAFT_THRESHOLD

# ---------------------------------------------------------------------------
# Authoritative Replay & Summary Constants
# ---------------------------------------------------------------------------

REPLAY_WIDTH: int = 1280
REPLAY_HEIGHT: int = 720
DEFAULT_FPS: int = 20

# Minimum native Qt layout resolution before downscaling via ffmpeg -vf scale
_MIN_NATIVE_LAYOUT_W: int = 960
_MIN_NATIVE_LAYOUT_H: int = 640
_FALLBACK_LAYOUT_W: int = 1440
_FALLBACK_LAYOUT_H: int = 900

COUNTER_COL_IDX: int = 15
VALIDATION_COL_IDX: int = 16
_VIDEOTOOLBOX_AVAILABLE: bool | None = None
_QT_PLUGIN_TEMP_DIR: tempfile.TemporaryDirectory[str] | None = None

CANONICAL_TELEMETRY_CHANNELS: tuple[str, ...] = (
    "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
    "battery_pct", "counter", "validation",
)
_EEG_CANONICAL_MAP: dict[str, str] = {name.lower(): name for name in UNICORN_CHANNEL_NAMES}
_TELEMETRY_ALIAS_MAP: dict[str, str] = {
    "accel_x": "accel_x", "accel_x_g": "accel_x", "acc_x": "accel_x", "acc_x_g": "accel_x",
    "accelerometer_x": "accel_x", "ax": "accel_x",
    "accel_y": "accel_y", "accel_y_g": "accel_y", "acc_y": "accel_y", "acc_y_g": "accel_y",
    "accelerometer_y": "accel_y", "ay": "accel_y",
    "accel_z": "accel_z", "accel_z_g": "accel_z", "acc_z": "accel_z", "acc_z_g": "accel_z",
    "accelerometer_z": "accel_z", "az": "accel_z",
    "gyro_x": "gyro_x", "gyro_x_dps": "gyro_x", "gyr_x": "gyro_x", "gyr_x_dps": "gyro_x",
    "gyroscope_x": "gyro_x", "gx": "gyro_x",
    "gyro_y": "gyro_y", "gyro_y_dps": "gyro_y", "gyr_y": "gyro_y", "gyr_y_dps": "gyro_y",
    "gyroscope_y": "gyro_y", "gy": "gyro_y",
    "gyro_z": "gyro_z", "gyro_z_dps": "gyro_z", "gyr_z": "gyro_z", "gyr_z_dps": "gyro_z",
    "gyroscope_z": "gyro_z", "gz": "gyro_z",
    "battery_pct": "battery_pct", "battery": "battery_pct", "battery_level": "battery_pct",
    "battery_percent": "battery_pct", "batt": "battery_pct", "batt_pct": "battery_pct",
    "counter": "counter", "sample_counter": "counter", "hw_counter": "counter",
    "hardware_counter": "counter", "cnt": "counter",
    "validation": "validation", "valid": "validation", "validation_indicator": "validation",
    "val": "validation", "quality": "validation",
}


def _extract_label_sequence(raw: Any, field_name: str) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise ValueError(f"Archive manifest '{field_name}' must be a sequence of channel names.")
    labels: list[str] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, str):
            text = entry.strip()
        elif isinstance(entry, Mapping):
            candidate = entry.get("name")
            if not isinstance(candidate, str) or not candidate.strip():
                candidate = entry.get("label")
            text = candidate.strip() if isinstance(candidate, str) else ""
        else:
            raise ValueError(f"Archive manifest '{field_name}[{idx}]' must be a channel name string.")
        if not text:
            raise ValueError(f"Archive manifest '{field_name}[{idx}]' must not be empty.")
        labels.append(text)
    return labels


def _normalize_eeg_label(label: str) -> str | None:
    token = label.strip().lower()
    if token in _EEG_CANONICAL_MAP:
        return _EEG_CANONICAL_MAP[token]
    for suffix in ("_uv", "_µv", "_μv"):
        if token.endswith(suffix):
            base = token[: -len(suffix)]
            if base in _EEG_CANONICAL_MAP:
                return _EEG_CANONICAL_MAP[base]
    return None


def _normalize_telemetry_label(label: str) -> str | None:
    return _TELEMETRY_ALIAS_MAP.get(label.strip().lower().replace("-", "_").replace(" ", "_"))


def _canonical_token_tuple(labels: Sequence[str] | None) -> tuple[str, ...] | None:
    if labels is None:
        return None
    out: list[str] = []
    for label in labels:
        canon = _normalize_eeg_label(label) or _normalize_telemetry_label(label)
        if canon is None:
            return None
        out.append(canon)
    return tuple(out)


def _merge_explicit_sequences(candidates: Sequence[tuple[str, Any]], kind_label: str) -> list[str] | None:
    chosen: list[str] | None = None
    chosen_tokens: tuple[str, ...] | None = None
    for field_name, raw in candidates:
        if raw is None:
            continue
        seq = _extract_label_sequence(raw, field_name)
        tokens = _canonical_token_tuple(seq)
        if chosen is None:
            chosen, chosen_tokens = seq, tokens
        elif chosen_tokens is None or tokens is None or chosen_tokens != tokens:
            if [s.lower() for s in chosen] != [s.lower() for s in seq]:
                raise ValueError(f"Conflicting {kind_label} definitions in archive manifest ({field_name}).")
    return chosen


def resolve_gteg_channel_layout(session: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate `.gteg` manifest channel schema and return canonical ``(eeg_indices, telemetry_indices)``."""
    raw_eeg = getattr(session, "raw_eeg", None)
    if raw_eeg is None or getattr(raw_eeg, "ndim", 0) != 2 or raw_eeg.shape[1] != 17:
        raise ValueError("Archive raw_eeg must have 17 columns (8 EEG + 9 telemetry).")

    raw_manifest = getattr(session, "manifest", None)
    manifest = raw_manifest if isinstance(raw_manifest, Mapping) else {}
    raw_schema = manifest.get("schema")
    schema = raw_schema if isinstance(raw_schema, Mapping) else {}

    std_channels = (
        _extract_label_sequence(manifest["channel_names"], "channel_names")
        if manifest.get("channel_names") is not None else None
    )
    std_montage = (
        _extract_label_sequence(manifest["montage_eeg"], "montage_eeg")
        if manifest.get("montage_eeg") is not None else None
    )
    explicit_channels = _merge_explicit_sequences(
        (("channels", manifest.get("channels")), ("schema.channels", schema.get("channels")),
         ("schema.channel_names", schema.get("channel_names"))),
        "channel layout",
    )
    explicit_eeg = _merge_explicit_sequences(
        (("eeg_channels", manifest.get("eeg_channels")), ("schema.eeg_channels", schema.get("eeg_channels")),
         ("schema.montage_eeg", schema.get("montage_eeg"))),
        "EEG channel",
    )
    explicit_tel = _merge_explicit_sequences(
        (("telemetry_channels", manifest.get("telemetry_channels")),
         ("schema.telemetry_channels", schema.get("telemetry_channels"))),
        "telemetry channel",
    )

    canonical_17 = (*UNICORN_CHANNEL_NAMES, *CANONICAL_TELEMETRY_CHANNELS)
    std_channels_tokens = _canonical_token_tuple(std_channels)
    std_montage_tokens = _canonical_token_tuple(std_montage)
    std_channels_default = std_channels is not None and std_channels_tokens == canonical_17
    std_montage_default = std_montage is not None and std_montage_tokens == UNICORN_CHANNEL_NAMES

    if explicit_channels is not None:
        if len(explicit_channels) != 17:
            raise ValueError(f"Archive manifest declares {len(explicit_channels)} channels; expected 17.")
        if std_channels is not None and not std_channels_default and _canonical_token_tuple(explicit_channels) != std_channels_tokens:
            raise ValueError("Archive manifest 'channels' conflicts with 'channel_names'.")
        declared_17 = explicit_channels
        if explicit_eeg is not None:
            if len(explicit_eeg) != 8:
                raise ValueError(f"Archive manifest declares {len(explicit_eeg)} EEG channels; expected 8.")
            exp_eeg_tokens = _canonical_token_tuple(explicit_eeg)
            decl_eeg_tokens = tuple(c for lbl in declared_17 if (c := _normalize_eeg_label(lbl)) is not None)
            if exp_eeg_tokens is None or decl_eeg_tokens != exp_eeg_tokens:
                raise ValueError("Archive manifest 'eeg_channels' conflicts with declared 'channels'.")
        if explicit_tel is not None:
            if len(explicit_tel) != 9:
                raise ValueError(f"Archive manifest declares {len(explicit_tel)} telemetry channels; expected 9.")
            exp_tel_tokens = _canonical_token_tuple(explicit_tel)
            decl_tel_tokens = tuple(c for lbl in declared_17 if (c := _normalize_telemetry_label(lbl)) is not None)
            if exp_tel_tokens is None or decl_tel_tokens != exp_tel_tokens:
                raise ValueError("Archive manifest 'telemetry_channels' conflicts with declared 'channels'.")
    elif explicit_eeg is not None or explicit_tel is not None:
        if explicit_eeg is not None:
            if len(explicit_eeg) != 8:
                raise ValueError(f"Archive manifest declares {len(explicit_eeg)} EEG channels; expected 8.")
            if std_montage is not None and not std_montage_default and _canonical_token_tuple(explicit_eeg) != std_montage_tokens:
                raise ValueError("Archive manifest 'eeg_channels' conflicts with 'montage_eeg'.")
            eeg_8 = explicit_eeg
        elif std_montage is not None and not std_montage_default:
            eeg_8 = std_montage
        elif std_channels is not None and len(std_channels) == 17:
            eeg_8 = std_channels[:8]
        else:
            eeg_8 = list(UNICORN_CHANNEL_NAMES)
        if explicit_tel is not None:
            if len(explicit_tel) != 9:
                raise ValueError(f"Archive manifest declares {len(explicit_tel)} telemetry channels; expected 9.")
            tel_9 = explicit_tel
        elif std_channels is not None and len(std_channels) == 17:
            tel_9 = std_channels[8:17]
        else:
            tel_9 = list(CANONICAL_TELEMETRY_CHANNELS)
        declared_17 = [*eeg_8, *tel_9]
    else:
        if std_channels is not None and len(std_channels) != 17:
            raise ValueError(f"Archive manifest declares {len(std_channels)} channel_names; expected 17.")
        if std_montage is not None and len(std_montage) != 8:
            raise ValueError(f"Archive manifest declares {len(std_montage)} montage_eeg channels; expected 8.")
        if (std_channels is not None and not std_channels_default and std_montage is not None
                and not std_montage_default and _canonical_token_tuple(std_channels[:8]) != std_montage_tokens):
            raise ValueError("Archive manifest 'channel_names' conflicts with 'montage_eeg'.")
        if std_channels is not None and not std_channels_default:
            declared_17 = std_channels
        elif std_montage is not None and not std_montage_default:
            base_tel = std_channels[8:17] if std_channels is not None else list(CANONICAL_TELEMETRY_CHANNELS)
            declared_17 = [*std_montage, *base_tel]
        elif std_channels is not None:
            declared_17 = std_channels
        else:
            declared_17 = list(canonical_17)

    eeg_pos: dict[str, int] = {}
    tel_pos: dict[str, int] = {}
    for col_idx, label in enumerate(declared_17):
        eeg_name = _normalize_eeg_label(label)
        if eeg_name is not None:
            if eeg_name in eeg_pos:
                raise ValueError(f"Archive manifest contains duplicate EEG channel {eeg_name!r}.")
            eeg_pos[eeg_name] = col_idx
            continue
        tel_name = _normalize_telemetry_label(label)
        if tel_name is not None:
            if tel_name in tel_pos:
                raise ValueError(f"Archive manifest contains duplicate telemetry channel {tel_name!r}.")
            tel_pos[tel_name] = col_idx
            continue
        raise ValueError(f"Archive manifest contains unsupported channel label {label!r} at column {col_idx}.")

    missing_eeg = [ch for ch in UNICORN_CHANNEL_NAMES if ch not in eeg_pos]
    if missing_eeg:
        raise ValueError(f"Archive manifest is missing required EEG channel(s): {', '.join(missing_eeg)}.")
    missing_tel = [ch for ch in CANONICAL_TELEMETRY_CHANNELS if ch not in tel_pos]
    if missing_tel:
        raise ValueError(f"Archive manifest is missing required telemetry channel(s): {', '.join(missing_tel)}.")
    return tuple(eeg_pos[ch] for ch in UNICORN_CHANNEL_NAMES), tuple(tel_pos[ch] for ch in CANONICAL_TELEMETRY_CHANNELS)


def canonicalize_gteg_raw_eeg(
    raw_eeg: np.ndarray,
    eeg_indices: Sequence[int],
    tel_indices: Sequence[int],
) -> np.ndarray:
    """Return ``raw_eeg`` in canonical 8 EEG + 9 telemetry column order (zero-copy when identity)."""
    eeg_t = tuple(int(i) for i in eeg_indices)
    tel_t = tuple(int(i) for i in tel_indices)
    if eeg_t == (0, 1, 2, 3, 4, 5, 6, 7) and tel_t == (8, 9, 10, 11, 12, 13, 14, 15, 16):
        return raw_eeg
    return raw_eeg[:, [*eeg_t, *tel_t]]


def _paths_collide(path_a: Path | str, path_b: Path | str) -> bool:
    """Return True if two paths resolve to the same file via samefile() or Path.resolve()."""
    pa = Path(path_a).expanduser()
    pb = Path(path_b).expanduser()
    try:
        if pa.exists() and pb.exists() and os.path.samefile(pa, pb):
            return True
    except OSError:
        pass
    try:
        if pa.resolve(strict=False) == pb.resolve(strict=False):
            return True
    except OSError:
        pass
    try:
        if (pa.parent.resolve(strict=False) / pa.name) == (pb.parent.resolve(strict=False) / pb.name):
            return True
    except OSError:
        pass
    return False


def _validate_no_path_collisions(
    input_path: Path | str,
    outputs: Sequence[tuple[str, Path | str]],
) -> None:
    """Validate that no output path collides with the input archive or with any other output path."""
    in_p = Path(input_path)
    normalized: list[tuple[str, Path]] = [(label, Path(p)) for label, p in outputs]
    for label, out_p in normalized:
        if _paths_collide(in_p, out_p):
            raise ValueError(
                f"Output path {label} ({out_p}) collides with input --gteg ({in_p}); "
                "refusing to overwrite input archive."
            )
    for idx in range(len(normalized)):
        label_a, path_a = normalized[idx]
        for jdx in range(idx + 1, len(normalized)):
            label_b, path_b = normalized[jdx]
            if _paths_collide(path_a, path_b):
                raise ValueError(
                    f"Output paths {label_a} ({path_a}) and {label_b} ({path_b}) "
                    "resolve to the same destination."
                )


# ---------------------------------------------------------------------------
# Shared Helpers (Atomic JSON, FFmpeg Lookup, Alpha Extraction)
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    clean = sanitize_for_json(dict(payload))
    serialized = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(Path(path), serialized)
    return clean


def _find_ffmpeg_binary() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidates: list[Path] = [
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
    ]
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe")
        choco = os.environ.get("ChocolateyInstall") or r"C:\ProgramData\chocolatey"
        candidates.append(Path(choco) / "bin" / "ffmpeg.exe")
        user_prof = os.environ.get("USERPROFILE")
        if user_prof:
            candidates.append(Path(user_prof) / "scoop" / "shims" / "ffmpeg.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _win32_popen_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        flag = int(getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0)
        if flag:
            return {"creationflags": flag}
    return {}


def _opt_finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        f = float(val)
        if math.isfinite(f):
            return f
    return None


def _extract_alpha_table(
    session: GtegSession,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]] | None:
    """Extract (seg_ids, end_rows, deltas_col, {'PO7','Oz','PO8'}) from session.alpha_10hz."""
    alpha = session.alpha_10hz
    if alpha is None or int(alpha.shape[0]) == 0:
        return None

    n_rows = int(alpha.shape[0])
    cols = list(session.alpha_10hz_columns or ALPHA_10HZ_COLUMNS)
    is_struct = alpha.dtype.names is not None
    col_map = {name: idx for idx, name in enumerate(cols)}

    def _col(name: str, default: float = math.nan) -> np.ndarray:
        if is_struct:
            if name in alpha.dtype.names:
                return np.asarray(alpha[name], dtype=np.float64)
            return np.full(n_rows, default, dtype=np.float64)
        idx = col_map.get(name)
        if idx is None or idx >= alpha.shape[1]:
            return np.full(n_rows, default, dtype=np.float64)
        return np.asarray(alpha[:, idx], dtype=np.float64)

    seg_col = _col("segment_id", 1.0)
    end_col = _col("window_end_sample_index", math.nan)
    delta_col = _col("delta_samples_in_segment", math.nan)
    po7 = _col("po7_alpha_uv2", math.nan)
    oz = _col("oz_alpha_uv2", math.nan)
    po8 = _col("po8_alpha_uv2", math.nan)

    valid = np.isfinite(seg_col) & np.isfinite(end_col)
    if not np.any(valid):
        return None

    segs = np.rint(seg_col[valid]).astype(np.int64)
    ends = np.rint(end_col[valid]).astype(np.int64)
    deltas = delta_col[valid]
    return segs, ends, deltas, {"PO7": po7[valid], "Oz": oz[valid], "PO8": po8[valid]}


def _check_alpha_deltas_all_25(
    segs: np.ndarray,
    ends: np.ndarray,
    deltas_col: np.ndarray,
) -> tuple[bool | None, int | None, int | None]:
    """Verify 100% of within-segment consecutive estimates are exact 25 samples apart."""
    actual_deltas: list[int] = []
    col_mismatch = 0
    for i in range(1, segs.size):
        if segs[i] == segs[i - 1]:
            d = int(ends[i] - ends[i - 1])
            actual_deltas.append(d)
            d_col = float(deltas_col[i])
            if not math.isfinite(d_col) or d_col != float(d):
                col_mismatch += 1
    if not actual_deltas:
        return None, None, None
    min_d = int(min(actual_deltas))
    max_d = int(max(actual_deltas))
    all_25 = bool(min_d == HOP_SAMPLES and max_d == HOP_SAMPLES and col_mismatch == 0)
    return all_25, min_d, max_d


def _compute_fallback_10hz_alpha(
    raw_eeg: np.ndarray,
    span_end: int,
    fs: float = FS_HZ,
    *,
    eeg_indices: Sequence[int] | None = None,
    tel_indices: Sequence[int] | None = None,
    counters_u32: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute exact lsl_oz.py 500-sample / 25-sample-hop alpha via PosteriorAlphaTracker."""
    n = min(int(raw_eeg.shape[0]), span_end)
    if n < WIN_SAMPLES or raw_eeg.ndim != 2 or raw_eeg.shape[1] < 17:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, {ch: empty_f for ch in POSTERIOR_LABELS}

    eeg_blk = raw_eeg[:n, :8] if eeg_indices is None else raw_eeg[:n, [int(i) for i in eeg_indices]]
    tel_blk = raw_eeg[:n, 8:17] if tel_indices is None else raw_eeg[:n, [int(i) for i in tel_indices]]
    if counters_u32 is not None and len(counters_u32) >= n:
        tel_blk = np.asarray(tel_blk, dtype=np.float64).copy()
        tel_blk[:, 7] = np.asarray(counters_u32[:n], dtype=np.float64)

    fs_safe = float(fs) if math.isfinite(float(fs)) and float(fs) > 0.0 else FS_HZ
    tracker = PosteriorAlphaTracker(
        sampling_rate=fs_safe,
        win_samples=WIN_SAMPLES,
        hop_samples=HOP_SAMPLES,
    )
    ests = tracker.push_frame(
        eeg_blk,
        tel_blk,
        arrival_mono_s=float(n) / fs_safe,
        recorded_sample_index=0,
    )
    if not ests:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, {ch: empty_f for ch in POSTERIOR_LABELS}

    return (
        np.asarray([e.segment_id for e in ests], dtype=np.int64),
        np.asarray([e.window_end_sample_index for e in ests], dtype=np.int64),
        {
            "PO7": np.asarray([e.po7_uv2 for e in ests], dtype=np.float64),
            "Oz": np.asarray([e.oz_uv2 for e in ests], dtype=np.float64),
            "PO8": np.asarray([e.po8_uv2 for e in ests], dtype=np.float64),
        },
    )


# ---------------------------------------------------------------------------
# 1. Strict RFC-8259 Game Session Summary Generator (Pure Python + NumPy)
# ---------------------------------------------------------------------------


def _load_session_for_doodle_replay(src_path: Path) -> GtegSession:
    """Load `.gteg` (with SHA-256 check) or `.bdf`/`.edf`/`.csv` into a 250 Hz `GtegSession`."""
    if src_path.suffix.lower() == ".gteg":
        return read_gteg(src_path, verify_checksums=True)
    from gteg_export import load_any_recording_session

    session, _ = load_any_recording_session(
        src_path,
        default_sample_rate_hz=FS_HZ,
        target_sample_rate_hz=FS_HZ,
        verify_checksums=True,
    )
    return session


def summarize_doodle_session(gteg_path: Path | str) -> dict[str, Any]:
    """Compute strict RFC-8259 JSON-safe summary metrics for a Doodle Jump `.gteg`/`.bdf` session."""
    src_path = Path(gteg_path)
    session = _load_session_for_doodle_replay(src_path)
    manifest = session.manifest
    raw = session.raw_eeg
    eeg_idx, tel_idx = resolve_gteg_channel_layout(session)
    raw_canon = canonicalize_gteg_raw_eeg(raw, eeg_idx, tel_idx).astype(np.float64, copy=True)
    c_u32 = getattr(session, "counters_u32", None)
    if c_u32 is not None and len(c_u32) == len(raw_canon):
        raw_canon[:, COUNTER_COL_IDX] = np.asarray(c_u32, dtype=np.float64)
    n_samples = int(raw.shape[0])
    fs_raw = _opt_finite_float(manifest.get("sample_rate_hz"))
    fs = fs_raw if fs_raw is not None and fs_raw > 0.0 else FS_HZ
    duration_s = float(n_samples / fs) if fs > 0.0 else 0.0

    source_mode = str(manifest.get("source_mode") or "synthetic_test")
    device_meta = manifest.get("device") if isinstance(manifest.get("device"), Mapping) else {}
    device_serial = str(device_meta.get("serial") or "UNKNOWN")

    if n_samples > 0:
        val_col = raw_canon[:, VALIDATION_COL_IDX]
        invalid_count = int(np.sum(~(np.isfinite(val_col) & (val_col == 1.0))))
        invalid_pct = float(100.0 * invalid_count / n_samples)
    else:
        invalid_count = 0
        invalid_pct = 0.0

    game_meta = manifest.get("game") if isinstance(manifest.get("game"), Mapping) else {}
    calibration: dict[str, Any] | None
    if isinstance(game_meta.get("calibration"), Mapping):
        calibration = sanitize_for_json(dict(game_meta["calibration"]))
        calibration.setdefault("used_all_valid_fallback", False)
        calibration["used_all_valid_fallback"] = bool(calibration["used_all_valid_fallback"])
    else:
        calibration = None

    events = session.events or []
    game_states = session.game_state or []
    n_game_states = len(game_states)

    scores: list[int] = []
    round_indices: set[int] = set()
    ratios: list[float] = []
    state_raw_ptps: list[float] = []
    last_state_ch_mode: str | None = None
    last_state_guard_mode: str | None = None
    last_state_sensitivity: str | None = None
    boost_active_count = 0
    artifact_pause_count = 0

    for st in game_states:
        if not isinstance(st, Mapping):
            continue
        sc = _opt_finite_float(st.get("score"))
        if sc is not None:
            scores.append(int(sc))
        bsc = _opt_finite_float(st.get("best_score"))
        if bsc is not None:
            scores.append(int(bsc))
        r_idx = _opt_finite_float(st.get("round_index"))
        if r_idx is not None and int(r_idx) > 0:
            round_indices.add(int(r_idx))
        ar = _opt_finite_float(st.get("alpha_ratio"))
        if ar is not None:
            ratios.append(ar)
        rp = _opt_finite_float(st.get("raw_ptp_uv"))
        if rp is not None and rp >= 0.0:
            state_raw_ptps.append(rp)
        if isinstance(st.get("channel_mode"), str) and st["channel_mode"]:
            last_state_ch_mode = st["channel_mode"]
        if isinstance(st.get("guard_mode"), str) and st["guard_mode"]:
            last_state_guard_mode = st["guard_mode"]
        if isinstance(st.get("sensitivity"), str) and st["sensitivity"]:
            last_state_sensitivity = st["sensitivity"]
        bu = _opt_finite_float(st.get("boost_u"))
        if bu is not None and bu >= ALPHA_UPDRAFT_THRESHOLD:
            boost_active_count += 1
        if str(st.get("state") or "") == "artifact_pause" or st.get("signal_ok") is False:
            artifact_pause_count += 1

    meta_peak = _opt_finite_float(game_meta.get("peak_score"))
    if meta_peak is not None:
        scores.append(int(meta_peak))
    peak_score = max(scores) if scores else 0

    round_start_events = sum(
        1
        for ev in events
        if isinstance(ev, Mapping) and str(ev.get("phase") or "") == "ROUND_START"
    )
    n_rounds = max(round_start_events, len(round_indices))

    channel_mode: str | None = None
    if isinstance(game_meta.get("channel_mode"), str) and game_meta["channel_mode"]:
        channel_mode = str(game_meta["channel_mode"])
    elif last_state_ch_mode is not None:
        channel_mode = last_state_ch_mode
    elif isinstance(calibration, Mapping) and isinstance(calibration.get("channel_mode"), str):
        channel_mode = str(calibration["channel_mode"])

    guard_mode: str | None = None
    if isinstance(game_meta.get("guard_mode"), str) and game_meta["guard_mode"]:
        guard_mode = str(game_meta["guard_mode"])
    elif last_state_guard_mode is not None:
        guard_mode = last_state_guard_mode

    sensitivity: str | None = None
    if isinstance(game_meta.get("sensitivity"), str) and game_meta["sensitivity"]:
        sensitivity = str(game_meta["sensitivity"])
    elif last_state_sensitivity is not None:
        sensitivity = last_state_sensitivity

    used_all_valid_fallback: bool | None
    if isinstance(calibration, Mapping):
        used_all_valid_fallback = bool(calibration.get("used_all_valid_fallback", False))
    elif game_meta.get("used_all_valid_fallback") is not None:
        used_all_valid_fallback = bool(game_meta.get("used_all_valid_fallback"))
    else:
        used_all_valid_fallback = None

    meta_dr = _opt_finite_float(game_meta.get("dropout_resets"))
    if meta_dr is not None and meta_dr >= 0.0:
        dropout_resets = int(round(meta_dr))
    else:
        dropout_resets = int(count_dropout_resets_from_raw(raw_canon))

    raw_ptp_uv: float | None
    if state_raw_ptps:
        raw_ptp_uv = round(max(state_raw_ptps), 4)
    else:
        meta_rp = _opt_finite_float(game_meta.get("raw_ptp_uv"))
        if meta_rp is not None and meta_rp >= 0.0:
            raw_ptp_uv = round(meta_rp, 4)
        else:
            raw_ptp_uv = compute_max_raw_ptp_uv_from_raw(
                raw_canon,
                fs_hz=fs,
                channel_mode=(
                    channel_mode if channel_mode in ("oz", "posterior_mean") else "oz"
                ),
            )

    alpha_table = _extract_alpha_table(session)
    if alpha_table is not None:
        segs, ends, deltas_col, alpha_dict = alpha_table
        alpha_10hz_count = int(segs.size)
        within_all_25, min_delta, max_delta = _check_alpha_deltas_all_25(segs, ends, deltas_col)
    elif n_samples >= WIN_SAMPLES:
        fb_segs, fb_ends, fb_dict = _compute_fallback_10hz_alpha(
            raw,
            span_end=n_samples,
            fs=fs,
            eeg_indices=eeg_idx,
            tel_indices=tel_idx,
            counters_u32=getattr(session, "counters_u32", None),
        )
        alpha_10hz_count = int(fb_segs.size)
        if alpha_10hz_count > 0:
            fb_deltas = np.full(alpha_10hz_count, np.nan, dtype=np.float64)
            for k in range(1, alpha_10hz_count):
                if fb_segs[k] == fb_segs[k - 1]:
                    fb_deltas[k] = float(fb_ends[k] - fb_ends[k - 1])
            within_all_25, min_delta, max_delta = _check_alpha_deltas_all_25(
                fb_segs, fb_ends, fb_deltas
            )
            alpha_dict = fb_dict
        else:
            within_all_25, min_delta, max_delta = None, None, None
            alpha_dict = {}
    else:
        alpha_10hz_count = 0
        within_all_25, min_delta, max_delta = None, None, None
        alpha_dict = {}

    if not ratios and alpha_dict:
        base_uv2 = (
            _opt_finite_float(calibration.get("baseline_median_uv2"))
            if isinstance(calibration, Mapping)
            else None
        )
        if base_uv2 is None:
            base_uv2 = _opt_finite_float(game_meta.get("baseline_uv2"))
        ch_mode = str(channel_mode or "oz")
        if base_uv2 is not None and base_uv2 > 0.0:
            if ch_mode == "posterior_mean":
                vals = (alpha_dict["PO7"] + alpha_dict["Oz"] + alpha_dict["PO8"]) / 3.0
            else:
                vals = alpha_dict["Oz"]
            fin = vals[np.isfinite(vals)]
            if fin.size > 0:
                ratios = (fin / base_uv2).tolist()

    mean_alpha_ratio: float | None = float(np.mean(ratios)) if ratios else None
    boost_active_pct = (
        float(100.0 * boost_active_count / n_game_states) if n_game_states > 0 else 0.0
    )
    artifact_pause_pct = (
        float(100.0 * artifact_pause_count / n_game_states) if n_game_states > 0 else 0.0
    )

    proto_raw = game_meta.get("protocol_runs")
    protocol_runs: list[dict[str, Any]] = []
    if isinstance(proto_raw, Mapping) and isinstance(proto_raw.get("runs"), list):
        protocol_runs = [sanitize_for_json(dict(r)) for r in proto_raw["runs"] if isinstance(r, Mapping)]

    summary = {
        "gteg_path": str(src_path),
        "source_mode": source_mode,
        "device_serial": device_serial,
        "sample_rate_hz": fs,
        "duration_s": duration_s,
        "n_samples": n_samples,
        "invalid_count": invalid_count,
        "invalid_pct": invalid_pct,
        "dropout_resets": int(dropout_resets),
        "raw_ptp_uv": raw_ptp_uv,
        "peak_score": int(peak_score),
        "n_rounds": int(n_rounds),
        "channel_mode": channel_mode,
        "guard_mode": guard_mode,
        "sensitivity": sensitivity,
        "used_all_valid_fallback": used_all_valid_fallback,
        "calibration": calibration,
        "alpha_10hz_count": int(alpha_10hz_count),
        "within_segment_deltas_all_25": within_all_25,
        "alpha_10hz_min_delta_samples": min_delta,
        "alpha_10hz_max_delta_samples": max_delta,
        "mean_alpha_ratio": mean_alpha_ratio,
        "boost_active_pct": boost_active_pct,
        "artifact_pause_pct": artifact_pause_pct,
        "n_game_states": int(n_game_states),
        "n_events": len(events),
        "protocol_run_count": len(protocol_runs),
        "protocol_runs": protocol_runs,
    }
    return sanitize_for_json(summary)


# ---------------------------------------------------------------------------
# 2. Deterministic Offscreen Original Qt UI (`ViewerWindow` + `DoodleJumpPlugin`) MP4 Renderer
# ---------------------------------------------------------------------------


def _ensure_offscreen_qt_environment() -> None:
    """Configure macOS writable-temp Qt plugin mirror and offscreen QPA lazily before PySide6 import."""
    global _QT_PLUGIN_TEMP_DIR
    if str(_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(_REPO_DIR))
    if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
        mirror_plugins = _REPO_DIR / "qt_plugins_mirror" / "plugins"
        if mirror_plugins.is_dir():
            os.environ["QT_PLUGIN_PATH"] = str(mirror_plugins)
        else:
            spec = importlib.util.find_spec("PySide6")
            if spec is not None and spec.submodule_search_locations:
                src_qt = Path(spec.submodule_search_locations[0]).resolve() / "Qt"
                src_plugins = src_qt / "plugins"
                if src_plugins.is_dir():
                    tmp_mirror = tempfile.TemporaryDirectory(
                        prefix="unicorn-qt-replay-",
                        ignore_cleanup_errors=True,
                    )
                    _QT_PLUGIN_TEMP_DIR = tmp_mirror
                    atexit.register(tmp_mirror.cleanup)
                    root = Path(tmp_mirror.name)
                    if (src_qt / "lib").is_dir():
                        os.symlink(str(src_qt / "lib"), str(root / "lib"))
                    uf_hidden = getattr(stat, "UF_HIDDEN", 0)
                    for plugin in src_plugins.glob("*/*.dylib"):
                        link = root / "plugins" / plugin.parent.name / plugin.name
                        link.parent.mkdir(parents=True, exist_ok=True)
                        os.symlink(str(plugin), str(link))
                        if uf_hidden and hasattr(os, "lchflags"):
                            st = os.lstat(link)
                            flags = getattr(st, "st_flags", 0)
                            if flags & uf_hidden:
                                os.lchflags(link, flags & ~uf_hidden)
                    os.environ["QT_PLUGIN_PATH"] = str(root / "plugins")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _supports_videotoolbox(ffmpeg_bin: str) -> bool:
    """Check once per process whether `h264_videotoolbox` encodes cleanly on this host."""
    global _VIDEOTOOLBOX_AVAILABLE
    if _VIDEOTOOLBOX_AVAILABLE is not None:
        return _VIDEOTOOLBOX_AVAILABLE
    if sys.platform != "darwin":
        _VIDEOTOOLBOX_AVAILABLE = False
        return False
    probe_cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:r=10:d=0.1",
        "-c:v",
        "h264_videotoolbox",
        "-b:v",
        "1M",
        "-allow_sw",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(
            probe_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
            **_win32_popen_kwargs(),
        )
        _VIDEOTOOLBOX_AVAILABLE = res.returncode == 0
    except Exception:
        _VIDEOTOOLBOX_AVAILABLE = False
    return _VIDEOTOOLBOX_AVAILABLE


def _build_ffmpeg_encode_cmd(
    ffmpeg_bin: str,
    *,
    render_w: int,
    render_h: int,
    out_w: int,
    out_h: int,
    fps_int: int,
    tmp_mp4: Path,
    use_videotoolbox: bool,
) -> list[str]:
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{render_w}x{render_h}",
        "-r",
        str(fps_int),
        "-i",
        "-",
    ]
    if (render_w, render_h) != (out_w, out_h):
        cmd.extend(["-vf", f"scale={out_w}:{out_h}:flags=lanczos"])
    if use_videotoolbox:
        cmd.extend(["-c:v", "h264_videotoolbox", "-b:v", "8M", "-allow_sw", "1"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
    cmd.extend(
        [
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_mp4),
        ]
    )
    return cmd


def render_doodle_replay_mp4(
    gteg_path: Path | str,
    out_mp4: Path | str | None = None,
    *,
    fps: int = DEFAULT_FPS,
    max_duration_s: float | None = None,
    width: int = REPLAY_WIDTH,
    height: int = REPLAY_HEIGHT,
) -> dict[str, Any]:
    """Render an authentic H.264 MP4 of the real `ViewerWindow` + `DoodleJumpPlugin` Qt UI.

    Mounts `DoodleJumpPlugin` onto `ViewerWindow` offscreen (zero live threads,
    zero Bluetooth handles, zero macOS Screen Recording permissions), seeks the
    archive deterministically frame-by-frame, renders into a single reusable
    `RGBA8888` `QImage`, and streams raw RGBA frames into `ffmpeg`.
    """
    src_path = Path(gteg_path)
    if isinstance(fps, bool) or not math.isfinite(float(fps)):
        raise ValueError(f"fps must satisfy 5 <= fps <= 60, got {fps}")
    fps_int = int(fps)
    if not (5 <= fps_int <= 60):
        raise ValueError(f"fps must satisfy 5 <= fps <= 60, got {fps}")
    if max_duration_s is not None and (
        isinstance(max_duration_s, bool)
        or not math.isfinite(float(max_duration_s))
        or float(max_duration_s) <= 0.0
    ):
        raise ValueError(f"max_duration_s must be finite and > 0, got {max_duration_s}")
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not math.isfinite(float(width))
        or not math.isfinite(float(height))
        or int(width) < 160
        or int(height) < 120
    ):
        raise ValueError(f"width/height must be finite and >= 160x120, got {width}x{height}")

    # Enforce even output dimensions required by yuv420p
    out_w = max(160, int(width) - (int(width) % 2))
    out_h = max(120, int(height) - (int(height) % 2))

    # Render ViewerWindow at aspect-preserving desktop geometry if small output dimensions were requested
    if out_w < _MIN_NATIVE_LAYOUT_W or out_h < _MIN_NATIVE_LAYOUT_H:
        scale_f = max(1.0, _MIN_NATIVE_LAYOUT_W / float(out_w), _MIN_NATIVE_LAYOUT_H / float(out_h))
        render_w = int(math.ceil(out_w * scale_f))
        render_h = int(math.ceil(out_h * scale_f))
        render_w += render_w % 2
        render_h += render_h % 2
    else:
        render_w, render_h = out_w, out_h

    target_out = (
        Path(out_mp4)
        if out_mp4 is not None
        else src_path.with_name(f"{src_path.stem}_doodle_replay.mp4")
    )
    _validate_no_path_collisions(src_path, [("--out-mp4", target_out)])

    def _error_result(msg: str) -> dict[str, Any]:
        return {
            "created": False,
            "path": str(target_out),
            "fps": fps_int,
            "duration_s": 0.0,
            "frame_count": 0,
            "width": out_w,
            "height": out_h,
            "size_bytes": 0,
            "error": msg,
        }

    ffmpeg_bin = _find_ffmpeg_binary()
    if not ffmpeg_bin:
        return _error_result("ffmpeg binary not found in PATH or /opt/homebrew/bin/ffmpeg")

    if not src_path.is_file():
        return _error_result(f"Recording file does not exist: {src_path}")

    try:
        session = _load_session_for_doodle_replay(src_path)
    except Exception as exc:
        return _error_result(f"Failed to read recording: {exc}")

    n_total = int(session.raw_eeg.shape[0])
    if n_total == 0:
        return _error_result("Recording contains 0 EEG samples")

    manifest = session.manifest
    fs_opt = _opt_finite_float(manifest.get("sample_rate_hz"))
    fs = fs_opt if fs_opt is not None and fs_opt > 0.0 else FS_HZ

    # Budget MP4 duration on the exact same elapsed archive clock as ArchiveReplayTimeline
    from plugins.doodle_jump.archive_timeline import ArchiveReplayTimeline

    timeline_probe = ArchiveReplayTimeline(session)
    full_archive_duration_s = max(float(timeline_probe.duration_s), n_total / fs)
    if timeline_probe.state_monos:
        full_archive_duration_s = max(
            full_archive_duration_s,
            float(timeline_probe.state_monos[-1]) - float(timeline_probe.start_mono_s),
        )
    replay_duration_s = (
        min(full_archive_duration_s, float(max_duration_s))
        if max_duration_s is not None
        else full_archive_duration_s
    )
    replay_duration_s = max(1.0 / fs, replay_duration_s)
    n_frames = max(1, int(round(replay_duration_s * fps_int)))

    game_meta = manifest.get("game") if isinstance(manifest.get("game"), Mapping) else {}
    guard_mode = str(game_meta.get("guard_mode") or "dry_cap")
    if guard_mode not in ("dry_cap", "standard", "dropout_only"):
        guard_mode = "dry_cap"
    sensitivity = str(game_meta.get("sensitivity") or "balanced")
    if sensitivity not in ("easy", "balanced", "challenge"):
        sensitivity = "balanced"
    dev_meta = manifest.get("device") if isinstance(manifest.get("device"), Mapping) else {}
    serial = str(dev_meta.get("serial") or "").strip()

    try:
        _ensure_offscreen_qt_environment()
        from PySide6.QtCore import QCoreApplication, QTimer
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication, QMainWindow, QToolTip

        import view_eeg
        from eeg_stream import DisplaySink
        from eeg_typography import ui_font
        from eeg_window import ViewerWindow
        from nf_doodle_plugin import DoodleJumpPlugin
    except Exception as exc:
        return _error_result(f"Failed to initialize offscreen Qt UI: {type(exc).__name__}: {exc}")

    def _encode_pass(use_vt: bool) -> dict[str, Any]:
        qapp = QApplication.instance()
        if qapp is None:
            QCoreApplication.setApplicationName("gtec-Unicorn Studio")
            qapp = QApplication([])
            QApplication.setApplicationDisplayName("gtec-Unicorn Studio")
            QApplication.setFont(ui_font(13))
            QToolTip.setFont(ui_font(12))

        win: QMainWindow | None = None
        viewer: ViewerWindow | None = None
        plugin: DoodleJumpPlugin | None = None
        proc: subprocess.Popen[bytes] | None = None
        stderr_thread: threading.Thread | None = None
        stderr_chunks: list[bytes] = []

        target_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = target_out.with_name(
            f".{target_out.name}.tmp.{os.getpid()}.{time.monotonic_ns()}.mp4"
        )

        def _drain_stderr(pipe: Any) -> None:
            try:
                while True:
                    chunk = pipe.read(4096)
                    if not chunk:
                        break
                    if len(stderr_chunks) < 64:
                        stderr_chunks.append(chunk)
            except Exception:
                pass

        try:
            v_argv = ["--simulate", "--notch", "60", "--frame-size", "10"]
            viewer_args = view_eeg.parse_args(v_argv)
            if serial and serial != "UNKNOWN":
                viewer_args.serial = serial
            if str(manifest.get("source_mode") or "") == "live_bluetooth":
                viewer_args.simulate = False

            buf = DisplaySink(
                max(60.0, float(viewer_args.window), float(viewer_args.epoch)),
                fs,
                viewer_args.notch,
            )
            win = QMainWindow()
            viewer = ViewerWindow(win, viewer_args, buf)
            if hasattr(viewer, "timer") and viewer.timer is not None:
                viewer.timer.stop()

            plugin = DoodleJumpPlugin(
                guard_mode=guard_mode,
                sensitivity=sensitivity,
            )
            ws = plugin.mount(viewer, buf)
            plugin.activate_page()

            if hasattr(plugin, "load_archive_for_render") and callable(
                plugin.load_archive_for_render
            ):
                plugin.load_archive_for_render(session, path=src_path)
            else:
                ws.load_replay_gteg(src_path)

            # Stop all background QTimers so frame stepping is 100% deterministic
            for timer_obj in win.findChildren(QTimer):
                timer_obj.stop()

            win.resize(render_w, render_h)
            win.show()
            qapp.processEvents()

            qimage = QImage(render_w, render_h, QImage.Format.Format_RGBA8888)
            qimage.fill(0)
            row_bytes = render_w * 4
            packed_buf = (
                bytearray(row_bytes * render_h)
                if qimage.bytesPerLine() != row_bytes
                else None
            )

            cmd = _build_ffmpeg_encode_cmd(
                ffmpeg_bin,
                render_w=render_w,
                render_h=render_h,
                out_w=out_w,
                out_h=out_h,
                fps_int=fps_int,
                tmp_mp4=tmp_mp4,
                use_videotoolbox=use_vt,
            )
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                **_win32_popen_kwargs(),
            )
            assert proc.stdin is not None and proc.stderr is not None
            stderr_thread = threading.Thread(
                target=_drain_stderr, args=(proc.stderr,), daemon=True
            )
            stderr_thread.start()

            has_seek_fn = hasattr(plugin, "seek_archive_time") and callable(
                plugin.seek_archive_time
            )
            max_t_s = max(0.0, replay_duration_s - 1.0 / fs)
            pipe_broken = False

            for frame_idx in range(n_frames):
                if proc.poll() is not None:
                    pipe_broken = True
                    break
                t_rel_s = (
                    max_t_s
                    if n_frames == 1
                    else min(replay_duration_s, frame_idx / float(fps_int))
                )
                if has_seek_fn:
                    plugin.seek_archive_time(t_rel_s)
                elif len(ws._replay_states) > 0:
                    st_idx = min(
                        len(ws._replay_states) - 1,
                        int(round((t_rel_s / max(replay_duration_s, 1e-6)) * (len(ws._replay_states) - 1))),
                    )
                    ws._on_replay_scrub(st_idx)

                win.render(qimage)
                stride = qimage.bytesPerLine()
                bits_mv = memoryview(qimage.constBits())
                try:
                    if packed_buf is None:
                        proc.stdin.write(bits_mv[: row_bytes * render_h])
                    else:
                        for y in range(render_h):
                            src_off = y * stride
                            dst_off = y * row_bytes
                            packed_buf[dst_off : dst_off + row_bytes] = bits_mv[
                                src_off : src_off + row_bytes
                            ]
                        proc.stdin.write(packed_buf)
                except (BrokenPipeError, OSError):
                    pipe_broken = True
                    break

            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except (BrokenPipeError, OSError):
                pipe_broken = True

            ret = proc.wait(timeout=120.0)
            if stderr_thread is not None:
                stderr_thread.join(timeout=5.0)

            if ret != 0 or pipe_broken:
                err_tail = (
                    b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()[-600:]
                )
                msg_prefix = (
                    f"ffmpeg exited early (code {ret})"
                    if pipe_broken and ret == 0
                    else f"ffmpeg exited with code {ret}"
                )
                return _error_result(
                    f"{msg_prefix}: {err_tail}" if err_tail else msg_prefix
                )

            if not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
                return _error_result("ffmpeg produced missing or empty MP4 output")

            os.replace(tmp_mp4, target_out)
            size_bytes = int(target_out.stat().st_size)
            return {
                "created": True,
                "path": str(target_out),
                "fps": fps_int,
                "duration_s": float(n_frames / fps_int),
                "frame_count": int(n_frames),
                "width": out_w,
                "height": out_h,
                "size_bytes": size_bytes,
                "error": None,
            }
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
            if stderr_thread is not None:
                stderr_thread.join(timeout=2.0)
            err_tail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()[-400:]
            detail = f"{type(exc).__name__}: {exc}"
            if err_tail:
                detail += f" | ffmpeg: {err_tail}"
            return _error_result(detail)
        finally:
            if plugin is not None:
                try:
                    plugin.unmount()
                except Exception:
                    pass
            if viewer is not None:
                if hasattr(viewer, "plugin_host") and viewer.plugin_host is not None:
                    try:
                        viewer.plugin_host.unmount_all()
                    except Exception:
                        pass
                if getattr(viewer, "_color_scheme_connected", True):
                    if hasattr(viewer, "_color_scheme_connected"):
                        viewer._color_scheme_connected = False
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            QApplication.styleHints().colorSchemeChanged.disconnect(
                                viewer.apply_appearance
                            )
                    except Exception:
                        pass
                for timer_obj in viewer.findChildren(QTimer):
                    timer_obj.stop()
                try:
                    viewer.close()
                    viewer.deleteLater()
                except Exception:
                    pass
            if win is not None:
                for timer_obj in win.findChildren(QTimer):
                    timer_obj.stop()
                try:
                    win.close()
                    win.deleteLater()
                except Exception:
                    pass
            try:
                qapp.processEvents()
            except Exception:
                pass
            if proc is not None:
                for stream in (proc.stdin, proc.stderr):
                    if stream is not None and not stream.closed:
                        try:
                            stream.close()
                        except OSError:
                            pass
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            if tmp_mp4.exists():
                try:
                    tmp_mp4.unlink()
                except OSError:
                    pass

    prefer_vt = _supports_videotoolbox(ffmpeg_bin)
    res_primary = _encode_pass(prefer_vt)
    if res_primary.get("created") or not prefer_vt:
        return res_primary
    return _encode_pass(False)


# ---------------------------------------------------------------------------
# 3. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render a deterministic offscreen gtec-Unicorn Studio + Doodle Jump "
            "Qt UI replay MP4 and strict RFC-8259 session summary from a .gteg archive."
        )
    )
    parser.add_argument(
        "--gteg",
        type=Path,
        required=True,
        help="Path to a Doodle Jump or gtec-Unicorn Studio .gteg v1.0 archive.",
    )
    parser.add_argument(
        "--out-mp4",
        type=Path,
        default=None,
        help="Output MP4 path (default: <gteg_dir>/<stem>_doodle_replay.mp4).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help="Replay video frame rate (5..60; default: 20).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=REPLAY_WIDTH,
        help=f"Output video width in pixels (>= 160; default: {REPLAY_WIDTH}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=REPLAY_HEIGHT,
        help=f"Output video height in pixels (>= 120; default: {REPLAY_HEIGHT}).",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=None,
        help="Optional maximum replay duration in seconds (> 0).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write strict RFC-8259 JSON session summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if not (5 <= args.fps <= 60):
        parser.error("--fps must satisfy 5 <= fps <= 60")
    if args.width < 160 or args.height < 120:
        parser.error("--width/--height must be >= 160x120")
    if args.max_duration_s is not None and (
        not math.isfinite(args.max_duration_s) or args.max_duration_s <= 0.0
    ):
        parser.error("--max-duration-s must be finite and > 0")

    gteg_path: Path = args.gteg
    if not gteg_path.exists() or not gteg_path.is_file():
        parser.error(f"--gteg does not exist or is not a file: {gteg_path}")
    if gteg_path.suffix.lower() != ".gteg":
        parser.error(f"--gteg must end with .gteg: {gteg_path}")
    if args.out_mp4 is not None:
        if args.out_mp4.exists() and args.out_mp4.is_dir():
            parser.error(f"--out-mp4 must be a file path, not a directory: {args.out_mp4}")
        if args.out_mp4.suffix.lower() != ".mp4":
            parser.error(f"--out-mp4 must end with .mp4: {args.out_mp4}")
    if args.summary_json is not None and args.summary_json.exists() and args.summary_json.is_dir():
        parser.error(f"--summary-json must be a file path, not a directory: {args.summary_json}")

    effective_out_mp4 = (
        args.out_mp4
        if args.out_mp4 is not None
        else gteg_path.with_name(f"{gteg_path.stem}_doodle_replay.mp4")
    )
    output_targets: list[tuple[str, Path]] = [("--out-mp4", effective_out_mp4)]
    if args.summary_json is not None:
        output_targets.append(("--summary-json", args.summary_json))
    try:
        _validate_no_path_collisions(gteg_path, output_targets)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        summary = summarize_doodle_session(gteg_path)
        if args.summary_json is not None:
            _atomic_write_json(args.summary_json, summary)

        replay_info = render_doodle_replay_mp4(
            gteg_path,
            out_mp4=args.out_mp4,
            fps=args.fps,
            max_duration_s=args.max_duration_s,
            width=args.width,
            height=args.height,
        )
    except KeyboardInterrupt:
        if sys.stderr is not None:
            print("Interrupted cleanly via SIGINT.", file=sys.stderr)
        return 130
    except Exception as exc:
        if sys.stderr is not None:
            print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if not replay_info.get("created"):
        if sys.stderr is not None:
            print(f"Error rendering replay MP4: {replay_info.get('error')}", file=sys.stderr)
        return 1

    if sys.stdout is not None:
        print(
            f"Doodle Jump Replay Complete:\n"
            f"  Source .gteg    : {gteg_path}\n"
            f"  Source Mode     : {summary['source_mode']} (serial={summary['device_serial']})\n"
            f"  Peak Score      : {summary['peak_score']} ({summary['n_rounds']} round(s))\n"
            f"  Alpha 10 Hz     : {summary['alpha_10hz_count']} estimates "
            f"(all_25={summary['within_segment_deltas_all_25']})\n"
            f"  Replay MP4      : {replay_info['path']} "
            f"({replay_info['width']}x{replay_info['height']} @ {replay_info['fps']} fps, "
            f"{replay_info['frame_count']} frames, {replay_info['size_bytes']} B)"
        )
        if args.summary_json is not None:
            print(f"  Summary JSON    : {args.summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
