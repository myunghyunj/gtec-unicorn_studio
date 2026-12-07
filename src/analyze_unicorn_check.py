#!/usr/bin/env python3
"""Offline QC, lsl_oz.py-comparable spectral analysis, figure, and report generator
for the SNU Unicorn Hybrid Black macOS hardware check.

Processes a timestamped run directory containing:
  - raw_eeg.csv           (required; unfiltered 17-channel Unicorn stream)
  - events.csv            (optional; synchronized EO/EC cue markers)
  - live_alpha_10hz.csv   (optional; sample-count-driven 10 Hz live alpha log)
  - metadata_qc.json      (optional; created by unicorn_hardware_check.py)

Outputs into the same run directory:
  - metadata_qc.json           (authoritative merged RFC-8259 JSON, allow_nan=False)
  - posterior_eo_ec_figure.png (single 2-panel 300-DPI figure via Agg backend)
  - summary_findings.md        (concise 3-finding neutral report)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy import signal

_SRC_DIR = Path(__file__).resolve().parent
_REPO_DIR = (
    _SRC_DIR.parent
    if _SRC_DIR.name == "src" and ((_SRC_DIR.parent / "pyproject.toml").is_file() or (_SRC_DIR.parent / "view_eeg.py").is_file())
    else _SRC_DIR
)
for _p in (_SRC_DIR, _REPO_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ---------------------------------------------------------------------------
# Authoritative Constants (matching process_plan.md & lsl_oz.py verbatim)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0"

FS_HZ = 250.0
WIN_SAMPLES = 500  # 2.0 s @ 250 Hz (df = 0.5 Hz)
HOP_SAMPLES = 63  # 0.252 s (87.4% overlap; exact uniform 250 Hz lsl_oz.py match)
LIVE_ALPHA_HOP_SAMPLES = 25  # 0.10 s (10 Hz, 95% overlap)
ALPHA_FMIN_HZ = 8.0
ALPHA_FMAX_HZ = 12.0
MIN_FILTER_SPAN_SAMPLES = 28  # butter(4, ..., output="sos") sosfiltfilt padlen = 27
DEFAULT_BLOCK_DURATION_S = 15.0
DEFAULT_EXCLUDE_S = 2.0
DEFAULT_ADC_RANGE_UV: tuple[float, float] = (-750000.0, 750000.0)
UINT32_MOD = 2**32
UINT32_ROLLOVER_MARGIN = 10_000

EEG_LABELS: tuple[str, ...] = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
EEG_CSV_COLS: tuple[str, ...] = tuple(f"{lbl}_uV" for lbl in EEG_LABELS)
POSTERIOR_LABELS: tuple[str, ...] = ("PO7", "Oz", "PO8")
POSTERIOR_INDICES: dict[str, int] = {"PO7": 5, "Oz": 6, "PO8": 7}

# Locked white-background publication palette (process_plan.md §3.4.2)
POSTERIOR_PALETTE: dict[str, str] = {
    "PO7": "#0077B6",  # deep blue
    "Oz": "#D97706",   # amber
    "PO8": "#D62828",  # crimson
}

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

COUNTER_GAP_NOTE = (
    "Unicorn driver keeps advancing Counter across fabricated gap-fill scans "
    "(validation == 0 & counter > 0), so counter_gap_events == 0 alone does not "
    "rule out Bluetooth packet loss."
)

PHASE_TO_BLOCK: dict[str, tuple[str, str, int]] = {
    "EYES_OPEN_1": ("EO1", "EO", 1),
    "EYES_CLOSED_1": ("EC1", "EC", 2),
    "EYES_OPEN_2": ("EO2", "EO", 3),
    "EYES_CLOSED_2": ("EC2", "EC", 4),
    "EYES_OPEN_1_START": ("EO1", "EO", 1),
    "EYES_CLOSED_1_START": ("EC1", "EC", 2),
    "EYES_OPEN_2_START": ("EO2", "EO", 3),
    "EYES_CLOSED_2_START": ("EC2", "EC", 4),
}
ORDERED_BLOCKS: tuple[str, ...] = ("EO1", "EC1", "EO2", "EC2")


# ---------------------------------------------------------------------------
# JSON Sanitization & Atomic I/O Helpers
# ---------------------------------------------------------------------------

def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace non-finite floats with None."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temporary sibling file + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Sanitize and atomically serialize strict RFC-8259 JSON (allow_nan=False)."""
    clean = sanitize_for_json(payload)
    serialized = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    atomic_write_text(Path(path), serialized)
    return clean


# ---------------------------------------------------------------------------
# Exact lsl_oz.py Spectral Scoring & Valid-Window Extraction
# ---------------------------------------------------------------------------

def alpha_power(
    samples: np.ndarray,
    sampling_rate: float = FS_HZ,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact lsl_oz.py periodogram PSD and 8-12 Hz integrated power (uV^2).

    Parameters match team module ``lsl_oz.py`` verbatim:
      - raw unfiltered window (nominally 500 samples @ 250 Hz = 2.0 s)
      - Hann window, constant detrend, one-sided PSD scaling='density'
      - inclusive 8.0 <= f <= 12.0 Hz (9 bins at df = 0.5 Hz)
      - Riemann sum: float(density[alpha_band].sum() * (frequency[1] - frequency[0]))

    Returns
    -------
    tuple[np.ndarray, np.ndarray, float]
        (frequency, density, alpha_power_uv2)
    """
    arr = np.asarray(samples)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"Expected 1D window with >= 2 samples, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("alpha_power input contains non-finite values")
    frequency, density = signal.periodogram(
        arr,
        fs=float(sampling_rate),
        window="hann",
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    alpha_band = (frequency >= ALPHA_FMIN_HZ) & (frequency <= ALPHA_FMAX_HZ)
    power_uv2 = float(density[alpha_band].sum() * (frequency[1] - frequency[0]))
    return frequency, density, power_uv2


def alpha_power_uv2(samples: np.ndarray, sampling_rate: float = FS_HZ) -> float:
    """Convenience wrapper returning only the scalar 8-12 Hz power in uV^2."""
    _, _, power = alpha_power(samples, sampling_rate=sampling_rate)
    return power


def _extract_valid_windows_with_offsets(
    values: Sequence[float] | np.ndarray,
    counter: Sequence[float] | np.ndarray,
    validation: Sequence[float] | np.ndarray,
    win_samples: int = WIN_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
) -> list[tuple[int, int, np.ndarray]]:
    """Extract strict complete valid windows within a single contiguous block.

    Resets buffer on any:
      - validation != 1.0 (or non-finite)
      - counter <= 0.0 (or non-finite; e.g., HybridBlack zero-filled underrun)
      - non-finite EEG value
      - counter discontinuity (cnt - last_buf_counter != 1.0 when len(buf) > 0),
        starting the fresh buffer WITH the current valid finite sample so the
        post-jump valid sample is never discarded.
    """
    if win_samples <= 0:
        raise ValueError(f"win_samples must be > 0, got {win_samples}")
    if hop_samples <= 0:
        raise ValueError(f"hop_samples must be > 0, got {hop_samples}")

    x = np.asarray(values, dtype=np.float64)
    c = np.asarray(counter, dtype=np.float64)
    v = np.asarray(validation, dtype=np.float64)
    if not (x.ndim == c.ndim == v.ndim == 1 and x.size == c.size == v.size):
        raise ValueError(
            f"values, counter, validation must be 1D arrays of equal length; "
            f"got shapes {x.shape}, {c.shape}, {v.shape}"
        )

    buf: deque[float] = deque(maxlen=win_samples)
    idx_buf: deque[int] = deque(maxlen=win_samples)
    last_buf_counter: float | None = None
    last_emit_offset: float = -math.inf
    emitted: list[tuple[int, int, np.ndarray]] = []

    for i in range(x.size):
        xi = float(x[i])
        ci = float(c[i])
        vi = float(v[i])

        if (
            not math.isfinite(vi)
            or vi != 1.0
            or not math.isfinite(ci)
            or ci < 0.0
            or not math.isfinite(xi)
        ):
            buf.clear()
            idx_buf.clear()
            last_buf_counter = None
            last_emit_offset = -math.inf
            continue

        if len(buf) > 0 and last_buf_counter is not None:
            dc = ci - last_buf_counter
            is_rollover = (
                last_buf_counter >= (UINT32_MOD - UINT32_ROLLOVER_MARGIN)
                and ci < UINT32_ROLLOVER_MARGIN
                and ((ci + UINT32_MOD) - last_buf_counter) == 1.0
            )
            if dc != 1.0 and not is_rollover:
                buf.clear()
                idx_buf.clear()
                last_emit_offset = -math.inf
                # Start fresh buffer WITH this valid finite post-jump sample
                buf.append(xi)
                idx_buf.append(i)
                last_buf_counter = ci
                if len(buf) == win_samples and (i - last_emit_offset) >= hop_samples:
                    emitted.append((idx_buf[0], idx_buf[-1], np.asarray(buf, dtype=np.float64)))
                    last_emit_offset = float(i)
                continue

        buf.append(xi)
        idx_buf.append(i)
        last_buf_counter = ci

        if len(buf) == win_samples and (i - last_emit_offset) >= hop_samples:
            emitted.append((idx_buf[0], idx_buf[-1], np.asarray(buf, dtype=np.float64)))
            last_emit_offset = float(i)

    return emitted


def extract_valid_windows(
    values: Sequence[float] | np.ndarray,
    counter: Sequence[float] | np.ndarray,
    validation: Sequence[float] | np.ndarray,
    win_samples: int = WIN_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
) -> list[np.ndarray]:
    """Return list of valid 1D float64 windows of length ``win_samples``."""
    return [
        w
        for _, _, w in _extract_valid_windows_with_offsets(
            values=values,
            counter=counter,
            validation=validation,
            win_samples=win_samples,
            hop_samples=hop_samples,
        )
    ]


# ---------------------------------------------------------------------------
# CSV Loaders & Monotonic Sample Clock Reconstruction
# ---------------------------------------------------------------------------

def _parse_float(value: str | None, default: float = math.nan) -> float:
    if value is None:
        return default
    s = value.strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    s = value.strip()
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


def load_raw_eeg_csv(path: Path) -> dict[str, np.ndarray]:
    """Load ``raw_eeg.csv`` without pandas into a column -> 1D numpy array dict."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"raw_eeg.csv not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"raw_eeg.csv has no header row: {path}")
        cols = list(reader.fieldnames)
        raw_lists: dict[str, list[Any]] = {c: [] for c in cols}
        for row in reader:
            for c in cols:
                raw_lists[c].append(row.get(c, ""))

    n = len(raw_lists[cols[0]]) if cols else 0
    result: dict[str, np.ndarray] = {}
    int_cols = {"sample_index", "frame_id"}
    str_cols = {"frame_wall_utc_iso"}

    for c in cols:
        if c in str_cols:
            result[c] = np.asarray(raw_lists[c], dtype=object)
        elif c in int_cols:
            parsed_ints = [_parse_int(v) for v in raw_lists[c]]
            if any(v is None for v in parsed_ints):
                result[c] = np.asarray(
                    [_parse_float(v) for v in raw_lists[c]], dtype=np.float64
                )
            else:
                result[c] = np.asarray(parsed_ints, dtype=np.int64)
        else:
            result[c] = np.asarray(
                [_parse_float(v) for v in raw_lists[c]], dtype=np.float64
            )

    # Guarantee sample_index exists even if a minimal synthetic CSV omits it
    if "sample_index" not in result:
        result["sample_index"] = np.arange(n, dtype=np.int64)
    return result


@dataclass(frozen=True)
class EventRecord:
    event_id: int
    phase: str
    condition: str
    block_index: int | None
    scheduled_elapsed_s: float | None
    actual_elapsed_s: float | None
    mono_s: float | None
    wall_utc_iso: str
    raw_sample_index: int | None
    hardware_counter: float | None
    cue_sound: str
    cue_speech: str
    resolved_row_idx: int
    used_fallback: bool
    callback_sample_index: int | None = None
    alignment_uncertainty_flag: bool = False


@dataclass(frozen=True)
class BlockSlice:
    label: str  # EO1, EC1, EO2, EC2
    condition: str  # EO or EC
    block_index: int  # 1..4
    phase: str
    s_start: int
    s_excluded_end: int
    s_end: int


def _group_ordered_frames(
    frame_ids: np.ndarray,
    frame_mono_s: np.ndarray,
    sample_indices: np.ndarray | None = None,
) -> list[tuple[int, int, int, float]]:
    """Group contiguous rows by frame_id -> list of (frame_id, count, end_sample_idx, mono_s)."""
    n = len(frame_ids)
    if n == 0:
        return []
    groups: list[tuple[int, int, int, float]] = []
    run_start = 0
    for i in range(1, n + 1):
        if i == n or frame_ids[i] != frame_ids[run_start]:
            fid_val = frame_ids[run_start]
            fid = int(fid_val) if np.isfinite(fid_val) else -1
            count = i - run_start
            end_sidx = (
                int(sample_indices[i - 1])
                if sample_indices is not None and np.isfinite(sample_indices[i - 1])
                else (i - 1)
            )
            t_mono = float(frame_mono_s[run_start])
            groups.append((fid, count, end_sidx, t_mono))
            run_start = i
    return groups


def reconstruct_monotonic_sample_clock(
    raw_df: Mapping[str, np.ndarray],
    fs: float = FS_HZ,
) -> tuple[np.ndarray, float | None, float, float]:
    """Reconstruct strictly monotonic sample_mono_s via OLS linear fit on
    (frame_end_sample_index, frame_arrival_mono_s).

    Returns (reconstructed_mono_s, reconstructed_rate_hz, slope, intercept).
    """
    sample_index = np.asarray(raw_df["sample_index"], dtype=np.float64)
    n = sample_index.size
    if n == 0:
        return np.empty(0, dtype=np.float64), None, 1.0 / fs, 0.0

    frame_ids = (
        np.asarray(raw_df["frame_id"])
        if "frame_id" in raw_df
        else np.arange(n, dtype=np.int64)
    )
    frame_mono = (
        np.asarray(raw_df["frame_arrival_mono_s"], dtype=np.float64)
        if "frame_arrival_mono_s" in raw_df
        else (sample_index / fs)
    )

    row_frames: list[tuple[int, int, float]] = []
    run_start = 0
    for i in range(1, n + 1):
        if i == n or frame_ids[i] != frame_ids[run_start]:
            t_mono = float(frame_mono[run_start])
            if math.isfinite(t_mono):
                row_frames.append((run_start, i - 1, t_mono))
            run_start = i

    slope = 1.0 / fs
    intercept = 0.0
    if row_frames:
        # Reconstruct sample times within each frame anchored to its actual arrival time
        # so multi-second transport gaps never tilt a global linear regression across the run.
        reconstructed = np.full(n, np.nan, dtype=np.float64)
        for r_s, r_e, t_mono in row_frames:
            end_si = float(sample_index[r_e])
            span_si = sample_index[r_s : r_e + 1]
            if math.isfinite(end_si) and np.all(np.isfinite(span_si)):
                ds = end_si - span_si
            else:
                ds = float(r_e) - np.arange(r_s, r_e + 1, dtype=np.float64)
            reconstructed[r_s : r_e + 1] = t_mono - ds * slope
        # Fill any non-finite leading/trailing/inter-frame rows monotonically
        valid_pos = np.flatnonzero(np.isfinite(reconstructed))
        if valid_pos.size > 0:
            first_v = int(valid_pos[0])
            if first_v > 0:
                reconstructed[:first_v] = reconstructed[first_v] - (
                    first_v - np.arange(first_v, dtype=np.float64)
                ) * slope
            for k in range(first_v + 1, n):
                if not math.isfinite(reconstructed[k]):
                    reconstructed[k] = reconstructed[k - 1] + slope
            reconstructed = np.maximum.accumulate(reconstructed)
        _, e0, t0 = row_frames[0]
        _, e1, t1 = row_frames[-1]
        intercept = float(t0 - slope * float(sample_index[e0]))
        if len(row_frames) >= 2 and e1 > e0 and (t1 - t0) > 0.0:
            total_span_s = float(t1 - t0)
            total_samples_span = float(sample_index[e1] - sample_index[e0])
            rate_hz: float | None = float(total_samples_span / total_span_s)
        else:
            rate_hz = float(fs)
        return reconstructed, rate_hz, slope, intercept

    reconstructed = slope * sample_index + intercept
    rate_hz = float(1.0 / slope) if slope > 0.0 else None
    return reconstructed, rate_hz, slope, intercept


def load_and_align_events(
    events_path: Path,
    raw_df: Mapping[str, np.ndarray],
    reconstructed_mono_s: np.ndarray,
    clock_slope: float,
    clock_intercept: float,
    reconstructed_rate_hz: float | None,
) -> tuple[list[EventRecord], dict[str, Any]]:
    """Load events.csv and deterministically resolve each event's row index.

    Primary source of truth: ``sample_index`` (clamped to [0, N]).
    Fallback: ``np.searchsorted(reconstructed_mono_s, event_mono_s)`` only when
    ``sample_index`` is missing or outside [0, N].
    """
    alignment_info: dict[str, Any] = {
        "events_file_present": False,
        "slicing_source": "none",
        "reconstructed_rate_hz": reconstructed_rate_hz,
        "max_abs_offset_ms": None,
        "alignment_warning": False,
        "alignment_uncertainty_flag": False,
        "per_event_offset_ms": {},
        "callback_offset_ms": {},
        "callback_sample_indices": {},
    }
    events_path = Path(events_path)
    if not events_path.is_file():
        return [], alignment_info

    alignment_info["events_file_present"] = True
    sample_index_arr = np.asarray(raw_df["sample_index"], dtype=np.int64)
    n = sample_index_arr.size
    has_real_frame_clock = (
        "frame_arrival_mono_s" in raw_df
        and n >= 2
        and bool(np.any(np.isfinite(np.asarray(raw_df["frame_arrival_mono_s"], dtype=np.float64))))
    )

    events: list[EventRecord] = []
    used_primary_count = 0
    used_fallback_count = 0
    used_sample_clock_count = 0
    any_uncertain = False
    per_event_offset_ms: dict[str, float | None] = {}
    callback_offset_ms: dict[str, float | None] = {}
    callback_sample_indices: dict[str, int | None] = {}

    with events_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=1):
            phase = (row.get("phase") or "").strip()
            if not phase:
                continue
            event_id = _parse_int(row.get("event_id"))
            if event_id is None:
                event_id = row_num
            condition = (row.get("condition") or "").strip()
            block_index = _parse_int(row.get("block_index"))
            sched = _parse_float(row.get("scheduled_elapsed_s"))
            actual = _parse_float(row.get("actual_elapsed_s"))
            mono_s = _parse_float(row.get("mono_s"))
            hw_cnt = _parse_float(row.get("hardware_counter"))
            raw_sidx = _parse_int(row.get("sample_index"))
            explicit_cb_sidx = _parse_int(row.get("callback_sample_index"))
            cb_sidx = explicit_cb_sidx if explicit_cb_sidx is not None else raw_sidx

            mono_opt = mono_s if math.isfinite(mono_s) else None
            sched_opt = sched if math.isfinite(sched) else None
            actual_opt = actual if math.isfinite(actual) else None
            hw_cnt_opt = hw_cnt if math.isfinite(hw_cnt) else None

            # Resolve row index deterministically, promoting sample-clock resolution
            # when callback receipt sample_index disagrees with mono_s across large frames.
            used_fallback = False
            ev_uncertain = False
            raw_cb_offset_ms: float | None = None
            if n == 0:
                resolved_idx = 0
            elif raw_sidx is not None and 0 <= raw_sidx <= n:
                if (
                    sample_index_arr.size > 0
                    and sample_index_arr[0] == 0
                    and sample_index_arr[-1] == n - 1
                ):
                    cand_idx = int(raw_sidx)
                else:
                    cand_idx = int(np.searchsorted(sample_index_arr, raw_sidx, side="left"))
                if mono_opt is not None and reconstructed_mono_s.size > 0:
                    ref_probe_idx = (
                        int(cb_sidx)
                        if (cb_sidx is not None and 0 <= cb_sidx < n and sample_index_arr[0] == 0 and sample_index_arr[-1] == n - 1)
                        else cand_idx
                    )
                    if ref_probe_idx < n:
                        t_cb_ref = float(reconstructed_mono_s[ref_probe_idx])
                    else:
                        last_sidx = float(sample_index_arr[-1])
                        t_cb_ref = float(clock_slope * (last_sidx + 1.0) + clock_intercept)
                    raw_cb_offset_ms = float((t_cb_ref - mono_opt) * 1000.0)
                    t_cand_ref = (
                        float(reconstructed_mono_s[cand_idx])
                        if cand_idx < n
                        else float(clock_slope * (float(sample_index_arr[-1]) + 1.0) + clock_intercept)
                    )
                    cand_offset_ms = float((t_cand_ref - mono_opt) * 1000.0)
                else:
                    cand_offset_ms = None
                if raw_cb_offset_ms is not None and abs(raw_cb_offset_ms) > 50.0:
                    ev_uncertain = True
                    any_uncertain = True
                if (
                    has_real_frame_clock
                    and mono_opt is not None
                    and cand_offset_ms is not None
                    and abs(cand_offset_ms) > 50.0
                ):
                    resolved_idx = int(np.searchsorted(reconstructed_mono_s, mono_opt, side="left"))
                    ev_uncertain = True
                    any_uncertain = True
                    used_sample_clock_count += 1
                else:
                    resolved_idx = cand_idx
                    used_primary_count += 1
            elif mono_opt is not None and reconstructed_mono_s.size > 0:
                resolved_idx = int(np.searchsorted(reconstructed_mono_s, mono_opt, side="left"))
                used_fallback = True
                used_fallback_count += 1
            else:
                resolved_idx = min(max(raw_sidx or 0, 0), n)
                used_fallback = True
                used_fallback_count += 1

            # Alignment offset cross-check
            offset_ms: float | None = None
            if mono_opt is not None and n > 0:
                if resolved_idx < n:
                    t_ref = float(reconstructed_mono_s[resolved_idx])
                else:
                    # Extrapolate cleanly one sample past last row for exclusive PROTOCOL_END
                    last_sidx = float(sample_index_arr[-1])
                    t_ref = float(clock_slope * (last_sidx + 1.0) + clock_intercept)
                offset_ms = float((t_ref - mono_opt) * 1000.0)

            key = phase if phase not in per_event_offset_ms else f"{phase}_{event_id}"
            per_event_offset_ms[key] = offset_ms
            callback_offset_ms[key] = raw_cb_offset_ms if raw_cb_offset_ms is not None else offset_ms
            callback_sample_indices[key] = raw_sidx

            events.append(
                EventRecord(
                    event_id=event_id,
                    phase=phase,
                    condition=condition,
                    block_index=block_index,
                    scheduled_elapsed_s=sched_opt,
                    actual_elapsed_s=actual_opt,
                    mono_s=mono_opt,
                    wall_utc_iso=(row.get("wall_utc_iso") or "").strip(),
                    raw_sample_index=raw_sidx,
                    hardware_counter=hw_cnt_opt,
                    cue_sound=(row.get("cue_sound") or "").strip(),
                    cue_speech=(row.get("cue_speech") or "").strip(),
                    resolved_row_idx=resolved_idx,
                    used_fallback=used_fallback,
                    callback_sample_index=raw_sidx,
                    alignment_uncertainty_flag=ev_uncertain,
                )
            )

    if used_sample_clock_count > 0 and used_primary_count == 0 and used_fallback_count == 0:
        slicing_source = "sample_clock"
    elif used_sample_clock_count > 0:
        slicing_source = "sample_clock_mixed"
    elif used_primary_count > 0 and used_fallback_count == 0:
        slicing_source = "sample_index"
    elif used_primary_count == 0 and used_fallback_count > 0:
        slicing_source = "mono_s_fallback"
    elif used_primary_count > 0 and used_fallback_count > 0:
        slicing_source = "mixed"
    else:
        slicing_source = "none"

    valid_cb_offsets = [abs(v) for v in callback_offset_ms.values() if v is not None]
    valid_offsets = [abs(v) for v in per_event_offset_ms.values() if v is not None]
    max_abs = max(valid_cb_offsets) if valid_cb_offsets else (max(valid_offsets) if valid_offsets else None)

    alignment_info["slicing_source"] = slicing_source
    alignment_info["max_abs_offset_ms"] = max_abs
    alignment_info["alignment_warning"] = bool(any_uncertain or (max_abs is not None and max_abs > 100.0))
    alignment_info["alignment_uncertainty_flag"] = bool(any_uncertain)
    alignment_info["per_event_offset_ms"] = per_event_offset_ms
    alignment_info["callback_offset_ms"] = callback_offset_ms
    alignment_info["callback_sample_indices"] = callback_sample_indices
    return events, alignment_info


def build_protocol_blocks(
    events: Sequence[EventRecord],
    n_samples: int,
    exclude_s: float = DEFAULT_EXCLUDE_S,
    block_duration_s: float = DEFAULT_BLOCK_DURATION_S,
    fs: float = FS_HZ,
) -> tuple[list[BlockSlice], tuple[int, int] | None, bool, bool]:
    """Construct block slices from parsed events, gracefully supporting partial/aborted runs.

    Returns (blocks, protocol_bounds, protocol_completed, protocol_aborted).
    """
    exclude_samples = int(round(exclude_s * fs))
    nominal_block_samples = int(round(block_duration_s * fs))

    protocol_events = [
        ev
        for ev in events
        if (ev.block_index is None or ev.block_index != 0)
        and (ev.phase in PHASE_TO_BLOCK or ev.phase in ("PROTOCOL_END", "PROTOCOL_ABORTED"))
    ]
    if not protocol_events:
        return [], None, False, any(ev.phase == "PROTOCOL_ABORTED" for ev in events)

    has_end = any(ev.phase == "PROTOCOL_END" for ev in protocol_events)
    has_aborted = any(ev.phase == "PROTOCOL_ABORTED" for ev in protocol_events)

    blocks: list[BlockSlice] = []
    seen_labels: set[str] = set()

    for idx, ev in enumerate(protocol_events):
        if ev.phase not in PHASE_TO_BLOCK:
            continue
        label, cond, bidx = PHASE_TO_BLOCK[ev.phase]
        if label in seen_labels:
            continue
        seen_labels.add(label)

        s_start = max(0, min(ev.resolved_row_idx, n_samples))
        if idx + 1 < len(protocol_events):
            s_end = max(s_start, min(protocol_events[idx + 1].resolved_row_idx, n_samples))
        else:
            s_end = max(s_start, min(s_start + nominal_block_samples, n_samples))

        s_excluded_end = min(s_start + exclude_samples, s_end)
        blocks.append(
            BlockSlice(
                label=label,
                condition=cond,
                block_index=bidx,
                phase=ev.phase,
                s_start=s_start,
                s_excluded_end=s_excluded_end,
                s_end=s_end,
            )
        )

    if not blocks:
        return [], None, False, has_aborted

    protocol_start = blocks[0].s_start
    end_markers = [
        ev for ev in protocol_events if ev.phase in ("PROTOCOL_END", "PROTOCOL_ABORTED")
    ]
    if end_markers:
        protocol_end = max(protocol_start, min(end_markers[-1].resolved_row_idx, n_samples))
    else:
        protocol_end = blocks[-1].s_end

    all_blocks_have_window_span = (
        len(blocks) == len(ORDERED_BLOCKS)
        and all((b.s_end - b.s_excluded_end) >= WIN_SAMPLES for b in blocks)
    )
    blocks_in_expected_order = (
        tuple(b.label for b in blocks) == tuple(ORDERED_BLOCKS)
        and all(
            blocks[i].s_start <= blocks[i].s_end <= blocks[i + 1].s_start
            for i in range(len(blocks) - 1)
        )
    )
    end_closes_protocol = (
        bool(end_markers)
        and protocol_events[-1].phase == "PROTOCOL_END"
        and end_markers[-1].resolved_row_idx >= blocks[-1].s_excluded_end + WIN_SAMPLES
    )
    protocol_completed = bool(
        blocks_in_expected_order
        and all_blocks_have_window_span
        and has_end
        and end_closes_protocol
        and not has_aborted
    )
    return blocks, (protocol_start, protocol_end), protocol_completed, has_aborted


# ---------------------------------------------------------------------------
# Quantitative QC Computation (process_plan.md §3.2.5)
# ---------------------------------------------------------------------------

def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of half-open (start, end) spans where boolean ``mask`` is True."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    padded = np.empty(m.size + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = m
    padded[-1] = False
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _contiguous_valid_counter_runs(
    valid_mask: np.ndarray,
    counter: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Return half-open spans where ``valid_mask`` is True AND ``counter`` advances by +1."""
    m = np.asarray(valid_mask, dtype=bool)
    if counter is None or m.size == 0:
        return _contiguous_true_runs(m)
    c = np.asarray(counter, dtype=np.float64)
    m_cnt = m & np.isfinite(c) & (c >= 0.0)
    out: list[tuple[int, int]] = []
    for a, b in _contiguous_true_runs(m_cnt):
        if (b - a) <= 1:
            out.append((a, b))
            continue
        seg_c = c[a:b]
        raw_dc = np.diff(seg_c)
        rollover = (
            (seg_c[:-1] >= (UINT32_MOD - UINT32_ROLLOVER_MARGIN))
            & (seg_c[1:] < UINT32_ROLLOVER_MARGIN)
            & (((seg_c[1:] + UINT32_MOD) - seg_c[:-1]) == 1.0)
        )
        breaks = np.flatnonzero((raw_dc != 1.0) & ~rollover) + 1
        pts = [0, *breaks.tolist(), b - a]
        for s_rel, e_rel in zip(pts[:-1], pts[1:]):
            if e_rel > s_rel:
                out.append((a + int(s_rel), a + int(e_rel)))
    return out


def _resolve_channel_adc_range(
    label: str,
    ch_idx: int,
    adc_ranges: Mapping[Any, tuple[float, float]] | tuple[float, float] | None,
) -> tuple[float, float]:
    if adc_ranges is None:
        return DEFAULT_ADC_RANGE_UV
    if isinstance(adc_ranges, tuple) and len(adc_ranges) == 2:
        return (float(adc_ranges[0]), float(adc_ranges[1]))
    if isinstance(adc_ranges, Mapping):
        for key in (label, f"{label}_uV", ch_idx, f"EEG {ch_idx + 1}"):
            if key in adc_ranges and adc_ranges[key] is not None:
                lo, hi = adc_ranges[key]
                return (float(lo), float(hi))
    return DEFAULT_ADC_RANGE_UV


def _extract_channel_array(
    raw_df: Mapping[str, np.ndarray],
    label: str,
) -> np.ndarray | None:
    for key in (f"{label}_uV", label):
        if key in raw_df:
            return np.asarray(raw_df[key], dtype=np.float64)
    return None


def _compute_channel_qc(
    x: np.ndarray,
    is_valid_flag: np.ndarray,
    adc_range: tuple[float, float],
    sos_1_40: np.ndarray,
    fs: float = FS_HZ,
    counter: np.ndarray | None = None,
    mains_notch: str = "both",
) -> dict[str, Any]:
    """Per-channel QC with strict precedence INSUFFICIENT_DATA > CLIPPED > FLAT > DEGRADED > USABLE."""
    ch_valid_mask = is_valid_flag & np.isfinite(x)
    if counter is not None:
        c_arr = np.asarray(counter, dtype=np.float64)
        ch_valid_mask = ch_valid_mask & np.isfinite(c_arr) & (c_arr >= 0.0)
    else:
        c_arr = None
    valid_spans = _contiguous_valid_counter_runs(ch_valid_mask, c_arr)
    valid_vals = x[ch_valid_mask]
    n_valid = int(valid_vals.size)

    if n_valid == 0:
        return {
            "verdict": "INSUFFICIENT_DATA",
            "n_valid_samples": 0,
            "n_filterable_spans": 0,
            "ptp_raw_uv": None,
            "stuck_frac": None,
            "rms_ac_1_40hz_uv": None,
            "clipped_count": 0,
            "clipped_pct": None,
            "gross_artifact_window_pct": None,
            "line_noise_ratio_50hz": None,
            "line_noise_ratio_60hz": None,
            "adc_range_uv": [float(adc_range[0]), float(adc_range[1])],
        }

    min_uv, max_uv = float(adc_range[0]), float(adc_range[1])
    ptp_raw_uv = float(np.max(valid_vals) - np.min(valid_vals))

    # Hard-rail clipping (symmetric around midpoint so single-polarity adc_range works cleanly)
    mid_uv = 0.5 * (min_uv + max_uv)
    half_uv = 0.5 * (max_uv - min_uv)
    clipped_mask = (valid_vals <= (mid_uv - 0.99 * half_uv)) | (
        valid_vals >= (mid_uv + 0.99 * half_uv)
    )
    clipped_count = int(np.sum(clipped_mask))
    clipped_pct = float(100.0 * clipped_count / n_valid)

    # Stuck fraction across adjacent valid pairs within contiguous valid finite spans
    stuck_hits = 0
    stuck_total_pairs = 0
    filtered_spans: list[np.ndarray] = []
    nonoverlap_windows: list[np.ndarray] = []

    for a, b in valid_spans:
        span = x[a:b].astype(np.float64)
        L = span.size
        if L >= 2:
            stuck_hits += int(np.sum(np.abs(np.diff(span)) < 1e-6))
            stuck_total_pairs += L - 1
        if L >= MIN_FILTER_SPAN_SAMPLES:
            centered = span - float(np.mean(span))
            filtered_spans.append(signal.sosfiltfilt(sos_1_40, centered))
        if L >= WIN_SAMPLES:
            for k in range(0, L - WIN_SAMPLES + 1, WIN_SAMPLES):
                nonoverlap_windows.append(span[k : k + WIN_SAMPLES])

    stuck_frac = (
        float(stuck_hits / stuck_total_pairs) if stuck_total_pairs > 0 else None
    )

    if filtered_spans:
        pooled_filt = np.concatenate(filtered_spans)
        rms_ac_1_40hz_uv: float | None = float(np.sqrt(np.mean(pooled_filt ** 2)))
    else:
        rms_ac_1_40hz_uv = None

    if nonoverlap_windows:
        artifact_count = 0
        pxx_list: list[np.ndarray] = []
        freqs_ref: np.ndarray | None = None
        for w in nonoverlap_windows:
            w_detrended = signal.detrend(w, type="linear")
            if float(np.ptp(w_detrended)) > 500.0:
                artifact_count += 1
            f_w, pxx_w, _ = alpha_power(w, sampling_rate=fs)
            freqs_ref = f_w
            pxx_list.append(pxx_w)

        gross_artifact_window_pct: float | None = float(
            100.0 * artifact_count / len(nonoverlap_windows)
        )
        mean_pxx = np.mean(np.vstack(pxx_list), axis=0)
        assert freqs_ref is not None
        df = float(freqs_ref[1] - freqs_ref[0])
        p_48_52 = float(
            mean_pxx[(freqs_ref >= 48.0) & (freqs_ref <= 52.0)].sum() * df
        )
        p_58_62 = float(
            mean_pxx[(freqs_ref >= 58.0) & (freqs_ref <= 62.0)].sum() * df
        )
        p_1_40 = float(
            mean_pxx[(freqs_ref >= 1.0) & (freqs_ref <= 40.0)].sum() * df
        )
        line_noise_ratio_50hz: float | None = (
            float(p_48_52 / p_1_40) if p_1_40 > 0.0 else None
        )
        line_noise_ratio_60hz: float | None = (
            float(p_58_62 / p_1_40) if p_1_40 > 0.0 else None
        )
    else:
        gross_artifact_window_pct = None
        min_spec_span = max(int(math.ceil(fs / 2.0)), MIN_FILTER_SPAN_SAMPLES)
        spec_spans = [x[a:b].astype(np.float64) for a, b in valid_spans if (b - a) >= min_spec_span]
        if spec_spans:
            w_48_52 = 0.0
            w_58_62 = 0.0
            w_1_40 = 0.0
            for sp in spec_spans:
                f_sp, pxx_sp = signal.periodogram(
                    sp, fs=fs, window="hann", detrend="constant", scaling="density", return_onesided=True
                )
                df_sp = float(f_sp[1] - f_sp[0]) if f_sp.size > 1 else 1.0
                w_48_52 += float(sp.size) * float(pxx_sp[(f_sp >= 48.0) & (f_sp <= 52.0)].sum() * df_sp)
                w_58_62 += float(sp.size) * float(pxx_sp[(f_sp >= 58.0) & (f_sp <= 62.0)].sum() * df_sp)
                w_1_40 += float(sp.size) * float(pxx_sp[(f_sp >= 1.0) & (f_sp <= 40.0)].sum() * df_sp)
            line_noise_ratio_50hz = float(w_48_52 / w_1_40) if w_1_40 > 0.0 else None
            line_noise_ratio_60hz = float(w_58_62 / w_1_40) if w_1_40 > 0.0 else None
        else:
            line_noise_ratio_50hz = None
            line_noise_ratio_60hz = None

    notch_mode = str(mains_notch or "both").strip().lower()
    if notch_mode == "50":
        eff_line_ratio = line_noise_ratio_50hz
    else:
        candidates = [r for r in (line_noise_ratio_50hz, line_noise_ratio_60hz) if r is not None]
        eff_line_ratio = max(candidates) if candidates else None

    # Strict precedence: INSUFFICIENT_DATA > CLIPPED > FLAT > DEGRADED > USABLE
    if len(filtered_spans) == 0 or (x.size >= WIN_SAMPLES and len(nonoverlap_windows) == 0 and eff_line_ratio is None):
        verdict = "INSUFFICIENT_DATA"
    elif clipped_pct > 0.1:
        verdict = "CLIPPED"
    elif (
        ptp_raw_uv < 1.0
        or (rms_ac_1_40hz_uv is not None and rms_ac_1_40hz_uv < 0.5)
        or (stuck_frac is not None and stuck_frac > 0.50)
    ):
        verdict = "FLAT"
    elif (
        (rms_ac_1_40hz_uv is not None and rms_ac_1_40hz_uv > 150.0)
        or (gross_artifact_window_pct is not None and gross_artifact_window_pct > 25.0)
        or (eff_line_ratio is not None and eff_line_ratio > 5.0)
        or (x.size >= WIN_SAMPLES and len(nonoverlap_windows) == 0)
    ):
        verdict = "DEGRADED"
    else:
        verdict = "USABLE"

    return {
        "verdict": verdict,
        "n_valid_samples": n_valid,
        "n_filterable_spans": len(filtered_spans),
        "ptp_raw_uv": ptp_raw_uv,
        "stuck_frac": stuck_frac,
        "rms_ac_1_40hz_uv": rms_ac_1_40hz_uv,
        "clipped_count": clipped_count,
        "clipped_pct": clipped_pct,
        "gross_artifact_window_pct": gross_artifact_window_pct,
        "line_noise_ratio_50hz": line_noise_ratio_50hz,
        "line_noise_ratio_60hz": line_noise_ratio_60hz,
        "adc_range_uv": [min_uv, max_uv],
    }


def _compute_posture_stats(
    raw_df: Mapping[str, np.ndarray],
    eo_slices: Sequence[tuple[int, int]] | None,
    ec_slices: Sequence[tuple[int, int]] | None,
) -> dict[str, Any]:
    """Compute posture stability (accel_std, gyro_std) on post-exclusion valid EO/EC samples."""
    required_accel = ("accel_x_g", "accel_y_g", "accel_z_g")
    required_gyro = ("gyro_x_dps", "gyro_y_dps", "gyro_z_dps")
    has_accel = all(k in raw_df for k in required_accel)
    has_gyro = all(k in raw_df for k in required_gyro)

    val_arr = (
        np.asarray(raw_df["validation"], dtype=np.float64)
        if "validation" in raw_df
        else None
    )
    if val_arr is None or (not has_accel and not has_gyro):
        return {
            "accel_std_eo_g": None,
            "accel_std_ec_g": None,
            "gyro_std_eo_dps": None,
            "gyro_std_ec_dps": None,
            "verdict": "INSUFFICIENT_DATA",
        }

    n_total = val_arr.size

    def _cond_mag_std(
        cols: tuple[str, str, str],
        slices: Sequence[tuple[int, int]] | None,
    ) -> float | None:
        if not slices:
            return None
        mags: list[np.ndarray] = []
        a0 = np.asarray(raw_df[cols[0]], dtype=np.float64)
        a1 = np.asarray(raw_df[cols[1]], dtype=np.float64)
        a2 = np.asarray(raw_df[cols[2]], dtype=np.float64)
        for s0, s1 in slices:
            lo = max(0, min(s0, n_total))
            hi = max(lo, min(s1, n_total))
            if hi <= lo:
                continue
            v = val_arr[lo:hi]
            xyz = np.column_stack((a0[lo:hi], a1[lo:hi], a2[lo:hi]))
            good = np.isfinite(v) & (v == 1.0) & np.all(np.isfinite(xyz), axis=1)
            if np.any(good):
                mags.append(np.linalg.norm(xyz[good], axis=1))
        if not mags:
            return None
        pooled = np.concatenate(mags)
        return float(np.std(pooled)) if pooled.size >= 2 else None

    accel_eo = _cond_mag_std(required_accel, eo_slices) if has_accel else None
    accel_ec = _cond_mag_std(required_accel, ec_slices) if has_accel else None
    gyro_eo = _cond_mag_std(required_gyro, eo_slices) if has_gyro else None
    gyro_ec = _cond_mag_std(required_gyro, ec_slices) if has_gyro else None

    accel_vals = [v for v in (accel_eo, accel_ec) if v is not None]
    if not accel_vals:
        verdict = "INSUFFICIENT_DATA"
    elif max(accel_vals) > 0.10:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "accel_std_eo_g": accel_eo,
        "accel_std_ec_g": accel_ec,
        "gyro_std_eo_dps": gyro_eo,
        "gyro_std_ec_dps": gyro_ec,
        "verdict": verdict,
    }


def compute_stream_qc(
    raw_df: Mapping[str, np.ndarray],
    adc_ranges: Mapping[Any, tuple[float, float]] | tuple[float, float] | None = None,
    *,
    slice_bounds: tuple[int, int] | None = None,
    eo_slices: Sequence[tuple[int, int]] | None = None,
    ec_slices: Sequence[tuple[int, int]] | None = None,
    n_windows_eo: int | None = None,
    n_windows_ec: int | None = None,
    overall_invalid_pct: float | None = None,
    protocol_invalid_pct: float | None = None,
    is_protocol_slice: bool = False,
    mains_notch: str = "both",
    fs: float = FS_HZ,
) -> dict[str, Any]:
    """Compute quantitative QC metrics separating delivery rate, counter gaps/underruns,
    validation == 0 samples, per-channel signal quality, and battery/posture stability.
    """
    if "validation" in raw_df:
        full_val = np.asarray(raw_df["validation"], dtype=np.float64)
        n_full = full_val.size
    else:
        any_col = next(iter(raw_df.values()), np.empty(0))
        n_full = len(any_col)
        full_val = np.ones(n_full, dtype=np.float64)

    full_counter = (
        np.asarray(raw_df["counter"], dtype=np.float64)
        if "counter" in raw_df
        else np.arange(1, n_full + 1, dtype=np.float64)
    )
    full_frame_id = (
        np.asarray(raw_df["frame_id"])
        if "frame_id" in raw_df
        else None
    )
    full_frame_mono = (
        np.asarray(raw_df["frame_arrival_mono_s"], dtype=np.float64)
        if "frame_arrival_mono_s" in raw_df
        else None
    )
    full_battery = (
        np.asarray(raw_df["battery_pct"], dtype=np.float64)
        if "battery_pct" in raw_df
        else None
    )

    if slice_bounds is not None:
        s0 = max(0, min(int(slice_bounds[0]), n_full))
        s1 = max(s0, min(int(slice_bounds[1]), n_full))
    else:
        s0, s1 = 0, n_full

    val = full_val[s0:s1]
    counter = full_counter[s0:s1]
    n_samples = int(val.size)

    is_valid_flag = np.isfinite(val) & (val == 1.0)
    is_invalid_flag = ~is_valid_flag
    n_valid = int(np.sum(is_valid_flag))
    invalid_count = int(np.sum(is_invalid_flag))
    invalid_pct: float | None = (
        float(100.0 * invalid_count / n_samples) if n_samples > 0 else None
    )

    # 1. Observed Delivery Rate (frame-grouped; complete frames only when sliced)
    if full_frame_id is not None and full_frame_mono is not None and n_samples > 0:
        slice_fids = full_frame_id[s0:s1]
        slice_fmono = full_frame_mono[s0:s1]
        all_frames = _group_ordered_frames(slice_fids, slice_fmono)

        # Restrict strictly to complete frames inside the slice
        drop_first = (
            slice_bounds is not None
            and s0 > 0
            and s0 < n_full
            and full_frame_id[s0] == full_frame_id[s0 - 1]
        )
        drop_last = (
            slice_bounds is not None
            and s1 > s0
            and s1 < n_full
            and full_frame_id[s1 - 1] == full_frame_id[s1]
        )
        start_f = 1 if (drop_first and len(all_frames) > 0) else 0
        end_f = len(all_frames) - 1 if (drop_last and len(all_frames) > start_f) else len(all_frames)
        complete_frames = [
            fr for fr in all_frames[start_f:end_f] if math.isfinite(fr[3])
        ]
    else:
        complete_frames = []

    n_frames = len(complete_frames)
    duration_s: float | None = None
    observed_rate_hz: float | None = None
    effective_valid_rate_hz: float | None = None
    per_second_rate_hz: dict[str, float | None] = {"min": None, "median": None, "max": None}
    inter_frame_ms: dict[str, float | None] = {"median": None, "p95": None, "max": None}

    if n_frames >= 2:
        frame_counts = np.asarray([fr[1] for fr in complete_frames], dtype=np.float64)
        frame_times = np.asarray([fr[3] for fr in complete_frames], dtype=np.float64)
        dt_total = float(frame_times[-1] - frame_times[0])
        duration_s = dt_total
        if dt_total > 0.0 and math.isfinite(dt_total):
            n_complete = float(np.sum(frame_counts))
            n_first = float(frame_counts[0])
            observed_rate_hz = float((n_complete - n_first) / dt_total)
            valid_frac = (n_valid / n_samples) if n_samples > 0 else 0.0
            effective_valid_rate_hz = float(observed_rate_hz * valid_frac)

            ifi_ms = np.diff(frame_times) * 1000.0
            if ifi_ms.size > 0:
                inter_frame_ms = {
                    "median": float(np.median(ifi_ms)),
                    "p95": float(np.percentile(ifi_ms, 95.0)),
                    "max": float(np.max(ifi_ms)),
                }

            # 1.0-s bins excluding trailing partial < 1.0 s bin
            n_full_bins = int(math.floor(dt_total + 1e-9))
            if n_full_bins >= 1:
                bin_samples = np.zeros(n_full_bins, dtype=np.float64)
                rel_t = frame_times[1:] - frame_times[0]
                for rt, cnt in zip(rel_t, frame_counts[1:]):
                    if rt <= n_full_bins + 1e-9:
                        if rt <= 0.0:
                            bidx = 0
                        else:
                            bidx = int(math.ceil(rt - 1e-9)) - 1
                        if 0 <= bidx < n_full_bins:
                            bin_samples[bidx] += cnt
                per_second_rate_hz = {
                    "min": float(np.min(bin_samples)),
                    "median": float(np.median(bin_samples)),
                    "max": float(np.max(bin_samples)),
                }

    if observed_rate_hz is None:
        rate_verdict = "FAIL"
    elif 247.5 <= observed_rate_hz <= 252.5:
        rate_verdict = "PASS"
    elif (243.75 <= observed_rate_hz < 247.5) or (252.5 < observed_rate_hz <= 256.25):
        rate_verdict = "WARN"
    else:
        rate_verdict = "FAIL"

    # 2. Counter Gaps & Underruns (strictly separated from validation == 0)
    finite_counter = np.isfinite(counter)
    underrun_zero_frame_count = int(
        np.sum(is_invalid_flag & finite_counter & (counter == 0.0))
    )
    driver_gap_fill_count = int(
        np.sum(is_invalid_flag & finite_counter & (counter > 0.0))
    )

    c_nz = counter[
        finite_counter & ((counter > 0.0) | ((counter == 0.0) & is_valid_flag))
    ].astype(np.float64)
    if c_nz.size >= 2:
        raw_dc = np.diff(c_nz)
        rollover_mask = (
            (c_nz[:-1] >= (UINT32_MOD - UINT32_ROLLOVER_MARGIN))
            & (c_nz[1:] < UINT32_ROLLOVER_MARGIN)
        )
        counter_non_monotonic = int(np.sum((raw_dc <= 0.0) & ~rollover_mask))
        effective_dc = np.where(rollover_mask, raw_dc + UINT32_MOD, raw_dc)
        gap_mask = effective_dc > 1.0
        counter_gap_events = int(np.sum(gap_mask))
        counter_missing_samples = (
            int(np.sum(np.rint(effective_dc[gap_mask] - 1.0)))
            if counter_gap_events > 0
            else 0
        )
    else:
        counter_non_monotonic = 0
        counter_gap_events = 0
        counter_missing_samples = 0

    missing_pct = (
        100.0 * counter_missing_samples / max(n_samples, 1) if n_samples > 0 else 0.0
    )
    if (
        counter_gap_events > 3
        or missing_pct >= 1.0
        or (is_protocol_slice and underrun_zero_frame_count > 0)
    ):
        counter_verdict = "FAIL"
    elif (
        counter_gap_events > 0
        or counter_non_monotonic > 0
        or underrun_zero_frame_count > 0
    ):
        counter_verdict = "WARN"
    else:
        counter_verdict = "PASS"

    # 3. Invalid Samples (validation != 1.0) — total partition (Issue 13 fix)
    invalid_runs = _contiguous_true_runs(is_invalid_flag)
    invalid_episodes = len(invalid_runs)
    max_invalid_run_samples = max((b - a for a, b in invalid_runs), default=0)
    max_invalid_run_ms = float(max_invalid_run_samples * 1000.0 / fs)

    if n_samples == 0 or invalid_pct is None:
        invalid_verdict = "FAIL"
    else:
        eff_prot_pct = (
            invalid_pct
            if is_protocol_slice
            else (protocol_invalid_pct if protocol_invalid_pct is not None else invalid_pct)
        )
        eff_overall_pct = (
            overall_invalid_pct if overall_invalid_pct is not None else invalid_pct
        )
        if (
            eff_prot_pct > 5.0
            or (n_windows_eo is not None and n_windows_eo == 0)
            or (n_windows_ec is not None and n_windows_ec == 0)
        ):
            invalid_verdict = "FAIL"
        elif eff_overall_pct >= 1.0 or eff_prot_pct >= 1.0:
            invalid_verdict = "WARN"
        else:
            invalid_verdict = "PASS"

    # 4. Per-Channel QC (channels 0..7)
    nyq_qc = 0.5 * fs
    hi_qc = min(40.0, 0.90 * nyq_qc)
    lo_qc = min(1.0, 0.25 * hi_qc)
    sos_1_40 = signal.butter(4, [lo_qc, hi_qc], btype="bandpass", fs=fs, output="sos")
    channels_qc: dict[str, dict[str, Any]] = {}
    for ch_idx, label in enumerate(EEG_LABELS):
        arr_full = _extract_channel_array(raw_df, label)
        adc_range = _resolve_channel_adc_range(label, ch_idx, adc_ranges)
        if arr_full is None or n_samples == 0:
            channels_qc[label] = _compute_channel_qc(
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=bool),
                adc_range,
                sos_1_40,
                fs=fs,
            )
        else:
            channels_qc[label] = _compute_channel_qc(
                arr_full[s0:s1],
                is_valid_flag,
                adc_range,
                sos_1_40,
                fs=fs,
                counter=counter,
                mains_notch=mains_notch,
            )

    # 5. Battery & Posture Stability
    if full_battery is not None and n_samples > 0:
        batt_slice = full_battery[s0:s1]
        batt_valid = batt_slice[is_valid_flag & np.isfinite(batt_slice)]
        if batt_valid.size == 0:
            batt_valid = batt_slice[np.isfinite(batt_slice)]
        if batt_valid.size > 0:
            batt_start: float | None = float(batt_valid[0])
            batt_end: float | None = float(batt_valid[-1])
        else:
            batt_start, batt_end = None, None
    else:
        batt_start, batt_end = None, None

    battery_verdict = (
        "INSUFFICIENT_DATA"
        if batt_end is None
        else ("WARN" if batt_end < 15.0 else "PASS")
    )
    posture = _compute_posture_stats(raw_df, eo_slices=eo_slices, ec_slices=ec_slices)

    return {
        "n_samples": n_samples,
        "n_valid_samples": n_valid,
        "n_frames": n_frames,
        "duration_s": duration_s,
        "observed_rate_hz": observed_rate_hz,
        "effective_valid_rate_hz": effective_valid_rate_hz,
        "per_second_rate_hz": per_second_rate_hz,
        "inter_frame_ms": inter_frame_ms,
        "rate_verdict": rate_verdict,
        "counter_gap_events": counter_gap_events,
        "counter_missing_samples": counter_missing_samples,
        "counter_non_monotonic": counter_non_monotonic,
        "underrun_zero_frame_count": underrun_zero_frame_count,
        "driver_gap_fill_count": driver_gap_fill_count,
        "counter_verdict": counter_verdict,
        "counter_gap_note": COUNTER_GAP_NOTE,
        "invalid_count": invalid_count,
        "invalid_pct": invalid_pct,
        "invalid_episodes": invalid_episodes,
        "max_invalid_run_samples": max_invalid_run_samples,
        "max_invalid_run_ms": max_invalid_run_ms,
        "invalid_verdict": invalid_verdict,
        "battery_pct": {"start": batt_start, "end": batt_end, "verdict": battery_verdict},
        "posture": posture,
        "channels": channels_qc,
    }


# ---------------------------------------------------------------------------
# Live 10 Hz Alpha CSV Verification (25-Sample Exact Spacing Audit)
# ---------------------------------------------------------------------------

def verify_live_alpha_csv(path: Path) -> dict[str, Any]:
    """Verify ``live_alpha_10hz.csv`` has exact 25-sample spacing within every segment."""
    path = Path(path)
    if not path.is_file():
        return {
            "file_present": False,
            "n_estimates": 0,
            "n_segments": 0,
            "within_segment_deltas_all_25": None,
            "min_delta_samples": None,
            "max_delta_samples": None,
            "non_25_delta_count": 0,
            "csv_delta_matches_recomputed": None,
        }

    n_estimates = 0
    seen_segments: set[int] = set()
    prev_seg_id: int | None = None
    prev_end_idx: int | None = None
    deltas: list[int] = []
    csv_delta_mismatch = 0

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seg_id = _parse_int(row.get("segment_id"))
            end_idx = _parse_int(row.get("window_end_sample_index"))
            if seg_id is None or end_idx is None:
                continue
            n_estimates += 1
            seen_segments.add(seg_id)

            raw_d_str = str(row.get("delta_samples_in_segment") or "").strip()
            if prev_seg_id is not None and seg_id == prev_seg_id and prev_end_idx is not None:
                actual_delta = end_idx - prev_end_idx
                deltas.append(actual_delta)
                try:
                    d_flt = float(raw_d_str) if raw_d_str else math.nan
                except ValueError:
                    d_flt = math.nan
                if not math.isfinite(d_flt) or d_flt != float(actual_delta):
                    csv_delta_mismatch += 1
            prev_seg_id = seg_id
            prev_end_idx = end_idx

    if deltas:
        min_d = int(min(deltas))
        max_d = int(max(deltas))
        non_25 = int(sum(d != LIVE_ALPHA_HOP_SAMPLES for d in deltas))
        all_25: bool | None = bool(non_25 == 0 and csv_delta_mismatch == 0)
        csv_matches: bool | None = bool(csv_delta_mismatch == 0)
    else:
        min_d = None
        max_d = None
        non_25 = 0
        all_25 = None
        csv_matches = None

    return {
        "file_present": True,
        "n_estimates": n_estimates,
        "n_segments": len(seen_segments),
        "within_segment_deltas_all_25": all_25,
        "min_delta_samples": min_d,
        "max_delta_samples": max_d,
        "non_25_delta_count": non_25,
        "csv_delta_matches_recomputed": csv_matches,
    }


# ---------------------------------------------------------------------------
# Posterior Spectral Analysis & Sensitivity Audit (process_plan.md §3.4.1)
# ---------------------------------------------------------------------------

def _safe_compare(
    eo_val: float | None,
    ec_val: float | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return (delta, ratio, pct_change, db_change) guarded against None or <= 0."""
    if eo_val is None or ec_val is None:
        return None, None, None, None
    delta = float(ec_val - eo_val)
    if eo_val <= 0.0:
        return delta, None, None, None
    ratio = float(ec_val / eo_val)
    pct_change = float(100.0 * (ec_val - eo_val) / eo_val)
    db_change = float(10.0 * math.log10(ratio)) if ratio > 0.0 else None
    return delta, ratio, pct_change, db_change


def _divergence_flag(mean_v: float | None, median_v: float | None) -> bool:
    if mean_v is None or median_v is None:
        return False
    return abs(mean_v - median_v) / max(abs(median_v), 1e-12) > 0.50


def _compute_channel_spectral(
    values: np.ndarray,
    counter: np.ndarray,
    validation: np.ndarray,
    blocks: Sequence[BlockSlice],
    hop_samples: int = HOP_SAMPLES,
    use_trapezoid: bool = False,
    fs: float = FS_HZ,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute per-block and EO/EC spectral summaries + PSD arrays for plotting."""
    block_powers: dict[str, list[float]] = {b: [] for b in ORDERED_BLOCKS}
    eo_powers: list[float] = []
    ec_powers: list[float] = []
    eo_psds: list[np.ndarray] = []
    ec_psds: list[np.ndarray] = []
    overall_powers: list[float] = []
    overall_psds: list[np.ndarray] = []
    freqs_ref: np.ndarray | None = None

    if blocks:
        for blk in blocks:
            s0, s1 = blk.s_excluded_end, blk.s_end
            if s1 <= s0:
                continue
            wins = extract_valid_windows(
                values[s0:s1],
                counter[s0:s1],
                validation[s0:s1],
                win_samples=WIN_SAMPLES,
                hop_samples=hop_samples,
            )
            for w in wins:
                f, density, p_riemann = alpha_power(w, sampling_rate=fs)
                freqs_ref = f
                if use_trapezoid:
                    mask = (f >= ALPHA_FMIN_HZ) & (f <= ALPHA_FMAX_HZ)
                    pwr = float(np.trapezoid(density[mask], f[mask]))
                else:
                    pwr = p_riemann
                block_powers[blk.label].append(pwr)
                overall_powers.append(pwr)
                overall_psds.append(density)
                if blk.condition == "EO":
                    eo_powers.append(pwr)
                    eo_psds.append(density)
                elif blk.condition == "EC":
                    ec_powers.append(pwr)
                    ec_psds.append(density)
    else:
        # Continuous eventless recording (e.g., direct viewer .gteg capture without EO/EC cues)
        wins = extract_valid_windows(
            values,
            counter,
            validation,
            win_samples=WIN_SAMPLES,
            hop_samples=hop_samples,
        )
        for w in wins:
            f, density, p_riemann = alpha_power(w, sampling_rate=fs)
            freqs_ref = f
            if use_trapezoid:
                mask = (f >= ALPHA_FMIN_HZ) & (f <= ALPHA_FMAX_HZ)
                pwr = float(np.trapezoid(density[mask], f[mask]))
            else:
                pwr = p_riemann
            overall_powers.append(pwr)
            overall_psds.append(density)

    n_by_block = {b: len(block_powers[b]) for b in ORDERED_BLOCKS}
    block_means: dict[str, float | None] = {
        b: (float(np.mean(block_powers[b])) if block_powers[b] else None)
        for b in ORDERED_BLOCKS
    }
    block_medians: dict[str, float | None] = {
        b: (float(np.median(block_powers[b])) if block_powers[b] else None)
        for b in ORDERED_BLOCKS
    }

    def _pool_stats(vals: list[float]) -> tuple[float | None, float | None, list[float] | None]:
        if not vals:
            return None, None, None
        arr = np.asarray(vals, dtype=np.float64)
        q25, q75 = np.percentile(arr, [25.0, 75.0])
        return float(np.mean(arr)), float(np.median(arr)), [float(q25), float(q75)]

    eo_mean, eo_median, eo_iqr = _pool_stats(eo_powers)
    ec_mean, ec_median, ec_iqr = _pool_stats(ec_powers)
    overall_mean, overall_median, overall_iqr = _pool_stats(overall_powers)

    def _equal_block_avg(m1: float | None, m2: float | None) -> float | None:
        if m1 is not None and m2 is not None:
            return float(0.5 * (m1 + m2))
        return m1 if m1 is not None else m2

    eo_eq_mean = _equal_block_avg(block_means["EO1"], block_means["EO2"])
    ec_eq_mean = _equal_block_avg(block_means["EC1"], block_means["EC2"])

    delta_mean, ratio_mean, pct_mean, db_mean = _safe_compare(eo_mean, ec_mean)
    _, ratio_median, pct_median, db_median = _safe_compare(eo_median, ec_median)
    _, ratio_eq, pct_eq, db_eq = _safe_compare(eo_eq_mean, ec_eq_mean)

    ec1_gt_eo1 = (
        bool(block_means["EC1"] > block_means["EO1"])
        if (block_means["EC1"] is not None and block_means["EO1"] is not None)
        else None
    )
    ec2_gt_eo2 = (
        bool(block_means["EC2"] > block_means["EO2"])
        if (block_means["EC2"] is not None and block_means["EO2"] is not None)
        else None
    )
    consistent = (
        bool(ec1_gt_eo1 and ec2_gt_eo2)
        if (ec1_gt_eo1 is not None and ec2_gt_eo2 is not None)
        else None
    )

    summary = {
        "n_windows_eo": len(eo_powers),
        "n_windows_ec": len(ec_powers),
        "n_windows_by_block": n_by_block,
        "eo_mean_uv2": eo_mean,
        "ec_mean_uv2": ec_mean,
        "eo_equal_block_mean_uv2": eo_eq_mean,
        "ec_equal_block_mean_uv2": ec_eq_mean,
        "eo_blocks_unbalanced": bool(n_by_block["EO1"] != n_by_block["EO2"]),
        "ec_blocks_unbalanced": bool(n_by_block["EC1"] != n_by_block["EC2"]),
        "eo_median_uv2": eo_median,
        "ec_median_uv2": ec_median,
        "eo_iqr_uv2": eo_iqr,
        "ec_iqr_uv2": ec_iqr,
        "block_means_uv2": block_means,
        "block_medians_uv2": block_medians,
        "delta_mean_uv2": delta_mean,
        "ratio_mean": ratio_mean,
        "pct_change_mean": pct_mean,
        "db_change_mean": db_mean,
        "ratio_equal_block_mean": ratio_eq,
        "pct_change_equal_block_mean": pct_eq,
        "db_change_equal_block_mean": db_eq,
        "ratio_median": ratio_median,
        "pct_change_median": pct_median,
        "db_change_median": db_median,
        "ec1_gt_eo1": ec1_gt_eo1,
        "ec2_gt_eo2": ec2_gt_eo2,
        "consistent_both_cycles": consistent,
        "mean_median_divergence_flag": bool(
            _divergence_flag(eo_mean, eo_median)
            or _divergence_flag(ec_mean, ec_median)
            or (not blocks and _divergence_flag(overall_mean, overall_median))
        ),
        "overall_n_windows": len(overall_powers),
        "overall_mean_uv2": overall_mean,
        "overall_median_uv2": overall_median,
        "overall_iqr_uv2": overall_iqr,
    }

    def _psd_envelope(psds: list[np.ndarray]) -> dict[str, np.ndarray] | None:
        if not psds:
            return None
        mat = np.vstack(psds)
        return {
            "mean": np.mean(mat, axis=0),
            "q25": np.percentile(mat, 25.0, axis=0),
            "q75": np.percentile(mat, 75.0, axis=0),
        }

    psd_curves = {
        "freqs": freqs_ref,
        "eo": _psd_envelope(eo_psds),
        "ec": _psd_envelope(ec_psds),
        "overall": _psd_envelope(overall_psds),
    }
    return summary, psd_curves


def compute_posterior_spectral_and_audit(
    raw_df: Mapping[str, np.ndarray],
    blocks: Sequence[BlockSlice],
    fs: float = FS_HZ,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run primary lsl_oz.py spectral scoring and 5-item sensitivity audit on PO7, Oz, PO8."""
    if "validation" in raw_df:
        validation = np.asarray(raw_df["validation"], dtype=np.float64)
        n_rows_sp = validation.size
    else:
        any_col = next(iter(raw_df.values()), np.empty(0))
        n_rows_sp = len(any_col)
        validation = np.ones(n_rows_sp, dtype=np.float64)
    counter = (
        np.asarray(raw_df["counter"], dtype=np.float64)
        if "counter" in raw_df
        else np.arange(1, n_rows_sp + 1, dtype=np.float64)
    )

    spectral_posterior: dict[str, dict[str, Any]] = {}
    psd_curves_by_ch: dict[str, dict[str, Any]] = {}

    audit_specs: list[tuple[str, int, bool]] = [
        ("hop_25_10hz", LIVE_ALPHA_HOP_SAMPLES, False),
        ("hop_62_0248s", 62, False),
        ("hop_250_50pct", 250, False),
        ("hop_500_nonoverlap", 500, False),
        ("trapezoid_8_12hz", HOP_SAMPLES, True),
    ]
    sensitivity_audit: dict[str, dict[str, Any]] = {name: {} for name, _, _ in audit_specs}

    for ch in POSTERIOR_LABELS:
        vals = _extract_channel_array(raw_df, ch)
        if vals is None:
            vals = np.full(counter.size, np.nan, dtype=np.float64)

        primary_summary, psd_curves = _compute_channel_spectral(
            vals, counter, validation, blocks, hop_samples=HOP_SAMPLES, use_trapezoid=False, fs=fs
        )
        spectral_posterior[ch] = primary_summary
        psd_curves_by_ch[ch] = psd_curves

        for audit_name, hop, use_trap in audit_specs:
            audit_summary, _ = _compute_channel_spectral(
                vals, counter, validation, blocks, hop_samples=hop, use_trapezoid=use_trap, fs=fs
            )
            sensitivity_audit[audit_name][ch] = {
                "n_windows_eo": audit_summary["n_windows_eo"],
                "n_windows_ec": audit_summary["n_windows_ec"],
                "eo_mean_uv2": audit_summary["eo_mean_uv2"],
                "ec_mean_uv2": audit_summary["ec_mean_uv2"],
                "eo_median_uv2": audit_summary["eo_median_uv2"],
                "ec_median_uv2": audit_summary["ec_median_uv2"],
                "ratio_mean": audit_summary["ratio_mean"],
                "pct_change_mean": audit_summary["pct_change_mean"],
                "db_change_mean": audit_summary["db_change_mean"],
                "ratio_median": audit_summary["ratio_median"],
                "overall_n_windows": audit_summary["overall_n_windows"],
                "overall_mean_uv2": audit_summary["overall_mean_uv2"],
                "overall_median_uv2": audit_summary["overall_median_uv2"],
            }

    return spectral_posterior, sensitivity_audit, psd_curves_by_ch


# ---------------------------------------------------------------------------
# Gap-Safe Display Filter & Two-Panel 300-DPI Figure (process_plan.md §3.4.2)
# ---------------------------------------------------------------------------

def _gap_safe_display_filter(
    x: np.ndarray,
    validation: np.ndarray,
    fs: float = FS_HZ,
    counter: np.ndarray | None = None,
) -> np.ndarray:
    """Filter per contiguous valid finite counter-continuous span >= 28 samples in float64."""
    nyq_disp = 0.5 * fs
    hi_disp = min(30.0, 0.90 * nyq_disp)
    lo_disp = min(1.0, 0.25 * hi_disp)
    sos_bp = signal.butter(4, [lo_disp, hi_disp], btype="bandpass", fs=fs, output="sos")
    sos_bs = (
        signal.butter(4, [58.0, 62.0], btype="bandstop", fs=fs, output="sos")
        if 62.0 < 0.98 * nyq_disp
        else None
    )

    out = np.full(x.size, np.nan, dtype=np.float64)
    valid_mask = np.isfinite(validation) & (validation == 1.0) & np.isfinite(x)
    if counter is not None:
        c_arr = np.asarray(counter, dtype=np.float64)
        valid_mask = valid_mask & np.isfinite(c_arr) & (c_arr >= 0.0)
    else:
        c_arr = None
    for a, b in _contiguous_valid_counter_runs(valid_mask, c_arr):
        if (b - a) < MIN_FILTER_SPAN_SAMPLES:
            continue
        seg = x[a:b].astype(np.float64)
        seg = seg - float(np.mean(seg))
        seg = signal.sosfiltfilt(sos_bp, seg)
        if sos_bs is not None:
            seg = signal.sosfiltfilt(sos_bs, seg)
        out[a:b] = seg
    return out


def _fmt_num(val: float | None, fmt: str = ".2f", na: str = "N/A") -> str:
    if val is None or not math.isfinite(val):
        return na
    return format(val, fmt)


def _fmt_signed(val: float | None, fmt: str = "+.1f", suffix: str = "", na: str = "N/A") -> str:
    if val is None or not math.isfinite(val):
        return na
    return f"{format(val, fmt)}{suffix}"


def generate_posterior_figure(
    out_path: Path,
    raw_df: Mapping[str, np.ndarray],
    blocks: Sequence[BlockSlice],
    protocol_bounds: tuple[int, int] | None,
    spectral_posterior: Mapping[str, Mapping[str, Any]],
    psd_curves_by_ch: Mapping[str, Mapping[str, Any]],
    qc_full: Mapping[str, Any],
    qc_protocol: Mapping[str, Any] | None,
    serial: str,
    run_timestamp: str,
    exclude_s: float = DEFAULT_EXCLUDE_S,
    fs: float = FS_HZ,
) -> Path:
    """Render single 2-panel 300-DPI figure via headless Agg backend."""
    fig = Figure(figsize=(14.0, 8.5), dpi=300, facecolor="#FFFFFF")
    canvas = FigureCanvasAgg(fig)

    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.15, 1.0],
        hspace=0.44,
        wspace=0.26,
        top=0.86,
        bottom=0.09,
        left=0.07,
        right=0.95,
    )
    ax_top = fig.add_subplot(gs[0, :])
    axes_psd = [fig.add_subplot(gs[1, i]) for i in range(3)]

    # Header (Suptitle + Subtitle with explicit Protocol Valid %)
    if qc_protocol is not None and qc_protocol.get("invalid_pct") is not None:
        valid_pct_str = f"{100.0 - float(qc_protocol['invalid_pct']):.1f}%"
    elif qc_full.get("invalid_pct") is not None:
        valid_pct_str = f"{100.0 - float(qc_full['invalid_pct']):.1f}% (full)"
    else:
        valid_pct_str = "N/A"

    fig.suptitle(
        f"Unicorn Hybrid Black Hardware Check — Posterior Response ({serial}, {run_timestamp})",
        fontsize=13.5,
        fontweight="bold",
        color="#111827",
        y=0.965,
    )
    fig.text(
        0.5,
        0.922,
        (
            f"250 Hz | Protocol Valid: {valid_pct_str} | "
            f"PSD: raw unfiltered, 2.0 s Hann, constant detrend, 0.25 s hop (63 samp), "
            f"8–12 Hz Riemann sum (lsl_oz.py)"
        ),
        ha="center",
        va="center",
        fontsize=9.5,
        color="#374151",
    )

    # ------------------------------------------------------------------
    # Panel (a): 60-s Posterior Traces (PO7, Oz, PO8)
    # ------------------------------------------------------------------
    sample_index = np.asarray(raw_df["sample_index"], dtype=np.float64)
    n_total = sample_index.size
    val_all = (
        np.asarray(raw_df["validation"], dtype=np.float64)
        if "validation" in raw_df
        else np.ones(n_total, dtype=np.float64)
    )

    if n_total > 0:
        if blocks:
            anchor_row = blocks[0].s_start
        elif protocol_bounds is not None:
            anchor_row = protocol_bounds[0]
        else:
            anchor_row = 0
        anchor_row = max(0, min(anchor_row, n_total - 1))
        eo1_sample_index = float(sample_index[anchor_row])

        if protocol_bounds is not None:
            disp_s0 = max(0, protocol_bounds[0])
            disp_s1 = min(n_total, max(protocol_bounds[1], disp_s0))
            if disp_s1 <= disp_s0:
                disp_s0, disp_s1 = 0, n_total
                eo1_sample_index = float(sample_index[0])
        else:
            disp_s0, disp_s1 = 0, n_total

        t_rel = (sample_index[disp_s0:disp_s1] - eo1_sample_index) / fs
        val_disp = val_all[disp_s0:disp_s1]
        cnt_disp = (
            np.asarray(raw_df["counter"], dtype=np.float64)[disp_s0:disp_s1]
            if "counter" in raw_df
            else None
        )

        filtered_traces: dict[str, np.ndarray] = {}
        finite_pool: list[np.ndarray] = []
        for ch in POSTERIOR_LABELS:
            arr = _extract_channel_array(raw_df, ch)
            if arr is None:
                yf = np.full(t_rel.size, np.nan, dtype=np.float64)
            else:
                yf = _gap_safe_display_filter(
                    arr[disp_s0:disp_s1], val_disp, fs=fs, counter=cnt_disp
                )
            filtered_traces[ch] = yf
            fmask = np.isfinite(yf)
            if np.any(fmask):
                finite_pool.append(np.abs(yf[fmask]))

        if finite_pool:
            p98 = float(np.nanpercentile(np.concatenate(finite_pool), 98.0))
            if not math.isfinite(p98) or p98 <= 0.0:
                p98 = 50.0
        else:
            p98 = 50.0

        spacing_uv = min(500.0, max(100.0, 2.5 * p98))
        clamp_uv = 0.48 * spacing_uv
        any_clamped = False

        # Break plotted polylines cleanly at any counter discontinuity
        plot_spans = _contiguous_valid_counter_runs(np.ones(t_rel.size, dtype=bool), cnt_disp)
        lane_offsets = {"PO7": 2.0 * spacing_uv, "Oz": 1.0 * spacing_uv, "PO8": 0.0}
        for ch in POSTERIOR_LABELS:
            yf = filtered_traces[ch]
            fmask = np.isfinite(yf)
            if np.any(fmask) and np.any(np.abs(yf[fmask]) > clamp_uv):
                any_clamped = True
            y_base = np.where(fmask, np.clip(yf, -clamp_uv, clamp_uv), np.nan) + lane_offsets[ch]
            ax_top.axhline(
                lane_offsets[ch],
                color="#E5E7EB",
                linewidth=0.7,
                linestyle="-",
                zorder=1,
            )
            labeled = False
            for sp_a, sp_b in plot_spans:
                ax_top.plot(
                    t_rel[sp_a:sp_b],
                    y_base[sp_a:sp_b],
                    color=POSTERIOR_PALETTE[ch],
                    linewidth=0.85,
                    zorder=3,
                    label=None if labeled else ch,
                )
                labeled = True

        # X-limits
        if blocks:
            last_t = (
                (float(sample_index[min(blocks[-1].s_end, n_total) - 1]) - eo1_sample_index) / fs
                if blocks[-1].s_end > 0
                else 60.0
            )
            x_max = max(60.0, last_t) if len(blocks) == 4 else max(1.0, last_t)
        else:
            x_max = max(1.0, float(t_rel[-1]) if t_rel.size > 0 else 60.0)
        ax_top.set_xlim(0.0, x_max)
        ax_top.set_ylim(-0.68 * spacing_uv, 2.68 * spacing_uv)

        # EC shading, block labels, and 2.0-s transition hatching
        ec_labeled = False
        ex_labeled = False
        xaxis_tf = ax_top.get_xaxis_transform()
        for blk in blocks:
            t_start = (
                (float(sample_index[min(blk.s_start, n_total - 1)]) - eo1_sample_index) / fs
            )
            if blk.s_end < n_total:
                t_end = (float(sample_index[blk.s_end]) - eo1_sample_index) / fs
            else:
                t_end = (float(sample_index[n_total - 1]) + 1.0 - eo1_sample_index) / fs
            t_ex_end = min(t_start + exclude_s, t_end)

            if blk.condition == "EC":
                ax_top.axvspan(
                    t_start,
                    t_end,
                    color="#DBEAFE",
                    alpha=0.65,
                    zorder=0,
                    label=None if ec_labeled else "Eyes Closed (EC)",
                )
                ec_labeled = True

            if t_ex_end > t_start:
                ax_top.axvspan(
                    t_start,
                    t_ex_end,
                    facecolor="#E5E7EB",
                    edgecolor="#9CA3AF",
                    hatch="///",
                    alpha=0.45,
                    linewidth=0.5,
                    zorder=1,
                    label=None if ex_labeled else f"Excluded {exclude_s:g} s transition",
                )
                ex_labeled = True

            if t_start > 0.0:
                ax_top.axvline(t_start, color="#6B7280", linestyle=":", linewidth=0.9, zorder=2)

            label_pretty = f"{blk.condition} {blk.label[-1]}"
            t_mid = 0.5 * (t_start + t_end)
            if 0.0 <= t_mid <= x_max:
                ax_top.text(
                    t_mid,
                    0.955,
                    label_pretty,
                    transform=xaxis_tf,
                    ha="center",
                    va="top",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1E3A8A" if blk.condition == "EC" else "#374151",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "#FFFFFF",
                        "edgecolor": "none",
                        "alpha": 0.75,
                    },
                    zorder=5,
                )

        # Invalid sample red ticks along bottom spine
        inv_mask = ~(np.isfinite(val_disp) & (val_disp == 1.0))
        if np.any(inv_mask):
            t_inv = t_rel[inv_mask]
            ax_top.plot(
                t_inv,
                np.full_like(t_inv, 0.025),
                "|",
                color="#DC2626",
                markersize=7.5,
                markeredgewidth=0.9,
                transform=xaxis_tf,
                zorder=5,
                label="Invalid (validation != 1)",
            )

        # Explicit vertical uV scale bar outside right spine (exact data-unit height)
        bar_uv = 100.0 if spacing_uv >= 250.0 else 50.0
        yaxis_tf = ax_top.get_yaxis_transform()
        y_bar_mid = 1.0 * spacing_uv
        y_bar_lo = y_bar_mid - 0.5 * bar_uv
        y_bar_hi = y_bar_mid + 0.5 * bar_uv
        ax_top.plot(
            [1.012, 1.012],
            [y_bar_lo, y_bar_hi],
            color="#111827",
            linewidth=2.2,
            transform=yaxis_tf,
            clip_on=False,
        )
        ax_top.plot(
            [1.007, 1.017],
            [y_bar_lo, y_bar_lo],
            color="#111827",
            linewidth=1.2,
            transform=yaxis_tf,
            clip_on=False,
        )
        ax_top.plot(
            [1.007, 1.017],
            [y_bar_hi, y_bar_hi],
            color="#111827",
            linewidth=1.2,
            transform=yaxis_tf,
            clip_on=False,
        )
        ax_top.text(
            1.022,
            y_bar_mid,
            f"{bar_uv:.0f} µV",
            transform=yaxis_tf,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
            clip_on=False,
        )

        ax_top.set_yticks([0.0, spacing_uv, 2.0 * spacing_uv])
        ax_top.set_yticklabels(["PO8", "Oz", "PO7"], fontweight="bold", fontsize=9.5)
        for tick_lbl, ch_name in zip(ax_top.get_yticklabels(), ("PO8", "Oz", "PO7")):
            tick_lbl.set_color(POSTERIOR_PALETTE[ch_name])

        panel_a_title = (
            "(a) Posterior EEG Traces "
            "(1–30 Hz + 60 Hz zero-phase display filter; PSD uses raw unfiltered data)"
        )
        if any_clamped:
            panel_a_title += f" — traces clamped at ±{clamp_uv:.0f} µV for display"
        ax_top.set_title(panel_a_title, fontsize=10.5, fontweight="bold", color="#111827", pad=8)
        ax_top.legend(
            loc="lower right",
            ncol=min(6, len(ax_top.get_legend_handles_labels()[0])),
            fontsize=7.5,
            framealpha=0.88,
            edgecolor="#D1D5DB",
        )
    else:
        ax_top.set_title(
            "(a) Posterior EEG Traces — No samples recorded",
            fontsize=10.5,
            fontweight="bold",
            color="#111827",
        )
        ax_top.text(
            0.5,
            0.5,
            "No raw EEG samples available",
            transform=ax_top.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            color="#6B7280",
        )

    ax_top.set_xlabel(
        "Time relative to Eyes Open 1 (s)" if blocks else "Time from recording start (s)",
        fontsize=9.5,
        color="#1F2937",
    )
    ax_top.set_ylabel("Channel", fontsize=9.5, color="#1F2937")
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.grid(axis="x", color="#F3F4F6", linewidth=0.7)

    # ------------------------------------------------------------------
    # Panel (b): Shared Log-Scale EO vs EC (or Continuous Overall) PSDs (1-35 Hz)
    # ------------------------------------------------------------------
    continuous_mode = len(blocks) == 0
    psd_keys_for_ylim = ("overall",) if continuous_mode else ("eo", "ec")
    pos_vals: list[np.ndarray] = []
    for ch in POSTERIOR_LABELS:
        curves = psd_curves_by_ch.get(ch, {})
        freqs = curves.get("freqs")
        if freqs is None:
            continue
        fmask = (freqs >= 1.0) & (freqs <= 35.0)
        for cond_key in psd_keys_for_ylim:
            env = curves.get(cond_key)
            if env is None:
                continue
            for arr_key in ("mean", "q25", "q75"):
                vals = env[arr_key][fmask]
                pos = vals[np.isfinite(vals) & (vals > 0.0)]
                if pos.size > 0:
                    pos_vals.append(pos)

    if pos_vals:
        all_pos = np.concatenate(pos_vals)
        y_min = max(1e-6, float(np.min(all_pos)) * 0.5)
        y_max = float(np.max(all_pos)) * 4.0
        if y_max <= y_min:
            y_min, y_max = 1e-3, 1e2
    else:
        y_min, y_max = 1e-3, 1e2

    qc_source = (
        qc_protocol
        if (qc_protocol is not None and qc_protocol.get("n_samples", 0) > 0)
        else qc_full
    )

    for idx, ch in enumerate(POSTERIOR_LABELS):
        ax = axes_psd[idx]
        curves = psd_curves_by_ch.get(ch, {})
        spec = spectral_posterior.get(ch, {})
        freqs = curves.get("freqs")
        eo_env = curves.get("eo")
        ec_env = curves.get("ec")
        overall_env = curves.get("overall")

        ax.set_yscale("log")
        ax.set_xlim(1.0, 35.0)
        ax.set_ylim(y_min, y_max)

        # 8-12 Hz alpha band shading + dashed boundaries
        ax.axvspan(ALPHA_FMIN_HZ, ALPHA_FMAX_HZ, color="#FDE68A", alpha=0.45, zorder=0)
        ax.axvline(ALPHA_FMIN_HZ, color="#B45309", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
        ax.axvline(ALPHA_FMAX_HZ, color="#B45309", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)

        ch_badge = (
            qc_source.get("channels", {}).get(ch, {}).get("verdict", "UNKNOWN")
        )

        if continuous_mode:
            if freqs is not None and overall_env is not None:
                fmask = (freqs >= 1.0) & (freqs <= 35.0)
                fp = freqs[fmask]
                mean_all = np.maximum(overall_env["mean"][fmask], y_min * 0.5)
                q25_all = np.maximum(overall_env["q25"][fmask], y_min * 0.5)
                q75_all = np.maximum(overall_env["q75"][fmask], y_min * 0.5)
                ax.fill_between(fp, q25_all, q75_all, color=POSTERIOR_PALETTE[ch], alpha=0.20, zorder=2)
                ax.plot(
                    fp,
                    mean_all,
                    color=POSTERIOR_PALETTE[ch],
                    linewidth=1.8,
                    zorder=3,
                    label="Overall (mean ± IQR)",
                )
            n_overall = int(spec.get("overall_n_windows", 0))
            if n_overall == 0:
                ax.text(
                    0.5,
                    0.42,
                    "Insufficient valid 2.0 s windows\nfor continuous PSD",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#991B1B",
                    bbox={
                        "boxstyle": "round,pad=0.35",
                        "facecolor": "#FEF2F2",
                        "edgecolor": "#FCA5A5",
                        "alpha": 0.92,
                    },
                    zorder=6,
                )
            ann_lines = [
                "Overall 8–12 Hz (no EO/EC cues)",
                (
                    f"Mean: {_fmt_num(spec.get('overall_mean_uv2'))} | "
                    f"Median: {_fmt_num(spec.get('overall_median_uv2'))} µV²"
                ),
                f"Windows: N={n_overall} | QC: {ch_badge}",
            ]
        else:
            if freqs is not None:
                fmask = (freqs >= 1.0) & (freqs <= 35.0)
                fp = freqs[fmask]
                if eo_env is not None:
                    mean_eo = np.maximum(eo_env["mean"][fmask], y_min * 0.5)
                    q25_eo = np.maximum(eo_env["q25"][fmask], y_min * 0.5)
                    q75_eo = np.maximum(eo_env["q75"][fmask], y_min * 0.5)
                    ax.fill_between(fp, q25_eo, q75_eo, color="#1D4ED8", alpha=0.18, zorder=2)
                    ax.plot(fp, mean_eo, color="#1D4ED8", linewidth=1.8, zorder=3, label="EO (mean ± IQR)")
                if ec_env is not None:
                    mean_ec = np.maximum(ec_env["mean"][fmask], y_min * 0.5)
                    q25_ec = np.maximum(ec_env["q25"][fmask], y_min * 0.5)
                    q75_ec = np.maximum(ec_env["q75"][fmask], y_min * 0.5)
                    ax.fill_between(fp, q25_ec, q75_ec, color="#DC2626", alpha=0.18, zorder=2)
                    ax.plot(fp, mean_ec, color="#DC2626", linewidth=1.8, zorder=3, label="EC (mean ± IQR)")

            n_eo = int(spec.get("n_windows_eo", 0))
            n_ec = int(spec.get("n_windows_ec", 0))
            if n_eo == 0 or n_ec == 0:
                ax.text(
                    0.5,
                    0.42,
                    "Insufficient valid windows\nfor EO/EC comparison",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#991B1B",
                    bbox={
                        "boxstyle": "round,pad=0.35",
                        "facecolor": "#FEF2F2",
                        "edgecolor": "#FCA5A5",
                        "alpha": 0.92,
                    },
                    zorder=6,
                )
            ann_lines = [
                (
                    f"Mean 8–12 Hz: EO {_fmt_num(spec.get('eo_mean_uv2'))} | "
                    f"EC {_fmt_num(spec.get('ec_mean_uv2'))} µV² "
                    f"({_fmt_signed(spec.get('pct_change_mean'), '+.1f', '%')} / "
                    f"{_fmt_signed(spec.get('db_change_mean'), '+.2f', ' dB')})"
                ),
                (
                    f"Median 8–12 Hz: EO {_fmt_num(spec.get('eo_median_uv2'))} | "
                    f"EC {_fmt_num(spec.get('ec_median_uv2'))} µV² "
                    f"(R={_fmt_num(spec.get('ratio_median'))}×)"
                ),
                f"Windows: EO={n_eo}, EC={n_ec} | QC: {ch_badge}",
            ]

        ax.text(
            0.98,
            0.97,
            "\n".join(ann_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.0,
            color="#111827",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#FFFFFF",
                "edgecolor": "#D1D5DB",
                "alpha": 0.90,
            },
            zorder=7,
        )

        ax.set_title(
            f"(b{idx + 1}) {ch} PSD (Raw Unfiltered)",
            fontsize=10.0,
            fontweight="bold",
            color=POSTERIOR_PALETTE[ch],
            pad=6,
        )
        ax.set_xlabel("Frequency (Hz)", fontsize=9.0, color="#1F2937")
        if idx == 0:
            ax.set_ylabel("PSD (µV²/Hz)", fontsize=9.0, color="#1F2937")
            if (continuous_mode and overall_env is not None) or (
                not continuous_mode and (eo_env is not None or ec_env is not None)
            ):
                ax.legend(loc="lower left", fontsize=7.5, framealpha=0.90, edgecolor="#D1D5DB")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, which="major", color="#E5E7EB", linewidth=0.7)
        ax.grid(True, which="minor", color="#F3F4F6", linewidth=0.4)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.png")
    try:
        canvas.print_png(str(tmp_path))
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


# ---------------------------------------------------------------------------
# Fast Offline Raw-Trace + 10 Hz Alpha Replay MP4 Renderer (Pillow + FFmpeg)
# ---------------------------------------------------------------------------

REPLAY_WIDTH = 1280
REPLAY_HEIGHT = 720
REPLAY_DEFAULT_FPS = 20
REPLAY_DEFAULT_WINDOW_S = 10.0

_REPLAY_DARK_CH_COLORS: dict[str, tuple[int, int, int]] = {
    "Fz": (148, 163, 184),
    "C3": (148, 163, 184),
    "Cz": (148, 163, 184),
    "C4": (148, 163, 184),
    "Pz": (148, 163, 184),
    "PO7": (0, 212, 255),
    "Oz": (255, 209, 102),
    "PO8": (255, 92, 138),
}

_REPLAY_PHASE_LABELS: dict[str, tuple[str, tuple[int, int, int]]] = {
    "EYES_OPEN_1": ("EYES OPEN 1", (30, 64, 175)),
    "EYES_CLOSED_1": ("EYES CLOSED 1", (15, 118, 110)),
    "EYES_OPEN_2": ("EYES OPEN 2", (30, 64, 175)),
    "EYES_CLOSED_2": ("EYES CLOSED 2", (15, 118, 110)),
}


def _find_ffmpeg_binary() -> str | None:
    """Locate ffmpeg executable via PATH or Homebrew default."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    homebrew = Path("/opt/homebrew/bin/ffmpeg")
    if homebrew.is_file():
        return str(homebrew)
    return None


def _load_replay_fonts() -> dict[str, Any]:
    """Load crisp system fonts for Pillow rendering with safe bitmap fallback."""
    from PIL import ImageFont

    def _try_font(paths: Sequence[str], size: int) -> Any:
        for fp in paths:
            if Path(fp).is_file():
                try:
                    return ImageFont.truetype(fp, size=size)
                except OSError:
                    continue
        return ImageFont.load_default()

    sans_paths = (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    )
    mono_paths = (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    return {
        "title": _try_font(sans_paths, 15),
        "badge": _try_font(sans_paths, 13),
        "label": _try_font(sans_paths, 12),
        "small": _try_font(sans_paths, 11),
        "mono": _try_font(mono_paths, 12),
        "mono_sm": _try_font(mono_paths, 11),
    }


def _load_or_compute_10hz_alpha_series(
    run_dir: Path,
    raw_df: Mapping[str, np.ndarray],
    span_start: int,
    span_end: int,
    fs: float = FS_HZ,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], str]:
    """Load live_alpha_10hz.csv or compute fallback 500-samp/25-samp-hop alpha power.

    Returns (row_indices, segment_ids, {'PO7': arr, 'Oz': arr, 'PO8': arr}, source_label).
    """
    sample_index_arr = np.asarray(raw_df["sample_index"], dtype=np.int64)
    n_total = sample_index_arr.size

    la_path = run_dir / "live_alpha_10hz.csv"
    if la_path.is_file():
        row_idxs: list[int] = []
        seg_ids: list[int] = []
        po7_vals: list[float] = []
        oz_vals: list[float] = []
        po8_vals: list[float] = []
        with la_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                end_sidx = _parse_int(row.get("window_end_sample_index"))
                seg_id = _parse_int(row.get("segment_id"))
                if end_sidx is None:
                    continue
                if (
                    n_total > 0
                    and sample_index_arr[0] == 0
                    and sample_index_arr[-1] == n_total - 1
                ):
                    rpos = max(0, min(end_sidx, n_total - 1))
                elif n_total > 0:
                    rpos = int(np.clip(np.searchsorted(sample_index_arr, end_sidx), 0, n_total - 1))
                else:
                    rpos = 0
                row_idxs.append(rpos)
                seg_ids.append(seg_id if seg_id is not None else 1)
                po7_vals.append(_parse_float(row.get("po7_alpha_uv2")))
                oz_vals.append(_parse_float(row.get("oz_alpha_uv2")))
                po8_vals.append(_parse_float(row.get("po8_alpha_uv2")))
        if row_idxs:
            order = np.argsort(np.asarray(row_idxs, dtype=np.int64), kind="mergesort")
            return (
                np.asarray(row_idxs, dtype=np.int64)[order],
                np.asarray(seg_ids, dtype=np.int64)[order],
                {
                    "PO7": np.asarray(po7_vals, dtype=np.float64)[order],
                    "Oz": np.asarray(oz_vals, dtype=np.float64)[order],
                    "PO8": np.asarray(po8_vals, dtype=np.float64)[order],
                },
                "live_alpha_10hz.csv",
            )

    # Fallback: compute exact lsl_oz.py 500-sample / 25-sample hop alpha on raw_eeg.csv
    c_start = max(0, span_start)
    c_end = min(n_total, span_end)
    if c_end - c_start < WIN_SAMPLES:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, {ch: empty_f for ch in POSTERIOR_LABELS}, "fallback_raw_10hz"

    counter = (
        np.asarray(raw_df["counter"], dtype=np.float64)[c_start:c_end]
        if "counter" in raw_df
        else np.arange(1, c_end - c_start + 1, dtype=np.float64)
    )
    validation = (
        np.asarray(raw_df["validation"], dtype=np.float64)[c_start:c_end]
        if "validation" in raw_df
        else np.ones(c_end - c_start, dtype=np.float64)
    )

    ch_slices: dict[str, np.ndarray] = {}
    for ch in POSTERIOR_LABELS:
        arr = _extract_channel_array(raw_df, ch)
        ch_slices[ch] = (
            arr[c_start:c_end].astype(np.float64)
            if arr is not None
            else np.full(c_end - c_start, np.nan, dtype=np.float64)
        )

    all_finite = (
        np.isfinite(ch_slices["PO7"])
        & np.isfinite(ch_slices["Oz"])
        & np.isfinite(ch_slices["PO8"])
    )
    # Drive window offsets on joint-finite mask so all 3 posterior channels stay aligned
    proxy_vals = np.where(all_finite, ch_slices["Oz"], np.nan)
    win_records = _extract_valid_windows_with_offsets(
        proxy_vals,
        counter,
        validation,
        win_samples=WIN_SAMPLES,
        hop_samples=LIVE_ALPHA_HOP_SAMPLES,
    )
    if not win_records:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, {ch: empty_f for ch in POSTERIOR_LABELS}, "fallback_raw_10hz"

    n_wins = len(win_records)
    end_rows = np.empty(n_wins, dtype=np.int64)
    seg_ids_arr = np.empty(n_wins, dtype=np.int64)
    cur_seg = 1
    prev_end_off: int | None = None
    for idx_w, (s_off, e_off, _) in enumerate(win_records):
        if prev_end_off is not None and (e_off - prev_end_off) != LIVE_ALPHA_HOP_SAMPLES:
            cur_seg += 1
        end_rows[idx_w] = c_start + e_off
        seg_ids_arr[idx_w] = cur_seg
        prev_end_off = e_off

    alpha_out: dict[str, np.ndarray] = {}
    for ch in POSTERIOR_LABELS:
        mat = np.empty((n_wins, WIN_SAMPLES), dtype=np.float64)
        src_arr = ch_slices[ch]
        for idx_w, (s_off, e_off, _) in enumerate(win_records):
            mat[idx_w] = src_arr[s_off : e_off + 1]
        f_v, d_v = signal.periodogram(
            mat,
            fs=float(fs),
            window="hann",
            detrend="constant",
            scaling="density",
            return_onesided=True,
            axis=-1,
        )
        amask = (f_v >= ALPHA_FMIN_HZ) & (f_v <= ALPHA_FMAX_HZ)
        df = float(f_v[1] - f_v[0])
        alpha_out[ch] = (d_v[:, amask].sum(axis=-1) * df).astype(np.float64)

    return end_rows, seg_ids_arr, alpha_out, "fallback_raw_10hz"


def _draw_gapped_polyline(
    draw: Any,
    xs: np.ndarray,
    ys: np.ndarray,
    finite_mask: np.ndarray,
    color: tuple[int, int, int],
    width: int,
) -> None:
    """Draw contiguous finite runs as separate Pillow polylines (clean NaN breaks)."""
    if xs.size < 2:
        return
    for a, b in _contiguous_true_runs(finite_mask):
        if (b - a) < 2:
            continue
        seg_x = xs[a:b]
        seg_y = ys[a:b]
        flat = np.empty(seg_x.size * 2, dtype=np.int32)
        flat[0::2] = seg_x
        flat[1::2] = seg_y
        draw.line(flat.tolist(), fill=color, width=width)


def render_raw_trace_replay_mp4(
    run_dir: Path,
    out_path: Path | None = None,
    fps: int = REPLAY_DEFAULT_FPS,
    window_s: float = REPLAY_DEFAULT_WINDOW_S,
) -> dict[str, Any]:
    """Render a deterministic 1280x720 dark-theme H.264 MP4 replaying all 8 EEG traces
    and synchronized 10 Hz posterior alpha power via Pillow + FFmpeg pipe.

    Requires zero macOS Screen Recording permissions.
    """
    run_dir = Path(run_dir)
    fps_int = int(fps)
    if not (5 <= fps_int <= 60):
        raise ValueError(f"fps must be between 5 and 60, got {fps}")
    if not (math.isfinite(window_s) and window_s > 0.0):
        raise ValueError(f"window_s must be > 0, got {window_s}")

    target_out = Path(out_path) if out_path is not None else (run_dir / "raw_trace_replay.mp4")

    def _error_result(msg: str) -> dict[str, Any]:
        return {
            "created": False,
            "path": str(target_out),
            "fps": fps_int,
            "duration_s": 0.0,
            "frame_count": 0,
            "width": REPLAY_WIDTH,
            "height": REPLAY_HEIGHT,
            "size_bytes": 0,
            "error": msg,
        }

    ffmpeg_bin = _find_ffmpeg_binary()
    if not ffmpeg_bin:
        return _error_result("ffmpeg binary not found in PATH or /opt/homebrew/bin/ffmpeg")

    if not run_dir.is_dir():
        return _error_result(f"Run directory does not exist: {run_dir}")

    raw_csv = run_dir / "raw_eeg.csv"
    if not raw_csv.is_file():
        return _error_result(f"raw_eeg.csv not found in {run_dir}")

    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        return _error_result(f"Pillow not available: {exc}")

    # Load optional existing metadata for serial/run_id/config
    meta_path = run_dir / "metadata_qc.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}

    fs = float(meta.get("device", {}).get("sampling_rate_hz") or FS_HZ)
    raw_excl = meta.get("acquisition_config", {}).get("exclude_transition_s")
    exclude_s = float(DEFAULT_EXCLUDE_S if raw_excl is None else raw_excl)
    raw_blk_dur = meta.get("acquisition_config", {}).get("block_duration_s")
    block_duration_s = float(DEFAULT_BLOCK_DURATION_S if raw_blk_dur is None else raw_blk_dur)
    serial = str(meta.get("device", {}).get("serial_number") or "UNKNOWN")
    run_id = str(meta.get("run_info", {}).get("run_id") or run_dir.name)

    raw_df = load_raw_eeg_csv(raw_csv)
    sample_index_arr = np.asarray(raw_df["sample_index"], dtype=np.int64)
    n_total = int(sample_index_arr.size)
    if n_total == 0:
        return _error_result("raw_eeg.csv contains 0 samples")

    counter_arr = (
        np.asarray(raw_df["counter"], dtype=np.float64)
        if "counter" in raw_df
        else np.arange(1, n_total + 1, dtype=np.float64)
    )
    val_arr = (
        np.asarray(raw_df["validation"], dtype=np.float64)
        if "validation" in raw_df
        else np.ones(n_total, dtype=np.float64)
    )
    valid_bool = np.isfinite(val_arr) & (val_arr == 1.0)

    # Align events & determine replay span (protocol slice if present, else full recording)
    reconstructed_mono, reconstructed_rate, slope, intercept = (
        reconstruct_monotonic_sample_clock(raw_df, fs=fs)
    )
    events, _ = load_and_align_events(
        run_dir / "events.csv",
        raw_df=raw_df,
        reconstructed_mono_s=reconstructed_mono,
        clock_slope=slope,
        clock_intercept=intercept,
        reconstructed_rate_hz=reconstructed_rate,
    )
    blocks, protocol_bounds, _, _ = build_protocol_blocks(
        events,
        n_samples=n_total,
        exclude_s=exclude_s,
        block_duration_s=block_duration_s,
        fs=fs,
    )

    if protocol_bounds is not None and protocol_bounds[1] > protocol_bounds[0]:
        replay_start, replay_end = protocol_bounds
    else:
        replay_start, replay_end = 0, n_total

    n_replay = replay_end - replay_start
    if n_replay <= 0:
        return _error_result("Empty replay span")

    win_n = max(2, int(round(window_s * fs)))
    filter_start = max(0, replay_start - win_n)
    filter_end = replay_end

    # Pre-filter all 8 channels once (gap-safe float64 per valid finite counter-continuous span >= 28)
    filtered_8: dict[str, np.ndarray] = {}
    finite_abs_pool: list[np.ndarray] = []
    val_filt_slice = val_arr[filter_start:filter_end]
    cnt_filt_slice = counter_arr[filter_start:filter_end]
    for ch in EEG_LABELS:
        arr = _extract_channel_array(raw_df, ch)
        if arr is None:
            yf = np.full(filter_end - filter_start, np.nan, dtype=np.float64)
        else:
            yf = _gap_safe_display_filter(
                arr[filter_start:filter_end], val_filt_slice, fs=fs, counter=cnt_filt_slice
            )
        filtered_8[ch] = yf
        fmask = np.isfinite(yf)
        if np.any(fmask):
            finite_abs_pool.append(np.abs(yf[fmask]))

    if finite_abs_pool:
        p98_uv = float(np.nanpercentile(np.concatenate(finite_abs_pool), 98.0))
        if not math.isfinite(p98_uv) or p98_uv <= 0.0:
            amp_uv = 50.0
        else:
            amp_uv = float(min(250.0, max(50.0, math.ceil((p98_uv * 1.4) / 25.0) * 25.0)))
    else:
        amp_uv = 50.0

    # Load or compute 10 Hz posterior alpha series
    alpha_rows, alpha_segs, alpha_vals, alpha_src = _load_or_compute_10hz_alpha_series(
        run_dir,
        raw_df=raw_df,
        span_start=max(0, filter_start - WIN_SAMPLES),
        span_end=filter_end,
        fs=fs,
    )
    alpha_pool: list[np.ndarray] = []
    for ch in POSTERIOR_LABELS:
        a_v = alpha_vals[ch]
        good_a = a_v[np.isfinite(a_v) & (a_v >= 0.0)]
        if good_a.size > 0:
            alpha_pool.append(good_a)
    if alpha_pool:
        p98_a = float(np.nanpercentile(np.concatenate(alpha_pool), 98.0))
        alpha_ymax = float(max(10.0, math.ceil((p98_a * 1.30) / 5.0) * 5.0))
    else:
        alpha_ymax = 50.0

    # Layout coordinates (1280 x 720)
    plot_left = 96
    plot_right = 1256
    plot_w = plot_right - plot_left  # 1160 px

    eeg_top = 62
    eeg_bottom = 486
    eeg_h = eeg_bottom - eeg_top  # 424 px (~66% of plot area below header)
    lane_h = eeg_h / len(EEG_LABELS)  # 53.0 px per channel
    lane_half_px = lane_h * 0.44
    lane_centers = [eeg_top + (i + 0.5) * lane_h for i in range(len(EEG_LABELS))]

    alpha_hdr_top = 492
    alpha_top = 516
    alpha_bottom = 694
    alpha_h = alpha_bottom - alpha_top  # 178 px (bottom section 492..714 ~34%)

    fonts = _load_replay_fonts()

    # Build static base canvas once
    bg_color = (11, 17, 32)       # #0B1120
    header_bg = (17, 24, 39)      # #111827
    panel_bg = (15, 23, 42)       # #0F172A
    post_bg = (25, 31, 46)        # subtle posterior highlight tint
    border_col = (51, 65, 85)     # #334155
    grid_col = (30, 41, 59)       # #1E293B
    text_muted = (148, 163, 184)  # #94A3B8
    text_bright = (241, 245, 249) # #F1F5F9

    base_img = Image.new("RGB", (REPLAY_WIDTH, REPLAY_HEIGHT), bg_color)
    bdraw = ImageDraw.Draw(base_img)

    # Header bar background & static right-side disclaimer
    bdraw.rectangle([0, 0, REPLAY_WIDTH - 1, 55], fill=header_bg)
    bdraw.line([(0, 55), (REPLAY_WIDTH - 1, 55)], fill=border_col, width=1)
    note_txt = "Display 1–30 Hz + 60 Hz | Raw unfiltered archived & scored"
    note_bbox = bdraw.textbbox((0, 0), note_txt, font=fonts["small"])
    bdraw.text(
        (REPLAY_WIDTH - 16 - (note_bbox[2] - note_bbox[0]), 36),
        note_txt,
        fill=text_muted,
        font=fonts["small"],
    )

    # Static panel frames
    bdraw.rectangle([plot_left, eeg_top, plot_right, eeg_bottom], fill=panel_bg, outline=border_col)
    post_top_y = int(round(eeg_top + 5 * lane_h))
    bdraw.rectangle(
        [plot_left + 1, post_top_y, plot_right - 1, eeg_bottom - 1],
        fill=post_bg,
    )
    bdraw.rectangle([plot_left - 4, post_top_y, plot_left - 1, eeg_bottom], fill=(255, 209, 102))

    bdraw.rectangle([plot_left, alpha_top, plot_right, alpha_bottom], fill=panel_bg, outline=border_col)

    # Left-margin EEG channel labels
    for idx_ch, ch in enumerate(EEG_LABELS):
        cy = lane_centers[idx_ch]
        lbl = f"★ {ch}" if ch in POSTERIOR_LABELS else f"  {ch}"
        col = _REPLAY_DARK_CH_COLORS[ch]
        fnt = fonts["badge"] if ch in POSTERIOR_LABELS else fonts["label"]
        bdraw.text((12, int(round(cy - 7))), lbl, fill=col, font=fnt)

    # Right-edge scale badge & Alpha panel Y-axis ticks
    bdraw.text((12, eeg_top - 2), f"±{amp_uv:.0f}µV", fill=(100, 116, 139), font=fonts["mono_sm"])
    bdraw.text((10, alpha_hdr_top + 2), "8–12 Hz", fill=(255, 209, 102), font=fonts["badge"])
    bdraw.text((10, alpha_hdr_top + 18), "(µV²)", fill=text_muted, font=fonts["small"])
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y_tick = int(round(alpha_bottom - frac * alpha_h))
        val_tick = frac * alpha_ymax
        bdraw.text((34, y_tick - 6), f"{val_tick:5.0f}", fill=text_muted, font=fonts["mono_sm"])

    # Bottom X-axis time ticks (-window_s .. 0s)
    n_xticks = 5
    for i_t in range(n_xticks + 1):
        frac = i_t / n_xticks
        x_tick = int(round(plot_left + frac * plot_w))
        t_off = -window_s * (1.0 - frac)
        lbl_t = "0s (now)" if i_t == n_xticks else f"{t_off:+.0f}s"
        tb = bdraw.textbbox((0, 0), lbl_t, font=fonts["mono_sm"])
        tw = tb[2] - tb[0]
        tx = min(REPLAY_WIDTH - tw - 8, max(plot_left, x_tick - tw // 2))
        bdraw.text((tx, alpha_bottom + 5), lbl_t, fill=text_muted, font=fonts["mono_sm"])

    # Compute exact frame schedule across [replay_start, replay_end)
    replay_duration_s = n_replay / fs
    n_frames = max(1, int(round(replay_duration_s * fps_int)))
    if n_frames == 1:
        frame_rows = np.asarray([replay_end - 1], dtype=np.int64)
    else:
        raw_step = np.rint((np.arange(n_frames, dtype=np.float64) + 1.0) * (fs / fps_int)).astype(
            np.int64
        )
        frame_rows = np.clip(replay_start + raw_step - 1, replay_start, replay_end - 1)
        frame_rows[-1] = replay_end - 1

    # Helper for vertical grid lines drawn after background EC shading
    grid_x_positions = [
        int(round(plot_left + (sec / window_s) * plot_w))
        for sec in range(1, max(1, int(math.ceil(window_s))))
        if 0 < sec < window_s
    ]
    alpha_grid_y = [
        int(round(alpha_bottom - frac * alpha_h)) for frac in (0.25, 0.5, 0.75)
    ]

    # Prepare FFmpeg process piping raw rgb24 frames to atomic temporary MP4
    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = target_out.with_name(f".{target_out.name}.tmp.{os.getpid()}.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{REPLAY_WIDTH}x{REPLAY_HEIGHT}",
        "-r", str(fps_int),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]

    stderr_chunks: list[bytes] = []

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

    proc: subprocess.Popen[bytes] | None = None
    stderr_thread: threading.Thread | None = None

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stderr is not None
        stderr_thread = threading.Thread(
            target=_drain_stderr, args=(proc.stderr,), daemon=True
        )
        stderr_thread.start()

        px_per_sample = plot_w / float(win_n - 1) if win_n > 1 else float(plot_w)
        alpha_hdr_prefix = (
            f"10 Hz Posterior Alpha Power ({alpha_src}, 500-samp Hann / 25-samp hop)"
        )
        title_str = f"Unicorn Raw Trace Replay — {serial} ({run_id})"

        for cur_row_np in frame_rows:
            cur_row = int(cur_row_np)
            win_left_row = cur_row - win_n + 1  # may be < 0 on early frames

            frame_img = base_img.copy()
            draw = ImageDraw.Draw(frame_img)

            # 1. Dynamic EC & 2-s excluded shading inside visible [win_left_row, cur_row]
            active_block: BlockSlice | None = None
            in_excluded = False
            for blk in blocks:
                if blk.s_start <= cur_row < blk.s_end:
                    active_block = blk
                    in_excluded = cur_row < blk.s_excluded_end

                ov_s = max(blk.s_start, win_left_row)
                ov_e = min(blk.s_end, cur_row + 1)
                if ov_e <= ov_s:
                    continue
                x0 = int(round(plot_left + (ov_s - win_left_row) * px_per_sample))
                x1 = int(round(plot_left + (ov_e - 1 - win_left_row) * px_per_sample))
                x0 = max(plot_left + 1, min(plot_right - 1, x0))
                x1 = max(x0, min(plot_right - 1, x1))

                if blk.condition == "EC":
                    # Shaded EC bands in both EEG and Alpha panels
                    draw.rectangle([x0, eeg_top + 1, x1, post_top_y - 1], fill=(22, 39, 72))
                    draw.rectangle([x0, post_top_y, x1, eeg_bottom - 1], fill=(30, 44, 74))
                    draw.rectangle([x0, alpha_top + 1, x1, alpha_bottom - 1], fill=(22, 39, 72))

                # 2-s excluded transition highlight strip
                ex_s = max(blk.s_start, win_left_row)
                ex_e = min(blk.s_excluded_end, cur_row + 1)
                if ex_e > ex_s:
                    xe0 = max(plot_left + 1, min(plot_right - 1, int(round(plot_left + (ex_s - win_left_row) * px_per_sample))))
                    xe1 = max(xe0, min(plot_right - 1, int(round(plot_left + (ex_e - 1 - win_left_row) * px_per_sample))))
                    draw.rectangle([xe0, eeg_top + 1, xe1, eeg_bottom - 1], fill=(42, 36, 30))

                # Block boundary line & compact label
                if win_left_row <= blk.s_start <= cur_row:
                    xb = max(plot_left + 1, min(plot_right - 1, int(round(plot_left + (blk.s_start - win_left_row) * px_per_sample))))
                    draw.line([(xb, eeg_top + 1), (xb, eeg_bottom - 1)], fill=(148, 163, 184), width=1)
                    draw.line([(xb, alpha_top + 1), (xb, alpha_bottom - 1)], fill=(100, 116, 139), width=1)

                lbl_x = max(plot_left + 4, min(plot_right - 46, x0 + 4))
                if x1 - x0 >= 32:
                    draw.text(
                        (lbl_x, eeg_top + 4),
                        f"{blk.condition} {blk.label[-1]}",
                        fill=(147, 197, 253) if blk.condition == "EC" else text_muted,
                        font=fonts["small"],
                    )

            # 2. Subtle grid lines & horizontal channel centerlines on top of shading
            for gx in grid_x_positions:
                draw.line([(gx, eeg_top + 1), (gx, eeg_bottom - 1)], fill=grid_col, width=1)
                draw.line([(gx, alpha_top + 1), (gx, alpha_bottom - 1)], fill=grid_col, width=1)
            for cy in lane_centers:
                cy_i = int(round(cy))
                draw.line([(plot_left + 1, cy_i), (plot_right - 1, cy_i)], fill=grid_col, width=1)
            draw.line([(plot_left + 1, post_top_y), (plot_right - 1, post_top_y)], fill=(71, 85, 105), width=1)
            for gy in alpha_grid_y:
                draw.line([(plot_left + 1, gy), (plot_right - 1, gy)], fill=grid_col, width=1)

            # 3. Scrolling 8-channel EEG traces (NaN-safe, zero ringing)
            seg_s = max(filter_start, win_left_row)
            seg_e = cur_row + 1
            if seg_e > seg_s:
                local_s = seg_s - filter_start
                local_e = seg_e - filter_start
                xs_eeg = np.rint(
                    plot_left + (np.arange(seg_s, seg_e, dtype=np.float64) - win_left_row) * px_per_sample
                ).astype(np.int32)
                cnt_seg_spans = _contiguous_valid_counter_runs(
                    np.ones(seg_e - seg_s, dtype=bool), counter_arr[seg_s:seg_e]
                )

                for idx_ch, ch in enumerate(EEG_LABELS):
                    y_seg = filtered_8[ch][local_s:local_e]
                    fmask = np.isfinite(y_seg)
                    if not np.any(fmask):
                        continue
                    norm = np.clip(np.where(fmask, y_seg, 0.0) / amp_uv, -1.0, 1.0)
                    ys_eeg = np.rint(lane_centers[idx_ch] - norm * lane_half_px).astype(np.int32)
                    for ca, cb in cnt_seg_spans:
                        if (cb - ca) < 1:
                            continue
                        _draw_gapped_polyline(
                            draw,
                            xs_eeg[ca:cb],
                            ys_eeg[ca:cb],
                            fmask[ca:cb],
                            color=_REPLAY_DARK_CH_COLORS[ch],
                            width=2 if ch in POSTERIOR_LABELS else 1,
                        )

                # Red validation != 1 ticks along bottom of EEG panel
                inv_seg = ~valid_bool[seg_s:seg_e]
                if np.any(inv_seg):
                    inv_xs = np.unique(xs_eeg[inv_seg])
                    for ix in inv_xs.tolist():
                        draw.line([(ix, eeg_bottom - 9), (ix, eeg_bottom - 1)], fill=(239, 68, 68), width=1)

            # 4. Bottom 10 Hz Posterior Alpha Power curves & numeric readouts
            draw.text((plot_left, alpha_hdr_top + 2), alpha_hdr_prefix, fill=text_muted, font=fonts["small"])
            if alpha_rows.size > 0:
                idx_lo = int(np.searchsorted(alpha_rows, max(0, win_left_row), side="left"))
                idx_hi = int(np.searchsorted(alpha_rows, cur_row, side="right"))
            else:
                idx_lo, idx_hi = 0, 0

            latest_alpha: dict[str, float | None] = {ch: None for ch in POSTERIOR_LABELS}
            if idx_hi > idx_lo:
                sub_rows = alpha_rows[idx_lo:idx_hi]
                sub_segs = alpha_segs[idx_lo:idx_hi]
                xs_a = np.rint(
                    plot_left + (sub_rows.astype(np.float64) - win_left_row) * px_per_sample
                ).astype(np.int32)

                # Break lines across segment boundaries or large sample gaps
                seg_starts = [0]
                for m in range(1, sub_rows.size):
                    if sub_segs[m] != sub_segs[m - 1] or (sub_rows[m] - sub_rows[m - 1]) > (LIVE_ALPHA_HOP_SAMPLES * 2):
                        seg_starts.append(m)
                seg_starts.append(int(sub_rows.size))

                for ch in POSTERIOR_LABELS:
                    sub_v = alpha_vals[ch][idx_lo:idx_hi]
                    fin_indices = np.flatnonzero(np.isfinite(sub_v))
                    if fin_indices.size > 0:
                        latest_alpha[ch] = float(sub_v[fin_indices[-1]])
                    for k_s in range(len(seg_starts) - 1):
                        a0, a1 = seg_starts[k_s], seg_starts[k_s + 1]
                        if (a1 - a0) < 2:
                            continue
                        sv = sub_v[a0:a1]
                        fm = np.isfinite(sv)
                        clamped = np.clip(np.where(fm, sv, 0.0) / alpha_ymax, 0.0, 1.0)
                        ys_a = np.rint(alpha_bottom - 2 - clamped * (alpha_h - 4)).astype(np.int32)
                        _draw_gapped_polyline(
                            draw,
                            xs_a[a0:a1],
                            ys_a,
                            fm,
                            color=_REPLAY_DARK_CH_COLORS[ch],
                            width=2,
                        )
            else:
                draw.text(
                    (plot_left + 16, alpha_top + alpha_h // 2 - 8),
                    "Warming up 500-sample (2.0 s) window...",
                    fill=text_muted,
                    font=fonts["label"],
                )

            # Live numeric alpha readouts (top-right of Alpha section)
            readout_x = plot_right - 365
            for ch in POSTERIOR_LABELS:
                v_ch = latest_alpha[ch]
                txt_ch = f"{ch}: {v_ch:6.1f} µV²" if v_ch is not None else f"{ch}:   N/A µV²"
                draw.text((readout_x, alpha_hdr_top + 2), txt_ch, fill=_REPLAY_DARK_CH_COLORS[ch], font=fonts["mono"])
                readout_x += 124

            # 5. Dynamic Header Bar: title, phase badge, 2s EXCLUDED pill, elapsed, idx/cnt/val
            draw.text((16, 8), title_str, fill=text_bright, font=fonts["title"])

            if active_block is not None:
                phase_txt, phase_col = _REPLAY_PHASE_LABELS.get(
                    active_block.phase, (active_block.phase, (51, 65, 85))
                )
            else:
                phase_txt, phase_col = ("FREE RUN / PREVIEW", (51, 65, 85))

            pill_x = 16
            pill_y = 30
            pb = draw.textbbox((0, 0), phase_txt, font=fonts["badge"])
            pw = (pb[2] - pb[0]) + 16
            draw.rounded_rectangle([pill_x, pill_y, pill_x + pw, pill_y + 20], radius=4, fill=phase_col)
            draw.text((pill_x + 8, pill_y + 2), phase_txt, fill=text_bright, font=fonts["badge"])
            pill_x += pw + 8

            if in_excluded and exclude_s > 0.0:
                ex_txt = f"{exclude_s:g}s EXCLUDED"
                eb = draw.textbbox((0, 0), ex_txt, font=fonts["badge"])
                ew = (eb[2] - eb[0]) + 14
                draw.rounded_rectangle([pill_x, pill_y, pill_x + ew, pill_y + 20], radius=4, fill=(180, 83, 9))
                draw.text((pill_x + 7, pill_y + 2), ex_txt, fill=text_bright, font=fonts["badge"])
                pill_x += ew + 10

            elapsed_s = (cur_row - replay_start) / fs
            s_idx_val = int(sample_index_arr[cur_row])
            cnt_val = counter_arr[cur_row]
            cnt_str = f"{int(cnt_val)}" if math.isfinite(cnt_val) else "NaN"
            is_val_ok = bool(valid_bool[cur_row])

            telem_str = (
                f"t = {elapsed_s:6.2f} s / {replay_duration_s:5.1f} s  |  "
                f"sample_index = {s_idx_val}  |  counter = {cnt_str}"
            )
            draw.text((REPLAY_WIDTH - 510, 10), telem_str, fill=text_bright, font=fonts["mono"])

            v_txt = "VALID" if is_val_ok else "INVALID (val=0)"
            v_col = (21, 128, 61) if is_val_ok else (185, 28, 28)
            vb = draw.textbbox((0, 0), v_txt, font=fonts["badge"])
            vw = (vb[2] - vb[0]) + 14
            draw.rounded_rectangle(
                [REPLAY_WIDTH - 16 - vw, 8, REPLAY_WIDTH - 16, 28], radius=4, fill=v_col
            )
            draw.text((REPLAY_WIDTH - 16 - vw + 7, 10), v_txt, fill=text_bright, font=fonts["badge"])

            try:
                proc.stdin.write(frame_img.tobytes())
            except (BrokenPipeError, OSError):
                break

        pipe_broken = False
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except (BrokenPipeError, OSError):
            pipe_broken = True

        ret = proc.wait(timeout=60.0)
        if stderr_thread is not None:
            stderr_thread.join(timeout=5.0)

        if ret != 0 or pipe_broken:
            err_tail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()[-600:]
            msg_prefix = (
                f"ffmpeg exited early (code {ret})"
                if pipe_broken and ret == 0
                else f"ffmpeg exited with code {ret}"
            )
            return _error_result(f"{msg_prefix}: {err_tail}" if err_tail else msg_prefix)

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
            "width": REPLAY_WIDTH,
            "height": REPLAY_HEIGHT,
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


# ---------------------------------------------------------------------------
# Three-Finding Summary Report & Failure-Mode Report (process_plan.md §3.5.3)
# ---------------------------------------------------------------------------

def format_failure_report(
    last_successful_stage: str,
    failed_stage: str,
    error_type: str,
    error_message: str,
    next_action: str,
    extra_details: str | None = None,
) -> str:
    """Format the standardized 4-item Stage Failure-Mode report."""
    lines = [
        "# Unicorn Hybrid Black Hardware Check — Failure-Mode Report",
        "",
        f"1. **Last successful step:** {last_successful_stage}",
        f"2. **Failed step:** {failed_stage}",
        f"3. **Exact error:** `{error_type}`: {error_message}",
        f"4. **Next physical or permission action required:** {next_action}",
    ]
    if extra_details:
        lines.extend(["", "## Diagnostic Details", "", extra_details])
    lines.append("")
    return "\n".join(lines)


def generate_summary_findings_md(metadata: Mapping[str, Any]) -> str:
    """Generate the concise 3-finding neutral report matching process_plan.md §3.5.3."""
    run_info = metadata.get("run_info", {})
    env = metadata.get("environment", {})
    dev = metadata.get("device", {})
    stage = metadata.get("stage_status", {})
    align = metadata.get("event_alignment", {})
    qc_full = metadata.get("qc_full", {})
    qc_prot = metadata.get("qc_protocol") or {}
    live_alpha = metadata.get("live_alpha_10hz_verification", {})
    spectral = metadata.get("spectral_posterior", {})
    audit = metadata.get("sensitivity_audit", {})
    verdicts = metadata.get("verdicts", {})

    serial = dev.get("serial_number", "UNKNOWN")
    acq_pass = verdicts.get("direct_mac_acquisition") == "PASS"
    acq_yes_no = "Yes" if acq_pass else "No"
    qc_main = qc_prot if qc_prot.get("n_samples", 0) > 0 else qc_full
    qc_scope_label = "60-s protocol" if qc_prot.get("n_samples", 0) > 0 else "full recording"

    os_str = f"{env.get('os', platform.system())} {env.get('macos_version', platform.mac_ver()[0] or '')} ({env.get('arch', platform.machine())})".strip()
    gp_ver = env.get("gpype_version") or "4.2.0"
    gu_ver = env.get("gtec_unicorn_version") or "2.0.0"

    lines: list[str] = [
        f"# Unicorn Hybrid Black Hardware Check — Summary Findings ({serial})",
        "",
        f"- **Run ID:** `{run_info.get('run_id', 'unknown')}`",
        f"- **Protocol Completed:** `{stage.get('protocol_completed', False)}`",
        f"- **Overall Hardware Check Ready:** `{verdicts.get('overall_hardware_check_ready', False)}`",
    ]
    if run_info.get("is_replay_import"):
        lines.append(
            f"- **Source Archive (`.gteg`):** `{run_info.get('source_gteg')}` "
            f"(`source_mode = {run_info.get('source_mode', dev.get('original_source_mode', 'unknown'))}`)"
        )
    lines.append("")

    if stage.get("failed_stage"):
        lines.extend(
            [
                "> **Stage Failure Recorded:** "
                f"Last successful: `{stage.get('last_successful_stage')}` | "
                f"Failed: `{stage.get('failed_stage')}` | "
                f"`{stage.get('error_type')}`: {stage.get('error_message')}",
                "",
            ]
        )

    # ---- Finding 1 ----
    per_sec = qc_main.get("per_second_rate_hz") or {}
    ifi = qc_main.get("inter_frame_ms") or {}
    batt = qc_main.get("battery_pct") or {}
    posture = qc_main.get("posture") or {}

    raw_mode = run_info.get("source_mode") or dev.get("original_source_mode")
    orig_source_mode = str(raw_mode) if raw_mode else (
        "live_bluetooth" if dev.get("local_mac_bluetooth") is True else "unknown"
    )
    prov = str(verdicts.get("capture_provenance") or "")
    stream_qc_str = str(verdicts.get("stream_signal_qc") or ("PASS" if acq_pass else "FAIL"))
    if acq_pass:
        acq_lead = (
            f"**Yes** — Direct local macOS Bluetooth acquisition (`{os_str}`, "
            f"`gpype {gp_ver}` + `gtec-unicorn {gu_ver}`, `gp.HybridBlack`, serial `{serial}`). "
        )
    elif run_info.get("is_replay_import"):
        acq_lead = (
            f"**No (Offline `.gteg` Replay Import, `source_mode={orig_source_mode}`, `stream_signal_qc={stream_qc_str}`)** — "
            f"Analyzed archived recording `{run_info.get('source_gteg')}` (serial `{serial}`; "
            f"replayed archive is not a live direct session on this run). "
        )
    elif prov != "direct_mac_bluetooth":
        acq_lead = (
            f"**No (Non-direct / synthetic source, `local_mac_bluetooth={dev.get('local_mac_bluetooth')}`, "
            f"`source_mode={orig_source_mode}`, `stream_signal_qc={stream_qc_str}`)** — "
            f"No direct local macOS Bluetooth acquisition occurred (serial `{serial}`). "
        )
    else:
        acq_lead = (
            f"**No (Direct macOS Bluetooth acquisition failed stream QC, `stream_signal_qc={stream_qc_str}`)** — "
            f"Direct local macOS Bluetooth acquisition (`{os_str}`, "
            f"`gpype {gp_ver}` + `gtec-unicorn {gu_ver}`, `gp.HybridBlack`, serial `{serial}`). "
        )

    lines.extend(
        [
            "## 1. Did this Mac directly acquire live EEG?",
            "",
            acq_lead
            + f"Metrics below are reported for the **{qc_scope_label}** (`N = {qc_main.get('n_samples', 0)}` samples, "
            f"`{qc_main.get('n_frames', 0)}` complete frames; full recording `N = {qc_full.get('n_samples', 0)}`):",
            "",
            f"- **Observed delivery rate (`{qc_main.get('rate_verdict', 'N/A')}`):** "
            f"`{_fmt_num(qc_main.get('observed_rate_hz'))} Hz` "
            f"(effective valid rate: `{_fmt_num(qc_main.get('effective_valid_rate_hz'))} Hz`; "
            f"1-s bin min/median/max: `{_fmt_num(per_sec.get('min'), '.1f')}` / "
            f"`{_fmt_num(per_sec.get('median'), '.1f')}` / `{_fmt_num(per_sec.get('max'), '.1f')} Hz`; "
            f"inter-frame median/p95/max: `{_fmt_num(ifi.get('median'), '.1f')}` / "
            f"`{_fmt_num(ifi.get('p95'), '.1f')}` / `{_fmt_num(ifi.get('max'), '.1f')} ms`).",
            f"- **Counter gaps & underruns (`{qc_main.get('counter_verdict', 'N/A')}`):** "
            f"`{qc_main.get('counter_gap_events', 0)}` gap events "
            f"(`{qc_main.get('counter_missing_samples', 0)}` missing samples), "
            f"`{qc_main.get('counter_non_monotonic', 0)}` non-monotonic ticks, "
            f"`{qc_main.get('underrun_zero_frame_count', 0)}` `HybridBlack` zero-filled underrun frames (`validation == 0 & counter == 0`).",
            f"- **Invalid samples (`validation != 1.0`, `{qc_main.get('invalid_verdict', 'N/A')}`):** "
            f"`{qc_main.get('invalid_count', 0)}` samples (`{_fmt_num(qc_main.get('invalid_pct'))}%`: "
            f"`{qc_main.get('driver_gap_fill_count', 0)}` driver gap-fills + "
            f"`{qc_main.get('underrun_zero_frame_count', 0)}` zero-filled underruns; "
            f"`{qc_main.get('invalid_episodes', 0)}` contiguous episodes, max dropout "
            f"`{qc_main.get('max_invalid_run_samples', 0)}` samples / `{_fmt_num(qc_main.get('max_invalid_run_ms'), '.1f')} ms`). "
            f"*Note:* {COUNTER_GAP_NOTE}",
        ]
    )

    if live_alpha.get("file_present"):
        lines.append(
            f"- **Live 10 Hz alpha stream (`live_alpha_10hz.csv`):** "
            f"`{live_alpha.get('n_estimates', 0)}` estimates across `{live_alpha.get('n_segments', 0)}` segment(s); "
            f"`within_segment_deltas_all_25 = {live_alpha.get('within_segment_deltas_all_25')}` "
            f"(min/max within-segment step: `{live_alpha.get('min_delta_samples')}` / `{live_alpha.get('max_delta_samples')}` samples)."
        )
    else:
        lines.append("- **Live 10 Hz alpha stream (`live_alpha_10hz.csv`):** Not present in run directory.")

    lines.append(
        f"- **Battery, posture & event alignment:** "
        f"Battery `{_fmt_num(batt.get('start'), '.1f')}% -> {_fmt_num(batt.get('end'), '.1f')}%` (`{batt.get('verdict', 'N/A')}`); "
        f"posture accel std EO/EC `{_fmt_num(posture.get('accel_std_eo_g'), '.4f')}` / `{_fmt_num(posture.get('accel_std_ec_g'), '.4f')} g` "
        f"(`{posture.get('verdict', 'N/A')}`, gyro std EO/EC `{_fmt_num(posture.get('gyro_std_eo_dps'), '.2f')}` / `{_fmt_num(posture.get('gyro_std_ec_dps'), '.2f')} deg/s`); "
        f"event slicing via `{align.get('slicing_source', 'none')}`, max `|alignment_offset_ms|` = `{_fmt_num(align.get('max_abs_offset_ms'), '.1f')} ms`"
        + (" (**WARNING: > 100 ms**)." if align.get("alignment_warning") else ".")
    )
    lines.append("")

    # ---- Finding 2 ----
    adc_src = (
        "live `amp.get_configuration()` Channel.range"
        if dev.get("adc_range_from_device")
        else "nominal ±750,000 µV fallback"
    )
    lines.extend(
        [
            "## 2. Were the posterior channels usable?",
            "",
            f"Per-channel QC on valid finite samples (`{qc_scope_label}`; hard-rail clipping checked against {adc_src}; "
            f"strict precedence `INSUFFICIENT_DATA > CLIPPED > FLAT > DEGRADED > USABLE`):",
            "",
            "| Channel | QC Badge | Valid Windows (EO / EC) | Raw PTP (µV) | 1–40 Hz AC RMS (µV) | Clipped (count / %) | Stuck Frac | Gross Artifact (%) | 50 / 60 Hz Line Ratio |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    ch_map = qc_main.get("channels", {})
    for ch in POSTERIOR_LABELS:
        c = ch_map.get(ch, {})
        sp = spectral.get(ch, {})
        lines.append(
            f"| **{ch}** | `{c.get('verdict', 'N/A')}` | "
            f"{sp.get('n_windows_eo', 0)} / {sp.get('n_windows_ec', 0)} | "
            f"{_fmt_num(c.get('ptp_raw_uv'), '.1f')} | "
            f"{_fmt_num(c.get('rms_ac_1_40hz_uv'), '.2f')} | "
            f"{c.get('clipped_count', 0)} / {_fmt_num(c.get('clipped_pct'), '.3f')}% | "
            f"{_fmt_num(c.get('stuck_frac'), '.4f')} | "
            f"{_fmt_num(c.get('gross_artifact_window_pct'), '.1f')}% | "
            f"{_fmt_num(c.get('line_noise_ratio_50hz'), '.3f')} / {_fmt_num(c.get('line_noise_ratio_60hz'), '.3f')} |"
        )

    other_flags = [
        f"`{ch}={ch_map[ch].get('verdict')}`"
        for ch in ("Fz", "C3", "Cz", "C4", "Pz")
        if ch in ch_map and ch_map[ch].get("verdict") != "USABLE"
    ]
    if other_flags:
        lines.extend(["", f"- **Non-usable flags on `Fz..Pz`:** {', '.join(other_flags)}."])
    else:
        lines.extend(["", "- **Anterior/central channels (`Fz, C3, Cz, C4, Pz`):** All `USABLE`."])
    lines.append("")

    # ---- Finding 3 ----
    has_eo_ec_windows = any(
        (spectral.get(ch, {}).get("n_windows_eo", 0) > 0)
        or (spectral.get(ch, {}).get("n_windows_ec", 0) > 0)
        for ch in POSTERIOR_LABELS
    )
    has_protocol_slice = qc_prot.get("n_samples", 0) > 0

    if not has_eo_ec_windows and not has_protocol_slice:
        lines.extend(
            [
                "## 3. What happened to 8–12 Hz power when I closed my eyes?",
                "",
                "**No EO/EC cue events were present in this recording** (continuous free-run capture, "
                "e.g., recorded directly from the EEG viewer without protocol markers). "
                "Reporting overall continuous `lsl_oz.py`-comparable integrated 8–12 Hz power across all "
                "valid 2.0-s raw unfiltered windows (`500`-sample Hann, constant detrend, `HOP_SAMPLES = 63` [0.252 s]):",
                "",
                "| Channel | Valid Windows | Overall Mean 8–12 Hz (µV²) | Overall Median 8–12 Hz (µV²) | IQR [Q25, Q75] (µV²) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for ch in POSTERIOR_LABELS:
            sp = spectral.get(ch, {})
            iqr = sp.get("overall_iqr_uv2")
            iqr_str = (
                f"[{_fmt_num(iqr[0])}, {_fmt_num(iqr[1])}]"
                if isinstance(iqr, (list, tuple)) and len(iqr) == 2
                else "N/A"
            )
            lines.append(
                f"| **{ch}** | {sp.get('overall_n_windows', 0)} | "
                f"{_fmt_num(sp.get('overall_mean_uv2'))} | "
                f"{_fmt_num(sp.get('overall_median_uv2'))} | "
                f"{iqr_str} |"
            )
        lines.append("")
    else:
        raw_md_excl = metadata.get("acquisition_config", {}).get("exclude_transition_s")
        md_excl_s = float(DEFAULT_EXCLUDE_S if raw_md_excl is None else raw_md_excl)
        lines.extend(
            [
                "## 3. What happened to 8–12 Hz power when I closed my eyes?",
                "",
                "Exact `lsl_oz.py`-comparable integrated 8–12 Hz power on **raw unfiltered** EEG "
                "(2.0 s / 500-sample Hann window, constant detrend, one-sided PSD density, inclusive `8.0 <= f <= 12.0 Hz` Riemann sum `* df`, "
                f"`HOP_SAMPLES = 63` [0.252 s], {md_excl_s:g}-s post-transition excluded per block):",
                "",
                "| Channel | Mean EO -> EC (µV²) | Mean Change (% / dB / R) | Median EO -> EC (µV²) | Median Change (% / dB / R) | Block Means EO1 / EC1 / EO2 / EC2 (µV²) | Both Cycles EC > EO |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )

        divergence_chs: list[str] = []
        unbalanced_notes: list[str] = []
        for ch in POSTERIOR_LABELS:
            sp = spectral.get(ch, {})
            bm = sp.get("block_means_uv2") or {}
            if sp.get("mean_median_divergence_flag"):
                divergence_chs.append(ch)
            if sp.get("eo_blocks_unbalanced") or sp.get("ec_blocks_unbalanced"):
                unbalanced_notes.append(
                    f"`{ch}` equal-block-weighted mean EO={_fmt_num(sp.get('eo_equal_block_mean_uv2'))} / "
                    f"EC={_fmt_num(sp.get('ec_equal_block_mean_uv2'))} µV² "
                    f"({_fmt_signed(sp.get('pct_change_equal_block_mean'), '+.1f', '%')})"
                )

            lines.append(
                f"| **{ch}** | "
                f"{_fmt_num(sp.get('eo_mean_uv2'))} -> {_fmt_num(sp.get('ec_mean_uv2'))} | "
                f"{_fmt_signed(sp.get('pct_change_mean'), '+.1f', '%')} / "
                f"{_fmt_signed(sp.get('db_change_mean'), '+.2f', ' dB')} / "
                f"{_fmt_num(sp.get('ratio_mean'))}× | "
                f"{_fmt_num(sp.get('eo_median_uv2'))} -> {_fmt_num(sp.get('ec_median_uv2'))} | "
                f"{_fmt_signed(sp.get('pct_change_median'), '+.1f', '%')} / "
                f"{_fmt_signed(sp.get('db_change_median'), '+.2f', ' dB')} / "
                f"{_fmt_num(sp.get('ratio_median'))}× | "
                f"{_fmt_num(bm.get('EO1'))} / {_fmt_num(bm.get('EC1'))} / "
                f"{_fmt_num(bm.get('EO2'))} / {_fmt_num(bm.get('EC2'))} | "
                f"`{sp.get('consistent_both_cycles')}` |"
            )

        lines.append("")
        if unbalanced_notes:
            lines.append(
                "- **Unbalanced block window counts (equal-block-weighted averages):** "
                + "; ".join(unbalanced_notes)
                + "."
            )
        if divergence_chs:
            lines.append(
                f"- **Mean–median divergence flag (`> 50%` relative gap):** Triggered on `{', '.join(divergence_chs)}` "
                "(unfiltered EO/EC means may be skewed by transient eye-blink or motion bursts; inspect median values alongside means)."
            )

        # Compact sensitivity audit note for Oz (primary reference channel)
        oz_audit_parts: list[str] = []
        for k, label in (
            ("hop_25_10hz", "hop=25 (10 Hz)"),
            ("hop_62_0248s", "hop=62"),
            ("hop_250_50pct", "hop=250 (50%)"),
            ("hop_500_nonoverlap", "hop=500 (0%)"),
            ("trapezoid_8_12hz", "trapezoid"),
        ):
            oz_a = audit.get(k, {}).get("Oz", {})
            oz_audit_parts.append(
                f"{label}: R={_fmt_num(oz_a.get('ratio_mean'))}× ({_fmt_signed(oz_a.get('pct_change_mean'), '+.1f', '%')})"
            )
        lines.append(f"- **Sensitivity audit (`Oz` mean EC/EO, informational only):** {'; '.join(oz_audit_parts)}.")
    lines.append(
        "- **Scientific neutrality note:** Direct Mac Bluetooth acquisition quality (Finding 1), "
        "posterior electrode usability (Finding 2), and 8–12 Hz physiological EO/EC modulation (Finding 3) "
        "are evaluated independently. An absent, weak, inverted, or inconsistent EC vs EO change is a valid "
        "physiological observation rather than a Bluetooth acquisition failure; voluntary alpha regulation is "
        "scoped for a later experiment."
    )

    video_archive = metadata.get("video_archive")
    if isinstance(video_archive, Mapping):
        vid_notes: list[str] = []
        screen_info = video_archive.get("screen_mp4")
        if isinstance(screen_info, Mapping) and screen_info.get("enabled"):
            vid_notes.append(
                f"screen MP4 `{screen_info.get('path')}` (status=`{screen_info.get('status')}`, "
                f"size=`{screen_info.get('size_bytes', 0)}` B)"
            )
        replay_info = video_archive.get("replay_mp4")
        if isinstance(replay_info, Mapping):
            if replay_info.get("created"):
                vid_notes.append(
                    f"offline replay MP4 `{replay_info.get('path')}` "
                    f"({replay_info.get('width')}x{replay_info.get('height')} @ {replay_info.get('fps')} fps, "
                    f"{replay_info.get('frame_count')} frames, {replay_info.get('size_bytes')} B)"
                )
            elif replay_info.get("error"):
                vid_notes.append(f"offline replay MP4 failed (`{replay_info.get('error')}`)")
        if vid_notes:
            lines.append(f"- **Video archive:** {'; '.join(vid_notes)}.")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Run Directory Analyzer (Stage 4 & Stage 5 Handoff)
# ---------------------------------------------------------------------------

def _default_metadata(run_dir: Path, exclude_s: float) -> dict[str, Any]:
    """Synthesize standalone fallback metadata when no pre-existing metadata_qc.json exists."""
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
    default_channels = [
        {
            "index": i,
            "device_name": f"EEG {i + 1}",
            "label": lbl,
            "unit": "uV",
            "range": [DEFAULT_ADC_RANGE_UV[0], DEFAULT_ADC_RANGE_UV[1]],
            "enabled": True,
        }
        for i, lbl in enumerate(EEG_LABELS)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "run_info": {
            "run_id": run_dir.name,
            "run_dir": str(run_dir.resolve()),
            "created_utc": now_utc,
            "argv": list(sys.argv),
            "relaunch_script": str((run_dir / "relaunch_command.sh").resolve()),
        },
        "environment": {
            "os": platform.system(),
            "macos_version": platform.mac_ver()[0] or platform.release(),
            "arch": platform.machine(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "gpype_version": None,
            "gpype_api_version": None,
            "gtec_unicorn_version": None,
            "native_api_version": None,
            "deployment_report": {},
            "qt_plugin_path": os.environ.get("QT_PLUGIN_PATH"),
        },
        "device": {
            "source_type": "gp.HybridBlack",
            "local_mac_bluetooth": False,
            "serial_number": "UNKNOWN",
            "firmware_version": None,
            "device_version": None,
            "pcb_version": [],
            "enclosure_version": [],
            "sampling_rate_hz": int(FS_HZ),
            "eeg_channel_count": len(EEG_LABELS),
            "adc_range_from_device": False,
            "bluetooth_adapter": None,
            "montage_provenance": (
                "Unicorn Hybrid Black standard 8-ch cap montage (Fz,C3,Cz,C4,Pz,PO7,Oz,PO8); "
                "firmware reports generic EEG 1..EEG 8; Oz=idx 6 matches lsl_oz.py OZ_INDEX=6"
            ),
            "channels": default_channels,
        },
        "acquisition_config": {
            "frame_size": 10,
            "window_s": 10,
            "amplitude_limit_uv": 50.0,
            "display_bandpass_hz": [1.0, 30.0],
            "display_notch": "60",
            "test_signal": False,
            "enable_oscar": False,
            "event_margin_ms": 0.0,
            "countdown_s": 5.0,
            "block_duration_s": DEFAULT_BLOCK_DURATION_S,
            "exclude_transition_s": float(exclude_s),
        },
        "stage_status": {
            "last_successful_stage": "Stage 4",
            "failed_stage": None,
            "error_type": None,
            "error_message": None,
            "protocol_completed": False,
        },
    }


def _extract_adc_ranges_from_metadata(
    metadata: Mapping[str, Any],
) -> dict[str, tuple[float, float]]:
    ranges: dict[str, tuple[float, float]] = {lbl: DEFAULT_ADC_RANGE_UV for lbl in EEG_LABELS}
    dev = metadata.get("device") or {}
    channels = dev.get("channels") or []
    for entry in channels:
        if not isinstance(entry, Mapping):
            continue
        rng = entry.get("range")
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            continue
        lo, hi = float(rng[0]), float(rng[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            continue
        lbl = entry.get("label")
        idx = entry.get("index")
        if lbl in ranges:
            ranges[lbl] = (lo, hi)
        elif isinstance(idx, int) and 0 <= idx < len(EEG_LABELS):
            ranges[EEG_LABELS[idx]] = (lo, hi)
    return ranges


def analyze_run_dir(
    run_dir: Path,
    exclude_s: float = DEFAULT_EXCLUDE_S,
    render_mp4: bool = False,
    mp4_fps: int = REPLAY_DEFAULT_FPS,
) -> dict[str, Any]:
    """Analyze a recorded run directory and write metadata_qc.json, figure PNG,
    summary_findings.md, and optional raw_trace_replay.mp4.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if not (0.0 <= exclude_s < 13.0):
        raise ValueError(f"exclude_s must satisfy 0.0 <= exclude_s < 13.0, got {exclude_s}")
    if render_mp4 and not (5 <= int(mp4_fps) <= 60):
        raise ValueError(f"mp4_fps must satisfy 5 <= mp4_fps <= 60, got {mp4_fps}")

    meta_path = run_dir / "metadata_qc.json"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            metadata: dict[str, Any] = json.load(f)
    else:
        metadata = _default_metadata(run_dir, exclude_s=exclude_s)

    metadata.setdefault("schema_version", SCHEMA_VERSION)
    metadata.setdefault("run_info", _default_metadata(run_dir, exclude_s)["run_info"])
    metadata.setdefault("environment", _default_metadata(run_dir, exclude_s)["environment"])
    metadata.setdefault("device", _default_metadata(run_dir, exclude_s)["device"])
    metadata.setdefault(
        "acquisition_config", _default_metadata(run_dir, exclude_s)["acquisition_config"]
    )
    metadata.setdefault("stage_status", _default_metadata(run_dir, exclude_s)["stage_status"])
    metadata["acquisition_config"]["exclude_transition_s"] = float(exclude_s)

    fs = float(metadata.get("device", {}).get("sampling_rate_hz") or FS_HZ)
    block_duration_s = float(
        metadata.get("acquisition_config", {}).get("block_duration_s")
        or DEFAULT_BLOCK_DURATION_S
    )
    adc_ranges = _extract_adc_ranges_from_metadata(metadata)

    # 1. Load raw unfiltered CSV
    raw_df = load_raw_eeg_csv(run_dir / "raw_eeg.csv")
    n_total = len(raw_df["sample_index"])

    # 2. Reconstruct strictly monotonic sample clock & align events.csv
    reconstructed_mono, reconstructed_rate, slope, intercept = (
        reconstruct_monotonic_sample_clock(raw_df, fs=fs)
    )
    events, event_alignment = load_and_align_events(
        run_dir / "events.csv",
        raw_df=raw_df,
        reconstructed_mono_s=reconstructed_mono,
        clock_slope=slope,
        clock_intercept=intercept,
        reconstructed_rate_hz=reconstructed_rate,
    )
    blocks, protocol_bounds, protocol_completed, protocol_aborted = build_protocol_blocks(
        events,
        n_samples=n_total,
        exclude_s=exclude_s,
        block_duration_s=block_duration_s,
        fs=fs,
    )

    eo_slices = [(b.s_excluded_end, b.s_end) for b in blocks if b.condition == "EO"]
    ec_slices = [(b.s_excluded_end, b.s_end) for b in blocks if b.condition == "EC"]

    # 3. Spectral analysis on raw unfiltered PO7, Oz, PO8 + 5-variant sensitivity audit
    spectral_posterior, sensitivity_audit, psd_curves_by_ch = (
        compute_posterior_spectral_and_audit(raw_df, blocks, fs=fs)
    )

    # Minimum EO/EC and per-block window counts across posterior channels
    min_n_win_eo = (
        min(spectral_posterior[ch]["n_windows_eo"] for ch in POSTERIOR_LABELS)
        if blocks
        else None
    )
    min_n_win_ec = (
        min(spectral_posterior[ch]["n_windows_ec"] for ch in POSTERIOR_LABELS)
        if blocks
        else None
    )
    mains_notch = str(metadata.get("acquisition_config", {}).get("display_notch") or "both")
    sos_block_qc = signal.butter(4, [1.0, 40.0], btype="bandpass", fs=fs, output="sos")
    val_full_mask = np.asarray(raw_df["validation"], dtype=np.float64) == 1.0
    cnt_full_arr = np.asarray(raw_df["counter"], dtype=np.float64)
    block_posterior_qc_ok = True
    worst_block_verdict_by_ch: dict[str, str] = {}
    if len(blocks) == len(ORDERED_BLOCKS):
        for blk in blocks:
            b_s = max(0, min(int(blk.s_excluded_end), len(val_full_mask)))
            b_e = max(b_s, min(int(blk.s_end), len(val_full_mask)))
            if b_e - b_s < WIN_SAMPLES:
                block_posterior_qc_ok = False
                break
            for ch in POSTERIOR_LABELS:
                ch_full = _extract_channel_array(raw_df, ch)
                if ch_full is None:
                    block_posterior_qc_ok = False
                    worst_block_verdict_by_ch.setdefault(ch, "INSUFFICIENT_DATA")
                    continue
                b_qc = _compute_channel_qc(
                    ch_full[b_s:b_e],
                    val_full_mask[b_s:b_e],
                    _resolve_channel_adc_range(ch, POSTERIOR_INDICES[ch], adc_ranges),
                    sos_block_qc,
                    fs=fs,
                    counter=cnt_full_arr[b_s:b_e],
                    mains_notch=mains_notch,
                )
                if b_qc["verdict"] != "USABLE":
                    block_posterior_qc_ok = False
                    worst_block_verdict_by_ch.setdefault(ch, str(b_qc["verdict"]))
    else:
        block_posterior_qc_ok = False

    every_scheduled_block_has_windows = bool(
        len(blocks) == len(ORDERED_BLOCKS)
        and all(
            int(spectral_posterior[ch]["n_windows_by_block"].get(lbl, 0)) >= 1
            for ch in POSTERIOR_LABELS
            for lbl in ORDERED_BLOCKS
        )
    )
    protocol_completed = bool(protocol_completed and every_scheduled_block_has_windows)

    # 4. Quantitative QC (full recording + protocol slice)
    qc_full_prelim = compute_stream_qc(
        raw_df,
        adc_ranges=adc_ranges,
        eo_slices=eo_slices,
        ec_slices=ec_slices,
        is_protocol_slice=False,
        mains_notch=mains_notch,
        fs=fs,
    )
    overall_invalid_pct = qc_full_prelim["invalid_pct"]

    if protocol_bounds is not None and protocol_bounds[1] > protocol_bounds[0]:
        qc_protocol = compute_stream_qc(
            raw_df,
            adc_ranges=adc_ranges,
            slice_bounds=protocol_bounds,
            eo_slices=eo_slices,
            ec_slices=ec_slices,
            n_windows_eo=min_n_win_eo,
            n_windows_ec=min_n_win_ec,
            overall_invalid_pct=overall_invalid_pct,
            is_protocol_slice=True,
            mains_notch=mains_notch,
            fs=fs,
        )
        # Re-evaluate qc_full invalid verdict with protocol context per total partition rule
        qc_full = compute_stream_qc(
            raw_df,
            adc_ranges=adc_ranges,
            eo_slices=eo_slices,
            ec_slices=ec_slices,
            n_windows_eo=min_n_win_eo,
            n_windows_ec=min_n_win_ec,
            overall_invalid_pct=overall_invalid_pct,
            protocol_invalid_pct=qc_protocol["invalid_pct"],
            is_protocol_slice=False,
            mains_notch=mains_notch,
            fs=fs,
        )
    else:
        qc_full = qc_full_prelim
        has_protocol_events = any(
            (ev.block_index is None or ev.block_index != 0)
            and (ev.phase in PHASE_TO_BLOCK or ev.phase in ("PROTOCOL_END", "PROTOCOL_ABORTED"))
            for ev in events
        )
        qc_protocol = compute_stream_qc(
            raw_df,
            adc_ranges=adc_ranges,
            slice_bounds=(0, 0),
            eo_slices=[],
            ec_slices=[],
            n_windows_eo=0 if has_protocol_events else None,
            n_windows_ec=0 if has_protocol_events else None,
            overall_invalid_pct=overall_invalid_pct,
            is_protocol_slice=True,
            mains_notch=mains_notch,
            fs=fs,
        )

    # 5. Live 10 Hz alpha exact 25-sample spacing verification
    live_alpha_verif = verify_live_alpha_csv(run_dir / "live_alpha_10hz.csv")

    # 6. Verdicts (separate capture provenance from signal transport QC; neutral wrt alpha change)
    qc_for_verdict = qc_protocol if qc_protocol.get("n_samples", 0) > 0 else qc_full
    stage_status_meta = metadata.get("stage_status") or {}
    existing_failed_stage = stage_status_meta.get("failed_stage")
    existing_error_type = stage_status_meta.get("error_type")
    hardware_stage_failed = (
        existing_failed_stage is not None
        and existing_error_type != "ProtocolAborted"
    )
    stream_qc_ok = (
        not hardware_stage_failed
        and qc_full.get("n_samples", 0) > 0
        and qc_for_verdict.get("rate_verdict") != "FAIL"
        and qc_for_verdict.get("counter_verdict") != "FAIL"
        and qc_for_verdict.get("invalid_verdict") != "FAIL"
    )
    run_info_meta = metadata.get("run_info") or {}
    dev_meta = metadata.get("device") or {}
    acq_meta = metadata.get("acquisition_config") or {}
    env_meta = metadata.get("environment") or {}
    is_replay_import = bool(run_info_meta.get("is_replay_import"))
    local_mac_bt = dev_meta.get("local_mac_bluetooth") is True
    env_os_tokens = [
        str(env_meta.get(k) or "").strip().lower()
        for k in ("os", "platform", "system", "sys_platform")
        if str(env_meta.get(k) or "").strip()
    ]
    env_declares_non_mac = any(
        not (tok.startswith("darwin") or "macos" in tok or tok.startswith("mac"))
        for tok in env_os_tokens
    )
    raw_src_mode = (
        metadata.get("source_mode")
        or run_info_meta.get("source_mode")
        or dev_meta.get("original_source_mode")
    )
    eff_source_mode = (
        str(raw_src_mode)
        if raw_src_mode
        else ("live_bluetooth" if local_mac_bt else "unknown")
    )
    is_direct_mac_provenance = bool(
        local_mac_bt
        and not env_declares_non_mac
        and not is_replay_import
        and eff_source_mode == "live_bluetooth"
        and not bool(acq_meta.get("test_signal"))
    )
    direct_acq_ok = bool(is_direct_mac_provenance and stream_qc_ok)
    capture_provenance = (
        "direct_mac_bluetooth"
        if is_direct_mac_provenance
        else (
            "archived_live_bluetooth_import"
            if (is_replay_import and eff_source_mode == "live_bluetooth")
            else (
                "direct_non_mac_bluetooth"
                if (
                    env_declares_non_mac
                    and not is_replay_import
                    and eff_source_mode == "live_bluetooth"
                    and not bool(acq_meta.get("test_signal"))
                )
                else "non_direct_or_synthetic"
            )
        )
    )
    posterior_usable = {
        ch: (
            worst_block_verdict_by_ch[ch]
            if qc_for_verdict["channels"][ch]["verdict"] == "USABLE" and ch in worst_block_verdict_by_ch
            else qc_for_verdict["channels"][ch]["verdict"]
        )
        for ch in POSTERIOR_LABELS
    }
    verdicts = {
        "direct_mac_acquisition": "PASS" if direct_acq_ok else "FAIL",
        "capture_provenance": capture_provenance,
        "stream_signal_qc": "PASS" if stream_qc_ok else "FAIL",
        "posterior_channels_usable": posterior_usable,
        "overall_hardware_check_ready": bool(
            direct_acq_ok
            and block_posterior_qc_ok
            and all(v == "USABLE" for v in posterior_usable.values())
            and protocol_completed
        ),
    }

    # Update stage_status cleanly without overwriting an earlier hardware failure
    metadata["stage_status"]["protocol_completed"] = bool(protocol_completed)
    if protocol_aborted and metadata["stage_status"].get("failed_stage") is None:
        metadata["stage_status"]["last_successful_stage"] = "Stage 4"
        metadata["stage_status"]["failed_stage"] = "Stage 3"
        metadata["stage_status"]["error_type"] = "ProtocolAborted"
        metadata["stage_status"]["error_message"] = (
            "PROTOCOL_ABORTED recorded in events.csv before 60-s protocol completion."
        )
    elif metadata["stage_status"].get("failed_stage") is None:
        metadata["stage_status"]["last_successful_stage"] = "Stage 5"

    metadata["event_alignment"] = event_alignment
    metadata["qc_full"] = qc_full
    metadata["qc_protocol"] = qc_protocol
    metadata["live_alpha_10hz_verification"] = live_alpha_verif
    metadata["spectral_posterior"] = spectral_posterior
    metadata["sensitivity_audit"] = sensitivity_audit
    metadata["verdicts"] = verdicts

    # 7. Generate single two-panel 300-DPI figure
    serial = str(metadata.get("device", {}).get("serial_number") or "UNKNOWN")
    run_ts = str(metadata.get("run_info", {}).get("run_id") or run_dir.name)
    generate_posterior_figure(
        out_path=run_dir / "posterior_eo_ec_figure.png",
        raw_df=raw_df,
        blocks=blocks,
        protocol_bounds=protocol_bounds,
        spectral_posterior=spectral_posterior,
        psd_curves_by_ch=psd_curves_by_ch,
        qc_full=qc_full,
        qc_protocol=qc_protocol if qc_protocol.get("n_samples", 0) > 0 else None,
        serial=serial,
        run_timestamp=run_ts,
        exclude_s=exclude_s,
        fs=fs,
    )

    # 8. Optional offline raw-trace + 10 Hz alpha replay MP4 (preserving any existing screen_mp4 metadata)
    if render_mp4:
        # Flush current metadata first so replay renderer sees updated exclude_transition_s / device fields
        atomic_write_json(meta_path, metadata)
        replay_info = render_raw_trace_replay_mp4(
            run_dir,
            fps=int(mp4_fps),
            window_s=float(
                metadata.get("acquisition_config", {}).get("window_s")
                or REPLAY_DEFAULT_WINDOW_S
            ),
        )
        existing_video = metadata.get("video_archive")
        if not isinstance(existing_video, dict):
            existing_video = {}
        existing_video["replay_mp4"] = replay_info
        metadata["video_archive"] = existing_video

    # 9. Write authoritative RFC-8259 metadata_qc.json & summary_findings.md
    sanitized_metadata = atomic_write_json(meta_path, metadata)
    summary_md = generate_summary_findings_md(sanitized_metadata)
    atomic_write_text(run_dir / "summary_findings.md", summary_md)
    return sanitized_metadata


# Alias matching recorder-dev handoff convention
analyze_run = analyze_run_dir


def analyze_gteg_file(
    gteg_path: Path | str,
    out_dir: Path | None = None,
    *,
    exclude_s: float = DEFAULT_EXCLUDE_S,
    render_mp4: bool = False,
    mp4_fps: int = REPLAY_DEFAULT_FPS,
) -> dict[str, Any]:
    """Import a `.gteg` v1.0 archive (including recordings from ChatGPT's
    ``eeg_recording.RawRecorder`` with ``events=[]``) into a run directory and
    execute the full offline QC, spectral analysis, figure, optional MP4 replay,
    and summary report pipeline.
    """
    src_gteg = Path(gteg_path).expanduser().resolve()
    if not src_gteg.is_file():
        raise FileNotFoundError(f".gteg file does not exist: {src_gteg}")
    if src_gteg.suffix.lower() != ".gteg":
        raise ValueError(f"Expected a .gteg archive path, got: {src_gteg}")

    target_dir = (
        Path(out_dir).expanduser().resolve()
        if out_dir is not None
        else (src_gteg.parent / f"{src_gteg.stem}_analysis")
    )

    try:
        import gteg_format
    except ImportError:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import gteg_format

    gteg_format.import_gteg_to_run_dir(src_gteg, target_dir, verify_checksums=True)
    return analyze_run_dir(
        target_dir,
        exclude_s=exclude_s,
        render_mp4=render_mp4,
        mp4_fps=mp4_fps,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint (process_plan.md §3.5.2)
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run offline QC, lsl_oz.py-comparable posterior spectral analysis, "
            "2-panel 300-DPI figure generation, optional MP4 trace replay, "
            "and 3-finding summary for a Unicorn run directory or .gteg archive."
        )
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Existing run directory containing raw_eeg.csv (and optional events.csv / live_alpha_10hz.csv / metadata_qc.json).",
    )
    src_group.add_argument(
        "--gteg",
        type=Path,
        default=None,
        help="Path to a .gteg v1.0 archive (e.g., recorded by gtec-Unicorn Studio / RawRecorder or exported from a run directory).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output analysis directory when using --gteg (default: <gteg_dir>/<stem>_analysis).",
    )
    parser.add_argument(
        "--exclude-s",
        type=float,
        default=DEFAULT_EXCLUDE_S,
        help="Post-transition exclusion duration in seconds (0.0 <= exclude-s < 13.0; default: 2.0).",
    )
    parser.add_argument(
        "--render-mp4",
        action="store_true",
        default=False,
        help="Render deterministic 1280x720 raw-trace + 10 Hz alpha replay MP4 (<run_dir>/raw_trace_replay.mp4).",
    )
    parser.add_argument(
        "--mp4-fps",
        type=int,
        default=REPLAY_DEFAULT_FPS,
        help="Frame rate for --render-mp4 replay video (5..60; default: 20).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if not math.isfinite(args.exclude_s) or not (0.0 <= args.exclude_s < 13.0):
        parser.error("--exclude-s must satisfy 0.0 <= exclude-s < 13.0")
    if not (5 <= args.mp4_fps <= 60):
        parser.error("--mp4-fps must satisfy 5 <= mp4-fps <= 60")

    if args.run_dir is not None:
        if args.out_dir is not None:
            parser.error("--out-dir is only valid when analyzing a --gteg archive")
        run_dir: Path = args.run_dir
        if not run_dir.exists() or not run_dir.is_dir():
            parser.error(f"--run-dir does not exist or is not a directory: {run_dir}")
        report_dir = run_dir
        err_hint = (
            f"Verify {run_dir / 'raw_eeg.csv'} is intact and non-corrupted, "
            "then re-run analyze_unicorn_check.py."
        )
    else:
        assert args.gteg is not None
        gteg_path: Path = args.gteg
        if not gteg_path.exists() or not gteg_path.is_file():
            parser.error(f"--gteg does not exist or is not a file: {gteg_path}")
        if gteg_path.suffix.lower() != ".gteg":
            parser.error(f"--gteg must end with .gteg: {gteg_path}")
        report_dir = (
            args.out_dir.expanduser()
            if args.out_dir is not None
            else (gteg_path.parent / f"{gteg_path.stem}_analysis")
        )
        err_hint = (
            f"Verify {gteg_path} is a valid SHA-256-intact .gteg v1.0 archive, "
            "then re-run analyze_unicorn_check.py."
        )

    try:
        if args.run_dir is not None:
            result = analyze_run_dir(
                args.run_dir,
                exclude_s=args.exclude_s,
                render_mp4=args.render_mp4,
                mp4_fps=args.mp4_fps,
            )
        else:
            result = analyze_gteg_file(
                args.gteg,
                out_dir=args.out_dir,
                exclude_s=args.exclude_s,
                render_mp4=args.render_mp4,
                mp4_fps=args.mp4_fps,
            )
    except KeyboardInterrupt:
        print("Interrupted cleanly via SIGINT.", file=sys.stderr)
        return 130
    except Exception as exc:
        report = format_failure_report(
            last_successful_stage="Stage 3",
            failed_stage="Stage 4",
            error_type=type(exc).__name__,
            error_message=str(exc),
            next_action=err_hint,
        )
        print(report, file=sys.stderr)
        try:
            atomic_write_text(report_dir / "summary_findings.md", report)
        except OSError:
            pass
        return 1

    out_dir_resolved = Path(result.get("run_info", {}).get("run_dir") or report_dir)
    verdicts = result.get("verdicts", {})
    replay_info = (result.get("video_archive") or {}).get("replay_mp4")
    replay_line = ""
    if isinstance(replay_info, Mapping):
        if replay_info.get("created"):
            replay_line = f"\n  Replay MP4             : {replay_info.get('path')} ({replay_info.get('size_bytes')} B)"
        else:
            replay_line = f"\n  Replay MP4 (FAILED)    : {replay_info.get('error')}"
    print(
        f"Analysis complete: {out_dir_resolved}\n"
        f"  Direct Mac Acquisition : {verdicts.get('direct_mac_acquisition')}\n"
        f"  Posterior Channels QC  : {verdicts.get('posterior_channels_usable')}\n"
        f"  Figure                 : {out_dir_resolved / 'posterior_eo_ec_figure.png'}\n"
        f"  Metadata QC JSON       : {out_dir_resolved / 'metadata_qc.json'}\n"
        f"  Summary Findings       : {out_dir_resolved / 'summary_findings.md'}"
        f"{replay_line}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
