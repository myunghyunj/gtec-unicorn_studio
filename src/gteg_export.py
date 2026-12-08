#!/usr/bin/env python3
"""BDF+ (24-bit) and EDF+ (16-bit) exporter, reader, sidecar writer, and multi-format
session loader for `.gteg` v1.0 Unicorn Hybrid Black recordings.

Key Contracts:
- Pure Python + NumPy implementation (zero mandatory C extensions or external EDF wheels),
  compatible out of the box with MNE-Python (`mne.io.read_raw_bdf` / `read_raw_edf`),
  EEGLAB, and EDFbrowser across macOS and Windows (Python 3.10-3.14).
- `.gteg` remains the lossless archive source of truth; export is strictly one-way and
  never modifies the source `.gteg` file.
- BDF+ maps each EEG channel's full-scale Unicorn ADS1299 input range (default +-750,000 uV)
  to 24-bit signed integers (`[-8388607, 8388607]` when symmetric, ~0.089407 uV/LSB) with
  round-to-nearest quantization so every sample reads back within half a digital step.
- EDF+ removes each EEG channel's mean valid DC offset, maps `[-3276.8, 3276.7]` uV onto
  `[-32768, 32767]` (exact 0.1 uV/step, 0 -> 0.0 uV), and explicitly counts and reports
  all clipped samples (never clipping silently).
- Hardware `uint32` sample counters are kept out of signal channels; counter jumps insert
  baseline-filled samples in continuous `BDF+C`/`EDF+C` records with explicit `gap` TAL
  annotations (`+<onset>\\x15<duration>\\x14gap\\x14\\x00`), while `validation != 1` spans
  produce `dropout` TAL annotations and partial final records are padded and marked with
  an `end_of_data` TAL annotation so zero samples are dropped.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unicodedata
from typing import Any
import zipfile

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from eeg_updates import installed_version  # noqa: E402
from gteg_format import (  # noqa: E402
    CHANNEL_NAMES,
    DEFAULT_ADC_RANGE_UV,
    DEFAULT_SAMPLE_RATE_HZ,
    GtegSession,
    MONTAGE_EEG,
    read_gteg,
    sanitize_for_json,
)

__all__ = [
    "BDF_ANNOTATIONS_LABEL",
    "EDF_ANNOTATIONS_LABEL",
    "SUPPORTED_EXPORT_FORMATS",
    "SUPPORTED_IMPORT_EXTENSIONS",
    "SUPPORTED_RECORD_EXTENSIONS",
    "BdfEdfAnnotation",
    "BdfEdfData",
    "BdfEdfSignalHeader",
    "ExportResult",
    "export_gteg",
    "export_session",
    "load_any_recording_session",
    "main",
    "read_bdf_edf",
    "read_bdf_edf_as_session",
    "read_csv_as_session",
    "sanitize_header_ascii",
    "sidecar_path_for",
    "validate_bdf_edf_compliance",
]

SUPPORTED_EXPORT_FORMATS: tuple[str, str] = ("bdf", "edf")
SUPPORTED_CHANNEL_MODES: tuple[str, str] = ("all", "eeg")
SUPPORTED_RECORD_EXTENSIONS: tuple[str, ...] = (".bdf", ".edf", ".gteg")
SUPPORTED_IMPORT_EXTENSIONS: tuple[str, ...] = (".gteg", ".bdf", ".edf", ".csv")

BDF_ANNOTATIONS_LABEL: str = "BDF Annotations"
EDF_ANNOTATIONS_LABEL: str = "EDF Annotations"

EDF_EEG_PHYS_MIN_UV: float = -3276.8
EDF_EEG_PHYS_MAX_UV: float = 3276.7
EDF_DIG_MIN: int = -32768
EDF_DIG_MAX: int = 32767

BDF_DIG_MIN_FULL: int = -8388608
BDF_DIG_MAX_FULL: int = 8388607
BDF_DIG_MIN_SYM: int = -8388607
BDF_DIG_MAX_SYM: int = 8388607

ACCEL_RANGE_G: tuple[float, float] = (-16.0, 16.0)
GYRO_RANGE_DPS: tuple[float, float] = (-2000.0, 2000.0)
BATTERY_RANGE_PCT: tuple[float, float] = (-1.0, 100.0)

# Bound filled counter-gap expansion to 1 hour at sample rate (prevents multi-GB allocation on corrupt counters)
MAX_GAP_FILL_SECONDS: float = 3600.0

_MONTH_ABBR: tuple[str, ...] = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)
_MONTH_TO_NUM: dict[str, int] = {m: idx + 1 for idx, m in enumerate(_MONTH_ABBR)}

_EEG_LABEL_LOOKUP: dict[str, int] = {}
for _idx, _ch in enumerate(MONTAGE_EEG):
    _low = _ch.lower()
    _EEG_LABEL_LOOKUP[_low] = _idx
    _EEG_LABEL_LOOKUP[f"eeg {_low}"] = _idx
    _EEG_LABEL_LOOKUP[f"eeg_{_low}"] = _idx
    _EEG_LABEL_LOOKUP[f"eeg-{_low}"] = _idx
    _EEG_LABEL_LOOKUP[f"{_low}_uv"] = _idx
    _EEG_LABEL_LOOKUP[f"eeg {_idx + 1}"] = _idx
    _EEG_LABEL_LOOKUP[f"eeg{_idx + 1}"] = _idx

_TELEMETRY_LABEL_LOOKUP: dict[str, int] = {
    "accel x": 0, "accel_x": 0, "accel_x_g": 0, "acc x": 0, "acc_x": 0, "accelerometer x": 0,
    "accel y": 1, "accel_y": 1, "accel_y_g": 1, "acc y": 1, "acc_y": 1, "accelerometer y": 1,
    "accel z": 2, "accel_z": 2, "accel_z_g": 2, "acc z": 2, "acc_z": 2, "accelerometer z": 2,
    "gyro x": 3, "gyro_x": 3, "gyro_x_dps": 3, "gyr x": 3, "gyr_x": 3, "gyroscope x": 3,
    "gyro y": 4, "gyro_y": 4, "gyro_y_dps": 4, "gyr y": 4, "gyr_y": 4, "gyroscope y": 4,
    "gyro z": 5, "gyro_z": 5, "gyro_z_dps": 5, "gyr z": 5, "gyr_z": 5, "gyroscope z": 5,
    "battery": 6, "battery_pct": 6, "battery level": 6, "battery_level": 6, "batt": 6,
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BdfEdfAnnotation:
    onset_s: float
    duration_s: float
    description: str


@dataclass(frozen=True)
class BdfEdfSignalHeader:
    label: str
    transducer: str
    physical_dimension: str
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    prefiltering: str
    samples_per_record: int
    reserved: str

    @property
    def is_annotation(self) -> bool:
        return self.label in (BDF_ANNOTATIONS_LABEL, EDF_ANNOTATIONS_LABEL)

    @property
    def gain(self) -> float:
        denom = self.digital_max - self.digital_min
        return (self.physical_max - self.physical_min) / float(denom) if denom != 0 else 1.0

    @property
    def offset(self) -> float:
        return self.physical_max - self.gain * float(self.digital_max)


@dataclass
class BdfEdfData:
    format: str  # "bdf" | "edf"
    reserved: str
    patient_id: str
    recording_id: str
    startdate_raw: str
    starttime_raw: str
    start_datetime_utc: dt.datetime
    subsecond_offset_s: float
    header_bytes: int
    num_data_records: int
    record_duration_s: float
    signal_headers: tuple[BdfEdfSignalHeader, ...]
    signals: dict[str, np.ndarray]
    digital_signals: dict[str, np.ndarray]
    annotations: tuple[BdfEdfAnnotation, ...]


@dataclass(frozen=True)
class ExportResult:
    output_path: Path
    sidecar_path: Path
    format: str
    channels_mode: str
    channel_labels: tuple[str, ...]
    sample_rate_hz: float
    source_samples: int
    exported_samples: int
    padded_samples: int
    num_data_records: int
    total_clipped_samples: int
    clipped_by_channel: dict[str, int]
    gaps: list[dict[str, Any]]
    sidecar: dict[str, Any]


# ---------------------------------------------------------------------------
# Header Hygiene & Formatting Helpers
# ---------------------------------------------------------------------------


def sidecar_path_for(output_path: Path | str) -> Path:
    """Return `<stem>.export.json` alongside `<stem>.bdf` or `<stem>.edf`."""
    p = Path(output_path)
    return p.with_name(f"{p.stem}.export.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes | memoryview) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    clean = sanitize_for_json(dict(data))
    raw = (json.dumps(clean, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def sanitize_header_ascii(text: Any, *, replace_spaces_with_underscore: bool = False) -> str:
    """Convert arbitrary text to printable 7-bit EDF/BDF header ASCII (`0x20..0x7E`)."""
    raw = str(text or "")
    # Common scientific typography replacements before NFKD decomposition
    raw = (
        raw.replace("\u00b5", "u")
        .replace("\u03bc", "u")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    norm = unicodedata.normalize("NFKD", raw)
    out_chars: list[str] = []
    for ch in norm:
        if unicodedata.combining(ch):
            continue
        code = ord(ch)
        if ch in ("\r", "\n", "\t"):
            out_chars.append("_" if replace_spaces_with_underscore else " ")
        elif 32 <= code <= 126:
            if ch == " " and replace_spaces_with_underscore:
                out_chars.append("_")
            else:
                out_chars.append(ch)
        else:
            out_chars.append("_")
    cleaned = "".join(out_chars).strip()
    if replace_spaces_with_underscore:
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    else:
        cleaned = re.sub(r" +", " ", cleaned)
    return cleaned


def _pad_ascii_field(value: str, width: int, *, field_name: str) -> bytes:
    """Encode a fixed-width left-justified printable-ASCII EDF/BDF header field."""
    for ch in value:
        code = ord(ch)
        if not (32 <= code <= 126):
            raise ValueError(
                f"Header field {field_name!r} contains non-printable/non-ASCII char {ch!r}"
            )
    if len(value) > width:
        raise ValueError(
            f"Header field {field_name!r} length {len(value)} exceeds {width} bytes: {value!r}"
        )
    return value.ljust(width, " ").encode("ascii")


def _fmt_edf_number_8(value: float | int, *, field_name: str) -> tuple[str, float]:
    """Format an integer or float to fit an 8-byte EDF/BDF numeric field and return `(str, parsed_float)`."""
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"Header numeric field {field_name!r} must be finite, got {value!r}")
    if isinstance(value, (int, np.integer)):
        s_int = str(int(value))
        if len(s_int) > 8:
            raise ValueError(f"Integer {value} exceeds 8-byte EDF/BDF field {field_name!r}")
        return s_int, float(int(value))

    fval = float(value)
    if fval == 0.0:
        return "0", 0.0
    if fval.is_integer():
        s_int = str(int(fval))
        if len(s_int) <= 8:
            return s_int, float(int(fval))

    for decimals in range(7, -1, -1):
        cand = f"{fval:.{decimals}f}"
        if "." in cand:
            cand = cand.rstrip("0").rstrip(".")
        if cand in ("-0", ""):
            cand = "0"
        if len(cand) <= 8:
            return cand, float(cand)
    raise ValueError(f"Numeric value {value!r} cannot fit in 8-byte EDF/BDF field {field_name!r}")


def _format_patient_field(patient: str | None, *, strict_ascii: bool = False) -> str:
    """Format the 80-byte EDF+/BDF+ local patient identification field (`X X X X` default)."""
    if patient is None or not str(patient).strip():
        return "X X X X"
    raw = str(patient).strip()
    if strict_ascii and any(not (32 <= ord(c) <= 126) for c in raw):
        raise ValueError("Patient header field contains non-ASCII or control characters.")
    clean = sanitize_header_ascii(raw)
    if not clean:
        return "X X X X"
    tokens = clean.split(" ")
    if len(tokens) >= 4 and tokens[1].upper() in ("M", "F", "X"):
        tokens[1] = tokens[1].upper()
        result = " ".join(tokens)
    else:
        # Wrap free-form subject identifier as EDF+ patient code subfield: `<code_no_spaces> X X X`
        code = sanitize_header_ascii(clean, replace_spaces_with_underscore=True) or "X"
        result = f"{code[:68]} X X X"
    return result[:80].rstrip() or "X X X X"


def _parse_start_datetime_utc(manifest: Mapping[str, Any]) -> dt.datetime:
    for key in ("start_wall_utc_iso", "created_utc_iso"):
        raw = manifest.get(key)
        if isinstance(raw, str) and raw.strip():
            s = raw.strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            try:
                parsed = dt.datetime.fromisoformat(s)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=dt.timezone.utc)
                return parsed.astimezone(dt.timezone.utc)
            except ValueError:
                continue
    return dt.datetime(1985, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)


def _format_recording_id_field(
    header_dt: dt.datetime,
    manifest: Mapping[str, Any],
) -> str:
    """Build strict EDF+/BDF+ 80-byte local recording identification (`Startdate dd-MMM-yyyy ...`)."""
    date_part = f"{header_dt.day:02d}-{_MONTH_ABBR[header_dt.month - 1]}-{header_dt.year:04d}"
    dev = manifest.get("device") if isinstance(manifest.get("device"), Mapping) else {}
    serial_raw = dev.get("serial") if isinstance(dev, Mapping) else None
    model_raw = (dev.get("model") or dev.get("device_version") or "Unicorn_Hybrid_Black") if isinstance(dev, Mapping) else "Unicorn_Hybrid_Black"
    equip_parts = [sanitize_header_ascii(model_raw, replace_spaces_with_underscore=True) or "Unicorn_Hybrid_Black"]
    if isinstance(serial_raw, str) and serial_raw.strip():
        s_clean = sanitize_header_ascii(serial_raw, replace_spaces_with_underscore=True)
        if s_clean:
            equip_parts.append(s_clean)
    equipment = "_".join(equip_parts)[:40] or "Unicorn_Hybrid_Black"

    src_mode = sanitize_header_ascii(
        manifest.get("acquisition_source") or manifest.get("source_mode") or "X",
        replace_spaces_with_underscore=True,
    ) or "X"
    base = f"Startdate {date_part} {src_mode[:12]} X {equipment}"
    return base[:80].rstrip()


def _fmt_tal_number(seconds: float) -> str:
    if not math.isfinite(seconds) or abs(seconds) < 1e-9:
        return "0"
    s = f"{seconds:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _sanitize_tal_text(text: str) -> str:
    """Sanitize TAL description to single-line printable ASCII free of TAL delimiters (`0x14`, `0x15`, `0x00`)."""
    clean = sanitize_header_ascii(text)
    return clean.replace("\x14", " ").replace("\x15", " ").replace("\x00", " ").strip()


def _encode_tal(onset_s: float, description: str, duration_s: float | None = None) -> bytes:
    sign = "+" if onset_s >= -1e-9 else ""
    onset_txt = f"{sign}{_fmt_tal_number(onset_s)}"
    desc_clean = _sanitize_tal_text(description)
    if duration_s is not None and duration_s > 0.0:
        dur_txt = _fmt_tal_number(duration_s)
        return f"{onset_txt}\x15{dur_txt}\x14{desc_clean}\x14\x00".encode("ascii")
    return f"{onset_txt}\x14{desc_clean}\x14\x00".encode("ascii")


def _encode_timekeeping_tal(onset_s: float) -> bytes:
    sign = "+" if onset_s >= -1e-9 else ""
    return f"{sign}{_fmt_tal_number(onset_s)}\x14\x14\x00".encode("ascii")


# ---------------------------------------------------------------------------
# Counter Extraction, Gap Timeline Reconstruction & Event Mapping
# ---------------------------------------------------------------------------


def _reconstruct_counters(session: GtegSession) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return `(counters_i64, valid_counter_mask, is_exact_u32)` for every row of `session.raw_eeg`."""
    n = session.sample_count
    if n == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=bool), True

    raw_cnt = session.raw_eeg[:, 15].astype(np.float64)
    raw_val = session.raw_eeg[:, 16].astype(np.float64)
    underrun = (raw_cnt == 0.0) & (raw_val == 0.0)

    if session.counters_u32 is not None and len(session.counters_u32) == n:
        c_u32 = session.counters_u32.astype(np.int64)
        underrun_u32 = underrun & (c_u32 == 0)
        counted = np.isfinite(raw_val) & ~underrun_u32
        return c_u32, counted, True

    counted = (
        np.isfinite(raw_cnt)
        & (raw_cnt >= 0.0)
        & (raw_cnt <= 4294967296.0)
        & (raw_cnt == np.floor(raw_cnt))
        & np.isfinite(raw_val)
        & ~underrun
    )
    out = np.zeros((n,), dtype=np.int64)
    prev_emitted: int | None = None
    for idx in range(n):
        if not counted[idx]:
            continue
        rc = int(raw_cnt[idx])
        if rc < (1 << 24):
            emitted = rc
        elif rc == (1 << 32):
            emitted = (1 << 32) - 1
        elif prev_emitted is not None:
            cand = (prev_emitted + 1) & 0xFFFFFFFF
            emitted = cand if float(np.float32(cand)) == float(rc) else rc
        else:
            emitted = rc
        out[idx] = emitted
        prev_emitted = emitted
    return out, counted, False


def _build_timeline_and_gaps(
    session: GtegSession,
    fs: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, int]],
    dict[str, Any],
]:
    """Expand dropped-packet counter jumps into filled `BDF+C`/`EDF+C` timeline slots.

    Returns:
        timeline_raw: float32 `(N_timeline, 17)` array (inserted gap rows have `validation = 0`,
            `eeg/motion = 0.0`, `battery = NaN`).
        inserted_mask: bool `(N_timeline,)` True on inserted counter-gap rows.
        gaps: structured counter-gap records.
        dropouts: structured `validation != 1` dropout records on source rows.
        segments: `[{"source_start", "exported_start", "length"}, ...]` mapping table.
        counter_summary: counter metadata for `.export.json`.
    """
    n = session.sample_count
    counters, counted, exact_u32 = _reconstruct_counters(session)
    raw_val = session.raw_eeg[:, 16]
    max_fill = max(250, int(round(MAX_GAP_FILL_SECONDS * fs)))

    # Pre-scan counter jumps between consecutive counted rows
    insert_before: dict[int, int] = {}
    gaps: list[dict[str, Any]] = []
    last_counted_idx: int | None = None
    last_counter_val: int | None = None
    valid_counter_values: list[int] = []

    for i in range(n):
        if not counted[i]:
            continue
        c_cur = int(counters[i])
        valid_counter_values.append(c_cur)
        if last_counter_val is not None and last_counted_idx is not None:
            placeholder_between = (i - last_counted_idx - 1)
            raw_delta = c_cur - last_counter_val
            is_wrap = (
                raw_delta <= 0
                and last_counter_val >= (1 << 32) - max_fill
                and 0 < ((c_cur - last_counter_val) & 0xFFFFFFFF) <= max_fill
            )
            eff_delta = ((c_cur - last_counter_val) & 0xFFFFFFFF) if is_wrap else raw_delta
            if eff_delta == 1:
                pass
            elif 1 < eff_delta <= max_fill:
                missing_total = int(eff_delta - 1)
                net_insert = max(0, missing_total - placeholder_between)
                if missing_total > 0:
                    insert_before[i] = net_insert
                    gaps.append(
                        {
                            "kind": "counter_jump",
                            "source_sample_index": int(i),
                            "exported_sample_index": 0,  # filled below
                            "missing_samples": int(missing_total),
                            "inserted_samples": int(net_insert),
                            "duration_s": round(float(missing_total) / fs, 6),
                            "counter_before": int(last_counter_val),
                            "counter_after": int(c_cur),
                        }
                    )
            else:
                gaps.append(
                    {
                        "kind": "counter_discontinuity",
                        "source_sample_index": int(i),
                        "exported_sample_index": 0,
                        "missing_samples": None,
                        "inserted_samples": 0,
                        "duration_s": 0.0,
                        "counter_before": int(last_counter_val),
                        "counter_after": int(c_cur),
                    }
                )
        last_counted_idx = i
        last_counter_val = c_cur

    total_inserted = sum(insert_before.values())
    n_timeline = n + total_inserted
    timeline = np.zeros((n_timeline, 17), dtype=np.float32)
    timeline[:, 14] = np.nan  # missing battery sentinel on gap rows
    inserted_mask = np.zeros((n_timeline,), dtype=bool)

    segments: list[dict[str, int]] = []
    gap_by_src = {g["source_sample_index"]: g for g in gaps}

    src_cursor = 0
    exp_cursor = 0
    for split_src in sorted(set(insert_before.keys()) | {g["source_sample_index"] for g in gaps}):
        seg_len = split_src - src_cursor
        if seg_len > 0:
            timeline[exp_cursor : exp_cursor + seg_len] = session.raw_eeg[src_cursor:split_src]
            segments.append(
                {
                    "source_start": int(src_cursor),
                    "exported_start": int(exp_cursor),
                    "length": int(seg_len),
                }
            )
            src_cursor = split_src
            exp_cursor += seg_len
        n_ins = insert_before.get(split_src, 0)
        if split_src in gap_by_src:
            gap_by_src[split_src]["exported_sample_index"] = int(exp_cursor)
        if n_ins > 0:
            inserted_mask[exp_cursor : exp_cursor + n_ins] = True
            exp_cursor += n_ins

    rem = n - src_cursor
    if rem > 0:
        timeline[exp_cursor : exp_cursor + rem] = session.raw_eeg[src_cursor:n]
        segments.append(
            {
                "source_start": int(src_cursor),
                "exported_start": int(exp_cursor),
                "length": int(rem),
            }
        )

    # Identify contiguous validation != 1 dropout spans on source rows
    dropouts: list[dict[str, Any]] = []
    src_invalid = ~(np.isfinite(raw_val) & (raw_val == 1.0))
    if np.any(src_invalid):
        padded = np.concatenate(([False], src_invalid, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        for s_i, e_i in zip(starts, ends):
            s_int, e_int = int(s_i), int(e_i)
            exp_start = _map_source_to_exported_index(s_int, segments, n_timeline)
            cnt_span = e_int - s_int
            dropouts.append(
                {
                    "source_start_sample": s_int,
                    "source_end_sample": e_int,
                    "exported_start_sample": exp_start,
                    "sample_count": cnt_span,
                    "duration_s": round(float(cnt_span) / fs, 6),
                }
            )

    counter_summary: dict[str, Any] = {
        "present": bool(valid_counter_values),
        "exact_uint32_source": bool(exact_u32),
        "first_counter": int(valid_counter_values[0]) if valid_counter_values else None,
        "last_counter": int(valid_counter_values[-1]) if valid_counter_values else None,
        "min_counter": int(min(valid_counter_values)) if valid_counter_values else None,
        "max_counter": int(max(valid_counter_values)) if valid_counter_values else None,
        "valid_counter_samples": len(valid_counter_values),
        "gap_count": len(gaps),
        "dropout_count": len(dropouts),
    }
    return timeline, inserted_mask, gaps, dropouts, segments, counter_summary


def _map_source_to_exported_index(
    src_idx: int,
    segments: Sequence[Mapping[str, int]],
    n_timeline: int,
) -> int:
    if src_idx <= 0 or not segments:
        return 0
    for seg in segments:
        s0 = seg["source_start"]
        length = seg["length"]
        if s0 <= src_idx < s0 + length:
            return seg["exported_start"] + (src_idx - s0)
    last = segments[-1]
    if src_idx >= last["source_start"] + last["length"]:
        over = src_idx - (last["source_start"] + last["length"])
        return min(n_timeline, last["exported_start"] + last["length"] + over)
    return min(n_timeline, max(0, src_idx))


def _collect_event_annotations(
    session: GtegSession,
    *,
    fs: float,
    segments: Sequence[Mapping[str, int]],
    n_timeline: int,
    gaps: Sequence[Mapping[str, Any]],
    dropouts: Sequence[Mapping[str, Any]],
    padded_samples: int,
) -> list[BdfEdfAnnotation]:
    """Map `.gteg` events, Doodle/plugin run markers, counter gaps, dropouts, and final padding to TALs."""
    annotations: list[BdfEdfAnnotation] = []
    manifest = session.manifest if isinstance(session.manifest, Mapping) else {}
    raw_start_mono = manifest.get("start_mono_s")
    start_mono_s = (
        float(raw_start_mono)
        if isinstance(raw_start_mono, (int, float))
        and not isinstance(raw_start_mono, bool)
        and math.isfinite(float(raw_start_mono))
        else None
    )
    max_elapsed_s = float(n_timeline) / fs

    # 1. Counter gaps
    for gap in gaps:
        onset_s = float(gap["exported_sample_index"]) / fs
        if gap["kind"] == "counter_jump":
            annotations.append(
                BdfEdfAnnotation(
                    onset_s=onset_s,
                    duration_s=float(gap["duration_s"]),
                    description="gap",
                )
            )
        else:
            annotations.append(
                BdfEdfAnnotation(
                    onset_s=onset_s,
                    duration_s=0.0,
                    description="counter_discontinuity",
                )
            )

    # 2. Validation dropouts on recorded rows
    for drop in dropouts:
        annotations.append(
            BdfEdfAnnotation(
                onset_s=float(drop["exported_start_sample"]) / fs,
                duration_s=float(drop["duration_s"]),
                description="dropout",
            )
        )

    # 3. Archive events (hardware-check EO/EC cues, Doodle Jump events, custom plugin events)
    for ev in session.events:
        if not isinstance(ev, Mapping):
            continue
        onset_s: float | None = None
        samp_idx = ev.get("sample_index")
        if isinstance(samp_idx, (int, float)) and not isinstance(samp_idx, bool) and math.isfinite(float(samp_idx)):
            mapped = _map_source_to_exported_index(max(0, int(samp_idx)), segments, n_timeline)
            onset_s = float(mapped) / fs
        else:
            for t_key in ("actual_elapsed_s", "scheduled_elapsed_s"):
                t_val = ev.get(t_key)
                if isinstance(t_val, (int, float)) and not isinstance(t_val, bool) and math.isfinite(float(t_val)):
                    onset_s = max(0.0, float(t_val))
                    break
            if onset_s is None and start_mono_s is not None:
                m_val = ev.get("mono_s")
                if isinstance(m_val, (int, float)) and not isinstance(m_val, bool) and math.isfinite(float(m_val)):
                    onset_s = max(0.0, float(m_val) - start_mono_s)
        if onset_s is None:
            onset_s = 0.0
        onset_s = max(0.0, min(max_elapsed_s, onset_s))

        dur_val = ev.get("duration_s")
        dur_s = (
            max(0.0, float(dur_val))
            if isinstance(dur_val, (int, float)) and not isinstance(dur_val, bool) and math.isfinite(float(dur_val))
            else 0.0
        )

        phase = str(ev.get("phase") or ev.get("type") or ev.get("label") or "EVENT").strip()
        cond = str(ev.get("condition") or "").strip()
        detail = str(ev.get("detail") or ev.get("cue_speech") or "").strip()
        label = phase
        if cond and cond.upper() not in (phase.upper(), "GAME"):
            label = f"{phase} ({cond})"
        if detail:
            label = f"{label}: {detail}"
        annotations.append(
            BdfEdfAnnotation(
                onset_s=onset_s,
                duration_s=dur_s,
                description=_sanitize_tal_text(label)[:160] or "EVENT",
            )
        )

    # 4. Chronological Without-Aid / With-Aid run markers in manifest["game"]["protocol_runs"]
    game_meta = manifest.get("game")
    if isinstance(game_meta, Mapping):
        proto = game_meta.get("protocol_runs")
        if isinstance(proto, Mapping):
            runs = proto.get("runs")
            if not (isinstance(runs, Sequence) and not isinstance(runs, (str, bytes))):
                runs = proto.get("chronological_runs")
            if isinstance(runs, Sequence) and not isinstance(runs, (str, bytes)):
                for run in runs:
                    if not isinstance(run, Mapping):
                        continue
                    s_mono = run.get("started_mono_s")
                    c_mono = run.get("completed_mono_s")
                    if (
                        start_mono_s is not None
                        and isinstance(s_mono, (int, float))
                        and not isinstance(s_mono, bool)
                        and math.isfinite(float(s_mono))
                    ):
                        r_onset = float(s_mono) - start_mono_s
                        if -1e-3 <= r_onset <= max_elapsed_s + 1e-3:
                            r_onset = max(0.0, min(max_elapsed_s, r_onset))
                            r_dur = 0.0
                            if (
                                isinstance(c_mono, (int, float))
                                and not isinstance(c_mono, bool)
                                and math.isfinite(float(c_mono))
                            ):
                                r_dur = max(0.0, min(max_elapsed_s - r_onset, float(c_mono) - float(s_mono)))
                            btn_lbl = str(run.get("display_tag") or run.get("button_label") or run.get("condition") or "Run")
                            pid = str(run.get("participant_id") or "").strip()
                            dist = run.get("distance_m")
                            parts = [f"Run {btn_lbl}"]
                            if pid:
                                parts.append(f"participant={pid}")
                            if isinstance(dist, (int, float)) and not isinstance(dist, bool) and math.isfinite(float(dist)):
                                parts.append(f"distance={float(dist):.1f}m")
                            annotations.append(
                                BdfEdfAnnotation(
                                    onset_s=r_onset,
                                    duration_s=r_dur,
                                    description=_sanitize_tal_text(" ".join(parts))[:160],
                                )
                            )

    # 5. Partial final record boundary marker (marks exact sample where real data ends)
    if padded_samples > 0:
        annotations.append(
            BdfEdfAnnotation(
                onset_s=max_elapsed_s,
                duration_s=float(padded_samples) / fs,
                description="end_of_data",
            )
        )

    annotations.sort(key=lambda a: (a.onset_s, a.duration_s, a.description))
    return annotations


# ---------------------------------------------------------------------------
# Signal Packing & Quantization (BDF+ 24-bit and EDF+ 16-bit)
# ---------------------------------------------------------------------------


def _pack_int24_le(values_i32: np.ndarray) -> np.ndarray:
    """Pack signed `int32` array in `[-8388608, 8388607]` into `(*shape, 3)` little-endian `uint8`."""
    le = np.asarray(values_i32, dtype="<i4")
    if not le.flags.c_contiguous:
        le = np.ascontiguousarray(le)
    return le.view(np.uint8).reshape(*le.shape, 4)[..., :3].copy()


def _unpack_int24_le(raw_u8: np.ndarray) -> np.ndarray:
    """Unpack `(*shape, 3)` little-endian `uint8` two's-complement bytes into `int32`."""
    u8 = np.asarray(raw_u8, dtype=np.uint8)
    out4 = np.empty((*u8.shape[:-1], 4), dtype=np.uint8)
    out4[..., :3] = u8
    out4[..., 3] = np.where((u8[..., 2] & 0x80) != 0, 0xFF, 0x00)
    return out4.view("<i4").reshape(u8.shape[:-1]).astype(np.int32, copy=False)


def _resolve_eeg_adc_ranges(manifest: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    ranges = {ch: DEFAULT_ADC_RANGE_UV for ch in MONTAGE_EEG}
    dev = manifest.get("device")
    if isinstance(dev, Mapping):
        raw_adc = dev.get("adc_ranges")
        if isinstance(raw_adc, Mapping):
            for ch in MONTAGE_EEG:
                pair = raw_adc.get(ch)
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    lo, hi = float(pair[0]), float(pair[1])
                    if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                        ranges[ch] = (lo, hi)
    return ranges


def export_session(
    session: GtegSession,
    output_path: Path | str,
    *,
    fmt: str = "bdf",
    channels: str = "all",
    patient: str = "X X X X",
    overwrite: bool = True,
    source_sha256: str | None = None,
    source_path: Path | str | None = None,
    strict_ascii: bool = False,
) -> ExportResult:
    """Export an in-memory :class:`GtegSession` to BDF+ or EDF+ plus `<stem>.export.json`."""
    fmt_norm = str(fmt or "bdf").strip().lower().lstrip(".")
    if fmt_norm in ("bdf+", "bdf+c"):
        fmt_norm = "bdf"
    elif fmt_norm in ("edf+", "edf+c"):
        fmt_norm = "edf"
    if fmt_norm not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format {fmt!r}; expected 'bdf' or 'edf'.")

    ch_mode = str(channels or "all").strip().lower()
    if ch_mode not in SUPPORTED_CHANNEL_MODES:
        raise ValueError(f"Unsupported --channels mode {channels!r}; expected 'all' or 'eeg'.")

    if session.sample_count <= 0:
        raise ValueError("Cannot export an empty recording with 0 samples.")

    fs = float(session.sample_rate_hz or DEFAULT_SAMPLE_RATE_HZ)
    if not math.isfinite(fs) or fs <= 0.0 or abs(fs - round(fs)) > 1e-6:
        raise ValueError(f"BDF+/EDF+ 1-second record export requires an integer positive sample rate, got {fs!r} Hz.")
    samples_per_record = int(round(fs))
    record_duration_s = 1

    out_path = Path(output_path).expanduser().resolve()
    src_resolved = Path(source_path).expanduser().resolve() if source_path is not None else None
    if src_resolved is not None and out_path == src_resolved:
        raise ValueError(f"Refusing to overwrite source .gteg archive: {out_path}")
    if out_path.exists() and out_path.is_dir():
        raise IsADirectoryError(f"Export output path is a directory: {out_path}")

    sidecar_path = sidecar_path_for(out_path)
    if not overwrite:
        if os.path.lexists(out_path):
            raise FileExistsError(f"Export destination already exists: {out_path}")
        if os.path.lexists(sidecar_path):
            raise FileExistsError(f"Export sidecar already exists: {sidecar_path}")

    manifest = session.manifest if isinstance(session.manifest, Mapping) else {}
    start_dt = _parse_start_datetime_utc(manifest)
    header_dt = start_dt.replace(microsecond=0)
    subsecond_offset_s = round(start_dt.microsecond / 1_000_000.0, 6)

    patient_field = _format_patient_field(patient, strict_ascii=strict_ascii)
    recording_field = _format_recording_id_field(header_dt, manifest)

    timeline, inserted_mask, gaps, dropouts, segments, counter_summary = _build_timeline_and_gaps(session, fs)
    n_timeline = int(timeline.shape[0])
    num_records = max(1, (n_timeline + samples_per_record - 1) // samples_per_record)
    total_slots = num_records * samples_per_record
    padded_samples = total_slots - n_timeline

    is_bdf = fmt_norm == "bdf"
    bytes_per_sample = 3 if is_bdf else 2
    adc_ranges = _resolve_eeg_adc_ranges(manifest)

    # Channel specifications: (col_idx, label, transducer, unit, phys_min, phys_max, dig_min, dig_max, prefilter, kind)
    chan_defs: list[tuple[int, str, str, str, float, float, int, int, str, str]] = []
    for idx, ch_name in enumerate(MONTAGE_EEG):
        label = f"EEG {ch_name}"
        if is_bdf:
            lo, hi = adc_ranges[ch_name]
            sym = abs(lo + hi) <= 1e-9
            d_min = BDF_DIG_MIN_SYM if sym else BDF_DIG_MIN_FULL
            d_max = BDF_DIG_MAX_SYM if sym else BDF_DIG_MAX_FULL
            chan_defs.append((idx, label, "Ag/AgCl electrode", "uV", lo, hi, d_min, d_max, "DC", "eeg"))
        else:
            chan_defs.append(
                (
                    idx,
                    label,
                    "Ag/AgCl electrode",
                    "uV",
                    EDF_EEG_PHYS_MIN_UV,
                    EDF_EEG_PHYS_MAX_UV,
                    EDF_DIG_MIN,
                    EDF_DIG_MAX,
                    "HP:DC offset removed",
                    "eeg",
                )
            )

    if ch_mode == "all":
        d_min_sym = BDF_DIG_MIN_SYM if is_bdf else -32767
        d_max_sym = BDF_DIG_MAX_SYM if is_bdf else 32767
        for axis_i, axis_lbl in enumerate(("X", "Y", "Z")):
            chan_defs.append(
                (
                    8 + axis_i,
                    f"Accel {axis_lbl}",
                    "MEMS accelerometer",
                    "g",
                    ACCEL_RANGE_G[0],
                    ACCEL_RANGE_G[1],
                    d_min_sym,
                    d_max_sym,
                    "None",
                    "accel",
                )
            )
        for axis_i, axis_lbl in enumerate(("X", "Y", "Z")):
            chan_defs.append(
                (
                    11 + axis_i,
                    f"Gyro {axis_lbl}",
                    "MEMS gyroscope",
                    "deg/s",
                    GYRO_RANGE_DPS[0],
                    GYRO_RANGE_DPS[1],
                    d_min_sym,
                    d_max_sym,
                    "None",
                    "gyro",
                )
            )
        batt_dmin, batt_dmax = (-83886, 8388600) if is_bdf else (-100, 10000)
        chan_defs.append(
            (
                14,
                "Battery",
                "Battery monitor",
                "%",
                BATTERY_RANGE_PCT[0],
                BATTERY_RANGE_PCT[1],
                batt_dmin,
                batt_dmax,
                "None",
                "battery",
            )
        )

    valid_row_mask = (~inserted_mask) & (timeline[:, 16] == 1.0)
    n_data_ch = len(chan_defs)
    quantized = np.zeros((n_data_ch, total_slots), dtype=np.int32)
    channel_meta_list: list[dict[str, Any]] = []
    clipped_by_channel: dict[str, int] = {}
    total_clipped = 0

    sig_labels: list[str] = []
    sig_transducers: list[str] = []
    sig_units: list[str] = []
    sig_pmin_strs: list[str] = []
    sig_pmax_strs: list[str] = []
    sig_dmin_strs: list[str] = []
    sig_dmax_strs: list[str] = []
    sig_prefilters: list[str] = []
    sig_nsamples: list[str] = []

    for out_ch_idx, (col_idx, label, transducer, unit, p_min_in, p_max_in, d_min, d_max, prefilter, kind) in enumerate(chan_defs):
        p_min_str, p_min = _fmt_edf_number_8(p_min_in, field_name=f"{label}.phys_min")
        p_max_str, p_max = _fmt_edf_number_8(p_max_in, field_name=f"{label}.phys_max")
        d_min_str, _ = _fmt_edf_number_8(int(d_min), field_name=f"{label}.dig_min")
        d_max_str, _ = _fmt_edf_number_8(int(d_max), field_name=f"{label}.dig_max")
        if not (p_min < p_max and d_min < d_max):
            raise ValueError(f"Invalid scaling bounds for {label}: phys=[{p_min}, {p_max}], dig=[{d_min}, {d_max}]")

        gain = (p_max - p_min) / float(d_max - d_min)
        offset = p_max - gain * float(d_max)

        col_f64 = timeline[:, col_idx].astype(np.float64)
        finite_mask = (~inserted_mask) & np.isfinite(col_f64)
        dc_offset_uv: float | None = None
        offset_method = "none"

        if kind == "battery":
            valid_batt = finite_mask & (col_f64 >= 0.0) & (col_f64 <= 100.0)
            work = np.where(valid_batt, col_f64, -1.0)
            padded_full = np.full((total_slots,), -1.0, dtype=np.float64)
            padded_full[:n_timeline] = work
            clip_check_mask = np.zeros((total_slots,), dtype=bool)
            clip_check_mask[:n_timeline] = finite_mask & ((col_f64 < 0.0) | (col_f64 > 100.0))
        else:
            if not is_bdf and kind == "eeg":
                ref_mask = valid_row_mask & np.isfinite(col_f64)
                if not np.any(ref_mask):
                    ref_mask = finite_mask
                dc_offset_uv = float(np.mean(col_f64[ref_mask])) if np.any(ref_mask) else 0.0
                offset_method = "mean_valid_samples"
                centered = np.where(finite_mask, col_f64 - dc_offset_uv, 0.0)
            else:
                centered = np.where(finite_mask, col_f64, 0.0)
            padded_full = np.zeros((total_slots,), dtype=np.float64)
            padded_full[:n_timeline] = centered
            clip_check_mask = np.zeros((total_slots,), dtype=bool)
            clip_check_mask[:n_timeline] = finite_mask

        # Round-to-nearest integer (never truncate!)
        unclamped_dig = np.rint((padded_full - offset) / gain)
        clipped_mask = clip_check_mask & ((unclamped_dig < d_min) | (unclamped_dig > d_max))
        ch_clipped = int(np.count_nonzero(clipped_mask))
        clipped_by_channel[label] = ch_clipped
        total_clipped += ch_clipped

        clamped_dig = np.clip(unclamped_dig, d_min, d_max).astype(np.int32)
        quantized[out_ch_idx] = clamped_dig

        sig_labels.append(label)
        sig_transducers.append(transducer)
        sig_units.append(unit)
        sig_pmin_strs.append(p_min_str)
        sig_pmax_strs.append(p_max_str)
        sig_dmin_strs.append(d_min_str)
        sig_dmax_strs.append(d_max_str)
        sig_prefilters.append(prefilter)
        sig_nsamples.append(str(samples_per_record))

        channel_meta_list.append(
            {
                "label": label,
                "source_channel": CHANNEL_NAMES[col_idx],
                "unit": unit,
                "physical_min": p_min,
                "physical_max": p_max,
                "digital_min": int(d_min),
                "digital_max": int(d_max),
                "gain_per_step": gain,
                "offset": offset,
                "prefiltering": prefilter,
                "dc_offset_removed_uv": dc_offset_uv,
                "offset_method": offset_method,
                "clipped_samples": ch_clipped,
            }
        )

    # Build TAL annotations per 1-second data record
    event_annotations = _collect_event_annotations(
        session,
        fs=fs,
        segments=segments,
        n_timeline=n_timeline,
        gaps=gaps,
        dropouts=dropouts,
        padded_samples=padded_samples,
    )
    per_record_tal_chunks: list[list[bytes]] = [
        [_encode_timekeeping_tal(subsecond_offset_s + rec_idx * record_duration_s)]
        for rec_idx in range(num_records)
    ]
    for ann in event_annotations:
        rec_idx = min(num_records - 1, max(0, int(ann.onset_s // record_duration_s)))
        file_onset_s = subsecond_offset_s + ann.onset_s
        per_record_tal_chunks[rec_idx].append(
            _encode_tal(file_onset_s, ann.description, ann.duration_s if ann.duration_s > 0.0 else None)
        )

    per_record_raw_tals = [b"".join(chunks) for chunks in per_record_tal_chunks]
    max_tal_len = max((len(b) for b in per_record_raw_tals), default=32)
    # Multiple of 6 bytes divides evenly by both 3 (BDF 24-bit) and 2 (EDF 16-bit)
    annot_bytes_per_record = max(120, ((max_tal_len + 5) // 6) * 6)
    annot_samples_per_record = annot_bytes_per_record // bytes_per_sample

    annot_label = BDF_ANNOTATIONS_LABEL if is_bdf else EDF_ANNOTATIONS_LABEL
    annot_dmin = BDF_DIG_MIN_FULL if is_bdf else EDF_DIG_MIN
    annot_dmax = BDF_DIG_MAX_FULL if is_bdf else EDF_DIG_MAX

    sig_labels.append(annot_label)
    sig_transducers.append("")
    sig_units.append("")
    sig_pmin_strs.append("-1")
    sig_pmax_strs.append("1")
    sig_dmin_strs.append(str(annot_dmin))
    sig_dmax_strs.append(str(annot_dmax))
    sig_prefilters.append("")
    sig_nsamples.append(str(annot_samples_per_record))

    ns_total = n_data_ch + 1
    header_bytes = 256 * (1 + ns_total)
    startdate_field = (
        f"{header_dt.day:02d}.{header_dt.month:02d}.{header_dt.year % 100:02d}"
        if 1985 <= header_dt.year <= 2084
        else f"{header_dt.day:02d}.{header_dt.month:02d}.yy"
    )
    starttime_field = f"{header_dt.hour:02d}.{header_dt.minute:02d}.{header_dt.second:02d}"
    reserved_main = "BDF+C" if is_bdf else "EDF+C"

    # Assemble 256-byte main header + ns_total * 256-byte signal header block
    hdr = io.BytesIO()
    if is_bdf:
        hdr.write(b"\xffBIOSEMI")
    else:
        hdr.write(b"0       ")
    hdr.write(_pad_ascii_field(patient_field, 80, field_name="patient_id"))
    hdr.write(_pad_ascii_field(recording_field, 80, field_name="recording_id"))
    hdr.write(_pad_ascii_field(startdate_field, 8, field_name="startdate"))
    hdr.write(_pad_ascii_field(starttime_field, 8, field_name="starttime"))
    hdr.write(_pad_ascii_field(str(header_bytes), 8, field_name="header_bytes"))
    hdr.write(_pad_ascii_field(reserved_main, 44, field_name="reserved"))
    hdr.write(_pad_ascii_field(str(num_records), 8, field_name="num_data_records"))
    hdr.write(_pad_ascii_field(str(record_duration_s), 8, field_name="record_duration"))
    hdr.write(_pad_ascii_field(str(ns_total), 4, field_name="num_signals"))

    for val in sig_labels:
        hdr.write(_pad_ascii_field(val, 16, field_name="signal.label"))
    for val in sig_transducers:
        hdr.write(_pad_ascii_field(val, 80, field_name="signal.transducer"))
    for val in sig_units:
        hdr.write(_pad_ascii_field(val, 8, field_name="signal.physical_dimension"))
    for val in sig_pmin_strs:
        hdr.write(_pad_ascii_field(val, 8, field_name="signal.physical_min"))
    for val in sig_pmax_strs:
        hdr.write(_pad_ascii_field(val, 8, field_name="signal.physical_max"))
    for val in sig_dmin_strs:
        hdr.write(_pad_ascii_field(val, 8, field_name="signal.digital_min"))
    for val in sig_dmax_strs:
        hdr.write(_pad_ascii_field(val, 8, field_name="signal.digital_max"))
    for val in sig_prefilters:
        hdr.write(_pad_ascii_field(val, 80, field_name="signal.prefiltering"))
    for val in sig_nsamples:
        hdr.write(_pad_ascii_field(val, 8, field_name="signal.samples_per_record"))
    for _ in range(ns_total):
        hdr.write(b" " * 32)

    header_payload = hdr.getvalue()
    if len(header_payload) != header_bytes:
        raise AssertionError(f"Header byte count mismatch: {len(header_payload)} != {header_bytes}")

    # Reshape quantized `(n_data_ch, num_records, samples_per_record)` -> `(num_records, n_data_ch, samples_per_record)`
    rec_signals = np.ascontiguousarray(
        quantized.reshape(n_data_ch, num_records, samples_per_record).transpose(1, 0, 2)
    )
    if is_bdf:
        signal_bytes_arr = _pack_int24_le(rec_signals).reshape(
            num_records, n_data_ch * samples_per_record * 3
        )
    else:
        signal_bytes_arr = (
            rec_signals.astype("<i2")
            .view(np.uint8)
            .reshape(num_records, n_data_ch * samples_per_record * 2)
        )

    annot_arr = np.zeros((num_records, annot_bytes_per_record), dtype=np.uint8)
    for r_i, raw_tal in enumerate(per_record_raw_tals):
        annot_arr[r_i, : len(raw_tal)] = np.frombuffer(raw_tal, dtype=np.uint8)

    full_records_bytes = np.hstack((signal_bytes_arr, annot_arr)).tobytes()
    file_bytes = header_payload + full_records_bytes
    output_digest = hashlib.sha256(file_bytes).hexdigest()

    eff_source_sha = source_sha256
    if eff_source_sha is None and src_resolved is not None and src_resolved.is_file():
        eff_source_sha = _sha256_file(src_resolved)

    exporter_ver = installed_version()
    sidecar_payload: dict[str, Any] = {
        "exporter": "gtec-unicorn-studio",
        "exporter_version": exporter_ver,
        "exported_utc_iso": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
        "format": fmt_norm,
        "target_format": "bdf+" if is_bdf else "edf+",
        "channels_mode": ch_mode,
        "source_file": src_resolved.name if src_resolved is not None else None,
        "source_sha256": eff_source_sha,
        "output_file": out_path.name,
        "output_sha256": output_digest,
        "sample_rate_hz": fs,
        "record_duration_s": float(record_duration_s),
        "samples_per_record": samples_per_record,
        "num_data_records": num_records,
        "source_samples": int(session.sample_count),
        "inserted_gap_samples": int(n_timeline - session.sample_count),
        "exported_samples": n_timeline,
        "padded_samples": padded_samples,
        "start_wall_utc_iso": start_dt.isoformat(timespec="microseconds"),
        "header_start_utc_iso": header_dt.isoformat(timespec="seconds"),
        "subsecond_start_offset_s": subsecond_offset_s,
        "total_clipped_samples": total_clipped,
        "clipped_by_channel": clipped_by_channel,
        "channels": channel_meta_list,
        "counter": counter_summary,
        "gaps": gaps,
        "dropouts": dropouts,
        "source_to_exported_segments": segments,
        "annotation_count": len(event_annotations),
        "unpreserved_gteg_metadata": {
            "source_mode": manifest.get("source_mode"),
            "acquisition_source": manifest.get("acquisition_source"),
            "test_signal": manifest.get("test_signal"),
            "recording_end_reason": manifest.get("recording_end_reason"),
            "device": manifest.get("device"),
            "alpha_10hz_rows": int(len(session.alpha_10hz)) if session.alpha_10hz is not None else 0,
            "game_state_rows": len(session.game_state) if session.game_state is not None else 0,
            "has_game_manifest": "game" in manifest,
        },
    }

    _atomic_write_bytes(out_path, file_bytes)
    _atomic_write_json(sidecar_path, sidecar_payload)

    return ExportResult(
        output_path=out_path,
        sidecar_path=sidecar_path,
        format=fmt_norm,
        channels_mode=ch_mode,
        channel_labels=tuple(s for s in sig_labels[:-1]),
        sample_rate_hz=fs,
        source_samples=int(session.sample_count),
        exported_samples=n_timeline,
        padded_samples=padded_samples,
        num_data_records=num_records,
        total_clipped_samples=total_clipped,
        clipped_by_channel=clipped_by_channel,
        gaps=gaps,
        sidecar=sidecar_payload,
    )


def export_gteg(
    gteg_path: Path | str,
    output_path: Path | str | None = None,
    *,
    fmt: str = "bdf",
    channels: str = "all",
    patient: str = "X X X X",
    overwrite: bool = True,
    verify_checksums: bool = True,
    strict_ascii: bool = False,
) -> ExportResult:
    """Export a `.gteg` file to BDF+ (`.bdf`) or EDF+ (`.edf`) plus `<stem>.export.json`."""
    src = Path(gteg_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f".gteg archive not found: {src}")
    fmt_clean = str(fmt or "bdf").strip().lower().lstrip(".")
    if fmt_clean in ("bdf+", "bdf+c"):
        fmt_clean = "bdf"
    elif fmt_clean in ("edf+", "edf+c"):
        fmt_clean = "edf"
    if fmt_clean not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format {fmt!r}; expected 'bdf' or 'edf'.")

    dst = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else src.with_suffix(f".{fmt_clean}")
    )
    src_sha = _sha256_file(src)
    session = read_gteg(src, verify_checksums=verify_checksums)
    return export_session(
        session,
        dst,
        fmt=fmt_clean,
        channels=channels,
        patient=patient,
        overwrite=overwrite,
        source_sha256=src_sha,
        source_path=src,
        strict_ascii=strict_ascii,
    )


# ---------------------------------------------------------------------------
# In-Repo BDF/BDF+ and EDF/EDF+ Reader & Strict Compliance Auditor
# ---------------------------------------------------------------------------


def _parse_header_datetime(startdate_raw: str, starttime_raw: str, recording_id: str) -> dt.datetime:
    year: int | None = None
    m_rec = re.search(r"\bStartdate\s+(\d{2})-([A-Z]{3})-(\d{4})\b", recording_id)
    if m_rec and m_rec.group(2) in _MONTH_TO_NUM:
        day = int(m_rec.group(1))
        month = _MONTH_TO_NUM[m_rec.group(2)]
        year = int(m_rec.group(3))
    else:
        parts_d = startdate_raw.strip().split(".")
        if len(parts_d) != 3:
            return dt.datetime(1985, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
        try:
            day = int(parts_d[0])
            month = int(parts_d[1])
            yy = int(parts_d[2])
            year = (1900 + yy) if yy >= 85 else (2000 + yy)
        except ValueError:
            return dt.datetime(1985, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)

    parts_t = re.split(r"[.:]", starttime_raw.strip())
    try:
        hh, mm, ss = (int(parts_t[0]), int(parts_t[1]), int(parts_t[2])) if len(parts_t) == 3 else (0, 0, 0)
        return dt.datetime(year, month, day, hh, mm, ss, tzinfo=dt.timezone.utc)
    except ValueError:
        return dt.datetime(1985, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)


def _parse_record_tals(raw_bytes: bytes) -> tuple[float | None, list[tuple[float, float, str]]]:
    """Parse null-terminated TAL entries from one data record's Annotations buffer."""
    tk_onset: float | None = None
    events: list[tuple[float, float, str]] = []
    for entry in raw_bytes.split(b"\x00"):
        if not entry:
            continue
        if b"\x14" not in entry:
            continue
        parts = entry.split(b"\x14")
        header_part = parts[0].decode("utf-8", errors="replace").strip()
        if not header_part or header_part[0] not in ("+", "-"):
            continue
        if "\x15" in header_part:
            onset_str, dur_str = header_part.split("\x15", 1)
            try:
                onset_val = float(onset_str)
                dur_val = max(0.0, float(dur_str))
            except ValueError:
                continue
        else:
            try:
                onset_val = float(header_part)
            except ValueError:
                continue
            dur_val = 0.0

        descs = [p.decode("utf-8", errors="replace") for p in parts[1:] if p != b""]
        if not descs and tk_onset is None and dur_val == 0.0:
            tk_onset = onset_val
        else:
            for d in descs:
                events.append((onset_val, dur_val, d))
    return tk_onset, events


def read_bdf_edf(path: Path | str) -> BdfEdfData:
    """Read a 24-bit BDF/BDF+ or 16-bit EDF/EDF+ file into physical units, digital integers, and TALs."""
    src = Path(path).expanduser()
    raw = src.read_bytes()
    if len(raw) < 256:
        raise ValueError(f"File is too short to be a valid BDF/EDF header ({len(raw)} bytes): {src}")

    magic = raw[:8]
    if magic == b"\xffBIOSEMI":
        fmt = "bdf"
        bps = 3
    elif magic == b"0       ":
        fmt = "edf"
        bps = 2
    else:
        raise ValueError(f"Unrecognized BDF/EDF magic header {magic!r} in {src.name}")

    try:
        patient_id = raw[8:88].decode("ascii", errors="strict").rstrip(" ")
        recording_id = raw[88:168].decode("ascii", errors="strict").rstrip(" ")
        startdate_raw = raw[168:176].decode("ascii", errors="strict").rstrip(" ")
        starttime_raw = raw[176:184].decode("ascii", errors="strict").rstrip(" ")
        header_bytes = int(raw[184:192].decode("ascii", errors="strict").strip())
        reserved = raw[192:236].decode("ascii", errors="strict").rstrip(" ")
        num_records_hdr = int(raw[236:244].decode("ascii", errors="strict").strip())
        record_duration_s = float(raw[244:252].decode("ascii", errors="strict").strip())
        ns = int(raw[252:256].decode("ascii", errors="strict").strip())
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Malformed BDF/EDF main header in {src.name}: {exc}") from exc

    if ns <= 0 or header_bytes != 256 * (1 + ns) or len(raw) < header_bytes:
        raise ValueError(
            f"Invalid BDF/EDF header geometry in {src.name}: ns={ns}, header_bytes={header_bytes}, size={len(raw)}"
        )

    sh_raw = raw[256:header_bytes]
    off = 0

    def _slice_fields(width: int) -> list[str]:
        nonlocal off
        vals = [
            sh_raw[off + i * width : off + (i + 1) * width].decode("ascii", errors="replace").rstrip(" ")
            for i in range(ns)
        ]
        off += ns * width
        return vals

    labels = _slice_fields(16)
    transducers = _slice_fields(80)
    units = _slice_fields(8)
    pmins = [float(x.strip()) for x in _slice_fields(8)]
    pmaxs = [float(x.strip()) for x in _slice_fields(8)]
    dmins = [int(float(x.strip())) for x in _slice_fields(8)]
    dmaxs = [int(float(x.strip())) for x in _slice_fields(8)]
    prefilters = _slice_fields(80)
    nsamples = [int(x.strip()) for x in _slice_fields(8)]
    reserveds = _slice_fields(32)

    sig_headers = tuple(
        BdfEdfSignalHeader(
            label=labels[i],
            transducer=transducers[i],
            physical_dimension=units[i],
            physical_min=pmins[i],
            physical_max=pmaxs[i],
            digital_min=dmins[i],
            digital_max=dmaxs[i],
            prefiltering=prefilters[i],
            samples_per_record=nsamples[i],
            reserved=reserveds[i],
        )
        for i in range(ns)
    )

    record_bytes = sum(sh.samples_per_record * bps for sh in sig_headers)
    if record_bytes <= 0:
        raise ValueError(f"BDF/EDF record byte width is 0 in {src.name}")
    body = memoryview(raw)[header_bytes:]
    if num_records_hdr < 0:
        if len(body) % record_bytes != 0:
            raise ValueError(f"Truncated BDF/EDF data records in {src.name}")
        num_records = len(body) // record_bytes
    else:
        num_records = num_records_hdr
        if len(body) < num_records * record_bytes:
            raise ValueError(
                f"Truncated BDF/EDF body in {src.name}: expected {num_records * record_bytes} B, got {len(body)} B"
            )

    body_arr = np.frombuffer(body[: num_records * record_bytes], dtype=np.uint8).reshape(
        num_records, record_bytes
    )

    signals: dict[str, np.ndarray] = {}
    digital_signals: dict[str, np.ndarray] = {}
    raw_tals_all: list[tuple[float, float, str]] = []
    first_tk_onset: float | None = None

    byte_cursor = 0
    used_names: dict[str, int] = {}
    for sh in sig_headers:
        ch_bytes_w = sh.samples_per_record * bps
        slab_u8 = body_arr[:, byte_cursor : byte_cursor + ch_bytes_w]
        byte_cursor += ch_bytes_w

        if sh.is_annotation:
            for rec_i in range(num_records):
                tk, evs = _parse_record_tals(slab_u8[rec_i].tobytes())
                if rec_i == 0 and tk is not None:
                    first_tk_onset = tk
                raw_tals_all.extend(evs)
            continue

        if fmt == "bdf":
            dig = _unpack_int24_le(slab_u8.reshape(num_records, sh.samples_per_record, 3)).reshape(-1)
        else:
            dig = np.ascontiguousarray(slab_u8).view("<i2").reshape(-1).astype(np.int32)

        phys = dig.astype(np.float64) * sh.gain + sh.offset
        key = sh.label
        if key in used_names:
            used_names[key] += 1
            key = f"{key}_{used_names[key]}"
        else:
            used_names[key] = 0
        digital_signals[key] = dig
        signals[key] = phys

    subsec = first_tk_onset if (first_tk_onset is not None and 0.0 <= first_tk_onset < 1.0) else 0.0
    base_onset = first_tk_onset if first_tk_onset is not None else 0.0
    header_dt = _parse_header_datetime(startdate_raw, starttime_raw, recording_id)
    start_dt = header_dt + dt.timedelta(seconds=subsec)

    parsed_annotations = tuple(
        BdfEdfAnnotation(
            onset_s=round(max(0.0, onset - base_onset), 6),
            duration_s=round(dur, 6),
            description=desc,
        )
        for onset, dur, desc in raw_tals_all
    )

    return BdfEdfData(
        format=fmt,
        reserved=reserved,
        patient_id=patient_id,
        recording_id=recording_id,
        startdate_raw=startdate_raw,
        starttime_raw=starttime_raw,
        start_datetime_utc=start_dt,
        subsecond_offset_s=subsec,
        header_bytes=header_bytes,
        num_data_records=num_records,
        record_duration_s=record_duration_s,
        signal_headers=sig_headers,
        signals=signals,
        digital_signals=digital_signals,
        annotations=parsed_annotations,
    )


def validate_bdf_edf_compliance(path: Path | str) -> list[str]:
    """Audit a BDF+/EDF+ file against strict Kemp & Olivan (2003) and EDFbrowser/edflib rules.

    Returns an empty list `[]` if the file passes every byte, header, scaling, and TAL check
    with zero warnings or errors.
    """
    issues: list[str] = []
    src = Path(path).expanduser()
    raw = src.read_bytes()
    if len(raw) < 256:
        return ["File shorter than 256-byte main header"]

    is_bdf = raw[:8] == b"\xffBIOSEMI"
    is_edf = raw[:8] == b"0       "
    if not (is_bdf or is_edf):
        issues.append(f"Invalid version magic bytes: {raw[:8]!r}")
        return issues

    try:
        ns = int(raw[252:256].decode("ascii").strip())
        hdr_bytes = int(raw[184:192].decode("ascii").strip())
    except Exception as exc:  # noqa: BLE001
        return [f"Failed to parse header size/ns: {exc}"]

    if hdr_bytes != 256 * (1 + ns):
        issues.append(f"Header byte count {hdr_bytes} != 256 * (1 + {ns})")
    if len(raw) < hdr_bytes:
        return [*issues, "File truncated inside signal header"]

    # Every header byte (except byte 0 = 0xFF in BDF) must be printable ASCII 32..126
    start_ascii = 1 if is_bdf else 0
    bad_bytes = [i for i in range(start_ascii, hdr_bytes) if not (32 <= raw[i] <= 126)]
    if bad_bytes:
        issues.append(f"Non-printable/non-ASCII bytes in header at offsets {bad_bytes[:5]}")

    patient = raw[8:88].decode("ascii", errors="replace").strip()
    p_sub = patient.split(" ")
    if len(p_sub) < 4 or "" in p_sub[:4]:
        issues.append(f"EDF+/BDF+ patient field must have >=4 non-empty subfields: {patient!r}")
    elif p_sub[1] not in ("M", "F", "X"):
        issues.append(f"EDF+/BDF+ patient sex subfield must be M, F, or X, got {p_sub[1]!r}")

    rec_id = raw[88:168].decode("ascii", errors="replace").strip()
    r_sub = rec_id.split(" ")
    if len(r_sub) < 5 or r_sub[0] != "Startdate" or "" in r_sub[:5]:
        issues.append(f"EDF+/BDF+ recording field must start with 'Startdate dd-MMM-yyyy ...': {rec_id!r}")
    elif not re.fullmatch(r"\d{2}-(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)-\d{4}", r_sub[1]):
        issues.append(f"Invalid Startdate format in recording field: {r_sub[1]!r}")

    s_date = raw[168:176].decode("ascii", errors="replace")
    s_time = raw[176:184].decode("ascii", errors="replace")
    if not re.fullmatch(r"\d{2}\.\d{2}\.(\d{2}|yy)", s_date):
        issues.append(f"Invalid startdate field {s_date!r}")
    if not re.fullmatch(r"\d{2}\.\d{2}\.\d{2}", s_time):
        issues.append(f"Invalid starttime field {s_time!r}")

    reserved = raw[192:236].decode("ascii", errors="replace").rstrip(" ")
    expected_res = ("BDF+C", "BDF+D") if is_bdf else ("EDF+C", "EDF+D")
    if reserved not in expected_res:
        issues.append(f"Reserved field {reserved!r} not in {expected_res}")

    parsed = read_bdf_edf(src)
    bps = 3 if is_bdf else 2
    rec_bytes = sum(sh.samples_per_record * bps for sh in parsed.signal_headers)
    expected_size = hdr_bytes + parsed.num_data_records * rec_bytes
    if len(raw) != expected_size:
        issues.append(f"Exact file size {len(raw)} != expected {expected_size}")

    expected_ann_lbl = BDF_ANNOTATIONS_LABEL if is_bdf else EDF_ANNOTATIONS_LABEL
    expected_ann_dmin = BDF_DIG_MIN_FULL if is_bdf else EDF_DIG_MIN
    expected_ann_dmax = BDF_DIG_MAX_FULL if is_bdf else EDF_DIG_MAX
    ann_headers = [sh for sh in parsed.signal_headers if sh.is_annotation]
    if len(ann_headers) != 1:
        issues.append(f"Expected 1 annotations channel, found {len(ann_headers)}")
    else:
        ah = ann_headers[0]
        if ah.label != expected_ann_lbl:
            issues.append(f"Annotation label {ah.label!r} != {expected_ann_lbl!r}")
        if (ah.digital_min, ah.digital_max) != (expected_ann_dmin, expected_ann_dmax):
            issues.append(
                f"Annotation digital bounds {(ah.digital_min, ah.digital_max)} != {(expected_ann_dmin, expected_ann_dmax)}"
            )
        if ah.physical_min == ah.physical_max:
            issues.append("Annotation physical_min == physical_max")
        if ah.transducer or ah.physical_dimension or ah.prefiltering or ah.reserved:
            issues.append("Annotation transducer/unit/prefiltering/reserved must be blank spaces")

    for sh in parsed.signal_headers:
        if sh.physical_min >= sh.physical_max:
            issues.append(f"Signal {sh.label!r} has physical_min >= physical_max")
        if sh.digital_min >= sh.digital_max:
            issues.append(f"Signal {sh.label!r} has digital_min >= digital_max")

    # Verify timekeeping TALs across every data record
    body_arr = np.frombuffer(memoryview(raw)[hdr_bytes:], dtype=np.uint8).reshape(
        parsed.num_data_records, rec_bytes
    )
    ann_byte_offset = sum(
        sh.samples_per_record * bps for sh in parsed.signal_headers if not sh.is_annotation
    )
    ann_byte_width = ann_headers[0].samples_per_record * bps if ann_headers else 0
    prev_tk: float | None = None
    for rec_i in range(parsed.num_data_records):
        ann_slab = body_arr[rec_i, ann_byte_offset : ann_byte_offset + ann_byte_width].tobytes()
        tk, _ = _parse_record_tals(ann_slab)
        if tk is None:
            issues.append(f"Missing timekeeping TAL in data record {rec_i}")
            break
        if rec_i == 0 and not (0.0 <= tk < 1.0):
            issues.append(f"Record 0 subsecond timekeeping onset {tk} must be in [0, 1)")
        if prev_tk is not None and reserved.endswith("+C"):
            if abs((tk - prev_tk) - parsed.record_duration_s) > 1e-5:
                issues.append(
                    f"Continuous record {rec_i} onset delta {tk - prev_tk} != duration {parsed.record_duration_s}"
                )
                break
        prev_tk = tk

    return issues


# ---------------------------------------------------------------------------
# Multi-Format Replay Loaders (`.bdf`, `.edf`, `.csv`, and Universal Dispatcher)
# ---------------------------------------------------------------------------


def _unit_to_uv_scale(unit: str) -> float:
    u = unit.strip().replace("\u00b5", "u").replace("\u03bc", "u")
    if u in ("uV", "uv", ""):
        return 1.0
    if u in ("mV", "mv"):
        return 1000.0
    if u in ("V", "v"):
        return 1_000_000.0
    if u in ("nV", "nv"):
        return 1e-3
    return 1.0


def _parse_tal_event_fields(description: str) -> dict[str, Any]:
    """Extract structured Studio / Doodle Jump event fields from a TAL description string."""
    raw = description.strip()
    phase = raw
    condition = "ANNOTATION"
    detail = ""

    m_head = re.match(
        r"^([A-Z][A-Z0-9_]{2,})(?:\s*\(([^)]+)\))?(?::\s*(.*))?$",
        raw,
    )
    if m_head:
        phase = m_head.group(1).strip()
        if m_head.group(2):
            condition = m_head.group(2).strip()
        if m_head.group(3):
            detail = m_head.group(3).strip()

    extra: dict[str, Any] = {}
    if detail:
        m_btn = re.search(r'button="([^"]+)"', detail)
        if m_btn:
            extra["button_label"] = m_btn.group(1)
        m_pid = re.search(r"\bparticipant=([^\s]+)", detail)
        if m_pid:
            extra["participant_id"] = m_pid.group(1)
        m_att = re.search(r"\battempt=(\d+)", detail)
        if m_att:
            extra["condition_attempt"] = int(m_att.group(1))
        m_dist = re.search(r"\bdistance(?:_m)?=([0-9]+(?:\.[0-9]+)?)", detail)
        if m_dist:
            extra["distance_m"] = float(m_dist.group(1))
        m_iz = re.search(r"\bin_zone_pct=([0-9]+(?:\.[0-9]+)?)", detail)
        if m_iz:
            extra["in_zone_pct"] = float(m_iz.group(1))
        m_bp = re.search(r"\bboost_pulse_count=(\d+)", detail)
        if m_bp:
            extra["boost_pulse_count"] = int(m_bp.group(1))
    if condition.upper() in ("WITHOUT_AID", "WITH_AID"):
        extra["trial_condition"] = condition.lower()

    return {
        "phase": phase,
        "condition": condition,
        "detail": detail,
        "raw_description": raw,
        **extra,
    }


def read_bdf_edf_as_session(
    path: Path | str,
    *,
    target_sample_rate_hz: float | None = None,
) -> GtegSession:
    """Load any BDF/BDF+ or EDF/EDF+ file into a 17-channel :class:`GtegSession` for replay."""
    src = Path(path).expanduser().resolve()
    parsed = read_bdf_edf(src)
    if parsed.record_duration_s <= 0.0:
        raise ValueError(f"Invalid record duration {parsed.record_duration_s} in {src.name}")

    non_ann = [sh for sh in parsed.signal_headers if not sh.is_annotation]
    if not non_ann:
        raise ValueError(f"“{src.name}” contains no signal channels.")

    # Identify EEG & telemetry channels and verify uniform EEG sampling rate
    eeg_map: dict[int, tuple[str, BdfEdfSignalHeader]] = {}
    tel_map: dict[int, tuple[str, BdfEdfSignalHeader]] = {}
    unmatched_eeg_candidates: list[tuple[str, BdfEdfSignalHeader]] = []

    sig_keys = list(parsed.signals.keys())
    for key, sh in zip(sig_keys, non_ann):
        norm = sh.label.strip().lower()
        if norm in _EEG_LABEL_LOOKUP and _EEG_LABEL_LOOKUP[norm] not in eeg_map:
            eeg_map[_EEG_LABEL_LOOKUP[norm]] = (key, sh)
        elif norm in _TELEMETRY_LABEL_LOOKUP and _TELEMETRY_LABEL_LOOKUP[norm] not in tel_map:
            tel_map[_TELEMETRY_LABEL_LOOKUP[norm]] = (key, sh)
        else:
            unmatched_eeg_candidates.append((key, sh))

    # Fallback for external BDF/EDF files with non-Unicorn 10-20 montage labels: fill open EEG slots in order
    cand_iter = iter(unmatched_eeg_candidates)
    for slot in range(8):
        if slot not in eeg_map:
            nxt = next(cand_iter, None)
            if nxt is not None:
                eeg_map[slot] = nxt

    if not eeg_map:
        raise ValueError(f"“{src.name}” contains no recognizable EEG channels.")

    first_sh = next(iter(eeg_map.values()))[1]
    fs = float(first_sh.samples_per_record) / float(parsed.record_duration_s)
    total_samples = parsed.num_data_records * first_sh.samples_per_record

    # Check sidecar or `end_of_data` TAL annotation to trim final-record padding accurately
    real_samples = total_samples
    sidecar_meta: dict[str, Any] = {}
    sidecar_cand = sidecar_path_for(src)
    if sidecar_cand.is_file():
        try:
            sc_raw = json.loads(sidecar_cand.read_text(encoding="utf-8"))
            if isinstance(sc_raw, dict):
                exp_n = sc_raw.get("exported_samples")
                if isinstance(exp_n, int) and 0 < exp_n <= total_samples:
                    real_samples = exp_n
                sidecar_meta = sc_raw
        except Exception:  # noqa: BLE001
            sidecar_meta = {}

    for ann in parsed.annotations:
        if ann.description.strip().lower() == "end_of_data":
            trim_idx = int(round(ann.onset_s * fs))
            if 0 < trim_idx <= total_samples:
                real_samples = min(real_samples, trim_idx)

    raw_17 = np.zeros((real_samples, 17), dtype=np.float32)
    raw_17[:, 14] = np.nan  # missing battery default
    raw_17[:, 15] = np.arange(real_samples, dtype=np.uint32).astype(np.float32)
    raw_17[:, 16] = 1.0

    for slot, (key, sh) in eeg_map.items():
        ch_data = parsed.signals[key]
        if len(ch_data) != total_samples:
            # Resample auxiliary rate mismatch cleanly onto the EEG sample grid via linear interpolation
            x_src = np.linspace(0.0, 1.0, num=max(1, len(ch_data)), endpoint=False)
            x_dst = np.linspace(0.0, 1.0, num=total_samples, endpoint=False)
            ch_data = np.interp(x_dst, x_src, ch_data)
        scale = _unit_to_uv_scale(sh.physical_dimension)
        raw_17[:, slot] = (ch_data[:real_samples] * scale).astype(np.float32)

    for tel_slot, (key, sh) in tel_map.items():
        ch_data = parsed.signals[key]
        if len(ch_data) != total_samples:
            x_src = np.linspace(0.0, 1.0, num=max(1, len(ch_data)), endpoint=False)
            x_dst = np.linspace(0.0, 1.0, num=total_samples, endpoint=False)
            ch_data = np.interp(x_dst, x_src, ch_data)
        sliced = ch_data[:real_samples].astype(np.float32)
        if tel_slot == 6:
            sliced = np.where((sliced >= 0.0) & (sliced <= 100.0), sliced, np.nan).astype(np.float32)
        raw_17[:, 8 + tel_slot] = sliced

    # Re-apply gap / dropout annotations to `validation` column (col 16) and collect events
    events: list[dict[str, Any]] = []
    ev_id = 0
    for ann in parsed.annotations:
        desc_low = ann.description.strip().lower()
        s0 = max(0, min(real_samples, int(round(ann.onset_s * fs))))
        s1 = max(s0, min(real_samples, int(round((ann.onset_s + ann.duration_s) * fs))))
        if desc_low in ("gap", "dropout"):
            if s1 > s0:
                raw_17[s0:s1, 16] = 0.0
            continue
        if desc_low == "end_of_data":
            continue
        ev_id += 1
        parsed_ev = _parse_tal_event_fields(ann.description)
        events.append(
            {
                "event_id": ev_id,
                **parsed_ev,
                "block_index": 0,
                "scheduled_elapsed_s": None,
                "actual_elapsed_s": ann.onset_s,
                "duration_s": ann.duration_s,
                "mono_s": ann.onset_s,
                "wall_utc_iso": (
                    parsed.start_datetime_utc + dt.timedelta(seconds=ann.onset_s)
                ).isoformat(timespec="milliseconds"),
                "sample_index": s0,
                "hardware_counter": s0,
                "cue_sound": "",
                "cue_speech": "",
            }
        )

    orig_fs = fs
    if (
        target_sample_rate_hz is not None
        and math.isfinite(float(target_sample_rate_hz))
        and float(target_sample_rate_hz) > 0.0
        and abs(fs - float(target_sample_rate_hz)) > 1e-3
        and real_samples >= 2
    ):
        dst_fs = float(target_sample_rate_hz)
        dur_s = float(real_samples) / fs
        dst_samples = max(1, int(round(dur_s * dst_fs)))
        t_src = np.arange(real_samples, dtype=np.float64) / fs
        t_dst = np.arange(dst_samples, dtype=np.float64) / dst_fs
        resampled = np.zeros((dst_samples, 17), dtype=np.float32)
        resampled[:, 14] = np.nan
        for col_i in range(15):
            col_v = raw_17[:, col_i].astype(np.float64)
            if np.all(np.isnan(col_v)):
                resampled[:, col_i] = np.nan
            elif np.any(np.isnan(col_v)):
                valid_m = np.isfinite(col_v)
                if np.any(valid_m):
                    resampled[:, col_i] = np.interp(t_dst, t_src[valid_m], col_v[valid_m]).astype(np.float32)
                else:
                    resampled[:, col_i] = np.nan
            else:
                resampled[:, col_i] = np.interp(t_dst, t_src, col_v).astype(np.float32)
        nearest_src = np.clip(np.round(t_dst * fs).astype(int), 0, real_samples - 1)
        resampled[:, 15] = np.arange(dst_samples, dtype=np.uint32).astype(np.float32)
        resampled[:, 16] = raw_17[nearest_src, 16]
        raw_17 = resampled
        real_samples = dst_samples
        fs = dst_fs
        for ev_item in events:
            s_mapped = max(0, min(real_samples, int(round(float(ev_item["actual_elapsed_s"]) * fs))))
            ev_item["sample_index"] = s_mapped
            ev_item["hardware_counter"] = s_mapped

    counters_u32 = np.arange(real_samples, dtype=np.uint32)
    idx_f64 = np.arange(real_samples, dtype=np.float64)
    timestamps = np.column_stack((idx_f64 // 10, idx_f64 / fs))

    unpreserved = sidecar_meta.get("unpreserved_gteg_metadata")
    unp = unpreserved if isinstance(unpreserved, Mapping) else {}
    src_mode = str(unp.get("source_mode") or "live_bluetooth")
    dev_meta = unp.get("device") if isinstance(unp.get("device"), Mapping) else {"model": "Unicorn Hybrid Black", "serial": None}

    manifest: dict[str, Any] = {
        "format": "gteg",
        "version": "1.0",
        "imported_from_format": parsed.format,
        "original_sample_rate_hz": orig_fs,
        "start_mono_s": 0.0,
        "created_utc_iso": parsed.start_datetime_utc.isoformat(timespec="milliseconds"),
        "start_wall_utc_iso": parsed.start_datetime_utc.isoformat(timespec="milliseconds"),
        "source_mode": src_mode,
        "acquisition_source": unp.get("acquisition_source"),
        "test_signal": bool(unp.get("test_signal", False)),
        "device": dict(dev_meta),
        "sample_rate_hz": fs,
        "channel_names": list(CHANNEL_NAMES),
        "montage_eeg": list(MONTAGE_EEG),
        "sample_count": real_samples,
    }
    return GtegSession(
        manifest=manifest,
        raw_eeg=raw_17,
        timestamps=timestamps,
        events=events,
        counters_u32=counters_u32,
    )


def read_csv_as_session(
    path: Path | str,
    *,
    default_sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
) -> GtegSession:
    """Load a studio `--record` CSV, run-dir `raw_eeg.csv`, or 8-channel EEG CSV into `GtegSession`."""
    src = Path(path).expanduser().resolve()
    serial: str | None = None
    header_cols: list[str] | None = None
    data_rows: list[list[float]] = []

    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for raw_row in reader:
            if not raw_row:
                continue
            first = raw_row[0].strip()
            if not first and all(not c.strip() for c in raw_row):
                continue
            if first.startswith("#"):
                m_dev = re.match(r"^#\s*device\s*:\s*(.+)$", first, flags=re.I)
                if m_dev:
                    serial = m_dev.group(1).strip() or None
                continue
            if header_cols is None:
                # Detect whether first non-comment row is header or numeric data
                try:
                    _ = [float(c.strip()) for c in raw_row if c.strip()]
                    is_numeric_first = True
                except ValueError:
                    is_numeric_first = False
                if not is_numeric_first:
                    header_cols = [c.strip() for c in raw_row]
                    continue
                header_cols = []
            parsed_vals: list[float] = []
            for cell in raw_row:
                txt = cell.strip()
                if not txt:
                    parsed_vals.append(math.nan)
                else:
                    try:
                        parsed_vals.append(float(txt))
                    except ValueError:
                        parsed_vals.append(math.nan)
            data_rows.append(parsed_vals)

    if not data_rows:
        return GtegSession(
            manifest={
                "format": "gteg",
                "version": "1.0",
                "imported_from_format": "csv",
                "sample_rate_hz": float(default_sample_rate_hz),
                "channel_names": list(CHANNEL_NAMES),
                "montage_eeg": list(MONTAGE_EEG),
                "sample_count": 0,
            },
            raw_eeg=np.empty((0, 17), dtype=np.float32),
            timestamps=np.empty((0, 2), dtype=np.float64),
            events=[],
        )

    n_cols = min(len(r) for r in data_rows)
    if n_cols < 8:
        raise ValueError(f"CSV recording must contain at least 8 EEG columns, found {n_cols} in {src.name}.")
    mat = np.array([r[:n_cols] for r in data_rows], dtype=np.float64)
    n_samples = int(mat.shape[0])

    eeg_cols: dict[int, int] = {}
    tel_cols: dict[int, int] = {}
    time_col: int | None = None
    counter_col: int | None = None
    val_col: int | None = None

    if header_cols:
        for c_i, col_name in enumerate(header_cols[:n_cols]):
            low = col_name.strip().lower()
            if low in ("time", "time_s", "timestamp", "frame_arrival_mono_s", "elapsed_s"):
                if time_col is None:
                    time_col = c_i
            elif low in _EEG_LABEL_LOOKUP and _EEG_LABEL_LOOKUP[low] not in eeg_cols:
                eeg_cols[_EEG_LABEL_LOOKUP[low]] = c_i
            elif low in _TELEMETRY_LABEL_LOOKUP and _TELEMETRY_LABEL_LOOKUP[low] not in tel_cols:
                tel_cols[_TELEMETRY_LABEL_LOOKUP[low]] = c_i
            elif low in ("counter", "sample_counter", "hardware_counter"):
                counter_col = c_i
            elif low in ("validation", "valid", "validation_indicator"):
                val_col = c_i
    else:
        for slot in range(8):
            eeg_cols[slot] = slot

    if len(eeg_cols) < 8:
        raise ValueError(
            f"CSV header in {src.name} is missing Unicorn EEG columns (found {len(eeg_cols)} of 8)."
        )

    fs = float(default_sample_rate_hz)
    if time_col is not None and n_samples >= 4:
        t_vals = mat[:, time_col]
        dt_diffs = np.diff(t_vals)
        pos_diffs = dt_diffs[np.isfinite(dt_diffs) & (dt_diffs > 1e-6)]
        if pos_diffs.size >= 2:
            inferred_fs = 1.0 / float(np.median(pos_diffs))
            if abs(inferred_fs - round(inferred_fs)) < 0.5:
                fs = float(round(inferred_fs))

    raw_17 = np.zeros((n_samples, 17), dtype=np.float32)
    raw_17[:, 14] = np.nan
    for slot in range(8):
        raw_17[:, slot] = mat[:, eeg_cols[slot]].astype(np.float32)
    for t_slot, c_i in tel_cols.items():
        raw_17[:, 8 + t_slot] = mat[:, c_i].astype(np.float32)

    if counter_col is not None:
        c_arr = mat[:, counter_col]
        valid_c = np.isfinite(c_arr) & (c_arr >= 0.0) & (c_arr < float(1 << 32))
        counters_u32 = np.where(valid_c, c_arr, 0.0).astype(np.uint32)
        raw_17[:, 15] = c_arr.astype(np.float32)
    else:
        counters_u32 = np.arange(n_samples, dtype=np.uint32)
        raw_17[:, 15] = counters_u32.astype(np.float32)

    if val_col is not None:
        raw_17[:, 16] = np.where(np.isfinite(mat[:, val_col]), mat[:, val_col], 0.0).astype(np.float32)
    else:
        finite_any = np.any(np.isfinite(raw_17[:, :8]), axis=1)
        raw_17[:, 16] = np.where(finite_any, 1.0, 0.0).astype(np.float32)

    idx_f64 = np.arange(n_samples, dtype=np.float64)
    t_col_arr = (
        np.where(np.isfinite(mat[:, time_col]), mat[:, time_col], idx_f64 / fs)
        if time_col is not None
        else (idx_f64 / fs)
    )
    timestamps = np.column_stack((idx_f64 // 10, t_col_arr))

    manifest: dict[str, Any] = {
        "format": "gteg",
        "version": "1.0",
        "imported_from_format": "csv",
        "source_mode": "live_bluetooth" if serial else "synthetic_test",
        "device": {"model": "Unicorn Hybrid Black", "serial": serial},
        "sample_rate_hz": fs,
        "channel_names": list(CHANNEL_NAMES),
        "montage_eeg": list(MONTAGE_EEG),
        "sample_count": n_samples,
    }
    return GtegSession(
        manifest=manifest,
        raw_eeg=raw_17,
        timestamps=timestamps,
        events=[],
        counters_u32=counters_u32,
    )


def load_any_recording_session(
    path: Path | str,
    *,
    default_sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
    target_sample_rate_hz: float | None = None,
    verify_checksums: bool = True,
) -> tuple[GtegSession, str]:
    """Load `.gteg`, `.bdf`, `.edf`, `.csv`, or any renamed extension by magic bytes into `(GtegSession, fmt)`."""
    src = Path(path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Recording file not found: {src}")

    ext = src.suffix.lower()
    with src.open("rb") as fh:
        head = fh.read(16)

    if ext == ".gteg":
        return read_gteg(src, verify_checksums=verify_checksums), "gteg"
    if ext == ".bdf" or head[:8] == b"\xffBIOSEMI":
        return read_bdf_edf_as_session(src, target_sample_rate_hz=target_sample_rate_hz), "bdf"
    if ext == ".edf" or head[:8] == b"0       ":
        return read_bdf_edf_as_session(src, target_sample_rate_hz=target_sample_rate_hz), "edf"
    if head[:4] == b"PK\x03\x04" or zipfile.is_zipfile(src):
        # Renamed .gteg archive with a custom extension
        with tempfile.TemporaryDirectory(prefix="unicorn-import-") as tmp:
            alias = Path(tmp) / f"{src.stem}.gteg"
            alias.write_bytes(src.read_bytes())
            return read_gteg(alias, verify_checksums=verify_checksums), "gteg"
    if ext == ".csv":
        return read_csv_as_session(src, default_sample_rate_hz=default_sample_rate_hz), "csv"

    # Try CSV text fallback for arbitrary extensions (e.g. `.txt`, `.tsv`, `.dat`, custom extensions)
    try:
        head.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Unsupported binary recording format in “{src.name}” (expected .gteg, .bdf, .edf, or .csv)."
        ) from exc
    return read_csv_as_session(src, default_sample_rate_hz=default_sample_rate_hz), "csv"


# ---------------------------------------------------------------------------
# `gteg-export` Command-Line Interface
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gteg-export",
        description="Export a lossless .gteg Unicorn EEG archive to 24-bit BDF+ or 16-bit EDF+ plus a .export.json sidecar.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to source .gteg recording.",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=SUPPORTED_EXPORT_FORMATS,
        default="bdf",
        help="Target export format: 'bdf' (24-bit BDF+, default) or 'edf' (16-bit EDF+, DC-offset removed).",
    )
    parser.add_argument(
        "--channels",
        choices=SUPPORTED_CHANNEL_MODES,
        default="all",
        help="Channel subset: 'all' (8 EEG + 3 Accel + 3 Gyro + Battery, default) or 'eeg' (8 EEG channels only).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output .bdf/.edf path (default: <input_stem>.<format>).",
    )
    parser.add_argument(
        "--patient",
        default="X X X X",
        help="Optional ASCII patient header string (default: anonymous 'X X X X').",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail instead of replacing an existing output or sidecar file.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 verification on the source .gteg archive.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result = export_gteg(
            args.input,
            args.output,
            fmt=args.fmt,
            channels=args.channels,
            patient=args.patient,
            overwrite=not bool(args.no_overwrite),
            verify_checksums=not bool(args.no_verify),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"gteg-export error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print(
        f"Exported {result.format.upper()}+: {result.output_path} "
        f"({len(result.channel_labels)} channels, {result.exported_samples} samples, "
        f"{result.num_data_records} records, padded={result.padded_samples}, "
        f"gaps={len(result.gaps)}, clipped={result.total_clipped_samples})"
    )
    print(f"Sidecar: {result.sidecar_path}")
    if result.total_clipped_samples > 0:
        nonzero = ", ".join(
            f"{lbl}={cnt}" for lbl, cnt in result.clipped_by_channel.items() if cnt > 0
        )
        print(
            f"WARNING: {result.total_clipped_samples} sample(s) clipped in {result.format.upper()}+ export ({nonzero}). "
            "Use '--format bdf' for lossless 24-bit full-range export.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
