#!/usr/bin/env python3
"""Portable `.gteg` v1.0 ZIP container, lossless run-dir import/export, and replay engine
for 17-channel 250 Hz Unicorn Hybrid Black raw EEG archives.

Archive Layout (`.gteg`, ZIP_DEFLATED, stdlib + numpy only):
    <session_name>.gteg
    ├── manifest.json       # strict RFC-8259 JSON (allow_nan=False) + SHA-256 checksums
    ├── raw_eeg.npy         # float32 (N, 17) unfiltered raw Unicorn channels
    ├── timestamps.npy      # float64 (N, 2) [frame_id, frame_arrival_mono_s]
    ├── events.json         # EO/EC cues + custom game events
    ├── alpha_10hz.npy      # (optional) float64 (M, 8) or structured 10 Hz alpha estimates
    └── game_state.jsonl    # (optional) newline-delimited JSON game-state snapshots

Honesty & Security Contracts:
    - ``raw_eeg.npy``, ``timestamps.npy``, and ``alpha_10hz.npy`` are ALWAYS loaded with
      ``np.load(..., allow_pickle=False)`` and validated for exact shapes/dtypes.
    - ``manifest.json`` stores SHA-256 digests for every other archive member;
      ``read_gteg(..., verify_checksums=True)`` raises ``ValueError`` on any tampering,
      corruption, missing member, or unhashed extra member.
    - ``GtegReplaySource`` (and lazy ``GtegGpypeSource``) strictly expose
      ``is_replay == True``, ``source_label == "REPLAY (.gteg)"``, and
      ``live_bluetooth_acquisition == False`` so replay streams are never misrepresented
      as live Mac Bluetooth acquisition.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
import datetime as dt
import errno
import hashlib
import hmac
import io
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.lib import format as np_format

# ---------------------------------------------------------------------------
# Authoritative `.gteg` v1.0 Format & Run-Directory Schema Constants
# ---------------------------------------------------------------------------

GTEG_FORMAT: str = "gteg"
GTEG_VERSION: str = "1.0"
GTEG_EXTENSION: str = ".gteg"

DEFAULT_SAMPLE_RATE_HZ: float = 250.0
EXPECTED_CHANNEL_COUNT: int = 17
EEG_CHANNEL_COUNT: int = 8
DEFAULT_ADC_RANGE_UV: tuple[float, float] = (-750000.0, 750000.0)

MONTAGE_EEG: tuple[str, ...] = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")

CHANNEL_NAMES: tuple[str, ...] = (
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

RAW_CSV_SENSOR_COLUMNS: tuple[str, ...] = RAW_CSV_COLUMNS[4:]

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

ALPHA_10HZ_COLUMNS: tuple[str, ...] = (
    "segment_id",
    "window_start_sample_index",
    "window_end_sample_index",
    "delta_samples_in_segment",
    "window_end_mono_s",
    "po7_alpha_uv2",
    "oz_alpha_uv2",
    "po8_alpha_uv2",
)

LIVE_ALPHA_CSV_COLUMNS: tuple[str, ...] = (
    "estimate_index",
    *ALPHA_10HZ_COLUMNS,
)

VALID_SOURCE_MODES: tuple[str, ...] = (
    "live_bluetooth",
    "synthetic_test",
    "synthetic_fixture",
)

MONTAGE_PROVENANCE: str = (
    "Unicorn Hybrid Black standard 8-ch cap montage (Fz,C3,Cz,C4,Pz,PO7,Oz,PO8); "
    "firmware reports generic EEG 1..EEG 8; Oz=idx 6 matches lsl_oz.py OZ_INDEX=6"
)

# Archive member filenames
MEMBER_MANIFEST: str = "manifest.json"
MEMBER_RAW_EEG: str = "raw_eeg.npy"
MEMBER_TIMESTAMPS: str = "timestamps.npy"
MEMBER_EVENTS: str = "events.json"
MEMBER_ALPHA_10HZ: str = "alpha_10hz.npy"
MEMBER_GAME_STATE: str = "game_state.jsonl"
MEMBER_COUNTERS: str = "counters.npy"

REQUIRED_MEMBERS: tuple[str, ...] = (
    MEMBER_MANIFEST,
    MEMBER_RAW_EEG,
    MEMBER_TIMESTAMPS,
    MEMBER_EVENTS,
)

_STANDARD_MEMBERS: frozenset[str] = frozenset(
    {
        MEMBER_MANIFEST,
        MEMBER_RAW_EEG,
        MEMBER_TIMESTAMPS,
        MEMBER_EVENTS,
        MEMBER_ALPHA_10HZ,
        MEMBER_GAME_STATE,
        MEMBER_COUNTERS,
    }
)

# Run-directory lossless interchange sidecars
RUN_DIR_MANIFEST_ORIGIN: str = "manifest_origin.json"
RUN_DIR_EVENTS_JSON: str = "events.json"
RUN_DIR_ALPHA_NPY: str = "alpha_10hz.npy"
RUN_DIR_COUNTERS_NPY: str = "counters.npy"

_STREAM_CHUNK_BYTES: int = 1024 * 1024

_RESERVED_MANIFEST_KEYS: frozenset[str] = frozenset(
    {
        "format",
        "version",
        "sample_count",
        "optional_members",
        "sha256",
    }
)

_REPLAY_LABEL: str = "REPLAY (.gteg)"

_GTEG_LOCK_REGISTRY_GUARD = threading.Lock()
_GTEG_PATH_LOCKS: dict[Path, list[Any]] = {}


@contextmanager
def acquire_gteg_lock(gteg_path: Path | str) -> Iterator[int]:
    """Serialize concurrent read-modify-write updates on the same resolved `.gteg` path."""
    resolved = Path(gteg_path).expanduser().resolve(strict=False)
    with _GTEG_LOCK_REGISTRY_GUARD:
        entry = _GTEG_PATH_LOCKS.get(resolved)
        if entry is None:
            entry = [threading.Lock(), 0, 0]
            _GTEG_PATH_LOCKS[resolved] = entry
        entry[1] += 1
        path_lock = entry[0]

    path_lock.acquire()
    try:
        entry[2] += 1
        yield int(entry[2])
    finally:
        path_lock.release()
        with _GTEG_LOCK_REGISTRY_GUARD:
            cur = _GTEG_PATH_LOCKS.get(resolved)
            if cur is entry:
                cur[1] -= 1
                if cur[1] <= 0:
                    _GTEG_PATH_LOCKS.pop(resolved, None)


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON, Numeric Formatting, and Atomic I/O Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso_ms() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def _reject_non_rfc8259_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token!r}")


def _loads_strict_json(raw_text: str, *, context: str) -> Any:
    try:
        return json.loads(raw_text, parse_constant=_reject_non_rfc8259_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid RFC-8259 JSON in {context}: {exc}") from exc


def sanitize_for_json(obj: Any) -> Any:
    """Recursively sanitize Python/NumPy values for strict RFC-8259 JSON (allow_nan=False)."""
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


def _dumps_strict_json(payload: Any, *, indent: int | None = 2) -> str:
    clean = sanitize_for_json(payload)
    if indent is None:
        return json.dumps(clean, allow_nan=False, separators=(",", ":"))
    return json.dumps(clean, indent=indent, allow_nan=False) + "\n"


def _fmt_float32_lossless(val: float) -> str:
    """Format an IEEE-754 float32 scalar with ``%.9g`` for bit-exact decimal round-trip."""
    f = float(np.float32(val))
    return f"{f:.9g}"


def _fmt_int_or_float32(val: float) -> str:
    """Format exact integer counters/flags as ``%.0f``, else lossless float32 ``%.9g``."""
    f = float(np.float32(val))
    if math.isfinite(f) and f.is_integer():
        return f"{0.0 if f == 0.0 else f:.0f}"
    return f"{f:.9g}"


def _fmt_float64_aligned(val: float, decimals: int = 6) -> str:
    """Format float64 with fixed decimals ONLY when bit-exact on parse, else shortest exact repr()."""
    f = float(val)
    if not math.isfinite(f):
        return f"{f:g}"
    rounded = round(f, decimals)
    candidate = f"{0.0 if rounded == 0.0 else rounded:.{decimals}f}"
    if float(candidate) == f and (f != 0.0 or math.copysign(1.0, f) > 0.0):
        return candidate
    return repr(f)


def _fmt_float64_lossless(val: float) -> str:
    """Shortest exact IEEE-754 float64 decimal representation."""
    f = float(val)
    if not math.isfinite(f):
        return f"{f:g}"
    return repr(0.0 if f == 0.0 else f)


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


def _parse_iso_utc(value: str | None) -> dt.datetime | None:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _HashingStreamWriter:
    """Write-only file-like adapter computing SHA-256 incrementally while streaming into a ZIP entry."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._hasher = hashlib.sha256()

    def write(self, data: bytes | bytearray | memoryview) -> int:
        mv = memoryview(data)
        if mv.nbytes == 0:
            return 0
        self._hasher.update(mv)
        written = self._stream.write(mv)
        return mv.nbytes if written is None else int(written)

    def flush(self) -> None:
        self._stream.flush()

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class _HashingStreamReader:
    """Read-only file-like adapter computing SHA-256 incrementally while reading from a ZIP entry."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._hasher = hashlib.sha256()
        self.bytes_read: int = 0

    def read(self, size: int = -1) -> bytes:
        data = self._stream.read(size)
        if data:
            self._hasher.update(data)
            self.bytes_read += len(data)
        return data

    def readline(self, size: int = -1) -> bytes:
        data = self._stream.readline(size)
        if data:
            self._hasher.update(data)
            self.bytes_read += len(data)
        return data

    def drain(self, chunk_bytes: int = _STREAM_CHUNK_BYTES) -> int:
        extra = 0
        while True:
            chunk = self.read(chunk_bytes)
            if not chunk:
                break
            extra += len(chunk)
        return extra

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


def _verify_digest_or_raise(
    member_name: str, actual: str, expected: str | None
) -> None:
    if expected is not None and not hmac.compare_digest(actual, expected.lower()):
        raise ValueError(
            f"SHA-256 checksum mismatch for '{member_name}': "
            f"expected {expected.lower()}, got {actual}"
        )


def _stream_write_npy_to_zip(
    zf: zipfile.ZipFile,
    member_name: str,
    arr: np.ndarray,
    *,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> str:
    """Stream-write ``arr`` as a `.npy` ZIP entry in bounded row chunks while hashing SHA-256."""
    if arr.dtype.hasobject:
        raise ValueError(f"Refusing to serialize object-dtype array for '{member_name}'")
    header_dict = {
        "descr": np_format.dtype_to_descr(arr.dtype),
        "fortran_order": False,
        "shape": tuple(int(d) for d in arr.shape),
    }
    hdr_buf = io.BytesIO()
    try:
        np_format.write_array_header_1_0(hdr_buf, header_dict)
    except ValueError:
        hdr_buf = io.BytesIO()
        np_format.write_array_header_2_0(hdr_buf, header_dict)
    header_bytes = hdr_buf.getvalue()

    total_est = len(header_bytes) + int(arr.nbytes)
    with zf.open(member_name, mode="w", force_zip64=(total_est >= (1 << 31))) as zstream:
        writer = _HashingStreamWriter(zstream)
        writer.write(header_bytes)
        if arr.size > 0:
            if arr.ndim == 0:
                slab = np.ascontiguousarray(arr)
                writer.write(memoryview(slab.reshape(-1).view(np.uint8)))
            else:
                n_rows = int(arr.shape[0])
                row_bytes = max(1, int(arr.nbytes // max(1, n_rows)))
                chunk_rows = max(1, chunk_bytes // row_bytes)
                for start in range(0, n_rows, chunk_rows):
                    slab = arr[start : start + chunk_rows]
                    if not slab.flags.c_contiguous:
                        slab = np.ascontiguousarray(slab)
                    writer.write(memoryview(slab.reshape(-1).view(np.uint8)))
        return writer.hexdigest()


def _stream_write_bytes_to_zip(
    zf: zipfile.ZipFile,
    member_name: str,
    data: bytes | bytearray | memoryview,
    *,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> str:
    mv = memoryview(data).cast("B")
    with zf.open(member_name, mode="w", force_zip64=(mv.nbytes >= (1 << 31))) as zstream:
        writer = _HashingStreamWriter(zstream)
        for off in range(0, mv.nbytes, chunk_bytes):
            writer.write(mv[off : off + chunk_bytes])
        return writer.hexdigest()


def _stream_write_jsonl_to_zip(
    zf: zipfile.ZipFile,
    member_name: str,
    rows: Sequence[Mapping[str, Any]],
) -> str:
    with zf.open(member_name, mode="w") as zstream:
        writer = _HashingStreamWriter(zstream)
        for row in rows:
            line_bytes = (_dumps_strict_json(row, indent=None) + "\n").encode("utf-8")
            writer.write(line_bytes)
        return writer.hexdigest()


def _stream_read_npy_from_zip(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    expected_digest: str | None = None,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> np.ndarray:
    """Stream-read and SHA-256-verify a `.npy` archive member without duplicate BytesIO copies."""
    info = zf.getinfo(member_name)
    with zf.open(member_name, mode="r") as zstream:
        reader = _HashingStreamReader(zstream)
        try:
            version = np_format.read_magic(reader)
            if version == (1, 0):
                shape, fortran_order, dtype = np_format.read_array_header_1_0(reader)
            elif version == (2, 0):
                shape, fortran_order, dtype = np_format.read_array_header_2_0(reader)
            elif version == (3, 0):
                read_hdr = getattr(np_format, "_read_array_header", None)
                if callable(read_hdr):
                    shape, fortran_order, dtype = read_hdr(reader, (3, 0))
                else:
                    shape, fortran_order, dtype = np_format.read_array_header_2_0(reader)
            else:
                raise ValueError(f"Unsupported .npy version {version!r}")
        except Exception as exc:  # noqa: BLE001
            if expected_digest is not None:
                reader.drain(chunk_bytes)
                _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
            raise ValueError(f"Failed to load NumPy array '{member_name}': {exc}") from exc

        if dtype.hasobject:
            if expected_digest is not None:
                reader.drain(chunk_bytes)
                _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
            raise ValueError(
                f"Failed to load NumPy array '{member_name}': "
                "Object arrays cannot be loaded when allow_pickle=False"
            )

        n_elements = 1
        for dim in shape:
            if dim < 0:
                if expected_digest is not None:
                    reader.drain(chunk_bytes)
                    _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
                raise ValueError(
                    f"Failed to load NumPy array '{member_name}': negative shape {shape}"
                )
            n_elements *= int(dim)
        expected_body_bytes = n_elements * int(dtype.itemsize)
        remaining_zip_bytes = int(info.file_size) - reader.bytes_read
        if remaining_zip_bytes != expected_body_bytes:
            if expected_digest is not None:
                reader.drain(chunk_bytes)
                _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
            raise ValueError(
                f"Failed to load NumPy array '{member_name}': "
                f"declared payload {expected_body_bytes} B does not match entry size {remaining_zip_bytes} B"
            )

        order = "F" if fortran_order else "C"
        arr = np.empty(shape, dtype=dtype, order=order)
        if expected_body_bytes > 0:
            byte_view = (
                arr.T.reshape(-1).view(np.uint8)
                if fortran_order
                else arr.reshape(-1).view(np.uint8)
            )
            offset = 0
            while offset < expected_body_bytes:
                to_read = min(chunk_bytes, expected_body_bytes - offset)
                chunk = reader.read(to_read)
                if not chunk:
                    break
                n_got = len(chunk)
                byte_view[offset : offset + n_got] = np.frombuffer(chunk, dtype=np.uint8)
                offset += n_got
            if offset != expected_body_bytes:
                if expected_digest is not None:
                    reader.drain(chunk_bytes)
                    _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
                raise ValueError(
                    f"Failed to load NumPy array '{member_name}': "
                    f"truncated payload ({offset} of {expected_body_bytes} bytes)"
                )

        trailing = reader.drain(chunk_bytes)
        _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
        if trailing > 0:
            raise ValueError(
                f"Failed to load NumPy array '{member_name}': {trailing} unexpected trailing bytes"
            )
        return arr


def _stream_read_bytes_from_zip(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    expected_digest: str | None = None,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> bytes:
    with zf.open(member_name, mode="r") as zstream:
        reader = _HashingStreamReader(zstream)
        chunks: list[bytes] = []
        while True:
            chunk = reader.read(chunk_bytes)
            if not chunk:
                break
            chunks.append(chunk)
        _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
        return b"".join(chunks)


def _stream_read_jsonl_from_zip(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    expected_digest: str | None = None,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with zf.open(member_name, mode="r") as zstream:
        reader = _HashingStreamReader(zstream)
        lineno = 0
        try:
            while True:
                raw_line = reader.readline()
                if not raw_line:
                    break
                lineno += 1
                try:
                    text_line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"{member_name} is not valid UTF-8: {exc}") from exc
                stripped = text_line.strip()
                if not stripped:
                    continue
                item = _loads_strict_json(stripped, context=f"{member_name}:{lineno}")
                if not isinstance(item, dict):
                    raise ValueError(
                        f"{member_name}:{lineno} must be a JSON object, got {type(item).__name__}"
                    )
                records.append(item)
        except ValueError:
            if expected_digest is not None:
                reader.drain(chunk_bytes)
                _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
            raise
        _verify_digest_or_raise(member_name, reader.hexdigest(), expected_digest)
    return records


def _array_to_npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _npy_bytes_to_array(raw: bytes, *, member_name: str) -> np.ndarray:
    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Failed to load NumPy array '{member_name}': {exc}") from exc
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"Archive member '{member_name}' did not decode to an ndarray")
    if arr.dtype.hasobject:
        raise ValueError(f"Archive member '{member_name}' contains disallowed object dtype")
    return arr


def _make_temp_sibling(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _make_temp_sibling(path)
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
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


def _default_adc_ranges() -> dict[str, list[float]]:
    return {ch: [DEFAULT_ADC_RANGE_UV[0], DEFAULT_ADC_RANGE_UV[1]] for ch in MONTAGE_EEG}


def _normalize_adc_ranges(raw_ranges: Any) -> dict[str, list[float]]:
    ranges = _default_adc_ranges()
    if isinstance(raw_ranges, Mapping):
        for ch in MONTAGE_EEG:
            entry = raw_ranges.get(ch)
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                lo, hi = float(entry[0]), float(entry[1])
                if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                    ranges[ch] = [lo, hi]
    return ranges


def _validate_gteg_extension(path: Path) -> None:
    if path.suffix.lower() != GTEG_EXTENSION:
        raise ValueError(
            f"Expected '{GTEG_EXTENSION}' file extension, got '{path.suffix or '<none>'}' ({path})"
        )


def _validate_raw_eeg(raw_eeg: Any) -> np.ndarray:
    arr = np.asarray(raw_eeg)
    if arr.dtype.hasobject:
        raise ValueError("raw_eeg must be a numeric array, not object dtype")
    if arr.ndim != 2 or arr.shape[1] != EXPECTED_CHANNEL_COUNT:
        raise ValueError(
            f"raw_eeg must have shape (N, {EXPECTED_CHANNEL_COUNT}), got {arr.shape}"
        )
    if arr.dtype == np.float32 and arr.flags.c_contiguous:
        return arr
    try:
        out = np.ascontiguousarray(arr, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"raw_eeg could not be converted to float32: {exc}") from exc
    return out


def _validate_timestamps(timestamps: Any, expected_n: int) -> np.ndarray:
    arr = np.asarray(timestamps)
    if arr.dtype.hasobject:
        raise ValueError("timestamps must be a numeric array, not object dtype")
    if arr.ndim != 2 or arr.shape != (expected_n, 2):
        raise ValueError(
            f"timestamps must have shape ({expected_n}, 2), got {arr.shape}"
        )
    if arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr
    try:
        out = np.ascontiguousarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timestamps could not be converted to float64: {exc}") from exc
    return out


def _validate_counters_u32(counters_u32: Any, expected_n: int) -> np.ndarray:
    arr = np.asarray(counters_u32)
    if arr.dtype.hasobject or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError("counters_u32 must be an integer/unsigned 1D array")
    if arr.ndim != 1 or arr.shape != (expected_n,):
        raise ValueError(
            f"counters_u32 must have shape ({expected_n},), got {arr.shape}"
        )
    if arr.dtype == np.uint32 and arr.flags.c_contiguous:
        return arr
    if np.issubdtype(arr.dtype, np.integer):
        if expected_n > 0:
            mn = int(np.min(arr))
            mx = int(np.max(arr))
            if mn < 0 or mx > 0xFFFFFFFF:
                raise ValueError(
                    f"counters_u32 values out of uint32 range [0, 2^32-1]: [{mn}, {mx}]"
                )
        return np.ascontiguousarray(arr, dtype=np.uint32)
    if np.issubdtype(arr.dtype, np.floating):
        if expected_n > 0:
            if not np.all(np.isfinite(arr)):
                raise ValueError("counters_u32 must contain finite integer values")
            if not np.all(arr == np.floor(arr)):
                raise ValueError("counters_u32 must contain integer values")
            mn = float(np.min(arr))
            mx = float(np.max(arr))
            if mn < 0.0 or mx >= float(1 << 32):
                raise ValueError(
                    f"counters_u32 values out of uint32 range [0, 2^32-1]: [{mn}, {mx}]"
                )
        return np.ascontiguousarray(arr, dtype=np.uint32)
    raise ValueError(f"counters_u32 has unsupported dtype {arr.dtype}")


def _validate_extra_members(
    extra_members: Mapping[str, bytes] | None,
) -> dict[str, bytes]:
    if extra_members is None:
        return {}
    if not isinstance(extra_members, Mapping):
        raise ValueError("extra_members must be a mapping of member_name -> bytes")
    cleaned: dict[str, bytes] = {}
    for raw_name, raw_val in extra_members.items():
        if not isinstance(raw_name, str):
            raise ValueError(f"Extra archive member name must be str, got {type(raw_name).__name__}")
        name = raw_name
        if (
            not name
            or "/" in name
            or "\\" in name
            or name in (".", "..")
            or ".." in name
        ):
            raise ValueError(f"Disallowed extra archive member name in .gteg: {name!r}")
        if name in _STANDARD_MEMBERS:
            raise ValueError(f"Extra archive member collides with standard member: {name!r}")
        if isinstance(raw_val, (bytes, bytearray, memoryview)):
            cleaned[name] = bytes(raw_val)
        else:
            raise ValueError(
                f"Extra archive member '{name}' must be bytes-like, got {type(raw_val).__name__}"
            )
    return cleaned


def _validate_events(events: Any) -> list[dict[str, Any]]:
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
        raise ValueError("events must be a sequence of event dicts")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(events):
        if not isinstance(item, Mapping):
            raise ValueError(f"events[{idx}] must be a mapping, got {type(item).__name__}")
        out.append(sanitize_for_json(dict(item)))
    return out


def _validate_alpha_10hz(
    alpha_10hz: Any,
    explicit_columns: Any = None,
) -> tuple[np.ndarray, list[str]]:
    arr = np.asarray(alpha_10hz)
    if arr.dtype.hasobject:
        raise ValueError("alpha_10hz must not have object dtype")

    if arr.dtype.names is not None:
        if arr.ndim != 1:
            raise ValueError(
                f"Structured alpha_10hz array must be 1D, got shape {arr.shape}"
            )
        for fld_name, fld_info in (arr.dtype.fields or {}).items():
            fld_dtype = fld_info[0]
            if (
                fld_dtype.subdtype is not None
                or np.issubdtype(fld_dtype, np.bool_)
                or not (
                    np.issubdtype(fld_dtype, np.floating)
                    or np.issubdtype(fld_dtype, np.integer)
                )
            ):
                raise ValueError(
                    f"Structured alpha_10hz field {fld_name!r} must be a 0D real numeric scalar, "
                    f"got dtype {fld_dtype}"
                )
        cols = [str(name) for name in arr.dtype.names]
        if explicit_columns is not None:
            exp = [str(c) for c in explicit_columns]
            if exp != cols:
                raise ValueError(
                    f"manifest_extra['alpha_10hz_columns'] {exp} does not match "
                    f"structured dtype fields {cols}"
                )
        return np.ascontiguousarray(arr), cols

    if arr.ndim != 2:
        raise ValueError(f"alpha_10hz must be a 2D array (M, K), got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.bool_) or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(
            f"alpha_10hz must have a real numeric dtype (float/int), got {arr.dtype}"
        )
    try:
        out = np.ascontiguousarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha_10hz could not be converted to float64: {exc}") from exc

    ncols = int(out.shape[1])
    if explicit_columns is not None:
        if not isinstance(explicit_columns, Sequence) or isinstance(
            explicit_columns, (str, bytes)
        ):
            raise ValueError("alpha_10hz_columns must be a sequence of column names")
        cols = [str(c) for c in explicit_columns]
        if len(cols) != ncols:
            raise ValueError(
                f"alpha_10hz_columns length ({len(cols)}) does not match "
                f"alpha_10hz width ({ncols})"
            )
    elif ncols == len(ALPHA_10HZ_COLUMNS):
        cols = list(ALPHA_10HZ_COLUMNS)
    elif ncols == len(LIVE_ALPHA_CSV_COLUMNS):
        cols = list(LIVE_ALPHA_CSV_COLUMNS)
    else:
        raise ValueError(
            f"alpha_10hz has {ncols} columns; expected {len(ALPHA_10HZ_COLUMNS)} "
            f"(or pass manifest_extra['alpha_10hz_columns'] explicitly)"
        )
    return out, cols


def _validate_game_state(game_state: Any) -> list[dict[str, Any]]:
    if not isinstance(game_state, Sequence) or isinstance(
        game_state, (str, bytes, bytearray)
    ):
        raise ValueError("game_state must be a sequence of state snapshot dicts")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(game_state):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"game_state[{idx}] must be a mapping, got {type(item).__name__}"
            )
        out.append(sanitize_for_json(dict(item)))
    return out


# ---------------------------------------------------------------------------
# Public Data Container
# ---------------------------------------------------------------------------


@dataclass
class GtegSession:
    """In-memory representation of a validated `.gteg` v1.0 recording archive."""

    manifest: dict[str, Any]
    raw_eeg: np.ndarray
    timestamps: np.ndarray
    events: list[dict[str, Any]]
    alpha_10hz: np.ndarray | None = None
    game_state: list[dict[str, Any]] | None = None
    counters_u32: np.ndarray | None = None
    extra_members: dict[str, bytes] = field(default_factory=dict)

    @property
    def sample_count(self) -> int:
        return int(self.raw_eeg.shape[0])

    @property
    def sample_rate_hz(self) -> float:
        return float(self.manifest.get("sample_rate_hz", DEFAULT_SAMPLE_RATE_HZ))

    @property
    def duration_s(self) -> float:
        return self.sample_count / self.sample_rate_hz

    @property
    def channel_names(self) -> tuple[str, ...]:
        return tuple(self.manifest.get("channel_names", CHANNEL_NAMES))

    @property
    def montage_eeg(self) -> tuple[str, ...]:
        return tuple(self.manifest.get("montage_eeg", MONTAGE_EEG))

    @property
    def source_mode(self) -> str:
        return str(self.manifest.get("source_mode", "synthetic_test"))

    @property
    def alpha_10hz_columns(self) -> tuple[str, ...] | None:
        cols = self.manifest.get("alpha_10hz_columns")
        return tuple(cols) if cols is not None else None


# ---------------------------------------------------------------------------
# Core Container I/O: write_gteg & read_gteg
# ---------------------------------------------------------------------------


def write_gteg(
    out_path: Path | str,
    raw_eeg: np.ndarray,
    timestamps: np.ndarray,
    events: Sequence[Mapping[str, Any]],
    *,
    manifest_extra: Mapping[str, Any] | None = None,
    alpha_10hz: np.ndarray | None = None,
    game_state: Sequence[Mapping[str, Any]] | None = None,
    counters_u32: np.ndarray | None = None,
    extra_members: Mapping[str, bytes] | None = None,
) -> Path:
    """Validate arrays/metadata, stream-write members with incremental SHA-256, and atomically replace `.gteg`."""
    target = Path(out_path)
    _validate_gteg_extension(target)

    raw_arr = _validate_raw_eeg(raw_eeg)
    n_samples = int(raw_arr.shape[0])
    ts_arr = _validate_timestamps(timestamps, n_samples)
    clean_events = _validate_events(events)
    counters_arr = (
        _validate_counters_u32(counters_u32, n_samples)
        if counters_u32 is not None
        else None
    )
    clean_extra_members = _validate_extra_members(extra_members)

    extra: dict[str, Any] = dict(manifest_extra) if manifest_extra is not None else {}

    # Validate optional alpha_10hz and game_state
    alpha_arr: np.ndarray | None = None
    alpha_cols: list[str] | None = None
    if alpha_10hz is not None:
        alpha_arr, alpha_cols = _validate_alpha_10hz(
            alpha_10hz,
            explicit_columns=extra.get("alpha_10hz_columns"),
        )

    clean_game_state: list[dict[str, Any]] | None = None
    if game_state is not None:
        clean_game_state = _validate_game_state(game_state)

    # Validate core manifest metadata (honest defaults: never default to live_bluetooth)
    source_mode = str(extra.get("source_mode", "synthetic_test"))
    if source_mode not in VALID_SOURCE_MODES:
        raise ValueError(
            f"Invalid source_mode={source_mode!r}; expected one of {VALID_SOURCE_MODES}"
        )

    sample_rate_hz = float(extra.get("sample_rate_hz", DEFAULT_SAMPLE_RATE_HZ))
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError(f"sample_rate_hz must be finite and > 0, got {sample_rate_hz}")

    channel_names_raw = extra.get("channel_names", list(CHANNEL_NAMES))
    if (
        not isinstance(channel_names_raw, Sequence)
        or isinstance(channel_names_raw, (str, bytes))
        or len(channel_names_raw) != EXPECTED_CHANNEL_COUNT
    ):
        raise ValueError(
            f"channel_names must be a sequence of {EXPECTED_CHANNEL_COUNT} channel labels"
        )
    channel_names = [str(c) for c in channel_names_raw]

    montage_raw = extra.get("montage_eeg", list(MONTAGE_EEG))
    if (
        not isinstance(montage_raw, Sequence)
        or isinstance(montage_raw, (str, bytes))
        or len(montage_raw) != EEG_CHANNEL_COUNT
    ):
        raise ValueError(
            f"montage_eeg must be a sequence of {EEG_CHANNEL_COUNT} EEG labels"
        )
    montage_eeg = [str(c) for c in montage_raw]

    created_utc_iso = str(extra.get("created_utc_iso") or _utc_now_iso_ms())

    # Device block
    device_meta: dict[str, Any] = {
        "serial": "UNKNOWN",
        "firmware_version": None,
        "device_version": None,
        "adc_ranges": _default_adc_ranges(),
    }
    if isinstance(extra.get("device"), Mapping):
        for k, v in extra["device"].items():
            if k == "adc_ranges":
                device_meta["adc_ranges"] = _normalize_adc_ranges(v)
            else:
                device_meta[str(k)] = sanitize_for_json(v)
        # Support alias serial_number if caller used metadata_qc.json naming
        if (
            device_meta.get("serial") in (None, "", "UNKNOWN")
            and extra["device"].get("serial_number")
        ):
            device_meta["serial"] = str(extra["device"]["serial_number"])

    # Timing anchors
    start_mono_s = extra.get("start_mono_s")
    if start_mono_s is None and n_samples > 0:
        t0 = float(ts_arr[0, 1])
        start_mono_s = t0 if math.isfinite(t0) else None
    elif start_mono_s is not None:
        t0 = float(start_mono_s)
        start_mono_s = t0 if math.isfinite(t0) else None

    start_wall_utc_iso = extra.get("start_wall_utc_iso")
    if start_wall_utc_iso is None:
        start_wall_utc_iso = created_utc_iso
    else:
        start_wall_utc_iso = str(start_wall_utc_iso)

    # Video archive block
    video_meta: dict[str, Any] = {
        "screen_mp4": None,
        "replay_mp4": None,
        "video_start_mono_s": None,
        "video_start_wall_utc_iso": None,
    }
    if isinstance(extra.get("video"), Mapping):
        for k, v in extra["video"].items():
            video_meta[str(k)] = sanitize_for_json(v)

    # Build manifest skeleton (sha256 populated while streaming payload members directly into ZIP)
    optional_members_block: dict[str, bool] = {
        "alpha_10hz": alpha_arr is not None,
        "game_state": clean_game_state is not None,
    }
    if counters_arr is not None:
        optional_members_block["counters_u32"] = True

    manifest: dict[str, Any] = {
        "format": GTEG_FORMAT,
        "version": GTEG_VERSION,
        "created_utc_iso": created_utc_iso,
        "source_mode": source_mode,
        "device": device_meta,
        "sample_rate_hz": sample_rate_hz,
        "channel_names": channel_names,
        "montage_eeg": montage_eeg,
        "sample_count": n_samples,
        "start_wall_utc_iso": start_wall_utc_iso,
        "start_mono_s": start_mono_s,
        "video": video_meta,
        "optional_members": optional_members_block,
        "alpha_10hz_columns": alpha_cols,
        "sha256": {},
    }

    # Preserve any non-reserved custom metadata keys from manifest_extra
    handled_keys = {
        "created_utc_iso",
        "source_mode",
        "device",
        "sample_rate_hz",
        "channel_names",
        "montage_eeg",
        "start_wall_utc_iso",
        "start_mono_s",
        "video",
        "alpha_10hz_columns",
        *_RESERVED_MANIFEST_KEYS,
    }
    for key, val in extra.items():
        skey = str(key)
        if skey not in handled_keys:
            manifest[skey] = sanitize_for_json(val)

    # Validate manifest JSON serializability before touching disk
    _dumps_strict_json(manifest, indent=2)
    events_bytes = _dumps_strict_json(clean_events, indent=2).encode("utf-8")

    # Atomic write: stream payload members into sibling temp ZIP while hashing incrementally + fsync + os.replace
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _make_temp_sibling(target)
    try:
        with open(tmp_path, "wb") as raw_fh:
            with zipfile.ZipFile(
                raw_fh, mode="w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                sha256_map: dict[str, str] = {}
                sha256_map[MEMBER_RAW_EEG] = _stream_write_npy_to_zip(
                    zf, MEMBER_RAW_EEG, raw_arr
                )
                sha256_map[MEMBER_TIMESTAMPS] = _stream_write_npy_to_zip(
                    zf, MEMBER_TIMESTAMPS, ts_arr
                )
                sha256_map[MEMBER_EVENTS] = _stream_write_bytes_to_zip(
                    zf, MEMBER_EVENTS, events_bytes
                )
                if counters_arr is not None:
                    sha256_map[MEMBER_COUNTERS] = _stream_write_npy_to_zip(
                        zf, MEMBER_COUNTERS, counters_arr
                    )
                if alpha_arr is not None:
                    sha256_map[MEMBER_ALPHA_10HZ] = _stream_write_npy_to_zip(
                        zf, MEMBER_ALPHA_10HZ, alpha_arr
                    )
                if clean_game_state is not None:
                    sha256_map[MEMBER_GAME_STATE] = _stream_write_jsonl_to_zip(
                        zf, MEMBER_GAME_STATE, clean_game_state
                    )
                for extra_name in sorted(clean_extra_members):
                    sha256_map[extra_name] = _stream_write_bytes_to_zip(
                        zf, extra_name, clean_extra_members[extra_name]
                    )

                manifest["sha256"] = sha256_map
                manifest_bytes = _dumps_strict_json(manifest, indent=2).encode("utf-8")
                zf.writestr(MEMBER_MANIFEST, manifest_bytes)
            raw_fh.flush()
            os.fsync(raw_fh.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return target


def read_gteg(
    gteg_path: Path | str,
    *,
    verify_checksums: bool = True,
) -> GtegSession:
    """Read and validate a `.gteg` v1.0 ZIP archive into a :class:`GtegSession`.

    Raises
    ------
    FileNotFoundError
        If ``gteg_path`` does not exist.
    ValueError
        If extension, ZIP integrity, manifest schema/version, SHA-256 digests,
        array shapes/dtypes, or JSON payloads are invalid or tampered.
    """
    path = Path(gteg_path)
    if not path.exists():
        raise FileNotFoundError(f".gteg file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a .gteg file, got non-file path: {path}")
    _validate_gteg_extension(path)

    try:
        with zipfile.ZipFile(path, mode="r") as zf:
            names = zf.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate archive member names detected in {path}")
            for name in names:
                if (
                    not name
                    or "/" in name
                    or "\\" in name
                    or name in (".", "..")
                    or ".." in name
                ):
                    raise ValueError(f"Disallowed archive member path in .gteg: {name!r}")

            name_set = set(names)
            missing_req = [m for m in REQUIRED_MEMBERS if m not in name_set]
            if missing_req:
                raise ValueError(
                    f"Missing required .gteg archive member(s): {', '.join(missing_req)}"
                )

            # Parse & validate manifest.json FIRST before reading bulk array payloads
            raw_manifest_bytes = zf.read(MEMBER_MANIFEST)
            try:
                manifest_text = raw_manifest_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"manifest.json is not valid UTF-8: {exc}") from exc

            manifest = _loads_strict_json(manifest_text, context=MEMBER_MANIFEST)
            if not isinstance(manifest, dict):
                raise ValueError("manifest.json must be a JSON object")

            if manifest.get("format") != GTEG_FORMAT:
                raise ValueError(
                    f"Unsupported archive format: {manifest.get('format')!r} (expected {GTEG_FORMAT!r})"
                )
            if manifest.get("version") != GTEG_VERSION:
                raise ValueError(
                    f"Unsupported .gteg version: {manifest.get('version')!r} (expected {GTEG_VERSION!r})"
                )

            source_mode = manifest.get("source_mode")
            if source_mode not in VALID_SOURCE_MODES:
                raise ValueError(
                    f"Invalid manifest source_mode={source_mode!r}; expected one of {VALID_SOURCE_MODES}"
                )

            sample_rate_hz = manifest.get("sample_rate_hz")
            if (
                isinstance(sample_rate_hz, bool)
                or not isinstance(sample_rate_hz, (int, float))
                or not math.isfinite(float(sample_rate_hz))
                or float(sample_rate_hz) <= 0.0
            ):
                raise ValueError(f"Invalid manifest sample_rate_hz: {sample_rate_hz!r}")

            sample_count = manifest.get("sample_count")
            if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
                raise ValueError(f"Invalid manifest sample_count: {sample_count!r}")

            channel_names = manifest.get("channel_names")
            if (
                not isinstance(channel_names, list)
                or len(channel_names) != EXPECTED_CHANNEL_COUNT
                or not all(isinstance(c, str) for c in channel_names)
            ):
                raise ValueError(
                    f"manifest.channel_names must be a list of {EXPECTED_CHANNEL_COUNT} strings"
                )

            montage_eeg = manifest.get("montage_eeg")
            if (
                not isinstance(montage_eeg, list)
                or len(montage_eeg) != EEG_CHANNEL_COUNT
                or not all(isinstance(c, str) for c in montage_eeg)
            ):
                raise ValueError(
                    f"manifest.montage_eeg must be a list of {EEG_CHANNEL_COUNT} strings"
                )

            if not isinstance(manifest.get("device"), dict):
                raise ValueError("manifest.device must be a JSON object")
            if not isinstance(manifest.get("video"), dict):
                raise ValueError("manifest.video must be a JSON object")

            opt = manifest.get("optional_members")
            if (
                not isinstance(opt, dict)
                or not isinstance(opt.get("alpha_10hz"), bool)
                or not isinstance(opt.get("game_state"), bool)
            ):
                raise ValueError(
                    "manifest.optional_members must declare boolean 'alpha_10hz' and 'game_state'"
                )

            has_alpha_member = MEMBER_ALPHA_10HZ in name_set
            has_game_member = MEMBER_GAME_STATE in name_set
            has_counters_member = MEMBER_COUNTERS in name_set
            if opt["alpha_10hz"] != has_alpha_member:
                raise ValueError(
                    f"manifest optional_members.alpha_10hz={opt['alpha_10hz']} disagrees with "
                    f"archive member presence ({has_alpha_member})"
                )
            if opt["game_state"] != has_game_member:
                raise ValueError(
                    f"manifest optional_members.game_state={opt['game_state']} disagrees with "
                    f"archive member presence ({has_game_member})"
                )
            if "counters_u32" in opt:
                if not isinstance(opt["counters_u32"], bool):
                    raise ValueError("manifest.optional_members.counters_u32 must be a boolean")
                if opt["counters_u32"] != has_counters_member:
                    raise ValueError(
                        f"manifest optional_members.counters_u32={opt['counters_u32']} disagrees with "
                        f"archive member presence ({has_counters_member})"
                    )

            # Validate SHA-256 member set & digest format up front before bulk streaming
            sha_expected: dict[str, str | None] = {}
            if verify_checksums:
                sha_map = manifest.get("sha256")
                if not isinstance(sha_map, dict):
                    raise ValueError("manifest.sha256 must be a JSON object")
                expected_members = {name for name in name_set if name != MEMBER_MANIFEST}
                declared_members = set(sha_map.keys())
                if expected_members != declared_members:
                    missing_hash = sorted(expected_members - declared_members)
                    extra_hash = sorted(declared_members - expected_members)
                    raise ValueError(
                        "manifest.sha256 member mismatch "
                        f"(unhashed={missing_hash}, missing_from_zip={extra_hash})"
                    )
                for member_name in sorted(expected_members):
                    expected_digest = sha_map[member_name]
                    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
                        raise ValueError(
                            f"Invalid SHA-256 hex digest in manifest for '{member_name}': {expected_digest!r}"
                        )
                    sha_expected[member_name] = expected_digest
            else:
                for member_name in name_set:
                    if member_name != MEMBER_MANIFEST:
                        sha_expected[member_name] = None

            # Stream-decode & SHA-256-verify raw_eeg.npy & timestamps.npy with allow_pickle=False
            raw_eeg = _stream_read_npy_from_zip(
                zf,
                MEMBER_RAW_EEG,
                expected_digest=sha_expected.get(MEMBER_RAW_EEG),
            )
            if raw_eeg.dtype != np.float32:
                raise ValueError(
                    f"{MEMBER_RAW_EEG} must have dtype float32, got {raw_eeg.dtype}"
                )
            if raw_eeg.ndim != 2 or raw_eeg.shape != (sample_count, EXPECTED_CHANNEL_COUNT):
                raise ValueError(
                    f"{MEMBER_RAW_EEG} shape mismatch: expected ({sample_count}, {EXPECTED_CHANNEL_COUNT}), "
                    f"got {raw_eeg.shape}"
                )

            timestamps = _stream_read_npy_from_zip(
                zf,
                MEMBER_TIMESTAMPS,
                expected_digest=sha_expected.get(MEMBER_TIMESTAMPS),
            )
            if timestamps.dtype != np.float64:
                raise ValueError(
                    f"{MEMBER_TIMESTAMPS} must have dtype float64, got {timestamps.dtype}"
                )
            if timestamps.ndim != 2 or timestamps.shape != (sample_count, 2):
                raise ValueError(
                    f"{MEMBER_TIMESTAMPS} shape mismatch: expected ({sample_count}, 2), "
                    f"got {timestamps.shape}"
                )

            # Decode & SHA-256-verify events.json
            events_bytes = _stream_read_bytes_from_zip(
                zf,
                MEMBER_EVENTS,
                expected_digest=sha_expected.get(MEMBER_EVENTS),
            )
            try:
                events_text = events_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{MEMBER_EVENTS} is not valid UTF-8: {exc}") from exc
            events = _loads_strict_json(events_text, context=MEMBER_EVENTS)
            if not isinstance(events, list) or not all(isinstance(ev, dict) for ev in events):
                raise ValueError(f"{MEMBER_EVENTS} must be a JSON list of event objects")

            # Optional lossless uint32 counters.npy (100% backwards-compatible when absent)
            counters_u32: np.ndarray | None = None
            if has_counters_member:
                counters_u32 = _stream_read_npy_from_zip(
                    zf,
                    MEMBER_COUNTERS,
                    expected_digest=sha_expected.get(MEMBER_COUNTERS),
                )
                if counters_u32.dtype != np.uint32:
                    raise ValueError(
                        f"{MEMBER_COUNTERS} must have dtype uint32, got {counters_u32.dtype}"
                    )
                if counters_u32.ndim != 1 or counters_u32.shape != (sample_count,):
                    raise ValueError(
                        f"{MEMBER_COUNTERS} shape mismatch: expected ({sample_count},), "
                        f"got {counters_u32.shape}"
                    )

            # Optional alpha_10hz.npy
            alpha_10hz: np.ndarray | None = None
            if has_alpha_member:
                alpha_10hz = _stream_read_npy_from_zip(
                    zf,
                    MEMBER_ALPHA_10HZ,
                    expected_digest=sha_expected.get(MEMBER_ALPHA_10HZ),
                )
                alpha_cols = manifest.get("alpha_10hz_columns")
                if alpha_10hz.dtype.names is not None:
                    if alpha_10hz.ndim != 1:
                        raise ValueError(
                            f"Structured {MEMBER_ALPHA_10HZ} must be 1D, got {alpha_10hz.shape}"
                        )
                    for fld_name, fld_info in (alpha_10hz.dtype.fields or {}).items():
                        fld_dtype = fld_info[0]
                        if (
                            fld_dtype.subdtype is not None
                            or np.issubdtype(fld_dtype, np.bool_)
                            or not (
                                np.issubdtype(fld_dtype, np.floating)
                                or np.issubdtype(fld_dtype, np.integer)
                            )
                        ):
                            raise ValueError(
                                f"Structured {MEMBER_ALPHA_10HZ} field {fld_name!r} must be a 0D real numeric scalar, "
                                f"got dtype {fld_dtype}"
                            )
                    if alpha_cols is not None and list(alpha_cols) != list(alpha_10hz.dtype.names):
                        raise ValueError(
                            f"manifest.alpha_10hz_columns {alpha_cols} mismatches structured fields "
                            f"{list(alpha_10hz.dtype.names)}"
                        )
                else:
                    if alpha_10hz.ndim != 2:
                        raise ValueError(
                            f"{MEMBER_ALPHA_10HZ} must be 2D, got shape {alpha_10hz.shape}"
                        )
                    if alpha_10hz.dtype != np.float64:
                        raise ValueError(
                            f"{MEMBER_ALPHA_10HZ} must have dtype float64, got {alpha_10hz.dtype}"
                        )
                    if (
                        not isinstance(alpha_cols, list)
                        or len(alpha_cols) != alpha_10hz.shape[1]
                        or not all(isinstance(c, str) for c in alpha_cols)
                    ):
                        raise ValueError(
                            f"manifest.alpha_10hz_columns must list {alpha_10hz.shape[1]} column names"
                        )

            # Optional game_state.jsonl (streamed line-by-line with incremental SHA-256)
            game_state: list[dict[str, Any]] | None = None
            if has_game_member:
                game_state = _stream_read_jsonl_from_zip(
                    zf,
                    MEMBER_GAME_STATE,
                    expected_digest=sha_expected.get(MEMBER_GAME_STATE),
                )

            # Preserve & verify any unrelated extra members (e.g. extra .csv attachments)
            extra_members: dict[str, bytes] = {}
            for member_name in sorted(name_set - _STANDARD_MEMBERS):
                extra_members[member_name] = _stream_read_bytes_from_zip(
                    zf,
                    member_name,
                    expected_digest=sha_expected.get(member_name),
                )
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise ValueError(f"Corrupted or invalid .gteg ZIP archive ({path}): {exc}") from exc

    return GtegSession(
        manifest=manifest,
        raw_eeg=raw_eeg,
        timestamps=timestamps,
        events=events,
        alpha_10hz=alpha_10hz,
        game_state=game_state,
        counters_u32=counters_u32,
        extra_members=extra_members,
    )


# ---------------------------------------------------------------------------
# Run-Directory <-> `.gteg` Bidirectional Lossless Converters
# ---------------------------------------------------------------------------


def _infer_source_mode_from_metadata(
    meta: Mapping[str, Any] | None,
    *,
    origin_manifest: Mapping[str, Any] | None = None,
) -> str:
    """Honestly infer `.gteg` source_mode from metadata_qc.json / manifest_origin.json.

    Preserves original acquisition ``source_mode`` (including ``"live_bluetooth"``)
    across replay-derived run-dir exports (which are marked ``derived_from_replay=True``),
    while never allowing non-replay metadata with ``local_mac_bluetooth=False`` to claim
    ``"live_bluetooth"``.
    """
    origin_mode = (
        origin_manifest.get("source_mode")
        if isinstance(origin_manifest, Mapping)
        else None
    )
    if not isinstance(meta, Mapping):
        if isinstance(origin_mode, str) and origin_mode in VALID_SOURCE_MODES:
            return origin_mode
        return "synthetic_test"

    run_info = meta.get("run_info") if isinstance(meta.get("run_info"), Mapping) else {}
    device = meta.get("device") if isinstance(meta.get("device"), Mapping) else {}
    acq = (
        meta.get("acquisition_config")
        if isinstance(meta.get("acquisition_config"), Mapping)
        else {}
    )
    is_replay_import = bool(run_info.get("is_replay_import") is True or origin_manifest is not None)

    explicit = (
        meta.get("source_mode")
        or run_info.get("source_mode")
        or (device.get("original_source_mode") if is_replay_import else None)
        or (origin_mode if is_replay_import else None)
    )
    if isinstance(explicit, str) and explicit in VALID_SOURCE_MODES:
        if explicit == "live_bluetooth" and not is_replay_import and device.get("local_mac_bluetooth") is False:
            return "synthetic_test"
        return explicit

    if is_replay_import:
        return "synthetic_test"

    local_bt = device.get("local_mac_bluetooth")
    source_type = str(device.get("source_type") or "")
    serial = str(device.get("serial_number") or device.get("serial") or "").strip()
    test_signal = bool(acq.get("test_signal", False))

    synthetic_prefixes = ("SYNTH", "TEST", "DEMO", "MOCK", "FAKE")
    if (
        local_bt is True
        and source_type == "gp.HybridBlack"
        and serial
        and serial.upper() != "UNKNOWN"
        and not serial.upper().startswith(synthetic_prefixes)
        and not test_signal
    ):
        return "live_bluetooth"

    return "synthetic_test"


def _load_raw_eeg_csv_for_gteg(
    csv_path: Path,
    *,
    default_sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Load `raw_eeg.csv` into float32 (N, 17), float64 (N, 2), and first wall UTC ISO."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"raw_eeg.csv not found: {csv_path}")
    eff_fs = (
        float(default_sample_rate_hz)
        if math.isfinite(float(default_sample_rate_hz)) and float(default_sample_rate_hz) > 0.0
        else DEFAULT_SAMPLE_RATE_HZ
    )

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"raw_eeg.csv has no header row: {csv_path}")
        fieldnames = list(reader.fieldnames)
        field_set = set(fieldnames)

        # Resolve each of the 17 sensor columns (supporting both Fz_uV and Fz)
        sensor_csv_keys: list[str] = []
        for idx, ch_name in enumerate(CHANNEL_NAMES):
            canonical_col = RAW_CSV_SENSOR_COLUMNS[idx]
            if canonical_col in field_set:
                sensor_csv_keys.append(canonical_col)
            elif ch_name in field_set:
                sensor_csv_keys.append(ch_name)
            else:
                raise ValueError(
                    f"raw_eeg.csv missing required sensor column '{canonical_col}' (or '{ch_name}')"
                )

        has_frame_id = "frame_id" in field_set
        has_mono = "frame_arrival_mono_s" in field_set
        has_wall = "frame_wall_utc_iso" in field_set

        raw_rows: list[list[float]] = []
        ts_rows: list[tuple[float, float]] = []
        first_wall_iso: str | None = None

        for row_idx, row in enumerate(reader):
            if has_wall and first_wall_iso is None:
                w = (row.get("frame_wall_utc_iso") or "").strip()
                if w:
                    first_wall_iso = w

            fid = _parse_float(row.get("frame_id"), float(row_idx)) if has_frame_id else float(row_idx)
            mono = (
                _parse_float(row.get("frame_arrival_mono_s"), row_idx / eff_fs)
                if has_mono
                else (row_idx / eff_fs)
            )
            ts_rows.append((fid, mono))
            raw_rows.append([_parse_float(row.get(k), math.nan) for k in sensor_csv_keys])

    if not raw_rows:
        return (
            np.empty((0, EXPECTED_CHANNEL_COUNT), dtype=np.float32),
            np.empty((0, 2), dtype=np.float64),
            first_wall_iso,
        )

    raw_arr = np.asarray(raw_rows, dtype=np.float32)
    ts_arr = np.asarray(ts_rows, dtype=np.float64)
    return raw_arr, ts_arr, first_wall_iso


def _load_events_csv_for_gteg(events_path: Path) -> list[dict[str, Any]]:
    """Load `events.csv` into a list of typed event dicts, preserving any custom columns."""
    if not events_path.is_file():
        return []

    events: list[dict[str, Any]] = []
    standard_set = set(EVENTS_CSV_COLUMNS)

    with events_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        extra_cols = [c for c in reader.fieldnames if c and c not in standard_set]

        for row_num, row in enumerate(reader, start=1):
            phase = (row.get("phase") or "").strip()
            if not phase and not any((row.get(c) or "").strip() for c in reader.fieldnames if c):
                continue

            ev_id = _parse_int(row.get("event_id"))
            block_idx = _parse_int(row.get("block_index"))
            sample_idx = _parse_int(row.get("sample_index"))
            sched = _parse_float(row.get("scheduled_elapsed_s"))
            actual = _parse_float(row.get("actual_elapsed_s"))
            mono_s = _parse_float(row.get("mono_s"))
            hw_cnt = _parse_float(row.get("hardware_counter"))

            hw_cnt_val: int | float | None
            if math.isfinite(hw_cnt):
                hw_cnt_val = int(hw_cnt) if hw_cnt.is_integer() else float(hw_cnt)
            else:
                hw_cnt_val = None

            ev: dict[str, Any] = {
                "event_id": ev_id if ev_id is not None else row_num,
                "phase": phase,
                "condition": (row.get("condition") or "").strip(),
                "block_index": block_idx,
                "scheduled_elapsed_s": float(sched) if math.isfinite(sched) else None,
                "actual_elapsed_s": float(actual) if math.isfinite(actual) else None,
                "mono_s": float(mono_s) if math.isfinite(mono_s) else None,
                "wall_utc_iso": (row.get("wall_utc_iso") or "").strip(),
                "sample_index": sample_idx,
                "hardware_counter": hw_cnt_val,
                "cue_sound": (row.get("cue_sound") or "").strip(),
                "cue_speech": (row.get("cue_speech") or "").strip(),
            }

            for col in extra_cols:
                raw_val = row.get(col)
                if raw_val is None or raw_val == "":
                    ev[col] = None
                else:
                    # Attempt JSON decode for structured custom game fields, fallback to string
                    s = raw_val.strip()
                    if s[:1] in ("{", "["):
                        try:
                            ev[col] = _loads_strict_json(s, context=f"events.csv:{col}")
                            continue
                        except ValueError:
                            pass
                    ev[col] = raw_val
            events.append(ev)

    return events


def _load_events_json_for_gteg(events_json_path: Path) -> list[dict[str, Any]]:
    """Load lossless typed `events.json` sidecar written by ``import_gteg_to_run_dir``."""
    raw = _loads_strict_json(
        events_json_path.read_text(encoding="utf-8"),
        context=str(events_json_path),
    )
    if not isinstance(raw, list) or not all(isinstance(ev, dict) for ev in raw):
        raise ValueError(f"events.json must be a JSON list of event objects: {events_json_path}")
    return raw


def _load_live_alpha_csv_for_gteg(
    alpha_path: Path,
) -> tuple[np.ndarray, list[str]] | None:
    """Load `live_alpha_10hz.csv` into float64 (M, K) + column names, preserving extra numeric columns."""
    if not alpha_path.is_file():
        return None

    with alpha_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"live_alpha_10hz.csv has no header row: {alpha_path}")
        fieldnames = [str(c) for c in reader.fieldnames if c]
        field_set = set(fieldnames)
        missing = [c for c in ALPHA_10HZ_COLUMNS if c not in field_set]
        if missing:
            raise ValueError(
                f"live_alpha_10hz.csv missing required column(s): {', '.join(missing)}"
            )
        std_set = set(LIVE_ALPHA_CSV_COLUMNS)
        extra_cols = [c for c in fieldnames if c not in std_set]
        selected_cols = [*ALPHA_10HZ_COLUMNS, *extra_cols]
        rows: list[list[float]] = []
        for row in reader:
            if not any((row.get(c) or "").strip() for c in selected_cols):
                continue
            rows.append([_parse_float(row.get(c), math.nan) for c in selected_cols])

    if not rows:
        return np.empty((0, len(selected_cols)), dtype=np.float64), selected_cols
    return np.asarray(rows, dtype=np.float64), selected_cols


def _load_game_state_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"game_state.jsonl not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = _loads_strict_json(stripped, context=f"{path.name}:{lineno}")
            if not isinstance(obj, dict):
                raise ValueError(
                    f"{path}:{lineno} must be a JSON object, got {type(obj).__name__}"
                )
            records.append(obj)
    return records


def _extract_video_metadata(
    run_dir: Path,
    meta: Mapping[str, Any] | None,
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    video: dict[str, Any] = {
        "screen_mp4": None,
        "replay_mp4": None,
        "video_start_mono_s": None,
        "video_start_wall_utc_iso": None,
    }

    def _rel_or_str(p_val: Any) -> str | None:
        if not p_val:
            return None
        p = Path(str(p_val))
        try:
            rel = p.resolve().relative_to(run_dir.resolve())
            return str(rel)
        except ValueError:
            return str(p_val)

    video_arch = (
        meta.get("video_archive")
        if isinstance(meta, Mapping) and isinstance(meta.get("video_archive"), Mapping)
        else {}
    )
    screen_info = (
        video_arch.get("screen_mp4")
        if isinstance(video_arch.get("screen_mp4"), Mapping)
        else {}
    )
    replay_info = (
        video_arch.get("replay_mp4")
        if isinstance(video_arch.get("replay_mp4"), Mapping)
        else {}
    )

    def _nonempty_file(cand: Path) -> bool:
        try:
            return cand.is_file() and cand.stat().st_size > 0
        except OSError:
            return False

    if screen_info:
        scr_p_raw = screen_info.get("path")
        scr_disk = (run_dir / str(scr_p_raw)) if scr_p_raw and not Path(str(scr_p_raw)).is_absolute() else (Path(str(scr_p_raw)) if scr_p_raw else None)
        explicit_zero_bytes = "size_bytes" in screen_info and int(screen_info.get("size_bytes") or 0) <= 0
        disk_empty = scr_disk is not None and scr_disk.exists() and not _nonempty_file(scr_disk)
        if scr_p_raw and (
            (screen_info.get("status") == "stopped" and not explicit_zero_bytes and not disk_empty)
            or (screen_info.get("status") not in ("disabled", "failed", "error") and scr_disk is not None and _nonempty_file(scr_disk))
        ):
            video["screen_mp4"] = _rel_or_str(scr_p_raw)
        if screen_info.get("start_mono_s") is not None:
            video["video_start_mono_s"] = screen_info.get("start_mono_s")
        if screen_info.get("start_wall_utc_iso"):
            video["video_start_wall_utc_iso"] = str(screen_info["start_wall_utc_iso"])

    if video["screen_mp4"] is None and not screen_info and _nonempty_file(run_dir / "session_screen.mp4"):
        video["screen_mp4"] = "session_screen.mp4"

    if replay_info:
        rep_p_raw = replay_info.get("path")
        rep_disk = (run_dir / str(rep_p_raw)) if rep_p_raw and not Path(str(rep_p_raw)).is_absolute() else (Path(str(rep_p_raw)) if rep_p_raw else None)
        if replay_info.get("created") is True and (rep_disk is None or not rep_disk.exists() or _nonempty_file(rep_disk)):
            if rep_disk is None or _nonempty_file(rep_disk) or not rep_disk.exists():
                if rep_disk is not None and rep_disk.exists() and not _nonempty_file(rep_disk):
                    pass
                else:
                    video["replay_mp4"] = _rel_or_str(rep_p_raw)
        elif replay_info.get("created") is None and rep_disk is not None and _nonempty_file(rep_disk):
            video["replay_mp4"] = _rel_or_str(rep_p_raw)

    if video["replay_mp4"] is None and not replay_info and _nonempty_file(run_dir / "raw_trace_replay.mp4"):
        video["replay_mp4"] = "raw_trace_replay.mp4"

    # Fallback video start timing from VIDEO_RECORD_START event if present
    for ev in events:
        if ev.get("phase") == "VIDEO_RECORD_START":
            if video["video_start_mono_s"] is None and ev.get("mono_s") is not None:
                video["video_start_mono_s"] = ev.get("mono_s")
            if video["video_start_wall_utc_iso"] is None and ev.get("wall_utc_iso"):
                video["video_start_wall_utc_iso"] = str(ev.get("wall_utc_iso"))
            break

    return video


def export_run_dir_to_gteg(
    run_dir: Path | str,
    out_path: Path | str | None = None,
    *,
    game_state_path: Path | str | None = None,
    source_mode: str | None = None,
) -> Path:
    """Losslessly export a Unicorn check run directory into a `.gteg` v1.0 archive.

    Reads ``raw_eeg.csv`` (required), ``events.json`` / ``events.csv`` (optional),
    ``metadata_qc.json`` (optional), ``manifest_origin.json`` (optional),
    ``alpha_10hz.npy`` / ``live_alpha_10hz.csv`` (optional), ``counters.npy`` (optional),
    and ``game_state.jsonl`` (optional or passed via ``game_state_path``).
    Writes ``<run_dir>/<run_dir.name>.gteg`` by default.
    """
    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_path}")

    target = Path(out_path) if out_path is not None else (run_path / f"{run_path.name}{GTEG_EXTENSION}")
    _validate_gteg_extension(target)

    # 1. Load metadata_qc.json and optional manifest_origin.json first
    meta: dict[str, Any] | None = None
    meta_path = run_path / "metadata_qc.json"
    if meta_path.is_file():
        meta = _loads_strict_json(
            meta_path.read_text(encoding="utf-8"),
            context=str(meta_path),
        )
        if not isinstance(meta, dict):
            raise ValueError(f"metadata_qc.json must be a JSON object: {meta_path}")

    origin_manifest: dict[str, Any] | None = None
    origin_path = run_path / RUN_DIR_MANIFEST_ORIGIN
    if origin_path.is_file():
        origin_manifest = _loads_strict_json(
            origin_path.read_text(encoding="utf-8"),
            context=str(origin_path),
        )
        if not isinstance(origin_manifest, dict):
            raise ValueError(f"{RUN_DIR_MANIFEST_ORIGIN} must be a JSON object: {origin_path}")

    dev_pre = (
        meta.get("device")
        if isinstance(meta, Mapping) and isinstance(meta.get("device"), Mapping)
        else {}
    )
    raw_fs_pre = (
        dev_pre.get("sampling_rate_hz")
        if dev_pre.get("sampling_rate_hz") is not None
        else (
            dev_pre.get("sample_rate_hz")
            if dev_pre.get("sample_rate_hz") is not None
            else (
                meta.get("sampling_rate_hz")
                if isinstance(meta, Mapping) and meta.get("sampling_rate_hz") is not None
                else (
                    meta.get("sample_rate_hz")
                    if isinstance(meta, Mapping) and meta.get("sample_rate_hz") is not None
                    else (origin_manifest.get("sample_rate_hz") if isinstance(origin_manifest, Mapping) else None)
                )
            )
        )
    )
    pre_fs = (
        float(raw_fs_pre)
        if isinstance(raw_fs_pre, (int, float))
        and not isinstance(raw_fs_pre, bool)
        and math.isfinite(float(raw_fs_pre))
        and float(raw_fs_pre) > 0.0
        else DEFAULT_SAMPLE_RATE_HZ
    )

    # 2. Load raw_eeg.csv (float32 bit-exact) & optional lossless counters.npy
    raw_eeg, timestamps, first_wall_iso = _load_raw_eeg_csv_for_gteg(
        run_path / "raw_eeg.csv",
        default_sample_rate_hz=pre_fs,
    )

    counters_u32: np.ndarray | None = None
    counters_path = run_path / RUN_DIR_COUNTERS_NPY
    if counters_path.is_file():
        loaded_cnt = np.load(counters_path, allow_pickle=False)
        counters_u32 = _validate_counters_u32(loaded_cnt, int(raw_eeg.shape[0]))

    # 3. Load events (prefer lossless typed events.json over legacy events.csv when present)
    events_json_path = run_path / RUN_DIR_EVENTS_JSON
    if events_json_path.is_file():
        events = _load_events_json_for_gteg(events_json_path)
    else:
        events = _load_events_csv_for_gteg(run_path / "events.csv")

    # 4. Load optional alpha_10hz (prefer lossless alpha_10hz.npy over live_alpha_10hz.csv)
    alpha_10hz: np.ndarray | None = None
    alpha_cols_out: list[str] | None = None
    alpha_npy_path = run_path / RUN_DIR_ALPHA_NPY
    if alpha_npy_path.is_file():
        loaded_alpha = np.load(alpha_npy_path, allow_pickle=False)
        if not isinstance(loaded_alpha, np.ndarray) or loaded_alpha.dtype.hasobject:
            raise ValueError(f"Invalid alpha_10hz.npy array in {alpha_npy_path}")
        alpha_10hz = loaded_alpha
        if loaded_alpha.dtype.names is not None:
            alpha_cols_out = [str(n) for n in loaded_alpha.dtype.names]
        else:
            orig_cols = (
                origin_manifest.get("alpha_10hz_columns")
                if isinstance(origin_manifest, Mapping)
                else None
            )
            if (
                isinstance(orig_cols, Sequence)
                and not isinstance(orig_cols, (str, bytes))
                and loaded_alpha.ndim == 2
                and len(orig_cols) == loaded_alpha.shape[1]
            ):
                alpha_cols_out = [str(c) for c in orig_cols]
    else:
        loaded_csv_alpha = _load_live_alpha_csv_for_gteg(run_path / "live_alpha_10hz.csv")
        if loaded_csv_alpha is not None:
            alpha_10hz, alpha_cols_out = loaded_csv_alpha

    # 5. Load game_state.jsonl (explicit path or auto-detected in run_dir)
    game_state: list[dict[str, Any]] | None = None
    if game_state_path is not None:
        game_state = _load_game_state_jsonl(Path(game_state_path))
    elif (run_path / MEMBER_GAME_STATE).is_file():
        game_state = _load_game_state_jsonl(run_path / MEMBER_GAME_STATE)

    resolved_source_mode = (
        source_mode
        if source_mode is not None
        else _infer_source_mode_from_metadata(meta, origin_manifest=origin_manifest)
    )
    if resolved_source_mode not in VALID_SOURCE_MODES:
        raise ValueError(
            f"Invalid source_mode={resolved_source_mode!r}; expected one of {VALID_SOURCE_MODES}"
        )

    # Extract device metadata & ADC ranges (preserving origin device fields when present)
    dev_in = (
        meta.get("device")
        if isinstance(meta, Mapping) and isinstance(meta.get("device"), Mapping)
        else {}
    )
    origin_dev = (
        origin_manifest.get("device")
        if isinstance(origin_manifest, Mapping) and isinstance(origin_manifest.get("device"), Mapping)
        else {}
    )
    adc_ranges = _normalize_adc_ranges(origin_dev.get("adc_ranges"))
    for ch_entry in dev_in.get("channels") or []:
        if not isinstance(ch_entry, Mapping):
            continue
        lbl = ch_entry.get("label")
        rng = ch_entry.get("range")
        if (
            lbl in adc_ranges
            and isinstance(rng, (list, tuple))
            and len(rng) == 2
            and math.isfinite(float(rng[0]))
            and math.isfinite(float(rng[1]))
            and float(rng[0]) < float(rng[1])
        ):
            adc_ranges[str(lbl)] = [float(rng[0]), float(rng[1])]

    device_block: dict[str, Any] = {
        k: copy.deepcopy(v)
        for k, v in origin_dev.items()
        if k not in ("adc_ranges",)
    }
    device_block.update(
        {
            "serial": str(
                dev_in.get("serial_number")
                or dev_in.get("serial")
                or origin_dev.get("serial")
                or "UNKNOWN"
            ),
            "firmware_version": (
                dev_in.get("firmware_version")
                if "firmware_version" in dev_in
                else origin_dev.get("firmware_version")
            ),
            "device_version": (
                dev_in.get("device_version")
                if "device_version" in dev_in
                else origin_dev.get("device_version")
            ),
            "adc_ranges": adc_ranges,
            "adc_range_from_device": bool(
                dev_in.get("adc_range_from_device", origin_dev.get("adc_range_from_device", False))
            ),
        }
    )
    if dev_in.get("montage_provenance"):
        device_block["montage_provenance"] = str(dev_in["montage_provenance"])

    sample_rate_hz = pre_fs
    run_info_in = (
        meta.get("run_info")
        if isinstance(meta, Mapping) and isinstance(meta.get("run_info"), Mapping)
        else {}
    )
    is_replay_derived = bool(
        run_info_in.get("is_replay_import") is True or origin_manifest is not None
    )

    # Preserve exact full-precision start_mono_s across .gteg -> run_dir -> .gteg round trips
    origin_start_mono = (
        origin_manifest.get("start_mono_s")
        if isinstance(origin_manifest, Mapping)
        else None
    )
    meta_start_mono = run_info_in.get("start_mono_s")
    if (
        isinstance(origin_start_mono, (int, float))
        and not isinstance(origin_start_mono, bool)
        and math.isfinite(float(origin_start_mono))
    ):
        start_mono_s: float | None = float(origin_start_mono)
    elif (
        isinstance(meta_start_mono, (int, float))
        and not isinstance(meta_start_mono, bool)
        and math.isfinite(float(meta_start_mono))
    ):
        start_mono_s = float(meta_start_mono)
    elif timestamps.shape[0] > 0 and math.isfinite(float(timestamps[0, 1])):
        start_mono_s = float(timestamps[0, 1])
    else:
        start_mono_s = None

    origin_start_wall = (
        str(origin_manifest["start_wall_utc_iso"])
        if isinstance(origin_manifest, Mapping) and origin_manifest.get("start_wall_utc_iso")
        else None
    )
    start_wall_utc_iso = (
        origin_start_wall
        or first_wall_iso
        or (str(run_info_in["created_utc"]) if run_info_in.get("created_utc") else None)
        or _utc_now_iso_ms()
    )

    # Start from non-reserved custom manifest metadata preserved in manifest_origin.json
    manifest_extra: dict[str, Any] = {}
    if isinstance(origin_manifest, Mapping):
        for k, v in origin_manifest.items():
            if k not in _RESERVED_MANIFEST_KEYS:
                manifest_extra[str(k)] = copy.deepcopy(v)

    extracted_video = _extract_video_metadata(run_path, meta, events)
    if isinstance(manifest_extra.get("video"), Mapping):
        merged_video = dict(manifest_extra["video"])
        for vk, vv in extracted_video.items():
            if vv is not None:
                merged_video[vk] = vv
        video_out = merged_video
    else:
        video_out = extracted_video

    manifest_extra.update(
        {
            "source_mode": resolved_source_mode,
            "device": device_block,
            "sample_rate_hz": sample_rate_hz,
            "start_wall_utc_iso": start_wall_utc_iso,
            "start_mono_s": start_mono_s,
            "video": video_out,
            "run_id": str(
                run_info_in.get("run_id")
                or manifest_extra.get("run_id")
                or run_path.name
            ),
        }
    )
    if is_replay_derived:
        manifest_extra["derived_from_replay"] = True
    if isinstance(meta, Mapping) and isinstance(meta.get("acquisition_config"), Mapping):
        manifest_extra["acquisition_config"] = dict(meta["acquisition_config"])
    if isinstance(meta, Mapping) and isinstance(meta.get("video_archive"), Mapping):
        manifest_extra["video_archive"] = sanitize_for_json(dict(meta["video_archive"]))
    if alpha_10hz is not None:
        if alpha_cols_out is not None:
            manifest_extra["alpha_10hz_columns"] = list(alpha_cols_out)
        elif alpha_10hz.dtype.names is not None:
            manifest_extra["alpha_10hz_columns"] = [str(n) for n in alpha_10hz.dtype.names]
        else:
            manifest_extra["alpha_10hz_columns"] = list(ALPHA_10HZ_COLUMNS)
    else:
        manifest_extra.pop("alpha_10hz_columns", None)

    extra_members_out: dict[str, bytes] = {}
    extra_stash_dir = run_path / ".gteg_extra_members"
    if extra_stash_dir.is_dir():
        for extra_file in sorted(extra_stash_dir.rglob("*")):
            if extra_file.is_file() and not extra_file.is_symlink():
                rel_member = extra_file.relative_to(extra_stash_dir).as_posix()
                extra_members_out[rel_member] = extra_file.read_bytes()

    return write_gteg(
        target,
        raw_eeg=raw_eeg,
        timestamps=timestamps,
        events=events,
        manifest_extra=manifest_extra,
        alpha_10hz=alpha_10hz,
        game_state=game_state,
        counters_u32=counters_u32,
        extra_members=extra_members_out or None,
    )


def _publish_staged_run_dir(stage_dir: Path, out_dir: Path, *, overwrite: bool) -> None:
    """Atomically publish ``stage_dir`` to ``out_dir`` without leaving stale mixed files."""
    if not os.path.lexists(out_dir):
        try:
            os.rename(stage_dir, out_dir)
            return
        except OSError as exc:
            if not overwrite:
                raise FileExistsError(
                    f"Destination run directory already exists: {out_dir}"
                ) from exc

    if not overwrite:
        # Target exists: only an empty directory may be atomically replaced.
        if out_dir.is_symlink() or not out_dir.is_dir():
            raise FileExistsError(
                f"Destination run path exists and is not a directory: {out_dir}"
            )
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Destination run directory already exists and is not empty: {out_dir} "
                "(pass overwrite=True to replace cleanly)"
            )
        try:
            os.rename(stage_dir, out_dir)
            return
        except OSError as exc:
            if os.name != "nt" and exc.errno in (errno.ENOTEMPTY, errno.EEXIST):
                raise FileExistsError(
                    f"Destination run directory is not empty: {out_dir}"
                ) from exc
            # Windows cannot rename over an existing empty dir (WinError 183 / EEXIST);
            # rmdir only succeeds if out_dir is still empty.
            try:
                os.rmdir(out_dir)
            except OSError as rm_exc:
                raise FileExistsError(
                    f"Destination run directory is not empty: {out_dir}"
                ) from rm_exc
            try:
                os.rename(stage_dir, out_dir)
            except OSError as ren_exc:
                raise FileExistsError(
                    f"Destination run directory already exists: {out_dir}"
                ) from ren_exc
            return

    # overwrite=True on existing destination: swap atomically via sibling backup so zero stale files survive
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise FileExistsError(
            f"Destination run path exists and is not a directory: {out_dir}"
        )
    backup_dir = out_dir.with_name(
        f".{out_dir.name}.backup.{os.getpid()}.{time.monotonic_ns()}"
    )
    os.rename(out_dir, backup_dir)
    try:
        os.rename(stage_dir, out_dir)
    except BaseException:
        try:
            if not os.path.lexists(out_dir) and os.path.lexists(backup_dir):
                os.rename(backup_dir, out_dir)
        except OSError:
            pass
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


_ARCHIVE_EEG_LOOKUP: dict[str, str] = {lbl.lower(): lbl for lbl in MONTAGE_EEG}
_ARCHIVE_TEL_ALIASES: dict[str, str] = {
    "accel_x": "accel_x_g", "accel_x_g": "accel_x_g", "acc_x": "accel_x_g", "acc_x_g": "accel_x_g", "accelerometer_x": "accel_x_g", "ax": "accel_x_g",
    "accel_y": "accel_y_g", "accel_y_g": "accel_y_g", "acc_y": "accel_y_g", "acc_y_g": "accel_y_g", "accelerometer_y": "accel_y_g", "ay": "accel_y_g",
    "accel_z": "accel_z_g", "accel_z_g": "accel_z_g", "acc_z": "accel_z_g", "acc_z_g": "accel_z_g", "accelerometer_z": "accel_z_g", "az": "accel_z_g",
    "gyro_x": "gyro_x_dps", "gyro_x_dps": "gyro_x_dps", "gyr_x": "gyro_x_dps", "gyr_x_dps": "gyro_x_dps", "gyroscope_x": "gyro_x_dps", "gx": "gyro_x_dps",
    "gyro_y": "gyro_y_dps", "gyro_y_dps": "gyro_y_dps", "gyr_y": "gyro_y_dps", "gyr_y_dps": "gyro_y_dps", "gyroscope_y": "gyro_y_dps", "gy": "gyro_y_dps",
    "gyro_z": "gyro_z_dps", "gyro_z_dps": "gyro_z_dps", "gyr_z": "gyro_z_dps", "gyr_z_dps": "gyro_z_dps", "gyroscope_z": "gyro_z_dps", "gz": "gyro_z_dps",
    "battery_pct": "battery_pct", "battery": "battery_pct", "battery_level": "battery_pct", "battery_percent": "battery_pct", "batt": "battery_pct", "batt_pct": "battery_pct",
    "counter": "counter", "sample_counter": "counter", "hw_counter": "counter", "hardware_counter": "counter", "cnt": "counter",
    "validation": "validation", "valid": "validation", "validation_indicator": "validation", "val": "validation", "quality": "validation",
}


def _norm_archive_eeg_label(label: str) -> str | None:
    tok = label.strip().lower()
    if tok in _ARCHIVE_EEG_LOOKUP:
        return _ARCHIVE_EEG_LOOKUP[tok]
    for suf in ("_uv", "_µv", "_μv"):
        if tok.endswith(suf) and tok[: -len(suf)] in _ARCHIVE_EEG_LOOKUP:
            return _ARCHIVE_EEG_LOOKUP[tok[: -len(suf)]]
    return None


def _norm_archive_tel_label(label: str) -> str | None:
    tok = label.strip().lower().replace("-", "_").replace(" ", "_")
    return _ARCHIVE_TEL_ALIASES.get(tok)


def _extract_manifest_labels(raw_seq: Any) -> list[str] | None:
    if raw_seq is None or not isinstance(raw_seq, Sequence) or isinstance(raw_seq, (str, bytes, bytearray)):
        return None
    out: list[str] = []
    for entry in raw_seq:
        if isinstance(entry, str) and entry.strip():
            out.append(entry.strip())
        elif isinstance(entry, Mapping):
            cand = entry.get("name") or entry.get("label")
            if isinstance(cand, str) and cand.strip():
                out.append(cand.strip())
            else:
                return None
        else:
            return None
    return out


def _resolve_archive_channel_indices(session: GtegSession) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return canonical `(eeg_indices_8, tel_indices_9)` from a `.gteg` manifest."""
    manifest = session.manifest if isinstance(session.manifest, Mapping) else {}
    schema = manifest.get("schema") if isinstance(manifest.get("schema"), Mapping) else {}

    std_ch = _extract_manifest_labels(manifest.get("channel_names"))
    std_mon = _extract_manifest_labels(manifest.get("montage_eeg"))
    exp_ch = (
        _extract_manifest_labels(manifest.get("channels"))
        or _extract_manifest_labels(schema.get("channels"))
        or _extract_manifest_labels(schema.get("channel_names"))
    )
    exp_eeg = (
        _extract_manifest_labels(manifest.get("eeg_channels"))
        or _extract_manifest_labels(schema.get("eeg_channels"))
        or _extract_manifest_labels(schema.get("montage_eeg"))
    )
    exp_tel = (
        _extract_manifest_labels(manifest.get("telemetry_channels"))
        or _extract_manifest_labels(schema.get("telemetry_channels"))
    )

    canonical_tel = tuple(CHANNEL_NAMES[8:])
    if exp_ch is not None and len(exp_ch) == 17:
        declared_17 = exp_ch
    elif exp_eeg is not None or exp_tel is not None:
        eeg_8 = (
            exp_eeg if (exp_eeg is not None and len(exp_eeg) == 8)
            else std_mon if (std_mon is not None and len(std_mon) == 8 and tuple(_norm_archive_eeg_label(x) for x in std_mon) != MONTAGE_EEG)
            else std_ch[:8] if (std_ch is not None and len(std_ch) == 17)
            else list(MONTAGE_EEG)
        )
        tel_9 = (
            exp_tel if (exp_tel is not None and len(exp_tel) == 9)
            else std_ch[8:17] if (std_ch is not None and len(std_ch) == 17)
            else list(canonical_tel)
        )
        declared_17 = [*eeg_8, *tel_9]
    elif std_ch is not None and len(std_ch) == 17 and tuple(_norm_archive_eeg_label(x) or _norm_archive_tel_label(x) for x in std_ch) != CHANNEL_NAMES:
        declared_17 = std_ch
    elif std_mon is not None and len(std_mon) == 8:
        tel_9 = std_ch[8:17] if (std_ch is not None and len(std_ch) == 17) else list(canonical_tel)
        declared_17 = [*std_mon, *tel_9]
    elif std_ch is not None and len(std_ch) == 17:
        declared_17 = std_ch
    else:
        return tuple(range(8)), tuple(range(8, 17))

    eeg_pos: dict[str, int] = {}
    tel_pos: dict[str, int] = {}
    for idx, lbl in enumerate(declared_17):
        if (en := _norm_archive_eeg_label(lbl)) is not None and en not in eeg_pos:
            eeg_pos[en] = idx
        elif (tn := _norm_archive_tel_label(lbl)) is not None and tn not in tel_pos:
            tel_pos[tn] = idx
        else:
            raise ValueError(f"Unsupported or duplicate channel label {lbl!r} at column {idx} in .gteg manifest.")
    if len(eeg_pos) != 8 or len(tel_pos) != 9:
        raise ValueError("Incomplete EEG or telemetry channel mapping in .gteg manifest.")
    return (
        tuple(eeg_pos[ch] for ch in MONTAGE_EEG),
        tuple(tel_pos[ch] for ch in canonical_tel),
    )


def import_gteg_to_run_dir(
    gteg_path: Path | str,
    out_run_dir: Path | str,
    *,
    verify_checksums: bool = True,
    overwrite: bool = False,
) -> Path:
    """Reconstruct a complete run directory from a `.gteg` archive for offline analysis.

    Stages all extracted files into a fresh sibling temporary directory first and
    atomically publishes to ``out_run_dir``. Rejects existing non-empty destination
    directories unless ``overwrite=True`` (which replaces cleanly so zero stale files
    from an earlier session can mix with the new import).

    Reconstructs:
      - ``raw_eeg.csv`` (lossless ``%.9g`` float32 for cols 0..14; exact uint32/float32 for counter/validation)
      - ``events.csv`` (standard 12 columns + custom columns) & lossless typed ``events.json``
      - ``live_alpha_10hz.csv`` & lossless ``alpha_10hz.npy`` (when ``alpha_10hz.npy`` is present)
      - ``counters.npy`` (when ``counters.npy`` is present)
      - ``game_state.jsonl`` (when ``game_state.jsonl`` is present)
      - ``manifest_origin.json`` (original manifest metadata for lossless round-trips)
      - ``metadata_qc.json`` (tagged with ``run_info.is_replay_import = True`` and
        ``run_info.source_gteg = str(gteg_path)``, ready for ``analyze_unicorn_check.py``)
    """
    src_path = Path(gteg_path)
    out_dir = Path(out_run_dir).expanduser()

    # Validate destination path BEFORE reading/writing anything
    out_resolved = out_dir.resolve(strict=False)
    if out_resolved == out_resolved.parent:
        raise ValueError(f"Refusing to import into filesystem root: {out_dir}")
    if os.path.lexists(out_dir):
        if out_dir.is_symlink() or not out_dir.is_dir():
            raise FileExistsError(
                f"Destination run path exists and is not a directory: {out_dir}"
            )
        if not overwrite and any(out_dir.iterdir()):
            raise FileExistsError(
                f"Destination run directory already exists and is not empty: {out_dir} "
                "(pass overwrite=True to replace cleanly)"
            )

    src_resolved = src_path.expanduser().resolve(strict=False)
    if out_resolved == src_resolved or out_resolved in src_resolved.parents:
        raise ValueError(
            f"Destination run directory {out_dir} cannot contain or equal source archive {src_path}"
        )

    session = read_gteg(src_path, verify_checksums=verify_checksums)

    manifest = session.manifest
    raw_orig = session.raw_eeg
    eeg_col_idx, tel_col_idx = _resolve_archive_channel_indices(session)
    if eeg_col_idx == (0, 1, 2, 3, 4, 5, 6, 7) and tel_col_idx == (8, 9, 10, 11, 12, 13, 14, 15, 16):
        raw = raw_orig
    else:
        raw = np.ascontiguousarray(raw_orig[:, [*eeg_col_idx, *tel_col_idx]], dtype=np.float32)
    ts = session.timestamps
    counters_u32 = session.counters_u32
    n_samples = int(raw.shape[0])

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.stage.", dir=out_dir.parent)
    )
    try:
        # 1. Reconstruct raw_eeg.csv losslessly
        start_dt = _parse_iso_utc(manifest.get("start_wall_utc_iso"))
        start_mono = manifest.get("start_mono_s")
        start_mono_f = (
            float(start_mono)
            if start_mono is not None and math.isfinite(float(start_mono))
            else (float(ts[0, 1]) if n_samples > 0 and math.isfinite(float(ts[0, 1])) else None)
        )

        wall_cache: dict[float, str] = {}

        def _wall_iso_for_mono(mono_val: float) -> str:
            if start_dt is None or start_mono_f is None or not math.isfinite(mono_val):
                return ""
            cached = wall_cache.get(mono_val)
            if cached is not None:
                return cached
            iso = (start_dt + dt.timedelta(seconds=(mono_val - start_mono_f))).isoformat(
                timespec="milliseconds"
            )
            wall_cache[mono_val] = iso
            return iso

        with (stage_dir / "raw_eeg.csv").open("w", encoding="utf-8", newline="") as raw_fh:
            raw_fh.write(",".join(RAW_CSV_COLUMNS) + "\n")
            for i in range(n_samples):
                fid_f = float(ts[i, 0])
                fid_str = (
                    f"{int(round(fid_f))}"
                    if math.isfinite(fid_f) and fid_f.is_integer()
                    else _fmt_float64_lossless(fid_f)
                )
                mono_f = float(ts[i, 1])
                mono_str = _fmt_float64_aligned(mono_f, decimals=6)
                wall_str = _wall_iso_for_mono(mono_f)

                row = raw[i]
                parts = [str(i), fid_str, mono_str, wall_str]
                for col_i in range(15):
                    parts.append(_fmt_float32_lossless(float(row[col_i])))
                if counters_u32 is not None:
                    parts.append(str(int(counters_u32[i])))
                else:
                    parts.append(_fmt_int_or_float32(float(row[15])))
                parts.append(_fmt_int_or_float32(float(row[16])))
                raw_fh.write(",".join(parts) + "\n")

        # 1b. Save lossless uint32 counters.npy sidecar when present
        if counters_u32 is not None:
            np.save(stage_dir / RUN_DIR_COUNTERS_NPY, counters_u32, allow_pickle=False)

        # 2. Reconstruct events.csv (legacy) AND lossless typed events.json
        standard_ev_set = set(EVENTS_CSV_COLUMNS)
        extra_ev_cols: list[str] = []
        seen_extra: set[str] = set()
        for ev in session.events:
            for k in ev.keys():
                if k not in standard_ev_set and k not in seen_extra:
                    seen_extra.add(k)
                    extra_ev_cols.append(k)

        ev_header = [*EVENTS_CSV_COLUMNS, *extra_ev_cols]
        with (stage_dir / "events.csv").open("w", encoding="utf-8", newline="") as ev_fh:
            ev_writer = csv.writer(ev_fh, lineterminator="\n")
            ev_writer.writerow(ev_header)

            for ev_idx, ev in enumerate(session.events, start=1):
                ev_id = ev.get("event_id")
                blk_idx = ev.get("block_index")
                s_idx = ev.get("sample_index")
                sched = ev.get("scheduled_elapsed_s")
                actual = ev.get("actual_elapsed_s")
                mono_s = ev.get("mono_s")
                hw_cnt = ev.get("hardware_counter")

                def _fmt_opt_int(v: Any, default: str = "") -> str:
                    if v is None or isinstance(v, bool):
                        return default
                    if isinstance(v, (int, np.integer)):
                        return str(int(v))
                    try:
                        fv = float(v)
                        return str(int(round(fv))) if math.isfinite(fv) else default
                    except (TypeError, ValueError):
                        return str(v)

                def _fmt_opt_f64_aligned(v: Any, decimals: int) -> str:
                    if v is None or isinstance(v, bool):
                        return ""
                    try:
                        fv = float(v)
                        return _fmt_float64_aligned(fv, decimals=decimals) if math.isfinite(fv) else ""
                    except (TypeError, ValueError):
                        return ""

                def _fmt_hw_counter_lossless(v: Any) -> str:
                    if v is None or isinstance(v, bool):
                        return ""
                    if isinstance(v, (int, np.integer)):
                        return str(int(v))
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        return ""
                    if not math.isfinite(fv):
                        return ""
                    if fv.is_integer():
                        return f"{0 if fv == 0.0 else int(fv):d}"
                    return _fmt_float64_lossless(fv)

                row_vals: list[str] = [
                    _fmt_opt_int(ev_id, default=str(ev_idx)),
                    "" if ev.get("phase") is None else str(ev.get("phase")),
                    "" if ev.get("condition") is None else str(ev.get("condition")),
                    _fmt_opt_int(blk_idx),
                    _fmt_opt_f64_aligned(sched, decimals=3),
                    _fmt_opt_f64_aligned(actual, decimals=6),
                    _fmt_opt_f64_aligned(mono_s, decimals=6),
                    "" if ev.get("wall_utc_iso") is None else str(ev.get("wall_utc_iso")),
                    _fmt_opt_int(s_idx),
                    _fmt_hw_counter_lossless(hw_cnt),
                    "" if ev.get("cue_sound") is None else str(ev.get("cue_sound")),
                    "" if ev.get("cue_speech") is None else str(ev.get("cue_speech")),
                ]
                for col in extra_ev_cols:
                    v = ev.get(col)
                    if v is None:
                        row_vals.append("")
                    elif isinstance(v, (dict, list)):
                        row_vals.append(_dumps_strict_json(v, indent=None))
                    else:
                        row_vals.append(str(v))
                ev_writer.writerow(row_vals)

        (stage_dir / RUN_DIR_EVENTS_JSON).write_text(
            _dumps_strict_json(session.events, indent=2),
            encoding="utf-8",
        )

        # 3. Reconstruct optional live_alpha_10hz.csv & lossless alpha_10hz.npy
        if session.alpha_10hz is not None:
            alpha = session.alpha_10hz
            np.save(stage_dir / RUN_DIR_ALPHA_NPY, alpha, allow_pickle=False)

            alpha_cols = (
                [str(n) for n in alpha.dtype.names]
                if alpha.dtype.names is not None
                else list(manifest.get("alpha_10hz_columns") or ALPHA_10HZ_COLUMNS)
            )
            is_struct = alpha.dtype.names is not None
            col_to_idx = {name: idx for idx, name in enumerate(alpha_cols)}
            m_rows = int(alpha.shape[0])
            std_alpha_set = set(LIVE_ALPHA_CSV_COLUMNS)
            extra_alpha_cols = [c for c in alpha_cols if c not in std_alpha_set]
            csv_alpha_header = [*LIVE_ALPHA_CSV_COLUMNS, *extra_alpha_cols]

            def _get_alpha_val(row_i: int, col_name: str, default: float = math.nan) -> float:
                if is_struct:
                    if col_name in alpha.dtype.names:
                        return float(alpha[col_name][row_i])
                    return default
                c_idx = col_to_idx.get(col_name)
                if c_idx is None:
                    return default
                return float(alpha[row_i, c_idx])

            def _fmt_alpha_int(val: float) -> str:
                if not math.isfinite(val):
                    return ""
                return str(int(round(val)))

            with (stage_dir / "live_alpha_10hz.csv").open("w", encoding="utf-8", newline="") as a_fh:
                a_fh.write(",".join(csv_alpha_header) + "\n")
                for r in range(m_rows):
                    est_val = _get_alpha_val(r, "estimate_index", float(r))
                    seg_val = _get_alpha_val(r, "segment_id")
                    ws_val = _get_alpha_val(r, "window_start_sample_index")
                    we_val = _get_alpha_val(r, "window_end_sample_index")
                    delta_val = _get_alpha_val(r, "delta_samples_in_segment")
                    mono_val = _get_alpha_val(r, "window_end_mono_s")
                    p_po7 = _get_alpha_val(r, "po7_alpha_uv2")
                    p_oz = _get_alpha_val(r, "oz_alpha_uv2")
                    p_po8 = _get_alpha_val(r, "po8_alpha_uv2")

                    a_parts = [
                        _fmt_alpha_int(est_val),
                        _fmt_alpha_int(seg_val),
                        _fmt_alpha_int(ws_val),
                        _fmt_alpha_int(we_val),
                        _fmt_alpha_int(delta_val),
                        _fmt_float64_aligned(mono_val, decimals=6)
                        if math.isfinite(mono_val)
                        else "",
                        _fmt_float64_lossless(p_po7) if math.isfinite(p_po7) else "",
                        _fmt_float64_lossless(p_oz) if math.isfinite(p_oz) else "",
                        _fmt_float64_lossless(p_po8) if math.isfinite(p_po8) else "",
                    ]
                    for extra_col in extra_alpha_cols:
                        if is_struct and extra_col in (alpha.dtype.names or ()):
                            raw_v = alpha[extra_col][r]
                            if isinstance(raw_v, (int, np.integer)):
                                a_parts.append(str(int(raw_v)))
                            else:
                                fv = float(raw_v)
                                a_parts.append(_fmt_float64_lossless(fv) if math.isfinite(fv) else "")
                        else:
                            fv = _get_alpha_val(r, extra_col)
                            a_parts.append(_fmt_float64_lossless(fv) if math.isfinite(fv) else "")
                    a_fh.write(",".join(a_parts) + "\n")

        # 4. Reconstruct optional game_state.jsonl
        if session.game_state is not None:
            with (stage_dir / MEMBER_GAME_STATE).open("w", encoding="utf-8", newline="") as gs_fh:
                for item in session.game_state:
                    gs_fh.write(_dumps_strict_json(item, indent=None) + "\n")

        # 5. Save lossless manifest_origin.json and any extra_members attachments
        origin_snapshot = {
            k: copy.deepcopy(v)
            for k, v in manifest.items()
            if k not in _RESERVED_MANIFEST_KEYS
        }
        # raw_eeg.csv is written in canonical CHANNEL_NAMES order; update origin layout so
        # subsequent export_run_dir_to_gteg round-trips do not double-permute columns.
        origin_snapshot["channel_names"] = list(CHANNEL_NAMES)
        origin_snapshot["montage_eeg"] = list(MONTAGE_EEG)
        for alias_k in ("channels", "eeg_channels", "telemetry_channels"):
            origin_snapshot.pop(alias_k, None)
        if isinstance(origin_snapshot.get("schema"), Mapping):
            cleaned_schema = dict(origin_snapshot["schema"])
            for alias_k in ("channels", "channel_names", "eeg_channels", "montage_eeg", "telemetry_channels"):
                cleaned_schema.pop(alias_k, None)
            if cleaned_schema:
                origin_snapshot["schema"] = cleaned_schema
            else:
                origin_snapshot.pop("schema", None)
        (stage_dir / RUN_DIR_MANIFEST_ORIGIN).write_text(
            _dumps_strict_json(origin_snapshot, indent=2),
            encoding="utf-8",
        )
        if session.extra_members:
            extra_stash = stage_dir / ".gteg_extra_members"
            for member_name, payload_bytes in session.extra_members.items():
                dest_member = (extra_stash / member_name).resolve(strict=False)
                stash_root = extra_stash.resolve(strict=False)
                if dest_member == stash_root or stash_root not in dest_member.parents:
                    raise ValueError(f"Unsafe extra member path in .gteg archive: {member_name!r}")
                dest_member.parent.mkdir(parents=True, exist_ok=True)
                dest_member.write_bytes(payload_bytes)

        # 6. Reconstruct metadata_qc.json ready for analyze_unicorn_check.py
        dev_manifest = manifest.get("device") or {}
        adc_ranges = _normalize_adc_ranges(dev_manifest.get("adc_ranges"))
        montage = list(MONTAGE_EEG)
        channels_meta = [
            {
                "index": i,
                "device_name": f"EEG {i + 1}",
                "label": lbl,
                "unit": "uV",
                "range": list(adc_ranges.get(lbl, DEFAULT_ADC_RANGE_UV)),
                "enabled": True,
            }
            for i, lbl in enumerate(montage)
        ]

        acq_cfg = {
            "frame_size": 10,
            "window_s": 10,
            "amplitude_limit_uv": 50.0,
            "display_bandpass_hz": [1.0, 30.0],
            "display_notch": "60",
            "test_signal": False,
            "enable_oscar": False,
            "event_margin_ms": 0.0,
            "countdown_s": 5.0,
            "block_duration_s": 15.0,
            "exclude_transition_s": 2.0,
        }
        if isinstance(manifest.get("acquisition_config"), Mapping):
            acq_cfg.update(sanitize_for_json(dict(manifest["acquisition_config"])))

        ev_phases = {str(ev.get("phase") or "") for ev in session.events}
        protocol_completed = (
            {"EYES_OPEN_1", "EYES_CLOSED_1", "EYES_OPEN_2", "EYES_CLOSED_2", "PROTOCOL_END"}
            <= ev_phases
            and "PROTOCOL_ABORTED" not in ev_phases
        )

        metadata_qc: dict[str, Any] = {
            "schema_version": "1.0",
            "run_info": {
                "run_id": str(manifest.get("run_id") or out_dir.name),
                "run_dir": str(out_resolved),
                "created_utc": str(manifest.get("created_utc_iso") or _utc_now_iso_ms()),
                "start_mono_s": start_mono_f,
                "is_replay_import": True,
                "source_gteg": str(src_path),
                "source_mode": str(manifest["source_mode"]),
                "replay_label": _REPLAY_LABEL,
            },
            "device": {
                "source_type": "GtegReplayImport",
                "local_mac_bluetooth": False,
                "original_source_mode": str(manifest["source_mode"]),
                "serial_number": str(dev_manifest.get("serial") or "UNKNOWN"),
                "firmware_version": dev_manifest.get("firmware_version"),
                "device_version": dev_manifest.get("device_version"),
                "pcb_version": [],
                "enclosure_version": [],
                "sampling_rate_hz": float(manifest["sample_rate_hz"]),
                "eeg_channel_count": len(montage),
                "adc_range_from_device": bool(dev_manifest.get("adc_range_from_device", False)),
                "bluetooth_adapter": None,
                "montage_provenance": str(
                    dev_manifest.get("montage_provenance") or MONTAGE_PROVENANCE
                ),
                "channels": channels_meta,
            },
            "acquisition_config": acq_cfg,
            "stage_status": {
                "last_successful_stage": "Stage 3",
                "failed_stage": None,
                "error_type": None,
                "error_message": None,
                "protocol_completed": bool(protocol_completed),
            },
        }

        raw_video_arch = manifest.get("video_archive")
        video_manifest = manifest.get("video") or {}
        if isinstance(raw_video_arch, Mapping):
            metadata_qc["video_archive"] = sanitize_for_json(dict(raw_video_arch))
        elif any(video_manifest.get(k) is not None for k in ("screen_mp4", "replay_mp4")):
            video_archive: dict[str, Any] = {}
            if video_manifest.get("screen_mp4"):
                video_archive["screen_mp4"] = {
                    "enabled": True,
                    "path": video_manifest.get("screen_mp4"),
                    "status": "stopped",
                    "start_mono_s": video_manifest.get("video_start_mono_s"),
                    "start_wall_utc_iso": video_manifest.get("video_start_wall_utc_iso"),
                }
            if video_manifest.get("replay_mp4"):
                video_archive["replay_mp4"] = {
                    "created": True,
                    "path": video_manifest.get("replay_mp4"),
                }
            if video_archive:
                metadata_qc["video_archive"] = video_archive

        (stage_dir / "metadata_qc.json").write_text(
            _dumps_strict_json(metadata_qc, indent=2),
            encoding="utf-8",
        )

        # Atomically publish staged directory to out_dir
        _publish_staged_run_dir(stage_dir, out_dir, overwrite=overwrite)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return out_dir


# ---------------------------------------------------------------------------
# Deterministic Replay Engine: GtegReplaySource & Optional Lazy GtegGpypeSource
# ---------------------------------------------------------------------------


class GtegReplaySource:
    """Deterministic 17-channel replay engine for `.gteg` v1.0 sessions.

    Exposes strict read-only replay honesty properties:
      - ``is_replay == True``
      - ``source_label == "REPLAY (.gteg)"``
      - ``live_bluetooth_acquisition == False``
    """

    def __init__(
        self,
        source: Path | str | GtegSession,
        *,
        frame_size: int = 10,
        speed: float = 1.0,
        loop: bool = False,
        verify_checksums: bool = True,
    ) -> None:
        if isinstance(frame_size, bool) or not isinstance(frame_size, int) or frame_size < 1:
            raise ValueError(f"frame_size must be an integer >= 1, got {frame_size!r}")
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not math.isfinite(float(speed))
            or float(speed) <= 0.0
        ):
            raise ValueError(f"speed must be a finite number > 0, got {speed!r}")

        if isinstance(source, GtegSession):
            session = source
            source_path: Path | None = None
        else:
            source_path = Path(source)
            session = read_gteg(source_path, verify_checksums=verify_checksums)

        self._session: GtegSession = session
        self._source_path: Path | None = source_path
        self._frame_size: int = int(frame_size)
        self._speed: float = float(speed)
        self._loop: bool = bool(loop)
        self._cursor: int = 0
        self._indexed_events: list[tuple[int, dict[str, Any]]] = self._build_event_index(
            session
        )

    @staticmethod
    def _build_event_index(session: GtegSession) -> list[tuple[int, dict[str, Any]]]:
        n = session.sample_count
        mono_col = session.timestamps[:, 1] if n > 0 else np.empty(0, dtype=np.float64)
        finite_idx = np.flatnonzero(np.isfinite(mono_col)) if n > 0 else np.empty(0, dtype=np.int64)
        finite_mono = mono_col[finite_idx] if finite_idx.size > 0 else np.empty(0, dtype=np.float64)
        indexed: list[tuple[int, dict[str, Any]]] = []
        for ev in session.events:
            s_idx = ev.get("sample_index")
            raw_ev_mono = ev.get("mono_s")
            if isinstance(s_idx, (int, np.integer)) and not isinstance(s_idx, bool):
                resolved = max(0, min(int(s_idx), n))
            elif (
                isinstance(raw_ev_mono, (int, float, np.integer, np.floating))
                and not isinstance(raw_ev_mono, bool)
                and finite_mono.size > 0
                and math.isfinite(float(raw_ev_mono))
            ):
                pos = int(np.searchsorted(finite_mono, float(raw_ev_mono), side="left"))
                resolved = int(finite_idx[pos]) if pos < finite_idx.size else n
                resolved = max(0, min(resolved, n))
            else:
                resolved = 0
            indexed.append((resolved, copy.deepcopy(ev)))
        return indexed

    # --- Strict honesty invariants (read-only) ---

    @property
    def is_replay(self) -> bool:
        return True

    @property
    def source_label(self) -> str:
        return _REPLAY_LABEL

    @property
    def live_bluetooth_acquisition(self) -> bool:
        return False

    # --- Session metadata & playback controls ---

    @property
    def session(self) -> GtegSession:
        return self._session

    @property
    def manifest(self) -> dict[str, Any]:
        return self._session.manifest

    @property
    def source_path(self) -> Path | None:
        return self._source_path

    @property
    def source_mode(self) -> str:
        return self._session.source_mode

    @property
    def sample_rate_hz(self) -> float:
        return self._session.sample_rate_hz

    @property
    def sample_count(self) -> int:
        return self._session.sample_count

    @property
    def duration_s(self) -> float:
        return self._session.duration_s

    @property
    def channel_names(self) -> tuple[str, ...]:
        return self._session.channel_names

    @property
    def montage_eeg(self) -> tuple[str, ...]:
        return self._session.montage_eeg

    @property
    def frame_size(self) -> int:
        return self._frame_size

    @property
    def speed(self) -> float:
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"speed must be a finite number > 0, got {value!r}")
        self._speed = float(value)

    @property
    def loop(self) -> bool:
        return self._loop

    @loop.setter
    def loop(self, value: bool) -> None:
        self._loop = bool(value)

    @property
    def position_sample(self) -> int:
        return self._cursor

    @property
    def position_s(self) -> float:
        return self._cursor / self.sample_rate_hz

    def seek_sample(self, idx: int, *, clamp: bool = False) -> int:
        """Move playback cursor to sample index ``idx`` in ``[0, sample_count]``."""
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"sample index must be an int, got {type(idx).__name__}")
        target = int(idx)
        n = self.sample_count
        if clamp:
            target = max(0, min(target, n))
        elif target < 0 or target > n:
            raise ValueError(f"sample index {target} out of valid range [0, {n}]")
        self._cursor = target
        return self._cursor

    def seek_time(self, seconds: float, *, clamp: bool = True) -> int:
        """Convenience UI scrubber seeking by elapsed seconds."""
        if not math.isfinite(float(seconds)):
            raise ValueError(f"seconds must be finite, got {seconds!r}")
        idx = int(round(float(seconds) * self.sample_rate_hz))
        return self.seek_sample(idx, clamp=clamp)

    def _events_for_slice(self, start: int, end: int) -> list[dict[str, Any]]:
        n = self.sample_count
        include_terminal = end == n
        matched: list[dict[str, Any]] = []
        for ev_idx, ev in self._indexed_events:
            if start <= ev_idx < end or (include_terminal and ev_idx == n):
                matched.append(copy.deepcopy(ev))
        return matched

    def game_states_for_range(
        self,
        start_sample: int,
        end_sample: int,
    ) -> list[dict[str, Any]]:
        """Return game_state snapshots whose sample_index falls within [start_sample, end_sample)."""
        if self._session.game_state is None:
            return []
        n = self.sample_count
        include_terminal = end_sample >= n
        matched: list[dict[str, Any]] = []
        for state in self._session.game_state:
            s_idx = state.get("sample_index")
            if isinstance(s_idx, (int, np.integer)) and not isinstance(s_idx, bool):
                iv = int(s_idx)
                if start_sample <= iv < end_sample or (include_terminal and iv == n):
                    matched.append(copy.deepcopy(state))
        return matched

    def read_frame(
        self,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]] | None:
        """Read the next frame ``(raw_block_float32, timestamps_block_float64, block_events)``.

        Returns ``None`` at EOF when ``loop=False`` (or if the session has 0 samples).
        When ``loop=True``, wraps cleanly back to sample 0 on the call after EOF.
        """
        n = self.sample_count
        if n == 0:
            return None

        if self._cursor >= n:
            if not self._loop:
                return None
            self._cursor = 0

        start = self._cursor
        end = min(start + self._frame_size, n)
        self._cursor = end

        raw_block = self._session.raw_eeg[start:end].copy()
        ts_block = self._session.timestamps[start:end].copy()
        block_events = self._events_for_slice(start, end)
        return raw_block, ts_block, block_events

    def iter_frames(
        self,
        realtime: bool = False,
        *,
        max_frames: int | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]]:
        """Yield ``(raw_block_float32, timestamps_block_float64, block_events)`` frames.

        When ``realtime=True``, paces output using monotonic drift-compensated timing
        at ``sample_rate_hz * speed``. Use ``max_frames`` to bound iteration when ``loop=True``.
        """
        emitted = 0
        next_deadline: float | None = None

        while max_frames is None or emitted < max_frames:
            frame = self.read_frame()
            if frame is None:
                break
            raw_block, ts_block, block_events = frame
            if realtime:
                now = time.monotonic()
                if next_deadline is None:
                    next_deadline = now
                else:
                    sleep_s = next_deadline - now
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                block_dt = len(raw_block) / (self.sample_rate_hz * self._speed)
                next_deadline = max(next_deadline + block_dt, time.monotonic())

            emitted += 1
            yield raw_block, ts_block, block_events


_GPYPE_SOURCE_CLS_CACHE: type[Any] | None = None


def _get_gpype_source_cls() -> type[Any]:
    """Lazily define and cache the ``gp.Generator`` subclass only when requested."""
    global _GPYPE_SOURCE_CLS_CACHE
    if _GPYPE_SOURCE_CLS_CACHE is not None:
        return _GPYPE_SOURCE_CLS_CACHE

    import gpype as gp  # Lazy optional import; never loaded unless GtegGpypeSource is used.

    class _GtegGpypeSourceImpl(gp.Generator):
        """g.Pype-compatible 17-channel `.gteg` replay source (lazy gpype import)."""

        def __init__(
            self,
            source: Path | str | GtegSession,
            *,
            frame_size: int = 10,
            speed: float = 1.0,
            loop: bool = False,
            verify_checksums: bool = True,
            on_events: Callable[[list[dict[str, Any]]], None] | None = None,
            **kwargs: Any,
        ) -> None:
            self._replay = GtegReplaySource(
                source,
                frame_size=frame_size,
                speed=speed,
                loop=loop,
                verify_checksums=verify_checksums,
            )
            self._speed: float = self._replay.speed
            self._lock = threading.Lock()
            self._on_events = on_events
            self._last_events: list[dict[str, Any]] = []
            super().__init__(
                sampling_rate=self._replay.sample_rate_hz,
                channel_count=EXPECTED_CHANNEL_COUNT,
                frame_size=self._replay.frame_size,
                signal_amplitude=0.0,
                noise_amplitude=0.0,
                **kwargs,
            )

        @property
        def speed(self) -> float:
            return self._replay.speed

        @speed.setter
        def speed(self, value: float) -> None:
            self._replay.speed = value
            self._speed = self._replay.speed

        def _thread_function(self) -> None:
            """Pace sample cycles at ``sampling_rate * self.speed`` using monotonic time."""
            base_rate = float(self.config[self.Configuration.Keys.SAMPLING_RATE])
            prev_speed = float(self._speed)
            anchor = time.monotonic()
            cycles_since_anchor = 0

            while self._running:
                cur_speed = float(self._speed)
                if cur_speed != prev_speed:
                    anchor = time.monotonic()
                    cycles_since_anchor = 0
                    prev_speed = cur_speed

                if cur_speed <= 0.0:
                    self.cycle()
                    continue

                cycles_since_anchor += 1
                target = anchor + cycles_since_anchor / (base_rate * cur_speed)
                while self._running:
                    sleep_s = target - time.monotonic()
                    if sleep_s <= 0.001:
                        break
                    time.sleep(min(sleep_s, 0.05))
                if not self._running:
                    break
                self.cycle()

        @property
        def is_replay(self) -> bool:
            return True

        @property
        def source_label(self) -> str:
            return _REPLAY_LABEL

        @property
        def live_bluetooth_acquisition(self) -> bool:
            return False

        @property
        def replay(self) -> GtegReplaySource:
            return self._replay

        @property
        def last_events(self) -> list[dict[str, Any]]:
            with self._lock:
                return copy.deepcopy(self._last_events)

        def seek_sample(self, idx: int, *, clamp: bool = False) -> int:
            with self._lock:
                return self._replay.seek_sample(idx, clamp=clamp)

        def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
            result = super().step(data)
            if result is None:
                return None

            with self._lock:
                frame = self._replay.read_frame()
                if frame is None:
                    self._last_events = []
                    return None
                raw_block, _ts_block, block_events = frame
                self._last_events = block_events

            if block_events and self._on_events is not None:
                self._on_events(copy.deepcopy(block_events))

            out = result["out"]
            k = int(raw_block.shape[0])
            if k == out.shape[0]:
                out[:, :EXPECTED_CHANNEL_COUNT] = raw_block
                return result

            # Partial terminal frame: keep exact timestamps column and valid slice
            trimmed = out[:k].copy()
            trimmed[:, :EXPECTED_CHANNEL_COUNT] = raw_block
            return {"out": trimmed}

    _GtegGpypeSourceImpl.__name__ = "GtegGpypeSource"
    _GtegGpypeSourceImpl.__qualname__ = "GtegGpypeSource"
    _GPYPE_SOURCE_CLS_CACHE = _GtegGpypeSourceImpl
    return _GPYPE_SOURCE_CLS_CACHE


def GtegGpypeSource(
    source: Path | str | GtegSession,
    *,
    frame_size: int = 10,
    speed: float = 1.0,
    loop: bool = False,
    verify_checksums: bool = True,
    on_events: Callable[[list[dict[str, Any]]], None] | None = None,
    **kwargs: Any,
) -> Any:
    """Construct a lazy ``gpype.Generator`` subclass replaying a `.gteg` archive.

    ``gpype`` is imported ONLY when this function is called; importing ``gteg_format``
    has zero ``gpype`` dependency.
    """
    cls = _get_gpype_source_cls()
    return cls(
        source,
        frame_size=frame_size,
        speed=speed,
        loop=loop,
        verify_checksums=verify_checksums,
        on_events=on_events,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint: inspect / export / import
# ---------------------------------------------------------------------------


def _build_inspect_summary(gteg_path: Path, session: GtegSession, verified: bool) -> dict[str, Any]:
    m = session.manifest
    dev = m.get("device") or {}
    vid = m.get("video") or {}
    opt = m.get("optional_members") or {}
    return {
        "file": str(gteg_path),
        "format": m.get("format"),
        "version": m.get("version"),
        "replay_indicator": _REPLAY_LABEL,
        "source_mode": m.get("source_mode"),
        "created_utc_iso": m.get("created_utc_iso"),
        "device_serial": dev.get("serial"),
        "firmware_version": dev.get("firmware_version"),
        "device_version": dev.get("device_version"),
        "sample_rate_hz": session.sample_rate_hz,
        "sample_count": session.sample_count,
        "duration_s": round(session.duration_s, 6),
        "channel_count": len(session.channel_names),
        "montage_eeg": list(session.montage_eeg),
        "events_count": len(session.events),
        "event_phases": [ev.get("phase") for ev in session.events],
        "optional_members": opt,
        "alpha_10hz_shape": list(session.alpha_10hz.shape) if session.alpha_10hz is not None else None,
        "alpha_10hz_columns": m.get("alpha_10hz_columns"),
        "game_state_count": len(session.game_state) if session.game_state is not None else None,
        "video": vid,
        "checksums_verified": verified,
        "sha256_members": sorted((m.get("sha256") or {}).keys()),
    }


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.gteg_file)
    verify = not bool(args.no_verify)
    session = read_gteg(path, verify_checksums=verify)
    summary = _build_inspect_summary(path, session, verified=verify)

    if args.json:
        print(_dumps_strict_json(summary, indent=2), end="")
        return 0

    print(f"GTEG Archive: {summary['file']}")
    print(f"  Format / Version   : {summary['format']} v{summary['version']} ({summary['replay_indicator']})")
    print(f"  Source Mode        : {summary['source_mode']}")
    print(f"  Created UTC        : {summary['created_utc_iso']}")
    print(
        f"  Device             : serial={summary['device_serial']} "
        f"fw={summary['firmware_version']} hw={summary['device_version']}"
    )
    print(
        f"  Stream             : {summary['sample_count']} samples @ "
        f"{summary['sample_rate_hz']:g} Hz ({summary['duration_s']:.3f} s), "
        f"{summary['channel_count']} ch"
    )
    print(f"  EEG Montage (0..7) : {', '.join(summary['montage_eeg'])}")
    print(
        f"  Events             : {summary['events_count']} "
        f"({', '.join(str(p) for p in summary['event_phases'][:8])}"
        f"{'...' if len(summary['event_phases']) > 8 else ''})"
    )
    print(
        f"  Optional Members   : alpha_10hz={summary['optional_members'].get('alpha_10hz')} "
        f"(shape={summary['alpha_10hz_shape']}), "
        f"game_state={summary['optional_members'].get('game_state')} "
        f"(rows={summary['game_state_count']})"
    )
    print(
        f"  Checksums (SHA-256): {'VERIFIED OK' if verify else 'SKIPPED (--no-verify)'} "
        f"({len(summary['sha256_members'])} members)"
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    out_path = export_run_dir_to_gteg(
        args.run_dir,
        out_path=args.out,
        game_state_path=args.game_state,
        source_mode=args.source_mode,
    )
    session = read_gteg(out_path, verify_checksums=True)
    print(
        f"Exported .gteg: {out_path} "
        f"({session.sample_count} samples, {len(session.events)} events, "
        f"source_mode={session.source_mode}, SHA-256 verified)"
    )
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    out_dir = import_gteg_to_run_dir(
        args.gteg,
        args.out_dir,
        verify_checksums=not bool(args.no_verify),
        overwrite=bool(args.overwrite),
    )
    print(f"Imported .gteg into run directory: {out_dir} (is_replay_import=True)")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect, export, and import portable `.gteg` v1.0 17-channel Unicorn raw EEG archives."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Validate and inspect a `.gteg` archive.")
    p_inspect.add_argument("gteg_file", type=Path, help="Path to `.gteg` file.")
    p_inspect.add_argument(
        "--json",
        action="store_true",
        help="Emit inspection summary as strict RFC-8259 JSON.",
    )
    p_inspect.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 checksum verification (not recommended).",
    )
    p_inspect.set_defaults(func=_cmd_inspect)

    p_export = sub.add_parser(
        "export",
        help="Export a run directory (`raw_eeg.csv`, `events.csv`, etc.) to `.gteg`.",
    )
    p_export.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Source run directory containing `raw_eeg.csv`.",
    )
    p_export.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output `.gteg` path (default: `<run-dir>/<run-dir.name>.gteg`).",
    )
    p_export.add_argument(
        "--game-state",
        type=Path,
        default=None,
        help="Optional path to `game_state.jsonl` to bundle into the archive.",
    )
    p_export.add_argument(
        "--source-mode",
        choices=VALID_SOURCE_MODES,
        default=None,
        help="Optional explicit source_mode override (default: inferred honestly from metadata_qc.json).",
    )
    p_export.set_defaults(func=_cmd_export)

    p_import = sub.add_parser(
        "import",
        help="Reconstruct a run directory from a `.gteg` archive ready for offline analysis.",
    )
    p_import.add_argument(
        "--gteg",
        type=Path,
        required=True,
        help="Input `.gteg` file path.",
    )
    p_import.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination run directory path.",
    )
    p_import.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 checksum verification.",
    )
    p_import.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing non-empty destination directory cleanly.",
    )
    p_import.set_defaults(func=_cmd_import)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # noqa: BLE001
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
