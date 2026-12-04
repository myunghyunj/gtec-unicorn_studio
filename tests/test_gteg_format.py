#!/usr/bin/env python3
"""Comprehensive offline unit tests for gteg_format.py and fixtures/sample_replay_check.gteg.

Zero Bluetooth hardware, zero GUI windows, zero external network dependencies.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import analyze_unicorn_check as auc  # noqa: E402
import gteg_format as gf  # noqa: E402

FIXTURE_PATH = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"


def _make_sample_arrays(
    n_samples: int = 120,
    frame_size: int = 10,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = np.zeros((n_samples, 17), dtype=np.float32)
    # Mix tricky float32 decimal fractions, negatives, sub-microvolt, and large values
    raw[:, :8] = (rng.standard_normal((n_samples, 8)) * 47.123456).astype(np.float32)
    if n_samples >= 5:
        raw[0, 0] = np.float32(1.0 / 3.0)
        raw[1, 1] = np.float32(-123456.789)
        raw[2, 2] = np.float32(1e-7)
        raw[3, 3] = np.float32(math.pi * 100.0)
        raw[4, 4] = np.float32(-0.00012345679)
    raw[:, 8:11] = np.column_stack(
        [
            np.full(n_samples, 0.015, dtype=np.float32),
            np.full(n_samples, -0.025, dtype=np.float32),
            np.full(n_samples, 0.999, dtype=np.float32),
        ]
    )
    raw[:, 11:14] = (rng.standard_normal((n_samples, 3)) * 0.4).astype(np.float32)
    raw[:, 14] = np.float32(82.5)
    raw[:, 15] = np.arange(5001, 5001 + n_samples, dtype=np.float32)
    raw[:, 16] = np.ones(n_samples, dtype=np.float32)

    frame_ids = (np.arange(n_samples) // frame_size).astype(np.float64)
    frame_monos = 2500.0 + (frame_ids + 1.0) * (frame_size / 250.0)
    timestamps = np.column_stack([frame_ids, frame_monos]).astype(np.float64)
    return raw, timestamps


def _make_sample_events(n_samples: int, timestamps: np.ndarray) -> list[dict[str, Any]]:
    t0 = float(timestamps[0, 1]) if n_samples > 0 else 2500.0
    t_mid = float(timestamps[n_samples // 2, 1]) if n_samples > 0 else 2500.0
    t_end = float(timestamps[-1, 1] + 0.004) if n_samples > 0 else 2500.0
    return [
        {
            "event_id": 1,
            "phase": "EYES_OPEN_1",
            "condition": "EO",
            "block_index": 1,
            "scheduled_elapsed_s": 0.0,
            "actual_elapsed_s": 0.00125,
            "mono_s": t0,
            "wall_utc_iso": "2026-12-03T13:30:00.000+00:00",
            "sample_index": 0,
            "hardware_counter": 5001,
            "cue_sound": "Glass.aiff",
            "cue_speech": "Eyes open",
            "game_trigger": "level_start",
        },
        {
            "event_id": 2,
            "phase": "EYES_CLOSED_1",
            "condition": "EC",
            "block_index": 2,
            "scheduled_elapsed_s": 0.24,
            "actual_elapsed_s": 0.241,
            "mono_s": t_mid,
            "wall_utc_iso": "2026-12-03T13:30:00.240+00:00",
            "sample_index": n_samples // 2,
            "hardware_counter": 5001 + (n_samples // 2),
            "cue_sound": "Submarine.aiff",
            "cue_speech": "Eyes closed",
            "game_trigger": "target_spawn",
        },
        {
            "event_id": 3,
            "phase": "PROTOCOL_END",
            "condition": "END",
            "block_index": 5,
            "scheduled_elapsed_s": n_samples / 250.0,
            "actual_elapsed_s": n_samples / 250.0,
            "mono_s": t_end,
            "wall_utc_iso": "2026-12-03T13:30:00.480+00:00",
            "sample_index": n_samples,
            "hardware_counter": 5000 + n_samples,
            "cue_sound": "Hero.aiff",
            "cue_speech": "Recording complete.",
            "game_trigger": "level_end",
        },
    ]


def _rewrite_zip_with_modifications(
    src_gteg: Path,
    dst_gteg: Path,
    *,
    replace: dict[str, bytes] | None = None,
    add: dict[str, bytes] | None = None,
    drop: set[str] | None = None,
) -> Path:
    replace = replace or {}
    add = add or {}
    drop = drop or set()
    with zipfile.ZipFile(src_gteg, "r") as zin, zipfile.ZipFile(
        dst_gteg, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for name in zin.namelist():
            if name in drop:
                continue
            data = replace[name] if name in replace else zin.read(name)
            zout.writestr(name, data)
        for name, data in add.items():
            zout.writestr(name, data)
    return dst_gteg


def _build_synthetic_run_dir(
    run_dir: Path,
    *,
    n_samples: int = 1600,
    live_bluetooth_meta: bool = True,
    include_live_alpha: bool = True,
    include_game_state: bool = True,
) -> dict[str, Any]:
    """Create a realistic run directory matching unicorn_hardware_check.py outputs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    fs = 250.0
    frame_size = 10
    rng = np.random.default_rng(777)
    t = np.arange(n_samples, dtype=np.float64) / fs

    raw = np.zeros((n_samples, 17), dtype=np.float32)
    for ch_i in range(8):
        raw[:, ch_i] = (
            (10.0 + ch_i * 2.5) * np.sin(2.0 * np.pi * (6.0 + ch_i * 2.0) * t)
            + rng.normal(0.0, 1.25, size=n_samples)
        ).astype(np.float32)
    # Inject tricky float32 values to guarantee lossless %.9g round-trip
    raw[0, 0] = np.float32(1.0 / 7.0)
    raw[1, 5] = np.float32(-98765.43)
    raw[2, 6] = np.float32(3.1415927e-4)

    raw[:, 8] = np.float32(0.012345679)
    raw[:, 9] = np.float32(-0.023456789)
    raw[:, 10] = np.float32(0.9987654)
    raw[:, 11] = np.float32(0.11111111)
    raw[:, 12] = np.float32(-0.22222222)
    raw[:, 13] = np.float32(0.33333334)
    raw[:, 14] = np.float32(91.0)

    counter = np.arange(20001, 20001 + n_samples, dtype=np.float64)
    validation = np.ones(n_samples, dtype=np.float32)
    # Driver gap-fill (10 samples) + counter jump (+3)
    if n_samples > 700:
        validation[550:560] = np.float32(0.0)
        counter[1100:] += 2.0  # +3 jump at 1100
    raw[:, 15] = counter.astype(np.float32)
    raw[:, 16] = validation

    start_mono = 500.0
    start_dt = dt.datetime(2026, 12, 3, 13, 0, 0, tzinfo=dt.timezone.utc)
    frame_ids = (np.arange(n_samples) // frame_size).astype(np.int64)
    frame_monos = start_mono + (frame_ids + 1) * (frame_size / fs)

    # Write raw_eeg.csv using exact unicorn_hardware_check.py formatting
    with (run_dir / "raw_eeg.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(gf.RAW_CSV_COLUMNS) + "\n")
        for i in range(n_samples):
            mono_s = float(frame_monos[i])
            wall_iso = (
                start_dt + dt.timedelta(seconds=(mono_s - float(frame_monos[0])))
            ).isoformat(timespec="milliseconds")
            parts = [str(i), str(int(frame_ids[i])), f"{mono_s:.6f}", wall_iso]
            for c in range(15):
                parts.append(f"{float(np.float32(raw[i, c])):.9g}")
            parts.append(f"{float(raw[i, 15]):.0f}")
            parts.append(f"{float(raw[i, 16]):.0f}")
            fh.write(",".join(parts) + "\n")

    # Write events.csv with standard columns + custom game_marker column
    mid = n_samples // 2
    mid_s = mid / fs
    ev_header = [*gf.EVENTS_CSV_COLUMNS, "game_marker"]
    ev_rows = [
        [1, "VIDEO_RECORD_START", "VIDEO", 0, "0.000", "0.000000", f"{frame_monos[0]:.6f}", start_dt.isoformat(timespec="milliseconds"), 0, "20001", "", "screen=1 fps=30", "rec_on"],
        [2, "EYES_OPEN_1", "EO", 1, "0.000", "0.001000", f"{frame_monos[0]:.6f}", start_dt.isoformat(timespec="milliseconds"), 0, "20001", "Glass.aiff", "Eyes open", "phase_eo1"],
        [3, "EYES_CLOSED_1", "EC", 2, f"{mid_s:.3f}", f"{mid_s + 0.0015:.6f}", f"{frame_monos[mid]:.6f}", (start_dt + dt.timedelta(seconds=mid_s)).isoformat(timespec="milliseconds"), mid, f"{int(raw[mid, 15])}", "Submarine.aiff", "Eyes closed", "phase_ec1"],
        [4, "PROTOCOL_END", "END", 5, f"{n_samples / fs:.3f}", f"{n_samples / fs:.6f}", f"{frame_monos[-1] + 0.004:.6f}", (start_dt + dt.timedelta(seconds=n_samples / fs)).isoformat(timespec="milliseconds"), n_samples, f"{int(raw[-1, 15])}", "Hero.aiff", "Recording complete.", "phase_end"],
    ]
    with (run_dir / "events.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(ev_header)
        w.writerows(ev_rows)

    # Write live_alpha_10hz.csv (2 segments, exact 25-sample hop) when n_samples is long enough
    alpha_rows_written: list[list[str]] = []
    if include_live_alpha and n_samples >= 1100:
        est_idx = 0
        with (run_dir / "live_alpha_10hz.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(gf.LIVE_ALPHA_CSV_COLUMNS)
            # Segment 1: 499, 524, 549
            for j, end_s in enumerate((499, 524, 549)):
                row = [
                    str(est_idx),
                    "1",
                    str(end_s - 499),
                    str(end_s),
                    "" if j == 0 else "25",
                    f"{frame_monos[end_s]:.6f}",
                    f"{12.5 + j * 0.75:.9g}",
                    f"{18.25 + j * 1.1:.9g}",
                    f"{11.125 + j * 0.5:.9g}",
                ]
                w.writerow(row)
                alpha_rows_written.append(row)
                est_idx += 1
            # Segment 2 after gap: 1059, 1084
            for j, end_s in enumerate((1059, 1084)):
                row = [
                    str(est_idx),
                    "2",
                    str(end_s - 499),
                    str(end_s),
                    "" if j == 0 else "25",
                    f"{frame_monos[end_s]:.6f}",
                    f"{45.5 + j * 2.0:.9g}",
                    f"{68.75 + j * 3.5:.9g}",
                    f"{40.25 + j * 1.5:.9g}",
                ]
                w.writerow(row)
                alpha_rows_written.append(row)
                est_idx += 1

    # Write game_state.jsonl
    game_states = [
        {"frame_index": 0, "sample_index": 0, "score": 0.0, "state": "EO"},
        {"frame_index": 1, "sample_index": 800, "score": 42.5, "state": "EC"},
        {"frame_index": 2, "sample_index": 1500, "score": 88.25, "state": "EC"},
    ]
    if include_game_state:
        with (run_dir / "game_state.jsonl").open("w", encoding="utf-8") as fh:
            for item in game_states:
                fh.write(json.dumps(item, allow_nan=False) + "\n")

    # Write metadata_qc.json
    custom_channels = [
        {
            "index": i,
            "device_name": f"EEG {i + 1}",
            "label": lbl,
            "unit": "uV",
            "range": [-750000.0, 750000.0] if lbl != "Oz" else [-600000.0, 600000.0],
            "enabled": True,
        }
        for i, lbl in enumerate(gf.MONTAGE_EEG)
    ]
    meta = {
        "schema_version": "1.0",
        "run_info": {
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "created_utc": start_dt.isoformat(timespec="milliseconds"),
        },
        "device": {
            "source_type": "gp.HybridBlack" if live_bluetooth_meta else "SyntheticSource",
            "local_mac_bluetooth": bool(live_bluetooth_meta),
            "serial_number": "UN-2026.08.05" if live_bluetooth_meta else "SYNTH-001",
            "firmware_version": "1.18",
            "device_version": "2.0",
            "sampling_rate_hz": 250,
            "eeg_channel_count": 8,
            "adc_range_from_device": True,
            "channels": custom_channels,
        },
        "acquisition_config": {
            "frame_size": frame_size,
            "block_duration_s": 3.2,
            "exclude_transition_s": 0.5,
            "test_signal": False,
        },
        "video_archive": {
            "screen_mp4": {
                "enabled": True,
                "path": str(run_dir / "session_screen.mp4"),
                "status": "stopped",
                "start_mono_s": float(frame_monos[0]),
                "start_wall_utc_iso": start_dt.isoformat(timespec="milliseconds"),
            },
            "replay_mp4": {
                "created": True,
                "path": str(run_dir / "raw_trace_replay.mp4"),
            },
        },
    }
    (run_dir / "metadata_qc.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "raw": raw,
        "frame_ids": frame_ids,
        "frame_monos": frame_monos,
        "alpha_rows": alpha_rows_written,
        "game_states": game_states,
        "meta": meta,
    }


class TestGtegContainerCore(unittest.TestCase):
    def test_zero_gpype_import_at_module_load(self) -> None:
        code = (
            "import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); "
            "import gteg_format; "
            "assert 'gpype' not in sys.modules, 'gpype imported eagerly!'; "
            "print('OK')"
        ) % (str(WORKSPACE_DIR), str(WORKSPACE_DIR / "src"))
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_write_and_read_bit_exact_float32_roundtrip_with_optional_members(self) -> None:
        raw, timestamps = _make_sample_arrays(n_samples=120, frame_size=10)
        # Include an IEEE-754 NaN to verify exact NaN preservation in binary .npy
        raw[10, 2] = np.float32(np.nan)
        events = _make_sample_events(120, timestamps)
        alpha = np.array(
            [
                [1.0, 0.0, 499.0, np.nan, 2502.0, 14.123456789, 22.987654321, 13.5],
                [1.0, 25.0, 524.0, 25.0, 2502.1, 15.25, 24.5, 14.75],
            ],
            dtype=np.float64,
        )
        game_state = [
            {"tick": 0, "sample_index": 0, "altitude": 0.25, "labels": ["start"]},
            {"tick": 1, "sample_index": 60, "altitude": 0.78, "labels": ["ec", "boost"]},
        ]

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "roundtrip.gteg"
            written = gf.write_gteg(
                out_path,
                raw,
                timestamps,
                events,
                manifest_extra={
                    "source_mode": "synthetic_test",
                    "device": {
                        "serial": "UN-2026.08.05",
                        "firmware_version": "1.18",
                        "device_version": "2.0",
                        "adc_ranges": {"Oz": [-600000.0, 600000.0]},
                    },
                    "video": {
                        "screen_mp4": "session_screen.mp4",
                        "replay_mp4": "raw_trace_replay.mp4",
                        "video_start_mono_s": 2500.04,
                        "video_start_wall_utc_iso": "2026-12-03T13:30:00.000+00:00",
                    },
                },
                alpha_10hz=alpha,
                game_state=game_state,
            )
            self.assertEqual(written, out_path)
            self.assertTrue(out_path.is_file())

            # Inspect ZIP structure & strict RFC-8259 manifest
            with zipfile.ZipFile(out_path, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(
                    names,
                    {
                        "manifest.json",
                        "raw_eeg.npy",
                        "timestamps.npy",
                        "events.json",
                        "alpha_10hz.npy",
                        "game_state.jsonl",
                    },
                )
                manifest_raw = zf.read("manifest.json").decode("utf-8")
                manifest = json.loads(manifest_raw)
                self.assertEqual(manifest["format"], "gteg")
                self.assertEqual(manifest["version"], "1.0")
                self.assertEqual(manifest["source_mode"], "synthetic_test")
                self.assertEqual(manifest["sample_rate_hz"], 250.0)
                self.assertEqual(manifest["channel_names"], list(gf.CHANNEL_NAMES))
                self.assertEqual(manifest["montage_eeg"], list(gf.MONTAGE_EEG))
                self.assertEqual(manifest["sample_count"], 120)
                self.assertEqual(
                    manifest["optional_members"], {"alpha_10hz": True, "game_state": True}
                )
                self.assertEqual(
                    manifest["alpha_10hz_columns"], list(gf.ALPHA_10HZ_COLUMNS)
                )
                self.assertEqual(
                    set(manifest["sha256"].keys()),
                    {"raw_eeg.npy", "timestamps.npy", "events.json", "alpha_10hz.npy", "game_state.jsonl"},
                )

            session = gf.read_gteg(out_path, verify_checksums=True)
            self.assertEqual(session.raw_eeg.dtype, np.float32)
            self.assertEqual(session.raw_eeg.shape, (120, 17))
            # Bit-exact float32 equality
            finite_mask = np.isfinite(raw)
            self.assertTrue(np.array_equal(finite_mask, np.isfinite(session.raw_eeg)))
            self.assertTrue(
                np.array_equal(
                    raw[finite_mask].view(np.uint32),
                    session.raw_eeg[finite_mask].view(np.uint32),
                )
            )
            self.assertTrue(np.isnan(session.raw_eeg[10, 2]))

            # Exact float64 timestamps
            self.assertEqual(session.timestamps.dtype, np.float64)
            self.assertTrue(np.array_equal(timestamps, session.timestamps))

            # Exact events including custom game_trigger field
            self.assertEqual(session.events, events)

            # Exact optional alpha_10hz & game_state
            assert session.alpha_10hz is not None
            self.assertEqual(session.alpha_10hz.dtype, np.float64)
            self.assertTrue(np.array_equal(alpha, session.alpha_10hz, equal_nan=True))
            self.assertEqual(session.game_state, game_state)
            self.assertEqual(session.manifest["device"]["adc_ranges"]["Oz"], [-600000.0, 600000.0])

    def test_write_and_read_without_optional_members_and_empty_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. No optional members
            raw, ts = _make_sample_arrays(n_samples=30, frame_size=10)
            p1 = Path(td) / "minimal.gteg"
            gf.write_gteg(p1, raw, ts, [])
            s1 = gf.read_gteg(p1)
            self.assertIsNone(s1.alpha_10hz)
            self.assertIsNone(s1.game_state)
            self.assertEqual(s1.manifest["optional_members"], {"alpha_10hz": False, "game_state": False})
            self.assertEqual(s1.source_mode, "synthetic_test")  # honest default, never live_bluetooth

            # 2. Structured alpha_10hz array support
            dtype = np.dtype([(col, np.float64) for col in gf.ALPHA_10HZ_COLUMNS])
            struct_alpha = np.zeros(2, dtype=dtype)
            struct_alpha["segment_id"] = [1.0, 1.0]
            struct_alpha["window_end_sample_index"] = [499.0, 524.0]
            struct_alpha["delta_samples_in_segment"] = [np.nan, 25.0]
            struct_alpha["oz_alpha_uv2"] = [10.5, 11.25]
            p2 = Path(td) / "struct_alpha.gteg"
            gf.write_gteg(p2, raw, ts, [], alpha_10hz=struct_alpha)
            s2 = gf.read_gteg(p2)
            assert s2.alpha_10hz is not None
            self.assertEqual(s2.alpha_10hz.dtype, dtype)
            self.assertEqual(float(s2.alpha_10hz["oz_alpha_uv2"][1]), 11.25)

            # 3. Empty (0-sample) archive edge case
            p3 = Path(td) / "empty.gteg"
            gf.write_gteg(
                p3,
                np.empty((0, 17), dtype=np.float32),
                np.empty((0, 2), dtype=np.float64),
                [],
            )
            s3 = gf.read_gteg(p3)
            self.assertEqual(s3.sample_count, 0)
            self.assertEqual(s3.raw_eeg.shape, (0, 17))
            self.assertEqual(s3.timestamps.shape, (0, 2))

    def test_checksum_tamper_corruption_and_pickle_security(self) -> None:
        raw, ts = _make_sample_arrays(n_samples=40, frame_size=10)
        events = _make_sample_events(40, ts)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "valid.gteg"
            gf.write_gteg(base, raw, ts, events)

            # 1. Flip 1 byte in raw_eeg.npy -> checksum ValueError
            with zipfile.ZipFile(base, "r") as zf:
                orig_raw = bytearray(zf.read("raw_eeg.npy"))
            orig_raw[-1] ^= 0x01
            tampered_raw = _rewrite_zip_with_modifications(
                base, Path(td) / "tampered_raw.gteg", replace={"raw_eeg.npy": bytes(orig_raw)}
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 checksum mismatch"):
                gf.read_gteg(tampered_raw, verify_checksums=True)

            # 2. Tamper with events.json -> checksum ValueError
            tampered_ev = _rewrite_zip_with_modifications(
                base, Path(td) / "tampered_ev.gteg", replace={"events.json": b"[]\n"}
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 checksum mismatch"):
                gf.read_gteg(tampered_ev, verify_checksums=True)

            # 3. Inject unhashed extra member -> ValueError
            extra_member = _rewrite_zip_with_modifications(
                base, Path(td) / "injected.gteg", add={"rogue.txt": b"evil"}
            )
            with self.assertRaisesRegex(ValueError, "member mismatch"):
                gf.read_gteg(extra_member, verify_checksums=True)

            # 4. Missing required member -> ValueError
            missing_ts = _rewrite_zip_with_modifications(
                base, Path(td) / "missing_ts.gteg", drop={"timestamps.npy"}
            )
            with self.assertRaisesRegex(ValueError, "Missing required"):
                gf.read_gteg(missing_ts, verify_checksums=True)

            # 5. Non-RFC-8259 NaN injected into manifest.json -> ValueError
            with zipfile.ZipFile(base, "r") as zf:
                m_dict = json.loads(zf.read("manifest.json").decode("utf-8"))
            m_bad_text = json.dumps({**m_dict, "start_mono_s": float("nan")}, allow_nan=True)
            nan_manifest = _rewrite_zip_with_modifications(
                base, Path(td) / "nan_manifest.gteg", replace={"manifest.json": m_bad_text.encode("utf-8")}
            )
            with self.assertRaisesRegex(ValueError, "RFC-8259"):
                gf.read_gteg(nan_manifest, verify_checksums=True)

            # 6. Pickled object-dtype raw_eeg.npy (even with matching SHA-256!) -> rejected by allow_pickle=False
            obj_arr = np.empty((40, 17), dtype=object)
            obj_arr[:] = 0.0
            buf = io.BytesIO()
            np.save(buf, obj_arr, allow_pickle=True)
            evil_npy = buf.getvalue()
            m_evil = json.loads(json.dumps(m_dict))
            m_evil["sha256"]["raw_eeg.npy"] = hashlib.sha256(evil_npy).hexdigest()
            evil_zip = _rewrite_zip_with_modifications(
                base,
                Path(td) / "pickled.gteg",
                replace={
                    "raw_eeg.npy": evil_npy,
                    "manifest.json": json.dumps(m_evil).encode("utf-8"),
                },
            )
            with self.assertRaisesRegex(ValueError, "Failed to load NumPy array"):
                gf.read_gteg(evil_zip, verify_checksums=True)

            # 7. Wrong version in manifest -> ValueError
            m_v2 = json.loads(json.dumps(m_dict))
            m_v2["version"] = "2.0"
            bad_ver = _rewrite_zip_with_modifications(
                base, Path(td) / "bad_ver.gteg", replace={"manifest.json": json.dumps(m_v2).encode("utf-8")}
            )
            with self.assertRaisesRegex(ValueError, "Unsupported .gteg version"):
                gf.read_gteg(bad_ver)

            # 8. Bad extension & non-ZIP bytes & missing path
            wrong_ext = Path(td) / "not_gteg.zip"
            wrong_ext.write_bytes(base.read_bytes())
            with self.assertRaisesRegex(ValueError, "extension"):
                gf.read_gteg(wrong_ext)

            not_zip = Path(td) / "garbage.gteg"
            not_zip.write_bytes(b"definitely not a zip file")
            with self.assertRaisesRegex(ValueError, "Corrupted or invalid"):
                gf.read_gteg(not_zip)

            with self.assertRaises(FileNotFoundError):
                gf.read_gteg(Path(td) / "does_not_exist.gteg")

    def test_write_validation_errors(self) -> None:
        raw, ts = _make_sample_arrays(n_samples=20, frame_size=10)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                gf.write_gteg(Path(td) / "bad.zip", raw, ts, [])
            with self.assertRaises(ValueError):
                gf.write_gteg(Path(td) / "bad_ch.gteg", raw[:, :8], ts, [])
            with self.assertRaises(ValueError):
                gf.write_gteg(Path(td) / "bad_ts.gteg", raw, ts[:-1], [])
            with self.assertRaises(ValueError):
                gf.write_gteg(
                    Path(td) / "bad_mode.gteg",
                    raw,
                    ts,
                    [],
                    manifest_extra={"source_mode": "forged_mode"},
                )
            with self.assertRaises(ValueError):
                gf.write_gteg(
                    Path(td) / "bad_fs.gteg",
                    raw,
                    ts,
                    [],
                    manifest_extra={"sample_rate_hz": -10.0},
                )


class TestBidirectionalRunDirConversion(unittest.TestCase):
    def test_run_dir_to_gteg_to_imported_run_dir_lossless_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_run = td_path / "20261203_130000_unicorn_check"
            built = _build_synthetic_run_dir(
                src_run,
                n_samples=1600,
                live_bluetooth_meta=True,
                include_live_alpha=True,
                include_game_state=True,
            )

            # Default output path: <run_dir>/<run_dir.name>.gteg
            gteg_path = gf.export_run_dir_to_gteg(src_run)
            self.assertEqual(gteg_path, src_run / f"{src_run.name}.gteg")
            self.assertTrue(gteg_path.is_file())

            session = gf.read_gteg(gteg_path, verify_checksums=True)
            self.assertEqual(session.source_mode, "live_bluetooth")
            self.assertEqual(session.manifest["device"]["serial"], "UN-2026.08.05")
            self.assertEqual(session.manifest["device"]["adc_ranges"]["Oz"], [-600000.0, 600000.0])
            self.assertEqual(session.manifest["video"]["screen_mp4"], "session_screen.mp4")
            self.assertEqual(session.manifest["video"]["replay_mp4"], "raw_trace_replay.mp4")
            self.assertEqual(session.game_state, built["game_states"])

            # Import back into a fresh run directory
            imp_run = td_path / "imported_run"
            out_dir = gf.import_gteg_to_run_dir(gteg_path, imp_run)
            self.assertEqual(out_dir, imp_run)

            # 1. Exact float32 bit-equality on raw_eeg.csv across all 17 sensor columns
            orig_raw_df = auc.load_raw_eeg_csv(src_run / "raw_eeg.csv")
            imp_raw_df = auc.load_raw_eeg_csv(imp_run / "raw_eeg.csv")
            self.assertEqual(list(orig_raw_df.keys()), list(gf.RAW_CSV_COLUMNS))
            self.assertEqual(list(imp_raw_df.keys()), list(gf.RAW_CSV_COLUMNS))
            self.assertTrue(np.array_equal(orig_raw_df["sample_index"], imp_raw_df["sample_index"]))
            self.assertTrue(np.array_equal(orig_raw_df["frame_id"], imp_raw_df["frame_id"]))
            self.assertTrue(
                np.allclose(
                    orig_raw_df["frame_arrival_mono_s"],
                    imp_raw_df["frame_arrival_mono_s"],
                    rtol=0.0,
                    atol=1e-12,
                )
            )
            for col in gf.RAW_CSV_SENSOR_COLUMNS:
                a = orig_raw_df[col].astype(np.float32)
                b = imp_raw_df[col].astype(np.float32)
                self.assertTrue(
                    np.array_equal(a.view(np.uint32), b.view(np.uint32)),
                    f"float32 mismatch in column {col}",
                )

            # 2. Exact events.csv equality (including custom game_marker column)
            with (src_run / "events.csv").open("r", encoding="utf-8", newline="") as f1, (
                imp_run / "events.csv"
            ).open("r", encoding="utf-8", newline="") as f2:
                rows1 = list(csv.DictReader(f1))
                rows2 = list(csv.DictReader(f2))
            self.assertEqual(rows1, rows2)

            # 3. Exact live_alpha_10hz.csv equality + verify_live_alpha_csv pass
            with (src_run / "live_alpha_10hz.csv").open("r", encoding="utf-8", newline="") as f1, (
                imp_run / "live_alpha_10hz.csv"
            ).open("r", encoding="utf-8", newline="") as f2:
                arows1 = list(csv.DictReader(f1))
                arows2 = list(csv.DictReader(f2))
            self.assertEqual(len(arows1), len(arows2))
            for r1, r2 in zip(arows1, arows2):
                for int_col in (
                    "estimate_index",
                    "segment_id",
                    "window_start_sample_index",
                    "window_end_sample_index",
                    "delta_samples_in_segment",
                ):
                    self.assertEqual(r1[int_col], r2[int_col])
                for flt_col in (
                    "window_end_mono_s",
                    "po7_alpha_uv2",
                    "oz_alpha_uv2",
                    "po8_alpha_uv2",
                ):
                    self.assertAlmostEqual(float(r1[flt_col]), float(r2[flt_col]), places=12)

            alpha_verif = auc.verify_live_alpha_csv(imp_run / "live_alpha_10hz.csv")
            self.assertTrue(alpha_verif["file_present"])
            self.assertTrue(alpha_verif["within_segment_deltas_all_25"])
            self.assertEqual(alpha_verif["n_segments"], 2)

            # 4. Exact game_state.jsonl equality
            imp_gs = [
                json.loads(line)
                for line in (imp_run / "game_state.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(imp_gs, built["game_states"])

            # 5. metadata_qc.json honesty flags & seamless analyze_unicorn_check integration
            imp_meta = json.loads((imp_run / "metadata_qc.json").read_text(encoding="utf-8"))
            self.assertTrue(imp_meta["run_info"]["is_replay_import"])
            self.assertEqual(imp_meta["run_info"]["source_gteg"], str(gteg_path))
            self.assertFalse(imp_meta["device"]["local_mac_bluetooth"])
            self.assertEqual(imp_meta["device"]["serial_number"], "UN-2026.08.05")

            # Run offline analyzer on imported directory and verify replay provenance is preserved
            analyzed = auc.analyze_run_dir(imp_run, exclude_s=0.5)
            self.assertTrue(analyzed["run_info"]["is_replay_import"])
            self.assertEqual(analyzed["run_info"]["source_gteg"], str(gteg_path))
            self.assertTrue((imp_run / "posterior_eo_ec_figure.png").is_file())
            self.assertTrue((imp_run / "summary_findings.md").is_file())

    def test_export_honesty_never_falsifies_live_bluetooth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Case A: metadata says local_mac_bluetooth=False
            run_a = td_path / "synth_run"
            _build_synthetic_run_dir(run_a, n_samples=100, live_bluetooth_meta=False)
            g_a = gf.export_run_dir_to_gteg(run_a)
            self.assertEqual(gf.read_gteg(g_a).source_mode, "synthetic_test")

            # Case B: no metadata_qc.json at all
            run_b = td_path / "no_meta_run"
            _build_synthetic_run_dir(run_b, n_samples=100, live_bluetooth_meta=True)
            (run_b / "metadata_qc.json").unlink()
            g_b = gf.export_run_dir_to_gteg(run_b)
            self.assertEqual(gf.read_gteg(g_b).source_mode, "synthetic_test")


class TestGtegReplaySource(unittest.TestCase):
    def test_honesty_properties_chunking_seek_loop_and_event_alignment(self) -> None:
        raw, ts = _make_sample_arrays(n_samples=25, frame_size=10)
        events = [
            {"event_id": 1, "phase": "START", "sample_index": 0, "mono_s": float(ts[0, 1])},
            {"event_id": 2, "phase": "MID", "sample_index": 12, "mono_s": float(ts[12, 1])},
            {"event_id": 3, "phase": "END", "sample_index": 25, "mono_s": float(ts[-1, 1] + 0.004)},
        ]
        game_state = [
            {"tick": 0, "sample_index": 0},
            {"tick": 1, "sample_index": 12},
            {"tick": 2, "sample_index": 24},
        ]

        with tempfile.TemporaryDirectory() as td:
            gteg_path = Path(td) / "replay.gteg"
            gf.write_gteg(gteg_path, raw, ts, events, game_state=game_state)

            src = gf.GtegReplaySource(gteg_path, frame_size=10, speed=1.0, loop=False)

            # Strict honesty invariants (read-only properties)
            self.assertTrue(src.is_replay)
            self.assertEqual(src.source_label, "REPLAY (.gteg)")
            self.assertFalse(src.live_bluetooth_acquisition)
            with self.assertRaises(AttributeError):
                src.is_replay = False  # type: ignore[misc]
            with self.assertRaises(AttributeError):
                src.live_bluetooth_acquisition = True  # type: ignore[misc]
            with self.assertRaises(AttributeError):
                src.source_label = "LIVE"  # type: ignore[misc]

            # Chunking: 25 samples @ frame_size=10 -> [10, 10, 5], then None
            frames = list(src.iter_frames(realtime=False))
            self.assertEqual([f[0].shape for f in frames], [(10, 17), (10, 17), (5, 17)])
            self.assertIsNone(src.read_frame())

            # Reconstructed data & timestamps match bit-exact
            rec_raw = np.vstack([f[0] for f in frames])
            rec_ts = np.vstack([f[1] for f in frames])
            self.assertEqual(rec_raw.dtype, np.float32)
            self.assertEqual(rec_ts.dtype, np.float64)
            self.assertTrue(np.array_equal(rec_raw.view(np.uint32), raw.view(np.uint32)))
            self.assertTrue(np.array_equal(rec_ts, ts))

            # Event dispatch alignment: frame 0 -> START, frame 1 -> MID, frame 2 -> END (sample_index==N)
            self.assertEqual([ev["phase"] for ev in frames[0][2]], ["START"])
            self.assertEqual([ev["phase"] for ev in frames[1][2]], ["MID"])
            self.assertEqual([ev["phase"] for ev in frames[2][2]], ["END"])

            # Mutating returned events must not mutate internal state
            frames[0][2][0]["phase"] = "MUTATED"

            # seek_sample & game_states_for_range
            src.seek_sample(10)
            self.assertEqual(src.position_sample, 10)
            f_mid = src.read_frame()
            assert f_mid is not None
            self.assertEqual(f_mid[0].shape, (10, 17))
            self.assertTrue(np.array_equal(f_mid[0].view(np.uint32), raw[10:20].view(np.uint32)))
            self.assertEqual([ev["phase"] for ev in f_mid[2]], ["MID"])
            self.assertEqual([g["tick"] for g in src.game_states_for_range(10, 20)], [1])

            # Out-of-bounds seek raises unless clamp=True
            with self.assertRaises(ValueError):
                src.seek_sample(-1)
            with self.assertRaises(ValueError):
                src.seek_sample(26)
            self.assertEqual(src.seek_sample(999, clamp=True), 25)
            self.assertIsNone(src.read_frame())

            # Rewind to 0 verifies original START event intact (unmutated)
            src.seek_sample(0)
            f0 = src.read_frame()
            assert f0 is not None
            self.assertEqual([ev["phase"] for ev in f0[2]], ["START"])

            # loop=True wraps cleanly across multiple passes
            loop_src = gf.GtegReplaySource(gteg_path, frame_size=10, speed=1.0, loop=True)
            six_frames = list(loop_src.iter_frames(realtime=False, max_frames=6))
            self.assertEqual(
                [f[0].shape[0] for f in six_frames],
                [10, 10, 5, 10, 10, 5],
            )
            self.assertTrue(
                np.array_equal(
                    six_frames[0][0].view(np.uint32),
                    six_frames[3][0].view(np.uint32),
                )
            )
            self.assertEqual([ev["phase"] for ev in six_frames[3][2]], ["START"])
            self.assertEqual([ev["phase"] for ev in six_frames[5][2]], ["END"])

            # Fast realtime pacing smoke test (25 samples @ 250 Hz / speed=100x -> ~0.001 s)
            rt_src = gf.GtegReplaySource(gteg_path, frame_size=10, speed=50.0, loop=False)
            t_start = time.monotonic()
            rt_frames = list(rt_src.iter_frames(realtime=True))
            elapsed = time.monotonic() - t_start
            self.assertEqual(len(rt_frames), 3)
            self.assertLess(elapsed, 0.5)

    def test_optional_lazy_gpype_source_honesty_and_pipeline(self) -> None:
        import gpype as gp

        class _Collector(gp.INode):
            def __init__(self) -> None:
                super().__init__(
                    input_ports=[
                        gp.IPort.Configuration(
                            name=gp.Constants.Defaults.PORT_IN,
                            timing=gp.Constants.Timing.INHERITED,
                        )
                    ]
                )
                self.blocks: list[np.ndarray] = []

            def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                blk = data.get(gp.Constants.Defaults.PORT_IN)
                if blk is not None:
                    self.blocks.append(np.asarray(blk).copy())
                return {}

        raw, ts = _make_sample_arrays(n_samples=30, frame_size=10)
        events = [
            {"event_id": 1, "phase": "EYES_OPEN_1", "sample_index": 0},
            {"event_id": 2, "phase": "PROTOCOL_END", "sample_index": 30},
        ]
        captured: list[list[dict[str, Any]]] = []

        with tempfile.TemporaryDirectory() as td:
            gteg_path = Path(td) / "gpype_replay.gteg"
            gf.write_gteg(gteg_path, raw, ts, events)

            src = gf.GtegGpypeSource(
                gteg_path,
                frame_size=10,
                loop=False,
                on_events=lambda evs: captured.append(evs),
            )
            self.assertTrue(src.is_replay)
            self.assertEqual(src.source_label, "REPLAY (.gteg)")
            self.assertFalse(src.live_bluetooth_acquisition)

            collector = _Collector()
            pipeline = gp.Pipeline()
            pipeline.connect(src, collector)
            pipeline.start()
            try:
                deadline = time.monotonic() + 2.0
                while len(collector.blocks) < 3 and time.monotonic() < deadline:
                    time.sleep(0.02)
                time.sleep(0.08)
            finally:
                pipeline.stop()
                pipeline.close()

            self.assertEqual(len(collector.blocks), 3)
            for blk in collector.blocks:
                self.assertEqual(blk.shape[0], 10)
                self.assertGreaterEqual(blk.shape[1], 17)
            combined = np.vstack([b[:, :17] for b in collector.blocks]).astype(np.float32)
            self.assertTrue(np.array_equal(combined.view(np.uint32), raw.view(np.uint32)))
            dispatched_phases = [ev["phase"] for group in captured for ev in group]
            self.assertEqual(dispatched_phases, ["EYES_OPEN_1", "PROTOCOL_END"])


class TestSyntheticReplayFixture(unittest.TestCase):
    def test_sample_replay_check_fixture_integrity_signals_gaps_and_replay(self) -> None:
        self.assertTrue(
            FIXTURE_PATH.is_file(),
            f"Required fixture missing: {FIXTURE_PATH}",
        )

        session = gf.read_gteg(FIXTURE_PATH, verify_checksums=True)
        self.assertEqual(session.manifest["format"], "gteg")
        self.assertEqual(session.manifest["version"], "1.0")
        self.assertEqual(session.source_mode, "synthetic_fixture")
        self.assertEqual(session.sample_rate_hz, 250.0)
        self.assertEqual(session.sample_count, 2000)
        self.assertAlmostEqual(session.duration_s, 8.0, places=9)
        self.assertEqual(session.raw_eeg.dtype, np.float32)
        self.assertEqual(session.raw_eeg.shape, (2000, 17))
        self.assertEqual(session.channel_names, gf.CHANNEL_NAMES)
        self.assertEqual(session.montage_eeg, gf.MONTAGE_EEG)

        # Verify distinct identifiable dominant sine frequencies on Fz..Pz (using valid span 0..599)
        fs = 250.0
        expected_peaks = {0: 3.0, 1: 5.0, 2: 7.0, 3: 14.0, 4: 18.0}
        freqs = np.fft.rfftfreq(600, d=1.0 / fs)
        for ch_idx, exp_hz in expected_peaks.items():
            seg = session.raw_eeg[:600, ch_idx].astype(np.float64)
            mag = np.abs(np.fft.rfft(seg - np.mean(seg)))
            peak_hz = float(freqs[int(np.argmax(mag))])
            self.assertAlmostEqual(peak_hz, exp_hz, delta=0.5, msg=f"Channel {ch_idx} peak mismatch")

        # Verify strong EC > EO 10 Hz alpha increase on PO7 (5), Oz (6), PO8 (7)
        for ch_idx, ch_name in ((5, "PO7"), (6, "Oz"), (7, "PO8")):
            _, _, p_eo = auc.alpha_power(session.raw_eeg[0:500, ch_idx].astype(np.float64), fs)
            _, _, p_ec = auc.alpha_power(session.raw_eeg[1450:1950, ch_idx].astype(np.float64), fs)
            self.assertGreater(
                p_ec,
                p_eo * 5.0,
                f"Expected strong EC > EO 10 Hz alpha increase on {ch_name}: EO={p_eo}, EC={p_ec}",
            )

        # Verify both realistic gap modes:
        # 1) Driver gap-fill: validation==0 at [630:645] with counter still advancing +1
        val = session.raw_eeg[:, 16]
        cnt = session.raw_eeg[:, 15]
        self.assertTrue(np.all(val[630:645] == 0.0))
        self.assertTrue(np.all(val[:630] == 1.0))
        self.assertTrue(np.all(val[645:] == 1.0))
        self.assertTrue(np.all(np.diff(cnt[629:646]) == 1.0))
        # 2) Counter gap: +5 jump at index 1400 with validation==1
        self.assertEqual(float(cnt[1400] - cnt[1399]), 5.0)
        self.assertEqual(float(val[1400]), 1.0)

        # Verify sample-indexed events
        phases_and_idx = [(ev["phase"], ev["sample_index"]) for ev in session.events]
        self.assertEqual(
            phases_and_idx,
            [("EYES_OPEN_1", 0), ("EYES_CLOSED_1", 1000), ("PROTOCOL_END", 2000)],
        )

        # Verify alpha_10hz.npy exact 25-sample hop & game_state.jsonl presence
        assert session.alpha_10hz is not None
        self.assertEqual(session.alpha_10hz.dtype, np.float64)
        self.assertEqual(session.alpha_10hz.shape[1], 8)
        self.assertGreater(session.alpha_10hz.shape[0], 10)
        self.assertEqual(session.alpha_10hz_columns, gf.ALPHA_10HZ_COLUMNS)
        # Check every non-NaN delta_samples_in_segment is exact 25
        deltas = session.alpha_10hz[:, 3]
        finite_deltas = deltas[np.isfinite(deltas)]
        self.assertGreater(finite_deltas.size, 0)
        self.assertTrue(np.all(finite_deltas == 25.0))
        # Cross-verify first Oz alpha estimate against analyze_unicorn_check.alpha_power
        _, _, ref_oz_0 = auc.alpha_power(session.raw_eeg[0:500, 6].astype(np.float64), fs)
        self.assertAlmostEqual(float(session.alpha_10hz[0, 6]), ref_oz_0, places=9)

        assert session.game_state is not None
        self.assertEqual(len(session.game_state), 16)

        # Verify GtegReplaySource against the fixture
        src = gf.GtegReplaySource(FIXTURE_PATH, frame_size=10, speed=1.0, loop=False)
        self.assertTrue(src.is_replay)
        self.assertEqual(src.source_label, "REPLAY (.gteg)")
        self.assertFalse(src.live_bluetooth_acquisition)

        all_frames = list(src.iter_frames(realtime=False))
        self.assertEqual(len(all_frames), 200)
        dispatched = [
            (f_idx, ev["phase"], ev["sample_index"])
            for f_idx, (_r, _t, evs) in enumerate(all_frames)
            for ev in evs
        ]
        self.assertEqual(
            dispatched,
            [
                (0, "EYES_OPEN_1", 0),
                (100, "EYES_CLOSED_1", 1000),
                (199, "PROTOCOL_END", 2000),
            ],
        )


class TestGtegCLI(unittest.TestCase):
    def _run_cli(self, *cli_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(WORKSPACE_DIR / "src" / "gteg_format.py"), *cli_args],
            capture_output=True,
            text=True,
        )

    def test_cli_inspect_export_import_smoke(self) -> None:
        # 1. inspect fixture (plain + --json)
        p_txt = self._run_cli("inspect", str(FIXTURE_PATH))
        self.assertEqual(p_txt.returncode, 0, p_txt.stderr)
        self.assertIn("REPLAY (.gteg)", p_txt.stdout)
        self.assertIn("VERIFIED OK", p_txt.stdout)

        p_json = self._run_cli("inspect", str(FIXTURE_PATH), "--json")
        self.assertEqual(p_json.returncode, 0, p_json.stderr)
        summary = json.loads(p_json.stdout)
        self.assertEqual(summary["sample_count"], 2000)
        self.assertTrue(summary["checksums_verified"])
        self.assertEqual(summary["replay_indicator"], "REPLAY (.gteg)")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_run = td_path / "cli_run"
            _build_synthetic_run_dir(src_run, n_samples=200, live_bluetooth_meta=False)
            exported = td_path / "cli_out.gteg"
            imported = td_path / "cli_imported"

            # 2. export
            p_exp = self._run_cli(
                "export", "--run-dir", str(src_run), "--out", str(exported)
            )
            self.assertEqual(p_exp.returncode, 0, p_exp.stderr)
            self.assertTrue(exported.is_file())

            # 3. import
            p_imp = self._run_cli(
                "import", "--gteg", str(exported), "--out-dir", str(imported)
            )
            self.assertEqual(p_imp.returncode, 0, p_imp.stderr)
            self.assertTrue((imported / "raw_eeg.csv").is_file())
            self.assertTrue((imported / "events.csv").is_file())
            self.assertTrue((imported / "metadata_qc.json").is_file())
            meta = json.loads((imported / "metadata_qc.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["run_info"]["is_replay_import"])
            self.assertEqual(meta["run_info"]["source_gteg"], str(exported))

            # 4. inspect tampered archive -> non-zero exit code
            tampered = _rewrite_zip_with_modifications(
                exported, td_path / "tampered_cli.gteg", replace={"events.json": b"[]\n"}
            )
            p_bad = self._run_cli("inspect", str(tampered))
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("SHA-256 checksum mismatch", p_bad.stderr)


class TestArchiveAuditRegressions(unittest.TestCase):
    def test_replay_export_input_output_collision_protection(self) -> None:
        import os
        import nf_doodle_replay as ndr

        raw, ts = _make_sample_arrays(n_samples=60, frame_size=10)
        events = _make_sample_events(60, ts)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "session.gteg"
            gf.write_gteg(src, raw, ts, events)
            orig_bytes = src.read_bytes()

            # 1. --summary-json pointing directly to input --gteg -> non-zero exit, input untouched
            proc_direct = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "nf_doodle_replay.py"),
                    "--gteg",
                    str(src),
                    "--summary-json",
                    str(src),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_direct.returncode, 0)
            self.assertIn("collides with input", proc_direct.stderr)
            self.assertEqual(src.read_bytes(), orig_bytes)

            # 2. Symlink --out-mp4 resolving to input --gteg -> ValueError in API & non-zero in CLI
            sym_mp4 = td_path / "alias.mp4"
            sym_mp4.symlink_to(src)
            with self.assertRaisesRegex(ValueError, "collides with input"):
                ndr.render_doodle_replay_mp4(src, out_mp4=sym_mp4)
            self.assertEqual(src.read_bytes(), orig_bytes)

            proc_sym = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "nf_doodle_replay.py"),
                    "--gteg",
                    str(src),
                    "--out-mp4",
                    str(sym_mp4),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_sym.returncode, 0)
            self.assertEqual(src.read_bytes(), orig_bytes)

            # 3. Hardlink --summary-json samefile collision -> non-zero exit, input untouched
            hard_summary = td_path / "hard_summary.json"
            os.link(src, hard_summary)
            proc_hard = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "nf_doodle_replay.py"),
                    "--gteg",
                    str(src),
                    "--summary-json",
                    str(hard_summary),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_hard.returncode, 0)
            self.assertEqual(src.read_bytes(), orig_bytes)

            # 4. Output-vs-output collision (--out-mp4 == --summary-json, explicit and default)
            same_out = td_path / "same.mp4"
            proc_pair = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "nf_doodle_replay.py"),
                    "--gteg",
                    str(src),
                    "--out-mp4",
                    str(same_out),
                    "--summary-json",
                    str(td_path / "." / "same.mp4"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_pair.returncode, 0)
            self.assertIn("resolve to the same destination", proc_pair.stderr)
            self.assertFalse(same_out.exists())

            default_mp4 = src.with_name(f"{src.stem}_doodle_replay.mp4")
            proc_default_pair = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "nf_doodle_replay.py"),
                    "--gteg",
                    str(src),
                    "--summary-json",
                    str(default_mp4),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_default_pair.returncode, 0)
            self.assertFalse(default_mp4.exists())

    def test_import_folder_mixing_prevention_and_clean_atomic_overwrite(self) -> None:
        raw, ts = _make_sample_arrays(n_samples=60, frame_size=10)
        alpha = np.array(
            [[1.0, 0.0, 59.0, np.nan, float(ts[-1, 1]), 10.0, 20.0, 15.0]],
            dtype=np.float64,
        )
        gs = [{"tick": 0, "sample_index": 0, "score": 5}]

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rich_gteg = td_path / "rich.gteg"
            raw_only_gteg = td_path / "raw_only.gteg"
            gf.write_gteg(rich_gteg, raw, ts, [], alpha_10hz=alpha, game_state=gs)
            gf.write_gteg(raw_only_gteg, raw, ts, [])

            dest = td_path / "import_dest"
            # Existing empty dir is allowed with overwrite=False
            dest.mkdir()
            gf.import_gteg_to_run_dir(rich_gteg, dest, overwrite=False)
            self.assertTrue((dest / "live_alpha_10hz.csv").is_file())
            self.assertTrue((dest / "alpha_10hz.npy").is_file())
            self.assertTrue((dest / "game_state.jsonl").is_file())
            (dest / "stale_marker.txt").write_text("stale", encoding="utf-8")

            # Existing non-empty dir rejected by default (overwrite=False) without mutating files
            with self.assertRaises(FileExistsError):
                gf.import_gteg_to_run_dir(raw_only_gteg, dest)
            self.assertTrue((dest / "stale_marker.txt").is_file())
            self.assertTrue((dest / "game_state.jsonl").is_file())

            # Destination containing source archive rejected cleanly
            with self.assertRaises(ValueError):
                gf.import_gteg_to_run_dir(raw_only_gteg, td_path, overwrite=True)

            # Corrupt .gteg with overwrite=True leaves existing dest completely intact
            corrupt = td_path / "corrupt.gteg"
            corrupt.write_bytes(b"not a zip")
            with self.assertRaises(ValueError):
                gf.import_gteg_to_run_dir(corrupt, dest, overwrite=True)
            self.assertTrue((dest / "stale_marker.txt").is_file())

            # overwrite=True cleanly replaces dest with ZERO stale alpha/game_state/marker files!
            gf.import_gteg_to_run_dir(raw_only_gteg, dest, overwrite=True)
            self.assertTrue((dest / "raw_eeg.csv").is_file())
            self.assertFalse((dest / "live_alpha_10hz.csv").exists())
            self.assertFalse((dest / "alpha_10hz.npy").exists())
            self.assertFalse((dest / "game_state.jsonl").exists())
            self.assertFalse((dest / "stale_marker.txt").exists())

            # Re-exporting cleaned dest yields a pure raw-only archive (zero stale mixing)
            re_exp = gf.export_run_dir_to_gteg(dest, td_path / "re_raw_only.gteg")
            s_re = gf.read_gteg(re_exp, verify_checksums=True)
            self.assertIsNone(s_re.alpha_10hz)
            self.assertIsNone(s_re.game_state)

            # CLI rejects non-empty dest without --overwrite, succeeds with --overwrite
            p_rej = subprocess.run(
                [sys.executable, str(WORKSPACE_DIR / "src" / "gteg_format.py"), "import", "--gteg", str(rich_gteg), "--out-dir", str(dest)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_rej.returncode, 0)
            p_ok = subprocess.run(
                [sys.executable, str(WORKSPACE_DIR / "src" / "gteg_format.py"), "import", "--gteg", str(rich_gteg), "--out-dir", str(dest), "--overwrite"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertTrue((dest / "game_state.jsonl").is_file())

    def test_lossless_roundtrip_provenance_timestamps_typed_events_custom_manifest_and_extra_alpha(self) -> None:
        raw, ts = _make_sample_arrays(n_samples=60, frame_size=10)
        # Sub-nanosecond / full-precision float64 timestamps & distinct start_mono_s
        ts[:, 1] = 123456.78901234567 + np.arange(60, dtype=np.float64) * 0.004000000001
        exact_start_mono = 123456.70000000012
        high_counters = np.arange((1 << 24) - 2, (1 << 24) - 2 + 60, dtype=np.uint32)
        raw[:, 15] = high_counters.astype(np.float32)

        typed_events = [
            {
                "event_id": 1,
                "phase": "CUSTOM_TYPED",
                "condition": "TEST",
                "block_index": 0,
                "scheduled_elapsed_s": 0.1234567890123,
                "actual_elapsed_s": 0.1234567890125,
                "mono_s": float(ts[0, 1]),
                "wall_utc_iso": "2026-12-03T13:30:00.123+00:00",
                "sample_index": 0,
                "hardware_counter": 9007199254740993,  # > 2^53 exact Python int
                "cue_sound": "",
                "cue_speech": "",
                "flag_bool": True,
                "count_int": 42,
                "ratio_flt": 1.25,
                "null_field": None,
                "empty_str": "",
                "nested_obj": {"k": [1, False, None, 9007199254740995]},
            }
        ]
        # Structured alpha_10hz with extra fields (int + float)
        struct_dtype = np.dtype(
            [(col, np.float64) for col in gf.ALPHA_10HZ_COLUMNS]
            + [("alpha_ratio", np.float64), ("quality_code", np.int64)]
        )
        struct_alpha = np.zeros(2, dtype=struct_dtype)
        struct_alpha["segment_id"] = [1.0, 1.0]
        struct_alpha["window_start_sample_index"] = [0.0, 25.0]
        struct_alpha["window_end_sample_index"] = [499.0, 524.0]
        struct_alpha["delta_samples_in_segment"] = [np.nan, 25.0]
        struct_alpha["window_end_mono_s"] = [float(ts[10, 1]), float(ts[35, 1])]
        struct_alpha["po7_alpha_uv2"] = [12.3456789012345, 13.5]
        struct_alpha["oz_alpha_uv2"] = [22.9876543210987, 24.5]
        struct_alpha["po8_alpha_uv2"] = [11.1111111111111, 12.25]
        struct_alpha["alpha_ratio"] = [1.4142135623730951, 1.7320508075688772]
        struct_alpha["quality_code"] = [7, 9]

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            orig_gteg = td_path / "live_orig.gteg"
            gf.write_gteg(
                orig_gteg,
                raw,
                ts,
                typed_events,
                manifest_extra={
                    "source_mode": "live_bluetooth",
                    "start_mono_s": exact_start_mono,
                    "start_wall_utc_iso": "2026-12-03T13:30:00.123+00:00",
                    "recording_end_reason": "user_stop",
                    "device": {"serial": "UN-2026.08.05", "model": "Unicorn Hybrid Black"},
                    "custom_study_meta": {"subject": "S42", "active": True, "score": 3.141592653589793},
                },
                alpha_10hz=struct_alpha,
                counters_u32=high_counters,
            )

            run_dir = td_path / "imported_live"
            gf.import_gteg_to_run_dir(orig_gteg, run_dir)
            self.assertTrue((run_dir / "events.json").is_file())
            self.assertTrue((run_dir / "manifest_origin.json").is_file())
            self.assertTrue((run_dir / "alpha_10hz.npy").is_file())
            self.assertTrue((run_dir / "counters.npy").is_file())

            # Re-export back to .gteg
            re_gteg = gf.export_run_dir_to_gteg(run_dir, td_path / "re_exported.gteg")
            s_re = gf.read_gteg(re_gteg, verify_checksums=True)

            # Original source_mode preserved + derived_from_replay=True!
            self.assertEqual(s_re.source_mode, "live_bluetooth")
            self.assertIs(s_re.manifest.get("derived_from_replay"), True)
            self.assertEqual(s_re.manifest["start_mono_s"], exact_start_mono)
            self.assertEqual(s_re.manifest["recording_end_reason"], "user_stop")
            self.assertEqual(
                s_re.manifest["custom_study_meta"],
                {"subject": "S42", "active": True, "score": 3.141592653589793},
            )
            self.assertEqual(s_re.manifest["device"]["serial"], "UN-2026.08.05")
            self.assertEqual(s_re.manifest["device"]["model"], "Unicorn Hybrid Black")

            # Bit-exact timestamps & uint32 counters > 2^24
            self.assertTrue(np.array_equal(s_re.timestamps, ts))
            assert s_re.counters_u32 is not None
            self.assertEqual(s_re.counters_u32.dtype, np.uint32)
            self.assertTrue(np.array_equal(s_re.counters_u32, high_counters))

            # Exact typed events (including bool, large int > 2^53, None vs "", nested)
            self.assertEqual(s_re.events, typed_events)
            ev0 = s_re.events[0]
            self.assertIs(ev0["flag_bool"], True)
            self.assertEqual(ev0["hardware_counter"], 9007199254740993)
            self.assertIs(type(ev0["hardware_counter"]), int)
            self.assertIs(type(ev0["count_int"]), int)
            self.assertIsNone(ev0["null_field"])
            self.assertEqual(ev0["empty_str"], "")

            # Exact structured alpha_10hz with extra fields
            assert s_re.alpha_10hz is not None
            self.assertEqual(s_re.alpha_10hz.dtype, struct_dtype)
            self.assertEqual(list(s_re.alpha_10hz["quality_code"]), [7, 9])
            self.assertAlmostEqual(float(s_re.alpha_10hz["alpha_ratio"][0]), 1.4142135623730951, places=15)

    def test_enrichment_preserves_extra_members_protects_core_keys_and_serializes_concurrent_writers(self) -> None:
        import concurrent.futures
        import eeg_plugin_sdk

        raw, ts = _make_sample_arrays(n_samples=50, frame_size=10)
        high_counters = np.arange((1 << 24) - 5, (1 << 24) - 5 + 50, dtype=np.uint32)
        extra_csv_bytes = b"col_a,col_b\n1,hello\n2,world\n"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_path = td_path / "enrich_target.gteg"
            gf.write_gteg(
                gteg_path,
                raw,
                ts,
                [{"event_id": 1, "phase": "BASE", "sample_index": 0}],
                manifest_extra={"source_mode": "synthetic_test", "recording_end_reason": "user_stop"},
                counters_u32=high_counters,
                extra_members={"extra_notes.csv": extra_csv_bytes},
            )

            # 1. Core manifest keys MUST be rejected with ValueError
            protected = (
                "format",
                "version",
                "device",
                "sample_rate_hz",
                "channels",
                "channel_names",
                "montage_eeg",
                "eeg_channels",
                "telemetry_channels",
                "source_mode",
                "acquisition_mode",
                "start_wall_utc_iso",
                "start_mono_s",
                "sha256",
                "sample_count",
                "duration_s",
                "recording_end_reason",
                "",
                "   ",
            )
            for bad_key in protected:
                with self.subTest(bad_key=bad_key):
                    with self.assertRaises(ValueError):
                        eeg_plugin_sdk.enrich_gteg_manifest_key(gteg_path, bad_key, {"forged": True})

            # 2. Enriching preserves extra ZIP member + SHA-256 + counters.npy
            eeg_plugin_sdk.enrich_gteg_manifest_key(gteg_path, "plugin_alpha", {"v": 1})
            sess = gf.read_gteg(gteg_path, verify_checksums=True)
            self.assertEqual(sess.extra_members, {"extra_notes.csv": extra_csv_bytes})
            self.assertIn("extra_notes.csv", sess.manifest["sha256"])
            self.assertEqual(sess.manifest["plugin_alpha"], {"v": 1})
            assert sess.counters_u32 is not None
            self.assertTrue(np.array_equal(sess.counters_u32, high_counters))

            # 3. Concurrent enrichment across threads (including symlink alias) loses ZERO updates!
            sym_alias = td_path / "alias.gteg"
            sym_alias.symlink_to(gteg_path)

            def _worker(idx: int) -> None:
                p = sym_alias if idx % 2 == 1 else gteg_path
                eeg_plugin_sdk.enrich_gteg_manifest_key(
                    p,
                    f"concurrent_plugin_{idx}",
                    {"worker": idx},
                    events=[{"phase": f"CONC_{idx}", "sample_index": idx}],
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(_worker, i) for i in range(8)]
                for f in futs:
                    f.result()

            final_sess = gf.read_gteg(gteg_path, verify_checksums=True)
            for i in range(8):
                self.assertEqual(final_sess.manifest[f"concurrent_plugin_{i}"], {"worker": i})
            phases = {ev["phase"] for ev in final_sess.events}
            for i in range(8):
                self.assertIn(f"CONC_{i}", phases)
            self.assertEqual(final_sess.extra_members, {"extra_notes.csv": extra_csv_bytes})

    def test_streaming_chunked_npy_parity_and_counters_backwards_compat(self) -> None:
        from unittest.mock import patch

        raw, ts = _make_sample_arrays(n_samples=300, frame_size=10)
        wrap_counters = np.array(
            [
                *((1 << 24) - 2 + i for i in range(150)),
                *((1 << 32) - 10 + i for i in range(10)),
                *(i for i in range(140)),
            ],
            dtype=np.uint32,
        )
        with tempfile.TemporaryDirectory() as td:
            gteg_path = Path(td) / "chunked.gteg"
            # Force tiny 1024-byte streaming chunks to exercise multi-chunk write & read paths
            with patch.object(gf, "_STREAM_CHUNK_BYTES", 1024):
                gf.write_gteg(gteg_path, raw, ts, [], counters_u32=wrap_counters)
                sess = gf.read_gteg(gteg_path, verify_checksums=True)
            # Verify raw_eeg.npy bytes inside ZIP are bit-identical to np.save
            with zipfile.ZipFile(gteg_path, "r") as zf:
                expected_buf = io.BytesIO()
                np.save(expected_buf, raw, allow_pickle=False)
                self.assertEqual(zf.read("raw_eeg.npy"), expected_buf.getvalue())
            self.assertTrue(np.array_equal(sess.raw_eeg.view(np.uint32), raw.view(np.uint32)))
            self.assertTrue(np.array_equal(sess.timestamps, ts))
            assert sess.counters_u32 is not None
            self.assertTrue(np.array_equal(sess.counters_u32, wrap_counters))

        # Backwards compatibility: existing fixture without counters.npy loads with counters_u32=None
        fixture_sess = gf.read_gteg(FIXTURE_PATH, verify_checksums=True)
        self.assertIsNone(fixture_sess.counters_u32)

    def test_gpype_source_honors_speed_pacing(self) -> None:
        import gpype as gp

        class _CounterCollector(gp.INode):
            def __init__(self) -> None:
                super().__init__(
                    input_ports=[
                        gp.IPort.Configuration(
                            name=gp.Constants.Defaults.PORT_IN,
                            timing=gp.Constants.Timing.INHERITED,
                        )
                    ]
                )
                self.n_samples = 0

            def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                blk = data.get(gp.Constants.Defaults.PORT_IN)
                if blk is not None:
                    self.n_samples += int(blk.shape[0])
                return {}

        # 120 samples @ 250 Hz = 0.48 s nominal; speed=10 -> ~0.048 s
        raw, ts = _make_sample_arrays(n_samples=120, frame_size=10)
        with tempfile.TemporaryDirectory() as td:
            gteg_path = Path(td) / "speed_test.gteg"
            gf.write_gteg(gteg_path, raw, ts, [])

            def _run_at_speed(speed_val: float) -> float:
                src = gf.GtegGpypeSource(gteg_path, frame_size=10, speed=speed_val, loop=False)
                self.assertEqual(src.speed, speed_val)
                col = _CounterCollector()
                pipe = gp.Pipeline()
                pipe.connect(src, col)
                t0 = time.monotonic()
                pipe.start()
                try:
                    deadline = t0 + 3.0
                    while col.n_samples < 120 and time.monotonic() < deadline:
                        time.sleep(0.005)
                    elapsed = time.monotonic() - t0
                finally:
                    pipe.stop()
                    pipe.close()
                self.assertEqual(col.n_samples, 120)
                return elapsed

            t_1x = _run_at_speed(1.0)
            t_10x = _run_at_speed(10.0)
            self.assertGreater(t_1x, 0.30, f"Expected speed=1.0 to take ~0.48 s, took {t_1x:.3f}s")
            self.assertLess(t_10x, t_1x / 3.5, f"Expected speed=10 to be much faster: 1x={t_1x:.3f}s vs 10x={t_10x:.3f}s")

    def test_standalone_doodle_readonly_help_and_no_clobber_cli(self) -> None:
        import os

        # 1. --help runs strictly stdlib-only without touching Qt or creating qt_plugins_mirror
        env = dict(os.environ)
        env.pop("QT_PLUGIN_PATH", None)
        probe = (
            "import sys\n"
            f"sys.path.insert(0, {str(WORKSPACE_DIR)!r})\n"
            f"sys.path.insert(0, {str(WORKSPACE_DIR / 'src')!r})\n"
            "import nf_doodle_plugin as ndp\n"
            "assert 'PySide6' not in sys.modules, 'PySide6 imported eagerly!'\n"
            "try:\n"
            "    ndp.parse_args(['--help'])\n"
            "except SystemExit as e:\n"
            "    assert e.code == 0\n"
            "assert 'PySide6' not in sys.modules, 'PySide6 imported during --help!'\n"
            "print('READONLY_HELP_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("READONLY_HELP_OK", proc.stdout)

        # 1b. Running nf_doodle_plugin.py --help directly from a chmod 0o555 read-only directory succeeds
        #     and never creates qt_plugins_mirror under Path(__file__).resolve().parent
        import shutil
        with tempfile.TemporaryDirectory() as ro_td:
            ro_dir = Path(ro_td) / "ro_pkg"
            ro_dir.mkdir()
            ro_script = ro_dir / "nf_doodle_plugin.py"
            shutil.copy2(WORKSPACE_DIR / "src" / "nf_doodle_plugin.py", ro_script)
            ro_dir.chmod(0o555)
            try:
                p_help = subprocess.run(
                    [sys.executable, str(ro_script), "--help"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_help.returncode, 0, f"STDERR:\n{p_help.stderr}")
                self.assertIn("--overwrite", p_help.stdout)
                self.assertFalse((ro_dir / "qt_plugins_mirror").exists())
            finally:
                ro_dir.chmod(0o755)

        # 2. No-clobber auto-record destination unless --overwrite is explicitly passed
        import nf_doodle_plugin as ndp

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td) / "logs"
            log_dir.mkdir()
            # Fresh dir -> session.gteg
            a0 = ndp.parse_args(["--simulate", "--log-dir", str(log_dir)])
            self.assertFalse(a0.overwrite)
            self.assertEqual(a0.auto_record, log_dir / "session.gteg")

            # Existing session.gteg without --overwrite -> session_001.gteg
            (log_dir / "session.gteg").write_bytes(b"earlier")
            a1 = ndp.parse_args(["--simulate", "--log-dir", str(log_dir)])
            self.assertEqual(a1.auto_record, log_dir / "session_001.gteg")
            self.assertEqual((log_dir / "session.gteg").read_bytes(), b"earlier")

            # Existing session_001.gteg too -> session_002.gteg
            (log_dir / "session_001.gteg").write_bytes(b"second")
            a2 = ndp.parse_args(["--simulate", "--log-dir", str(log_dir)])
            self.assertEqual(a2.auto_record, log_dir / "session_002.gteg")

            # Explicit --overwrite -> allows session.gteg
            a3 = ndp.parse_args(["--simulate", "--log-dir", str(log_dir), "--overwrite"])
            self.assertTrue(a3.overwrite)
            self.assertEqual(a3.auto_record, log_dir / "session.gteg")


if __name__ == "__main__":
    unittest.main()
