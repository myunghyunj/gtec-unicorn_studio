#!/usr/bin/env python3
"""Offline synthetic unit tests for unicorn_hardware_check.py and analyze_unicorn_check.py.

Strict Separation Rule (process_plan.md §4):
These synthetic tests verify mathematical parity, QC edge cases, sample-count-driven
10 Hz live alpha spacing, CSV lossless round-tripping, Qt plugin mirror non-hidden
flags, and end-to-end offline analysis only. Synthetic signals NEVER substitute for
live macOS Bluetooth acquisition from the physical Unicorn Hybrid Black headset.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import analyze_unicorn_check as auc
import unicorn_hardware_check as uhc
import gpype as gp


def _load_lsl_oz_from_zip() -> types.ModuleType:
    """Load team module lsl_oz.py from unicorn-lsl.zip, or independent Hann reference."""
    zip_path = WORKSPACE_DIR / "unicorn-lsl.zip"
    if not zip_path.is_file():
        from scipy.signal import periodogram as _sp_periodogram

        def _ref_alpha_power(samples, sampling_rate):
            frequency, density = _sp_periodogram(
                samples, fs=sampling_rate, window="hann", detrend="constant", scaling="density"
            )
            alpha_band = (frequency >= 8.0) & (frequency <= 12.0)
            return float(density[alpha_band].sum() * (frequency[1] - frequency[0]))

        mod = types.ModuleType("lsl_oz_reference")
        mod.alpha_power = _ref_alpha_power  # type: ignore[attr-defined]
        return mod
    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [n for n in zf.namelist() if n.endswith("lsl_oz.py")]
        if not matches:
            raise FileNotFoundError("lsl_oz.py not found inside unicorn-lsl.zip")
        source = zf.read(matches[0]).decode("utf-8")

    mod = types.ModuleType("lsl_oz_from_zip")
    mod.__file__ = f"{zip_path}!/{matches[0]}"
    with patch.dict(sys.modules, {"pylsl": MagicMock()}):
        exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def _write_synthetic_run_dir(
    run_dir: Path,
    *,
    duration_s: float = 62.0,
    fs: float = 250.0,
    frame_size: int = 10,
    eo1_start_sample: int = 250,
    eo_amp_uv: float = 8.0,
    ec_amp_uv: float = 25.0,
    transition_spike_uv: float = 0.0,
    dropout_slice: tuple[int, int] | None = None,
    partial_abort: bool = False,
    write_metadata: bool = True,
    write_live_alpha: bool = True,
    seed: int = 42,
) -> Path:
    """Create a synthetic timestamped run directory with raw_eeg.csv, events.csv, etc."""
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_total = int(round(duration_s * fs))
    t = np.arange(n_total, dtype=np.float64) / fs

    # Background broadband noise (~5 uV RMS) across all 8 EEG channels
    eeg = rng.normal(0.0, 5.0, size=(n_total, 8)).astype(np.float64)

    # 15-s blocks starting at eo1_start_sample: EO1, EC1, EO2, EC2
    block_len = int(round(15.0 * fs))
    block_defs = [
        ("EYES_OPEN_1", "EO", 1, 0.0, "Glass.aiff", "Eyes open"),
        ("EYES_CLOSED_1", "EC", 2, 15.0, "Submarine.aiff", "Eyes closed"),
        ("EYES_OPEN_2", "EO", 3, 30.0, "Glass.aiff", "Eyes open"),
        ("EYES_CLOSED_2", "EC", 4, 45.0, "Submarine.aiff", "Eyes closed"),
    ]

    for idx, (_, cond, _, _, _, _) in enumerate(block_defs):
        s0 = eo1_start_sample + idx * block_len
        s1 = min(n_total, s0 + block_len)
        if s0 >= n_total:
            break
        amp = ec_amp_uv if cond == "EC" else eo_amp_uv
        sine_10 = amp * np.sin(2.0 * np.pi * 10.0 * t[s0:s1])
        for ch_i in (5, 6, 7):  # PO7, Oz, PO8
            eeg[s0:s1, ch_i] += sine_10
        if transition_spike_uv > 0.0:
            s_ex = min(s1, s0 + 500)
            burst = transition_spike_uv * np.sin(2.0 * np.pi * 10.0 * t[s0:s_ex])
            for ch_i in (5, 6, 7):
                eeg[s0:s_ex, ch_i] += burst

    # Add realistic DC offsets (~+1000..+5000 uV) as seen on raw unfiltered Unicorn EEG
    for ch_i in range(8):
        eeg[:, ch_i] += 1000.0 * (ch_i + 1)

    eeg_f32 = eeg.astype(np.float32)

    accel = np.zeros((n_total, 3), dtype=np.float32)
    accel[:, 2] = 1.0 + rng.normal(0.0, 0.005, size=n_total).astype(np.float32)
    gyro = rng.normal(0.0, 0.3, size=(n_total, 3)).astype(np.float32)
    battery = np.linspace(92.0, 91.0, n_total, dtype=np.float32)
    counter = np.arange(1, n_total + 1, dtype=np.float64)
    validation = np.ones(n_total, dtype=np.float64)

    if dropout_slice is not None:
        d0, d1 = dropout_slice
        validation[d0:d1] = 0.0  # driver gap-fill (counter keeps advancing)
        eeg_f32[d0:d1, 5:8] = 0.0  # sudden step to 0 uV during dropout

    t0_mono = 1000.0
    raw_path = run_dir / "raw_eeg.csv"
    with raw_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(auc.RAW_CSV_COLUMNS) + "\n")
        frame_id = 0
        for s0 in range(0, n_total, frame_size):
            s1 = min(n_total, s0 + frame_size)
            frame_mono = t0_mono + (s1 / fs)
            wall_iso = "2026-12-03T13:00:00.000+00:00"
            for i in range(s0, s1):
                parts = [
                    str(i),
                    str(frame_id),
                    f"{frame_mono:.6f}",
                    wall_iso,
                ]
                for c in range(8):
                    parts.append(f"{float(eeg_f32[i, c]):.9g}")
                for c in range(3):
                    parts.append(f"{float(accel[i, c]):.9g}")
                for c in range(3):
                    parts.append(f"{float(gyro[i, c]):.9g}")
                parts.append(f"{float(battery[i]):.9g}")
                parts.append(f"{counter[i]:.0f}")
                parts.append(f"{validation[i]:.0f}")
                fh.write(",".join(parts) + "\n")
            frame_id += 1

    events_path = run_dir / "events.csv"
    with events_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(auc.EVENTS_CSV_COLUMNS)
        if partial_abort:
            ev_s0 = eo1_start_sample
            ev_t0 = t0_mono + (ev_s0 / fs)
            writer.writerow(
                [
                    1,
                    "EYES_OPEN_1",
                    "EO",
                    1,
                    "0.000",
                    "0.000000",
                    f"{ev_t0:.6f}",
                    "2026-12-03T13:00:01.000+00:00",
                    ev_s0,
                    int(counter[ev_s0]),
                    "Glass.aiff",
                    "Eyes open",
                ]
            )
            abort_idx = min(n_total - 1, eo1_start_sample + int(round(10.0 * fs)))
            abort_t = t0_mono + (abort_idx / fs)
            writer.writerow(
                [
                    2,
                    "PROTOCOL_ABORTED",
                    "ABORT",
                    -1,
                    "10.000",
                    "10.000000",
                    f"{abort_t:.6f}",
                    "2026-12-03T13:00:11.000+00:00",
                    abort_idx,
                    int(counter[abort_idx]),
                    "",
                    "Synthetic Bluetooth stall abort",
                ]
            )
        else:
            ev_id = 0
            for idx, (phase, cond, bidx, sched_s, sound, speech) in enumerate(block_defs):
                ev_id += 1
                sidx = eo1_start_sample + idx * block_len
                t_ev = t0_mono + (sidx / fs)
                writer.writerow(
                    [
                        ev_id,
                        phase,
                        cond,
                        bidx,
                        f"{sched_s:.3f}",
                        f"{sched_s:.6f}",
                        f"{t_ev:.6f}",
                        "2026-12-03T13:00:01.000+00:00",
                        sidx,
                        int(counter[min(sidx, n_total - 1)]),
                        sound,
                        speech,
                    ]
                )
            ev_id += 1
            end_sidx = eo1_start_sample + 4 * block_len
            t_end = t0_mono + (end_sidx / fs)
            writer.writerow(
                [
                    ev_id,
                    "PROTOCOL_END",
                    "END",
                    5,
                    "60.000",
                    "60.000000",
                    f"{t_end:.6f}",
                    "2026-12-03T13:01:01.000+00:00",
                    end_sidx,
                    int(counter[min(end_sidx, n_total - 1)]),
                    "Hero.aiff",
                    "Recording complete. You may open your eyes.",
                ]
            )

    if write_live_alpha:
        node = uhc.LiveAlphaPowerNode(csv_path=run_dir / "live_alpha_10hz.csv")
        node.start()
        alpha_in = np.column_stack(
            (eeg_f32[:, 5], eeg_f32[:, 6], eeg_f32[:, 7], counter, validation)
        ).astype(np.float32)
        for s0 in range(0, n_total, frame_size):
            node.step({uhc.PORT_IN: alpha_in[s0 : min(n_total, s0 + frame_size)]})
        node.close()

    if write_metadata:
        meta = {
            "schema_version": "1.0",
            "run_info": {
                "run_id": run_dir.name,
                "run_dir": str(run_dir),
                "created_utc": "2026-12-03T13:00:00.000+00:00",
                "argv": ["unicorn_hardware_check.py", "--serial", "UN-SYNTH.00.01"],
                "relaunch_script": str(run_dir / "relaunch_command.sh"),
            },
            "environment": {
                "os": "Darwin",
                "macos_version": "27.3",
                "arch": "arm64",
                "python_version": "3.14.5",
                "python_executable": sys.executable,
                "gpype_version": str(gp.__version__),
                "gpype_api_version": str(gp.API_VERSION),
                "gtec_unicorn_version": "2.0.0",
                "native_api_version": "1.1.0",
                "deployment_report": {},
                "qt_plugin_path": os.environ.get("QT_PLUGIN_PATH", ""),
            },
            "device": {
                "source_type": "gp.HybridBlack",
                "local_mac_bluetooth": True,
                "serial_number": "UN-SYNTH.00.01",
                "firmware_version": "1.14",
                "device_version": "1.0",
                "pcb_version": [1, 0],
                "enclosure_version": [1, 0],
                "sampling_rate_hz": 250,
                "eeg_channel_count": 8,
                "adc_range_from_device": True,
                "bluetooth_adapter": None,
                "montage_provenance": uhc.MONTAGE_PROVENANCE,
                "channels": [
                    {
                        "index": i,
                        "device_name": f"EEG {i + 1}",
                        "label": lbl,
                        "unit": "uV",
                        "range": [-750000.0, 750000.0],
                        "enabled": True,
                    }
                    for i, lbl in enumerate(auc.EEG_LABELS)
                ],
            },
            "acquisition_config": {
                "frame_size": frame_size,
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
            },
            "stage_status": {
                "last_successful_stage": "Stage 3",
                "failed_stage": None,
                "error_type": None,
                "error_message": None,
                "protocol_completed": not partial_abort,
            },
        }
        auc.atomic_write_json(run_dir / "metadata_qc.json", meta)

    return run_dir


class TestUnicornCheck(unittest.TestCase):
    """Comprehensive synthetic offline test suite matching process_plan.md §4."""

    # ------------------------------------------------------------------
    # Test 1: Verbatim lsl_oz.py spectral parity & analytical sine test
    # ------------------------------------------------------------------
    def test_alpha_power_matches_lsl_oz_verbatim(self) -> None:
        lsl_oz = _load_lsl_oz_from_zip()
        fs = 250.0
        n = 500
        t = np.arange(n, dtype=np.float64) / fs

        # Analytical 10 Hz sine: A = 20 uV -> power = A^2 / 2 = 200.0 uV^2, plus DC offset
        sine_10 = 20.0 * np.sin(2.0 * np.pi * 10.0 * t) + 123.4
        ref_sine = lsl_oz.alpha_power(sine_10, fs)
        freqs, density, got_sine = auc.alpha_power(sine_10, fs)
        got_live = uhc._compute_alpha_power_uv2(sine_10, fs)

        self.assertEqual(freqs.size, 251)
        self.assertAlmostEqual(float(freqs[1] - freqs[0]), 0.5, places=12)
        self.assertTrue(np.isclose(got_sine, ref_sine, rtol=1e-12, atol=0.0))
        self.assertTrue(np.isclose(got_live, ref_sine, rtol=1e-12, atol=0.0))
        self.assertAlmostEqual(got_sine, 200.0, delta=1e-3)
        self.assertAlmostEqual(ref_sine, 200.0, delta=1e-3)

        # Broadband + alpha + 60 Hz line noise + large DC offset
        rng = np.random.default_rng(12345)
        mixed = (
            -4567.89
            + rng.normal(0.0, 12.0, size=n)
            + 14.0 * np.sin(2.0 * np.pi * 9.5 * t + 0.4)
            + 8.5 * np.sin(2.0 * np.pi * 11.2 * t - 1.1)
            + 30.0 * np.sin(2.0 * np.pi * 60.0 * t)
        )
        ref_mixed = lsl_oz.alpha_power(mixed, fs)
        _, _, got_mixed = auc.alpha_power(mixed, fs)
        got_mixed_live = uhc._compute_alpha_power_uv2(mixed, fs)
        self.assertTrue(np.isclose(got_mixed, ref_mixed, rtol=1e-12, atol=0.0))
        self.assertTrue(np.isclose(got_mixed_live, ref_mixed, rtol=1e-12, atol=0.0))

        # Float32 caller-dtype parity
        mixed_f32 = mixed.astype(np.float32)
        self.assertTrue(
            np.isclose(
                auc.alpha_power_uv2(mixed_f32, fs),
                lsl_oz.alpha_power(mixed_f32, fs),
                rtol=1e-12,
                atol=0.0,
            )
        )

        # Inclusive 8.0 Hz and 12.0 Hz boundary bins both included (matches lsl_oz.py)
        for boundary_hz in (8.0, 12.0):
            b_sig = 10.0 * np.sin(2.0 * np.pi * boundary_hz * t)
            ref_b = lsl_oz.alpha_power(b_sig, fs)
            _, _, got_b = auc.alpha_power(b_sig, fs)
            self.assertTrue(np.isclose(got_b, ref_b, rtol=1e-12, atol=0.0))
            self.assertGreater(got_b, 20.0)

    # ------------------------------------------------------------------
    # Test 2: 2.0-s (500-sample) transition exclusion & exact 44 win/block
    # ------------------------------------------------------------------
    def test_transition_exclusion_and_window_count(self) -> None:
        # Direct unit check: 13.0 s = 3250 samples -> floor((3250 - 500) / 63) + 1 = 44
        clean_block = np.ones(3250, dtype=np.float64)
        wins = auc.extract_valid_windows(
            clean_block,
            counter=np.arange(1, 3251, dtype=np.float64),
            validation=np.ones(3250, dtype=np.float64),
            win_samples=500,
            hop_samples=63,
        )
        self.assertEqual(len(wins), 44)
        self.assertTrue(all(w.shape == (500,) for w in wins))

        # Full 60-s run with huge 5000 uV burst confined strictly to the first 500 samples of each block
        with tempfile.TemporaryDirectory() as td:
            run_dir = _write_synthetic_run_dir(
                Path(td) / "20261203_220000_unicorn_check",
                duration_s=60.0,
                eo1_start_sample=0,
                eo_amp_uv=10.0,  # ~50 uV^2 (+ small broadband noise)
                ec_amp_uv=20.0,  # ~200 uV^2 (+ small broadband noise)
                transition_spike_uv=5000.0,  # massive burst strictly inside [0, 500) of each block
                write_live_alpha=False,
            )
            res = auc.analyze_run_dir(run_dir, exclude_s=2.0)

            for ch in ("PO7", "Oz", "PO8"):
                sp = res["spectral_posterior"][ch]
                self.assertEqual(
                    sp["n_windows_by_block"],
                    {"EO1": 44, "EC1": 44, "EO2": 44, "EC2": 44},
                )
                self.assertEqual(sp["n_windows_eo"], 88)
                self.assertEqual(sp["n_windows_ec"], 88)
                # Transition 5000 uV burst (~12.5M uV^2!) must NOT leak into EO or EC means
                self.assertLess(sp["eo_mean_uv2"], 100.0)
                self.assertGreater(sp["ec_mean_uv2"], 150.0)
                self.assertLess(sp["ec_mean_uv2"], 300.0)
                self.assertTrue(sp["consistent_both_cycles"])

    # ------------------------------------------------------------------
    # Test 3: Driver gap-fill vs underrun zero-frame vs counter gap vs neg tick
    # ------------------------------------------------------------------
    def test_invalid_underrun_and_counter_gap_rejection(self) -> None:
        n = 2000
        fs = 250.0
        frame_size = 10
        sample_index = np.arange(n, dtype=np.int64)
        frame_id = sample_index // frame_size
        frame_mono = 100.0 + ((frame_id + 1) * frame_size) / fs

        t = sample_index / fs
        sig = 15.0 * np.sin(2.0 * np.pi * 10.0 * t)
        counter = np.arange(1, n + 1, dtype=np.float64)
        validation = np.ones(n, dtype=np.float64)

        # (a) Driver gap-fill: 5 samples with validation == 0, counter advancing normally (+1)
        validation[100:105] = 0.0

        # (b) HybridBlack underrun zero-frame: 10 samples with validation == 0 AND counter == 0
        validation[200:210] = 0.0
        counter[200:210] = 0.0
        # Counter resumes smoothly from 200 -> 201 after the 10-sample zero-filled frame
        counter[210:] = np.arange(201, 201 + (n - 210), dtype=np.float64)

        # (c) Counter jump (+3 with validation == 1 -> 2 missing samples)
        counter[900:] += 2.0  # diff at index 900 is +3

        # (d) Negative counter tick (dc = -1, NOT near uint32 rollover -> must NOT trigger 2^24/2^32 gap!)
        counter[1400:] -= 2.0  # diff at index 1400 is -1

        # (e) NaN in Oz while validation == 1
        sig_oz = sig.copy()
        sig_oz[1700] = np.nan

        raw_df = {
            "sample_index": sample_index,
            "frame_id": frame_id,
            "frame_arrival_mono_s": frame_mono,
            "counter": counter,
            "validation": validation,
            "battery_pct": np.full(n, 85.0, dtype=np.float64),
        }
        for lbl in auc.EEG_LABELS:
            raw_df[f"{lbl}_uV"] = sig_oz if lbl == "Oz" else sig

        qc_prot = auc.compute_stream_qc(raw_df, is_protocol_slice=True)
        self.assertEqual(qc_prot["driver_gap_fill_count"], 5)
        self.assertEqual(qc_prot["underrun_zero_frame_count"], 10)
        self.assertEqual(qc_prot["invalid_count"], 15)
        self.assertEqual(qc_prot["counter_gap_events"], 1)
        self.assertEqual(qc_prot["counter_missing_samples"], 2)  # zero rollover inflation!
        self.assertEqual(qc_prot["counter_non_monotonic"], 1)
        self.assertEqual(qc_prot["counter_verdict"], "FAIL")  # underrun > 0 during protocol

        # Check < 2 frames guard does not divide by zero
        tiny_df = {k: v[:10] for k, v in raw_df.items()}  # single frame (frame_id == 0 only)
        qc_tiny = auc.compute_stream_qc(tiny_df)
        self.assertIsNone(qc_tiny["observed_rate_hz"])
        self.assertEqual(qc_tiny["rate_verdict"], "FAIL")

        # Post-jump valid finite sample retention test:
        # 100 samples (counter 1..100), then jump to 103 at idx 100 + 499 more valid -> exact 500 samples [100:600]
        vals_jump = np.arange(600, dtype=np.float64)
        cnt_jump = np.concatenate(
            [np.arange(1, 101, dtype=np.float64), np.arange(103, 603, dtype=np.float64)]
        )
        val_jump = np.ones(600, dtype=np.float64)
        wins_jump = auc.extract_valid_windows(
            vals_jump, cnt_jump, val_jump, win_samples=500, hop_samples=63
        )
        self.assertEqual(len(wins_jump), 1)
        self.assertTrue(np.array_equal(wins_jump[0], vals_jump[100:600]))

        # Zero emitted windows may contain any invalid, underrun, gap, or NaN sample
        marked_vals = sig_oz.copy()
        marked_vals[100:105] = 999999.0  # driver gap-fill sentinel
        marked_vals[200:210] = -999999.0  # underrun sentinel
        emitted_offsets = auc._extract_valid_windows_with_offsets(
            marked_vals, counter, validation, win_samples=500, hop_samples=25
        )
        self.assertGreater(len(emitted_offsets), 0)
        for w_start, w_end, w_arr in emitted_offsets:
            self.assertEqual(w_end - w_start + 1, 500)
            self.assertTrue(np.all(np.isfinite(w_arr)))
            self.assertTrue(np.all(validation[w_start : w_end + 1] == 1.0))
            self.assertTrue(np.all(counter[w_start : w_end + 1] > 0.0))
            self.assertTrue(np.all(np.diff(counter[w_start : w_end + 1]) == 1.0))
            self.assertFalse(np.any(np.abs(w_arr) > 1000.0))

    # ------------------------------------------------------------------
    # Test 4: LiveAlphaPowerNode exact 25-sample spacing + real gp.Pipeline
    # ------------------------------------------------------------------
    def test_live_alpha_10hz_exact_25_sample_spacing(self) -> None:
        fs = 250.0
        # Build 4 clean segments separated by:
        #   (1) validation == 0 (while counter keeps advancing +1),
        #   (2) counter jump (+3 with validation == 1, retaining post-jump valid sample!),
        #   (3) NaN in Oz (while validation == 1).
        # Segment lengths: 600, 575, 550, 550 -> expected estimates: 5, 4, 3, 3 (total 15)
        seg_lens = [600, 575, 550, 550]
        rows: list[list[float]] = []
        cnt = 1.0
        t_idx = 0

        def _append_valid(count: int) -> None:
            nonlocal cnt, t_idx
            for _ in range(count):
                t_s = t_idx / fs
                po7 = 10.0 * math.sin(2.0 * math.pi * 10.0 * t_s)  # 50 uV^2
                oz = 20.0 * math.sin(2.0 * math.pi * 10.0 * t_s)   # 200 uV^2
                po8 = 15.0 * math.sin(2.0 * math.pi * 10.0 * t_s)  # 112.5 uV^2
                rows.append([po7, oz, po8, cnt, 1.0])
                cnt += 1.0
                t_idx += 1

        # Segment 1: 600 valid -> emit at 499, 524, 549, 574, 599 (5 estimates)
        _append_valid(seg_lens[0])

        # Discontinuity 1: 5 samples validation == 0 while counter continues advancing
        for _ in range(5):
            rows.append([0.0, 0.0, 0.0, cnt, 0.0])
            cnt += 1.0
            t_idx += 1

        # Segment 2: 575 valid -> emit at +499, +524, +549, +574 (4 estimates)
        _append_valid(seg_lens[1])

        # Discontinuity 2: counter jump +3 (cnt skips 2 numbers); current valid finite sample
        # MUST be retained as sample 1 of Segment 3!
        cnt += 2.0
        _append_valid(seg_lens[2])  # 550 valid -> emit at +499, +524, +549 (3 estimates)

        # Discontinuity 3: single NaN in Oz (validation == 1)
        rows.append([0.0, float("nan"), 0.0, cnt, 1.0])
        cnt += 1.0
        t_idx += 1

        # Segment 4: 550 valid -> emit at +499, +524, +549 (3 estimates)
        _append_valid(seg_lens[3])

        stream = np.asarray(rows, dtype=np.float32)
        chunk_pattern = [4, 10, 17, 3, 25, 11, 37, 13, 7, 29, 1, 19]

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "live_alpha_10hz.csv"
            node = uhc.LiveAlphaPowerNode(csv_path=csv_path)
            node.start()

            cursor = 0
            c_idx = 0
            emitted_blocks: list[np.ndarray] = []
            first_emit_seen_at_total: int | None = None

            while cursor < stream.shape[0]:
                sz = chunk_pattern[c_idx % len(chunk_pattern)]
                c_idx += 1
                end = min(stream.shape[0], cursor + sz)
                chunk = stream[cursor:end]
                out = node.step({uhc.PORT_IN: chunk})
                cursor = end

                if cursor < 500:
                    self.assertIsNone(out, f"Must return None during warmup (cursor={cursor})")
                if out is not None:
                    arr = out[uhc.PORT_OUT]
                    self.assertEqual(arr.ndim, 2)
                    self.assertEqual(arr.shape[1], 3)
                    if first_emit_seen_at_total is None:
                        first_emit_seen_at_total = cursor
                    emitted_blocks.append(arr)

            node.close()

            self.assertIsNotNone(first_emit_seen_at_total)
            self.assertGreaterEqual(first_emit_seen_at_total, 500)

            all_emitted = np.vstack(emitted_blocks)
            self.assertEqual(all_emitted.shape, (15, 3))
            # Verify analytical 10 Hz sine power on every emitted estimate
            np.testing.assert_allclose(all_emitted[:, 0], 50.0, rtol=1e-2)
            np.testing.assert_allclose(all_emitted[:, 1], 200.0, rtol=1e-2)
            np.testing.assert_allclose(all_emitted[:, 2], 112.5, rtol=1e-2)

            # Inspect live_alpha_10hz.csv row by row
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(tuple(reader.fieldnames or ()), auc.LIVE_ALPHA_CSV_COLUMNS)
                csv_rows = list(reader)

            self.assertEqual(len(csv_rows), 15)
            prev_seg = None
            prev_end = None
            by_seg: dict[int, list[int]] = {}
            for r in csv_rows:
                seg = int(r["segment_id"])
                w_start = int(r["window_start_sample_index"])
                w_end = int(r["window_end_sample_index"])
                self.assertEqual(w_end - w_start, 499)
                by_seg.setdefault(seg, []).append(w_end)
                if prev_seg != seg:
                    self.assertEqual(r["delta_samples_in_segment"], "")
                else:
                    self.assertEqual(int(r["delta_samples_in_segment"]), 25)
                    self.assertEqual(w_end - prev_end, 25)
                prev_seg = seg
                prev_end = w_end

            # Confirm exact segment start/end indices (proving post-jump sample 1180 was retained!)
            # Seg 1: [0..599] -> ends 499, 524, 549, 574, 599
            # Gap 1: [600..604]
            # Seg 2: [605..1179] -> ends 1104, 1129, 1154, 1179
            # Jump at 1180 -> Seg 3: [1180..1729] -> ends 1679, 1704, 1729
            # NaN at 1730 -> Seg 4: [1731..2280] -> ends 2230, 2255, 2280
            seg_keys = sorted(by_seg.keys())
            self.assertEqual(len(seg_keys), 4)
            self.assertEqual(by_seg[seg_keys[0]], [499, 524, 549, 574, 599])
            self.assertEqual(by_seg[seg_keys[1]], [1104, 1129, 1154, 1179])
            self.assertEqual(by_seg[seg_keys[2]], [1679, 1704, 1729])
            self.assertEqual(by_seg[seg_keys[3]], [2230, 2255, 2280])

            # Cross-verify via analyze_unicorn_check.verify_live_alpha_csv
            verif = auc.verify_live_alpha_csv(csv_path)
            self.assertTrue(verif["file_present"])
            self.assertEqual(verif["n_estimates"], 15)
            self.assertEqual(verif["n_segments"], 4)
            self.assertTrue(verif["within_segment_deltas_all_25"])
            self.assertEqual(verif["min_delta_samples"], 25)
            self.assertEqual(verif["max_delta_samples"], 25)
            self.assertEqual(verif["non_25_delta_count"], 0)
            self.assertTrue(verif["csv_delta_matches_recomputed"])

        # Part B: Real headless gp.Pipeline test (18-ch source w/ TIMESTAMP -> Router -> LiveAlphaPowerNode -> Sink)
        collected_alpha: list[np.ndarray] = []

        class _SyntheticUnicornSource(gp.ONode):
            def __init__(self, frames_data: list[np.ndarray]):
                super().__init__(
                    output_ports=[
                        gp.OPort.Configuration(
                            name=uhc.PORT_OUT, timing=gp.Constants.Timing.SYNC
                        )
                    ],
                    sampling_rate=250.0,
                    channel_count=17,
                    frame_size=10,
                )
                self._frames = frames_data
                self._cur = frames_data[0]
                self._thread: threading.Thread | None = None
                self._stop = False
                self.done_event = threading.Event()

            def setup(self, data: dict, port_context_in: dict) -> dict:
                out = super().setup(data, port_context_in)
                ctx = out[uhc.PORT_OUT]
                ctx[gp.Constants.Keys.CHANNEL_COUNT] = 18
                ctx[gp.Constants.Keys.SAMPLING_RATE] = 250.0
                ctx[gp.Constants.Keys.FRAME_SIZE] = 10
                ctx[gp.Constants.Keys.CHANNEL_ROLES] = (
                    [gp.Constants.ChannelRoles.SIGNAL] * 8
                    + [gp.Constants.ChannelRoles.AUXILIARY] * 8
                    + [gp.Constants.ChannelRoles.QUALITY]
                    + [gp.Constants.ChannelRoles.TIMESTAMP]
                )
                return out

            def start(self) -> None:
                super().start()
                self._stop = False
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()

            def _run(self) -> None:
                for blk in self._frames:
                    if self._stop:
                        break
                    self._cur = blk
                    self.cycle()
                    time.sleep(0.002)
                self.done_event.set()

            def step(self, data: dict) -> dict:
                return {uhc.PORT_OUT: self._cur}

            def stop(self) -> None:
                self._stop = True
                if self._thread is not None:
                    self._thread.join(timeout=3.0)
                super().stop()

        class _AlphaCollector(gp.INode):
            def __init__(self) -> None:
                super().__init__(
                    input_ports=[
                        gp.IPort.Configuration(
                            name=uhc.PORT_IN, timing=gp.Constants.Timing.INHERITED
                        )
                    ]
                )

            def step(self, data: dict) -> dict:
                blk = data.get(uhc.PORT_IN)
                if blk is not None and blk.shape[0] > 0:
                    collected_alpha.append(np.asarray(blk, dtype=np.float64).copy())
                return {}

        # Build 120 frames of 10 samples (1200 samples total) with a 10-sample val==0 gap at frame 60
        pipe_frames: list[np.ndarray] = []
        c_val = 1
        for f_i in range(120):
            blk = np.zeros((10, 18), dtype=np.float32)
            t_f = (np.arange(10) + f_i * 10) / 250.0
            blk[:, 5:8] = (20.0 * np.sin(2.0 * np.pi * 10.0 * t_f))[:, None]
            blk[:, 14] = 95.0
            blk[:, 15] = np.arange(c_val, c_val + 10, dtype=np.float32)
            blk[:, 16] = 0.0 if f_i == 60 else 1.0
            blk[:, 17] = float(gp.stamp_clock())
            c_val += 10
            pipe_frames.append(blk)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            p = gp.Pipeline()
            p.event_margin_ms = 0.0
            src = _SyntheticUnicornSource(pipe_frames)
            raw_logger = uhc.RawEegLogger(csv_path=td_path / "raw_eeg.csv")
            router = gp.Router(
                input_channels=gp.Router.ALL,
                output_channels={
                    "ALPHA_IN": [5, 6, 7, 15, 16],
                },
            )
            alpha_node = uhc.LiveAlphaPowerNode(csv_path=td_path / "live_alpha_10hz.csv")
            collector = _AlphaCollector()

            p.connect(src, raw_logger)
            p.connect(src, router)
            p.connect(router["ALPHA_IN"], alpha_node)
            p.connect(alpha_node, collector)

            p.start()
            self.assertTrue(src.done_event.wait(timeout=10.0))
            time.sleep(0.15)
            p.stop()
            p.close()
            raw_logger.close()
            alpha_node.close()

            self.assertIsNone(p.failure)
            self.assertEqual(raw_logger.snapshot()["total_samples"], 1200)
            # Seg 1: 600 samples -> 5 estimates (499..599); gap: 600..609; Seg 2: 590 samples -> 4 estimates (1109..1184)
            self.assertGreater(len(collected_alpha), 0)
            stacked = np.vstack(collected_alpha)
            self.assertEqual(stacked.shape, (9, 3))
            np.testing.assert_allclose(stacked, 200.0, rtol=1e-2)

            verif_pipe = auc.verify_live_alpha_csv(td_path / "live_alpha_10hz.csv")
            self.assertTrue(verif_pipe["within_segment_deltas_all_25"])
            self.assertEqual(verif_pipe["n_estimates"], 9)
            self.assertEqual(verif_pipe["n_segments"], 2)

    # ------------------------------------------------------------------
    # Test 5: Channel QC badge precedence & posture / zero-denom guards
    # ------------------------------------------------------------------
    def test_flat_clipped_degraded_and_short_span_precedence(self) -> None:
        fs = 250.0
        n = 3000  # 12 s = 6 non-overlapping 500-sample windows
        t = np.arange(n, dtype=np.float64) / fs
        rng = np.random.default_rng(7)
        clean_eeg = 15.0 * np.sin(2.0 * np.pi * 10.0 * t) + rng.normal(0.0, 5.0, size=n)

        # Fz: constant +15,000 uV -> FLAT (zero-denominator 60 Hz ratio must be None, no NaN/crash)
        ch_fz = np.full(n, 15000.0, dtype=np.float64)

        # C3: pinned at +750,000 uV -> CLIPPED strictly beats FLAT!
        ch_c3 = np.full(n, 750000.0, dtype=np.float64)

        # Cz: clipped values with NaN breaks so every contiguous finite valid span is < 28 samples
        # -> INSUFFICIENT_DATA strictly beats CLIPPED and FLAT, with zero sosfiltfilt crash!
        ch_cz = np.full(n, 750000.0, dtype=np.float64)
        for k in range(20, n, 25):
            ch_cz[k : min(n, k + 5)] = np.nan

        # C4: massive 60 Hz line noise (ratio > 5.0) -> DEGRADED
        ch_c4 = clean_eeg + 200.0 * np.sin(2.0 * np.pi * 60.0 * t)

        # Pz: > 500 uV linear-detrended ptp gross artifacts in > 25% of 500-sample windows -> DEGRADED
        ch_pz = clean_eeg.copy()
        for win_i in (0, 1, 2):  # 3 / 6 = 50% > 25%
            ch_pz[win_i * 500 + 100] += 400.0
            ch_pz[win_i * 500 + 200] -= 400.0

        # PO7, Oz, PO8: clean ~15 uV EEG -> USABLE
        raw_df = {
            "sample_index": np.arange(n, dtype=np.int64),
            "frame_id": np.arange(n, dtype=np.int64) // 10,
            "frame_arrival_mono_s": 50.0 + ((np.arange(n) // 10 + 1) * 10) / fs,
            "counter": np.arange(1, n + 1, dtype=np.float64),
            "validation": np.ones(n, dtype=np.float64),
            "battery_pct": np.full(n, 12.0, dtype=np.float64),  # < 15% -> WARN
            "accel_x_g": np.zeros(n, dtype=np.float64),
            "accel_y_g": np.zeros(n, dtype=np.float64),
            "accel_z_g": np.where(
                np.arange(n) < 1500,
                1.0 + rng.normal(0.0, 0.01, size=n),
                1.0 + 0.25 * np.sin(2.0 * np.pi * 1.0 * t),  # std ~ 0.177 g > 0.10 g -> WARN
            ),
            "gyro_x_dps": np.zeros(n, dtype=np.float64),
            "gyro_y_dps": np.zeros(n, dtype=np.float64),
            "gyro_z_dps": np.zeros(n, dtype=np.float64),
            "Fz_uV": ch_fz,
            "C3_uV": ch_c3,
            "Cz_uV": ch_cz,
            "C4_uV": ch_c4,
            "Pz_uV": ch_pz,
            "PO7_uV": clean_eeg,
            "Oz_uV": clean_eeg,
            "PO8_uV": clean_eeg,
        }

        qc = auc.compute_stream_qc(
            raw_df,
            adc_ranges=(-750000.0, 750000.0),
            eo_slices=[(0, 1500)],
            ec_slices=[(1500, 3000)],
        )

        self.assertEqual(qc["channels"]["Fz"]["verdict"], "FLAT")
        self.assertIsNone(qc["channels"]["Fz"]["line_noise_ratio_60hz"])
        self.assertEqual(qc["channels"]["C3"]["verdict"], "CLIPPED")
        self.assertEqual(qc["channels"]["C3"]["clipped_count"], n)
        self.assertEqual(qc["channels"]["Cz"]["verdict"], "INSUFFICIENT_DATA")
        self.assertEqual(qc["channels"]["Cz"]["n_filterable_spans"], 0)
        self.assertEqual(qc["channels"]["C4"]["verdict"], "DEGRADED")
        self.assertGreater(qc["channels"]["C4"]["line_noise_ratio_60hz"], 5.0)
        self.assertEqual(qc["channels"]["Pz"]["verdict"], "DEGRADED")
        self.assertGreater(qc["channels"]["Pz"]["gross_artifact_window_pct"], 25.0)
        for ch in ("PO7", "Oz", "PO8"):
            self.assertEqual(qc["channels"][ch]["verdict"], "USABLE")

        self.assertEqual(qc["battery_pct"]["verdict"], "WARN")
        self.assertEqual(qc["posture"]["verdict"], "WARN")
        self.assertGreater(qc["posture"]["accel_std_ec_g"], 0.10)

    # ------------------------------------------------------------------
    # Test 6: RawEegLogger variable Sync frames, lossless float32, error propagation
    # ------------------------------------------------------------------
    def test_raw_logger_variable_frames_and_lossless_float32(self) -> None:
        rng = np.random.default_rng(99)
        frame_sizes = [10, 20, 4, 15, 1, 33]
        total_rows = sum(frame_sizes)

        # Build float32 ground truth including non-terminating decimal floats
        orig_blocks: list[np.ndarray] = []
        cnt = 1
        for sz in frame_sizes:
            blk = rng.normal(0.0, 100.0, size=(sz, 17)).astype(np.float32)
            # Inject tricky IEEE-754 float32 edge values
            blk[0, 0] = np.float32(1.0 / 3.0)
            blk[0, 1] = np.float32(-123456.789)
            blk[0, 2] = np.float32(1.2345678e-5)
            blk[0, 3] = np.float32(749999.94)
            blk[:, 14] = np.float32(87.5)
            blk[:, 15] = np.arange(cnt, cnt + sz, dtype=np.float32)
            blk[:, 16] = np.float32(1.0)
            cnt += sz
            orig_blocks.append(blk)

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "raw_eeg.csv"
            logger = uhc.RawEegLogger(csv_path=csv_path)

            # Verify setup() strips TIMESTAMP column first and asserts remaining width == 17
            roles_18 = (
                [gp.Constants.ChannelRoles.SIGNAL] * 8
                + [gp.Constants.ChannelRoles.AUXILIARY] * 8
                + [gp.Constants.ChannelRoles.QUALITY]
                + [gp.Constants.ChannelRoles.TIMESTAMP]
            )
            logger.setup(
                {},
                {
                    uhc.PORT_IN: {
                        gp.Constants.Keys.CHANNEL_COUNT: 18,
                        gp.Constants.Keys.SAMPLING_RATE: 250.0,
                        gp.Constants.Keys.FRAME_SIZE: 10,
                        gp.Constants.Keys.CHANNEL_ROLES: roles_18,
                    }
                },
            )
            self.assertEqual(logger._keep_indices, list(range(17)))

            # Verify wrong non-TIMESTAMP width raises ValueError
            bad_logger = uhc.RawEegLogger(csv_path=Path(td) / "bad.csv")
            with self.assertRaises(ValueError):
                bad_logger.setup(
                    {},
                    {
                        uhc.PORT_IN: {
                            gp.Constants.Keys.CHANNEL_COUNT: 10,
                            gp.Constants.Keys.SAMPLING_RATE: 250.0,
                            gp.Constants.Keys.FRAME_SIZE: 10,
                            gp.Constants.Keys.CHANNEL_ROLES: [gp.Constants.ChannelRoles.SIGNAL] * 9
                            + [gp.Constants.ChannelRoles.TIMESTAMP],
                        }
                    },
                )

            logger.start()
            for blk in orig_blocks:
                # Append dummy 18th TIMESTAMP column to confirm stripping during step()
                blk_18 = np.column_stack(
                    (blk, np.full((blk.shape[0], 1), 42.0, dtype=np.float32))
                )
                logger.step({uhc.PORT_IN: blk_18})
            logger.close()

            snap = logger.snapshot()
            self.assertEqual(snap["total_samples"], total_rows)
            self.assertEqual(snap["frame_count"], len(frame_sizes))
            self.assertEqual(snap["invalid_count"], 0)
            self.assertIsNone(snap["write_error"])

            # Load back via analyze_unicorn_check.load_raw_eeg_csv and verify lossless float32
            loaded = auc.load_raw_eeg_csv(csv_path)
            self.assertEqual(len(loaded["sample_index"]), total_rows)
            self.assertTrue(
                np.array_equal(loaded["sample_index"], np.arange(total_rows, dtype=np.int64))
            )

            # Frame arrival timestamps must be constant within each frame & non-decreasing across frames
            prev_t = -math.inf
            row_cursor = 0
            for f_idx, sz in enumerate(frame_sizes):
                f_ids = loaded["frame_id"][row_cursor : row_cursor + sz]
                f_ts = loaded["frame_arrival_mono_s"][row_cursor : row_cursor + sz]
                self.assertTrue(np.all(f_ids == f_idx))
                self.assertEqual(len(set(f_ts.tolist())), 1)
                self.assertGreaterEqual(float(f_ts[0]), prev_t)
                prev_t = float(f_ts[0])
                row_cursor += sz

            orig_stacked = np.vstack(orig_blocks)
            col_names_15 = auc.RAW_CSV_COLUMNS[4:19]  # 8 EEG + 3 Accel + 3 Gyro + Battery
            for c_i, col_name in enumerate(col_names_15):
                loaded_f32 = loaded[col_name].astype(np.float32)
                self.assertTrue(
                    np.array_equal(loaded_f32, orig_stacked[:, c_i]),
                    f"Lossless float32 mismatch on column {col_name}",
                )

            # RawRecorder spool/writer error propagation test
            import shutil as _shutil

            err_logger = uhc.RawEegLogger(csv_path=Path(td) / "err.csv")
            err_logger.start()
            # Trigger a real spool/storage error inside the underlying RawRecorder session
            rec_session = err_logger.recorder._session
            self.assertIsNotNone(rec_session)
            spool_dir = rec_session.spool
            try:
                with err_logger.recorder._gate:
                    rec_session.error = "Simulated disk full in RawRecorder spool"
                    rec_session.sealed.set()

                self.assertIsInstance(err_logger.snapshot()["write_error"], OSError)
                with self.assertRaises(OSError):
                    err_logger.step({uhc.PORT_IN: orig_blocks[0]})
                with self.assertRaises(OSError):
                    err_logger.close()
            finally:
                if spool_dir.exists():
                    _shutil.rmtree(spool_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Test 7: End-to-end offline analysis CLI (full + dropout + partial/aborted)
    # ------------------------------------------------------------------
    def test_end_to_end_offline_analysis_partial_and_full_figure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # (a) Full synthetic EO/EC run with EC > EO alpha + mid-EC1 dropout span
            full_dir = _write_synthetic_run_dir(
                td_path / "20261203_221000_unicorn_check",
                duration_s=62.0,
                eo1_start_sample=250,
                eo_amp_uv=8.0,
                ec_amp_uv=25.0,
                dropout_slice=(5500, 5530),  # 30-sample validation==0 dropout inside EC1
                partial_abort=False,
                write_metadata=True,
                write_live_alpha=True,
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "analyze_unicorn_check.py"),
                    "--run-dir",
                    str(full_dir),
                    "--exclude-s",
                    "2.0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            # Verify strict RFC-8259 JSON (no NaN/Infinity) & full schema
            meta_text = (full_dir / "metadata_qc.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", meta_text)
            self.assertNotIn("Infinity", meta_text)
            meta = json.loads(meta_text)
            # Re-serialize with allow_nan=False to be 100% certain
            json.dumps(meta, allow_nan=False)

            for required_key in (
                "schema_version",
                "run_info",
                "environment",
                "device",
                "acquisition_config",
                "stage_status",
                "event_alignment",
                "qc_full",
                "qc_protocol",
                "live_alpha_10hz_verification",
                "spectral_posterior",
                "sensitivity_audit",
                "verdicts",
            ):
                self.assertIn(required_key, meta)

            self.assertEqual(meta["verdicts"]["direct_mac_acquisition"], "PASS")
            self.assertTrue(meta["verdicts"]["overall_hardware_check_ready"])
            self.assertTrue(meta["device"]["adc_range_from_device"])
            self.assertEqual(meta["qc_protocol"]["driver_gap_fill_count"], 30)
            self.assertEqual(meta["qc_protocol"]["underrun_zero_frame_count"], 0)
            self.assertTrue(meta["live_alpha_10hz_verification"]["within_segment_deltas_all_25"])
            self.assertEqual(meta["live_alpha_10hz_verification"]["n_segments"], 2)

            for ch in ("PO7", "Oz", "PO8"):
                self.assertEqual(meta["verdicts"]["posterior_channels_usable"][ch], "USABLE")
                sp = meta["spectral_posterior"][ch]
                self.assertGreater(sp["ratio_mean"], 3.0)
                self.assertGreater(sp["ratio_median"], 3.0)
                self.assertTrue(sp["consistent_both_cycles"])

            for audit_key in (
                "hop_25_10hz",
                "hop_62_0248s",
                "hop_250_50pct",
                "hop_500_nonoverlap",
                "trapezoid_8_12hz",
            ):
                self.assertIn(audit_key, meta["sensitivity_audit"])
                self.assertGreater(meta["sensitivity_audit"][audit_key]["Oz"]["ratio_mean"], 3.0)

            # Verify 300-DPI PNG header & dimensions (14 x 8.5 in @ 300 DPI = 4200 x 2550 px)
            png_path = full_dir / "posterior_eo_ec_figure.png"
            self.assertTrue(png_path.is_file())
            png_bytes = png_path.read_bytes()
            self.assertGreater(len(png_bytes), 50_000)
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            width, height = struct.unpack(">II", png_bytes[16:24])
            self.assertEqual((width, height), (4200, 2550))

            # Verify 3-finding summary_findings.md
            md_text = (full_dir / "summary_findings.md").read_text(encoding="utf-8")
            self.assertIn("1. Did this Mac directly acquire live EEG?", md_text)
            self.assertIn("2. Were the posterior channels usable?", md_text)
            self.assertIn("3. What happened to 8–12 Hz power when I closed my eyes?", md_text)
            self.assertIn("Counter", md_text)

            # (b) Partial / aborted events.csv & no pre-existing metadata_qc.json -> graceful completion
            partial_dir = _write_synthetic_run_dir(
                td_path / "20261203_221500_unicorn_check",
                duration_s=12.0,
                eo1_start_sample=250,
                partial_abort=True,
                write_metadata=False,
                write_live_alpha=False,
            )
            partial_meta = auc.analyze_run_dir(partial_dir, exclude_s=2.0)
            json.dumps(partial_meta, allow_nan=False)
            self.assertFalse(partial_meta["stage_status"]["protocol_completed"])
            self.assertEqual(partial_meta["stage_status"]["failed_stage"], "Stage 3")
            self.assertFalse(partial_meta["device"]["adc_range_from_device"])
            self.assertEqual(partial_meta["spectral_posterior"]["Oz"]["n_windows_ec"], 0)
            self.assertIsNone(partial_meta["spectral_posterior"]["Oz"]["ratio_mean"])
            self.assertTrue((partial_dir / "posterior_eo_ec_figure.png").is_file())
            self.assertTrue((partial_dir / "summary_findings.md").is_file())

            # (c) CLI validation exit code 2 for out-of-range --exclude-s
            bad_cli = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "analyze_unicorn_check.py"),
                    "--run-dir",
                    str(full_dir),
                    "--exclude-s",
                    "13.0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_cli.returncode, 2)

    # ------------------------------------------------------------------
    # Test 8: Non-hidden Qt plugin mirror via os.lstat / os.lchflags
    # ------------------------------------------------------------------
    @unittest.skipUnless(sys.platform == "darwin", "Qt dot-directory UF_HIDDEN mirror is macOS-only")
    def test_qt_plugin_mirror_not_hidden(self) -> None:
        spec = importlib.util.find_spec("PySide6")
        self.assertIsNotNone(spec)
        assert spec is not None and spec.submodule_search_locations
        src_qt = Path(spec.submodule_search_locations[0]).resolve() / "Qt"

        prev_env = os.environ.get("QT_PLUGIN_PATH")
        try:
            with tempfile.TemporaryDirectory() as td:
                mirror_dir = Path(td) / "qt_plugins_mirror"
                plugins_path = uhc.ensure_qt_plugin_path(mirror_dir)

                self.assertEqual(plugins_path, mirror_dir / "plugins")
                self.assertEqual(os.environ.get("QT_PLUGIN_PATH"), str(plugins_path))

                lib_link = mirror_dir / "lib"
                cocoa_link = plugins_path / "platforms" / "libqcocoa.dylib"
                self.assertTrue(stat.S_ISLNK(os.lstat(lib_link).st_mode))
                self.assertTrue(stat.S_ISLNK(os.lstat(cocoa_link).st_mode))
                self.assertEqual(
                    os.path.realpath(lib_link), os.path.realpath(src_qt / "lib")
                )
                self.assertEqual(
                    os.path.realpath(cocoa_link),
                    os.path.realpath(src_qt / "plugins" / "platforms" / "libqcocoa.dylib"),
                )

                uf_hidden = getattr(stat, "UF_HIDDEN", 0)
                if sys.platform == "darwin" and uf_hidden:
                    # Verify zero hidden mirror directories or symlinks strictly via os.lstat()
                    for p in [mirror_dir, lib_link, plugins_path]:
                        self.assertEqual(os.lstat(p).st_flags & uf_hidden, 0, f"UF_HIDDEN set on {p}")
                    for dirpath, _dirnames, filenames in os.walk(plugins_path):
                        cur = Path(dirpath)
                        self.assertEqual(os.lstat(cur).st_flags & uf_hidden, 0, f"UF_HIDDEN set on {cur}")
                        for fname in filenames:
                            entry = cur / fname
                            self.assertEqual(
                                os.lstat(entry).st_flags & uf_hidden,
                                0,
                                f"UF_HIDDEN set on symlink {entry}",
                            )

                    # Artificially hide the cocoa symlink via os.lchflags and confirm re-run clears it
                    orig_flags = os.lstat(cocoa_link).st_flags
                    os.lchflags(cocoa_link, orig_flags | uf_hidden)
                    self.assertNotEqual(os.lstat(cocoa_link).st_flags & uf_hidden, 0)
                    uhc.ensure_qt_plugin_path(mirror_dir)
                    self.assertEqual(os.lstat(cocoa_link).st_flags & uf_hidden, 0)

                # Also verify dynamic shlex.quote relaunch_command.sh builder
                import shlex

                run_dir_spaces = Path(td) / "run with spaces"
                args = uhc.parse_args(
                    ["--serial", "UN-2026.08.05", "--notch", "both", "--countdown", "5"]
                )
                script_text = uhc.build_relaunch_script(
                    args=args,
                    resolved_serial="UN-2026.08.05",
                    qt_plugin_path=plugins_path,
                    run_dir=run_dir_spaces,
                )
                self.assertIn("export QT_PLUGIN_PATH=", script_text)
                self.assertIn("--serial UN-2026.08.05", script_text)
                self.assertIn("--notch both", script_text)
                self.assertIn(shlex.quote(str(run_dir_spaces)), script_text)
        finally:
            if prev_env is None:
                os.environ.pop("QT_PLUGIN_PATH", None)
            else:
                os.environ["QT_PLUGIN_PATH"] = prev_env

    # ------------------------------------------------------------------
    # Test 9: Offscreen Qt scopes, layout stretches, and ProtocolController smoke
    # ------------------------------------------------------------------
    def test_offscreen_qt_scopes_and_controller_smoke(self) -> None:
        probe = """
import tempfile
from pathlib import Path
import numpy as np
import gpype as gp
import unicorn_hardware_check as uhc

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    app = gp.MainApp(
        caption="Offscreen Smoke",
        position=[40, 40, 1500, 960],
        grid_size=[4, 3],
        prevent_sleep=False,
        theme="dark",
    )
    p = gp.Pipeline()
    p.event_margin_ms = 0.0
    raw_logger = uhc.RawEegLogger(csv_path=td / "raw_eeg.csv")
    eeg_scope = uhc.PosteriorScrollingScope(time_window=10.0, amplitude_limit=50.0)
    alpha_scope = uhc.AlphaPowerScope(time_window=30.0)
    sensor_widget = uhc.SensorStatusWidget(raw_logger=raw_logger, serial_label="UN-OFFSCREEN")

    app.add_widget(eeg_scope, grid_positions=[1, 9])
    app.add_widget(alpha_scope, grid_positions=[10, 11])
    app.add_widget(sensor_widget, grid_positions=[12])

    grid = app.window.centralWidget().layout()
    for r in range(4):
        grid.setRowStretch(r, 1)
    grid.setColumnStretch(0, 2)
    grid.setColumnStretch(1, 2)
    grid.setColumnStretch(2, 1)

    ctrl = uhc.ProtocolController(
        app=app,
        pipeline=p,
        raw_logger=raw_logger,
        eeg_scope=eeg_scope,
        sensor_widget=sensor_widget,
        events_csv_path=td / "events.csv",
        countdown_s=0.0,
        auto_start=False,
        keep_open=False,
        no_audio=True,
    )

    # Exercise PosteriorScrollingScope setup, step, first repaint (_update), scale change, marker prune
    ctx_eeg = {
        gp.Constants.Keys.SAMPLING_RATE: 250.0,
        gp.Constants.Keys.CHANNEL_COUNT: 8,
        gp.Constants.Keys.FRAME_SIZE: 10,
        gp.Constants.Keys.CHANNEL_LABELS: list(uhc.EEG_LABELS),
    }
    eeg_scope.setup({}, {uhc.PORT_IN: ctx_eeg})
    eeg_scope.step({uhc.PORT_IN: np.random.randn(25, 8).astype(np.float32)})
    eeg_scope.add_event_marker(10, "EYES_OPEN_1", "#00D4FF")
    eeg_scope._update()
    assert eeg_scope._curves is not None and len(eeg_scope._curves) == 8
    eeg_scope.set_amplitude_limit(100.0)
    eeg_scope.step({uhc.PORT_IN: np.random.randn(3000, 8).astype(np.float32)})
    eeg_scope._update()
    assert len(eeg_scope._event_markers) == 0

    # Exercise AlphaPowerScope setup, step, first repaint (_update)
    ctx_alpha = {
        gp.Constants.Keys.SAMPLING_RATE: 10.0,
        gp.Constants.Keys.CHANNEL_COUNT: 3,
        gp.Constants.Keys.FRAME_SIZE: 1,
    }
    alpha_scope.setup({}, {uhc.PORT_IN: ctx_alpha})
    alpha_scope.step({uhc.PORT_IN: np.array([[12.5, 34.5, 22.0]], dtype=np.float32)})
    alpha_scope._update()
    assert alpha_scope._curves is not None and len(alpha_scope._curves) == 3
    assert "PO7=12.50" in alpha_scope._status_label.text()

    # Exercise live-data gate (<250 disabled -> >=250 enabled -> single-shot disabled)
    raw_logger.start()
    blk_small = np.zeros((100, 17), dtype=np.float32)
    blk_small[:, 14] = 90.0
    blk_small[:, 15] = np.arange(1, 101, dtype=np.float32)
    blk_small[:, 16] = 1.0
    raw_logger.step({uhc.PORT_IN: blk_small})
    ctrl._on_watchdog_tick()
    assert not eeg_scope._start_button.isEnabled()

    blk_more = np.zeros((200, 17), dtype=np.float32)
    blk_more[:, 14] = 90.0
    blk_more[:, 15] = np.arange(101, 301, dtype=np.float32)
    blk_more[:, 16] = 1.0
    raw_logger.step({uhc.PORT_IN: blk_more})
    sensor_widget.step({uhc.PORT_IN: np.random.randn(25, 6).astype(np.float32)})
    sensor_widget._update()
    assert sensor_widget._labels["battery"].text() == "90%"

    ctrl._on_watchdog_tick()
    assert eeg_scope._start_button.isEnabled()
    ctrl.trigger_protocol()
    assert not eeg_scope._start_button.isEnabled()
    ctrl.stop_timers()
    raw_logger.close()
"""
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONPATH"] = os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR)))
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Offscreen Qt smoke test failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    # ------------------------------------------------------------------
    # Test 10: ScreenVideoRecorder command, lifecycle, relaunch & non-interference
    # ------------------------------------------------------------------
    def test_screen_video_recorder_command_lifecycle_and_relaunch(self) -> None:
        import io
        import shutil

        # 1. Pure parser: parse_avfoundation_screen_devices (video section only, ignores audio)
        sample_stderr = (
            "[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
            "[AVFoundation indev @ 0x1] [0] FaceTime HD Camera\n"
            "[AVFoundation indev @ 0x1] [1] Capture screen 0\n"
            "[AVFoundation indev @ 0x1] [2] Capture screen 1\n"
            "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
            "[AVFoundation indev @ 0x1] [0] MacBook Pro Microphone\n"
            "[AVFoundation indev @ 0x1] [1] Capture screen 99 audio loopback\n"
        )
        parsed = uhc.parse_avfoundation_screen_devices(sample_stderr)
        self.assertEqual(parsed, [("1", "Capture screen 0"), ("2", "Capture screen 1")])

        # 2. Pure builder: build_ffmpeg_screen_cmd (VideoToolbox default & libx264 fallback)
        video_path = Path("/tmp/session_screen.mp4")
        vt_cmd = uhc.build_ffmpeg_screen_cmd(
            "/opt/homebrew/bin/ffmpeg", "1", 30, video_path
        )
        self.assertEqual(vt_cmd[0], "/opt/homebrew/bin/ffmpeg")
        self.assertIn("avfoundation", vt_cmd)
        self.assertIn("1:none", vt_cmd)
        self.assertIn("h264_videotoolbox", vt_cmd)
        self.assertIn("yuv420p", vt_cmd)
        self.assertIn("-movflags", vt_cmd)
        self.assertIn("+faststart", vt_cmd)
        self.assertEqual(vt_cmd[-1], os.fspath(video_path))

        fallback_path = Path("/tmp/fallback.mp4")
        x264_cmd = uhc.build_ffmpeg_screen_cmd(
            "/opt/homebrew/bin/ffmpeg",
            "2",
            20,
            fallback_path,
            encoder="libx264",
        )
        self.assertIn("libx264", x264_cmd)
        self.assertIn("veryfast", x264_cmd)
        self.assertIn("yuv420p", x264_cmd)
        self.assertIn("+faststart", x264_cmd)
        self.assertEqual(x264_cmd[-1], os.fspath(fallback_path))

        # 3. CLI flag parsing + bounds + relaunch_command.sh persistence
        args = uhc.parse_args(
            [
                "--serial",
                "UN-2026.08.05",
                "--record-screen",
                "--screen-device",
                "1",
                "--screen-fps",
                "24",
                "--render-mp4",
            ]
        )
        self.assertTrue(args.record_screen)
        self.assertEqual(args.screen_device, "1")
        self.assertEqual(args.screen_fps, 24)
        self.assertTrue(args.render_mp4)

        for bad_fps in ("4", "61"):
            with self.assertRaises(SystemExit) as cm:
                uhc.parse_args(["--screen-fps", bad_fps])
            self.assertEqual(cm.exception.code, 2)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            relaunch_txt = uhc.build_relaunch_script(
                args=args,
                resolved_serial="UN-2026.08.05",
                qt_plugin_path=td_path / "qt_plugins_mirror" / "plugins",
                run_dir=td_path / "run_demo",
            )
            self.assertIn("--record-screen", relaunch_txt)
            self.assertIn("--screen-device 1", relaunch_txt)
            self.assertIn("--screen-fps 24", relaunch_txt)
            self.assertIn("--render-mp4", relaunch_txt)
            # Commented offline re-analysis command must also preserve --render-mp4
            analyze_lines = [
                ln for ln in relaunch_txt.splitlines() if "analyze_unicorn_check.py" in ln
            ]
            self.assertEqual(len(analyze_lines), 1)
            self.assertIn("--render-mp4", analyze_lines[0])

            # 4. VIDEO_RECORD_START / VIDEO_RECORD_STOP (block_index=0) must NOT interfere with EO/EC slicing
            run_dir = _write_synthetic_run_dir(
                td_path / "20261203_223500_unicorn_check",
                duration_s=62.0,
                eo1_start_sample=250,
                write_live_alpha=False,
            )
            ev_path = run_dir / "events.csv"
            with ev_path.open("r", encoding="utf-8", newline="") as fh:
                ev_rows = list(csv.reader(fh))
            header, data_rows = ev_rows[0], ev_rows[1:]
            # Interleave block_index=0 video events before EO1, mid-EC1, and after PROTOCOL_END
            interleaved = [
                [
                    100, "VIDEO_RECORD_START", "VIDEO", 0,
                    "0.000", "-0.500000", "1000.500000",
                    "2026-12-03T13:00:00.500+00:00", 125, 126, "", "screen=1 fps=30",
                ],
                data_rows[0],
                data_rows[1],
                [
                    101, "VIDEO_RECORD_STOP", "VIDEO", 0,
                    "0.000", "20.000000", "1021.000000",
                    "2026-12-03T13:00:21.000+00:00", 5250, 5251, "", "status=stopped",
                ],
                *data_rows[2:],
                [
                    102, "VIDEO_RECORD_START", "VIDEO", 0,
                    "0.000", "60.500000", "1061.500000",
                    "2026-12-03T13:01:01.500+00:00", 15375, 15376, "", "restarted",
                ],
            ]
            with ev_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(header)
                writer.writerows(interleaved)

            res = auc.analyze_run_dir(run_dir, exclude_s=2.0)
            self.assertTrue(res["stage_status"]["protocol_completed"])
            for ch in ("PO7", "Oz", "PO8"):
                self.assertEqual(
                    res["spectral_posterior"][ch]["n_windows_by_block"],
                    {"EO1": 44, "EC1": 44, "EO2": 44, "EC2": 44},
                )
                self.assertEqual(res["spectral_posterior"][ch]["n_windows_eo"], 88)
                self.assertEqual(res["spectral_posterior"][ch]["n_windows_ec"], 88)

            # 5. Live ScreenVideoRecorder lifecycle using synthetic ffmpeg lavfi testsrc (zero macOS permissions!)
            ffmpeg_bin = uhc.find_ffmpeg_binary()
            ffprobe_bin = shutil.which("ffprobe") or (
                "/opt/homebrew/bin/ffprobe"
                if os.path.isfile("/opt/homebrew/bin/ffprobe")
                else None
            )
            self.assertIsNotNone(ffmpeg_bin, "Expected ffmpeg binary installed for MP4 verification")
            self.assertIsNotNone(ffprobe_bin, "Expected ffprobe binary installed for MP4 verification")

            raw_logger = uhc.RawEegLogger(csv_path=td_path / "logger_raw.csv")
            raw_logger.start()
            blk = np.zeros((30, 17), dtype=np.float32)
            blk[:, 14] = 90.0
            blk[:, 15] = np.arange(1, 31, dtype=np.float32)
            blk[:, 16] = 1.0
            raw_logger.step({uhc.PORT_IN: blk})

            video_events: list[dict[str, object]] = []

            def _capture_event(**kw: object) -> None:
                video_events.append(dict(kw))

            def _lavfi_cmd(bin_path: str, _idx: str, fps: int, out_p: Path, _enc: str) -> list[str]:
                return [
                    str(bin_path),
                    "-y",
                    "-re",
                    "-f", "lavfi",
                    "-i", f"testsrc=size=320x240:rate={fps}",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(out_p),
                ]

            mp4_out = td_path / "session_screen.mp4"
            rec = uhc.ScreenVideoRecorder(
                out_path=mp4_out,
                fps=15,
                enabled=True,
                raw_logger=raw_logger,
                event_logger=_capture_event,
                ffmpeg_bin=ffmpeg_bin,
                cmd_builder=_lavfi_cmd,
            )
            self.assertTrue(rec.start())
            self.assertTrue(rec.is_recording)
            self.assertEqual(len(video_events), 1)
            self.assertEqual(video_events[0]["phase"], "VIDEO_RECORD_START")
            self.assertEqual(video_events[0]["sample_index"], 30)

            time.sleep(0.8)
            meta_after = rec.stop()
            # Idempotent second stop must not emit duplicate VIDEO_RECORD_STOP
            rec.stop()
            raw_logger.close()

            self.assertEqual(meta_after["status"], "stopped")
            self.assertIsNone(meta_after["error"])
            self.assertGreater(meta_after["size_bytes"], 0)
            self.assertEqual([e["phase"] for e in video_events], ["VIDEO_RECORD_START", "VIDEO_RECORD_STOP"])

            probe = subprocess.run(
                [
                    str(ffprobe_bin),
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
                    "-of", "json",
                    str(mp4_out),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            streams = json.loads(probe.stdout)["streams"]
            self.assertEqual(len(streams), 1)
            self.assertEqual(streams[0]["codec_name"], "h264")
            self.assertEqual(streams[0]["pix_fmt"], "yuv420p")
            self.assertEqual(int(streams[0]["width"]), 320)
            self.assertEqual(int(streams[0]["height"]), 240)
            self.assertGreater(int(streams[0]["nb_frames"]), 0)

            # 6. Graceful non-fatal failures (missing ffmpeg, denied Screen Recording, VideoToolbox -> libx264 fallback)
            missing_rec = uhc.ScreenVideoRecorder(
                out_path=td_path / "missing.mp4", ffmpeg_bin=""
            )
            self.assertFalse(missing_rec.start())
            self.assertEqual(missing_rec.status, "failed")
            self.assertIn("ffmpeg not found", missing_rec.metadata()["error"])

            denied_runner = MagicMock(
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=1,
                    stdout="",
                    stderr="avfoundation: Screen recording permission denied",
                )
            )
            denied_rec = uhc.ScreenVideoRecorder(
                out_path=td_path / "denied.mp4",
                ffmpeg_bin=ffmpeg_bin,
                list_devices_runner=denied_runner,
            )
            self.assertFalse(denied_rec.start())
            self.assertEqual(denied_rec.status, "failed")
            self.assertIn("Screen & System Audio Recording", denied_rec.metadata()["error"])

            # Mocked one-shot VideoToolbox -> libx264 fallback on poll_status()
            launched_cmds: list[list[str]] = []

            class _FakeProc:
                def __init__(self, rc: int | None, err_bytes: bytes) -> None:
                    self._rc = rc
                    self.stderr = io.BytesIO(err_bytes)
                    self.stdin = io.BytesIO()

                def poll(self) -> int | None:
                    return self._rc

                def wait(self, timeout: float | None = None) -> int:
                    self._rc = 0
                    return 0

            def _fake_popen(cmd: list[str], **_kw: object) -> _FakeProc:
                launched_cmds.append(list(cmd))
                if len(launched_cmds) == 1:
                    return _FakeProc(1, b"Error initializing output stream: h264_videotoolbox failed\n")
                return _FakeProc(None, b"")

            fb_out = td_path / "fallback_test.mp4"
            fb_out.write_bytes(b"fake-mp4-bytes")
            fb_rec = uhc.ScreenVideoRecorder(
                out_path=fb_out,
                screen_device="1",
                fps=20,
                ffmpeg_bin="/opt/homebrew/bin/ffmpeg",
                popen_factory=_fake_popen,
            )
            self.assertTrue(fb_rec.start())
            self.assertEqual(fb_rec.poll_status(), "recording")
            self.assertEqual(len(launched_cmds), 2)
            self.assertIn("h264_videotoolbox", launched_cmds[0])
            self.assertIn("libx264", launched_cmds[1])
            fb_meta = fb_rec.stop()
            self.assertEqual(fb_meta["status"], "stopped")
            self.assertEqual(fb_meta["encoder"], "libx264")

    # ------------------------------------------------------------------
    # Test 11: Offline raw-trace + 10 Hz alpha replay MP4 generation
    # ------------------------------------------------------------------
    def test_offline_raw_trace_replay_mp4_generation(self) -> None:
        import shutil

        ffprobe_bin = shutil.which("ffprobe") or (
            "/opt/homebrew/bin/ffprobe"
            if os.path.isfile("/opt/homebrew/bin/ffprobe")
            else None
        )
        self.assertIsNotNone(ffprobe_bin, "Expected ffprobe binary installed for MP4 verification")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = _write_synthetic_run_dir(
                td_path / "20261203_224000_unicorn_check",
                duration_s=6.0,
                eo1_start_sample=250,
                eo_amp_uv=10.0,
                ec_amp_uv=25.0,
                dropout_slice=(600, 625),  # 25-sample val==0 dropout inside replay span
                partial_abort=True,
                write_metadata=True,
                write_live_alpha=True,
            )

            # Pre-seed video_archive.screen_mp4 in metadata_qc.json to verify preservation
            meta_path = run_dir / "metadata_qc.json"
            seeded = json.loads(meta_path.read_text(encoding="utf-8"))
            seeded["video_archive"] = {
                "screen_mp4": {
                    "enabled": True,
                    "path": str(run_dir / "session_screen.mp4"),
                    "status": "stopped",
                    "screen_device": "1",
                    "fps": 30,
                    "size_bytes": 123456,
                    "error": None,
                }
            }
            auc.atomic_write_json(meta_path, seeded)

            # 1. Run analyze_run_dir(..., render_mp4=True, mp4_fps=10)
            result = auc.analyze_run_dir(run_dir, render_mp4=True, mp4_fps=10)

            # Strict RFC-8259 JSON check (allow_nan=False) & screen_mp4 preservation
            disk_meta_text = meta_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", disk_meta_text)
            self.assertNotIn("Infinity", disk_meta_text)
            disk_meta = json.loads(disk_meta_text)
            json.dumps(disk_meta, allow_nan=False)

            self.assertIn("video_archive", result)
            self.assertEqual(
                result["video_archive"]["screen_mp4"]["size_bytes"], 123456
            )
            replay = result["video_archive"]["replay_mp4"]
            self.assertTrue(replay["created"])
            self.assertIsNone(replay["error"])
            self.assertEqual(replay["fps"], 10)
            self.assertEqual(replay["width"], 1280)
            self.assertEqual(replay["height"], 720)
            self.assertGreater(replay["frame_count"], 0)
            self.assertGreater(replay["duration_s"], 0.0)
            self.assertGreater(replay["size_bytes"], 0)

            mp4_path = Path(replay["path"])
            self.assertEqual(mp4_path, run_dir / "raw_trace_replay.mp4")
            self.assertTrue(mp4_path.is_file())
            self.assertEqual(mp4_path.stat().st_size, replay["size_bytes"])

            # Verify valid H.264 yuv420p 1280x720 stream via ffprobe
            probe = subprocess.run(
                [
                    str(ffprobe_bin),
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
                    "-of", "json",
                    str(mp4_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            streams = json.loads(probe.stdout)["streams"]
            self.assertEqual(len(streams), 1)
            self.assertEqual(streams[0]["codec_name"], "h264")
            self.assertEqual(streams[0]["pix_fmt"], "yuv420p")
            self.assertEqual(int(streams[0]["width"]), 1280)
            self.assertEqual(int(streams[0]["height"]), 720)
            self.assertEqual(int(streams[0]["nb_frames"]), replay["frame_count"])

            # 2. Verify fallback alpha computation when live_alpha_10hz.csv is absent
            (run_dir / "live_alpha_10hz.csv").unlink()
            fallback_mp4 = run_dir / "raw_trace_replay_no_csv.mp4"
            fb_info = auc.render_raw_trace_replay_mp4(
                run_dir, out_path=fallback_mp4, fps=10, window_s=5.0
            )
            self.assertTrue(fb_info["created"])
            self.assertIsNone(fb_info["error"])
            self.assertTrue(fallback_mp4.is_file())
            self.assertGreater(fallback_mp4.stat().st_size, 0)

            # 3. Verify CLI --render-mp4 & --mp4-fps validation (exit 0 and exit 2)
            cli_ok = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "analyze_unicorn_check.py"),
                    "--run-dir",
                    str(run_dir),
                    "--render-mp4",
                    "--mp4-fps",
                    "10",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cli_ok.returncode, 0, cli_ok.stderr)
            self.assertIn("Replay MP4", cli_ok.stdout)

            cli_bad = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "analyze_unicorn_check.py"),
                    "--run-dir",
                    str(run_dir),
                    "--render-mp4",
                    "--mp4-fps",
                    "99",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cli_bad.returncode, 2)

    # ------------------------------------------------------------------
    # Test 12: RawEegLogger delegation to ChatGPT's eeg_recording.RawRecorder
    # ------------------------------------------------------------------
    def test_raw_eeg_logger_delegates_to_chatgpt_raw_recorder(self) -> None:
        import shutil
        from eeg_recording import RawRecorder
        import gteg_format

        rng = np.random.default_rng(2026)
        frame_sizes = [7, 13, 4, 21, 10]
        total_rows = sum(frame_sizes)

        blocks_17: list[np.ndarray] = []
        cnt = 1
        for sz in frame_sizes:
            blk = rng.normal(0.0, 40.0, size=(sz, 17)).astype(np.float32)
            blk[0, 5] = np.float32(1.0 / 7.0)
            blk[0, 6] = np.float32(-98765.43)
            blk[:, 8:11] = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
            blk[:, 14] = np.float32(82.0)
            blk[:, 15] = np.arange(cnt, cnt + sz, dtype=np.float32)
            blk[:, 16] = np.float32(1.0)
            cnt += sz
            blocks_17.append(blk)

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "20261203_231000_unicorn_check"
            run_dir.mkdir(parents=True, exist_ok=True)
            csv_path = run_dir / "raw_eeg.csv"
            gteg_path = run_dir / f"{run_dir.name}.gteg"

            logger = uhc.RawEegLogger(
                csv_path=csv_path,
                gteg_path=gteg_path,
                serial="UN-2026.08.05",
                simulated=True,
            )
            # 1. Confirm direct delegation to ChatGPT's eeg_recording.RawRecorder
            self.assertIsInstance(logger.recorder, RawRecorder)
            self.assertEqual(logger.gteg_path, gteg_path)

            # 2. Strip TIMESTAMP role first, then push variable-length (n, 18) frames
            roles_18 = (
                [gp.Constants.ChannelRoles.SIGNAL] * 8
                + [gp.Constants.ChannelRoles.AUXILIARY] * 8
                + [gp.Constants.ChannelRoles.QUALITY]
                + [gp.Constants.ChannelRoles.TIMESTAMP]
            )
            logger.setup(
                {},
                {
                    uhc.PORT_IN: {
                        gp.Constants.Keys.CHANNEL_COUNT: 18,
                        gp.Constants.Keys.SAMPLING_RATE: 250.0,
                        gp.Constants.Keys.FRAME_SIZE: 10,
                        gp.Constants.Keys.CHANNEL_ROLES: roles_18,
                    }
                },
            )
            logger.start()
            for blk in blocks_17:
                blk_18 = np.column_stack(
                    (blk, np.full((blk.shape[0], 1), 999.0, dtype=np.float32))
                )
                logger.step({uhc.PORT_IN: blk_18})
                time.sleep(0.005)
            logger.stop()

            # 3. Verify BOTH SHA-256-verified .gteg archive AND bit-exact float32 raw_eeg.csv
            self.assertTrue(gteg_path.is_file())
            self.assertEqual(logger.saved_gteg_path, gteg_path)
            self.assertTrue(csv_path.is_file())

            session = gteg_format.read_gteg(gteg_path, verify_checksums=True)
            expected_raw = np.vstack(blocks_17)
            self.assertEqual(session.raw_eeg.dtype, np.float32)
            self.assertTrue(np.array_equal(session.raw_eeg, expected_raw))
            self.assertEqual(session.timestamps.shape, (total_rows, 2))

            loaded_csv = auc.load_raw_eeg_csv(csv_path)
            self.assertEqual(len(loaded_csv["sample_index"]), total_rows)
            for col_i, col_name in enumerate(auc.RAW_CSV_COLUMNS[4:]):
                self.assertTrue(
                    np.array_equal(loaded_csv[col_name].astype(np.float32), expected_raw[:, col_i]),
                    f"CSV vs RawRecorder bit-exact float32 mismatch on {col_name}",
                )

            # 4. Verify finalize_run_gteg(...) preserves events + alpha_10hz + metadata_qc + SHA-256
            events_path = run_dir / "events.csv"
            with events_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(auc.EVENTS_CSV_COLUMNS)
                writer.writerow(
                    [
                        1, "EYES_OPEN_1", "EO", 1, "0.000", "0.001000",
                        f"{float(session.timestamps[0, 1]):.6f}",
                        "2026-12-03T14:10:00.000+00:00", 0, 1, "Glass.aiff", "Eyes open",
                    ]
                )
                writer.writerow(
                    [
                        2, "PROTOCOL_END", "END", 5, "60.000", "60.001000",
                        f"{float(session.timestamps[-1, 1]):.6f}",
                        "2026-12-03T14:11:00.000+00:00", total_rows, total_rows,
                        "Hero.aiff", "Done",
                    ]
                )

            alpha_csv = run_dir / "live_alpha_10hz.csv"
            with alpha_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(auc.LIVE_ALPHA_CSV_COLUMNS)
                writer.writerow([0, 1, 0, 499, "", "1002.000000", "12.5", "24.25", "18.75"])
                writer.writerow([1, 1, 25, 524, "25", "1002.100000", "13.0", "25.5", "19.0"])

            meta_qc = {
                "run_info": {"run_id": run_dir.name, "gteg_path": str(gteg_path)},
                "acquisition_config": {"raw_recorder_backend": "eeg_recording.RawRecorder"},
                "device": {
                    "serial_number": "UN-2026.08.05",
                    "firmware_version": "1.14",
                    "device_version": "1.0",
                    "channels": [
                        {"index": i, "label": lbl, "range": [-750000.0, 750000.0]}
                        for i, lbl in enumerate(auc.EEG_LABELS)
                    ],
                },
                "video_archive": {
                    "screen_mp4": {
                        "path": str(run_dir / "session_screen.mp4"),
                        "start_mono_s": 1000.5,
                        "start_wall_utc_iso": "2026-12-03T14:10:00.500+00:00",
                    },
                    "replay_mp4": {"path": str(run_dir / "raw_trace_replay.mp4")},
                },
            }

            finalized = uhc.finalize_run_gteg(
                gteg_path,
                events=events_path,
                alpha_10hz_csv=alpha_csv,
                metadata_qc=meta_qc,
            )
            self.assertEqual(finalized, gteg_path)

            enriched = gteg_format.read_gteg(gteg_path, verify_checksums=True)
            self.assertTrue(np.array_equal(enriched.raw_eeg, expected_raw))
            self.assertEqual(len(enriched.events), 2)
            self.assertEqual(enriched.events[0]["phase"], "EYES_OPEN_1")
            self.assertIsNotNone(enriched.alpha_10hz)
            assert enriched.alpha_10hz is not None
            self.assertEqual(enriched.alpha_10hz.shape, (2, 8))
            self.assertAlmostEqual(float(enriched.alpha_10hz[1, 6]), 25.5, places=6)
            self.assertEqual(enriched.manifest["raw_recorder_backend"], "eeg_recording.RawRecorder")
            self.assertEqual(enriched.manifest["device"]["firmware_version"], "1.14")
            self.assertEqual(enriched.manifest["device"]["adc_ranges"]["Oz"], [-750000.0, 750000.0])
            self.assertEqual(enriched.manifest["video"]["replay_mp4"], str(run_dir / "raw_trace_replay.mp4"))

            # 5. Verify RawRecorder save/spool OSError propagates cleanly on close()
            import errno as _errno

            err_dir = Path(td) / "err_run"
            err_dir.mkdir()
            err_logger = uhc.RawEegLogger(csv_path=err_dir / "raw_eeg.csv", simulated=True)
            err_logger.start()
            err_logger.step({uhc.PORT_IN: blocks_17[0]})
            with patch(
                "gteg_format.os.fsync",
                side_effect=OSError(_errno.ENOSPC, "Simulated disk full on close"),
            ):
                with self.assertRaises(OSError):
                    err_logger.close()
            self.assertEqual(err_logger._recorder.stop(overwrite=True), err_dir / "err_run.gteg")

    # ------------------------------------------------------------------
    # Test 13: First-class --gteg analysis on ChatGPT RawRecorder recording
    # ------------------------------------------------------------------
    def test_analyze_gteg_from_chatgpt_raw_recorder(self) -> None:
        import shutil
        from eeg_recording import RawRecorder

        ffprobe_bin = shutil.which("ffprobe") or (
            "/opt/homebrew/bin/ffprobe"
            if os.path.isfile("/opt/homebrew/bin/ffprobe")
            else None
        )
        self.assertIsNotNone(ffprobe_bin, "Expected ffprobe binary installed for MP4 verification")

        fs = 250.0
        n_total = 1500  # 6.0 s
        frame_size = 10
        t = np.arange(n_total, dtype=np.float64) / fs
        rng = np.random.default_rng(314)

        eeg = rng.normal(0.0, 5.0, size=(n_total, 8)).astype(np.float64)
        sine_10 = 20.0 * np.sin(2.0 * np.pi * 10.0 * t)  # 200 uV^2 on PO7/Oz/PO8
        for ch_i in (5, 6, 7):
            eeg[:, ch_i] += sine_10
        eeg_f32 = eeg.astype(np.float32)

        telemetry = np.zeros((n_total, 9), dtype=np.float32)
        telemetry[:, 2] = 1.0 + rng.normal(0.0, 0.005, size=n_total).astype(np.float32)  # accel_z ~ 1 g
        telemetry[:, 6] = 85.0  # battery %
        telemetry[:, 7] = np.arange(1, n_total + 1, dtype=np.float32)  # counter
        telemetry[:, 8] = 1.0  # validation
        # Inject realistic 20-sample driver gap-fill (validation == 0, counter still advancing +1)
        telemetry[700:720, 8] = 0.0
        eeg_f32[700:720, 5:8] = 0.0

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_file = td_path / "viewer_session.gteg"

            # Record directly using ChatGPT's eeg_recording.RawRecorder (events == [])
            rec = RawRecorder(sample_rate=fs)
            rec.start(gteg_file, simulated=False, test_signal=False, serial="UN-2026.08.05", overwrite=True)
            t0 = time.monotonic()
            for f_i, s0 in enumerate(range(0, n_total, frame_size)):
                s1 = min(n_total, s0 + frame_size)
                rec.capture(eeg_f32[s0:s1], telemetry[s0:s1], t0 + (f_i + 1) * (frame_size / fs))
            saved = rec.stop(overwrite=True)
            self.assertEqual(saved, gteg_file)
            self.assertTrue(gteg_file.is_file())

            # Run analyze_unicorn_check.py --gteg <file.gteg> --render-mp4 --mp4-fps 10
            proc = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "analyze_unicorn_check.py"),
                    "--gteg",
                    str(gteg_file),
                    "--render-mp4",
                    "--mp4-fps",
                    "10",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"--gteg CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            out_dir = td_path / "viewer_session_analysis"
            self.assertTrue(out_dir.is_dir())

            # 1. Verify strict RFC-8259 metadata_qc.json (allow_nan=False) & full QC
            meta_text = (out_dir / "metadata_qc.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", meta_text)
            self.assertNotIn("Infinity", meta_text)
            meta = json.loads(meta_text)
            json.dumps(meta, allow_nan=False)

            self.assertEqual(meta["device"]["serial_number"], "UN-2026.08.05")
            self.assertEqual(meta["qc_full"]["n_samples"], n_total)
            self.assertAlmostEqual(meta["qc_full"]["observed_rate_hz"], 250.0, delta=1.0)
            self.assertEqual(meta["qc_full"]["driver_gap_fill_count"], 20)
            self.assertEqual(meta["qc_full"]["underrun_zero_frame_count"], 0)
            self.assertEqual(meta["qc_full"]["counter_gap_events"], 0)
            for ch in ("PO7", "Oz", "PO8"):
                self.assertEqual(meta["verdicts"]["posterior_channels_usable"][ch], "USABLE")
                sp = meta["spectral_posterior"][ch]
                self.assertGreater(sp["overall_n_windows"], 0)
                self.assertGreater(sp["overall_mean_uv2"], 150.0)

            # 2. Verify continuous PSD + trace 300-DPI figure PNG (4200 x 2550)
            png_path = out_dir / "posterior_eo_ec_figure.png"
            self.assertTrue(png_path.is_file())
            png_bytes = png_path.read_bytes()
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(png_bytes), 30_000)
            self.assertEqual(struct.unpack(">II", png_bytes[16:24]), (4200, 2550))

            # 3. Verify ffprobe-valid H.264 yuv420p 1280x720 raw_trace_replay.mp4
            mp4_path = out_dir / "raw_trace_replay.mp4"
            self.assertTrue(mp4_path.is_file())
            replay_meta = meta["video_archive"]["replay_mp4"]
            self.assertTrue(replay_meta["created"])
            self.assertIsNone(replay_meta["error"])
            probe = subprocess.run(
                [
                    str(ffprobe_bin),
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
                    "-of", "json",
                    str(mp4_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            streams = json.loads(probe.stdout)["streams"]
            self.assertEqual(len(streams), 1)
            self.assertEqual(streams[0]["codec_name"], "h264")
            self.assertEqual(streams[0]["pix_fmt"], "yuv420p")
            self.assertEqual(int(streams[0]["width"]), 1280)
            self.assertEqual(int(streams[0]["height"]), 720)
            self.assertGreater(int(streams[0]["nb_frames"]), 0)

            # 4. Verify summary_findings.md reports QC, usability, overall alpha & notes missing EO/EC cues
            md_text = (out_dir / "summary_findings.md").read_text(encoding="utf-8")
            self.assertIn("1. Did this Mac directly acquire live EEG?", md_text)
            self.assertIn("2. Were the posterior channels usable?", md_text)
            self.assertIn("3. What happened to 8–12 Hz power when I closed my eyes?", md_text)
            self.assertIn("EO/EC", md_text)

            # 5. Verify --out-dir custom output + mutual exclusivity exit code 2
            custom_out = td_path / "custom_gteg_out"
            custom_res = auc.analyze_gteg_file(gteg_file, out_dir=custom_out, render_mp4=False)
            self.assertTrue((custom_out / "metadata_qc.json").is_file())
            self.assertEqual(custom_res["qc_full"]["n_samples"], n_total)

            bad_mutex = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "src" / "analyze_unicorn_check.py"),
                    "--gteg",
                    str(gteg_file),
                    "--run-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_mutex.returncode, 2)


class SecondAuditHardwareCheckTests(unittest.TestCase):
    """Regression coverage for second-audit findings F01, F03, F05-F07, F09-F13."""

    def test_f01_skipped_block_phase_order_provenance_and_aborted_reanalysis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Reuse one healthy direct-source Mac run, varying ONE fact per variant:
            # 1. Baseline healthy direct-source Mac run -> PASS & overall ready True
            healthy_dir = _write_synthetic_run_dir(
                td_path / "20261204_100000_healthy",
                duration_s=62.0,
                eo1_start_sample=250,
                write_metadata=True,
                write_live_alpha=True,
            )
            res_ok = auc.analyze_run_dir(healthy_dir, render_mp4=False)
            self.assertEqual(res_ok["verdicts"]["direct_mac_acquisition"], "PASS")
            self.assertEqual(res_ok["verdicts"]["capture_provenance"], "direct_mac_bluetooth")
            self.assertEqual(res_ok["verdicts"]["stream_signal_qc"], "PASS")
            self.assertTrue(res_ok["stage_status"]["protocol_completed"])
            self.assertTrue(res_ok["verdicts"]["overall_hardware_check_ready"])

            # 2. Skipped EC2 (zero usable EC2 windows) on direct-source run -> direct_mac PASS, ready False
            skip_dir = _write_synthetic_run_dir(
                td_path / "20261204_100100_skipped_ec2",
                duration_s=62.0,
                eo1_start_sample=250,
                write_metadata=True,
                write_live_alpha=True,
            )
            with (skip_dir / "events.csv").open("r", encoding="utf-8", newline="") as fh:
                ev_rows = list(csv.DictReader(fh))
            # Collapse EC2 start onto PROTOCOL_END so EC2 has 0 usable windows
            end_row = ev_rows[-1]
            ev_rows[-2]["actual_elapsed_s"] = end_row["actual_elapsed_s"]
            ev_rows[-2]["mono_s"] = end_row["mono_s"]
            ev_rows[-2]["sample_index"] = end_row["sample_index"]
            ev_rows[-2]["hardware_counter"] = end_row["hardware_counter"]
            with (skip_dir / "events.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(auc.EVENTS_CSV_COLUMNS))
                w.writeheader()
                w.writerows(ev_rows)
            res_skip = auc.analyze_run_dir(skip_dir, render_mp4=False)
            self.assertEqual(res_skip["verdicts"]["direct_mac_acquisition"], "PASS")
            self.assertFalse(res_skip["stage_status"]["protocol_completed"])
            self.assertFalse(res_skip["verdicts"]["overall_hardware_check_ready"])

            # 3. Exchanging middle two phase labels (EO1, EO2, EC1, EC2) -> protocol_completed False & ready False
            swap_dir = _write_synthetic_run_dir(
                td_path / "20261204_100200_swapped_phases",
                duration_s=62.0,
                eo1_start_sample=250,
                write_metadata=True,
                write_live_alpha=True,
            )
            with (swap_dir / "events.csv").open("r", encoding="utf-8", newline="") as fh:
                sw_rows = list(csv.DictReader(fh))
            sw_rows[1]["phase"], sw_rows[2]["phase"] = sw_rows[2]["phase"], sw_rows[1]["phase"]
            sw_rows[1]["condition"], sw_rows[2]["condition"] = sw_rows[2]["condition"], sw_rows[1]["condition"]
            with (swap_dir / "events.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(auc.EVENTS_CSV_COLUMNS))
                w.writeheader()
                w.writerows(sw_rows)
            res_swap = auc.analyze_run_dir(swap_dir, render_mp4=False)
            self.assertEqual(res_swap["verdicts"]["direct_mac_acquisition"], "PASS")
            self.assertFalse(res_swap["stage_status"]["protocol_completed"])
            self.assertFalse(res_swap["verdicts"]["overall_hardware_check_ready"])

            # 4. Fixture explicitly marked Windows MUST NOT receive direct-Mac Bluetooth PASS
            win_dir = _write_synthetic_run_dir(
                td_path / "20261204_100300_windows_origin",
                duration_s=62.0,
                eo1_start_sample=250,
                write_metadata=True,
                write_live_alpha=True,
            )
            win_meta_path = win_dir / "metadata_qc.json"
            win_meta = json.loads(win_meta_path.read_text(encoding="utf-8"))
            win_meta["environment"]["os"] = "Windows"
            win_meta["environment"]["platform"] = "Windows-11-10.0.22631-SP0"
            win_meta_path.write_text(json.dumps(win_meta, indent=2), encoding="utf-8")
            res_win = auc.analyze_run_dir(win_dir, render_mp4=False)
            self.assertEqual(res_win["verdicts"]["stream_signal_qc"], "PASS")
            self.assertEqual(res_win["verdicts"]["direct_mac_acquisition"], "FAIL")
            self.assertNotEqual(res_win["verdicts"]["capture_provenance"], "direct_mac_bluetooth")
            self.assertFalse(res_win["verdicts"]["overall_hardware_check_ready"])

            # 5. Re-analyzing an aborted run (with valid EO1+EC1 before abort) yields identical QC verdicts
            abort_dir = _write_synthetic_run_dir(
                td_path / "20261204_100400_aborted",
                duration_s=38.0,
                eo1_start_sample=250,
                partial_abort=False,
                write_metadata=True,
                write_live_alpha=False,
            )
            with (abort_dir / "events.csv").open("r", encoding="utf-8", newline="") as fh:
                ab_rows = list(csv.DictReader(fh))
            # Keep EO1, EC1, EO2 start, then abort at 35 s (sample 9000) before EC2
            abort_sample = 250 + int(round(35.0 * 250.0))
            ab_rows = ab_rows[:3] + [
                {
                    "event_id": "4",
                    "phase": "PROTOCOL_ABORTED",
                    "condition": "ABORT",
                    "block_index": "-1",
                    "scheduled_elapsed_s": "35.000",
                    "actual_elapsed_s": "35.000000",
                    "mono_s": f"{1000.0 + abort_sample / 250.0:.6f}",
                    "wall_utc_iso": "2026-12-03T13:00:36.000+00:00",
                    "sample_index": str(abort_sample),
                    "hardware_counter": str(abort_sample + 1),
                    "cue_sound": "",
                    "cue_speech": "User aborted during EO2",
                }
            ]
            with (abort_dir / "events.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(auc.EVENTS_CSV_COLUMNS))
                w.writeheader()
                w.writerows(ab_rows)
            res_ab1 = auc.analyze_run_dir(abort_dir, render_mp4=False)
            self.assertEqual(res_ab1["stage_status"]["failed_stage"], "Stage 3")
            self.assertEqual(res_ab1["stage_status"]["error_type"], "ProtocolAborted")
            res_ab2 = auc.analyze_run_dir(abort_dir, render_mp4=False)
            self.assertEqual(res_ab1["verdicts"], res_ab2["verdicts"])
            self.assertEqual(res_ab1["verdicts"]["stream_signal_qc"], "PASS")
            self.assertEqual(res_ab2["verdicts"]["stream_signal_qc"], "PASS")
            self.assertEqual(res_ab2["verdicts"]["direct_mac_acquisition"], "PASS")
            self.assertFalse(res_ab2["stage_status"]["protocol_completed"])
            self.assertFalse(res_ab2["verdicts"]["overall_hardware_check_ready"])

            # A genuine hardware acquisition failure in stage_status must still fail stream_signal_qc
            ab_meta_path = abort_dir / "metadata_qc.json"
            ab_meta = json.loads(ab_meta_path.read_text(encoding="utf-8"))
            ab_meta["stage_status"]["failed_stage"] = "Stage 1"
            ab_meta["stage_status"]["error_type"] = "BluetoothError"
            ab_meta_path.write_text(json.dumps(ab_meta, indent=2), encoding="utf-8")
            res_hw_fail = auc.analyze_run_dir(abort_dir, render_mp4=False)
            self.assertEqual(res_hw_fail["verdicts"]["stream_signal_qc"], "FAIL")
            self.assertEqual(res_hw_fail["verdicts"]["direct_mac_acquisition"], "FAIL")

    def test_f03_multiple_screen_takes_never_overwrite_first_clip(self) -> None:
        import io

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            base_mp4 = td_path / "session_screen.mp4"

            class _FakeTakeProc:
                def __init__(self, target_path: Path, payload: bytes) -> None:
                    self._rc: int | None = None
                    self.stderr = io.BytesIO(b"")
                    self.stdin = io.BytesIO()
                    target_path.write_bytes(payload)

                def poll(self) -> int | None:
                    return self._rc

                def wait(self, timeout: float | None = None) -> int:
                    self._rc = 0
                    return 0

            take_num = [0]

            def _popen(cmd: list[str], **_kw: object) -> _FakeTakeProc:
                take_num[0] += 1
                out_file = Path(cmd[-1])
                return _FakeTakeProc(out_file, f"take-{take_num[0]}-bytes".encode("utf-8"))

            logged_events: list[tuple[str, str]] = []
            rec = uhc.ScreenVideoRecorder(
                out_path=base_mp4,
                screen_device="1",
                fps=30,
                enabled=True,
                ffmpeg_bin="/usr/bin/true",
                popen_factory=_popen,
                event_logger=lambda phase, **kw: logged_events.append((phase, str(kw.get("detail", "")))),
            )
            self.assertTrue(rec.start())
            rec.stop()
            self.assertTrue(rec.start())
            meta2 = rec.stop()

            take2_mp4 = td_path / "session_screen_take02.mp4"
            self.assertTrue(base_mp4.is_file())
            self.assertTrue(take2_mp4.is_file())
            self.assertEqual(base_mp4.read_bytes(), b"take-1-bytes")
            self.assertEqual(take2_mp4.read_bytes(), b"take-2-bytes")
            self.assertEqual(len(meta2["takes"]), 2)
            self.assertIn("take=1", logged_events[0][1])
            self.assertIn("take=2", logged_events[2][1])

    def test_f05_zero_valid_placeholder_rows_do_not_satisfy_live_gate(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        _qapp = QApplication.instance() or QApplication([])

        class _StubScope:
            def __init__(self) -> None:
                self.start_enabled: bool = False
                self.start_tooltip: str = ""
                self.started_label: str | None = None
                self.start_cb = None

            def _delete_with_tree(self, obj: object) -> object:
                return obj

            def set_start_callback(self, cb: object) -> None:
                self.start_cb = cb

            def set_start_enabled(self, enabled: bool, tooltip: str = "") -> None:
                self.start_enabled = bool(enabled)
                self.start_tooltip = tooltip

            def set_phase_banner(self, *_args: object) -> None:
                pass

            def mark_protocol_started(self, label: str) -> None:
                self.started_label = label

            def add_event_marker(self, *_args: object) -> None:
                pass

        class _StubSensor:
            def set_stage_text(self, _text: str) -> None:
                pass

        class _StubPipeline:
            def add_error_handler(self, _cb: object) -> None:
                pass

        class _StubApp:
            window = None

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_out = td_path / "placeholder_gate.gteg"
            logger = uhc.RawEegLogger(gteg_out)
            scope = _StubScope()
            fake_now = [1000.0]
            try:
                with patch.object(uhc.time, "monotonic", side_effect=lambda: fake_now[0]):
                    ctrl = uhc.ProtocolController(
                        app=_StubApp(),  # type: ignore[arg-type]
                        pipeline=_StubPipeline(),  # type: ignore[arg-type]
                        raw_logger=logger,
                        eeg_scope=scope,  # type: ignore[arg-type]
                        sensor_widget=_StubSensor(),  # type: ignore[arg-type]
                        events_csv_path=td_path / "events.csv",
                        countdown_s=0.0,
                        auto_start=False,
                        keep_open=True,
                        no_audio=True,
                    )
                    try:
                        # 1. 250 invalid placeholder scans keep Start disabled & trigger_protocol refused
                        placeholder = np.zeros((250, 17), dtype=np.float32)  # counter=0, validation=0
                        logger.step({uhc.PORT_IN: placeholder})
                        ctrl._on_watchdog_tick()
                        self.assertFalse(scope.start_enabled)
                        ctrl.trigger_protocol()
                        self.assertFalse(ctrl._protocol_active)
                        self.assertIsNone(scope.started_label)

                        # 2. 250 valid scans enable Start
                        fake_now[0] += 0.1
                        valid_block = np.zeros((250, 17), dtype=np.float32)
                        valid_block[:, 15] = np.arange(1, 251, dtype=np.float32)
                        valid_block[:, 16] = 1.0
                        logger.step({uhc.PORT_IN: valid_block})
                        ctrl._on_watchdog_tick()
                        self.assertTrue(scope.start_enabled)

                        # 3. Once the last valid scan goes stale, fresh placeholders MUST disable Start again
                        fake_now[0] += uhc.ProtocolController.LIVE_GATE_MAX_FRAME_AGE_S + 0.25
                        logger.step({uhc.PORT_IN: placeholder})
                        ctrl._on_watchdog_tick()
                        self.assertFalse(scope.start_enabled)
                        ctrl.trigger_protocol()
                        self.assertFalse(ctrl._protocol_active)
                        self.assertIsNone(scope.started_label)
                    finally:
                        ctrl.stop_timers()
            finally:
                logger.close()

    def test_f06_f07_f09_f10_f11_f12_f13_analysis_and_archive_regressions(self) -> None:
        from scipy import signal as sp_signal
        from gteg_format import import_gteg_to_run_dir, read_gteg, write_gteg

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # F06 + F12: Bundled fixture is synthetic -> direct_mac_acquisition != PASS, and exclude_s=0 reflected in Markdown
            fixture = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"
            out_fix = td_path / "fixture_out"
            res_fix = auc.analyze_gteg_file(fixture, out_dir=out_fix, exclude_s=0.0, render_mp4=False)
            self.assertNotEqual(res_fix["verdicts"]["direct_mac_acquisition"], "PASS")
            md_fix = (out_fix / "summary_findings.md").read_text(encoding="utf-8")
            self.assertIn("0-s post-transition excluded", md_fix)
            self.assertNotIn("2-s post-transition excluded", md_fix)

            # F07: Two constant spans [0 uV, 1000 uV] across a 250-count jump have 0 uV filtered excursion & 0% artifacts
            x_step = np.concatenate([np.zeros(500), np.full(500, 1000.0)])
            val_step = np.ones(1000, dtype=np.float64)
            cnt_step = np.concatenate([np.arange(1, 501, dtype=np.float64), np.arange(751, 1251, dtype=np.float64)])
            disp_filt = auc._gap_safe_display_filter(x_step, val_step, fs=250.0, counter=cnt_step)
            self.assertLess(float(np.nanmax(np.abs(disp_filt))), 1e-6)
            sos_qc = sp_signal.butter(4, [1.0, 40.0], btype="bandpass", fs=250.0, output="sos")
            # Add tiny physiological tone so spans aren't classified FLAT, while step jump is 1000 uV
            t_s = np.arange(1000, dtype=np.float64) / 250.0
            x_tone_step = x_step + 10.0 * np.sin(2.0 * np.pi * 10.0 * t_s)
            qc_step = auc._compute_channel_qc(
                x_tone_step, val_step == 1.0, (-400_000.0, 400_000.0), sos_qc, fs=250.0, counter=cnt_step
            )
            self.assertEqual(qc_step["verdict"], "USABLE")
            self.assertEqual(qc_step["gross_artifact_window_pct"], 0.0)

            # F09: Mid-frame cue with 250-sample frames resolves via sample_clock (~475) and sets uncertainty flag
            n_ev = 1000
            sidx_arr = np.arange(n_ev, dtype=np.int64)
            # Frame receipts stepped every 250 samples: rows 0..249 -> 101.0, rows 250..499 -> 102.0, etc.
            frame_mono = 100.0 + ((sidx_arr // 250) + 1) * 1.0
            recon_mono = 100.0 + (sidx_arr + 1) / 250.0
            ev_csv = td_path / "midframe_events.csv"
            with ev_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "event_id", "phase", "condition", "block_index",
                        "scheduled_elapsed_s", "actual_elapsed_s", "mono_s",
                        "wall_utc_iso", "sample_index", "hardware_counter",
                        "cue_sound", "cue_speech",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "event_id": 1, "phase": "EYES_CLOSED_1_START", "condition": "EC", "block_index": 2,
                    "scheduled_elapsed_s": 1.9, "actual_elapsed_s": 1.9,
                    "mono_s": 101.904, "wall_utc_iso": "2026-12-04T00:00:01.904Z",
                    "sample_index": 250, "hardware_counter": 250, "cue_sound": "", "cue_speech": "",
                })
            raw_ev_df = {
                "sample_index": sidx_arr,
                "frame_arrival_mono_s": frame_mono,
            }
            parsed_evs, align_info = auc.load_and_align_events(
                ev_csv, raw_ev_df, recon_mono, 1.0 / 250.0, 100.0, 250.0
            )
            self.assertEqual(len(parsed_evs), 1)
            self.assertEqual(parsed_evs[0].callback_sample_index, 250)
            self.assertTrue(470 <= parsed_evs[0].resolved_row_idx <= 480)
            self.assertTrue(parsed_evs[0].alignment_uncertainty_flag)
            self.assertTrue(align_info["alignment_uncertainty_flag"])

            # F10: Ten 10-Hz alpha estimates from a 250-sample block get distinct monotonic timestamps
            alpha_csv = td_path / "alpha_10hz.csv"
            alpha_node = uhc.LiveAlphaPowerNode(csv_path=alpha_csv)
            try:
                t500 = np.arange(750, dtype=np.float64) / 250.0
                sig = (15.0 * np.sin(2.0 * np.pi * 10.0 * t500)).astype(np.float32)
                blk1 = np.column_stack([sig[:250], sig[:250], sig[:250], np.arange(1, 251, dtype=np.float32), np.ones(250, dtype=np.float32)])
                blk2 = np.column_stack([sig[250:500], sig[250:500], sig[250:500], np.arange(251, 501, dtype=np.float32), np.ones(250, dtype=np.float32)])
                blk3 = np.column_stack([sig[500:750], sig[500:750], sig[500:750], np.arange(501, 751, dtype=np.float32), np.ones(250, dtype=np.float32)])
                alpha_node.step({uhc.PORT_IN: blk1})
                alpha_node.step({uhc.PORT_IN: blk2})
                alpha_node.step({uhc.PORT_IN: blk3})
            finally:
                alpha_node.close()
            with alpha_csv.open("r", encoding="utf-8") as f:
                rows_a = list(csv.DictReader(f))
            self.assertGreaterEqual(len(rows_a), 11)
            ts_last10 = [float(r["window_end_mono_s"]) for r in rows_a[-10:]]
            self.assertEqual(len(set(round(v, 6) for v in ts_last10)), 10)
            for earlier, later in zip(ts_last10[:-1], ts_last10[1:]):
                self.assertAlmostEqual(later - earlier, 0.10, places=3)

            # F11: 50 Hz mains interference (100 uV @ 50 Hz + 10 uV @ 10 Hz) is flagged DEGRADED
            t_m = np.arange(1000, dtype=np.float64) / 250.0
            x_50hz = 10.0 * np.sin(2.0 * np.pi * 10.0 * t_m) + 100.0 * np.sin(2.0 * np.pi * 50.0 * t_m)
            qc_50 = auc._compute_channel_qc(
                x_50hz, np.ones(1000, dtype=bool), (-400_000.0, 400_000.0), sos_qc, fs=250.0
            )
            self.assertEqual(qc_50["verdict"], "DEGRADED")
            self.assertGreater(qc_50["line_noise_ratio_50hz"], 5.0)

            # F13: Re-importing .gteg with disabled screen capture and failed replay MP4 never invents video files
            raw_v = np.zeros((250, 17), dtype=np.float32)
            raw_v[:, 15] = np.arange(1, 251, dtype=np.float32)
            raw_v[:, 16] = 1.0
            ts_v = np.column_stack((np.arange(250, dtype=np.float64), np.arange(250, dtype=np.float64) / 250.0))
            no_vid_gteg = td_path / "no_video.gteg"
            write_gteg(no_vid_gteg, raw_v, ts_v, [])
            uhc.finalize_run_gteg(
                no_vid_gteg,
                events=[],
                alpha_10hz_csv=None,
                metadata_qc={
                    "run_info": {"run_id": "no_vid_test"},
                    "video_archive": {
                        "screen_mp4": {"enabled": False, "status": "disabled", "path": str(td_path / "session_screen.mp4")},
                        "replay_mp4": {"created": False, "path": str(td_path / "raw_trace_replay.mp4"), "error": "ffmpeg not found"},
                    },
                },
            )
            no_vid_session = read_gteg(no_vid_gteg, verify_checksums=True)
            self.assertIsNone(no_vid_session.manifest["video"]["screen_mp4"])
            self.assertIsNone(no_vid_session.manifest["video"]["replay_mp4"])
            reimp_dir = td_path / "reimported_run"
            import_gteg_to_run_dir(no_vid_gteg, reimp_dir)
            reimp_meta = json.loads((reimp_dir / "metadata_qc.json").read_text(encoding="utf-8"))
            self.assertFalse(reimp_meta["video_archive"]["screen_mp4"]["enabled"])
            self.assertEqual(reimp_meta["video_archive"]["screen_mp4"]["status"], "disabled")
            self.assertFalse(reimp_meta["video_archive"]["replay_mp4"]["created"])


if __name__ == "__main__":
    unittest.main()
