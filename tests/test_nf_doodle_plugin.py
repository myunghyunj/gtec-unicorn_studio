#!/usr/bin/env python3
"""Offline unit & integration tests for the Doodle Jump Neurofeedback plugin suite:
  - nf_doodle_engine.py  (DSP parity, calibration, artifact/tilt guard, physics, .gteg enricher)
  - nf_doodle_plugin.py  (offscreen Qt mount into ChatGPT's ViewerWindow, Liquid Glass guard,
                          pop-out/dock-back, replay badge, quit-guard-safe RawRecorder enrichment)
  - nf_doodle_replay.py  (1280x720 H.264 MP4 replay + strict RFC-8259 summary JSON)

Strict Separation Rule:
All tests run completely offline on synthetic EEG signals with zero Bluetooth access and
zero edits to any ChatGPT-owned viewer files.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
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
from eeg_recording import RawRecorder
import gteg_format
import nf_doodle_engine as nde
import nf_doodle_replay as ndr


def _load_lsl_oz_from_zip() -> types.ModuleType:
    """Load verbatim team module lsl_oz.py from unicorn-lsl.zip, or independent Hann reference."""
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

    mod = types.ModuleType("lsl_oz_doodle_test")
    mod.__file__ = f"{zip_path}!/{matches[0]}"
    with patch.dict(sys.modules, {"pylsl": MagicMock()}):
        exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def _find_ffprobe() -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"):
        if os.path.isfile(cand):
            return cand
    return None


def _build_enriched_doodle_gteg(
    gteg_path: Path,
    *,
    duration_s: float = 6.0,
    fs: float = 250.0,
    frame_size: int = 10,
    dropout_slice: tuple[int, int] | None = (900, 920),
    serial: str = "UN-2026.08.05",
    seed: int = 2026,
) -> tuple[Path, np.ndarray, np.ndarray]:
    """Record a realistic synthetic 17-ch EEG + Doodle Jump session via ChatGPT's RawRecorder
    and enrich it with nf_doodle_engine.enrich_gteg_with_game_session."""
    rng = np.random.default_rng(seed)
    n_total = int(round(duration_s * fs))
    t = np.arange(n_total, dtype=np.float64) / fs

    # 8-ch EEG: ~5 uV broadband + 25 uV 10 Hz posterior alpha (~312.5 uV^2, strong boost!)
    eeg = rng.normal(0.0, 5.0, size=(n_total, 8)).astype(np.float64)
    alpha_wave = 25.0 * np.sin(2.0 * np.pi * 10.0 * t)
    for ch_i in nde.POSTERIOR_INDICES:
        eeg[:, ch_i] += alpha_wave
    eeg_f32 = eeg.astype(np.float32)

    telemetry = np.zeros((n_total, 9), dtype=np.float32)
    telemetry[:, 2] = 1.0 + rng.normal(0.0, 0.005, size=n_total).astype(np.float32)
    telemetry[:, 6] = 88.0  # battery %
    telemetry[:, 7] = np.arange(1, n_total + 1, dtype=np.float32)  # counter
    telemetry[:, 8] = 1.0  # validation

    if dropout_slice is not None:
        d0, d1 = dropout_slice
        telemetry[d0:d1, 8] = 0.0  # driver gap-fill (counter still advances +1)
        eeg_f32[d0:d1, 5:8] = 0.0

    rec = RawRecorder(sample_rate=fs)
    rec.start(gteg_path, simulated=False, test_signal=False, serial=serial, overwrite=True)

    tracker = nde.PosteriorAlphaTracker(sampling_rate=fs)
    guard = nde.ArtifactAndTiltGuard(fs_hz=fs, holdoff_s=0.25)
    engine = nde.DoodleJumpEngine(seed=seed, baseline_uv2=150.0, target_uv2=220.0)
    cal = nde.CalibrationResult(
        channel_mode="oz",
        duration_s=20.0,
        exclude_s=2.0,
        n_estimates=180,
        baseline_median_uv2=150.0,
        baseline_iqr_uv2=40.0,
        target_uv2=220.0,
        po7_median_uv2=148.0,
        oz_median_uv2=150.0,
        po8_median_uv2=152.0,
        used_fallback=False,
        started_mono_s=100.0,
        finished_mono_s=120.0,
    )
    engine.set_calibration(cal)

    t0 = float(rec.start_monotonic) if rec.start_monotonic is not None else time.monotonic()
    tape = nde.GameSessionTape(state_hz=20.0)
    tape.begin_recording(start_mono_s=t0, game_metadata={"channel_mode": "oz"})
    tape.set_calibration(cal)
    tape.record_events(engine.start_round(seed=seed, mono_s=t0, recorded_sample_index=0))
    tape.record_game_state(engine.snapshot(t0, recorded_sample_index=0), force=True)

    frame_dt = frame_size / fs
    for f_i, s0 in enumerate(range(0, n_total, frame_size)):
        s1 = min(n_total, s0 + frame_size)
        arrival = t0 + (f_i + 1) * frame_dt
        e_blk = eeg_f32[s0:s1]
        t_blk = telemetry[s0:s1]
        rec.capture(e_blk, t_blk, arrival)

        ests = tracker.push_frame(e_blk, t_blk, arrival, recorded_sample_index=s0)
        for est in ests:
            tape.record_alpha_estimate(est)
            engine.apply_alpha_estimate(est)

        status = guard.update(e_blk, t_blk, arrival)
        tape.record_events(engine.apply_signal_status(status, arrival, recorded_sample_index=s1 - 1))
        tape.record_events(
            engine.step(frame_dt, key_steer=0.0, mono_s=arrival, recorded_sample_index=s1 - 1)
        )
        tape.record_game_state(engine.snapshot(arrival, recorded_sample_index=s1 - 1))

    saved = rec.stop(overwrite=True)
    assert saved == gteg_path
    payload = tape.end_recording()
    enriched = nde.enrich_gteg_with_game_session(
        gteg_path,
        payload,
        game_manifest={"channel_mode": "oz", "rounds_played": engine.round_index},
    )
    return enriched, eeg_f32, telemetry


class TestNfDoodlePlugin(unittest.TestCase):
    """Comprehensive verification suite for the Doodle Jump Neurofeedback plugin."""

    # ------------------------------------------------------------------
    # 1. PosteriorAlphaTracker parity against lsl_oz.py & exact 25-sample hop
    # ------------------------------------------------------------------
    def test_posterior_alpha_tracker_lsl_oz_parity_and_exact_25_sample_hop(self) -> None:
        lsl_oz = _load_lsl_oz_from_zip()
        fs = 250.0
        n_win = 500
        t_win = np.arange(n_win, dtype=np.float64) / fs

        # Verbatim lsl_oz.py parity on analytical 10 Hz sine (A=20 uV -> 200 uV^2) + DC offset
        sine_10 = 20.0 * np.sin(2.0 * np.pi * 10.0 * t_win) + 321.5
        ref_sine = lsl_oz.alpha_power(sine_10, fs)
        got_sine = nde.alpha_power_uv2(sine_10, fs)
        self.assertTrue(np.isclose(got_sine, ref_sine, rtol=1e-12, atol=0.0))
        self.assertAlmostEqual(got_sine, 200.0, delta=1e-3)

        # Broadband + alpha + 60 Hz line noise + DC offset
        rng = np.random.default_rng(777)
        mixed = (
            -2345.6
            + rng.normal(0.0, 10.0, size=n_win)
            + 16.0 * np.sin(2.0 * np.pi * 10.5 * t_win + 0.3)
            + 25.0 * np.sin(2.0 * np.pi * 60.0 * t_win)
        )
        self.assertTrue(
            np.isclose(nde.alpha_power_uv2(mixed, fs), lsl_oz.alpha_power(mixed, fs), rtol=1e-12, atol=0.0)
        )

        # Inclusive 8.0 Hz and 12.0 Hz boundary parity
        for f_edge in (8.0, 12.0):
            edge_sig = 10.0 * np.sin(2.0 * np.pi * f_edge * t_win)
            self.assertTrue(
                np.isclose(
                    nde.alpha_power_uv2(edge_sig, fs),
                    lsl_oz.alpha_power(edge_sig, fs),
                    rtol=1e-12,
                    atol=0.0,
                )
            )

        # Irregular Bluetooth chunks + validation==0 + counter gap +3 + NaN + uint32 rollover
        eeg_rows: list[list[float]] = []
        tel_rows: list[list[float]] = []
        cnt = 1.0
        t_idx = 0

        def _append_valid(count: int, *, start_cnt: float | None = None) -> None:
            nonlocal cnt, t_idx
            if start_cnt is not None:
                cnt = start_cnt
            for _ in range(count):
                t_s = t_idx / fs
                row_eeg = [0.0] * 8
                row_eeg[5] = 10.0 * math.sin(2.0 * math.pi * 10.0 * t_s)  # PO7: 50 uV^2
                row_eeg[6] = 20.0 * math.sin(2.0 * math.pi * 10.0 * t_s)  # Oz: 200 uV^2
                row_eeg[7] = 15.0 * math.sin(2.0 * math.pi * 10.0 * t_s)  # PO8: 112.5 uV^2
                eeg_rows.append(row_eeg)
                tel_rows.append([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0, cnt, 1.0])
                cnt = 0.0 if cnt == float(2**32 - 1) else (cnt + 1.0)
                t_idx += 1

        # Segment 1: 600 valid -> 5 estimates (499, 524, 549, 574, 599)
        _append_valid(600)

        # Discontinuity 1: 6 samples with validation==0 while counter keeps advancing +1
        for _ in range(6):
            eeg_rows.append([0.0] * 8)
            tel_rows.append([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0, cnt, 0.0])
            cnt += 1.0
            t_idx += 1

        # Segment 2: 575 valid -> 4 estimates
        _append_valid(575)

        # Discontinuity 2: counter jump +3 (post-jump valid finite sample retained as sample 1!)
        cnt += 2.0
        _append_valid(550)  # Segment 3: 550 valid -> 3 estimates

        # Discontinuity 3: single NaN in Oz while validation==1
        nan_row = [0.0] * 8
        nan_row[6] = float("nan")
        eeg_rows.append(nan_row)
        tel_rows.append([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0, cnt, 1.0])
        cnt += 1.0
        t_idx += 1

        # Segment 4: spans uint32 rollover (2**32 - 200 .. 2**32 - 1 -> 0 .. 349) without false reset!
        _append_valid(550, start_cnt=float(2**32 - 200))  # 3 estimates

        eeg_all = np.asarray(eeg_rows, dtype=np.float32)
        # Keep telemetry in float64 here so Segment 4's uint32 rollover (2**32 - 200..2**32 - 1)
        # is represented without float32 24-bit mantissa rounding
        tel_all = np.asarray(tel_rows, dtype=np.float64)

        chunk_sizes = [4, 13, 7, 25, 11, 3, 19, 17, 1, 29]
        tracker = nde.PosteriorAlphaTracker(sampling_rate=fs)
        all_ests: list[nde.AlphaEstimate] = []

        cursor = 0
        c_i = 0
        while cursor < len(eeg_all):
            sz = chunk_sizes[c_i % len(chunk_sizes)]
            c_i += 1
            end = min(len(eeg_all), cursor + sz)
            ests = tracker.push_frame(
                eeg_all[cursor:end],
                tel_all[cursor:end],
                arrival_mono_s=100.0 + end / fs,
                recorded_sample_index=cursor,
            )
            cursor = end
            if cursor < 500:
                self.assertEqual(ests, [], f"Must not emit during initial 500-sample warmup (cursor={cursor})")
            all_ests.extend(ests)

        self.assertEqual(len(all_ests), 5 + 4 + 3 + 3)
        self.assertTrue(tracker.within_segment_deltas_all_25)

        by_seg: dict[int, list[nde.AlphaEstimate]] = {}
        for est in all_ests:
            by_seg.setdefault(est.segment_id, []).append(est)
            self.assertEqual(est.window_end_sample_index - est.window_start_sample_index, 499)
            self.assertAlmostEqual(est.po7_uv2, 50.0, delta=0.8)
            self.assertAlmostEqual(est.oz_uv2, 200.0, delta=2.0)
            self.assertAlmostEqual(est.po8_uv2, 112.5, delta=1.5)
            self.assertAlmostEqual(est.composite_uv2, (est.po7_uv2 + est.oz_uv2 + est.po8_uv2) / 3.0, places=6)

        self.assertEqual(len(by_seg), 4)
        seg_ids = sorted(by_seg.keys())
        self.assertEqual([len(by_seg[s]) for s in seg_ids], [5, 4, 3, 3])
        for seg_list in by_seg.values():
            self.assertIsNone(seg_list[0].delta_samples_in_segment)
            for prev_e, cur_e in zip(seg_list, seg_list[1:]):
                self.assertEqual(cur_e.delta_samples_in_segment, 25)
                self.assertEqual(cur_e.window_end_sample_index - prev_e.window_end_sample_index, 25)

    # ------------------------------------------------------------------
    # 2. BaselineCalibrator & ArtifactAndTiltGuard
    # ------------------------------------------------------------------
    def test_baseline_calibrator_and_artifact_tilt_guard(self) -> None:
        # Part A: 20 s BaselineCalibrator excludes initial 2.0 s & signal_ok=False estimates
        cal = nde.BaselineCalibrator(duration_s=20.0, exclude_s=2.0)
        t0 = 1000.0
        cal.start(t0, channel_mode="oz")
        self.assertTrue(cal.active)

        def _mk_est(idx: int, t_mono: float, oz_val: float) -> nde.AlphaEstimate:
            return nde.AlphaEstimate(
                estimate_index=idx,
                segment_id=1,
                window_start_sample_index=idx * 25,
                window_end_sample_index=idx * 25 + 499,
                delta_samples_in_segment=None if idx == 0 else 25,
                window_end_mono_s=t_mono,
                po7_uv2=oz_val * 0.9,
                oz_uv2=oz_val,
                po8_uv2=oz_val * 1.1,
                composite_uv2=oz_val,
            )

        # Initial 2.0 s: huge 9000 uV^2 outliers MUST be excluded
        prog, res = cal.update(t0 + 1.5, [_mk_est(0, t0 + 0.5, 9000.0), _mk_est(1, t0 + 1.9, 9000.0)], signal_ok=True)
        self.assertAlmostEqual(prog, 1.5 / 20.0, places=5)
        self.assertIsNone(res)
        self.assertEqual(cal.collected_count, 0)

        # Artifact window (signal_ok=False) inside [2, 20) MUST also be excluded
        _, res = cal.update(t0 + 5.0, [_mk_est(2, t0 + 4.0, 8888.0)], signal_ok=False)
        self.assertIsNone(res)
        self.assertEqual(cal.collected_count, 0)

        # Clean post-exclusion values: [10, 12, 14, 16, 18, 20, 22, 24, 26] -> median=18, IQR=22-14=8
        clean_vals = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0]
        clean_ests = [_mk_est(10 + i, t0 + 3.0 + i * 1.5, v) for i, v in enumerate(clean_vals)]
        prog, res = cal.update(t0 + 20.0, clean_ests, signal_ok=True)
        self.assertEqual(prog, 1.0)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertFalse(cal.active)
        self.assertFalse(res.used_fallback)
        self.assertEqual(res.n_estimates, len(clean_vals))
        self.assertAlmostEqual(res.baseline_median_uv2, 18.0, places=6)
        self.assertAlmostEqual(res.baseline_iqr_uv2, 8.0, places=6)
        # target = 18 + max(0.5*8=4.0, 0.25*18=4.5) = 22.5
        self.assertAlmostEqual(res.target_uv2, 22.5, places=6)

        # Fallback calibration when 0 clean/valid estimates arrive
        cal_empty = nde.BaselineCalibrator(duration_s=20.0, exclude_s=2.0, fallback_baseline_uv2=15.0)
        cal_empty.start(t0, channel_mode="oz")
        # Dropout/clipped estimates must be excluded from BOTH clean and valid buckets
        cal_empty.update(t0 + 4.0, [_mk_est(0, t0 + 3.5, 500.0)], signal_ok=False, guard_category="dropout")
        cal_empty.update(t0 + 6.0, [_mk_est(1, t0 + 5.5, 500.0)], signal_ok=False, guard_category="clipped")
        self.assertEqual(cal_empty.clean_count, 0)
        self.assertEqual(cal_empty.valid_count, 0)
        fb_res = cal_empty.finish_early(t0 + 7.0)
        self.assertIsNotNone(fb_res)
        assert fb_res is not None
        self.assertTrue(fb_res.used_fallback)
        self.assertFalse(fb_res.used_all_valid_fallback)
        self.assertAlmostEqual(fb_res.baseline_median_uv2, 15.0, places=6)

        # Dual-bucket dry-cap fallback: when <5 clean estimates exist due to AC/motion holds,
        # valid non-dropout/non-clipped estimates populate valid_count & finish with used_all_valid_fallback=True
        cal_dual = nde.BaselineCalibrator(duration_s=20.0, exclude_s=2.0, fallback_baseline_uv2=15.0)
        cal_dual.start(t0, channel_mode="oz")
        noisy_ests = [_mk_est(20 + i, t0 + 3.0 + i * 1.0, v) for i, v in enumerate([180.0, 195.0, 200.0, 205.0, 220.0])]
        cal_dual.update(
            t0 + 10.0,
            noisy_ests,
            signal_ok=False,
            guard_category="amplitude_artifact",
        )
        self.assertEqual(cal_dual.clean_count, 0)
        self.assertEqual(cal_dual.valid_count, 5)
        self.assertEqual(cal_dual.collected_count, 5)
        self.assertAlmostEqual(cal_dual.live_median_uv2 or 0.0, 200.0, places=6)
        dual_res = cal_dual.finish_early(t0 + 12.0)
        assert dual_res is not None
        self.assertFalse(dual_res.used_fallback)
        self.assertTrue(dual_res.used_all_valid_fallback)
        self.assertAlmostEqual(dual_res.baseline_median_uv2, 200.0, places=6)

        # Part B: ArtifactAndTiltGuard — presets, >=28-sample 1-40 Hz AC filter, 0.25 s hold-off & tilt
        guard = nde.ArtifactAndTiltGuard(fs_hz=250.0, holdoff_s=0.25, tilt_ema_alpha=1.0)
        self.assertEqual(guard.guard_mode, "dry_cap")
        self.assertEqual(guard.ptp_limit_uv, 1200.0)
        self.assertEqual(guard.motion_g_limit, 0.45)
        self.assertEqual(guard.gyro_dps_limit, 160.0)
        cnt_base = 1

        def _mk_frame(
            n: int = 10,
            *,
            oz_vals: np.ndarray | float = 10.0,
            po7_vals: np.ndarray | float = 0.0,
            val: float = 1.0,
            accel_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0),
            gyro_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ) -> tuple[np.ndarray, np.ndarray]:
            nonlocal cnt_base
            e = np.zeros((n, 8), dtype=np.float32)
            e[:, 5] = po7_vals
            e[:, 6] = oz_vals
            tel = np.zeros((n, 9), dtype=np.float32)
            tel[:, 0:3] = np.asarray(accel_xyz, dtype=np.float32)
            tel[:, 3:6] = np.asarray(gyro_xyz, dtype=np.float32)
            tel[:, 6] = 90.0
            tel[:, 7] = np.arange(cnt_base, cnt_base + n, dtype=np.float32)
            tel[:, 8] = val
            cnt_base += n
            return e, tel

        # Initial clean frame (< 28 samples -> AC filter still in warmup, posterior_ptp_uv is None)
        st = guard.update(*_mk_frame(), mono_s=10.0)
        self.assertTrue(st.signal_ok)
        self.assertEqual(st.category, "ok")
        self.assertIsNone(st.posterior_ptp_uv)

        # 1. Dropout (validation == 0) + hold-off recovery (0.10 s stays False -> 0.30 s clears True)
        st = guard.update(*_mk_frame(val=0.0), mono_s=10.10)
        self.assertFalse(st.signal_ok)
        self.assertEqual(st.category, "dropout")
        st_hold = guard.update(*_mk_frame(val=1.0), mono_s=10.20)  # +0.10 s < 0.25 s
        self.assertFalse(st_hold.signal_ok)
        st_ok = guard.update(*_mk_frame(val=1.0), mono_s=10.40)  # +0.30 s >= 0.25 s
        self.assertTrue(st_ok.signal_ok)
        self.assertEqual(st_ok.category, "ok")

        # 2. Clipped rail (+750,000 uV)
        st = guard.update(*_mk_frame(oz_vals=750000.0), mono_s=11.0)
        self.assertFalse(st.signal_ok)
        self.assertEqual(st.category, "clipped")
        self.assertTrue(guard.update(*_mk_frame(), mono_s=11.35).signal_ok)

        # 3. 1–40 Hz AC peak-to-peak amplitude check (default guard_mode="dry_cap" = 1200 uV after >=28 samples)
        # Warm up causal 1–40 Hz + 58–62 Hz SOS filter beyond MIN_AC_FILTER_SAMPLES (28)
        st_warm = guard.update(*_mk_frame(n=40, oz_vals=10.0), mono_s=11.60)
        self.assertTrue(st_warm.signal_ok)
        self.assertIsNotNone(st_warm.posterior_ptp_uv)

        # Under dry_cap (1200 uV), a 500 uV ptp 15 Hz AC wave stays signal_ok=True
        t_sub = np.arange(50, dtype=np.float64) / 250.0
        sub_burst = (250.0 * np.sin(2.0 * np.pi * 15.0 * t_sub)).astype(np.float32)
        st_sub = guard.update(*_mk_frame(n=50, oz_vals=sub_burst), mono_s=11.80)
        self.assertTrue(st_sub.signal_ok)
        self.assertEqual(st_sub.category, "ok")
        assert st_sub.posterior_ptp_uv is not None
        self.assertLess(st_sub.posterior_ptp_uv, 1200.0)
        self.assertGreater(st_sub.posterior_ptp_uv, 350.0)

        # A true > 1200 uV 1–40 Hz AC burst (~1800 uV ptp) trips amplitude_artifact
        big_burst = (900.0 * np.sin(2.0 * np.pi * 15.0 * t_sub)).astype(np.float32)
        st = guard.update(*_mk_frame(n=50, oz_vals=big_burst), mono_s=12.0)
        self.assertFalse(st.signal_ok)
        self.assertEqual(st.category, "amplitude_artifact")
        assert st.posterior_ptp_uv is not None
        self.assertGreater(st.posterior_ptp_uv, 1200.0)

        # Flush rolling 1.0 s (250-sample) AC ptp buffer cleanly with 300 clean samples then pass hold-off
        guard.update(*_mk_frame(n=300, oz_vals=5.0), mono_s=13.2)
        self.assertTrue(guard.update(*_mk_frame(n=10, oz_vals=5.0), mono_s=13.55).signal_ok)

        # 4. Head motion jerk (+0.5 g -> |a| = 1.5 g, delta = 0.5 g > 0.45 g in dry_cap)
        st = guard.update(*_mk_frame(accel_xyz=(0.0, 0.0, 1.5)), mono_s=14.0)
        self.assertFalse(st.signal_ok)
        self.assertEqual(st.category, "motion_artifact")
        self.assertTrue(guard.update(*_mk_frame(accel_xyz=(0.0, 0.0, 1.0)), mono_s=14.35).signal_ok)

        # 5. Headset tilt neutral calibration + ±6 deg deadzone + left/right steering signs
        self.assertTrue(guard.set_neutral_from_current())
        self.assertTrue(guard.neutral_calibrated)

        def _accel_at_deg(deg: float) -> tuple[float, float, float]:
            rad = math.radians(deg)
            return (math.sin(rad), 0.0, math.cos(rad))

        # Inside ±6 deg deadzone -> tilt_steer == 0.0
        st_dz = guard.update(*_mk_frame(accel_xyz=_accel_at_deg(4.0)), mono_s=15.0)
        self.assertEqual(st_dz.tilt_steer, 0.0)
        st_dz_neg = guard.update(*_mk_frame(accel_xyz=_accel_at_deg(-5.0)), mono_s=15.05)
        self.assertEqual(st_dz_neg.tilt_steer, 0.0)

        # Right tilt (+15 deg) -> positive steer; left tilt (-15 deg) -> negative steer
        st_r = guard.update(*_mk_frame(accel_xyz=_accel_at_deg(15.0)), mono_s=15.10)
        self.assertGreater(st_r.tilt_steer, 0.0)
        self.assertLess(st_r.tilt_steer, 1.0)
        st_l = guard.update(*_mk_frame(accel_xyz=_accel_at_deg(-15.0)), mono_s=15.15)
        self.assertLess(st_l.tilt_steer, 0.0)
        self.assertGreater(st_l.tilt_steer, -1.0)

        # Full deflection (+30 deg / -30 deg) -> +1.0 / -1.0
        self.assertAlmostEqual(
            guard.update(*_mk_frame(accel_xyz=_accel_at_deg(30.0)), mono_s=15.20).tilt_steer,
            1.0,
            places=5,
        )
        self.assertAlmostEqual(
            guard.update(*_mk_frame(accel_xyz=_accel_at_deg(-30.0)), mono_s=15.25).tilt_steer,
            -1.0,
            places=5,
        )
        guard.clear_neutral()
        self.assertFalse(guard.neutral_calibrated)
        self.assertEqual(
            guard.update(*_mk_frame(accel_xyz=_accel_at_deg(20.0)), mono_s=15.30).tilt_steer,
            0.0,
        )

        # 6. Explicit ptp_limit_uv=350.0 override + guard_mode="standard" (500 uV) + guard_mode="dropout_only"
        guard_350 = nde.ArtifactAndTiltGuard(fs_hz=250.0, ptp_limit_uv=350.0, holdoff_s=0.25)
        self.assertEqual(guard_350.ptp_limit_uv, 350.0)
        cnt_base = 1
        guard_350.update(*_mk_frame(n=40, oz_vals=0.0), mono_s=20.0)
        st_350 = guard_350.update(
            *_mk_frame(n=50, oz_vals=(260.0 * np.sin(2.0 * np.pi * 15.0 * t_sub)).astype(np.float32)),
            mono_s=20.2,
        )
        self.assertFalse(st_350.signal_ok)
        self.assertEqual(st_350.category, "amplitude_artifact")

        cnt_base = 1
        guard_std = nde.ArtifactAndTiltGuard(fs_hz=250.0, guard_mode="standard", holdoff_s=0.25)
        self.assertEqual(guard_std.ptp_limit_uv, 500.0)
        self.assertEqual(guard_std.motion_g_limit, 0.35)
        self.assertEqual(guard_std.gyro_dps_limit, 120.0)
        guard_std.update(*_mk_frame(n=40, oz_vals=0.0), mono_s=21.0)
        st_std = guard_std.update(
            *_mk_frame(n=50, oz_vals=(360.0 * np.sin(2.0 * np.pi * 15.0 * t_sub)).astype(np.float32)),
            mono_s=21.2,
        )
        self.assertFalse(st_std.signal_ok)
        self.assertEqual(st_std.category, "amplitude_artifact")

        # Live switch to dropout_only immediately releases amplitude/motion hold-off and ignores motion/AC spikes
        guard_std.set_guard_mode("dropout_only")
        self.assertIsNone(guard_std.ptp_limit_uv)
        self.assertIsNone(guard_std.motion_g_limit)
        self.assertIsNone(guard_std.gyro_dps_limit)
        st_do_ok = guard_std.update(
            *_mk_frame(
                n=50,
                oz_vals=(1500.0 * np.sin(2.0 * np.pi * 15.0 * t_sub)).astype(np.float32),
                accel_xyz=(0.0, 0.0, 2.5),
                gyro_xyz=(0.0, 0.0, 350.0),
            ),
            mono_s=21.25,
        )
        self.assertTrue(st_do_ok.signal_ok)
        self.assertEqual(st_do_ok.category, "ok")
        st_do_drop = guard_std.update(*_mk_frame(n=10, val=0.0), mono_s=21.30)
        self.assertFalse(st_do_drop.signal_ok)
        self.assertEqual(st_do_drop.category, "dropout")

    # ------------------------------------------------------------------
    # 3. DoodleJumpEngine deterministic physics, boost, safety pause & wrap
    # ------------------------------------------------------------------
    def test_doodle_jump_engine_deterministic_physics_and_safety(self) -> None:
        # Same seed -> identical platform layouts and trajectories
        e1 = nde.DoodleJumpEngine(seed=1337, baseline_uv2=20.0)
        e2 = nde.DoodleJumpEngine(seed=1337, baseline_uv2=20.0)
        e1.start_round(seed=1337, mono_s=1.0)
        e2.start_round(seed=1337, mono_s=1.0)

        p1 = [(p.id, round(p.x, 4), round(p.y, 4), round(p.width, 4), p.kind) for p in e1.platforms]
        p2 = [(p.id, round(p.x, 4), round(p.y, 4), round(p.width, 4), p.kind) for p in e2.platforms]
        self.assertEqual(p1, p2)

        for k in range(60):
            e1.step(1.0 / 60.0, key_steer=0.25, mono_s=1.0 + k / 60.0)
            e2.step(1.0 / 60.0, key_steer=0.25, mono_s=1.0 + k / 60.0)
        self.assertEqual(e1.player_x, e2.player_x)
        self.assertEqual(e1.player_y, e2.player_y)
        self.assertEqual(e1.score, e2.score)

        # Higher boost_u yields strictly higher jump velocity & apex altitude than low boost_u
        def _measure_apex(oz_power_uv2: float) -> tuple[float, float]:
            eng = nde.DoodleJumpEngine(seed=42, baseline_uv2=20.0)
            est = nde.AlphaEstimate(
                estimate_index=0,
                segment_id=1,
                window_start_sample_index=0,
                window_end_sample_index=499,
                delta_samples_in_segment=None,
                window_end_mono_s=2.0,
                po7_uv2=oz_power_uv2,
                oz_uv2=oz_power_uv2,
                po8_uv2=oz_power_uv2,
                composite_uv2=oz_power_uv2,
            )
            # Converge EMA cleanly
            for _ in range(25):
                eng.apply_alpha_estimate(est)
            eng.start_round(seed=42, mono_s=2.0)
            init_vy = eng.player_vy
            apex = eng.player_y
            for step_i in range(90):
                eng.step(1.0 / 60.0, key_steer=0.0, mono_s=2.0 + step_i / 60.0)
                if eng.player_y > apex:
                    apex = eng.player_y
                if eng.player_vy < 0.0:
                    break
            return init_vy, apex

        low_vy, low_apex = _measure_apex(10.0)   # ratio = 0.5 -> boost_u = 0.0
        high_vy, high_apex = _measure_apex(50.0)  # ratio = 2.5 -> boost_u ~ 1.0
        self.assertGreater(high_vy, low_vy * 1.4)
        self.assertGreater(high_apex, low_apex * 1.8)

        # Artifact pause freezes player position cleanly and resumes seamlessly
        eng = nde.DoodleJumpEngine(seed=99, baseline_uv2=20.0)
        eng.start_round(seed=99, mono_s=5.0)
        eng.step(1.0 / 60.0, key_steer=0.5, mono_s=5.02)

        bad_status = nde.ArtifactStatus(
            signal_ok=False,
            reason="Signal dropout (validation != 1)",
            category="dropout",
            posterior_ptp_uv=None,
            accel_mag_g=1.0,
            gyro_mag_dps=0.0,
            tilt_deg=0.0,
            tilt_steer=0.0,
            neutral_calibrated=False,
            mono_s=5.04,
        )
        pause_evs = eng.apply_signal_status(bad_status, mono_s=5.04, recorded_sample_index=120)
        self.assertEqual(eng.state, "artifact_pause")
        self.assertEqual([ev["phase"] for ev in pause_evs], ["ARTIFACT_PAUSE"])

        frozen_pos = (eng.player_x, eng.player_y, eng.player_vx, eng.player_vy, eng.score)
        for i in range(30):
            self.assertEqual(eng.step(1.0 / 60.0, key_steer=1.0, mono_s=5.05 + i / 60.0), [])
        self.assertEqual(
            (eng.player_x, eng.player_y, eng.player_vx, eng.player_vy, eng.score),
            frozen_pos,
        )

        ok_status = nde.ArtifactStatus(
            signal_ok=True,
            reason="",
            category="ok",
            posterior_ptp_uv=30.0,
            accel_mag_g=1.0,
            gyro_mag_dps=0.0,
            tilt_deg=0.0,
            tilt_steer=0.0,
            neutral_calibrated=False,
            mono_s=5.60,
        )
        res_evs = eng.apply_signal_status(ok_status, mono_s=5.60, recorded_sample_index=260)
        self.assertEqual(eng.state, "playing")
        self.assertEqual([ev["phase"] for ev in res_evs], ["ARTIFACT_RESUME"])
        eng.step(1.0 / 60.0, key_steer=0.0, mono_s=5.62)
        self.assertNotEqual(eng.player_y, frozen_pos[1])

        # Horizontal wrap-around both right -> left and left -> right
        wrap_eng = nde.DoodleJumpEngine(seed=7)
        wrap_eng.start_round(seed=7, mono_s=0.0)
        for _ in range(120):
            # Steer right continuously until wrapped across WORLD_WIDTH -> near 0
            prev_x = wrap_eng.player_x
            wrap_eng.step(0.02, key_steer=1.0, mono_s=0.02)
            if wrap_eng.player_x < prev_x:
                wrapped_right = True
                break
        else:
            wrapped_right = False
        self.assertTrue(wrapped_right)

        for _ in range(120):
            prev_x = wrap_eng.player_x
            wrap_eng.step(0.02, key_steer=-1.0, mono_s=0.04)
            if wrap_eng.player_x > prev_x:
                wrapped_left = True
                break
        else:
            wrapped_left = False
        self.assertTrue(wrapped_left)

        # Snapshot is strict RFC-8259 JSON serializable
        snap = wrap_eng.snapshot(mono_s=10.0, recorded_sample_index=500)
        json.dumps(snap, allow_nan=False)
        self.assertGreater(len(snap["platforms"]), 0)

    # ------------------------------------------------------------------
    # 4. RawRecorder + enrich_gteg_with_game_session + analyze_unicorn_check --gteg
    # ------------------------------------------------------------------
    def test_raw_recorder_enrich_gteg_and_analyze_unicorn_check_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_path = td_path / "doodle_live_session.gteg"
            enriched, orig_eeg_f32, orig_tel_f32 = _build_enriched_doodle_gteg(
                gteg_path,
                duration_s=6.0,
                dropout_slice=(900, 920),
                serial="UN-2026.08.05",
            )
            self.assertEqual(enriched, gteg_path)

            # Verify SHA-256 checksums and all enriched members via gteg_format.read_gteg
            session = gteg_format.read_gteg(gteg_path, verify_checksums=True)
            expected_17 = np.hstack((orig_eeg_f32, orig_tel_f32))
            self.assertEqual(session.raw_eeg.dtype, np.float32)
            self.assertTrue(np.array_equal(session.raw_eeg, expected_17))
            self.assertEqual(session.timestamps.shape, (1500, 2))
            self.assertIsNotNone(session.alpha_10hz)
            assert session.alpha_10hz is not None
            self.assertGreater(session.alpha_10hz.shape[0], 10)
            self.assertIsNotNone(session.game_state)
            assert session.game_state is not None
            self.assertGreater(len(session.game_state), 20)
            self.assertGreater(len(session.events), 0)
            self.assertIn("game", session.manifest)
            self.assertEqual(session.manifest["game"]["name"], "Doodle Jump Neurofeedback")
            self.assertIn("calibration", session.manifest["game"])

            # Verify analyze_unicorn_check.analyze_gteg_file still works cleanly on enriched game .gteg!
            out_dir = td_path / "analysis_out"
            res = auc.analyze_gteg_file(gteg_path, out_dir=out_dir, render_mp4=False)
            json.dumps(res, allow_nan=False)
            self.assertEqual(res["device"]["serial_number"], "UN-2026.08.05")
            self.assertEqual(res["qc_full"]["n_samples"], 1500)
            self.assertEqual(res["qc_full"]["driver_gap_fill_count"], 20)
            for ch in ("PO7", "Oz", "PO8"):
                self.assertEqual(res["verdicts"]["posterior_channels_usable"][ch], "USABLE")
                self.assertGreater(res["spectral_posterior"][ch]["overall_mean_uv2"], 200.0)
            self.assertTrue((out_dir / "posterior_eo_ec_figure.png").is_file())
            self.assertTrue((out_dir / "summary_findings.md").is_file())

    # ------------------------------------------------------------------
    # 5. Offscreen Qt Plugin Mount Smoke Test (ChatGPT ViewerWindow + Glass + Pop-Out + Replay + Recording)
    # ------------------------------------------------------------------
    def test_offscreen_qt_plugin_mount_glass_popout_replay_and_recording(self) -> None:
        probe = r"""
import json
import tempfile
import time
from pathlib import Path
import numpy as np
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

import gteg_format
import view_eeg
from eeg_glass import GlassSurface
from nf_doodle_plugin import DoodleJumpPlugin, PLUGIN_ENTRY, REPLAY_BADGE_TEXT, create_plugin

assert PLUGIN_ENTRY is DoodleJumpPlugin
assert isinstance(create_plugin(), DoodleJumpPlugin)

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    viewer_args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
    app, pipeline = view_eeg.build_pipeline(viewer_args)
    viewer = app.viewer
    buf = viewer.buffer

    orig_capture = buf.recorder.capture
    orig_start = buf.recorder.start
    orig_stop = buf.recorder.stop
    orig_apply = viewer.apply_appearance

    plugin = DoodleJumpPlugin()
    ws = plugin.mount(viewer, buf)
    assert plugin.mounted

    # 1. Verify #74 Liquid Glass guard: ZERO GlassSurface children over DoodleJumpCanvas,
    #    opaque canvas paint, and docked GlassSurfaces keep empty backdrop (zero blur overhead)
    assert len(ws.canvas.findChildren(GlassSurface)) == 0, "GlassSurface must NOT overlay DoodleJumpCanvas"
    assert ws.canvas.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent) is True
    for surface in (ws.alpha_hud, ws.controls_card, ws.replay_bar):
        assert isinstance(surface, GlassSurface)
        assert surface._sources == ()
        assert surface._backdrop.isNull()

    # 2. Switch to Ctrl+3 game page and verify view menu shortcut exists
    plugin.activate_page()
    assert viewer.pages.currentWidget() is ws
    assert plugin._menu_action is not None
    assert plugin._menu_action.shortcut().toString() != ""

    # 3. Light & Dark mode toggle via ViewerWindow.set_appearance_mode + paint verification
    orig_appearance = viewer.appearance_mode
    try:
        viewer.set_appearance_mode("light")
        assert ws.light is True
        pm_light = ws.grab()
        assert not pm_light.isNull()
        viewer.set_appearance_mode("dark")
        assert ws.light is False
        pm_dark = ws.grab()
        assert not pm_dark.isNull()
    finally:
        viewer.set_appearance_mode(orig_appearance)

    # 4. Pop-Out & Dock-Back without losing mounted state
    pop_win = plugin.pop_out()
    assert pop_win is not None
    assert ws.is_popped_out is True
    assert plugin.is_popped_out is True
    plugin.dock_in_viewer()
    assert ws.is_popped_out is False
    assert plugin.is_popped_out is False
    assert viewer.pages.currentWidget() is ws

    # 5. Full recording lifecycle via the unified top-bar Record button + separate Start Round:
    #    cancelled save dialog leaves recording idle; accepted path starts recording, and Start Round logs exact 1 ROUND_START!
    from unittest.mock import patch as _rec_patch

    assert not hasattr(ws, "start_record_button")
    assert not hasattr(ws, "record_toggle_button")
    gteg_out = td_path / "plugin_recorded.gteg"
    viewer.recording.set_input_available(True)
    with _rec_patch.object(viewer.recording, "choose_file", return_value=None):
        viewer.record_button.click()
    assert ws.engine.state == "idle", f"Cancelled top-bar Record should keep game idle, got {ws.engine.state!r}"
    assert buf.recorder.recording is False
    assert ws.recording_state == "idle"

    with _rec_patch.object(viewer.recording, "choose_file", return_value=gteg_out):
        viewer.record_button.click()
    assert buf.recorder.recording is True
    assert ws.recording_state == "recording"
    ws.start_button.click()
    assert ws.engine.state == "playing"

    t0 = time.monotonic()
    for f_i in range(75):  # 750 samples @ 250 Hz = 3.0 s -> 11 alpha estimates
        t_f = (np.arange(10, dtype=np.float64) + f_i * 10) / 250.0
        eeg = np.zeros((10, 8), dtype=np.float32)
        eeg[:, 5:8] = (22.0 * np.sin(2.0 * np.pi * 10.0 * t_f))[:, None].astype(np.float32)
        tel = np.zeros((10, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 6] = 91.0
        tel[:, 7] = np.arange(f_i * 10 + 1, f_i * 10 + 11, dtype=np.float32)
        tel[:, 8] = 1.0
        buf.recorder.capture(eeg, tel, t0 + (f_i + 1) * 0.04)
        if f_i % 5 == 0:
            ws._on_tick()

    ws._on_tick()
    assert ws.tracker.estimate_count == 11
    assert ws.tracker.within_segment_deltas_all_25 is True

    # Verify enrichment completes BEFORE RecordControl.settled emits!
    settled_results = []
    loop = QEventLoop()

    def _on_settled(ok: bool) -> None:
        # Read archive RIGHT INSIDE settled handler to prove quit-guard safety!
        sess_now = gteg_format.read_gteg(gteg_out, verify_checksums=True)
        round_starts = [ev for ev in sess_now.events if ev.get("phase") == "ROUND_START"]
        settled_results.append((ok, len(sess_now.raw_eeg), len(sess_now.game_state or []), sess_now.alpha_10hz is not None, "game" in sess_now.manifest, len(round_starts)))
        loop.quit()

    viewer.recording.settled.connect(_on_settled)
    viewer.recording.finish()
    QTimer.singleShot(10000, loop.quit)
    loop.exec()

    assert len(settled_results) == 1, f"Expected settled signal once, got {settled_results}"
    ok_flag, n_raw, n_states, has_alpha, has_game_meta, n_round_starts = settled_results[0]
    assert ok_flag is True
    assert n_raw == 750
    assert n_states >= 1
    assert has_alpha is True
    assert has_game_meta is True
    assert n_round_starts == 1, f"Expected exact 1 ROUND_START from Start Round, got {n_round_starts}"
    assert plugin.last_enriched_gteg == gteg_out

    # 6. Load recorded .gteg into in-plugin Replay mode & deterministic render mode
    ws.load_replay_gteg(gteg_out)
    assert ws.replay_mode is True
    assert not ws.canvas.replay_badge.isHidden()
    assert ws.canvas.replay_badge.text() == REPLAY_BADGE_TEXT
    assert not ws.replay_bar.isHidden()
    assert ws.alpha_hud.signal_pill.text() == REPLAY_BADGE_TEXT
    ws.exit_replay_mode()
    assert ws.replay_mode is False
    assert ws.canvas.replay_badge.isHidden()

    # Verify `Plugins -> ... -> Load Replay (.gteg)…` menu action (top-level or plugin submenu) triggers cleanly
    from unittest.mock import patch as _patch
    from PySide6.QtWidgets import QFileDialog as _QFileDialog
    def _collect_menu_actions(menu):
        found = []
        for a in menu.actions():
            if a.menu() is not None:
                found.extend(_collect_menu_actions(a.menu()))
            else:
                found.append(a)
        return found
    replay_actions = [
        act
        for top in viewer.window_handle.menuBar().actions()
        if top.menu() is not None and "plugin" in top.menu().title().replace("&", "").lower()
        for act in _collect_menu_actions(top.menu())
        if "replay" in act.text().lower()
    ]
    assert len(replay_actions) == 1, f"Expected 1 Load Replay action in Plugins menu, got {replay_actions}"
    with _patch.object(_QFileDialog, "getOpenFileName", return_value=(str(gteg_out), "Unicorn EEG Archive (*.gteg)")):
        replay_actions[0].trigger()
    assert ws.replay_mode is True
    ws.exit_replay_mode()

    # Verify deterministic archive-render seeking (`load_archive_for_render` + `seek_archive_time`)
    plugin.load_archive_for_render(gteg_out)
    seek_info = plugin.seek_archive_time(2.5)
    assert isinstance(seek_info, dict)
    assert seek_info.get("sample_index", 0) > 0
    assert not viewer.window_handle.grab().isNull()

    # 7. Clean unmount restores all ChatGPT originals
    plugin.unmount()
    assert not plugin.mounted
    assert buf.recorder.capture == orig_capture
    assert buf.recorder.start == orig_start
    assert buf.recorder.stop == orig_stop
    assert viewer.apply_appearance == orig_apply
    print("OFFSCREEN_PLUGIN_INTEGRATION_OK")
"""
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONPATH"] = os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR)))
        proc = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Offscreen Qt plugin test failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("OFFSCREEN_PLUGIN_INTEGRATION_OK", proc.stdout)

    # ------------------------------------------------------------------
    # 6. Offline Replay MP4 & Strict RFC-8259 Session Summary (nf_doodle_replay.py)
    # ------------------------------------------------------------------
    def test_offline_doodle_replay_mp4_and_summary(self) -> None:
        ffprobe_bin = _find_ffprobe()
        self.assertIsNotNone(ffprobe_bin, "Expected ffprobe binary installed for MP4 verification")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_path = td_path / "doodle_replay_session.gteg"
            _build_enriched_doodle_gteg(
                gteg_path,
                duration_s=6.0,
                dropout_slice=(900, 920),
                serial="UN-2026.08.05",
            )

            out_mp4 = td_path / "doodle_replay_10fps.mp4"
            out_summary = td_path / "doodle_summary.json"

            # Execute nf_doodle_replay.py CLI under -W error::ResourceWarning (zero warnings!)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error::ResourceWarning",
                    str(WORKSPACE_DIR / "src" / "nf_doodle_replay.py"),
                    "--gteg",
                    str(gteg_path),
                    "--out-mp4",
                    str(out_mp4),
                    "--fps",
                    "10",
                    "--summary-json",
                    str(out_summary),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"nf_doodle_replay CLI failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            # Verify MP4 exists and passes ffprobe validation (h264, yuv420p, 1280x720, nb_frames > 0)
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 10_000)
            probe = subprocess.run(
                [
                    str(ffprobe_bin),
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
                    "-of", "json",
                    str(out_mp4),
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
            self.assertEqual(int(streams[0]["nb_frames"]), 60)  # 6.0 s @ 10 fps

            # Decode two distinct movie times (0.1 s vs 4.5 s) and verify canvas gameplay motion (never frozen at t=0)
            ffmpeg_bin = ndr._find_ffmpeg_binary()
            self.assertIsNotNone(ffmpeg_bin, "Expected ffmpeg binary installed for frame decode check")

            def _decode_frame_rgb(ts_s: float) -> np.ndarray:
                dec = subprocess.run(
                    [
                        str(ffmpeg_bin),
                        "-v", "error",
                        "-ss", f"{ts_s:.2f}",
                        "-i", str(out_mp4),
                        "-frames:v", "1",
                        "-f", "rawvideo",
                        "-pix_fmt", "rgb24",
                        "pipe:1",
                    ],
                    capture_output=True,
                    check=True,
                )
                expected_bytes = 1280 * 720 * 3
                self.assertEqual(len(dec.stdout), expected_bytes)
                return np.frombuffer(dec.stdout, dtype=np.uint8).reshape(720, 1280, 3)

            frame_early = _decode_frame_rgb(0.10)
            frame_late = _decode_frame_rgb(4.50)
            # Check gameplay viewport region (left 900 px) shows genuine animation & state progression
            vp_diff = np.abs(frame_early[:, :900, :].astype(np.int16) - frame_late[:, :900, :].astype(np.int16))
            changed_pixels = int(np.count_nonzero(np.any(vp_diff > 10, axis=2)))
            self.assertGreater(
                changed_pixels,
                2000,
                f"Exported MP4 appears frozen between t=0.1 s and t=4.5 s (changed_pixels={changed_pixels})",
            )

            # Verify strict RFC-8259 summary JSON (allow_nan=False)
            self.assertTrue(out_summary.is_file())
            summary_text = out_summary.read_text(encoding="utf-8")
            self.assertNotIn("NaN", summary_text)
            self.assertNotIn("Infinity", summary_text)
            summary = json.loads(summary_text)
            json.dumps(summary, allow_nan=False)

            for key in (
                "source_mode",
                "device_serial",
                "duration_s",
                "n_samples",
                "invalid_pct",
                "peak_score",
                "n_rounds",
                "calibration",
                "alpha_10hz_count",
                "within_segment_deltas_all_25",
                "mean_alpha_ratio",
                "boost_active_pct",
                "artifact_pause_pct",
                "n_game_states",
                "guard_mode",
                "sensitivity",
                "channel_mode",
                "used_all_valid_fallback",
                "raw_ptp_uv",
                "dropout_resets",
            ):
                self.assertIn(key, summary)

            self.assertEqual(summary["device_serial"], "UN-2026.08.05")
            self.assertEqual(summary["n_samples"], 1500)
            self.assertGreater(summary["invalid_pct"], 1.0)
            self.assertGreaterEqual(summary["n_rounds"], 1)
            self.assertGreater(summary["alpha_10hz_count"], 10)
            self.assertTrue(summary["within_segment_deltas_all_25"])
            self.assertGreater(summary["artifact_pause_pct"], 0.0)
            self.assertGreater(summary["n_game_states"], 20)
            self.assertIsInstance(summary["calibration"], dict)
            self.assertGreaterEqual(summary["dropout_resets"], 1)

            # Plain viewer .gteg (alpha_10hz=None, DemoHeadset counter starting at 0) fallback check
            plain_gteg = td_path / "plain_demo.gteg"
            n_plain = 750
            raw_plain = np.zeros((n_plain, 17), dtype=np.float32)
            t_p = np.arange(n_plain, dtype=np.float64) / 250.0
            raw_plain[:, 5:8] = (20.0 * np.sin(2.0 * np.pi * 10.0 * t_p))[:, None].astype(np.float32)
            raw_plain[:, 10] = 1.0
            raw_plain[:, 15] = np.arange(0, n_plain, dtype=np.float32)  # starts at 0!
            raw_plain[:, 16] = 1.0
            ts_plain = np.column_stack((np.arange(n_plain, dtype=np.float64) // 10, t_p))
            gteg_format.write_gteg(plain_gteg, raw_plain, ts_plain, [], manifest_extra={"source_mode": "synthetic_test"})
            plain_sum = ndr.summarize_doodle_session(plain_gteg)
            self.assertEqual(plain_sum["alpha_10hz_count"], 11)
            self.assertTrue(plain_sum["within_segment_deltas_all_25"])

            # Direct Python API check (zero ResourceWarning, zero top-level PySide6/gpype on summarize)
            direct = ndr.summarize_doodle_session(gteg_path)
            self.assertEqual(direct["n_samples"], 1500)

            src_pythonpath = os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR)))
            pure_probe = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error::ResourceWarning",
                    "-c",
                    (
                        "import sys, nf_doodle_replay as ndr; "
                        f"s = ndr.summarize_doodle_session({str(gteg_path)!r}); "
                        "assert s['n_samples'] == 1500; "
                        "assert 'PySide6' not in sys.modules and 'gpype' not in sys.modules"
                    ),
                ],
                env={**os.environ, "PYTHONPATH": src_pythonpath},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(pure_probe.returncode, 0, pure_probe.stderr)

            # Explicit 1600x1040 real-Qt UI (`ViewerWindow` + `DoodleJumpPlugin`) MP4 render check
            out_hi_mp4 = td_path / "doodle_real_ui_1600x1040.mp4"
            ui_env = dict(os.environ)
            ui_env["QT_QPA_PLATFORM"] = "offscreen"
            ui_env["PYTHONPATH"] = src_pythonpath
            hi_proc = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error::ResourceWarning",
                    "-c",
                    (
                        "import json, nf_doodle_replay as ndr; "
                        f"r = ndr.render_doodle_replay_mp4({str(gteg_path)!r}, {str(out_hi_mp4)!r}, "
                        "fps=10, max_duration_s=1.0, width=1600, height=1040); "
                        "assert r['created'] is True and r['frame_count'] == 10, r; "
                        "print(json.dumps(r))"
                    ),
                ],
                env=ui_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                hi_proc.returncode,
                0,
                f"Real-Qt 1600x1040 MP4 render failed:\nSTDOUT:\n{hi_proc.stdout}\nSTDERR:\n{hi_proc.stderr}",
            )
            hi_probe = subprocess.run(
                [
                    str(ffprobe_bin),
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
                    "-of", "json",
                    str(out_hi_mp4),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            hi_stream = json.loads(hi_probe.stdout)["streams"][0]
            self.assertEqual(hi_stream["codec_name"], "h264")
            self.assertEqual(hi_stream["pix_fmt"], "yuv420p")
            self.assertEqual(int(hi_stream["width"]), 1600)
            self.assertEqual(int(hi_stream["height"]), 1040)
            self.assertEqual(int(hi_stream["nb_frames"]), 10)

            # FFmpeg early-exit BrokenPipeError safety check (zero uncaught exceptions / ResourceWarnings)
            fake_ffmpeg = td_path / "fake_ffmpeg_fail.sh"
            fake_ffmpeg.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            fake_ffmpeg.chmod(0o755)
            bp_proc = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error::ResourceWarning",
                    "-c",
                    (
                        "from unittest.mock import patch\n"
                        "import nf_doodle_replay as ndr\n"
                        f"with patch.object(ndr, '_find_ffmpeg_binary', return_value={str(fake_ffmpeg)!r}), "
                        "patch.object(ndr, '_supports_videotoolbox', return_value=False):\n"
                        f"    r = ndr.render_doodle_replay_mp4({str(gteg_path)!r}, {str(td_path / 'broken_pipe.mp4')!r}, "
                        "fps=10, max_duration_s=1.0)\n"
                        "    assert r['created'] is False and bool(r['error']), r\n"
                    ),
                ],
                env=ui_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                bp_proc.returncode,
                0,
                f"Early-exit ffmpeg BrokenPipe check failed:\nSTDOUT:\n{bp_proc.stdout}\nSTDERR:\n{bp_proc.stderr}",
            )

            # Pre-existing 9-column alpha_10hz preservation & GameSessionTape index-space isolation
            nine_col_gteg = td_path / "nine_col_alpha.gteg"
            alpha_9 = np.zeros((2, len(gteg_format.LIVE_ALPHA_CSV_COLUMNS)), dtype=np.float64)
            alpha_9[:, 0] = [0.0, 1.0]
            alpha_9[:, 1] = [1.0, 1.0]
            alpha_9[:, 2] = [0.0, 25.0]
            alpha_9[:, 3] = [499.0, 524.0]
            alpha_9[:, 4] = [np.nan, 25.0]
            alpha_9[:, 5] = [2.0, 2.1]
            alpha_9[:, 6:9] = 100.0
            gteg_format.write_gteg(
                nine_col_gteg,
                raw_plain,
                ts_plain,
                [],
                manifest_extra={
                    "source_mode": "synthetic_test",
                    "alpha_10hz_columns": list(gteg_format.LIVE_ALPHA_CSV_COLUMNS),
                },
                alpha_10hz=alpha_9,
            )
            tape_iso = nde.GameSessionTape()
            tape_iso.begin_recording(start_mono_s=1.0)
            tape_iso.record_alpha_estimate(
                nde.AlphaEstimate(
                    estimate_index=0, segment_id=1,
                    window_start_sample_index=0, window_end_sample_index=499,
                    delta_samples_in_segment=None, window_end_mono_s=2.0,
                    po7_uv2=50.0, oz_uv2=60.0, po8_uv2=55.0, composite_uv2=55.0,
                    recorded_sample_index=499, recorded_window_start_sample_index=0,
                )
            )
            # Post-seal viewer-lifetime estimate (recorded_sample_index=None) must NOT mix into recorded tape
            tape_iso.record_alpha_estimate(
                nde.AlphaEstimate(
                    estimate_index=1, segment_id=1,
                    window_start_sample_index=25, window_end_sample_index=524,
                    delta_samples_in_segment=25, window_end_mono_s=2.1,
                    po7_uv2=50.0, oz_uv2=60.0, po8_uv2=55.0, composite_uv2=55.0,
                    recorded_sample_index=None, recorded_window_start_sample_index=None,
                )
            )
            iso_payload = tape_iso.end_recording()
            assert iso_payload["alpha_10hz"] is not None
            self.assertEqual(len(iso_payload["alpha_10hz"]), 1)
            # Enriching nine_col_gteg with empty alpha_10hz preserves its 9-column schema cleanly
            nde.enrich_gteg_with_game_session(nine_col_gteg, {"events": [], "alpha_10hz": None, "game_state": []})
            sess_9 = gteg_format.read_gteg(nine_col_gteg, verify_checksums=True)
            self.assertEqual(sess_9.alpha_10hz_columns, gteg_format.LIVE_ALPHA_CSV_COLUMNS)

            bad_fps = subprocess.run(
                [
                    sys.executable,
                    str(WORKSPACE_DIR / "nf_doodle_replay.py"),
                    "--gteg",
                    str(gteg_path),
                    "--fps",
                    "99",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_fps.returncode, 2)

    # ------------------------------------------------------------------
    # 7. Realistic Unicorn Dry-Cap Signal, Guard Presets & Sensitivity Ordering
    # ------------------------------------------------------------------
    def test_dry_cap_signal_guard_presets_and_sensitivity_ordering(self) -> None:
        fs = 250.0
        duration_s = 21.0
        n_total = int(round(duration_s * fs))
        t = np.arange(n_total, dtype=np.float64) / fs

        # Realistic Unicorn Hybrid Black dry-electrode posterior signal:
        #   50,000 uV DC offset + 1,500 uV 0.15 Hz slow drift + 2,000 uV 60 Hz hum + 20 uV 10 Hz alpha (~200 uV^2)
        dry_sig = (
            50_000.0
            + 1500.0 * np.sin(2.0 * np.pi * 0.15 * t)
            + 2000.0 * np.sin(2.0 * np.pi * 60.0 * t)
            + 20.0 * np.sin(2.0 * np.pi * 10.0 * t)
        )
        eeg = np.zeros((n_total, 8), dtype=np.float32)
        eeg[:, 5:8] = dry_sig[:, None].astype(np.float32)
        tel = np.zeros((n_total, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 6] = 87.0
        tel[:, 7] = np.arange(1, n_total + 1, dtype=np.float32)
        tel[:, 8] = 1.0

        guard = nde.ArtifactAndTiltGuard(fs_hz=fs, guard_mode="dry_cap", channel_mode="oz")
        tracker = nde.PosteriorAlphaTracker(sampling_rate=fs)
        cal = nde.BaselineCalibrator(duration_s=20.0, exclude_s=2.0, fallback_baseline_uv2=15.0)
        cal.start(0.0, channel_mode="oz")

        cal_res: nde.CalibrationResult | None = None
        last_st: nde.ArtifactStatus | None = None
        for s0 in range(0, n_total, 10):
            s1 = min(n_total, s0 + 10)
            mono = s1 / fs
            st = guard.update(eeg[s0:s1], tel[s0:s1], mono)
            self.assertTrue(
                st.signal_ok,
                f"Expected signal_ok=True on realistic dry-cap signal at sample {s0}, got {st}",
            )
            self.assertEqual(st.category, "ok")
            ests = tracker.push_frame(eeg[s0:s1], tel[s0:s1], mono)
            if cal.active:
                _, maybe_res = cal.update(mono, ests, st.signal_ok, guard_category=st.category)
                if maybe_res is not None:
                    cal_res = maybe_res
            last_st = st

        assert last_st is not None
        assert last_st.posterior_ptp_uv is not None
        assert last_st.raw_ptp_uv is not None
        self.assertLess(last_st.posterior_ptp_uv, 100.0)
        self.assertGreater(last_st.raw_ptp_uv, 3500.0)
        self.assertEqual(tracker.dropout_resets, 0)
        self.assertEqual(tracker.valid_sample_count, n_total)
        self.assertTrue(tracker.within_segment_deltas_all_25)

        self.assertIsNotNone(cal_res)
        assert cal_res is not None
        self.assertFalse(cal_res.used_fallback)
        self.assertFalse(cal_res.used_all_valid_fallback)
        self.assertGreaterEqual(cal_res.n_estimates, 175)
        self.assertNotAlmostEqual(cal_res.baseline_median_uv2, 15.0, delta=50.0)
        self.assertAlmostEqual(cal_res.baseline_median_uv2, 200.0, delta=3.0)
        self.assertAlmostEqual(cal_res.target_uv2, 250.0, delta=4.0)

        # Active channel_mode="oz" ignores a >1200 uV 18 Hz artifact isolated to PO7,
        # while channel_mode="posterior_mean" catches it
        n_burst = 50
        t_b = (np.arange(n_burst, dtype=np.float64) + n_total) / fs
        base_b = (
            50_000.0
            + 1500.0 * np.sin(2.0 * np.pi * 0.15 * t_b)
            + 2000.0 * np.sin(2.0 * np.pi * 60.0 * t_b)
            + 20.0 * np.sin(2.0 * np.pi * 10.0 * t_b)
        )
        ac_artifact = 900.0 * np.sin(2.0 * np.pi * 18.0 * t_b)  # ~1800 uV ptp in 1-40 Hz band
        eeg_po7_only = np.zeros((n_burst, 8), dtype=np.float32)
        eeg_po7_only[:, 5] = (base_b + ac_artifact).astype(np.float32)
        eeg_po7_only[:, 6] = base_b.astype(np.float32)
        eeg_po7_only[:, 7] = base_b.astype(np.float32)
        tel_b1 = np.zeros((n_burst, 9), dtype=np.float32)
        tel_b1[:, 2] = 1.0
        tel_b1[:, 6] = 87.0
        tel_b1[:, 7] = np.arange(n_total + 1, n_total + n_burst + 1, dtype=np.float32)
        tel_b1[:, 8] = 1.0

        st_oz_only = guard.update(eeg_po7_only, tel_b1, (n_total + n_burst) / fs)
        self.assertTrue(st_oz_only.signal_ok)
        guard.set_channel_mode("posterior_mean")
        tel_b1_next = tel_b1.copy()
        tel_b1_next[:, 7] += n_burst
        st_post_mean = guard.update(eeg_po7_only, tel_b1_next, (n_total + 2 * n_burst) / fs)
        self.assertFalse(st_post_mean.signal_ok)
        self.assertEqual(st_post_mean.category, "amplitude_artifact")

        # True > 1200 uV 1–40 Hz burst on Oz in channel_mode="oz" trips amplitude_artifact
        guard.set_channel_mode("oz")
        eeg_oz_burst = np.zeros((n_burst, 8), dtype=np.float32)
        eeg_oz_burst[:, 5:8] = (base_b + ac_artifact)[:, None].astype(np.float32)
        tel_b2 = tel_b1_next.copy()
        tel_b2[:, 7] += n_burst
        st_oz_burst = guard.update(eeg_oz_burst, tel_b2, (n_total + 3 * n_burst) / fs)
        self.assertFalse(st_oz_burst.signal_ok)
        self.assertEqual(st_oz_burst.category, "amplitude_artifact")
        assert st_oz_burst.posterior_ptp_uv is not None
        self.assertGreater(st_oz_burst.posterior_ptp_uv, 1200.0)

        # dropout_only ignores massive amplitude & motion spikes while catching validation == 0
        guard.set_guard_mode("dropout_only")
        tel_b3 = tel_b2.copy()
        tel_b3[:, 7] += n_burst
        tel_b3[:, 2] = 2.8  # +1.8 g jerk
        tel_b3[:, 5] = 400.0  # 400 deg/s rotation
        st_do = guard.update(eeg_oz_burst, tel_b3, (n_total + 4 * n_burst) / fs)
        self.assertTrue(st_do.signal_ok)
        self.assertEqual(st_do.category, "ok")

        tel_drop = np.zeros((10, 9), dtype=np.float32)
        tel_drop[:, 2] = 1.0
        tel_drop[:, 7] = np.arange(int(tel_b3[-1, 7]) + 1, int(tel_b3[-1, 7]) + 11, dtype=np.float32)
        tel_drop[:, 8] = 0.0
        st_drop = guard.update(np.zeros((10, 8), dtype=np.float32), tel_drop, (n_total + 4 * n_burst + 10) / fs)
        self.assertFalse(st_drop.signal_ok)
        self.assertEqual(st_drop.category, "dropout")

        # Sensitivity preset ordering: easy > balanced > challenge (boost_u, launch vy, and single-jump apex)
        def _eval_sensitivity(preset: str, alpha_uv2: float = 250.0) -> tuple[float, float, float]:
            eng = nde.DoodleJumpEngine(seed=2026, baseline_uv2=200.0, sensitivity=preset)
            est = nde.AlphaEstimate(
                estimate_index=0,
                segment_id=1,
                window_start_sample_index=0,
                window_end_sample_index=499,
                delta_samples_in_segment=None,
                window_end_mono_s=1.0,
                po7_uv2=alpha_uv2,
                oz_uv2=alpha_uv2,
                po8_uv2=alpha_uv2,
                composite_uv2=alpha_uv2,
            )
            for _ in range(30):
                eng.apply_alpha_estimate(est)
            eng.start_round(seed=2026, mono_s=1.0)
            init_vy = eng.player_vy
            # Keep only the starter platform so we measure pure single-jump apex without secondary bounces
            eng._platforms = [eng._platforms[0]]
            apex = eng.player_y
            for k in range(90):
                eng.step(1.0 / 60.0, key_steer=0.0, mono_s=1.0 + k / 60.0)
                apex = max(apex, eng.player_y)
                if eng.player_vy < 0.0:
                    break
            return eng.boost_u, init_vy, apex

        # At ratio = 250 / 200 = 1.25x baseline:
        #   easy:      (1.25 - 0.80) / 0.50 = 0.90
        #   balanced:  (1.25 - 0.85) / 0.70 = 0.5714
        #   challenge: (1.25 - 0.95) / 0.95 = 0.3158
        b_easy, vy_easy, apex_easy = _eval_sensitivity("easy", 250.0)
        b_bal, vy_bal, apex_bal = _eval_sensitivity("balanced", 250.0)
        b_chal, vy_chal, apex_chal = _eval_sensitivity("challenge", 250.0)
        self.assertGreater(b_easy, b_bal)
        self.assertGreater(b_bal, b_chal)
        self.assertGreater(b_chal, 0.0)
        self.assertGreater(vy_easy, vy_bal)
        self.assertGreater(vy_bal, vy_chal)
        self.assertGreater(apex_easy, apex_bal)
        self.assertGreater(apex_bal, apex_chal)

    # ------------------------------------------------------------------
    # 8. Offscreen Qt Auto-Record, Start-To Hook, Telemetry Log, Combos, Restart & Disconnect Save
    # ------------------------------------------------------------------
    def test_offscreen_qt_auto_record_telemetry_combos_restart_and_disconnect_save(self) -> None:
        probe = r"""
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer

import gteg_format
import view_eeg
from nf_doodle_plugin import DoodleJumpPlugin, _build_restart_argv, parse_args

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    log_dir = td_path / "live_run"

    # 1. Verify CLI parse_args & non-clobbering _build_restart_argv (retry vs simulate)
    cli_args = parse_args([
        "--serial", "UN-2026.08.05",
        "--log-dir", str(log_dir),
        "--guard", "standard",
        "--sensitivity", "easy",
        "--frame-size", "10",
        "--notch", "60",
        "--popout",
    ])
    assert cli_args.auto_record == log_dir / "session.gteg"

    retry_argv = _build_restart_argv("/app/nf_doodle_plugin.py", cli_args, simulate=False, timestamp="20261204_010203")
    assert "--simulate" not in retry_argv
    assert "--serial" in retry_argv and retry_argv[retry_argv.index("--serial") + 1] == "UN-2026.08.05"
    assert "--popout" in retry_argv
    assert retry_argv[retry_argv.index("--guard") + 1] == "standard"
    assert retry_argv[retry_argv.index("--sensitivity") + 1] == "easy"
    retry_rec = Path(retry_argv[retry_argv.index("--auto-record") + 1])
    assert retry_rec == log_dir / "session_retry_20261204_010203.gteg"
    assert retry_rec != cli_args.auto_record

    sim_argv = _build_restart_argv("/app/nf_doodle_plugin.py", cli_args, simulate=True, timestamp="20261204_010203")
    assert "--simulate" in sim_argv
    assert "--serial" not in sim_argv
    sim_rec = Path(sim_argv[sim_argv.index("--auto-record") + 1])
    assert sim_rec == log_dir / "session_sim_20261204_010203.gteg"
    assert sim_rec != cli_args.auto_record and sim_rec != retry_rec

    standalone_args = parse_args(["--auto-record", str(td_path / "custom.gteg")])
    standalone_retry = _build_restart_argv("/app/nf_doodle_plugin.py", standalone_args, simulate=False, timestamp="20261204_010203")
    assert Path(standalone_retry[standalone_retry.index("--auto-record") + 1]) == td_path / "custom_retry_20261204_010203.gteg"

    # 2. Mount DoodleJumpPlugin with log_dir onto simulated ViewerWindow pipeline
    viewer_args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
    app, pipeline = view_eeg.build_pipeline(viewer_args)
    viewer = app.viewer
    buf = viewer.buffer

    # Verify RecordControl.start_to is preferred when exposed on host RecordControl
    probe_plugin = DoodleJumpPlugin()
    probe_plugin.mount(viewer, buf)
    mock_start_to = MagicMock(return_value=True)
    viewer.recording.start_to = mock_start_to
    try:
        custom_dest = td_path / "via_host_hook.gteg"
        assert probe_plugin.start_recording_to(custom_dest, overwrite=True) is True
        mock_start_to.assert_called_once_with(custom_dest, overwrite=True)
        assert buf.recorder.recording is False
    finally:
        delattr(viewer.recording, "start_to")
        probe_plugin.unmount()

    # Now mount real session plugin with log_dir (auto_record_path = log_dir / "session.gteg")
    plugin = DoodleJumpPlugin(log_dir=log_dir, guard_mode="dry_cap", sensitivity="balanced")
    ws = plugin.mount(viewer, buf)
    assert plugin.auto_record_path == log_dir / "session.gteg"
    assert plugin.debug_log_path == log_dir / "debug_telemetry.log"

    # 3. Auto-record waits until a valid (validation == 1.0) frame arrives (ignoring zero-filled underruns)
    ws._on_tick()
    assert buf.recorder.recording is False
    assert plugin._auto_record_triggered is False

    # Zero-filled host underrun (counter==0, validation==0) must NOT trigger --auto-record
    buf.recorder.capture(np.zeros((10, 8), dtype=np.float32), np.zeros((10, 9), dtype=np.float32), time.monotonic())
    ws._on_tick()
    assert buf.recorder.recording is False
    assert plugin._auto_record_triggered is False

    # Push frame 0 -> _on_tick starts auto-record & syncs RecordControl ("Recording")
    t0 = time.monotonic()
    cnt_state = [1]
    def _push_frame(n_rows: int = 10, *, val: float = 1.0, oz_amp: float = 22.0, dt_offset: float = 0.0) -> None:
        c0 = cnt_state[0]
        t_vec = (np.arange(n_rows, dtype=np.float64) + c0) / 250.0
        eeg = np.zeros((n_rows, 8), dtype=np.float32)
        if val == 1.0:
            eeg[:, 5:8] = (50000.0 + oz_amp * np.sin(2.0 * np.pi * 10.0 * t_vec))[:, None].astype(np.float32)
        tel = np.zeros((n_rows, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 6] = 89.0
        tel[:, 7] = np.arange(c0, c0 + n_rows, dtype=np.float32)
        tel[:, 8] = val
        cnt_state[0] = c0 + n_rows
        buf.recorder.capture(eeg, tel, t0 + dt_offset)

    _push_frame(10, val=1.0, dt_offset=0.04)
    ws._on_tick()
    assert plugin._auto_record_triggered is True
    assert buf.recorder.recording is True
    assert viewer.recording.message.text() == "Recording"
    assert viewer.recording.has_input is True
    assert viewer.recording.button.isEnabled() is True

    # 4. Live combo switching: Guard, Boost (sensitivity), and Channel mode
    ws.guard_combo.setCurrentIndex(ws.guard_combo.findData("standard"))
    assert ws.guard.guard_mode == "standard"
    ws.guard_combo.setCurrentIndex(ws.guard_combo.findData("dropout_only"))
    assert ws.guard.guard_mode == "dropout_only"
    ws.guard_combo.setCurrentIndex(ws.guard_combo.findData("dry_cap"))
    assert ws.guard.guard_mode == "dry_cap"

    ws.sensitivity_combo.setCurrentIndex(ws.sensitivity_combo.findData("easy"))
    assert ws.engine.sensitivity == "easy"
    ws.sensitivity_combo.setCurrentIndex(ws.sensitivity_combo.findData("challenge"))
    assert ws.engine.sensitivity == "challenge"
    ws.sensitivity_combo.setCurrentIndex(ws.sensitivity_combo.findData("balanced"))
    assert ws.engine.sensitivity == "balanced"

    ws.alpha_hud.mode_combo.setCurrentIndex(ws.alpha_hud.mode_combo.findData("posterior_mean"))
    assert ws.engine.channel_mode == "posterior_mean"
    assert ws.guard.channel_mode == "posterior_mean"
    ws.alpha_hud.mode_combo.setCurrentIndex(ws.alpha_hud.mode_combo.findData("oz"))
    assert ws.engine.channel_mode == "oz"
    assert ws.guard.channel_mode == "oz"

    # 5. Surface actionable BT headphones warning when dropout_resets >= 3 during warmup
    for burst_i in range(3):
        _push_frame(10, val=1.0, dt_offset=0.08 + burst_i * 0.08)
        _push_frame(5, val=0.0, dt_offset=0.12 + burst_i * 0.08)
    ws._on_tick()
    assert ws.tracker.dropout_resets >= 3
    assert "BT dropout resets" in ws.status_note.text()
    assert "Bluetooth headphones (AirPods)" in ws.status_note.text()
    assert "Bluetooth headphones (AirPods)" in ws.alpha_hud.diag_label.toolTip()

    # 6. Stream 800 clean samples (3.2 s -> 13 alpha estimates), start round, trigger motion pause/resume & [TELEM]
    ws.start_round()
    for f_i in range(80):
        _push_frame(10, val=1.0, oz_amp=25.0, dt_offset=0.50 + (f_i + 1) * 0.04)
        if f_i % 5 == 0:
            ws._on_tick()
    # Brief motion jerk (validation==1 so alpha segment stays unbroken) -> ARTIFACT_PAUSE -> ARTIFACT_RESUME
    c_m = cnt_state[0]
    eeg_m = np.full((10, 8), 50000.0, dtype=np.float32)
    tel_m = np.zeros((10, 9), dtype=np.float32)
    tel_m[:, 2] = 2.0  # +1.0 g jerk > 0.45 g
    tel_m[:, 6] = 89.0
    tel_m[:, 7] = np.arange(c_m, c_m + 10, dtype=np.float32)
    tel_m[:, 8] = 1.0
    cnt_state[0] = c_m + 10
    buf.recorder.capture(eeg_m, tel_m, t0 + 4.00)
    ws._on_tick()
    _push_frame(15, val=1.0, oz_amp=25.0, dt_offset=4.40)
    ws._last_telemetry_log_mono_s -= 2.0
    ws._on_tick()
    assert ws.tracker.estimate_count == 14
    assert ws.tracker.within_segment_deltas_all_25 is True

    # 7. Simulate Bluetooth loss via on_connection_failed -> verify enriched session.gteg BEFORE settled!
    settled_checks = []
    loop = QEventLoop()
    session_gteg = log_dir / "session.gteg"

    def _on_settled(ok: bool) -> None:
        sess = gteg_format.read_gteg(session_gteg, verify_checksums=True)
        settled_checks.append((
            ok,
            len(sess.raw_eeg),
            sess.alpha_10hz is not None and len(sess.alpha_10hz) == 14,
            len(sess.game_state or []) >= 2,
            sess.manifest.get("game", {}).get("guard_mode") == "dry_cap",
            sess.manifest.get("game", {}).get("sensitivity") == "balanced",
        ))
        loop.quit()

    viewer.recording.settled.connect(_on_settled)
    plugin.on_connection_failed("Amplifier stopped delivering data")
    QTimer.singleShot(10000, loop.quit)
    loop.exec()

    assert len(settled_checks) == 1, f"Expected settled once on BT failure, got {settled_checks}"
    assert all(settled_checks[0]), f"Settled verification tuple had False entry: {settled_checks[0]}"
    assert plugin.last_enriched_gteg == session_gteg

    # Second on_connection_failed after recording already settled must be a safe no-op
    plugin.on_connection_failed("Duplicate disconnect notification")

    # Verify debug_telemetry.log has [EVENT] & [TELEM] entries (including ARTIFACT_PAUSE/RESUME & nonzero RECORD_SAVED counts)
    plugin.unmount()
    log_text = (log_dir / "debug_telemetry.log").read_text(encoding="utf-8")
    for required_token in (
        "[EVENT] SESSION_INIT",
        "[EVENT] AUTO_RECORD_START",
        "[EVENT] RECORD_START",
        "[EVENT] GUARD_MODE_CHANGE",
        "[EVENT] SENSITIVITY_CHANGE",
        "[EVENT] CHANNEL_MODE_CHANGE",
        "[EVENT] ROUND_START",
        "[EVENT] ARTIFACT_PAUSE",
        "[EVENT] ARTIFACT_RESUME",
        "[EVENT] BT_ERROR",
        "[EVENT] RECORD_SAVED",
        "alpha_n=14",
        "[EVENT] RECORD_SETTLED",
        "[TELEM] rx_samples=",
        "dropout_resets=",
        "rec_samples=",
    ):
        assert required_token in log_text, f"Missing {required_token!r} in debug_telemetry.log:\n{log_text}"
    assert "alpha_n=0 states=0" not in log_text, f"Expected nonzero RECORD_SAVED counts:\n{log_text}"
    print("OFFSCREEN_AUTO_RECORD_AND_DISCONNECT_OK")
"""
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONPATH"] = os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR)))
        proc = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Offscreen auto-record/disconnect test failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("OFFSCREEN_AUTO_RECORD_AND_DISCONNECT_OK", proc.stdout)

    # ------------------------------------------------------------------
    # 9. Frame-size independence & full 2-second window_clean calibration gate
    # ------------------------------------------------------------------
    def test_guard_frame_size_independence_and_full_2s_window_clean_calibration_gate(self) -> None:
        fs = 250.0
        n_total = 1000
        t = np.arange(n_total, dtype=np.float64) / fs
        base = 50_000.0 + 20.0 * np.sin(2.0 * np.pi * 10.0 * t)
        eeg = np.zeros((n_total, 8), dtype=np.float32)
        eeg[:, 5:8] = base[:, None].astype(np.float32)
        # Inject an internal 1-40 Hz AC burst at samples 700..750 (leaving 250 clean tail samples
        # so burst exits the 250-sample AC ring right near sample 990 -> still inside 0.25 s holdoff at 999!)
        eeg[700:750, 6] += (1000.0 * np.sin(2.0 * np.pi * 16.0 * t[700:750])).astype(np.float32)
        tel = np.zeros((n_total, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 6] = 90.0
        tel[:, 7] = np.arange(1, n_total + 1, dtype=np.float32)
        tel[:, 8] = 1.0

        g_bulk = nde.ArtifactAndTiltGuard(fs_hz=fs, guard_mode="dry_cap", channel_mode="oz", holdoff_s=0.25)
        st_bulk = g_bulk.update(eeg, tel, mono_s=n_total / fs)
        clean_bulk = g_bulk.last_sample_clean.copy()

        g_chunk = nde.ArtifactAndTiltGuard(fs_hz=fs, guard_mode="dry_cap", channel_mode="oz", holdoff_s=0.25)
        chunk_clean_parts = []
        st_chunk = None
        for s0 in range(0, n_total, 10):
            st_chunk = g_chunk.update(eeg[s0 : s0 + 10], tel[s0 : s0 + 10], mono_s=(s0 + 10) / fs)
            chunk_clean_parts.append(g_chunk.last_sample_clean.copy())
        assert st_chunk is not None
        clean_chunk = np.concatenate(chunk_clean_parts)

        self.assertEqual(st_bulk.signal_ok, st_chunk.signal_ok)
        self.assertEqual(st_bulk.category, st_chunk.category)
        self.assertEqual(g_bulk.in_hold, g_chunk.in_hold)
        self.assertFalse(st_bulk.signal_ok, "Internal burst at 700..750 must keep guard in holdoff at sample 999")
        self.assertAlmostEqual(st_bulk.posterior_ptp_uv or 0.0, st_chunk.posterior_ptp_uv or 0.0, places=4)
        self.assertAlmostEqual(st_bulk.raw_ptp_uv or 0.0, st_chunk.raw_ptp_uv or 0.0, places=4)
        self.assertTrue(np.array_equal(clean_bulk, clean_chunk))

        # Full 2-second window_clean gating on a rail clip at sample 100 followed by 700 clean samples:
        # Holdoff expires by sample ~170, yet every 500-sample estimate spanning sample 100 MUST have window_clean=False!
        n_clip = 1150
        t_c = np.arange(n_clip, dtype=np.float64) / fs
        eeg_c = np.zeros((n_clip, 8), dtype=np.float32)
        eeg_c[:, 5:8] = (20.0 * np.sin(2.0 * np.pi * 10.0 * t_c))[:, None].astype(np.float32)
        eeg_c[100:105, 6] = 750_000.0  # ADC rail clip
        tel_c = np.zeros((n_clip, 9), dtype=np.float32)
        tel_c[:, 2] = 1.0
        tel_c[:, 6] = 90.0
        tel_c[:, 7] = np.arange(1, n_clip + 1, dtype=np.float32)
        tel_c[:, 8] = 1.0

        guard_c = nde.ArtifactAndTiltGuard(fs_hz=fs, guard_mode="dry_cap", channel_mode="oz", holdoff_s=0.25)
        tracker_c = nde.PosteriorAlphaTracker(sampling_rate=fs, channel_mode="oz")
        cal_c = nde.BaselineCalibrator(duration_s=10.0, exclude_s=0.0)
        cal_c.start(0.0, channel_mode="oz")

        emitted_c: list[nde.AlphaEstimate] = []
        for s0 in range(0, n_clip, 10):
            s1 = min(n_clip, s0 + 10)
            st_now = guard_c.update(eeg_c[s0:s1], tel_c[s0:s1], mono_s=s1 / fs)
            ests = tracker_c.push_frame(
                eeg_c[s0:s1], tel_c[s0:s1], arrival_mono_s=s1 / fs, sample_clean=guard_c.last_sample_clean
            )
            emitted_c.extend(ests)
            if not guard_c.in_hold:
                cal_c.update(s1 / fs, [e for e in ests if e.window_clean], st_now.signal_ok, guard_category=st_now.category)

        # Any estimate whose [start..end] overlaps [100..104] MUST have window_clean=False
        overlapping = [e for e in emitted_c if e.window_start_sample_index <= 104 and e.window_end_sample_index >= 100]
        self.assertGreater(len(overlapping), 0)
        self.assertTrue(all(not e.window_clean for e in overlapping))
        # Later estimates completely past sample 104 (+ holdoff) become window_clean=True
        post_clean = [e for e in emitted_c if e.window_start_sample_index >= 200]
        self.assertGreater(len(post_clean), 0)
        self.assertTrue(all(e.window_clean for e in post_clean))
        cal_res = cal_c.finish_early(n_clip / fs)
        assert cal_res is not None
        self.assertFalse(cal_res.used_fallback)
        self.assertAlmostEqual(cal_res.baseline_median_uv2, 200.0, delta=4.0)

    # ------------------------------------------------------------------
    # 10. Signal-mode calibration isolation & per-channel finiteness
    # ------------------------------------------------------------------
    def test_signal_mode_calibration_isolation_and_per_channel_finiteness(self) -> None:
        eng = nde.DoodleJumpEngine(seed=42, channel_mode="oz")
        oz_cal = nde.CalibrationResult(
            channel_mode="oz", duration_s=20.0, exclude_s=2.0, n_estimates=100,
            baseline_median_uv2=40.0, baseline_iqr_uv2=8.0, target_uv2=50.0,
            po7_median_uv2=30.0, oz_median_uv2=40.0, po8_median_uv2=35.0,
            used_fallback=False, started_mono_s=1.0, finished_mono_s=21.0,
        )
        eng.set_calibration(oz_cal)
        self.assertEqual(eng.baseline_uv2, 40.0)
        self.assertIs(eng.calibration, oz_cal)

        # Switching to posterior_mean MUST NOT reuse Oz's 40 uV^2 baseline
        eng.set_channel_mode("posterior_mean")
        self.assertEqual(eng.baseline_uv2, nde.DEFAULT_BASELINE_UV2)
        self.assertIsNone(eng.calibration)
        self.assertEqual(eng.boost_u, 0.0)

        pm_cal = nde.CalibrationResult(
            channel_mode="posterior_mean", duration_s=20.0, exclude_s=2.0, n_estimates=100,
            baseline_median_uv2=25.0, baseline_iqr_uv2=4.0, target_uv2=31.25,
            po7_median_uv2=24.0, oz_median_uv2=26.0, po8_median_uv2=25.0,
            used_fallback=False, started_mono_s=30.0, finished_mono_s=50.0,
        )
        eng.set_calibration(pm_cal)
        self.assertEqual(eng.baseline_uv2, 25.0)
        eng.set_channel_mode("oz")
        self.assertEqual(eng.baseline_uv2, 40.0)
        self.assertIs(eng.calibration, oz_cal)
        eng.set_channel_mode("posterior_mean")
        self.assertEqual(eng.baseline_uv2, 25.0)
        self.assertIs(eng.calibration, pm_cal)

        # Isolated NaN on PO7 MUST NOT reset/suppress Oz estimates or bump bt_reset_count
        fs = 250.0
        n = 600
        t = np.arange(n, dtype=np.float64) / fs
        eeg = np.zeros((n, 8), dtype=np.float32)
        eeg[:, 5] = (10.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        eeg[:, 6] = (20.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        eeg[:, 7] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        eeg[120, 5] = np.nan  # isolated PO7 NaN
        tel = np.zeros((n, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 7] = np.arange(1, n + 1, dtype=np.float32)
        tel[:, 8] = 1.0

        tracker = nde.PosteriorAlphaTracker(sampling_rate=fs, channel_mode="oz")
        ests = tracker.push_frame(eeg, tel, arrival_mono_s=10.0)
        self.assertEqual(len(ests), 5)  # 499, 524, 549, 574, 599
        self.assertEqual(tracker.bt_reset_count, 0)
        self.assertEqual(tracker.channel_nan_drops, 1)
        for est in ests:
            self.assertFalse(est.po7_valid)
            self.assertTrue(est.oz_valid)
            self.assertTrue(est.po8_valid)
            self.assertTrue(math.isnan(est.po7_uv2))
            self.assertTrue(math.isnan(est.composite_uv2))
            self.assertAlmostEqual(est.oz_uv2, 200.0, delta=2.0)
            self.assertTrue(est.window_clean)

        # A real transport dropout clears latest_estimate=None and bumps segment_id & bt_reset_count
        prev_seg = tracker.segment_id
        tel_drop = np.zeros((10, 9), dtype=np.float32)
        tel_drop[:, 7] = np.arange(n + 1, n + 11, dtype=np.float32)
        tel_drop[:, 8] = 0.0
        tracker.push_frame(np.zeros((10, 8), dtype=np.float32), tel_drop, arrival_mono_s=10.04)
        self.assertIsNone(tracker.latest_estimate)
        self.assertEqual(tracker.segment_id, prev_seg + 1)
        self.assertEqual(tracker.bt_reset_count, 1)

    # ------------------------------------------------------------------
    # 11. Half-open bands, contiguous line-noise, monotonic timestamps & pre-recording exclusion
    # ------------------------------------------------------------------
    def test_channel_dsp_half_open_bands_contiguous_line_noise_and_monotonic_timestamps(self) -> None:
        import eeg_channel_dsp as cdsp

        fs = 250.0
        n = 500
        t = np.arange(n, dtype=np.float64) / fs
        # Pure 13.0 Hz sine on boundary between mu [8, 13) and beta [13, 30):
        # Hann window puts 1/6 power at 12.5 Hz sidelobe, 4/6 at 13.0 Hz main bin, 1/6 at 13.5 Hz.
        # Half-open [8, 13) + [13, 30) puts the 13.0 Hz bin strictly in beta (zero double-counting!).
        sig_13 = 10.0 * np.sin(2.0 * np.pi * 13.0 * t)
        p_mu = cdsp.band_power_uv2(sig_13, fs, fmin_hz=8.0, fmax_hz=13.0)
        p_beta = cdsp.band_power_uv2(sig_13, fs, fmin_hz=13.0, fmax_hz=30.0)
        p_combined = cdsp.band_power_uv2(sig_13, fs, fmin_hz=8.0, fmax_hz=30.0)
        self.assertAlmostEqual(p_mu, 50.0 / 6.0, delta=0.2)
        self.assertAlmostEqual(p_beta, 50.0 * 5.0 / 6.0, delta=0.5)
        self.assertGreater(p_beta, 4.0 * p_mu)
        self.assertAlmostEqual(p_mu + p_beta, p_combined, places=9)
        self.assertAlmostEqual(p_combined, 50.0, delta=0.5)

        # MultiChannelBandTracker uses the exact same half-open bounds (zero double-counting at 13.0 Hz)
        eeg_13 = np.zeros((n, 8), dtype=np.float32)
        eeg_13[:, 1] = sig_13.astype(np.float32)
        tel_13 = np.zeros((n, 9), dtype=np.float32)
        tel_13[:, 7] = np.arange(1, n + 1, dtype=np.float32)
        tel_13[:, 8] = 1.0
        mt_13 = cdsp.MultiChannelBandTracker(
            channels=("C3",),
            bands={"mu": (8.0, 13.0), "beta": (13.0, 30.0), "mu_beta": (8.0, 30.0)},
        )
        mt_ests = mt_13.push_frame(eeg_13, tel_13, 10.0)
        self.assertEqual(len(mt_ests), 1)
        self.assertAlmostEqual(
            mt_ests[0].band_means["mu"] + mt_ests[0].band_means["beta"],
            mt_ests[0].band_means["mu_beta"],
            places=9,
        )

        # Nyquist bin (125.0 Hz) IS included when fmax == fs / 2
        nyq_sig = 10.0 * np.cos(np.pi * np.arange(n, dtype=np.float64))
        self.assertGreater(cdsp.band_power_uv2(nyq_sig, fs, fmin_hz=100.0, fmax_hz=125.0), 10.0)

        # Contiguous-segment line-noise estimator: 60 Hz hum split by dropout + counter jump
        n_q = 520
        t_q = np.arange(n_q, dtype=np.float64) / fs
        eeg_q = np.zeros((n_q, 8), dtype=np.float64)
        eeg_q[:, 0] = 50.0 * np.sin(2.0 * np.pi * 60.0 * t_q)
        # Shift phase intentionally after counter jump at sample 260 (simulating 13 dropped samples)
        eeg_q[260:, 0] = 50.0 * np.sin(2.0 * np.pi * 60.0 * ((np.arange(260, n_q) + 13) / fs))
        tel_q = np.zeros((n_q, 9), dtype=np.float64)
        tel_q[:260, 7] = np.arange(1, 261, dtype=np.float64)
        tel_q[260:, 7] = np.arange(274, 274 + (n_q - 260), dtype=np.float64)
        tel_q[:, 8] = 1.0
        tel_q[255:260, 8] = 0.0  # 5 invalid rows
        m_q = cdsp.evaluate_channel_quality(eeg_q, tel_q, sampling_rate=fs, line_hz=60.0)
        self.assertGreater(m_q[0].line_noise_ratio, 0.90)
        self.assertEqual(m_q[0].status, "bad")

        # Heavily fragmented counter jumps (< 32 contiguous samples) -> NaN line_noise_ratio & non-"good"
        tel_frag = np.zeros((200, 9), dtype=np.float64)
        tel_frag[:, 8] = 1.0
        tel_frag[:, 7] = np.arange(200, dtype=np.float64) + (np.arange(200) // 20) * 10.0
        eeg_frag = np.zeros((200, 8), dtype=np.float64)
        eeg_frag[:, 0] = 12.0 * np.sin(2.0 * np.pi * 10.0 * (np.arange(200) / fs))
        m_frag = cdsp.evaluate_channel_quality(eeg_frag, tel_frag, sampling_rate=fs, line_hz=60.0)
        self.assertTrue(math.isnan(m_frag[0].line_noise_ratio))
        self.assertNotEqual(m_frag[0].status, "good")

        # Monotonic segment-anchored timestamps even when buffered burst arrival times jitter backwards
        eeg_m = np.zeros((600, 8), dtype=np.float32)
        eeg_m[:, 1] = (14.0 * np.sin(2.0 * np.pi * 10.0 * (np.arange(600) / fs))).astype(np.float32)
        eeg_m[:, 5:8] = eeg_m[:, 1:2]
        tel_m = np.zeros((600, 9), dtype=np.float32)
        tel_m[:, 2] = 1.0
        tel_m[:, 7] = np.arange(1, 601, dtype=np.float32)
        tel_m[:, 8] = 1.0

        p_tr = nde.PosteriorAlphaTracker(sampling_rate=fs)
        b_tr = cdsp.MultiChannelBandTracker(channels=("C3",), bands={"mu": (8.0, 13.0), "beta": (13.0, 30.0)})
        p_ests, b_ests = [], []
        # Deliver frames in bursts with identical / backwards arrival timestamps
        for k, s0 in enumerate(range(0, 600, 25)):
            burst_arr = 50.0 + (0.04 if k < 10 else 0.01)  # backwards arrival on burst!
            p_ests.extend(p_tr.push_frame(eeg_m[s0 : s0 + 25], tel_m[s0 : s0 + 25], burst_arr))
            b_ests.extend(b_tr.push_frame(eeg_m[s0 : s0 + 25], tel_m[s0 : s0 + 25], burst_arr))
        self.assertEqual(len(p_ests), 5)
        self.assertEqual(len(b_ests), 5)
        for prev_e, cur_e in zip(p_ests, p_ests[1:]):
            self.assertAlmostEqual(cur_e.timestamp_s - prev_e.timestamp_s, 0.1, places=9)
            self.assertIsNotNone(cur_e.frame_arrival_mono_s)
        for prev_b, cur_b in zip(b_ests, b_ests[1:]):
            self.assertAlmostEqual(cur_b.timestamp_s - prev_b.timestamp_s, 0.1, places=9)
            self.assertIsNotNone(cur_b.frame_arrival_mono_s)

        # Pre-recording window exclusion: 600 pre-recording samples + 700 recorded samples ->
        # every archived alpha_10hz row has window_start >= 0 and matches raw_eeg.npy!
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rec_path = td_path / "pre_rec_excl.gteg"
            rec = RawRecorder(sample_rate=fs)
            tr_rec = nde.PosteriorAlphaTracker(sampling_rate=fs)
            tape = nde.GameSessionTape()
            n_pre, n_rec = 600, 700
            t_all = np.arange(n_pre + n_rec, dtype=np.float64) / fs
            eeg_all = np.zeros((n_pre + n_rec, 8), dtype=np.float32)
            eeg_all[:, 5:8] = (20.0 * np.sin(2.0 * np.pi * 10.0 * t_all))[:, None].astype(np.float32)
            tel_all = np.zeros((n_pre + n_rec, 9), dtype=np.float32)
            tel_all[:, 2] = 1.0
            tel_all[:, 7] = np.arange(1, n_pre + n_rec + 1, dtype=np.float32)
            tel_all[:, 8] = 1.0
            # Pre-recording frames
            for s0 in range(0, n_pre, 10):
                tr_rec.push_frame(eeg_all[s0 : s0 + 10], tel_all[s0 : s0 + 10], 100.0 + (s0 + 10) / fs)
            # Start recording at sample 600
            rec.start(rec_path, simulated=True, overwrite=True)
            tape.begin_recording(start_mono_s=100.0 + n_pre / fs)
            for s0 in range(0, n_rec, 10):
                arr_t = 100.0 + (n_pre + s0 + 10) / fs
                e_b, t_b = eeg_all[n_pre + s0 : n_pre + s0 + 10], tel_all[n_pre + s0 : n_pre + s0 + 10]
                rec_idx = rec.capture(e_b, t_b, arr_t)
                for est in tr_rec.push_frame(e_b, t_b, arr_t, recorded_sample_index=rec_idx):
                    tape.record_alpha_estimate(est)
            rec.stop(overwrite=True)
            payload = tape.end_recording()
            nde.enrich_gteg_with_game_session(rec_path, payload)
            sess = gteg_format.read_gteg(rec_path, verify_checksums=True)
            assert sess.alpha_10hz is not None
            self.assertGreater(len(sess.alpha_10hz), 0)
            for row in sess.alpha_10hz:
                ws_i, we_i = int(row[1]), int(row[2])
                self.assertGreaterEqual(ws_i, 0)
                self.assertGreaterEqual(we_i, 499)
                self.assertEqual(we_i - ws_i, 499)
                repro_oz = nde.alpha_power_uv2(sess.raw_eeg[ws_i : we_i + 1, 6], fs)
                self.assertAlmostEqual(float(row[6]), repro_oz, delta=1e-6)

    # ------------------------------------------------------------------
    # 12. Archive timeline warm-up at t=0, timestamp-based seek across gaps & real 1-40 Hz AC ptp
    # ------------------------------------------------------------------
    def test_archive_timeline_warmup_timestamp_gap_seek_and_real_bandpass_ac_ptp(self) -> None:
        from plugins.doodle_jump.archive_timeline import _ArchiveTimeline

        fs = 250.0
        n = 750
        t = np.arange(n, dtype=np.float64) / fs
        raw = np.zeros((n, 17), dtype=np.float32)
        # Dry-cap 50 mV DC + 2000 uV 60 Hz hum + 20 uV 10 Hz alpha
        dry = 50_000.0 + 2000.0 * np.sin(2.0 * np.pi * 60.0 * t) + 20.0 * np.sin(2.0 * np.pi * 10.0 * t)
        raw[:, 5:8] = dry[:, None].astype(np.float32)
        raw[:, 10] = 1.0
        raw[:, 15] = np.arange(1, n + 1, dtype=np.float32)
        raw[:, 16] = 1.0
        # Inject a 10-second timestamp gap between sample 249 and sample 250!
        ts_monos = 1000.0 + t.copy()
        ts_monos[250:] += 10.0
        ts = np.column_stack((np.arange(n, dtype=np.float64) // 10, ts_monos))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gap_and_hum.gteg"
            gteg_format.write_gteg(
                p, raw, ts, [],
                manifest_extra={"start_mono_s": 1000.0, "sample_rate_hz": fs, "source_mode": "synthetic_test"},
            )
            sess = gteg_format.read_gteg(p, verify_checksums=True)
            tl = _ArchiveTimeline(sess)

            # At t=0.0 s (before first estimate at ~12 s), MUST return explicit warm-up (0% boost, oz=None)
            st0 = tl.state_at(0.0)
            self.assertTrue(st0["warming_up"])
            self.assertEqual(st0["boost_u"], 0.0)
            self.assertIsNone(st0["oz_uv2"])
            self.assertIn("Warming up", st0["status_text"])

            # At t=5.0 s (inside the 10-second gap between sample 249 and 250!), sample_index MUST be 250 (NOT 1250!)
            st_gap = tl.state_at(5.0)
            self.assertEqual(st_gap["sample_index"], 250)

            # At t=12.5 s (well after 60 Hz hum + 10 Hz alpha), real 1-40 Hz + 60 Hz notch AC ptp MUST reject 60 Hz hum!
            st_late = tl.state_at(12.5)
            self.assertIsNotNone(st_late["ac_ptp_uv"])
            self.assertIsNotNone(st_late["raw_ptp_uv"])
            self.assertLess(st_late["ac_ptp_uv"], 100.0)
            self.assertGreater(st_late["raw_ptp_uv"], 3500.0)
            self.assertEqual(st_late["ac_ptp_source"], "bandpass_1_40hz")

    # ------------------------------------------------------------------
    # 13. Offscreen Qt: late mount, unload preservation + zero workspace leak,
    #     no-clobber auto-record, replay guard, shared host clock, and HUD fit at 936/973 px
    # ------------------------------------------------------------------
    def test_offscreen_doodle_late_mount_unload_no_clobber_replay_clock_and_hud_fit(self) -> None:
        probe = r"""
import gc
import tempfile
import time
import weakref
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QSettings, QTimer
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QApplication, QFileDialog

import gteg_format
import view_eeg
from plugins.doodle_jump import DoodleJumpPlugin, REPLAY_BADGE_TEXT

def _push_frames(buf, start_cnt, n_frames, t_base):
    for f_i in range(n_frames):
        c0 = start_cnt + f_i * 10
        t_v = (np.arange(10, dtype=np.float64) + c0) / 250.0
        eeg = np.zeros((10, 8), dtype=np.float32)
        eeg[:, 5:8] = (24.0 * np.sin(2.0 * np.pi * 10.0 * t_v))[:, None].astype(np.float32)
        tel = np.zeros((10, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 6] = 90.0
        tel[:, 7] = np.arange(c0, c0 + 10, dtype=np.float32)
        tel[:, 8] = 1.0
        buf.recorder.capture(eeg, tel, t_base + (f_i + 1) * 0.04)

def _finish_and_wait(viewer):
    res = []
    loop = QEventLoop()
    def _done(ok):
        res.append(bool(ok))
        loop.quit()
    viewer.recording.settled.connect(_done)
    viewer.recording.finish()
    QTimer.singleShot(10000, loop.quit)
    loop.exec()
    viewer.recording.settled.disconnect(_done)
    assert res == [True], f"Save failed: {res}"

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
    with patch("eeg_window.QSettings", return_value=prefs):
        args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
        app, _pipeline = view_eeg.build_pipeline(args)
        viewer = app.viewer
        buf = viewer.buffer
        viewer.timer.stop()

        # 1. Late mount while host recording is ALREADY active -> preserves game events, states, alpha_10hz!
        late_gteg = td_path / "late_mount.gteg"
        assert viewer.recording.start_to(late_gteg, overwrite=True)
        t0 = time.monotonic()
        _push_frames(buf, 1, 25, t0)  # 250 samples BEFORE mounting Doodle

        p_late = DoodleJumpPlugin()
        ws_late = p_late.mount(viewer, buf)
        ws_late._tick_timer.stop()
        assert ws_late.tape.recording is True, "Late-mounted Doodle must attach to active recording immediately"
        # Replay button & load_replay_gteg MUST be blocked while recording is active!
        assert ws_late.replay_button.isEnabled() is False
        try:
            ws_late.load_replay_gteg(late_gteg)
            raise AssertionError("Expected RuntimeError when loading replay during active recording")
        except RuntimeError:
            pass
        with patch.object(QFileDialog, "getOpenFileName", side_effect=AssertionError("Dialog must not open while recording")):
            ws_late._open_replay_dialog()

        ws_late.start_round()
        _push_frames(buf, 251, 60, t0 + 1.0)  # 600 more samples -> 850 total recorded
        ws_late._on_tick()

        # 2. Unload Doodle WHILE recording is STILL active -> immutable payload preserves game timeline
        #    AND detached Qt workspace is immediately disposed (no leak)!
        ws_ref = weakref.ref(ws_late)
        del ws_late
        p_late.unmount()
        assert p_late.workspace is None
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QApplication.processEvents()
        gc.collect()
        assert ws_ref() is None, "Detached DoodleJumpWorkspace Qt widget leaked after unmount!"

        _finish_and_wait(viewer)
        sess_late = gteg_format.read_gteg(late_gteg, verify_checksums=True)
        assert len(sess_late.raw_eeg) == 850
        assert "game" in sess_late.manifest
        assert len(sess_late.events) >= 2
        assert len(sess_late.game_state or []) >= 2
        assert sess_late.alpha_10hz is not None and len(sess_late.alpha_10hz) > 0
        assert all(int(r[1]) >= 0 and int(r[2]) >= 499 for r in sess_late.alpha_10hz)

        # 3. No-clobber standalone auto-record (default overwrite=False)
        log_dir = td_path / "noclover_logs"
        log_dir.mkdir()
        existing = log_dir / "session.gteg"
        existing.write_bytes(b"SENTINEL_DO_NOT_CLOBBER")
        p_nc = DoodleJumpPlugin(log_dir=log_dir)
        assert p_nc.auto_record_path == log_dir / "session_001.gteg"
        ws_nc = p_nc.mount(viewer, buf)
        ws_nc._tick_timer.stop()
        _push_frames(buf, 1, 2, time.monotonic())
        ws_nc._on_tick()
        assert buf.recorder.recording is True
        _push_frames(buf, 21, 5, time.monotonic() + 0.1)
        _finish_and_wait(viewer)
        assert existing.read_bytes() == b"SENTINEL_DO_NOT_CLOBBER"
        assert (log_dir / "session_001.gteg").is_file()
        p_nc.unmount()

        # 4. Shared host replay clock & HUD fit at 936 px / 973 px
        p_rep = DoodleJumpPlugin()
        ws_rep = p_rep.mount(viewer, buf)
        ws_rep._tick_timer.stop()
        assert viewer.gteg_importer.import_file(late_gteg)
        viewer.gteg_importer.timer.stop()
        assert ws_rep.replay_mode is True
        assert ws_rep._host_replay.bound is True
        # Tick must NOT advance an independent clock while host-bound
        t_before = ws_rep._replay_time_s
        ws_rep._last_tick_mono_s = time.monotonic() - 0.05
        ws_rep._on_tick()
        assert ws_rep._replay_time_s == t_before
        # Host pause/resume syncs via replayPauseChanged
        viewer.freeze.setChecked(True)
        QApplication.processEvents()
        assert ws_rep._replay_playing is False
        assert ws_rep.replay_play_btn.text() == "Play"
        viewer.freeze.setChecked(False)
        QApplication.processEvents()
        assert ws_rep._replay_playing is True
        assert ws_rep.replay_play_btn.text() == "Pause"
        # Host EOF wraparound drives replayLoopReset + replayPositionChanged
        viewer.gteg_importer._on_replay_tick(now=viewer.gteg_importer._transport_anchor_s + 0.042)
        QApplication.processEvents()
        assert ws_rep._replay_time_s < 0.5

        # HUD fit & pairwise non-overlap check at 936 px and 973 px across ALL 4 visible labels
        from PySide6.QtCore import QPoint, QRect

        viewer.pages.setCurrentWidget(ws_rep)
        viewer.window_handle.show()
        for win_w in (936, 973):
            viewer.window_handle.resize(win_w, 720)
            QApplication.processEvents()
            ws_rep.canvas.set_snapshot(
                {"state": "playing", "score": 12345, "best_score": 54321, "boost_u": 1.0, "aura_level": 1.0, "platforms": []},
            )
            QApplication.processEvents()
            hud = ws_rep.canvas.top_hud
            hud_bounds = QRect(0, 0, hud.width(), hud.height())
            hud_labels = (
                ("score", ws_rep.canvas.score_label),
                ("best", ws_rep.canvas.best_label),
                ("boost", ws_rep.canvas.boost_label),
                ("replay", ws_rep.canvas.replay_badge),
            )
            mapped_rects = []
            for name, lbl in hud_labels:
                fm = QFontMetrics(lbl.font())
                assert lbl.isVisible(), f"{name} label hidden at {win_w}px"
                assert lbl.width() >= fm.horizontalAdvance(lbl.text()), f"{name}={lbl.text()!r} clipped at {win_w}px: w={lbl.width()} < {fm.horizontalAdvance(lbl.text())}"
                top_left = lbl.mapTo(hud, QPoint(0, 0))
                rect = QRect(top_left, lbl.size())
                assert hud_bounds.contains(rect), f"{name} rect {rect} overflows top_hud {hud_bounds} at {win_w}px"
                mapped_rects.append((name, rect))
            for i in range(len(mapped_rects)):
                for j in range(i + 1, len(mapped_rects)):
                    n_a, r_a = mapped_rects[i]
                    n_b, r_b = mapped_rects[j]
                    assert not r_a.intersects(r_b), f"HUD labels {n_a} ({r_a}) and {n_b} ({r_b}) overlap at {win_w}px"

        ws_rep.exit_replay_mode()
        assert not viewer.gteg_importer.is_active

        # 5. Standalone replay real-time pacing (NO 0.25 s cap speedup on sparse 2.0 s state spacing)
        sparse_gteg = td_path / "sparse_states.gteg"
        raw_sp = np.zeros((1000, 17), dtype=np.float32)
        raw_sp[:, 10] = 1.0
        raw_sp[:, 15] = np.arange(1, 1001, dtype=np.float32)
        raw_sp[:, 16] = 1.0
        ts_sp = np.column_stack((np.arange(1000) // 10, 500.0 + np.arange(1000) / 250.0))
        gteg_format.write_gteg(
            sparse_gteg, raw_sp, ts_sp, [],
            manifest_extra={"start_mono_s": 500.0, "sample_rate_hz": 250.0},
            game_state=[
                {"mono_s": 500.0, "state": "playing", "score": 0, "best_score": 0, "boost_u": 0.0, "platforms": []},
                {"mono_s": 502.5, "state": "playing", "score": 100, "best_score": 100, "boost_u": 0.5, "platforms": []},
            ],
        )
        ws_rep.load_replay_gteg(sparse_gteg)
        assert not ws_rep._host_replay.bound
        # Advance 10 ticks of 0.05 s = 0.50 s real time -> MUST stay at state 0 (0.50 s < 2.5 s!), NOT jump to state 1!
        for _ in range(10):
            ws_rep._last_tick_mono_s = time.monotonic() - 0.05
            ws_rep._on_tick()
        assert 0.45 <= ws_rep._replay_time_s <= 0.55, f"Expected ~0.5s real-time pacing, got {ws_rep._replay_time_s}"
        assert ws_rep._replay_index == 0
        ws_rep.exit_replay_mode()

        p_rep.unmount()
        viewer.window_handle.close()
        viewer.window_handle.deleteLater()
        QApplication.processEvents()
print("OFFSCREEN_DOODLE_AUDIT_REGRESSIONS_OK")
"""
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONPATH"] = os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR)))
        proc = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Offscreen Doodle audit regression test failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("OFFSCREEN_DOODLE_AUDIT_REGRESSIONS_OK", proc.stdout)

    # ------------------------------------------------------------------
    # 14. Default PosteriorAlphaTracker() "oz" calibration with unused PO7 clip
    # ------------------------------------------------------------------
    def test_default_posterior_alpha_tracker_oz_calibration_ignores_unused_po7_clip(self) -> None:
        fs = 250.0
        n_total = int(20.5 * fs)
        t = np.arange(n_total, dtype=np.float64) / fs
        eeg = np.zeros((n_total, 8), dtype=np.float32)
        # Clean 20 uV 10 Hz sine on Oz (200 uV^2) and PO8; PO7 clips to ADC rail every 1.0 s!
        eeg[:, 5] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        eeg[:, 6] = (20.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        eeg[:, 7] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        eeg[::250, 5] = 750_000.0  # PO7 rail clip every 1.0 s -> every 2.0 s window has PO7 clipped!

        tel = np.zeros((n_total, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 6] = 90.0
        tel[:, 7] = np.arange(1, n_total + 1, dtype=np.float32)
        tel[:, 8] = 1.0

        # Default PosteriorAlphaTracker() with channel_mode=None sets window_clean=False due to PO7 clip,
        # while oz_window_clean=True and posterior_window_clean=False.
        tracker = nde.PosteriorAlphaTracker(sampling_rate=fs)
        self.assertIsNone(tracker.channel_mode)

        t0 = 100.0
        cal_oz = nde.BaselineCalibrator(duration_s=20.0, exclude_s=2.0)
        cal_oz.start(t0, channel_mode="oz")
        cal_pm = nde.BaselineCalibrator(duration_s=20.0, exclude_s=2.0)
        cal_pm.start(t0, channel_mode="posterior_mean")

        oz_res = None
        pm_res = None
        saw_window_clean_false = False
        for s0 in range(0, n_total, 25):
            s1 = min(n_total, s0 + 25)
            arr_t = t0 + s1 / fs
            ests = tracker.push_frame(eeg[s0:s1], tel[s0:s1], arrival_mono_s=arr_t)
            for e in ests:
                if not e.window_clean:
                    saw_window_clean_false = True
                self.assertTrue(e.is_window_clean_for_mode("oz"))
                self.assertFalse(e.is_window_clean_for_mode("posterior_mean"))
            if cal_oz.active:
                _, res = cal_oz.update(arr_t, ests, signal_ok=True, guard_category="ok")
                if res is not None:
                    oz_res = res
            if cal_pm.active:
                _, res = cal_pm.update(arr_t, ests, signal_ok=True, guard_category="ok")
                if res is not None:
                    pm_res = res

        self.assertTrue(saw_window_clean_false)
        self.assertIsNotNone(oz_res)
        assert oz_res is not None
        self.assertFalse(oz_res.used_fallback)
        self.assertGreater(oz_res.n_estimates, 100)
        self.assertAlmostEqual(oz_res.baseline_median_uv2, 200.0, delta=4.0)

        self.assertIsNotNone(pm_res)
        assert pm_res is not None
        self.assertTrue(pm_res.used_fallback)
        self.assertEqual(pm_res.n_estimates, 0)
        self.assertEqual(pm_res.baseline_median_uv2, nde.DEFAULT_BASELINE_UV2)

    # ------------------------------------------------------------------
    # 15. Reordered .gteg channel layout in Doodle timeline, summary & offscreen Qt replay,
    #     plus unload-flush, unload-during-save OSError->retry & mounted enricher warnings
    # ------------------------------------------------------------------
    def test_reordered_gteg_doodle_replay_and_unmount_flush_retry_warnings(self) -> None:
        from plugins.doodle_jump.archive_timeline import _ArchiveTimeline

        fs = 250.0
        n = 750  # 3.0 s
        t = np.arange(n, dtype=np.float64) / fs
        # Valid reordered layout: Oz (20 uV 10 Hz -> ~200 uV^2) in col 0, Fz (20 uV 30 Hz -> 0 uV^2 alpha) in col 6,
        # plus swapped telemetry validation (col 14) and counter (col 16)!
        reordered_eeg = ["Oz", "C3", "Cz", "C4", "Pz", "PO7", "Fz", "PO8"]
        reordered_tel = [
            "accel_x", "accel_y", "accel_z",
            "gyro_x", "gyro_y", "gyro_z",
            "validation", "battery_pct", "counter",
        ]
        reordered_17 = reordered_eeg + reordered_tel

        raw = np.zeros((n, 17), dtype=np.float32)
        raw[:, 0] = (20.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)  # Oz (10 Hz -> ~200 uV^2)
        raw[:, 6] = (20.0 * np.sin(2.0 * np.pi * 30.0 * t)).astype(np.float32)  # Fz (30 Hz -> ~0 uV^2 alpha)
        raw[:, 10] = 1.0  # accel_z
        raw[:, 14] = 1.0  # validation (reordered!)
        raw[:, 15] = 92.0  # battery_pct (reordered!)
        raw[:, 16] = np.arange(1, n + 1, dtype=np.float32)  # counter (reordered!)
        ts = np.column_stack((np.arange(n, dtype=np.float64) // 10, 500.0 + t))

        with tempfile.TemporaryDirectory() as td:
            reordered_path = Path(td) / "reordered_oz_col0.gteg"
            gteg_format.write_gteg(
                reordered_path,
                raw,
                ts,
                [],
                manifest_extra={
                    "start_mono_s": 500.0,
                    "sample_rate_hz": fs,
                    "source_mode": "synthetic_test",
                    "channel_names": reordered_17,
                    "montage_eeg": reordered_eeg,
                },
            )
            sess = gteg_format.read_gteg(reordered_path, verify_checksums=True)
            tl = _ArchiveTimeline(sess)
            st = tl.state_at(2.5)
            self.assertIsNotNone(st["oz_uv2"])
            self.assertAlmostEqual(float(st["oz_uv2"]), 200.0, delta=3.0)
            self.assertEqual(st["buffer_fill"], 500)
            self.assertEqual(st["dropout_resets"], 0)
            self.assertAlmostEqual(float(st["val1_pct"]), 100.0, places=3)

            # summarize_doodle_session (pure Python/NumPy path) must also honor reordered layout
            summary = ndr.summarize_doodle_session(reordered_path)
            self.assertEqual(summary["invalid_count"], 0)
            self.assertEqual(summary["dropout_resets"], 0)
            self.assertEqual(summary["alpha_10hz_count"], 11)
            self.assertTrue(summary["within_segment_deltas_all_25"])
            self.assertIsNotNone(summary["raw_ptp_uv"])
            self.assertAlmostEqual(float(summary["raw_ptp_uv"]), 40.0, delta=1.5)

            # Offscreen Qt probe:
            # (1) reordered .gteg in mounted Doodle replay + load_archive_for_render/seek_archive_time
            # (2) mid-recording unload with slow sibling listener flushes DisplaySink._listener_queue
            # (3) unload-during-save OSError -> retry preserves Doodle data (and succeeding save enriches once)
            # (4) mounted Doodle enricher exception propagates to RecordControl.last_enricher_warnings
            probe = r"""
import gc
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication

import gteg_format
import view_eeg
from eeg_nf_dsp import alpha_power_uv2
from plugins.doodle_jump import DoodleJumpPlugin

reordered_path = Path(sys.argv[1])

def _step_frames(buf, start_cnt, n_frames):
    for f_i in range(n_frames):
        c0 = start_cnt + f_i * 10
        t_v = (np.arange(10, dtype=np.float64) + c0) / 250.0
        eeg = np.zeros((10, 8), dtype=np.float32)
        eeg[:, 5:8] = (24.0 * np.sin(2.0 * np.pi * 10.0 * t_v))[:, None].astype(np.float32)
        tel = np.zeros((10, 9), dtype=np.float32)
        tel[:, 2] = 1.0
        tel[:, 6] = 90.0
        tel[:, 7] = np.arange(c0, c0 + 10, dtype=np.float32)
        tel[:, 8] = 1.0
        buf.step({"eeg": eeg, "telemetry": tel})

def _wait_settled(viewer, expected_ok=True):
    res = []
    loop = QEventLoop()
    def _done(ok):
        res.append(bool(ok))
        loop.quit()
    viewer.recording.settled.connect(_done)
    QTimer.singleShot(10000, loop.quit)
    loop.exec()
    viewer.recording.settled.disconnect(_done)
    assert res == [expected_ok], f"Expected settled=[{expected_ok}], got {res}"

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
    with patch("eeg_window.QSettings", return_value=prefs):
        args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
        app, _pipeline = view_eeg.build_pipeline(args)
        viewer = app.viewer
        buf = viewer.buffer
        viewer.timer.stop()

        try:
            # 1. Reordered .gteg in mounted Doodle replay & seek_archive_time
            p_re = DoodleJumpPlugin()
            ws_re = p_re.mount(viewer, buf)
            ws_re._tick_timer.stop()
            assert viewer.gteg_importer.import_file(reordered_path)
            assert ws_re._archive_timeline is not None
            st_25 = ws_re._archive_timeline.state_at(2.5)
            assert st_25["oz_uv2"] is not None and abs(float(st_25["oz_uv2"]) - 200.0) < 3.0, st_25
            ws_re.exit_replay_mode()

            # Deterministic render seek must feed canonical Oz (10 Hz) into DisplaySink channel 6
            sess_re = gteg_format.read_gteg(reordered_path, verify_checksums=True)
            p_re.load_archive_for_render(sess_re, path=reordered_path)
            p_re.seek_archive_time(2.5)
            snap_eeg = buf.raw_snapshot(2.5)
            assert snap_eeg.shape[0] >= 500
            oz_pow = alpha_power_uv2(snap_eeg[-500:, 6], 250.0)
            fz_pow = alpha_power_uv2(snap_eeg[-500:, 0], 250.0)
            assert abs(oz_pow - 200.0) < 5.0, f"Expected canonical Oz ~200 uV^2, got {oz_pow}"
            assert fz_pow < 2.0, f"Expected canonical Fz (30 Hz) ~0 uV^2 alpha, got {fz_pow}"
            p_re.unmount()

            # 2. Mid-recording unload with slow sibling listener MUST flush DisplaySink._listener_queue
            p_flush = DoodleJumpPlugin()
            ws_flush = p_flush.mount(viewer, buf)
            ws_flush._tick_timer.stop()

            first_hit = [True]
            def _slow_sibling(_eeg, _tel, _arr, _rec_idx=None):
                if first_hit[0]:
                    first_hit[0] = False
                    time.sleep(0.08)

            buf.add_raw_listener(_slow_sibling)
            flush_gteg = td_path / "doodle_unload_flush.gteg"
            assert viewer.recording.start_to(flush_gteg, overwrite=True)
            _step_frames(buf, 1, 75)  # 750 scans queued behind 80 ms sibling stall
            p_flush.unmount()
            buf.remove_raw_listener(_slow_sibling)

            viewer.recording.finish()
            _wait_settled(viewer, expected_ok=True)
            sess_fl = gteg_format.read_gteg(flush_gteg, verify_checksums=True)
            assert len(sess_fl.raw_eeg) == 750
            assert sess_fl.alpha_10hz is not None and len(sess_fl.alpha_10hz) == 11, (
                f"Expected 11 alpha estimates after unload flush, got {None if sess_fl.alpha_10hz is None else len(sess_fl.alpha_10hz)}"
            )
            assert viewer.recording._post_save_enrichers == []

            # 3. Unload DURING in-flight save whose recorder.stop() raises OSError -> retry preserves Doodle data!
            p_retry = DoodleJumpPlugin()
            ws_retry = p_retry.mount(viewer, buf)
            ws_retry._tick_timer.stop()
            fail_gteg = td_path / "doodle_inflight_fail.gteg"
            retry_gteg = td_path / "doodle_inflight_retry.gteg"
            assert viewer.recording.start_to(fail_gteg, overwrite=True)
            ws_retry.start_round()
            _step_frames(buf, 1, 75)  # 750 scans -> 11 estimates
            buf.flush_raw_listeners(timeout=2.0)

            entered_stop = threading.Event()
            release_stop = threading.Event()
            orig_stop = buf.recorder.stop
            fail_once = [True]

            def _blocking_fail_stop(*a, **kw):
                if fail_once[0]:
                    fail_once[0] = False
                    entered_stop.set()
                    release_stop.wait(timeout=5.0)
                    raise OSError("Simulated disk full on first save")
                return orig_stop(*a, **kw)

            buf.recorder.stop = _blocking_fail_stop
            try:
                viewer.recording.finish()
                assert entered_stop.wait(timeout=5.0), "Save worker never entered recorder.stop()"
                assert viewer.recording.worker is not None

                ws_ref = weakref.ref(ws_retry)
                del ws_retry
                p_retry.unmount()
                assert p_retry.workspace is None
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                QApplication.processEvents()
                gc.collect()
                assert ws_ref() is None, "DoodleJumpWorkspace leaked after in-flight unmount!"

                release_stop.set()
                _wait_settled(viewer, expected_ok=False)
                assert buf.recorder.pending is True
                assert len(viewer.recording._post_save_enrichers) == 1

                viewer.recording.finish(retry_gteg, overwrite=True)
                _wait_settled(viewer, expected_ok=True)
            finally:
                buf.recorder.stop = orig_stop

            sess_rt = gteg_format.read_gteg(retry_gteg, verify_checksums=True)
            assert len(sess_rt.raw_eeg) == 750
            assert "game" in sess_rt.manifest
            assert sess_rt.alpha_10hz is not None and len(sess_rt.alpha_10hz) == 11
            assert len(sess_rt.game_state or []) >= 2
            assert len(sess_rt.events) >= 2
            assert viewer.recording._post_save_enrichers == []

            # 3b. Unload DURING succeeding in-flight save -> enriches EXACTLY ONCE & cleans up deferred enricher!
            p_ok = DoodleJumpPlugin()
            ws_ok = p_ok.mount(viewer, buf)
            ws_ok._tick_timer.stop()
            ok_gteg = td_path / "doodle_inflight_ok.gteg"
            assert viewer.recording.start_to(ok_gteg, overwrite=True)
            _step_frames(buf, 1, 75)
            buf.flush_raw_listeners(timeout=2.0)

            entered_ok = threading.Event()
            release_ok = threading.Event()
            orig_stop_ok = buf.recorder.stop
            def _blocking_ok_stop(*a, **kw):
                entered_ok.set()
                release_ok.wait(timeout=5.0)
                return orig_stop_ok(*a, **kw)

            enrich_calls = [0]
            import plugins.doodle_jump.archive_timeline as dja_mod
            orig_enrich = dja_mod.enrich_gteg_with_game_session
            def _counting_enrich(*a, **kw):
                enrich_calls[0] += 1
                return orig_enrich(*a, **kw)

            buf.recorder.stop = _blocking_ok_stop
            try:
                with patch.object(dja_mod, "enrich_gteg_with_game_session", side_effect=_counting_enrich):
                    viewer.recording.finish()
                    assert entered_ok.wait(timeout=5.0)
                    p_ok.unmount()
                    release_ok.set()
                    _wait_settled(viewer, expected_ok=True)
            finally:
                buf.recorder.stop = orig_stop_ok

            assert enrich_calls[0] == 1, f"Expected exact 1 enrichment, got {enrich_calls[0]}"
            assert viewer.recording._post_save_enrichers == []
            sess_ok = gteg_format.read_gteg(ok_gteg, verify_checksums=True)
            assert sess_ok.alpha_10hz is not None and len(sess_ok.alpha_10hz) == 11

            # 4. Mounted Doodle enricher exception propagates to RecordControl.last_enricher_warnings
            p_warn = DoodleJumpPlugin()
            ws_warn = p_warn.mount(viewer, buf)
            ws_warn._tick_timer.stop()
            warn_gteg = td_path / "doodle_warn.gteg"
            assert viewer.recording.start_to(warn_gteg, overwrite=True)
            _step_frames(buf, 1, 75)
            buf.flush_raw_listeners(timeout=2.0)
            with patch.object(ws_warn, "finalize_tape_on_save_worker", side_effect=RuntimeError("synthetic doodle enrich boom")):
                viewer.recording.finish()
                _wait_settled(viewer, expected_ok=True)
            assert any("synthetic doodle enrich boom" in w for w in viewer.recording.last_enricher_warnings), (
                f"Expected enricher warning, got {viewer.recording.last_enricher_warnings}"
            )
            sess_w = gteg_format.read_gteg(warn_gteg, verify_checksums=True)
            assert len(sess_w.raw_eeg) == 750
            p_warn.unmount()
        finally:
            viewer.gteg_importer.shutdown()
            viewer.timer.stop()
            viewer.window_handle.close()
            viewer.window_handle.deleteLater()
            QApplication.processEvents()
print("REORDERED_UNMOUNT_RETRY_WARN_OK")
"""
            env = dict(os.environ)
            env["QT_QPA_PLATFORM"] = "offscreen"
            env["PYTHONPATH"] = os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR)))
            proc = subprocess.run(
                [sys.executable, "-W", "error::ResourceWarning", "-c", probe, str(reordered_path)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Offscreen Doodle reordered/unmount/retry/warn test failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertIn("REORDERED_UNMOUNT_RETRY_WARN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
