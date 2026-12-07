#!/usr/bin/env python3
"""Unit & offscreen Qt integration tests for gtec-Unicorn Studio v1.2:
  1. Doodle Jump click-to-fold side columns (`DoodleJumpWorkspace.side_panel` + host `ViewerWindow` inspector)
  2. Alpha Ring Runner (`plugins/alpha_ring_runner/`):
     - Zero-import catalog discovery & Qt-free pure-Python/NumPy submodules
     - Concentric 3-zone target gauge math (`[R_IN, R_OUT]` + active overshoot cutoff)
     - Personal 20 s dual-anchor (EO + EC) & 10 s quick calibration + `SIGNAL HOLD` fairness
     - `2–25 Hz` STFT `8–12 Hz` alpha pulse-train spectrogram & packet-gap `NaN` handling
     - Multi-participant `Without Aid` vs. `With Aid` 1-min comparison, CSV/JSON export & `.gteg` enrichment
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest.mock import patch
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parents[1]
for _p in (WORKSPACE_DIR / "src", WORKSPACE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import view_eeg

view_eeg.configure_qt_plugins()

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QSettings, Qt
from PySide6.QtGui import QImage, QKeyEvent
from PySide6.QtWidgets import QApplication, QMainWindow

from eeg_nf_dsp import AlphaEstimate, ArtifactStatus
from eeg_stream import DisplaySink
from eeg_window import ViewerWindow
from gteg_format import read_gteg

from plugins.alpha_ring_runner.engine import (
    ANCHOR_HIGH_RADIUS,
    ANCHOR_LOW_RADIUS,
    AlphaRingRunnerEngine,
    BASE_SPEED_MPS,
    BOOST_SPEED_MPS,
    DEFAULT_P_HIGH_UV2,
    DEFAULT_P_LOW_UV2,
    DualAnchorCalibrator,
    MIN_STAGE_ESTIMATES,
    PULSE_COOLDOWN_S,
    PULSE_DURATION_S,
    PULSE_OVERSHOOT_CUTOFF_DWELL_S,
    PULSE_TRIGGER_DWELL_S,
    R_IN,
    R_OUT,
    RingCalibrationResult,
    TRIAL_DURATION_S,
    classify_ring_zone,
    compute_normalized_radius,
    ring_band_uv2,
)
from plugins.alpha_ring_runner.experiment_store import ExperimentStore
from plugins.alpha_ring_runner.spectrogram_buffer import PulseSpectrogramBuffer


def _make_estimate(
    idx: int,
    oz_uv2: float,
    *,
    mono_s: float = 1.0,
    clean: bool = True,
) -> AlphaEstimate:
    return AlphaEstimate(
        estimate_index=idx,
        segment_id=1,
        window_start_sample_index=idx * 25,
        window_end_sample_index=idx * 25 + 499,
        delta_samples_in_segment=25 if idx > 0 else None,
        window_end_mono_s=mono_s,
        po7_uv2=oz_uv2 * 0.9,
        oz_uv2=oz_uv2,
        po8_uv2=oz_uv2 * 1.1,
        composite_uv2=oz_uv2,
        recorded_sample_index=idx * 25 + 499,
        recorded_window_start_sample_index=idx * 25,
        frame_arrival_mono_s=mono_s,
        window_clean=clean,
        po7_valid=True,
        oz_valid=True,
        po8_valid=True,
        oz_window_clean=clean,
        posterior_window_clean=clean,
        recorded_window_contiguous=True,
    )


def _artifact_status(ok: bool, reason: str = "") -> ArtifactStatus:
    return ArtifactStatus(
        signal_ok=ok,
        reason=reason if not ok else "",
        category="ok" if ok else "dropout",
        posterior_ptp_uv=40.0 if ok else None,
        accel_mag_g=1.0,
        gyro_mag_dps=2.0,
        tilt_deg=0.0,
        tilt_steer=0.0,
        neutral_calibrated=False,
        mono_s=1.0,
        raw_ptp_uv=50.0 if ok else None,
        guard_mode="dry_cap",
    )


class AlphaRingRunnerPureLogicTests(unittest.TestCase):
    """Qt-free tests for concentric ring math, calibration, boost physics, STFT & ExperimentStore."""

    def test_zero_qt_imports_on_catalog_discovery_and_pure_submodules(self) -> None:
        probe = r"""
import sys
import eeg_plugin_catalog

catalog = eeg_plugin_catalog.discover_plugin_catalog(env_dirs="")
assert "PySide6" not in sys.modules and "scipy" not in sys.modules
by_id = {m.id: m for m in catalog}
assert "alpha_ring_runner" in by_id, list(by_id)
meta = by_id["alpha_ring_runner"]
assert meta.segment_label == "Runner"
assert meta.shortcut == "Ctrl+5", meta.shortcut
assert meta.version == "1.2.0", meta.version
assert not any(k.startswith("plugins.alpha_ring_runner") for k in sys.modules)

import plugins.alpha_ring_runner as arr
cls = arr.AlphaRingRunnerEngine
store = arr.ExperimentStore()
spec = arr.PulseSpectrogramBuffer()
assert "PySide6" not in sys.modules, [m for m in sys.modules if m.startswith("PySide6")]
print("PURE_SUBMODULES_OK")
"""
        env = {
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR))),
        }
        env.pop("UNICORN_PLUGIN_DIRS", None)
        proc = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("PURE_SUBMODULES_OK", proc.stdout)

    def test_concentric_ring_logarithmic_mapping_and_boundary_classification(self) -> None:
        p_low, p_high = 4.0, 16.0
        self.assertAlmostEqual(compute_normalized_radius(p_low, p_low, p_high), ANCHOR_LOW_RADIUS, places=9)
        self.assertAlmostEqual(compute_normalized_radius(p_high, p_low, p_high), ANCHOR_HIGH_RADIUS, places=9)

        rin_uv2, rout_uv2 = ring_band_uv2(p_low, p_high)
        self.assertGreater(rin_uv2, p_low)
        self.assertLess(rout_uv2, p_high)
        self.assertAlmostEqual(compute_normalized_radius(rin_uv2, p_low, p_high), R_IN, places=9)
        self.assertAlmostEqual(compute_normalized_radius(rout_uv2, p_low, p_high), R_OUT, places=9)

        self.assertEqual(classify_ring_zone(0.0), "under")
        self.assertEqual(classify_ring_zone(R_IN - 1e-7), "under")
        self.assertEqual(classify_ring_zone(R_IN), "in_ring")
        self.assertEqual(classify_ring_zone(0.60), "in_ring")
        self.assertEqual(classify_ring_zone(R_OUT), "in_ring")
        self.assertEqual(classify_ring_zone(R_OUT + 1e-7), "overshoot")
        self.assertEqual(classify_ring_zone(1.0), "overshoot")

        # Edge / malformed inputs never raise or produce NaN
        for bad in (math.nan, math.inf, -math.inf, -5.0, 0.0, True, False):
            r = compute_normalized_radius(bad, p_low, p_high)  # type: ignore[arg-type]
            self.assertTrue(0.0 <= r <= 1.0)
        self.assertEqual(classify_ring_zone(math.nan), "under")

        # Degenerate anchors (p_high <= p_low) automatically apply dynamic-range floor
        r_deg = compute_normalized_radius(5.0, 5.0, 5.0)
        self.assertAlmostEqual(r_deg, ANCHOR_LOW_RADIUS, places=6)

    def test_dual_anchor_and_quick_calibrator_with_signal_hold_pauses(self) -> None:
        cal = DualAnchorCalibrator(stage_duration_s=10.0)
        cal.start(0.0, channel_mode="oz", cal_mode="dual_20s")
        self.assertTrue(cal.active)
        self.assertEqual(cal.stage, "low_anchor")

        # First 1.5 s settling transient is excluded from anchor statistics
        t = 0.0
        for i in range(15):
            t += 0.1
            prog, res = cal.update(t, [_make_estimate(i, 999.0, mono_s=t)], True)
            self.assertIsNone(res)

        # Remaining 8.5 s of Stage 1 (Eyes-Open ~ 4.0 µV²), plus a 3.0 s artifact hold in the middle
        for i in range(15, 60):
            t += 0.1
            prog, res = cal.update(t, [_make_estimate(i, 4.0, mono_s=t)], True)
            self.assertIsNone(res)
        self.assertEqual(cal.stage, "low_anchor")

        # Signal hold for 3.0 s must NOT advance calibration clock or ingest noisy estimates
        prog_before_hold = cal.overall_progress
        for i in range(30):
            t += 0.1
            prog, res = cal.update(t, [_make_estimate(100 + i, 500.0, mono_s=t)], False)
            self.assertIsNone(res)
        self.assertAlmostEqual(cal.overall_progress, prog_before_hold, places=6)

        # Finish Stage 1 -> transitions to Stage 2 ("high_anchor")
        while cal.stage == "low_anchor":
            t += 0.1
            prog, res = cal.update(t, [_make_estimate(200, 4.0, mono_s=t)], True)
            self.assertIsNone(res)
        self.assertEqual(cal.stage, "high_anchor")

        # Stage 2 (Eyes-Closed ~ 18.0 µV²)
        final_res = None
        idx = 300
        while final_res is None:
            t += 0.1
            idx += 1
            _prog, final_res = cal.update(t, [_make_estimate(idx, 18.0, mono_s=t)], True)

        self.assertFalse(cal.active)
        self.assertFalse(final_res.used_fallback)
        self.assertFalse(final_res.used_dynamic_range_floor)
        self.assertAlmostEqual(final_res.p_low_uv2, 4.0, places=3)
        self.assertAlmostEqual(final_res.p_high_uv2, 18.0, places=3)
        self.assertGreater(final_res.n_low_estimates, 50)
        self.assertGreater(final_res.n_high_estimates, 50)

        # Quick 10 s fallback & early finish with zero estimates
        cal_empty = DualAnchorCalibrator(stage_duration_s=10.0)
        cal_empty.start(0.0, channel_mode="oz", cal_mode="quick_10s")
        early = cal_empty.finish_early()
        self.assertTrue(early.used_fallback)
        self.assertGreater(early.p_high_uv2, early.p_low_uv2)

    def test_pulse_and_continuous_boost_physics_overshoot_cutoff_and_60s_fairness(self) -> None:
        # 1. Under-target for full 60.0 s -> exact base distance 150.0 m, 0 pulses
        eng_under = AlphaRingRunnerEngine(boost_mode="pulse")
        eng_under.set_direct_radius_for_test(0.20)
        eng_under.start_trial("without_aid", participant_id="P1", mono_s=0.0)
        self.assertFalse(eng_under.aid_visible)
        for _ in range(600):
            eng_under.step(0.1)
        self.assertEqual(eng_under.phase, "trial_complete")
        sum_under = eng_under.last_completed_trial
        assert sum_under is not None
        self.assertAlmostEqual(sum_under.duration_active_s, TRIAL_DURATION_S, places=4)
        self.assertAlmostEqual(sum_under.distance_m, BASE_SPEED_MPS * TRIAL_DURATION_S, places=3)
        self.assertEqual(sum_under.boost_pulse_count, 0)

        # 2. Continuous mode in target ring for full 60.0 s -> exact boost distance 420.0 m
        eng_cont = AlphaRingRunnerEngine(boost_mode="continuous")
        eng_cont.set_direct_radius_for_test(0.60)
        eng_cont.start_trial("with_aid", participant_id="P1", mono_s=0.0)
        self.assertTrue(eng_cont.aid_visible)
        for _ in range(600):
            eng_cont.step(0.1)
        sum_cont = eng_cont.last_completed_trial
        assert sum_cont is not None
        self.assertAlmostEqual(sum_cont.distance_m, BOOST_SPEED_MPS * TRIAL_DURATION_S, places=3)
        self.assertAlmostEqual(sum_cont.in_zone_pct, 100.0, places=2)
        self.assertEqual(sum_cont.boost_pulse_count, 1)

        # 3. Discrete Dash Pulse mode: rhythmic pulse train + overshoot cutoff + 12.5 s SIGNAL HOLD fairness
        eng_pulse = AlphaRingRunnerEngine(boost_mode="pulse")
        eng_pulse.set_direct_radius_for_test(0.60)  # Inside teal ring [0.42, 0.78]
        eng_pulse.start_trial("with_aid", participant_id="P2", mono_s=0.0)

        # Step 0.1 s -> reaches PULSE_TRIGGER_DWELL_S (0.10 s) and fires pulse #1!
        evs = eng_pulse.step(PULSE_TRIGGER_DWELL_S)
        self.assertTrue(any(e["phase"] == "BOOST_PULSE" for e in evs))
        self.assertTrue(eng_pulse.boost_active)
        self.assertEqual(eng_pulse.boost_pulse_count, 1)

        # Now simulate passive eye-closure overshoot (r = 0.92 >= 0.84) for 0.40 s -> early cutoff!
        eng_pulse.set_direct_radius_for_test(0.92)
        cutoff_events = []
        for _ in range(4):
            cutoff_events.extend(eng_pulse.step(0.10))
        self.assertTrue(any(e["phase"] == "BOOST_OVERSHOOT_CUTOFF" for e in cutoff_events))
        self.assertFalse(eng_pulse.boost_active)

        # Inject 12.5 s Bluetooth / motion SIGNAL HOLD -> clock & distance freeze completely
        d_before_hold = eng_pulse.distance_m
        t_before_hold = eng_pulse.elapsed_active_s
        eng_pulse.apply_signal_status(_artifact_status(False, "BT dropout"), mono_s=5.0)
        for _ in range(125):
            eng_pulse.step(0.10)
        self.assertAlmostEqual(eng_pulse.distance_m, d_before_hold, places=6)
        self.assertAlmostEqual(eng_pulse.elapsed_active_s, t_before_hold, places=6)

        # Restore signal & return actively to target ring (r = 0.60) for remainder of 60.0 s trial
        eng_pulse.apply_signal_status(_artifact_status(True), mono_s=17.5)
        eng_pulse.set_direct_radius_for_test(0.60)
        safety_steps = 0
        while eng_pulse.trial_running and safety_steps < 2000:
            eng_pulse.step(0.10)
            safety_steps += 1

        self.assertEqual(eng_pulse.phase, "trial_complete")
        sum_pulse = eng_pulse.last_completed_trial
        assert sum_pulse is not None
        self.assertAlmostEqual(sum_pulse.duration_active_s, 60.0, places=4)
        self.assertAlmostEqual(sum_pulse.hold_duration_s, 12.5, places=3)
        self.assertEqual(sum_pulse.hold_count, 1)
        # Rhythmic pulses (~1 pulse every 2.1 s) -> ~25+ pulses and distance well above 150 m
        self.assertGreaterEqual(sum_pulse.boost_pulse_count, 20)
        self.assertGreater(sum_pulse.distance_m, 250.0)
        self.assertEqual(len(sum_pulse.boost_intervals), sum_pulse.boost_pulse_count)
        expected_cyc = PULSE_DURATION_S + PULSE_COOLDOWN_S
        self.assertGreater(expected_cyc, 1.5)

    def test_pulse_spectrogram_buffer_detects_10hz_pulse_train_and_nan_packet_gaps(self) -> None:
        fs = 250.0
        spec = PulseSpectrogramBuffer(span_s=12.0, sampling_rate=fs, channel_mode="oz")

        # 9 seconds: alternating 1.5 s OFF (2 µV 20 Hz beta) and 1.5 s ON (25 µV 10 Hz alpha burst)
        n = int(9.0 * fs)
        t = np.arange(n, dtype=np.float64) / fs
        eeg = np.zeros((n, 8), dtype=np.float32)
        in_burst = ((t // 1.5).astype(int) % 2) == 1
        oz_sig = np.where(
            in_burst,
            25.0 * np.sin(2.0 * np.pi * 10.0 * t),
            2.0 * np.sin(2.0 * np.pi * 20.0 * t),
        )
        eeg[:, 6] = oz_sig.astype(np.float32)
        tel = np.ones((n, 9), dtype=np.float32)
        tel[:, 7] = np.arange(n, dtype=np.float32)

        spec.push_frame(eeg, tel)
        snap = spec.compute_live_snapshot(window_s=9.0, boost_intervals=((1.5, 3.0), (4.5, 6.0), (7.5, 9.0)), elapsed_trial_s=9.0)
        self.assertGreater(len(snap.times_s), 70)
        self.assertEqual(snap.freqs_hz[0], 2.0)
        self.assertEqual(snap.freqs_hz[-1], 25.0)

        # Peak vs trough 8–12 Hz power across the pulse train must differ by > 20x
        finite_alpha = snap.alpha_band_uv2[np.isfinite(snap.alpha_band_uv2)]
        self.assertGreater(len(finite_alpha), 50)
        self.assertGreater(float(np.percentile(finite_alpha, 90)), 100.0)
        self.assertLess(float(np.percentile(finite_alpha, 10)), 5.0)

        # Packet-drop counter discontinuity inserts NaN column rather than bridging across gap
        bad_tel = np.ones((50, 9), dtype=np.float32)
        bad_tel[:, 7] = np.arange(n + 50, n + 100, dtype=np.float32)  # jumped 50 counters!
        spec.push_frame(np.zeros((50, 8), dtype=np.float32), bad_tel)
        snap_gap = spec.compute_live_snapshot(window_s=9.0, force=True)
        self.assertTrue(np.isnan(snap_gap.psd_db).any())

        frozen = spec.freeze_completed_trial(duration_s=9.0, boost_intervals=((1.5, 3.0),), label="P1 With Aid")
        self.assertTrue(frozen.is_trial_frozen)
        self.assertGreaterEqual(float(frozen.times_s[0]), 0.0)
        self.assertLessEqual(float(frozen.times_s[-1]), 9.0)

        # Repeated mark_gap() calls during multi-second SIGNAL HOLD insert only 1 NaN seam
        before_n = spec.total_samples
        spec.mark_gap()
        spec.mark_gap()
        spec.mark_gap()
        self.assertEqual(spec.total_samples, before_n + 1)

    def test_experiment_store_paired_stats_csv_escaping_and_strict_json_export(self) -> None:
        store = ExperimentStore(("P1", "P2"))

        def _run_summary(pid: str, cond: str, dist: float, pulses: int) -> Any:
            eng = AlphaRingRunnerEngine()
            eng.start_trial(cond, participant_id=pid, duration_s=1.0)
            eng.step(1.0, max_step_s=1.0)
            base = eng.last_completed_trial
            assert base is not None
            return type(base)(
                **{
                    **base.__dict__,
                    "distance_m": dist,
                    "boost_pulse_count": pulses,
                    "in_zone_pct": 45.0 if cond == "with_aid" else 20.0,
                }
            )

        store.record_trial(_run_summary("P1", "without_aid", 180.0, 4))
        store.record_trial(_run_summary("P1", "with_aid", 240.0, 12))
        store.record_trial(_run_summary("P2", "without_aid", 200.0, 6))
        store.record_trial(_run_summary("P2", "with_aid", 250.0, 14))
        # Unpaired participant with formula-injection prefix
        store.ensure_participant("=CMD|' /C calc'!A0")

        stats = store.compute_group_stats()
        self.assertEqual(stats.n_participants, 3)
        self.assertEqual(stats.n_paired, 2)
        self.assertEqual(stats.n_improved, 2)
        self.assertAlmostEqual(stats.mean_without_aid_m or 0.0, 190.0, places=3)
        self.assertAlmostEqual(stats.mean_with_aid_m or 0.0, 245.0, places=3)
        self.assertAlmostEqual(stats.mean_delta_m or 0.0, 55.0, places=3)
        self.assertAlmostEqual(stats.sd_delta_m or 0.0, math.sqrt(50.0), places=3)

        with tempfile.TemporaryDirectory() as td:
            csv_path = store.export_csv(Path(td) / "group.csv")
            json_path = store.export_json(Path(td) / "group.json")
            rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["delta_distance_m"], "60.000")
            self.assertTrue(rows[2]["participant_id"].startswith("'="))

            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["plugin_id"], "alpha_ring_runner")
            self.assertEqual(parsed["group_comparison"]["n_paired"], 2)


class FoldableColumnsAndRunnerQtIntegrationTests(unittest.TestCase):
    """Offscreen Qt integration tests for Doodle foldable columns & Alpha Ring Runner workspace."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _new_viewer(self, tmp_dir: Path) -> tuple[QMainWindow, DisplaySink, ViewerWindow]:
        prefs = QSettings(str(tmp_dir / "prefs.ini"), QSettings.Format.IniFormat)
        patcher = patch("eeg_window.QSettings", return_value=prefs)
        patcher.start()
        self.addCleanup(patcher.stop)

        win = QMainWindow()
        win.resize(1280, 780)
        sink = DisplaySink(12.0, sample_rate=250, notch="off")
        viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), sink)
        viewer.timer.stop()
        win.show()
        self.app.processEvents()

        def _teardown() -> None:
            viewer.timer.stop()
            if getattr(viewer.gteg_importer, "is_active", False):
                viewer.gteg_importer.stop_replay()
            viewer.plugin_host.unmount_all()
            win.close()
            deadline = time.monotonic() + 5.0
            while getattr(viewer.recording, "worker", None) is not None and time.monotonic() < deadline:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            win.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        self.addCleanup(_teardown)
        return win, sink, viewer

    def test_doodle_jump_click_to_fold_both_columns_tab_switch_popout_and_focus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _win, _sink, viewer = self._new_viewer(Path(td))
            doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            ws = doodle.workspace
            assert ws is not None
            ws._tick_timer.stop()
            self.app.processEvents()

            # Initially both Doodle's sidebar and host inspector are visible
            self.assertFalse(ws.side_panels_folded)
            self.assertFalse(ws.side_panel.isHidden())
            self.assertTrue(viewer.inspector_button.isChecked())
            self.assertEqual(ws.canvas.fold_panels_button.text(), "Panels ▸")

            # Click "Panels ▸" on DoodleJumpCanvas -> folds BOTH Doodle sidebar & host inspector
            ws.canvas.fold_panels_button.click()
            self.app.processEvents()
            self.assertTrue(ws.side_panels_folded)
            self.assertTrue(ws.side_panel.isHidden())
            self.assertFalse(viewer.inspector_button.isChecked())
            self.assertEqual(ws.canvas.fold_panels_button.text(), "◂ Panels")
            self.assertTrue(doodle._fold_panels_action.isChecked())

            # Switching away to Map view automatically restores host inspector for Map
            viewer.map_view_button.click()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            # Returning to Doodle re-applies folded host inspector while Doodle stays folded
            doodle.activate_page()
            self.app.processEvents()
            self.assertTrue(ws.side_panels_folded)
            self.assertFalse(viewer.inspector_button.isChecked())

            # Popping out Doodle restores host inspector on main window while keeping pop-out folded
            pop_win = doodle.pop_out()
            self.app.processEvents()
            self.assertIsNotNone(pop_win)
            self.assertTrue(viewer.inspector_button.isChecked())
            self.assertTrue(ws.side_panel.isHidden())

            # Unfold inside pop-out, then dock back in viewer
            ws.canvas.fold_panels_button.click()
            self.app.processEvents()
            self.assertFalse(ws.side_panels_folded)
            self.assertFalse(ws.side_panel.isHidden())
            doodle.dock_in_viewer()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            # If user had manually closed host inspector BEFORE folding Doodle, unfolding preserves that choice
            viewer.inspector_button.setChecked(False)
            self.app.processEvents()
            ws.alpha_hud.fold_button.click()
            self.app.processEvents()
            self.assertTrue(ws.side_panels_folded)
            self.assertFalse(viewer.inspector_button.isChecked())
            ws.canvas.fold_panels_button.click()
            self.app.processEvents()
            self.assertFalse(ws.side_panels_folded)
            self.assertFalse(viewer.inspector_button.isChecked())

    def test_alpha_ring_runner_full_workflow_masking_painting_replay_and_gteg_enrichment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            win, sink, viewer = self._new_viewer(td_path)
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            ws = runner.workspace
            assert ws is not None

            # Stop automatic 16 ms timer so stepping is 100% deterministic
            for t in runner._owned_timers:
                t.stop()

            # Feed 3 seconds (750 samples) of synthetic 10 Hz Oz EEG
            fs = 250.0
            n = 750
            t_vec = np.arange(n, dtype=np.float64) / fs
            eeg = np.zeros((n, 8), dtype=np.float32)
            eeg[:, 6] = (12.0 * np.sin(2.0 * np.pi * 10.0 * t_vec)).astype(np.float32)
            tel = np.zeros((n, 9), dtype=np.float32)
            tel[:, 2] = 1.0   # 1.0 g resting Z gravity
            tel[:, 6] = 90.0  # 90% battery
            tel[:, 7] = np.arange(n, dtype=np.float32)
            tel[:, 8] = 1.0   # hardware validation = 1.0

            rec_file = td_path / "runner_session.gteg"
            self.assertTrue(viewer.recording.start_to(rec_file, overwrite=True))
            sink.step({"eeg": eeg, "telemetry": tel})
            runner._on_tick()

            # 1. Start Without Aid -> concentric ring & live spectrogram are masked!
            ws.start_condition("without_aid", duration_s=1.0)
            ws.step_ui(buffer=sink)
            self.assertFalse(ws.ring_widget.aid_visible)
            self.assertTrue(ws.spectrogram_widget.is_masked)

            # Render workspace to QImage in Dark & Light themes to exercise all QPainter paths
            img_dark = QImage(ws.size(), QImage.Format.Format_ARGB32_Premultiplied)
            ws.render(img_dark)
            viewer.set_appearance_mode("light")
            self.app.processEvents()

            # Advance trial clock by 1.0 s -> Without Aid completes and reveals frozen pulse-train STFT!
            ws._last_tick_mono_s = time.monotonic() - 0.08
            for _ in range(15):
                ws._last_tick_mono_s = time.monotonic() - 0.08
                ws.step_ui(buffer=sink)
            self.assertFalse(ws.spectrogram_widget.is_masked)
            p1_rec = ws.store.get_record("P1")
            assert p1_rec is not None and p1_rec.without_aid is not None

            # 2. Run With Aid -> concentric ring visible & P1 paired comparison updates!
            ws.start_condition("with_aid", duration_s=1.0)
            ws.engine.set_direct_radius_for_test(0.60)
            ws.step_ui(buffer=sink)
            self.assertTrue(ws.ring_widget.aid_visible)
            self.assertFalse(ws.spectrogram_widget.is_masked)
            img_light = QImage(ws.size(), QImage.Format.Format_ARGB32_Premultiplied)
            ws.render(img_light)

            for _ in range(15):
                ws._last_tick_mono_s = time.monotonic() - 0.08
                ws.step_ui(buffer=sink)
            self.assertTrue(p1_rec.is_paired)
            self.assertGreater(p1_rec.with_aid.distance_m, p1_rec.without_aid.distance_m)  # type: ignore[union-attr]

            # 3. Click-to-fold side columns on Alpha Ring Runner folds both Runner sidebar & host inspector
            self.assertTrue(viewer.inspector_button.isChecked())
            ws.runner_widget.fold_panels_button.click()
            self.app.processEvents()
            self.assertTrue(ws.side_panels_folded)
            self.assertTrue(ws.side_panel.isHidden())
            self.assertFalse(viewer.inspector_button.isChecked())
            ws.runner_widget.fold_panels_button.click()
            self.app.processEvents()
            self.assertFalse(ws.side_panels_folded)
            self.assertTrue(viewer.inspector_button.isChecked())

            # 4. Unload mid-recording -> unmount enricher still writes manifest["alpha_ring_runner"] & events!
            self.assertTrue(viewer.plugin_host.unload_plugin("alpha_ring_runner"))
            viewer.recording.finish()
            deadline = time.monotonic() + 10.0
            while viewer.recording.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)

            saved_sess = read_gteg(rec_file, verify_checksums=True)
            self.assertIn("alpha_ring_runner", saved_sess.manifest)
            arr_meta = saved_sess.manifest["alpha_ring_runner"]
            self.assertEqual(arr_meta["group_comparison"]["n_paired"], 1)
            self.assertEqual(arr_meta["group_comparison"]["n_improved"], 1)
            phases = {ev.get("phase") for ev in saved_sess.events}
            self.assertIn("TRIAL_START", phases)
            self.assertIn("TRIAL_COMPLETE", phases)

            # 5. Re-open & verify `.gteg` replay isolation does not overwrite live ExperimentStore
            runner2 = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner2._owned_timers:
                t.stop()
            ws2 = runner2.workspace
            assert ws2 is not None
            fixture_gteg = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"
            self.assertTrue(viewer.gteg_importer.import_file(fixture_gteg))
            runner2._on_tick()
            self.assertTrue(ws2.replay_active)
            self.assertEqual(ws2.signal_pill.text(), "REPLAY (.gteg)")
            viewer.gteg_importer.stop_replay()
            runner2._on_tick()
            self.assertFalse(ws2.replay_active)
            win.close()

    def test_multi_plugin_fold_lease_manual_ctrl_i_and_responsive_unclipped_huds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            win, _sink, viewer = self._new_viewer(Path(td))
            win.resize(1280, 720)
            doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            doodle.workspace._tick_timer.stop()
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            self.app.processEvents()

            # 1. Verify RunnerTrackWidget HUD wraps cleanly at 1280x720 unfolded with zero clipped widgets
            rw = runner.workspace.runner_widget
            rw.update_runner({
                "participant_id": "P1",
                "phase": "without_aid",
                "active_condition": "without_aid",
                "distance_m": 154.3,
                "speed_mps": 7.0,
                "boost_active": True,
                "remaining_active_s": 42.5,
                "elapsed_active_s": 17.5,
                "target_duration_s": 60.0,
                "signal_ok": True,
                "boost_pulse_count": 12,
            })
            self.app.processEvents()
            for w_hud in (
                rw.condition_badge,
                rw.timer_label,
                rw.distance_label,
                rw.speed_label,
                rw.fold_panels_button,
            ):
                self.assertGreaterEqual(w_hud.width(), w_hud.sizeHint().width())

            # 2. Fold both plugins and switch directly via viewer.pages.setCurrentWidget -> stays folded!
            viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            doodle.workspace.set_side_panels_folded(True)
            self.assertFalse(viewer.inspector_button.isChecked())

            viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            runner.workspace.set_side_panels_folded(True)
            self.assertFalse(viewer.inspector_button.isChecked())

            viewer.pages.setCurrentWidget(doodle.workspace)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())

            viewer.map_view_button.click()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            # 3. Manual Ctrl+I peek + re-hide while on a folded page preserves global open preference on Map & unfold
            viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())
            viewer.inspector_button.click()  # user peeks open on folded Doodle
            self.assertTrue(viewer.inspector_button.isChecked())
            viewer.inspector_button.click()  # user re-hides on folded Doodle
            self.assertFalse(viewer.inspector_button.isChecked())
            viewer.map_view_button.click()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            # Unfolding Doodle after a peek + re-hide also restores the open inspector preference
            viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())
            doodle.set_side_panels_folded(False)
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())
            doodle.set_side_panels_folded(True)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())

            # 4. Narrow <720 px window with replay badge & fold button simultaneously visible
            win.resize(680, 560)
            viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            doodle.workspace.canvas.set_replay_mode(True)
            self.app.processEvents()
            self.assertGreaterEqual(
                doodle.workspace.canvas.fold_panels_button.width(),
                doodle.workspace.canvas.fold_panels_button.sizeHint().width(),
            )
            win.close()

    def test_participant_anchor_isolation_zero_eeg_hold_calibration_stall_disconnect_and_space_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            win, sink, viewer = self._new_viewer(Path(td))
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            ws = runner.workspace
            assert ws is not None

            # 1. Zero-EEG startup hold: starting a trial before any EEG arrives must NOT accumulate fake distance
            self.assertEqual(MIN_STAGE_ESTIMATES, 3)
            ws.start_condition("without_aid", duration_s=1.0)
            for _ in range(5):
                ws._last_tick_mono_s = time.monotonic() - 0.08
                ws.step_ui(buffer=sink)
            self.assertFalse(ws.engine.signal_ok)
            self.assertEqual(ws.engine.distance_m, 0.0)
            self.assertEqual(ws.engine.elapsed_active_s, 0.0)
            ws.stop_active_trial()

            # 2. Uncalibrated participant reset: P2 must NOT inherit P1's custom anchors
            cal_p1 = RingCalibrationResult(
                channel_mode="posterior_mean",
                cal_mode="dual_20s",
                p_low_uv2=20.0,
                p_high_uv2=80.0,
                ring_in_uv2=30.4,
                ring_out_uv2=64.9,
                n_low_estimates=40,
                n_high_estimates=40,
            )
            ws.store.record_calibration("P1", cal_p1)
            ws.select_participant("P1")
            self.assertAlmostEqual(ws.engine.p_low_uv2, 20.0)
            self.assertAlmostEqual(ws.engine.p_high_uv2, 80.0)
            self.assertEqual(ws.engine.channel_mode, "posterior_mean")

            p2_id = ws.select_next_new_participant()
            self.assertEqual(p2_id, "P2")
            self.assertIsNone(ws.engine.calibration)
            self.assertAlmostEqual(ws.engine.p_low_uv2, DEFAULT_P_LOW_UV2)
            self.assertAlmostEqual(ws.engine.p_high_uv2, DEFAULT_P_HIGH_UV2)

            ws.select_participant("P1")
            self.assertIsNotNone(ws.engine.calibration)
            self.assertAlmostEqual(ws.engine.p_low_uv2, 20.0)

            # 3. Calibration stream stall (>2.0 s) & Bluetooth disconnect hold
            eeg = np.zeros((250, 8), dtype=np.float32)
            tel = np.zeros((250, 9), dtype=np.float32)
            tel[:, 2] = 1.0
            tel[:, 7] = np.arange(250, dtype=np.float32)
            tel[:, 8] = 1.0
            sink.step({"eeg": eeg, "telemetry": tel})
            runner._on_tick()

            ws.toggle_calibration("quick_10s")
            self.assertTrue(ws.calibrator.active)
            ws._last_valid_frame_mono_s = time.monotonic() - 2.5  # simulate >2.0 s stream stall during calibration
            prog_before = ws.calibrator.overall_progress
            ws._last_tick_mono_s = time.monotonic() - 0.08
            ws.step_ui(buffer=sink)
            self.assertAlmostEqual(ws.calibrator.overall_progress, prog_before, places=6)
            self.assertFalse(ws.engine.signal_ok)
            ws.calibrator.cancel()
            ws.engine.set_calibrating(False)

            # Re-feed fresh valid data, start trial, then trigger Bluetooth disconnect
            tel2 = tel.copy()
            tel2[:, 7] = np.arange(250, 500, dtype=np.float32)
            sink.step({"eeg": eeg, "telemetry": tel2})
            runner._on_tick()
            ws.start_condition("with_aid", duration_s=5.0)
            ws._last_tick_mono_s = time.monotonic() - 0.05
            ws.step_ui(buffer=sink)
            d_live = ws.engine.distance_m
            self.assertGreater(d_live, 0.0)

            runner.on_connection_failed("RFCOMM link lost")
            self.assertFalse(ws.engine.signal_ok)
            ws._last_tick_mono_s = time.monotonic() - 0.08
            ws.step_ui(buffer=sink)
            self.assertAlmostEqual(ws.engine.distance_m, d_live, places=6)

            # 4. Key_Space ShortcutOverride accepted on focused workspace controls
            ws.without_aid_button.setFocus()
            ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ")
            QApplication.sendEvent(ws.without_aid_button, ev)
            self.assertTrue(ev.isAccepted())
            win.close()

    def test_late_mount_recording_and_post_finish_inflight_worker_unload_enrichment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            win, sink, viewer = self._new_viewer(td_path)

            # Start recording BEFORE mounting AlphaRingRunnerPlugin (late-mount path)
            rec_file = td_path / "late_mount_inflight.gteg"
            self.assertTrue(viewer.recording.start_to(rec_file, overwrite=True))

            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            ws = runner.workspace
            assert ws is not None

            eeg = np.zeros((500, 8), dtype=np.float32)
            tel = np.zeros((500, 9), dtype=np.float32)
            tel[:, 2] = 1.0
            tel[:, 7] = np.arange(500, dtype=np.float32)
            tel[:, 8] = 1.0
            sink.step({"eeg": eeg, "telemetry": tel})
            runner._on_tick()

            # Start warmup, then switch directly to without_aid (must log TRIAL_ABORT + TRIAL_START)
            ws.start_condition("warmup", duration_s=5.0)
            ws.start_condition("without_aid", duration_s=0.5)
            for _ in range(10):
                ws._last_tick_mono_s = time.monotonic() - 0.08
                ws.step_ui(buffer=sink)

            # Call finish() FIRST (spawning _SaveRecording worker), THEN immediately unload plugin!
            viewer.recording.finish()
            self.assertTrue(viewer.plugin_host.unload_plugin("alpha_ring_runner"))

            deadline = time.monotonic() + 10.0
            while viewer.recording.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)

            saved = read_gteg(rec_file, verify_checksums=True)
            self.assertIn("alpha_ring_runner", saved.manifest)
            phases = [ev.get("phase") for ev in saved.events]
            self.assertIn("TRIAL_ABORT", phases)
            self.assertIn("TRIAL_START", phases)
            self.assertIn("TRIAL_COMPLETE", phases)
            self.assertEqual(phases.count("TRIAL_COMPLETE"), 1)
            win.close()

    def test_step_size_invariant_pulse_duration_boost_intervals_overshoot_and_end_boundary(self) -> None:
        # Blocker A2: 60.0 s trial must yield step-size-invariant distance, boost_time_s, and boost_intervals
        summaries = []
        for dt in (0.002, 0.016, 0.25):
            eng = AlphaRingRunnerEngine(boost_mode="pulse")
            eng.set_direct_radius_for_test(0.60)
            eng.start_trial("with_aid", participant_id="P1", duration_s=60.0, mono_s=0.0)
            while eng.trial_running:
                eng.step(dt, max_step_s=0.5)
            s = eng.last_completed_trial
            assert s is not None
            interval_sum = sum(t1 - t0 for t0, t1 in s.boost_intervals)
            self.assertAlmostEqual(s.boost_time_s, interval_sum, places=7)
            expected_dist = (
                BASE_SPEED_MPS * (s.duration_active_s - s.boost_time_s)
                + BOOST_SPEED_MPS * s.boost_time_s
            )
            self.assertAlmostEqual(s.distance_m, expected_dist, places=6)
            self.assertEqual(len(s.boost_intervals), s.boost_pulse_count)
            summaries.append(s)

        for s in summaries[1:]:
            self.assertEqual(s.boost_pulse_count, summaries[0].boost_pulse_count)
            self.assertAlmostEqual(s.boost_time_s, summaries[0].boost_time_s, places=6)
            self.assertAlmostEqual(s.distance_m, summaries[0].distance_m, places=5)

        # Overshoot cutoff sub-step invariance: interval closes at exact cutoff instant
        cutoff_summaries = []
        for dt in (0.005, 0.12):
            eng = AlphaRingRunnerEngine(boost_mode="pulse")
            eng.set_direct_radius_for_test(0.60)
            eng.start_trial("with_aid", participant_id="P1", duration_s=4.0, mono_s=0.0)
            # Advance to trigger pulse at t = 0.10 s, then saturate into overshoot (0.92 >= 0.84)
            t_sim = 0.0
            while eng.trial_running:
                if t_sim >= PULSE_TRIGGER_DWELL_S - 1e-9:
                    eng.set_direct_radius_for_test(0.92)
                step_dt = min(dt, max(1e-4, PULSE_TRIGGER_DWELL_S - t_sim)) if t_sim < PULSE_TRIGGER_DWELL_S - 1e-9 else dt
                eng.step(step_dt, max_step_s=0.5)
                t_sim = eng.elapsed_active_s
            sc = eng.last_completed_trial
            assert sc is not None
            self.assertEqual(sc.boost_pulse_count, 1)
            self.assertEqual(len(sc.boost_intervals), 1)
            self.assertAlmostEqual(sc.boost_time_s, PULSE_OVERSHOOT_CUTOFF_DWELL_S, places=6)
            self.assertAlmostEqual(
                sc.boost_intervals[0][1] - sc.boost_intervals[0][0],
                PULSE_OVERSHOOT_CUTOFF_DWELL_S,
                places=6,
            )
            cutoff_summaries.append(sc)
        self.assertAlmostEqual(cutoff_summaries[0].distance_m, cutoff_summaries[1].distance_m, places=6)

        # End-of-trial trigger boundary: reaching PULSE_TRIGGER_DWELL_S right at target_duration_s must NOT fire phantom pulse
        eng_end = AlphaRingRunnerEngine(boost_mode="pulse")
        eng_end.set_direct_radius_for_test(0.20)
        eng_end.start_trial("with_aid", participant_id="P1", duration_s=1.0, mono_s=0.0)
        eng_end.step(0.90, max_step_s=1.0)
        eng_end.set_direct_radius_for_test(0.60)
        evs_end = eng_end.step(0.10, max_step_s=1.0)  # dwell hits 0.10 s at exact t = 1.00 s trial end!
        self.assertFalse(any(e["phase"] == "BOOST_PULSE" for e in evs_end))
        s_end = eng_end.last_completed_trial
        assert s_end is not None
        self.assertEqual(s_end.boost_pulse_count, 0)
        self.assertEqual(s_end.boost_intervals, ())

    def test_quick_cal_duration_constant_dynamic_range_floor_and_ulp_boundaries(self) -> None:
        # Blocker A4: QUICK_CAL_DURATION_S wired into DualAnchorCalibrator & used_dynamic_range_floor preserved
        import plugins.alpha_ring_runner.engine as eng_mod

        with (
            patch.object(eng_mod, "QUICK_CAL_DURATION_S", 4.0),
            patch.object(eng_mod, "DUAL_STAGE_DURATION_S", 10.0),
            patch.object(eng_mod, "QUICK_CAL_RATIO", 1.10),  # < MIN_ANCHOR_RATIO (1.35) -> triggers dynamic range floor!
        ):
            cal = DualAnchorCalibrator()
            cal.start(0.0, channel_mode="oz", cal_mode="quick_10s")
            self.assertAlmostEqual(cal.stage_duration_s, 4.0, places=6)
            self.assertAlmostEqual(cal.total_duration_s, 4.0, places=6)
            res = None
            t = 0.0
            for idx in range(50):
                t += 0.10
                _p, res = cal.update(t, [_make_estimate(idx, 6.0, mono_s=t)], True)
                if res is not None:
                    break
            assert res is not None
            self.assertAlmostEqual(t, 4.0, places=4)
            self.assertTrue(res.used_dynamic_range_floor)
            self.assertFalse(res.used_fallback)

            cal.start(10.0, channel_mode="oz", cal_mode="dual_20s")
            self.assertAlmostEqual(cal.stage_duration_s, 10.0, places=6)
            self.assertAlmostEqual(cal.total_duration_s, 20.0, places=6)

        # Nit A10: IEEE-754 ULP round-trip on ring_band_uv2 -> compute_normalized_radius -> classify_ring_zone
        for i in range(1, 60):
            for j in range(i + 1, 80):
                lo, hi = i * 0.37, j * 0.53
                pin, pout = ring_band_uv2(lo, hi)
                self.assertEqual(classify_ring_zone(compute_normalized_radius(pin, lo, hi)), "in_ring")
                self.assertEqual(classify_ring_zone(compute_normalized_radius(pout, lo, hi)), "in_ring")

    def test_package_lazy_exports_public_colormap_and_replay_material_tokens(self) -> None:
        # Major A8, Major C2, Nit C6, Nit A10
        import plugins.alpha_ring_runner as arr
        import plugins.alpha_ring_runner.canvas_widgets as cw_mod
        import plugins.alpha_ring_runner.engine as eng_mod
        import plugins.alpha_ring_runner.experiment_store as st_mod
        import plugins.alpha_ring_runner.plugin as pl_mod
        import plugins.alpha_ring_runner.spectrogram_buffer as sb_mod
        import plugins.alpha_ring_runner.workspace as ws_mod
        from eeg_materials import material_tokens

        expected_all = sorted(
            set(eng_mod.__all__)
            | set(sb_mod.__all__)
            | set(st_mod.__all__)
            | set(cw_mod.__all__)
            | set(ws_mod.__all__)
            | set(pl_mod.__all__)
        )
        self.assertEqual(arr.__all__, expected_all)
        for sym in ("CAL_SKIP_INITIAL_S", "SPEC_OVERLAP", "DEFAULT_SPAN_S", "PSD_DB_FLOOR", "REPLAY_BADGE_TEXT"):
            self.assertIn(sym, arr.__all__)
            self.assertIsNotNone(getattr(arr, sym))

        cw_src = Path(cw_mod.__file__).read_text(encoding="utf-8")
        self.assertNotIn("_matlab_jet_rgb", cw_src)
        for mod_obj in (st_mod, cw_mod, ws_mod, pl_mod):
            self.assertNotIn("if __package__:", Path(mod_obj.__file__).read_text(encoding="utf-8"))

        # Verify RunnerTrackWidget & AlphaRingRunnerWorkspace replay badges use material_tokens replayFill/replayInk
        rw = cw_mod.RunnerTrackWidget()
        for light in (False, True):
            rw.set_light(light)
            rw.update_runner({"participant_id": "P1", "phase": "idle"}, replay_mode=True)
            toks = material_tokens(light)
            self.assertIn(toks["replayFill"], rw.condition_badge.styleSheet())
            self.assertIn(toks["replayInk"], rw.condition_badge.styleSheet())

        # Verify PairedComparisonChartWidget zero-delta (dm == 0.0) aligns with n_improved == 0
        store = ExperimentStore(("P1",))
        eng0 = AlphaRingRunnerEngine()
        eng0.start_trial("without_aid", participant_id="P1", duration_s=1.0)
        eng0.step(1.0, max_step_s=1.0)
        s_wo = eng0.last_completed_trial
        eng0.start_trial("with_aid", participant_id="P1", duration_s=1.0)
        eng0.step(1.0, max_step_s=1.0)
        s_wi = eng0.last_completed_trial
        assert s_wo is not None and s_wi is not None
        store.record_trial(s_wo)
        store.record_trial(s_wi)
        stats = store.compute_group_stats()
        self.assertEqual(stats.n_paired, 1)
        self.assertEqual(stats.n_improved, 0)
        chart = cw_mod.PairedComparisonChartWidget()
        chart.resize(280, 140)
        chart.set_comparison_data(store.records, stats)
        img = QImage(chart.size(), QImage.Format.Format_ARGB32_Premultiplied)
        chart.render(img)

    def test_frozen_spectrogram_short_trial_prehold_stall_alignment_and_uint32_counters(self) -> None:
        # Major A5: no 4.0 s floor shift on short trials, pre-hold stall alignment, and uint32 counter contiguity
        fs = 250.0
        spec = PulseSpectrogramBuffer(span_s=30.0, sampling_rate=fs, channel_mode="oz")

        # 5.0 s pre-trial idle 20 Hz beta, then begin_trial() and 2.0 s (< 4.0 s!) active 10 Hz alpha burst
        n_pre = int(5.0 * fs)
        t_pre = np.arange(n_pre, dtype=np.float64) / fs
        eeg_pre = np.zeros((n_pre, 8), dtype=np.float32)
        eeg_pre[:, 6] = (4.0 * np.sin(2.0 * np.pi * 20.0 * t_pre)).astype(np.float32)
        tel_pre = np.ones((n_pre, 9), dtype=np.float64)
        tel_pre[:, 7] = np.arange(n_pre, dtype=np.float64)
        spec.push_frame(eeg_pre, tel_pre)

        spec.begin_trial()
        n_act = int(2.0 * fs)
        t_act = np.arange(n_act, dtype=np.float64) / fs
        eeg_act = np.zeros((n_act, 8), dtype=np.float32)
        eeg_act[:, 6] = (24.0 * np.sin(2.0 * np.pi * 10.0 * t_act)).astype(np.float32)
        tel_act = np.ones((n_act, 9), dtype=np.float64)
        tel_act[:, 7] = np.arange(n_pre, n_pre + n_act, dtype=np.float64)
        spec.push_frame(eeg_act, tel_act, trial_elapsed_s=0.0)

        frozen_short = spec.freeze_completed_trial(
            duration_s=2.0,
            boost_intervals=((0.10, 1.50),),
            label="Short 2s Trial",
        )
        self.assertAlmostEqual(frozen_short.span_s, 2.0, places=6)
        self.assertGreater(len(frozen_short.times_s), 15)
        self.assertGreaterEqual(float(frozen_short.times_s[0]), 0.0)
        self.assertLessEqual(float(frozen_short.times_s[-1]), 2.0)
        # Active 2.0 s window was pure 10 Hz alpha, NOT pre-trial 20 Hz beta
        self.assertGreater(float(np.nanmedian(frozen_short.alpha_band_uv2)), 100.0)

        # Pre-hold 1.5 s stream stall mid-trial: 2.0 s clean -> 1.5 s stall (elapsed jumps to 3.5 s) -> 2.0 s clean
        spec.reset()
        spec.begin_trial()
        n_2s = int(2.0 * fs)
        tel_a = np.ones((n_2s, 9), dtype=np.float64)
        tel_a[:, 7] = np.arange(0, n_2s, dtype=np.float64)
        spec.push_frame(eeg_act, tel_a, trial_elapsed_s=0.0)

        tel_b = np.ones((n_2s, 9), dtype=np.float64)
        tel_b[:, 7] = np.arange(n_2s, 2 * n_2s, dtype=np.float64)
        spec.push_frame(eeg_act, tel_b, trial_elapsed_s=3.5)  # 1.5 s pre-hold stall!
        frozen_stall = spec.freeze_completed_trial(duration_s=5.5, boost_intervals=((3.6, 5.0),), label="Stall Trial")
        self.assertAlmostEqual(frozen_stall.span_s, 5.5, places=6)
        # Gap seam separates [0..2.0 s] and [3.5..5.5 s] with NaN STFT columns in the stall gap
        self.assertTrue(np.isnan(frozen_stall.psd_db).any())
        finite_times = frozen_stall.times_s[np.isfinite(frozen_stall.alpha_band_uv2)]
        self.assertTrue(np.any(finite_times < 1.6))
        self.assertTrue(np.any(finite_times > 3.9))

        # Counter contiguity: 0xFFFF -> 0 is NOT a valid uint32 rollover (must insert NaN gap),
        # whereas exact uint32 0xFFFFFFFF -> 0 IS contiguous (zero NaN gap)!
        spec_u16 = PulseSpectrogramBuffer(span_s=6.0, sampling_rate=fs)
        n_w = 300
        tel_u16 = np.ones((n_w, 9), dtype=np.float64)
        tel_u16[:150, 7] = np.arange(0xFFFF - 149, 0xFFFF + 1, dtype=np.float64)
        tel_u16[150:, 7] = np.arange(0, 150, dtype=np.float64)
        spec_u16.push_frame(np.ones((n_w, 8), dtype=np.float32), tel_u16)
        snap_u16 = spec_u16.compute_live_snapshot(window_s=4.0, force=True)
        self.assertTrue(np.isnan(snap_u16.psd_db).any())

        spec_u32 = PulseSpectrogramBuffer(span_s=6.0, sampling_rate=fs)
        tel_u32 = np.ones((n_w, 9), dtype=np.float64)
        tel_u32[:150, 7] = np.arange(0xFFFFFFFF - 149, 0xFFFFFFFF + 1, dtype=np.float64)
        tel_u32[150:, 7] = np.arange(0, 150, dtype=np.float64)
        t_w = np.arange(n_w, dtype=np.float64) / fs
        eeg_w = np.zeros((n_w, 8), dtype=np.float32)
        eeg_w[:, 6] = (10.0 * np.sin(2.0 * np.pi * 10.0 * t_w)).astype(np.float32)
        spec_u32.push_frame(eeg_w, tel_u32)
        snap_u32 = spec_u32.compute_live_snapshot(window_s=4.0, force=True)
        self.assertGreater(len(snap_u32.times_s), 0)
        self.assertFalse(np.isnan(snap_u32.psd_db).any())

    def test_cross_participant_mode_anchors_cal_stage2_note_session_metrics_and_artifact_order(self) -> None:
        # Blocker A3, Major A6, Major A7
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            win, sink, viewer = self._new_viewer(td_path)
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            ws = runner.workspace
            assert ws is not None

            # 1. Blocker A3: set_anchors resets _has_alpha_reading & unwarmed step() cannot score in_ring or BOOST
            ws.engine.set_direct_radius_for_test(0.60)
            ws.engine.set_anchors(5.0, 20.0)
            self.assertFalse(ws.engine._has_alpha_reading)
            self.assertIsNone(ws.engine.snapshot()["alpha_uv2"])
            ws.engine._live_radius_norm = 0.60  # even if radius field were inside [R_IN, R_OUT] while unwarmed
            ws.engine.start_trial("with_aid", participant_id="P1", duration_s=0.5, mono_s=0.0)
            evs_unwarmed = ws.engine.step(0.5, max_step_s=1.0)
            self.assertFalse(any(e["phase"] == "BOOST_PULSE" for e in evs_unwarmed))
            s_unw = ws.engine.last_completed_trial
            assert s_unw is not None
            self.assertEqual(s_unw.in_zone_time_s, 0.0)
            self.assertEqual(s_unw.boost_pulse_count, 0)

            # Cross-participant _mode_anchors isolation across channel switches:
            # P1 calibrates Oz (5..15), P2 calibrates posterior_mean (30..120), switch back to P1 -> switch to posterior_mean!
            cal_p1_oz = RingCalibrationResult("oz", "dual_20s", 5.0, 15.0, 6.8, 12.6, 40, 40)
            cal_p2_pm = RingCalibrationResult("posterior_mean", "dual_20s", 30.0, 120.0, 45.7, 97.4, 40, 40)
            ws.store.record_calibration("P1", cal_p1_oz)
            ws.store.record_calibration("P2", cal_p2_pm)
            ws.select_participant("P2")
            self.assertEqual(ws.engine.channel_mode, "posterior_mean")
            self.assertAlmostEqual(ws.engine.p_low_uv2, 30.0)

            # Feed 500 samples for P2 so P2 populates tracker, spectrogram & live readings
            t500 = np.arange(500, dtype=np.float64) / 250.0
            eeg500 = np.zeros((500, 8), dtype=np.float32)
            eeg500[:, 5:8] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t500))[:, None].astype(np.float32)
            tel500 = np.zeros((500, 9), dtype=np.float32)
            tel500[:, 2] = 1.0
            tel500[:, 7] = np.arange(500, dtype=np.float32)
            tel500[:, 8] = 1.0
            sink.step({"eeg": eeg500, "telemetry": tel500})
            runner._on_tick()
            self.assertIsNotNone(ws.engine.snapshot()["alpha_uv2"])
            self.assertGreater(ws.tracker.buffer_fill, 0)
            self.assertGreater(ws.spectrogram.total_samples, 0)

            # Switch back to P1 -> flushes P2 buffers/readings AND wipes P2's posterior_mean _mode_anchors!
            ws.select_participant("P1")
            self.assertEqual(ws.engine.channel_mode, "oz")
            self.assertAlmostEqual(ws.engine.p_low_uv2, 5.0)
            self.assertEqual(ws.tracker.buffer_fill, 0)
            self.assertEqual(ws.spectrogram.total_samples, 0)
            self.assertIsNone(ws.engine.snapshot()["alpha_uv2"])
            ws.set_channel_mode("posterior_mean")
            self.assertIsNone(ws.engine.calibration)
            self.assertAlmostEqual(ws.engine.p_low_uv2, DEFAULT_P_LOW_UV2)
            self.assertAlmostEqual(ws.engine.p_high_uv2, DEFAULT_P_HIGH_UV2)
            ws.set_channel_mode("oz")

            # 2. Major A7: DualAnchorCalibrator Stage 1 -> Stage 2 updates ws.status_note to EYES CLOSED
            tel_next = tel500.copy()
            tel_next[:, 7] = np.arange(500, 1000, dtype=np.float32)
            sink.step({"eeg": eeg500, "telemetry": tel_next})
            runner._on_tick()
            ws.toggle_calibration("dual_20s")
            self.assertIn("EYES OPEN", ws.status_note.text().upper())
            for _ in range(25):  # 25 * 0.45 s > 10.0 s Stage 1
                ws.calibrator._last_mono_s = time.monotonic() - 0.45
                ws._last_tick_mono_s = time.monotonic() - 0.05
                ws.step_ui(buffer=sink)
                if ws.calibrator.stage == "high_anchor":
                    break
            self.assertEqual(ws.calibrator.stage, "high_anchor")
            self.assertIn("CLOSE EYES", ws.status_note.text().upper())
            ws.calibrator.cancel()
            ws.engine.set_calibrating(False)

            # 3. Major A6: Artifact frame applies guard BEFORE apply_alpha_estimate (ignores artifact estimate)
            ws.start_condition("with_aid", duration_s=10.0)
            r_clean_before = ws.engine.live_radius_norm
            n_trial_samples_before = len(ws.engine._trial_alpha_samples)
            bad_eeg = np.full((25, 8), 749000.0, dtype=np.float32)  # ADC rail clipping!
            bad_tel = np.zeros((25, 9), dtype=np.float32)
            bad_tel[:, 2] = 1.0
            bad_tel[:, 7] = np.arange(1000, 1025, dtype=np.float32)
            bad_tel[:, 8] = 1.0
            sink.step({"eeg": bad_eeg, "telemetry": bad_tel})
            runner._on_tick()
            self.assertFalse(ws.engine.signal_ok)
            self.assertEqual(len(ws.engine._trial_alpha_samples), n_trial_samples_before)
            self.assertAlmostEqual(ws.engine.live_radius_norm, r_clean_before, places=6)
            ws.stop_active_trial()

            # 4. Major A6: Session-scoped manifest metrics (pre-recording estimates/dropouts excluded)
            #    + TRIAL_ABORT recorded when entering .gteg replay mid-recording + _replay_engine reset
            pre_ests = ws.tracker.estimate_count
            pre_resets = ws.tracker.bt_reset_count
            self.assertGreater(pre_ests, 0)

            rec_scoped = td_path / "session_scoped.gteg"
            self.assertTrue(viewer.recording.start_to(rec_scoped, overwrite=True))
            clean_tel = np.zeros((550, 9), dtype=np.float32)
            clean_tel[:, 2] = 1.0
            clean_tel[:, 7] = np.arange(2000, 2550, dtype=np.float32)  # 1 counter jump from 1024 -> 2000
            clean_tel[:, 8] = 1.0
            clean_eeg = np.zeros((550, 8), dtype=np.float32)
            t550 = np.arange(550, dtype=np.float64) / 250.0
            clean_eeg[:, 5:8] = (14.0 * np.sin(2.0 * np.pi * 10.0 * t550))[:, None].astype(np.float32)
            sink.step({"eeg": clean_eeg, "telemetry": clean_tel})
            runner._on_tick()

            ws.start_condition("without_aid", duration_s=10.0)
            # Simulate entering host .gteg replay mid-recording -> must record TRIAL_ABORT & reset _replay_engine!
            ws._replay_engine.set_direct_radius_for_test(0.75)
            sink.begin_replay()  # host buffer enters replay
            try:
                runner._on_tick()
                self.assertTrue(ws.replay_active)
                self.assertFalse(ws._replay_engine._has_alpha_reading)
                self.assertIsNone(ws._replay_engine.snapshot()["alpha_uv2"])
            finally:
                sink.end_replay()
            runner._on_tick()
            self.assertFalse(ws.replay_active)

            viewer.recording.finish()
            deadline = time.monotonic() + 10.0
            while viewer.recording.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)

            saved_scoped = read_gteg(rec_scoped, verify_checksums=True)
            arr_scoped = saved_scoped.manifest["alpha_ring_runner"]
            # Only the 3 estimates (at 500, 525, 550) emitted DURING recording are reported, NOT pre_ests!
            self.assertEqual(arr_scoped["alpha_10hz_estimates"], 3)
            self.assertLess(arr_scoped["dropout_resets"], pre_resets + 3)
            abort_events = [e for e in saved_scoped.events if e.get("phase") == "TRIAL_ABORT"]
            self.assertEqual(len(abort_events), 1)
            win.close()

    def test_late_mount_sample_index_worker_thread_widget_safety_and_failed_save_retry(self) -> None:
        # Blocker A1, Major A6 (late-mount sample_index), Major C3 (SDK snapshot_provider retry & GC)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            win, sink, viewer = self._new_viewer(td_path)

            # 1. Start recording & record 300 samples BEFORE mounting AlphaRingRunnerPlugin
            rec_first = td_path / "late_idx_first.gteg"
            self.assertTrue(viewer.recording.start_to(rec_first, overwrite=True))
            eeg300 = np.zeros((300, 8), dtype=np.float32)
            tel300 = np.zeros((300, 9), dtype=np.float32)
            tel300[:, 2] = 1.0
            tel300[:, 7] = np.arange(300, dtype=np.float32)
            tel300[:, 8] = 1.0
            sink.step({"eeg": eeg300, "telemetry": tel300})
            self.assertEqual(sink.recorder.sample_count, 300)

            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            ws = runner.workspace
            assert ws is not None
            self.assertEqual(ws._latest_rec_sample_idx, 300)

            ws.start_condition("warmup", duration_s=5.0)
            ws.stop_active_trial()

            # 2. Verify _capture_recording_snapshot called from a background thread NEVER mutates Qt widgets
            #    even when pending raw frames complete an active calibration!
            ws.toggle_calibration("quick_10s")
            ws.calibrator._stage_elapsed_s = ws.calibrator.stage_duration_s - 0.01
            ws.calibrator._last_mono_s = time.monotonic() - 0.05
            eeg50 = np.zeros((50, 8), dtype=np.float32)
            tel50 = np.zeros((50, 9), dtype=np.float32)
            tel50[:, 2] = 1.0
            tel50[:, 7] = np.arange(300, 350, dtype=np.float32)
            tel50[:, 8] = 1.0
            sink.step({"eeg": eeg50, "telemetry": tel50})
            sink.flush_raw_listeners(timeout=2.0)

            bg_widget_errors: list[str] = []
            orig_set_text = ws.status_note.setText
            orig_set_enabled = ws.calibrate_dual_button.setEnabled

            def _guarded_set_text(txt: str) -> None:
                if threading.current_thread() is not threading.main_thread():
                    bg_widget_errors.append(f"status_note.setText on {threading.current_thread().name}")
                orig_set_text(txt)

            def _guarded_set_enabled(flag: bool) -> None:
                if threading.current_thread() is not threading.main_thread():
                    bg_widget_errors.append(f"setEnabled on {threading.current_thread().name}")
                orig_set_enabled(flag)

            # 3. Simulate in-flight save failure (OSError in recorder.stop) + unload + GC + retry save!
            entered_stop = threading.Event()
            release_stop = threading.Event()
            orig_stop = sink.recorder.stop
            fail_first = [True]

            def _fail_once_stop(*a: object, **kw: object) -> object:
                if fail_first[0]:
                    fail_first[0] = False
                    entered_stop.set()
                    release_stop.wait(timeout=5.0)
                    raise OSError("Simulated disk full for Runner")
                return orig_stop(*a, **kw)

            # Prevent main-thread on_sealed from draining so background thread exercises pure-DSP drain!
            sink.recorder.stop = _fail_once_stop  # type: ignore[method-assign]
            try:
                with (
                    patch.object(ws.status_note, "setText", side_effect=_guarded_set_text),
                    patch.object(ws.calibrate_dual_button, "setEnabled", side_effect=_guarded_set_enabled),
                ):
                    bg_res: list[object] = []
                    # Test pure-DSP drain directly on a non-GUI Python thread first
                    t_worker = threading.Thread(
                        target=lambda: runner._drain_stream_now(sync_ui=False) or bg_res.append("ok"),
                        name="NonGuiWorkerProbe",
                    )
                    t_worker.start()
                    t_worker.join(timeout=5.0)
                    self.assertEqual(bg_res, ["ok"])
                    self.assertEqual(bg_widget_errors, [])
                    # Main thread reconciles pending calibration UI cleanly on next step_ui
                    ws.step_ui(buffer=sink)
                    self.assertIn("Calibrated", ws.status_note.text())

                    viewer.recording.finish()
                    self.assertTrue(entered_stop.wait(timeout=5.0))
                    ws_ref = weakref.ref(ws)
                    del ws
                    self.assertTrue(viewer.plugin_host.unload_plugin("alpha_ring_runner"))
                    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                    self.app.processEvents()
                    gc.collect()
                    self.assertIsNone(ws_ref())

                    release_stop.set()
                    deadline = time.monotonic() + 10.0
                    while viewer.recording.worker is not None and time.monotonic() < deadline:
                        self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
                    self.assertTrue(sink.recorder.pending)
                    self.assertEqual(len(viewer.recording._post_save_enrichers), 1)

                    retry_file = td_path / "late_idx_retry.gteg"
                    viewer.recording.finish(retry_file, overwrite=True)
                    deadline = time.monotonic() + 10.0
                    while viewer.recording.worker is not None and time.monotonic() < deadline:
                        self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            finally:
                sink.recorder.stop = orig_stop  # type: ignore[method-assign]

            self.assertEqual(bg_widget_errors, [])
            self.assertEqual(viewer.recording._post_save_enrichers, [])
            saved_retry = read_gteg(retry_file, verify_checksums=True)
            self.assertIn("alpha_ring_runner", saved_retry.manifest)
            trial_starts = [e for e in saved_retry.events if e.get("phase") == "TRIAL_START"]
            self.assertEqual(len(trial_starts), 1)
            self.assertEqual(trial_starts[0]["sample_index"], 300)
            win.close()

    def test_manual_ctrl_i_persists_across_tab_switches_and_doodle_path_dedup_and_stream_sync(self) -> None:
        # Major B6, Major B7, Major C4, Nit B13, Nit B14
        with tempfile.TemporaryDirectory() as td:
            win, _sink, viewer = self._new_viewer(Path(td))
            doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            doodle.workspace._tick_timer.stop()
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            self.app.processEvents()

            # 1. Major B6 & Major C4: Fold Doodle, manually press Ctrl+I to open inspector,
            #    switch to Map -> folded Runner -> back to Doodle: manual Ctrl+I override MUST persist!
            viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            doodle.set_side_panels_folded(True)
            self.assertFalse(viewer.inspector_button.isChecked())

            viewer.inspector_button.click()  # manual Ctrl+I override -> OPEN on folded Doodle!
            self.assertTrue(viewer.inspector_button.isChecked())

            viewer.map_view_button.click()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            # Fold Runner (no manual override on Runner -> inspector hides on Runner)
            runner.activate_page()
            runner.workspace.set_side_panels_folded(True)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())

            # Return to Doodle via BOTH activate_page() and pages.setCurrentWidget() -> stays OPEN!
            doodle.activate_page()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            viewer.map_view_button.click()
            self.app.processEvents()
            viewer.pages.setCurrentWidget(doodle.workspace)
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            # Explicit fold toggle on Doodle clears the manual override and re-hides the inspector
            doodle.toggle_side_panels()  # unfold
            self.assertTrue(viewer.inspector_button.isChecked())
            doodle.toggle_side_panels()  # re-fold -> hides inspector!
            self.assertFalse(viewer.inspector_button.isChecked())

            # 2. Major B7: load_external_plugin_file self-deduplicates src/nf_doodle_plugin.py
            dedup = doodle.load_external_plugin_file(WORKSPACE_DIR / "src" / "nf_doodle_plugin.py")
            self.assertIs(dedup, doodle)

            # 3. Nit B13: seek_archive_time syncs stream tone="replay" and viewer._last_reading
            fixture_gteg = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"
            doodle.load_archive_for_render(fixture_gteg, path=fixture_gteg)
            doodle.seek_archive_time(0.2)
            self.assertEqual(viewer.stream.text(), "REPLAY (.gteg)")
            self.assertEqual(viewer.stream.property("tone"), "replay")
            self.assertEqual(viewer._last_reading[0], "REPLAY (.gteg)")

            doodle.workspace.exit_replay_mode()
            doodle.set_deterministic_render_mode(False)
            viewer.refresh(force=True)
            self.assertNotEqual(viewer.stream.text(), "REPLAY (.gteg)")
            win.close()

    def test_three_plugin_fold_override_isolation_with_global_closed_and_rapid_popout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            win, _sink, viewer = self._new_viewer(Path(td))
            doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            doodle.workspace._tick_timer.stop()
            calm = viewer.plugin_host.open_plugin("alpha_calm_trainer", activate=True)
            for t in calm._owned_timers:
                t.stop()
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()

            # Close inspector globally on Map first (_user_wants_inspector_open = False)
            viewer.map_view_button.click()
            self.app.processEvents()
            viewer.inspector_button.setChecked(False)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())

            # Fold both Runner and Doodle
            runner.activate_page()
            runner.workspace.set_side_panels_folded(True)
            doodle.activate_page()
            doodle.set_side_panels_folded(True)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())

            # Manually press Ctrl+I to open inspector ONLY on folded Runner
            runner.activate_page()
            self.app.processEvents()
            viewer.inspector_button.click()
            self.assertTrue(viewer.inspector_button.isChecked())

            # Rapidly pop out and dock Doodle while Runner has manual override
            for _ in range(3):
                pop = doodle.pop_out()
                self.assertIsNotNone(pop)
                self.app.processEvents()
                doodle.dock_in_viewer()
                self.app.processEvents()

            # On folded Doodle (no override), inspector must be hidden; switching Doodle -> Calm -> Map
            # must NOT corrupt Map's global closed preference (`False`) with Runner's override (`True`)!
            self.assertFalse(viewer.inspector_button.isChecked())
            calm.activate_page()
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())
            viewer.map_view_button.click()
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())

            # Returning to Runner restores Runner's per-page manual open override, and unfolding Runner keeps it open
            runner.activate_page()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())
            runner.workspace.toggle_side_panels()  # unfold active overridden page -> keeps inspector open
            self.app.processEvents()
            self.assertFalse(runner.workspace.side_panels_folded)
            self.assertTrue(viewer.inspector_button.isChecked())
            win.close()

    def test_replay_generation_isolation_burst_stft_alignment_hold_boost_and_sdk_detach_order(self) -> None:
        from PySide6.QtWidgets import QWidget
        from eeg_plugin_sdk import BaseViewerPlugin, PluginContext, enrich_gteg_manifest_key

        # 1. Pure engine & calibrator guards: boost_active suppressed during SIGNAL HOLD & NaN timestamp guard
        cal_nan = DualAnchorCalibrator()
        cal_nan.start(1.0, channel_mode="oz", cal_mode="quick_10s")
        p_nan, r_nan = cal_nan.update(math.nan, (), True)
        self.assertEqual(p_nan, 0.0)
        self.assertIsNone(r_nan)
        self.assertAlmostEqual(cal_nan._last_mono_s or 0.0, 1.0, places=6)

        eng_hold = AlphaRingRunnerEngine(boost_mode="pulse")
        eng_hold.set_direct_radius_for_test(0.60)
        eng_hold.start_trial("with_aid", participant_id="P1", duration_s=5.0, mono_s=0.0)
        eng_hold.step(PULSE_TRIGGER_DWELL_S + 0.20)
        self.assertTrue(eng_hold.boost_active)
        eng_hold.apply_signal_status(_artifact_status(False, "motion"), mono_s=0.5)
        self.assertFalse(eng_hold.boost_active)
        self.assertFalse(eng_hold.snapshot()["boost_active"])
        eng_hold.apply_signal_status(_artifact_status(True), mono_s=1.0)
        self.assertTrue(eng_hold.boost_active)

        # 2. Pre-hold stall preserves `_last_counter` so post-stall packet drop still inserts NaN gap
        spec_stall = PulseSpectrogramBuffer(span_s=12.0, sampling_rate=250.0, channel_mode="oz")
        spec_stall.begin_trial()
        t300 = np.arange(300, dtype=np.float64) / 250.0
        eeg300 = np.zeros((300, 8), dtype=np.float32)
        eeg300[:, 6] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t300)).astype(np.float32)
        tel_s1 = np.ones((300, 9), dtype=np.float64)
        tel_s1[:, 7] = np.arange(0, 300, dtype=np.float64)
        spec_stall.push_frame(eeg300, tel_s1, trial_elapsed_s=0.0)

        tel_s2 = np.ones((10, 9), dtype=np.float64)
        tel_s2[:, 7] = np.arange(300, 310, dtype=np.float64)
        spec_stall.push_frame(eeg300[:10], tel_s2, trial_elapsed_s=2.0)  # >0.25 s pre-hold stall
        self.assertAlmostEqual(spec_stall._last_counter or -1.0, 309.0, places=6)

        tel_jump = np.ones((10, 9), dtype=np.float64)
        tel_jump[:, 7] = np.arange(360, 370, dtype=np.float64)  # +50 counter jump right after stall!
        before_samples = spec_stall.total_samples
        spec_stall.push_frame(eeg300[:10], tel_jump, trial_elapsed_s=2.04)
        # 10 valid samples + 1 explicit NaN gap marker == 11 appended samples
        self.assertEqual(spec_stall.total_samples - before_samples, 11)

        # 3. Contiguous >0.25 s multi-frame burst in workspace + concurrent replay entry/seek/exit during Stage 2 cal
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            win, sink, viewer = self._new_viewer(td_path)
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            ws = runner.workspace
            assert ws is not None

            # Feed initial 500 samples & start a 3.0 s trial, then simulate 0.40 s engine advance ahead of 10-frame burst
            t500 = np.arange(500, dtype=np.float64) / 250.0
            eeg500 = np.zeros((500, 8), dtype=np.float32)
            eeg500[:, 6] = (16.0 * np.sin(2.0 * np.pi * 10.0 * t500)).astype(np.float32)
            tel500 = np.zeros((500, 9), dtype=np.float32)
            tel500[:, 2] = 1.0
            tel500[:, 7] = np.arange(500, dtype=np.float32)
            tel500[:, 8] = 1.0
            sink.step({"eeg": eeg500, "telemetry": tel500})
            runner._on_tick()

            ws.start_condition("with_aid", duration_s=3.0)
            sink.step({"eeg": eeg500[:250], "telemetry": np.column_stack([
                np.zeros((250, 2), dtype=np.float32),
                np.ones((250, 1), dtype=np.float32),
                np.zeros((250, 4), dtype=np.float32),
                np.arange(500, 750, dtype=np.float32),
                np.ones((250, 1), dtype=np.float32),
            ])})
            runner._on_tick()
            ws.engine.step(1.40, max_step_s=2.0)  # elapsed_active_s = 1.40 s while spec is at 1.00 s (0.40 s burst!)
            for b_i in range(10):  # 10 contiguous 10-sample frames (100 samples = 0.40 s)
                c0 = 750 + b_i * 10
                tel10 = np.zeros((10, 9), dtype=np.float32)
                tel10[:, 2] = 1.0
                tel10[:, 7] = np.arange(c0, c0 + 10, dtype=np.float32)
                tel10[:, 8] = 1.0
                sink.step({"eeg": eeg500[b_i * 10 : (b_i + 1) * 10], "telemetry": tel10})
            runner._on_tick()
            live_snap = ws.spectrogram.compute_live_snapshot(window_s=4.0, force=True)
            self.assertGreater(len(live_snap.times_s), 10)
            self.assertFalse(np.isnan(live_snap.psd_db).any())
            self.assertAlmostEqual(ws.spectrogram._trial_sample_t, 1.40, places=4)
            ws.stop_active_trial()

            # Immediate visual widget reset on select_participant before step_ui ticks
            self.assertIsNotNone(ws.ring_widget._alpha_uv2)
            ws.select_participant("P2")
            self.assertIsNone(ws.ring_widget._alpha_uv2)
            self.assertIn("WARMUP", ws.signal_pill.text())

            # Start recording + Stage 1 -> Stage 2 calibration, enqueue live frame + replay entry + seek + replay exit!
            rec_gen = td_path / "replay_gen_isolation.gteg"
            self.assertTrue(viewer.recording.start_to(rec_gen, overwrite=True))
            tel_cal = tel500.copy()
            tel_cal[:, 7] = np.arange(850, 1350, dtype=np.float32)
            sink.step({"eeg": eeg500, "telemetry": tel_cal})
            runner._on_tick()
            ws.toggle_calibration("dual_20s")
            for _ in range(25):
                ws.calibrator._last_mono_s = time.monotonic() - 0.45
                ws._last_tick_mono_s = time.monotonic() - 0.05
                ws.step_ui(buffer=sink)
                if ws.calibrator.stage == "high_anchor":
                    break
            self.assertEqual(ws.calibrator.stage, "high_anchor")
            self.assertIn("CLOSE EYES", ws.status_note.text().upper())

            # Enqueue 25 live recorded samples, THEN enter replay BEFORE runner._on_tick() drains!
            tel_pre_rep = np.zeros((25, 9), dtype=np.float32)
            tel_pre_rep[:, 2] = 1.0
            tel_pre_rep[:, 7] = np.arange(1350, 1375, dtype=np.float32)
            tel_pre_rep[:, 8] = 1.0
            sink.step({"eeg": eeg500[:25], "telemetry": tel_pre_rep})
            sink.flush_raw_listeners(timeout=2.0)

            sink.begin_replay()
            try:
                runner._on_tick()
                self.assertTrue(ws.replay_active)
                self.assertFalse(ws.calibrator.active)
                # Pre-replay live frame updated _latest_rec_sample_idx to 524 and did NOT pollute _replay_spectrogram!
                self.assertEqual(ws._latest_rec_sample_idx, 524)
                self.assertEqual(ws._replay_spectrogram.total_samples, 0)
                self.assertNotIn("CLOSE EYES", ws.status_note.text().upper())

                # Feed 500 replay samples, then simulate replay seek/loop (`reset_replay_continuity`)
                sink.step_replay(eeg500, tel500)
                sink.flush_raw_listeners(timeout=2.0)
                runner._on_tick()
                self.assertEqual(ws._replay_spectrogram.total_samples, 500)

                sink.reset_replay_continuity()
                runner._on_tick()
                self.assertEqual(ws._replay_spectrogram.total_samples, 0)
                self.assertFalse(ws._replay_engine._has_alpha_reading)

                # Verify replay blocks store mutations (`select_participant`, `add_next_participant`, `reset_participant_calibration`)
                store_ids_before = [r.participant_id for r in ws.store.records]
                active_pid_before = ws.engine.participant_id
                self.assertFalse(ws.participant_combo.isEnabled())
                self.assertFalse(ws.add_participant_button.isEnabled())
                self.assertFalse(ws.reset_cal_button.isEnabled())
                self.assertTrue(ws.channel_combo.isEnabled())
                self.assertEqual(ws.select_participant("P99"), active_pid_before)
                self.assertEqual(ws.add_next_participant(), active_pid_before)
                ws.reset_participant_calibration()
                self.assertEqual([r.participant_id for r in ws.store.records], store_ids_before)

                # Clear live buffers directly to assert zero replay-frame leak across end_replay(),
                # then enqueue 500 replay samples and call end_replay() BEFORE runner._on_tick() drains!
                with ws._dsp_lock:
                    ws._reset_live_dsp_buffers_locked(channel_mode=ws.engine.channel_mode)
                sink.step_replay(eeg500, tel500)
                sink.flush_raw_listeners(timeout=2.0)
            finally:
                sink.end_replay()

            runner._on_tick()
            self.assertFalse(ws.replay_active)
            # Leftover replay frames after end_replay() MUST NOT leak into live tracker or spectrogram!
            self.assertEqual(ws.tracker.buffer_fill, 0)
            self.assertEqual(ws.spectrogram.total_samples, 0)
            self.assertIsNone(ws._last_valid_frame_mono_s)
            self.assertIn("EXITED REPLAY", ws.status_note.text().upper())

            # 4. SDK BaseViewerPlugin default detach order (no custom on_unmount): enricher flushes before raw_sub detaches
            class _AutoDetachProbePlugin(BaseViewerPlugin):
                plugin_id = "auto_detach_probe"
                name = "Auto Detach Probe"

                def create_widget(self, ctx: PluginContext) -> QWidget:
                    self.raw = self.subscribe_raw_stream(frame_size=10)
                    self.subscribe_recording_enricher(
                        snapshot_provider=lambda: {"drained": len(self.raw.drain())},
                        snapshot_enricher=lambda p, snap: enrich_gteg_manifest_key(p, "auto_detach_probe", snap),
                    )
                    return QWidget()

            probe = _AutoDetachProbePlugin()
            probe.mount(viewer, sink)
            sink.step({"eeg": eeg500[:20], "telemetry": tel_pre_rep[:20]})
            probe.unmount()  # relies entirely on BaseViewerPlugin.unmount() subscription ordering!

            viewer.recording.finish()
            deadline = time.monotonic() + 10.0
            while viewer.recording.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)

            saved_gen = read_gteg(rec_gen, verify_checksums=True)
            self.assertIn("auto_detach_probe", saved_gen.manifest)
            self.assertEqual(saved_gen.manifest["auto_detach_probe"]["drained"], 1)
            win.close()

    def test_single_queue_sealed_retry_snapshot_trial_abort_guards_doodle_remount_and_popout_tab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            win, sink, viewer = self._new_viewer(td_path)
            doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            doodle.workspace._tick_timer.stop()
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            ws = runner.workspace
            assert ws is not None

            # 1. Single queue source on AlphaRingRunnerPlugin (no split `_tagged_frames` deque)
            self.assertFalse(hasattr(runner, "_tagged_frames"))
            menu_acts = runner.plugin_menu_actions(win)
            next_act = next(a for a in menu_acts if "Next Participant" in a.text())
            self.assertTrue(next_act.isEnabled())

            # 2. Nit 5: Doodle pop_out while viewing Traces or Runner must NOT steal active host tab!
            viewer.pages.setCurrentWidget(viewer.canvas)
            self.app.processEvents()
            pop1 = doodle.pop_out()
            self.assertIsNotNone(pop1)
            self.assertIs(viewer.pages.currentWidget(), viewer.canvas)
            doodle.dock_in_viewer()
            self.assertIs(viewer.pages.currentWidget(), doodle.workspace)
            pop2 = doodle.pop_out()
            self.assertIsNotNone(pop2)
            self.assertIs(viewer.pages.currentWidget(), viewer.montage)
            doodle.dock_in_viewer()

            # 3. Major 2 & Major 3: channel_combo & reset_cal_button disabled during trial/cal,
            #    and programmatic set_channel_mode / reset_participant_calibration abort active trials!
            rec_sealed = td_path / "sealed_no_bleed_first.gteg"
            self.assertTrue(viewer.recording.start_to(rec_sealed, overwrite=True))

            t550 = np.arange(550, dtype=np.float64) / 250.0
            eeg550 = np.zeros((550, 8), dtype=np.float32)
            eeg550[:, 5:8] = (14.0 * np.sin(2.0 * np.pi * 10.0 * t550))[:, None].astype(np.float32)
            tel550 = np.zeros((550, 9), dtype=np.float32)
            tel550[:, 2] = 1.0
            tel550[:, 7] = np.arange(550, dtype=np.float32)
            tel550[:, 8] = 1.0
            sink.step({"eeg": eeg550, "telemetry": tel550})
            runner._on_tick()
            self.assertEqual(ws.tracker.estimate_count, 3)

            ws.start_condition("without_aid", duration_s=10.0)
            self.assertFalse(ws.channel_combo.isEnabled())
            self.assertFalse(ws.reset_cal_button.isEnabled())
            ws.set_channel_mode("posterior_mean")  # programmatic switch mid-trial -> must abort cleanly!
            self.assertFalse(ws.engine.trial_running)
            self.assertFalse(ws.spectrogram._trial_active)
            self.assertTrue(ws.channel_combo.isEnabled())
            self.assertTrue(ws.reset_cal_button.isEnabled())

            ws.start_condition("with_aid", duration_s=10.0)
            self.assertFalse(ws.reset_cal_button.isEnabled())
            ws.reset_participant_calibration()  # programmatic reset mid-trial -> must abort cleanly!
            self.assertFalse(ws.engine.trial_running)
            self.assertFalse(ws.spectrogram._trial_active)
            self.assertTrue(ws.reset_cal_button.isEnabled())

            # Replay menu action & channel synchronization during `.gteg` replay
            sink.begin_replay()
            try:
                runner._on_tick()
                self.assertTrue(ws.replay_active)
                self.assertFalse(next_act.isEnabled())
                ws.set_channel_mode("oz")
                self.assertEqual(ws._replay_tracker.channel_mode, "oz")
                self.assertEqual(ws._replay_spectrogram.channel_mode, "oz")
                self.assertEqual(ws._replay_engine.channel_mode, "oz")
            finally:
                sink.end_replay()
            runner._on_tick()
            self.assertTrue(next_act.isEnabled())

            # 4. Major 1: Seal snapshot at `_on_recording_sealed` (zero post-seal bleed while _SaveRecording runs)
            #    AND non-destructive cache across mounted failed save + retry!
            entered_stop = threading.Event()
            release_stop = threading.Event()
            orig_stop = sink.recorder.stop
            fail_first = [True]

            def _blocking_fail_once(*a: object, **kw: object) -> object:
                if fail_first[0]:
                    fail_first[0] = False
                    entered_stop.set()
                    release_stop.wait(timeout=5.0)
                    raise OSError("Simulated mounted disk full")
                return orig_stop(*a, **kw)

            sink.recorder.stop = _blocking_fail_once  # type: ignore[method-assign]
            try:
                viewer.recording.finish()
                self.assertTrue(entered_stop.wait(timeout=5.0))
                # While _SaveRecording is blocked, stream 600 post-seal unrecorded samples + new trial events!
                post_tel = np.zeros((600, 9), dtype=np.float32)
                post_tel[:, 2] = 1.0
                post_tel[:, 7] = np.arange(9000, 9600, dtype=np.float32)  # counter jump + 5 new estimates!
                post_tel[:, 8] = 1.0
                post_eeg = np.zeros((600, 8), dtype=np.float32)
                t600 = np.arange(600, dtype=np.float64) / 250.0
                post_eeg[:, 5:8] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t600))[:, None].astype(np.float32)
                sink.step({"eeg": post_eeg, "telemetry": post_tel})
                runner._on_tick()
                ws.start_condition("warmup", duration_s=5.0)
                ws.stop_active_trial()

                release_stop.set()
                deadline = time.monotonic() + 10.0
                while viewer.recording.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
                self.assertTrue(sink.recorder.pending)

                retry_sealed = td_path / "sealed_no_bleed_retry.gteg"
                viewer.recording.finish(retry_sealed, overwrite=True)
                deadline = time.monotonic() + 10.0
                while viewer.recording.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            finally:
                sink.recorder.stop = orig_stop  # type: ignore[method-assign]

            saved_sealed = read_gteg(retry_sealed, verify_checksums=True)
            arr_sealed = saved_sealed.manifest["alpha_ring_runner"]
            # Exact 3 pre-seal estimates and 0 post-seal counter-jump resets / post-seal warmup events!
            self.assertEqual(arr_sealed["alpha_10hz_estimates"], 3)
            self.assertEqual(arr_sealed["dropout_resets"], 0)
            runner_events = [e for e in saved_sealed.events if e.get("condition") in ("WITHOUT_AID", "WITH_AID", "WARMUP")]
            self.assertEqual([e["phase"] for e in runner_events], ["TRIAL_START", "TRIAL_ABORT", "TRIAL_START", "TRIAL_ABORT"])
            self.assertFalse(any(e["condition"] == "WARMUP" for e in runner_events))

            # 5. Doodle Major 4: Failed in-flight save + unmount + remount SAME DoodleJumpPlugin instance
            #    -> retry save preserves Session #1 AND next Session #2 enriches cleanly!
            viewer.plugin_host.unload_plugin("alpha_ring_runner")
            d_fail = td_path / "doodle_remount_fail.gteg"
            d_retry = td_path / "doodle_remount_retry.gteg"
            d_next = td_path / "doodle_remount_session2.gteg"
            self.assertTrue(viewer.recording.start_to(d_fail, overwrite=True))
            doodle.workspace.start_round()
            doodle.workspace.engine._best_score = 321
            sink.step({"eeg": eeg550, "telemetry": tel550})
            sink.flush_raw_listeners(timeout=2.0)

            d_entered = threading.Event()
            d_release = threading.Event()
            d_fail_once = [True]

            def _doodle_fail_once(*a: object, **kw: object) -> object:
                if d_fail_once[0]:
                    d_fail_once[0] = False
                    d_entered.set()
                    d_release.wait(timeout=5.0)
                    raise OSError("Simulated doodle disk full")
                return orig_stop(*a, **kw)

            sink.recorder.stop = _doodle_fail_once  # type: ignore[method-assign]
            try:
                viewer.recording.finish()
                self.assertTrue(d_entered.wait(timeout=5.0))
                doodle.unmount()  # unmount while W1 is in-flight!
                d_release.set()
                deadline = time.monotonic() + 10.0
                while viewer.recording.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
                self.assertTrue(sink.recorder.pending)

                # Remount the SAME `doodle` instance BEFORE retrying Save #1!
                doodle.mount(viewer, sink)
                doodle.workspace._tick_timer.stop()
                viewer.recording.finish(d_retry, overwrite=True)
                deadline = time.monotonic() + 10.0
                while viewer.recording.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            finally:
                sink.recorder.stop = orig_stop  # type: ignore[method-assign]

            sess_d1 = read_gteg(d_retry, verify_checksums=True)
            self.assertIn("game", sess_d1.manifest)
            self.assertEqual(sess_d1.manifest["game"]["best_score"], 321)

            # Now record & save Session #2 on the SAME remounted `doodle` instance!
            self.assertTrue(viewer.recording.start_to(d_next, overwrite=True))
            doodle.workspace.start_round()
            doodle.workspace.engine._best_score = 777
            sink.step({"eeg": eeg550, "telemetry": tel550})
            sink.flush_raw_listeners(timeout=2.0)
            viewer.recording.finish()
            deadline = time.monotonic() + 10.0
            while viewer.recording.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            sess_d2 = read_gteg(d_next, verify_checksums=True)
            self.assertIn("game", sess_d2.manifest)
            self.assertEqual(sess_d2.manifest["game"]["best_score"], 777)
            win.close()

    def test_remount_retry_preserves_runner_and_calm_snapshots_and_idempotent_channel_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            win, sink, viewer = self._new_viewer(td_path)
            runner = viewer.plugin_host.open_plugin("alpha_ring_runner", activate=True)
            for t in runner._owned_timers:
                t.stop()
            calm = viewer.plugin_host.open_plugin("alpha_calm_trainer", activate=False)
            for t in calm._owned_timers:
                t.stop()
            ws = runner.workspace
            assert ws is not None

            # 1. AlphaCalmTrainerPlugin uses single-queue RawStreamSubscription (tag_fn, no on_frame split queue)
            self.assertIsNone(calm._raw_sub._on_frame)
            self.assertIsNotNone(calm._raw_sub._tag_fn)

            # 2. Idempotent set_channel_mode(same_mode) MUST NOT abort an active running trial or calibration,
            #    while real set_channel_mode(new_mode) aborts and updates status_note!
            ws.start_condition("without_aid", duration_s=10.0)
            self.assertTrue(ws.engine.trial_running)
            ws.set_channel_mode("oz")  # same mode -> must be an idempotent no-op!
            self.assertTrue(ws.engine.trial_running)
            self.assertTrue(ws.spectrogram._trial_active)
            ws.set_channel_mode("posterior_mean")  # real mode switch -> aborts & updates status_note!
            self.assertFalse(ws.engine.trial_running)
            self.assertFalse(ws.spectrogram._trial_active)
            self.assertIn("active trial stopped", ws.status_note.text())
            ws.set_channel_mode("oz")

            # 3. Pre-recording queued frames (`rec_idx=None`) must NOT skew recording `alpha_10hz_estimates`
            t550 = np.arange(550, dtype=np.float64) / 250.0
            eeg550 = np.zeros((550, 8), dtype=np.float32)
            eeg550[:, 5:8] = (14.0 * np.sin(2.0 * np.pi * 10.0 * t550))[:, None].astype(np.float32)
            tel550 = np.zeros((550, 9), dtype=np.float32)
            tel550[:, 2] = 1.0
            tel550[:, 7] = np.arange(550, dtype=np.float32)
            tel550[:, 8] = 1.0
            sink.step({"eeg": eeg550, "telemetry": tel550})  # left undrained in raw_sub before start_to!

            rec_first = td_path / "remount_both_first.gteg"
            self.assertTrue(viewer.recording.start_to(rec_first, overwrite=True))

            # Now record 75 recorded samples (counters 550..624 -> 3 estimates in Runner, 0 full 500-recorded windows in Calm;
            # feed 550 recorded samples so BOTH Runner and Calm emit recorded estimates!)
            tel_rec = np.zeros((550, 9), dtype=np.float32)
            tel_rec[:, 2] = 1.0
            tel_rec[:, 7] = np.arange(550, 1100, dtype=np.float32)
            tel_rec[:, 8] = 1.0
            sink.step({"eeg": eeg550, "telemetry": tel_rec})
            runner._on_tick()
            calm._on_tick()
            expected_runner_est = ws.tracker.estimate_count - ws._rec_base_estimates
            self.assertGreater(expected_runner_est, 0)
            self.assertEqual(calm._rec_alpha_count, 3)

            ws.toggle_calibration("quick_10s")
            cal_res = ws.calibrator.finish_early()
            ws._apply_finished_calibration(cal_res, time.monotonic(), sync_ui=True)

            orig_stop = sink.recorder.stop
            fail_once = [True]

            def _fail_once(*a: object, **kw: object) -> object:
                if fail_once[0]:
                    fail_once[0] = False
                    raise OSError("Simulated disk full before remount")
                return orig_stop(*a, **kw)

            sink.recorder.stop = _fail_once  # type: ignore[method-assign]
            try:
                viewer.recording.finish()
                deadline = time.monotonic() + 10.0
                while viewer.recording.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
                self.assertTrue(sink.recorder.pending)

                # Stream post-seal unrecorded counter jump while mounted on Calm & Runner -> zero bleed!
                post_tel = np.zeros((600, 9), dtype=np.float32)
                post_tel[:, 2] = 1.0
                post_tel[:, 7] = np.arange(9000, 9600, dtype=np.float32)
                post_tel[:, 8] = 1.0
                sink.step({"eeg": np.zeros((600, 8), dtype=np.float32), "telemetry": post_tel})
                runner._on_tick()
                calm._on_tick()

                # Unmount & REMOUNT BOTH plugins BEFORE retrying Save #1 -> MUST NOT clobber pre-unmount snapshots!
                runner.unmount()
                calm.unmount()
                runner.mount(viewer, sink)
                for t in runner._owned_timers:
                    t.stop()
                calm.mount(viewer, sink)
                for t in calm._owned_timers:
                    t.stop()

                retry_path = td_path / "remount_both_retry.gteg"
                viewer.recording.finish(retry_path, overwrite=True)
                deadline = time.monotonic() + 10.0
                while viewer.recording.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            finally:
                sink.recorder.stop = orig_stop  # type: ignore[method-assign]

            saved = read_gteg(retry_path, verify_checksums=True)
            arr_meta = saved.manifest["alpha_ring_runner"]
            calm_meta = saved.manifest["alpha_calm_trainer"]
            self.assertEqual(arr_meta["alpha_10hz_estimates"], expected_runner_est)
            self.assertEqual(arr_meta["dropout_resets"], 0)
            self.assertIsNotNone(arr_meta["participants"][0]["calibration"])
            self.assertEqual(calm_meta["alpha_10hz_count"], 3)
            self.assertEqual(calm_meta["dropout_resets"], 0)
            win.close()


if __name__ == "__main__":
    unittest.main()
