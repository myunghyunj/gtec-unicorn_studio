#!/usr/bin/env python3
"""Unit & offscreen Qt integration tests for Unicorn Viewer v1.2:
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
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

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
from gteg_format import read_gteg, write_gteg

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

            # 3. Manual Ctrl+I close while folded is respected when returning to Map
            viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())
            viewer.inspector_button.click()  # user manually opens
            viewer.inspector_button.click()  # user manually closes
            self.assertFalse(viewer.inspector_button.isChecked())
            viewer.map_view_button.click()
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


if __name__ == "__main__":
    unittest.main()
