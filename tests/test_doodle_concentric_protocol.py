#!/usr/bin/env python3
"""Offline unit & Qt integration tests for Doodle Jump v1.3.0 Concentric Protocol:
  1. Concentric target ring math (`[R_in=0.42, R_out=0.78]` anchors, under/in-ring/overshoot zones & decay)
  2. Unlimited chronological `Without Aid` & `With Aid` run recording (`ChronologicalRunStore`,
     multi-attempt arbitrary ordering, aborted press tracking, CSV formula-injection escaping, JSON & manifest round-trip)
  3. `8–12 Hz` Pulse-Train Spectrogram (`PulseSpectrogramBuffer` & `ArchiveStftCache`, dropout `NaN` seams, trial freeze)
  4. Flush bottom-right Target Alpha Bandpower ring rendering & pixel masking (`With Aid` fluorescent green/mint annulus vs `Without Aid` masked cover)
     + Click-to-fold game columns & host inspector fold-lease reconciliation across tab switches, pop-out, and `Ctrl+I`
  5. Unified top-bar Record button -> synchronized `.gteg` EEG + `8–12 Hz` spectrogram + gameplay interactive replay,
     bidirectional slider scrubbing, and synchronous + background `.mp4` gameplay video export.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_DIR / "src"
for _p in (SRC_DIR, WORKSPACE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
    _mirror = WORKSPACE_DIR / "qt_plugins_mirror" / "plugins"
    if _mirror.is_dir():
        os.environ["QT_PLUGIN_PATH"] = str(_mirror)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QWidget

import eeg_plugin_sdk
import gteg_format
import nf_doodle_replay
import view_eeg
from plugins.doodle_jump.canvas import DoodleJumpCanvas
from plugins.doodle_jump.engine import DoodleJumpEngine
from plugins.doodle_jump.protocol import (
    ChronologicalRunStore,
    R_IN,
    R_OUT,
    VALID_TRIAL_CONDITIONS,
    anchors_from_baseline_and_sensitivity,
    classify_ring_zone,
    compute_normalized_radius,
    compute_ring_target_boost,
    ring_band_uv2,
)
from plugins.doodle_jump.spectrogram_buffer import ArchiveStftCache, PulseSpectrogramBuffer


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        QCoreApplication.setApplicationName("gtec-Unicorn Studio")
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_clean_alpha_frame(
    start_counter: int,
    n_rows: int = 10,
    *,
    amp_uv: float = 24.0,
    freq_hz: float = 10.0,
    valid: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize an 8-ch EEG + 9-ch telemetry frame at 250 Hz with posterior sine wave."""
    t_vec = (np.arange(n_rows, dtype=np.float64) + start_counter) / 250.0
    eeg = np.zeros((n_rows, 8), dtype=np.float32)
    if valid == 1.0 and amp_uv > 0.0:
        eeg[:, 5:8] = (amp_uv * np.sin(2.0 * np.pi * freq_hz * t_vec))[:, None].astype(np.float32)
    tel = np.zeros((n_rows, 9), dtype=np.float32)
    tel[:, 2] = 1.0  # 1 g gravity
    tel[:, 6] = 94.0  # battery %
    tel[:, 7] = np.arange(start_counter, start_counter + n_rows, dtype=np.float32)
    tel[:, 8] = valid
    return eeg, tel


class TestDoodleConcentricProtocol(unittest.TestCase):
    """Comprehensive unit & Qt integration tests for Doodle Jump v1.3.0 features."""

    def setUp(self) -> None:
        self.app = _ensure_qapp()

    # ------------------------------------------------------------------
    # 1. Concentric Ring Math, Boundary Values & Overshoot Decay
    # ------------------------------------------------------------------
    def test_concentric_ring_math_boundaries_and_invalid_inputs(self) -> None:
        self.assertEqual(R_IN, 0.42)
        self.assertEqual(R_OUT, 0.78)

        # Fallback handling for 0, negative, NaN baselines and non-finite ratios
        p_lo_nan, p_hi_nan = anchors_from_baseline_and_sensitivity(float("nan"), float("nan"), float("nan"))
        p_lo_def, p_hi_def = anchors_from_baseline_and_sensitivity(15.0, 0.85, 0.70)
        self.assertAlmostEqual(p_lo_nan, p_lo_def)
        self.assertAlmostEqual(p_hi_nan, p_hi_def)
        self.assertGreater(p_hi_def, p_lo_def)

        p_lo_zero, p_hi_zero = anchors_from_baseline_and_sensitivity(-5.0, 1.05, 0.85)
        self.assertGreater(p_lo_zero, 0.0)
        self.assertGreater(p_hi_zero, p_lo_zero)

        # Exact inverse mapping at R_IN and R_OUT
        p_low, p_high = anchors_from_baseline_and_sensitivity(20.0, 0.85, 0.70)
        ring_in_u, ring_out_u = ring_band_uv2(p_low, p_high)
        self.assertAlmostEqual(compute_normalized_radius(ring_in_u, p_low, p_high), R_IN, places=6)
        self.assertAlmostEqual(compute_normalized_radius(ring_out_u, p_low, p_high), R_OUT, places=6)

        # Invalid/empty alpha power -> 0.0 radius, "under" zone, 0.0 boost
        for bad_alpha in (None, 0.0, -10.0, float("nan"), float("-inf")):
            r_bad = compute_normalized_radius(bad_alpha, p_low, p_high)  # type: ignore[arg-type]
            self.assertEqual(r_bad, 0.0)
            self.assertEqual(classify_ring_zone(r_bad), "under")
            self.assertEqual(compute_ring_target_boost(r_bad), 0.0)

        # Boundary zone classification & boost profile: under -> in_ring full boost -> overshoot decay
        self.assertEqual(classify_ring_zone(0.20), "under")
        self.assertEqual(compute_ring_target_boost(0.20), 0.0)
        self.assertEqual(classify_ring_zone(R_IN - 1e-4), "under")
        self.assertLess(compute_ring_target_boost(R_IN - 1e-4), 0.21)

        self.assertEqual(classify_ring_zone(R_IN), "in_ring")
        self.assertEqual(classify_ring_zone(0.60), "in_ring")
        self.assertEqual(classify_ring_zone(R_OUT), "in_ring")
        self.assertAlmostEqual(compute_ring_target_boost(R_IN), 1.0, places=6)
        self.assertAlmostEqual(compute_ring_target_boost(0.60), 1.0, places=6)
        self.assertAlmostEqual(compute_ring_target_boost(R_OUT), 1.0, places=6)

        self.assertEqual(classify_ring_zone(R_OUT + 1e-4), "overshoot")
        mid_over = compute_ring_target_boost(0.83)
        self.assertGreater(mid_over, 0.0)
        self.assertLess(mid_over, 1.0)
        self.assertAlmostEqual(compute_ring_target_boost(0.88), 0.0, places=6)
        self.assertAlmostEqual(compute_ring_target_boost(1.0), 0.0, places=6)

    # ------------------------------------------------------------------
    # 2. Unlimited Chronological Without-Aid / With-Aid Run Recording & Escaping
    # ------------------------------------------------------------------
    def test_unlimited_chronological_run_store_arbitrary_order_abort_and_exports(self) -> None:
        store = ChronologicalRunStore()
        self.assertEqual(store.runs, ())
        self.assertEqual(store.compute_summary().n_runs, 0)

        # Arbitrary button press order with repeated attempts + an aborted press in the middle:
        self.assertEqual(VALID_TRIAL_CONDITIONS, ("without_aid", "with_aid"))
        sequence = [
            ("P01", "without_aid", True, 1820.0),   # run 1, press 1, Without Aid #1
            ("P01", "without_aid", True, 1940.0),   # run 2, press 2, Without Aid #2
            ("P01", "with_aid", True, 3450.0),      # run 3, press 3, With Aid #1
            ("P01", "without_aid", True, 1890.0),   # run 4, press 4, Without Aid #3
            ("P01", "with_aid", False, 0.0),        # ABORTED press 5 (With Aid attempt #2 cancelled)
            ("P01", "with_aid", True, 3710.0),      # run 5, press 6, With Aid #2 (re-attempted cleanly!)
            ("=CMD|' /C calc'!A0", "with_aid", True, 4120.0),  # run 6, press 7, formula-injection ID
        ]

        t_mono = 100.0
        for pid, cond, complete, dist in sequence:
            ev = store.record_button_press(cond, participant_id=pid, pressed_mono_s=t_mono)
            t_mono += 5.0
            if complete:
                store.record_completed_run(
                    condition=cond,
                    participant_id=ev.participant_id,
                    press_index=ev.press_index,
                    distance_m=dist,
                    duration_active_s=60.0,
                    in_zone_pct=65.0 if cond == "with_aid" else 22.0,
                    under_pct=20.0,
                    overshoot_pct=15.0,
                    mean_alpha_uv2=32.5,
                    p_low_uv2=12.96,
                    p_high_uv2=47.0,
                    boost_pulse_count=7 if cond == "with_aid" else 2,
                    channel_mode="oz",
                    started_utc_iso=ev.pressed_utc_iso,
                )
            else:
                store.mark_press_aborted()

        # Verify all 7 presses and all 6 completed runs were preserved in exact chronological order
        self.assertEqual(len(store.button_presses), 7)
        self.assertEqual(store.button_presses[4].outcome, "aborted")
        self.assertTrue(all(store.button_presses[i].outcome == "completed" for i in (0, 1, 2, 3, 5, 6)))

        runs = store.runs
        self.assertEqual(len(runs), 6)
        self.assertEqual([r.run_index for r in runs], [1, 2, 3, 4, 5, 6])
        self.assertEqual([r.press_index for r in runs], [1, 2, 3, 4, 6, 7])
        self.assertEqual(
            [r.button_label for r in runs],
            ["Without Aid", "Without Aid", "With Aid", "Without Aid", "With Aid", "With Aid"],
        )
        self.assertEqual(
            [r.aid_visible for r in runs],
            [False, False, True, False, True, True],
        )
        self.assertEqual([r.condition_attempt for r in runs], [1, 2, 1, 3, 2, 1])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = store.export_csv(td_path / "runs.csv")
            json_path = store.export_json(td_path / "runs.json", active_participant_id="P01", channel_mode="oz")

            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 6)
            self.assertEqual([r["button_label"] for r in rows[:5]], ["Without Aid", "Without Aid", "With Aid", "Without Aid", "With Aid"])
            # Formula-injection participant ID must be prefixed with leading apostrophe in CSV
            self.assertTrue(rows[5]["participant_id"].startswith("'="), rows[5]["participant_id"])

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            restored = ChronologicalRunStore.from_manifest_payload(payload)
            self.assertEqual(len(restored.runs), 6)
            self.assertEqual(len(restored.button_presses), 7)
            self.assertEqual([r.button_label for r in restored.runs], [r.button_label for r in store.runs])
            self.assertEqual([r.condition_attempt for r in restored.runs], [r.condition_attempt for r in store.runs])
            self.assertEqual([r.distance_m for r in restored.runs], [r.distance_m for r in store.runs])

        # Empty / malformed manifest payload never crashes
        empty_restored = ChronologicalRunStore.from_manifest_payload({"runs": ["bad_entry"], "button_presses": None})
        self.assertEqual(empty_restored.runs, ())

    # ------------------------------------------------------------------
    # 3. 8–12 Hz Pulse-Train Spectrogram Buffer & Archive STFT Cache
    # ------------------------------------------------------------------
    def test_pulse_spectrogram_8_12hz_burst_nan_dropout_seam_and_archive_cache(self) -> None:
        buf = PulseSpectrogramBuffer(span_s=6.0, channel_mode="posterior_mean")

        # Empty / sub-window (< 250 samples) buffer returns valid 0-column snapshot
        snap0 = buf.compute_live_snapshot(force=True)
        self.assertEqual(snap0.psd_db.shape[0], 0)

        # Feed 1.5 s (380 samples) of clean 28 uV 10 Hz alpha -> strong 8–12 Hz peak
        cnt = 1
        for _ in range(38):  # 380 samples -> >= 6 STFT columns
            eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=28.0, freq_hz=10.0)
            buf.push_frame(eeg, tel)
            cnt += 10

        snap1 = buf.compute_live_snapshot(force=True)
        self.assertGreaterEqual(snap1.psd_db.shape[0], 5)
        alpha_mask = (snap1.freqs_hz >= 8.0) & (snap1.freqs_hz <= 12.0)
        side_mask = (snap1.freqs_hz <= 5.0) | (snap1.freqs_hz >= 18.0)
        alpha_peak_db = float(np.nanmax(snap1.psd_db[-1, alpha_mask]))
        side_mean_db = float(np.nanmean(snap1.psd_db[-1, side_mask]))
        self.assertGreater(alpha_peak_db - side_mean_db, 18.0)

        # Inject an invalid packet dropout (`validation == 0`) -> inserts explicit NaN gap column!
        eeg_drop, tel_drop = _make_clean_alpha_frame(cnt, 10, valid=0.0)
        buf.push_frame(eeg_drop, tel_drop)
        cnt += 10
        for _ in range(30):  # 300 more valid samples after dropout
            eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=28.0, freq_hz=10.0)
            buf.push_frame(eeg, tel)
            cnt += 10

        snap_gap = buf.compute_live_snapshot(force=True)
        nan_cols = [i for i in range(snap_gap.psd_db.shape[0]) if np.all(np.isnan(snap_gap.psd_db[i]))]
        self.assertGreaterEqual(len(nan_cols), 1, "Packet dropout must leave an explicit NaN seam column")

        # Trial freeze preserves completed-trial snapshot
        buf.begin_trial()
        for _ in range(30):
            eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=24.0, freq_hz=10.0)
            buf.push_frame(eeg, tel)
            cnt += 10
        frozen = buf.freeze_completed_trial(duration_s=1.2, boost_intervals=((0.2, 0.9),), label="Frozen Trial")
        self.assertTrue(frozen.is_trial_frozen)
        self.assertEqual(frozen.label, "Frozen Trial")
        self.assertIs(buf.frozen_trial, frozen)
        buf.clear_frozen_trial()
        self.assertIsNone(buf.frozen_trial)

        # ArchiveStftCache causal replay slicing + empty archive resilience
        empty_arr = np.empty(0, dtype=np.float64)
        empty_cache = ArchiveStftCache(
            oz_raw=empty_arr,
            mean_raw=empty_arr,
            counters=empty_arr,
            validations=empty_arr,
            sample_monos=empty_arr,
            sampling_rate=250.0,
        )
        self.assertEqual(empty_cache.snapshot_at(10.5, channel_mode="oz").psd_db.shape[0], 0)

        n_arch = 1000  # 4.0 s @ 250 Hz
        t_arch = np.arange(n_arch, dtype=np.float64) / 250.0
        sig_arch = 25.0 * np.sin(2.0 * np.pi * 10.0 * t_arch)
        cache = ArchiveStftCache(
            oz_raw=sig_arch,
            mean_raw=sig_arch,
            counters=np.arange(1, n_arch + 1, dtype=np.float64),
            validations=np.ones(n_arch, dtype=np.float64),
            sample_monos=100.0 + t_arch,
            sampling_rate=250.0,
        )
        early_snap = cache.snapshot_at(101.5, channel_mode="oz")
        late_snap = cache.snapshot_at(
            103.5,
            channel_mode="oz",
            boost_intervals_mono=((101.2, 102.8),),
        )
        self.assertGreater(early_snap.psd_db.shape[0], 0)
        self.assertGreater(late_snap.psd_db.shape[0], early_snap.psd_db.shape[0])
        self.assertGreater(len(late_snap.boost_intervals), 0, "ArchiveStftCache must project boost intervals into snapshot window")

    # ------------------------------------------------------------------
    # 4. Right-Bottom Concentric Ring Pixel Masking & Click-to-Fold Columns
    # ------------------------------------------------------------------
    def test_right_bottom_concentric_ring_pixel_masking_and_fold_columns_lease(self) -> None:
        # A. Right-bottom geometry & With-Aid vs Without-Aid pixel verification
        canvas = DoodleJumpCanvas()
        canvas.resize(720, 560)
        canvas.show()
        self.app.processEvents()

        ring_rect = canvas.concentric_ring_rect
        self.assertGreater(ring_rect.center().x(), canvas.width() * 0.65)
        self.assertGreater(ring_rect.center().y(), canvas.height() * 0.65)

        eng = DoodleJumpEngine(seed=42)
        eng.set_baseline(20.0, 25.0)
        # Drive alpha right into the target ring midpoint
        ring_mid_uv2 = 0.5 * (eng.ring_in_uv2 + eng.ring_out_uv2)
        est_mid = eeg_plugin_sdk.AlphaEstimate(
            estimate_index=1,
            segment_id=0,
            window_start_sample_index=0,
            window_end_sample_index=499,
            delta_samples_in_segment=None,
            window_end_mono_s=10.2,
            po7_uv2=ring_mid_uv2,
            oz_uv2=ring_mid_uv2,
            po8_uv2=ring_mid_uv2,
            composite_uv2=ring_mid_uv2,
        )

        eng.start_aid_trial("with_aid", participant_id="P01", condition_attempt=1, press_index=1, duration_s=60.0, mono_s=10.0)
        for _ in range(5):
            eng.apply_alpha_estimate(est_mid)
        eng.step(0.02, mono_s=10.2)
        snap_with = eng.snapshot(10.2)
        self.assertTrue(snap_with["aid_visible"])
        self.assertEqual(snap_with["ring_zone"], "in_ring")
        self.assertTrue(snap_with["boost_active"])

        canvas.set_snapshot(snap_with, dt_s=0.0)
        self.app.processEvents()
        img_with = canvas.grab().toImage()

        eng.start_aid_trial("without_aid", participant_id="P01", condition_attempt=1, press_index=2, duration_s=60.0, mono_s=20.0)
        for _ in range(5):
            eng.apply_alpha_estimate(est_mid)
        eng.step(0.02, mono_s=20.2)
        snap_without = eng.snapshot(20.2)
        self.assertFalse(snap_without["aid_visible"])
        # Physics & alpha ring boost remain identical even when visual aid is masked!
        self.assertEqual(snap_without["ring_zone"], "in_ring")
        self.assertTrue(snap_without["boost_active"])

        canvas.set_snapshot(snap_without, dt_s=0.0)
        self.app.processEvents()
        img_without = canvas.grab().toImage()

        dpr = img_with.devicePixelRatio()
        top_y = ring_rect.top() + 23.0
        bot_y = ring_rect.bottom() - 22.0
        avail_w = max(32.0, ring_rect.width() - 16.0)
        avail_h = max(32.0, bot_y - top_y)
        max_r_logical = max(18.0, min(avail_w, avail_h) * 0.47)
        cx = int(round(ring_rect.center().x() * dpr))
        cy = int(round((top_y + avail_h * 0.5) * dpr))
        # Sample inside the [R_IN=0.42, R_OUT=0.78] annulus outside the 0.60 live circle outline
        sample_r = int(round(max_r_logical * 0.71 * dpr))

        green_hits_with = 0
        green_hits_without = 0
        diff_sum = 0
        for dx, dy in ((sample_r, 0), (-sample_r, 0), (0, sample_r), (0, -sample_r)):
            c_w = img_with.pixelColor(cx + dx, cy + dy)
            c_wo = img_without.pixelColor(cx + dx, cy + dy)
            diff_sum += abs(c_w.red() - c_wo.red()) + abs(c_w.green() - c_wo.green()) + abs(c_w.blue() - c_wo.blue())
            if c_w.green() > c_w.red() + 100 and c_w.green() > c_w.blue() + 60:
                green_hits_with += 1
            if c_wo.green() > c_wo.red() + 100 and c_wo.green() > c_wo.blue() + 60:
                green_hits_without += 1

        self.assertEqual(green_hits_with, 4, "With Aid must render the fluorescent green Target Alpha Bandpower ring in bottom-right")
        self.assertEqual(green_hits_without, 0, "Without Aid must mask the Target Alpha Bandpower ring in bottom-right")
        self.assertGreater(diff_sum, 400)
        canvas.close()
        canvas.deleteLater()

        # B. Click-to-Fold Game Columns + Host Inspector Fold Lease across Tab Switch, Pop-Out & Manual Ctrl+I
        class _SecondFoldPlugin(eeg_plugin_sdk.BaseViewerPlugin):
            plugin_id = "second_fold_probe"
            name = "Second Fold Probe"
            segment_label = "Fold2"

            def create_widget(self, ctx: eeg_plugin_sdk.PluginContext) -> QWidget:
                return QLabel("Second plugin page")

        with tempfile.TemporaryDirectory() as td:
            prefs = QSettings(str(Path(td) / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
                app_obj, _pipeline = view_eeg.build_pipeline(args)
                viewer = app_obj.viewer
                host = viewer.plugin_host
                viewer.timer.stop()
                viewer.window_handle.show()
                self.app.processEvents()
                try:
                    self.assertTrue(viewer.inspector_button.isChecked())
                    doodle = host.open_plugin("doodle_jump", activate=True)
                    ws = doodle.workspace
                    assert ws is not None
                    ws._tick_timer.stop()

                    second = _SecondFoldPlugin()
                    second.mount(viewer, viewer.buffer)

                    # Click `Panels ▸` on Doodle canvas -> folds BOTH Doodle sidebar and host inspector
                    ws.canvas.fold_panels_button.click()
                    self.app.processEvents()
                    self.assertTrue(ws.side_panels_folded)
                    self.assertTrue(ws.side_panel.isHidden())
                    self.assertFalse(viewer.inspector_button.isChecked())

                    # Switching to Map restores host inspector automatically
                    viewer.map_view_button.click()
                    self.app.processEvents()
                    self.assertTrue(viewer.inspector_button.isChecked())

                    # Switching to Second plugin (unfolded) keeps host inspector open; folding Second works independently
                    host.activate_plugin(second)
                    self.app.processEvents()
                    self.assertTrue(viewer.inspector_button.isChecked())
                    eeg_plugin_sdk.sync_host_inspector_fold(viewer, second.widget, folded=True)
                    self.app.processEvents()
                    self.assertFalse(viewer.inspector_button.isChecked())
                    eeg_plugin_sdk.sync_host_inspector_fold(viewer, second.widget, folded=False)
                    self.app.processEvents()
                    self.assertTrue(viewer.inspector_button.isChecked())

                    # Returning to Doodle re-applies Doodle's fold lease
                    host.activate_plugin(doodle)
                    self.app.processEvents()
                    self.assertFalse(viewer.inspector_button.isChecked())

                    # Manual Ctrl+I override on folded Doodle page opens inspector without breaking Map preference
                    viewer.inspector_button.click()
                    self.app.processEvents()
                    self.assertTrue(viewer.inspector_button.isChecked())

                    # Pop-out releases host inspector fold lease; docking back restores fold lease
                    ws.set_side_panels_folded(False)
                    ws.set_side_panels_folded(True)
                    self.assertFalse(viewer.inspector_button.isChecked())
                    pop_win = doodle.pop_out()
                    self.app.processEvents()
                    self.assertIsNotNone(pop_win)
                    self.assertTrue(viewer.inspector_button.isChecked())
                    doodle.dock_in_viewer()
                    self.app.processEvents()
                    self.assertFalse(viewer.inspector_button.isChecked())

                    # Unfolding restores both columns cleanly
                    ws.canvas.fold_panels_button.click()
                    self.app.processEvents()
                    self.assertFalse(ws.side_panels_folded)
                    self.assertFalse(ws.side_panel.isHidden())
                    self.assertTrue(viewer.inspector_button.isChecked())
                finally:
                    host.unmount_all()
                    viewer.window_handle.close()
                    viewer.window_handle.deleteLater()
                    self.app.processEvents()

    # ------------------------------------------------------------------
    # 5. Record Button -> Synchronized .gteg + Spectrogram + Gameplay Replay & .mp4 Video
    # ------------------------------------------------------------------
    def test_record_button_chronological_runs_replay_lockstep_and_mp4_video_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_out = td_path / "concentric_protocol_session.gteg"
            sync_mp4 = td_path / "sync_replay.mp4"
            async_mp4 = td_path / "async_replay.mp4"
            prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)

            with patch("eeg_window.QSettings", return_value=prefs):
                args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
                app_obj, _pipeline = view_eeg.build_pipeline(args)
                viewer = app_obj.viewer
                buf = viewer.buffer
                host = viewer.plugin_host
                viewer.timer.stop()

                try:
                    doodle = host.open_plugin("doodle_jump", activate=True)
                    ws = doodle.workspace
                    assert ws is not None
                    ws._tick_timer.stop()
                    ws.set_participant("P07")
                    ws.engine.set_baseline(18.0, 22.5)
                    in_ring_amp_uv = float(np.sqrt(2.0 * 0.5 * (ws.engine.ring_in_uv2 + ws.engine.ring_out_uv2)))

                    self.assertFalse(hasattr(ws, "start_record_button"))
                    self.assertFalse(hasattr(ws, "record_toggle_button"))
                    self.assertEqual(ws.recording_state, "idle")
                    self.assertEqual(ws.recording_status_label.text(), "Record via top bar ●")
                    viewer.recording.set_input_available(True)

                    # 1. Click unified top-bar Record button (`viewer.record_button.click()`) -> starts host .gteg recording!
                    with patch.object(viewer.recording, "choose_file", return_value=gteg_out):
                        viewer.record_button.click()
                    self.assertTrue(buf.recorder.recording)
                    self.assertTrue(ws.tape.recording)
                    self.assertEqual(ws.recording_state, "recording")
                    self.assertEqual(ws.recording_status_label.text(), "● Recording .gteg")

                    # Helper to stream 250 Hz frames through host recorder + plugin simulation clock
                    cnt = 1
                    sim_mono = time.monotonic()

                    def _pump_seconds(seconds: float, *, amp_uv: float) -> None:
                        nonlocal cnt, sim_mono
                        n_frames = max(1, int(round(seconds / 0.04)))
                        for _ in range(n_frames):
                            sim_mono += 0.04
                            eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=amp_uv, freq_hz=10.0)
                            cnt += 10
                            buf.recorder.capture(eeg, tel, sim_mono)
                        buf.flush_raw_listeners(timeout=2.0)
                        for _ in range(n_frames):
                            ws.step_simulation(0.04, mono_s=sim_mono)

                    # Warm up 2.0 s clean window before timed runs
                    _pump_seconds(2.1, amp_uv=in_ring_amp_uv)

                    # Run 3 chronological attempts during a single recording:
                    #   #1 Without Aid (#1), #2 Without Aid (#2), #3 With Aid (#1)
                    ws.start_aid_trial("without_aid", duration_s=1.0, mono_s=sim_mono)
                    for _ in range(28):
                        sim_mono += 0.04
                        eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=in_ring_amp_uv, freq_hz=10.0)
                        cnt += 10
                        buf.recorder.capture(eeg, tel, sim_mono)
                        buf.flush_raw_listeners(timeout=2.0)
                        ws.step_simulation(0.04, mono_s=sim_mono)

                    ws.start_aid_trial("without_aid", duration_s=1.0, mono_s=sim_mono)
                    for _ in range(28):
                        sim_mono += 0.04
                        eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=in_ring_amp_uv * 0.35, freq_hz=10.0)
                        cnt += 10
                        buf.recorder.capture(eeg, tel, sim_mono)
                        buf.flush_raw_listeners(timeout=2.0)
                        ws.step_simulation(0.04, mono_s=sim_mono)

                    ws.start_aid_trial("with_aid", duration_s=1.0, mono_s=sim_mono)
                    for _ in range(28):
                        sim_mono += 0.04
                        eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=in_ring_amp_uv, freq_hz=10.0)
                        cnt += 10
                        buf.recorder.capture(eeg, tel, sim_mono)
                        buf.flush_raw_listeners(timeout=2.0)
                        ws.step_simulation(0.04, mono_s=sim_mono)

                    self.assertEqual(len(ws.run_store.runs), 3)
                    self.assertEqual(ws.runs_list_widget.count(), 3)

                    # 2. Click unified top-bar Record button again (`viewer.record_button.click()`) -> stops & enriches .gteg!
                    settled_ok: list[bool] = []
                    loop = QEventLoop()
                    viewer.recording.settled.connect(lambda ok: (settled_ok.append(bool(ok)), loop.quit()))
                    viewer.record_button.click()
                    QTimer.singleShot(10000, loop.quit)
                    loop.exec()

                    self.assertEqual(settled_ok, [True])
                    self.assertTrue(gteg_out.is_file())
                    self.assertEqual(ws.recording_state, "idle")
                    self.assertEqual(ws.recording_status_label.text(), "Record via top bar ●")
                    self.assertIsNotNone(doodle.last_enriched_gteg)
                    assert doodle.last_enriched_gteg is not None
                    self.assertEqual(doodle.last_enriched_gteg.resolve(), gteg_out.resolve())

                    # Verify .gteg archive integrity & protocol_runs enrichment
                    sess = gteg_format.read_gteg(gteg_out, verify_checksums=True)
                    self.assertEqual(sess.raw_eeg.shape[1], 17)
                    self.assertGreater(len(sess.raw_eeg), 1200)
                    self.assertIsNotNone(sess.alpha_10hz)
                    self.assertGreater(len(sess.game_state), 20)

                    proto = sess.manifest["game"]["protocol_runs"]
                    self.assertEqual(len(proto["runs"]), 3)
                    self.assertEqual(
                        [r["button_label"] for r in proto["runs"]],
                        ["Without Aid", "Without Aid", "With Aid"],
                    )
                    self.assertEqual([r["condition_attempt"] for r in proto["runs"]], [1, 2, 1])
                    self.assertEqual([r["participant_id"] for r in proto["runs"]], ["P07", "P07", "P07"])
                    event_phases = [str(e.get("phase") or e.get("event")) for e in sess.events]
                    self.assertEqual(event_phases.count("AID_TRIAL_START"), 3)
                    self.assertEqual(event_phases.count("AID_TRIAL_COMPLETE"), 3)

                    summary = nf_doodle_replay.summarize_doodle_session(gteg_out)
                    self.assertEqual(summary["protocol_run_count"], 3)

                    # 3. Replay .gteg (`ws.replay_gteg_session(gteg_out)`) -> lockstep .gteg + spectrogram + concentric ring!
                    ws.clear_recorded_runs()
                    self.assertEqual(ws.runs_list_widget.count(), 0)

                    self.assertTrue(ws.replay_gteg_session(gteg_out))
                    self.assertTrue(viewer.gteg_importer.is_active)
                    self.assertTrue(viewer.replay_mode)
                    self.assertTrue(ws.replay_mode)
                    # Chronological runs from the .gteg manifest are restored into the UI log during replay!
                    self.assertEqual(ws.runs_list_widget.count(), 3)

                    without_indices = [
                        i for i, st in enumerate(ws._replay_states)
                        if st.get("trial_mode") == "without_aid" and st.get("state") == "playing"
                    ]
                    with_indices = [
                        i for i, st in enumerate(ws._replay_states)
                        if st.get("trial_mode") == "with_aid" and st.get("state") == "playing"
                    ]
                    self.assertGreater(len(without_indices), 0)
                    self.assertGreater(len(with_indices), 0)

                    # Scrub replay slider to `Without Aid` -> host .gteg sample seeks, spectrogram populates, ring MASKED
                    idx_wo = without_indices[len(without_indices) // 2]
                    ws.replay_slider.setValue(idx_wo)
                    self.app.processEvents()
                    pos_wo = viewer.gteg_importer.position_sample
                    spec_wo = ws.spectrogram_widget._snapshot
                    self.assertGreater(pos_wo, 0)
                    self.assertIsNotNone(spec_wo)
                    assert spec_wo is not None
                    self.assertGreater(spec_wo.psd_db.shape[0], 0)
                    self.assertFalse(ws.canvas.aid_visible)
                    self.assertFalse(ws.spectrogram_widget.grab().isNull())

                    # Scrub replay slider forward to `With Aid` -> host .gteg sample advances, spectrogram updates, ring VISIBLE
                    idx_wi = with_indices[len(with_indices) // 2]
                    ws.replay_slider.setValue(idx_wi)
                    self.app.processEvents()
                    pos_wi = viewer.gteg_importer.position_sample
                    spec_wi = ws.spectrogram_widget._snapshot
                    self.assertGreater(pos_wi, pos_wo)
                    self.assertIsNotNone(spec_wi)
                    assert spec_wi is not None
                    self.assertGreater(spec_wi.psd_db.shape[0], 0)
                    self.assertTrue(ws.canvas.aid_visible)

                    ws.exit_replay_mode()
                    self.assertFalse(ws.replay_mode)
                    self.assertFalse(viewer.gteg_importer.is_active)

                    # 4. Render .mp4 gameplay + spectrogram + concentric-ring video (both sync & background QProcess)
                    res_sync = ws.render_replay_video_mp4(
                        gteg_out,
                        sync_mp4,
                        fps=12,
                        max_duration_s=1.5,
                        background=False,
                    )
                    self.assertIsNotNone(res_sync)
                    assert res_sync is not None
                    self.assertTrue(res_sync["created"], res_sync)
                    self.assertTrue(sync_mp4.is_file())
                    self.assertGreater(sync_mp4.stat().st_size, 4096)
                    with sync_mp4.open("rb") as fh:
                        header = fh.read(16)
                    self.assertIn(b"ftyp", header)

                    # Also verify background QProcess UI video export completes cleanly without blocking Qt
                    ws.render_replay_video_mp4(
                        gteg_out,
                        async_mp4,
                        fps=10,
                        max_duration_s=1.0,
                        background=True,
                        open_after=False,
                    )
                    self.assertFalse(ws.export_video_button.isEnabled())
                    proc = ws._video_export_proc
                    self.assertIsNotNone(proc)
                    assert proc is not None
                    loop_vid = QEventLoop()
                    proc.finished.connect(lambda *_a: loop_vid.quit())
                    QTimer.singleShot(25000, loop_vid.quit)
                    loop_vid.exec()
                    self.app.processEvents()

                    self.assertTrue(ws.export_video_button.isEnabled())
                    self.assertTrue(async_mp4.is_file(), ws.status_note.text())
                    self.assertGreater(async_mp4.stat().st_size, 4096)
                finally:
                    viewer.gteg_importer.shutdown()
                    host.unmount_all()
                    viewer.timer.stop()
                    viewer.window_handle.close()
                    viewer.window_handle.deleteLater()
                    self.app.processEvents()

    # ------------------------------------------------------------------
    # 6. Multi-Subject Calibration Isolation, Replay CSV/JSON Export,
    #    Paused Host+Plugin Lockstep Scrubbing, Save-Retry & Zero Warnings
    # ------------------------------------------------------------------
    def test_replay_export_paused_scrub_subject_sync_calibration_isolation_and_zero_warnings(self) -> None:
        import warnings
        from PySide6.QtGui import QFontMetrics

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_out = td_path / "p07_multi_run.gteg"
            mp4_out = td_path / "p07_multi_run.mp4"
            replay_csv = td_path / "replay_exported_runs.csv"
            replay_json = td_path / "replay_exported_runs.json"
            prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)

            with patch("eeg_window.QSettings", return_value=prefs):
                args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
                app_obj, _pipeline = view_eeg.build_pipeline(args)
                viewer = app_obj.viewer
                buf = viewer.buffer
                host = viewer.plugin_host
                viewer.timer.stop()
                viewer.window_handle.resize(1280, 720)
                viewer.window_handle.show()
                self.app.processEvents()

                try:
                    doodle = host.open_plugin("doodle_jump", activate=True)
                    ws = doodle.workspace
                    assert ws is not None
                    ws._tick_timer.stop()

                    # A. Header typography must never clip "Posterior Alpha · 10 Hz" in any pill state
                    for pill_kind, pill_txt in (
                        ("ok", "SIGNAL OK"),
                        ("warmup", "WARMUP 125/500"),
                        ("replay", "REPLAY (.gteg)"),
                    ):
                        ws.alpha_hud._apply_pill_style(pill_kind, pill_txt)
                        self.app.processEvents()
                        req_w = QFontMetrics(ws.alpha_hud.title_label.font()).horizontalAdvance(
                            "Posterior Alpha · 10 Hz"
                        )
                        self.assertGreaterEqual(
                            ws.alpha_hud.title_label.width(),
                            req_w,
                            f"Header title clipped under pill {pill_txt!r}",
                        )

                    # B. Multi-subject calibration isolation: P1 personal calibration must NOT leak onto +Next (P2),
                    #    and switching back to P1 must restore P1's exact CalibrationResult.
                    ws.set_participant("P1")
                    cal_p1 = eeg_plugin_sdk.CalibrationResult(
                        channel_mode="oz",
                        duration_s=20.0,
                        exclude_s=2.0,
                        n_estimates=180,
                        baseline_median_uv2=42.0,
                        baseline_iqr_uv2=6.0,
                        target_uv2=52.5,
                        po7_median_uv2=40.0,
                        oz_median_uv2=42.0,
                        po8_median_uv2=41.0,
                        used_fallback=False,
                        started_mono_s=1.0,
                        finished_mono_s=21.0,
                    )
                    ws._finish_calibration(cal_p1, 21.0)
                    self.assertAlmostEqual(ws.engine.baseline_uv2, 42.0)
                    self.assertIs(ws.engine.calibration, cal_p1)

                    next_pid = ws.add_next_participant()
                    self.assertEqual(next_pid, "P2")
                    self.assertAlmostEqual(ws.engine.baseline_uv2, 15.0)
                    self.assertIsNone(ws.engine.calibration)

                    ws.set_participant("P1")
                    self.assertAlmostEqual(ws.engine.baseline_uv2, 42.0)
                    self.assertIs(ws.engine.calibration, cal_p1)

                    # C. Record 2 chronological runs for P07 with distinct EEG amplitudes
                    ws.clear_recorded_runs()
                    ws.set_participant("P07")
                    ws.engine.set_baseline(18.0, 22.5)
                    in_ring_amp = float(np.sqrt(2.0 * 0.5 * (ws.engine.ring_in_uv2 + ws.engine.ring_out_uv2)))
                    viewer.recording.set_input_available(True)
                    with patch.object(viewer.recording, "choose_file", return_value=gteg_out):
                        viewer.record_button.click()

                    cnt = 1
                    sim_mono = time.monotonic()

                    def _pump(sec: float, amp: float) -> None:
                        nonlocal cnt, sim_mono
                        for _ in range(max(1, int(round(sec / 0.04)))):
                            sim_mono += 0.04
                            eeg, tel = _make_clean_alpha_frame(cnt, 10, amp_uv=amp, freq_hz=10.0)
                            cnt += 10
                            buf.recorder.capture(eeg, tel, sim_mono)
                            buf.flush_raw_listeners(timeout=2.0)
                            ws.step_simulation(0.04, mono_s=sim_mono)

                    _pump(2.0, 6.0)
                    ws.start_aid_trial("without_aid", duration_s=1.0, mono_s=sim_mono)
                    _pump(1.1, 8.0)
                    ws.start_aid_trial("with_aid", duration_s=1.0, mono_s=sim_mono)
                    _pump(1.1, in_ring_amp * 1.4)

                    loop = QEventLoop()
                    viewer.recording.settled.connect(lambda _ok: loop.quit())
                    viewer.record_button.click()
                    QTimer.singleShot(10000, loop.quit)
                    loop.exec()
                    self.assertTrue(gteg_out.is_file())

                    # Clear live runs and switch live subject to P2 before replaying P07's .gteg archive
                    ws.clear_recorded_runs()
                    ws.set_participant("P2")
                    self.assertEqual(len(ws.run_store.runs), 0)

                    self.assertTrue(ws.replay_gteg_session(gteg_out))
                    viewer.gteg_importer.timer.stop()
                    self.app.processEvents()

                    # Replay CSV/JSON export MUST export the 2 archived P07 runs (not 0 from empty live store!)
                    ws.export_active_runs_csv(replay_csv)
                    ws.export_active_runs_json(replay_json)
                    with replay_csv.open("r", encoding="utf-8", newline="") as fh:
                        csv_rows = list(csv.DictReader(fh))
                    self.assertEqual(len(csv_rows), 2)
                    self.assertEqual([r["participant_id"] for r in csv_rows], ["P07", "P07"])
                    self.assertEqual([r["button_label"] for r in csv_rows], ["Without Aid", "With Aid"])
                    json_doc = json.loads(replay_json.read_text(encoding="utf-8"))
                    self.assertEqual(len(json_doc["runs"]), 2)

                    # Pause replay and scrub between Run #1 (low amplitude) and Run #2 (high amplitude):
                    # Subject combo, run list selection, AND paused host viewer._frozen_snapshot must update in lockstep!
                    ws._toggle_replay_play()
                    self.app.processEvents()
                    self.assertTrue(viewer.freeze.isChecked())
                    self.assertIsNotNone(viewer._frozen_snapshot)

                    wo_idx = next(
                        i for i, st in enumerate(ws._replay_states)
                        if st.get("trial_mode") == "without_aid" and st.get("state") == "playing"
                    )
                    wi_idx = [
                        i for i, st in enumerate(ws._replay_states)
                        if st.get("trial_mode") == "with_aid" and st.get("state") == "playing"
                    ][-1]

                    ws.replay_slider.setValue(wo_idx)
                    self.app.processEvents()
                    self.assertEqual(ws.participant_combo.currentText(), "P07")
                    self.assertEqual(ws.runs_list_widget.currentRow(), 0)
                    snap_frozen_wo = viewer._frozen_snapshot
                    assert snap_frozen_wo is not None
                    ptp_wo = float(np.ptp(snap_frozen_wo[0][-125:, 6]))

                    ws.replay_slider.setValue(wi_idx)
                    self.app.processEvents()
                    self.assertEqual(ws.participant_combo.currentText(), "P07")
                    self.assertEqual(ws.runs_list_widget.currentRow(), 1)
                    snap_frozen_wi = viewer._frozen_snapshot
                    assert snap_frozen_wi is not None
                    ptp_wi = float(np.ptp(snap_frozen_wi[0][-125:, 6]))
                    self.assertGreater(
                        ptp_wi,
                        ptp_wo * 1.5,
                        "Paused host ViewerWindow _frozen_snapshot must update in lockstep on replay slider scrub",
                    )

                    # Exiting replay restores live participant P2 and empty live run store
                    ws.exit_replay_mode()
                    self.assertEqual(ws.participant_combo.currentText(), "P2")
                    self.assertEqual(ws.runs_list_widget.count(), 0)

                    # D. Failed save state shows "Save failed · Retry in top bar" and routes top-bar record_button through activate() -> choose_file()
                    viewer.recording.save_failed = True
                    with patch.object(type(buf.recorder), "pending", new_callable=lambda: property(lambda _s: True)):
                        viewer.recording.set_input_available(viewer.recording.has_input)
                        ws._sync_record_state_ui()
                        self.assertTrue(viewer.record_button.isEnabled())
                        self.assertEqual(ws.recording_state, "save_failed")
                        self.assertEqual(ws.recording_status_label.text(), "Save failed · Retry in top bar")
                        with patch.object(viewer.recording, "choose_file", return_value=None) as mock_choose:
                            viewer.record_button.click()
                            mock_choose.assert_called_once()
                    viewer.recording.save_failed = False
                    viewer.recording.set_input_available(True)
                    ws._sync_record_state_ui()

                    # E. MP4 rendering completes with ZERO RuntimeWarnings under -W error::RuntimeWarning
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        mp4_res = nf_doodle_replay.render_doodle_replay_mp4(
                            gteg_out,
                            mp4_out,
                            fps=10,
                            max_duration_s=1.2,
                        )
                    self.assertTrue(mp4_res["created"], mp4_res)
                finally:
                    viewer.gteg_importer.shutdown()
                    host.unmount_all()
                    viewer.timer.stop()
                    viewer.window_handle.close()
                    viewer.window_handle.deleteLater()
                    self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
