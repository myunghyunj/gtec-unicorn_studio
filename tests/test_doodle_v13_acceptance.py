#!/usr/bin/env python3
"""Black-box acceptance & regression suite for gtec-Unicorn Studio v1.3 (R1-R4).

Verifies end-to-end observable contracts on a mounted `view_eeg` + `doodle_jump`
ViewerWindow under `QT_QPA_PLATFORM=offscreen` with isolated temporary QSettings:
  - R1: Target Alpha Bandpower ring flush bottom-right corner geometry,
        fluorescent green/mint palette (zero blue accents), and neurofeedback wording.
  - R2: Unified macOS inspector surface, hairline dividers, native macOS controls
        (CapsuleSwitch, MacComboBox, MacPushButton), Light/Dark theming, and
        zero header clipping at 1280x720.
  - R3: Top-bar `viewer.record_button` as the sole recording toggle, independent
        trial/round buttons without auto-recording, and race-safe synced state
        (`idle` -> `recording` -> `saving` -> `idle`, `save_failed`, `replay`).
  - R4: Preserved foldable doodle visuals, top-bar-only hover bubbles, concentric-ring
        jump boost physics, unlimited chronological runs, and .gteg + spectrogram
        + replay mode transitions.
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

import view_eeg  # noqa: E402  (also ensures macOS non-hidden Qt plugin mirror)
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QSettings, QTimer  # noqa: E402
from PySide6.QtGui import QFontMetrics, QPainter  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QApplication,
    QCheckBox,
    QFrame,
    QPushButton,
)

import eeg_plugin_sdk  # noqa: E402
import gteg_format  # noqa: E402
from eeg_controls import CapsuleSwitch, HoverBubbleManager, MacComboBox, MacPushButton  # noqa: E402
from eeg_glass import GlassSurface  # noqa: E402
from plugins.doodle_jump.canvas import DoodleJumpCanvas  # noqa: E402
from plugins.doodle_jump.protocol import (  # noqa: E402
    R_IN,
    R_OUT,
    compute_ring_target_boost,
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        QCoreApplication.setApplicationName("gtec-Unicorn Studio")
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_alpha_frame(
    start_counter: int,
    n_rows: int = 10,
    *,
    amp_uv: float = 24.0,
    freq_hz: float = 10.0,
    valid: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize an 8-ch EEG + 9-ch telemetry frame at 250 Hz."""
    t_vec = (np.arange(n_rows, dtype=np.float64) + start_counter) / 250.0
    eeg = np.zeros((n_rows, 8), dtype=np.float32)
    if valid == 1.0 and amp_uv > 0.0:
        eeg[:, 5:8] = (amp_uv * np.sin(2.0 * np.pi * freq_hz * t_vec))[:, None].astype(np.float32)
    tel = np.zeros((n_rows, 9), dtype=np.float32)
    tel[:, 2] = 1.0
    tel[:, 6] = 92.0
    tel[:, 7] = np.arange(start_counter, start_counter + n_rows, dtype=np.float32)
    tel[:, 8] = valid
    return eeg, tel


def _capture_canvas_drawn_text(canvas: DoodleJumpCanvas) -> list[str]:
    """Grab `canvas` and collect every text string passed to `QPainter.drawText`."""
    orig_draw_text = QPainter.drawText
    seen: list[str] = []

    def _spy(self_painter: QPainter, *args, **kwargs):
        for arg in args:
            if isinstance(arg, str):
                seen.append(arg)
        return orig_draw_text(self_painter, *args, **kwargs)

    with patch.object(QPainter, "drawText", _spy):
        canvas.grab()
    return seen


class TestDoodleV13Acceptance(unittest.TestCase):
    """Black-box acceptance & regression checks for v1.3 R1-R4."""

    def setUp(self) -> None:
        self.app = _ensure_qapp()

    def _mount_viewer_with_doodle(
        self,
        td_path: Path,
        *,
        width: int = 1360,
        height: int = 820,
    ):
        prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
        qsettings_patch = patch("eeg_window.QSettings", return_value=prefs)
        qsettings_patch.start()
        self.addCleanup(qsettings_patch.stop)

        args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
        app_obj, _pipeline = view_eeg.build_pipeline(args)
        viewer = app_obj.viewer
        buf = viewer.buffer
        host = viewer.plugin_host
        viewer.timer.stop()
        viewer.window_handle.resize(width, height)
        viewer.window_handle.show()
        self.app.processEvents()

        doodle = host.open_plugin("doodle_jump", activate=True)
        ws = doodle.workspace
        assert ws is not None
        ws._tick_timer.stop()
        self.app.processEvents()

        def _cleanup() -> None:
            try:
                if getattr(viewer, "gteg_importer", None) is not None:
                    viewer.gteg_importer.shutdown()
            finally:
                host.unmount_all()
                viewer.timer.stop()
                viewer.window_handle.close()
                viewer.window_handle.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                self.app.processEvents()

        self.addCleanup(_cleanup)
        return viewer, buf, host, doodle, ws

    # ------------------------------------------------------------------
    # R1 Acceptance: Target Alpha Bandpower Ring
    # ------------------------------------------------------------------
    def test_r1_target_alpha_ring_flush_geometry_green_palette_and_wording(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            viewer, _buf, _host, _doodle, ws = self._mount_viewer_with_doodle(Path(td))
            canvas = ws.canvas

            # 1. Flush bottom-right corner geometry on mounted workspace canvas
            ws.engine.set_baseline(20.0, 25.0)
            mid_uv2 = 0.5 * (ws.engine.ring_in_uv2 + ws.engine.ring_out_uv2)
            est_mid = eeg_plugin_sdk.AlphaEstimate(1, 0, 0, 499, None, 10.2, mid_uv2, mid_uv2, mid_uv2, mid_uv2)
            ws.set_participant("P01")
            ws.start_aid_trial("with_aid", mono_s=10.0)
            for _ in range(5):
                ws.engine.apply_alpha_estimate(est_mid)
            ws.step_simulation(0.02, mono_s=10.2)
            self.app.processEvents()

            ring_rect = canvas.concentric_ring_rect
            self.assertGreater(ring_rect.width(), 120.0)
            self.assertGreater(ring_rect.height(), 120.0)
            self.assertAlmostEqual(ring_rect.right(), float(canvas.width()), places=5)
            self.assertAlmostEqual(ring_rect.bottom(), float(canvas.height()), places=5)

            # Check flush geometry at both normal (720x560) and compact (440x480) standalone canvas sizes
            probe_canvas = DoodleJumpCanvas()
            self.addCleanup(probe_canvas.deleteLater)
            self.addCleanup(probe_canvas.close)
            for cw, ch in ((720, 560), (440, 480)):
                probe_canvas.resize(cw, ch)
                probe_canvas.show()
                self.app.processEvents()
                probe_canvas.grab()
                pr = probe_canvas.concentric_ring_rect
                self.assertAlmostEqual(pr.right(), float(cw), places=5)
                self.assertAlmostEqual(pr.bottom(), float(ch), places=5)

            # 2. Rendered bottom-right corner pixel is inside the ring card border/fill, NOT canvas sky
            img_corner = canvas.grab().toImage()
            dpr_c = img_corner.devicePixelRatio()
            sky_x = max(2, int(round((ring_rect.left() - 20.0) * dpr_c)))
            sky_bottom_px = img_corner.pixelColor(sky_x, img_corner.height() - 2)
            corner_px = img_corner.pixelColor(img_corner.width() - 1, img_corner.height() - 1)
            inner_px = img_corner.pixelColor(img_corner.width() - 4, img_corner.height() - 4)
            self.assertGreater(sky_bottom_px.blue(), sky_bottom_px.green(), f"Expected blue sky gradient, got {sky_bottom_px}")
            self.assertGreater(corner_px.green(), 180, f"Bottom-right corner pixel should be card border, got {corner_px}")
            self.assertGreater(corner_px.green(), corner_px.blue() + 80, f"Corner leaked sky instead of green card border: {corner_px}")
            self.assertLess(inner_px.blue(), sky_bottom_px.blue() - 25, f"Bottom-right interior leaked sky: {inner_px}")

            # 3. Fluorescent green/mint annulus & zero blue ring/status accents
            viewer.set_appearance_mode("dark")
            self.app.processEvents()
            img_dark = canvas.grab().toImage()
            dpr = img_dark.devicePixelRatio()
            rr = canvas.concentric_ring_rect
            top_y = rr.top() + 23.0
            bot_y = rr.bottom() - 22.0
            avail_w = max(32.0, rr.width() - 16.0)
            avail_h = max(32.0, bot_y - top_y)
            max_r_logical = max(18.0, min(avail_w, avail_h) * 0.47)
            cx = int(round(rr.center().x() * dpr))
            cy = int(round((top_y + avail_h * 0.5) * dpr))
            sample_r = int(round(max_r_logical * 0.71 * dpr))

            green_hits = 0
            blue_hits = 0
            for dx, dy in ((sample_r, 0), (-sample_r, 0), (0, sample_r), (0, -sample_r)):
                c = img_dark.pixelColor(cx + dx, cy + dy)
                if c.green() > c.red() + 20 and c.green() > c.blue() + 20:
                    green_hits += 1
                if c.blue() > c.green() + 15:
                    blue_hits += 1
            self.assertEqual(green_hits, 4, "With-Aid target ring annulus must render fluorescent green/mint")
            self.assertEqual(blue_hits, 0, "Target ring annulus must have zero blue accents")

            # Verify no legacy blue accent hexes in trial_badge or plugin stylesheet
            legacy_blues = ("#3b82f6", "#93c5fd", "#155e75", "#0284c7", "#7dd3fc", "#1e40af", "#1d4ed8")
            with_aid_qss = canvas.trial_badge.styleSheet().lower()
            for hex_col in legacy_blues:
                self.assertNotIn(hex_col, with_aid_qss)
                self.assertNotIn(hex_col, ws.styleSheet().lower())

            # 4. Neurofeedback wording across all states (no legacy CONCENTRIC RING / UNDER RING / Korean)
            observed_texts: list[str] = []

            # IN TARGET · BOOST
            texts_in = _capture_canvas_drawn_text(canvas)
            observed_texts.extend(texts_in)
            self.assertIn("Target Alpha Bandpower", texts_in)
            self.assertTrue(any("IN TARGET · BOOST" in t for t in texts_in), texts_in)

            # BELOW TARGET
            low_uv2 = ws.engine.ring_in_uv2 * 0.25
            est_low = eeg_plugin_sdk.AlphaEstimate(2, 0, 0, 499, None, 10.6, low_uv2, low_uv2, low_uv2, low_uv2)
            for _ in range(5):
                ws.engine.apply_alpha_estimate(est_low)
            ws.step_simulation(0.02, mono_s=10.6)
            texts_under = _capture_canvas_drawn_text(canvas)
            observed_texts.extend(texts_under)
            self.assertIn("Target Alpha Bandpower", texts_under)
            self.assertTrue(any("BELOW TARGET" in t for t in texts_under), texts_under)

            # ABOVE TARGET
            high_uv2 = ws.engine.ring_out_uv2 * 2.0
            est_high = eeg_plugin_sdk.AlphaEstimate(3, 0, 0, 499, None, 11.0, high_uv2, high_uv2, high_uv2, high_uv2)
            for _ in range(5):
                ws.engine.apply_alpha_estimate(est_high)
            ws.step_simulation(0.02, mono_s=11.0)
            texts_over = _capture_canvas_drawn_text(canvas)
            observed_texts.extend(texts_over)
            self.assertIn("Target Alpha Bandpower", texts_over)
            self.assertTrue(any("ABOVE TARGET" in t for t in texts_over), texts_over)

            # SIGNAL HOLD
            snap_hold = dict(ws.engine.snapshot(11.2))
            snap_hold["signal_ok"] = False
            canvas.set_snapshot(snap_hold, dt_s=0.0)
            texts_hold = _capture_canvas_drawn_text(canvas)
            observed_texts.extend(texts_hold)
            self.assertIn("Target Alpha Bandpower", texts_hold)
            self.assertTrue(any("SIGNAL HOLD" in t for t in texts_hold), texts_hold)

            # Feedback Masked (`without_aid`) + clean slate trial_badge
            ws.start_aid_trial("without_aid", mono_s=12.0)
            ws.step_simulation(0.02, mono_s=12.02)
            self.app.processEvents()
            wo_badge_qss = canvas.trial_badge.styleSheet().lower()
            for hex_col in legacy_blues:
                self.assertNotIn(hex_col, wo_badge_qss)
            texts_wo = _capture_canvas_drawn_text(canvas)
            observed_texts.extend(texts_wo)
            self.assertIn("Target Alpha Bandpower", texts_wo)
            self.assertIn("Feedback Masked", texts_wo)
            self.assertIn("Alpha boost remains active", texts_wo)

            joined = "\n".join(observed_texts)
            for forbidden in ("CONCENTRIC RING", "UNDER RING", "OVERSHOOT", "Ring Hidden", "원 가림", "동심원"):
                self.assertNotIn(forbidden, joined)

    # ------------------------------------------------------------------
    # R2 Acceptance: macOS-Style Side Panels & Controls
    # ------------------------------------------------------------------
    def test_r2_macos_side_panels_controls_themes_and_unclipped_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            viewer, _buf, _host, _doodle, ws = self._mount_viewer_with_doodle(
                Path(td), width=1280, height=720
            )

            # 1. Unified inspector GlassSurface + flat inner sections + hairline dividers
            self.assertIsInstance(ws.side_container, GlassSurface)
            self.assertTrue(ws.side_container._solid)
            self.assertEqual(ws.side_container._sources, ())
            self.assertTrue(ws.side_container._backdrop.isNull())
            self.assertTrue(ws.side_panel.isAncestorOf(ws.alpha_hud))
            self.assertEqual(len(ws.canvas.findChildren(GlassSurface)), 0)

            for section in (ws.alpha_hud, ws.controls_card, ws.runs_card):
                self.assertIsInstance(section, GlassSurface)
                self.assertTrue(getattr(section, "_flat", False))
                self.assertEqual(section._sources, ())
                self.assertTrue(section._backdrop.isNull())

            rules = ws.side_container.findChildren(QFrame, "inspectorRule")
            self.assertGreaterEqual(len(rules), 2)

            # 2. Native macOS controls & zero saturated accent properties
            self.assertIsInstance(ws.tilt_checkbox, CapsuleSwitch)
            self.assertIsInstance(ws.tilt_checkbox, QCheckBox)
            was_checked = ws.tilt_checkbox.isChecked()
            ws.tilt_checkbox.setChecked(not was_checked)
            self.assertEqual(ws.tilt_checkbox.isChecked(), not was_checked)
            ws.tilt_checkbox.setChecked(was_checked)

            for combo in (
                ws.alpha_hud.mode_combo,
                ws.participant_combo,
                ws.guard_combo,
                ws.sensitivity_combo,
            ):
                self.assertIsInstance(combo, MacComboBox)
            self.assertTrue(ws.participant_combo.isEditable())

            expected_mac_buttons = (
                ws.alpha_hud.fold_button,
                ws.next_participant_button,
                ws.calibrate_button,
                ws.without_aid_button,
                ws.with_aid_button,
                ws.stop_trial_button,
                ws.start_button,
                ws.replay_button,
                ws.export_video_button,
                ws.set_neutral_button,
                ws.popout_button,
                ws.export_runs_csv_button,
                ws.export_runs_json_button,
                ws.clear_runs_button,
                ws.replay_play_btn,
                ws.replay_exit_btn,
            )
            for btn in expected_mac_buttons:
                self.assertIsInstance(btn, MacPushButton)

            for btn in ws.findChildren(QPushButton):
                self.assertNotIn(
                    btn.property("accent"),
                    ("without_aid", "with_aid", "record", "primary"),
                    f"Unexpected saturated accent on {btn.text()!r}",
                )

            # 3. Light & Dark rendering without exceptions + synced native control themes
            for mode, expect_light in (("light", True), ("dark", False), ("light", True)):
                viewer.set_appearance_mode(mode)
                self.app.processEvents()
                self.assertEqual(ws.light, expect_light)
                self.assertEqual(ws.side_container._light, expect_light)
                self.assertEqual(ws.tilt_checkbox._light, expect_light)
                self.assertEqual(ws.alpha_hud.mode_combo._light, expect_light)
                self.assertEqual(ws.participant_combo._light, expect_light)
                self.assertEqual(ws.guard_combo._light, expect_light)
                self.assertEqual(ws.sensitivity_combo._light, expect_light)
                self.assertFalse(ws.grab().isNull())

            # 4. Unclipped PosteriorAlphaHud header at 1280x720 across all pill states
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
                    f"Header clipped at 1280x720 under {pill_txt!r}",
                )

            # 5. All existing controls remain accessible & present
            for ctrl in (
                ws.alpha_hud.mode_combo,
                ws.alpha_hud.fold_button,
                ws.participant_combo,
                ws.next_participant_button,
                ws.calibrate_button,
                ws.without_aid_button,
                ws.with_aid_button,
                ws.stop_trial_button,
                ws.start_button,
                ws.replay_button,
                ws.export_video_button,
                ws.tilt_checkbox,
                ws.set_neutral_button,
                ws.popout_button,
                ws.guard_combo,
                ws.sensitivity_combo,
                ws.runs_list_widget,
                ws.export_runs_csv_button,
                ws.export_runs_json_button,
                ws.clear_runs_button,
            ):
                self.assertIsNotNone(ctrl)
                self.assertTrue(ctrl.isVisible())

    # ------------------------------------------------------------------
    # R3 Acceptance: Unified Top-Bar Recording & Synced State
    # ------------------------------------------------------------------
    def test_r3_unified_top_bar_recording_and_synced_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_out = td_path / "r3_unified.gteg"
            viewer, buf, _host, doodle, ws = self._mount_viewer_with_doodle(td_path)
            viewer.recording.set_input_available(True)

            # 1. No redundant sidebar recording buttons
            self.assertFalse(hasattr(ws, "start_record_button"))
            self.assertFalse(hasattr(ws, "start_round_and_record"))
            self.assertFalse(hasattr(ws, "record_toggle_button"))
            for btn in ws.findChildren(QPushButton):
                txt = btn.text().lower()
                self.assertNotIn("record", txt, f"Unexpected record button in Doodle workspace: {btn.text()!r}")
                self.assertNotIn("stop rec", txt, f"Unexpected stop-rec button in Doodle workspace: {btn.text()!r}")

            # 2. Non-interactive synced status readout starts idle
            self.assertEqual(ws.recording_status_label.objectName(), "nfRecStatusPill")
            self.assertNotIsInstance(ws.recording_status_label, QAbstractButton)
            self.assertEqual(ws.recording_state, "idle")
            self.assertIn("top bar", ws.recording_status_label.text().lower())

            # 3. Without Aid, With Aid, Stop, Start Round work independently without auto-recording
            ws.without_aid_button.click()
            ws.step_simulation(0.02)
            self.assertEqual(ws.engine.trial_mode, "without_aid")
            self.assertFalse(buf.recorder.recording)
            self.assertEqual(ws.recording_state, "idle")

            ws.with_aid_button.click()
            ws.step_simulation(0.02)
            self.assertEqual(ws.engine.trial_mode, "with_aid")
            self.assertFalse(buf.recorder.recording)
            self.assertEqual(ws.recording_state, "idle")

            ws.stop_trial_button.click()
            ws.step_simulation(0.02)
            self.assertFalse(buf.recorder.recording)
            self.assertEqual(ws.recording_state, "idle")

            ws.start_button.click()
            ws.step_simulation(0.02)
            self.assertEqual(ws.engine.state, "playing")
            self.assertFalse(buf.recorder.recording)
            self.assertEqual(ws.recording_state, "idle")

            # 4. Top-bar viewer.record_button drives idle -> recording -> saving -> idle
            with patch.object(viewer.recording, "choose_file", return_value=gteg_out):
                viewer.record_button.click()
            self.app.processEvents()
            self.assertTrue(buf.recorder.recording)
            self.assertEqual(ws.recording_state, "recording")
            self.assertIn("Recording", ws.recording_status_label.text())

            sim_mono = time.monotonic()
            cnt = 1
            for _ in range(60):  # 2.4 s @ 250 Hz
                sim_mono += 0.04
                eeg, tel = _make_alpha_frame(cnt, 10, amp_uv=24.0, freq_hz=10.0)
                cnt += 10
                buf.recorder.capture(eeg, tel, sim_mono)
                buf.flush_raw_listeners(timeout=2.0)
                ws.step_simulation(0.04, mono_s=sim_mono)

            sealed_states: list[str] = []
            viewer.recording.recordingSealed.connect(lambda: sealed_states.append(ws.recording_state))

            settled_ok: list[bool] = []
            loop = QEventLoop()
            viewer.recording.settled.connect(lambda ok: (settled_ok.append(bool(ok)), loop.quit()))

            viewer.record_button.click()
            self.assertIn(ws.recording_state, ("saving", "idle"))
            if not settled_ok:
                QTimer.singleShot(10000, loop.quit)
                loop.exec()
            self.app.processEvents()

            self.assertEqual(settled_ok, [True])
            self.assertEqual(sealed_states, ["saving"])
            self.assertEqual(ws.recording_state, "idle")
            self.assertTrue(gteg_out.is_file())
            self.assertEqual(doodle.last_enriched_gteg.resolve(), gteg_out.resolve())

            sess = gteg_format.read_gteg(gteg_out, verify_checksums=True)
            self.assertIsNotNone(sess.alpha_10hz)
            self.assertIn("game", sess.manifest)

            # 5. Replay & save_failed state coverage
            self.assertTrue(ws.replay_gteg_session(gteg_out))
            self.app.processEvents()
            self.assertEqual(ws.recording_state, "replay")
            self.assertIn("Replay", ws.recording_status_label.text())
            ws.exit_replay_mode()
            self.app.processEvents()
            self.assertEqual(ws.recording_state, "idle")

            viewer.recording.save_failed = True
            with patch.object(type(buf.recorder), "pending", new_callable=lambda: property(lambda _s: True)):
                ws.step_simulation(0.01)
                self.assertEqual(ws.recording_state, "save_failed")
                self.assertIn("Save failed", ws.recording_status_label.text())
            viewer.recording.save_failed = False
            ws.step_simulation(0.01)
            self.assertEqual(ws.recording_state, "idle")

    # ------------------------------------------------------------------
    # R4 Regression: Fold, Hover Bubbles, Physics, Chronological Runs & Replay
    # ------------------------------------------------------------------
    def test_r4_preserved_features_fold_bubbles_physics_runs_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gteg_out = td_path / "r4_regression.gteg"
            csv_out = td_path / "r4_runs.csv"
            json_out = td_path / "r4_runs.json"
            viewer, buf, host, _doodle, ws = self._mount_viewer_with_doodle(td_path)

            # 1. Foldable doodle visuals + host inspector fold lease
            self.assertEqual(ws.canvas.fold_panels_button.objectName(), "nfHudFoldBtn")
            self.assertEqual(ws.alpha_hud.fold_button.objectName(), "nfSidebarFoldBtn")
            self.assertTrue(viewer.inspector_button.isChecked())

            ws.canvas.fold_panels_button.click()
            self.app.processEvents()
            self.assertTrue(ws.side_panels_folded)
            self.assertTrue(ws.side_container.isHidden())
            self.assertTrue(ws.side_panel.isHidden())
            self.assertFalse(viewer.inspector_button.isChecked())

            viewer.map_view_button.click()
            self.app.processEvents()
            self.assertTrue(viewer.inspector_button.isChecked())

            host.open_plugin("doodle_jump", activate=True)
            self.app.processEvents()
            self.assertFalse(viewer.inspector_button.isChecked())

            ws.canvas.fold_panels_button.click()
            self.app.processEvents()
            self.assertFalse(ws.side_panels_folded)
            self.assertFalse(ws.side_container.isHidden())
            self.assertTrue(viewer.inspector_button.isChecked())

            ws.alpha_hud.fold_button.click()
            self.app.processEvents()
            self.assertTrue(ws.side_panels_folded)
            ws.canvas.fold_panels_button.click()
            self.app.processEvents()
            self.assertFalse(ws.side_panels_folded)

            # 2. Top-bar-only icon hover bubbles
            self.assertTrue(HoverBubbleManager.is_bubble_button(viewer.record_button))
            for btn in ws.findChildren(QAbstractButton):
                self.assertFalse(
                    HoverBubbleManager.is_bubble_button(btn),
                    f"Hover bubble must be top-bar only, not enabled on {btn!r}",
                )

            # 3. Concentric-ring jump boost physics (R_IN=0.42, R_OUT=0.78)
            self.assertEqual(R_IN, 0.42)
            self.assertEqual(R_OUT, 0.78)
            self.assertGreater(compute_ring_target_boost(0.60), compute_ring_target_boost(1.20))
            self.assertEqual(compute_ring_target_boost(0.20), 0.0)

            # 4. Unlimited time-ordered Without Aid / With Aid runs + .gteg + spectrogram + replay
            viewer.recording.set_input_available(True)
            ws.set_participant("P09")
            ws.engine.set_baseline(18.0, 22.5)
            in_ring_amp = float(np.sqrt(2.0 * 0.5 * (ws.engine.ring_in_uv2 + ws.engine.ring_out_uv2)))

            with patch.object(viewer.recording, "choose_file", return_value=gteg_out):
                viewer.record_button.click()

            cnt = 1
            sim_mono = time.monotonic()

            def _pump(sec: float, amp: float) -> None:
                nonlocal cnt, sim_mono
                for _ in range(max(1, int(round(sec / 0.04)))):
                    sim_mono += 0.04
                    eeg, tel = _make_alpha_frame(cnt, 10, amp_uv=amp, freq_hz=10.0)
                    cnt += 10
                    buf.recorder.capture(eeg, tel, sim_mono)
                    buf.flush_raw_listeners(timeout=2.0)
                    ws.step_simulation(0.04, mono_s=sim_mono)

            _pump(2.1, in_ring_amp)
            for cond in ("without_aid", "with_aid", "without_aid", "with_aid"):
                ws.start_aid_trial(cond, duration_s=1.0, mono_s=sim_mono)
                _pump(1.1, in_ring_amp)
                snap_now = ws.engine.snapshot(sim_mono)
                self.assertEqual(snap_now["ring_zone"], "in_ring")
                self.assertTrue(snap_now["boost_active"])
                self.assertEqual(snap_now["aid_visible"], cond == "with_aid")

            self.assertEqual(len(ws.run_store.runs), 4)
            self.assertEqual([r.button_label for r in ws.run_store.runs], ["Without Aid", "With Aid", "Without Aid", "With Aid"])
            self.assertEqual([r.condition_attempt for r in ws.run_store.runs], [1, 1, 2, 2])

            ws.export_active_runs_csv(csv_out)
            ws.export_active_runs_json(json_out)
            with csv_out.open("r", encoding="utf-8", newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 4)
            self.assertEqual(len(json.loads(json_out.read_text(encoding="utf-8"))["runs"]), 4)

            loop = QEventLoop()
            viewer.recording.settled.connect(lambda _ok: loop.quit())
            viewer.record_button.click()
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
            self.app.processEvents()

            ws.clear_recorded_runs()
            self.assertEqual(ws.runs_list_widget.count(), 0)
            self.assertTrue(ws.replay_gteg_session(gteg_out))
            self.assertTrue(ws.replay_mode)
            self.assertTrue(viewer.replay_mode)
            self.assertEqual(ws.recording_state, "replay")
            self.assertEqual(ws.runs_list_widget.count(), 4)

            wo_idx = next(
                i for i, st in enumerate(ws._replay_states)
                if st.get("trial_mode") == "without_aid" and st.get("state") == "playing"
            )
            wi_idx = next(
                i for i, st in enumerate(ws._replay_states)
                if st.get("trial_mode") == "with_aid" and st.get("state") == "playing"
            )

            ws.replay_slider.setValue(wo_idx)
            self.app.processEvents()
            self.assertFalse(ws.canvas.aid_visible)
            self.assertIsNotNone(ws.spectrogram_widget._snapshot)

            ws.replay_slider.setValue(wi_idx)
            self.app.processEvents()
            self.assertTrue(ws.canvas.aid_visible)
            self.assertIsNotNone(ws.spectrogram_widget._snapshot)

            ws.exit_replay_mode()
            self.app.processEvents()
            self.assertFalse(ws.replay_mode)
            self.assertEqual(ws.recording_state, "idle")


if __name__ == "__main__":
    unittest.main()
