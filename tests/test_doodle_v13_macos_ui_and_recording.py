"""Tests for v1.3 Milestone M2: macOS-native Doodle side panels and unified recording state."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import view_eeg  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QFontMetrics, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QFrame,
    QLabel,
    QMainWindow,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
    QWidget,
)

from eeg_controls import CapsuleSwitch, HoverBubbleManager, MacComboBox, MacPushButton, install_hover_bubbles  # noqa: E402
from eeg_glass import GlassSurface  # noqa: E402
from eeg_materials import material_tokens  # noqa: E402
from eeg_stream import DisplaySink  # noqa: E402
from eeg_window import ViewerWindow  # noqa: E402
from plugins.doodle_jump.hud_widgets import _DockedGlassSurface, _plugin_stylesheet  # noqa: E402


class DoodleV13MacOSUiAndRecordingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _open_viewer_with_doodle(self, td_path: Path):
        prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
        patcher = patch("eeg_window.QSettings", return_value=prefs)
        patcher.start()
        self.addCleanup(patcher.stop)

        args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
        win = QMainWindow()
        sink = DisplaySink(6.0, sample_rate=250, notch="60")
        viewer = ViewerWindow(win, args, sink)
        viewer.timer.stop()
        win.resize(1280, 720)
        win.show()
        self.app.processEvents()

        plugin = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
        assert plugin is not None
        ws = plugin.workspace
        assert ws is not None
        ws._tick_timer.stop()
        self.app.processEvents()

        def _cleanup() -> None:
            deadline = time.monotonic() + 3.0
            while viewer.recording.worker is not None and time.monotonic() < deadline:
                QTest.qWait(15)
            viewer.gteg_importer.shutdown()
            viewer.plugin_host.unmount_all()
            win.close()
            win.deleteLater()
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.app.processEvents()

        self.addCleanup(_cleanup)
        return win, sink, viewer, plugin, ws

    def _wait_for_worker(self, viewer: ViewerWindow, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while viewer.recording.worker is not None and time.monotonic() < deadline:
            QTest.qWait(15)
        self.assertIsNone(viewer.recording.worker)
        self.app.processEvents()

    @staticmethod
    def _feed_frames(sink: DisplaySink, viewer: ViewerWindow, start_idx: int = 0, n_frames: int = 3) -> None:
        for f in range(n_frames):
            s0 = start_idx + f * 10
            eeg = np.full((10, 8), 8.0, dtype=np.float32)
            aux = np.ones((10, 9), dtype=np.float32)
            aux[:, 7] = np.arange(s0, s0 + 10, dtype=np.float32)
            sink.step({"eeg": eeg, "telemetry": aux})
        viewer.refresh(force=True)

    def test_docked_glass_surface_solid_flat_and_fold_behavior(self) -> None:
        flat_surf = _DockedGlassSurface(radius=14, flat=True)
        self.addCleanup(flat_surf.deleteLater)
        flat_surf.resize(120, 60)
        self.assertIsInstance(flat_surf, GlassSurface)
        self.assertEqual(flat_surf._sources, ())
        self.assertTrue(flat_surf._backdrop.isNull())

        dummy = QWidget()
        self.addCleanup(dummy.deleteLater)
        flat_surf.set_backdrop(dummy)
        self.assertEqual(flat_surf._sources, ())
        self.assertTrue(flat_surf._backdrop.isNull())

        img_flat = QImage(120, 60, QImage.Format.Format_ARGB32_Premultiplied)
        img_flat.fill(0)
        flat_surf.render(img_flat, QPoint(), renderFlags=QWidget.RenderFlag.DrawChildren)
        self.assertEqual(img_flat.pixelColor(0, 0).alpha(), 0)
        self.assertEqual(img_flat.pixelColor(60, 30).alpha(), 0)

        solid_surf = _DockedGlassSurface(radius=14, solid=True, flat=False)
        self.addCleanup(solid_surf.deleteLater)
        solid_surf.resize(120, 60)
        self.assertTrue(solid_surf._solid)
        img_solid = QImage(120, 60, QImage.Format.Format_ARGB32_Premultiplied)
        img_solid.fill(0)
        solid_surf.render(img_solid, QPoint(), renderFlags=QWidget.RenderFlag.DrawChildren)
        self.assertGreater(img_solid.pixelColor(60, 30).alpha(), 0)

        with tempfile.TemporaryDirectory() as td:
            _win, _sink, _viewer, _plugin, ws = self._open_viewer_with_doodle(Path(td))
            self.assertEqual(len(ws.canvas.findChildren(GlassSurface)), 0)
            self.assertEqual(ws.side_container.width(), 310)
            for surf in (ws.side_container, ws.alpha_hud, ws.controls_card, ws.runs_card, ws.replay_bar):
                self.assertIsInstance(surf, GlassSurface)
                self.assertEqual(surf._sources, ())
                self.assertTrue(surf._backdrop.isNull())

            # Header title must never clip at 1280x720 across any pill text
            for kind, txt in (("ok", "SIGNAL OK"), ("warmup", "WARMUP 125/500"), ("replay", "REPLAY (.gteg)")):
                ws.alpha_hud._apply_pill_style(kind, txt)
                self.app.processEvents()
                req_w = QFontMetrics(ws.alpha_hud.title_label.font()).horizontalAdvance("Posterior Alpha · 10 Hz")
                self.assertGreaterEqual(ws.alpha_hud.title_label.width(), req_w)

            # Folding hides BOTH side_container and side_panel
            ws.set_side_panels_folded(True)
            self.app.processEvents()
            self.assertTrue(ws.side_container.isHidden())
            self.assertTrue(ws.side_panel.isHidden())

            ws.set_side_panels_folded(False)
            self.app.processEvents()
            self.assertFalse(ws.side_container.isHidden())
            self.assertFalse(ws.side_panel.isHidden())

            # Deterministic render mode stops side_container._timer
            ws.side_container._timer.start()
            ws.set_deterministic_render_mode(True)
            self.assertFalse(ws.side_container._timer.isActive())
            ws.set_deterministic_render_mode(False)

    def test_native_macos_controls_minimalist_styling_and_no_hover_bubbles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _win, _sink, viewer, _plugin, ws = self._open_viewer_with_doodle(Path(td))
            mgr = install_hover_bubbles()
            self.assertIsNotNone(mgr)

            # CapsuleSwitch for Headset Tilt
            self.assertIsInstance(ws.tilt_checkbox, CapsuleSwitch)
            self.assertIsInstance(ws.tilt_checkbox, QCheckBox)
            self.assertEqual(ws.tilt_checkbox.text(), "Headset Tilt")

            # MacComboBox for all dropdowns + editable chevron click popup toggle
            for combo in (ws.alpha_hud.mode_combo, ws.participant_combo, ws.guard_combo, ws.sensitivity_combo):
                self.assertIsInstance(combo, MacComboBox)
                opt = QStyleOptionComboBox()
                combo.initStyleOption(opt)
                arrow_rect = combo.style().subControlRect(
                    QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxArrow, combo
                )
                self.assertEqual(arrow_rect.width(), 0)

            self.assertTrue(ws.participant_combo.isEditable())
            chevron_pt = QPoint(ws.participant_combo.width() - 10, ws.participant_combo.height() // 2)
            QTest.mouseClick(ws.participant_combo, Qt.MouseButton.LeftButton, pos=chevron_pt)
            self.app.processEvents()
            self.assertTrue(ws.participant_combo.view().isVisible())
            ws.participant_combo.hidePopup()
            self.app.processEvents()
            self.assertFalse(ws.participant_combo.view().isVisible())

            # All sidebar + replay buttons are MacPushButton and zero saturated blocks exist
            sidebar_buttons = (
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
            for btn in sidebar_buttons:
                self.assertIsInstance(btn, MacPushButton)
                self.assertNotIn(btn.property("accent"), ("without_aid", "with_aid", "record", "primary"))
                self.assertFalse(HoverBubbleManager.is_bubble_button(btn))

            self.assertFalse(HoverBubbleManager.is_bubble_button(ws.tilt_checkbox))
            self.assertFalse(HoverBubbleManager.is_bubble_button(ws.canvas.fold_panels_button))

            # Hairline inspectorRule dividers and updated neurofeedback wording
            rules = ws.side_container.findChildren(QFrame, "inspectorRule")
            self.assertEqual(len(rules), 2)
            for rule in rules:
                self.assertEqual(rule.height(), 1)

            section_texts = {
                lbl.text() for lbl in ws.side_container.findChildren(QLabel) if lbl.property("role") == "section"
            }
            self.assertEqual(section_texts, {"Posterior Alpha · 10 Hz", "Session & Trials", "Chronological Runs"})
            self.assertNotIn("concentric", ws.without_aid_button.toolTip().lower())
            self.assertNotIn("concentric", ws.with_aid_button.toolTip().lower())
            self.assertIn("Target Alpha Bandpower", ws.without_aid_button.toolTip())
            self.assertIn("Target Alpha Bandpower", ws.with_aid_button.toolTip())

            qss_dark = _plugin_stylesheet(material_tokens(False))
            self.assertNotIn("#1d4ed8", qss_dark.lower())
            self.assertNotIn("#0f766e", qss_dark.lower())

            # Light/Dark set_light() propagation
            for is_light in (True, False):
                viewer.set_appearance_mode("light" if is_light else "dark")
                self.app.processEvents()
                self.assertEqual(ws.light, is_light)
                self.assertEqual(ws.side_container._light, is_light)
                self.assertEqual(ws.tilt_checkbox._light, is_light)
                self.assertEqual(ws.alpha_hud.mode_combo._light, is_light)
                self.assertEqual(ws.participant_combo._light, is_light)
                self.assertEqual(ws.guard_combo._light, is_light)
                self.assertEqual(ws.sensitivity_combo._light, is_light)

    def test_unified_recording_controls_and_race_safe_state_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            _win, sink, viewer, _plugin, ws = self._open_viewer_with_doodle(td_path)

            # Redundant sidebar recording buttons are completely removed
            self.assertFalse(hasattr(ws, "start_record_button"))
            self.assertFalse(hasattr(ws, "start_round_and_record"))
            self.assertFalse(hasattr(ws, "record_toggle_button"))
            for btn in ws.findChildren(QPushButton):
                self.assertNotIn("Record", btn.text())
                self.assertNotIn("Stop Rec", btn.text())

            # Separate trial / round start actions remain intact
            self.assertEqual(ws.without_aid_button.text(), "Without Aid")
            self.assertEqual(ws.with_aid_button.text(), "With Aid")
            self.assertEqual(ws.stop_trial_button.text(), "Stop")
            self.assertEqual(ws.start_button.text(), "Start Round")

            # Non-interactive recording status pill starts in idle
            self.assertIsInstance(ws.recording_status_label, QLabel)
            self.assertEqual(ws.recording_status_label.objectName(), "nfRecStatusPill")
            self.assertEqual(ws.recording_state, "idle")
            self.assertEqual(ws.recording_status_label.text(), "Record via top bar ●")

            # Feed initial frames so top-bar Record EEG button enables
            self._feed_frames(sink, viewer, start_idx=0, n_frames=3)
            self.assertTrue(viewer.record_button.isEnabled())

            # 1. Start recording via top-bar RecordControl -> synced "recording" state
            gteg_path = td_path / "unified_rec.gteg"
            with patch.object(viewer.recording, "choose_file", return_value=gteg_path):
                viewer.record_button.click()
            self.app.processEvents()
            self.assertEqual(ws.recording_state, "recording")
            self.assertEqual(ws.recording_status_label.text(), "● Recording .gteg")
            self.assertFalse(ws.replay_button.isEnabled())

            # Separate trial actions work independently while recording
            ws.without_aid_button.click()
            self.assertEqual(ws.engine.trial_mode, "without_aid")
            ws.stop_trial_button.click()
            ws.start_button.click()
            self.assertEqual(ws.engine.state, "playing")

            self._feed_frames(sink, viewer, start_idx=30, n_frames=3)

            # 2. Verify recordingSealed race safety: AT the moment recordingSealed fires
            # (before RecordControl.finish() assigns self.worker), ws.recording_state MUST already be "saving"!
            states_at_sealed: list[tuple[str, bool]] = []
            viewer.recording.recordingSealed.connect(
                lambda _reason: states_at_sealed.append(
                    (ws.recording_state, viewer.recording.worker is not None)
                )
            )
            viewer.record_button.click()  # stops recording via top-bar button
            self.assertEqual(states_at_sealed, [("saving", False)])
            self.assertEqual(ws.recording_state, "saving")
            self.assertEqual(ws.recording_status_label.text(), "Saving .gteg…")

            self._wait_for_worker(viewer)
            self.assertEqual(ws.recording_state, "idle")
            self.assertEqual(ws.recording_status_label.text(), "Record via top bar ●")
            self.assertTrue(ws.replay_button.isEnabled())
            self.assertTrue(gteg_path.is_file())

            # 3. Failed save -> "save_failed", then retry -> "idle"
            self._feed_frames(sink, viewer, start_idx=60, n_frames=3)
            fail_path = td_path / "fail_rec.gteg"
            with patch.object(viewer.recording, "choose_file", return_value=fail_path):
                viewer.record_button.click()
            self.app.processEvents()
            self.assertTrue(sink.recorder.pending)
            self._feed_frames(sink, viewer, start_idx=90, n_frames=3)
            self.assertGreater(sink.recorder.sample_count, 0)
            with patch("eeg_recording.write_gteg", side_effect=OSError("disk full")):
                viewer.recording.finish()
                self._wait_for_worker(viewer)
            self.assertTrue(viewer.recording.save_failed, viewer.recording.message.text())
            self.assertEqual(ws.recording_state, "save_failed")
            self.assertEqual(ws.recording_status_label.text(), "Save failed · Retry in top bar")

            retry_path = td_path / "retry_rec.gteg"
            with patch.object(viewer.recording, "choose_file", return_value=retry_path):
                viewer.record_button.click()
                self._wait_for_worker(viewer)
            self.assertEqual(ws.recording_state, "idle")
            self.assertTrue(retry_path.is_file())

            # 4. Replay mode -> "replay", exit -> "idle" (and toggle_recording is a no-op during replay)
            ws.load_replay_gteg(gteg_path)
            self.app.processEvents()
            self.assertEqual(ws.recording_state, "replay")
            self.assertEqual(ws.recording_status_label.text(), "Replay (.gteg)")
            ws.toggle_recording()
            self.assertEqual(ws.recording_state, "replay")

            ws.exit_replay_mode()
            self.app.processEvents()
            self.assertEqual(ws.recording_state, "idle")
            self.assertEqual(ws.recording_status_label.text(), "Record via top bar ●")


if __name__ == "__main__":
    unittest.main()
