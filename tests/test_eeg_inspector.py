"""Spectral controls must change the rendered coordinates, colors and data together."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import view_eeg  # Configure the Qt plugin directory used by the normal entry point.
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt
from PySide6.QtGui import QImage, QPainter, QPicture
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QMainWindow, QStyle, QStyleOptionSpinBox

from eeg_colormaps import DEFAULT_SPECTROGRAM_MAP, EXACT_MATLAB_MAP
import eeg_detail
from eeg_detail import AnalysisCheckBox, ElectrodeDetail
import eeg_detail_widgets
from eeg_materials import MATERIAL_METRICS, material_tokens
from eeg_stream import DisplaySink
from eeg_window import ViewerWindow


def rendered_tick_glyphs(plot, axis, labels):
    """Locate the actual glyph ink in a viewport screenshot using the axis draw positions."""
    snapshot = plot.viewport().grab()
    image = snapshot.toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    pixels = np.frombuffer(image.bits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    pixels = pixels[:, :image.width()]
    dpr = snapshot.devicePixelRatio()
    picture = QPicture()
    with QPainter(picture) as painter:
        if axis.style["tickFont"]:
            painter.setFont(axis.style["tickFont"])
        text_specs = axis.generateDrawSpecs(painter)[2]

    found = {}
    for rect, _, label in text_specs:
        if label not in labels:
            continue
        box = plot.viewportTransform().mapRect(axis.mapRectToScene(rect))
        left, right = int(np.floor(box.left() * dpr)), int(np.ceil(box.right() * dpr)) + 1
        top = max(0, int(np.floor((box.top() - 2) * dpr)))
        bottom = int(np.ceil((box.bottom() + 2) * dpr))
        crop = pixels[top:bottom, left:right]
        if crop.size:
            ink = np.abs(crop - np.median(crop)) > 55
            y, x = np.nonzero(ink)
            if x.size:
                found[label] = ink[y.min():y.max() + 1, x.min():x.max() + 1]
    return found


class ElectrodeInspectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.detail = ElectrodeDetail(6, 250)
        self.detail.show()
        self.app.processEvents()
        t = np.arange(5000) / 250.
        self.samples = 15 * np.sin(2 * np.pi * 10 * t) + 3 * np.sin(2 * np.pi * 20 * t)
        self.detail.set_data(self.samples, epoch_seconds=2, last_sample=len(t) - 1)

    def tearDown(self):
        self.detail.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_stft_defaults_and_stable_calibration(self):
        detail = self.detail
        self.assertIs(detail.tabs.currentWidget(), detail.tf_plot)
        self.assertEqual(detail.colormap.currentData(), DEFAULT_SPECTROGRAM_MAP)
        self.assertEqual(detail.time_span.currentData(), 5.)
        self.assertAlmostEqual(np.diff(detail.tf_plot.viewRange()[0])[0], 5.)
        self.assertGreater(detail.image.image.shape[1], 40)
        detail.colormap.setCurrentIndex(detail.colormap.findData("Intan"))
        detail.db_range.setCurrentIndex(2)
        detail.mode_group.button(0).click()
        detail.mode_group.button(1).click()
        for light in (True, False):
            detail.set_light(light)
            self.assertIs(detail.image.getColorMap(), detail.db_scale.colorMap())
            self.assertEqual(detail.db_scale.colorMap().name, "Intan")
            np.testing.assert_equal(detail.image.getLevels(), [-60, 0])
            np.testing.assert_equal(detail.db_scale.axis.range, [-60, 0])
            for axis in (detail.tf_plot.getAxis("bottom"), detail.db_scale.axis):
                self.assertEqual(axis.labelStyle["color"], material_tokens(light)["secondary"])

    def test_raw_refresh_advances_between_spectra_and_cursor_links_the_same_scan(self):
        detail = self.detail
        image = detail.image.image
        last_analysis = len(self.samples) - 1
        latest = last_analysis + 20
        fresh = np.arange(2500, dtype=float)
        fresh[-9:-6] = np.nan
        detail.set_trace_data(fresh, trace_seconds=10., last_sample=latest)
        time, trace = detail.trace_curve.getData()
        np.testing.assert_array_equal(trace, fresh)
        self.assertEqual(time[-1], 0.)
        self.assertIs(detail.image.image, image)
        self.assertEqual(detail._last_sample, last_analysis)

        cursor = detail.time_cursor
        cursor._show(-2.)
        raw, stft = cursor.lines
        self.assertTrue(raw.isVisible() and stft.isVisible())
        self.assertEqual(latest + round(raw.value() * 250),
                         last_analysis + round(stft.value() * 250))
        cursor.source_index = 1
        cursor._show(-2.)
        self.assertEqual(latest + round(raw.value() * 250),
                         last_analysis + round(stft.value() * 250))

    def test_colorbar_endpoint_glyphs_are_complete_in_the_rendered_view(self):
        detail = self.detail
        axis = detail.db_scale.axis
        for size in ((1130, 785), (620, 415)):
            detail.resize(*size)
            for light in (False, True):
                detail.set_light(light)
                for index in range(detail.db_range.count()):
                    detail.db_range.setCurrentIndex(index)
                    self.app.processEvents()
                    low, high = detail.db_range.currentData()
                    with self.subTest(size=size, light=light, levels=(low, high)):
                        labels = (f"{low:g}", f"{high:g}")
                        endpoints = rendered_tick_glyphs(detail.tf_plot, axis, labels)
                        self.assertCountEqual(endpoints, labels)
                        # Move the identical glyphs well inside the same axis. This
                        # supplies a fully visible reference in the actual font and DPI.
                        span = high - low
                        axis.setTicks([[(low + .3 * span, labels[0]), (low + .7 * span, labels[1])]])
                        self.app.processEvents()
                        reference = rendered_tick_glyphs(detail.tf_plot, axis, labels)
                        self.assertCountEqual(reference, labels)
                        for label in labels:
                            self.assertGreater(reference[label].shape[0], 3)
                            np.testing.assert_array_equal(endpoints[label], reference[label])

    def test_custom_frequency_coordinates_marker_and_visible_peak(self):
        detail = self.detail
        detail.mode_group.button(0).click()
        self.assertIn("Peak 10 Hz", detail.peak_label.text())
        detail.freq_range.setCurrentIndex(detail.freq_range.findData("custom"))
        detail.min_hz.setValue(15.)
        detail.max_hz.setValue(25.)
        detail.marker.setChecked(True)
        detail.harmonics.setValue(2)
        np.testing.assert_equal(detail.tf_plot.viewRange()[1], [15., 25.])
        np.testing.assert_equal(detail.psd_plot.viewRange()[0], [15., 25.])
        self.assertIn("Peak 20 Hz", detail.peak_label.text())
        self.assertFalse(detail.marker_lines[0][0].isVisible())
        self.assertTrue(detail.marker_lines[1][0].isVisible())
        self.assertFalse(detail.marker_lines[2][0].isVisible())
        self.assertLess(detail.min_hz.maximum(), detail.max_hz.value())
        self.assertEqual(detail.max_hz.maximum(), 125.)
        # A narrow range can fall entirely between frequency bins.
        detail.min_hz.setValue(20.22)
        detail.max_hz.setValue(20.23)
        self.assertEqual(detail.peak_label.text(), "")

    def test_replacing_imported_table_refreshes_active_legend_and_image(self):
        detail = self.detail
        detail.set_matlab_colors(["#000000", "#ff0000"])
        self.assertEqual(detail.colormap.currentData(), DEFAULT_SPECTROGRAM_MAP)
        index = detail.colormap.findData(EXACT_MATLAB_MAP)
        detail.colormap.setCurrentIndex(index)
        detail.set_matlab_colors(["#000000", "#00ff00"])
        self.assertEqual(detail.colormap.currentIndex(), index)
        self.assertIs(detail.db_scale.colorMap(), detail.image.getColorMap())
        stops = detail.image.getColorMap().getStops(mode="byte")[1]
        np.testing.assert_equal(stops[-1, :3], [0, 255, 0])

    def test_epoch_edits_and_stft_window_longer_than_visible_span(self):
        detail = self.detail
        edits = []
        detail.epochRequested.connect(edits.append)
        detail.epoch_control.setValue(10.)
        self.assertEqual(edits, [10.])
        self.assertIn("Δf 0.1 Hz", detail.resolution.text())
        left, right = detail.tf_plot.viewRange()[0]
        self.assertAlmostEqual(right - left, 5.)
        image_bounds = detail.image.mapRectToParent(detail.image.boundingRect())
        self.assertGreaterEqual(image_bounds.right() + 1e-8, right)
        self.assertLessEqual(image_bounds.left(), left)
        self.assertGreater(detail.stft_history_seconds(), 15.)
        self.assertGreater(detail.stft_history_seconds(epoch_seconds=20.), 25.)
        detail.set_data(self.samples[:400], epoch_seconds=2)
        self.assertIsNone(detail.image.image)
        self.assertIn("Collecting 400/500", detail.status.text())
        self.assertEqual(edits, [10.])

    def test_manual_trace_scale_accepts_workspace_minimum(self):
        detail = self.detail
        detail.set_scale(.01)
        self.assertFalse(detail.auto.isChecked())
        self.assertEqual(detail.sensitivity.value(), .01)
        self.assertEqual(detail.gain.value(), -2000)
        bottom, top = detail.trace_plot.viewRange()[1]
        self.assertAlmostEqual(top - bottom, .04)

    def test_gain_controls_stay_separate_and_show_the_complete_maximum(self):
        detail = self.detail
        field = detail.sensitivity
        for light in (True, False):
            detail.set_light(light)
            for width, height in ((545, 415), (800, 600), (880, 635), (1130, 825)):
                with self.subTest(light=light, width=width):
                    detail.resize(width, height)
                    detail.set_scale(field.maximum())
                    self.app.processEvents()
                    for previous, following in ((detail.auto, detail.gain), (detail.gain, field)):
                        gap = following.x() - (previous.x() + previous.width())
                        self.assertGreaterEqual(gap, 8)
                    edit = field.lineEdit()
                    available = edit.contentsRect().width() - edit.textMargins().left() - edit.textMargins().right() - 4
                    self.assertGreaterEqual(available, edit.fontMetrics().horizontalAdvance(edit.text()))
                    self.assertIn("1000000.00", edit.text())
                    option = QStyleOptionSpinBox()
                    field.initStyleOption(option)
                    for arrow in (QStyle.SubControl.SC_SpinBoxUp, QStyle.SubControl.SC_SpinBoxDown):
                        rect = field.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, arrow, field)
                        self.assertTrue(rect.isEmpty())
        detail.set_scale(None)
        field.setFocus()
        field.lineEdit().selectAll()
        QTest.keyClicks(field.lineEdit(), "12.34")
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.assertEqual(field.value(), 12.34)
        self.assertFalse(detail.auto.isChecked())
        QTest.keyClick(field, Qt.Key.Key_Up)
        self.assertGreater(field.value(), 12.34)

    def test_long_absolute_potential_ticks_clear_the_vertical_caption(self):
        detail = self.detail
        detail.resize(880, 635)
        data = 24724 + .8 * np.sin(2 * np.pi * np.arange(2000) * 10 / 250)
        detail.set_data(data, epoch_seconds=2)
        detail.set_scale(.3)
        for _ in range(3):
            self.app.processEvents()
            detail.grab()
        axis = detail.trace_plot.getAxis("left")
        picture = QPicture()
        with QPainter(picture) as painter:
            ticks = axis.generateDrawSpecs(painter)[2]
        caption_right = axis.label.mapRectToParent(axis.label.boundingRect()).right()
        self.assertTrue(any(text.startswith("2472") for _, _, text in ticks))
        self.assertTrue(all(rect.left() >= caption_right for rect, _, _ in ticks))
        self.assertAlmostEqual(axis.width(), detail.tf_plot.getAxis("left").width(), places=1)

    def test_compact_raw_axis_shows_complete_unit_and_restores_its_title(self):
        detail = self.detail
        plot = detail.trace_plot
        axis = plot.getAxis("left")
        for mode in (0, 1):
            detail.mode_group.button(mode).click()
            for size, expected in (((545, 415), "µV"), ((1280, 900), "Potential (µV)")):
                with self.subTest(mode=mode, size=size):
                    detail.resize(*size)
                    self.app.processEvents()
                    detail.grab()
                    self.assertTrue(plot.isVisible())
                    self.assertEqual(axis.label.toPlainText().strip(), expected)
                    self.assertEqual(axis.toolTip(), "Potential (µV)")
                    box = plot.viewportTransform().mapRect(axis.label.mapRectToScene(axis.label.boundingRect()))
                    self.assertGreaterEqual(box.top(), 0)
                    self.assertLessEqual(box.bottom(), plot.viewport().height())

    def test_band_guide_tracks_real_frequency_interval_and_leaves_colors_intact(self):
        detail = self.detail
        guide = detail.band_guide
        scale = detail.image.getColorMap()
        pixels = detail.image.image.copy()
        guide.set_band(("Alpha", 8., 12.))
        stft_view, _, bracket, tag = guide.items[1]
        self.assertTrue(bracket.isVisible())
        self.assertEqual(tag.toPlainText(), "Alpha")
        bounds = bracket.path().boundingRect()
        self.assertAlmostEqual(bounds.top() / stft_view.height(), 1 - 12 / 50)
        self.assertAlmostEqual(bounds.bottom() / stft_view.height(), 1 - 8 / 50)
        detail.mode_group.button(0).click()
        detail.freq_range.setCurrentIndex(detail.freq_range.findData("custom"))
        detail.min_hz.setValue(10.)
        detail.max_hz.setValue(20.)
        fft_view, _, bracket, _ = guide.items[0]
        bounds = bracket.path().boundingRect()
        self.assertAlmostEqual(bounds.left(), 0)
        self.assertAlmostEqual(bounds.right() / fft_view.width(), .2)
        detail.min_hz.setValue(15.)
        self.assertFalse(bracket.isVisible())
        guide.set_band(None)
        self.assertIs(detail.image.getColorMap(), scale)
        np.testing.assert_equal(detail.image.image, pixels)

    def test_focused_gain_controls_and_analysis_rail_two_layer_shadow(self):
        for symbol in (
            "STFT_OVERLAP", "UNICORN_BANDS", "GPYPE_BANDS", "band_powers",
            "visible_peak", "density_db", "caption", "AnalysisCheckBox",
            "_RailShadowLayer", "_WorkspaceCanvas",
        ):
            self.assertIs(getattr(eeg_detail, symbol), getattr(eeg_detail_widgets, symbol))
        detail = self.detail
        detail.activateWindow()
        self.assertIsInstance(detail.auto, QCheckBox)
        self.assertIsInstance(detail.marker, QCheckBox)
        self.assertIsInstance(detail.auto, AnalysisCheckBox)
        self.assertEqual(detail.header.height(), MATERIAL_METRICS["detailHeaderHeight"])

        def slider_accent_pixels():
            image = detail.gain.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            raw = np.frombuffer(image.bits(), np.uint8).reshape(image.height(), image.bytesPerLine())
            rgb = raw[:, :4 * image.width()].reshape(image.height(), image.width(), 4)[:, :, :3]
            r, g, b = rgb.transpose(2, 0, 1)
            return int(np.count_nonzero((r < 50) & (g > 90) & (g < 185) & (b > 220)))

        for light in (True, False):
            detail.set_light(light)
            for width, height in ((545, 415), (1130, 825)):
                detail.resize(width, height)
                detail.set_scale(detail.sensitivity.maximum())
                detail.sensitivity.setFocus(Qt.FocusReason.TabFocusReason)
                self.app.processEvents()
                edit = detail.sensitivity.lineEdit()
                available = (
                    edit.contentsRect().width()
                    - edit.textMargins().left()
                    - edit.textMargins().right()
                    - 4
                )
                self.assertGreaterEqual(available, edit.fontMetrics().horizontalAdvance(edit.text()))

            detail.set_scale(20.)
            detail.sensitivity.setFocus(Qt.FocusReason.TabFocusReason)
            self.app.processEvents()
            unfocused_accent = slider_accent_pixels()
            detail.gain.setFocus(Qt.FocusReason.TabFocusReason)
            self.app.processEvents()
            self.assertGreater(slider_accent_pixels(), unfocused_accent + 6)

        detail.resize(960, 720)
        detail.set_light(True)
        if detail.analysis_button.isChecked():
            detail.analysis_button.setChecked(False)
        self.app.processEvents()
        closed_img = detail.workspace.grab().toImage()
        detail.analysis_button.setChecked(True)
        self.app.processEvents()
        self.assertTrue(detail.analysis_rail.isVisible())
        open_img = detail.workspace.grab().toImage()
        dpr = open_img.devicePixelRatio()
        rail_rect = detail.analysis_rail.geometry()
        probe_points = (
            QPoint(max(1, rail_rect.left() - 3), rail_rect.center().y()),
            QPoint(rail_rect.right() + 4, rail_rect.top() + 18),
            QPoint(rail_rect.center().x(), rail_rect.bottom() + 5),
        )
        for pt in probe_points:
            before = closed_img.pixelColor(pt * dpr).lightness()
            after = open_img.pixelColor(pt * dpr).lightness()
            self.assertLess(after, before)
        rail_grab = detail.analysis_rail.grab().toImage()
        center = QPoint(rail_grab.width() // 2, rail_grab.height() // 2)
        self.assertEqual(rail_grab.pixelColor(center).alpha(), 255)

    def test_hide_and_close_collapse_analysis_rail_without_focus_steal_and_detach_cursor(self):
        detail = ElectrodeDetail(2, 250)
        detail.show()
        self.app.processEvents()
        detail.analysis_button.setChecked(True)
        self.app.processEvents()
        self.assertTrue(detail.analysis_rail.isVisible())
        self.assertTrue(detail.dismiss_settings.isEnabled())

        with patch.object(detail.analysis_button, "setFocus") as set_focus:
            detail.hide()
            self.app.processEvents()
            set_focus.assert_not_called()
        self.assertFalse(detail.analysis_button.isChecked())
        self.assertFalse(detail.analysis_rail.isVisible())
        self.assertFalse(detail.dismiss_settings.isEnabled())

        # Re-open and close -> no focus steal, button unchecked, and time_cursor.detach() runs
        detail.show()
        self.app.processEvents()
        detail.analysis_button.setChecked(True)
        self.app.processEvents()
        self.assertFalse(getattr(detail.time_cursor, "_detached", False))
        detached_at_close = []
        checked_at_close = []
        detail.closed.connect(lambda _idx: (
            detached_at_close.append(getattr(detail.time_cursor, "_detached", False)),
            checked_at_close.append(detail.analysis_button.isChecked()),
        ))
        with patch.object(detail.analysis_button, "setFocus") as set_focus:
            detail.close()
            self.app.processEvents()
            set_focus.assert_not_called()
        self.assertEqual(detached_at_close, [True])
        self.assertEqual(checked_at_close, [False])

    def test_range_changed_blocks_reentrant_spectrum_updates_and_clamps_tiny_layout(self):
        detail = self.detail
        detail.freq_range.setCurrentIndex(detail.freq_range.findData("custom"))
        detail.min_hz.setValue(20.0)
        detail.max_hz.setValue(25.0)
        with patch.object(detail, "_plot_spectrum", wraps=detail._plot_spectrum) as plot_spec:
            detail._range_changed()
            self.assertEqual(plot_spec.call_count, 1)

        detail._arrange_workspace(5, 5)
        self.assertGreaterEqual(detail.band_surface.width(), 1)
        self.assertGreaterEqual(detail.band_surface.height(), 1)
        detail.workspace.resize(5, 5)
        detail._size_settings_drawer()
        self.assertGreaterEqual(detail.analysis_rail.width(), 1)
        self.assertGreaterEqual(detail.analysis_rail.height(), 1)

    def test_band_guide_guards_deleted_plot_wrappers_and_null_screen_fallback(self):
        guide = self.detail.band_guide
        guide.set_band(("Alpha", 8.0, 12.0))
        self.detail.psd_plot.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        guide.set_light(True)
        guide.set_band(("Theta", 4.0, 8.0))
        guide._draw()

        with patch("PySide6.QtWidgets.QWidget.screen", return_value=None), \
                patch.object(QApplication, "primaryScreen", return_value=None):
            headless = ElectrodeDetail(0, 250)
            self.addCleanup(headless.close)
            self.assertGreaterEqual(headless.width(), headless.minimumWidth())
            self.assertGreaterEqual(headless.height(), headless.minimumHeight())

    def test_auto_fit_preserves_focused_sensitivity_typing_and_gain_slider_drag(self):
        detail = self.detail
        detail.activateWindow()
        detail.set_scale(None)
        self.assertTrue(detail.auto.isChecked())

        field = detail.sensitivity
        field.setFocus(Qt.FocusReason.TabFocusReason)
        field.lineEdit().selectAll()
        QTest.keyClicks(field.lineEdit(), "42")
        self.app.processEvents()
        typed_text = field.lineEdit().text()
        self.assertTrue(typed_text.startswith("42"))

        # Incoming high-amplitude live update must not overwrite in-progress typing.
        detail.set_data(30.0 * self.samples, epoch_seconds=2, last_sample=len(self.samples) + 10)
        self.app.processEvents()
        self.assertEqual(field.lineEdit().text(), typed_text)

        QTest.keyClick(field, Qt.Key.Key_Return)
        self.app.processEvents()
        self.assertAlmostEqual(field.value(), 42.0, places=2)
        self.assertFalse(detail.auto.isChecked())

        # Dragging the gain slider while Auto-fit is ON must not jump under live frames.
        detail.set_scale(None)
        field.clearFocus()
        detail.set_data(self.samples, epoch_seconds=2, last_sample=len(self.samples) + 20)
        detail.gain.setSliderDown(True)
        saved_gain = detail.gain.value()
        detail.set_data(30.0 * self.samples, epoch_seconds=2, last_sample=len(self.samples) + 30)
        self.assertEqual(detail.gain.value(), saved_gain)
        detail.gain.setSliderDown(False)
        self.app.processEvents()
        self.assertTrue(detail.auto.isChecked())
        self.assertGreater(detail.sensitivity.value(), 100.0)
        self.assertGreater(detail.gain.value(), saved_gain)

    def test_auto_fit_reconciles_sensitivity_after_focus_out_and_preserves_blur_commit(self):
        detail = self.detail
        detail.activateWindow()
        detail.set_scale(None)
        detail.set_data(self.samples, epoch_seconds=2, last_sample=len(self.samples) - 1)
        self.app.processEvents()
        low_scale = detail.sensitivity.value()

        # Focus sensitivity without editing while high-amplitude data arrives -> stays held while focused,
        # then reconciles to auto-fit scale immediately on focus-out while Auto-fit remains ON.
        detail.sensitivity.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        detail.set_data(30.0 * self.samples, epoch_seconds=2, last_sample=len(self.samples) + 10)
        self.app.processEvents()
        self.assertAlmostEqual(detail.sensitivity.value(), low_scale, places=2)

        detail.sensitivity.clearFocus()
        self.app.processEvents()
        self.assertTrue(detail.auto.isChecked())
        self.assertGreater(detail.sensitivity.value(), 100.0)
        self.assertEqual(
            detail.gain.value(),
            round(1000 * np.log10(detail.sensitivity.value())),
        )

        # Typing a manual value and blurring (FocusOut without Return) commits manual scale instead of reverting.
        detail.sensitivity.setFocus(Qt.FocusReason.TabFocusReason)
        detail.sensitivity.lineEdit().selectAll()
        QTest.keyClicks(detail.sensitivity.lineEdit(), "33")
        self.app.processEvents()
        detail.auto.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        self.assertFalse(detail.auto.isChecked())
        self.assertAlmostEqual(detail.sensitivity.value(), 33.0, places=2)

    def test_mouse_closing_analysis_settings_does_not_steal_space_from_pause(self):
        with tempfile.TemporaryDirectory() as td:
            prefs = QSettings(str(Path(td) / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                win = QMainWindow()
                sink = DisplaySink(6.0, sample_rate=250, notch="off")
                viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), sink)
                viewer.timer.stop()
                try:
                    aux = np.ones((20, 9), dtype=np.float64)
                    aux[:, 7] = np.arange(1, 21)
                    sink.step({"eeg": np.ones((20, 8), dtype=np.float32), "telemetry": aux})
                    win.show()
                    viewer.refresh(force=True)
                    self.app.processEvents()
                    self.assertTrue(viewer.freeze.isEnabled())
                    self.assertFalse(viewer.freeze.isChecked())

                    viewer.toggle_detail(6)
                    detail = viewer.details[6]
                    detail.show()
                    detail.activateWindow()
                    self.app.processEvents()

                    # 1. Open and close Analysis Settings by mouse-clicking analysis_button -> Space toggles Pause.
                    QTest.mouseClick(detail.analysis_button, Qt.MouseButton.LeftButton)
                    self.app.processEvents()
                    self.assertTrue(detail.analysis_rail.isVisible())
                    QTest.mouseClick(detail.analysis_button, Qt.MouseButton.LeftButton)
                    self.app.processEvents()
                    self.assertFalse(detail.analysis_rail.isVisible())
                    self.assertFalse(detail.analysis_button.hasFocus())

                    QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
                    self.app.processEvents()
                    self.assertTrue(viewer.freeze.isChecked())
                    self.assertFalse(detail.analysis_rail.isVisible())

                    QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
                    self.app.processEvents()
                    self.assertFalse(viewer.freeze.isChecked())

                    # 2. Open Analysis Settings and close by clicking outside on trace_plot -> Space toggles Pause.
                    QTest.mouseClick(detail.analysis_button, Qt.MouseButton.LeftButton)
                    self.app.processEvents()
                    self.assertTrue(detail.analysis_rail.isVisible())
                    outside_pt = detail.trace_plot.viewport().rect().center()
                    QTest.mouseClick(detail.trace_plot.viewport(), Qt.MouseButton.LeftButton, pos=outside_pt)
                    self.app.processEvents()
                    self.assertFalse(detail.analysis_rail.isVisible())
                    self.assertFalse(detail.analysis_button.hasFocus())

                    QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
                    self.app.processEvents()
                    self.assertTrue(viewer.freeze.isChecked())
                    self.assertFalse(detail.analysis_rail.isVisible())

                    QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
                    self.app.processEvents()
                    self.assertFalse(viewer.freeze.isChecked())

                    # 3. Keyboard Escape dismiss restores keyboard focus onto analysis_button.
                    QTest.mouseClick(detail.analysis_button, Qt.MouseButton.LeftButton)
                    self.app.processEvents()
                    self.assertTrue(detail.analysis_rail.isVisible())
                    detail._dismiss_settings_from_keyboard()
                    self.app.processEvents()
                    self.assertFalse(detail.analysis_rail.isVisible())
                    self.assertTrue(detail.analysis_button.hasFocus())
                    self.assertTrue(getattr(detail.analysis_button, "_keyboard_focus", False))
                finally:
                    viewer.plugin_host.unmount_all()
                    win.close()
                    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
