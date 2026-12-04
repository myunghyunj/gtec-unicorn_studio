"""Exercise the visible band-power readouts at desktop and compact window sizes."""

import math
import os
import unittest

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import view_eeg  # Match the normal entry point's macOS Qt plugin setup.
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFontInfo
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QAbstractButton, QComboBox, QLabel, QProgressBar

from eeg_band_panel import BandMeter, power_reading
from eeg_detail import ElectrodeDetail, UNICORN_BANDS


def widget_rect(widget, ancestor):
    return QRect(widget.mapTo(ancestor, QPoint(0, 0)), widget.size())


def meter_scanline(meter):
    """Read device pixels at the center of each logical column in the rendered meter."""
    image = meter.grab().toImage()
    dpr = image.devicePixelRatio()
    return [image.pixel(int((x + .5) * dpr), image.height() // 2) for x in range(meter.width())]


def relative_luminance(pixel):
    rgb = np.array(QColor.fromRgba(pixel).getRgbF()[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return linear @ [.2126, .7152, .0722]


class BandPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.detail = ElectrodeDetail(6, 250)
        self.detail.resize(1280, 900)
        self.detail.show()
        self.app.processEvents()
        self.panel = self.detail.band_panel

    def tearDown(self):
        self.detail.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def row(self, name):
        return next(row for row in self.panel.rows
                    if row.isVisible() and row.name_label.text() == name)

    def test_absolute_power_follows_analysis_input_and_presets(self):
        time = np.arange(500) / 250
        tone = 10 * np.sin(2 * np.pi * 10 * time)
        raw = 4 * tone + 700
        self.detail.set_data(raw, epoch_seconds=2, display_uv_1d=tone)
        np.testing.assert_array_equal(self.detail.trace_curve.getData()[1], raw)
        self.assertAlmostEqual(float(self.row("Alpha").value_label.text()), 50)
        self.detail.mode_group.button(0).click()
        self.detail.psd_units.setCurrentIndex(1)
        self.assertAlmostEqual(float(self.row("Alpha").value_label.text()), 50)
        # A graph zoom and log PSD display must leave integrated linear band power alone.
        self.detail.freq_range.setCurrentIndex(self.detail.freq_range.findData("custom"))
        self.detail.min_hz.setValue(20)
        self.detail.max_hz.setValue(40)
        self.assertAlmostEqual(self.row("Alpha").meter.fraction * float(self.panel.full_scale), 50)

        boundary = 10 * np.sin(2 * np.pi * 12 * time)
        self.detail.set_data(boundary, epoch_seconds=2)
        # At 12 Hz the periodic Hann assigns 1/6 of power to the lower neighbor.
        self.assertAlmostEqual(float(self.row("Alpha").value_label.text()), 50 / 6, delta=.01)
        self.assertAlmostEqual(float(self.row("Low beta").value_label.text()), 250 / 6, delta=.1)
        self.panel.preset.button(1).click()
        self.assertEqual(sum(row.isVisible() for row in self.panel.rows), 5)
        self.assertAlmostEqual(float(self.row("Alpha").value_label.text()), 50)
        self.assertAlmostEqual(self.row("Alpha").meter.fraction * float(self.panel.full_scale), 50)
        self.assertEqual(self.row("Beta").value_label.text(), "<0.001")
        self.assertEqual(self.row("Beta").unit_label.text(), "nV²")

    def test_distinguishes_zero_power_from_incomplete_or_gapped_epochs(self):
        complete = np.zeros(500)
        gap = complete.copy()
        gap[-12] = np.nan
        for samples, expected in ((complete, "0"), (complete[:-1], "—"),
                                  (gap, "—"), (complete, "0")):
            with self.subTest(samples=len(samples), expected=expected):
                self.detail.set_data(samples, epoch_seconds=2)
                for row in self.panel.rows:
                    if row.isVisible():
                        self.assertEqual(row.value_label.text(), expected)
                        if expected == "0":
                            self.assertTrue(row.meter.isVisible())
                            self.assertEqual(row.meter.fraction, 0)
                        else:
                            self.assertFalse(row.meter.isVisible())
                            self.assertIsNone(row.meter.fraction)

    def test_rendered_lengths_share_one_absolute_linear_scale(self):
        readings = [10., 20., 10., 40., .01, 0., 80.]
        for light in (True, False):
            with self.subTest(light=light):
                self.detail.set_light(light)
                self.panel.set_values(UNICORN_BANDS, [0.] * 6 + [80.], 2)
                self.app.processEvents()
                meters = [row.meter for row in self.panel.rows[:6]]
                empty_tracks = [meter_scanline(meter) for meter in meters]
                self.panel.set_values(UNICORN_BANDS, readings, 2)
                self.app.processEvents()
                self.assertEqual(self.panel.full_scale, 100.)
                self.assertIn("100 µV²", self.panel.scale_label.text())
                self.assertTrue(self.panel.scale_label.isVisible())
                self.assertEqual(len({meter.width() for meter in meters}), 1)
                widths = []
                for meter, baseline, power in zip(meters, empty_tracks, readings):
                    self.assertTrue(meter.isVisible())
                    self.assertEqual(meter.height(), 16)
                    self.assertAlmostEqual(meter.fraction, power / float(self.panel.full_scale))
                    colors = meter_scanline(meter)
                    painted = [x for x in range(len(colors)) if colors[x] != baseline[x]]
                    expected = int(meter.fraction * (meter.width() - 2))
                    self.assertAlmostEqual(len(painted), expected, delta=2)
                    if expected:
                        self.assertLessEqual(painted[0], 2)
                        self.assertAlmostEqual(painted[-1], expected, delta=2)
                        middle = painted[len(painted) // 2]
                        dim, bright = sorted(relative_luminance(scan[middle])
                                             for scan in (colors, baseline))
                        self.assertGreaterEqual((bright + .05) / (dim + .05), 3.)
                    widths.append(len(painted))
                self.assertEqual(widths[0], widths[2])  # Equal power yields equal physical length.
                self.assertAlmostEqual(widths[1], 2 * widths[0], delta=2)
                self.assertEqual(widths[4], 0)  # A subpixel signal has no artificial minimum fill.
                self.assertEqual(widths[5], 0)

    def test_scale_hysteresis_and_missing_row(self):
        # The common scale rounds upward on overload, then requires 25% headroom to shrink.
        for peak, expected_bound in ((101., 200.), (99., 200.), (80., 100.)):
            with self.subTest(peak=peak):
                self.panel.set_values(UNICORN_BANDS, [peak, 50., np.nan, 5., 0., None, -1.], 2)
                self.assertEqual(self.panel.full_scale, expected_bound)
                self.assertEqual(self.row("Theta").meter.fraction, 50. / expected_bound)
                for band in ("Alpha", "High beta", "Gamma"):
                    self.assertIsNone(self.row(band).meter.fraction)
                    self.assertFalse(self.row(band).meter.isVisible())
                self.assertEqual(self.row("Mid beta").meter.fraction, 0)
        self.panel.set_values(UNICORN_BANDS, [2_310_000., 200_000., .74, 1., 0., 0., 0.], 2)
        self.assertEqual(self.panel.full_scale, 5_000_000.)
        self.assertIn("5 mV²", self.panel.scale_label.text())
        self.assertAlmostEqual(self.row("Alpha").meter.fraction, .74 / 5_000_000.)

    def test_one_shared_unit_for_comparable_energies(self):
        readings = [2_310_000, 528_000, 478_000, 101_000, 150_000, 710_000, 540_000]
        self.panel.set_values(UNICORN_BANDS, readings, 2)
        self.assertEqual(self.panel.units_label.text(), "mV²")
        self.assertTrue(self.panel.units_label.isVisible())
        self.assertEqual([row.value_label.text() for row in self.panel.rows],
                         ["2.31", "0.528", "0.478", "0.101", "0.15", "0.71", "0.54"])
        self.assertFalse(any(row.unit_label.isVisible() for row in self.panel.rows))
        self.assertEqual(self.row("Delta").value_label.toolTip(), "2,310,000 µV²")
        self.panel.set_values(UNICORN_BANDS, [2_310_000.12345678] * 7, 2)
        self.assertEqual(self.row("Delta").value_label.toolTip(), "2,310,000.12345678 µV²")

    def test_mixed_magnitudes_have_explicit_units_and_fit_the_narrowest_side_pane(self):
        self.panel.set_values(UNICORN_BANDS, [6_120_000, .74, 181., 1.31, 528_000, 0., np.nan], 2)
        self.detail.resize(800, 500)
        self.app.processEvents()
        self.assertLessEqual(self.panel.width(), self.detail.band_scroll.viewport().width())
        self.assertFalse(self.panel.units_label.isVisible())
        expected = [("6.12", "mV²"), ("0.74", "µV²"), ("181", "µV²"), ("1.31", "µV²"),
                    ("0.528", "mV²"), ("0", "µV²"), ("—", "")]
        for row, (value, unit) in zip(self.panel.rows, expected):
            self.assertEqual((row.value_label.text(), row.unit_label.text()), (value, unit))
            if unit:
                self.assertIn(f"{value} {unit}", row.value_label.accessibleName())
            for label in (row.value_label, row.unit_label):
                self.assertGreaterEqual(label.contentsRect().width(),
                                        label.fontMetrics().horizontalAdvance(label.text()))
        self.assertEqual(self.row("Theta").value_label.toolTip(), "0.74 µV²")
        self.panel.set_values(UNICORN_BANDS, [1e12, 1e10, 500., 0., np.inf, -1., 1e-15], 2)
        self.assertEqual([row.value_label.text() for row in self.panel.rows],
                         ["1", "0.01", "500", "0", "—", "—", "<0.001"])
        self.assertEqual(self.row("Gamma").unit_label.text(), "nV²")
        self.panel.set_values(UNICORN_BANDS, [1e-7] * 7, 2)
        self.assertEqual(self.panel.units_label.text(), "nV²")
        self.assertEqual(self.row("Alpha").value_label.text(), "0.1")
        self.panel.set_values(UNICORN_BANDS, [82_400.] * 7, 2)
        self.assertEqual(self.panel.units_label.text(), "µV²")
        self.assertEqual(self.row("Alpha").value_label.text(), "82,400")

    def test_disconnect_clears_measured_values_immediately(self):
        def send_frame():
            self.panel.set_values(UNICORN_BANDS, [50.] * 7, 2)
        send_frame()
        self.assertEqual(self.row("Alpha").value_label.text(), "50")
        self.assertGreater(self.row("Alpha").meter.fraction, 0)
        self.detail.set_disconnected(True)
        self.assertIsNone(self.panel.full_scale)
        self.assertTrue(all(row.meter.fraction is None for row in self.panel.rows))
        self.assertFalse(any(row.meter.isVisible() for row in self.panel.rows))
        send_frame()
        self.assertIn("Disconnected", self.panel.epoch_label.text())
        self.assertTrue(all(row.value_label.text() == "—" for row in self.panel.rows))
        self.detail.set_disconnected(False)
        self.assertEqual(self.row("Alpha").value_label.text(), "—")
        self.assertIsNone(self.row("Alpha").meter.fraction)
        send_frame()
        self.assertEqual(self.row("Alpha").value_label.text(), "50")
        self.assertAlmostEqual(self.row("Alpha").meter.fraction * float(self.panel.full_scale), 50)

    def test_extreme_mixed_powers_fit_the_narrow_side_panel(self):
        values = [1e38, 2.34e39, 3.45e38, .74, 123., 0., None]
        self.detail.resize(800, 500)
        self.panel.set_values(UNICORN_BANDS, values, 2)
        self.app.processEvents()
        viewport = self.detail.band_scroll.viewport()
        self.assertLessEqual(self.panel.width(), viewport.width())
        self.assertTrue(viewport.rect().contains(widget_rect(self.panel.scale_label, viewport)))
        for row, power in zip(self.panel.rows, values):
            for label in (row.name_label, row.range_label, row.value_label, row.unit_label):
                with self.subTest(band=row.name_label.text(), label=label.text()):
                    self.assertTrue(viewport.rect().contains(widget_rect(label, viewport)))
                    self.assertGreaterEqual(label.contentsRect().width(),
                                            label.fontMetrics().horizontalAdvance(label.text()))
            if power is not None and power > 0:
                unit = "GV²" if power >= 1e30 else "µV²"
                self.assertEqual(row.unit_label.text(), unit)
                multiplier = 1e30 if unit == "GV²" else 1.
                reading = float(row.value_label.text().replace(",", ""))
                self.assertAlmostEqual(reading * multiplier / power, 1., places=2)
                self.assertAlmostEqual(row.meter.fraction, power / float(self.panel.full_scale))

    def test_optional_highlight_follows_preset_and_status_rows_stay_passive(self):
        self.assertEqual(self.panel.preset.checkedId(), 0)
        self.assertIsNone(self.detail.band_guide.band)
        selector = self.detail.highlight_band
        selector.setCurrentIndex(selector.findData("Alpha"))
        self.assertEqual(self.detail.band_guide.band, ("Alpha", 8, 12))
        switch = self.panel.preset.button(1)
        switch.setFocus()
        QTest.keyClick(switch, Qt.Key.Key_Space)
        self.assertEqual(self.panel.preset.checkedId(), 1)
        self.assertEqual(self.detail.band_guide.band, ("Alpha", 8, 13))
        QTest.mouseClick(self.row("Theta"), Qt.MouseButton.LeftButton)
        self.assertEqual(self.detail.band_guide.band, ("Alpha", 8, 13))
        self.panel.preset.button(0).click()
        selector.setCurrentIndex(selector.findData("Low beta"))
        self.panel.preset.button(1).click()
        self.assertIsNone(self.detail.band_guide.band)

    def test_panel_shows_native_preset_buttons_and_only_absolute_readings(self):
        self.detail.set_data(np.sin(2 * np.pi * 10 * np.arange(500) / 250), epoch_seconds=2)
        self.assertFalse(self.panel.findChildren(QComboBox))
        self.assertFalse(self.panel.findChildren(QProgressBar))
        self.assertCountEqual(self.panel.findChildren(QAbstractButton), self.panel.preset.buttons())
        for button in self.panel.preset.buttons():
            self.assertTrue(button.isVisible())
        self.assertIn("µV²", [label.text() for label in self.panel.findChildren(QLabel)])
        for label in self.panel.findChildren(QLabel):
            self.assertNotIn("%", label.text())
        for row in self.panel.rows:
            self.assertNotIn("%", row.accessibleDescription())
            self.assertNotIn("%", row.toolTip())

    def test_desktop_panel_beside_spectrum_and_legible_in_both_themes(self):
        self.detail.set_data(np.full(500, 42.), epoch_seconds=2)
        self.detail.mode_group.button(0).click()
        for light in (True, False):
            with self.subTest(light=light):
                self.detail.set_light(light)
                self.app.processEvents()
                chart = widget_rect(self.detail.spectral_card, self.detail)
                bands = widget_rect(self.panel, self.detail)
                self.assertGreater(bands.left(), chart.right())
                self.assertGreater(min(bands.bottom(), chart.bottom()) -
                                   max(bands.top(), chart.top()), 0)
                self.assertTrue(self.panel.isVisible())
                metrics = self.row("Alpha").value_label.fontMetrics()
                self.assertEqual(metrics.horizontalAdvance("111"), metrics.horizontalAdvance("888"))
                for row in self.panel.rows:
                    for label, min_px in ((row.name_label, 13), (row.range_label, 12),
                                          (row.value_label, 13)):
                        self.assertGreaterEqual(QFontInfo(label.font()).pixelSize(), min_px)
                        self.assertGreaterEqual(label.contentsRect().width(),
                                                label.fontMetrics().horizontalAdvance(label.text()))

        for width, height in ((960, 650), (880, 635), (800, 500)):
            with self.subTest(window=(width, height)):
                self.detail.resize(width, height)
                self.app.processEvents()
                viewport = self.detail.band_scroll.viewport()
                for row in self.panel.rows:
                    self.assertTrue(viewport.rect().contains(widget_rect(row, viewport)))
                    self.assertTrue(viewport.rect().contains(widget_rect(row.meter, viewport)))

    def test_compact_panel_is_one_click_away_and_shows_all_rows_without_scrolling(self):
        self.detail.resize(650, 470)
        self.app.processEvents()
        button = self.detail.band_button
        self.assertTrue(button.isVisibleTo(self.detail))
        self.assertTrue(self.detail.rect().contains(widget_rect(button, self.detail)))
        self.panel.set_values(UNICORN_BANDS, [25.] * 7, 2)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(self.panel.isVisible())
        scroll = self.detail.band_scroll
        self.assertEqual(scroll.verticalScrollBar().maximum(), 0)
        for row in self.panel.rows:
            self.assertTrue(scroll.viewport().rect().contains(widget_rect(row, scroll.viewport())))
            self.assertTrue(row.meter.isVisible())
            self.assertTrue(scroll.viewport().rect().contains(widget_rect(row.meter, scroll.viewport())))
        self.detail.resize(610, 415)
        self.app.processEvents()
        self.assertEqual(scroll.verticalScrollBar().maximum(), 0)
        for row in self.panel.rows:
            self.assertGreaterEqual(row.meter.height(), 12)
            self.assertTrue(scroll.viewport().rect().contains(widget_rect(row, scroll.viewport())))
        self.detail.mode_group.button(0).click()
        self.app.processEvents()
        self.assertTrue(self.detail.psd_plot.isVisible())
        self.assertFalse(self.panel.isVisible())

    def test_standalone_band_meter_defaults_clamping_and_power_reading_overflow(self):
        meter = BandMeter(None)
        self.addCleanup(meter.deleteLater)
        meter.resize(120, 16)
        meter.set_fraction(0.5)
        self.assertFalse(meter.grab().isNull())

        meter.set_fraction(2.5)
        self.assertEqual(meter.fraction, 1.0)
        meter.set_fraction(-0.4)
        self.assertEqual(meter.fraction, 0.0)
        meter.set_fraction(math.nan)
        self.assertIsNone(meter.fraction)
        self.assertFalse(meter.isVisible())
        meter.set_fraction(math.inf)
        self.assertIsNone(meter.fraction)

        # Direct attribute mutation with non-finite value must not crash paintEvent
        meter.fraction = math.nan
        meter.show()
        self.assertFalse(meter.grab().isNull())

        # power_reading guards scale <= 0, non-finite scale, and division/rounding overflow
        self.assertEqual(power_reading(10.0, 0.0), "—")
        self.assertEqual(power_reading(10.0, -1.0), "—")
        self.assertEqual(power_reading(10.0, math.nan), "—")
        self.assertEqual(power_reading(10.0, math.inf), "—")
        self.assertEqual(power_reading(1e308, 1e-6), "1.00e314")
        self.assertEqual(power_reading(1.7976931348623157e308, 1.0), "1.80e308")

        # Extreme tooltips use scientific notation outside [-3, 8]
        self.panel.set_values(UNICORN_BANDS, [1e308, 1e-300, 10.0, 0.0, 0.0, 0.0, 0.0], 2)
        high_tip = self.row("Delta").value_label.toolTip()
        low_tip = self.row("Theta").value_label.toolTip()
        self.assertIn("E+", high_tip)
        self.assertLess(len(high_tip), 30)
        self.assertIn("E-", low_tip)
        self.assertLess(len(low_tip), 30)


if __name__ == "__main__":
    unittest.main()
