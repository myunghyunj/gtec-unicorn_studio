"""Check the nd2wsi native UI and tabular-numeral sans type roles on the viewer widgets."""

import os
from pathlib import Path
import plistlib
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import view_eeg  # Use the same macOS Qt bootstrap as the launcher.
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QFontMetricsF, QRawFont
from PySide6.QtWidgets import QApplication, QFormLayout, QLabel, QMainWindow, QToolTip

from eeg_typography import mono_font, tabular_font, ui_font


class ViewerTypographyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        preferences = QSettings(str(Path(directory) / "prefs.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("eeg_window.QSettings", return_value=preferences))
        self.window = QMainWindow()
        self.window.menuBar().setNativeMenuBar(False)
        self.addCleanup(QApplication.setFont, self.app.font())
        self.addCleanup(QToolTip.setFont, QToolTip.font())
        self.addCleanup(self.close_window)
        args = view_eeg.parse_args(["--simulate", "--all-sensors", "--notch", "off"])
        with patch.object(view_eeg, "ViewerApp", return_value=SimpleNamespace(window=self.window)):
            app, pipeline = view_eeg.build_pipeline(args)
        self.addCleanup(pipeline.close)
        self.viewer = app.viewer
        self.viewer.timer.stop()
        samples = np.arange(500)
        tone = 10 * np.sin(2 * np.pi * 10 * samples / 250)
        telemetry = np.zeros((len(samples), 9))
        telemetry[:, 7] = samples
        telemetry[:, 8] = 1
        self.viewer.buffer.step({"eeg": np.tile(tone[:, None], (1, 8)), "telemetry": telemetry})
        self.viewer.refresh()
        self.window.show()
        self.app.processEvents()

    def close_window(self):
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def assert_role(self, font, px, *, mono=False, weight=QFont.Weight.Normal):
        info = QFontInfo(font)
        expected = mono_font(px, weight) if mono else ui_font(px, weight)
        self.assertEqual(info.family(), QFontInfo(expected).family())
        self.assertEqual(info.pixelSize(), px)
        self.assertEqual(font.weight(), int(weight))
        self.assertEqual(info.weight(), QFontInfo(expected).weight())
        # Both UI prose and numeric readouts use proportional system sans-serif (never SF Mono).
        self.assertFalse(info.fixedPitch())
        self.assertNotIn("Mono", info.family())
        self.assertNotIn("Mono", QRawFont.fromFont(font).familyName())
        metrics = QFontMetricsF(font)
        self.assertGreater(metrics.horizontalAdvance("W"), metrics.horizontalAdvance("i"))
        if mono:
            digit_advances = [metrics.horizontalAdvance(ch) for ch in "0123456789"]
            self.assertLess(max(digit_advances) - min(digit_advances), 0.05)

    def test_shell_settings_and_numeric_readouts_share_the_resolved_faces(self):
        viewer = self.viewer
        self.assertIs(tabular_font, mono_font)
        title = next(w for w in viewer.findChildren(QLabel) if w.text() == "Unicorn Hybrid Black")
        viewer.open_settings()
        settings = viewer.settings_dialog
        self.assert_role(QApplication.font(), 13)
        self.assert_role(QToolTip.font(), 12)
        form = settings.findChild(QFormLayout)
        self.assert_role(form.labelForField(settings.epoch).font(), 13)
        self.assert_role(self.window.font(), 13)
        self.assert_role(settings.font(), 13)
        self.assert_role(title.font(), 13, weight=QFont.Weight.DemiBold)
        self.assert_role(viewer.health.font(), 11)
        for label in (
            viewer.battery_text,
            viewer.epoch_label,
            viewer.notch_label,
            viewer.aux,
            settings.resolution,
        ):
            self.assert_role(label.font(), 11, mono=True)
        for field in (settings.span, settings.epoch, viewer.scale):
            self.assert_role(field.font(), 12, mono=True)
        self.assert_role(viewer.canvas._axis_font, 11, mono=True)
        viewer.freeze.click()
        self.assertTrue(viewer.pause_caption.isVisible())
        self.assertRegex(viewer.frozen_at.text(), r"^\d\d:\d\d:\d\d$")
        self.assert_role(viewer.pause_caption.font(), 11)
        self.assert_role(viewer.frozen_at.font(), 11, mono=True)
        self.assertEqual(
            QRawFont.fromFont(ui_font(13)).familyName(),
            QRawFont.fromFont(mono_font(13)).familyName(),
        )
        general = QFontInfo(QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)).family()
        allowed = (general, "SF Pro Text", "SF Pro", "SF Pro Display", "Helvetica Neue", "Arial", "Segoe UI")
        self.assertIn(QFontInfo(title.font()).family(), allowed)

    def test_plotted_ticks_and_rendered_axis_titles_keep_distinct_roles(self):
        self.viewer.toggle_detail(6)
        detail = self.viewer.details[6]
        for mode in ("light", "dark"):
            self.viewer.set_appearance_mode(mode)
            detail.mode_group.button(0).click()
            detail.psd_units.setCurrentIndex(1)
            self.app.processEvents()
            axes = [
                graph.getAxis(side)
                for graph in (detail.trace_plot, detail.psd_plot, detail.tf_plot)
                for side in ("left", "bottom")
            ]
            axes.extend((detail.db_scale.axis, detail.db_scale.getAxis("left")))
            for axis in axes:
                with self.subTest(mode=mode, title=axis.labelText):
                    self.assert_role(axis.style["tickFont"], 11, mono=True)
                    if not axis.labelText:
                        continue
                    # Axis titles use rich text. Inspect the actual text fragment so
                    # an HTML font-size override cannot silently defeat the Qt font.
                    document = axis.label.document()
                    block = document.begin()
                    fragment = block.begin().fragment()
                    self.assertTrue(fragment.isValid())
                    resolved = fragment.charFormat().font().resolve(document.defaultFont())
                    self.assert_role(resolved, 12)

    def test_compact_band_names_ranges_and_values_fit_in_both_themes(self):
        self.viewer.toggle_detail(6)
        detail = self.viewer.details[6]
        detail.resize(detail.minimumSize())
        self.app.processEvents()
        detail.band_button.click()
        for mode in ("dark", "light"):
            self.viewer.set_appearance_mode(mode)
            self.app.processEvents()
            self.assertTrue(detail.band_panel.isVisible())
            alpha = next(row for row in detail.band_panel.rows if row.name_label.text() == "Alpha")
            self.assertEqual(float(alpha.value_label.text()), 50)
            for row in detail.band_panel.rows:
                self.assert_role(row.name_label.font(), 13, weight=QFont.Weight.Medium)
                self.assert_role(row.range_label.font(), 12, mono=True)
                self.assert_role(row.value_label.font(), 13, mono=True)
                for label in (row.name_label, row.range_label, row.value_label):
                    self.assertLessEqual(
                        QFontMetricsF(label.font()).horizontalAdvance(label.text()),
                        label.contentsRect().width(),
                    )
            for widget in (detail.peak_label, detail.resolution, detail.status):
                self.assert_role(widget.font(), 11, mono=True)
            self.assert_role(detail.sensitivity.lineEdit().font(), 12, mono=True)


class LauncherTypographyTest(unittest.TestCase):
    def test_launcher_uses_the_fonts_available_on_the_machine(self):
        contents = Path(__file__).resolve().parents[1] / "gtec-Unicorn-Studio.app" / "Contents"
        with (contents / "Info.plist").open("rb") as stream:
            info = plistlib.load(stream)
        self.assertNotIn("ATSApplicationFontsPath", info)
        self.assertNotIn("UIAppFonts", info)
        self.assertEqual(info.get("CFBundleIconFile"), "AppIcon")
        self.assertIs(info.get("NSHighResolutionCapable"), True)
        self.assertTrue((contents / "Resources" / "AppIcon.icns").is_file())
        font_types = {".ttf", ".otf", ".ttc", ".woff", ".woff2", ".dfont"}
        self.assertFalse(
            [path.name for path in contents.rglob("*") if path.suffix.lower() in font_types]
        )


if __name__ == "__main__":
    unittest.main()
