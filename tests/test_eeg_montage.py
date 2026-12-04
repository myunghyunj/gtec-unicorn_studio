import math
import os
import unittest
from itertools import combinations
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import view_eeg  # Set up the macOS Qt plugin path before constructing the application.
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QAction, QEnterEvent, QKeyEvent, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from eeg_montage import CAP_SITES, MontageView, _spark_paths


class MontagePreviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.map = MontageView()
        self.map.resize(700, 580)
        self.map.show()
        self.app.processEvents()
        self.addCleanup(self.map.close)

    def test_idle_samples_defer_preview_until_hover_and_use_latest_frame(self):
        for button in self.map.buttons:
            QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
        self.map.setAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange, False)
        first = np.zeros((250, 8))
        latest = np.tile(np.arange(250.)[:, None], (1, 8))
        with patch("eeg_montage.QAccessible") as accessibility, \
                patch("eeg_montage._spark_paths", wraps=_spark_paths) as build:
            accessibility.isActive.return_value = False
            self.map.set_samples(first, 250)
            self.map.set_samples(latest, 250)
            build.assert_not_called()
            button = self.map.buttons[2]
            QApplication.sendEvent(button, QEnterEvent(QPointF(), QPointF(), QPointF()))
            build.assert_called_once()
            self.assertIs(build.call_args.args[0], latest)
            self.assertIs(self.map._preview(), button)
            self.assertIsNotNone(button.spark)
            self.assertEqual(build.call_count, 1)

    def test_shared_scale_uses_latest_raw_second(self):
        wave = np.sin(2 * np.pi * 5 * np.arange(250) / 250)
        recent = np.tile(wave[:, None], (1, 8))
        recent[:, 0] += 91
        recent[:, 1] *= 5
        old = np.full_like(recent, 1e5)
        self.map.set_samples(np.vstack((old, recent)), 250)
        a, b = self.map.buttons[:2]
        self.assertIsNotNone(a.spark)
        self.assertIsNotNone(b.spark)
        self.assertEqual(a.scale, b.scale)
        self.assertLessEqual(a.spark.elementCount(), 40)
        self.assertAlmostEqual(b.spark.boundingRect().height() / a.spark.boundingRect().height(), 5)
        self.assertIn("last 1 s", a.toolTip())
        self.assertIn("Shared scale", a.accessibleDescription())

    def test_short_windows_and_missing_scans(self):
        samples = np.full((80, 8), 15.)
        samples[31, :4] = np.nan
        samples[:, 5] = np.nan
        self.map.set_samples(samples, 250)
        path = self.map.buttons[0].spark
        elements = [path.elementAt(i) for i in range(path.elementCount())]
        self.assertGreaterEqual(elements[0].x, .68)
        self.assertEqual(sum(p.isMoveTo() for p in elements), 2)
        self.assertTrue(all(p.y == 0 for p in elements))
        self.assertIsNone(self.map.buttons[5].spark)
        self.map.set_samples(None, 250)
        self.assertTrue(all(b.spark is None for b in self.map.buttons))
        self.assertNotIn("Shared scale", self.map.buttons[0].toolTip())

    def test_resize_preserves_projected_sites_and_hit_targets(self):
        self.map.set_samples(np.zeros((250, 8)), 250)
        for width, height in [(260, 292), (415, 292), (480, 450), (650, 520), (850, 750)]:
            with self.subTest(size=(width, height)):
                self.map.resize(width, height)
                self.app.processEvents()
                buttons = self.map.buttons
                self.assertTrue(all(not a.geometry().intersects(b.geometry())
                                    for a, b in combinations(buttons, 2)))
                self.assertTrue(all(self.map.rect().contains(b.geometry()) for b in buttons))
                center, r = self.map._map_geometry()
                for button in buttons:
                    x, y = CAP_SITES[button.text()]
                    self.assertEqual(button.width(), button.height())
                    marker = QRectF(button.geometry()).center()
                    self.assertLessEqual(abs(marker.x() - center.x() - x*r), .51)
                    self.assertLessEqual(abs(marker.y() - center.y() - y*r), .51)
                for light in (True, False):
                    self.map.set_light(light)
                    self.assertFalse(self.map.grab().isNull())

    def test_contextual_preview_requires_hover_or_keyboard_focus_and_valid_data(self):
        data = np.tile(np.arange(250)[:, None], (1, 8)).astype(float)
        data[:, 5] = np.nan
        self.map.set_samples(data, 250)
        button = self.map.buttons[2]
        QTest.mouseMove(self.map, QPoint(5, 5))
        QTest.mouseMove(button, button.rect().center())
        self.assertIs(self.map._preview(), button)
        missing = self.map.buttons[5]
        QTest.mouseMove(missing, missing.rect().center())
        self.assertIsNone(self.map._preview())
        QTest.mouseMove(button, button.rect().center())
        self.map.set_samples(None, 250)
        self.assertIsNone(self.map._preview())

    def test_space_activates_focused_contact_with_a_window_pause_shortcut(self):
        activations, pauses = [], []
        self.map.toggleRequested.connect(activations.append)
        pause = QAction("Pause", self.map)
        pause.setShortcut(QKeySequence(Qt.Key.Key_Space))
        pause.triggered.connect(lambda: pauses.append(True))
        self.map.addAction(pause)
        self.map.activateWindow()
        button = self.map.buttons[6]
        button.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(button, Qt.Key.Key_Space)
        self.assertEqual(activations, [6])
        self.assertFalse(pauses)
        self.assertTrue(button.isChecked())
        QTest.keyClick(button, Qt.Key.Key_Return)
        self.assertFalse(button.isChecked())

    def test_tiny_resize_extreme_spark_scale_and_return_autorepeat_guard(self):
        self.map.setMinimumSize(0, 0)
        self.map.resize(10, 10)
        self.app.processEvents()
        _, r = self.map._map_geometry()
        self.assertGreaterEqual(r, 1.0)
        for button in self.map.buttons:
            self.assertGreaterEqual(button.width(), 1)
            self.assertGreaterEqual(button.height(), 1)
        self.assertFalse(self.map.grab().isNull())

        extreme = np.zeros((250, 8), dtype=float)
        extreme[100:, :] = 1.5e308
        paths, scale = _spark_paths(extreme, 250)
        self.assertIsNotNone(scale)
        self.assertTrue(math.isfinite(scale))
        self.assertTrue(all(p is not None for p in paths))

        activations = []
        self.map.toggleRequested.connect(activations.append)
        button = self.map.buttons[0]
        repeat_event = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier, "", True
        )
        QApplication.sendEvent(button, repeat_event)
        self.assertEqual(activations, [])
        single_event = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier, "", False
        )
        QApplication.sendEvent(button, single_event)
        self.assertEqual(activations, [0])


if __name__ == "__main__":
    unittest.main()
