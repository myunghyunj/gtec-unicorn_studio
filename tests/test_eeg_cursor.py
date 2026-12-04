"""Check that the two time plots track the same device scan, including gaps."""

import os
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
import view_eeg
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from eeg_cursor import LinkedTimeCursor


class CursorTest(unittest.TestCase):
    def test_pointer_aligns_right_anchored_arrays_and_respects_extent(self):
        app = QApplication.instance() or QApplication([])
        window = QWidget()
        self.addCleanup(window.close)
        area = window.screen().availableGeometry()
        window.resize(min(600, area.width() - 20), min(430, area.height() - 20))
        layout = QVBoxLayout(window)
        trace, tf = pg.PlotWidget(), pg.PlotWidget()
        for plot, span in ((trace, 1.), (tf, 4.)):
            layout.addWidget(plot)
            plot.setXRange(-span, 0, padding=0)
        window.show()
        app.processEvents()
        cursor = LinkedTimeCursor(trace, tf)
        raw = np.arange(251, dtype=float)
        cursor.set_data(raw, np.ones(1001), 250)
        point = trace.getViewBox().mapViewToScene(QPointF(-.404, .5))
        QTest.mouseMove(trace.viewport(), trace.mapFromScene(point))
        app.processEvents()
        raw_guide, tf_guide = cursor.lines
        self.assertTrue(raw_guide.isVisible() and tf_guide.isVisible())
        self.assertEqual(raw_guide.value(), tf_guide.value())
        scan = 250 + round(250 * raw_guide.value())
        self.assertIn(f"{raw[scan]:.2f} µV", raw_guide.label.format)
        raw[scan] = np.nan
        cursor.set_data(raw, np.ones(1001), 250)
        self.assertIn("Gap", raw_guide.label.format)
        cursor._show(-3.)
        self.assertFalse(raw_guide.isVisible())
        self.assertTrue(tf_guide.isVisible())
        app.sendEvent(tf.viewport(), QEvent(QEvent.Type.Leave))
        self.assertFalse(tf_guide.isVisible())

    def _make_cursor(self):
        app = QApplication.instance() or QApplication([])
        window = QWidget()
        self.addCleanup(window.close)
        window.resize(500, 360)
        layout = QVBoxLayout(window)
        trace, tf = pg.PlotWidget(), pg.PlotWidget()
        for plot, span in ((trace, 1.), (tf, 4.)):
            layout.addWidget(plot)
            plot.setXRange(-span, 0, padding=0)
        window.show()
        app.processEvents()
        cursor = LinkedTimeCursor(trace, tf)
        return app, window, trace, tf, cursor

    def test_nonfinite_inputs_clear_guides_and_handle_none_inverted_and_hidden_plots(self):
        app, _, trace, tf, cursor = self._make_cursor()
        raw = np.arange(251, dtype=float)
        analysis = np.ones(1001, dtype=float)
        cursor.set_data(raw, analysis, 250.0)
        cursor._show(-0.4)
        raw_guide, tf_guide = cursor.lines
        self.assertTrue(raw_guide.isVisible() and tf_guide.isVisible())

        # Non-positive and non-finite rates clear existing guides without crashing.
        for bad_rate in (0.0, -250.0, np.nan, np.inf, -np.inf):
            cursor.set_data(raw, analysis, 250.0)
            cursor._show(-0.4)
            self.assertTrue(raw_guide.isVisible())
            cursor.set_data(raw, analysis, bad_rate)
            self.assertFalse(raw_guide.isVisible())
            self.assertFalse(tf_guide.isVisible())
            self.assertIsNone(cursor.seconds)

        # Non-finite seconds or overflow product clear guides cleanly.
        cursor.set_data(raw, analysis, 250.0)
        for bad_sec in (np.nan, np.inf, -np.inf, 1e308):
            cursor._show(-0.4)
            self.assertTrue(raw_guide.isVisible())
            cursor._show(bad_sec)
            self.assertFalse(raw_guide.isVisible())
            self.assertFalse(tf_guide.isVisible())

        # None samples are normalized safely.
        cursor.set_data(None, None, 250.0)
        cursor._show(-0.4)
        self.assertFalse(raw_guide.isVisible())
        self.assertFalse(tf_guide.isVisible())

        # Inverted X range is normalized; degenerate/non-finite viewRange hides guide.
        cursor.set_data(raw, analysis, 250.0)
        with patch.object(trace.getViewBox(), "viewRange", return_value=[[0.0, -1.0], [0.0, 1.0]]):
            cursor._show(-0.4)
            self.assertTrue(raw_guide.isVisible())
        with patch.object(trace.getViewBox(), "viewRange", return_value=[[np.nan, 0.0], [0.0, 1.0]]):
            cursor._show(-0.4)
            self.assertFalse(raw_guide.isVisible())
        with patch.object(trace.getViewBox(), "viewRange", return_value=[[0.0, 0.0], [0.0, 1.0]]):
            cursor._show(-0.4)
            self.assertFalse(raw_guide.isVisible())

        # Hidden plot skips showing its guide while visible plot still shows.
        tf.hide()
        app.processEvents()
        cursor._show(-0.4)
        self.assertTrue(raw_guide.isVisible())
        self.assertFalse(tf_guide.isVisible())

    def test_detach_plot_destruction_order_and_unknown_viewport_are_safe(self):
        # 1. Deleting tf_plot before trace_plot detaches cleanly with zero RuntimeError.
        app, window, trace, tf, cursor = self._make_cursor()
        raw = np.arange(251, dtype=float)
        cursor.set_data(raw, np.ones(1001), 250.0)
        cursor._show(-0.4)
        tf.setParent(None)
        tf.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        cursor.set_light(True)
        cursor.set_data(raw, np.ones(1001), 250.0)
        cursor._clear()
        cursor.detach()  # Idempotent
        self.assertNotIn(cursor.lines[0], trace.items())
        window.close()

        # 2. Deleting trace_plot before tf_plot removes the guide from tf_plot cleanly.
        app, window2, trace2, tf2, cursor2 = self._make_cursor()
        tf_guide = cursor2.lines[1]
        trace2.setParent(None)
        trace2.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        self.assertNotIn(tf_guide, tf2.items())
        window2.close()

        # 3. Unknown MouseMove source in eventFilter clears guides without StopIteration.
        app, window3, trace3, tf3, cursor3 = self._make_cursor()
        cursor3.set_data(raw, np.ones(1001), 250.0)
        cursor3._show(-0.4)
        self.assertTrue(cursor3.lines[0].isVisible())
        pos = QPointF(10.0, 10.0)
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            pos,
            pos,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        self.assertFalse(cursor3.eventFilter(QWidget(), move))
        self.assertFalse(cursor3.lines[0].isVisible())
        cursor3.detach()
        cursor3.detach()
        window3.close()
