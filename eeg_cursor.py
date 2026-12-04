"""Read the same sample time across an electrode's raw trace and spectrogram."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, Qt
from shiboken6 import isValid

from eeg_materials import material_tokens
from eeg_typography import mono_font


class LinkedTimeCursor(QObject):
    def __init__(self, trace_plot, tf_plot):
        super().__init__(trace_plot)
        self.plots = (trace_plot, tf_plot)
        self.lines = []
        self.samples = ((), ())
        self.end_samples = (None, None)
        self.source_index = 0
        self.rate = 0.
        self.seconds = None
        self._detached = False
        for plot in self.plots:
            guide = pg.InfiniteLine(angle=90, movable=False, label=" ",
                                    labelOpts={"position": .88})
            guide.label.setFont(mono_font(11))
            guide.setZValue(20)
            guide.hide()
            plot.addItem(guide, ignoreBounds=True)
            self.lines.append(guide)
            plot.viewport().installEventFilter(self)
            plot.destroyed.connect(self.detach)

    def detach(self, destroyed_obj=None):
        """Idempotently remove cursor guides, event filters, and plot hooks."""
        if self._detached:
            return
        self._detached = True
        self.seconds = None
        self_valid = isValid(self)
        for plot, guide in zip(self.plots, self.lines):
            if plot is destroyed_obj or not isValid(plot):
                continue
            try:
                plot.destroyed.disconnect(self.detach)
            except (RuntimeError, TypeError):
                pass
            try:
                viewport = plot.viewport()
                if self_valid and viewport is not None and isValid(viewport):
                    viewport.removeEventFilter(self)
            except RuntimeError:
                pass
            if isValid(guide):
                try:
                    guide.hide()
                    plot.removeItem(guide)
                except RuntimeError:
                    pass

    def set_light(self, light):
        if self._detached:
            return
        tokens = material_tokens(light)
        for guide in self.lines:
            if not isValid(guide):
                continue
            guide.setPen(pg.mkPen(tokens["secondary"], style=Qt.PenStyle.DashLine))
            guide.label.setColor(tokens["label"])
            guide.label.fill = pg.mkBrush(tokens["panel"])
            guide.label.update()

    def set_data(self, trace, analysis, rate, *, trace_end=None, analysis_end=None):
        if self._detached:
            return
        self.samples = (() if trace is None else trace, () if analysis is None else analysis)
        self.end_samples = (trace_end, analysis_end)
        self.rate = rate
        if self.seconds is not None:
            self._show(self.seconds)

    def eventFilter(self, source, event):
        if self._detached:
            return False
        if event.type() in (QEvent.Type.Leave, QEvent.Type.Hide):
            self._clear()
        elif event.type() == QEvent.Type.MouseMove:
            source_plot = next(
                (p for p in self.plots if isValid(p) and p.viewport() is source),
                None,
            )
            if source_plot is None:
                self._clear()
                return False
            point = source_plot.mapToScene(event.position().toPoint())
            view = source_plot.getViewBox()
            if view is not None and view.sceneBoundingRect().contains(point):
                self.source_index = self.plots.index(source_plot)
                self._show(view.mapSceneToView(point).x())
            else:
                self._clear()
        return False

    def _clear(self):
        if self.seconds is not None:
            self.seconds = None
        for guide in self.lines:
            if isValid(guide) and guide.isVisible():
                guide.hide()

    def _show(self, seconds):
        if self._detached:
            return
        if isinstance(self.rate, (bool, np.bool_)) or isinstance(seconds, (bool, np.bool_)):
            self._clear()
            return
        try:
            rate = float(self.rate)
            sec = float(seconds)
        except (TypeError, ValueError):
            self._clear()
            return
        product = sec * rate
        if not (np.isfinite(rate) and rate > 0 and np.isfinite(sec) and np.isfinite(product)):
            self._clear()
            return
        # Each chart's X=0 is its own latest sample. The raw strip can advance
        # between STFT frames, so link by device sample, not identical X values.
        source_offset = round(product)
        source_end = self.end_samples[self.source_index]
        self.seconds = sec
        for i, (plot, guide, samples) in enumerate(zip(self.plots, self.lines, self.samples)):
            if not (isValid(plot) and isValid(guide)):
                continue
            if not plot.isVisible():
                guide.hide()
                continue
            if samples is None:
                samples = ()
            offset = source_offset
            if source_end is not None and self.end_samples[i] is not None:
                offset += source_end - self.end_samples[i]
            age = offset / rate
            view = plot.getViewBox()
            if view is None:
                guide.hide()
                continue
            first, last = view.viewRange()[0]
            if not (np.isfinite(first) and np.isfinite(last)):
                guide.hide()
                continue
            if first > last:
                first, last = last, first
            index = len(samples) - 1 + offset
            if not (first < last and first <= age <= last and 0 <= index < len(samples)):
                guide.hide()
                continue
            label = f"{age:.3f} s"
            if i == 0:
                sample = samples[index]
                label += f"   {sample:.2f} µV" if np.isfinite(sample) else "   Gap"
            guide.setPos(age)
            guide.show()
            guide.label.setFormat(label)
