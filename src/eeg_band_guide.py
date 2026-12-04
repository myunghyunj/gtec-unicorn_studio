"""Frequency brackets linking a band-power row to both spectral views."""

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainterPath
from PySide6.QtWidgets import QGraphicsPathItem
from shiboken6 import isValid

from eeg_materials import material_tokens
from eeg_typography import ui_font


class BandGuide:
    """Bracket the selected interval at the chart edge, leaving the power LUT intact."""

    def __init__(self, fft_plot, stft_plot, channel_color):
        self.band = None
        self.frequency_range = (0., 0.)
        self.channel_color = channel_color
        self.items = []
        for graph in (fft_plot, stft_plot):
            view = graph.getViewBox()
            # Parenting to the view puts these annotations in screen coordinates.
            # They follow plot resizes without taking part in data auto-ranging.
            outline = QGraphicsPathItem(view)
            bracket = QGraphicsPathItem(view)
            tag = pg.TextItem(anchor=(.5, 0) if graph is fft_plot else (1, .5))
            tag.setFont(ui_font(11, QFont.Weight.DemiBold))
            tag.setParentItem(view)
            for z, item in enumerate((outline, bracket, tag), start=12):
                item.setZValue(z)
                item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                item.hide()
            self.items.append((view, outline, bracket, tag))
            view.sigResized.connect(self._draw)
            view.sigRangeChanged.connect(self._draw)

    def detach(self):
        for view, _outline, _bracket, _tag in self.items:
            if isValid(view):
                for signal in (view.sigResized, view.sigRangeChanged):
                    try:
                        signal.disconnect(self._draw)
                    except (RuntimeError, TypeError):
                        pass

    def set_light(self, light):
        colors = material_tokens(light)
        for view, outline, bracket, tag in self.items:
            if not (isValid(view) and isValid(outline) and isValid(bracket) and isValid(tag)):
                continue
            outline.setPen(pg.mkPen(colors["label"], width=3.5))
            bracket.setPen(pg.mkPen(self.channel_color, width=1.6))
            tag.setColor(colors["label"])
            tag.fill = pg.mkBrush(QColor(colors["panel"]))
            tag.update()

    def set_band(self, band):
        self.band = band
        self._draw()

    def set_range(self, lower, upper):
        if self.frequency_range != (lower, upper):
            self.frequency_range = (lower, upper)
            self._draw()

    def _draw(self, *_):
        lower, upper = self.frequency_range
        for index, (view, outline, bracket, tag) in enumerate(self.items):
            if not (isValid(view) and isValid(outline) and isValid(bracket) and isValid(tag)):
                continue
            visible = (self.band is not None and upper > lower
                       and min(self.band[2], upper) > max(self.band[1], lower))
            for item in (outline, bracket, tag):
                item.setVisible(visible)
            if not visible:
                continue
            name, low, high = self.band
            start = max(0., (low - lower) / (upper - lower))
            end = min(1., (high - lower) / (upper - lower))
            width, height = view.width(), view.height()
            path = QPainterPath()
            tag.setText(name)
            if index == 0:  # FFT frequency runs left to right.
                x1, x2 = start * width, end * width
                path.moveTo(x1, 15 if low >= lower else 6)
                path.lineTo(x1, 6)
                path.lineTo(x2, 6)
                path.lineTo(x2, 15 if high <= upper else 6)
                half = tag.boundingRect().width() / 2
                tag.setPos(max(half, min(width - half, (x1 + x2)/2)), 9)
            else:  # Spectrogram frequency runs bottom to top.
                y1, y2 = (1 - start) * height, (1 - end) * height
                path.moveTo(width - (20 if low >= lower else 6), y1)
                path.lineTo(width - 6, y1)
                path.lineTo(width - 6, y2)
                path.lineTo(width - (20 if high <= upper else 6), y2)
                half = tag.boundingRect().height() / 2
                tag.setPos(width - 10, max(half, min(height - half, (y1 + y2)/2)))
            outline.setPath(path)
            bracket.setPath(path)
