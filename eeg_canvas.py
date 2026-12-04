"""Scrolling, calibrated microvolt traces for the Unicorn scalp montage."""

import math
import time

import numpy as np
from pyqtgraph.functions import arrayToQPath
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from eeg_materials import material_tokens
from eeg_typography import mono_font, ui_font

CHANNEL_NAMES = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
CHANNEL_COLORS = ("#748cc2", "#398f9e", "#509567", "#978743",
                  "#b07864", "#9274ba", "#488ec3", "#b37396")
SAMPLE_RATE = 250
DIVISIONS = 4


def _safe_median(values):
    """Compute median without overflowing `(a + b) / 2` on extreme floats."""
    n = values.size
    mid = n // 2
    if n % 2:
        return float(np.partition(values, mid)[mid])
    part = np.partition(values, (mid - 1, mid))
    return float(part[mid - 1]) * 0.5 + float(part[mid]) * 0.5


def _scale_step(value):
    """Round up to a conventional 1, 2, 5 increment."""
    magnitude = 10 ** math.floor(math.log10(value))
    for multiple in (1, 2, 5, 10):
        if multiple * magnitude >= value:
            return multiple * magnitude
    return 10 * magnitude


class WaveformCanvas(QWidget):
    soloRequested = Signal(int)
    scaleRequested = Signal(float)
    effectiveScaleChanged = Signal(float)

    def __init__(self, parent=None, *, sample_rate=SAMPLE_RATE):
        super().__init__(parent)
        self.sample_rate = float(sample_rate)
        if not math.isfinite(self.sample_rate) or self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive and finite")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(240, 215)
        self.setAccessibleName("Scrolling EEG waveforms")
        self.setAccessibleDescription(
            "Hover to inspect a sample. Δ indicates a difference from the lane median. "
            "Option-click to solo, or Option-scroll to adjust gain."
        )
        self.setToolTip("Option-scroll to adjust gain")
        self.setMouseTracking(True)
        self._pointer = None
        self._samples = np.empty((0, 8))
        self._window = 10.0
        self._channels = tuple(range(8))
        self._manual_scale = None
        self._auto_scale = 20.0
        self._emitted_scale = None
        self._last_scale_update = None
        self._trace_cache = None
        self._centered = True
        self._label_font = ui_font(13, QFont.Weight.DemiBold)
        self._axis_font = mono_font(11)
        self._notice_font = ui_font(10, QFont.Weight.Medium)
        self.set_light(False)

    def set_light(self, light):
        tokens = material_tokens(light)
        self._canvas_color = QColor(tokens["canvas"])
        self._axis_color = QColor(tokens["chartAxis"])
        self._division_color = QColor(tokens["chartDivision"])
        self._baseline_color = QColor(tokens["chartBaseline"])
        self._border_color = QColor(tokens["chartBorder"])
        self._time_grid = QColor(tokens["chartGrid"])
        self._warning = QColor(tokens["warning"])
        self._colors = [QColor(code) for code in CHANNEL_COLORS]
        self.update()

    def _sync_effective_scale(self):
        if self._channels:
            self._traces()
        current = float(self.effective_scale)
        if self._emitted_scale is None or abs(current - self._emitted_scale) > 1e-9:
            self._emitted_scale = current
            self.effectiveScaleChanged.emit(current)

    def set_data(self, samples):
        """Set a read-only-by-convention chronological snapshot, in microvolts."""
        samples = np.asarray(samples)
        if samples.ndim != 2 or samples.shape[1] != 8:
            raise ValueError("EEG snapshot must have eight columns")
        self._samples = samples
        self._trace_cache = None
        self._sync_effective_scale()
        self.update()

    def reset_session(self):
        """Clear prior stream samples and auto-scale inertia on session switch."""
        self._samples = np.empty((0, 8), dtype=np.float32)
        self._auto_scale = 20.0
        self._last_scale_update = None
        self._trace_cache = None
        self._sync_effective_scale()
        self.update()

    def set_channels(self, indices):
        selected = tuple(dict.fromkeys(indices))
        if any(i not in range(8) for i in selected):
            raise ValueError("EEG channel index must be in 0..7")
        self._channels = selected
        self._last_scale_update = None
        self._trace_cache = None
        self._sync_effective_scale()
        self.update()

    def set_scale(self, uv_per_division):
        if uv_per_division is not None:
            uv_per_division = float(uv_per_division)
            if not math.isfinite(uv_per_division) or uv_per_division <= 0:
                raise ValueError("Scale must be positive")
        self._manual_scale = uv_per_division
        self._last_scale_update = None
        self._trace_cache = None
        self._sync_effective_scale()
        self.update()

    @property
    def effective_scale(self):
        return self._manual_scale or self._auto_scale

    def set_window(self, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Time window must be positive")
        self._window = float(seconds)
        self._trace_cache = None
        self._sync_effective_scale()
        self.update()

    def set_centered(self, centered):
        """Center each lane on its window median. Stored samples remain untouched."""
        self._centered = bool(centered)
        self._last_scale_update = None
        self._trace_cache = None
        self._sync_effective_scale()
        self.update()

    def _region(self):
        return QRectF(69, 30, max(1, self.width() - 90), max(1, self.height() - 60))

    def mouseMoveEvent(self, event):
        self._pointer = event.position()
        self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._pointer = None
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
            super().wheelEvent(event)
            return
        # Preserve smooth trackpad deltas. One wheel detent changes scale by 10%.
        pixels = event.pixelDelta().y()
        steps = pixels / 36.0 if pixels else event.angleDelta().y() / 120.0
        if steps:
            steps = max(-32, min(32, steps))
            self.scaleRequested.emit(self.effective_scale * 1.1 ** -steps)
        event.accept()

    def mousePressEvent(self, event):
        region = self._region()
        y = event.position().y()
        if (event.modifiers() & Qt.KeyboardModifier.AltModifier
                and event.button() == Qt.MouseButton.LeftButton and self._channels
                and region.top() <= y < region.bottom()):
            row = min(
                len(self._channels) - 1,
                max(0, int((y - region.top()) / region.height() * len(self._channels))),
            )
            self.soloRequested.emit(self._channels[row])
            return
        super().mousePressEvent(event)

    def _traces(self):
        if self._trace_cache is not None:
            return self._trace_cache
        count = max(1, round(self._window * self.sample_rate))
        traces, extents = [], []
        for index in self._channels:
            trace = self._samples[-count:, index]
            valid = np.isfinite(trace)
            finite = trace[valid]
            if not valid.all():
                trace = np.where(valid, trace, np.nan)
            if len(finite):
                baseline = _safe_median(finite) if self._centered else 0.0
                with np.errstate(over="ignore", invalid="ignore"):
                    trace = trace - baseline
                    if self._manual_scale is None:
                        deviations = np.abs(finite - baseline)
                        if np.isfinite(deviations).all():
                            extent = float(np.percentile(deviations, 98))
                            if math.isfinite(extent):
                                extents.append(extent)
            traces.append(trace)
        if extents:
            # Fit the typical electrode; one contaminated row cannot dominate.
            # Gain changes quickly on large activity, slowly during recovery.
            target = max(0.1, float(np.median(extents)) / 1.5)
            if math.isfinite(target):
                now = time.monotonic()
                if self._last_scale_update is None:
                    self._auto_scale = target
                elif abs(target - self._auto_scale) > 0.05 * self._auto_scale:
                    dt = now - self._last_scale_update
                    tau = 0.3 if target > self._auto_scale else 1.5
                    self._auto_scale += (target - self._auto_scale) * -math.expm1(-dt / tau)
                self._last_scale_update = now
        self._trace_cache = traces, self.effective_scale
        return self._trace_cache

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), self._canvas_color)
            self._draw(p)
        finally:
            p.end()

    def _draw(self, p):
        region = self._region()
        if not self._channels:
            p.setPen(self._axis_color)
            p.setFont(ui_font(13))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select an electrode")
            return
        traces, scale = self._traces()
        p.setFont(self._axis_font)
        p.setPen(self._axis_color)
        mode = "Auto" if self._manual_scale is None else "Fixed"
        reference = "median-centered" if self._centered else "zero-centered"
        scale_text = f"{mode} · {scale:.4g} µV/div  ·  {reference}"
        step = _scale_step(max(self._window / max(1, region.width() // 90), 1 / self.sample_rate))
        for i in range(int(self._window / step + 1e-9) + 1):
            age = i * step
            x = region.right() - region.width() * age / self._window
            p.setPen(self._time_grid)
            p.drawLine(QPointF(x, region.top()), QPointF(x, region.bottom()))
            p.setPen(self._axis_color)
            label = f"−{age:g} s" if i else "0 s"
            p.drawText(QRectF(x - 30, region.bottom() + 5, 60, 18),
                       Qt.AlignmentFlag.AlignHCenter, label)

        lane_h = region.height() / len(self._channels)
        x = region.right() - np.arange(len(traces[0]) - 1, -1, -1) * (
            region.width() / (self._window * self.sample_rate))
        for row, (index, trace) in enumerate(zip(self._channels, traces)):
            top = region.top() + row * lane_h
            mid = top + lane_h / 2
            color = self._colors[index]
            p.setPen(self._border_color)
            p.drawLine(QPointF(region.left(), top), QPointF(region.right(), top))
            p.setPen(self._division_color)
            for division in (-1, 1):
                y = mid + division * lane_h / DIVISIONS
                p.drawLine(QPointF(region.left(), y), QPointF(region.right(), y))
            p.setPen(self._baseline_color)
            p.drawLine(QPointF(region.left(), mid), QPointF(region.right(), mid))
            p.setPen(color)
            p.setFont(self._label_font)
            p.drawText(QRectF(9, top, region.left() - 24, lane_h),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       CHANNEL_NAMES[index])

            if trace.size < 2:
                continue
            p.save()
            p.setClipRect(QRectF(region.left(), top + 1, region.width(), lane_h - 2))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(color, 1.0))
            y = mid - np.clip(trace / scale, -4, 4) * (lane_h / DIVISIONS)
            p.drawPath(arrayToQPath(x, y, connect="finite"))
            p.restore()
            if lane_h >= 45 and np.any(np.abs(trace) > scale * DIVISIONS / 2):
                # Warn about the displayed range, not physiological clipping.
                p.setFont(self._notice_font)
                p.setPen(self._warning)
                p.drawText(QRectF(3, mid + 8, region.left() - 17, 15),
                           Qt.AlignmentFlag.AlignRight, "off-scale")
        p.setPen(self._border_color)
        p.drawLine(region.bottomLeft(), region.bottomRight())

        p.setFont(self._axis_font)
        p.setPen(self._axis_color)
        header = QRectF(12, 3, self.width() - 24, 22)
        if self._pointer is not None and region.contains(self._pointer):
            readout = self._draw_cursor(p, region, traces, scale)
            # On a narrow window, give the sample readout the full header.
            metrics = p.fontMetrics()
            if metrics.horizontalAdvance(scale_text + readout) + 32 < header.width():
                p.drawText(header, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           scale_text)
            p.drawText(header, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       readout)
        else:
            if p.fontMetrics().horizontalAdvance(scale_text) > header.width():
                scale_text = f"{mode} · {scale:.4g} µV/div · {'median' if self._centered else 'zero'}"
            p.drawText(header, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       scale_text)

    def _draw_cursor(self, p, region, traces, scale):
        """Snap to the same sample grid that painted the traces."""
        lane_h = region.height() / len(traces)
        row = min(len(traces) - 1, max(0, int((self._pointer.y() - region.top()) / lane_h)))
        age_samples = round((region.right() - self._pointer.x()) / region.width()
                            * self._window * self.sample_rate)
        x = region.right() - age_samples * region.width() / (self._window * self.sample_rate)
        p.save()
        p.setPen(QPen(self._axis_color, 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(x, region.top()), QPointF(x, region.bottom()))
        trace = traces[row]
        value = trace[-1 - age_samples] if age_samples < len(trace) else np.nan
        if np.isfinite(value):
            reference = "from median" if self._centered else "from zero"
            reading = f"{value:+.2f} µV {reference}".replace("-", "−")
            if abs(value) < scale * DIVISIONS / 2:
                y = region.top() + (row + 0.5 - value / (scale * DIVISIONS)) * lane_h
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.setPen(QPen(self._canvas_color, 1))
                p.setBrush(self._colors[self._channels[row]])
                p.drawEllipse(QPointF(x, y), 3.5, 3.5)
        else:
            reading = "No sample"
        p.restore()
        age = f"−{age_samples / self.sample_rate:.3f} s" if age_samples else "0 s"
        channel = CHANNEL_NAMES[self._channels[row]]
        readout = f"{channel}  ·  {age}  ·  {reading}"
        if p.fontMetrics().horizontalAdvance(readout) > self.width() - 24:
            if np.isfinite(value):
                reading = f"{'Δ' if self._centered else ''}{value:+.3g} µV".replace("-", "−")
            readout = f"{channel} · {age} · {reading}"
        return readout
