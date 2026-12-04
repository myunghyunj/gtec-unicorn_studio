"""Headset-frame motion inspector for Unicorn Hybrid Black measurements."""

import math
import time

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from eeg_glass import resolved_widget_light
from eeg_materials import MATERIAL_METRICS, material_palette, material_tokens
from eeg_toolbar import MacPushButton, native_controls_qss
from eeg_typography import mono_font, ui_font


# Data-invariant X/Y/Z sensor axis colors (identical in Light and Dark appearances).
AXIS_DATA_COLORS = ("#45a798", "#ae8ad2", "#649cde")


def _vector(values):
    if values is None or len(values) != 3:
        return None
    result = tuple(float(item) for item in values)
    return result if all(math.isfinite(item) for item in result) else None


def _format_signed_component(value: float, unit: str, *, compact: bool = False) -> str:
    """Format a signed axis component using Unicode minus (U+2212) to match '+' width."""
    if compact:
        formatted = f"{value:+.1e}"
    else:
        formatted = f"{value:+.2f}" if unit == "g" else f"{value:+.1f}"
    return formatted.replace("-", "−")


class _VectorPlot(QWidget):
    """Oblique projection with signed components printed alongside the axes."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumSize(158, 84)
        self.vector = None
        self.unit = "g"
        self.ink = None
        self._light = False
        self.axis_font = ui_font(11, QFont.Weight.Medium)
        self.value_font = mono_font(11)
        self.setAccessibleName("Headset motion vector and signed axis measurements")

    def set_light(self, light):
        self._light = bool(light)
        tokens = material_tokens(self._light)
        self.ink = QColor(tokens["label"])
        self.update()

    def sizeHint(self):
        return QSize(200, 90)

    def paintEvent(self, event):
        tokens = material_tokens(self._light)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            fg = self.ink or QColor(tokens["label"])
            grid = QColor(tokens["chartBorder"])
            axes = [QPointF(.87, .38), QPointF(-.87, .38), QPointF(0, -.97)]
            colors = [QColor(code) for code in AXIS_DATA_COLORS]
            origin = QPointF(self.width() * .28, self.height() * .48)
            radius = min(self.width() * .19, self.height() * .34)
            p.setFont(self.axis_font)
            for i, axis in enumerate(axes):
                p.setPen(QPen(grid, 1, Qt.PenStyle.DotLine))
                p.drawLine(origin, origin - axis * radius)
                p.setPen(QPen(colors[i], 1.25))
                p.drawLine(origin, origin + axis * radius)
                end = origin + axis * (radius + 8)
                p.drawText(QRectF(end.x() - 6, end.y() - 7, 12, 14),
                           Qt.AlignmentFlag.AlignCenter, "XYZ"[i])
            col = self.width() * .56
            for i, axis_label in enumerate("XYZ"):
                y = self.height() / 2 + (i - 1) * 21
                p.setPen(colors[i])
                p.setFont(self.axis_font)
                p.drawText(QPointF(col, y + 4), axis_label)
                p.setPen(fg)
                p.setFont(self.value_font)
                value_width = self.width() - col - 13
                if self.vector is None:
                    value = "—"
                else:
                    value = _format_signed_component(self.vector[i], self.unit)
                    if p.fontMetrics().horizontalAdvance(value) > value_width:
                        value = _format_signed_component(self.vector[i], self.unit, compact=True)
                p.drawText(QRectF(col + 10, y - 9, value_width, 18),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, value)
            if self.vector is None:
                return
            norm = math.hypot(*self.vector)
            if not math.isfinite(norm) or norm == 0:
                return
            # Keep small rates near the origin; retain direction above the plot range.
            plot_range = max(norm, 1. if self.unit == "g" else 90.)
            end = origin
            for component, axis in zip(self.vector, axes):
                end = end + axis * (radius * (component / plot_range))
            accent = QColor(tokens["accent"])
            p.setPen(QPen(accent, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(origin, end)
            p.setBrush(accent)
            delta = end - origin
            length = math.hypot(delta.x(), delta.y())
            if length > 6:
                along = delta / length
                across = QPointF(-along.y(), along.x())
                base = end - along * 6
                p.drawPolygon(QPolygonF([end, base + across * 2.7, base - across * 2.7]))
            else:
                p.drawEllipse(end, 2, 2)
            if self.unit == "°/s" and norm >= 2:
                # Draw a right-hand rotation arc perpendicular to the measured axis.
                nx, ny, nz = (value / norm for value in self.vector)
                horizontal = math.hypot(nx, ny)
                u = (-ny / horizontal, nx / horizontal, 0.) if horizontal > 1e-6 else (1., 0., 0.)
                v = (-nz * u[1], nz * u[0], nx * u[1] - ny * u[0])
                points = []
                for i in range(23):
                    angle = i * math.pi / 15
                    point = QPointF(origin)
                    for j, basis in enumerate(axes):
                        point += basis * (radius * .65 * (math.cos(angle) * u[j] + math.sin(angle) * v[j]))
                    points.append(point)
                p.setPen(QPen(accent, 1.6))
                p.drawPolyline(QPolygonF(points))
                tail, tip = points[-3], points[-1]
                delta = tip - tail
                length = math.hypot(delta.x(), delta.y())
                if length > .5:
                    along = delta / length
                    across = QPointF(-along.y(), along.x())
                    p.drawPolygon(QPolygonF([tip, tip - along * 5 + across * 2, tip - along * 5 - across * 2]))
        finally:
            p.end()


class MotionInspector(QWidget):
    """Show device axes and a stationary relative tilt against a user-set pose."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.accel = self.gyro = self.neutral = None
        self.still_since = None
        self.stale = False
        self._light = False
        pad = MATERIAL_METRICS["segmentPadding"]
        control_h = MATERIAL_METRICS["controlHeight"]
        inner_h = MATERIAL_METRICS["controlHeightCompact"]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(MATERIAL_METRICS["controlGap"])

        self.segment = QFrame()
        self.segment.setObjectName("segment")
        self.segment.setProperty("segmentContainer", True)
        self.segment.setAccessibleName("Motion sensor mode")
        self.segment.setFixedHeight(control_h)
        buttons = QHBoxLayout(self.segment)
        buttons.setContentsMargins(pad, pad, pad, pad)
        buttons.setSpacing(pad)
        self.accel_button = MacPushButton("Accel · g")
        self.gyro_button = MacPushButton("Gyro · °/s")
        for button in (self.accel_button, self.gyro_button):
            button.setProperty("segment", True)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setFixedHeight(inner_h)
            button.setFont(ui_font(12, QFont.Weight.Medium))
            button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
            buttons.addWidget(button)
        self.accel_button.setChecked(True)
        layout.addWidget(self.segment)

        self.plot = _VectorPlot(self)
        self.plot.setToolTip("Arrow shows direction in headset sensor coordinates. "
                             "Full scale is 1 g or 90°/s; greater magnitudes keep their direction. "
                             "X, Y and Z give signed components in the selected unit. "
                             "Gyro points along the instantaneous rotation axis.")
        layout.addWidget(self.plot)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(MATERIAL_METRICS["controlGap"])
        self.angle = QLabel("Tilt  —")
        self.angle.setFont(mono_font(11))
        self.angle.setToolTip("Change in the accelerometer direction from the neutral pose "
                              "while the headset is still. Yaw is unmeasured.")
        self.zero = MacPushButton("Set neutral")
        self.zero.setFixedHeight(control_h)
        self.zero.setFont(ui_font(12))
        self.zero.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.zero.setToolTip("Hold your head still, then set this pose as the tilt reference.")
        row.addWidget(self.angle)
        row.addStretch()
        row.addWidget(self.zero)
        layout.addLayout(row)

        self.status = QLabel()
        self.status.setProperty("role", "secondary")
        self.status.setFont(ui_font(11))
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.zero.clicked.connect(self._set_neutral)
        self.accel_button.toggled.connect(self._update_display)
        self.set_light(resolved_widget_light(self))
        self.set_motion(None, None)

    def set_light(self, light):
        self._light = bool(light)
        tokens = material_tokens(self._light)
        self.setStyleSheet("")
        self.setPalette(material_palette(tokens))
        self.setStyleSheet(
            native_controls_qss(tokens)
            + f'\nQLabel {{ background: transparent; color: {tokens["label"]}; }}\n'
            + f'QLabel[role="secondary"] {{ color: {tokens["secondary"]}; font-size: 11px; }}\n'
        )
        self.plot.set_light(self._light)

    def set_motion(self, accel, gyro, stale=False):
        self.stale = bool(stale)
        self.accel = None if stale else _vector(accel)
        self.gyro = None if stale else _vector(gyro)
        # A near-1 g magnitude and a low angular rate make gravity a
        # useful tilt approximation; sustained translation can still bias it.
        quiet = (self.accel is not None and self.gyro is not None
                 and .90 <= math.hypot(*self.accel) <= 1.10
                 and math.hypot(*self.gyro) <= 10)
        if not quiet:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = time.monotonic()
        self._update_display()

    def reset(self):
        self.accel = self.gyro = self.neutral = None
        self.still_since = None
        self.stale = False
        self._update_display()

    def _set_neutral(self):
        if self.zero.isEnabled() and self.accel is not None:
            self.neutral = self.accel
            self._update_display()

    def _update_display(self):
        accel_tab = self.accel_button.isChecked()
        self.plot.vector = self.accel if accel_tab else self.gyro
        self.plot.unit = "g" if accel_tab else "°/s"
        self.plot.update()
        ready = self.still_since is not None and time.monotonic() - self.still_since >= .5
        self.zero.setEnabled(ready)
        degrees = None
        if ready and self.neutral is not None:
            dot = sum(a * b for a, b in zip(self.neutral, self.accel))
            cosine = dot / (math.hypot(*self.neutral) * math.hypot(*self.accel))
            degrees = math.degrees(math.acos(max(-1., min(1., cosine))))
        self.angle.setText(f"Tilt  {degrees:.0f}°" if degrees is not None else "Tilt  —")
        if self.stale:
            status = "Motion stream stale"
        elif self.plot.vector is None:
            status = "No motion data"
        elif not ready:
            status = "Headset axes · hold still for tilt"
        elif self.neutral is None:
            status = "Headset axes · set neutral for tilt"
        else:
            status = "Headset axes · relative tilt"
        self.status.setText(status)
