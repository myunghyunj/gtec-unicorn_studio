"""Read-only, calibrated band powers for the current electrode and analysis epoch."""

import math
from decimal import Decimal

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy,
    QVBoxLayout, QWidget,
)

from eeg_glass import resolved_widget_light
from eeg_materials import MATERIAL_METRICS, material_palette, material_tokens
from eeg_toolbar import MacPushButton, native_controls_qss
from eeg_typography import mono_font, ui_font


# Each step in voltage prefix changes squared voltage by a factor of one million.
POWER_UNITS = (("nV²", 1e-6), ("µV²", 1.), ("mV²", 1e6), ("V²", 1e12),
               ("kV²", 1e18), ("MV²", 1e24), ("GV²", 1e30))
# Keep fractional µV² for low-amplitude EEG before falling back to nV².
UNIT_THRESHOLDS = (0., .001, 1e5, 1e11, 1e17, 1e23, 1e29)


def power_unit(values, previous):
    peak = max((v for v in values if math.isfinite(v) and v > 0), default=0.)
    if peak == 0:
        return previous
    # A small dead band keeps a live table from flickering between units.
    index = previous
    while index + 1 < len(POWER_UNITS) and peak >= UNIT_THRESHOLDS[index + 1]:
        index += 1
    while index > 0 and peak < .5 * UNIT_THRESHOLDS[index]:
        index -= 1
    return index


def power_reading(power, scale):
    if (not math.isfinite(power) or power < 0
            or not math.isfinite(scale) or scale <= 0):
        return "—"
    if power == 0:
        return "0"
    amount = power / scale
    if not math.isfinite(amount):
        scaled = Decimal(str(power)) / Decimal(str(scale))
        mantissa, exponent = f"{scaled:.2e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    if amount < .001:
        return "<0.001"
    places = min(3, 2 - math.floor(math.log10(amount)))
    try:
        rounded = round(amount, places)
    except OverflowError:
        rounded = math.inf
    if not math.isfinite(rounded) or rounded >= 1e6:
        # Keep the maximum-width value in the same column as ordinary readings.
        if math.isfinite(rounded):
            mantissa, exponent = f"{rounded:.2e}".split("e")
        else:
            scaled = Decimal(str(power)) / Decimal(str(scale))
            mantissa, exponent = f"{scaled:.2e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    text = f"{rounded:,.{max(0, places)}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def readable_unit(power, preferred):
    """Keep the shared unit when three decimal places convey three significant figures."""
    index = preferred
    while index > 0 and power > 0:
        amount = power / POWER_UNITS[index][1]
        if amount >= .1:
            break
        if amount > 0 and round(amount, 3) == round(amount, 2 - math.floor(math.log10(amount))):
            break
        index -= 1
    return index


def measured_power(value):
    try:
        power = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return power if math.isfinite(power) and power >= 0 else math.nan


def meter_scale(readings, previous):
    """Set a common ceiling in µV², with headroom before stepping down."""
    peak = max((v for v in readings if math.isfinite(v) and v >= 0), default=None)
    if peak is None:
        return None
    if peak == 0:
        return previous or Decimal(1)
    # A float cannot hold the next ceiling above its own finite maximum.
    target = Decimal(str(peak))
    shrinking = previous is not None and target <= previous
    if shrinking:
        target *= Decimal("1.25")
    decade = Decimal(1).scaleb(target.adjusted())
    ceiling = next(step * decade for step in (1, 2, 5, 10) if target <= step * decade)
    return min(previous, ceiling) if shrinking else ceiling


def meter_caption(ceiling):
    if ceiling is None:
        return "Full scale —"
    index = max(i for i, threshold in enumerate(UNIT_THRESHOLDS)
                if ceiling >= Decimal(str(threshold)))
    unit, factor = POWER_UNITS[index]
    amount = (ceiling / Decimal(str(factor))).normalize()
    number = format(amount, ",f") if -3 <= amount.adjusted() <= 8 else format(amount, "E")
    return f"Full scale {number} {unit}"


class BandMeter(QWidget):
    """Paint absolute power on the panel's shared linear scale."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("bandMeter")
        self.setMinimumHeight(12)
        self.setMaximumHeight(16)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setRetainSizeWhenHidden(True)
        self.setSizePolicy(policy)
        self.fraction = None
        defaults = material_tokens(False)
        self.fill = QColor(defaults["meterFill"])
        self.track = QColor(defaults["meterTrack"])
        self.hide()

    def sizeHint(self):
        return QSize(0, 16)

    def set_fraction(self, fraction):
        if fraction is not None:
            try:
                value = float(fraction)
            except (TypeError, ValueError, OverflowError):
                fraction = None
            else:
                fraction = max(0.0, min(1.0, value)) if math.isfinite(value) else None
        if fraction != self.fraction:
            self.fraction = fraction
            self.setVisible(fraction is not None)
            self.update()

    def set_colors(self, tokens):
        self.fill = QColor(tokens["meterFill"])
        self.track = QColor(tokens["meterTrack"])
        self.update()

    def paintEvent(self, event):
        if self.fraction is None:
            return
        try:
            fraction = float(self.fraction)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(fraction):
            return
        fraction = max(0.0, min(1.0, fraction))
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            inside = self.rect().adjusted(1, 1, -1, -1)
            shape = QPainterPath()
            shape.addRoundedRect(QRectF(inside), 4., 4.)
            painter.fillPath(shape, self.track)
            width = int(inside.width() * fraction)
            if width > 0:
                # Clipping only the outer ends preserves the exact fractional width.
                painter.setClipPath(shape)
                painter.fillRect(inside.x(), inside.y(), width, inside.height(), self.fill)
        finally:
            painter.end()


class BandReading(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setHorizontalSpacing(5)
        layout.setVerticalSpacing(2)
        self.name_label = QLabel()
        self.range_label = QLabel()
        self.value_label = QLabel()
        self.unit_label = QLabel()
        self.value_label.setTextFormat(Qt.TextFormat.PlainText)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.name_label.setFont(ui_font(13, QFont.Weight.Medium))
        self.range_label.setFont(mono_font(12))
        self.value_label.setFont(mono_font(13))
        self.unit_label.setFont(ui_font(11))
        for column, (label, role) in enumerate(((self.name_label, "Name"),
                                                (self.range_label, "Range"),
                                                (self.value_label, "Value"),
                                                (self.unit_label, "ReadingUnit"))):
            label.setObjectName("band" + role)
            layout.addWidget(label, 0, column)
        layout.setColumnMinimumWidth(0, 61)
        layout.setColumnMinimumWidth(1, 54)
        layout.setColumnStretch(2, 1)
        unit_metrics = self.unit_label.fontMetrics()
        self.unit_label.setFixedWidth(1 + max(unit_metrics.horizontalAdvance(unit) for unit, _ in POWER_UNITS))
        self.meter = BandMeter(self)
        layout.addWidget(self.meter, 1, 0, 1, 4)

    def set_reading(self, band, power, unit, scale, mixed, ceiling):
        name, low, high = band
        self.name_label.setText(name)
        self.range_label.setText(f"{low:g}–{high:g} Hz")
        self.unit_label.setVisible(mixed)
        self.unit_label.setText(unit if mixed and math.isfinite(power) and power >= 0 else "")
        self.set_power(power, unit, scale, ceiling)

    def set_power(self, power, unit, scale, ceiling):
        reading = power_reading(power, scale)
        self.value_label.setText(reading)
        available = reading != "—"
        fraction = float(Decimal(str(power)) / ceiling) if available and ceiling else None
        self.meter.set_fraction(fraction)
        self.value_label.setAccessibleName(
            f"{self.name_label.text()} power, {reading} {unit}" if available
            else f"{self.name_label.text()} power unavailable"
        )
        # The original unit remains inspectable, including below the display precision.
        if available:
            dec = Decimal(str(abs(power))).normalize()
            absolute = format(dec, ",f") if -3 <= dec.adjusted() <= 8 else format(dec, "E")
            self.value_label.setToolTip(f"{absolute} µV²")
        else:
            self.value_label.setToolTip("Power unavailable")


class BandPowerPanel(QWidget):
    def __init__(self, channel_color, parent=None, *, channel_name=""):
        super().__init__(parent)
        self.setFont(ui_font(12))
        self.setObjectName("bandPanel")
        self.setAccessibleName("Band power")
        self.channel_color = QColor(channel_color)
        self.unit_index = 1
        self.full_scale = None
        self.disconnected = False
        self.epoch_seconds = None
        body = QVBoxLayout(self)
        body.setContentsMargins(12, 10, 12, 10)
        body.setSpacing(0)
        header = QHBoxLayout()
        title = QLabel("Band power")
        title.setFont(ui_font(13, QFont.Weight.DemiBold))
        title.setObjectName("bandHeading")
        header.addWidget(title)
        header.addStretch()
        self.units_label = QLabel("µV²")
        self.units_label.setFont(ui_font(11))
        self.units_label.setObjectName("bandUnits")
        self.units_label.setToolTip("Absolute power integrated over each frequency band")
        header.addWidget(self.units_label)
        body.addLayout(header)
        context = QHBoxLayout()
        context.setSpacing(5)
        if channel_name:
            swatch = QLabel()
            swatch.setObjectName("bandSwatch")
            swatch.setFixedSize(6, 6)
            context.addWidget(swatch)
            electrode = QLabel(channel_name)
            electrode.setFont(ui_font(11, QFont.Weight.Medium))
            context.addWidget(electrode)
        self.epoch_label = QLabel()
        self.epoch_label.setFont(mono_font(11))
        self.epoch_label.setObjectName("bandContext")
        context.addWidget(self.epoch_label)
        context.addStretch()
        body.addLayout(context)
        body.addSpacing(6)

        pad = MATERIAL_METRICS["segmentPadding"]
        segment = QFrame()
        segment.setObjectName("bandPresets")
        segment.setProperty("segmentContainer", True)
        segment.setAccessibleName("Frequency band definitions")
        segment.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        controls = QHBoxLayout(segment)
        controls.setContentsMargins(pad, pad, pad, pad)
        controls.setSpacing(pad)
        self.preset = QButtonGroup(self)
        for index, name in enumerate(("Unicorn Suite", "g.Pype")):
            button = MacPushButton(name)
            button.setFont(ui_font(11, QFont.Weight.DemiBold))
            button.setObjectName("bandPresetOption")
            button.setProperty("segment", True)
            button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
            button.setAccessibleName(f"{name} frequency bands")
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setFixedHeight(int(MATERIAL_METRICS["controlHeightCompact"]))
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.preset.addButton(button, index)
            controls.addWidget(button)
        self.preset.button(0).setChecked(True)
        body.addWidget(segment)
        body.addSpacing(5)
        self.scale_label = QLabel(meter_caption(None))
        self.scale_label.setObjectName("bandFullScale")
        self.scale_label.setFont(mono_font(11))
        self.scale_label.setToolTip("Full width represents this absolute band power on every row.")
        body.addWidget(self.scale_label)
        body.addSpacing(4)
        self.rows = []
        for _ in range(7):
            row = BandReading(self)
            body.addWidget(row)
            row.hide()
            self.rows.append(row)
        body.addStretch()
        self.set_light(resolved_widget_light(self))

    def sizeHint(self):
        return QSize(251, self.layout().sizeHint().height())

    def set_values(self, bands, values, epoch_seconds):
        if len(bands) > len(self.rows) or len(values) != len(bands):
            raise ValueError("Expected one reading per band and at most seven bands")
        self.epoch_seconds = epoch_seconds
        self.epoch_label.setText("Disconnected" if self.disconnected else f"{epoch_seconds:g} s epoch")
        readings = tuple(math.nan if self.disconnected else measured_power(v) for v in values)
        self.full_scale = meter_scale(readings, self.full_scale)
        self.scale_label.setText(meter_caption(self.full_scale))
        self.unit_index = power_unit(readings, self.unit_index)
        row_units = [readable_unit(v, self.unit_index) if math.isfinite(v) and v > 0
                     else self.unit_index for v in readings]
        active_units = {unit for v, unit in zip(readings, row_units) if math.isfinite(v) and v > 0}
        mixed = len(active_units) > 1
        common = self.unit_index if mixed or not active_units else next(iter(active_units))
        self.units_label.setText("" if mixed else POWER_UNITS[common][0])
        self.units_label.setVisible(not mixed)
        for i, row in enumerate(self.rows):
            if i < len(bands):
                index = row_units[i] if mixed and readings[i] > 0 else (1 if mixed else common)
                unit, scale = POWER_UNITS[index]
                row.set_reading(bands[i], readings[i], unit, scale, mixed, self.full_scale)
                row.show()
            else:
                row.hide()

    def set_disconnected(self, disconnected):
        if self.disconnected == bool(disconnected):
            return
        self.disconnected = bool(disconnected)
        if self.disconnected:
            self.epoch_label.setText("Disconnected")
            self.full_scale = None
            self.scale_label.setText(meter_caption(None))
            unit, scale = POWER_UNITS[self.unit_index]
            for row in self.rows:
                row.unit_label.hide()
                row.set_power(math.nan, unit, scale, None)
            self.units_label.setText(unit)
            self.units_label.show()
        else:
            self.epoch_label.setText(f"{self.epoch_seconds:g} s epoch" if self.epoch_seconds else "")

    def set_light(self, light):
        t = material_tokens(light)
        self.setPalette(material_palette(t))
        for row in self.rows:
            row.meter.set_colors(t)
        self.setStyleSheet(
            native_controls_qss(t)
            + f"""
            QWidget#bandPanel {{ background: transparent; border: none; }}
            QLabel {{ background: transparent; color: {t['secondary']}; }}
            QLabel#bandHeading {{ color: {t['label']}; }}
            QLabel#bandSwatch {{ background: {self.channel_color.name()}; border-radius: 3px; }}
            QLabel#bandName, QLabel#bandValue {{ color: {t['label']}; }}
            QPushButton#bandPresetOption {{ padding: 0 8px; }}
        """
        )
