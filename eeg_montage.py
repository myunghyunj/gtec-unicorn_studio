"""Interactive top-view schematic of the project's wired Unicorn Hybrid Black cap."""

import math

import numpy as np

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QAccessible, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient, QTransform
from PySide6.QtWidgets import QPushButton, QSizePolicy, QWidget

from eeg_canvas import CHANNEL_COLORS, CHANNEL_NAMES
from eeg_controls import install_hover_bubbles
from eeg_glass import blend_colors
from eeg_materials import MATERIAL_METRICS, material_tokens
from eeg_typography import mono_font, ui_font


# Top-view schematic: left is the wearer's left and the nose points up.
# The amplifier reports electrode numbers. These names assume the project cap wiring.
CAP_SITES = {
    "Fz": (0, -.50), "C3": (-.53, 0), "Cz": (0, 0), "C4": (.53, 0),
    "Pz": (0, .47), "PO7": (-.57, .73), "Oz": (0, .90), "PO8": (.57, .73),
}
ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter


def _safe_median(values):
    """Compute a finite median without overflowing `(a + b) / 2` near float limits."""
    n = values.size
    mid = n // 2
    if n % 2:
        return float(np.partition(values, mid)[mid])
    part = np.partition(values, (mid - 1, mid))
    return float(part[mid - 1]) * 0.5 + float(part[mid]) * 0.5


def _spark_paths(samples, rate):
    """Keep true-time extrema from 19 bins. Never draw over missing samples."""
    paths = [None] * len(CHANNEL_NAMES)
    if samples is None:
        return paths, None
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Sample rate must be positive and finite")
    data = np.asarray(samples[-max(1, round(rate)):], dtype=float)
    if not data.size:
        return paths, None
    if data.ndim != 2 or data.shape[1] != len(paths):
        raise ValueError("Electrode previews require samples × 8 raw EEG")
    valid = np.isfinite(data)
    if not np.any(valid[1:] & valid[:-1]):
        return paths, None
    centered = np.zeros_like(data)
    with np.errstate(over="ignore", invalid="ignore"):
        for channel in range(data.shape[1]):
            mask = valid[:, channel]
            if mask.any():
                values = data[mask, channel]
                centered[mask, channel] = values - _safe_median(values)
    # A shared 1–2–5 scale avoids treating small and large traces as equal.
    magnitudes = np.abs(centered[valid])
    finite_magnitudes = magnitudes[np.isfinite(magnitudes)]
    if not finite_magnitudes.size:
        return paths, None
    limit = max(1., float(np.percentile(finite_magnitudes, 98)))
    if not math.isfinite(limit):
        return paths, None
    decade = 10. ** math.floor(math.log10(limit))
    scale = next(
        (factor * decade for factor in (1, 2, 5, 10) if factor * decade >= limit),
        limit,
    )
    if not math.isfinite(scale):
        scale = limit
    # Minima and maxima keep short excursions visible at chip resolution.
    boundaries = np.linspace(0, len(data), min(19, len(data)) + 1, dtype=int)
    candidates = [np.zeros(len(paths), dtype=int)]
    for start, end in zip(boundaries, boundaries[1:]):
        block = centered[start:end]
        mask = valid[start:end]
        candidates.append(start + np.argmin(np.where(mask, block, np.inf), axis=0))
        candidates.append(start + np.argmax(np.where(mask, block, -np.inf), axis=0))
    candidates.append(np.full(len(paths), len(data) - 1))
    indices = np.asarray(candidates)
    gaps = np.cumsum(~valid, axis=0)
    heights = np.clip(centered / scale, -1., 1.)
    for channel in range(len(paths)):
        points = np.unique(indices[:, channel])
        points = points[valid[points, channel]]
        path = QPainterPath()
        previous_gap = -1
        for i in points:
            x = 1 - (len(data) - 1 - i) / rate
            y = heights[i, channel]
            gap = gaps[i, channel]
            if gap == previous_gap:
                path.lineTo(x, y)
            else:
                path.moveTo(x, y)
            previous_gap = gap
        if not path.isEmpty():
            paths[channel] = path
    return paths, scale


def _curve(start, *segments):
    path = QPainterPath(QPointF(*start))
    for segment in segments:
        path.cubicTo(*segment)
    return path


def _bilateral_outline(start, *segments):
    half = _curve(start, *segments)
    opposite = QTransform.fromScale(-1, 1).map(half).toReversed()
    half.connectPath(opposite)
    half.closeSubpath()
    return half


# Paths use superior-view head coordinates, with the nasion above the vertex.
HEAD_OUTLINE = _bilateral_outline(
    (0, -1.183), (.032, -1.184, .048, -1.167, .060, -1.148),
    (.083, -1.151, .101, -1.130, .101, -1.108),
    (.100, -1.062, .119, -.996, .152, -.974),
    (.326, -.961, .491, -.889, .627, -.775),
    (.785, -.637, .853, -.472, .886, -.285), (.918, -.100, .972, .088, .932, .304),
    (.892, .551, .783, .758, .627, .904), (.465, 1.052, .248, 1.117, 0, 1.119),
)
PINNA = _curve(
    (.892, -.191), (.903, -.261, .970, -.291, 1.022, -.249),
    (1.078, -.204, 1.071, -.082, 1.052, .022), (1.032, .141, .999, .255, .967, .285),
    (.929, .318, .891, .274, .905, .210), (.922, .115, .905, -.067, .892, -.191),
)
PINNA.closeSubpath()
EAR_FOLDS = (
    # Helix, antihelix with its superior crus, and the tragus.
    _curve((.936, -.213), (.970, -.257, 1.028, -.237, 1.037, -.171),
           (1.049, -.095, 1.021, .051, .993, .134)),
    _curve((.967, .210), (.980, .172, .965, .126, .965, .091),
           (.966, .040, 1.006, -.015, 1.011, -.092), (1.014, -.13, 1.002, -.158, .990, -.171)),
    _curve((.976, .032), (.989, -.022, .980, -.079, .961, -.104)),
    _curve((.937, -.083), (.959, -.066, .970, -.041, .959, -.019),
           (.949, .001, .937, .001, .931, .020)),
)
TEMPORAL_CONTOURS = (
    _curve((.386, -.869), (.577, -.795, .718, -.651, .787, -.479),
           (.824, -.383, .848, -.293, .852, -.207)),
    _curve((.728, -.536), (.791, -.412, .806, -.324, .810, -.243)),
    _curve((.887, .199), (.862, .428, .785, .619, .644, .777)),
    _curve((.759, .656), (.660, .847, .465, .968, .263, 1.022)),
    _curve((.494, .927), (.363, .997, .245, 1.028, .151, 1.036)),
)


def _ink(painter, color, width):
    pen = QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    pen.setCosmetic(True)
    painter.setPen(pen)


def _draw_head(p, light):
    tokens = material_tokens(light)
    contour = tokens["headContour"]
    fold = tokens["headFold"]
    engraving = tokens["headEngraving"]
    tissue = QLinearGradient(0, -.3, .17, .32)
    tissue.setColorAt(0., QColor(tokens["headTissueStart"]))
    tissue.setColorAt(.48, QColor(tokens["headTissueMid"]))
    tissue.setColorAt(1., QColor(tokens["headTissueEnd"]))
    # Only the profile of each pinna protrudes from below the temporal scalp.
    for sign in (-1, 1):
        p.save()
        p.scale(sign, 1)
        p.setBrush(tissue)
        _ink(p, contour, 1.15)
        p.drawPath(PINNA)
        p.setBrush(Qt.BrushStyle.NoBrush)
        _ink(p, fold, .95)
        for line in EAR_FOLDS:
            p.drawPath(line)
        p.restore()

    shell = QRadialGradient(QPointF(-.13, -.23), 1.39, QPointF(-.25, -.37))
    for x, key in ((0., "headShell0"), (.63, "headShell1"),
                   (.88, "headShell2"), (1., "headShell3")):
        shell.setColorAt(x, QColor(tokens[key]))
    p.setBrush(shell)
    _ink(p, contour, 1.3)
    p.drawPath(HEAD_OUTLINE)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for sign in (-1, 1):
        p.save()
        p.scale(sign, 1)
        # A soft inward ala fold continues into the frontal plane at the nasion.
        _ink(p, fold, .75)
        p.drawPath(_curve((.054, -1.164), (.081, -1.151, .081, -1.134, .071, -1.112)))
        _ink(p, engraving, .85)
        p.drawPath(_curve((.056, -1.116), (.056, -1.052, .072, -1.013, .091, -.982),
                          (.110, -.955, .139, -.941, .175, -.937)))
        _ink(p, engraving, .8)
        for line in TEMPORAL_CONTOURS:
            p.drawPath(line)
        p.restore()
    # The two faint registration lines belong to the montage, not the anatomy.
    guide = QPen(QColor(tokens["headGuide"]), .7, Qt.PenStyle.DotLine)
    guide.setCosmetic(True)
    p.setPen(guide)
    p.drawLine(QPointF(0, -.932), QPointF(0, 1.058))
    p.drawPath(_curve((-.881, .012), (-.43, -.017, .43, -.017, .881, .012)))


class ElectrodeButton(QPushButton):
    """An accessible contact whose visual and hit-target centers are its cap site."""

    previewChanged = Signal()

    def __init__(self, index, parent):
        name = CHANNEL_NAMES[index]
        super().__init__(name, parent)
        self.color = QColor(CHANNEL_COLORS[index])
        self.channel_number = index + 1
        self._spark = None
        self._scale = None
        self.light = False
        self.hovered = False
        self.setObjectName(f"mapElectrode{name}")
        self.setAccessibleName(f"{name}, electrode {index + 1}")
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.update_description()

    @property
    def spark(self):
        self.parentWidget().prepare_preview()
        return self._spark

    @property
    def scale(self):
        self.parentWidget().prepare_preview()
        return self._scale

    def update_description(self):
        message = "Toggle the electrode inspector."
        if self._spark is not None:
            message += (f" Raw EEG preview, last 1 s, centered on its median. "
                        f"Shared scale ±{self._scale:g} µV. Larger values clip. Gaps indicate missing data.")
        else:
            message += " No recent waveform to preview."
        if self.accessibleDescription() != message:
            self.setAccessibleDescription(message)
            self.setToolTip(f"{self.text()} · channel {self.channel_number}\n{message}")

    def event(self, event):
        if (event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Space
                and event.modifiers() == Qt.KeyboardModifier.NoModifier and self.hasFocus()):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not event.isAutoRepeat():
                self.click()
            event.accept()
            return
        super().keyPressEvent(event)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.hovered = True
        self.previewChanged.emit()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.hovered = False
        self.previewChanged.emit()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.previewChanged.emit()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.previewChanged.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            tokens = material_tokens(self.light)
            side = max(1, min(self.width(), self.height()) - (6 if self.width() < 36 else 8))
            circle = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
            focused = self.hasFocus() and self.window().testAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange)
            active = self.isChecked()
            cap_limit = float(MATERIAL_METRICS["capsuleRadius"])
            # The electrode's ring always uses its actual trace color. State changes only the halo.
            if active or focused or self.hovered:
                halo = QColor(tokens["accent"]) if focused else QColor(self.color)
                if not active and not focused:
                    halo.setAlpha(145)
                focus_width = float(MATERIAL_METRICS["focusRingWidth"])
                pen_width = focus_width if focused else 1.35
                outset = max(0., min(2.7, (min(self.width(), self.height()) - side - pen_width) / 2))
                halo_rect = circle.adjusted(-outset, -outset, outset, outset)
                halo_r = min(halo_rect.width() / 2, cap_limit)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(halo, pen_width))
                p.drawRoundedRect(halo_rect, halo_r, halo_r)
            face = blend_colors(tokens["electrodeFace"], self.color.name(), .24 if active else .11)
            p.setPen(QPen(self.color, 2.3 if active else 1.8))
            p.setBrush(face)
            circle_r = min(side / 2, cap_limit)
            p.drawRoundedRect(circle, circle_r, circle_r)
            p.setFont(ui_font(13 if side >= 30 else 11, QFont.Weight.DemiBold))
            p.setPen(QColor(tokens["electrodeInk"]))
            p.drawText(circle, ALIGN_CENTER, self.text())
        finally:
            p.end()


class MontageView(QWidget):
    toggleRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.light = False
        self.colors = material_tokens(False)
        self.setAccessibleName("Electrode map")
        self.setAccessibleDescription("Superior view of the project Unicorn cap, nose toward the top.")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(260, 292)
        self.buttons = []
        self._pending_preview = None
        for index in range(len(CHANNEL_NAMES)):
            button = ElectrodeButton(index, self)
            button.clicked.connect(lambda checked, i=index: self.toggleRequested.emit(i))
            button.previewChanged.connect(self.update_header)
            self.buttons.append(button)

    def sizeHint(self):
        return QSize(650, 520)

    def update_header(self):
        self.prepare_preview()
        self.update(QRect(0, 0, self.width(), 56))

    def set_samples(self, samples, sample_rate):
        """Accept synchronized, unfiltered µV rows. None clears the preview."""
        # The miniature trace is shown only on hover or keyboard focus. Keep
        # the latest second ready; an idle map has no changing pixels to draw.
        self._pending_preview = (samples, sample_rate)
        keyboard_preview = (self.window().testAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange)
                            and self.focusWidget() in self.buttons)
        if (samples is None or keyboard_preview or QAccessible.isActive()
                or any(button.hovered for button in self.buttons)):
            self.update_header()

    def prepare_preview(self):
        if self._pending_preview is None:
            return
        samples, rate = self._pending_preview
        self._pending_preview = None
        paths, scale = _spark_paths(samples, rate)
        for button, path in zip(self.buttons, paths):
            button._spark = path
            button._scale = scale
            button.update_description()

    def set_active(self, indices):
        active = set(indices)
        for i, button in enumerate(self.buttons):
            button.setChecked(i in active)

    def set_light(self, light):
        self.light = bool(light)
        self.colors = material_tokens(self.light)
        mgr = install_hover_bubbles()
        for button in self.buttons:
            button.light = self.light
            button.update()
            if mgr is not None:
                mgr.refresh_anchor(button)
        self.update()

    def _map_geometry(self):
        header = 58 if self.width() >= 400 else 37
        r = max(1., min(275., (self.width() - 48) / 2.16, (self.height() - header - 43) / 2.32))
        return QPointF(self.width() / 2, (self.height() + header) / 2 + .04 * r), r

    def _layout_electrodes(self):
        center, r = self._map_geometry()
        # Preserve distinct hit regions for Pz/Oz, separated by .43 radii.
        hit = max(1, min(48, max(35, round(.24 * r)), math.floor(.43 * r) - 2))
        for button in self.buttons:
            x, y = CAP_SITES[button.text()]
            button.setGeometry(QRect(round(center.x() + r * x - hit / 2),
                                     round(center.y() + r * y - hit / 2), hit, hit))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_electrodes()

    def _preview(self):
        if self.width() < 550:
            return None
        for button in self.buttons:
            if button.hovered:
                return button if button.spark is not None else None
        if self.window().testAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange):
            return next((b for b in self.buttons if b.hasFocus() and b.spark is not None), None)
        return None

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), QColor(self.colors["canvas"]))
            muted = QColor(self.colors["secondary"])
            ink = QColor(self.colors["label"])
            p.setFont(ui_font(13, QFont.Weight.DemiBold))
            p.setPen(ink)
            p.drawText(QRectF(20, 10, self.width() - 40, 20), Qt.AlignmentFlag.AlignVCenter, "Electrode map")
            if self.width() >= 400:
                p.setFont(ui_font(12))
                p.setPen(muted)
                p.drawText(QRectF(20, 32, self.width() - 40, 17), Qt.AlignmentFlag.AlignVCenter,
                           "Select an electrode to inspect its trace and spectrum.")
            preview = self._preview()
            if preview is not None:
                chart = QRectF(self.width() - 152, 11, 130, 17)
                transform = QTransform()
                transform.translate(chart.left(), chart.center().y())
                transform.scale(chart.width(), -chart.height() / 2)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(preview.color, 1.4))
                p.drawPath(transform.map(preview.spark))
                p.setFont(mono_font(11))
                p.setPen(muted)
                readout = f"{preview.text()} · 1 s · ±{preview.scale:g} µV"
                width = max(chart.width(), p.fontMetrics().horizontalAdvance(readout) + 2)
                p.drawText(QRectF(chart.right() - width, 32, width, 17),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                           readout)
            if event.rect().bottom() < 56 and self.height() >= 400:
                return

            center, r = self._map_geometry()
            p.save()
            p.translate(center)
            p.scale(r, r)
            _draw_head(p, self.light)
            p.restore()
            p.setFont(ui_font(11, QFont.Weight.Medium))
            p.setPen(muted)
            for name, y in (("Anterior", center.y() - 1.20 * r - 19), ("Posterior", center.y() + 1.12 * r + 3)):
                p.drawText(QRectF(center.x() - 44, y, 88, 16), ALIGN_CENTER, name)
            for name, sign in (("L", -1), ("R", 1)):
                p.drawText(QRectF(center.x() + sign * (1.075 * r + 10) - 5, center.y() - 8, 10, 16),
                           ALIGN_CENTER, name)
        finally:
            p.end()
