"""Band definitions, spectral helpers, and workspace shadow widgets for ElectrodeDetail."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QPainter
from PySide6.QtWidgets import QLabel, QWidget
from shiboken6 import isValid

from eeg_glass import draw_two_layer_shadow
from eeg_materials import MATERIAL_METRICS
from eeg_toolbar import CapsuleSwitch, native_controls_qss
from eeg_typography import mono_font, ui_font

__all__ = [
    "AnalysisCheckBox",
    "GPYPE_BANDS",
    "STFT_OVERLAP",
    "UNICORN_BANDS",
    "_RailShadowLayer",
    "_WorkspaceCanvas",
    "band_powers",
    "caption",
    "density_db",
    "detail_stylesheet",
    "visible_peak",
]

STFT_OVERLAP = 15 / 16

# https://github.com/unicorn-bi/Unicorn-Bandpower-Hybrid-Black#main-page
# https://gpype.gtec.at/_modules/gpype/backend/transform/band_power.html
UNICORN_BANDS = (
    ("Delta", 1, 4),
    ("Theta", 4, 8),
    ("Alpha", 8, 12),
    ("Low beta", 12, 16),
    ("Mid beta", 16, 20),
    ("High beta", 20, 30),
    ("Gamma", 30, 50),
)
GPYPE_BANDS = (
    ("Delta", 0.5, 4),
    ("Theta", 4, 8),
    ("Alpha", 8, 13),
    ("Beta", 13, 30),
    ("Gamma", 30, 45),
)

# Backwards-compatibility alias for external callers expecting AnalysisCheckBox.
AnalysisCheckBox = CapsuleSwitch


def band_powers(freq, density, bands):
    """Integrate bin power on [low, high), omitting ranges above Nyquist."""
    freq = np.asarray(freq, dtype=float)
    density = np.asarray(density, dtype=float)
    if freq.ndim != 1 or density.ndim != 1 or len(freq) < 2 or len(density) != len(freq):
        return [np.nan] * len(bands)
    df = float(freq[1] - freq[0])
    if not np.isfinite(df) or df <= 0:
        return [np.nan] * len(bands)
    values = []
    for _, low, high in bands:
        mask = (freq >= low) & (freq < high)
        values.append(
            float(density[mask].sum() * df)
            if mask.any() and high <= freq[-1] + 0.5 * df
            else np.nan
        )
    return values


def visible_peak(freq, density, upper_hz, lower_hz=0.0):
    """Strongest non-DC spectral bin in the visible range, if powered."""
    candidates = np.flatnonzero(
        (freq > 0)
        & (freq >= lower_hz)
        & (freq <= upper_hz)
        & np.isfinite(density)
        & (density > 0)
    )
    if candidates.size == 0:
        return None
    return candidates[np.argmax(density[candidates])]


def density_db(density):
    """dB relative to 1 µV²/Hz. Exact zero has no finite log representation."""
    density = np.asarray(density)
    db = np.full(density.shape, np.nan)
    positive = np.isfinite(density) & (density > 0)
    db[positive] = 10 * np.log10(density[positive])
    return db


def caption(text, role):
    """Create a role-tagged detail label on the standard sans / tabular-numeral ramp."""
    label = QLabel(text)
    label.setProperty("detailRole", role)
    if role in ("section", "channel"):
        label.setFont(ui_font(13, QFont.Weight.DemiBold))
    elif role == "readout":
        label.setFont(mono_font(11))
    else:
        label.setFont(ui_font(11 if role == "secondary" else 12))
    return label


def detail_stylesheet(colors: dict[str, str], channel_color: str) -> str:
    """Compose shared native control QSS with electrode-inspector surface rules."""
    surface, ink, muted = colors["canvas"], colors["label"], colors["secondary"]
    panel, border, active = colors["panel"], colors["hairline"], colors["active"]
    min_ctrl_h = int(MATERIAL_METRICS["pillHeight"])
    return (
        native_controls_qss(colors)
        + f"""
        QWidget#detail {{ background: {surface}; }}
        QLabel {{ color: {ink}; }}
        QLabel:disabled {{ color: {colors['tertiary']}; }}
        QLabel[detailRole="secondary"], QLabel[detailRole="readout"] {{ color: {muted}; }}
        QLabel#channelDot {{ background: {channel_color}; border-radius: 5px; }}
        QFrame#detailDivider {{ background: {border}; border: none; }}
        QScrollArea#detailRail, QWidget#railContent, QWidget#analysisViewport,
        QScrollArea#bandScroll, QWidget#bandViewport {{ border: none; background: transparent; }}
        QFrame#traceCanvas {{ background: {surface}; border: 0; }}
        QFrame#spectrumCanvas {{ background: {surface}; border: 0; border-top: 1px solid {border}; }}
        QPushButton#analysisMode {{ padding: 0px 12px; }}
        QScrollBar:vertical {{ background: {panel}; width: 9px; border: none; }}
        QScrollBar::handle:vertical {{ background: {active}; border-radius: 3px; min-height: 20px; margin: 1px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        MacComboBox, MacDoubleSpinBox, MacSpinBox {{ min-height: {min_ctrl_h}px; }}
        MacDoubleSpinBox#rawGainEditor {{
            min-height: 0px;
            padding: 0px 4px;
        }}
        QSlider::sub-page:horizontal {{ background: {channel_color}; }}
    """
    )


class _RailShadowLayer(QWidget):
    """Passive two-layer shadow painted directly beneath the floating analysis rail."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._rail: QWidget | None = None
        self._light = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAutoFillBackground(False)
        self.hide()

    def bind(self, rail: QWidget) -> None:
        self._rail = rail

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        if self.isVisible():
            self.update()

    def paintEvent(self, event) -> None:
        if self._rail is None or not isValid(self._rail) or not self._rail.isVisible():
            return
        painter = QPainter(self)
        try:
            draw_two_layer_shadow(
                painter,
                QRectF(self._rail.geometry()),
                float(MATERIAL_METRICS["panelRadius"]),
                self._light,
            )
        finally:
            painter.end()


class _WorkspaceCanvas(QWidget):
    """Workspace container managing the two-layer drop shadow behind `analysis_rail`."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.shadow_layer = _RailShadowLayer(self)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.shadow_layer.setGeometry(self.rect())

    def sync_rail_shadow(self, rail: QWidget, opened: bool) -> None:
        self.shadow_layer.bind(rail)
        self.shadow_layer.setGeometry(self.rect())
        self.shadow_layer.setVisible(opened)
        if opened:
            self.shadow_layer.raise_()
            rail.raise_()
            self.shadow_layer.update()
