"""Docked Liquid Glass chrome, non-glass canvas HUD pill, and posterior 10 Hz alpha bars."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Any, Optional


def _resolve_workspace_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parents[2], here.parent.parent, here.parent):
        if (
            (parent / "src" / "eeg_nf_dsp.py").is_file()
            or (parent / "eeg_nf_dsp.py").is_file()
            or (parent / "src" / "nf_doodle_engine.py").is_file()
            or (parent / "nf_doodle_engine.py").is_file()
        ):
            return parent
    return here.parents[2]


WORKSPACE_DIR: Path = _resolve_workspace_dir()
for _p in (WORKSPACE_DIR / "src", WORKSPACE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
    from unicorn_hardware_check import ensure_qt_plugin_path

    ensure_qt_plugin_path()

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import numpy as np

from eeg_colormaps import DEFAULT_SPECTROGRAM_MAP, spectrogram_colormap
from eeg_controls import CapsuleSwitch, MacComboBox, MacPushButton, native_controls_qss
from eeg_glass import GlassSurface, prepare_glass_window
from eeg_materials import MATERIAL_METRICS, material_metrics, material_tokens
from eeg_nf_dsp import DEFAULT_BASELINE_UV2, POSTERIOR_LABELS
from eeg_typography import apply_viewer_font, mono_font, ui_font

if __package__:
    from .spectrogram_buffer import (
        ALPHA_FMAX_HZ,
        ALPHA_FMIN_HZ,
        SPEC_FMAX_HZ,
        SPEC_FMIN_HZ,
        SpectrogramSnapshot,
    )
else:
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from spectrogram_buffer import (  # type: ignore[no-redef]
        ALPHA_FMAX_HZ,
        ALPHA_FMIN_HZ,
        SPEC_FMAX_HZ,
        SPEC_FMIN_HZ,
        SpectrogramSnapshot,
    )

_JET_LUT_256: np.ndarray = np.asarray(
    spectrogram_colormap(DEFAULT_SPECTROGRAM_MAP).getLookupTable(0.0, 1.0, 256)[:, :3],
    dtype=np.uint8,
)

PLUGIN_ID: str = "doodle_jump"
PLUGIN_NAME: str = "Doodle Jump Neurofeedback"
PLUGIN_SHORTCUT: str = "Ctrl+3"

# Locked data-invariant posterior colors (matching process_plan.md & AGENT_SYNC.md)
POSTERIOR_BAR_COLORS: tuple[str, str, str] = (
    "#0077B6",  # PO7
    "#D97706",  # Oz
    "#D62828",  # PO8
)

REPLAY_BADGE_TEXT: str = "REPLAY (.gteg)"
REPLAY_FILL_HEX: str = "#6D28D9"
REPLAY_INK_HEX: str = "#F5F3FF"


def _normalize_replay_ext_tag(path_or_fmt: Path | str | None = None, *, imported_format: str | None = None) -> str:
    if imported_format:
        fmt_low = str(imported_format).strip().lower().lstrip(".")
        if fmt_low in ("bdf", "edf", "csv", "gteg"):
            return f".{fmt_low}"
    if path_or_fmt is not None:
        raw = str(path_or_fmt).strip()
        if raw:
            low = raw.lower()
            if low in ("bdf", "edf", "csv", "gteg"):
                return f".{low}"
            suf = Path(raw).suffix.strip().lower()
            if suf:
                return suf
    return ".gteg"


def replay_badge_text_for(path_or_fmt: Path | str | None = None, *, imported_format: str | None = None) -> str:
    """Return format-aware uppercase replay badge (`REPLAY (.bdf)`, `REPLAY (.gteg)`, …)."""
    return f"REPLAY ({_normalize_replay_ext_tag(path_or_fmt, imported_format=imported_format)})"


def replay_status_text_for(path_or_fmt: Path | str | None = None, *, imported_format: str | None = None) -> str:
    """Return format-aware compact recording pill label (`Replay (.bdf)`, `Replay (.gteg)`, …)."""
    return f"Replay ({_normalize_replay_ext_tag(path_or_fmt, imported_format=imported_format)})"


class _DockedGlassSurface(GlassSurface):
    """Docked chrome `GlassSurface` (never overlapping `DoodleJumpCanvas`).

    Keeps `set_backdrop()` strictly EMPTY (`_sources == ()`) so there is ZERO
    `widget.grab()` / `gaussian_filter` CPU stall on the Qt main thread, while
    preserving native macOS 27 `NSGlassEffectView` (`_CocoaGlass`) Liquid Glass
    on docked side/bottom chrome inside `ViewerWindow` (with Qt material fallback
    on offscreen/non-Cocoa hosts).
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        radius: int = 14,
        solid: bool = False,
        flat: bool = False,
    ) -> None:
        super().__init__(parent, radius=radius, solid=solid)
        self._flat = bool(flat)
        self._sources = ()

    def set_backdrop(self, *widgets: Any) -> None:  # noqa: ARG002
        self._sources = ()
        self._backdrop = self._backdrop.__class__()
        self.update()

    def paintEvent(self, event: Any) -> None:
        if self._flat:
            return
        super().paintEvent(event)


class _CanvasHudOverlay(QFrame):
    """Translucent in-canvas HUD pill drawn directly over `DoodleJumpCanvas`.

    Intentionally a plain `QFrame` (NOT a `GlassSurface`) so macOS 27 Cocoa
    `NSGlassEffectView` backing-store clearing NEVER punches a transparent hole
    through the opaque 60 fps game canvas.
    """

    def __init__(self, parent: Optional[QWidget] = None, *, radius: int = 14) -> None:
        super().__init__(parent)
        self._radius = int(radius)
        self._light = False
        self.setObjectName("nfCanvasHud")
        self.setAutoFillBackground(False)

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: ARG002
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        shape = QPainterPath()
        shape.addRoundedRect(bounds, self._radius, self._radius)

        painter.setClipPath(shape)
        painter.fillPath(shape, QColor(10, 22, 42, 198))
        sheen = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
        sheen.setColorAt(0.0, QColor(255, 255, 255, 26))
        sheen.setColorAt(0.5, QColor(255, 255, 255, 0))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 10))
        painter.fillPath(shape, sheen)

        painter.setClipping(False)
        rim = QLinearGradient(bounds.topLeft(), bounds.bottomLeft())
        rim.setColorAt(0.0, QColor(255, 255, 255, 72))
        rim.setColorAt(0.5, QColor(148, 163, 184, 48))
        rim.setColorAt(1.0, QColor(255, 255, 255, 42))
        painter.setPen(QPen(rim, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(shape)


def _plugin_stylesheet(t: dict[str, str]) -> str:
    """Native macOS Light/Dark chrome rules built on shared `native_controls_qss`."""
    m = material_metrics() if callable(material_metrics) else {}
    ctrl_r = int(m.get("controlRadius", 8))
    small_r = int(m.get("controlRadiusSmall", 6))
    canvas = t.get("canvas", "#191919")
    label = t.get("label", "#e0e0e0")
    secondary = t.get("secondary", "#b0b0b0")
    hairline = t.get("hairline", "#363636")
    panel = t.get("panel", "#222222")
    accent = t.get("accent", "#0a84ff")
    record = t.get("record", "#ff716d")
    primary_ink = t.get("primaryInk", "#ffffff")
    badge_fill = t.get("badgeFill", "#3b3d41")
    badge_ink = t.get("badgeInk", "#e2e3e6")
    offline_fill = t.get("offlineFill", "#492c30")
    offline_ink = t.get("offlineInk", "#f4b5b9")
    replay_fill = t.get("replayFill", "#332158")
    replay_ink = t.get("replayInk", "#ddd6fe")
    return native_controls_qss(t) + f"""
QWidget#doodleWorkspace {{
    background: {canvas};
}}
QWidget#doodleWorkspace QScrollArea#doodleSidePanel,
QWidget#doodleWorkspace QWidget#doodleSidePanelViewport,
QWidget#doodleWorkspace QWidget#doodleSideInner {{
    background: transparent;
    border: none;
}}
QWidget#doodleWorkspace QFrame#inspectorRule {{
    border: none;
    background: {hairline};
}}
QWidget#doodleWorkspace QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px 0 2px 0;
}}
QWidget#doodleWorkspace QScrollBar::handle:vertical {{
    background: {hairline};
    min-height: 24px;
    border-radius: 3px;
}}
QWidget#doodleWorkspace QScrollBar::handle:vertical:hover {{
    background: {secondary};
}}
QWidget#doodleWorkspace QScrollBar::add-line:vertical,
QWidget#doodleWorkspace QScrollBar::sub-line:vertical,
QWidget#doodleWorkspace QScrollBar::add-page:vertical,
QWidget#doodleWorkspace QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
    border: none;
}}
QWidget#doodleWorkspace QLabel {{
    background: transparent;
    border: none;
    color: {label};
}}
QWidget#doodleWorkspace QLabel[role="secondary"] {{
    color: {secondary};
}}
QWidget#doodleWorkspace QLabel[role="section"] {{
    font-size: 12px;
    font-weight: 600;
}}
QWidget#doodleWorkspace QFrame#nfCanvasHud QLabel {{
    background: transparent;
    border: none;
    color: #F8FAFC;
}}
QWidget#doodleWorkspace QFrame#nfCanvasHud QLabel[role="secondary"] {{
    color: #CBD5E1;
}}
QWidget#doodleWorkspace QFrame#nfCanvasHud QPushButton#nfHudFoldBtn {{
    background: rgba(30, 41, 59, 210);
    border: 1px solid rgba(148, 163, 184, 110);
    border-radius: 9px;
    color: #F8FAFC;
    padding: 3px 9px;
    font-weight: 600;
}}
QWidget#doodleWorkspace QFrame#nfCanvasHud QPushButton#nfHudFoldBtn:hover {{
    background: rgba(51, 65, 85, 235);
    border: 1px solid rgba(226, 232, 240, 160);
}}
QWidget#doodleWorkspace QFrame#nfCanvasHud QPushButton#nfHudFoldBtn:pressed {{
    background: rgba(15, 23, 42, 240);
}}
QWidget#doodleWorkspace MacPushButton#nfSidebarFoldBtn,
QWidget#doodleWorkspace QPushButton#nfSidebarFoldBtn {{
    padding: 1px 6px;
    font-weight: 700;
}}
QWidget#doodleWorkspace QListWidget#nfChronoRunList {{
    background: {panel};
    border: 1px solid {hairline};
    border-radius: {ctrl_r}px;
    color: {label};
    padding: 3px;
}}
QWidget#doodleWorkspace QListWidget#nfChronoRunList::item {{
    padding: 3px 5px;
    border-radius: 6px;
}}
QWidget#doodleWorkspace QListWidget#nfChronoRunList::item:selected {{
    background: {accent};
    color: {primary_ink};
}}
QWidget#doodleWorkspace QLabel#nfReplayBadge {{
    background: {REPLAY_FILL_HEX};
    color: {REPLAY_INK_HEX};
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 700;
}}
QWidget#doodleWorkspace QLabel#nfSignalPill {{
    border-radius: 9px;
    padding: 2px 8px;
    font-weight: 600;
}}
QWidget#doodleWorkspace QLabel#nfRecStatusPill {{
    background: {panel};
    border: 1px solid {hairline};
    border-radius: {small_r}px;
    color: {secondary};
    padding: 2px 8px;
    font-weight: 500;
}}
QWidget#doodleWorkspace QLabel#nfRecStatusPill[recState="recording"] {{
    background: {offline_fill};
    border: 1px solid {record};
    color: {offline_ink};
    font-weight: 600;
}}
QWidget#doodleWorkspace QLabel#nfRecStatusPill[recState="saving"] {{
    background: {badge_fill};
    border: 1px solid {hairline};
    color: {badge_ink};
    font-weight: 600;
}}
QWidget#doodleWorkspace QLabel#nfRecStatusPill[recState="save_failed"] {{
    background: {offline_fill};
    border: 1px solid {offline_ink};
    color: {offline_ink};
    font-weight: 600;
}}
QWidget#doodleWorkspace QLabel#nfRecStatusPill[recState="replay"] {{
    background: {replay_fill};
    border: 1px solid {hairline};
    color: {replay_ink};
    font-weight: 600;
}}
"""


class _PosteriorBarsWidget(QWidget):
    """Data-invariant horizontal µV² bars for PO7, Oz, PO8 with baseline & target lines."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._light: bool = False
        self._values: tuple[Optional[float], Optional[float], Optional[float]] = (None, None, None)
        self._baseline_uv2: float = DEFAULT_BASELINE_UV2
        self._target_uv2: float = DEFAULT_BASELINE_UV2 * 1.25
        self._channel_mode: str = "oz"
        self.setMinimumHeight(80)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.update()

    def set_readings(
        self,
        po7: Optional[float],
        oz: Optional[float],
        po8: Optional[float],
        *,
        baseline_uv2: float,
        target_uv2: float,
        channel_mode: str,
    ) -> None:
        self._values = (po7, oz, po8)
        b_raw = float(baseline_uv2) if isinstance(baseline_uv2, (int, float)) and math.isfinite(baseline_uv2) else DEFAULT_BASELINE_UV2
        self._baseline_uv2 = max(1e-3, b_raw)
        t_raw = float(target_uv2) if isinstance(target_uv2, (int, float)) and math.isfinite(target_uv2) else self._baseline_uv2 * 1.25
        self._target_uv2 = max(self._baseline_uv2 * 1.05, t_raw)
        self._channel_mode = channel_mode
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: ARG002
        tokens = material_tokens(self._light)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        if w < 60 or h < 40:
            return

        finite_vals = [v for v in self._values if v is not None and math.isfinite(v) and v >= 0.0]
        live_max = max(finite_vals) if finite_vals else 0.0
        ref_peak = max(live_max, self._target_uv2 * 1.35, self._baseline_uv2 * 1.6, 1.0)
        full_scale = max(1.0, ref_peak * 1.15)

        label_w = 34.0
        val_w = 70.0
        bar_x = label_w + 4.0
        bar_w = max(40.0, w - bar_x - val_w - 6.0)
        row_h = (h - 16.0) / 3.0

        lbl_font = ui_font(11, QFont.Weight.DemiBold)
        val_font = mono_font(11)
        track_color = QColor(tokens.get("meterTrack", "#3f3f3f"))
        edge_color = QColor(tokens.get("meterEdge", "#525252"))
        ink_color = QColor(tokens.get("label", "#e0e0e0"))
        sec_color = QColor(tokens.get("secondary", "#a8a8a8"))

        for idx, (ch_name, bar_hex) in enumerate(zip(POSTERIOR_LABELS, POSTERIOR_BAR_COLORS)):
            y0 = 2.0 + idx * row_h
            cy = y0 + row_h * 0.5
            bar_h = max(10.0, min(14.0, row_h - 8.0))
            bar_rect = QRectF(bar_x, cy - bar_h * 0.5, bar_w, bar_h)

            is_active_ch = (self._channel_mode == "posterior_mean") or (ch_name == "Oz")
            painter.setFont(lbl_font)
            painter.setPen(ink_color if is_active_ch else sec_color)
            painter.drawText(
                QRectF(0.0, y0, label_w, row_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                f"★{ch_name}" if ch_name == "Oz" else ch_name,
            )

            painter.setPen(QPen(edge_color, 0.8))
            painter.setBrush(track_color)
            painter.drawRoundedRect(bar_rect, bar_h * 0.5, bar_h * 0.5)

            val = self._values[idx]
            if val is not None and math.isfinite(val) and val > 0.0:
                frac = max(0.0, min(1.0, val / full_scale))
                fill_w = max(bar_h * 0.6, bar_w * frac) if frac > 0.0 else 0.0
                fill_rect = QRectF(bar_x, bar_rect.top(), min(bar_w, fill_w), bar_h)
                fill_color = QColor(bar_hex)
                if not is_active_ch:
                    fill_color.setAlpha(155)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill_color)
                painter.drawRoundedRect(fill_rect, bar_h * 0.5, bar_h * 0.5)

            painter.setFont(val_font)
            painter.setPen(ink_color if val is not None else sec_color)
            val_text = "—" if val is None or not math.isfinite(val) else f"{val:5.1f} µV²"
            painter.drawText(
                QRectF(bar_x + bar_w + 4.0, y0, val_w, row_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                val_text,
            )

        base_x = bar_x + bar_w * max(0.0, min(1.0, self._baseline_uv2 / full_scale))
        tgt_x = bar_x + bar_w * max(0.0, min(1.0, self._target_uv2 / full_scale))
        y_top = 2.0
        y_bot = 2.0 + 3.0 * row_h

        base_pen = QPen(sec_color, 1.2, Qt.PenStyle.DashLine)
        painter.setPen(base_pen)
        painter.drawLine(QPointF(base_x, y_top), QPointF(base_x, y_bot))

        tgt_pen = QPen(QColor("#F59E0B"), 1.6, Qt.PenStyle.SolidLine)
        painter.setPen(tgt_pen)
        painter.drawLine(QPointF(tgt_x, y_top), QPointF(tgt_x, y_bot))

        painter.setFont(mono_font(10))
        painter.setPen(sec_color)
        fs_str = f"{full_scale:.1f}" if full_scale < 20.0 else f"{full_scale:.0f}"
        painter.drawText(
            QRectF(bar_x, y_bot, bar_w, 14.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            f"B:{self._baseline_uv2:.1f}  T:{self._target_uv2:.1f}  FS:{fs_str} µV²",
        )


class PosteriorAlphaHud(_DockedGlassSurface):
    """Mini posterior 10 Hz alpha HUD strip (`PO7`, `Oz`, `PO8`) with mode selector."""

    channelModeChanged = Signal(str)
    foldRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, *, flat: bool = False) -> None:
        super().__init__(parent, radius=14, flat=flat)
        self._light: bool = False
        ctrl_compact = int(MATERIAL_METRICS["controlHeightCompact"])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2) if flat else layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(5)

        header = QHBoxLayout()
        header.setSpacing(4)
        self.title_label = QLabel("Posterior Alpha · 10 Hz")
        self.title_label.setProperty("role", "section")
        self.title_label.setFont(ui_font(12, QFont.Weight.DemiBold))
        self.title_label.setMinimumWidth(
            QFontMetrics(self.title_label.font()).horizontalAdvance("Posterior Alpha · 10 Hz") + 4
        )
        header.addWidget(self.title_label)
        header.addStretch(1)

        self.signal_pill = QLabel("WARMUP")
        self.signal_pill.setObjectName("nfSignalPill")
        self.signal_pill.setFont(ui_font(9, QFont.Weight.Bold))
        self.signal_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        header.addWidget(self.signal_pill)

        self.fold_button = MacPushButton("▸")
        self.fold_button.setObjectName("nfSidebarFoldBtn")
        self.fold_button.setFont(ui_font(11, QFont.Weight.Bold))
        self.fold_button.setFixedSize(22, 20)
        self.fold_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.fold_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fold_button.setToolTip("Fold side columns to maximize game view")
        self.fold_button.clicked.connect(lambda _checked=False: self.foldRequested.emit())
        header.addWidget(self.fold_button)
        layout.addLayout(header)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_lbl = QLabel("Drive")
        mode_lbl.setProperty("role", "secondary")
        mode_lbl.setFont(ui_font(11))
        mode_row.addWidget(mode_lbl)

        self.mode_combo = MacComboBox()
        self.mode_combo.setFixedHeight(ctrl_compact)
        self.mode_combo.setFont(ui_font(11))
        self.mode_combo.addItem("Oz (Ch 7 · lsl_oz)", "oz")
        self.mode_combo.addItem("PO7 + Oz + PO8 Mean", "posterior_mean")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_index)
        mode_row.addWidget(self.mode_combo, 1)
        layout.addLayout(mode_row)

        self.bars = _PosteriorBarsWidget()
        layout.addWidget(self.bars)

        self.metrics_label = QLabel("Ratio —  ·  Boost 0%  ·  Buf 0/500")
        self.metrics_label.setProperty("role", "secondary")
        self.metrics_label.setFont(mono_font(11))
        layout.addWidget(self.metrics_label)

        self.tilt_label = QLabel("Tilt: 0.0° (steer 0.00)")
        self.tilt_label.setProperty("role", "secondary")
        self.tilt_label.setFont(mono_font(11))
        layout.addWidget(self.tilt_label)

        self.diag_label = QLabel("AC ptp —  ·  Valid —  ·  BT resets 0")
        self.diag_label.setProperty("role", "secondary")
        self.diag_label.setFont(mono_font(10))
        layout.addWidget(self.diag_label)

        self._apply_pill_style("warmup")

    def _on_mode_index(self, _idx: int) -> None:
        mode = self.mode_combo.currentData()
        if mode in ("oz", "posterior_mean"):
            self.channelModeChanged.emit(str(mode))

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        super().set_light(light)
        self.bars.set_light(light)

    def _apply_pill_style(self, kind: str, text: Optional[str] = None) -> None:
        t = material_tokens(self._light)
        if kind == "replay":
            bg, fg = REPLAY_FILL_HEX, REPLAY_INK_HEX
            label = text or REPLAY_BADGE_TEXT
        elif kind == "ok":
            bg = t.get("onlineFill", "#dceee2" if self._light else "#203a2b")
            fg = t.get("onlineInk", "#245c3c" if self._light else "#a1dfb4")
            label = text or "SIGNAL OK"
        elif kind == "hold":
            bg = t.get("offlineFill", "#f6e1e0" if self._light else "#492c30")
            fg = t.get("offlineInk", "#8f3436" if self._light else "#f4b5b9")
            label = text or "SIGNAL HOLD"
        else:
            bg = t.get("badgeFill", "#e6e7e9" if self._light else "#3b3d41")
            fg = t.get("badgeInk", "#41434a" if self._light else "#e2e3e6")
            label = text or "WARMUP"
        self.signal_pill.setFont(ui_font(9 if len(label) > 10 else 10, QFont.Weight.Bold))
        self.signal_pill.setText(label)
        self.signal_pill.setStyleSheet(
            f"QLabel#nfSignalPill {{ background: {bg}; color: {fg}; "
            "border-radius: 9px; padding: 2px 6px; font-weight: 700; }"
        )

    def update_state(
        self,
        *,
        po7_uv2: Optional[float],
        oz_uv2: Optional[float],
        po8_uv2: Optional[float],
        baseline_uv2: float,
        target_uv2: float,
        channel_mode: str,
        alpha_ratio: Optional[float],
        boost_u: float,
        buffer_fill: int,
        win_samples: int,
        signal_ok: bool,
        pause_reason: str,
        tilt_deg: float,
        tilt_steer: float,
        replay_mode: bool,
        ac_ptp_uv: Optional[float] = None,
        raw_ptp_uv: Optional[float] = None,
        dropout_resets: int = 0,
        val1_pct: Optional[float] = None,
        guard_mode: str = "dry_cap",
        ac_ptp_source: str = "bandpass_1_40hz",
        replay_badge_text: Optional[str] = None,
    ) -> None:
        self.bars.set_readings(
            po7_uv2,
            oz_uv2,
            po8_uv2,
            baseline_uv2=baseline_uv2,
            target_uv2=target_uv2,
            channel_mode=channel_mode,
        )
        ac_str = "—" if ac_ptp_uv is None or not math.isfinite(ac_ptp_uv) else f"{ac_ptp_uv:.0f} µV"
        raw_str = "—" if raw_ptp_uv is None or not math.isfinite(raw_ptp_uv) else f"{raw_ptp_uv:.0f} µV"
        val_str = "—" if val1_pct is None or not math.isfinite(val1_pct) else f"{val1_pct:.1f}%"
        ac_kind_lbl = "AC 1–40 Hz ptp" if ac_ptp_source in ("bandpass_1_40hz", "recorded") else "Detrended AC ptp"
        ac_short_lbl = "AC" if ac_ptp_source in ("bandpass_1_40hz", "recorded") else "Detr AC"
        diag_tip = (
            f"Guard: {guard_mode} · {ac_kind_lbl}: {ac_str} · Raw ptp: {raw_str} · "
            f"Valid: {val_str} · BT resets: {int(dropout_resets)}"
        )
        if not replay_mode and dropout_resets >= 3 and buffer_fill < win_samples:
            diag_tip += (
                f"\nBT dropout resets ({int(dropout_resets)}x) — disconnect Bluetooth "
                "headphones (AirPods) for clean 2.0 s alpha windows"
            )

        if replay_mode:
            badge_lbl = replay_badge_text or REPLAY_BADGE_TEXT
            self._apply_pill_style("replay", badge_lbl)
            warmup_note = f" · Warming up ({buffer_fill}/{win_samples})" if oz_uv2 is None else ""
            self.signal_pill.setToolTip(f"Offline recording replay mode (non-live){warmup_note}\n{diag_tip}")
        elif not signal_ok:
            self._apply_pill_style("hold", "SIGNAL HOLD")
            self.signal_pill.setToolTip(f"{pause_reason or 'Artifact / dropout detected'}\n{diag_tip}")
        elif oz_uv2 is None:
            self._apply_pill_style("warmup", f"WARMUP {buffer_fill}/{win_samples}")
            self.signal_pill.setToolTip(diag_tip)
        else:
            self._apply_pill_style("ok", "SIGNAL OK")
            self.signal_pill.setToolTip(f"Valid 250 Hz posterior EEG\n{diag_tip}")

        ratio_ok = alpha_ratio is not None and isinstance(alpha_ratio, (int, float)) and math.isfinite(alpha_ratio)
        ratio_str = f"{float(alpha_ratio):.2f}×" if ratio_ok else "—"  # type: ignore[arg-type]
        boost_safe = float(boost_u) if isinstance(boost_u, (int, float)) and math.isfinite(boost_u) else 0.0
        tilt_d_safe = float(tilt_deg) if isinstance(tilt_deg, (int, float)) and math.isfinite(tilt_deg) else 0.0
        tilt_s_safe = float(tilt_steer) if isinstance(tilt_steer, (int, float)) and math.isfinite(tilt_steer) else 0.0
        self.metrics_label.setText(
            f"Ratio {ratio_str}  ·  Boost {boost_safe * 100.0:3.0f}%  ·  Buf {buffer_fill}/{win_samples}"
        )
        self.tilt_label.setText(f"Tilt: {tilt_d_safe:+5.1f}°  (steer {tilt_s_safe:+.2f})")
        self.diag_label.setText(f"{ac_short_lbl} {ac_str}  ·  Val {val_str}  ·  BT rst {int(dropout_resets)}")
        self.diag_label.setToolTip(diag_tip)
        hud_lay = self.layout()
        if hud_lay is not None:
            hud_lay.activate()


class _PopoutWindow(QMainWindow):
    """Companion window hosting `DoodleJumpWorkspace` when popped out."""

    def __init__(self, on_close_callback: Any) -> None:
        super().__init__()
        self._on_close_callback = on_close_callback
        self._closing_for_dock = False
        self._in_close_event = False
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setWindowTitle(f"{PLUGIN_NAME} — gtec-Unicorn Studio")
        self.resize(920, 760)
        apply_viewer_font(self)
        prepare_glass_window(self)
        dock_act = QAction("Dock In Viewer", self)
        dock_act.setShortcut("Ctrl+Shift+3")
        dock_act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        dock_act.triggered.connect(self._on_dock_shortcut)
        self.addAction(dock_act)
        self._dock_shortcut_action = dock_act

    def _on_dock_shortcut(self, _checked: bool = False) -> None:
        if not self._closing_for_dock and callable(self._on_close_callback):
            cb = self._on_close_callback
            self._on_close_callback = None
            cb()

    def closeEvent(self, event: Any) -> None:
        self._in_close_event = True
        try:
            if not self._closing_for_dock and callable(self._on_close_callback):
                cb = self._on_close_callback
                self._on_close_callback = None
                cb()
            super().closeEvent(event)
        finally:
            self._in_close_event = False


def populate_replay_bar(ws: Any) -> _DockedGlassSurface:
    """Build the docked `.gteg` replay transport bar and bind attributes onto ``ws``."""
    ctrl_compact = int(MATERIAL_METRICS["controlHeightCompact"])
    bar = _DockedGlassSurface(radius=14)
    rep_lay = QHBoxLayout(bar)
    rep_lay.setContentsMargins(10, 6, 10, 6)
    rep_lay.setSpacing(8)
    ws.replay_mode_banner = QLabel(REPLAY_BADGE_TEXT)
    ws.replay_mode_banner.setObjectName("nfReplayBadge")
    ws.replay_mode_banner.setFont(ui_font(11, QFont.Weight.Bold))
    rep_lay.addWidget(ws.replay_mode_banner)
    ws.replay_play_btn = MacPushButton("Pause")
    ws.replay_play_btn.setFixedHeight(ctrl_compact)
    ws.replay_play_btn.setFont(ui_font(12))
    ws.replay_play_btn.clicked.connect(ws._toggle_replay_play)
    rep_lay.addWidget(ws.replay_play_btn)
    ws.replay_slider = QSlider(Qt.Orientation.Horizontal)
    ws.replay_slider.setRange(0, 0)
    ws.replay_slider.valueChanged.connect(ws._on_replay_scrub)
    rep_lay.addWidget(ws.replay_slider, 1)
    ws.replay_pos_label = QLabel("0 / 0")
    ws.replay_pos_label.setFont(mono_font(11))
    rep_lay.addWidget(ws.replay_pos_label)
    ws.replay_exit_btn = MacPushButton("Exit Replay")
    ws.replay_exit_btn.setFixedHeight(ctrl_compact)
    ws.replay_exit_btn.setFont(ui_font(12))
    ws.replay_exit_btn.clicked.connect(ws.exit_replay_mode)
    rep_lay.addWidget(ws.replay_exit_btn)
    bar.hide()
    ws.replay_bar = bar
    return bar


class PulseSpectrogramWidget(QWidget):
    """Real-time & replay `2–25 Hz` STFT spectrogram highlighting `8–12 Hz` alpha pulse trains."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 134)
        self.setMaximumHeight(168)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._light: bool = False
        self._snapshot: Optional[SpectrogramSnapshot] = None

    @property
    def snapshot(self) -> Optional[SpectrogramSnapshot]:
        return self._snapshot

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.update()

    def set_spectrogram(self, snapshot: Optional[SpectrogramSnapshot]) -> None:
        self._snapshot = snapshot
        self.update()

    def paintEvent(self, _event: Any) -> None:
        tokens = material_tokens(self._light)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = float(self.width()), float(self.height())
            card_bg = QColor(tokens.get("panel", "#FFFFFF" if self._light else "#1B222D"))
            border_col = QColor(tokens.get("hairline", "#CBD5E1" if self._light else "#334155"))
            ink = QColor(tokens.get("label", "#0F172A" if self._light else "#F8FAFC"))
            sec = QColor(tokens.get("secondary", "#475569" if self._light else "#94A3B8"))

            p.setPen(QPen(border_col, 1.0))
            p.setBrush(card_bg)
            p.drawRoundedRect(QRectF(1.0, 1.0, max(10.0, w - 2.0), max(10.0, h - 2.0)), 12.0, 12.0)

            snap = self._snapshot
            title_suffix = f"  ({snap.label})" if (snap is not None and snap.label) else ""
            p.setFont(ui_font(11, QFont.Weight.DemiBold))
            p.setPen(ink)
            p.drawText(
                QRectF(10.0, 4.0, w - 20.0, 18.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"Alpha Pulse-Train Spectrogram · 8–12 Hz{title_suffix}",
            )

            left_pad = 40.0
            right_pad = 12.0
            top_ribbon_y = 24.0
            ribbon_h = 11.0
            plot_top = top_ribbon_y + ribbon_h + 3.0
            bot_pad = 18.0
            plot_w = max(40.0, w - left_pad - right_pad)
            plot_h = max(32.0, h - plot_top - bot_pad)
            plot_rect = QRectF(left_pad, plot_top, plot_w, plot_h)

            # Boost Pulse Ribbon directly aligned over the spectrogram time axis
            ribbon_rect = QRectF(left_pad, top_ribbon_y, plot_w, ribbon_h)
            p.fillRect(ribbon_rect, QColor("#E2E8F0") if self._light else QColor("#0F172A"))
            p.setFont(mono_font(8, QFont.Weight.Bold))
            p.setPen(sec)
            p.drawText(
                QRectF(2.0, top_ribbon_y, left_pad - 5.0, ribbon_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "BOOST",
            )

            span_s = snap.span_s if snap is not None and snap.span_s > 0 else 60.0
            t_min = 0.0 if (snap is not None and snap.is_trial_frozen) else -span_s
            t_max = span_s if (snap is not None and snap.is_trial_frozen) else 0.0
            t_span = max(1e-3, t_max - t_min)

            if snap is not None and snap.boost_intervals:
                for b0, b1 in snap.boost_intervals:
                    u0 = max(0.0, min(1.0, (float(b0) - t_min) / t_span))
                    u1 = max(0.0, min(1.0, (float(b1) - t_min) / t_span))
                    if u1 > u0:
                        bx = left_pad + u0 * plot_w
                        bw = max(2.5, (u1 - u0) * plot_w)
                        p.fillRect(QRectF(bx, top_ribbon_y + 1.0, bw, ribbon_h - 2.0), QColor("#14B8A6"))

            # Render STFT dB heatmap image
            p.fillRect(plot_rect, QColor("#0B1120"))
            if snap is not None and snap.psd_db.ndim == 2 and snap.psd_db.shape[0] > 0 and snap.psd_db.shape[1] > 0:
                db_mat = snap.psd_db  # (T, F)
                if len(snap.freqs_hz) == db_mat.shape[1]:
                    rhythm_mask = (snap.freqs_hz >= 6.0) & (snap.freqs_hz <= 22.0)
                    rhythm_slice = db_mat[:, rhythm_mask]
                    finite_vals = rhythm_slice[np.isfinite(rhythm_slice)]
                    if len(finite_vals) == 0:
                        finite_vals = db_mat[np.isfinite(db_mat)]
                else:
                    finite_vals = db_mat[np.isfinite(db_mat)]
                if len(finite_vals) > 0:
                    lo_db = float(np.percentile(finite_vals, 12.0))
                    hi_db = float(np.percentile(finite_vals, 98.5))
                    if hi_db - lo_db < 10.0:
                        hi_db = lo_db + 12.0
                else:
                    lo_db, hi_db = -15.0, 20.0

                n_cols = min(int(max(60, round(plot_w))), 600)
                n_freqs = db_mat.shape[1]
                rgb_img = np.zeros((n_freqs, n_cols, 3), dtype=np.uint8)
                rgb_img[:, :] = (11, 17, 32)

                valid_t = np.isfinite(db_mat).all(axis=1) & np.isfinite(snap.times_s)
                safe_times = np.nan_to_num(snap.times_s, nan=t_min, posinf=t_max, neginf=t_min)
                col_x = np.clip(
                    np.round(((safe_times - t_min) / t_span) * (n_cols - 1)).astype(int),
                    0,
                    n_cols - 1,
                )
                norm = np.nan_to_num(
                    (db_mat - lo_db) / max(1e-6, hi_db - lo_db),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                )
                norm = np.clip(norm, 0.0, 1.0)
                lut_idx = np.round(norm * 255.0).astype(int)

                half_w = max(1, int(math.ceil(0.5 * n_cols / max(10.0, t_span * 10.0))))
                for ti in range(len(col_x)):
                    if not valid_t[ti]:
                        continue
                    cx_i = int(col_x[ti])
                    c0 = max(0, cx_i - half_w)
                    c1 = min(n_cols, cx_i + half_w + 1)
                    rgb_col = _JET_LUT_256[lut_idx[ti, ::-1]]
                    rgb_img[:, c0:c1, :] = rgb_col[:, None, :]

                rgb_contig = np.ascontiguousarray(rgb_img)
                qimg = QImage(
                    rgb_contig.data,
                    n_cols,
                    n_freqs,
                    3 * n_cols,
                    QImage.Format.Format_RGB888,
                )
                p.save()
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage(plot_rect, qimg)
                p.restore()
            else:
                p.setPen(QColor("#94A3B8"))
                p.setFont(ui_font(10))
                p.drawText(plot_rect, Qt.AlignmentFlag.AlignCenter, "Collecting 1.0 s posterior EEG window for STFT…")

            f_span = SPEC_FMAX_HZ - SPEC_FMIN_HZ
            for f_guide in (ALPHA_FMIN_HZ, ALPHA_FMAX_HZ):
                uf = (SPEC_FMAX_HZ - f_guide) / f_span
                gy = plot_top + uf * plot_h
                p.setPen(QPen(QColor(255, 255, 255, 205), 1.1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(left_pad, gy), QPointF(left_pad + plot_w, gy))

            p.setPen(QPen(border_col, 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(plot_rect)

            p.setFont(mono_font(8))
            p.setPen(sec)
            for f_lbl in (25.0, 12.0, 8.0, 2.0):
                uf = (SPEC_FMAX_HZ - f_lbl) / f_span
                gy = plot_top + uf * plot_h
                p.drawText(
                    QRectF(1.0, gy - 6.0, left_pad - 4.0, 12.0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{int(f_lbl)}Hz",
                )

            t_mid = 0.5 * (t_min + t_max)
            for frac, tv, align in (
                (0.0, t_min, Qt.AlignmentFlag.AlignLeft),
                (0.5, t_mid, Qt.AlignmentFlag.AlignCenter),
                (1.0, t_max, Qt.AlignmentFlag.AlignRight),
            ):
                tx = left_pad + frac * plot_w
                p.drawText(
                    QRectF(tx - 28.0 if frac > 0 else tx, plot_rect.bottom() + 2.0, 56.0, 13.0),
                    align | Qt.AlignmentFlag.AlignVCenter,
                    f"{tv:+.0f}s" if t_min < 0 else f"{tv:.0f}s",
                )
        finally:
            p.end()


def populate_controls_card(ws: Any) -> _DockedGlassSurface:
    """Build the right-hand Session & Trials inspector section and bind attributes onto ``ws``."""
    ctrl_h = int(MATERIAL_METRICS["controlHeight"])
    ctrl_compact = int(MATERIAL_METRICS["controlHeightCompact"])
    pill_h = int(MATERIAL_METRICS["pillHeight"])

    card = _DockedGlassSurface(radius=14, flat=True)
    ctrl = QVBoxLayout(card)
    ctrl.setContentsMargins(0, 2, 0, 2)
    ctrl.setSpacing(6)

    ctrl_title = QLabel("Session & Trials")
    ctrl_title.setProperty("role", "section")
    ctrl_title.setFont(ui_font(12, QFont.Weight.DemiBold))
    ctrl.addWidget(ctrl_title)

    part_row = QHBoxLayout()
    part_row.setSpacing(5)
    part_lbl = QLabel("Subject")
    part_lbl.setProperty("role", "secondary")
    part_lbl.setFont(ui_font(11))
    part_row.addWidget(part_lbl)
    ws.participant_combo = MacComboBox()
    ws.participant_combo.setEditable(True)
    ws.participant_combo.setFixedHeight(ctrl_compact)
    ws.participant_combo.setFont(ui_font(11))
    ws.participant_combo.addItems(["P1"])
    ws.participant_combo.currentTextChanged.connect(ws._on_participant_changed)
    part_row.addWidget(ws.participant_combo, 1)
    ws.next_participant_button = MacPushButton("+ Next")
    ws.next_participant_button.setFixedHeight(ctrl_compact)
    ws.next_participant_button.setFont(ui_font(11))
    ws.next_participant_button.setToolTip("Add and select next participant (P2, P3, …)")
    ws.next_participant_button.clicked.connect(ws.add_next_participant)
    part_row.addWidget(ws.next_participant_button)
    ctrl.addLayout(part_row)

    ws.calibrate_button = MacPushButton("Calibrate (20 s)")
    ws.calibrate_button.setFixedHeight(ctrl_h)
    ws.calibrate_button.setFont(ui_font(11))
    ws.calibrate_button.clicked.connect(ws.toggle_calibration)
    ctrl.addWidget(ws.calibrate_button)

    aid_row = QHBoxLayout()
    aid_row.setSpacing(5)
    ws.without_aid_button = MacPushButton("Without Aid")
    ws.without_aid_button.setFixedHeight(ctrl_h)
    ws.without_aid_button.setFont(ui_font(11, QFont.Weight.Medium))
    ws.without_aid_button.setToolTip("Start 60 s run with Target Alpha Bandpower masked (unlimited attempts)")
    ws.without_aid_button.clicked.connect(ws.start_without_aid_trial)
    aid_row.addWidget(ws.without_aid_button, 1)

    ws.with_aid_button = MacPushButton("With Aid")
    ws.with_aid_button.setFixedHeight(ctrl_h)
    ws.with_aid_button.setFont(ui_font(11, QFont.Weight.Medium))
    ws.with_aid_button.setToolTip("Start 60 s run with Target Alpha Bandpower visible (unlimited attempts)")
    ws.with_aid_button.clicked.connect(ws.start_with_aid_trial)
    aid_row.addWidget(ws.with_aid_button, 1)

    ws.stop_trial_button = MacPushButton("Stop")
    ws.stop_trial_button.setFixedHeight(ctrl_h)
    ws.stop_trial_button.setFont(ui_font(11))
    ws.stop_trial_button.setToolTip("Cancel the active Without-Aid / With-Aid trial")
    ws.stop_trial_button.clicked.connect(ws.stop_aid_trial)
    aid_row.addWidget(ws.stop_trial_button)
    ctrl.addLayout(aid_row)

    row_start = QHBoxLayout()
    row_start.setSpacing(5)
    ws.start_button = MacPushButton("Start Round")
    ws.start_button.setFixedHeight(ctrl_h)
    ws.start_button.setFont(ui_font(11, QFont.Weight.Medium))
    ws.start_button.clicked.connect(ws.start_round)
    row_start.addWidget(ws.start_button, 1)

    ws.replay_button = MacPushButton("Replay")
    ws.replay_button.setFixedHeight(ctrl_h)
    ws.replay_button.setFont(ui_font(11))
    ws.replay_button.setToolTip(
        "Replay recorded EEG (.bdf, .edf, .gteg, .csv), 8–12 Hz spectrogram, and Target Alpha Bandpower gameplay"
    )
    ws.replay_button.clicked.connect(ws._open_replay_dialog)
    row_start.addWidget(ws.replay_button, 1)

    ws.export_video_button = MacPushButton("Video")
    ws.export_video_button.setFixedHeight(ctrl_h)
    ws.export_video_button.setFont(ui_font(11))
    ws.export_video_button.setToolTip(
        "Render & replay .mp4 video of recorded EEG (.bdf, .edf, .gteg, .csv) + spectrogram + gameplay"
    )
    ws.export_video_button.clicked.connect(ws._open_export_video_dialog)
    row_start.addWidget(ws.export_video_button)
    ctrl.addLayout(row_start)

    ws.recording_status_label = QLabel("Record via top bar ●")
    ws.recording_status_label.setObjectName("nfRecStatusPill")
    ws.recording_status_label.setProperty("recState", "idle")
    ws.recording_status_label.setFixedHeight(pill_h)
    ws.recording_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    ws.recording_status_label.setFont(ui_font(10, QFont.Weight.Medium))
    ws.recording_status_label.setToolTip("Recording is controlled via the top-bar Record EEG button.")
    ctrl.addWidget(ws.recording_status_label)

    tilt_row = QHBoxLayout()
    tilt_row.setSpacing(4)
    ws.tilt_checkbox = CapsuleSwitch("Headset Tilt")
    ws.tilt_checkbox.setFont(ui_font(10))
    ws.tilt_checkbox.setToolTip("Optional Unicorn accelerometer left/right roll steering")
    tilt_row.addWidget(ws.tilt_checkbox)
    tilt_row.addStretch()
    ws.set_neutral_button = MacPushButton("Set Neutral")
    ws.set_neutral_button.setFixedHeight(ctrl_compact)
    ws.set_neutral_button.setFont(ui_font(10))
    ws.set_neutral_button.clicked.connect(ws.set_tilt_neutral)
    tilt_row.addWidget(ws.set_neutral_button)
    ws.popout_button = MacPushButton("Pop Out")
    ws.popout_button.setFixedHeight(ctrl_compact)
    ws.popout_button.setFont(ui_font(10))
    ws.popout_button.clicked.connect(ws._handle_popout_clicked)
    tilt_row.addWidget(ws.popout_button)
    ctrl.addLayout(tilt_row)

    combo_row = QHBoxLayout()
    combo_row.setSpacing(5)
    guard_lbl = QLabel("Guard")
    guard_lbl.setProperty("role", "secondary")
    guard_lbl.setFont(ui_font(10))
    combo_row.addWidget(guard_lbl)
    ws.guard_combo = MacComboBox()
    ws.guard_combo.setFixedHeight(ctrl_compact)
    ws.guard_combo.setFont(ui_font(10))
    for text, data in (("Dry-Cap", "dry_cap"), ("Standard", "standard"), ("Dropout-Only", "dropout_only")):
        ws.guard_combo.addItem(text, data)
    g_idx = ws.guard_combo.findData(ws.guard.guard_mode)
    if g_idx >= 0:
        ws.guard_combo.setCurrentIndex(g_idx)
    ws.guard_combo.currentIndexChanged.connect(ws._on_guard_combo_changed)
    combo_row.addWidget(ws.guard_combo, 1)

    sens_lbl = QLabel("Boost")
    sens_lbl.setProperty("role", "secondary")
    sens_lbl.setFont(ui_font(10))
    combo_row.addWidget(sens_lbl)
    ws.sensitivity_combo = MacComboBox()
    ws.sensitivity_combo.setFixedHeight(ctrl_compact)
    ws.sensitivity_combo.setFont(ui_font(10))
    for text, data in (("Easy", "easy"), ("Balanced", "balanced"), ("Challenge", "challenge")):
        ws.sensitivity_combo.addItem(text, data)
    s_idx = ws.sensitivity_combo.findData(ws.engine.sensitivity)
    if s_idx >= 0:
        ws.sensitivity_combo.setCurrentIndex(s_idx)
    ws.sensitivity_combo.currentIndexChanged.connect(ws._on_sensitivity_combo_changed)
    combo_row.addWidget(ws.sensitivity_combo, 1)
    ctrl.addLayout(combo_row)

    ws.status_note = QLabel("Press Without Aid or With Aid (60 s) · ←/→ or A/D steer")
    ws.status_note.setProperty("role", "secondary")
    ws.status_note.setFont(ui_font(10))
    ws.status_note.setWordWrap(True)
    ctrl.addWidget(ws.status_note)
    ws.controls_card = card
    return card


def populate_runs_card(ws: Any) -> _DockedGlassSurface:
    """Build the Chronological Unlimited Run Log section (`Without Aid` / `With Aid` in time order)."""
    ctrl_compact = int(MATERIAL_METRICS["controlHeightCompact"])
    card = _DockedGlassSurface(radius=14, flat=True)
    lay = QVBoxLayout(card)
    lay.setContentsMargins(0, 2, 0, 2)
    lay.setSpacing(6)

    hdr_row = QHBoxLayout()
    hdr_row.setSpacing(4)
    title = QLabel("Chronological Runs")
    title.setProperty("role", "section")
    title.setFont(ui_font(12, QFont.Weight.DemiBold))
    hdr_row.addWidget(title)
    hdr_row.addStretch()
    lay.addLayout(hdr_row)

    ws.runs_summary_label = QLabel("0 runs · Press Without Aid or With Aid (unlimited attempts)")
    ws.runs_summary_label.setProperty("role", "secondary")
    ws.runs_summary_label.setFont(mono_font(9))
    ws.runs_summary_label.setWordWrap(True)
    lay.addWidget(ws.runs_summary_label)

    ws.runs_list_widget = QListWidget()
    ws.runs_list_widget.setObjectName("nfChronoRunList")
    ws.runs_list_widget.setFont(mono_font(10))
    ws.runs_list_widget.setMinimumHeight(86)
    ws.runs_list_widget.setMaximumHeight(168)
    lay.addWidget(ws.runs_list_widget, 1)

    exp_row = QHBoxLayout()
    exp_row.setSpacing(5)
    ws.export_runs_csv_button = MacPushButton("CSV")
    ws.export_runs_csv_button.setFixedHeight(ctrl_compact)
    ws.export_runs_csv_button.setFont(ui_font(10))
    ws.export_runs_csv_button.setToolTip("Export all chronological Without-Aid / With-Aid runs to CSV")
    ws.export_runs_csv_button.clicked.connect(ws._export_runs_csv_dialog)
    exp_row.addWidget(ws.export_runs_csv_button, 1)

    ws.export_runs_json_button = MacPushButton("JSON")
    ws.export_runs_json_button.setFixedHeight(ctrl_compact)
    ws.export_runs_json_button.setFont(ui_font(10))
    ws.export_runs_json_button.setToolTip("Export all chronological Without-Aid / With-Aid runs & button presses to JSON")
    ws.export_runs_json_button.clicked.connect(ws._export_runs_json_dialog)
    exp_row.addWidget(ws.export_runs_json_button, 1)

    ws.clear_runs_button = MacPushButton("Clear")
    ws.clear_runs_button.setFixedHeight(ctrl_compact)
    ws.clear_runs_button.setFont(ui_font(10))
    ws.clear_runs_button.setToolTip("Clear chronological run log")
    ws.clear_runs_button.clicked.connect(ws.clear_recorded_runs)
    exp_row.addWidget(ws.clear_runs_button)
    lay.addLayout(exp_row)

    ws.runs_card = card
    return card


__all__ = [
    "PLUGIN_ID",
    "PLUGIN_NAME",
    "PLUGIN_SHORTCUT",
    "POSTERIOR_BAR_COLORS",
    "PosteriorAlphaHud",
    "PulseSpectrogramWidget",
    "REPLAY_BADGE_TEXT",
    "REPLAY_FILL_HEX",
    "REPLAY_INK_HEX",
    "WORKSPACE_DIR",
    "_CanvasHudOverlay",
    "_DockedGlassSurface",
    "_PopoutWindow",
    "_PosteriorBarsWidget",
    "_plugin_stylesheet",
    "populate_controls_card",
    "populate_replay_bar",
    "populate_runs_card",
    "replay_badge_text_for",
    "replay_status_text_for",
]
