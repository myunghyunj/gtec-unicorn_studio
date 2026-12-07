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
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from eeg_glass import GlassSurface, prepare_glass_window
from eeg_materials import material_metrics, material_tokens
from eeg_nf_dsp import DEFAULT_BASELINE_UV2, POSTERIOR_LABELS
from eeg_typography import apply_viewer_font, mono_font, ui_font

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


class _DockedGlassSurface(GlassSurface):
    """Docked chrome `GlassSurface` (never overlapping `DoodleJumpCanvas`).

    Keeps `set_backdrop()` strictly EMPTY (`_sources == ()`) so there is ZERO
    `widget.grab()` / `gaussian_filter` CPU stall on the Qt main thread, while
    preserving native macOS 27 `NSGlassEffectView` (`_CocoaGlass`) Liquid Glass
    on docked side/bottom chrome inside `ViewerWindow` (with Qt material fallback
    on offscreen/non-Cocoa hosts).
    """

    def __init__(self, parent: Optional[QWidget] = None, *, radius: int = 14) -> None:
        super().__init__(parent, radius=radius)
        self._sources = ()

    def set_backdrop(self, *widgets: Any) -> None:  # noqa: ARG002
        self._sources = ()
        self._backdrop = self._backdrop.__class__()
        self.update()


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
    """Concentric Light/Dark chrome rules matching viewer material tokens."""
    m = material_metrics() if callable(material_metrics) else {}
    ctrl_r = int(m.get("controlRadius", 8))
    focus_w = int(m.get("focusRingWidth", 2))
    canvas = t.get("canvas", "#191919")
    label = t.get("label", "#e0e0e0")
    secondary = t.get("secondary", "#b0b0b0")
    control = t.get("control", "#2b2b2b")
    hairline = t.get("hairline", "#363636")
    hover = t.get("hover", "#353535")
    active = t.get("active", "#3f3f3f")
    panel = t.get("panel", "#222222")
    accent = t.get("accent", "#0a84ff")
    record = t.get("record", "#ff716d")
    primary_fill = t.get("primaryFill", "#0071e3")
    primary_hover = t.get("primaryHover", "#0068d3")
    primary_pressed = t.get("primaryPressed", "#005dbd")
    primary_ink = t.get("primaryInk", "#ffffff")
    return f"""
QWidget#doodleWorkspace {{
    background: {canvas};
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
QWidget#doodleWorkspace QCheckBox {{
    color: {label};
    spacing: 6px;
}}
QWidget#doodleWorkspace QPushButton,
QWidget#doodleWorkspace QComboBox {{
    background: {control};
    border: 1px solid {hairline};
    border-radius: {ctrl_r}px;
    color: {label};
    padding: 5px 10px;
}}
QWidget#doodleWorkspace QPushButton:hover,
QWidget#doodleWorkspace QComboBox:hover {{
    background: {hover};
}}
QWidget#doodleWorkspace QPushButton:pressed,
QWidget#doodleWorkspace QPushButton:checked {{
    background: {active};
}}
QWidget#doodleWorkspace QPushButton:disabled {{
    color: {secondary};
}}
QWidget#doodleWorkspace QPushButton[accent="primary"] {{
    background: {primary_fill};
    border: 1px solid {primary_hover};
    color: {primary_ink};
    font-weight: 600;
}}
QWidget#doodleWorkspace QPushButton[accent="primary"]:hover {{
    background: {primary_hover};
}}
QWidget#doodleWorkspace QPushButton[accent="primary"]:pressed {{
    background: {primary_pressed};
}}
QWidget#doodleWorkspace QPushButton[accent="record"] {{
    background: {record};
    border: 1px solid {record};
    color: #ffffff;
    font-weight: 600;
}}
QWidget#doodleWorkspace QPushButton:focus,
QWidget#doodleWorkspace QComboBox:focus,
QWidget#doodleWorkspace QCheckBox:focus {{
    border: {focus_w}px solid {accent};
}}
QWidget#doodleWorkspace QComboBox QAbstractItemView {{
    background: {panel};
    color: {label};
    selection-background-color: {accent};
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
        self.setMinimumHeight(94)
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

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, radius=14)
        self._light: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)
        title = QLabel("Posterior Alpha · 10 Hz")
        title.setProperty("role", "section")
        title.setFont(ui_font(12, QFont.Weight.DemiBold))
        header.addWidget(title)
        header.addStretch()

        self.signal_pill = QLabel("WARMUP")
        self.signal_pill.setObjectName("nfSignalPill")
        self.signal_pill.setFont(ui_font(10, QFont.Weight.Bold))
        header.addWidget(self.signal_pill)
        layout.addLayout(header)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_lbl = QLabel("Drive")
        mode_lbl.setProperty("role", "secondary")
        mode_lbl.setFont(ui_font(11))
        mode_row.addWidget(mode_lbl)

        self.mode_combo = QComboBox()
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
        self.signal_pill.setText(label)
        self.signal_pill.setStyleSheet(
            f"QLabel#nfSignalPill {{ background: {bg}; color: {fg}; "
            "border-radius: 9px; padding: 2px 8px; font-weight: 700; }"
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
            self._apply_pill_style("replay", REPLAY_BADGE_TEXT)
            warmup_note = f" · Warming up ({buffer_fill}/{win_samples})" if oz_uv2 is None else ""
            self.signal_pill.setToolTip(f"Offline .gteg replay mode (non-live){warmup_note}\n{diag_tip}")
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
        self.setWindowTitle(f"{PLUGIN_NAME} — Unicorn Viewer")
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
    bar = _DockedGlassSurface(radius=14)
    rep_lay = QHBoxLayout(bar)
    rep_lay.setContentsMargins(10, 6, 10, 6)
    rep_lay.setSpacing(8)
    ws.replay_mode_banner = QLabel(REPLAY_BADGE_TEXT)
    ws.replay_mode_banner.setObjectName("nfReplayBadge")
    ws.replay_mode_banner.setFont(ui_font(11, QFont.Weight.Bold))
    rep_lay.addWidget(ws.replay_mode_banner)
    ws.replay_play_btn = QPushButton("Pause")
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
    ws.replay_exit_btn = QPushButton("Exit Replay")
    ws.replay_exit_btn.setFont(ui_font(12))
    ws.replay_exit_btn.clicked.connect(ws.exit_replay_mode)
    rep_lay.addWidget(ws.replay_exit_btn)
    bar.hide()
    ws.replay_bar = bar
    return bar


def populate_controls_card(ws: Any) -> _DockedGlassSurface:
    """Build the right-hand Session Controls glass card and bind attributes onto ``ws``."""
    card = _DockedGlassSurface(radius=14)
    card.setFixedWidth(284)
    ctrl = QVBoxLayout(card)
    ctrl.setContentsMargins(12, 10, 12, 10)
    ctrl.setSpacing(7)

    ctrl_title = QLabel("Session Controls")
    ctrl_title.setProperty("role", "section")
    ctrl_title.setFont(ui_font(12, QFont.Weight.DemiBold))
    ctrl.addWidget(ctrl_title)

    ws.mode_combo = QComboBox()
    ws.mode_combo.setAccessibleName("Doodle mode")
    ws.mode_combo.addItem("Free Play", "free_play")
    ws.mode_combo.addItem("Guided Demo", "guided")
    ctrl.addWidget(ws.mode_combo)

    ws.free_play_controls = QWidget()
    free = QVBoxLayout(ws.free_play_controls)
    free.setContentsMargins(0, 0, 0, 0)
    free.setSpacing(6)
    ctrl.addWidget(ws.free_play_controls)
    ws.calibrate_button = QPushButton("Calibrate (20 s)")
    ws.calibrate_button.setFont(ui_font(12))
    ws.calibrate_button.clicked.connect(ws.toggle_calibration)
    free.addWidget(ws.calibrate_button)

    row_start = QHBoxLayout()
    row_start.setSpacing(6)
    ws.start_button = QPushButton("Start Round")
    ws.start_button.setProperty("accent", "primary")
    ws.start_button.setFont(ui_font(12))
    ws.start_button.clicked.connect(ws.start_round)
    row_start.addWidget(ws.start_button, 1)
    ws.start_record_button = QPushButton("Start + Record")
    ws.start_record_button.setProperty("accent", "record")
    ws.start_record_button.setFont(ui_font(12))
    ws.start_record_button.clicked.connect(ws.start_round_and_record)
    row_start.addWidget(ws.start_record_button, 1)
    free.addLayout(row_start)

    tilt_row = QHBoxLayout()
    tilt_row.setSpacing(6)
    ws.tilt_checkbox = QCheckBox("Headset Tilt")
    ws.tilt_checkbox.setFont(ui_font(12))
    ws.tilt_checkbox.setToolTip("Optional Unicorn accelerometer left/right roll steering")
    tilt_row.addWidget(ws.tilt_checkbox)
    tilt_row.addStretch()
    ws.set_neutral_button = QPushButton("Set Neutral")
    ws.set_neutral_button.setFont(ui_font(11))
    ws.set_neutral_button.clicked.connect(ws.set_tilt_neutral)
    tilt_row.addWidget(ws.set_neutral_button)
    free.addLayout(tilt_row)

    guard_row = QHBoxLayout()
    guard_row.setSpacing(6)
    guard_lbl = QLabel("Guard")
    guard_lbl.setProperty("role", "secondary")
    guard_lbl.setFont(ui_font(11))
    guard_row.addWidget(guard_lbl)
    ws.guard_combo = QComboBox()
    ws.guard_combo.setFont(ui_font(11))
    for text, data in (("Dry-Cap", "dry_cap"), ("Standard", "standard"), ("Dropout-Only", "dropout_only")):
        ws.guard_combo.addItem(text, data)
    g_idx = ws.guard_combo.findData(ws.guard.guard_mode)
    if g_idx >= 0:
        ws.guard_combo.setCurrentIndex(g_idx)
    ws.guard_combo.currentIndexChanged.connect(ws._on_guard_combo_changed)
    guard_row.addWidget(ws.guard_combo, 1)
    free.addLayout(guard_row)

    sens_row = QHBoxLayout()
    sens_row.setSpacing(6)
    sens_lbl = QLabel("Boost")
    sens_lbl.setProperty("role", "secondary")
    sens_lbl.setFont(ui_font(11))
    sens_row.addWidget(sens_lbl)
    ws.sensitivity_combo = QComboBox()
    ws.sensitivity_combo.setFont(ui_font(11))
    for text, data in (("Easy", "easy"), ("Balanced", "balanced"), ("Challenge", "challenge")):
        ws.sensitivity_combo.addItem(text, data)
    s_idx = ws.sensitivity_combo.findData(ws.engine.sensitivity)
    if s_idx >= 0:
        ws.sensitivity_combo.setCurrentIndex(s_idx)
    ws.sensitivity_combo.currentIndexChanged.connect(ws._on_sensitivity_combo_changed)
    sens_row.addWidget(ws.sensitivity_combo, 1)
    free.addLayout(sens_row)

    ws.guided_controls = QWidget()
    guide = QVBoxLayout(ws.guided_controls)
    guide.setContentsMargins(0, 0, 0, 0)
    guide.setSpacing(6)
    ws.guided_options = QWidget()
    settings = QFormLayout(ws.guided_options)
    settings.setContentsMargins(0, 2, 0, 4)
    ws.guided_channel_combo = QComboBox()
    ws.guided_channel_combo.addItem("Oz", "oz")
    ws.guided_channel_combo.addItem("PO7 / Oz / PO8 mean", "posterior_mean")
    settings.addRow("Alpha channel", ws.guided_channel_combo)
    for label, name, default in (("Practice limit", "guided_practice_s", 120),
                                 ("Game limit", "guided_game_s", 600)):
        duration = QSpinBox()
        duration.setRange(3, 2_147_483_647)  # Whole seconds, longer than the 2 s feature window.
        duration.setValue(default)
        duration.setSuffix(" s")
        settings.addRow(label, duration)
        setattr(ws, name, duration)
    guide.addWidget(ws.guided_options)

    ws.guided_note = QLabel("Keep your eyes open throughout. Start recording to begin calibration.")
    ws.guided_note.setFont(ui_font(12))
    ws.guided_note.setWordWrap(True)
    ws.guided_note.setTextFormat(Qt.TextFormat.PlainText)
    guide.addWidget(ws.guided_note)
    for name, label in (("guided_start_button", "Start recorded demo"),
                        ("guided_retry_save_button", "Retry saving guided data"),
                        ("guided_continue_button", "Continue"),
                        ("guided_round_button", "Another round"),
                        ("guided_pause_button", "Pause"),
                        ("guided_finish_button", "Finish"),
                        ("guided_stop_button", "Stop")):
        button = QPushButton(label)
        button.setFont(ui_font(12))
        button.setVisible(name == "guided_start_button")
        guide.addWidget(button)
        setattr(ws, name, button)
    ctrl.addWidget(ws.guided_controls)
    ws.guided_controls.hide()

    window_row = QHBoxLayout()
    window_row.setSpacing(6)
    ws.popout_button = QPushButton("Pop Out")
    ws.popout_button.setFont(ui_font(12))
    ws.popout_button.clicked.connect(ws._handle_popout_clicked)
    window_row.addWidget(ws.popout_button, 1)
    ws.replay_button = QPushButton("Replay .gteg")
    ws.replay_button.setFont(ui_font(12))
    ws.replay_button.clicked.connect(ws._open_replay_dialog)
    window_row.addWidget(ws.replay_button, 1)
    ctrl.addLayout(window_row)

    ws.status_note = QLabel("←/→ or A/D steer · Space start · P pause")
    ws.status_note.setProperty("role", "secondary")
    ws.status_note.setFont(ui_font(11))
    ws.status_note.setWordWrap(True)
    ctrl.addWidget(ws.status_note)
    ws.controls_card = card
    return card


__all__ = [
    "PLUGIN_ID",
    "PLUGIN_NAME",
    "PLUGIN_SHORTCUT",
    "POSTERIOR_BAR_COLORS",
    "PosteriorAlphaHud",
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
]
