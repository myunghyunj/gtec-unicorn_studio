"""60 fps QPainter visuals for Alpha Ring Runner:
- `ConcentricRingWidget`   (active concentric target annulus + `Without Aid` mask)
- `RunnerTrackWidget`      (scrolling track, boosting character, countdown HUD & fold toggle)
- `PulseSpectrogramWidget` (`2–25 Hz` STFT heatmap + `8–12 Hz` alpha band + Boost Pulse ribbon)
- `PairedComparisonChartWidget` (multi-participant `Without Aid` vs. `With Aid` 1-min distance chart)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2] / "src", _HERE.parents[2]):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
    from unicorn_hardware_check import ensure_qt_plugin_path

    ensure_qt_plugin_path()

from PySide6.QtCore import QPointF, QRectF, Qt, Signal  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (  # noqa: E402
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from eeg_colormaps import DEFAULT_SPECTROGRAM_MAP, spectrogram_colormap  # noqa: E402
from eeg_materials import material_tokens  # noqa: E402
from eeg_typography import mono_font, ui_font  # noqa: E402

from .engine import R_IN, R_OUT, classify_ring_zone  # noqa: E402
from .experiment_store import GroupComparisonStats, ParticipantRecord  # noqa: E402
from .spectrogram_buffer import (  # noqa: E402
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
REPLAY_BADGE_TEXT: str = "REPLAY (.gteg)"


# ---------------------------------------------------------------------------
# 1. Concentric Alpha Target Gauge (`동심원 세기 조절`)
# ---------------------------------------------------------------------------


class ConcentricRingWidget(QWidget):
    """Concentric target annulus gauge (`[R_IN, R_OUT]` teal ring) with `Without Aid` masking."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(230, 230)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._light: bool = False
        self._radius_norm: float = 0.22
        self._zone: str = "under"
        self._aid_visible: bool = True
        self._boost_active: bool = False
        self._signal_ok: bool = True
        self._replay_mode: bool = False
        self._alpha_uv2: Optional[float] = None
        self._ring_in_uv2: float = 6.0
        self._ring_out_uv2: float = 10.0
        self._phase: str = "idle"
        self._cal_stage_text: str = ""
        self._pulse_phase: float = 0.0

    @property
    def aid_visible(self) -> bool:
        return self._aid_visible

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.update()

    def update_gauge(
        self,
        *,
        radius_norm: float,
        aid_visible: bool,
        boost_active: bool,
        signal_ok: bool,
        alpha_uv2: Optional[float],
        ring_in_uv2: float,
        ring_out_uv2: float,
        phase: str,
        replay_mode: bool = False,
        cal_stage_text: str = "",
        dt_s: float = 1.0 / 60.0,
    ) -> None:
        r_safe = float(radius_norm) if math.isfinite(float(radius_norm)) else 0.0
        self._radius_norm = max(0.0, min(1.0, r_safe))
        self._zone = classify_ring_zone(self._radius_norm)
        self._aid_visible = bool(aid_visible)
        self._boost_active = bool(boost_active)
        self._signal_ok = bool(signal_ok)
        self._alpha_uv2 = alpha_uv2 if (alpha_uv2 is not None and math.isfinite(float(alpha_uv2))) else None
        self._ring_in_uv2 = float(ring_in_uv2)
        self._ring_out_uv2 = float(ring_out_uv2)
        self._phase = str(phase)
        self._replay_mode = bool(replay_mode)
        self._cal_stage_text = str(cal_stage_text)
        self._pulse_phase = (self._pulse_phase + max(0.0, float(dt_s)) * 5.0) % (2.0 * math.pi)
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

            bounds = QRectF(1.0, 1.0, max(10.0, w - 2.0), max(10.0, h - 2.0))
            p.setPen(QPen(border_col, 1.0))
            p.setBrush(card_bg)
            p.drawRoundedRect(bounds, 14.0, 14.0)

            # Header caption
            p.setFont(ui_font(12, QFont.Weight.DemiBold))
            p.setPen(ink)
            hdr_txt = "Concentric Alpha Target (8–12 Hz)"
            p.drawText(QRectF(12.0, 8.0, w - 24.0, 20.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, hdr_txt)

            if not self._aid_visible:
                # WITHOUT AID: strictly mask concentric target ring & live radius circle
                mask_rect = QRectF(16.0, 36.0, max(40.0, w - 32.0), max(40.0, h - 52.0))
                mask_fill = QColor("#E2E8F0") if self._light else QColor("#0F172A")
                p.setPen(QPen(QColor("#64748B"), 1.4, Qt.PenStyle.DashLine))
                p.setBrush(mask_fill)
                p.drawRoundedRect(mask_rect, 12.0, 12.0)

                cx_m, cy_m = mask_rect.center().x(), mask_rect.center().y() - 18.0
                r_icon = min(mask_rect.width(), mask_rect.height()) * 0.16
                p.setPen(QPen(QColor("#64748B"), 2.0, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx_m, cy_m), r_icon, r_icon)
                p.drawLine(QPointF(cx_m - r_icon, cy_m + r_icon), QPointF(cx_m + r_icon, cy_m - r_icon))

                p.setPen(ink)
                p.setFont(ui_font(13, QFont.Weight.Bold))
                p.drawText(
                    QRectF(mask_rect.left() + 10.0, cy_m + r_icon + 6.0, mask_rect.width() - 20.0, 22.0),
                    Qt.AlignmentFlag.AlignCenter,
                    "WITHOUT AID (원 가림)",
                )
                p.setPen(sec)
                p.setFont(ui_font(11))
                p.drawText(
                    QRectF(mask_rect.left() + 10.0, cy_m + r_icon + 28.0, mask_rect.width() - 20.0, 38.0),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    "Concentric ring hidden.\nRegulate alpha & watch runner BOOST!",
                )
                return

            # WITH AID / WARMUP / IDLE: draw exact 3-zone concentric ring diagram
            top_pad = 32.0
            bot_pad = 32.0
            avail_w = max(40.0, w - 24.0)
            avail_h = max(40.0, h - top_pad - bot_pad)
            max_r = max(24.0, min(avail_w, avail_h) * 0.46)
            cx = w * 0.5
            cy = top_pad + avail_h * 0.5

            r_out_px = max_r * R_OUT
            r_in_px = max_r * R_IN

            outer_fill = QColor("#F8FAFC") if self._light else QColor("#0F172A")
            inner_fill = QColor("#FFFFFF") if self._light else QColor("#131C28")
            ring_outline = QColor("#0F172A") if self._light else QColor("#CBD5E1")

            in_sweet_spot = self._signal_ok and self._zone == "in_ring"
            if in_sweet_spot:
                glow = 0.5 + 0.5 * math.sin(self._pulse_phase)
                teal_ring = QColor(
                    int(16 + 10 * glow),
                    int(118 + 38 * glow),
                    int(142 + 30 * glow),
                )
            else:
                teal_ring = QColor("#155E75")  # Deep teal matching user reference diagram

            # 1) Outer overshoot circle (R_max)
            p.setPen(QPen(ring_outline, 1.5))
            p.setBrush(outer_fill)
            p.drawEllipse(QPointF(cx, cy), max_r, max_r)

            # 2) Middle teal target ring [R_IN, R_OUT] via QPainterPath annulus
            outer_ring_path = QPainterPath()
            outer_ring_path.addEllipse(QPointF(cx, cy), r_out_px, r_out_px)
            inner_hole_path = QPainterPath()
            inner_hole_path.addEllipse(QPointF(cx, cy), r_in_px, r_in_px)
            annulus_path = outer_ring_path.subtracted(inner_hole_path)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(teal_ring)
            p.drawPath(annulus_path)

            # Crisp concentric borders at R_OUT and R_IN
            p.setPen(QPen(ring_outline, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), r_out_px, r_out_px)
            p.setBrush(inner_fill)
            p.drawEllipse(QPointF(cx, cy), r_in_px, r_in_px)

            # 3) Live modulated alpha circle r(t)
            live_r_px = max(6.0, self._radius_norm * max_r)
            if not self._signal_ok:
                live_col = QColor("#DC2626")
                zone_txt = "SIGNAL HOLD"
            elif self._zone == "in_ring":
                live_col = QColor("#2DD4BF") if not self._light else QColor("#0F766E")
                zone_txt = "IN RING · BOOST!" if self._boost_active else "IN TARGET RING"
            elif self._zone == "overshoot":
                live_col = QColor("#F59E0B")
                zone_txt = "OVERSHOOT (Ease Alpha)"
            else:
                live_col = QColor("#38BDF8") if not self._light else QColor("#0284C7")
                zone_txt = "UNDER TARGET"

            grad = QRadialGradient(QPointF(cx, cy), max(live_r_px, 8.0))
            c_center = QColor(live_col)
            c_center.setAlpha(20)
            c_edge = QColor(live_col)
            c_edge.setAlpha(95 if in_sweet_spot else 70)
            grad.setColorAt(0.0, c_center)
            grad.setColorAt(1.0, c_edge)

            p.setPen(QPen(live_col, 3.0 if in_sweet_spot else 2.4))
            p.setBrush(QBrush(grad))
            p.drawEllipse(QPointF(cx, cy), live_r_px, live_r_px)

            # Center readout
            p.setPen(ink)
            p.setFont(mono_font(13, QFont.Weight.Bold))
            val_txt = "—" if self._alpha_uv2 is None else f"{self._alpha_uv2:.1f} µV²"
            p.drawText(QRectF(cx - 62.0, cy - 16.0, 124.0, 18.0), Qt.AlignmentFlag.AlignCenter, val_txt)

            p.setPen(sec)
            p.setFont(mono_font(10))
            pct_txt = f"r={self._radius_norm * 100.0:3.0f}%"
            p.drawText(QRectF(cx - 50.0, cy + 1.0, 100.0, 15.0), Qt.AlignmentFlag.AlignCenter, pct_txt)

            # Footer status & target band in µV²
            foot_txt = (
                self._cal_stage_text
                if self._cal_stage_text
                else f"{zone_txt}  ·  Ring [{self._ring_in_uv2:.1f}–{self._ring_out_uv2:.1f} µV²]"
            )
            p.setFont(mono_font(10, QFont.Weight.DemiBold))
            p.setPen(live_col if not self._cal_stage_text else ink)
            p.drawText(QRectF(8.0, h - 26.0, w - 16.0, 20.0), Qt.AlignmentFlag.AlignCenter, foot_txt)
        finally:
            p.end()


# ---------------------------------------------------------------------------
# 2. Runner Track & Boosting Character Canvas
# ---------------------------------------------------------------------------


class _RunnerHudOverlay(QFrame):
    """Non-glass translucent top HUD bar over `RunnerTrackWidget`."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("runnerCanvasHud")
        self.setAutoFillBackground(False)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            p.setPen(QPen(QColor(148, 163, 184, 72), 1.0))
            p.setBrush(QColor(10, 22, 42, 204))
            p.drawRoundedRect(rect, 12.0, 12.0)
        finally:
            p.end()


class RunnerTrackWidget(QWidget):
    """60 fps side-scrolling runner viewport with Boost sprint trail, timer, distance & fold button."""

    foldPanelsRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 185)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

        self._light: bool = False
        self._side_panels_folded: bool = False
        self._distance_m: float = 0.0
        self._speed_mps: float = 0.0
        self._boost_active: bool = False
        self._remaining_s: float = 60.0
        self._elapsed_s: float = 0.0
        self._target_s: float = 60.0
        self._phase: str = "idle"
        self._condition: Optional[str] = None
        self._participant_id: str = "P1"
        self._signal_ok: bool = True
        self._pause_reason: str = ""
        self._replay_mode: bool = False
        self._boost_pulses: int = 0
        self._cal_progress: Optional[float] = None
        self._cal_prompt: str = ""
        self._stride_phase: float = 0.0
        self._trail_dots: list[list[float]] = []

        self.top_hud = _RunnerHudOverlay(self)
        self._hud_root = QVBoxLayout(self.top_hud)
        self._hud_root.setContentsMargins(10, 5, 10, 5)
        self._hud_root.setSpacing(4)

        self._hud_row1 = QHBoxLayout()
        self._hud_row1.setContentsMargins(0, 0, 0, 0)
        self._hud_row1.setSpacing(8)

        self._hud_row2_widget = QWidget(self.top_hud)
        self._hud_row2 = QHBoxLayout(self._hud_row2_widget)
        self._hud_row2.setContentsMargins(0, 0, 0, 0)
        self._hud_row2.setSpacing(8)
        self._hud_row2_widget.hide()

        self.condition_badge = QLabel("READY · P1")
        self.condition_badge.setObjectName("runnerCondBadge")
        self.condition_badge.setFont(ui_font(11, QFont.Weight.Bold))
        self._hud_row1.addWidget(self.condition_badge)

        self.timer_label = QLabel("60.0 s")
        self.timer_label.setFont(mono_font(15, QFont.Weight.Bold))
        self.timer_label.setStyleSheet("color: #F8FAFC; background: transparent;")
        self._hud_row1.addWidget(self.timer_label)

        self.distance_label = QLabel("0.0 m")
        self.distance_label.setFont(mono_font(16, QFont.Weight.Bold))
        self.distance_label.setStyleSheet("color: #2DD4BF; background: transparent;")
        self._hud_row1.addWidget(self.distance_label)

        self._hud_row1.addStretch(1)

        self.speed_label = QLabel("0.0 m/s · Pulses 0")
        self.speed_label.setFont(mono_font(11, QFont.Weight.DemiBold))
        self.speed_label.setStyleSheet("color: #CBD5E1; background: transparent;")
        self._hud_row1.addWidget(self.speed_label)

        self.fold_panels_button = QPushButton("Panels ▸")
        self.fold_panels_button.setObjectName("runnerHudFoldBtn")
        self.fold_panels_button.setFont(ui_font(11, QFont.Weight.DemiBold))
        self.fold_panels_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.fold_panels_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fold_panels_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.fold_panels_button.setToolTip("Fold side columns to maximize task view")
        self.fold_panels_button.clicked.connect(self._on_fold_clicked)
        self._hud_row1.addWidget(self.fold_panels_button)

        self._hud_root.addLayout(self._hud_row1)
        self._hud_root.addWidget(self._hud_row2_widget)
        self._hud_wrapped: bool = False

        self._apply_badge_style("#334155", "#F8FAFC")
        self._position_hud()

    def _on_fold_clicked(self, _checked: bool = False) -> None:
        self.foldPanelsRequested.emit()
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    @property
    def side_panels_folded(self) -> bool:
        return self._side_panels_folded

    def set_side_panels_folded(self, folded: bool) -> None:
        self._side_panels_folded = bool(folded)
        if self._side_panels_folded:
            self.fold_panels_button.setText("◂ Panels")
            self.fold_panels_button.setToolTip("Show task & inspector side columns")
        else:
            self.fold_panels_button.setText("Panels ▸")
            self.fold_panels_button.setToolTip("Fold side columns to maximize task view")
        self._position_hud()
        self.update()

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self._position_hud()
        self.update()

    def _apply_badge_style(self, bg_hex: str, fg_hex: str) -> None:
        self.condition_badge.setStyleSheet(
            f"QLabel#runnerCondBadge {{ background: {bg_hex}; color: {fg_hex}; "
            "border-radius: 8px; padding: 3px 9px; font-weight: 700; }"
        )

    def _refresh_hud_strings(self, *, compact: bool) -> None:
        pid = self._participant_id[:10] if compact else self._participant_id
        if self._replay_mode:
            tokens = material_tokens(self._light)
            txt = f"REPLAY · {pid}" if compact else f"{REPLAY_BADGE_TEXT} · {pid}"
            self.condition_badge.setText(txt)
            self._apply_badge_style(tokens["replayFill"], tokens["replayInk"])
        elif not self._signal_ok:
            txt = f"HOLD · {pid}" if compact else f"SIGNAL HOLD · {pid}"
            self.condition_badge.setText(txt)
            self._apply_badge_style("#991B1B", "#FEE2E2")
        elif self._phase == "calibrating":
            txt = f"CAL · {pid}" if compact else f"CALIBRATING · {pid}"
            self.condition_badge.setText(txt)
            self._apply_badge_style("#1D4ED8", "#EFF6FF")
        elif self._phase == "without_aid":
            txt = f"{pid} · NO AID" if compact else f"{pid} · WITHOUT AID (원 가림)"
            self.condition_badge.setText(txt)
            self._apply_badge_style("#475569", "#F8FAFC")
        elif self._phase == "with_aid":
            txt = f"{pid} · WITH AID" if compact else f"{pid} · WITH AID (동심원)"
            self.condition_badge.setText(txt)
            self._apply_badge_style("#0F766E", "#ECFEFF")
        elif self._phase == "warmup":
            txt = f"{pid} · WARMUP" if compact else f"{pid} · WARMUP (15 s)"
            self.condition_badge.setText(txt)
            self._apply_badge_style("#0369A1", "#F0F9FF")
        elif self._phase == "trial_complete":
            self.condition_badge.setText(f"{pid} · FINISH")
            self._apply_badge_style("#065F46", "#D1FAE5")
        else:
            self.condition_badge.setText(f"READY · {pid}")
            self._apply_badge_style("#334155", "#F8FAFC")

        shown_time = self._remaining_s if self._phase in ("warmup", "without_aid", "with_aid") else self._target_s
        self.timer_label.setText(f"{shown_time:4.1f} s")
        self.distance_label.setText(f"{self._distance_m:5.1f} m")
        if compact:
            spd_prefix = "⚡ " if self._boost_active else ""
            self.speed_label.setText(f"{spd_prefix}{self._speed_mps:3.1f} m/s · ×{self._boost_pulses}")
        else:
            spd_prefix = "⚡ BOOST " if self._boost_active else ""
            self.speed_label.setText(f"{spd_prefix}{self._speed_mps:3.1f} m/s · Pulses {self._boost_pulses}")
        self.speed_label.setStyleSheet(
            f"color: {'#2DD4BF' if self._boost_active else '#CBD5E1'}; background: transparent;"
        )

    def _position_hud(self) -> None:
        margin = 8
        hud_w = max(160, self.width() - 2 * margin)
        inner_w = max(120, hud_w - 20)

        self._refresh_hud_strings(compact=(inner_w < 430))

        fm_badge = QFontMetrics(self.condition_badge.font())
        fm_timer = QFontMetrics(self.timer_label.font())
        fm_dist = QFontMetrics(self.distance_label.font())
        fm_speed = QFontMetrics(self.speed_label.font())
        fm_fold = QFontMetrics(self.fold_panels_button.font())

        badge_w = fm_badge.horizontalAdvance(self.condition_badge.text()) + 22
        timer_w = max(fm_timer.horizontalAdvance(self.timer_label.text()), fm_timer.horizontalAdvance("60.0 s")) + 4
        dist_w = max(fm_dist.horizontalAdvance(self.distance_label.text()), fm_dist.horizontalAdvance("000.0 m")) + 4
        speed_w = fm_speed.horizontalAdvance(self.speed_label.text()) + 4
        fold_w = max(
            fm_fold.horizontalAdvance(self.fold_panels_button.text()),
            fm_fold.horizontalAdvance("Panels ▸"),
            fm_fold.horizontalAdvance("◂ Panels"),
        ) + 22

        self.condition_badge.setMinimumWidth(badge_w)
        self.timer_label.setMinimumWidth(timer_w)
        self.distance_label.setMinimumWidth(dist_w)
        self.speed_label.setMinimumWidth(speed_w)
        self.fold_panels_button.setMinimumWidth(fold_w)

        single_row_w = badge_w + 8 + timer_w + 8 + dist_w + 12 + speed_w + 8 + fold_w
        should_wrap = single_row_w > inner_w

        if should_wrap != self._hud_wrapped:
            self._hud_wrapped = should_wrap
            while self._hud_row1.count():
                self._hud_row1.takeAt(0)
            while self._hud_row2.count():
                self._hud_row2.takeAt(0)
            if should_wrap:
                self.condition_badge.setParent(self.top_hud)
                self.fold_panels_button.setParent(self.top_hud)
                self._hud_row1.addWidget(self.condition_badge)
                self._hud_row1.addStretch(1)
                self._hud_row1.addWidget(self.fold_panels_button)

                self.timer_label.setParent(self._hud_row2_widget)
                self.distance_label.setParent(self._hud_row2_widget)
                self.speed_label.setParent(self._hud_row2_widget)
                self._hud_row2.addWidget(self.timer_label)
                self._hud_row2.addWidget(self.distance_label)
                self._hud_row2.addStretch(1)
                self._hud_row2.addWidget(self.speed_label)
                self._hud_row2_widget.show()
            else:
                self._hud_row2_widget.hide()
                for w_child in (
                    self.condition_badge,
                    self.timer_label,
                    self.distance_label,
                    self.speed_label,
                    self.fold_panels_button,
                ):
                    w_child.setParent(self.top_hud)
                self._hud_row1.addWidget(self.condition_badge)
                self._hud_row1.addWidget(self.timer_label)
                self._hud_row1.addWidget(self.distance_label)
                self._hud_row1.addStretch(1)
                self._hud_row1.addWidget(self.speed_label)
                self._hud_row1.addWidget(self.fold_panels_button)

        row1_h = max(26, fm_badge.height() + 10)
        row2_h = max(24, fm_dist.height() + 4)
        hud_h = (row1_h + 4 + row2_h + 10) if should_wrap else 42
        self.top_hud.setGeometry(margin, margin, hud_w, hud_h)
        if self._hud_wrapped:
            self._hud_row2.activate()
        self._hud_root.activate()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._position_hud()

    def update_runner(
        self,
        snapshot: dict[str, Any],
        *,
        replay_mode: bool = False,
        cal_progress: Optional[float] = None,
        cal_prompt: str = "",
        dt_s: float = 1.0 / 60.0,
    ) -> None:
        dt = max(0.0, min(0.1, float(dt_s)))
        self._participant_id = str(snapshot.get("participant_id") or "P1")
        self._phase = str(snapshot.get("phase") or "idle")
        self._condition = snapshot.get("active_condition")
        self._distance_m = float(snapshot.get("distance_m") or 0.0)
        self._speed_mps = float(snapshot.get("speed_mps") or 0.0)
        self._boost_active = bool(snapshot.get("boost_active", False))
        self._remaining_s = float(snapshot.get("remaining_active_s") or 0.0)
        self._elapsed_s = float(snapshot.get("elapsed_active_s") or 0.0)
        self._target_s = float(snapshot.get("target_duration_s") or 60.0)
        self._signal_ok = bool(snapshot.get("signal_ok", True))
        self._pause_reason = str(snapshot.get("pause_reason") or "")
        self._boost_pulses = int(snapshot.get("boost_pulse_count") or 0)
        self._replay_mode = bool(replay_mode)
        self._cal_progress = cal_progress
        self._cal_prompt = str(cal_prompt)

        # Advance character leg stride proportionally to actual running velocity
        if self._speed_mps > 0.05:
            self._stride_phase = (self._stride_phase + dt * self._speed_mps * 2.4) % (2.0 * math.pi)
        elif self._phase == "idle" and self._boost_active:
            self._stride_phase = (self._stride_phase + dt * 6.0) % (2.0 * math.pi)

        if self._boost_active and self._speed_mps > 0.1 and len(self._trail_dots) < 28:
            self._trail_dots.append([0.0, (len(self._trail_dots) % 5 - 2) * 5.5, 1.0])
        kept: list[list[float]] = []
        for dot in self._trail_dots:
            dot[0] -= dt * 165.0
            dot[2] -= dt * 2.6
            if dot[2] > 0.0:
                kept.append(dot)
        self._trail_dots = kept

        self._position_hud()
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = float(self.width()), float(self.height())

            # Sky / stadium backdrop gradient
            sky = QLinearGradient(0.0, 0.0, 0.0, h)
            if self._light:
                sky.setColorAt(0.0, QColor("#E0F2FE"))
                sky.setColorAt(0.68, QColor("#F1F5F9"))
                sky.setColorAt(1.0, QColor("#E2E8F0"))
            else:
                sky.setColorAt(0.0, QColor("#0B1324"))
                sky.setColorAt(0.68, QColor("#111C33"))
                sky.setColorAt(1.0, QColor("#0F172A"))
            p.fillRect(self.rect(), sky)

            ground_y = h - 38.0
            track_rect = QRectF(0.0, ground_y, w, h - ground_y)
            p.fillRect(track_rect, QColor("#CBD5E1") if self._light else QColor("#1E293B"))
            p.setPen(QPen(QColor("#0E7490" if self._boost_active else "#64748B"), 2.2))
            p.drawLine(QPointF(0.0, ground_y), QPointF(w, ground_y))

            # Scrolling distance markers (1 m == 14 px)
            px_per_m = 14.0
            runner_x = min(w * 0.30, 140.0)
            tick_step_m = 5.0
            first_m = math.floor((self._distance_m - runner_x / px_per_m) / tick_step_m) * tick_step_m
            max_m = self._distance_m + (w - runner_x) / px_per_m + tick_step_m
            p.setFont(mono_font(10))
            m_cur = max(0.0, first_m)
            while m_cur <= max_m:
                tx = runner_x + (m_cur - self._distance_m) * px_per_m
                if -20.0 <= tx <= w + 20.0:
                    major = abs(m_cur % 25.0) < 1e-6
                    tick_h = 12.0 if major else 6.0
                    p.setPen(QPen(QColor("#475569" if self._light else "#94A3B8"), 1.5 if major else 1.0))
                    p.drawLine(QPointF(tx, ground_y), QPointF(tx, ground_y + tick_h))
                    if major:
                        p.drawText(
                            QRectF(tx - 26.0, ground_y + 13.0, 52.0, 16.0),
                            Qt.AlignmentFlag.AlignCenter,
                            f"{int(round(m_cur))}m",
                        )
                m_cur += tick_step_m

            # Progress bar along top of ground line during active trials
            if self._phase in ("warmup", "without_aid", "with_aid") and self._target_s > 0.0:
                prog = max(0.0, min(1.0, self._elapsed_s / self._target_s))
                p.fillRect(QRectF(0.0, ground_y - 3.0, w * prog, 3.0), QColor("#14B8A6"))

            # Boost sprint speed lines & trailing particles
            char_y = ground_y - 28.0
            if self._boost_active:
                for i in range(4):
                    ly = char_y - 14.0 + i * 10.0
                    lx0 = runner_x - 26.0 - (i % 2) * 18.0
                    p.setPen(QPen(QColor(20, 184, 166, 175 - i * 30), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawLine(QPointF(lx0 - 38.0, ly), QPointF(lx0, ly))
            for dx, dy, life in self._trail_dots:
                alpha_i = max(0, min(220, int(200 * life)))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(45, 212, 191, alpha_i))
                r_dot = 3.0 + 3.0 * life
                p.drawEllipse(QPointF(runner_x - 12.0 + dx, char_y + dy), r_dot, r_dot)

            # Draw stylized articulated runner character
            self._draw_runner_character(p, runner_x, ground_y)

            # Overlays for Calibration or Signal Hold (positioned below responsive 1- or 2-row top_hud)
            overlay_top = float(self.top_hud.geometry().bottom()) + 8.0
            if self._cal_progress is not None:
                box_w = min(380.0, max(160.0, w - 20.0))
                box = QRectF((w - box_w) * 0.5, overlay_top, box_w, 54.0)
                p.setPen(QPen(QColor("#38BDF8"), 1.3))
                p.setBrush(QColor(15, 23, 42, 222))
                p.drawRoundedRect(box, 10.0, 10.0)
                p.setPen(QColor("#F8FAFC"))
                p.setFont(ui_font(10 if box_w < 330.0 else 11, QFont.Weight.Bold))
                p.drawText(
                    QRectF(box.left() + 10.0, box.top() + 6.0, box.width() - 20.0, 20.0),
                    Qt.AlignmentFlag.AlignCenter,
                    self._cal_prompt or "Calibrating Personal Alpha Range…",
                )
                bar_bg = QRectF(box.left() + 14.0, box.bottom() - 18.0, box.width() - 28.0, 8.0)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#334155"))
                p.drawRoundedRect(bar_bg, 4.0, 4.0)
                p.setBrush(QColor("#38BDF8"))
                p.drawRoundedRect(
                    QRectF(bar_bg.left(), bar_bg.top(), bar_bg.width() * max(0.0, min(1.0, self._cal_progress)), 8.0),
                    4.0,
                    4.0,
                )
            elif not self._signal_ok and self._phase in ("warmup", "without_aid", "with_aid"):
                hold_w = min(350.0, max(160.0, w - 20.0))
                hold_box = QRectF((w - hold_w) * 0.5, overlay_top, hold_w, 42.0)
                p.setPen(QPen(QColor("#F87171"), 1.4))
                p.setBrush(QColor(69, 10, 10, 224))
                p.drawRoundedRect(hold_box, 10.0, 10.0)
                p.setPen(QColor("#FEE2E2"))
                p.setFont(ui_font(10 if hold_w < 320.0 else 11, QFont.Weight.Bold))
                max_chars = 26 if hold_w < 320.0 else 44
                reason_short = self._pause_reason[:max_chars] if self._pause_reason else "Artifact / dropout"
                p.drawText(
                    hold_box.adjusted(8.0, 2.0, -8.0, -2.0),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    f"SIGNAL HOLD — Clock Paused ({reason_short})",
                )
        finally:
            p.end()

    def _draw_runner_character(self, p: QPainter, x: float, ground_y: float) -> None:
        lean = 8.0 if self._boost_active else (3.0 if self._speed_mps > 0.1 else 0.0)
        bob = abs(math.sin(self._stride_phase)) * (4.5 if self._boost_active else 2.5) if self._speed_mps > 0.1 else 0.0
        hip_x = x
        hip_y = ground_y - 22.0 - bob
        shoulder_x = hip_x + lean
        shoulder_y = hip_y - 18.0
        head_x = shoulder_x + lean * 0.35
        head_y = shoulder_y - 11.0

        if self._boost_active:
            halo = QRadialGradient(QPointF(shoulder_x, hip_y - 8.0), 34.0)
            halo.setColorAt(0.0, QColor(45, 212, 191, 120))
            halo.setColorAt(1.0, QColor(45, 212, 191, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(halo))
            p.drawEllipse(QPointF(shoulder_x, hip_y - 8.0), 34.0, 34.0)

        body_col = QColor("#14B8A6") if self._boost_active else (QColor("#0284C7") if self._light else QColor("#38BDF8"))
        limb_pen = QPen(body_col, 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        back_pen = QPen(body_col.darker(130), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)

        swing = math.sin(self._stride_phase) * (15.0 if self._boost_active else 10.0) if self._speed_mps > 0.1 else 3.0

        # Back leg & back arm
        p.setPen(back_pen)
        p.drawLine(QPointF(hip_x, hip_y), QPointF(hip_x - swing, ground_y - 2.0))
        p.drawLine(QPointF(shoulder_x, shoulder_y), QPointF(shoulder_x + swing * 0.8, shoulder_y + 12.0))

        # Torso
        p.setPen(QPen(body_col, 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(hip_x, hip_y), QPointF(shoulder_x, shoulder_y))

        # Front leg & front arm
        p.setPen(limb_pen)
        p.drawLine(QPointF(hip_x, hip_y), QPointF(hip_x + swing, ground_y - 2.0))
        p.drawLine(QPointF(shoulder_x, shoulder_y), QPointF(shoulder_x - swing * 0.8, shoulder_y + 12.0))

        # Head + EEG headband accent
        p.setPen(QPen(QColor("#0F172A") if self._light else QColor("#F8FAFC"), 1.6))
        p.setBrush(body_col)
        p.drawEllipse(QPointF(head_x, head_y), 7.5, 7.5)
        p.setPen(QPen(QColor("#F59E0B"), 2.2))
        p.drawLine(QPointF(head_x - 7.0, head_y - 2.0), QPointF(head_x + 7.5, head_y - 2.0))

        if self._boost_active:
            p.setFont(ui_font(11, QFont.Weight.Bold))
            p.setPen(QColor("#0F766E") if self._light else QColor("#5EEAD4"))
            p.drawText(QRectF(head_x - 30.0, head_y - 28.0, 72.0, 18.0), Qt.AlignmentFlag.AlignCenter, "BOOST!")


# ---------------------------------------------------------------------------
# 3. STFT Alpha Pulse-Train Spectrogram (`2–25 Hz` + `8–12 Hz` + Boost Ribbon)
# ---------------------------------------------------------------------------


class PulseSpectrogramWidget(QWidget):
    """Real-time & full-trial `2–25 Hz` STFT spectrogram highlighting `8–12 Hz` alpha pulse trains."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._light: bool = False
        self._snapshot: Optional[SpectrogramSnapshot] = None
        self._masked: bool = False
        self._mask_message: str = "Live spectrogram masked during Without-Aid run — full 60 s pulse train reveals at finish."

    @property
    def is_masked(self) -> bool:
        return self._masked

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.update()

    def set_spectrogram(
        self,
        snapshot: Optional[SpectrogramSnapshot],
        *,
        masked: bool = False,
        mask_message: Optional[str] = None,
    ) -> None:
        self._snapshot = snapshot
        self._masked = bool(masked)
        if mask_message:
            self._mask_message = str(mask_message)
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
            p.drawRoundedRect(QRectF(1.0, 1.0, max(10.0, w - 2.0), max(10.0, h - 2.0)), 14.0, 14.0)

            snap = self._snapshot
            title_suffix = f"  ({snap.label})" if (snap is not None and snap.label) else ""
            p.setFont(ui_font(12, QFont.Weight.DemiBold))
            p.setPen(ink)
            p.drawText(
                QRectF(12.0, 6.0, w - 24.0, 20.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"Alpha Pulse-Train Spectrogram · 8–12 Hz{title_suffix}",
            )

            left_pad = 42.0
            right_pad = 14.0
            top_ribbon_y = 28.0
            ribbon_h = 13.0
            plot_top = top_ribbon_y + ribbon_h + 4.0
            bot_pad = 22.0
            plot_w = max(40.0, w - left_pad - right_pad)
            plot_h = max(40.0, h - plot_top - bot_pad)
            plot_rect = QRectF(left_pad, plot_top, plot_w, plot_h)

            if self._masked:
                p.setPen(QPen(QColor("#64748B"), 1.2, Qt.PenStyle.DashLine))
                p.setBrush(QColor("#E2E8F0") if self._light else QColor("#0F172A"))
                p.drawRoundedRect(QRectF(14.0, 30.0, max(40.0, w - 28.0), max(40.0, h - 42.0)), 10.0, 10.0)
                p.setPen(sec)
                p.setFont(ui_font(11, QFont.Weight.Medium))
                p.drawText(
                    QRectF(24.0, 34.0, max(40.0, w - 48.0), max(32.0, h - 50.0)),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    self._mask_message,
                )
                return

            # Boost Pulse Ribbon directly aligned over the spectrogram time axis
            ribbon_rect = QRectF(left_pad, top_ribbon_y, plot_w, ribbon_h)
            p.fillRect(ribbon_rect, QColor("#E2E8F0") if self._light else QColor("#0F172A"))
            p.setFont(mono_font(9, QFont.Weight.Bold))
            p.setPen(sec)
            p.drawText(QRectF(4.0, top_ribbon_y, left_pad - 6.0, ribbon_h), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "BOOST")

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
                        p.fillRect(QRectF(bx, top_ribbon_y + 1.5, bw, ribbon_h - 3.0), QColor("#14B8A6"))

            # Render STFT dB heatmap image
            p.fillRect(plot_rect, QColor("#0B1120"))
            if snap is not None and snap.psd_db.ndim == 2 and snap.psd_db.shape[0] > 0 and snap.psd_db.shape[1] > 0:
                db_mat = snap.psd_db  # (T, F)
                # Anchor auto-contrast to the 6–22 Hz rhythm band so 2–5 Hz sub-delta drift cannot wash out 8–12 Hz bursts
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

                # Map each column onto horizontal pixel grid aligned to `[t_min, t_max]`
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

                # Fill contiguous column spans so 10 Hz hops cover the time axis without pinholes
                half_w = max(1, int(math.ceil(0.5 * n_cols / max(10.0, t_span * 10.0))))
                for ti in range(len(col_x)):
                    if not valid_t[ti]:
                        continue
                    cx_i = int(col_x[ti])
                    c0 = max(0, cx_i - half_w)
                    c1 = min(n_cols, cx_i + half_w + 1)
                    # Flip frequency axis so 25 Hz is at top and 2 Hz is at bottom
                    rgb_col = _JET_LUT_256[lut_idx[ti, ::-1]]  # (F, 3)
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
                p.setFont(ui_font(11))
                p.drawText(plot_rect, Qt.AlignmentFlag.AlignCenter, "Collecting 1.0 s posterior EEG window for STFT…")

            # Horizontal 8–12 Hz Alpha Band dashed guide lines
            f_span = SPEC_FMAX_HZ - SPEC_FMIN_HZ
            for f_guide in (ALPHA_FMIN_HZ, ALPHA_FMAX_HZ):
                uf = (SPEC_FMAX_HZ - f_guide) / f_span
                gy = plot_top + uf * plot_h
                p.setPen(QPen(QColor(255, 255, 255, 205), 1.2, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(left_pad, gy), QPointF(left_pad + plot_w, gy))

            p.setPen(QPen(border_col, 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(plot_rect)

            # Frequency axis ticks (25, 12, 8, 2 Hz)
            p.setFont(mono_font(9))
            p.setPen(sec)
            for f_lbl in (25.0, 12.0, 8.0, 2.0):
                uf = (SPEC_FMAX_HZ - f_lbl) / f_span
                gy = plot_top + uf * plot_h
                p.drawText(
                    QRectF(2.0, gy - 7.0, left_pad - 5.0, 14.0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{int(f_lbl)}Hz",
                )

            # Time axis labels
            t_mid = 0.5 * (t_min + t_max)
            for frac, tv, align in (
                (0.0, t_min, Qt.AlignmentFlag.AlignLeft),
                (0.5, t_mid, Qt.AlignmentFlag.AlignCenter),
                (1.0, t_max, Qt.AlignmentFlag.AlignRight),
            ):
                tx = left_pad + frac * plot_w
                p.drawText(
                    QRectF(tx - 32.0 if frac > 0 else tx, plot_rect.bottom() + 3.0, 64.0, 15.0),
                    align | Qt.AlignmentFlag.AlignVCenter,
                    f"{tv:+.0f}s" if t_min < 0 else f"{tv:.0f}s",
                )
        finally:
            p.end()


# ---------------------------------------------------------------------------
# 4. Multi-Participant Paired Distance Comparison Chart
# ---------------------------------------------------------------------------


class PairedComparisonChartWidget(QWidget):
    """Paired bar chart comparing every participant's 1-minute `Without Aid` vs. `With Aid` distance."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(124)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._light: bool = False
        self._records: tuple[ParticipantRecord, ...] = ()
        self._stats: Optional[GroupComparisonStats] = None

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.update()

    def set_comparison_data(
        self,
        records: tuple[ParticipantRecord, ...],
        stats: GroupComparisonStats,
    ) -> None:
        self._records = records
        self._stats = stats
        self.update()

    def paintEvent(self, _event: Any) -> None:
        tokens = material_tokens(self._light)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = float(self.width()), float(self.height())
            ink = QColor(tokens.get("label", "#0F172A" if self._light else "#F8FAFC"))
            sec = QColor(tokens.get("secondary", "#475569" if self._light else "#94A3B8"))
            track = QColor(tokens.get("hairline", "#E2E8F0" if self._light else "#334155"))
            wo_col = QColor("#64748B")
            wi_col = QColor("#0D9488")

            active_rows = [r for r in self._records if r.without_aid is not None or r.with_aid is not None]
            if not active_rows:
                p.setPen(sec)
                p.setFont(ui_font(11))
                p.drawText(
                    self.rect(),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    "Complete 1-min Without-Aid & With-Aid runs to compare participants here.",
                )
                return

            # Legend row
            p.setFont(ui_font(10, QFont.Weight.DemiBold))
            p.fillRect(QRectF(6.0, 4.0, 10.0, 10.0), wo_col)
            p.setPen(sec)
            p.drawText(QRectF(20.0, 1.0, 88.0, 16.0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "Without Aid")
            p.fillRect(QRectF(108.0, 4.0, 10.0, 10.0), wi_col)
            p.drawText(QRectF(122.0, 1.0, 80.0, 16.0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "With Aid")

            vals = []
            for r in active_rows:
                if r.without_aid is not None:
                    vals.append(r.without_aid.distance_m)
                if r.with_aid is not None:
                    vals.append(r.with_aid.distance_m)
            max_m = max([200.0, *vals]) * 1.12

            top_y = 22.0
            avail_h = max(40.0, h - top_y - 6.0)
            shown = active_rows[-5:]  # Show up to 5 latest participants cleanly
            row_h = min(26.0, avail_h / max(1, len(shown)))
            lbl_w = 42.0
            delta_w = 64.0
            bar_w_max = max(40.0, w - lbl_w - delta_w - 12.0)

            for idx, rec in enumerate(shown):
                y0 = top_y + idx * row_h
                p.setFont(mono_font(10, QFont.Weight.Bold))
                p.setPen(ink)
                p.drawText(QRectF(2.0, y0, lbl_w - 4.0, row_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, rec.participant_id[:5])

                bh = max(5.0, min(8.0, (row_h - 6.0) * 0.48))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(track)
                p.drawRoundedRect(QRectF(lbl_w, y0 + 2.0, bar_w_max, bh), 3.0, 3.0)
                p.drawRoundedRect(QRectF(lbl_w, y0 + 3.0 + bh, bar_w_max, bh), 3.0, 3.0)

                if rec.without_aid is not None:
                    fw = max(4.0, bar_w_max * min(1.0, rec.without_aid.distance_m / max_m))
                    p.setBrush(wo_col)
                    p.drawRoundedRect(QRectF(lbl_w, y0 + 2.0, fw, bh), 3.0, 3.0)
                if rec.with_aid is not None:
                    fw = max(4.0, bar_w_max * min(1.0, rec.with_aid.distance_m / max_m))
                    p.setBrush(wi_col)
                    p.drawRoundedRect(QRectF(lbl_w, y0 + 3.0 + bh, fw, bh), 3.0, 3.0)

                p.setFont(mono_font(9, QFont.Weight.DemiBold))
                if rec.delta_distance_m is not None:
                    dm = rec.delta_distance_m
                    p.setPen(QColor("#0D9488") if dm > 0.0 else (QColor("#EF4444") if dm < 0.0 else sec))
                    d_txt = f"{dm:+.1f}m"
                elif rec.without_aid is not None:
                    p.setPen(sec)
                    d_txt = f"{rec.without_aid.distance_m:.0f}m/—"
                else:
                    p.setPen(sec)
                    d_txt = f"—/{rec.with_aid.distance_m:.0f}m" if rec.with_aid is not None else "—"
                p.drawText(
                    QRectF(lbl_w + bar_w_max + 4.0, y0, delta_w, row_h),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                    d_txt,
                )
        finally:
            p.end()


__all__ = [
    "ConcentricRingWidget",
    "PairedComparisonChartWidget",
    "PulseSpectrogramWidget",
    "REPLAY_BADGE_TEXT",
    "RunnerTrackWidget",
]
