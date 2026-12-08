"""60 fps QPainter Doodle Jump neurofeedback viewport with non-glass floating HUD."""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
from typing import Any, Optional

if __package__:
    from .hud_widgets import REPLAY_BADGE_TEXT, WORKSPACE_DIR, _CanvasHudOverlay
else:
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from hud_widgets import REPLAY_BADGE_TEXT, WORKSPACE_DIR, _CanvasHudOverlay  # type: ignore[no-redef]

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from eeg_typography import mono_font, ui_font

if __package__:
    from .engine import ALPHA_UPDRAFT_THRESHOLD, PLAYER_HEIGHT, PLAYER_WIDTH, WORLD_HEIGHT, WORLD_WIDTH
    from .protocol import R_IN, R_OUT, classify_ring_zone
else:
    from engine import ALPHA_UPDRAFT_THRESHOLD, PLAYER_HEIGHT, PLAYER_WIDTH, WORLD_HEIGHT, WORLD_WIDTH  # type: ignore[no-redef]
    from protocol import R_IN, R_OUT, classify_ring_zone  # type: ignore[no-redef]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return int(f) if math.isfinite(f) else default


def _no_cmd_mods(event: Any) -> bool:
    return (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier) == Qt.KeyboardModifier.NoModifier


class DoodleJumpCanvas(QWidget):
    """60 fps QPainter Doodle Jump neurofeedback viewport with floating zero-blur HUD."""

    startOrRestartRequested = Signal()
    pauseToggleRequested = Signal()
    foldPanelsRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 310)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

        self._light: bool = False
        self._snapshot: dict[str, Any] = {
            "state": "idle",
            "score": 0,
            "best_score": 0,
            "player_x": WORLD_WIDTH * 0.5,
            "player_y": 40.0,
            "player_vx": 0.0,
            "player_vy": 0.0,
            "facing": 0,
            "camera_y": 0.0,
            "world_width": WORLD_WIDTH,
            "world_height": WORLD_HEIGHT,
            "boost_u": 0.0,
            "aura_level": 0.0,
            "signal_ok": True,
            "pause_reason": "",
            "trial_mode": "free",
            "aid_visible": True,
            "button_label": "",
            "participant_id": "P1",
            "condition_attempt": 0,
            "trial_remaining_s": 60.0,
            "trial_target_s": 60.0,
            "ring_radius_norm": 0.22,
            "ring_zone": "under",
            "ring_in_uv2": 11.3,
            "ring_out_uv2": 25.0,
            "platforms": [[1, 158.0, 40.0, 104.0, "normal"]],
        }
        self._concentric_ring_rect: QRectF = QRectF()
        self._play_rect: QRectF = QRectF()
        self._replay_mode: bool = False
        self._render_mode: bool = False
        self._calibrating_progress: Optional[float] = None
        self._calibrating_remaining_s: float = 0.0
        self._calibrating_detail: str = ""
        self._pressed_left: bool = False
        self._pressed_right: bool = False
        self._anim_phase: float = 0.0

        # Purely visual boost particles (never touch deterministic engine physics)
        self._particles: list[list[float]] = []
        self._vis_rng = random.Random(42)
        self._stars: list[tuple[float, float, float]] = [
            (self._vis_rng.random(), self._vis_rng.random(), self._vis_rng.uniform(0.8, 2.2))
            for _ in range(42)
        ]

        # Floating translucent QFrame top HUD overlay (NOT GlassSurface, so Cocoa
        # behind-window clearing never punches a hole through the opaque 60 fps canvas)
        self.top_hud = _CanvasHudOverlay(self, radius=14)
        self.top_hud.setStyleSheet(
            "QFrame#nfCanvasHud QLabel { background: transparent; border: none; color: #F8FAFC; } "
            'QFrame#nfCanvasHud QLabel[role="secondary"] { color: #CBD5E1; }'
        )
        self._hud_root = QVBoxLayout(self.top_hud)
        self._hud_root.setContentsMargins(12, 6, 12, 6)
        self._hud_root.setSpacing(4)

        self._hud_row1 = QHBoxLayout()
        self._hud_row1.setContentsMargins(0, 0, 0, 0)
        self._hud_row1.setSpacing(10)

        score_col = QVBoxLayout()
        score_col.setContentsMargins(0, 0, 0, 0)
        score_col.setSpacing(0)
        self.score_label = QLabel("0 m")
        self.score_label.setFont(mono_font(20, QFont.Weight.Bold))
        score_col.addWidget(self.score_label)
        self.best_label = QLabel("BEST 0 m")
        self.best_label.setProperty("role", "secondary")
        self.best_label.setFont(mono_font(11))
        score_col.addWidget(self.best_label)
        self._hud_row1.addLayout(score_col)
        self._hud_row1.addStretch(1)

        self._hud_row2 = QHBoxLayout()
        self._hud_row2.setContentsMargins(0, 0, 0, 0)
        self._hud_row2.setSpacing(8)
        self._hud_row2_widget = QWidget(self.top_hud)
        self._hud_row2_widget.setLayout(self._hud_row2)
        self._hud_row2_widget.hide()

        self.trial_badge = QLabel("")
        self.trial_badge.setObjectName("nfTrialBadge")
        self.trial_badge.setFont(ui_font(11, QFont.Weight.Bold))
        self.trial_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.trial_badge.hide()
        self._hud_row1.addWidget(self.trial_badge)

        self.boost_label = QLabel("ALPHA BOOST 0%")
        self.boost_label.setFont(mono_font(12, QFont.Weight.DemiBold))
        self.boost_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self._hud_row1.addWidget(self.boost_label)

        self.replay_badge = QLabel(REPLAY_BADGE_TEXT)
        self.replay_badge.setObjectName("nfReplayBadge")
        self.replay_badge.setFont(ui_font(11, QFont.Weight.Bold))
        self.replay_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.replay_badge.hide()
        self._hud_row1.addWidget(self.replay_badge)

        self._side_panels_folded: bool = False
        self.fold_panels_button = QPushButton("Panels ▸")
        self.fold_panels_button.setObjectName("nfHudFoldBtn")
        self.fold_panels_button.setFont(ui_font(11, QFont.Weight.DemiBold))
        self.fold_panels_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.fold_panels_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fold_panels_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.fold_panels_button.setToolTip("Fold side columns to maximize game view")
        self.fold_panels_button.clicked.connect(self._on_fold_button_clicked)
        self._hud_row1.addWidget(self.fold_panels_button)

        self._hud_root.addLayout(self._hud_row1)
        self._hud_root.addWidget(self._hud_row2_widget)
        self._hud_wrapped: bool = False
        self._hud_height: int = 54

        self._position_hud()

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.top_hud.set_light(light)
        self.update()

    def _on_fold_button_clicked(self, _checked: bool = False) -> None:
        self.foldPanelsRequested.emit()
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    @property
    def side_panels_folded(self) -> bool:
        return self._side_panels_folded

    @property
    def concentric_ring_rect(self) -> QRectF:
        return QRectF(self._concentric_ring_rect)

    @property
    def play_rect(self) -> QRectF:
        return QRectF(self._play_rect)

    @property
    def aid_visible(self) -> bool:
        return bool(self._snapshot.get("aid_visible", True))

    def set_side_panels_folded(self, folded: bool) -> None:
        self._side_panels_folded = bool(folded)
        if self._side_panels_folded:
            self.fold_panels_button.setText("◂ Panels")
            self.fold_panels_button.setToolTip("Show Doodle & inspector side columns")
        else:
            self.fold_panels_button.setText("Panels ▸")
            self.fold_panels_button.setToolTip("Fold side columns to maximize game view")
        self._position_hud()
        self.update()

    @property
    def key_steer(self) -> float:
        return (-1.0 if self._pressed_left else 0.0) + (1.0 if self._pressed_right else 0.0)

    def set_replay_mode(
        self,
        enabled: bool,
        *,
        render_mode: bool = False,
        badge_text: Optional[str] = None,
    ) -> None:
        self._replay_mode = bool(enabled)
        self._render_mode = bool(render_mode)
        if badge_text:
            self.replay_badge.setText(str(badge_text))
        elif not enabled:
            self.replay_badge.setText(REPLAY_BADGE_TEXT)
        self.replay_badge.setVisible(self._replay_mode)
        self._position_hud()
        self.update()

    def reset_visual_effects(self) -> None:
        self._particles.clear()
        self._vis_rng = random.Random(42)
        self._anim_phase = 0.0

    def set_snapshot(
        self,
        snapshot: dict[str, Any],
        *,
        calibrating_progress: Optional[float] = None,
        calibrating_remaining_s: float = 0.0,
        calibrating_detail: str = "",
        dt_s: float = 1.0 / 60.0,
    ) -> None:
        dt_safe = max(0.0, _safe_float(dt_s, 1.0 / 60.0))
        self._snapshot = snapshot
        self._calibrating_progress = calibrating_progress
        self._calibrating_remaining_s = max(0.0, _safe_float(calibrating_remaining_s, 0.0))
        self._calibrating_detail = str(calibrating_detail or "")
        self._anim_phase = (self._anim_phase + dt_safe * 4.5) % (2.0 * math.pi)

        score = _safe_int(snapshot.get("score"), 0)
        best = _safe_int(snapshot.get("best_score"), 0)
        boost_u = max(0.0, min(1.0, _safe_float(snapshot.get("boost_u"), 0.0)))
        self.score_label.setText(f"{score:,} m")
        self.best_label.setText(f"BEST {best:,} m")
        self.boost_label.setText(f"ALPHA BOOST {boost_u * 100.0:3.0f}%")

        trial_mode = str(snapshot.get("trial_mode") or "free")
        state = str(snapshot.get("state", "idle"))
        if trial_mode in ("without_aid", "with_aid"):
            pid = str(snapshot.get("participant_id") or "P1")[:10]
            btn_lbl = str(
                snapshot.get("button_label")
                or ("Without Aid" if trial_mode == "without_aid" else "With Aid")
            )
            attempt = max(1, _safe_int(snapshot.get("condition_attempt"), 1))
            rem_s = max(0.0, _safe_float(snapshot.get("trial_remaining_s"), 0.0))
            if state == "trial_complete":
                badge_txt = f"{pid} · {btn_lbl} #{attempt} · DONE"
                bg_hex = "#065F46"
            elif trial_mode == "without_aid":
                badge_txt = f"{pid} · {btn_lbl} #{attempt} · {rem_s:4.1f}s"
                bg_hex = "#334155"
            else:
                badge_txt = f"{pid} · {btn_lbl} #{attempt} · {rem_s:4.1f}s"
                bg_hex = "#065F46"
            self.trial_badge.setText(badge_txt)
            self.trial_badge.setStyleSheet(
                f"QLabel#nfTrialBadge {{ background: {bg_hex}; color: #F8FAFC; "
                "border-radius: 9px; padding: 3px 9px; font-weight: 700; }"
            )
            self.trial_badge.show()
        else:
            self.trial_badge.hide()

        self._position_hud()
        if state == "playing" and boost_u > 0.15:
            spawn_count = 1 if boost_u < 0.6 else 2
            px = _safe_float(snapshot.get("player_x"), WORLD_WIDTH * 0.5)
            py = _safe_float(snapshot.get("player_y"), 40.0)
            for _ in range(spawn_count):
                if len(self._particles) < 40:
                    self._particles.append(
                        [
                            px + self._vis_rng.uniform(-16.0, 16.0),
                            py + self._vis_rng.uniform(0.0, 20.0),
                            self._vis_rng.uniform(-18.0, 18.0),
                            self._vis_rng.uniform(25.0, 75.0) * (0.5 + boost_u),
                            1.0,
                        ]
                    )
        kept: list[list[float]] = []
        for p in self._particles:
            p[0] += p[2] * dt_safe
            p[1] += p[3] * dt_safe
            p[4] -= dt_safe * 1.9
            if p[4] > 0.0:
                kept.append(p)
        self._particles = kept
        self.update()

    def _position_hud(self) -> None:
        margin = 10
        hud_w = max(120, self.width() - 2 * margin)
        fm_score = QFontMetrics(self.score_label.font())
        fm_best = QFontMetrics(self.best_label.font())
        fm_boost = QFontMetrics(self.boost_label.font())
        fm_trial = QFontMetrics(self.trial_badge.font())
        fm_replay = QFontMetrics(self.replay_badge.font())
        fm_fold = QFontMetrics(self.fold_panels_button.font())

        score_w = max(
            fm_score.horizontalAdvance(self.score_label.text()),
            fm_best.horizontalAdvance(self.best_label.text()),
            fm_score.horizontalAdvance("0 m"),
        ) + 8
        boost_w = max(
            fm_boost.horizontalAdvance(self.boost_label.text()),
            fm_boost.horizontalAdvance("ALPHA BOOST 100%"),
        ) + 6
        trial_vis = not self.trial_badge.isHidden()
        trial_w = (fm_trial.horizontalAdvance(self.trial_badge.text()) + 22) if trial_vis else 0
        replay_w = (fm_replay.horizontalAdvance(self.replay_badge.text()) + 26) if self._replay_mode else 0
        fold_w = max(
            fm_fold.horizontalAdvance(self.fold_panels_button.text()),
            fm_fold.horizontalAdvance("Panels ▸"),
            fm_fold.horizontalAdvance("◂ Panels"),
        ) + 22

        self.score_label.setMinimumWidth(score_w)
        self.best_label.setMinimumWidth(score_w)
        self.boost_label.setMinimumWidth(boost_w)
        self.fold_panels_button.setMinimumWidth(fold_w)
        if trial_vis:
            self.trial_badge.setMinimumWidth(trial_w)
        if self._replay_mode:
            self.replay_badge.setMinimumWidth(replay_w)

        inner_w = max(80, hud_w - 24)
        single_row_w = (
            score_w
            + 10
            + boost_w
            + 10
            + fold_w
            + ((10 + trial_w) if trial_vis else 0)
            + ((10 + replay_w) if self._replay_mode else 0)
        )
        win = self.window()
        win_w = win.width() if win is not None else self.width()
        should_wrap = (single_row_w > inner_w) or (self._replay_mode and win_w <= 980)

        if should_wrap != self._hud_wrapped:
            self._hud_wrapped = should_wrap
            for w in (self.trial_badge, self.boost_label, self.replay_badge, self.fold_panels_button):
                self._hud_row1.removeWidget(w)
                self._hud_row2.removeWidget(w)
            while self._hud_row2.count():
                item = self._hud_row2.takeAt(0)
                if item.widget() is not None:
                    item.widget().setParent(self.top_hud)
            if should_wrap:
                self.fold_panels_button.setParent(self.top_hud)
                self._hud_row1.addWidget(self.fold_panels_button)
                self.trial_badge.setParent(self._hud_row2_widget)
                self.boost_label.setParent(self._hud_row2_widget)
                self.replay_badge.setParent(self._hud_row2_widget)
                self._hud_row2.addWidget(self.trial_badge)
                self._hud_row2.addWidget(self.boost_label)
                self._hud_row2.addStretch(1)
                self._hud_row2.addWidget(self.replay_badge)
                self._hud_row2_widget.show()
            else:
                self._hud_row2_widget.hide()
                self.trial_badge.setParent(self.top_hud)
                self.boost_label.setParent(self.top_hud)
                self.replay_badge.setParent(self.top_hud)
                self.fold_panels_button.setParent(self.top_hud)
                self._hud_row1.addWidget(self.trial_badge)
                self._hud_row1.addWidget(self.boost_label)
                self._hud_row1.addWidget(self.replay_badge)
                self._hud_row1.addWidget(self.fold_panels_button)
            self.trial_badge.setVisible(trial_vis)
            self.replay_badge.setVisible(self._replay_mode)

        row1_h = max(42, fm_score.height() + fm_best.height() + 2)
        if self._hud_wrapped:
            row2_h = max(fm_boost.height(), fm_replay.height() + 8 if self._replay_mode else 0) + 4
            hud_h = row1_h + row2_h + 18
        else:
            hud_h = max(54, row1_h + 12)
        self._hud_height = hud_h
        self.top_hud.setGeometry(margin, margin, hud_w, hud_h)
        self._hud_root.activate()
        if self._hud_wrapped:
            self._hud_row2.activate()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._position_hud()

    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.Type.ShortcutOverride and self.isVisible() and _no_cmd_mods(e):
            key = e.key()  # type: ignore[attr-defined]
            if key in (
                Qt.Key.Key_Space,
                Qt.Key.Key_Left,
                Qt.Key.Key_Right,
                Qt.Key.Key_A,
                Qt.Key.Key_D,
                Qt.Key.Key_P,
            ):
                e.accept()
                return True
        return super().event(e)

    def keyPressEvent(self, event: Any) -> None:
        if not _no_cmd_mods(event):
            super().keyPressEvent(event)
            return
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_A):
            self._pressed_left = True
            event.accept()
            return
        if key in (Qt.Key.Key_Right, Qt.Key.Key_D):
            self._pressed_right = True
            event.accept()
            return
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.startOrRestartRequested.emit()
            event.accept()
            return
        if key == Qt.Key.Key_P and not event.isAutoRepeat():
            self.pauseToggleRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: Any) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_A):
            self._pressed_left = False
            event.accept()
            return
        if key in (Qt.Key.Key_Right, Qt.Key.Key_D):
            self._pressed_right = False
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event: Any) -> None:
        self._pressed_left = False
        self._pressed_right = False
        super().focusOutEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        super().mousePressEvent(event)

    def paintEvent(self, event: Any) -> None:  # noqa: ARG002
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
        )

        vw = float(self.width())
        vh = float(self.height())
        if vw <= 4 or vh <= 4:
            return

        sky = QLinearGradient(0.0, 0.0, 0.0, vh)
        sky.setColorAt(0.0, QColor("#081326"))
        sky.setColorAt(0.55, QColor("#102442"))
        sky.setColorAt(1.0, QColor("#193961"))
        painter.fillRect(QRectF(0.0, 0.0, vw, vh), sky)

        snap = self._snapshot
        raw_w = _safe_float(snap.get("world_width"), WORLD_WIDTH)
        raw_h = _safe_float(snap.get("world_height"), WORLD_HEIGHT)
        world_w = raw_w if raw_w > 1.0 else WORLD_WIDTH
        world_h = raw_h if raw_h > 1.0 else WORLD_HEIGHT
        cam_y = _safe_float(snap.get("camera_y"), 0.0)

        top_pad = float(self._hud_height + 16)
        bot_pad = 12.0
        avail_w = max(80.0, vw - 24.0)
        avail_h = max(120.0, vh - top_pad - bot_pad)

        # Bottom-right Target Alpha Bandpower ring geometry (flush right & bottom edges)
        ring_in_uv2 = max(0.1, _safe_float(snap.get("ring_in_uv2"), 11.3))
        ring_out_uv2 = max(ring_in_uv2 * 1.1, _safe_float(snap.get("ring_out_uv2"), 25.0))
        hdr_req_w = float(
            QFontMetrics(ui_font(10, QFont.Weight.Bold)).horizontalAdvance("Target Alpha Bandpower")
        )
        foot_req_w = float(
            QFontMetrics(mono_font(9, QFont.Weight.DemiBold)).horizontalAdvance(
                f"IN TARGET · BOOST [{ring_in_uv2:.1f}–{ring_out_uv2:.1f}]"
            )
        )
        req_w = max(hdr_req_w, foot_req_w) + 16.0
        min_side = max(188.0, req_w)
        if vw >= 480.0:
            ring_side = max(min_side, min(232.0, min(vw * 0.30, avail_h * 0.52)))
        elif vw < 330.0:
            ring_side = max(112.0, vw * 0.36)
        else:
            ring_side = max(124.0, min(vw * 0.38, max(164.0, avail_h * 0.44)))
        ring_w = min(vw, ring_side)
        ring_h = min(max(148.0, avail_h), ring_side + 28.0)
        ring_left = max(0.0, vw - ring_w)
        ring_top = max(top_pad, vh - ring_h)
        if ring_top + ring_h > vh:
            ring_top = max(0.0, vh - ring_h)
        ring_rect = QRectF(ring_left, ring_top, vw - ring_left, vh - ring_top)
        self._concentric_ring_rect = ring_rect

        # Center Doodle Jump climbing lane cleanly, shifting gently left on narrow viewports
        # so the right-bottom Target Alpha Bandpower ring never overlaps the playfield.
        lane_max_w = avail_w
        if (ring_rect.left() - 22.0) >= 150.0:
            # Prefer full height scale when centered fits, otherwise fit comfortably beside ring
            ideal_play_w = world_w * (avail_h / world_h)
            if (vw - ideal_play_w) * 0.5 + ideal_play_w > ring_rect.left() - 10.0:
                lane_max_w = max(150.0, min(avail_w, ring_rect.left() - 22.0))
        scale = min(lane_max_w / world_w, avail_h / world_h)
        play_w = world_w * scale
        play_h = world_h * scale
        centered_ox = (vw - play_w) * 0.5
        if centered_ox + play_w > ring_rect.left() - 10.0 and (ring_rect.left() - 22.0) >= 150.0:
            ox = max(12.0, ring_rect.left() - 10.0 - play_w)
        else:
            ox = centered_ox
        oy = top_pad + (avail_h - play_h) * 0.5
        play_rect = QRectF(ox, oy, play_w, play_h)
        self._play_rect = play_rect

        clip = QPainterPath()
        clip.addRoundedRect(play_rect, 14.0, 14.0)
        painter.save()
        painter.setClipPath(clip)

        world_bg = QLinearGradient(ox, oy, ox, oy + play_h)
        world_bg.setColorAt(0.0, QColor("#0B1830"))
        world_bg.setColorAt(0.6, QColor("#12294A"))
        world_bg.setColorAt(1.0, QColor("#1A3A63"))
        painter.fillRect(play_rect, world_bg)

        painter.setPen(Qt.PenStyle.NoPen)
        for sx, sy, sr in self._stars:
            px = ox + sx * play_w
            py = oy + ((sy * play_h + cam_y * 0.12 * scale) % play_h)
            painter.setBrush(QColor(226, 238, 255, int(70 + 80 * (sr / 2.2))))
            painter.drawEllipse(QPointF(px, py), sr * 0.8, sr * 0.8)

        first_mark = int(math.floor(cam_y / 100.0)) * 100
        grid_pen = QPen(QColor(148, 163, 184, 36), 1.0, Qt.PenStyle.DashLine)
        painter.setFont(mono_font(10))
        for alt in range(max(100, first_mark), int(cam_y + world_h) + 100, 100):
            sy = oy + (world_h - (alt - cam_y)) * scale
            if oy <= sy <= oy + play_h:
                painter.setPen(grid_pen)
                painter.drawLine(QPointF(ox, sy), QPointF(ox + play_w, sy))
                painter.setPen(QColor(148, 163, 184, 110))
                painter.drawText(QPointF(ox + 8.0, sy - 3.0), f"{alt} m")

        def to_screen(wx: float, wy: float) -> tuple[float, float]:
            return ox + wx * scale, oy + (world_h - (wy - cam_y)) * scale

        plat_h = 11.0 * scale
        platforms_raw = snap.get("platforms")
        for p in (platforms_raw if isinstance(platforms_raw, (list, tuple)) else ()):
            if not isinstance(p, (list, tuple)) or len(p) < 5:
                continue
            px_w = _safe_float(p[1], math.nan)
            py_w = _safe_float(p[2], math.nan)
            pw_w = _safe_float(p[3], math.nan)
            if not (math.isfinite(px_w) and math.isfinite(py_w) and math.isfinite(pw_w)):
                continue
            pw_w = max(1.0, pw_w)
            kind = str(p[4])
            sx, sy = to_screen(px_w, py_w)
            sw = pw_w * scale
            if sy < oy - 24.0 or sy > oy + play_h + 24.0:
                continue

            rect = QRectF(sx, sy, sw, plat_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 75))
            painter.drawRoundedRect(rect.translated(0.0, 2.5), plat_h * 0.45, plat_h * 0.45)

            if kind == "moving":
                body_c, rim_c = QColor("#0EA5E9"), QColor("#BAE6FD")
            elif kind == "spring":
                body_c, rim_c = QColor("#10B981"), QColor("#FDE68A")
            else:
                body_c, rim_c = QColor("#10B981"), QColor("#A7F3D0")

            painter.setBrush(body_c)
            painter.setPen(QPen(rim_c, 1.2))
            painter.drawRoundedRect(rect, plat_h * 0.45, plat_h * 0.45)

            if kind == "spring":
                cx = sx + sw * 0.5
                coil_w = min(20.0 * scale, sw * 0.35)
                coil_h = 9.0 * scale
                coil_rect = QRectF(cx - coil_w * 0.5, sy - coil_h, coil_w, coil_h)
                painter.setPen(QPen(QColor("#F59E0B"), 2.0))
                painter.setBrush(QColor("#FDE68A"))
                painter.drawRoundedRect(coil_rect, 3.0, 3.0)

        boost_u = max(0.0, min(1.0, _safe_float(snap.get("boost_u"), 0.0)))
        aura = max(0.0, min(1.0, _safe_float(snap.get("aura_level"), boost_u)))
        painter.setPen(Qt.PenStyle.NoPen)
        for pt in self._particles:
            psx, psy = to_screen(pt[0], pt[1])
            alpha_byte = int(max(0, min(220, _safe_float(pt[4], 0.0) * 220.0)))
            color = QColor("#FFD166") if boost_u >= 0.55 else QColor("#00D4FF")
            color.setAlpha(alpha_byte)
            painter.setBrush(color)
            r = (2.5 + 2.5 * max(0.0, _safe_float(pt[4], 0.0))) * scale
            painter.drawEllipse(QPointF(psx, psy), r, r)

        player_x = _safe_float(snap.get("player_x"), world_w * 0.5)
        player_y = _safe_float(snap.get("player_y"), 40.0)
        player_vy = _safe_float(snap.get("player_vy"), 0.0)
        facing = max(-1, min(1, _safe_int(snap.get("facing"), 0)))

        cx, feet_y = to_screen(player_x, player_y)
        stretch = max(-0.14, min(0.18, player_vy / 3400.0))
        bw = PLAYER_WIDTH * scale * (1.0 - stretch * 0.45)
        bh = PLAYER_HEIGHT * scale * (1.0 + stretch * 0.75)
        body_cy = feet_y - bh * 0.5

        if aura > 0.05:
            pulse = 1.0 + 0.08 * math.sin(self._anim_phase)
            aura_r = max(bw, bh) * (0.72 + 0.48 * aura) * pulse
            grad = QRadialGradient(QPointF(cx, body_cy), aura_r)
            inner_col = QColor("#FFD166") if aura >= 0.45 else QColor("#00D4FF")
            inner_col.setAlpha(max(0, min(255, int(40 + 135 * aura))))
            mid_col = QColor("#00D4FF")
            mid_col.setAlpha(max(0, min(255, int(20 + 70 * aura))))
            outer_col = QColor(0, 212, 255, 0)
            grad.setColorAt(0.0, inner_col)
            grad.setColorAt(0.6, mid_col)
            grad.setColorAt(1.0, outer_col)
            painter.setBrush(QBrush(grad))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, body_cy), aura_r, aura_r)

            ring_pen = QPen(
                QColor(255, 209, 102, max(0, min(255, int(90 + 140 * aura)))),
                1.8 + 1.4 * aura,
            )
            painter.setPen(ring_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, body_cy), aura_r * 0.72, aura_r * 0.72)

        foot_w = bw * 0.28
        foot_h = max(3.5, bh * 0.14)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#059669"))
        painter.drawRoundedRect(
            QRectF(cx - bw * 0.34, feet_y - foot_h * 0.6, foot_w, foot_h), 2.5, 2.5
        )
        painter.drawRoundedRect(
            QRectF(cx + bw * 0.06, feet_y - foot_h * 0.6, foot_w, foot_h), 2.5, 2.5
        )

        body_rect = QRectF(cx - bw * 0.5, feet_y - bh, bw, bh * 0.92)
        body_grad = QLinearGradient(body_rect.topLeft(), body_rect.bottomLeft())
        body_grad.setColorAt(0.0, QColor("#6EE7B7"))
        body_grad.setColorAt(1.0, QColor("#10B981"))
        painter.setBrush(body_grad)
        painter.setPen(QPen(QColor("#ECFDF5"), 1.5))
        painter.drawRoundedRect(body_rect, bw * 0.36, bw * 0.36)

        eye_dx = facing * bw * 0.10
        eye_y = body_rect.top() + body_rect.height() * 0.36
        eye_r = max(2.6, bw * 0.11)
        pupil_r = max(1.4, eye_r * 0.52)
        for side in (-1.0, 1.0):
            ex = cx + side * bw * 0.19 + eye_dx
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawEllipse(QPointF(ex, eye_y), eye_r, eye_r)
            painter.setBrush(QColor("#0F172A"))
            painter.drawEllipse(QPointF(ex + facing * pupil_r * 0.4, eye_y), pupil_r, pupil_r)

        state = str(snap.get("state", "idle"))
        if self._calibrating_progress is not None:
            cal_sub = (
                self._calibrating_detail
                or "Sit still, fix gaze ahead, relax jaw & shoulders (first 2 s excluded)"
            )
            self._paint_center_banner(
                painter,
                play_rect,
                title=f"CALIBRATING BASELINE  ·  {self._calibrating_remaining_s:4.1f} s",
                subtitle=cal_sub,
                accent=QColor("#0A84FF"),
                progress=self._calibrating_progress,
            )
        elif state == "artifact_pause":
            reason = str(snap.get("pause_reason") or "EEG artifact or dropout detected")
            self._paint_center_banner(
                painter,
                play_rect,
                title="SIGNAL HOLD — PHYSICS PAUSED",
                subtitle=f"{reason} · Gameplay resumes automatically when signal stabilizes",
                accent=QColor("#DC2626"),
            )
        elif state == "paused":
            self._paint_center_banner(
                painter,
                play_rect,
                title="PAUSED",
                subtitle="Press P to resume  ·  Boost jump height by raising posterior 8–12 Hz alpha",
                accent=QColor("#F59E0B"),
            )
        elif state == "trial_complete":
            btn_lbl = str(snap.get("button_label") or "Trial")
            attempt = max(1, _safe_int(snap.get("condition_attempt"), 1))
            pid = str(snap.get("participant_id") or "P1")
            self._paint_center_banner(
                painter,
                play_rect,
                title=f"{btn_lbl.upper()} #{attempt} COMPLETE  ·  {_safe_int(snap.get('score'), 0):,} m",
                subtitle=f"Participant {pid} · Saved in chronological order · Press Without Aid or With Aid for next run",
                accent=QColor("#14B8A6"),
            )
        elif state == "game_over":
            self._paint_center_banner(
                painter,
                play_rect,
                title=f"ROUND COMPLETE  ·  {_safe_int(snap.get('score'), 0):,} m",
                subtitle="PressWithout Aid / With Aid for 60 s run, or Space / Start Round for free climb".replace("PressWithout", "Press Without"),
                accent=QColor("#10B981"),
            )
        elif state == "idle" and (not self._replay_mode or self._render_mode):
            self._paint_center_banner(
                painter,
                play_rect,
                title="DOODLE JUMP NEUROFEEDBACK",
                subtitle="Press Without Aid or With Aid (60 s), or Calibrate (20 s) / Space to climb",
                accent=QColor("#00D4FF"),
            )

        painter.restore()

        painter.setPen(QPen(QColor(255, 255, 255, 48), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(play_rect, 14.0, 14.0)

        if self.hasFocus():
            painter.setPen(QPen(QColor("#0a84ff"), 2.0))
            painter.drawRoundedRect(play_rect.adjusted(-1.0, -1.0, 1.0, 1.0), 15.0, 15.0)

        # Paint the Target Alpha Bandpower ring flush to the bottom-right corner
        self._paint_concentric_ring(painter, ring_rect, snap, req_w=req_w)

    def _paint_center_banner(
        self,
        painter: QPainter,
        play_rect: QRectF,
        *,
        title: str,
        subtitle: str,
        accent: QColor,
        progress: Optional[float] = None,
    ) -> None:
        bw = max(48.0, min(play_rect.width() - 16.0, 380.0))
        max_title_w = max(12.0, bw - 20.0)
        title_font = mono_font(8, QFont.Weight.Bold)
        for pt in (13, 12, 11, 10, 9, 8):
            cand = mono_font(pt, QFont.Weight.Bold)
            if QFontMetrics(cand).horizontalAdvance(title) <= max_title_w:
                title_font = cand
                break

        fm_title = QFontMetrics(title_font)
        title_wraps = fm_title.horizontalAdvance(title) > max_title_w
        title_flags = int(Qt.AlignmentFlag.AlignCenter)
        if title_wraps:
            title_flags |= int(Qt.TextFlag.TextWordWrap)
            title_h = float(
                fm_title.boundingRect(
                    0, 0, max(12, int(math.floor(max_title_w))), 120, title_flags, title
                ).height()
                + 4
            )
        else:
            title_h = 24.0

        sub_font = ui_font(11)
        sub_w = max(12.0, bw - 24.0)
        fm_sub = QFontMetrics(sub_font)
        sub_flags = int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap)
        sub_needed_h = float(
            fm_sub.boundingRect(
                0, 0, max(12, int(math.floor(sub_w))), 240, sub_flags, subtitle
            ).height()
            + 4
        )
        base_sub_h = 50.0 if progress is not None else 40.0
        sub_h = max(base_sub_h, sub_needed_h)

        min_bh = 112.0 if progress is not None else 86.0
        needed_bh = 10.0 + title_h + 2.0 + sub_h + (24.0 if progress is not None else 8.0)
        bh = min(max(min_bh, needed_bh), max(min_bh, play_rect.height() - 16.0))
        bx = play_rect.center().x() - bw * 0.5
        by = play_rect.center().y() - bh * 0.5
        card = QRectF(bx, by, bw, bh)

        painter.setPen(QPen(accent, 1.6))
        painter.setBrush(QColor(11, 22, 40, 224))
        painter.drawRoundedRect(card, 14.0, 14.0)

        painter.setFont(title_font)
        painter.setPen(QColor("#F8FAFC"))
        painter.drawText(
            QRectF(bx + 10.0, by + 10.0, max_title_w, title_h),
            title_flags,
            title,
        )

        painter.setFont(sub_font)
        painter.setPen(QColor("#CBD5E1"))
        sub_top = by + 10.0 + title_h + 2.0
        avail_sub_h = max(16.0, bh - (sub_top - by) - (22.0 if progress is not None else 8.0))
        painter.drawText(
            QRectF(bx + 12.0, sub_top, sub_w, avail_sub_h),
            sub_flags,
            subtitle,
        )

        if progress is not None:
            bar_w = max(4.0, bw - 36.0)
            bar_rect = QRectF(bx + 18.0, by + bh - 18.0, bar_w, 7.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 36))
            painter.drawRoundedRect(bar_rect, 3.5, 3.5)
            frac = max(0.0, min(1.0, _safe_float(progress, 0.0)))
            painter.setBrush(accent)
            painter.drawRoundedRect(
                QRectF(bar_rect.left(), bar_rect.top(), bar_rect.width() * frac, bar_rect.height()),
                3.5,
                3.5,
            )

    def _paint_concentric_ring(
        self,
        painter: QPainter,
        ring_rect: QRectF,
        snap: dict[str, Any],
        *,
        req_w: float = 188.0,
    ) -> None:
        """Paint the flush bottom-right Target Alpha Bandpower ring with Without-Aid masking."""
        if ring_rect.width() < 64.0 or ring_rect.height() < 64.0:
            return
        painter.save()
        aid_visible = bool(snap.get("aid_visible", True))
        trial_mode = str(snap.get("trial_mode") or "free")
        signal_ok = bool(snap.get("signal_ok", True))
        radius_norm = max(0.0, min(1.0, _safe_float(snap.get("ring_radius_norm"), 0.22)))
        zone = str(snap.get("ring_zone") or classify_ring_zone(radius_norm))
        boost_u = max(0.0, min(1.0, _safe_float(snap.get("boost_u"), 0.0)))
        boost_active = bool(
            snap.get("boost_active", signal_ok and (zone == "in_ring" or boost_u >= ALPHA_UPDRAFT_THRESHOLD))
        )
        raw_alpha = snap.get("alpha_uv2")
        if raw_alpha is None:
            raw_alpha = snap.get("oz_uv2")
        alpha_uv2: Optional[float] = (
            float(raw_alpha)
            if isinstance(raw_alpha, (int, float)) and not isinstance(raw_alpha, bool) and math.isfinite(float(raw_alpha))
            else None
        )
        ring_in_uv2 = max(0.1, _safe_float(snap.get("ring_in_uv2"), 11.3))
        ring_out_uv2 = max(ring_in_uv2 * 1.1, _safe_float(snap.get("ring_out_uv2"), 25.0))

        # Card container: round ONLY the top-left corner so right & bottom stay flush at 90 deg
        if not aid_visible:
            border_col = QColor("#00FFA3")
            border_w = 1.4
        elif signal_ok and zone == "in_ring":
            border_col = QColor("#39FF14")
            border_w = 1.6
        else:
            border_col = QColor(0, 255, 136, 130)
            border_w = 1.3

        rx = ring_rect.left()
        ry = ring_rect.top()
        rr = ring_rect.right()
        rb = ring_rect.bottom()
        r_tl = min(14.0, ring_rect.width() * 0.45, ring_rect.height() * 0.45)
        card_path = QPainterPath()
        card_path.moveTo(rx + r_tl, ry)
        card_path.lineTo(rr, ry)
        card_path.lineTo(rr, rb)
        card_path.lineTo(rx, rb)
        card_path.lineTo(rx, ry + r_tl)
        card_path.arcTo(QRectF(rx, ry, 2.0 * r_tl, 2.0 * r_tl), 180.0, -90.0)
        card_path.closeSubpath()

        painter.setPen(QPen(border_col, border_w))
        painter.setBrush(QColor(8, 19, 36, 236))
        painter.drawPath(card_path)

        # Header title (always "Target Alpha Bandpower" across all modes)
        hdr_txt = "Target Alpha Bandpower"
        if not aid_visible or trial_mode == "without_aid":
            hdr_col = QColor("#6EFFB8")
        elif trial_mode == "with_aid":
            hdr_col = QColor("#39FF14")
        else:
            hdr_col = QColor("#80FFBD")
        hdr_font = ui_font(10, QFont.Weight.Bold)
        painter.setFont(hdr_font)
        painter.setPen(hdr_col)
        hdr_rect = QRectF(ring_rect.left() + 8.0, ring_rect.top() + 5.0, max(12.0, ring_rect.width() - 16.0), 16.0)
        fm_hdr = QFontMetrics(hdr_font)
        hdr_draw = (
            fm_hdr.elidedText(hdr_txt, Qt.TextElideMode.ElideRight, max(8, int(math.floor(hdr_rect.width()))))
            if fm_hdr.horizontalAdvance(hdr_txt) > hdr_rect.width()
            else hdr_txt
        )
        painter.drawText(hdr_rect, Qt.AlignmentFlag.AlignCenter, hdr_draw)

        if not aid_visible:
            # WITHOUT AID: strictly mask target annulus & live radius circle
            mask_box = QRectF(
                ring_rect.left() + 10.0,
                ring_rect.top() + 24.0,
                max(24.0, ring_rect.width() - 20.0),
                max(24.0, ring_rect.height() - 34.0),
            )
            painter.setPen(QPen(QColor(0, 255, 163, 120), 1.3, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(15, 23, 42, 245))
            painter.drawRoundedRect(mask_box, 10.0, 10.0)

            cx_m = mask_box.center().x()
            cy_m = mask_box.center().y() - 14.0
            r_ic = min(mask_box.width(), mask_box.height()) * 0.21
            painter.setPen(QPen(QColor("#64748B"), 1.8, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx_m, cy_m), r_ic, r_ic)
            painter.drawEllipse(QPointF(cx_m, cy_m), r_ic * 0.54, r_ic * 0.54)
            painter.drawLine(QPointF(cx_m - r_ic, cy_m + r_ic), QPointF(cx_m + r_ic, cy_m - r_ic))

            painter.setFont(ui_font(10, QFont.Weight.Bold))
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(
                QRectF(mask_box.left() + 6.0, cy_m + r_ic + 4.0, mask_box.width() - 12.0, 16.0),
                Qt.AlignmentFlag.AlignCenter,
                "Feedback Masked",
            )
            painter.setFont(ui_font(9))
            painter.setPen(QColor("#94A3B8"))
            sub_y = cy_m + r_ic + 19.0
            painter.drawText(
                QRectF(mask_box.left() + 6.0, sub_y, mask_box.width() - 12.0, max(24.0, mask_box.bottom() - sub_y - 2.0)),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Alpha boost remains active",
            )
            painter.restore()
            return

        # WITH AID / FREE PLAY: 3-zone fluorescent target bandpower ring
        top_y = ring_rect.top() + 23.0
        bot_y = ring_rect.bottom() - 22.0
        avail_w = max(32.0, ring_rect.width() - 16.0)
        avail_h = max(32.0, bot_y - top_y)
        max_r = max(18.0, min(avail_w, avail_h) * 0.47)
        cx = ring_rect.center().x()
        cy = top_y + avail_h * 0.5

        r_out_px = max_r * R_OUT
        r_in_px = max_r * R_IN

        in_sweet_spot = signal_ok and zone == "in_ring"
        if in_sweet_spot:
            glow = 0.5 + 0.5 * math.sin(self._anim_phase)
            annulus_col = QColor(
                int(round(0 + 57 * glow)),
                int(round(230 + 25 * glow)),
                int(round(118 - 98 * glow)),
            )
        else:
            annulus_col = QColor("#00D97E")

        outer_fill = QColor("#F8FAFC")
        inner_fill = QColor("#FFFFFF")
        outline_col = QColor("#0F172A")

        # 1) Outer above-target ring background
        painter.setPen(QPen(outline_col, 1.4))
        painter.setBrush(outer_fill)
        painter.drawEllipse(QPointF(cx, cy), max_r, max_r)

        # 2) Middle fluorescent emerald/neon-green target annulus [R_IN, R_OUT]
        outer_ring_path = QPainterPath()
        outer_ring_path.addEllipse(QPointF(cx, cy), r_out_px, r_out_px)
        inner_hole_path = QPainterPath()
        inner_hole_path.addEllipse(QPointF(cx, cy), r_in_px, r_in_px)
        annulus_path = outer_ring_path.subtracted(inner_hole_path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(annulus_col)
        painter.drawPath(annulus_path)

        painter.setPen(QPen(outline_col, 1.3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), r_out_px, r_out_px)
        painter.setBrush(inner_fill)
        painter.drawEllipse(QPointF(cx, cy), r_in_px, r_in_px)

        # 3) Live modulated alpha circle r(t)
        live_r_px = max(5.0, radius_norm * max_r)
        if not signal_ok:
            live_col = QColor("#FF3B5C")
            foot_col = QColor("#FF8FA3")
            zone_txt = "SIGNAL HOLD"
        elif zone == "in_ring":
            live_col = QColor("#D4FF00") if boost_active else QColor("#39FF14")
            foot_col = QColor("#39FF14")
            zone_txt = "IN TARGET · BOOST" if boost_active else "IN TARGET"
        elif zone == "overshoot":
            live_col = QColor("#FF9E00")
            foot_col = QColor("#FFC44D")
            zone_txt = "ABOVE TARGET"
        else:
            live_col = QColor("#00FFA3")
            foot_col = QColor("#6EFFC6")
            zone_txt = "BELOW TARGET"

        grad = QRadialGradient(QPointF(cx, cy), max(live_r_px, 6.0))
        c0 = QColor(live_col)
        c0.setAlpha(24)
        c1 = QColor(live_col)
        c1.setAlpha(110 if in_sweet_spot else 78)
        grad.setColorAt(0.0, c0)
        grad.setColorAt(1.0, c1)

        painter.setPen(QPen(live_col, 2.8 if in_sweet_spot else 2.2))
        painter.setBrush(QBrush(grad))
        painter.drawEllipse(QPointF(cx, cy), live_r_px, live_r_px)

        # Center readout inside inner white circle (with crisp backing pill so small
        # below-target circle outlines never cut across the digits)
        val_font = mono_font(10, QFont.Weight.Bold)
        painter.setFont(val_font)
        val_txt = "—" if alpha_uv2 is None else f"{alpha_uv2:.1f}µV²"
        fm_val = QFontMetrics(val_font)
        pill_w = min((r_in_px + 6.0) * 2.0, max(34.0, float(fm_val.horizontalAdvance(val_txt) + 10)))
        pill_h = max(15.0, float(fm_val.height() + 2))
        pill_rect = QRectF(cx - pill_w * 0.5, cy - pill_h * 0.5, pill_w, pill_h)
        painter.setPen(QPen(QColor(15, 23, 42, 42), 0.9))
        painter.setBrush(QColor(255, 255, 255, 230))
        painter.drawRoundedRect(pill_rect, pill_h * 0.45, pill_h * 0.45)
        painter.setPen(QColor("#0F172A"))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, val_txt)

        # Footer zone & target range readout (compact font + ElideRight fallback if needed)
        foot_font = (
            mono_font(8, QFont.Weight.DemiBold)
            if ring_rect.width() < req_w
            else mono_font(9, QFont.Weight.DemiBold)
        )
        painter.setFont(foot_font)
        painter.setPen(foot_col)
        foot_rect = QRectF(ring_rect.left() + 6.0, ring_rect.bottom() - 19.0, max(12.0, ring_rect.width() - 12.0), 15.0)
        foot_txt = f"{zone_txt} [{ring_in_uv2:.1f}–{ring_out_uv2:.1f}]"
        fm_foot = QFontMetrics(foot_font)
        foot_draw = (
            fm_foot.elidedText(foot_txt, Qt.TextElideMode.ElideRight, max(8, int(math.floor(foot_rect.width()))))
            if fm_foot.horizontalAdvance(foot_txt) > foot_rect.width()
            else foot_txt
        )
        painter.drawText(foot_rect, Qt.AlignmentFlag.AlignCenter, foot_draw)
        painter.restore()


__all__ = ["DoodleJumpCanvas"]
