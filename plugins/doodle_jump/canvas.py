"""60 fps QPainter Doodle Jump neurofeedback viewport with non-glass floating HUD."""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import time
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
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from eeg_typography import mono_font, ui_font

if __package__:
    from .engine import PLAYER_HEIGHT, PLAYER_WIDTH, WORLD_HEIGHT, WORLD_WIDTH
else:
    from engine import PLAYER_HEIGHT, PLAYER_WIDTH, WORLD_HEIGHT, WORLD_WIDTH  # type: ignore[no-redef]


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


# Screen names are stored in the optional guided replay track.
_GUIDED_SCREENS = {
    "instructions": ("Guided Demo", "Keep your eyes open and look at the character. Sit still during calibration."),
    "calibration": ("Calibration", "Keep your eyes open and look at the character."),
    "character_off": ("Pre-flight", "Keep your eyes open and look at the centre."),
    "character_on": ("Pre-flight", "Keep your eyes open and look at the centre."),
    "ready": ("Stage complete", "Select Continue when you are ready."),
    "retry": ("Calibration incomplete", "Check the headset fit and contact, then select Retry."),
    "complete": ("Session complete", "Review your session results."),
    "aborted": ("Session stopped", "The partial session can be reviewed after saving."),
}


class DoodleJumpCanvas(QWidget):
    """60 fps QPainter Doodle Jump neurofeedback viewport with floating zero-blur HUD."""

    scenePresented = Signal(int, int, float)
    startOrRestartRequested = Signal()
    pauseToggleRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 480)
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
            "platforms": [[1, 158.0, 40.0, 104.0, "normal"]],
        }
        self._presentation = "free_play"
        self._pending_paint: tuple[int, int] | None = None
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

        self._hud_root.addLayout(self._hud_row1)
        self._hud_root.addWidget(self._hud_row2_widget)
        self.guided_stage_label = QLabel()
        self.guided_stage_label.setFont(ui_font(11))
        self.guided_stage_label.hide()
        self._hud_root.addWidget(self.guided_stage_label)
        self._hud_wrapped: bool = False
        self._hud_height: int = 54

        self._position_hud()

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.top_hud.set_light(light)
        self.update()

    @property
    def key_steer(self) -> float:
        if self._replay_mode or self._presentation not in ("free_play", "game"):
            return 0.0
        return (-1.0 if self._pressed_left else 0.0) + (1.0 if self._pressed_right else 0.0)

    def set_presentation(
        self, mode: str, generation: int | None = None, request_id: int | None = None,
    ) -> None:
        """Select a participant scene. Only a completed, live paint acknowledges a request."""
        mode = "retry" if mode == "failed" else mode
        if mode not in _GUIDED_SCREENS and mode not in ("free_play", "practice", "game"):
            raise ValueError(f"unknown Doodle presentation {mode!r}")
        if (generation is None) != (request_id is None):
            raise ValueError("scene acknowledgement requires both generation and request ID")
        changed = mode != self._presentation
        if changed or request_id is not None:
            self._pressed_left = self._pressed_right = False
            self.reset_visual_effects()
        self._presentation = mode
        self._pending_paint = None if request_id is None else (generation, request_id)
        static = mode in _GUIDED_SCREENS
        self.top_hud.setVisible(not static)
        self.guided_stage_label.setVisible(mode in ("practice", "game"))
        self.score_label.setVisible(mode in ("free_play", "game"))
        self.best_label.setVisible(mode in ("free_play", "game"))
        if changed and mode in ("practice", "game"):
            self.set_snapshot(self._snapshot, dt_s=0.)
        else:
            self.update()

    def set_replay_mode(self, enabled: bool, *, render_mode: bool = False) -> None:
        self._replay_mode = bool(enabled)
        self.set_presentation("free_play")
        self._render_mode = bool(render_mode)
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

        if self._presentation in _GUIDED_SCREENS:
            self.update()
            return

        score = _safe_int(snapshot.get("score"), 0)
        best = _safe_int(snapshot.get("best_score"), 0)
        boost_u = max(0.0, min(1.0, _safe_float(snapshot.get("boost_u"), 0.0)))
        self.score_label.setText(f"{score:,} m")
        self.best_label.setText(f"BEST {best:,} m")
        self.boost_label.setText(f"ALPHA BOOST {boost_u * 100.0:3.0f}%")
        if self._presentation in ("practice", "game"):
            instruction = ("Practice · Stay still. Alpha changes jump boost."
                           if self._presentation == "practice" else "Doodle Jump · Use ← / → or A / D to steer.")
            remaining = snapshot.get("guided_remaining_s")
            if remaining is not None:
                seconds = math.ceil(max(0., _safe_float(remaining)))
                instruction += f"   {seconds // 60}:{seconds % 60:02d}"
            self.guided_stage_label.setText(instruction)
        self._position_hud()

        state = str(snapshot.get("state", "idle"))
        if self._presentation in ("practice", "game") and (snapshot.get("guided_hold") or state != "playing"):
            self._particles.clear()
        elif state == "playing" and boost_u > 0.15:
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
        fm_replay = QFontMetrics(self.replay_badge.font())

        score_w = max(
            fm_score.horizontalAdvance(self.score_label.text()),
            fm_best.horizontalAdvance(self.best_label.text()),
            fm_score.horizontalAdvance("0 m"),
        ) + 8
        boost_w = max(
            fm_boost.horizontalAdvance(self.boost_label.text()),
            fm_boost.horizontalAdvance("ALPHA BOOST 100%"),
        ) + 6
        replay_w = (fm_replay.horizontalAdvance(self.replay_badge.text()) + 26) if self._replay_mode else 0

        self.score_label.setMinimumWidth(score_w)
        self.best_label.setMinimumWidth(score_w)
        self.boost_label.setMinimumWidth(boost_w)
        if self._replay_mode:
            self.replay_badge.setMinimumWidth(replay_w)

        inner_w = max(80, hud_w - 24)
        single_row_w = score_w + 10 + boost_w + ((10 + replay_w) if self._replay_mode else 0)
        win = self.window()
        win_w = win.width() if win is not None else self.width()
        should_wrap = (single_row_w > inner_w) or (self._replay_mode and win_w <= 980)

        if should_wrap != self._hud_wrapped:
            self._hud_wrapped = should_wrap
            for w in (self.boost_label, self.replay_badge):
                self._hud_row1.removeWidget(w)
                self._hud_row2.removeWidget(w)
            while self._hud_row2.count():
                item = self._hud_row2.takeAt(0)
                if item.widget() is not None:
                    item.widget().setParent(self.top_hud)
            if should_wrap:
                self.boost_label.setParent(self._hud_row2_widget)
                self.replay_badge.setParent(self._hud_row2_widget)
                self._hud_row2.addWidget(self.boost_label)
                self._hud_row2.addStretch(1)
                self._hud_row2.addWidget(self.replay_badge)
                self._hud_row2_widget.show()
            else:
                self._hud_row2_widget.hide()
                self.boost_label.setParent(self.top_hud)
                self.replay_badge.setParent(self.top_hud)
                self._hud_row1.addWidget(self.boost_label)
                self._hud_row1.addWidget(self.replay_badge)
            self.replay_badge.setVisible(self._replay_mode)

        row1_h = max(42, fm_score.height() + fm_best.height() + 2)
        if self._hud_wrapped:
            row2_h = max(fm_boost.height(), fm_replay.height() + 8 if self._replay_mode else 0) + 4
            hud_h = row1_h + row2_h + 18
        else:
            hud_h = max(54, row1_h + 12)
        if self._presentation in ("practice", "game"):
            hud_h += self.guided_stage_label.sizeHint().height() + 4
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
        if self._replay_mode or self._presentation not in ("game", "free_play"):
            if key == Qt.Key.Key_P and self._presentation == "practice" and not self._replay_mode and not event.isAutoRepeat():
                self.pauseToggleRequested.emit()
            if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_A, Qt.Key.Key_D,
                       Qt.Key.Key_Space, Qt.Key.Key_P):
                event.accept()
                return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_A):
            self._pressed_left = True
            event.accept()
            return
        if key in (Qt.Key.Key_Right, Qt.Key.Key_D):
            self._pressed_right = True
            event.accept()
            return
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            if self._presentation == "free_play" or self._snapshot.get("state") == "game_over":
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
        if self._presentation in _GUIDED_SCREENS:
            self._paint_guided_board(painter, vw, vh)
            self._finish_paint(painter)
            return
        raw_w = _safe_float(snap.get("world_width"), WORLD_WIDTH)
        raw_h = _safe_float(snap.get("world_height"), WORLD_HEIGHT)
        world_w = raw_w if raw_w > 1.0 else WORLD_WIDTH
        world_h = raw_h if raw_h > 1.0 else WORLD_HEIGHT
        cam_y = _safe_float(snap.get("camera_y"), 0.0)

        top_pad = float(self._hud_height + 18)
        bot_pad = 12.0
        avail_w = max(80.0, vw - 24.0)
        avail_h = max(120.0, vh - top_pad - bot_pad)
        scale = min(avail_w / world_w, avail_h / world_h)
        play_w = world_w * scale
        play_h = world_h * scale
        ox = (vw - play_w) * 0.5
        oy = top_pad + (avail_h - play_h) * 0.5
        play_rect = QRectF(ox, oy, play_w, play_h)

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
                if self._presentation != "practice":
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

        self._paint_character(painter, cx, feet_y, bw, bh, facing)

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
        elif snap.get("guided_paused") and self._presentation in ("practice", "game"):
            self._paint_center_banner(
                painter, play_rect, title="Paused", subtitle="Press P or select Resume to continue.",
                accent=QColor("#F59E0B"),
            )
        elif snap.get("guided_hold") and self._presentation in ("practice", "game") and state not in ("paused", "game_over"):
            self._paint_center_banner(
                painter, play_rect, title="Waiting for clean EEG",
                subtitle="Keep still. Jumping resumes after a fresh two-second signal window.",
                accent=QColor("#F59E0B"),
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
        elif state == "game_over":
            self._paint_center_banner(
                painter,
                play_rect,
                title=f"ROUND COMPLETE  ·  {_safe_int(snap.get('score'), 0):,} m",
                subtitle=("Select Another round or Finish." if self._presentation == "game"
                          else "Press Space or click Start Round to climb again"),
                accent=QColor("#10B981"),
            )
        elif state == "idle" and (not self._replay_mode or self._render_mode):
            self._paint_center_banner(
                painter,
                play_rect,
                title="DOODLE JUMP NEUROFEEDBACK",
                subtitle="Calibrate (20 s) or press Space to start · ←/→ or A/D to steer",
                accent=QColor("#00D4FF"),
            )

        painter.restore()

        painter.setPen(QPen(QColor(255, 255, 255, 48), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(play_rect, 14.0, 14.0)

        if self.hasFocus():
            painter.setPen(QPen(QColor("#0a84ff"), 2.0))
            painter.drawRoundedRect(play_rect.adjusted(-1.0, -1.0, 1.0, 1.0), 15.0, 15.0)

        self._finish_paint(painter)

    def _finish_paint(self, painter: QPainter) -> None:
        painter.end()
        request = self._pending_paint
        if request is not None and not self._replay_mode and self.isVisible():
            self._pending_paint = None
            self.scenePresented.emit(*request, time.monotonic())

    @staticmethod
    def _paint_character(
        painter: QPainter, cx: float, feet_y: float, bw: float, bh: float, facing: int,
    ) -> None:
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

    def _paint_guided_board(self, painter: QPainter, width: float, height: float) -> None:
        """Static visual probe. No EEG, camera, player velocity, or animation input."""
        mode = self._presentation
        title, instruction = _GUIDED_SCREENS[mode]
        measured = mode in ("calibration", "character_off", "character_on")

        head = QRectF(16, 12, width - 32, 30)
        painter.setFont(ui_font(18, QFont.Weight.DemiBold))
        painter.setPen(QColor("#F1F5F9"))
        painter.drawText(head, Qt.AlignmentFlag.AlignCenter, title)
        painter.setPen(QColor("#CFD9E7"))
        painter.setFont(ui_font(12))
        painter.drawText(QRectF(18, 42, width - 36, 44),
                         Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, instruction)
        board = QRectF(12, 90, width - 24, max(12., height - 102))
        painter.setPen(QPen(QColor("#415470"), 1))
        painter.setBrush(QColor("#112036"))
        painter.drawRoundedRect(board, 14, 14)
        centre = board.center()
        if measured or mode == "instructions":
            painter.setPen(QPen(QColor("#CDD8E4"), 1.5))
            painter.drawLine(centre + QPointF(-4, 0), centre + QPointF(4, 0))
            painter.drawLine(centre + QPointF(0, -4), centre + QPointF(0, 4))
            if mode != "character_off":
                size = min(60., board.width() * .11, board.height() * .12)
                self._paint_character(painter, centre.x(), centre.y() + size * .5, size, size, 0)
        if self._replay_mode:
            painter.setPen(QColor("#D6E6F4"))
            painter.setFont(mono_font(11))
            painter.drawText(board.adjusted(12, 8, -12, -8),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop, REPLAY_BADGE_TEXT)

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
        bw = max(48.0, min(play_rect.width() - 24.0, 380.0))
        bh = 112.0 if progress is not None else 86.0
        bx = play_rect.center().x() - bw * 0.5
        by = play_rect.center().y() - bh * 0.5
        card = QRectF(bx, by, bw, bh)

        painter.setPen(QPen(accent, 1.6))
        painter.setBrush(QColor(11, 22, 40, 224))
        painter.drawRoundedRect(card, 14.0, 14.0)

        painter.setFont(mono_font(13, QFont.Weight.Bold))
        painter.setPen(QColor("#F8FAFC"))
        painter.drawText(
            QRectF(bx + 12.0, by + 10.0, max(12.0, bw - 24.0), 24.0),
            Qt.AlignmentFlag.AlignCenter,
            title,
        )

        painter.setFont(ui_font(11))
        painter.setPen(QColor("#CBD5E1"))
        sub_h = 50.0 if progress is not None else 40.0
        painter.drawText(
            QRectF(bx + 14.0, by + 34.0, max(12.0, bw - 28.0), sub_h),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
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


__all__ = ["DoodleJumpCanvas"]
