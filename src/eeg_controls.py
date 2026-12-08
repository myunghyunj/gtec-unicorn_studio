"""Measured macOS native controls and shared QSS built on `eeg_materials` tokens."""

from __future__ import annotations

import math
import warnings

from PySide6.QtCore import (
    QAbstractAnimation, QEasingCurve, QEvent, QObject, QPoint, QPointF, QRect, QRectF,
    QSize, Qt, QVariantAnimation,
)
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
    QPushButton, QSpinBox, QStyleOptionSpinBox, QToolButton, QToolTip, QWidget,
)
from shiboken6 import isValid

from eeg_glass import blend_colors, draw_two_layer_shadow, resolved_widget_light, transition_duration_ms
from eeg_materials import MATERIAL_METRICS, material_tokens
from eeg_typography import ui_font


__all__ = [
    "CapsuleSwitch", "HoverBubbleManager", "MacComboBox", "MacDoubleSpinBox",
    "MacPushButton", "MacSpinBox", "_HoverBubble", "_KEYBOARD_FOCUS_REASONS",
    "_KeyboardFocusMixin", "active_hover_bubble", "install_hover_bubbles", "native_controls_qss",
]

_KEYBOARD_FOCUS_REASONS = (
    Qt.FocusReason.TabFocusReason,
    Qt.FocusReason.BacktabFocusReason,
    Qt.FocusReason.ShortcutFocusReason,
    Qt.FocusReason.OtherFocusReason,
)


class _KeyboardFocusMixin:
    """Track keyboard/programmatic focus while suppressing mouse-click focus halos."""

    def event(self, event):
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and self.hasFocus()  # type: ignore[attr-defined]
            and getattr(self, "_keyboard_focus", False)
            and self.isEnabled()  # type: ignore[attr-defined]
            and event.key() == Qt.Key.Key_Space
            and (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier) == Qt.KeyboardModifier.NoModifier
        ):
            event.accept()
            return True
        return super().event(event)  # type: ignore[misc]

    def focusInEvent(self, event) -> None:
        self._keyboard_focus = event.reason() in _KEYBOARD_FOCUS_REASONS
        super().focusInEvent(event)  # type: ignore[misc]
        self.update()  # type: ignore[attr-defined]

    def focusOutEvent(self, event) -> None:
        self._keyboard_focus = False
        super().focusOutEvent(event)  # type: ignore[misc]
        self.update()  # type: ignore[attr-defined]

    def mousePressEvent(self, event) -> None:
        self._keyboard_focus = False
        super().mousePressEvent(event)  # type: ignore[misc]


def _screen_geometry_for(widget: QWidget | None) -> QRect:
    screen = (widget.screen() if widget is not None else None) or QApplication.primaryScreen()
    return screen.availableGeometry() if screen is not None else QRect(0, 0, 1440, 900)


def _resolve_button_light(button: QWidget) -> bool:
    resolver = getattr(button, "_resolved_light", None)
    if callable(resolver):
        return bool(resolver())
    explicit = getattr(button, "_light", None)
    if explicit is not None:
        return bool(explicit)
    public_light = getattr(button, "light", None)
    if isinstance(public_light, bool):
        return public_light
    return resolved_widget_light(button)


def _dispose_bubble_widget(bubble: QWidget | None) -> None:
    if bubble is not None and isValid(bubble):
        bubble.hide()
        bubble.deleteLater()


class _HoverBubble(QWidget):
    """Immediate native-token callout pill anchored cleanly to a hovered button."""

    _POINTER_HEIGHT = 5.0
    _POINTER_HALF_WIDTH = 5.0
    _MAX_TEXT_WIDTH = 280.0
    _ANCHOR_GAP = 3

    def __init__(self, parent: QWidget | None = None):
        super().__init__(
            parent,
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setObjectName("hoverBubble")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._text = ""
        self._light = False
        self._multiline = False
        self._pointer_edge = "top"
        self._arrow_x = 0.0
        self._card_rect = QRectF(0.0, 0.0, 36.0, 24.0)
        self._anchor: QWidget | None = None
        self._font = ui_font(11, QFont.Weight.Medium)

    @property
    def text(self) -> str:
        return self._text

    @property
    def light(self) -> bool:
        return self._light

    @property
    def pointer_edge(self) -> str:
        return self._pointer_edge

    @property
    def card_rect(self) -> QRectF:
        return QRectF(self._card_rect)

    @property
    def anchor(self) -> QWidget | None:
        return self._anchor if (self._anchor is not None and isValid(self._anchor)) else None

    def show_anchored(self, anchor: QWidget, text: str, *, light: bool) -> None:
        if not isValid(anchor) or not text:
            self.hide()
            return
        self._anchor = anchor
        self._text = text
        self._light = bool(light)
        self._font = ui_font(11, QFont.Weight.Medium)
        fm = QFontMetricsF(self._font)
        min_card_h = float(MATERIAL_METRICS["controlHeightCompact"])
        self._multiline = "\n" in text or fm.horizontalAdvance(text) > self._MAX_TEXT_WIDTH
        if self._multiline:
            wrap_flags = int(
                Qt.AlignmentFlag.AlignCenter
                | Qt.TextFlag.TextWordWrap
                | Qt.TextFlag.TextWrapAnywhere
            )
            bounds = fm.boundingRect(
                QRectF(0.0, 0.0, self._MAX_TEXT_WIDTH, 400.0),
                wrap_flags,
                text,
            )
            text_w = min(math.ceil(self._MAX_TEXT_WIDTH), math.ceil(bounds.width()))
            card_h = max(min_card_h, float(math.ceil(bounds.height()) + 10))
        else:
            text_w = math.ceil(fm.horizontalAdvance(text))
            card_h = max(min_card_h, float(math.ceil(fm.height()) + 8))
        card_w = max(36.0, float(text_w + 18))

        amb_r = int(MATERIAL_METRICS["shadowAmbientRadius"])
        amb_dy = int(MATERIAL_METRICS["shadowAmbientOffsetY"])
        pad_x = amb_r + 2
        pad_top_shadow = max(4, amb_r - amb_dy + 2)
        pad_bottom_shadow = amb_r + amb_dy + 2
        ptr_h = self._POINTER_HEIGHT

        screen = _screen_geometry_for(anchor)
        anchor_rect = QRect(anchor.mapToGlobal(QPoint(0, 0)), anchor.size())
        anchor_cx = anchor_rect.left() + anchor_rect.width() * 0.5

        tip_y_below = anchor_rect.bottom() + 1 + self._ANCHOR_GAP
        bubble_bottom_below = tip_y_below + int(math.ceil(ptr_h + card_h + pad_bottom_shadow))
        room_above = (
            anchor_rect.top() - self._ANCHOR_GAP - int(math.ceil(ptr_h + card_h + pad_top_shadow))
            >= screen.top()
        )
        if bubble_bottom_below <= screen.bottom() + 1 or not room_above:
            self._pointer_edge = "top"
            card_top = float(pad_top_shadow + ptr_h)
            total_h = int(math.ceil(card_top + card_h + pad_bottom_shadow))
            desired_y = round(tip_y_below - pad_top_shadow)
        else:
            self._pointer_edge = "bottom"
            card_top = float(pad_top_shadow)
            total_h = int(math.ceil(card_top + card_h + ptr_h + pad_bottom_shadow))
            tip_y_above = anchor_rect.top() - self._ANCHOR_GAP
            desired_y = round(tip_y_above - (card_top + card_h + ptr_h))

        total_w = int(math.ceil(card_w + 2 * pad_x))
        desired_x = round(anchor_cx - total_w * 0.5)
        x = max(screen.left(), min(desired_x, max(screen.left(), screen.right() - total_w + 1)))
        y = max(screen.top(), min(desired_y, max(screen.top(), screen.bottom() - total_h + 1)))

        self._card_rect = QRectF(float(pad_x), card_top, card_w, card_h)
        radius = float(MATERIAL_METRICS["controlRadiusSmall"])
        min_ax = self._card_rect.left() + radius + self._POINTER_HALF_WIDTH + 1.0
        max_ax = self._card_rect.right() - radius - self._POINTER_HALF_WIDTH - 1.0
        local_ax = float(anchor_cx - x)
        if min_ax <= max_ax:
            self._arrow_x = max(min_ax, min(local_ax, max_ax))
        else:
            self._arrow_x = self._card_rect.center().x()

        self.setGeometry(x, y, total_w, total_h)
        if not self.isVisible():
            self.show()
        self.update()

    def _build_bubble_path(self, card: QRectF, radius: float) -> QPainterPath:
        r = min(radius, card.width() * 0.5, card.height() * 0.5)
        hw = self._POINTER_HALF_WIDTH
        ph = self._POINTER_HEIGHT
        ax = max(card.left() + r + hw, min(self._arrow_x, card.right() - r - hw))
        path = QPainterPath()
        path.moveTo(card.left() + r, card.top())
        if self._pointer_edge == "top":
            path.lineTo(ax - hw, card.top())
            path.lineTo(ax, card.top() - ph)
            path.lineTo(ax + hw, card.top())
        path.lineTo(card.right() - r, card.top())
        path.arcTo(QRectF(card.right() - 2.0 * r, card.top(), 2.0 * r, 2.0 * r), 90.0, -90.0)
        path.lineTo(card.right(), card.bottom() - r)
        path.arcTo(
            QRectF(card.right() - 2.0 * r, card.bottom() - 2.0 * r, 2.0 * r, 2.0 * r), 0.0, -90.0
        )
        if self._pointer_edge == "bottom":
            path.lineTo(ax + hw, card.bottom())
            path.lineTo(ax, card.bottom() + ph)
            path.lineTo(ax - hw, card.bottom())
        path.lineTo(card.left() + r, card.bottom())
        path.arcTo(
            QRectF(card.left(), card.bottom() - 2.0 * r, 2.0 * r, 2.0 * r), -90.0, -90.0
        )
        path.lineTo(card.left(), card.top() + r)
        path.arcTo(QRectF(card.left(), card.top(), 2.0 * r, 2.0 * r), 180.0, -90.0)
        path.closeSubpath()
        return path

    def paintEvent(self, event) -> None:
        tokens = material_tokens(self._light)
        radius = float(MATERIAL_METRICS["controlRadiusSmall"])
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            card = self._card_rect.adjusted(0.5, 0.5, -0.5, -0.5)
            draw_two_layer_shadow(painter, card, radius, self._light)
            bubble_path = self._build_bubble_path(card, radius)
            painter.setBrush(QColor(tokens["elevated"]))
            pen = QPen(QColor(tokens["hairline"]), 1.0)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(bubble_path)
            painter.setFont(self._font)
            painter.setPen(QColor(tokens["label"]))
            text_rect = card.adjusted(8.5, 3.5, -8.5, -3.5)
            flags = (
                int(
                    Qt.AlignmentFlag.AlignCenter
                    | Qt.TextFlag.TextWordWrap
                    | Qt.TextFlag.TextWrapAnywhere
                )
                if self._multiline
                else int(Qt.AlignmentFlag.AlignCenter)
            )
            painter.drawText(text_rect, flags, self._text)
        finally:
            painter.end()


_TOP_BAR_OBJECT_NAMES = ("workspaceToolbar", "detailToolbar")


def _is_in_top_bar(widget: QWidget | None) -> bool:
    if widget is None or not isValid(widget) or widget.isWindow():
        return False
    cur = widget.parentWidget()
    while cur is not None and isValid(cur):
        if bool(cur.property("topBar")) or cur.objectName() in _TOP_BAR_OBJECT_NAMES:
            return True
        if cur.isWindow():
            break
        cur = cur.parentWidget()
    return False


class HoverBubbleManager(QObject):
    """Application-wide event filter displaying immediate hover bubbles on top-bar icon buttons."""

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.setObjectName("_eegHoverBubbleManager")
        self._bubble: _HoverBubble | None = None
        self._anchor: QAbstractButton | None = None
        app.installEventFilter(self)
        app.aboutToQuit.connect(self._teardown)

    @property
    def bubble(self) -> _HoverBubble | None:
        return self._bubble if (self._bubble is not None and isValid(self._bubble)) else None

    @property
    def anchor(self) -> QAbstractButton | None:
        return self._anchor if (self._anchor is not None and isValid(self._anchor)) else None

    def is_visible(self) -> bool:
        b = self.bubble
        return bool(b is not None and b.isVisible())

    @staticmethod
    def is_bubble_button(button: QWidget | None) -> bool:
        return bool(
            isinstance(button, QToolButton)
            and isValid(button)
            and button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
            and button.property("hoverBubbleEnabled")
            and _is_in_top_bar(button)
        )

    @classmethod
    def resolve_text(cls, button: QAbstractButton) -> str:
        if not cls.is_bubble_button(button):
            return ""
        custom = button.property("hoverBubble")
        if isinstance(custom, str) and custom.strip():
            return custom.strip()
        for candidate in (
            button.toolTip(),
            button.accessibleName(),
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return ""

    def _disconnect_anchor(self) -> None:
        prev = self._anchor
        self._anchor = None
        if prev is not None and isValid(prev):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    prev.destroyed.disconnect(self._on_anchor_destroyed)
            except (RuntimeError, TypeError):
                pass

    def _on_anchor_destroyed(self, *_args) -> None:
        self._anchor = None
        b = self.bubble
        if b is not None:
            b._anchor = None
            b.hide()

    def _ensure_bubble(self) -> _HoverBubble:
        b = self.bubble
        if b is None:
            b = _HoverBubble()
            self._bubble = b
            self.destroyed.connect(lambda *_args, ref=b: _dispose_bubble_widget(ref))
        return b

    def show_for(self, button: QAbstractButton) -> bool:
        if not isValid(button) or not button.isVisible() or not self.is_bubble_button(button):
            if self._anchor is button or not isValid(button):
                self.hide_bubble()
            return False
        win = button.window()
        if win is None or not isValid(win) or not win.isVisible():
            if self._anchor is button:
                self.hide_bubble()
            return False
        text = self.resolve_text(button)
        if not text:
            if self._anchor is button:
                self.hide_bubble()
            return False
        if self._anchor is not button:
            self._disconnect_anchor()
            self._anchor = button
            button.destroyed.connect(self._on_anchor_destroyed)
        bubble = self._ensure_bubble()
        bubble.show_anchored(button, text, light=_resolve_button_light(button))
        return True

    def refresh_anchor(self, button: QAbstractButton) -> bool:
        if self._anchor is button and self.is_visible():
            return self.show_for(button)
        return False

    def hide_bubble(self) -> None:
        self._disconnect_anchor()
        b = self.bubble
        if b is not None:
            b._anchor = None
            b.hide()

    def _teardown(self) -> None:
        self.hide_bubble()
        b = self._bubble
        self._bubble = None
        _dispose_bubble_widget(b)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._bubble or watched is None or not isValid(watched):
            return False
        etype = event.type()
        if self.is_bubble_button(watched):
            if etype in (QEvent.Type.Enter, QEvent.Type.HoverEnter):
                self.show_for(watched)
                return False
            if etype == QEvent.Type.ToolTip:
                if self.resolve_text(watched):
                    QToolTip.hideText()
                    event.accept()
                    return True
                return False
            if etype in (
                QEvent.Type.Leave,
                QEvent.Type.HoverLeave,
                QEvent.Type.FocusOut,
            ):
                if self._anchor is watched:
                    self.hide_bubble()
                return False
            if etype in (
                QEvent.Type.ToolTipChange,
                QEvent.Type.DynamicPropertyChange,
                QEvent.Type.PaletteChange,
                QEvent.Type.ApplicationPaletteChange,
            ):
                if self._anchor is watched and self.is_visible():
                    self.show_for(watched)
                return False

        if self._anchor is not None:
            if not isValid(self._anchor) or not self.is_bubble_button(self._anchor):
                self.hide_bubble()
            elif (
                etype in (QEvent.Type.Enter, QEvent.Type.HoverEnter)
                and isinstance(watched, QWidget)
                and watched is not self._anchor
                and not self._anchor.isAncestorOf(watched)
                and not watched.isAncestorOf(self._anchor)
            ):
                self.hide_bubble()
            elif etype in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.KeyPress,
                QEvent.Type.Wheel,
                QEvent.Type.WindowDeactivate,
                QEvent.Type.ApplicationDeactivate,
            ):
                self.hide_bubble()
            elif etype in (QEvent.Type.Hide, QEvent.Type.Close) and isinstance(watched, QWidget):
                if (
                    watched is self._anchor
                    or watched is self._anchor.window()
                    or watched.isAncestorOf(self._anchor)
                ):
                    self.hide_bubble()
            elif etype in (QEvent.Type.Move, QEvent.Type.Resize) and isinstance(watched, QWidget):
                if (
                    watched is self._anchor
                    or watched is self._anchor.window()
                    or watched.isAncestorOf(self._anchor)
                ):
                    if (
                        self.is_visible()
                        and self._anchor.isVisible()
                        and not self._anchor.visibleRegion().isEmpty()
                    ):
                        self.show_for(self._anchor)
                    else:
                        self.hide_bubble()
        return False


def install_hover_bubbles(app: QApplication | None = None) -> HoverBubbleManager | None:
    """Idempotently install the shared `HoverBubbleManager` on `QApplication.instance()`."""
    qapp = app or QApplication.instance()
    if not isinstance(qapp, QApplication) or not isValid(qapp):
        return None
    existing = qapp.findChildren(
        HoverBubbleManager, options=Qt.FindChildOption.FindDirectChildrenOnly
    )
    if existing:
        return existing[0]
    return HoverBubbleManager(qapp)


def active_hover_bubble() -> _HoverBubble | None:
    """Return the currently visible `_HoverBubble` widget, or `None` if hidden."""
    qapp = QApplication.instance()
    if not isinstance(qapp, QApplication) or not isValid(qapp):
        return None
    existing = qapp.findChildren(
        HoverBubbleManager, options=Qt.FindChildOption.FindDirectChildrenOnly
    )
    if not existing:
        return None
    mgr = existing[0]
    bubble = mgr.bubble
    return bubble if (bubble is not None and bubble.isVisible()) else None


class MacPushButton(_KeyboardFocusMixin, QPushButton):
    """Native-styled QPushButton whose QSS focus ring appears only on keyboard focus."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._keyboard_focus = False
        self.setProperty("keyboardFocus", False)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)

    def _sync_keyboard_focus_property(self) -> None:
        active = bool(self._keyboard_focus)
        if self.property("keyboardFocus") != active:
            self.setProperty("keyboardFocus", active)
            style = self.style()
            if style is not None:
                style.unpolish(self)
                style.polish(self)
            self.update()

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self._sync_keyboard_focus_property()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self._sync_keyboard_focus_property()

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        self._sync_keyboard_focus_property()


class CapsuleSwitch(_KeyboardFocusMixin, QCheckBox):
    """Measured macOS 36×16 capsule switch (`QCheckBox` subclass) with reduced-motion support."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._light: bool | None = None
        self._keyboard_focus = False
        self._progress = 1.0 if self.isChecked() else 0.0
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)
        self.destroyed.connect(self._anim.stop)

    @property
    def knob_progress(self) -> float:
        return self._progress

    def set_light(self, light: bool | None = None) -> None:
        self._light = None if light is None else bool(light)
        self.update()

    def _on_anim_value(self, value) -> None:
        if not isValid(self):
            return
        self._progress = float(value)
        self.update()

    def _animate_to_state(self, checked: bool) -> None:
        target = 1.0 if checked else 0.0
        duration = transition_duration_ms()
        if duration <= 0 or not self.isVisible() or self.signalsBlocked():
            if isValid(self._anim):
                self._anim.stop()
                self._anim.setDuration(duration)
            if self._progress != target:
                self._progress = target
                self.update()
            return
        if (
            self._anim.state() == QAbstractAnimation.State.Running
            and self._anim.endValue() == target
            and self._anim.duration() == duration
        ):
            return
        if self._anim.state() != QAbstractAnimation.State.Running and self._progress == target:
            self._anim.setDuration(duration)
            return
        self._anim.stop()
        self._anim.setDuration(duration)
        self._anim.setStartValue(float(self._progress))
        self._anim.setEndValue(target)
        self._anim.start()

    def checkStateSet(self) -> None:
        super().checkStateSet()
        self._animate_to_state(self.isChecked())

    def nextCheckState(self) -> None:
        super().nextCheckState()
        self._animate_to_state(self.isChecked())

    def setCheckState(self, state: Qt.CheckState) -> None:
        super().setCheckState(state)
        self._animate_to_state(self.isChecked())

    def hideEvent(self, event) -> None:
        if isValid(self._anim):
            self._anim.stop()
        self._progress = 1.0 if self.isChecked() else 0.0
        super().hideEvent(event)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def sizeHint(self) -> QSize:
        sw = int(MATERIAL_METRICS["switchWidth"])
        sh = int(MATERIAL_METRICS["switchHeight"])
        gap = int(MATERIAL_METRICS["controlGap"])
        pad = int(MATERIAL_METRICS["focusRingWidth"]) + 1
        fm = QFontMetricsF(self.font())
        label = self.text()
        if label:
            text_w = math.ceil(fm.size(int(Qt.TextFlag.TextShowMnemonic), label).width())
            width = pad + sw + gap + text_w + 2
        else:
            width = pad + sw + pad
        height = max(sh + 2 * pad, math.ceil(fm.height()) + 4)
        return QSize(width, height)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event) -> None:
        light = resolved_widget_light(self, self._light)
        tokens = material_tokens(light)
        sw = float(MATERIAL_METRICS["switchWidth"])
        sh = float(MATERIAL_METRICS["switchHeight"])
        inset = float(MATERIAL_METRICS["switchInset"])
        kw = float(MATERIAL_METRICS["switchKnobWidth"])
        kh = float(MATERIAL_METRICS["switchKnobHeight"])
        gap = float(MATERIAL_METRICS["controlGap"])
        ring = float(MATERIAL_METRICS["focusRingWidth"])
        disabled_opacity = float(MATERIAL_METRICS["controlDisabledOpacity"])
        pad = ring + 1.0

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if not self.isEnabled():
                painter.setOpacity(disabled_opacity)

            track = QRectF(pad, (self.height() - sh) * 0.5, sw, sh)
            track_inner = track.adjusted(0.5, 0.5, -0.5, -0.5)
            inner_r = track_inner.height() * 0.5

            fill_color = blend_colors(tokens["switchOff"], tokens["accent"], self._progress)
            edge_color = blend_colors(tokens["switchEdge"], tokens["accent"], self._progress)
            if self.isDown() and self.isEnabled():
                fill_color = fill_color.darker(106 if light else 112)

            painter.setBrush(fill_color)
            painter.setPen(QPen(edge_color, 1.0))
            painter.drawRoundedRect(track_inner, inner_r, inner_r)

            travel = max(0.0, sw - 2.0 * inset - kw)
            knob_rect = QRectF(
                track.left() + inset + self._progress * travel,
                track.top() + inset,
                kw,
                kh,
            )
            knob_r = kh * 0.5

            painter.save()
            track_clip = QPainterPath()
            track_clip.addRoundedRect(track, sh * 0.5, sh * 0.5)
            painter.setClipPath(track_clip)
            shadow_color = QColor(tokens["shadowBase"])
            shadow_color.setAlphaF(0.16)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shadow_color)
            painter.drawRoundedRect(knob_rect.translated(0.0, 0.8), knob_r, knob_r)
            painter.restore()

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tokens["switchKnob"]))
            painter.drawRoundedRect(knob_rect, knob_r, knob_r)

            if self.hasFocus() and self._keyboard_focus:
                halo = track.adjusted(-1.5, -1.5, 1.5, 1.5)
                halo_r = sh * 0.5 + 1.5
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(tokens["accent"]), ring))
                painter.drawRoundedRect(halo, halo_r, halo_r)

            painter.setOpacity(1.0)
            label = self.text()
            if label:
                text_x = track.right() + gap
                text_rect = QRectF(
                    text_x,
                    0.0,
                    max(0.0, float(self.width()) - text_x),
                    float(self.height()),
                )
                painter.setFont(self.font())
                painter.setPen(QColor(tokens["label"] if self.isEnabled() else tokens["tertiary"]))
                painter.drawText(
                    text_rect,
                    int(
                        Qt.AlignmentFlag.AlignLeft
                        | Qt.AlignmentFlag.AlignVCenter
                        | Qt.TextFlag.TextShowMnemonic
                    ),
                    label,
                )
        finally:
            painter.end()


class MacComboBox(QComboBox):
    """Native-styled QComboBox replacing Qt's beveled drop-down box with a crisp chevron."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._light: bool | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)

    def set_light(self, light: bool | None = None) -> None:
        self._light = None if light is None else bool(light)
        self.update()

    def _minimum_popup_width(self) -> int:
        view = self.view()
        fm = QFontMetricsF(view.font() if view is not None else self.font())
        widest_text = max(
            (math.ceil(fm.horizontalAdvance(self.itemText(i))) for i in range(self.count())),
            default=0,
        )
        # Account for macOS checkmark column (~28 px), item horizontal padding (24 px), and borders.
        return max(self.width(), widest_text + 56)

    def showPopup(self) -> None:
        view = self.view()
        if view is not None:
            min_w = self._minimum_popup_width()
            view.setMinimumWidth(min_w)
            container = view.parentWidget()
            if container is not None and container is not self:
                container.setMinimumWidth(min_w)
        super().showPopup()

    def event(self, event):
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and self.hasFocus()
            and self.isEnabled()
            and event.key() == Qt.Key.Key_Space
            and (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier) == Qt.KeyboardModifier.NoModifier
        ):
            event.accept()
            return True
        return super().event(event)

    def mousePressEvent(self, event) -> None:
        if (
            self.isEditable()
            and self.isEnabled()
            and event.button() == Qt.MouseButton.LeftButton
            and event.position().x() >= self.width() - 22
        ):
            view = self.view()
            if view is not None and view.isVisible():
                self.hidePopup()
            else:
                self.showPopup()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        tokens = material_tokens(resolved_widget_light(self, self._light))
        if not self.isEnabled():
            ink = QColor(tokens["tertiary"])
        elif self.underMouse() or self.view().isVisible():
            ink = QColor(tokens["label"])
        else:
            ink = QColor(tokens["secondary"])

        cx = float(self.width()) - 10.5
        cy = float(self.height()) * 0.5 + 0.25
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pen = QPen(
                ink,
                1.5,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            painter.setPen(pen)
            painter.drawPolyline(
                [
                    QPointF(cx - 3.5, cy - 1.75),
                    QPointF(cx, cy + 1.75),
                    QPointF(cx + 3.5, cy - 1.75),
                ]
            )
        finally:
            painter.end()


def _paint_spinbox_steppers(widget: QAbstractSpinBox, explicit_light: bool | None) -> None:
    if widget.buttonSymbols() == QAbstractSpinBox.ButtonSymbols.NoButtons:
        return
    tokens = material_tokens(resolved_widget_light(widget, explicit_light))
    width = float(widget.width())
    height = float(widget.height())
    sep_x = width - 18.0
    if sep_x <= 4.0:
        return

    option = QStyleOptionSpinBox()
    widget.initStyleOption(option)
    painter = QPainter(widget)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        painter.setPen(QPen(QColor(tokens["hairline"]), 1.0))
        painter.drawLine(QPointF(sep_x, 4.0), QPointF(sep_x, max(4.0, height - 4.0)))

        cx = sep_x + 9.0
        hovered = widget.isEnabled() and widget.underMouse()
        for direction, cy, flag in (
            (-1.0, height * 0.34, widget.StepEnabledFlag.StepUpEnabled),
            (1.0, height * 0.66, widget.StepEnabledFlag.StepDownEnabled),
        ):
            enabled = widget.isEnabled() and bool(option.stepEnabled & flag)
            if not enabled:
                ink = QColor(tokens["tertiary"])
            elif hovered:
                ink = QColor(tokens["label"])
            else:
                ink = QColor(tokens["secondary"])
            pen = QPen(
                ink,
                1.5,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            painter.setPen(pen)
            painter.drawPolyline(
                [
                    QPointF(cx - 2.8, cy - direction * 1.4),
                    QPointF(cx, cy + direction * 1.4),
                    QPointF(cx + 2.8, cy - direction * 1.4),
                ]
            )
    finally:
        painter.end()


class MacDoubleSpinBox(QDoubleSpinBox):
    """Native-styled QDoubleSpinBox with a hairline divider and crisp stepper chevrons."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._light: bool | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)

    def set_light(self, light: bool | None = None) -> None:
        self._light = None if light is None else bool(light)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spinbox_steppers(self, self._light)


class MacSpinBox(QSpinBox):
    """Native-styled QSpinBox with a hairline divider and crisp stepper chevrons."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._light: bool | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)

    def set_light(self, light: bool | None = None) -> None:
        self._light = None if light is None else bool(light)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spinbox_steppers(self, self._light)


def native_controls_qss(tokens: dict[str, str]) -> str:
    """Return shared QSS for native macOS buttons, combos, spinboxes, segments, sliders, and focus rings."""
    radius = int(MATERIAL_METRICS["controlRadius"])
    small_radius = int(MATERIAL_METRICS["controlRadiusSmall"])
    seg_outer = int(MATERIAL_METRICS["segmentOuterRadius"])
    seg_inner = int(MATERIAL_METRICS["segmentInnerRadius"])
    ring = int(MATERIAL_METRICS["focusRingWidth"])
    ring_delta = max(0, ring - 1)
    btn_focus_v = max(0, 3 - ring_delta)
    btn_focus_h = max(0, 8 - ring_delta)
    seg_focus_v = max(0, 1 - ring_delta)
    seg_focus_h = max(0, 10 - ring_delta)
    groove_h = int(MATERIAL_METRICS["segmentPadding"])
    groove_r = max(1, groove_h // 2)
    knob_size = int(MATERIAL_METRICS["switchKnobHeight"])
    knob_margin = -(knob_size - groove_h) // 2
    return f"""
QPushButton {{
    background: {tokens['control']};
    border: 1px solid {tokens['hairline']};
    border-radius: {radius}px;
    color: {tokens['label']};
    padding: 3px 8px;
}}
QComboBox, QAbstractSpinBox {{
    background: {tokens['control']};
    border: 1px solid {tokens['hairline']};
    border-radius: {small_radius}px;
    color: {tokens['label']};
    padding: 3px 8px;
}}
MacComboBox {{
    padding: 3px 24px 3px 8px;
}}
MacComboBox QLineEdit {{
    background: transparent;
    border: none;
    color: {tokens['label']};
    padding: 0px;
    margin-right: 18px;
}}
MacDoubleSpinBox, MacSpinBox {{
    padding: 2px 22px 2px 8px;
}}
MacDoubleSpinBox[buttonSymbols="2"],
MacDoubleSpinBox[buttonSymbols="NoButtons"],
MacSpinBox[buttonSymbols="2"],
MacSpinBox[buttonSymbols="NoButtons"] {{
    padding: 2px 8px;
}}
QPushButton:hover, QComboBox:hover, QAbstractSpinBox:hover {{
    background: {tokens['hover']};
}}
QPushButton:pressed, QPushButton:checked {{
    background: {tokens['active']};
}}
QPushButton:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{
    color: {tokens['tertiary']};
}}
MacComboBox::drop-down {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 0px;
    border: none;
    background: transparent;
}}
MacComboBox::down-arrow,
MacDoubleSpinBox::up-arrow,
MacDoubleSpinBox::down-arrow,
MacSpinBox::up-arrow,
MacSpinBox::down-arrow {{
    image: none;
    width: 0px;
    height: 0px;
    border: none;
}}
MacDoubleSpinBox::up-button,
MacDoubleSpinBox::down-button,
MacSpinBox::up-button,
MacSpinBox::down-button {{
    subcontrol-origin: border;
    width: 18px;
    border: none;
    background: transparent;
}}
MacDoubleSpinBox[buttonSymbols="2"]::up-button,
MacDoubleSpinBox[buttonSymbols="2"]::down-button,
MacDoubleSpinBox[buttonSymbols="NoButtons"]::up-button,
MacDoubleSpinBox[buttonSymbols="NoButtons"]::down-button,
MacSpinBox[buttonSymbols="2"]::up-button,
MacSpinBox[buttonSymbols="2"]::down-button,
MacSpinBox[buttonSymbols="NoButtons"]::up-button,
MacSpinBox[buttonSymbols="NoButtons"]::down-button {{
    width: 0px;
    height: 0px;
}}
QComboBox QAbstractItemView {{
    background: {tokens['elevated']};
    color: {tokens['label']};
    border: 1px solid {tokens['hairline']};
    border-radius: {small_radius}px;
    selection-background-color: {tokens['accent']};
    selection-color: {tokens['primaryInk']};
    outline: none;
    padding: 2px;
}}
QComboBox QAbstractItemView::item {{
    padding: 4px 12px;
    min-height: 22px;
}}
QFrame[segmentContainer="true"],
QFrame#segment {{
    background: {tokens['control']};
    border: 1px solid {tokens['hairline']};
    border-radius: {seg_outer}px;
}}
QPushButton[segment="true"] {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: {seg_inner}px;
    color: {tokens['secondary']};
    padding: 1px 10px;
}}
QPushButton[segment="true"]:hover:!checked {{
    background: {tokens['hover']};
    color: {tokens['label']};
}}
QPushButton[segment="true"]:checked {{
    background: {tokens['elevated']};
    border: 1px solid {tokens['hairline']};
    color: {tokens['label']};
}}
QPushButton[accent="primary"] {{
    background: {tokens['primaryFill']};
    border: 1px solid {tokens['primaryEdge']};
    color: {tokens['primaryInk']};
    font-weight: 600;
}}
QPushButton[accent="primary"]:hover {{
    background: {tokens['primaryHover']};
}}
QPushButton[accent="primary"]:pressed {{
    background: {tokens['primaryPressed']};
}}
QPushButton[accent="primary"]:disabled {{
    background: {tokens['control']};
    border: 1px solid {tokens['hairline']};
    color: {tokens['tertiary']};
}}
QSlider::groove:horizontal {{
    height: {groove_h}px;
    background: {tokens['meterEdge']};
    border-radius: {groove_r}px;
}}
QSlider::sub-page:horizontal {{
    background: {tokens['secondary']};
    border-radius: {groove_r}px;
}}
QSlider::handle:horizontal {{
    width: {knob_size}px;
    height: {knob_size}px;
    margin: {knob_margin}px 0;
    border: 1px solid {tokens['switchEdge']};
    border-radius: {small_radius}px;
    background: {tokens['switchKnob']};
}}
QSlider::handle:horizontal:hover {{
    border-color: {tokens['secondary']};
}}
QSlider::handle:horizontal:focus,
QPushButton:focus,
QPushButton[segment="true"]:focus,
QPushButton[accent="primary"]:focus,
QComboBox:focus,
QAbstractSpinBox:focus {{
    border: {ring}px solid {tokens['accent']};
}}
MacPushButton:focus {{
    border: 1px solid {tokens['hairline']};
    padding: 3px 8px;
}}
MacPushButton[segment="true"]:focus {{
    border: 1px solid transparent;
    padding: 1px 10px;
}}
MacPushButton[segment="true"]:checked:focus {{
    border: 1px solid {tokens['hairline']};
    padding: 1px 10px;
}}
MacPushButton[accent="primary"]:focus {{
    border: 1px solid {tokens['primaryEdge']};
    padding: 3px 8px;
}}
MacPushButton[keyboardFocus="true"]:focus,
MacPushButton[accent="primary"][keyboardFocus="true"]:focus {{
    border: {ring}px solid {tokens['accent']};
    padding: {btn_focus_v}px {btn_focus_h}px;
}}
MacPushButton[segment="true"][keyboardFocus="true"]:focus,
MacPushButton[segment="true"][keyboardFocus="true"]:checked:focus {{
    border: {ring}px solid {tokens['accent']};
    padding: {seg_focus_v}px {seg_focus_h}px;
}}
CapsuleSwitch {{
    background: transparent;
    border: none;
    padding: 0px;
}}
"""
