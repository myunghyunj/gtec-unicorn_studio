"""Compact viewer toolbar buttons and window-title policy, re-exporting `eeg_controls`."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QEvent, QObject, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QToolButton
from shiboken6 import isValid

from eeg_controls import (
    CapsuleSwitch,
    HoverBubbleManager,
    MacComboBox,
    MacDoubleSpinBox,
    MacPushButton,
    MacSpinBox,
    _HoverBubble,
    _KeyboardFocusMixin,
    active_hover_bubble,
    install_hover_bubbles,
    native_controls_qss,
)
from eeg_glass import resolved_widget_light
from eeg_materials import MATERIAL_METRICS, material_tokens


__all__ = [
    "CapsuleSwitch",
    "HoverBubbleManager",
    "MacComboBox",
    "MacDoubleSpinBox",
    "MacPushButton",
    "MacSpinBox",
    "ToolbarButton",
    "_HoverBubble",
    "active_hover_bubble",
    "install_hover_bubbles",
    "native_controls_qss",
    "use_content_window_title",
]


class _ContentTitle(QObject):
    """Let the content header name the window and keep AppKit's standard buttons."""

    def eventFilter(self, window, event):
        if event.type() in (
            QEvent.Type.Show,
            QEvent.Type.WinIdChange,
            QEvent.Type.WindowStateChange,
        ):
            # A new NSView can receive WinIdChange before AppKit attaches it.
            if not self.apply():
                QTimer.singleShot(0, self, self.apply)
        return False

    def apply(self):
        window = self.parent()
        if window is None or not isValid(window):
            return False
        # Reading an existing native ID avoids creating a window during teardown.
        native_id = window.internalWinId() if window.isVisible() else 0
        if not native_id:
            return False
        try:
            import AppKit
            import objc
        except ImportError:
            return False
        view = objc.objc_object(c_void_p=int(native_id))
        if view is None:
            return False
        native = view.window()
        if native is None:
            return False
        if native.titleVisibility() != AppKit.NSWindowTitleHidden:
            # The complete NSWindow.title remains available to Window menus and VoiceOver.
            native.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        return True


def use_content_window_title(window):
    if QApplication.platformName() != "cocoa":
        return
    existing = window.findChildren(
        _ContentTitle, options=Qt.FindChildOption.FindDirectChildrenOnly
    )
    if existing:
        policy = existing[0]
    else:
        policy = _ContentTitle(window)
        window.installEventFilter(policy)
    if window.isVisible():
        policy.apply()


_GLYPHS = {
    "record.circle": '<circle cx="8" cy="8" r="6.5"/><circle fill="white" stroke="none" cx="8" cy="8" r="3.7"/>',
    "arrow.down": '<path d="M8 2.2v11.1M3.8 9.2 8 13.4l4.2-4.2"/>',
    "stop.fill": '<rect x="2.3" y="2.3" width="11.4" height="11.4" rx="1.5" stroke="none" fill="white"/>',
    "pause.fill": '<g stroke="none" fill="white"><rect x="3.7" y="2.1" width="3" height="11.8" rx=".8"/>'
    '<rect x="9.3" y="2.1" width="3" height="11.8" rx=".8"/></g>',
    "play.fill": '<path stroke="none" fill="white" d="M4 2.1q0-.7.7-.3l9 5.6q.8.6 0 1.2l-9 5.6q-.7.4-.7-.4Z"/>',
    "eye": '<path d="M.9 8Q4.2 3.2 8 3.2T15.1 8Q12 12.8 8 12.8T.9 8Z"/><circle cx="8" cy="8" r="2.1"/>',
    "eye.slash": '<path d="M1.2 8q1.5-2.3 3.2-3.4m3-1.3q4.5-.5 7.5 4.7-1 1.4-2.2 2.6'
    'M10.1 12.4q-5.2 2-8.9-4.4M6.4 6.6a2.15 2.15 0 0 0 3.1 3M1.8 1.8l12.4 12.4"/>',
    "gearshape": '<path d="m6.7 1.2 2.6 0 .35 1.65 1.2.55 1.4-.9 1.65 1.95-.96 1.32.34 1.32'
    " 1.58.6-.35 2.55-1.67.12-.77 1.07.55 1.58-2.26 1.26-1.12-1.2-1.37 0-1.1 1.2"
    '-2.26-1.26.52-1.58-.78-1.07-1.65-.12L.87 7.68l1.58-.6.32-1.3-.95-1.33'
    ' 1.66-1.95 1.41.9 1.43-.55Z"/><circle cx="8" cy="8" r="2.25"/>',
    "circle.lefthalf.filled": '<circle cx="8" cy="8" r="5.5"/><path fill="white" stroke="none" d="M8 2.5a5.5 5.5 0 0 0 0 11z"/>',
    "sun.max": '<circle cx="8" cy="8" r="2.8"/><path d="M8 1v1.5m0 11V15M1 8h1.5m11 0H15'
    'M3.1 3.1l1.1 1.1m7.6 7.6 1.1 1.1m0-9.8-1.1 1.1m-7.6 7.6-1.1 1.1"/>',
    "moon": '<path d="M13.8 10.1A5.9 5.9 0 0 1 5.9 2.2a6.05 6.05 0 1 0 7.9 7.9Z"/>',
}


@lru_cache(maxsize=64)
def _toolbar_icon(symbol, light, cocoa):
    tokens = material_tokens(light)
    icon_px = int(MATERIAL_METRICS["toolbarIconSize"])
    native = QIcon.fromTheme(symbol) if cocoa else QIcon()
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{icon_px}" height="{icon_px}" viewBox="0 0 16 16"'
        f' fill="none" stroke="white" stroke-width="1.35" stroke-linecap="round"'
        f' stroke-linejoin="round">{_GLYPHS[symbol]}</svg>'
    )
    fallback = QSvgRenderer(QByteArray(svg.encode()))
    result = QIcon()
    for ratio in (1, 2, 3):
        normal = tokens["record"] if symbol in ("record.circle", "stop.fill") else tokens["label"]
        for mode, color in (
            (QIcon.Mode.Normal, normal),
            (QIcon.Mode.Disabled, tokens["tertiary"]),
        ):
            tile = QPixmap(icon_px * ratio, icon_px * ratio)
            tile.setDevicePixelRatio(ratio)
            tile.fill(Qt.GlobalColor.transparent)
            painter = QPainter(tile)
            try:
                if native.isNull():
                    fallback.render(painter, QRectF(0, 0, icon_px, icon_px))
                else:
                    native.paint(painter, QRect(0, 0, icon_px, icon_px))
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                painter.fillRect(QRect(0, 0, icon_px, icon_px), QColor(color))
            finally:
                painter.end()
            result.addPixmap(tile, mode)
    return result


class ToolbarButton(_KeyboardFocusMixin, QToolButton):
    """An icon-only action, optionally with a separate action label when checked."""

    def __init__(
        self,
        symbol,
        label,
        *,
        checked_symbol=None,
        checked_label=None,
        shortcut_hint=None,
        hover_bubble: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        install_hover_bubbles()
        if symbol not in _GLYPHS or (checked_symbol is not None and checked_symbol not in _GLYPHS):
            raise ValueError("Unsupported viewer toolbar symbol")
        self._symbol, self._checked_symbol = symbol, checked_symbol
        self._label, self._checked_label = label, checked_label
        self._shortcut_hint = shortcut_hint
        self._hover_bubble = ""
        self._light = None
        self._keyboard_focus = False
        self._painted_light = None
        self._painted_cocoa = None
        self._icon_sync_pending = False
        self.symbol = None
        icon_px = int(MATERIAL_METRICS["toolbarIconSize"])
        self.setFixedSize(
            int(MATERIAL_METRICS["toolbarIconBoxWidth"]),
            int(MATERIAL_METRICS["controlHeightLarge"]),
        )
        self.setIconSize(QSize(icon_px, icon_px))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setProperty("hoverBubbleEnabled", True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.setCheckable(checked_label is not None or checked_symbol is not None)
        self.toggled.connect(self._update_action)
        self.set_hover_bubble(hover_bubble)
        self._update_action()

    @property
    def hover_bubble_text(self) -> str:
        if not self._hover_bubble:
            return ""
        return (
            f"{self._hover_bubble} ({self._shortcut_hint})"
            if self._shortcut_hint
            else self._hover_bubble
        )

    @property
    def hover_bubble_widget(self) -> _HoverBubble | None:
        bubble = active_hover_bubble()
        return bubble if (bubble is not None and bubble.anchor is self) else None

    def is_hover_bubble_visible(self) -> bool:
        return self.hover_bubble_widget is not None

    def set_hover_bubble(self, text: str | None) -> None:
        self._hover_bubble = (text or "").strip()
        formatted = self.hover_bubble_text
        self.setProperty("hoverBubble", formatted if formatted else None)
        if self.is_hover_bubble_visible():
            mgr = install_hover_bubbles()
            if mgr is not None:
                mgr.show_for(self)

    def hide_hover_bubble(self) -> None:
        mgr = install_hover_bubbles()
        if mgr is not None and mgr.anchor is self:
            mgr.hide_bubble()

    def set_symbol(self, symbol):
        if symbol not in _GLYPHS:
            raise ValueError(f"Unsupported viewer toolbar symbol {symbol!r}")
        self._symbol = symbol
        self._update_icon()

    def set_light(self, light):
        """Keep custom glyphs in sync with the viewer, including under styled parents."""
        self._light = None if light is None else bool(light)
        self._update_icon()
        if self.is_hover_bubble_visible():
            mgr = install_hover_bubbles()
            if mgr is not None:
                mgr.show_for(self)

    def _resolved_light(self):
        return resolved_widget_light(self, self._light)

    def _current_symbol(self):
        return (
            self._checked_symbol
            if self.isChecked() and self._checked_symbol
            else self._symbol
        )

    def checkStateSet(self):
        super().checkStateSet()
        self._update_action()

    def nextCheckState(self):
        super().nextCheckState()
        self._update_action()

    def _update_action(self):
        label = self._checked_label if self.isChecked() and self._checked_label else self._label
        tooltip = f"{label} ({self._shortcut_hint})" if self._shortcut_hint else label
        if self.accessibleName() != label:
            self.setAccessibleName(label)
        if self.toolTip() != tooltip:
            self.setToolTip(tooltip)
        self._update_icon()

    def _update_icon(self):
        symbol = self._current_symbol()
        light = self._resolved_light()
        cocoa = QApplication.platformName() == "cocoa"
        if (
            self.symbol == symbol
            and self._painted_light == light
            and self._painted_cocoa == cocoa
            and not self.icon().isNull()
        ):
            return
        self.symbol = symbol
        self._painted_light = light
        self._painted_cocoa = cocoa
        self._colors = material_tokens(light)
        self.setIcon(_toolbar_icon(self.symbol, light, cocoa))
        self.update()

    def _sync_deferred_icon(self):
        self._icon_sync_pending = False
        if not isValid(self):
            return
        self._update_icon()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
        ) and hasattr(self, "_symbol"):
            self._update_icon()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not event.isAutoRepeat():
                self.click()
            event.accept()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        light = self._resolved_light()
        symbol = self._current_symbol()
        cocoa = QApplication.platformName() == "cocoa"
        if light != self._painted_light or symbol != self.symbol or cocoa != self._painted_cocoa:
            colors = material_tokens(light)
            icon = _toolbar_icon(symbol, light, cocoa)
            if not self._icon_sync_pending:
                self._icon_sync_pending = True
                QTimer.singleShot(0, self, self._sync_deferred_icon)
        else:
            colors = self._colors
            icon = self.icon()
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            frame = QRectF(self.rect()).adjusted(1.25, 1.25, -1.25, -1.25)
            selected = self.isChecked() or self.isDown()
            hover = self.isEnabled() and self.underMouse()
            focus = self.hasFocus() and self._keyboard_focus
            painter.setBrush(
                QColor(colors["active" if selected else "hover"])
                if selected or hover
                else Qt.BrushStyle.NoBrush
            )
            if focus:
                painter.setPen(
                    QPen(QColor(colors["accent"]), float(MATERIAL_METRICS["focusRingWidth"]))
                )
            elif selected:
                painter.setPen(QPen(QColor(colors["hairline"]), 1.0))
            else:
                painter.setPen(Qt.PenStyle.NoPen)
            radius = float(MATERIAL_METRICS["controlRadius"])
            painter.drawRoundedRect(frame, radius, radius)
            mode = QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled
            icon_px = int(MATERIAL_METRICS["toolbarIconSize"])
            glyph = QRect(
                (self.width() - icon_px) // 2,
                (self.height() - icon_px) // 2,
                icon_px,
                icon_px,
            )
            icon.paint(painter, glyph, Qt.AlignmentFlag.AlignCenter, mode)
        finally:
            painter.end()
