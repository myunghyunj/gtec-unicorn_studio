"""Reusable workspace shell styles, inspector cards, battery indicator, and settings dialog."""

from __future__ import annotations

import math
import threading

from PySide6.QtCore import QObject, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from eeg_materials import MATERIAL_METRICS, material_tokens
from eeg_toolbar import (
    MacComboBox,
    MacDoubleSpinBox,
    MacPushButton,
    ToolbarButton,
    native_controls_qss,
)
from eeg_typography import apply_viewer_font, mono_font, ui_font
from eeg_updates import (
    APP_DISPLAY_NAME,
    SUMMARY_NOTE_LIMIT,
    UpdateCheckSession,
    bundled_release_note_items,
    installed_version,
)


APPEARANCE_MODES = {
    "system": Qt.ColorScheme.Unknown,
    "light": Qt.ColorScheme.Light,
    "dark": Qt.ColorScheme.Dark,
}

BATTERY_HOLD_SECONDS = 10.0

__all__ = [
    "APPEARANCE_MODES",
    "AppearanceButton",
    "BATTERY_HOLD_SECONDS",
    "BatteryIcon",
    "DeviceInspector",
    "UpdateCheckDialog",
    "ViewerSettings",
    "_ActivePageStack",
    "_ElidingLabel",
    "available_screen_geometry",
    "label",
    "reading",
    "section",
    "shell_style",
]


def available_screen_geometry(widget) -> QRect:
    """Return available geometry for widget's screen, falling back safely if headless."""
    screen = (widget.screen() if widget is not None else None) or QApplication.primaryScreen()
    return screen.availableGeometry() if screen is not None else QRect(0, 0, 1440, 900)


def shell_style(t):
    m = MATERIAL_METRICS
    mac_button_layout = int(QDialogButtonBox.ButtonLayout.MacLayout.value)
    ring_delta = max(0, int(m["focusRingWidth"]) - 1)
    compact_seg_focus_v = max(0, 1 - ring_delta)
    compact_seg_focus_h = max(0, 6 - ring_delta)
    return native_controls_qss(t) + f"""
QWidget#workspace, QDialog#viewerSettings, QDialog#updateCheckDialog {{ background: {t['canvas']}; }}
QWidget#workspace QLabel {{ background: transparent; border: none; color: {t['label']}; }}
QDialog#viewerSettings QLabel, QDialog#updateCheckDialog QLabel, QCheckBox {{ color: {t['label']}; }}
QWidget#workspace QLabel[role="secondary"], QDialog#viewerSettings QLabel[role="secondary"], QDialog#updateCheckDialog QLabel[role="secondary"] {{
    color: {t['secondary']}; font-size: 11px;
}}
QDialog#updateCheckDialog QLabel[role="body"] {{
    color: {t['secondary']}; font-size: 12px;
}}
QDialog#updateCheckDialog QFrame#updateEntriesBox {{
    background: {t['panel']};
    border: 1px solid {t['hairline']};
    border-radius: {m['controlRadius']}px;
}}
QDialog#updateCheckDialog QScrollArea#updateEntriesScroll,
QDialog#updateCheckDialog QWidget#updateEntriesViewport,
QDialog#updateCheckDialog QWidget#updateEntriesContent {{
    border: none;
    background: transparent;
}}
QDialog#updateCheckDialog MacPushButton[linkButton="true"] {{
    border: none;
    background: transparent;
    color: {t['accent']};
    padding: 2px 4px;
    min-height: 20px;
    font-weight: 500;
}}
QDialog#updateCheckDialog MacPushButton[linkButton="true"]:hover {{
    background: {t['hover']};
    border-radius: {m['controlRadiusSmall']}px;
}}
QWidget#workspace QLabel[role="error"] {{
    color: {t['offlineInk']}; font-weight: 600; font-size: 11px;
}}
QWidget#workspace QLabel[role="section"] {{ font-size: 13px; font-weight: 600; }}
QWidget#workspace QLabel#connectionStatus {{
    color: {t['badgeInk']};
    background: {t['badgeFill']};
    border-radius: {m['pillRadius']}px;
    padding: 0px 9px;
    font-weight: 600;
    font-size: 11px;
}}
QWidget#workspace QLabel#connectionStatus[tone="online"] {{
    color: {t['onlineInk']}; background: {t['onlineFill']};
}}
QWidget#workspace QLabel#connectionStatus[tone="offline"] {{
    color: {t['offlineInk']}; background: {t['offlineFill']};
}}
QWidget#workspace QLabel#connectionStatus[tone="replay"] {{
    color: {t['replayInk']}; background: {t['replayFill']};
}}
QFrame#panel {{ border: none; background: transparent; }}
QFrame#inspectorRule {{ border: none; background: {t['hairline']}; }}
QScrollArea#inspector, QWidget#inspectorViewport, QWidget#inspectorContents {{
    border: none; background: transparent;
}}
MacDoubleSpinBox#rawGainValue {{ border-radius: {m['controlRadiusSmall']}px; }}
QWidget#workspaceStatusBar QPushButton {{
    border-radius: {m['controlRadiusSmall']}px;
    padding: 0px 9px;
    min-height: {m['pillHeight'] - 2}px;
    max-height: {m['pillHeight'] - 2}px;
}}
QFrame#viewSegment[compactSegments="true"] QPushButton[segment="true"],
QFrame#viewSegment[compactSegments="true"] MacPushButton[segment="true"]:focus,
QFrame#viewSegment[compactSegments="true"] MacPushButton[segment="true"]:checked:focus {{
    padding: 1px 6px;
}}
QFrame#viewSegment[compactSegments="true"] MacPushButton[segment="true"][keyboardFocus="true"]:focus,
QFrame#viewSegment[compactSegments="true"] MacPushButton[segment="true"][keyboardFocus="true"]:checked:focus {{
    padding: {compact_seg_focus_v}px {compact_seg_focus_h}px;
}}
QDialog#viewerSettings QDialogButtonBox {{
    button-layout: {mac_button_layout};
}}
"""


def label(text, role=""):
    item = QLabel(text)
    item.setProperty("role", role)
    if role == "measurement":
        item.setFont(mono_font(11))
    return item


def reading(layout, title):
    row = QHBoxLayout()
    row.addWidget(label(title, "secondary"))
    row.addStretch()
    value = label("", "measurement")
    value.setAccessibleName(title)
    row.addWidget(value)
    layout.addLayout(row)
    return value


def section(parent_layout, title):
    card = QFrame()
    card.setObjectName("panel")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(0, 3, 0, 3)
    layout.setSpacing(8)
    if parent_layout.count():
        rule = QFrame()
        rule.setObjectName("inspectorRule")
        rule.setFixedHeight(1)
        layout.addWidget(rule)
    layout.addWidget(label(title, "section"))
    parent_layout.addWidget(card)
    return layout


class _ActivePageStack(QStackedWidget):
    """Stacked container whose size hints reflect only the currently visible page."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentChanged.connect(self._on_current_changed)

    def _on_current_changed(self, _index: int) -> None:
        self.updateGeometry()
        win = self.window()
        if win is not None and win is not self and win.layout() is not None:
            win.layout().invalidate()

    def sizeHint(self) -> QSize:
        current = self.currentWidget()
        if current is None:
            return super().sizeHint()
        hint = current.sizeHint()
        minimum = current.minimumSize()
        return hint.expandedTo(minimum) if hint.isValid() else minimum

    def minimumSizeHint(self) -> QSize:
        current = self.currentWidget()
        if current is None:
            return super().minimumSizeHint()
        hint = current.minimumSizeHint()
        minimum = current.minimumSize()
        return hint.expandedTo(minimum) if hint.isValid() else minimum


class _ElidingLabel(QLabel):
    """Single-line label that shows full text when wide and elides cleanly when tight."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, event) -> None:
        rect = self.contentsRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        text = self.text()
        if not text:
            return
        painter = QPainter(self)
        try:
            painter.setFont(self.font())
            elided = painter.fontMetrics().elidedText(
                text, Qt.TextElideMode.ElideRight, rect.width()
            )
            self.style().drawItemText(
                painter,
                rect,
                int(self.alignment()),
                self.palette(),
                self.isEnabled(),
                elided,
                self.foregroundRole(),
            )
        finally:
            painter.end()


class DeviceInspector(QScrollArea):
    """Fit the floating panel to its content, allowing scrolling on short windows."""

    def sizeHint(self):
        content = self.widget()
        if content is None:
            return super().sizeHint()
        return content.sizeHint()


class BatteryIcon(QWidget):
    def __init__(self):
        super().__init__()
        self.value = None
        self.colors = material_tokens(False)
        self.setFixedSize(26, 16)

    def fill_width(self) -> float:
        """Return rendered inner fill width in px (>= 2.0 px whenever value > 0)."""
        if self.value is None:
            return 0.0
        val = float(self.value)
        if not math.isfinite(val) or val <= 0.0:
            return 0.0
        return max(2.0, min(17.0, val * 0.17))

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            edge = QColor(self.colors["batteryEdge"])
            painter.setPen(QPen(edge, 1.2))
            painter.drawRoundedRect(QRectF(1, 2, 21, 12), 3, 3)
            painter.fillRect(QRectF(23, 6, 2, 4), edge)
            width = self.fill_width()
            if width > 0.0 and self.value is not None:
                val = max(0.0, min(100.0, float(self.value)))
                color = self.colors["batteryLow" if val <= 20 else "batteryReady"]
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(color))
                painter.drawRoundedRect(QRectF(3, 4, width, 8), 1, 1)
        finally:
            painter.end()


class AppearanceButton(ToolbarButton):
    """The nd2wsi toolbar cycles a split circle, sun and crescent."""

    def __init__(self):
        super().__init__("circle.lefthalf.filled", "Appearance")
        self.setObjectName("appearance")
        self.set_mode("system")

    def set_mode(self, mode):
        if mode not in APPEARANCE_MODES:
            mode = "system"
        self.mode = mode
        modes = tuple(APPEARANCE_MODES)
        self.next_mode = modes[(modes.index(mode) + 1) % len(modes)]
        self.set_symbol({"system": "circle.lefthalf.filled", "light": "sun.max", "dark": "moon"}[mode])
        self.setAccessibleName(f"Appearance, {mode.capitalize()}")
        hint = f"Switch to {self.next_mode.capitalize()} appearance"
        self.setAccessibleDescription(hint)
        self.setToolTip(f"{mode.capitalize()} appearance · {hint}")


class ViewerSettings(QDialog):
    def __init__(self, workspace):
        super().__init__(workspace.window_handle)
        apply_viewer_font(self)
        self.workspace = workspace
        self.setObjectName("viewerSettings")
        self.setWindowTitle("Viewer Settings")
        control_h = MATERIAL_METRICS["controlHeight"]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setVerticalSpacing(10)
        form.setHorizontalSpacing(16)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.epoch = self.duration_control("FFT epoch", workspace.epoch_seconds)
        self.span = self.duration_control("Trace window", workspace.seconds)

        self.notch = MacComboBox()
        self.notch.setFixedHeight(control_h)
        self.notch.setAccessibleName("Spectrum notch filter")
        for value in ("off", "50", "60"):
            if value == "off" or float(value) < workspace.fs / 2:
                self.notch.addItem("Off" if value == "off" else f"{value} Hz", value)
        self.notch.setCurrentIndex(max(0, self.notch.findData(workspace.notch)))

        form.addRow("Acquisition", QLabel(f"Unicorn Hybrid Black  ·  8 channels  ·  {workspace.fs:g} Hz (fixed)"))

        self.appearance = MacComboBox()
        self.appearance.setFixedHeight(control_h)
        self.appearance.setAccessibleName("Viewer appearance")
        for mode in APPEARANCE_MODES:
            self.appearance.addItem(mode.capitalize(), mode)
        self.appearance.setCurrentIndex(max(0, self.appearance.findData(workspace.appearance_mode)))

        form.addRow("Appearance", self.appearance)
        form.addRow("Trace window", self.span)
        form.addRow("FFT epoch", self.epoch)

        self.resolution = QLabel()
        self.resolution.setFont(mono_font(11))
        form.addRow("FFT resolution", self.resolution)
        self.epoch.valueChanged.connect(self.update_resolution)
        self.update_resolution(self.epoch.value())
        form.addRow("Spectrum notch", self.notch)

        version_row = QHBoxLayout()
        version_row.setContentsMargins(0, 0, 0, 0)
        version_row.setSpacing(10)
        self.version_label = QLabel(installed_version())
        self.version_label.setFont(mono_font(11))
        version_row.addWidget(self.version_label)
        version_row.addStretch()
        self.check_updates_button = MacPushButton("Check for Updates…")
        self.check_updates_button.setFixedHeight(control_h)
        self.check_updates_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.check_updates_button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        if hasattr(workspace, "open_update_dialog"):
            self.check_updates_button.clicked.connect(lambda: workspace.open_update_dialog())
        version_row.addWidget(self.check_updates_button)
        form.addRow("Version", version_row)
        layout.addLayout(form)

        explanation = QLabel("The notch applies to spectral analysis. Raw traces retain the acquired signal.")
        explanation.setProperty("role", "secondary")
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        divider = QFrame()
        divider.setObjectName("inspectorRule")
        divider.setFixedHeight(1)
        layout.addWidget(divider)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        for btn in buttons.buttons():
            btn.setFixedHeight(control_h)
            btn.setMinimumWidth(76)
            btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            btn.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setProperty("accent", "primary")
            ok_btn.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.set_light(getattr(workspace, "light", False))

    def set_light(self, light):
        for widget in (self.epoch, self.span, self.notch, self.appearance):
            widget.set_light(light)

    def duration_control(self, name, value):
        spin = MacDoubleSpinBox()
        spin.setFixedHeight(MATERIAL_METRICS["controlHeight"])
        spin.setFont(mono_font(12))
        rate = self.workspace.fs
        spin.setRange(max(2, round(.25 * rate)) / rate, self.workspace.buffer.max_seconds)
        spin.setDecimals(3)
        spin.setSingleStep(.25)
        spin.setSuffix(" s")
        spin.setValue(value)
        spin.setAccessibleName(name)
        return spin

    def update_resolution(self, value):
        samples = max(2, round(self.workspace.fs * value))
        self.resolution.setText(f"{self.workspace.fs / samples:.3g} Hz/bin  ·  {samples:,} samples")


class _UpdateCheckBridge(QObject):
    finished = Signal(int, dict)


class _UpdateBadgeIcon(QWidget):
    """28×28 rounded badge painting nd2wsi-viewer's download-to-tray glyph."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(28, 28)
        self.colors = material_tokens(False)
        self.error_state = False

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            bg = self.colors["active" if self.error_state else "primaryFill"]
            fg = self.colors["label" if self.error_state else "primaryInk"]
            radius = float(MATERIAL_METRICS["controlRadius"])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(bg))
            painter.drawRoundedRect(QRectF(0.5, 0.5, 27.0, 27.0), radius, radius)

            pen = QPen(QColor(fg), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # Scaled from 16×16 viewBox centered at (6, 6) inside 28×28
            ox, oy = 6.0, 6.0
            path = QPainterPath()
            path.moveTo(ox + 8.0, oy + 2.5)
            path.lineTo(ox + 8.0, oy + 10.0)
            path.moveTo(ox + 4.75, oy + 6.75)
            path.lineTo(ox + 8.0, oy + 10.0)
            path.lineTo(ox + 11.25, oy + 6.75)
            path.moveTo(ox + 3.5, oy + 13.0)
            path.lineTo(ox + 12.5, oy + 13.0)
            painter.drawPath(path)
        finally:
            painter.end()


class _BulletDot(QWidget):
    """5×5 accent bullet dot matching nd2wsi-viewer's `#update-notice-changes li::before`."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(10, 16)
        self.color = "#0a84ff"

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(self.color))
            painter.drawEllipse(QPointF(4.5, 8.0), 2.5, 2.5)
        finally:
            painter.end()


class UpdateCheckDialog(QDialog):
    """nd2wsi-style manual update check and summarized release-notes dialog."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        session: UpdateCheckSession | None = None,
        light: bool = False,
        auto_check: bool = True,
        notes_only: bool = False,
    ) -> None:
        super().__init__(parent)
        apply_viewer_font(self)
        self.setObjectName("updateCheckDialog")
        self.setWindowTitle(f"{APP_DISPLAY_NAME} — Updates & Release Notes")
        self.setMinimumWidth(420)
        self.resize(450, 340)

        self.session = UpdateCheckSession() if session is None else session
        self._bridge = _UpdateCheckBridge(self)
        self._bridge.finished.connect(self._on_async_result)
        self._request_seq = 0
        self._busy = False
        self._expanded = False
        self._notes_only = bool(notes_only)
        self._token = ""
        self._state = "checking"
        self._note_items: list[dict[str, str]] = []
        self._has_release_url = False
        self._light = bool(light)
        self._bullet_dots: list[_BulletDot] = []
        self._action_buttons: list[MacPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        self.badge_icon = _UpdateBadgeIcon(self)
        head.addWidget(self.badge_icon, 0, Qt.AlignmentFlag.AlignTop)

        head_text = QVBoxLayout()
        head_text.setContentsMargins(0, 0, 0, 0)
        head_text.setSpacing(2)
        self.title_label = QLabel()
        self.title_label.setFont(ui_font(13, QFont.Weight.DemiBold))
        self.title_label.setWordWrap(True)
        self.installed_label = QLabel()
        self.installed_label.setProperty("role", "secondary")
        self.installed_label.setFont(mono_font(11))
        head_text.addWidget(self.title_label)
        head_text.addWidget(self.installed_label)
        head.addLayout(head_text, 1)
        root.addLayout(head)

        self.body_label = QLabel()
        self.body_label.setProperty("role", "body")
        self.body_label.setWordWrap(True)
        root.addWidget(self.body_label)

        self.notes_heading = QLabel("What's new")
        self.notes_heading.setProperty("role", "secondary")
        self.notes_heading.setFont(ui_font(11, QFont.Weight.DemiBold))
        root.addWidget(self.notes_heading)

        # Compact 4-bullet summary list (shown when collapsed)
        self.summary_container = QWidget(self)
        self.summary_layout = QVBoxLayout(self.summary_container)
        self.summary_layout.setContentsMargins(0, 0, 0, 0)
        self.summary_layout.setSpacing(5)
        root.addWidget(self.summary_container)

        # Expandable inset details scroll card (shown when expanded)
        self.entries_box = QFrame(self)
        self.entries_box.setObjectName("updateEntriesBox")
        entries_outer = QVBoxLayout(self.entries_box)
        entries_outer.setContentsMargins(1, 1, 1, 1)
        self.entries_scroll = QScrollArea(self.entries_box)
        self.entries_scroll.setObjectName("updateEntriesScroll")
        self.entries_scroll.setWidgetResizable(True)
        self.entries_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.entries_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.entries_scroll.setMaximumHeight(230)
        self.entries_scroll.viewport().setObjectName("updateEntriesViewport")
        self.entries_content = QWidget()
        self.entries_content.setObjectName("updateEntriesContent")
        self.entries_layout = QVBoxLayout(self.entries_content)
        self.entries_layout.setContentsMargins(12, 10, 12, 10)
        self.entries_layout.setSpacing(9)
        self.entries_scroll.setWidget(self.entries_content)
        entries_outer.addWidget(self.entries_scroll)
        root.addWidget(self.entries_box)

        # Inline `Details` toggle & `Release notes` link row
        self.links_widget = QWidget(self)
        links_layout = QHBoxLayout(self.links_widget)
        links_layout.setContentsMargins(0, 0, 0, 0)
        links_layout.setSpacing(12)
        self.expand_button = MacPushButton("Details ▾")
        self.expand_button.setProperty("linkButton", True)
        self.expand_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.expand_button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.expand_button.clicked.connect(self.toggle_details)
        self.release_notes_button = MacPushButton("Release notes ↗")
        self.release_notes_button.setProperty("linkButton", True)
        self.release_notes_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.release_notes_button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.release_notes_button.clicked.connect(self._on_open_release_notes)
        links_layout.addWidget(self.expand_button)
        links_layout.addWidget(self.release_notes_button)
        links_layout.addStretch(1)
        root.addWidget(self.links_widget)

        root.addStretch(1)

        divider = QFrame(self)
        divider.setObjectName("inspectorRule")
        divider.setFixedHeight(1)
        root.addWidget(divider)

        self.actions_widget = QWidget(self)
        self.actions_layout = QHBoxLayout(self.actions_widget)
        self.actions_layout.setContentsMargins(0, 2, 0, 0)
        self.actions_layout.setSpacing(8)
        root.addWidget(self.actions_widget)

        self.set_light(self._light)
        if self._notes_only:
            self.show_bundled_notes()
        elif auto_check:
            self.start_check()

    @property
    def state(self) -> str:
        return self._state

    @property
    def details_expanded(self) -> bool:
        return self._expanded

    def show_bundled_notes(self, version: str | None = None) -> None:
        cur = installed_version() if version is None else version
        self._notes_only = True
        self.apply_result(
            {
                "ok": True,
                "available": False,
                "notes_only": True,
                "current_version": cur,
                "notes_version": cur,
                "message": f"Summarized highlights included in {APP_DISPLAY_NAME} {cur}.",
                "release_notes": bundled_release_note_items(cur),
                "release_url": "",
                "token": "",
            }
        )

    def start_check(self) -> None:
        """Start a non-blocking manual update check on a daemon worker thread."""
        self._notes_only = False
        self._request_seq += 1
        seq = self._request_seq
        self._busy = True
        cur = installed_version()
        self._state = "checking"
        self._expanded = False
        self.badge_icon.error_state = False
        self.badge_icon.update()
        self.title_label.setText("Checking for updates…")
        self.installed_label.setText(f"Installed: {cur}")
        self.installed_label.setVisible(bool(cur))
        self.body_label.setText("Contacting GitHub Releases for a verified compatible package…")
        self.body_label.show()
        self._populate_notes([], heading_text="")
        self._has_release_url = False
        self._sync_notes_visibility()
        self._rebuild_actions(("close",))

        def _worker() -> None:
            res = self.session.check()
            self._bridge.finished.emit(seq, res)

        threading.Thread(target=_worker, name="unicorn-update-check", daemon=True).start()

    def _on_async_result(self, seq: int, result: dict) -> None:
        if not isValid(self) or seq != self._request_seq:
            return
        self.apply_result(result)

    def apply_result(self, result: dict) -> None:
        """Render a manual update check dictionary synchronously (used by worker & tests)."""
        self._busy = False
        ok = bool(result.get("ok"))
        available = bool(ok and result.get("available"))
        notes_only = bool(result.get("notes_only"))
        cur_ver = str(result.get("current_version") or installed_version()).strip()
        offer_ver = str(result.get("version") or "").strip()
        notes_ver = str(result.get("notes_version") or offer_ver or cur_ver).strip()
        self._token = str(result.get("token") or "")
        self._expanded = False

        if available:
            self._state = "available"
            title = f"{APP_DISPLAY_NAME} {offer_ver} is available" if offer_ver else "Update available"
            heading = f"What's new in {offer_ver}" if offer_ver else "What's new"
            actions: tuple[str, ...] = ("later", "download")
        elif notes_only:
            self._state = "notes"
            title = f"What's New in {APP_DISPLAY_NAME} {cur_ver}"
            heading = f"Release summary · {notes_ver}" if notes_ver else "Release summary"
            actions = ("check", "close")
        elif ok:
            self._state = "up_to_date"
            title = f"{APP_DISPLAY_NAME} is up to date"
            heading = f"Current release highlights · {notes_ver}" if notes_ver else "Current release highlights"
            actions = ("close",)
        else:
            self._state = "error"
            title = "Could not check for updates"
            heading = ""
            actions = ("close", "retry")

        self.badge_icon.error_state = self._state == "error"
        self.badge_icon.update()
        self.title_label.setText(title)
        self.installed_label.setText(f"Installed: {cur_ver}" if cur_ver else "")
        self.installed_label.setVisible(bool(cur_ver))

        msg = str(result.get("message") or "").strip()
        self.body_label.setText(msg)
        self.body_label.setVisible(bool(msg))

        raw_notes = result.get("release_notes")
        items = (
            [
                {"title": str(it.get("title") or "").strip(), "detail": str(it.get("detail") or "").strip()}
                for it in raw_notes
                if isinstance(it, dict) and str(it.get("title") or "").strip()
            ]
            if isinstance(raw_notes, list)
            else []
        )
        self._has_release_url = bool(ok and self._token and str(result.get("release_url") or "").strip())
        self._populate_notes(items, heading_text=heading)
        self._sync_notes_visibility()
        self._rebuild_actions(actions)

    @staticmethod
    def _clear_layout(layout: QVBoxLayout | QHBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if (w := item.widget()) is not None:
                w.hide()
                w.deleteLater()
            elif (sub := item.layout()) is not None:
                UpdateCheckDialog._clear_layout(sub)

    def _populate_notes(self, items: list[dict[str, str]], *, heading_text: str) -> None:
        self._note_items = list(items)
        self._bullet_dots.clear()
        self._clear_layout(self.summary_layout)
        self._clear_layout(self.entries_layout)
        accent = self.badge_icon.colors["accent"]

        for entry in self._note_items[:SUMMARY_NOTE_LIMIT]:
            row_w = QWidget(self.summary_container)
            row = QHBoxLayout(row_w)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            dot = _BulletDot(row_w)
            dot.color = accent
            self._bullet_dots.append(dot)
            txt = QLabel(entry["title"], row_w)
            txt.setFont(ui_font(12))
            txt.setWordWrap(True)
            row.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(txt, 1)
            self.summary_layout.addWidget(row_w)

        for entry in self._note_items:
            block_w = QWidget(self.entries_content)
            block = QVBoxLayout(block_w)
            block.setContentsMargins(0, 0, 0, 0)
            block.setSpacing(2)
            head_lbl = QLabel(entry["title"], block_w)
            head_lbl.setFont(ui_font(12, QFont.Weight.DemiBold))
            head_lbl.setWordWrap(True)
            block.addWidget(head_lbl)
            if entry["detail"]:
                det_lbl = QLabel(entry["detail"], block_w)
                det_lbl.setProperty("role", "body")
                det_lbl.setWordWrap(True)
                block.addWidget(det_lbl)
            self.entries_layout.addWidget(block_w)
        self.entries_layout.addStretch(1)

        self.notes_heading.setText(heading_text)

    def _sync_notes_visibility(self) -> None:
        has_notes = bool(self._note_items)
        can_expand = len(self._note_items) > SUMMARY_NOTE_LIMIT or any(
            bool(it.get("detail")) for it in self._note_items
        )
        if not can_expand:
            self._expanded = False
        self.notes_heading.setVisible(has_notes and bool(self.notes_heading.text()))
        self.summary_container.setVisible(has_notes and not self._expanded)
        self.entries_box.setVisible(has_notes and self._expanded)
        self.expand_button.setVisible(has_notes and can_expand)
        self.expand_button.setText("Hide details ▴" if self._expanded else "Details ▾")
        self.release_notes_button.setVisible(self._has_release_url)
        self.links_widget.setVisible((has_notes and can_expand) or self._has_release_url)

    def toggle_details(self) -> None:
        if not self._note_items:
            return
        self._expanded = not self._expanded
        self._sync_notes_visibility()

    def _on_open_release_notes(self) -> None:
        if not self._token:
            return
        res = self.session.open_notes(self._token)
        if not res.get("ok") and res.get("message"):
            self.body_label.setText(str(res["message"]))
            self.body_label.show()

    def _on_open_download(self) -> None:
        if not self._token:
            return
        res = self.session.open_download(self._token)
        if res.get("ok"):
            self.accept()
        elif res.get("message"):
            self.body_label.setText(str(res["message"]))
            self.body_label.show()

    def _rebuild_actions(self, actions: tuple[str, ...]) -> None:
        self._action_buttons.clear()
        self._clear_layout(self.actions_layout)
        self.actions_layout.addStretch(1)
        control_h = MATERIAL_METRICS["controlHeight"]
        spec_map = {
            "later": ("Later", False, self.reject),
            "close": ("Close", self._state in ("up_to_date", "notes"), self.accept),
            "check": ("Check for Updates", False, self.start_check),
            "retry": ("Try again", True, self.start_check),
            "download": ("Open download", True, self._on_open_download),
        }
        for key in actions:
            if key not in spec_map:
                continue
            text, is_primary, slot = spec_map[key]
            btn = MacPushButton(text, self.actions_widget)
            btn.setObjectName(f"updateAction_{key}")
            btn.setFixedHeight(control_h)
            btn.setMinimumWidth(84)
            btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            btn.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
            if is_primary:
                btn.setProperty("accent", "primary")
                btn.setDefault(True)
            btn.clicked.connect(slot)
            self.actions_layout.addWidget(btn)
            self._action_buttons.append(btn)

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        t = material_tokens(self._light)
        self.badge_icon.colors = t
        self.badge_icon.update()
        for dot in self._bullet_dots:
            if isValid(dot):
                dot.color = t["accent"]
                dot.update()
        self.setStyleSheet(shell_style(t))
