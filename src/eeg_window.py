"""Qt workspace for gtec-Unicorn Studio, with nd2wsi-style controls, inspector, and plugin host."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PySide6.QtCore import (
    QEvent,
    QSettings as _RealQSettings,
    QSignalBlocker,
    QSize,
    QStandardPaths,
    Qt,
    QTime,
    QTimer,
    Signal,
)

QSettings = _RealQSettings


def _migrate_legacy_preferences(primary: _RealQSettings, legacy: _RealQSettings) -> bool:
    """Copy legacy `Unicorn EEG Viewer` preferences once when `gtec-Unicorn Studio` settings are empty."""
    if primary.allKeys():
        return False
    legacy_keys = legacy.allKeys()
    if not legacy_keys:
        return False
    for key in legacy_keys:
        primary.setValue(key, legacy.value(key))
    primary.sync()
    return True


def _open_viewer_preferences() -> _RealQSettings:
    prefs = QSettings("BiNEL", "gtec-Unicorn Studio")
    if QSettings is _RealQSettings:
        try:
            if not prefs.allKeys():
                legacy = _RealQSettings("BiNEL", "Unicorn EEG Viewer")
                _migrate_legacy_preferences(prefs, legacy)
        except Exception:
            pass
    return prefs
from PySide6.QtGui import QAction, QFont, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from eeg_canvas import CHANNEL_NAMES, WaveformCanvas
from eeg_colormaps import EXACT_MATLAB_MAP, valid_matlab_rgb
from eeg_detail import ElectrodeDetail
from eeg_glass import GlassSurface, set_native_appearance
from eeg_gteg_import import GtegImportController
from eeg_materials import MATERIAL_METRICS, material_palette, material_tokens
from eeg_montage import MontageView
from eeg_motion import MotionInspector
from eeg_plugin_host import PluginHost
from eeg_record_control import RecordControl
from eeg_toolbar import (
    CapsuleSwitch,
    MacDoubleSpinBox,
    MacPushButton,
    ToolbarButton,
    install_hover_bubbles,
    use_content_window_title,
)
from eeg_typography import apply_viewer_font, mono_font, ui_font
from eeg_updates import UpdateCheckSession
from eeg_workspace_widgets import (
    APPEARANCE_MODES,
    AppearanceButton,
    BATTERY_HOLD_SECONDS,
    BatteryIcon,
    DeviceInspector,
    UpdateCheckDialog,
    ViewerSettings,
    _ActivePageStack,
    _ElidingLabel,
    available_screen_geometry,
    label,
    reading,
    section,
    shell_style,
)


POSTERIOR_CHANNELS = (5, 6, 7)
STALL_RECOVERY_SECONDS = 8.0

BATTERY_TOOLTIP = (
    "Headset battery level (~6.7% hardware steps, 4-bit Unicorn telemetry; "
    "held up to 10 s while stream is live)."
)

__all__ = [
    "APPEARANCE_MODES",
    "AppearanceButton",
    "BATTERY_HOLD_SECONDS",
    "BatteryIcon",
    "DeviceInspector",
    "POSTERIOR_CHANNELS",
    "STALL_RECOVERY_SECONDS",
    "UpdateCheckDialog",
    "ViewerSettings",
    "ViewerWindow",
    "_ActivePageStack",
    "install_view",
    "shell_style",
]


class ViewerWindow(QWidget):
    retryRequested = Signal()
    simulationRequested = Signal()

    def __init__(self, window, args, buffer):
        super().__init__()
        install_hover_bubbles()
        apply_viewer_font(window)
        apply_viewer_font(self)
        m = MATERIAL_METRICS
        self.setObjectName("workspace")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.window_handle = window
        self.buffer = buffer
        self.fs = float(buffer.sample_rate)
        self.simulated = args.simulate
        self.test_signal = args.test_signal
        self.replay_mode = False
        self.replay_detail = ""
        self._frozen_snapshot = None
        self._seen_battery_scan_time = None
        self.details = {}
        self.settings_dialog = None
        self.update_dialog = None
        self._update_session = UpdateCheckSession()
        self.preferences = _open_viewer_preferences()
        saved_colors = self.preferences.value("spectrogram/matlabRgb", [])
        self.matlab_rgb = tuple(saved_colors) if valid_matlab_rgb(saved_colors) else ()
        self.epoch_seconds = max(2, round(args.epoch * self.fs)) / self.fs
        self.seconds = max(1, round(args.window * self.fs)) / self.fs
        spec_notch = getattr(args, "spectrum_notch", None)
        self.notch = (
            spec_notch
            if spec_notch in ("60", "50", "off")
            else ("off" if args.raw else str(args.notch))
        )
        self._analysis_times = {}
        self._analysis_revisions = {}
        self._display_revision = None
        self._source_generation = getattr(buffer, "source_generation", None)
        self._montage_stale = False
        self._motion_frame = None
        self.connection_error = ""
        self.csv_writer = None
        self._close_after_save = False
        self._closing_save_prompt = False
        self._color_scheme_connected = False
        self.recording = RecordControl(window, buffer.recorder, args, viewer=self)
        self.record_button = self.recording.button
        self.recording.settled.connect(self.finish_pending_close)
        self.gteg_importer = GtegImportController(self)
        self.import_button = self.gteg_importer.button
        self.last_frame_time = QTime()
        self.channels = tuple(range(8))
        self.before_solo = self.channels
        self.canvas = WaveformCanvas(sample_rate=self.fs)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.set_window(self.seconds)
        self.canvas.soloRequested.connect(self.solo)
        self.canvas.scaleRequested.connect(self.adjust_gain)
        self.montage = MontageView()
        self.montage.toggleRequested.connect(self.toggle_detail)
        self.pages = _ActivePageStack()
        self.pages.addWidget(self.montage)
        self.pages.addWidget(self.canvas)
        self.pages.setCurrentWidget(self.montage)

        self._init_window_geometry(window)

        main = QVBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(m["controlGap"])
        self._build_toolbar(window, args)
        main.addWidget(self.toolbar_surface)

        work = QHBoxLayout()
        work.setContentsMargins(10, 0, 10, 0)
        work.setSpacing(m["controlGap"])
        work.addWidget(self.pages, 1)
        work.addWidget(self._build_inspector(args))
        main.addLayout(work, 1)

        # Build top-level `Plugins` and `Help` menus right after `View` is finalized
        self.plugin_host = PluginHost(self, args=args)
        self.plugins_menu = self.plugin_host.menu
        self._build_help_menu(window)

        startup_amp = None if self.auto_gain.isChecked() else (
            float(args.amplitude) if args.amplitude is not None else float(self._manual_scale) * 2.0
        )
        self._startup_display_state = (self.notch, self.seconds, self.epoch_seconds, startup_amp)

        self._build_footer()
        main.addWidget(self.footer_surface)

        self.pages.currentChanged.connect(self._on_page_changed)
        self.update_settings_labels()
        self.update_selection()
        self.gain_panel.hide()
        hints = QApplication.styleHints()
        hints.colorSchemeChanged.connect(self.apply_appearance)
        self._color_scheme_connected = True
        self.set_appearance_mode(self.preferences.value("appearance/mode", "system", type=str))
        self._start_refresh_loop()

    def _init_window_geometry(self, window):
        window.setCentralWidget(self)
        window.setWindowTitle("gtec-Unicorn Studio")
        use_content_window_title(window)
        window.installEventFilter(self)
        available = available_screen_geometry(window)
        size = QSize(round(available.width() * .95), round(available.height() * .90))
        window.resize(size.boundedTo(QSize(1720, 1120)))
        frame = window.frameGeometry()
        frame.moveCenter(available.center())
        window.move(frame.topLeft())

    def _add_view_action(self, title, shortcut, callback):
        entry = QAction(title, self.window_handle)
        entry.setShortcut(shortcut)
        entry.triggered.connect(lambda checked=False: callback())
        self._view_menu.addAction(entry)
        return entry

    def _build_view_segment(self):
        m = MATERIAL_METRICS
        native_keys = QKeySequence.SequenceFormat.NativeText
        pad = m["segmentPadding"]
        self.view_segment = QFrame()
        self.view_segment.setObjectName("viewSegment")
        self.view_segment.setProperty("segmentContainer", True)
        self.view_segment.setAccessibleName("Workspace view")
        self.view_segment.setFixedHeight(m["controlHeight"])
        seg_layout = QHBoxLayout(self.view_segment)
        seg_layout.setContentsMargins(pad, pad, pad, pad)
        seg_layout.setSpacing(pad)
        self.map_view_button = MacPushButton("Map")
        self.traces_view_button = MacPushButton("Traces")
        self.posterior_view_button = MacPushButton("Posterior")
        self.view_segment_buttons = (
            self.map_view_button,
            self.traces_view_button,
            self.posterior_view_button,
        )
        for btn, acc_name, shortcut, handler in (
            (self.map_view_button, "Electrode map", "Ctrl+0", lambda: self.show_raw(False)),
            (self.traces_view_button, "Whole raw trace", "Ctrl+1", lambda: self.show_raw(True)),
            (self.posterior_view_button, "Posterior raw traces", "Ctrl+2", self.posterior),
        ):
            btn.setProperty("segment", True)
            btn.setCheckable(True)
            btn.setAutoExclusive(False)
            btn.setFixedHeight(m["controlHeightCompact"])
            btn.setFont(ui_font(12, QFont.Weight.Medium))
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
            btn.setAccessibleName(acc_name)
            btn.setToolTip(f"{acc_name} ({QKeySequence(shortcut).toString(native_keys)})")
            btn.clicked.connect(handler)
            seg_layout.addWidget(btn)
        return self.view_segment

    def _build_file_menu(self, window):
        self._file_menu = window.menuBar().addMenu("File")
        self.record_menu_action = QAction("Record EEG…", window)
        self.record_menu_action.setEnabled(False)
        self.record_menu_action.triggered.connect(lambda _c=False: self.recording.activate())
        self._file_menu.addAction(self.record_menu_action)

        self.import_gteg_action = QAction("Import Recording…", window)
        self.import_gteg_action.setShortcut("Ctrl+O")
        self.import_gteg_action.triggered.connect(lambda _c=False: self.gteg_importer.activate())
        self._file_menu.addAction(self.import_gteg_action)

        self.export_action = QAction("Export…", window)
        self.export_action.setShortcut("Ctrl+Shift+E")
        self.export_action.triggered.connect(lambda _c=False: self.export_recording_dialog())
        self._file_menu.addAction(self.export_action)

        self.exit_replay_action = QAction("Exit Replay", window)
        self.exit_replay_action.triggered.connect(lambda _c=False: self.gteg_importer.stop_replay())
        self.exit_replay_action.setVisible(False)
        self._file_menu.addAction(self.exit_replay_action)

    def _build_view_menu(self, window):
        self._view_menu = window.menuBar().addMenu("View")
        self._add_view_action("Electrode map", "Ctrl+0", lambda: self.show_raw(False))
        self._add_view_action("Whole raw trace", "Ctrl+1", lambda: self.show_raw(True))
        self._add_view_action("Posterior raw traces", "Ctrl+2", self.posterior)
        self.freeze_action = self._add_view_action(
            "Pause display", "Space", lambda: self._trigger_pause_shortcut(window)
        )
        self.freeze_action.setEnabled(False)
        self._add_view_action("Viewer Settings…", "Ctrl+,", self.open_settings)
        self._add_view_action("Import MATLAB color map…", "", self.import_matlab_palette)
        self.simulation_action = self._add_view_action("Open simulation", "", self.simulationRequested.emit)
        self.simulation_action.setVisible(False)

    def _build_help_menu(self, window):
        self._help_menu = window.menuBar().addMenu("Help")
        self.check_updates_action = QAction("Check for Updates…", window)
        self.check_updates_action.setMenuRole(QAction.MenuRole.NoRole)
        self.check_updates_action.triggered.connect(lambda _c=False: self.open_update_dialog())
        self._help_menu.addAction(self.check_updates_action)

        self.release_notes_action = QAction("Release Notes…", window)
        self.release_notes_action.setMenuRole(QAction.MenuRole.NoRole)
        self.release_notes_action.triggered.connect(lambda _c=False: self.open_release_notes_dialog())
        self._help_menu.addAction(self.release_notes_action)

        if sys.platform == "darwin":
            self.app_check_updates_action = QAction("Check for Updates…", window)
            self.app_check_updates_action.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
            self.app_check_updates_action.triggered.connect(lambda _c=False: self.open_update_dialog())
            self._help_menu.addAction(self.app_check_updates_action)

    def _build_toolbar(self, window, args):
        m = MATERIAL_METRICS
        native_keys = QKeySequence.SequenceFormat.NativeText
        self.toolbar_surface = GlassSurface(radius=0, solid=True, border_edge="bottom")
        self.toolbar_surface.setObjectName("workspaceToolbar")
        self.toolbar_surface.setProperty("topBar", True)
        self.toolbar_surface.setFixedHeight(m["toolbarHeight"])
        tools = QHBoxLayout(self.toolbar_surface)
        tools.setSpacing(m["controlGap"])
        tools.setContentsMargins(13, 5, 7, 5)
        self.source_label = _ElidingLabel("Unicorn Hybrid Black")
        self.source_label.setProperty("role", "section")
        self.source_label.setToolTip(args.serial or "g.tec Unicorn Hybrid Black")
        tools.addWidget(self.source_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self.stream = label("Waiting", "secondary")
        self.stream.setObjectName("connectionStatus")
        self.stream.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stream.setFixedHeight(m["pillHeight"])
        self.stream.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        tools.addWidget(self.stream, 0, Qt.AlignmentFlag.AlignVCenter)

        self.retry_button = MacPushButton("Reconnect")
        self.retry_button.setFixedHeight(m["controlHeight"])
        self.retry_button.setToolTip("Reconnect to Unicorn headset")
        self.retry_button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.retry_button.clicked.connect(self.retry_connection)
        self.retry_button.hide()
        tools.addWidget(self.retry_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self.exit_replay_button = MacPushButton("Exit Replay")
        self.exit_replay_button.setObjectName("exitReplayButton")
        self.exit_replay_button.setFixedHeight(m["controlHeight"])
        self.exit_replay_button.setToolTip("Exit replay and return to live viewer")
        self.exit_replay_button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.exit_replay_button.clicked.connect(self.gteg_importer.stop_replay)
        self.exit_replay_button.hide()
        tools.addWidget(self.exit_replay_button, 0, Qt.AlignmentFlag.AlignVCenter)

        tools.addStretch(1)
        tools.addWidget(self._build_view_segment(), 0, Qt.AlignmentFlag.AlignVCenter)
        tools.addStretch(1)

        self.freeze = ToolbarButton(
            "pause.fill", "Pause display", checked_symbol="play.fill",
            checked_label="Resume display", shortcut_hint="Space",
        )
        self.freeze.setAccessibleDescription("Pause or resume the plots while acquisition continues.")
        self.freeze.toggled.connect(self.freeze_display)
        self.settings_button = ToolbarButton(
            "gearshape", "Viewer settings", shortcut_hint=QKeySequence("Ctrl+,").toString(native_keys),
        )
        self.settings_button.clicked.connect(self.open_settings)
        self._build_file_menu(window)
        self._build_view_menu(window)

        self.appearance_button = AppearanceButton()
        self.appearance_button.clicked.connect(lambda: self.set_appearance_mode(self.appearance_button.next_mode))
        self.inspector_button = ToolbarButton(
            "eye.slash", "Show inspector", checked_symbol="eye", checked_label="Hide inspector",
            shortcut_hint=QKeySequence("Ctrl+I").toString(native_keys),
        )
        self.inspector_button.setObjectName("toggleInspector")
        self.inspector_button.setChecked(True)
        control_layout = QHBoxLayout()
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(3)
        self.toolbar_buttons = (
            self.record_button,
            self.import_button,
            self.freeze,
            self.settings_button,
            self.appearance_button,
            self.inspector_button,
        )
        for button in self.toolbar_buttons:
            button.setFixedSize(m["toolbarIconBoxWidth"], m["controlHeightLarge"])
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            control_layout.addWidget(button)
        tools.addLayout(control_layout)

    def _build_inspector(self, args):
        m = MATERIAL_METRICS
        self.inspector = DeviceInspector()
        self.inspector.setObjectName("inspector")
        self.inspector.setWidgetResizable(True)
        self.inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.inspector.setFrameShape(QFrame.Shape.NoFrame)
        self.inspector.viewport().setObjectName("inspectorViewport")
        self.inspector.viewport().setAutoFillBackground(False)
        content = QWidget()
        content.setObjectName("inspectorContents")
        cards = QVBoxLayout(content)
        cards.setContentsMargins(14, 10, 14, 10)
        cards.setSpacing(10)

        device = section(cards, "Device")
        battery = QHBoxLayout()
        battery.addWidget(label("Battery", "secondary"))
        battery.addStretch()
        self.battery_icon = BatteryIcon()
        self.battery_icon.setToolTip(BATTERY_TOOLTIP)
        battery.addWidget(self.battery_icon)
        self.battery_text = label("—", "measurement")
        self.battery_text.setAccessibleName("Battery —")
        self.battery_text.setToolTip(BATTERY_TOOLTIP)
        self._battery_observed_at = -math.inf
        battery.addWidget(self.battery_text)
        device.addLayout(battery)
        self.health = label("Waiting for samples", "secondary")
        self.health.setToolTip(
            "Missing EEG counts sample times with no valid reading on any of the eight channels "
            "in the latest two seconds of available data."
        )
        self._quality_checked_at = -math.inf
        device.addWidget(self.health)
        self.aux = reading(device, "Counter") if args.all_sensors else None

        tuning = section(cards, "Analysis")
        self.epoch_label = reading(tuning, "FFT epoch")
        self.notch_label = reading(tuning, "Spectrum notch")
        motion = section(cards, "Simulated motion" if self.simulated else "Head motion")
        self.motion_heading = motion.itemAt(motion.count() - 1).widget()
        self.motion = MotionInspector()
        motion.addWidget(self.motion)

        gain = section(cards, "Raw trace gain")
        self.gain_panel = gain.parentWidget()
        self.auto_gain = CapsuleSwitch("Automatic")
        self.auto_gain.setObjectName("rawGainAuto")
        self.auto_gain.setChecked(args.amplitude is None)
        self.scale = MacDoubleSpinBox()
        self.scale.setObjectName("rawGainValue")
        self.scale.setFixedHeight(m["controlHeight"])
        self.scale.setFont(mono_font(12))
        self.scale.setAccessibleName("Raw trace gain")
        manual = max(.01, args.amplitude / 2) if args.amplitude is not None else 20.
        self._manual_scale = float(manual)
        self.scale.setDecimals(2)
        self.scale.setRange(.01, max(10000., manual))
        self.scale.setSingleStep(.1)
        self.scale.setKeyboardTracking(False)
        self.scale.setSuffix(" µV/div")
        self.scale.setValue(manual)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("rawGainSlider")
        self.slider.setMinimumHeight(20)
        self.slider.setAccessibleName("Adjust raw trace gain")
        slider_max = max(4000, round(1000 * math.log10(self.scale.maximum())))
        self.slider.setRange(-2000, slider_max)
        self.slider.setValue(round(1000 * math.log10(manual)))
        for control in (self.auto_gain, self.slider, self.scale):
            control.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        gain.addWidget(self.auto_gain)
        gain.addWidget(self.scale)
        gain.addWidget(self.slider)
        self.canvas.effectiveScaleChanged.connect(self._sync_inspector_gain)
        self.scale.valueChanged.connect(self.adjust_gain)
        self.scale.editingFinished.connect(self._on_scale_editing_finished)
        self.slider.valueChanged.connect(lambda n: self.adjust_gain(10 ** (n / 1000)))
        self.slider.sliderReleased.connect(self._reconcile_auto_gain)
        self.scale.installEventFilter(self)
        if self.scale.lineEdit() is not None:
            self.scale.lineEdit().installEventFilter(self)
        self.auto_gain.toggled.connect(self._on_auto_gain_toggled)
        self._on_auto_gain_toggled(self.auto_gain.isChecked())

        cards.addStretch()
        self.inspector.setWidget(content)
        content.setAutoFillBackground(False)
        inspector_side = QWidget()
        inspector_inset = QVBoxLayout(inspector_side)
        inspector_inset.setContentsMargins(0, 0, 0, 0)
        inspector_inset.setSpacing(0)
        self.inspector_surface = GlassSurface(radius=m["panelRadius"], solid=True)
        inner = QVBoxLayout(self.inspector_surface)
        inner.setContentsMargins(1, 1, 1, 1)
        inner.addWidget(self.inspector)
        inspector_inset.addWidget(self.inspector_surface)
        inspector_inset.addStretch(1)
        inspector_side.setFixedWidth(m["inspectorWidth"])
        self.inspector_button.toggled.connect(inspector_side.setVisible)
        inspector_action = self._add_view_action("Hide inspector", "Ctrl+I", self.inspector_button.toggle)
        self.inspector_button.toggled.connect(
            lambda _: inspector_action.setText(self.inspector_button.accessibleName())
        )
        return inspector_side

    def _build_footer(self):
        m = MATERIAL_METRICS
        self.footer_surface = GlassSurface(radius=0, solid=True, border_edge="top")
        self.footer_surface.setObjectName("workspaceStatusBar")
        self.footer_surface.setFixedHeight(m["statusBarHeight"])
        footer = QHBoxLayout(self.footer_surface)
        footer.setContentsMargins(13, 3, 7, 3)
        footer.setSpacing(m["controlGap"])
        self.count = label("", "secondary")
        footer.addWidget(self.count)
        self.pause_caption = label("Display paused at", "secondary")
        self.pause_caption.hide()
        footer.addWidget(self.pause_caption)
        self.frozen_at = label("", "measurement")
        self.frozen_at.hide()
        footer.addWidget(self.frozen_at)
        footer.addWidget(self.recording.message)
        self.csv_status = label("", "secondary")
        self.csv_status.setObjectName("csvRecordStatus")
        self.csv_status.hide()
        footer.addWidget(self.csv_status)
        footer.addStretch()
        footer.addWidget(label(f"{self.fs:g} Hz", "measurement"))
        self.raw_button = MacPushButton("Whole raw trace")
        self.raw_button.setObjectName("footerViewToggle")
        self.raw_button.setFixedHeight(m["pillHeight"])
        self.raw_button.setFont(ui_font(12))
        self.raw_button.setToolTip("Switch to whole raw trace view")
        self.raw_button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.raw_button.clicked.connect(lambda: self.show_raw(self.pages.currentWidget() is self.montage))
        footer.addWidget(self.raw_button, 0, Qt.AlignmentFlag.AlignVCenter)

    def _start_refresh_loop(self):
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        # Poll twice per default 40 ms device frame. A revision check keeps
        # unchanged samples from triggering any plot or spectrum work.
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.start(20)

    def _valid_settings_dialog(self):
        dialog = self.settings_dialog
        if dialog is not None and not isValid(dialog):
            self.settings_dialog = None
            return None
        return dialog

    def _on_settings_destroyed(self, dialog):
        if self.settings_dialog is dialog:
            self.settings_dialog = None

    def _valid_update_dialog(self):
        dialog = self.update_dialog
        if dialog is not None and not isValid(dialog):
            self.update_dialog = None
            return None
        return dialog

    def _on_update_dialog_destroyed(self, dialog):
        if self.update_dialog is dialog:
            self.update_dialog = None

    def open_update_dialog(self, *, notes_only: bool = False):
        existing = self._valid_update_dialog()
        if existing is not None:
            if notes_only:
                existing.show_bundled_notes()
            else:
                existing.start_check()
            existing.raise_()
            existing.activateWindow()
            return existing
        dialog = UpdateCheckDialog(
            self.window_handle,
            session=self._update_session,
            light=getattr(self, "light", False),
            auto_check=not notes_only,
            notes_only=notes_only,
        )
        self.update_dialog = dialog
        dialog.setPalette(self.window_handle.palette())
        dialog.set_light(getattr(self, "light", False))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda _res, d=dialog: self._on_update_dialog_destroyed(d))
        dialog.destroyed.connect(lambda _obj=None, d=dialog: self._on_update_dialog_destroyed(d))
        dialog.open()
        return dialog

    def open_release_notes_dialog(self):
        return self.open_update_dialog(notes_only=True)

    def set_csv_writer(self, writer):
        self.csv_writer = writer
        self._update_csv_status()

    def _update_csv_status(self):
        if not hasattr(self, "csv_status"):
            return
        writer = getattr(self, "csv_writer", None)
        if writer is None:
            self.csv_status.hide()
            return
        err = str(getattr(writer, "error", "") or "").strip()
        written = int(getattr(writer, "written_samples", 0) or 0)
        path_str = str(getattr(writer, "file_path", "") or "")
        if err:
            role = "error"
            text = f"CSV error ({written:,} scans saved)"
            tip = f"CSV recording stopped after {written:,} scans ({path_str}): {err}"
        else:
            role = "secondary"
            text = f"CSV · {written:,} scans"
            tip = f"Recording CSV to {path_str}" if path_str else ""
        if self.csv_status.property("role") != role:
            self.csv_status.setProperty("role", role)
            style = self.csv_status.style()
            if style is not None:
                style.unpolish(self.csv_status)
                style.polish(self.csv_status)
        if self.csv_status.text() != text:
            self.csv_status.setText(text)
        if self.csv_status.toolTip() != tip:
            self.csv_status.setToolTip(tip)
        if not self.csv_status.isVisible():
            self.csv_status.show()

    def _is_motion_simulated(self) -> bool:
        if self._is_replay_active():
            session = getattr(getattr(self, "gteg_importer", None), "_session", None)
            manifest = getattr(session, "manifest", None)
            if isinstance(manifest, dict):
                if manifest.get("simulated") is True:
                    return True
                acq_src = str(manifest.get("acquisition_source") or "").strip().lower()
                if acq_src in ("simulator", "synthetic", "synthetic_simulator"):
                    return True
                src_mode = str(manifest.get("source_mode") or "").strip().lower()
                dev = manifest.get("device")
                has_serial = isinstance(dev, dict) and bool(dev.get("serial"))
                if (
                    (src_mode.startswith("synthetic") or src_mode == "simulator")
                    and not manifest.get("test_signal")
                    and acq_src != "hardware_test_signal"
                    and not has_serial
                ):
                    return True
            return False
        return bool(self.simulated)

    def _sync_motion_heading(self):
        heading = getattr(self, "motion_heading", None)
        if heading is not None and isValid(heading):
            expected = "Simulated motion" if self._is_motion_simulated() else "Head motion"
            if heading.text() != expected:
                heading.setText(expected)

    def _prune_details(self, *, notify=False):
        stale = [idx for idx, detail in self.details.items() if not isValid(detail)]
        for idx in stale:
            self.details.pop(idx, None)
            self._analysis_times.pop(idx, None)
            self._analysis_revisions.pop(idx, None)
        if stale and notify and isValid(self):
            self.update_selection()
        return bool(stale)

    def _valid_details(self):
        self._prune_details(notify=True)
        return tuple(self.details.values())

    def is_plugin_recording_context(self) -> bool:
        """Return True when a docked or popped-out plugin workspace is active."""
        host = getattr(self, "plugin_host", None)
        active_fn = getattr(host, "_active_or_popped_entry", None) if host is not None else None
        if callable(active_fn) and active_fn() is not None:
            return True
        current = self.pages.currentWidget() if hasattr(self, "pages") else None
        return current is not None and current not in (
            getattr(self, "montage", None),
            getattr(self, "canvas", None),
        )

    def export_gteg_file(
        self,
        src_path: Path | str,
        dst_path: Path | str | None = None,
        *,
        fmt: str = "bdf",
        channels: str = "all",
        overwrite: bool = True,
    ):
        """Export a `.gteg` archive to BDF+ or EDF+ (+ `.export.json` sidecar) using `gteg_export`."""
        from gteg_export import export_gteg

        return export_gteg(
            src_path,
            dst_path,
            fmt=fmt,
            channels=channels,
            overwrite=overwrite,
        )

    def export_recording_dialog(self):
        """Interactive `File -> Export…` flow converting a `.gteg` archive to BDF+ or EDF+."""
        from gteg_export import sidecar_path_for

        active_replay = (
            self.gteg_importer.current_path
            if self.gteg_importer.is_active and self.gteg_importer.current_path is not None
            else None
        )
        if active_replay is not None and active_replay.suffix.lower() == ".gteg" and active_replay.is_file():
            initial_src = str(active_replay)
        else:
            saved_dir = self.preferences.value("export/lastDirectory", "", type=str)
            if isinstance(saved_dir, str) and saved_dir.strip() and Path(saved_dir).expanduser().is_dir():
                initial_src = str(Path(saved_dir).expanduser())
            else:
                initial_src = (
                    QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
                    or str(Path.home())
                )

        src_selected, _ = QFileDialog.getOpenFileName(
            self.window_handle,
            "Select .gteg Recording to Export",
            initial_src,
            "EEG session (*.gteg)",
        )
        if not src_selected:
            return None
        src_path = Path(src_selected).expanduser().resolve()
        self.preferences.setValue("export/lastDirectory", str(src_path.parent))

        filter_specs = (
            ("BDF+ 24-bit EEG — all channels (*.bdf)", "bdf", "all"),
            ("BDF+ 24-bit EEG — EEG only (*.bdf)", "bdf", "eeg"),
            ("EDF+ 16-bit EEG — all channels (*.edf)", "edf", "all"),
            ("EDF+ 16-bit EEG — EEG only (*.edf)", "edf", "eeg"),
        )
        default_name = f"{src_path.stem}.bdf"
        chosen_dst, sel_filter = QFileDialog.getSaveFileName(
            self.window_handle,
            "Export Recording to BDF+ / EDF+",
            str(src_path.parent / default_name),
            ";;".join(item[0] for item in filter_specs),
            filter_specs[0][0],
            QFileDialog.Option.DontConfirmOverwrite,
        )
        if not chosen_dst:
            return None
        fmt, channels = "bdf", "all"
        for label_txt, f_code, ch_code in filter_specs:
            if sel_filter == label_txt:
                fmt, channels = f_code, ch_code
                break

        dst_path = Path(chosen_dst).expanduser().resolve()
        if dst_path.name == default_name and fmt == "edf":
            dst_path = dst_path.with_suffix(".edf")
        elif dst_path.suffix.lower() == ".edf":
            fmt = "edf"
        elif dst_path.suffix.lower() == ".bdf":
            fmt = "bdf"
        else:
            dst_path = dst_path.with_suffix(f".{fmt}")

        if dst_path == src_path:
            QMessageBox.warning(
                self.window_handle,
                "Could not export recording",
                "Export destination cannot overwrite the source .gteg archive.",
            )
            return None

        sidecar_dst = sidecar_path_for(dst_path)
        if os.path.lexists(dst_path) or os.path.lexists(sidecar_dst):
            choice = QMessageBox.question(
                self.window_handle,
                "Replace exported file?",
                f"Replace “{dst_path.name}” and “{sidecar_dst.name}”?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if choice != QMessageBox.StandardButton.Yes:
                return None

        try:
            result = self.export_gteg_file(
                src_path,
                dst_path,
                fmt=fmt,
                channels=channels,
                overwrite=True,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self.window_handle,
                "Could not export recording",
                str(exc),
            )
            return None

        detail = f"{result.output_path}\nSidecar: {result.sidecar_path}"
        if result.total_clipped_samples > 0:
            clip_msg = (
                f"{result.total_clipped_samples:,} sample(s) clipped in 16-bit EDF+ export. "
                "Export as BDF+ (.bdf) for lossless 24-bit full-range fidelity."
            )
            self.recording._status(f"Exported {result.format.upper()}+ (clipped)", f"{detail}\n{clip_msg}")
            QMessageBox.information(
                self.window_handle,
                "EDF+ Export Completed with Clipping",
                f"Saved {result.output_path.name} and {result.sidecar_path.name}.\n\n{clip_msg}",
            )
        else:
            self.recording._status(f"Exported {result.format.upper()}+", detail)
        return result

    def register_plugin(self, plugin):
        return self.plugin_host.register_plugin(plugin)

    def unregister_plugin(self, plugin):
        return self.plugin_host.unregister_plugin(plugin)

    def _on_page_changed(self, _index):
        current = self.pages.currentWidget()
        if current is not self.canvas and hasattr(self, "gain_panel"):
            self.gain_panel.hide()
        if hasattr(self, "freeze_action") and hasattr(self, "freeze"):
            on_builtin_page = current in (self.montage, self.canvas)
            self.freeze_action.setEnabled(
                self.freeze.isEnabled() and (on_builtin_page or self.freeze.isChecked())
            )
        self.update_selection()

    def _sync_view_segment(self):
        current = self.pages.currentWidget()
        on_map = current is self.montage
        on_posterior = current is self.canvas and self.channels == POSTERIOR_CHANNELS
        on_traces = current is self.canvas and not on_posterior
        for button, active in (
            (self.map_view_button, on_map),
            (self.traces_view_button, on_traces),
            (self.posterior_view_button, on_posterior),
        ):
            with QSignalBlocker(button):
                button.setChecked(active)
        if hasattr(self, "plugin_host"):
            self.plugin_host.sync_segment_buttons(current)
            plugin_buttons = self.plugin_host.segment_buttons
        else:
            plugin_buttons = ()
        seg_count = len(self.view_segment_buttons) + len(plugin_buttons)
        compact = seg_count >= 4
        if (
            self.view_segment.property("compactSegments") != compact
            or getattr(self, "_last_segment_count", None) != seg_count
        ):
            self._last_segment_count = seg_count
            self.view_segment.setProperty("compactSegments", compact)
            for widget in (self.view_segment, *self.view_segment_buttons, *plugin_buttons):
                style = widget.style()
                if style is not None:
                    style.unpolish(widget)
                    style.polish(widget)
                widget.updateGeometry()
            self.toolbar_surface.updateGeometry()
        self.raw_button.setText("Whole raw trace" if on_map else "Electrode map")
        self.raw_button.setToolTip(
            "Switch to whole raw trace view" if on_map else "Switch to electrode map view"
        )

    def _is_replay_active(self) -> bool:
        return bool(getattr(self.buffer, "is_replay", False) or getattr(self, "replay_mode", False))

    def set_replay_mode(self, enabled: bool, detail: str = ""):
        self.replay_mode = bool(enabled)
        self.replay_detail = str(detail or "") if self.replay_mode else ""
        if (
            self.freeze.isChecked()
            or self._frozen_snapshot is not None
            or self.pause_caption.isVisible()
            or not self.pause_caption.isHidden()
            or self.frozen_at.isVisible()
            or not self.frozen_at.isHidden()
            or self.freeze_action.text() != self.freeze.accessibleName()
        ):
            with QSignalBlocker(self.freeze):
                self.freeze.setChecked(False)
            self.freeze_action.setText(self.freeze.accessibleName())
            self._sync_detail_pause_actions()
            self.pause_caption.setVisible(False)
            self.frozen_at.clear()
            self.frozen_at.setVisible(False)
            self._frozen_snapshot = None
        self.battery_icon.value = None
        self.battery_icon.update()
        self._battery_observed_at = -math.inf
        self._seen_battery_scan_time = None
        self._motion_frame = None
        if hasattr(self, "motion") and isValid(self.motion):
            self.motion.reset()
        self._sync_motion_heading()
        self._montage_stale = False
        self.canvas.reset_session()
        self._quality_checked_at = -math.inf
        self._analysis_times.clear()
        self._analysis_revisions.clear()
        self._display_revision = None
        self.refresh(force=True)

    def _finish_recording(self, *, reason: str):
        try:
            self.recording.finish(reason=reason)
        except TypeError:
            self.recording.finish()

    def set_connection_error(self, message):
        self.connection_error = str(message or "")
        has_error = bool(self.connection_error)
        is_replay = self._is_replay_active()
        if not is_replay:
            self.stream.setToolTip(
                f"Headset disconnected: {self.connection_error}" if has_error else ""
            )
        self.retry_button.setVisible(has_error and not is_replay)
        self.simulation_action.setVisible(has_error and not is_replay)
        if has_error and not is_replay:
            try:
                self.plugin_host.notify_connection_error(self.connection_error)
            except Exception as exc:
                print(
                    f"[ViewerWindow] Plugin connection-error notification failed: {exc}",
                    file=sys.stderr,
                )
        if has_error and self.buffer.recorder.recording:
            self._finish_recording(reason="headset_disconnected")
        self.refresh()

    def retry_connection(self):
        if self.buffer.recorder.pending or self.recording.worker is not None:
            return
        self.set_connection_error("")
        self.retryRequested.emit()

    def _update_gain_tooltip(self):
        if self.auto_gain.isChecked():
            self.scale.setToolTip(
                f"Effective automatic gain · Stored manual setting: {self._manual_scale:.2f} µV/div"
            )
        else:
            self.scale.setToolTip("Manual raw trace vertical sensitivity (µV/div)")

    def _set_gain_controls_value(self, value: float):
        with QSignalBlocker(self.scale), QSignalBlocker(self.slider):
            if math.isfinite(value) and value > self.scale.maximum():
                self.scale.setMaximum(float(value))
                self.slider.setMaximum(max(4000, round(1000 * math.log10(self.scale.maximum()))))
            self.scale.setValue(value)
            clamped = max(self.scale.minimum(), self.scale.value())
            self.slider.setValue(round(1000 * math.log10(clamped)))

    def _sync_inspector_gain(self, effective_scale: float):
        if not hasattr(self, "auto_gain") or not self.auto_gain.isChecked():
            return
        scale_edit = self.scale.lineEdit()
        if not (
            self.scale.hasFocus()
            or (scale_edit is not None and scale_edit.hasFocus())
            or self.slider.isSliderDown()
        ):
            self._set_gain_controls_value(effective_scale)
        self._update_gain_tooltip()

    def _reconcile_auto_gain(self):
        if hasattr(self, "auto_gain") and self.auto_gain.isChecked():
            self._sync_inspector_gain(self.canvas.effective_scale)

    def _on_scale_editing_finished(self):
        if (
            hasattr(self, "auto_gain")
            and self.auto_gain.isChecked()
            and not self.slider.isSliderDown()
        ):
            self._set_gain_controls_value(self.canvas.effective_scale)
            self._update_gain_tooltip()

    def _on_auto_gain_toggled(self, checked: bool):
        if checked:
            self.canvas.set_scale(None)
            self._sync_inspector_gain(self.canvas.effective_scale)
        else:
            self._set_gain_controls_value(self._manual_scale)
            self._update_gain_tooltip()
            self.canvas.set_scale(self.scale.value())

    def adjust_gain(self, value, manual=True):
        if manual:
            with QSignalBlocker(self.auto_gain):
                self.auto_gain.setChecked(False)
            self._set_gain_controls_value(value)
            self._manual_scale = float(self.scale.value())
            self._update_gain_tooltip()
            self.canvas.set_scale(self._manual_scale)
            return
        if self.auto_gain.isChecked():
            self.canvas.set_scale(None)
            self._sync_inspector_gain(self.canvas.effective_scale)
        else:
            self._set_gain_controls_value(value)
            self._manual_scale = float(self.scale.value())
            self._update_gain_tooltip()
            self.canvas.set_scale(self._manual_scale)

    def open_settings(self):
        existing = self._valid_settings_dialog()
        if existing is not None:
            existing.raise_()
            existing.activateWindow()
            return
        dialog = ViewerSettings(self)
        box = dialog.findChild(QDialogButtonBox)
        if box is not None:
            ok_btn = box.button(QDialogButtonBox.StandardButton.Ok)
            cancel_btn = box.button(QDialogButtonBox.StandardButton.Cancel)
            if ok_btn is not None and not ok_btn.toolTip():
                ok_btn.setToolTip("Apply viewer settings")
            if cancel_btn is not None and not cancel_btn.toolTip():
                cancel_btn.setToolTip("Cancel changes")
        self.settings_dialog = dialog
        dialog.setPalette(self.window_handle.palette())
        dialog.setStyleSheet(shell_style(self.colors))
        dialog.set_light(self.light)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda result, d=dialog: self.finish_settings(d, result))
        dialog.destroyed.connect(lambda _obj=None, d=dialog: self._on_settings_destroyed(d))
        dialog.open()

    def finish_settings(self, dialog, result):
        if self.settings_dialog is dialog:
            self.settings_dialog = None
        if result != QDialog.DialogCode.Accepted or not isValid(dialog):
            return
        self.set_appearance_mode(dialog.appearance.currentData())
        new_span = max(1, round(dialog.span.value() * self.fs)) / self.fs
        new_epoch = max(2, round(dialog.epoch.value() * self.fs)) / self.fs
        new_notch = dialog.notch.currentData()
        if (new_span, new_epoch, new_notch) == (self.seconds, self.epoch_seconds, self.notch):
            return
        epoch_changed = abs(new_epoch - self.epoch_seconds) > 1e-9
        self.seconds = new_span
        self.notch = new_notch
        self.buffer.set_notch(self.notch)
        self.canvas.set_window(self.seconds)
        if epoch_changed:
            self.set_epoch_seconds(new_epoch)
        else:
            self.update_settings_labels()
            self._analysis_times.clear()
            self._analysis_revisions.clear()
            self.refresh(force=True)

    def set_epoch_seconds(self, value):
        self.epoch_seconds = max(2, round(value * self.fs)) / self.fs
        dialog = self._valid_settings_dialog()
        if dialog is not None:
            dialog.epoch.setValue(self.epoch_seconds)
        self.update_settings_labels()
        self._analysis_times.clear()
        self._analysis_revisions.clear()
        self.refresh(force=True)

    def link_spectrogram_choice(self, detail, field):
        picker = getattr(detail, field)
        key = f"spectrogram/{field}"

        def encode(data):
            return " ".join(map(str, data)) if isinstance(data, (list, tuple)) else data

        saved = self.preferences.value(key, "", type=str)
        for index in range(picker.count()):
            if encode(picker.itemData(index)) == saved:
                if picker.currentIndex() != index:
                    picker.setCurrentIndex(index)
                break

        def select(index):
            if index < 0:
                return
            data = picker.itemData(index)
            encoded = encode(data)
            if self.preferences.value(key) == encoded:
                return
            self.preferences.setValue(key, encoded)
            for window in self._valid_details():
                if window is detail:
                    continue
                peer = getattr(window, field)
                target = peer.findData(data)
                if target < 0:
                    target = next(
                        (i for i in range(peer.count()) if peer.itemData(i) == data),
                        -1,
                    )
                if target >= 0 and peer.currentIndex() != target:
                    with QSignalBlocker(peer):
                        peer.setCurrentIndex(target)
                    if field == "colormap":
                        window._update_colormap()
                    elif field == "db_range":
                        window._plot_spectrum()

        picker.currentIndexChanged.connect(select)

    def set_matlab_colors(self, rgb):
        if not valid_matlab_rgb(rgb):
            raise ValueError("Expected an RGB table containing #RRGGBB colors.")
        self.matlab_rgb = tuple(rgb)
        self.preferences.setValue("spectrogram/matlabRgb", list(self.matlab_rgb))
        self.preferences.setValue("spectrogram/colormap", EXACT_MATLAB_MAP)
        for detail in self._valid_details():
            detail.set_matlab_colors(self.matlab_rgb)
            target = detail.colormap.findData(EXACT_MATLAB_MAP)
            if target >= 0:
                detail.colormap.setCurrentIndex(target)

    def import_matlab_palette(self):
        from eeg_colormaps import load_matlab_rgb_csv

        path, _ = QFileDialog.getOpenFileName(
            self.window_handle, "Import MATLAB RGB table", "", "MATLAB RGB table (*.csv)"
        )
        if not path:
            return
        try:
            colors = load_matlab_rgb_csv(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(
                self.window_handle, "Could not import this color map",
                f"{error}\n\nIn MATLAB, export the RGB rows with\n"
                "writematrix(parula(256), 'parula.csv')"
            )
            return
        self.set_matlab_colors(colors)

    def update_settings_labels(self):
        self.epoch_label.setText(f"{self.epoch_seconds:g} s")
        self.notch_label.setText("Off" if self.notch == "off" else self.notch + " Hz")

    def set_appearance_mode(self, mode):
        if mode not in APPEARANCE_MODES:
            mode = "system"
        if hasattr(self, "appearance_mode") and self.appearance_mode != mode:
            self.preferences.setValue("appearance/mode", mode)
        self.appearance_mode = mode
        self.appearance_button.set_mode(mode)
        set_native_appearance(mode)
        hints = QApplication.styleHints()
        hints.setColorScheme(APPEARANCE_MODES[mode])
        self.apply_appearance(hints.colorScheme())

    def apply_appearance(self, system_scheme):
        scheme = system_scheme if self.appearance_mode == "system" else APPEARANCE_MODES[self.appearance_mode]
        light = scheme == Qt.ColorScheme.Light
        if scheme == Qt.ColorScheme.Unknown:
            light = QApplication.palette().color(QPalette.ColorRole.Window).lightness() >= 128
        if getattr(self, "light", None) == light:
            return
        self.light = light
        t = self.colors = material_tokens(light)
        palette = material_palette(t)
        self.window_handle.setPalette(palette)
        self.window_handle.menuBar().setStyleSheet(f"""
            QMenuBar, QMenu {{ background: {t['panel']}; color: {t['label']}; }}
            QMenuBar::item {{ background: transparent; }}
            QMenuBar::item:selected, QMenu::item:selected {{ background: {t['active']}; }}
            QMenu::item:disabled {{ color: {t['tertiary']}; }}
        """)
        self.setPalette(palette)
        self.setStyleSheet(shell_style(t))
        self.auto_gain.set_light(light)
        self.scale.set_light(light)
        for surface in (self.toolbar_surface, self.inspector_surface, self.footer_surface):
            surface.set_light(light)
            surface.setPalette(palette)
        for widget in (self.inspector, self.inspector.viewport(), self.inspector.widget()):
            widget.setPalette(palette)
        for button in self.toolbar_buttons:
            button.set_light(light)
        self.battery_icon.colors = t
        self.battery_icon.update()
        dialog = self._valid_settings_dialog()
        if dialog is not None:
            dialog.setPalette(palette)
            dialog.setStyleSheet(shell_style(t))
            dialog.set_light(light)
        upd_dialog = self._valid_update_dialog()
        if upd_dialog is not None:
            upd_dialog.setPalette(palette)
            upd_dialog.set_light(light)
        self.motion.set_light(light)
        self.canvas.set_light(self.light)
        self.montage.set_light(self.light)
        for detail in self._valid_details():
            detail.setPalette(palette)
            detail.set_light(self.light)
        self.plugin_host.notify_appearance(self.light)
        self.refresh()

    def show_raw(self, enabled):
        self.pages.setCurrentWidget(self.canvas if enabled else self.montage)
        self.raw_button.setText("Electrode map" if enabled else "Whole raw trace")
        self.gain_panel.setVisible(enabled)
        content = self.inspector.widget()
        if content is not None and content.layout() is not None:
            content.layout().activate()
        self.inspector.updateGeometry()
        self.inspector_surface.updateGeometry()
        if enabled:
            self.select(tuple(range(len(CHANNEL_NAMES))))
        self.update_selection()
        self.refresh(force=True)

    def posterior(self):
        self.show_raw(True)
        self.select(POSTERIOR_CHANNELS)

    def select(self, indices):
        self.channels = tuple(indices)
        self.canvas.set_channels(self.channels)
        self.update_selection()

    def solo(self, index):
        if self.channels == (index,):
            self.select(self.before_solo if len(self.before_solo) > 1 else tuple(range(8)))
        else:
            self.before_solo = self.channels
            self.select((index,))

    def _trigger_pause_shortcut(self, target_window=None):
        if not self.freeze.isEnabled():
            return
        widget = QApplication.focusWidget()
        while widget is not None:
            if isinstance(widget, (QAbstractSpinBox, QLineEdit, QComboBox)):
                return
            widget = widget.parentWidget()
        self.freeze.click()

    def _sync_detail_pause_actions(self):
        label_text = self.freeze.accessibleName()
        enabled = self.freeze.isEnabled()
        for detail in self._valid_details():
            action = getattr(detail, "_pause_action", None)
            if action is not None and isValid(action):
                if action.text() != label_text:
                    action.setText(label_text)
                if action.isEnabled() != enabled:
                    action.setEnabled(enabled)

    def toggle_detail(self, index):
        self._prune_details(notify=False)
        if index in self.details:
            self.details[index].close()
            return
        detail = ElectrodeDetail(index, self.fs, parent=self.window_handle)
        detail.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        detail.setPalette(self.window_handle.palette())
        detail.set_light(self.light)
        detail.set_epoch_limits(self.buffer.max_seconds)
        detail.epochRequested.connect(self.set_epoch_seconds)
        if self.matlab_rgb:
            detail.set_matlab_colors(self.matlab_rgb)
        self.link_spectrogram_choice(detail, "colormap")
        self.link_spectrogram_choice(detail, "db_range")
        if not self.auto_gain.isChecked():
            detail.set_scale(self.scale.value())
        settings_action = QAction("Viewer Settings…", detail)
        settings_action.setShortcut("Ctrl+,")
        settings_action.triggered.connect(self.open_settings)
        detail.addAction(settings_action)
        pause_action = QAction(self.freeze.accessibleName(), detail)
        pause_action.setShortcut(QKeySequence(Qt.Key.Key_Space))
        pause_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        pause_action.setEnabled(self.freeze.isEnabled())
        pause_action.triggered.connect(lambda _checked=False, d=detail: self._trigger_pause_shortcut(d))
        detail.addAction(pause_action)
        detail._pause_action = pause_action
        detail.closed.connect(lambda i, d=detail: self.detail_closed(i, d))
        detail.destroyed.connect(lambda _obj=None, i=index, d=detail: self.detail_closed(i, d))
        self.details[index] = detail
        # Stagger new inspection windows but keep each title bar on screen.
        screen = available_screen_geometry(self.window_handle)
        origin = self.window_handle.frameGeometry()
        offset = 24 * ((len(self.details) - 1) % 6)
        x = min(origin.center().x() + offset, screen.right() - detail.width() + 1)
        y = min(origin.top() + MATERIAL_METRICS["toolbarHeight"] + offset, screen.bottom() - detail.height() + 1)
        detail.move(max(screen.left(), x), max(screen.top(), y))
        self.update_selection()
        detail.show()
        self._display_revision = None
        self.refresh()

    def detail_closed(self, index, detail=None):
        if detail is not None and self.details.get(index) is not detail:
            return
        self.details.pop(index, None)
        self._analysis_times.pop(index, None)
        self._analysis_revisions.pop(index, None)
        if isValid(self):
            self.update_selection()

    def update_selection(self):
        self._prune_details(notify=False)
        self._sync_view_segment()
        self.montage.set_active(self.details.keys())
        current = self.pages.currentWidget()
        if current is self.montage:
            n = len(self.details)
            text = "No open electrodes" if not n else f"{n} electrode window" + ("s" if n > 1 else "")
        elif current is self.canvas:
            text = f"Raw traces  ·  {len(self.channels)} channels"
        else:
            plugin_entry = self.plugin_host.entry_for_widget(current) if hasattr(self, "plugin_host") else None
            if plugin_entry is None:
                return
            text = plugin_entry.name
        self.count.setText(text)

    def _teardown_on_close(self):
        self.timer.stop()
        self.gteg_importer.shutdown()
        if self._color_scheme_connected:
            self._color_scheme_connected = False
            try:
                QApplication.styleHints().colorSchemeChanged.disconnect(self.apply_appearance)
            except (RuntimeError, TypeError):
                pass
        try:
            self.plugin_host.unmount_all()
        except Exception as exc:
            print(f"[ViewerWindow] Plugin unmount failed during close: {exc}", file=sys.stderr)
        finally:
            for detail in self._valid_details():
                detail.close()
            dialog = self._valid_settings_dialog()
            if dialog is not None:
                dialog.close()
            upd_dialog = self._valid_update_dialog()
            if upd_dialog is not None:
                upd_dialog.close()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.FocusOut and (
            obj is self.scale or obj is self.scale.lineEdit()
        ):
            QTimer.singleShot(0, self, self._reconcile_auto_gain)
        if obj is self.window_handle and event.type() == QEvent.Type.WindowStateChange:
            self._display_revision = None
        if (obj is self.window_handle and event.type() == QEvent.Type.ApplicationPaletteChange
                and getattr(self, "appearance_mode", None) == "system"):
            self.apply_appearance(QApplication.styleHints().colorScheme())
        if obj is self.window_handle and event.type() == QEvent.Type.Close:
            if self.buffer.recorder.pending or self.recording.worker:
                event.ignore()
                self._close_after_save = True
                if self.recording.save_failed:
                    if self._closing_save_prompt:
                        return True
                    self._closing_save_prompt = True
                    try:
                        self.recording.activate()
                    finally:
                        self._closing_save_prompt = False
                    if not self.recording.worker:
                        self._close_after_save = False
                else:
                    self._finish_recording(reason="window_close")
                return True
            self._teardown_on_close()
        return super().eventFilter(obj, event)

    def finish_pending_close(self, success):
        if self._close_after_save:
            self._close_after_save = False
            if success and isValid(self.window_handle):
                QTimer.singleShot(0, self.window_handle, self.window_handle.close)
        self.refresh()

    def freeze_display(self, frozen):
        if hasattr(self, "gteg_importer"):
            self.gteg_importer.on_display_freeze_changed(bool(frozen))
        self.freeze_action.setText(self.freeze.accessibleName())
        self._sync_detail_pause_actions()
        self.pause_caption.setVisible(frozen)
        self.frozen_at.setVisible(frozen)
        if frozen:
            stamp = self.last_frame_time.toString("HH:mm:ss") if self.last_frame_time.isValid() else "—"
            self.frozen_at.setText(stamp)
            max_raw_s = max(self.seconds, float(self.buffer.max_seconds), 1.0)
            max_spec_s = max(self.epoch_seconds, float(self.buffer.max_seconds) * 2.1, 60.0)
            timed_all = getattr(self.buffer, "timed_all_signal_snapshot", None)
            if callable(timed_all):
                self._frozen_snapshot = timed_all(max_raw_s, analysis_seconds=max_spec_s)
            else:
                f_raw, f_spec, f_aux, f_age, f_last = self.buffer.timed_signal_snapshot(
                    max_raw_s, analysis_seconds=max_spec_s
                )
                self._frozen_snapshot = (f_raw, {self.notch: f_spec}, f_aux, f_age, f_last)
        else:
            self.frozen_at.clear()
            self._frozen_snapshot = None
            self._analysis_times.clear()
            self._analysis_revisions.clear()
        self.refresh(force=True)

    def _collect_active_details(self, now, force, live_display):
        self._prune_details(notify=True)
        details = {i: d for i, d in self.details.items() if d.isVisible() and not d.isMinimized()}
        for index in self.details.keys() - details.keys():
            self._analysis_times.pop(index, None)
            self._analysis_revisions.pop(index, None)
        new_detail = live_display and any(i not in self._analysis_times for i in details)
        due = [i for i in details if now - self._analysis_times.get(i, -math.inf) >= .125]
        if due and not force:
            # Distribute FFT / STFT work across event-loop iterations when
            # multiple electrodes are open. Every raw curve has its own cadence.
            due = [min(due, key=lambda i: self._analysis_times.get(i, -math.inf))]
        analysis_seconds = None
        if due and live_display:
            history = max(details[i].stft_history_seconds(self.epoch_seconds) for i in due)
            analysis_seconds = max(self.epoch_seconds, history)
        return details, due, new_detail, analysis_seconds

    def _dispatch_samples(
        self, raw, spectra, last_sample, details, due, now, main_visible, on_trace_page, stale, *, revision=None, trace_changed=True
    ):
        n = max(1, round(self.seconds * self.fs))
        trace = raw[-n:]
        effective_error = "" if self._is_replay_active() else self.connection_error
        for index, detail in details.items():
            if index in due:
                if trace_changed:
                    detail.set_data(
                        trace[:, index],
                        epoch_seconds=self.epoch_seconds,
                        display_uv_1d=spectra[:, index],
                        notch_hz=None if self.notch == "off" else float(self.notch),
                        trace_seconds=self.seconds,
                        last_sample=last_sample,
                    )
                else:
                    detail.set_spectrum_data(
                        epoch_seconds=self.epoch_seconds,
                        display_uv_1d=spectra[:, index],
                        notch_hz=None if self.notch == "off" else float(self.notch),
                        last_sample=last_sample,
                    )
                self._analysis_times[index] = now
                self._analysis_revisions[index] = revision
            elif trace_changed:
                detail.set_trace_data(trace[:, index], trace_seconds=self.seconds, last_sample=last_sample)
        if main_visible and trace_changed:
            if on_trace_page:
                self.canvas.set_data(trace)
            elif self.pages.currentWidget() is self.montage and not stale and not effective_error:
                self.montage.set_samples(raw[-max(1, round(self.fs)):], self.fs)

    def _update_stream_status(self, age, stale):
        is_replay = self._is_replay_active()
        effective_error = "" if is_replay else self.connection_error
        if effective_error:
            status = "Disconnected"
        elif is_replay:
            status = "Replay"
        elif age is None:
            status = "Waiting" if self.simulated else "Connecting…"
        elif stale:
            status = "Offline"
        elif self.simulated:
            status = "Simulation"
        elif self.test_signal:
            status = "Test signal"
        else:
            status = "Online"
        stalled = bool(
            not is_replay
            and not self.simulated
            and not effective_error
            and age is not None
            and age > STALL_RECOVERY_SECONDS
        )
        if is_replay:
            tip = (
                f"Replaying {self.replay_detail}"
                if self.replay_detail
                else "Replaying imported recording"
            )
        elif effective_error:
            tip = f"Headset disconnected: {effective_error}"
        elif stalled:
            tip = (
                f"No EEG samples received for {age:.0f} s — "
                "click Reconnect or choose View → Open simulation"
            )
        else:
            tip = ""
        if self.stream.toolTip() != tip:
            self.stream.setToolTip(tip)
        context = status
        if self.freeze.isChecked():
            context += " · Display paused"
        frozen_mode = bool(self.freeze.isChecked() or self._frozen_snapshot is not None)
        disconnected = False if frozen_mode else bool(effective_error or (age is not None and stale))
        for detail in self._valid_details():
            detail.set_disconnected(disconnected)
            detail.set_stream_context(context)
        current_reading = (status, self.colors["label"])
        if getattr(self, "_last_reading", None) != current_reading:
            self.stream.setText(status)
            tone = (
                "online" if status == "Online" else
                "offline" if status in ("Disconnected", "Offline") else
                "replay" if status == "Replay" else "neutral"
            )
            self.stream.setProperty("tone", tone)
            self.stream.style().unpolish(self.stream)
            self.stream.style().polish(self.stream)
            self._last_reading = current_reading

    def _update_motion_and_aux(self, aux, revision, telemetry_valid, age, stale, main_visible):
        motion_frame = (revision, telemetry_valid, stale and age is not None)
        if self.inspector_surface.isVisibleTo(self.window_handle) and main_visible:
            if motion_frame != self._motion_frame:
                self.motion.set_motion(
                    aux[:3] if telemetry_valid else None,
                    aux[3:6] if telemetry_valid else None,
                    stale=motion_frame[2],
                )
                self._motion_frame = motion_frame
        else:
            self._motion_frame = None
        if self.aux is not None:
            is_replay = self._is_replay_active()
            synthetic_live = bool(self.simulated and not is_replay)
            value = aux[7] if aux is not None else float("nan")
            counter = f"{value:.0f}" if telemetry_valid and not synthetic_live and math.isfinite(value) else "—"
            self.aux.setText(counter)

    def refresh(self, *, force=False):
        on_trace_page = self.pages.currentWidget() is self.canvas
        now = monotonic()
        frozen_mode = bool(self.freeze.isChecked() or self._frozen_snapshot is not None)
        live_display = not frozen_mode
        cur_gen = getattr(self.buffer, "source_generation", None)
        if live_display and cur_gen != getattr(self, "_source_generation", None):
            self._source_generation = cur_gen
            self._analysis_times.clear()
            self._analysis_revisions.clear()
            self._display_revision = None
            self._motion_frame = None
            if hasattr(self, "motion") and isValid(self.motion):
                self.motion.reset()
            self._sync_motion_heading()
        details, due, new_detail, analysis_seconds = self._collect_active_details(now, force, live_display)
        stale_analysis_due = bool(
            live_display and due and any(self._analysis_revisions.get(i) != self._display_revision for i in due)
        )
        main_visible = not self.window_handle.isMinimized()
        raw_seconds = max(self.seconds, 1.) if details or on_trace_page else 1.
        if not main_visible and not details:
            raw_seconds = 0.
        prev_display_revision = self._display_revision
        raw, spectra, aux, age, last_sample, revision = self.buffer.display_snapshot(
            raw_seconds if live_display else 0.,
            analysis_seconds=analysis_seconds,
            previous_revision=None if (force or new_detail or stale_analysis_due) else prev_display_revision,
        )
        self._display_revision = revision
        trace_changed = bool(force or new_detail or revision != prev_display_revision)
        is_replay = self._is_replay_active()
        frozen_replay = bool(is_replay and frozen_mode and self._frozen_snapshot is not None)
        if frozen_replay:
            _f_raw, _f_spectra, f_aux, f_age, _f_last = self._frozen_snapshot
            aux = f_aux
            age = 0.0 if f_age is None else min(float(f_age), 1.9)
        effective_error = "" if is_replay else self.connection_error
        stale = age is None or age > 2
        if raw is not None and live_display:
            self._dispatch_samples(
                raw,
                spectra,
                last_sample,
                details,
                due,
                now,
                main_visible,
                on_trace_page,
                stale,
                revision=revision,
                trace_changed=trace_changed,
            )
        elif frozen_mode and self._frozen_snapshot is not None:
            f_raw, f_spectra_data, _f_aux, f_age, f_last_sample = self._frozen_snapshot
            if isinstance(f_spectra_data, dict):
                f_spectra = f_spectra_data.get(
                    self.notch,
                    next(iter(f_spectra_data.values())) if f_spectra_data else f_raw,
                )
            else:
                f_spectra = f_spectra_data
            frozen_due = [i for i in details if force or i not in self._analysis_times]
            if len(f_raw) and (force or frozen_due):
                f_stale = f_age is None or f_age > 2
                self._dispatch_samples(
                    f_raw, f_spectra, f_last_sample, details, frozen_due, now, main_visible, on_trace_page, f_stale
                )
        clear_preview = bool(stale or effective_error)
        if live_display:
            if clear_preview and not self._montage_stale:
                self.montage.set_samples(None, self.fs)
            self._montage_stale = clear_preview
        if live_display:
            self.freeze.setEnabled(age is not None)
            on_builtin_page = self.pages.currentWidget() in (self.montage, self.canvas)
            self.freeze_action.setEnabled(
                self.freeze.isEnabled() and (on_builtin_page or self.freeze.isChecked())
            )
            if age is not None:
                self.last_frame_time = QTime.currentTime().addMSecs(-round(age * 1000))
        self._sync_detail_pause_actions()
        self._update_stream_status(age, stale)
        self.recording.set_input_available(not is_replay and not stale and not effective_error)
        if hasattr(self, "record_menu_action"):
            self.record_menu_action.setEnabled(self.record_button.isEnabled())
            self.record_menu_action.setText(
                "Stop and Save Recording"
                if self.buffer.recorder.recording
                else ("Save Recording As…" if self.recording.save_failed else "Record EEG…")
            )
        busy_saving = bool(self.buffer.recorder.pending or self.recording.worker is not None)
        self.import_button.setEnabled(not busy_saving)
        self.import_gteg_action.setEnabled(not busy_saving)
        if hasattr(self, "export_action"):
            self.export_action.setEnabled(not busy_saving)
        self.exit_replay_button.setVisible(is_replay)
        self.exit_replay_button.setEnabled(not busy_saving)
        self.exit_replay_action.setVisible(is_replay)
        self.exit_replay_action.setEnabled(is_replay and not busy_saving)
        has_error = bool(self.connection_error)
        stalled_recovery = bool(
            not is_replay
            and not self.simulated
            and age is not None
            and age > STALL_RECOVERY_SECONDS
        )
        show_recovery = (has_error and not is_replay) or stalled_recovery
        self.retry_button.setVisible(show_recovery)
        self.simulation_action.setVisible(show_recovery)
        self.retry_button.setEnabled(not busy_saving)
        self.simulation_action.setEnabled(not busy_saving)
        telemetry_valid = aux is not None and aux[8] == 1 and not (stale or effective_error)
        self._update_device_readings(
            aux, age, now, telemetry_valid, frozen_replay=frozen_replay
        )
        self._update_motion_and_aux(aux, revision, telemetry_valid, age, stale, main_visible)
        self._update_csv_status()

    def _update_device_readings(self, aux, age, now, telemetry_valid, *, frozen_replay=False):
        is_replay = self._is_replay_active()
        effective_error = "" if is_replay else self.connection_error
        synthetic_live = bool(self.simulated and not is_replay)
        live = age is not None and age <= 2 and not effective_error
        battery = self.battery_icon.value
        sink_scan_time = getattr(self.buffer, "_battery_scan_time", None)
        if not live or synthetic_live:
            battery = None
        elif telemetry_valid and aux is not None and math.isfinite(aux[6]) and 0 <= aux[6] <= 100:
            batt_status = getattr(self.buffer, "battery_status", None)
            b_age = None
            if callable(batt_status):
                _b_lvl, b_age = batt_status()
            if not frozen_replay and b_age is not None and b_age > BATTERY_HOLD_SECONDS:
                battery = None
            else:
                battery = float(aux[6])
                if frozen_replay:
                    self._battery_observed_at = now
                elif b_age is not None:
                    self._battery_observed_at = now - b_age
                else:
                    self._battery_observed_at = now - (age or 0.0)
                self._seen_battery_scan_time = sink_scan_time
        elif frozen_replay:
            if battery is not None:
                self._battery_observed_at = now
            else:
                batt_status = getattr(self.buffer, "battery_status", None)
                if callable(batt_status):
                    b_lvl, b_age = batt_status()
                    if (
                        b_lvl is not None
                        and b_age is not None
                        and math.isfinite(b_lvl)
                        and 0 <= b_lvl <= 100
                        and b_age <= BATTERY_HOLD_SECONDS
                    ):
                        battery = float(b_lvl)
                        self._battery_observed_at = now
                        self._seen_battery_scan_time = sink_scan_time
        else:
            if (
                self._seen_battery_scan_time is not None
                and sink_scan_time is None
                and getattr(self.buffer, "_battery_level", None) is None
            ):
                battery = None
                self._battery_observed_at = -math.inf
                self._seen_battery_scan_time = None
            else:
                used_sink_battery = False
                batt_status = getattr(self.buffer, "battery_status", None)
                if callable(batt_status) and (
                    telemetry_valid or sink_scan_time != self._seen_battery_scan_time
                ):
                    b_lvl, b_age = batt_status()
                    self._seen_battery_scan_time = sink_scan_time
                    if (
                        b_lvl is not None
                        and b_age is not None
                        and math.isfinite(b_lvl)
                        and 0 <= b_lvl <= 100
                        and b_age <= BATTERY_HOLD_SECONDS
                    ):
                        battery = float(b_lvl)
                        self._battery_observed_at = now - b_age
                        used_sink_battery = True
                if not used_sink_battery and now - self._battery_observed_at > BATTERY_HOLD_SECONDS:
                    battery = None
        if battery != self.battery_icon.value:
            self.battery_icon.value = battery
            self.battery_icon.update()
        value = "—" if battery is None else f"{battery:.0f}%"
        if self.battery_text.text() != value:
            self.battery_text.setText(value)
            self.battery_text.setAccessibleName(f"Battery {value}")

        self.health.setVisible(not bool(effective_error))
        if not live:
            self._quality_checked_at = -math.inf
            self.health.setText("Waiting for samples" if age is None else "No recent samples")
        elif synthetic_live:
            self.health.setText("Simulated EEG")
        elif (
            self.inspector_surface.isVisible()
            and not self.window_handle.isMinimized()
            and now - self._quality_checked_at >= 1
        ):
            raw = (
                self._frozen_snapshot[0][-round(2.0 * self.fs):]
                if (frozen_replay and self._frozen_snapshot is not None)
                else self.buffer.raw_snapshot(2.)
            )
            missing = np.count_nonzero(~np.isfinite(raw).any(axis=1))
            if len(raw):
                self.health.setText(f"Missing EEG · {missing}/{len(raw)} samples" if missing else "EEG continuous")
            else:
                self.health.setText("Waiting for samples")
            self._quality_checked_at = now


def install_view(app, args, buffer):
    return ViewerWindow(app.window, args, buffer)
