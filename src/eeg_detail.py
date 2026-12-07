"""Floating raw trace, Fourier spectrum and short-time spectrum for one electrode."""

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QRectF, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QFontMetricsF, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QMainWindow, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
    QVBoxLayout, QWidget,
)

from eeg_band_guide import BandGuide
from eeg_band_panel import BandPowerPanel
from eeg_canvas import CHANNEL_COLORS, CHANNEL_NAMES
from eeg_colormaps import (
    DEFAULT_SPECTROGRAM_MAP, EXACT_MATLAB_MAP, SPECTROGRAM_MAPS, spectrogram_colormap,
)
from eeg_cursor import LinkedTimeCursor
from eeg_detail_widgets import (
    GPYPE_BANDS, STFT_OVERLAP, UNICORN_BANDS, AnalysisCheckBox, _RailShadowLayer,
    _WorkspaceCanvas, band_powers, caption, density_db, detail_stylesheet, visible_peak,
)
from eeg_glass import GlassSurface, resolved_widget_light
from eeg_materials import MATERIAL_METRICS, material_palette, material_tokens
from eeg_spectrum import periodograms, short_time_psd
from eeg_toolbar import (
    CapsuleSwitch, MacComboBox, MacDoubleSpinBox, MacPushButton, MacSpinBox, ToolbarButton,
    use_content_window_title,
)
from eeg_typography import mono_font, ui_font
from eeg_workspace_widgets import available_screen_geometry

__all__ = [
    "AnalysisCheckBox",
    "ElectrodeDetail",
    "GPYPE_BANDS",
    "STFT_OVERLAP",
    "UNICORN_BANDS",
    "_RailShadowLayer",
    "_WorkspaceCanvas",
    "band_powers",
    "caption",
    "density_db",
    "periodograms",
    "short_time_psd",
    "visible_peak",
]


class ElectrodeDetail(QMainWindow):
    closed = Signal(int)
    epochRequested = Signal(float)

    def __init__(self, index: int, sample_rate: float, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setFont(ui_font(13))
        self.index, self.rate = index, sample_rate
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"{CHANNEL_NAMES[index]} · Electrode inspector")
        use_content_window_title(self)
        screen = available_screen_geometry(self)
        self.resize(min(1130, screen.width() - 20), min(825, screen.height() - 55))
        self.setMinimumSize(545, 415)
        self._raw = self._analysis = np.empty(0)
        self._trace_times = np.empty(0)
        self._epoch = 2.
        self._span = 10.
        self._notch = None
        self._last_sample = None
        self._disconnected = False
        self._analysis_note = ""
        self._matlab_rgb = ()
        self._color = CHANNEL_COLORS[index]
        self._stream_context = ""
        self._band_placement = None
        self._suppress_settings_focus = False
        self._restore_settings_focus = False

        frame = QWidget()
        frame.setObjectName("detail")
        self.setCentralWidget(frame)
        body = QVBoxLayout(frame)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self._build_header(index, body)

        self.workspace = _WorkspaceCanvas()
        body.addWidget(self.workspace, 1)
        self.plot_layout = QGridLayout(self.workspace)
        self.plot_layout.setContentsMargins(12, 6, 12, 8)
        self.plot_layout.setSpacing(9)
        self.plot_layout.setRowStretch(0, 2)
        self.plot_layout.setRowStretch(1, 5)
        self.plot_layout.setColumnStretch(0, 1)

        self.analysis_rail = GlassSurface(
            self.workspace, radius=int(MATERIAL_METRICS["panelRadius"]), solid=True
        )
        self.analysis_rail.setFixedWidth(int(MATERIAL_METRICS["analysisRailWidth"]))
        drawer = QVBoxLayout(self.analysis_rail)
        drawer.setContentsMargins(3, 4, 3, 4)
        self.analysis_scroll = self._build_rail()
        drawer.addWidget(self.analysis_scroll)
        self.analysis_rail.hide()

        self._build_plots()
        self.tabs.setCurrentIndex(1)
        self.time_cursor = LinkedTimeCursor(self.trace_plot, self.tf_plot)
        self.band_guide = BandGuide(self.psd_plot, self.tf_plot, self._color)
        self._connect_signals()
        self.set_light(resolved_widget_light(self))
        self._mode_changed(self.tabs.currentIndex())
        self._arrange_workspace(self.width())

    def _build_header(self, index: int, body: QVBoxLayout):
        self.header = GlassSurface(radius=0, solid=True, border_edge="bottom")
        self.header.setObjectName("detailToolbar")
        self.header.setProperty("topBar", True)
        self.header.setFixedHeight(int(MATERIAL_METRICS["detailHeaderHeight"]))
        heading = QHBoxLayout(self.header)
        heading.setContentsMargins(12, 4, 12, 4)
        heading.setSpacing(8)
        self.channel_dot = QLabel()
        self.channel_dot.setObjectName("channelDot")
        self.channel_dot.setFixedSize(10, 10)
        heading.addWidget(self.channel_dot)
        heading.addWidget(caption(CHANNEL_NAMES[index], "channel"))
        self.channel_number = caption("", "secondary")
        heading.addWidget(self.channel_number)
        self.analysis_button = ToolbarButton(
            "gearshape", "Show analysis settings", checked_label="Hide analysis settings"
        )
        self.analysis_button.setObjectName("analysisSettingsButton")
        self.analysis_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        heading.addSpacing(6)
        heading.addWidget(self.analysis_button)
        heading.addStretch()
        self.device_label = caption(f"Unicorn Hybrid Black   ·   {self.rate:g} Hz", "readout")
        heading.addWidget(self.device_label)
        heading.addSpacing(6)

        self.tabs = QStackedWidget()
        self.mode_group = QButtonGroup(self)
        pad = int(MATERIAL_METRICS["segmentPadding"])
        segment = QFrame()
        segment.setObjectName("modeSegment")
        segment.setProperty("segmentContainer", True)
        modes = QHBoxLayout(segment)
        modes.setContentsMargins(pad, pad, pad, pad)
        modes.setSpacing(pad)
        for mode, name in enumerate(("FFT", "STFT", "Band power")):
            button = MacPushButton(name)
            button.setObjectName("analysisMode")
            button.setProperty("segment", True)
            button.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
            button.setFont(ui_font(11, QFont.Weight.DemiBold))
            button.setAccessibleName(("FFT power spectrum", "STFT spectrogram", "Band power")[mode])
            button.setCheckable(True)
            button.setFixedHeight(int(MATERIAL_METRICS["controlHeightCompact"]))
            self.mode_group.addButton(button, mode)
            modes.addWidget(button)
        self.band_button = self.mode_group.button(2)
        heading.addWidget(segment)
        toolbar_row = QHBoxLayout()
        toolbar_row.setContentsMargins(0, 0, 0, 0)
        toolbar_row.addWidget(self.header)
        body.addLayout(toolbar_row)

    def _connect_signals(self):
        self.highlight_band.currentIndexChanged.connect(self._highlight_changed)
        self._sync_highlight_choices()
        self.mode_group.idClicked.connect(self._select_view)
        self.analysis_button.toggled.connect(self._show_settings)
        self.dismiss_settings = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.dismiss_settings.activated.connect(self._dismiss_settings_from_keyboard)
        self.dismiss_settings.setEnabled(False)
        self.workspace.installEventFilter(self)

        self.auto.toggled.connect(lambda _checked=False: self._plot_trace())
        self.gain.valueChanged.connect(lambda step: self.set_scale(10 ** (step / 1000.)))
        self.gain.sliderReleased.connect(self._reconcile_auto_fit)
        self.sensitivity.valueChanged.connect(self.set_scale)
        self.sensitivity.editingFinished.connect(self._on_sensitivity_editing_finished)
        self.sensitivity.installEventFilter(self)
        if self.sensitivity.lineEdit() is not None:
            self.sensitivity.lineEdit().installEventFilter(self)
        self.tabs.currentChanged.connect(self._mode_changed)
        self.epoch_control.valueChanged.connect(self._request_epoch)
        self.preset.idClicked.connect(self._preset_changed)
        self.psd_units.currentIndexChanged.connect(self._plot_spectrum)
        self.freq_range.currentIndexChanged.connect(self._range_changed)
        self.min_hz.valueChanged.connect(self._range_changed)
        self.max_hz.valueChanged.connect(self._range_changed)
        self.time_span.currentIndexChanged.connect(self._plot_spectrum)
        self.db_range.currentIndexChanged.connect(self._plot_spectrum)
        self.colormap.currentIndexChanged.connect(self._update_colormap)
        self.marker.toggled.connect(self._update_markers)
        self.marker_hz.valueChanged.connect(self._update_markers)
        self.harmonics.valueChanged.connect(self._update_markers)

    @staticmethod
    def _add_rail_field(rail: QVBoxLayout, title: str, control: QWidget) -> QLabel:
        row = QHBoxLayout()
        control.setFont(mono_font(12) if isinstance(control, QAbstractSpinBox) else ui_font(12))
        if isinstance(control, MacComboBox):
            control.setSizeAdjustPolicy(MacComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            control.setMinimumContentsLength(11)
        label = caption(title, "field")
        label.setBuddy(control)
        row.addWidget(label)
        row.addStretch()
        row.addWidget(control)
        rail.addLayout(row)
        return label

    def _build_frequency_controls(self, rail: QVBoxLayout, nyquist: float):
        self.freq_range = MacComboBox()
        self.freq_range.setAccessibleName("Spectral frequency range")
        for upper in sorted({min(25., nyquist), min(50., nyquist), nyquist}):
            self.freq_range.addItem(f"0–{upper:g} Hz", upper)
        self.freq_range.addItem("Custom…", "custom")
        self.freq_range.setCurrentIndex(self.freq_range.findData(min(50., nyquist)))
        self._add_rail_field(rail, "Range", self.freq_range)

        self.custom_range = QWidget()
        bounds = QHBoxLayout(self.custom_range)
        bounds.setContentsMargins(0, 0, 0, 0)
        bounds.setSpacing(4)
        self.min_hz = MacDoubleSpinBox()
        self.max_hz = MacDoubleSpinBox()
        for spin, name, value in (
            (self.min_hz, "Minimum frequency", 0.),
            (self.max_hz, "Maximum frequency", min(50., nyquist)),
        ):
            spin.setFont(mono_font(12))
            spin.setRange(0., nyquist)
            spin.setDecimals(2)
            spin.setValue(value)
            spin.setSingleStep(.25)
            spin.setKeyboardTracking(False)
            spin.setAccessibleName(name)
            spin.setToolTip(name + " (Hz)")
        self.max_hz.setSuffix(" Hz")
        bounds.addWidget(self.min_hz, 1)
        bounds.addWidget(QLabel("–"))
        bounds.addWidget(self.max_hz, 1)
        rail.addWidget(self.custom_range)
        self.custom_range.hide()

    def _build_spectral_controls(self, rail: QVBoxLayout):
        self.psd_units = MacComboBox()
        self.psd_units.addItems(["Linear PSD", "Log PSD · dB"])
        self.psd_units.setAccessibleName("FFT power density scale")
        self.psd_units.setToolTip("dB relative to 1 µV²/Hz")
        self.units_label = self._add_rail_field(rail, "Scale", self.psd_units)

        self.time_span = MacComboBox()
        self.time_span.setAccessibleName("Spectrogram time span")
        self._set_time_spans(60)
        self.span_label = self._add_rail_field(rail, "Time scale", self.time_span)

        self.colormap = MacComboBox()
        self.colormap.setAccessibleName("Spectrogram color map")
        for name in SPECTROGRAM_MAPS:
            display = "Intan RHX" if name == "Intan" else name.removeprefix("MATLAB · ")
            self.colormap.addItem(display, name)
        self.colormap.setCurrentIndex(self.colormap.findData(DEFAULT_SPECTROGRAM_MAP))
        self.colormap.setToolTip(DEFAULT_SPECTROGRAM_MAP)
        self.map_label = self._add_rail_field(rail, "Color map", self.colormap)

        self.db_range = MacComboBox()
        self.db_range.setAccessibleName("Spectrogram color scale in decibels relative to one µV²/Hz")
        for low, high in ((-40, 40), (-30, 20), (-60, 0), (-20, 40), (-80, 0), (-100, -20)):
            self.db_range.addItem(f"{low}…{high} dB".replace("-", "−"), (low, high))
        self.db_range.setCurrentIndex(1)
        self.db_label = self._add_rail_field(rail, "Color limits", self.db_range)

        self.epoch_control = MacDoubleSpinBox()
        self.epoch_control.setRange(max(2, round(.25 * self.rate)) / self.rate, 60.)
        self.epoch_control.setDecimals(3)
        self.epoch_control.setSingleStep(.25)
        self.epoch_control.setSuffix(" s")
        self.epoch_control.setAccessibleName("Analysis epoch duration")
        self.epoch_control.setToolTip("FFT and STFT window length for all open electrodes")
        self.epoch_control.setKeyboardTracking(False)
        self.epoch_control.setValue(self._epoch)
        self._add_rail_field(rail, "Epoch", self.epoch_control)
        self.resolution = caption("", "readout")
        rail.addWidget(self.resolution)

    def _build_marker_controls(self, rail: QVBoxLayout, nyquist: float):
        line = QFrame()
        line.setObjectName("detailDivider")
        line.setFixedHeight(1)
        rail.addWidget(line)

        marker_row = QHBoxLayout()
        self.marker = CapsuleSwitch("Marker")
        self.marker.setFont(ui_font(12))
        self.marker.setAccessibleName("Show reference frequency marker")
        marker_row.addWidget(self.marker)
        marker_row.addStretch()
        self.marker_hz = MacDoubleSpinBox()
        self.marker_hz.setFont(mono_font(12))
        self.marker_hz.setDecimals(2)
        self.marker_hz.setRange(.01, nyquist)
        self.marker_hz.setSingleStep(.25)
        self.marker_hz.setValue(min(10., nyquist))
        self.marker_hz.setSuffix(" Hz")
        self.marker_hz.setKeyboardTracking(False)
        self.marker_hz.setAccessibleName("Reference marker frequency")
        marker_row.addWidget(self.marker_hz)
        rail.addLayout(marker_row)

        self.harmonics = MacSpinBox()
        self.harmonics.setRange(0, 9)
        self.harmonics.setAccessibleName("Number of additional frequency harmonics")
        self.harmonics_label = self._add_rail_field(rail, "Harmonics", self.harmonics)
        self.highlight_band = MacComboBox()
        self.highlight_band.setAccessibleName("Highlight a frequency band")
        self._add_rail_field(rail, "Highlight band", self.highlight_band)

    def _build_rail(self):
        scroll = QScrollArea()
        scroll.setObjectName("detailRail")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setObjectName("analysisViewport")
        scroll.viewport().setAutoFillBackground(False)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("railContent")
        scroll.setWidget(content)
        content.setAutoFillBackground(False)
        rail = QVBoxLayout(content)
        rail.setContentsMargins(13, 12, 13, 14)
        rail.setSpacing(6)
        rail.addWidget(caption("Analysis settings", "section"))

        nyquist = self.rate / 2
        self._build_frequency_controls(rail, nyquist)
        self._build_spectral_controls(rail)
        self._build_marker_controls(rail, nyquist)
        rail.addStretch()
        return scroll

    def _build_trace_card(self):
        self.trace_card = QFrame()
        self.trace_card.setObjectName("traceCanvas")
        trace = QVBoxLayout(self.trace_card)
        trace.setContentsMargins(9, 8, 9, 4)
        trace.setSpacing(1)
        tools = QHBoxLayout()
        tools.setSpacing(10)
        tools.addWidget(caption("Raw EEG", "section"))
        tools.addStretch()
        self.auto = CapsuleSwitch("Auto-fit")
        self.auto.setFont(ui_font(12))
        self.auto.setChecked(True)
        self.sensitivity = MacDoubleSpinBox()
        self.sensitivity.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.sensitivity.setFont(mono_font(12))
        self.sensitivity.lineEdit().setFont(mono_font(12))
        self.sensitivity.setObjectName("rawGainEditor")
        self.sensitivity.setDecimals(2)
        self.sensitivity.setRange(.01, 1000000.)
        self.sensitivity.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.sensitivity.setKeyboardTracking(False)
        self.sensitivity.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.sensitivity.lineEdit().setTextMargins(0, 0, 0, 0)
        self.sensitivity.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.sensitivity.setFixedHeight(int(MATERIAL_METRICS["controlHeight"]))
        max_gain_w = math.ceil(
            QFontMetricsF(self.sensitivity.lineEdit().font()).horizontalAdvance("1000000.00 µV/div")
        ) + 22
        self.sensitivity.setFixedWidth(max_gain_w)
        self.sensitivity.setValue(20.)
        self.sensitivity.setSuffix(" µV/div")
        self.sensitivity.setAccessibleName("Raw trace vertical sensitivity")
        self.sensitivity.setToolTip("Type a value in µV/div or adjust with the up and down arrow keys.")
        self.gain = QSlider(Qt.Orientation.Horizontal)
        self.gain.setObjectName("detailGainSlider")
        self.gain.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.gain.setRange(-2000, 6000)
        self.gain.setValue(round(1000 * math.log10(self.sensitivity.value())))
        self.gain.setMaximumWidth(116)
        self.gain.setMinimumWidth(72)
        self.gain.setAccessibleName("Raw trace gain")
        for control in (self.auto, self.gain, self.sensitivity):
            tools.addWidget(control)
        trace.addLayout(tools)
        self.trace_plot = self.plot("Potential (µV)", "Time from latest sample (s)")
        self.trace_plot.getAxis("left").setWidth(None)
        self.trace_plot.getAxis("left").setStyle(autoReduceTextSpace=False)
        # The cosmetic one-pixel pen uses Qt's fast raster path for dense traces.
        self.trace_curve = self.trace_plot.plot(
            pen=pg.mkPen(self._color, width=1), connect="finite", antialias=True
        )
        trace.addWidget(self.trace_plot, 1)
        self.plot_layout.addWidget(self.trace_card, 0, 0)

    def _build_spectral_card(self):
        self.spectral_card = QFrame()
        self.spectral_card.setObjectName("spectrumCanvas")
        spectral = QVBoxLayout(self.spectral_card)
        spectral.setContentsMargins(9, 8, 9, 5)
        spectral.setSpacing(2)
        spectral_heading = QHBoxLayout()
        self.spectral_title = caption("", "section")
        self.peak_label = caption("", "readout")
        spectral_heading.addWidget(self.spectral_title)
        spectral_heading.addStretch()
        spectral_heading.addWidget(self.peak_label)
        spectral.addLayout(spectral_heading)
        self.psd_plot = self.plot("PSD (µV²/Hz)", "Frequency (Hz)")
        self.psd_plot.getAxis("left").setWidth(None)
        self.psd_curve = self.psd_plot.plot(pen=pg.mkPen(self._color, width=1.6), antialias=True)
        self.tf_plot = self.plot("Frequency (Hz)", "Window center from latest sample (s)")
        trace_axis = self.trace_plot.getAxis("left")
        trace_axis.setToolTip("Potential (µV)")
        trace_axis.geometryChanged.connect(self._align_time_axes)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.tf_plot.addItem(self.image)
        self.db_scale = pg.ColorBarItem(
            values=self.db_range.currentData(),
            width=11,
            colorMap=spectrogram_colormap(self.colormap.currentData()),
            interactive=False,
            label="dB",
        )
        self.db_scale.setImageItem(self.image, insert_in=self.tf_plot.getPlotItem())
        # Endpoint labels are centered on the ends of the gradient. Reserve text
        # space *inside* the graphics viewport, shared by the image and its scale.
        endpoint_font = mono_font(11)
        self.db_scale.axis.setStyle(tickFont=endpoint_font)
        endpoint_margin = math.ceil(QFontMetricsF(endpoint_font, self.tf_plot).height() / 2) + 3
        layout = self.tf_plot.getPlotItem().layout
        left, _, right, _ = layout.getContentsMargins()
        layout.setContentsMargins(left, endpoint_margin, right, endpoint_margin)
        self._set_db_limits(self.db_range.currentData())
        self.tabs.addWidget(self.psd_plot)
        self.tabs.addWidget(self.tf_plot)
        spectral.addWidget(self.tabs, 1)
        self.status = caption("", "readout")
        self.status.setWordWrap(True)
        spectral.addWidget(self.status)
        self.plot_layout.addWidget(self.spectral_card, 1, 0)

    def _build_band_dock(self):
        self.band_panel = BandPowerPanel(self._color, channel_name=CHANNEL_NAMES[self.index])
        self.preset = self.band_panel.preset
        self.band_surface = GlassSurface(radius=int(MATERIAL_METRICS["panelRadius"]), solid=True)
        self.band_surface.setObjectName("bandSurface")
        band_layout = QVBoxLayout(self.band_surface)
        band_layout.setContentsMargins(0, 0, 0, 0)
        self.band_scroll = QScrollArea()
        self.band_scroll.setObjectName("bandScroll")
        self.band_scroll.viewport().setObjectName("bandViewport")
        self.band_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.band_scroll.setWidgetResizable(True)
        self.band_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.band_scroll.setWidget(self.band_panel)
        self.band_panel.setAutoFillBackground(False)
        self.band_scroll.viewport().setAutoFillBackground(False)
        band_layout.addWidget(self.band_scroll)

    def _build_marker_lines(self):
        self.marker_lines = []
        for _harmonic in range(self.harmonics.maximum() + 1):
            pair = []
            for graph, angle in ((self.psd_plot, 90), (self.tf_plot, 0)):
                line = pg.InfiniteLine(angle=angle, movable=False)
                line.setZValue(8)
                graph.addItem(line, ignoreBounds=True)
                pair.append(line)
            self.marker_lines.append(pair)

    def _build_plots(self):
        self._build_trace_card()
        self._build_spectral_card()
        self._build_band_dock()
        self._build_marker_lines()

    @staticmethod
    def plot(left, bottom):
        graph = pg.PlotWidget()
        graph.setMinimumSize(80, 70)
        graph.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        graph.setLabel("left", left)
        graph.setLabel("bottom", bottom)
        graph.getAxis("left").setWidth(56)
        graph.getPlotItem().hideButtons()
        graph.setMenuEnabled(False)
        graph.showGrid(x=True, y=True, alpha=.16)
        graph.setMouseEnabled(x=False, y=False)
        return graph

    def _align_time_axes(self):
        raw_axis = self.trace_plot.getAxis("left")
        title = "Potential (µV)"
        label = raw_axis.label
        # AxisItem appends a space and QTextDocument pads both ends of the title.
        title_width = (QFontMetricsF(label.font()).horizontalAdvance(title + " ")
                       + 2 * label.document().documentMargin())
        caption_text = title if raw_axis.height() >= math.ceil(title_width) else "µV"
        if raw_axis.labelText != caption_text:
            raw_axis.setLabel(caption_text)
            raw_axis.resizeEvent()  # Recenter the new text within the existing axis.
        # Long absolute potentials need more tick space. Keep the spectrogram's
        # start aligned with the raw trace as pyqtgraph measures its actual ticks.
        width = max(48., raw_axis.width())
        axis = self.tf_plot.getAxis("left")
        if axis.fixedWidth != width:
            axis.setWidth(width)

    def set_light(self, light):
        colors = material_tokens(light)
        surface, ink, muted = colors["canvas"], colors["label"], colors["secondary"]
        self.setPalette(material_palette(colors))
        self.centralWidget().setStyleSheet(detail_stylesheet(colors, self._color))
        self.header.set_light(light)
        self.analysis_rail.set_light(light)
        self.workspace.shadow_layer.set_light(light)
        self.band_surface.set_light(light)
        self.analysis_button.setPalette(material_palette(colors))
        self.analysis_button.set_light(light)
        for control in (
            self.auto, self.marker, self.freq_range, self.min_hz, self.max_hz,
            self.psd_units, self.time_span, self.colormap, self.db_range,
            self.epoch_control, self.marker_hz, self.harmonics,
            self.highlight_band, self.sensitivity,
        ):
            control.set_light(light)
        self.band_guide.set_light(light)
        self.band_panel.set_light(light)
        self.time_cursor.set_light(light)
        axes = [self.db_scale.axis, self.db_scale.getAxis("left")]
        for graph in (self.trace_plot, self.psd_plot, self.tf_plot):
            graph.setBackground(surface)
            axes.extend(graph.getAxis(name) for name in ("bottom", "left"))
        for axis in axes:
            axis.setStyle(tickFont=mono_font(11))
            axis.label.setFont(ui_font(12))
            axis.setPen(pg.mkPen(muted, width=.65))
            axis.setTextPen(muted)
            axis.setLabel(axis.labelText, color=muted)
        for h, pair in enumerate(self.marker_lines):
            for line in pair:
                line.setPen(pg.mkPen(ink if h == 0 else muted, width=1,
                                     style=Qt.PenStyle.DashLine if h == 0 else Qt.PenStyle.DotLine))
        self._axis_color = muted

    def _mode_changed(self, index):
        fft = index == 0
        self.mode_group.button(index).setChecked(True)
        self.spectral_title.setText("Power spectrum" if fft else "Spectrogram")
        # The STFT color bar is calibrated in dB only.
        self.psd_units.setVisible(fft)
        self.units_label.setVisible(fft)
        for widget in (self.time_span, self.span_label, self.colormap, self.map_label,
                       self.db_range, self.db_label):
            widget.setVisible(not fft)
        self._size_settings_drawer()
        self._plot_spectrum()
        self._arrange_workspace(self.workspace.width())

    def _preset_changed(self):
        self._sync_highlight_choices()
        self._plot_spectrum()
        self._arrange_workspace(self.workspace.width())

    def _bands(self):
        return UNICORN_BANDS if self.preset.checkedId() == 0 else GPYPE_BANDS

    def _sync_highlight_choices(self):
        previous = self.highlight_band.currentData()
        with QSignalBlocker(self.highlight_band):
            self.highlight_band.clear()
            self.highlight_band.addItem("Off", None)
            for name, _, _ in self._bands():
                self.highlight_band.addItem(name, name)
            self.highlight_band.setCurrentIndex(max(0, self.highlight_band.findData(previous)))
        self._highlight_changed()

    def _highlight_changed(self):
        name = self.highlight_band.currentData()
        self.band_guide.set_band(next((band for band in self._bands() if band[0] == name), None))

    def set_disconnected(self, disconnected):
        disconnected = bool(disconnected)
        if self._disconnected != disconnected:
            self._disconnected = disconnected
            self.band_panel.set_disconnected(disconnected)
            if not disconnected and self._analysis.size:
                self._plot_spectrum()
            else:
                self._update_status_label()

    def _update_status_label(self):
        prefix = "Disconnected · " if self._disconnected else ""
        self.status.setText(prefix + self._analysis_note)

    def _set_db_limits(self, levels):
        self.db_scale.setLevels(levels)
        low, high = levels
        # Always label the calibrated ends. Let the axis omit intermediate
        # ten-decibel ticks on shorter charts while retaining the major ticks.
        decibels = range(math.ceil(low / 10) * 10, math.ceil(high / 10) * 10, 10)
        major = sorted({low, high, *(v for v in decibels if v % 20 == 0)})
        minor = [v for v in decibels if v not in major]
        self.db_scale.axis.setTicks([[(v, f"{v:g}") for v in group] for group in (major, minor)])

    def _select_view(self, mode):
        if mode < self.tabs.count():
            self.tabs.setCurrentIndex(mode)
        self._arrange_workspace(self.workspace.width())

    def _arrange_workspace(self, width, height=None):
        compact = width < 800
        height = self.workspace.height() if height is None else height
        margins = self.plot_layout.contentsMargins()
        rows_height = height - margins.top() - margins.bottom() - self.plot_layout.verticalSpacing()
        lower_height = min(rows_height * 5 / 7, rows_height - self.trace_card.minimumSizeHint().height())
        # On tall screens the raw trace can span both columns. On laptops all
        # meters get the full right column if they cannot fit beside the spectrum.
        panel_size = self.band_panel.sizeHint().expandedTo(self.band_panel.minimumSizeHint())
        fits_below_raw = lower_height >= panel_size.height()
        placement = "compact" if compact else "lower" if fits_below_raw else "full"
        if placement != self._band_placement:
            self._band_placement = placement
            self.plot_layout.removeWidget(self.trace_card)
            self.plot_layout.removeWidget(self.band_surface)
            self.plot_layout.addWidget(self.trace_card, 0, 0, 1, 2 if placement == "lower" else 1)
            if placement == "compact":
                self.plot_layout.addWidget(self.band_surface, 0, 0, 2, 1, Qt.AlignmentFlag.AlignCenter)
            elif placement == "lower":
                self.plot_layout.addWidget(self.band_surface, 1, 1, Qt.AlignmentFlag.AlignTop)
            else:
                self.plot_layout.addWidget(self.band_surface, 0, 1, 2, 1, Qt.AlignmentFlag.AlignTop)
        if not compact and self.band_button.isChecked():
            self.mode_group.button(self.tabs.currentIndex()).setChecked(True)
        bands_only = compact and self.band_button.isChecked()
        self.band_button.setVisible(compact)
        self.trace_card.setVisible(not bands_only)
        self.spectral_card.setVisible(not bands_only)
        if compact:
            rail_width = max(1, min(460, width - margins.left() - margins.right()))
        else:
            rail_width = max(1, panel_size.width(), min(280, round(width * .26)))
        # A five-band preset should not leave a seven-band sheet of empty glass.
        available = lower_height if placement == "lower" else height - margins.top() - margins.bottom()
        self.band_surface.setFixedSize(rail_width, max(1, min(panel_size.height(), int(available))))
        self.band_surface.setVisible(not compact or bands_only)
        self._update_channel_caption(width)
        self.device_label.setVisible(width >= 820)

    def set_stream_context(self, context):
        if self._stream_context != context:
            self._stream_context = context
            self._update_channel_caption(self.workspace.width())

    def _update_channel_caption(self, width):
        number = f"Channel {self.index + 1} of {len(CHANNEL_NAMES)}" if width >= 650 else ""
        text = " · ".join(part for part in (number, self._stream_context) if part)
        if self.channel_number.text() != text:
            self.channel_number.setText(text)
        self.channel_number.setVisible(bool(text))

    def _remove_app_event_filter(self):
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

    def _clear_settings_rail_focus(self):
        focused = QApplication.focusWidget()
        if focused is not None and (
            focused is self.analysis_rail or self.analysis_rail.isAncestorOf(focused)
        ):
            focused.clearFocus()

    def _collapse_settings_silently(self):
        self._remove_app_event_filter()
        self.dismiss_settings.setEnabled(False)
        self._clear_settings_rail_focus()
        self.analysis_rail.hide()
        self.workspace.sync_rail_shadow(self.analysis_rail, False)
        if self.analysis_button.isChecked():
            self._suppress_settings_focus = True
            try:
                self.analysis_button.setChecked(False)
            finally:
                self._suppress_settings_focus = False

    def _show_settings(self, visible, *, restore_focus: bool = False):
        should_restore = bool(
            (restore_focus or self._restore_settings_focus) and not self._suppress_settings_focus
        )
        if not visible and not should_restore:
            self._clear_settings_rail_focus()
        self.analysis_rail.setVisible(visible)
        self.dismiss_settings.setEnabled(visible)
        if visible:
            self._size_settings_drawer()
            self.workspace.sync_rail_shadow(self.analysis_rail, True)
            self.freq_range.setFocus()
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self)
        else:
            self.workspace.sync_rail_shadow(self.analysis_rail, False)
            self._remove_app_event_filter()
            if should_restore:
                self.analysis_button.setFocus(Qt.FocusReason.TabFocusReason)

    def _dismiss_settings_from_keyboard(self):
        if self.analysis_button.isChecked():
            self._restore_settings_focus = True
            try:
                self.analysis_button.setChecked(False)
            finally:
                self._restore_settings_focus = False
        else:
            self._show_settings(False, restore_focus=True)

    def _size_settings_drawer(self):
        content_height = self.analysis_scroll.widget().sizeHint().height() + 8
        drawer_height = max(1, min(content_height, self.workspace.height() - 10))
        self.analysis_rail.setGeometry(8, 5, max(1, self.analysis_rail.width()), drawer_height)
        if self.analysis_rail.isVisible():
            self.workspace.sync_rail_shadow(self.analysis_rail, True)

    def eventFilter(self, obj, event):
        if obj is self.workspace and event.type() == QEvent.Type.Resize:
            size = event.size()
            self._arrange_workspace(size.width(), size.height())
            self._size_settings_drawer()
        elif event.type() == QEvent.Type.FocusOut and (
            obj is self.sensitivity or obj is self.sensitivity.lineEdit()
        ):
            QTimer.singleShot(0, self, self._reconcile_auto_fit)
        elif (event.type() == QEvent.Type.MouseButtonPress and self.analysis_button.isChecked()
              and isinstance(obj, QWidget) and obj.window() is self
              and obj is not self.analysis_button and obj is not self.analysis_rail
              and not self.analysis_rail.isAncestorOf(obj)):
            self.analysis_button.setChecked(False)
        return super().eventFilter(obj, event)

    def _update_colormap(self):
        name = self.colormap.currentData()
        self.db_scale.setColorMap(spectrogram_colormap(name, matlab_rgb=self._matlab_rgb))
        self.colormap.setToolTip(name)

    def set_matlab_colors(self, rgb_list):
        """Make an imported RGB table available and redraw if it is already in use."""
        colors = tuple(rgb_list or ())
        if not colors:
            return
        self._matlab_rgb = colors
        if self.colormap.findData(EXACT_MATLAB_MAP) == -1:
            self.colormap.addItem("Imported RGB", EXACT_MATLAB_MAP)
        if self.colormap.currentData() == EXACT_MATLAB_MAP:
            self._update_colormap()

    def _frequency_bounds(self):
        upper = self.freq_range.currentData()
        if upper == "custom":
            return self.min_hz.value(), self.max_hz.value()
        return 0., upper

    def _range_changed(self):
        self.custom_range.setVisible(self.freq_range.currentData() == "custom")
        self._size_settings_drawer()
        with QSignalBlocker(self.min_hz), QSignalBlocker(self.max_hz):
            self.min_hz.setMaximum(max(0., self.max_hz.value() - .01))
            self.max_hz.setMinimum(min(self.rate / 2, self.min_hz.value() + .01))
        self._plot_spectrum()

    def _set_time_spans(self, capacity):
        selected = self.time_span.currentData() or 5.
        choices = sorted({min(seconds, capacity) for seconds in (2, 5, 10, 20, 30, 60)})
        with QSignalBlocker(self.time_span):
            self.time_span.clear()
            for seconds in choices:
                self.time_span.addItem(f"{seconds:g} s", seconds)
            nearest = min(choices, key=lambda seconds: abs(seconds - selected))
            self.time_span.setCurrentIndex(self.time_span.findData(nearest))

    def stft_history_seconds(self, epoch_seconds=None):
        """History required for the leftmost complete displayed window."""
        epoch = self._epoch if epoch_seconds is None else epoch_seconds
        n = max(2, round(epoch * self.rate))
        hop = max(1, round(n * (1 - STFT_OVERLAP)))
        return self.time_span.currentData() + (n + hop) / self.rate

    def _update_markers(self):
        marked = self.marker.isChecked()
        self.marker_hz.setEnabled(marked)
        self.harmonics.setEnabled(marked)
        self.harmonics_label.setEnabled(marked)
        lower, upper = self._frequency_bounds()
        for n, pair in enumerate(self.marker_lines):
            hz = (n + 1) * self.marker_hz.value()
            show = marked and n <= self.harmonics.value() and lower <= hz <= upper
            for line in pair:
                if show:
                    line.setValue(hz)
                line.setVisible(show)

    def hideEvent(self, event):
        self._collapse_settings_silently()
        super().hideEvent(event)

    def closeEvent(self, event):
        self._collapse_settings_silently()
        detach = getattr(self.time_cursor, "detach", None)
        if callable(detach):
            detach()
        guide_detach = getattr(self.band_guide, "detach", None)
        if callable(guide_detach):
            guide_detach()
        self.closed.emit(self.index)
        super().closeEvent(event)

    def set_epoch_limits(self, max_seconds):
        max_s = max(self.epoch_control.minimum(), float(max_seconds))
        prev_epoch = self._epoch
        prev_span = self.time_span.currentData()
        with QSignalBlocker(self.epoch_control):
            self.epoch_control.setMaximum(max_s)
            realized = max(2, round(self.epoch_control.value() * self.rate)) / self.rate
            self.epoch_control.setValue(realized)
        self._epoch = realized
        self._set_time_spans(max_s)
        if self._epoch != prev_epoch or self.time_span.currentData() != prev_span:
            self._plot_spectrum()

    def _request_epoch(self, seconds):
        # Display the realized FFT length after rounding to whole samples.
        seconds = max(2, round(seconds * self.rate)) / self.rate
        self._epoch = seconds
        with QSignalBlocker(self.epoch_control):
            self.epoch_control.setValue(seconds)
        self._plot_spectrum()
        self.epochRequested.emit(seconds)

    def set_scale(self, uv_per_div):
        with QSignalBlocker(self.auto), QSignalBlocker(self.gain), QSignalBlocker(self.sensitivity):
            self.auto.setChecked(uv_per_div is None)
            if uv_per_div is not None:
                self.sensitivity.setValue(uv_per_div)
                self.gain.setValue(round(1000 * math.log10(self.sensitivity.value())))
        self._plot_trace()

    def set_data(self, raw_uv_1d, *, epoch_seconds, display_uv_1d=None, notch_hz=None,
                 trace_seconds=None, last_sample=None):
        self._analysis = np.asarray(raw_uv_1d if display_uv_1d is None else display_uv_1d, dtype=float)
        self._epoch, self._notch, self._last_sample = epoch_seconds, notch_hz, last_sample
        if self.epoch_control.value() != epoch_seconds:
            with QSignalBlocker(self.epoch_control):
                self.epoch_control.setValue(epoch_seconds)
        self.set_trace_data(raw_uv_1d, trace_seconds=trace_seconds, last_sample=last_sample, rescale=True)
        self._plot_spectrum()

    def set_spectrum_data(self, *, epoch_seconds, display_uv_1d, notch_hz=None, last_sample=None):
        """Catch up deferred spectral/band analysis without redrawing an unchanged raw trace."""
        self._analysis = np.asarray(display_uv_1d, dtype=float)
        self._epoch, self._notch, self._last_sample = epoch_seconds, notch_hz, last_sample
        if self.epoch_control.value() != epoch_seconds:
            with QSignalBlocker(self.epoch_control):
                self.epoch_control.setValue(epoch_seconds)
        self.time_cursor.set_data(self._raw, self._analysis, self.rate,
                                  trace_end=last_sample, analysis_end=self._last_sample)
        self._plot_spectrum()

    def set_trace_data(self, raw_uv_1d, *, trace_seconds=None, last_sample=None, rescale=False):
        """Advance the raw strip between spectral updates, keeping each acquired sample."""
        rescale = rescale or not self._raw.size
        if trace_seconds is not None and trace_seconds != self._span:
            self._span = trace_seconds
            rescale = True
        self._raw = np.asarray(raw_uv_1d, dtype=float)[-max(2, round(self.rate * self._span)):]
        if self._trace_times.size != self._raw.size:
            self._trace_times = (np.arange(self._raw.size) - self._raw.size + 1) / self.rate
        self.trace_curve.setData(self._trace_times, self._raw)
        if rescale:
            self._plot_trace()
        self.time_cursor.set_data(self._raw, self._analysis, self.rate,
                                  trace_end=last_sample, analysis_end=self._last_sample)

    def _reconcile_auto_fit(self):
        if self.auto.isChecked():
            self._plot_trace()

    def _on_sensitivity_editing_finished(self):
        if self.auto.isChecked() and not self.gain.isSliderDown():
            self._plot_trace(force_sync=True)

    def _plot_trace(self, *, force_sync: bool = False):
        data = self._raw
        self.trace_plot.setXRange(-self._span, 0., padding=0)
        valid = data[np.isfinite(data)]
        center = np.median(valid) if valid.size else 0.
        if self.auto.isChecked():
            scale = max(.1, float(np.percentile(np.abs(valid - center), 98)) / 1.7) if valid.size else 20.
            scale = max(self.sensitivity.minimum(), min(self.sensitivity.maximum(), scale))
            sens_edit = self.sensitivity.lineEdit()
            editing_gain = (
                self.sensitivity.hasFocus()
                or (sens_edit is not None and sens_edit.hasFocus())
                or self.gain.isSliderDown()
            )
            if force_sync or not editing_gain:
                with QSignalBlocker(self.sensitivity), QSignalBlocker(self.gain):
                    self.sensitivity.setValue(scale)
                    self.gain.setValue(round(1000 * math.log10(self.sensitivity.value())))
                scale = self.sensitivity.value()
        else:
            scale = self.sensitivity.value()
        self.trace_plot.getAxis("left").setTickSpacing(major=scale, minor=scale / 2)
        self.trace_plot.setYRange(center - 2 * scale, center + 2 * scale, padding=0)

    def _update_fft_plot(self, freq, density, amplitudes, lower, upper, log):
        shown = amplitudes[(freq >= lower) & (freq <= upper) & np.isfinite(amplitudes)]
        if log:
            top = float(np.ceil(np.max(shown))) + 3 if shown.size else 0.
            bottom = max(top - 100., float(np.min(shown)) - 3.) if shown.size else -100.
        else:
            top = max(1e-6, float(np.max(shown)) * 1.05) if shown.size else 1.
            bottom = 0.
        self.psd_plot.setYRange(bottom, top, padding=0)
        peak = visible_peak(freq, density, upper, lower)
        if peak is None:
            return ""
        units = "dB re 1 µV²/Hz" if log else "µV²/Hz"
        return f"Peak {freq[peak]:g} Hz  ·  {amplitudes[peak]:.3g} {units}"

    def _format_analysis_note(self, n, complete, fft_tab, has_frames=True):
        note = f"{n} samples · Hann"
        if self._notch not in (None, 0, "off"):
            note += f" · Notch {float(self._notch):g} Hz"
        else:
            note += " · Notch off"
        if self._analysis.size < n:
            note += f" · Collecting {self._analysis.size}/{n} samples"
        elif not complete:
            note += " · Gap in latest epoch"
        if not fft_tab:
            if not has_frames and complete:
                note += " · Waiting for first aligned frame"
            note += " · dB re 1 µV²/Hz"
        return note

    def _plot_spectrum(self):
        bands = self._bands()
        n = max(2, round(self._epoch * self.rate))
        values = [np.nan] * len(bands)
        lower, upper = self._frequency_bounds()
        log = self.psd_units.currentIndex() == 1
        fft_tab = self.tabs.currentIndex() == 0
        density_label = "dB re 1 µV²/Hz" if log else "PSD (µV²/Hz)"
        if self.psd_plot.getAxis("left").labelText != density_label:
            self.psd_plot.setLabel("left", density_label, color=self._axis_color)
        if self.band_guide.frequency_range != (lower, upper):
            self.psd_plot.setXRange(lower, upper, padding=0)
            self.tf_plot.setYRange(lower, upper, padding=0)
            self.band_guide.set_range(lower, upper)
            self._update_markers()
        levels = self.db_range.currentData()
        if tuple(self.db_scale.levels()) != tuple(levels):
            self._set_db_limits(levels)
        peak_text = ""
        complete = self._analysis.size >= n and np.isfinite(self._analysis[-n:]).all()
        if complete:
            freq, density = periodograms(self._analysis[-n:], self.rate)
            amplitudes = density_db(density) if log else density
            self.psd_curve.setData(freq, amplitudes, connect="finite", antialias=True)
            if fft_tab:
                peak_text = self._update_fft_plot(freq, density, amplitudes, lower, upper, log)
            values = band_powers(freq, density, bands)
        else:
            self.psd_curve.clear()
        self.band_panel.set_values(bands, values, n / self.rate)
        self.resolution.setText(f"Δt {n/self.rate:g} s   ·   Δf {self.rate/n:.3g} Hz")
        has_frames = True
        if not fft_tab:
            has_frames = self._plot_stft(n)
            hop = max(1, round(n * (1 - STFT_OVERLAP)))
            peak_text = f"Hop {hop/self.rate:g} s"
        self.peak_label.setText(peak_text)
        self._analysis_note = self._format_analysis_note(n, complete, fft_tab, has_frames=has_frames)
        self._update_status_label()

    def _plot_stft(self, n):
        seconds = self.time_span.currentData()
        # X=0 is the newest acquired sample. The most recent complete FFT has a
        # center (n−1)/2 samples earlier. Anchor the view to its right bin edge.
        hop_samples = max(1, round(n * (1 - STFT_OVERLAP)))
        levels = self.db_range.currentData()
        history = self._analysis[-(math.ceil(seconds * self.rate) + n + hop_samples):]
        times, freq, power, hop = short_time_psd(
            history, n, self.rate, last_sample=self._last_sample, overlap=STFT_OVERLAP
        )
        latest_center = times[-1] if times.size else -(n - 1) / (2 * self.rate)
        right = latest_center + hop / 2
        self.tf_plot.setXRange(right - seconds, right, padding=0)
        if not times.size:
            self.image.clear()
            return False
        db = 10 * np.log10(np.maximum(power.T, 1e-12))
        self.image.setImage(db, autoLevels=False, levels=levels)
        self.image.setRect(QRectF(times[0] - hop / 2, -freq[1] / 2,
                                  len(times) * hop, len(freq) * freq[1]))
        return True
