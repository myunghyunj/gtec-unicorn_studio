"""Main Qt workspace for Alpha Ring Runner (`plugins/alpha_ring_runner/workspace.py`).

Combines:
- Concentric 8–12 Hz target gauge (`ConcentricRingWidget`, masked during `Without Aid`)
- Side-scrolling runner character (`RunnerTrackWidget`, with `Panels ▸` / `◂ Panels` fold button)
- Live & frozen-trial 2–25 Hz STFT `8–12 Hz` pulse-train spectrogram (`PulseSpectrogramWidget`)
- Foldable right-hand protocol & multi-participant `Without Aid` vs. `With Aid` comparison sidebar
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

import numpy as np

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2] / "src", _HERE.parents[2]):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
    from unicorn_hardware_check import ensure_qt_plugin_path

    ensure_qt_plugin_path()

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal  # noqa: E402
from PySide6.QtGui import QFont, QKeyEvent  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eeg_glass import GlassSurface  # noqa: E402
from eeg_materials import material_metrics, material_palette, material_tokens  # noqa: E402
from eeg_nf_dsp import (  # noqa: E402
    AlphaEstimate,
    ArtifactAndTiltGuard,
    ArtifactStatus,
    PosteriorAlphaTracker,
)
from eeg_plugin_sdk import release_host_inspector_fold, sync_host_inspector_fold  # noqa: E402
from eeg_typography import apply_viewer_font, mono_font, ui_font  # noqa: E402

from .canvas_widgets import (  # noqa: E402
    ConcentricRingWidget,
    PairedComparisonChartWidget,
    PulseSpectrogramWidget,
    REPLAY_BADGE_TEXT,
    RunnerTrackWidget,
)
from .engine import (  # noqa: E402
    AlphaRingRunnerEngine,
    DualAnchorCalibrator,
    RingCalibrationResult,
    VALID_BOOST_MODES,
    VALID_CONDITIONS,
)
from .experiment_store import ExperimentStore  # noqa: E402
from .spectrogram_buffer import PulseSpectrogramBuffer  # noqa: E402

_STREAM_STALL_TIMEOUT_S: float = 2.0


class _DockedRunnerGlass(GlassSurface):
    """Docked sidebar card keeping backdrop empty (`0` main-thread `grab()` blur stalls)."""

    def __init__(self, parent: Optional[QWidget] = None, *, radius: int = 14) -> None:
        super().__init__(parent, radius=radius)
        self._sources = ()

    def set_backdrop(self, *widgets: Any) -> None:  # noqa: ARG002
        self._sources = ()
        self._backdrop = self._backdrop.__class__()
        self.update()


def _runner_stylesheet(t: dict[str, str]) -> str:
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
    primary_fill = t.get("primaryFill", "#0071e3")
    primary_hover = t.get("primaryHover", "#0068d3")
    primary_pressed = t.get("primaryPressed", "#005dbd")
    primary_ink = t.get("primaryInk", "#ffffff")
    return f"""
QWidget#alphaRingRunnerWorkspace {{
    background: {canvas};
}}
QWidget#alphaRingRunnerWorkspace QLabel {{
    background: transparent;
    border: none;
    color: {label};
}}
QWidget#alphaRingRunnerWorkspace QLabel[role="secondary"] {{
    color: {secondary};
}}
QWidget#alphaRingRunnerWorkspace QLabel[role="section"] {{
    font-weight: 600;
}}
QWidget#alphaRingRunnerWorkspace QCheckBox {{
    color: {label};
    spacing: 6px;
}}
QWidget#alphaRingRunnerWorkspace QPushButton,
QWidget#alphaRingRunnerWorkspace QComboBox {{
    background: {control};
    border: 1px solid {hairline};
    border-radius: {ctrl_r}px;
    color: {label};
    padding: 4px 9px;
}}
QWidget#alphaRingRunnerWorkspace QPushButton:hover,
QWidget#alphaRingRunnerWorkspace QComboBox:hover {{
    background: {hover};
}}
QWidget#alphaRingRunnerWorkspace QPushButton:pressed,
QWidget#alphaRingRunnerWorkspace QPushButton:checked {{
    background: {active};
}}
QWidget#alphaRingRunnerWorkspace QPushButton:disabled {{
    color: {secondary};
}}
QWidget#alphaRingRunnerWorkspace QPushButton[accent="primary"] {{
    background: {primary_fill};
    border: 1px solid {primary_hover};
    color: {primary_ink};
    font-weight: 600;
}}
QWidget#alphaRingRunnerWorkspace QPushButton[accent="primary"]:hover {{
    background: {primary_hover};
}}
QWidget#alphaRingRunnerWorkspace QPushButton[accent="primary"]:pressed {{
    background: {primary_pressed};
}}
QWidget#alphaRingRunnerWorkspace QPushButton[accent="teal"] {{
    background: #0F766E;
    border: 1px solid #0D9488;
    color: #F0FDFA;
    font-weight: 600;
}}
QWidget#alphaRingRunnerWorkspace QPushButton[accent="teal"]:hover {{
    background: #0D9488;
}}
QWidget#alphaRingRunnerWorkspace QFrame#runnerCanvasHud QPushButton#runnerHudFoldBtn {{
    background: rgba(30, 41, 59, 210);
    border: 1px solid rgba(148, 163, 184, 110);
    border-radius: 8px;
    color: #F8FAFC;
    padding: 3px 9px;
    font-weight: 600;
}}
QWidget#alphaRingRunnerWorkspace QFrame#runnerCanvasHud QPushButton#runnerHudFoldBtn:hover {{
    background: rgba(51, 65, 85, 235);
}}
QWidget#alphaRingRunnerWorkspace QPushButton:focus,
QWidget#alphaRingRunnerWorkspace QComboBox:focus,
QWidget#alphaRingRunnerWorkspace QCheckBox:focus {{
    border: {focus_w}px solid {accent};
}}
QWidget#alphaRingRunnerWorkspace QComboBox QAbstractItemView {{
    background: {panel};
    color: {label};
    selection-background-color: {accent};
}}
"""


class AlphaRingRunnerWorkspace(QWidget):
    """Complete Qt page for Alpha Ring Runner neurofeedback & paired group comparison."""

    sidePanelsFoldedChanged = Signal(bool)
    replayActiveChanged = Signal(bool)

    def __init__(
        self,
        *,
        viewer: Any = None,
        guard_mode: str = "dry_cap",
        channel_mode: str = "oz",
        boost_mode: str = "pulse",
        parent: Optional[QWidget] = None,
    ) -> None:
        self._light: bool = False
        super().__init__(parent)
        apply_viewer_font(self)
        self.setObjectName("alphaRingRunnerWorkspace")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._viewer: Any = viewer
        self._side_panels_folded: bool = False
        self._disconnected_hold: bool = False

        self._dsp_lock = threading.RLock()
        self.tracker = PosteriorAlphaTracker(channel_mode=channel_mode)
        self.guard = ArtifactAndTiltGuard(guard_mode=guard_mode, channel_mode=channel_mode)
        self.calibrator = DualAnchorCalibrator()
        self.engine = AlphaRingRunnerEngine(channel_mode=channel_mode, boost_mode=boost_mode)
        self.spectrogram = PulseSpectrogramBuffer(span_s=60.0, channel_mode=channel_mode)
        self.store = ExperimentStore(("P1",))

        # Separate replay-only DSP buffers so host `.gteg` replay never pollutes live trials
        self._replay_active: bool = False
        self._source_generation: Optional[int] = None
        self._replay_source_generation: Optional[int] = None
        self._replay_tracker = PosteriorAlphaTracker(channel_mode=channel_mode)
        self._replay_spectrogram = PulseSpectrogramBuffer(span_s=60.0, channel_mode=channel_mode)
        self._replay_engine = AlphaRingRunnerEngine(channel_mode=channel_mode, boost_mode=boost_mode)

        self._last_tick_mono_s: float = time.monotonic()
        self._last_valid_frame_mono_s: Optional[float] = None
        self._last_status: Optional[ArtifactStatus] = None
        self._latest_rec_sample_idx: Optional[int] = None
        self._recorded_events: list[dict[str, Any]] = []
        self._recording_active: bool = False
        self._sealed_recording_snapshot: Optional[tuple[dict[str, Any], list[dict[str, Any]]]] = None
        self._rec_base_estimates: int = 0
        self._rec_base_bt_resets: int = 0
        self._rec_accum_estimates: int = 0
        self._rec_accum_bt_resets: int = 0
        self._shown_cal_stage: str = "idle"
        self._pending_cal_ui_result: Optional[RingCalibrationResult] = None
        self._pending_ui_sync: bool = False
        self._pending_status_note: Optional[str] = None

        self._build_ui()
        self.set_light(bool(getattr(viewer, "light", False)) if viewer is not None else False)
        self._refresh_scoreboard_ui()

    # --- Properties ---

    @property
    def side_panels_folded(self) -> bool:
        return self._side_panels_folded

    @property
    def replay_active(self) -> bool:
        return self._replay_active

    @property
    def channel_mode(self) -> str:
        return self.engine.channel_mode

    @property
    def boost_mode(self) -> str:
        return self.engine.boost_mode

    # --- UI Construction ---

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(10)

        # Left visual stage (expands across full window width when side columns fold)
        stage_col = QVBoxLayout()
        stage_col.setContentsMargins(0, 0, 0, 0)
        stage_col.setSpacing(8)

        top_stage = QHBoxLayout()
        top_stage.setContentsMargins(0, 0, 0, 0)
        top_stage.setSpacing(8)
        self.ring_widget = ConcentricRingWidget()
        self.runner_widget = RunnerTrackWidget()
        self.runner_widget.foldPanelsRequested.connect(self.toggle_side_panels)
        top_stage.addWidget(self.ring_widget, 4)
        top_stage.addWidget(self.runner_widget, 6)
        stage_col.addLayout(top_stage, 5)

        self.spectrogram_widget = PulseSpectrogramWidget()
        stage_col.addWidget(self.spectrogram_widget, 4)
        root.addLayout(stage_col, 1)

        # Right foldable sidebar column (312 px)
        self.side_panel = QWidget()
        self.side_panel.setObjectName("runnerSidePanel")
        self.side_panel.setFixedWidth(312)
        side_lay = QVBoxLayout(self.side_panel)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.setSpacing(8)

        # Card 1: Participant, Signal Status & Personal Calibration
        self.setup_card = _DockedRunnerGlass(radius=14)
        c1 = QVBoxLayout(self.setup_card)
        c1.setContentsMargins(12, 10, 12, 10)
        c1.setSpacing(6)

        hdr1 = QHBoxLayout()
        hdr1.setSpacing(6)
        title1 = QLabel("Alpha Ring Protocol")
        title1.setProperty("role", "section")
        title1.setFont(ui_font(12, QFont.Weight.DemiBold))
        hdr1.addWidget(title1)
        hdr1.addStretch(1)

        self.signal_pill = QLabel("WARMUP")
        self.signal_pill.setObjectName("runnerSignalPill")
        self.signal_pill.setFont(ui_font(10, QFont.Weight.Bold))
        hdr1.addWidget(self.signal_pill)

        self.sidebar_fold_button = QPushButton("▸")
        self.sidebar_fold_button.setFixedSize(26, 22)
        self.sidebar_fold_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sidebar_fold_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_fold_button.setToolTip("Fold side columns to maximize task view")
        self.sidebar_fold_button.clicked.connect(self.toggle_side_panels)
        hdr1.addWidget(self.sidebar_fold_button)
        c1.addLayout(hdr1)

        part_row = QHBoxLayout()
        part_row.setSpacing(6)
        part_lbl = QLabel("Participant")
        part_lbl.setProperty("role", "secondary")
        part_lbl.setFont(ui_font(11))
        part_row.addWidget(part_lbl)
        self.participant_combo = QComboBox()
        self.participant_combo.setFont(ui_font(11))
        self.participant_combo.addItem("P1", "P1")
        self.participant_combo.currentIndexChanged.connect(self._on_participant_combo_changed)
        part_row.addWidget(self.participant_combo, 1)
        self.add_participant_button = QPushButton("+ Next")
        self.add_participant_button.setFont(ui_font(11))
        self.add_participant_button.setToolTip("Add and select next participant (P2, P3, …)")
        self.add_participant_button.clicked.connect(self.select_next_new_participant)
        part_row.addWidget(self.add_participant_button)
        c1.addLayout(part_row)

        ch_row = QHBoxLayout()
        ch_row.setSpacing(6)
        ch_lbl = QLabel("Electrode")
        ch_lbl.setProperty("role", "secondary")
        ch_lbl.setFont(ui_font(11))
        ch_row.addWidget(ch_lbl)
        self.channel_combo = QComboBox()
        self.channel_combo.setFont(ui_font(11))
        self.channel_combo.addItem("Oz (Ch 7 · 8–12 Hz)", "oz")
        self.channel_combo.addItem("PO7 + Oz + PO8 Mean", "posterior_mean")
        self.channel_combo.currentIndexChanged.connect(self._on_channel_combo_changed)
        ch_row.addWidget(self.channel_combo, 1)
        c1.addLayout(ch_row)

        bm_row = QHBoxLayout()
        bm_row.setSpacing(6)
        bm_lbl = QLabel("Boost Mode")
        bm_lbl.setProperty("role", "secondary")
        bm_lbl.setFont(ui_font(11))
        bm_row.addWidget(bm_lbl)
        self.boost_mode_combo = QComboBox()
        self.boost_mode_combo.setFont(ui_font(11))
        self.boost_mode_combo.addItem("Dash Pulse (Pulse Train)", "pulse")
        self.boost_mode_combo.addItem("Continuous In-Ring", "continuous")
        self.boost_mode_combo.currentIndexChanged.connect(self._on_boost_mode_changed)
        bm_row.addWidget(self.boost_mode_combo, 1)
        c1.addLayout(bm_row)

        cal_row = QHBoxLayout()
        cal_row.setSpacing(6)
        self.calibrate_dual_button = QPushButton("Calibrate (20 s EO+EC)")
        self.calibrate_dual_button.setFont(ui_font(11))
        self.calibrate_dual_button.clicked.connect(lambda: self.toggle_calibration("dual_20s"))
        cal_row.addWidget(self.calibrate_dual_button, 3)
        self.calibrate_quick_button = QPushButton("Quick 10 s")
        self.calibrate_quick_button.setFont(ui_font(11))
        self.calibrate_quick_button.clicked.connect(lambda: self.toggle_calibration("quick_10s"))
        cal_row.addWidget(self.calibrate_quick_button, 2)
        c1.addLayout(cal_row)

        anchors_row = QHBoxLayout()
        anchors_row.setSpacing(6)
        self.anchors_label = QLabel("Low 4.0 µV² · Ring [5.6–10.5] · High 12.0 µV²")
        self.anchors_label.setProperty("role", "secondary")
        self.anchors_label.setFont(mono_font(10))
        self.anchors_label.setWordWrap(True)
        anchors_row.addWidget(self.anchors_label, 1)
        self.reset_cal_button = QPushButton("Reset")
        self.reset_cal_button.setFont(ui_font(10))
        self.reset_cal_button.setToolTip("Reset active participant calibration anchors to defaults")
        self.reset_cal_button.clicked.connect(self.reset_participant_calibration)
        anchors_row.addWidget(self.reset_cal_button)
        c1.addLayout(anchors_row)
        side_lay.addWidget(self.setup_card)

        # Card 2: 1-Minute Condition Runs (Warmup / Without Aid / With Aid)
        self.trials_card = _DockedRunnerGlass(radius=14)
        c2 = QVBoxLayout(self.trials_card)
        c2.setContentsMargins(12, 10, 12, 10)
        c2.setSpacing(6)

        title2 = QLabel("1-Minute Distance Trials")
        title2.setProperty("role", "section")
        title2.setFont(ui_font(12, QFont.Weight.DemiBold))
        c2.addWidget(title2)

        row_w = QHBoxLayout()
        row_w.setSpacing(6)
        self.warmup_button = QPushButton("Warmup (15 s)")
        self.warmup_button.setFont(ui_font(11))
        self.warmup_button.setToolTip("Watch concentric ring & character boost together for 15 s")
        self.warmup_button.clicked.connect(lambda: self.start_condition("warmup"))
        row_w.addWidget(self.warmup_button, 1)
        self.stop_trial_button = QPushButton("Stop")
        self.stop_trial_button.setFont(ui_font(11))
        self.stop_trial_button.setEnabled(False)
        self.stop_trial_button.clicked.connect(self.stop_active_trial)
        row_w.addWidget(self.stop_trial_button)
        c2.addLayout(row_w)

        row_conds = QHBoxLayout()
        row_conds.setSpacing(6)
        self.without_aid_button = QPushButton("1. Without Aid (60 s)")
        self.without_aid_button.setProperty("accent", "primary")
        self.without_aid_button.setFont(ui_font(11))
        self.without_aid_button.setToolTip("60 s clean-EEG run with concentric ring masked")
        self.without_aid_button.clicked.connect(lambda: self.start_condition("without_aid"))
        row_conds.addWidget(self.without_aid_button, 1)

        self.with_aid_button = QPushButton("2. With Aid (60 s)")
        self.with_aid_button.setProperty("accent", "teal")
        self.with_aid_button.setFont(ui_font(11))
        self.with_aid_button.setToolTip("60 s clean-EEG run with real-time concentric ring feedback")
        self.with_aid_button.clicked.connect(lambda: self.start_condition("with_aid"))
        row_conds.addWidget(self.with_aid_button, 1)
        c2.addLayout(row_conds)

        self.mask_spec_checkbox = QCheckBox("Mask live STFT during Without-Aid")
        self.mask_spec_checkbox.setFont(ui_font(11))
        self.mask_spec_checkbox.setChecked(True)
        self.mask_spec_checkbox.setToolTip(
            "Prevent the live spectrogram from acting as a visual aid during Without-Aid; "
            "reveals the full 60 s alpha pulse train automatically when the run finishes."
        )
        c2.addWidget(self.mask_spec_checkbox)

        self.status_note = QLabel("Select P1, calibrate 20 s, then run Without Aid & With Aid (60 s each).")
        self.status_note.setProperty("role", "secondary")
        self.status_note.setFont(ui_font(10))
        self.status_note.setWordWrap(True)
        c2.addWidget(self.status_note)
        side_lay.addWidget(self.trials_card)

        # Card 3: Multi-Participant Group Comparison & Export
        self.score_card = _DockedRunnerGlass(radius=14)
        c3 = QVBoxLayout(self.score_card)
        c3.setContentsMargins(12, 10, 12, 10)
        c3.setSpacing(6)

        title3 = QLabel("Group Comparison (1-Min Distance)")
        title3.setProperty("role", "section")
        title3.setFont(ui_font(12, QFont.Weight.DemiBold))
        c3.addWidget(title3)

        self.group_stats_label = QLabel("Paired 0/1 · Complete both 60 s runs to compare")
        self.group_stats_label.setProperty("role", "secondary")
        self.group_stats_label.setFont(mono_font(10))
        self.group_stats_label.setWordWrap(True)
        c3.addWidget(self.group_stats_label)

        self.comparison_chart = PairedComparisonChartWidget()
        c3.addWidget(self.comparison_chart)

        exp_row = QHBoxLayout()
        exp_row.setSpacing(6)
        self.export_csv_button = QPushButton("Export CSV…")
        self.export_csv_button.setFont(ui_font(11))
        self.export_csv_button.clicked.connect(self.prompt_export_csv)
        exp_row.addWidget(self.export_csv_button, 1)
        self.export_json_button = QPushButton("Export JSON…")
        self.export_json_button.setFont(ui_font(11))
        self.export_json_button.clicked.connect(self.prompt_export_json)
        exp_row.addWidget(self.export_json_button, 1)
        c3.addLayout(exp_row)
        side_lay.addWidget(self.score_card)

        side_lay.addStretch(1)
        root.addWidget(self.side_panel)

        for ctrl in (
            self.participant_combo,
            self.add_participant_button,
            self.channel_combo,
            self.boost_mode_combo,
            self.calibrate_dual_button,
            self.calibrate_quick_button,
            self.reset_cal_button,
            self.warmup_button,
            self.stop_trial_button,
            self.without_aid_button,
            self.with_aid_button,
            self.mask_spec_checkbox,
            self.export_csv_button,
            self.export_json_button,
            self.sidebar_fold_button,
            self.runner_widget.fold_panels_button,
        ):
            ctrl.installEventFilter(self)

        self._sync_cal_buttons()
        self._update_anchors_readout()
        self._apply_signal_pill("warmup", "WARMUP")

    def eventFilter(self, watched: Any, ev: QEvent) -> bool:
        if (
            ev.type() == QEvent.Type.ShortcutOverride
            and isinstance(ev, QKeyEvent)
            and isinstance(watched, QWidget)
            and watched.isEnabled()
        ):
            mods = ev.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
            if mods == Qt.KeyboardModifier.NoModifier and ev.key() == Qt.Key.Key_Space:
                ev.accept()
                return True
        return super().eventFilter(watched, ev)

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride and isinstance(ev, QKeyEvent):
            mods = ev.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
            if mods == Qt.KeyboardModifier.NoModifier and ev.key() == Qt.Key.Key_Space:
                fw = QApplication.focusWidget()
                if fw is not None and (fw is self or self.isAncestorOf(fw)):
                    ev.accept()
                    return True
        return super().event(ev)

    # --- Theme & Foldable Side Columns ---

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        tokens = material_tokens(self._light)
        self.setPalette(material_palette(tokens))
        self.setStyleSheet(_runner_stylesheet(tokens))
        self.ring_widget.set_light(self._light)
        self.runner_widget.set_light(self._light)
        self.spectrogram_widget.set_light(self._light)
        self.comparison_chart.set_light(self._light)
        for card in (self.setup_card, self.trials_card, self.score_card):
            card.set_light(self._light)

    def _apply_signal_pill(self, kind: str, text: str) -> None:
        t = material_tokens(self._light)
        if kind == "replay":
            bg = t.get("replayFill", "#ebe4fb" if self._light else "#332158")
            fg = t.get("replayInk", "#5b21b6" if self._light else "#ddd6fe")
        elif kind == "ok":
            bg = t.get("onlineFill", "#dceee2" if self._light else "#203a2b")
            fg = t.get("onlineInk", "#245c3c" if self._light else "#a1dfb4")
        elif kind == "hold":
            bg = t.get("offlineFill", "#f6e1e0" if self._light else "#492c30")
            fg = t.get("offlineInk", "#8f3436" if self._light else "#f4b5b9")
        else:
            bg = t.get("badgeFill", "#e6e7e9" if self._light else "#3b3d41")
            fg = t.get("badgeInk", "#41434a" if self._light else "#e2e3e6")
        self.signal_pill.setText(text)
        self.signal_pill.setStyleSheet(
            f"QLabel#runnerSignalPill {{ background: {bg}; color: {fg}; "
            "border-radius: 8px; padding: 2px 7px; font-weight: 700; }"
        )

    def restore_host_inspector_if_needed(self) -> None:
        release_host_inspector_fold(self._viewer, self)

    def _sync_host_inspector_fold_state(self) -> None:
        sync_host_inspector_fold(self._viewer, self, folded=self._side_panels_folded)

    def set_side_panels_folded(self, folded: bool, *, sync_host_inspector: bool = True) -> None:
        target = bool(folded)
        changed = target != self._side_panels_folded
        self._side_panels_folded = target
        self.side_panel.setVisible(not target)
        self.runner_widget.set_side_panels_folded(target)
        if sync_host_inspector:
            self._sync_host_inspector_fold_state()
        if changed:
            self.sidePanelsFoldedChanged.emit(target)
        if self.isVisible():
            self.runner_widget.setFocus(Qt.FocusReason.OtherFocusReason)

    def toggle_side_panels(self) -> bool:
        self.set_side_panels_folded(not self._side_panels_folded)
        return self._side_panels_folded

    # --- Participant, Calibration & Condition Actions ---

    def _update_anchors_readout(self) -> None:
        rin, rout = self.engine.ring_bounds_uv2
        self.anchors_label.setText(
            f"Low {self.engine.p_low_uv2:.1f} · Ring [{rin:.1f}–{rout:.1f}] · High {self.engine.p_high_uv2:.1f} µV²"
        )

    def _on_participant_combo_changed(self, _idx: int) -> None:
        pid = self.participant_combo.currentData()
        if pid:
            self.select_participant(str(pid))

    def _flush_recording_tracker_deltas_locked(self) -> None:
        if self._recording_active:
            self._rec_accum_estimates += max(0, int(self.tracker.estimate_count) - self._rec_base_estimates)
            self._rec_accum_bt_resets += max(0, int(self.tracker.bt_reset_count) - self._rec_base_bt_resets)
        self._rec_base_estimates = int(self.tracker.estimate_count)
        self._rec_base_bt_resets = int(self.tracker.bt_reset_count)

    def _reset_live_dsp_buffers_locked(self, *, channel_mode: str) -> None:
        self._flush_recording_tracker_deltas_locked()
        self.tracker.reset()
        self.tracker.set_channel_mode(channel_mode)
        self._rec_base_estimates = int(self.tracker.estimate_count)
        self._rec_base_bt_resets = int(self.tracker.bt_reset_count)
        self.guard.reset()
        self.guard.set_channel_mode(channel_mode)
        self.spectrogram.reset()
        self.spectrogram.set_channel_mode(channel_mode)
        self.engine.clear_live_readings()

    def _reset_replay_dsp_locked(self, *, channel_mode: str, boost_mode: str) -> None:
        self._replay_tracker.reset()
        self._replay_tracker.set_channel_mode(channel_mode)
        self._replay_spectrogram.reset()
        self._replay_spectrogram.set_channel_mode(channel_mode)
        self._replay_engine.abort_trial()
        self._replay_engine.set_calibrating(False)
        self._replay_engine.reset_calibration_to_defaults()
        self._replay_engine.set_channel_mode(channel_mode)
        self._replay_engine.set_boost_mode(boost_mode)
        self._replay_engine.clear_live_readings()

    def _sync_participant_combo_to_active(self) -> None:
        cur_id = self.engine.participant_id
        idx = self.participant_combo.findData(cur_id)
        if idx >= 0 and self.participant_combo.currentIndex() != idx:
            with QSignalBlocker(self.participant_combo):
                self.participant_combo.setCurrentIndex(idx)

    def select_participant(self, participant_id: str) -> str:
        if self._replay_active:
            self._sync_participant_combo_to_active()
            return self.engine.participant_id
        with self._dsp_lock:
            if self._replay_active:
                cur_id = self.engine.participant_id
            else:
                rec = self.store.ensure_participant(participant_id)
                cur_id = rec.participant_id
                if self.calibrator.active:
                    self.calibrator.cancel()
                    self.engine.set_calibrating(False)
                if self.engine.trial_running:
                    abort_evs = self.engine.abort_trial(
                        mono_s=time.monotonic(),
                        recorded_sample_index=self._latest_rec_sample_idx,
                    )
                    self._append_recorded_events(abort_evs)
                    self.spectrogram.end_trial()
                self.engine.set_participant_id(rec.participant_id)
                # Always wipe all per-channel `_mode_anchors` before applying participant calibration
                self.engine.reset_calibration_to_defaults()
                if rec.calibration is not None:
                    self.engine.set_calibration(rec.calibration)
                self._reset_live_dsp_buffers_locked(channel_mode=self.engine.channel_mode)
        if self._replay_active:
            self._sync_participant_combo_to_active()
            return cur_id
        self._shown_cal_stage = "idle"

        ch_idx = self.channel_combo.findData(self.engine.channel_mode)
        if ch_idx >= 0 and self.channel_combo.currentIndex() != ch_idx:
            with QSignalBlocker(self.channel_combo):
                self.channel_combo.setCurrentIndex(ch_idx)

        idx = self.participant_combo.findData(cur_id)
        if idx < 0:
            with QSignalBlocker(self.participant_combo):
                self.participant_combo.addItem(cur_id, cur_id)
                self.participant_combo.setCurrentIndex(self.participant_combo.count() - 1)
        elif self.participant_combo.currentIndex() != idx:
            with QSignalBlocker(self.participant_combo):
                self.participant_combo.setCurrentIndex(idx)

        self._sync_cal_buttons()
        self._update_anchors_readout()
        self._refresh_scoreboard_ui()
        self._sync_visual_widgets_immediate()
        self.status_note.setText(f"Selected {cur_id}. Calibrate 20 s or start a 1-minute trial.")
        return cur_id

    def reset_participant_calibration(self) -> None:
        """Reset the active participant's personal anchors to clean defaults and flush stale DSP buffers."""
        if self._replay_active:
            return
        with self._dsp_lock:
            if self._replay_active:
                return
            if self.calibrator.active:
                self.calibrator.cancel()
                self.engine.set_calibrating(False)
            if self.engine.trial_running:
                abort_evs = self.engine.abort_trial(
                    mono_s=time.monotonic(),
                    recorded_sample_index=self._latest_rec_sample_idx,
                )
                self._append_recorded_events(abort_evs)
                self.spectrogram.end_trial()
            rec = self.store.ensure_participant(self.engine.participant_id)
            rec.calibration = None
            self.engine.reset_calibration_to_defaults()
            self._reset_live_dsp_buffers_locked(channel_mode=self.engine.channel_mode)
        self._shown_cal_stage = "idle"
        self._sync_cal_buttons()
        self._update_anchors_readout()
        self._refresh_scoreboard_ui()
        self._sync_visual_widgets_immediate()
        self.status_note.setText(f"Reset {self.engine.participant_id} anchors to defaults.")

    def select_next_new_participant(self) -> str:
        if self._replay_active:
            return self.engine.participant_id
        with self._dsp_lock:
            if self._replay_active:
                return self.engine.participant_id
            rec = self.store.add_next_participant()
        return self.select_participant(rec.participant_id)

    def add_next_participant(self) -> str:
        return self.select_next_new_participant()

    def _on_channel_combo_changed(self, _idx: int) -> None:
        mode = self.channel_combo.currentData()
        if mode in ("oz", "posterior_mean"):
            self.set_channel_mode(str(mode))

    def set_channel_mode(self, mode: str) -> None:
        if mode not in ("oz", "posterior_mean"):
            return
        aborted_trial = False
        aborted_cal = False
        with self._dsp_lock:
            changed = mode != self.engine.channel_mode
            replay_changed = (
                self._replay_engine.channel_mode != mode
                or self._replay_tracker.channel_mode != mode
                or self._replay_spectrogram.channel_mode != mode
            )
            if changed:
                if self.calibrator.active:
                    self.calibrator.cancel()
                    self.engine.set_calibrating(False)
                    aborted_cal = True
                if self.engine.trial_running:
                    abort_evs = self.engine.abort_trial(
                        mono_s=time.monotonic(),
                        recorded_sample_index=self._latest_rec_sample_idx,
                    )
                    self._append_recorded_events(abort_evs)
                    self.spectrogram.end_trial()
                    aborted_trial = True
                self.engine.set_channel_mode(mode)
                self._reset_live_dsp_buffers_locked(channel_mode=mode)
                self._reset_replay_dsp_locked(channel_mode=mode, boost_mode=self.engine.boost_mode)
            elif replay_changed:
                self.tracker.set_channel_mode(mode)
                self.guard.set_channel_mode(mode)
                self.spectrogram.set_channel_mode(mode)
                self._reset_replay_dsp_locked(channel_mode=mode, boost_mode=self.engine.boost_mode)
            else:
                self.tracker.set_channel_mode(mode)
                self.guard.set_channel_mode(mode)
                self.spectrogram.set_channel_mode(mode)
                self._replay_tracker.set_channel_mode(mode)
                self._replay_spectrogram.set_channel_mode(mode)
                self._replay_engine.set_channel_mode(mode)
        if changed:
            self._shown_cal_stage = "idle"
        idx = self.channel_combo.findData(mode)
        if idx >= 0 and self.channel_combo.currentIndex() != idx:
            with QSignalBlocker(self.channel_combo):
                self.channel_combo.setCurrentIndex(idx)
        self._sync_cal_buttons()
        self._update_anchors_readout()
        if changed and not self._replay_active and (aborted_trial or aborted_cal):
            mode_title = "Oz (Ch 7)" if mode == "oz" else "PO7 + Oz + PO8 Mean"
            suffix = "active trial stopped" if aborted_trial else "calibration cancelled"
            self.status_note.setText(f"Switched electrode to {mode_title} ({suffix}).")
        if changed or replay_changed:
            self._sync_visual_widgets_immediate()

    def _on_boost_mode_changed(self, _idx: int) -> None:
        bmode = self.boost_mode_combo.currentData()
        if bmode in VALID_BOOST_MODES:
            self.set_boost_mode(str(bmode))

    def set_boost_mode(self, mode: str) -> None:
        if mode not in VALID_BOOST_MODES:
            return
        with self._dsp_lock:
            self.engine.set_boost_mode(mode)
            self._replay_engine.set_boost_mode(mode)
        idx = self.boost_mode_combo.findData(mode)
        if idx >= 0 and self.boost_mode_combo.currentIndex() != idx:
            with QSignalBlocker(self.boost_mode_combo):
                self.boost_mode_combo.setCurrentIndex(idx)

    def _sync_cal_buttons(self) -> None:
        cal_on = self.calibrator.active
        trial_on = self.engine.trial_running
        rep_on = self._replay_active
        busy_live = cal_on or trial_on
        self.calibrate_dual_button.setText("Finish Cal" if cal_on else "Calibrate (20 s EO+EC)")
        self.calibrate_quick_button.setEnabled(not cal_on and not rep_on)
        self.calibrate_dual_button.setEnabled(not rep_on)
        self.reset_cal_button.setEnabled(not busy_live and not rep_on)
        self.channel_combo.setEnabled(not busy_live)
        self.participant_combo.setEnabled(not rep_on)
        self.add_participant_button.setEnabled(not rep_on)
        self.warmup_button.setEnabled(not rep_on)
        self.without_aid_button.setEnabled(not rep_on)
        self.with_aid_button.setEnabled(not rep_on)
        self.stop_trial_button.setEnabled(trial_on and not rep_on)
        self.replayActiveChanged.emit(rep_on)

    def _sync_cal_stage_status_note(self) -> None:
        if not self.calibrator.active:
            self._shown_cal_stage = "idle"
            return
        cur_stage = self.calibrator.stage
        if cur_stage != self._shown_cal_stage:
            self._shown_cal_stage = cur_stage
            if self.calibrator.cal_mode == "dual_20s" and cur_stage == "high_anchor":
                self.status_note.setText("Stage 2/2 (10 s): Close EYES gently to measure peak alpha.")

    def _render_finished_calibration_ui(self, result: RingCalibrationResult) -> None:
        self._shown_cal_stage = "idle"
        self._sync_cal_buttons()
        self._update_anchors_readout()
        tag = " (fallback)" if result.used_fallback else ""
        self.status_note.setText(
            f"Calibrated {self.engine.participant_id}: Ring [{result.ring_in_uv2:.1f}–{result.ring_out_uv2:.1f} µV²]{tag}. "
            "Ready for Warmup or 1. Without Aid (60 s)."
        )

    def toggle_calibration(self, cal_mode: str = "dual_20s") -> None:
        if self._replay_active:
            return
        now = time.monotonic()
        with self._dsp_lock:
            if self.calibrator.active:
                res = self.calibrator.finish_early()
                self._apply_finished_calibration(res, now, sync_ui=True)
                return
            if self.engine.trial_running:
                evs = self.engine.abort_trial(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
                self._append_recorded_events(evs)
                self.spectrogram.end_trial()
            self.spectrogram.clear_frozen_trial()
            self.calibrator.start(now, channel_mode=self.engine.channel_mode, cal_mode=cal_mode)
            self.engine.set_calibrating(True)
            self._append_recorded_events([{
                "phase": "RUNNER_CALIBRATION_START",
                "condition": "CALIBRATION",
                "mono_s": now,
                "sample_index": self._latest_rec_sample_idx,
                "participant_id": self.engine.participant_id,
                "detail": f"cal_mode={cal_mode} channel_mode={self.engine.channel_mode}",
            }])
        self._shown_cal_stage = self.calibrator.stage
        self._sync_cal_buttons()
        if cal_mode == "dual_20s":
            self.status_note.setText("Stage 1/2 (10 s): Keep EYES OPEN with relaxed gaze.")
        else:
            self.status_note.setText("Quick Calibration (10 s): Keep EYES OPEN with relaxed gaze.")

    def _apply_finished_calibration(
        self,
        result: RingCalibrationResult,
        now: float,
        *,
        sync_ui: bool = True,
    ) -> None:
        with self._dsp_lock:
            self.engine.set_calibrating(False)
            self.engine.set_calibration(result)
            self.store.record_calibration(self.engine.participant_id, result)
            self._append_recorded_events([{
                "phase": "RUNNER_CALIBRATION_END",
                "condition": "CALIBRATION",
                "mono_s": now,
                "sample_index": self._latest_rec_sample_idx,
                "participant_id": self.engine.participant_id,
                "detail": (
                    f"p_low={result.p_low_uv2:.2f} p_high={result.p_high_uv2:.2f} "
                    f"ring=[{result.ring_in_uv2:.2f},{result.ring_out_uv2:.2f}]"
                ),
            }])
            if not sync_ui:
                self._pending_cal_ui_result = result
                return
        self._render_finished_calibration_ui(result)

    def start_condition(self, condition: str, *, duration_s: Optional[float] = None) -> None:
        if self._replay_active or condition not in VALID_CONDITIONS:
            return
        now = time.monotonic()
        rec_existing = self.store.get_record(self.engine.participant_id)
        prev_run = (
            rec_existing.without_aid
            if (rec_existing is not None and condition == "without_aid")
            else (rec_existing.with_aid if (rec_existing is not None and condition == "with_aid") else None)
        )
        with self._dsp_lock:
            if self.calibrator.active:
                self.calibrator.cancel()
                self.engine.set_calibrating(False)
            if self.engine.trial_running:
                abort_evs = self.engine.abort_trial(
                    mono_s=now,
                    recorded_sample_index=self._latest_rec_sample_idx,
                )
                self._append_recorded_events(abort_evs)
                self.spectrogram.end_trial()
            self.spectrogram.begin_trial()
            evs = self.engine.start_trial(
                condition,
                participant_id=self.engine.participant_id,
                duration_s=duration_s,
                mono_s=now,
                recorded_sample_index=self._latest_rec_sample_idx,
            )
            self._append_recorded_events(evs)
        self._shown_cal_stage = "idle"
        self._sync_cal_buttons()
        rerun_note = f" (Click Stop to keep prior {prev_run.distance_m:.1f} m.)" if prev_run is not None else ""
        if condition == "without_aid":
            self.status_note.setText(
                f"{self.engine.participant_id} · WITHOUT AID (60 s): Ring hidden — modulate alpha by feel & watch character BOOST!{rerun_note}"
            )
        elif condition == "with_aid":
            self.status_note.setText(
                f"{self.engine.participant_id} · WITH AID (60 s): Keep live circle inside the teal target ring to BOOST!{rerun_note}"
            )
        else:
            self.status_note.setText(
                f"{self.engine.participant_id} · WARMUP (15 s): Practice matching the teal target ring to trigger BOOST sprints."
            )

    def stop_active_trial(self) -> None:
        if self._replay_active:
            return
        now = time.monotonic()
        with self._dsp_lock:
            evs = self.engine.abort_trial(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            self._append_recorded_events(evs)
            self.spectrogram.end_trial()
        self._sync_cal_buttons()
        self.status_note.setText("Trial stopped.")

    def _refresh_scoreboard_ui(self) -> None:
        stats = self.store.compute_group_stats()
        self.comparison_chart.set_comparison_data(self.store.records, stats)
        if stats.n_paired > 0 and stats.mean_without_aid_m is not None and stats.mean_with_aid_m is not None:
            dm = stats.mean_delta_m or 0.0
            dp = stats.mean_delta_pct or 0.0
            self.group_stats_label.setText(
                f"Paired {stats.n_paired}/{stats.n_participants} (Improved {stats.n_improved}/{stats.n_paired})\n"
                f"No-Aid {stats.mean_without_aid_m:.1f}m vs Aid {stats.mean_with_aid_m:.1f}m  ·  Δ {dm:+.1f}m ({dp:+.1f}%)"
            )
        else:
            rec = self.store.get_record(self.engine.participant_id)
            wo_done = rec is not None and rec.without_aid is not None
            wi_done = rec is not None and rec.with_aid is not None
            self.group_stats_label.setText(
                f"Paired 0/{stats.n_participants} · {self.engine.participant_id}: "
                f"Without-Aid {'✓' if wo_done else '—'} | With-Aid {'✓' if wi_done else '—'}"
            )

    # --- Export & `.gteg` Manifest Payload ---

    def prompt_export_csv(self) -> Optional[Path]:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Alpha Ring Runner Comparison (CSV)",
            str(Path.home() / "Documents" / "alpha_ring_runner_comparison.csv"),
            "CSV Table (*.csv)",
        )
        if not path:
            return None
        try:
            saved = self.store.export_csv(Path(path))
            self.status_note.setText(f"Exported comparison CSV -> {saved.name}")
            return saved
        except OSError as exc:
            QMessageBox.warning(self, "Export CSV failed", str(exc))
            return None

    def prompt_export_json(self) -> Optional[Path]:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Alpha Ring Runner Comparison (JSON)",
            str(Path.home() / "Documents" / "alpha_ring_runner_comparison.json"),
            "JSON Document (*.json)",
        )
        if not path:
            return None
        try:
            saved = self.store.export_json(
                Path(path),
                active_participant_id=self.engine.participant_id,
                channel_mode=self.engine.channel_mode,
                boost_mode=self.engine.boost_mode,
            )
            self.status_note.setText(f"Exported comparison JSON -> {saved.name}")
            return saved
        except OSError as exc:
            QMessageBox.warning(self, "Export JSON failed", str(exc))
            return None

    def on_recording_started(
        self,
        _path: Path,
        _start_mono_s: float,
        *,
        initial_sample_index: int = 0,
    ) -> None:
        with self._dsp_lock:
            self._recording_active = True
            self._sealed_recording_snapshot = None
            self._recorded_events.clear()
            self._latest_rec_sample_idx = max(0, int(initial_sample_index))
            self._rec_base_estimates = int(self.tracker.estimate_count)
            self._rec_base_bt_resets = int(self.tracker.bt_reset_count)
            self._rec_accum_estimates = 0
            self._rec_accum_bt_resets = 0

    def _append_recorded_events(self, events: list[dict[str, Any]]) -> None:
        if not self._recording_active or not events:
            return
        for ev in events:
            self._recorded_events.append(copy.deepcopy(ev))

    def _seal_recording_snapshot_locked(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if self._sealed_recording_snapshot is not None:
            self._recording_active = False
            return self._sealed_recording_snapshot
        if self._recording_active:
            est_delta = self._rec_accum_estimates + max(
                0, int(self.tracker.estimate_count) - self._rec_base_estimates
            )
            rst_delta = self._rec_accum_bt_resets + max(
                0, int(self.tracker.bt_reset_count) - self._rec_base_bt_resets
            )
        else:
            est_delta = max(0, int(self.tracker.estimate_count) - self._rec_base_estimates)
            rst_delta = max(0, int(self.tracker.bt_reset_count) - self._rec_base_bt_resets)
        payload = self.store.to_manifest_payload(
            active_participant_id=self.engine.participant_id,
            channel_mode=self.engine.channel_mode,
            boost_mode=self.engine.boost_mode,
            extra={
                "alpha_10hz_estimates": int(est_delta),
                "dropout_resets": int(rst_delta),
            },
        )
        events = copy.deepcopy(self._recorded_events)
        self._sealed_recording_snapshot = (copy.deepcopy(payload), events)
        self._recording_active = False
        self._recorded_events.clear()
        self._rec_accum_estimates = 0
        self._rec_accum_bt_resets = 0
        self._rec_base_estimates = int(self.tracker.estimate_count)
        self._rec_base_bt_resets = int(self.tracker.bt_reset_count)
        return self._sealed_recording_snapshot

    def has_pending_recording_snapshot(self) -> bool:
        """Return whether this workspace participated in an active or sealed pending `.gteg` recording."""
        with self._dsp_lock:
            return bool(self._recording_active or self._sealed_recording_snapshot is not None)

    def seal_recording_enrichment_snapshot(self) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Deterministically freeze `(manifest_payload, events)` at `recordingSealed` when active."""
        with self._dsp_lock:
            if not self._recording_active and self._sealed_recording_snapshot is None:
                return None
            snap = self._seal_recording_snapshot_locked()
            return copy.deepcopy(snap[0]), copy.deepcopy(snap[1])

    def clear_sealed_recording_snapshot(self) -> None:
        """Release cached sealed recording snapshot after `settled(True)` or discarded spool."""
        with self._dsp_lock:
            self._sealed_recording_snapshot = None

    def capture_recording_enrichment_snapshot(self) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Return immutable `(manifest_payload, events)` for `.gteg` worker-thread enrichment (retry-safe)."""
        with self._dsp_lock:
            if not self._recording_active and self._sealed_recording_snapshot is None:
                return None
            snap = self._seal_recording_snapshot_locked()
            return copy.deepcopy(snap[0]), copy.deepcopy(snap[1])

    # --- Host Stream Drain & 60 Hz Tick ---

    def _is_host_in_replay(self, buffer: Any) -> bool:
        if buffer is not None and bool(getattr(buffer, "is_replay", False)):
            return True
        imp = getattr(self._viewer, "gteg_importer", None) if self._viewer is not None else None
        return bool(imp is not None and getattr(imp, "is_active", False))

    def _make_hold_status(self, reason: str, mono_s: float) -> ArtifactStatus:
        return ArtifactStatus(
            signal_ok=False,
            reason=reason,
            category="dropout",
            posterior_ptp_uv=None,
            accel_mag_g=None,
            gyro_mag_dps=None,
            tilt_deg=0.0,
            tilt_steer=0.0,
            neutral_calibrated=False,
            mono_s=mono_s,
            raw_ptp_uv=None,
            guard_mode=self.guard.guard_mode,
        )

    def on_connection_failed(self, message: str) -> None:
        """Enter immediate sticky `SIGNAL HOLD` on Bluetooth disconnect, pausing trials & calibration."""
        if self._replay_active:
            return
        now = time.monotonic()
        reason = f"Bluetooth disconnected: {message}"
        with self._dsp_lock:
            self._disconnected_hold = True
            disc_status = self._make_hold_status(reason, now)
            self._last_status = disc_status
            if self.engine.trial_running:
                self.spectrogram.mark_gap()
            self._append_recorded_events(
                self.engine.apply_signal_status(
                    disc_status,
                    now,
                    recorded_sample_index=self._latest_rec_sample_idx,
                )
            )
        self.status_note.setText(reason)

    def _sync_visual_widgets_immediate(self) -> None:
        if self._replay_active:
            with self._dsp_lock:
                rep_snap = self._replay_engine.snapshot()
                rep_spec = self._replay_spectrogram.compute_live_snapshot(window_s=60.0)
                rep_fill = self._replay_tracker.buffer_fill_for_mode(self.engine.channel_mode)
            self._apply_signal_pill("replay", REPLAY_BADGE_TEXT)
            self.ring_widget.update_gauge(
                radius_norm=float(rep_snap["live_radius_norm"]),
                aid_visible=True,
                boost_active=bool(rep_snap["boost_active"]),
                signal_ok=True,
                alpha_uv2=rep_snap["alpha_uv2"],
                ring_in_uv2=float(rep_snap["ring_in_uv2"]),
                ring_out_uv2=float(rep_snap["ring_out_uv2"]),
                phase="idle",
                replay_mode=True,
                cal_stage_text=f"{REPLAY_BADGE_TEXT} ({rep_fill}/500)",
                dt_s=0.0,
            )
            self.runner_widget.update_runner(rep_snap, replay_mode=True, dt_s=0.0)
            self.spectrogram_widget.set_spectrogram(rep_spec, masked=False)
            return
        with self._dsp_lock:
            snap = self.engine.snapshot()
            buf_fill = self.tracker.buffer_fill_for_mode(self.engine.channel_mode)
            win_samples = self.tracker.win_samples
            spec_snap = (
                self.spectrogram.frozen_trial
                if (self.spectrogram.frozen_trial is not None and not self.engine.trial_running)
                else self.spectrogram.compute_live_snapshot(window_s=60.0)
            )
        if not snap["signal_ok"]:
            self._apply_signal_pill("hold", "SIGNAL HOLD")
        elif snap["alpha_uv2"] is None:
            self._apply_signal_pill("warmup", f"WARMUP {buf_fill}/{win_samples}")
        else:
            self._apply_signal_pill("ok", "SIGNAL OK")
        self.ring_widget.update_gauge(
            radius_norm=float(snap["live_radius_norm"]),
            aid_visible=bool(snap["aid_visible"]),
            boost_active=bool(snap["boost_active"]),
            signal_ok=bool(snap["signal_ok"]),
            alpha_uv2=snap["alpha_uv2"],
            ring_in_uv2=float(snap["ring_in_uv2"]),
            ring_out_uv2=float(snap["ring_out_uv2"]),
            phase=str(snap["phase"]),
            replay_mode=False,
            cal_stage_text="",
            dt_s=0.0,
        )
        self.runner_widget.update_runner(snap, replay_mode=False, dt_s=0.0)
        mask_live_spec = bool(
            snap["active_condition"] == "without_aid" and self.mask_spec_checkbox.isChecked()
        )
        self.spectrogram_widget.set_spectrogram(spec_snap, masked=mask_live_spec)

    def _ingest_live_frames_locked(
        self,
        live_frames: list[tuple[np.ndarray, np.ndarray, float, Optional[int]]],
        *,
        sync_ui: bool,
    ) -> Optional[RingCalibrationResult]:
        if not live_frames:
            return None
        finished_cal: Optional[RingCalibrationResult] = None
        cal_candidates: list[AlphaEstimate] = []
        rem_batch_samples = sum(max(0, int(len(f[0]))) for f in live_frames)
        fs_spec = self.spectrogram._fs

        for eeg, tel, arr_s, rec_idx in live_frames:
            n_rows = max(0, int(len(eeg)))
            frame_trial_start_s = (
                max(0.0, self.engine.elapsed_active_s - (rem_batch_samples / fs_spec))
                if self.engine.trial_running
                else None
            )
            rem_batch_samples = max(0, rem_batch_samples - n_rows)

            if rec_idx is not None:
                if not self._recording_active and self._sealed_recording_snapshot is None:
                    self._recording_active = True
                    self._rec_base_estimates = int(self.tracker.estimate_count)
                    self._rec_base_bt_resets = int(self.tracker.bt_reset_count)
                    self._rec_accum_estimates = 0
                    self._rec_accum_bt_resets = 0
                self._latest_rec_sample_idx = int(rec_idx) + max(0, n_rows - 1)
            if tel.ndim == 2 and tel.shape[1] >= 9 and bool(np.any(tel[:, 8] == 1.0)):
                self._last_valid_frame_mono_s = time.monotonic()
                self._disconnected_hold = False

            status = self.guard.update(eeg, tel, arr_s)
            self._last_status = status
            effective_ok = bool(status.signal_ok and not self.guard.in_hold and not self._disconnected_hold)

            if not self._disconnected_hold:
                eff_status = (
                    status
                    if (not status.signal_ok or not self.guard.in_hold)
                    else self._make_hold_status(status.reason or "Stabilizing after artifact", arr_s)
                )
                sig_evs = self.engine.apply_signal_status(
                    eff_status,
                    arr_s,
                    recorded_sample_index=self._latest_rec_sample_idx,
                )
                self._append_recorded_events(sig_evs)

            if self.engine.trial_running and not effective_ok:
                self.spectrogram.mark_gap()
            else:
                self.spectrogram.push_frame(
                    eeg,
                    tel,
                    trial_elapsed_s=frame_trial_start_s if self.engine.trial_running else None,
                )
            ests = self.tracker.push_frame(
                eeg,
                tel,
                arr_s,
                recorded_sample_index=rec_idx,
                sample_clean=self.guard.last_sample_clean,
            )
            for est in ests:
                if effective_ok and est.is_window_clean_for_mode(self.engine.channel_mode):
                    self.engine.apply_alpha_estimate(est)
                    cal_candidates.append(est)

        if self.calibrator.active:
            now = time.monotonic()
            sig_ok = bool(
                self._last_valid_frame_mono_s is not None
                and not self._disconnected_hold
                and self._last_status is not None
                and self._last_status.signal_ok
                and not self.guard.in_hold
            )
            _prog, cal_res = self.calibrator.update(now, cal_candidates, sig_ok)
            if cal_res is not None:
                self._apply_finished_calibration(cal_res, now, sync_ui=False)
                if sync_ui:
                    finished_cal = self._pending_cal_ui_result
                    self._pending_cal_ui_result = None
        return finished_cal

    def process_raw_frames(
        self,
        frames: list[Any],
        *,
        buffer: Any = None,
        sync_ui: bool = True,
        seal_recording: bool = False,
    ) -> None:
        host_replay = self._is_host_in_replay(buffer)
        cur_gen = getattr(buffer, "source_generation", None) if buffer is not None else None
        has_recorder = getattr(buffer, "recorder", None) is not None

        pre_replay_live: list[tuple[np.ndarray, np.ndarray, float, Optional[int]]] = []
        active_live: list[tuple[np.ndarray, np.ndarray, float, Optional[int]]] = []
        active_replay: list[tuple[np.ndarray, np.ndarray, float, Optional[int]]] = []

        for item in frames:
            if len(item) >= 6:
                eeg, tel, arr_s, rec_idx, frame_is_replay, frame_gen = item[:6]
                is_rep = bool(frame_is_replay)
            else:
                eeg, tel, arr_s, rec_idx = item[:4]
                is_rep = host_replay
                frame_gen = cur_gen

            if is_rep:
                if not host_replay:
                    continue
                if cur_gen is not None and frame_gen is not None and frame_gen != cur_gen:
                    continue
                active_replay.append((eeg, tel, arr_s, rec_idx))
            else:
                if host_replay:
                    if not self._replay_active:
                        pre_replay_live.append((eeg, tel, arr_s, rec_idx))
                else:
                    if cur_gen is not None and frame_gen is not None and frame_gen != cur_gen:
                        continue
                    active_live.append((eeg, tel, arr_s, rec_idx))

        finished_cal: Optional[RingCalibrationResult] = None
        if pre_replay_live:
            with self._dsp_lock:
                if seal_recording and self._recording_active and has_recorder:
                    rec_pre = [f for f in pre_replay_live if f[3] is not None]
                    post_pre = [f for f in pre_replay_live if f[3] is None]
                    cal_a = self._ingest_live_frames_locked(rec_pre, sync_ui=sync_ui)
                    self._seal_recording_snapshot_locked()
                    cal_b = self._ingest_live_frames_locked(post_pre, sync_ui=sync_ui)
                    finished_cal = cal_b if cal_b is not None else cal_a
                else:
                    finished_cal = self._ingest_live_frames_locked(pre_replay_live, sync_ui=sync_ui)
            if sync_ui and finished_cal is not None:
                self._render_finished_calibration_ui(finished_cal)
                finished_cal = None

        if host_replay != self._replay_active:
            self._set_replay_active(host_replay, source_generation=cur_gen, sync_ui=sync_ui)
        elif host_replay and cur_gen is not None and self._replay_source_generation != cur_gen:
            with self._dsp_lock:
                self._reset_replay_dsp_locked(
                    channel_mode=self.engine.channel_mode,
                    boost_mode=self.engine.boost_mode,
                )
                self._replay_source_generation = cur_gen
        elif not host_replay and cur_gen is not None:
            self._source_generation = cur_gen

        if host_replay:
            if seal_recording:
                with self._dsp_lock:
                    if self._recording_active:
                        self._seal_recording_snapshot_locked()
            if active_replay:
                with self._dsp_lock:
                    for eeg, tel, arr_s, _rec_idx in active_replay:
                        self._replay_spectrogram.push_frame(eeg, tel)
                        for est in self._replay_tracker.push_frame(eeg, tel, arr_s):
                            self._replay_engine.apply_alpha_estimate(est)
            return

        if active_live or seal_recording:
            with self._dsp_lock:
                if seal_recording and self._recording_active and has_recorder:
                    rec_live = [f for f in active_live if f[3] is not None]
                    post_live = [f for f in active_live if f[3] is None]
                    cal_a = self._ingest_live_frames_locked(rec_live, sync_ui=sync_ui)
                    self._seal_recording_snapshot_locked()
                    cal_b = self._ingest_live_frames_locked(post_live, sync_ui=sync_ui)
                    finished_cal = cal_b if cal_b is not None else cal_a
                else:
                    if active_live:
                        finished_cal = self._ingest_live_frames_locked(active_live, sync_ui=sync_ui)
                    if seal_recording and self._recording_active:
                        self._seal_recording_snapshot_locked()

        if sync_ui:
            if finished_cal is not None:
                self._render_finished_calibration_ui(finished_cal)
            elif self.calibrator.active:
                self._sync_cal_stage_status_note()

    def _set_replay_active(
        self,
        active: bool,
        *,
        source_generation: Optional[int] = None,
        sync_ui: bool = True,
    ) -> None:
        note_text: str
        with self._dsp_lock:
            self._replay_active = bool(active)
            if self._replay_active:
                if self.calibrator.active:
                    self.calibrator.cancel()
                    self.engine.set_calibrating(False)
                if self.engine.trial_running:
                    abort_evs = self.engine.abort_trial(
                        mono_s=time.monotonic(),
                        recorded_sample_index=self._latest_rec_sample_idx,
                    )
                    self._append_recorded_events(abort_evs)
                    self.spectrogram.end_trial()
                self._reset_replay_dsp_locked(
                    channel_mode=self.engine.channel_mode,
                    boost_mode=self.engine.boost_mode,
                )
                self._replay_source_generation = source_generation
                note_text = "Replaying .gteg archive in isolated preview — live trials & calibration paused."
            else:
                self._reset_replay_dsp_locked(
                    channel_mode=self.engine.channel_mode,
                    boost_mode=self.engine.boost_mode,
                )
                self._replay_source_generation = None
                self._source_generation = source_generation
                self._last_valid_frame_mono_s = None
                self._disconnected_hold = False
                note_text = f"Exited replay. {self.engine.participant_id} ready for calibration or 1-minute trials."
            if not sync_ui:
                self._pending_ui_sync = True
                self._pending_status_note = note_text
                return
            self._pending_ui_sync = False
            self._pending_status_note = None
        self._shown_cal_stage = "idle"
        self._sync_cal_buttons()
        self.status_note.setText(note_text)

    def step_ui(self, *, buffer: Any = None) -> None:
        host_replay = self._is_host_in_replay(buffer)
        cur_gen = getattr(buffer, "source_generation", None) if buffer is not None else None
        if host_replay != self._replay_active:
            self._set_replay_active(host_replay, source_generation=cur_gen, sync_ui=True)
        elif host_replay and cur_gen is not None and self._replay_source_generation != cur_gen:
            with self._dsp_lock:
                self._reset_replay_dsp_locked(
                    channel_mode=self.engine.channel_mode,
                    boost_mode=self.engine.boost_mode,
                )
                self._replay_source_generation = cur_gen

        pending_cal_ui: Optional[RingCalibrationResult] = None
        pending_note: Optional[str] = None
        need_btn_sync = False
        with self._dsp_lock:
            if self._pending_cal_ui_result is not None:
                pending_cal_ui = self._pending_cal_ui_result
                self._pending_cal_ui_result = None
            if self._pending_ui_sync:
                need_btn_sync = True
                self._pending_ui_sync = False
            if self._pending_status_note is not None:
                pending_note = self._pending_status_note
                self._pending_status_note = None
        if pending_cal_ui is not None:
            self._render_finished_calibration_ui(pending_cal_ui)
        if need_btn_sync:
            self._shown_cal_stage = "idle"
            self._sync_cal_buttons()
        if pending_note is not None:
            self.status_note.setText(pending_note)

        now = time.monotonic()
        dt_s = max(0.0, min(0.08, now - self._last_tick_mono_s))
        self._last_tick_mono_s = now

        if self._replay_active:
            with self._dsp_lock:
                self._replay_engine.step(dt_s, mono_s=now)
                snap = self._replay_engine.snapshot()
                spec_snap = self._replay_spectrogram.compute_live_snapshot(window_s=60.0)
                buf_fill = self._replay_tracker.buffer_fill_for_mode(self.engine.channel_mode)
            self._apply_signal_pill("replay", REPLAY_BADGE_TEXT)
            self.ring_widget.update_gauge(
                radius_norm=float(snap["live_radius_norm"]),
                aid_visible=True,
                boost_active=bool(snap["boost_active"]),
                signal_ok=True,
                alpha_uv2=snap["alpha_uv2"],
                ring_in_uv2=float(snap["ring_in_uv2"]),
                ring_out_uv2=float(snap["ring_out_uv2"]),
                phase="idle",
                replay_mode=True,
                cal_stage_text=f"{REPLAY_BADGE_TEXT} ({buf_fill}/500)",
                dt_s=dt_s,
            )
            self.runner_widget.update_runner(snap, replay_mode=True, dt_s=dt_s)
            self.spectrogram_widget.set_spectrogram(spec_snap, masked=False)
            return

        completed_trial = None
        frozen_spec = None
        cal_prog: Optional[float] = None
        cal_prompt = ""

        with self._dsp_lock:
            if self._disconnected_hold:
                if self.engine.signal_ok and self._last_status is not None:
                    self._append_recorded_events(
                        self.engine.apply_signal_status(
                            self._last_status,
                            now,
                            recorded_sample_index=self._latest_rec_sample_idx,
                        )
                    )
            elif self._last_valid_frame_mono_s is None:
                if (self.engine.trial_running or self.calibrator.active) and (
                    self._last_status is None or self._last_status.signal_ok or self.engine.signal_ok
                ):
                    wait_status = self._make_hold_status("Waiting for valid EEG samples", now)
                    self._last_status = wait_status
                    self._append_recorded_events(
                        self.engine.apply_signal_status(
                            wait_status,
                            now,
                            recorded_sample_index=self._latest_rec_sample_idx,
                        )
                    )
            elif (now - self._last_valid_frame_mono_s) > _STREAM_STALL_TIMEOUT_S and (
                self._last_status is None or self._last_status.signal_ok or self.engine.signal_ok
            ):
                stall_status = self._make_hold_status("EEG stream stalled (>2.0 s without valid data)", now)
                self._last_status = stall_status
                if self.engine.trial_running:
                    self.spectrogram.mark_gap()
                self._append_recorded_events(
                    self.engine.apply_signal_status(
                        stall_status,
                        now,
                        recorded_sample_index=self._latest_rec_sample_idx,
                    )
                )

            if self.calibrator.active:
                sig_ok_cal = bool(
                    self._last_valid_frame_mono_s is not None
                    and not self._disconnected_hold
                    and self._last_status is not None
                    and self._last_status.signal_ok
                    and not self.guard.in_hold
                )
                cal_prog, cal_res = self.calibrator.update(now, (), sig_ok_cal)
                if cal_res is not None:
                    self._apply_finished_calibration(cal_res, now, sync_ui=False)
                    cal_prog = None
                else:
                    rem_c = self.calibrator.stage_remaining_s
                    if self.calibrator.cal_mode == "quick_10s":
                        cal_prompt = f"QUICK BASELINE · EYES OPEN ({rem_c:4.1f} s)"
                    elif self.calibrator.stage == "low_anchor":
                        cal_prompt = f"STAGE 1/2 · EYES OPEN — Relaxed Gaze ({rem_c:4.1f} s)"
                    else:
                        cal_prompt = f"STAGE 2/2 · EYES CLOSED — Peak Alpha ({rem_c:4.1f} s)"

            was_running_cond = self.engine.active_condition if self.engine.trial_running else None
            step_evs = self.engine.step(dt_s, mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            self._append_recorded_events(step_evs)

            if was_running_cond is not None and self.engine.phase == "trial_complete":
                completed_trial = self.engine.last_completed_trial
                if completed_trial is not None:
                    self.store.record_trial(completed_trial)
                    cond_title = {
                        "without_aid": "WITHOUT AID · 60 s Complete",
                        "with_aid": "WITH AID · 60 s Complete",
                        "warmup": "WARMUP · 15 s Complete",
                    }.get(completed_trial.condition, completed_trial.condition)
                    frozen_spec = self.spectrogram.freeze_completed_trial(
                        duration_s=completed_trial.duration_active_s,
                        boost_intervals=completed_trial.boost_intervals,
                        label=f"{completed_trial.participant_id} · {cond_title} · {completed_trial.boost_pulse_count} Pulses",
                    )

            snap = self.engine.snapshot()
            buf_fill = self.tracker.buffer_fill_for_mode(self.engine.channel_mode)
            win_samples = self.tracker.win_samples

            if self.spectrogram.frozen_trial is not None and not self.engine.trial_running:
                spec_to_draw = self.spectrogram.frozen_trial
            else:
                el_t = float(snap["elapsed_active_s"]) if self.engine.trial_running else None
                b_int = snap["boost_intervals"] if self.engine.trial_running else ()
                spec_to_draw = self.spectrogram.compute_live_snapshot(
                    window_s=60.0,
                    boost_intervals=b_int,
                    elapsed_trial_s=el_t,
                )
            step_finished_cal = self._pending_cal_ui_result
            self._pending_cal_ui_result = None

        if step_finished_cal is not None:
            self._render_finished_calibration_ui(step_finished_cal)
        elif self.calibrator.active:
            self._sync_cal_stage_status_note()

        if completed_trial is not None:
            self._sync_cal_buttons()
            self._refresh_scoreboard_ui()
            rec_now = self.store.get_record(completed_trial.participant_id)
            if completed_trial.condition == "without_aid":
                self.status_note.setText(
                    f"{completed_trial.participant_id} Without Aid finished: {completed_trial.distance_m:.1f} m "
                    f"({completed_trial.boost_pulse_count} pulses, {completed_trial.in_zone_pct:.0f}% in-ring). "
                    "Review pulse train, then start 2. With Aid (60 s)!"
                )
            elif completed_trial.condition == "with_aid":
                if rec_now is not None and rec_now.delta_distance_m is not None:
                    dm = rec_now.delta_distance_m
                    dp = rec_now.delta_distance_pct or 0.0
                    self.status_note.setText(
                        f"{completed_trial.participant_id} Paired Result: Without Aid {rec_now.without_aid.distance_m:.1f} m -> "  # type: ignore[union-attr]
                        f"With Aid {completed_trial.distance_m:.1f} m (Δ {dm:+.1f} m / {dp:+.1f}%)!"
                    )
                else:
                    self.status_note.setText(
                        f"{completed_trial.participant_id} With Aid finished: {completed_trial.distance_m:.1f} m "
                        f"({completed_trial.boost_pulse_count} pulses)."
                    )
            else:
                self.status_note.setText(
                    f"Warmup finished ({completed_trial.distance_m:.1f} m). Click 1. Without Aid (60 s) when ready."
                )

        if not snap["signal_ok"]:
            self._apply_signal_pill("hold", "SIGNAL HOLD")
        elif snap["alpha_uv2"] is None:
            self._apply_signal_pill("warmup", f"WARMUP {buf_fill}/{win_samples}")
        else:
            self._apply_signal_pill("ok", "SIGNAL OK")

        self.ring_widget.update_gauge(
            radius_norm=float(snap["live_radius_norm"]),
            aid_visible=bool(snap["aid_visible"]),
            boost_active=bool(snap["boost_active"]),
            signal_ok=bool(snap["signal_ok"]),
            alpha_uv2=snap["alpha_uv2"],
            ring_in_uv2=float(snap["ring_in_uv2"]),
            ring_out_uv2=float(snap["ring_out_uv2"]),
            phase=str(snap["phase"]),
            replay_mode=False,
            cal_stage_text=cal_prompt,
            dt_s=dt_s,
        )
        self.runner_widget.update_runner(
            snap,
            replay_mode=False,
            cal_progress=cal_prog,
            cal_prompt=cal_prompt,
            dt_s=dt_s,
        )

        mask_live_spec = bool(
            snap["active_condition"] == "without_aid" and self.mask_spec_checkbox.isChecked()
        )
        self.spectrogram_widget.set_spectrogram(
            frozen_spec or spec_to_draw,
            masked=mask_live_spec,
        )


__all__ = ["AlphaRingRunnerWorkspace"]
