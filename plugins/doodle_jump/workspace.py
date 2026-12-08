"""Complete Doodle Jump Neurofeedback Qt workspace (canvas + alpha HUD + controls + replay)."""

from __future__ import annotations

import bisect
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

if __package__:
    from .archive_timeline import _ArchiveTimeline, _HostReplayBridge, format_debug_telemetry_line
    from .canvas import DoodleJumpCanvas
    from .hud_widgets import (
        PosteriorAlphaHud, PulseSpectrogramWidget, REPLAY_BADGE_TEXT, WORKSPACE_DIR,
        _DockedGlassSurface, _plugin_stylesheet, populate_controls_card,
        populate_replay_bar, populate_runs_card, replay_badge_text_for, replay_status_text_for,
    )
    from .protocol import (
        ChronologicalRunStore, DoodleRunRecord, TRIAL_DURATION_S, VALID_TRIAL_CONDITIONS,
    )
    from .spectrogram_buffer import PulseSpectrogramBuffer
else:
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from archive_timeline import _ArchiveTimeline, _HostReplayBridge, format_debug_telemetry_line  # type: ignore[no-redef]
    from canvas import DoodleJumpCanvas  # type: ignore[no-redef]
    from hud_widgets import (  # type: ignore[no-redef]
        PosteriorAlphaHud, PulseSpectrogramWidget, REPLAY_BADGE_TEXT, WORKSPACE_DIR,
        _DockedGlassSurface, _plugin_stylesheet, populate_controls_card,
        populate_replay_bar, populate_runs_card, replay_badge_text_for, replay_status_text_for,
    )
    from protocol import (  # type: ignore[no-redef]
        ChronologicalRunStore, DoodleRunRecord, TRIAL_DURATION_S, VALID_TRIAL_CONDITIONS,
    )
    from spectrogram_buffer import PulseSpectrogramBuffer  # type: ignore[no-redef]

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from PySide6.QtCore import QEvent, QProcess, QProcessEnvironment, QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget,
)

from eeg_gteg_import import IMPORT_RECORDING_FILTER
from eeg_materials import material_palette, material_tokens
from eeg_nf_dsp import (
    CALIBRATION_DURATION_S, DEFAULT_BASELINE_UV2, VALID_GUARD_MODES, AlphaEstimate,
    ArtifactAndTiltGuard, ArtifactStatus, BaselineCalibrator, CalibrationResult, PosteriorAlphaTracker,
)
from eeg_plugin_sdk import release_host_inspector_fold, sync_host_inspector_fold
from eeg_typography import apply_viewer_font, mono_font, ui_font
from gteg_format import GtegSession, read_gteg

if __package__:
    from .engine import VALID_SENSITIVITY_PRESETS, DoodleJumpEngine
    from .session_tape import GameSessionTape, enrich_gteg_with_game_session
else:
    from engine import VALID_SENSITIVITY_PRESETS, DoodleJumpEngine  # type: ignore[no-redef]
    from session_tape import GameSessionTape, enrich_gteg_with_game_session  # type: ignore[no-redef]


def _load_doodle_recording_session(path: Path | str) -> GtegSession:
    """Load `.gteg` (with strict SHA-256 check) or `.bdf`/`.edf`/`.csv` into a 250 Hz `GtegSession`."""
    src = Path(path).expanduser()
    if src.suffix.lower() == ".gteg":
        return read_gteg(src, verify_checksums=True)
    from gteg_export import load_any_recording_session

    session, _ = load_any_recording_session(
        src,
        default_sample_rate_hz=250.0,
        target_sample_rate_hz=250.0,
        verify_checksums=True,
    )
    return session


class DoodleJumpWorkspace(QWidget):
    """Complete Doodle Jump Neurofeedback workspace (canvas + alpha HUD + controls + replay)."""

    sidePanelsFoldedChanged = Signal(bool)

    def __init__(
        self, *, on_start_record: Optional[Callable[[], None]] = None,
        on_toggle_record: Optional[Callable[[], None]] = None,
        is_recording_active: Optional[Callable[[], bool]] = None,
        on_toggle_popout: Optional[Callable[[], None]] = None,
        on_first_frame: Optional[Callable[[], None]] = None,
        get_recorded_samples: Optional[Callable[[], int]] = None,
        on_replay_mode_changed: Optional[Callable[[bool], None]] = None,
        guard_mode: str = "dry_cap", sensitivity: str = "balanced",
        frame_size: int = 10, debug_log_path: Optional[Path | str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        self._light: bool = False
        self._applying_light: bool = False
        super().__init__(parent)
        apply_viewer_font(self)
        self.setObjectName("doodleWorkspace")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._on_start_record_cb = on_start_record
        self._on_toggle_record_cb = on_toggle_record or on_start_record
        self._is_recording_active_cb = is_recording_active
        self._on_toggle_popout_cb = on_toggle_popout
        self._on_first_frame_cb = on_first_frame
        self._get_recorded_samples_cb = get_recorded_samples
        self._on_replay_mode_changed_cb = on_replay_mode_changed
        self._owner_plugin: Any = next(
            (
                getattr(cb, "__self__", None)
                for cb in (
                    on_replay_mode_changed, on_toggle_popout, on_toggle_record,
                    on_start_record, on_first_frame, get_recorded_samples,
                )
                if getattr(cb, "__self__", None) is not None
            ),
            None,
        )
        self._is_popped_out: bool = False
        self._standalone_replay_only: bool = False
        self._side_panels_folded: bool = False

        # Re-entrant DSP lock & bounded queue (~20 s span even at --frame-size 1)
        self._dsp_lock = threading.RLock()
        eff_frame_size = max(1, int(frame_size))
        q_maxsize = max(512, math.ceil(20.0 * 250.0 / eff_frame_size))
        self._raw_queue: queue.Queue[tuple[np.ndarray, np.ndarray, float, Optional[int]]] = (
            queue.Queue(maxsize=q_maxsize)
        )
        self._queue_drops: int = 0
        self.tracker = PosteriorAlphaTracker(channel_mode="oz")
        self.guard = ArtifactAndTiltGuard(guard_mode=guard_mode, channel_mode="oz")
        self.calibrator = BaselineCalibrator(duration_s=CALIBRATION_DURATION_S)
        self.engine = DoodleJumpEngine(seed=2026, sensitivity=sensitivity)
        self.tape = GameSessionTape(state_hz=20.0)
        self.run_store = ChronologicalRunStore(initial_participants=("P1",))
        self._participant_cal_results: dict[str, CalibrationResult] = {}
        self.spectrogram_buf = PulseSpectrogramBuffer(span_s=60.0, channel_mode="oz")
        self._active_participant_id: str = "P1"
        self._trial_duration_s: float = TRIAL_DURATION_S
        self._live_recorder_session: bool = False
        self._saving_sealed: bool = False
        self._recording_state: str = "idle"
        self._latest_rec_sample_idx: Optional[int] = None
        self._last_tick_mono_s: float = time.monotonic()
        self._last_status: Optional[ArtifactStatus] = None
        self._pending_cal_estimates: list[AlphaEstimate] = []
        self._rx_frame_count: int = 0
        self._valid_rx_frame_count: int = 0
        self._last_valid_enqueue_mono_s: Optional[float] = None
        self._first_frame_notified: bool = False
        self._bt_error_active: bool = False
        self._video_export_proc: Optional[QProcess] = None
        self._video_export_target: Optional[Path] = None
        self._video_open_on_finish: bool = False

        # Crash-durable 1 Hz diagnostic telemetry & event log (zero lingering open FDs)
        self._debug_log_lock = threading.Lock()
        self._debug_log_path: Optional[Path] = None
        self._debug_log_active: bool = False
        self._last_telemetry_log_mono_s: float = time.monotonic()
        self._telemetry_initial_logged: bool = False
        if debug_log_path is not None:
            self.open_debug_log(debug_log_path)

        # Replay & deterministic archive-render state (strictly decoupled from live Bluetooth)
        self._replay_mode = self._exiting_replay = self._replay_playing = False
        self._syncing_from_host_replay: bool = False
        self._replay_archive_path: Optional[Path] = None
        self._replay_session: Optional[GtegSession] = None
        self._replay_states: list[dict[str, Any]] = []
        self._replay_index: int = 0
        self._replay_time_s: float = 0.0
        self._deterministic_render_mode: bool = False
        self._archive_timeline: Optional[_ArchiveTimeline] = None
        self._last_seek_t_rel_s: Optional[float] = None
        self._host_replay = _HostReplayBridge()

        self._build_ui()
        self.set_light(False)
        self.log_debug_event(
            "SESSION_INIT",
            f"guard_mode={self.guard.guard_mode} sensitivity={self.engine.sensitivity} "
            f"channel_mode={self.engine.channel_mode}",
        )

        # 60 fps UI tick timer
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(16)
        self._tick_timer.timeout.connect(self._on_tick)
        self._tick_timer.start()

    @property
    def replay_mode(self) -> bool:
        return self._replay_mode

    @property
    def channel_mode(self) -> str:
        return self.engine.channel_mode

    @property
    def guard_mode(self) -> str:
        return self.guard.guard_mode

    @property
    def sensitivity(self) -> str:
        return self.engine.sensitivity

    @property
    def debug_log_path(self) -> Optional[Path]:
        return self._debug_log_path

    @property
    def is_popped_out(self) -> bool:
        return self._is_popped_out

    @property
    def side_panels_folded(self) -> bool:
        return self._side_panels_folded

    @property
    def light(self) -> bool:
        return self._light

    @property
    def active_participant_id(self) -> str:
        return self._active_participant_id

    @property
    def trial_duration_s(self) -> float:
        return self._trial_duration_s

    @property
    def recording_state(self) -> str:
        return self._compute_recording_state()

    def set_trial_duration(self, duration_s: float) -> None:
        if not math.isfinite(float(duration_s)) or float(duration_s) < 1.0:
            raise ValueError(f"duration_s must be >= 1.0 and finite, got {duration_s}")
        self._trial_duration_s = float(duration_s)

    # --- 1 Hz Diagnostic Telemetry & Event Log ---

    def open_debug_log(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with self._debug_log_lock:
            p.touch(exist_ok=True)
            self._debug_log_path = p
            self._debug_log_active = True
        return p

    def close_debug_log(self) -> None:
        with self._debug_log_lock:
            self._debug_log_active = False

    def _write_debug_line(self, line: str) -> None:
        with self._debug_log_lock:
            if not self._debug_log_active or self._debug_log_path is None:
                return
            try:
                with self._debug_log_path.open("a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
            except OSError:
                pass

    def log_debug_event(self, tag: str, detail: str = "") -> None:
        if not self._debug_log_active or self._debug_log_path is None:
            return
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        suffix = f" {detail}" if detail else ""
        self._write_debug_line(f"{ts} [EVENT] {tag}{suffix}\n")

    def _current_val1_pct(self) -> Optional[float]:
        n_total = self.tracker.sample_count
        if n_total <= 0:
            return None
        return 100.0 * (float(self.tracker.valid_sample_count) / float(n_total))

    def _current_recorded_samples(self) -> int:
        if self._get_recorded_samples_cb is not None:
            try:
                return int(self._get_recorded_samples_cb())
            except Exception:  # noqa: BLE001
                pass
        if self._latest_rec_sample_idx is not None and self.tape.recording:
            return int(self._latest_rec_sample_idx) + 1
        return 0

    def write_telemetry_snapshot(self, now_mono_s: Optional[float] = None) -> None:
        """Write one structured diagnostic telemetry line to `debug_telemetry.log`."""
        if not self._debug_log_active or self._debug_log_path is None:
            return
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        if now_mono_s is not None:
            self._last_telemetry_log_mono_s = float(now_mono_s)
        with self._dsp_lock:
            line = format_debug_telemetry_line(
                ts, rx_samples=int(self.tracker.sample_count), val1=self._current_val1_pct(),
                est=self.tracker.latest_estimate, st=self._last_status, engine=self.engine,
                tracker=self.tracker, calibrator=self.calibrator, rec_samples=self._current_recorded_samples(),
            )
        self._write_debug_line(line)

    def shutdown_background_tasks(self) -> None:
        proc = self._video_export_proc
        self._video_export_proc = None
        if proc is not None:
            try:
                proc.finished.disconnect()
            except (RuntimeError, TypeError):
                pass
            if proc.state() != QProcess.ProcessState.NotRunning:
                proc.terminate()
                if not proc.waitForFinished(1500):
                    proc.kill()
                    proc.waitForFinished(1000)
            proc.deleteLater()

    def closeEvent(self, event: Any) -> None:
        self.shutdown_background_tasks()
        self.close_debug_log()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(6)

        self.canvas = DoodleJumpCanvas()
        self.canvas.startOrRestartRequested.connect(self.start_round)
        self.canvas.pauseToggleRequested.connect(self.toggle_pause)
        self.canvas.foldPanelsRequested.connect(self.toggle_side_panels)
        left_col.addWidget(self.canvas, 1)

        self.spectrogram_widget = PulseSpectrogramWidget()
        left_col.addWidget(self.spectrogram_widget)
        left_col.addWidget(populate_replay_bar(self))
        root.addLayout(left_col, 1)

        self.side_container = _DockedGlassSurface(radius=14, solid=True)
        self.side_container.setFixedWidth(310)
        side_container_lay = QVBoxLayout(self.side_container)
        side_container_lay.setContentsMargins(0, 0, 0, 0)
        side_container_lay.setSpacing(0)

        self.side_panel = QScrollArea()
        self.side_panel.setObjectName("doodleSidePanel")
        self.side_panel.setFrameShape(QFrame.Shape.NoFrame)
        self.side_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.side_panel.setWidgetResizable(True)
        self.side_panel.viewport().setObjectName("doodleSidePanelViewport")
        self.side_panel.viewport().setAutoFillBackground(False)

        side_inner = QWidget()
        side_inner.setObjectName("doodleSideInner")
        right_col = QVBoxLayout(side_inner)
        right_col.setContentsMargins(12, 10, 12, 10)
        right_col.setSpacing(8)
        self.alpha_hud = PosteriorAlphaHud(flat=True)
        self.alpha_hud.channelModeChanged.connect(self.set_channel_mode)
        self.alpha_hud.foldRequested.connect(self.toggle_side_panels)
        right_col.addWidget(self.alpha_hud)

        rule_1 = QFrame()
        rule_1.setObjectName("inspectorRule")
        rule_1.setFixedHeight(1)
        right_col.addWidget(rule_1)

        right_col.addWidget(populate_controls_card(self))

        rule_2 = QFrame()
        rule_2.setObjectName("inspectorRule")
        rule_2.setFixedHeight(1)
        right_col.addWidget(rule_2)

        right_col.addWidget(populate_runs_card(self))
        right_col.addStretch(1)
        self.side_panel.setWidget(side_inner)
        side_container_lay.addWidget(self.side_panel)
        root.addWidget(self.side_container)

        self.stop_trial_button.setEnabled(False)
        self._refresh_runs_ui()
        self._sync_record_state_ui(force_style=True)

    # --- Theme & Appearance ---

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self._applying_light = True
        try:
            tokens = material_tokens(self._light)
            self.setPalette(material_palette(tokens))
            self.setStyleSheet(_plugin_stylesheet(tokens))
            self.canvas.set_light(self._light)
            self.spectrogram_widget.set_light(self._light)
            self.side_container.set_light(self._light)
            self.alpha_hud.set_light(self._light)
            self.controls_card.set_light(self._light)
            self.runs_card.set_light(self._light)
            self.replay_bar.set_light(self._light)
            self.tilt_checkbox.set_light(self._light)
            self.alpha_hud.mode_combo.set_light(self._light)
            self.participant_combo.set_light(self._light)
            self.guard_combo.set_light(self._light)
            self.sensitivity_combo.set_light(self._light)
            self._sync_record_state_ui(force_style=True)
        finally:
            self._applying_light = False

    def event(self, e: QEvent) -> bool:
        if (
            e.type() == QEvent.Type.ShortcutOverride
            and self.isVisible()
            and (e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier) == Qt.KeyboardModifier.NoModifier  # type: ignore[attr-defined]
        ):
            if e.key() in (Qt.Key.Key_Space, Qt.Key.Key_P):  # type: ignore[attr-defined]
                e.accept()
                return True
        return super().event(e)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if getattr(self, "_applying_light", False):
            return
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            win = self.window()
            if win is not None:
                is_light = win.palette().window().color().lightness() >= 128
                if is_light != self._light:
                    self.set_light(is_light)

    def set_popout_state(self, popped_out: bool) -> None:
        self._is_popped_out = bool(popped_out)
        self.popout_button.setText("Dock In Viewer" if self._is_popped_out else "Pop Out")
        if self._is_popped_out:
            release_host_inspector_fold(self._resolve_host_viewer(), self)
        else:
            self._sync_host_inspector_fold_state()

    def restore_host_inspector_if_needed(self) -> None:
        """Release Doodle's fold lease and restore the host `ViewerWindow` inspector if folded."""
        release_host_inspector_fold(self._resolve_host_viewer(), self)

    def _sync_host_inspector_fold_state(self) -> None:
        """Synchronize Doodle's fold state with the shared host `ViewerWindow` inspector lease."""
        if self._is_popped_out:
            release_host_inspector_fold(self._resolve_host_viewer(), self)
        else:
            sync_host_inspector_fold(
                self._resolve_host_viewer(),
                self,
                folded=bool(self._side_panels_folded),
            )

    def set_side_panels_folded(self, folded: bool, *, sync_host_inspector: bool = True) -> None:
        """Fold (`True`) or unfold (`False`) Doodle's right sidebar and the host inspector column."""
        target = bool(folded)
        changed = target != self._side_panels_folded
        self._side_panels_folded = target
        self.side_container.setVisible(not target)
        self.side_panel.setVisible(not target)
        self.canvas.set_side_panels_folded(target)
        if sync_host_inspector:
            self._sync_host_inspector_fold_state()
        if changed:
            self.sidePanelsFoldedChanged.emit(target)
            self.log_debug_event("SIDE_PANELS_FOLD", f"folded={target}")
        if self.isVisible():
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def toggle_side_panels(self) -> bool:
        """Toggle both right-hand columns (Doodle sidebar + host inspector) and keep canvas focus."""
        self.set_side_panels_folded(not self._side_panels_folded)
        return self._side_panels_folded

    # --- Acquisition-Thread Non-Blocking Queue Entry ---

    def enqueue_raw_frame(
        self,
        eeg_f32: np.ndarray,
        telemetry_f32: np.ndarray,
        arrival_mono_s: float,
        recorded_sample_index: Optional[int] = None,
    ) -> None:
        """Non-blocking producer called on acquisition thread; returns immediately."""
        if self._replay_mode:
            return
        owner = self._owner_plugin
        if owner is not None and bool(getattr(getattr(owner, "buffer", None), "is_replay", False)):
            return
        eeg_arr = np.array(eeg_f32, dtype=np.float32, copy=True)
        tel_dtype = np.float64 if np.asarray(telemetry_f32).dtype == np.float64 else np.float32
        tel_arr = np.array(telemetry_f32, dtype=tel_dtype, copy=True)
        if eeg_arr.size == 0 or eeg_arr.shape[0] == 0:
            return
        item = (
            eeg_arr,
            tel_arr,
            float(arrival_mono_s),
            int(recorded_sample_index) if recorded_sample_index is not None else None,
        )
        try:
            self._raw_queue.put_nowait(item)
        except queue.Full:
            try:
                self._raw_queue.get_nowait()
                self._queue_drops += 1
            except queue.Empty:
                pass
            try:
                self._raw_queue.put_nowait(item)
            except queue.Full:
                pass
        self._rx_frame_count += 1
        if tel_arr.ndim == 2 and tel_arr.shape[1] >= 9 and bool(np.any(tel_arr[:, 8] == 1.0)):
            self._valid_rx_frame_count += 1
            self._last_valid_enqueue_mono_s = time.monotonic()

    def _clear_raw_queue(self) -> int:
        """Discard queued raw frames without feeding `self.tracker`, `self.guard`, or `self.engine`."""
        dropped = 0
        with self._dsp_lock:
            while True:
                try:
                    self._raw_queue.get_nowait()
                    dropped += 1
                except queue.Empty:
                    break
        return dropped

    def _resolve_host_viewer(self) -> Any:
        """Locate the hosting `ViewerWindow` (docked, popped out, or direct attributes)."""
        viewer = getattr(self, "_viewer", None)
        if viewer is not None:
            return viewer
        for owner in (getattr(self, "parent_plugin", None), self._owner_plugin):
            if owner is not None and (v := getattr(owner, "viewer", None)) is not None:
                return v
        cur: Any = self.parentWidget()
        while cur is not None:
            if hasattr(cur, "gteg_importer"):
                return cur
            cur = cur.parentWidget()
        return None

    def _is_host_recording_busy(self) -> bool:
        if self._saving_sealed:
            return True
        viewer = self._resolve_host_viewer()
        if viewer is None:
            return bool(self._is_recording_active_cb()) if self._is_recording_active_cb is not None else False
        buf = getattr(viewer, "buffer", None)
        rec = getattr(buf, "recorder", None) if buf is not None else None
        rec_ctrl = getattr(viewer, "recording", None)
        return bool(
            (rec is not None and (getattr(rec, "pending", False) or getattr(rec, "recording", False)))
            or (rec_ctrl is not None and getattr(rec_ctrl, "worker", None) is not None)
        )

    def _is_recording_currently_active(self) -> bool:
        viewer = self._resolve_host_viewer()
        if viewer is not None:
            buf = getattr(viewer, "buffer", None)
            rec = getattr(buf, "recorder", None) if buf is not None else None
            if rec is not None and (getattr(rec, "recording", False) or getattr(rec, "pending", False)):
                return True
        if self._is_recording_active_cb is not None:
            try:
                if bool(self._is_recording_active_cb()):
                    return True
            except Exception:  # noqa: BLE001
                pass
        return bool(self.tape.recording)

    def _is_save_worker_inflight(self) -> bool:
        viewer = self._resolve_host_viewer()
        rec_ctrl = getattr(viewer, "recording", None) if viewer is not None else None
        return bool(
            self._saving_sealed
            or (rec_ctrl is not None and getattr(rec_ctrl, "worker", None) is not None)
        )

    def _is_save_failed(self) -> bool:
        viewer = self._resolve_host_viewer()
        rec_ctrl = getattr(viewer, "recording", None) if viewer is not None else None
        return bool(rec_ctrl is not None and getattr(rec_ctrl, "save_failed", False))

    def _compute_recording_state(self) -> str:
        if self._is_save_worker_inflight():
            return "saving"
        if self._is_save_failed():
            return "save_failed"
        if self._is_recording_currently_active():
            return "recording"
        if self._replay_mode:
            return "replay"
        return "idle"

    def _current_replay_imported_format(self) -> Optional[str]:
        sess = self._replay_session
        if sess is not None and isinstance(sess.manifest, dict):
            imp = sess.manifest.get("imported_from_format")
            if isinstance(imp, str) and imp.strip():
                return imp.strip().lower()
        return None

    def _current_replay_badge_text(self) -> str:
        return replay_badge_text_for(
            self._replay_archive_path,
            imported_format=self._current_replay_imported_format(),
        )

    def _sync_record_state_ui(self, *, force_style: bool = False) -> None:
        state = self._compute_recording_state()
        rep_status = replay_status_text_for(
            self._replay_archive_path,
            imported_format=self._current_replay_imported_format(),
        )
        labels = {
            "saving": "Saving .gteg…",
            "save_failed": "Save failed · Retry in top bar",
            "recording": "● Recording .gteg",
            "replay": rep_status,
            "idle": "Record via top bar ●",
        }
        tips = {
            "saving": "Finalizing and enriching .gteg archive…",
            "save_failed": "Save failed — click the top-bar Record EEG button to choose a new destination.",
            "recording": "Recording .gteg EEG, 8–12 Hz spectrogram, and Target Alpha Bandpower gameplay.",
            "replay": f"Viewing recorded replay ({rep_status}; live recording disabled).",
            "idle": "Recording is controlled via the top-bar Record EEG button.",
        }
        text = labels[state]
        self._recording_state = state
        if self.recording_status_label.text() != text:
            self.recording_status_label.setText(text)
        self.recording_status_label.setToolTip(tips[state])
        prev_prop = self.recording_status_label.property("recState")
        if prev_prop != state or force_style:
            self.recording_status_label.setProperty("recState", state)
            style = self.recording_status_label.style()
            if style is not None:
                style.unpolish(self.recording_status_label)
                style.polish(self.recording_status_label)
            self.recording_status_label.update()

    def drain_raw_queue(self, *, update_engine: bool = True) -> tuple[list[AlphaEstimate], Optional[ArtifactStatus]]:
        """Drain queued raw frames in exact 250 Hz sample order (thread-safe via `_dsp_lock`)."""
        new_estimates: list[AlphaEstimate] = []
        cal_eligible: list[AlphaEstimate] = []
        last_status: Optional[ArtifactStatus] = None

        with self._dsp_lock:
            while True:
                try:
                    eeg, tel, arrival_mono_s, rec_idx = self._raw_queue.get_nowait()
                except queue.Empty:
                    break

                if rec_idx is not None:
                    self._latest_rec_sample_idx = rec_idx + max(0, len(eeg) - 1)

                sample_clean = None
                if update_engine:
                    last_status = self.guard.update(eeg, tel, arrival_mono_s)
                    sample_clean = self.guard.last_sample_clean

                trial_el = (
                    self.engine.trial_elapsed_s
                    if (self.engine.trial_mode in VALID_TRIAL_CONDITIONS and self.engine.state == "playing")
                    else None
                )
                self.spectrogram_buf.push_frame(eeg, tel, trial_elapsed_s=trial_el)
                if last_status is not None and not last_status.signal_ok:
                    self.spectrogram_buf.mark_gap()

                ests = self.tracker.push_frame(
                    eeg, tel, arrival_mono_s, recorded_sample_index=rec_idx, sample_clean=sample_clean
                )
                ch_mode = self.engine.channel_mode
                for est in ests:
                    new_estimates.append(est)
                    if est.is_window_clean_for_mode(ch_mode) and not self.guard.in_hold:
                        cal_eligible.append(est)
                    if not self._live_recorder_session or est.recorded_sample_index is not None:
                        self.tape.record_alpha_estimate(est)
                    if update_engine:
                        self.engine.apply_alpha_estimate(est)

            self._pending_cal_estimates = cal_eligible

        return new_estimates, last_status

    # --- Controls & Actions ---

    def set_channel_mode(self, mode: str) -> None:
        if mode in ("oz", "posterior_mean"):
            cal_cancelled = False
            with self._dsp_lock:
                self.tracker.set_channel_mode(mode)
                self.engine.set_channel_mode(mode)
                self.guard.set_channel_mode(mode)
                self.spectrogram_buf.set_channel_mode(mode)
                if self.calibrator.active and self.calibrator.channel_mode != mode:
                    self.calibrator.cancel()
                    self.engine.set_calibrating(False)
                    cal_cancelled = True
            if cal_cancelled:
                self.calibrate_button.setText("Calibrate (20 s)")
            idx = self.alpha_hud.mode_combo.findData(mode)
            if idx >= 0 and self.alpha_hud.mode_combo.currentIndex() != idx:
                self.alpha_hud.mode_combo.setCurrentIndex(idx)
            self.log_debug_event("CHANNEL_MODE_CHANGE", f"channel_mode={mode}")

    def _on_guard_combo_changed(self, _idx: int) -> None:
        mode = self.guard_combo.currentData()
        if mode in VALID_GUARD_MODES:
            self.set_guard_mode(str(mode))

    def set_guard_mode(self, mode: str) -> None:
        if mode in VALID_GUARD_MODES:
            with self._dsp_lock:
                self.guard.set_guard_mode(mode)
                ptp_lim = self.guard.ptp_limit_uv
            idx = self.guard_combo.findData(mode)
            if idx >= 0 and self.guard_combo.currentIndex() != idx:
                self.guard_combo.blockSignals(True)
                self.guard_combo.setCurrentIndex(idx)
                self.guard_combo.blockSignals(False)
            self.log_debug_event(
                "GUARD_MODE_CHANGE",
                f"guard_mode={mode} ptp_limit_uv={ptp_lim}",
            )

    def _on_sensitivity_combo_changed(self, _idx: int) -> None:
        preset = self.sensitivity_combo.currentData()
        if preset in VALID_SENSITIVITY_PRESETS:
            self.set_sensitivity(str(preset))

    def set_sensitivity(self, preset: str) -> None:
        if preset in VALID_SENSITIVITY_PRESETS:
            with self._dsp_lock:
                self.engine.set_sensitivity(preset)
            idx = self.sensitivity_combo.findData(preset)
            if idx >= 0 and self.sensitivity_combo.currentIndex() != idx:
                self.sensitivity_combo.blockSignals(True)
                self.sensitivity_combo.setCurrentIndex(idx)
                self.sensitivity_combo.blockSignals(False)
            self.log_debug_event("SENSITIVITY_CHANGE", f"sensitivity={preset}")

    def set_tilt_neutral(self) -> bool:
        with self._dsp_lock:
            ok = self.guard.set_neutral_from_current()
        if ok:
            self.status_note.setText("Headset tilt neutral pose set (±6° deadzone).")
        else:
            self.status_note.setText("Waiting for valid accelerometer sample before setting neutral.")
        return ok

    def set_tilt_enabled(self, enabled: bool) -> None:
        self.tilt_checkbox.setChecked(bool(enabled))

    def start_calibration(self) -> None:
        if self._standalone_replay_only or self.calibrator.active:
            return
        if self._replay_mode:
            self.exit_replay_mode()
        self.toggle_calibration()

    def toggle_calibration(self) -> None:
        if self._standalone_replay_only:
            return
        if self._replay_mode:
            self.exit_replay_mode()
        now = time.monotonic()
        with self._dsp_lock:
            if self.calibrator.active:
                result = self.calibrator.finish_early(now)
                self._finish_calibration(result, now)
                return
            self._bt_error_active = False
            self.calibrator.start(now, channel_mode=self.engine.channel_mode)
            self.engine.set_calibrating(True)
            self.tape.record_event(
                "CALIBRATION_START", condition="CALIBRATION", mono_s=now,
                sample_index=self._latest_rec_sample_idx, detail=f"channel_mode={self.engine.channel_mode}",
            )
            ch_m, g_m = self.engine.channel_mode, self.guard.guard_mode
        self.calibrate_button.setText("Finish Calibration")
        self.status_note.setText("Calibrating 20 s personal baseline (first 2 s excluded)...")
        self.log_debug_event("CALIBRATION_START", f"channel_mode={ch_m} guard_mode={g_m}")

    def _finish_calibration(self, result: Optional[CalibrationResult], now: float) -> None:
        with self._dsp_lock:
            self.engine.set_calibrating(False)
            if result is not None:
                self.set_channel_mode(result.channel_mode)
                self.engine.set_calibration(result)
                self._participant_cal_results[self._active_participant_id] = result
                self.run_store.set_participant_calibration(self._active_participant_id, result.to_dict())
                self.tape.set_calibration(result)
                self.tape.record_event(
                    "CALIBRATION_END", condition="CALIBRATION", mono_s=now,
                    sample_index=self._latest_rec_sample_idx,
                    detail=f"baseline={result.baseline_median_uv2:.2f} target={result.target_uv2:.2f} n={result.n_estimates}",
                )
                clean_n, valid_n = self.calibrator.clean_count, self.calibrator.valid_count
                r_in_uv2, r_out_uv2 = self.engine.ring_in_uv2, self.engine.ring_out_uv2
        self.calibrate_button.setText("Calibrate (20 s)")
        if result is not None:
            self.log_debug_event(
                "CALIBRATION_END",
                f"baseline={result.baseline_median_uv2:.2f} target={result.target_uv2:.2f} "
                f"n={result.n_estimates} clean={clean_n} valid={valid_n} "
                f"used_fallback={result.used_fallback} used_all_valid_fallback={result.used_all_valid_fallback}",
            )
            tag = " (fallback)" if result.used_fallback else (f" (n={result.n_estimates} dry-cap valid)" if result.used_all_valid_fallback else f" (n={result.n_estimates})")
            self.status_note.setText(
                f"Baseline {result.baseline_median_uv2:.1f} µV² · Ring [{r_in_uv2:.1f}–{r_out_uv2:.1f} µV²]{tag}"
            )

    # --- Participant Roster & Chronological Without-Aid / With-Aid Trials ---

    def _on_participant_changed(self, raw_text: str) -> None:
        if self._replay_mode:
            return
        pid = self.run_store.ensure_participant(raw_text)
        prev_pid = self._active_participant_id
        self._active_participant_id = pid
        cal_obj = self._participant_cal_results.get(pid)
        if cal_obj is not None:
            self.set_channel_mode(cal_obj.channel_mode)
            with self._dsp_lock:
                self.engine.set_calibration(cal_obj)
            return
        saved_cal = self.run_store.get_participant_calibration(pid)
        if saved_cal is not None and isinstance(saved_cal.get("baseline_median_uv2"), (int, float)):
            base_u = float(saved_cal["baseline_median_uv2"])
            targ_u = float(saved_cal.get("target_uv2") or base_u * 1.25)
            if base_u > 0.0:
                with self._dsp_lock:
                    self.engine.set_baseline(base_u, targ_u)
            return
        if pid != prev_pid and (
            self.engine.calibration is not None
            or self.run_store.has_calibrations
            or bool(self._participant_cal_results)
        ):
            with self._dsp_lock:
                self.engine.set_baseline(DEFAULT_BASELINE_UV2)

    def set_participant(self, participant_id: str) -> str:
        if self._replay_mode:
            return self._active_participant_id
        pid = self.run_store.ensure_participant(participant_id)
        with QSignalBlocker(self.participant_combo):
            idx = self.participant_combo.findText(pid)
            if idx < 0:
                self.participant_combo.addItem(pid)
                idx = self.participant_combo.findText(pid)
            self.participant_combo.setCurrentIndex(max(0, idx))
            self.participant_combo.setEditText(pid)
        self._on_participant_changed(pid)
        return pid

    def add_next_participant(self) -> str:
        if self._replay_mode:
            return self._active_participant_id
        pid = self.run_store.add_next_participant()
        self.set_participant(pid)
        self.status_note.setText(f"Selected participant {pid}. Calibrate or press Without Aid / With Aid.")
        return pid

    @staticmethod
    def _format_run_item_text(rec: DoodleRunRecord) -> str:
        ts_short = ""
        if "T" in rec.completed_utc_iso:
            ts_short = rec.completed_utc_iso.split("T", 1)[1][:8]
        prefix_ts = f"{ts_short} · " if ts_short else ""
        return (
            f"#{rec.run_index} · {prefix_ts}{rec.participant_id} · "
            f"{rec.button_label} (#{rec.condition_attempt}) · {rec.distance_m:,.0f} m"
        )

    def _refresh_runs_ui(self, runs_override: Optional[Sequence[DoodleRunRecord]] = None) -> None:
        runs = tuple(runs_override) if runs_override is not None else self.run_store.runs
        self.runs_list_widget.clear()
        for rec in runs:
            self.runs_list_widget.addItem(self._format_run_item_text(rec))
        if self.runs_list_widget.count() > 0:
            self.runs_list_widget.scrollToBottom()

        if not runs:
            self.runs_summary_label.setText("0 runs · Press Without Aid or With Aid (unlimited attempts)")
            return
        wo_vals = [r.distance_m for r in runs if r.condition == "without_aid"]
        wi_vals = [r.distance_m for r in runs if r.condition == "with_aid"]
        parts: list[str] = [f"{len(runs)} run{'s' if len(runs) != 1 else ''}"]
        if wo_vals:
            parts.append(f"Without Aid {float(np.mean(wo_vals)):,.0f}m (n={len(wo_vals)})")
        if wi_vals:
            parts.append(f"With Aid {float(np.mean(wi_vals)):,.0f}m (n={len(wi_vals)})")
        if wo_vals and wi_vals:
            delta = float(np.mean(wi_vals)) - float(np.mean(wo_vals))
            parts.append(f"Δ {delta:+,.0f}m")
        self.runs_summary_label.setText(" · ".join(parts))

    def start_without_aid_trial(self) -> None:
        self.start_aid_trial("without_aid")

    def start_with_aid_trial(self) -> None:
        self.start_aid_trial("with_aid")

    def start_aid_trial(
        self,
        condition: str,
        *,
        duration_s: Optional[float] = None,
        mono_s: Optional[float] = None,
    ) -> None:
        """Start a chronological `Without Aid` (ring masked) or `With Aid` (ring visible) run."""
        if self._standalone_replay_only:
            return
        if self._replay_mode:
            self.exit_replay_mode()
        norm_c = str(condition or "").strip().lower()
        if norm_c not in VALID_TRIAL_CONDITIONS:
            raise ValueError(f"condition must be one of {VALID_TRIAL_CONDITIONS}, got {condition!r}")
        dur = float(duration_s) if duration_s is not None else self._trial_duration_s
        now = float(mono_s) if mono_s is not None and math.isfinite(float(mono_s)) else time.monotonic()
        pid = self.run_store.ensure_participant(self.participant_combo.currentText() or self._active_participant_id)
        self._active_participant_id = pid

        with self._dsp_lock:
            if self.calibrator.active:
                self.calibrator.cancel()
                self.engine.set_calibrating(False)
            self._bt_error_active = False
            # If switching mid-trial, mark previous press aborted before logging new chronological press
            if self.engine.trial_mode in VALID_TRIAL_CONDITIONS and self.engine.state in ("playing", "paused", "artifact_pause"):
                abort_evs = self.engine.abort_aid_trial(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
                self.tape.record_events(abort_evs)
                self.run_store.mark_press_aborted()

            press_ev = self.run_store.record_button_press(
                norm_c,
                participant_id=pid,
                pressed_mono_s=now,
            )
            self.spectrogram_buf.begin_trial()
            events = self.engine.start_aid_trial(
                norm_c,
                participant_id=pid,
                condition_attempt=press_ev.condition_attempt,
                press_index=press_ev.press_index,
                duration_s=dur,
                mono_s=now,
                recorded_sample_index=self._latest_rec_sample_idx,
            )
            self.tape.record_events(events)
            snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_game_state(snap, force=True)
            self.tape.update_game_manifest(
                {
                    "protocol_runs": self.run_store.to_manifest_payload(
                        active_participant_id=pid,
                        channel_mode=self.engine.channel_mode,
                    )
                }
            )

        self.calibrate_button.setText("Calibrate (20 s)")
        self.stop_trial_button.setEnabled(True)
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        ring_state = "Target Alpha Bandpower masked" if norm_c == "without_aid" else "Target Alpha Bandpower visible"
        self.status_note.setText(
            f"Press #{press_ev.press_index}: {pid} · {press_ev.button_label} #{press_ev.condition_attempt} "
            f"({dur:.0f} s, {ring_state})"
        )
        self.log_debug_event(
            "AID_TRIAL_START",
            f"press={press_ev.press_index} participant={pid} button=\"{press_ev.button_label}\" "
            f"attempt={press_ev.condition_attempt} duration_s={dur:.1f}",
        )

    def stop_aid_trial(self) -> None:
        """Cancel an active `Without Aid` / `With Aid` trial cleanly."""
        if self._replay_mode:
            return
        now = time.monotonic()
        with self._dsp_lock:
            events = self.engine.abort_aid_trial(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            if not events:
                self.stop_trial_button.setEnabled(False)
                return
            self.run_store.mark_press_aborted()
            self.spectrogram_buf.end_trial()
            self.tape.record_events(events)
            snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_game_state(snap, force=True)
            self.tape.update_game_manifest(
                {
                    "protocol_runs": self.run_store.to_manifest_payload(
                        active_participant_id=self._active_participant_id,
                        channel_mode=self.engine.channel_mode,
                    )
                }
            )
        self.stop_trial_button.setEnabled(False)
        self.canvas.set_snapshot(snap, calibrating_progress=None, dt_s=0.0)
        self.status_note.setText("Cancelled active trial. Press Without Aid or With Aid for a new run.")
        self.log_debug_event("AID_TRIAL_ABORT", f"participant={self._active_participant_id}")

    def _handle_completed_aid_trial_locked(self, now: float) -> Optional[DoodleRunRecord]:
        summary = self.engine.last_completed_trial_summary
        if summary is None:
            return None
        record = self.run_store.record_completed_run(**summary)
        self.spectrogram_buf.freeze_completed_trial(
            duration_s=max(1.0, record.duration_active_s),
            boost_intervals=record.boost_intervals,
            label=f"Run #{record.run_index} · {record.participant_id} · {record.display_tag} · {record.distance_m:,.0f} m",
        )
        snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
        self.tape.record_game_state(snap, force=True)
        self.tape.update_game_manifest(
            {
                "protocol_runs": self.run_store.to_manifest_payload(
                    active_participant_id=self._active_participant_id,
                    channel_mode=self.engine.channel_mode,
                )
            }
        )
        return record

    def clear_recorded_runs(self) -> None:
        if self._replay_mode:
            return
        with self._dsp_lock:
            self.run_store.clear_runs(keep_participants=True)
            self.spectrogram_buf.clear_frozen_trial()
            if self.tape.recording:
                self.tape.update_game_manifest(
                    {
                        "protocol_runs": self.run_store.to_manifest_payload(
                            active_participant_id=self._active_participant_id,
                            channel_mode=self.engine.channel_mode,
                        )
                    }
                )
        self._refresh_runs_ui()
        self.status_note.setText("Cleared chronological run log.")

    def _active_run_store(self) -> ChronologicalRunStore:
        if self._replay_mode and self._archive_timeline is not None:
            return self._archive_timeline.protocol_run_store
        return self.run_store

    def export_active_runs_csv(self, path: Path | str) -> Path:
        store = self._active_run_store()
        out = store.export_csv(Path(path))
        self.status_note.setText(f"Exported {len(store.runs)} chronological run(s) -> {out.name}")
        return out

    def export_active_runs_json(self, path: Path | str) -> Path:
        store = self._active_run_store()
        active_pid = (
            (self.participant_combo.currentText() or self._active_participant_id)
            if self._replay_mode
            else self._active_participant_id
        )
        active_ch = (
            self._archive_timeline.channel_mode
            if (self._replay_mode and self._archive_timeline is not None)
            else self.engine.channel_mode
        )
        out = store.export_json(
            Path(path),
            active_participant_id=active_pid,
            channel_mode=active_ch,
        )
        self.status_note.setText(f"Exported chronological runs & button presses -> {out.name}")
        return out

    def _export_runs_csv_dialog(self) -> Optional[Path]:
        default_path = Path.home() / "Documents" / "doodle_jump_chronological_runs.csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Chronological Without-Aid / With-Aid Runs (CSV)",
            str(default_path),
            "CSV Table (*.csv)",
        )
        if not path:
            return None
        return self.export_active_runs_csv(Path(path))

    def _export_runs_json_dialog(self) -> Optional[Path]:
        default_path = Path.home() / "Documents" / "doodle_jump_chronological_runs.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Chronological Without-Aid / With-Aid Runs (JSON)",
            str(default_path),
            "JSON Document (*.json)",
        )
        if not path:
            return None
        return self.export_active_runs_json(Path(path))

    def toggle_recording(self) -> None:
        """Start or stop `.gteg` recording (capturing EEG + spectrogram + Target Alpha Bandpower gameplay)."""
        if self._standalone_replay_only or self._replay_mode:
            return
        if self._on_toggle_record_cb is not None:
            self._on_toggle_record_cb()
        self._sync_record_state_ui()

    def start_round(self) -> None:
        if self._standalone_replay_only:
            self._toggle_replay_play()
            return
        if self._replay_mode:
            self.exit_replay_mode()
        now = time.monotonic()
        with self._dsp_lock:
            if self.calibrator.active:
                self.calibrator.cancel()
                self.engine.set_calibrating(False)
            if self.engine.trial_mode in VALID_TRIAL_CONDITIONS and self.engine.state in ("playing", "paused", "artifact_pause"):
                self.run_store.mark_press_aborted()
            self.spectrogram_buf.end_trial()
            self.spectrogram_buf.clear_frozen_trial()
            self._bt_error_active = False
            events = self.engine.start_round(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_events(events)
            snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_game_state(snap, force=True)
            r_idx, b_uv2, t_uv2, sens = self.engine.round_index, self.engine.baseline_uv2, self.engine.target_uv2, self.engine.sensitivity
        self.calibrate_button.setText("Calibrate (20 s)")
        self.stop_trial_button.setEnabled(False)
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self.status_note.setText("Round live! Raise posterior 8–12 Hz alpha for stronger jumps.")
        self.log_debug_event("ROUND_START", f"round={r_idx} baseline={b_uv2:.2f} target={t_uv2:.2f} sensitivity={sens}")

    def toggle_pause(self) -> None:
        if self._replay_mode:
            self._toggle_replay_play()
            return
        now = time.monotonic()
        with self._dsp_lock:
            events = self.engine.toggle_pause(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_events(events)

    def _handle_popout_clicked(self) -> None:
        if self._on_toggle_popout_cb is not None:
            self._on_toggle_popout_cb()

    # --- Recording Session Hooks (called by DoodleJumpPlugin) ---

    def on_recording_started(
        self, path: Path | str, start_mono_s: float, *, initial_sample_index: int = 0
    ) -> None:
        init_idx = max(0, int(initial_sample_index))
        self._saving_sealed = False
        with self._dsp_lock:
            self._live_recorder_session = True
            self._latest_rec_sample_idx = init_idx
            self.tape.begin_recording(
                start_mono_s=start_mono_s,
                game_metadata={
                    "channel_mode": self.engine.channel_mode, "guard_mode": self.guard.guard_mode,
                    "sensitivity": self.engine.sensitivity, "baseline_uv2": self.engine.baseline_uv2,
                    "target_uv2": self.engine.target_uv2, "destination": str(path),
                    "protocol_runs": self.run_store.to_manifest_payload(
                        active_participant_id=self._active_participant_id,
                        channel_mode=self.engine.channel_mode,
                    ),
                },
            )
            if self.engine.calibration is not None:
                self.tape.set_calibration(self.engine.calibration)
            self.tape.record_event(
                "GAME_RECORD_START", condition="GAME", mono_s=start_mono_s, sample_index=init_idx,
                detail=f"channel_mode={self.engine.channel_mode}",
            )
            snap = self.engine.snapshot(start_mono_s, recorded_sample_index=init_idx)
            self.tape.record_game_state(snap, force=True)
        self.replay_button.setEnabled(False)
        self._sync_record_state_ui()
        self.log_debug_event("RECORD_START", f"path={path}")

    def on_recording_sealed(self, _reason: str = "") -> None:
        self._saving_sealed = True
        self.replay_button.setEnabled(False)
        self._sync_record_state_ui()

    def capture_immutable_save_payload(
        self, *, stop_event_phase: str = "GAME_RECORD_STOP"
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Drain queued frames and capture a pure-Python immutable save payload for `.gteg` enrichment."""
        with self._dsp_lock:
            _, last_st = self.drain_raw_queue(update_engine=True)
            if last_st is not None:
                self._last_status = last_st
            self._live_recorder_session = False
            rec_sample_idx = self._latest_rec_sample_idx
            self._latest_rec_sample_idx = None
            now = time.monotonic()
            snap = self.engine.snapshot(now, recorded_sample_index=rec_sample_idx)
            self.tape.record_game_state(snap, force=True)
            self.tape.record_event(
                stop_event_phase, condition="GAME", mono_s=now,
                sample_index=rec_sample_idx, detail=f"best_score={self.engine.best_score}",
            )
            payload = self.tape.end_recording()
            game_manifest: dict[str, Any] = {
                "channel_mode": self.engine.channel_mode, "guard_mode": self.guard.guard_mode,
                "sensitivity": self.engine.sensitivity, "baseline_uv2": self.engine.baseline_uv2,
                "target_uv2": self.engine.target_uv2, "best_score": self.engine.best_score,
                "rounds_played": self.engine.round_index, "dropout_resets": self.tracker.bt_reset_count,
                "protocol_runs": self.run_store.to_manifest_payload(
                    active_participant_id=self._active_participant_id,
                    channel_mode=self.engine.channel_mode,
                ),
            }
            if self.engine.calibration is not None:
                game_manifest["calibration"] = self.engine.calibration.to_dict()
        return payload, game_manifest

    def finalize_tape_on_save_worker(self, saved_path: Path) -> Path:
        """Run on the save worker thread BEFORE `RecordControl.settled` emits."""
        payload, game_manifest = self.capture_immutable_save_payload()
        enriched = enrich_gteg_with_game_session(saved_path, payload, game_manifest=game_manifest)
        alpha_arr = payload.get("alpha_10hz")
        alpha_n = int(len(alpha_arr)) if alpha_arr is not None else len(payload.get("alpha_estimates") or [])
        states_n = len(payload.get("game_state") or payload.get("game_states") or [])
        events_n = len(payload.get("events") or [])
        self.log_debug_event("RECORD_SAVED", f"path={enriched} alpha_n={alpha_n} states={states_n} events={events_n}")
        return enriched

    # --- .gteg Replay Mode & Deterministic Archive Render Seeking ---

    def _default_recent_gteg_path(self) -> Optional[Path]:
        if self._replay_archive_path is not None and self._replay_archive_path.is_file():
            return self._replay_archive_path
        for owner in (getattr(self, "parent_plugin", None), self._owner_plugin):
            last_p = getattr(owner, "last_enriched_gteg", None) if owner is not None else None
            if isinstance(last_p, Path) and last_p.is_file():
                return last_p
        viewer = self._resolve_host_viewer()
        if viewer is not None:
            importer = getattr(viewer, "gteg_importer", None)
            imp_p = getattr(importer, "current_path", None) if importer is not None else None
            if isinstance(imp_p, Path) and imp_p.is_file():
                return imp_p
            rec_ctrl = getattr(viewer, "recording", None)
            recorder = getattr(rec_ctrl, "recorder", None) if rec_ctrl is not None else None
            rec_p = getattr(recorder, "path", None) if recorder is not None else None
            if isinstance(rec_p, Path) and rec_p.is_file():
                return rec_p
        return None

    def replay_gteg_session(self, gteg_path: Path | str) -> bool:
        """Start synchronized EEG (`.bdf`, `.edf`, `.gteg`, `.csv`) + `8–12 Hz` spectrogram + gameplay replay."""
        if self._is_host_recording_busy():
            raise RuntimeError("Cannot load replay while a recording is active or saving.")
        target = Path(gteg_path).expanduser().resolve()
        viewer = self._resolve_host_viewer()
        importer = getattr(viewer, "gteg_importer", None) if viewer is not None else None
        if (
            importer is not None
            and not self._standalone_replay_only
            and callable(getattr(importer, "import_file", None))
        ):
            return bool(importer.import_file(target))
        self.load_replay_gteg(target)
        return True

    def _open_replay_dialog(self) -> None:
        if self._is_host_recording_busy():
            self.status_note.setText("Stop and save the active recording before loading a replay.")
            return
        recent = self._default_recent_gteg_path()
        init_dir = str(recent) if recent is not None else str(WORKSPACE_DIR)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Recorded EEG Session for Replay",
            init_dir,
            IMPORT_RECORDING_FILTER,
        )
        if not path or self._is_host_recording_busy():
            return
        try:
            self.replay_gteg_session(Path(path))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not load replay", str(exc))

    def render_replay_video_mp4(
        self,
        gteg_path: Path | str,
        out_mp4: Optional[Path | str] = None,
        *,
        fps: int = 20,
        max_duration_s: Optional[float] = None,
        background: bool = False,
        open_after: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Render `.mp4` video of `.bdf`/`.edf`/`.gteg`/`.csv` + `8–12 Hz` spectrogram + gameplay."""
        src = Path(gteg_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Recording file not found: {src}")
        dst = (
            Path(out_mp4).expanduser().resolve()
            if out_mp4 is not None
            else src.with_name(f"{src.stem}_doodle_replay.mp4")
        )
        if not background:
            from nf_doodle_replay import render_doodle_replay_mp4

            res = render_doodle_replay_mp4(src, out_mp4=dst, fps=fps, max_duration_s=max_duration_s)
            if res.get("created"):
                self.status_note.setText(f"Saved gameplay replay video -> {dst.name}")
            else:
                self.status_note.setText(f"Video export failed: {res.get('error')}")
            return res

        if self._video_export_proc is not None and self._video_export_proc.state() != QProcess.ProcessState.NotRunning:
            self.status_note.setText("A gameplay video export is already in progress.")
            return None

        replay_script = (WORKSPACE_DIR / "src" / "nf_doodle_replay.py").resolve()
        if not replay_script.is_file():
            replay_script = (WORKSPACE_DIR / "nf_doodle_replay.py").resolve()
        cmd_args = [str(replay_script), "--gteg", str(src), "--out-mp4", str(dst), "--fps", str(int(fps))]
        if max_duration_s is not None and math.isfinite(float(max_duration_s)) and float(max_duration_s) > 0:
            cmd_args.extend(["--max-duration-s", str(float(max_duration_s))])

        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("QT_QPA_PLATFORM", "offscreen")
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(WORKSPACE_DIR))
        self._video_export_proc = proc
        self._video_export_target = dst
        self._video_open_on_finish = bool(open_after)
        self.export_video_button.setEnabled(False)
        self.export_video_button.setText("Video…")
        self.status_note.setText(f"Rendering gameplay + spectrogram video -> {dst.name}…")
        proc.finished.connect(self._on_video_export_finished)
        proc.start(sys.executable, cmd_args)
        return None

    def _on_video_export_finished(self, exit_code: int, _exit_status: Any) -> None:
        proc = self._video_export_proc
        self._video_export_proc = None
        dst = self._video_export_target
        open_after = self._video_open_on_finish
        self._video_export_target = None
        self._video_open_on_finish = False
        err_out = ""
        if proc is not None:
            try:
                err_out = bytes(proc.readAllStandardError()).decode("utf-8", errors="replace").strip()
            except Exception:  # noqa: BLE001
                err_out = ""
            proc.deleteLater()
        self.export_video_button.setText("Video")
        self.export_video_button.setEnabled(True)
        if exit_code == 0 and dst is not None and dst.is_file() and dst.stat().st_size > 0:
            self.status_note.setText(f"Saved gameplay video -> {dst.name}")
            if open_after and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(dst)))
        else:
            tail = err_out.splitlines()[-1] if err_out else f"exit code {exit_code}"
            self.status_note.setText(f"Gameplay video export failed: {tail}")

    def _open_export_video_dialog(self) -> None:
        if self._is_host_recording_busy():
            self.status_note.setText("Stop and save the active recording before exporting gameplay video.")
            return
        src = self._default_recent_gteg_path()
        if src is None:
            picked_src, _ = QFileDialog.getOpenFileName(
                self,
                "Select Recorded EEG Session to Render Gameplay Video",
                str(WORKSPACE_DIR),
                IMPORT_RECORDING_FILTER,
            )
            if not picked_src:
                return
            src = Path(picked_src)
        default_mp4 = src.with_name(f"{src.stem}_doodle_replay.mp4")
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Gameplay + Spectrogram Replay Video (.mp4)",
            str(default_mp4),
            "MPEG-4 Video (*.mp4)",
        )
        if not out_path:
            return
        self.render_replay_video_mp4(src, Path(out_path), background=True, open_after=True)

    def set_deterministic_render_mode(self, enabled: bool) -> None:
        """Enable or disable deterministic offscreen frame-stepping (stops internal QTimers)."""
        flag = bool(enabled)
        self._deterministic_render_mode = flag
        if flag:
            self._tick_timer.stop()
            for surface in (
                self.side_container,
                self.alpha_hud,
                self.controls_card,
                self.runs_card,
                self.replay_bar,
            ):
                surf_timer = getattr(surface, "_timer", None)
                if surf_timer is not None and callable(getattr(surf_timer, "stop", None)):
                    surf_timer.stop()
        else:
            if not self._tick_timer.isActive():
                self._last_tick_mono_s = time.monotonic()
                self._tick_timer.start()

    def load_archive_for_render(
        self,
        session: GtegSession | Path | str,
        *,
        path: Optional[Path | str] = None,
        show_replay_bar: bool = False,
    ) -> GtegSession:
        """Load a `.gteg`, `.bdf`, `.edf`, or `.csv` session onto the Qt workspace for deterministic seeking."""
        if isinstance(session, GtegSession):
            sess = session
            resolved_p = Path(path).resolve() if path is not None else None
            label_name = Path(path).name if path is not None else "session.gteg"
        else:
            p = Path(session)
            resolved_p = p.resolve()
            sess = _load_doodle_recording_session(p)
            label_name = Path(path).name if path is not None else p.name

        with self._dsp_lock:
            if self.calibrator.active:
                self.calibrator.cancel()
                self.engine.set_calibrating(False)
            if show_replay_bar and self.engine.state == "playing":
                evs = self.engine.toggle_pause(mono_s=time.monotonic(), recorded_sample_index=self._latest_rec_sample_idx)
                self.tape.record_events(evs)
            def_ch, def_g, def_s = self.engine.channel_mode, self.guard.guard_mode, self.engine.sensitivity
        self.calibrate_button.setText("Calibrate (20 s)")

        timeline = _ArchiveTimeline(
            sess,
            default_channel_mode=def_ch,
            default_guard_mode=def_g,
            default_sensitivity=def_s,
        )
        self._unbind_host_replay()
        self._archive_timeline, self._replay_session, self._replay_states = timeline, sess, timeline.states
        self._replay_archive_path = resolved_p
        self._replay_mode = True
        self._clear_raw_queue()
        self._replay_playing = bool(show_replay_bar) and not self._deterministic_render_mode
        self._replay_index = 0
        self._replay_time_s = 0.0
        self._last_seek_t_rel_s = None

        with QSignalBlocker(self.replay_slider):
            self.replay_slider.setRange(0, max(0, len(timeline.states) - 1))
            self.replay_slider.setValue(0)

        badge_txt = self._current_replay_badge_text()
        self.replay_mode_banner.setText(badge_txt)
        self.canvas.reset_visual_effects()
        self.canvas.set_replay_mode(True, render_mode=not show_replay_bar, badge_text=badge_txt)
        host_pos: Optional[int] = None
        if show_replay_bar:
            self.replay_bar.show()
            bound, frozen, host_pos = self._host_replay.bind(
                self._resolve_host_viewer(), resolved_p,
                on_position=self._on_host_replay_position,
                on_pause=self._on_host_replay_pause,
                on_loop_reset=self._on_host_replay_loop_reset,
            )
            if bound and frozen is not None:
                self._replay_playing = not frozen
            self.replay_play_btn.setText("Pause" if self._replay_playing else "Play")
        else:
            self.replay_bar.hide()

        live_controls_ok = bool(show_replay_bar) and not self._standalone_replay_only
        self.calibrate_button.setEnabled(live_controls_ok)
        self.start_button.setEnabled(live_controls_ok)
        self.without_aid_button.setEnabled(live_controls_ok)
        self.with_aid_button.setEnabled(live_controls_ok)
        self.stop_trial_button.setEnabled(False)
        for w in (
            self.participant_combo, self.next_participant_button,
            self.alpha_hud.mode_combo, self.guard_combo, self.sensitivity_combo,
            self.tilt_checkbox, self.set_neutral_button, self.clear_runs_button,
        ):
            w.setEnabled(False)
        self._sync_record_state_ui()
        self._refresh_runs_ui(runs_override=timeline.protocol_run_store.runs)
        self.status_note.setText(
            f"{badge_txt} · {label_name} (source={timeline.source_mode}, {len(timeline.states)} frames)"
        )
        if show_replay_bar and self._host_replay.bound:
            init_t = timeline.time_for_sample(host_pos) if host_pos is not None and host_pos > 0 else 0.0
            self._replay_time_s = init_t
            self._seek_and_sync_replay_ui(init_t)
        else:
            self._seek_and_sync_replay_ui(0.0) if show_replay_bar else self.seek_archive_time(0.0)
        if self._on_replay_mode_changed_cb is not None:
            self._on_replay_mode_changed_cb(True)
        return sess

    def _unbind_host_replay(self) -> None:
        self._host_replay.unbind()

    def _seek_and_sync_replay_ui(self, t_rel_s: float) -> None:
        tl = self._archive_timeline
        if tl is None:
            return
        info = self.seek_archive_time(t_rel_s)
        if self._replay_states:
            idx = max(0, min(len(self._replay_states) - 1, bisect.bisect_right(tl.state_monos, info["target_mono_s"]) - 1))
            self._replay_index = idx
            with QSignalBlocker(self.replay_slider):
                self.replay_slider.setValue(idx)
            self.replay_pos_label.setText(f"{idx + 1} / {len(self._replay_states)}")

    def _on_host_replay_position(self, sample_idx: int, time_s: float) -> None:
        if not self._replay_mode or self._archive_timeline is None:
            return
        tl = self._archive_timeline
        if tl.n_samples > 0 and 0 <= int(sample_idx) <= tl.n_samples:
            t_rel = tl.time_for_sample(int(sample_idx))
        elif math.isfinite(float(time_s)) and float(time_s) >= 0.0:
            t_rel = float(time_s)
        else:
            t_rel = 0.0
        self._replay_time_s = t_rel
        self._syncing_from_host_replay = True
        try:
            self._seek_and_sync_replay_ui(t_rel)
        finally:
            self._syncing_from_host_replay = False

    def _on_host_replay_pause(self, frozen: bool) -> None:
        if not self._replay_mode:
            return
        self._replay_playing = not bool(frozen)
        self.replay_play_btn.setText("Pause" if self._replay_playing else "Play")

    def _on_host_replay_loop_reset(self) -> None:
        if not self._replay_mode or self._archive_timeline is None:
            return
        self.canvas.reset_visual_effects()
        self._replay_time_s = 0.0
        self._seek_and_sync_replay_ui(0.0)

    def seek_archive_time(
        self,
        t_rel_s: float,
        *,
        explicit_state_idx: Optional[int] = None,
    ) -> dict[str, Any]:
        """Seek the authentic Qt workspace (`DoodleJumpCanvas` + `PosteriorAlphaHud`) to ``t_rel_s``."""
        if self._archive_timeline is None:
            raise RuntimeError("Call load_archive_for_render(session) before seek_archive_time(t_rel_s).")

        info = self._archive_timeline.state_at(t_rel_s, explicit_state_idx=explicit_state_idx)
        cur_t = float(info["t_rel_s"])
        prev_t = self._last_seek_t_rel_s
        if prev_t is None:
            dt_s = 1.0 / 60.0
        elif cur_t < prev_t - 1e-6:
            self.canvas.reset_visual_effects()
            dt_s = 0.0
        else:
            dt_s = max(0.0, min(0.05, cur_t - prev_t))
        self._last_seek_t_rel_s = cur_t

        ch_mode = str(info["channel_mode"])
        g_mode = str(info["guard_mode"])
        sens = str(info["sensitivity"])
        for combo, val in (
            (self.alpha_hud.mode_combo, ch_mode),
            (self.guard_combo, g_mode),
            (self.sensitivity_combo, sens),
        ):
            idx_c = combo.findData(val)
            if idx_c >= 0 and combo.currentIndex() != idx_c:
                with QSignalBlocker(combo):
                    combo.setCurrentIndex(idx_c)

        snap = info["snapshot"]
        replay_pid = str(snap.get("participant_id") or "").strip()
        tl_runs = self._archive_timeline.protocol_run_store.runs
        if (not replay_pid or str(snap.get("trial_mode") or "free") not in VALID_TRIAL_CONDITIONS) and tl_runs:
            target_m = float(info["target_mono_s"])
            matched_pid = ""
            for rec in tl_runs:
                if rec.started_mono_s <= target_m + 0.05:
                    matched_pid = rec.participant_id
            replay_pid = matched_pid or tl_runs[0].participant_id
        if replay_pid:
            with QSignalBlocker(self.participant_combo):
                idx_p = self.participant_combo.findText(replay_pid)
                if idx_p < 0:
                    self.participant_combo.addItem(replay_pid)
                    idx_p = self.participant_combo.findText(replay_pid)
                self.participant_combo.setCurrentIndex(max(0, idx_p))
                self.participant_combo.setEditText(replay_pid)
        if tl_runs and self.runs_list_widget.count() == len(tl_runs):
            target_m = float(info["target_mono_s"])
            sel_row = -1
            snap_p_idx = int(snap.get("press_index") or 0)
            for r_i, rec in enumerate(tl_runs):
                if snap_p_idx > 0 and rec.press_index == snap_p_idx:
                    sel_row = r_i
                    break
                if rec.completed_mono_s <= target_m + 0.05:
                    sel_row = r_i
            if sel_row >= 0 and self.runs_list_widget.currentRow() != sel_row:
                self.runs_list_widget.setCurrentRow(sel_row)
                cur_item = self.runs_list_widget.item(sel_row)
                if cur_item is not None:
                    self.runs_list_widget.scrollToItem(cur_item)

        self.canvas.set_snapshot(
            snap,
            calibrating_progress=info["calibrating_progress"],
            calibrating_remaining_s=float(info["calibrating_remaining_s"]),
            calibrating_detail=str(info["calibrating_detail"]),
            dt_s=dt_s,
        )
        spec_snap = info.get("spectrogram")
        if spec_snap is not None:
            self.spectrogram_widget.set_spectrogram(spec_snap)
        self.alpha_hud.update_state(
            po7_uv2=info["po7_uv2"],
            oz_uv2=info["oz_uv2"],
            po8_uv2=info["po8_uv2"],
            baseline_uv2=float(info["baseline_uv2"]),
            target_uv2=float(info["target_uv2"]),
            channel_mode=ch_mode,
            alpha_ratio=snap.get("alpha_ratio"),
            boost_u=float(snap.get("boost_u") or 0.0),
            buffer_fill=int(info["buffer_fill"]),
            win_samples=500,
            signal_ok=bool(info["signal_ok"]),
            pause_reason=str(info["artifact_reason"] or ""),
            tilt_deg=float(snap.get("tilt_deg") or 0.0),
            tilt_steer=float(snap.get("tilt_steer") or 0.0),
            replay_mode=True,
            ac_ptp_uv=info["ac_ptp_uv"],
            raw_ptp_uv=info["raw_ptp_uv"],
            dropout_resets=int(info["dropout_resets"]),
            val1_pct=info["val1_pct"],
            guard_mode=g_mode,
            ac_ptp_source=str(info.get("ac_ptp_source") or "bandpass_1_40hz"),
            replay_badge_text=self._current_replay_badge_text(),
        )
        return info

    def load_replay_session(
        self,
        session: GtegSession,
        path: Optional[Path | str] = None,
    ) -> GtegSession:
        """Load an already-parsed `GtegSession` (from `.bdf`, `.edf`, `.gteg`, or `.csv`) for synchronized replay."""
        if self._is_host_recording_busy():
            raise RuntimeError("Cannot load replay while a recording is active or saving.")
        return self.load_archive_for_render(session, path=path, show_replay_bar=True)

    def load_replay_gteg(self, gteg_path: Path | str) -> GtegSession:
        """Load a `.gteg`, `.bdf`, `.edf`, or `.csv` recording for playback with unmistakable REPLAY badge."""
        if self._is_host_recording_busy():
            raise RuntimeError("Cannot load .gteg replay while a recording is active or saving.")
        p = Path(gteg_path)
        session = _load_doodle_recording_session(p)
        return self.load_archive_for_render(session, path=p, show_replay_bar=True)

    def exit_replay_mode(self) -> None:
        if self._exiting_replay:
            return
        self._exiting_replay = True
        try:
            self._unbind_host_replay()
            self._replay_mode = self._replay_playing = False
            self._replay_archive_path = None
            self._replay_session = self._archive_timeline = self._last_seek_t_rel_s = None
            self._replay_states, self._replay_index, self._replay_time_s = [], 0, 0.0
            if self._deterministic_render_mode:
                self.set_deterministic_render_mode(False)

            # Discard queued replay/stale frames without polluting tracker or engine physics
            self._clear_raw_queue()
            now = time.monotonic()
            with self._dsp_lock:
                live_ch, live_g, live_s = self.engine.channel_mode, self.guard.guard_mode, self.engine.sensitivity
                snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
                cur_status = self._last_status
                buf_fill, win_samples, bt_resets = self.tracker.buffer_fill, self.tracker.win_samples, self.tracker.dropout_resets
                val1_pct = self._current_val1_pct()
                live_spec = (
                    self.spectrogram_buf.frozen_trial
                    or self.spectrogram_buf.compute_live_snapshot(force=True)
                )
                trial_running = (
                    self.engine.trial_mode in VALID_TRIAL_CONDITIONS
                    and self.engine.state in ("playing", "paused", "artifact_pause")
                )

            for combo, val in ((self.alpha_hud.mode_combo, live_ch), (self.guard_combo, live_g), (self.sensitivity_combo, live_s)):
                idx_c = combo.findData(val)
                if idx_c >= 0 and combo.currentIndex() != idx_c:
                    with QSignalBlocker(combo):
                        combo.setCurrentIndex(idx_c)
            with QSignalBlocker(self.participant_combo):
                self.participant_combo.clear()
                for pid_item in self.run_store.participant_ids:
                    self.participant_combo.addItem(pid_item)
                idx_live_p = max(0, self.participant_combo.findText(self._active_participant_id))
                self.participant_combo.setCurrentIndex(idx_live_p)
                self.participant_combo.setEditText(self._active_participant_id)

            self.replay_mode_banner.setText(REPLAY_BADGE_TEXT)
            self.canvas.reset_visual_effects()
            self.canvas.set_replay_mode(False, render_mode=False)
            self.replay_bar.hide()
            if not self._standalone_replay_only:
                for w in (
                    self.calibrate_button, self.start_button,
                    self.without_aid_button, self.with_aid_button,
                    self.participant_combo, self.next_participant_button,
                    self.alpha_hud.mode_combo, self.guard_combo, self.sensitivity_combo,
                    self.tilt_checkbox, self.set_neutral_button, self.clear_runs_button,
                ):
                    w.setEnabled(True)
                self.stop_trial_button.setEnabled(trial_running)
            self._sync_record_state_ui()
            self._refresh_runs_ui()
            self.canvas.set_snapshot(snap, calibrating_progress=None, dt_s=0.0)
            self.spectrogram_widget.set_spectrogram(live_spec)
            self.alpha_hud.update_state(
                po7_uv2=snap.get("po7_uv2"), oz_uv2=snap.get("oz_uv2"), po8_uv2=snap.get("po8_uv2"),
                baseline_uv2=float(snap["baseline_uv2"]), target_uv2=float(snap["target_uv2"]),
                channel_mode=str(snap["channel_mode"]), alpha_ratio=snap.get("alpha_ratio"),
                boost_u=float(snap["boost_u"]), buffer_fill=buf_fill, win_samples=win_samples,
                signal_ok=bool(snap["signal_ok"]), pause_reason=str(snap["pause_reason"]),
                tilt_deg=float(snap["tilt_deg"]), tilt_steer=float(snap["tilt_steer"]),
                replay_mode=False,
                ac_ptp_uv=cur_status.posterior_ptp_uv if cur_status is not None else None,
                raw_ptp_uv=cur_status.raw_ptp_uv if cur_status is not None else None,
                dropout_resets=bt_resets, val1_pct=val1_pct, guard_mode=live_g,
            )
            self.status_note.setText("Returned to live viewer feed.")
            if self._on_replay_mode_changed_cb is not None:
                self._on_replay_mode_changed_cb(False)

            viewer = self._resolve_host_viewer()
            importer = getattr(viewer, "gteg_importer", None) if viewer is not None else None
            if (
                importer is not None
                and bool(getattr(importer, "is_active", False))
                and not bool(getattr(importer, "_stopping", False))
                and callable(getattr(importer, "stop_replay", None))
            ):
                importer.stop_replay()
                self._clear_raw_queue()
        finally:
            self._exiting_replay = False

    def _toggle_replay_play(self) -> None:
        if not self._replay_mode:
            return
        if self._host_replay.bound:
            viewer = self._resolve_host_viewer()
            freeze_w = getattr(viewer, "freeze", None) if viewer is not None else None
            if freeze_w is not None and callable(getattr(freeze_w, "setChecked", None)):
                freeze_w.setChecked(self._replay_playing)
                return
        self._replay_playing = not self._replay_playing
        self.replay_play_btn.setText("Pause" if self._replay_playing else "Play")

    def _on_replay_scrub(self, idx: int) -> None:
        if not self._replay_mode or not self._replay_states:
            return
        self._replay_index = max(0, min(len(self._replay_states) - 1, int(idx)))
        target_sample_idx: Optional[int] = None
        if self._archive_timeline is not None:
            st = self._replay_states[self._replay_index]
            t_mono = float(st.get("mono_s", self._archive_timeline.start_mono_s))
            self._replay_time_s = max(0.0, t_mono - self._archive_timeline.start_mono_s)
            target_sample_idx = self._archive_timeline.sample_index_at(t_mono)
        self._render_replay_frame(self._replay_index)
        if (
            self._host_replay.bound
            and not self._syncing_from_host_replay
            and target_sample_idx is not None
            and self._host_replay.importer is not None
            and callable(getattr(self._host_replay.importer, "seek_to_sample", None))
        ):
            self._host_replay.importer.seek_to_sample(target_sample_idx, emit_signal=False)

    def _render_replay_frame(self, idx: int) -> None:
        if not self._replay_states:
            return
        idx_clamped = max(0, min(len(self._replay_states) - 1, int(idx)))
        if self._archive_timeline is not None:
            st = self._replay_states[idx_clamped]
            t_mono = float(st.get("mono_s", self._archive_timeline.start_mono_s))
            t_rel = max(0.0, t_mono - self._archive_timeline.start_mono_s)
            self.seek_archive_time(t_rel, explicit_state_idx=idx_clamped)
        else:
            st = self._replay_states[idx_clamped]
            self.canvas.set_snapshot(st, calibrating_progress=None)
            self.alpha_hud.update_state(
                po7_uv2=st.get("po7_uv2"), oz_uv2=st.get("oz_uv2"), po8_uv2=st.get("po8_uv2"),
                baseline_uv2=float(st.get("baseline_uv2") or DEFAULT_BASELINE_UV2),
                target_uv2=float(st.get("target_uv2") or DEFAULT_BASELINE_UV2 * 1.25),
                channel_mode=str(st.get("channel_mode") or "oz"), alpha_ratio=st.get("alpha_ratio"),
                boost_u=float(st.get("boost_u") or 0.0), buffer_fill=500, win_samples=500,
                signal_ok=bool(st.get("signal_ok", True)), pause_reason=str(st.get("pause_reason") or ""),
                tilt_deg=float(st.get("tilt_deg") or 0.0), tilt_steer=float(st.get("tilt_steer") or 0.0),
                replay_mode=True,
                replay_badge_text=self._current_replay_badge_text(),
            )
        self.replay_pos_label.setText(f"{idx_clamped + 1} / {len(self._replay_states)}")

    # --- 60 Hz UI Tick ---

    def step_simulation(self, dt_s: float, *, mono_s: Optional[float] = None) -> None:
        """Advance live DSP, physics, pulse-train spectrogram, and run recorder by ``dt_s``."""
        now = float(mono_s) if mono_s is not None and math.isfinite(float(mono_s)) else time.monotonic()
        dt_clamped = max(0.0, min(0.05, float(dt_s)))
        rec_busy = self._is_host_recording_busy()
        if self.replay_button.isEnabled() == rec_busy:
            self.replay_button.setEnabled(not rec_busy)
        self._sync_record_state_ui()

        if not self._first_frame_notified and self._valid_rx_frame_count > 0:
            self._first_frame_notified = True
            if self._on_first_frame_cb is not None:
                self._on_first_frame_cb()

        completed_run: Optional[DoodleRunRecord] = None
        with self._dsp_lock:
            _new_estimates, last_status = self.drain_raw_queue(update_engine=True)
            cal_ready = list(self._pending_cal_estimates)
            self._pending_cal_estimates = []
            if self._bt_error_active and last_status is not None and last_status.signal_ok:
                last_status = None
            if (
                last_status is None
                and self.engine.state == "playing"
                and self._last_valid_enqueue_mono_s is not None
                and (now - self._last_valid_enqueue_mono_s) > 2.0
            ):
                last_status = ArtifactStatus(
                    signal_ok=False, reason="EEG stream stalled (>2.0 s without valid data)",
                    category="dropout", posterior_ptp_uv=None, accel_mag_g=None, gyro_mag_dps=None,
                    tilt_deg=float(getattr(self.engine, "tilt_deg", 0.0)), tilt_steer=0.0,
                    neutral_calibrated=False, mono_s=now, raw_ptp_uv=None, guard_mode=self.guard.guard_mode,
                )
            if last_status is not None:
                self._last_status = last_status
                if not last_status.signal_ok:
                    self.spectrogram_buf.mark_gap()
            cur_status = self._last_status
            buf_fill = self.tracker.buffer_fill_for_mode(self.engine.channel_mode)
            win_samples = self.tracker.win_samples
            bt_resets = self.tracker.bt_reset_count
            nan_drops = self.tracker.channel_nan_drops
            val1_pct = self._current_val1_pct()

            cal_progress: Optional[float] = None
            cal_rem = 0.0
            cal_detail = ""
            cal_finished_res: Optional[CalibrationResult] = None
            if self.calibrator.active:
                in_hold = self.guard.in_hold
                sig_ok = (cur_status.signal_ok if cur_status is not None else self.engine.signal_ok) and not in_hold
                g_cat = cur_status.category if cur_status is not None else "ok"
                clean_for_cal = (
                    []
                    if in_hold
                    else [e for e in cal_ready if e.is_window_clean_for_mode(self.calibrator.channel_mode)]
                )
                cal_progress, cal_result = self.calibrator.update(
                    now, clean_for_cal, sig_ok, guard_category=("dropout" if in_hold else g_cat)
                )
                cal_rem = max(0.0, self.calibrator.duration_s * (1.0 - cal_progress))
                if cal_result is not None:
                    cal_finished_res = cal_result
                    cal_progress = None
                else:
                    col_n = self.calibrator.collected_count
                    live_med = self.calibrator.live_median_uv2
                    if col_n > 0 and live_med is not None:
                        cal_detail = f"Collected: {col_n} est · Live median: {live_med:.1f} µV² · Buffer: {buf_fill}/{win_samples}"
                    elif bt_resets >= 3:
                        cal_detail = f"BT dropout resets ({bt_resets}x) — disconnect Bluetooth headphones (AirPods) for clean 2.0 s alpha windows"
                    elif buf_fill < win_samples and nan_drops > 0 and bt_resets == 0:
                        cal_detail = f"Channel NaN recovery ({buf_fill}/{win_samples})"
                    elif buf_fill < win_samples:
                        cal_detail = f"Warming up {buf_fill}/{win_samples} (BT resets: {bt_resets})"
                    elif not sig_ok and cur_status is not None and cur_status.reason:
                        cal_detail = f"Signal: {cur_status.reason}"
                    else:
                        cal_detail = f"Stabilizing clean 2.0 s window · Buffer: {buf_fill}/{win_samples}"

            sig_events = []
            if last_status is not None:
                sig_events = self.engine.apply_signal_status(
                    last_status, now, recorded_sample_index=self._latest_rec_sample_idx
                )
                self.tape.record_events(sig_events)

            step_events = self.engine.step(
                dt_clamped, key_steer=self.canvas.key_steer, use_tilt=self.tilt_checkbox.isChecked(),
                mono_s=now, recorded_sample_index=self._latest_rec_sample_idx,
            )
            self.tape.record_events(step_events)
            if any((ev.get("phase") or ev.get("event")) == "AID_TRIAL_COMPLETE" for ev in step_events):
                completed_run = self._handle_completed_aid_trial_locked(now)
            cal_active_empty = self.calibrator.active and self.calibrator.collected_count == 0
            snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_game_state(snap)
            guard_mode_now = self.guard.guard_mode

            frozen_spec = self.spectrogram_buf.frozen_trial
            if frozen_spec is not None and self.engine.state != "playing":
                spec_snap = frozen_spec
            else:
                is_aid = self.engine.trial_mode in VALID_TRIAL_CONDITIONS
                spec_snap = self.spectrogram_buf.compute_live_snapshot(
                    boost_intervals=self.engine.trial_boost_intervals if is_aid else (),
                    elapsed_trial_s=self.engine.trial_elapsed_s if is_aid else None,
                )

        if cal_finished_res is not None:
            self._finish_calibration(cal_finished_res, now)
        if completed_run is not None:
            self.stop_trial_button.setEnabled(False)
            self._refresh_runs_ui()
            self.status_note.setText(
                f"Recorded Run #{completed_run.run_index}: {completed_run.participant_id} · "
                f"{completed_run.display_tag} · {completed_run.distance_m:,.0f} m "
                f"({completed_run.in_zone_pct:.0f}% in ring)"
            )
            self.log_debug_event(
                "AID_TRIAL_COMPLETE",
                f"run_index={completed_run.run_index} participant={completed_run.participant_id} "
                f"button=\"{completed_run.button_label}\" attempt={completed_run.condition_attempt} "
                f"distance_m={completed_run.distance_m:.1f}",
            )
        if last_status is not None:
            for ev in sig_events:
                ev_name = str(ev.get("phase") or ev.get("event") or "")
                if ev_name in ("ARTIFACT_PAUSE", "ARTIFACT_RESUME"):
                    self.log_debug_event(ev_name, f"cat={last_status.category} reason=\"{last_status.reason}\"")
        for ev in step_events:
            if (ev.get("phase") or ev.get("event")) == "GAME_OVER":
                self.log_debug_event("GAME_OVER", str(ev.get("detail", "")))

        if not self._bt_error_active and bt_resets >= 3 and (cal_active_empty or buf_fill < win_samples):
            self.status_note.setText(
                f"BT dropout resets ({bt_resets}x) — disconnect Bluetooth headphones (AirPods) for clean 2.0 s alpha windows"
            )

        self.canvas.set_snapshot(
            snap, calibrating_progress=cal_progress, calibrating_remaining_s=cal_rem,
            calibrating_detail=cal_detail, dt_s=dt_clamped,
        )
        self.spectrogram_widget.set_spectrogram(spec_snap)
        self.alpha_hud.update_state(
            po7_uv2=snap.get("po7_uv2"), oz_uv2=snap.get("oz_uv2"), po8_uv2=snap.get("po8_uv2"),
            baseline_uv2=float(snap["baseline_uv2"]), target_uv2=float(snap["target_uv2"]),
            channel_mode=str(snap["channel_mode"]), alpha_ratio=snap.get("alpha_ratio"),
            boost_u=float(snap["boost_u"]), buffer_fill=buf_fill, win_samples=win_samples,
            signal_ok=bool(snap["signal_ok"]), pause_reason=str(snap["pause_reason"]),
            tilt_deg=float(snap["tilt_deg"]), tilt_steer=float(snap["tilt_steer"]),
            replay_mode=False,
            ac_ptp_uv=cur_status.posterior_ptp_uv if cur_status is not None else None,
            raw_ptp_uv=cur_status.raw_ptp_uv if cur_status is not None else None,
            dropout_resets=bt_resets, val1_pct=val1_pct, guard_mode=guard_mode_now,
        )

        if self._debug_log_active and self._debug_log_path is not None:
            if (not self._telemetry_initial_logged and self._rx_frame_count > 0) or (
                now - self._last_telemetry_log_mono_s >= 1.0
            ):
                self._telemetry_initial_logged = True
                self.write_telemetry_snapshot(now)

    def _on_tick(self) -> None:
        if self._deterministic_render_mode:
            return
        now = time.monotonic()
        dt_s = max(0.0, min(0.05, now - self._last_tick_mono_s))
        self._last_tick_mono_s = now

        if self._replay_mode:
            # Discard queued raw frames without feeding tracker/guard so host .gteg replay never double-feeds
            self._clear_raw_queue()
            if self._host_replay.bound:
                return
            if self._replay_playing and self._archive_timeline is not None:
                dur = float(self._archive_timeline.duration_s)
                if dur > 0.0:
                    self._replay_time_s += dt_s
                    if self._replay_time_s > dur:
                        self._replay_time_s %= dur
                        self.canvas.reset_visual_effects()
                    self._seek_and_sync_replay_ui(self._replay_time_s)
            return

        self.step_simulation(dt_s, mono_s=now)


__all__ = ["DoodleJumpWorkspace"]
