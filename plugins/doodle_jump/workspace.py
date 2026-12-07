"""Complete Doodle Jump Neurofeedback Qt workspace (canvas + alpha HUD + controls + replay)."""

from __future__ import annotations

import bisect
from dataclasses import asdict
from datetime import datetime, timezone
import math
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

if __package__:
    from .archive_timeline import _ArchiveTimeline, _HostReplayBridge, format_debug_telemetry_line
    from .canvas import DoodleJumpCanvas
    from .hud_widgets import (
        PosteriorAlphaHud, REPLAY_BADGE_TEXT, WORKSPACE_DIR, _DockedGlassSurface,
        _plugin_stylesheet, populate_controls_card, populate_replay_bar,
    )
else:
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from archive_timeline import _ArchiveTimeline, _HostReplayBridge, format_debug_telemetry_line  # type: ignore[no-redef]
    from canvas import DoodleJumpCanvas  # type: ignore[no-redef]
    from hud_widgets import (  # type: ignore[no-redef]
        PosteriorAlphaHud, REPLAY_BADGE_TEXT, WORKSPACE_DIR, _DockedGlassSurface,
        _plugin_stylesheet, populate_controls_card, populate_replay_bar,
    )

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget

from eeg_materials import material_palette, material_tokens
from eeg_nf_dsp import (
    CALIBRATION_DURATION_S, DEFAULT_BASELINE_UV2, VALID_GUARD_MODES, AlphaEstimate,
    ArtifactAndTiltGuard, ArtifactStatus, BaselineCalibrator, CalibrationResult, PosteriorAlphaTracker,
)
from eeg_typography import apply_viewer_font, mono_font, ui_font
from gteg_format import GtegSession, read_gteg

if __package__:
    from .engine import VALID_SENSITIVITY_PRESETS, DoodleJumpEngine
    from .protocol_adapter import GuidedProtocolAdapter, annotate_tail_estimates
    from .protocol_core import ProtocolConfig
    from .protocol_analysis import summarize_run
    from .session_tape import GameSessionTape, enrich_gteg_with_game_session
else:
    from engine import VALID_SENSITIVITY_PRESETS, DoodleJumpEngine  # type: ignore[no-redef]
    from protocol_adapter import GuidedProtocolAdapter, annotate_tail_estimates  # type: ignore[no-redef]
    from protocol_core import ProtocolConfig  # type: ignore[no-redef]
    from protocol_analysis import summarize_run  # type: ignore[no-redef]
    from session_tape import GameSessionTape, enrich_gteg_with_game_session  # type: ignore[no-redef]


class _SealedGuidedCapture:
    """One sealed recording, including listener frames delivered after GUI teardown.

    The host flushes its raw listeners before invoking the enricher. This object
    owns only data and a DSP lock. Repeated save attempts reuse the same payload.
    """

    def __init__(self, raw_queue, tracker, guard, lock, tape, snapshot, manifest, identity):
        self.raw_queue = raw_queue
        self.tracker = tracker
        self.guard = guard
        self.lock = lock
        self.tape = tape
        self.snapshot = snapshot
        self.manifest = manifest
        self.identity = identity
        self.frozen = None

    def payload(self):
        with self.lock:
            if self.frozen is None:
                tail = []
                # The host has flushed all recorded frames. A still-connected
                # headset can keep enqueuing unrecorded frames during this save.
                for _ in range(self.raw_queue.qsize()):
                    try:
                        eeg, tel, arrival, rec_idx = self.raw_queue.get_nowait()
                    except queue.Empty:
                        break
                    self.guard.update(eeg, tel, arrival)
                    estimates = self.tracker.push_frame(
                        eeg, tel, arrival, recorded_sample_index=rec_idx,
                        sample_clean=self.guard.last_sample_clean,
                    )
                    for est in estimates:
                        if est.recorded_sample_index is not None:
                            self.tape.record_alpha_estimate(est)
                            tail.append(est)
                if self.snapshot and tail:
                    self.tape.record_protocol_snapshot(
                        annotate_tail_estimates(self.snapshot, tail, time.monotonic()))
                self.frozen = self.tape.end_recording(), self.manifest
            return self.frozen

    def enrich(self, target):
        payload, manifest = self.payload()
        return enrich_gteg_with_game_session(target, dict(payload, expected_recording=self.identity),
                                             game_manifest=manifest)


class DoodleJumpWorkspace(QWidget):
    """Complete Doodle Jump Neurofeedback workspace (canvas + alpha HUD + controls + replay)."""

    def __init__(
        self, *, on_start_record: Optional[Callable[[], None]] = None,
        is_recording_active: Optional[Callable[[], bool]] = None,
        on_toggle_popout: Optional[Callable[[], None]] = None,
        on_first_frame: Optional[Callable[[], None]] = None,
        get_recorded_samples: Optional[Callable[[], int]] = None,
        on_replay_mode_changed: Optional[Callable[[bool], None]] = None,
        guard_mode: str = "dry_cap", sensitivity: str = "balanced",
        frame_size: int = 10, debug_log_path: Optional[Path | str] = None,
        clock: Optional[Callable[[], float]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        self._light: bool = False
        self._applying_light: bool = False
        super().__init__(parent)
        apply_viewer_font(self)
        self.setObjectName("doodleWorkspace")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._on_start_record_cb = on_start_record
        self._is_recording_active_cb = is_recording_active
        self._on_toggle_popout_cb = on_toggle_popout
        self._on_first_frame_cb = on_first_frame
        self._get_recorded_samples_cb = get_recorded_samples
        self._on_replay_mode_changed_cb = on_replay_mode_changed
        self._owner_plugin: Any = next(
            (
                getattr(cb, "__self__", None)
                for cb in (on_replay_mode_changed, on_toggle_popout, on_start_record, on_first_frame, get_recorded_samples)
                if getattr(cb, "__self__", None) is not None
            ),
            None,
        )
        self._is_popped_out: bool = False
        self._standalone_replay_only: bool = False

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
        self._clock = clock or (lambda: time.monotonic())
        self.protocol = GuidedProtocolAdapter(clock=self._clock, apply_alpha=lambda est: self.engine.apply_alpha_estimate(est),
                                              reset_control=lambda: self.engine.reset_transient_control())
        self.guided_mode = False
        self._scene_request_sent = None
        self._prepared_calibration = None
        self._recording_token = None
        self._recording_fingerprint = {}
        self._recording_owned_generation = None
        self._free_play_engine = None
        self._guided_capture_id = None
        self._sealed_capture = None
        self._last_arrival_s = None
        self._seen_queue_drops = 0
        self._free_control_end = None
        self._free_rearm_after = -math.inf
        self._free_signal_blocked = False
        self._free_guard_held = False
        self._guided_attached_s = None
        self._guided_hidden = None
        self._guided_save_status = ""
        self._guided_result_text = ""
        self._recovery_note = ""
        self._last_protocol_snapshot = None
        self._live_recorder_session: bool = False
        self._latest_rec_sample_idx: Optional[int] = None
        self._last_tick_mono_s: float = time.monotonic()
        self._last_status: Optional[ArtifactStatus] = None
        self._pending_cal_estimates: list[AlphaEstimate] = []
        self._rx_frame_count: int = 0
        self._valid_rx_frame_count: int = 0
        self._last_valid_enqueue_mono_s: Optional[float] = None
        self._first_frame_notified: bool = False
        self._bt_error_active: bool = False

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
        self._replay_session: Optional[GtegSession] = None
        self._replay_states: list[dict[str, Any]] = []
        self._replay_index: int = 0
        self._replay_time_s: float = 0.0
        self._deterministic_render_mode: bool = False
        self._archive_timeline: Optional[_ArchiveTimeline] = None
        self._last_seek_t_rel_s: Optional[float] = None
        self._host_replay = _HostReplayBridge()

        self._build_ui()
        self.mode_combo.currentIndexChanged.connect(
            lambda: self.set_guided_mode(self.mode_combo.currentData() == "guided"))
        self.guided_start_button.clicked.connect(lambda: self.start_guided_demo())
        self.guided_continue_button.clicked.connect(self.guided_continue)
        self.guided_pause_button.clicked.connect(self.toggle_pause)
        self.guided_finish_button.clicked.connect(self.guided_finish)
        self.guided_round_button.clicked.connect(self.start_round)
        self.guided_retry_save_button.clicked.connect(self.retry_guided_save)
        self.guided_stop_button.clicked.connect(lambda: self.stop_guided_demo("participant_stop"))
        self.canvas.scenePresented.connect(self._guided_scene_presented)
        self._refresh_guided_controls()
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
    def light(self) -> bool:
        return self._light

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

    def closeEvent(self, event: Any) -> None:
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
        left_col.addWidget(self.canvas, 1)
        left_col.addWidget(populate_replay_bar(self))
        root.addLayout(left_col, 1)

        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(8)
        self.alpha_hud = PosteriorAlphaHud()
        self.alpha_hud.setFixedWidth(284)
        self.alpha_hud.channelModeChanged.connect(self.set_channel_mode)
        right_col.addWidget(self.alpha_hud)
        right_col.addWidget(populate_controls_card(self))
        right_col.addStretch(1)
        root.addLayout(right_col)

    # --- Theme & Appearance ---

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self._applying_light = True
        try:
            tokens = material_tokens(self._light)
            self.setPalette(material_palette(tokens))
            self.setStyleSheet(_plugin_stylesheet(tokens))
            self.canvas.set_light(self._light)
            self.alpha_hud.set_light(self._light)
            self.controls_card.set_light(self._light)
            self.replay_bar.set_light(self._light)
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

    def hideEvent(self, event):
        # A stacked page switch or minimization interrupts a measured scene.
        # A dock/pop-out can hide and reparent the same widget in one Qt turn.
        if (self.protocol.attached and self.protocol.active_span is not None
                and self.protocol.state == "running" and self._guided_hidden is None):
            self._guided_hidden = (self.protocol.generation, self._clock(), self.window())
        super().hideEvent(event)

    def _guided_presentation_interrupted(self):
        p = self.protocol
        hidden = self._guided_hidden
        if hidden is None:
            return False
        self._guided_hidden = None
        generation, when, previous_window = hidden
        if not p.attached or generation != p.generation:
            return False
        if self.isVisible() and not self.window().isMinimized() and self.window() is not previous_window:
            return False
        self.stop_guided_demo("presentation_hidden", now_s=when)
        return True

    def set_popout_state(self, popped_out: bool) -> None:
        self._is_popped_out = bool(popped_out)
        self.popout_button.setText("Dock In Viewer" if self._is_popped_out else "Pop Out")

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
        self._last_arrival_s = self._clock()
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

    def _drain_features(self):
        """DSP only. Preserve the guard decision for each estimate in acquisition order."""
        batch = []
        last_status = None
        with self._dsp_lock:
            while True:
                try:
                    eeg, tel, arrival, rec_idx = self._raw_queue.get_nowait()
                except queue.Empty:
                    break
                if rec_idx is not None:
                    self._latest_rec_sample_idx = rec_idx + len(eeg) - 1
                last_status = self.guard.update(eeg, tel, arrival)
                estimates = self.tracker.push_frame(
                    eeg, tel, arrival, recorded_sample_index=rec_idx,
                    sample_clean=self.guard.last_sample_clean,
                )
                for est in estimates:
                    if not self._live_recorder_session or est.recorded_sample_index is not None:
                        self.tape.record_alpha_estimate(est)
                    batch.append((est, self.guard.in_hold or not last_status.signal_ok))
        return batch, last_status

    def _reset_free_feedback(self, now):
        self.engine.reset_transient_control()
        self._free_control_end = None
        self._free_signal_blocked = True
        self._free_rearm_after = max(self._free_rearm_after, now)

    def _route_free_feedback(self, batch, status):
        now = self._clock()
        policy = self.protocol.config
        if (self._free_control_end is not None and now - self._free_control_end > policy.max_feedback_lag_s
                or self._queue_drops != self._seen_queue_drops):
            self._reset_free_feedback(now)
        self._seen_queue_drops = self._queue_drops
        for est, held in batch:
            end = est.window_end_mono_s
            if self._free_control_end is not None and end <= self._free_control_end:
                continue
            fresh = -policy.timestamp_tolerance_s <= now - end <= policy.max_feedback_lag_s
            clean = est.is_window_clean_for_mode(self.engine.channel_mode)
            if held or not clean or not fresh:
                if not self._free_signal_blocked:
                    self._reset_free_feedback(now)
                continue
            start = end - (self.tracker.win_samples - 1) / self.tracker.sampling_rate
            if not self._free_guard_held and start >= self._free_rearm_after - 1e-9:
                self.engine.apply_alpha_estimate(est)
                self._free_control_end = end
                self._free_signal_blocked = False
        if status is not None:
            held = self.guard.in_hold or not status.signal_ok
            if held != self._free_guard_held:
                self._reset_free_feedback(now)
                self._free_guard_held = held

    def drain_raw_queue(self, *, update_engine: bool = True) -> tuple[list[AlphaEstimate], Optional[ArtifactStatus]]:
        """Legacy Free Play drain. Guided control belongs exclusively to the GUI tick."""
        with self._dsp_lock:
            batch, status = self._drain_features()
            self._pending_cal_estimates = [
                est for est, held in batch if not held and est.is_window_clean_for_mode(self.engine.channel_mode)
            ]
            if update_engine and not self.guided_mode:
                self._route_free_feedback(batch, status)
            return [est for est, _ in batch], status

    # --- Controls & Actions ---

    def set_channel_mode(self, mode: str) -> None:
        if self.protocol.attached:
            return
        if mode in ("oz", "posterior_mean"):
            cal_cancelled = False
            with self._dsp_lock:
                self.tracker.set_channel_mode(mode)
                self.engine.set_channel_mode(mode)
                self.guard.set_channel_mode(mode)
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
        if self.protocol.attached:
            return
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
        if self.protocol.attached:
            return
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
        if self.guided_mode or self._standalone_replay_only or self.calibrator.active:
            return
        if self._replay_mode:
            self.exit_replay_mode()
        self.toggle_calibration()

    def toggle_calibration(self) -> None:
        if self.guided_mode or self._standalone_replay_only:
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
                self.tape.set_calibration(result)
                self.tape.record_event(
                    "CALIBRATION_END", condition="CALIBRATION", mono_s=now,
                    sample_index=self._latest_rec_sample_idx,
                    detail=f"baseline={result.baseline_median_uv2:.2f} target={result.target_uv2:.2f} n={result.n_estimates}",
                )
                clean_n, valid_n = self.calibrator.clean_count, self.calibrator.valid_count
        self.calibrate_button.setText("Calibrate (20 s)")
        if result is not None:
            self.log_debug_event(
                "CALIBRATION_END",
                f"baseline={result.baseline_median_uv2:.2f} target={result.target_uv2:.2f} "
                f"n={result.n_estimates} clean={clean_n} valid={valid_n} "
                f"used_fallback={result.used_fallback} used_all_valid_fallback={result.used_all_valid_fallback}",
            )
            tag = " (fallback)" if result.used_fallback else (f" (n={result.n_estimates} dry-cap valid)" if result.used_all_valid_fallback else f" (n={result.n_estimates})")
            self.status_note.setText(f"Baseline {result.baseline_median_uv2:.1f} µV² · Target {result.target_uv2:.1f} µV²{tag}")

    def start_round(self) -> None:
        if self.guided_mode and not self._replay_mode:
            if (self.protocol.state == "running" and self.protocol.presentation == "game"
                    and self.engine.state == "game_over" and self.protocol.can_restart_round):
                self._start_guided_world("game")
            return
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
            self._bt_error_active = False
            events = self.engine.start_round(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_events(events)
            snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_game_state(snap, force=True)
            r_idx, b_uv2, t_uv2, sens = self.engine.round_index, self.engine.baseline_uv2, self.engine.target_uv2, self.engine.sensitivity
        self.calibrate_button.setText("Calibrate (20 s)")
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self.status_note.setText("Round live! Raise posterior 8–12 Hz alpha for stronger jumps.")
        self.log_debug_event("ROUND_START", f"round={r_idx} baseline={b_uv2:.2f} target={t_uv2:.2f} sensitivity={sens}")

    def start_round_and_record(self) -> None:
        if self.guided_mode or self._standalone_replay_only:
            return
        if self._replay_mode:
            self.exit_replay_mode()
        if self._on_start_record_cb is not None:
            self._on_start_record_cb()
            rec_active = self.tape.recording or (
                bool(self._is_recording_active_cb()) if self._is_recording_active_cb is not None else False
            )
            if not rec_active:
                self.status_note.setText("Recording not started — round cancelled.")
                return
        self.start_round()

    def toggle_pause(self) -> None:
        if self._replay_mode:
            self._toggle_replay_play()
            return
        if self.guided_mode:
            self.protocol.request_pause_or_resume()
            self._refresh_guided_controls()
            return
        now = time.monotonic()
        with self._dsp_lock:
            events = self.engine.toggle_pause(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            self.tape.record_events(events)

    def _handle_popout_clicked(self) -> None:
        if self._on_toggle_popout_cb is not None:
            self._on_toggle_popout_cb()

    # --- Guided Demo (GUI owner) ---

    def set_guided_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.guided_mode or self._replay_mode or self._standalone_replay_only:
            return
        if self.protocol.attached or self.protocol.state == "waiting_for_recording":
            self.stop_guided_demo("mode_change")
        self.protocol.reset()
        self.guided_mode = enabled
        with QSignalBlocker(self.mode_combo):
            self.mode_combo.setCurrentIndex(self.mode_combo.findData("guided" if enabled else "free_play"))
        self.canvas.reset_visual_effects()
        if enabled:
            if self.calibrator.active:
                self.calibrator.cancel()
                self.engine.set_calibrating(False)
            self._free_play_engine = self.engine
            self.engine = DoodleJumpEngine(seed=2026)
            self.canvas.set_presentation("instructions")
        else:
            self.engine = self._free_play_engine
            self.set_channel_mode(self.engine.channel_mode)
            self.canvas.set_presentation("free_play")
        self._scene_request_sent = None
        self._refresh_guided_controls()
        if self.tape.recording:
            mode = "instructions" if enabled else "free_play"
            self.tape.record_game_state(self._presentation_snapshot(mode), force=True)

    def _recorder(self):
        viewer = self._resolve_host_viewer()
        buffer = getattr(viewer, "buffer", None) or getattr(self._owner_plugin, "buffer", None)
        return getattr(buffer, "recorder", None)

    def _host_identity(self):
        recorder = self._recorder()
        if recorder is not None:
            if not recorder.recording:
                return None
            session = getattr(recorder, "_session", None)
            return id(session) if session is not None else self._recording_token
        if self._is_recording_active_cb is not None and not self._is_recording_active_cb():
            return None
        return self._recording_token if self.tape.recording else None

    def start_guided_demo(self, *, attach_existing: Optional[bool] = None) -> bool:
        if (not self.guided_mode or self._replay_mode or self._standalone_replay_only
                or self.protocol.attached or self.protocol.state == "waiting_for_recording"
                or self._sealed_capture is not None or self._bt_error_active):
            return False
        viewer = self._resolve_host_viewer()
        if getattr(getattr(viewer, "buffer", None), "is_replay", False):
            return False
        existing = self._host_identity()
        if existing is not None:
            if attach_existing is None:
                attach_existing = QMessageBox.question(
                    self, "Use current recording?", "Add this guided run to the current recording? "
                    "The recording will continue after the run ends.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                ) == QMessageBox.StandardButton.Yes
            if not attach_existing or existing != self._host_identity():
                return False
        elif self._is_host_recording_busy():
            return False
        config = ProtocolConfig(
            practice_s=float(self.guided_practice_s.value()), game_s=float(self.guided_game_s.value()),
            channel_mode=str(self.guided_channel_combo.currentData()),
        )
        self.set_channel_mode(config.channel_mode)
        self.engine.set_sensitivity("balanced")
        self.engine.leave_guided_world()
        self._prepared_calibration = None
        self._guided_save_status = ""
        self._guided_result_text = ""
        self._scene_request_sent = None
        generation = self.protocol.request_start(config)
        if generation is None:
            return False
        self._refresh_guided_controls()
        if existing is not None:
            self._attach_guided(generation, existing, owned=False)
        else:
            self._recording_owned_generation = generation
            try:
                if self._on_start_record_cb is not None:
                    self._on_start_record_cb()
            finally:
                if self.protocol.state == "waiting_for_recording":
                    self.protocol.cancel_recording_start(generation)
                self._recording_owned_generation = None
        self._sync_guided()
        return self.protocol.attached

    def _attach_guided(self, generation, identity, *, owned):
        recorder = self._recorder()
        source = getattr(getattr(recorder, "_session", None), "metadata", {})
        metadata = {key: source.get(key) for key in ("source_mode", "acquisition_source", "test_signal", "start_mono_s")}
        metadata.update(
            guard_mode=self.guard.guard_mode, sensitivity="balanced", ptp_limit_uv=self.guard.ptp_limit_uv,
            motion_g_limit=self.guard.motion_g_limit, gyro_dps_limit=self.guard.gyro_dps_limit,
            app_version="1.1.0", plugin_version="1.1.0",
        )
        if self.protocol.on_recording_started(
            generation, identity, owned=owned, metadata=metadata,
            recorded_sample=self._current_recorded_samples(),
        ):
            self._guided_capture_id = identity
            self._guided_attached_s = self._clock()
            self._seen_queue_drops = self._queue_drops
            self._terminal_saved_run = None

    def _guided_scene_presented(self, generation: int, request_id: int, acknowledged_s: float):
        if (self._replay_mode or not self.guided_mode or self._guided_presentation_interrupted()
                or not self.canvas.isVisible() or self.window().isMinimized()):
            return
        pending = self.protocol.pending
        if pending is None or not self.protocol.on_scene_presented(generation, request_id, acknowledged_s):
            return
        if pending.presentation in ("practice", "game"):
            self._start_guided_world(pending.presentation)
        elif pending.presentation == "ready":
            self._guided_result_text = self._stage_result()
        self._sync_guided()
        if self.tape.recording and self.protocol.state not in ("complete", "aborted"):
            self.tape.record_game_state(self._presentation_snapshot(self.protocol.presentation), force=True)

    def _start_guided_world(self, mode: str):
        now = self._clock()
        args = dict(mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
        if mode == "practice":
            events = self.engine.start_practice(**args)
        else:
            events = self.engine.start_round(guided=True, **args)
        self._record_guided_events(events, now)
        self.protocol.set_round_score(self.engine.score)
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _record_guided_events(self, events, now):
        self.tape.record_events(events)
        for event in events:
            self.protocol.record_action(event, recorded_sample=self._latest_rec_sample_idx, now_s=now)

    def guided_continue(self):
        if self.protocol.state == "failed":
            self.protocol.request_retry()
        else:
            self.protocol.request_continue()
        self._sync_guided()

    def guided_finish(self):
        self.protocol.finish()
        self._sync_guided()

    def stop_guided_demo(self, reason="participant_stop", *, finish_recording=True, now_s=None):
        if self.protocol.attached or self.protocol.state == "waiting_for_recording":
            self.protocol.stop(reason, now_s=now_s)
            self._sync_guided(finish_recording=finish_recording)

    def _sync_guided(self, *, finish_recording=True):
        p = self.protocol
        if p.calibration is not None and self._prepared_calibration is not p.calibration:
            self.engine.set_baseline(p.calibration.baseline_uv2, p.calibration.target_uv2)
            self.tape.set_calibration(dict(asdict(p.calibration), channel_mode=p.config.channel_mode))
            self._prepared_calibration = p.calibration
        pending = p.pending
        if pending is not None:
            token = (pending.generation, pending.request_id)
            if token != self._scene_request_sent:
                self._scene_request_sent = token
                if pending.presentation in ("practice", "game"):
                    self.canvas.set_snapshot(self.engine.guided_preview(pending.presentation, self._clock()), dt_s=0)
                else:
                    snap = self.engine.snapshot(self._clock(), recorded_sample_index=self._latest_rec_sample_idx)
                    # Avoid painting the preceding stage's instruction on the first result frame.
                    snap["guided_message"] = self._scene_message(pending.presentation)
                    self.canvas.set_snapshot(snap, dt_s=0)
                self.canvas.set_presentation(pending.presentation, *token)
        if p.state in ("complete", "aborted") and getattr(self, "_terminal_saved_run", None) != p.run_id:
            self._terminal_saved_run = p.run_id
            if self._guided_capture_id is not None and self.tape.recording:
                self._last_protocol_snapshot = p.freeze_protocol_snapshot()
                self.tape.record_protocol_snapshot(self._last_protocol_snapshot)
                self._guided_result_text = self._stage_result(self._last_protocol_snapshot)
                self._guided_save_status = "Capture continues." if not p.owned_recording else "Saving recording…"
            self.canvas.set_presentation(p.state)
            self._paint_terminal_guided_state(force_record=True)
            if finish_recording and p.owned_recording and self._guided_capture_id == self._host_identity():
                rec_ctrl = getattr(self._resolve_host_viewer(), "recording", None)
                if rec_ctrl is not None:
                    rec_ctrl.finish(reason="guided_complete" if p.state == "complete" else "guided_stop")
        self._refresh_guided_controls()

    def retry_guided_save(self):
        owner = self._owner_plugin
        if owner is not None and hasattr(owner, "retry_guided_save"):
            owner.retry_guided_save()
            self._refresh_guided_controls()

    def _refresh_guided_controls(self):
        p = self.protocol
        guided = self.guided_mode and not self._replay_mode
        self.free_play_controls.setVisible(not self.guided_mode and not self._replay_mode)
        self.guided_controls.setVisible(guided)
        self.alpha_hud.setVisible(not self.guided_mode)
        self.status_note.setVisible(not guided)
        self.mode_combo.setEnabled(not self._replay_mode and not p.attached and p.state != "waiting_for_recording")
        if not guided:
            return
        can_start = not p.attached and p.state in ("idle", "aborted", "complete") and self._sealed_capture is None
        self.guided_options.setVisible(can_start)
        self.guided_start_button.setVisible(can_start)
        self.guided_continue_button.setVisible(p.state in ("ready", "failed"))
        self.guided_continue_button.setText("Retry calibration" if p.state == "failed" else "Continue")
        feedback = p.presentation in ("practice", "game") and p.state in ("running", "paused")
        self.guided_pause_button.setVisible(feedback)
        self.guided_pause_button.setText("Resume" if p.state == "paused" else "Pause")
        self.guided_finish_button.setVisible(feedback)
        self.guided_finish_button.setText("Finish practice" if p.presentation == "practice" else "Finish session")
        self.guided_round_button.setVisible(feedback and p.presentation == "game" and self.engine.state == "game_over")
        self.guided_round_button.setEnabled(p.state == "running" and self.engine.state == "game_over" and p.can_restart_round)
        self.guided_stop_button.setVisible(p.attached or p.state == "waiting_for_recording")
        owner = self._owner_plugin
        recovery = getattr(owner, "guided_recovery_target", None)
        self.guided_retry_save_button.setVisible(bool(recovery) and not p.attached)
        if recovery:
            self.guided_retry_save_button.setEnabled(not owner.guided_retry_in_progress)
            self.guided_retry_save_button.setToolTip(str(recovery))
        message = self._guided_message()
        if self._recovery_note and not p.attached:
            message += "\n" + self._recovery_note
        if message != self.guided_note.text():
            self.guided_note.setText(message)

    def _stage_result(self, snapshot=None):
        p = self.protocol
        if p.state == "ready" and p.step.stage.value == "calibration":
            cal = p.calibration
            return (f"Calibration passed · {cal.valid_slots}/{cal.expected_slots} clean, timely slots "
                    f"({cal.coverage:.0%}). Baseline {cal.baseline_uv2:.2f} µV² · target {cal.target_uv2:.2f} µV².")
        snapshot = snapshot or p.freeze_protocol_snapshot()
        run = snapshot["protocol_metadata"]["runs"][p.run_id]
        summary = summarize_run(snapshot["protocol_rows"], run)
        if p.state == "ready" and p.step.stage.value == "preflight":
            lines = ["Visual probes · ON − OFF median log power", "Clean coverage shown as OFF / ON."]
            for pair in summary["preflight_pairs"]:
                value = pair["median_log_power_on_minus_off"]
                diff = f"{value:+.2f}" if value is not None else "unavailable"
                coverage = " / ".join(f"{pair[k]:.0%}" if pair[k] is not None else "n/a"
                                      for k in ("off_coverage", "on_coverage"))
                lines.append(f"Pair {pair['cycle']}  {diff}   ({coverage})")
            return "\n".join(lines)
        phases = summary["phases"]
        if p.state == "ready":
            phases = [phase for phase in phases if phase["stage"] == "practice"]
        coverage = []
        for stage in dict.fromkeys(phase["stage"] for phase in phases):
            selected = [phase for phase in phases if phase["stage"] == stage]
            expected = sum(phase["eligible_slots"] for phase in selected)
            valid = sum(phase["clean_slots"] for phase in selected)
            level = f"{valid / expected:.0%}" if expected else "unavailable"
            power = selected[-1]["median_power_uv2"]
            alpha = (f", median {power:.2f} µV²" if len(selected) == 1 and power is not None else "")
            coverage.append(f"{stage.capitalize()}: {level}{alpha}")
        game = summary["game"]
        lines = ["Clean EEG coverage", *coverage]
        if p.state == "complete":
            peak = game["peak_score"]
            lines += [f"Gameplay: {game['round_count']} rounds · peak score {peak if peak is not None else 'unavailable'}"]
        return "\n".join(lines)

    def _scene_message(self, presentation):
        if presentation == "complete":
            return "Recording and session results are shown in the controls."
        if presentation == "aborted":
            return "The partial session is available in the recording controls."
        if presentation == "ready":
            return "Review the stage results, then select Continue."
        if presentation == "retry":
            return "Check headset contact and select Retry calibration."
        return ""

    def _presentation_snapshot(self, mode, now=None):
        # This is the renderer's saved state. Measured phase timing comes only
        # from the matching scene acknowledgement in the immutable ledger.
        snap = self.engine.snapshot(self._clock() if now is None else now,
                                    recorded_sample_index=self._latest_rec_sample_idx)
        snap.update(guided_presentation=mode, guided_message=self._scene_message(mode),
                    guided_run_id=self.protocol.run_id if mode not in ("free_play", "instructions") else None)
        if mode in ("complete", "aborted"):
            snap["guided_summary"] = self._guided_result_text
        return snap

    def _paint_terminal_guided_state(self, *, force_record=False):
        snap = self._presentation_snapshot(self.protocol.state)
        self.canvas.set_snapshot(snap, dt_s=0.)
        if force_record and self.tape.recording:
            self.tape.record_game_state(snap, force=True)

    def _guided_message(self):
        p = self.protocol
        if p.state == "failed":
            return "Calibration needs a retry. Keep eyes open and the headset still. " + str(p.failure_reason)
        if p.state == "ready":
            return self._guided_result_text or "Stage complete. Select Continue when ready."
        if p.state == "complete":
            return ("Session complete. " + self._guided_save_status + " " +
                    self._guided_result_text)
        if p.state == "aborted":
            return f"Session stopped ({p.terminal_reason}). {self._guided_save_status}"
        if p.state in ("idle", "waiting_for_recording"):
            return "Keep your eyes open throughout. Start records raw EEG before calibration."
        if p.state == "paused":
            return "Paused. Recording continues."
        if p.presentation in ("practice", "game"):
            return ("Alpha changes jump boost. " + ("Use ←/→ or A/D to steer. " if p.presentation == "game" else "") +
                    f"{max(0, math.ceil(p.remaining_s() or 0))} s remaining.")
        if p.presentation in ("character_off", "character_on"):
            return f"Pre-flight · pair {p.step.cycle} of 3. Keep looking at the fixation point."
        return "Calibration · keep your eyes open, look at the character and stay still."

    # --- Recording Session Hooks (called by DoodleJumpPlugin) ---

    def on_recording_started(
        self, path: Path | str, start_mono_s: float, *, initial_sample_index: int = 0, late_mount: bool = False
    ) -> None:
        if self.protocol.attached:
            self.stop_guided_demo("recording_replaced", finish_recording=False)
        self._sealed_capture = None
        self._guided_capture_id = None
        self._last_protocol_snapshot = None
        recorder = self._recorder()
        session = getattr(recorder, "_session", None)
        self._recording_token = id(session) if session is not None else object()
        source = getattr(session, "metadata", {})
        self._recording_fingerprint = {key: source[key] for key in ("start_mono_s", "created_utc_iso")
                                       if source.get(key) is not None}
        if not self._recording_fingerprint:
            self._recording_fingerprint = {"start_mono_s": start_mono_s}
        next_sample = max(0, int(initial_sample_index))
        attached_s = self._clock()
        sample_anchor = next_sample - 1 if next_sample else None
        with self._dsp_lock:
            self._live_recorder_session = True
            self._latest_rec_sample_idx = sample_anchor
            self.tape.begin_recording(
                start_mono_s=start_mono_s,
                game_metadata={
                    "channel_mode": self.engine.channel_mode, "guard_mode": self.guard.guard_mode,
                    "sensitivity": self.engine.sensitivity, "baseline_uv2": self.engine.baseline_uv2,
                    "target_uv2": self.engine.target_uv2, "destination": str(path),
                    "tape_attachment_mono_s": attached_s, "unobserved_prefix_samples": next_sample,
                },
            )
            if self.engine.calibration is not None:
                self.tape.set_calibration(self.engine.calibration)
            self.tape.record_event(
                "GAME_RECORD_ATTACH" if late_mount or next_sample else "GAME_RECORD_START",
                condition="GAME", mono_s=attached_s, sample_index=sample_anchor,
                detail=f"channel_mode={self.engine.channel_mode}",
                extra={"next_recorded_sample": next_sample},
            )
            snap = self.engine.snapshot(attached_s, recorded_sample_index=sample_anchor)
            self.tape.record_game_state(snap, force=True)
        if self._recording_owned_generation is not None and self.protocol.state == "waiting_for_recording":
            self._attach_guided(self._recording_owned_generation, self._recording_token, owned=True)
        self.replay_button.setEnabled(False)
        self.log_debug_event("RECORD_START", f"path={path}")

    def seal_guided_capture(self, reason="recording_ended"):
        """GUI-thread lifecycle barrier, invoked before the host launches its save worker."""
        if self._guided_capture_id is None or self._sealed_capture is not None:
            return self._sealed_capture
        self.stop_guided_demo(reason, finish_recording=False)
        with self._dsp_lock:
            now = self._clock()
            mode = self.protocol.presentation if self.guided_mode else "free_play"
            self.tape.record_game_state(self._presentation_snapshot(mode, now), force=True)
            self.tape.record_event("GAME_RECORD_STOP", condition="GAME", mono_s=now,
                                   sample_index=self._latest_rec_sample_idx, detail=str(reason))
            self._sealed_capture = _SealedGuidedCapture(
                self._raw_queue, self.tracker, self.guard, self._dsp_lock, self.tape,
                self._last_protocol_snapshot, self._game_manifest(), self._recording_fingerprint,
            )
        return self._sealed_capture

    def _game_manifest(self):
        manifest = {
            "channel_mode": self.engine.channel_mode, "guard_mode": self.guard.guard_mode,
            "sensitivity": self.engine.sensitivity, "baseline_uv2": self.engine.baseline_uv2,
            "target_uv2": self.engine.target_uv2, "best_score": self.engine.best_score,
            "rounds_played": self.engine.round_index, "dropout_resets": self.tracker.bt_reset_count,
        }
        if self.engine.calibration is not None:
            manifest["calibration"] = self.engine.calibration.to_dict()
        return manifest

    def capture_immutable_save_payload(
        self, *, stop_event_phase: str = "GAME_RECORD_STOP"
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Drain queued frames and capture a pure-Python immutable save payload for `.gteg` enrichment."""
        if self._sealed_capture is not None:
            return self._sealed_capture.payload()
        with self._dsp_lock:
            _, last_st = self.drain_raw_queue(update_engine=False)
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
            game_manifest = self._game_manifest()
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

    def _open_replay_dialog(self) -> None:
        if self._is_host_recording_busy():
            self.status_note.setText("Stop and save the active recording before loading a .gteg replay.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Recorded .gteg Session for Replay",
            str(WORKSPACE_DIR),
            "Unicorn EEG Archive (*.gteg)",
        )
        if not path or self._is_host_recording_busy():
            return
        try:
            self.load_replay_gteg(Path(path))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not load .gteg replay", str(exc))

    def set_deterministic_render_mode(self, enabled: bool) -> None:
        """Enable or disable deterministic offscreen frame-stepping (stops internal QTimers)."""
        flag = bool(enabled)
        self._deterministic_render_mode = flag
        if flag:
            self._tick_timer.stop()
            for surface in (self.alpha_hud, self.controls_card, self.replay_bar):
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
        """Load a `.gteg` session onto the authentic Qt workspace for deterministic frame seeking."""
        if isinstance(session, GtegSession):
            sess = session
            label_name = Path(path).name if path is not None else "session.gteg"
        else:
            p = Path(session)
            sess = read_gteg(p, verify_checksums=True)
            label_name = Path(path).name if path is not None else p.name

        if self.protocol.attached or self.protocol.state == "waiting_for_recording":
            self.stop_guided_demo("replay_entry")
        self.protocol.reset()
        self._scene_request_sent = None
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
            sess, default_channel_mode=def_ch, default_guard_mode=def_g,
            default_sensitivity=def_s, default_snapshot_fn=self.engine.snapshot,
        )
        self._unbind_host_replay()
        self._archive_timeline, self._replay_session, self._replay_states = timeline, sess, timeline.states
        self._replay_mode = True
        self._refresh_guided_controls()
        self._clear_raw_queue()
        self._replay_playing = bool(show_replay_bar) and not self._deterministic_render_mode
        self._replay_index = 0
        self._replay_time_s = 0.0
        self._last_seek_t_rel_s = None

        with QSignalBlocker(self.replay_slider):
            self.replay_slider.setRange(0, max(0, len(timeline.states) - 1))
            self.replay_slider.setValue(0)

        self.canvas.reset_visual_effects()
        self.canvas.set_replay_mode(True, render_mode=not show_replay_bar)
        host_pos: Optional[int] = None
        if show_replay_bar:
            self.replay_bar.show()
            bound, frozen, host_pos = self._host_replay.bind(
                self._resolve_host_viewer(), Path(path) if path is not None else None,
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
        self.start_record_button.setEnabled(live_controls_ok)
        for w in (self.alpha_hud.mode_combo, self.guard_combo, self.sensitivity_combo, self.tilt_checkbox, self.set_neutral_button):
            w.setEnabled(False)
        self._replay_caption = f"{REPLAY_BADGE_TEXT} · {label_name} (source={timeline.source_mode}, {len(timeline.states)} frames)"
        self.status_note.setText(self._replay_caption)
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
        self._seek_and_sync_replay_ui(t_rel)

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
        scene = info.get("protocol_presentation")
        mode = str(scene["presentation"]) if scene else "free_play"
        if getattr(self, "_replay_presentation", None) != mode:
            self.canvas.set_presentation(mode)
            self._replay_presentation = mode
        self.alpha_hud.setVisible(scene is None)
        if mode in ("complete", "aborted"):
            summary = snap.get("guided_summary")
            run = info.get("protocol_run_id") or (scene or {}).get("protocol_run_id")
            if summary:
                self.status_note.setText(f"Replay · {mode}\n{summary}")
            elif run and info.get("protocol_summary"):
                result = info["protocol_summary"]
                self.status_note.setText(f"Replay · {mode} · {result['game']['round_count']} game rounds")
        elif scene is not None:
            self.status_note.setText(f"Replay · {mode.replace('_', ' ')}")
        elif getattr(self, "_replay_caption", None):
            self.status_note.setText(self._replay_caption)
        self.canvas.set_snapshot(
            snap,
            calibrating_progress=info["calibrating_progress"],
            calibrating_remaining_s=float(info["calibrating_remaining_s"]),
            calibrating_detail=str(info["calibrating_detail"]),
            dt_s=dt_s,
        )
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
        )
        return info

    def load_replay_gteg(self, gteg_path: Path | str) -> GtegSession:
        """Load a SHA-256-verified `.gteg` archive for playback with unmistakable REPLAY badge."""
        if self._is_host_recording_busy():
            raise RuntimeError("Cannot load .gteg replay while a recording is active or saving.")
        p = Path(gteg_path)
        session = read_gteg(p, verify_checksums=True)
        return self.load_archive_for_render(session, path=p, show_replay_bar=True)

    def exit_replay_mode(self) -> None:
        if self._exiting_replay:
            return
        self._exiting_replay = True
        try:
            self._unbind_host_replay()
            self._replay_mode = self._replay_playing = False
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

            for combo, val in ((self.alpha_hud.mode_combo, live_ch), (self.guard_combo, live_g), (self.sensitivity_combo, live_s)):
                idx_c = combo.findData(val)
                if idx_c >= 0 and combo.currentIndex() != idx_c:
                    with QSignalBlocker(combo):
                        combo.setCurrentIndex(idx_c)

            self.canvas.reset_visual_effects()
            self.canvas.set_replay_mode(False, render_mode=False)
            self._replay_presentation = None
            self.canvas.set_presentation("instructions" if self.guided_mode else "free_play")
            self._refresh_guided_controls()
            self.replay_bar.hide()
            if not self._standalone_replay_only:
                for w in (
                    self.calibrate_button, self.start_button, self.start_record_button,
                    self.alpha_hud.mode_combo, self.guard_combo, self.sensitivity_combo,
                    self.tilt_checkbox, self.set_neutral_button,
                ):
                    w.setEnabled(True)
            self.canvas.set_snapshot(snap, calibrating_progress=None, dt_s=0.0)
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
        if self._archive_timeline is not None:
            st = self._replay_states[self._replay_index]
            t_mono = float(st.get("mono_s", self._archive_timeline.start_mono_s))
            self._replay_time_s = max(0.0, t_mono - self._archive_timeline.start_mono_s)
        self._render_replay_frame(self._replay_index)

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
            )
        self.replay_pos_label.setText(f"{idx_clamped + 1} / {len(self._replay_states)}")

    def _tick_guided(self, dt_s):
        p = self.protocol
        if self._guided_presentation_interrupted():
            return
        if p.state == "running" and (not self.canvas.isVisible() or self.window().isMinimized()):
            self.stop_guided_demo("presentation_hidden")
            return
        identity = self._host_identity()
        if p.attached and identity != self._guided_capture_id:
            self.seal_guided_capture("recording_ended_or_replaced")
            return
        if self._queue_drops != self._seen_queue_drops:
            if p.attached:
                p.on_gap("listener_queue_overflow", self._clock())
            self._seen_queue_drops = self._queue_drops
        with self._dsp_lock:
            batch, status = self._drain_features()
        if status is not None:
            self._last_status = status
        now = self._clock()
        if p.attached:
            # The last sub-hop can trip the guard without generating an estimate.
            # Live calibration/reward must also respect the guard at GUI consumption.
            held_now = self.guard.in_hold or bool(self._last_status and not self._last_status.signal_ok)
            for est, held in batch:
                p.consume_estimate(est, self._clock(), guard_hold=held or held_now)
            # An interval of dirty measurements may continue indefinitely. A
            # transport stall means frames have stopped arriving altogether.
            arrival = max(self._guided_attached_s, self._last_arrival_s or self._guided_attached_s)
            if now - arrival > 2.0:
                plugin = self._owner_plugin
                if callable(getattr(plugin, "on_connection_failed", None)):
                    plugin.on_connection_failed("EEG stream stalled (>2 s without frames)")
                else:
                    self.stop_guided_demo("transport_stall")
                return
            p.tick(now, recording_identity=identity, guard_hold=held_now)
            self._sync_guided()
        if self._sealed_capture is not None:
            return
        now = self._clock()
        if p.state in ("complete", "aborted"):
            self._paint_terminal_guided_state()
            return
        if p.physics_allowed:
            events = self.engine.step(
                dt_s, key_steer=self.canvas.key_steer if p.presentation == "game" else 0.0,
                use_tilt=False, mono_s=now, recorded_sample_index=self._latest_rec_sample_idx)
            self._record_guided_events(events, now)
            p.set_round_score(self.engine.score)
        if p.pending is not None and p.pending.presentation in ("practice", "game"):
            # Keep the requested first frame intact until the canvas paints it.
            return
        snapshot = self._presentation_snapshot(p.presentation, now)
        snapshot.update(guided_remaining_s=p.remaining_s(now),
                        guided_hold=p.attached and not p.physics_allowed, guided_paused=p.state == "paused")
        if self.tape.recording:
            self.tape.record_game_state(snapshot)
        self.canvas.set_snapshot(snapshot, dt_s=dt_s)

    # --- 60 Hz UI Tick ---

    def _on_tick(self) -> None:
        if self._deterministic_render_mode:
            return
        owner = self._owner_plugin
        if owner is not None and getattr(owner, "guided_retry_in_progress", False):
            owner.poll_guided_retry()
        now = self._clock()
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

        rec_busy = self._is_host_recording_busy()
        if self.replay_button.isEnabled() == rec_busy:
            self.replay_button.setEnabled(not rec_busy)

        if not self._first_frame_notified and self._valid_rx_frame_count > 0:
            self._first_frame_notified = True
            if self._on_first_frame_cb is not None:
                self._on_first_frame_cb()

        if self._sealed_capture is not None:
            return
        if self.guided_mode:
            self._tick_guided(dt_s)
            return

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

            step_events = [] if self._free_signal_blocked else self.engine.step(
                dt_s, key_steer=self.canvas.key_steer, use_tilt=self.tilt_checkbox.isChecked(),
                mono_s=now, recorded_sample_index=self._latest_rec_sample_idx,
            )
            self.tape.record_events(step_events)
            cal_active_empty = self.calibrator.active and self.calibrator.collected_count == 0
            snap = self.engine.snapshot(now, recorded_sample_index=self._latest_rec_sample_idx)
            if self._free_signal_blocked and snap["state"] == "playing":
                snap.update(state="artifact_pause", signal_ok=False, pause_reason="Waiting for a fresh clean EEG window")
            self.tape.record_game_state(snap)
            guard_mode_now = self.guard.guard_mode

        if cal_finished_res is not None:
            self._finish_calibration(cal_finished_res, now)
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
            calibrating_detail=cal_detail, dt_s=dt_s,
        )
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


__all__ = ["DoodleJumpWorkspace"]
