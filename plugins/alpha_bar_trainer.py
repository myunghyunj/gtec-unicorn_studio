#!/usr/bin/env python3
"""Alpha Calm Trainer — Reference Unicorn Viewer Plugin Built on `eeg_plugin_sdk`.

Demonstrates how a complete real-time posterior 8–12 Hz alpha neurofeedback
protocol (smooth calm-ring + 4s/6s breath pacer, PO7/Oz/PO8 bars, 10 s quick
baseline calibration, calm streak timer, Light/Dark theme parity, disconnect /
replay safety, and `.gteg` post-save manifest enrichment) can be written cleanly
in a single self-contained module on top of `eeg_plugin_sdk` and `eeg_nf_dsp`.
"""

from __future__ import annotations

from collections import deque
import copy
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional
import weakref

from PySide6.QtCore import QEvent, QRectF, Qt
from PySide6.QtGui import QAction, QColor, QFont, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eeg_materials import material_palette, material_tokens
from eeg_nf_dsp import (
    DEFAULT_BASELINE_UV2,
    POSTERIOR_LABELS,
    ArtifactAndTiltGuard,
    BaselineCalibrator,
    CalibrationResult,
    PosteriorAlphaTracker,
)
from eeg_plugin_sdk import (
    BaseViewerPlugin,
    PluginContext,
    enrich_gteg_manifest_key,
)
from eeg_typography import apply_viewer_font, mono_font, ui_font

PLUGIN_MANIFEST = {
    "id": "alpha_calm_trainer",
    "name": "Alpha Calm Trainer",
    "menu_title": "Open Alpha Calm Trainer",
    "segment_label": "Calm",
    "shortcut": "Ctrl+4",
    "order": 20,
    "version": "1.0.0",
    "description": "Real-time posterior 8–12 Hz alpha calm meter & breath pacer built on eeg_plugin_sdk.",
}

_CH_HEX = {"PO7": "#0077B6", "Oz": "#D97706", "PO8": "#D62828"}
_STREAM_STALL_TIMEOUT_S = 2.0
DEFAULT_TARGET_UV2: float = DEFAULT_BASELINE_UV2 * 1.25


def _make_calm_unmount_enricher(
    rec_ctrl: Any,
    summary: dict[str, Any],
) -> Callable[[Optional[Path]], Optional[Path]]:
    """Create a thread-safe pure-Python one-shot enricher surviving unmount & save retries."""
    payload_copy = copy.deepcopy(summary)
    rc_ref = weakref.ref(rec_ctrl) if rec_ctrl is not None else None
    lock = threading.Lock()
    done = [False]

    def _cleanup() -> None:
        rc = rc_ref() if rc_ref is not None else None
        if rc is None:
            return
        unreg = getattr(rc, "unregister_post_save_enricher", None)
        if callable(unreg):
            try:
                unreg(_run_once)
            except Exception:
                pass
        if hasattr(rc, "recordingStarted"):
            try:
                rc.recordingStarted.disconnect(_cancel)
            except Exception:
                pass
        if hasattr(rc, "settled"):
            try:
                rc.settled.disconnect(_on_settled)
            except Exception:
                pass

    def _cancel(*_a: Any) -> None:
        with lock:
            done[0] = True
        _cleanup()

    def _on_settled(ok: bool) -> None:
        rc = rc_ref() if rc_ref is not None else None
        rec = getattr(rc, "recorder", None) if rc is not None else None
        still_pending = bool(rec is not None and getattr(rec, "pending", False))
        if bool(ok) or not still_pending:
            _cancel()

    def _run_once(saved_path: Optional[Path]) -> Optional[Path]:
        with lock:
            if done[0]:
                return saved_path
            done[0] = True
        _cleanup()
        if saved_path is None or not Path(saved_path).is_file():
            return saved_path
        return enrich_gteg_manifest_key(Path(saved_path), "alpha_calm_trainer", payload_copy)

    if rec_ctrl is not None and callable(getattr(rec_ctrl, "register_post_save_enricher", None)):
        rec_ctrl.register_post_save_enricher(_run_once)
        if hasattr(rec_ctrl, "recordingStarted"):
            try:
                rec_ctrl.recordingStarted.connect(_cancel)
            except Exception:
                pass
        if hasattr(rec_ctrl, "settled"):
            try:
                rec_ctrl.settled.connect(_on_settled)
            except Exception:
                pass
    return _run_once


class _CalmRingWidget(QWidget):
    """Smooth concentric posterior-alpha calm ring & 0.1 Hz (4s inhale / 6s exhale) breath pacer."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 260)
        self._light = False
        self._calm_level = 0.0
        self._breath_phase = 0.0
        self._streak_s = 0.0
        self._signal_ok = True
        self._replay = False
        self._status_text = "Breathe slowly · 4 s in · 6 s out"

    def set_state(
        self,
        *,
        calm_level: float,
        breath_phase: float,
        streak_s: float,
        signal_ok: bool,
        replay: bool,
        status_text: str,
    ) -> None:
        self._calm_level = max(0.0, min(1.0, float(calm_level))) if math.isfinite(float(calm_level)) else 0.0
        self._breath_phase = (float(breath_phase) % 1.0) if math.isfinite(float(breath_phase)) else 0.0
        self._streak_s = max(0.0, float(streak_s)) if math.isfinite(float(streak_s)) else 0.0
        self._signal_ok = bool(signal_ok)
        self._replay = bool(replay)
        self._status_text = str(status_text)
        self.update()

    def set_light(self, light: bool) -> None:
        self._light = bool(light)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = float(self.width()), float(self.height())
            cx, cy = w * 0.5, h * 0.48
            max_r = max(48.0, min(w, h) * 0.36)

            if self._breath_phase < 0.4:
                breath_u = 0.5 * (1.0 - math.cos(math.pi * (self._breath_phase / 0.4)))
                cue = "Inhale gently"
            else:
                breath_u = 0.5 * (1.0 + math.cos(math.pi * ((self._breath_phase - 0.4) / 0.6)))
                cue = "Exhale slowly"

            track_col = QColor(15, 23, 42, 32) if self._light else QColor(248, 250, 252, 28)
            ring_col = (
                QColor("#DC2626")
                if not self._signal_ok
                else (QColor("#10B981") if self._calm_level >= 0.5 else QColor("#0A84FF"))
            )

            arc_rect = QRectF(cx - max_r, cy - max_r, max_r * 2.0, max_r * 2.0)
            p.setPen(QPen(track_col, 10.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(arc_rect)

            span_deg = int(round(-360.0 * 16.0 * self._calm_level))
            if span_deg != 0:
                p.setPen(QPen(ring_col, 10.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawArc(arc_rect, 90 * 16, span_deg)

            inner_r = max_r * (0.44 + 0.30 * breath_u)
            fill = QColor(ring_col)
            fill.setAlpha(46 if self._light else 64)
            p.setPen(QPen(ring_col, 2.0))
            p.setBrush(fill)
            p.drawEllipse(QRectF(cx - inner_r, cy - inner_r, inner_r * 2.0, inner_r * 2.0))

            ink = QColor("#0F172A") if self._light else QColor("#F8FAFC")
            sub_ink = QColor("#475569") if self._light else QColor("#94A3B8")
            p.setPen(ink)
            p.setFont(mono_font(22, QFont.Weight.Bold))
            pct_txt = "HOLD" if not self._signal_ok else f"{int(round(self._calm_level * 100.0))}%"
            p.drawText(QRectF(cx - 80.0, cy - 22.0, 160.0, 28.0), Qt.AlignmentFlag.AlignCenter, pct_txt)

            p.setPen(sub_ink)
            p.setFont(ui_font(12, QFont.Weight.Medium))
            tag = f"REPLAY · {cue}" if self._replay else cue
            p.drawText(QRectF(cx - 95.0, cy + 6.0, 190.0, 20.0), Qt.AlignmentFlag.AlignCenter, tag)

            p.setFont(mono_font(11))
            foot = f"Calm streak: {self._streak_s:.1f} s  ·  {self._status_text}"
            p.drawText(QRectF(12.0, h - 28.0, w - 24.0, 22.0), Qt.AlignmentFlag.AlignCenter, foot)
        finally:
            p.end()


class AlphaCalmWorkspace(QWidget):
    """Main workspace widget for `AlphaCalmTrainerPlugin`."""

    def __init__(
        self,
        *,
        on_calibrate: Any,
        on_reset: Any,
        on_mode_change: Any,
        on_exit_replay: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._on_exit_replay = on_exit_replay
        apply_viewer_font(self)
        self.setObjectName("alphaCalmWorkspace")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(14)

        self.ring = _CalmRingWidget(self)
        root.addWidget(self.ring, 1)

        card = QFrame(self)
        card.setObjectName("calmSideCard")
        card.setFixedWidth(286)
        side = QVBoxLayout(card)
        side.setContentsMargins(14, 12, 14, 12)
        side.setSpacing(8)

        hdr = QHBoxLayout()
        title = QLabel("Alpha Calm Trainer")
        title.setFont(ui_font(14, QFont.Weight.DemiBold))
        hdr.addWidget(title)
        hdr.addStretch(1)
        self.badge = QLabel("WARMUP")
        self.badge.setFont(mono_font(10, QFont.Weight.Bold))
        hdr.addWidget(self.badge)
        side.addLayout(hdr)

        self.bars: dict[str, tuple[QProgressBar, QLabel]] = {}
        for ch in POSTERIOR_LABELS:
            row = QHBoxLayout()
            lbl = QLabel(ch)
            lbl.setFixedWidth(32)
            lbl.setFont(mono_font(11, QFont.Weight.DemiBold))
            lbl.setStyleSheet(f"color: {_CH_HEX[ch]};")
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            bar.setStyleSheet(
                f"QProgressBar {{ border: none; border-radius: 4px; background: rgba(128,128,128,0.18); }}"
                f"QProgressBar::chunk {{ border-radius: 4px; background: {_CH_HEX[ch]}; }}"
            )
            val = QLabel("— µV²")
            val.setFixedWidth(68)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val.setFont(mono_font(11))
            row.addWidget(lbl)
            row.addWidget(bar, 1)
            row.addWidget(val)
            side.addLayout(row)
            self.bars[ch] = (bar, val)

        self.mode_combo = QComboBox()
        self.mode_combo.setFont(ui_font(12))
        self.mode_combo.addItem("Target: Oz (8–12 Hz)", "oz")
        self.mode_combo.addItem("Target: Posterior Mean", "posterior_mean")
        self.mode_combo.currentIndexChanged.connect(
            lambda _i: on_mode_change(str(self.mode_combo.currentData()))
        )
        side.addWidget(self.mode_combo)

        self.cal_button = QPushButton("Quick Baseline (10 s)")
        self.cal_button.setFont(ui_font(12, QFont.Weight.Medium))
        self.cal_button.clicked.connect(on_calibrate)
        side.addWidget(self.cal_button)

        self.reset_button = QPushButton("Reset Calm Streak")
        self.reset_button.setFont(ui_font(12))
        self.reset_button.clicked.connect(on_reset)
        side.addWidget(self.reset_button)

        self.metrics_label = QLabel("Baseline: 15.0 µV²  ·  Best streak: 0.0 s")
        self.metrics_label.setFont(mono_font(11))
        self.metrics_label.setWordWrap(True)
        side.addWidget(self.metrics_label)
        side.addStretch(1)

        for ctrl in (self.mode_combo, self.cal_button, self.reset_button):
            ctrl.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            ctrl.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
            ctrl.installEventFilter(self)

        root.addWidget(card)
        self.set_light(False)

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

    def exit_replay_mode(self) -> None:
        if callable(self._on_exit_replay):
            self._on_exit_replay()

    def set_light(self, light: bool) -> None:
        t = material_tokens(bool(light))
        self.setPalette(material_palette(t))
        self.ring.set_light(bool(light))
        self.setStyleSheet(
            f"#alphaCalmWorkspace {{ background: {t['canvas']}; color: {t['label']}; }}"
            f"#calmSideCard {{ background: {t['panel']}; border: 1px solid {t['hairline']}; border-radius: 14px; }}"
            f"#calmSideCard QLabel {{ color: {t['label']}; }}"
            f"#calmSideCard QPushButton, #calmSideCard QComboBox {{"
            f" background: {t['button']}; color: {t['label']}; border: 1px solid {t['hairline']};"
            f" border-radius: 8px; padding: 5px 10px; }}"
            f"#calmSideCard QPushButton:hover, #calmSideCard QComboBox:hover {{ background: {t['buttonHover']}; }}"
            f"#calmSideCard QPushButton:pressed {{ background: {t['buttonPressed']}; }}"
            f"#calmSideCard QPushButton:focus, #calmSideCard QComboBox:focus {{"
            f" border: 2px solid {t['accent']}; padding: 4px 9px; }}"
            f"#calmSideCard QPushButton:disabled, #calmSideCard QComboBox:disabled {{"
            f" color: {t['tertiary']}; }}"
            f"#calmSideCard QComboBox QAbstractItemView {{"
            f" background: {t['elevated']}; color: {t['label']};"
            f" selection-background-color: {t['accent']}; selection-color: {t['primaryInk']}; }}"
        )


class AlphaCalmTrainerPlugin(BaseViewerPlugin):
    """Second built-in viewer plugin proving clean multi-plugin SDK extensibility."""

    plugin_id: str = "alpha_calm_trainer"
    name: str = "Alpha Calm Trainer"
    segment_label: str = "Calm"
    shortcut: str = "Ctrl+4"

    def __init__(self, *, channel_mode: str = "oz", frame_size: int = 10) -> None:
        super().__init__()
        self._channel_mode = channel_mode if channel_mode in ("oz", "posterior_mean") else "oz"
        eff_frame = int(frame_size) if not isinstance(frame_size, bool) else 10
        self._frame_size = max(1, eff_frame)
        self.tracker = PosteriorAlphaTracker(channel_mode=self._channel_mode)
        self.guard = ArtifactAndTiltGuard(guard_mode="dry_cap", channel_mode=self._channel_mode)
        self.calibrator = BaselineCalibrator(duration_s=10.0, exclude_s=1.5)
        self._raw_sub: Any = None
        self._tagged_frames: deque[tuple[Any, Any, float, Optional[int], Optional[int]]] = deque(
            maxlen=max(512, int(math.ceil(20.0 * 250.0 / self._frame_size)))
        )
        self._tagged_lock = threading.Lock()
        self._source_generation: Optional[int] = None
        self._baseline_uv2: float = DEFAULT_BASELINE_UV2
        self._target_uv2: float = DEFAULT_TARGET_UV2
        self._last_calibration: Optional[CalibrationResult] = None
        self._mode_baselines: dict[str, tuple[float, float, Optional[CalibrationResult]]] = {
            self._channel_mode: (self._baseline_uv2, self._target_uv2, None),
        }
        self._pre_replay_calibration: Optional[
            tuple[float, float, Optional[CalibrationResult], dict[str, tuple[float, float, Optional[CalibrationResult]]]]
        ] = None
        self._calibrated_in_replay: bool = False
        self._calm_ema: float = 0.0
        self._streak_s: float = 0.0
        self._best_streak_s: float = 0.0
        self._ratio_sum: float = 0.0
        self._ratio_count: int = 0
        # Per-recording-session isolated metrics (reset on every recording start)
        self._rec_session_active: bool = False
        self._rec_session_id: Optional[int] = None
        self._rec_alpha_count: int = 0
        self._rec_ratio_sum: float = 0.0
        self._rec_ratio_count: int = 0
        self._rec_calm_ema: float = 0.0
        self._rec_streak_s: float = 0.0
        self._rec_best_streak_s: float = 0.0
        self._rec_dropout_base: int = 0
        self._unmount_summary_snapshot: Optional[dict[str, Any]] = None
        self._unmount_enrich_runner: Optional[Callable[[Optional[Path]], Optional[Path]]] = None
        self._last_enriched_worker_id: Optional[int] = None
        self._signal_ok: bool = True
        self._hold_reason: str = "Warming up (0/500)…"
        self._last_frame_mono_s: Optional[float] = None
        self._last_tick_s: float = time.monotonic()
        self._breath_t0: float = time.monotonic()
        self._cal_action: Optional[QAction] = None
        self._reset_action: Optional[QAction] = None
        self._dsp_lock = threading.Lock()

    def create_widget(self, ctx: PluginContext) -> QWidget:
        ws = AlphaCalmWorkspace(
            on_calibrate=self.toggle_quick_baseline,
            on_reset=self.reset_streak,
            on_mode_change=self.set_channel_mode,
            on_exit_replay=self.exit_replay_mode,
        )
        idx = ws.mode_combo.findData(self._channel_mode)
        if idx >= 0:
            ws.mode_combo.setCurrentIndex(idx)
        return ws

    def _on_raw_frame_tagged(
        self, eeg: Any, tel: Any, arrived: float, rec_idx: Optional[int]
    ) -> None:
        gen = getattr(self.buffer, "source_generation", None) if self.buffer is not None else None
        with self._tagged_lock:
            self._tagged_frames.append((eeg, tel, arrived, rec_idx, gen))

    def _clear_input_queues(self) -> None:
        with self._tagged_lock:
            self._tagged_frames.clear()
        if self._raw_sub is not None:
            clear_fn = getattr(self._raw_sub, "clear", None)
            if callable(clear_fn):
                clear_fn()
            elif callable(getattr(self._raw_sub, "drain", None)):
                self._raw_sub.drain()

    def _begin_recording_session_locked(self, *, session_id: Optional[int] = None) -> None:
        if session_id is not None and self._rec_session_active and self._rec_session_id == session_id:
            return
        self._rec_session_active = True
        self._rec_session_id = session_id
        self._rec_alpha_count = 0
        self._rec_ratio_sum = 0.0
        self._rec_ratio_count = 0
        self._rec_calm_ema = 0.0
        self._rec_streak_s = 0.0
        self._rec_best_streak_s = 0.0
        self._rec_dropout_base = self.tracker.bt_reset_count
        self._ratio_sum = 0.0
        self._ratio_count = 0
        self._unmount_summary_snapshot = None
        self._unmount_enrich_runner = None
        self._last_enriched_worker_id = None

    def _build_summary_locked(self) -> dict[str, Any]:
        if self._rec_session_active:
            mean_ratio = (
                round(self._rec_ratio_sum / self._rec_ratio_count, 4)
                if self._rec_ratio_count > 0
                else None
            )
            alpha_n = int(self._rec_alpha_count)
            best_streak = round(self._rec_best_streak_s, 3)
            drop_resets = max(0, int(self.tracker.bt_reset_count - self._rec_dropout_base))
        else:
            mean_ratio = (
                round(self._ratio_sum / self._ratio_count, 4)
                if self._ratio_count > 0
                else None
            )
            alpha_n = int(self.tracker.estimate_count)
            best_streak = round(self._best_streak_s, 3)
            drop_resets = int(self.tracker.bt_reset_count)
        return {
            "plugin_id": self.plugin_id,
            "version": PLUGIN_MANIFEST["version"],
            "channel_mode": self._channel_mode,
            "baseline_uv2": round(self._baseline_uv2, 4),
            "target_uv2": round(self._target_uv2, 4),
            "alpha_10hz_count": alpha_n,
            "mean_alpha_ratio": mean_ratio,
            "best_calm_streak_s": best_streak,
            "dropout_resets": drop_resets,
            "calibration": (
                self._last_calibration.to_dict()
                if self._last_calibration is not None
                else None
            ),
        }

    def on_mount(self, ctx: PluginContext) -> None:
        self._last_tick_s = time.monotonic()
        self._last_frame_mono_s = None
        self._source_generation = getattr(self.buffer, "source_generation", None)
        self._unmount_summary_snapshot = None
        self._unmount_enrich_runner = None
        self._last_enriched_worker_id = None
        self._raw_sub = self.subscribe_raw_stream(
            frame_size=self._frame_size, on_frame=self._on_raw_frame_tagged
        )
        self.subscribe_recording_enricher(
            self._enrich_gteg_on_save,
            on_started=self._on_recording_started,
        )
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        if recorder is not None and bool(getattr(recorder, "recording", False)):
            sess = getattr(recorder, "_session", None)
            with self._dsp_lock:
                self._begin_recording_session_locked(session_id=(id(sess) if sess is not None else None))
        self.create_timer(33, self._on_tick, start=True)

    def on_unmount(self) -> None:
        rec_ctrl = getattr(self.viewer, "recording", None) if self.viewer is not None else None
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        save_inflight = bool(rec_ctrl is not None and getattr(rec_ctrl, "worker", None) is not None)
        rec_pending = bool(
            recorder is not None
            and (getattr(recorder, "recording", False) or getattr(recorder, "pending", False))
        )
        if (save_inflight or rec_pending) and self.buffer is not None:
            flush_fn = getattr(self.buffer, "flush_raw_listeners", None)
            if callable(flush_fn):
                try:
                    flush_fn(timeout=2.0)
                except TypeError:
                    try:
                        flush_fn()
                    except Exception:
                        pass
                except Exception:
                    pass
        cur_worker = getattr(rec_ctrl, "worker", None) if rec_ctrl is not None else None
        with self._dsp_lock:
            self._drain_frames_locked(time.monotonic())
            already_enriched = bool(
                cur_worker is not None and self._last_enriched_worker_id == id(cur_worker)
            )
            if (save_inflight or rec_pending) and not already_enriched:
                snap_summary = copy.deepcopy(self._build_summary_locked())
                self._rec_session_active = False
                self._rec_session_id = None
                runner = _make_calm_unmount_enricher(rec_ctrl, snap_summary)
                if save_inflight:
                    self._unmount_enrich_runner = runner
            if self.calibrator.active:
                self.calibrator.cancel()
            self._pre_replay_calibration = None
            self._calibrated_in_replay = False
        self._clear_input_queues()
        self._raw_sub = None
        for act in (self._cal_action, self._reset_action):
            if act is not None:
                try:
                    act.deleteLater()
                except Exception:
                    pass
        self._cal_action = None
        self._reset_action = None

    def _on_recording_started(self, _path: Path, _t0: float) -> None:
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        sess = getattr(recorder, "_session", None) if recorder is not None else None
        with self._dsp_lock:
            self._begin_recording_session_locked(session_id=(id(sess) if sess is not None else None))

    def plugin_menu_actions(self, window: Any) -> list[QAction]:
        for old_act in (self._cal_action, self._reset_action):
            if old_act is not None:
                try:
                    old_act.deleteLater()
                except Exception:
                    pass
        cal_act = QAction("Quick Baseline (10 s)", window)
        cal_act.triggered.connect(lambda _c=False: self.toggle_quick_baseline())
        rst_act = QAction("Reset Calm Streak", window)
        rst_act.triggered.connect(lambda _c=False: self.reset_streak())
        self._cal_action = cal_act
        self._reset_action = rst_act
        return [cal_act, rst_act]

    def set_channel_mode(self, mode: str) -> None:
        if mode in ("oz", "posterior_mean"):
            cal_cancelled = False
            with self._dsp_lock:
                if mode == self._channel_mode:
                    return
                self._mode_baselines[self._channel_mode] = (
                    self._baseline_uv2,
                    self._target_uv2,
                    self._last_calibration,
                )
                self._channel_mode = mode
                self.guard.set_channel_mode(mode)
                self.tracker.set_channel_mode(mode)
                if self.calibrator.active and self.calibrator.channel_mode != mode:
                    self.calibrator.cancel()
                    cal_cancelled = True
                stored = self._mode_baselines.get(mode)
                if stored is not None:
                    self._baseline_uv2, self._target_uv2, self._last_calibration = stored
                else:
                    self._baseline_uv2 = DEFAULT_BASELINE_UV2
                    self._target_uv2 = DEFAULT_TARGET_UV2
                    self._last_calibration = None
                self._calm_ema = 0.0
            if cal_cancelled:
                ws = self.widget
                if isinstance(ws, AlphaCalmWorkspace):
                    ws.cal_button.setText("Quick Baseline (10 s)")

    def reset_streak(self) -> None:
        with self._dsp_lock:
            self._streak_s = 0.0
            self._best_streak_s = 0.0

    def toggle_quick_baseline(self) -> None:
        now = time.monotonic()
        with self._dsp_lock:
            self._drain_frames_locked(now)
            if self.calibrator.active:
                end_t = max(now, self.tracker.latest_sample_mono_s or now)
                res = self.calibrator.finish_early(end_t)
                if res is not None:
                    self._apply_calibration_locked(res)
            else:
                start_t = max(now, self.tracker.latest_sample_mono_s or now)
                self.calibrator.start(start_t, channel_mode=self._channel_mode)
            cal_active = self.calibrator.active
        ws = self.widget
        if isinstance(ws, AlphaCalmWorkspace):
            ws.cal_button.setText("Finish Baseline" if cal_active else "Quick Baseline (10 s)")

    def _apply_calibration_locked(self, res: CalibrationResult) -> None:
        in_replay = bool(
            getattr(self.viewer, "replay_mode", False)
            or getattr(self.buffer, "is_replay", False)
        )
        if in_replay:
            if self._pre_replay_calibration is None:
                saved_modes = dict(self._mode_baselines)
                saved_modes[self._channel_mode] = (
                    self._baseline_uv2,
                    self._target_uv2,
                    self._last_calibration,
                )
                self._pre_replay_calibration = (
                    self._baseline_uv2,
                    self._target_uv2,
                    self._last_calibration,
                    saved_modes,
                )
            self._calibrated_in_replay = True
        safe_base = max(1e-6, float(res.baseline_median_uv2))
        safe_targ = max(safe_base * 1.05, float(res.target_uv2))
        self._mode_baselines[res.channel_mode] = (safe_base, safe_targ, res)
        if res.channel_mode == self._channel_mode:
            self._last_calibration = res
            self._baseline_uv2 = safe_base
            self._target_uv2 = safe_targ

    def _reset_session_metrics_locked(self, now: float) -> None:
        if self.calibrator.active:
            self.calibrator.cancel()
        self.tracker.reset()
        self.guard.reset()
        self._calm_ema = 0.0
        self._streak_s = 0.0
        self._best_streak_s = 0.0
        self._ratio_sum = 0.0
        self._ratio_count = 0
        self._rec_dropout_base = 0
        self._signal_ok = True
        self._hold_reason = "Warming up (0/500)…"
        self._last_frame_mono_s = None
        self._last_tick_s = now

    def load_replay_gteg(self, _path: Any = None) -> None:
        """Clear queued live frames, reset DSP tracker, and isolate calibration for `.gteg` replay."""
        now = time.monotonic()
        with self._dsp_lock:
            self._clear_input_queues()
            self._source_generation = getattr(self.buffer, "source_generation", None)
            if self._pre_replay_calibration is None:
                saved_modes = dict(self._mode_baselines)
                saved_modes[self._channel_mode] = (
                    self._baseline_uv2,
                    self._target_uv2,
                    self._last_calibration,
                )
                self._pre_replay_calibration = (
                    self._baseline_uv2,
                    self._target_uv2,
                    self._last_calibration,
                    saved_modes,
                )
            self._reset_session_metrics_locked(now)
            baseline_uv2 = self._baseline_uv2
            target_uv2 = self._target_uv2
        self._render_ui(
            now=now,
            is_replay=True,
            cal_active=False,
            est=None,
            has_current_est=False,
            dropout_resets=0,
            signal_ok=True,
            hold_reason="Warming up (0/500)…",
            calm_ema=0.0,
            streak_s=0.0,
            best_streak_s=0.0,
            baseline_uv2=baseline_uv2,
            target_uv2=target_uv2,
        )

    def exit_replay_mode(self) -> None:
        """Clear replay queue, DSP tracker, streaks, and replay calibration before live resume."""
        now = time.monotonic()
        with self._dsp_lock:
            self._clear_input_queues()
            self._source_generation = getattr(self.buffer, "source_generation", None)
            if self._calibrated_in_replay:
                if self._pre_replay_calibration is not None:
                    _, _, _, saved_modes = self._pre_replay_calibration
                    self._mode_baselines = dict(saved_modes)
                    self._baseline_uv2, self._target_uv2, self._last_calibration = saved_modes.get(
                        self._channel_mode,
                        (DEFAULT_BASELINE_UV2, DEFAULT_TARGET_UV2, None),
                    )
                else:
                    self._baseline_uv2 = DEFAULT_BASELINE_UV2
                    self._target_uv2 = DEFAULT_TARGET_UV2
                    self._last_calibration = None
                    self._mode_baselines = {
                        self._channel_mode: (DEFAULT_BASELINE_UV2, DEFAULT_TARGET_UV2, None)
                    }
            self._pre_replay_calibration = None
            self._calibrated_in_replay = False
            self._reset_session_metrics_locked(now)
            baseline_uv2 = self._baseline_uv2
            target_uv2 = self._target_uv2
        self._render_ui(
            now=now,
            is_replay=False,
            cal_active=False,
            est=None,
            has_current_est=False,
            dropout_resets=0,
            signal_ok=True,
            hold_reason="Warming up (0/500)…",
            calm_ema=0.0,
            streak_s=0.0,
            best_streak_s=0.0,
            baseline_uv2=baseline_uv2,
            target_uv2=target_uv2,
        )

    def on_connection_failed(self, message: str) -> None:
        if bool(getattr(self.viewer, "replay_mode", False) or getattr(self.buffer, "is_replay", False)):
            return
        now = time.monotonic()
        with self._dsp_lock:
            self._signal_ok = False
            self._hold_reason = f"Disconnected: {message or 'Bluetooth lost'}"
            hold_reason = self._hold_reason
            baseline_uv2 = self._baseline_uv2
            target_uv2 = self._target_uv2
            best_streak_s = self._best_streak_s
            dropout_resets = self.tracker.bt_reset_count
        self._render_ui(
            now=now,
            is_replay=False,
            cal_active=False,
            est=None,
            has_current_est=False,
            dropout_resets=dropout_resets,
            signal_ok=False,
            hold_reason=hold_reason,
            calm_ema=0.0,
            streak_s=0.0,
            best_streak_s=best_streak_s,
            baseline_uv2=baseline_uv2,
            target_uv2=target_uv2,
        )

    def _drain_frames_locked(self, now: float) -> int:
        raw_sub = self._raw_sub
        cur_gen = getattr(self.buffer, "source_generation", None) if self.buffer is not None else None
        if cur_gen is not None and self._source_generation is not None and cur_gen != self._source_generation:
            # Source generation changed (replay entry/exit or EOF continuity reset): reset DSP cleanly
            self.tracker.reset()
            self.guard.reset()
            self._calm_ema = 0.0
            self._streak_s = 0.0
            self._signal_ok = True
            self._hold_reason = "Warming up (0/500)…"
            self._source_generation = cur_gen
        elif self._source_generation is None and cur_gen is not None:
            self._source_generation = cur_gen

        tagged_items: list[tuple[Any, Any, float, Optional[int], Optional[int]]] = []
        with self._tagged_lock:
            while self._tagged_frames:
                tagged_items.append(self._tagged_frames.popleft())

        sub_items = raw_sub.drain() if raw_sub is not None else []
        if tagged_items:
            items_with_gen = tagged_items
        elif sub_items:
            items_with_gen = [(eeg, tel, arr, rec_i, cur_gen) for eeg, tel, arr, rec_i in sub_items]
        else:
            return 0

        filtered: list[tuple[Any, Any, float, Optional[int]]] = []
        for eeg, tel, arrived, rec_idx, frame_gen in items_with_gen:
            if cur_gen is not None and frame_gen is not None and frame_gen != cur_gen:
                continue
            filtered.append((eeg, tel, arrived, rec_idx))
        if not filtered:
            return 0

        self._last_frame_mono_s = now
        recorder_active = bool(
            getattr(getattr(self.buffer, "recorder", None), "recording", False)
        )
        if recorder_active and not self._rec_session_active:
            recorder = getattr(self.buffer, "recorder", None)
            sess = getattr(recorder, "_session", None) if recorder is not None else None
            self._begin_recording_session_locked(session_id=(id(sess) if sess is not None else None))

        latest_acq_ts: Optional[float] = None
        cal_end_mono = (
            (self.calibrator._start_mono_s + self.calibrator.duration_s)
            if self.calibrator.active
            else None
        )
        for eeg, tel, arrived, rec_idx in filtered:
            st = self.guard.update(eeg, tel, arrived)
            ests = self.tracker.push_frame(
                eeg, tel, arrived, recorded_sample_index=rec_idx, sample_clean=self.guard.last_sample_clean
            )
            self._signal_ok = st.signal_ok
            if not st.signal_ok:
                self._hold_reason = st.reason
                self._calm_ema = 0.0
                self._streak_s = 0.0
                if self._rec_session_active:
                    self._rec_calm_ema = 0.0
                    self._rec_streak_s = 0.0
            else:
                self._hold_reason = "EEG clean"
            if self.tracker.latest_sample_mono_s is not None:
                latest_acq_ts = self.tracker.latest_sample_mono_s

            if self.calibrator.active and not self.guard.in_hold and st.signal_ok:
                for est in ests:
                    if est.is_window_clean_for_mode(self._channel_mode):
                        self.calibrator.update(
                            est.timestamp_s, [est], True, guard_category="ok", finalize=False
                        )

            win_s = self.tracker.win_samples
            for est in ests:
                if not est.is_valid_for_mode(self._channel_mode):
                    continue
                val_uv2 = est.oz_uv2 if self._channel_mode == "oz" else est.composite_uv2
                if math.isfinite(val_uv2) and val_uv2 >= 0.0:
                    ratio = val_uv2 / max(self._baseline_uv2, 1e-6)
                    in_recorded_window = (
                        est.recorded_sample_index is not None
                        and est.recorded_sample_index >= (win_s - 1)
                        and (
                            est.recorded_window_start_sample_index is None
                            or est.recorded_window_start_sample_index >= 0
                        )
                    )
                    raw_calm = max(0.0, min(1.0, (ratio - 0.80) / 0.70))
                    if self._rec_session_active and in_recorded_window:
                        self._rec_alpha_count += 1
                        self._rec_ratio_sum += float(ratio)
                        self._rec_ratio_count += 1
                        self._rec_calm_ema = 0.75 * self._rec_calm_ema + 0.25 * raw_calm
                    elif in_recorded_window or (recorder_active and rec_idx is not None):
                        self._ratio_sum += float(ratio)
                        self._ratio_count += 1
                    self._calm_ema = 0.75 * self._calm_ema + 0.25 * raw_calm

        # Finalize calibration ONLY after draining all pending in-window frames!
        if self.calibrator.active and cal_end_mono is not None:
            check_t = max(now, latest_acq_ts) if latest_acq_ts is not None else now
            if check_t >= cal_end_mono:
                _, cal_res = self.calibrator.update(
                    check_t, [], self._signal_ok and not self.guard.in_hold,
                    guard_category=("ok" if (self._signal_ok and not self.guard.in_hold) else "dropout"),
                    finalize=True,
                )
                if cal_res is not None:
                    self._apply_calibration_locked(cal_res)
        return len(filtered)

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = max(0.0, min(0.1, now - self._last_tick_s))
        self._last_tick_s = now
        with self._dsp_lock:
            drained_n = self._drain_frames_locked(now)
            if drained_n == 0:
                if (
                    self._last_frame_mono_s is not None
                    and (now - self._last_frame_mono_s) > _STREAM_STALL_TIMEOUT_S
                    and self._signal_ok
                ):
                    self._signal_ok = False
                    self._hold_reason = "Stream stalled (> 2.0 s without EEG frames)"
                if self.calibrator.active:
                    _, cal_res = self.calibrator.update(
                        now, [], False, guard_category="dropout", finalize=True
                    )
                    if cal_res is not None:
                        self._apply_calibration_locked(cal_res)

            est = self.tracker.latest_estimate
            win_samples = self.tracker.win_samples
            buf_fill = self.tracker.buffer_fill_for_mode(self._channel_mode)
            has_current_est = bool(
                est is not None
                and est.segment_id == self.tracker.segment_id
                and buf_fill >= win_samples
                and est.is_valid_for_mode(self._channel_mode)
            )
            if not has_current_est:
                est = None
                self._calm_ema = 0.0
                self._streak_s = 0.0
                if self._rec_session_active:
                    self._rec_calm_ema = 0.0
                    self._rec_streak_s = 0.0
            else:
                if (
                    self._last_frame_mono_s is not None
                    and self._signal_ok
                    and self._calm_ema >= 0.50
                ):
                    self._streak_s += dt
                    self._best_streak_s = max(self._best_streak_s, self._streak_s)
                elif not self._signal_ok or self._calm_ema < 0.35:
                    self._streak_s = 0.0
                if self._rec_session_active:
                    if (
                        self._last_frame_mono_s is not None
                        and self._signal_ok
                        and self._rec_alpha_count > 0
                        and self._rec_calm_ema >= 0.50
                    ):
                        self._rec_streak_s += dt
                        self._rec_best_streak_s = max(self._rec_best_streak_s, self._rec_streak_s)
                    elif not self._signal_ok or self._rec_calm_ema < 0.35:
                        self._rec_streak_s = 0.0

            cal_active = self.calibrator.active
            dropout_resets = self.tracker.bt_reset_count
            signal_ok = self._signal_ok
            hold_reason = (
                f"Warming up ({buf_fill}/{win_samples})…"
                if (signal_ok and not has_current_est)
                else self._hold_reason
            )
            calm_ema = self._calm_ema
            streak_s = self._streak_s
            best_streak_s = self._best_streak_s
            baseline_uv2 = self._baseline_uv2
            target_uv2 = self._target_uv2

        is_replay = bool(getattr(self.viewer, "replay_mode", False))
        self._render_ui(
            now=now,
            is_replay=is_replay,
            cal_active=cal_active,
            est=est,
            has_current_est=has_current_est,
            dropout_resets=dropout_resets,
            signal_ok=signal_ok,
            hold_reason=hold_reason,
            calm_ema=calm_ema,
            streak_s=streak_s,
            best_streak_s=best_streak_s,
            baseline_uv2=baseline_uv2,
            target_uv2=target_uv2,
        )

    def _render_ui(
        self,
        *,
        now: float,
        is_replay: bool,
        cal_active: bool,
        est: Any,
        has_current_est: bool,
        dropout_resets: int,
        signal_ok: bool,
        hold_reason: str,
        calm_ema: float,
        streak_s: float,
        best_streak_s: float,
        baseline_uv2: float,
        target_uv2: float,
    ) -> None:
        ws = self.widget
        if not isinstance(ws, AlphaCalmWorkspace):
            return

        expected_btn = "Finish Baseline" if cal_active else "Quick Baseline (10 s)"
        if ws.cal_button.text() != expected_btn:
            ws.cal_button.setText(expected_btn)

        if is_replay:
            ws.badge.setText("REPLAY (.gteg)")
        elif not signal_ok:
            ws.badge.setText("HOLD")
        elif not has_current_est:
            ws.badge.setText("WARMUP")
        else:
            ws.badge.setText("CALM")

        est_peak = max(
            (
                v
                for v in ((est.po7_uv2, est.oz_uv2, est.po8_uv2) if est is not None else ())
                if math.isfinite(v)
            ),
            default=0.0,
        )
        ceil_uv2 = max(40.0, target_uv2 * 2.0, est_peak * 1.2)
        for ch, attr in (("PO7", "po7_uv2"), ("Oz", "oz_uv2"), ("PO8", "po8_uv2")):
            bar, lbl = ws.bars[ch]
            v = getattr(est, attr, None) if est is not None else None
            if v is not None and math.isfinite(v):
                bar.setValue(int(round(max(0.0, min(1.0, v / ceil_uv2)) * 1000.0)))
                lbl.setText(f"{v:5.1f} µV²")
            else:
                bar.setValue(0)
                lbl.setText("— µV²")

        ws.metrics_label.setText(
            f"Base {baseline_uv2:.1f} µV² · Target {target_uv2:.1f} µV² · "
            f"Best {best_streak_s:.1f} s · BT rst {dropout_resets}"
        )
        breath_phase = ((now - self._breath_t0) / 10.0) % 1.0
        ws.ring.set_state(
            calm_level=calm_ema,
            breath_phase=breath_phase,
            streak_s=streak_s,
            signal_ok=signal_ok,
            replay=is_replay,
            status_text=hold_reason,
        )

    def _enrich_gteg_on_save(self, saved_path: Path) -> Path:
        runner: Optional[Callable[[Optional[Path]], Optional[Path]]] = None
        summary: Optional[dict[str, Any]] = None
        rec_ctrl = getattr(self.viewer, "recording", None) if self.viewer is not None else None
        cur_worker = getattr(rec_ctrl, "worker", None) if rec_ctrl is not None else None
        with self._dsp_lock:
            if self._unmount_enrich_runner is not None:
                runner = self._unmount_enrich_runner
                self._unmount_enrich_runner = None
            elif self._unmount_summary_snapshot is not None:
                summary = copy.deepcopy(self._unmount_summary_snapshot)
                self._unmount_summary_snapshot = None
            else:
                self._drain_frames_locked(time.monotonic())
                summary = self._build_summary_locked()
                if cur_worker is not None:
                    self._last_enriched_worker_id = id(cur_worker)
            self._rec_session_active = False
            self._rec_session_id = None
        if runner is not None:
            out = runner(saved_path)
            return Path(out) if out is not None else Path(saved_path)
        assert summary is not None
        return enrich_gteg_manifest_key(saved_path, "alpha_calm_trainer", summary)


PLUGIN_ENTRY = AlphaCalmTrainerPlugin


def create_plugin(**kwargs: Any) -> AlphaCalmTrainerPlugin:
    """Standard plugin factory entrypoint called by `PluginHost` / `eeg_plugin_sdk`."""
    raw_fs = kwargs.get("frame_size")
    eff_fs = 10 if raw_fs is None or isinstance(raw_fs, bool) else int(raw_fs)
    raw_cm = kwargs.get("channel_mode")
    eff_cm = str(raw_cm) if raw_cm is not None else "oz"
    return AlphaCalmTrainerPlugin(channel_mode=eff_cm, frame_size=eff_fs)
