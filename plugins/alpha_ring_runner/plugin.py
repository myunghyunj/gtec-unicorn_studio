"""Host lifecycle adapter for `AlphaRingRunnerPlugin` built on `eeg_plugin_sdk.BaseViewerPlugin`."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Optional
import weakref

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2] / "src", _HERE.parents[2]):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
    from unicorn_hardware_check import ensure_qt_plugin_path

    ensure_qt_plugin_path()

from PySide6.QtCore import QSignalBlocker  # noqa: E402
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from eeg_plugin_sdk import (  # noqa: E402
    BaseViewerPlugin,
    PluginContext,
    RawStreamSubscription,
    enrich_gteg_manifest_key,
)

if __package__:
    from .workspace import AlphaRingRunnerWorkspace
else:
    from workspace import AlphaRingRunnerWorkspace  # type: ignore[no-redef]

PLUGIN_MANIFEST: dict[str, Any] = {
    "id": "alpha_ring_runner",
    "name": "Alpha Ring Runner",
    "menu_title": "Open Alpha Ring Runner",
    "segment_label": "Runner",
    "shortcut": "",
    "order": 50,
    "version": "1.2.0",
    "description": (
        "Active concentric 8–12 Hz alpha ring modulation runner with paired 1-minute "
        "Without-Aid vs. With-Aid comparison and live STFT pulse-train spectrogram."
    ),
    "entrypoint": "create_plugin",
}


def _make_runner_unmount_enricher(
    rec_ctrl: Any,
    payload: dict[str, Any],
    events: list[dict[str, Any]],
) -> Callable[[Optional[Path]], Optional[Path]]:
    """Thread-safe one-shot enricher surviving plugin unload during active recording/save."""
    payload_copy = copy.deepcopy(payload)
    events_copy = copy.deepcopy(events)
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
        for sig_name, slot in (("recordingStarted", _cancel), ("settled", _on_settled)):
            if hasattr(rc, sig_name):
                try:
                    getattr(rc, sig_name).disconnect(slot)
                except Exception:
                    pass

    def _cancel(*_args: Any) -> None:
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
        return enrich_gteg_manifest_key(
            Path(saved_path),
            "alpha_ring_runner",
            payload_copy,
            events=events_copy or None,
        )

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


class AlphaRingRunnerPlugin(BaseViewerPlugin):
    """In-process neurofeedback task plugin comparing `Without Aid` vs. `With Aid` 1-min distance."""

    plugin_id = "alpha_ring_runner"
    name = "Alpha Ring Runner"
    segment_label = "Runner"
    shortcut = ""

    def __init__(
        self,
        *,
        guard_mode: str = "dry_cap",
        channel_mode: str = "oz",
        boost_mode: str = "pulse",
        frame_size: int = 10,
    ) -> None:
        super().__init__()
        self._guard_mode = str(guard_mode)
        self._channel_mode = str(channel_mode)
        self._boost_mode = str(boost_mode)
        self._frame_size = max(1, int(frame_size))
        self.workspace: Optional[AlphaRingRunnerWorkspace] = None
        self.raw_sub: Optional[RawStreamSubscription] = None
        self._fold_action: Optional[QAction] = None
        self._pages_connected: bool = False
        self._enrich_lock = threading.Lock()
        self._unmount_enrich_runner: Optional[Callable[[Optional[Path]], Optional[Path]]] = None
        self._last_enriched_worker_id: Optional[int] = None

    def create_widget(self, ctx: PluginContext) -> QWidget:
        ws = AlphaRingRunnerWorkspace(
            viewer=ctx.viewer,
            guard_mode=self._guard_mode,
            channel_mode=self._channel_mode,
            boost_mode=self._boost_mode,
        )
        ws.sidePanelsFoldedChanged.connect(self._on_workspace_fold_changed)
        self.workspace = ws
        return ws

    def on_mount(self, ctx: PluginContext) -> None:
        with self._enrich_lock:
            self._unmount_enrich_runner = None
            self._last_enriched_worker_id = None
        self.raw_sub = self.subscribe_raw_stream(frame_size=self._frame_size)
        self.subscribe_recording_enricher(
            self._enrich_saved_gteg,
            on_started=self._on_recording_started,
        )
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        if recorder is not None and bool(getattr(recorder, "recording", False)) and self.workspace is not None:
            self.workspace.on_recording_started(Path(), time.monotonic())
        pages = getattr(ctx.viewer, "pages", None)
        if pages is not None and hasattr(pages, "currentChanged"):
            try:
                pages.currentChanged.connect(self._on_viewer_page_changed)
                self._pages_connected = True
            except Exception:
                self._pages_connected = False
        self.create_timer(16, self._on_tick, start=True)

    def _on_viewer_page_changed(self, _index: int = 0) -> None:
        if self.workspace is not None:
            self.workspace.on_host_page_changed()

    def _on_workspace_fold_changed(self, folded: bool) -> None:
        if self._fold_action is not None:
            with QSignalBlocker(self._fold_action):
                self._fold_action.setChecked(bool(folded))

    def activate_page(self) -> None:
        super().activate_page()
        if self.workspace is not None:
            self.workspace._sync_host_inspector_fold_state()
            self.workspace.runner_widget.setFocus()

    def _drain_stream_now(self) -> None:
        if self.raw_sub is None or self.workspace is None:
            return
        items = self.raw_sub.drain()
        if items or self.workspace.replay_active != self.workspace._is_host_in_replay(self.buffer):
            self.workspace.process_raw_frames(items, buffer=self.buffer)

    def _on_tick(self) -> None:
        if self.workspace is None:
            return
        self._drain_stream_now()
        self.workspace.step_ui(buffer=self.buffer)

    def _on_recording_started(self, path: Path, start_mono_s: float) -> None:
        with self._enrich_lock:
            self._unmount_enrich_runner = None
            self._last_enriched_worker_id = None
        if self.workspace is not None:
            self.workspace.on_recording_started(path, start_mono_s)

    def _enrich_saved_gteg(self, saved_path: Path) -> Path:
        with self._enrich_lock:
            runner = self._unmount_enrich_runner
        if runner is not None:
            out = runner(saved_path)
            return Path(out) if out is not None else saved_path
        self._drain_stream_now()
        ws = self.workspace
        if ws is None:
            return saved_path
        rec_ctrl = getattr(self.viewer, "recording", None) if self.viewer is not None else None
        cur_worker = getattr(rec_ctrl, "worker", None) if rec_ctrl is not None else None
        payload, events = ws.capture_recording_enrichment_snapshot()
        with self._enrich_lock:
            if cur_worker is not None:
                self._last_enriched_worker_id = id(cur_worker)
        return enrich_gteg_manifest_key(
            saved_path,
            "alpha_ring_runner",
            payload,
            events=events or None,
        )

    def on_connection_failed(self, message: str) -> None:
        self._drain_stream_now()
        if self.workspace is not None and not self.workspace.replay_active:
            self.workspace.on_connection_failed(message)

    def on_unmount(self) -> None:
        if self._pages_connected and self.viewer is not None:
            pages = getattr(self.viewer, "pages", None)
            if pages is not None and hasattr(pages, "currentChanged"):
                try:
                    pages.currentChanged.disconnect(self._on_viewer_page_changed)
                except Exception:
                    pass
        self._pages_connected = False

        if self.workspace is not None:
            self.workspace.restore_host_inspector_if_needed()

        # Preserve `.gteg` manifest enrichment if unloaded during active recording or in-flight save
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
        if (save_inflight or rec_pending) and self.workspace is not None and rec_ctrl is not None:
            self._drain_stream_now()
            with self._enrich_lock:
                already_enriched = bool(
                    cur_worker is not None and self._last_enriched_worker_id == id(cur_worker)
                )
            if not already_enriched:
                payload, events = self.workspace.capture_recording_enrichment_snapshot()
                runner = _make_runner_unmount_enricher(rec_ctrl, payload, events)
                if save_inflight:
                    with self._enrich_lock:
                        self._unmount_enrich_runner = runner

        self._fold_action = None
        self.workspace = None
        self.raw_sub = None

    def plugin_menu_actions(self, window: Any) -> list[QAction]:
        fold_act = QAction("Fold Side Panels", window)
        fold_act.setCheckable(True)
        fold_act.setChecked(bool(self.workspace is not None and self.workspace.side_panels_folded))
        fold_act.triggered.connect(
            lambda checked=False: self.workspace.set_side_panels_folded(bool(checked))
            if self.workspace is not None
            else None
        )
        self._fold_action = fold_act

        next_p_act = QAction("Add & Select Next Participant", window)
        next_p_act.triggered.connect(
            lambda _c=False: self.workspace.select_next_new_participant()
            if self.workspace is not None
            else None
        )

        csv_act = QAction("Export Group Comparison (.csv)…", window)
        csv_act.triggered.connect(
            lambda _c=False: self.workspace.prompt_export_csv()
            if self.workspace is not None
            else None
        )

        json_act = QAction("Export Group Comparison (.json)…", window)
        json_act.triggered.connect(
            lambda _c=False: self.workspace.prompt_export_json()
            if self.workspace is not None
            else None
        )
        return [fold_act, next_p_act, csv_act, json_act]


PLUGIN_ENTRY = AlphaRingRunnerPlugin


def create_plugin(
    *,
    guard_mode: str = "dry_cap",
    channel_mode: str = "oz",
    boost_mode: str = "pulse",
    frame_size: int = 10,
    **_ignored_kwargs: Any,
) -> AlphaRingRunnerPlugin:
    return AlphaRingRunnerPlugin(
        guard_mode=guard_mode,
        channel_mode=channel_mode,
        boost_mode=boost_mode,
        frame_size=frame_size,
    )


__all__ = [
    "AlphaRingRunnerPlugin",
    "PLUGIN_ENTRY",
    "PLUGIN_MANIFEST",
    "create_plugin",
]
