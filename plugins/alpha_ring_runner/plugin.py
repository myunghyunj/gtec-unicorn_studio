"""Host lifecycle adapter for `AlphaRingRunnerPlugin` built on `eeg_plugin_sdk.BaseViewerPlugin`."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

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
    RecordingEnricherSubscription,
    enrich_gteg_manifest_key,
)

from .workspace import AlphaRingRunnerWorkspace  # noqa: E402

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


def _enrich_runner_snapshot(
    saved_path: Path,
    snapshot: tuple[dict[str, Any], list[dict[str, Any]]],
) -> Path:
    """Pure worker-safe `.gteg` manifest & event writer holding zero Qt widget references."""
    payload, events = snapshot
    return enrich_gteg_manifest_key(
        saved_path,
        "alpha_ring_runner",
        payload,
        events=events or None,
    )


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
        self._enrich_sub: Optional[RecordingEnricherSubscription] = None
        self._fold_action: Optional[QAction] = None
        self._next_participant_action: Optional[QAction] = None
        self._drain_lock = threading.RLock()

    def create_widget(self, ctx: PluginContext) -> QWidget:
        ws = AlphaRingRunnerWorkspace(
            viewer=ctx.viewer,
            guard_mode=self._guard_mode,
            channel_mode=self._channel_mode,
            boost_mode=self._boost_mode,
        )
        ws.sidePanelsFoldedChanged.connect(self._on_workspace_fold_changed)
        ws.replayActiveChanged.connect(self._on_workspace_replay_changed)
        self.workspace = ws
        return ws

    def _tag_raw_frame(
        self,
        _eeg: Any,
        _tel: Any,
        _arrived: float,
        _rec_idx: Optional[int],
    ) -> tuple[bool, Optional[int]]:
        buf = self.buffer
        ws = self.workspace
        is_rep = ws._is_host_in_replay(buf) if ws is not None else bool(getattr(buf, "is_replay", False))
        gen = getattr(buf, "source_generation", None) if buf is not None else None
        return (is_rep, gen)

    def on_mount(self, ctx: PluginContext) -> None:
        if self.workspace is not None:
            self.workspace._source_generation = getattr(self.buffer, "source_generation", None)
        self.raw_sub = self.subscribe_raw_stream(
            frame_size=self._frame_size,
            tag_fn=self._tag_raw_frame,
        )
        self._enrich_sub = self.subscribe_recording_enricher(
            on_started=self._on_recording_started,
            on_sealed=self._on_recording_sealed,
            on_settled=self._on_recording_settled,
            snapshot_provider=self._capture_recording_snapshot,
            snapshot_enricher=_enrich_runner_snapshot,
        )
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        if recorder is not None and bool(getattr(recorder, "recording", False)) and self.workspace is not None:
            cur_samples = int(getattr(recorder, "sample_count", 0) or 0)
            rec_path = getattr(recorder, "path", None) or Path()
            t0_now = getattr(recorder, "start_monotonic", None)
            self.workspace.on_recording_started(
                Path(rec_path),
                float(t0_now) if t0_now is not None else time.monotonic(),
                initial_sample_index=cur_samples,
            )
        if self.workspace is not None and self.workspace.side_panels_folded:
            self.workspace._sync_host_inspector_fold_state()
        self.create_timer(16, self._on_tick, start=True)

    def _on_workspace_fold_changed(self, folded: bool) -> None:
        if self._fold_action is not None:
            with QSignalBlocker(self._fold_action):
                self._fold_action.setChecked(bool(folded))

    def _on_workspace_replay_changed(self, replay_active: bool) -> None:
        if self._next_participant_action is not None:
            self._next_participant_action.setEnabled(not bool(replay_active))

    def activate_page(self) -> None:
        super().activate_page()
        if self.workspace is not None:
            self.workspace.runner_widget.setFocus()

    def _drain_stream_now(self, *, sync_ui: bool = True, seal_recording: bool = False) -> None:
        with self._drain_lock:
            raw_sub = self.raw_sub
            ws = self.workspace
            buf = self.buffer
            if raw_sub is None or ws is None:
                return
            items = raw_sub.drain()
            cur_gen = getattr(buf, "source_generation", None) if buf is not None else None
            gen_changed = (
                ws.replay_active
                and cur_gen is not None
                and ws._replay_source_generation != cur_gen
            )
            if (
                items
                or seal_recording
                or ws.replay_active != ws._is_host_in_replay(buf)
                or gen_changed
            ):
                ws.process_raw_frames(
                    items,
                    buffer=buf,
                    sync_ui=sync_ui,
                    seal_recording=seal_recording,
                )

    def _on_tick(self) -> None:
        if self.workspace is None:
            return
        self._drain_stream_now(sync_ui=True)
        self.workspace.step_ui(buffer=self.buffer)

    def _on_recording_started(self, path: Path, start_mono_s: float) -> None:
        with self._drain_lock:
            ws = self.workspace
            if ws is None:
                return
            raw_sub = self.raw_sub
            buf = self.buffer
            items = raw_sub.drain() if raw_sub is not None else []
            pre_items = [it for it in items if len(it) >= 4 and it[3] is None]
            rec_items = [it for it in items if not (len(it) >= 4 and it[3] is None)]
            if pre_items:
                ws.process_raw_frames(pre_items, buffer=buf, sync_ui=True)
            ws.on_recording_started(path, start_mono_s, initial_sample_index=0)
            if rec_items:
                ws.process_raw_frames(rec_items, buffer=buf, sync_ui=True)

    def _on_recording_sealed(self, _reason: str = "") -> None:
        # Runs synchronously on the Qt main thread right after `recorder.seal()` and before `_SaveRecording` starts.
        flush_fn = getattr(self.buffer, "flush_raw_listeners", None) if self.buffer is not None else None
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
        with self._drain_lock:
            self._drain_stream_now(sync_ui=True, seal_recording=True)
            if self.workspace is not None:
                self.workspace.seal_recording_enrichment_snapshot()

    def _on_recording_settled(self, ok: bool) -> None:
        ws = self.workspace
        if ws is None:
            return
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        still_pending = bool(recorder is not None and getattr(recorder, "pending", False))
        if bool(ok) or not still_pending:
            ws.clear_sealed_recording_snapshot()

    def _capture_recording_snapshot(self) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
        # Thread-safe pure-DSP drain (`sync_ui=False`: zero Qt widget mutations on `_SaveRecording`)
        with self._drain_lock:
            ws = self.workspace
            if ws is None:
                return None
            self._drain_stream_now(sync_ui=False, seal_recording=True)
            if not ws.has_pending_recording_snapshot():
                return None
            return ws.capture_recording_enrichment_snapshot()

    def on_connection_failed(self, message: str) -> None:
        self._drain_stream_now(sync_ui=True)
        if self.workspace is not None and not self.workspace.replay_active:
            self.workspace.on_connection_failed(message)

    def on_unmount(self) -> None:
        if self.workspace is not None:
            self.workspace.restore_host_inspector_if_needed()
        if self._enrich_sub is not None:
            self._enrich_sub.detach()
            self._enrich_sub = None
        if self.raw_sub is not None:
            self.raw_sub.detach()
            self.raw_sub = None
        self._fold_action = None
        self._next_participant_action = None
        self.workspace = None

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
        next_p_act.setEnabled(bool(self.workspace is not None and not self.workspace.replay_active))
        next_p_act.triggered.connect(
            lambda _c=False: self.workspace.select_next_new_participant()
            if self.workspace is not None
            else None
        )
        self._next_participant_action = next_p_act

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
