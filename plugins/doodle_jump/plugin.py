"""Host-friendly `DoodleJumpPlugin`, companion pop-out window, and plugin factory entrypoints."""

from __future__ import annotations

import importlib.util
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Optional
import weakref

import numpy as np

_logger = logging.getLogger(__name__)

if __package__:
    from .archive_timeline import (
        flush_buffer_raw_listeners,
        install_legacy_deferred_stop,
        iter_menu_actions as _iter_menu_actions,
        make_doodle_unmount_enricher,
    )
    from .hud_widgets import PLUGIN_ID, PLUGIN_NAME, PLUGIN_SHORTCUT, REPLAY_BADGE_TEXT, WORKSPACE_DIR, _PopoutWindow
    from .session_tape import resolve_unique_gteg_path
    from .workspace import DoodleJumpWorkspace
else:
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from archive_timeline import (  # type: ignore[no-redef]
        flush_buffer_raw_listeners,
        install_legacy_deferred_stop,
        iter_menu_actions as _iter_menu_actions,
        make_doodle_unmount_enricher,
    )
    from hud_widgets import PLUGIN_ID, PLUGIN_NAME, PLUGIN_SHORTCUT, REPLAY_BADGE_TEXT, WORKSPACE_DIR, _PopoutWindow  # type: ignore[no-redef]
    from session_tape import resolve_unique_gteg_path  # type: ignore[no-redef]
    from workspace import DoodleJumpWorkspace  # type: ignore[no-redef]

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QAction, QFont, QKeySequence
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox, QPushButton, QWidget

from eeg_materials import material_metrics, material_palette, material_tokens
from eeg_nf_dsp import ArtifactStatus
from eeg_typography import ui_font
from gteg_format import GtegSession

PLUGIN_MANIFEST: dict[str, Any] = {
    "id": "doodle_jump",
    "name": "Doodle Jump Neurofeedback",
    "menu_title": "Open Doodle Jump Neurofeedback",
    "segment_label": "Doodle",
    "shortcut": "Ctrl+3",
    "order": 10,
    "version": "1.3.0",
    "description": (
        "Posterior 8–12 Hz alpha neurofeedback game with flush bottom-right Target Alpha Bandpower ring, "
        "chronological Without-Aid / With-Aid runs, pulse-train spectrogram, and .gteg/.mp4 replay."
    ),
    "entrypoint": "create_plugin",
}


class DoodleJumpPlugin:
    """Host-friendly neurofeedback game plugin mounting cleanly into `ViewerWindow`."""

    plugin_id: str = PLUGIN_ID
    name: str = PLUGIN_NAME
    short_name: str = "Doodle Jump"
    segment_label: str = "Doodle"
    shortcut: str = PLUGIN_SHORTCUT

    def __init__(
        self, *, log_dir: Optional[Path | str] = None, auto_record_path: Optional[Path | str] = None,
        guard_mode: str = "dry_cap", sensitivity: str = "balanced", frame_size: int = 10,
        overwrite: bool = False,
    ) -> None:
        self.viewer = self.buffer = None
        self.workspace: Optional[DoodleJumpWorkspace] = None
        self._popout_window: Optional[_PopoutWindow] = None
        self._menu_action: Optional[QAction] = None
        self._plugins_menu: Optional[Any] = None
        self._plugins_menu_created = self._pages_signal_connected = self._mounted = False
        self._plugin_menu_actions: list[QAction] = []
        self._custom_menu_actions: list[QAction] = []
        self._fold_panels_action: Optional[QAction] = None
        self._segment_button = self._footer_button = None
        self._loaded_external_plugins: list[Any] = []

        self._log_dir: Optional[Path] = Path(log_dir) if log_dir is not None else None
        if self._log_dir is not None:
            self._log_dir.mkdir(parents=True, exist_ok=True)
        self._debug_log_path: Optional[Path] = self._log_dir / "debug_telemetry.log" if self._log_dir is not None else None
        self._auto_record_overwrite: bool = bool(overwrite)
        raw_auto_path: Optional[Path] = (
            Path(auto_record_path) if auto_record_path is not None
            else (self._log_dir / "session.gteg" if self._log_dir is not None else None)
        )
        if raw_auto_path is not None and not self._auto_record_overwrite and os.path.lexists(raw_auto_path):
            raw_auto_path = resolve_unique_gteg_path(raw_auto_path)
        self._auto_record_path: Optional[Path] = raw_auto_path
        self._auto_record_triggered = self._suppress_raw_tap = self._deterministic_render_mode = self._viewer_timer_was_active = False
        self._guard_mode, self._sensitivity, self._frame_size = str(guard_mode), str(sensitivity), max(1, int(frame_size))
        self._orig_viewer_simulated = self._orig_viewer_replay_mode = None
        self._render_last_sample_idx: int = 0

        self._used_native_listener = self._used_native_enricher = self._used_native_register_plugin = False
        self._recording_started_connected = self._recording_sealed_connected = self._settled_connected = False
        self._active_tape_session_id: Optional[int] = None
        self._save_payload_lock = threading.Lock()
        self._pending_unmount_runner: Optional[Callable[[Optional[Path | str]], Optional[Path]]] = None
        self._pending_unmount_worker_ref: Any = None
        self._enrich_claiming_tape: bool = False
        self._orig_capture = self._orig_start = self._orig_stop = self._orig_apply_appearance = None
        self._wrapped_capture_ref = self._wrapped_start_ref = self._wrapped_stop_ref = self._wrapped_apply_ref = None
        self._last_enriched_gteg: Optional[Path] = None

    @property
    def mounted(self) -> bool:
        return self._mounted

    @property
    def widget(self) -> Optional[DoodleJumpWorkspace]:
        return self.workspace

    @property
    def is_popped_out(self) -> bool:
        return self._popout_window is not None and self._popout_window.isVisible()

    @property
    def last_enriched_gteg(self) -> Optional[Path]:
        return self._last_enriched_gteg

    @property
    def auto_record_path(self) -> Optional[Path]:
        return self._auto_record_path

    @property
    def debug_log_path(self) -> Optional[Path]:
        return self._debug_log_path

    def plugin_menu_actions(self, window: Optional[QWidget] = None) -> list[QAction]:
        """Return custom plugin `QAction`s for `PluginHost` submenu (`Pop Out`, `Load Replay`, `Fold Side Panels`)."""
        if self._custom_menu_actions:
            return list(self._custom_menu_actions)
        parent = window or getattr(self.viewer, "window_handle", None) or self.workspace
        pop_act = QAction("Pop Out / Dock Doodle Jump", parent)
        if not isinstance(parent, QMainWindow) or not self._menu_has_shortcut(parent, "Ctrl+Shift+3"):
            pop_act.setShortcut("Ctrl+Shift+3")
        pop_act.triggered.connect(lambda _checked=False: self.toggle_popout())

        replay_act = QAction("Load Replay…", parent)
        replay_act.triggered.connect(lambda _checked=False: self._open_replay_from_menu())

        fold_act = QAction("Fold Side Panels", parent)
        fold_act.setCheckable(True)
        fold_act.setChecked(bool(self.workspace is not None and self.workspace.side_panels_folded))
        fold_act.triggered.connect(lambda checked=False: self.set_side_panels_folded(bool(checked)))
        self._fold_panels_action = fold_act

        video_act = QAction("Render Gameplay Video (.mp4)…", parent)
        video_act.triggered.connect(lambda _checked=False: self._open_video_export_from_menu())

        csv_act = QAction("Export Chronological Runs (.csv)…", parent)
        csv_act.triggered.connect(lambda _checked=False: self._export_runs_csv_from_menu())

        json_act = QAction("Export Chronological Runs (.json)…", parent)
        json_act.triggered.connect(lambda _checked=False: self._export_runs_json_from_menu())

        self._custom_menu_actions = [pop_act, replay_act, fold_act, video_act, csv_act, json_act]
        return list(self._custom_menu_actions)

    def _on_workspace_fold_changed(self, folded: bool) -> None:
        if self._fold_panels_action is not None:
            with QSignalBlocker(self._fold_panels_action):
                self._fold_panels_action.setChecked(bool(folded))

    def set_side_panels_folded(self, folded: bool) -> None:
        if self.workspace is not None:
            self.workspace.set_side_panels_folded(bool(folded))

    def toggle_side_panels(self) -> bool:
        if self.workspace is None:
            return False
        return self.workspace.toggle_side_panels()

    def menu_actions(self, window: Optional[QWidget] = None) -> list[QAction]:
        return self.plugin_menu_actions(window)

    def _notify_recording_started(
        self, path: Any, start_mono_s: Optional[float] = None, *, session_obj: Any = None,
        initial_sample_index: int = 0,
    ) -> None:
        ws = self.workspace
        if ws is None:
            return
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        sess = session_obj if session_obj is not None else getattr(recorder, "_session", None)
        if sess is not None:
            sess_id = id(sess)
            if self._active_tape_session_id == sess_id and ws.tape.recording:
                return
            self._active_tape_session_id = sess_id
            if start_mono_s is None:
                meta = getattr(sess, "metadata", None)
                if isinstance(meta, dict) and "start_mono_s" in meta:
                    start_mono_s = float(meta["start_mono_s"])
            if not path:
                path = getattr(sess, "path", "") or ""
        else:
            if ws.tape.recording:
                return
            self._active_tape_session_id = None
        self._last_enriched_gteg = None
        with self._save_payload_lock:
            self._pending_unmount_runner = None
            self._pending_unmount_worker_ref = None
        t0 = float(start_mono_s) if start_mono_s is not None else time.monotonic()
        ws.on_recording_started(path, t0, initial_sample_index=initial_sample_index)

    def _resolve_pending_unmount_worker(self) -> Any:
        ref = self._pending_unmount_worker_ref
        return ref() if callable(ref) else ref

    def _on_native_recording_started(self, path: Any = "", start_mono_s: Optional[float] = None, *_extra: Any) -> None:
        self._notify_recording_started(path, start_mono_s)

    def mount(self, viewer: Any, buffer: Any) -> DoodleJumpWorkspace:
        """Mount the Doodle Jump Neurofeedback plugin onto ``viewer`` and ``buffer``."""
        if self._mounted and self.workspace is not None:
            return self.workspace

        self.viewer = viewer
        self.buffer = buffer
        self._auto_record_triggered = False
        self._active_tape_session_id = None
        self._custom_menu_actions = []
        self._fold_panels_action = None
        rec_ctrl_mount = getattr(viewer, "recording", None) if viewer is not None else None
        cur_worker_mount = getattr(rec_ctrl_mount, "worker", None) if rec_ctrl_mount is not None else None
        with self._save_payload_lock:
            pending_w = self._resolve_pending_unmount_worker()
            if cur_worker_mount is None or pending_w is None or cur_worker_mount is not pending_w:
                self._pending_unmount_runner = None
                self._pending_unmount_worker_ref = None
        self.workspace = DoodleJumpWorkspace(
            on_start_record=self._trigger_viewer_record,
            on_toggle_record=self._toggle_viewer_record,
            is_recording_active=lambda: bool(
                getattr(getattr(self.buffer, "recorder", None), "recording", False)
            ),
            on_toggle_popout=self.toggle_popout,
            on_first_frame=self._on_first_live_frame,
            get_recorded_samples=self._get_recorded_samples,
            on_replay_mode_changed=self._on_workspace_replay_mode_changed,
            guard_mode=self._guard_mode,
            sensitivity=self._sensitivity,
            frame_size=self._frame_size,
            debug_log_path=self._debug_log_path,
        )
        self.workspace._viewer = viewer
        self.workspace.parent_plugin = self
        self.workspace.sidePanelsFoldedChanged.connect(self._on_workspace_fold_changed)
        self._mounted = True

        # 1. Raw 17-ch frame tap
        recorder = getattr(buffer, "recorder", None)
        if hasattr(buffer, "add_raw_listener") and callable(buffer.add_raw_listener):
            buffer.add_raw_listener(self._on_native_raw_frame)
            self._used_native_listener = True
        elif recorder is not None and callable(getattr(recorder, "capture", None)):
            orig_capture = recorder.capture
            self._orig_capture = orig_capture
            ws = self.workspace

            def _wrapped_capture(eeg: np.ndarray, telemetry: np.ndarray, arrival: float) -> None:
                was_rec = bool(getattr(recorder, "recording", False))
                before = int(getattr(recorder, "sample_count", 0) or 0) if was_rec else 0
                orig_capture(eeg, telemetry, arrival)
                if not self._mounted or self._suppress_raw_tap:
                    return
                n_rows = len(eeg)
                if n_rows > 0:
                    after = int(getattr(recorder, "sample_count", 0) or 0)
                    if was_rec and after >= before + n_rows:
                        rec_idx: Optional[int] = before
                    elif not was_rec and getattr(recorder, "recording", False) and after == n_rows:
                        rec_idx = 0
                    else:
                        rec_idx = None
                else:
                    rec_idx = None
                ws.enqueue_raw_frame(eeg, telemetry, arrival, rec_idx)

            self._wrapped_capture_ref = _wrapped_capture
            recorder.capture = _wrapped_capture  # type: ignore[method-assign]

        # 2. Recording lifecycle & quit-guard-safe worker-thread .gteg enrichment
        recording_ctrl = getattr(viewer, "recording", None)
        if recorder is not None and callable(getattr(recorder, "start", None)):
            orig_start = recorder.start
            self._orig_start = orig_start

            def _wrapped_start(path: Any, *args: Any, **kwargs: Any) -> Any:
                res = orig_start(path, *args, **kwargs)
                if self._mounted:
                    self._notify_recording_started(path, None, session_obj=getattr(recorder, "_session", None))
                return res

            self._wrapped_start_ref = _wrapped_start
            recorder.start = _wrapped_start  # type: ignore[method-assign]

        if recording_ctrl is not None and callable(getattr(recording_ctrl, "register_post_save_enricher", None)):
            recording_ctrl.register_post_save_enricher(self._on_post_save_enrich)
            self._used_native_enricher = True
            if hasattr(recording_ctrl, "recordingStarted"):
                try:
                    recording_ctrl.recordingStarted.connect(self._on_native_recording_started)
                    self._recording_started_connected = True
                except Exception:  # noqa: BLE001
                    self._recording_started_connected = False
        elif recorder is not None and callable(getattr(recorder, "stop", None)):
            orig_stop = recorder.stop
            self._orig_stop = orig_stop

            def _wrapped_stop(path: Any = None, *, overwrite: bool = False) -> Optional[Path]:
                saved_path = orig_stop(path=path, overwrite=overwrite)
                return self._on_post_save_enrich(saved_path) if self._mounted else saved_path

            self._wrapped_stop_ref = _wrapped_stop
            recorder.stop = _wrapped_stop  # type: ignore[method-assign]

        if recording_ctrl is not None and hasattr(recording_ctrl, "recordingSealed"):
            try:
                recording_ctrl.recordingSealed.connect(self._on_recording_sealed)
                self._recording_sealed_connected = True
            except Exception:  # noqa: BLE001
                self._recording_sealed_connected = False

        if recording_ctrl is not None and hasattr(recording_ctrl, "settled"):
            try:
                recording_ctrl.settled.connect(self._on_recording_settled)
                self._settled_connected = True
            except Exception:  # noqa: BLE001
                self._settled_connected = False

        # 3. UI Mount: delegate directly to ViewerWindow.register_plugin / PluginHost when available
        self.workspace.set_light(bool(getattr(viewer, "light", False)))
        if hasattr(viewer, "register_plugin") and callable(viewer.register_plugin):
            self._used_native_register_plugin = True
            viewer.register_plugin(self)
        elif hasattr(viewer, "apply_appearance") and callable(viewer.apply_appearance):
            orig_apply = viewer.apply_appearance
            self._orig_apply_appearance = orig_apply

            def _wrapped_apply_appearance(system_scheme: Any) -> Any:
                out = orig_apply(system_scheme)
                if self._mounted:
                    self._sync_appearance()
                return out

            self._wrapped_apply_ref = _wrapped_apply_appearance
            viewer.apply_appearance = _wrapped_apply_appearance  # type: ignore[method-assign]

        has_native_host = self._used_native_register_plugin and getattr(viewer, "plugin_host", None) is not None
        pages = getattr(viewer, "pages", None)
        if not has_native_host:
            if pages is not None and pages.indexOf(self.workspace) < 0:
                pages.addWidget(self.workspace)

            self._install_view_segment_button(viewer, pages)
            win_handle = getattr(viewer, "window_handle", None)
            if win_handle is not None:
                self._install_plugins_menu(win_handle)

            if getattr(viewer, "view_segment", None) is None and not self._used_native_register_plugin:
                footer_surface = getattr(viewer, "footer_surface", None)
                if footer_surface is not None and footer_surface.layout() is not None:
                    btn = QPushButton("Doodle Jump")
                    btn.setFont(ui_font(12))
                    btn.setToolTip(f"Switch to {self.name} ({self.shortcut})")
                    btn.clicked.connect(self.activate_page)
                    footer_surface.layout().addWidget(btn)
                    self._footer_button = btn

            self._sync_segment_button()
        if self.workspace.side_panels_folded:
            self.workspace._sync_host_inspector_fold_state()

        # Late mount while host recording is already active: immediately attach session tape
        if recorder is not None and bool(getattr(recorder, "recording", False)):
            sess_now = getattr(recorder, "_session", None)
            rec_path = getattr(recorder, "path", None) or getattr(sess_now, "path", None) or ""
            t0_now = getattr(recorder, "start_monotonic", None)
            cur_samples = int(getattr(recorder, "sample_count", 0) or 0)
            self._notify_recording_started(
                rec_path, t0_now, session_obj=sess_now, initial_sample_index=cur_samples
            )
        return self.workspace

    def _install_view_segment_button(self, viewer: Any, pages: Any) -> None:
        view_segment = getattr(viewer, "view_segment", None)
        if view_segment is None or view_segment.layout() is None:
            return
        for existing_btn in view_segment.findChildren(QPushButton):
            txt = existing_btn.text().strip().lower()
            if "doodle" in txt or existing_btn.property("plugin") is self:
                return

        m = material_metrics()
        native_keys = QKeySequence.SequenceFormat.NativeText
        shortcut_txt = QKeySequence(self.shortcut).toString(native_keys) or self.shortcut
        btn = QPushButton(self.segment_label)
        btn.setObjectName("doodleViewSegmentButton")
        btn.setProperty("segment", "true")
        btn.setProperty("plugin", self)
        btn.setCheckable(True)
        btn.setAutoExclusive(False)
        btn.setFixedHeight(int(m.get("controlHeightCompact", 24)))
        btn.setFont(ui_font(12, QFont.Weight.Medium))
        btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        btn.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        btn.setAccessibleName(self.name)
        btn.setToolTip(f"{self.name} ({shortcut_txt})")
        btn.clicked.connect(self._on_segment_button_clicked)
        view_segment.layout().addWidget(btn)
        style = btn.style()
        if style is not None:
            style.unpolish(btn)
            style.polish(btn)
        self._segment_button = btn

        if pages is not None and hasattr(pages, "currentChanged"):
            try:
                pages.currentChanged.connect(self._on_viewer_page_changed)
                self._pages_signal_connected = True
            except Exception:  # noqa: BLE001
                self._pages_signal_connected = False

    def _on_segment_button_clicked(self, _checked: bool = False) -> None:
        self.activate_page()
        self._sync_segment_button()

    def _on_viewer_page_changed(self, _index: int = 0) -> None:
        self._sync_segment_button()

    def _sync_segment_button(self) -> None:
        btn = self._segment_button
        if btn is None or self.viewer is None or self.workspace is None:
            return
        pages = getattr(self.viewer, "pages", None)
        on_doodle = pages is not None and pages.currentWidget() is self.workspace
        with QSignalBlocker(btn):
            btn.setChecked(bool(on_doodle))

    def _find_or_create_plugins_menu(self, window: QMainWindow) -> tuple[Optional[Any], bool]:
        menubar = window.menuBar()
        if menubar is None:
            return None, False
        for act in menubar.actions():
            menu = act.menu()
            if menu is not None and menu.title().replace("&", "").strip().lower() == "plugins":
                return menu, False
        return menubar.addMenu("Plugins"), True

    @staticmethod
    def _menu_has_shortcut(window: QMainWindow, seq_str: str) -> bool:
        menubar = window.menuBar()
        if menubar is None or not seq_str:
            return False
        target = QKeySequence(seq_str)
        if target.isEmpty():
            return False
        for top_act in menubar.actions():
            sub = top_act.menu()
            if sub is None:
                continue
            for act in _iter_menu_actions(sub):
                if act.shortcut() == target:
                    return True
        for act in window.actions():
            if act.shortcut() == target:
                return True
        return False

    def _install_plugins_menu(self, window: QMainWindow) -> None:
        menu, created = self._find_or_create_plugins_menu(window)
        if menu is None:
            return
        self._plugins_menu = menu
        self._plugins_menu_created = created

        def _find_action(*needles: str) -> Optional[QAction]:
            for act in _iter_menu_actions(menu):
                norm = act.text().replace("&", "").strip().lower()
                if any(n in norm for n in needles):
                    return act
            return None

        load_plugin_existing = _find_action("load plugin")

        def _insert_action(act: QAction) -> None:
            if load_plugin_existing is not None and load_plugin_existing in menu.actions():
                acts = menu.actions()
                idx = acts.index(load_plugin_existing)
                anchor = acts[idx - 1] if idx > 0 and acts[idx - 1].isSeparator() else load_plugin_existing
                menu.insertAction(anchor, act)
            else:
                menu.addAction(act)
            self._plugin_menu_actions.append(act)

        open_act = _find_action("open doodle", "doodle jump neurofeedback", "doodle jump game")
        if open_act is None:
            open_act = QAction(f"Open {self.name}", window)
            if not self._menu_has_shortcut(window, self.shortcut):
                open_act.setShortcut(self.shortcut)
            open_act.triggered.connect(lambda _checked=False: self.activate_page())
            _insert_action(open_act)
        elif open_act.shortcut().isEmpty() and not self._menu_has_shortcut(window, self.shortcut):
            open_act.setShortcut(self.shortcut)

        if self._menu_action is None:
            self._menu_action = open_act
        elif self._menu_action.shortcut().isEmpty() and not open_act.shortcut().isEmpty():
            self._menu_action = open_act

        custom_acts = self.plugin_menu_actions(window)
        pop_act, replay_act, fold_act = custom_acts[:3]
        if _find_action("pop out", "dock doodle") is None:
            if pop_act.shortcut().isEmpty() and not self._menu_has_shortcut(window, "Ctrl+Shift+3"):
                pop_act.setShortcut("Ctrl+Shift+3")
            _insert_action(pop_act)
        if _find_action("load replay", ".gteg") is None:
            _insert_action(replay_act)
        if _find_action("fold side panels") is None:
            _insert_action(fold_act)
        for extra_act in custom_acts[3:]:
            if _find_action(extra_act.text().lower()) is None:
                _insert_action(extra_act)

        if load_plugin_existing is None:
            if menu.actions() and not menu.actions()[-1].isSeparator():
                sep = menu.addSeparator()
                self._plugin_menu_actions.append(sep)
            load_act = QAction("Load Plugin (.py)…", window)
            load_act.triggered.connect(lambda _checked=False: self._open_external_plugin_dialog())
            menu.addAction(load_act)
            self._plugin_menu_actions.append(load_act)

    def _open_replay_from_menu(self) -> None:
        self.activate_page()
        if self.workspace is not None:
            self.workspace._open_replay_dialog()

    def _open_video_export_from_menu(self) -> None:
        self.activate_page()
        if self.workspace is not None:
            self.workspace._open_export_video_dialog()

    def _export_runs_csv_from_menu(self) -> None:
        self.activate_page()
        if self.workspace is not None:
            self.workspace._export_runs_csv_dialog()

    def _export_runs_json_from_menu(self) -> None:
        self.activate_page()
        if self.workspace is not None:
            self.workspace._export_runs_json_dialog()

    def _open_external_plugin_dialog(self) -> None:
        parent_win = getattr(self.viewer, "window_handle", None) or self.workspace
        path, _ = QFileDialog.getOpenFileName(
            parent_win,
            "Load Viewer Plugin (.py)",
            str(WORKSPACE_DIR),
            "Python Plugin (*.py)",
        )
        if not path:
            return
        try:
            self.load_external_plugin_file(Path(path))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(parent_win, "Could not load plugin", str(exc))

    def load_external_plugin_file(self, py_path: Path | str) -> Any:
        """Dynamically import and mount a `.py` plugin or plugin folder onto `ViewerWindow`."""
        if self.viewer is None or self.buffer is None:
            raise RuntimeError("DoodleJumpPlugin must be mounted before loading external plugins.")
        target = Path(py_path).resolve()
        self_paths = {
            Path(__file__).resolve(),
            Path(__file__).resolve().parent,
            (Path(__file__).resolve().parent / "plugin.json").resolve(),
            (WORKSPACE_DIR / "nf_doodle_plugin.py").resolve(),
            (WORKSPACE_DIR / "src" / "nf_doodle_plugin.py").resolve(),
        }
        if target in self_paths:
            self.activate_page()
            return self

        host = getattr(self.viewer, "plugin_host", None)
        if target.is_dir() and host is not None and callable(getattr(host, "load_plugin_folder", None)):
            return host.load_plugin_folder(target)
        if not target.is_file() or target.suffix.lower() != ".py":
            raise ValueError(f"Expected an existing .py plugin file, got: {target}")
        if host is not None and callable(getattr(host, "load_plugin_file", None)):
            return host.load_plugin_file(target)

        mod_name = f"_eeg_ext_plugin_{target.stem}_{abs(hash(str(target))) & 0xFFFFFFFF:08x}"
        spec = importlib.util.spec_from_file_location(mod_name, str(target))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {target}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise

        plugin_obj: Any = None
        factory = getattr(module, "create_plugin", None)
        if callable(factory):
            plugin_obj = factory()
        elif hasattr(module, "PLUGIN_ENTRY"):
            entry = getattr(module, "PLUGIN_ENTRY")
            plugin_obj = entry() if callable(entry) else entry
        else:
            for attr_name in dir(module):
                cand = getattr(module, attr_name)
                if isinstance(cand, type) and attr_name.endswith("Plugin") and callable(getattr(cand, "mount", None)):
                    plugin_obj = cand()
                    break
        if plugin_obj is None or not callable(getattr(plugin_obj, "mount", None)):
            raise ValueError(f"{target.name} does not expose create_plugin(), PLUGIN_ENTRY, or a *Plugin.mount(viewer, buffer) class.")

        plugin_obj.mount(self.viewer, self.buffer)
        self._loaded_external_plugins.append(plugin_obj)

        win_handle = getattr(self.viewer, "window_handle", None)
        if win_handle is not None and self._plugins_menu is not None:
            plug_title = str(getattr(plugin_obj, "name", None) or target.stem)
            already = any(
                plug_title.lower() in a.text().replace("&", "").lower()
                for a in _iter_menu_actions(self._plugins_menu)
            )
            if not already and callable(getattr(plugin_obj, "activate_page", None)):
                act = QAction(f"Open {plug_title}", win_handle)
                act.triggered.connect(lambda _checked=False, p=plugin_obj: p.activate_page())
                self._plugins_menu.addAction(act)
                self._plugin_menu_actions.append(act)

        if callable(getattr(plugin_obj, "activate_page", None)):
            plugin_obj.activate_page()
        return plugin_obj

    def _on_native_raw_frame(
        self, eeg_f32: np.ndarray, telemetry_f32: np.ndarray, arrival_mono_s: float,
        recorded_sample_index: Optional[int] = None, *_extra: Any, **_kwargs: Any,
    ) -> None:
        if not self._suppress_raw_tap and self.workspace is not None:
            self.workspace.enqueue_raw_frame(eeg_f32, telemetry_f32, arrival_mono_s, recorded_sample_index)

    def _reset_ws_tape(self, ws: Optional[DoodleJumpWorkspace]) -> None:
        if ws is None:
            return
        with ws._dsp_lock:
            ws._live_recorder_session = False
            ws._latest_rec_sample_idx = None
            if ws.tape.recording:
                ws.tape.end_recording()

    def _on_post_save_enrich(self, saved_path: Optional[Path | str]) -> Optional[Path]:
        self._active_tape_session_id = None
        claimed_ws = False
        rec_ctrl = getattr(self.viewer, "recording", None) if self.viewer is not None else None
        cur_worker = getattr(rec_ctrl, "worker", None) if rec_ctrl is not None else None
        with self._save_payload_lock:
            unmount_runner = self._pending_unmount_runner
            pending_w = self._resolve_pending_unmount_worker()
            self._pending_unmount_runner = None
            self._pending_unmount_worker_ref = None
            if (
                unmount_runner is not None
                and pending_w is not None
                and cur_worker is not None
                and cur_worker is not pending_w
            ):
                unmount_runner = None
            ws = self.workspace
            ws_has_session = bool(
                ws is not None and (ws.tape.recording or ws._live_recorder_session)
            )
            if unmount_runner is None and saved_path is not None and ws_has_session and Path(saved_path).is_file():
                self._enrich_claiming_tape = True
                claimed_ws = True
        if saved_path is None:
            self._last_enriched_gteg = None
            if unmount_runner is not None:
                unmount_runner(None)
            self._reset_ws_tape(ws)
            return None
        target = Path(saved_path)
        if not target.is_file():
            if unmount_runner is not None:
                unmount_runner(target)
            return target
        if unmount_runner is not None:
            try:
                enriched = unmount_runner(target)
            except Exception:
                _logger.exception("Post-save Doodle enrichment failed (unmount path) for %s", target)
                raise
            self._last_enriched_gteg = enriched
            return enriched
        if ws is None or not ws_has_session:
            return target
        try:
            enriched = ws.finalize_tape_on_save_worker(target)
        except Exception as exc:
            self._reset_ws_tape(ws)
            _logger.exception("Post-save Doodle enrichment failed for %s", target)
            ws.log_debug_event("RECORD_ERROR", f"enrich_failed path={target} error={exc}")
            raise
        finally:
            if claimed_ws:
                with self._save_payload_lock:
                    self._enrich_claiming_tape = False
        self._last_enriched_gteg = enriched
        return enriched

    def set_light(self, light: bool) -> None:
        is_light = bool(light)
        if self._popout_window is not None:
            self._popout_window.setPalette(material_palette(material_tokens(is_light)))
        if self.workspace is not None:
            self.workspace.set_light(is_light)

    def on_appearance_changed(self, light: Any = None) -> None:
        if isinstance(light, bool):
            self.set_light(light)
        else:
            self._sync_appearance()

    def _sync_appearance(self) -> None:
        if self.viewer is None or self.workspace is None:
            return
        light = bool(getattr(self.viewer, "light", False))
        self.set_light(light)

    def _get_recorded_samples(self) -> int:
        if self.buffer is None:
            return 0
        recorder = getattr(self.buffer, "recorder", None)
        if recorder is None:
            return 0
        return int(getattr(recorder, "sample_count", 0) or 0)

    def _on_first_live_frame(self) -> None:
        if self._auto_record_triggered or self._auto_record_path is None:
            return
        self._auto_record_triggered = True
        target = self._auto_record_path
        if not self._auto_record_overwrite and os.path.lexists(target):
            target = resolve_unique_gteg_path(target)
            self._auto_record_path = target
        try:
            started = self.start_recording_to(target, overwrite=self._auto_record_overwrite)
            if self.workspace is not None:
                if started:
                    self.workspace.log_debug_event("AUTO_RECORD_START", f"path={target}")
                    self.workspace.status_note.setText(f"Auto-recording live session -> {target.name}")
                else:
                    self.workspace.log_debug_event("AUTO_RECORD_SKIPPED", f"path={target}")
        except Exception as exc:  # noqa: BLE001
            if self.workspace is not None:
                self.workspace.log_debug_event("AUTO_RECORD_ERROR", str(exc))
                self.workspace.status_note.setText(f"Auto-record failed: {exc}")

    def _on_recording_sealed(self, reason: str = "") -> None:
        if self.workspace is not None:
            self.workspace.on_recording_sealed(reason)

    def _on_recording_settled(self, ok: bool) -> None:
        if self.workspace is not None:
            self.workspace._saving_sealed = False
            recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
            if not ok and not getattr(recorder, "pending", False):
                with self.workspace._dsp_lock:
                    self.workspace._live_recorder_session = False
                    self.workspace._latest_rec_sample_idx = None
                if self.workspace.tape.recording:
                    self.workspace.tape.end_recording()
            self.workspace.replay_button.setEnabled(not self.workspace._is_host_recording_busy())
            self.workspace._sync_record_state_ui()
            self.workspace.log_debug_event(
                "RECORD_SETTLED", f"ok={bool(ok)} path={self._last_enriched_gteg}"
            )

    def on_connection_failed(self, message: str) -> None:
        """Log Bluetooth disconnection/error and save any pending live recording cleanly."""
        msg, ws = str(message or "Unknown Bluetooth error"), self.workspace
        in_replay = bool(
            (ws is not None and ws.replay_mode)
            or getattr(self.viewer, "replay_mode", False)
            or getattr(self.buffer, "is_replay", False)
        )
        if ws is not None:
            ws.log_debug_event("BT_ERROR", msg)
            if not in_replay:
                ws._bt_error_active = True
                with ws._dsp_lock:
                    ws.drain_raw_queue(update_engine=False)
                    now_mono = time.monotonic()
                    drop_status = ArtifactStatus(
                        signal_ok=False, reason=f"Bluetooth disconnected: {msg}", category="dropout",
                        posterior_ptp_uv=None, accel_mag_g=None, gyro_mag_dps=None,
                        tilt_deg=float(getattr(ws.engine, "tilt_deg", 0.0)), tilt_steer=0.0,
                        neutral_calibrated=False, mono_s=now_mono, raw_ptp_uv=None, guard_mode=ws.guard.guard_mode,
                    )
                    ws._last_status = drop_status
                    if ws.engine.state == "playing":
                        ws.tape.record_events(ws.engine.apply_signal_status(
                            drop_status, now_mono, recorded_sample_index=ws._latest_rec_sample_idx
                        ))
                ws.status_note.setText(f"Bluetooth error: {msg} — click Reconnect or Open simulation")
        rec_ctrl = getattr(self.viewer, "recording", None) if self.viewer is not None else None
        recorder = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        if recorder is None or not getattr(recorder, "pending", False):
            return
        if rec_ctrl is not None:
            finish_fn = getattr(rec_ctrl, "finish", None)
            if getattr(rec_ctrl, "worker", None) is None and not getattr(rec_ctrl, "save_failed", False) and callable(finish_fn):
                try:
                    try:
                        finish_fn(reason="headset_disconnected")
                    except TypeError:
                        finish_fn()
                except Exception as exc:  # noqa: BLE001
                    if ws is not None: ws.log_debug_event("RECORD_ERROR", str(exc))
        elif callable(stop_fn := getattr(recorder, "stop", None)):
            try:
                stop_fn()
            except Exception as exc:  # noqa: BLE001
                if ws is not None: ws.log_debug_event("RECORD_ERROR", str(exc))

    def _trigger_viewer_record(self) -> None:
        if self.viewer is None:
            return
        rec_ctrl = getattr(self.viewer, "recording", None)
        if rec_ctrl is None:
            return
        recorder = getattr(rec_ctrl, "recorder", None) or getattr(self.buffer, "recorder", None)
        if recorder is not None and getattr(recorder, "recording", False):
            return
        set_in = getattr(rec_ctrl, "set_input_available", None)
        if callable(set_in) and not getattr(rec_ctrl, "has_input", True):
            if bool(getattr(self.viewer, "simulated", False)) or (
                self.workspace is not None and self.workspace._valid_rx_frame_count > 0
            ):
                try:
                    set_in(True)
                except Exception:  # noqa: BLE001
                    pass
        activate_fn = getattr(rec_ctrl, "activate", None)
        if callable(activate_fn):
            try:
                activate_fn()
            except Exception as exc:  # noqa: BLE001
                if self.workspace is not None:
                    self.workspace.log_debug_event("RECORD_ERROR", str(exc))

    def _toggle_viewer_record(self) -> None:
        """Start or stop host `.gteg` recording when Doodle's Record button is clicked."""
        if self.viewer is None:
            return
        rec_ctrl = getattr(self.viewer, "recording", None)
        recorder = (
            getattr(rec_ctrl, "recorder", None)
            if rec_ctrl is not None
            else getattr(self.buffer, "recorder", None)
        ) or getattr(self.buffer, "recorder", None)
        if recorder is not None and (getattr(recorder, "recording", False) or getattr(recorder, "pending", False)):
            if (
                rec_ctrl is not None
                and bool(getattr(rec_ctrl, "save_failed", False))
                and callable(getattr(rec_ctrl, "activate", None))
            ):
                try:
                    rec_ctrl.activate()
                except Exception as exc:  # noqa: BLE001
                    if self.workspace is not None:
                        self.workspace.log_debug_event("RECORD_ERROR", str(exc))
                return
            if rec_ctrl is not None and callable(getattr(rec_ctrl, "finish", None)):
                try:
                    rec_ctrl.finish()
                    return
                except Exception as exc:  # noqa: BLE001
                    if self.workspace is not None:
                        self.workspace.log_debug_event("RECORD_ERROR", str(exc))
                    return
            stop_fn = getattr(recorder, "stop", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception as exc:  # noqa: BLE001
                    if self.workspace is not None:
                        self.workspace.log_debug_event("RECORD_ERROR", str(exc))
            return
        self._trigger_viewer_record()

    def start_recording_to(self, path: Path | str, *, overwrite: bool = False) -> bool:
        """Programmatically start the mounted viewer's `RawRecorder` to ``path``."""
        if self.buffer is None:
            return False
        recorder = getattr(self.buffer, "recorder", None)
        if recorder is None:
            return False
        if getattr(recorder, "recording", False):
            return True
        if getattr(recorder, "pending", False):
            return False

        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        rec_ctrl = getattr(self.viewer, "recording", None) if self.viewer is not None else None

        start_to_fn = getattr(rec_ctrl, "start_to", None) if rec_ctrl is not None else None
        if callable(start_to_fn):
            set_input_fn = getattr(rec_ctrl, "set_input_available", None)
            if callable(set_input_fn) and not getattr(rec_ctrl, "has_input", True):
                try:
                    set_input_fn(True)
                except Exception:  # noqa: BLE001
                    pass
            try:
                result = start_to_fn(dest, overwrite=overwrite)
            except TypeError:
                result = start_to_fn(dest)
            if bool(result) or getattr(recorder, "recording", False):
                self._notify_recording_started(dest, None)
                return True

        simulated = bool(getattr(self.viewer, "simulated", False))
        test_signal = bool(getattr(self.viewer, "test_signal", False))
        serial = rec_ctrl.source.get("serial") if rec_ctrl is not None and isinstance(getattr(rec_ctrl, "source", None), dict) else None
        try:
            recorder.start(dest, simulated=simulated, test_signal=test_signal, serial=serial, overwrite=overwrite)
        except Exception as exc:  # noqa: BLE001
            if self.workspace is not None:
                self.workspace.log_debug_event("RECORD_ERROR", f"path={dest} error={exc}")
            raise

        if rec_ctrl is not None:
            for attr_n, call_args in (
                ("_show_action", ("stop.fill", "Stop and save recording")),
                ("_status", ("Recording", str(dest))),
                ("set_input_available", (True,)),
            ):
                fn = getattr(rec_ctrl, attr_n, None)
                if callable(fn):
                    try:
                        fn(*call_args)
                    except Exception:  # noqa: BLE001
                        pass
        return True

    def activate_page(self) -> None:
        """Show and focus the Doodle Jump workspace (docked in viewer or popped out)."""
        if self.workspace is None:
            return
        if self._popout_window is not None and self._popout_window.isVisible():
            self._popout_window.raise_()
            self._popout_window.activateWindow()
            self.workspace.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
            return

        if self.viewer is not None:
            pages = getattr(self.viewer, "pages", None)
            if pages is not None:
                if pages.indexOf(self.workspace) < 0:
                    pages.addWidget(self.workspace)
                pages.setCurrentWidget(self.workspace)
            for target_obj, m_name, m_args in (
                (getattr(self.viewer, "gain_panel", None), "hide", ()),
                (getattr(self.viewer, "count", None), "setText", (self.name,)),
            ):
                fn = getattr(target_obj, m_name, None) if target_obj is not None else None
                if callable(fn):
                    try:
                        fn(*m_args)
                    except Exception:  # noqa: BLE001
                        pass
            self._sync_appearance()
            self._sync_segment_button()

        self.workspace.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def pop_out(self) -> Optional[QMainWindow]:
        """Reparent workspace into a companion `QMainWindow` without dropping EEG tap or recording."""
        if not self._mounted or self.workspace is None:
            return None
        if self._popout_window is not None:
            self._popout_window.show()
            self._popout_window.raise_()
            return self._popout_window

        if self.viewer is not None:
            pages = getattr(self.viewer, "pages", None)
            if pages is not None and pages.indexOf(self.workspace) >= 0:
                was_current = pages.currentWidget() is self.workspace
                pages.removeWidget(self.workspace)
                if was_current:
                    if getattr(self.viewer, "montage", None) is not None:
                        pages.setCurrentWidget(self.viewer.montage)
                    upd_sel = getattr(self.viewer, "update_selection", None)
                    if callable(upd_sel):
                        try:
                            upd_sel()
                        except Exception:  # noqa: BLE001
                            pass
            self._sync_segment_button()

        win = _PopoutWindow(on_close_callback=self.dock_in_viewer)
        is_light = bool(getattr(self.viewer, "light", False)) if self.viewer is not None else self.workspace.light
        win.setPalette(material_palette(material_tokens(is_light)))
        self._popout_window = win
        self.workspace.setParent(win)
        win.setCentralWidget(self.workspace)
        self.workspace.set_popout_state(True)
        self.set_light(is_light)
        win.show()
        self.workspace.show()
        self.workspace.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        return win

    def dock_in_viewer(self) -> None:
        """Reparent workspace cleanly back into `viewer.pages` without losing live state."""
        if not self._mounted or self.workspace is None:
            return
        win = self._popout_window
        self._popout_window = None
        if win is not None:
            win._closing_for_dock = True
            win._on_close_callback = None
            win.takeCentralWidget()
            if not getattr(win, "_in_close_event", False):
                win.close()
            win.deleteLater()

        self.workspace.set_popout_state(False)
        if self.viewer is not None:
            pages = getattr(self.viewer, "pages", None)
            if pages is not None:
                if pages.indexOf(self.workspace) < 0:
                    pages.addWidget(self.workspace)
                pages.setCurrentWidget(self.workspace)
            self._sync_appearance()
            self._sync_segment_button()
        self.workspace.show()
        self.workspace.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _close_popout_for_unmount(self) -> None:
        """Tear down `_popout_window` directly on unload/unmount without flashing into `viewer.pages`."""
        win = self._popout_window
        self._popout_window = None
        if win is not None:
            win._closing_for_dock = True
            win._on_close_callback = None
            win.takeCentralWidget()
            win.hide()
            win.close()
            win.deleteLater()
        if self.workspace is not None:
            self.workspace.hide()
            self.workspace.set_popout_state(False)

    def toggle_popout(self) -> None:
        if self._popout_window is not None:
            self.dock_in_viewer()
        else:
            self.pop_out()

    def _restore_viewer_replay_overrides(self) -> None:
        if self.viewer is not None:
            if self._orig_viewer_simulated is not None and hasattr(self.viewer, "simulated"):
                self.viewer.simulated = self._orig_viewer_simulated
            if self._orig_viewer_replay_mode is not None:
                set_rep = getattr(self.viewer, "set_replay_mode", None)
                if callable(set_rep):
                    try:
                        set_rep(self._orig_viewer_replay_mode)
                    except Exception:  # noqa: BLE001
                        pass
                elif hasattr(self.viewer, "replay_mode"):
                    self.viewer.replay_mode = self._orig_viewer_replay_mode
        self._orig_viewer_simulated = None
        self._orig_viewer_replay_mode = None

    def _on_workspace_replay_mode_changed(self, active: bool) -> None:
        if not active:
            self._restore_viewer_replay_overrides()

    # --- Deterministic Offscreen Archive Seeking (Authentic ViewerWindow + DoodleJumpWorkspace UI) ---

    def set_deterministic_render_mode(self, enabled: bool) -> None:
        """Stop internal viewer & workspace QTimers so offscreen frame-stepping is 100% deterministic."""
        flag = bool(enabled)
        self._deterministic_render_mode = flag
        if self.viewer is not None:
            v_timer = getattr(self.viewer, "timer", None)
            if v_timer is not None:
                if flag:
                    self._viewer_timer_was_active = bool(v_timer.isActive())
                    v_timer.stop()
                elif self._viewer_timer_was_active and not v_timer.isActive():
                    v_timer.start()
        if self.workspace is not None:
            self.workspace.set_deterministic_render_mode(flag)

    def _reset_display_sink_for_render(self) -> None:
        buf = self.buffer
        if buf is None:
            return
        lock = getattr(buf, "_lock", None)
        reset_fn = getattr(buf, "_reset_history", None)
        if lock is not None and callable(reset_fn):
            with lock:
                buf._last_device_scan = None
                buf._aux = None
                reset_fn()
                if hasattr(buf, "_revision"):
                    buf._revision += 1
        elif callable(reset_fn):
            reset_fn()
        self._render_last_sample_idx = 0

    def load_replay_session(
        self,
        session: GtegSession,
        path: Optional[Path | str] = None,
    ) -> GtegSession:
        """Sync mounted `DoodleJumpWorkspace` into host replay for `.bdf`, `.edf`, `.gteg`, or `.csv`."""
        if not self._mounted or self.workspace is None:
            raise RuntimeError("Mount DoodleJumpPlugin before load_replay_session.")
        return self.workspace.load_replay_session(session, path=path)

    def load_replay_gteg(self, gteg_path: Path | str) -> GtegSession:
        """Load a `.gteg`, `.bdf`, `.edf`, or `.csv` recording onto the mounted workspace."""
        if not self._mounted or self.workspace is None:
            raise RuntimeError("Mount DoodleJumpPlugin before load_replay_gteg.")
        return self.workspace.load_replay_gteg(gteg_path)

    def load_archive_for_render(
        self,
        session: GtegSession | Path | str,
        *,
        path: Optional[Path | str] = None,
    ) -> GtegSession:
        """Prepare mounted `ViewerWindow` + `DoodleJumpWorkspace` for authentic `.gteg` frame rendering."""
        if not self._mounted or self.workspace is None:
            raise RuntimeError("Mount DoodleJumpPlugin onto (viewer, buffer) before load_archive_for_render.")
        self.set_deterministic_render_mode(True)
        sess = self.workspace.load_archive_for_render(session, path=path, show_replay_bar=False)
        timeline = self.workspace._archive_timeline

        if self.viewer is not None:
            if self._orig_viewer_simulated is None and hasattr(self.viewer, "simulated"):
                self._orig_viewer_simulated = bool(self.viewer.simulated)
            if self._orig_viewer_replay_mode is None and hasattr(self.viewer, "replay_mode"):
                self._orig_viewer_replay_mode = bool(self.viewer.replay_mode)
            if hasattr(self.viewer, "simulated") and timeline is not None:
                self.viewer.simulated = timeline.source_mode != "live_bluetooth"
            set_rep = getattr(self.viewer, "set_replay_mode", None)
            if callable(set_rep):
                set_rep(True)
            else:
                self.viewer.replay_mode = True

        self._reset_display_sink_for_render()
        if not self.is_popped_out:
            self.activate_page()
        self.seek_archive_time(0.0)
        return sess

    def seek_archive_time(self, t_rel_s: float) -> dict[str, Any]:
        """Advance or scrub both `ViewerWindow` (`DisplaySink` + inspector) and `DoodleJumpWorkspace` to ``t_rel_s``."""
        if self.workspace is None or self.workspace._archive_timeline is None:
            raise RuntimeError("Call load_archive_for_render(session) before seek_archive_time(t_rel_s).")
        timeline = self.workspace._archive_timeline
        info = self.workspace.seek_archive_time(t_rel_s)

        buf = self.buffer
        step_fn = getattr(buf, "step", None) if buf is not None else None
        if callable(step_fn) and timeline.n_samples > 0:
            s_idx = int(info["sample_index"])
            end_idx = max(0, min(timeline.n_samples, s_idx + 1))
            max_catchup = int(round(12.0 * timeline.fs_hz))
            if end_idx < self._render_last_sample_idx:
                self._reset_display_sink_for_render()
            if end_idx - self._render_last_sample_idx > max_catchup:
                self._reset_display_sink_for_render()
                self._render_last_sample_idx = max(0, end_idx - max_catchup)

            if end_idx > self._render_last_sample_idx:
                i0 = self._render_last_sample_idx
                rec_obj = getattr(buf, "recorder", None)
                orig_rec_cap = getattr(rec_obj, "capture", None) if rec_obj is not None else None
                self._suppress_raw_tap = True
                if rec_obj is not None and callable(orig_rec_cap):
                    rec_obj.capture = lambda *_a, **_k: None  # type: ignore[method-assign]
                try:
                    for c0 in range(i0, end_idx, 250):
                        eeg_chunk, tel_chunk = timeline.slice_canonical_frame(c0, min(end_idx, c0 + 250))
                        step_fn({"eeg": eeg_chunk, "telemetry": tel_chunk})
                finally:
                    if rec_obj is not None and orig_rec_cap is not None:
                        rec_obj.capture = orig_rec_cap  # type: ignore[method-assign]
                    self._suppress_raw_tap = False
                self._render_last_sample_idx = end_idx

        if self.viewer is not None:
            if hasattr(self.viewer, "_quality_checked_at"):
                self.viewer._quality_checked_at = -math.inf
            refresh_fn = getattr(self.viewer, "refresh", None)
            if callable(refresh_fn):
                try:
                    refresh_fn(force=True)
                except TypeError:
                    refresh_fn()
            badge_txt = self.workspace._current_replay_badge_text()
            stream_lbl = getattr(self.viewer, "stream", None)
            if stream_lbl is not None and callable(getattr(stream_lbl, "setText", None)):
                stream_lbl.setText(badge_txt)
                if callable(getattr(stream_lbl, "setProperty", None)):
                    stream_lbl.setProperty("tone", "replay")
                    st = stream_lbl.style() if callable(getattr(stream_lbl, "style", None)) else None
                    if st is not None:
                        st.unpolish(stream_lbl)
                        st.polish(stream_lbl)
                if hasattr(self.viewer, "_last_reading"):
                    colors = getattr(self.viewer, "colors", None)
                    self.viewer._last_reading = (
                        (badge_txt, colors["label"])
                        if isinstance(colors, dict) and "label" in colors
                        else None
                    )
            pages = getattr(self.viewer, "pages", None)
            count_lbl = getattr(self.viewer, "count", None)
            if pages is not None and pages.currentWidget() is self.workspace and count_lbl is not None and callable(getattr(count_lbl, "setText", None)):
                count_lbl.setText(f"{self.name} · {badge_txt}")

        return info

    def unmount(self) -> None:
        """Cleanly detach plugin, restore wrapped methods, and close any pop-out window."""
        if not self._mounted:
            return
        if self.workspace is not None:
            self.workspace.restore_host_inspector_if_needed()
        while self._loaded_external_plugins:
            ext = self._loaded_external_plugins.pop()
            if callable(getattr(ext, "unmount", None)):
                try:
                    ext.unmount()
                except Exception:  # noqa: BLE001
                    pass
        if self._popout_window is not None:
            self._close_popout_for_unmount()
        if self._deterministic_render_mode:
            self.set_deterministic_render_mode(False)
        self._restore_viewer_replay_overrides()

        rec_ctrl_unmount = getattr(self.viewer, "recording", None) if self.viewer is not None else None
        recorder_unmount = getattr(self.buffer, "recorder", None) if self.buffer is not None else None
        cur_worker_unmount = getattr(rec_ctrl_unmount, "worker", None) if rec_ctrl_unmount is not None else None
        save_inflight = bool(cur_worker_unmount is not None)
        rec_pending = bool(
            recorder_unmount is not None
            and (getattr(recorder_unmount, "recording", False) or getattr(recorder_unmount, "pending", False))
        )
        if rec_pending or save_inflight:
            flush_buffer_raw_listeners(self.buffer, timeout=2.0)

        captured_for_legacy: Optional[tuple[dict[str, Any], dict[str, Any]]] = None
        with self._save_payload_lock:
            self._pending_unmount_runner = None
            self._pending_unmount_worker_ref = None
        if self.workspace is not None:
            self.workspace._unbind_host_replay()
            if rec_pending or save_inflight:
                with self._save_payload_lock:
                    if not self._enrich_claiming_tape and (
                        self.workspace.tape.recording or self.workspace._live_recorder_session
                    ):
                        captured = self.workspace.capture_immutable_save_payload(stop_event_phase="GAME_PLUGIN_UNMOUNT")
                        p_ref = weakref.ref(self)
                        cb = lambda out_p: setattr(p_ref(), "_last_enriched_gteg", out_p) if p_ref() is not None else None
                        if self._used_native_enricher and rec_ctrl_unmount is not None:
                            runner_holder: list[Any] = [None]

                            def _clear_exhausted_runner() -> None:
                                p_obj = p_ref()
                                if p_obj is None:
                                    return
                                with p_obj._save_payload_lock:
                                    if p_obj._pending_unmount_runner is runner_holder[0]:
                                        p_obj._pending_unmount_runner = None
                                        p_obj._pending_unmount_worker_ref = None

                            runner = make_doodle_unmount_enricher(
                                rec_ctrl_unmount,
                                captured[0],
                                captured[1],
                                on_enriched=cb,
                                on_exhausted=_clear_exhausted_runner,
                            )
                            runner_holder[0] = runner
                            if save_inflight and cur_worker_unmount is not None:
                                self._pending_unmount_runner = runner
                                try:
                                    self._pending_unmount_worker_ref = weakref.ref(cur_worker_unmount)
                                except TypeError:
                                    self._pending_unmount_worker_ref = cur_worker_unmount
                        else:
                            captured_for_legacy = captured

        if self.buffer is not None:
            if self._used_native_listener and callable(getattr(self.buffer, "remove_raw_listener", None)):
                try:
                    self.buffer.remove_raw_listener(self._on_native_raw_frame)
                except Exception:  # noqa: BLE001
                    pass
            recorder = getattr(self.buffer, "recorder", None)
            if recorder is not None:
                if self._orig_capture is not None and getattr(recorder, "capture", None) is self._wrapped_capture_ref:
                    recorder.capture = self._orig_capture  # type: ignore[method-assign]
                if self._orig_start is not None and getattr(recorder, "start", None) is self._wrapped_start_ref:
                    recorder.start = self._orig_start  # type: ignore[method-assign]
                if self._orig_stop is not None and getattr(recorder, "stop", None) is self._wrapped_stop_ref:
                    if captured_for_legacy is not None and not self._used_native_enricher:
                        p_ref = weakref.ref(self)
                        install_legacy_deferred_stop(
                            recorder, self._orig_stop, captured_for_legacy[0], captured_for_legacy[1],
                            on_enriched=lambda out_p: setattr(p_ref(), "_last_enriched_gteg", out_p) if p_ref() is not None else None,
                        )
                    else:
                        recorder.stop = self._orig_stop  # type: ignore[method-assign]

        if self.viewer is not None:
            pages = getattr(self.viewer, "pages", None)
            rec_ctrl = getattr(self.viewer, "recording", None)
            for flag_attr, obj, sig_name, slot in (
                ("_pages_signal_connected", pages, "currentChanged", self._on_viewer_page_changed),
                ("_recording_started_connected", rec_ctrl, "recordingStarted", self._on_native_recording_started),
                ("_recording_sealed_connected", rec_ctrl, "recordingSealed", self._on_recording_sealed),
                ("_settled_connected", rec_ctrl, "settled", self._on_recording_settled),
            ):
                if getattr(self, flag_attr) and obj is not None and hasattr(obj, sig_name):
                    try:
                        getattr(obj, sig_name).disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
                    setattr(self, flag_attr, False)
            for enabled, obj, m_name, m_arg in (
                (self._used_native_enricher, rec_ctrl, "unregister_post_save_enricher", self._on_post_save_enrich),
                (self._used_native_register_plugin, self.viewer, "unregister_plugin", self),
            ):
                fn = getattr(obj, m_name, None) if (enabled and obj is not None) else None
                if callable(fn):
                    try:
                        fn(m_arg)
                    except Exception:  # noqa: BLE001
                        pass
            if self._orig_apply_appearance is not None and getattr(self.viewer, "apply_appearance", None) is self._wrapped_apply_ref:
                self.viewer.apply_appearance = self._orig_apply_appearance  # type: ignore[method-assign]
            if self._plugins_menu is not None:
                for act in self._plugin_menu_actions:
                    try:
                        self._plugins_menu.removeAction(act)
                        act.deleteLater()
                    except Exception:  # noqa: BLE001
                        pass
                if self._plugins_menu_created and not self._plugins_menu.actions():
                    win_handle = getattr(self.viewer, "window_handle", None)
                    menubar = win_handle.menuBar() if win_handle is not None else None
                    if menubar is not None:
                        try:
                            menubar.removeAction(self._plugins_menu.menuAction())
                        except Exception:  # noqa: BLE001
                            pass
            for act in self._custom_menu_actions:
                try:
                    act.deleteLater()
                except Exception:  # noqa: BLE001
                    pass
            self._plugin_menu_actions.clear()
            self._custom_menu_actions.clear()
            self._fold_panels_action = None
            self._plugins_menu = self._menu_action = None
            self._plugins_menu_created = False
            for btn_attr in ("_segment_button", "_footer_button"):
                btn_obj = getattr(self, btn_attr, None)
                if btn_obj is not None:
                    btn_obj.setParent(None)
                    btn_obj.deleteLater()
                    setattr(self, btn_attr, None)
            if pages is not None and self.workspace is not None and pages.indexOf(self.workspace) >= 0:
                pages.removeWidget(self.workspace)

        if self.workspace is not None:
            self.workspace._tick_timer.stop()
            self.workspace.shutdown_background_tasks()
            for surface in (
                getattr(self.workspace, "side_container", None),
                self.workspace.alpha_hud,
                self.workspace.controls_card,
                getattr(self.workspace, "runs_card", None),
                self.workspace.replay_bar,
            ):
                surf_timer = getattr(surface, "_timer", None) if surface is not None else None
                if surf_timer is not None and callable(getattr(surf_timer, "stop", None)):
                    surf_timer.stop()
            self.workspace.close_debug_log()
            self.workspace.setParent(None)
            self.workspace.deleteLater()
            self.workspace = None

        self._orig_capture = self._orig_start = self._orig_stop = self._orig_apply_appearance = None
        self._wrapped_capture_ref = self._wrapped_start_ref = self._wrapped_stop_ref = self._wrapped_apply_ref = None
        self._used_native_listener = self._used_native_enricher = self._used_native_register_plugin = False
        self._recording_started_connected = self._recording_sealed_connected = self._settled_connected = self._suppress_raw_tap = self._mounted = False
        self._active_tape_session_id = self.viewer = self.buffer = None
        self._render_last_sample_idx = 0


PLUGIN_ENTRY = DoodleJumpPlugin


def create_plugin(
    *, log_dir: Optional[Path | str] = None, auto_record_path: Optional[Path | str] = None,
    guard_mode: str = "dry_cap", sensitivity: str = "balanced", frame_size: int = 10,
    overwrite: bool = False, **_ignored_kwargs: Any,
) -> DoodleJumpPlugin:
    """Standard plugin factory entrypoint for `ViewerWindow` / `gtec-Unicorn-Studio.app` discovery."""
    return DoodleJumpPlugin(
        log_dir=log_dir, auto_record_path=auto_record_path,
        guard_mode=guard_mode, sensitivity=sensitivity, frame_size=frame_size,
        overwrite=bool(overwrite),
    )


__all__ = ["DoodleJumpPlugin", "PLUGIN_ENTRY", "PLUGIN_MANIFEST", "_PopoutWindow", "create_plugin"]
