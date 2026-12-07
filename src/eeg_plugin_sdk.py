#!/usr/bin/env python3
"""Reusable Zero-Import Lazy Plugin SDK for gtec-Unicorn Studio (g.tec Unicorn Hybrid Black).

Top-level imports are 100% pure Python stdlib (`0` `PySide6`, `0` `scipy`, `0` `numpy`
imports at module load) so catalog discovery (`PluginMetadata`, `normalize_plugin_id`,
`inspect_plugin_metadata`, `discover_plugin_catalog`, `load_plugin_from_metadata`)
runs with zero GUI or DSP startup overhead.

Qt lifecycle classes (`ViewerPlugin`, `BaseViewerPlugin`), streaming/archive helpers
(`RawStreamSubscription`, `RecordingEnricherSubscription`, `enrich_gteg_manifest_key`),
and validated neurofeedback DSP building blocks (`eeg_nf_dsp.*`) are resolved lazily
on first attribute access via PEP-562 module `__getattr__`.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import struct
import sys
import time
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QWidget
    from eeg_nf_dsp import (
        FS_HZ, HOP_SAMPLES, MOTOR_CORTEX_INDICES, POSTERIOR_INDICES, POSTERIOR_LABELS,
        UNICORN_CHANNEL_INDEX, UNICORN_CHANNEL_NAMES, VALID_CHANNEL_MODES, VALID_GUARD_MODES,
        WIN_SAMPLES, AlphaEstimate, ArtifactAndTiltGuard, ArtifactStatus, BandEstimate,
        BaselineCalibrator, CalibrationResult, MultiChannelBandTracker, NodeQualityMetrics,
        PosteriorAlphaTracker, alpha_power_uv2, band_power_uv2, compute_max_raw_ptp_uv_from_raw,
        count_dropout_resets_from_raw, evaluate_channel_quality, resolve_channel_index,
    )

_SDK_DIR = Path(__file__).resolve().parent
_REPO_ROOT = (
    _SDK_DIR.parent
    if _SDK_DIR.name == "src" and (_SDK_DIR.parent / "plugins").is_dir()
    else _SDK_DIR
)
if str(_SDK_DIR) not in sys.path:
    sys.path.insert(0, str(_SDK_DIR))

from eeg_plugin_catalog import (  # noqa: E402
    AUTO_SHORTCUT_POOL,
    BASE_PLACEHOLDERS as BASE_PLUGIN_PLACEHOLDERS,
    PluginMetadata as _CatalogPluginMetadata,
    PluginModuleLoader,
    PluginSharedStore,
    _compact_label_from_parts,
    apply_metadata_defaults,
    coerce_plugin_metadata,
    discover_plugin_catalog as _catalog_discover,
    inspect_plugin_metadata as _catalog_inspect,
    is_plugin_metadata,
    normalize_plugin_id,
    package_tree_stamp as _package_tree_stamp,
    resolve_plugin_from_module,
)

# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Metadata, Zero-Import AST/JSON Inspection & Hot-Reload Loader
#    (Delegated to `eeg_plugin_catalog` for zero duplication with `eeg_plugin_host`)
# ---------------------------------------------------------------------------


def _default_segment_label(name: str, fallback_id: str = "", short_name: str = "") -> str:
    return _compact_label_from_parts(None, short_name, name or fallback_id)


@dataclass(frozen=True)
class PluginMetadata(_CatalogPluginMetadata):
    """Declarative plugin descriptor discovered without importing plugin code."""


def _to_sdk_metadata(meta: _CatalogPluginMetadata) -> PluginMetadata:
    if isinstance(meta, PluginMetadata):
        return meta
    return PluginMetadata(
        id=meta.id, name=meta.name, segment_label=meta.segment_label, menu_title=meta.menu_title,
        shortcut=meta.shortcut, order=meta.order, version=meta.version, description=meta.description,
        source_path=meta.source_path, entrypoint=meta.entrypoint,
    )


DEFAULT_UNICORN_CHANNELS: tuple[str, ...] = (
    "Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"
)


@dataclass
class PluginContext:
    """Host references passed to ``BaseViewerPlugin.create_widget(ctx)`` on mount."""

    viewer: Any
    buffer: Any
    window: Any
    recording: Any
    light: bool
    channel_names: tuple[str, ...] = DEFAULT_UNICORN_CHANNELS
    sample_rate_hz: float = 250.0
    shared_state: Any = None


def inspect_plugin_metadata(path: Path | str) -> Optional[PluginMetadata]:
    """Inspect a plugin `.py` module or `<folder>/plugin.json` package WITHOUT importing it."""
    meta = _catalog_inspect(path, strict=False)
    return _to_sdk_metadata(meta) if meta is not None else None


def discover_plugin_catalog(
    *, base_dir: Optional[Path] = None, extra_dirs: Path | str | Iterable[Path | str] = (),
    env_dirs: Optional[str] = None, reserved_shortcuts: Iterable[str] = (),
    normalize_shortcut: Optional[Callable[[str], str]] = None,
) -> tuple[PluginMetadata, ...]:
    """Scan `<dir>/<pkg>/plugin.json`, `<dir>/*.py`, and legacy `*_plugin.py` with zero imports."""
    found = _catalog_discover(
        base_dir=(base_dir or _REPO_ROOT), extra_dirs=extra_dirs, env_dirs=env_dirs,
        reserved_shortcuts=reserved_shortcuts, normalize_shortcut=normalize_shortcut,
    )
    return tuple(_to_sdk_metadata(m) for m in found)


_SDK_LOADERS: dict[Path, PluginModuleLoader] = {}
_SDK_LOAD_WALL_NS: int = time.time_ns()


def _get_sdk_loader(base_dir: Optional[Path] = None) -> PluginModuleLoader:
    root = (base_dir or _REPO_ROOT).expanduser().resolve()
    loader = _SDK_LOADERS.get(root)
    if loader is None:
        loader = PluginModuleLoader(base_dir=root)
        _SDK_LOADERS[root] = loader
    return loader


def clear_plugin_loader_cache() -> None:
    """Clear cached file/package stamps so the next load re-reads from disk."""
    for loader in _SDK_LOADERS.values():
        loader.clear_cache()


def _preimported_file_is_stale(py_path: Path, stamp: tuple[int, int]) -> bool:
    """Detect whether an already-imported `.py` file was edited on disk before loader cache seeded."""
    try:
        pyc_str = importlib.util.cache_from_source(str(py_path))
        pyc_path = Path(pyc_str)
        if pyc_path.is_file():
            hdr = pyc_path.read_bytes()[:16]
            if len(hdr) >= 16 and struct.unpack("<I", hdr[4:8])[0] == 0:
                pyc_mtime, pyc_size = struct.unpack("<II", hdr[8:16])
                cur_mtime = (stamp[0] // 1_000_000_000) & 0xFFFFFFFF
                cur_size = stamp[1] & 0xFFFFFFFF
                return bool(
                    pyc_mtime != cur_mtime
                    or pyc_size != cur_size
                    or stamp[0] > pyc_path.stat().st_mtime_ns
                )
    except Exception:
        pass
    return stamp[0] > _SDK_LOAD_WALL_NS


def _unlink_stale_pyc(py_path: Path) -> None:
    try:
        pyc_str = importlib.util.cache_from_source(str(py_path))
        if pyc_str:
            Path(pyc_str).unlink(missing_ok=True)
    except Exception:
        pass


def load_plugin_module(
    meta_or_path: Any,
    *,
    entrypoint: str = "",
    base_dir: Optional[Path] = None,
) -> tuple[Any, str]:
    """Import the module for ``meta_or_path`` (with ``st_mtime_ns`` hot-reload) and return ``(module, attr_hint)``."""
    if is_plugin_metadata(meta_or_path):
        cmeta = coerce_plugin_metadata(meta_or_path)
        if cmeta.source_path is None:
            raise ValueError(f"PluginMetadata {cmeta.id!r} has no source_path")
        src = Path(cmeta.source_path).expanduser().resolve()
        ep = str(entrypoint or cmeta.entrypoint or "create_plugin").strip()
    else:
        src = Path(meta_or_path).expanduser().resolve()
        ep = str(entrypoint or "").strip()

    if src.is_file() and src.name == "plugin.json":
        src = src.parent
    mod_part, attr_part = ([s.strip() for s in ep.split(":", 1)] if ":" in ep else ("", ep))
    loader = _get_sdk_loader(base_dir)

    if src.is_dir():
        tree_stamp = _package_tree_stamp(src)
        prior_stamp = loader._pkg_stamps.get(src)
        stale_pre = prior_stamp is None and any(
            _preimported_file_is_stale(src / rel_p, (mt, sz)) for rel_p, mt, sz in tree_stamp
        )
        if (prior_stamp is not None and prior_stamp != tree_stamp) or stale_pre:
            for rel_p, _, _ in tree_stamp:
                _unlink_stale_pyc(src / rel_p)
            importlib.invalidate_caches()
            if stale_pre:
                loader._pkg_stamps[src] = (("__stale__", -1, -1),)
        return loader.load_package_module(src, mod_part), attr_part

    if src.is_file():
        st = src.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        cached = loader._file_module_cache.get(src)
        stale_pre = cached is None and _preimported_file_is_stale(src, stamp)
        if (cached is not None and cached[0] != stamp) or stale_pre:
            _unlink_stale_pyc(src)
            importlib.invalidate_caches()
            if stale_pre:
                canon = loader._canonical_workspace_name(src, is_dir=False)
                if canon is not None and canon in sys.modules:
                    loader._file_module_cache[src] = ((-1, -1), sys.modules[canon])
        return loader.load_file_module(src), attr_part

    raise FileNotFoundError(f"Plugin source path does not exist: {src}")


def instantiate_plugin_from_module(
    module: Any,
    *,
    attr_hint: str = "",
    metadata: Optional[Any] = None,
    kwargs: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Resolve and instantiate a plugin object from an imported ``module``."""
    instance = resolve_plugin_from_module(module, attr_hint=attr_hint, kwargs=kwargs)
    if metadata is not None:
        apply_metadata_defaults(instance, coerce_plugin_metadata(metadata))
    return instance


def load_plugin_from_metadata(
    meta: Any,
    *,
    base_dir: Optional[Path] = None,
    **kwargs: Any,
) -> Any:
    """Import ``meta.source_path`` (with ``st_mtime_ns`` hot-reload) and instantiate the plugin."""
    module, attr_hint = load_plugin_module(meta, base_dir=base_dir)
    return instantiate_plugin_from_module(module, attr_hint=attr_hint, metadata=meta, kwargs=kwargs)


class _HostInspectorFoldController:
    """Host-scoped lease reconciling plugin side-panel folding with manual `Ctrl+I` toggles."""

    def __init__(self, viewer: Any) -> None:
        self._viewer_ref = weakref.ref(viewer)
        self._folded_pages: weakref.WeakSet[Any] = weakref.WeakSet()
        self._manual_overrides: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()
        insp_btn = getattr(viewer, "inspector_button", None)
        init_open = (
            bool(insp_btn.isChecked())
            if insp_btn is not None and callable(getattr(insp_btn, "isChecked", None))
            else True
        )
        self._user_wants_inspector_open: bool = init_open
        self._showing_folded_page: bool = False
        self._programmatic_toggle: bool = False
        if insp_btn is not None and hasattr(insp_btn, "toggled"):
            try:
                insp_btn.toggled.connect(self._on_inspector_button_toggled)
            except Exception:
                pass
        pages = getattr(viewer, "pages", None)
        if pages is not None and hasattr(pages, "currentChanged"):
            try:
                pages.currentChanged.connect(self._on_host_page_changed)
            except Exception:
                pass

    def _active_page(self) -> Any:
        viewer = self._viewer_ref()
        if viewer is None:
            return None
        pages = getattr(viewer, "pages", None)
        return (
            pages.currentWidget()
            if pages is not None and callable(getattr(pages, "currentWidget", None))
            else None
        )

    def _on_inspector_button_toggled(self, checked: bool) -> None:
        if self._programmatic_toggle:
            return
        want_open = bool(checked)
        active_page = self._active_page()
        if active_page is not None and active_page in self._folded_pages:
            self._manual_overrides[active_page] = want_open
            self._showing_folded_page = True
        else:
            self._user_wants_inspector_open = want_open
            self._showing_folded_page = False
            self._manual_overrides.clear()

    def _on_host_page_changed(self, _index: int = 0) -> None:
        self.reconcile()

    def _set_button_checked(self, insp_btn: Any, checked: bool) -> None:
        if bool(insp_btn.isChecked()) == bool(checked):
            return
        self._programmatic_toggle = True
        try:
            insp_btn.setChecked(bool(checked))
        finally:
            self._programmatic_toggle = False

    def set_page_folded(self, page_widget: Any, folded: bool) -> None:
        if page_widget is None:
            return
        prev_override = self._manual_overrides.pop(page_widget, None)
        if folded:
            self._folded_pages.add(page_widget)
        else:
            if prev_override is True and page_widget is self._active_page():
                self._user_wants_inspector_open = True
            self._folded_pages.discard(page_widget)
        self.reconcile()

    def release_page(self, page_widget: Any) -> None:
        if page_widget is not None:
            self._manual_overrides.pop(page_widget, None)
            self._folded_pages.discard(page_widget)
        self.reconcile()

    def reconcile(self) -> None:
        viewer = self._viewer_ref()
        if viewer is None:
            return
        insp_btn = getattr(viewer, "inspector_button", None)
        if (
            insp_btn is None
            or not callable(getattr(insp_btn, "setChecked", None))
            or not callable(getattr(insp_btn, "isChecked", None))
        ):
            return
        active_page = self._active_page()
        if active_page is not None and active_page in self._folded_pages:
            if not self._showing_folded_page:
                self._user_wants_inspector_open = bool(insp_btn.isChecked())
                self._showing_folded_page = True
            target_open = bool(self._manual_overrides.get(active_page, False))
            self._set_button_checked(insp_btn, target_open)
        elif self._showing_folded_page:
            self._showing_folded_page = False
            self._set_button_checked(insp_btn, self._user_wants_inspector_open)
        else:
            self._user_wants_inspector_open = bool(insp_btn.isChecked())


def _get_host_inspector_fold_controller(viewer: Any) -> Optional[_HostInspectorFoldController]:
    if viewer is None:
        return None
    ctrl = getattr(viewer, "_plugin_inspector_fold_controller", None)
    if not isinstance(ctrl, _HostInspectorFoldController):
        try:
            ctrl = _HostInspectorFoldController(viewer)
            setattr(viewer, "_plugin_inspector_fold_controller", ctrl)
        except Exception:
            return None
    return ctrl


def sync_host_inspector_fold(viewer: Any, page_widget: Any, *, folded: bool) -> None:
    """Register or update ``page_widget``'s side-panel fold state on ``viewer`` and reconcile."""
    ctrl = _get_host_inspector_fold_controller(viewer)
    if ctrl is not None:
        ctrl.set_page_folded(page_widget, bool(folded))


def release_host_inspector_fold(viewer: Any, page_widget: Any) -> None:
    """Release ``page_widget``'s fold lease on ``viewer`` (e.g. on pop-out or unmount) and restore inspector."""
    ctrl = _get_host_inspector_fold_controller(viewer)
    if ctrl is not None:
        ctrl.release_page(page_widget)


# ---------------------------------------------------------------------------
# 2. Lazy Runtime Builders (Stream Tap, `.gteg` Enricher, Qt Protocol/Base, DSP)
# ---------------------------------------------------------------------------

_DSP_EXPORT_NAMES: frozenset[str] = frozenset({
    "AlphaEstimate", "ArtifactAndTiltGuard", "ArtifactStatus", "BandEstimate",
    "BaselineCalibrator", "CalibrationResult", "FS_HZ", "HOP_SAMPLES", "MOTOR_CORTEX_INDICES",
    "MultiChannelBandTracker", "NodeQualityMetrics", "POSTERIOR_INDICES", "POSTERIOR_LABELS",
    "PosteriorAlphaTracker", "UNICORN_CHANNEL_INDEX", "UNICORN_CHANNEL_NAMES",
    "VALID_CHANNEL_MODES", "VALID_GUARD_MODES", "WIN_SAMPLES", "alpha_power_uv2",
    "band_power_uv2", "compute_max_raw_ptp_uv_from_raw", "count_dropout_resets_from_raw",
    "evaluate_channel_quality", "resolve_channel_index",
})
_STREAM_EXPORT_NAMES: frozenset[str] = frozenset({
    "RawFrameItem", "RawStreamSubscription", "RecordingEnricherSubscription", "enrich_gteg_manifest_key",
})
_QT_EXPORT_NAMES: frozenset[str] = frozenset({"BaseViewerPlugin", "ViewerPlugin"})


def _ensure_stream_and_gteg_exports() -> None:
    if "RawStreamSubscription" in globals():
        return
    import copy
    import math
    import queue
    import time
    import numpy as np
    from gteg_format import (
        ALPHA_10HZ_COLUMNS,
        acquire_gteg_lock,
        read_gteg,
        sanitize_for_json,
        write_gteg,
    )

    _PROTECTED_CORE_MANIFEST_KEYS: frozenset[str] = frozenset({
        "format",
        "version",
        "device",
        "sample_rate_hz",
        "channels",
        "channel_names",
        "montage_eeg",
        "eeg_channels",
        "telemetry_channels",
        "source_mode",
        "acquisition_mode",
        "acquisition_source",
        "created_utc_iso",
        "start_wall_utc_iso",
        "start_mono_s",
        "sha256",
        "sample_count",
        "duration_s",
        "optional_members",
        "alpha_10hz_columns",
        "recording_end_reason",
    })

    RawFrameItem = tuple[np.ndarray, np.ndarray, float, Optional[int]]

    class RawStreamSubscription:
        """Reusable non-blocking 250 Hz raw 17-channel frame tap with bounded queue."""

        def __init__(
            self, buffer: Any = None, *, frame_size: int = 10, fs_hz: float = 250.0,
            span_seconds: float = 20.0,
            on_frame: Optional[Callable[[np.ndarray, np.ndarray, float, Optional[int]], None]] = None,
            tag_fn: Optional[Callable[[np.ndarray, np.ndarray, float, Optional[int]], Iterable[Any]]] = None,
        ) -> None:
            eff_fs = float(fs_hz) if math.isfinite(float(fs_hz)) and float(fs_hz) > 0.0 else 250.0
            eff_frame = max(1, int(frame_size)) if not isinstance(frame_size, bool) else 10
            eff_span = max(1.0, float(span_seconds)) if math.isfinite(float(span_seconds)) else 20.0
            self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(512, int(math.ceil(eff_span * eff_fs / eff_frame))))
            self._on_frame = on_frame
            self._tag_fn = tag_fn
            self._buffer, self._mode, self._active = None, "", False
            self._orig_fn = self._wrapper_fn = None
            self._received_frames = self._dropped_frames = 0
            if buffer is not None:
                self.attach(buffer)

        @property
        def attached(self) -> bool: return self._buffer is not None and self._active and bool(self._mode)
        @property
        def maxsize(self) -> int: return self._queue.maxsize
        @property
        def received_frames(self) -> int: return self._received_frames
        @property
        def dropped_frames(self) -> int: return self._dropped_frames

        def _handle_raw_frame(
            self, eeg_f32: Any, telemetry_f32: Any, arrival_mono_s: float,
            recorded_sample_index: Optional[int] = None,
        ) -> None:
            if not self._active or eeg_f32 is None or telemetry_f32 is None or len(eeg_f32) == 0:
                return
            eeg_copy = np.array(eeg_f32, dtype=np.float32, copy=True)
            tel_src = np.asarray(telemetry_f32)
            tel_dtype = np.float64 if tel_src.dtype == np.float64 else np.float32
            tel_copy = np.array(tel_src, dtype=tel_dtype, copy=True)
            arr_raw = float(arrival_mono_s)
            arr_safe = arr_raw if math.isfinite(arr_raw) else time.monotonic()
            rec_idx = int(recorded_sample_index) if recorded_sample_index is not None and not isinstance(recorded_sample_index, bool) else None
            base_item = (eeg_copy, tel_copy, arr_safe, rec_idx)
            if self._tag_fn is not None:
                try:
                    item: tuple[Any, ...] = (*base_item, *tuple(self._tag_fn(eeg_copy, tel_copy, arr_safe, rec_idx)))
                except Exception:
                    item = base_item
            else:
                item = base_item
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self._dropped_frames += 1
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    pass
            self._received_frames += 1
            if self._on_frame is not None:
                try:
                    self._on_frame(eeg_copy, tel_copy, arr_safe, rec_idx)
                except Exception:
                    pass

        def attach(self, buffer: Any) -> RawStreamSubscription:
            if self._buffer is buffer and self._active and self._mode:
                return self
            if self._buffer is not None:
                self.detach()
            if buffer is None:
                return self
            self._active = True
            add_fn = getattr(buffer, "add_raw_listener", None)
            if callable(add_fn):
                add_fn(self._handle_raw_frame)
                self._buffer, self._mode = buffer, "native"
                return self

            recorder = getattr(buffer, "recorder", None)
            cap_fn = getattr(recorder, "capture", None) if recorder is not None else None
            if recorder is not None and callable(cap_fn):
                self._orig_fn = cap_fn

                def _wrapped_capture(eeg: Any, aux: Any, arrived: float) -> Any:
                    if not self._active:
                        return cap_fn(eeg, aux, arrived)
                    was_rec = bool(getattr(recorder, "recording", False))
                    before = int(getattr(recorder, "sample_count", 0) or 0) if was_rec else 0
                    out = cap_fn(eeg, aux, arrived)
                    if eeg is not None and len(eeg):
                        after = int(getattr(recorder, "sample_count", 0) or 0)
                        if was_rec and after >= before + len(eeg):
                            rec_idx: Optional[int] = before
                        elif not was_rec and getattr(recorder, "recording", False) and after == len(eeg):
                            rec_idx = 0
                        else:
                            rec_idx = None
                        self._handle_raw_frame(eeg, aux, arrived, rec_idx)
                    return out

                self._wrapper_fn = _wrapped_capture
                recorder.capture = _wrapped_capture
                self._buffer, self._mode = buffer, "capture"
                return self

            step_fn = getattr(buffer, "step", None)
            if callable(step_fn):
                self._orig_fn = step_fn

                def _wrapped_step(data: Mapping[str, Any]) -> Any:
                    if not self._active:
                        return step_fn(data)
                    eeg_raw = np.array(data["eeg"], dtype=np.float32, copy=True)
                    tel_raw = np.array(data["telemetry"], dtype=np.float32, copy=True)
                    out = step_fn(data)
                    if len(eeg_raw):
                        self._handle_raw_frame(eeg_raw, tel_raw, time.monotonic(), None)
                    return out

                self._wrapper_fn = _wrapped_step
                buffer.step = _wrapped_step
                self._buffer, self._mode = buffer, "step"
                return self

            self._active = False
            return self

        def drain(self, max_items: Optional[int] = None) -> list[Any]:
            items: list[Any] = []
            limit = int(max_items) if max_items is not None and max_items > 0 else None
            while limit is None or len(items) < limit:
                try:
                    items.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            return items

        def clear(self) -> None:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

        def detach(self) -> None:
            buf, mode, orig, wrapper = self._buffer, self._mode, self._orig_fn, self._wrapper_fn
            self._active = False
            self._buffer, self._mode, self._orig_fn, self._wrapper_fn = None, "", None, None
            if buf is None:
                return
            if mode == "native":
                rem_fn = getattr(buf, "remove_raw_listener", None)
                if callable(rem_fn):
                    try:
                        rem_fn(self._handle_raw_frame)
                    except Exception:
                        pass
            elif mode == "capture" and orig is not None:
                recorder = getattr(buf, "recorder", None)
                if recorder is not None and getattr(recorder, "capture", None) is wrapper:
                    recorder.capture = orig
            elif mode == "step" and orig is not None and getattr(buf, "step", None) is wrapper:
                buf.step = orig

    def enrich_gteg_manifest_key(
        gteg_path: Path | str, key: str, payload: Mapping[str, Any],
        *, events: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Path:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Invalid manifest key: {key!r}")
        norm_key = key.strip()
        if norm_key != key or norm_key in _PROTECTED_CORE_MANIFEST_KEYS:
            raise ValueError(f"Invalid or protected core manifest key: {key!r}")
        if not isinstance(payload, Mapping):
            raise TypeError(f"Manifest payload for {key!r} must be a mapping, got {type(payload).__name__}")
        target = Path(gteg_path).expanduser()
        resolved_target = target.resolve()
        sanitized_payload = sanitize_for_json(dict(payload))
        with acquire_gteg_lock(resolved_target) as _generation:
            session = read_gteg(resolved_target, verify_checksums=True)
            merged_events: list[dict[str, Any]] = copy.deepcopy(session.events)
            if events:
                next_id = max(
                    (int(ev["event_id"]) for ev in merged_events
                     if isinstance(ev.get("event_id"), (int, np.integer)) and not isinstance(ev.get("event_id"), bool)),
                    default=0,
                ) + 1
                for raw_ev in events:
                    if isinstance(raw_ev, Mapping):
                        ev = sanitize_for_json(dict(raw_ev))
                        ev["event_id"] = next_id
                        ev.setdefault("block_index", 0)
                        next_id += 1
                        merged_events.append(ev)

            reserved = {"format", "version", "sample_count", "optional_members", "sha256"}
            manifest_extra: dict[str, Any] = {
                k: copy.deepcopy(v) for k, v in session.manifest.items() if k not in reserved
            }
            if session.alpha_10hz is not None:
                if session.alpha_10hz.dtype.names is not None:
                    manifest_extra["alpha_10hz_columns"] = list(session.alpha_10hz.dtype.names)
                elif session.alpha_10hz_columns:
                    manifest_extra["alpha_10hz_columns"] = list(session.alpha_10hz_columns)
                elif session.alpha_10hz.ndim == 2 and session.alpha_10hz.shape[1] == len(ALPHA_10HZ_COLUMNS):
                    manifest_extra["alpha_10hz_columns"] = list(ALPHA_10HZ_COLUMNS)
            else:
                manifest_extra.pop("alpha_10hz_columns", None)
            manifest_extra[norm_key] = sanitized_payload
            write_gteg(
                resolved_target,
                raw_eeg=session.raw_eeg,
                timestamps=session.timestamps,
                events=merged_events,
                manifest_extra=manifest_extra,
                alpha_10hz=session.alpha_10hz,
                game_state=session.game_state,
                counters_u32=session.counters_u32,
                extra_members=session.extra_members if session.extra_members else None,
            )
            return Path(gteg_path)

    _NO_SNAPSHOT = object()

    class RecordingEnricherSubscription:
        """Reusable `.gteg` post-save worker hook with unmount/retry-safe snapshot capture."""

        def __init__(
            self,
            recording_ctrl: Any = None,
            *,
            buffer: Any = None,
            enricher: Optional[Callable[..., Optional[Path]]] = None,
            on_started: Optional[Callable[[Path, float], None]] = None,
            on_settled: Optional[Callable[[bool], None]] = None,
            on_sealed: Optional[Callable[[str], None]] = None,
            snapshot_provider: Optional[Callable[[], Any]] = None,
            snapshot_enricher: Optional[Callable[[Path, Any], Optional[Path]]] = None,
        ) -> None:
            import threading

            self._lock = threading.RLock()
            self._has_snapshot_mode = snapshot_provider is not None
            self._snapshot_provider = snapshot_provider
            self._snapshot_enricher: Optional[Callable[[Path, Any], Optional[Path]]] = (
                snapshot_enricher
                if snapshot_enricher is not None
                else (enricher if snapshot_provider is not None else None)
            )
            self._enricher = None if snapshot_provider is not None else enricher
            self._on_started, self._on_settled, self._on_sealed = on_started, on_settled, on_sealed
            self._recording_ctrl: Any = None
            self._rc_ref: Any = None
            self._buffer: Any = None
            self._active: bool = False
            self._allow_inflight_enrich: bool = False
            self._captured_snapshot: Any = _NO_SNAPSHOT
            self._enriched_worker_ref: Any = None
            self._used_native_enricher = False
            self._started_connected = self._settled_connected = self._sealed_connected = False
            self._orig_start = self._orig_stop = self._wrapped_start = self._wrapped_stop = None
            if recording_ctrl is not None or buffer is not None:
                self.attach(recording_ctrl, buffer=buffer)

        @property
        def attached(self) -> bool:
            return self._active and (self._recording_ctrl is not None or self._orig_stop is not None)

        def _get_rc(self) -> Any:
            if self._recording_ctrl is not None:
                return self._recording_ctrl
            return self._rc_ref() if self._rc_ref is not None else None

        def _is_worker_enriched(self, worker: Any) -> bool:
            if worker is None or self._enriched_worker_ref is None:
                return False
            if callable(self._enriched_worker_ref):
                return self._enriched_worker_ref() is worker
            return self._enriched_worker_ref is worker

        def _mark_worker_enriched(self, worker: Any) -> None:
            if worker is None:
                self._enriched_worker_ref = None
                return
            try:
                self._enriched_worker_ref = weakref.ref(worker)
            except TypeError:
                self._enriched_worker_ref = worker

        def _cleanup_unmount_hooks(self) -> None:
            with self._lock:
                rc = self._get_rc()
                used_native = self._used_native_enricher
                started_conn = self._started_connected
                settled_conn = self._settled_connected
                self._used_native_enricher = False
                self._started_connected = False
                self._settled_connected = False
                self._rc_ref = None
                self._snapshot_enricher = None
                self._enricher = None
            if rc is None:
                return
            if used_native:
                unreg_fn = getattr(rc, "unregister_post_save_enricher", None)
                if callable(unreg_fn):
                    try:
                        unreg_fn(self._invoke_enricher)
                    except Exception:
                        pass
            if started_conn and hasattr(rc, "recordingStarted"):
                try:
                    rc.recordingStarted.disconnect(self._invoke_started)
                except Exception:
                    pass
            if settled_conn and hasattr(rc, "settled"):
                try:
                    rc.settled.disconnect(self._invoke_settled)
                except Exception:
                    pass

        def _invoke_started(self, path: Any, start_mono_s: float) -> None:
            cb: Optional[Callable[[Path, float], None]] = None
            should_cleanup = False
            with self._lock:
                if self._active:
                    self._captured_snapshot = _NO_SNAPSHOT
                    self._enriched_worker_ref = None
                    cb = self._on_started
                else:
                    self._allow_inflight_enrich = False
                    self._captured_snapshot = _NO_SNAPSHOT
                    self._enriched_worker_ref = None
                    should_cleanup = True
            if should_cleanup:
                self._cleanup_unmount_hooks()
                return
            if cb is not None:
                try:
                    cb(Path(path), float(start_mono_s))
                except Exception:
                    pass

        def _invoke_sealed(self, reason: Any = "") -> None:
            cb: Optional[Callable[[str], None]] = None
            with self._lock:
                if self._active:
                    cb = self._on_sealed
            if cb is not None:
                try:
                    cb(str(reason))
                except Exception:
                    pass

        def _invoke_settled(self, ok: bool) -> None:
            cb: Optional[Callable[[bool], None]] = None
            should_cleanup = False
            with self._lock:
                if self._active:
                    self._captured_snapshot = _NO_SNAPSHOT
                    self._enriched_worker_ref = None
                    cb = self._on_settled
                else:
                    rc = self._get_rc()
                    rec = getattr(rc, "recorder", None) if rc is not None else None
                    still_pending = bool(rec is not None and getattr(rec, "pending", False))
                    if bool(ok) or not still_pending:
                        self._allow_inflight_enrich = False
                        self._captured_snapshot = _NO_SNAPSHOT
                        self._enriched_worker_ref = None
                        should_cleanup = True
            if should_cleanup:
                self._cleanup_unmount_hooks()
                return
            if cb is not None:
                try:
                    cb(bool(ok))
                except Exception:
                    pass

        def _invoke_enricher(self, saved_path: Optional[Path]) -> Optional[Path]:
            rc = self._get_rc()
            cur_worker = getattr(rc, "worker", None) if rc is not None else None
            fn_snap: Optional[Callable[[Path, Any], Optional[Path]]] = None
            fn_classic: Optional[Callable[..., Optional[Path]]] = None
            snap: Any = _NO_SNAPSHOT
            should_cleanup = False

            with self._lock:
                if not (self._active or self._allow_inflight_enrich):
                    return saved_path
                if self._is_worker_enriched(cur_worker):
                    return saved_path
                if saved_path is None:
                    if not self._active:
                        rec = getattr(rc, "recorder", None) if rc is not None else None
                        if not bool(rec is not None and getattr(rec, "pending", False)):
                            self._allow_inflight_enrich = False
                            self._captured_snapshot = _NO_SNAPSHOT
                            should_cleanup = True
                    if should_cleanup:
                        pass
                    else:
                        return None
                elif self._has_snapshot_mode:
                    if not Path(saved_path).is_file():
                        if not self._active:
                            self._allow_inflight_enrich = False
                            self._captured_snapshot = _NO_SNAPSHOT
                            should_cleanup = True
                    else:
                        if self._captured_snapshot is not _NO_SNAPSHOT:
                            snap = self._captured_snapshot
                            self._captured_snapshot = _NO_SNAPSHOT
                        elif self._snapshot_provider is not None:
                            raw_snap = self._snapshot_provider()
                            snap = copy.deepcopy(raw_snap) if raw_snap is not None else None
                        else:
                            return Path(saved_path)
                        fn_snap = self._snapshot_enricher
                        self._mark_worker_enriched(cur_worker)
                        if not self._active:
                            self._allow_inflight_enrich = False
                            should_cleanup = True
                else:
                    fn_classic = self._enricher
                    self._mark_worker_enriched(cur_worker)
                    if not self._active:
                        self._allow_inflight_enrich = False
                        should_cleanup = True

            if should_cleanup:
                self._cleanup_unmount_hooks()
            if saved_path is None:
                return None
            target = Path(saved_path)
            if self._has_snapshot_mode:
                if fn_snap is None or snap is None or snap is _NO_SNAPSHOT or not target.is_file():
                    return target
                out = fn_snap(target, snap)
                return Path(out) if out is not None else target
            if fn_classic is None:
                return target
            out = fn_classic(target)
            return Path(out) if out is not None else target

        def attach(self, recording_ctrl: Any, *, buffer: Any = None) -> RecordingEnricherSubscription:
            if self.attached:
                self.detach()
            with self._lock:
                self._recording_ctrl, self._buffer, self._active = recording_ctrl, buffer, True
                self._rc_ref = weakref.ref(recording_ctrl) if recording_ctrl is not None else None
                self._allow_inflight_enrich = False
                self._captured_snapshot = _NO_SNAPSHOT
                self._enriched_worker_ref = None

            reg_fn = getattr(recording_ctrl, "register_post_save_enricher", None) if recording_ctrl is not None else None
            if callable(reg_fn):
                reg_fn(self._invoke_enricher)
                self._used_native_enricher = True
                if hasattr(recording_ctrl, "recordingStarted"):
                    try:
                        recording_ctrl.recordingStarted.connect(self._invoke_started)
                        self._started_connected = True
                    except Exception:
                        self._started_connected = False
                if hasattr(recording_ctrl, "recordingSealed"):
                    try:
                        recording_ctrl.recordingSealed.connect(self._invoke_sealed)
                        self._sealed_connected = True
                    except Exception:
                        self._sealed_connected = False
            else:
                recorder = getattr(buffer, "recorder", None) if buffer is not None else getattr(recording_ctrl, "recorder", None)
                if recorder is not None and callable(getattr(recorder, "stop", None)):
                    orig_start, orig_stop = recorder.start, recorder.stop
                    self._orig_start, self._orig_stop = orig_start, orig_stop

                    def _w_start(path: Any, *args: Any, **kwargs: Any) -> Any:
                        res = orig_start(path, *args, **kwargs)
                        if self._active:
                            meta = getattr(getattr(recorder, "_session", None), "metadata", None)
                            t0 = float(meta["start_mono_s"]) if isinstance(meta, Mapping) and "start_mono_s" in meta else time.monotonic()
                            self._invoke_started(path, t0)
                        return res

                    def _w_stop(path: Any = None, *, overwrite: bool = False, **kwargs: Any) -> Optional[Path]:
                        saved = orig_stop(path=path, overwrite=overwrite, **kwargs)
                        return self._invoke_enricher(saved) if (self._active or self._allow_inflight_enrich) else saved

                    self._wrapped_start, self._wrapped_stop = _w_start, _w_stop
                    recorder.start, recorder.stop = _w_start, _w_stop

            if recording_ctrl is not None and hasattr(recording_ctrl, "settled"):
                try:
                    recording_ctrl.settled.connect(self._invoke_settled)
                    self._settled_connected = True
                except Exception:
                    self._settled_connected = False
            return self

        def detach(self) -> None:
            with self._lock:
                if not self._active and self._recording_ctrl is None and self._orig_stop is None:
                    return
                rc, buf = self._recording_ctrl, self._buffer
                sealed_conn = self._sealed_connected
                self._sealed_connected = False
                orig_start, orig_stop = self._orig_start, self._orig_stop
                w_start, w_stop = self._wrapped_start, self._wrapped_stop
                self._orig_start = self._orig_stop = self._wrapped_start = self._wrapped_stop = None

            recorder = (
                getattr(buf, "recorder", None)
                if buf is not None
                else (getattr(rc, "recorder", None) if rc is not None else None)
            )
            cur_worker = getattr(rc, "worker", None) if rc is not None else None
            save_inflight = bool(cur_worker is not None)
            rec_pending = bool(
                recorder is not None
                and (getattr(recorder, "recording", False) or getattr(recorder, "pending", False))
            )
            if (save_inflight or rec_pending) and buf is not None:
                flush_fn = getattr(buf, "flush_raw_listeners", None)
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

            with self._lock:
                cur_worker_now = getattr(rc, "worker", None) if rc is not None else None
                already_enriched = self._is_worker_enriched(cur_worker_now)
                retain_post_unmount = False
                if (save_inflight or rec_pending) and not already_enriched:
                    if self._has_snapshot_mode:
                        if self._captured_snapshot is _NO_SNAPSHOT and self._snapshot_provider is not None:
                            try:
                                raw_snap = self._snapshot_provider()
                            except Exception:
                                raw_snap = None
                            if raw_snap is not None:
                                self._captured_snapshot = copy.deepcopy(raw_snap)
                                retain_post_unmount = True
                        elif self._captured_snapshot is not _NO_SNAPSHOT:
                            retain_post_unmount = True
                    elif save_inflight and self._enricher is not None:
                        retain_post_unmount = True

                self._active = False
                self._allow_inflight_enrich = retain_post_unmount
                self._recording_ctrl = None
                self._buffer = None
                self._snapshot_provider = None
                self._on_started = None
                self._on_settled = None
                self._on_sealed = None
                used_native = self._used_native_enricher

            if sealed_conn and rc is not None and hasattr(rc, "recordingSealed"):
                try:
                    rc.recordingSealed.disconnect(self._invoke_sealed)
                except Exception:
                    pass

            if orig_start is not None or orig_stop is not None:
                if recorder is not None:
                    if orig_start is not None and getattr(recorder, "start", None) is w_start:
                        recorder.start = orig_start
                    if orig_stop is not None and getattr(recorder, "stop", None) is w_stop:
                        if retain_post_unmount and not used_native:
                            def _deferred_stop(path: Any = None, *, overwrite: bool = False, **kw: Any) -> Optional[Path]:
                                try:
                                    saved = orig_stop(path=path, overwrite=overwrite, **kw)
                                except TypeError as exc:
                                    if "end_reason" not in str(exc):
                                        raise
                                    saved = orig_stop(path=path, overwrite=overwrite)
                                if getattr(recorder, "stop", None) is _deferred_stop:
                                    recorder.stop = orig_stop
                                return self._invoke_enricher(saved)

                            recorder.stop = _deferred_stop
                        else:
                            recorder.stop = orig_stop

            if not retain_post_unmount:
                self._cleanup_unmount_hooks()

    globals()["RawFrameItem"] = RawFrameItem
    globals()["RawStreamSubscription"] = RawStreamSubscription
    globals()["RecordingEnricherSubscription"] = RecordingEnricherSubscription
    globals()["enrich_gteg_manifest_key"] = enrich_gteg_manifest_key


def _ensure_qt_exports() -> None:
    if "BaseViewerPlugin" in globals():
        return
    if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
        for mirror_plugins in (
            _REPO_ROOT / "qt_plugins_mirror" / "plugins",
            _SDK_DIR / "qt_plugins_mirror" / "plugins",
        ):
            if mirror_plugins.is_dir():
                os.environ["QT_PLUGIN_PATH"] = str(mirror_plugins)
                break

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QWidget

    _ensure_stream_and_gteg_exports()
    RawStreamSubscription = globals()["RawStreamSubscription"]
    RecordingEnricherSubscription = globals()["RecordingEnricherSubscription"]

    @runtime_checkable
    class ViewerPlugin(Protocol):
        """Runtime-checkable structural interface implemented by all gtec-Unicorn Studio plugins."""

        plugin_id: str
        name: str
        segment_label: str
        shortcut: str

        @property
        def mounted(self) -> bool: ...
        @property
        def widget(self) -> Optional[QWidget]: ...
        def mount(self, viewer: Any, buffer: Any) -> QWidget: ...
        def unmount(self) -> None: ...
        def activate_page(self) -> None: ...
        def on_appearance_changed(self, light: bool) -> None: ...
        def on_connection_failed(self, message: str) -> None: ...
        def plugin_menu_actions(self, window: Any) -> list[QAction]: ...

    class BaseViewerPlugin:
        """Ergonomic base class handling idempotent host mounting, subscriptions, timers & cleanup."""

        plugin_id: str = "custom_plugin"
        name: str = "Custom Plugin"
        segment_label: str = "Plugin"
        shortcut: str = ""

        def __init__(self) -> None:
            self.viewer = self.buffer = None
            self._context: Optional[PluginContext] = None
            self._widget: Optional[QWidget] = None
            self._mounted = self._unmounting = self._registered_with_host = False
            self._orig_apply_appearance = self._wrapped_apply_appearance = None
            self._menu_action: Optional[QAction] = None
            self._subscriptions: list[Any] = []
            self._owned_timers: list[QTimer] = []

        @property
        def mounted(self) -> bool: return self._mounted
        @property
        def widget(self) -> Optional[QWidget]: return self._widget
        @property
        def context(self) -> Optional[PluginContext]: return self._context

        def create_widget(self, ctx: PluginContext) -> QWidget:
            raise NotImplementedError(f"{type(self).__name__} must implement create_widget(ctx) -> QWidget")

        def on_mount(self, ctx: PluginContext) -> None:
            """Optional hook called after `create_widget(ctx)` during `mount()`."""

        def on_unmount(self) -> None:
            """Optional hook called at the start of `unmount()` before subscriptions detach."""

        def subscribe_raw_stream(
            self, *, frame_size: int = 10, fs_hz: float = 250.0, span_seconds: float = 20.0,
            on_frame: Optional[Callable[..., None]] = None,
            tag_fn: Optional[Callable[..., Iterable[Any]]] = None,
        ) -> Any:
            sub = RawStreamSubscription(
                self.buffer,
                frame_size=frame_size,
                fs_hz=fs_hz,
                span_seconds=span_seconds,
                on_frame=on_frame,
                tag_fn=tag_fn,
            )
            self._subscriptions.append(sub)
            return sub

        def subscribe_recording_enricher(
            self,
            enricher: Optional[Callable[..., Optional[Path]]] = None,
            *,
            on_started: Optional[Callable[[Path, float], None]] = None,
            on_settled: Optional[Callable[[bool], None]] = None,
            on_sealed: Optional[Callable[[str], None]] = None,
            snapshot_provider: Optional[Callable[[], Any]] = None,
            snapshot_enricher: Optional[Callable[[Path, Any], Optional[Path]]] = None,
        ) -> Any:
            rec_ctrl = getattr(self.viewer, "recording", None) if self.viewer is not None else None
            sub = RecordingEnricherSubscription(
                rec_ctrl,
                buffer=self.buffer,
                enricher=enricher,
                on_started=on_started,
                on_settled=on_settled,
                on_sealed=on_sealed,
                snapshot_provider=snapshot_provider,
                snapshot_enricher=snapshot_enricher,
            )
            self._subscriptions.append(sub)
            return sub

        def create_timer(self, interval_ms: int, callback: Callable[[], None], *, start: bool = True) -> QTimer:
            timer = QTimer(self._widget)
            timer.setInterval(max(1, int(interval_ms)))
            timer.timeout.connect(callback)
            self._owned_timers.append(timer)
            if start:
                timer.start()
            return timer

        def mount(self, viewer: Any, buffer: Any) -> QWidget:
            if self._mounted and self._widget is not None:
                return self._widget
            self.viewer, self.buffer = viewer, buffer
            host = getattr(viewer, "plugin_host", None)
            shared = (
                getattr(host, "shared_state", None)
                or getattr(viewer, "plugin_shared_state", None)
            )
            if shared is None:
                shared = PluginSharedStore()
            raw_fs = getattr(viewer, "fs", None) or getattr(buffer, "sample_rate", 250.0)
            try:
                fs_hz = float(raw_fs)
            except (TypeError, ValueError):
                fs_hz = 250.0
            ctx = PluginContext(
                viewer=viewer,
                buffer=buffer,
                window=getattr(viewer, "window_handle", None),
                recording=getattr(viewer, "recording", None),
                light=bool(getattr(viewer, "light", False)),
                channel_names=DEFAULT_UNICORN_CHANNELS,
                sample_rate_hz=fs_hz,
                shared_state=shared,
            )
            self._context = ctx
            widget = self.create_widget(ctx)
            self._widget, self._mounted = widget, True

            try:
                self.on_mount(ctx)
                self.on_appearance_changed(ctx.light)
                reg_fn = getattr(viewer, "register_plugin", None)
                if callable(reg_fn):
                    reg_fn(self)
                    self._registered_with_host = True
                else:
                    pages = getattr(viewer, "pages", None)
                    if pages is not None and pages.indexOf(widget) < 0:
                        pages.addWidget(widget)
                    apply_fn = getattr(viewer, "apply_appearance", None)
                    if callable(apply_fn):
                        self._orig_apply_appearance = apply_fn

                        def _wrapped_apply(scheme: Any) -> Any:
                            out = apply_fn(scheme)
                            if self._mounted:
                                self.on_appearance_changed(bool(getattr(viewer, "light", False)))
                            return out

                        self._wrapped_apply_appearance = _wrapped_apply
                        viewer.apply_appearance = _wrapped_apply
            except Exception:
                self.unmount()
                raise
            return widget

        def unmount(self) -> None:
            if not self._mounted or self._unmounting:
                return
            self._unmounting = True
            try:
                try:
                    self.on_unmount()
                except Exception:
                    pass

                seen_subs: set[int] = set()
                all_subs = list(self._subscriptions) + [
                    v for v in vars(self).values()
                    if isinstance(v, (RawStreamSubscription, RecordingEnricherSubscription))
                ]
                self._subscriptions.clear()
                ordered_subs = sorted(
                    all_subs,
                    key=lambda s: 0 if isinstance(s, RecordingEnricherSubscription) else 1,
                )
                for sub in ordered_subs:
                    if id(sub) not in seen_subs:
                        seen_subs.add(id(sub))
                        try:
                            sub.detach()
                        except Exception:
                            pass

                for timer in self._owned_timers:
                    try:
                        timer.stop()
                        timer.deleteLater()
                    except Exception:
                        pass
                self._owned_timers.clear()

                widget = self._widget
                if widget is not None:
                    for child_timer in widget.findChildren(QTimer):
                        try:
                            child_timer.stop()
                        except Exception:
                            pass

                viewer = self.viewer
                if viewer is not None:
                    if self._registered_with_host:
                        unreg_fn = getattr(viewer, "unregister_plugin", None)
                        if callable(unreg_fn):
                            try:
                                unreg_fn(self)
                            except Exception:
                                pass
                    else:
                        if (
                            self._orig_apply_appearance is not None
                            and getattr(viewer, "apply_appearance", None) is self._wrapped_apply_appearance
                        ):
                            viewer.apply_appearance = self._orig_apply_appearance
                        pages = getattr(viewer, "pages", None)
                        if pages is not None and widget is not None and pages.indexOf(widget) >= 0:
                            was_cur = pages.currentWidget() is widget
                            pages.removeWidget(widget)
                            montage = getattr(viewer, "montage", None)
                            if was_cur and montage is not None:
                                pages.setCurrentWidget(montage)

                if widget is not None:
                    try:
                        widget.close()
                        widget.setParent(None)
                        widget.deleteLater()
                    except Exception:
                        pass

                self._registered_with_host = False
                self._orig_apply_appearance = self._wrapped_apply_appearance = self._menu_action = None
                self._widget = self._context = self.viewer = self.buffer = None
                self._mounted = False
            finally:
                self._unmounting = False

        def activate_page(self) -> None:
            if self._widget is None:
                return
            viewer = self.viewer
            if viewer is not None:
                pages = getattr(viewer, "pages", None)
                if pages is not None:
                    if pages.indexOf(self._widget) < 0:
                        pages.addWidget(self._widget)
                    pages.setCurrentWidget(self._widget)
                gain_panel = getattr(viewer, "gain_panel", None)
                if gain_panel is not None and callable(getattr(gain_panel, "hide", None)):
                    gain_panel.hide()
                count_lbl = getattr(viewer, "count", None)
                if count_lbl is not None and callable(getattr(count_lbl, "setText", None)):
                    count_lbl.setText(self.name)
                upd_sel = getattr(viewer, "update_selection", None)
                if callable(upd_sel):
                    upd_sel()
            self._widget.setFocus(Qt.FocusReason.OtherFocusReason)

        def on_appearance_changed(self, light: bool) -> None:
            if self._context is not None:
                self._context.light = bool(light)
            if self._widget is not None:
                set_light_fn = getattr(self._widget, "set_light", None)
                if callable(set_light_fn):
                    set_light_fn(bool(light))

        def set_light(self, light: bool) -> None:
            self.on_appearance_changed(bool(light))

        def on_connection_failed(self, message: str) -> None:
            """Optional hook invoked when live hardware stream encounters a disconnect error."""

        def plugin_menu_actions(self, window: Any) -> list[QAction]:
            return []

    globals()["ViewerPlugin"] = ViewerPlugin
    globals()["BaseViewerPlugin"] = BaseViewerPlugin


def __getattr__(name: str) -> Any:
    if name in _DSP_EXPORT_NAMES:
        dsp_mod = importlib.import_module("eeg_nf_dsp")
        val = getattr(dsp_mod, name)
        globals()[name] = val
        return val
    if name in _STREAM_EXPORT_NAMES:
        _ensure_stream_and_gteg_exports()
        return globals()[name]
    if name in _QT_EXPORT_NAMES:
        _ensure_qt_exports()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "AUTO_SHORTCUT_POOL", "AlphaEstimate", "ArtifactAndTiltGuard", "ArtifactStatus",
    "BASE_PLUGIN_PLACEHOLDERS", "BandEstimate", "BaseViewerPlugin", "BaselineCalibrator",
    "CalibrationResult", "FS_HZ", "HOP_SAMPLES", "MOTOR_CORTEX_INDICES",
    "MultiChannelBandTracker", "NodeQualityMetrics", "POSTERIOR_INDICES", "POSTERIOR_LABELS",
    "PluginContext", "PluginMetadata", "PluginSharedStore", "PosteriorAlphaTracker", "RawFrameItem",
    "RawStreamSubscription", "RecordingEnricherSubscription", "UNICORN_CHANNEL_INDEX",
    "UNICORN_CHANNEL_NAMES", "VALID_CHANNEL_MODES", "VALID_GUARD_MODES", "ViewerPlugin",
    "WIN_SAMPLES", "alpha_power_uv2", "band_power_uv2", "clear_plugin_loader_cache",
    "compute_max_raw_ptp_uv_from_raw", "count_dropout_resets_from_raw",
    "discover_plugin_catalog", "enrich_gteg_manifest_key", "evaluate_channel_quality",
    "inspect_plugin_metadata", "instantiate_plugin_from_module", "load_plugin_from_metadata",
    "load_plugin_module", "normalize_plugin_id", "release_host_inspector_fold",
    "resolve_channel_index", "sync_host_inspector_fold",
]
