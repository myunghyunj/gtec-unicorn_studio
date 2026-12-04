"""Extensible zero-import plugin catalog, `Plugins` menu, and runtime lifecycle for `ViewerWindow`."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
import importlib
import inspect
import os
from pathlib import Path
import sys
from typing import Any

from PySide6.QtCore import SIGNAL, QSignalBlocker, Qt
from PySide6.QtGui import QAction, QFont, QKeySequence
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox, QPushButton, QWidget

try:
    from shiboken6 import isValid as _shiboken_is_valid
except ImportError:  # pragma: no cover - PySide6 ships shiboken6
    def _shiboken_is_valid(obj: Any) -> bool:
        return obj is not None

from eeg_materials import MATERIAL_METRICS
from eeg_plugin_catalog import (
    AUTO_SHORTCUT_POOL, BASE_PLACEHOLDERS, DOODLE_MENU_TITLE, DOODLE_PLUGIN_FILENAME,
    DOODLE_SHORTCUT, LOAD_PLUGIN_SHORTCUT, PLUGIN_DIRS_ENV, PluginMetadata, PluginModuleLoader,
    PluginSharedStore, _compact_label_from_parts, _default_workspace_dir, apply_metadata_defaults,
    coerce_plugin_metadata, default_shortcut_key, discover_plugin_catalog, inspect_plugin_metadata,
    is_plugin_metadata, normalize_dir_inputs, normalize_plugin_id, resolve_plugin_from_module,
)
from eeg_typography import ui_font

__all__ = [
    "AUTO_SHORTCUT_POOL", "DOODLE_MENU_TITLE", "DOODLE_PLUGIN_FILENAME", "DOODLE_SHORTCUT",
    "LOAD_PLUGIN_SHORTCUT", "PLUGIN_DIRS_ENV", "PluginHost", "PluginMetadata",
    "discover_plugin_catalog", "inspect_plugin_metadata",
]


def _qt_valid(obj: Any) -> bool:
    if obj is None:
        return False
    try:
        return bool(_shiboken_is_valid(obj))
    except TypeError:
        return True


def _set_attr_quiet(obj: Any, attr: str, value: Any) -> None:
    try:
        setattr(obj, attr, value)
    except (AttributeError, TypeError):
        pass


def _disconnect_triggered(action: QAction) -> None:
    if _qt_valid(action) and (action.receivers(SIGNAL("triggered(bool)")) > 0 or action.receivers(SIGNAL("triggered()")) > 0):
        try:
            action.triggered.disconnect()
        except (RuntimeError, TypeError):
            pass


def _delete_menu_action(menu: QMenu, action: QAction | None) -> None:
    if action is not None and _qt_valid(action):
        menu.removeAction(action)
        action.deleteLater()


def _log_plugin_error(context: str, plugin: Any, error: BaseException) -> None:
    ident = getattr(plugin, "plugin_id", None) or getattr(plugin, "name", None) or type(plugin).__name__
    print(f"[PluginHost] {context} failed for {ident}: {error}", file=sys.stderr, flush=True)


def _normalize_shortcut_key(shortcut: str) -> str:
    if not (text := str(shortcut or "").strip()):
        return ""
    return seq.toString() if not (seq := QKeySequence(text)).isEmpty() else default_shortcut_key(text)


def _compact_segment_label(plugin: Any, metadata: PluginMetadata | None = None) -> str:
    explicit = getattr(plugin, "segment_label", None)
    if isinstance(explicit, str) and explicit.strip() and explicit.strip() not in BASE_PLACEHOLDERS["segment_label"]:
        return explicit.strip()
    if metadata is not None and metadata.segment_label.strip():
        return metadata.segment_label.strip()
    full_name = (metadata.name if metadata and metadata.name else None) or getattr(plugin, "name", None) or type(plugin).__name__
    return _compact_label_from_parts(segment_label=None, short_name=getattr(plugin, "short_name", None), full_name=full_name)


def _iter_menu_actions(menu: QMenu | None) -> Iterator[QAction]:
    """Yield direct and nested submenu `QAction`s under `menu` with cycle protection."""
    visited: set[int] = set()

    def _walk(current: QMenu | None) -> Iterator[QAction]:
        if current is None or not _qt_valid(current) or id(current) in visited:
            return
        visited.add(id(current))
        for act in current.actions():
            if _qt_valid(act):
                yield act
                if (sub := act.menu()) is not None:
                    yield from _walk(sub)

    yield from _walk(menu)


@dataclass
class _RegisteredPlugin:
    plugin: Any
    plugin_id: str
    name: str
    segment_label: str
    widget: QWidget | None
    segment_button: QPushButton
    action: QAction
    source_path: Path | None = None
    metadata: PluginMetadata | None = None
    submenu: QMenu | None = None
    custom_actions: list[QAction] = field(default_factory=list)
    is_catalog: bool = False


class PluginHost:
    """Manage zero-import plugin discovery, `Plugins` menu, submenus, unloading, and view segment sync."""

    def __init__(self, viewer: Any, *, args: Any = None, plugin_dirs: Path | str | Iterable[Path | str] = ()) -> None:
        self.viewer, self._base_dir = viewer, _default_workspace_dir()
        _src_doodle = self._base_dir / "src" / DOODLE_PLUGIN_FILENAME
        self._doodle_path = (_src_doodle if _src_doodle.is_file() else (self._base_dir / DOODLE_PLUGIN_FILENAME)).resolve()
        self._loader = PluginModuleLoader(base_dir=self._base_dir)
        self._extra_plugin_dirs: list[Path] = []
        self._entries: list[_RegisteredPlugin] = []
        self._catalog: tuple[PluginMetadata, ...] = ()
        self._catalog_by_id: dict[str, PluginMetadata] = {}
        self._catalog_actions: dict[str, QAction] = {}
        self._path_actions: dict[Path, QAction] = {}
        self._pending_context: dict[int, tuple[PluginMetadata | None, Path | None]] = {}
        self._unregistering: set[int] = set()
        self._doodle_plugin: Any = None
        self.shared_state = PluginSharedStore()
        if not hasattr(viewer, "plugin_shared_state"):
            _set_attr_quiet(viewer, "plugin_shared_state", self.shared_state)
        eff_args = args if args is not None else getattr(viewer, "args", None)
        for resolved_dir in (
            *normalize_dir_inputs(getattr(viewer, "plugin_dirs", None)),
            *normalize_dir_inputs(getattr(eff_args, "plugin_dir", None)),
            *normalize_dir_inputs(plugin_dirs),
        ):
            if resolved_dir not in self._extra_plugin_dirs:
                self._extra_plugin_dirs.append(resolved_dir)
        window = viewer.window_handle
        self.menu = window.menuBar().addMenu("Plugins")
        self.doodle_action: QAction | None = None
        self._separator = self.menu.addSeparator()

        def _add_mgmt(title: str, slot: Callable[[], Any], shortcut: str = "") -> QAction:
            act = QAction(title, window)
            if shortcut:
                act.setShortcut(shortcut)
            act.triggered.connect(lambda _c=False: slot())
            self.menu.addAction(act)
            return act

        self.load_action = _add_mgmt("Load Plugin (.py)…", self.prompt_and_load_plugin, LOAD_PLUGIN_SHORTCUT)
        self.load_folder_action = _add_mgmt("Load Plugin Folder…", self.prompt_and_load_plugin_folder)
        self.reload_action = _add_mgmt("Reload Plugin List", self.reload_catalog)
        self.unload_active_action = _add_mgmt(
            "Unload Active Plugin", lambda: self._run_menu_action("Could not unload plugin", self.unload_active_plugin)
        )
        self.unload_active_action.setEnabled(False)
        self.menu.aboutToShow.connect(lambda: self.sync_segment_buttons(self.viewer.pages.currentWidget()))
        self.reload_catalog()
        for attr_name, method in (
            ("open_plugin", self.open_plugin), ("unload_plugin", self.unload_plugin),
            ("load_plugin_file", self.load_plugin_file), ("load_plugin_folder", self.load_plugin_folder),
            ("reload_plugins", self.reload_catalog),
        ):
            if not hasattr(viewer, attr_name):
                setattr(viewer, attr_name, method)

    @property
    def plugins(self) -> tuple[Any, ...]:
        return tuple(e.plugin for e in self._entries)

    @property
    def available_plugins(self) -> tuple[PluginMetadata, ...]:
        return self._catalog

    @property
    def plugin_dirs(self) -> tuple[Path, ...]:
        return tuple(self._extra_plugin_dirs)

    @property
    def segment_buttons(self) -> tuple[QPushButton, ...]:
        return tuple(e.segment_button for e in self._entries)

    @staticmethod
    def _normalize_source_path(path: Path | str) -> Path:
        resolved = Path(path).expanduser().resolve()
        return resolved.parent if (not resolved.is_dir() and resolved.name == "plugin.json") else resolved

    def add_plugin_dirs(self, dirs: Path | str | Iterable[Path | str]) -> tuple[PluginMetadata, ...]:
        """Register additional plugin search directories and refresh the catalog."""
        changed = False
        for resolved in normalize_dir_inputs(dirs):
            if resolved not in self._extra_plugin_dirs:
                self._extra_plugin_dirs.append(resolved)
                changed = True
        return self.reload_catalog() if changed else self._catalog

    def _iter_window_actions(self, ignored: set[QAction]) -> Iterator[QAction]:
        window = self.viewer.window_handle
        if (menubar := window.menuBar()) is not None:
            for top_act in menubar.actions():
                if (sub := top_act.menu()) is not None:
                    for act in _iter_menu_actions(sub):
                        if act not in ignored:
                            yield act
        for act in window.actions():
            if act not in ignored:
                yield act

    def _foreign_window_shortcuts(self, *, ignored_actions: set[QAction] | None = None) -> set[str]:
        ignored = (
            {act for pid, act in self._catalog_actions.items() if pid in self._catalog_by_id}
            if ignored_actions is None else ignored_actions
        )
        return {act.shortcut().toString() for act in self._iter_window_actions(ignored) if not act.shortcut().isEmpty()}

    def _existing_shortcut_action(self, shortcut: str, *, ignore: set[QAction] | None = None) -> QAction | None:
        if not shortcut or (target := QKeySequence(shortcut)).isEmpty():
            return None
        return next((act for act in self._iter_window_actions(ignore or set()) if act.shortcut() == target), None)

    def discover_plugins(self) -> tuple[PluginMetadata, ...]:
        """Perform a zero-import scan of all configured plugin directories and legacy root plugins."""
        return discover_plugin_catalog(
            base_dir=self._base_dir, extra_dirs=self._extra_plugin_dirs,
            reserved_shortcuts=self._foreign_window_shortcuts(), normalize_shortcut=_normalize_shortcut_key,
        )

    def _first_non_catalog_anchor(self) -> QAction:
        catalog_set = set(self._catalog_actions.values())
        return next((act for act in self.menu.actions() if act not in catalog_set), self._separator)

    def _connect_open_action(self, action: QAction, target: Any) -> None:
        _disconnect_triggered(action)
        action.triggered.connect(lambda _c=False, t=target, a=action: self._trigger_open_from_menu(t, a))

    def _sync_segment_tooltip(self, entry: _RegisteredPlugin) -> None:
        if not (_qt_valid(entry.segment_button) and _qt_valid(entry.action)):
            return
        sc_seq = entry.action.shortcut()
        hint = sc_seq.toString(QKeySequence.SequenceFormat.NativeText) if not sc_seq.isEmpty() else ""
        entry.segment_button.setToolTip(f"{entry.name} ({hint})" if hint else entry.name)

    def _reconcile_path_actions(self, raw_by_id: dict[str, PluginMetadata], mounted_paths: set[Path]) -> None:
        source_to_id = {
            self._normalize_source_path(m.source_path): m.id for m in raw_by_id.values() if m.source_path is not None
        }
        for src_path, act in list(self._path_actions.items()):
            norm_src = self._normalize_source_path(src_path)
            promoted_id = source_to_id.get(norm_src) or next(
                (e.plugin_id for e in self._entries if e.action is act and e.plugin_id in raw_by_id), None
            )
            if promoted_id is not None:
                self._path_actions.pop(src_path, None)
                existing = self._catalog_actions.get(promoted_id)
                if existing is None or not _qt_valid(existing):
                    if _qt_valid(act):
                        self._connect_open_action(act, promoted_id)
                        self._catalog_actions[promoted_id] = act
                elif existing is not act:
                    for entry in self._entries:
                        if entry.action is act:
                            entry.action = existing
                            if getattr(entry.plugin, "_menu_action", None) is act:
                                _set_attr_quiet(entry.plugin, "_menu_action", existing)
                    _delete_menu_action(self.menu, act)
            elif not src_path.exists() and norm_src not in mounted_paths:
                self._path_actions.pop(src_path, None)
                _delete_menu_action(self.menu, act)

    def _prune_stale_catalog_actions(self, active_ids: set[str], mounted_ids: set[str]) -> None:
        for old_id in list(self._catalog_actions):
            if old_id not in active_ids and old_id not in mounted_ids:
                _delete_menu_action(self.menu, self._catalog_actions.pop(old_id))

    def _scan_catalog(self, reserved_shortcuts: Iterable[str] = ()) -> tuple[PluginMetadata, ...]:
        return discover_plugin_catalog(
            base_dir=self._base_dir, extra_dirs=self._extra_plugin_dirs,
            reserved_shortcuts=reserved_shortcuts, normalize_shortcut=_normalize_shortcut_key,
        )

    def _entry_matches_catalog_map(self, entry: _RegisteredPlugin, catalog_map: dict[str, PluginMetadata]) -> bool:
        if (cat_meta := catalog_map.get(entry.plugin_id)) is None:
            return False
        if entry.source_path is None or cat_meta.source_path is None:
            return True
        entry_src = self._normalize_source_path(entry.source_path)
        return entry_src == self._normalize_source_path(cat_meta.source_path) or (
            entry.plugin_id == "doodle_jump" and entry_src == self._doodle_path
        )

    def reload_catalog(self) -> tuple[PluginMetadata, ...]:
        """Rescan plugin sources and update launcher actions in the `Plugins` menu live."""
        raw_by_id = {m.id: m for m in self._scan_catalog()}
        raw_by_source = {self._normalize_source_path(m.source_path): m for m in raw_by_id.values() if m.source_path}
        claimed_ids = {e.plugin_id for e in self._entries}
        renamed_any = False
        for entry in self._entries:
            if entry.source_path is None or entry.plugin_id in raw_by_id:
                continue
            renamed_meta = raw_by_source.get(self._normalize_source_path(entry.source_path))
            if renamed_meta is None or renamed_meta.id in claimed_ids:
                continue
            old_id, new_id = entry.plugin_id, renamed_meta.id
            claimed_ids.discard(old_id)
            claimed_ids.add(new_id)
            entry.plugin_id, entry.name, entry.segment_label = new_id, renamed_meta.name, renamed_meta.segment_label
            for attr, val in (("plugin_id", new_id), ("name", renamed_meta.name), ("segment_label", renamed_meta.segment_label)):
                _set_attr_quiet(entry.plugin, attr, val)
            if _qt_valid(entry.segment_button):
                entry.segment_button.setText(entry.segment_label)
                entry.segment_button.setAccessibleName(entry.name)
            if entry.submenu is not None and _qt_valid(entry.submenu):
                entry.submenu.setTitle(entry.name)
            if old_id in self._catalog_actions:
                old_act = self._catalog_actions.pop(old_id)
                if new_id not in self._catalog_actions and _qt_valid(old_act):
                    self._connect_open_action(old_act, new_id)
                    self._catalog_actions[new_id] = old_act
                else:
                    _delete_menu_action(self.menu, old_act)
            renamed_any = True

        mounted_by_id = {e.plugin_id: e for e in self._entries if self._entry_matches_catalog_map(e, raw_by_id) or e.is_catalog}
        mounted_paths = {self._normalize_source_path(e.source_path) for e in self._entries if e.source_path is not None}
        self._reconcile_path_actions(raw_by_id, mounted_paths)
        self._prune_stale_catalog_actions(set(raw_by_id), set(mounted_by_id))

        reassigned = {act for pid, act in self._catalog_actions.items() if pid in raw_by_id and _qt_valid(act)}
        new_catalog = self._scan_catalog(self._foreign_window_shortcuts(ignored_actions=reassigned))
        new_by_id = {m.id: m for m in new_catalog}
        mounted_catalog_by_id = {e.plugin_id: e for e in self._entries if self._entry_matches_catalog_map(e, new_by_id)}
        self._prune_stale_catalog_actions(set(new_by_id), set(mounted_by_id))

        for act in self._catalog_actions.values():
            if _qt_valid(act):
                self.menu.removeAction(act)
        anchor, window = self._first_non_catalog_anchor(), self.viewer.window_handle
        for meta in new_catalog:
            act = self._catalog_actions.get(meta.id)
            if act is None or not _qt_valid(act):
                act = QAction(meta.menu_title, window)
                act.setCheckable(True)
                self._connect_open_action(act, meta.id)
                self._catalog_actions[meta.id] = act
            else:
                act.setText(meta.menu_title)
            act.setShortcut(meta.shortcut if meta.shortcut else QKeySequence())
            is_mounted = meta.id in mounted_catalog_by_id
            with QSignalBlocker(act):
                act.setChecked(is_mounted)
            if is_mounted:
                entry = mounted_catalog_by_id[meta.id]
                old_action = entry.action
                entry.metadata, entry.action, entry.is_catalog = meta, act, True
                if old_action is not act and getattr(entry.plugin, "_menu_action", None) is old_action:
                    _set_attr_quiet(entry.plugin, "_menu_action", act)
                self._sync_segment_tooltip(entry)
            self.menu.insertAction(anchor, act)
        for mounted_id, entry in mounted_by_id.items():
            if mounted_id in self._catalog_actions and mounted_id not in new_by_id:
                if _qt_valid(kept_act := self._catalog_actions[mounted_id]):
                    self.menu.insertAction(anchor, kept_act)
                self._sync_segment_tooltip(entry)
        self._catalog, self._catalog_by_id = new_catalog, new_by_id
        self.doodle_action = self._catalog_actions.get("doodle_jump")
        if renamed_any:
            self.viewer.update_selection()
        return self._catalog

    def _find_entry(self, plugin: Any) -> _RegisteredPlugin | None:
        return next((e for e in self._entries if e.plugin is plugin), None)

    def _find_entry_by_id(self, plugin_id: str) -> _RegisteredPlugin | None:
        cid = normalize_plugin_id(plugin_id)
        return next((e for e in self._entries if e.plugin_id == cid), None)

    def _reuse_mounted(self, entry: _RegisteredPlugin | None, *, activate: bool) -> Any | None:
        if entry is None:
            return None
        if getattr(entry.plugin, "mounted", True):
            if activate:
                self.activate_plugin(entry.plugin)
            return entry.plugin
        self.unregister_plugin(entry.plugin)
        return None

    def entry_for_widget(self, widget: QWidget | None) -> _RegisteredPlugin | None:
        return None if widget is None else next((e for e in self._entries if e.widget is widget), None)

    def _is_entry_popped_out(self, entry: _RegisteredPlugin) -> bool:
        return bool(getattr(entry.plugin, "is_popped_out", False)) or (
            entry.widget is not None and _qt_valid(entry.widget) and self.viewer.pages.indexOf(entry.widget) < 0
        )

    def _active_or_popped_entry(self) -> _RegisteredPlugin | None:
        if (docked := self.entry_for_widget(self.viewer.pages.currentWidget())) is not None:
            return docked
        return next((e for e in reversed(self._entries) if self._is_entry_popped_out(e)), None)

    def _reloadable_spec_for_entry(self, entry: _RegisteredPlugin) -> str | None:
        if self._entry_matches_catalog_map(entry, self._catalog_by_id):
            return entry.plugin_id
        if entry.source_path is not None:
            return str(entry.source_path) if entry.source_path.exists() else None
        return entry.plugin_id if entry.plugin_id in self._catalog_by_id else None

    def active_plugin_spec(self, *, reloadable_only: bool = False) -> str | None:
        """Return the active (or popped-out) plugin's catalog ID or source path string."""
        if (entry := self._active_or_popped_entry()) is None:
            return None
        if (spec := self._reloadable_spec_for_entry(entry)) is not None:
            return spec
        return None if reloadable_only else entry.plugin_id

    def mounted_plugin_specs(self) -> tuple[str, ...]:
        """Return reloadable specs (catalog ID or existing source path) for all mounted plugins."""
        specs: list[str] = []
        for entry in self._entries:
            if (spec := self._reloadable_spec_for_entry(entry)) is not None and spec not in specs:
                specs.append(spec)
        return tuple(specs)

    def _is_doodle_plugin(self, plugin: Any, source_path: Path | None = None) -> bool:
        explicit_id = getattr(plugin, "plugin_id", None)
        if isinstance(explicit_id, str) and normalize_plugin_id(explicit_id) == "doodle_jump":
            return True
        if source_path is not None:
            resolved = self._normalize_source_path(source_path)
            if resolved == self._doodle_path or resolved.name == "doodle_jump":
                return True
        cls_mod = getattr(type(plugin), "__module__", "")
        return cls_mod == "nf_doodle_plugin" or cls_mod.startswith("plugins.doodle_jump")

    def _infer_plugin_id(self, plugin: Any, source_path: Path | None = None, metadata: PluginMetadata | None = None) -> str:
        if metadata is not None and metadata.id:
            return normalize_plugin_id(metadata.id)
        explicit = getattr(plugin, "plugin_id", None)
        if isinstance(explicit, str) and explicit.strip() and explicit.strip() not in BASE_PLACEHOLDERS["plugin_id"]:
            return normalize_plugin_id(explicit)
        if self._is_doodle_plugin(plugin, source_path):
            return "doodle_jump"
        if source_path is not None:
            norm = self._normalize_source_path(source_path)
            return normalize_plugin_id(norm.name if norm.is_dir() else norm.stem)
        return normalize_plugin_id(getattr(plugin, "name", None) or type(plugin).__name__)

    def _mount_and_register(
        self, plugin: Any, *, metadata: PluginMetadata | None, source_path: Path | None, activate: bool = True,
    ) -> Any:
        canonical_meta = coerce_plugin_metadata(metadata) if metadata is not None else None
        resolved_source = self._normalize_source_path(source_path) if source_path is not None else None
        prior_page = self.viewer.pages.currentWidget()
        self._pending_context[id(plugin)] = (canonical_meta, resolved_source)
        try:
            mounted_w = plugin.mount(self.viewer, self.viewer.buffer)
            self.register_plugin(plugin, widget_hint=mounted_w if isinstance(mounted_w, QWidget) else None, source_path=resolved_source, metadata=canonical_meta)
        except Exception:
            eb = self._find_entry(plugin)
            orphan_w = (eb.widget if eb is not None else None) or getattr(plugin, "widget", None) or getattr(plugin, "workspace", None)
            try:
                if callable(unmount_fn := getattr(plugin, "unmount", None)) and getattr(plugin, "mounted", False):
                    unmount_fn()
            except Exception as rollback_err:  # noqa: BLE001
                _log_plugin_error("mount_rollback", plugin, rollback_err)
            finally:
                if self._find_entry(plugin) is not None:
                    self.unregister_plugin(plugin)
                if isinstance(orphan_w, QWidget) and _qt_valid(orphan_w) and orphan_w.parentWidget() is self.viewer.pages:
                    orphan_w.setParent(None)
                    orphan_w.deleteLater()
            if prior_page is not None and _qt_valid(prior_page) and self.viewer.pages.indexOf(prior_page) >= 0:
                self.viewer.pages.setCurrentWidget(prior_page)
            self.viewer.update_selection()
            raise
        finally:
            self._pending_context.pop(id(plugin), None)
        if activate:
            self.activate_plugin(plugin)
        else:
            if prior_page is not None and _qt_valid(prior_page) and self.viewer.pages.currentWidget() is not prior_page:
                self.viewer.pages.setCurrentWidget(prior_page)
            self.viewer.update_selection()
        return plugin

    def _matching_catalog_metadata_for_path(self, resolved: Path) -> PluginMetadata | None:
        target = self._normalize_source_path(resolved)
        if target == self._doodle_path and "doodle_jump" in self._catalog_by_id:
            return self._catalog_by_id["doodle_jump"]
        return next((m for m in self._catalog if m.source_path and self._normalize_source_path(m.source_path) == target), None)

    def _open_from_meta(self, meta: PluginMetadata, *, activate: bool) -> Any:
        existing = self._find_entry_by_id(meta.id)
        if existing is not None and not self._entry_matches_catalog_map(existing, {meta.id: meta}):
            self.unload_plugin(existing.plugin)
            existing = None
        if existing is None and meta.source_path is not None:
            existing = self._find_entry_by_source(self._normalize_source_path(meta.source_path))
        if (reused := self._reuse_mounted(existing, activate=activate)) is not None:
            return reused
        return self._mount_and_register(self._loader.instantiate_from_metadata(meta), metadata=meta, source_path=meta.source_path, activate=activate)

    def open_plugin(self, id_or_path: Any, *, activate: bool = True) -> Any:
        """Mount (if needed) and optionally activate a plugin by catalog ID, metadata, `.py` file, or folder."""
        if is_plugin_metadata(id_or_path):
            return self._open_from_meta(coerce_plugin_metadata(id_or_path), activate=activate)
        if isinstance(id_or_path, os.PathLike):
            return self._open_plugin_path(Path(id_or_path), activate=activate)
        if not (raw := str(id_or_path or "").strip()):
            raise ValueError("Plugin identifier or path must not be empty.")
        has_path_syntax = (
            os.sep in raw or "/" in raw or (os.altsep is not None and os.altsep in raw)
            or raw.endswith((".py", ".json")) or raw in (".", "..") or raw.startswith("~")
        )
        if not has_path_syntax:
            cid = normalize_plugin_id(raw)
            if cid not in self._catalog_by_id:
                self.reload_catalog()
            if (meta := self._catalog_by_id.get(cid)) is not None:
                return self._open_from_meta(meta, activate=activate)
            if (reused := self._reuse_mounted(self._find_entry_by_id(cid), activate=activate)) is not None:
                return reused
        candidate_path = Path(raw).expanduser()
        if has_path_syntax or candidate_path.exists():
            return self._open_plugin_path(candidate_path, activate=activate)
        raise ValueError(f"Unknown plugin ID or path: {id_or_path!r}")

    def mount_plugin(self, id_or_path: Any) -> Any:
        return self.open_plugin(id_or_path, activate=False)

    def _open_plugin_path(self, path: Path, *, activate: bool = True) -> Any:
        resolved = path.expanduser().resolve()
        if resolved.is_dir() or (resolved.is_file() and resolved.name == "plugin.json"):
            return self.load_plugin_folder(resolved if resolved.is_dir() else resolved.parent, activate=activate)
        return self.load_plugin_file(resolved, activate=activate)

    def open_doodle_plugin(self) -> Any:
        """Lazily import, mount once, and activate the Doodle Jump Neurofeedback plugin."""
        if self._doodle_plugin is not None:
            if getattr(self._doodle_plugin, "mounted", True):
                self.activate_plugin(self._doodle_plugin)
                return self._doodle_plugin
            if self._find_entry(self._doodle_plugin) is not None:
                self.unregister_plugin(self._doodle_plugin)
            self._doodle_plugin = None
        if (reused := self._reuse_mounted(self._find_entry_by_id("doodle_jump"), activate=True)) is not None:
            self._doodle_plugin = reused
        elif "doodle_jump" in self._catalog_by_id:
            self._doodle_plugin = self.open_plugin("doodle_jump", activate=True)
        elif self._doodle_path.is_file():
            self._doodle_plugin = self.load_plugin_file(self._doodle_path, activate=True)
        else:
            self._doodle_plugin = self._mount_and_register(resolve_plugin_from_module(importlib.import_module("nf_doodle_plugin")), metadata=None, source_path=self._doodle_path, activate=True)
        return self._doodle_plugin

    def _run_menu_action(self, error_title: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as error:  # noqa: BLE001
            QMessageBox.warning(self.viewer.window_handle, error_title, f"{error}")
            return None

    def _trigger_open_from_menu(self, target: Any, action: QAction) -> None:
        try:
            self.open_plugin(target, activate=True)
        except Exception as error:  # noqa: BLE001
            if _qt_valid(action):
                entry = self._resolve_registered_entry(target)
                with QSignalBlocker(action):
                    action.setChecked(entry is not None and getattr(entry.plugin, "mounted", True))
            QMessageBox.warning(self.viewer.window_handle, "Could not open plugin", f"{error}")

    def prompt_and_load_plugin(self) -> Any:
        path, _ = QFileDialog.getOpenFileName(self.viewer.window_handle, "Load Viewer Plugin", str(self._base_dir), "Python Plugin (*.py)")
        return self._run_menu_action("Could not load plugin", lambda: self.load_plugin_file(path)) if path else None

    def prompt_and_load_plugin_folder(self) -> Any:
        start_dir = str(p if (p := self._base_dir / "plugins").is_dir() else self._base_dir)
        folder = QFileDialog.getExistingDirectory(self.viewer.window_handle, "Load Viewer Plugin Folder", start_dir)
        return self._run_menu_action("Could not load plugin folder", lambda: self.load_plugin_folder(folder)) if folder else None

    def _reuse_catalog_or_source(self, resolved: Path, *, activate: bool) -> Any | None:
        if (catalog_meta := self._matching_catalog_metadata_for_path(resolved)) is not None:
            return self.open_plugin(catalog_meta.id, activate=activate)
        for entry in list(self._entries):
            if entry.source_path == resolved and (reused := self._reuse_mounted(entry, activate=activate)) is not None:
                return reused
        return None

    def load_plugin_file(self, path: Path | str, *, activate: bool = True) -> Any:
        """Load a `.py` plugin file (or plugin package folder), mount once, register, and activate it."""
        resolved = Path(path).expanduser().resolve()
        if resolved.is_dir() or (resolved.is_file() and resolved.name == "plugin.json"):
            return self.load_plugin_folder(resolved if resolved.is_dir() else resolved.parent, activate=activate)
        if not resolved.is_file():
            raise FileNotFoundError(f"Plugin file not found: {resolved}")
        if (reused_src := self._reuse_catalog_or_source(resolved, activate=activate)) is not None:
            return reused_src
        meta = inspect_plugin_metadata(resolved, strict=False)
        if meta is not None and (reused := self._reuse_mounted(self._find_entry_by_id(meta.id), activate=activate)) is not None:
            return reused
        ep = meta.entrypoint if meta is not None else ""
        attr_hint = ep.split(":", 1)[1].strip() if ":" in ep else ep.strip()
        plugin = resolve_plugin_from_module(self._loader.load_file_module(resolved), attr_hint=attr_hint)
        if meta is not None:
            apply_metadata_defaults(plugin, meta)
        inferred_id = self._infer_plugin_id(plugin, resolved, meta)
        if (reused := self._reuse_mounted(self._find_entry_by_id(inferred_id), activate=activate)) is not None:
            return reused
        return self._mount_and_register(plugin, metadata=meta, source_path=resolved, activate=activate)

    def load_plugin_folder(self, path: Path | str, *, activate: bool = True) -> Any:
        """Load a plugin package directory (`plugin.json`, `plugin.py`, or `__init__.py`), mount, and activate."""
        resolved = self._normalize_source_path(path)
        if not resolved.is_dir():
            raise FileNotFoundError(f"Plugin folder not found: {resolved}")
        if (reused_src := self._reuse_catalog_or_source(resolved, activate=activate)) is not None:
            return reused_src
        if (meta := inspect_plugin_metadata(resolved)) is None:
            raise FileNotFoundError(f"No plugin.json, plugin.py, or __init__.py with plugin entrypoint found in {resolved}")
        if (reused := self._reuse_mounted(self._find_entry_by_id(meta.id), activate=activate)) is not None:
            return reused
        return self._mount_and_register(self._loader.instantiate_from_metadata(meta), metadata=meta, source_path=resolved, activate=activate)

    def activate_plugin(self, plugin: Any) -> None:
        """Activate `plugin`'s page (via `activate_page()` or `viewer.pages`) and sync chrome."""
        if callable(activate_fn := getattr(plugin, "activate_page", None)):
            activate_fn()
        else:
            entry = self._find_entry(plugin)
            widget = entry.widget if entry is not None else (getattr(plugin, "widget", None) or getattr(plugin, "workspace", None))
            if isinstance(widget, QWidget) and _qt_valid(widget):
                if self.viewer.pages.indexOf(widget) < 0:
                    self.viewer.pages.addWidget(widget)
                self.viewer.pages.setCurrentWidget(widget)
        self.viewer.update_selection()

    @staticmethod
    def _call_menu_action_provider(provider: Any, window: Any) -> Any:
        try:
            sig = inspect.signature(provider)
        except (TypeError, ValueError):
            try:
                return provider(window)
            except TypeError:
                return provider()
        kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        return provider(window) if any(p.kind in kinds for p in sig.parameters.values()) else provider()

    def _ensure_plugin_submenu(self, entry: _RegisteredPlugin) -> None:
        if entry.submenu is not None:
            return
        plugin = entry.plugin
        provider = getattr(plugin, "plugin_menu_actions", None)
        if not callable(provider):
            provider = getattr(plugin, "menu_actions", None)
        if not callable(provider):
            return
        window = self.viewer.window_handle
        custom_actions = [a for a in (self._call_menu_action_provider(provider, window) or ()) if isinstance(a, QAction) and _qt_valid(a)]
        submenu = QMenu(entry.name, self.menu)
        act_open = QAction(f"Activate {entry.name}", submenu)
        act_open.triggered.connect(lambda _c=False, p=plugin: self._run_menu_action("Could not activate plugin", lambda: self.activate_plugin(p)))
        submenu.addAction(act_open)
        if custom_actions:
            submenu.addSeparator()
            seen_sc: set[str] = set()
            for act in custom_actions:
                if act.parent() is window:
                    act.setParent(submenu)
                if not act.shortcut().isEmpty():
                    raw_sc = act.shortcut().toString()
                    norm_sc = _normalize_shortcut_key(raw_sc)
                    if self._existing_shortcut_action(raw_sc, ignore={act}) is not None or (norm_sc and norm_sc in seen_sc):
                        act.setShortcut(QKeySequence())
                    elif norm_sc:
                        seen_sc.add(norm_sc)
                submenu.addAction(act)
        submenu.addSeparator()
        act_unload = QAction(f"Unload {entry.name}", submenu)
        act_unload.triggered.connect(lambda _c=False, p=plugin: self._run_menu_action("Could not unload plugin", lambda: self.unload_plugin(p)))
        submenu.addAction(act_unload)
        self.menu.insertMenu(self._separator, submenu)
        entry.submenu, entry.custom_actions = submenu, list(custom_actions)

    def _submenu_insert_anchor(self) -> QAction:
        return next((e.submenu.menuAction() for e in self._entries if e.submenu is not None and _qt_valid(e.submenu)), self._separator)

    def _resolve_or_create_action(
        self, plugin: Any, plugin_id: str, full_name: str, resolved_source: Path | None, effective_meta: PluginMetadata | None,
    ) -> tuple[QAction, bool]:
        cat_meta = self._catalog_by_id.get(plugin_id)
        matches_src = (
            resolved_source is None or cat_meta is None or cat_meta.source_path is None
            or self._normalize_source_path(cat_meta.source_path) == resolved_source
            or (plugin_id == "doodle_jump" and resolved_source == self._doodle_path)
        )
        if plugin_id in self._catalog_actions and matches_src:
            if plugin_id == "doodle_jump":
                self._doodle_plugin = plugin
            return self._catalog_actions[plugin_id], True
        if self.doodle_action is not None and self._is_doodle_plugin(plugin, resolved_source) and matches_src:
            self._doodle_plugin = plugin
            return self.doodle_action, True
        menu_title = effective_meta.menu_title if (effective_meta and effective_meta.menu_title) else f"Open {full_name}"
        if resolved_source is not None and resolved_source in self._path_actions:
            if _qt_valid(existing_act := self._path_actions[resolved_source]):
                existing_act.setText(menu_title)
                self._connect_open_action(existing_act, resolved_source)
                return existing_act, False
            self._path_actions.pop(resolved_source, None)

        req_sc = str((effective_meta.shortcut if effective_meta and effective_meta.shortcut else "") or getattr(plugin, "shortcut", "") or "").strip()
        action = QAction(menu_title, self.viewer.window_handle)
        action.setCheckable(True)
        if req_sc and self._existing_shortcut_action(req_sc) is None:
            action.setShortcut(req_sc)
        if resolved_source is not None:
            self._path_actions[resolved_source] = action
            self._connect_open_action(action, resolved_source)
        else:
            action.triggered.connect(lambda _c=False, p=plugin: self._run_menu_action("Could not activate plugin", lambda: self.activate_plugin(p)))
        self.menu.insertAction(self._submenu_insert_anchor(), action)
        return action, False

    def _create_or_reuse_segment_button(self, plugin: Any, seg_label: str, full_name: str) -> QPushButton:
        existing_seg = getattr(plugin, "_segment_button", None)
        if isinstance(existing_seg, QPushButton) and _qt_valid(existing_seg) and existing_seg.parentWidget() is self.viewer.view_segment:
            return existing_seg
        from eeg_controls import MacPushButton

        seg_btn = MacPushButton(seg_label)
        seg_btn.setProperty("segment", True)
        seg_btn.setCheckable(True)
        seg_btn.setAutoExclusive(False)
        seg_btn.setFixedHeight(MATERIAL_METRICS["controlHeightCompact"])
        seg_btn.setFont(ui_font(12, QFont.Weight.Medium))
        seg_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        seg_btn.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        seg_btn.setAccessibleName(full_name)
        seg_btn.clicked.connect(lambda _c=False, p=plugin: self.activate_plugin(p))
        if (seg_layout := self.viewer.view_segment.layout()) is not None:
            seg_layout.addWidget(seg_btn)
        return seg_btn

    def _finalize_registered_entry(self, entry: _RegisteredPlugin) -> QAction:
        self._ensure_plugin_submenu(entry)
        with QSignalBlocker(entry.action):
            entry.action.setChecked(True)
        if getattr(entry.plugin, "_menu_action", None) is None:
            _set_attr_quiet(entry.plugin, "_menu_action", entry.action)
        self._sync_segment_tooltip(entry)
        self._safe_apply_light(entry.plugin, getattr(self.viewer, "light", False))
        self.viewer.update_selection()
        return entry.action

    def register_plugin(
        self, plugin: Any, *, widget_hint: QWidget | None = None, source_path: Path | None = None, metadata: Any = None,
    ) -> QAction:
        """Idempotently register `plugin` with `viewer.pages`, `#viewSegment`, and `Plugins` menu."""
        pending_meta, pending_source = self._pending_context.get(id(plugin), (None, None))
        effective_meta = coerce_plugin_metadata(metadata) if metadata is not None else pending_meta
        raw_source = source_path or pending_source
        resolved_source = self._normalize_source_path(raw_source) if raw_source is not None else None
        raw_widget = getattr(plugin, "widget", None) or getattr(plugin, "workspace", None) or widget_hint
        widget = raw_widget if isinstance(raw_widget, QWidget) else None

        if (existing := self._find_entry(plugin)) is not None:
            if widget is not None:
                existing.widget = widget
                if self.viewer.pages.indexOf(widget) < 0 and not bool(getattr(plugin, "is_popped_out", False)):
                    self.viewer.pages.addWidget(widget)
            if resolved_source is not None and existing.source_path is None:
                existing.source_path = resolved_source
            if effective_meta is not None and existing.metadata is None:
                existing.metadata = effective_meta
            return self._finalize_registered_entry(existing)

        if widget is not None and self.viewer.pages.indexOf(widget) < 0:
            self.viewer.pages.addWidget(widget)
        plugin_id = self._infer_plugin_id(plugin, resolved_source, effective_meta)
        if effective_meta is None and plugin_id in self._catalog_by_id:
            effective_meta = self._catalog_by_id[plugin_id]
        raw_plug_name = str(getattr(plugin, "name", "") or "").strip()
        if raw_plug_name in BASE_PLACEHOLDERS["name"]:
            raw_plug_name = ""
        full_name = str(raw_plug_name or (effective_meta.name if effective_meta is not None else "") or type(plugin).__name__).strip()
        seg_label = _compact_segment_label(plugin, effective_meta)
        had_path_action = resolved_source is not None and _qt_valid(self._path_actions.get(resolved_source))
        action, is_catalog = self._resolve_or_create_action(plugin, plugin_id, full_name, resolved_source, effective_meta)
        seg_btn = self._create_or_reuse_segment_button(plugin, seg_label, full_name)
        entry = _RegisteredPlugin(
            plugin=plugin, plugin_id=plugin_id, name=full_name, segment_label=seg_label,
            widget=widget, segment_button=seg_btn, action=action, source_path=resolved_source,
            metadata=effective_meta, is_catalog=is_catalog,
        )
        self._entries.append(entry)
        try:
            result_action = self._finalize_registered_entry(entry)
        except Exception:
            self.unregister_plugin(plugin)
            if not is_catalog and resolved_source is not None and not had_path_action:
                if self._path_actions.get(resolved_source) is action:
                    self._path_actions.pop(resolved_source, None)
                _delete_menu_action(self.menu, action)
            raise
        imp = getattr(self.viewer, "gteg_importer", None)
        in_replay = bool((imp and getattr(imp, "is_active", False)) or getattr(self.viewer, "replay_mode", False) or getattr(getattr(self.viewer, "buffer", None), "is_replay", False))
        if in_replay and imp is not None and callable(notify_fn := getattr(imp, "notify_plugin_replay", None)):
            notify_fn(plugin)
        elif (conn_err := str(getattr(self.viewer, "connection_error", "") or "")) and callable(handler := getattr(plugin, "on_connection_failed", None)):
            try:
                handler(conn_err)
            except Exception as error:  # noqa: BLE001
                _log_plugin_error("notify_connection_error", plugin, error)
        return result_action

    def _find_entry_by_source(self, resolved: Path) -> _RegisteredPlugin | None:
        return next((e for e in self._entries if e.source_path and self._normalize_source_path(e.source_path) == resolved), None)

    def _resolve_registered_entry(self, plugin_or_id: Any) -> _RegisteredPlugin | None:
        if plugin_or_id is None:
            return None
        if (direct := self._find_entry(plugin_or_id)) is not None:
            return direct
        if is_plugin_metadata(plugin_or_id):
            return self._find_entry_by_id(plugin_or_id.id)
        if isinstance(plugin_or_id, os.PathLike):
            resolved = self._normalize_source_path(Path(plugin_or_id))
            return self._find_entry_by_source(resolved) or self._find_entry_by_id(resolved.name if resolved.is_dir() else resolved.stem)
        if isinstance(plugin_or_id, str) and (raw := plugin_or_id.strip()):
            return self._find_entry_by_id(raw) or self._find_entry_by_source(self._normalize_source_path(Path(raw)))
        return None

    def unload_plugin(self, plugin_or_id: Any) -> bool:
        """Unmount and unregister a mounted plugin (by instance, ID, `PluginMetadata`, or `Path`)."""
        if (entry := self._resolve_registered_entry(plugin_or_id)) is None:
            return False
        plugin = entry.plugin
        widget = entry.widget or getattr(plugin, "widget", None) or getattr(plugin, "workspace", None)
        try:
            if callable(unmount_fn := getattr(plugin, "unmount", None)) and getattr(plugin, "mounted", True):
                unmount_fn()
        finally:
            if self._find_entry(plugin) is not None:
                self.unregister_plugin(plugin)
            if getattr(plugin, "mounted", False):
                _set_attr_quiet(plugin, "mounted", False)
            if isinstance(widget, QWidget) and _qt_valid(widget) and widget.parentWidget() is self.viewer.pages:
                widget.setParent(None)
                widget.deleteLater()
        return True

    def unload_active_plugin(self) -> bool:
        """Unload whichever mounted plugin owns the currently visible (or popped-out) workspace."""
        entry = self._active_or_popped_entry()
        return False if entry is None else self.unload_plugin(entry.plugin)

    def unregister_plugin(self, plugin: Any) -> bool:
        """Detach `plugin`'s page, submenu, and view-segment button cleanly without leaking QObjects."""
        pid = id(plugin)
        if pid in self._unregistering or (entry := self._find_entry(plugin)) is None:
            return False
        self._unregistering.add(pid)
        try:
            self._entries.remove(entry)
            if self._doodle_plugin is plugin:
                self._doodle_plugin = None
            for attr, target_obj in (("_menu_action", entry.action), ("_segment_button", entry.segment_button)):
                if getattr(plugin, attr, None) is target_obj:
                    _set_attr_quiet(plugin, attr, None)

            focused = QApplication.focusWidget()
            had_focus = focused is not None and (
                (_qt_valid(entry.segment_button) and focused is entry.segment_button)
                or (entry.widget is not None and _qt_valid(entry.widget) and (focused is entry.widget or entry.widget.isAncestorOf(focused)))
            )
            for act in entry.custom_actions:
                if _qt_valid(act):
                    act.setShortcut(QKeySequence())
                    _disconnect_triggered(act)
                    if entry.submenu is not None and _qt_valid(entry.submenu):
                        entry.submenu.removeAction(act)
                    act.setParent(None)
                    act.deleteLater()
            entry.custom_actions.clear()
            if entry.submenu is not None:
                submenu, entry.submenu = entry.submenu, None
                if _qt_valid(submenu):
                    menu_act = submenu.menuAction()
                    self.menu.removeAction(menu_act)
                    submenu.clear()
                    if _qt_valid(menu_act):
                        menu_act.deleteLater()
                    submenu.deleteLater()
            if entry.is_catalog and entry.plugin_id not in self._catalog_by_id:
                if self._catalog_actions.get(entry.plugin_id) is entry.action:
                    self._catalog_actions.pop(entry.plugin_id, None)
                if self.doodle_action is entry.action:
                    self.doodle_action = None
                _delete_menu_action(self.menu, entry.action)
            elif not entry.is_catalog and entry.source_path is not None and not entry.source_path.exists():
                if self._path_actions.get(entry.source_path) is entry.action:
                    self._path_actions.pop(entry.source_path, None)
                _delete_menu_action(self.menu, entry.action)
            elif (entry.is_catalog or entry.source_path is not None) and _qt_valid(entry.action):
                with QSignalBlocker(entry.action):
                    entry.action.setChecked(False)
            else:
                _delete_menu_action(self.menu, entry.action)
            if _qt_valid(entry.segment_button):
                if (seg_layout := self.viewer.view_segment.layout()) is not None:
                    seg_layout.removeWidget(entry.segment_button)
                entry.segment_button.setParent(None)
                entry.segment_button.deleteLater()
            if entry.widget is not None and _qt_valid(entry.widget):
                if self.viewer.pages.indexOf(entry.widget) >= 0:
                    was_cur = self.viewer.pages.currentWidget() is entry.widget
                    self.viewer.pages.removeWidget(entry.widget)
                    if was_cur:
                        self.viewer.pages.setCurrentWidget(self.viewer.montage)
                if entry.widget.parentWidget() is self.viewer.pages:
                    entry.widget.hide()
                    entry.widget.setParent(None)
            if had_focus and isinstance(fb := getattr(self.viewer, "map_view_button", None), QWidget) and _qt_valid(fb):
                fb.setFocus(Qt.FocusReason.OtherFocusReason)
            self.viewer.update_selection()
            return True
        finally:
            self._unregistering.discard(pid)

    def sync_segment_buttons(self, current_widget: QWidget | None) -> _RegisteredPlugin | None:
        """Update checked state of all registered plugin segment buttons and `Unload Active Plugin`."""
        active_entry: _RegisteredPlugin | None = None
        any_popped_out = False
        for entry in self._entries:
            latest_w = getattr(entry.plugin, "widget", None) or getattr(entry.plugin, "workspace", None)
            if isinstance(latest_w, QWidget) and _qt_valid(latest_w):
                entry.widget = latest_w
            if self._is_entry_popped_out(entry):
                any_popped_out = True
            is_active = entry.widget is not None and entry.widget is current_widget
            if is_active:
                active_entry = entry
            if _qt_valid(entry.segment_button):
                with QSignalBlocker(entry.segment_button):
                    entry.segment_button.setChecked(is_active)
            if _qt_valid(entry.action):
                with QSignalBlocker(entry.action):
                    entry.action.setChecked(True)
        if hasattr(self, "unload_active_action") and _qt_valid(self.unload_active_action):
            self.unload_active_action.setEnabled(active_entry is not None or any_popped_out)
        return active_entry

    def _safe_apply_light(self, plugin: Any, light: bool) -> None:
        try:
            if callable(on_appearance := getattr(plugin, "on_appearance_changed", None)):
                on_appearance(bool(light))
            elif callable(set_light := getattr(plugin, "set_light", None)):
                set_light(bool(light))
        except Exception as error:  # noqa: BLE001
            _log_plugin_error("notify_appearance", plugin, error)

    def notify_appearance(self, light: bool) -> None:
        for entry in tuple(self._entries):
            self._safe_apply_light(entry.plugin, light)

    def notify_connection_error(self, message: str) -> None:
        if not message:
            return
        for entry in tuple(self._entries):
            if callable(handler := getattr(entry.plugin, "on_connection_failed", None)):
                try:
                    handler(str(message))
                except Exception as error:  # noqa: BLE001
                    _log_plugin_error("notify_connection_error", entry.plugin, error)

    def unmount_all(self) -> None:
        for entry in tuple(self._entries):
            try:
                self.unload_plugin(entry.plugin)
            except Exception as error:  # noqa: BLE001
                _log_plugin_error("unmount_all", entry.plugin, error)
