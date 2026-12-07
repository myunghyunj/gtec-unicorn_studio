"""Pure-Python zero-import plugin metadata catalog, AST/JSON inspection, and module loader.

Top-level imports are strictly Python stdlib (zero `PySide6`, `eeg_plugin_sdk`, `scipy`,
`numpy`, or `nf_doodle_engine` imports) so startup catalog discovery incurs zero GUI or
DSP overhead.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import sys
import threading
import types
from typing import Any

DOODLE_PLUGIN_FILENAME = "nf_doodle_plugin.py"
DOODLE_MENU_TITLE = "Open Doodle Jump Neurofeedback"
DOODLE_SHORTCUT = "Ctrl+3"
LOAD_PLUGIN_SHORTCUT = "Ctrl+Shift+P"
PLUGIN_DIRS_ENV = "UNICORN_PLUGIN_DIRS"
AUTO_SHORTCUT_POOL: tuple[str, ...] = tuple(f"Ctrl+{n}" for n in range(3, 10))

BASE_PLACEHOLDERS: dict[str, set[str]] = {
    "plugin_id": {"", "custom_plugin"},
    "name": {"", "Custom Plugin"},
    "segment_label": {"", "Plugin"},
    "shortcut": {""},
}

_MODIFIER_ORDER: dict[str, int] = {"ctrl": 0, "alt": 1, "shift": 2, "meta": 3}
_MODIFIER_ALIASES: dict[str, str] = {"control": "ctrl", "option": "alt"}
_SCAN_ERRORS = (OSError, ValueError, TypeError, SyntaxError, UnicodeDecodeError, json.JSONDecodeError)

__all__ = [
    "AUTO_SHORTCUT_POOL",
    "BASE_PLACEHOLDERS",
    "DOODLE_MENU_TITLE",
    "DOODLE_PLUGIN_FILENAME",
    "DOODLE_SHORTCUT",
    "LOAD_PLUGIN_SHORTCUT",
    "PLUGIN_DIRS_ENV",
    "PluginMetadata",
    "PluginModuleLoader",
    "PluginSharedStore",
    "apply_metadata_defaults",
    "coerce_plugin_metadata",
    "default_shortcut_key",
    "discover_plugin_catalog",
    "inspect_plugin_metadata",
    "is_plugin_metadata",
    "normalize_dir_inputs",
    "normalize_plugin_id",
    "package_tree_stamp",
    "resolve_plugin_from_module",
]


@dataclass(frozen=True)
class PluginMetadata:
    """Zero-import descriptor for a discoverable viewer plugin."""

    id: str
    name: str
    segment_label: str
    menu_title: str
    shortcut: str = ""
    order: int = 100
    version: str = "1.0.0"
    description: str = ""
    source_path: Path | None = None
    entrypoint: str = "create_plugin"


class PluginSharedStore:
    """Thread-safe key/value state store shared across plugins on a single host."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._subscribers: list[Callable[[str, Any], None]] = []

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(str(key), default)

    def set(self, key: str, value: Any) -> None:
        k = str(key)
        with self._lock:
            self._data[k] = value
            subs = tuple(self._subscribers)
        for cb in subs:
            try:
                cb(k, value)
            except Exception:
                pass

    def update(self, mapping: Mapping[str, Any] | Iterable[tuple[str, Any]] = (), **kwargs: Any) -> None:
        items = dict(mapping)
        items.update(kwargs)
        for k, v in items.items():
            self.set(str(k), v)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def subscribe(self, callback: Callable[[str, Any], None]) -> Callable[[], None]:
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return _unsubscribe

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            return self._data[str(key)]

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return str(key) in self._data


def is_plugin_metadata(obj: Any) -> bool:
    """Return True for `PluginMetadata` from `eeg_plugin_catalog` or duck-typed `eeg_plugin_sdk`."""
    if isinstance(obj, PluginMetadata):
        return True
    if isinstance(obj, (type, str, bytes, os.PathLike)) or callable(getattr(obj, "mount", None)):
        return False
    return (
        isinstance(getattr(obj, "id", None), str)
        and isinstance(getattr(obj, "name", None), str)
        and isinstance(getattr(obj, "segment_label", None), str)
        and isinstance(getattr(obj, "menu_title", None), str)
        and isinstance(getattr(obj, "entrypoint", None), str)
        and hasattr(obj, "source_path")
    )


def _coerce_order(val: Any, default: int = 100) -> int:
    """Coerce an order value to `int`, rejecting `bool` / `None` / invalid values."""
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


def _coerce_optional_str(val: Any, default: str = "") -> str:
    """Coerce an optional string field so `None` / `bool` / blank becomes `default`."""
    if val is None or isinstance(val, bool):
        return default
    text = str(val).strip()
    return text if text else default


def normalize_plugin_id(raw: Any) -> str:
    """Normalize an arbitrary string or stem into a canonical lowercase `snake_case` ID."""
    text = re.sub(r"[^a-z0-9]+", "_", _coerce_optional_str(raw).lower()).strip("_")
    return text or "plugin"


_canonical_plugin_id = normalize_plugin_id


def _humanize_stem(stem: str) -> str:
    cleaned = re.sub(r"[_-]+", " ", _coerce_optional_str(stem)).strip()
    return cleaned.title() if cleaned else "Plugin"


def _compact_label_from_parts(segment_label: Any = None, short_name: Any = None, full_name: Any = None) -> str:
    if isinstance(segment_label, str) and segment_label.strip():
        return segment_label.strip()
    short_txt = _coerce_optional_str(short_name)
    name_txt = _coerce_optional_str(full_name)
    if short_txt:
        return short_txt[:14]
    return (name_txt.split()[0] if name_txt else "Plugin")[:14]


def coerce_plugin_metadata(obj: Any) -> PluginMetadata:
    """Convert a `PluginMetadata` or duck-typed SDK `PluginMetadata` into canonical `PluginMetadata`."""
    if isinstance(obj, PluginMetadata):
        return obj
    raw_src = getattr(obj, "source_path", None)
    pid = normalize_plugin_id(getattr(obj, "id", ""))
    name = _coerce_optional_str(getattr(obj, "name", None), _humanize_stem(pid))
    return PluginMetadata(
        id=pid,
        name=name,
        segment_label=_compact_label_from_parts(segment_label=getattr(obj, "segment_label", None), full_name=name),
        menu_title=_coerce_optional_str(getattr(obj, "menu_title", None), f"Open {name}"),
        shortcut=_coerce_optional_str(getattr(obj, "shortcut", None)),
        order=_coerce_order(getattr(obj, "order", 100), default=100),
        version=_coerce_optional_str(getattr(obj, "version", None), "1.0.0"),
        description=_coerce_optional_str(getattr(obj, "description", None)),
        source_path=Path(raw_src).expanduser() if raw_src is not None else None,
        entrypoint=_coerce_optional_str(getattr(obj, "entrypoint", None), "create_plugin"),
    )


def default_shortcut_key(shortcut: Any) -> str:
    """Pure-Python canonical key for shortcut deduplication without importing Qt."""
    text = _coerce_optional_str(shortcut)
    if not text:
        return ""
    normalized: list[str] = []
    for chord in re.split(r",\s+", text):
        raw_chord = chord.strip()
        if not raw_chord:
            continue
        trailing_plus = raw_chord.endswith("++") or raw_chord == "+"
        parts = [p.strip().lower() for p in (raw_chord[:-1] if trailing_plus else raw_chord).split("+") if p.strip()]
        if trailing_plus:
            parts.append("+")
        if not parts:
            continue
        mods, keys = [], []
        for idx, tok in enumerate(parts):
            mapped = _MODIFIER_ALIASES.get(tok, tok)
            if mapped in _MODIFIER_ORDER and idx < len(parts) - 1:
                if mapped not in mods:
                    mods.append(mapped)
            else:
                keys.append(mapped)
        mods.sort(key=lambda m: _MODIFIER_ORDER[m])
        normalized.append("+".join([*mods, *keys]))
    return ",".join(normalized)


def normalize_dir_inputs(dirs: Path | str | Iterable[Path | str] | None) -> list[Path]:
    """Normalize a single `str`/`Path` or iterable of directories into deduplicated resolved `Path`s."""
    if dirs is None:
        return []
    raw_items: Iterable[Any] = (dirs,) if isinstance(dirs, (str, os.PathLike)) else dirs
    out: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        raw = os.fspath(item) if isinstance(item, os.PathLike) else str(item or "")
        if not str(raw).strip():
            continue
        resolved = Path(str(raw).strip()).expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def _eval_ast_literal(node: ast.AST, consts: Mapping[str, Any]) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        pass
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None or v_node is None:
                raise ValueError("Unsupported dict unpacking in plugin manifest")
            out[_eval_ast_literal(k_node, consts)] = _eval_ast_literal(v_node, consts)
        return out
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_literal(el, consts) for el in node.elts)
    if isinstance(node, ast.List):
        return [_eval_ast_literal(el, consts) for el in node.elts]
    raise ValueError("Non-literal AST expression")


def _extract_assign_pairs(stmts: Sequence[ast.stmt], consts: dict[str, Any]) -> dict[str, Any]:
    extracted: dict[str, Any] = {}
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            targets = [stmt.target.id]
            value = stmt.value
        else:
            continue
        if not targets:
            continue
        try:
            val = _eval_ast_literal(value, consts)
        except ValueError:
            for key in targets:
                consts.pop(key, None)
            continue
        for key in targets:
            extracted[key] = val
            consts[key] = val
    return extracted


def _has_plugin_base(bases: Sequence[ast.expr]) -> bool:
    for base in bases:
        b_name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else "")
        if b_name == "BaseViewerPlugin" or b_name.endswith("Plugin"):
            return True
    return False


def _validate_module_part(mod_part: str, context_label: Path | str) -> list[str]:
    parts = mod_part.split(".")
    if not parts or not all(p.isidentifier() for p in parts):
        raise ValueError(f"Invalid entrypoint module {mod_part!r} in {context_label}")
    return parts


def _inspect_json_metadata(json_path: Path) -> PluginMetadata:
    pkg_dir = json_path.parent.resolve()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {json_path}")

    raw_id = _coerce_optional_str(data.get("id")) or _coerce_optional_str(data.get("plugin_id")) or pkg_dir.name
    name = _coerce_optional_str(data.get("name"), _humanize_stem(pkg_dir.name))
    raw_entry = _coerce_optional_str(data.get("entrypoint")) or (
        "plugin:create_plugin" if (pkg_dir / "plugin.py").is_file() else "__init__:create_plugin"
    )
    mod_part = raw_entry.split(":", 1)[0].strip() if ":" in raw_entry else ""
    if mod_part in ("", "__init__"):
        if not (pkg_dir / "__init__.py").is_file() and not (pkg_dir / "plugin.py").is_file():
            raise FileNotFoundError(f"Plugin folder {pkg_dir} is missing __init__.py / plugin.py")
    else:
        rel_mod = pkg_dir.joinpath(*_validate_module_part(mod_part, json_path))
        if not rel_mod.with_suffix(".py").is_file() and not (rel_mod / "__init__.py").is_file():
            raise FileNotFoundError(f"Plugin folder {pkg_dir} is missing entrypoint module {mod_part!r}")

    return PluginMetadata(
        id=normalize_plugin_id(raw_id),
        name=name,
        segment_label=_compact_label_from_parts(data.get("segment_label"), data.get("short_name"), name),
        menu_title=_coerce_optional_str(data.get("menu_title"), f"Open {name}"),
        shortcut=_coerce_optional_str(data.get("shortcut")),
        order=_coerce_order(data.get("order"), default=100),
        version=_coerce_optional_str(data.get("version"), "1.0.0"),
        description=_coerce_optional_str(data.get("description")),
        source_path=pkg_dir,
        entrypoint=raw_entry,
    )


def _inspect_py_metadata(
    py_path: Path,
    *,
    source_override: Path | None = None,
    default_id: str | None = None,
    entrypoint_prefix: str = "",
) -> PluginMetadata | None:
    resolved = py_path.resolve()
    tree = ast.parse(resolved.read_text(encoding="utf-8"), filename=str(resolved))
    top_consts: dict[str, Any] = {}
    top_assigns = _extract_assign_pairs(tree.body, top_consts)

    has_create_plugin = any(isinstance(s, ast.FunctionDef) and s.name == "create_plugin" for s in tree.body)
    entry_target_name: str | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PLUGIN_ENTRY" for t in stmt.targets):
            entry_target_name = stmt.value.id if isinstance(stmt.value, ast.Name) else "PLUGIN_ENTRY"
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "PLUGIN_ENTRY" and stmt.value is not None:
            entry_target_name = stmt.value.id if isinstance(stmt.value, ast.Name) else "PLUGIN_ENTRY"

    plugin_cls_name: str | None = None
    cls_attrs: dict[str, Any] = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.ClassDef):
            continue
        methods = {sub.name for sub in stmt.body if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))}
        matches_entry = entry_target_name is not None and stmt.name == entry_target_name
        looks_like_plugin = (
            matches_entry
            or _has_plugin_base(stmt.bases)
            or (stmt.name.endswith("Plugin") and ("mount" in methods or "create_widget" in methods or bool(stmt.bases)))
        )
        if looks_like_plugin:
            plugin_cls_name = stmt.name
            cls_attrs = _extract_assign_pairs(stmt.body, dict(top_consts))
            if matches_entry:
                break

    manifest = top_assigns.get("PLUGIN_MANIFEST")
    if not isinstance(manifest, dict) and not has_create_plugin and entry_target_name is None and plugin_cls_name is None:
        return None
    md = manifest if isinstance(manifest, dict) else {}

    is_legacy_doodle = resolved.name == DOODLE_PLUGIN_FILENAME
    raw_id = (
        _coerce_optional_str(md.get("id"))
        or _coerce_optional_str(md.get("plugin_id"))
        or _coerce_optional_str(cls_attrs.get("plugin_id"))
        or _coerce_optional_str(cls_attrs.get("id"))
        or ("doodle_jump" if is_legacy_doodle else (default_id or resolved.stem))
    )
    top_name = top_assigns.get("PLUGIN_NAME") if isinstance(top_assigns.get("PLUGIN_NAME"), str) else ""
    top_shortcut = top_assigns.get("PLUGIN_SHORTCUT") if isinstance(top_assigns.get("PLUGIN_SHORTCUT"), str) else ""
    name = (
        _coerce_optional_str(md.get("name"))
        or _coerce_optional_str(cls_attrs.get("name"))
        or _coerce_optional_str(top_name)
        or _humanize_stem(default_id or resolved.stem)
    )
    shortcut = (
        _coerce_optional_str(md.get("shortcut"))
        if "shortcut" in md
        else (_coerce_optional_str(cls_attrs.get("shortcut")) or _coerce_optional_str(top_shortcut))
    )
    default_order = 10 if is_legacy_doodle else 100
    order = _coerce_order(md.get("order"), default=_coerce_order(cls_attrs.get("order"), default=default_order))
    raw_entry = _coerce_optional_str(md.get("entrypoint")) or (
        "create_plugin" if has_create_plugin else ("PLUGIN_ENTRY" if entry_target_name is not None else (plugin_cls_name or "create_plugin"))
    )
    if entrypoint_prefix and ":" not in raw_entry:
        raw_entry = f"{entrypoint_prefix}:{raw_entry}"

    return PluginMetadata(
        id=normalize_plugin_id(raw_id),
        name=name,
        segment_label=_compact_label_from_parts(md.get("segment_label") or cls_attrs.get("segment_label"), md.get("short_name") or cls_attrs.get("short_name"), name),
        menu_title=_coerce_optional_str(md.get("menu_title")) or _coerce_optional_str(cls_attrs.get("menu_title")) or f"Open {name}",
        shortcut=shortcut,
        order=order,
        version=_coerce_optional_str(md.get("version")) or _coerce_optional_str(cls_attrs.get("version")) or "1.0.0",
        description=_coerce_optional_str(md.get("description")) or _coerce_optional_str(cls_attrs.get("description")),
        source_path=(source_override or resolved),
        entrypoint=raw_entry,
    )


def inspect_plugin_metadata(path: Path | str, *, strict: bool = True) -> PluginMetadata | None:
    """Extract `PluginMetadata` from a package directory, `plugin.json`, or `.py` file with zero imports."""
    target = Path(path).expanduser().resolve()
    try:
        if target.is_dir():
            manifest_json = target / "plugin.json"
            if manifest_json.is_file():
                return _inspect_json_metadata(manifest_json)
            for cand_mod in ("plugin", "__init__"):
                cand_py = target / f"{cand_mod}.py"
                if not cand_py.is_file():
                    continue
                try:
                    meta = _inspect_py_metadata(cand_py, source_override=target, default_id=target.name, entrypoint_prefix=cand_mod)
                except _SCAN_ERRORS:
                    if strict:
                        raise
                    continue
                if meta is not None:
                    return meta
            return None
        if target.is_file():
            if target.name == "plugin.json":
                return _inspect_json_metadata(target)
            if target.suffix.lower() == ".py":
                return _inspect_py_metadata(target)
        return None
    except _SCAN_ERRORS:
        if strict:
            raise
        return None


def _default_workspace_dir() -> Path:
    here = Path(__file__).resolve().parent
    if here.name == "src" and ((here.parent / "plugins").is_dir() or (here.parent / "pyproject.toml").is_file()):
        return here.parent
    return here


def discover_plugin_catalog(
    *,
    base_dir: Path | None = None,
    extra_dirs: Path | str | Iterable[Path | str] = (),
    env_dirs: str | None = None,
    reserved_shortcuts: Iterable[str] = (),
    normalize_shortcut: Callable[[str], str] | None = None,
) -> tuple[PluginMetadata, ...]:
    """Scan package manifests, `plugins/*.py`, and legacy `*_plugin.py` without importing any plugin module."""
    workspace_dir = (base_dir or _default_workspace_dir()).resolve()
    norm_fn = normalize_shortcut or default_shortcut_key
    raw_env = os.environ.get(PLUGIN_DIRS_ENV, "") if env_dirs is None else env_dirs
    env_chunks = [c for c in raw_env.split(os.pathsep) if c.strip()]
    user_dirs: list[Path] = []
    if env_dirs is None and PLUGIN_DIRS_ENV not in os.environ:
        try:
            for folder_name in ("gtec-Unicorn Studio", "Unicorn EEG Monitor"):
                cand_user_dir = Path.home() / "Documents" / folder_name / "plugins"
                if cand_user_dir.is_dir():
                    user_dirs.append(cand_user_dir)
        except OSError:
            pass
    search_roots = normalize_dir_inputs(
        [workspace_dir / "plugins", *normalize_dir_inputs(extra_dirs), *env_chunks, *user_dirs]
    )

    by_id: dict[str, PluginMetadata] = {}

    def _scan_one(candidate: Path) -> None:
        try:
            meta = inspect_plugin_metadata(candidate)
        except _SCAN_ERRORS:
            return
        if meta is not None and meta.id not in by_id:
            by_id[meta.id] = meta

    # (a) Package folders `<dir>/<pkg>/plugin.json` (and direct package dirs passed via --plugin-dir)
    for root in search_roots:
        if not root.is_dir():
            continue
        if (root / "plugin.json").is_file():
            _scan_one(root)
            continue
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if child.is_dir() and not child.name.startswith(("_", ".")) and (child / "plugin.json").is_file():
                _scan_one(child)

    # (b) Single-file `<dir>/<stem>.py` plugins (skip `__init__.py` and `_*`)
    for root in search_roots:
        if not root.is_dir() or (root / "plugin.json").is_file():
            continue
        try:
            py_files = sorted(root.glob("*.py"), key=lambda p: p.name.lower())
        except OSError:
            continue
        for py_file in py_files:
            if py_file.name != "__init__.py" and not py_file.name.startswith(("_", ".")):
                _scan_one(py_file)

    # (c) Legacy root `*_plugin.py` in `<workspace>/` (deduplicated against `plugins/` by `id`)
    if workspace_dir.is_dir():
        try:
            legacy_files = sorted(workspace_dir.glob("*_plugin.py"), key=lambda p: p.name.lower())
        except OSError:
            legacy_files = []
        for py_file in legacy_files:
            if not py_file.name.startswith(("_", ".")):
                _scan_one(py_file)

    ordered = sorted(by_id.values(), key=lambda m: (_coerce_order(m.order), m.name.lower(), m.id))
    claimed: set[str] = {norm for s in reserved_shortcuts if (norm := norm_fn(s))}
    resolved_list: list[PluginMetadata] = []
    needs_auto: list[bool] = []
    for meta in ordered:
        explicit_norm = norm_fn(meta.shortcut)
        if explicit_norm and explicit_norm not in claimed:
            claimed.add(explicit_norm)
            resolved_list.append(meta)
            needs_auto.append(False)
        else:
            resolved_list.append(replace(meta, shortcut=""))
            needs_auto.append(True)

    for idx, auto in enumerate(needs_auto):
        if not auto:
            continue
        for candidate in AUTO_SHORTCUT_POOL:
            cand_norm = norm_fn(candidate)
            if cand_norm and cand_norm not in claimed:
                claimed.add(cand_norm)
                resolved_list[idx] = replace(resolved_list[idx], shortcut=candidate)
                break
    return tuple(resolved_list)


def apply_metadata_defaults(plugin: Any, meta: PluginMetadata | None) -> None:
    """Fill missing or placeholder metadata attributes on an instantiated plugin."""
    if meta is None:
        return
    for attr, val in (("plugin_id", meta.id), ("name", meta.name), ("segment_label", meta.segment_label), ("shortcut", meta.shortcut)):
        cur = getattr(plugin, attr, None)
        if val and (not cur or str(cur) in BASE_PLACEHOLDERS[attr]):
            try:
                setattr(plugin, attr, val)
            except (AttributeError, TypeError):
                pass


def _instantiate_entry(target: Any, kwargs: Mapping[str, Any] | None = None) -> Any:
    if not (isinstance(target, type) or (callable(target) and not callable(getattr(target, "mount", None)))):
        return target
    if not kwargs:
        return target()
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return target(**kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return target(**kwargs)
    return target(**{k: v for k, v in kwargs.items() if k in sig.parameters})


def resolve_plugin_from_module(module: Any, attr_hint: str = "", kwargs: Mapping[str, Any] | None = None) -> Any:
    """Instantiate or return a plugin object from `module` following standard entry hooks."""
    if attr_hint and hasattr(module, attr_hint):
        return _instantiate_entry(getattr(module, attr_hint), kwargs)
    if callable(factory := getattr(module, "create_plugin", None)):
        return _instantiate_entry(factory, kwargs)
    if (entry := getattr(module, "PLUGIN_ENTRY", None)) is not None:
        return _instantiate_entry(entry, kwargs)
    doodle_cls = getattr(module, "DoodleJumpPlugin", None)
    if inspect.isclass(doodle_cls) and callable(getattr(doodle_cls, "mount", None)):
        return _instantiate_entry(doodle_cls, kwargs)

    fallback_cls: type | None = None
    for attr_name, cand in vars(module).items():
        if not (inspect.isclass(cand) and cand.__module__ == module.__name__ and callable(getattr(cand, "mount", None))):
            continue
        if attr_name.endswith("Plugin"):
            return _instantiate_entry(cand, kwargs)
        if fallback_cls is None and attr_name != "BaseViewerPlugin" and callable(getattr(cand, "create_widget", None)):
            fallback_cls = cand
    if fallback_cls is not None:
        return _instantiate_entry(fallback_cls, kwargs)
    raise ValueError(
        f"Module {getattr(module, '__name__', module)!r} defines no create_plugin(), "
        "PLUGIN_ENTRY, or *Plugin class with .mount(viewer, buffer)."
    )


def package_tree_stamp(pkg_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Return deterministic recursive `(rel_path, st_mtime_ns, st_size)` stamp of `.py` files."""
    entries: list[tuple[str, int, int]] = []
    try:
        for py_file in pkg_dir.rglob("*.py"):
            rel_parts = py_file.relative_to(pkg_dir).parts
            if "__pycache__" not in rel_parts and py_file.is_file():
                st = py_file.stat()
                entries.append(("/".join(rel_parts), st.st_mtime_ns, st.st_size))
    except OSError:
        pass
    entries.sort()
    return tuple(entries)


def _remove_stale_bytecode(py_path: Path) -> None:
    """Remove cached `.pyc` for `py_path` so same-second same-size edits recompile."""
    try:
        pyc_str = importlib.util.cache_from_source(str(py_path))
        if pyc_str:
            Path(pyc_str).unlink(missing_ok=True)
    except (OSError, NotImplementedError, ValueError):
        pass


def _remove_package_stale_bytecode(
    pkg_dir: Path, tree_stamp: Sequence[tuple[str, int, int]]
) -> None:
    for rel_path, _, _ in tree_stamp:
        _remove_stale_bytecode(pkg_dir / rel_path)
    importlib.invalidate_caches()


def _purge_sys_modules(prefix: str) -> None:
    dotted = f"{prefix}."
    removed_root = sys.modules.get(prefix)
    for key in [k for k in sys.modules if k == prefix or k.startswith(dotted)]:
        sys.modules.pop(key, None)
    if removed_root is not None and "." in prefix:
        parent_name, leaf = prefix.rsplit(".", 1)
        parent_mod = sys.modules.get(parent_name)
        if parent_mod is not None and getattr(parent_mod, leaf, None) is removed_root:
            try:
                delattr(parent_mod, leaf)
            except AttributeError:
                pass


def _spec_or_mod_matches_target(obj: Any, resolved: Path, *, is_dir: bool) -> bool:
    file_attr = getattr(obj, "__file__", None) or getattr(obj, "origin", None)
    if file_attr:
        try:
            p = Path(file_attr).resolve()
            if (p.parent if is_dir else p) == resolved:
                return True
        except OSError:
            pass
    if is_dir:
        locs = getattr(obj, "__path__", None) or getattr(obj, "submodule_search_locations", None) or ()
        for loc in locs:
            try:
                if Path(loc).resolve() == resolved:
                    return True
            except OSError:
                pass
    return False


class PluginModuleLoader:
    """Import and hot-reload single-file and package plugins safely with atomic rollback."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = (base_dir or _default_workspace_dir()).resolve()
        self._file_module_cache: dict[Path, tuple[tuple[int, int], Any]] = {}
        self._pkg_module_cache: dict[tuple[Path, str], tuple[tuple[tuple[str, int, int], ...], Any]] = {}
        self._pkg_stamps: dict[Path, tuple[tuple[str, int, int], ...]] = {}

    def clear_cache(self) -> None:
        self._file_module_cache.clear()
        self._pkg_module_cache.clear()
        self._pkg_stamps.clear()

    def _invalidate_pkg_cache(self, resolved_dir: Path) -> None:
        for key in [k for k in self._pkg_module_cache if k[0] == resolved_dir]:
            self._pkg_module_cache.pop(key, None)
        self._pkg_stamps.pop(resolved_dir, None)

    def _rollback_prefix(self, prefix: str, resolved_dir: Path, before_keys: set[str], *, full_purge: bool) -> None:
        if full_purge:
            _purge_sys_modules(prefix)
            self._invalidate_pkg_cache(resolved_dir)
            return
        dotted = f"{prefix}."
        removed: list[tuple[str, Any]] = []
        for k in list(sys.modules):
            if k not in before_keys and (k == prefix or k.startswith(dotted)):
                removed.append((k, sys.modules.pop(k, None)))
        for k, mod in removed:
            if mod is not None and "." in k:
                parent_name, leaf = k.rsplit(".", 1)
                if parent_name in before_keys and (parent_mod := sys.modules.get(parent_name)) is not None:
                    if getattr(parent_mod, leaf, None) is mod:
                        try:
                            delattr(parent_mod, leaf)
                        except AttributeError:
                            pass

    def _canonical_workspace_name(self, resolved: Path, *, is_dir: bool) -> str | None:
        src_dir = self.base_dir / "src"
        rel = None
        from_src = False
        if not is_dir and src_dir.is_dir():
            try:
                rel_src = resolved.relative_to(src_dir).with_suffix("")
                if len(rel_src.parts) == 1:
                    rel = rel_src
                    from_src = True
            except ValueError:
                pass
        if rel is None:
            try:
                rel = resolved.relative_to(self.base_dir)
                if not is_dir:
                    rel = rel.with_suffix("")
            except ValueError:
                return None
        if not rel.parts or not all(part.isidentifier() for part in rel.parts):
            return None
        if from_src or rel.parts[0] != "plugins":
            if len(rel.parts) != 1 or rel.parts[0] in sys.stdlib_module_names or rel.parts[0] in sys.builtin_module_names:
                return None
        elif (parent_pkg := sys.modules.get("plugins")) is not None:
            if not _spec_or_mod_matches_target(parent_pkg, self.base_dir / "plugins", is_dir=True):
                return None
        mod_name = ".".join(rel.parts)
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return mod_name if _spec_or_mod_matches_target(existing, resolved, is_dir=is_dir) else None
        try:
            spec = importlib.util.find_spec(mod_name)
        except (ImportError, ValueError, AttributeError):
            return None
        return mod_name if (spec is not None and _spec_or_mod_matches_target(spec, resolved, is_dir=is_dir)) else None

    def load_file_module(self, py_file: Path) -> Any:
        resolved = py_file.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Plugin file not found: {resolved}")
        importlib.invalidate_caches()
        for _path_root in (self.base_dir / "src", self.base_dir):
            if _path_root.is_dir() and str(_path_root) not in sys.path:
                sys.path.insert(0, str(_path_root))

        stat = resolved.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        canonical_name = self._canonical_workspace_name(resolved, is_dir=False)
        if canonical_name is not None:
            cached = self._file_module_cache.get(resolved)
            if cached is not None and cached[0] == stamp and sys.modules.get(canonical_name) is cached[1]:
                return cached[1]
            existing = sys.modules.get(canonical_name)
            if cached is not None and cached[0] != stamp and existing is not None:
                _remove_stale_bytecode(resolved)
                importlib.invalidate_caches()
                spec = importlib.util.spec_from_file_location(canonical_name, resolved)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not create module spec for {resolved}")
                fresh = importlib.util.module_from_spec(spec)
                sys.modules[canonical_name] = fresh
                try:
                    spec.loader.exec_module(fresh)
                except Exception:
                    sys.modules[canonical_name] = existing
                    if "." in canonical_name:
                        parent_name, leaf = canonical_name.rsplit(".", 1)
                        parent_mod = sys.modules.get(parent_name)
                        if parent_mod is not None:
                            setattr(parent_mod, leaf, existing)
                    raise
                if "." in canonical_name:
                    parent_name, leaf = canonical_name.rsplit(".", 1)
                    parent_mod = sys.modules.get(parent_name)
                    if parent_mod is not None:
                        setattr(parent_mod, leaf, fresh)
                module = fresh
            else:
                if existing is None:
                    _remove_stale_bytecode(resolved)
                    importlib.invalidate_caches()
                module = importlib.import_module(canonical_name)
            self._file_module_cache[resolved] = (stamp, module)
            return module

        digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:10]
        safe_stem = re.sub(r"[^a-zA-Z0-9_]", "_", resolved.stem) or "plugin"
        module_name = f"_unicorn_user_plugin_{safe_stem}_{digest}"
        cached = self._file_module_cache.get(resolved)
        if cached is not None and cached[0] == stamp and sys.modules.get(module_name) is cached[1]:
            return cached[1]

        _remove_stale_bytecode(resolved)
        importlib.invalidate_caches()
        spec = importlib.util.spec_from_file_location(module_name, resolved)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {resolved}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            self._file_module_cache.pop(resolved, None)
            raise
        self._file_module_cache[resolved] = (stamp, module)
        return module

    def load_package_module(self, pkg_dir: Path, mod_part: str) -> Any:
        resolved = pkg_dir.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Plugin folder not found: {resolved}")
        importlib.invalidate_caches()
        for _path_root in (self.base_dir / "src", self.base_dir):
            if _path_root.is_dir() and str(_path_root) not in sys.path:
                sys.path.insert(0, str(_path_root))

        init_file, plugin_file = resolved / "__init__.py", resolved / "plugin.py"
        target_sub = mod_part.strip()
        if target_sub in ("", "__init__"):
            target_sub = "plugin" if (not init_file.is_file() and plugin_file.is_file()) else "__init__"
        else:
            _validate_module_part(target_sub, resolved)

        tree_stamp = package_tree_stamp(resolved)
        cache_key = (resolved, target_sub)

        canonical_pkg = self._canonical_workspace_name(resolved, is_dir=True)
        if canonical_pkg is not None:
            target_import = canonical_pkg if target_sub == "__init__" else f"{canonical_pkg}.{target_sub}"
            cached = self._pkg_module_cache.get(cache_key)
            if cached is not None and cached[0] == tree_stamp and sys.modules.get(target_import) is cached[1]:
                return cached[1]
            prior_stamp = self._pkg_stamps.get(resolved)
            need_rebuild = prior_stamp is not None and prior_stamp != tree_stamp
            was_loaded = canonical_pkg in sys.modules
            if need_rebuild:
                _remove_package_stale_bytecode(resolved, tree_stamp)
                self._invalidate_pkg_cache(resolved)
                _purge_sys_modules(canonical_pkg)
            elif not was_loaded:
                _remove_package_stale_bytecode(resolved, tree_stamp)
            before_keys = set(sys.modules)
            try:
                if target_sub == "__init__" and not init_file.is_file():
                    raise ImportError(f"Plugin folder {resolved} has neither __init__.py nor plugin.py")
                module = importlib.import_module(target_import)
            except Exception:
                self._rollback_prefix(canonical_pkg, resolved, before_keys, full_purge=(need_rebuild or not was_loaded))
                raise
            self._pkg_stamps[resolved] = tree_stamp
            self._pkg_module_cache[cache_key] = (tree_stamp, module)
            return module

        digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:10]
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", resolved.name) or "pkg"
        pkg_name = f"_unicorn_pkg_{safe_name}_{digest}"
        expected_mod = pkg_name if target_sub == "__init__" else f"{pkg_name}.{target_sub}"
        cached = self._pkg_module_cache.get(cache_key)
        if cached is not None and cached[0] == tree_stamp and sys.modules.get(expected_mod) is cached[1]:
            return cached[1]

        pkg_up_to_date = self._pkg_stamps.get(resolved) == tree_stamp and pkg_name in sys.modules
        before_keys = set(sys.modules)
        if not pkg_up_to_date:
            _remove_package_stale_bytecode(resolved, tree_stamp)
            self._invalidate_pkg_cache(resolved)
            _purge_sys_modules(pkg_name)
        try:
            if not pkg_up_to_date:
                if init_file.is_file():
                    pkg_spec = importlib.util.spec_from_file_location(pkg_name, init_file, submodule_search_locations=[str(resolved)])
                    if pkg_spec is None or pkg_spec.loader is None:
                        raise ImportError(f"Could not create package spec for {resolved}")
                    pkg_mod = importlib.util.module_from_spec(pkg_spec)
                    sys.modules[pkg_name] = pkg_mod
                    pkg_spec.loader.exec_module(pkg_mod)
                else:
                    pkg_mod = types.ModuleType(pkg_name)
                    pkg_mod.__path__ = [str(resolved)]
                    pkg_mod.__package__ = pkg_name
                    pkg_spec = importlib.machinery.ModuleSpec(pkg_name, loader=None, is_package=True)
                    pkg_spec.submodule_search_locations = [str(resolved)]
                    pkg_mod.__spec__ = pkg_spec
                    sys.modules[pkg_name] = pkg_mod
            else:
                pkg_mod = sys.modules[pkg_name]

            if target_sub == "__init__":
                if not init_file.is_file():
                    raise ImportError(f"Plugin folder {resolved} has neither __init__.py nor plugin.py")
                module = pkg_mod
            else:
                rel_parts = target_sub.split(".")
                target_py = resolved.joinpath(*rel_parts).with_suffix(".py")
                if not target_py.is_file() and not resolved.joinpath(*rel_parts, "__init__.py").is_file():
                    raise FileNotFoundError(f"Plugin entrypoint module not found: {target_py}")
                module = importlib.import_module(f"{pkg_name}.{target_sub}")
        except Exception:
            self._rollback_prefix(pkg_name, resolved, before_keys, full_purge=not pkg_up_to_date)
            raise

        self._pkg_stamps[resolved] = tree_stamp
        self._pkg_module_cache[cache_key] = (tree_stamp, module)
        return module

    def instantiate_from_metadata(self, meta: PluginMetadata, *, kwargs: Mapping[str, Any] | None = None) -> Any:
        canonical = coerce_plugin_metadata(meta)
        if canonical.source_path is None:
            raise ValueError(f"Plugin {canonical.id!r} has no source_path")
        source = canonical.source_path.expanduser().resolve()
        if source.is_file() and source.name == "plugin.json":
            source = source.parent
        mod_part, attr_part = ([s.strip() for s in canonical.entrypoint.split(":", 1)] if ":" in canonical.entrypoint else ["", canonical.entrypoint.strip()])
        if source.is_dir():
            module = self.load_package_module(source, mod_part)
        elif source.is_file():
            module = self.load_file_module(source)
        else:
            raise FileNotFoundError(f"Plugin source not found: {source}")
        plugin = resolve_plugin_from_module(module, attr_hint=attr_part, kwargs=kwargs)
        apply_metadata_defaults(plugin, canonical)
        return plugin
