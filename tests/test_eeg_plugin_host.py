"""Unit & integration tests for `eeg_plugin_catalog`, `eeg_plugin_host`, and `view_eeg` restart/teardown."""

from __future__ import annotations

import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch
import weakref

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import view_eeg
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMenu, QPushButton, QWidget

import eeg_plugin_catalog
import eeg_plugin_host
from eeg_plugin_catalog import (
    PluginMetadata,
    PluginModuleLoader,
    _coerce_optional_str,
    _coerce_order,
    discover_plugin_catalog,
    inspect_plugin_metadata,
)
from eeg_plugin_host import PluginHost, _iter_menu_actions
from eeg_stream import DisplaySink
from eeg_window import ViewerWindow


def _write_simple_plugin_py(
    path: Path,
    *,
    plugin_id: str,
    name: str,
    seg: str,
    order: object = 50,
    shortcut: object = "",
    body_extra: str = "",
) -> Path:
    path.write_text(
        f"""from PySide6.QtWidgets import QLabel, QWidget
from eeg_plugin_sdk import BaseViewerPlugin, PluginContext

PLUGIN_MANIFEST = {{
    "id": {plugin_id!r},
    "name": {name!r},
    "segment_label": {seg!r},
    "order": {order!r},
    "shortcut": {shortcut!r},
}}

class _TestPlug(BaseViewerPlugin):
    def create_widget(self, ctx: PluginContext) -> QWidget:
        return QLabel({name!r})
{body_extra}

def create_plugin():
    return _TestPlug()
""",
        encoding="utf-8",
    )
    return path


class CatalogAndLoaderTest(unittest.TestCase):
    """Pure-Python catalog inspection, discovery hardening, and module loader tests."""

    def test_zero_heavy_imports_and_host_reexports(self) -> None:
        probe = r"""
import sys
import eeg_plugin_catalog
for mod in ("PySide6", "eeg_plugin_sdk", "scipy", "numpy", "nf_doodle_engine"):
    hits = [m for m in sys.modules if m == mod or m.startswith(mod + ".")]
    assert not hits, f"eeg_plugin_catalog imported forbidden {mod}: {hits[:5]}"

import eeg_plugin_host
for mod in ("eeg_plugin_sdk", "scipy", "nf_doodle_engine", "plugins.doodle_jump", "plugins.alpha_bar_trainer"):
    hits = [m for m in sys.modules if m == mod or m.startswith(mod + ".")]
    assert not hits, f"eeg_plugin_host imported forbidden {mod}: {hits[:5]}"

expected_all = [
    "AUTO_SHORTCUT_POOL",
    "DOODLE_MENU_TITLE",
    "DOODLE_PLUGIN_FILENAME",
    "DOODLE_SHORTCUT",
    "LOAD_PLUGIN_SHORTCUT",
    "PLUGIN_DIRS_ENV",
    "PluginHost",
    "PluginMetadata",
    "discover_plugin_catalog",
    "inspect_plugin_metadata",
]
assert eeg_plugin_host.__all__ == expected_all, eeg_plugin_host.__all__
assert eeg_plugin_host.PluginMetadata is eeg_plugin_catalog.PluginMetadata
assert hasattr(eeg_plugin_host, "QFileDialog")
print("IMPORTS_CLEAN_OK")
"""
        env = {
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": os.pathsep.join((str(WORKSPACE_DIR / "src"), str(WORKSPACE_DIR))),
        }
        proc = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("IMPORTS_CLEAN_OK", proc.stdout)

    def test_coerce_order_optional_str_and_null_bool_discovery_safety(self) -> None:
        self.assertEqual(_coerce_order(None, 100), 100)
        self.assertEqual(_coerce_order(True, 100), 100)
        self.assertEqual(_coerce_order(False, 100), 100)
        self.assertEqual(_coerce_order("not-an-int", 100), 100)
        self.assertEqual(_coerce_order(float("nan"), 100), 100)
        self.assertEqual(_coerce_order(float("inf"), 100), 100)
        self.assertEqual(_coerce_order(0, 100), 0)
        self.assertEqual(_coerce_order(-5, 100), -5)
        self.assertEqual(_coerce_order("25", 100), 25)

        self.assertEqual(_coerce_optional_str(None), "")
        self.assertEqual(_coerce_optional_str(True), "")
        self.assertEqual(_coerce_optional_str("   "), "")
        self.assertEqual(_coerce_optional_str(" Ctrl+5 "), "Ctrl+5")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Folder plugin with order: null & shortcut: null
            pkg_null = root / "null_order_pkg"
            pkg_null.mkdir()
            (pkg_null / "plugin.json").write_text(
                json.dumps({"id": "null_order_pkg", "name": "Null Order", "order": None, "shortcut": None}),
                encoding="utf-8",
            )
            (pkg_null / "plugin.py").write_text("def create_plugin(): return None\n", encoding="utf-8")

            # Folder plugin with order: true (must NOT coerce to 1 and sort before doodle_jump's 10)
            pkg_bool = root / "bool_order_pkg"
            pkg_bool.mkdir()
            (pkg_bool / "plugin.json").write_text(
                json.dumps({"id": "bool_order_pkg", "name": "Bool Order", "order": True}),
                encoding="utf-8",
            )
            (pkg_bool / "plugin.py").write_text("def create_plugin(): return None\n", encoding="utf-8")

            # Single-file plugin with order: None and shortcut: None in PLUGIN_MANIFEST
            py_null = root / "null_py_plug.py"
            py_null.write_text(
                'PLUGIN_MANIFEST = {"id": "null_py_plug", "name": "Null Py", "order": None, "shortcut": None}\n'
                "def create_plugin(): return None\n",
                encoding="utf-8",
            )

            m_py = inspect_plugin_metadata(py_null)
            self.assertIsNotNone(m_py)
            assert m_py is not None
            self.assertEqual(m_py.order, 100)
            self.assertEqual(m_py.shortcut, "")

            # Also verify single str/Path extra_dirs normalization works without iterating characters
            catalog = discover_plugin_catalog(base_dir=WORKSPACE_DIR, extra_dirs=str(root), env_dirs="")
            ids = [m.id for m in catalog]
            self.assertIn("null_order_pkg", ids)
            self.assertIn("bool_order_pkg", ids)
            self.assertIn("null_py_plug", ids)
            self.assertLess(ids.index("doodle_jump"), ids.index("bool_order_pkg"))
            self.assertLess(ids.index("doodle_jump"), ids.index("null_order_pkg"))

    def test_ast_reassigned_consts_json_entrypoint_validation_bases_and_init_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Reassigned constant must use final value (77), not stale first value (1)
            reassigned = root / "reassigned.py"
            reassigned.write_text(
                'ORDER = 1\n'
                'ORDER = 77\n'
                'PLUGIN_MANIFEST = {"id": "reassigned", "name": "Reassigned", "order": ORDER}\n'
                'def create_plugin(): return None\n',
                encoding="utf-8",
            )
            m_re = inspect_plugin_metadata(reassigned)
            self.assertIsNotNone(m_re)
            assert m_re is not None
            self.assertEqual(m_re.order, 77)

            # JSON entrypoint with path traversal / absolute path / invalid identifier rejected
            bad_pkg = root / "bad_ep"
            bad_pkg.mkdir()
            (bad_pkg / "plugin.py").write_text("def create_plugin(): return None\n", encoding="utf-8")
            for bad_ep in ("/abs/path:create_plugin", "../outside:create_plugin", "a-b:create_plugin"):
                (bad_pkg / "plugin.json").write_text(
                    json.dumps({"id": "bad_ep", "name": "Bad", "entrypoint": bad_ep}),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    inspect_plugin_metadata(bad_pkg)
                self.assertIsNone(inspect_plugin_metadata(bad_pkg, strict=False))

            # BaseViewerPlugin subclass without *Plugin name + PLUGIN_NAME / PLUGIN_SHORTCUT
            base_py = root / "custom_tool.py"
            base_py.write_text(
                'PLUGIN_NAME = "My Band Tool"\n'
                'PLUGIN_SHORTCUT = "Ctrl+8"\n'
                'class CustomBandTool(BaseViewerPlugin):\n'
                '    plugin_id = "custom_band_tool"\n'
                '    def create_widget(self, ctx): pass\n',
                encoding="utf-8",
            )
            m_base = inspect_plugin_metadata(base_py)
            self.assertIsNotNone(m_base)
            assert m_base is not None
            self.assertEqual(m_base.id, "custom_band_tool")
            self.assertEqual(m_base.name, "My Band Tool")
            self.assertEqual(m_base.shortcut, "Ctrl+8")
            self.assertEqual(m_base.entrypoint, "CustomBandTool")

            # Directory without plugin.json where plugin.py yields None -> falls back to __init__.py
            fb_pkg = root / "fallback_pkg"
            fb_pkg.mkdir()
            (fb_pkg / "plugin.py").write_text("HELPER = 123\n", encoding="utf-8")
            (fb_pkg / "__init__.py").write_text(
                'PLUGIN_MANIFEST = {"id": "fallback_pkg", "name": "Fallback Pkg"}\n'
                'def create_plugin(): return None\n',
                encoding="utf-8",
            )
            m_fb = inspect_plugin_metadata(fb_pkg)
            self.assertIsNotNone(m_fb)
            assert m_fb is not None
            self.assertEqual(m_fb.id, "fallback_pkg")
            self.assertEqual(m_fb.entrypoint, "__init__:create_plugin")

    def test_loader_nested_hot_reload_atomic_rollback_siblings_and_stdlib_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            loader = PluginModuleLoader(base_dir=root)

            # 1. Recursive rglob("*.py") stamp hot-reloads nested subpackage edits & ignores __pycache__
            nested_pkg = root / "ext_nested"
            sub_dir = nested_pkg / "sub"
            sub_dir.mkdir(parents=True)
            (nested_pkg / "__init__.py").write_text("", encoding="utf-8")
            (sub_dir / "__init__.py").write_text('VERSION = "v1"\n', encoding="utf-8")
            (nested_pkg / "a.py").write_text("from .sub import VERSION\nTAG = 'a:' + VERSION\n", encoding="utf-8")
            (nested_pkg / "b.py").write_text("from .sub import VERSION\nTAG = 'b:' + VERSION\n", encoding="utf-8")

            mod_a1 = loader.load_package_module(nested_pkg, "a")
            mod_b1 = loader.load_package_module(nested_pkg, "b")
            self.assertEqual(mod_a1.TAG, "a:v1")
            self.assertEqual(mod_b1.TAG, "b:v1")
            # Sibling load at same stamp must not clobber mod_a1 in sys.modules
            self.assertIs(sys.modules.get(mod_a1.__name__), mod_a1)

            # Edit nested sub/__init__.py with different size -> invalidates ALL cache keys for nested_pkg
            (sub_dir / "__init__.py").write_text('VERSION = "v2_updated"\n', encoding="utf-8")
            mod_a2 = loader.load_package_module(nested_pkg, "a")
            mod_b2 = loader.load_package_module(nested_pkg, "b")
            self.assertEqual(mod_a2.TAG, "a:v2_updated")
            self.assertEqual(mod_b2.TAG, "b:v2_updated")
            self.assertIsNot(mod_a2, mod_a1)

            # 2. Atomic sys.modules rollback on partial failure (both __init__ and target_sub failures)
            bad_pkg = root / "bad_rollback_pkg"
            bad_pkg.mkdir()
            (bad_pkg / "ok_helper.py").write_text("X = 1\n", encoding="utf-8")
            (bad_pkg / "__init__.py").write_text("from . import ok_helper\nraise RuntimeError('init boom')\n", encoding="utf-8")
            before_keys = set(sys.modules)
            with self.assertRaisesRegex(RuntimeError, "init boom"):
                loader.load_package_module(bad_pkg, "__init__")
            leaked = [k for k in sys.modules if k not in before_keys and "bad_rollback_pkg" in k]
            self.assertEqual(leaked, [])

            # Also rollback when target_sub fails after __init__ succeeded
            (bad_pkg / "__init__.py").write_text("from . import ok_helper\n", encoding="utf-8")
            (bad_pkg / "entry.py").write_text("raise RuntimeError('entry boom')\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "entry boom"):
                loader.load_package_module(bad_pkg, "entry")
            leaked_after_sub = [k for k in sys.modules if k not in before_keys and "bad_rollback_pkg" in k]
            self.assertEqual(leaked_after_sub, [])

            # 2b. Partial rollback when package is already loaded (`full_purge=False`) cleans parent child attr
            partial_pkg = root / "partial_attr_pkg"
            (partial_pkg / "sub").mkdir(parents=True)
            (partial_pkg / "__init__.py").write_text("ROOT_OK = True\n", encoding="utf-8")
            (partial_pkg / "good.py").write_text("VAL = 1\n", encoding="utf-8")
            (partial_pkg / "sub" / "__init__.py").write_text("SUB_LOADED = True\n", encoding="utf-8")
            (partial_pkg / "sub" / "broken.py").write_text("raise RuntimeError('sub broken')\n", encoding="utf-8")
            good_mod = loader.load_package_module(partial_pkg, "good")
            pkg_root_mod = sys.modules[good_mod.__package__]
            self.assertFalse(hasattr(pkg_root_mod, "sub"))
            with self.assertRaisesRegex(RuntimeError, "sub broken"):
                loader.load_package_module(partial_pkg, "sub.broken")
            self.assertIs(sys.modules.get(pkg_root_mod.__name__), pkg_root_mod)
            self.assertFalse(hasattr(pkg_root_mod, "sub"))

            # 3. Workspace files named like stdlib modules (`json.py`, `logging/`) NEVER collide with stdlib
            fake_json = root / "json.py"
            fake_json.write_text("MARKER = 'not_stdlib_json'\n", encoding="utf-8")
            loaded_json = loader.load_file_module(fake_json)
            self.assertEqual(loaded_json.MARKER, "not_stdlib_json")
            self.assertIsNot(loaded_json, json)
            self.assertIs(sys.modules["json"], json)

            fake_logging = root / "logging"
            fake_logging.mkdir()
            (fake_logging / "__init__.py").write_text("MARKER = 'not_stdlib_logging'\n", encoding="utf-8")
            loaded_logging = loader.load_package_module(fake_logging, "__init__")
            self.assertEqual(loaded_logging.MARKER, "not_stdlib_logging")
            self.assertNotEqual(loaded_logging.__name__, "logging")

            # 4. Canonical workspace plugin hot-reload on file edit (isolated sys.path/sys.modules)
            ws_plugins = root / "plugins"
            ws_plugins.mkdir()
            (ws_plugins / "__init__.py").write_text("", encoding="utf-8")
            ws_file = ws_plugins / "live_ws_plug.py"
            ws_file.write_text("REV = 1\n", encoding="utf-8")
            orig_path = list(sys.path)
            saved_plugins_mods = {
                k: v for k, v in sys.modules.items() if k == "plugins" or k.startswith("plugins.")
            }
            for k in list(saved_plugins_mods):
                sys.modules.pop(k, None)
            try:
                m1 = loader.load_file_module(ws_file)
                self.assertEqual(m1.REV, 1)
                ws_file.write_text("REV = 200  # modified size\n", encoding="utf-8")
                m2 = loader.load_file_module(ws_file)
                self.assertEqual(m2.REV, 200)
            finally:
                for k in [m for m in sys.modules if m == "plugins" or m.startswith("plugins.")]:
                    sys.modules.pop(k, None)
                sys.modules.update(saved_plugins_mods)
                sys.path[:] = orig_path

    def test_same_second_same_size_pyc_hot_reload_and_canonical_failed_reload_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            loader = PluginModuleLoader(base_dir=root)

            def _same_second_edit(py_file: Path, new_text: str) -> None:
                before = py_file.stat()
                py_file.write_text(new_text, encoding="utf-8")
                after = py_file.stat()
                self.assertEqual(after.st_size, before.st_size)
                # Pin int(st_mtime) identical to before while bumping st_mtime_ns within the same second.
                same_sec_ns = (before.st_mtime_ns // 1_000_000_000) * 1_000_000_000 + ((before.st_mtime_ns % 1_000_000_000 + 5_000_000) % 999_000_000)
                if same_sec_ns == before.st_mtime_ns:
                    same_sec_ns += 1_000_000
                os.utime(py_file, ns=(after.st_atime_ns, same_sec_ns))

            # 1. External single-file same-second same-size edit must never run stale .pyc
            ext_file = root / "ext_same_sec.py"
            ext_file.write_text("VAL = 1111\n", encoding="utf-8")
            m1 = loader.load_file_module(ext_file)
            self.assertEqual(m1.VAL, 1111)
            _same_second_edit(ext_file, "VAL = 2222\n")
            m2 = loader.load_file_module(ext_file)
            self.assertEqual(m2.VAL, 2222)

            # 2. External package nested file same-second same-size edit must never run stale .pyc
            pkg_dir = root / "pkg_same_sec"
            (pkg_dir / "sub").mkdir(parents=True)
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            sub_mod = pkg_dir / "sub" / "const.py"
            sub_mod.write_text("VAL = 1111\n", encoding="utf-8")
            (pkg_dir / "entry.py").write_text("from .sub.const import VAL\n", encoding="utf-8")
            pm1 = loader.load_package_module(pkg_dir, "entry")
            self.assertEqual(pm1.VAL, 1111)
            _same_second_edit(sub_mod, "VAL = 2222\n")
            pm2 = loader.load_package_module(pkg_dir, "entry")
            self.assertEqual(pm2.VAL, 2222)

            # 3. Canonical workspace same-second same-size edit & atomic rollback on failed reload
            ws_plugins = root / "plugins"
            ws_plugins.mkdir()
            (ws_plugins / "__init__.py").write_text("", encoding="utf-8")
            ws_file = ws_plugins / "ws_atomic_plug.py"
            ws_file.write_text("VAL = 1111\n", encoding="utf-8")

            orig_path = list(sys.path)
            saved_plugins_mods = {
                k: v for k, v in sys.modules.items() if k == "plugins" or k.startswith("plugins.")
            }
            for k in list(saved_plugins_mods):
                sys.modules.pop(k, None)
            try:
                wm1 = loader.load_file_module(ws_file)
                self.assertEqual(wm1.VAL, 1111)
                self.assertIs(sys.modules["plugins.ws_atomic_plug"], wm1)

                _same_second_edit(ws_file, "VAL = 2222\n")
                wm2 = loader.load_file_module(ws_file)
                self.assertEqual(wm2.VAL, 2222)
                self.assertIs(sys.modules["plugins.ws_atomic_plug"], wm2)
                self.assertIs(getattr(sys.modules["plugins"], "ws_atomic_plug", None), wm2)

                # Failing reload sets VAL = 9999 then raises -> sys.modules must stay at unpoisoned wm2!
                ws_file.write_text("VAL = 9999\nraise RuntimeError('canonical reload boom')\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "canonical reload boom"):
                    loader.load_file_module(ws_file)
                self.assertIs(sys.modules["plugins.ws_atomic_plug"], wm2)
                self.assertEqual(sys.modules["plugins.ws_atomic_plug"].VAL, 2222)
                self.assertEqual(wm2.VAL, 2222)
                self.assertIs(getattr(sys.modules["plugins"], "ws_atomic_plug", None), wm2)

                # Fixing the file reloads cleanly afterwards.
                ws_file.write_text("VAL = 3333\n", encoding="utf-8")
                wm3 = loader.load_file_module(ws_file)
                self.assertEqual(wm3.VAL, 3333)
                self.assertIs(sys.modules["plugins.ws_atomic_plug"], wm3)
                self.assertIs(getattr(sys.modules["plugins"], "ws_atomic_plug", None), wm3)
            finally:
                for k in [m for m in sys.modules if m == "plugins" or m.startswith("plugins.")]:
                    sys.modules.pop(k, None)
                sys.modules.update(saved_plugins_mods)
                sys.path[:] = orig_path


class PluginHostRuntimeTest(unittest.TestCase):
    """Offscreen Qt lifecycle tests for PluginHost fixes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        args = view_eeg.parse_args(["--simulate", "--notch", "off", "--amplitude", "0.001"])
        self.buffer = DisplaySink(60, notch=args.notch)
        self.window = QMainWindow()
        self.window.menuBar().setNativeMenuBar(False)
        self.addCleanup(self._cleanup_window)
        self.viewer = ViewerWindow(self.window, args, self.buffer)
        self.viewer.timer.stop()
        self.host = self.viewer.plugin_host
        self.window.show()
        self.app.processEvents()

    def _cleanup_window(self) -> None:
        self.host.unmount_all()
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_duck_typed_sdk_plugin_metadata_open_and_unload(self) -> None:
        import eeg_plugin_sdk

        sdk_catalog = eeg_plugin_sdk.discover_plugin_catalog(base_dir=WORKSPACE_DIR, env_dirs="")
        sdk_calm = next(m for m in sdk_catalog if m.id == "alpha_calm_trainer")
        self.assertIsNot(type(sdk_calm), eeg_plugin_host.PluginMetadata)

        plug = self.host.open_plugin(sdk_calm, activate=True)
        self.assertTrue(plug.mounted)
        self.assertIs(self.viewer.pages.currentWidget(), plug.widget)
        self.assertTrue(self.host.unload_plugin(sdk_calm))
        self.assertFalse(plug.mounted)
        # Ensure host PluginMetadata class identity was never mutated
        self.assertIs(eeg_plugin_host.PluginMetadata, eeg_plugin_catalog.PluginMetadata)

    def test_per_plugin_exception_isolation_and_unload_finally_cleanup(self) -> None:
        class _BrokenPlugin:
            plugin_id = "broken_plug"
            name = "Broken Plug"
            segment_label = "Broken"
            shortcut = ""

            def __init__(self) -> None:
                self.mounted = False
                self.widget: QWidget | None = None

            def mount(self, viewer, _buf):
                self.widget = QLabel("Broken")
                self.mounted = True
                viewer.register_plugin(self)
                return self.widget

            def on_appearance_changed(self, _light: bool) -> None:
                raise RuntimeError("appearance boom")

            def on_connection_failed(self, _msg: str) -> None:
                raise RuntimeError("disconnect boom")

            def unmount(self) -> None:
                raise RuntimeError("unmount boom")

        class _HealthyPlugin:
            plugin_id = "healthy_plug"
            name = "Healthy Plug"
            segment_label = "Healthy"
            shortcut = ""

            def __init__(self) -> None:
                self.mounted = False
                self.widget: QWidget | None = None
                self.lights: list[bool] = []
                self.errors: list[str] = []
                self.unmounted = False

            def mount(self, viewer, _buf):
                self.widget = QLabel("Healthy")
                self.mounted = True
                viewer.register_plugin(self)
                return self.widget

            def on_appearance_changed(self, light: bool) -> None:
                self.lights.append(bool(light))

            def on_connection_failed(self, msg: str) -> None:
                self.errors.append(str(msg))

            def unmount(self) -> None:
                self.unmounted = True
                self.mounted = False

        broken = _BrokenPlugin()
        healthy = _HealthyPlugin()
        stderr_buf = io.StringIO()
        with patch.object(sys, "stderr", stderr_buf):
            broken.mount(self.viewer, self.buffer)
            healthy.mount(self.viewer, self.buffer)
            self.host.notify_appearance(True)
            self.host.notify_connection_error("BT drop")
            self.host.unmount_all()

        self.assertIn(True, healthy.lights)
        self.assertEqual(healthy.errors, ["BT drop"])
        self.assertTrue(healthy.unmounted)
        self.assertFalse(broken.mounted)
        self.assertEqual(self.host.plugins, ())
        self.assertEqual(self.host.segment_buttons, ())
        err_text = stderr_buf.getvalue()
        self.assertIn("appearance boom", err_text)
        self.assertIn("disconnect boom", err_text)
        self.assertIn("unmount boom", err_text)

        # Direct unload_plugin still unregisters in finally even when unmount raises
        broken2 = _BrokenPlugin()
        with patch.object(sys, "stderr", io.StringIO()):
            broken2.mount(self.viewer, self.buffer)
        broken2_widget = broken2.widget
        with self.assertRaisesRegex(RuntimeError, "unmount boom"):
            self.host.unload_plugin(broken2)
        self.assertEqual(self.host.plugins, ())
        self.assertFalse(broken2.mounted)
        assert broken2_widget is not None
        self.assertIsNone(broken2_widget.parentWidget())

    def test_submenu_qaction_no_leak_provider_errors_cycle_guard_and_dedup(self) -> None:
        # 1. Repeated open/unload cycles of alpha_calm_trainer must leak 0 QActions and 0 plugin instances
        baseline_actions = len(self.window.findChildren(QAction))
        refs: list[weakref.ref] = []
        for _ in range(5):
            plug = self.host.open_plugin("alpha_calm_trainer", activate=True)
            refs.append(weakref.ref(plug))
            self.assertTrue(self.host.unload_plugin(plug))
            del plug
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.app.processEvents()
            gc.collect()

        after_actions = len(self.window.findChildren(QAction))
        self.assertLessEqual(after_actions, baseline_actions)
        self.assertEqual([r() for r in refs], [None] * 5)

        # 2. TypeError raised inside provider(window) must NOT be masked/retried as provider()
        calls: list[str] = []

        class _BadProviderPlugin:
            plugin_id = "bad_provider"
            name = "Bad Provider"
            segment_label = "BadProv"
            mounted = True

            def __init__(self) -> None:
                self.widget = QLabel("BadProv")

            def plugin_menu_actions(self, window):
                calls.append("called_with_window")
                raise TypeError("internal provider TypeError")

        bad_p = _BadProviderPlugin()
        with self.assertRaisesRegex(TypeError, "internal provider TypeError"):
            self.host.register_plugin(bad_p)
        self.assertEqual(calls, ["called_with_window"])
        self.assertEqual(self.host.plugins, ())
        self.assertEqual(self.host.segment_buttons, ())

        # 2b. BaseViewerPlugin raising in plugin_menu_actions(window) leaves zero zombie entries/buttons/actions
        import eeg_plugin_sdk

        class _BadSdkMenuPlugin(eeg_plugin_sdk.BaseViewerPlugin):
            plugin_id = "bad_sdk_menu"
            name = "Bad SDK Menu"
            segment_label = "BadSDK"

            def create_widget(self, ctx):
                return QLabel("BadSDK")

            def plugin_menu_actions(self, window):
                raise RuntimeError("sdk submenu boom")

        bad_sdk = _BadSdkMenuPlugin()
        with self.assertRaisesRegex(RuntimeError, "sdk submenu boom"):
            bad_sdk.mount(self.viewer, self.buffer)
        self.assertFalse(bad_sdk.mounted)
        self.assertEqual(self.host.plugins, ())
        self.assertEqual(self.host.segment_buttons, ())
        self.assertEqual([a for a in self.host.menu.actions() if "Bad SDK Menu" in a.text()], [])
        if bad_sdk.widget is not None:
            self.assertEqual(self.viewer.pages.indexOf(bad_sdk.widget), -1)

        # 3. Duplicate shortcuts within custom_actions are deduplicated
        class _DupShortcutPlugin:
            plugin_id = "dup_sc"
            name = "Dup Shortcut"
            segment_label = "DupSC"
            mounted = True

            def __init__(self) -> None:
                self.widget = QLabel("DupSC")
                self.acts: list[QAction] = []

            def plugin_menu_actions(self, window):
                a1 = QAction("Act 1", window)
                a1.setShortcut("Ctrl+Shift+8")
                a2 = QAction("Act 2", window)
                a2.setShortcut("Ctrl+Shift+8")
                self.acts = [a1, a2]
                return self.acts

        dup_p = _DupShortcutPlugin()
        self.host.register_plugin(dup_p)
        self.assertEqual(dup_p.acts[0].shortcut().toString(), "Ctrl+Shift+8")
        self.assertTrue(dup_p.acts[1].shortcut().isEmpty())
        self.host.unregister_plugin(dup_p)

        # 4. _iter_menu_actions handles cyclic menus without RecursionError
        m1 = QMenu("M1")
        m2 = QMenu("M2")
        m1.addMenu(m2)
        m2.addAction(m1.menuAction())
        walked = list(_iter_menu_actions(m1))
        self.assertGreaterEqual(len(walked), 2)
        m1.deleteLater()
        m2.deleteLater()

    def test_reload_catalog_path_promotion_deleted_shortcuts_ghost_cleanup_and_tooltips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ext_dir = Path(td) / "ext"
            ext_dir.mkdir()
            p1_path = _write_simple_plugin_py(
                ext_dir / "ext_plug.py",
                plugin_id="ext_plug",
                name="Ext Plug",
                seg="Ext1",
                order=30,
                shortcut="Ctrl+5",
            )

            # A. Load via load_plugin_file -> creates _path_actions; then add_plugin_dirs promotes cleanly
            p1 = self.host.load_plugin_file(p1_path, activate=True)
            self.assertEqual(len([a for a in self.host.menu.actions() if a.text() == "Open Ext Plug"]), 1)

            self.host.add_plugin_dirs(ext_dir)  # single Path input!
            ext_actions = [a for a in self.host.menu.actions() if a.text() == "Open Ext Plug"]
            self.assertEqual(len(ext_actions), 1, f"Duplicate actions found: {[(a.text(), a.shortcut().toString()) for a in ext_actions]}")
            self.assertEqual(ext_actions[0].shortcut().toString(), "Ctrl+5")
            self.assertIs(p1._menu_action, ext_actions[0])

            # B. Delete mounted catalog plugin & add second plugin wanting Ctrl+5 -> Ctrl+5 stays reserved!
            p1_path.unlink()
            _write_simple_plugin_py(
                ext_dir / "ext_plug_2.py",
                plugin_id="ext_plug_2",
                name="Ext Plug 2",
                seg="Ext2",
                order=31,
                shortcut="Ctrl+5",
            )
            self.host.reload_catalog()
            shortcut_map: dict[str, list[str]] = {}
            for act in self.host.menu.actions():
                sc = act.shortcut().toString()
                if sc:
                    shortcut_map.setdefault(sc, []).append(act.text())
            for sc, titles in shortcut_map.items():
                self.assertEqual(len(titles), 1, f"Ambiguous shortcut {sc}: {titles}")
            p2_act = self.host._catalog_actions["ext_plug_2"]
            self.assertEqual(p2_act.shortcut().toString(), "Ctrl+6")

            # C. Unload deleted catalog plugin -> dead action removed (no ghost left in Plugins menu)
            self.assertTrue(self.host.unload_plugin("ext_plug"))
            self.assertNotIn("ext_plug", self.host._catalog_actions)
            self.assertEqual([a for a in self.host.menu.actions() if a.text() == "Open Ext Plug"], [])

            # D. Tooltip sync on shortcut change & no fake shortcut tooltip when pool exhausted
            p2 = self.host.open_plugin("ext_plug_2", activate=True)
            entry2 = self.host._find_entry(p2)
            assert entry2 is not None
            self.assertIn(QKeySequence("Ctrl+6").toString(QKeySequence.SequenceFormat.NativeText), entry2.segment_button.toolTip())

            # Now Ctrl+5 is free again -> reload_catalog promotes ext_plug_2 to Ctrl+5 and updates tooltip!
            self.host.reload_catalog()
            self.assertEqual(self.host._catalog_actions["ext_plug_2"].shortcut().toString(), "Ctrl+5")
            self.assertIn(QKeySequence("Ctrl+5").toString(QKeySequence.SequenceFormat.NativeText), entry2.segment_button.toolTip())

            # Pool exhaustion: add 6 more plugins requesting no shortcut -> last one has empty shortcut & plain tooltip
            for i in range(6):
                _write_simple_plugin_py(
                    ext_dir / f"pool_{i}.py",
                    plugin_id=f"pool_{i}",
                    name=f"Pool {i}",
                    seg=f"P{i}",
                    order=40 + i,
                    shortcut="Ctrl+9",
                )
            self.host.reload_catalog()
            last_meta = next(m for m in self.host.available_plugins if m.id == "pool_5")
            self.assertEqual(last_meta.shortcut, "")
            p_last = self.host.open_plugin("pool_5", activate=False)
            p_last.shortcut = "Ctrl+9"  # raw attr should NOT leak into tooltip
            entry_last = self.host._find_entry(p_last)
            assert entry_last is not None
            self.assertEqual(entry_last.segment_button.toolTip(), "Pool 5")

    def test_cwd_shadowing_duplicate_id_stale_entry_menu_slot_rollback_and_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. CWD shadowing: unrelated directory matching catalog ID in CWD must NOT break open_plugin
            shadow = tmp / "alpha_calm_trainer"
            shadow.mkdir()
            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                calm = self.host.open_plugin("alpha_calm_trainer", activate=True)
                self.assertTrue(calm.mounted)
                self.assertEqual(calm.plugin_id, "alpha_calm_trainer")
                self.host.unload_plugin(calm)
            finally:
                os.chdir(orig_cwd)

            # 2. Duplicate plugin_id via load_plugin_file reuses mounted instance instead of duplicating
            f1 = _write_simple_plugin_py(tmp / "dup_a.py", plugin_id="same_id", name="Same One", seg="Same")
            f2 = _write_simple_plugin_py(tmp / "dup_b.py", plugin_id="same_id", name="Same Two", seg="Same2")
            p_first = self.host.load_plugin_file(f1, activate=True)
            p_second = self.host.load_plugin_file(f2, activate=True)
            self.assertIs(p_second, p_first)
            self.assertEqual(len(self.host.plugins), 1)

            # 3. Stale unmounted entry (`mounted` became False externally) is unregistered before remounting
            p_first._mounted = False
            p_fresh = self.host.load_plugin_file(f1, activate=True)
            self.assertIsNot(p_fresh, p_first)
            self.assertEqual(len(self.host.plugins), 1)
            self.assertEqual(len(self.host.segment_buttons), 1)

            # 4. _resolve_registered_entry resolves deleted string path & Path(".../plugin.json")
            f1.unlink()
            self.assertTrue(self.host.unload_plugin(str(f1)))
            self.assertEqual(self.host.plugins, ())

            pkg_dir = tmp / "json_resolve_pkg"
            pkg_dir.mkdir()
            (pkg_dir / "plugin.json").write_text(
                json.dumps({"id": "json_resolve_pkg", "name": "Json Resolve", "entrypoint": "plugin:create_plugin"}),
                encoding="utf-8",
            )
            _write_simple_plugin_py(pkg_dir / "plugin.py", plugin_id="json_resolve_pkg", name="Json Resolve", seg="JRes")
            self.host.load_plugin_folder(pkg_dir, activate=True)
            self.assertTrue(self.host.unload_plugin(pkg_dir / "plugin.json"))
            self.assertEqual(self.host.plugins, ())

            # 5. Menu action slot error handling unchecks action & calls QMessageBox.warning
            broken_py = tmp / "boom_open.py"
            broken_py.write_text(
                'PLUGIN_MANIFEST = {"id": "boom_open", "name": "Boom Open"}\n'
                'def create_plugin(): raise RuntimeError("load kaboom")\n',
                encoding="utf-8",
            )
            self.host.add_plugin_dirs([tmp])
            boom_act = self.host._catalog_actions["boom_open"]
            with patch("eeg_plugin_host.QMessageBox.warning") as warn_mock:
                boom_act.trigger()
            warn_mock.assert_called_once()
            self.assertIn("load kaboom", warn_mock.call_args.args[2])
            self.assertFalse(boom_act.isChecked())

            # 6. Partial mount rollback when mount() raises after viewer.register_plugin(self)
            class _HalfMountPlugin:
                plugin_id = "half_mount"
                name = "Half Mount"
                segment_label = "Half"
                mounted = True

                def __init__(self) -> None:
                    self.widget: QWidget | None = None
                    self._segment_button: QPushButton | None = None

                def mount(self, viewer, _buf):
                    self.widget = QLabel("Half")
                    viewer.register_plugin(self)
                    raise RuntimeError("failed mid-mount")

            half = _HalfMountPlugin()
            with self.assertRaisesRegex(RuntimeError, "failed mid-mount"):
                self.host._mount_and_register(half, metadata=None, source_path=None, activate=True)
            self.assertEqual(self.host.plugins, ())
            self.assertEqual(self.host.segment_buttons, ())
            assert half.widget is not None
            self.assertIsNone(half.widget.parentWidget())

            # 7. unregister_plugin clears plugin._segment_button & unload_plugin detaches orphan non-SDK widget
            class _CustomSegPlugin:
                plugin_id = "custom_seg"
                name = "Custom Seg"
                segment_label = "CSeg"
                mounted = True

                def __init__(self) -> None:
                    self.widget = QLabel("OrphanCheck")
                    self._segment_button = QPushButton("CSeg", self_view_seg)

            self_view_seg = self.viewer.view_segment
            custom_seg_p = _CustomSegPlugin()
            self.host.register_plugin(custom_seg_p)
            self.assertIsNotNone(custom_seg_p._segment_button)
            self.host.unload_plugin(custom_seg_p)
            self.assertIsNone(custom_seg_p._segment_button)
            self.assertIsNone(custom_seg_p.widget.parentWidget())

            # 8. _path_actions title refresh on hot-reload & open_doodle_plugin fallback assignment order
            hot_py = _write_simple_plugin_py(tmp / "hot_title.py", plugin_id="hot_title", name="Title V1", seg="TV1")
            p_v1 = self.host.load_plugin_file(hot_py, activate=True)
            self.assertEqual(self.host._path_actions[hot_py.resolve()].text(), "Open Title V1")
            self.assertTrue(self.host.unload_plugin(p_v1))
            _write_simple_plugin_py(hot_py, plugin_id="hot_title", name="Title V2 Updated", seg="TV2")
            p_v2 = self.host.load_plugin_file(hot_py, activate=True)
            self.assertEqual(self.host._path_actions[hot_py.resolve()].text(), "Open Title V2 Updated")
            self.assertTrue(self.host.unload_plugin(p_v2))

            # Fallback open_doodle_plugin does not set _doodle_plugin when _mount_and_register fails
            saved_catalog_by_id = dict(self.host._catalog_by_id)
            saved_doodle_path = self.host._doodle_path
            self.host._catalog_by_id.pop("doodle_jump", None)
            self.host._doodle_path = tmp / "nonexistent_nf_doodle.py"
            self.host._doodle_plugin = None
            fake_mod = types.ModuleType("nf_doodle_plugin")

            class _FailingDoodle:
                plugin_id = "doodle_jump"
                name = "Doodle Fail"
                mounted = False

                def mount(self, _v, _b):
                    raise RuntimeError("doodle mount boom")

            fake_mod.create_plugin = _FailingDoodle
            try:
                with patch("eeg_plugin_host.importlib.import_module", return_value=fake_mod):
                    with self.assertRaisesRegex(RuntimeError, "doodle mount boom"):
                        self.host.open_doodle_plugin()
                self.assertIsNone(self.host._doodle_plugin)
            finally:
                self.host._catalog_by_id = saved_catalog_by_id
                self.host._doodle_path = saved_doodle_path

        # 9. LinkedTimeCursor._show rejects bool rate and seconds without coercing True -> 1.0
        import numpy as np
        import pyqtgraph as pg
        from eeg_cursor import LinkedTimeCursor

        p_trace = pg.PlotWidget()
        p_tf = pg.PlotWidget()
        cursor = LinkedTimeCursor(p_trace, p_tf)
        try:
            trace_arr = np.arange(10, dtype=np.float32)
            cursor.set_data(trace_arr, trace_arr, True)
            cursor._show(0.0)
            self.assertIsNone(cursor.seconds)

            cursor.set_data(trace_arr, trace_arr, 250.0)
            cursor._show(True)
            self.assertIsNone(cursor.seconds)
            cursor._show(False)
            self.assertIsNone(cursor.seconds)
            cursor._show(np.bool_(True))
            self.assertIsNone(cursor.seconds)
            cursor._show(0.0)
            self.assertEqual(cursor.seconds, 0.0)
        finally:
            cursor.detach()
            p_trace.deleteLater()
            p_tf.deleteLater()

    def test_dead_path_action_rollback_late_replay_notify_and_gteg_replay_hardening(self) -> None:
        import numpy as np
        from gteg_format import write_gteg

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1. Dead QAction in _path_actions must NOT prevent rollback of newly created QAction (#66 Nit #2)
            bad_path_plug = _write_simple_plugin_py(
                tmp / "dead_act_plug.py",
                plugin_id="dead_act_plug",
                name="Dead Act Plug",
                seg="DeadAct",
                body_extra="\n    def plugin_menu_actions(self, window):\n        raise RuntimeError('dead act boom')\n",
            )
            resolved_bad = bad_path_plug.resolve()
            stale_act = QAction("Stale Dead Action", self.window)
            self.host._path_actions[resolved_bad] = stale_act
            stale_act.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.app.processEvents()

            with self.assertRaisesRegex(RuntimeError, "dead act boom"):
                self.host.load_plugin_file(bad_path_plug, activate=True)
            self.assertNotIn(resolved_bad, self.host._path_actions)
            self.assertEqual([a for a in self.host.menu.actions() if "Dead Act Plug" in a.text()], [])

            # 2. Pause -> import_file clears pause_caption/frozen_at/freeze_action (#68 Major #3)
            #    AND late-mounted plugin immediately receives notify_plugin_replay (#66 Major #1)
            fixture = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"
            self.assertTrue(fixture.is_file())
            self.buffer.step({
                "eeg": np.ones((20, 8), dtype=np.float32),
                "telemetry": np.column_stack((np.zeros((20, 7)), np.arange(20), np.ones(20))),
            })
            self.viewer.refresh(force=True)
            self.viewer.freeze.click()
            self.assertTrue(self.viewer.pause_caption.isVisible())
            self.assertTrue(self.viewer.frozen_at.isVisible())
            self.assertEqual(self.viewer.freeze_action.text(), "Resume display")

            self.assertTrue(self.viewer.gteg_importer.import_file(fixture))
            self.assertFalse(self.viewer.freeze.isChecked())
            self.assertIsNone(self.viewer._frozen_snapshot)
            self.assertFalse(self.viewer.pause_caption.isVisible())
            self.assertFalse(self.viewer.frozen_at.isVisible())
            self.assertEqual(self.viewer.freeze_action.text(), "Pause display")

            late_replays: list[Path] = []

            class _LateReplayPlug:
                plugin_id = "late_replay_plug"
                name = "Late Replay Plug"
                segment_label = "LateRep"
                mounted = False

                def __init__(self) -> None:
                    self.widget: QWidget | None = None

                def mount(self, viewer, _buf):
                    self.widget = QLabel("Late")
                    self.mounted = True
                    viewer.register_plugin(self)
                    return self.widget

                def load_replay_gteg(self, path: Path) -> None:
                    late_replays.append(Path(path))

                def unmount(self) -> None:
                    self.mounted = False

            late_plug = _LateReplayPlug()
            self.host._mount_and_register(late_plug, metadata=None, source_path=None, activate=False)
            self.assertEqual(late_replays, [fixture.resolve()])
            self.host.unload_plugin(late_plug)
            self.viewer.gteg_importer.stop_replay()

            # 3. EOF continuity reset (never stitch EOF -> 0) + faithful intra-recording gaps/rollbacks
            # 3a. Real 40-sample gap between samples 9 -> 10 in n=15 archive preserved on every loop,
            #     while EOF wraparound resets continuity cleanly instead of stitching 14 -> 0.
            n_gap = 15
            raw_gap = np.zeros((n_gap, 17), dtype=np.float32)
            raw_gap[:, :8] = np.arange(1, n_gap + 1, dtype=np.float32)[:, None]
            counts_gap = np.arange(n_gap, dtype=np.float32)
            counts_gap[10:] += 40.0
            raw_gap[:, 15] = counts_gap
            raw_gap[:, 16] = 1.0
            ts_gap = np.column_stack((np.arange(n_gap, dtype=np.float64), np.arange(n_gap) / 250.0))
            gap_path = tmp / "gap_at_10.gteg"
            write_gteg(gap_path, raw_gap, ts_gap, [])

            loop_resets: list[int] = []
            self.viewer.gteg_importer.replayLoopReset.connect(lambda: loop_resets.append(1))
            self.assertTrue(self.viewer.gteg_importer.import_file(gap_path))
            self.viewer.gteg_importer.timer.stop()
            # Initial seed had 15 samples + 40 NaN gap slots = 55 slots.
            self.assertEqual(self.buffer.timed_signal_snapshot(1.0)[-1], 54)
            self.assertEqual(self.viewer.gteg_importer.position_sample, 15)
            # Tick 1 wraps EOF -> 0: calls reset_replay_continuity(), emits replayLoopReset, delivers [0:10] (last=9).
            gen_before_wrap = self.buffer.source_generation
            anchor_gap = self.viewer.gteg_importer._transport_anchor_s
            self.viewer.gteg_importer._on_replay_tick(now=anchor_gap + 0.042)
            self.assertEqual(len(loop_resets), 1)
            self.assertGreater(self.buffer.source_generation, gen_before_wrap)
            self.assertEqual(self.viewer.gteg_importer.position_sample, 10)
            self.assertEqual(self.buffer.timed_signal_snapshot(1.0)[-1], 9)
            # Tick 2 stops cleanly at EOF [10:15] (5 samples = 20 ms), preserving the real 40-sample gap (last=54).
            self.viewer.gteg_importer._on_replay_tick(now=anchor_gap + 0.062)
            self.assertEqual(self.viewer.gteg_importer.position_sample, 15)
            self.assertEqual(self.buffer.timed_signal_snapshot(1.0)[-1], 54)
            self.viewer.gteg_importer.stop_replay()

            # 3b. Leading (0, 0) underrun at sample 0 + real intra-recording counter rollback (5009 -> 1)
            #     must preserve the real rollback instead of rewriting it as +1, and wrap cleanly at EOF.
            n_ur = 20
            raw_ur = np.zeros((n_ur, 17), dtype=np.float32)
            raw_ur[:, :8] = np.arange(1, n_ur + 1, dtype=np.float32)[:, None]
            raw_ur[0, 15] = 0.0
            raw_ur[0, 16] = 0.0
            raw_ur[1:10, 15] = np.arange(5001, 5010, dtype=np.float32)
            raw_ur[1:10, 16] = 1.0
            raw_ur[10:, 15] = np.arange(1, 11, dtype=np.float32)
            raw_ur[10:, 16] = 1.0
            ts_ur = np.column_stack((np.arange(n_ur, dtype=np.float64), np.arange(n_ur) / 250.0))
            ur_path = tmp / "leading_underrun_rollback.gteg"
            write_gteg(ur_path, raw_ur, ts_ur, [])

            self.assertTrue(self.viewer.gteg_importer.import_file(ur_path))
            self.viewer.gteg_importer.timer.stop()
            # Real rollback 5009 -> 1 reset DisplaySink at sample 10, retaining only post-rollback [10..19].
            snap_ur_seed = self.buffer.raw_snapshot(1.0)
            self.assertEqual(len(snap_ur_seed), 10)
            self.assertEqual(float(snap_ur_seed[0, 0]), 11.0)
            self.assertEqual(float(snap_ur_seed[-1, 0]), 20.0)
            # Tick 1 wraps cleanly to [0:10]: 1 leading NaN underrun + 9 samples [5001..5009] = 10 slots.
            anchor_ur = self.viewer.gteg_importer._transport_anchor_s
            self.viewer.gteg_importer._on_replay_tick(now=anchor_ur + 0.042)
            snap_ur_wrap = self.buffer.raw_snapshot(1.0)
            self.assertEqual(len(snap_ur_wrap), 10)
            self.assertTrue(np.isnan(snap_ur_wrap[0, 0]))
            self.assertEqual(float(snap_ur_wrap[1, 0]), 2.0)
            self.assertEqual(float(snap_ur_wrap[-1, 0]), 10.0)
            self.viewer.gteg_importer.stop_replay()

            # 4. Legacy float32-quantized counters >= 2**24 and near 2**32 (4294967296.0)
            n_q = 40
            raw_q = np.zeros((n_q, 17), dtype=np.float32)
            raw_q[:, :8] = 12.0
            raw_q[:, 15] = np.arange(1 << 24, (1 << 24) + n_q, dtype=np.int64).astype(np.float32)
            raw_q[:, 16] = 1.0
            ts_q = np.column_stack((np.arange(n_q, dtype=np.float64), np.arange(n_q) / 250.0))
            q_path = tmp / "quantized_24.gteg"
            write_gteg(q_path, raw_q, ts_q, [])
            self.assertTrue(self.viewer.gteg_importer.import_file(q_path))
            self.viewer.gteg_importer.timer.stop()
            snap_q = self.buffer.raw_snapshot(1.0)
            self.assertEqual(len(snap_q), n_q)
            self.assertTrue(np.isfinite(snap_q).all())
            self.viewer.gteg_importer.stop_replay()

            raw_top = np.zeros((10, 17), dtype=np.float32)
            raw_top[:, :8] = 9.0
            raw_top[:5, 15] = np.array([2**32 - 5, 2**32 - 4, 2**32 - 3, 2**32 - 2, 2**32 - 1], dtype=np.float32)
            raw_top[5:, 15] = np.arange(5, dtype=np.float32)
            raw_top[:, 16] = 1.0
            ts_top = np.column_stack((np.arange(10, dtype=np.float64), np.arange(10) / 250.0))
            top_path = tmp / "quantized_u32_top.gteg"
            write_gteg(top_path, raw_top, ts_top, [])
            self.assertTrue(self.viewer.gteg_importer.import_file(top_path))
            self.viewer.gteg_importer.timer.stop()
            snap_top = self.buffer.raw_snapshot(1.0)
            self.assertEqual(len(snap_top), 10)
            self.assertTrue(np.isfinite(snap_top).all())
            self.viewer.gteg_importer.stop_replay()

    def test_gteg_channel_schema_validation_and_remapping(self) -> None:
        import numpy as np
        from gteg_format import CHANNEL_NAMES, write_gteg

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n = 30
            ts = np.column_stack((np.arange(n, dtype=np.float64), np.arange(n) / 250.0))

            # 1. Valid permutation of EEG channels (Oz at col 0, Fz at col 6) -> remapped to canonical order!
            raw_perm = np.zeros((n, 17), dtype=np.float32)
            # Put unique signature value per logical electrode into permuted columns:
            # col 0 = Oz (70.0), col 1 = C3 (20.0), col 2 = Cz (30.0), col 3 = C4 (40.0),
            # col 4 = Pz (50.0), col 5 = PO7 (60.0), col 6 = Fz (10.0), col 7 = PO8 (80.0)
            col_vals = [70.0, 20.0, 30.0, 40.0, 50.0, 60.0, 10.0, 80.0]
            for c_idx, val in enumerate(col_vals):
                raw_perm[:, c_idx] = val
            raw_perm[:, 14] = 82.0
            raw_perm[:, 15] = np.arange(100, 100 + n, dtype=np.float32)
            raw_perm[:, 16] = 1.0
            perm_names = ["Oz", "C3", "Cz", "C4", "Pz", "PO7", "Fz", "PO8", *CHANNEL_NAMES[8:]]
            perm_path = tmp / "reordered_eeg.gteg"
            write_gteg(perm_path, raw_perm, ts, [], manifest_extra={"channel_names": perm_names})

            self.assertTrue(self.viewer.gteg_importer.import_file(perm_path))
            self.viewer.gteg_importer.timer.stop()
            snap = self.buffer.raw_snapshot(1.0)
            self.assertEqual(len(snap), n)
            # Canonical DisplaySink order is Fz, C3, Cz, C4, Pz, PO7, Oz, PO8 -> 10, 20, 30, 40, 50, 60, 70, 80!
            np.testing.assert_allclose(snap[-1], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
            self.viewer.gteg_importer.stop_replay()

            # 2. Case-insensitive schema + telemetry aliases & swapped battery/counter columns via manifest["schema"].
            raw_alias = np.zeros((n, 17), dtype=np.float32)
            for c_idx, val in enumerate(col_vals):
                raw_alias[:, c_idx] = val
            # Swap battery (col 15) and sample_counter (col 14), use "valid" at col 16
            raw_alias[:, 14] = np.arange(200, 200 + n, dtype=np.float32)
            raw_alias[:, 15] = 77.0
            raw_alias[:, 16] = 1.0
            alias_path = tmp / "schema_aliases.gteg"
            write_gteg(
                alias_path,
                raw_alias,
                ts,
                [],
                manifest_extra={
                    "schema": {
                        "eeg_channels": ["oz", "c3", "cz", "c4", "pz", "po7", "fz", "po8"],
                        "telemetry_channels": [
                            "accel_x", "accel_y", "accel_z",
                            "gyro_x", "gyro_y", "gyro_z",
                            "sample_counter", "battery", "valid",
                        ],
                    }
                },
            )
            self.assertTrue(self.viewer.gteg_importer.import_file(alias_path))
            self.viewer.gteg_importer.timer.stop()
            snap_a, aux_a, _ = self.buffer.snapshot(1.0)
            np.testing.assert_allclose(snap_a[-1], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
            self.assertEqual(aux_a[6], 77.0)
            self.assertEqual(aux_a[7], 200 + n - 1)
            self.assertEqual(aux_a[8], 1.0)
            self.viewer.gteg_importer.stop_replay()

            # 3. Invalid channel schemas (duplicate, missing electrode, unknown labels) rejected cleanly.
            bad_cases = [
                ("dup_eeg.gteg", {"channel_names": ["Fz", "Fz", "Cz", "C4", "Pz", "PO7", "Oz", "PO8", *CHANNEL_NAMES[8:]]}),
                ("missing_eeg.gteg", {"eeg_channels": ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz"]}),
                ("unknown_eeg.gteg", {"channel_names": ["EEG1", "EEG2", "EEG3", "EEG4", "EEG5", "EEG6", "EEG7", "EEG8", *CHANNEL_NAMES[8:]]}),
                ("conflict_schema.gteg", {
                    "channels": ["Oz", "C3", "Cz", "C4", "Pz", "PO7", "Fz", "PO8", *CHANNEL_NAMES[8:]],
                    "eeg_channels": ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"],
                }),
            ]
            with patch("eeg_gteg_import.QMessageBox.warning") as warn_mock:
                for fname, extra in bad_cases:
                    bad_path = tmp / fname
                    write_gteg(bad_path, raw_perm, ts, [], manifest_extra=extra)
                    self.assertFalse(self.viewer.gteg_importer.import_file(bad_path), fname)
                    self.assertFalse(self.buffer.is_replay, fname)
                self.assertEqual(warn_mock.call_count, len(bad_cases))

    def test_gteg_eof_no_fabricated_window_wall_clock_cadence_signals_u32_and_plugin_rollback(self) -> None:
        import numpy as np
        from gteg_format import read_gteg, write_gteg

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            imp = self.viewer.gteg_importer

            # 1. A 251-sample file NEVER fabricates a 500-sample continuous window across EOF wraps!
            n_251 = 251
            raw_251 = np.zeros((n_251, 17), dtype=np.float32)
            raw_251[:, :8] = np.arange(n_251, dtype=np.float32)[:, None]
            raw_251[:, 15] = np.arange(1, n_251 + 1, dtype=np.float32)
            raw_251[:, 16] = 1.0
            ts_251 = np.column_stack((np.arange(n_251, dtype=np.float64), np.arange(n_251) / 250.0))
            path_251 = tmp / "short_251.gteg"
            write_gteg(path_251, raw_251, ts_251, [])

            loop_resets = []
            pos_events = []
            pause_events = []
            imp.replayLoopReset.connect(lambda: loop_resets.append(True))
            imp.replayPositionChanged.connect(lambda pos, t_s: pos_events.append((pos, t_s)))
            imp.replayPauseChanged.connect(lambda p: pause_events.append(bool(p)))

            self.assertTrue(imp.import_file(path_251))
            imp.timer.stop()
            self.assertEqual(len(self.buffer.raw_snapshot(10.0)), 251)
            self.assertEqual(pos_events[-1], (251, 251 / 250.0))

            anchor_251 = imp._transport_anchor_s
            for tick_i in range(1, 91):  # > 3 full loops at exact 10-sample (40 ms) steps
                imp._on_replay_tick(now=anchor_251 + tick_i * 0.04 + 0.002)
                self.assertLessEqual(
                    len(self.buffer.raw_snapshot(10.0)),
                    251,
                    "EOF wraparound must NEVER stitch samples into a >251-sample window",
                )
            self.assertGreaterEqual(len(loop_resets), 3)

            # Pause / resume emits replayPauseChanged and does not burst after pause.
            self.viewer.freeze.setChecked(True)
            self.assertEqual(pause_events[-1], True)
            paused_pos = imp.position_sample
            imp._on_replay_tick(now=anchor_251 + 91 * 0.04)
            self.assertEqual(imp.position_sample, paused_pos)
            self.viewer.freeze.setChecked(False)
            self.assertEqual(pause_events[-1], False)
            imp.stop_replay()

            # 2. Wall-clock monotonic pacing on non-multiple 11-sample archive delivers exact 250.0 Hz
            #    (never 10 then 1 @ 40 ms = 137.5 Hz!) and stops cleanly at EOF before wrapping.
            n_11 = 11
            raw_11 = np.zeros((n_11, 17), dtype=np.float32)
            raw_11[:, :8] = np.arange(1, n_11 + 1, dtype=np.float32)[:, None]
            raw_11[:, 15] = np.arange(1, n_11 + 1, dtype=np.float32)
            raw_11[:, 16] = 1.0
            ts_11 = np.column_stack((np.arange(n_11, dtype=np.float64), np.arange(n_11) / 250.0))
            path_11 = tmp / "len_11.gteg"
            write_gteg(path_11, raw_11, ts_11, [])

            fake_now = [1000.0]
            with patch("eeg_gteg_import.monotonic", side_effect=lambda: fake_now[0]):
                self.assertTrue(imp.import_file(path_11))
                imp.timer.stop()
                delivered_total = 0
                # Advance wall clock through connected Qt timeout signal over 0.44 s (= 110 samples = 10 loops).
                end_time = fake_now[0] + 0.44
                while fake_now[0] < end_time - 1e-9:
                    step_ms = max(1, imp.timer.interval())
                    fake_now[0] = min(end_time, fake_now[0] + step_ms / 1000.0)
                    before_delivered = imp._delivered_since_anchor
                    imp.timer.timeout.emit()
                    delivered_total += imp._delivered_since_anchor - before_delivered
                # Exact 250.0 Hz: 0.44 s * 250 Hz == 110 samples!
                self.assertEqual(delivered_total, 110)
                self.assertEqual(imp.position_sample, 11)
                imp.stop_replay()

            # 2a. Long-delay catchup rebase on a 60 s archive: after a 12 s lag (> 10 s cap),
            #     playhead caps cleanly and subsequent normal ticks advance by 4 scans (5000 -> 5004 -> 5008),
            #     never re-bursting stale lag backlog (5000 -> 5504 -> 5508).
            n_60s = 15_000
            raw_60s = np.zeros((n_60s, 17), dtype=np.float32)
            raw_60s[:, :8] = np.arange(n_60s, dtype=np.float32)[:, None]
            raw_60s[:, 15] = np.arange(1, n_60s + 1, dtype=np.float32)
            raw_60s[:, 16] = 1.0
            ts_60s = np.column_stack((np.arange(n_60s, dtype=np.float64), np.arange(n_60s) / 250.0))
            path_60s = tmp / "long_60s.gteg"
            write_gteg(path_60s, raw_60s, ts_60s, [])
            fake_lag = [2000.0]
            with patch("eeg_gteg_import.monotonic", side_effect=lambda: fake_lag[0]):
                self.assertTrue(imp.import_file(path_60s))
                imp.timer.stop()
                self.assertEqual(imp.position_sample, 2500)
                self.assertEqual(float(self.buffer.raw_snapshot(10.0)[-1, 0]), 2499.0)

                # 12 s stall -> capped at 10 s (2500 samples) -> position 5000, last sample 4999
                fake_lag[0] += 12.0
                imp.timer.timeout.emit()
                self.assertEqual(imp.position_sample, 5000)
                self.assertEqual(float(self.buffer.raw_snapshot(10.0)[-1, 0]), 4999.0)

                # Two ordinary 16 ms ticks advance 4 samples each (5004, 5008)
                fake_lag[0] += 0.016
                imp.timer.timeout.emit()
                self.assertEqual(imp.position_sample, 5004)
                self.assertEqual(float(self.buffer.raw_snapshot(10.0)[-1, 0]), 5003.0)

                fake_lag[0] += 0.016
                imp.timer.timeout.emit()
                self.assertEqual(imp.position_sample, 5008)
                self.assertEqual(float(self.buffer.raw_snapshot(10.0)[-1, 0]), 5007.0)
                imp.stop_replay()

            # 2b. Longer 12 s (3000-sample) file seeds [0..2500] with playhead matching at 2500 (10.0 s),
            #     then advances cleanly toward 3000 before resetting continuity at EOF.
            n_long = 3000
            raw_long = np.zeros((n_long, 17), dtype=np.float32)
            raw_long[:, :8] = np.arange(n_long, dtype=np.float32)[:, None]
            raw_long[:, 15] = np.arange(1, n_long + 1, dtype=np.float32)
            raw_long[:, 16] = 1.0
            ts_long = np.column_stack((np.arange(n_long, dtype=np.float64), np.arange(n_long) / 250.0))
            path_long = tmp / "long_12s.gteg"
            write_gteg(path_long, raw_long, ts_long, [])
            pos_long: list[tuple[int, float]] = []
            imp.replayPositionChanged.connect(lambda p, t_s: pos_long.append((p, t_s)))
            self.assertTrue(imp.import_file(path_long))
            imp.timer.stop()
            self.assertEqual(imp.position_sample, 2500)
            self.assertAlmostEqual(imp.position_s, 10.0, places=6)
            self.assertEqual(pos_long[-1], (2500, 10.0))
            self.assertEqual(len(self.buffer.raw_snapshot(10.0)), 2500)
            anchor_long = imp._transport_anchor_s
            imp._on_replay_tick(now=anchor_long + 0.042)
            self.assertEqual(imp.position_sample, 2510)
            self.assertAlmostEqual(imp.position_s, 2510 / 250.0, places=6)
            imp.stop_replay()

            # 3. Exact uint32 counters_u32 attribute preserves gaps & rollbacks above 2**24 losslessly.
            n_u32 = 20
            raw_u32 = np.zeros((n_u32, 17), dtype=np.float32)
            raw_u32[:, :8] = np.arange(1, n_u32 + 1, dtype=np.float32)[:, None]
            u32_exact = np.array(
                [
                    *range((1 << 24) + 1, (1 << 24) + 6),    # 5 consecutive > 2**24
                    *range((1 << 24) + 16, (1 << 24) + 21),  # 10-sample gap!
                    *range((1 << 24) + 1, (1 << 24) + 11),   # genuine intra-recording rollback!
                ],
                dtype=np.uint32,
            )
            raw_u32[:, 15] = u32_exact.astype(np.float32)
            raw_u32[:, 16] = 1.0
            ts_u32 = np.column_stack((np.arange(n_u32, dtype=np.float64), np.arange(n_u32) / 250.0))
            path_u32 = tmp / "exact_u32.gteg"
            write_gteg(path_u32, raw_u32, ts_u32, [])
            base_sess = read_gteg(path_u32, verify_checksums=True)
            setattr(base_sess, "counters_u32", u32_exact)
            with patch("eeg_gteg_import.read_gteg", return_value=base_sess):
                self.assertTrue(imp.import_file(path_u32))
            imp.timer.stop()
            # Genuine rollback at sample 10 resets history so only post-rollback [10..19] remain.
            snap_u32 = self.buffer.raw_snapshot(1.0)
            self.assertEqual(len(snap_u32), 10)
            self.assertEqual(float(snap_u32[0, 0]), 11.0)
            self.assertEqual(float(snap_u32[-1, 0]), 20.0)
            # Tick 1 wraps to [0:10] -> 5 samples + 10 NaN gap slots + 5 samples = 20 slots!
            anchor_u32 = imp._transport_anchor_s
            imp._on_replay_tick(now=anchor_u32 + 0.042)
            snap_u32_gap = self.buffer.raw_snapshot(1.0)
            self.assertEqual(len(snap_u32_gap), 20)
            self.assertTrue(np.isnan(snap_u32_gap[5:15]).all())
            imp.stop_replay()

            # 4. Plugin load_replay_gteg failure rolls back that plugin via exit_replay_mode()
            #    without stopping host replay, keeps healthy plugins synced, and warns the user.
            class _FlakyReplayPlugin:
                plugin_id = "flaky_replay"
                name = "Flaky Replay"
                segment_label = "Flaky"
                mounted = True

                def __init__(self, fail_on_path: Path) -> None:
                    self.widget = QLabel("Flaky")
                    self.fail_on_path = fail_on_path.resolve()
                    self.loaded_archive: Path | None = None
                    self.exit_calls = 0

                def load_replay_gteg(self, path: Path) -> None:
                    p = Path(path).resolve()
                    if p == self.fail_on_path:
                        raise RuntimeError("corrupt plugin timeline")
                    self.loaded_archive = p

                def exit_replay_mode(self) -> None:
                    self.exit_calls += 1
                    self.loaded_archive = None
                    # Mimic DoodleJumpWorkspace.exit_replay_mode checking importer._stopping!
                    if imp.is_active and not imp._stopping:
                        imp.stop_replay()

            class _HealthyReplayPlugin:
                plugin_id = "healthy_replay"
                name = "Healthy Replay"
                segment_label = "Healthy"
                mounted = True

                def __init__(self) -> None:
                    self.widget = QLabel("Healthy")
                    self.loaded: list[Path] = []

                def load_replay_gteg(self, path: Path) -> None:
                    self.loaded.append(Path(path).resolve())

                def exit_replay_mode(self) -> None:
                    pass

            flaky = _FlakyReplayPlugin(fail_on_path=path_11)
            healthy = _HealthyReplayPlugin()
            self.host.register_plugin(flaky)
            self.host.register_plugin(healthy)
            try:
                self.assertTrue(imp.import_file(path_251))
                imp.timer.stop()
                self.assertEqual(flaky.loaded_archive, path_251.resolve())
                self.assertEqual(healthy.loaded[-1], path_251.resolve())

                # Importing path_11 fails in flaky.load_replay_gteg -> flaky exits stale path_251,
                # host stays in path_11 replay, healthy loads path_11, and warning is shown.
                with patch("eeg_gteg_import.QMessageBox.warning") as warn_mock:
                    self.assertTrue(imp.import_file(path_11))
                imp.timer.stop()
                warn_mock.assert_called_once()
                self.assertIn("corrupt plugin timeline", warn_mock.call_args.args[2])
                self.assertIsNone(flaky.loaded_archive)
                self.assertEqual(flaky.exit_calls, 1)
                self.assertTrue(imp.is_active)
                self.assertEqual(imp.current_path, path_11.resolve())
                self.assertEqual(healthy.loaded[-1], path_11.resolve())

                # Late-mounted failing plugin also rolls back cleanly without stopping host replay.
                flaky_late = _FlakyReplayPlugin(fail_on_path=path_11)
                flaky_late.plugin_id = "flaky_late"
                flaky_late.name = "Flaky Late"
                flaky_late.segment_label = "FlakyL"
                flaky_late.loaded_archive = path_251.resolve()
                with patch("eeg_gteg_import.QMessageBox.warning") as late_warn:
                    self.host.register_plugin(flaky_late)
                late_warn.assert_called_once()
                self.assertIsNone(flaky_late.loaded_archive)
                self.assertEqual(flaky_late.exit_calls, 1)
                self.assertTrue(imp.is_active)
                self.host.unregister_plugin(flaky_late)
            finally:
                imp.stop_replay()
                self.host.unregister_plugin(flaky)
                self.host.unregister_plugin(healthy)


class ViewEegRestartAndTeardownTest(unittest.TestCase):
    """Tests for `view_eeg.py` restart argv builders, flush-before-execv, and shutdown isolation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_simulation_restart_argv_runtime_dirs_dsp_flags_and_no_resurrection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            startup_dir = td_path / "startup_plugins"
            runtime_dir = td_path / "runtime_plugins"
            startup_dir.mkdir()
            runtime_dir.mkdir()
            _write_simple_plugin_py(
                runtime_dir / "runtime_ext.py",
                plugin_id="runtime_ext",
                name="Runtime Ext",
                seg="RExt",
                order=35,
            )

            args = view_eeg.parse_args(
                [
                    "--simulate",
                    "--notch", "50",
                    "--raw",
                    "--window", "6",
                    "--epoch", "4",
                    "--frame-size", "20",
                    "--amplitude", "75",
                    "--all-sensors",
                    "--plugin-dir", str(startup_dir),
                    "--plugin", "alpha_calm_trainer",
                ]
            )
            app, _pipeline = view_eeg.build_pipeline(args)
            viewer = app.viewer
            host = viewer.plugin_host
            try:
                # Add runtime plugin dir, mount runtime plugin, and explicitly unload alpha_calm_trainer!
                host.add_plugin_dirs([runtime_dir])
                host.open_plugin("runtime_ext", activate=True)
                self.assertTrue(host.unload_plugin("alpha_calm_trainer"))

                hw_args = view_eeg.parse_args(
                    [
                        "--serial", "UN-FAKE.00.00",
                        "--test-signal",
                        "--record", str(td_path / "cap.csv"),
                        "--bandpass", "2", "40",
                        "--notch", "50",
                        "--raw",
                        "--window", "6",
                        "--epoch", "4",
                        "--frame-size", "20",
                        "--amplitude", "75",
                        "--all-sensors",
                        "--plugin-dir", str(startup_dir),
                        "--plugin", "alpha_calm_trainer",
                        "--open-plugin", "alpha_calm_trainer",
                    ]
                )
                sim_argv = view_eeg._build_simulation_restart_argv(
                    ["view_eeg.py", "--serial", "UN-FAKE.00.00"],
                    hw_args,
                    viewer,
                )
                reparsed = view_eeg.parse_args(sim_argv[1:])
                self.assertTrue(reparsed.simulate)
                self.assertIsNone(reparsed.serial)
                self.assertFalse(reparsed.test_signal)
                self.assertIsNone(reparsed.record)
                self.assertEqual(reparsed.bandpass, [1.0, 30.0])
                self.assertEqual(reparsed.notch, "50")
                self.assertTrue(reparsed.raw)
                self.assertEqual(reparsed.window, 6.0)
                self.assertEqual(reparsed.epoch, 4.0)
                self.assertEqual(reparsed.frame_size, 20)
                self.assertEqual(reparsed.amplitude, 75.0)
                self.assertTrue(reparsed.all_sensors)

                # Both startup_dir and runtime_dir present; unloaded alpha_calm_trainer NOT resurrected!
                resolved_dirs = {Path(d).resolve() for d in reparsed.plugin_dir}
                self.assertIn(startup_dir.resolve(), resolved_dirs)
                self.assertIn(runtime_dir.resolve(), resolved_dirs)
                self.assertEqual(reparsed.open_plugin, "runtime_ext")
                self.assertEqual(reparsed.plugin, [])

                # Switch back to Map (runtime_ext still mounted, none active) -> --plugin runtime_ext, no --open-plugin
                viewer.pages.setCurrentWidget(viewer.montage)
                viewer.update_selection()
                sim_map_argv = view_eeg._build_simulation_restart_argv(["view_eeg.py"], hw_args, viewer)
                reparsed_map = view_eeg.parse_args(sim_map_argv[1:])
                self.assertIsNone(reparsed_map.open_plugin)
                self.assertEqual(reparsed_map.plugin, ["runtime_ext"])

                # When viewer is None -> falls back cleanly to args.plugin / args.open_plugin
                fallback_argv = view_eeg._build_simulation_restart_argv(["view_eeg.py"], hw_args, None)
                reparsed_fb = view_eeg.parse_args(fallback_argv[1:])
                self.assertEqual(reparsed_fb.open_plugin, "alpha_calm_trainer")
            finally:
                host.unmount_all()
                viewer.timer.stop()
                viewer.window_handle.close()
                viewer.window_handle.deleteLater()
                QApplication.processEvents()

    def test_reconnect_restart_argv_verbatim_vs_runtime_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ext_dir = Path(td) / "ext"
            ext_dir.mkdir()
            _write_simple_plugin_py(ext_dir / "ext_rec.py", plugin_id="ext_rec", name="Ext Rec", seg="ERec")

            startup_argv = ["view_eeg.py", "--serial", "UN-FAKE.00.00", "--notch", "50"]
            args = view_eeg.parse_args(["--simulate", "--notch", "50"])
            app, _pipeline = view_eeg.build_pipeline(args)
            viewer = app.viewer
            host = viewer.plugin_host
            try:
                # Unchanged runtime plugin state -> verbatim argv preserved!
                self.assertEqual(
                    view_eeg._build_reconnect_restart_argv(startup_argv, args, viewer),
                    startup_argv,
                )

                # Runtime change (add dir + open plugin) -> preserves hardware flags & adds runtime plugin flags!
                host.add_plugin_dirs([ext_dir])
                host.open_plugin("ext_rec", activate=True)
                rebuilt = view_eeg._build_reconnect_restart_argv(
                    ["view_eeg.py", "--serial", "UN-FAKE.00.00", "--plugin=old_removed"],
                    args,
                    viewer,
                )
                self.assertIn("--serial", rebuilt)
                self.assertIn("UN-FAKE.00.00", rebuilt)
                self.assertNotIn("--plugin=old_removed", rebuilt)
                self.assertIn("--plugin-dir", rebuilt)
                self.assertIn("--open-plugin", rebuilt)
                self.assertEqual(rebuilt[rebuilt.index("--open-plugin") + 1], "ext_rec")
            finally:
                host.unmount_all()
                viewer.timer.stop()
                viewer.window_handle.close()
                viewer.window_handle.deleteLater()
                QApplication.processEvents()

    def test_restart_viewer_flushes_streams_before_execv(self) -> None:
        events: list[str] = []
        fake_out = MagicMock()
        fake_out.flush.side_effect = lambda: events.append("flush_stdout")
        fake_err = MagicMock()
        fake_err.flush.side_effect = lambda: events.append("flush_stderr")

        def _fake_execv(_exe, _args):
            events.append("execv")

        with (
            patch.object(sys, "stdout", fake_out),
            patch.object(sys, "stderr", fake_err),
            patch.object(view_eeg.os, "execv", side_effect=_fake_execv),
        ):
            view_eeg.restart_viewer(["view_eeg.py", "--simulate"])

        self.assertEqual(events, ["flush_stdout", "flush_stderr", "execv"])

    def test_main_finally_stops_timer_and_runs_shutdown_even_when_unmount_all_raises(self) -> None:
        order: list[str] = []
        fake_timer = MagicMock()
        fake_timer.stop.side_effect = lambda: order.append("timer_stop")
        fake_host = MagicMock()
        fake_host.unmount_all.side_effect = lambda: (order.append("unmount_all"), (_ for _ in ()).throw(RuntimeError("plugin unmount crash")))
        fake_viewer = MagicMock()
        fake_viewer.timer = fake_timer
        fake_viewer.plugin_host = fake_host
        fake_app = MagicMock()
        fake_app.viewer = fake_viewer
        fake_app.run.return_value = 0
        fake_pipeline = MagicMock()
        fake_conn = MagicMock()
        fake_conn.shutdown.side_effect = lambda: order.append("connection_shutdown")

        stderr_buf = io.StringIO()
        with (
            patch.object(view_eeg, "parse_args", return_value=view_eeg.parse_args(["--simulate"])),
            patch.object(view_eeg, "build_pipeline", return_value=(fake_app, fake_pipeline)),
            patch.object(view_eeg, "ConnectionThread", return_value=fake_conn),
            patch.object(view_eeg, "RecordingQuitGuard", return_value=MagicMock()),
            patch.object(sys, "stderr", stderr_buf),
        ):
            res = view_eeg.main()

        self.assertEqual(res, 0)
        self.assertEqual(order, ["timer_stop", "unmount_all", "connection_shutdown"])
        self.assertIn("plugin unmount crash", stderr_buf.getvalue())

    def test_validate_startup_plugin_specs_rejects_whitespace_before_opening_hardware(self) -> None:
        for bad_argv in (
            ["--plugin", "   "],
            ["--open-plugin", "   "],
            ["--plugin", ""],
            ["--open-plugin", ""],
        ):
            with self.subTest(argv=bad_argv):
                args = view_eeg.parse_args(bad_argv)
                with patch("gpype.HybridBlack") as hw_mock:
                    with self.assertRaisesRegex(ValueError, "must not be empty"):
                        view_eeg.build_pipeline(args)
                    hw_mock.assert_not_called()

    def test_second_audit_f16_f17_f19_f20_f22_and_shared_state(self) -> None:
        import eeg_plugin_sdk

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # F22: ~ expansion persisted back onto args.record
            rec_args = view_eeg.parse_args(["--simulate", "--record", "~/unicorn_f22_probe.csv"])
            self.assertFalse(str(rec_args.record).startswith("~"))
            self.assertTrue(Path(rec_args.record).is_absolute())

            args = view_eeg.parse_args(["--simulate", "--notch", "60", "--window", "4", "--epoch", "4"])
            app, _pipeline = view_eeg.build_pipeline(args)
            viewer = app.viewer
            host = viewer.plugin_host
            try:
                # F16: Runtime GUI settings (notch, window, epoch, manual gain) preserved across restarts,
                #      while --record CSV notch stays isolated via --csv-notch on Reconnect!
                viewer.seconds = 8.0
                viewer.epoch_seconds = 6.0
                viewer.notch = "50"
                viewer.adjust_gain(35.0, manual=True)  # 35 uV/div -> --amplitude 70.0

                sim_argv = view_eeg._build_simulation_restart_argv(["view_eeg.py"], args, viewer)
                sim_parsed = view_eeg.parse_args(sim_argv[1:])
                self.assertEqual(sim_parsed.window, 8.0)
                self.assertEqual(sim_parsed.epoch, 6.0)
                self.assertEqual(sim_parsed.notch, "50")
                self.assertAlmostEqual(float(sim_parsed.amplitude), 70.0, places=4)

                rec_cli_args = view_eeg.parse_args(
                    ["--notch", "60", "--record", str(tmp / "rec.csv")]
                )
                reconn_argv = view_eeg._build_reconnect_restart_argv(
                    ["view_eeg.py", "--notch", "60", "--record", str(tmp / "rec.csv")],
                    rec_cli_args,
                    viewer,
                )
                reconn_parsed = view_eeg.parse_args(reconn_argv[1:])
                self.assertEqual(reconn_parsed.spectrum_notch, "50")
                self.assertEqual(reconn_parsed.csv_notch, "60")
                self.assertEqual(reconn_parsed.window, 8.0)
                self.assertEqual(reconn_parsed.epoch, 6.0)

                # F17: External plugin file whose id collides with a built-in catalog id preserves its path spec
                colliding_py = _write_simple_plugin_py(
                    tmp / "custom_calm_fork.py",
                    plugin_id="alpha_calm_trainer",
                    name="Custom Calm Fork",
                    seg="ForkCalm",
                )
                fork_plug = host.load_plugin_file(colliding_py, activate=True)
                self.assertEqual(host.active_plugin_spec(), str(colliding_py.resolve()))
                self.assertIn(str(colliding_py.resolve()), host.mounted_plugin_specs())
                host.unload_plugin(fork_plug)

                # F20: Renaming a mounted catalog plugin's id in the same file updates in-place on reload_catalog
                ext_dir = tmp / "cat_dir"
                ext_dir.mkdir()
                ren_py = _write_simple_plugin_py(
                    ext_dir / "mutable_plug.py",
                    plugin_id="old_mut_id",
                    name="Mutable V1",
                    seg="Mut1",
                )
                host.add_plugin_dirs([ext_dir])
                p_mut = host.open_plugin("old_mut_id", activate=True)
                _write_simple_plugin_py(
                    ren_py,
                    plugin_id="new_mut_id",
                    name="Mutable V2",
                    seg="Mut2",
                )
                host.reload_catalog()
                self.assertNotIn("old_mut_id", host._catalog_actions)
                self.assertIn("new_mut_id", host._catalog_actions)
                self.assertIs(host.open_plugin("new_mut_id", activate=True), p_mut)
                self.assertEqual(len(host.plugins), 1)
                host.unload_plugin(p_mut)

                # PluginContext metadata & host-scoped PluginSharedStore inter-plugin sharing
                p1_py = _write_simple_plugin_py(tmp / "share_a.py", plugin_id="share_a", name="Share A", seg="ShA")
                p2_py = _write_simple_plugin_py(tmp / "share_b.py", plugin_id="share_b", name="Share B", seg="ShB")
                p1 = host.load_plugin_file(p1_py, activate=False)
                p2 = host.load_plugin_file(p2_py, activate=False)
                self.assertEqual(p1.context.sample_rate_hz, 250.0)
                self.assertEqual(len(p1.context.channel_names), 8)
                self.assertIsInstance(p1.context.shared_state, eeg_plugin_sdk.PluginSharedStore)
                self.assertIs(p1.context.shared_state, p2.context.shared_state)
                seen_updates: list[tuple[str, object]] = []
                unsub = p2.context.shared_state.subscribe(lambda k, v: seen_updates.append((k, v)))
                p1.context.shared_state["bad_channels"] = ("PO7",)
                self.assertEqual(p2.context.shared_state.get("bad_channels"), ("PO7",))
                self.assertEqual(seen_updates, [("bad_channels", ("PO7",))])
                unsub()
                host.unload_plugin(p1)
                host.unload_plugin(p2)

                # F19: Late-mounted plugin receives already-latched connection_error immediately when not in replay,
                #      and replay mode suppresses live Bluetooth error notifications to plugins.
                err_seen: list[str] = []
                late_err_py = _write_simple_plugin_py(
                    tmp / "late_err.py",
                    plugin_id="late_err",
                    name="Late Err",
                    seg="LErr",
                    body_extra="\n    def on_connection_failed(self, msg):\n        self.err_msg = msg\n",
                )
                viewer.set_connection_error("Adapter offline")
                p_late_err = host.load_plugin_file(late_err_py, activate=False)
                self.assertEqual(getattr(p_late_err, "err_msg", None), "Adapter offline")
                viewer.set_connection_error("")

                fixture = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"
                self.assertTrue(viewer.gteg_importer.import_file(fixture))
                p_late_err.err_msg = None
                viewer.set_connection_error("Late background BT disconnect")
                self.assertIsNone(p_late_err.err_msg)
                viewer.gteg_importer.stop_replay()
            finally:
                host.unmount_all()
                viewer.timer.stop()
                viewer.window_handle.close()
                viewer.window_handle.deleteLater()
                QApplication.processEvents()

    def test_second_audit_f04_f23_f24_f25_and_nsis_plugin_preservation(self) -> None:
        sys.path.insert(0, str(WORKSPACE_DIR / "packaging"))
        import build_windows  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # F23: Empty stage directory MUST fail assert_clean_staged_payload completeness check
            empty_stage = tmp / "empty_stage"
            empty_stage.mkdir()
            with self.assertRaisesRegex(RuntimeError, "missing required files"):
                build_windows.assert_clean_staged_payload(empty_stage, target="windows")
            with self.assertRaisesRegex(RuntimeError, "missing required files"):
                build_windows.assert_clean_staged_payload(empty_stage, target="macos")

            # F04 (Windows): Pre-existing directory with user marker file must NOT be wiped
            protected_win = tmp / "protected_win"
            protected_win.mkdir()
            marker = protected_win / "do_not_delete.txt"
            marker.write_text("keep-me", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "non-empty"):
                build_windows.stage_payload(protected_win, exe_path=None)
            self.assertTrue(marker.is_file())

            # F24: Windows stage-only payload includes all 11 documentation preview PNGs and passes audit
            clean_stage = tmp / "gtec-Unicorn-Studio"
            build_windows.stage_payload(clean_stage, exe_path=None)
            self.assertTrue((clean_stage / "docs" / "previews" / "raw-traces-window-dark.png").is_file())
            self.assertTrue((clean_stage / "docs" / "previews" / "plugin-doodle-jump-dark.png").is_file())

            # F04 (macOS): build_macos_dmg.sh --stage-only refuses pre-existing non-empty directory safely
            if sys.platform == "darwin":
                protected_mac = tmp / "protected_mac"
                protected_mac.mkdir()
                mac_marker = protected_mac / "keep_marker.txt"
                mac_marker.write_text("safe", encoding="utf-8")
                proc = subprocess.run(
                    ["/bin/zsh", str(WORKSPACE_DIR / "packaging" / "build_macos_dmg.sh"), "--stage-only", str(protected_mac)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertTrue(mac_marker.is_file())

        # F25: gtec-Unicorn-Studio.bat checks setup errorlevel outside parenthesized block
        bat_text = (WORKSPACE_DIR / "gtec-Unicorn-Studio.bat").read_text(encoding="utf-8")
        self.assertIn("goto launch_app", bat_text)
        self.assertNotIn("(\r\n    echo Python environment", bat_text)
        self.assertNotIn("(\n    echo Python environment", bat_text)

        # NSIS uninstall preserves custom user plugins (no recursive RMDir /r "$INSTDIR\plugins")
        nsi_text = (WORKSPACE_DIR / "packaging" / "windows-installer.nsi").read_text(encoding="utf-8")
        self.assertNotIn('RMDir /r "$INSTDIR\\plugins"', nsi_text)
        self.assertIn('RMDir "$INSTDIR\\plugins"', nsi_text)
        self.assertIn('RMDir /r "$INSTDIR\\docs"', nsi_text)
        self.assertIn('RMDir /r "$INSTDIR\\src"', nsi_text)


if __name__ == "__main__":
    unittest.main()
