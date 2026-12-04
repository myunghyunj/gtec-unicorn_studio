#!/usr/bin/env python3
"""Offline unit & integration tests for the extensible Viewer Plugin Architecture:
  - eeg_plugin_sdk.py  (PluginMetadata, zero-import AST/JSON inspection, BaseViewerPlugin,
                        RawStreamSubscription, RecordingEnricherSubscription, enrich_gteg_manifest_key)
  - eeg_plugin_host.py (zero-import catalog discovery & deduplication, --plugin-dir & UNICORN_PLUGIN_DIRS,
                        reload_catalog, load_plugin_file / load_plugin_folder, dynamic plugin submenus,
                        Unload Active Plugin + clean re-open without restart, multi-plugin coexistence)
  - plugins/doodle_jump/ & plugins/alpha_bar_trainer.py & slim nf_doodle_plugin.py facade
  - view_eeg.py CLI flags (--plugin, --open-plugin, --plugin-dir, simulation restart preservation)

All tests run strictly offline/simulated under QT_QPA_PLATFORM=offscreen with zero Bluetooth access.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
    _mirror = WORKSPACE_DIR / "qt_plugins_mirror" / "plugins"
    if _mirror.is_dir():
        os.environ["QT_PLUGIN_PATH"] = str(_mirror)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEventLoop, QSettings, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QVBoxLayout, QWidget

import eeg_plugin_host
import eeg_plugin_sdk
import gteg_format
import nf_doodle_plugin
import view_eeg


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        QCoreApplication.setApplicationName("Unicorn Viewer")
        app = QApplication([])
    return app  # type: ignore[return-value]


class _ProbeSdkPlugin(eeg_plugin_sdk.BaseViewerPlugin):
    """In-memory custom SDK plugin exercising raw stream, timer, menu actions, and .gteg enrichment."""

    plugin_id = "custom_sdk_probe"
    name = "Custom SDK Probe"
    segment_label = "Probe"
    shortcut = "Ctrl+7"

    def __init__(self) -> None:
        super().__init__()
        self.tracker = eeg_plugin_sdk.PosteriorAlphaTracker()
        self.raw_sub: eeg_plugin_sdk.RawStreamSubscription | None = None
        self.menu_clicks: int = 0
        self.appearance_history: list[bool] = []
        self.disconnect_messages: list[str] = []
        self.started_paths: list[Path] = []

    def create_widget(self, ctx: eeg_plugin_sdk.PluginContext) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        self.label = QLabel(f"Probe ready (light={ctx.light})", panel)
        lay.addWidget(self.label)
        return panel

    def on_mount(self, ctx: eeg_plugin_sdk.PluginContext) -> None:
        self.raw_sub = self.subscribe_raw_stream(frame_size=10)
        self.subscribe_recording_enricher(
            self._enrich_on_save,
            on_started=lambda p, _t0: self.started_paths.append(Path(p)),
        )
        self.create_timer(25, self.drain_now, start=True)

    def drain_now(self) -> None:
        if self.raw_sub is None:
            return
        for eeg, tel, arrived, rec_idx in self.raw_sub.drain():
            self.tracker.push_frame(eeg, tel, arrived, recorded_sample_index=rec_idx)

    def on_appearance_changed(self, light: bool) -> None:
        super().on_appearance_changed(light)
        self.appearance_history.append(bool(light))

    def on_connection_failed(self, message: str) -> None:
        self.disconnect_messages.append(str(message))

    def plugin_menu_actions(self, window: QWidget) -> list[QAction]:
        act = QAction("Ping Custom Probe", window)
        act.triggered.connect(self._on_ping)
        return [act]

    def _on_ping(self, _checked: bool = False) -> None:
        self.menu_clicks += 1

    def _enrich_on_save(self, saved_path: Path) -> Path:
        self.drain_now()
        return eeg_plugin_sdk.enrich_gteg_manifest_key(
            saved_path,
            "custom_sdk_probe",
            {
                "plugin_id": self.plugin_id,
                "alpha_estimates": int(self.tracker.estimate_count),
                "valid_samples": int(self.tracker.valid_sample_count),
                "menu_clicks": int(self.menu_clicks),
            },
        )


def _write_temp_py_plugin(py_path: Path, *, plugin_id: str, name: str, seg: str, order: int = 50) -> Path:
    py_path.write_text(
        f"""from PySide6.QtGui import QAction
from PySide6.QtWidgets import QLabel, QWidget
from eeg_plugin_sdk import BaseViewerPlugin, PluginContext

PLUGIN_MANIFEST = {{
    "id": {plugin_id!r},
    "name": {name!r},
    "segment_label": {seg!r},
    "order": {int(order)},
    "version": "1.2.0",
}}

class TempSingleFilePlugin(BaseViewerPlugin):
    def __init__(self) -> None:
        super().__init__()
        self.ping_count = 0

    def create_widget(self, ctx: PluginContext) -> QWidget:
        return QLabel({name!r})

    def plugin_menu_actions(self, window):
        act = QAction("Increment Temp Counter", window)
        act.triggered.connect(lambda _c=False: setattr(self, "ping_count", self.ping_count + 1))
        return [act]

def create_plugin(**_kwargs):
    return TempSingleFilePlugin()
""",
        encoding="utf-8",
    )
    return py_path


def _write_temp_folder_plugin(pkg_dir: Path, *, plugin_id: str, name: str, seg: str, order: int = 60) -> Path:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "plugin.json").write_text(
        json.dumps(
            {
                "id": plugin_id,
                "name": name,
                "menu_title": f"Open {name}",
                "segment_label": seg,
                "order": int(order),
                "version": "2.0.0",
                "description": "External folder package plugin with relative imports.",
                "entrypoint": "plugin:create_plugin",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "helper.py").write_text(
        "GREETING_PREFIX = 'FolderPkgReady'\n",
        encoding="utf-8",
    )
    (pkg_dir / "plugin.py").write_text(
        f"""from PySide6.QtWidgets import QLabel, QWidget
from eeg_plugin_sdk import BaseViewerPlugin, PluginContext
from .helper import GREETING_PREFIX

class ExternalFolderPlugin(BaseViewerPlugin):
    def create_widget(self, ctx: PluginContext) -> QWidget:
        return QLabel(f"{{GREETING_PREFIX}}:{plugin_id}")

def create_plugin(**_kwargs):
    return ExternalFolderPlugin()
""",
        encoding="utf-8",
    )
    return pkg_dir


class TestPluginArchitecture(unittest.TestCase):
    """End-to-end verification of modular refactor, PluginHost discovery, SDK, and CLI flags."""

    def setUp(self) -> None:
        _ensure_qapp()

    # ------------------------------------------------------------------
    # 1. Zero-import catalog discovery, deduplication & modular package structure
    # ------------------------------------------------------------------
    def test_zero_import_catalog_discovery_deduplication_and_modular_layout(self) -> None:
        # Verify modular decomposition line-count guardrails & facade re-exports
        facade_path = WORKSPACE_DIR / "nf_doodle_plugin.py"
        pkg_dir = WORKSPACE_DIR / "plugins" / "doodle_jump"
        self.assertTrue((pkg_dir / "plugin.json").is_file())
        facade_lines = len(facade_path.read_text(encoding="utf-8").splitlines())
        self.assertLess(facade_lines, 400, f"Expected slim facade <400 lines, got {facade_lines}")
        for sub_mod in ("archive_timeline.py", "canvas.py", "hud_widgets.py", "plugin.py", "workspace.py"):
            sub_path = pkg_dir / sub_mod
            self.assertTrue(sub_path.is_file(), f"Missing modular file {sub_path}")
            n_lines = len(sub_path.read_text(encoding="utf-8").splitlines())
            self.assertLess(n_lines, 1250, f"Expected {sub_mod} <1250 lines, got {n_lines}")

        for sym in (
            "DoodleJumpPlugin",
            "DoodleJumpWorkspace",
            "DoodleJumpCanvas",
            "PosteriorAlphaHud",
            "PLUGIN_ENTRY",
            "PLUGIN_MANIFEST",
            "create_plugin",
        ):
            self.assertTrue(hasattr(nf_doodle_plugin, sym), f"Missing facade symbol {sym}")

        # Verify zero-import discovery in a clean Python subprocess (no plugin modules imported!)
        probe = r"""
import json
import sys
import eeg_plugin_host

catalog = eeg_plugin_host.discover_plugin_catalog(env_dirs="")
loaded_Now = [
    m for m in sys.modules
    if m == "nf_doodle_plugin"
    or m.startswith("plugins.doodle_jump")
    or m.startswith("plugins.alpha_bar_trainer")
]
assert loaded_Now == [], f"Discovery must NOT import plugin modules at startup, found: {loaded_Now}"

ids = [m.id for m in catalog]
assert ids.count("doodle_jump") == 1, f"Expected doodle_jump deduplicated once, got {ids}"
assert "alpha_calm_trainer" in ids, f"Expected alpha_calm_trainer in catalog, got {ids}"
assert ids.index("doodle_jump") < ids.index("alpha_calm_trainer"), f"Expected order 10 < 20, got {ids}"

by_id = {m.id: m for m in catalog}
assert by_id["doodle_jump"].shortcut == "Ctrl+3"
assert by_id["doodle_jump"].segment_label == "Doodle"
assert by_id["doodle_jump"].source_path.name == "doodle_jump"
assert by_id["alpha_calm_trainer"].shortcut == "Ctrl+4"
assert by_id["alpha_calm_trainer"].segment_label == "Calm"
print("ZERO_IMPORT_DISCOVERY_OK")
"""
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONPATH"] = str(WORKSPACE_DIR)
        env.pop("UNICORN_PLUGIN_DIRS", None)
        proc = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("ZERO_IMPORT_DISCOVERY_OK", proc.stdout)

    # ------------------------------------------------------------------
    # 2. Custom .py + <folder>/plugin.json via UNICORN_PLUGIN_DIRS, reload_catalog & load_plugin_folder
    # ------------------------------------------------------------------
    def test_custom_py_and_folder_plugins_env_dirs_and_live_reload_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dir_env = td_path / "env_plugins"
            dir_extra = td_path / "extra_plugins"
            dir_env.mkdir()
            dir_extra.mkdir()

            py_plug_path = _write_temp_py_plugin(
                dir_env / "theta_meter.py",
                plugin_id="theta_meter",
                name="Theta Meter",
                seg="Theta",
                order=30,
            )
            pkg_plug_dir = _write_temp_folder_plugin(
                dir_extra / "smr_trainer",
                plugin_id="smr_trainer",
                name="SMR Trainer",
                seg="SMR",
                order=40,
            )

            with patch.dict(os.environ, {"UNICORN_PLUGIN_DIRS": str(dir_env)}):
                args = view_eeg.parse_args(["--simulate", "--plugin-dir", str(dir_extra)])
                app, _pipeline = view_eeg.build_pipeline(args)
                viewer = app.viewer
                host = viewer.plugin_host
                try:
                    ids = [m.id for m in host.available_plugins]
                    self.assertEqual(
                        ids[:4],
                        ["doodle_jump", "alpha_calm_trainer", "theta_meter", "smr_trainer"],
                    )
                    by_id = {m.id: m for m in host.available_plugins}
                    # Auto-assigned conflict-free shortcuts Ctrl+5 and Ctrl+6
                    self.assertEqual(by_id["theta_meter"].shortcut, "Ctrl+5")
                    self.assertEqual(by_id["smr_trainer"].shortcut, "Ctrl+6")

                    # Live reload_catalog() picks up newly added .py file and removes deleted unmounted file
                    late_py = _write_temp_py_plugin(
                        dir_extra / "beta_focus.py",
                        plugin_id="beta_focus",
                        name="Beta Focus",
                        seg="Beta",
                        order=45,
                    )
                    reloaded = [m.id for m in host.reload_catalog()]
                    self.assertIn("beta_focus", reloaded)
                    late_py.unlink()
                    reloaded_after_del = [m.id for m in host.reload_catalog()]
                    self.assertNotIn("beta_focus", reloaded_after_del)

                    # Mount custom .py plugin and custom folder package (including mocked Load Plugin Folder…)
                    p_theta = host.load_plugin_file(py_plug_path)
                    self.assertTrue(p_theta.mounted)
                    self.assertEqual(p_theta.plugin_id, "theta_meter")
                    self.assertIs(viewer.pages.currentWidget(), p_theta.widget)

                    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(pkg_plug_dir)):
                        host.load_folder_action.trigger()
                    p_smr = host.open_plugin("smr_trainer", activate=False)
                    self.assertTrue(p_smr.mounted)
                    self.assertEqual(p_smr.plugin_id, "smr_trainer")
                    self.assertIn("FolderPkgReady:smr_trainer", p_smr.widget.text())
                finally:
                    host.unmount_all()
                    viewer.timer.stop()
                    viewer.window_handle.close()
                    viewer.window_handle.deleteLater()
                    QApplication.processEvents()

    # ------------------------------------------------------------------
    # 3. Multi-plugin coexistence, submenus, Unload Active + re-open, Light/Dark & multi-enricher .gteg
    # ------------------------------------------------------------------
    def test_multi_plugin_coexistence_submenus_unload_reopen_and_shared_gteg_enrichment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
            app, _pipeline = view_eeg.build_pipeline(args)
            viewer = app.viewer
            buf = viewer.buffer
            host = viewer.plugin_host
            orig_appearance = viewer.appearance_mode

            try:
                # 1. Mount DoodleJumpPlugin + AlphaCalmTrainerPlugin + _ProbeSdkPlugin simultaneously
                doodle = host.open_plugin("doodle_jump", activate=True)
                calm = host.open_plugin("alpha_calm_trainer", activate=True)
                probe = _ProbeSdkPlugin()
                probe.mount(viewer, buf)
                host.activate_plugin(probe)

                self.assertEqual(len(host.plugins), 3)
                seg_texts = [b.text() for b in host.segment_buttons]
                self.assertEqual(seg_texts, ["Doodle", "Calm", "Probe"])
                self.assertIs(viewer.pages.currentWidget(), probe.widget)
                self.assertEqual([b.isChecked() for b in host.segment_buttons], [False, False, True])
                self.assertTrue(host.unload_active_action.isEnabled())

                # Switch across plugins via segment buttons and verify mutual exclusion
                host.segment_buttons[0].click()
                self.assertIs(viewer.pages.currentWidget(), doodle.widget)
                self.assertEqual([b.isChecked() for b in host.segment_buttons], [True, False, False])

                host.segment_buttons[1].click()
                self.assertIs(viewer.pages.currentWidget(), calm.widget)
                self.assertEqual([b.isChecked() for b in host.segment_buttons], [False, True, False])

                # 2. Verify dynamic submenus under `Plugins` and trigger custom action
                submenus = {
                    a.menu().title(): a.menu()
                    for a in host.menu.actions()
                    if a.menu() is not None
                }
                self.assertIn("Doodle Jump Neurofeedback", submenus)
                self.assertIn("Alpha Calm Trainer", submenus)
                self.assertIn("Custom SDK Probe", submenus)

                ping_actions = [
                    a for a in submenus["Custom SDK Probe"].actions() if "Ping Custom Probe" in a.text()
                ]
                self.assertEqual(len(ping_actions), 1)
                ping_actions[0].trigger()
                self.assertEqual(probe.menu_clicks, 1)

                # 3. Light/Dark appearance forwarding + disconnect notification across all 3 plugins
                viewer.set_appearance_mode("light")
                self.assertTrue(doodle.workspace.light)
                self.assertIn(True, probe.appearance_history)
                self.assertFalse(calm.widget.grab().isNull())
                viewer.set_appearance_mode("dark")
                self.assertFalse(doodle.workspace.light)
                self.assertIn(False, probe.appearance_history)

                # 4. Shared RawRecorder .gteg session enriched by ALL 3 active plugins without collision!
                gteg_path = td_path / "multi_plugin_session.gteg"
                self.assertTrue(viewer.recording.start_to(gteg_path, overwrite=True))
                doodle.workspace.start_round()

                t0 = time.monotonic()
                for f_i in range(75):  # 750 samples = 3.0 s @ 250 Hz -> 11 alpha estimates
                    t_vec = (np.arange(10, dtype=np.float64) + f_i * 10) / 250.0
                    eeg = np.zeros((10, 8), dtype=np.float32)
                    eeg[:, 5:8] = (24.0 * np.sin(2.0 * np.pi * 10.0 * t_vec))[:, None].astype(np.float32)
                    tel = np.zeros((10, 9), dtype=np.float32)
                    tel[:, 2] = 1.0
                    tel[:, 6] = 92.0
                    tel[:, 7] = np.arange(f_i * 10 + 1, f_i * 10 + 11, dtype=np.float32)
                    tel[:, 8] = 1.0
                    buf.recorder.capture(eeg, tel, t0 + (f_i + 1) * 0.04)
                    if f_i % 5 == 0:
                        doodle.workspace._on_tick()
                        calm._on_tick()
                        probe.drain_now()

                doodle.workspace._on_tick()
                calm._on_tick()
                probe.drain_now()

                settled_ok: list[bool] = []
                loop = QEventLoop()
                viewer.recording.settled.connect(lambda ok: (settled_ok.append(bool(ok)), loop.quit()))
                viewer.recording.finish()
                QTimer.singleShot(10000, loop.quit)
                loop.exec()

                self.assertEqual(settled_ok, [True])
                sess = gteg_format.read_gteg(gteg_path, verify_checksums=True)
                self.assertEqual(len(sess.raw_eeg), 750)
                self.assertIsNotNone(sess.alpha_10hz)
                self.assertIn("game", sess.manifest)
                self.assertIn("alpha_calm_trainer", sess.manifest)
                self.assertIn("custom_sdk_probe", sess.manifest)
                self.assertEqual(sess.manifest["alpha_calm_trainer"]["alpha_10hz_count"], 11)
                self.assertEqual(sess.manifest["custom_sdk_probe"]["alpha_estimates"], 11)
                self.assertEqual(sess.manifest["custom_sdk_probe"]["menu_clicks"], 1)

                # 5. Unload Active Plugin (`calm`) -> verify clean removal & re-open without restart
                host.activate_plugin(calm)
                self.assertIs(viewer.pages.currentWidget(), calm.widget)
                self.assertTrue(host.unload_active_action.isEnabled())

                host.unload_active_action.trigger()
                self.assertFalse(calm.mounted)
                self.assertEqual([b.text() for b in host.segment_buttons], ["Doodle", "Probe"])
                current_submenus = {
                    a.menu().title() for a in host.menu.actions() if a.menu() is not None
                }
                self.assertNotIn("Alpha Calm Trainer", current_submenus)
                # Switching to Map page disables Unload Active Plugin
                viewer.pages.setCurrentWidget(viewer.montage)
                viewer.update_selection()
                self.assertFalse(host.unload_active_action.isEnabled())

                # Re-open `alpha_calm_trainer` cleanly without restarting
                calm_reopened = host.open_plugin("alpha_calm_trainer", activate=True)
                self.assertIsNot(calm_reopened, calm)
                self.assertTrue(calm_reopened.mounted)
                self.assertIs(viewer.pages.currentWidget(), calm_reopened.widget)
                self.assertIn("Calm", [b.text() for b in host.segment_buttons])
            finally:
                viewer.set_appearance_mode(orig_appearance)
                host.unmount_all()
                viewer.timer.stop()
                viewer.window_handle.close()
                viewer.window_handle.deleteLater()
                QApplication.processEvents()

    # ------------------------------------------------------------------
    # 4. view_eeg.py CLI flags (--plugin, --open-plugin, --plugin-dir) & restart preservation
    # ------------------------------------------------------------------
    def test_view_eeg_cli_plugin_flags_and_simulation_restart_argv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ext_root = td_path / "cli_plugins"
            ext_root.mkdir()
            _write_temp_folder_plugin(
                ext_root / "gamma_burst",
                plugin_id="gamma_burst",
                name="Gamma Burst Inspector",
                seg="Gamma",
                order=35,
            )

            cli_argv = [
                "--simulate",
                "--plugin-dir",
                str(ext_root),
                "--plugin",
                "alpha_calm_trainer",
                "--open-plugin",
                "gamma_burst",
            ]
            args = view_eeg.parse_args(cli_argv)
            self.assertEqual(args.plugin_dir, [str(ext_root)])
            self.assertEqual(args.plugin, ["alpha_calm_trainer"])
            self.assertEqual(args.open_plugin, "gamma_burst")

            app, _pipeline = view_eeg.build_pipeline(args)
            viewer = app.viewer
            host = viewer.plugin_host
            try:
                mounted_ids = [p.plugin_id for p in host.plugins]
                self.assertEqual(mounted_ids, ["alpha_calm_trainer", "gamma_burst"])
                gamma_plugin = host.open_plugin("gamma_burst", activate=False)
                self.assertIs(viewer.pages.currentWidget(), gamma_plugin.widget)

                # Verify simulation fallback restart argv strips --serial/--record while keeping plugins!
                hw_args = view_eeg.parse_args(
                    [
                        "--serial",
                        "UN-2026.08.05",
                        "--record",
                        str(td_path / "out.csv"),
                        "--plugin-dir",
                        str(ext_root),
                        "--plugin",
                        "alpha_calm_trainer",
                        "--open-plugin",
                        "gamma_burst",
                    ]
                )
                sim_restart = view_eeg._build_simulation_restart_argv(
                    ["view_eeg.py", "--serial", "UN-2026.08.05"],
                    hw_args,
                    viewer,
                )
                self.assertIn("--simulate", sim_restart)
                self.assertNotIn("--serial", sim_restart)
                self.assertNotIn("--record", sim_restart)
                self.assertIn("--plugin-dir", sim_restart)
                self.assertIn(str(ext_root), sim_restart)
                self.assertIn("--open-plugin", sim_restart)
                self.assertEqual(sim_restart[sim_restart.index("--open-plugin") + 1], "gamma_burst")
                self.assertIn("--plugin", sim_restart)
                self.assertIn("alpha_calm_trainer", sim_restart)
            finally:
                host.unmount_all()
                viewer.timer.stop()
                viewer.window_handle.close()
                viewer.window_handle.deleteLater()
                QApplication.processEvents()

    # ------------------------------------------------------------------
    # 5. DSP modular split (`eeg_nf_dsp.py`, `engine.py`, `session_tape.py`), lazy SDK & Host hygiene
    # ------------------------------------------------------------------
    def test_dsp_modular_split_lazy_sdk_and_host_catalog_hygiene(self) -> None:
        dsp_path = WORKSPACE_DIR / "eeg_nf_dsp.py"
        eng_path = WORKSPACE_DIR / "plugins" / "doodle_jump" / "engine.py"
        tape_path = WORKSPACE_DIR / "plugins" / "doodle_jump" / "session_tape.py"
        facade_eng_path = WORKSPACE_DIR / "nf_doodle_engine.py"
        host_path = WORKSPACE_DIR / "eeg_plugin_host.py"

        for p, max_lines in (
            (dsp_path, 950),
            (eng_path, 950),
            (tape_path, 950),
            (facade_eng_path, 200),
            (host_path, 1000),
        ):
            self.assertTrue(p.is_file(), f"Missing expected module {p}")
            n_lines = len(p.read_text(encoding="utf-8").splitlines())
            self.assertLess(n_lines, max_lines, f"{p.name} has {n_lines} lines (expected <{max_lines})")

        host_src = host_path.read_text(encoding="utf-8")
        self.assertNotIn("currentframe", host_src, "eeg_plugin_host.py must not use inspect.currentframe()")
        self.assertNotIn("_caller_plugin_dirs", host_src)

        # Clean `-B` subprocess check:
        # 1) `import eeg_plugin_sdk` + `discover_plugin_catalog` loads ZERO PySide6 / scipy / numpy / eeg_nf_dsp
        # 2) `import nf_doodle_engine; import plugins.doodle_jump; import plugins.doodle_jump.engine` succeeds
        #    with ZERO PySide6 imports and exact class-object identity parity
        # 3) Lazy PEP-562 `__getattr__` resolves DSP and Qt symbols on demand
        probe = r"""
import sys
import tempfile
from pathlib import Path

import eeg_plugin_sdk

for forbidden in ("PySide6", "scipy", "numpy", "eeg_nf_dsp"):
    leaked = [m for m in sys.modules if m == forbidden or m.startswith(forbidden + ".")]
    assert leaked == [], f"import eeg_plugin_sdk leaked {forbidden}: {leaked}"

sdk_cat = eeg_plugin_sdk.discover_plugin_catalog(env_dirs="")
for forbidden in ("PySide6", "scipy"):
    leaked = [m for m in sys.modules if m == forbidden or m.startswith(forbidden + ".")]
    assert leaked == [], f"discover_plugin_catalog leaked {forbidden}: {leaked}"

# Missing entrypoint validation parity between SDK and Host
with tempfile.TemporaryDirectory() as td:
    broken_pkg = Path(td) / "broken_pkg"
    broken_pkg.mkdir()
    (broken_pkg / "plugin.json").write_text('{"id": "broken", "entrypoint": "missing_mod:create_plugin"}', encoding="utf-8")
    assert eeg_plugin_sdk.inspect_plugin_metadata(broken_pkg) is None

# Standard dotted imports after nf_doodle_engine (regression for sys.modules parent-binding Blocker)
import nf_doodle_engine
import eeg_nf_dsp
import plugins.doodle_jump
import plugins.doodle_jump.engine as dj_engine
import plugins.doodle_jump.session_tape as dj_tape

leaked_qt = [m for m in sys.modules if m == "PySide6" or m.startswith("PySide6.")]
assert leaked_qt == [], f"Importing nf_doodle_engine + plugins.doodle_jump.engine must not import PySide6: {leaked_qt}"

assert nf_doodle_engine.PosteriorAlphaTracker is eeg_nf_dsp.PosteriorAlphaTracker
assert nf_doodle_engine.ArtifactAndTiltGuard is eeg_nf_dsp.ArtifactAndTiltGuard
assert nf_doodle_engine.BaselineCalibrator is eeg_nf_dsp.BaselineCalibrator
assert nf_doodle_engine.DoodleJumpEngine is dj_engine.DoodleJumpEngine
assert nf_doodle_engine.GameSessionTape is dj_tape.GameSessionTape
assert nf_doodle_engine.enrich_gteg_with_game_session is dj_tape.enrich_gteg_with_game_session

# On-demand PEP-562 resolution on eeg_plugin_sdk
assert eeg_plugin_sdk.PosteriorAlphaTracker is eeg_nf_dsp.PosteriorAlphaTracker
_ = eeg_plugin_sdk.BaseViewerPlugin
assert any(m.startswith("PySide6") for m in sys.modules)

import eeg_plugin_host
host_cat = eeg_plugin_host.discover_plugin_catalog(env_dirs="")
assert [m.id for m in sdk_cat] == [m.id for m in host_cat]
print("MODULAR_SPLIT_AND_LAZY_SDK_OK")
"""
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONPATH"] = str(WORKSPACE_DIR)
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error::ResourceWarning", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("MODULAR_SPLIT_AND_LAZY_SDK_OK", proc.stdout)

    # ------------------------------------------------------------------
    # 6. Pop-Out unload, Pop-Out Light/Dark sync, Replay->Live transition & Goldfish bug regressions
    # ------------------------------------------------------------------
    def test_popout_unload_theme_sync_silent_stall_and_goldfish_bug_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
            app, _pipeline = view_eeg.build_pipeline(args)
            viewer = app.viewer
            buf = viewer.buffer
            host = viewer.plugin_host
            orig_appearance = viewer.appearance_mode

            try:
                # A. Host listener exception isolation + atomic RawRecorder.capture start_sample_index
                bad_calls = [0]

                def _throwing_listener(*_a: object) -> None:
                    bad_calls[0] += 1
                    raise RuntimeError("Synthetic listener failure must not crash acquisition")

                buf.add_raw_listener(_throwing_listener)
                try:
                    rec_file = td_path / "atomic_idx.gteg"
                    self.assertTrue(viewer.recording.start_to(rec_file, overwrite=True))
                    eeg0 = np.zeros((10, 8), dtype=np.float32)
                    tel0 = np.zeros((10, 9), dtype=np.float32)
                    tel0[:, 2] = 1.0
                    tel0[:, 7] = np.arange(1, 11, dtype=np.float32)
                    tel0[:, 8] = 1.0
                    idx0 = buf.recorder.capture(eeg0, tel0, time.monotonic())
                    tel1 = tel0.copy()
                    tel1[:, 7] += 10
                    idx1 = buf.recorder.capture(eeg0, tel1, time.monotonic() + 0.04)
                    self.assertEqual(idx0, 0)
                    self.assertEqual(idx1, 10)
                    self.assertEqual(bad_calls[0], 2)

                    loop = QEventLoop()
                    viewer.recording.settled.connect(lambda _ok: loop.quit())
                    viewer.recording.finish()
                    QTimer.singleShot(5000, loop.quit)
                    loop.exec()
                finally:
                    buf.remove_raw_listener(_throwing_listener)

                # B. Pop-Out Light/Dark non-reversion + Unload Active Plugin while popped out
                doodle = host.open_plugin("doodle_jump", activate=True)
                pop_win = doodle.pop_out()
                self.assertIsNotNone(pop_win)
                self.assertTrue(doodle.is_popped_out)

                viewer.set_appearance_mode("light")
                self.assertTrue(doodle.workspace.light, "Pop-out workspace must stay light without PaletteChange reversion")
                viewer.set_appearance_mode("dark")
                self.assertFalse(doodle.workspace.light, "Pop-out workspace must stay dark without PaletteChange reversion")

                self.assertEqual(host.active_plugin_spec(), "doodle_jump")
                self.assertTrue(host.unload_active_plugin())
                self.assertFalse(doodle.mounted)
                self.assertFalse(doodle.is_popped_out)
                QApplication.processEvents()
                self.assertFalse(pop_win.isVisible())

                # Re-open Doodle Jump cleanly after popped-out unload
                doodle2 = host.open_plugin("doodle_jump", activate=True)
                self.assertTrue(doodle2.mounted)
                ws2 = doodle2.workspace
                assert ws2 is not None

                # C. Replay -> Start Round / Exit Replay live transition & preset isolation
                ws2.set_channel_mode("oz")
                ws2.set_guard_mode("dry_cap")
                ws2.set_sensitivity("balanced")
                short_gteg = td_path / "short_replay.gteg"
                raw_s = np.zeros((100, 17), dtype=np.float32)
                raw_s[:, 10] = 1.0
                raw_s[:, 15] = np.arange(1, 101, dtype=np.float32)
                raw_s[:, 16] = 1.0
                ts_s = np.column_stack((np.arange(100, dtype=np.float64) // 10, np.arange(100, dtype=np.float64) / 250.0))
                gteg_format.write_gteg(
                    short_gteg,
                    raw_s,
                    ts_s,
                    [],
                    manifest_extra={
                        "source_mode": "synthetic_test",
                        "game": {"guard_mode": "standard", "sensitivity": "easy", "channel_mode": "posterior_mean"},
                    },
                )
                ws2.load_replay_gteg(short_gteg)
                self.assertTrue(ws2.replay_mode)
                self.assertFalse(ws2.guard_combo.isEnabled())
                self.assertFalse(ws2.sensitivity_combo.isEnabled())

                # Clicking Start Round during interactive replay exits replay & restores live combos
                ws2.start_round()
                self.assertFalse(ws2.replay_mode)
                self.assertTrue(ws2.guard_combo.isEnabled())
                self.assertEqual(ws2.guard_combo.currentData(), "dry_cap")
                self.assertEqual(ws2.sensitivity_combo.currentData(), "balanced")
                self.assertEqual(ws2.alpha_hud.mode_combo.currentData(), "oz")
                self.assertEqual(ws2.engine.state, "playing")

                # D. Pre-disconnect buffered frame MUST NOT resume gameplay after on_connection_failed
                eeg_pre = np.full((10, 8), 20.0, dtype=np.float32)
                tel_pre = np.zeros((10, 9), dtype=np.float32)
                tel_pre[:, 2] = 1.0
                tel_pre[:, 7] = np.arange(101, 111, dtype=np.float32)
                tel_pre[:, 8] = 1.0
                ws2.enqueue_raw_frame(eeg_pre, tel_pre, time.monotonic())
                doodle2.on_connection_failed("Headset RFCOMM link lost")
                self.assertEqual(ws2.engine.state, "artifact_pause")
                ws2._on_tick()
                self.assertEqual(
                    ws2.engine.state,
                    "artifact_pause",
                    "Buffered pre-disconnect frame must not flip artifact_pause back to playing",
                )

                # E. AlphaCalmTrainerPlugin initial WARMUP badge, empty-drain 10 s calibration & silent-stall hold
                calm = host.open_plugin("alpha_calm_trainer", activate=True)
                calm._on_tick()
                self.assertEqual(calm.widget.badge.text(), "WARMUP")
                calm.toggle_quick_baseline()
                self.assertTrue(calm.calibrator.active)
                calm.calibrator._start_mono_s -= 11.0  # simulate 11 s elapsed on silent stream
                calm._on_tick()
                self.assertFalse(calm.calibrator.active, "10 s calibration must complete even when stream is silent")
            finally:
                viewer.set_appearance_mode(orig_appearance)
                host.unmount_all()
                viewer.timer.stop()
                viewer.window_handle.close()
                viewer.window_handle.deleteLater()
                QApplication.processEvents()

    # ------------------------------------------------------------------
    # 7. Toolbar .gteg replay honesty for DoodleJump & AlphaCalmTrainer + packaging metadata
    # ------------------------------------------------------------------
    def test_toolbar_gteg_replay_honesty_for_doodle_and_alpha_calm_trainer(self) -> None:
        fixture = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"
        self.assertTrue(fixture.is_file(), f"Missing CI replay fixture: {fixture}")

        # Verify pyproject.toml explicitly ships plugins/doodle_jump/plugin.json
        import tomllib

        pyproject = tomllib.loads((WORKSPACE_DIR / "pyproject.toml").read_text(encoding="utf-8"))
        pkg_data = pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
        self.assertIn("plugin.json", pkg_data.get("plugins.doodle_jump", []))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
                app, _pipeline = view_eeg.build_pipeline(args)
                viewer = app.viewer
                buf = viewer.buffer
                host = viewer.plugin_host
                viewer.timer.stop()

                try:
                    # A. Toolbar import_file with mounted doodle_jump MUST NOT double-feed tracker,
                    #    and Doodle's own Exit Replay (or Start Round) must stop viewer.gteg_importer!
                    doodle = host.open_plugin("doodle_jump", activate=True)
                    calm = host.open_plugin("alpha_calm_trainer", activate=False)
                    ws = doodle.workspace
                    assert ws is not None
                    ws._tick_timer.stop()
                    for t in calm._owned_timers:
                        t.stop()

                    self.assertEqual(ws.tracker.sample_count, 0)
                    self.assertEqual(ws.tracker.estimate_count, 0)

                    self.assertTrue(viewer.gteg_importer.import_file(fixture))
                    self.assertTrue(viewer.replay_mode)
                    self.assertTrue(buf.is_replay)
                    self.assertTrue(viewer.gteg_importer.is_active)
                    self.assertTrue(ws.replay_mode)
                    self.assertFalse(ws.canvas.replay_badge.isHidden())
                    self.assertFalse(ws.guard_combo.isEnabled())

                    # Pump host replay ticks & workspace ticks; tracker must remain completely untouched
                    for _ in range(10):
                        viewer.gteg_importer._on_replay_tick()
                        ws._on_tick()

                    # Even a raw frame pushed directly into _raw_queue during replay must be discarded
                    raw_dummy_eeg = np.full((10, 8), 25.0, dtype=np.float32)
                    raw_dummy_tel = np.zeros((10, 9), dtype=np.float32)
                    raw_dummy_tel[:, 2] = 1.0
                    raw_dummy_tel[:, 7] = np.arange(1, 11, dtype=np.float32)
                    raw_dummy_tel[:, 8] = 1.0
                    ws._raw_queue.put_nowait((raw_dummy_eeg, raw_dummy_tel, time.monotonic(), None))
                    ws.enqueue_raw_frame(raw_dummy_eeg, raw_dummy_tel, time.monotonic())
                    ws._on_tick()

                    self.assertEqual(ws.tracker.sample_count, 0)
                    self.assertEqual(ws.tracker.estimate_count, 0)
                    self.assertTrue(ws._raw_queue.empty())

                    # Clicking Doodle's own Exit Replay must stop host gteg_importer without recursion
                    ws.replay_exit_btn.click()
                    self.assertFalse(ws.replay_mode)
                    self.assertTrue(ws.canvas.replay_badge.isHidden())
                    self.assertEqual(ws.tracker.sample_count, 0)
                    self.assertEqual(ws.tracker.estimate_count, 0)
                    self.assertFalse(viewer.gteg_importer.is_active)
                    self.assertFalse(viewer.replay_mode)
                    self.assertFalse(buf.is_replay)
                    self.assertTrue(viewer.exit_replay_button.isHidden())

                    # Clicking Start Round during host replay must also stop host gteg_importer cleanly
                    self.assertTrue(viewer.gteg_importer.import_file(fixture))
                    self.assertTrue(viewer.gteg_importer.is_active)
                    self.assertTrue(ws.replay_mode)
                    ws.start_round()
                    self.assertFalse(ws.replay_mode)
                    self.assertFalse(viewer.gteg_importer.is_active)
                    self.assertFalse(viewer.replay_mode)
                    self.assertFalse(buf.is_replay)
                    self.assertEqual(ws.engine.state, "playing")

                    # B. Toolbar import_file + stop_replay with mounted alpha_calm_trainer must reset
                    #    tracker counts, streaks, calibration contamination, and UI labels completely!
                    self.assertTrue(viewer.gteg_importer.import_file(fixture))
                    self.assertEqual(calm.widget.badge.text(), "REPLAY (.gteg)")

                    # Pump replay ticks + continuous-counter high-alpha replay burst so tracker, streak & cal are populated
                    for _ in range(5):
                        viewer.gteg_importer._on_replay_tick()
                    calm._on_tick()
                    if calm.guard._last_bad_mono_s is not None:
                        calm.guard._last_bad_mono_s -= 1.0  # expire dropout hold-off without sleeping
                    next_cnt = int(viewer.gteg_importer._emitted_counter or 0) + 1
                    t_r = np.arange(600, dtype=np.float64) / 250.0
                    eeg_hi = np.zeros((600, 8), dtype=np.float32)
                    eeg_hi[:, 5:8] = (28.0 * np.sin(2.0 * np.pi * 10.0 * t_r))[:, None].astype(np.float32)
                    aux_hi = np.zeros((600, 9), dtype=np.float32)
                    aux_hi[:, 2] = 1.0
                    aux_hi[:, 6] = 90.0
                    aux_hi[:, 7] = np.arange(next_cnt, next_cnt + 600, dtype=np.float32)
                    aux_hi[:, 8] = 1.0
                    buf.step_replay(eeg_hi, aux_hi)
                    for _ in range(6):
                        calm._last_tick_s = time.monotonic() - 0.1
                        calm._on_tick()

                    # Also run & finish Quick Baseline during replay, then trigger a dropout HOLD before stop_replay
                    calm.toggle_quick_baseline()
                    calm.calibrator._start_mono_s -= 3.0
                    aux_hi2 = aux_hi[:100].copy()
                    aux_hi2[:, 7] = np.arange(next_cnt + 600, next_cnt + 700, dtype=np.float32)
                    buf.step_replay(eeg_hi[:100], aux_hi2)
                    calm._on_tick()
                    calm.toggle_quick_baseline()

                    aux_drop = np.zeros((10, 9), dtype=np.float32)
                    aux_drop[:, 2] = 1.0
                    aux_drop[:, 7] = np.arange(next_cnt + 700, next_cnt + 710, dtype=np.float32)
                    aux_drop[:, 8] = 0.0
                    buf.step_replay(np.zeros((10, 8), dtype=np.float32), aux_drop)
                    calm._on_tick()

                    self.assertEqual(calm.widget.badge.text(), "REPLAY (.gteg)")
                    self.assertGreater(calm.tracker.sample_count, 0)
                    self.assertGreater(calm.tracker.estimate_count, 0)
                    self.assertGreater(calm.tracker.dropout_resets, 0)
                    self.assertGreater(calm._best_streak_s, 0.0)
                    self.assertFalse(calm._signal_ok)
                    self.assertIsNotNone(calm._last_calibration)
                    self.assertNotEqual(calm._baseline_uv2, 15.0)

                    # Leave an undrained replay block in _raw_sub right before stop_replay()
                    viewer.gteg_importer._on_replay_tick()
                    viewer.gteg_importer.stop_replay()

                    self.assertFalse(viewer.replay_mode)
                    self.assertFalse(buf.is_replay)
                    self.assertEqual(calm.tracker.sample_count, 0)
                    self.assertEqual(calm.tracker.estimate_count, 0)
                    self.assertEqual(calm.tracker.dropout_resets, 0)
                    self.assertEqual(calm._streak_s, 0.0)
                    self.assertEqual(calm._best_streak_s, 0.0)
                    self.assertEqual(calm._calm_ema, 0.0)
                    self.assertTrue(calm._signal_ok)
                    self.assertIsNone(calm._last_frame_mono_s)
                    self.assertEqual(calm._baseline_uv2, 15.0)
                    self.assertIsNone(calm._last_calibration)
                    self.assertEqual(calm._raw_sub.drain(), [])
                    self.assertEqual(calm.widget.badge.text(), "WARMUP")
                    self.assertIn("Best 0.0 s · BT rst 0", calm.widget.metrics_label.text())

                    # Verify a subsequent short live recording manifest has ZERO leaked replay state
                    calm._on_tick()
                    self.assertEqual(calm.widget.badge.text(), "WARMUP")
                    live_gteg = td_path / "post_replay_live.gteg"
                    self.assertTrue(viewer.recording.start_to(live_gteg, overwrite=True))
                    t0 = time.monotonic()
                    for f_i in range(10):  # 100 samples (< 500 warmup -> 0 live estimates)
                        eeg_l = np.zeros((10, 8), dtype=np.float32)
                        tel_l = np.zeros((10, 9), dtype=np.float32)
                        tel_l[:, 2] = 1.0
                        tel_l[:, 6] = 95.0
                        tel_l[:, 7] = np.arange(f_i * 10 + 1, f_i * 10 + 11, dtype=np.float32)
                        tel_l[:, 8] = 1.0
                        buf.recorder.capture(eeg_l, tel_l, t0 + (f_i + 1) * 0.04)
                    calm._on_tick()

                    settled_ok: list[bool] = []
                    loop = QEventLoop()
                    viewer.recording.settled.connect(lambda ok: (settled_ok.append(bool(ok)), loop.quit()))
                    viewer.recording.finish()
                    QTimer.singleShot(10000, loop.quit)
                    loop.exec()
                    self.assertEqual(settled_ok, [True])

                    live_sess = gteg_format.read_gteg(live_gteg, verify_checksums=True)
                    calm_meta = live_sess.manifest["alpha_calm_trainer"]
                    self.assertEqual(calm_meta["alpha_10hz_count"], 0)
                    self.assertEqual(calm_meta["best_calm_streak_s"], 0.0)
                    self.assertEqual(calm_meta["dropout_resets"], 0)
                    self.assertIsNone(calm_meta["calibration"])

                    # C. Late mount: mounting doodle_jump AFTER import_file immediately enters replay mode!
                    self.assertTrue(host.unload_plugin("doodle_jump"))
                    self.assertTrue(viewer.gteg_importer.import_file(fixture))
                    viewer.gteg_importer._on_replay_tick()

                    doodle_late = host.open_plugin("doodle_jump", activate=True)
                    ws_late = doodle_late.workspace
                    assert ws_late is not None
                    ws_late._tick_timer.stop()

                    self.assertTrue(ws_late.replay_mode)
                    self.assertFalse(ws_late.canvas.replay_badge.isHidden())
                    self.assertFalse(ws_late.guard_combo.isEnabled())
                    viewer.gteg_importer._on_replay_tick()
                    ws_late._on_tick()
                    self.assertEqual(ws_late.tracker.sample_count, 0)
                    self.assertEqual(ws_late.tracker.estimate_count, 0)

                    ws_late.replay_exit_btn.click()
                    self.assertFalse(ws_late.replay_mode)
                    self.assertFalse(viewer.gteg_importer.is_active)
                    self.assertFalse(viewer.replay_mode)
                    self.assertFalse(buf.is_replay)
                finally:
                    viewer.gteg_importer.shutdown()
                    host.unmount_all()
                    viewer.timer.stop()
                    viewer.window_handle.close()
                    viewer.window_handle.deleteLater()
                    QApplication.processEvents()

    # ------------------------------------------------------------------
    # 8. AlphaCalmTrainer: 2s clean calibration, acquisition-time burst, mode isolation,
    #    post-dropout warm-up, session isolation, unload-during-save & live-under-replay
    # ------------------------------------------------------------------
    def test_alpha_calm_trainer_calibration_isolation_warmup_session_scope_unload_and_live_under_replay(self) -> None:
        fixture = WORKSPACE_DIR / "fixtures" / "sample_replay_check.gteg"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
                app, _pipeline = view_eeg.build_pipeline(args)
                viewer = app.viewer
                buf = viewer.buffer
                host = viewer.plugin_host
                viewer.timer.stop()

                def _mk_block(start_cnt: int, n_rows: int, *, amp: float = 24.0, val: float = 1.0, clip_oz: bool = False):
                    t_v = (np.arange(n_rows, dtype=np.float64) + start_cnt) / 250.0
                    e = np.zeros((n_rows, 8), dtype=np.float32)
                    if val == 1.0:
                        e[:, 5:8] = (amp * np.sin(2.0 * np.pi * 10.0 * t_v))[:, None].astype(np.float32)
                    if clip_oz:
                        e[0, 6] = 750_000.0
                    tl = np.zeros((n_rows, 9), dtype=np.float32)
                    tl[:, 2] = 1.0
                    tl[:, 6] = 92.0
                    tl[:, 7] = np.arange(start_cnt, start_cnt + n_rows, dtype=np.float32)
                    tl[:, 8] = val
                    return e, tl

                def _finish_save() -> None:
                    res: list[bool] = []
                    loop = QEventLoop()
                    viewer.recording.settled.connect(lambda ok: (res.append(bool(ok)), loop.quit()))
                    viewer.recording.finish()
                    QTimer.singleShot(10000, loop.quit)
                    loop.exec()
                    self.assertEqual(res, [True])

                try:
                    calm = host.open_plugin("alpha_calm_trainer", activate=True)
                    for tmr in calm._owned_timers:
                        tmr.stop()

                    # A. Full 2s window_clean gate + buffered-burst acquisition-timestamp calibration
                    t0 = time.monotonic() - 12.0
                    calm.calibrator.start(t0, channel_mode="oz")
                    cnt = 1
                    # First 2 s (500 samples) include a rail clip at sample 100 -> contaminated window
                    for f_i in range(50):
                        e_b, t_b = _mk_block(cnt, 10, amp=20.0, clip_oz=(f_i == 10))
                        calm._on_raw_frame_tagged(e_b, t_b, t0 + (f_i + 1) * 0.04, None)
                        cnt += 10
                    # Next 8.5 s (2125 samples) clean 20 uV 10 Hz alpha (~200 uV^2) queued as ONE burst!
                    for f_i in range(50, 265):
                        e_b, t_b = _mk_block(cnt, 10, amp=20.0)
                        calm._on_raw_frame_tagged(e_b, t_b, t0 + (f_i + 1) * 0.04, None)
                        cnt += 10
                    # Single _on_tick() drains the entire 10.5 s burst AFTER wall clock elapsed >= 10 s:
                    # MUST accumulate all clean in-window estimates BEFORE finalizing (NOT 0 fallback!)
                    calm._on_tick()
                    self.assertFalse(calm.calibrator.active)
                    self.assertIsNotNone(calm._last_calibration)
                    assert calm._last_calibration is not None
                    self.assertFalse(calm._last_calibration.used_fallback)
                    self.assertGreater(calm._last_calibration.n_estimates, 40)
                    self.assertAlmostEqual(calm._baseline_uv2, 200.0, delta=6.0)

                    # B. Signal-mode calibration isolation (Oz baseline MUST NOT leak into posterior_mean)
                    calm.set_channel_mode("posterior_mean")
                    self.assertEqual(calm._baseline_uv2, 15.0)
                    self.assertIsNone(calm._last_calibration)
                    calm.set_channel_mode("oz")
                    self.assertAlmostEqual(calm._baseline_uv2, 200.0, delta=6.0)
                    self.assertIsNotNone(calm._last_calibration)

                    # C. Post-dropout explicit warm-up ("Warming up (80/500)…", NOT "EEG clean" / "CALM")
                    prev_seg = calm.tracker.segment_id
                    e_d, t_d = _mk_block(cnt, 10, val=0.0)
                    cnt += 10
                    calm._on_raw_frame_tagged(e_d, t_d, time.monotonic(), None)
                    calm._on_tick()
                    self.assertIsNone(calm.tracker.latest_estimate)
                    self.assertEqual(calm.tracker.segment_id, prev_seg + 1)
                    # Expire 0.25 s guard holdoff and send 80 clean samples (< 500 window)
                    if calm.guard._last_bad_mono_s is not None:
                        calm.guard._last_bad_mono_s -= 1.0
                    t_post = time.monotonic()
                    for f_i in range(8):
                        e_w, t_w = _mk_block(cnt, 10, amp=20.0)
                        cnt += 10
                        calm._on_raw_frame_tagged(e_w, t_w, t_post + (f_i + 1) * 0.04, None)
                    calm._on_tick()
                    self.assertTrue(calm._signal_ok)
                    self.assertEqual(calm.widget.badge.text(), "WARMUP")
                    self.assertIn("Warming up (80/500)", calm.widget.ring._status_text)
                    self.assertNotIn("EEG clean", calm.widget.ring._status_text)

                    # D. Recording session isolation across back-to-back recordings
                    calm.tracker.reset()
                    calm.guard.reset()
                    rec1 = td_path / "calm_rec1.gteg"
                    self.assertTrue(viewer.recording.start_to(rec1, overwrite=True))
                    t_r1 = time.monotonic()
                    for f_i in range(75):
                        e_b, t_b = _mk_block(f_i * 10 + 1, 10, amp=30.0)
                        buf.recorder.capture(e_b, t_b, t_r1 + (f_i + 1) * 0.04)
                        if f_i % 5 == 0:
                            calm._last_tick_s = time.monotonic() - 0.05
                            calm._on_tick()
                    calm._last_tick_s = time.monotonic() - 0.05
                    calm._on_tick()
                    _finish_save()
                    s1 = gteg_format.read_gteg(rec1, verify_checksums=True)
                    self.assertEqual(s1.manifest["alpha_calm_trainer"]["alpha_10hz_count"], 11)
                    self.assertIsNotNone(s1.manifest["alpha_calm_trainer"]["mean_alpha_ratio"])

                    # Recording #2: only 100 samples (< 500) -> MUST report 0 estimates & 0.0 streak (zero bleed from rec1!)
                    rec2 = td_path / "calm_rec2.gteg"
                    self.assertTrue(viewer.recording.start_to(rec2, overwrite=True))
                    t_r2 = time.monotonic()
                    for f_i in range(10):
                        e_b, t_b = _mk_block(751 + f_i * 10, 10, amp=30.0)
                        buf.recorder.capture(e_b, t_b, t_r2 + (f_i + 1) * 0.04)
                    calm._on_tick()
                    _finish_save()
                    s2 = gteg_format.read_gteg(rec2, verify_checksums=True)
                    m2 = s2.manifest["alpha_calm_trainer"]
                    self.assertEqual(m2["alpha_10hz_count"], 0)
                    self.assertIsNone(m2["mean_alpha_ratio"])
                    self.assertEqual(m2["best_calm_streak_s"], 0.0)
                    self.assertEqual(m2["dropout_resets"], 0)

                    # E. Live-under-replay isolation: pre-import queued live EEG MUST NEVER mix into replay!
                    calm.tracker.reset()
                    calm.guard.reset()
                    e_live, t_live = _mk_block(1, 500, amp=35.0)
                    buf.step({"eeg": e_live, "telemetry": t_live})
                    # Live frame is queued in calm._raw_sub / _tagged_frames (not yet drained!)
                    self.assertTrue(viewer.gteg_importer.import_file(fixture))
                    # Immediately after import_file -> load_replay_gteg cleared live queue & reset tracker!
                    self.assertEqual(calm.tracker.sample_count, 0)
                    # Even if a stale generation-0 live frame was tagged before begin_replay, _on_tick drops it!
                    calm._tagged_frames.append((e_live, t_live, time.monotonic(), None, max(0, buf.source_generation - 1)))
                    calm._on_tick()
                    viewer.gteg_importer.stop_replay()
                    self.assertEqual(calm.tracker.sample_count, 0)

                    # F. Unload while recording is ACTIVE -> drains queue & preserves alpha_calm_trainer manifest!
                    rec3 = td_path / "calm_unload_mid_rec.gteg"
                    self.assertTrue(viewer.recording.start_to(rec3, overwrite=True))
                    t_r3 = time.monotonic()
                    for f_i in range(75):  # 750 samples -> 11 estimates, left queued until unload!
                        e_b, t_b = _mk_block(f_i * 10 + 1, 10, amp=26.0)
                        buf.recorder.capture(e_b, t_b, t_r3 + (f_i + 1) * 0.04)
                    self.assertTrue(host.unload_plugin("alpha_calm_trainer"))
                    self.assertFalse(calm.mounted)
                    _finish_save()
                    s3 = gteg_format.read_gteg(rec3, verify_checksums=True)
                    self.assertIn("alpha_calm_trainer", s3.manifest)
                    self.assertEqual(s3.manifest["alpha_calm_trainer"]["alpha_10hz_count"], 11)
                finally:
                    viewer.gteg_importer.shutdown()
                    host.unmount_all()
                    viewer.timer.stop()
                    viewer.window_handle.close()
                    viewer.window_handle.deleteLater()
                    QApplication.processEvents()

    # ------------------------------------------------------------------
    # 9. AlphaCalmTrainer: replay mode-switch baseline isolation, slow-listener unload flush,
    #    and unload-during-save OSError->retry (+ zero double-enrichment on normal save)
    # ------------------------------------------------------------------
    def test_alpha_calm_replay_mode_baseline_isolation_and_unmount_flush_retry(self) -> None:
        import gc
        import threading
        import weakref
        from PySide6.QtCore import QEvent
        import plugins.alpha_bar_trainer as abt

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                args = view_eeg.parse_args(["--simulate", "--notch", "60", "--frame-size", "10"])
                app, _pipeline = view_eeg.build_pipeline(args)
                viewer = app.viewer
                buf = viewer.buffer
                host = viewer.plugin_host
                viewer.timer.stop()

                def _step_frames(start_cnt: int, n_frames: int, *, amp: float = 24.0) -> None:
                    for f_i in range(n_frames):
                        c0 = start_cnt + f_i * 10
                        t_v = (np.arange(10, dtype=np.float64) + c0) / 250.0
                        eeg = np.zeros((10, 8), dtype=np.float32)
                        eeg[:, 5:8] = (amp * np.sin(2.0 * np.pi * 10.0 * t_v))[:, None].astype(np.float32)
                        tel = np.zeros((10, 9), dtype=np.float32)
                        tel[:, 2] = 1.0
                        tel[:, 6] = 92.0
                        tel[:, 7] = np.arange(c0, c0 + 10, dtype=np.float32)
                        tel[:, 8] = 1.0
                        buf.step({"eeg": eeg, "telemetry": tel})

                def _wait_settled(expected_ok: bool = True) -> None:
                    res: list[bool] = []
                    loop = QEventLoop()

                    def _done(ok: bool) -> None:
                        res.append(bool(ok))
                        loop.quit()

                    viewer.recording.settled.connect(_done)
                    QTimer.singleShot(10000, loop.quit)
                    loop.exec()
                    viewer.recording.settled.disconnect(_done)
                    self.assertEqual(res, [expected_ok])

                try:
                    # A. Mode switch during replay + exit_replay_mode MUST NOT leak live "oz" baseline onto "posterior_mean"
                    calm = host.open_plugin("alpha_calm_trainer", activate=True)
                    for tmr in calm._owned_timers:
                        tmr.stop()

                    live_oz_cal = eeg_plugin_sdk.CalibrationResult(
                        channel_mode="oz", duration_s=10.0, exclude_s=1.5, n_estimates=80,
                        baseline_median_uv2=50.0, baseline_iqr_uv2=4.0, target_uv2=62.5,
                        po7_median_uv2=48.0, oz_median_uv2=50.0, po8_median_uv2=52.0,
                        used_fallback=False, started_mono_s=10.0, finished_mono_s=20.0,
                    )
                    with calm._dsp_lock:
                        calm._apply_calibration_locked(live_oz_cal)
                    self.assertEqual(calm._channel_mode, "oz")
                    self.assertEqual(calm._baseline_uv2, 50.0)

                    # Enter replay, switch to uncalibrated posterior_mean, calibrate in replay (90 uV^2), then exit replay
                    viewer.replay_mode = True
                    calm.load_replay_gteg()
                    calm.set_channel_mode("posterior_mean")
                    replay_pm_cal = eeg_plugin_sdk.CalibrationResult(
                        channel_mode="posterior_mean", duration_s=10.0, exclude_s=1.5, n_estimates=80,
                        baseline_median_uv2=90.0, baseline_iqr_uv2=5.0, target_uv2=112.5,
                        po7_median_uv2=90.0, oz_median_uv2=90.0, po8_median_uv2=90.0,
                        used_fallback=False, started_mono_s=30.0, finished_mono_s=40.0,
                    )
                    with calm._dsp_lock:
                        calm._apply_calibration_locked(replay_pm_cal)
                    self.assertEqual(calm._baseline_uv2, 90.0)
                    self.assertTrue(calm._calibrated_in_replay)

                    viewer.replay_mode = False
                    calm.exit_replay_mode()
                    self.assertEqual(calm._channel_mode, "posterior_mean")
                    self.assertEqual(calm._baseline_uv2, abt.DEFAULT_BASELINE_UV2)
                    self.assertEqual(calm._target_uv2, abt.DEFAULT_TARGET_UV2)
                    self.assertIsNone(calm._last_calibration)
                    # Switching back to "oz" restores live 50.0 baseline without contaminating posterior_mean
                    calm.set_channel_mode("oz")
                    self.assertEqual(calm._baseline_uv2, 50.0)
                    self.assertIs(calm._last_calibration, live_oz_cal)
                    calm.set_channel_mode("posterior_mean")
                    self.assertEqual(calm._baseline_uv2, abt.DEFAULT_BASELINE_UV2)
                    self.assertIsNone(calm._last_calibration)

                    # Also verify when posterior_mean WAS pre-calibrated live (30.0), exit_replay_mode restores 30.0 (not 50.0 or 90.0)
                    live_pm_cal = eeg_plugin_sdk.CalibrationResult(
                        channel_mode="posterior_mean", duration_s=10.0, exclude_s=1.5, n_estimates=80,
                        baseline_median_uv2=30.0, baseline_iqr_uv2=3.0, target_uv2=37.5,
                        po7_median_uv2=30.0, oz_median_uv2=30.0, po8_median_uv2=30.0,
                        used_fallback=False, started_mono_s=50.0, finished_mono_s=60.0,
                    )
                    with calm._dsp_lock:
                        calm._apply_calibration_locked(live_pm_cal)
                    calm.set_channel_mode("oz")
                    viewer.replay_mode = True
                    calm.load_replay_gteg()
                    calm.set_channel_mode("posterior_mean")
                    with calm._dsp_lock:
                        calm._apply_calibration_locked(replay_pm_cal)
                    viewer.replay_mode = False
                    calm.exit_replay_mode()
                    self.assertEqual(calm._channel_mode, "posterior_mean")
                    self.assertEqual(calm._baseline_uv2, 30.0)
                    self.assertIs(calm._last_calibration, live_pm_cal)
                    calm.set_channel_mode("oz")
                    self.assertEqual(calm._baseline_uv2, 50.0)

                    # B. Mid-recording unload with slow sibling listener MUST flush DisplaySink._listener_queue
                    calm.tracker.reset()
                    calm.guard.reset()
                    first_hit = [True]

                    def _slow_sibling(_eeg, _tel, _arr, _rec_idx=None) -> None:
                        if first_hit[0]:
                            first_hit[0] = False
                            time.sleep(0.08)

                    buf.add_raw_listener(_slow_sibling)
                    flush_gteg = td_path / "calm_unload_flush.gteg"
                    self.assertTrue(viewer.recording.start_to(flush_gteg, overwrite=True))
                    _step_frames(1, 75, amp=26.0)
                    self.assertTrue(host.unload_plugin("alpha_calm_trainer"))
                    buf.remove_raw_listener(_slow_sibling)
                    viewer.recording.finish()
                    _wait_settled(expected_ok=True)

                    s_fl = gteg_format.read_gteg(flush_gteg, verify_checksums=True)
                    self.assertEqual(len(s_fl.raw_eeg), 750)
                    self.assertEqual(s_fl.manifest["alpha_calm_trainer"]["alpha_10hz_count"], 11)
                    self.assertEqual(viewer.recording._post_save_enrichers, [])

                    # C. Unload Calm DURING in-flight save whose recorder.stop() raises OSError -> retry preserves Calm data!
                    calm_r = host.open_plugin("alpha_calm_trainer", activate=True)
                    for tmr in calm_r._owned_timers:
                        tmr.stop()
                    fail_gteg = td_path / "calm_inflight_fail.gteg"
                    retry_gteg = td_path / "calm_inflight_retry.gteg"
                    self.assertTrue(viewer.recording.start_to(fail_gteg, overwrite=True))
                    _step_frames(1, 75, amp=26.0)
                    buf.flush_raw_listeners(timeout=2.0)

                    entered_stop = threading.Event()
                    release_stop = threading.Event()
                    orig_stop = buf.recorder.stop
                    fail_once = [True]

                    def _blocking_fail_stop(*a, **kw):
                        if fail_once[0]:
                            fail_once[0] = False
                            entered_stop.set()
                            release_stop.wait(timeout=5.0)
                            raise OSError("Simulated disk full for Calm")
                        return orig_stop(*a, **kw)

                    buf.recorder.stop = _blocking_fail_stop
                    try:
                        viewer.recording.finish()
                        self.assertTrue(entered_stop.wait(timeout=5.0))
                        self.assertIsNotNone(viewer.recording.worker)

                        ws_ref = weakref.ref(calm_r.widget)
                        self.assertTrue(host.unload_plugin("alpha_calm_trainer"))
                        self.assertIsNone(calm_r.widget)
                        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                        QApplication.processEvents()
                        gc.collect()
                        self.assertIsNone(ws_ref())

                        release_stop.set()
                        _wait_settled(expected_ok=False)
                        self.assertTrue(buf.recorder.pending)
                        self.assertEqual(len(viewer.recording._post_save_enrichers), 1)

                        viewer.recording.finish(retry_gteg, overwrite=True)
                        _wait_settled(expected_ok=True)
                    finally:
                        buf.recorder.stop = orig_stop

                    s_rt = gteg_format.read_gteg(retry_gteg, verify_checksums=True)
                    self.assertEqual(len(s_rt.raw_eeg), 750)
                    self.assertIn("alpha_calm_trainer", s_rt.manifest)
                    self.assertEqual(s_rt.manifest["alpha_calm_trainer"]["alpha_10hz_count"], 11)
                    self.assertIsNotNone(s_rt.manifest["alpha_calm_trainer"]["mean_alpha_ratio"])
                    self.assertEqual(viewer.recording._post_save_enrichers, [])

                    # D. Unload Calm DURING succeeding in-flight save -> enriches EXACTLY ONCE & cleans up!
                    calm_ok = host.open_plugin("alpha_calm_trainer", activate=True)
                    for tmr in calm_ok._owned_timers:
                        tmr.stop()
                    ok_gteg = td_path / "calm_inflight_ok.gteg"
                    self.assertTrue(viewer.recording.start_to(ok_gteg, overwrite=True))
                    _step_frames(1, 75, amp=26.0)
                    buf.flush_raw_listeners(timeout=2.0)

                    entered_ok = threading.Event()
                    release_ok = threading.Event()
                    orig_stop_ok = buf.recorder.stop

                    def _blocking_ok_stop(*a, **kw):
                        entered_ok.set()
                        release_ok.wait(timeout=5.0)
                        return orig_stop_ok(*a, **kw)

                    enrich_calls = [0]
                    orig_enrich_key = abt.enrich_gteg_manifest_key

                    def _counting_enrich_key(*a, **kw):
                        enrich_calls[0] += 1
                        return orig_enrich_key(*a, **kw)

                    buf.recorder.stop = _blocking_ok_stop
                    try:
                        with patch.object(abt, "enrich_gteg_manifest_key", side_effect=_counting_enrich_key):
                            viewer.recording.finish()
                            self.assertTrue(entered_ok.wait(timeout=5.0))
                            self.assertTrue(host.unload_plugin("alpha_calm_trainer"))
                            release_ok.set()
                            _wait_settled(expected_ok=True)
                    finally:
                        buf.recorder.stop = orig_stop_ok

                    self.assertEqual(enrich_calls[0], 1)
                    self.assertEqual(viewer.recording._post_save_enrichers, [])
                    s_ok = gteg_format.read_gteg(ok_gteg, verify_checksums=True)
                    self.assertEqual(s_ok.manifest["alpha_calm_trainer"]["alpha_10hz_count"], 11)
                finally:
                    viewer.gteg_importer.shutdown()
                    host.unmount_all()
                    viewer.timer.stop()
                    viewer.window_handle.close()
                    viewer.window_handle.deleteLater()
                    QApplication.processEvents()


if __name__ == "__main__":
    unittest.main()
