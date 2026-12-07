"""CI guardrails for open-source repository readiness and general-purpose plugin SDK primitives."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

import view_eeg
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtWidgets import QApplication, QMainWindow
from unittest.mock import patch

import eeg_plugin_sdk
from eeg_nf_dsp import (
    MOTOR_CORTEX_INDICES,
    UNICORN_CHANNEL_NAMES,
    MultiChannelBandTracker,
    band_power_uv2,
    evaluate_channel_quality,
    resolve_channel_index,
)
from eeg_stream import DisplaySink
from eeg_window import ViewerWindow

REPO_ROOT = Path(__file__).resolve().parents[1]


class PublicRepoReadinessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_required_public_launch_files_and_no_leaked_home_paths(self) -> None:
        required = (
            "LICENSE",
            "docs/THIRD_PARTY_NOTICES.md",
            ".gitignore",
            "pyproject.toml",
            "requirements.txt",
            "docs/CONTRIBUTING.md",
            "README.md",
            "docs/USER_GUIDE.md",
            "docs/PLUGIN_ARCHITECTURE.md",
            "docs/CUSTOM_PLUGINS.md",
            "gtec-Unicorn-Studio.bat",
            "gtec-Unicorn-Studio.command",
            "scripts/build_macos_app.sh",
            "scripts/setup_macos.command",
            "scripts/setup_windows.ps1",
            "packaging/launcher_win.c",
            "packaging/unicorn_studio.rc",
            "packaging/make_icons.py",
            "packaging/build_windows.py",
            "packaging/windows-installer.nsi",
            "packaging/WINDOWS-README.txt",
            "packaging/build_macos_dmg.sh",
            ".github/workflows/ci.yml",
            ".github/workflows/release.yml",
        )
        for rel in required:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing public launch file: {rel}")

        ignored_local_logs = {
            "AGENT_SYNC.md",
            "process_plan.md",
            "goldfish_review_report.md",
            "2026-12-04_DRIFT_REPORT.md",
            "s3e2_hybrid_black.py",
            "check_unicorn.py",
            "stream_eeg.py",
        }
        public_files = [
            *REPO_ROOT.glob("*.py"),
            *REPO_ROOT.glob("src/*.py"),
            *REPO_ROOT.glob("*.md"),
            *REPO_ROOT.glob("docs/*.md"),
            *REPO_ROOT.glob("*.toml"),
            *REPO_ROOT.glob("plugins/**/*.py"),
            *REPO_ROOT.glob("scripts/*"),
            *REPO_ROOT.glob("packaging/*"),
            *REPO_ROOT.glob(".github/workflows/*.yml"),
        ]
        for path in public_files:
            if path.name in ignored_local_logs or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn(
                "/Users/",
                text,
                f"Hardcoded macOS home path leaked in public file {path.relative_to(REPO_ROOT)}",
            )

    def test_gitignore_blocks_private_runs_vendor_and_env_artifacts(self) -> None:
        if not (REPO_ROOT / ".git").exists():
            return
        must_ignore = (
            ".venv/bin/python",
            "runs/20261204_test/session.gteg",
            "qt_plugins_mirror/plugins",
            "s3e2_hybrid_black.py",
            "AGENT_SYNC.md",
            "gtec-Unicorn-Studio-Source.zip",
            "gtec-Unicorn-Studio.app/Contents/MacOS/UnicornStudio",
        )
        for candidate in must_ignore:
            proc = subprocess.run(
                ["git", "check-ignore", "-q", candidate],
                cwd=REPO_ROOT,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Expected .gitignore to ignore {candidate}")

        keep_fixture = subprocess.run(
            ["git", "check-ignore", "-q", "fixtures/sample_replay_check.gteg"],
            cwd=REPO_ROOT,
            check=False,
        )
        self.assertNotEqual(
            keep_fixture.returncode,
            0,
            "fixtures/sample_replay_check.gteg must remain unignored for CI tests",
        )

    def test_motor_cortex_multi_channel_band_tracker_and_custom_plugin(self) -> None:
        self.assertEqual(MOTOR_CORTEX_INDICES, (1, 2, 3))
        self.assertEqual([UNICORN_CHANNEL_NAMES[i] for i in MOTOR_CORTEX_INDICES], ["C3", "Cz", "C4"])
        self.assertEqual(resolve_channel_index("c3"), 1)
        self.assertEqual(resolve_channel_index("Oz"), 6)

        fs = 250.0
        n = 550
        t = np.arange(n, dtype=np.float64) / fs
        eeg = np.zeros((n, 8), dtype=np.float32)
        # C3 (idx 1): strong 10.5 Hz mu oscillation; C4 (idx 3): strong 20 Hz beta oscillation
        eeg[:, 1] = (14.0 * np.sin(2.0 * np.pi * 10.5 * t)).astype(np.float32)
        eeg[:, 2] = (3.0 * np.sin(2.0 * np.pi * 10.5 * t)).astype(np.float32)
        eeg[:, 3] = (12.0 * np.sin(2.0 * np.pi * 20.0 * t)).astype(np.float32)

        tel = np.ones((n, 9), dtype=np.float32)
        tel[:, 7] = np.arange(n, dtype=np.float32)

        tracker = MultiChannelBandTracker(
            channels=("C3", "Cz", "C4"),
            bands={"mu": (8.0, 13.0), "beta": (13.0, 30.0)},
            sampling_rate=fs,
            win_samples=500,
            hop_samples=25,
        )
        ests = tracker.push_frame(eeg, tel, arrival_mono_s=10.0, recorded_start_sample_index=100)
        self.assertEqual(len(ests), 3)  # at sample 499, 524, 549
        last = ests[-1]
        self.assertEqual(last.recorded_sample_index, 100 + 549)
        self.assertGreater(last.channel_powers["C3"]["mu"], 80.0)
        self.assertLess(last.channel_powers["C3"]["beta"], 1.0)
        self.assertGreater(last.channel_powers["C4"]["beta"], 60.0)
        self.assertLess(last.channel_powers["C4"]["mu"], 1.0)
        self.assertAlmostEqual(
            band_power_uv2(eeg[:500, 1], fs, fmin_hz=8.0, fmax_hz=13.0),
            ests[0].channel_powers["C3"]["mu"],
            places=5,
        )

        # Verify lazy re-export via eeg_plugin_sdk + live drop-in custom plugin mount
        self.assertIs(eeg_plugin_sdk.MultiChannelBandTracker, MultiChannelBandTracker)
        self.assertIs(eeg_plugin_sdk.evaluate_channel_quality, evaluate_channel_quality)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            custom_py = td_path / "motor_band_plugin.py"
            custom_py.write_text(
                """from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget
from eeg_plugin_sdk import BaseViewerPlugin, MultiChannelBandTracker, PluginContext

PLUGIN_MANIFEST = {
    "id": "motor_band_sensor",
    "name": "Motor Band Sensor",
    "segment_label": "Motor",
    "order": 45,
}

class MotorBandPlugin(BaseViewerPlugin):
    def create_widget(self, ctx: PluginContext) -> QWidget:
        w = QWidget()
        self.lbl = QLabel("ready", w)
        QVBoxLayout(w).addWidget(self.lbl)
        return w

    def on_mount(self, ctx: PluginContext) -> None:
        self.tracker = MultiChannelBandTracker(channels=("C3", "C4"), bands={"mu": (8.0, 13.0)})
        self.raw_sub = self.subscribe_raw_stream()

def create_plugin(**_kwargs):
    return MotorBandPlugin()
""",
                encoding="utf-8",
            )
            prefs = QSettings(str(td_path / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                win = QMainWindow()
                sink = DisplaySink(6.0)
                viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), sink)
                viewer.timer.stop()
                plugin = viewer.plugin_host.load_plugin_file(custom_py, activate=True)
                self.assertEqual(plugin.plugin_id, "motor_band_sensor")
                sink.step({"eeg": eeg[:500], "telemetry": tel[:500]})
                for f_eeg, f_tel, arr_s, r_idx in plugin.raw_sub.drain():
                    plugin.tracker.push_frame(f_eeg, f_tel, arr_s, r_idx)
                self.assertEqual(plugin.tracker.estimate_count, 1)
                viewer.plugin_host.unmount_all()
                win.close()

    def test_node_calibrator_channel_quality_evaluator(self) -> None:
        fs = 250.0
        n = 500
        t = np.arange(n, dtype=np.float64) / fs
        eeg = np.zeros((n, 8), dtype=np.float64)
        # Ch 0 (Fz): clean 10 Hz physiological EEG (~15 µV amplitude) -> "good"
        eeg[:, 0] = 15.0 * np.sin(2.0 * np.pi * 10.0 * t)
        # Ch 1 (C3): dominated by 60 Hz mains hum -> "bad"
        eeg[:, 1] = 60.0 * np.sin(2.0 * np.pi * 60.0 * t) + 1.0 * np.sin(2.0 * np.pi * 10.0 * t)
        # Ch 2 (Cz): DC railed at +750 mV -> "bad"
        eeg[:, 2] = 750_000.0 + 5.0 * np.sin(2.0 * np.pi * 10.0 * t)
        # Ch 3 (C4): flatline -> "bad"
        eeg[:, 3] = 0.0
        # Ch 4..7: clean 12 µV alpha -> "good"
        for ch in range(4, 8):
            eeg[:, ch] = 12.0 * np.sin(2.0 * np.pi * (9.0 + ch * 0.5) * t)

        tel = np.ones((n, 9), dtype=np.float64)
        metrics = evaluate_channel_quality(eeg, tel, sampling_rate=fs, line_hz=60.0)
        self.assertEqual(len(metrics), 8)
        self.assertEqual(metrics[0].channel_name, "Fz")
        self.assertEqual(metrics[0].status, "good")
        self.assertFalse(metrics[0].railed)

        self.assertEqual(metrics[1].channel_name, "C3")
        self.assertGreater(metrics[1].line_noise_ratio, 0.85)
        self.assertEqual(metrics[1].status, "bad")

        self.assertTrue(metrics[2].railed)
        self.assertEqual(metrics[2].status, "bad")

        self.assertTrue(metrics[3].railed)
        self.assertEqual(metrics[3].status, "bad")
        for ch in range(4, 8):
            self.assertEqual(metrics[ch].status, "good")

    def test_documentation_embedded_screenshots_exist_and_are_valid_pngs(self) -> None:
        md_img_pattern = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
        html_img_pattern = re.compile(r'<img[^>]+src="([^"]+)"')
        docs = ("README.md", "docs/USER_GUIDE.md", "docs/PLUGIN_ARCHITECTURE.md", "docs/CUSTOM_PLUGINS.md")
        for doc_name in docs:
            doc_path = REPO_ROOT / doc_name
            content = doc_path.read_text(encoding="utf-8")
            refs = [*md_img_pattern.findall(content), *html_img_pattern.findall(content)]
            self.assertGreater(len(refs), 0, f"{doc_name} should embed at least one screenshot")
            for rel_ref in refs:
                if rel_ref.startswith(("http://", "https://")):
                    continue
                img_path = (doc_path.parent / rel_ref).resolve()
                self.assertTrue(
                    img_path.is_file(),
                    f"Broken screenshot reference {rel_ref!r} in {doc_name}",
                )
                header = img_path.read_bytes()[:8]
                self.assertEqual(
                    header,
                    b"\x89PNG\r\n\x1a\n",
                    f"Screenshot {rel_ref!r} in {doc_name} is not a valid PNG",
                )
                self.assertGreater(img_path.stat().st_size, 4096)

    def test_release_ref_metadata_and_exact_asset_contract(self) -> None:
        from scripts.check_release_version import project_version, validate_assets, validate_release_ref
        from plugins.doodle_jump.plugin import PLUGIN_MANIFEST
        from nf_doodle_plugin import PLUGIN_MANIFEST as facade_manifest
        from eeg_updates import BUNDLED_RELEASE_NOTES

        version = project_version()
        tag = "v" + version
        validate_release_ref("refs/tags/" + tag, tag, version)
        validate_release_ref("refs/heads/candidate", "candidate", version)
        for ref, name, canonical in (
            ("refs/tags/v0.0.0", "v0.0.0", version),
            ("refs/tags/v0.0.0", tag, version),
            ("refs/heads/candidate", "candidate", "bad version"),
        ):
            with self.subTest(ref=ref, name=name), self.assertRaises(ValueError):
                validate_release_ref(ref, name, canonical)

        plugin = json.loads((REPO_ROOT / "plugins/doodle_jump/plugin.json").read_text(encoding="utf-8"))
        for manifest in (PLUGIN_MANIFEST, facade_manifest):
            self.assertEqual(manifest["version"], plugin["version"])
            self.assertEqual(manifest["description"], plugin["description"])
        self.assertIn(version, BUNDLED_RELEASE_NOTES)
        with (REPO_ROOT / "gtec-Unicorn-Studio.app/Contents/Info.plist").open("rb") as stream:
            plist = plistlib.load(stream)
        self.assertEqual(plist["CFBundleShortVersionString"], version)
        self.assertEqual(plist["CFBundleVersion"], version)
        resource = (REPO_ROOT / "packaging/unicorn_studio.rc").read_text(encoding="utf-8")
        native = version.replace(".", ",") + ",0"
        for key in ("FILEVERSION", "PRODUCTVERSION"):
            self.assertRegex(resource, r"(?m)^" + key + r"\s+" + native + r"$")
        self.assertRegex(resource, r'VALUE "FileVersion",\s+"' + re.escape(version) + r'\.0"')
        self.assertRegex(resource, r'VALUE "ProductVersion",\s+"' + re.escape(version) + r'"')

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for suffix in ("macos-arm64.dmg", "windows-x64.zip", "windows-x64-setup.exe"):
                name = f"gtec-unicorn-studio-{version}-{suffix}"
                (directory / name).touch()
                (directory / (name + ".sha256")).write_text(
                    "a" * 64 + "  " + name + "\n", encoding="ascii", newline="\n"
                )
            validate_assets(directory, version)
            crlf_target = f"gtec-unicorn-studio-{version}-windows-x64.zip"
            crlf_sidecar = directory / (crlf_target + ".sha256")
            crlf_sidecar.write_bytes(("a" * 64 + "  " + crlf_target + "\r\n").encode("ascii"))
            with self.assertRaises(ValueError):
                validate_assets(directory, version)
            crlf_sidecar.write_bytes(("a" * 64 + "  " + crlf_target + "\n").encode("ascii"))
            validate_assets(directory, version)
            with self.assertRaises(ValueError):
                validate_assets(directory, "0.0.0")
            extra = directory / "extra.bin"
            extra.touch()
            with self.assertRaises(ValueError):
                validate_assets(directory, version)
            extra.unlink()
            sidecar = next(directory.glob("*.sha256"))
            sidecar.write_text("a" * 64 + "  wrong.zip\n", encoding="ascii", newline="\n")
            with self.assertRaises(ValueError):
                validate_assets(directory, version)
            sidecar.unlink()
            with self.assertRaises(ValueError):
                validate_assets(directory, version)

    def test_windows_and_macos_packaging_pipeline_and_gncl_guardrails(self) -> None:
        def _load_mod(name: str, path: Path):
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        make_icons = _load_mod("packaging_make_icons", REPO_ROOT / "packaging" / "make_icons.py")
        build_win = _load_mod("packaging_build_windows", REPO_ROOT / "packaging" / "build_windows.py")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ico = make_icons.build_ico(REPO_ROOT / "assets" / "logo.png", td_path / "UnicornStudio.ico")
            self.assertTrue(ico.is_file())
            self.assertEqual(ico.read_bytes()[:4], b"\x00\x00\x01\x00")

            stage = build_win.stage_payload(td_path / "gtec-Unicorn-Studio", exe_path=None)
            self.assertTrue((stage / "view_eeg.py").is_file())
            self.assertTrue((stage / "src" / "eeg_stream.py").is_file())
            self.assertTrue((stage / "gtec-Unicorn-Studio.bat").is_file())
            self.assertTrue((stage / "scripts" / "setup_windows.ps1").is_file())
            self.assertTrue((stage / "docs" / "THIRD_PARTY_NOTICES.md").is_file())

            zip_path = build_win.create_portable_zip(stage, td_path / "gtec-unicorn-studio-test-windows-x64.zip")
            sidecar = zip_path.with_name(zip_path.name + ".sha256")
            self.assertTrue(zip_path.is_file() and sidecar.is_file())
            self.assertEqual(
                sidecar.read_bytes(),
                f"{build_win.sha256_file(zip_path)}  {zip_path.name}\n".encode("ascii"),
            )
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("gtec-Unicorn-Studio/view_eeg.py", names)
                self.assertIn("gtec-Unicorn-Studio/assets/logo.png", names)
                self.assertFalse(any("gtec_unicorn" in n.lower() or "gpype" in n.lower() for n in names))

            # Verify GNCL non-redistribution guardrail rejects vendor binaries & PyPI wheels
            for bad_vendor in ("gtec_unicorn.dll", "gtec-unicorn-2.0.0.tar.gz"):
                bad_v_path = stage / bad_vendor
                bad_v_path.write_bytes(b"MZ")
                with self.assertRaises(RuntimeError):
                    build_win.assert_gncl_clean_payload(stage)
                bad_v_path.unlink()

    def test_strict_allowlist_staging_excludes_sentinels_on_windows_and_macos(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "packaging_build_windows_audit", REPO_ROOT / "packaging" / "build_windows.py"
        )
        assert spec is not None and spec.loader is not None
        build_win = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_win)

        sentinels = (
            "private.gteg",
            "private.mp4",
            "private.mov",
            "AGENT_SYNC.md",
            "unicorn-lsl.zip",
            "unlisted_scratch.py",
            "runs/secret.gteg",
            "plugins/unlisted_plugin.py",
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_repo = td_path / "fake_repo"
            fake_repo.mkdir()

            required_rel_files = {
                *build_win.ALLOWLISTED_PYTHON_MODULES,
                *build_win.SHIPPED_COMMON_TOP_FILES,
                "gtec-Unicorn-Studio.bat",
                "gtec-Unicorn-Studio.command",
                "packaging/WINDOWS-README.txt",
                *build_win.ALLOWLISTED_WINDOWS_NESTED_FILES,
                *build_win.ALLOWLISTED_MACOS_NESTED_FILES,
            }
            for rel in sorted(required_rel_files):
                dst = fake_repo / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / rel, dst)

            if sys.platform == "darwin" and (REPO_ROOT / "gtec-Unicorn-Studio.app").is_dir():
                shutil.copytree(REPO_ROOT / "gtec-Unicorn-Studio.app", fake_repo / "gtec-Unicorn-Studio.app")

            # Seed synthetic private/scratch sentinels into the source tree
            for sentinel in sentinels:
                s_path = fake_repo / sentinel
                s_path.parent.mkdir(parents=True, exist_ok=True)
                s_path.write_bytes(b"SENTINEL")

            # 1. Windows stage_payload must exclude every sentinel and pass strict audit
            win_stage = build_win.stage_payload(td_path / "win_stage", exe_path=None, repo_root=fake_repo)
            for sentinel in sentinels:
                self.assertFalse(
                    (win_stage / sentinel).exists(),
                    f"Windows stage_payload leaked sentinel {sentinel}",
                )
            build_win.assert_clean_staged_payload(win_stage, target="windows")

            # Injecting any sentinel or unknown root file must fail assert_clean_staged_payload
            for bad_name in ("private.gteg", "private.mp4", "private.mov", "AGENT_SYNC.md", "unicorn-lsl.zip", "unlisted_scratch.py"):
                bad_path = win_stage / bad_name
                bad_path.write_bytes(b"BAD")
                with self.assertRaises(RuntimeError, msg=f"Expected audit to reject {bad_name}"):
                    build_win.assert_clean_staged_payload(win_stage, target="windows")
                bad_path.unlink()

            # Broken symlinks inside allowlisted subdirectories must also fail assert_clean_staged_payload
            broken_link = win_stage / "assets" / "broken_symlink"
            try:
                broken_link.symlink_to("/nonexistent_unicorn_audit_target")
            except OSError:
                pass
            else:
                try:
                    with self.assertRaises(RuntimeError, msg="Expected audit to reject broken symlink"):
                        build_win.assert_clean_staged_payload(win_stage, target="windows")
                finally:
                    broken_link.unlink()

            # 2. macOS DMG staging helper must also exclude every sentinel and pass strict audit
            if sys.platform == "darwin" and (fake_repo / "gtec-Unicorn-Studio.app" / "Contents" / "MacOS" / "UnicornStudio").is_file():
                mac_stage = td_path / "mac_stage"
                proc = subprocess.run(
                    [
                        "zsh",
                        str(REPO_ROOT / "packaging" / "build_macos_dmg.sh"),
                        "--stage-only",
                        str(mac_stage),
                        "--source-root",
                        str(fake_repo),
                        "--skip-app-build",
                    ],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"macOS DMG staging failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                app = mac_stage / "gtec-Unicorn-Studio.app"
                self.assertEqual(list(mac_stage.iterdir()), [app])
                payload = app / "Contents" / "Resources" / "runtime"
                for sentinel in sentinels:
                    self.assertFalse(
                        (payload / sentinel).exists(),
                        f"macOS DMG staging leaked sentinel {sentinel}",
                    )
                self.assertTrue((payload / "view_eeg.py").is_file())
                self.assertTrue((payload / "scripts/setup_macos.command").is_file())
                self.assertTrue((payload / "plugins/doodle_jump/plugin.json").is_file())
                self.assertTrue((app / "Contents/MacOS/UnicornStudio").is_file())
                build_win.assert_clean_staged_payload(mac_stage, target="macos")

                for bad_mac in (payload / "private.gteg", mac_stage / "view_eeg.py"):
                    with self.subTest(bad_mac=bad_mac):
                        bad_mac.write_bytes(b"BAD")
                        with self.assertRaises(RuntimeError):
                            build_win.assert_clean_staged_payload(mac_stage, target="macos")
                        bad_mac.unlink()

    def test_windows_installer_non_destructive_nsis_failure_and_python310_version(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "packaging_build_windows_nsis", REPO_ROOT / "packaging" / "build_windows.py"
        )
        assert spec is not None and spec.loader is not None
        build_win = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_win)

        # 1. Non-destructive NSIS uninstall: NEVER RMDir /r "$INSTDIR", delete all managed files
        nsi_text = (REPO_ROOT / "packaging" / "windows-installer.nsi").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r'(?im)^\s*RMDir\s+/r\s+"?\$INSTDIR"?\s*$', nsi_text),
            "NSIS uninstaller must NEVER run recursive RMDir /r \"$INSTDIR\"",
        )
        self.assertRegex(nsi_text, r'(?im)^\s*RMDir\s+"\$INSTDIR"\s*$')
        for managed_dir in ("src", "docs", "assets", "scripts", ".venv", "__pycache__"):
            self.assertIn(f'RMDir /r "$INSTDIR\\{managed_dir}"', nsi_text)
        self.assertIn('RMDir "$INSTDIR\\plugins"', nsi_text)
        for rel in (*build_win.ALLOWLISTED_ROOT_PYTHON_MODULES, *build_win.SHIPPED_TOP_FILES, "READ-ME.txt"):
            self.assertIn(
                f'Delete "$INSTDIR\\{rel}"',
                nsi_text,
                f"NSIS uninstaller missing explicit Delete for managed file {rel}",
            )

        for rel in build_win.ALLOWLISTED_COMMON_NESTED_FILES:
            if rel.startswith("plugins/"):
                managed_plugin = rel.replace("/", "\\")
                self.assertIn(f'Delete "$INSTDIR\\{managed_plugin}"', nsi_text)

        # 2. Missing NSIS fails non-zero unless --skip-installer is passed
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_exe = td_path / "gtec-Unicorn-Studio.exe"
            fake_exe.write_bytes(b"MZ")
            with (
                patch.object(build_win.shutil, "which", return_value=None),
                patch.object(build_win, "compile_windows_launcher", return_value=fake_exe),
                patch.object(Path, "is_file", lambda p: False if "makensis" in str(p).lower() else os.path.isfile(p)),
            ):
                with self.assertRaises(FileNotFoundError):
                    build_win.build_nsis_installer(td_path, td_path / "out-setup.exe", "1.0.0")
                rc_fail = build_win.main(["--out-dir", str(td_path / "out_fail")])
                self.assertNotEqual(rc_fail, 0)
                rc_skip = build_win.main(["--out-dir", str(td_path / "out_skip"), "--skip-installer"])
                self.assertEqual(rc_skip, 0)

        # 3. Python 3.10 tomllib-free version fallback matches standard tomllib
        ver_normal = build_win.project_version(REPO_ROOT)
        with patch.dict(sys.modules, {"tomllib": None}):
            ver_py310 = build_win.project_version(REPO_ROOT)
        self.assertEqual(ver_normal, ver_py310)
        self.assertRegex(ver_py310, r"^\d+\.\d+\.\d+")

    @unittest.skipUnless(sys.platform == "darwin", "Requires native signed macOS staging")
    def test_macos_builder_preserves_unrelated_hdiutil_failure(self) -> None:
        from scripts.check_release_version import project_version

        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            command = directory / "hdiutil"
            command.write_text(
                "#!/bin/sh\n"
                "echo \"$1\" >> \"$DMG_TEST_LOG\"\n"
                "echo 'hdiutil: create failed - No space left on device' >&2\n"
                "exit 42\n",
                encoding="utf-8",
            )
            command.chmod(0o755)
            calls = directory / "calls.log"
            env = dict(os.environ, PATH=str(directory) + os.pathsep + os.environ["PATH"], DMG_TEST_LOG=str(calls))
            out = directory / "out"
            out.mkdir()
            prior = out / f"gtec-unicorn-studio-{project_version()}-macos-arm64.dmg"
            prior.write_bytes(b"previous build")
            completed = subprocess.run(
                [str(REPO_ROOT / "packaging/build_macos_dmg.sh"), "--skip-app-build", str(out)],
                env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(completed.returncode, 42, completed.stderr)
            self.assertEqual(calls.read_text().splitlines(), ["create"])
            self.assertEqual(prior.read_bytes(), b"previous build")

    def test_macos_app_deployment_target_arm64_and_minos_14(self) -> None:
        build_app_sh = (REPO_ROOT / "scripts" / "build_macos_app.sh").read_text(encoding="utf-8")
        build_dmg_sh = (REPO_ROOT / "packaging" / "build_macos_dmg.sh").read_text(encoding="utf-8")
        ci_yml = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        for text in (build_app_sh, build_dmg_sh, ci_yml):
            self.assertIn("lipo -archs", text)
            self.assertIn("vtool -show-build", text)
            self.assertIn("14.0", text)
        self.assertIn("-arch", build_app_sh)
        self.assertIn("-mmacosx-version-min=", build_app_sh)

        if sys.platform == "darwin":
            bin_path = REPO_ROOT / "gtec-Unicorn-Studio.app" / "Contents" / "MacOS" / "UnicornStudio"
            self.assertTrue(bin_path.is_file(), f"Expected built macOS launcher binary at {bin_path}")
            archs = subprocess.run(
                ["lipo", "-archs", str(bin_path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            self.assertEqual(archs, "arm64")
            vtool_out = subprocess.run(
                ["vtool", "-show-build", str(bin_path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            m = re.search(r"^\s*minos\s+(\S+)", vtool_out, flags=re.MULTILINE)
            self.assertIsNotNone(m, f"Missing minos in vtool output:\n{vtool_out}")
            assert m is not None
            self.assertEqual(m.group(1), "14.0")

    def test_setup_markers_argument_forwarding_and_readonly_dmg_guard(self) -> None:
        launcher_c = (REPO_ROOT / "packaging" / "launcher_win.c").read_text(encoding="utf-8")
        setup_ps1 = (REPO_ROOT / "scripts" / "setup_windows.ps1").read_text(encoding="utf-8")
        bat = (REPO_ROOT / "gtec-Unicorn-Studio.bat").read_text(encoding="utf-8")
        setup_mac = (REPO_ROOT / "scripts" / "setup_macos.command").read_text(encoding="utf-8")
        cmd_mac = (REPO_ROOT / "gtec-Unicorn-Studio.command").read_text(encoding="utf-8")

        # Windows launcher sets Documents cwd, checks SHA-256 stamp, forwards all CLI args
        self.assertIn("SHGetKnownFolderPath", launcher_c)
        self.assertIn("FOLDERID_Documents", launcher_c)
        self.assertIn("USERPROFILE", launcher_c)
        self.assertIn(".unicorn_setup_complete", launcher_c)
        self.assertIn("-LaunchArgsB64", launcher_c)

        for script_text in (setup_ps1, bat, setup_mac, cmd_mac):
            self.assertIn(".unicorn_setup_complete", script_text)
        for setup_text in (setup_ps1, setup_mac):
            for mod_name in ("PySide6", "pyqtgraph", "numpy", "scipy", "gpype", "gtec_unicorn"):
                self.assertIn(mod_name, setup_text)

        if sys.platform == "darwin":
            with tempfile.TemporaryDirectory() as td:
                ro_root = Path(td) / "gtec-Unicorn Studio"
                (ro_root / "scripts").mkdir(parents=True)
                shutil.copy2(REPO_ROOT / "scripts" / "setup_macos.command", ro_root / "scripts" / "setup_macos.command")
                shutil.copy2(REPO_ROOT / "requirements.txt", ro_root / "requirements.txt")
                os.chmod(ro_root / "scripts" / "setup_macos.command", 0o555)
                os.chmod(ro_root / "scripts", 0o555)
                os.chmod(ro_root, 0o555)
                try:
                    proc = subprocess.run(
                        ["zsh", str(ro_root / "scripts" / "setup_macos.command")],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                finally:
                    os.chmod(ro_root, 0o755)
                    os.chmod(ro_root / "scripts", 0o755)
                    os.chmod(ro_root / "scripts" / "setup_macos.command", 0o755)
                self.assertNotEqual(proc.returncode, 0)
                combined = (proc.stdout + proc.stderr).lower()
                self.assertIn("read-only", combined)
                self.assertIn("writable", combined)

    def test_readonly_entry_points_help_runs_root_and_cli_budget(self) -> None:
        # 1. Practical CLI --window (0.1..300) and --epoch (0.25..60) budget
        for bad_argv in (
            ["--window", "1e308"],
            ["--window", "300.1"],
            ["--window", "0.05"],
            ["--window", "nan"],
            ["--epoch", "60.1"],
            ["--epoch", "0.2"],
            ["--epoch", "inf"],
        ):
            with self.assertRaises(SystemExit) as cm:
                view_eeg.parse_args(bad_argv)
            self.assertEqual(cm.exception.code, 2, f"Expected argparse exit 2 for {bad_argv}")

        ok_low = view_eeg.parse_args(["--window", "0.1", "--epoch", "0.25"])
        self.assertEqual(ok_low.window, 0.1)
        self.assertEqual(ok_low.epoch, 0.25)
        ok_high = view_eeg.parse_args(["--window", "300", "--epoch", "60"])
        self.assertEqual(ok_high.window, 300.0)
        self.assertEqual(ok_high.epoch, 60.0)

        # 2. Read-only package dir: --help works without touching Qt or creating mirrors
        with tempfile.TemporaryDirectory() as td:
            ro_dir = Path(td) / "ro_pkg"
            ro_src = ro_dir / "src"
            ro_src.mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "view_eeg.py", ro_dir / "view_eeg.py")
            for fname in ("unicorn_hardware_check.py", "eeg_recording.py", "gteg_format.py"):
                shutil.copy2(REPO_ROOT / "src" / fname, ro_src / fname)

            env = dict(os.environ)
            env.pop("QT_PLUGIN_PATH", None)
            env["PYTHONDONTWRITEBYTECODE"] = "1"

            if os.name != "nt":
                os.chmod(ro_src, 0o555)
                os.chmod(ro_dir, 0o555)
            try:
                for script in (ro_dir / "view_eeg.py", ro_src / "unicorn_hardware_check.py"):
                    proc = subprocess.run(
                        [sys.executable, str(script), "--help"],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"{script.name} --help failed in read-only dir:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                    )
                    self.assertFalse((ro_dir / "qt_plugins_mirror").exists())

                # Verify importing view_eeg / unicorn_hardware_check does NOT import PySide6 or create mirrors
                probe_code = (
                    "import os, sys\n"
                    f"sys.path.insert(0, {str(ro_dir)!r})\n"
                    "import view_eeg\n"
                    "assert 'PySide6' not in sys.modules, 'view_eeg imported PySide6 at import time'\n"
                    "assert 'gpype' not in sys.modules, 'view_eeg imported gpype at import time'\n"
                    "assert view_eeg._plugin_directory is None, 'view_eeg created Qt mirror at import time'\n"
                    "import unicorn_hardware_check as uhc\n"
                    "assert 'PySide6' not in sys.modules, 'unicorn_hardware_check imported PySide6 at import time'\n"
                    "assert uhc._ACTIVE_QT_PLUGIN_PATH is None, 'unicorn_hardware_check created Qt mirror at import time'\n"
                    "assert not str(uhc.DEFAULT_QT_MIRROR_DIR).startswith(str(uhc.WORKSPACE_DIR))\n"
                )
                probe = subprocess.run(
                    [sys.executable, "-c", probe_code],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    probe.returncode,
                    0,
                    f"Lazy import probe failed:\nSTDOUT:\n{probe.stdout}\nSTDERR:\n{probe.stderr}",
                )

                # 3. unicorn_hardware_check --runs-root defaults to user Documents under read-only or site-packages
                import unicorn_hardware_check as uhc

                expected_user_runs = Path.home() / "Documents" / "gtec-Unicorn Studio" / "runs"
                bundle = Path(td) / "My EEG Studio.app" / "Contents" / "Resources" / "runtime"
                bundle.mkdir(parents=True)
                self.assertEqual(uhc._resolve_default_runs_root(bundle), expected_user_runs)
                if os.name != "nt":
                    self.assertEqual(uhc._resolve_default_runs_root(ro_dir), expected_user_runs)
                fake_site = Path(td) / "lib" / "python3.12" / "site-packages"
                fake_site.mkdir(parents=True)
                self.assertEqual(uhc._resolve_default_runs_root(fake_site), expected_user_runs)
                explicit = uhc.parse_args(["--runs-root", str(Path(td) / "custom_runs")])
                self.assertEqual(explicit.runs_root, Path(td) / "custom_runs")
            finally:
                if os.name != "nt":
                    os.chmod(ro_dir, 0o755)
                    os.chmod(ro_src, 0o755)

    def test_windows_smoke_workflows_wait_synchronously_and_readme_shortcuts_consistent(self) -> None:
        for wf_rel in (".github/workflows/ci.yml", ".github/workflows/release.yml"):
            active_lines = [
                line
                for line in (REPO_ROOT / wf_rel).read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith("#")
            ]
            active_text = "\n".join(active_lines)
            self.assertNotIn(
                '& (Join-Path $extractedDir "gtec-Unicorn-Studio.exe") --help',
                active_text,
                f"{wf_rel} must not launch /SUBSYSTEM:WINDOWS launcher asynchronously via &",
            )
            self.assertRegex(
                active_text,
                r'(?m)^\s*\$proc\s*=\s*Start-Process\b[^\n]*gtec-Unicorn-Studio\.exe[^\n]*-PassThru\b[^\n]*-Wait\b',
                f"{wf_rel} missing active synchronous Start-Process -PassThru -Wait Windows smoke step",
            )
            self.assertRegex(
                active_text,
                r'(?m)^\s*if\s*\(\$proc\.ExitCode\s+-ne\s+0\)',
                f"{wf_rel} missing active ExitCode check on Windows smoke step",
            )

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        user_guide = (REPO_ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
        for doc_text in (readme, user_guide):
            self.assertNotIn("(`Ctrl+3`)", doc_text)
            self.assertNotIn("(`Ctrl+4`)", doc_text)
            self.assertNotIn("Alpha Calm Trainer", doc_text)
            self.assertNotIn("Alpha Ring Runner", doc_text)
        self.assertIn("`⌘3`", readme)
        self.assertIn("Doodle Jump Neurofeedback (`⌘3`)", user_guide)

    def test_importing_gteg_while_viewer_paused_syncs_mounted_doodle_play_state(self) -> None:
        fixture = REPO_ROOT / "fixtures" / "sample_replay_check.gteg"
        self.assertTrue(fixture.is_file())
        with tempfile.TemporaryDirectory() as td:
            prefs = QSettings(str(Path(td) / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                win = QMainWindow()
                sink = DisplaySink(6.0, sample_rate=250, notch="off")
                viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), sink)
                viewer.timer.stop()
                try:
                    plugin = viewer.plugin_host.open_plugin("doodle_jump")
                    ws = plugin.workspace
                    ws._tick_timer.stop()
                    aux = np.ones((20, 9), dtype=np.float64)
                    aux[:, 7] = np.arange(1, 21)
                    sink.step({"eeg": np.ones((20, 8), dtype=np.float32), "telemetry": aux})
                    viewer.refresh(force=True)

                    # Pause the viewer BEFORE importing a .gteg recording
                    viewer.freeze.setChecked(True)
                    self.app.processEvents()
                    self.assertTrue(viewer.freeze.isChecked())

                    pause_events: list[bool] = []
                    viewer.gteg_importer.replayPauseChanged.connect(lambda p: pause_events.append(bool(p)))

                    self.assertTrue(viewer.gteg_importer.import_file(fixture))
                    viewer.gteg_importer.timer.stop()
                    self.app.processEvents()

                    self.assertFalse(viewer.freeze.isChecked())
                    self.assertEqual(pause_events[-1], False)
                    self.assertTrue(ws.replay_mode)
                    self.assertTrue(ws._host_replay.bound)
                    self.assertTrue(ws._replay_playing)
                    self.assertEqual(ws.replay_play_btn.text(), "Pause")

                    # Clicking Doodle's Pause/Play button must toggle BOTH host and Doodle (never no-op).
                    ws.replay_play_btn.click()
                    self.app.processEvents()
                    self.assertTrue(viewer.freeze.isChecked())
                    self.assertFalse(ws._replay_playing)
                    self.assertEqual(ws.replay_play_btn.text(), "Play")

                    ws.replay_play_btn.click()
                    self.app.processEvents()
                    self.assertFalse(viewer.freeze.isChecked())
                    self.assertTrue(ws._replay_playing)
                    self.assertEqual(ws.replay_play_btn.text(), "Pause")

                    viewer.gteg_importer.stop_replay()
                finally:
                    viewer.plugin_host.unmount_all()
                    win.close()
                    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_legacy_qsettings_migration_nsis_inplace_upgrade_and_doodle_cli_branding(self) -> None:
        import contextlib
        import io

        import eeg_window
        import nf_doodle_plugin

        # 1. One-time QSettings migration copies legacy preferences only when primary is empty
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            legacy_ini = QSettings(str(td_path / "legacy.ini"), QSettings.Format.IniFormat)
            primary_ini = QSettings(str(td_path / "primary.ini"), QSettings.Format.IniFormat)
            legacy_ini.setValue("appearance/mode", "dark")
            legacy_ini.setValue("spectrogram/colormap", "parula")
            legacy_ini.sync()

            self.assertTrue(eeg_window._migrate_legacy_preferences(primary_ini, legacy_ini))
            self.assertEqual(primary_ini.value("appearance/mode"), "dark")
            self.assertEqual(primary_ini.value("spectrogram/colormap"), "parula")

            # Subsequent launches never overwrite user changes in primary settings
            primary_ini.setValue("appearance/mode", "light")
            self.assertFalse(eeg_window._migrate_legacy_preferences(primary_ini, legacy_ini))
            self.assertEqual(primary_ini.value("appearance/mode"), "light")
            primary_ini.sync()
            legacy_ini.sync()
            del primary_ini, legacy_ini

        # 2. Windows NSIS installer defaults to legacy InstallLocation on v1.0.x upgrade & smoke checks cleanup
        nsi_text = (REPO_ROOT / "packaging" / "windows-installer.nsi").read_text(encoding="utf-8")
        self.assertIn('ReadRegStr $0 HKCU "${LEGACY_UNINSTALL_KEY}" "InstallLocation"', nsi_text)
        self.assertIn("StrCpy $INSTDIR $0", nsi_text)
        smoke_ps1 = (REPO_ROOT / "scripts" / "smoke_windows_installer.ps1").read_text(encoding="utf-8")
        self.assertIn('Unicorn-Viewer.exe', smoke_ps1)
        self.assertIn('Unicorn-Viewer.bat', smoke_ps1)
        self.assertIn('gtec-Unicorn-Studio.exe', smoke_ps1)

        # 3. Standalone Doodle CLI (`gtec-unicorn-doodle --help`) uses gtec-Unicorn Studio branding
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf):
            with self.assertRaises(SystemExit) as cm:
                nf_doodle_plugin.parse_args(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("gtec-Unicorn Studio", help_buf.getvalue())
        self.assertNotIn("EEG Viewer", help_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
