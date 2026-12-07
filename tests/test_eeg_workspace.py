"""Offscreen integration checks for the electrode map, signal paths and settings."""

import io
import os
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

# The entry point sets up Qt's macOS plugin directory before PySide6 is loaded.
import view_eeg
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QRect, QSettings, QTimer, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMainWindow, QWidget
from shiboken6 import isValid

from eeg_canvas import WaveformCanvas, _scale_step
from eeg_motion import MotionInspector, _format_signed_component
from eeg_plugin_host import DOODLE_MENU_TITLE, DOODLE_SHORTCUT, LOAD_PLUGIN_SHORTCUT, PluginHost
from eeg_stream import DisplaySink
from eeg_toolbar import use_content_window_title
import eeg_window
from eeg_window import BATTERY_HOLD_SECONDS, BatteryIcon, POSTERIOR_CHANNELS, ViewerWindow
import eeg_workspace_widgets
from eeg_workspace_widgets import available_screen_geometry
from gteg_format import write_gteg


class FinderLaunchTest(unittest.TestCase):
    def test_restart_uses_the_launcher_in_a_relocated_release_app(self):
        with TemporaryDirectory(prefix="Unicorn release ") as tmp:
            contents = Path(tmp).resolve() / "My EEG Studio.app" / "Contents"
            runtime = contents / "Resources" / "runtime"
            runtime.mkdir(parents=True)
            launcher = contents / "MacOS" / "UnicornStudio"
            launcher.parent.mkdir()
            launcher.touch()
            argv = [str(runtime / "view_eeg.py"), "--simulate"]
            with patch.object(view_eeg, "__file__", argv[0]), \
                 patch.dict(sys._xoptions, unicorn_studio_bundle=str(launcher)), \
                 patch.object(os, "execv", side_effect=SystemExit) as execute, \
                 self.assertRaises(SystemExit):
                view_eeg.restart_viewer(argv)
            execute.assert_called_once_with(launcher, [str(launcher), "--simulate"])

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("cc") and
                         importlib.util.find_spec("Foundation"), "Requires macOS, cc and PyObjC")
    def test_finder_bundle_and_venv_survive_a_relaunch(self):
        source = Path(view_eeg.__file__).resolve().parent
        with TemporaryDirectory(prefix="Unicorn app ") as tmp:
            project = Path(tmp)
            contents = project / "gtec-Unicorn-Studio.app" / "Contents"
            launcher = contents / "MacOS" / "UnicornStudio"
            launcher.parent.mkdir(parents=True)
            original = source / "gtec-Unicorn-Studio.app" / "Contents"
            shutil.copyfile(original / "Info.plist", contents / "Info.plist")
            subprocess.run(["cc", "-Os", original / "Resources" / "launcher.c", "-o", launcher],
                           check=True, capture_output=True)
            (project / ".venv").symlink_to(sys.prefix, target_is_directory=True)
            shutil.copyfile(source / "view_eeg.py", project / "viewer_entry.py")
            # The fixture exercises the shipped relaunch path without opening a headset.
            (project / "view_eeg.py").write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "from Foundation import NSBundle\n"
                "from PySide6 import QtCore\n"
                "from viewer_entry import restart_viewer\n"
                "with open('runs.jsonl', 'a') as fp:\n"
                "    print(json.dumps([str(NSBundle.mainBundle().bundleIdentifier()), "
                "Path(sys.prefix).samefile('.venv'), sys.argv[1:]]), file=fp)\n"
                "if sys.argv[1:] != ['--simulate']:\n"
                "    restart_viewer([sys.argv[0], '--simulate'])\n", encoding="utf8")
            subprocess.run([launcher, "--window", "6"], check=True, capture_output=True, timeout=20)
            runs = (project / "runs.jsonl").read_text().splitlines()
            ident = "kr.ac.snu.binel.gtec-unicorn-studio"
            self.assertEqual([json.loads(line) for line in runs], [
                [ident, True, ["--window", "6"]], [ident, True, ["--simulate"]],
            ])


class WorkspaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with patch.object(sys, "argv", [
            "view_eeg.py", "--simulate", "--notch", "off", "--amplitude", "0.001",
        ]):
            args = view_eeg.parse_args()
        self.buffer = DisplaySink(60, notch=args.notch)
        self.window = QMainWindow()
        self.addCleanup(self.close_window)
        self.viewer = ViewerWindow(self.window, args, self.buffer)
        self.viewer.timer.stop()
        self.window.show()
        self.app.processEvents()

    def close_window(self):
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_window_identity_and_status_stay_clear_of_the_native_traffic_lights(self):
        self.viewer.montage.buttons[2].click()
        detail = self.viewer.details[2]
        windows = (self.window, detail)
        handles = {int(window.winId()): Mock() for window in windows}
        appkit = Mock(NSWindowTitleHidden=1)
        objc = Mock()
        objc.objc_object.side_effect = lambda c_void_p: handles[c_void_p]
        with patch("eeg_toolbar.QApplication") as platform, patch.dict(
                sys.modules, AppKit=appkit, objc=objc):
            platform.platformName.return_value = "cocoa"
            for window in windows:
                view = handles[int(window.winId())]
                native = view.window.return_value
                native.titleVisibility.return_value = 0
                use_content_window_title(window)
                native.setTitleVisibility_.assert_called_with(appkit.NSWindowTitleHidden)
                native.setTitle_.assert_not_called()
                native.standardWindowButton_.assert_not_called()
                native.setStyleMask_.assert_not_called()
                window.hide()
                window.show()
                self.app.processEvents()
                self.assertGreaterEqual(native.setTitleVisibility_.call_count, 2)

        # The window menu can continue to name the electrode as telemetry changes.
        self.viewer.refresh()
        self.assertIn("Waiting", detail.channel_number.text())
        for width in (545, 650, 880, 1130):
            detail.resize(width, 635)
            self.app.processEvents()
            for state in ("Online", "Disconnected", "Simulation · Display paused"):
                detail.set_stream_context(state)
                self.app.processEvents()
                label = detail.channel_number
                self.assertIn(state, label.text())
                self.assertTrue(label.isVisible())
                self.assertGreaterEqual(label.width(), label.fontMetrics().horizontalAdvance(label.text()))
                self.assertEqual(detail.windowTitle(), "Cz · Electrode inspector")
                self.assertEqual(self.window.windowTitle(), "gtec-Unicorn Studio")

    def test_montage_opens_independent_electrodes(self):
        viewer = self.viewer
        buttons = viewer.montage.buttons
        self.assertIs(viewer.pages.currentWidget(), viewer.montage)
        self.assertEqual([b.text() for b in buttons],
                         ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"])
        self.assertFalse(viewer.details)
        self.assertFalse(any(b.isChecked() for b in buttons))

        def click(index):
            QTest.mouseClick(buttons[index], Qt.MouseButton.LeftButton)

        buttons[0].setFocus()
        QTest.keyClick(buttons[0], Qt.Key.Key_Space)
        first = viewer.details[0]
        self.assertFalse(viewer.freeze.isChecked())
        self.assertAlmostEqual(viewer.scale.value(), 0.01)
        for index in (1, 6, 7):
            with self.subTest(electrode=buttons[index].text()):
                click(index)
                detail = viewer.details[index]
                self.assertIs(viewer.details[0], first)
                self.assertEqual(set(viewer.details), {0, index})
                self.assertTrue(first.isVisible() and detail.isVisible())
                self.assertTrue(buttons[0].isChecked() and buttons[index].isChecked())
                self.assertTrue(detail.isWindow())
                self.assertEqual(detail.windowModality(), Qt.WindowModality.NonModal)
                expected = buttons[index].color
                self.assertEqual(viewer.canvas._colors[index], expected)
                for curve in (detail.trace_curve, detail.psd_curve):
                    self.assertEqual(curve.opts["pen"].color(), expected)
                click(index)
                self.assertFalse(buttons[index].isChecked())
                self.assertEqual(set(viewer.details), {0})

                click(index)
                viewer.details[index].close()
                self.assertFalse(buttons[index].isChecked())
                self.assertEqual(set(viewer.details), {0})
        self.window.close()
        self.assertFalse(viewer.details)
        self.assertFalse(any(b.isChecked() for b in buttons))

    def test_settings_route_unmodified_traces_and_notched_spectra(self):
        viewer = self.viewer
        self.assertEqual(viewer.fs, 250)
        self.assertEqual(viewer.canvas.sample_rate, 250)
        samples = np.arange(8 * 250)
        seconds = samples / 250
        tones = 5 * np.sin(2 * np.pi * 10 * seconds) + 20 * np.sin(2 * np.pi * 60 * seconds)
        raw = (tones[:, None] + np.arange(8) * 10).astype(np.float32)
        telemetry = np.zeros((len(samples), 9))
        telemetry[:, 7] = samples
        telemetry[:, 8] = 1
        self.buffer.step({"eeg": raw, "telemetry": telemetry})
        viewer.montage.buttons[6].click()
        detail = viewer.details[6]
        self.assertEqual(detail.rate, 250)
        viewer.raw_button.click()
        self.assertIs(viewer.pages.currentWidget(), viewer.canvas)
        np.testing.assert_array_equal(viewer.canvas._samples, raw[-round(viewer.seconds * 250):])

        def change_settings(span, epoch, notch):
            viewer.settings_button.click()
            dialog = viewer.settings_dialog
            dialog.span.setValue(span)
            dialog.epoch.setValue(epoch)
            dialog.notch.setCurrentIndex(dialog.notch.findData(notch))
            box = dialog.findChild(QDialogButtonBox)
            box.button(QDialogButtonBox.StandardButton.Ok).click()
            self.assertIsNone(viewer.settings_dialog)

        def check_curves(span, epoch):
            time, values = detail.trace_curve.getData()
            np.testing.assert_allclose(time, (np.arange(len(values)) - len(values) + 1) / 250)
            count = round(span * 250)
            np.testing.assert_array_equal(values, raw[-count:, 6])
            np.testing.assert_array_equal(viewer.canvas._samples, raw[-count:])
            freq, power = detail.psd_curve.getData()
            np.testing.assert_allclose(freq, np.fft.rfftfreq(round(epoch * 250), 1 / 250))
            return power[np.argmin(abs(freq - 60))] / power[np.argmin(abs(freq - 10))]

        change_settings(3, 1, "off")
        unfiltered = check_curves(3, 1)
        self.assertAlmostEqual(unfiltered, (20 / 5) ** 2, places=4)
        change_settings(0.5, 4, "60")
        self.assertLess(check_curves(0.5, 4), 0.01 * unfiltered)
        change_settings(0.5, 4, "off")
        self.assertAlmostEqual(check_curves(0.5, 4), unfiltered, places=4)
        viewer.raw_button.click()
        self.assertIs(viewer.pages.currentWidget(), viewer.montage)
        self.assertTrue(viewer.montage.buttons[6].isChecked())

    def test_view_segment_plugin_pages_and_replay_status_badge(self):
        viewer = self.viewer
        b_map, b_traces, b_posterior = viewer.view_segment_buttons
        self.assertEqual(viewer.view_segment.objectName(), "viewSegment")
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (True, False, False),
        )
        self.assertEqual(viewer.raw_button.text(), "Whole raw trace")

        # Click Traces segment -> all 8 channels on canvas + raw_button synced
        b_traces.click()
        self.assertIs(viewer.pages.currentWidget(), viewer.canvas)
        self.assertEqual(viewer.channels, tuple(range(8)))
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (False, True, False),
        )
        self.assertEqual(viewer.raw_button.text(), "Electrode map")

        # Click Posterior segment -> POSTERIOR_CHANNELS (5, 6, 7)
        b_posterior.click()
        self.assertIs(viewer.pages.currentWidget(), viewer.canvas)
        self.assertEqual(viewer.channels, POSTERIOR_CHANNELS)
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (False, False, True),
        )
        self.assertEqual(viewer.raw_button.text(), "Electrode map")

        # Direct select() & raw_button sync
        viewer.select(tuple(range(8)))
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (False, True, False),
        )
        viewer.raw_button.click()
        self.assertIs(viewer.pages.currentWidget(), viewer.montage)
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (True, False, False),
        )
        self.assertEqual(viewer.raw_button.text(), "Whole raw trace")

        # Direct viewer.posterior() sync
        viewer.posterior()
        self.assertIs(viewer.pages.currentWidget(), viewer.canvas)
        self.assertEqual(viewer.channels, POSTERIOR_CHANNELS)
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (False, False, True),
        )

        # Custom plugin page in viewer.pages cleanly unchecks all 3 built-in segments
        plugin_page = QWidget()
        viewer.pages.addWidget(plugin_page)
        viewer.pages.setCurrentWidget(plugin_page)
        self.app.processEvents()
        self.assertIs(viewer.pages.currentWidget(), plugin_page)
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (False, False, False),
        )
        b_map.click()
        self.assertIs(viewer.pages.currentWidget(), viewer.montage)
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked()),
            (True, False, False),
        )

        # Replay honesty contract: set_replay_mode(True) and buffer.is_replay = True
        viewer.set_replay_mode(True)
        self.assertEqual((viewer.stream.text(), viewer.stream.property("tone")), ("Replay", "replay"))
        viewer.set_replay_mode(False)
        self.assertNotEqual(viewer.stream.property("tone"), "replay")

        eeg = np.ones((10, 8), dtype=np.float32)
        telemetry = np.zeros((10, 9), dtype=np.float32)
        telemetry[:, 7] = np.arange(10)
        telemetry[:, 8] = 1.0
        self.buffer.step({"eeg": eeg, "telemetry": telemetry})
        viewer.simulated = False
        viewer.refresh()
        self.assertEqual((viewer.stream.text(), viewer.stream.property("tone")), ("Online", "online"))

        self.buffer.is_replay = True
        viewer.refresh()
        self.assertEqual((viewer.stream.text(), viewer.stream.property("tone")), ("Replay", "replay"))
        self.buffer.is_replay = False
        viewer.refresh()
        self.assertEqual((viewer.stream.text(), viewer.stream.property("tone")), ("Online", "online"))

        # Standalone MotionInspector QSS & Unicode minus (U+2212) formatting
        standalone_motion = MotionInspector()
        self.addCleanup(standalone_motion.deleteLater)
        self.assertIn("QPushButton", standalone_motion.styleSheet())
        self.assertEqual(_format_signed_component(-0.42, "g"), "−0.42")
        self.assertEqual(_format_signed_component(0.42, "g"), "+0.42")
        self.assertNotIn("-", _format_signed_component(-12.5, "°/s"))

    def test_battery_10s_live_hold_and_low_battery_icon_fill(self):
        viewer = self.viewer
        for name in (
            "APPEARANCE_MODES",
            "BATTERY_HOLD_SECONDS",
            "BatteryIcon",
            "DeviceInspector",
            "AppearanceButton",
            "ViewerSettings",
            "shell_style",
        ):
            self.assertIs(getattr(eeg_window, name), getattr(eeg_workspace_widgets, name))
        self.assertEqual(BATTERY_HOLD_SECONDS, 10.0)
        self.assertNotIn('electrode="true"', eeg_window.shell_style(viewer.colors))
        self.assertIn("10 s", viewer.battery_text.toolTip())
        self.assertIn("6.7%", viewer.battery_text.toolTip())

        # Verify >= 2.0 px minimum fill width for low non-zero 6.7% 4-bit battery step
        icon = BatteryIcon()
        self.addCleanup(icon.deleteLater)
        self.assertEqual(icon.fill_width(), 0.0)
        icon.value = 0.0
        self.assertEqual(icon.fill_width(), 0.0)
        icon.value = 6.67
        self.assertEqual(icon.fill_width(), 2.0)
        icon.value = 100.0
        self.assertAlmostEqual(icon.fill_width(), 17.0)

        # Verify 10.0 s live hold and immediate clear on stale / disconnect / simulated
        viewer.simulated = False
        valid_aux = np.zeros(9, dtype=np.float32)
        valid_aux[6] = 6.7
        valid_aux[8] = 1.0
        invalid_aux = np.zeros(9, dtype=np.float32)

        viewer._update_device_readings(valid_aux, 0.0, 100.0, True)
        self.assertEqual(viewer.battery_text.text(), "7%")
        self.assertEqual(viewer.battery_icon.fill_width(), 2.0)

        # Held across brief invalid telemetry up to 10.0 s while stream remains live
        viewer._update_device_readings(invalid_aux, 0.1, 105.0, False)
        self.assertEqual(viewer.battery_text.text(), "7%")
        viewer._update_device_readings(invalid_aux, 0.1, 109.9, False)
        self.assertEqual(viewer.battery_text.text(), "7%")

        # Cleared once 10.0 s hold window expires
        viewer._update_device_readings(invalid_aux, 0.1, 110.1, False)
        self.assertEqual(viewer.battery_text.text(), "—")
        self.assertIsNone(viewer.battery_icon.value)

        # Cleared immediately if stream is stale (!live) or connection_error occurs
        viewer._update_device_readings(valid_aux, 0.0, 120.0, True)
        self.assertEqual(viewer.battery_text.text(), "7%")
        viewer._update_device_readings(valid_aux, 2.5, 122.5, False)
        self.assertEqual(viewer.battery_text.text(), "—")

        viewer._update_device_readings(valid_aux, 0.0, 130.0, True)
        self.assertEqual(viewer.battery_text.text(), "7%")
        viewer.connection_error = "Lost headset"
        viewer._update_device_readings(valid_aux, 0.0, 130.2, False)
        self.assertEqual(viewer.battery_text.text(), "—")

    def test_plugins_menu_lazy_doodle_mount_segment_sync_and_dynamic_loader(self):
        viewer = self.viewer
        self.window.menuBar().setNativeMenuBar(False)
        self.assertIsInstance(viewer.plugin_host, PluginHost)

        top_menus = [
            act.menu().title().replace("&", "")
            for act in self.window.menuBar().actions()
            if act.menu() is not None
        ]
        self.assertIn("View", top_menus)
        self.assertIn("Plugins", top_menus)
        self.assertEqual(top_menus.index("Plugins"), top_menus.index("View") + 1)

        doodle_action = viewer.plugin_host.doodle_action
        self.assertIsNotNone(doodle_action)
        self.assertEqual(doodle_action.text(), DOODLE_MENU_TITLE)
        self.assertEqual(doodle_action.shortcut().toString(), DOODLE_SHORTCUT)
        self.assertEqual(viewer.plugin_host.load_action.shortcut().toString(), LOAD_PLUGIN_SHORTCUT)
        self.assertEqual(viewer.plugin_host.plugins, ())

        # Trigger lazy Doodle Jump mount from Plugins menu -> mounts once & syncs "Doodle" segment
        doodle_action.trigger()
        self.app.processEvents()
        self.assertEqual(len(viewer.plugin_host.plugins), 1)
        doodle_plugin = viewer.plugin_host.plugins[0]
        self.assertTrue(doodle_plugin.mounted)
        self.assertIs(doodle_plugin._menu_action, doodle_action)
        self.assertIs(viewer.pages.currentWidget(), doodle_plugin.workspace)
        self.assertFalse(viewer.gain_panel.isVisible())
        self.assertEqual(viewer.raw_button.text(), "Electrode map")

        # Verify zero duplicate Ctrl+3 actions across the menu bar
        ctrl3_actions = [
            act
            for top in self.window.menuBar().actions()
            if top.menu() is not None
            for act in top.menu().actions()
            if act.shortcut().toString() == DOODLE_SHORTCUT
        ]
        self.assertEqual(ctrl3_actions, [doodle_action])

        b_map, b_traces, b_posterior = viewer.view_segment_buttons
        doodle_seg = viewer.plugin_host.segment_buttons[0]
        self.assertEqual(doodle_seg.text(), "Doodle")
        self.assertEqual(
            (b_map.isChecked(), b_traces.isChecked(), b_posterior.isChecked(), doodle_seg.isChecked()),
            (False, False, False, True),
        )

        # Triggering menu action again reuses the single mounted instance
        doodle_action.trigger()
        self.assertEqual(viewer.plugin_host.plugins, (doodle_plugin,))

        # Switching to Map unchecks Doodle segment; clicking Doodle segment activates plugin again
        b_map.click()
        self.assertIs(viewer.pages.currentWidget(), viewer.montage)
        self.assertEqual((b_map.isChecked(), doodle_seg.isChecked()), (True, False))
        doodle_seg.click()
        self.assertIs(viewer.pages.currentWidget(), doodle_plugin.workspace)
        self.assertEqual((b_map.isChecked(), doodle_seg.isChecked()), (False, True))

        # Appearance & connection error forwarding
        viewer.set_appearance_mode("light")
        self.assertTrue(doodle_plugin.workspace.light)
        viewer.set_appearance_mode("dark")
        self.assertFalse(doodle_plugin.workspace.light)

        # Dynamic Load Plugin (.py)… loader via QFileDialog
        with TemporaryDirectory() as tmp:
            custom_path = Path(tmp) / "sample_custom_plugin.py"
            custom_path.write_text(
                "from PySide6.QtWidgets import QWidget\n"
                "class SampleCustomPlugin:\n"
                "    name = 'Custom Alpha Meter'\n"
                "    short_name = 'Alpha'\n"
                "    shortcut = 'Ctrl+4'\n"
                "    mount_calls = 0\n"
                "    def __init__(self):\n"
                "        self.widget = None\n"
                "        self.mounted = False\n"
                "        self.light = None\n"
                "        self.last_error = ''\n"
                "        self._menu_action = None\n"
                "    def mount(self, viewer, buffer):\n"
                "        type(self).mount_calls += 1\n"
                "        self.viewer = viewer\n"
                "        self.widget = QWidget()\n"
                "        self.mounted = True\n"
                "        viewer.register_plugin(self)\n"
                "        return self.widget\n"
                "    def activate_page(self):\n"
                "        self.viewer.pages.setCurrentWidget(self.widget)\n"
                "    def set_light(self, light):\n"
                "        self.light = bool(light)\n"
                "    def on_connection_failed(self, msg):\n"
                "        self.last_error = str(msg)\n"
                "    def unmount(self):\n"
                "        if not self.mounted:\n"
                "            return\n"
                "        self.viewer.unregister_plugin(self)\n"
                "        self.mounted = False\n"
                "def create_plugin():\n"
                "    return SampleCustomPlugin()\n",
                encoding="utf8",
            )
            with patch(
                "eeg_plugin_host.QFileDialog.getOpenFileName",
                return_value=(str(custom_path), "Python Plugin (*.py)"),
            ):
                viewer.plugin_host.load_action.trigger()
                self.app.processEvents()
                # Trigger a second time -> idempotent mount_calls == 1
                viewer.plugin_host.load_action.trigger()
                self.app.processEvents()

            self.assertEqual(len(viewer.plugin_host.plugins), 2)
            custom_plugin = viewer.plugin_host.plugins[1]
            self.assertEqual(type(custom_plugin).mount_calls, 1)
            self.assertIs(viewer.pages.currentWidget(), custom_plugin.widget)
            alpha_seg = viewer.plugin_host.segment_buttons[1]
            self.assertEqual(alpha_seg.text(), "Alpha")
            self.assertEqual((doodle_seg.isChecked(), alpha_seg.isChecked()), (False, True))

            viewer.set_connection_error("Simulated BT loss")
            self.assertEqual(custom_plugin.last_error, "Simulated BT loss")
            viewer.set_connection_error("")

            # Closing window cleanly unmounts all registered plugins
            self.window.close()
            self.app.processEvents()
            self.assertFalse(doodle_plugin.mounted)
            self.assertFalse(custom_plugin.mounted)
            self.assertEqual(viewer.plugin_host.plugins, ())

    def test_close_stops_timer_disconnects_scheme_and_closes_children_on_unmount_error(self):
        viewer = self.viewer
        viewer.timer.start(20)
        self.assertTrue(viewer.timer.isActive())
        viewer.toggle_detail(0)
        detail = viewer.details[0]
        viewer.open_settings()
        dialog = viewer.settings_dialog
        self.assertIsNotNone(dialog)

        stderr = io.StringIO()
        with patch.object(viewer.plugin_host, "unmount_all", side_effect=RuntimeError("plugin boom")), \
                patch.object(sys, "stderr", stderr):
            self.window.close()
        self.app.processEvents()

        self.assertFalse(viewer.timer.isActive())
        self.assertIn("plugin boom", stderr.getvalue())
        self.assertFalse(viewer.details)
        self.assertIsNone(viewer.settings_dialog)
        self.assertTrue(not isValid(detail) or not detail.isVisible())
        viewer.appearance_mode = "system"
        viewer.light = None
        QApplication.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Light)
        self.assertIsNone(viewer.light)

    def test_save_failed_close_is_reentrancy_guarded_and_pending_close_uses_receiver(self):
        viewer = self.viewer
        calls = []

        def reentrant_activate():
            calls.append(1)
            if len(calls) == 1:
                QApplication.sendEvent(self.window, QEvent(QEvent.Type.Close))

        with patch.object(type(self.buffer.recorder), "pending", new=property(lambda _: True)), \
                patch.object(viewer.recording, "save_failed", True), \
                patch.object(viewer.recording, "activate", side_effect=reentrant_activate):
            QApplication.sendEvent(self.window, QEvent(QEvent.Type.Close))
        self.assertEqual(len(calls), 1)
        self.assertFalse(viewer._closing_save_prompt)

        viewer._close_after_save = True
        with patch.object(eeg_window.QTimer, "singleShot") as single_shot:
            viewer.finish_pending_close(True)
        single_shot.assert_called_once_with(0, viewer.window_handle, viewer.window_handle.close)

    def test_workspace_safety_guards_properties_slider_cap_and_spectrogram_sync(self):
        viewer = self.viewer
        self.assertNotIn("QWidget#workspaceStatusBar QPushButton:focus", eeg_workspace_widgets.shell_style(viewer.colors))
        self.assertIn("QMenu::item:disabled", self.window.menuBar().styleSheet())
        self.assertIn(viewer.colors["tertiary"], self.window.menuBar().styleSheet())
        self.assertIs(viewer.view_segment.property("segmentContainer"), True)
        for btn in viewer.view_segment_buttons:
            self.assertIs(btn.property("segment"), True)

        # available_screen_geometry fallback when screen() and primaryScreen() are both None
        dummy = QWidget()
        self.addCleanup(dummy.deleteLater)
        with patch.object(dummy, "screen", return_value=None), \
                patch.object(QApplication, "primaryScreen", return_value=None):
            self.assertEqual(available_screen_geometry(dummy), QRect(0, 0, 1440, 900))

        # Pause before first sample displays em-dash rather than blank timestamp
        viewer.freeze_display(True)
        self.assertEqual(viewer.frozen_at.text(), "—")
        viewer.freeze_display(False)

        # Tiny epoch and trace durations clamp safely to valid positive sample counts
        viewer.set_epoch_seconds(0.0)
        self.assertAlmostEqual(viewer.epoch_seconds, 2.0 / viewer.fs)
        viewer.seconds = 1e-6
        samples = np.ones((20, 8), dtype=np.float32)
        telemetry = np.zeros((20, 9), dtype=np.float32)
        telemetry[:, 7] = np.arange(20)
        telemetry[:, 8] = 1.0
        self.buffer.step({"eeg": samples, "telemetry": telemetry})
        viewer.show_raw(True)
        self.assertEqual(len(viewer.canvas._samples), 1)

        # High --amplitude syncs gain slider upper bound to scale.maximum()
        with patch.object(sys, "argv", ["view_eeg.py", "--simulate", "--amplitude", "40000"]):
            big_args = view_eeg.parse_args()
        big_host = QMainWindow()
        self.addCleanup(big_host.deleteLater)
        self.addCleanup(big_host.close)
        big_viewer = ViewerWindow(big_host, big_args, DisplaySink(10, notch="off"))
        big_viewer.timer.stop()
        self.assertEqual(big_viewer.scale.maximum(), 20000.0)
        expected_max = round(1000 * math.log10(20000.0))
        self.assertEqual(big_viewer.slider.maximum(), expected_max)
        self.assertEqual(big_viewer.slider.value(), expected_max)

        # Dangling detail / settings_dialog C++ wrappers are pruned safely
        viewer.show_raw(False)
        viewer.toggle_detail(0)
        first_detail = viewer.details[0]
        viewer.toggle_detail(1)
        second_detail = viewer.details[1]
        # Stale detail_closed call for a mismatched object must not remove the current entry
        viewer.detail_closed(0, second_detail)
        self.assertIs(viewer.details.get(0), first_detail)
        first_detail.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertNotIn(0, viewer.details)

        viewer.open_settings()
        dlg = viewer.settings_dialog
        dlg.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIsNone(viewer.settings_dialog)
        viewer.refresh(force=True)
        viewer.set_appearance_mode("light")

        # link_spectrogram_choice matches by data (even if indices differ) without peer QSettings loops
        old_preferences = viewer.preferences
        with TemporaryDirectory() as tmp:
            tmp_preferences = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.Format.IniFormat)
            viewer.preferences = tmp_preferences
            try:
                viewer.toggle_detail(2)
                viewer.toggle_detail(3)
                d1, d2 = viewer.details[2], viewer.details[3]
                d2.colormap.insertItem(0, "Sentinel", "__sentinel__")
                d2.db_range.insertItem(0, "Sentinel", (-999, 999))
                with patch.object(viewer.preferences, "value", wraps=viewer.preferences.value) as pref_read:
                    d1.colormap.setCurrentIndex(d1.colormap.findData("Intan"))
                    self.assertEqual(d2.colormap.currentData(), "Intan")
                    self.assertEqual(d2.db_scale.colorMap().name, "Intan")
                    self.assertEqual(pref_read.call_count, 1)
                with patch.object(viewer.preferences, "value", wraps=viewer.preferences.value) as pref_read:
                    d1.db_range.setCurrentIndex(2)
                    self.assertEqual(tuple(d2.db_range.currentData()), tuple(d1.db_range.currentData()))
                    self.assertEqual(tuple(d2.db_scale.levels()), tuple(d1.db_range.currentData()))
                    self.assertEqual(pref_read.call_count, 1)
            finally:
                tmp_preferences.sync()
                viewer.preferences = old_preferences
                del tmp_preferences

    def test_waveform_canvas_boundary_scale_step_and_overflow_guards(self):
        canvas = WaveformCanvas(sample_rate=250)
        self.addCleanup(canvas.deleteLater)
        canvas.resize(400, 320)
        region = canvas._region()

        solos = []
        canvas.soloRequested.connect(solos.append)
        bottom_y = math.nextafter(region.bottom(), -math.inf)
        pos = QPointF(region.center().x(), bottom_y)
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            pos,
            pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.AltModifier,
        )
        canvas.mousePressEvent(press)
        self.assertEqual(solos, [7])

        self.assertGreater(_scale_step(1.0), 0.0)
        self.assertEqual(_scale_step(math.nextafter(10.0, 11.0)), 20.0)

        # Extreme float32 overflow on one channel must not corrupt auto-scale
        data = np.zeros((250, 8), dtype=np.float32)
        data[:, 1:] = 30.0 * np.sin(2 * np.pi * 5 * np.arange(250)[:, None] / 250.0)
        data[:125, 0] = -3e38
        data[125:, 0] = 3e38
        canvas.set_data(data)
        _, scale = canvas._traces()
        self.assertTrue(math.isfinite(scale))
        self.assertGreater(scale, 5.0)

        # Even if every channel overflows subtraction, auto-scale remains finite and preserved
        all_extreme = np.empty((250, 8), dtype=np.float64)
        all_extreme[:100, :] = -1.5e308
        all_extreme[100:, :] = 1.5e308
        canvas.set_data(all_extreme)
        _, scale_after = canvas._traces()
        self.assertTrue(math.isfinite(scale_after))
        self.assertEqual(scale_after, scale)

    def test_gteg_import_button_seeds_traces_battery_replay_badge_and_exits_to_simulation(self):
        viewer = self.viewer
        fixture = Path(view_eeg.__file__).resolve().parent / "fixtures" / "sample_replay_check.gteg"
        self.assertTrue(fixture.is_file())

        # Feed initial simulated stream and confirm baseline Simulation state.
        sim_eeg = np.ones((50, 8), dtype=np.float32) * 3.0
        sim_aux = np.zeros((50, 9), dtype=np.float32)
        sim_aux[:, 6] = np.nan
        sim_aux[:, 7] = np.arange(50)
        sim_aux[:, 8] = 1.0
        self.buffer.step({"eeg": sim_eeg, "telemetry": sim_aux})
        viewer.refresh()
        self.assertEqual((viewer.stream.text(), viewer.stream.property("tone")), ("Simulation", "neutral"))
        self.assertEqual(viewer.battery_text.text(), "—")
        self.assertEqual(viewer.health.text(), "Simulated EEG")
        self.assertTrue(viewer.record_button.isEnabled())
        self.assertTrue(viewer.import_button.isEnabled())
        self.assertFalse(viewer.exit_replay_button.isVisible())
        self.assertFalse(viewer.exit_replay_action.isVisible())

        # Invalid/0-sample/mismatched-rate archives warn cleanly and return False without entering replay.
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prefs = QSettings(str(tmp_dir / "import_prefs.ini"), QSettings.Format.IniFormat)
            viewer.preferences = prefs

            zero_gteg = tmp_dir / "empty.gteg"
            write_gteg(
                zero_gteg,
                np.empty((0, 17), dtype=np.float32),
                np.empty((0, 2), dtype=np.float64),
                [],
            )
            bad_fs_gteg = tmp_dir / "wrong_fs.gteg"
            raw_bad = np.zeros((20, 17), dtype=np.float32)
            raw_bad[:, 15] = np.arange(20)
            raw_bad[:, 16] = 1.0
            ts_bad = np.column_stack((np.arange(20, dtype=np.float64), np.arange(20) / 500.0))
            write_gteg(bad_fs_gteg, raw_bad, ts_bad, [], manifest_extra={"sample_rate_hz": 500.0})

            with patch("eeg_gteg_import.QMessageBox.warning") as warn:
                self.assertFalse(viewer.gteg_importer.import_file(zero_gteg))
                self.assertFalse(viewer.gteg_importer.import_file(bad_fs_gteg))
                self.assertFalse(viewer.gteg_importer.import_file(tmp_dir / "missing.gteg"))
                self.assertEqual(warn.call_count, 3)
            self.assertFalse(self.buffer.is_replay)

            # Offline/disconnected headset state still allows .gteg import!
            viewer.set_connection_error("Headset turned off")
            self.assertTrue(viewer.import_button.isEnabled())
            self.assertTrue(viewer.retry_button.isVisible())

            # Register a spy plugin to verify load_replay_gteg / exit_replay_mode notifications.
            plugin_events = []

            class ReplaySpyPlugin:
                name = "Replay Spy"
                short_name = "Spy"

                def __init__(self):
                    self.widget = QWidget()

                def load_replay_gteg(self, path):
                    plugin_events.append(("load", Path(path)))

                def exit_replay_mode(self):
                    plugin_events.append(("exit", None))

            spy = ReplaySpyPlugin()
            viewer.register_plugin(spy)
            viewer.show_raw(True)
            viewer.toggle_detail(6)
            detail = viewer.details[6]

            with patch(
                "eeg_gteg_import.QFileDialog.getOpenFileName",
                return_value=(str(fixture), "EEG session (*.gteg)"),
            ):
                viewer.import_button.click()
            self.assertTrue(viewer.gteg_importer.timer.isActive())
            viewer.gteg_importer.timer.stop()
            self.app.processEvents()

            # Immediate population on click: Replay badge, 87% battery, continuous health, traces, spectra, motion!
            self.assertTrue(self.buffer.is_replay)
            self.assertTrue(viewer.replay_mode)
            self.assertEqual(prefs.value("import/lastDirectory"), str(fixture.resolve().parent))
            self.assertEqual((viewer.stream.text(), viewer.stream.property("tone")), ("Replay", "replay"))
            self.assertIn("sample_replay_check.gteg", viewer.stream.toolTip())
            self.assertTrue(viewer.exit_replay_button.isVisible())
            self.assertTrue(viewer.exit_replay_action.isVisible())
            self.assertFalse(viewer.retry_button.isVisible())
            self.assertFalse(viewer.record_button.isEnabled())
            self.assertEqual(viewer.battery_text.text(), "87%")
            self.assertEqual(viewer.battery_icon.value, 87.0)
            self.assertEqual(viewer.health.text(), "EEG continuous")
            self.assertIsNotNone(viewer.motion.accel)
            self.assertGreaterEqual(len(viewer.canvas._samples), 2000)
            self.assertIsNotNone(detail.image.image)
            detail.mode_group.button(0).click()
            self.assertGreater(len(detail.psd_curve.getData()[1]), 10)
            self.assertEqual(plugin_events, [("load", fixture.resolve())])

            # Background live/simulated step() is ignored during replay, while a 40 ms replay tick
            # across EOF resets continuity cleanly (never stitching EOF -> sample 0 into one window).
            loop_resets = []
            viewer.gteg_importer.replayLoopReset.connect(lambda: loop_resets.append(True))
            self.assertEqual(viewer.gteg_importer.position_sample, 2000)
            self.buffer.step({"eeg": np.full((10, 8), 999.0, dtype=np.float32), "telemetry": sim_aux[:10]})
            detail.mode_group.button(1).click()
            anchor = viewer.gteg_importer._transport_anchor_s
            viewer.gteg_importer._on_replay_tick(now=anchor + 0.042)
            viewer.refresh(force=True)
            self.assertEqual(loop_resets, [True])
            self.assertEqual(viewer.gteg_importer.position_sample, 10)
            self.assertEqual(viewer.gteg_importer.replay_source.position_sample, 10)
            self.assertEqual(len(viewer.canvas._samples), 10)
            self.assertIsNone(detail.image.image)
            self.assertNotEqual(float(viewer.canvas._samples[-1, 0]), 999.0)

            # Pausing display freezes replay cursor progression and never flags replay stale (> 12 s).
            viewer.freeze.click()
            paused_pos = viewer.gteg_importer.replay_source.position_sample
            viewer.gteg_importer._on_replay_tick(now=anchor + 0.082)
            self.assertEqual(viewer.gteg_importer.replay_source.position_sample, paused_pos)
            self.buffer._last_device_scan -= 12.0
            if self.buffer._battery_scan_time is not None:
                self.buffer._battery_scan_time -= 12.0
            if viewer.gteg_importer._paused_at is not None:
                viewer.gteg_importer._paused_at -= 12.0
            viewer.refresh()
            self.assertEqual(viewer.battery_text.text(), "87%")
            self.assertEqual(viewer.health.text(), "EEG continuous")
            self.assertFalse(detail._disconnected)
            viewer.freeze.click()
            self.assertEqual(viewer.battery_text.text(), "87%")
            self.assertFalse(detail._disconnected)

            # Back-to-back .gteg import without Exit Replay resets prior battery & auto-gain inertia.
            t_idx = np.arange(600, dtype=np.float64)
            ts_synth = np.column_stack((t_idx, t_idx / 250.0))
            raw_high = np.zeros((600, 17), dtype=np.float32)
            raw_high[:, :8] = (400.0 * np.sin(2.0 * np.pi * 10.0 * t_idx / 250.0))[:, None]
            raw_high[:, 14] = 91.0
            raw_high[:, 15] = t_idx
            raw_high[:, 16] = 1.0
            high_gteg = tmp_dir / "high_amp.gteg"
            write_gteg(high_gteg, raw_high, ts_synth, [])

            raw_low = np.zeros((600, 17), dtype=np.float32)
            raw_low[:, :8] = (10.0 * np.sin(2.0 * np.pi * 10.0 * t_idx / 250.0))[:, None]
            raw_low[:, 14] = np.nan
            raw_low[:, 15] = t_idx
            raw_low[:, 16] = 1.0
            low_gteg = tmp_dir / "low_amp.gteg"
            write_gteg(low_gteg, raw_low, ts_synth, [])

            viewer.auto_gain.setChecked(True)
            self.assertTrue(viewer.gteg_importer.import_file(high_gteg))
            viewer.gteg_importer.timer.stop()
            self.assertEqual(viewer.battery_text.text(), "91%")
            self.assertGreater(viewer.canvas.effective_scale, 150.0)
            self.assertTrue(viewer.gteg_importer.import_file(low_gteg))
            self.assertTrue(viewer.gteg_importer.timer.isActive())
            self.assertEqual(viewer.battery_text.text(), "—")
            self.assertLess(viewer.canvas.effective_scale, 20.0)

            # Pause then Exit Replay clears frozen snapshot, unchecks Pause, and restores live state.
            viewer.freeze.click()
            self.assertTrue(viewer.freeze.isChecked())
            self.assertIsNotNone(viewer._frozen_snapshot)
            viewer.set_connection_error("")
            viewer.exit_replay_button.click()
            self.app.processEvents()
            self.assertFalse(viewer.freeze.isChecked())
            self.assertIsNone(viewer._frozen_snapshot)
            self.assertEqual(len(viewer.canvas._samples), 0)
            self.assertFalse(self.buffer.is_replay)
            self.assertFalse(viewer.replay_mode)
            self.assertFalse(viewer.exit_replay_button.isVisible())
            self.assertFalse(viewer.gteg_importer.timer.isActive())
            self.assertEqual(plugin_events[-1], ("exit", None))

            # Next simulated frame restores Simulation badge, em-dash battery, and enabled Record button.
            sim_aux2 = np.zeros((20, 9), dtype=np.float32)
            sim_aux2[:, 6] = np.nan
            sim_aux2[:, 7] = np.arange(100, 120)
            sim_aux2[:, 8] = 1.0
            self.buffer.step({"eeg": np.ones((20, 8), dtype=np.float32) * 5.0, "telemetry": sim_aux2})
            viewer.refresh()
            self.assertEqual((viewer.stream.text(), viewer.stream.property("tone")), ("Simulation", "neutral"))
            self.assertEqual(viewer.battery_text.text(), "—")
            self.assertEqual(viewer.health.text(), "Simulated EEG")
            self.assertTrue(viewer.record_button.isEnabled())

            # While recording is pending, import_button is disabled and activate() aborts safely.
            with patch.object(type(self.buffer.recorder), "pending", new=property(lambda _: True)):
                viewer.refresh()
                self.assertFalse(viewer.import_button.isEnabled())
                self.assertFalse(viewer.gteg_importer.activate())

    def test_pause_stays_frozen_at_exact_sample_across_views_and_electrode_inspector(self):
        viewer = self.viewer

        def push_range(start, stop):
            idx = np.arange(start, stop, dtype=np.float32)
            eeg = np.broadcast_to(idx[:, None], (len(idx), 8)).copy()
            aux = np.zeros((len(idx), 9), dtype=np.float32)
            aux[:, 7] = idx
            aux[:, 8] = 1.0
            self.buffer.step({"eeg": eeg, "telemetry": aux})

        push_range(0, 250)
        viewer.show_raw(True)
        self.assertEqual(float(viewer.canvas._samples[-1, 6]), 249.0)

        # Pause at sample 249, then advance live acquisition to sample 499.
        viewer.freeze.click()
        self.assertTrue(viewer.freeze.isChecked())
        push_range(250, 500)
        viewer.refresh()
        self.assertEqual(float(viewer.canvas._samples[-1, 6]), 249.0)

        # Switching Traces -> Posterior -> Map -> opening Oz inspector -> Traces must NEVER unfreeze or advance to 499!
        viewer.posterior_view_button.click()
        self.assertTrue(viewer.freeze.isChecked())
        self.assertEqual(viewer.channels, POSTERIOR_CHANNELS)
        self.assertEqual(float(viewer.canvas._samples[-1, 6]), 249.0)

        viewer.map_view_button.click()
        self.assertTrue(viewer.freeze.isChecked())
        viewer.toggle_detail(6)
        self.assertTrue(viewer.freeze.isChecked())
        detail = viewer.details[6]
        self.assertEqual(detail._last_sample, 249)
        self.assertEqual(float(detail.trace_curve.getData()[1][-1]), 249.0)

        viewer.traces_view_button.click()
        self.assertTrue(viewer.freeze.isChecked())
        self.assertEqual(float(viewer.canvas._samples[-1, 6]), 249.0)

        # Resuming jumps both canvas and open ElectrodeDetail to live sample 499.
        viewer.freeze.click()
        self.assertFalse(viewer.freeze.isChecked())
        self.assertEqual(float(viewer.canvas._samples[-1, 6]), 499.0)
        self.assertEqual(float(detail.trace_curve.getData()[1][-1]), 499.0)

    def test_automatic_gain_syncs_effective_scale_to_inspector_and_restores_manual(self):
        with patch.object(sys, "argv", ["view_eeg.py", "--simulate", "--notch", "off"]):
            auto_args = view_eeg.parse_args()
        host = QMainWindow()
        self.addCleanup(host.deleteLater)
        self.addCleanup(host.close)
        sink = DisplaySink(20, notch="off")
        auto_viewer = ViewerWindow(host, auto_args, sink)
        auto_viewer.timer.stop()
        host.show()
        self.app.processEvents()

        self.assertTrue(auto_viewer.auto_gain.isChecked())
        t = np.arange(500, dtype=np.float32) / 250.0
        eeg = (18.95 * np.sin(2.0 * np.pi * 10.0 * t))[:, None] * np.ones((1, 8), dtype=np.float32)
        aux = np.zeros((500, 9), dtype=np.float32)
        aux[:, 7] = np.arange(500)
        aux[:, 8] = 1.0
        sink.step({"eeg": eeg, "telemetry": aux})
        auto_viewer.show_raw(True)

        self.assertTrue(auto_viewer.auto_gain.isChecked())
        self.assertNotAlmostEqual(auto_viewer.canvas.effective_scale, 20.0, places=1)
        self.assertEqual(
            round(auto_viewer.canvas.effective_scale, 2),
            round(auto_viewer.scale.value(), 2),
        )
        self.assertIn("Effective automatic gain", auto_viewer.scale.toolTip())
        self.assertIn("20.00 µV/div", auto_viewer.scale.toolTip())

        # Manual override stores new manual setting; toggling Automatic ON/OFF round-trips cleanly.
        auto_scroll_scale = round(auto_viewer.canvas.effective_scale, 2)
        auto_viewer.adjust_gain(37.5)
        self.assertFalse(auto_viewer.auto_gain.isChecked())
        self.assertAlmostEqual(auto_viewer.scale.value(), 37.5, places=2)
        self.assertAlmostEqual(auto_viewer.canvas.effective_scale, 37.5, places=2)

        auto_viewer.auto_gain.setChecked(True)
        self.assertEqual(round(auto_viewer.scale.value(), 2), auto_scroll_scale)
        self.assertIn("37.50 µV/div", auto_viewer.scale.toolTip())

        auto_viewer.auto_gain.setChecked(False)
        self.assertAlmostEqual(auto_viewer.scale.value(), 37.5, places=2)
        self.assertAlmostEqual(auto_viewer.canvas.effective_scale, 37.5, places=2)

    def test_trailing_nan_battery_scan_displays_preceding_valid_reading_in_block(self):
        viewer = self.viewer
        viewer.simulated = False

        eeg = np.zeros((10, 8), dtype=np.float32)
        aux1 = np.zeros((10, 9), dtype=np.float32)
        aux1[:, 6] = 74.0
        aux1[:, 7] = np.arange(10)
        aux1[:, 8] = 1.0
        self.buffer.step({"eeg": eeg, "telemetry": aux1})
        viewer.refresh()
        self.assertEqual(viewer.battery_text.text(), "74%")

        aux2 = np.zeros((10, 9), dtype=np.float32)
        aux2[:9, 6] = 58.0
        aux2[9, 6] = np.nan
        aux2[:, 7] = np.arange(10, 20)
        aux2[:, 8] = 1.0
        self.buffer.step({"eeg": eeg, "telemetry": aux2})
        viewer.refresh()
        self.assertEqual(viewer.battery_text.text(), "58%")

    def test_paused_notch_switch_updates_frozen_spectrum_honestly_without_advancing_sample(self):
        viewer = self.viewer
        n1 = 4 * 250
        idx1 = np.arange(n1)
        t1 = idx1 / 250.0
        tones1 = 5.0 * np.sin(2.0 * np.pi * 10.0 * t1) + 25.0 * np.sin(2.0 * np.pi * 60.0 * t1)
        raw1 = np.broadcast_to(tones1[:, None], (n1, 8)).astype(np.float32).copy()
        aux1 = np.zeros((n1, 9), dtype=np.float32)
        aux1[:, 7] = idx1
        aux1[:, 8] = 1.0
        self.buffer.step({"eeg": raw1, "telemetry": aux1})

        viewer.toggle_detail(6)
        detail = viewer.details[6]
        detail.mode_group.button(0).click()
        viewer.refresh(force=True)
        self.assertEqual(detail._last_sample, n1 - 1)

        def ratio_60_to_10():
            freq, power = detail.psd_curve.getData()
            return float(power[np.argmin(np.abs(freq - 60.0))] / power[np.argmin(np.abs(freq - 10.0))])

        unfiltered_ratio = ratio_60_to_10()
        self.assertAlmostEqual(unfiltered_ratio, (25.0 / 5.0) ** 2, places=3)

        # Pause at sample 999, then advance live acquisition to sample 1499 with a totally different signal.
        viewer.freeze.click()
        self.assertTrue(viewer.freeze.isChecked())
        idx2 = np.arange(n1, n1 + 500)
        t2 = idx2 / 250.0
        tones2 = 40.0 * np.sin(2.0 * np.pi * 10.0 * t2)
        raw2 = np.broadcast_to(tones2[:, None], (500, 8)).astype(np.float32).copy()
        aux2 = np.zeros((500, 9), dtype=np.float32)
        aux2[:, 7] = idx2
        aux2[:, 8] = 1.0
        self.buffer.step({"eeg": raw2, "telemetry": aux2})
        viewer.refresh()
        self.assertEqual(detail._last_sample, n1 - 1)

        def apply_settings(span, notch):
            viewer.settings_button.click()
            dialog = viewer.settings_dialog
            dialog.span.setValue(span)
            dialog.notch.setCurrentIndex(dialog.notch.findData(notch))
            box = dialog.findChild(QDialogButtonBox)
            box.button(QDialogButtonBox.StandardButton.Ok).click()
            self.app.processEvents()

        # Switch notch off -> 60 Hz while paused (epoch unchanged): sample stays frozen AND PSD drops at 60 Hz!
        apply_settings(2.0, "60")
        self.assertTrue(viewer.freeze.isChecked())
        self.assertEqual(detail._last_sample, n1 - 1)
        self.assertEqual(viewer.notch_label.text(), "60 Hz")
        self.assertIn("Notch 60 Hz", detail.status.text())
        self.assertLess(ratio_60_to_10(), 0.01 * unfiltered_ratio)

        # Reverse switch 60 Hz -> off while paused: sample stays frozen AND un-notched 60 Hz returns!
        apply_settings(2.0, "off")
        self.assertTrue(viewer.freeze.isChecked())
        self.assertEqual(detail._last_sample, n1 - 1)
        self.assertEqual(viewer.notch_label.text(), "Off")
        self.assertIn("Notch off", detail.status.text())
        self.assertAlmostEqual(ratio_60_to_10(), unfiltered_ratio, places=3)

    def test_import_while_paused_clears_pause_ui_and_reset_session_restores_default_auto_scale(self):
        viewer = self.viewer
        fixture = Path(view_eeg.__file__).resolve().parent / "fixtures" / "sample_replay_check.gteg"
        eeg = np.ones((250, 8), dtype=np.float32) * 10.0
        aux = np.zeros((250, 9), dtype=np.float32)
        aux[:, 7] = np.arange(250)
        aux[:, 8] = 1.0
        self.buffer.step({"eeg": eeg, "telemetry": aux})
        viewer.show_raw(True)
        viewer.auto_gain.setChecked(True)
        viewer.refresh()

        # Pause live stream -> import .gteg -> Pause UI must be fully cleared.
        viewer.freeze.click()
        self.assertTrue(viewer.pause_caption.isVisible())
        self.assertTrue(viewer.frozen_at.isVisible())
        self.assertEqual(viewer.freeze_action.text(), "Resume display")
        self.assertTrue(viewer.gteg_importer.import_file(fixture))
        viewer.gteg_importer.timer.stop()
        self.assertFalse(viewer.freeze.isChecked())
        self.assertIsNone(viewer._frozen_snapshot)
        self.assertFalse(viewer.pause_caption.isVisible())
        self.assertFalse(viewer.frozen_at.isVisible())
        self.assertEqual(viewer.frozen_at.text(), "")
        self.assertEqual(viewer.freeze_action.text(), "Pause display")

        # Even if freeze was unchecked prematurely before set_replay_mode, set_replay_mode resets Pause UI.
        viewer.freeze.click()
        self.assertTrue(viewer.pause_caption.isVisible())
        self.assertTrue(viewer.frozen_at.isVisible())
        viewer.freeze.blockSignals(True)
        viewer.freeze.setChecked(False)
        viewer.freeze.blockSignals(False)
        viewer._frozen_snapshot = None
        viewer.set_replay_mode(True, detail="synthetic")
        self.assertFalse(viewer.pause_caption.isVisible())
        self.assertFalse(viewer.frozen_at.isVisible())
        self.assertEqual(viewer.frozen_at.text(), "")
        self.assertEqual(viewer.freeze_action.text(), "Pause display")

        # High-amplitude replay followed by Exit Replay resets canvas auto-scale & inspector spinbox to 20.0.
        viewer.canvas.reset_session()
        viewer.canvas.set_data(
            (400.0 * np.sin(2.0 * np.pi * 10.0 * np.arange(500) / 250.0))[:, None]
            * np.ones((1, 8), dtype=np.float32)
        )
        self.assertGreater(viewer.canvas.effective_scale, 150.0)
        self.assertGreater(viewer.scale.value(), 150.0)
        viewer.gteg_importer.stop_replay()
        self.app.processEvents()
        self.assertEqual(viewer.canvas.effective_scale, 20.0)
        self.assertAlmostEqual(viewer.scale.value(), 20.0, places=2)

    def test_auto_gain_preserves_focused_spinbox_typing_and_slider_drag(self):
        viewer = self.viewer
        viewer.show_raw(True)
        viewer.auto_gain.setChecked(True)
        self.window.activateWindow()
        self.app.processEvents()

        t = np.arange(500, dtype=np.float32) / 250.0
        low_eeg = (15.0 * np.sin(2.0 * np.pi * 10.0 * t))[:, None] * np.ones((1, 8), dtype=np.float32)
        high_eeg = (300.0 * np.sin(2.0 * np.pi * 10.0 * t))[:, None] * np.ones((1, 8), dtype=np.float32)
        viewer.canvas.set_data(low_eeg)
        self.app.processEvents()

        viewer.scale.setFocus(Qt.FocusReason.TabFocusReason)
        viewer.scale.lineEdit().selectAll()
        QTest.keyClicks(viewer.scale.lineEdit(), "55")
        self.app.processEvents()
        typed_text = viewer.scale.lineEdit().text()
        self.assertTrue(typed_text.startswith("55"))

        # Incoming high-amplitude frame triggers effectiveScaleChanged but must not wipe typed text.
        viewer.canvas.reset_session()
        viewer.canvas.set_data(high_eeg)
        self.app.processEvents()
        self.assertEqual(viewer.scale.lineEdit().text(), typed_text)
        QTest.keyClick(viewer.scale, Qt.Key.Key_Return)
        self.app.processEvents()
        self.assertAlmostEqual(viewer.scale.value(), 55.0, places=2)
        self.assertFalse(viewer.auto_gain.isChecked())

        # Dragging slider while auto-gain is ON also avoids clobbering the slider thumb.
        viewer.auto_gain.setChecked(True)
        viewer.scale.clearFocus()
        viewer.canvas.reset_session()
        viewer.canvas.set_data(low_eeg)
        viewer.slider.setSliderDown(True)
        saved_slider = viewer.slider.value()
        viewer.canvas.reset_session()
        viewer.canvas.set_data(high_eeg)
        self.assertGreater(viewer.canvas.effective_scale, 150.0)
        self.assertEqual(viewer.slider.value(), saved_slider)
        viewer.slider.setSliderDown(False)
        self.app.processEvents()
        self.assertTrue(viewer.auto_gain.isChecked())
        self.assertAlmostEqual(viewer.scale.value(), viewer.canvas.effective_scale, places=2)
        self.assertEqual(
            viewer.slider.value(),
            round(1000 * math.log10(max(viewer.scale.minimum(), viewer.scale.value()))),
        )

    def test_auto_gain_reconciles_after_spinbox_focus_out_and_preserves_blur_commit(self):
        viewer = self.viewer
        viewer.show_raw(True)
        viewer.auto_gain.setChecked(True)
        self.window.activateWindow()
        self.app.processEvents()

        t = np.arange(500, dtype=np.float32) / 250.0
        low_eeg = (15.0 * np.sin(2.0 * np.pi * 10.0 * t))[:, None] * np.ones((1, 8), dtype=np.float32)
        high_eeg = (300.0 * np.sin(2.0 * np.pi * 10.0 * t))[:, None] * np.ones((1, 8), dtype=np.float32)
        viewer.canvas.reset_session()
        viewer.canvas.set_data(low_eeg)
        self.app.processEvents()
        low_scale = viewer.scale.value()

        # Focus spinbox without editing while high-amplitude data arrives -> value stays steady during focus,
        # then reconciles to effective_scale immediately when focus leaves (auto_gain remains ON).
        viewer.scale.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        viewer.canvas.reset_session()
        viewer.canvas.set_data(high_eeg)
        self.app.processEvents()
        self.assertGreater(viewer.canvas.effective_scale, 150.0)
        self.assertAlmostEqual(viewer.scale.value(), low_scale, places=2)

        viewer.scale.clearFocus()
        self.app.processEvents()
        self.assertTrue(viewer.auto_gain.isChecked())
        self.assertAlmostEqual(viewer.scale.value(), viewer.canvas.effective_scale, places=2)
        self.assertEqual(
            viewer.slider.value(),
            round(1000 * math.log10(max(viewer.scale.minimum(), viewer.scale.value()))),
        )

        # Typing a new value and blurring (FocusOut without Return) must commit manual gain rather than overwrite it.
        viewer.scale.setFocus(Qt.FocusReason.TabFocusReason)
        viewer.scale.lineEdit().selectAll()
        QTest.keyClicks(viewer.scale.lineEdit(), "48")
        self.app.processEvents()
        viewer.auto_gain.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        self.assertFalse(viewer.auto_gain.isChecked())
        self.assertAlmostEqual(viewer.scale.value(), 48.0, places=2)
        self.assertAlmostEqual(viewer.canvas.effective_scale, 48.0, places=2)

    def test_paused_epoch_change_preserves_pause_and_recomputes_spectra_at_frozen_sample(self):
        viewer = self.viewer
        n1 = 6 * 250
        idx1 = np.arange(n1)
        t1 = idx1 / 250.0
        tones1 = 15.0 * np.sin(2.0 * np.pi * 10.0 * t1) + 5.0 * np.sin(2.0 * np.pi * 20.0 * t1)
        raw1 = np.broadcast_to(tones1[:, None], (n1, 8)).astype(np.float32).copy()
        aux1 = np.zeros((n1, 9), dtype=np.float32)
        aux1[:, 7] = idx1
        aux1[:, 8] = 1.0
        self.buffer.step({"eeg": raw1, "telemetry": aux1})

        viewer.toggle_detail(6)
        detail = viewer.details[6]
        detail.mode_group.button(0).click()
        viewer.refresh(force=True)
        self.assertEqual(detail._last_sample, n1 - 1)
        self.assertEqual(len(detail.psd_curve.getData()[0]), round(2.0 * 250) // 2 + 1)

        # Pause at sample 1499, then advance live acquisition to sample 1999 with a dominant 40 Hz tone.
        viewer.freeze.click()
        self.assertTrue(viewer.freeze.isChecked())
        idx2 = np.arange(n1, n1 + 500)
        t2 = idx2 / 250.0
        tones2 = 80.0 * np.sin(2.0 * np.pi * 40.0 * t2)
        raw2 = np.broadcast_to(tones2[:, None], (500, 8)).astype(np.float32).copy()
        aux2 = np.zeros((500, 9), dtype=np.float32)
        aux2[:, 7] = idx2
        aux2[:, 8] = 1.0
        self.buffer.step({"eeg": raw2, "telemetry": aux2})
        viewer.refresh()
        self.assertEqual(detail._last_sample, n1 - 1)

        # Change epoch via ViewerSettings dialog (2 s -> 4 s): stays paused at sample 1499 and recomputes FFT!
        viewer.settings_button.click()
        dialog = viewer.settings_dialog
        dialog.epoch.setValue(4.0)
        box = dialog.findChild(QDialogButtonBox)
        box.button(QDialogButtonBox.StandardButton.Ok).click()
        self.app.processEvents()
        self.assertTrue(viewer.freeze.isChecked())
        self.assertAlmostEqual(viewer.epoch_seconds, 4.0)
        self.assertEqual(viewer.epoch_label.text(), "4 s")
        self.assertEqual(detail._last_sample, n1 - 1)
        freq, power = detail.psd_curve.getData()
        self.assertEqual(len(freq), round(4.0 * 250) // 2 + 1)
        self.assertAlmostEqual(float(freq[np.argmax(power)]), 10.0, places=2)
        self.assertIn("Peak 10 Hz", detail.peak_label.text())

        # Change epoch directly from ElectrodeDetail (4 s -> 1 s): stays paused at sample 1499 and syncs open dialog.
        viewer.open_settings()
        open_dialog = viewer.settings_dialog
        detail.epoch_control.setValue(1.0)
        self.app.processEvents()
        self.assertTrue(viewer.freeze.isChecked())
        self.assertAlmostEqual(viewer.epoch_seconds, 1.0)
        self.assertAlmostEqual(open_dialog.epoch.value(), 1.0)
        self.assertEqual(detail._last_sample, n1 - 1)
        self.assertEqual(len(detail.psd_curve.getData()[0]), round(1.0 * 250) // 2 + 1)
        open_dialog.reject()

        # STFT and newly opened ElectrodeDetail also recompute at the exact same frozen sample and epoch.
        detail.mode_group.button(1).click()
        self.assertIsNotNone(detail.image.image)
        self.assertEqual(detail._last_sample, n1 - 1)
        viewer.toggle_detail(0)
        new_detail = viewer.details[0]
        self.assertTrue(viewer.freeze.isChecked())
        self.assertEqual(new_detail._last_sample, n1 - 1)
        self.assertAlmostEqual(new_detail.epoch_control.value(), 1.0)

        # Resuming advances open details to the latest live sample 1999.
        viewer.freeze.click()
        self.assertFalse(viewer.freeze.isChecked())
        self.assertEqual(detail._last_sample, n1 + 499)

    def test_map_view_stays_compact_at_or_below_800px_with_mounted_plugins_and_replay(self):
        from pathlib import Path
        import tempfile

        viewer = self.viewer
        self.assertIsInstance(viewer.pages, eeg_workspace_widgets._ActivePageStack)
        with tempfile.TemporaryDirectory() as td:
            extra_plug = Path(td) / "extra_compact_plug.py"
            extra_plug.write_text(
                "from PySide6.QtWidgets import QLabel\n"
                "from eeg_plugin_sdk import BaseViewerPlugin\n"
                "PLUGIN_MANIFEST = {'id': 'extra_compact', 'name': 'Extra Compact', 'segment_label': 'Extra'}\n"
                "class _P(BaseViewerPlugin):\n"
                "    def create_widget(self, ctx): return QLabel('Extra')\n"
                "def create_plugin(): return _P()\n",
                encoding="utf-8",
            )
            viewer.open_plugin("doodle_jump", activate=True)
            viewer.plugin_host.load_plugin_file(extra_plug, activate=True)
            self.app.processEvents()
        self.assertTrue(viewer.view_segment.property("compactSegments"))

        # Returning to Map ignores hidden plugin minimum sizes so the window fits <= 800 px.
        viewer.map_view_button.click()
        self.app.processEvents()
        self.assertIs(viewer.pages.currentWidget(), viewer.montage)
        self.assertLessEqual(self.window.minimumSizeHint().width(), 800)
        self.window.resize(800, 600)
        self.app.processEvents()
        self.assertLessEqual(self.window.width(), 800)

        # Replay + Exit Replay button while viewing Map with both plugins mounted stays <= 800 px.
        viewer.set_replay_mode(True, detail="sample_replay_check.gteg")
        self.app.processEvents()
        self.assertTrue(viewer.exit_replay_button.isVisible())
        self.assertLessEqual(viewer.toolbar_surface.minimumSizeHint().width(), 800)
        self.assertLessEqual(self.window.minimumSizeHint().width(), 800)
        self.window.resize(800, 600)
        self.app.processEvents()
        self.assertLessEqual(self.window.width(), 800)

        # Disconnected + Reconnect button on Map with both plugins mounted also stays <= 800 px.
        viewer.set_replay_mode(False)
        viewer.set_connection_error("Bluetooth link lost")
        self.app.processEvents()
        self.assertTrue(viewer.retry_button.isVisible())
        self.assertLessEqual(self.window.minimumSizeHint().width(), 800)
        self.window.resize(800, 600)
        self.app.processEvents()
        self.assertLessEqual(self.window.width(), 800)

        # On a wide window, the eliding source title shows its full preferred width.
        self.window.resize(1200, 800)
        self.app.processEvents()
        self.assertEqual(viewer.source_label.width(), viewer.source_label.sizeHint().width())

    def test_space_shortcut_toggles_pause_from_active_electrode_detail_without_firing_in_inputs(self):
        viewer = self.viewer
        viewer.toggle_detail(6)
        detail = viewer.details[6]
        self.app.processEvents()

        # Before first sample, Space in ElectrodeDetail cannot pause.
        self.assertFalse(viewer.freeze.isEnabled())
        self.assertFalse(detail._pause_action.isEnabled())
        detail.activateWindow()
        detail.setFocus()
        self.app.processEvents()
        QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertFalse(viewer.freeze.isChecked())

        # Once samples arrive, Space in active ElectrodeDetail toggles pause/resume.
        eeg = np.ones((250, 8), dtype=np.float32) * 12.0
        aux = np.zeros((250, 9), dtype=np.float32)
        aux[:, 7] = np.arange(250)
        aux[:, 8] = 1.0
        self.buffer.step({"eeg": eeg, "telemetry": aux})
        viewer.refresh()
        self.assertTrue(viewer.freeze.isEnabled())
        self.assertTrue(detail._pause_action.isEnabled())

        detail.activateWindow()
        detail.setFocus()
        self.app.processEvents()
        QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertTrue(viewer.freeze.isChecked())
        self.assertEqual(detail._pause_action.text(), "Resume display")

        QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertFalse(viewer.freeze.isChecked())
        self.assertEqual(detail._pause_action.text(), "Pause display")

        # Mouse-clicking a mode segment button in ElectrodeDetail does not swallow Space pause.
        QTest.mouseClick(detail.mode_group.button(0), Qt.MouseButton.LeftButton)
        self.app.processEvents()
        QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertTrue(viewer.freeze.isChecked())
        QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertFalse(viewer.freeze.isChecked())

        # Focused spinbox/lineEdit or combo box guards against Space toggling pause.
        detail.sensitivity.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertFalse(viewer.freeze.isChecked())
        detail._pause_action.trigger()
        self.assertFalse(viewer.freeze.isChecked())

        detail.mode_group.button(1).click()
        detail.analysis_button.setChecked(True)
        self.app.processEvents()
        detail.colormap.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        self.assertTrue(detail.colormap.hasFocus())
        QTest.keyClick(detail.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertFalse(viewer.freeze.isChecked())
        detail._pause_action.trigger()
        self.assertFalse(viewer.freeze.isChecked())
        detail.colormap.hidePopup()
        detail.analysis_button.setChecked(False)

    def test_expired_replay_battery_not_resurrected_on_pause_and_rollback_clears_battery(self):
        viewer = self.viewer
        fixture = Path(view_eeg.__file__).resolve().parent / "fixtures" / "sample_replay_check.gteg"
        self.assertTrue(viewer.gteg_importer.import_file(fixture))
        viewer.gteg_importer.timer.stop()
        self.assertEqual(viewer.battery_text.text(), "87%")

        # Simulate > 10 s of NaN battery during replay so readout expires to '—'.
        nan_eeg = np.ones((10, 8), dtype=np.float32)
        nan_aux = np.zeros((10, 9), dtype=np.float32)
        nan_aux[:, 6] = np.nan
        nan_aux[:, 7] = np.arange(10_000, 10_010)
        nan_aux[:, 8] = 1.0
        self.buffer.step_replay(nan_eeg, nan_aux)
        if self.buffer._battery_scan_time is not None:
            self.buffer._battery_scan_time -= 15.0
        viewer._battery_observed_at -= 15.0
        viewer.refresh(force=True)
        self.assertEqual(viewer.battery_text.text(), "—")
        self.assertIsNone(viewer.battery_icon.value)

        # Pausing and resuming must NOT resurrect the expired 87% battery.
        viewer.freeze.click()
        self.assertEqual(viewer.battery_text.text(), "—")
        self.assertIsNone(viewer.battery_icon.value)
        viewer.refresh(force=True)
        self.assertEqual(viewer.battery_text.text(), "—")
        viewer.freeze.click()
        self.assertEqual(viewer.battery_text.text(), "—")
        self.assertIsNone(viewer.battery_icon.value)

        # Exit replay and verify a live counter rollback to an invalid scan clears battery immediately.
        viewer.gteg_importer.stop_replay()
        viewer.simulated = False
        eeg1 = np.zeros((10, 8), dtype=np.float32)
        aux_ok = np.zeros((10, 9), dtype=np.float32)
        aux_ok[:, 6] = 58.0
        aux_ok[:, 7] = np.arange(100, 110)
        aux_ok[:, 8] = 1.0
        self.buffer.step({"eeg": eeg1, "telemetry": aux_ok})
        viewer.refresh()
        self.assertEqual(viewer.battery_text.text(), "58%")

        aux_rollback = np.zeros((10, 9), dtype=np.float32)
        aux_rollback[:, 6] = np.nan
        aux_rollback[:, 7] = np.arange(1, 11)
        aux_rollback[:, 8] = 0.0
        self.buffer.step({"eeg": eeg1, "telemetry": aux_rollback})
        viewer.refresh()
        self.assertEqual(viewer.battery_text.text(), "—")
        self.assertIsNone(viewer.battery_icon.value)

    def test_second_audit_f02_f14_f15_f18_f21_viewer_regressions(self):
        from types import SimpleNamespace

        viewer = self.viewer

        # F02 GUI: CSV writer footer reflects written scan count and surfaces disk errors
        fake_csv = SimpleNamespace(written_samples=250, error="", file_path="/tmp/session.csv")
        viewer.set_csv_writer(fake_csv)
        self.assertFalse(viewer.csv_status.isHidden())
        self.assertEqual(viewer.csv_status.text(), "CSV · 250 scans")
        self.assertEqual(viewer.csv_status.property("role"), "secondary")
        fake_csv.error = "No space left on device"
        viewer.refresh()
        self.assertEqual(viewer.csv_status.property("role"), "error")
        self.assertIn("CSV error (250 scans saved)", viewer.csv_status.text())
        viewer.set_csv_writer(None)
        self.assertTrue(viewer.csv_status.isHidden())

        # F14: Cooldown-throttled detail window catches up on a later tick with zero new samples
        n0 = 1000
        t0 = np.arange(n0, dtype=np.float64) / 250.0
        sig0 = np.tile((20.0 * np.sin(2.0 * np.pi * 10.0 * t0))[:, None], (1, 8)).astype(np.float32)
        aux0 = np.zeros((n0, 9), dtype=np.float32)
        aux0[:, 7] = np.arange(n0, dtype=np.float32)
        aux0[:, 8] = 1.0
        self.buffer.step({"eeg": sig0, "telemetry": aux0})
        viewer.toggle_detail(6)  # Open Oz
        detail = viewer.details[6]
        self.app.processEvents()
        viewer.refresh(force=True)
        self.assertEqual(detail._last_sample, n0 - 1)

        # Push 10 more samples immediately during the 125 ms analysis cooldown
        sig1 = np.tile(np.full((10, 1), 5.0, dtype=np.float32), (1, 8))
        aux1 = np.zeros((10, 9), dtype=np.float32)
        aux1[:, 7] = np.arange(n0, n0 + 10, dtype=np.float32)
        aux1[:, 8] = 1.0
        self.buffer.step({"eeg": sig1, "telemetry": aux1})
        viewer._analysis_times[6] = view_eeg.monotonic() if hasattr(view_eeg, "monotonic") else detail._last_sample
        from time import monotonic as _mono
        viewer._analysis_times[6] = _mono()
        viewer.refresh()  # Cooldown active -> trace updates, spectral _last_sample still n0 - 1
        self.assertEqual(detail._last_sample, n0 - 1)

        # Advance cooldown (> 0.125 s) WITHOUT pushing any new samples -> spectral view must catch up to n0 + 9!
        viewer._analysis_times[6] = _mono() - 0.5
        viewer.refresh()
        self.assertEqual(detail._last_sample, n0 + 9)

        # F15: Pausing display preserves frozen band-power readings across disconnect & reconnect
        alpha_val_before = detail.band_panel.rows[2].value_label.text()
        self.assertNotEqual(alpha_val_before, "—")
        viewer.freeze.click()
        self.assertTrue(viewer.freeze.isChecked())
        viewer.set_connection_error("Simulated Bluetooth drop")
        self.assertFalse(detail._disconnected)
        self.assertEqual(detail.band_panel.rows[2].value_label.text(), alpha_val_before)
        self.assertIn("Disconnected · Display paused", detail.channel_number.text())
        viewer.set_connection_error("")
        viewer.freeze.click()

        # Direct ElectrodeDetail.set_disconnected(True -> False) also restores band readings from _analysis
        detail.set_disconnected(True)
        self.assertEqual(detail.band_panel.rows[2].value_label.text(), "—")
        detail.set_disconnected(False)
        self.assertEqual(detail.band_panel.rows[2].value_label.text(), alpha_val_before)
        detail.close()

        # F18: Motion neutral pose resets and heading switches across --simulate <-> hardware .gteg replay
        self.assertEqual(viewer.motion_heading.text(), "Simulated motion")
        viewer.motion.neutral = (0.0, 0.0, 1.0)
        fixture = Path(view_eeg.__file__).resolve().parent / "fixtures" / "sample_replay_check.gteg"
        self.assertTrue(viewer.gteg_importer.import_file(fixture))
        viewer.gteg_importer.timer.stop()
        self.assertIsNone(viewer.motion.neutral)
        self.assertEqual(viewer.motion_heading.text(), "Head motion")
        viewer.motion.neutral = (0.1, 0.0, 0.99)
        viewer.gteg_importer.stop_replay()
        self.assertIsNone(viewer.motion.neutral)
        self.assertEqual(viewer.motion_heading.text(), "Simulated motion")

        # F21 GUI: Battery older than 10 s in buffer.battery_status() expires even if aux[6] is finite
        viewer.simulated = False
        aux_stale_batt = np.zeros((4, 9), dtype=np.float32)
        aux_stale_batt[:, 6] = 75.0
        aux_stale_batt[:, 7] = np.arange(2000, 2004, dtype=np.float32)
        aux_stale_batt[:, 8] = 1.0
        self.buffer.step({"eeg": np.zeros((4, 8), dtype=np.float32), "telemetry": aux_stale_batt})
        self.buffer._battery_scan_time -= 12.0
        viewer.refresh(force=True)
        self.assertEqual(viewer.battery_text.text(), "—")


if __name__ == "__main__":
    unittest.main()
