"""Exercise g.Pype's HybridBlack read failure and Qt lifecycle with a fake device."""

import io
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


def run_viewer_case(operation):
    # Use a separate process per case: the application and the vendor's pipeline
    # registry own process-global state through the end of the Qt event loop.
    import numpy as np
    import eeg_window
    import eeg_recording
    import view_eeg
    from PySide6.QtCore import QCoreApplication, QSettings, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    work = tempfile.TemporaryDirectory()
    saved = Path(work.name) / "recording.gteg"
    new_path = Path(work.name) / "recovered.gteg"
    preferences = QSettings(str(Path(work.name) / "viewer.ini"), QSettings.Format.IniFormat)
    state = {"samples": 0, "done": False, "closed_with_qt": False}
    device = MagicMock()
    device.serial_number = "synthetic"
    device.last_stream_error = None
    device.get_stream_status.return_value = SimpleNamespace(available_scans=0)

    def read(n, out):
        time.sleep(0.04)
        if operation == "retry" and state["samples"] >= 40:
            raise OSError("Synthetic Bluetooth read failure")
        first = state["samples"]
        out.fill(0)
        out[:, 15] = np.arange(first, first + n)
        out[:, 16] = 1
        state["samples"] += n
        return out

    def release():
        # A native close may need an IOBluetooth callback on the main thread.
        serviced = threading.Event()
        QTimer.singleShot(0, QCoreApplication.instance(), serviced.set)
        state["closed_with_qt"] = serviced.wait(2)

    device.get_data.side_effect = read
    device.close.side_effect = release
    original_build = view_eeg.build_pipeline
    original_write = eeg_recording.write_gteg
    original_open = Path.open

    def archive(*args, **kwargs):
        if operation == "quit-save-as" and "archive_failed" not in state:
            state["archive_failed"] = True
            raise OSError("Synthetic full archive volume")
        return original_write(*args, **kwargs)

    @contextmanager
    def broken_spool(file):
        def fail_write(data):
            state["spool_failed"] = True
            raise OSError("Synthetic full spool volume")
        with file:
            yield SimpleNamespace(write=fail_write)

    def open_file(path, mode="r", *args, **kwargs):
        file = original_open(path, mode, *args, **kwargs)
        if operation == "quit-save-as" and path.name == "raw-f32.bin" and mode in ("ab", "wb"):
            return broken_spool(file)
        return file

    def build(args):
        app, pipeline = original_build(args)
        viewer = app.viewer
        timer = QTimer(app.window)
        timeout = QTimer(app.window)
        timeout.setSingleShot(True)
        timeout.timeout.connect(lambda: QCoreApplication.exit(77))
        timeout.start(10000)

        def poll():
            if state["done"]:
                return
            samples = len(viewer.buffer.raw_snapshot(1))
            if operation in ("quit-recording", "quit-save-as") and samples:
                if not viewer.buffer.recorder.pending:
                    viewer.buffer.recorder.start(saved, simulated=True)
                elif viewer.buffer.recorder.sample_count and "quit_requested" not in state:
                    state["quit_requested"] = True
                    if operation == "quit-recording":
                        state["done"] = True
                    QCoreApplication.quit()
                elif operation == "quit-save-as" and viewer.recording.save_failed:
                    state["available_after_failure"] = (
                        app.window.isVisible() and viewer.record_button.isEnabled()
                        and "Save recording as" in viewer.record_button.accessibleName()
                    )
                    state["accepted"] = viewer.buffer.recorder.sample_count
                    state["retention_message"] = viewer.buffer.recorder.error
                    viewer.recording.choose_file = lambda: new_path
                    state["done"] = True
                    viewer.record_button.click()
            if operation == "close" and samples:
                state["done"] = True
                app.window.close()
            if operation == "retry" and viewer.connection_error:
                if "error_seen" not in state:
                    state["error_seen"] = time.monotonic()
                    return
                if time.monotonic() - state["error_seen"] < 0.12:
                    return
                state["message"] = viewer.connection_error
                state["visible_error_boxes"] = [
                    widget.windowTitle() for widget in QApplication.topLevelWidgets()
                    if isinstance(widget, QMessageBox) and widget.isVisible()
                ]
                state["retry_visible"] = viewer.retry_button.isVisible()
                state["done"] = True
                viewer.retry_button.click()

        timer.timeout.connect(poll)
        timer.start(20)
        return app, pipeline

    def connect(node):
        # Replace only the device handle. g.Pype's real reader, monitor,
        # terminal error log, stop/close and GUI relay run unmodified.
        node._device = device

    def verify_restart(path, args):
        assert path == sys.executable
        assert args == [sys.executable, "view_eeg.py", "--serial", "synthetic"]
        assert state["closed_with_qt"]
        state["restarted"] = True

    with (patch.object(view_eeg.gp.HybridBlack, "_connect", connect),
          patch.object(view_eeg, "build_pipeline", build),
          patch.object(view_eeg.os, "execv", verify_restart),
          patch.object(eeg_window, "QSettings", return_value=preferences),
          patch.object(eeg_recording, "write_gteg", archive),
          patch.object(Path, "open", open_file),
          patch.object(sys, "argv", ["view_eeg.py", "--serial", "synthetic"])):
        result = view_eeg.main()
    assert result == 0
    assert state["done"], "Viewer did not reach the selected close or retry path"
    assert state["closed_with_qt"], "The main thread stopped servicing device close"
    assert device.close.call_count == 1
    if operation == "retry":
        assert "Synthetic Bluetooth read failure" in state["message"]
        assert not state["visible_error_boxes"], state["visible_error_boxes"]
        assert state["retry_visible"] and state["restarted"]
    if operation == "quit-recording":
        from gteg_format import read_gteg
        assert read_gteg(saved).sample_count > 0
    if operation == "quit-save-as":
        from gteg_format import read_gteg
        assert state["spool_failed"] and state["archive_failed"]
        assert state["available_after_failure"] and not saved.exists()
        assert "remain only in memory" in state["retention_message"]
        assert read_gteg(new_path).sample_count == state["accepted"] > 0
    work.cleanup()


class DisconnectTest(unittest.TestCase):
    def test_brief_signal_gap_retains_battery_and_reports_actual_missing_samples(self):
        import numpy as np
        import view_eeg
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication, QMainWindow
        from eeg_stream import DisplaySink
        from eeg_window import ViewerWindow

        app = QApplication.instance() or QApplication([])
        host = QMainWindow()
        self.addCleanup(host.close)
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "test.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                sink = DisplaySink(3)
                viewer = ViewerWindow(host, view_eeg.parse_args([]), sink)
            viewer.timer.stop()
            host.show()
            app.processEvents()

            eeg = np.ones((25, 8), dtype=np.float32)
            eeg[0, 0] = np.nan
            telemetry = np.zeros((25, 9), dtype=np.float32)
            telemetry[:, 6] = 60
            telemetry[:, 7] = np.arange(1, 26)
            telemetry[:15, 8] = 1
            sink.step({"eeg": eeg, "telemetry": telemetry})
            viewer._update_device_readings(telemetry[14], 0., 10., True)
            viewer._update_device_readings(telemetry[-1], 0., 12.0, False)
            self.assertEqual(viewer.battery_text.text(), "60%")
            self.assertEqual(viewer.health.text(), "Missing EEG · 10/25 samples")
            viewer._update_device_readings(telemetry[-1], 0., 20.1, False)
            self.assertEqual(viewer.battery_text.text(), "—")
            viewer._update_device_readings(telemetry[14], 0., 21., True)
            viewer.connection_error = "Disconnected"
            viewer._update_device_readings(telemetry[14], 0., 21.1, False)
            self.assertEqual(viewer.battery_text.text(), "—")
            self.assertFalse(viewer.health.isVisible())

    def test_set_connection_error_none_and_plugin_exception_still_finishes_recording(self):
        import view_eeg
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication, QMainWindow
        from eeg_stream import DisplaySink
        from eeg_window import ViewerWindow

        app = QApplication.instance() or QApplication([])
        host = QMainWindow()
        self.addCleanup(host.close)
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "test.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                sink = DisplaySink(3)
                viewer = ViewerWindow(host, view_eeg.parse_args([]), sink)
            viewer.timer.stop()
            host.show()
            app.processEvents()

            viewer.set_connection_error(None)
            self.assertEqual(viewer.connection_error, "")
            self.assertFalse(viewer.retry_button.isVisible())
            self.assertFalse(viewer.simulation_action.isVisible())
            self.assertNotEqual(viewer.stream.text(), "Disconnected")

            stderr = io.StringIO()
            with patch.object(type(sink.recorder), "recording", new=property(lambda _: True)), \
                    patch.object(viewer.plugin_host, "notify_connection_error", side_effect=RuntimeError("notify fail")), \
                    patch.object(viewer.recording, "finish") as finish, \
                    patch.object(sys, "stderr", stderr):
                viewer.set_connection_error("Lost headset")
            finish.assert_called_once_with(reason="headset_disconnected")
            self.assertIn("notify fail", stderr.getvalue())
            self.assertEqual(viewer.stream.text(), "Disconnected")
            self.assertEqual(viewer.stream.toolTip(), "Headset disconnected: Lost headset")
            viewer.refresh()
            self.assertEqual(viewer.stream.toolTip(), "Headset disconnected: Lost headset")

            # Legacy RecordControl.finish() without `reason` kwarg still succeeds via TypeError fallback.
            legacy_calls = []

            def legacy_finish():
                legacy_calls.append(True)

            with patch.object(type(sink.recorder), "recording", new=property(lambda _: True)), \
                    patch.object(viewer.recording, "finish", side_effect=legacy_finish):
                viewer.set_connection_error("BT link timeout")
            self.assertEqual(legacy_calls, [True])
            self.assertEqual(viewer.stream.toolTip(), "Headset disconnected: BT link timeout")

            # Closing window while recording passes reason="window_close".
            from PySide6.QtCore import QEvent
            with patch.object(type(sink.recorder), "pending", new=property(lambda _: True)), \
                    patch.object(viewer.recording, "save_failed", False), \
                    patch.object(viewer.recording, "finish") as finish_close:
                QApplication.sendEvent(host, QEvent(QEvent.Type.Close))
            finish_close.assert_called_once_with(reason="window_close")

    def test_sustained_live_stall_surfaces_recovery_actions_and_hides_when_resumed_or_simulated(self):
        import numpy as np
        import view_eeg
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication, QMainWindow
        from eeg_stream import DisplaySink
        import eeg_window
        from eeg_window import STALL_RECOVERY_SECONDS, ViewerWindow

        self.assertEqual(STALL_RECOVERY_SECONDS, 8.0)
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "stall.ini"), QSettings.Format.IniFormat)
            clock = patch("eeg_window.monotonic", return_value=100.0)
            with clock as mock_clock, \
                    patch("eeg_stream.monotonic", new=mock_clock), \
                    patch("eeg_window.QSettings", return_value=prefs):
                host = QMainWindow()
                self.addCleanup(host.close)
                sink = DisplaySink(5)
                viewer = ViewerWindow(host, view_eeg.parse_args([]), sink)
                viewer.timer.stop()
                host.show()
                app.processEvents()

                def push(first):
                    eeg = np.ones((10, 8), dtype=np.float32)
                    aux = np.zeros((10, 9), dtype=np.float32)
                    aux[:, 7] = first + np.arange(10)
                    aux[:, 8] = 1.0
                    sink.step({"eeg": eeg, "telemetry": aux})

                push(0)
                viewer.refresh()
                self.assertEqual(viewer.stream.text(), "Online")
                self.assertFalse(viewer.retry_button.isVisible())
                self.assertFalse(viewer.simulation_action.isVisible())

                # Brief offline blip (<= 8 s) shows Offline but keeps recovery controls hidden.
                mock_clock.return_value = 103.5
                viewer.refresh()
                self.assertEqual(viewer.stream.text(), "Offline")
                self.assertFalse(viewer.retry_button.isVisible())
                self.assertFalse(viewer.simulation_action.isVisible())

                # Sustained stall (> 8 s) surfaces Reconnect and Open simulation cleanly.
                mock_clock.return_value = 100.0 + STALL_RECOVERY_SECONDS + 0.5
                viewer.refresh()
                self.assertEqual(viewer.stream.text(), "Offline")
                self.assertTrue(viewer.retry_button.isVisible())
                self.assertTrue(viewer.simulation_action.isVisible())
                self.assertIn("Reconnect", viewer.stream.toolTip())

                # Simulated mode or replay mode must not show live stall recovery controls.
                viewer.set_replay_mode(True, detail="replay.gteg")
                self.assertFalse(viewer.retry_button.isVisible())
                self.assertFalse(viewer.simulation_action.isVisible())
                viewer.set_replay_mode(False)

                viewer.simulated = True
                viewer.refresh()
                self.assertFalse(viewer.retry_button.isVisible())
                self.assertFalse(viewer.simulation_action.isVisible())
                viewer.simulated = False
                viewer.refresh()
                self.assertTrue(viewer.retry_button.isVisible())

                # Fresh samples hide recovery controls again.
                mock_clock.return_value = 110.0
                push(10)
                viewer.refresh()
                self.assertEqual(viewer.stream.text(), "Online")
                self.assertFalse(viewer.retry_button.isVisible())
                self.assertFalse(viewer.simulation_action.isVisible())

    def test_minimized_window_skips_device_quality_raw_snapshot(self):
        import numpy as np
        import view_eeg
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication, QMainWindow
        from eeg_stream import DisplaySink
        from eeg_window import ViewerWindow

        app = QApplication.instance() or QApplication([])
        host = QMainWindow()
        self.addCleanup(host.close)
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "test.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                sink = DisplaySink(3)
                viewer = ViewerWindow(host, view_eeg.parse_args([]), sink)
            viewer.timer.stop()
            host.show()
            app.processEvents()

            telemetry = np.zeros(9, dtype=np.float32)
            telemetry[8] = 1
            with patch.object(host, "isMinimized", return_value=True), \
                    patch.object(sink, "raw_snapshot", wraps=sink.raw_snapshot) as snap:
                viewer._update_device_readings(telemetry, 0.0, 100.0, True)
                snap.assert_not_called()
            with patch.object(host, "isMinimized", return_value=False), \
                    patch.object(sink, "raw_snapshot", wraps=sink.raw_snapshot) as snap:
                viewer._update_device_readings(telemetry, 0.0, 102.0, True)
                snap.assert_called_once_with(2.0)

    def test_driver_read_failure_stays_inline_and_retry_closes_first(self):
        self.run_case("retry")

    def test_close_while_live_services_native_teardown(self):
        self.run_case("close")

    def test_application_quit_saves_pending_raw_recording(self):
        self.run_case("quit-recording")

    def test_application_quit_keeps_save_as_available_after_spool_and_archive_fail(self):
        self.run_case("quit-save-as")

    def run_case(self, operation):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-m", "tests.test_eeg_disconnect", "--exercise", operation],
            cwd=root, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_other_failures_retain_vendor_diagnostics(self):
        import view_eeg
        from gtec_unicorn.exceptions import DeviceError, ErrorCode

        writer_error = {"source": {"class_name": "CsvWriter"}, "message": "Disk is full"}
        setup_error = {"source": {}, "message": "Invalid recording configuration"}
        fake_app = object.__new__(view_eeg.ViewerApp)
        with patch.object(view_eeg.gp.MainApp, "_show_failure") as present:
            fake_app._show_failure(writer_error)
            fake_app._show_failure(setup_error)
        self.assertEqual([call.args[0] for call in present.call_args_list], [writer_error, setup_error])
        self.assertFalse(view_eeg.headset_open_failed(DeviceError(ErrorCode.INVALID_CONFIGURATION)))
        self.assertTrue(view_eeg.headset_open_failed(DeviceError(ErrorCode.OPEN_DEVICE_FAILED)))


if __name__ == "__main__" and sys.argv[1:2] == ["--exercise"]:
    run_viewer_case(sys.argv[2])
elif __name__ == "__main__":
    unittest.main()
