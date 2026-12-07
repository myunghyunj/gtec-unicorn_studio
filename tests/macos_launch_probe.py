"""Smoke-test plugin loaded by the installed macOS viewer."""

from PySide6.QtCore import QCoreApplication, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget
from eeg_plugin_sdk import BaseViewerPlugin

PLUGIN_MANIFEST = {"id": "launch_probe", "name": "Launch Probe"}


class LaunchProbe(BaseViewerPlugin):
    def create_widget(self, ctx):
        return QWidget()

    def on_mount(self, ctx):
        subscription = self.subscribe_raw_stream()

        def check_window_and_stream():
            if ctx.window.isVisible() and subscription.drain():
                platform = QGuiApplication.platformName()
                print(f"Installed viewer displayed the window and received EEG frames ({platform}).", flush=True)
                QCoreApplication.quit()

        self.create_timer(100, check_window_and_stream)
        QTimer.singleShot(60000, QCoreApplication.quit)


def create_plugin(**kwargs):
    return LaunchProbe()
