"""Smoke-test plugin loaded by the installed macOS viewer."""

import os
from pathlib import Path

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
        result = Path(os.environ["UNICORN_SMOKE_RESULT"])

        def finish(message):
            # Publish complete evidence even when macOS discards redirected stdout.
            temporary = result.with_suffix(".tmp")
            temporary.write_text(message + "\n", encoding="utf-8")
            temporary.replace(result)
            QCoreApplication.quit()

        def check_window_and_stream():
            if ctx.window.isVisible() and subscription.drain():
                finish(f"Visible viewer received EEG frames ({QGuiApplication.platformName()}).")

        self.create_timer(100, check_window_and_stream)
        QTimer.singleShot(60000, lambda: finish("Timed out waiting for visible window and EEG frames."))


def create_plugin(**kwargs):
    return LaunchProbe()
