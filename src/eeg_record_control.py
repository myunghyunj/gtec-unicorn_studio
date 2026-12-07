"""Recording controls shared by the viewer toolbar and the window lifecycle."""

import logging
import os
from datetime import datetime
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QObject, QStandardPaths, QThread, Signal
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox

from eeg_toolbar import ToolbarButton

_logger = logging.getLogger(__name__)


class _SaveRecording(QThread):
    def __init__(self, recorder, path, overwrite, enrichers, parent, *, end_reason="user_stop", buffer=None):
        super().__init__(parent)
        self.recorder = recorder
        self.path = path
        self.overwrite = overwrite
        self.enrichers = tuple(enrichers)
        self.end_reason = end_reason
        self.buffer = buffer
        self.saved = None
        self.error = ""
        self.enricher_errors = []

    def run(self):
        flush_fn = getattr(self.buffer, "flush_raw_listeners", None) if self.buffer is not None else None
        listeners_drained = True
        if callable(flush_fn):
            try:
                listeners_drained = bool(flush_fn(timeout=5.0))
                if not listeners_drained and self.enrichers:
                    listeners_drained = bool(flush_fn(timeout=5.0))
            except TypeError:
                try:
                    listeners_drained = bool(flush_fn())
                except Exception:
                    _logger.exception("Failed flushing raw listeners before sealing recording")
                    listeners_drained = False
            except Exception:
                _logger.exception("Failed flushing raw listeners before sealing recording")
                listeners_drained = False
        if not listeners_drained and self.enrichers:
            self.enricher_errors.append(
                "Plugin stream listeners did not finish draining before save timeout; plugin telemetry may be incomplete."
            )
        try:
            try:
                saved = self.recorder.stop(
                    path=self.path,
                    overwrite=self.overwrite,
                    end_reason=self.end_reason,
                )
            except TypeError as exc:
                if "end_reason" not in str(exc):
                    raise
                saved = self.recorder.stop(path=self.path, overwrite=self.overwrite)
        except Exception as error:
            self.error = str(error) or type(error).__name__
            return
        for enricher in self.enrichers:
            try:
                enriched = enricher(saved)
                if (
                    saved is not None
                    and isinstance(enriched, (str, os.PathLike))
                    and str(enriched)
                ):
                    candidate = Path(enriched)
                    if candidate.is_file():
                        saved = candidate
                    else:
                        _logger.warning(
                            "Post-save enricher %r returned non-file path %r; keeping %s",
                            enricher, enriched, saved,
                        )
                elif saved is not None and enriched is not None:
                    _logger.warning(
                        "Post-save enricher %r returned invalid path %r; keeping %s",
                        enricher, enriched, saved,
                    )
            except Exception as error:
                # Never mark a completed base .gteg archive as failed after spool cleanup.
                _logger.exception("Post-save enricher %r failed", enricher)
                self.enricher_errors.append(str(error) or type(error).__name__)
        self.saved = saved


class RecordControl(QObject):
    settled = Signal(bool)
    recordingStarted = Signal(object, float)
    recordingSealed = Signal(str)

    def __init__(self, window, recorder, args, buffer=None):
        super().__init__(window)
        self.window = window
        self.recorder = recorder
        self._buffer = buffer
        self.serial = args.serial
        self.source = dict(simulated=args.simulate, test_signal=args.test_signal, serial=args.serial)
        self.button = ToolbarButton("record.circle", "Record EEG")
        self.button.setAccessibleDescription("Save the raw EEG and device channels to a .gteg recording.")
        self.button.clicked.connect(self.activate)
        self.message = QLabel()
        self.message.setProperty("role", "secondary")
        self.message.hide()
        self.worker = None
        self.has_input = False
        self.save_failed = False
        self._choosing_file = False
        self._pending_end_reason = None
        self.last_enricher_warnings = ()
        self._post_save_enrichers = []
        self._show_action("record.circle", "Record EEG")
        self.button.setEnabled(False)

    @property
    def buffer(self):
        if self._buffer is not None:
            return self._buffer
        win_buf = getattr(self.window, "buffer", None)
        if win_buf is not None:
            return win_buf
        central_fn = getattr(self.window, "centralWidget", None)
        if callable(central_fn):
            cw = central_fn()
            cw_buf = getattr(cw, "buffer", None)
            if cw_buf is not None:
                return cw_buf
        return getattr(self.recorder, "_buffer", None) or getattr(self.recorder, "buffer", None)

    @buffer.setter
    def buffer(self, value):
        self._buffer = value

    def register_post_save_enricher(self, enricher):
        """Register ``enricher(saved_path) -> Path | None`` to run on the save worker before ``settled``."""
        if not callable(enricher):
            raise TypeError("Post-save enricher must be callable")
        if enricher not in self._post_save_enrichers:
            self._post_save_enrichers.append(enricher)

    def unregister_post_save_enricher(self, enricher):
        """Unregister a previously registered post-save enricher."""
        self._post_save_enrichers = [fn for fn in self._post_save_enrichers if fn != enricher]

    def _emit_recording_started(self, path):
        """Emit recordingStarted using the recorder's canonical path and start timestamp.

        Emits on the UI thread immediately after ``recorder.start()`` enables
        acquisition-thread capture, so raw listeners on the input thread may
        observe ``recorded_sample_index == 0`` before UI slots run.
        """
        recorded_path = self.recorder.path or Path(path)
        start_mono = getattr(self.recorder, "start_monotonic", None)
        if start_mono is None:
            session = getattr(self.recorder, "_session", None)
            meta = getattr(session, "metadata", None)
            start_mono = meta.get("start_mono_s") if isinstance(meta, dict) else None
        self.recordingStarted.emit(
            Path(recorded_path),
            float(monotonic() if start_mono is None else start_mono),
        )

    def _begin_recording(self, dest, overwrite, *, create_parent=False):
        dest = Path(dest).expanduser().absolute()
        if dest.suffix.lower() != ".gteg":
            self._status("Choose a .gteg file", str(dest))
            return False
        try:
            if create_parent:
                dest.parent.mkdir(parents=True, exist_ok=True)
            source = dict(self.source)
            if not source.get("simulated"):
                buf = self.buffer
                effective_serial = (
                    self.serial
                    or source.get("serial")
                    or (getattr(buf, "device_serial", None) if buf is not None else None)
                )
                if effective_serial is not None:
                    clean_serial = str(effective_serial).strip()
                    if clean_serial:
                        source["serial"] = clean_serial
            self.recorder.start(dest, overwrite=overwrite, **source)
        except (OSError, ValueError, RuntimeError) as error:
            self._status("Couldn’t start recording", str(error))
            return False
        self._pending_end_reason = None
        self.last_enricher_warnings = ()
        recorded_path = self.recorder.path or dest
        self._show_action("stop.fill", "Stop and save recording")
        self._status("Recording", str(recorded_path))
        self.button.setEnabled(True)
        self._emit_recording_started(recorded_path)
        return True

    def start_to(self, path, *, overwrite=True):
        """Programmatically start recording to ``path`` while keeping toolbar and quit-guard state synced."""
        if self.worker or self.recorder.pending or self.save_failed:
            return False
        return self._begin_recording(path, overwrite, create_parent=True)

    def _show_action(self, symbol, title):
        self.button.set_symbol(symbol)
        self.button.setAccessibleName(title)
        self.button.setToolTip(title)

    def _status(self, title, detail=""):
        self.message.setText(title)
        self.message.setToolTip(detail)
        self.message.setAccessibleDescription(detail)
        self.message.setVisible(bool(title))

    def choose_file(self):
        dialog = QFileDialog(self.window, "Save EEG recording")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setOption(QFileDialog.Option.DontConfirmOverwrite, True)
        dialog.setFileMode(QFileDialog.FileMode.AnyFile)
        dialog.setDefaultSuffix("gteg")
        dialog.setNameFilter("EEG session (*.gteg)")
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        dialog.setDirectory(folder)
        prefix = "Unicorn-Simulation" if self.source['simulated'] else "Unicorn-EEG"
        dialog.selectFile(f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}.gteg")
        if not dialog.exec():
            return None
        files = dialog.selectedFiles()
        return Path(files[0]) if files and files[0] else None

    def activate(self):
        if self.worker or self._choosing_file:
            return
        if self.recorder.pending and not self.save_failed:
            self.finish()
            return
        if not (self.save_failed or self.has_input):
            return
        retrying = self.save_failed
        self._choosing_file = True
        try:
            path = self.choose_file()
            if path is None:
                return
            path = Path(path).expanduser().absolute()
            if self.worker or retrying != self.save_failed:
                return
            if not retrying and (self.recorder.pending or not self.has_input):
                return
            if path.suffix.lower() != '.gteg':
                self._status("Choose a .gteg file", str(path))
                return
            if path.is_dir():
                title = "Save failed · choose a new file" if retrying else "Couldn’t start recording"
                self._status(title, f"Recording path is a directory: {path}")
                return
            # A file can appear while the chooser is closing or later during acquisition.
            # Only an explicit Replace response grants permission to overwrite it.
            overwrite = False
            if os.path.lexists(path):
                choice = QMessageBox.question(self.window, "Replace recording?",
                                              f"Replace “{path.name}” when saving this recording?",
                                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                              QMessageBox.StandardButton.No)
                if choice != QMessageBox.StandardButton.Yes:
                    return
                overwrite = True
                if self.worker or retrying != self.save_failed:
                    return
                if not retrying and (self.recorder.pending or not self.has_input):
                    return
        finally:
            self._choosing_file = False
        if retrying:
            if self.recorder.pending:
                self.finish(path, overwrite, reason=self._pending_end_reason or "user_stop")
            return
        self._begin_recording(path, overwrite)

    def set_input_available(self, available):
        self.has_input = bool(available)
        if self.recorder.error and not self.worker and not self.save_failed:
            self.finish()
        self.button.setEnabled(self.worker is None and (self.has_input or self.recorder.pending))

    def finish(self, path=None, overwrite=False, reason="user_stop"):
        if self.worker or not self.recorder.pending:
            return
        req_reason = str(reason).strip() if reason is not None else ""
        if req_reason and req_reason != "user_stop":
            effective_reason = req_reason
        else:
            effective_reason = self._pending_end_reason or req_reason or "user_stop"
        self._pending_end_reason = effective_reason
        try:
            self.recorder.seal(end_reason=effective_reason)
        except TypeError:
            self.recorder.seal()
        self.recordingSealed.emit(effective_reason)
        self.worker = _SaveRecording(
            self.recorder,
            path,
            overwrite,
            self._post_save_enrichers,
            self,
            end_reason=effective_reason,
            buffer=self.buffer,
        )
        self.worker.finished.connect(self._finished)
        self.button.setEnabled(False)
        self._status("Saving…")
        self.worker.start()

    def _finished(self):
        worker = self.worker
        self.worker = None
        self.save_failed = bool(worker.error)
        self.last_enricher_warnings = tuple(worker.enricher_errors)
        if self.save_failed:
            self._show_action("record.circle", "Save recording as…")
            self._status("Save failed · choose a new file", worker.error)
        else:
            self._pending_end_reason = None
            self._show_action("record.circle", "Record EEG")
            if self.recorder.last_end_reason:
                title = "Recording ended early"
                detail = self.recorder.last_end_reason
                if worker.saved:
                    detail += f"\nSaved to {worker.saved}"
            else:
                title = "Recording saved" if worker.saved else "No samples recorded"
                detail = str(worker.saved or "")
            if worker.enricher_errors:
                note = "Plugin post-save warning: " + "; ".join(worker.enricher_errors)
                detail = f"{detail}\n{note}" if detail else note
            self._status(title, detail)
        self.set_input_available(self.has_input)
        worker.deleteLater()
        self.settled.emit(not self.save_failed)
