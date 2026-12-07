"""Record and status integration on simulated Qt windows, independent of Bluetooth."""

import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import view_eeg
import numpy as np
from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

from eeg_record_control import RecordControl
from eeg_stream import DisplaySink
from eeg_window import ViewerWindow
from gteg_format import read_gteg


class RecordToolbarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        settings = QSettings(str(self.folder / 'prefs.ini'), QSettings.Format.IniFormat)
        self.enterContext(patch('eeg_window.QSettings', return_value=settings))
        self.window = QMainWindow()
        self.sink = DisplaySink(6)
        self.viewer = ViewerWindow(self.window, view_eeg.parse_args(['--simulate']), self.sink)
        self.viewer.timer.stop()
        self.window.show()
        self.path = self.folder / 'session.gteg'
        self.enterContext(patch.object(self.viewer.recording, 'choose_file', return_value=self.path))
        self.addCleanup(self.dispose)

    def dispose(self):
        self.wait_for_save()
        if self.sink.recorder.pending:
            self.sink.recorder.stop(self.folder / 'cleanup.gteg')
        self.window.close()
        self.window.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def feed(self, start):
        eeg = np.arange(start * 8, (start + 10) * 8, dtype=np.float32).reshape(10, 8)
        aux = np.ones((10, 9), dtype=np.float32)
        aux[:, 7] = np.arange(start, start + 10)
        aux[4, 8] = 0
        self.sink.step({'eeg': eeg, 'telemetry': aux})
        self.viewer.refresh()
        return np.column_stack((eeg, aux))

    def wait_for_save(self):
        deadline = monotonic() + 5
        while self.viewer.recording.worker and monotonic() < deadline:
            QTest.qWait(20)
        self.assertIsNone(self.viewer.recording.worker)
        self.app.processEvents()

    def test_red_record_saves_all_frames_while_display_is_paused(self):
        record = self.viewer.record_button
        self.assertFalse(record.isEnabled())
        self.feed(0)
        self.assertEqual(self.viewer.stream.text(), 'Simulation')
        self.assertEqual(record.symbol, 'record.circle')
        with patch.object(self.viewer.recording, 'choose_file', return_value=None):
            record.click()
        self.assertFalse(self.sink.recorder.pending)
        record.click()
        self.assertEqual(record.symbol, 'stop.fill')
        self.viewer.freeze.click()
        frames = [self.feed(i) for i in (10, 20, 30)]
        record.click()
        self.feed(40)
        self.wait_for_save()
        session = read_gteg(self.path, verify_checksums=True)
        np.testing.assert_equal(session.raw_eeg, np.concatenate(frames))
        self.assertEqual(session.source_mode, 'synthetic_test')
        self.assertEqual(record.accessibleName(), 'Record EEG')

    def test_disconnect_badge_and_window_close_preserve_pending_data(self):
        self.viewer.simulated = False  # Exercise real device presentation with fixture data.
        self.feed(0)
        for mode in ('dark', 'light'):
            self.viewer.set_appearance_mode(mode)
            self.assertEqual((self.viewer.stream.text(), self.viewer.stream.property('tone')), ('Online', 'online'))
        self.viewer.record_button.click()
        expected = self.feed(10)
        self.viewer.inspector_button.click()
        self.viewer.set_connection_error('Test driver loss')
        self.assertEqual((self.viewer.stream.text(), self.viewer.stream.property('tone')), ('Disconnected', 'offline'))
        self.assertTrue(self.viewer.retry_button.isVisible())
        self.assertFalse(self.viewer.inspector.isVisible())
        self.window.close()
        self.wait_for_save()
        self.assertFalse(self.window.isVisible())
        np.testing.assert_equal(read_gteg(self.path).raw_eeg, expected)

    def test_failed_save_allows_new_destination_after_disconnect(self):
        self.feed(0)
        self.viewer.record_button.click()
        expected = self.feed(10)
        with patch('eeg_recording.write_gteg', side_effect=OSError('storage full')):
            self.viewer.set_connection_error('Test driver loss')
            self.wait_for_save()
        self.assertTrue(self.sink.recorder.pending)
        self.assertTrue(self.viewer.record_button.isEnabled())
        self.assertFalse(self.viewer.retry_button.isEnabled())
        recovered = self.folder / 'recovered.gteg'
        with patch.object(self.viewer.recording, 'choose_file', return_value=recovered):
            self.viewer.record_button.click()
        self.wait_for_save()
        self.assertTrue(self.viewer.retry_button.isEnabled())
        np.testing.assert_equal(read_gteg(recovered).raw_eeg, expected)

    def test_file_appearing_during_save_dialog_requires_explicit_replacement(self):
        self.feed(0)
        def race():
            self.path.write_bytes(b'concurrent writer')
            return self.path
        with patch.object(self.viewer.recording, 'choose_file', side_effect=race), \
             patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as confirm:
            self.viewer.record_button.click()
        confirm.assert_called_once()
        self.assertFalse(self.sink.recorder.pending)
        self.assertEqual(self.path.read_bytes(), b'concurrent writer')

    def test_spool_failure_before_first_frame_is_visible(self):
        self.feed(0)
        original_open = Path.open
        def fail_spool(path, mode='r', *args, **kwargs):
            if path.name == 'raw-f32.bin' and mode == 'ab':
                raise OSError('test disk offline')
            return original_open(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', fail_spool):
            self.viewer.record_button.click()
            deadline = monotonic() + 3
            while not self.sink.recorder.error and monotonic() < deadline:
                QTest.qWait(15)
            self.viewer.refresh()
            self.wait_for_save()
        self.assertFalse(self.path.exists())
        self.assertEqual(self.viewer.recording.message.text(), 'Recording ended early')
        self.assertIn('test disk offline', self.viewer.recording.message.toolTip())

    def test_start_to_and_post_save_enricher_hooks(self):
        self.feed(0)
        started_events = []
        enriched_calls = []
        settled_events = []
        self.viewer.recording.recordingStarted.connect(
            lambda p, mono: started_events.append((Path(p), mono))
        )

        def enricher(saved_path):
            enriched_calls.append(saved_path)
            return saved_path

        self.viewer.recording.register_post_save_enricher(enricher)
        self.viewer.recording.settled.connect(
            lambda ok: settled_events.append((ok, len(enriched_calls)))
        )

        target = self.folder / 'hooked_session.gteg'
        self.assertTrue(self.viewer.recording.start_to(target, overwrite=True))
        self.assertEqual(len(started_events), 1)
        self.assertEqual(started_events[0][0], target)
        self.assertEqual(self.viewer.record_button.symbol, 'stop.fill')
        self.feed(10)
        self.viewer.recording.finish()
        self.wait_for_save()

        self.assertEqual(enriched_calls, [target])
        self.assertEqual(settled_events, [(True, 1)])  # Enricher ran BEFORE settled emitted
        self.viewer.recording.unregister_post_save_enricher(enricher)

    def test_start_to_normalizes_tilde_catches_mkdir_error_and_emits_canonical_metadata(self):
        self.feed(0)
        started_events = []
        self.viewer.recording.recordingStarted.connect(
            lambda p, mono: started_events.append((p, mono))
        )

        # Parent path blocked by an existing regular file must return False instead of crashing.
        blocker = self.folder / 'not_a_dir'
        blocker.write_bytes(b'file')
        self.assertFalse(self.viewer.recording.start_to(blocker / 'blocked.gteg', overwrite=True))
        self.assertEqual(self.viewer.recording.message.text(), 'Couldn’t start recording')
        self.assertFalse(self.sink.recorder.pending)

        # Existing .gteg directory must be rejected cleanly.
        dir_target = self.folder / 'as_dir.gteg'
        dir_target.mkdir()
        self.assertFalse(self.viewer.recording.start_to(dir_target, overwrite=True))
        self.assertFalse(self.sink.recorder.pending)

        # ~/ path expands via HOME/USERPROFILE without creating a literal '~' directory in CWD.
        fake_home = (self.folder / 'fake_home').resolve()
        fake_home.mkdir()
        with patch.dict(os.environ, {'HOME': str(fake_home), 'USERPROFILE': str(fake_home)}):
            self.assertTrue(self.viewer.recording.start_to('~/nested/session.gteg', overwrite=True))
        expected_dest = (fake_home / 'nested' / 'session.gteg').resolve()
        self.assertEqual(len(started_events), 1)
        self.assertEqual(started_events[0][0].resolve(), expected_dest)
        self.assertEqual(started_events[0][1], self.sink.recorder.start_monotonic)
        self.assertEqual(self.sink.recorder.path.resolve(), expected_dest)
        self.viewer.recording.finish()
        self.wait_for_save()

    def test_post_save_enricher_handles_zero_samples_bad_returns_and_isolated_errors(self):
        self.feed(0)
        zero_calls = []
        self.viewer.recording.register_post_save_enricher(lambda saved: zero_calls.append(saved))
        zero_path = self.folder / 'empty.gteg'
        self.assertTrue(self.viewer.recording.start_to(zero_path, overwrite=True))
        self.viewer.recording.finish()
        self.wait_for_save()
        self.assertEqual(zero_calls, [None])
        self.viewer.recording._post_save_enrichers.clear()

        seen = []
        settled = []
        self.viewer.recording.settled.connect(settled.append)

        def bad_empty_return(saved):
            seen.append(('empty', saved))
            return ''

        def bad_missing_return(saved):
            seen.append(('missing', saved))
            return self.folder / 'does_not_exist.gteg'

        def failing_enricher(saved):
            seen.append(('fail', saved))
            raise RuntimeError('enricher exploded')

        def trailing_enricher(saved):
            seen.append(('trailing', saved))
            return saved

        for fn in (bad_empty_return, bad_missing_return, failing_enricher, trailing_enricher):
            self.viewer.recording.register_post_save_enricher(fn)

        target = self.folder / 'enriched_guard.gteg'
        self.assertTrue(self.viewer.recording.start_to(target, overwrite=True))
        self.feed(10)
        with self.assertLogs('eeg_record_control', level=logging.WARNING) as logs:
            self.viewer.recording.finish()
            self.wait_for_save()

        self.assertEqual(settled, [True])
        self.assertFalse(self.viewer.recording.save_failed)
        self.assertEqual(self.viewer.recording.message.text(), 'Recording saved')
        self.assertIn(str(target), self.viewer.recording.message.toolTip())
        self.assertIn('enricher exploded', self.viewer.recording.message.toolTip())
        self.assertEqual(seen, [
            ('empty', target),
            ('missing', target),
            ('fail', target),
            ('trailing', target),
        ])
        self.assertTrue(any('enricher exploded' in rec.getMessage() or rec.exc_info for rec in logs.records))
        self.assertEqual(read_gteg(target).sample_count, 10)

    def test_activate_guards_modal_reentrancy_state_drift_broken_symlink_and_empty_selection(self):
        self.feed(0)

        # 1. Re-entrant activate() and concurrent start_to() during choose_file() must not clobber active recording.
        other = self.folder / 'concurrent.gteg'
        reentrant_called = []

        def concurrent_choose():
            # Re-entrant click while chooser is open is ignored.
            self.viewer.recording.activate()
            reentrant_called.append(True)
            # Another caller starts recording while dialog is open.
            self.assertTrue(self.viewer.recording.start_to(other, overwrite=True))
            return self.path

        with patch.object(self.viewer.recording, 'choose_file', side_effect=concurrent_choose):
            self.viewer.recording.activate()
        self.assertEqual(reentrant_called, [True])
        self.assertTrue(self.sink.recorder.pending)
        self.assertEqual(self.sink.recorder.path, other)
        self.assertEqual(self.viewer.recording.message.text(), 'Recording')
        self.viewer.recording.finish()
        self.wait_for_save()

        # 2. Broken symlink at destination triggers Replace prompt via os.path.lexists.
        broken = self.folder / 'broken_link.gteg'
        broken.symlink_to(self.folder / 'missing_target.gteg')
        with patch.object(self.viewer.recording, 'choose_file', return_value=broken), \
             patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as confirm:
            self.viewer.recording.activate()
        confirm.assert_called_once()
        self.assertFalse(self.sink.recorder.pending)

        # 3. Existing directory ending in .gteg is rejected before asking to replace.
        dir_dest = self.folder / 'dir_dest.gteg'
        dir_dest.mkdir()
        with patch.object(self.viewer.recording, 'choose_file', return_value=dir_dest), \
             patch.object(QMessageBox, 'question') as confirm_dir:
            self.viewer.recording.activate()
        confirm_dir.assert_not_called()
        self.assertFalse(self.sink.recorder.pending)

        # 4. State drift (save_failed flips during choose_file) aborts cleanly.
        def flip_save_failed():
            self.viewer.recording.save_failed = True
            return self.path

        with patch.object(self.viewer.recording, 'choose_file', side_effect=flip_save_failed):
            self.viewer.recording.activate()
        self.assertFalse(self.sink.recorder.pending)
        self.viewer.recording.save_failed = False

        # 5. Empty dialog.selectedFiles() returns None without IndexError.
        with patch.object(QFileDialog, 'exec', return_value=1), \
             patch.object(QFileDialog, 'selectedFiles', return_value=[]):
            self.assertIsNone(RecordControl.choose_file(self.viewer.recording))

    def test_auto_selected_device_serial_propagates_to_recorded_manifest(self):
        # Non-simulated viewer without explicit --serial resolves buffer.device_serial
        live_win = QMainWindow()
        live_sink = DisplaySink(6)
        live_sink.device_serial = 'UN-AUTO.12.34'
        settings = QSettings(str(self.folder / 'live_prefs.ini'), QSettings.Format.IniFormat)
        with patch('eeg_window.QSettings', return_value=settings):
            live_viewer = ViewerWindow(live_win, view_eeg.parse_args([]), live_sink)
            live_viewer.timer.stop()
            try:
                target = self.folder / 'auto_serial.gteg'
                self.assertTrue(live_viewer.recording.start_to(target, overwrite=True))
                eeg = np.zeros((10, 8), dtype=np.float32)
                aux = np.ones((10, 9), dtype=np.float32)
                aux[:, 7] = np.arange(1, 11, dtype=np.float32)
                live_sink.step({'eeg': eeg, 'telemetry': aux})
                live_viewer.recording.finish(reason='user_stop')
                deadline = monotonic() + 5
                while live_viewer.recording.worker and monotonic() < deadline:
                    QTest.qWait(20)
                self.app.processEvents()
                sess = read_gteg(target, verify_checksums=True)
                self.assertEqual(sess.manifest['device']['serial'], 'UN-AUTO.12.34')
                self.assertEqual(sess.manifest['recording_end_reason'], 'user_stop')
            finally:
                live_win.close()
                live_win.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_finish_calls_flush_raw_listeners_before_stop_and_persists_end_reason(self):
        self.feed(0)
        order = []
        orig_stop = self.sink.recorder.stop

        def tracking_flush():
            order.append('flush')

        def tracking_stop(*args, **kwargs):
            order.append(('stop', kwargs.get('end_reason')))
            return orig_stop(*args, **kwargs)

        target = self.folder / 'flushed_reason.gteg'
        self.assertTrue(self.viewer.recording.start_to(target, overwrite=True))
        self.feed(10)
        with patch.object(self.sink, 'flush_raw_listeners', side_effect=tracking_flush, create=True), \
             patch.object(self.sink.recorder, 'stop', side_effect=tracking_stop):
            self.viewer.recording.finish(reason='headset_disconnected')
            self.wait_for_save()

        self.assertEqual(order, ['flush', ('stop', 'headset_disconnected')])
        sess = read_gteg(target, verify_checksums=True)
        self.assertEqual(sess.manifest['recording_end_reason'], 'headset_disconnected')

    def test_sdk_enricher_exception_propagates_and_surfaces_warning_in_record_control(self):
        import eeg_plugin_sdk

        self.feed(0)
        settled = []
        self.viewer.recording.settled.connect(settled.append)

        def boom(_saved_path):
            raise RuntimeError('sdk enricher boom')

        sub = eeg_plugin_sdk.RecordingEnricherSubscription(
            self.viewer.recording,
            buffer=self.sink,
            enricher=boom,
        )
        target = self.folder / 'sdk_warn.gteg'
        try:
            self.assertTrue(self.viewer.recording.start_to(target, overwrite=True))
            self.feed(10)
            with self.assertLogs('eeg_record_control', level=logging.WARNING) as logs:
                self.viewer.recording.finish()
                self.wait_for_save()
        finally:
            sub.detach()

        self.assertEqual(settled, [True])
        self.assertFalse(self.viewer.recording.save_failed)
        self.assertEqual(self.viewer.recording.message.text(), 'Recording saved')
        self.assertIn('sdk enricher boom', self.viewer.recording.message.toolTip())
        self.assertIn('sdk enricher boom', self.viewer.recording.last_enricher_warnings)
        self.assertTrue(any('sdk enricher boom' in r.getMessage() or r.exc_info for r in logs.records))
        self.assertEqual(read_gteg(target, verify_checksums=True).sample_count, 10)

    def test_recording_sealed_signal_and_recorded_window_contiguous_tracking(self):
        from eeg_nf_dsp import PosteriorAlphaTracker

        self.feed(0)
        events = []
        self.viewer.recording.recordingSealed.connect(lambda reason: events.append(('sealed', reason)))
        self.viewer.recording.settled.connect(lambda ok: events.append(('settled', ok)))
        target = self.folder / 'sealed_order.gteg'
        self.assertTrue(self.viewer.recording.start_to(target, overwrite=True))
        self.feed(10)
        self.viewer.recording.finish(reason='headset_disconnected')
        self.assertEqual(events[:1], [('sealed', 'headset_disconnected')])
        self.wait_for_save()
        self.assertEqual(events, [('sealed', 'headset_disconnected'), ('settled', True)])

        # Verify PosteriorAlphaTracker.recorded_window_contiguous detects interior unrecorded gaps
        tracker = PosteriorAlphaTracker(win_samples=500, hop_samples=25)
        eeg = np.zeros((250, 8), dtype=np.float32)
        tel1 = np.ones((250, 9), dtype=np.float32)
        tel1[:, 7] = np.arange(0, 250, dtype=np.float32)
        tel2 = np.ones((250, 9), dtype=np.float32)
        tel2[:, 7] = np.arange(250, 500, dtype=np.float32)
        tel3 = np.ones((250, 9), dtype=np.float32)
        tel3[:, 7] = np.arange(500, 750, dtype=np.float32)

        # First 250 samples unrecorded, next 250 recorded (0..249): window is NOT contiguous recorded
        self.assertEqual(tracker.push_frame(eeg, tel1, 1.0, recorded_sample_index=None), [])
        ests_partial = tracker.push_frame(eeg, tel2, 2.0, recorded_sample_index=0)
        self.assertTrue(ests_partial)
        self.assertFalse(ests_partial[-1].recorded_window_contiguous)

        # Next 250 samples recorded (250..499): full 500-sample window IS contiguous recorded
        ests_full = tracker.push_frame(eeg, tel3, 3.0, recorded_sample_index=250)
        self.assertTrue(ests_full)
        self.assertTrue(ests_full[-1].recorded_window_contiguous)


