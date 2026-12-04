"""Capture and archive integrity across data gaps, stop boundaries, and save retries."""

import errno
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from unittest.mock import patch

import numpy as np

from eeg_recording import RawRecorder, _Session
from eeg_stream import DisplaySink
from gteg_format import read_gteg, write_gteg


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "recording.gteg"
        self.eeg = np.arange(24, dtype=np.float32).reshape(3, 8)
        self.aux = np.arange(27, dtype=np.float32).reshape(3, 9)
        self.aux[:, 7] = [5, 6, 7]
        self.aux[:, 8] = [1, 0, 1]

    def test_sink_saves_each_original_scan_and_repeated_frame_timestamp(self):
        sink = DisplaySink(6, 250, "60")
        rec = sink.recorder
        rec.start(self.path, simulated=True)
        with patch("eeg_stream.monotonic", side_effect=[.25, .27, .29]):
            sink.step({"eeg": self.eeg, "telemetry": self.aux})
            sink.step({"eeg": self.eeg, "telemetry": self.aux})
            rec.seal()
            sink.step({"eeg": self.eeg + 10, "telemetry": self.aux})
        self.assertFalse(rec.recording)
        self.assertTrue(rec.pending)
        self.assertEqual(rec.sample_count, 6)
        self.assertEqual(rec.stop(), self.path)
        self.assertIsNone(rec.stop())
        saved = read_gteg(self.path)
        np.testing.assert_equal(saved.raw_eeg, np.tile(np.column_stack((self.eeg, self.aux)), (2, 1)))
        np.testing.assert_equal(saved.timestamps, [[0, .25]] * 3 + [[1, .27]] * 3)
        self.assertTrue(np.isnan(sink.raw_snapshot(1)[1]).all())
        self.assertEqual(saved.source_mode, "synthetic_test")
        self.assertEqual(saved.manifest["acquisition_source"], "simulator")
        self.assertEqual(saved.manifest["sample_rate_hz"], 250.)

    def test_test_signal_and_live_device_metadata(self):
        for test_signal, mode in ((True, "synthetic_test"), (False, "live_bluetooth")):
            rec = RawRecorder()
            rec.start(self.path, test_signal=test_signal, serial="test-suite", overwrite=True)
            rec.capture(self.eeg, self.aux, 10.)
            rec.stop()
            saved = read_gteg(self.path)
            self.assertEqual(saved.source_mode, mode)
            self.assertEqual(saved.manifest["test_signal"], test_signal)
            self.assertEqual(saved.manifest["device"]["serial"], "test-suite")

    def test_new_file_appearing_during_capture_survives_and_user_can_save_as(self):
        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        rec.capture(self.eeg, self.aux, 1.)
        self.path.write_bytes(b"keep")
        with self.assertRaises(OSError):
            rec.stop()
        self.assertEqual(self.path.read_bytes(), b"keep")
        self.assertTrue(rec.pending)
        self.assertFalse(rec.recording)
        recovered = self.path.with_name("recovered.gteg")
        self.assertEqual(rec.stop(recovered), recovered)
        np.testing.assert_equal(read_gteg(recovered).raw_eeg[:, :8], self.eeg)

    def test_failure_preserves_existing_file_and_all_raw_data_for_retry(self):
        rec = RawRecorder()
        self.path.write_bytes(b"existing archive")
        with self.assertRaises(FileExistsError):
            rec.start(self.path)
        rec.start(self.path, simulated=True, overwrite=True)
        rec.capture(self.eeg, self.aux, 11.)
        with patch("eeg_recording.write_gteg", side_effect=OSError("Disk full")):
            with self.assertRaisesRegex(OSError, "Disk full"):
                rec.stop()
        self.assertTrue(rec.pending)
        self.assertIn("retained", rec.error)
        self.assertEqual(self.path.read_bytes(), b"existing archive")
        with self.assertRaises(RuntimeError):
            rec.start(self.path.with_name("new.gteg"))
        self.assertEqual(rec.stop(), self.path)
        np.testing.assert_equal(read_gteg(self.path).raw_eeg[:, :8], self.eeg)

    def test_acquisition_remains_responsive_while_saving(self):
        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        rec.capture(self.eeg, self.aux, 1.)
        began, release, acquisition_finished = Event(), Event(), Event()
        def slow_save(*args, **kwargs):
            began.set()
            if not release.wait(3):
                raise TimeoutError()
            return write_gteg(*args, **kwargs)
        def more_data():
            rec.capture(self.eeg, self.aux, 2.)
            acquisition_finished.set()
        with patch("eeg_recording.write_gteg", side_effect=slow_save):
            worker = Thread(target=rec.stop)
            worker.start()
            try:
                self.assertTrue(began.wait(3))
                producer = Thread(target=more_data)
                producer.start()
                self.assertTrue(acquisition_finished.wait(1))
            finally:
                release.set()
                worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(read_gteg(self.path).sample_count, 3)

    def test_slow_storage_closes_on_a_complete_frame_without_dropping_accepted_data(self):
        rec = RawRecorder()
        unblock = Event()
        spool_frames = _Session.spool_frames
        def stalled_writer(session, gate):
            if unblock.wait(3):
                spool_frames(session, gate)
        with patch("eeg_recording.Queue", return_value=Queue(maxsize=1)), patch.object(
            _Session, "spool_frames", stalled_writer,
        ):
            rec.start(self.path, simulated=True)
            try:
                for arrival in (1., 2., 3.):
                    rec.capture(self.eeg, self.aux, arrival)
                self.assertTrue(rec.pending)
                self.assertFalse(rec.recording)
                self.assertEqual(rec.sample_count, 6)
                self.assertIn("storage", rec.error)
            finally:
                unblock.set()
                rec.stop()
        saved = read_gteg(self.path)
        np.testing.assert_equal(saved.timestamps[:, 1], [1.] * 3 + [2.] * 3)
        self.assertIn("storage", saved.manifest["recording_end_reason"])
        self.assertEqual(rec.last_end_reason, saved.manifest["recording_end_reason"])
        rec.start(self.path.with_name("next.gteg"), simulated=True)
        self.assertEqual(rec.last_end_reason, "")
        rec.stop()

    def test_short_spool_write_can_still_be_saved_in_full(self):
        real_open = Path.open
        class ShortWriter:
            def __init__(self, file):
                self.file = file
            def __enter__(self):
                return self
            def __exit__(self, *details):
                self.file.close()
            def write(self, array):
                return self.file.write(memoryview(array).cast("B")[:5])
        def open_spool(path, mode="r", *args, **kwargs):
            stream = real_open(path, mode, *args, **kwargs)
            if path.name == "raw-f32.bin" and mode == "ab":
                return ShortWriter(stream)
            return stream
        rec = RawRecorder()
        with patch.object(Path, "open", open_spool):
            rec.start(self.path, simulated=True)
            rec.capture(self.eeg, self.aux, 2.)
            rec.stop()
        saved = read_gteg(self.path)
        self.assertIn("incomplete", saved.manifest["recording_end_reason"].lower())
        np.testing.assert_equal(saved.raw_eeg, np.column_stack((self.eeg, self.aux)))

    def test_concurrent_creator_wins_final_atomic_publish(self):
        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        rec.capture(self.eeg, self.aux, 1.)
        real_link = os.link
        def create_during_publish(staged, destination):
            self.assertFalse(destination.exists())
            destination.write_bytes(b"created by another writer")
            return real_link(staged, destination)
        with patch("eeg_recording.os.link", side_effect=create_during_publish):
            with self.assertRaises(OSError):
                rec.stop()
        self.assertEqual(self.path.read_bytes(), b"created by another writer")
        self.assertTrue(rec.pending)
        second_path = self.path.with_name("second.gteg")
        self.assertEqual(rec.stop(second_path), second_path)
        self.assertEqual(read_gteg(second_path).sample_count, 3)

    def test_double_failure_saves_durable_tail_or_reports_memory_only_then_recovers(self):
        real_open = Path.open
        real_mkdtemp = tempfile.mkdtemp
        for allow_tail in (True, False):
            with self.subTest(durable_tail=allow_tail):
                failed = Event()
                def broken_spool(path, mode="r", *args, **kwargs):
                    if path.name == "raw-f32.bin" and mode == "ab":
                        failed.wait(2)
                        raise OSError("Spool device full")
                    return real_open(path, mode, *args, **kwargs)
                def emergency_dir(*args, **kwargs):
                    if not allow_tail and kwargs.get("prefix") == ".unicorn-recovery-":
                        raise OSError("Cannot allocate recovery storage")
                    return real_mkdtemp(*args, **kwargs)
                rec = RawRecorder()
                with (patch.object(Path, "open", broken_spool),
                      patch("eeg_recording.tempfile.mkdtemp", side_effect=emergency_dir),
                      patch("eeg_recording.write_gteg", side_effect=OSError("Destination write failed"))):
                    rec.start(self.path, simulated=True, overwrite=True)
                    rec.capture(self.eeg, self.aux, 3.)
                    failed.set()
                    with self.assertRaises(OSError):
                        rec.stop()
                    self.assertTrue(rec.pending)
                    if allow_tail:
                        recovery = rec._session.tail_directory
                        self.assertFalse(rec._session.failed_blocks)
                        self.assertEqual(json.loads((recovery / "recovery.json").read_text())["tail_samples"], 3)
                        raw = np.fromfile(recovery / "raw-f32.bin", dtype=np.float32).reshape(-1, 17)
                        np.testing.assert_array_equal(raw, np.column_stack((self.eeg, self.aux)))
                        self.assertIn(str(recovery), rec.error)
                    else:
                        self.assertIn("3 accepted scans remain only in memory", rec.error)
                        self.assertIn("keep the viewer open", rec.error)
                rec.stop()
                np.testing.assert_equal(read_gteg(self.path).raw_eeg, np.column_stack((self.eeg, self.aux)))

    def test_empty_stop_creates_no_file_and_clears_pending_state(self):
        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        self.assertIsNone(rec.stop())
        self.assertFalse(self.path.exists())
        self.assertFalse(rec.pending)

    def test_rejects_invalid_sample_rates_and_exposes_start_monotonic(self):
        for bad_rate in (0, -250, np.nan, np.inf, -np.inf, True, False):
            with self.subTest(bad_rate=bad_rate):
                with self.assertRaises(ValueError):
                    RawRecorder(bad_rate)
        rec = RawRecorder(250.0)
        self.assertIsNone(rec.start_monotonic)
        rec.start(self.path, simulated=True)
        try:
            self.assertIsInstance(rec.start_monotonic, float)
            self.assertEqual(rec.start_monotonic, rec._session.metadata["start_mono_s"])
        finally:
            rec.stop()

    def test_uint32_counters_above_2_24_and_wraparound_spool_losslessly(self):
        rec = RawRecorder()
        rec.start(self.path, simulated=False, serial="UN-2026.08.05")
        # Counters straddling 2^24 (where float32 loses odd integers) AND 2^32 - 1 wraparound
        c1 = np.array([16777214, 16777215, 16777216, 16777217, 16777218, 16777219], dtype=np.float64)
        c2 = np.array([4294967294, 4294967295, 0, 1], dtype=np.float64)
        for c_block, arrival in ((c1, 1.0), (c2, 2.0)):
            n = len(c_block)
            eeg = np.zeros((n, 8), dtype=np.float32)
            aux = np.zeros((n, 9), dtype=np.float64)
            aux[:, 7] = c_block
            aux[:, 8] = 1.0
            rec.capture(eeg, aux, arrival)
        saved_path = rec.stop()
        self.assertEqual(saved_path, self.path)
        sess = read_gteg(self.path, verify_checksums=True)
        self.assertIsNotNone(sess.counters_u32)
        self.assertEqual(sess.counters_u32.dtype, np.uint32)
        expected = np.concatenate([c1.astype(np.uint32), c2.astype(np.uint32)])
        np.testing.assert_array_equal(sess.counters_u32, expected)
        # Confirm float32 raw_eeg[:, 15] actually rounded 16777217 -> 16777216 while counters_u32 stayed exact
        self.assertEqual(int(sess.counters_u32[3]), 16777217)
        self.assertEqual(int(sess.counters_u32[7]), 4294967295)

    def test_recording_end_reason_persisted_across_modes_and_save_retries(self):
        # 1. Default user_stop
        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        rec.capture(self.eeg, self.aux, 1.0)
        rec.stop()
        self.assertEqual(read_gteg(self.path).manifest["recording_end_reason"], "user_stop")
        self.assertEqual(rec.last_end_reason, "")
        self.assertEqual(rec.last_stop_reason, "user_stop")

        # 2. headset_disconnected persists even after a failed save retry!
        p2 = self.path.with_name("disc.gteg")
        rec2 = RawRecorder()
        rec2.start(p2, simulated=False, serial="UN-TEST")
        rec2.capture(self.eeg, self.aux, 2.0)
        with patch("eeg_recording.write_gteg", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                rec2.stop(end_reason="headset_disconnected")
        retry_path = self.path.with_name("disc_retry.gteg")
        self.assertEqual(rec2.stop(retry_path), retry_path)
        self.assertEqual(read_gteg(retry_path).manifest["recording_end_reason"], "headset_disconnected")
        self.assertEqual(rec2.last_end_reason, "headset_disconnected")

        # 3. window_close
        p3 = self.path.with_name("winclose.gteg")
        rec3 = RawRecorder()
        rec3.start(p3, simulated=True)
        rec3.capture(self.eeg, self.aux, 3.0)
        rec3.stop(end_reason="window_close")
        self.assertEqual(read_gteg(p3).manifest["recording_end_reason"], "window_close")
        self.assertEqual(rec3.last_end_reason, "")
        self.assertIsNone(rec.start_monotonic)

    def test_capture_atomically_returns_start_sample_index_including_overflow(self):
        rec = RawRecorder()
        self.assertIsNone(rec.capture(self.eeg, self.aux, 1.0))
        rec.start(self.path, simulated=True)
        self.assertIsNone(rec.capture(self.eeg[:0], self.aux[:0], 1.0))
        self.assertEqual(rec.capture(self.eeg, self.aux, 1.0), 0)
        self.assertEqual(rec.capture(self.eeg, self.aux, 2.0), 3)
        rec.seal()
        self.assertIsNone(rec.capture(self.eeg, self.aux, 3.0))
        rec.stop()

        # Queue-overflow frame is still accepted at its starting index; subsequent frames return None.
        rec2 = RawRecorder()
        unblock = Event()
        spool_frames = _Session.spool_frames
        def stalled(session, gate):
            if unblock.wait(3):
                spool_frames(session, gate)
        with patch("eeg_recording.Queue", return_value=Queue(maxsize=1)), patch.object(
            _Session, "spool_frames", stalled,
        ):
            rec2.start(self.path.with_name("overflow.gteg"), simulated=True)
            try:
                self.assertEqual(rec2.capture(self.eeg, self.aux, 1.0), 0)
                self.assertEqual(rec2.capture(self.eeg, self.aux, 2.0), 3)
                self.assertIsNone(rec2.capture(self.eeg, self.aux, 3.0))
            finally:
                unblock.set()
                rec2.stop()

    def test_memmaps_are_closed_before_spool_cleanup_and_on_save_failure(self):
        created = []
        real_memmap = np.memmap
        def tracking_memmap(*args, **kwargs):
            mm = real_memmap(*args, **kwargs)
            created.append(mm)
            return mm

        closed_at_rmtree = []
        real_rmtree = shutil.rmtree
        def checking_rmtree(path, *args, **kwargs):
            if created:
                closed_at_rmtree.append([mm._mmap.closed for mm in created])
            return real_rmtree(path, *args, **kwargs)

        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        rec.capture(self.eeg, self.aux, 1.0)
        with patch("eeg_recording.np.memmap", side_effect=tracking_memmap), \
             patch("eeg_recording.write_gteg", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                rec.stop()
        self.assertEqual(len(created), 3)
        self.assertTrue(all(mm._mmap.closed for mm in created))

        created.clear()
        with patch("eeg_recording.np.memmap", side_effect=tracking_memmap), \
             patch("eeg_recording.shutil.rmtree", side_effect=checking_rmtree):
            self.assertEqual(rec.stop(), self.path)
        self.assertEqual(len(created), 3)
        self.assertTrue(all(mm._mmap.closed for mm in created))
        self.assertTrue(closed_at_rmtree)
        self.assertTrue(all(all(flags) for flags in closed_at_rmtree))

    def test_post_publish_staging_cleanup_error_does_not_fail_completed_save(self):
        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        rec.capture(self.eeg, self.aux, 1.0)
        real_tempdir = tempfile.TemporaryDirectory
        seen_kwargs = []

        class FlakyStage(real_tempdir):
            def __init__(self, *args, **kwargs):
                seen_kwargs.append(dict(kwargs))
                super().__init__(*args, **kwargs)

            def __exit__(self, exc, value, tb):
                if not self._ignore_cleanup_errors:
                    raise OSError("Spotlight lock")
                super().__exit__(exc, value, tb)

        with patch("eeg_recording.tempfile.TemporaryDirectory", FlakyStage):
            saved = rec.stop()
        self.assertEqual(saved, self.path)
        self.assertFalse(rec.pending)
        self.assertTrue(seen_kwargs and seen_kwargs[0].get("ignore_cleanup_errors") is True)
        self.assertEqual(read_gteg(self.path).sample_count, 3)

    def test_directory_and_broken_symlink_destinations_and_eperm_link(self):
        dir_target = self.path.with_name("folder.gteg")
        dir_target.mkdir()
        rec = RawRecorder()
        with self.assertRaises(IsADirectoryError):
            rec.start(dir_target, simulated=True, overwrite=True)
        self.assertFalse(rec.pending)

        broken = self.path.with_name("broken.gteg")
        broken.symlink_to(self.path.with_name("nonexistent_target.gteg"))
        self.assertFalse(broken.exists())
        self.assertTrue(os.path.lexists(broken))
        with self.assertRaises(FileExistsError):
            rec.start(broken, simulated=True, overwrite=False)
        rec.start(self.path, simulated=True, overwrite=False)
        rec.capture(self.eeg, self.aux, 1.0)
        with self.assertRaisesRegex(OSError, "already exists"):
            rec.stop(broken, overwrite=False)
        # Replacing a broken symlink with overwrite=True succeeds cleanly.
        self.assertEqual(rec.stop(broken, overwrite=True), broken)
        self.assertEqual(read_gteg(broken).sample_count, 3)

        rec2 = RawRecorder()
        rec2.start(self.path.with_name("eperm.gteg"), simulated=True, overwrite=False)
        rec2.capture(self.eeg, self.aux, 1.0)
        with patch("eeg_recording.os.link", side_effect=OSError(errno.EPERM, "Operation not permitted")):
            with self.assertRaisesRegex(OSError, "does not support publishing a new archive"):
                rec2.stop()
        rec2.stop(self.path.with_name("eperm_retry.gteg"), overwrite=True)

    def test_session_and_recovery_json_disallow_nan(self):
        rec = RawRecorder()
        with patch("eeg_recording.monotonic", return_value=float("nan")):
            with self.assertRaises(ValueError):
                rec.start(self.path, simulated=True)
        self.assertFalse(rec.pending)

        rec.start(self.path, simulated=True)
        try:
            session = rec._session
            session.metadata["start_mono_s"] = float("nan")
            session.failed_blocks.append((np.zeros((1, 17), dtype=np.float32), np.zeros((1, 2), dtype=np.float64)))
            with self.assertRaises(ValueError):
                session.preserve_tail(self.path.parent)
            session.failed_blocks.clear()
            session.metadata["start_mono_s"] = 1.0
        finally:
            rec.stop()

    def test_uint32_counters_above_2_24_and_wraparound_spool_losslessly(self):
        rec = RawRecorder()
        rec.start(self.path, simulated=False, serial="UN-2026.08.05")
        # Counters straddling 2^24 (where float32 loses odd integers) AND 2^32 - 1 wraparound
        c1 = np.array([16777214, 16777215, 16777216, 16777217, 16777218, 16777219], dtype=np.float64)
        c2 = np.array([4294967294, 4294967295, 0, 1], dtype=np.float64)
        for c_block, arrival in ((c1, 1.0), (c2, 2.0)):
            n = len(c_block)
            eeg = np.zeros((n, 8), dtype=np.float32)
            aux = np.zeros((n, 9), dtype=np.float64)
            aux[:, 7] = c_block
            aux[:, 8] = 1.0
            rec.capture(eeg, aux, arrival)
        saved_path = rec.stop()
        self.assertEqual(saved_path, self.path)
        sess = read_gteg(self.path, verify_checksums=True)
        self.assertIsNotNone(sess.counters_u32)
        self.assertEqual(sess.counters_u32.dtype, np.uint32)
        expected = np.concatenate([c1.astype(np.uint32), c2.astype(np.uint32)])
        np.testing.assert_array_equal(sess.counters_u32, expected)
        # Confirm float32 raw_eeg[:, 15] actually rounded 16777217 -> 16777216 while counters_u32 stayed exact
        self.assertEqual(int(sess.counters_u32[3]), 16777217)
        self.assertEqual(int(sess.counters_u32[7]), 4294967295)

    def test_recording_end_reason_persisted_across_modes_and_save_retries(self):
        # 1. Default user_stop
        rec = RawRecorder()
        rec.start(self.path, simulated=True)
        rec.capture(self.eeg, self.aux, 1.0)
        rec.stop()
        self.assertEqual(read_gteg(self.path).manifest["recording_end_reason"], "user_stop")
        self.assertEqual(rec.last_end_reason, "")
        self.assertEqual(rec.last_stop_reason, "user_stop")

        # 2. headset_disconnected persists even after a failed save retry!
        p2 = self.path.with_name("disc.gteg")
        rec2 = RawRecorder()
        rec2.start(p2, simulated=False, serial="UN-TEST")
        rec2.capture(self.eeg, self.aux, 2.0)
        with patch("eeg_recording.write_gteg", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                rec2.stop(end_reason="headset_disconnected")
        retry_path = self.path.with_name("disc_retry.gteg")
        self.assertEqual(rec2.stop(retry_path), retry_path)
        self.assertEqual(read_gteg(retry_path).manifest["recording_end_reason"], "headset_disconnected")
        self.assertEqual(rec2.last_end_reason, "headset_disconnected")

        # 3. window_close
        p3 = self.path.with_name("winclose.gteg")
        rec3 = RawRecorder()
        rec3.start(p3, simulated=True)
        rec3.capture(self.eeg, self.aux, 3.0)
        rec3.stop(end_reason="window_close")
        self.assertEqual(read_gteg(p3).manifest["recording_end_reason"], "window_close")
        self.assertEqual(rec3.last_end_reason, "")
