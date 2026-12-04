"""Exercise DisplaySink without opening a headset or a GUI."""

import gc
import logging
import tempfile
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from threading import Event, Thread, get_ident
from unittest.mock import patch

import gpype as gp
import numpy as np

from eeg_recording import _Session
from eeg_stream import DisplaySink


def telemetry(counts):
    aux = np.ones((len(counts), 9))
    aux[:, 7] = counts
    return aux


def push(sink, signal, aux, block_sizes=(13, 1, 7, 21)):
    start = 0
    block = 0
    while start < len(signal):
        end = min(len(signal), start + block_sizes[block % len(block_sizes)])
        sink.step({"eeg": signal[start:end], "telemetry": aux[start:end]})
        start = end
        block += 1


class TestDisplaySink(unittest.TestCase):
    def test_live_notch_selection_and_bounded_history(self):
        fs = 250
        sink = DisplaySink(4, fs)
        t = np.arange(8 * fs) / fs
        mixed = sum(np.sin(2 * np.pi * freq * t) for freq in (10, 50, 60))
        signal = (mixed[:, None] * np.arange(1, 9)).astype(np.float32)
        push(sink, signal, telemetry(np.arange(len(t))))
        raw, aux, age = sink.snapshot(100)
        np.testing.assert_array_equal(raw, signal[-4 * fs:])
        self.assertEqual(aux[7], len(t) - 1)
        self.assertGreaterEqual(age, 0)

        spectrum = np.abs(np.fft.rfft(raw[:, 7]))
        for freq, other in ((50, 60), (60, 50)):
            sink.set_notch(str(freq))
            raw, filtered, _, _ = sink.signal_snapshot(4)
            np.testing.assert_array_equal(raw, signal[-4 * fs:])
            np.testing.assert_array_equal(filtered, sink.analysis_snapshot(4))
            ratio = np.abs(np.fft.rfft(filtered[:, 7])) / np.maximum(spectrum, 1e-10)
            self.assertLess(ratio[4 * freq], 1e-4)
            self.assertGreater(ratio[4 * other], 0.99)
            self.assertGreater(ratio[4 * 10], 0.99)
        sink.set_notch("off")
        np.testing.assert_array_equal(sink.analysis_snapshot(4), sink.raw_snapshot(4))

    def test_channel_and_telemetry_gaps_reset_only_affected_filters(self):
        rng = np.random.default_rng(373)
        signal = rng.normal(1000, 40, size=(60, 8)).astype(np.float32)
        aux = telemetry(np.arange(len(signal)))
        aux[10:11, 8] = 0
        aux[32:, 7] += 3
        signal[48, 1] = np.nan
        sink = DisplaySink(1, notch="60")
        push(sink, signal, aux, (8,))
        raw, analysis, _, _ = sink.signal_snapshot(1)
        expected = np.insert(signal, [32] * 3, np.nan, axis=0)
        expected[10] = np.nan
        np.testing.assert_equal(raw, expected)
        self.assertTrue(np.isnan(analysis[[10, 32, 33, 34]]).all())
        # After each all-channel gap, the segment equals a fresh filter.
        for start, end, skip in ((11, 32, 0), (32, 60, 3)):
            fresh = DisplaySink(1, notch="60")
            push(fresh, signal[start:end], aux[start:end])
            np.testing.assert_allclose(analysis[start+skip:end+skip], fresh.analysis_snapshot(1))
        self.assertEqual(analysis[52, 1], raw[52, 1])
        clean = signal.copy()
        clean[48, 1] = 0
        reference = DisplaySink(1, notch="60")
        push(reference, clean, aux)
        np.testing.assert_array_equal(analysis[:, 0], reference.analysis_snapshot(1)[:, 0])

    def test_elapsed_gap_slots_and_first_postgap_sample(self):
        sink = DisplaySink(4, 250, "60")
        counts = np.r_[0:250, 750:1000]
        signal = np.repeat(counts[:, None], 8, axis=1)
        push(sink, signal, telemetry(counts))
        raw, filtered, latest, _ = sink.signal_snapshot(4)
        self.assertEqual(len(raw), 1000)
        self.assertEqual(latest[7], 999)
        self.assertTrue(np.isnan(raw[250:750]).all())
        self.assertTrue(np.isnan(filtered[250:750]).all())
        np.testing.assert_equal(raw[750:], signal[250:])
        self.assertEqual(filtered[750, 0], 750)

        huge = 3_000_000_000
        sink.step({"eeg": signal[:1], "telemetry": telemetry([huge])})
        raw = sink.raw_snapshot(4)
        self.assertEqual(len(raw), 1000)
        self.assertTrue(np.isnan(raw[:-1]).all())
        self.assertEqual(raw[-1, 0], 0)

    def test_underrun_reconciliation_and_counter_reset(self):
        sink = DisplaySink(1, notch="50")
        def send(counts, validation):
            aux = telemetry(counts)
            aux[:, 8] = validation
            block = np.repeat(np.array(counts)[:, None], 8, axis=1)
            sink.step({"eeg": block, "telemetry": aux})
            return sink.raw_snapshot(1)[:, 0]

        send([3, 4], 1)
        np.testing.assert_equal(send([0, 0, 0], 0), [3, 4, np.nan, np.nan, np.nan])
        np.testing.assert_equal(send([7], 1), [3, 4, np.nan, np.nan, 7])
        send([0], 0)
        np.testing.assert_equal(send([11], 1), [3, 4, np.nan, np.nan, 7, np.nan, np.nan, np.nan, 11])
        np.testing.assert_equal(send([1, 2], 1), [1, 2])
        np.testing.assert_equal(send([np.nan], 1), [np.nan])
        np.testing.assert_equal(send([105, 106], 1), [np.nan, 105, 106])

    def test_host_placeholders_preserve_confirmed_history_and_notch_state(self):
        samples = np.random.default_rng(43).normal(20, 3, (71, 8)).astype(np.float32)
        aux = telemetry(np.arange(len(samples)))
        for missing in (0, 3):
            with self.subTest(missing=missing):
                reference = DisplaySink(.2, notch="60")
                live = DisplaySink(.2, notch="60")
                for sink in (reference, live):
                    push(sink, samples[:70], aux[:70])
                placeholders = np.zeros((150, 9))  # More than the complete internal ring.
                live.step({"eeg": np.zeros((150, 8)), "telemetry": placeholders})
                self.assertTrue(np.isnan(live.analysis_snapshot(.2)).all())
                for sink in (reference, live):
                    sink.step({"eeg": samples[-1:], "telemetry": telemetry([70 + missing])})
                np.testing.assert_array_equal(live.raw_snapshot(.2), reference.raw_snapshot(.2))
                np.testing.assert_array_equal(live.analysis_snapshot(.2), reference.analysis_snapshot(.2))
                self.assertEqual(live.timed_signal_snapshot(.2)[-1], 70 + missing)

    @patch("eeg_stream.monotonic")
    def test_display_revision_skips_copies_but_age_and_mode_stay_current(self, clock):
        sink = DisplaySink(1)
        frame = {"eeg": np.arange(80).reshape(10, 8), "telemetry": telemetry(np.arange(10))}
        clock.return_value = 1.
        sink.step(frame)
        raw, analysis, aux, age, last, rev = sink.display_snapshot(1.)
        np.testing.assert_array_equal(raw, frame["eeg"])
        self.assertIsNone(analysis)
        self.assertEqual((aux[-2], age, last), (9, 0., 9))
        clock.return_value = 3.5
        raw, analysis, _, age, _, same = sink.display_snapshot(1., analysis_seconds=1., previous_revision=rev)
        self.assertEqual((raw, analysis, age, same), (None, None, 2.5, rev))
        sink.set_notch("off")
        self.assertEqual(sink.display_snapshot(1., previous_revision=rev)[-1], rev)
        sink.set_notch("60")
        raw, analysis, _, _, _, changed = sink.display_snapshot(1., analysis_seconds=1., previous_revision=rev)
        self.assertGreater(changed, rev)
        np.testing.assert_array_equal(analysis, sink.analysis_snapshot(1.))
        np.testing.assert_array_equal(raw, sink.raw_snapshot(1.))
        sink.step(frame)  # Counter restart repeats the slot index, but it is fresh data.
        raw, _, _, _, again, revision = sink.display_snapshot(1., previous_revision=changed)
        self.assertEqual(again, last)
        self.assertGreater(revision, changed)
        np.testing.assert_array_equal(raw, frame["eeg"])

    def test_timed_snapshot_tracks_full_slots_across_ring_wrap_and_corrections(self):
        sink = DisplaySink(0.04, sample_rate=250)

        def send(counts, validation=1):
            aux = telemetry(counts)
            aux[:, 8] = validation
            block = np.repeat(np.asarray(counts)[:, None], 8, axis=1)
            sink.step({"eeg": block, "telemetry": aux})
            raw, filtered, _, _, last = sink.timed_signal_snapshot(10)
            self.assertIsInstance(last, int)
            np.testing.assert_array_equal(raw, filtered)
            return raw[:, 0], last

        self.assertEqual(sink.timed_signal_snapshot(1)[-1], -1)
        raw, last = send(np.arange(15, 40))
        np.testing.assert_array_equal(raw, np.arange(30, 40))
        self.assertEqual(last, 24)
        raw, last = send([0] * 50, validation=0)
        self.assertTrue(np.isnan(raw).all())
        self.assertEqual(last, 74)
        raw, last = send([42])
        self.assertEqual(raw[-1], 42)
        self.assertEqual(last, 27)  # Correct all surplus provisional slots, including evicted ones.
        raw, last = send([1_000_000])
        self.assertTrue(np.isnan(raw[:-1]).all())
        self.assertEqual(last, 1_000_000 - 15)
        raw, last = send([7, 8])
        np.testing.assert_array_equal(raw, [7, 8])
        self.assertEqual(last, 1)
        self.assertEqual(len(sink.signal_snapshot(1)), 4)

    def test_full_span_and_epoch_with_a_partial_final_hop(self):
        fs = 250
        epoch = span = 250
        hop = 16
        count = np.arange(990)
        signal = np.repeat(np.sin(2 * np.pi * 12 * count / fs)[:, None], 8, axis=1)
        sink = DisplaySink(1, fs, notch="50")
        reference = DisplaySink(4, fs, notch="50")
        for source in (sink, reference):
            push(source, signal, telemetry(count), (409, 90, 30))
        self.assertNotEqual((len(count) - epoch) % hop, 0)

        needed = span + epoch + hop
        raw, filtered, _, _, last = sink.timed_signal_snapshot(100, analysis_seconds=needed / fs)
        self.assertEqual(sink.max_seconds, 1)
        self.assertEqual(last, count[-1])
        self.assertEqual(len(raw), span)
        self.assertEqual(len(filtered), needed)
        np.testing.assert_array_equal(filtered, reference.analysis_snapshot(needed / fs))
        np.testing.assert_array_equal(raw, reference.raw_snapshot(span / fs))
        self.assertEqual(len(sink.timed_signal_snapshot(100, analysis_seconds=100)[1]), needed)
        for bounded in (sink.raw_snapshot(100), sink.analysis_snapshot(100), sink.snapshot(100)[0],
                        *sink.signal_snapshot(100)[:2], *sink.timed_signal_snapshot(100)[:2]):
            self.assertEqual(len(bounded), span)

    @patch("eeg_stream.monotonic")
    def test_host_placeholders_do_not_refresh_last_device_scan(self, clock):
        sink = DisplaySink(10)
        clock.return_value = 1.0
        host = {"eeg": np.zeros((250, 8)), "telemetry": np.zeros((250, 9))}
        sink.step(host)
        raw, _, age = sink.snapshot(10)
        self.assertIsNone(age)
        self.assertEqual(len(raw), 250)
        self.assertTrue(np.isnan(raw).all())

        clock.return_value = 2.0
        aux = telemetry([5, 6, 0, 0, 0])
        aux[2:] = 0
        sink.step({"eeg": np.ones((5, 8)), "telemetry": aux})
        self.assertAlmostEqual(sink.snapshot(10)[2], 3 / 250)
        for second in range(3, 9):
            clock.return_value = float(second)
            sink.step(host)
        raw, _, age = sink.snapshot(10)
        self.assertAlmostEqual(age, 6 + 3 / 250)
        self.assertTrue(np.isnan(raw[-1503:]).all())

        # An invalid EEG scan with an advancing device counter is still a
        # genuine device arrival and must restart freshness.
        clock.return_value = 9.0
        aux = telemetry([1510])
        aux[:, 8] = 0
        sink.step({"eeg": np.ones((1, 8)), "telemetry": aux})
        self.assertEqual(sink.signal_snapshot(10)[-1], 0)

    def test_empty_and_oversized_blocks_and_independent_snapshots(self):
        sink = DisplaySink(0.08, sample_rate=250, notch="50")
        counts = np.arange(75)
        signal = (counts[:, None] + np.arange(8)).astype(np.float32)
        aux = telemetry(counts)
        sink.step({"eeg": signal[:0], "telemetry": aux[:0]})
        empty, meta, age = sink.snapshot(5)
        self.assertEqual(empty.shape, (0, 8))
        self.assertIsNone(meta)
        self.assertIsNone(age)
        push(sink, signal, aux, (3, 59, 9))
        expected = DisplaySink(1, notch="50")
        push(expected, signal, aux, (75,))
        raw, filtered, latest, _ = sink.signal_snapshot(5)
        np.testing.assert_array_equal(raw, signal[-20:])
        np.testing.assert_array_equal(filtered, expected.analysis_snapshot(1)[-20:])
        latest[7] = 0
        raw[:] = -1
        snap, latest, _ = sink.snapshot(3 / 250)
        np.testing.assert_array_equal(snap, signal[-3:])
        self.assertEqual(latest[7], counts[-1])

    def test_rate_metadata_and_nyquist(self):
        keys = gp.Constants.Keys
        sink = DisplaySink(1, sample_rate=100, notch="off")
        with self.assertRaises(ValueError):
            sink.set_notch("50")
        context = {port: {keys.CHANNEL_COUNT: n, keys.FRAME_SIZE: 10,
                          keys.SAMPLING_RATE: 100} for port, n in (("eeg", 8), ("telemetry", 9))}
        self.assertEqual(sink.setup({}, context), {})
        context["telemetry"][keys.SAMPLING_RATE] = 250
        with self.assertRaisesRegex(ValueError, "telemetry reports 250"):
            sink.setup({}, context)

    def test_reader_observes_single_sample_boundary_while_writing(self):
        sink = DisplaySink(0.1, notch="off")
        received = Event()
        reader_started = Event()

        def writer():
            for start in range(0, 700, 7):
                counts = np.arange(start, start + 7)
                block = np.repeat(counts[:, None], 8, axis=1)
                sink.step({"eeg": block, "telemetry": telemetry(counts)})
                if start == 0:
                    received.set()
                    self.assertTrue(reader_started.wait(5))

        with ThreadPoolExecutor(max_workers=1) as pool:
            done = pool.submit(writer)
            self.assertTrue(received.wait(5))
            reader_started.set()
            for _ in range(256):
                raw, filtered, aux, _, last = sink.timed_signal_snapshot(1)
                np.testing.assert_array_equal(raw, filtered)
                self.assertEqual(raw[-1, 0], aux[7])
                self.assertEqual(last, aux[7])
                np.testing.assert_array_equal(np.diff(raw[:, 0]), np.ones(len(raw) - 1))
            done.result()

    def test_retains_latest_valid_telemetry_row_within_mixed_frame(self):
        sink = DisplaySink(1.0, notch="off")
        aux = telemetry(np.arange(10))
        aux[:, 6] = 66.66667  # Unicorn 4-bit battery step (10/15)
        aux[-1, 6] = 0.0
        aux[-1, 8] = 0  # Trailing invalid scan in a 10-sample block
        sink.step({"eeg": np.ones((10, 8), dtype=np.float32), "telemetry": aux})
        _, latest_aux, _ = sink.snapshot(1.0)
        self.assertEqual(latest_aux[8], 1)
        self.assertEqual(latest_aux[7], 8)
        self.assertAlmostEqual(latest_aux[6], 66.66667, places=4)

        all_invalid = telemetry(np.arange(10, 14))
        all_invalid[:, 8] = 0
        sink.step({"eeg": np.ones((4, 8), dtype=np.float32), "telemetry": all_invalid})
        _, latest_aux, _ = sink.snapshot(1.0)
        self.assertEqual(latest_aux[8], 0)
        self.assertEqual(latest_aux[7], 13)

    def test_raw_listeners_receive_unmasked_frames_and_recording_indices(self):
        import tempfile
        from pathlib import Path

        sink = DisplaySink(1.0, notch="off")
        observed = []

        def listener(eeg_f32, aux_f32, arrived_s, rec_idx):
            observed.append((eeg_f32.copy(), aux_f32.copy(), arrived_s, rec_idx))

        sink.add_raw_listener(listener)
        sink.add_raw_listener(listener)  # Idempotent registration
        aux0 = telemetry(np.arange(5))
        aux0[2, 8] = 0
        eeg0 = np.full((5, 8), 42.0, dtype=np.float32)
        sink.step({"eeg": eeg0, "telemetry": aux0})
        self.assertEqual(len(observed), 1)
        self.assertTrue(np.all(observed[0][0] == 42.0))  # Unmasked before validation NaN mask
        self.assertEqual(observed[0][1].dtype, np.float32)
        self.assertIsNone(observed[0][3])

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "listener_test.gteg"
            sink.recorder.start(out_path, simulated=True, overwrite=True)
            sink.step({"eeg": np.ones((10, 8), dtype=np.float32), "telemetry": telemetry(np.arange(5, 15))})
            sink.step({"eeg": np.ones((6, 8), dtype=np.float32), "telemetry": telemetry(np.arange(15, 21))})
            sink.recorder.stop()
        self.assertEqual(observed[1][3], 0)
        self.assertEqual(observed[2][3], 10)

        sink.remove_raw_listener(listener)
        sink.step({"eeg": np.ones((4, 8), dtype=np.float32), "telemetry": telemetry(np.arange(21, 25))})
        self.assertEqual(len(observed), 3)

    def test_validates_sample_rate_before_recorder_and_breaks_reference_cycle(self):
        with patch("eeg_stream.RawRecorder") as mock_recorder:
            for bad_rate in (0, -250, np.nan, np.inf, -np.inf, True, False):
                with self.subTest(bad_rate=bad_rate):
                    with self.assertRaises(ValueError):
                        DisplaySink(1.0, sample_rate=bad_rate)
            mock_recorder.assert_not_called()

        sink = DisplaySink(1.0, notch="off")
        sink_ref = weakref.ref(sink)
        recorder = sink.recorder
        del sink
        gc.collect()
        self.assertIsNone(sink_ref())

        # Detached RawRecorder remains functional after DisplaySink is freed.
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "detached.gteg"
            recorder.start(out_path, simulated=True, overwrite=True)
            eeg = np.ones((4, 8), dtype=np.float32)
            aux = telemetry(np.arange(4)).astype(np.float32)
            self.assertEqual(recorder.capture(eeg, aux, 1.0), 0)
            self.assertEqual(recorder.capture(eeg, aux, 2.0), 4)
            self.assertEqual(recorder.stop(), out_path)

    def test_listeners_receive_readonly_copies_and_exceptions_are_isolated_with_throttled_logs(self):
        sink = DisplaySink(1.0, notch="off")
        sibling_calls = []

        def mutating_and_failing_listener(eeg_f32, aux_f32, _arrived, _rec_idx):
            self.assertFalse(eeg_f32.flags.writeable)
            self.assertFalse(aux_f32.flags.writeable)
            with self.assertRaises(ValueError):
                aux_f32[:, 8] = 0
            with self.assertRaises(ValueError):
                eeg_f32[:] = 0
            raise RuntimeError("plugin boom")

        def healthy_listener(eeg_f32, aux_f32, arrived, rec_idx):
            self.assertFalse(eeg_f32.flags.writeable)
            self.assertFalse(aux_f32.flags.writeable)
            sibling_calls.append((eeg_f32.copy(), aux_f32.copy(), arrived, rec_idx))

        sink.add_raw_listener(mutating_and_failing_listener)
        sink.add_raw_listener(healthy_listener)

        eeg = np.full((5, 8), 12.5, dtype=np.float32)
        aux = telemetry(np.arange(5)).astype(np.float32)
        with patch("eeg_stream.monotonic", side_effect=[10.0, 10.0, 11.0, 11.0, 20.0, 20.0]):
            with self.assertLogs("eeg_stream", level=logging.WARNING) as logs:
                sink.step({"eeg": eeg, "telemetry": aux})
                sink.step({"eeg": eeg, "telemetry": telemetry(np.arange(5, 10)).astype(np.float32)})
                sink.step({"eeg": eeg, "telemetry": telemetry(np.arange(10, 15)).astype(np.float32)})

        # Acquisition completed all 3 frames, sibling listener received all 3, and logs were throttled.
        self.assertEqual(len(sibling_calls), 3)
        raw, latest_aux, _ = sink.snapshot(1.0)
        self.assertEqual(len(raw), 15)
        self.assertTrue(np.all(raw == 12.5))
        self.assertEqual(latest_aux[7], 14)
        self.assertEqual(len(logs.records), 2)
        self.assertIn("1 suppressed", logs.records[1].getMessage())

    def test_listener_receives_atomic_recorded_index_on_queue_overflow(self):
        sink = DisplaySink(1.0, notch="off")
        indices = []
        sink.add_raw_listener(lambda _e, _a, _t, idx: indices.append(idx))

        unblock = Event()
        spool_frames = _Session.spool_frames
        def stalled(session, gate):
            if unblock.wait(3):
                spool_frames(session, gate)

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "overflow_listener.gteg"
            with patch("eeg_recording.Queue", return_value=Queue(maxsize=1)), patch.object(
                _Session, "spool_frames", stalled,
            ):
                sink.recorder.start(out_path, simulated=True, overwrite=True)
                try:
                    eeg = np.ones((4, 8), dtype=np.float32)
                    self.assertEqual(sink.recorder.capture(eeg, telemetry(np.arange(4)), 1.0), 0)
                    # Second capture overflows queue & seals session, yet still reports its atomic start index.
                    self.assertEqual(sink.recorder.capture(eeg, telemetry(np.arange(4, 8)), 2.0), 4)
                    self.assertIsNone(sink.recorder.capture(eeg, telemetry(np.arange(8, 12)), 3.0))
                finally:
                    unblock.set()
                    sink.recorder.stop()
        self.assertEqual(indices, [0, 4, None])

    def test_32bit_counter_wraparound_with_and_without_dropped_samples(self):
        top = 2**32
        # Exact rollover (zero drop) across single block and multi-sample drop across rollover.
        for counts, expected_tail in (
            ([top - 2, top - 1, 0, 1], [top - 2, top - 1, 0, 1]),
            ([top - 2, 0], [top - 2, np.nan, 0]),
            ([top - 1, 1], [top - 1, np.nan, 1]),
            ([top - 5, 5], [top - 5] + [np.nan] * 9 + [5]),
        ):
            with self.subTest(counts=counts):
                sink = DisplaySink(1.0, sample_rate=250, notch="off")
                # Encode index markers in EEG values so float32 stays exact.
                values = np.arange(1, len(counts) + 1, dtype=np.float32)
                eeg = np.repeat(values[:, None], 8, axis=1)
                sink.step({"eeg": eeg, "telemetry": telemetry(counts)})
                raw = sink.raw_snapshot(1.0)[:, 0]
                self.assertEqual(len(raw), len(expected_tail))
                self.assertEqual(raw[0], 1.0)
                self.assertEqual(raw[-1], float(len(counts)))
                if len(expected_tail) > len(counts):
                    self.assertTrue(np.isnan(raw[1:-1]).all())

        # Genuine rollback near top of 32-bit range or duplicate counter still resets history.
        sink = DisplaySink(1.0, sample_rate=250, notch="off")
        sink.step({"eeg": np.full((2, 8), 10.0, dtype=np.float32), "telemetry": telemetry([top - 3, top - 2])})
        sink.step({"eeg": np.full((1, 8), 20.0, dtype=np.float32), "telemetry": telemetry([top - 10])})
        np.testing.assert_array_equal(sink.raw_snapshot(1.0)[:, 0], [20.0])
        sink.step({"eeg": np.full((1, 8), 30.0, dtype=np.float32), "telemetry": telemetry([top - 10])})
        np.testing.assert_array_equal(sink.raw_snapshot(1.0)[:, 0], [30.0])

    @patch("eeg_stream.monotonic")
    def test_mixed_block_resets_clear_stale_telemetry_freshness_and_reject_nan_validation(self, clock):
        # 1. Valid counted rows followed by uncounted NaN-counter row: reset discards earlier telemetry & scan age.
        sink = DisplaySink(1.0, sample_rate=250, notch="off")
        clock.return_value = 5.0
        aux = telemetry([10, 11, np.nan])
        aux[:2, 6] = 80.0
        aux[2, 6] = 0.0
        aux[2, 8] = 0
        sink.step({"eeg": np.ones((3, 8), dtype=np.float32), "telemetry": aux})
        raw, latest_aux, age = sink.snapshot(1.0)
        self.assertEqual(len(raw), 1)
        self.assertTrue(np.isnan(raw).all())
        self.assertEqual(latest_aux[8], 0)
        self.assertEqual(latest_aux[6], 0.0)
        self.assertIsNone(age)

        # 2. Valid counted rows followed by counter rollback to invalid row: pre-reset telemetry must not leak.
        sink2 = DisplaySink(1.0, sample_rate=250, notch="off")
        aux2 = telemetry([10, 11, 1])
        aux2[:2, 6] = 80.0
        aux2[2, 6] = 0.0
        aux2[2, 8] = 0
        sink2.step({"eeg": np.ones((3, 8), dtype=np.float32), "telemetry": aux2})
        raw2, latest_aux2, _ = sink2.snapshot(1.0)
        self.assertEqual(len(raw2), 1)
        self.assertTrue(np.isnan(raw2).all())
        self.assertEqual(latest_aux2[7], 1)
        self.assertEqual(latest_aux2[8], 0)
        self.assertEqual(latest_aux2[6], 0.0)

        # 3. Uncounted rows with validation=1 followed by validation=0 do not prefer uncounted val=1 row.
        sink3 = DisplaySink(1.0, sample_rate=250, notch="off")
        aux3 = telemetry([np.nan, np.nan])
        aux3[0, 8] = 1
        aux3[1, 8] = 0
        sink3.step({"eeg": np.ones((2, 8), dtype=np.float32), "telemetry": aux3})
        _, latest_aux3, age3 = sink3.snapshot(1.0)
        self.assertEqual(latest_aux3[8], 0)
        self.assertIsNone(age3)

        # 4. (count=0, validation=NaN) is NOT counted and NOT underrun; resets history and clears age.
        sink4 = DisplaySink(1.0, sample_rate=250, notch="off")
        clock.return_value = 10.0
        sink4.step({"eeg": np.ones((2, 8), dtype=np.float32), "telemetry": telemetry([5, 6])})
        self.assertIsNotNone(sink4.snapshot(1.0)[2])
        bad = np.zeros((1, 9), dtype=np.float64)
        bad[0, 7] = 0.0
        bad[0, 8] = np.nan
        clock.return_value = 11.0
        sink4.step({"eeg": np.ones((1, 8), dtype=np.float32), "telemetry": bad})
        raw4, _, age4 = sink4.snapshot(1.0)
        self.assertEqual(len(raw4), 1)
        self.assertTrue(np.isnan(raw4).all())
        self.assertIsNone(age4)
        self.assertIsNone(sink4._counter)

    def test_write_zero_noop_and_display_snapshot_validates_on_same_revision(self):
        sink = DisplaySink(1.0, sample_rate=250, notch="off")
        sink.step({"eeg": np.ones((5, 8), dtype=np.float32), "telemetry": telemetry(np.arange(5))})
        before = sink.raw_snapshot(1.0)
        sink._write({"off": np.empty((0, 8), dtype=np.float32)})
        np.testing.assert_array_equal(sink.raw_snapshot(1.0), before)

        _, _, _, _, _, rev = sink.display_snapshot(1.0)
        for bad in (-1.0, np.nan, np.inf, -np.inf):
            with self.subTest(arg="raw_seconds", bad=bad):
                with self.assertRaises(ValueError):
                    sink.display_snapshot(bad, previous_revision=rev)
            with self.subTest(arg="analysis_seconds", bad=bad):
                with self.assertRaises(ValueError):
                    sink.display_snapshot(1.0, analysis_seconds=bad, previous_revision=rev)

    def test_gteg_replay_override_suppresses_live_step_never_records_and_restores_cleanly(self):
        fs = 250
        sink = DisplaySink(1.0, sample_rate=fs, notch="60")
        self.assertFalse(sink.is_replay)

        live_eeg = np.full((10, 8), 5.0, dtype=np.float32)
        live_aux = telemetry(np.arange(10))
        live_aux[:, 6] = 80.0
        sink.step({"eeg": live_eeg, "telemetry": live_aux})
        self.assertEqual(len(sink.raw_snapshot(1.0)), 10)
        self.assertEqual(sink.battery_status()[0], 80.0)

        observed = []
        sink.add_raw_listener(
            lambda eeg_f32, aux_f32, arrived_s, rec_idx: observed.append(
                (eeg_f32.copy(), aux_f32.copy(), eeg_f32.flags.writeable, aux_f32.flags.writeable, arrived_s, rec_idx)
            )
        )

        _, _, _, _, _, rev_before_replay = sink.display_snapshot(1.0)
        sink.begin_replay()
        self.assertTrue(sink.is_replay)
        raw_cleared, aux_cleared, age_cleared = sink.snapshot(1.0)
        self.assertEqual(raw_cleared.shape, (0, 8))
        self.assertIsNone(aux_cleared)
        self.assertIsNone(age_cleared)
        self.assertEqual(sink.battery_status(), (None, None))
        _, _, _, _, _, rev_replay_start = sink.display_snapshot(1.0)
        self.assertGreater(rev_replay_start, rev_before_replay)

        # Validation errors & empty block early-return in step_replay.
        with self.assertRaises(ValueError):
            sink.step_replay(np.zeros((4, 7), dtype=np.float32), telemetry(np.arange(4)))
        with self.assertRaises(ValueError):
            sink.step_replay(np.zeros((4, 8), dtype=np.float32), np.zeros((3, 9), dtype=np.float32))
        sink.step_replay(np.empty((0, 8), dtype=np.float32), np.empty((0, 9), dtype=np.float32))
        self.assertEqual(observed, [])

        with patch.object(sink, "_base_recorder_capture", wraps=sink._base_recorder_capture) as capture_spy:
            # Background live step() while replay is active must be a strict no-op.
            bg_res = sink.step({"eeg": np.full((8, 8), 99.0, dtype=np.float32), "telemetry": telemetry(np.arange(10, 18))})
            self.assertEqual(bg_res, {})
            self.assertEqual(len(sink.raw_snapshot(1.0)), 0)
            self.assertEqual(observed, [])
            capture_spy.assert_not_called()

            # Feed replay signal (with 60 Hz tone to verify shared notch path & telemetry).
            t = np.arange(40) / fs
            tone = (15.0 * np.sin(2 * np.pi * 60 * t) + 7.5)[:, None]
            replay_eeg = np.repeat(tone.astype(np.float32), 8, axis=1)
            replay_aux = telemetry(np.arange(100, 140))
            replay_aux[:, 6] = 64.0
            sink.step_replay(replay_eeg, replay_aux)

            # Background live step() STILL cannot overwrite replay data or record.
            sink.step({"eeg": np.full((5, 8), -50.0, dtype=np.float32), "telemetry": telemetry(np.arange(18, 23))})
            capture_spy.assert_not_called()

        self.assertEqual(len(observed), 1)
        np.testing.assert_array_equal(observed[0][0], replay_eeg)
        self.assertFalse(observed[0][2])
        self.assertFalse(observed[0][3])
        self.assertIsNone(observed[0][5])

        ref_sink = DisplaySink(1.0, sample_rate=fs, notch="60")
        ref_sink.step({"eeg": replay_eeg, "telemetry": replay_aux})
        raw_rep, notch_rep, aux_rep, age_rep = sink.signal_snapshot(1.0)
        np.testing.assert_array_equal(raw_rep, replay_eeg)
        np.testing.assert_array_equal(notch_rep, ref_sink.analysis_snapshot(1.0))
        self.assertEqual(aux_rep[6], 64.0)
        self.assertEqual(aux_rep[7], 139)
        self.assertGreaterEqual(age_rep, 0.0)
        self.assertEqual(sink.battery_status()[0], 64.0)

        # Exit replay -> clears replay state and restores live step() cleanly.
        sink.end_replay()
        self.assertFalse(sink.is_replay)
        self.assertEqual(sink.raw_snapshot(1.0).shape, (0, 8))
        self.assertIsNone(sink.snapshot(1.0)[1])
        self.assertEqual(sink.battery_status(), (None, None))

        resumed_eeg = np.full((6, 8), 3.25, dtype=np.float32)
        resumed_aux = telemetry(np.arange(5000, 5006))
        resumed_aux[:, 6] = 91.0
        sink.step({"eeg": resumed_eeg, "telemetry": resumed_aux})
        np.testing.assert_array_equal(sink.raw_snapshot(1.0), resumed_eeg)
        self.assertEqual(sink.snapshot(1.0)[1][7], 5005)
        self.assertEqual(sink.battery_status()[0], 91.0)
        self.assertEqual(len(observed), 2)

        # Property setter compatibility (`buffer.is_replay = True / False`).
        sink.is_replay = True
        self.assertTrue(sink.is_replay)
        sink.is_replay = False
        self.assertFalse(sink.is_replay)

    def test_remove_raw_listener_cleans_bound_method_error_state(self):
        class _BoundListener:
            def on_frame(self, _eeg, _aux, _arrived, _rec_idx):
                raise RuntimeError("bound listener failure")

        sink = DisplaySink(1.0, notch="off")
        bound = _BoundListener()
        sink.add_raw_listener(bound.on_frame)
        with self.assertLogs("eeg_stream", level=logging.WARNING):
            sink.step({"eeg": np.ones((4, 8), dtype=np.float32), "telemetry": telemetry(np.arange(4))})
        self.assertEqual(len(sink._listener_error_state), 1)

        # bound.on_frame creates a new bound-method object with a distinct id() but == equality.
        sink.remove_raw_listener(bound.on_frame)
        self.assertEqual(sink._raw_listeners, ())
        self.assertEqual(sink._listener_error_state, {})

    @patch("eeg_stream.monotonic")
    def test_independent_finite_battery_tracking_across_trailing_nan_and_resets(self, clock):
        fs = 250
        # 1. Block 0 with 9x 58% + 1x NaN (no prior block) -> reports 58%, never None/NaN.
        sink0 = DisplaySink(1.0, sample_rate=fs, notch="off")
        clock.return_value = 5.0
        aux_first = telemetry(np.arange(10))
        aux_first[:9, 6] = 58.0
        aux_first[9, 6] = np.nan
        sink0.step({"eeg": np.ones((10, 8), dtype=np.float32), "telemetry": aux_first})
        lvl0, age0 = sink0.battery_status()
        self.assertEqual(lvl0, 58.0)
        self.assertAlmostEqual(age0, 1 / fs)
        self.assertEqual(sink0.snapshot(1.0)[1][6], 58.0)

        # 2. Preceding 74% block followed by 9x 58% + 1x NaN -> updates to 58% (Codex #12).
        sink = DisplaySink(1.0, sample_rate=fs, notch="off")
        clock.return_value = 10.0
        aux_74 = telemetry(np.arange(10))
        aux_74[:, 6] = 74.0
        sink.step({"eeg": np.ones((10, 8), dtype=np.float32), "telemetry": aux_74})
        self.assertEqual(sink.battery_status(), (74.0, 0.0))

        clock.return_value = 10.04
        aux_58_nan = telemetry(np.arange(10, 20))
        aux_58_nan[:9, 6] = 58.0
        aux_58_nan[9, 6] = np.nan
        sink.step({"eeg": np.ones((10, 8), dtype=np.float32), "telemetry": aux_58_nan})
        lvl, batt_age = sink.battery_status()
        self.assertEqual(lvl, 58.0)
        self.assertAlmostEqual(batt_age, 1 / fs)
        self.assertEqual(sink.snapshot(1.0)[1][6], 58.0)

        # 3. Subsequent all-NaN valid block + invalid/out-of-range rows preserve 58% with advancing age.
        clock.return_value = 11.04
        aux_all_nan = telemetry(np.arange(20, 30))
        aux_all_nan[:, 6] = np.nan
        aux_all_nan[3, 6] = 150.0  # Out of [0, 100] range -> ignored
        aux_all_nan[4, 6] = -1.0   # Out of [0, 100] range -> ignored
        aux_all_nan[5, 6] = 99.0
        aux_all_nan[5, 8] = 0      # Invalid scan -> ignored
        sink.step({"eeg": np.ones((10, 8), dtype=np.float32), "telemetry": aux_all_nan})
        lvl2, batt_age2 = sink.battery_status()
        self.assertEqual(lvl2, 58.0)
        self.assertAlmostEqual(batt_age2, 1.0 + 1 / fs)

        # 4. Counter rollback resets battery_status to (None, None).
        aux_rollback = telemetry([1, 2])
        aux_rollback[:, 6] = np.nan
        sink.step({"eeg": np.ones((2, 8), dtype=np.float32), "telemetry": aux_rollback})
        self.assertEqual(sink.battery_status(), (None, None))

    def test_capture_lock_prevents_live_listener_leak_across_begin_replay_and_step_replay_guards(self):
        # 1. TOCTOU race: live step() paused right before _capture_lock while begin_replay() + step_replay() run.
        sink = DisplaySink(1.0, sample_rate=250, notch="off")
        observed = []
        sink.add_raw_listener(lambda eeg, _aux, _t, _idx: observed.append((float(eeg[0, 0]), sink.is_replay)))

        live_ready = Event()
        allow_live = Event()
        live_tid = []
        real_monotonic = __import__("eeg_stream").monotonic

        def gated_monotonic():
            if live_tid and get_ident() == live_tid[0]:
                live_ready.set()
                self.assertTrue(allow_live.wait(5.0))
            return real_monotonic()

        def live_worker():
            live_tid.append(get_ident())
            sink.step({
                "eeg": np.full((4, 8), 111.0, dtype=np.float32),
                "telemetry": telemetry(np.arange(4)),
            })

        with patch("eeg_stream.monotonic", side_effect=gated_monotonic):
            t = Thread(target=live_worker)
            t.start()
            self.assertTrue(live_ready.wait(5.0))
            sink.begin_replay()
            sink.step_replay(
                np.full((4, 8), 777.0, dtype=np.float32),
                telemetry(np.arange(4)),
            )
            allow_live.set()
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())

        # Live frame must NEVER leak to listeners after begin_replay() or pollute the replay ring.
        self.assertEqual(observed, [(777.0, True)])
        raw = sink.raw_snapshot(1.0)
        self.assertEqual(len(raw), 4)
        self.assertTrue(np.all(raw == 777.0))

        # 2. Reverse race: a slow/blocking live raw listener MUST NEVER block begin_replay()
        #    or deadlock step() because listeners run off the capture thread outside _capture_lock.
        sink2 = DisplaySink(1.0, sample_rate=250, notch="off")
        observed2 = []
        in_live_listener = Event()
        release_live_listener = Event()
        replay_done = Event()

        def blocking_listener(eeg, _aux, _t, _idx):
            val = float(eeg[0, 0])
            if val == 111.0:
                in_live_listener.set()
                self.assertTrue(release_live_listener.wait(5.0))
            observed2.append((val, sink2.is_replay))

        sink2.add_raw_listener(blocking_listener)
        t_live = Thread(
            target=lambda: sink2.step({
                "eeg": np.full((4, 8), 111.0, dtype=np.float32),
                "telemetry": telemetry(np.arange(4)),
            })
        )
        t_live.start()
        self.assertTrue(in_live_listener.wait(5.0))

        # begin_replay() must succeed immediately even while blocking_listener is still blocked!
        t_begin = Thread(target=lambda: (sink2.begin_replay(), replay_done.set()))
        t_begin.start()
        self.assertTrue(replay_done.wait(1.0))
        self.assertTrue(sink2.is_replay)
        # step() also detaches quickly instead of hanging on the rogue listener.
        t_live.join(timeout=1.0)
        self.assertFalse(t_live.is_alive())
        # flush_raw_listeners reports timeout while blocked, then drains cleanly on release.
        self.assertFalse(sink2.flush_raw_listeners(timeout=0.02))

        release_live_listener.set()
        self.assertTrue(sink2.flush_raw_listeners(timeout=2.0))
        t_begin.join(timeout=5.0)
        self.assertFalse(t_begin.is_alive())
        self.assertEqual(len(observed2), 1)
        self.assertEqual(observed2[0][0], 111.0)
        self.assertTrue(sink2.is_replay)
        self.assertEqual(len(sink2.raw_snapshot(1.0)), 0)

        # 3. step_replay() and _ingest_block(..., replay=True) are strict no-ops when is_replay == False.
        sink3 = DisplaySink(1.0, sample_rate=250, notch="off")
        obs3 = []
        sink3.add_raw_listener(lambda eeg, _aux, _t, _idx: obs3.append(float(eeg[0, 0])))
        sink3.step({
            "eeg": np.full((4, 8), 5.0, dtype=np.float32),
            "telemetry": telemetry(np.arange(4)),
        })
        sink3.step_replay(
            np.full((4, 8), 999.0, dtype=np.float32),
            telemetry(np.arange(10, 14)),
        )
        sink3._ingest_block(
            np.full((4, 8), 888.0, dtype=np.float32),
            telemetry(np.arange(20, 24)),
            real_monotonic(),
            replay=True,
        )
        self.assertEqual(obs3, [5.0])
        raw3 = sink3.raw_snapshot(1.0)
        self.assertEqual(len(raw3), 4)
        self.assertTrue(np.all(raw3 == 5.0))

    def test_timed_all_signal_snapshot_atomic_modes_and_numpy_bool_validation(self):
        fs = 250
        sink = DisplaySink(2.0, sample_rate=fs, notch="off")
        t = np.arange(4 * fs) / fs
        mixed = sum(np.sin(2 * np.pi * freq * t) for freq in (10, 50, 60))
        signal = (mixed[:, None] * np.arange(1, 9)).astype(np.float32)
        push(sink, signal, telemetry(np.arange(len(t))))

        raw, spectra_by_mode, aux, age, last = sink.timed_all_signal_snapshot(1.0, analysis_seconds=3.0)
        self.assertEqual(set(spectra_by_mode), {"off", "50", "60"})
        self.assertEqual(len(raw), fs)
        self.assertEqual(last, len(t) - 1)
        self.assertEqual(aux[7], len(t) - 1)
        self.assertGreaterEqual(age, 0.0)
        for mode, arr in spectra_by_mode.items():
            self.assertEqual(len(arr), 3 * fs, mode)
        np.testing.assert_array_equal(spectra_by_mode["off"][-fs:], raw)

        spec_off = np.abs(np.fft.rfft(spectra_by_mode["off"][-2 * fs:, 7]))
        for freq, other in ((50, 60), (60, 50)):
            ratio = np.abs(np.fft.rfft(spectra_by_mode[str(freq)][-2 * fs:, 7])) / np.maximum(spec_off, 1e-10)
            self.assertLess(ratio[2 * freq], 1e-3)
            self.assertGreater(ratio[2 * other], 0.99)
            self.assertGreater(ratio[2 * 10], 0.99)

        # Default analysis_seconds=None uses seconds with extended=True (exceeding display_samples).
        raw_def, spectra_def, _, _, last_def = sink.timed_all_signal_snapshot(3.0)
        self.assertEqual(len(raw_def), 2 * fs)
        self.assertEqual(len(spectra_def["60"]), 3 * fs)
        self.assertEqual(last_def, len(t) - 1)

        # Returned arrays are independent copies.
        spectra_by_mode["60"][:] = -999.0
        self.assertFalse(np.any(sink.timed_all_signal_snapshot(1.0)[1]["60"] == -999.0))

        # Reject Python bool and np.bool_ in __init__, _validate_seconds, and snapshot APIs.
        for bad in (True, False, np.bool_(True), np.bool_(False)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    DisplaySink(bad)
                with self.assertRaises(ValueError):
                    DisplaySink(1.0, sample_rate=bad)
                with self.assertRaises(ValueError):
                    sink.raw_snapshot(bad)
                with self.assertRaises(ValueError):
                    sink.display_snapshot(bad)
                with self.assertRaises(ValueError):
                    sink.timed_all_signal_snapshot(bad)
                with self.assertRaises(ValueError):
                    sink.timed_all_signal_snapshot(1.0, analysis_seconds=bad)

        # shift_replay_timestamps ignores bool, np.bool_, None, non-numeric, and overflow safely.
        with patch("eeg_stream.monotonic", return_value=100.0):
            sink.begin_replay()
            aux_b = telemetry(np.arange(4))
            aux_b[:, 6] = 85.0
            sink.step_replay(np.ones((4, 8), dtype=np.float32), aux_b)
        scan_before = sink._last_device_scan
        batt_before = sink._battery_scan_time
        with patch("eeg_stream.monotonic", return_value=120.0):
            for ignored in (None, "5", True, False, np.bool_(True), np.bool_(False), 1 + 2j, [2.0], -1.0, np.nan, np.inf, 10**400):
                sink.shift_replay_timestamps(ignored)
            self.assertEqual(sink._last_device_scan, scan_before)
            self.assertEqual(sink._battery_scan_time, batt_before)

            sink.shift_replay_timestamps(np.float32(5.0))
            self.assertAlmostEqual(sink._last_device_scan, scan_before + 5.0)
            self.assertAlmostEqual(sink._battery_scan_time, batt_before + 5.0)

    def test_off_thread_listener_reentrancy_exact_u32_counters_flush_and_gc(self):
        # 1. Re-entrant listener calling sink APIs (including begin_replay & flush) never deadlocks.
        sink = DisplaySink(1.0, sample_rate=250, notch="off")
        reentrant_ok = Event()

        def reentrant_listener(_eeg, _aux, _arrived, _rec_idx):
            _ = sink.raw_snapshot(1.0)
            self.assertTrue(sink.flush_raw_listeners(timeout=0.5))
            sink.begin_replay()
            reentrant_ok.set()

        sink.add_raw_listener(reentrant_listener)
        sink.step({"eeg": np.ones((4, 8), dtype=np.float32), "telemetry": telemetry(np.arange(4))})
        self.assertTrue(reentrant_ok.wait(2.0))
        self.assertTrue(sink.is_replay)

        # 2. Counters >= 2**24 preserve exact uint32 precision via float64 in listeners.
        sink_u32 = DisplaySink(1.0, sample_rate=250, notch="off")
        received_aux = []
        sink_u32.add_raw_listener(
            lambda _e, aux, _t, _idx: received_aux.append((aux.copy(), aux.flags.writeable))
        )

        low_counts = np.array([10, 11, 12], dtype=np.float64)
        sink_u32.step({"eeg": np.ones((3, 8), dtype=np.float32), "telemetry": telemetry(low_counts)})
        self.assertEqual(received_aux[0][0].dtype, np.float32)
        self.assertFalse(received_aux[0][1])

        high_counts = np.array([(1 << 24) + 1, (1 << 24) + 3, (1 << 32) - 2, (1 << 32) - 1], dtype=np.float64)
        sink_u32.step({"eeg": np.ones((4, 8), dtype=np.float32), "telemetry": telemetry(high_counts)})
        self.assertEqual(received_aux[1][0].dtype, np.float64)
        self.assertFalse(received_aux[1][1])
        np.testing.assert_array_equal(received_aux[1][0][:, 7], high_counts)

        # 3. DisplaySink with active listener thread has zero reference cycles and exits cleanly on GC.
        sink_gc = DisplaySink(1.0, sample_rate=250, notch="off")
        sink_gc.add_raw_listener(lambda *_a: None)
        sink_gc.step({"eeg": np.ones((2, 8), dtype=np.float32), "telemetry": telemetry([1, 2])})
        thread_ref = sink_gc._listener_thread
        self.assertIsNotNone(thread_ref)
        sink_ref = weakref.ref(sink_gc)
        del sink_gc
        gc.collect()
        self.assertIsNone(sink_ref())
        thread_ref.join(timeout=2.0)
        self.assertFalse(thread_ref.is_alive())

    def test_source_generation_isolation_reset_replay_continuity_deferred_setup_and_max_seconds(self):
        # 1. History duration upper bound protects against extreme RAM allocations.
        with self.assertRaises(ValueError):
            DisplaySink(3600.1, sample_rate=250)
        with self.assertRaises(ValueError):
            DisplaySink(1e9, sample_rate=250)
        bounded = DisplaySink(3600.0, sample_rate=10.0, notch="off")
        self.assertEqual(bounded.max_seconds, 3600.0)

        # 2. source_generation increments across replay transitions and rejects stale live blocks
        #    even AFTER replay has both entered AND exited.
        sink = DisplaySink(1.0, sample_rate=250, notch="60")
        gen0 = sink.source_generation
        sink.begin_replay()
        gen1 = sink.source_generation
        self.assertGreater(gen1, gen0)

        sink.step_replay(
            np.full((10, 8), 15.0, dtype=np.float32),
            telemetry(np.arange(10)),
        )
        self.assertEqual(len(sink.raw_snapshot(1.0)), 10)
        _, _, _, _, _, rev_before_reset = sink.display_snapshot(1.0)

        # reset_replay_continuity clears rings, notch filters, counters, and bumps generation & revision.
        sink.reset_replay_continuity()
        gen2 = sink.source_generation
        self.assertGreater(gen2, gen1)
        self.assertEqual(len(sink.raw_snapshot(1.0)), 0)
        self.assertIsNone(sink._counter)
        self.assertEqual(sink._underruns, 0)
        self.assertEqual(sink._size, 0)
        self.assertEqual(sink._next, 0)
        self.assertEqual(sink._last_sample_index, -1)
        for filt in sink._filters.values():
            self.assertTrue(np.isnan(filt.state).all())
        _, _, _, _, _, rev_after_reset = sink.display_snapshot(1.0)
        self.assertGreater(rev_after_reset, rev_before_reset)

        # Deferred live setup() during replay captures device_serial (including Router-nested metadata)
        # without resetting active replay history, then applies reset on end_replay().
        sink.step_replay(
            np.full((6, 8), 22.0, dtype=np.float32),
            telemetry(np.arange(6)),
        )
        keys = gp.Constants.Keys
        router_ctx = {
            "eeg": {
                keys.SAMPLING_RATE: 250.0,
                keys.CHANNEL_COUNT: 8,
                keys.FRAME_SIZE: 10,
                "Router_in": {keys.DEVICE_SERIAL: "UN-2026.09.99"},
            },
            "telemetry": {
                keys.SAMPLING_RATE: 250.0,
                keys.CHANNEL_COUNT: 9,
                keys.FRAME_SIZE: 10,
            },
        }
        sink.setup({}, router_ctx)
        self.assertEqual(sink.device_serial, "UN-2026.09.99")
        self.assertTrue(sink._pending_live_setup)
        # Replay history MUST survive live setup() while replay is active!
        replay_raw = sink.raw_snapshot(1.0)
        self.assertEqual(len(replay_raw), 6)
        self.assertTrue(np.all(replay_raw == 22.0))

        # Direct serial metadata key also extracted.
        direct_ctx = {
            "eeg": {
                keys.SAMPLING_RATE: 250.0,
                keys.CHANNEL_COUNT: 8,
                keys.FRAME_SIZE: 10,
                "serial": "UN-2026.01.02",
            },
            "telemetry": {
                keys.SAMPLING_RATE: 250.0,
                keys.CHANNEL_COUNT: 9,
                keys.FRAME_SIZE: 10,
            },
        }
        sink.setup({}, direct_ctx)
        self.assertEqual(sink.device_serial, "UN-2026.01.02")
        self.assertEqual(len(sink.raw_snapshot(1.0)), 6)

        # Exiting replay clears _pending_live_setup and resets history, bumping generation.
        sink.end_replay()
        gen3 = sink.source_generation
        self.assertGreater(gen3, gen2)
        self.assertFalse(sink._pending_live_setup)
        self.assertEqual(len(sink.raw_snapshot(1.0)), 0)
        self.assertEqual(sink.device_serial, "UN-2026.01.02")

        # reset_replay_continuity is a strict no-op outside replay.
        sink.step({"eeg": np.full((4, 8), 55.0, dtype=np.float32), "telemetry": telemetry(np.arange(4))})
        gen_live = sink.source_generation
        sink.reset_replay_continuity()
        self.assertEqual(sink.source_generation, gen_live)
        self.assertEqual(len(sink.raw_snapshot(1.0)), 4)

        # Stale queued live block from pre-replay generation (gen0) is rejected even though
        # is_replay is now False again!
        sink._ingest_block(
            np.full((4, 8), 999.0, dtype=np.float32),
            telemetry(np.arange(10, 14)),
            100.0,
            live=True,
            expected_generation=gen0,
        )
        post_raw = sink.raw_snapshot(1.0)
        self.assertEqual(len(post_raw), 4)
        self.assertTrue(np.all(post_raw == 55.0))

    def test_pre_lock_generation_rejection_atomic_flush_barrier_and_dispatcher_gc(self):
        import eeg_stream

        # 1. Pre-_capture_lock stale live step() paused in _prepare_frame across enter+exit replay
        #    must NOT record, notify listeners, or ingest into rings even though is_replay is False again.
        sink = DisplaySink(1.0, sample_rate=250, notch="off")
        observed = []
        sink.add_raw_listener(lambda eeg, _aux, _t, rec_idx: observed.append((float(eeg[0, 0]), rec_idx)))

        entered_prepare = Event()
        resume_prepare = Event()
        live_tid = []
        real_prepare = eeg_stream._prepare_frame

        def gated_prepare(eeg, aux):
            if live_tid and get_ident() == live_tid[0]:
                entered_prepare.set()
                self.assertTrue(resume_prepare.wait(5.0))
            return real_prepare(eeg, aux)

        def stale_live_worker():
            live_tid.append(get_ident())
            sink.step({
                "eeg": np.full((10, 8), 321.0, dtype=np.float32),
                "telemetry": telemetry(np.arange(10)),
            })

        with tempfile.TemporaryDirectory() as td:
            rec_path = Path(td) / "stale_guard.gteg"
            sink.recorder.start(rec_path, simulated=True, overwrite=True)
            with patch("eeg_stream._prepare_frame", side_effect=gated_prepare):
                t_live = Thread(target=stale_live_worker)
                t_live.start()
                self.assertTrue(entered_prepare.wait(5.0))
                sink.begin_replay()
                sink.end_replay()
                self.assertFalse(sink.is_replay)
                resume_prepare.set()
                t_live.join(timeout=5.0)
                self.assertFalse(t_live.is_alive())
            self.assertTrue(sink.flush_raw_listeners(timeout=2.0))
            self.assertEqual(sink.recorder.sample_count, 0)
            self.assertEqual(observed, [])
            self.assertEqual(len(sink.raw_snapshot(1.0)), 0)
            sink.recorder.stop()

        # 2. Atomic capture-to-flush barrier: flush_raw_listeners() waits for any in-flight step()
        #    inside _capture_lock (after recorder.capture accepted the final frame) AND for the
        #    dispatcher thread to deliver that frame before returning True.
        sink2 = DisplaySink(1.0, sample_rate=250, notch="off")
        delivered = []
        sink2.add_raw_listener(lambda eeg, _aux, _t, rec_idx: delivered.append((rec_idx, len(eeg))))

        in_enqueue = Event()
        allow_enqueue = Event()
        orig_enqueue = sink2._enqueue_raw_listeners

        def gated_enqueue(*args, **kwargs):
            in_enqueue.set()
            self.assertTrue(allow_enqueue.wait(5.0))
            return orig_enqueue(*args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            rec_path2 = Path(td) / "atomic_barrier.gteg"
            sink2.recorder.start(rec_path2, simulated=True, overwrite=True)
            with patch.object(sink2, "_enqueue_raw_listeners", side_effect=gated_enqueue):
                t_step = Thread(
                    target=lambda: sink2.step({
                        "eeg": np.full((10, 8), 12.0, dtype=np.float32),
                        "telemetry": telemetry(np.arange(10)),
                    })
                )
                t_step.start()
                self.assertTrue(in_enqueue.wait(5.0))
                # Recorder ALREADY accepted all 10 scans, but _enqueue_raw_listeners has not run yet.
                self.assertEqual(sink2.recorder.sample_count, 10)
                sink2.recorder.seal()

                flush_result = []
                flush_done = Event()

                def run_flush():
                    flush_result.append(sink2.flush_raw_listeners(timeout=2.0))
                    flush_done.set()

                t_flush = Thread(target=run_flush)
                t_flush.start()
                # flush_raw_listeners MUST block on _capture_lock rather than returning early!
                self.assertFalse(flush_done.wait(0.05))

                allow_enqueue.set()
                self.assertTrue(flush_done.wait(5.0))
                t_flush.join(timeout=5.0)
                t_step.join(timeout=5.0)
                self.assertFalse(t_flush.is_alive())
                self.assertFalse(t_step.is_alive())
            self.assertEqual(flush_result, [True])
            self.assertEqual(delivered, [(0, 10)])
            sink2.recorder.stop()

        # 3. _run_listener_dispatcher clears its loop variable `listener = None` in finally:,
        #    so an unregistered bound listener can be garbage-collected immediately without
        #    waiting for another frame to arrive.
        class _EphemeralListener:
            def __init__(self):
                self.seen = 0

            def on_frame(self, _eeg, _aux, _arrived, _rec_idx):
                self.seen += 1

        sink3 = DisplaySink(1.0, sample_rate=250, notch="off")
        ephemeral = _EphemeralListener()
        ephemeral_ref = weakref.ref(ephemeral)
        sink3.add_raw_listener(ephemeral.on_frame)
        sink3.step({"eeg": np.ones((4, 8), dtype=np.float32), "telemetry": telemetry(np.arange(4))})
        self.assertTrue(sink3.flush_raw_listeners(timeout=2.0))
        self.assertEqual(ephemeral.seen, 1)
        sink3.remove_raw_listener(ephemeral.on_frame)
        del ephemeral
        gc.collect()
        self.assertIsNone(ephemeral_ref())


class SecondAuditStreamAndCsvTests(unittest.TestCase):
    """Regression coverage for F02, F08, and F21 in CsvRecordSink and DisplaySink."""

    def test_f02_csv_record_sink_surfaces_disk_full_error_and_removes_zero_byte_file(self):
        import csv
        import errno
        import threading
        from eeg_stream import CsvRecordSink

        with tempfile.TemporaryDirectory() as td:
            # 1. stop() is the FIRST observer of a failed final write and MUST surface OSError
            csv_path = Path(td) / "disk_full.csv"
            sink = CsvRecordSink(csv_path, sample_rate=250.0, raw=True, notch="off")
            sink.start()
            actual_path = sink.file_path
            self.assertIsNotNone(actual_path)

            def _boom_savetxt(*_args, **_kwargs):
                raise OSError(errno.ENOSPC, "No space left on device")

            with patch("eeg_stream.np.savetxt", side_effect=_boom_savetxt):
                sink.step({
                    "eeg": np.ones((10, 8), dtype=np.float32),
                    "telemetry": telemetry(np.arange(10)),
                })
                with self.assertRaisesRegex(OSError, "No space left"):
                    sink.stop()
            self.assertEqual(sink.written_samples, 0)
            self.assertIn("No space left", sink.error)
            assert actual_path is not None
            self.assertFalse(actual_path.exists())

            # 2. Repeated stop() while real file write is blocked must NEVER close the live worker's fd;
            #    releasing the write must preserve all 3 accepted scans on disk.
            gated_csv = Path(td) / "gated_stop.csv"
            gated = CsvRecordSink(gated_csv, sample_rate=250.0, raw=True, notch="off")
            gated._shutdown_timeout_s = 0.05
            write_entered = threading.Event()
            release_write = threading.Event()
            real_write_block = gated._write_block

            def _gated_write(full_block):
                write_entered.set()
                if not release_write.wait(timeout=5.0):
                    raise TimeoutError("Test did not release gated CSV write")
                return real_write_block(full_block)

            gated._write_block = _gated_write
            gated.start()
            eeg_3 = np.zeros((3, 8), dtype=np.float32)
            eeg_3[:, 0] = [11.0, 22.0, 33.0]
            aux_3 = telemetry([101, 102, 103])
            try:
                gated.step({"eeg": eeg_3, "telemetry": aux_3})
                self.assertTrue(write_entered.wait(timeout=2.0), "CSV worker never entered write")
                with self.assertRaisesRegex(OSError, "timed out"):
                    gated.stop()
                # Second stop while worker is STILL blocked must still keep the worker's fd open
                with self.assertRaisesRegex(OSError, "timed out"):
                    gated.stop()
            finally:
                release_write.set()
            # Final stop after write unblocks finishes cleanly with zero error
            gated._shutdown_timeout_s = 5.0
            gated.stop()
            self.assertEqual(gated.error, "")
            self.assertEqual(gated.written_samples, 3)
            assert gated.file_path is not None
            with gated.file_path.open("r", encoding="utf-8") as fh:
                saved_rows = list(csv.DictReader(fh, skipinitialspace=True))
            self.assertEqual(len(saved_rows), 3)
            self.assertEqual([float(r["Fz"]) for r in saved_rows], [11.0, 22.0, 33.0])
            self.assertEqual([int(float(r["Counter"])) for r in saved_rows], [101, 102, 103])

    def test_f08_csv_record_sink_preserves_counter_gap_timing_and_per_channel_nan_recovery(self):
        import csv
        from eeg_stream import CsvRecordSink

        with tempfile.TemporaryDirectory() as td:
            # 1. Raw CSV preserves hardware counter gap timing (100, 101 [val=0], 105 -> 0.0, 0.004, 0.020 s)
            raw_csv = Path(td) / "gap_raw.csv"
            raw_sink = CsvRecordSink(raw_csv, sample_rate=250.0, raw=True, notch="off")
            raw_sink.start()
            eeg_gap = np.zeros((3, 8), dtype=np.float32)
            eeg_gap[:, 0] = [4.0, 77.0, 9.0]
            aux_gap = telemetry([100, 101, 105])
            aux_gap[1, 8] = 0.0  # middle row invalid
            raw_sink.step({"eeg": eeg_gap, "telemetry": aux_gap})
            raw_sink.stop()

            assert raw_sink.file_path is not None
            with raw_sink.file_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f, skipinitialspace=True))
            self.assertEqual(len(rows), 3)
            self.assertAlmostEqual(float(rows[0]["Time"]), 0.0, places=6)
            self.assertAlmostEqual(float(rows[1]["Time"]), 0.004, places=6)
            self.assertAlmostEqual(float(rows[2]["Time"]), 0.020, places=6)
            self.assertAlmostEqual(float(rows[0]["Fz"]), 4.0, places=5)
            self.assertTrue(np.isnan(float(rows[1]["Fz"])))
            self.assertAlmostEqual(float(rows[2]["Fz"]), 9.0, places=5)

            # 2. Filtered CSV recovers immediately on Fz after a single NaN without poisoning subsequent samples
            filt_csv = Path(td) / "nan_filtered.csv"
            filt_sink = CsvRecordSink(filt_csv, sample_rate=250.0, raw=False, notch="60")
            filt_sink.start()
            n = 200
            t = np.arange(n, dtype=np.float64) / 250.0
            eeg_f = np.tile((15.0 * np.sin(2.0 * np.pi * 10.0 * t))[:, None], (1, 8)).astype(np.float32)
            eeg_f[50, 0] = np.nan  # single NaN on Fz only; C3..PO8 stay clean
            filt_sink.step({"eeg": eeg_f, "telemetry": telemetry(np.arange(1, n + 1))})
            filt_sink.stop()

            assert filt_sink.file_path is not None
            with filt_sink.file_path.open("r", encoding="utf-8") as f:
                f_rows = list(csv.DictReader(f, skipinitialspace=True))
            self.assertEqual(len(f_rows), n)
            self.assertTrue(np.isnan(float(f_rows[50]["Fz"])))
            self.assertTrue(np.isfinite(float(f_rows[50]["C3"])))
            post_fz = [float(r["Fz"]) for r in f_rows[55:]]
            self.assertTrue(all(np.isfinite(v) for v in post_fz))

    def test_f21_display_sink_does_not_copy_expired_seed_battery_onto_final_scan(self):
        sink = DisplaySink(20.0, sample_rate=250, notch="off")
        sink.begin_replay()
        n = 3750  # 15.0 s seed block (> 10.0 s battery hold)
        eeg = np.ones((n, 8), dtype=np.float32)
        aux = telemetry(np.arange(n))
        aux[:, 6] = np.nan
        aux[0, 6] = 88.0  # valid battery only 14.996 s before end of block
        sink.step_replay(eeg, aux)
        _raw, _spec, status_aux, _age, _last, _rev = sink.display_snapshot(1.0)
        self.assertTrue(np.isnan(status_aux[6]))
        b_lvl, b_age = sink.battery_status()
        self.assertEqual(b_lvl, 88.0)
        self.assertGreater(b_age, 10.0)


if __name__ == "__main__":
    unittest.main()
