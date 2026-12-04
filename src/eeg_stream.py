"""Bounded, synchronized live display data. Values entering the EEG buffer are µV."""

from collections.abc import Mapping
from datetime import datetime
import logging
from numbers import Real
import os
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Condition, Event, Lock, Thread, current_thread
import time as _time
from time import monotonic
import weakref

import gpype as gp
import numpy as np
from scipy.signal import butter, iirnotch, lfilter, lfilter_zi, sosfilt, sosfilt_zi
from eeg_recording import RawRecorder

_logger = logging.getLogger(__name__)
_LISTENER_ERROR_LOG_INTERVAL_S = 5.0
MAX_HISTORY_SECONDS = 3600.0
_LISTENER_QUEUE_MAXSIZE = 512
_FAST_LISTENER_WAIT_S = 0.01
_DISPATCH_STOP = object()


class _ListenerDispatchState:
    """Shared synchronization state between DisplaySink and its daemon dispatcher."""

    __slots__ = ("cond", "pending", "stopped")

    def __init__(self) -> None:
        self.cond = Condition()
        self.pending = 0
        self.stopped = False


def _stop_listener_dispatcher(dispatch_queue: Queue, state: _ListenerDispatchState) -> None:
    with state.cond:
        if state.stopped:
            return
        state.stopped = True
        state.cond.notify_all()
    while True:
        try:
            dispatch_queue.put_nowait(_DISPATCH_STOP)
            break
        except Full:
            try:
                dropped = dispatch_queue.get_nowait()
            except Empty:
                break
            if dropped is not _DISPATCH_STOP:
                with state.cond:
                    state.pending = max(0, state.pending - 1)
                    if state.pending == 0:
                        state.cond.notify_all()
                dropped[-1].set()


def _run_listener_dispatcher(
    sink_ref: weakref.ref,
    dispatch_queue: Queue,
    state: _ListenerDispatchState,
) -> None:
    while True:
        try:
            item = dispatch_queue.get(timeout=0.5)
        except Empty:
            if state.stopped or sink_ref() is None:
                return
            continue
        if item is _DISPATCH_STOP:
            return
        listeners, raw_eeg, aux_ro, arrived, rec_idx, expected_gen, done = item
        item = None
        sink = sink_ref()
        listener = None
        active = None
        try:
            if sink is not None and not state.stopped:
                if expected_gen is None or sink._source_generation == expected_gen:
                    active = sink._raw_listeners
                    for listener in listeners:
                        if listener not in active:
                            continue
                        if expected_gen is not None and sink._source_generation != expected_gen:
                            break
                        try:
                            listener(raw_eeg, aux_ro, arrived, rec_idx)
                        except Exception:
                            sink._log_listener_error(listener)
        finally:
            listener = None
            active = None
            sink = None
            listeners = None
            raw_eeg = None
            aux_ro = None
            with state.cond:
                state.pending = max(0, state.pending - 1)
                if state.pending == 0:
                    state.cond.notify_all()
            done.set()
            done = None


def _extract_device_serial(port_context_in) -> str | None:
    if not isinstance(port_context_in, Mapping):
        return None
    keys_cls = gp.Constants.Keys
    serial_keys = tuple(dict.fromkeys((
        getattr(keys_cls, "DEVICE_SERIAL", "device_serial"),
        "device_serial",
        "serial",
        "serial_number",
    )))
    queue: list[Mapping] = []
    for port in ("eeg", "telemetry"):
        meta = port_context_in.get(port)
        if isinstance(meta, Mapping):
            queue.append(meta)
    for meta in port_context_in.values():
        if isinstance(meta, Mapping):
            queue.append(meta)
    seen: set[int] = set()
    idx = 0
    while idx < len(queue):
        cur = queue[idx]
        idx += 1
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        for key in serial_keys:
            val = cur.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        for val in cur.values():
            if isinstance(val, Mapping):
                queue.append(val)
    return None


def _validate_seconds(seconds):
    if isinstance(seconds, (bool, np.bool_)) or not np.isfinite(seconds) or seconds < 0:
        raise ValueError("Requested history duration must be finite and nonnegative")


def _prepare_frame(eeg, aux):
    eeg_copy = np.array(eeg, dtype=np.float32, copy=True)
    aux_view = np.asarray(aux)
    if eeg_copy.ndim != 2 or eeg_copy.shape[1] != 8 or aux_view.shape != (len(eeg_copy), 9):
        raise ValueError("Expected synchronized N×8 EEG and N×9 telemetry")
    return eeg_copy, aux_view


class _StreamingNotch:
    """Keep independent causal filter state for each EEG channel."""

    def __init__(self, frequency, sample_rate):
        self.b, self.a = iirnotch(frequency, Q=30, fs=sample_rate)
        self.steady = lfilter_zi(self.b, self.a)[:, None]
        self.state = np.full((len(self.steady), 8), np.nan)

    def apply(self, samples, finite, boundaries):
        filtered = np.full_like(samples, np.nan)
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            valid = finite[start]
            self.state[:, ~valid] = np.nan
            if not valid.any():
                continue
            segment = samples[start:end, valid]
            state = self.state[:, valid]
            # A fresh segment starts at its own DC level, independent of old data.
            initial = np.where(np.isnan(state), self.steady * segment[0], state)
            filtered[start:end, valid], self.state[:, valid] = lfilter(
                self.b, self.a, segment, axis=0, zi=initial
            )
        return filtered


class DisplaySink(gp.INode):
    """Keep aligned raw and notch-filtered histories for the eight Unicorn channels."""

    def __init__(self, seconds, sample_rate=gp.HybridBlack.SAMPLING_RATE, notch="off"):
        ports = [gp.IPort.Configuration(name=name) for name in ("eeg", "telemetry")]
        super().__init__(input_ports=ports, name="Viewer display")
        if isinstance(sample_rate, (bool, np.bool_)):
            raise ValueError("Sample rate must be positive and finite")
        self.sample_rate = float(sample_rate)
        if not np.isfinite(self.sample_rate) or self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive and finite")
        if (
            isinstance(seconds, (bool, np.bool_))
            or not np.isfinite(seconds)
            or seconds <= 0
            or seconds > MAX_HISTORY_SECONDS
        ):
            raise ValueError(
                f"History duration must be positive, finite, and at most {MAX_HISTORY_SECONDS:g} seconds"
            )
        self.recorder = RawRecorder(self.sample_rate)
        self._display_samples = max(1, round(seconds * self.sample_rate))
        self.max_seconds = self._display_samples / self.sample_rate
        # A full-span STFT needs one earlier epoch and room to align its 1/16-epoch hop.
        self._capacity = 2 * self._display_samples + (self._display_samples + 15) // 16
        self._filters = {
            str(hz): _StreamingNotch(hz, self.sample_rate)
            for hz in (50, 60) if hz < self.sample_rate / 2
        }
        self._rings = {
            mode: np.empty((self._capacity, 8), dtype=np.float32)
            for mode in ("off", *self._filters)
        }
        self._capture_lock = Lock()
        self._lock = Lock()
        self._raw_listeners = ()
        self._listener_error_state = {}
        self._listener_queue: Queue | None = None
        self._listener_state: _ListenerDispatchState | None = None
        self._listener_thread: Thread | None = None
        self._listener_finalizer: weakref.finalize | None = None
        self._base_recorder_capture = self.recorder.capture
        capture_ref = weakref.WeakMethod(self._capture_with_listeners)
        recorder_ref = weakref.ref(self.recorder)

        def _recorder_capture(eeg, aux, arrived):
            capture = capture_ref()
            if capture is not None:
                return capture(eeg, aux, arrived)
            recorder = recorder_ref()
            if recorder is not None:
                return RawRecorder.capture(recorder, eeg, aux, arrived)
            return None

        self.recorder.capture = _recorder_capture
        self._replay_active = False
        self._pending_live_setup = False
        self._device_serial: str | None = None
        self._source_generation = 0
        self._last_device_scan = self._aux = None
        self._battery_level: float | None = None
        self._battery_scan_time: float | None = None
        self._revision = 0
        self._notch = None
        self._reset_history()
        self.set_notch(notch)

    @property
    def device_serial(self) -> str | None:
        return self._device_serial

    @device_serial.setter
    def device_serial(self, serial: str | None) -> None:
        cleaned = serial.strip() if isinstance(serial, str) and serial.strip() else None
        with self._lock:
            self._device_serial = cleaned

    @property
    def source_generation(self) -> int:
        return self._source_generation

    @property
    def is_replay(self) -> bool:
        return self._replay_active

    @is_replay.setter
    def is_replay(self, active: bool) -> None:
        flag = bool(active)
        with self._capture_lock:
            with self._lock:
                was_active = self._replay_active
                self._replay_active = flag
                if was_active != flag:
                    self._source_generation += 1
                    if not flag and self._pending_live_setup:
                        self._pending_live_setup = False
                        self._last_device_scan = self._aux = None
                        self._reset_history()
                        self._revision += 1

    def _ensure_listener_dispatcher(self) -> tuple[Queue, _ListenerDispatchState]:
        with self._lock:
            if (
                self._listener_thread is None
                or not self._listener_thread.is_alive()
                or self._listener_queue is None
                or self._listener_state is None
                or self._listener_state.stopped
            ):
                dispatch_queue: Queue = Queue(maxsize=_LISTENER_QUEUE_MAXSIZE)
                state = _ListenerDispatchState()
                thread = Thread(
                    target=_run_listener_dispatcher,
                    args=(weakref.ref(self), dispatch_queue, state),
                    name="Unicorn raw listener dispatch",
                    daemon=True,
                )
                self._listener_queue = dispatch_queue
                self._listener_state = state
                self._listener_thread = thread
                self._listener_finalizer = weakref.finalize(
                    self, _stop_listener_dispatcher, dispatch_queue, state,
                )
                thread.start()
            return self._listener_queue, self._listener_state

    def flush_raw_listeners(self, timeout: float = 2.0) -> bool:
        """Wait until queued/in-flight raw listener deliveries finish (or ``timeout`` elapses)."""
        if isinstance(timeout, (bool, np.bool_)) or not isinstance(timeout, Real):
            timeout_s = 0.0
        else:
            timeout_s = float(timeout)
            if not np.isfinite(timeout_s) or timeout_s < 0.0:
                timeout_s = 0.0
        with self._lock:
            thread = self._listener_thread
        if thread is not None and current_thread() is thread:
            return True
        # Serialize with any in-flight step()/step_replay()/_capture_with_listeners()
        # so frames accepted before recorder.seal() have incremented state.pending.
        with self._capture_lock:
            pass
        with self._lock:
            state = self._listener_state
            thread = self._listener_thread
        if state is None or thread is None or current_thread() is thread:
            return True
        deadline = _time.monotonic() + timeout_s
        with state.cond:
            while state.pending > 0 and not state.stopped:
                remaining = deadline - _time.monotonic()
                if remaining <= 0.0:
                    return False
                state.cond.wait(timeout=remaining)
            return state.pending == 0 or state.stopped

    def _log_listener_error(self, listener):
        now = monotonic()
        key = id(listener)
        with self._lock:
            state = self._listener_error_state.get(key)
            if state is not None and 0 <= now - state[0] < _LISTENER_ERROR_LOG_INTERVAL_S:
                state[1] += 1
                return
            suppressed = state[1] if state is not None else 0
            self._listener_error_state[key] = [now, 0]
        suffix = f" ({suppressed} suppressed)" if suppressed else ""
        _logger.warning("Raw frame listener %r failed%s", listener, suffix, exc_info=True)

    def _enqueue_raw_listeners(
        self, eeg, aux, arrived, recorded_sample_index=None, *, expected_generation=None,
    ) -> Event | None:
        """Non-blockingly enqueue a raw listener dispatch; returns an Event to wait on outside locks."""
        listeners = self._raw_listeners
        if not listeners or not len(eeg):
            return None
        if expected_generation is not None and self._source_generation != expected_generation:
            return None
        raw_eeg = np.array(eeg, dtype=np.float32, copy=True)
        aux_view = np.asarray(aux)
        cnt_col = aux_view[:, 7]
        needs_f64 = bool(
            len(cnt_col)
            and np.any(np.isfinite(cnt_col) & (cnt_col >= (1 << 24)))
        )
        aux_ro = np.array(aux_view, dtype=np.float64 if needs_f64 else np.float32, copy=True)
        raw_eeg.setflags(write=False)
        aux_ro.setflags(write=False)

        dispatch_queue, state = self._ensure_listener_dispatcher()
        done = Event()
        item = (listeners, raw_eeg, aux_ro, arrived, recorded_sample_index, expected_generation, done)
        with state.cond:
            if state.stopped:
                return None
            state.pending += 1
            should_wait = state.pending == 1
        while True:
            try:
                dispatch_queue.put_nowait(item)
                break
            except Full:
                try:
                    dropped = dispatch_queue.get_nowait()
                except Empty:
                    continue
                if dropped is _DISPATCH_STOP:
                    try:
                        dispatch_queue.put_nowait(_DISPATCH_STOP)
                    except Full:
                        pass
                    with state.cond:
                        state.pending = max(0, state.pending - 1)
                        if state.pending == 0:
                            state.cond.notify_all()
                    done.set()
                    return None
                with state.cond:
                    state.pending = max(0, state.pending - 1)
                    if state.pending == 0:
                        state.cond.notify_all()
                dropped[-1].set()
        if should_wait and current_thread() is not self._listener_thread:
            return done
        return None

    def _notify_raw_listeners(
        self, eeg, aux, arrived, recorded_sample_index=None, *, expected_generation=None,
    ):
        wait_done = self._enqueue_raw_listeners(
            eeg,
            aux,
            arrived,
            recorded_sample_index,
            expected_generation=expected_generation,
        )
        if wait_done is not None:
            wait_done.wait(_FAST_LISTENER_WAIT_S)

    def _capture_with_listeners(self, eeg, aux, arrived):
        with self._capture_lock:
            recorded_sample_index = self._base_recorder_capture(eeg, aux, arrived)
            wait_done = self._enqueue_raw_listeners(
                eeg,
                aux,
                arrived,
                recorded_sample_index,
                expected_generation=self._source_generation,
            )
        if wait_done is not None:
            wait_done.wait(_FAST_LISTENER_WAIT_S)
        return recorded_sample_index

    def add_raw_listener(self, listener):
        """Register ``listener(eeg_f32, telemetry_arr, arrival_mono_s, recorded_sample_index)``."""
        if not callable(listener):
            raise TypeError("Raw frame listener must be callable")
        with self._lock:
            if listener not in self._raw_listeners:
                self._raw_listeners = (*self._raw_listeners, listener)
        self._ensure_listener_dispatcher()

    def remove_raw_listener(self, listener):
        """Unregister a previously added raw frame listener."""
        with self._lock:
            kept = []
            for fn in self._raw_listeners:
                if fn == listener:
                    self._listener_error_state.pop(id(fn), None)
                else:
                    kept.append(fn)
            self._raw_listeners = tuple(kept)
            self._listener_error_state.pop(id(listener), None)

    def setup(self, data, port_context_in):
        context = super().setup(data, port_context_in)
        keys = gp.Constants.Keys
        for port, width in (("eeg", 8), ("telemetry", 9)):
            metadata = port_context_in[port]
            if metadata.get(keys.SAMPLING_RATE) != self.sample_rate:
                raise ValueError(f"{port} reports {metadata.get(keys.SAMPLING_RATE)} Hz; "
                                 f"expected {self.sample_rate:g} Hz")
            if metadata.get(keys.CHANNEL_COUNT) != width:
                raise ValueError(f"Expected {width} {port} channels")
        extracted_serial = _extract_device_serial(port_context_in)
        with self._capture_lock:
            with self._lock:
                self._device_serial = extracted_serial
                if self._replay_active:
                    self._pending_live_setup = True
                else:
                    self._pending_live_setup = False
                    self._last_device_scan = self._aux = None
                    self._reset_history()
                    self._source_generation += 1
                    self._revision += 1
        return context

    def set_notch(self, notch):
        """Select a spectral history, including previously acquired samples."""
        if notch not in self._rings:
            raise ValueError(f"Supported spectrum notch settings at {self.sample_rate:g} Hz: "
                             f"{', '.join(self._rings)}")
        with self._lock:
            if self._notch != notch:
                self._notch = notch
                self._revision += 1

    def _reset_history(self):
        self._next = self._size = 0
        self._last_sample_index = -1
        self._counter = None
        self._underruns = 0
        self._battery_level = None
        self._battery_scan_time = None
        for filt in self._filters.values():
            filt.state.fill(np.nan)

    def _write(self, blocks):
        size = min(len(blocks["off"]), self._capacity)
        if size == 0:
            return
        first = min(size, self._capacity - self._next)
        for mode, ring in self._rings.items():
            tail = blocks[mode][-size:]
            ring[self._next:self._next + first] = tail[:first]
            ring[:size - first] = tail[first:]
        self._next = (self._next + size) % self._capacity
        self._size = min(self._capacity, self._size + size)

    def _write_gap(self, count):
        # A dropped hour costs at most one ring fill, with no dense gap allocation.
        gap = np.broadcast_to(np.float32(np.nan), (min(count, self._capacity), 8))
        self._write(dict.fromkeys(self._rings, gap))
        self._last_sample_index += int(count)
        for filt in self._filters.values():
            filt.state.fill(np.nan)

    def _write_eeg(self, eeg):
        finite = np.isfinite(eeg)
        eeg[~finite] = np.nan
        # Keep a healthy channel's state when a neighboring electrode is missing.
        changes = np.flatnonzero(np.any(finite[1:] != finite[:-1], axis=1)) + 1
        boundaries = np.r_[0, changes, len(eeg)]
        blocks = {"off": eeg}
        for mode, filt in self._filters.items():
            blocks[mode] = filt.apply(eeg, finite, boundaries)
        self._write(blocks)
        self._last_sample_index += len(eeg)

    def _align_counter(self, count):
        if self._counter is None:
            # Before the first device tick there is no anchor for its arrival.
            missing = self._underruns
        else:
            delta = count - self._counter
            if delta <= 0:
                max_wrap_gap = min(2**31 - 1, max(self._capacity, int(3600 * self.sample_rate)))
                wrap_delta = (count - self._counter) & 0xFFFFFFFF
                if (
                    self._counter >= 2**32 - max_wrap_gap
                    and 0 < wrap_delta <= max_wrap_gap
                ):
                    delta = wrap_delta
                else:
                    self._reset_history()
                    return True
            missing = delta - 1
        if missing:
            self._write_gap(missing)
        self._underruns = 0
        return False

    def _ingest_block(self, eeg, aux, arrived, *, live=False, replay=False, expected_generation=None):
        batt = aux[:, 6].astype(np.float64)
        counts = aux[:, 7].astype(np.float64)
        validation = aux[:, 8].astype(np.float64)
        # HybridBlack emits zero-filled rows when the host queue underruns.
        underrun = (counts == 0) & (validation == 0)
        counted = (
            np.isfinite(counts) & (counts >= 0) & (counts < 2**32)
            & (counts == np.floor(counts)) & np.isfinite(validation) & ~underrun
        )
        eeg[validation != 1] = np.nan
        # Batch consecutive device ticks, host underruns and unknown counters.
        breaks = (counted[1:] != counted[:-1]) | (underrun[1:] != underrun[:-1])
        breaks |= counted[1:] & (counts[1:] != counts[:-1] + 1)
        boundaries = np.r_[0, np.flatnonzero(breaks) + 1, len(eeg)]
        valid_counted = counted & (validation == 1)
        with self._lock:
            if expected_generation is not None and self._source_generation != expected_generation:
                return
            if live and self._replay_active:
                return
            if replay and not self._replay_active:
                return
            latest_valid_aux = None
            latest_fallback_aux = None
            surviving_block_battery = None
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                if counted[start]:
                    if self._align_counter(int(counts[start])):
                        latest_valid_aux = None
                        latest_fallback_aux = None
                        surviving_block_battery = None
                    self._write_eeg(eeg[start:end])
                    self._counter = int(counts[end - 1])
                    # The block arrival time refers to its final slot. Host
                    # placeholders after this scan are not evidence of device activity.
                    self._last_device_scan = arrived - (len(eeg) - end) / self.sample_rate
                    valid_rows = np.flatnonzero(valid_counted[start:end])
                    if valid_rows.size:
                        latest_valid_aux = aux[start + int(valid_rows[-1])]
                    seg_batt = batt[start:end]
                    batt_rows = np.flatnonzero(
                        valid_counted[start:end] & np.isfinite(seg_batt)
                        & (seg_batt >= 0.0) & (seg_batt <= 100.0)
                    )
                    if batt_rows.size:
                        batt_idx = start + int(batt_rows[-1])
                        self._battery_level = surviving_block_battery = float(seg_batt[int(batt_rows[-1])])
                        self._battery_scan_time = arrived - (len(eeg) - 1 - batt_idx) / self.sample_rate
                    latest_fallback_aux = aux[end - 1]
                elif underrun[start]:
                    # Show a live gap while waiting. Only the next real counter
                    # can establish how much device time elapsed. Provisional
                    # slots must not evict measurements or reset filter history.
                    self._underruns += int(end - start)
                    latest_fallback_aux = aux[end - 1]
                else:
                    # The clock origin is unknown. Keep only this invalid span.
                    self._reset_history()
                    self._last_device_scan = None
                    latest_valid_aux = None
                    surviving_block_battery = None
                    self._write_gap(end - start)
                    latest_fallback_aux = aux[end - 1]
            selected_aux = latest_valid_aux if latest_valid_aux is not None else latest_fallback_aux
            if selected_aux is None:
                self._aux = None
            else:
                out_aux = selected_aux.copy()
                if (
                    self._battery_scan_time is not None
                    and (arrived - self._battery_scan_time) > 10.0
                ):
                    out_aux[6] = np.nan
                elif (
                    self._battery_scan_time is not None
                    and (arrived - self._battery_scan_time) <= 10.0
                    and surviving_block_battery is not None
                    and out_aux[8] == 1
                    and not (np.isfinite(out_aux[6]) and 0.0 <= out_aux[6] <= 100.0)
                ):
                    out_aux[6] = surviving_block_battery
                self._aux = out_aux
            self._revision += 1

    def begin_replay(self) -> None:
        """Enter read-only `.gteg` replay mode and clear prior live stream state."""
        with self._capture_lock:
            with self._lock:
                self._replay_active = True
                self._last_device_scan = self._aux = None
                self._reset_history()
                self._source_generation += 1
                self._revision += 1

    def reset_replay_continuity(self) -> None:
        """Reset replay ring/filter/counter continuity at an archive loop boundary."""
        with self._capture_lock:
            with self._lock:
                if not self._replay_active:
                    return
                self._last_device_scan = self._aux = None
                self._reset_history()
                self._source_generation += 1
                self._revision += 1

    def step_replay(self, eeg, aux) -> None:
        """Ingest an N×8 EEG and N×9 telemetry replay block without recording."""
        entry_gen = self._source_generation
        if not self._replay_active:
            return
        eeg_block, aux_block = _prepare_frame(eeg, aux)
        if not len(eeg_block):
            return
        arrived = monotonic()
        with self._capture_lock:
            if not self._replay_active or self._source_generation != entry_gen:
                return
            generation = entry_gen
            wait_done = self._enqueue_raw_listeners(
                eeg_block,
                aux_block,
                arrived,
                recorded_sample_index=None,
                expected_generation=generation,
            )
        if wait_done is not None:
            wait_done.wait(_FAST_LISTENER_WAIT_S)
        self._ingest_block(
            eeg_block,
            aux_block,
            arrived,
            replay=True,
            expected_generation=generation,
        )

    def end_replay(self) -> None:
        """Exit `.gteg` replay mode and clear replay history for live resumption."""
        with self._capture_lock:
            with self._lock:
                self._replay_active = False
                self._pending_live_setup = False
                self._last_device_scan = self._aux = None
                self._reset_history()
                self._source_generation += 1
                self._revision += 1

    def shift_replay_timestamps(self, delta_seconds: float) -> None:
        """Advance replay scan and battery timestamps after display unpause."""
        if isinstance(delta_seconds, (bool, np.bool_)) or not isinstance(delta_seconds, Real):
            return
        try:
            delta = float(delta_seconds)
        except (TypeError, ValueError, OverflowError):
            return
        if not np.isfinite(delta) or delta <= 0:
            return
        now = monotonic()
        with self._lock:
            if not self._replay_active:
                return
            if self._last_device_scan is not None:
                self._last_device_scan = min(now, self._last_device_scan + delta)
            if self._battery_scan_time is not None:
                self._battery_scan_time = min(now, self._battery_scan_time + delta)

    def step(self, data):
        entry_gen = self._source_generation
        if self._replay_active:
            return {}
        eeg, aux = _prepare_frame(data["eeg"], data["telemetry"])
        if not len(eeg):
            return {}

        arrived = monotonic()
        with self._capture_lock:
            if self._replay_active or self._source_generation != entry_gen:
                return {}
            recorded_sample_index = self._base_recorder_capture(eeg, aux, arrived)
            generation = entry_gen
            wait_done = self._enqueue_raw_listeners(
                eeg,
                aux,
                arrived,
                recorded_sample_index,
                expected_generation=generation,
            )
        if wait_done is not None:
            wait_done.wait(_FAST_LISTENER_WAIT_S)
        self._ingest_block(eeg, aux, arrived, live=True, expected_generation=generation)
        return {}

    def _history(self, mode, seconds, *, extended=False):
        _validate_seconds(seconds)
        limit = self._capacity if extended else self._display_samples
        size = min(round(min(seconds, limit / self.sample_rate) * self.sample_rate),
                   self._size + self._underruns)
        pending = min(size, self._underruns)
        committed = size - pending
        start = (self._next - committed) % self._capacity
        ring = self._rings[mode]
        if not pending and start + size <= self._capacity:
            return ring[start:start + size].copy()
        result = np.empty((size, ring.shape[1]), dtype=ring.dtype)
        first = min(committed, self._capacity - start)
        result[:first] = ring[start:start + first]
        result[first:committed] = ring[:committed - first]
        result[committed:] = np.nan
        return result

    def _status(self):
        now = monotonic()
        aux = None if self._aux is None else self._aux.copy()
        if (
            aux is not None
            and self._battery_scan_time is not None
            and (now - self._battery_scan_time) > 10.0
        ):
            aux[6] = np.nan
        age = None if self._last_device_scan is None else now - self._last_device_scan
        return aux, age

    def battery_status(self) -> tuple[float | None, float | None]:
        """Return latest valid finite battery percentage and its age in seconds."""
        with self._lock:
            age = None if self._battery_scan_time is None else monotonic() - self._battery_scan_time
            return self._battery_level, age

    def raw_snapshot(self, seconds):
        """Return the last requested duration of raw, gap-masked EEG (samples × 8)."""
        with self._lock:
            return self._history("off", seconds)

    def analysis_snapshot(self, seconds):
        """Return the selected spectral input for the last requested duration."""
        with self._lock:
            return self._history(self._notch, seconds)

    def snapshot(self, seconds):
        """Return raw EEG, latest telemetry and age of the last device scan in seconds."""
        with self._lock:
            return self._history("off", seconds), *self._status()

    def signal_snapshot(self, seconds):
        """Read raw EEG, spectral input and telemetry at one sample boundary."""
        return self.timed_signal_snapshot(seconds)[:4]

    def display_snapshot(self, raw_seconds, *, analysis_seconds=None, previous_revision=None):
        """Read new plot data, telemetry, age, last slot and revision atomically.

        An unchanged revision returns None for both histories. Age continues to
        advance so unplugging the headset is observable between acquisitions.
        An omitted analysis duration requests raw data only.
        """
        _validate_seconds(raw_seconds)
        if analysis_seconds is not None:
            _validate_seconds(analysis_seconds)
        with self._lock:
            raw = analysis = None
            if previous_revision != self._revision:
                raw = self._history("off", raw_seconds)
                if analysis_seconds is not None:
                    analysis = self._history(self._notch, analysis_seconds, extended=True)
            return raw, analysis, *self._status(), self._last_sample_index + self._underruns, self._revision

    def timed_signal_snapshot(self, seconds, *, analysis_seconds=None):
        """Also return the inclusive slot index, -1 until the first slot.

        The index is relative to the current device-clock segment and includes
        gaps. Corrections to provisional host slots also correct the index.
        An explicit analysis_seconds can include the full extra FFT context.
        Both histories end at the same slot, even when their lengths differ.
        """
        with self._lock:
            raw = self._history("off", seconds)
            analysis = self._history(self._notch, seconds if analysis_seconds is None else analysis_seconds,
                                     extended=analysis_seconds is not None)
            return raw, analysis, *self._status(), self._last_sample_index + self._underruns

    def timed_all_signal_snapshot(self, seconds, *, analysis_seconds=None):
        """Read raw EEG and every notch mode's spectral history atomically at one slot."""
        _validate_seconds(seconds)
        spec_s = seconds if analysis_seconds is None else analysis_seconds
        _validate_seconds(spec_s)
        with self._lock:
            raw = self._history("off", seconds)
            spectra_by_mode = {
                mode: self._history(mode, spec_s, extended=True)
                for mode in self._rings
            }
            return raw, spectra_by_mode, *self._status(), self._last_sample_index + self._underruns


class CsvRecordSink(gp.INode):
    """Bounded, error-propagating, counter- and NaN-safe CSV recorder for `--record`."""

    CHANNEL_NAMES = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
    QUEUE_MAXSIZE = 512

    def __init__(
        self,
        file_name: str | os.PathLike,
        *,
        sample_rate: float = gp.HybridBlack.SAMPLING_RATE,
        raw: bool = False,
        bandpass: tuple[float, float] | list[float] = (1.0, 30.0),
        notch: str = "60",
        queue_maxsize: int = QUEUE_MAXSIZE,
    ):
        if file_name is None:
            raise ValueError("file_name must be provided.")
        expanded = Path(file_name).expanduser()
        if expanded.suffix.lower() != ".csv":
            raise ValueError(f"Invalid file extension '{expanded.suffix}'. Expected '.csv'.")
        ports = [gp.IPort.Configuration(name=name) for name in ("eeg", "telemetry")]
        super().__init__(input_ports=ports, name="CSV recorder")
        self.base_path = expanded
        self.sample_rate = float(sample_rate)
        self.raw = bool(raw)
        self.notch = str(notch)
        self.queue_maxsize = max(1, int(queue_maxsize))

        self._bp_sos = None
        self._bp_zi_unit = None
        self._bs_sos = None
        self._bs_zi_unit = None
        if not self.raw:
            f_lo, f_hi = float(bandpass[0]), float(bandpass[1])
            self._bp_sos = butter(4, [f_lo, f_hi], btype="bandpass", fs=self.sample_rate, output="sos")
            self._bp_zi_unit = sosfilt_zi(self._bp_sos)
            if self.notch != "off":
                center = float(self.notch)
                if center + 2.0 < 0.5 * self.sample_rate:
                    self._bs_sos = butter(
                        4, [center - 2.0, center + 2.0], btype="bandstop", fs=self.sample_rate, output="sos"
                    )
                    self._bs_zi_unit = sosfilt_zi(self._bs_sos)

        self._lock = Lock()
        self._file_queue: Queue = Queue(maxsize=self.queue_maxsize)
        self._stop_event = Event()
        self._worker_thread: Thread | None = None
        self._file_handle = None
        self._file_path: Path | None = None
        self._header_written = False
        self._device_serial = ""
        self._written_samples = 0
        self._queued_samples = 0
        self._error: str = ""
        self._timeout_error: str = ""
        self._shutdown_timeout_s: float = 5.0
        self._reset_stream_state()

    def _reset_stream_state(self) -> None:
        self._bp_states: list[np.ndarray | None] = [None] * 8
        self._bs_states: list[np.ndarray | None] = [None] * 8
        self._last_counter: int | None = None
        self._last_slot: int = -1
        self._next_slot: int = 0
        self._underruns: int = 0

    def _reset_all_filter_states(self) -> None:
        for ch in range(8):
            self._bp_states[ch] = None
            self._bs_states[ch] = None

    @property
    def file_path(self) -> Path | None:
        with self._lock:
            return self._file_path

    @property
    def written_samples(self) -> int:
        with self._lock:
            return self._written_samples

    @property
    def error(self) -> str:
        with self._lock:
            return self._error or self._timeout_error

    def _reserve_unique_file(self):
        parent = self.base_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        stem = self.base_path.stem
        ext = self.base_path.suffix
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        suffix = 0
        while True:
            name = f"{stem}_{stamp}{ext}" if suffix == 0 else f"{stem}_{stamp}_{suffix}{ext}"
            candidate = parent / name
            try:
                fh = candidate.open("x", encoding="utf-8", newline="")
                return candidate, fh
            except FileExistsError:
                suffix += 1

    def _filter_channel_span(self, values_1d: np.ndarray, ch: int) -> np.ndarray:
        out = np.full(values_1d.shape, np.nan, dtype=np.float64)
        finite = np.isfinite(values_1d)
        if not finite.any():
            self._bp_states[ch] = None
            self._bs_states[ch] = None
            return out
        padded = np.empty(len(finite) + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = finite
        padded[-1] = False
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        pos = 0
        for s_idx, e_idx in zip(starts, ends):
            if s_idx > pos:
                self._bp_states[ch] = None
                self._bs_states[ch] = None
            seg = values_1d[s_idx:e_idx]
            if self._bp_sos is not None and self._bp_zi_unit is not None:
                zi_bp = (
                    self._bp_zi_unit * seg[0]
                    if self._bp_states[ch] is None
                    else self._bp_states[ch]
                )
                seg, self._bp_states[ch] = sosfilt(self._bp_sos, seg, zi=zi_bp)
            if self._bs_sos is not None and self._bs_zi_unit is not None:
                zi_bs = (
                    self._bs_zi_unit * seg[0]
                    if self._bs_states[ch] is None
                    else self._bs_states[ch]
                )
                seg, self._bs_states[ch] = sosfilt(self._bs_sos, seg, zi=zi_bs)
            out[s_idx:e_idx] = seg
            pos = int(e_idx)
        if pos < len(values_1d):
            self._bp_states[ch] = None
            self._bs_states[ch] = None
        return out

    def _transform_block(self, eeg: np.ndarray, aux: np.ndarray) -> np.ndarray:
        n = len(eeg)
        counts = aux[:, 7].astype(np.float64)
        validation = aux[:, 8].astype(np.float64)
        underrun = (counts == 0) & (validation == 0)
        counted = (
            np.isfinite(counts)
            & (counts >= 0)
            & (counts < 2**32)
            & (counts == np.floor(counts))
            & np.isfinite(validation)
            & ~underrun
        )

        eeg_f64 = eeg.astype(np.float64, copy=True)
        eeg_f64[~np.isfinite(eeg_f64)] = np.nan
        eeg_f64[validation != 1] = np.nan

        breaks = (counted[1:] != counted[:-1]) | (underrun[1:] != underrun[:-1])
        breaks |= counted[1:] & (counts[1:] != counts[:-1] + 1)
        boundaries = np.r_[0, np.flatnonzero(breaks) + 1, n]

        timestamps = np.empty(n, dtype=np.float64)
        filtered_eeg = np.full((n, 8), np.nan, dtype=np.float64)
        max_wrap_gap = int(3600 * self.sample_rate)

        for start, end in zip(boundaries[:-1], boundaries[1:]):
            seg_len = int(end - start)
            if counted[start]:
                c0 = int(counts[start])
                if self._last_counter is None:
                    slot0 = self._next_slot
                else:
                    delta = c0 - self._last_counter
                    if delta <= 0:
                        wrap_delta = (c0 - self._last_counter) & 0xFFFFFFFF
                        if (
                            self._last_counter >= 2**32 - max_wrap_gap
                            and 0 < wrap_delta <= max_wrap_gap
                        ):
                            delta = wrap_delta
                        else:
                            self._reset_all_filter_states()
                            delta = None
                    if delta is None:
                        slot0 = self._next_slot
                    else:
                        if delta > 1:
                            self._reset_all_filter_states()
                        slot0 = self._last_slot + delta
                self._underruns = 0
                slots = np.arange(slot0, slot0 + seg_len, dtype=np.float64)
                timestamps[start:end] = slots / self.sample_rate
                self._last_counter = int(counts[end - 1])
                self._last_slot = slot0 + seg_len - 1
                self._next_slot = self._last_slot + 1

                if self.raw:
                    filtered_eeg[start:end] = eeg_f64[start:end]
                else:
                    for ch in range(8):
                        filtered_eeg[start:end, ch] = self._filter_channel_span(
                            eeg_f64[start:end, ch], ch
                        )
            elif underrun[start]:
                # Host placeholder rows carry no hardware sample clock; write NaN so
                # subsequent valid device counters never appear to step backwards in Time.
                timestamps[start:end] = np.nan
                self._underruns += seg_len
            else:
                self._reset_all_filter_states()
                self._last_counter = None
                slot0 = self._next_slot
                self._underruns = 0
                timestamps[start:end] = (
                    np.arange(slot0, slot0 + seg_len, dtype=np.float64) / self.sample_rate
                )
                self._last_slot = slot0 + seg_len - 1
                self._next_slot = self._last_slot + 1

        return np.column_stack((timestamps, filtered_eeg, counts, validation))

    def _open_file(self) -> None:
        with self._lock:
            if self._file_handle is not None:
                return
            path, fh = self._reserve_unique_file()
            self._file_path = path
            self._file_handle = fh
            self._header_written = False

    def _write_block(self, full_block: np.ndarray) -> None:
        if self._file_handle is None:
            self._open_file()
        assert self._file_handle is not None
        if not self._header_written:
            header = f"# device: {self._device_serial}\n" if self._device_serial else ""
            header += "Time, " + ", ".join((*self.CHANNEL_NAMES, "Counter", "Validation"))
            self._header_written = True
        else:
            header = ""
        np.savetxt(
            self._file_handle,
            full_block,
            fmt=["%.15g", *(["%.17g"] * 8), "%.10g", "%.4g"],
            delimiter=",",
            header=header,
            comments="",
        )
        self._file_handle.flush()

    def _close_file(self) -> None:
        with self._lock:
            fh = self._file_handle
            self._file_handle = None
            self._header_written = False
        if fh is not None:
            try:
                fh.close()
            except OSError as exc:
                self._record_worker_error(exc)

    def _record_worker_error(self, exc: BaseException) -> None:
        with self._lock:
            if not self._error:
                self._error = (
                    f"CSV recording stopped after {self._written_samples} scans: {exc}"
                )
            self._stop_event.set()
        while True:
            try:
                self._file_queue.get_nowait()
            except Empty:
                break

    def _file_worker(self) -> None:
        try:
            while not self._stop_event.is_set() or not self._file_queue.empty():
                try:
                    item = self._file_queue.get(timeout=0.05)
                except Empty:
                    continue
                if item is _DISPATCH_STOP:
                    break
                eeg_blk, aux_blk = item
                full_block = self._transform_block(eeg_blk, aux_blk)
                self._write_block(full_block)
                with self._lock:
                    self._written_samples += int(len(full_block))
        except Exception as exc:  # noqa: BLE001
            self._record_worker_error(exc)
        finally:
            self._close_file()
            with self._lock:
                if self._error and self._written_samples == 0 and self._file_path is not None:
                    try:
                        if self._file_path.is_file() and self._file_path.stat().st_size == 0:
                            self._file_path.unlink()
                    except OSError:
                        pass

    def start(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                raise RuntimeError("CSV recorder worker is still flushing a previous session.")
            self._written_samples = 0
            self._queued_samples = 0
            self._error = ""
            self._timeout_error = ""
            self._file_queue = Queue(maxsize=self.queue_maxsize)
            self._stop_event.clear()
            self._reset_stream_state()
        try:
            self._open_file()
        except Exception as exc:
            self._record_worker_error(exc)
            raise OSError(self.error) from exc
        self._worker_thread = Thread(
            target=self._file_worker, name="Unicorn CSV writer", daemon=True
        )
        self._worker_thread.start()
        super().start()

    def setup(self, data, port_context_in):
        context = super().setup(data, port_context_in)
        keys = gp.Constants.Keys
        for port, width in (("eeg", 8), ("telemetry", 9)):
            metadata = port_context_in[port]
            sr = metadata.get(keys.SAMPLING_RATE)
            if sr is not None and float(sr) != self.sample_rate:
                raise ValueError(
                    f"{port} reports {sr} Hz; expected {self.sample_rate:g} Hz"
                )
            if metadata.get(keys.CHANNEL_COUNT) != width:
                raise ValueError(f"Expected {width} {port} channels")
        serial = _extract_device_serial(port_context_in)
        with self._lock:
            self._device_serial = serial or ""
        try:
            self._open_file()
        except Exception as exc:
            self._record_worker_error(exc)
            raise OSError(self.error) from exc
        return context

    def step(self, data):
        err = self.error
        if err:
            raise OSError(err)
        if self._stop_event.is_set():
            raise OSError("CSV recorder is already stopped.")
        eeg, aux = _prepare_frame(data["eeg"], data["telemetry"])
        if not len(eeg):
            return {}
        aux_copy = np.array(aux, dtype=np.float64, copy=True)
        try:
            self._file_queue.put_nowait((eeg, aux_copy))
        except Full as exc:
            overflow_err = OSError("CSV writer queue overflowed because storage could not keep up.")
            self._record_worker_error(overflow_err)
            raise OSError(self.error) from exc
        with self._lock:
            self._queued_samples += len(eeg)
            err_after = self._error
        if err_after:
            raise OSError(err_after)
        return {}

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._file_queue.put_nowait(_DISPATCH_STOP)
        except Full:
            pass
        with self._lock:
            thread = self._worker_thread
        worker_still_alive = False
        if thread is not None:
            thread.join(timeout=float(self._shutdown_timeout_s))
            worker_still_alive = thread.is_alive()
        if worker_still_alive:
            with self._lock:
                remaining = max(0, self._queued_samples - self._written_samples)
                self._timeout_error = (
                    f"CSV shutdown timed out after {self._written_samples} scans "
                    f"({remaining} queued scans still flushing)."
                )
        else:
            with self._lock:
                if self._worker_thread is thread:
                    self._worker_thread = None
                self._timeout_error = ""
            self._close_file()
        super().stop()
        err = self.error
        if err:
            raise OSError(err)


class DemoHeadset(gp.Generator):
    """Generate illustrative motion and EEG. No battery or hardware readings."""

    def __init__(self, frame_size):
        super().__init__(sampling_rate=250, channel_count=17, frame_size=frame_size,
                         signal_amplitude=0, noise_amplitude=6)
        self._demo_sample = 0

    def step(self, data):
        result = super().step(data)
        if result is None:
            return None
        block = result["out"]
        index = np.arange(self._demo_sample, self._demo_sample + len(block))
        self._demo_sample += len(block)
        t = index[:, None] / 250
        ch = np.arange(8)
        envelope = 1 + 0.4 * np.sin(0.8 * t + ch)
        block[:, :8] += envelope * (8 + ch) * np.sin(2 * np.pi * (8.5 + ch * 0.35) * t + ch)
        angle = 0.35 * np.sin(0.8 * t[:, 0])
        block[:, 8:11] = np.column_stack((np.sin(angle), np.zeros(len(t)), np.cos(angle)))
        block[:, 11:14] = 0
        block[:, 12] = -np.rad2deg(0.28 * np.cos(0.8 * t[:, 0]))
        block[:, 14] = np.nan
        block[:, 15] = index % (2**32)
        block[:, 16] = 1
        return result
