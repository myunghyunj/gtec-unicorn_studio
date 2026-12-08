"""Unfiltered Unicorn recording to .bdf (BDF+), .edf (EDF+), or .gteg archives."""

import errno
import json
import logging
import os
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

from gteg_format import write_gteg

_logger = logging.getLogger(__name__)
SUPPORTED_RECORD_EXTENSIONS = (".bdf", ".edf", ".gteg")


def _sidecar_path_for(path: Path) -> Path:
    return path.with_name(f"{path.stem}.export.json")


def _close_memmap(mapping):
    mmap_obj = getattr(mapping, "_mmap", None)
    if mmap_obj is not None and not getattr(mmap_obj, "closed", False):
        mmap_obj.close()


def _extract_counters_u32(telemetry):
    """Extract lossless uint32 hardware counters from telemetry column 7 before float32 cast."""
    col = np.asarray(telemetry)[:, 7]
    n = len(col)
    if n == 0:
        return np.empty((0,), dtype=np.uint32), True
    if np.issubdtype(col.dtype, np.unsignedinteger) and col.dtype.itemsize <= 4:
        return np.ascontiguousarray(col, dtype=np.uint32), True
    if np.issubdtype(col.dtype, np.integer):
        valid = (col >= 0) & (col <= 0xFFFFFFFF)
        if np.all(valid):
            return np.ascontiguousarray(col, dtype=np.uint32), True
        out = np.zeros(n, dtype=np.uint32)
        out[valid] = col[valid].astype(np.uint32)
        return out, False
    col_f64 = np.asarray(col, dtype=np.float64)
    # A float32/float16 telemetry source cannot represent odd integers >= 2**24.
    # Never certify lossy float32 counters >= 2**24 as exact uint32 sidecar values.
    lossy_float_source = np.issubdtype(col.dtype, np.floating) and col.dtype.itemsize < 8
    has_quantized_high = bool(
        lossy_float_source and np.any(np.isfinite(col_f64) & (col_f64 >= float(1 << 24)))
    )
    valid = (
        np.isfinite(col_f64)
        & (col_f64 >= 0.0)
        & (col_f64 < float(1 << 32))
        & (col_f64 == np.floor(col_f64))
    )
    if np.all(valid) and not has_quantized_high:
        return np.ascontiguousarray(col_f64, dtype=np.uint32), True
    out = np.zeros(n, dtype=np.uint32)
    out[valid] = col_f64[valid].astype(np.uint32)
    return out, False


def _unpack_spool_block(block):
    if len(block) == 3:
        return block[0], block[1], block[2]
    samples, stamps = block
    counters, _ = _extract_counters_u32(samples[:, 8:17])
    return samples, stamps, counters


def _destination(path):
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() not in SUPPORTED_RECORD_EXTENSIONS:
        raise ValueError("Choose a filename ending in .bdf, .edf, or .gteg.")
    if path.is_dir():
        raise IsADirectoryError(f"Recording path is a directory: {path}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Recording directory does not exist: {path.parent}")
    return path


def _publish_staged_file(staged_file: Path, destination: Path, *, allow_overwrite: bool) -> None:
    if allow_overwrite:
        staged_file.replace(destination)
        return
    try:
        os.link(staged_file, destination)
    except OSError as exc:
        if exc.errno not in (
            errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM,
        ):
            raise
        raise OSError(
            "This volume does not support publishing a new archive "
            "without replacing another file. Choose another volume."
        ) from exc


class _Session:
    def __init__(self, path, sample_rate, simulated, test_signal, serial, overwrite):
        self.path = path
        self.overwrite = overwrite
        started = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        self.metadata = {
            "created_utc_iso": started, "start_wall_utc_iso": started, "start_mono_s": monotonic(),
            "source_mode": "synthetic_test" if simulated or test_signal else "live_bluetooth",
            "acquisition_source": ("simulator" if simulated else
                                   "hardware_test_signal" if test_signal else "live_bluetooth"),
            "test_signal": bool(test_signal and not simulated), "sample_rate_hz": sample_rate,
            "device": {"model": "Unicorn Hybrid Black", "serial": None if simulated else serial},
            "timestamp_basis": "Host monotonic receipt of synchronized raw frame at display input",
        }
        self.queue = Queue(maxsize=512)
        self.sealed = Event()
        self.error = ""
        self.save_error = ""
        self.end_reason = ""
        self.all_counters_valid = True
        self.samples = 0
        self.frames = 0
        self.written = 0
        self.failed_blocks = []
        self.tail_directory = None
        self.tail_samples = 0
        self.overflow_block = None
        self.spool = Path(tempfile.mkdtemp(prefix="unicorn-recording-"))
        self.raw_file = self.spool / "raw-f32.bin"
        self.time_file = self.spool / "timestamps-f64.bin"
        self.counter_file = self.spool / "counters-u32.bin"
        try:
            (self.spool / "session.json").write_text(
                json.dumps(
                    {"destination": str(path), "manifest_extra": self.metadata},
                    indent=2,
                    allow_nan=False,
                )
            )
            self.raw_file.touch()
            self.time_file.touch()
            self.counter_file.touch()
        except BaseException:
            shutil.rmtree(self.spool, ignore_errors=True)
            raise

    def spool_frames(self, gate):
        block = None
        try:
            with (self.raw_file.open("ab", buffering=0) as raw,
                  self.time_file.open("ab", buffering=0) as times,
                  self.counter_file.open("ab", buffering=0) as counters_fh):
                while True:
                    try:
                        block = self.queue.get(timeout=.08)
                    except Empty:
                        # A producer may have queued its final frame just before seal().
                        if self.sealed.is_set() and self.queue.empty():
                            break
                        continue
                    samples, stamps, counters = _unpack_spool_block(block)
                    if (
                        raw.write(samples) != samples.nbytes
                        or times.write(stamps) != stamps.nbytes
                        or counters_fh.write(counters) != counters.nbytes
                    ):
                        raise OSError("Incomplete write to recording spool")
                    self.written += len(samples)
                    block = None
        except Exception as exc:
            with gate:
                self.error = f"Recording stopped after a temporary-file error: {exc}"
                self.sealed.set()
            if block is not None:
                self.failed_blocks.append(block)
            while not self.queue.empty():
                self.failed_blocks.append(self.queue.get_nowait())
        if self.overflow_block is not None:
            self.failed_blocks.append(self.overflow_block)
            self.overflow_block = None
        self.preserve_tail(self.path.parent)

    def preserve_tail(self, destination_directory):
        """Try a separate recovery file set, including the destination volume."""
        if not self.failed_blocks:
            return
        for parent in dict.fromkeys((self.spool, destination_directory, self.path.parent)):
            directory = None
            try:
                directory = Path(tempfile.mkdtemp(prefix=".unicorn-recovery-", dir=parent))
                count = sum(len(block[0]) for block in self.failed_blocks)
                with ((directory / "raw-f32.bin").open("wb") as raw,
                      (directory / "timestamps-f64.bin").open("wb") as times,
                      (directory / "counters-u32.bin").open("wb") as counters_fh):
                    for block in self.failed_blocks:
                        samples, stamps, counters = _unpack_spool_block(block)
                        if (
                            raw.write(samples) != samples.nbytes
                            or times.write(stamps) != stamps.nbytes
                            or counters_fh.write(counters) != counters.nbytes
                        ):
                            raise OSError("Incomplete recovery write")
                    for file in (raw, times, counters_fh):
                        file.flush()
                        os.fsync(file.fileno())
                # A partial primary-file write can leave extra bytes after the valid prefix.
                with (directory / "recovery.json").open("w") as manifest:
                    json.dump({"primary_directory": str(self.spool), "primary_samples": self.written,
                               "tail_samples": count, "manifest_extra": self.metadata}, manifest,
                              allow_nan=False)
                    manifest.flush()
                    os.fsync(manifest.fileno())
            except OSError:
                if directory is not None:
                    shutil.rmtree(directory, ignore_errors=True)
                continue
            except BaseException:
                if directory is not None:
                    shutil.rmtree(directory, ignore_errors=True)
                raise
            self.tail_directory, self.tail_samples = directory, count
            self.failed_blocks.clear()
            return

    def retention_status(self):
        if self.failed_blocks:
            count = sum(len(block[0]) for block in self.failed_blocks)
            return (f"{count} accepted scans remain only in memory; keep the viewer open and "
                    f"choose another save location. Temporary files: {self.spool}")
        if self.tail_directory:
            return (f"Recording retained in {self.spool}; remaining scans and recovery metadata "
                    f"in {self.tail_directory}")
        return f"Recording retained in {self.spool}"

    @contextmanager
    def open_arrays(self):
        with ExitStack() as stack:
            def open_memmap(file_path, dtype, shape):
                mapping = np.memmap(file_path, mode="r", dtype=dtype, shape=shape)
                stack.callback(_close_memmap, mapping)
                return mapping

            if self.written:
                raw = open_memmap(self.raw_file, np.float32, (self.written, 17))
                stamps = open_memmap(self.time_file, np.float64, (self.written, 2))
                counters = open_memmap(self.counter_file, np.uint32, (self.written,))
            else:
                raw = np.empty((0, 17), dtype=np.float32)
                stamps = np.empty((0, 2), dtype=np.float64)
                counters = np.empty((0,), dtype=np.uint32)
            extra_blocks = [_unpack_spool_block(b) for b in self.failed_blocks]
            if self.tail_directory:
                tail_raw = open_memmap(self.tail_directory / "raw-f32.bin", np.float32, (self.tail_samples, 17))
                tail_stamps = open_memmap(self.tail_directory / "timestamps-f64.bin", np.float64, (self.tail_samples, 2))
                tail_cnt_path = self.tail_directory / "counters-u32.bin"
                if tail_cnt_path.is_file():
                    tail_cnt = open_memmap(tail_cnt_path, np.uint32, (self.tail_samples,))
                else:
                    tail_cnt, _ = _extract_counters_u32(tail_raw[:, 8:17])
                extra_blocks = [(tail_raw, tail_stamps, tail_cnt)]
            if extra_blocks:
                raw = np.concatenate([raw] + [block[0] for block in extra_blocks])
                stamps = np.concatenate([stamps] + [block[1] for block in extra_blocks])
                counters = np.concatenate([counters] + [block[2] for block in extra_blocks])
            if len(raw) != self.samples or len(stamps) != self.samples or len(counters) != self.samples:
                raise OSError(f"Recording spool has {len(raw)} rows of {self.samples} accepted")
            yield raw, stamps, counters

    def arrays(self):
        with self.open_arrays() as (raw, stamps, _counters):
            return np.array(raw, copy=True), np.array(stamps, copy=True)


class RawRecorder:
    """Capture sessions can be sealed on the UI thread and saved on a worker."""

    def __init__(self, sample_rate=250.):
        if isinstance(sample_rate, bool):
            raise ValueError("Sample rate must be positive and finite")
        self.sample_rate = float(sample_rate)
        if not np.isfinite(self.sample_rate) or self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive and finite")
        self._gate = Lock()      # Session transitions and nonblocking acquisition enqueue only.
        self._control = Lock()   # Serialize start/finalization without blocking acquisition.
        self._session = None
        self.last_end_reason = ""
        self.last_stop_reason = ""
        self.last_export_result = None

    @property
    def pending(self):
        return self._session is not None

    @property
    def recording(self):
        session = self._session
        return session is not None and not session.sealed.is_set()

    @property
    def sample_count(self):
        session = self._session
        return session.samples if session else 0

    @property
    def path(self):
        session = self._session
        return session.path if session else None

    @property
    def start_monotonic(self):
        session = self._session
        if session is None:
            return None
        value = session.metadata.get("start_mono_s")
        return None if value is None else float(value)

    @property
    def error(self):
        session = self._session
        return (session.save_error or session.error) if session else ""

    def start(self, path, *, simulated=False, test_signal=False, serial=None, overwrite=False):
        path = _destination(path)
        with self._control:
            if self.pending:
                raise RuntimeError("Finish saving the current recording before starting another.")
            if os.path.lexists(path) and not overwrite:
                raise FileExistsError(f"Recording already exists: {path}")
            if path.suffix.lower() in (".bdf", ".edf") and os.path.lexists(_sidecar_path_for(path)) and not overwrite:
                raise FileExistsError(f"Export sidecar already exists: {_sidecar_path_for(path)}")
            session = _Session(path, self.sample_rate, simulated, test_signal, serial, overwrite)
            session.writer = Thread(target=session.spool_frames, args=(self._gate,),
                                    name="Unicorn recording spool", daemon=True)
            try:
                session.writer.start()
            except BaseException:
                shutil.rmtree(session.spool, ignore_errors=True)
                raise
            with self._gate:
                self.last_end_reason = ""
                self.last_stop_reason = ""
                self.last_export_result = None
                self._session = session

    def capture(self, eeg, telemetry, arrival):
        """Called on the input thread before filtering or masking device-invalid scans.

        Returns the 0-based starting sample index in the active recording if accepted,
        or ``None`` when not recording, sealed, or given an empty block.
        """
        with self._gate:
            session = self._session
            if session is None or session.sealed.is_set() or not len(eeg):
                return None
            counters, counters_valid = _extract_counters_u32(telemetry)
            if not counters_valid:
                session.all_counters_valid = False
            samples = np.empty((len(eeg), 17), dtype=np.float32)
            samples[:, :8], samples[:, 8:] = eeg, telemetry
            stamps = np.empty((len(eeg), 2), dtype=np.float64)
            stamps[:, 0], stamps[:, 1] = session.frames, arrival
            start_sample_index = session.samples
            session.frames += 1
            session.samples += len(samples)
            try:
                session.queue.put_nowait((samples, stamps, counters))
            except Full:
                # Retain the triggering frame, end at that boundary, and surface the error.
                session.overflow_block = (samples, stamps, counters)
                session.error = "Recording stopped because storage could not keep up."
                session.sealed.set()
            return start_sample_index

    def seal(self, end_reason=None):
        """Detach immediately at a frame boundary. No I/O or compression occurs."""
        with self._gate:
            session = self._session
            if session is not None:
                session.sealed.set()
                if end_reason is not None:
                    cleaned = str(end_reason).strip()
                    if cleaned and (not session.end_reason or session.end_reason == "user_stop"):
                        session.end_reason = cleaned

    def stop(
        self,
        path=None,
        *,
        overwrite=False,
        end_reason="user_stop",
        pre_export_enrichers=(),
        enricher_errors_out=None,
    ):
        """Finalize all accepted frames, or retain the spool for a retry on failure."""
        with self._control:
            reason_clean = str(end_reason).strip() if end_reason is not None else ""
            self.seal(end_reason=reason_clean or None)
            session = self._session
            if session is None:
                return None
            session.writer.join()
            result = None
            export_res = None
            effective_end_reason = session.error or session.end_reason or reason_clean or "user_stop"
            try:
                target = session.path if path is None else _destination(path)
                allow_overwrite = session.overwrite if path is None else overwrite
                is_standard_export = target.suffix.lower() in (".bdf", ".edf")
                sidecar_target = _sidecar_path_for(target) if is_standard_export else None
                session.preserve_tail(target.parent)
                if session.samples:
                    if os.path.lexists(target) and not allow_overwrite:
                        raise FileExistsError(f"Recording already exists: {target}")
                    if sidecar_target is not None and os.path.lexists(sidecar_target) and not allow_overwrite:
                        raise FileExistsError(f"Export sidecar already exists: {sidecar_target}")
                    metadata = dict(session.metadata)
                    metadata["recording_end_reason"] = effective_end_reason
                    # The archive writer replaces its target. Stage first, then claim a
                    # new filename exclusively so a file appearing during capture survives.
                    with tempfile.TemporaryDirectory(
                        prefix=".unicorn-save-",
                        dir=target.parent,
                        ignore_cleanup_errors=True,
                    ) as stage:
                        if is_standard_export and not pre_export_enrichers:
                            from gteg_export import export_session
                            from gteg_format import CHANNEL_NAMES, MONTAGE_EEG, GtegSession

                            with session.open_arrays() as (raw, stamps, counters):
                                manifest_mem = {
                                    "format": "gteg",
                                    "version": "1.0",
                                    "sample_rate_hz": self.sample_rate,
                                    "channel_names": list(CHANNEL_NAMES),
                                    "montage_eeg": list(MONTAGE_EEG),
                                    "sample_count": int(len(raw)),
                                    **metadata,
                                }
                                mem_session = GtegSession(
                                    manifest=manifest_mem,
                                    raw_eeg=np.array(raw, dtype=np.float32, copy=True),
                                    timestamps=np.array(stamps, dtype=np.float64, copy=True),
                                    events=[],
                                    counters_u32=(
                                        np.array(counters, dtype=np.uint32, copy=True)
                                        if session.all_counters_valid
                                        else None
                                    ),
                                )
                            staged_out = Path(stage) / target.name
                            export_res = export_session(
                                mem_session,
                                staged_out,
                                fmt=target.suffix.lower().lstrip("."),
                                channels="all",
                                overwrite=True,
                            )
                        else:
                            with session.open_arrays() as (raw, stamps, counters):
                                archive = write_gteg(
                                    Path(stage) / "session.gteg",
                                    raw,
                                    stamps,
                                    [],
                                    manifest_extra=metadata,
                                    counters_u32=(counters if session.all_counters_valid else None),
                                )
                            if is_standard_export:
                                from gteg_export import export_gteg

                                for enricher in tuple(pre_export_enrichers or ()):
                                    try:
                                        enriched = enricher(archive)
                                        if isinstance(enriched, (str, os.PathLike)) and str(enriched):
                                            cand = Path(enriched)
                                            if cand.is_file():
                                                archive = cand
                                    except Exception as enrich_exc:  # noqa: BLE001
                                        _logger.exception("Pre-export enricher %r failed", enricher)
                                        if isinstance(enricher_errors_out, list):
                                            enricher_errors_out.append(
                                                str(enrich_exc) or type(enrich_exc).__name__
                                            )
                                staged_out = Path(stage) / target.name
                                export_res = export_gteg(
                                    archive,
                                    staged_out,
                                    fmt=target.suffix.lower().lstrip("."),
                                    channels="all",
                                    overwrite=True,
                                )
                        if is_standard_export:
                            assert export_res is not None
                            _publish_staged_file(export_res.output_path, target, allow_overwrite=allow_overwrite)
                            try:
                                assert sidecar_target is not None
                                _publish_staged_file(
                                    export_res.sidecar_path,
                                    sidecar_target,
                                    allow_overwrite=allow_overwrite,
                                )
                            except BaseException:
                                if not allow_overwrite and os.path.lexists(target):
                                    try:
                                        target.unlink()
                                    except OSError:
                                        pass
                                raise
                        else:
                            _publish_staged_file(archive, target, allow_overwrite=allow_overwrite)
                    result = target
            except Exception as exc:
                session.save_error = f"{exc}. {session.retention_status()}"
                raise OSError(session.save_error) from exc
            with self._gate:
                self.last_export_result = export_res
                self.last_stop_reason = effective_end_reason
                self.last_end_reason = session.error or (
                    "" if effective_end_reason in ("user_stop", "window_close") else effective_end_reason
                )
                self._session = None
            if session.tail_directory:
                shutil.rmtree(session.tail_directory, ignore_errors=True)
            shutil.rmtree(session.spool, ignore_errors=True)
            return result
