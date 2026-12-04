#!/usr/bin/env python3
"""General-Purpose Multi-Channel Band Tracker & 8-Electrode Node Quality Evaluator.

Pure Python + NumPy + SciPy helpers for custom `eeg_plugin_sdk` paradigms
(e.g. Motor Cortex C3/Cz/C4 Mu/Beta sensors, frontal theta trackers, and
8-electrode contact / 60 Hz hum calibrators), re-exported through `eeg_nf_dsp`
and lazily via `eeg_plugin_sdk`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.signal import butter, periodogram, sosfilt, sosfilt_zi

FS_HZ: float = 250.0
WIN_SAMPLES: int = 500
HOP_SAMPLES: int = 25
ALPHA_FMIN_HZ: float = 8.0
ALPHA_FMAX_HZ: float = 12.0
POSTERIOR_INDICES: tuple[int, int, int] = (5, 6, 7)
MIN_AC_FILTER_SAMPLES: int = 28

UNICORN_CHANNEL_NAMES: tuple[str, ...] = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
UNICORN_CHANNEL_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(UNICORN_CHANNEL_NAMES)}
MOTOR_CORTEX_INDICES: tuple[int, int, int] = (1, 2, 3)  # C3=1, Cz=2, C4=3
_CHANNEL_LOOKUP_LOWER: dict[str, int] = {name.lower(): idx for idx, name in enumerate(UNICORN_CHANNEL_NAMES)}

_TELEMETRY_COUNTER_IDX: int = 7
_TELEMETRY_VALIDATION_IDX: int = 8
_UINT32_MOD: int = 2**32
_UINT32_ROLLOVER_MARGIN: int = 10_000


def _coerce_eeg_and_telemetry(eeg_f32: np.ndarray, telemetry_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eeg, tel = np.asarray(eeg_f32, dtype=np.float64), np.asarray(telemetry_f32, dtype=np.float64)
    if eeg.ndim == 1:
        eeg = eeg.reshape(1, -1)
    if tel.ndim == 1:
        tel = tel.reshape(1, -1)
    if eeg.ndim != 2 or eeg.shape[1] != 8:
        raise ValueError(f"Expected EEG shape (N, 8), got {eeg.shape}")
    if tel.ndim != 2 or tel.shape[1] != 9:
        raise ValueError(f"Expected telemetry shape (N, 9), got {tel.shape}")
    if eeg.shape[0] != tel.shape[0]:
        raise ValueError(f"EEG row count ({eeg.shape[0]}) != telemetry row count ({tel.shape[0]})")
    return eeg, tel


def _counter_delta(prev_cnt: float, cur_cnt: float) -> float:
    """Compute counter step ``cur_cnt - prev_cnt`` accounting for ``uint32`` wraparound."""
    if prev_cnt >= (_UINT32_MOD - _UINT32_ROLLOVER_MARGIN) and cur_cnt < _UINT32_ROLLOVER_MARGIN:
        return (cur_cnt + _UINT32_MOD) - prev_cnt
    return cur_cnt - prev_cnt


def _is_contiguous_counter(prev_cnt: float, cur_cnt: float) -> bool:
    """Return True iff cur_cnt advances by exact +1 (allowing uint32 rollover 2**32-1 -> 0)."""
    return _counter_delta(prev_cnt, cur_cnt) == 1.0


def count_dropout_resets_from_raw(
    raw_eeg: np.ndarray, *, posterior_indices: tuple[int, int, int] = POSTERIOR_INDICES,
) -> int:
    """Count hardware transport segment resets on a ``(N, 17)`` raw array (validation/counter gaps)."""
    arr = np.asarray(raw_eeg, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 17 or arr.shape[0] == 0:
        return 0
    cnt, val = arr[:, 8 + _TELEMETRY_COUNTER_IDX], arr[:, 8 + _TELEMETRY_VALIDATION_IDX]
    in_seg, last_cnt, resets = False, None, 0
    for r in range(int(arr.shape[0])):
        vr, cr = float(val[r]), float(cnt[r])
        if not math.isfinite(vr) or vr != 1.0 or not math.isfinite(cr) or cr < 0.0:
            if in_seg:
                resets += 1
                in_seg, last_cnt = False, None
            continue
        if in_seg and last_cnt is not None and not _is_contiguous_counter(last_cnt, cr):
            resets += 1
        in_seg, last_cnt = True, cr
    return resets


def compute_max_raw_ptp_uv_from_raw(
    raw_eeg: np.ndarray, *, fs_hz: float = FS_HZ, channel_mode: str = "oz",
    ptp_window_s: float = 1.0, posterior_indices: tuple[int, int, int] = POSTERIOR_INDICES,
) -> float | None:
    """Compute worst-case rolling 1.0 s mean-centered raw peak-to-peak (µV) on valid spans."""
    arr = np.asarray(raw_eeg, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 17 or arr.shape[0] < 2:
        return None
    fs_safe = float(fs_hz) if math.isfinite(float(fs_hz)) and float(fs_hz) > 0.0 else FS_HZ
    win_s = float(ptp_window_s) if math.isfinite(float(ptp_window_s)) and float(ptp_window_s) > 0.0 else 1.0
    maxlen = max(2, int(round(win_s * fs_safe)))
    i_po7, i_oz, i_po8 = (int(i) for i in posterior_indices)
    post = arr[:, [i_po7, i_oz, i_po8]]
    active_cols: tuple[int, ...] = (1,) if channel_mode == "oz" else (0, 1, 2)
    cnt, val = arr[:, 8 + _TELEMETRY_COUNTER_IDX], arr[:, 8 + _TELEMETRY_VALIDATION_IDX]
    buf: deque[np.ndarray] = deque(maxlen=maxlen)
    last_cnt: float | None = None
    max_ptp: float | None = None

    def _eval_buf() -> None:
        nonlocal max_ptp
        if len(buf) < 2:
            return
        mat = np.asarray(buf, dtype=np.float64)
        centered = mat - np.mean(mat, axis=0, keepdims=True)
        ptp = float(np.max(np.max(centered, axis=0) - np.min(centered, axis=0)))
        if math.isfinite(ptp) and (max_ptp is None or ptp > max_ptp):
            max_ptp = ptp

    for r in range(int(arr.shape[0])):
        vr, cr, row_act = float(val[r]), float(cnt[r]), post[r, active_cols]
        if not math.isfinite(vr) or vr != 1.0 or not math.isfinite(cr) or cr < 0.0 or not np.all(np.isfinite(row_act)):
            _eval_buf()
            buf.clear()
            last_cnt = None
            continue
        if last_cnt is not None and not _is_contiguous_counter(last_cnt, cr):
            _eval_buf()
            buf.clear()
        last_cnt = cr
        buf.append(row_act.copy())
        if len(buf) == maxlen:
            _eval_buf()
    _eval_buf()
    return round(max_ptp, 4) if max_ptp is not None else None


def compute_ac_bandpass_ptp_uv(
    samples_2d: np.ndarray,
    *,
    fs_hz: float = FS_HZ,
    eval_samples: int | None = None,
) -> float | None:
    """Apply causal 4th-order 1–40 Hz Butterworth bandpass (+ 58–62 Hz notch) to a contiguous ``(M, C)`` block."""
    arr = np.asarray(samples_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < MIN_AC_FILTER_SAMPLES or arr.shape[1] == 0:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    fs_val = float(fs_hz) if math.isfinite(float(fs_hz)) and float(fs_hz) > 0.0 else FS_HZ
    nyq = 0.5 * fs_val
    hi_hz = min(40.0, 0.90 * nyq)
    lo_hz = min(1.0, 0.25 * hi_hz)
    x = arr - np.mean(arr, axis=0, keepdims=True)
    sos_bp = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=fs_val, output="sos")
    zi_bp = sosfilt_zi(sos_bp)[:, :, None] * np.mean(x[:MIN_AC_FILTER_SAMPLES], axis=0)[None, None, :]
    y_ac, _ = sosfilt(sos_bp, x, axis=0, zi=zi_bp)
    if 62.0 < 0.98 * nyq:
        sos_n60 = butter(4, [58.0, 62.0], btype="bandstop", fs=fs_val, output="sos")
        zi_n60 = np.zeros((sos_n60.shape[0], 2, arr.shape[1]), dtype=np.float64)
        y_ac, _ = sosfilt(sos_n60, y_ac, axis=0, zi=zi_n60)
    if eval_samples is not None and eval_samples >= 2 and y_ac.shape[0] > eval_samples:
        settled = y_ac[-int(eval_samples) :]
    else:
        skip = min(y_ac.shape[0] - 2, max(MIN_AC_FILTER_SAMPLES - 12, y_ac.shape[0] // 3))
        settled = y_ac[skip:]
    if settled.shape[0] < 2:
        return None
    val = float(np.max(np.ptp(settled, axis=0)))
    return val if math.isfinite(val) else None


def resolve_channel_index(channel: int | str) -> int:
    """Resolve a Unicorn channel name (``'C3'``, ``'Oz'``) or index (``0..7``) to ``0..7``."""
    if isinstance(channel, bool):
        raise ValueError(f"Channel index cannot be bool: {channel!r}")
    if isinstance(channel, int):
        if 0 <= channel < len(UNICORN_CHANNEL_NAMES):
            return int(channel)
        raise ValueError(f"Channel index out of range 0..7: {channel}")
    key = str(channel).strip().lower()
    if key in _CHANNEL_LOOKUP_LOWER:
        return _CHANNEL_LOOKUP_LOWER[key]
    raise ValueError(f"Unknown Unicorn channel {channel!r}; expected one of {UNICORN_CHANNEL_NAMES}")


def alpha_power_uv2(samples: np.ndarray, sampling_rate: float = FS_HZ) -> float:
    """Compute exact ``lsl_oz.py`` 8–12 Hz inclusive integrated alpha power (µV²)."""
    fs_val = float(sampling_rate)
    if not math.isfinite(fs_val) or fs_val <= 0.0:
        raise ValueError(f"sampling_rate must be positive and finite, got {sampling_rate}")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"Expected 1D window with >= 2 samples, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("alpha_power_uv2 input contains non-finite values")
    frequency, density = periodogram(
        arr, fs=fs_val, window="hann", detrend="constant", scaling="density", return_onesided=True
    )
    alpha_band = (frequency >= ALPHA_FMIN_HZ) & (frequency <= ALPHA_FMAX_HZ)
    return float(density[alpha_band].sum() * (frequency[1] - frequency[0]))


def band_power_uv2(
    samples: np.ndarray,
    sampling_rate: float = FS_HZ,
    *,
    fmin_hz: float = ALPHA_FMIN_HZ,
    fmax_hz: float = ALPHA_FMAX_HZ,
) -> float:
    """Integrate single-channel Hann periodogram power (µV²) across ``[fmin_hz, fmax_hz)``.

    Uses half-open ``[fmin_hz, fmax_hz)`` bounds (inclusive of ``fmax_hz`` only when
    ``fmax_hz >= sampling_rate / 2``) so adjacent bands never double-count boundary bins.
    """
    fs_val = float(sampling_rate)
    if not math.isfinite(fs_val) or fs_val <= 0.0:
        raise ValueError(f"sampling_rate must be positive and finite, got {sampling_rate}")
    lo, hi = float(fmin_hz), float(fmax_hz)
    nyq = fs_val / 2.0
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi <= nyq):
        raise ValueError(f"Band [{fmin_hz}, {fmax_hz}] Hz must satisfy 0 <= fmin < fmax <= {nyq:g}")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"Expected 1D window with >= 2 samples, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("band_power_uv2 input contains non-finite values")
    frequency, density = periodogram(
        arr, fs=fs_val, window="hann", detrend="constant", scaling="density", return_onesided=True
    )
    mask = (frequency >= lo) & ((frequency <= hi) if hi >= (nyq - 1e-12) else (frequency < hi))
    if not np.any(mask):
        return 0.0
    return float(density[mask].sum() * (frequency[1] - frequency[0]))


@dataclass(frozen=True)
class BandEstimate:
    """Synchronized multi-channel, multi-band power estimate (µV²)."""

    estimate_index: int
    segment_id: int
    window_start_sample_index: int
    window_end_sample_index: int
    window_end_mono_s: float
    channel_powers: dict[str, dict[str, float]]
    band_means: dict[str, float]
    recorded_sample_index: int | None = None
    frame_arrival_mono_s: float | None = None

    @property
    def timestamp_s(self) -> float:
        return self.window_end_mono_s


class _RollingWindowPtp:
    """Exact O(1)-amortized sliding-window min/max peak-to-peak tracker across 3 channels."""

    def __init__(self, maxlen: int, ncols: int = 3) -> None:
        self._maxlen = max(2, int(maxlen))
        self._ncols = int(ncols)
        self.clear()

    def clear(self) -> None:
        self._count = 0
        self._pos = 0
        self._mins: list[deque[tuple[int, float]]] = [deque() for _ in range(self._ncols)]
        self._maxs: list[deque[tuple[int, float]]] = [deque() for _ in range(self._ncols)]

    def __len__(self) -> int:
        return self._count

    def append(self, vals: tuple[float, ...]) -> None:
        idx = self._pos
        self._pos += 1
        if self._count < self._maxlen:
            self._count += 1
        cutoff = idx - self._maxlen
        for c in range(self._ncols):
            v = float(vals[c])
            mn = self._mins[c]
            while mn and mn[-1][1] >= v:
                mn.pop()
            mn.append((idx, v))
            if mn[0][0] <= cutoff:
                mn.popleft()
            mx = self._maxs[c]
            while mx and mx[-1][1] <= v:
                mx.pop()
            mx.append((idx, v))
            if mx[0][0] <= cutoff:
                mx.popleft()

    def ptp(self, cols: Sequence[int]) -> float | None:
        if self._count < 2:
            return None
        return float(max(self._maxs[c][0][1] - self._mins[c][0][1] for c in cols))


class MultiChannelBandTracker:
    """Sample-count-driven tracker for arbitrary Unicorn channels and frequency bands."""

    def __init__(
        self,
        *,
        channels: Sequence[int | str] = MOTOR_CORTEX_INDICES,
        bands: dict[str, tuple[float, float]] | None = None,
        sampling_rate: float = FS_HZ,
        win_samples: int = WIN_SAMPLES,
        hop_samples: int = HOP_SAMPLES,
    ) -> None:
        fs_val = float(sampling_rate)
        if not math.isfinite(fs_val) or fs_val <= 0.0:
            raise ValueError(f"sampling_rate must be positive and finite, got {sampling_rate}")
        if isinstance(win_samples, bool) or int(win_samples) < 2:
            raise ValueError(f"win_samples must be >= 2, got {win_samples}")
        if isinstance(hop_samples, bool) or int(hop_samples) < 1:
            raise ValueError(f"hop_samples must be >= 1, got {hop_samples}")
        if not channels:
            raise ValueError("channels must contain at least one channel")

        resolved: list[int] = []
        for ch in channels:
            idx = resolve_channel_index(ch)
            if idx not in resolved:
                resolved.append(idx)
        self._channel_indices: tuple[int, ...] = tuple(resolved)
        self._channel_names: tuple[str, ...] = tuple(UNICORN_CHANNEL_NAMES[i] for i in self._channel_indices)

        raw_bands = bands if bands is not None else {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
        if not raw_bands:
            raise ValueError("bands must contain at least one named (fmin_hz, fmax_hz) range")
        clean_bands: dict[str, tuple[float, float]] = {}
        for name, (lo, hi) in raw_bands.items():
            flo, fhi = float(lo), float(hi)
            if not (math.isfinite(flo) and math.isfinite(fhi) and 0.0 <= flo < fhi <= fs_val / 2.0):
                raise ValueError(f"Invalid band {name!r}=({lo}, {hi}) at {fs_val:g} Hz")
            clean_bands[str(name)] = (flo, fhi)

        self._bands = clean_bands
        self._fs = fs_val
        self._win_samples = int(win_samples)
        self._hop_samples = int(hop_samples)
        self.reset()

    @property
    def channel_names(self) -> tuple[str, ...]:
        return self._channel_names

    @property
    def bands(self) -> dict[str, tuple[float, float]]:
        return dict(self._bands)

    @property
    def buffer_fill(self) -> int:
        return len(self._buf)

    @property
    def estimate_count(self) -> int:
        return self._estimate_count

    @property
    def dropout_resets(self) -> int:
        return self._dropout_resets

    @property
    def segment_id(self) -> int:
        return self._segment_id

    @property
    def latest_estimate(self) -> BandEstimate | None:
        return self._latest_estimate

    def reset(self) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=self._win_samples)
        self._idx_buf: deque[int] = deque(maxlen=self._win_samples)
        self._rec_idx_buf: deque[int | None] = deque(maxlen=self._win_samples)
        self._segment_id = 1
        self._last_counter: float | None = None
        self._segment_emitted = False
        self._samples_since_emit = 0
        self._segment_origin_s: float | None = None
        self._segment_sample_offset = 0
        self._last_sample_mono_s: float | None = None
        self._seen = 0
        self._dropout_resets = 0
        self._estimate_count = 0
        self._latest_estimate: BandEstimate | None = None

    def _reset_segment_buffers(self, *, bump_segment: bool) -> None:
        if bump_segment:
            self._dropout_resets += 1
            self._segment_id += 1
        self._buf.clear()
        self._idx_buf.clear()
        self._rec_idx_buf.clear()
        self._last_counter = None
        self._segment_emitted = False
        self._samples_since_emit = 0
        self._segment_origin_s = None
        self._segment_sample_offset = 0
        self._latest_estimate = None

    def push_frame(
        self,
        eeg_f32: np.ndarray,
        telemetry_f32: np.ndarray,
        arrival_mono_s: float,
        recorded_start_sample_index: int | None = None,
    ) -> list[BandEstimate]:
        eeg, tel = _coerce_eeg_and_telemetry(eeg_f32, telemetry_f32)
        n_rows = int(eeg.shape[0])
        if n_rows == 0:
            return []
        t_arr = float(arrival_mono_s) if math.isfinite(float(arrival_mono_s)) else time.monotonic()
        dt_sample = 1.0 / self._fs
        nyq = self._fs / 2.0
        rec_base = (
            int(recorded_start_sample_index)
            if recorded_start_sample_index is not None and not isinstance(recorded_start_sample_index, bool)
            else None
        )
        out: list[BandEstimate] = []
        for r in range(n_rows):
            sample_idx = self._seen
            self._seen += 1
            rec_idx = (rec_base + r) if rec_base is not None else None
            val = float(tel[r, _TELEMETRY_VALIDATION_IDX])
            cnt = float(tel[r, _TELEMETRY_COUNTER_IDX])
            vals = eeg[r, self._channel_indices]
            if not (math.isfinite(val) and val == 1.0 and math.isfinite(cnt) and cnt >= 0.0 and np.all(np.isfinite(vals))):
                self._reset_segment_buffers(bump_segment=bool(self._buf))
                continue
            if self._last_counter is not None and not _is_contiguous_counter(self._last_counter, cnt):
                self._reset_segment_buffers(bump_segment=True)
            if self._segment_origin_s is None:
                cand_origin = t_arr - max(0, (n_rows - 1 - r)) * dt_sample
                min_origin = (self._last_sample_mono_s + dt_sample) if self._last_sample_mono_s is not None else -math.inf
                self._segment_origin_s = max(cand_origin, min_origin)
                self._segment_sample_offset = 0
            t_sample = self._segment_origin_s + self._segment_sample_offset * dt_sample
            self._last_sample_mono_s = t_sample
            self._segment_sample_offset += 1
            self._last_counter = cnt
            self._buf.append(vals.copy())
            self._idx_buf.append(sample_idx)
            self._rec_idx_buf.append(rec_idx)
            if self._segment_emitted:
                self._samples_since_emit += 1
            should_emit = (
                len(self._buf) == self._win_samples
                and (not self._segment_emitted or self._samples_since_emit >= self._hop_samples)
            )
            if should_emit:
                mat = np.asarray(self._buf, dtype=np.float64)
                freqs, psd = periodogram(
                    mat, fs=self._fs, window="hann", detrend="constant", scaling="density", return_onesided=True, axis=0
                )
                df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
                ch_powers: dict[str, dict[str, float]] = {ch: {} for ch in self._channel_names}
                band_means: dict[str, float] = {}
                for b_name, (lo, hi) in self._bands.items():
                    mask = (freqs >= lo) & ((freqs <= hi) if hi >= (nyq - 1e-12) else (freqs < hi))
                    powers = (psd[mask].sum(axis=0) * df) if np.any(mask) else np.zeros(len(self._channel_names))
                    for c_i, ch_name in enumerate(self._channel_names):
                        ch_powers[ch_name][b_name] = float(powers[c_i])
                    band_means[b_name] = float(np.mean(powers))
                est = BandEstimate(
                    estimate_index=self._estimate_count,
                    segment_id=self._segment_id,
                    window_start_sample_index=self._idx_buf[0],
                    window_end_sample_index=self._idx_buf[-1],
                    window_end_mono_s=float(t_sample),
                    channel_powers=ch_powers,
                    band_means=band_means,
                    recorded_sample_index=self._rec_idx_buf[-1],
                    frame_arrival_mono_s=float(t_arr),
                )
                self._estimate_count += 1
                self._segment_emitted = True
                self._samples_since_emit = 0
                self._latest_estimate = est
                out.append(est)
        return out


@dataclass(frozen=True)
class NodeQualityMetrics:
    """Per-electrode contact and noise diagnostic for custom Node Calibrator plugins."""

    channel_index: int
    channel_name: str
    valid_fraction: float
    dc_offset_uv: float
    ac_rms_uv: float
    ptp_uv: float
    line_noise_ratio: float
    railed: bool
    status: str  # "good" | "warn" | "bad"


def evaluate_channel_quality(
    eeg_window: np.ndarray,
    telemetry_window: np.ndarray | None = None,
    *,
    sampling_rate: float = FS_HZ,
    line_hz: float = 60.0,
    ptp_warn_uv: float = 250.0,
    ptp_bad_uv: float = 800.0,
    dc_rail_uv: float = 700_000.0,
) -> tuple[NodeQualityMetrics, ...]:
    """Evaluate all 8 Unicorn electrodes on a recent window (e.g., 1–2 s @ 250 Hz)."""
    fs_val = float(sampling_rate)
    if not math.isfinite(fs_val) or fs_val <= 0.0:
        raise ValueError(f"sampling_rate must be positive and finite, got {sampling_rate}")
    eeg = np.asarray(eeg_window, dtype=np.float64)
    if eeg.ndim != 2 or eeg.shape[1] != len(UNICORN_CHANNEL_NAMES):
        raise ValueError(f"Expected (N, 8) EEG window, got {eeg.shape}")
    n_rows = int(eeg.shape[0])
    if telemetry_window is not None:
        tel = np.asarray(telemetry_window, dtype=np.float64)
        if tel.ndim != 2 or tel.shape != (n_rows, 9):
            raise ValueError(f"Expected ({n_rows}, 9) telemetry window, got {tel.shape}")
        val_col = tel[:, _TELEMETRY_VALIDATION_IDX]
        cnt_col = tel[:, _TELEMETRY_COUNTER_IDX]
        dummy_ones = n_rows >= 2 and bool(np.all(tel == 1.0))
        hw_valid = (
            np.isfinite(val_col) & (val_col == 1.0)
            & np.isfinite(cnt_col) & (cnt_col >= 0.0)
        )
        step_contig = np.ones(max(0, n_rows - 1), dtype=bool)
        if not dummy_ones and n_rows > 1:
            for r in range(1, n_rows):
                step_contig[r - 1] = bool(
                    hw_valid[r - 1] and hw_valid[r]
                    and _is_contiguous_counter(float(cnt_col[r - 1]), float(cnt_col[r]))
                )
    else:
        hw_valid = np.ones(n_rows, dtype=bool)
        step_contig = np.ones(max(0, n_rows - 1), dtype=bool)

    results: list[NodeQualityMetrics] = []
    for ch_idx, ch_name in enumerate(UNICORN_CHANNEL_NAMES):
        col = eeg[:, ch_idx]
        valid_mask = hw_valid & np.isfinite(col)
        valid_frac = float(np.mean(valid_mask)) if n_rows > 0 else 0.0
        clean = col[valid_mask]
        if clean.size < 8:
            results.append(
                NodeQualityMetrics(
                    channel_index=ch_idx, channel_name=ch_name, valid_fraction=valid_frac,
                    dc_offset_uv=math.nan, ac_rms_uv=math.nan, ptp_uv=math.nan,
                    line_noise_ratio=math.nan, railed=True, status="bad",
                )
            )
            continue
        dc = float(np.mean(clean))
        centered = clean - dc
        ac_rms = float(np.sqrt(np.mean(centered * centered)))
        ptp = float(np.max(centered) - np.min(centered))
        railed = bool(abs(dc) >= dc_rail_uv or ac_rms < 0.05)

        # Extract genuinely contiguous segments (splitting on validation != 1, non-finite, and counter gaps)
        contig_segments: list[np.ndarray] = []
        seg_start: int | None = None
        for r in range(n_rows):
            if not valid_mask[r]:
                if seg_start is not None:
                    contig_segments.append(col[seg_start:r])
                    seg_start = None
                continue
            if seg_start is not None and not step_contig[r - 1]:
                contig_segments.append(col[seg_start:r])
                seg_start = r
            elif seg_start is None:
                seg_start = r
        if seg_start is not None:
            contig_segments.append(col[seg_start:n_rows])

        line_ratio = math.nan
        if 0.0 < line_hz < fs_val / 2.0:
            min_spectral_len = max(64, int(math.ceil(fs_val / 2.0)))
            qual_segs = [seg for seg in contig_segments if seg.size >= min_spectral_len]
            if qual_segs:
                w_line = 0.0
                w_tot = 0.0
                any_line_bins = False
                for seg in qual_segs:
                    freqs, psd = periodogram(
                        seg, fs=fs_val, window="hann", detrend="constant", scaling="density", return_onesided=True
                    )
                    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
                    band_total = (freqs >= 1.0) & (freqs <= min(fs_val / 2.0, max(line_hz + 5.0, 45.0)))
                    band_line = (freqs >= max(1.0, line_hz - 2.0)) & (freqs <= min(fs_val / 2.0, line_hz + 2.0))
                    if not np.any(band_line) or not np.any(band_total):
                        continue
                    any_line_bins = True
                    tot_p = float(psd[band_total].sum() * df)
                    line_p = float(psd[band_line].sum() * df)
                    w_line += float(seg.size) * line_p
                    w_tot += float(seg.size) * tot_p
                if any_line_bins:
                    line_ratio = (w_line / w_tot) if w_tot > 1e-12 else 0.0
        else:
            line_ratio = 0.0

        line_bad = math.isfinite(line_ratio) and line_ratio >= 0.65
        line_warn = (
            (math.isfinite(line_ratio) and line_ratio >= 0.35)
            or (0.0 < line_hz < fs_val / 2.0 and not math.isfinite(line_ratio))
        )
        if railed or valid_frac < 0.80 or ptp >= ptp_bad_uv or line_bad:
            status = "bad"
        elif valid_frac < 0.95 or ptp >= ptp_warn_uv or line_warn or ac_rms > 80.0:
            status = "warn"
        else:
            status = "good"

        results.append(
            NodeQualityMetrics(
                channel_index=ch_idx,
                channel_name=ch_name,
                valid_fraction=round(valid_frac, 4),
                dc_offset_uv=round(dc, 3),
                ac_rms_uv=round(ac_rms, 3),
                ptp_uv=round(ptp, 3),
                line_noise_ratio=round(line_ratio, 4) if math.isfinite(line_ratio) else math.nan,
                railed=railed,
                status=status,
            )
        )
    return tuple(results)


__all__ = [
    "BandEstimate",
    "MOTOR_CORTEX_INDICES",
    "MultiChannelBandTracker",
    "NodeQualityMetrics",
    "UNICORN_CHANNEL_INDEX",
    "UNICORN_CHANNEL_NAMES",
    "band_power_uv2",
    "evaluate_channel_quality",
    "resolve_channel_index",
]
