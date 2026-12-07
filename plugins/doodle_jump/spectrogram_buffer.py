"""Rolling 60 s posterior STFT spectrogram buffer for 8–12 Hz alpha pulse-train visualization.

Built directly on `eeg_spectrum.short_time_psd` (`250 Hz` sampling rate, `1.0 s`
periodic-Hann window, `100 ms` hop -> `10 Hz` spectral columns across `2–25 Hz`)
with zero Qt dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2] / "src", _HERE.parents[2]):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from eeg_nf_dsp import (  # noqa: E402
    ALPHA_FMAX_HZ,
    ALPHA_FMIN_HZ,
    FS_HZ,
    POSTERIOR_INDICES,
    TELEMETRY_COUNTER_IDX,
    TELEMETRY_VALIDATION_IDX,
    VALID_CHANNEL_MODES,
    _is_contiguous_counter,
)
from eeg_spectrum import short_time_psd  # noqa: E402

SPEC_WIN_SAMPLES: int = 250       # 1.0 s periodic-Hann window -> 1.0 Hz frequency resolution
SPEC_HOP_SAMPLES: int = 25        # 100 ms hop -> 10 Hz STFT columns
SPEC_OVERLAP: float = 0.90        # 1 - (25 / 250)
SPEC_FMIN_HZ: float = 2.0
SPEC_FMAX_HZ: float = 25.0
DEFAULT_SPAN_S: float = 60.0
PSD_DB_FLOOR: float = 1e-4        # -40 dB (µV²/Hz) floor
_TRIAL_STALL_SNAP_S: float = 0.25


@dataclass(frozen=True)
class SpectrogramSnapshot:
    """Immutable 2–25 Hz STFT matrix (`(n_times, n_freqs)` in dB) + 8–12 Hz alpha pulse envelope."""

    times_s: np.ndarray              # shape (T,), relative seconds ([-span..0] live, or [0..dur] frozen trial)
    freqs_hz: np.ndarray             # shape (F,), 2.0 .. 25.0 Hz
    psd_db: np.ndarray               # shape (T, F), 10*log10(µV²/Hz), NaN on invalid gap frames
    alpha_band_uv2: np.ndarray       # shape (T,), integrated 8–12 Hz power per column (µV²)
    boost_intervals: tuple[tuple[float, float], ...]
    span_s: float
    channel_mode: str
    is_trial_frozen: bool = False
    label: str = ""


class PulseSpectrogramBuffer:
    """Rolling 250 Hz posterior EEG ring buffer producing 10 Hz STFT pulse-train snapshots."""

    def __init__(
        self,
        *,
        span_s: float = DEFAULT_SPAN_S,
        sampling_rate: float = FS_HZ,
        channel_mode: str = "oz",
    ) -> None:
        if span_s < 4.0 or not math.isfinite(span_s):
            raise ValueError(f"span_s must be >= 4.0 and finite, got {span_s}")
        if sampling_rate <= 0.0 or not math.isfinite(sampling_rate):
            raise ValueError(f"sampling_rate must be positive and finite, got {sampling_rate}")
        if channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}")

        self._span_s = float(span_s)
        self._fs = float(sampling_rate)
        self._channel_mode = channel_mode
        self._max_samples = int(round(self._span_s * self._fs)) + SPEC_WIN_SAMPLES
        self._oz_buf = np.full(self._max_samples, np.nan, dtype=np.float64)
        self._mean_buf = np.full(self._max_samples, np.nan, dtype=np.float64)
        self._trial_time_buf = np.full(self._max_samples, np.nan, dtype=np.float64)
        self._total_samples: int = 0
        self._last_counter: Optional[float] = None
        self._dirty_samples: int = 0
        self._cached_live: Optional[SpectrogramSnapshot] = None
        self._frozen_trial: Optional[SpectrogramSnapshot] = None
        self._trial_active: bool = False
        self._trial_has_session: bool = False
        self._trial_start_total_samples: int = 0
        self._trial_sample_t: float = 0.0
        self._trial_pushed_samples: int = 0

    @property
    def span_s(self) -> float:
        return self._span_s

    @property
    def channel_mode(self) -> str:
        return self._channel_mode

    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def frozen_trial(self) -> Optional[SpectrogramSnapshot]:
        return self._frozen_trial

    def set_channel_mode(self, mode: str) -> None:
        if mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {mode!r}")
        if mode != self._channel_mode:
            self._channel_mode = mode
            self._cached_live = None

    def clear_frozen_trial(self) -> None:
        self._frozen_trial = None

    def begin_trial(self) -> None:
        """Start tracking per-sample active-trial timestamps from `t = 0.0 s`."""
        self._frozen_trial = None
        self._trial_time_buf.fill(np.nan)
        self._trial_active = True
        self._trial_has_session = True
        self._trial_start_total_samples = self._total_samples
        self._trial_sample_t = 0.0
        self._trial_pushed_samples = 0

    def end_trial(self) -> None:
        """Stop tagging incoming live frames with active-trial timestamps."""
        self._trial_active = False

    def mark_gap(self) -> None:
        """Insert a single idempotent `NaN` gap seam during `SIGNAL HOLD`."""
        self._last_counter = None
        if self._total_samples <= 0:
            return
        if not math.isnan(float(self._oz_buf[-1])):
            nan_row = np.asarray([math.nan], dtype=np.float64)
            self._append_samples(nan_row, nan_row, nan_row)

    def reset(self) -> None:
        self._oz_buf.fill(np.nan)
        self._mean_buf.fill(np.nan)
        self._trial_time_buf.fill(np.nan)
        self._total_samples = 0
        self._last_counter = None
        self._dirty_samples = 0
        self._cached_live = None
        self._frozen_trial = None
        self._trial_active = False
        self._trial_has_session = False
        self._trial_start_total_samples = 0
        self._trial_sample_t = 0.0
        self._trial_pushed_samples = 0

    def _append_samples(
        self,
        oz_vals: np.ndarray,
        mean_vals: np.ndarray,
        trial_t_vals: Optional[np.ndarray] = None,
    ) -> None:
        n = len(oz_vals)
        if n <= 0:
            return
        t_vals = (
            trial_t_vals
            if (trial_t_vals is not None and len(trial_t_vals) == n)
            else np.full(n, np.nan, dtype=np.float64)
        )
        if n >= self._max_samples:
            self._oz_buf[:] = oz_vals[-self._max_samples :]
            self._mean_buf[:] = mean_vals[-self._max_samples :]
            self._trial_time_buf[:] = t_vals[-self._max_samples :]
        else:
            self._oz_buf[:-n] = self._oz_buf[n:]
            self._oz_buf[-n:] = oz_vals
            self._mean_buf[:-n] = self._mean_buf[n:]
            self._mean_buf[-n:] = mean_vals
            self._trial_time_buf[:-n] = self._trial_time_buf[n:]
            self._trial_time_buf[-n:] = t_vals
        self._total_samples += n
        self._dirty_samples += n

    def _build_trial_times_for_valid_rows(
        self,
        oz_rows: np.ndarray,
        trial_elapsed_s: Optional[float],
    ) -> np.ndarray:
        n_rows = len(oz_rows)
        if not self._trial_active or n_rows <= 0:
            return np.full(n_rows, np.nan, dtype=np.float64)
        dt = 1.0 / self._fs
        if (
            trial_elapsed_s is not None
            and math.isfinite(float(trial_elapsed_s))
            and float(trial_elapsed_s) > self._trial_sample_t + _TRIAL_STALL_SNAP_S
        ):
            if (
                self._total_samples > 0
                and not math.isnan(float(self._oz_buf[-1]))
                and not math.isnan(float(oz_rows[0]))
            ):
                nan_row = np.asarray([math.nan], dtype=np.float64)
                self._append_samples(nan_row, nan_row, nan_row)
            self._trial_sample_t = float(trial_elapsed_s)

        t_out = np.full(n_rows, np.nan, dtype=np.float64)
        for idx in range(n_rows):
            if math.isfinite(float(oz_rows[idx])):
                self._trial_sample_t += dt
                self._trial_pushed_samples += 1
                t_out[idx] = self._trial_sample_t
        return t_out

    def push_frame(
        self,
        eeg_f32: np.ndarray,
        telemetry_f32: Optional[np.ndarray] = None,
        *,
        trial_elapsed_s: Optional[float] = None,
    ) -> None:
        """Ingest `(N, 8)` raw EEG + optional `(N, 9)` telemetry, marking dropouts as `NaN` gaps."""
        eeg = np.asarray(eeg_f32, dtype=np.float64)
        if eeg.ndim != 2 or eeg.shape[0] == 0 or eeg.shape[1] < 8:
            return
        n = int(eeg.shape[0])
        i_po7, i_oz, i_po8 = POSTERIOR_INDICES
        oz_raw = eeg[:, i_oz]
        mean_raw = (eeg[:, i_po7] + eeg[:, i_oz] + eeg[:, i_po8]) / 3.0

        if telemetry_f32 is None:
            t_arr = self._build_trial_times_for_valid_rows(oz_raw, trial_elapsed_s)
            self._append_samples(oz_raw, mean_raw, t_arr)
            return

        tel = np.asarray(telemetry_f32, dtype=np.float64)
        if tel.ndim != 2 or tel.shape[0] != n or tel.shape[1] <= TELEMETRY_VALIDATION_IDX:
            t_arr = self._build_trial_times_for_valid_rows(oz_raw, trial_elapsed_s)
            self._append_samples(oz_raw, mean_raw, t_arr)
            return

        oz_out: list[float] = []
        mean_out: list[float] = []
        for r in range(n):
            cnt = float(tel[r, TELEMETRY_COUNTER_IDX])
            val = float(tel[r, TELEMETRY_VALIDATION_IDX])
            if not math.isfinite(val) or val != 1.0 or not math.isfinite(cnt) or cnt < 0.0:
                oz_out.append(math.nan)
                mean_out.append(math.nan)
                self._last_counter = None
                continue
            if self._last_counter is not None and not _is_contiguous_counter(self._last_counter, cnt):
                oz_out.append(math.nan)
                mean_out.append(math.nan)
            self._last_counter = cnt
            oz_out.append(float(oz_raw[r]))
            mean_out.append(float(mean_raw[r]))

        oz_arr = np.asarray(oz_out, dtype=np.float64)
        mean_arr = np.asarray(mean_out, dtype=np.float64)
        t_arr = self._build_trial_times_for_valid_rows(oz_arr, trial_elapsed_s)
        self._append_samples(oz_arr, mean_arr, t_arr)

    def compute_live_snapshot(
        self,
        *,
        window_s: Optional[float] = None,
        boost_intervals: tuple[tuple[float, float], ...] = (),
        elapsed_trial_s: Optional[float] = None,
        force: bool = False,
    ) -> SpectrogramSnapshot:
        """Compute (or reuse cached) 10 Hz STFT snapshot over the latest `window_s` seconds."""
        eff_span = min(self._span_s, max(4.0, float(window_s))) if window_s is not None else self._span_s

        rel_intervals: list[tuple[float, float]] = []
        if boost_intervals and elapsed_trial_s is not None and math.isfinite(elapsed_trial_s):
            now_t = float(elapsed_trial_s)
            for t0, t1 in boost_intervals:
                r0 = float(t0) - now_t
                r1 = float(t1) - now_t
                if r1 >= -eff_span and r0 <= 0.0:
                    rel_intervals.append((max(-eff_span, r0), min(0.0, r1)))
        else:
            rel_intervals = [(float(a), float(b)) for a, b in boost_intervals]

        if (
            not force
            and self._cached_live is not None
            and self._dirty_samples < SPEC_HOP_SAMPLES
            and abs(self._cached_live.span_s - eff_span) < 1e-6
            and self._cached_live.channel_mode == self._channel_mode
        ):
            return SpectrogramSnapshot(
                times_s=self._cached_live.times_s,
                freqs_hz=self._cached_live.freqs_hz,
                psd_db=self._cached_live.psd_db,
                alpha_band_uv2=self._cached_live.alpha_band_uv2,
                boost_intervals=tuple(rel_intervals),
                span_s=eff_span,
                channel_mode=self._channel_mode,
                is_trial_frozen=False,
                label=self._cached_live.label,
            )

        self._dirty_samples = 0
        need_samples = min(self._max_samples, int(round(eff_span * self._fs)) + SPEC_WIN_SAMPLES)
        avail = min(need_samples, self._total_samples)
        src_buf = self._oz_buf if self._channel_mode == "oz" else self._mean_buf

        if avail < SPEC_WIN_SAMPLES:
            full_freq = np.fft.rfftfreq(SPEC_WIN_SAMPLES, 1.0 / self._fs)
            fmask = (full_freq >= SPEC_FMIN_HZ) & (full_freq <= SPEC_FMAX_HZ)
            freqs = full_freq[fmask]
            snap = SpectrogramSnapshot(
                times_s=np.empty(0, dtype=np.float64),
                freqs_hz=freqs,
                psd_db=np.empty((0, len(freqs)), dtype=np.float64),
                alpha_band_uv2=np.empty(0, dtype=np.float64),
                boost_intervals=tuple(rel_intervals),
                span_s=eff_span,
                channel_mode=self._channel_mode,
                is_trial_frozen=False,
                label="Live STFT (warming up 1.0 s)",
            )
            self._cached_live = snap
            return snap

        samples = src_buf[-avail:]
        last_idx = max(0, self._total_samples - 1)
        centers_s, freq, density, _hop_s = short_time_psd(
            samples,
            SPEC_WIN_SAMPLES,
            self._fs,
            last_sample=last_idx,
            overlap=SPEC_OVERLAP,
        )
        fmask = (freq >= SPEC_FMIN_HZ) & (freq <= SPEC_FMAX_HZ)
        freqs_crop = np.asarray(freq[fmask], dtype=np.float64)
        alpha_mask = (freq >= ALPHA_FMIN_HZ) & (freq <= ALPHA_FMAX_HZ)
        df = float(freq[1] - freq[0]) if len(freq) > 1 else 1.0

        if len(centers_s) == 0:
            psd_db = np.empty((0, len(freqs_crop)), dtype=np.float64)
            alpha_env = np.empty(0, dtype=np.float64)
        else:
            tmask = centers_s >= -eff_span
            centers_s = np.asarray(centers_s[tmask], dtype=np.float64)
            dens_crop = density[tmask][:, fmask]
            valid_rows = np.isfinite(dens_crop).all(axis=1)
            psd_db = np.full(dens_crop.shape, np.nan, dtype=np.float64)
            if np.any(valid_rows):
                psd_db[valid_rows] = 10.0 * np.log10(np.maximum(dens_crop[valid_rows], PSD_DB_FLOOR))
            alpha_slice = density[tmask][:, alpha_mask]
            alpha_env = np.where(
                np.isfinite(alpha_slice).all(axis=1),
                np.sum(np.where(np.isfinite(alpha_slice), alpha_slice, 0.0), axis=1) * df,
                np.nan,
            )

        snap = SpectrogramSnapshot(
            times_s=centers_s,
            freqs_hz=freqs_crop,
            psd_db=psd_db,
            alpha_band_uv2=alpha_env,
            boost_intervals=tuple(rel_intervals),
            span_s=eff_span,
            channel_mode=self._channel_mode,
            is_trial_frozen=False,
            label=f"Live STFT · {'Oz' if self._channel_mode == 'oz' else 'PO7/Oz/PO8'}",
        )
        self._cached_live = snap
        return snap

    def _frequency_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        full_freq = np.fft.rfftfreq(SPEC_WIN_SAMPLES, 1.0 / self._fs)
        fmask = (full_freq >= SPEC_FMIN_HZ) & (full_freq <= SPEC_FMAX_HZ)
        alpha_mask = (full_freq >= ALPHA_FMIN_HZ) & (full_freq <= ALPHA_FMAX_HZ)
        df = float(full_freq[1] - full_freq[0]) if len(full_freq) > 1 else 1.0
        return full_freq, fmask, np.asarray(full_freq[fmask], dtype=np.float64), alpha_mask, df

    def freeze_completed_trial(
        self,
        *,
        duration_s: float,
        boost_intervals: tuple[tuple[float, float], ...],
        label: str,
    ) -> SpectrogramSnapshot:
        """Freeze the just-completed trial's spectrogram mapped 1:1 onto `[0 .. duration_s]`."""
        self._trial_active = False
        raw_dur = float(duration_s) if math.isfinite(float(duration_s)) else self._span_s
        dur = min(self._span_s, max(1.0 / self._fs, raw_dur))
        clamped_boosts = tuple(
            (max(0.0, min(dur, float(a))), max(0.0, min(dur, float(b))))
            for a, b in boost_intervals
            if float(b) > float(a)
        )
        _full_f, _fmask_default, freqs_crop, _alpha_m, _df = self._frequency_axes()
        src_buf = self._oz_buf if self._channel_mode == "oz" else self._mean_buf

        if self._trial_has_session:
            self._trial_has_session = False
            finite_trial_idx = np.flatnonzero(np.isfinite(self._trial_time_buf))
            if len(finite_trial_idx) == 0:
                frozen = SpectrogramSnapshot(
                    times_s=np.empty(0, dtype=np.float64),
                    freqs_hz=freqs_crop,
                    psd_db=np.empty((0, len(freqs_crop)), dtype=np.float64),
                    alpha_band_uv2=np.empty(0, dtype=np.float64),
                    boost_intervals=clamped_boosts,
                    span_s=dur,
                    channel_mode=self._channel_mode,
                    is_trial_frozen=True,
                    label=label,
                )
                self._frozen_trial = frozen
                return frozen

            first_t_idx = int(finite_trial_idx[0])
            last_t_idx = int(finite_trial_idx[-1])
            buf_avail_start = max(0, self._max_samples - self._total_samples)
            slice_start = max(buf_avail_start, first_t_idx - (SPEC_WIN_SAMPLES - 1))
            slice_end = last_t_idx + 1
            samples = src_buf[slice_start:slice_end]
            t_slice = self._trial_time_buf[slice_start:slice_end]

            if len(samples) < SPEC_WIN_SAMPLES:
                frozen = SpectrogramSnapshot(
                    times_s=np.empty(0, dtype=np.float64),
                    freqs_hz=freqs_crop,
                    psd_db=np.empty((0, len(freqs_crop)), dtype=np.float64),
                    alpha_band_uv2=np.empty(0, dtype=np.float64),
                    boost_intervals=clamped_boosts,
                    span_s=dur,
                    channel_mode=self._channel_mode,
                    is_trial_frozen=True,
                    label=label,
                )
                self._frozen_trial = frozen
                return frozen

            hop = max(1, round(SPEC_WIN_SAMPLES * (1.0 - SPEC_OVERLAP)))
            size = len(samples)
            skip = (size - SPEC_WIN_SAMPLES) % hop
            _centers_rel, freq, density, _hop_s = short_time_psd(
                samples,
                SPEC_WIN_SAMPLES,
                self._fs,
                last_sample=None,
                overlap=SPEC_OVERLAP,
            )
            fmask = (freq >= SPEC_FMIN_HZ) & (freq <= SPEC_FMAX_HZ)
            freqs_out = np.asarray(freq[fmask], dtype=np.float64)
            alpha_mask = (freq >= ALPHA_FMIN_HZ) & (freq <= ALPHA_FMAX_HZ)
            df = float(freq[1] - freq[0]) if len(freq) > 1 else 1.0
            half_win_s = 0.5 * (SPEC_WIN_SAMPLES - 1) / self._fs

            n_frames = len(_centers_rel)
            end_indices = skip + np.arange(n_frames) * hop + (SPEC_WIN_SAMPLES - 1)
            end_t = t_slice[end_indices]
            trial_centers = end_t - half_win_s
            keep = np.isfinite(trial_centers) & (trial_centers >= -1e-6) & (trial_centers <= dur + 1e-6)

            if not np.any(keep):
                psd_db = np.empty((0, len(freqs_out)), dtype=np.float64)
                alpha_env = np.empty(0, dtype=np.float64)
                times_out = np.empty(0, dtype=np.float64)
            else:
                times_out = np.clip(np.asarray(trial_centers[keep], dtype=np.float64), 0.0, dur)
                dens_crop = density[keep][:, fmask]
                valid_rows = np.isfinite(dens_crop).all(axis=1)
                psd_db = np.full(dens_crop.shape, np.nan, dtype=np.float64)
                if np.any(valid_rows):
                    psd_db[valid_rows] = 10.0 * np.log10(np.maximum(dens_crop[valid_rows], PSD_DB_FLOOR))
                alpha_slice = density[keep][:, alpha_mask]
                alpha_env = np.where(
                    np.isfinite(alpha_slice).all(axis=1),
                    np.sum(np.where(np.isfinite(alpha_slice), alpha_slice, 0.0), axis=1) * df,
                    np.nan,
                )

            frozen = SpectrogramSnapshot(
                times_s=times_out,
                freqs_hz=freqs_out,
                psd_db=psd_db,
                alpha_band_uv2=alpha_env,
                boost_intervals=clamped_boosts,
                span_s=dur,
                channel_mode=self._channel_mode,
                is_trial_frozen=True,
                label=label,
            )
            self._frozen_trial = frozen
            return frozen

        need_samples = min(self._max_samples, int(round(dur * self._fs)) + SPEC_WIN_SAMPLES)
        avail = min(need_samples, self._total_samples)
        if avail < SPEC_WIN_SAMPLES:
            frozen = SpectrogramSnapshot(
                times_s=np.empty(0, dtype=np.float64),
                freqs_hz=freqs_crop,
                psd_db=np.empty((0, len(freqs_crop)), dtype=np.float64),
                alpha_band_uv2=np.empty(0, dtype=np.float64),
                boost_intervals=clamped_boosts,
                span_s=dur,
                channel_mode=self._channel_mode,
                is_trial_frozen=True,
                label=label,
            )
            self._frozen_trial = frozen
            return frozen

        samples = src_buf[-avail:]
        last_idx = max(0, self._total_samples - 1)
        centers_s, freq, density, _hop_s = short_time_psd(
            samples,
            SPEC_WIN_SAMPLES,
            self._fs,
            last_sample=last_idx,
            overlap=SPEC_OVERLAP,
        )
        fmask = (freq >= SPEC_FMIN_HZ) & (freq <= SPEC_FMAX_HZ)
        freqs_out = np.asarray(freq[fmask], dtype=np.float64)
        alpha_mask = (freq >= ALPHA_FMIN_HZ) & (freq <= ALPHA_FMAX_HZ)
        df = float(freq[1] - freq[0]) if len(freq) > 1 else 1.0

        if len(centers_s) == 0:
            times_out = np.empty(0, dtype=np.float64)
            psd_db = np.empty((0, len(freqs_out)), dtype=np.float64)
            alpha_env = np.empty(0, dtype=np.float64)
        else:
            tmask = centers_s >= -dur - 1e-9
            times_out = np.clip(np.asarray(centers_s[tmask], dtype=np.float64) + dur, 0.0, dur)
            dens_crop = density[tmask][:, fmask]
            valid_rows = np.isfinite(dens_crop).all(axis=1)
            psd_db = np.full(dens_crop.shape, np.nan, dtype=np.float64)
            if np.any(valid_rows):
                psd_db[valid_rows] = 10.0 * np.log10(np.maximum(dens_crop[valid_rows], PSD_DB_FLOOR))
            alpha_slice = density[tmask][:, alpha_mask]
            alpha_env = np.where(
                np.isfinite(alpha_slice).all(axis=1),
                np.sum(np.where(np.isfinite(alpha_slice), alpha_slice, 0.0), axis=1) * df,
                np.nan,
            )

        frozen = SpectrogramSnapshot(
            times_s=times_out,
            freqs_hz=freqs_out,
            psd_db=psd_db,
            alpha_band_uv2=alpha_env,
            boost_intervals=clamped_boosts,
            span_s=dur,
            channel_mode=self._channel_mode,
            is_trial_frozen=True,
            label=label,
        )
        self._frozen_trial = frozen
        return frozen


class ArchiveStftCache:
    """Precomputed gap-honest 10 Hz STFT cache for O(log N) `.gteg` replay & `.mp4` rendering."""

    def __init__(
        self,
        *,
        oz_raw: np.ndarray,
        mean_raw: np.ndarray,
        counters: np.ndarray,
        validations: np.ndarray,
        sample_monos: np.ndarray,
        sampling_rate: float = FS_HZ,
    ) -> None:
        self._fs = float(sampling_rate) if math.isfinite(float(sampling_rate)) and sampling_rate > 0 else FS_HZ
        full_freq = np.fft.rfftfreq(SPEC_WIN_SAMPLES, 1.0 / self._fs)
        fmask = (full_freq >= SPEC_FMIN_HZ) & (full_freq <= SPEC_FMAX_HZ)
        alpha_mask = (full_freq >= ALPHA_FMIN_HZ) & (full_freq <= ALPHA_FMAX_HZ)
        self._freqs_hz = np.asarray(full_freq[fmask], dtype=np.float64)
        df = float(full_freq[1] - full_freq[0]) if len(full_freq) > 1 else 1.0

        n = min(len(oz_raw), len(mean_raw), len(counters), len(validations), len(sample_monos))
        if n < SPEC_WIN_SAMPLES:
            self._center_monos = np.empty(0, dtype=np.float64)
            self._psd_by_mode: dict[str, np.ndarray] = {
                "oz": np.empty((0, len(self._freqs_hz)), dtype=np.float64),
                "posterior_mean": np.empty((0, len(self._freqs_hz)), dtype=np.float64),
            }
            self._alpha_by_mode: dict[str, np.ndarray] = {
                "oz": np.empty(0, dtype=np.float64),
                "posterior_mean": np.empty(0, dtype=np.float64),
            }
            return

        oz_stream: list[float] = []
        mean_stream: list[float] = []
        mono_stream: list[float] = []
        last_cnt: Optional[float] = None
        for r in range(n):
            cnt = float(counters[r])
            val = float(validations[r])
            t_m = float(sample_monos[r])
            if not math.isfinite(val) or val != 1.0 or not math.isfinite(cnt) or cnt < 0.0:
                oz_stream.append(math.nan)
                mean_stream.append(math.nan)
                mono_stream.append(t_m)
                last_cnt = None
                continue
            if last_cnt is not None and not _is_contiguous_counter(last_cnt, cnt):
                prev_t = mono_stream[-1] if mono_stream else t_m
                oz_stream.append(math.nan)
                mean_stream.append(math.nan)
                mono_stream.append(0.5 * (prev_t + t_m))
            last_cnt = cnt
            oz_stream.append(float(oz_raw[r]))
            mean_stream.append(float(mean_raw[r]))
            mono_stream.append(t_m)

        oz_arr = np.asarray(oz_stream, dtype=np.float64)
        mean_arr = np.asarray(mean_stream, dtype=np.float64)
        mono_arr = np.asarray(mono_stream, dtype=np.float64)

        if len(oz_arr) < SPEC_WIN_SAMPLES:
            self._center_monos = np.empty(0, dtype=np.float64)
            self._psd_by_mode = {
                "oz": np.empty((0, len(self._freqs_hz)), dtype=np.float64),
                "posterior_mean": np.empty((0, len(self._freqs_hz)), dtype=np.float64),
            }
            self._alpha_by_mode = {
                "oz": np.empty(0, dtype=np.float64),
                "posterior_mean": np.empty(0, dtype=np.float64),
            }
            return

        hop = max(1, round(SPEC_WIN_SAMPLES * (1.0 - SPEC_OVERLAP)))
        size = len(oz_arr)
        skip = (size - SPEC_WIN_SAMPLES) % hop
        half_win_s = 0.5 * (SPEC_WIN_SAMPLES - 1) / self._fs

        self._psd_by_mode = {}
        self._alpha_by_mode = {}
        center_monos: Optional[np.ndarray] = None
        end_monos: Optional[np.ndarray] = None

        for mode_key, sig_arr in (("oz", oz_arr), ("posterior_mean", mean_arr)):
            _rel_c, freq, density, _hop_s = short_time_psd(
                sig_arr,
                SPEC_WIN_SAMPLES,
                self._fs,
                last_sample=None,
                overlap=SPEC_OVERLAP,
            )
            n_frames = len(_rel_c)
            if center_monos is None:
                end_indices = skip + np.arange(n_frames) * hop + (SPEC_WIN_SAMPLES - 1)
                end_monos = np.asarray(mono_arr[end_indices], dtype=np.float64)
                center_monos = end_monos - half_win_s
            fm = (freq >= SPEC_FMIN_HZ) & (freq <= SPEC_FMAX_HZ)
            am = (freq >= ALPHA_FMIN_HZ) & (freq <= ALPHA_FMAX_HZ)
            dens_crop = density[:, fm]
            valid_rows = np.isfinite(dens_crop).all(axis=1)
            psd_db = np.full(dens_crop.shape, np.nan, dtype=np.float64)
            if np.any(valid_rows):
                psd_db[valid_rows] = 10.0 * np.log10(np.maximum(dens_crop[valid_rows], PSD_DB_FLOOR))
            alpha_slice = density[:, am]
            alpha_env = np.where(
                np.isfinite(alpha_slice).all(axis=1),
                np.sum(np.where(np.isfinite(alpha_slice), alpha_slice, 0.0), axis=1) * df,
                np.nan,
            )
            self._psd_by_mode[mode_key] = psd_db
            self._alpha_by_mode[mode_key] = alpha_env

        self._end_monos = end_monos if end_monos is not None else np.empty(0, dtype=np.float64)
        self._center_monos = center_monos if center_monos is not None else np.empty(0, dtype=np.float64)

    def snapshot_at(
        self,
        target_mono_s: float,
        *,
        channel_mode: str = "oz",
        span_s: float = DEFAULT_SPAN_S,
        boost_intervals_mono: tuple[tuple[float, float], ...] = (),
    ) -> SpectrogramSnapshot:
        """Return the causal STFT snapshot at `target_mono_s` over `[target_mono_s - span_s, target_mono_s]`."""
        mode = channel_mode if channel_mode in ("oz", "posterior_mean") else "oz"
        eff_span = max(4.0, float(span_s)) if math.isfinite(float(span_s)) else DEFAULT_SPAN_S
        t_now = float(target_mono_s) if math.isfinite(float(target_mono_s)) else 0.0

        rel_boosts: list[tuple[float, float]] = []
        for m0, m1 in boost_intervals_mono:
            b0 = float(m0) - t_now
            b1 = float(m1) - t_now
            if b1 >= -eff_span and b0 <= 0.0 and b1 > b0:
                rel_boosts.append((max(-eff_span, b0), min(0.0, b1)))

        if len(self._center_monos) == 0:
            return SpectrogramSnapshot(
                times_s=np.empty(0, dtype=np.float64),
                freqs_hz=self._freqs_hz,
                psd_db=np.empty((0, len(self._freqs_hz)), dtype=np.float64),
                alpha_band_uv2=np.empty(0, dtype=np.float64),
                boost_intervals=tuple(rel_boosts),
                span_s=eff_span,
                channel_mode=mode,
                is_trial_frozen=False,
                label="Replay STFT (warming up 1.0 s)",
            )

        # Include only causal STFT windows whose final sample has arrived by `t_now`
        hi = int(np.searchsorted(self._end_monos, t_now + 1e-9, side="right"))
        if hi <= 0:
            return SpectrogramSnapshot(
                times_s=np.empty(0, dtype=np.float64),
                freqs_hz=self._freqs_hz,
                psd_db=np.empty((0, len(self._freqs_hz)), dtype=np.float64),
                alpha_band_uv2=np.empty(0, dtype=np.float64),
                boost_intervals=tuple(rel_boosts),
                span_s=eff_span,
                channel_mode=mode,
                is_trial_frozen=False,
                label="Replay STFT (warming up 1.0 s)",
            )

        lo = int(np.searchsorted(self._center_monos[:hi], t_now - eff_span - 1e-9, side="left"))
        times_rel = np.clip(self._center_monos[lo:hi] - t_now, -eff_span, 0.0)
        psd_slice = self._psd_by_mode[mode][lo:hi]
        alpha_slice = self._alpha_by_mode[mode][lo:hi]
        return SpectrogramSnapshot(
            times_s=times_rel,
            freqs_hz=self._freqs_hz,
            psd_db=psd_slice,
            alpha_band_uv2=alpha_slice,
            boost_intervals=tuple(rel_boosts),
            span_s=eff_span,
            channel_mode=mode,
            is_trial_frozen=False,
            label=f"Replay STFT · {'Oz' if mode == 'oz' else 'PO7/Oz/PO8'}",
        )


__all__ = [
    "ALPHA_FMAX_HZ",
    "ALPHA_FMIN_HZ",
    "ArchiveStftCache",
    "DEFAULT_SPAN_S",
    "PSD_DB_FLOOR",
    "PulseSpectrogramBuffer",
    "SPEC_FMAX_HZ",
    "SPEC_FMIN_HZ",
    "SPEC_HOP_SAMPLES",
    "SPEC_OVERLAP",
    "SPEC_WIN_SAMPLES",
    "SpectrogramSnapshot",
]
