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
    FS_HZ,
    POSTERIOR_INDICES,
    TELEMETRY_COUNTER_IDX,
    TELEMETRY_VALIDATION_IDX,
    VALID_CHANNEL_MODES,
)
from eeg_spectrum import short_time_psd  # noqa: E402

SPEC_WIN_SAMPLES: int = 250       # 1.0 s periodic-Hann window -> 1.0 Hz frequency resolution
SPEC_HOP_SAMPLES: int = 25        # 100 ms hop -> 10 Hz STFT columns
SPEC_OVERLAP: float = 0.90        # 1 - (25 / 250)
SPEC_FMIN_HZ: float = 2.0
SPEC_FMAX_HZ: float = 25.0
ALPHA_FMIN_HZ: float = 8.0
ALPHA_FMAX_HZ: float = 12.0
DEFAULT_SPAN_S: float = 60.0
PSD_DB_FLOOR: float = 1e-4        # -40 dB (µV²/Hz) floor


def _counter_contiguous(prev_cnt: float, cur_cnt: float) -> bool:
    p = int(round(prev_cnt))
    c = int(round(cur_cnt))
    if c == p + 1:
        return True
    # 32-bit or 16-bit hardware counter wraparound
    return (p == 0xFFFFFFFF and c == 0) or (p == 0xFFFF and c == 0)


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
        self._total_samples: int = 0
        self._last_counter: Optional[float] = None
        self._dirty_samples: int = 0
        self._cached_live: Optional[SpectrogramSnapshot] = None
        self._frozen_trial: Optional[SpectrogramSnapshot] = None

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

    def mark_gap(self) -> None:
        """Insert a single idempotent `NaN` gap seam during `SIGNAL HOLD` without scrolling away clean trial data."""
        self._last_counter = None
        if self._total_samples <= 0:
            return
        if not math.isnan(float(self._oz_buf[-1])):
            nan_row = np.asarray([math.nan], dtype=np.float64)
            self._append_samples(nan_row, nan_row)

    def reset(self) -> None:
        self._oz_buf.fill(np.nan)
        self._mean_buf.fill(np.nan)
        self._total_samples = 0
        self._last_counter = None
        self._dirty_samples = 0
        self._cached_live = None
        self._frozen_trial = None

    def _append_samples(self, oz_vals: np.ndarray, mean_vals: np.ndarray) -> None:
        n = len(oz_vals)
        if n <= 0:
            return
        if n >= self._max_samples:
            self._oz_buf[:] = oz_vals[-self._max_samples :]
            self._mean_buf[:] = mean_vals[-self._max_samples :]
        else:
            self._oz_buf[:-n] = self._oz_buf[n:]
            self._oz_buf[-n:] = oz_vals
            self._mean_buf[:-n] = self._mean_buf[n:]
            self._mean_buf[-n:] = mean_vals
        self._total_samples += n
        self._dirty_samples += n

    def push_frame(self, eeg_f32: np.ndarray, telemetry_f32: Optional[np.ndarray] = None) -> None:
        """Ingest `(N, 8)` raw EEG + optional `(N, 9)` telemetry, marking dropouts as `NaN` gaps."""
        eeg = np.asarray(eeg_f32, dtype=np.float64)
        if eeg.ndim != 2 or eeg.shape[0] == 0 or eeg.shape[1] < 8:
            return
        n = int(eeg.shape[0])
        i_po7, i_oz, i_po8 = POSTERIOR_INDICES
        oz_raw = eeg[:, i_oz]
        mean_raw = (eeg[:, i_po7] + eeg[:, i_oz] + eeg[:, i_po8]) / 3.0

        if telemetry_f32 is None:
            self._append_samples(oz_raw, mean_raw)
            return

        tel = np.asarray(telemetry_f32, dtype=np.float64)
        if tel.ndim != 2 or tel.shape[0] != n or tel.shape[1] <= TELEMETRY_VALIDATION_IDX:
            self._append_samples(oz_raw, mean_raw)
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
            if self._last_counter is not None and not _counter_contiguous(self._last_counter, cnt):
                # Insert explicit NaN gap marker so STFT never bridges across dropped packets
                oz_out.append(math.nan)
                mean_out.append(math.nan)
            self._last_counter = cnt
            oz_out.append(float(oz_raw[r]))
            mean_out.append(float(mean_raw[r]))

        self._append_samples(np.asarray(oz_out, dtype=np.float64), np.asarray(mean_out, dtype=np.float64))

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

        # Convert trial-relative boost intervals `[t0, t1]` into live-window coordinates `[-eff_span, 0]`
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
                label="Live STFT (warming up 1.0 s window)",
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

    def freeze_completed_trial(
        self,
        *,
        duration_s: float,
        boost_intervals: tuple[tuple[float, float], ...],
        label: str,
    ) -> SpectrogramSnapshot:
        """Freeze the just-completed trial's spectrogram mapped onto `[0 .. duration_s]`."""
        dur = max(4.0, min(self._span_s, float(duration_s)))
        live = self.compute_live_snapshot(
            window_s=dur,
            boost_intervals=boost_intervals,
            elapsed_trial_s=dur,
            force=True,
        )
        # Shift live times `[-dur .. 0]` -> `[0 .. dur]` so boost intervals `[t0, t1]` align directly
        shifted_times = live.times_s + dur if len(live.times_s) else live.times_s
        clamped_boosts = tuple(
            (max(0.0, min(dur, float(a))), max(0.0, min(dur, float(b))))
            for a, b in boost_intervals
            if float(b) > float(a)
        )
        frozen = SpectrogramSnapshot(
            times_s=shifted_times,
            freqs_hz=live.freqs_hz,
            psd_db=live.psd_db.copy(),
            alpha_band_uv2=live.alpha_band_uv2.copy(),
            boost_intervals=clamped_boosts,
            span_s=dur,
            channel_mode=self._channel_mode,
            is_trial_frozen=True,
            label=label,
        )
        self._frozen_trial = frozen
        return frozen


__all__ = [
    "ALPHA_FMAX_HZ",
    "ALPHA_FMIN_HZ",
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
