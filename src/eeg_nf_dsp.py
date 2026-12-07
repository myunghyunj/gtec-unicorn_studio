#!/usr/bin/env python3
"""Reusable Neurofeedback DSP, Dry-Cap Artifact/Tilt Guard, and Baseline Calibrator.

Pure Python + NumPy + SciPy building blocks with ZERO Qt / PySide6 / game-specific
dependencies, shared across `plugins/doodle_jump/`, `plugins/alpha_bar_trainer.py`,
`nf_doodle_replay.py`, and external SDK plugins (`eeg_plugin_sdk.py`).
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from eeg_channel_dsp import (
    MOTOR_CORTEX_INDICES, UNICORN_CHANNEL_INDEX, UNICORN_CHANNEL_NAMES, BandEstimate,
    MultiChannelBandTracker, NodeQualityMetrics, _RollingWindowPtp, _coerce_eeg_and_telemetry,
    _counter_delta, _is_contiguous_counter, alpha_power_uv2, band_power_uv2,
    compute_max_raw_ptp_uv_from_raw, count_dropout_resets_from_raw, evaluate_channel_quality,
    resolve_channel_index,
)

FS_HZ: float = 250.0
WIN_SAMPLES: int = 500
HOP_SAMPLES: int = 25
ALPHA_FMIN_HZ: float = 8.0
ALPHA_FMAX_HZ: float = 12.0
POSTERIOR_INDICES: tuple[int, int, int] = (5, 6, 7)  # PO7=5, Oz=6, PO8=7
POSTERIOR_LABELS: tuple[str, str, str] = ("PO7", "Oz", "PO8")
CALIBRATION_DURATION_S: float = 20.0
CALIBRATION_EXCLUDE_S: float = 2.0
DEFAULT_BASELINE_UV2: float = 15.0

TELEMETRY_ACCEL_SLICE: slice = slice(0, 3)
TELEMETRY_GYRO_SLICE: slice = slice(3, 6)
TELEMETRY_BATTERY_IDX: int = 6
TELEMETRY_COUNTER_IDX: int = 7
TELEMETRY_VALIDATION_IDX: int = 8

UINT32_MOD: int = 2**32
UINT32_ROLLOVER_MARGIN: int = 10_000
DEFAULT_ADC_RANGE_UV: tuple[float, float] = (-750000.0, 750000.0)

VALID_CHANNEL_MODES: tuple[str, str] = ("oz", "posterior_mean")
VALID_GUARD_MODES: tuple[str, str, str] = ("dry_cap", "standard", "dropout_only")
GUARD_MODE_PRESETS: dict[str, dict[str, float | None]] = {
    "dry_cap": {"ptp_limit_uv": 1200.0, "motion_g_limit": 0.45, "gyro_dps_limit": 160.0},
    "standard": {"ptp_limit_uv": 500.0, "motion_g_limit": 0.35, "gyro_dps_limit": 120.0},
    "dropout_only": {"ptp_limit_uv": None, "motion_g_limit": None, "gyro_dps_limit": None},
}
MIN_AC_FILTER_SAMPLES: int = 28  # 4th-order Butterworth 1-40 Hz SOS warmup span


# ---------------------------------------------------------------------------
# 1. Exact 10 Hz Posterior Alpha Tracker (Sample-Count-Driven, 25-Sample Hop)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlphaEstimate:
    """Single 10 Hz posterior alpha estimate synchronized to exact sample indices."""

    estimate_index: int
    segment_id: int
    window_start_sample_index: int
    window_end_sample_index: int
    delta_samples_in_segment: int | None
    window_end_mono_s: float
    po7_uv2: float
    oz_uv2: float
    po8_uv2: float
    composite_uv2: float
    recorded_sample_index: int | None = None
    recorded_window_start_sample_index: int | None = None
    frame_arrival_mono_s: float | None = None
    window_clean: bool = True
    po7_valid: bool = True
    oz_valid: bool = True
    po8_valid: bool = True
    oz_window_clean: bool | None = None
    posterior_window_clean: bool | None = None
    recorded_window_contiguous: bool | None = None

    @property
    def timestamp_s(self) -> float:
        return self.window_end_mono_s

    def is_valid_for_mode(self, channel_mode: str) -> bool:
        if channel_mode == "oz":
            return bool(self.oz_valid and math.isfinite(float(self.oz_uv2)))
        return bool(self.po7_valid and self.oz_valid and self.po8_valid and math.isfinite(float(self.composite_uv2)))

    def is_window_clean_for_mode(self, channel_mode: str) -> bool:
        if not self.is_valid_for_mode(channel_mode):
            return False
        if channel_mode == "oz":
            return bool(self.window_clean if self.oz_window_clean is None else self.oz_window_clean)
        return bool(self.window_clean if self.posterior_window_clean is None else self.posterior_window_clean)

    def to_alpha_10hz_row(self, *, use_recorded_index: bool = False) -> list[float]:
        """Serialize to an 8-element float64 row matching ``gteg_format.ALPHA_10HZ_COLUMNS``."""
        if use_recorded_index and self.recorded_sample_index is not None:
            win_end = float(self.recorded_sample_index)
            win_start = (
                float(self.recorded_window_start_sample_index)
                if self.recorded_window_start_sample_index is not None
                else float(self.recorded_sample_index - (WIN_SAMPLES - 1))
            )
        else:
            win_start = float(self.window_start_sample_index)
            win_end = float(self.window_end_sample_index)
        delta = math.nan if self.delta_samples_in_segment is None else float(self.delta_samples_in_segment)
        return [
            float(self.segment_id), win_start, win_end, delta,
            float(self.window_end_mono_s), float(self.po7_uv2), float(self.oz_uv2), float(self.po8_uv2),
        ]


class PosteriorAlphaTracker:
    """Sample-count-driven exact 10 Hz posterior alpha estimator (PO7, Oz, PO8)."""

    def __init__(
        self, *, sampling_rate: float = FS_HZ, win_samples: int = WIN_SAMPLES,
        hop_samples: int = HOP_SAMPLES, posterior_indices: tuple[int, int, int] = POSTERIOR_INDICES,
        adc_range_uv: tuple[float, float] = DEFAULT_ADC_RANGE_UV, channel_mode: str | None = None,
    ) -> None:
        if sampling_rate <= 0.0 or not math.isfinite(sampling_rate):
            raise ValueError(f"sampling_rate must be positive and finite, got {sampling_rate}")
        if win_samples < 2:
            raise ValueError(f"win_samples must be >= 2, got {win_samples}")
        if hop_samples < 1:
            raise ValueError(f"hop_samples must be >= 1, got {hop_samples}")
        if len(posterior_indices) != 3:
            raise ValueError(f"posterior_indices must have length 3, got {posterior_indices}")
        lo, hi = float(adc_range_uv[0]), float(adc_range_uv[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"Invalid adc_range_uv: {adc_range_uv}")
        if channel_mode is not None and channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}")
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self._clip_lo, self._clip_hi = mid - 0.99 * half, mid + 0.99 * half
        self._fs, self._win_samples, self._hop_samples = float(sampling_rate), int(win_samples), int(hop_samples)
        self._post_idx: tuple[int, int, int] = tuple(int(i) for i in posterior_indices)
        self._channel_mode: str | None = channel_mode
        self.reset()

    def reset(self) -> None:
        """Reset all rolling buffers, segment counters, and delta invariant trackers."""
        self._buf: deque[tuple[float, float, float]] = deque(maxlen=self._win_samples)
        self._idx_buf: deque[int] = deque(maxlen=self._win_samples)
        self._rec_idx_buf: deque[int | None] = deque(maxlen=self._win_samples)
        self._segment_id = 1
        self._last_sample_mono_s: float | None = None
        self._total_samples_seen = self._valid_sample_count = self._bt_reset_count = self._estimate_count = 0
        self._channel_nan_drops, self._channel_nan_counts = 0, [0, 0, 0]
        self._within_seg_deltas: list[int] = []
        self._reset_segment_buffers(bump_segment=False)

    def set_channel_mode(self, mode: str) -> None:
        if mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {mode!r}")
        self._channel_mode = mode

    @property
    def channel_mode(self) -> str | None: return self._channel_mode
    @property
    def sampling_rate(self) -> float: return self._fs
    @property
    def win_samples(self) -> int: return self._win_samples
    @property
    def hop_samples(self) -> int: return self._hop_samples
    @property
    def sample_count(self) -> int: return self._total_samples_seen
    @property
    def valid_sample_count(self) -> int: return self._valid_sample_count
    @property
    def bt_reset_count(self) -> int: return self._bt_reset_count
    @property
    def dropout_resets(self) -> int: return self._bt_reset_count
    @property
    def channel_nan_drops(self) -> int: return self._channel_nan_drops
    @property
    def channel_nan_counts(self) -> tuple[int, int, int]:
        return (self._channel_nan_counts[0], self._channel_nan_counts[1], self._channel_nan_counts[2])
    @property
    def estimate_count(self) -> int: return self._estimate_count
    @property
    def segment_id(self) -> int: return self._segment_id
    @property
    def buffer_fill(self) -> int: return len(self._buf)
    @property
    def latest_sample_mono_s(self) -> float | None: return self._last_sample_mono_s
    @property
    def latest_estimate(self) -> AlphaEstimate | None: return self._latest_estimate
    @property
    def within_segment_deltas_all_25(self) -> bool | None:
        return None if not self._within_seg_deltas else all(d == self._hop_samples for d in self._within_seg_deltas)

    def buffer_fill_for_mode(self, channel_mode: str = "oz") -> int:
        if channel_mode == "oz":
            return min(self._win_samples, self._ch_valid_run[1])
        return min(self._win_samples, min(self._ch_valid_run))

    def _reset_segment_buffers(self, *, bump_segment: bool) -> None:
        if bump_segment:
            self._segment_id += 1
            self._bt_reset_count += 1
        self._buf.clear()
        self._idx_buf.clear()
        self._rec_idx_buf.clear()
        self._contiguous_recorded_samples = 0
        self._ch_valid_run, self._ch_unclipped_run, self._guard_clean_run = [0, 0, 0], [0, 0, 0], 0
        self._last_buf_counter = self._last_emit_end_idx = self._segment_origin_s = self._latest_estimate = None
        self._segment_sample_offset = self._samples_since_emit = 0
        self._segment_has_emitted = False

    def push_frame(
        self, eeg_f32: np.ndarray, telemetry_f32: np.ndarray, arrival_mono_s: float,
        recorded_sample_index: int | None = None, *, sample_clean: Sequence[bool] | np.ndarray | None = None,
    ) -> list[AlphaEstimate]:
        """Ingest one variable-length raw frame ``(N, 8)`` EEG + ``(N, 9)`` telemetry."""
        eeg, tel = _coerce_eeg_and_telemetry(eeg_f32, telemetry_f32)
        n = int(eeg.shape[0])
        if n == 0:
            return []
        clean_flags = None if sample_clean is None else np.asarray(sample_clean, dtype=bool)
        if clean_flags is not None and clean_flags.shape != (n,):
            raise ValueError(f"sample_clean must have shape ({n},), got {clean_flags.shape}")

        raw_arrival = float(arrival_mono_s)
        arrival_f = raw_arrival if math.isfinite(raw_arrival) else float(time.monotonic())
        dt_sample = 1.0 / self._fs
        i_po7, i_oz, i_po8 = self._post_idx
        base_rec_idx = (
            int(recorded_sample_index)
            if recorded_sample_index is not None and not isinstance(recorded_sample_index, bool)
            else None
        )
        emitted: list[AlphaEstimate] = []

        for r in range(n):
            sample_idx = self._total_samples_seen
            self._total_samples_seen += 1
            rec_idx = base_rec_idx + r if base_rec_idx is not None else None
            p_po7, p_oz, p_po8 = float(eeg[r, i_po7]), float(eeg[r, i_oz]), float(eeg[r, i_po8])
            cnt = float(tel[r, TELEMETRY_COUNTER_IDX])
            val = float(tel[r, TELEMETRY_VALIDATION_IDX])

            if not math.isfinite(val) or val != 1.0 or not math.isfinite(cnt) or cnt < 0.0:
                self._reset_segment_buffers(bump_segment=(len(self._buf) > 0))
                continue
            if len(self._buf) > 0 and self._last_buf_counter is not None:
                if not _is_contiguous_counter(self._last_buf_counter, cnt):
                    self._reset_segment_buffers(bump_segment=True)

            if self._segment_origin_s is None:
                cand_origin = arrival_f - (n - 1 - r) * dt_sample
                min_origin = (self._last_sample_mono_s + dt_sample) if self._last_sample_mono_s is not None else -math.inf
                self._segment_origin_s = max(cand_origin, min_origin)
                self._segment_sample_offset = 0
            sample_mono_s = self._segment_origin_s + self._segment_sample_offset * dt_sample
            self._last_sample_mono_s = sample_mono_s
            self._segment_sample_offset += 1

            vals_t = (p_po7, p_oz, p_po8)
            any_finite = False
            for c, v_c in enumerate(vals_t):
                if math.isfinite(v_c):
                    any_finite = True
                    self._ch_valid_run[c] += 1
                    self._ch_unclipped_run[c] = (self._ch_unclipped_run[c] + 1) if (self._clip_lo <= v_c <= self._clip_hi) else 0
                else:
                    if self._ch_valid_run[c] > 0:
                        self._channel_nan_counts[c] += 1
                        self._channel_nan_drops += 1
                    self._ch_valid_run[c] = 0
                    self._ch_unclipped_run[c] = 0

            g_ok = bool(clean_flags[r]) if clean_flags is not None else True
            self._guard_clean_run = (self._guard_clean_run + 1) if g_ok else 0
            if any_finite:
                self._valid_sample_count += 1
            self._buf.append(vals_t)
            self._idx_buf.append(sample_idx)
            # The first and last indices can match even when an interior sample
            # was never recorded. Track the run without changing legacy alpha rows.
            previous_recorded = self._rec_idx_buf[-1] if self._rec_idx_buf else None
            if rec_idx is None or rec_idx < 0:
                self._contiguous_recorded_samples = 0
            elif previous_recorded is None or rec_idx != previous_recorded + 1:
                self._contiguous_recorded_samples = 1
            else:
                self._contiguous_recorded_samples += 1
            self._rec_idx_buf.append(rec_idx)
            self._last_buf_counter = cnt
            if self._segment_has_emitted:
                self._samples_since_emit += 1

            if len(self._buf) == self._win_samples and (
                not self._segment_has_emitted or self._samples_since_emit == self._hop_samples
            ):
                po7_ok = self._ch_valid_run[0] >= self._win_samples
                oz_ok = self._ch_valid_run[1] >= self._win_samples
                po8_ok = self._ch_valid_run[2] >= self._win_samples
                if not (po7_ok or oz_ok or po8_ok):
                    self._samples_since_emit = 0
                    self._latest_estimate = None
                    continue

                win = np.asarray(self._buf, dtype=np.float64)
                po7_pow = alpha_power_uv2(win[:, 0], sampling_rate=self._fs) if po7_ok else math.nan
                oz_pow = alpha_power_uv2(win[:, 1], sampling_rate=self._fs) if oz_ok else math.nan
                po8_pow = alpha_power_uv2(win[:, 2], sampling_rate=self._fs) if po8_ok else math.nan
                comp_pow = float((po7_pow + oz_pow + po8_pow) / 3.0) if (po7_ok and oz_ok and po8_ok) else math.nan

                guard_ok = self._guard_clean_run >= self._win_samples
                u0, u1, u2 = (self._ch_unclipped_run[c] >= self._win_samples for c in range(3))
                oz_clean = bool(oz_ok and u1 and guard_ok)
                post_clean = bool(po7_ok and oz_ok and po8_ok and u0 and u1 and u2 and guard_ok)
                if self._channel_mode == "oz":
                    win_clean = oz_clean
                elif self._channel_mode == "posterior_mean":
                    win_clean = post_clean
                else:
                    win_clean = bool(guard_ok and (not po7_ok or u0) and (not oz_ok or u1) and (not po8_ok or u2))

                win_start_idx, win_end_idx = int(self._idx_buf[0]), int(sample_idx)
                if self._last_emit_end_idx is None:
                    delta_in_seg = None
                else:
                    delta_in_seg = int(win_end_idx - self._last_emit_end_idx)
                    self._within_seg_deltas.append(delta_in_seg)

                self._segment_has_emitted, self._samples_since_emit = True, 0
                self._last_emit_end_idx = win_end_idx
                est_idx = self._estimate_count
                self._estimate_count += 1

                expected_rec_start = rec_idx - (self._win_samples - 1) if rec_idx is not None else None
                rec_start_idx = (
                    int(self._rec_idx_buf[0])
                    if expected_rec_start is not None and self._rec_idx_buf[0] is not None and self._rec_idx_buf[0] == expected_rec_start
                    else (min(-1, expected_rec_start) if expected_rec_start is not None and self._rec_idx_buf[0] is None else expected_rec_start)
                )
                est = AlphaEstimate(
                    estimate_index=est_idx, segment_id=self._segment_id,
                    window_start_sample_index=win_start_idx, window_end_sample_index=win_end_idx,
                    delta_samples_in_segment=delta_in_seg, window_end_mono_s=float(sample_mono_s),
                    po7_uv2=po7_pow, oz_uv2=oz_pow, po8_uv2=po8_pow, composite_uv2=comp_pow,
                    recorded_sample_index=rec_idx, recorded_window_start_sample_index=rec_start_idx,
                    frame_arrival_mono_s=float(arrival_f), window_clean=win_clean,
                    po7_valid=po7_ok, oz_valid=oz_ok, po8_valid=po8_ok,
                    oz_window_clean=oz_clean, posterior_window_clean=post_clean,
                    recorded_window_contiguous=self._contiguous_recorded_samples >= self._win_samples,
                )
                self._latest_estimate = est
                emitted.append(est)

        return emitted


# ---------------------------------------------------------------------------
# 2. Artifact Safety Guard & Optional Headset Tilt Steering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactStatus:
    """Real-time signal quality verdict and optional headset tilt steering state."""

    signal_ok: bool
    reason: str
    category: str  # "ok" | "dropout" | "clipped" | "amplitude_artifact" | "motion_artifact"
    posterior_ptp_uv: float | None
    accel_mag_g: float | None
    gyro_mag_dps: float | None
    tilt_deg: float
    tilt_steer: float
    neutral_calibrated: bool
    mono_s: float
    raw_ptp_uv: float | None = None
    guard_mode: str = "dry_cap"


class ArtifactAndTiltGuard:
    """Dry-cap-aware posterior EEG (1–40 Hz AC bandpass + 60 Hz notch) + IMU guard & head tilt."""

    def __init__(
        self, *, fs_hz: float = FS_HZ, adc_range_uv: tuple[float, float] = DEFAULT_ADC_RANGE_UV,
        guard_mode: str = "dry_cap", channel_mode: str = "oz", ptp_limit_uv: float | None = None,
        motion_g_limit: float | None = None, gyro_dps_limit: float | None = None,
        holdoff_s: float = 0.25, ptp_window_s: float = 1.0, tilt_deadzone_deg: float = 6.0,
        tilt_full_deg: float = 24.0, tilt_ema_alpha: float = 0.25,
        posterior_indices: tuple[int, int, int] = POSTERIOR_INDICES,
    ) -> None:
        if fs_hz <= 0.0 or not math.isfinite(fs_hz):
            raise ValueError(f"fs_hz must be positive and finite, got {fs_hz}")
        lo, hi = float(adc_range_uv[0]), float(adc_range_uv[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"Invalid adc_range_uv: {adc_range_uv}")
        if guard_mode not in VALID_GUARD_MODES:
            raise ValueError(f"guard_mode must be one of {VALID_GUARD_MODES}, got {guard_mode!r}")
        if channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}")
        for name, lim in (("ptp_limit_uv", ptp_limit_uv), ("motion_g_limit", motion_g_limit), ("gyro_dps_limit", gyro_dps_limit)):
            if lim is not None and (not math.isfinite(lim) or lim <= 0.0):
                raise ValueError(f"{name} must be > 0, got {lim}")
        if not math.isfinite(holdoff_s) or holdoff_s < 0.0:
            raise ValueError(f"holdoff_s must be finite and >= 0, got {holdoff_s}")
        if not math.isfinite(ptp_window_s) or ptp_window_s <= 0.0:
            raise ValueError(f"ptp_window_s must be finite and > 0, got {ptp_window_s}")
        if not (math.isfinite(tilt_deadzone_deg) and math.isfinite(tilt_full_deg) and 0.0 <= tilt_deadzone_deg < tilt_full_deg <= 90.0):
            raise ValueError(f"Require 0 <= tilt_deadzone_deg < tilt_full_deg <= 90, got ({tilt_deadzone_deg}, {tilt_full_deg})")
        if not math.isfinite(tilt_ema_alpha) or not (0.0 < tilt_ema_alpha <= 1.0):
            raise ValueError(f"tilt_ema_alpha must be in (0, 1], got {tilt_ema_alpha}")
        if len(posterior_indices) != 3:
            raise ValueError(f"posterior_indices must have length 3, got {posterior_indices}")

        self._fs_hz, self._adc_range_uv = float(fs_hz), (lo, hi)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self._clip_lo, self._clip_hi = mid - 0.99 * half, mid + 0.99 * half
        self._guard_mode, self._channel_mode = guard_mode, channel_mode

        preset = GUARD_MODE_PRESETS[guard_mode]
        self._ptp_limit_uv = float(ptp_limit_uv) if ptp_limit_uv is not None else (float(preset["ptp_limit_uv"]) if preset["ptp_limit_uv"] is not None else None)
        self._motion_g_limit = float(motion_g_limit) if motion_g_limit is not None else (float(preset["motion_g_limit"]) if preset["motion_g_limit"] is not None else None)
        self._gyro_dps_limit = float(gyro_dps_limit) if gyro_dps_limit is not None else (float(preset["gyro_dps_limit"]) if preset["gyro_dps_limit"] is not None else None)
        self._holdoff_s, self._ptp_maxlen = float(holdoff_s), max(2, int(round(ptp_window_s * fs_hz)))
        self._tilt_deadzone_deg, self._tilt_full_deg, self._tilt_ema_alpha = float(tilt_deadzone_deg), float(tilt_full_deg), float(tilt_ema_alpha)
        self._post_idx: tuple[int, int, int] = tuple(int(i) for i in posterior_indices)

        nyq = 0.5 * self._fs_hz
        hi_hz = min(40.0, 0.90 * nyq)
        lo_hz = min(1.0, 0.25 * hi_hz)
        self._sos_bp: np.ndarray = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=self._fs_hz, output="sos")
        self._zi_bp_unit: np.ndarray = sosfilt_zi(self._sos_bp)
        if 62.0 < 0.98 * nyq:
            self._sos_n60: np.ndarray | None = butter(4, [58.0, 62.0], btype="bandstop", fs=self._fs_hz, output="sos")
            self._zi_n60_unit: np.ndarray | None = sosfilt_zi(self._sos_n60)
        else:
            self._sos_n60 = self._zi_n60_unit = None
        self.reset()

    def _clear_eeg_filter_buffers(self) -> None:
        self._ptp_buf.clear()
        self._ac_ptp_win.clear()
        self._ac_warmup_buf.clear()
        self._ac_zi_bp = self._ac_zi_n60 = None
        self._inactive_dirty = False
        self._last_finite_post = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        """Reset rolling artifact buffers, filter states, hold-off timers, and counter state."""
        self._ptp_buf: deque[tuple[float, float, float]] = deque(maxlen=self._ptp_maxlen)
        self._ac_ptp_win: _RollingWindowPtp = _RollingWindowPtp(self._ptp_maxlen, 3)
        self._ac_warmup_buf: list[tuple[float, float, float]] = []
        self._clear_eeg_filter_buffers()
        self._last_counter = self._last_bad_mono_s = self._latest_accel_unit = self._neutral_unit = None
        self._last_bad_category, self._last_bad_reason = "ok", ""
        self._tilt_deg = self._tilt_ema = 0.0
        self._last_sample_clean: np.ndarray = np.empty(0, dtype=bool)
        self._last_status: ArtifactStatus = ArtifactStatus(
            signal_ok=True, reason="", category="ok", posterior_ptp_uv=None,
            accel_mag_g=None, gyro_mag_dps=None, tilt_deg=0.0, tilt_steer=0.0,
            neutral_calibrated=False, mono_s=0.0, raw_ptp_uv=None, guard_mode=self._guard_mode,
        )

    @property
    def guard_mode(self) -> str: return self._guard_mode
    @property
    def channel_mode(self) -> str: return self._channel_mode
    @property
    def ptp_limit_uv(self) -> float | None: return self._ptp_limit_uv
    @property
    def motion_g_limit(self) -> float | None: return self._motion_g_limit
    @property
    def gyro_dps_limit(self) -> float | None: return self._gyro_dps_limit
    @property
    def neutral_calibrated(self) -> bool: return self._neutral_unit is not None
    @property
    def in_hold(self) -> bool: return self._last_bad_mono_s is not None
    @property
    def last_sample_clean(self) -> np.ndarray: return self._last_sample_clean
    @property
    def last_status(self) -> ArtifactStatus: return self._last_status

    def set_guard_mode(self, mode: str) -> None:
        """Switch live guard preset (``'dry_cap'``, ``'standard'``, or ``'dropout_only'``)."""
        if mode not in VALID_GUARD_MODES:
            raise ValueError(f"guard_mode must be one of {VALID_GUARD_MODES}, got {mode!r}")
        self._guard_mode = mode
        preset = GUARD_MODE_PRESETS[mode]
        self._ptp_limit_uv = float(preset["ptp_limit_uv"]) if preset["ptp_limit_uv"] is not None else None
        self._motion_g_limit = float(preset["motion_g_limit"]) if preset["motion_g_limit"] is not None else None
        self._gyro_dps_limit = float(preset["gyro_dps_limit"]) if preset["gyro_dps_limit"] is not None else None
        if mode == "dropout_only" and self._last_bad_category in ("amplitude_artifact", "motion_artifact"):
            self._last_bad_mono_s = None
            self._last_bad_category = "ok"
            self._last_bad_reason = ""
            self._last_status = replace(self._last_status, signal_ok=True, reason="", category="ok", guard_mode=mode)
        else:
            self._last_status = replace(self._last_status, guard_mode=mode)

    def set_channel_mode(self, mode: str) -> None:
        """Select which posterior channel(s) drive amplitude & clipping checks."""
        if mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {mode!r}")
        prev = self._channel_mode
        self._channel_mode = mode
        if prev != mode and mode == "posterior_mean" and self._inactive_dirty:
            self._clear_eeg_filter_buffers()

    def _filter_clean_run(self, post_block: np.ndarray, active_cols: tuple[int, ...]) -> list[float | None]:
        """Filter a contiguous clean ``(M, 3)`` run and return exact chronological AC ptp per sample."""
        m = int(post_block.shape[0])
        if m == 0:
            return []
        ptps: list[float | None] = [None] * m
        tail_offset = 0
        if self._ac_zi_bp is None:
            need = MIN_AC_FILTER_SAMPLES - len(self._ac_warmup_buf)
            if m < need:
                for r in range(m):
                    self._ac_warmup_buf.append((float(post_block[r, 0]), float(post_block[r, 1]), float(post_block[r, 2])))
                return ptps
            for r in range(need):
                self._ac_warmup_buf.append((float(post_block[r, 0]), float(post_block[r, 1]), float(post_block[r, 2])))
            init_blk = np.asarray(self._ac_warmup_buf, dtype=np.float64)
            self._ac_warmup_buf.clear()
            init_dc = np.mean(init_blk, axis=0)
            self._ac_zi_bp = self._zi_bp_unit[:, :, None] * init_dc[None, None, :]
            y_warm, self._ac_zi_bp = sosfilt(self._sos_bp, init_blk, axis=0, zi=self._ac_zi_bp)
            if self._sos_n60 is not None and self._zi_n60_unit is not None:
                self._ac_zi_n60 = np.zeros((self._zi_n60_unit.shape[0], 2, 3), dtype=np.float64)
                y_warm, self._ac_zi_n60 = sosfilt(self._sos_n60, y_warm, axis=0, zi=self._ac_zi_n60)
            for row in y_warm[-12:]:
                self._ac_ptp_win.append((float(row[0]), float(row[1]), float(row[2])))
            ptps[need - 1] = self._ac_ptp_win.ptp(active_cols)
            tail_offset = need
            if tail_offset >= m:
                return ptps

        block_to_filter = post_block[tail_offset:]
        y_ac, self._ac_zi_bp = sosfilt(self._sos_bp, block_to_filter, axis=0, zi=self._ac_zi_bp)
        if self._sos_n60 is not None and self._ac_zi_n60 is not None:
            y_ac, self._ac_zi_n60 = sosfilt(self._sos_n60, y_ac, axis=0, zi=self._ac_zi_n60)
        for k in range(int(y_ac.shape[0])):
            self._ac_ptp_win.append((float(y_ac[k, 0]), float(y_ac[k, 1]), float(y_ac[k, 2])))
            ptps[tail_offset + k] = self._ac_ptp_win.ptp(active_cols)
        return ptps

    def set_neutral_from_current(self) -> bool:
        if self._latest_accel_unit is None:
            return False
        self._neutral_unit = self._latest_accel_unit.copy()
        self._tilt_deg = self._tilt_ema = 0.0
        return True

    def clear_neutral(self) -> None:
        self._neutral_unit = None
        self._tilt_deg = self._tilt_ema = 0.0

    def _compute_tilt(self, accel_unit: np.ndarray) -> tuple[float, float]:
        if self._neutral_unit is None:
            self._tilt_deg = self._tilt_ema = 0.0
            return 0.0, 0.0
        n_vec = self._neutral_unit
        fwd = np.array([0.0, 0.0, 1.0] if abs(float(np.dot(n_vec, [0.0, 1.0, 0.0]))) > 0.95 else [0.0, 1.0, 0.0], dtype=np.float64)
        right_axis = np.cross(fwd, n_vec)
        r_norm = float(np.linalg.norm(right_axis))
        if r_norm < 1e-6:
            return 0.0, 0.0
        right_axis = right_axis / r_norm
        tilt_deg = math.degrees(math.atan2(float(np.dot(accel_unit, right_axis)), float(np.dot(accel_unit, n_vec))))
        self._tilt_deg = tilt_deg
        abs_deg = abs(tilt_deg)
        if abs_deg <= self._tilt_deadzone_deg:
            raw_steer = 0.0
        else:
            frac = min(1.0, (abs_deg - self._tilt_deadzone_deg) / (self._tilt_full_deg - self._tilt_deadzone_deg))
            raw_steer = math.copysign(frac, tilt_deg)
        if raw_steer != 0.0 or self._tilt_ema != 0.0:
            a = self._tilt_ema_alpha
            self._tilt_ema = (1.0 - a) * self._tilt_ema + a * raw_steer
            if raw_steer == 0.0 and abs(self._tilt_ema) < 1e-3:
                self._tilt_ema = 0.0
            self._tilt_ema = float(max(-1.0, min(1.0, self._tilt_ema)))
        return self._tilt_deg, self._tilt_ema

    def update(self, eeg_f32: np.ndarray, telemetry_f32: np.ndarray, mono_s: float) -> ArtifactStatus:
        """Evaluate signal quality and headset tilt chronologically across every sample (frame-size independent)."""
        eeg, tel = _coerce_eeg_and_telemetry(eeg_f32, telemetry_f32)
        n = int(eeg.shape[0])
        raw_t = float(mono_s)
        t_now = raw_t if math.isfinite(raw_t) else self._last_status.mono_s
        if n == 0:
            self._last_sample_clean = np.empty(0, dtype=bool)
            return self._last_status
        if self._last_bad_mono_s is not None and t_now < self._last_bad_mono_s:
            self._last_bad_mono_s = t_now

        i_po7, i_oz, i_po8 = self._post_idx
        post = eeg[:, [i_po7, i_oz, i_po8]]
        active_cols: tuple[int, ...] = (1,) if self._channel_mode == "oz" else (0, 1, 2)
        accel, gyro = tel[:, TELEMETRY_ACCEL_SLICE], tel[:, TELEMETRY_GYRO_SLICE]
        cnt, val = tel[:, TELEMETRY_COUNTER_IDX], tel[:, TELEMETRY_VALIDATION_IDX]
        dt_sample = 1.0 / self._fs_hz

        # Pass 1: classify per-sample dropout/clipping & prepare contiguous clean runs chronologically
        row_cat: list[str] = [""] * n
        row_reason: list[str] = [""] * n
        row_reset: list[bool] = [False] * n
        row_feed: list[bool] = [False] * n
        for r in range(n):
            v_r, c_r = float(val[r]), float(cnt[r])
            if not math.isfinite(v_r) or v_r != 1.0:
                row_cat[r] = "dropout"
                row_reason[r] = "Signal dropout (underrun frame)" if (math.isfinite(c_r) and c_r == 0.0) else "Signal dropout (validation != 1)"
                row_reset[r], self._last_counter = True, None
                continue
            if not math.isfinite(c_r) or c_r < 0.0:
                row_cat[r], row_reason[r] = "dropout", "Signal dropout (invalid counter)"
                row_reset[r], self._last_counter = True, None
                continue
            jumped = self._last_counter is not None and not _is_contiguous_counter(self._last_counter, c_r)
            if jumped:
                jump_d = _counter_delta(self._last_counter, c_r)
                jump_str = f"{int(round(jump_d)):+d}" if abs(jump_d) < 1e15 else f"{jump_d:+.3g}"
                row_cat[r], row_reason[r], row_reset[r] = "dropout", f"Signal dropout (counter jump {jump_str})", True
            self._last_counter = c_r
            act_r = post[r, active_cols]
            if not np.all(np.isfinite(act_r)):
                if not row_cat[r]:
                    row_cat[r], row_reason[r] = "dropout", "Signal dropout (non-finite posterior EEG)"
                row_reset[r] = True
                continue
            if bool(np.any((act_r < self._clip_lo) | (act_r > self._clip_hi))):
                if not row_cat[r]:
                    row_cat[r], row_reason[r] = "clipped", "Electrode clipping near ADC rail"
                row_reset[r] = True
                continue
            row_feed[r] = True

        # Pass 2: stream clean runs through causal 1–40 Hz + 60 Hz filter & exact rolling AC ptp
        row_ac_ptp: list[float | None] = [None] * n
        r = 0
        while r < n:
            if row_reset[r]:
                self._clear_eeg_filter_buffers()
            if not row_feed[r]:
                r += 1
                continue
            run_end = r + 1
            while run_end < n and row_feed[run_end] and not row_reset[run_end]:
                run_end += 1
            safe_run = np.array(post[r:run_end], dtype=np.float64, copy=True)
            for col_i in range(3):
                col_vals = safe_run[:, col_i]
                bad_col = ~np.isfinite(col_vals) | (col_vals < self._clip_lo) | (col_vals > self._clip_hi)
                if np.any(bad_col):
                    if col_i not in active_cols:
                        self._inactive_dirty = True
                    for k in range(safe_run.shape[0]):
                        v_kc = float(col_vals[k])
                        if math.isfinite(v_kc) and self._clip_lo <= v_kc <= self._clip_hi:
                            self._last_finite_post[col_i] = v_kc
                        else:
                            col_vals[k] = self._last_finite_post[col_i]
                else:
                    self._last_finite_post[col_i] = float(col_vals[-1])
            for k in range(safe_run.shape[0]):
                self._ptp_buf.append((float(safe_run[k, 0]), float(safe_run[k, 1]), float(safe_run[k, 2])))
            run_ptps = self._filter_clean_run(safe_run, active_cols)
            row_ac_ptp[r:run_end] = run_ptps
            r = run_end

        # Pass 3: chronological per-sample amplitude/motion & hold-off verdicts
        sample_clean = np.empty(n, dtype=bool)
        accel_mag_val: float | None = None
        gyro_mag_val: float | None = None
        signal_ok, out_cat, out_reason = True, "ok", ""
        for r in range(n):
            t_r = t_now - (n - 1 - r) * dt_sample
            bad_cat, bad_reason = row_cat[r] or "ok", row_reason[r]
            ac_r = row_ac_ptp[r]
            if bad_cat == "ok" and ac_r is not None and self._ptp_limit_uv is not None and ac_r > self._ptp_limit_uv:
                bad_cat = "amplitude_artifact"
                bad_reason = f"High-amplitude AC EEG artifact ({ac_r:.0f} µV > {self._ptp_limit_uv:.0f} µV)"

            a_r = accel[r]
            if np.all(np.isfinite(a_r)):
                a_mag = float(np.linalg.norm(a_r))
                accel_mag_val = a_mag
                if a_mag > 0.2:
                    self._latest_accel_unit = a_r / a_mag
                if bad_cat == "ok" and self._motion_g_limit is not None and abs(a_mag - 1.0) > self._motion_g_limit:
                    bad_cat = "motion_artifact"
                    bad_reason = f"Head motion jerk (|a|={a_mag:.2f} g, Δ={abs(a_mag - 1.0):.2f} g)"

            g_r = gyro[r]
            if np.all(np.isfinite(g_r)):
                g_mag = float(np.linalg.norm(g_r))
                gyro_mag_val = g_mag
                if bad_cat == "ok" and self._gyro_dps_limit is not None and g_mag > self._gyro_dps_limit:
                    bad_cat = "motion_artifact"
                    bad_reason = f"Fast head rotation ({g_mag:.0f} °/s > {self._gyro_dps_limit:.0f} °/s)"

            if bad_cat != "ok":
                self._last_bad_mono_s = t_r
                self._last_bad_category, self._last_bad_reason = bad_cat, bad_reason
                signal_ok, out_cat, out_reason = False, bad_cat, bad_reason
                sample_clean[r] = False
            elif self._last_bad_mono_s is None:
                signal_ok, out_cat, out_reason = True, "ok", ""
                sample_clean[r] = True
            elif (t_r - self._last_bad_mono_s) >= self._holdoff_s:
                self._last_bad_mono_s = None
                self._last_bad_category, self._last_bad_reason = "ok", ""
                signal_ok, out_cat, out_reason = True, "ok", ""
                sample_clean[r] = True
            else:
                signal_ok, out_cat = False, self._last_bad_category
                out_reason = f"Stabilizing after {self._last_bad_reason}"
                sample_clean[r] = False

        raw_ptp_uv: float | None = None
        if len(self._ptp_buf) >= 2:
            raw_mat = np.asarray(self._ptp_buf, dtype=np.float64)[:, active_cols]
            raw_centered = raw_mat - np.mean(raw_mat, axis=0, keepdims=True)
            raw_ptp_uv = float(np.max(np.max(raw_centered, axis=0) - np.min(raw_centered, axis=0)))
        ac_ptp_uv = self._ac_ptp_win.ptp(active_cols)
        tilt_deg, tilt_steer = (
            self._compute_tilt(self._latest_accel_unit) if self._latest_accel_unit is not None
            else (self._tilt_deg, self._tilt_ema)
        )
        sample_clean.setflags(write=False)
        self._last_sample_clean = sample_clean
        status = ArtifactStatus(
            signal_ok=signal_ok, reason=out_reason, category=out_cat,
            posterior_ptp_uv=ac_ptp_uv, accel_mag_g=accel_mag_val, gyro_mag_dps=gyro_mag_val,
            tilt_deg=float(tilt_deg), tilt_steer=float(tilt_steer),
            neutral_calibrated=self._neutral_unit is not None, mono_s=t_now,
            raw_ptp_uv=raw_ptp_uv, guard_mode=self._guard_mode,
        )
        self._last_status = status
        return status


# ---------------------------------------------------------------------------
# 3. Guided Personal Baseline Calibrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationResult:
    """Robust personal baseline & neurofeedback target derived from resting alpha."""

    channel_mode: str
    duration_s: float
    exclude_s: float
    n_estimates: int
    baseline_median_uv2: float
    baseline_iqr_uv2: float
    target_uv2: float
    po7_median_uv2: float
    oz_median_uv2: float
    po8_median_uv2: float
    used_fallback: bool
    started_mono_s: float
    finished_mono_s: float
    used_all_valid_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_mode": self.channel_mode, "duration_s": float(self.duration_s),
            "exclude_s": float(self.exclude_s), "n_estimates": int(self.n_estimates),
            "baseline_median_uv2": float(self.baseline_median_uv2),
            "baseline_iqr_uv2": float(self.baseline_iqr_uv2), "target_uv2": float(self.target_uv2),
            "po7_median_uv2": float(self.po7_median_uv2), "oz_median_uv2": float(self.oz_median_uv2),
            "po8_median_uv2": float(self.po8_median_uv2), "used_fallback": bool(self.used_fallback),
            "used_all_valid_fallback": bool(self.used_all_valid_fallback),
            "started_mono_s": float(self.started_mono_s), "finished_mono_s": float(self.finished_mono_s),
        }


class BaselineCalibrator:
    """Guided resting-alpha baseline calibrator with clean + all-valid dry-cap buckets."""

    def __init__(
        self, *, duration_s: float = CALIBRATION_DURATION_S,
        exclude_s: float = CALIBRATION_EXCLUDE_S, fallback_baseline_uv2: float = DEFAULT_BASELINE_UV2,
    ) -> None:
        if duration_s <= 0.0 or not math.isfinite(duration_s):
            raise ValueError(f"duration_s must be > 0, got {duration_s}")
        if not math.isfinite(exclude_s) or exclude_s < 0.0 or exclude_s >= duration_s:
            raise ValueError(f"exclude_s must satisfy 0 <= exclude_s < duration_s, got {exclude_s}")
        if not math.isfinite(fallback_baseline_uv2) or fallback_baseline_uv2 <= 0.0:
            raise ValueError(f"fallback_baseline_uv2 must be finite and > 0, got {fallback_baseline_uv2}")
        self._duration_s, self._exclude_s = float(duration_s), float(exclude_s)
        self._fallback_baseline_uv2: float = float(max(fallback_baseline_uv2, 1e-3))
        self._active, self._channel_mode, self._start_mono_s = False, "oz", 0.0
        self._clean_po7, self._clean_oz, self._clean_po8, self._clean_selected = [], [], [], []
        self._valid_po7, self._valid_oz, self._valid_po8, self._valid_selected = [], [], [], []
        self._last_result: CalibrationResult | None = None

    @property
    def active(self) -> bool: return self._active
    @property
    def channel_mode(self) -> str: return self._channel_mode
    @property
    def duration_s(self) -> float: return self._duration_s
    @property
    def exclude_s(self) -> float: return self._exclude_s
    @property
    def clean_count(self) -> int: return len(self._clean_selected)
    @property
    def valid_count(self) -> int: return len(self._valid_selected)
    @property
    def collected_count(self) -> int:
        return len(self._clean_selected) if len(self._clean_selected) >= 5 else len(self._valid_selected)
    @property
    def live_median_uv2(self) -> float | None:
        vals = self._clean_selected if len(self._clean_selected) >= 5 else self._valid_selected
        return float(np.median(vals)) if vals else None
    @property
    def last_result(self) -> CalibrationResult | None: return self._last_result

    def _clear_buckets(self) -> None:
        for b in (self._clean_po7, self._clean_oz, self._clean_po8, self._clean_selected,
                  self._valid_po7, self._valid_oz, self._valid_po8, self._valid_selected):
            b.clear()

    def start(self, start_mono_s: float, channel_mode: str = "oz") -> None:
        if not math.isfinite(float(start_mono_s)):
            raise ValueError(f"start_mono_s must be finite, got {start_mono_s}")
        if channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}")
        self._active, self._channel_mode, self._start_mono_s = True, channel_mode, float(start_mono_s)
        self._clear_buckets()

    def cancel(self) -> None:
        self._active = False
        self._clear_buckets()

    def _finalize(self, finish_mono_s: float) -> CalibrationResult:
        self._active = False
        used_all_valid_fallback = False
        if len(self._clean_selected) >= 5 or (0 < len(self._clean_selected) == len(self._valid_selected)):
            sel_vals, po7_vals, oz_vals, po8_vals = self._clean_selected, self._clean_po7, self._clean_oz, self._clean_po8
        elif len(self._valid_selected) > 0:
            sel_vals, po7_vals, oz_vals, po8_vals = self._valid_selected, self._valid_po7, self._valid_oz, self._valid_po8
            used_all_valid_fallback = True
        else:
            sel_vals, po7_vals, oz_vals, po8_vals = [], [], [], []
        n = len(sel_vals)
        if n > 0:
            arr = np.asarray(sel_vals, dtype=np.float64)
            med = float(np.median(arr))
            q25, q75 = np.percentile(arr, [25.0, 75.0])
            iqr, med_safe = float(max(0.0, q75 - q25)), max(med, 1e-6)
            target = float(med_safe + max(0.5 * iqr, 0.25 * med_safe))
            po7_med = float(np.median(po7_vals)) if po7_vals else math.nan
            oz_med = float(np.median(oz_vals)) if oz_vals else math.nan
            po8_med = float(np.median(po8_vals)) if po8_vals else math.nan
            used_fallback = False
        else:
            med_safe = self._fallback_baseline_uv2
            iqr = float(0.25 * med_safe)
            target = float(med_safe + max(0.5 * iqr, 0.25 * med_safe))
            po7_med = oz_med = po8_med = med_safe
            used_fallback = True
        res = CalibrationResult(
            channel_mode=self._channel_mode, duration_s=max(0.0, float(finish_mono_s) - self._start_mono_s),
            exclude_s=self._exclude_s, n_estimates=n, baseline_median_uv2=med_safe,
            baseline_iqr_uv2=iqr, target_uv2=target, po7_median_uv2=po7_med, oz_median_uv2=oz_med,
            po8_median_uv2=po8_med, used_fallback=used_fallback, started_mono_s=self._start_mono_s,
            finished_mono_s=float(finish_mono_s), used_all_valid_fallback=used_all_valid_fallback,
        )
        self._last_result = res
        return res

    def update(
        self, mono_s: float, new_estimates: Sequence[AlphaEstimate], signal_ok: bool,
        *, guard_category: str | None = None, finalize: bool = True,
    ) -> tuple[float, CalibrationResult | None]:
        if not self._active:
            return 0.0, None
        raw_t = float(mono_s)
        t_now = raw_t if math.isfinite(raw_t) else self._start_mono_s
        elapsed = max(0.0, t_now - self._start_mono_s)
        progress = min(1.0, elapsed / self._duration_s)
        accept_clean = bool(signal_ok)
        accept_valid = accept_clean or (guard_category is not None and str(guard_category) not in ("dropout", "clipped"))
        if accept_clean or accept_valid:
            cutoff_mono = self._start_mono_s + self._exclude_s
            end_mono = self._start_mono_s + self._duration_s + 1e-6
            for est in new_estimates:
                if not math.isfinite(est.window_end_mono_s) or est.window_end_mono_s < cutoff_mono or est.window_end_mono_s > end_mono:
                    continue
                if not est.is_window_clean_for_mode(self._channel_mode):
                    continue
                sel = est.oz_uv2 if self._channel_mode == "oz" else est.composite_uv2
                if math.isfinite(sel) and sel >= 0.0:
                    targets = []
                    if accept_clean:
                        targets.append((self._clean_po7, self._clean_oz, self._clean_po8, self._clean_selected))
                    if accept_valid:
                        targets.append((self._valid_po7, self._valid_oz, self._valid_po8, self._valid_selected))
                    for b_po7, b_oz, b_po8, b_sel in targets:
                        if math.isfinite(est.po7_uv2):
                            b_po7.append(float(est.po7_uv2))
                        if math.isfinite(est.oz_uv2):
                            b_oz.append(float(est.oz_uv2))
                        if math.isfinite(est.po8_uv2):
                            b_po8.append(float(est.po8_uv2))
                        b_sel.append(float(sel))
        if finalize and elapsed >= self._duration_s:
            return 1.0, self._finalize(t_now)
        return progress, None

    def finish_early(self, mono_s: float) -> CalibrationResult | None:
        """Complete calibration early using collected post-exclude estimates (or fallback)."""
        if not self._active:
            return None
        raw_t = float(mono_s)
        t_fin = raw_t if math.isfinite(raw_t) else self._start_mono_s
        return self._finalize(t_fin)


__all__ = [
    "ALPHA_FMAX_HZ", "ALPHA_FMIN_HZ", "AlphaEstimate", "ArtifactAndTiltGuard", "ArtifactStatus",
    "BandEstimate", "BaselineCalibrator", "CALIBRATION_DURATION_S", "CALIBRATION_EXCLUDE_S",
    "CalibrationResult", "DEFAULT_ADC_RANGE_UV", "DEFAULT_BASELINE_UV2", "FS_HZ",
    "GUARD_MODE_PRESETS", "HOP_SAMPLES", "MIN_AC_FILTER_SAMPLES", "MOTOR_CORTEX_INDICES",
    "MultiChannelBandTracker", "NodeQualityMetrics", "POSTERIOR_INDICES", "POSTERIOR_LABELS",
    "PosteriorAlphaTracker", "TELEMETRY_ACCEL_SLICE", "TELEMETRY_BATTERY_IDX",
    "TELEMETRY_COUNTER_IDX", "TELEMETRY_GYRO_SLICE", "TELEMETRY_VALIDATION_IDX", "UINT32_MOD",
    "UINT32_ROLLOVER_MARGIN", "UNICORN_CHANNEL_INDEX", "UNICORN_CHANNEL_NAMES",
    "VALID_CHANNEL_MODES", "VALID_GUARD_MODES", "WIN_SAMPLES", "alpha_power_uv2", "band_power_uv2",
    "compute_max_raw_ptp_uv_from_raw", "count_dropout_resets_from_raw",
    "evaluate_channel_quality", "resolve_channel_index",
]
