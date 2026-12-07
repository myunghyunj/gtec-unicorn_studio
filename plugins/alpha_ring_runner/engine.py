"""Pure-Python/NumPy concentric alpha ring calibration, boost physics, and 60 s trial clock.

Contains zero Qt (`PySide6`) imports so calibration math, concentric target-zone
classification, pulse/continuous boost mechanics, and `SIGNAL HOLD` fairness are
deterministically unit-testable in isolation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2] / "src", _HERE.parents[2]):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from eeg_nf_dsp import VALID_CHANNEL_MODES, AlphaEstimate, ArtifactStatus  # noqa: E402

# ---------------------------------------------------------------------------
# Authoritative Concentric Ring, Calibration & Runner Physics Constants
# ---------------------------------------------------------------------------

R_IN: float = 0.42
R_OUT: float = 0.78
R_MAX: float = 1.00

ANCHOR_LOW_RADIUS: float = 0.22
ANCHOR_HIGH_RADIUS: float = 0.88
_ANCHOR_SPAN_RADIUS: float = ANCHOR_HIGH_RADIUS - ANCHOR_LOW_RADIUS  # 0.66

DEFAULT_P_LOW_UV2: float = 4.0
DEFAULT_P_HIGH_UV2: float = 12.0
MIN_ANCHOR_RATIO: float = 1.35
FALLBACK_ANCHOR_RATIO: float = 2.20
QUICK_CAL_RATIO: float = 2.40
MIN_POWER_FLOOR_UV2: float = 1e-3

DUAL_STAGE_DURATION_S: float = 10.0
QUICK_CAL_DURATION_S: float = 10.0
CAL_SKIP_INITIAL_S: float = 1.5
MIN_STAGE_ESTIMATES: int = 3

WARMUP_DURATION_S: float = 15.0
TRIAL_DURATION_S: float = 60.0

BASE_SPEED_MPS: float = 2.5
BOOST_SPEED_MPS: float = 7.0

PULSE_TRIGGER_DWELL_S: float = 0.10
PULSE_DURATION_S: float = 1.40
PULSE_COOLDOWN_S: float = 0.60
PULSE_OVERSHOOT_CUTOFF_RADIUS: float = 0.84
PULSE_OVERSHOOT_CUTOFF_DWELL_S: float = 0.35

RADIUS_EMA_ALPHA: float = 0.40
_ZONE_BOUNDARY_EPS: float = 1e-12

VALID_BOOST_MODES: tuple[str, ...] = ("pulse", "continuous")
VALID_CAL_MODES: tuple[str, ...] = ("dual_20s", "quick_10s")
VALID_CONDITIONS: tuple[str, ...] = ("warmup", "without_aid", "with_aid")


def _safe_pos_power(value: float, fallback: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return fallback
    return max(MIN_POWER_FLOOR_UV2, float(value))


def sanitize_anchors(
    p_low_uv2: float,
    p_high_uv2: float,
) -> tuple[float, float, bool]:
    """Ensure `0 < p_low_uv2 < p_high_uv2` with at least `MIN_ANCHOR_RATIO` dynamic range."""
    low = _safe_pos_power(p_low_uv2, DEFAULT_P_LOW_UV2)
    high_raw = _safe_pos_power(p_high_uv2, low * FALLBACK_ANCHOR_RATIO)
    if high_raw < low * MIN_ANCHOR_RATIO:
        return low, low * FALLBACK_ANCHOR_RATIO, True
    return low, high_raw, False


def compute_normalized_radius(
    alpha_uv2: float,
    p_low_uv2: float,
    p_high_uv2: float,
) -> float:
    """Map live 8–12 Hz power (`µV²`) logarithmically onto concentric gauge radius `[0.0, 1.0]`.

    - `alpha_uv2 == p_low_uv2`  -> `r == 0.22` (inside inner circle `< R_IN = 0.42`)
    - Active modulation         -> `r in [0.42, 0.78]` (teal target ring)
    - `alpha_uv2 >= p_high_uv2` -> `r >= 0.88` (outer overshoot zone `> R_OUT = 0.78`)
    """
    if isinstance(alpha_uv2, bool) or not isinstance(alpha_uv2, (int, float)) or not math.isfinite(float(alpha_uv2)):
        return 0.0
    p = max(MIN_POWER_FLOOR_UV2, float(alpha_uv2))
    low, high, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
    denom = math.log10(high) - math.log10(low)
    if denom <= 1e-9:
        return ANCHOR_LOW_RADIUS
    s = (math.log10(p) - math.log10(low)) / denom
    r = ANCHOR_LOW_RADIUS + _ANCHOR_SPAN_RADIUS * s
    for boundary in (R_IN, R_OUT, ANCHOR_LOW_RADIUS, ANCHOR_HIGH_RADIUS):
        if abs(r - boundary) <= _ZONE_BOUNDARY_EPS:
            r = boundary
            break
    return max(0.0, min(R_MAX, r))


def ring_band_uv2(p_low_uv2: float, p_high_uv2: float) -> tuple[float, float]:
    """Return exact `(p_ring_in_uv2, p_ring_out_uv2)` boundaries corresponding to `[R_IN, R_OUT]`."""
    low, high, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
    ratio = high / low
    s_in = (R_IN - ANCHOR_LOW_RADIUS) / _ANCHOR_SPAN_RADIUS
    s_out = (R_OUT - ANCHOR_LOW_RADIUS) / _ANCHOR_SPAN_RADIUS
    return float(low * (ratio ** s_in)), float(low * (ratio ** s_out))


def classify_ring_zone(radius_norm: float) -> str:
    """Classify normalized radius `r in [0, 1]` into `'under' | 'in_ring' | 'overshoot'`."""
    if not isinstance(radius_norm, (int, float)) or isinstance(radius_norm, bool) or not math.isfinite(float(radius_norm)):
        return "under"
    r = float(radius_norm)
    if r < R_IN - _ZONE_BOUNDARY_EPS:
        return "under"
    if r <= R_OUT + _ZONE_BOUNDARY_EPS:
        return "in_ring"
    return "overshoot"


# ---------------------------------------------------------------------------
# Personal Dual-Anchor & Quick 10 s Baseline Calibrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RingCalibrationResult:
    """Immutable personal alpha ring calibration anchors for a participant."""

    channel_mode: str
    cal_mode: str
    p_low_uv2: float
    p_high_uv2: float
    ring_in_uv2: float
    ring_out_uv2: float
    n_low_estimates: int
    n_high_estimates: int
    used_fallback: bool = False
    used_dynamic_range_floor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_mode": self.channel_mode,
            "cal_mode": self.cal_mode,
            "p_low_uv2": round(float(self.p_low_uv2), 4),
            "p_high_uv2": round(float(self.p_high_uv2), 4),
            "ring_in_uv2": round(float(self.ring_in_uv2), 4),
            "ring_out_uv2": round(float(self.ring_out_uv2), 4),
            "n_low_estimates": int(self.n_low_estimates),
            "n_high_estimates": int(self.n_high_estimates),
            "used_fallback": bool(self.used_fallback),
            "used_dynamic_range_floor": bool(self.used_dynamic_range_floor),
        }


class DualAnchorCalibrator:
    """Two-stage (`10 s` Eyes-Open + `10 s` Eyes-Closed) or Quick `10 s` personal calibrator."""

    def __init__(self, *, stage_duration_s: Optional[float] = None) -> None:
        if stage_duration_s is not None:
            if (
                isinstance(stage_duration_s, bool)
                or float(stage_duration_s) <= 0.0
                or not math.isfinite(float(stage_duration_s))
            ):
                raise ValueError(f"stage_duration_s must be positive and finite, got {stage_duration_s}")
            self._custom_stage_duration_s: Optional[float] = float(stage_duration_s)
            self._stage_duration_s = float(stage_duration_s)
        else:
            self._custom_stage_duration_s = None
            self._stage_duration_s = float(DUAL_STAGE_DURATION_S)
        self._active: bool = False
        self._cal_mode: str = "dual_20s"
        self._channel_mode: str = "oz"
        self._stage: str = "idle"  # "idle" | "low_anchor" | "high_anchor"
        self._stage_elapsed_s: float = 0.0
        self._last_mono_s: Optional[float] = None
        self._low_values: list[float] = []
        self._high_values: list[float] = []
        self._skip_initial_s: float = min(CAL_SKIP_INITIAL_S, 0.25 * self._stage_duration_s)

    @property
    def active(self) -> bool:
        return self._active

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def cal_mode(self) -> str:
        return self._cal_mode

    @property
    def channel_mode(self) -> str:
        return self._channel_mode

    @property
    def stage_duration_s(self) -> float:
        return self._stage_duration_s

    @property
    def total_duration_s(self) -> float:
        return self._stage_duration_s * (2.0 if self._cal_mode == "dual_20s" else 1.0)

    @property
    def low_count(self) -> int:
        return len(self._low_values)

    @property
    def high_count(self) -> int:
        return len(self._high_values)

    @property
    def stage_remaining_s(self) -> float:
        if not self._active:
            return 0.0
        return max(0.0, self._stage_duration_s - self._stage_elapsed_s)

    @property
    def overall_progress(self) -> float:
        if not self._active:
            return 0.0
        if self._cal_mode == "quick_10s":
            return max(0.0, min(1.0, self._stage_elapsed_s / self._stage_duration_s))
        if self._stage == "low_anchor":
            return max(0.0, min(0.5, 0.5 * (self._stage_elapsed_s / self._stage_duration_s)))
        return max(0.5, min(1.0, 0.5 + 0.5 * (self._stage_elapsed_s / self._stage_duration_s)))

    def start(
        self,
        now_mono_s: float,
        *,
        channel_mode: str = "oz",
        cal_mode: str = "dual_20s",
    ) -> None:
        if channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}")
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"cal_mode must be one of {VALID_CAL_MODES}, got {cal_mode!r}")
        self._active = True
        self._channel_mode = channel_mode
        self._cal_mode = cal_mode
        if self._custom_stage_duration_s is not None:
            self._stage_duration_s = self._custom_stage_duration_s
        else:
            self._stage_duration_s = float(
                QUICK_CAL_DURATION_S if cal_mode == "quick_10s" else DUAL_STAGE_DURATION_S
            )
        self._skip_initial_s = min(CAL_SKIP_INITIAL_S, 0.25 * self._stage_duration_s)
        self._stage = "low_anchor"
        self._stage_elapsed_s = 0.0
        self._last_mono_s = float(now_mono_s)
        self._low_values.clear()
        self._high_values.clear()

    def cancel(self) -> None:
        self._active = False
        self._stage = "idle"
        self._stage_elapsed_s = 0.0
        self._last_mono_s = None
        self._low_values.clear()
        self._high_values.clear()

    def _extract_power(self, est: AlphaEstimate) -> Optional[float]:
        if not est.is_window_clean_for_mode(self._channel_mode):
            return None
        val = est.oz_uv2 if self._channel_mode == "oz" else est.composite_uv2
        if not math.isfinite(float(val)) or float(val) <= 0.0:
            return None
        return float(val)

    def update(
        self,
        now_mono_s: float,
        estimates: Sequence[AlphaEstimate],
        signal_ok: bool,
    ) -> tuple[float, Optional[RingCalibrationResult]]:
        """Advance clean-signal calibration clock and return `(progress_0_to_1, result_or_None)`."""
        if not self._active:
            return 0.0, None
        if (
            isinstance(now_mono_s, bool)
            or not isinstance(now_mono_s, (int, float))
            or not math.isfinite(float(now_mono_s))
        ):
            return self.overall_progress, None
        now = float(now_mono_s)
        dt = 0.0 if self._last_mono_s is None else max(0.0, min(0.5, now - self._last_mono_s))
        self._last_mono_s = now

        if signal_ok:
            self._stage_elapsed_s += dt
            if self._stage_elapsed_s >= self._skip_initial_s:
                target_bucket = self._low_values if self._stage == "low_anchor" else self._high_values
                for est in estimates:
                    val = self._extract_power(est)
                    if val is not None:
                        target_bucket.append(val)

        if self._stage_elapsed_s >= self._stage_duration_s - 1e-9:
            if self._cal_mode == "dual_20s" and self._stage == "low_anchor":
                self._stage = "high_anchor"
                self._stage_elapsed_s = 0.0
                return self.overall_progress, None
            return 1.0, self._finalize()

        return self.overall_progress, None

    def finish_early(self) -> RingCalibrationResult:
        """Complete calibration immediately using collected clean estimates (or safe fallback)."""
        return self._finalize()

    def _finalize(self) -> RingCalibrationResult:
        low_arr = np.asarray(self._low_values, dtype=np.float64)
        high_arr = np.asarray(self._high_values, dtype=np.float64)
        used_fb = False

        if len(low_arr) >= MIN_STAGE_ESTIMATES:
            p_low = float(np.median(low_arr))
        else:
            p_low = DEFAULT_P_LOW_UV2
            used_fb = True

        if self._cal_mode == "quick_10s":
            p_high_cand = p_low * QUICK_CAL_RATIO
            p_low_clean, p_high_clean, used_floor = sanitize_anchors(p_low, p_high_cand)
        else:
            if len(high_arr) >= MIN_STAGE_ESTIMATES:
                # 80th percentile captures sustained eyes-closed alpha without single-spike bias
                p_high_cand = float(np.percentile(high_arr, 80.0))
            else:
                p_high_cand = p_low * FALLBACK_ANCHOR_RATIO
                used_fb = True
            p_low_clean, p_high_clean, used_floor = sanitize_anchors(p_low, p_high_cand)

        r_in_uv2, r_out_uv2 = ring_band_uv2(p_low_clean, p_high_clean)
        res = RingCalibrationResult(
            channel_mode=self._channel_mode,
            cal_mode=self._cal_mode,
            p_low_uv2=p_low_clean,
            p_high_uv2=p_high_clean,
            ring_in_uv2=r_in_uv2,
            ring_out_uv2=r_out_uv2,
            n_low_estimates=int(len(low_arr)),
            n_high_estimates=int(len(high_arr)),
            used_fallback=used_fb,
            used_dynamic_range_floor=used_floor,
        )
        self._active = False
        self._stage = "idle"
        self._stage_elapsed_s = 0.0
        self._last_mono_s = None
        return res


# ---------------------------------------------------------------------------
# Runner Trial Summary & Physics Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialRunSummary:
    """Immutable 1-minute (or 15 s warmup) run metrics for participant comparison & export."""

    participant_id: str
    condition: str  # "without_aid" | "with_aid" | "warmup"
    duration_active_s: float
    distance_m: float
    in_zone_time_s: float
    in_zone_pct: float
    under_time_s: float
    under_pct: float
    overshoot_time_s: float
    overshoot_pct: float
    boost_time_s: float
    boost_pct: float
    boost_pulse_count: int
    boost_intervals: tuple[tuple[float, float], ...]
    mean_alpha_uv2: Optional[float]
    median_alpha_uv2: Optional[float]
    mean_radius_norm: Optional[float]
    hold_duration_s: float
    hold_count: int
    channel_mode: str
    boost_mode: str
    p_low_uv2: float
    p_high_uv2: float
    completed_utc_iso: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "participant_id": self.participant_id,
            "condition": self.condition,
            "duration_active_s": round(float(self.duration_active_s), 3),
            "distance_m": round(float(self.distance_m), 3),
            "in_zone_time_s": round(float(self.in_zone_time_s), 3),
            "in_zone_pct": round(float(self.in_zone_pct), 2),
            "under_time_s": round(float(self.under_time_s), 3),
            "under_pct": round(float(self.under_pct), 2),
            "overshoot_time_s": round(float(self.overshoot_time_s), 3),
            "overshoot_pct": round(float(self.overshoot_pct), 2),
            "boost_time_s": round(float(self.boost_time_s), 3),
            "boost_pct": round(float(self.boost_pct), 2),
            "boost_pulse_count": int(self.boost_pulse_count),
            "boost_intervals": [[round(float(a), 3), round(float(b), 3)] for a, b in self.boost_intervals],
            "mean_alpha_uv2": None if self.mean_alpha_uv2 is None else round(float(self.mean_alpha_uv2), 4),
            "median_alpha_uv2": None if self.median_alpha_uv2 is None else round(float(self.median_alpha_uv2), 4),
            "mean_radius_norm": None if self.mean_radius_norm is None else round(float(self.mean_radius_norm), 4),
            "hold_duration_s": round(float(self.hold_duration_s), 3),
            "hold_count": int(self.hold_count),
            "channel_mode": self.channel_mode,
            "boost_mode": self.boost_mode,
            "p_low_uv2": round(float(self.p_low_uv2), 4),
            "p_high_uv2": round(float(self.p_high_uv2), 4),
            "completed_utc_iso": self.completed_utc_iso,
        }


class AlphaRingRunnerEngine:
    """Deterministic concentric-ring alpha regulation runner engine (`0` Qt dependencies)."""

    def __init__(
        self,
        *,
        channel_mode: str = "oz",
        boost_mode: str = "pulse",
        p_low_uv2: float = DEFAULT_P_LOW_UV2,
        p_high_uv2: float = DEFAULT_P_HIGH_UV2,
    ) -> None:
        if channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}")
        if boost_mode not in VALID_BOOST_MODES:
            raise ValueError(f"boost_mode must be one of {VALID_BOOST_MODES}, got {boost_mode!r}")

        self._channel_mode: str = channel_mode
        self._boost_mode: str = boost_mode
        low, high, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
        self._p_low_uv2: float = low
        self._p_high_uv2: float = high
        self._calibration: Optional[RingCalibrationResult] = None
        self._mode_anchors: dict[str, tuple[float, float, Optional[RingCalibrationResult]]] = {
            "oz": (low, high, None),
            "posterior_mean": (low, high, None),
        }

        self._participant_id: str = "P1"
        self._phase: str = "idle"
        self._active_condition: Optional[str] = None
        self._target_duration_s: float = TRIAL_DURATION_S
        self._elapsed_active_s: float = 0.0
        self._distance_m: float = 0.0
        self._current_speed_mps: float = 0.0
        self._boost_active: bool = False

        self._signal_ok: bool = True
        self._pause_reason: str = ""
        self._hold_duration_s: float = 0.0
        self._hold_count: int = 0

        # Latest posterior readings & smoothed normalized radius
        self._latest_po7_uv2: Optional[float] = None
        self._latest_oz_uv2: Optional[float] = None
        self._latest_po8_uv2: Optional[float] = None
        self._latest_alpha_uv2: Optional[float] = None
        self._raw_radius_norm: float = ANCHOR_LOW_RADIUS
        self._live_radius_norm: float = ANCHOR_LOW_RADIUS
        self._has_alpha_reading: bool = False

        # Zone & boost timing accumulators
        self._in_zone_time_s: float = 0.0
        self._under_time_s: float = 0.0
        self._overshoot_time_s: float = 0.0
        self._boost_time_s: float = 0.0
        self._boost_pulse_count: int = 0
        self._boost_intervals: list[tuple[float, float]] = []
        self._open_boost_start_s: Optional[float] = None
        self._trial_alpha_samples: list[float] = []
        self._trial_radius_samples: list[float] = []

        # Discrete dash-pulse state machine
        self._in_ring_dwell_s: float = 0.0
        self._pulse_remaining_s: float = 0.0
        self._cooldown_remaining_s: float = 0.0
        self._overshoot_during_pulse_s: float = 0.0
        self._requires_reentry_below_rout: bool = False

        self._last_completed_trial: Optional[TrialRunSummary] = None

    # --- Properties ---

    @property
    def channel_mode(self) -> str:
        return self._channel_mode

    @property
    def boost_mode(self) -> str:
        return self._boost_mode

    @property
    def participant_id(self) -> str:
        return self._participant_id

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def active_condition(self) -> Optional[str]:
        return self._active_condition

    @property
    def trial_running(self) -> bool:
        return self._phase in VALID_CONDITIONS

    @property
    def aid_visible(self) -> bool:
        return self._active_condition != "without_aid"

    @property
    def p_low_uv2(self) -> float:
        return self._p_low_uv2

    @property
    def p_high_uv2(self) -> float:
        return self._p_high_uv2

    @property
    def ring_bounds_uv2(self) -> tuple[float, float]:
        return ring_band_uv2(self._p_low_uv2, self._p_high_uv2)

    @property
    def calibration(self) -> Optional[RingCalibrationResult]:
        return self._calibration

    @property
    def live_radius_norm(self) -> float:
        return self._live_radius_norm

    @property
    def current_zone(self) -> str:
        return classify_ring_zone(self._live_radius_norm)

    @property
    def boost_active(self) -> bool:
        return bool(self._boost_active and self._signal_ok)

    @property
    def current_speed_mps(self) -> float:
        return self._current_speed_mps

    @property
    def elapsed_active_s(self) -> float:
        return self._elapsed_active_s

    @property
    def remaining_active_s(self) -> float:
        if not self.trial_running:
            return 0.0
        return max(0.0, self._target_duration_s - self._elapsed_active_s)

    @property
    def target_duration_s(self) -> float:
        return self._target_duration_s

    @property
    def distance_m(self) -> float:
        return self._distance_m

    @property
    def boost_pulse_count(self) -> int:
        return self._boost_pulse_count

    @property
    def boost_intervals(self) -> tuple[tuple[float, float], ...]:
        intervals = list(self._boost_intervals)
        if self._open_boost_start_s is not None and self._elapsed_active_s > self._open_boost_start_s:
            intervals.append((self._open_boost_start_s, self._elapsed_active_s))
        return tuple(intervals)

    @property
    def signal_ok(self) -> bool:
        return self._signal_ok

    @property
    def pause_reason(self) -> str:
        return self._pause_reason

    @property
    def last_completed_trial(self) -> Optional[TrialRunSummary]:
        return self._last_completed_trial

    # --- Configuration & Calibration ---

    def set_participant_id(self, participant_id: str) -> None:
        cleaned = str(participant_id or "").strip()
        self._participant_id = cleaned if cleaned else "P1"

    def clear_live_readings(self) -> None:
        """Clear latest posterior readings, smoothed radius, and pending trigger dwell."""
        self._latest_po7_uv2 = None
        self._latest_oz_uv2 = None
        self._latest_po8_uv2 = None
        self._latest_alpha_uv2 = None
        self._raw_radius_norm = ANCHOR_LOW_RADIUS
        self._live_radius_norm = ANCHOR_LOW_RADIUS
        self._has_alpha_reading = False
        self._in_ring_dwell_s = 0.0
        if not self.trial_running:
            self._boost_active = False

    def set_channel_mode(self, mode: str) -> None:
        if mode not in VALID_CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {mode!r}")
        if mode == self._channel_mode:
            return
        self._channel_mode = mode
        low, high, cal = self._mode_anchors.get(mode, (DEFAULT_P_LOW_UV2, DEFAULT_P_HIGH_UV2, None))
        self._p_low_uv2, self._p_high_uv2, self._calibration = low, high, cal
        self.clear_live_readings()

    def set_boost_mode(self, mode: str) -> None:
        if mode not in VALID_BOOST_MODES:
            raise ValueError(f"boost_mode must be one of {VALID_BOOST_MODES}, got {mode!r}")
        if self.trial_running and self._open_boost_start_s is not None:
            self._close_open_boost_interval(self._elapsed_active_s)
        self._boost_mode = mode
        self._reset_pulse_mechanics()

    def set_anchors(self, p_low_uv2: float, p_high_uv2: float) -> None:
        low, high, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
        self._p_low_uv2, self._p_high_uv2 = low, high
        self._calibration = None
        self._mode_anchors[self._channel_mode] = (low, high, None)
        self.clear_live_readings()

    def set_calibration(self, result: RingCalibrationResult) -> None:
        low, high, _ = sanitize_anchors(result.p_low_uv2, result.p_high_uv2)
        self._channel_mode = result.channel_mode
        self._p_low_uv2, self._p_high_uv2 = low, high
        self._calibration = result
        self._mode_anchors[result.channel_mode] = (low, high, result)
        self.clear_live_readings()

    def reset_calibration_to_defaults(
        self,
        *,
        p_low_uv2: float = DEFAULT_P_LOW_UV2,
        p_high_uv2: float = DEFAULT_P_HIGH_UV2,
    ) -> None:
        """Reset anchors across all channel modes to clean defaults for an uncalibrated participant."""
        low, high, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
        self._p_low_uv2, self._p_high_uv2 = low, high
        self._calibration = None
        for mode_key in VALID_CHANNEL_MODES:
            self._mode_anchors[mode_key] = (low, high, None)
        self.clear_live_readings()

    def set_calibrating(self, active: bool) -> None:
        if active:
            if self.trial_running:
                self.abort_trial()
            self._phase = "calibrating"
            self._current_speed_mps = 0.0
            self._boost_active = False
        elif self._phase == "calibrating":
            self._phase = "idle"

    def _reset_pulse_mechanics(self) -> None:
        self._in_ring_dwell_s = 0.0
        self._pulse_remaining_s = 0.0
        self._cooldown_remaining_s = 0.0
        self._overshoot_during_pulse_s = 0.0
        self._requires_reentry_below_rout = False
        self._boost_active = False

    def _make_event(
        self,
        phase: str,
        *,
        condition: str,
        mono_s: Optional[float] = None,
        recorded_sample_index: Optional[int] = None,
        detail: str = "",
    ) -> dict[str, Any]:
        return {
            "phase": phase,
            "condition": condition,
            "mono_s": float(mono_s) if mono_s is not None and math.isfinite(float(mono_s)) else 0.0,
            "sample_index": int(recorded_sample_index) if recorded_sample_index is not None else None,
            "participant_id": self._participant_id,
            "detail": detail,
        }

    # --- Trial Lifecycle ---

    def start_trial(
        self,
        condition: str,
        *,
        participant_id: Optional[str] = None,
        duration_s: Optional[float] = None,
        mono_s: Optional[float] = None,
        recorded_sample_index: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if condition not in VALID_CONDITIONS:
            raise ValueError(f"condition must be one of {VALID_CONDITIONS}, got {condition!r}")
        if participant_id is not None:
            self.set_participant_id(participant_id)

        default_dur = WARMUP_DURATION_S if condition == "warmup" else TRIAL_DURATION_S
        eff_dur = float(duration_s) if duration_s is not None else default_dur
        if not math.isfinite(eff_dur) or eff_dur <= 0.0:
            raise ValueError(f"Trial duration_s must be positive and finite, got {duration_s}")

        self._phase = condition
        self._active_condition = condition
        self._target_duration_s = eff_dur
        self._elapsed_active_s = 0.0
        self._distance_m = 0.0
        self._current_speed_mps = BASE_SPEED_MPS if self._signal_ok else 0.0

        self._in_zone_time_s = 0.0
        self._under_time_s = 0.0
        self._overshoot_time_s = 0.0
        self._boost_time_s = 0.0
        self._boost_pulse_count = 0
        self._boost_intervals.clear()
        self._open_boost_start_s = None
        self._hold_duration_s = 0.0
        self._hold_count = 0 if self._signal_ok else 1
        self._trial_alpha_samples.clear()
        self._trial_radius_samples.clear()
        self._reset_pulse_mechanics()

        return [
            self._make_event(
                "TRIAL_START",
                condition=condition.upper(),
                mono_s=mono_s,
                recorded_sample_index=recorded_sample_index,
                detail=(
                    f"participant={self._participant_id} condition={condition} "
                    f"duration_s={eff_dur:.1f} boost_mode={self._boost_mode} "
                    f"aid_visible={self.aid_visible}"
                ),
            )
        ]

    def abort_trial(
        self,
        *,
        mono_s: Optional[float] = None,
        recorded_sample_index: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if not self.trial_running:
            self._phase = "idle"
            self._active_condition = None
            self._current_speed_mps = 0.0
            self._reset_pulse_mechanics()
            return []
        cond = self._active_condition or self._phase
        self._close_open_boost_interval(self._elapsed_active_s)
        self._phase = "idle"
        self._active_condition = None
        self._current_speed_mps = 0.0
        self._reset_pulse_mechanics()
        return [
            self._make_event(
                "TRIAL_ABORT",
                condition=cond.upper(),
                mono_s=mono_s,
                recorded_sample_index=recorded_sample_index,
                detail=f"elapsed_s={self._elapsed_active_s:.2f} distance_m={self._distance_m:.2f}",
            )
        ]

    # --- Signal Quality & Alpha Ingestion ---

    def apply_signal_status(
        self,
        status: ArtifactStatus,
        mono_s: Optional[float] = None,
        *,
        recorded_sample_index: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        ok = bool(status.signal_ok)
        prev_ok = self._signal_ok
        self._signal_ok = ok
        self._pause_reason = "" if ok else str(status.reason or status.category or "Signal hold")
        events: list[dict[str, Any]] = []
        if self.trial_running and ok != prev_ok:
            cond = (self._active_condition or self._phase).upper()
            if not ok:
                self._hold_count += 1
                self._current_speed_mps = 0.0
                events.append(
                    self._make_event(
                        "ARTIFACT_PAUSE",
                        condition=cond,
                        mono_s=mono_s,
                        recorded_sample_index=recorded_sample_index,
                        detail=f"category={status.category} reason={self._pause_reason}",
                    )
                )
            else:
                events.append(
                    self._make_event(
                        "ARTIFACT_RESUME",
                        condition=cond,
                        mono_s=mono_s,
                        recorded_sample_index=recorded_sample_index,
                        detail="signal_restored",
                    )
                )
        return events

    def apply_alpha_estimate(self, est: AlphaEstimate) -> Optional[float]:
        """Update posterior readings and smoothed concentric radius `r(t) in [0, 1]`."""
        if not self._signal_ok:
            return None
        if not est.is_window_clean_for_mode(self._channel_mode):
            return None

        self._latest_po7_uv2 = float(est.po7_uv2) if est.po7_valid and math.isfinite(est.po7_uv2) else None
        self._latest_oz_uv2 = float(est.oz_uv2) if est.oz_valid and math.isfinite(est.oz_uv2) else None
        self._latest_po8_uv2 = float(est.po8_uv2) if est.po8_valid and math.isfinite(est.po8_uv2) else None

        val = float(est.oz_uv2 if self._channel_mode == "oz" else est.composite_uv2)
        if not math.isfinite(val) or val < 0.0:
            return None

        self._latest_alpha_uv2 = val
        r_raw = compute_normalized_radius(val, self._p_low_uv2, self._p_high_uv2)
        self._raw_radius_norm = r_raw
        if not self._has_alpha_reading:
            self._live_radius_norm = r_raw
            self._has_alpha_reading = True
        else:
            self._live_radius_norm = (
                RADIUS_EMA_ALPHA * r_raw + (1.0 - RADIUS_EMA_ALPHA) * self._live_radius_norm
            )
        self._live_radius_norm = max(0.0, min(R_MAX, self._live_radius_norm))

        if self.trial_running and self._signal_ok:
            self._trial_alpha_samples.append(val)
            self._trial_radius_samples.append(self._live_radius_norm)
        return self._live_radius_norm

    def set_direct_radius_for_test(self, radius_norm: float) -> None:
        """Directly set normalized radius `r in [0, 1]` for deterministic boundary testing."""
        r = max(0.0, min(R_MAX, float(radius_norm)))
        self._raw_radius_norm = r
        self._live_radius_norm = r
        self._has_alpha_reading = True

    def _open_boost_interval(self, t_s: float) -> None:
        if self._open_boost_start_s is None:
            self._open_boost_start_s = float(t_s)

    def _close_open_boost_interval(self, t_s: float) -> None:
        if self._open_boost_start_s is not None:
            t0 = self._open_boost_start_s
            self._open_boost_start_s = None
            if float(t_s) > t0 + 1e-12:
                self._boost_intervals.append((t0, float(t_s)))

    # --- 60 Hz Physics & Clock Step ---

    def step(
        self,
        dt_s: float,
        *,
        mono_s: Optional[float] = None,
        recorded_sample_index: Optional[int] = None,
        max_step_s: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Advance runner physics and clean-signal trial clock by `dt_s` seconds."""
        if not isinstance(dt_s, (int, float)) or isinstance(dt_s, bool) or not math.isfinite(float(dt_s)):
            return []
        dt_clamped = max(0.0, min(float(max_step_s), float(dt_s)))
        if dt_clamped <= 0.0:
            return []

        if not self.trial_running:
            # Idle preview: show zone boost state without advancing clock or distance
            zone_idle = self.current_zone
            self._boost_active = bool(self._signal_ok and self._has_alpha_reading and zone_idle == "in_ring")
            self._current_speed_mps = 0.0
            return []

        if not self._signal_ok:
            self._hold_duration_s += dt_clamped
            self._current_speed_mps = 0.0
            return []

        rem = max(0.0, self._target_duration_s - self._elapsed_active_s)
        dt_eff = min(dt_clamped, rem)
        if dt_eff <= 0.0:
            return []

        events: list[dict[str, Any]] = []
        cond_upper = (self._active_condition or self._phase).upper()
        zone = self.current_zone if self._has_alpha_reading else "under"
        t_before = self._elapsed_active_s
        t_after = t_before + dt_eff

        if zone == "under":
            self._under_time_s += dt_eff
        elif zone == "in_ring":
            self._in_zone_time_s += dt_eff
        else:
            self._overshoot_time_s += dt_eff

        if self._boost_mode == "pulse":
            t_cur = t_before
            dt_rem = dt_eff
            while dt_rem > 1e-12:
                if self._pulse_remaining_s > 1e-12:
                    # Active dash pulse in flight — enforce exact sub-step overshoot cutoff
                    if self._has_alpha_reading and self._live_radius_norm >= PULSE_OVERSHOOT_CUTOFF_RADIUS:
                        time_to_cutoff = max(
                            0.0,
                            PULSE_OVERSHOOT_CUTOFF_DWELL_S - self._overshoot_during_pulse_s,
                        )
                        sub_dt = min(dt_rem, self._pulse_remaining_s, time_to_cutoff)
                        self._overshoot_during_pulse_s += sub_dt
                        self._pulse_remaining_s -= sub_dt
                        self._boost_time_s += sub_dt
                        self._distance_m += BOOST_SPEED_MPS * sub_dt
                        t_cur += sub_dt
                        dt_rem -= sub_dt

                        if self._overshoot_during_pulse_s >= PULSE_OVERSHOOT_CUTOFF_DWELL_S - 1e-12:
                            self._pulse_remaining_s = 0.0
                            self._cooldown_remaining_s = PULSE_COOLDOWN_S
                            self._overshoot_during_pulse_s = 0.0
                            self._requires_reentry_below_rout = True
                            self._boost_active = False
                            self._current_speed_mps = BASE_SPEED_MPS
                            self._close_open_boost_interval(t_cur)
                            events.append(
                                self._make_event(
                                    "BOOST_OVERSHOOT_CUTOFF",
                                    condition=cond_upper,
                                    mono_s=mono_s,
                                    recorded_sample_index=recorded_sample_index,
                                    detail=f"t_trial_s={t_cur:.2f} r={self._live_radius_norm:.3f}",
                                )
                            )
                        elif self._pulse_remaining_s <= 1e-12:
                            self._pulse_remaining_s = 0.0
                            self._overshoot_during_pulse_s = 0.0
                            self._cooldown_remaining_s = PULSE_COOLDOWN_S
                            self._boost_active = False
                            self._current_speed_mps = BASE_SPEED_MPS
                            self._close_open_boost_interval(t_cur)
                        else:
                            self._boost_active = True
                            self._current_speed_mps = BOOST_SPEED_MPS
                    else:
                        sub_dt = min(dt_rem, self._pulse_remaining_s)
                        self._overshoot_during_pulse_s = max(0.0, self._overshoot_during_pulse_s - sub_dt)
                        self._pulse_remaining_s -= sub_dt
                        self._boost_time_s += sub_dt
                        self._distance_m += BOOST_SPEED_MPS * sub_dt
                        t_cur += sub_dt
                        dt_rem -= sub_dt
                        if self._pulse_remaining_s <= 1e-12:
                            self._pulse_remaining_s = 0.0
                            self._overshoot_during_pulse_s = 0.0
                            self._cooldown_remaining_s = PULSE_COOLDOWN_S
                            self._boost_active = False
                            self._current_speed_mps = BASE_SPEED_MPS
                            self._close_open_boost_interval(t_cur)
                        else:
                            self._boost_active = True
                            self._current_speed_mps = BOOST_SPEED_MPS
                elif self._cooldown_remaining_s > 1e-12:
                    if self._has_alpha_reading and self._live_radius_norm <= R_OUT + _ZONE_BOUNDARY_EPS:
                        self._requires_reentry_below_rout = False
                    if zone != "in_ring":
                        self._in_ring_dwell_s = 0.0
                    sub_dt = min(dt_rem, self._cooldown_remaining_s)
                    self._cooldown_remaining_s -= sub_dt
                    if self._cooldown_remaining_s <= 1e-12:
                        self._cooldown_remaining_s = 0.0
                    self._distance_m += BASE_SPEED_MPS * sub_dt
                    self._boost_active = False
                    self._current_speed_mps = BASE_SPEED_MPS
                    t_cur += sub_dt
                    dt_rem -= sub_dt
                else:
                    if self._has_alpha_reading and self._live_radius_norm <= R_OUT + _ZONE_BOUNDARY_EPS:
                        self._requires_reentry_below_rout = False
                    if self._has_alpha_reading and zone == "in_ring" and not self._requires_reentry_below_rout:
                        needed_dwell = max(0.0, PULSE_TRIGGER_DWELL_S - self._in_ring_dwell_s)
                        sub_dt = min(dt_rem, needed_dwell)
                        self._in_ring_dwell_s += sub_dt
                        self._distance_m += BASE_SPEED_MPS * sub_dt
                        t_cur += sub_dt
                        dt_rem -= sub_dt
                        if self._in_ring_dwell_s >= PULSE_TRIGGER_DWELL_S - 1e-12:
                            if self._target_duration_s - t_cur > 1e-9:
                                self._in_ring_dwell_s = 0.0
                                self._overshoot_during_pulse_s = 0.0
                                self._pulse_remaining_s = PULSE_DURATION_S
                                self._boost_pulse_count += 1
                                self._boost_active = True
                                self._current_speed_mps = BOOST_SPEED_MPS
                                self._open_boost_interval(t_cur)
                                events.append(
                                    self._make_event(
                                        "BOOST_PULSE",
                                        condition=cond_upper,
                                        mono_s=mono_s,
                                        recorded_sample_index=recorded_sample_index,
                                        detail=(
                                            f"pulse={self._boost_pulse_count} t_trial_s={t_cur:.2f} "
                                            f"r={self._live_radius_norm:.3f}"
                                        ),
                                    )
                                )
                            else:
                                # Trial completes at this exact boundary; avoid 0-duration phantom pulse
                                self._distance_m += BASE_SPEED_MPS * dt_rem
                                t_cur += dt_rem
                                dt_rem = 0.0
                                self._boost_active = False
                                self._current_speed_mps = BASE_SPEED_MPS
                                break
                        else:
                            self._boost_active = False
                            self._current_speed_mps = BASE_SPEED_MPS
                    else:
                        if zone != "in_ring":
                            self._in_ring_dwell_s = 0.0
                        self._distance_m += BASE_SPEED_MPS * dt_rem
                        self._boost_active = False
                        self._current_speed_mps = BASE_SPEED_MPS
                        t_cur += dt_rem
                        dt_rem = 0.0
        else:
            # Continuous sweet-spot boost mode
            in_sweet_spot = bool(self._has_alpha_reading and zone == "in_ring")
            if in_sweet_spot and not self._boost_active and (self._target_duration_s - t_before > 1e-9):
                self._boost_active = True
                self._boost_pulse_count += 1
                self._open_boost_interval(t_before)
                events.append(
                    self._make_event(
                        "BOOST_PULSE",
                        condition=cond_upper,
                        mono_s=mono_s,
                        recorded_sample_index=recorded_sample_index,
                        detail=f"pulse={self._boost_pulse_count} t_trial_s={t_before:.2f} mode=continuous",
                    )
                )
            elif not in_sweet_spot and self._boost_active:
                self._boost_active = False
                self._close_open_boost_interval(t_before)

            if self._boost_active:
                self._boost_time_s += dt_eff
                self._current_speed_mps = BOOST_SPEED_MPS
                self._distance_m += BOOST_SPEED_MPS * dt_eff
            else:
                self._current_speed_mps = BASE_SPEED_MPS
                self._distance_m += BASE_SPEED_MPS * dt_eff

        self._elapsed_active_s = t_after

        if self._elapsed_active_s >= self._target_duration_s - 1e-9:
            self._elapsed_active_s = self._target_duration_s
            self._close_open_boost_interval(self._target_duration_s)
            summary = self._build_trial_summary()
            self._last_completed_trial = summary
            self._phase = "trial_complete"
            self._boost_active = False
            self._current_speed_mps = 0.0
            events.append(
                self._make_event(
                    "TRIAL_COMPLETE",
                    condition=cond_upper,
                    mono_s=mono_s,
                    recorded_sample_index=recorded_sample_index,
                    detail=(
                        f"participant={summary.participant_id} condition={summary.condition} "
                        f"distance_m={summary.distance_m:.2f} pulses={summary.boost_pulse_count} "
                        f"in_zone_pct={summary.in_zone_pct:.1f}"
                    ),
                )
            )
            self._active_condition = None

        return events

    def _build_trial_summary(self) -> TrialRunSummary:
        dur = max(1e-6, self._elapsed_active_s)
        alpha_arr = np.asarray(self._trial_alpha_samples, dtype=np.float64)
        rad_arr = np.asarray(self._trial_radius_samples, dtype=np.float64)
        mean_a = float(np.mean(alpha_arr)) if len(alpha_arr) else None
        med_a = float(np.median(alpha_arr)) if len(alpha_arr) else None
        mean_r = float(np.mean(rad_arr)) if len(rad_arr) else None
        return TrialRunSummary(
            participant_id=self._participant_id,
            condition=str(self._active_condition or "without_aid"),
            duration_active_s=float(self._elapsed_active_s),
            distance_m=float(self._distance_m),
            in_zone_time_s=float(self._in_zone_time_s),
            in_zone_pct=100.0 * self._in_zone_time_s / dur,
            under_time_s=float(self._under_time_s),
            under_pct=100.0 * self._under_time_s / dur,
            overshoot_time_s=float(self._overshoot_time_s),
            overshoot_pct=100.0 * self._overshoot_time_s / dur,
            boost_time_s=float(self._boost_time_s),
            boost_pct=100.0 * self._boost_time_s / dur,
            boost_pulse_count=int(self._boost_pulse_count),
            boost_intervals=tuple(self._boost_intervals),
            mean_alpha_uv2=mean_a,
            median_alpha_uv2=med_a,
            mean_radius_norm=mean_r,
            hold_duration_s=float(self._hold_duration_s),
            hold_count=int(self._hold_count),
            channel_mode=self._channel_mode,
            boost_mode=self._boost_mode,
            p_low_uv2=float(self._p_low_uv2),
            p_high_uv2=float(self._p_high_uv2),
            completed_utc_iso=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def snapshot(self) -> dict[str, Any]:
        """Return a pure-Python UI/telemetry snapshot dictionary."""
        r_in_uv2, r_out_uv2 = self.ring_bounds_uv2
        return {
            "participant_id": self._participant_id,
            "phase": self._phase,
            "active_condition": self._active_condition,
            "aid_visible": self.aid_visible,
            "channel_mode": self._channel_mode,
            "boost_mode": self._boost_mode,
            "p_low_uv2": self._p_low_uv2,
            "p_high_uv2": self._p_high_uv2,
            "ring_in_uv2": r_in_uv2,
            "ring_out_uv2": r_out_uv2,
            "po7_uv2": self._latest_po7_uv2,
            "oz_uv2": self._latest_oz_uv2,
            "po8_uv2": self._latest_po8_uv2,
            "alpha_uv2": self._latest_alpha_uv2,
            "raw_radius_norm": self._raw_radius_norm,
            "live_radius_norm": self._live_radius_norm,
            "zone": self.current_zone if self._has_alpha_reading else "under",
            "boost_active": self.boost_active,
            "pulse_remaining_s": self._pulse_remaining_s,
            "cooldown_remaining_s": self._cooldown_remaining_s,
            "speed_mps": self._current_speed_mps,
            "distance_m": self._distance_m,
            "elapsed_active_s": self._elapsed_active_s,
            "remaining_active_s": self.remaining_active_s,
            "target_duration_s": self._target_duration_s,
            "boost_pulse_count": self._boost_pulse_count,
            "boost_intervals": self.boost_intervals,
            "in_zone_pct": (
                100.0 * self._in_zone_time_s / self._elapsed_active_s
                if self._elapsed_active_s > 1e-6
                else 0.0
            ),
            "signal_ok": self._signal_ok,
            "pause_reason": self._pause_reason,
            "hold_duration_s": self._hold_duration_s,
            "hold_count": self._hold_count,
        }


__all__ = [
    "ANCHOR_HIGH_RADIUS",
    "ANCHOR_LOW_RADIUS",
    "AlphaRingRunnerEngine",
    "BASE_SPEED_MPS",
    "BOOST_SPEED_MPS",
    "CAL_SKIP_INITIAL_S",
    "DEFAULT_P_HIGH_UV2",
    "DEFAULT_P_LOW_UV2",
    "DUAL_STAGE_DURATION_S",
    "DualAnchorCalibrator",
    "FALLBACK_ANCHOR_RATIO",
    "MIN_ANCHOR_RATIO",
    "MIN_POWER_FLOOR_UV2",
    "MIN_STAGE_ESTIMATES",
    "PULSE_COOLDOWN_S",
    "PULSE_DURATION_S",
    "PULSE_OVERSHOOT_CUTOFF_DWELL_S",
    "PULSE_OVERSHOOT_CUTOFF_RADIUS",
    "PULSE_TRIGGER_DWELL_S",
    "QUICK_CAL_DURATION_S",
    "QUICK_CAL_RATIO",
    "RADIUS_EMA_ALPHA",
    "R_IN",
    "R_MAX",
    "R_OUT",
    "RingCalibrationResult",
    "TRIAL_DURATION_S",
    "TrialRunSummary",
    "VALID_BOOST_MODES",
    "VALID_CAL_MODES",
    "VALID_CONDITIONS",
    "WARMUP_DURATION_S",
    "classify_ring_zone",
    "compute_normalized_radius",
    "ring_band_uv2",
    "sanitize_anchors",
]
