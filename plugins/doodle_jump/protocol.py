"""Concentric 8–12 Hz alpha target ring (`동심원`) geometry and chronological unlimited
`Without Aid` / `With Aid` run recording store for Doodle Jump Neurofeedback.

Pure Python + NumPy (`0` Qt / PySide6 imports) with atomic CSV/JSON export, CSV
formula-injection sanitization, and strict RFC-8259 `.gteg` manifest serialization.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import datetime as dt
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Optional

import numpy as np

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2] / "src", _HERE.parents[2]):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from eeg_nf_dsp import DEFAULT_BASELINE_UV2  # noqa: E402
from gteg_format import sanitize_for_json  # noqa: E402

# ---------------------------------------------------------------------------
# Concentric Alpha Target Ring (`동심원`) Constants & Pure Mapping Functions
# ---------------------------------------------------------------------------

R_IN: float = 0.42
R_OUT: float = 0.78
R_MAX: float = 1.00

ANCHOR_LOW_RADIUS: float = 0.22
ANCHOR_HIGH_RADIUS: float = 0.88
_ANCHOR_SPAN_RADIUS: float = ANCHOR_HIGH_RADIUS - ANCHOR_LOW_RADIUS  # 0.66

MIN_ANCHOR_RATIO: float = 1.35
FALLBACK_ANCHOR_RATIO: float = 2.40
MIN_POWER_FLOOR_UV2: float = 1e-3
_ZONE_BOUNDARY_EPS: float = 1e-12

TRIAL_DURATION_S: float = 60.0

VALID_TRIAL_CONDITIONS: tuple[str, str] = ("without_aid", "with_aid")
CONDITION_BUTTON_LABELS: dict[str, str] = {
    "without_aid": "Without Aid",
    "with_aid": "With Aid",
}

_CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def _utc_now_iso_ms() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def button_label_for_condition(condition: str) -> str:
    """Return the canonical button label (`'Without Aid'` or `'With Aid'`) for ``condition``."""
    norm = str(condition or "").strip().lower()
    if norm not in CONDITION_BUTTON_LABELS:
        raise ValueError(
            f"condition must be one of {VALID_TRIAL_CONDITIONS}, got {condition!r}"
        )
    return CONDITION_BUTTON_LABELS[norm]


def _safe_pos_power(value: float, fallback: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        return fallback
    return max(MIN_POWER_FLOOR_UV2, float(value))


def sanitize_anchors(
    p_low_uv2: float,
    p_high_uv2: float,
) -> tuple[float, float, bool]:
    """Ensure `0 < p_low_uv2 < p_high_uv2` with at least `MIN_ANCHOR_RATIO` dynamic range."""
    low = _safe_pos_power(p_low_uv2, DEFAULT_BASELINE_UV2 * 0.72)
    high_raw = _safe_pos_power(p_high_uv2, low * FALLBACK_ANCHOR_RATIO)
    if high_raw < low * MIN_ANCHOR_RATIO:
        return low, low * FALLBACK_ANCHOR_RATIO, True
    return low, high_raw, False


def anchors_from_baseline_and_sensitivity(
    baseline_uv2: float,
    ratio_low: float = 0.85,
    ratio_span: float = 0.70,
) -> tuple[float, float]:
    """Derive concentric gauge anchors `(p_low_uv2, p_high_uv2)` from personal baseline & preset.

    Places resting `1.00 * baseline_uv2` inside the inner circle (`r < R_IN = 0.42`) while mapping
    active alpha elevation `[ratio_low + 0.40 * ratio_span, ratio_low + 2.35 * ratio_span] * baseline_uv2`
    cleanly onto the dark-teal concentric target annulus `[R_IN = 0.42, R_OUT = 0.78]`.
    """
    base = _safe_pos_power(baseline_uv2, DEFAULT_BASELINE_UV2)
    r_lo = float(ratio_low) if math.isfinite(float(ratio_low)) and float(ratio_low) > 0.0 else 0.85
    r_sp = float(ratio_span) if math.isfinite(float(ratio_span)) and float(ratio_span) > 0.05 else 0.70

    ring_in = max(MIN_POWER_FLOOR_UV2 * 2.0, base * max(1.05, r_lo + 0.40 * r_sp))
    ring_out = max(ring_in * 1.35, base * (r_lo + 2.35 * r_sp))

    s_in = (R_IN - ANCHOR_LOW_RADIUS) / _ANCHOR_SPAN_RADIUS
    s_out = (R_OUT - ANCHOR_LOW_RADIUS) / _ANCHOR_SPAN_RADIUS
    log_ratio = (math.log(ring_out) - math.log(ring_in)) / max(1e-9, s_out - s_in)
    p_low = math.exp(math.log(ring_in) - s_in * log_ratio)
    p_high = p_low * math.exp(log_ratio)
    low_clean, high_clean, _ = sanitize_anchors(p_low, p_high)
    return low_clean, high_clean


def ring_band_uv2(p_low_uv2: float, p_high_uv2: float) -> tuple[float, float]:
    """Return exact `(ring_in_uv2, ring_out_uv2)` boundaries corresponding to `[R_IN, R_OUT]`."""
    low, high, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
    ratio = high / low
    s_in = (R_IN - ANCHOR_LOW_RADIUS) / _ANCHOR_SPAN_RADIUS
    s_out = (R_OUT - ANCHOR_LOW_RADIUS) / _ANCHOR_SPAN_RADIUS
    return float(low * (ratio ** s_in)), float(low * (ratio ** s_out))


def compute_normalized_radius(
    alpha_uv2: float,
    p_low_uv2: float,
    p_high_uv2: float,
) -> float:
    """Map live 8–12 Hz power (`µV²`) logarithmically onto concentric gauge radius `[0.0, 1.0]`."""
    if (
        isinstance(alpha_uv2, bool)
        or not isinstance(alpha_uv2, (int, float))
        or not math.isfinite(float(alpha_uv2))
    ):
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


def classify_ring_zone(radius_norm: float) -> str:
    """Classify normalized radius `r in [0, 1]` into `'under' | 'in_ring' | 'overshoot'`."""
    if (
        isinstance(radius_norm, bool)
        or not isinstance(radius_norm, (int, float))
        or not math.isfinite(float(radius_norm))
    ):
        return "under"
    r = float(radius_norm)
    if r < R_IN - _ZONE_BOUNDARY_EPS:
        return "under"
    if r <= R_OUT + _ZONE_BOUNDARY_EPS:
        return "in_ring"
    return "overshoot"


def compute_ring_target_boost(radius_norm: float) -> float:
    """Bounded target-ring boost curve for `Without Aid` / `With Aid` concentric ring trials.

    - `r < R_IN` (`under`): `0.0` below `0.28`, gentle pre-entry ramp up to `0.20` just below `R_IN`.
    - `R_IN <= r <= R_OUT` (`in_ring`): `1.0` full jump boost inside the dark-teal target annulus!
    - `r > R_OUT` (`overshoot`): decays sharply to `0.0` by `r >= ANCHOR_HIGH_RADIUS` (`0.88`),
      requiring active alpha intensity regulation rather than uncontrolled eye-closure saturation.
    """
    zone = classify_ring_zone(radius_norm)
    r = max(0.0, min(R_MAX, float(radius_norm) if math.isfinite(float(radius_norm)) else 0.0))
    if zone == "in_ring":
        return 1.0
    if zone == "under":
        if r <= 0.28:
            return 0.0
        return 0.20 * ((r - 0.28) / max(1e-6, R_IN - 0.28))
    # overshoot (r > R_OUT)
    decay_span = max(1e-6, ANCHOR_HIGH_RADIUS - R_OUT)  # 0.10
    return max(0.0, 1.0 - ((r - R_OUT) / decay_span))


# ---------------------------------------------------------------------------
# Chronological Unlimited Button-Press & Run Recording Store
# ---------------------------------------------------------------------------


def _safe_csv_text(text: str) -> str:
    s = str(text)
    if s.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + s
    return s


def _atomic_write_utf8(target: Path, content: str) -> Path:
    dest = Path(target).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _mean_and_sd(values: list[float]) -> tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return mean_val, sd_val


@dataclass
class ButtonPressEvent:
    """Chronological record of a user pressing `Without Aid` or `With Aid`."""

    press_index: int
    participant_id: str
    condition: str            # "without_aid" | "with_aid"
    button_label: str         # "Without Aid" | "With Aid"
    condition_attempt: int    # 1-based attempt count for (participant_id, condition)
    pressed_utc_iso: str
    pressed_mono_s: float
    outcome: str = "in_progress"  # "in_progress" | "completed" | "aborted"
    completed_run_index: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "press_index": int(self.press_index),
            "participant_id": self.participant_id,
            "condition": self.condition,
            "button_label": self.button_label,
            "condition_attempt": int(self.condition_attempt),
            "pressed_utc_iso": self.pressed_utc_iso,
            "pressed_mono_s": round(float(self.pressed_mono_s), 6),
            "outcome": self.outcome,
            "completed_run_index": (
                int(self.completed_run_index)
                if self.completed_run_index is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ButtonPressEvent:
        cond = str(raw.get("condition") or "without_aid").strip().lower()
        if cond not in CONDITION_BUTTON_LABELS:
            cond = "without_aid"
        comp_idx = raw.get("completed_run_index")
        return cls(
            press_index=max(1, int(raw.get("press_index") or 1)),
            participant_id=str(raw.get("participant_id") or "P1"),
            condition=cond,
            button_label=str(raw.get("button_label") or CONDITION_BUTTON_LABELS[cond]),
            condition_attempt=max(1, int(raw.get("condition_attempt") or 1)),
            pressed_utc_iso=str(raw.get("pressed_utc_iso") or ""),
            pressed_mono_s=float(raw.get("pressed_mono_s") or 0.0),
            outcome=str(raw.get("outcome") or "completed"),
            completed_run_index=(
                int(comp_idx)
                if isinstance(comp_idx, (int, float)) and not isinstance(comp_idx, bool)
                else None
            ),
        )


@dataclass(frozen=True)
class DoodleRunRecord:
    """Immutable chronological run entry recorded whenever `Without Aid` or `With Aid` completes."""

    run_index: int               # 1-based global chronological order across the session
    press_index: int             # 1-based button-press order
    participant_id: str
    participant_run_index: int   # 1-based chronological order for this participant
    condition: str               # "without_aid" | "with_aid"
    button_label: str            # "Without Aid" | "With Aid"
    condition_attempt: int       # 1-based attempt number for this participant + button
    aid_visible: bool
    started_utc_iso: str
    completed_utc_iso: str
    started_mono_s: float
    completed_mono_s: float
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
    jump_count: int
    mean_alpha_uv2: Optional[float]
    median_alpha_uv2: Optional[float]
    mean_radius_norm: Optional[float]
    hold_duration_s: float
    hold_count: int
    channel_mode: str
    p_low_uv2: float
    ring_in_uv2: float
    ring_out_uv2: float
    p_high_uv2: float

    @property
    def display_tag(self) -> str:
        """Concise human-readable label with attempt number, e.g. `'Without Aid #2'`."""
        return f"{self.button_label} #{self.condition_attempt}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_index": int(self.run_index),
            "press_index": int(self.press_index),
            "participant_id": self.participant_id,
            "participant_run_index": int(self.participant_run_index),
            "condition": self.condition,
            "button_label": self.button_label,
            "condition_attempt": int(self.condition_attempt),
            "display_tag": self.display_tag,
            "aid_visible": bool(self.aid_visible),
            "started_utc_iso": self.started_utc_iso,
            "completed_utc_iso": self.completed_utc_iso,
            "started_mono_s": round(float(self.started_mono_s), 6),
            "completed_mono_s": round(float(self.completed_mono_s), 6),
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
            "boost_intervals": [
                [round(float(a), 3), round(float(b), 3)] for a, b in self.boost_intervals
            ],
            "jump_count": int(self.jump_count),
            "mean_alpha_uv2": (
                None
                if self.mean_alpha_uv2 is None or not math.isfinite(float(self.mean_alpha_uv2))
                else round(float(self.mean_alpha_uv2), 4)
            ),
            "median_alpha_uv2": (
                None
                if self.median_alpha_uv2 is None or not math.isfinite(float(self.median_alpha_uv2))
                else round(float(self.median_alpha_uv2), 4)
            ),
            "mean_radius_norm": (
                None
                if self.mean_radius_norm is None or not math.isfinite(float(self.mean_radius_norm))
                else round(float(self.mean_radius_norm), 4)
            ),
            "hold_duration_s": round(float(self.hold_duration_s), 3),
            "hold_count": int(self.hold_count),
            "channel_mode": self.channel_mode,
            "p_low_uv2": round(float(self.p_low_uv2), 4),
            "ring_in_uv2": round(float(self.ring_in_uv2), 4),
            "ring_out_uv2": round(float(self.ring_out_uv2), 4),
            "p_high_uv2": round(float(self.p_high_uv2), 4),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, default_run_index: int = 1) -> DoodleRunRecord:
        cond = str(raw.get("condition") or "without_aid").strip().lower()
        if cond not in CONDITION_BUTTON_LABELS:
            cond = "without_aid"
        raw_iv = raw.get("boost_intervals") or ()
        intervals: list[tuple[float, float]] = []
        if isinstance(raw_iv, (list, tuple)):
            for pair in raw_iv:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    a, b = float(pair[0]), float(pair[1])
                    if math.isfinite(a) and math.isfinite(b) and b >= a:
                        intervals.append((a, b))

        def _opt_f(key: str) -> Optional[float]:
            val = raw.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return float(val)
            return None

        low_c, high_c, _ = sanitize_anchors(
            float(raw.get("p_low_uv2") or DEFAULT_BASELINE_UV2 * 0.72),
            float(raw.get("p_high_uv2") or DEFAULT_BASELINE_UV2 * 3.0),
        )
        r_in_default, r_out_default = ring_band_uv2(low_c, high_c)
        run_idx = max(1, int(raw.get("run_index") or default_run_index))
        return cls(
            run_index=run_idx,
            press_index=max(1, int(raw.get("press_index") or run_idx)),
            participant_id=ChronologicalRunStore.normalize_participant_id(str(raw.get("participant_id") or "P1")),
            participant_run_index=max(1, int(raw.get("participant_run_index") or 1)),
            condition=cond,
            button_label=str(raw.get("button_label") or CONDITION_BUTTON_LABELS[cond]),
            condition_attempt=max(1, int(raw.get("condition_attempt") or 1)),
            aid_visible=bool(raw.get("aid_visible", cond != "without_aid")),
            started_utc_iso=str(raw.get("started_utc_iso") or ""),
            completed_utc_iso=str(raw.get("completed_utc_iso") or ""),
            started_mono_s=float(raw.get("started_mono_s") or 0.0),
            completed_mono_s=float(raw.get("completed_mono_s") or 0.0),
            duration_active_s=max(0.0, float(raw.get("duration_active_s") or TRIAL_DURATION_S)),
            distance_m=max(0.0, float(raw.get("distance_m") or 0.0)),
            in_zone_time_s=max(0.0, float(raw.get("in_zone_time_s") or 0.0)),
            in_zone_pct=max(0.0, min(100.0, float(raw.get("in_zone_pct") or 0.0))),
            under_time_s=max(0.0, float(raw.get("under_time_s") or 0.0)),
            under_pct=max(0.0, min(100.0, float(raw.get("under_pct") or 0.0))),
            overshoot_time_s=max(0.0, float(raw.get("overshoot_time_s") or 0.0)),
            overshoot_pct=max(0.0, min(100.0, float(raw.get("overshoot_pct") or 0.0))),
            boost_time_s=max(0.0, float(raw.get("boost_time_s") or 0.0)),
            boost_pct=max(0.0, min(100.0, float(raw.get("boost_pct") or 0.0))),
            boost_pulse_count=max(0, int(raw.get("boost_pulse_count") or 0)),
            boost_intervals=tuple(intervals),
            jump_count=max(0, int(raw.get("jump_count") or 0)),
            mean_alpha_uv2=_opt_f("mean_alpha_uv2"),
            median_alpha_uv2=_opt_f("median_alpha_uv2"),
            mean_radius_norm=_opt_f("mean_radius_norm"),
            hold_duration_s=max(0.0, float(raw.get("hold_duration_s") or 0.0)),
            hold_count=max(0, int(raw.get("hold_count") or 0)),
            channel_mode=str(raw.get("channel_mode") or "oz"),
            p_low_uv2=low_c,
            ring_in_uv2=float(raw.get("ring_in_uv2") or r_in_default),
            ring_out_uv2=float(raw.get("ring_out_uv2") or r_out_default),
            p_high_uv2=high_c,
        )


@dataclass(frozen=True)
class ParticipantProtocolSummary:
    """Aggregate summary across all recorded runs for a single participant."""

    participant_id: str
    n_runs: int
    n_without_aid: int
    n_with_aid: int
    mean_without_aid_m: Optional[float]
    mean_with_aid_m: Optional[float]
    delta_mean_m: Optional[float]
    delta_mean_pct: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        def _r(val: Optional[float], nd: int = 3) -> Optional[float]:
            return None if val is None or not math.isfinite(val) else round(float(val), nd)

        return {
            "participant_id": self.participant_id,
            "n_runs": int(self.n_runs),
            "n_without_aid": int(self.n_without_aid),
            "n_with_aid": int(self.n_with_aid),
            "mean_without_aid_m": _r(self.mean_without_aid_m, 3),
            "mean_with_aid_m": _r(self.mean_with_aid_m, 3),
            "delta_mean_m": _r(self.delta_mean_m, 3),
            "delta_mean_pct": _r(self.delta_mean_pct, 2),
        }


@dataclass(frozen=True)
class ProtocolSummaryStats:
    """Session-wide summary across all chronological `Without Aid` and `With Aid` runs."""

    n_participants: int
    n_button_presses: int
    n_runs: int
    n_without_aid_runs: int
    n_with_aid_runs: int
    mean_without_aid_m: Optional[float]
    sd_without_aid_m: Optional[float]
    mean_with_aid_m: Optional[float]
    sd_with_aid_m: Optional[float]
    delta_mean_m: Optional[float]
    delta_mean_pct: Optional[float]
    participants: tuple[ParticipantProtocolSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        def _r(val: Optional[float], nd: int = 3) -> Optional[float]:
            return None if val is None or not math.isfinite(val) else round(float(val), nd)

        return {
            "n_participants": int(self.n_participants),
            "n_button_presses": int(self.n_button_presses),
            "n_runs": int(self.n_runs),
            "n_without_aid_runs": int(self.n_without_aid_runs),
            "n_with_aid_runs": int(self.n_with_aid_runs),
            "mean_without_aid_m": _r(self.mean_without_aid_m, 3),
            "sd_without_aid_m": _r(self.sd_without_aid_m, 3),
            "mean_with_aid_m": _r(self.mean_with_aid_m, 3),
            "sd_with_aid_m": _r(self.sd_with_aid_m, 3),
            "delta_mean_m": _r(self.delta_mean_m, 3),
            "delta_mean_pct": _r(self.delta_mean_pct, 2),
            "participants": [p.to_dict() for p in self.participants],
        }


class ChronologicalRunStore:
    """Unlimited chronological recorder for `Without Aid` and `With Aid` button presses & runs.

    Every press and every completed run is appended in strict chronological time order (`1..N`)
    without ever overwriting earlier attempts for the same participant or button.
    """

    CSV_COLUMNS: tuple[str, ...] = (
        "run_index",
        "press_index",
        "started_utc_iso",
        "completed_utc_iso",
        "participant_id",
        "participant_run_index",
        "button_label",
        "condition",
        "condition_attempt",
        "aid_visible",
        "duration_active_s",
        "distance_m",
        "in_zone_pct",
        "overshoot_pct",
        "under_pct",
        "boost_pct",
        "boost_pulse_count",
        "jump_count",
        "mean_alpha_uv2",
        "median_alpha_uv2",
        "hold_duration_s",
        "channel_mode",
        "p_low_uv2",
        "ring_in_uv2",
        "ring_out_uv2",
        "p_high_uv2",
    )

    def __init__(self, initial_participants: tuple[str, ...] = ("P1",)) -> None:
        self._participant_order: list[str] = []
        self._calibrations: dict[str, dict[str, Any]] = {}
        self._button_presses: list[ButtonPressEvent] = []
        self._runs: list[DoodleRunRecord] = []
        for pid in initial_participants:
            self.ensure_participant(pid)
        if not self._participant_order:
            self.ensure_participant("P1")

    @staticmethod
    def normalize_participant_id(raw: str) -> str:
        cleaned = re.sub(r"\s+", " ", str(raw or "").strip())
        return cleaned[:32] if cleaned else "P1"

    @property
    def participant_ids(self) -> tuple[str, ...]:
        return tuple(self._participant_order)

    @property
    def button_presses(self) -> tuple[ButtonPressEvent, ...]:
        return tuple(self._button_presses)

    @property
    def runs(self) -> tuple[DoodleRunRecord, ...]:
        return tuple(self._runs)

    def runs_for_participant(self, participant_id: str) -> tuple[DoodleRunRecord, ...]:
        pid = self.normalize_participant_id(participant_id)
        return tuple(r for r in self._runs if r.participant_id == pid)

    def ensure_participant(self, participant_id: str) -> str:
        pid = self.normalize_participant_id(participant_id)
        if pid not in self._participant_order:
            self._participant_order.append(pid)
        return pid

    def add_next_participant(self) -> str:
        idx = len(self._participant_order) + 1
        while f"P{idx}" in self._participant_order:
            idx += 1
        return self.ensure_participant(f"P{idx}")

    @property
    def has_calibrations(self) -> bool:
        return bool(self._calibrations)

    def set_participant_calibration(self, participant_id: str, cal_dict: dict[str, Any]) -> None:
        pid = self.ensure_participant(participant_id)
        self._calibrations[pid] = sanitize_for_json(dict(cal_dict))

    def get_participant_calibration(self, participant_id: str) -> Optional[dict[str, Any]]:
        pid = self.normalize_participant_id(participant_id)
        cal = self._calibrations.get(pid)
        return dict(cal) if cal is not None else None

    def next_condition_attempt(self, participant_id: str, condition: str) -> int:
        """Return 1-based completed+active attempt number for `(participant_id, condition)`."""
        pid = self.normalize_participant_id(participant_id)
        _ = button_label_for_condition(condition)
        norm_c = condition.strip().lower()
        completed_same = sum(
            1 for r in self._runs if r.participant_id == pid and r.condition == norm_c
        )
        return completed_same + 1

    def record_button_press(
        self,
        condition: str,
        *,
        participant_id: str = "P1",
        pressed_utc_iso: Optional[str] = None,
        pressed_mono_s: Optional[float] = None,
    ) -> ButtonPressEvent:
        """Log a `Without Aid` or `With Aid` button press in chronological time order."""
        btn_label = button_label_for_condition(condition)
        norm_c = condition.strip().lower()
        pid = self.ensure_participant(participant_id)

        # Any prior press still marked in_progress is superseded/aborted cleanly
        for prev in self._button_presses:
            if prev.outcome == "in_progress":
                prev.outcome = "aborted"

        mono = (
            float(pressed_mono_s)
            if pressed_mono_s is not None and math.isfinite(float(pressed_mono_s))
            else float(time.monotonic())
        )
        if self._button_presses:
            mono = max(mono, self._button_presses[-1].pressed_mono_s)
        utc_iso = str(pressed_utc_iso) if pressed_utc_iso else _utc_now_iso_ms()

        attempt = self.next_condition_attempt(pid, norm_c)
        ev = ButtonPressEvent(
            press_index=len(self._button_presses) + 1,
            participant_id=pid,
            condition=norm_c,
            button_label=btn_label,
            condition_attempt=attempt,
            pressed_utc_iso=utc_iso,
            pressed_mono_s=mono,
            outcome="in_progress",
        )
        self._button_presses.append(ev)
        return ev

    def mark_press_aborted(self, press_index: Optional[int] = None) -> None:
        """Mark an active button press as `'aborted'` when cancelled via Stop."""
        for ev in reversed(self._button_presses):
            if press_index is not None and ev.press_index != int(press_index):
                continue
            if ev.outcome == "in_progress":
                ev.outcome = "aborted"
                if press_index is not None:
                    break

    def record_completed_run(
        self,
        *,
        condition: str,
        participant_id: str = "P1",
        button_label: Optional[str] = None,
        condition_attempt: Optional[int] = None,
        aid_visible: Optional[bool] = None,
        distance_m: float,
        duration_active_s: float,
        in_zone_time_s: float = 0.0,
        in_zone_pct: float = 0.0,
        under_time_s: float = 0.0,
        under_pct: float = 0.0,
        overshoot_time_s: float = 0.0,
        overshoot_pct: float = 0.0,
        boost_time_s: float = 0.0,
        boost_pct: float = 0.0,
        boost_pulse_count: int = 0,
        boost_intervals: tuple[tuple[float, float], ...] = (),
        jump_count: int = 0,
        mean_alpha_uv2: Optional[float] = None,
        median_alpha_uv2: Optional[float] = None,
        mean_radius_norm: Optional[float] = None,
        hold_duration_s: float = 0.0,
        hold_count: int = 0,
        channel_mode: str = "oz",
        p_low_uv2: float = DEFAULT_BASELINE_UV2 * 0.72,
        ring_in_uv2: Optional[float] = None,
        ring_out_uv2: Optional[float] = None,
        p_high_uv2: float = DEFAULT_BASELINE_UV2 * 3.0,
        press_index: Optional[int] = None,
        started_utc_iso: Optional[str] = None,
        completed_utc_iso: Optional[str] = None,
        started_mono_s: Optional[float] = None,
        completed_mono_s: Optional[float] = None,
    ) -> DoodleRunRecord:
        """Append a completed `Without Aid` or `With Aid` run in strict chronological order."""
        canonical_btn_label = button_label_for_condition(condition)
        btn_label = str(button_label).strip() if button_label and str(button_label).strip() else canonical_btn_label
        norm_c = condition.strip().lower()
        pid = self.ensure_participant(participant_id)

        matched_press: Optional[ButtonPressEvent] = None
        if press_index is not None:
            for ev in self._button_presses:
                if ev.press_index == int(press_index):
                    matched_press = ev
                    break
        if matched_press is None:
            for ev in reversed(self._button_presses):
                if (
                    ev.outcome == "in_progress"
                    and ev.participant_id == pid
                    and ev.condition == norm_c
                ):
                    matched_press = ev
                    break
        if matched_press is None:
            matched_press = self.record_button_press(
                norm_c,
                participant_id=pid,
                pressed_utc_iso=started_utc_iso,
                pressed_mono_s=started_mono_s,
            )

        run_idx = len(self._runs) + 1
        part_run_idx = sum(1 for r in self._runs if r.participant_id == pid) + 1
        computed_attempt = sum(
            1 for r in self._runs if r.participant_id == pid and r.condition == norm_c
        ) + 1
        cond_attempt = (
            max(1, int(condition_attempt))
            if condition_attempt is not None and int(condition_attempt) >= 1
            else computed_attempt
        )

        start_mono = (
            float(started_mono_s)
            if started_mono_s is not None and math.isfinite(float(started_mono_s))
            else matched_press.pressed_mono_s
        )
        end_mono_raw = (
            float(completed_mono_s)
            if completed_mono_s is not None and math.isfinite(float(completed_mono_s))
            else max(start_mono + max(0.0, float(duration_active_s)), float(time.monotonic()))
        )
        prev_end_mono = self._runs[-1].completed_mono_s if self._runs else start_mono
        end_mono = max(start_mono, prev_end_mono, end_mono_raw)

        start_iso = str(started_utc_iso) if started_utc_iso else matched_press.pressed_utc_iso
        end_iso = str(completed_utc_iso) if completed_utc_iso else _utc_now_iso_ms()

        low_c, high_c, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
        def_r_in, def_r_out = ring_band_uv2(low_c, high_c)
        r_in_uv2 = (
            float(ring_in_uv2)
            if ring_in_uv2 is not None and math.isfinite(float(ring_in_uv2)) and float(ring_in_uv2) > 0.0
            else def_r_in
        )
        r_out_uv2 = (
            float(ring_out_uv2)
            if ring_out_uv2 is not None and math.isfinite(float(ring_out_uv2)) and float(ring_out_uv2) > r_in_uv2
            else def_r_out
        )
        eff_aid_visible = bool(aid_visible) if aid_visible is not None else (norm_c != "without_aid")

        record = DoodleRunRecord(
            run_index=run_idx,
            press_index=matched_press.press_index,
            participant_id=pid,
            participant_run_index=part_run_idx,
            condition=norm_c,
            button_label=btn_label,
            condition_attempt=cond_attempt,
            aid_visible=eff_aid_visible,
            started_utc_iso=start_iso,
            completed_utc_iso=end_iso,
            started_mono_s=start_mono,
            completed_mono_s=end_mono,
            duration_active_s=max(0.0, float(duration_active_s)),
            distance_m=max(0.0, float(distance_m)),
            in_zone_time_s=max(0.0, float(in_zone_time_s)),
            in_zone_pct=max(0.0, min(100.0, float(in_zone_pct))),
            under_time_s=max(0.0, float(under_time_s)),
            under_pct=max(0.0, min(100.0, float(under_pct))),
            overshoot_time_s=max(0.0, float(overshoot_time_s)),
            overshoot_pct=max(0.0, min(100.0, float(overshoot_pct))),
            boost_time_s=max(0.0, float(boost_time_s)),
            boost_pct=max(0.0, min(100.0, float(boost_pct))),
            boost_pulse_count=max(0, int(boost_pulse_count)),
            boost_intervals=tuple(
                (float(a), float(b)) for a, b in boost_intervals if float(b) >= float(a)
            ),
            jump_count=max(0, int(jump_count)),
            mean_alpha_uv2=(
                float(mean_alpha_uv2)
                if mean_alpha_uv2 is not None and math.isfinite(float(mean_alpha_uv2))
                else None
            ),
            median_alpha_uv2=(
                float(median_alpha_uv2)
                if median_alpha_uv2 is not None and math.isfinite(float(median_alpha_uv2))
                else None
            ),
            mean_radius_norm=(
                float(mean_radius_norm)
                if mean_radius_norm is not None and math.isfinite(float(mean_radius_norm))
                else None
            ),
            hold_duration_s=max(0.0, float(hold_duration_s)),
            hold_count=max(0, int(hold_count)),
            channel_mode=str(channel_mode),
            p_low_uv2=low_c,
            ring_in_uv2=r_in_uv2,
            ring_out_uv2=r_out_uv2,
            p_high_uv2=high_c,
        )
        matched_press.outcome = "completed"
        matched_press.completed_run_index = run_idx
        self._runs.append(record)
        return record

    def clear_runs(self, *, keep_participants: bool = True) -> None:
        """Clear recorded runs and button-press history while keeping participant roster if requested."""
        self._runs.clear()
        self._button_presses.clear()
        if not keep_participants:
            self._participant_order.clear()
            self._calibrations.clear()
            self.ensure_participant("P1")

    def compute_summary(self) -> ProtocolSummaryStats:
        wo_all = [r.distance_m for r in self._runs if r.condition == "without_aid"]
        wi_all = [r.distance_m for r in self._runs if r.condition == "with_aid"]
        m_wo, sd_wo = _mean_and_sd(wo_all)
        m_wi, sd_wi = _mean_and_sd(wi_all)
        delta_m = (m_wi - m_wo) if (m_wo is not None and m_wi is not None) else None
        delta_pct = (
            (100.0 * (m_wi - m_wo) / max(1e-6, m_wo))
            if (m_wo is not None and m_wi is not None and m_wo > 1e-6)
            else None
        )

        part_summaries: list[ParticipantProtocolSummary] = []
        for pid in self._participant_order:
            p_runs = [r for r in self._runs if r.participant_id == pid]
            p_wo = [r.distance_m for r in p_runs if r.condition == "without_aid"]
            p_wi = [r.distance_m for r in p_runs if r.condition == "with_aid"]
            pm_wo, _ = _mean_and_sd(p_wo)
            pm_wi, _ = _mean_and_sd(p_wi)
            p_dm = (pm_wi - pm_wo) if (pm_wo is not None and pm_wi is not None) else None
            p_dpct = (
                (100.0 * (pm_wi - pm_wo) / max(1e-6, pm_wo))
                if (pm_wo is not None and pm_wi is not None and pm_wo > 1e-6)
                else None
            )
            part_summaries.append(
                ParticipantProtocolSummary(
                    participant_id=pid,
                    n_runs=len(p_runs),
                    n_without_aid=len(p_wo),
                    n_with_aid=len(p_wi),
                    mean_without_aid_m=pm_wo,
                    mean_with_aid_m=pm_wi,
                    delta_mean_m=p_dm,
                    delta_mean_pct=p_dpct,
                )
            )

        return ProtocolSummaryStats(
            n_participants=len(self._participant_order),
            n_button_presses=len(self._button_presses),
            n_runs=len(self._runs),
            n_without_aid_runs=len(wo_all),
            n_with_aid_runs=len(wi_all),
            mean_without_aid_m=m_wo,
            sd_without_aid_m=sd_wo,
            mean_with_aid_m=m_wi,
            sd_with_aid_m=sd_wi,
            delta_mean_m=delta_m,
            delta_mean_pct=delta_pct,
            participants=tuple(part_summaries),
        )

    def to_csv_string(self) -> str:
        """Export every completed run as one row in strict chronological time order."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(self.CSV_COLUMNS)
        for r in self._runs:
            writer.writerow(
                [
                    str(r.run_index),
                    str(r.press_index),
                    _safe_csv_text(r.started_utc_iso),
                    _safe_csv_text(r.completed_utc_iso),
                    _safe_csv_text(r.participant_id),
                    str(r.participant_run_index),
                    _safe_csv_text(r.button_label),
                    _safe_csv_text(r.condition),
                    str(r.condition_attempt),
                    "true" if r.aid_visible else "false",
                    f"{r.duration_active_s:.3f}",
                    f"{r.distance_m:.3f}",
                    f"{r.in_zone_pct:.2f}",
                    f"{r.overshoot_pct:.2f}",
                    f"{r.under_pct:.2f}",
                    f"{r.boost_pct:.2f}",
                    str(r.boost_pulse_count),
                    str(r.jump_count),
                    "" if r.mean_alpha_uv2 is None else f"{r.mean_alpha_uv2:.4f}",
                    "" if r.median_alpha_uv2 is None else f"{r.median_alpha_uv2:.4f}",
                    f"{r.hold_duration_s:.3f}",
                    _safe_csv_text(r.channel_mode),
                    f"{r.p_low_uv2:.4f}",
                    f"{r.ring_in_uv2:.4f}",
                    f"{r.ring_out_uv2:.4f}",
                    f"{r.p_high_uv2:.4f}",
                ]
            )
        return buf.getvalue()

    def export_csv(self, path: Path | str) -> Path:
        return _atomic_write_utf8(Path(path), self.to_csv_string())

    def to_manifest_payload(
        self,
        *,
        active_participant_id: str = "P1",
        channel_mode: str = "oz",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "plugin_id": "doodle_jump",
            "schema_version": "1.2.1",
            "ordering": "chronological_time_order",
            "active_participant_id": self.normalize_participant_id(active_participant_id),
            "channel_mode": str(channel_mode),
            "summary": self.compute_summary().to_dict(),
            "runs": [r.to_dict() for r in self._runs],
            "button_presses": [bp.to_dict() for bp in self._button_presses],
        }
        if extra:
            payload.update(extra)
        return sanitize_for_json(payload)

    def export_json(
        self,
        path: Path | str,
        *,
        active_participant_id: str = "P1",
        channel_mode: str = "oz",
    ) -> Path:
        payload = self.to_manifest_payload(
            active_participant_id=active_participant_id,
            channel_mode=channel_mode,
        )
        text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
        return _atomic_write_utf8(Path(path), text)

    @classmethod
    def from_manifest_payload(cls, payload: Optional[dict[str, Any]]) -> ChronologicalRunStore:
        """Reconstruct a read-only `ChronologicalRunStore` from `.gteg` `manifest['game']['protocol_runs']`."""
        store = cls(initial_participants=("P1",))
        if not isinstance(payload, dict):
            return store
        active_pid = payload.get("active_participant_id")
        if isinstance(active_pid, str) and active_pid.strip():
            store.ensure_participant(active_pid)
        raw_presses = payload.get("button_presses")
        if isinstance(raw_presses, list):
            for bp in raw_presses:
                if isinstance(bp, dict):
                    ev = ButtonPressEvent.from_dict(bp)
                    store.ensure_participant(ev.participant_id)
                    store._button_presses.append(ev)
        raw_runs = payload.get("runs")
        if isinstance(raw_runs, list):
            for idx, item in enumerate(raw_runs, start=1):
                if isinstance(item, dict):
                    rec = DoodleRunRecord.from_dict(item, default_run_index=idx)
                    store.ensure_participant(rec.participant_id)
                    store._runs.append(rec)
        return store


__all__ = [
    "ANCHOR_HIGH_RADIUS",
    "ANCHOR_LOW_RADIUS",
    "ButtonPressEvent",
    "CONDITION_BUTTON_LABELS",
    "ChronologicalRunStore",
    "DoodleRunRecord",
    "FALLBACK_ANCHOR_RATIO",
    "MIN_ANCHOR_RATIO",
    "MIN_POWER_FLOOR_UV2",
    "ParticipantProtocolSummary",
    "ProtocolSummaryStats",
    "R_IN",
    "R_MAX",
    "R_OUT",
    "TRIAL_DURATION_S",
    "VALID_TRIAL_CONDITIONS",
    "anchors_from_baseline_and_sensitivity",
    "button_label_for_condition",
    "classify_ring_zone",
    "compute_normalized_radius",
    "compute_ring_target_boost",
    "ring_band_uv2",
    "sanitize_anchors",
]
