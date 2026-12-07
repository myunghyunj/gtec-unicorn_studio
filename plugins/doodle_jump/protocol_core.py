"""Measurement, phase and descriptive-analysis contracts for the guided Doodle demo.

Pure Python 3.10+, no Qt, device access, filesystem writes, timers or new DSP.
This module consumes alpha power computed by the repository's existing tracker.
The GUI adapter owns scene changes, recording acknowledgement and phase history.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from statistics import median
from typing import Iterable, Sequence


class Stage(str, Enum):
    CALIBRATION = "calibration"
    PREFLIGHT = "preflight"
    PRACTICE = "practice"
    GAME = "game"


@dataclass(frozen=True)
class ProtocolConfig:
    sample_rate_hz: int = 250
    window_samples: int = 500
    hop_samples: int = 25
    channel_mode: str = "oz"
    calibration_s: float = 20.0
    preflight_condition_s: float = 10.0
    preflight_cycles: int = 3
    practice_s: float = 120.0
    game_s: float = 600.0
    min_calibration_coverage: float = 0.80
    max_feedback_lag_s: float = 0.50
    min_baseline_uv2: float = 1e-6

    def __post_init__(self) -> None:
        if (self.sample_rate_hz, self.window_samples, self.hop_samples) != (250, 500, 25):
            raise ValueError("v1.1 keeps the established 250 Hz / 500 / 25 DSP contract")
        if self.channel_mode not in ("oz", "posterior_mean"):
            raise ValueError("unsupported channel_mode")
        for value in (self.calibration_s, self.preflight_condition_s, self.practice_s, self.game_s):
            if not math.isfinite(value) or value <= self.window_s:
                raise ValueError("phase durations must be finite and longer than one window")
        if isinstance(self.preflight_cycles, bool) or not isinstance(self.preflight_cycles, int) or self.preflight_cycles < 1:
            raise ValueError("preflight_cycles must be a positive integer")
        if not math.isfinite(self.min_calibration_coverage) or not 0 < self.min_calibration_coverage <= 1:
            raise ValueError("coverage must be in (0, 1]")
        if not math.isfinite(self.max_feedback_lag_s) or self.max_feedback_lag_s < 0:
            raise ValueError("max_feedback_lag_s must be finite and nonnegative")
        if not math.isfinite(self.min_baseline_uv2) or self.min_baseline_uv2 <= 0:
            raise ValueError("min_baseline_uv2 must be positive")

    @property
    def window_s(self) -> float:
        return self.window_samples / self.sample_rate_hz

    @property
    def hop_s(self) -> float:
        return self.hop_samples / self.sample_rate_hz

    @property
    def timestamp_tolerance_s(self) -> float:
        # Nominal sample-grid timestamps should agree to better than half a sample.
        return 0.5 / self.sample_rate_hz


@dataclass(frozen=True)
class StepSpec:
    step_id: str
    stage: Stage
    condition: str
    duration_s: float
    cycle: int = 0
    character_visible: bool = True
    feedback_enabled: bool = False
    world_mode: str = "static"


def build_plan(config: ProtocolConfig) -> tuple[StepSpec, ...]:
    steps = [StepSpec("calibration", Stage.CALIBRATION, "eyes_open_rest", config.calibration_s)]
    for cycle in range(1, config.preflight_cycles + 1):
        for condition, visible in (("character_off", False), ("character_on", True)):
            steps.append(StepSpec(f"preflight_{cycle}_{condition}", Stage.PREFLIGHT,
                                  condition, config.preflight_condition_s, cycle, visible))
    steps.append(StepSpec("practice", Stage.PRACTICE, "feedback", config.practice_s,
                          feedback_enabled=True, world_mode="practice"))
    steps.append(StepSpec("game", Stage.GAME, "feedback", config.game_s,
                          feedback_enabled=True, world_mode="game"))
    return tuple(steps)


@dataclass(frozen=True)
class PhaseSpan:
    """A committed software presentation interval, never a hardware photon timestamp.

    Bounds use the shared host monotonic clock. End is exclusive. While active,
    end_s may be the current planned deadline; replace the immutable span on an
    explicit pause/resume/end acknowledgement. Keep every completed attempt.
    """
    span_id: str
    step: StepSpec
    onset_s: float
    end_s: float
    attempt: int = 1
    pauses: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.span_id or not all(math.isfinite(x) for x in (self.onset_s, self.end_s)):
            raise ValueError("span needs an ID and finite bounds")
        if self.end_s <= self.onset_s or self.attempt < 1:
            raise ValueError("invalid phase interval or attempt")
        for start, stop in self.pauses:
            if not all(math.isfinite(x) for x in (start, stop)) or not self.onset_s <= start < stop <= self.end_s:
                raise ValueError("pause must be a finite interval contained by the phase")


@dataclass(frozen=True)
class AlphaWindow:
    source_segment_id: int
    source_start_sample: int
    source_end_sample: int
    window_start_s: float
    window_end_s: float
    processed_s: float
    power_uv2: float | None
    clean: bool
    recorded_start_sample: int | None = None
    recorded_end_sample: int | None = None
    quality_reason: str = ""
    frame_received_s: float | None = None

    @property
    def key(self) -> tuple[int, int]:
        return self.source_segment_id, self.source_end_sample


@dataclass(frozen=True)
class AnnotatedWindow:
    window: AlphaWindow
    span_id: str | None
    step_id: str | None
    stage: str | None
    condition: str | None
    cycle: int | None
    analysis_valid: bool
    feedback_valid: bool
    exclusion_reason: str
    feedback_reason: str


def source_clock_consistent(window: AlphaWindow, anchor: AlphaWindow,
                            config: ProtocolConfig) -> bool:
    """Check one segment's sample/time mapping against a trusted earlier window."""
    return (window.source_segment_id == anchor.source_segment_id
            and math.isclose(window.window_end_s - anchor.window_end_s,
                             (window.source_end_sample - anchor.source_end_sample) / config.sample_rate_hz,
                             rel_tol=0.0, abs_tol=config.timestamp_tolerance_s))


def annotate_window(window: AlphaWindow, spans: Sequence[PhaseSpan],
                    config: ProtocolConfig, *, require_recorded: bool = True,
                    segment_anchor: AlphaWindow | None = None) -> AnnotatedWindow:
    """Label by source interval, not by current UI stage or callback receipt.

    analysis_valid means the data window is clean and belongs to this phase.
    feedback_valid additionally requires timely delivery. The live adapter must
    supply the first structurally valid window as each segment's clock anchor,
    and require the *currently active* span, feedback permission and no hold.
    """
    span = None
    reason = ""
    if not all(math.isfinite(t) for t in (window.window_start_s, window.window_end_s, window.processed_s)):
        reason = "nonfinite_time"
    else:
        matches = [s for s in spans if s.onset_s <= window.window_end_s < s.end_s]
        if len(matches) > 1:
            raise ValueError("overlapping committed phase spans")
        span = matches[0] if matches else None
        if window.source_end_sample - window.source_start_sample + 1 != config.window_samples:
            reason = "incomplete_window"
        elif window.source_start_sample < 0 or window.source_segment_id < 0:
            reason = "invalid_source_index"
        elif window.window_start_s > window.window_end_s:
            reason = "reversed_window_time"
        elif not math.isclose(window.window_end_s - window.window_start_s,
                              (config.window_samples - 1) / config.sample_rate_hz,
                              rel_tol=0.0, abs_tol=config.timestamp_tolerance_s):
            reason = "sample_time_duration_mismatch"
        elif window.window_end_s > window.processed_s + config.timestamp_tolerance_s:
            reason = "source_time_in_future"
        elif segment_anchor is not None and not source_clock_consistent(window, segment_anchor, config):
            reason = "segment_sample_time_mismatch"
        elif span is None:
            reason = "outside_phase"
        elif window.window_start_s < span.onset_s - 1e-9:
            reason = "crosses_phase_onset"
        elif (span.step.stage in (Stage.CALIBRATION, Stage.PREFLIGHT)
              and window.window_end_s >= span.onset_s + span.step.duration_s):
            reason = "after_scheduled_measurement_end"
        elif window.window_end_s < span.onset_s + config.window_s - 1e-9:
            reason = "phase_warmup"
        elif any(window.window_start_s < stop and window.window_end_s >= start for start, stop in span.pauses):
            reason = "crosses_pause"
        elif not window.clean:
            reason = window.quality_reason or "unclean_window"
        elif window.power_uv2 is None or not math.isfinite(window.power_uv2) or window.power_uv2 < 0:
            reason = "invalid_power"
        elif require_recorded and (
            window.recorded_start_sample is None or window.recorded_end_sample is None
            or window.recorded_start_sample < 0
            or window.recorded_end_sample - window.recorded_start_sample + 1 != config.window_samples
        ):
            reason = "unrecorded_or_incomplete_recorded_window"
    valid = not reason
    lag = window.processed_s - window.window_end_s
    feedback_reason = reason
    if valid and lag > config.max_feedback_lag_s:
        feedback_reason = "stale_for_feedback"
    return AnnotatedWindow(
        window, span.span_id if span else None, span.step.step_id if span else None,
        span.step.stage.value if span else None, span.step.condition if span else None,
        span.step.cycle if span else None, valid, not feedback_reason, reason, feedback_reason)


def percentile_linear(values: Sequence[float], percentile: float) -> float:
    if not values or not 0 <= percentile <= 100:
        raise ValueError("percentile requires values and a percentile in [0,100]")
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile / 100
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


class CalibrationRejected(ValueError):
    pass


@dataclass(frozen=True)
class CalibrationSummary:
    baseline_uv2: float
    iqr_uv2: float
    target_uv2: float
    valid_slots: int
    expected_slots: int
    coverage: float
    accepted_updates: int
    used_fallback: bool = False
    q1_uv2: float | None = None
    q3_uv2: float | None = None


def calibrate(rows: Iterable[AnnotatedWindow], span: PhaseSpan,
              config: ProtocolConfig) -> CalibrationSummary:
    if span.step.stage is not Stage.CALIBRATION or span.pauses:
        raise CalibrationRejected("calibration requires one uninterrupted calibration span")
    if not math.isclose(span.step.duration_s, config.calibration_s, abs_tol=1e-6):
        raise CalibrationRejected("calibration specification does not match configuration")
    measurement_end = span.onset_s + config.calibration_s
    if span.end_s < measurement_end - 1e-6:
        raise CalibrationRejected("calibration was interrupted before its complete measurement interval")
    eligible_start = span.onset_s + config.window_s
    expected = math.ceil((measurement_end - eligible_start) / config.hop_s - 1e-8)
    if expected <= 0:
        raise CalibrationRejected("no eligible calibration interval")
    slots: dict[int, AlphaWindow] = {}
    seen: set[tuple[int, int]] = set()
    anchors: dict[int, AlphaWindow] = {}
    for row in sorted(rows, key=lambda r: r.window.window_end_s):
        window = row.window
        if row.span_id != span.span_id or not row.feedback_valid or window.key in seen:
            continue
        seen.add(window.key)
        anchor = anchors.setdefault(window.source_segment_id, window)
        if not source_clock_consistent(window, anchor, config):
            continue
        slot = math.floor((window.window_end_s - eligible_start) / config.hop_s + 1e-8)
        if 0 <= slot < expected:
            slots.setdefault(slot, window)
    coverage = len(slots) / expected
    if coverage + 1e-12 < config.min_calibration_coverage:
        raise CalibrationRejected(f"clean coverage {coverage:.1%} < {config.min_calibration_coverage:.1%}")
    powers = [w.power_uv2 for w in slots.values() if w.power_uv2 is not None]
    if not powers:
        raise CalibrationRejected("no clean, timely power values")
    baseline = float(median(powers))
    if baseline <= config.min_baseline_uv2:
        raise CalibrationRejected("baseline is zero or too small; no fallback baseline is allowed")
    q1, q3 = percentile_linear(powers, 25), percentile_linear(powers, 75)
    iqr = q3 - q1
    target = baseline + max(0.5 * iqr, 0.25 * baseline)
    return CalibrationSummary(baseline, iqr, target, len(slots), expected, coverage, len(powers),
                              q1_uv2=q1, q3_uv2=q3)


def clip01(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("nonfinite control value")
    return max(0.0, min(1.0, value))


@dataclass(frozen=True)
class ControlOutput:
    ratio: float
    boost: float
    target_reached: bool


def alpha_control(power_uv2: float, calibration: CalibrationSummary,
                  previous_boost: float) -> ControlOutput:
    """Existing balanced mapping; target is an indicator, never the physics gate."""
    if not math.isfinite(power_uv2) or power_uv2 < 0:
        raise ValueError("power must be finite and nonnegative")
    if not math.isfinite(calibration.baseline_uv2) or calibration.baseline_uv2 <= 0:
        raise ValueError("invalid baseline")
    ratio = power_uv2 / calibration.baseline_uv2
    boost = 0.72 * clip01(previous_boost) + 0.28 * clip01((ratio - 0.85) / 0.70)
    return ControlOutput(ratio, clip01(boost), power_uv2 >= calibration.target_uv2)


def normal_jump_velocity(boost: float) -> float:
    return 540.0 * (1.0 + 0.52 * clip01(boost))


def effective_gravity(boost: float, *, ascending: bool) -> float:
    return 1280.0 * (1.0 - 0.28 * clip01((boost - 0.45) / 0.55)) if ascending else 1280.0


@dataclass(frozen=True)
class PhaseSummary:
    span_id: str
    accepted_updates: int
    median_log_power: float | None
    valid_hop_time_s: float
    above_target_time_s: float
    above_target_fraction: float | None
    positive_power_updates: int


def summarize_phase(rows: Iterable[AnnotatedWindow], span_id: str,
                    config: ProtocolConfig, *, target_uv2: float | None = None,
                    require_online: bool = False) -> PhaseSummary:
    """Descriptive signal metrics, not learning scores or independent trial counts.

    Time uses disjoint right-endpoint 25-sample hops BETWEEN contiguous accepted
    estimates. The first estimate of each valid run contributes no elapsed time.
    Dirty, missing, paused, boundary-crossing, stale (if requested), and source-
    segment gaps break a run. Never count each two-second window as two seconds.
    """
    if target_uv2 is not None and (not math.isfinite(target_uv2) or target_uv2 <= 0):
        raise ValueError("target must be finite and positive")
    selected = sorted((r for r in rows if r.span_id == span_id), key=lambda r: r.window.window_end_s)
    previous: AlphaWindow | None = None
    seen: set[tuple[int, int]] = set()
    anchors: dict[int, AlphaWindow] = {}
    powers: list[float] = []
    valid_time = above_time = 0.0
    for row in selected:
        window = row.window
        if window.key in seen:
            continue
        seen.add(window.key)
        accepted = row.feedback_valid if require_online else row.analysis_valid
        if not accepted or window.power_uv2 is None:
            previous = None
            continue
        anchor = anchors.setdefault(window.source_segment_id, window)
        if not source_clock_consistent(window, anchor, config):
            previous = None
            continue
        powers.append(window.power_uv2)
        contiguous = (previous is not None
                      and previous.source_segment_id == window.source_segment_id
                      and window.source_end_sample - previous.source_end_sample == config.hop_samples
                      and math.isclose(window.window_end_s - previous.window_end_s, config.hop_s,
                                       rel_tol=0.0, abs_tol=config.timestamp_tolerance_s))
        if contiguous:
            valid_time += config.hop_s
            if target_uv2 is not None and window.power_uv2 >= target_uv2:
                above_time += config.hop_s
        previous = window
    logs = [math.log(p) for p in powers if p > 0]
    return PhaseSummary(span_id, len(powers), float(median(logs)) if logs else None,
                        valid_time, above_time,
                        above_time / valid_time if target_uv2 is not None and valid_time > 0 else None,
                        len(logs))


def paired_preflight_difference(off: PhaseSummary, on: PhaseSummary) -> float | None:
    """One ON-minus-OFF median log-power contrast per paired cycle, descriptive."""
    if off.median_log_power is None or on.median_log_power is None:
        return None
    return on.median_log_power - off.median_log_power
