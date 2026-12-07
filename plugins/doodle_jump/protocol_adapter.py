"""GUI-owned, clock-injected guided protocol. No timers, Qt objects or device I/O."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math
import time
from typing import Any
from uuid import uuid4

from eeg_updates import installed_version
from nf_doodle_plugin import PLUGIN_MANIFEST

if __package__:
    from .protocol_core import (
        AlphaWindow, AnnotatedWindow, CalibrationRejected, CalibrationSummary, PhaseSpan,
        ProtocolConfig, Stage, StepSpec, annotate_window, build_plan, calibrate,
    )
else:
    from protocol_core import (
        AlphaWindow, AnnotatedWindow, CalibrationRejected, CalibrationSummary, PhaseSpan,
        ProtocolConfig, Stage, StepSpec, annotate_window, build_plan, calibrate,
    )


@dataclass(frozen=True)
class SceneRequest:
    generation: int
    request_id: int
    presentation: str
    step: StepSpec | None
    requested_s: float


def to_protocol_window(est: Any, config: ProtocolConfig, processed_s: float) -> AlphaWindow:
    """Translate the existing tracker's output without changing power or sample coordinates."""
    end = est.window_end_mono_s
    recorded_start = est.recorded_window_start_sample_index
    if (recorded_start is not None and recorded_start < 0) or est.recorded_window_contiguous is False:
        recorded_start = None  # The full window does not exist in this capture.
    clean = est.is_window_clean_for_mode(config.channel_mode)
    return AlphaWindow(
        source_segment_id=est.segment_id,
        source_start_sample=est.window_start_sample_index,
        source_end_sample=est.window_end_sample_index,
        window_start_s=end - (config.window_samples - 1) / config.sample_rate_hz,
        window_end_s=end, processed_s=processed_s,
        power_uv2=est.oz_uv2 if config.channel_mode == "oz" else est.composite_uv2,
        clean=clean, recorded_start_sample=recorded_start,
        recorded_end_sample=est.recorded_sample_index, frame_received_s=est.frame_arrival_mono_s,
        quality_reason="" if clean else (
            "unclean_window" if est.is_valid_for_mode(config.channel_mode) else "invalid_channel_power"
        ),
    )


def _finite_tree(value):
    if isinstance(value, dict):
        return {k: _finite_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_tree(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _structural_anchor(window: AlphaWindow, config: ProtocolConfig) -> bool:
    return (
        window.source_segment_id >= 0 and window.source_start_sample >= 0
        and window.source_end_sample - window.source_start_sample + 1 == config.window_samples
        and math.isfinite(window.processed_s)
        and window.window_end_s <= window.processed_s + config.timestamp_tolerance_s
        and math.isclose(window.window_end_s - window.window_start_s,
                         (config.window_samples - 1) / config.sample_rate_hz,
                         abs_tol=config.timestamp_tolerance_s, rel_tol=0.0)
    )


def _annotate(window, spans, config, anchors):
    anchor = anchors.get(window.source_segment_id)
    annotated = annotate_window(window, spans, config, segment_anchor=anchor)
    if anchor is None and _structural_anchor(window, config):
        anchors[window.source_segment_id] = window
    return annotated


def _feature_fields(row, *, attempt, channel, calibration, calibration_id):
    w = row.window
    power = w.power_uv2
    return {
        **asdict(w), "feature_id": f"{w.source_segment_id}:{w.source_end_sample}",
        "span_id": row.span_id, "step_id": row.step_id, "stage": row.stage,
        "condition": row.condition, "cycle": row.cycle, "attempt": attempt,
        "analysis_valid": row.analysis_valid, "feedback_valid": row.feedback_valid,
        "exclusion_reason": row.exclusion_reason, "feedback_reason": row.feedback_reason,
        "channel_mode": channel, "calibration_id": calibration_id,
        "baseline_uv2": calibration.baseline_uv2 if calibration else None,
        "target_uv2": calibration.target_uv2 if calibration else None,
        "ratio": power / calibration.baseline_uv2 if calibration and power is not None else None,
    }


def _span_fields(span):
    step = span.step
    return dict(span_id=span.span_id, step_id=step.step_id, stage=step.stage.value,
                condition=step.condition, cycle=step.cycle, attempt=span.attempt,
                world_mode=step.world_mode, feedback_enabled=step.feedback_enabled,
                character_visible=step.character_visible, acknowledged_onset_s=span.onset_s)


_UNCHECKED = object()


class GuidedProtocolAdapter:
    """Only the GUI owner calls mutable methods; save workers receive detached snapshots."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, *,
                 apply_alpha: Callable[[Any], float] | None = None,
                 reset_control: Callable[[], None] | None = None) -> None:
        self.clock = clock
        self._apply_alpha = apply_alpha
        self._reset_control = reset_control
        self.generation = 0
        self._request_number = 0
        self._initialize()

    def _initialize(self):
        self.state = "idle"
        self.presentation = "instructions"
        self.run_id = None
        self.config = ProtocolConfig()
        self.plan = build_plan(self.config)
        self.step: StepSpec | None = None
        self.pending: SceneRequest | None = None
        self.recording_identity = None
        self.owned_recording = False
        self.attached = False
        self.calibration: CalibrationSummary | None = None
        self.calibration_id = None
        self.failure_reason = ""
        self.terminal_reason = ""
        self._metadata = {}
        self._rows = []
        self._spans: list[PhaseSpan] = []
        self._span: PhaseSpan | None = None
        self._scene: SceneRequest | None = None
        self._scene_onset: float | None = None
        self._deadline = None
        self._measurement_end = None
        self._attempt = 1
        self._step_index = 0
        self._seen: set[tuple[int, int]] = set()
        self._anchors = {}
        self._watermark: AlphaWindow | None = None
        self._cal_rows: list[AnnotatedWindow] = []
        self._pause_since = None
        self._guard = False
        self._rearm_s = -math.inf
        self._last_command = None
        self._hold = ""
        self._last_observed_s = None
        self._missing_reported = False
        self._round_count = 0
        self._round_open = False
        self._round_seed = None
        self._round_score = 0
        self._round_ready_s = None

    @property
    def physics_allowed(self):
        return self.state == "running" and self._last_command is not None and not self._guard

    @property
    def can_restart_round(self):
        now = self.clock()
        return (self.state == "running" and self.step.stage is Stage.GAME and not self._round_open
                and self._round_ready_s is not None and not self._guard and now < self._deadline
                and now - self._round_ready_s <= self.config.max_feedback_lag_s)

    @property
    def active_span(self):
        return self._span

    def remaining_s(self, now_s=None):
        if self._deadline is None:
            return 0.0
        now = self._pause_since if self._pause_since is not None else self._now(now_s)
        return max(0.0, self._deadline - now)

    def _now(self, value):
        return self.clock() if value is None else float(value)

    def _emit(self, kind, **fields):
        row = _finite_tree(dict(schema_version=1, protocol_run_id=self.run_id,
                                row_seq=len(self._rows), record_type=kind, **fields))
        self._rows.append(row)
        return row

    def request_start(self, config: ProtocolConfig):
        if self.state not in ("idle", "complete", "aborted"):
            return None
        self._initialize()
        self.config = config
        self.plan = build_plan(config)
        self.generation += 1
        self.run_id = str(uuid4())
        self.state = "waiting_for_recording"
        return self.generation

    def cancel_recording_start(self, generation):
        if self.state == "waiting_for_recording" and self.generation == generation:
            self.reset()
            return True
        return False

    def on_recording_started(self, generation, identity, *, owned, metadata,
                             recorded_sample=None):
        if (self.state != "waiting_for_recording" or generation != self.generation
                or identity is None):
            return False
        now = self.clock()
        self.recording_identity, self.owned_recording = identity, bool(owned)
        self.attached = True
        versions = {"app_version": installed_version(), "plugin_version": PLUGIN_MANIFEST["version"]}
        self._metadata = dict(config=asdict(self.config), source={**deepcopy(metadata), **versions},
                              attachment_s=now, attachment_recorded_sample=recorded_sample,
                              run_start_mono_s=now, capture_complete=True,
                              coverage_start_mono_s=now, coverage_start_recorded_sample=recorded_sample,
                              unavailable_intervals=[],
                              owned_recording=self.owned_recording, sensitivity="balanced", **versions)
        self._emit("run", event="start", **self._metadata)
        self._request_step(0, now)
        return True

    def _request_step(self, index, now):
        self._step_index = index
        step = self.plan[index]
        view = step.condition if step.stage is Stage.PREFLIGHT else step.stage.value
        self._request(view, step, now)

    def _request(self, view, step, now):
        self._request_number += 1
        self.pending = SceneRequest(self.generation, self._request_number, view, step, now)
        self.state = "waiting_for_scene"
        self._emit("phase", event="scene_requested", request_id=self._request_number,
                   presentation=view, requested_s=now, step_id=step.step_id if step else None)

    def on_scene_presented(self, generation, request_id, acknowledged_s=None):
        request, now = self.pending, self._now(acknowledged_s)
        if (request is None or request.generation != generation or request.request_id != request_id
                or now < request.requested_s or not math.isfinite(now)):
            return False
        self._close_scene(now)
        self.pending = None
        self._scene, self._scene_onset = request, now
        self.presentation = request.presentation
        stage = request.step
        info = dict(request_id=request_id, requested_s=request.requested_s,
                    presentation=self.presentation, acknowledged_onset_s=now)
        if stage:
            self.step = stage
            self.state = "running"
            self._deadline = now + stage.duration_s
            attempt = self._attempt if stage.stage is Stage.CALIBRATION else 1
            self._span = PhaseSpan(f"{stage.step_id}-{attempt}", stage, now, self._deadline, attempt)
            self._measurement_end = None
            self._rearm_s = now
            self._last_observed_s = self._last_command = None
            self._missing_reported = False
            self._hold = ""
            self._cal_rows = []
            info.update(_span_fields(self._span), scheduled_measurement_end_s=self._deadline)
        else:
            self.state = {"retry": "failed", "ready": "ready", "complete": "complete"}[self.presentation]
        self._emit("phase", event="scene_presented", **info)
        if self.state == "complete":
            self._terminate("complete", self.terminal_reason, now)
        return True

    def _spans_at(self, now):
        if self._span is None:
            return self._spans
        active = self._span
        # Current physical presentation can overrun a short measured block. Keep its
        # history visible for classification; the fixed cutoff still gates admission.
        end = self._measurement_end
        if end is None:
            end = self._deadline
        if active.step.stage in (Stage.CALIBRATION, Stage.PREFLIGHT):
            end = max(end, now + 1e-9)
        pauses = active.pauses
        if self._pause_since is not None and now > self._pause_since:
            end = max(end + (now - self._pause_since), now + 1e-9)
            pauses += ((self._pause_since, now + 1e-10),)
        if end <= active.onset_s:
            return self._spans
        return [*self._spans, replace(active, end_s=end, pauses=pauses)]

    def _close_scene(self, now):
        if self._scene is None:
            return
        if self._span is not None:
            if self._pause_since is not None:
                self._end_pause(now, ending=True)
            span = self._span
            measured = self._measurement_end
            if measured is None:
                measured = min(now, self._deadline)
            historical_end = (now if span.step.stage in (Stage.CALIBRATION, Stage.PREFLIGHT)
                              else measured)
            if historical_end > span.onset_s:
                self._spans.append(replace(span, end_s=historical_end))
            self._emit("phase", event="phase_end", **_span_fields(span),
                       presentation=self._scene.presentation,
                       requested_s=self._scene.requested_s, request_id=self._scene.request_id,
                       scheduled_measurement_end_s=self._deadline, measurement_end_s=measured,
                       actual_presentation_end_s=now, display_overrun_s=max(0., now-measured),
                       pauses=span.pauses)
            self._span = None
        else:
            self._emit("phase", event="ready_end", presentation=self._scene.presentation,
                       requested_s=self._scene.requested_s, acknowledged_onset_s=self._scene_onset,
                       actual_presentation_end_s=now)
        self._scene = self._scene_onset = self._deadline = self._measurement_end = None

    def request_retry(self):
        if self.state != "failed":
            return False
        self._attempt += 1
        self.failure_reason = ""
        self._request_step(0, self.clock())
        return True

    def request_continue(self):
        if self.state == "running" and self.step.stage is Stage.PRACTICE:
            return self.finish()
        if self.state != "ready" or self.calibration is None:
            return False
        self._request_step(self._step_index + 1, self.clock())
        return True

    def _finish_stage(self, now, reason):
        self._measurement_end = min(now, self._deadline)
        self._clear_control()
        self._emit("phase", event="measurement_end", span_id=self._span.span_id,
                   measurement_end_s=self._measurement_end, reason=reason)
        if self.step.stage is Stage.CALIBRATION:
            self.state = "closing_calibration"
        elif self.step.stage is Stage.GAME:
            self.terminal_reason = reason
            self._request("complete", None, now)
        elif self.step.stage is Stage.PREFLIGHT and self.plan[self._step_index + 1].stage is Stage.PREFLIGHT:
            self._request_step(self._step_index + 1, now)
        else:
            self._request("ready", None, now)

    def _calibration_result(self, now):
        try:
            self.calibration = calibrate(self._cal_rows, self._span, self.config)
        except CalibrationRejected as exc:
            self.failure_reason = str(exc)
        if self.calibration:
            self.calibration_id = f"{self.run_id}/{self._span.span_id}"
        slots = {}
        for row in sorted(self._cal_rows, key=lambda r: r.window.window_end_s):
            w = row.window
            slot = math.floor((w.window_end_s - self._span.onset_s - self.config.window_s)
                              / self.config.hop_s + 1e-8)
            slots.setdefault(slot, f"{w.source_segment_id}:{w.source_end_sample}")
        expected = math.ceil((self.config.calibration_s - self.config.window_s) / self.config.hop_s - 1e-8)
        self._emit("summary", event="calibration_result", span_id=self._span.span_id,
                   attempt=self._attempt, finalized_s=now, calibration_id=self.calibration_id,
                   accepted_feature_ids=list(slots.values()), accepted_slot_count=len(slots),
                   expected_slots=expected, coverage=len(slots) / expected,
                   result=asdict(self.calibration) if self.calibration else None,
                   reason=self.failure_reason)
        self._request("ready" if self.calibration else "retry", None, now)

    def tick(self, now_s=None, *, recording_identity=_UNCHECKED, guard_hold=False):
        if not self.attached:
            return
        now = self._now(now_s)
        if recording_identity is not _UNCHECKED and recording_identity != self.recording_identity:
            self._terminate("aborted", "recording_ended_or_replaced", now)
            return
        self._set_guard(guard_hold, now)
        if self.state == "running":
            if self._last_command and now - self._last_command["window_end_s"] > self.config.max_feedback_lag_s:
                self.on_gap("feature_timeout", now)
            threshold = (self._last_observed_s if self._last_observed_s is not None
                         else self._span.onset_s + self.config.window_s)
            if now - threshold > self.config.max_feedback_lag_s and not self._missing_reported:
                self._emit("quality", event="missing_estimates", span_id=self._span.span_id, time_s=now)
                self._missing_reported = True
            if now >= self._deadline:
                self._finish_stage(now, "time_limit")
        if self.state == "closing_calibration" and now >= self._deadline + self.config.max_feedback_lag_s:
            self._calibration_result(now)

    def _clear_control(self):
        self._last_command = self._round_ready_s = None
        if self._reset_control is not None:
            self._reset_control()

    def on_gap(self, reason, now_s=None):
        if not self.attached:
            return
        now = self._now(now_s)
        if self._hold != reason:
            self._emit("quality", event="hold", reason=reason, time_s=now,
                       span_id=self._span.span_id if self._span else None)
            self._hold = reason
        self._rearm_s = max(self._rearm_s, now)
        self._clear_control()

    def _set_guard(self, held, now):
        if bool(held) == self._guard:
            return
        self._guard = bool(held)
        if held:
            self.on_gap("guard_hold", now)
        else:
            self._emit("quality", event="guard_clear", time_s=now,
                       span_id=self._span.span_id if self._span else None)
            self._rearm_s = max(self._rearm_s, now)

    def consume_estimate(self, est, processed_s=None, *, guard_hold=False):
        if not self.attached:
            return None
        now = self._now(processed_s)
        w = to_protocol_window(est, self.config, now)
        if w.key in self._seen:
            self._emit("quality", event="duplicate_feature", source_segment_id=w.source_segment_id,
                       source_end_sample=w.source_end_sample, time_s=now)
            return None
        self._seen.add(w.key)
        spans = self._spans_at(now)
        annotated = _annotate(w, spans, self.config, self._anchors)
        active = self._span is not None and annotated.span_id == self._span.span_id
        prev = self._watermark
        newer = (prev is None or (w.key > prev.key and w.window_end_s > prev.window_end_s))
        # A malformed future endpoint must not move the watermark beyond genuine future data.
        trusted = _structural_anchor(w, self.config) and annotated.exclusion_reason != "segment_sample_time_mismatch"
        if newer and trusted:
            self._watermark = w
        if active and newer and trusted:
            self._set_guard(guard_hold, now)
            if self._missing_reported:
                self._emit("quality", event="estimates_resumed", span_id=annotated.span_id, time_s=now)
            self._missing_reported = False
            self._last_observed_s = now
        cal_open = (active and self.step.stage is Stage.CALIBRATION
                    and self.state in ("running", "closing_calibration")
                    and now <= self._deadline + self.config.max_feedback_lag_s)
        cal_ok = cal_open and annotated.feedback_valid and not guard_hold and not self._guard
        if cal_ok:
            self._cal_rows.append(annotated)
        mode_permits = (active and self.state == "running" and self.step.feedback_enabled
                        and now < self._deadline)
        live_reason = ""
        if not mode_permits:
            live_reason = "feedback_disabled"
        elif not newer:
            live_reason = "out_of_order"
        elif guard_hold or self._guard:
            live_reason = "guard_hold"
        elif not annotated.feedback_valid:
            live_reason = annotated.feedback_reason
        elif w.window_start_s < self._rearm_s - 1e-9:
            live_reason = "rearming_clean_window"
        elif self.step.stage is Stage.GAME and self._round_count and not self._round_open:
            live_reason = "between_rounds"
        gap = (prev is not None and self._span is not None and self._span.onset_s <= prev.window_end_s
               and (prev.source_segment_id != w.source_segment_id
                    or w.source_end_sample - prev.source_end_sample != self.config.hop_samples))
        if mode_permits and newer and trusted and gap:
            self.on_gap("source_gap", now)
            live_reason = "source_gap"
        if (mode_permits and newer and self._last_command is not None and not annotated.feedback_valid
                and (trusted or annotated.exclusion_reason in
                     ("source_time_in_future", "segment_sample_time_mismatch", "incomplete_window"))):
            self.on_gap(live_reason, now)
        if mode_permits and newer and self.step.stage is Stage.GAME and not self._round_open:
            self._round_ready_s = w.window_end_s if live_reason == "between_rounds" else None
        allowed = not live_reason
        command = self._apply_alpha(est) if allowed and self._apply_alpha is not None else None
        attempt = next((s.attempt for s in spans if s.span_id == annotated.span_id), None)
        fields = _feature_fields(annotated, attempt=attempt, channel=self.config.channel_mode,
                                 calibration=self.calibration, calibration_id=self.calibration_id)
        row = self._emit("feature", **fields, processing_context="gui", guard_hold=bool(guard_hold),
                         calibration_eligible=bool(cal_ok), live_control_permitted=allowed,
                         live_control_reason=live_reason, feedback_applied=command is not None,
                         requested_boost=command, boost_command=command)
        if command is not None:
            if self._hold:
                self._emit("quality", event="feedback_resumed", previous_reason=self._hold,
                           span_id=annotated.span_id, time_s=now)
            self._hold = ""
            self._last_command = row
        return row

    def request_pause_or_resume(self):
        if not self.attached or self.step is None or not self.step.feedback_enabled:
            return False
        now = self.clock()
        if self.state == "running":
            if now >= self._deadline:
                self.tick(now, guard_hold=self._guard)
                return False
            self.state, self._pause_since = "paused", now
            self._clear_control()
            self._emit("phase", event="pause", span_id=self._span.span_id, time_s=now)
        elif self.state == "paused":
            self._end_pause(now)
            self.state = "running"
        else:
            return False
        return True

    def _end_pause(self, now, *, ending=False):
        start = self._pause_since
        self._pause_since = None
        self._deadline += now - start
        pauses = self._span.pauses + (((start, now),) if now > start else ())
        self._span = replace(self._span, end_s=self._deadline, pauses=pauses)
        self._rearm_s = now
        self._emit("phase", event="pause_end" if ending else "resume", span_id=self._span.span_id, time_s=now,
                   scheduled_measurement_end_s=self._deadline)

    def finish(self):
        if self.state not in ("running", "paused") or not self.step.feedback_enabled:
            return False
        now = self.clock()
        if self.state == "paused":
            self._end_pause(now, ending=True)
        self._finish_stage(now, "manual_finish" if now < self._deadline else "time_limit")
        return True

    def stop(self, reason="user_stop", now_s=None):
        if self.state == "waiting_for_recording":
            self.reset()
            return True
        if not self.attached:
            return False
        self._terminate("aborted", str(reason), self._now(now_s))
        return True

    def _terminate(self, status, reason, now):
        if self._round_open:
            self._end_round(reason, now)
        self._close_scene(now)
        self._clear_control()
        self.pending = None
        self.attached = False
        self.state, self.terminal_reason = status, reason
        self.presentation = status
        self.generation += 1
        self._emit("run", event="end", status=status, reason=reason, time_s=now,
                   game_rounds=self._round_count)

    def reset(self):
        if self.attached:
            self.stop("reset")
        self.generation += 1
        self._initialize()

    def _end_round(self, reason, now):
        self._round_open = False
        self._emit("run", event="round_end", reason=reason, time_s=now,
                   round_index=self._round_count, seed=self._round_seed, score=self._round_score)

    def record_action(self, event: Mapping, recorded_sample=None, now_s=None):
        if not self.attached or self._span is None or not self._span.step.feedback_enabled:
            return
        kind = event.get("phase")
        now = self._now(event.get("mono_s", now_s))
        if kind == "ROUND_START" and self.step.stage is Stage.GAME:
            self._clear_control()
            self._rearm_s = now
            self._round_count += 1
            self._round_open = True
            self._round_seed, self._round_score = event.get("seed"), 0
            self._emit("run", event="round_start", span_id=self._span.span_id, time_s=now,
                       round_index=self._round_count, seed=self._round_seed)
        elif kind == "GAME_OVER" and self._round_open:
            self._round_score = event.get("score")
            self._end_round("game_over", now)
            self._clear_control()
        elif kind == "MILESTONE" and self._round_open and event.get("score") is not None:
            self._round_score = event["score"]
        elif kind == "JUMP":
            launch = event.get("action_kind") == "launch"
            feature = self._last_command if not launch else None
            if not launch and not self.physics_allowed:
                return
            self._emit("jump", action_kind="launch" if launch else "landing",
                       span_id=self._span.span_id, stage=self.step.stage.value,
                       time_s=now, recorded_sample_index=event.get("sample_index", recorded_sample),
                       feature_id=feature["feature_id"] if feature else None,
                       source_segment_id=feature["source_segment_id"] if feature else None,
                       source_end_sample=feature["source_end_sample"] if feature else None,
                       feature_recorded_end_sample=feature["recorded_end_sample"] if feature else None,
                       applied_boost=event.get("applied_boost"), jump_velocity=event.get("jump_velocity"),
                       platform_kind=event.get("platform_kind"),
                       spring_multiplier=event.get("spring_multiplier"),
                       round_index=self._round_count if self.step.stage is Stage.GAME else None)

    def set_round_score(self, score):
        if self._round_open:
            self._round_score = int(score)

    def freeze_protocol_snapshot(self):
        if not self._metadata:
            return {"protocol_rows": [], "protocol_metadata": {}}
        spans = self._spans_at(self.clock())
        run = dict(**self._metadata, status=self.state, reason=self.terminal_reason,
                   calibration_id=self.calibration_id,
                   calibration=asdict(self.calibration) if self.calibration else None,
                   spans=[asdict(s) for s in spans],
                   segment_anchors={str(key): asdict(w) for key, w in self._anchors.items()},
                   game_rounds=self._round_count)
        return deepcopy({"protocol_rows": self._rows, "protocol_metadata": {
            "schema_version": 1, "member": "doodle_protocol_v1.jsonl", "run_ids": [self.run_id],
            "runs": {self.run_id: _finite_tree(run)},
        }})


def annotate_tail_estimates(snapshot, estimates: Iterable, processed_s: float):
    """Annotate previously undelivered features on a detached run, never issuing a command."""
    output = deepcopy(snapshot)
    metadata = output.get("protocol_metadata") or {}
    run_ids = metadata.get("run_ids", [])
    if not run_ids:
        return output
    run_id = run_ids[-1]
    run = metadata["runs"][run_id]
    config = ProtocolConfig(**run["config"])
    spans = []
    for stored in run.get("spans", ()):
        step = dict(stored["step"])
        step["stage"] = Stage(step["stage"])
        spans.append(PhaseSpan(**{**stored, "step": StepSpec(**step)}))
    anchors = {int(key): AlphaWindow(**w) for key, w in run.get("segment_anchors", {}).items()}
    cal = CalibrationSummary(**run["calibration"]) if run.get("calibration") else None
    rows = output["protocol_rows"]
    own = [r for r in rows if r["protocol_run_id"] == run_id]
    attached_at = run["attachment_s"]
    ended_at = next((r["time_s"] for r in reversed(own)
                     if r["record_type"] == "run" and r.get("event") == "end"), math.inf)
    seen = {(r["source_segment_id"], r["source_end_sample"]) for r in own if r["record_type"] == "feature"}
    seq = max((r["row_seq"] for r in own), default=-1) + 1
    attempts = {span.span_id: span.attempt for span in spans}
    for est in estimates:
        w = to_protocol_window(est, config, processed_s)
        # Borrowed raw recordings may extend on both sides of the guided run.
        # Keep crossing windows with an in-run endpoint for exclusion diagnostics.
        if math.isfinite(w.window_end_s) and not attached_at <= w.window_end_s < ended_at:
            continue
        if w.key in seen:
            continue
        seen.add(w.key)
        annotated = _annotate(w, spans, config, anchors)
        # The worker cannot establish GUI delivery or live eligibility, even if
        # compression starts within the usual feedback freshness bound.
        annotated = replace(annotated, feedback_valid=False, feedback_reason="save_only")
        fields = _feature_fields(annotated, attempt=attempts.get(annotated.span_id),
                                 channel=config.channel_mode, calibration=cal,
                                 calibration_id=run.get("calibration_id"))
        rows.append(_finite_tree(dict(schema_version=1, protocol_run_id=run_id, row_seq=seq,
                    record_type="feature", **fields, processing_context="save_worker",
                    guard_hold=None, calibration_eligible=False, live_control_permitted=False,
                    live_control_reason="save_only", feedback_applied=False,
                    requested_boost=None, boost_command=None)))
        seq += 1
    return output
