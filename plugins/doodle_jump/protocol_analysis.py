"""Read and summarize the optional Guided Demo ledger. No timers, UI or acquisition."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
import json
import math
from statistics import median
from typing import Any

from gteg_format import GtegSession, sanitize_for_json
from .protocol_core import AlphaWindow, AnnotatedWindow, ProtocolConfig, summarize_phase

PROTOCOL_MEMBER = "doodle_protocol_v1.jsonl"
ROW_TYPES = {"run", "phase", "feature", "quality", "jump", "summary"}
COVERAGE_POLICY = (
    "Signal summaries include clean recorded windows wholly within the measured span. "
    "Online coverage also requires timely processing. Feedback-active time requires an "
    "accepted boost command. Elapsed time credits only adjacent 25-sample hops in one "
    "source segment. The first estimate after a gap earns no time."
)


class UnsupportedProtocol(ValueError):
    """Leave unrecognized schema bytes untouched."""


def _finite(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _integer(value: Any) -> bool:
    return type(value) is int


def _row_key(row: Mapping[str, Any]) -> tuple[str, int]:
    if not isinstance(row, Mapping):
        raise ValueError("protocol row must be an object")
    version = row.get("schema_version")
    if not _integer(version) or version < 1:
        raise ValueError("invalid protocol schema_version")
    if version != 1:
        raise UnsupportedProtocol(f"Unsupported Guided Demo schema {version}")
    run, seq = row.get("protocol_run_id"), row.get("row_seq")
    if not isinstance(run, str) or not run or not _integer(seq) or seq < 0:
        raise ValueError("invalid protocol run or row sequence")
    if row.get("record_type") not in ROW_TYPES:
        raise ValueError(f"unknown Guided Demo record type in {run}#{seq}")
    if row.get("record_type") == "phase" and row.get("event") == "scene_presented":
        if row.get("presentation") not in {"calibration", "character_off", "character_on", "practice",
                                           "game", "ready", "retry", "complete"}:
            raise ValueError(f"unknown Guided Demo presentation in {run}#{seq}")
        if not _finite(row.get("acknowledged_onset_s")):
            raise ValueError(f"missing software presentation timestamp in {run}#{seq}")
    return run, seq


def index_rows(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, int], dict]:
    indexed = {}
    for raw in rows:
        row = sanitize_for_json(raw)
        key = _row_key(row)
        if key in indexed and row != indexed[key]:
            raise ValueError(f"Conflicting Guided Demo record {key[0]}#{key[1]}")
        indexed[key] = row
    return indexed


def encode_rows(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False) + "\n" for row in rows).encode("utf-8")


def _bad_number(token: str) -> None:
    raise ValueError(f"nonfinite protocol JSON number {token}")


def _strict_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        _bad_number(token)
    return number


def _decode(data: bytes) -> tuple[dict, ...]:
    raw = (json.loads(line, parse_constant=_bad_number, parse_float=_strict_float)
           for line in data.decode("utf-8").splitlines() if line.strip())
    return tuple(index_rows(raw).values())


def merge_metadata(previous: Mapping, update: Mapping) -> dict:
    merged = deepcopy(dict(previous))
    for key, value in update.items():
        if isinstance(merged.get(key), Mapping) and isinstance(value, Mapping):
            merged[key] = merge_metadata(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _config(metadata: Mapping) -> ProtocolConfig:
    config = metadata.get("config") or {}
    return ProtocolConfig(**{f.name: config[f.name] for f in fields(ProtocolConfig) if f.name in config})


def _annotated(row: Mapping) -> AnnotatedWindow | None:
    # Structurally invalid features remain in the ledger and exclusion counts.
    for key in ("source_segment_id", "source_start_sample", "source_end_sample"):
        if not _integer(row.get(key)):
            return None
    for key in ("window_start_s", "window_end_s", "processed_s"):
        if not _finite(row.get(key)):
            return None
    win = AlphaWindow(
        row["source_segment_id"], row["source_start_sample"], row["source_end_sample"],
        row["window_start_s"], row["window_end_s"], row["processed_s"], row.get("power_uv2"),
        row.get("clean") is True, row.get("recorded_start_sample"), row.get("recorded_end_sample"),
        row.get("quality_reason", ""), row.get("frame_received_s"),
    )
    return AnnotatedWindow(win, row.get("span_id"), row.get("step_id"), row.get("stage"),
                           row.get("condition"), row.get("cycle"), row.get("analysis_valid") is True,
                           row.get("feedback_valid") is True, row.get("exclusion_reason") or "",
                           row.get("feedback_reason") or "")


def _eligible_intervals(phase: Mapping, config: ProtocolConfig) -> list[tuple[float, float]]:
    start = phase["acknowledged_onset_s"]
    stop = phase["measurement_end_s"]
    intervals = []
    for pause_start, pause_stop in sorted(phase.get("pauses") or ()):
        if pause_stop <= start or pause_start >= stop:
            continue
        if start + config.window_s < pause_start:
            intervals.append((start + config.window_s, pause_start))
        start = max(start, pause_stop)
    if start + config.window_s < stop:
        intervals.append((start + config.window_s, stop))
    return intervals


def _recorded_support_available(window: AlphaWindow, run: Mapping) -> bool:
    start = run.get("coverage_start_mono_s")
    if _finite(start) and window.window_start_s < start:
        return False
    first_sample = run.get("coverage_start_recorded_sample")
    if _integer(first_sample) and _integer(window.recorded_start_sample) and window.recorded_start_sample < first_sample:
        return False
    for gap in run.get("unavailable_intervals") or ():
        if not isinstance(gap, Mapping):
            continue
        begin, end = gap.get("start_mono_s"), gap.get("end_mono_s")
        if _finite(begin) and _finite(end) and window.window_end_s >= begin and window.window_start_s < end:
            return False
        left, right = gap.get("recorded_start_sample"), gap.get("recorded_end_sample_exclusive")
        if (all(_integer(v) for v in (left, right, window.recorded_start_sample, window.recorded_end_sample))
                and window.recorded_end_sample >= left and window.recorded_start_sample < right):
            return False
    return True


def _phase_summary(phase: dict, raw: list[dict], config: ProtocolConfig, calibration: Mapping, run: Mapping) -> dict:
    start = phase["acknowledged_onset_s"]
    end = phase.get("actual_presentation_end_s")
    measurement_end = phase.get("measurement_end_s")
    if not _finite(measurement_end):
        scheduled = phase.get("scheduled_measurement_end_s")
        last_observed = max((row["window_end_s"] for row in raw if _finite(row.get("window_end_s"))),
                            default=start)
        observed_end = end if _finite(end) else last_observed
        measurement_end = min(scheduled, observed_end) if _finite(scheduled) else observed_end
    if _finite(end):
        measurement_end = min(measurement_end, end)
    phase = dict(phase, measurement_end_s=measurement_end)
    intervals = _eligible_intervals(phase, config)
    expected = sum(math.ceil((right - left) / config.hop_s - 1e-8) for left, right in intervals)
    # A partial three-second probe has only one second of observable endpoint slots,
    # but the planned ten-second condition still expects eight seconds of slots.
    fixed_duration = {"calibration": config.calibration_s, "preflight": config.preflight_condition_s}.get(phase["stage"])
    planned_slots = (max(0, math.ceil((fixed_duration - config.window_s) / config.hop_s - 1e-8))
                     if fixed_duration is not None else None)
    timing_complete = (_finite(end) and fixed_duration is not None
                       and measurement_end >= start + fixed_duration - 1e-8)
    annotated = []
    actions = []
    powers = []
    valid_slots, online_slots = set(), set()
    excluded, feedback_excluded = Counter(), Counter()
    seen = set()
    for row in sorted(raw, key=lambda r: r["row_seq"]):
        item = _annotated(row)
        if item is None:
            excluded[row.get("exclusion_reason") or "unusable_feature_coordinates"] += 1
            continue
        if item.window.key in seen:
            continue
        seen.add(item.window.key)
        slot = None
        for idx, (left, right) in enumerate(intervals):
            # Close provisional GUI admission against the realized half-open measurement.
            # A Finish click can share its clock value with an already-applied feature.
            if (left - 1e-8 <= item.window.window_end_s < right
                    and item.window.window_start_s >= left - config.window_s - 1e-8):
                slot = idx, math.floor((item.window.window_end_s - left) / config.hop_s + 1e-8)
                break
        if item.analysis_valid:
            reason = ""
            if slot is None:
                reason = "outside_realized_measurement"
            elif not _recorded_support_available(item.window, run):
                reason = "unavailable_capture_interval"
            if reason:
                item = replace(item, analysis_valid=False, feedback_valid=False,
                               exclusion_reason=reason, feedback_reason=reason)
        annotated.append(item)
        command = item.feedback_valid and row.get("live_control_permitted") is True and _finite(row.get("boost_command"))
        actions.append(replace(item, feedback_valid=command))
        if not item.analysis_valid:
            excluded[item.exclusion_reason or "excluded"] += 1
        if not item.feedback_valid:
            feedback_excluded[item.feedback_reason or "excluded"] += 1
        if item.analysis_valid and _finite(item.window.power_uv2):
            powers.append(item.window.power_uv2)
            valid_slots.add(slot)
            if item.feedback_valid:
                online_slots.add(slot)
    target = calibration.get("target_uv2")
    target = target if _finite(target) and target > 0 else None
    clean = summarize_phase(annotated, phase["span_id"], config, target_uv2=target)
    active = summarize_phase(actions, phase["span_id"], config, require_online=True)
    return {
        **{k: phase.get(k) for k in ("span_id", "stage", "condition", "cycle", "attempt",
                                    "acknowledged_onset_s", "measurement_end_s",
                                    "scheduled_measurement_end_s", "actual_presentation_end_s")},
        "presentation_duration_s": max(0, end - start) if _finite(end) else None,
        "measured_duration_s": max(0.0, measurement_end - start),
        "eligible_slots": expected, "observed_eligible_slots": expected, "planned_eligible_slots": planned_slots,
        "timing_complete": timing_complete if fixed_duration is not None else None,
        "clean_fraction_of_plan": len(valid_slots) / planned_slots if planned_slots else None,
        "online_fraction_of_plan": len(online_slots) / planned_slots if planned_slots else None,
        "clean_slots": len(valid_slots), "online_slots": len(online_slots),
        "clean_coverage": len(valid_slots) / expected if expected else None,
        "online_coverage": len(online_slots) / expected if expected else None,
        "exclusions": dict(excluded), "feedback_exclusions": dict(feedback_excluded),
        "median_power_uv2": median(powers) if powers else None, "median_log_power": clean.median_log_power,
        "baseline_uv2": calibration.get("baseline_uv2"), "target_uv2": target,
        "signal_valid_time_s": clean.valid_hop_time_s, "feedback_active_time_s": active.valid_hop_time_s,
        "above_target_time_s": clean.above_target_time_s if target is not None and clean.valid_hop_time_s else None,
        "above_target_fraction": clean.above_target_fraction,
    }


def summarize_run(rows: Iterable[dict], metadata: Mapping) -> dict:
    """Compute deterministic span and within-person summaries from one recorded run."""
    config = _config(metadata)
    phases: dict[str, dict] = {}
    calibrations = {}
    features: dict[str, list] = defaultdict(list)
    rounds_started = 0
    scores = []
    for row in rows:
        kind, event = row["record_type"], row.get("event")
        span = row.get("span_id")
        if kind == "phase" and span and event in ("scene_presented", "phase_end"):
            if row.get("stage") in {"calibration", "preflight", "practice", "game"} and row.get("step_id"):
                phases[span] = {**phases.get(span, {}), **row}
        if kind == "phase" and span in phases and event == "measurement_end":
            phases[span]["measurement_end_s"] = row.get("measurement_end_s")
        if kind == "summary" and event == "calibration_result":
            calibrations[span] = row.get("result") or {}
        if kind == "feature" and span:
            features[span].append(row)
        if event == "round_start":
            rounds_started += 1
        if event == "round_end" and _finite(row.get("score")):
            scores.append(row["score"])
    cal = metadata.get("calibration") or {}
    summaries = [
        _phase_summary(phase, features[span], config, calibrations.get(span, {}) if phase["stage"] == "calibration" else cal,
                       metadata)
        for span, phase in phases.items() if _finite(phase.get("acknowledged_onset_s"))
    ]
    by_condition = {(s["cycle"], s["condition"]): s for s in summaries if s["stage"] == "preflight"}
    pairs = []
    for cycle in range(1, config.preflight_cycles + 1):
        off = by_condition.get((cycle, "character_off"), {})
        on = by_condition.get((cycle, "character_on"), {})
        a, b = off.get("median_log_power"), on.get("median_log_power")
        if not off or not on:
            status = "missing_condition"
        elif not (off["timing_complete"] and on["timing_complete"]):
            status = "incomplete_condition"
        elif a is None or b is None:
            status = "insufficient_data"
        else:
            status = "complete"
        pairs.append({
            "cycle": cycle, "status": status,
            "median_log_power_on_minus_off": b - a if status == "complete" else None,
            "off_coverage": off.get("clean_fraction_of_plan"), "on_coverage": on.get("clean_fraction_of_plan"),
        })
    source = dict(metadata.get("source") or {})
    human_source = (
        source.get("source_mode") == "live_bluetooth" and source.get("acquisition_source") == "live_bluetooth"
        and source.get("test_signal") is False
        and not source.get("is_replay") and not source.get("derived_from_replay")
    )
    return {
        "run_status": metadata.get("status"),
        **{key: metadata.get(key) for key in ("capture_complete", "coverage_start_mono_s",
                                               "coverage_start_recorded_sample", "unavailable_intervals")},
        "phases": summaries, "preflight_pairs": pairs,
        "game": {"round_count": rounds_started, "peak_score": max(scores, default=None)},
        "source": source, "eligible_source_for_human_analysis": human_source,
    }


def _recorded_bounds(rows: Iterable[dict], sample_count: int) -> None:
    for row in rows:
        if row["record_type"] != "feature":
            continue
        start, end = row.get("recorded_start_sample"), row.get("recorded_end_sample")
        if start is None and end is None and not row.get("analysis_valid"):
            continue
        # A window straddling recording start may have an endpoint, but no recorded start.
        if start is None and not row.get("analysis_valid") and _integer(end) and 0 <= end < sample_count:
            continue
        if not (_integer(start) and _integer(end) and 0 <= start <= end < sample_count):
            raise ValueError(f"Recorded feature outside raw capture: {_row_key(row)}")
        if row.get("analysis_valid") and (end - start != 499 or not _finite(row.get("power_uv2"))):
            raise ValueError(f"Invalid accepted Guided Demo window: {_row_key(row)}")


@dataclass(frozen=True)
class ProtocolArchive:
    status: str
    metadata: dict = field(default_factory=dict)
    rows: tuple[dict, ...] = ()
    summaries: dict = field(default_factory=dict)
    message: str = ""


def _group_runs(rows: Iterable[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["protocol_run_id"]].append(row)
    return groups


def _archive_source(session: GtegSession, run: Mapping) -> dict:
    # A replay-derived re-export retains original acquisition and adds its own provenance.
    source = dict(run.get("source") or {})
    for key in ("source_mode", "acquisition_source", "test_signal", "derived_from_replay", "is_replay"):
        if key in session.manifest:
            source[key] = session.manifest[key]
    return source


def _update_archived_run(session, run, rows):
    """Separate a cut recording from a run that ended early with its raw data intact."""
    run["source"] = _archive_source(session, run)
    start_row = next((r for r in rows if r["record_type"] == "run" and r.get("event") == "start"), {})
    for key in ("run_start_mono_s", "attachment_s", "attachment_recorded_sample", "capture_complete",
                "coverage_start_mono_s", "coverage_start_recorded_sample", "unavailable_intervals"):
        if key in start_row and run.get(key) is None:
            run[key] = deepcopy(start_row[key])
    attachment = run.get("attachment_s")
    recorded_start = run.get("coverage_start_recorded_sample")
    start = run.get("coverage_start_mono_s")
    if not _finite(start) and _finite(attachment):
        start = attachment
    if recorded_start is None and start == attachment:
        recorded_start = run.get("attachment_recorded_sample")

    # Imports may keep an earlier run/scene onset even when the capture begins later.
    onsets = [r["acknowledged_onset_s"] for r in rows if r.get("event") == "scene_presented"
              and r.get("stage") and _finite(r.get("acknowledged_onset_s"))]
    if _finite(run.get("run_start_mono_s")):
        onsets.append(run["run_start_mono_s"])
    run_start = min(onsets, default=None)
    raw_start = session.manifest.get("start_mono_s")
    if _finite(raw_start) and run_start is not None and raw_start > run_start and (
        not _finite(start) or raw_start > start
    ):
        start, recorded_start = raw_start, 0

    complete = run.get("capture_complete")
    missing = deepcopy(run.get("unavailable_intervals"))
    if run_start is not None and _finite(start) and run_start < start:
        missing = list(missing or ())
        if not any(isinstance(gap, Mapping) and gap.get("start_mono_s") == run_start
                   and gap.get("end_mono_s") == start for gap in missing):
            missing.append({"reason": "missing_run_prefix", "start_mono_s": run_start, "end_mono_s": start})
    if missing:
        complete = False
    run.update(capture_complete=complete, coverage_start_mono_s=start, coverage_start_recorded_sample=recorded_start,
               unavailable_intervals=missing)
    run["summary"] = summarize_run(rows, run)


def read_protocol(session: GtegSession) -> ProtocolArchive:
    """Read an optional extension; legacy and unsupported archives remain replayable."""
    meta = (session.manifest.get("game") or {}).get("protocol")
    blob = (session.extra_members or {}).get(PROTOCOL_MEMBER)
    if blob is None and meta is None:
        return ProtocolArchive("absent")
    try:
        if meta is not None and not isinstance(meta, dict):
            raise ValueError("Invalid protocol metadata")
        if meta and meta.get("schema_version") != 1:
            raise UnsupportedProtocol(f"Unsupported Guided Demo schema {meta.get('schema_version')}")
        if blob is None:
            raise ValueError("Guided Demo member missing")
        rows = _decode(blob)
        _recorded_bounds(rows, session.sample_count)
        meta = deepcopy(meta or {})
        runs = meta.setdefault("runs", {})
        summaries = {}
        for run_id, group in _group_runs(rows).items():
            run = runs.setdefault(run_id, {})
            _update_archived_run(session, run, group)
            summaries[run_id] = run["summary"]
        return ProtocolArchive("available", meta, rows, summaries)
    except UnsupportedProtocol as exc:
        return ProtocolArchive("unsupported", message=str(exc))
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return ProtocolArchive("invalid", message=str(exc))


def merge_protocol(session: GtegSession, rows: Iterable[Mapping], metadata: Mapping) -> tuple[bytes, dict]:
    """Merge inside the existing archive transaction. An identity collision never overwrites data."""
    current = read_protocol(session)
    if current.status not in ("absent", "available"):
        raise ValueError(current.message)
    incoming = index_rows(rows)
    merged = index_rows((*current.rows, *incoming.values()))
    _recorded_bounds(merged.values(), session.sample_count)
    result = merge_metadata(current.metadata, metadata)
    if result.get("schema_version", 1) != 1:
        raise UnsupportedProtocol("Cannot merge unsupported Guided Demo metadata")
    groups = _group_runs(merged.values())
    runs = result.setdefault("runs", {})
    for run_id, group in groups.items():
        info = runs.setdefault(run_id, {})
        previous = current.metadata.get("runs", {}).get(run_id, {})
        if previous.get("capture_complete") is False:
            # New ledger rows cannot supply raw data that were absent from this capture.
            info["capture_complete"] = False
            gaps = list(previous.get("unavailable_intervals") or ())
            for gap in info.get("unavailable_intervals") or ():
                if gap not in gaps:
                    gaps.append(gap)
            info["unavailable_intervals"] = gaps or None
            for key in ("coverage_start_mono_s", "coverage_start_recorded_sample"):
                if previous.get(key) is not None:
                    info[key] = previous[key]
        _update_archived_run(session, info, group)
    result.update(schema_version=1, member=PROTOCOL_MEMBER, run_ids=list(groups), coverage_policy=COVERAGE_POLICY)
    return encode_rows(merged.values()), result


def summary_text(snapshot: Mapping) -> str:
    """Operator-facing lines for the most recent run, derived from its immutable ledger."""
    groups = _group_runs(snapshot.get("protocol_rows", ()))
    if not groups:
        return "No guided measurements recorded."
    run_id = next(reversed(groups))
    info = snapshot.get("protocol_metadata", {}).get("runs", {}).get(run_id, {})
    result = summarize_run(groups[run_id], info)
    source = result["source"].get("acquisition_source") or result["source"].get("source_mode")
    lines = [f"Recording source: {source}"] if source else []
    for phase in result["phases"]:
        coverage, power = phase["clean_coverage"], phase["median_power_uv2"]
        label = phase["stage"].capitalize()
        if phase["stage"] == "preflight":
            label = f"Probe {phase['cycle']} {str(phase['condition']).removeprefix('character_').upper()}"
        if phase["timing_complete"] is False:
            coverage = phase["clean_fraction_of_plan"]
            label += " (partial)"
        cov = f"{coverage:.0%}" if coverage is not None else "unavailable"
        power_text = f"{power:.2f} µV²" if power is not None else "unavailable"
        lines.append(f"{label}: clean coverage {cov}, median alpha {power_text}")
    if any(phase["stage"] == "preflight" for phase in result["phases"]):
        pairs = [p["median_log_power_on_minus_off"] for p in result["preflight_pairs"]]
        lines.append("ON − OFF median log power by probe: " + ", ".join(
            f"{v:+.2f}" if v is not None else "unavailable" for v in pairs))
    game = result["game"]
    score = game["peak_score"] if game["peak_score"] is not None else "unavailable"
    lines.append(f"Gameplay: {game['round_count']} rounds, peak score {score}")
    return "\n".join(lines)
