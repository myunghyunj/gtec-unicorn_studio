#!/usr/bin/env python3
"""Thread-Safe Doodle Jump Session Tape & Unified `.gteg` v1.0 Archive Enricher.

Records structured game events, exact 25-sample-hop 10 Hz posterior alpha rows,
and ~20 Hz throttled game-state snapshots, enriching `.gteg` archives atomically
while preserving 17-channel raw EEG and sibling plugin manifest entries bit-for-bit.
Zero Qt / PySide6 dependencies.
"""

from __future__ import annotations

import contextlib
import copy
from collections import Counter
import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional
import weakref

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT / "src", _REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eeg_nf_dsp import (  # noqa: E402
    FS_HZ, HOP_SAMPLES, VALID_CHANNEL_MODES, WIN_SAMPLES,
    AlphaEstimate, CalibrationResult,
    compute_max_raw_ptp_uv_from_raw, count_dropout_resets_from_raw,
)
import gteg_format as _gteg_fmt  # noqa: E402
from gteg_format import (  # noqa: E402
    ALPHA_10HZ_COLUMNS, read_gteg, sanitize_for_json, write_gteg,
)
from .engine import (  # noqa: E402
    ENGINE_VERSION, WORLD_HEIGHT, WORLD_WIDTH, _utc_now_iso_ms,
)


from .protocol_analysis import PROTOCOL_MEMBER, index_rows, merge_metadata, merge_protocol


class GameSessionTape:
    """Thread-safe recorder of game events, 10 Hz alpha estimates, and ~20 Hz game states."""

    def __init__(self, *, state_hz: float = 20.0) -> None:
        if state_hz <= 0.0 or not math.isfinite(state_hz):
            raise ValueError(f"state_hz must be > 0, got {state_hz}")
        self._lock = threading.Lock()
        self._min_state_dt: float = 1.0 / float(state_hz)
        self._recording: bool = False
        self._start_mono_s: float | None = None
        self._event_id: int = 0
        self._events: list[dict[str, Any]] = []
        self._alpha_rows: list[list[float]] = []
        self._alpha_index_space: str | None = None  # "recorded" | "viewer" | None
        self._tape_seg_id: int = 0
        self._last_tracker_seg_id: int | None = None
        self._last_alpha_end_idx: int | None = None
        self._game_states: list[dict[str, Any]] = []
        self._last_state_mono_s: float | None = None
        self._game_manifest: dict[str, Any] = {}
        self._protocol_rows: dict[tuple[str, int], dict] = {}
        self._protocol_metadata: dict[str, Any] = {}

    @property
    def recording(self) -> bool:
        with self._lock:
            return self._recording

    def begin_recording(
        self,
        *,
        start_mono_s: float | None = None,
        game_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Start a fresh recording tape aligned to a ``RawRecorder`` session."""
        with self._lock:
            self._recording = True
            raw_start = float(start_mono_s) if start_mono_s is not None else float(time.monotonic())
            self._start_mono_s = raw_start if math.isfinite(raw_start) else float(time.monotonic())
            self._event_id = 0
            self._events.clear()
            self._alpha_rows.clear()
            self._alpha_index_space = None
            self._tape_seg_id = 0
            self._last_tracker_seg_id = None
            self._last_alpha_end_idx = None
            self._game_states.clear()
            self._protocol_rows.clear()
            self._protocol_metadata.clear()
            self._last_state_mono_s = None
            self._game_manifest = (
                sanitize_for_json(dict(game_metadata)) if game_metadata is not None else {}
            )

    def set_calibration(self, result: CalibrationResult | Mapping[str, Any]) -> None:
        """Store calibration summary inside ``game_manifest['calibration']``."""
        payload = (
            result.to_dict()
            if isinstance(result, CalibrationResult)
            else sanitize_for_json(dict(result))
        )
        with self._lock:
            self._game_manifest["calibration"] = payload

    def update_game_manifest(self, extra: Mapping[str, Any]) -> None:
        with self._lock:
            self._game_manifest.update(sanitize_for_json(dict(extra)))

    def record_event(
        self,
        phase: str,
        *,
        condition: str = "GAME",
        mono_s: float | None = None,
        wall_utc_iso: str | None = None,
        sample_index: int | None = None,
        detail: Any = "",
        block_index: int = 0,
        hardware_counter: float | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append one structured event dict while recording."""
        with self._lock:
            if not self._recording:
                return None
            self._event_id += 1
            raw_mono = float(mono_s) if mono_s is not None else float(time.monotonic())
            t_mono = raw_mono if math.isfinite(raw_mono) else float(time.monotonic())
            elapsed = (
                t_mono - self._start_mono_s
                if self._start_mono_s is not None and math.isfinite(self._start_mono_s)
                else 0.0
            )
            hw_cnt: float | None = None
            if hardware_counter is not None and not isinstance(hardware_counter, bool):
                hw_f = float(hardware_counter)
                if math.isfinite(hw_f):
                    hw_cnt = hw_f

            samp_idx: int | None = None
            if sample_index is not None and not isinstance(sample_index, bool):
                samp_idx = int(sample_index)

            ev: dict[str, Any] = {
                "event_id": self._event_id,
                "phase": str(phase),
                "condition": str(condition),
                "block_index": int(block_index) if not isinstance(block_index, bool) else 0,
                "scheduled_elapsed_s": None,
                "actual_elapsed_s": round(float(elapsed), 6),
                "mono_s": float(t_mono),
                "wall_utc_iso": str(wall_utc_iso) if wall_utc_iso else _utc_now_iso_ms(),
                "sample_index": samp_idx,
                "hardware_counter": hw_cnt,
                "cue_sound": "",
                "cue_speech": "",
                "detail": sanitize_for_json(detail),
            }
            if extra is not None:
                for k, v in extra.items():
                    if k not in ev:
                        ev[str(k)] = sanitize_for_json(v)
            self._events.append(ev)
            return copy.deepcopy(ev)

    def record_events(self, events: Sequence[Mapping[str, Any]]) -> None:
        """Record a batch of events produced by :class:`DoodleJumpEngine`."""
        for ev in events:
            extra_keys = {
                k: v for k, v in ev.items()
                if k not in {
                    "event_id", "phase", "condition", "block_index", "mono_s",
                    "wall_utc_iso", "sample_index", "hardware_counter", "detail",
                }
            }
            raw_blk = ev.get("block_index", 0)
            blk_idx = (
                int(raw_blk)
                if isinstance(raw_blk, (int, float))
                and not isinstance(raw_blk, bool)
                and math.isfinite(float(raw_blk))
                else 0
            )
            self.record_event(
                phase=str(ev.get("phase") or "GAME_EVENT"),
                condition=str(ev.get("condition") or "GAME"),
                mono_s=ev.get("mono_s"),
                wall_utc_iso=ev.get("wall_utc_iso"),
                sample_index=ev.get("sample_index"),
                detail=ev.get("detail", ""),
                block_index=blk_idx,
                hardware_counter=ev.get("hardware_counter"),
                extra=extra_keys if extra_keys else None,
            )

    def record_alpha_estimate(self, est: AlphaEstimate) -> None:
        """Record one 10 Hz posterior alpha estimate into ``alpha_10hz`` without mixing index spaces."""
        if not (
            math.isfinite(float(est.po7_uv2))
            or math.isfinite(float(est.oz_uv2))
            or math.isfinite(float(est.po8_uv2))
        ):
            return
        with self._lock:
            if not self._recording:
                return
            if est.recorded_sample_index is not None:
                if self._alpha_index_space == "viewer":
                    self._alpha_rows.clear()
                    self._tape_seg_id = 0
                    self._last_tracker_seg_id = None
                    self._last_alpha_end_idx = None
                self._alpha_index_space = "recorded"
                win_end = int(est.recorded_sample_index)
                win_start = (
                    int(est.recorded_window_start_sample_index)
                    if est.recorded_window_start_sample_index is not None
                    else int(win_end - (WIN_SAMPLES - 1))
                )
                # Exclude estimates whose 500-sample window started before recording began
                if win_start < 0 or win_end < (WIN_SAMPLES - 1) or (win_end - win_start) < (WIN_SAMPLES - 1):
                    return
            else:
                if self._alpha_index_space == "recorded":
                    # Never mix viewer-lifetime sample indices into a 0-based RawRecorder tape
                    # (e.g., frames arriving after RawRecorder.seal() before tape.end_recording()).
                    return
                self._alpha_index_space = "viewer"
                win_start = int(est.window_start_sample_index)
                win_end = int(est.window_end_sample_index)

            if (
                self._last_tracker_seg_id is None
                or est.segment_id != self._last_tracker_seg_id
                or self._last_alpha_end_idx is None
                or (win_end - self._last_alpha_end_idx) != HOP_SAMPLES
            ):
                self._tape_seg_id += 1
                delta = math.nan
            else:
                delta = float(win_end - self._last_alpha_end_idx)

            self._last_tracker_seg_id = est.segment_id
            self._last_alpha_end_idx = win_end
            mono_end = (
                float(est.window_end_mono_s)
                if math.isfinite(float(est.window_end_mono_s))
                else float(time.monotonic())
            )
            self._alpha_rows.append([
                float(self._tape_seg_id), float(win_start), float(win_end), delta,
                mono_end, float(est.po7_uv2), float(est.oz_uv2), float(est.po8_uv2),
            ])

    def record_game_state(
        self,
        state_snapshot: Mapping[str, Any],
        *,
        force: bool = False,
    ) -> bool:
        """Append a ~20 Hz throttled game-state snapshot for ``game_state.jsonl``."""
        with self._lock:
            if not self._recording:
                return False
            raw_mono = state_snapshot.get("mono_s")
            t_mono = (
                float(raw_mono)
                if raw_mono is not None
                and not isinstance(raw_mono, bool)
                and math.isfinite(float(raw_mono))
                else float(time.monotonic())
            )
            if (
                not force
                and self._last_state_mono_s is not None
                and (t_mono - self._last_state_mono_s) < self._min_state_dt
            ):
                return False
            self._last_state_mono_s = t_mono
            self._game_states.append(sanitize_for_json(dict(state_snapshot)))
            return True

    def record_protocol_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        """Freeze a guided run onto this raw tape; a borrowed tape may contain several runs."""
        with self._lock:
            if not self._recording:
                return
            incoming = index_rows(snapshot.get("protocol_rows", ()))
            for key, row in incoming.items():
                if key in self._protocol_rows and self._protocol_rows[key] != row:
                    raise ValueError(f"Conflicting Guided Demo record {key[0]}#{key[1]}")
            self._protocol_rows.update(incoming)
            self._protocol_metadata = merge_metadata(
                self._protocol_metadata, sanitize_for_json(snapshot.get("protocol_metadata", {}))
            )

    def _build_payload_locked(self) -> dict[str, Any]:
        alpha_arr = np.asarray(self._alpha_rows, dtype=np.float64) if self._alpha_rows else None
        return {
            **({"protocol_rows": copy.deepcopy(list(self._protocol_rows.values())),
                "protocol_metadata": copy.deepcopy(self._protocol_metadata)} if self._protocol_rows else {}),
            "events": copy.deepcopy(self._events),
            "alpha_10hz": alpha_arr,
            "game_state": copy.deepcopy(self._game_states),
            "game_manifest": copy.deepcopy(self._game_manifest),
        }

    def peek_payload(self) -> dict[str, Any]:
        """Return a deep copy of the current tape contents without stopping recording."""
        with self._lock:
            return self._build_payload_locked()

    def end_recording(self) -> dict[str, Any]:
        """Stop recording and return the finalized ``tape_payload`` for `.gteg` enrichment."""
        with self._lock:
            self._recording = False
            return self._build_payload_locked()


def enrich_gteg_with_game_session(
    gteg_path: Path | str,
    tape_payload: Mapping[str, Any],
    *,
    game_manifest: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically enrich an existing `.gteg` archive with game events, `alpha_10hz`,
    `game_state`, and `manifest["game"]` while preserving raw 17-ch EEG and sibling
    plugin manifest keys bit-for-bit with verified SHA-256 digests.
    """
    target = Path(gteg_path)
    lock_fn = getattr(_gteg_fmt, "acquire_gteg_lock", None)
    lock_ctx = lock_fn(target) if callable(lock_fn) else contextlib.nullcontext()
    with lock_ctx:
        return _enrich_gteg_with_game_session_locked(target, tape_payload, game_manifest=game_manifest)


def _row_fingerprint(row: Mapping, *, event: bool = False) -> str:
    contents = {k: v for k, v in row.items() if k != "event_id"} if event else row
    return json.dumps(contents, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _previously_saved(fingerprint: str, remaining: Counter) -> bool:
    # A retry can contain genuinely identical events. Match their multiplicity.
    if remaining[fingerprint]:
        remaining[fingerprint] -= 1
        return True
    return False


def _overlay_coverage(events, session):
    """Describe when Doodle observed the raw recording, including detach/remount gaps."""
    mounts = {"GAME_RECORD_START", "GAME_RECORD_ATTACH"}
    edges = sorted((e for e in events if isinstance(e.get("mono_s"), (float, int))
                    and (e.get("phase") in mounts and isinstance(e.get("next_recorded_sample"), int)
                         or e.get("phase") == "GAME_PLUGIN_UNMOUNT"
                         or (e.get("phase") == "GAME_RECORD_STOP" and e.get("detail") == "plugin_unmount"))),
                   key=lambda e: e["mono_s"])
    first = next((e for e in edges if e["phase"] in mounts), None)
    if first is None:
        return {}
    unavailable = []
    if first["phase"] == "GAME_RECORD_ATTACH" or first["next_recorded_sample"] > 0:
        unavailable.append({"reason": "before_plugin_attachment", "start_mono_s": session.manifest.get("start_mono_s"),
                            "end_mono_s": first["mono_s"], "recorded_start_sample": 0,
                            "recorded_end_sample_exclusive": first["next_recorded_sample"]})
    detached = None
    for event in edges:
        if event["phase"] not in mounts:
            detached = event
            continue
        if detached is not None:
            unavailable.append({"reason": "plugin_unmounted", "start_mono_s": detached["mono_s"],
                                "end_mono_s": event["mono_s"], "recorded_start_sample": (
                                    detached["sample_index"] + 1 if detached.get("sample_index") is not None else None),
                                "recorded_end_sample_exclusive": event["next_recorded_sample"]})
            detached = None
    if detached is not None:
        next_sample = detached["sample_index"] + 1 if detached.get("sample_index") is not None else 0
        if next_sample < session.sample_count:
            # The last frame receipt is not a software presentation-end timestamp.
            unavailable.append({"reason": "after_plugin_unmount", "start_mono_s": detached["mono_s"],
                                "end_mono_s": None, "recorded_start_sample": next_sample,
                                "recorded_end_sample_exclusive": session.sample_count})
    return {"capture_complete": not unavailable, "coverage_start_mono_s": first["mono_s"],
            "coverage_start_recorded_sample": first["next_recorded_sample"], "unavailable_intervals": unavailable}


def _enrich_gteg_with_game_session_locked(
    target: Path,
    tape_payload: Mapping[str, Any],
    *,
    game_manifest: Mapping[str, Any] | None = None,
) -> Path:
    session = read_gteg(target, verify_checksums=True)
    expected = tape_payload.get("expected_recording")
    if expected is not None:
        if not isinstance(expected, Mapping) or not expected or any(
            k not in {"start_mono_s", "created_utc_iso"} or v is None or session.manifest.get(k) != v
            for k, v in expected.items()
        ):
            raise ValueError("Raw recording identity changed; retained Doodle data belongs to another capture")

    # 1. Merge events
    merged_events: list[dict[str, Any]] = copy.deepcopy(session.events)
    next_id = (
        max(
            (
                int(ev["event_id"])
                for ev in merged_events
                if isinstance(ev.get("event_id"), (int, np.integer))
                and not isinstance(ev.get("event_id"), bool)
            ),
            default=0,
        )
        + 1
    )
    event_matches = Counter(_row_fingerprint(ev, event=True) for ev in merged_events)
    for raw_ev in (tape_payload.get("events") or []):
        if isinstance(raw_ev, Mapping):
            ev = sanitize_for_json(dict(raw_ev))
            ev.setdefault("block_index", 0)
            if _previously_saved(_row_fingerprint(ev, event=True), event_matches):
                continue
            ev["event_id"] = next_id
            next_id += 1
            merged_events.append(ev)

    # 2. Merge optional alpha_10hz (preserving pre-existing column layout if tape has no new rows)
    tape_alpha_raw = tape_payload.get("alpha_10hz")
    merged_alpha: np.ndarray | None = session.alpha_10hz
    used_new_alpha = False
    if tape_alpha_raw is not None:
        arr = np.asarray(tape_alpha_raw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0:
            if arr.shape[1] != len(ALPHA_10HZ_COLUMNS):
                raise ValueError(
                    f"tape_payload['alpha_10hz'] must have {len(ALPHA_10HZ_COLUMNS)} columns, "
                    f"got shape {arr.shape}"
                )
            n_rec = int(session.sample_count)
            in_bounds = (
                np.isfinite(arr[:, 1])
                & np.isfinite(arr[:, 2])
                & (arr[:, 1] >= 0.0)
                & (arr[:, 2] >= float(WIN_SAMPLES - 1))
                & (arr[:, 2] < float(n_rec))
                & (arr[:, 1] <= arr[:, 2])
                & ((arr[:, 2] - arr[:, 1]) >= float(WIN_SAMPLES - 1))
            )
            arr_bounded = np.array(arr[in_bounds], dtype=np.float64, copy=True)
            if arr_bounded.shape[0] > 0:
                if arr_bounded.shape[0] < arr.shape[0]:
                    orig_segs = arr_bounded[:, 0].copy()
                    norm_seg = 1
                    arr_bounded[0, 0] = float(norm_seg)
                    arr_bounded[0, 3] = math.nan
                    for k in range(1, int(arr_bounded.shape[0])):
                        d_end = int(round(arr_bounded[k, 2])) - int(round(arr_bounded[k - 1, 2]))
                        if orig_segs[k] != orig_segs[k - 1] or d_end != HOP_SAMPLES:
                            norm_seg += 1
                            arr_bounded[k, 0] = float(norm_seg)
                            arr_bounded[k, 3] = math.nan
                        else:
                            arr_bounded[k, 0] = float(norm_seg)
                            arr_bounded[k, 3] = float(HOP_SAMPLES)
                if merged_alpha is None or not len(merged_alpha):
                    merged_alpha = np.ascontiguousarray(arr_bounded)
                    used_new_alpha = True
                elif merged_alpha.dtype.names is None and tuple(session.alpha_10hz_columns or ()) == ALPHA_10HZ_COLUMNS:
                    # Preserve previously stored estimates and only append unseen recorded endpoints.
                    present = set(merged_alpha[:, 2])
                    extra = arr_bounded[[end not in present for end in arr_bounded[:, 2]]]
                    if len(extra):
                        combined = np.concatenate((merged_alpha, extra))
                        merged_alpha = combined[np.argsort(combined[:, 2], kind="stable")]
                # Preserve a legacy extended/structured alpha member in its native schema.

    # 3. Merge optional game_state.jsonl snapshots
    tape_states_raw = tape_payload.get("game_state")
    merged_game_state: list[dict[str, Any]] | None
    if tape_states_raw is not None:
        base_states = copy.deepcopy(session.game_state) if session.game_state else []
        state_matches = Counter(_row_fingerprint(st) for st in base_states)
        for st in tape_states_raw:
            if isinstance(st, Mapping):
                st_clean = sanitize_for_json(dict(st))
                s_idx = st_clean.get("sample_index")
                if isinstance(s_idx, int) and not isinstance(s_idx, bool):
                    if session.sample_count > 0:
                        st_clean["sample_index"] = max(0, min(int(session.sample_count) - 1, s_idx))
                    else:
                        st_clean["sample_index"] = None
                if not _previously_saved(_row_fingerprint(st_clean), state_matches):
                    base_states.append(st_clean)
        merged_game_state = base_states if base_states else session.game_state
    else:
        merged_game_state = session.game_state

    # 4. Preserve ALL existing manifest metadata & merge manifest["game"]
    reserved = {"format", "version", "sample_count", "optional_members", "sha256"}
    manifest_extra: dict[str, Any] = {
        k: copy.deepcopy(v) for k, v in session.manifest.items() if k not in reserved
    }
    if merged_alpha is not None:
        if used_new_alpha:
            manifest_extra["alpha_10hz_columns"] = list(ALPHA_10HZ_COLUMNS)
        elif merged_alpha.dtype.names is not None:
            manifest_extra["alpha_10hz_columns"] = list(merged_alpha.dtype.names)
        elif session.alpha_10hz_columns:
            manifest_extra["alpha_10hz_columns"] = list(session.alpha_10hz_columns)
    else:
        manifest_extra.pop("alpha_10hz_columns", None)

    merged_game_meta: dict[str, Any] = {
        "name": "Doodle Jump Neurofeedback",
        "engine_version": ENGINE_VERSION,
        "world_width": WORLD_WIDTH,
        "world_height": WORLD_HEIGHT,
        "scoring_contract": "lsl_oz.py_500samp_25hop_8_12hz_inclusive",
    }
    if isinstance(session.manifest.get("game"), Mapping):
        merged_game_meta.update(sanitize_for_json(dict(session.manifest["game"])))
    if isinstance(tape_payload.get("game_manifest"), Mapping):
        merged_game_meta = merge_metadata(merged_game_meta, sanitize_for_json(dict(tape_payload["game_manifest"])))
    if isinstance(game_manifest, Mapping):
        merged_game_meta = merge_metadata(merged_game_meta, sanitize_for_json(dict(game_manifest)))

    fs_raw = session.manifest.get("sample_rate_hz")
    fs_meta = (
        float(fs_raw)
        if isinstance(fs_raw, (int, float))
        and not isinstance(fs_raw, bool)
        and math.isfinite(float(fs_raw))
        and float(fs_raw) > 0.0
        else FS_HZ
    )

    if merged_game_state:
        scores: list[int] = []
        raw_ptps: list[float] = []
        last_ch_mode: str | None = None
        last_guard_mode: str | None = None
        last_sensitivity: str | None = None
        for s in merged_game_state:
            for skey in ("score", "best_score"):
                sv = s.get(skey)
                if isinstance(sv, (int, float)) and not isinstance(sv, bool) and math.isfinite(float(sv)):
                    scores.append(int(sv))
            rp = s.get("raw_ptp_uv")
            if isinstance(rp, (int, float)) and not isinstance(rp, bool) and math.isfinite(float(rp)) and float(rp) >= 0.0:
                raw_ptps.append(float(rp))
            if isinstance(s.get("channel_mode"), str) and s["channel_mode"]:
                last_ch_mode = s["channel_mode"]
            if isinstance(s.get("guard_mode"), str) and s["guard_mode"]:
                last_guard_mode = s["guard_mode"]
            if isinstance(s.get("sensitivity"), str) and s["sensitivity"]:
                last_sensitivity = s["sensitivity"]
        if scores:
            merged_game_meta.setdefault("peak_score", max(scores))
        if last_ch_mode:
            merged_game_meta.setdefault("channel_mode", last_ch_mode)
        if last_guard_mode:
            merged_game_meta.setdefault("guard_mode", last_guard_mode)
        if last_sensitivity:
            merged_game_meta.setdefault("sensitivity", last_sensitivity)
        if raw_ptps:
            merged_game_meta.setdefault("raw_ptp_uv", round(max(raw_ptps), 4))
        merged_game_meta["n_game_states"] = len(merged_game_state)

    if "raw_ptp_uv" not in merged_game_meta:
        ch_m = str(merged_game_meta.get("channel_mode") or "oz")
        calc_ptp = compute_max_raw_ptp_uv_from_raw(
            session.raw_eeg, fs_hz=fs_meta, channel_mode=ch_m if ch_m in VALID_CHANNEL_MODES else "oz"
        )
        if calc_ptp is not None:
            merged_game_meta["raw_ptp_uv"] = calc_ptp

    merged_game_meta.setdefault("dropout_resets", int(count_dropout_resets_from_raw(session.raw_eeg)))

    cal_obj = merged_game_meta.get("calibration")
    if isinstance(cal_obj, dict):
        cal_obj.setdefault("used_all_valid_fallback", False)
        merged_game_meta.setdefault("used_all_valid_fallback", bool(cal_obj["used_all_valid_fallback"]))

    merged_game_meta.update(_overlay_coverage(merged_events, session))
    extra_members = dict(session.extra_members or {})
    if tape_payload.get("protocol_rows"):
        blob, protocol_meta = merge_protocol(
            session, tape_payload["protocol_rows"], tape_payload.get("protocol_metadata", {})
        )
        extra_members[PROTOCOL_MEMBER] = blob
        merged_game_meta["protocol"] = protocol_meta
    manifest_extra["game"] = merged_game_meta
    if (merged_events == session.events and merged_game_state == session.game_state
            and merged_alpha is session.alpha_10hz and merged_game_meta == session.manifest.get("game")
            and extra_members == (session.extra_members or {})):
        return target

    extra_kw: dict[str, Any] = {}
    if getattr(session, "counters_u32", None) is not None:
        extra_kw["counters_u32"] = session.counters_u32
    if extra_members:
        extra_kw["extra_members"] = extra_members

    return write_gteg(
        target,
        raw_eeg=session.raw_eeg,
        timestamps=session.timestamps,
        events=merged_events,
        manifest_extra=manifest_extra,
        alpha_10hz=merged_alpha,
        game_state=merged_game_state,
        **extra_kw,
    )


def resolve_unique_gteg_path(path: Path | str) -> Path:
    """Return a non-clobbering sibling ``<stem>_001.gteg`` path when ``path`` already exists."""
    p = Path(path)
    if not os.path.lexists(p):
        return p
    for idx in range(1, 10_000):
        cand = p.with_name(f"{p.stem}_{idx:03d}{p.suffix}")
        if not os.path.lexists(cand):
            return cand
    return p.with_name(f"{p.stem}_{int(time.time() * 1000)}{p.suffix}")


def register_deferred_game_enricher(
    rec_ctrl: Any,
    recorder: Any,
    orig_stop: Any,
    payload: Mapping[str, Any],
    game_manifest: Mapping[str, Any],
    *,
    use_native_enricher: bool,
    on_enriched: Optional[Callable[[Path], None]] = None,
) -> None:
    """Register a pure-Python one-shot enricher surviving plugin unmount with ZERO Qt widget refs."""
    pay_p = copy.deepcopy(dict(payload))
    pay_m = copy.deepcopy(dict(game_manifest))

    if use_native_enricher and rec_ctrl is not None and callable(getattr(rec_ctrl, "register_post_save_enricher", None)):
        rc_ref = weakref.ref(rec_ctrl)
        done = [False]

        def _cleanup() -> None:
            rc = rc_ref()
            if rc is not None:
                unreg = getattr(rc, "unregister_post_save_enricher", None)
                if callable(unreg):
                    try:
                        unreg(_deferred_enrich)
                    except Exception:  # noqa: BLE001
                        pass
                if hasattr(rc, "recordingStarted"):
                    try:
                        rc.recordingStarted.disconnect(_cancel)
                    except (RuntimeError, TypeError):
                        pass

        def _cancel(*_a: Any) -> None:
            done[0] = True
            _cleanup()

        def _deferred_enrich(saved_path: Optional[Path | str]) -> Optional[Path]:
            if done[0]:
                return Path(saved_path) if saved_path is not None else None
            done[0] = True
            _cleanup()
            if saved_path is None:
                return None
            target = Path(saved_path)
            if not target.is_file():
                return target
            out_p = enrich_gteg_with_game_session(target, pay_p, game_manifest=pay_m)
            if callable(on_enriched):
                on_enriched(out_p)
            return out_p

        rec_ctrl.register_post_save_enricher(_deferred_enrich)
        if hasattr(rec_ctrl, "recordingStarted"):
            try:
                rec_ctrl.recordingStarted.connect(_cancel)
            except Exception:  # noqa: BLE001
                pass
    elif recorder is not None and callable(orig_stop):
        def _deferred_stop(path: Any = None, *, overwrite: bool = False) -> Optional[Path]:
            recorder.stop = orig_stop
            saved = orig_stop(path=path, overwrite=overwrite)
            if saved is not None and Path(saved).is_file():
                out_p = enrich_gteg_with_game_session(Path(saved), pay_p, game_manifest=pay_m)
                if callable(on_enriched):
                    on_enriched(out_p)
                return out_p
            return saved

        recorder.stop = _deferred_stop


__all__ = [
    "GameSessionTape",
    "enrich_gteg_with_game_session",
    "register_deferred_game_enricher",
    "resolve_unique_gteg_path",
]
