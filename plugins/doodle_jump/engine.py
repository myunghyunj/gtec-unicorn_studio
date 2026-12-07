#!/usr/bin/env python3
"""Deterministic Seeded Doodle Jump Neurofeedback Physics Engine.

Pure Python game world & 60 Hz physics coupled to 10 Hz posterior alpha estimates
(`eeg_nf_dsp.AlphaEstimate`) and dry-cap artifact status (`eeg_nf_dsp.ArtifactStatus`).
Zero Qt / PySide6 dependencies.
"""

from __future__ import annotations

import datetime as dt
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT / "src", _REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eeg_nf_dsp import (  # noqa: E402
    DEFAULT_BASELINE_UV2,
    VALID_CHANNEL_MODES,
    VALID_GUARD_MODES,
    AlphaEstimate,
    ArtifactStatus,
    CalibrationResult,
)
from gteg_format import sanitize_for_json  # noqa: E402

if __package__:
    from .protocol import (
        ANCHOR_LOW_RADIUS,
        TRIAL_DURATION_S,
        VALID_TRIAL_CONDITIONS,
        anchors_from_baseline_and_sensitivity,
        button_label_for_condition,
        classify_ring_zone,
        compute_normalized_radius,
        compute_ring_target_boost,
        ring_band_uv2,
        sanitize_anchors,
    )
else:
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from protocol import (  # type: ignore[no-redef]
        ANCHOR_LOW_RADIUS,
        TRIAL_DURATION_S,
        VALID_TRIAL_CONDITIONS,
        anchors_from_baseline_and_sensitivity,
        button_label_for_condition,
        classify_ring_zone,
        compute_normalized_radius,
        compute_ring_target_boost,
        ring_band_uv2,
        sanitize_anchors,
    )

# ---------------------------------------------------------------------------
# Doodle Jump World & Neurofeedback Physics Constants
# ---------------------------------------------------------------------------

WORLD_WIDTH: float = 420.0
WORLD_HEIGHT: float = 640.0

GRAVITY: float = 1280.0
BASE_JUMP_VY: float = 540.0
SPRING_MULTIPLIER: float = 1.45
ALPHA_BOOST_SCALE: float = 0.52
ALPHA_UPDRAFT_THRESHOLD: float = 0.45
ALPHA_UPDRAFT_MAX_REDUCTION: float = 0.28
ALPHA_RATIO_FLOOR: float = 0.85
ALPHA_RATIO_SPAN: float = 0.70
ALPHA_EMA_WEIGHT: float = 0.28
PLAYER_WIDTH: float = 36.0
PLAYER_HEIGHT: float = 36.0
PLAYER_MOVE_SPEED: float = 300.0
MILESTONE_STEP: int = 500

VALID_SENSITIVITY_PRESETS: tuple[str, str, str] = ("easy", "balanced", "challenge")
SENSITIVITY_PRESETS: dict[str, tuple[float, float]] = {
    "easy": (0.80, 0.50),       # full boost at 1.30x baseline
    "balanced": (0.85, 0.70),   # default; full boost at 1.55x baseline
    "challenge": (0.95, 0.95),  # full boost at 1.90x baseline
}
ENGINE_VERSION: str = "1.2.1"
RING_RADIUS_EMA_WEIGHT: float = 0.36


def _utc_now_iso_ms() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Platform:
    """Single Doodle Jump platform in upward-Y world coordinates."""

    id: int
    x: float
    y: float
    width: float
    kind: str = "normal"  # "normal" | "moving" | "spring"
    vx: float = 0.0
    spring_triggered: bool = False


class DoodleJumpEngine:
    """Deterministic seeded 60 Hz Doodle Jump physics coupled to posterior 8–12 Hz alpha."""

    def __init__(
        self,
        *,
        seed: int = 2026,
        world_width: float = WORLD_WIDTH,
        world_height: float = WORLD_HEIGHT,
        channel_mode: str = "oz",
        baseline_uv2: float = DEFAULT_BASELINE_UV2,
        target_uv2: float | None = None,
        sensitivity: str = "balanced",
    ) -> None:
        if not math.isfinite(float(world_width)) or float(world_width) <= 0.0:
            raise ValueError(f"world_width must be finite and > 0, got {world_width}")
        if not math.isfinite(float(world_height)) or float(world_height) <= 0.0:
            raise ValueError(f"world_height must be finite and > 0, got {world_height}")
        if not math.isfinite(float(baseline_uv2)) or float(baseline_uv2) <= 0.0:
            raise ValueError(f"baseline_uv2 must be finite and > 0, got {baseline_uv2}")
        if channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(
                f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}"
            )
        if sensitivity not in VALID_SENSITIVITY_PRESETS:
            raise ValueError(
                f"sensitivity must be one of {VALID_SENSITIVITY_PRESETS}, got {sensitivity!r}"
            )
        self._base_seed: int = int(seed)
        self._active_seed: int = int(seed)
        self._world_width: float = float(world_width)
        self._world_height: float = float(world_height)
        self._channel_mode: str = channel_mode
        self._sensitivity: str = sensitivity
        self._ratio_low: float
        self._ratio_span: float
        self._ratio_low, self._ratio_span = SENSITIVITY_PRESETS[sensitivity]
        self._baseline_uv2: float = float(max(baseline_uv2, 1e-6))
        self._target_uv2: float = (
            float(target_uv2)
            if target_uv2 is not None and math.isfinite(target_uv2) and target_uv2 > 0.0
            else float(self._baseline_uv2 * 1.25)
        )
        self._calibration: CalibrationResult | None = None
        self._mode_baselines: dict[str, tuple[float, float, CalibrationResult | None]] = {
            self._channel_mode: (self._baseline_uv2, self._target_uv2, None),
        }

        self._rng: random.Random = random.Random(self._base_seed)
        self._state: str = "idle"
        self._round_index: int = 0
        self._score: int = 0
        self._best_score: int = 0
        self._next_milestone: int = MILESTONE_STEP

        self._player_x: float = self._world_width * 0.5
        self._player_y: float = 40.0
        self._start_y: float = 40.0
        self._player_vx: float = 0.0
        self._player_vy: float = 0.0
        self._facing: int = 0
        self._camera_y: float = 0.0

        self._platforms: list[Platform] = []
        self._next_platform_id: int = 1
        self._highest_platform_y: float = 40.0
        self._last_was_spring: bool = False

        # Live neurofeedback & safety state
        self._boost_u: float = 0.0
        self._aura_level: float = 0.0
        self._latest_alpha_uv2: float | None = None
        self._latest_alpha_ratio: float | None = None
        self._latest_po7_uv2: float | None = None
        self._latest_oz_uv2: float | None = None
        self._latest_po8_uv2: float | None = None
        self._guard_mode: str = "dry_cap"
        self._latest_ac_ptp_uv: float | None = None
        self._latest_raw_ptp_uv: float | None = None
        self._signal_ok: bool = True
        self._pause_reason: str = ""
        self._tilt_deg: float = 0.0
        self._tilt_steer: float = 0.0

        # Concentric target ring (`동심원`) state & unlimited Without-Aid / With-Aid trial state
        self._p_low_uv2: float = DEFAULT_BASELINE_UV2 * 0.72
        self._p_high_uv2: float = DEFAULT_BASELINE_UV2 * 2.80
        self._ring_in_uv2: float = DEFAULT_BASELINE_UV2 * 1.15
        self._ring_out_uv2: float = DEFAULT_BASELINE_UV2 * 2.25
        self._custom_anchors: dict[str, tuple[float, float]] = {}
        self._sync_concentric_anchors()
        self._ring_radius_norm: float = ANCHOR_LOW_RADIUS
        self._ring_radius_initialized: bool = False
        self._ring_zone: str = "under"

        self._trial_mode: str = "free"  # "free" | "without_aid" | "with_aid"
        self._aid_visible: bool = True
        self._trial_button_label: str = ""
        self._trial_participant_id: str = "P1"
        self._trial_condition_attempt: int = 0
        self._trial_press_index: int = 0
        self._trial_target_s: float = TRIAL_DURATION_S
        self._trial_elapsed_s: float = 0.0
        self._trial_in_zone_s: float = 0.0
        self._trial_under_s: float = 0.0
        self._trial_overshoot_s: float = 0.0
        self._trial_boost_s: float = 0.0
        self._trial_hold_s: float = 0.0
        self._trial_hold_count: int = 0
        self._trial_jump_count: int = 0
        self._trial_boost_pulses: int = 0
        self._trial_boost_intervals: list[list[float]] = []
        self._trial_boost_open_start: float | None = None
        self._trial_alpha_samples: list[float] = []
        self._trial_radius_samples: list[float] = []
        self._trial_started_mono_s: float = 0.0
        self._trial_started_utc_iso: str = ""
        self._last_completed_trial_summary: dict[str, Any] | None = None

        # Pre-populate initial idle world preview
        self._reset_world(self._base_seed)

    # --- Public read-only properties ---

    @property
    def state(self) -> str:
        return self._state

    @property
    def round_index(self) -> int:
        return self._round_index

    @property
    def seed(self) -> int:
        return self._active_seed

    @property
    def score(self) -> int:
        return self._score

    @property
    def best_score(self) -> int:
        return self._best_score

    @property
    def world_width(self) -> float:
        return self._world_width

    @property
    def world_height(self) -> float:
        return self._world_height

    @property
    def player_x(self) -> float:
        return self._player_x

    @property
    def player_y(self) -> float:
        return self._player_y

    @property
    def player_vx(self) -> float:
        return self._player_vx

    @property
    def player_vy(self) -> float:
        return self._player_vy

    @property
    def facing(self) -> int:
        return self._facing

    @property
    def camera_y(self) -> float:
        return self._camera_y

    @property
    def platforms(self) -> list[Platform]:
        return list(self._platforms)

    @property
    def boost_u(self) -> float:
        return self._boost_u

    @property
    def aura_level(self) -> float:
        return self._aura_level

    @property
    def baseline_uv2(self) -> float:
        return self._baseline_uv2

    @property
    def target_uv2(self) -> float:
        return self._target_uv2

    @property
    def channel_mode(self) -> str:
        return self._channel_mode

    @property
    def sensitivity(self) -> str:
        return self._sensitivity

    @property
    def signal_ok(self) -> bool:
        return self._signal_ok

    @property
    def pause_reason(self) -> str:
        return self._pause_reason

    @property
    def latest_alpha_uv2(self) -> float | None:
        return self._latest_alpha_uv2

    @property
    def latest_alpha_ratio(self) -> float | None:
        return self._latest_alpha_ratio

    @property
    def calibration(self) -> CalibrationResult | None:
        return self._calibration

    @property
    def trial_mode(self) -> str:
        return self._trial_mode

    @property
    def aid_visible(self) -> bool:
        return self._aid_visible

    @property
    def ring_radius_norm(self) -> float:
        return self._ring_radius_norm

    @property
    def ring_zone(self) -> str:
        return self._ring_zone

    @property
    def p_low_uv2(self) -> float:
        return self._p_low_uv2

    @property
    def p_high_uv2(self) -> float:
        return self._p_high_uv2

    @property
    def ring_in_uv2(self) -> float:
        return self._ring_in_uv2

    @property
    def ring_out_uv2(self) -> float:
        return self._ring_out_uv2

    @property
    def trial_elapsed_s(self) -> float:
        return self._trial_elapsed_s

    @property
    def trial_remaining_s(self) -> float:
        return max(0.0, self._trial_target_s - self._trial_elapsed_s)

    @property
    def trial_target_s(self) -> float:
        return self._trial_target_s

    @property
    def trial_boost_intervals(self) -> tuple[tuple[float, float], ...]:
        out = [(float(a), float(b)) for a, b in self._trial_boost_intervals if float(b) > float(a)]
        if self._trial_boost_open_start is not None and self._trial_elapsed_s > self._trial_boost_open_start:
            out.append((float(self._trial_boost_open_start), float(self._trial_elapsed_s)))
        return tuple(out)

    @property
    def last_completed_trial_summary(self) -> dict[str, Any] | None:
        return dict(self._last_completed_trial_summary) if self._last_completed_trial_summary is not None else None

    def _sync_concentric_anchors(self) -> None:
        custom = self._custom_anchors.get(self._channel_mode)
        if custom is not None:
            low_c, high_c, _ = sanitize_anchors(custom[0], custom[1])
        else:
            low_c, high_c = anchors_from_baseline_and_sensitivity(
                self._baseline_uv2,
                self._ratio_low,
                self._ratio_span,
            )
        self._p_low_uv2 = low_c
        self._p_high_uv2 = high_c
        self._ring_in_uv2, self._ring_out_uv2 = ring_band_uv2(low_c, high_c)

    def set_concentric_anchors(self, p_low_uv2: float, p_high_uv2: float) -> tuple[float, float]:
        """Explicitly configure `(p_low_uv2, p_high_uv2)` for the active channel mode."""
        low_c, high_c, _ = sanitize_anchors(p_low_uv2, p_high_uv2)
        self._custom_anchors[self._channel_mode] = (low_c, high_c)
        self._sync_concentric_anchors()
        return self._ring_in_uv2, self._ring_out_uv2

    # --- Configuration & Lifecycle ---

    def set_channel_mode(self, channel_mode: str) -> None:
        if channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(
                f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {channel_mode!r}"
            )
        if channel_mode == self._channel_mode:
            return
        self._mode_baselines[self._channel_mode] = (
            self._baseline_uv2,
            self._target_uv2,
            self._calibration,
        )
        self._channel_mode = channel_mode
        stored = self._mode_baselines.get(channel_mode)
        if stored is not None:
            self._baseline_uv2, self._target_uv2, self._calibration = stored
        else:
            self._baseline_uv2 = float(DEFAULT_BASELINE_UV2)
            self._target_uv2 = float(DEFAULT_BASELINE_UV2 * 1.25)
            self._calibration = None
        self._latest_alpha_uv2 = None
        self._latest_alpha_ratio = None
        self._boost_u = 0.0
        self._aura_level = 0.0
        self._ring_radius_initialized = False
        self._ring_radius_norm = ANCHOR_LOW_RADIUS
        self._ring_zone = "under"
        self._sync_concentric_anchors()

    def set_sensitivity(self, preset: str) -> None:
        """Select alpha-to-boost sensitivity preset (``'easy'``, ``'balanced'``, ``'challenge'``)."""
        if preset not in VALID_SENSITIVITY_PRESETS:
            raise ValueError(
                f"sensitivity must be one of {VALID_SENSITIVITY_PRESETS}, got {preset!r}"
            )
        self._sensitivity = preset
        self._ratio_low, self._ratio_span = SENSITIVITY_PRESETS[preset]
        self._custom_anchors.pop(self._channel_mode, None)
        self._sync_concentric_anchors()

    def set_calibration(self, result: CalibrationResult) -> None:
        """Apply a completed :class:`CalibrationResult` to baseline, target, and channel mode."""
        if result.channel_mode not in VALID_CHANNEL_MODES:
            raise ValueError(
                f"channel_mode must be one of {VALID_CHANNEL_MODES}, got {result.channel_mode!r}"
            )
        base_f = float(result.baseline_median_uv2)
        targ_f = float(result.target_uv2)
        if not math.isfinite(base_f) or base_f <= 0.0:
            raise ValueError(f"baseline_median_uv2 must be finite and > 0, got {result.baseline_median_uv2}")
        if not math.isfinite(targ_f) or targ_f <= 0.0:
            raise ValueError(f"target_uv2 must be finite and > 0, got {result.target_uv2}")
        safe_base = max(1e-6, base_f)
        safe_targ = max(safe_base * 1.05, targ_f)
        self._mode_baselines[result.channel_mode] = (safe_base, safe_targ, result)
        self._calibration = result
        self._channel_mode = result.channel_mode
        self._baseline_uv2 = safe_base
        self._target_uv2 = safe_targ
        self._custom_anchors.pop(self._channel_mode, None)
        self._sync_concentric_anchors()

    def set_baseline(self, baseline_uv2: float, target_uv2: float | None = None) -> None:
        """Manually configure baseline/target µV² for the active channel mode."""
        if not math.isfinite(baseline_uv2) or baseline_uv2 <= 0.0:
            raise ValueError(f"baseline_uv2 must be finite and > 0, got {baseline_uv2}")
        self._baseline_uv2 = float(baseline_uv2)
        self._target_uv2 = (
            float(target_uv2)
            if target_uv2 is not None and math.isfinite(target_uv2) and target_uv2 > 0.0
            else float(self._baseline_uv2 * 1.25)
        )
        self._calibration = None
        self._mode_baselines[self._channel_mode] = (self._baseline_uv2, self._target_uv2, None)
        self._custom_anchors.pop(self._channel_mode, None)
        self._sync_concentric_anchors()

    def set_calibrating(self, active: bool) -> None:
        """Reflect active calibration state cleanly in snapshots when not mid-round."""
        if active:
            self._state = "calibrating"
        elif self._state == "calibrating":
            self._state = "idle"

    def _reset_world(self, round_seed: int) -> None:
        self._active_seed = int(round_seed)
        self._rng = random.Random(self._active_seed)
        self._platforms.clear()
        self._next_platform_id = 1
        self._last_was_spring = False

        starter_w = min(104.0, max(36.0, self._world_width * 0.6))
        starter_x = 0.5 * (self._world_width - starter_w)
        starter_y = 40.0
        self._platforms.append(
            Platform(
                id=self._next_platform_id,
                x=starter_x,
                y=starter_y,
                width=starter_w,
                kind="normal",
                vx=0.0,
            )
        )
        self._next_platform_id += 1
        self._highest_platform_y = starter_y

        self._player_x = self._world_width * 0.5
        self._player_y = starter_y
        self._start_y = starter_y
        self._player_vx = 0.0
        self._player_vy = BASE_JUMP_VY * (1.0 + ALPHA_BOOST_SCALE * self._boost_u)
        self._facing = 0
        self._camera_y = 0.0
        self._score = 0
        self._next_milestone = MILESTONE_STEP

        self._generate_platforms_up_to(self._world_height + 240.0)

    def _generate_platforms_up_to(self, target_y: float) -> None:
        """Procedurally spawn guaranteed-reachable platforms up to ``target_y``."""
        margin = 10.0
        while self._highest_platform_y < target_y:
            altitude = self._highest_platform_y
            difficulty = min(1.0, altitude / 6000.0)
            dy = self._rng.uniform(48.0 + 10.0 * difficulty, 80.0 + 6.0 * difficulty)
            next_y = self._highest_platform_y + dy
            width = max(58.0, 76.0 - 14.0 * difficulty)
            x = self._rng.uniform(margin, max(margin, self._world_width - width - margin))

            roll = self._rng.random()
            moving_prob = 0.0 if altitude < 240.0 else (0.14 + 0.12 * difficulty)
            spring_prob = 0.0 if self._last_was_spring else 0.11

            if roll < spring_prob:
                kind = "spring"
                vx = 0.0
                self._last_was_spring = True
            elif roll < spring_prob + moving_prob:
                kind = "moving"
                speed = self._rng.uniform(55.0, 95.0)
                vx = speed if self._rng.random() < 0.5 else -speed
                self._last_was_spring = False
            else:
                kind = "normal"
                vx = 0.0
                self._last_was_spring = False

            self._platforms.append(
                Platform(
                    id=self._next_platform_id,
                    x=x,
                    y=next_y,
                    width=width,
                    kind=kind,
                    vx=vx,
                )
            )
            self._next_platform_id += 1
            self._highest_platform_y = next_y

    def _make_event(
        self,
        phase: str,
        *,
        condition: str = "GAME",
        mono_s: float | None = None,
        recorded_sample_index: int | None = None,
        detail: str = "",
    ) -> dict[str, Any]:
        raw_m = float(mono_s) if mono_s is not None else float(time.monotonic())
        m_safe = raw_m if math.isfinite(raw_m) else float(time.monotonic())
        return {
            "phase": phase,
            "condition": condition,
            "mono_s": m_safe,
            "wall_utc_iso": _utc_now_iso_ms(),
            "sample_index": (
                int(recorded_sample_index)
                if recorded_sample_index is not None and not isinstance(recorded_sample_index, bool)
                else None
            ),
            "detail": detail,
        }

    def start_round(
        self,
        *,
        seed: int | None = None,
        mono_s: float | None = None,
        recorded_sample_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Start a new deterministic free-play Doodle Jump round and emit ``ROUND_START``."""
        self._trial_mode = "free"
        self._aid_visible = True
        self._trial_button_label = ""
        self._trial_elapsed_s = 0.0
        self._trial_boost_open_start = None
        self._trial_boost_intervals.clear()
        self._round_index += 1
        round_seed = (
            int(seed) if seed is not None else (self._base_seed + self._round_index - 1)
        )
        self._reset_world(round_seed)
        if self._signal_ok:
            self._state = "playing"
            self._pause_reason = ""
        else:
            self._state = "artifact_pause"
        return [
            self._make_event(
                "ROUND_START",
                condition="GAME",
                mono_s=mono_s,
                recorded_sample_index=recorded_sample_index,
                detail=f"round={self._round_index} seed={round_seed} baseline_uv2={self._baseline_uv2:.2f}",
            )
        ]

    def start_aid_trial(
        self,
        condition: str,
        *,
        participant_id: str = "P1",
        condition_attempt: int = 1,
        press_index: int = 1,
        duration_s: float = TRIAL_DURATION_S,
        seed: int | None = None,
        mono_s: float | None = None,
        recorded_sample_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Start a timed `Without Aid` (ring masked) or `With Aid` (ring visible) Doodle Jump run."""
        norm_cond = str(condition or "").strip().lower()
        if norm_cond not in VALID_TRIAL_CONDITIONS:
            raise ValueError(
                f"condition must be one of {VALID_TRIAL_CONDITIONS}, got {condition!r}"
            )
        btn_label = button_label_for_condition(norm_cond)
        dur = float(duration_s) if math.isfinite(float(duration_s)) and float(duration_s) >= 1.0 else TRIAL_DURATION_S
        now_m = float(mono_s) if mono_s is not None and math.isfinite(float(mono_s)) else float(time.monotonic())

        self._round_index += 1
        round_seed = int(seed) if seed is not None else (self._base_seed + self._round_index - 1)
        self._trial_mode = norm_cond
        self._aid_visible = (norm_cond != "without_aid")
        self._trial_button_label = btn_label
        self._trial_participant_id = str(participant_id or "P1").strip() or "P1"
        self._trial_condition_attempt = max(1, int(condition_attempt))
        self._trial_press_index = max(1, int(press_index))
        self._trial_target_s = dur
        self._trial_elapsed_s = 0.0
        self._trial_in_zone_s = 0.0
        self._trial_under_s = 0.0
        self._trial_overshoot_s = 0.0
        self._trial_boost_s = 0.0
        self._trial_hold_s = 0.0
        self._trial_hold_count = 0 if self._signal_ok else 1
        self._trial_jump_count = 0
        self._trial_boost_pulses = 0
        self._trial_boost_intervals.clear()
        self._trial_boost_open_start = None
        self._trial_alpha_samples.clear()
        self._trial_radius_samples.clear()
        self._trial_started_mono_s = now_m
        self._trial_started_utc_iso = _utc_now_iso_ms()
        self._last_completed_trial_summary = None

        self._boost_u = compute_ring_target_boost(self._ring_radius_norm) if self._ring_radius_initialized else 0.0
        self._aura_level = self._boost_u
        self._reset_world(round_seed)
        if self._signal_ok:
            self._state = "playing"
            self._pause_reason = ""
        else:
            self._state = "artifact_pause"

        ev_cond = "WITHOUT_AID" if norm_cond == "without_aid" else "WITH_AID"
        start_ev = self._make_event(
            "AID_TRIAL_START",
            condition=ev_cond,
            mono_s=now_m,
            recorded_sample_index=recorded_sample_index,
            detail=(
                f"button=\"{btn_label}\" attempt={self._trial_condition_attempt} "
                f"press_index={self._trial_press_index} participant={self._trial_participant_id} "
                f"aid_visible={self._aid_visible} duration_s={dur:.1f} "
                f"ring=[{self._ring_in_uv2:.2f},{self._ring_out_uv2:.2f}]"
            ),
        )
        start_ev["button_label"] = btn_label
        start_ev["trial_condition"] = norm_cond
        start_ev["participant_id"] = self._trial_participant_id
        start_ev["condition_attempt"] = self._trial_condition_attempt
        start_ev["press_index"] = self._trial_press_index
        start_ev["aid_visible"] = self._aid_visible
        round_ev = self._make_event(
            "ROUND_START",
            condition=ev_cond,
            mono_s=now_m,
            recorded_sample_index=recorded_sample_index,
            detail=f"round={self._round_index} seed={round_seed} mode={norm_cond}",
        )
        return [start_ev, round_ev]

    def abort_aid_trial(
        self,
        *,
        mono_s: float | None = None,
        recorded_sample_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Cancel an in-progress `Without Aid` / `With Aid` trial cleanly."""
        if self._trial_mode not in VALID_TRIAL_CONDITIONS or self._state not in ("playing", "paused", "artifact_pause"):
            return []
        ev_cond = "WITHOUT_AID" if self._trial_mode == "without_aid" else "WITH_AID"
        btn_lbl = self._trial_button_label
        att = self._trial_condition_attempt
        p_idx = self._trial_press_index
        pid = self._trial_participant_id
        el = self._trial_elapsed_s
        dist = self._score
        self._trial_mode = "free"
        self._aid_visible = True
        self._trial_button_label = ""
        self._trial_boost_open_start = None
        self._state = "idle"
        ev = self._make_event(
            "AID_TRIAL_ABORT",
            condition=ev_cond,
            mono_s=mono_s,
            recorded_sample_index=recorded_sample_index,
            detail=f"button=\"{btn_lbl}\" attempt={att} participant={pid} elapsed_s={el:.2f} distance_m={dist}",
        )
        ev["button_label"] = btn_lbl
        ev["participant_id"] = pid
        ev["condition_attempt"] = att
        ev["press_index"] = p_idx
        return [ev]

    def toggle_pause(
        self,
        *,
        mono_s: float | None = None,
        recorded_sample_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Manually pause or resume an active round (does not override artifact_pause)."""
        if self._state == "playing":
            self._state = "paused"
            return [
                self._make_event(
                    "GAME_PAUSE",
                    condition="GAME",
                    mono_s=mono_s,
                    recorded_sample_index=recorded_sample_index,
                    detail="user_pause",
                )
            ]
        if self._state == "paused":
            self._state = "playing" if self._signal_ok else "artifact_pause"
            return [
                self._make_event(
                    "GAME_RESUME",
                    condition="GAME",
                    mono_s=mono_s,
                    recorded_sample_index=recorded_sample_index,
                    detail="user_resume",
                )
            ]
        return []

    # --- Neurofeedback & Signal Guard Coupling ---

    def apply_alpha_estimate(self, est: AlphaEstimate) -> float:
        """Update normalized neurofeedback ``boost_u ∈ [0.0, 1.0]`` from a 10 Hz estimate."""
        self._latest_po7_uv2 = (
            float(est.po7_uv2) if est.po7_valid and math.isfinite(float(est.po7_uv2)) else None
        )
        self._latest_oz_uv2 = (
            float(est.oz_uv2) if est.oz_valid and math.isfinite(float(est.oz_uv2)) else None
        )
        self._latest_po8_uv2 = (
            float(est.po8_uv2) if est.po8_valid and math.isfinite(float(est.po8_uv2)) else None
        )
        if not est.is_valid_for_mode(self._channel_mode):
            return self._boost_u
        alpha_uv2 = est.oz_uv2 if self._channel_mode == "oz" else est.composite_uv2
        if not (math.isfinite(float(alpha_uv2)) and float(alpha_uv2) >= 0.0):
            return self._boost_u
        self._latest_alpha_uv2 = float(alpha_uv2)

        raw_r = compute_normalized_radius(float(alpha_uv2), self._p_low_uv2, self._p_high_uv2)
        if not self._ring_radius_initialized:
            self._ring_radius_norm = raw_r
            self._ring_radius_initialized = True
        else:
            self._ring_radius_norm = (
                (1.0 - RING_RADIUS_EMA_WEIGHT) * self._ring_radius_norm
                + RING_RADIUS_EMA_WEIGHT * raw_r
            )
        self._ring_radius_norm = max(0.0, min(1.0, self._ring_radius_norm))
        self._ring_zone = classify_ring_zone(self._ring_radius_norm)

        ratio = float(alpha_uv2 / max(self._baseline_uv2, 1e-6))
        self._latest_alpha_ratio = ratio
        if self._trial_mode in VALID_TRIAL_CONDITIONS:
            # Active concentric ring intensity regulation: peak jump boost inside [R_IN, R_OUT],
            # decaying on overshoot above R_OUT.
            raw_u = compute_ring_target_boost(self._ring_radius_norm)
            if self._state == "playing":
                self._trial_alpha_samples.append(float(alpha_uv2))
                self._trial_radius_samples.append(float(self._ring_radius_norm))
        else:
            raw_u = float(max(0.0, min(1.0, (ratio - self._ratio_low) / self._ratio_span)))
        self._boost_u = (1.0 - ALPHA_EMA_WEIGHT) * self._boost_u + ALPHA_EMA_WEIGHT * raw_u
        self._boost_u = float(max(0.0, min(1.0, self._boost_u)))
        self._aura_level = self._boost_u
        return self._boost_u

    def apply_signal_status(
        self,
        status: ArtifactStatus,
        mono_s: float,
        recorded_sample_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Couple artifact/dropout status & headset tilt into gameplay safety pause."""
        self._signal_ok = bool(status.signal_ok)
        if status.guard_mode in VALID_GUARD_MODES:
            self._guard_mode = str(status.guard_mode)
        self._latest_ac_ptp_uv = (
            float(status.posterior_ptp_uv)
            if status.posterior_ptp_uv is not None and math.isfinite(float(status.posterior_ptp_uv))
            else None
        )
        self._latest_raw_ptp_uv = (
            float(status.raw_ptp_uv)
            if status.raw_ptp_uv is not None and math.isfinite(float(status.raw_ptp_uv))
            else None
        )
        self._tilt_deg = float(status.tilt_deg) if math.isfinite(float(status.tilt_deg)) else 0.0
        self._tilt_steer = (
            float(max(-1.0, min(1.0, float(status.tilt_steer))))
            if math.isfinite(float(status.tilt_steer))
            else 0.0
        )
        emitted: list[dict[str, Any]] = []

        if not status.signal_ok:
            if self._state == "playing":
                self._state = "artifact_pause"
                self._pause_reason = status.reason
                if self._trial_mode in VALID_TRIAL_CONDITIONS:
                    self._trial_hold_count += 1
                emitted.append(
                    self._make_event(
                        "ARTIFACT_PAUSE",
                        condition="ARTIFACT",
                        mono_s=mono_s,
                        recorded_sample_index=recorded_sample_index,
                        detail=f"{status.category}: {status.reason}",
                    )
                )
            elif self._state == "artifact_pause":
                self._pause_reason = status.reason
        else:
            if self._state == "artifact_pause":
                self._state = "playing"
                self._pause_reason = ""
                emitted.append(
                    self._make_event(
                        "ARTIFACT_RESUME",
                        condition="ARTIFACT",
                        mono_s=mono_s,
                        recorded_sample_index=recorded_sample_index,
                        detail="signal_recovered",
                    )
                )
            else:
                self._pause_reason = ""

        return emitted

    # --- 60 Hz Physics Step ---

    def _overlaps_platform(self, player_x: float, plat: Platform) -> bool:
        half_w = PLAYER_WIDTH * 0.42
        p_lo = plat.x
        p_hi = plat.x + plat.width
        for shift in (0.0, -self._world_width, self._world_width):
            cx = player_x + shift
            if (cx + half_w) >= p_lo and (cx - half_w) <= p_hi:
                return True
        return False

    def _shortest_wrap_dx(self, from_x: float, to_x: float) -> float:
        half = 0.5 * self._world_width
        return ((to_x - from_x + half) % self._world_width) - half

    def _aid_trial_auto_steer(self, eff_gravity: float) -> float:
        """Hands-free horizontal platform guidance during timed `Without Aid` / `With Aid` runs."""
        if not self._platforms:
            return 0.0
        target_plat: Platform | None = None
        if self._player_vy > 85.0:
            apex_y = self._player_y + (self._player_vy * self._player_vy) / max(1.0, 2.0 * eff_gravity)
            candidates = [
                p
                for p in self._platforms
                if (self._player_y + 10.0) < p.y <= (apex_y - 4.0)
                and abs(self._shortest_wrap_dx(self._player_x, p.x + 0.5 * p.width)) <= 220.0
            ]
            if candidates:
                target_plat = max(candidates, key=lambda p: p.y)
        if target_plat is None:
            below = [
                p
                for p in self._platforms
                if (self._camera_y - 12.0) <= p.y <= (self._player_y + 14.0)
                and abs(self._shortest_wrap_dx(self._player_x, p.x + 0.5 * p.width)) <= 190.0
            ]
            if below:
                target_plat = max(below, key=lambda p: p.y)
        if target_plat is None:
            return 0.0
        dx = self._shortest_wrap_dx(self._player_x, target_plat.x + 0.5 * target_plat.width)
        if abs(dx) <= 4.0:
            return 0.0
        return max(-0.90, min(0.90, dx / 42.0))

    def _finalize_aid_trial(
        self,
        *,
        mono_s: float | None,
        recorded_sample_index: int | None,
    ) -> dict[str, Any]:
        dur = max(1e-6, float(self._trial_elapsed_s))
        if self._trial_boost_open_start is not None:
            if dur > self._trial_boost_open_start + 1e-4:
                self._trial_boost_intervals.append([float(self._trial_boost_open_start), float(dur)])
            self._trial_boost_open_start = None
        end_m = float(mono_s) if mono_s is not None and math.isfinite(float(mono_s)) else float(time.monotonic())
        end_iso = _utc_now_iso_ms()

        mean_a: float | None = None
        med_a: float | None = None
        if self._trial_alpha_samples:
            sorted_a = sorted(self._trial_alpha_samples)
            n_a = len(sorted_a)
            mean_a = sum(sorted_a) / float(n_a)
            med_a = (
                sorted_a[n_a // 2]
                if (n_a % 2 == 1)
                else 0.5 * (sorted_a[n_a // 2 - 1] + sorted_a[n_a // 2])
            )
        mean_r = (
            (sum(self._trial_radius_samples) / float(len(self._trial_radius_samples)))
            if self._trial_radius_samples
            else None
        )

        in_pct = min(100.0, 100.0 * self._trial_in_zone_s / dur)
        un_pct = min(100.0, 100.0 * self._trial_under_s / dur)
        ov_pct = min(100.0, 100.0 * self._trial_overshoot_s / dur)
        bo_pct = min(100.0, 100.0 * self._trial_boost_s / dur)

        summary = {
            "condition": self._trial_mode,
            "button_label": self._trial_button_label,
            "participant_id": self._trial_participant_id,
            "condition_attempt": int(self._trial_condition_attempt),
            "press_index": int(self._trial_press_index),
            "aid_visible": bool(self._aid_visible),
            "distance_m": float(self._score),
            "duration_active_s": round(float(self._trial_elapsed_s), 3),
            "in_zone_time_s": round(float(self._trial_in_zone_s), 3),
            "in_zone_pct": round(float(in_pct), 2),
            "under_time_s": round(float(self._trial_under_s), 3),
            "under_pct": round(float(un_pct), 2),
            "overshoot_time_s": round(float(self._trial_overshoot_s), 3),
            "overshoot_pct": round(float(ov_pct), 2),
            "boost_time_s": round(float(self._trial_boost_s), 3),
            "boost_pct": round(float(bo_pct), 2),
            "boost_pulse_count": int(self._trial_boost_pulses),
            "boost_intervals": tuple((float(a), float(b)) for a, b in self._trial_boost_intervals if float(b) > float(a)),
            "jump_count": int(self._trial_jump_count),
            "mean_alpha_uv2": mean_a,
            "median_alpha_uv2": med_a,
            "mean_radius_norm": mean_r,
            "hold_duration_s": round(float(self._trial_hold_s), 3),
            "hold_count": int(self._trial_hold_count),
            "channel_mode": self._channel_mode,
            "p_low_uv2": float(self._p_low_uv2),
            "ring_in_uv2": float(self._ring_in_uv2),
            "ring_out_uv2": float(self._ring_out_uv2),
            "p_high_uv2": float(self._p_high_uv2),
            "started_utc_iso": self._trial_started_utc_iso,
            "completed_utc_iso": end_iso,
            "started_mono_s": float(self._trial_started_mono_s),
            "completed_mono_s": float(end_m),
        }
        self._last_completed_trial_summary = summary
        self._state = "trial_complete"
        ev_cond = "WITHOUT_AID" if self._trial_mode == "without_aid" else "WITH_AID"
        ev = self._make_event(
            "AID_TRIAL_COMPLETE",
            condition=ev_cond,
            mono_s=end_m,
            recorded_sample_index=recorded_sample_index,
            detail=(
                f"button=\"{self._trial_button_label}\" attempt={self._trial_condition_attempt} "
                f"participant={self._trial_participant_id} distance_m={self._score} "
                f"in_zone_pct={in_pct:.1f} pulses={self._trial_boost_pulses}"
            ),
        )
        ev["button_label"] = self._trial_button_label
        ev["trial_condition"] = self._trial_mode
        ev["participant_id"] = self._trial_participant_id
        ev["condition_attempt"] = int(self._trial_condition_attempt)
        ev["press_index"] = int(self._trial_press_index)
        ev["distance_m"] = float(self._score)
        ev["in_zone_pct"] = round(float(in_pct), 2)
        ev["boost_pulse_count"] = int(self._trial_boost_pulses)
        return ev

    def step(
        self,
        dt_s: float,
        *,
        key_steer: float = 0.0,
        use_tilt: bool = False,
        mono_s: float | None = None,
        recorded_sample_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Advance deterministic physics by ``dt_s`` seconds (frozen unless state == 'playing')."""
        dt_f = float(dt_s)
        if not math.isfinite(dt_f) or dt_f <= 0.0:
            return []
        if self._state == "artifact_pause" and self._trial_mode in VALID_TRIAL_CONDITIONS:
            self._trial_hold_s += min(0.05, dt_f)
            return []
        if self._state != "playing":
            return []

        is_aid_trial = self._trial_mode in VALID_TRIAL_CONDITIONS
        dt_clamped = float(min(0.05, dt_f))
        if is_aid_trial:
            rem_t = max(0.0, self._trial_target_s - self._trial_elapsed_s)
            if rem_t <= 1e-9:
                return [self._finalize_aid_trial(mono_s=mono_s, recorded_sample_index=recorded_sample_index)]
            dt_clamped = min(dt_clamped, rem_t)

        emitted: list[dict[str, Any]] = []

        # Vertical gravity with alpha updraft while rising
        eff_gravity = GRAVITY
        if self._player_vy > 0.0 and self._boost_u >= ALPHA_UPDRAFT_THRESHOLD:
            updraft_t = (self._boost_u - ALPHA_UPDRAFT_THRESHOLD) / (
                1.0 - ALPHA_UPDRAFT_THRESHOLD
            )
            reduction = max(
                0.0, min(ALPHA_UPDRAFT_MAX_REDUCTION, updraft_t * ALPHA_UPDRAFT_MAX_REDUCTION)
            )
            eff_gravity = GRAVITY * (1.0 - reduction)

        # 1. Horizontal steering + wrap-around (with hands-free platform assist during timed Aid runs)
        ks = float(key_steer) if math.isfinite(float(key_steer)) else 0.0
        steer_total = ks + (self._tilt_steer if use_tilt else 0.0)
        if is_aid_trial and abs(steer_total) < 0.08:
            steer_total = self._aid_trial_auto_steer(eff_gravity)
        steer = max(-1.0, min(1.0, steer_total))
        self._player_vx = steer * PLAYER_MOVE_SPEED
        if steer > 0.08:
            self._facing = 1
        elif steer < -0.08:
            self._facing = -1

        # 2. Advance moving platforms
        wall_margin = 6.0
        for plat in self._platforms:
            if plat.kind == "moving" and plat.vx != 0.0:
                plat.x += plat.vx * dt_clamped
                max_x = max(wall_margin, self._world_width - plat.width - wall_margin)
                if plat.x < wall_margin:
                    plat.x = wall_margin
                    plat.vx = abs(plat.vx)
                elif plat.x > max_x:
                    plat.x = max_x
                    plat.vx = -abs(plat.vx)

        # 3. Advance player position
        prev_y = self._player_y
        self._player_vy -= eff_gravity * dt_clamped
        self._player_y += self._player_vy * dt_clamped
        self._player_x = (self._player_x + self._player_vx * dt_clamped) % self._world_width

        # 4. Landing collision detection (only when descending)
        if self._player_vy < 0.0:
            landed_plat: Platform | None = None
            for plat in self._platforms:
                if (
                    prev_y >= (plat.y - 4.0)
                    and self._player_y <= (plat.y + 4.0)
                    and self._overlaps_platform(self._player_x, plat)
                ):
                    if landed_plat is None or plat.y > landed_plat.y:
                        landed_plat = plat

            if landed_plat is not None:
                self._player_y = landed_plat.y
                jump_vy = BASE_JUMP_VY * (1.0 + ALPHA_BOOST_SCALE * self._boost_u)
                if landed_plat.kind == "spring":
                    jump_vy *= SPRING_MULTIPLIER
                    landed_plat.spring_triggered = True
                self._player_vy = jump_vy
                if is_aid_trial:
                    self._trial_jump_count += 1

                emitted.append(
                    self._make_event(
                        "JUMP",
                        condition="GAME",
                        mono_s=mono_s,
                        recorded_sample_index=recorded_sample_index,
                        detail=f"kind={landed_plat.kind} vy={jump_vy:.1f} boost_u={self._boost_u:.3f}",
                    )
                )
                if self._boost_u >= ALPHA_UPDRAFT_THRESHOLD:
                    emitted.append(
                        self._make_event(
                            "ALPHA_BOOST",
                            condition="GAME",
                            mono_s=mono_s,
                            recorded_sample_index=recorded_sample_index,
                            detail=f"boost_u={self._boost_u:.3f} ratio={(self._latest_alpha_ratio or 0.0):.2f}",
                        )
                    )
            elif is_aid_trial:
                # Safety floor during timed 60 s Without-Aid / With-Aid distance trials so
                # missed platforms never terminate the 1-minute EEG trial prematurely.
                floor_y = max(self._start_y, self._camera_y + 14.0)
                if self._player_y <= floor_y:
                    self._player_y = floor_y
                    jump_vy = BASE_JUMP_VY * (1.0 + ALPHA_BOOST_SCALE * self._boost_u)
                    self._player_vy = jump_vy
                    self._trial_jump_count += 1
                    emitted.append(
                        self._make_event(
                            "JUMP",
                            condition="GAME",
                            mono_s=mono_s,
                            recorded_sample_index=recorded_sample_index,
                            detail=f"kind=safety_floor vy={jump_vy:.1f} boost_u={self._boost_u:.3f}",
                        )
                    )

        # 5. Camera scroll, altitude score, milestones, and platform streaming
        scroll_anchor = self._camera_y + 0.45 * self._world_height
        if self._player_y > scroll_anchor:
            self._camera_y = self._player_y - 0.45 * self._world_height

        alt_pts = max(0, int(round(self._player_y - self._start_y)))
        if alt_pts > self._score:
            self._score = alt_pts
            if self._score > self._best_score:
                self._best_score = self._score
            while self._score >= self._next_milestone:
                emitted.append(
                    self._make_event(
                        "MILESTONE",
                        condition="GAME",
                        mono_s=mono_s,
                        recorded_sample_index=recorded_sample_index,
                        detail=f"score={self._next_milestone}",
                    )
                )
                self._next_milestone += MILESTONE_STEP

        self._generate_platforms_up_to(self._camera_y + self._world_height + 240.0)
        prune_y = self._camera_y - 120.0
        if self._platforms and self._platforms[0].y < prune_y:
            self._platforms = [p for p in self._platforms if p.y >= prune_y]

        # 6. Timed Without-Aid / With-Aid trial clock & concentric zone accounting vs free-play game over
        if is_aid_trial:
            if self._ring_zone == "in_ring":
                self._trial_in_zone_s += dt_clamped
            elif self._ring_zone == "overshoot":
                self._trial_overshoot_s += dt_clamped
            else:
                self._trial_under_s += dt_clamped

            boost_active_now = (self._ring_zone == "in_ring") or (self._boost_u >= ALPHA_UPDRAFT_THRESHOLD)
            prev_t = self._trial_elapsed_s
            self._trial_elapsed_s = min(self._trial_target_s, self._trial_elapsed_s + dt_clamped)
            if boost_active_now:
                self._trial_boost_s += dt_clamped
                if self._trial_boost_open_start is None:
                    self._trial_boost_open_start = prev_t
                    self._trial_boost_pulses += 1
            elif self._trial_boost_open_start is not None:
                if prev_t > self._trial_boost_open_start + 1e-4:
                    self._trial_boost_intervals.append([float(self._trial_boost_open_start), float(prev_t)])
                self._trial_boost_open_start = None

            if self._trial_elapsed_s >= self._trial_target_s - 1e-6:
                emitted.append(
                    self._finalize_aid_trial(mono_s=mono_s, recorded_sample_index=recorded_sample_index)
                )
        elif (self._player_y + PLAYER_HEIGHT) < (self._camera_y - 20.0):
            self._state = "game_over"
            emitted.append(
                self._make_event(
                    "GAME_OVER",
                    condition="GAME",
                    mono_s=mono_s,
                    recorded_sample_index=recorded_sample_index,
                    detail=f"round={self._round_index} score={self._score} best={self._best_score}",
                )
            )

        return emitted

    # --- Deterministic JSON-Serializable Snapshot for game_state.jsonl & MP4 ---

    def snapshot(
        self,
        mono_s: float,
        recorded_sample_index: int | None = None,
    ) -> dict[str, Any]:
        """Return a strict finite JSON-serializable state snapshot including visible platforms."""
        vis_lo = self._camera_y - 40.0
        vis_hi = self._camera_y + self._world_height + 60.0
        vis_platforms = [
            [
                int(p.id),
                round(float(p.x), 2),
                round(float(p.y), 2),
                round(float(p.width), 2),
                str(p.kind),
            ]
            for p in self._platforms
            if vis_lo <= p.y <= vis_hi
        ]

        def _opt_round(val: float | None, ndigits: int = 4) -> float | None:
            if val is None or not math.isfinite(val):
                return None
            return round(float(val), ndigits)

        return sanitize_for_json(
            {
                "mono_s": float(mono_s),
                "sample_index": (
                    int(recorded_sample_index)
                    if recorded_sample_index is not None and not isinstance(recorded_sample_index, bool)
                    else None
                ),
                "state": self._state,
                "round_index": int(self._round_index),
                "score": int(self._score),
                "best_score": int(self._best_score),
                "player_x": round(float(self._player_x), 3),
                "player_y": round(float(self._player_y), 3),
                "player_vx": round(float(self._player_vx), 3),
                "player_vy": round(float(self._player_vy), 3),
                "facing": int(self._facing),
                "camera_y": round(float(self._camera_y), 3),
                "world_width": float(self._world_width),
                "world_height": float(self._world_height),
                "boost_u": round(float(self._boost_u), 4),
                "aura_level": round(float(self._aura_level), 4),
                "alpha_uv2": _opt_round(self._latest_alpha_uv2, 4),
                "alpha_ratio": _opt_round(self._latest_alpha_ratio, 4),
                "po7_uv2": _opt_round(self._latest_po7_uv2, 4),
                "oz_uv2": _opt_round(self._latest_oz_uv2, 4),
                "po8_uv2": _opt_round(self._latest_po8_uv2, 4),
                "baseline_uv2": round(float(self._baseline_uv2), 4),
                "target_uv2": round(float(self._target_uv2), 4),
                "channel_mode": self._channel_mode,
                "guard_mode": self._guard_mode,
                "sensitivity": self._sensitivity,
                "posterior_ptp_uv": _opt_round(self._latest_ac_ptp_uv, 2),
                "raw_ptp_uv": _opt_round(self._latest_raw_ptp_uv, 2),
                "signal_ok": bool(self._signal_ok),
                "pause_reason": str(self._pause_reason),
                "tilt_deg": round(float(self._tilt_deg), 2),
                "tilt_steer": round(float(self._tilt_steer), 4),
                "trial_mode": self._trial_mode,
                "aid_visible": bool(self._aid_visible),
                "button_label": self._trial_button_label,
                "participant_id": self._trial_participant_id,
                "condition_attempt": int(self._trial_condition_attempt),
                "press_index": int(self._trial_press_index),
                "trial_elapsed_s": round(float(self._trial_elapsed_s), 3),
                "trial_remaining_s": round(float(max(0.0, self._trial_target_s - self._trial_elapsed_s)), 3),
                "trial_target_s": round(float(self._trial_target_s), 3),
                "ring_radius_norm": round(float(self._ring_radius_norm), 4),
                "ring_zone": self._ring_zone,
                "p_low_uv2": round(float(self._p_low_uv2), 4),
                "ring_in_uv2": round(float(self._ring_in_uv2), 4),
                "ring_out_uv2": round(float(self._ring_out_uv2), 4),
                "p_high_uv2": round(float(self._p_high_uv2), 4),
                "boost_active": bool(
                    self._signal_ok
                    and (self._ring_zone == "in_ring" or self._boost_u >= ALPHA_UPDRAFT_THRESHOLD)
                ),
                "boost_pulse_count": int(self._trial_boost_pulses),
                "platforms": vis_platforms,
            }
        )


__all__ = [
    "ALPHA_BOOST_SCALE",
    "ALPHA_EMA_WEIGHT",
    "ALPHA_RATIO_FLOOR",
    "ALPHA_RATIO_SPAN",
    "ALPHA_UPDRAFT_MAX_REDUCTION",
    "ALPHA_UPDRAFT_THRESHOLD",
    "BASE_JUMP_VY",
    "DoodleJumpEngine",
    "ENGINE_VERSION",
    "GRAVITY",
    "MILESTONE_STEP",
    "PLAYER_HEIGHT",
    "PLAYER_MOVE_SPEED",
    "PLAYER_WIDTH",
    "Platform",
    "RING_RADIUS_EMA_WEIGHT",
    "SENSITIVITY_PRESETS",
    "SPRING_MULTIPLIER",
    "VALID_SENSITIVITY_PRESETS",
    "WORLD_HEIGHT",
    "WORLD_WIDTH",
]
