#!/usr/bin/env python3
"""Backwards-Compatible Facade Re-Exporting Neurofeedback DSP & Doodle Jump Engine.

Modular implementation:
  - `eeg_nf_dsp.py`: Generic 10 Hz posterior alpha DSP, dry-cap guard, & calibrator.
  - `plugins/doodle_jump/engine.py`: Seeded Doodle Jump game world & alpha physics.
  - `plugins/doodle_jump/session_tape.py`: `GameSessionTape` & `.gteg` session enricher.

Because `plugins/doodle_jump/__init__.py` resolves Qt UI classes lazily via `__getattr__`,
standard dotted imports here load `0` `PySide6` / Qt modules at import time.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
_REPO_DIR = (
    _SRC_DIR.parent
    if _SRC_DIR.name == "src" and ((_SRC_DIR.parent / "plugins").is_dir() or (_SRC_DIR.parent / "pyproject.toml").is_file())
    else _SRC_DIR
)
for _p in (_SRC_DIR, _REPO_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eeg_nf_dsp import (  # noqa: E402
    ALPHA_FMAX_HZ, ALPHA_FMIN_HZ, CALIBRATION_DURATION_S, CALIBRATION_EXCLUDE_S,
    DEFAULT_ADC_RANGE_UV, DEFAULT_BASELINE_UV2, FS_HZ, GUARD_MODE_PRESETS, HOP_SAMPLES,
    MIN_AC_FILTER_SAMPLES, POSTERIOR_INDICES, POSTERIOR_LABELS, TELEMETRY_ACCEL_SLICE,
    TELEMETRY_BATTERY_IDX, TELEMETRY_COUNTER_IDX, TELEMETRY_GYRO_SLICE,
    TELEMETRY_VALIDATION_IDX, UINT32_MOD, UINT32_ROLLOVER_MARGIN, VALID_CHANNEL_MODES,
    VALID_GUARD_MODES, WIN_SAMPLES, AlphaEstimate, ArtifactAndTiltGuard, ArtifactStatus,
    BaselineCalibrator, CalibrationResult, PosteriorAlphaTracker,
    _coerce_eeg_and_telemetry, _counter_delta, _is_contiguous_counter,
    alpha_power_uv2, compute_max_raw_ptp_uv_from_raw, count_dropout_resets_from_raw,
)
from plugins.doodle_jump.engine import (  # noqa: E402
    ALPHA_BOOST_SCALE, ALPHA_EMA_WEIGHT, ALPHA_RATIO_FLOOR, ALPHA_RATIO_SPAN,
    ALPHA_UPDRAFT_MAX_REDUCTION, ALPHA_UPDRAFT_THRESHOLD, BASE_JUMP_VY,
    DoodleJumpEngine, ENGINE_VERSION, GRAVITY, MILESTONE_STEP, PLAYER_HEIGHT,
    PLAYER_MOVE_SPEED, PLAYER_WIDTH, Platform, SENSITIVITY_PRESETS,
    SPRING_MULTIPLIER, VALID_SENSITIVITY_PRESETS, WORLD_HEIGHT, WORLD_WIDTH,
    _utc_now_iso_ms,
)
from plugins.doodle_jump.session_tape import (  # noqa: E402
    GameSessionTape, enrich_gteg_with_game_session,
)

__all__ = [
    "ALPHA_BOOST_SCALE", "ALPHA_EMA_WEIGHT", "ALPHA_FMAX_HZ", "ALPHA_FMIN_HZ",
    "ALPHA_RATIO_FLOOR", "ALPHA_RATIO_SPAN", "ALPHA_UPDRAFT_MAX_REDUCTION",
    "ALPHA_UPDRAFT_THRESHOLD", "AlphaEstimate", "ArtifactAndTiltGuard", "ArtifactStatus",
    "BASE_JUMP_VY", "BaselineCalibrator", "CALIBRATION_DURATION_S", "CALIBRATION_EXCLUDE_S",
    "CalibrationResult", "DEFAULT_ADC_RANGE_UV", "DEFAULT_BASELINE_UV2", "DoodleJumpEngine",
    "ENGINE_VERSION", "FS_HZ", "GRAVITY", "GUARD_MODE_PRESETS", "GameSessionTape",
    "HOP_SAMPLES", "MILESTONE_STEP", "MIN_AC_FILTER_SAMPLES", "PLAYER_HEIGHT",
    "PLAYER_MOVE_SPEED", "PLAYER_WIDTH", "POSTERIOR_INDICES", "POSTERIOR_LABELS",
    "Platform", "PosteriorAlphaTracker", "SENSITIVITY_PRESETS", "SPRING_MULTIPLIER",
    "TELEMETRY_ACCEL_SLICE", "TELEMETRY_BATTERY_IDX", "TELEMETRY_COUNTER_IDX",
    "TELEMETRY_GYRO_SLICE", "TELEMETRY_VALIDATION_IDX", "UINT32_MOD",
    "UINT32_ROLLOVER_MARGIN", "VALID_CHANNEL_MODES", "VALID_GUARD_MODES",
    "VALID_SENSITIVITY_PRESETS", "WIN_SAMPLES", "WORLD_HEIGHT", "WORLD_WIDTH",
    "alpha_power_uv2", "compute_max_raw_ptp_uv_from_raw", "count_dropout_resets_from_raw",
    "enrich_gteg_with_game_session",
]
