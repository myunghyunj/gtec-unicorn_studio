"""Alpha Ring Runner — Concentric 8–12 Hz Alpha Modulation Neurofeedback Plugin.

Pure-Python/NumPy submodules (`engine`, `spectrogram_buffer`, `experiment_store`)
remain Qt-free; Qt UI & lifecycle symbols (`canvas_widgets`, `workspace`, `plugin`)
are resolved lazily via PEP-562 `__getattr__`.
"""

from __future__ import annotations

import importlib
from typing import Any

_ENGINE_EXPORTS = frozenset({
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
})
_SPECTROGRAM_EXPORTS = frozenset({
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
})
_STORE_EXPORTS = frozenset({
    "ExperimentStore",
    "GroupComparisonStats",
    "ParticipantRecord",
})
_PLUGIN_EXPORTS = frozenset({
    "AlphaRingRunnerPlugin",
    "PLUGIN_ENTRY",
    "PLUGIN_MANIFEST",
    "create_plugin",
})
_WORKSPACE_EXPORTS = frozenset({
    "AlphaRingRunnerWorkspace",
})
_WIDGET_EXPORTS = frozenset({
    "ConcentricRingWidget",
    "PairedComparisonChartWidget",
    "PulseSpectrogramWidget",
    "REPLAY_BADGE_TEXT",
    "RunnerTrackWidget",
})

__all__ = sorted(
    _ENGINE_EXPORTS
    | _SPECTROGRAM_EXPORTS
    | _STORE_EXPORTS
    | _PLUGIN_EXPORTS
    | _WORKSPACE_EXPORTS
    | _WIDGET_EXPORTS
)


def __getattr__(name: str) -> Any:
    if name in _ENGINE_EXPORTS:
        mod = importlib.import_module(".engine", __name__)
    elif name in _SPECTROGRAM_EXPORTS:
        mod = importlib.import_module(".spectrogram_buffer", __name__)
    elif name in _STORE_EXPORTS:
        mod = importlib.import_module(".experiment_store", __name__)
    elif name in _PLUGIN_EXPORTS:
        mod = importlib.import_module(".plugin", __name__)
    elif name in _WORKSPACE_EXPORTS:
        mod = importlib.import_module(".workspace", __name__)
    elif name in _WIDGET_EXPORTS:
        mod = importlib.import_module(".canvas_widgets", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
