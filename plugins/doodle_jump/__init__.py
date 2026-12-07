"""Modular Doodle Jump Neurofeedback plugin package for gtec-Unicorn Studio.

Uses lazy attribute resolution (`__getattr__`) so importing pure-Python submodules such as
`plugins.doodle_jump.engine`, `plugins.doodle_jump.protocol`, `plugins.doodle_jump.spectrogram_buffer`,
or `plugins.doodle_jump.session_tape` never eagerly loads `PySide6`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .archive_timeline import ArchiveReplayTimeline, _ArchiveTimeline
    from .canvas import DoodleJumpCanvas
    from .engine import (
        DoodleJumpEngine,
        Platform,
        SENSITIVITY_PRESETS,
        VALID_SENSITIVITY_PRESETS,
        WORLD_HEIGHT,
        WORLD_WIDTH,
    )
    from .hud_widgets import (
        PLUGIN_ID,
        PLUGIN_NAME,
        PLUGIN_SHORTCUT,
        POSTERIOR_BAR_COLORS,
        PosteriorAlphaHud,
        PulseSpectrogramWidget,
        REPLAY_BADGE_TEXT,
        REPLAY_FILL_HEX,
        REPLAY_INK_HEX,
        WORKSPACE_DIR,
        _CanvasHudOverlay,
        _DockedGlassSurface,
        _PopoutWindow,
        _PosteriorBarsWidget,
        _plugin_stylesheet,
    )
    from .plugin import DoodleJumpPlugin, PLUGIN_ENTRY, PLUGIN_MANIFEST, create_plugin
    from .protocol import (
        ANCHOR_HIGH_RADIUS,
        ANCHOR_LOW_RADIUS,
        ButtonPressEvent,
        CONDITION_BUTTON_LABELS,
        ChronologicalRunStore,
        DoodleRunRecord,
        ParticipantProtocolSummary,
        ProtocolSummaryStats,
        R_IN,
        R_MAX,
        R_OUT,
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
    from .session_tape import GameSessionTape, enrich_gteg_with_game_session
    from .spectrogram_buffer import (
        ALPHA_FMAX_HZ,
        ALPHA_FMIN_HZ,
        ArchiveStftCache,
        DEFAULT_SPAN_S,
        PSD_DB_FLOOR,
        PulseSpectrogramBuffer,
        SPEC_FMAX_HZ,
        SPEC_FMIN_HZ,
        SPEC_HOP_SAMPLES,
        SPEC_OVERLAP,
        SPEC_WIN_SAMPLES,
        SpectrogramSnapshot,
    )
    from .workspace import DoodleJumpWorkspace

_SUBMODULE_EXPORTS: dict[str, str] = {
    "ArchiveReplayTimeline": ".archive_timeline",
    "_ArchiveTimeline": ".archive_timeline",
    "DoodleJumpCanvas": ".canvas",
    "DoodleJumpEngine": ".engine",
    "Platform": ".engine",
    "SENSITIVITY_PRESETS": ".engine",
    "VALID_SENSITIVITY_PRESETS": ".engine",
    "WORLD_HEIGHT": ".engine",
    "WORLD_WIDTH": ".engine",
    "PLUGIN_ID": ".hud_widgets",
    "PLUGIN_NAME": ".hud_widgets",
    "PLUGIN_SHORTCUT": ".hud_widgets",
    "POSTERIOR_BAR_COLORS": ".hud_widgets",
    "PosteriorAlphaHud": ".hud_widgets",
    "PulseSpectrogramWidget": ".hud_widgets",
    "REPLAY_BADGE_TEXT": ".hud_widgets",
    "REPLAY_FILL_HEX": ".hud_widgets",
    "REPLAY_INK_HEX": ".hud_widgets",
    "WORKSPACE_DIR": ".hud_widgets",
    "_CanvasHudOverlay": ".hud_widgets",
    "_DockedGlassSurface": ".hud_widgets",
    "_PopoutWindow": ".hud_widgets",
    "_PosteriorBarsWidget": ".hud_widgets",
    "_plugin_stylesheet": ".hud_widgets",
    "DoodleJumpPlugin": ".plugin",
    "PLUGIN_ENTRY": ".plugin",
    "PLUGIN_MANIFEST": ".plugin",
    "create_plugin": ".plugin",
    "ANCHOR_HIGH_RADIUS": ".protocol",
    "ANCHOR_LOW_RADIUS": ".protocol",
    "ButtonPressEvent": ".protocol",
    "CONDITION_BUTTON_LABELS": ".protocol",
    "ChronologicalRunStore": ".protocol",
    "DoodleRunRecord": ".protocol",
    "ParticipantProtocolSummary": ".protocol",
    "ProtocolSummaryStats": ".protocol",
    "R_IN": ".protocol",
    "R_MAX": ".protocol",
    "R_OUT": ".protocol",
    "TRIAL_DURATION_S": ".protocol",
    "VALID_TRIAL_CONDITIONS": ".protocol",
    "anchors_from_baseline_and_sensitivity": ".protocol",
    "button_label_for_condition": ".protocol",
    "classify_ring_zone": ".protocol",
    "compute_normalized_radius": ".protocol",
    "compute_ring_target_boost": ".protocol",
    "ring_band_uv2": ".protocol",
    "sanitize_anchors": ".protocol",
    "GameSessionTape": ".session_tape",
    "enrich_gteg_with_game_session": ".session_tape",
    "ALPHA_FMAX_HZ": ".spectrogram_buffer",
    "ALPHA_FMIN_HZ": ".spectrogram_buffer",
    "ArchiveStftCache": ".spectrogram_buffer",
    "DEFAULT_SPAN_S": ".spectrogram_buffer",
    "PSD_DB_FLOOR": ".spectrogram_buffer",
    "PulseSpectrogramBuffer": ".spectrogram_buffer",
    "SPEC_FMAX_HZ": ".spectrogram_buffer",
    "SPEC_FMIN_HZ": ".spectrogram_buffer",
    "SPEC_HOP_SAMPLES": ".spectrogram_buffer",
    "SPEC_OVERLAP": ".spectrogram_buffer",
    "SPEC_WIN_SAMPLES": ".spectrogram_buffer",
    "SpectrogramSnapshot": ".spectrogram_buffer",
    "DoodleJumpWorkspace": ".workspace",
}

__all__ = sorted(_SUBMODULE_EXPORTS)


def __getattr__(name: str) -> Any:
    rel_mod = _SUBMODULE_EXPORTS.get(name)
    if rel_mod is not None:
        from importlib import import_module

        mod = import_module(rel_mod, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
