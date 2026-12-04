"""Modular Doodle Jump Neurofeedback plugin package for the Unicorn Hybrid Black EEG Viewer.

Uses lazy attribute resolution (`__getattr__`) so importing pure-Python submodules such as
`plugins.doodle_jump.engine` or `plugins.doodle_jump.session_tape` never eagerly loads `PySide6`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .archive_timeline import _ArchiveTimeline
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
    from .session_tape import GameSessionTape, enrich_gteg_with_game_session
    from .workspace import DoodleJumpWorkspace

_SUBMODULE_EXPORTS: dict[str, str] = {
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
    "GameSessionTape": ".session_tape",
    "enrich_gteg_with_game_session": ".session_tape",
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
