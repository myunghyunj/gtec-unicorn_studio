"""Built-in and user-extensible plugins for the Unicorn Hybrid Black EEG Viewer.

Plugins inside this directory (either single-file `<name>.py` modules defining
`PLUGIN_MANIFEST` or `<package>/plugin.json` directories) are discovered via
zero-import static metadata inspection (`eeg_plugin_sdk.inspect_plugin_metadata`)
and loaded lazily on demand when opened from the `Plugins` menu or `--open-plugin` CLI.
"""

from __future__ import annotations

__all__: list[str] = []
