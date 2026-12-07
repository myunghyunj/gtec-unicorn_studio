"""Smoke-test an extracted native distribution payload in isolated mode (`python -I`)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("Run this smoke test with python -I to exclude the source checkout from imports")
    payload = Path(sys.argv[1]).resolve(strict=True)
    if not (payload / "docs" / "USER_GUIDE.md").is_file():
        raise SystemExit(f"Missing user guide in {payload}")
    sys.path[:0] = [str(payload), str(payload / "src")]
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    import eeg_plugin_catalog

    assert "PySide6" not in sys.modules and "scipy" not in sys.modules
    catalog = eeg_plugin_catalog.discover_plugin_catalog(base_dir=payload, env_dirs="")
    ids = [m.id for m in catalog]
    assert ids == ["doodle_jump"], f"Expected sole built-in plugin ['doodle_jump'], got {ids}"

    import view_eeg
    from plugins.doodle_jump import protocol as doodle_protocol
    from plugins.doodle_jump import spectrogram_buffer as doodle_spec
    from plugins.doodle_jump import workspace

    for module in (view_eeg, workspace, doodle_protocol, doodle_spec):
        expected = payload.joinpath(*module.__name__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise SystemExit(f"Expected {expected}, imported {module.__file__}")

    args = view_eeg.parse_args(["--simulate", "--open-plugin", "doodle_jump"])
    app, _pipeline = view_eeg.build_pipeline(args)
    try:
        app.viewer.timer.stop()
        app.viewer.plugin_host.unmount_all()
    finally:
        app.window.close()
    print(f"Verified extracted payload at {payload} (plugins={ids})")
