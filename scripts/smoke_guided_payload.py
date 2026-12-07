"""Run the real simulated Guided Demo test from an extracted native distribution."""
import os
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("Run this smoke test with python -I to exclude the source checkout from imports")
    payload = Path(sys.argv[1]).resolve(strict=True)
    if not (payload / "docs" / "GUIDED_DEMO.md").is_file():
        raise SystemExit(f"Missing user guide in {payload}")
    test = Path(__file__).resolve().parents[1] / "tests" / "test_doodle_guided_e2e.py"
    sys.path[:0] = [str(payload), str(payload / "src")]
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    import view_eeg
    from plugins.doodle_jump import protocol_adapter, protocol_analysis, protocol_core, workspace

    for module in (view_eeg, protocol_core, protocol_adapter, protocol_analysis, workspace):
        expected = payload.joinpath(*module.__name__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise SystemExit(f"Expected {expected}, imported {module.__file__}")
    sys.argv = [str(test), "--smoke", *sys.argv[2:]]
    runpy.run_path(str(test), run_name="__main__")
