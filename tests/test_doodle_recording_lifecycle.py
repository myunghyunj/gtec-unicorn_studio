"""Normal host/DSP paths for feedback expiry, recorder ownership and raw-only recovery."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


def run_probe(directory):
    import numpy as np
    import view_eeg
    from PySide6.QtWidgets import QApplication
    from gteg_format import read_gteg
    from plugins.doodle_jump.protocol_analysis import read_protocol

    app, pipeline = view_eeg.build_pipeline(view_eeg.parse_args(["--simulate", "--open-plugin", "doodle_jump"]))
    viewer = app.viewer
    plugin = viewer.plugin_host.open_plugin("doodle_jump")
    ws, rec = plugin.workspace, viewer.recording
    qt = QApplication.instance()
    app.window.show()
    plugin.activate_page()
    qt.processEvents()
    viewer.timer.stop()
    ws._tick_timer.stop()
    origin = time.monotonic()
    scans = 0
    gui_offset = 0
    ws._clock = lambda: origin + scans / 250 + gui_offset
    ws.protocol.clock = ws._clock

    def push(seconds, *, motion=False, drain=True):
        nonlocal scans
        for _ in range(round(seconds * 10)):
            indices = np.arange(scans, scans + 25)
            alpha = 40 * np.sin(2 * np.pi * 10 * indices / 250)
            eeg = np.broadcast_to(alpha[:, None], (25, 8)).astype(np.float32).copy()
            tel = np.zeros((25, 9), dtype=np.float32)
            tel[:, 2], tel[:, 6], tel[:, 7], tel[:, 8] = 2 if motion else 1, 95, indices + 1, 1
            scans += 25
            viewer.buffer.recorder.capture(eeg, tel, origin + scans / 250)
            assert viewer.buffer.flush_raw_listeners()
            if drain:
                ws._on_tick()

    def wait_for(predicate):
        limit = time.monotonic() + 15
        while time.monotonic() < limit and not predicate():
            qt.processEvents()
            ws._on_tick()
            time.sleep(.002)
        assert predicate()

    try:
        # Free Play uses its unrecorded stream. Dirty, late and expired control
        # cannot reward the player; a clean full window restores the controller.
        ws.start_round()
        push(2.5)
        assert ws.engine.boost_u > 0
        push(.1, motion=True)
        assert ws.engine.boost_u == 0
        push(.2)
        assert ws.engine.boost_u == 0
        push(3.0)
        assert ws.engine.boost_u > 0
        gui_offset = 12
        push(.1)
        assert ws.engine.boost_u == 0
        gui_offset = 0
        push(15)
        assert ws.engine.boost_u > 0
        gui_offset = .75
        ws._on_tick()
        assert ws.engine.boost_u == 0
        gui_offset = 0

        # Two guided runs deliberately borrow one host recording. Neither Stop
        # nor the first run's stale paint can stop or move the new run.
        ws.set_guided_mode(True)
        path = directory / "borrowed.gteg"
        assert rec.start_to(path, overwrite=True)
        assert not ws.start_guided_demo(attach_existing=False)
        assert ws.start_guided_demo(attach_existing=True)
        old = ws.protocol.pending
        ws.stop_guided_demo("test_partial")
        assert viewer.buffer.recorder.recording
        assert ws.start_guided_demo(attach_existing=True)
        assert not ws.protocol.on_scene_presented(old.generation, old.request_id, ws._clock())
        pending = ws.protocol.pending
        ws._guided_scene_presented(pending.generation, pending.request_id, ws._clock())
        push(3.0)
        prior_count = len(ws.protocol.freeze_protocol_snapshot()["protocol_rows"])
        push(.1, drain=False)
        tail = np.zeros((1, 9), dtype=np.float32)
        tail[0, [2, 6, 7, 8]] = [3.0, 95, scans + 1, 1]
        scans += 1
        viewer.buffer.recorder.capture(np.zeros((1, 8), dtype=np.float32), tail, origin + scans / 250)
        assert viewer.buffer.flush_raw_listeners()
        ws._on_tick()
        features = [r for r in ws.protocol.freeze_protocol_snapshot()["protocol_rows"][prior_count:]
                    if r["record_type"] == "feature"]
        assert features and all(r["clean"] and r["guard_hold"] and not r["calibration_eligible"] for r in features)
        push(.3, drain=False)  # Accepted by the host, still queued at the GUI seal.
        with patch("plugins.doodle_jump.workspace.enrich_gteg_with_game_session",
                   side_effect=OSError("injected archive write failure")):
            rec.finish()
            wait_for(lambda: rec.worker is None)
        assert ws.protocol.state == "aborted"
        assert "Raw archive only" in ws.guided_note.text()
        assert plugin.guided_recovery_target == path
        original = read_gteg(path)
        assert read_protocol(original).status == "absent"

        # A later capture can run independently while the original frozen payload retries.
        next_path = directory / "next.gteg"
        assert rec.start_to(next_path, overwrite=True)
        assert ws.start_guided_demo(attach_existing=True)
        next_run = ws.protocol.run_id
        plugin.retry_guided_save()
        wait_for(lambda: not plugin.guided_retry_in_progress)
        assert plugin.guided_recovery_target is None
        assert ws.protocol.run_id == next_run and ws.protocol.attached
        recovered = read_gteg(path)
        assert np.array_equal(original.raw_eeg, recovered.raw_eeg)
        assert np.array_equal(original.counters_u32, recovered.counters_u32)
        protocol = read_protocol(recovered)
        assert len(protocol.metadata["runs"]) == 2
        assert any(row.get("processing_context") == "save_worker" for row in protocol.rows)
        # A painted calibration that disappears behind another viewer page must
        # end as partial; an explicitly borrowed capture stays open.
        next_pending = ws.protocol.pending
        ws._guided_scene_presented(next_pending.generation, next_pending.request_id, ws._clock())
        assert ws.protocol.state == "running"
        viewer.pages.setCurrentWidget(viewer.montage)
        qt.processEvents()
        ws._on_tick()
        assert ws.protocol.state == "aborted" and ws.protocol.terminal_reason == "presentation_hidden"
        assert viewer.buffer.recorder.recording
        rec.finish()
        wait_for(lambda: rec.worker is None)

        # A plugin mounted after the raw recorder already accepted scans stores
        # the actual mount time and prefix length, without inventing earlier game state.
        from plugins.doodle_jump.plugin import DoodleJumpPlugin
        late_path = directory / "late.gteg"
        assert rec.start_to(late_path, overwrite=True)
        push(.4)
        origin_s = viewer.buffer.recorder.start_monotonic
        late = DoodleJumpPlugin()
        before = time.monotonic()
        late_ws = late.mount(viewer, viewer.buffer)
        after = time.monotonic()
        payload = late_ws.tape.peek_payload()
        first = payload["events"][0]
        assert first["phase"] == "GAME_RECORD_ATTACH" and first["sample_index"] == 99
        assert first["next_recorded_sample"] == payload["game_manifest"]["unobserved_prefix_samples"] == 100
        assert origin_s < before <= first["mono_s"] <= after
        assert payload["game_state"][0]["mono_s"] == first["mono_s"]
        late.unmount()
        rec.finish()
        wait_for(lambda: rec.worker is None)
    finally:
        if viewer.buffer.recorder.recording:
            rec.finish()
        if rec.worker is not None:
            rec.worker.wait(15000)
            qt.processEvents()
        viewer.plugin_host.unmount_all()
        app.window.close()
        qt.processEvents()
        del pipeline


class GuidedRecordingLifecycleTest(unittest.TestCase):
    def test_host_and_dsp_paths(self):
        result = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-m", "tests.test_doodle_recording_lifecycle"],
            cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run_probe(Path(folder))
