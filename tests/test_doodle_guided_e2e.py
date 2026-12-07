"""Drive the actual simulated host, recorder, Qt presentation and archive replay.

The only substituted inputs are time, the file chooser and deterministic raw
samples. Native CI also runs the same exercise against an extracted package.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


def exercise(directory: Path, *, screenshots: bool = False) -> None:
    import numpy as np
    import view_eeg
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from gteg_format import read_gteg
    from nf_doodle_replay import summarize_doodle_session
    from plugins.doodle_jump.protocol_analysis import read_protocol

    app, pipeline = view_eeg.build_pipeline(
        view_eeg.parse_args(["--simulate", "--open-plugin", "doodle_jump"])
    )
    viewer = app.viewer
    plugin = viewer.plugin_host.open_plugin("doodle_jump")
    ws = plugin.workspace
    recording = viewer.recording
    qt = QApplication.instance()
    archive_path = directory / "guided-simulation.gteg"
    clock_origin = time.monotonic()
    sample_count = 0
    raw_blocks = []
    app.window.resize(1200, 800)
    app.window.show()
    plugin.activate_page()
    qt.processEvents()
    viewer.timer.stop()
    ws._tick_timer.stop()

    def now():
        return clock_origin + sample_count / 250

    def paint():
        ws.canvas.repaint()
        qt.processEvents()
        ws._on_tick()

    def photograph(name):
        if screenshots:
            paint()
            assert ws.grab().save(str(directory / f"{name}.png"))

    def push(seconds, *, valid=True, amplitude=10.0):
        nonlocal sample_count
        count = round(seconds * 250)
        while count:
            size = min(count, 25)
            indices = np.arange(sample_count, sample_count + size)
            alpha = amplitude * np.sin(2 * np.pi * 10 * indices / 250)
            eeg = np.broadcast_to(alpha[:, None], (size, 8)).astype(np.float32).copy()
            tel = np.zeros((size, 9), dtype=np.float32)
            tel[:, 2], tel[:, 6], tel[:, 7], tel[:, 8] = 1, 88, indices + 1, float(valid)
            sample_count += size
            count -= size
            raw_blocks.append(np.column_stack((eeg, tel)))
            viewer.buffer.recorder.capture(eeg, tel, now())
            assert viewer.buffer.flush_raw_listeners()
            ws._on_tick()
            if ws.protocol.pending is not None:
                paint()

    def click(button):
        assert button.isEnabled(), (button.text(), ws.protocol.state, ws.guided_note.text())
        button.click()
        paint()

    def stage():
        span = ws.protocol.active_span
        return span.step.stage.value if span else None

    try:
        ws.mode_combo.setCurrentIndex(ws.mode_combo.findData("guided"))
        ws.guided_practice_s.setValue(20)
        ws.guided_game_s.setValue(30)
        recording.set_input_available(True)
        # The host tags this capture as a simulator session before any frame is admitted.
        with patch("time.monotonic", now), patch.object(recording, "choose_file", return_value=None):
            click(ws.guided_start_button)
            assert not viewer.buffer.recorder.recording
        photograph("instructions")
        with patch("time.monotonic", now), patch.object(recording, "choose_file", return_value=archive_path):
            click(ws.guided_start_button)
            assert viewer.buffer.recorder.recording
            assert stage() == "calibration"
            photograph("calibration")
            # A valid stream with zero alpha must fail calibration without causing a disconnect.
            push(20.7, amplitude=0.0)
            assert ws.protocol.calibration is None
            photograph("calibration-retry")
            click(ws.guided_continue_button)
            push(20.7)
            assert ws.protocol.calibration is not None, ws.guided_note.text()
            photograph("calibration-passed")
            click(ws.guided_continue_button)
            for cycle in range(1, 4):
                for condition, amplitude in (("character_off", 10), ("character_on", 14)):
                    span = ws.protocol.active_span
                    assert span.step.condition == condition and span.step.cycle == cycle
                    if cycle == 1:
                        photograph(condition)
                    # Each scene receives its own full ten seconds.
                    for _ in range(104):
                        if ws.protocol.active_span != span or ws.protocol.state != "running":
                            break
                        push(0.1, amplitude=amplitude)
                    else:
                        raise AssertionError(f"Condition did not advance: {condition}, pair {cycle}")
                    paint()
            photograph("preflight-results")
            click(ws.guided_continue_button)
            assert stage() == "practice"
            push(3.2, amplitude=14)
            photograph("practice")
            click(ws.guided_pause_button)
            push(0.8)
            photograph("paused")
            click(ws.guided_pause_button)
            push(3.8, amplitude=15)
            # A real invalid raw frame must interrupt feedback; acquire usable data again.
            push(0.1, valid=False)
            push(3.5, amplitude=15)
            click(ws.guided_finish_button)
            if stage() != "game":
                click(ws.guided_continue_button)
            assert stage() == "game"
            push(4.1, amplitude=14)
            photograph("game")
            game_span = ws.protocol.active_span
            game_baseline = ws.protocol.calibration
            QTest.keyPress(ws.canvas, Qt.Key.Key_Right)
            for _ in range(60):
                push(0.1, amplitude=14)
                if ws.engine.player_x < 11 or ws.engine.player_x > ws.engine.world_width - 11:
                    break
            QTest.keyRelease(ws.canvas, Qt.Key.Key_Right)
            for _ in range(100):
                push(0.1, amplitude=14)
                if ws.engine.state == "game_over" and ws.guided_round_button.isEnabled():
                    break
            assert ws.engine.state == "game_over", (ws.engine.state, ws.engine.player_x, ws.protocol.state)
            photograph("game-over")
            click(ws.guided_round_button)
            assert ws.protocol.active_span == game_span and ws.protocol.calibration == game_baseline
            push(2.5, amplitude=14)
            click(ws.guided_finish_button)
        timeout = time.perf_counter() + 15
        while recording.worker is not None and time.perf_counter() < timeout:
            qt.processEvents()
            time.sleep(0.005)
        assert recording.worker is None and not recording.last_enricher_warnings, recording.last_enricher_warnings
        photograph("complete")
        session = read_gteg(archive_path, verify_checksums=True)
        raw = np.concatenate(raw_blocks)
        np.testing.assert_array_equal(session.raw_eeg, raw)
        np.testing.assert_array_equal(session.counters_u32, raw[:, 15].astype(np.uint32))
        assert session.manifest["acquisition_source"] == "simulator"
        protocol = read_protocol(session)
        assert len(protocol.summaries) == 1, protocol.status
        summary = next(iter(protocol.summaries.values()))
        pairs = summary["preflight_pairs"]
        assert len(pairs) == 3, pairs
        np.testing.assert_allclose(
            [pair["median_log_power_on_minus_off"] for pair in pairs], 2 * np.log(14 / 10), atol=1e-4,
        )
        assert summary["game"]["round_count"] == 2, summary["game"]
        assert any(row["record_type"] == "jump" and row.get("feature_id") for row in protocol.rows)
        assert any(row["record_type"] == "quality" for row in protocol.rows)
        before = archive_path.read_bytes()
        ws.load_replay_gteg(archive_path)
        assert ws.replay_mode
        # Seek forward and backward into the static OFF/ON conditions.
        phases = [p for p in summary["phases"] if p["stage"] == "preflight"]
        for phase in (phases[1], phases[0]):
            elapsed = phase["acknowledged_onset_s"] - session.manifest["start_mono_s"] + 3
            info = ws.seek_archive_time(elapsed)
            assert info["protocol_presentation"] is not None
            ws._on_tick()
        complete = ws.seek_archive_time(ws._archive_timeline.duration_s)
        assert complete["protocol_presentation"]["presentation"] == "complete", complete["protocol_presentation"]
        ws.exit_replay_mode()
        assert not ws.replay_mode and ws.protocol.state == "idle"
        assert archive_path.read_bytes() == before
        result = summarize_doodle_session(archive_path)
        assert result["guided_demo"]["runs"]
        if screenshots:
            (directory / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Guided simulator: {len(raw)} exact scans, {len(protocol.rows)} protocol rows, three paired probes, save and replay OK")
    finally:
        if viewer.buffer.recorder.recording:
            recording.finish()
        if recording.worker is not None:
            recording.worker.wait(15000)
            qt.processEvents()
        viewer.plugin_host.unmount_all()
        app.window.close()
        qt.processEvents()
        del pipeline


class GuidedWorkflowTest(unittest.TestCase):
    def test_summary_only_keeps_existing_exports_and_reports_legacy_source(self):
        import nf_doodle_replay

        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "sample_replay_check.gteg"
        with tempfile.TemporaryDirectory() as temp:
            export = Path(temp) / "results.json"
            args = ["--gteg", str(fixture), "--summary-only", "--summary-json", str(export)]
            with patch.object(nf_doodle_replay, "render_doodle_replay_mp4") as render:
                self.assertEqual(nf_doodle_replay.main(args), 0)
                self.assertEqual(json.loads(export.read_text(encoding="utf-8"))["guided_demo"]["status"], "absent")
                export.write_bytes(b"previous export")
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(nf_doodle_replay.main(args), 1)
                self.assertEqual(export.read_bytes(), b"previous export")
                render.assert_not_called()

    def test_simulated_run_through_save_and_replay(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        if sys.platform == "win32":
            env.setdefault("QT_QPA_FONTDIR", str(Path(os.environ["WINDIR"]) / "Fonts"))
        completed = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-m", "tests.test_doodle_guided_e2e", "--smoke"],
            cwd=root, env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", required=True)
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    if args.artifacts is None:
        with tempfile.TemporaryDirectory() as directory:
            exercise(Path(directory))
    else:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        exercise(args.artifacts, screenshots=True)
