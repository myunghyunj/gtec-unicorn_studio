"""Round-trip the optional Guided Demo ledger through a real checksummed .gteg file."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from gteg_format import ALPHA_10HZ_COLUMNS, read_gteg, write_gteg
from plugins.doodle_jump.archive_timeline import ArchiveReplayTimeline
from plugins.doodle_jump.protocol_analysis import PROTOCOL_MEMBER, read_protocol, summarize_run, summary_text
from plugins.doodle_jump.session_tape import GameSessionTape, enrich_gteg_with_game_session


def snapshot(run="demo", *, start=10.0, phase="practice"):
    fields = dict(span_id=phase + "-1", step_id=phase, stage=phase, condition="feedback", cycle=0,
                  attempt=1, presentation=phase, world_mode=phase, character_visible=True,
                  feedback_enabled=True, requested_s=start - .02, acknowledged_onset_s=start,
                  scheduled_measurement_end_s=start + 3.0)
    rows = []

    def add(kind, **values):
        rows.append(dict(schema_version=1, protocol_run_id=run, row_seq=len(rows), record_type=kind, **values))

    add("phase", event="scene_requested", requested_s=start-.02, presentation=phase)
    add("phase", event="scene_presented", **fields)
    # A delayed clean update, a dirty gap, then two contiguous new estimates.
    for i, (clean, online) in enumerate(((True, True), (True, False), (False, False), (True, True), (True, True))):
        end = start + 2.0 + i * .1
        endpoint = 500 + i * 25
        add("feature", span_id=fields["span_id"], stage=phase, source_segment_id=1,
            source_start_sample=endpoint + 1000 - 499, source_end_sample=endpoint + 1000,
            recorded_start_sample=endpoint-499, recorded_end_sample=endpoint, window_start_s=end - 1.996,
            window_end_s=end, processed_s=end + (.8 if not online else .02), frame_received_s=end+.005,
            power_uv2=16. if clean else math.nan, clean=clean, analysis_valid=clean,
            feedback_valid=online, live_control_permitted=online, boost_command=.5 if online else None,
            exclusion_reason="" if clean else "unclean_window",
            feedback_reason="" if online else ("stale_for_feedback" if clean else "unclean_window"))
    add("jump", action_kind="landing", feature_id="1:1600", applied_boost=.5, jump_velocity=680.)
    add("phase", event="phase_end", **fields, measurement_end_s=start+3., actual_presentation_end_s=start+3.2)
    add("run", event="end", status="complete")
    return {"protocol_rows": rows, "protocol_metadata": {"schema_version": 1, "member": PROTOCOL_MEMBER,
            "run_ids": [run], "runs": {run: {"status": "complete",
            "calibration": {"baseline_uv2": 10., "target_uv2": 12.5}}}}}


class GuidedArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name, "capture.gteg")
        n = 1500
        self.counters = (2**27 + np.arange(n)).astype(np.uint32)
        raw = np.zeros((n, 17), dtype=np.float32)
        raw[:, 15], raw[:, 16] = self.counters, 1.
        self.kw = dict(raw_eeg=raw, timestamps=np.column_stack((np.arange(n), 10 + np.arange(n)/250)),
                       events=[], counters_u32=self.counters,
                       manifest_extra={"source_mode": "synthetic_test", "acquisition_source": "simulator",
                                       "test_signal": False, "start_mono_s": 10.,
                                       "game": {"lab": {"preserve": 42}}, "other_plugin": {"ver": 7}},
                       extra_members={"lab_notes.bin": b"\xff\x07\x00"})
        write_gteg(self.path, **self.kw)

    def hashes(self):
        with zipfile.ZipFile(self.path) as zf:
            return {name: hashlib.sha256(zf.read(name)).digest()
                    for name in ("raw_eeg.npy", "timestamps.npy", "counters.npy", "lab_notes.bin")}

    def test_tape_is_detached_and_multiple_run_ids_survive_a_retry(self):
        tape = GameSessionTape()
        tape.begin_recording(start_mono_s=10)
        first = snapshot()
        tape.record_protocol_snapshot(first)
        first["protocol_rows"][0]["presentation"] = "mutated"
        before = tape.peek_payload()
        tape.record_protocol_snapshot(snapshot("second", start=13.5, phase="game"))
        after = tape.end_recording()
        self.assertEqual(len(before["protocol_rows"]), len(first["protocol_rows"]))
        self.assertEqual(before["protocol_rows"][0]["presentation"], "practice")
        after["events"] = [{"phase": "ROUND_START", "event_id": 3, "mono_s": 12.}]
        after["game_state"] = [{"state": "playing", "mono_s": 12.1, "sample_index": 510}]
        after["alpha_10hz"] = np.array([[1, 1, 500, np.nan, 12., 3., 4., 5.]])
        original = self.hashes()
        enrich_gteg_with_game_session(self.path, after)
        first_save = self.path.read_bytes()
        enrich_gteg_with_game_session(self.path, after)
        self.assertEqual(first_save, self.path.read_bytes())
        sess = read_gteg(self.path)
        result = read_protocol(sess)
        self.assertEqual(result.status, "available")
        self.assertEqual(result.metadata["run_ids"], ["demo", "second"])
        self.assertEqual(sess.manifest["version"], "1.0")
        self.assertEqual(sess.manifest["game"]["lab"], {"preserve": 42})
        self.assertEqual(sess.manifest["other_plugin"], {"ver": 7})
        self.assertEqual(sess.alpha_10hz_columns, ALPHA_10HZ_COLUMNS)
        self.assertEqual(original, self.hashes())
        np.testing.assert_array_equal(sess.counters_u32, self.counters)
        self.assertNotIn(b"NaN", sess.extra_members[PROTOCOL_MEMBER])
        summary = result.summaries["demo"]
        self.assertEqual(summary["source"]["acquisition_source"], "simulator")
        self.assertFalse(summary["source"]["test_signal"])
        span = summary["phases"][0]
        self.assertAlmostEqual(span["signal_valid_time_s"], .2)
        self.assertAlmostEqual(span["feedback_active_time_s"], .1)
        self.assertAlmostEqual(span["above_target_fraction"], 1.)
        self.assertEqual(span["eligible_slots"], 10)
        self.assertEqual(span["clean_coverage"], .4)
        self.assertEqual(span["online_coverage"], .3)
        self.assertEqual(span["feedback_exclusions"], {"stale_for_feedback": 1, "unclean_window": 1})
        self.assertEqual(len(summary["preflight_pairs"]), 3)
        self.assertTrue(all(pair["median_log_power_on_minus_off"] is None for pair in summary["preflight_pairs"]))
        self.assertIn("peak score", summary_text(before))

    def test_conflict_and_write_failure_keep_the_original_readable(self):
        enrich_gteg_with_game_session(self.path, snapshot())
        original = self.path.read_bytes()
        changed = snapshot()
        changed["protocol_rows"][2]["power_uv2"] = 2.
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            enrich_gteg_with_game_session(self.path, changed)
        with patch("gteg_format._stream_write_jsonl_to_zip", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                enrich_gteg_with_game_session(self.path, dict(snapshot("next"), game_state=[{"mono_s": 10.}]))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(read_protocol(read_gteg(self.path)).status, "available")

    def test_retry_requires_original_capture_identity(self):
        meta = read_gteg(self.path).manifest
        expected = {key: meta[key] for key in ("created_utc_iso", "start_mono_s")}
        enrich_gteg_with_game_session(self.path, dict(snapshot(), expected_recording=expected))
        saved = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "identity changed"):
            enrich_gteg_with_game_session(self.path, dict(snapshot("another"), expected_recording={"start_mono_s": 99.}))
        self.assertEqual(self.path.read_bytes(), saved)

    def test_cutoff_preserves_command_row_but_excludes_right_endpoint_from_summary(self):
        payload = snapshot()
        closure = payload["protocol_rows"][-2]
        closure["measurement_end_s"] = 12.4
        enrich_gteg_with_game_session(self.path, payload)
        protocol = read_protocol(read_gteg(self.path))
        phase, = protocol.summaries["demo"]["phases"]
        self.assertEqual(phase["eligible_slots"], 4)
        self.assertEqual(phase["exclusions"]["outside_realized_measurement"], 1)
        self.assertAlmostEqual(phase["signal_valid_time_s"], .1)
        self.assertEqual(phase["feedback_active_time_s"], 0.)
        self.assertEqual(protocol.rows[6]["boost_command"], .5)

    def test_partial_probe_with_clean_observations_cannot_produce_completed_pair(self):
        rows = []
        for ordinal, condition in enumerate(("character_off", "character_on")):
            start = 10. + ordinal * 10.
            block = snapshot(start=start, phase="preflight")["protocol_rows"]
            for row in block:
                row = dict(row, row_seq=len(rows))
                if row.get("span_id"):
                    row.update(span_id=condition, cycle=1, condition=condition)
                if row.get("event") in ("scene_presented", "phase_end"):
                    row.update(presentation=condition, scheduled_measurement_end_s=start+10)
                if row.get("event") == "phase_end":
                    measured = 10. if ordinal == 0 else 3.
                    row.update(measurement_end_s=start+measured, actual_presentation_end_s=start+measured)
                if row["record_type"] == "feature":
                    row.update(power_uv2=8. if ordinal else 4., live_control_permitted=False, boost_command=None)
                rows.append(row)
        result = summarize_run(rows, {})
        off, on = result["phases"]
        self.assertTrue(off["timing_complete"])
        self.assertFalse(on["timing_complete"])
        self.assertEqual((on["planned_eligible_slots"], on["observed_eligible_slots"]), (80, 10))
        pair = result["preflight_pairs"][0]
        self.assertEqual(pair["status"], "incomplete_condition")
        self.assertIsNone(pair["median_log_power_on_minus_off"])
        self.assertEqual(pair["on_coverage"], 4/80)
        # Both measurements running their full ten seconds unlock this descriptive contrast.
        end = next(r for r in reversed(rows) if r.get("event") == "phase_end")
        end.update(measurement_end_s=30., actual_presentation_end_s=30.2)
        self.assertAlmostEqual(summarize_run(rows, {})["preflight_pairs"][0]["median_log_power_on_minus_off"], math.log(2.))
        self.assertFalse(result["eligible_source_for_human_analysis"])

    def test_invalid_recorded_coordinates_cannot_enter_analysis(self):
        payload = snapshot()
        row = payload["protocol_rows"][2]
        row.update(recorded_end_sample=1500, recorded_start_sample=1001)
        with self.assertRaisesRegex(ValueError, "outside raw capture"):
            enrich_gteg_with_game_session(self.path, payload)
        row.update(recorded_end_sample=10, recorded_start_sample=None, analysis_valid=False, feedback_valid=False)
        enrich_gteg_with_game_session(self.path, payload)
        stored = read_protocol(read_gteg(self.path)).rows[2]
        self.assertIsNone(stored["recorded_start_sample"])
        self.assertEqual(stored["source_end_sample"], 1500)

    def test_existing_future_member_never_rewritten_by_protocol_v1(self):
        self.kw["manifest_extra"]["game"]["protocol"] = {"schema_version": 42, "custom": True}
        self.kw["extra_members"][PROTOCOL_MEMBER] = b"opaque future bytes"
        write_gteg(self.path, **self.kw)
        enrich_gteg_with_game_session(self.path, {"game_state": [{"mono_s": 11., "state": "idle"}]})
        sess = read_gteg(self.path)
        self.assertEqual(read_protocol(sess).status, "unsupported")
        self.assertEqual(sess.extra_members[PROTOCOL_MEMBER], b"opaque future bytes")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            enrich_gteg_with_game_session(self.path, snapshot())
        self.assertEqual(ArchiveReplayTimeline(sess).protocol_status, "unsupported")
        self.kw["manifest_extra"]["game"]["protocol"]["schema_version"] = 1
        self.kw["extra_members"][PROTOCOL_MEMBER] = (
            b'{"schema_version":1,"protocol_run_id":"x","record_type":"phase","row_seq":1,'
            b'"event":"scene_presented","presentation":"unknown","acknowledged_onset_s":11.0}\n'
        )
        write_gteg(self.path, **self.kw)
        tl = ArchiveReplayTimeline(read_gteg(self.path))
        self.assertEqual(tl.protocol_status, "invalid")
        self.assertIsNone(tl.state_at(1.2)["protocol_presentation"])

    def test_replay_derived_live_capture_never_becomes_new_human_data(self):
        self.kw["manifest_extra"].update(source_mode="live_bluetooth", acquisition_source="live_bluetooth",
                                         test_signal=False, derived_from_replay=True)
        write_gteg(self.path, **self.kw)
        payload = snapshot()
        payload["protocol_metadata"]["runs"]["demo"]["source"] = {"derived_from_replay": False}
        enrich_gteg_with_game_session(self.path, payload)
        session = read_gteg(self.path)
        run = session.manifest["game"]["protocol"]["runs"]["demo"]
        self.assertTrue(run["source"]["derived_from_replay"])
        self.assertFalse(run["summary"]["eligible_source_for_human_analysis"])
        # A canonical replay-derived re-import can also wrap older protocol metadata.
        del run["source"]["derived_from_replay"]
        run["summary"]["eligible_source_for_human_analysis"] = True
        protocol = read_protocol(session)
        self.assertTrue(protocol.metadata["runs"]["demo"]["source"]["derived_from_replay"])
        result = protocol.summaries["demo"]
        self.assertEqual(result["source"]["acquisition_source"], "live_bluetooth")
        self.assertFalse(result["eligible_source_for_human_analysis"])
        self.assertNotIn("derived_from_replay", run["source"])

    def test_terminal_then_free_play_and_next_run_from_one_borrowed_capture(self):
        for terminal in ("complete", "aborted"):
            with self.subTest(terminal=terminal):
                write_gteg(self.path, **self.kw)
                payload = snapshot()
                rows = payload["protocol_rows"]
                rows[-2]["actual_presentation_end_s"] = 13.
                rows.pop()
                origin = {"schema_version": 1, "protocol_run_id": "demo"}
                if terminal == "complete":
                    for event in ("scene_presented", "ready_end"):
                        rows.append(dict(origin, row_seq=len(rows), record_type="phase",
                                         event=event, presentation=terminal, acknowledged_onset_s=13.,
                                         actual_presentation_end_s=13.))
                rows.append(dict(origin, row_seq=len(rows), record_type="run", event="end",
                                 status=terminal, time_s=13.))
                payload["game_state"] = [
                    {"mono_s": 12.9, "guided_presentation": "practice", "guided_run_id": "demo"},
                    {"mono_s": 13., "guided_presentation": terminal, "guided_run_id": "demo"},
                    {"mono_s": 14., "guided_presentation": "free_play"},
                    {"mono_s": 14.5, "guided_presentation": "instructions"},
                ]
                enrich_gteg_with_game_session(self.path, payload)
                enrich_gteg_with_game_session(self.path, snapshot("next", start=15., phase="game"))
                tl = ArchiveReplayTimeline(read_gteg(self.path))
                self.assertEqual(tl.presentation_at(12.999)["presentation"], "practice")
                for t in (13., 13.001, 13.999):
                    view = tl.state_at(t-10)
                    self.assertEqual(view["protocol_presentation"]["presentation"], terminal)
                    self.assertEqual(view["protocol_run_id"], "demo")
                    self.assertIsNotNone(view["protocol_summary"])
                self.assertIsNone(tl.presentation_at(14.))
                self.assertEqual(tl.presentation_at(14.5)["presentation"], "instructions")
                self.assertEqual(tl.presentation_at(15.)["protocol_run_id"], "next")
                self.assertEqual(tl.presentation_at(15.)["presentation"], "game")

    def test_software_terminal_after_last_raw_scan_is_reachable_without_extra_samples(self):
        payload = snapshot()
        rows = payload["protocol_rows"]
        for event in ("scene_presented", "ready_end"):
            rows.append({"schema_version": 1, "protocol_run_id": "demo", "record_type": "phase",
                         "row_seq": len(rows), "event": event, "presentation": "complete",
                         "acknowledged_onset_s": 16.125, "actual_presentation_end_s": 16.125})
        enrich_gteg_with_game_session(self.path, payload)
        tl = ArchiveReplayTimeline(read_gteg(self.path))
        self.assertEqual(tl.duration_s, 6.125)
        end = tl.state_at(tl.duration_s)
        self.assertEqual(end["sample_index"], 1500)
        self.assertEqual(end["protocol_presentation"]["presentation"], "complete")
        self.assertEqual(end["protocol_run_id"], "demo")
        self.assertIsNotNone(end["protocol_summary"])

    def test_overlay_and_borrowed_run_coverage_have_separate_origins(self):
        payload = snapshot(start=12.)
        payload["events"] = [{"phase": "GAME_RECORD_ATTACH", "mono_s": 11.0, "next_recorded_sample": 250}]
        run = payload["protocol_metadata"]["runs"]["demo"]
        run.update(status="aborted", run_start_mono_s=12., attachment_s=12., attachment_recorded_sample=500,
                   capture_complete=True, unavailable_intervals=[])
        enrich_gteg_with_game_session(self.path, payload)
        session = read_gteg(self.path)
        overlay = session.manifest["game"]
        self.assertFalse(overlay["capture_complete"])
        self.assertEqual((overlay["coverage_start_mono_s"], overlay["coverage_start_recorded_sample"]), (11., 250))
        gap, = overlay["unavailable_intervals"]
        self.assertEqual((gap["recorded_start_sample"], gap["recorded_end_sample_exclusive"]), (0, 250))
        self.assertEqual((gap["start_mono_s"], gap["end_mono_s"]), (10., 11.))
        result = read_protocol(session).summaries["demo"]
        self.assertEqual(result["run_status"], "aborted")
        self.assertTrue(result["capture_complete"])
        self.assertEqual(result["unavailable_intervals"], [])
        self.assertEqual((result["coverage_start_mono_s"], result["coverage_start_recorded_sample"]), (12., 500))

    def test_partial_import_uses_real_start_and_preserves_missing_intervals_across_retry(self):
        payload = snapshot()
        run = payload["protocol_metadata"]["runs"]["demo"]
        run.update(run_start_mono_s=8., status="complete", unavailable_intervals=[
            {"reason": "external_gap", "start_mono_s": 11., "end_mono_s": 11.5}
        ])
        enrich_gteg_with_game_session(self.path, payload)
        session = read_gteg(self.path)
        result = read_protocol(session).summaries["demo"]
        self.assertFalse(result["capture_complete"])
        self.assertEqual(result["run_status"], "complete")
        self.assertEqual((result["coverage_start_mono_s"], result["coverage_start_recorded_sample"]), (10., 0))
        self.assertEqual(result["phases"][0]["clean_slots"], 0)
        self.assertEqual(result["phases"][0]["exclusions"]["unavailable_capture_interval"], 4)
        self.assertIn({"reason": "missing_run_prefix", "start_mono_s": 8., "end_mono_s": 10.},
                      result["unavailable_intervals"])
        run.update(capture_complete=True, unavailable_intervals=[])
        enrich_gteg_with_game_session(self.path, payload)
        stored = read_gteg(self.path).manifest["game"]["protocol"]["runs"]["demo"]
        self.assertFalse(stored["capture_complete"])
        self.assertEqual(stored["unavailable_intervals"], result["unavailable_intervals"])
        # Read an older partial import directly. A nonzero recorder offset alone proves no cut.
        run = session.manifest["game"]["protocol"]["runs"]["demo"]
        for key in ("coverage_start_mono_s", "coverage_start_recorded_sample", "capture_complete", "unavailable_intervals"):
            run.pop(key)
        read_only = read_protocol(session).summaries["demo"]
        self.assertFalse(read_only["capture_complete"])
        del run["run_start_mono_s"]
        run["attachment_s"], run["attachment_recorded_sample"] = 10., 200
        unknown = read_protocol(session).summaries["demo"]
        self.assertIsNone(unknown["capture_complete"])
        self.assertIsNone(unknown["unavailable_intervals"])

    def test_legacy_and_guided_readonly_replay_uses_acknowledgements(self):
        legacy = ArchiveReplayTimeline(read_gteg(self.path))
        self.assertEqual(legacy.protocol_status, "absent")
        self.assertIsNone(legacy.state_at(1.)["protocol_presentation"])
        payload = snapshot(start=10.5)
        payload["protocol_rows"][0]["presentation"] = "requested_only"
        enrich_gteg_with_game_session(self.path, payload)
        with patch("plugins.doodle_jump.engine.DoodleJumpEngine.apply_alpha_estimate",
                   side_effect=AssertionError("guided replay executed live control")):
            tl = ArchiveReplayTimeline(read_gteg(self.path))
            self.assertIsNone(tl.state_at(.49)["protocol_presentation"])
            self.assertEqual(tl.state_at(.5)["protocol_presentation"]["presentation"], "practice")
            self.assertEqual(tl.state_at(2.)["snapshot"]["protocol_presentation"]["world_mode"], "practice")
            self.assertIsNone(tl.state_at(3.8)["protocol_presentation"])
            self.assertEqual(tl.state_at(.5)["protocol_presentation"]["presentation"], "practice")
