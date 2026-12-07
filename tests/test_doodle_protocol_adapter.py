"""Exercise the same GUI-owner API used by the Doodle workspace on a deterministic clock."""
from dataclasses import replace
import json
import math
import unittest

import numpy as np

from eeg_nf_dsp import AlphaEstimate, PosteriorAlphaTracker
from plugins.doodle_jump.protocol_adapter import GuidedProtocolAdapter, annotate_tail_estimates, to_protocol_window
from plugins.doodle_jump.protocol_core import ProtocolConfig, alpha_control
from plugins.doodle_jump.protocol_analysis import summarize_run


class GuidedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.calls, self.boost = 0, 0.
        self.adapter = GuidedProtocolAdapter(lambda: self.now, apply_alpha=self.apply,
                                             reset_control=self.clear)
        self.config = ProtocolConfig(practice_s=12., game_s=15.)

    def clear(self):
        self.boost = 0.

    def apply(self, est):
        self.calls += 1
        self.boost = alpha_control(est.oz_uv2, self.adapter.calibration, self.boost).boost
        return self.boost

    def start(self):
        generation = self.adapter.request_start(self.config)
        self.assertTrue(self.adapter.on_recording_started(
            generation, "test-capture", owned=False, metadata={"source_mode": "simulation"},
            recorded_sample=1200))
        return self.ack()

    def ack(self):
        request = self.adapter.pending
        self.assertIsNotNone(request)
        self.assertTrue(self.adapter.on_scene_presented(request.generation, request.request_id, self.now))
        return self.now

    def feature(self, end, power=10., **changes):
        sample = round(end*250)
        return replace(AlphaEstimate(1, 1, sample-499, sample, 25, end, power, power, power, power,
                                     recorded_sample_index=sample, recorded_window_start_sample_index=sample-499,
                                     frame_arrival_mono_s=end+.004), **changes)

    def deliver(self, end, lag=.01, guard_hold=False, **changes):
        self.now = end + lag
        return self.adapter.consume_estimate(self.feature(end, **changes), self.now, guard_hold=guard_hold)

    def advance(self, when):
        self.now = when
        self.adapter.tick(self.now, recording_identity="test-capture")

    def calibrated(self):
        onset = self.start()
        for i in range(180):
            self.deliver(onset + 2 + i*.1)
        self.advance(onset+20.5)
        self.ack()
        self.assertEqual(self.adapter.state, "ready")
        self.assertEqual(self.adapter.calibration.valid_slots, 180)

    def practice(self):
        self.calibrated()
        self.adapter.request_continue()
        for _ in range(6):
            onset = self.ack()
            self.advance(onset+10)
        self.ack()
        self.adapter.request_continue()
        return self.ack()

    def rows(self, kind):
        return [row for row in self.adapter.freeze_protocol_snapshot()["protocol_rows"]
                if row["record_type"] == kind]

    def test_run_records_application_and_plugin_versions(self):
        from eeg_updates import installed_version
        from nf_doodle_plugin import PLUGIN_MANIFEST

        self.start()
        start_row = self.rows("run")[0]
        for metadata in (start_row, start_row["source"]):
            self.assertEqual(metadata["app_version"], installed_version())
            self.assertEqual(metadata["plugin_version"], PLUGIN_MANIFEST["version"])

    def test_recorder_cancel_stale_acks_wrong_id_and_borrowed_ownership(self):
        gen = self.adapter.request_start(self.config)
        self.assertIsNone(self.adapter.request_start(self.config))
        self.assertFalse(self.adapter.on_recording_started(gen+1, "capture", owned=True, metadata={}))
        self.assertTrue(self.adapter.cancel_recording_start(gen))
        self.assertEqual(self.adapter.state, "idle")
        self.start()
        self.assertFalse(self.adapter.owned_recording)
        self.assertFalse(self.adapter.on_scene_presented(gen, 1))
        self.adapter.tick(recording_identity="other")
        self.assertEqual(self.adapter.state, "aborted")
        self.assertEqual(self.adapter.terminal_reason, "recording_ended_or_replaced")
        self.assertFalse(self.adapter.stop())
        self.assertEqual(len([r for r in self.rows("run") if r["event"] == "end"]), 1)

    def test_calibration_bounded_tail_and_frozen_post_cutoff(self):
        onset = self.start()
        for i in range(143):
            self.deliver(onset+2+i*.1)
        self.advance(onset+20)
        self.assertEqual(self.adapter.state, "closing_calibration")
        self.assertFalse(self.adapter.request_continue())
        self.deliver(onset+19.9, lag=.5)
        self.advance(onset+20.5)
        self.assertEqual(self.adapter.calibration.valid_slots, 144)
        result = self.adapter.calibration
        self.deliver(onset+19.8, lag=.8, power=90.)
        self.assertIs(self.adapter.calibration, result)
        self.ack()
        self.assertEqual(self.adapter.state, "ready")
        self.assertEqual(self.calls, 0)

    def test_failed_retries_preserve_both_attempts_and_clear_guard(self):
        onset = self.start()
        for i in range(180):
            self.deliver(onset+2+i*.1, guard_hold=True)
        self.advance(onset+20.5)
        self.ack()
        self.assertEqual(self.adapter.state, "failed")
        self.assertIsNone(self.adapter.calibration)
        self.assertTrue(self.adapter.request_retry())
        onset = self.ack()
        for i in range(144):
            self.deliver(onset+2+i*.1)
        self.advance(onset+20.5)
        self.ack()
        self.assertEqual(self.adapter.state, "ready")
        results = self.rows("summary")
        self.assertEqual([r["attempt"] for r in results], [1, 2])
        self.assertIsNone(results[0]["result"])
        self.assertEqual(results[1]["result"]["valid_slots"], 144)
        self.assertEqual(len(results[1]["accepted_feature_ids"]), 144)

    def test_preflight_late_ack_full_durations_historical_rows_no_control(self):
        self.calibrated()
        self.adapter.request_continue()
        conditions = []
        for _ in range(6):
            start = self.ack()
            conditions.append(self.adapter.presentation)
            self.assertFalse(self.adapter.request_pause_or_resume())
            self.advance(start+13)
            new_request = self.adapter.pending
            self.advance(start+50)
            self.assertIs(self.adapter.pending, new_request)
            overrun = self.adapter.consume_estimate(self.feature(start+11), self.now)
            self.assertEqual(overrun["exclusion_reason"], "after_scheduled_measurement_end")
            late = self.adapter.consume_estimate(self.feature(start+9.5), self.now)
            self.assertTrue(late["analysis_valid"])
            self.assertFalse(late["feedback_valid"])
            self.assertFalse(late["live_control_permitted"])
            self.now += 1
        self.ack()
        self.assertEqual(conditions, ["character_off", "character_on"]*3)
        spans = [r for r in self.rows("phase") if r.get("event")=="phase_end" and r["stage"]=="preflight"]
        self.assertTrue(all(math.isclose(r["display_overrun_s"], 41.) for r in spans))
        self.assertEqual(self.calls, 0)

    def test_dirty_stale_duplicate_and_out_of_order_cannot_reward(self):
        start = self.practice()
        first = self.deliver(start+2)
        self.assertTrue(self.adapter.physics_allowed)
        self.assertAlmostEqual(first["boost_command"], .06)
        self.adapter.tick(self.now+.01)
        self.adapter.consume_estimate(self.feature(start+2), self.now+.01)
        late = self.adapter.consume_estimate(self.feature(start+1.9, oz_valid=False), self.now+.02)
        self.assertFalse(late["live_control_permitted"])
        self.assertTrue(self.adapter.physics_allowed)
        self.assertEqual(self.calls, 1)
        dirty = self.deliver(start+2.1, window_clean=False)
        self.assertFalse(dirty["analysis_valid"])
        self.assertEqual(self.boost, 0)
        for i in range(1, 22):
            result = self.deliver(start+2.1+i*.1)
            # The hold began at processing time, 10 ms after the dirty endpoint.
            self.assertEqual(result["live_control_permitted"], i==21)
        self.advance(start+4.71)
        self.assertFalse(self.adapter.physics_allowed)
        self.assertTrue(any(r["event"]=="hold" and r["reason"]=="feature_timeout" for r in self.rows("quality")))
        self.assertEqual(self.calls, 2)

    def test_pause_frozen_deadline_signal_recovery_and_partial_close(self):
        start = self.practice()
        self.deliver(start+2.)
        self.now = start+3
        self.assertTrue(self.adapter.request_pause_or_resume())
        self.advance(start+18)
        self.assertEqual(self.adapter.remaining_s(), 9.)
        paused = self.deliver(start+18, lag=0)
        self.assertEqual(paused["exclusion_reason"], "crosses_pause")
        self.assertTrue(self.adapter.request_pause_or_resume())
        self.assertEqual(self.adapter.remaining_s(), 9.)
        self.assertFalse(self.adapter.physics_allowed)
        for i in range(1, 21):
            resumed = self.deliver(start+18+i*.1)
        self.assertTrue(resumed["live_control_permitted"])
        self.adapter.tick(self.now, guard_hold=True)
        self.assertFalse(self.adapter.physics_allowed)
        self.now += 1
        self.adapter.stop("unmount")
        end = [r for r in self.rows("phase") if r["event"]=="phase_end"][-1]
        self.assertEqual(end["pauses"], [[start+3, start+18]])
        self.assertEqual(end["scheduled_measurement_end_s"], start+27.)

    def test_game_round_action_linkage_score_and_complete(self):
        self.practice()
        self.adapter.finish()
        self.ack()
        self.assertTrue(self.adapter.request_continue())
        start = self.ack()
        self.adapter.record_action(dict(phase="ROUND_START", seed=123))
        self.adapter.record_action(dict(phase="JUMP", action_kind="launch", applied_boost=0,
                                        jump_velocity=540, platform_kind="normal", spring_multiplier=1))
        feature = self.deliver(start+2.)
        self.adapter.record_action(dict(phase="JUMP", action_kind="landing", applied_boost=self.boost,
                                        jump_velocity=807, platform_kind="spring", spring_multiplier=1.45))
        self.adapter.record_action(dict(phase="GAME_OVER", score=130))
        self.assertFalse(self.adapter.can_restart_round)
        between = self.deliver(start+2.1)
        self.assertFalse(between["live_control_permitted"])
        self.assertTrue(self.adapter.can_restart_round)
        self.adapter.record_action(dict(phase="ROUND_START", seed=124))
        self.assertAlmostEqual(self.adapter.remaining_s(), 15-2.11)
        self.adapter.set_round_score(42)
        self.assertTrue(self.adapter.finish())
        self.ack()
        self.assertEqual(self.adapter.state, "complete")
        jumps = self.rows("jump")
        self.assertIsNone(jumps[0]["feature_id"])
        self.assertEqual(jumps[1]["feature_id"], feature["feature_id"])
        self.assertEqual(jumps[1]["spring_multiplier"], 1.45)
        ends = [r for r in self.rows("run") if r["event"]=="round_end"]
        self.assertEqual([(r["score"], r["seed"]) for r in ends], [(130,123), (42,124)])

    def test_recorded_support_checks_the_interior_without_modifying_legacy_rows(self):
        tracker = PosteriorAlphaTracker(channel_mode="oz")

        def push(start, length, recording_index):
            eeg = np.zeros((length, 8), dtype=np.float32)
            tel = np.zeros((length, 9), dtype=np.float32)
            tel[:, 7] = np.arange(start + 1, start + length + 1)
            tel[:, 8] = 1.
            return tracker.push_frame(eeg, tel, (start+length-1)/250, recording_index)

        push(0, 250, 0)
        push(250, 1, None)
        first, = push(251, 249, 251)
        self.assertEqual(first.to_alpha_10hz_row(use_recorded_index=True)[1:3], [0., 499.])
        self.assertFalse(first.recorded_window_contiguous)
        self.assertIsNone(to_protocol_window(first, self.config, 2.).recorded_start_sample)
        remaining = push(500, 275, 500)
        self.assertFalse(remaining[-2].recorded_window_contiguous)
        self.assertTrue(remaining[-1].recorded_window_contiguous)
        self.assertEqual(to_protocol_window(remaining[-1], self.config, 3.2).recorded_start_sample, 275)

    def test_timely_save_worker_features_report_signal_only_even_during_calibration(self):
        start = self.start()
        hidden_at = start + 2.14
        self.now = start + 2.25  # Hidden-screen callback is handled later.
        self.adapter.stop("screen_hidden", now_s=hidden_at)
        frozen = self.adapter.freeze_protocol_snapshot()
        output = annotate_tail_estimates(frozen, [self.feature(start+2), self.feature(start+2.1)], self.now)
        run = output["protocol_metadata"]["runs"][self.adapter.run_id]
        self.assertIsNone(run["calibration"])
        self.assertEqual(self.rows("phase")[-1]["actual_presentation_end_s"], hidden_at)
        for row in output["protocol_rows"][-2:]:
            self.assertTrue(row["analysis_valid"])
            self.assertFalse(row["calibration_eligible"])
            self.assertFalse(row["feedback_valid"])
            self.assertEqual(row["feedback_reason"], "save_only")
            self.assertIsNone(row["boost_command"])
        summary = summarize_run(output["protocol_rows"], run)["phases"][0]
        self.assertEqual((summary["clean_slots"], summary["online_slots"]), (2, 0))
        self.assertAlmostEqual(summary["signal_valid_time_s"], .1)
        self.assertEqual(summary["feedback_active_time_s"], 0)
        self.assertEqual(frozen, self.adapter.freeze_protocol_snapshot())

    def test_borrowed_recording_tail_keeps_only_endpoints_in_the_run(self):
        start = self.start()
        self.now = start + 3.
        self.adapter.stop("finish_capture")
        frozen = self.adapter.freeze_protocol_snapshot()
        ends = [start-.1, start+.1, start+2., self.now, self.now+.1]
        output = annotate_tail_estimates(frozen, map(self.feature, ends), self.now+1)
        rows = [r for r in output["protocol_rows"] if r["record_type"] == "feature"]
        self.assertEqual([r["window_end_s"] for r in rows], ends[1:3])
        self.assertFalse(rows[0]["analysis_valid"])
        self.assertEqual(rows[0]["exclusion_reason"], "crosses_phase_onset")
        self.assertTrue(rows[1]["analysis_valid"])
        self.assertFalse(rows[1]["feedback_valid"])

    def test_frozen_snapshot_tail_no_control_and_nonfinite_json(self):
        start = self.practice()
        first = self.deliver(start+2.)
        sentinel = self.deliver(start+2.1, recorded_window_start_sample_index=-1)
        self.assertIsNone(sentinel["recorded_start_sample"])
        self.assertFalse(sentinel["analysis_valid"])
        self.now = start+4.
        self.adapter.stop("recording_sealed")
        frozen = self.adapter.freeze_protocol_snapshot()
        tail = annotate_tail_estimates(frozen, [self.feature(start+2), self.feature(start+2.2),
                                               self.feature(start+2.3, float("nan"))], self.now+.5)
        self.assertEqual(len(tail["protocol_rows"])-len(frozen["protocol_rows"]), 2)
        late, invalid = tail["protocol_rows"][-2:]
        self.assertTrue(late["analysis_valid"])
        self.assertFalse(late["live_control_permitted"])
        self.assertIsNone(invalid["power_uv2"])
        self.assertEqual(first["processing_context"], "gui")
        self.assertEqual(late["processing_context"], "save_worker")
        json.dumps(tail, allow_nan=False)
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.adapter.freeze_protocol_snapshot(), frozen)


if __name__ == "__main__":
    unittest.main()
