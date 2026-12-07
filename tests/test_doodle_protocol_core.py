"""Focused tests for scientific/behavioral contracts, not UI or hardware claims."""
from dataclasses import replace
import math
import unittest

from plugins.doodle_jump.protocol_core import (
    AlphaWindow, CalibrationRejected, CalibrationSummary, PhaseSpan, ProtocolConfig,
    Stage, alpha_control, annotate_window, build_plan, calibrate,
    effective_gravity, normal_jump_velocity, paired_preflight_difference, summarize_phase,
)


class ProtocolCoreTests(unittest.TestCase):
    def setUp(self):
        self.config = ProtocolConfig()
        self.plan = build_plan(self.config)
        self.cal_span = PhaseSpan("cal-attempt-1", self.plan[0], 0.0, 20.0)

    def window(self, end, *, power=10.0, clean=True, segment=1, lag=0.01, end_sample=None):
        sample = int(round(end * 250)) if end_sample is None else end_sample
        return AlphaWindow(segment, sample - 499, sample, end - 499 / 250, end,
                           end + lag, power, clean, sample - 499, sample,
                           "artifact" if not clean else "")

    def rows(self, span, count, *, start=2.0, power=10.0):
        return [annotate_window(self.window(start + i * 0.1, power=power), [span], self.config)
                for i in range(count)]

    def test_four_stages_expand_to_nine_timed_steps(self):
        self.assertEqual(len(self.plan), 9)
        self.assertEqual([s.stage for s in self.plan], [Stage.CALIBRATION] + [Stage.PREFLIGHT] * 6 + [Stage.PRACTICE, Stage.GAME])
        self.assertEqual([s.condition for s in self.plan[1:7]], ["character_off", "character_on"] * 3)
        self.assertTrue(all(not s.feedback_enabled for s in self.plan[:7]))
        self.assertEqual(self.plan[-2].world_mode, "practice")

    def test_calibration_requires_real_coverage_no_fallback_or_duplicate_credit(self):
        rows = self.rows(self.cal_span, 144)  # exactly 80% of 180 expected slots
        result = calibrate(rows + rows, self.cal_span, self.config)
        self.assertEqual((result.expected_slots, result.valid_slots), (180, 144))
        self.assertAlmostEqual(result.baseline_uv2, 10.0)
        self.assertAlmostEqual(result.target_uv2, 12.5)
        self.assertFalse(result.used_fallback)
        with self.assertRaises(CalibrationRejected):
            calibrate(rows[:143], self.cal_span, self.config)
        with self.assertRaises(CalibrationRejected):
            calibrate([], self.cal_span, self.config)
        with self.assertRaises(CalibrationRejected):
            calibrate(self.rows(self.cal_span, 180, power=0.0), self.cal_span, self.config)

    def test_calibration_target_matches_iqr_rule(self):
        rows = [annotate_window(self.window(2 + i * .1, power=5.0 if i < 90 else 25.0),
                                [self.cal_span], self.config) for i in range(180)]
        result = calibrate(rows, self.cal_span, self.config)
        self.assertEqual((result.baseline_uv2, result.iqr_uv2, result.target_uv2), (15.0, 20.0, 25.0))

    def test_presentation_overrun_does_not_extend_calibration_measurement(self):
        overrun = replace(self.cal_span, end_s=20.12)
        rows = self.rows(overrun, 180)
        late = annotate_window(self.window(20.1), [overrun], self.config)
        self.assertEqual(late.exclusion_reason, "after_scheduled_measurement_end")
        result = calibrate(rows + [late], overrun, self.config)
        self.assertEqual(result.expected_slots, 180)
        with self.assertRaises(CalibrationRejected):
            calibrate(rows, replace(self.cal_span, end_s=19.9), self.config)

    def test_source_windows_determine_labels_and_boundary_exclusion(self):
        off = PhaseSpan("off1", self.plan[1], 20.0, 30.0)
        on = PhaseSpan("on1", self.plan[2], 30.0, 40.0)
        row = annotate_window(self.window(29.9, lag=1.0), [off, on], self.config)
        self.assertEqual(row.span_id, "off1")  # processed after ON began
        self.assertTrue(row.analysis_valid)
        self.assertFalse(row.feedback_valid)
        self.assertEqual(row.feedback_reason, "stale_for_feedback")
        crossing = annotate_window(self.window(30.1), [off, on], self.config)
        self.assertEqual(crossing.span_id, "on1")
        self.assertEqual(crossing.exclusion_reason, "crosses_phase_onset")
        self.assertTrue(annotate_window(self.window(32.0), [off, on], self.config).analysis_valid)
        self.assertFalse(annotate_window(self.window(40.0), [off, on], self.config).analysis_valid)

    def test_quality_missing_recording_and_pause_are_rejected(self):
        dirty = annotate_window(self.window(5.0, clean=False), [self.cal_span], self.config)
        self.assertFalse(dirty.analysis_valid)
        no_recording = replace(self.window(5.0), recorded_start_sample=None, recorded_end_sample=None)
        self.assertEqual(annotate_window(no_recording, [self.cal_span], self.config).exclusion_reason,
                         "unrecorded_or_incomplete_recorded_window")
        practice = PhaseSpan("practice1", self.plan[-2], 0.0, 120.0, pauses=((10.0, 20.0),))
        self.assertFalse(annotate_window(self.window(21.0), [practice], self.config).analysis_valid)
        self.assertTrue(annotate_window(self.window(22.0), [practice], self.config).analysis_valid)

    def test_finite_values_and_overlap_validation(self):
        self.assertFalse(annotate_window(self.window(5, power=float("nan")), [self.cal_span], self.config).analysis_valid)
        overlapping = PhaseSpan("bad", self.plan[1], 1.0, 10.0)
        with self.assertRaises(ValueError):
            annotate_window(self.window(5), [self.cal_span, overlapping], self.config)
        with self.assertRaises(ValueError):
            ProtocolConfig(min_calibration_coverage=float("nan"))

    def test_sample_duration_and_future_clock_corruption_invalidate_analysis(self):
        zero_duration = replace(self.window(5), window_start_s=5)
        future = self.window(5, lag=-0.1)
        for window, reason in ((zero_duration, "sample_time_duration_mismatch"),
                               (future, "source_time_in_future")):
            row = annotate_window(window, [self.cal_span], self.config)
            self.assertFalse(row.analysis_valid)
            self.assertFalse(row.feedback_valid)
            self.assertEqual(row.exclusion_reason, reason)

    def test_segment_anchor_rejects_inconsistent_sample_clock(self):
        anchor = self.window(5)
        bad = self.window(10, end_sample=anchor.source_end_sample + 25)
        row = annotate_window(bad, [self.cal_span], self.config, segment_anchor=anchor)
        self.assertEqual(row.exclusion_reason, "segment_sample_time_mismatch")
        rows = [annotate_window(w, [self.cal_span], self.config) for w in (anchor, bad)]
        summary = summarize_phase(rows, self.cal_span.span_id, self.config)
        self.assertEqual(summary.valid_hop_time_s, 0)
        self.assertEqual(summary.accepted_updates, 1)

    def test_calibration_rejects_time_slots_with_inconsistent_sample_cadence(self):
        rows = [annotate_window(self.window(2 + i * .1, end_sample=500 + i),
                                [self.cal_span], self.config) for i in range(180)]
        with self.assertRaises(CalibrationRejected):
            calibrate(rows, self.cal_span, self.config)

    def test_boost_mapping_is_baseline_relative_and_target_independent(self):
        cal = CalibrationSummary(10, 0, 12.5, 180, 180, 1, 180)
        boost = 0.0
        for _ in range(100):
            boost = alpha_control(10, cal, boost).boost
        self.assertAlmostEqual(boost, (1.0 - .85) / .70)
        a = alpha_control(15.5, cal, 0)
        b = alpha_control(15.5, replace(cal, target_uv2=100), 0)
        self.assertEqual(a.boost, b.boost)
        self.assertTrue(a.target_reached)
        self.assertFalse(b.target_reached)
        self.assertAlmostEqual(a.boost, .28)
        self.assertEqual(alpha_control(0, cal, 0).boost, 0)

    def test_normal_jump_and_updraft_preserve_existing_physics(self):
        self.assertEqual(normal_jump_velocity(0), 540)
        self.assertAlmostEqual(normal_jump_velocity(1), 820.8)
        self.assertEqual(effective_gravity(1, ascending=False), 1280)
        self.assertAlmostEqual(effective_gravity(1, ascending=True), 921.6)

    def test_time_uses_hops_and_does_not_bridge_bad_data_or_duplicate_windows(self):
        practice = PhaseSpan("p", self.plan[-2], 0.0, 120.0)
        rows = self.rows(practice, 10, power=20)
        summary = summarize_phase(rows + rows, "p", self.config, target_uv2=12.5)
        self.assertAlmostEqual(summary.valid_hop_time_s, .9)
        self.assertAlmostEqual(summary.above_target_fraction, 1)
        self.assertEqual(summary.accepted_updates, 10)
        rows[5] = annotate_window(self.window(2.5, power=20, clean=False), [practice], self.config)
        summary = summarize_phase(rows, "p", self.config, target_uv2=12.5)
        self.assertAlmostEqual(summary.valid_hop_time_s, .7)

    def test_source_segment_gap_breaks_time_and_empty_results_are_null(self):
        practice = PhaseSpan("p", self.plan[-2], 0.0, 120.0)
        rows = self.rows(practice, 2, power=20)
        rows.append(annotate_window(self.window(2.2, power=20, segment=2), [practice], self.config))
        self.assertAlmostEqual(summarize_phase(rows, "p", self.config).valid_hop_time_s, .1)
        empty = summarize_phase([], "p", self.config, target_uv2=12.5)
        self.assertIsNone(empty.median_log_power)
        self.assertIsNone(empty.above_target_fraction)

    def test_preflight_reports_paired_log_contrast_not_learning(self):
        off = PhaseSpan("off", self.plan[1], 0, 10)
        on = PhaseSpan("on", self.plan[2], 10, 20)
        off_summary = summarize_phase(self.rows(off, 80, power=10), "off", self.config)
        on_summary = summarize_phase(self.rows(on, 80, start=12, power=20), "on", self.config)
        self.assertAlmostEqual(paired_preflight_difference(off_summary, on_summary), math.log(2))


if __name__ == "__main__":
    unittest.main()
