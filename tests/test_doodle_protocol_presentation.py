"""Participant-visible scenes, software paint acknowledgements, and guided physics."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from plugins.doodle_jump.canvas import DoodleJumpCanvas
from plugins.doodle_jump.engine import BASE_JUMP_VY, SPRING_MULTIPLIER, DoodleJumpEngine
from eeg_nf_dsp import AlphaEstimate
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication


def estimate(power):
    return AlphaEstimate(estimate_index=0, segment_id=1, window_start_sample_index=0,
                         window_end_sample_index=499, delta_samples_in_segment=None,
                         window_end_mono_s=2., po7_uv2=power, oz_uv2=power,
                         po8_uv2=power, composite_uv2=power)


class GuidedWorldTests(unittest.TestCase):
    def test_practice_shares_impulse_and_ignores_steering_score_and_rounds(self):
        engine = DoodleJumpEngine(baseline_uv2=10, target_uv2=120)
        engine.apply_alpha_estimate(estimate(100.))
        launch, = engine.start_practice(mono_s=5, recorded_sample_index=24)
        self.assertEqual((launch["action_kind"], launch["applied_boost"], launch["sample_index"]),
                         ("launch", 0, 24))
        self.assertEqual(launch["jump_velocity"], BASE_JUMP_VY)
        x0 = engine.player_x
        u = engine.apply_alpha_estimate(estimate(15.5))
        self.assertAlmostEqual(u, .28)
        jumps = []
        for i in range(600):
            events = engine.step(1 / 60., key_steer=1, use_tilt=True, mono_s=5 + i / 60)
            jumps.extend(event for event in events if event["phase"] == "JUMP")
            self.assertFalse({"GAME_OVER", "MILESTONE", "ROUND_START"} & {e["phase"] for e in events})
            self.assertEqual((engine.player_x, engine.camera_y, engine.player_vx), (x0, 0., 0.))
        self.assertGreater(len(jumps), 5)
        for jump in jumps:
            self.assertEqual(jump["platform_kind"], "normal")
            self.assertEqual(jump["action_kind"], "landing")
            self.assertEqual(jump["applied_boost"], u)
            self.assertAlmostEqual(jump["jump_velocity"], BASE_JUMP_VY * (1 + .52 * u))
        self.assertEqual(len(engine.platforms), 1)
        self.assertEqual((engine.round_index, engine.score, engine.best_score), (0, 0, 0))
        self.assertEqual(engine.snapshot(20)["world_mode"], "practice")
        engine.reset_transient_control()
        self.assertEqual((engine.boost_u, engine.aura_level, engine.baseline_uv2, engine.target_uv2),
                         (0., 0., 10., 120.))

    def test_guided_preview_and_game_launch_use_the_same_world(self):
        engine = DoodleJumpEngine(seed=12, baseline_uv2=10.)
        engine.start_practice(mono_s=0.)
        engine.apply_alpha_estimate(estimate(30.))
        for round_number in (1, 2):
            before = engine.snapshot(1.)
            preview = engine.guided_preview("game", 1.)
            self.assertEqual(before, engine.snapshot(1.))
            start, launch = engine.start_round(guided=True, mono_s=1.)
            self.assertEqual(start["round_index"], round_number)
            self.assertEqual(start["seed"], 11 + round_number)
            self.assertEqual(launch["action_kind"], "launch")
            self.assertEqual(launch["applied_boost"], 0.)
            self.assertEqual(preview["platforms"], engine.snapshot(1.)["platforms"])
            self.assertEqual(preview["player_vy"], engine.player_vy)
            self.assertEqual(engine.world_mode, "game")
            x = engine.player_x
            engine.step(.02, key_steer=1)
            self.assertGreater(engine.player_x, x)
        engine.leave_guided_world()
        self.assertEqual((engine.state, engine.world_mode), ("idle", "game"))

    def test_game_spring_event_uses_actual_impulse(self):
        engine = DoodleJumpEngine(world_width=500, seed=5, baseline_uv2=10.)
        engine.start_round(guided=True, mono_s=0)
        for platform in engine.platforms:
            platform.x = engine.player_x - platform.width / 2.0
            platform.kind = "spring"
        boosted = engine.apply_alpha_estimate(estimate(20.))
        for i in range(120):
            events = engine.step(1 / 60., mono_s=i / 60., recorded_sample_index=i)
            jumps = [event for event in events if event["phase"] == "JUMP"]
            if jumps:
                jump, = jumps
                self.assertEqual(jump["sample_index"], i)
                self.assertEqual(jump["jump_velocity"], engine.player_vy)
                self.assertEqual(jump["spring_multiplier"], SPRING_MULTIPLIER)
                self.assertAlmostEqual(jump["jump_velocity"], BASE_JUMP_VY * (1 + .52 * boosted) * 1.45)
                return
        self.fail("expected spring landing")


class ParticipantSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.canvas = DoodleJumpCanvas()
        self.canvas.resize(560, 660)
        self.canvas.show()
        self.app.processEvents()
        self.addCleanup(self.canvas.close)

    def test_static_board_is_invariant_to_feedback_and_only_character_toggles(self):
        c = self.canvas
        hot = dict(state="playing", player_x=4, player_y=94, boost_u=.99, aura_level=1.,
                   score=555, player_vy=10, camera_y=94)
        cold = dict(state="playing", player_x=294, player_y=0, boost_u=0., score=99)
        for mode in ("calibration", "character_on", "character_off"):
            c.set_presentation(mode)
            c.set_snapshot(hot)
            a = c.grab().toImage()
            c.set_snapshot(cold)
            b = c.grab().toImage()
            self.assertEqual(a, b)
            self.assertTrue(c.top_hud.isHidden())
            if mode == "character_on":
                on = b
            if mode == "character_off":
                self.assertNotEqual(on, b)
                self.assertEqual(on.copy(0, 0, on.width(), on.height() // 2),
                                 b.copy(0, 0, on.width(), on.height() // 2))

    def test_terminal_screen_discards_previous_game_message(self):
        c = self.canvas
        c.set_presentation("complete")
        c.set_snapshot({"guided_message": "Game round still active"})
        previous = c.grab().toImage()
        c.set_snapshot({"guided_message": "Choose another round"})
        self.assertEqual(previous, c.grab().toImage())

    def test_acks_match_visible_paint_once_and_input_cannot_skip_static_phases(self):
        c = self.canvas
        ack, starts, pauses = [], [], []
        c.scenePresented.connect(lambda *args: ack.append(args))
        c.startOrRestartRequested.connect(lambda: starts.append(True))
        c.pauseToggleRequested.connect(lambda: pauses.append(True))
        c.set_presentation("calibration", 2, 4)
        c.set_presentation("character_off", 2, 5)
        self.assertEqual(ack, [])
        self.app.processEvents()
        self.assertEqual([a[:2] for a in ack], [(2, 5)])
        c.repaint()
        self.assertEqual(len(ack), 1)
        for key in (Qt.Key.Key_Space, Qt.Key.Key_P, Qt.Key.Key_Right):
            QTest.keyClick(c, key)
        self.assertFalse(starts or pauses)
        c.set_presentation("practice")
        QTest.keyPress(c, Qt.Key.Key_D)
        self.assertEqual(c.key_steer, 0)
        QTest.keyClick(c, Qt.Key.Key_P)
        self.assertEqual(pauses, [True])
        c.set_presentation("game")
        self.assertEqual(c.key_steer, 0.)
        QTest.keyPress(c, Qt.Key.Key_A)
        self.assertEqual(c.key_steer, -1.)
        c.set_snapshot({"state": "game_over"})
        QTest.keyClick(c, Qt.Key.Key_Space)
        self.assertEqual(starts, [True])
        c.set_presentation("ready", 2, 6)
        c.set_replay_mode(True)
        self.app.processEvents()
        self.assertEqual(len(ack), 1)
        QTest.keyClick(c, Qt.Key.Key_Space)
        self.assertEqual(starts, [True])
