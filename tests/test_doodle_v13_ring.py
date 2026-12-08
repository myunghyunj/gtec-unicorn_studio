#!/usr/bin/env python3
"""Unit & rendering tests for Doodle Jump v1.3 Target Alpha Bandpower ring (R1)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import Any

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_DIR / "src"
for _p in (SRC_DIR, WORKSPACE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if sys.platform == "darwin" and not os.environ.get("QT_PLUGIN_PATH"):
    _mirror = WORKSPACE_DIR / "qt_plugins_mirror" / "plugins"
    if _mirror.is_dir():
        os.environ["QT_PLUGIN_PATH"] = str(_mirror)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QKeyEvent, QPainter
from PySide6.QtWidgets import QApplication

from eeg_typography import mono_font, ui_font
from plugins.doodle_jump.canvas import DoodleJumpCanvas
from plugins.doodle_jump.engine import DoodleJumpEngine


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        QCoreApplication.setApplicationName("gtec-Unicorn Studio")
        app = QApplication([])
    return app  # type: ignore[return-value]


class _PainterTextSpy:
    """Forwards QPainter calls to a real QPainter(QImage) while capturing drawn texts."""

    def __init__(self, image: QImage) -> None:
        self._painter = QPainter(image)
        self.texts: list[tuple[QRectF, int, str]] = []
        self.fonts: list[QFont] = []

    def drawText(self, *args: Any) -> Any:  # noqa: N802
        if len(args) >= 3 and isinstance(args[0], QRectF) and isinstance(args[2], str):
            self.texts.append((QRectF(args[0]), int(args[1]), args[2]))
        return self._painter.drawText(*args)

    def setFont(self, font: QFont) -> None:  # noqa: N802
        self.fonts.append(QFont(font))
        self._painter.setFont(font)

    def end(self) -> bool:
        return self._painter.end()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._painter, name)


def _base_snapshot(**overrides: Any) -> dict[str, Any]:
    eng = DoodleJumpEngine(seed=42)
    eng.set_baseline(20.0, 25.0)
    snap = eng.snapshot(10.0)
    snap.update(
        {
            "state": "playing",
            "trial_mode": "with_aid",
            "aid_visible": True,
            "signal_ok": True,
            "ring_in_uv2": 100.0,
            "ring_out_uv2": 250.0,
            "alpha_uv2": 175.0,
            "ring_radius_norm": 0.60,
            "ring_zone": "in_ring",
            "boost_u": 1.0,
            "boost_active": True,
        }
    )
    snap.update(overrides)
    return snap


class TestDoodleV13Ring(unittest.TestCase):
    """Tests for flush bottom-right corner, fluorescent palette, responsive sizing, and wording."""

    def setUp(self) -> None:
        self.app = _ensure_qapp()

    def tearDown(self) -> None:
        self.app.processEvents()

    def test_flush_bottom_right_corner_and_non_blue_corner_pixel(self) -> None:
        canvas = DoodleJumpCanvas()
        try:
            for vw, vh in ((1280, 720), (960, 640), (360, 310)):
                canvas.resize(vw, vh)
                canvas.show()
                canvas.set_snapshot(_base_snapshot(ring_zone="under", ring_radius_norm=0.25, boost_active=False, boost_u=0.0), dt_s=0.0)
                self.app.processEvents()

                ring_rect = canvas.concentric_ring_rect
                self.assertAlmostEqual(ring_rect.right(), float(vw), delta=1e-6, msg=f"right edge not flush at {vw}x{vh}")
                self.assertAlmostEqual(ring_rect.bottom(), float(vh), delta=1e-6, msg=f"bottom edge not flush at {vw}x{vh}")

                img = canvas.grab().toImage()
                dpr = img.devicePixelRatio()
                px_x = min(img.width() - 1, int(round((vw - 1) * dpr)))
                px_y = min(img.height() - 1, int(round((vh - 1) * dpr)))
                corner_col = img.pixelColor(px_x, px_y)

                # Must NOT be the dark-sky bottom (#193961 -> R=25, G=57, B=97) and must NOT be blue-dominant
                self.assertNotEqual(
                    (corner_col.red(), corner_col.green(), corner_col.blue()),
                    (25, 57, 97),
                    f"Dark sky gap detected at bottom-right pixel for {vw}x{vh}",
                )
                self.assertGreaterEqual(
                    corner_col.green(),
                    corner_col.blue(),
                    f"Bottom-right corner pixel has blue dominance {corner_col.name()} at {vw}x{vh}",
                )

                # Top-left corner (rx, ry) is outside the 14px arc, while (rx+14, ry) is on the card top edge
                tl_out_x = max(0, int(round(ring_rect.left() * dpr)))
                tl_out_y = max(0, int(round(ring_rect.top() * dpr)))
                tl_out_col = img.pixelColor(tl_out_x, tl_out_y)
                # Outside the rounded top-left corner we see sky/background (not the #00FF88 border)
                self.assertLess(tl_out_col.green(), 140, f"Top-left corner did not appear rounded at {vw}x{vh}")
        finally:
            canvas.close()
            canvas.deleteLater()

    def test_fluorescent_green_mint_palette_and_zero_blue_accents(self) -> None:
        canvas = DoodleJumpCanvas()
        try:
            canvas.resize(960, 640)
            canvas.show()

            # 1. With Aid (in_ring, boost_active=True) -> fluorescent emerald/neon-green annulus & border
            canvas.set_snapshot(_base_snapshot(trial_mode="with_aid", aid_visible=True, ring_zone="in_ring", ring_radius_norm=0.60), dt_s=0.0)
            self.app.processEvents()
            img_in = canvas.grab().toImage()
            ring_rect = canvas.concentric_ring_rect
            dpr = img_in.devicePixelRatio()

            top_y = ring_rect.top() + 23.0
            bot_y = ring_rect.bottom() - 22.0
            avail_w = max(32.0, ring_rect.width() - 16.0)
            avail_h = max(32.0, bot_y - top_y)
            max_r = max(18.0, min(avail_w, avail_h) * 0.47)
            cx = int(round(ring_rect.center().x() * dpr))
            cy = int(round((top_y + avail_h * 0.5) * dpr))
            sample_r = int(round(max_r * 0.71 * dpr))  # inside [R_IN=0.42, R_OUT=0.78], outside 0.60 live circle

            for dx, dy in ((sample_r, 0), (-sample_r, 0), (0, sample_r), (0, -sample_r)):
                c = img_in.pixelColor(cx + dx, cy + dy)
                self.assertGreater(c.green(), 190, f"Expected fluorescent green annulus, got {c.name()}")
                self.assertGreater(c.green(), c.blue() + 60, f"Annulus has too much blue: {c.name()}")
                self.assertGreater(c.green(), c.red() + 100, f"Annulus not green-dominant: {c.name()}")

            # Top border midpoint of ring card should be fluorescent #39FF14
            b_col = img_in.pixelColor(int(round(ring_rect.center().x() * dpr)), int(round(ring_rect.top() * dpr)))
            self.assertGreater(b_col.green(), b_col.blue() + 40, f"Border should be fluorescent green, got {b_col.name()}")

            # 2. Under target (under, radius_norm=0.25) -> base annulus #00D97E + fluorescent mint live circle #00FFA3 (no blue!)
            canvas.set_snapshot(
                _base_snapshot(
                    trial_mode="with_aid",
                    aid_visible=True,
                    ring_zone="under",
                    ring_radius_norm=0.25,
                    alpha_uv2=60.0,
                    boost_active=False,
                    boost_u=0.0,
                ),
                dt_s=0.0,
            )
            self.app.processEvents()
            img_under = canvas.grab().toImage()
            live_under_r = int(round(max_r * 0.25 * dpr))
            c_live_under = img_under.pixelColor(cx + live_under_r, cy)
            self.assertGreater(c_live_under.green(), c_live_under.blue(), f"Under-target circle must be mint, not blue: {c_live_under.name()}")

            for dx, dy in ((sample_r, 0), (-sample_r, 0), (0, sample_r), (0, -sample_r)):
                c_base = img_under.pixelColor(cx + dx, cy + dy)
                self.assertGreater(c_base.green(), 180, f"Base annulus should be vivid #00D97E, got {c_base.name()}")
                self.assertGreater(c_base.green(), c_base.blue() + 40, f"Base annulus must not be teal/blue: {c_base.name()}")

            # 3. Pulse animation stays fluorescent green (#00E676 <-> #39FF14)
            canvas.set_snapshot(_base_snapshot(trial_mode="with_aid", aid_visible=True, ring_zone="in_ring", ring_radius_norm=0.60), dt_s=0.35)
            self.app.processEvents()
            img_pulse = canvas.grab().toImage()
            c_pulse = img_pulse.pixelColor(cx + sample_r, cy)
            self.assertGreater(c_pulse.green(), 210, f"Pulsing annulus should stay fluorescent green, got {c_pulse.name()}")
            self.assertGreater(c_pulse.green(), c_pulse.blue() + 90)

            # 4. Overshoot (amber #FF9E00) and Signal Hold (red #FF3B5C) live circles
            canvas.set_snapshot(
                _base_snapshot(trial_mode="with_aid", aid_visible=True, ring_zone="overshoot", ring_radius_norm=0.88, boost_active=False, boost_u=0.0),
                dt_s=0.0,
            )
            self.app.processEvents()
            img_over = canvas.grab().toImage()
            live_over_r = int(round(max_r * 0.88 * dpr))
            c_over = img_over.pixelColor(cx + live_over_r, cy)
            self.assertGreater(c_over.red(), c_over.blue() + 80, f"Overshoot circle should be amber, got {c_over.name()}")

            canvas.set_snapshot(
                _base_snapshot(trial_mode="with_aid", aid_visible=True, signal_ok=False, ring_zone="in_ring", ring_radius_norm=0.55, boost_active=False, boost_u=0.0),
                dt_s=0.0,
            )
            self.app.processEvents()
            img_hold = canvas.grab().toImage()
            live_hold_r = int(round(max_r * 0.55 * dpr))
            c_hold = img_hold.pixelColor(cx + live_hold_r, cy)
            self.assertGreater(c_hold.red(), c_hold.green() + 40, f"Signal hold circle should be red, got {c_hold.name()}")

            # 5. Without Aid -> annulus masked, trial_badge uses #334155 slate (not #1E40AF blue)
            canvas.set_snapshot(
                _base_snapshot(trial_mode="without_aid", aid_visible=False, ring_zone="in_ring"),
                dt_s=0.0,
            )
            self.app.processEvents()
            self.assertIn("#334155", canvas.trial_badge.styleSheet())
            self.assertNotIn("#1E40AF", canvas.trial_badge.styleSheet())

            img_wo = canvas.grab().toImage()
            for dx, dy in ((sample_r, 0), (-sample_r, 0), (0, sample_r), (0, -sample_r)):
                c_wo = img_wo.pixelColor(cx + dx, cy + dy)
                self.assertLess(c_wo.green(), 120, f"Without Aid must mask fluorescent annulus, got {c_wo.name()}")
        finally:
            canvas.close()
            canvas.deleteLater()

    def test_zero_clip_responsive_sizing_and_compact_fallback(self) -> None:
        canvas = DoodleJumpCanvas()
        try:
            snap = _base_snapshot(ring_in_uv2=100.0, ring_out_uv2=250.0, ring_zone="in_ring", boost_active=True)
            hdr_req_w = QFontMetrics(ui_font(10, QFont.Weight.Bold)).horizontalAdvance("Target Alpha Bandpower")
            foot_req_w = QFontMetrics(mono_font(9, QFont.Weight.DemiBold)).horizontalAdvance(
                "IN TARGET · BOOST [100.0–250.0]"
            )

            for vw, vh in ((1280, 720), (960, 640)):
                canvas.resize(vw, vh)
                canvas.show()
                canvas.set_snapshot(snap, dt_s=0.0)
                self.app.processEvents()
                rr = canvas.concentric_ring_rect
                self.assertGreaterEqual(rr.width() - 16.0, hdr_req_w, f"Header clipped at {vw}x{vh}")
                self.assertGreaterEqual(rr.width() - 12.0, foot_req_w, f"Footer clipped at {vw}x{vh}")

            # Compact 360x310 viewport: steps footer to mono_font(8, DemiBold) and elides cleanly if needed
            canvas.resize(360, 310)
            canvas.set_snapshot(snap, dt_s=0.0)
            self.app.processEvents()
            rr_compact = canvas.concentric_ring_rect
            self.assertGreaterEqual(rr_compact.width(), 124.0)
            self.assertAlmostEqual(rr_compact.right(), 360.0, delta=1e-6)
            self.assertAlmostEqual(rr_compact.bottom(), 310.0, delta=1e-6)

            img = QImage(360, 310, QImage.Format.Format_ARGB32)
            spy = _PainterTextSpy(img)
            try:
                canvas._paint_concentric_ring(spy, rr_compact, snap, req_w=max(hdr_req_w, foot_req_w) + 16.0)
            finally:
                spy.end()

            self.assertTrue(any(f.pixelSize() == 8 for f in spy.fonts), "Compact viewport should step footer font down to 8px")
            for rect, _flags, txt in spy.texts:
                fm = QFontMetrics(mono_font(8, QFont.Weight.DemiBold) if "[" in txt else ui_font(10, QFont.Weight.Bold))
                if txt.endswith("…"):
                    self.assertLessEqual(fm.horizontalAdvance(txt), rect.width() + 2.0)
        finally:
            canvas.close()
            canvas.deleteLater()

    def test_neurofeedback_wording_all_states_and_zero_legacy_strings(self) -> None:
        canvas = DoodleJumpCanvas()
        try:
            canvas.resize(960, 640)
            canvas.show()
            canvas.set_snapshot(_base_snapshot(), dt_s=0.0)
            self.app.processEvents()
            rr = canvas.concentric_ring_rect

            cases = [
                ("free", True, True, "under", False, "BELOW TARGET [100.0–250.0]"),
                ("with_aid", True, True, "in_ring", True, "IN TARGET · BOOST [100.0–250.0]"),
                ("with_aid", True, True, "in_ring", False, "IN TARGET [100.0–250.0]"),
                ("with_aid", True, True, "overshoot", False, "ABOVE TARGET [100.0–250.0]"),
                ("with_aid", True, False, "in_ring", False, "SIGNAL HOLD [100.0–250.0]"),
            ]
            for mode, aid_vis, sig_ok, zone, boost, expected_footer in cases:
                snap = _base_snapshot(
                    trial_mode=mode,
                    aid_visible=aid_vis,
                    signal_ok=sig_ok,
                    ring_zone=zone,
                    boost_active=boost,
                )
                img = QImage(960, 640, QImage.Format.Format_ARGB32)
                spy = _PainterTextSpy(img)
                try:
                    canvas._paint_concentric_ring(spy, rr, snap, req_w=240.0)
                finally:
                    spy.end()
                drawn = [t for _, _, t in spy.texts]
                self.assertIn("Target Alpha Bandpower", drawn, f"Missing header for {mode}/{zone}")
                self.assertIn(expected_footer, drawn, f"Missing footer {expected_footer!r}, got {drawn}")

            # Masked without_aid wording
            snap_wo = _base_snapshot(trial_mode="without_aid", aid_visible=False, ring_zone="in_ring", boost_active=True)
            img_wo = QImage(960, 640, QImage.Format.Format_ARGB32)
            spy_wo = _PainterTextSpy(img_wo)
            try:
                canvas._paint_concentric_ring(spy_wo, rr, snap_wo, req_w=240.0)
            finally:
                spy_wo.end()
            drawn_wo = [t for _, _, t in spy_wo.texts]
            self.assertIn("Target Alpha Bandpower", drawn_wo)
            self.assertIn("Feedback Masked", drawn_wo)
            self.assertIn("Alpha boost remains active", drawn_wo)

            # Zero legacy strings in canvas.py source
            canvas_src = (WORKSPACE_DIR / "plugins" / "doodle_jump" / "canvas.py").read_text(encoding="utf-8")
            for legacy in (
                "CONCENTRIC RING",
                "UNDER RING",
                "OVERSHOOT",
                "WITHOUT AID · 원 가림",
                "WITH AID · 동심원",
                "Ring Hidden",
                "Monster still boosts on alpha!",
            ):
                self.assertNotIn(legacy, canvas_src, f"Legacy string {legacy!r} still present in canvas.py")
        finally:
            canvas.close()
            canvas.deleteLater()

    def test_canvas_api_and_qt_invariants_preserved(self) -> None:
        canvas = DoodleJumpCanvas()
        try:
            self.assertTrue(canvas.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent))
            self.assertTrue(hasattr(canvas, "concentric_ring_rect"))
            self.assertTrue(hasattr(canvas, "aid_visible"))
            self.assertTrue(hasattr(canvas, "fold_panels_button"))
            self.assertTrue(hasattr(canvas, "replay_badge"))

            canvas.resize(720, 560)
            canvas.show()
            self.app.processEvents()
            self.assertTrue(canvas.aid_visible)

            canvas.set_replay_mode(True)
            self.assertFalse(canvas.replay_badge.isHidden())
            canvas.set_replay_mode(False)
            self.assertTrue(canvas.replay_badge.isHidden())

            canvas.set_side_panels_folded(True)
            self.assertIn("Panels", canvas.fold_panels_button.text())
            canvas.set_side_panels_folded(False)
            canvas.reset_visual_effects()

            for key in (Qt.Key.Key_Space, Qt.Key.Key_P, Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_A, Qt.Key.Key_D):
                ev = QKeyEvent(QEvent.Type.ShortcutOverride, key, Qt.KeyboardModifier.NoModifier)
                accepted = canvas.event(ev)
                self.assertTrue(accepted and ev.isAccepted(), f"ShortcutOverride failed for {key}")
        finally:
            canvas.close()
            canvas.deleteLater()

    def test_no_playfield_ring_overlap_at_narrow_1024x680_viewport(self) -> None:
        canvas = DoodleJumpCanvas()
        try:
            # Simulates 1024x680 window with both sidebars open (canvas ~435x540)
            canvas.resize(435, 540)
            canvas.show()
            canvas.set_snapshot(_base_snapshot(state="idle"), dt_s=0.0)
            self.app.processEvents()

            ring_rect = canvas.concentric_ring_rect
            play_rect = canvas.play_rect
            self.assertGreaterEqual(ring_rect.width(), 124.0)
            self.assertAlmostEqual(ring_rect.right(), 435.0, delta=1e-6)
            self.assertAlmostEqual(ring_rect.bottom(), 540.0, delta=1e-6)
            self.assertFalse(
                play_rect.intersects(ring_rect),
                f"play_rect {play_rect} overlaps ring_rect {ring_rect} at 435x540",
            )
            self.assertLessEqual(play_rect.right(), ring_rect.left() - 10.0 + 1e-6)
        finally:
            canvas.close()
            canvas.deleteLater()

    def test_center_banner_title_never_clips_at_narrow_playfield(self) -> None:
        canvas = DoodleJumpCanvas()
        try:
            narrow_play_rect = QRectF(12.0, 70.0, 250.0, 380.0)
            bw = max(48.0, min(narrow_play_rect.width() - 16.0, 380.0))

            for title, subtitle in (
                (
                    "DOODLE JUMP NEUROFEEDBACK",
                    "Press Without Aid or With Aid (60 s), or Calibrate (20 s) / Space to climb",
                ),
                (
                    "SIGNAL HOLD — PHYSICS PAUSED",
                    "EEG artifact or dropout detected · Gameplay resumes automatically when signal stabilizes",
                ),
            ):
                img = QImage(320, 480, QImage.Format.Format_ARGB32)
                spy = _PainterTextSpy(img)
                try:
                    canvas._paint_center_banner(
                        spy,
                        narrow_play_rect,
                        title=title,
                        subtitle=subtitle,
                        accent=QColor("#00D4FF"),
                    )
                finally:
                    spy.end()

                title_entries = [(rect, flags, txt) for (rect, flags, txt) in spy.texts if txt == title]
                self.assertEqual(len(title_entries), 1)
                t_rect, _flags, _txt = title_entries[0]
                title_font = spy.fonts[0]
                self.assertLessEqual(
                    QFontMetrics(title_font).horizontalAdvance(title),
                    bw - 20.0 + 1e-6,
                    f"Banner title {title!r} wider than card inner width at play_rect=250px",
                )
                self.assertLessEqual(t_rect.width(), bw - 20.0 + 1e-6)
                self.assertGreaterEqual(t_rect.left(), narrow_play_rect.center().x() - bw * 0.5)
                self.assertLessEqual(t_rect.right(), narrow_play_rect.center().x() + bw * 0.5)
        finally:
            canvas.close()
            canvas.deleteLater()


if __name__ == "__main__":
    unittest.main()
