"""Offline unit & integration tests for `eeg_updates`, `UpdateCheckDialog`, MATLAB Jet colormap,
`MacComboBox` popup sizing, and Third Code Audit regressions.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtWidgets import QApplication, QMainWindow

import analyze_unicorn_check as auc
from eeg_channel_dsp import evaluate_channel_quality
from eeg_colormaps import DEFAULT_SPECTROGRAM_MAP, MATLAB_JET_MAP, spectrogram_colormap
from eeg_controls import MacComboBox
from eeg_stream import CsvRecordSink, DisplaySink
import eeg_updates
from eeg_window import ViewerWindow
from eeg_workspace_widgets import UpdateCheckDialog
from gteg_format import export_run_dir_to_gteg, import_gteg_to_run_dir, read_gteg, write_gteg
import nf_doodle_replay
from plugins.doodle_jump.archive_timeline import ArchiveReplayTimeline
import view_eeg


class UpdatesColormapAndThirdAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_matlab_jet_spectrum_colormap_exact_endpoints_and_midpoint(self) -> None:
        self.assertEqual(DEFAULT_SPECTROGRAM_MAP, MATLAB_JET_MAP)
        cmap = spectrogram_colormap(MATLAB_JET_MAP)
        # MATLAB jet(256): index 0 is [0, 0, 131] (#000083), midpoint ~ #80ff80, index 255 is [128, 0, 0] (#800000)
        self.assertEqual(cmap.mapToQColor(0.0).name(), "#000083")
        self.assertEqual(cmap.mapToQColor(1.0).name(), "#800000")
        mid = cmap.mapToQColor(0.5)
        self.assertEqual(mid.green(), 255)
        self.assertTrue(120 <= mid.red() <= 136)
        self.assertTrue(120 <= mid.blue() <= 136)

    def test_mac_combobox_popup_width_prevents_item_text_clipping(self) -> None:
        combo = MacComboBox()
        combo.addItems(["System", "Light", "Dark"])
        combo.resize(70, 28)
        min_popup_w = combo._minimum_popup_width()
        self.assertGreaterEqual(min_popup_w, 95)

    def test_release_selection_os_cpu_guard_and_note_summarizer(self) -> None:
        notes_md = """
## Highlights
- **250 Hz Replay Smoothness** — Eliminates 40 ms timer restarts and 10 s catch-up stalls.
- **MATLAB Jet Colormap**: Restores standard 256-level MATLAB Jet spectrum scale without white saturation.
- **Custom Plugins** — Hot-reload single-file `.py` plugins from `plugins/`.
- **CSV Integrity** — Atomic exclusive file reservation and safe slow-shutdown flushing.
- **Extra Fifth Item** — Appears inside the expandable Details view while the compact summary shows four.

## Checksums
- sha256: deadbeef
"""
        items = eeg_updates.release_note_items(notes_md)
        self.assertEqual(len(items), 5)
        self.assertEqual(items[0]["title"], "250 Hz Replay Smoothness")
        self.assertIn("40 ms timer", items[0]["detail"])
        self.assertFalse(any("deadbeef" in it["title"] for it in items))

        sample_releases = [
            {
                "tag_name": "v1.1.0",
                "draft": False,
                "prerelease": False,
                "body": notes_md,
                "assets": [
                    {
                        "name": "unicorn-viewer-1.1.0-macos-arm64.dmg",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.1.0/unicorn-viewer-1.1.0-macos-arm64.dmg"
                        ),
                    },
                    {
                        "name": "unicorn-viewer-1.1.0-windows-x64-setup.exe",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.1.0/unicorn-viewer-1.1.0-windows-x64-setup.exe"
                        ),
                    },
                    {
                        "name": "unicorn-viewer-1.1.0-windows-x64.zip",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.1.0/unicorn-viewer-1.1.0-windows-x64.zip"
                        ),
                    },
                ],
            }
        ]

        mac_offer = eeg_updates.select_release_asset(
            sample_releases, platform_name="darwin", machine="arm64", current_version="1.0.0"
        )
        assert mac_offer is not None
        self.assertEqual(mac_offer["asset_name"], "unicorn-viewer-1.1.0-macos-arm64.dmg")
        self.assertEqual(len(mac_offer["release_notes"]), 5)

        # Intel Mac never receives an Apple Silicon arm64 DMG
        intel_mac = eeg_updates.select_release_asset(
            sample_releases, platform_name="darwin", machine="x86_64", current_version="1.0.0"
        )
        self.assertIsNone(intel_mac)

        # Windows x64 prefers -setup.exe over .zip
        win_offer = eeg_updates.select_release_asset(
            sample_releases, platform_name="win32", machine="AMD64", current_version="1.0.0"
        )
        assert win_offer is not None
        self.assertEqual(win_offer["asset_name"], "unicorn-viewer-1.1.0-windows-x64-setup.exe")

    def test_update_check_dialog_summary_expand_and_single_use_download_token(self) -> None:
        opened_urls: list[str] = []
        session = eeg_updates.UpdateCheckSession(browser_open=lambda url: opened_urls.append(url) or True)

        fake_releases = [
            {
                "tag_name": "v1.2.0",
                "draft": False,
                "prerelease": False,
                "body": "\n".join(
                    f"- **Feature {i}** — Detailed explanation for feature {i}." for i in range(1, 7)
                ),
                "assets": [
                    {
                        "name": "unicorn-viewer-1.2.0-macos-arm64.dmg",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.2.0/unicorn-viewer-1.2.0-macos-arm64.dmg"
                        ),
                    },
                    {
                        "name": "unicorn-viewer-1.2.0-windows-x64-setup.exe",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.2.0/unicorn-viewer-1.2.0-windows-x64-setup.exe"
                        ),
                    },
                ],
            }
        ]

        res = session.check(current_version="1.0.0", fetch_fn=lambda: fake_releases)
        self.assertTrue(res["ok"])
        self.assertTrue(res["available"])

        dlg = UpdateCheckDialog(session=session, auto_check=False)
        try:
            dlg.apply_result(res)
            self.assertEqual(dlg.state, "available")
            self.assertIn("1.2.0 is available", dlg.title_label.text())
            self.assertEqual(dlg.summary_layout.count(), eeg_updates.SUMMARY_NOTE_LIMIT)
            self.assertFalse(dlg.details_expanded)
            dlg.toggle_details()
            self.assertTrue(dlg.details_expanded)
            self.assertFalse(dlg.entries_box.isHidden())

            # Release notes open without consuming download token; download token is single-use
            self.assertTrue(session.open_notes(res["token"])["ok"])
            self.assertTrue(session.open_download(res["token"])["ok"])
            self.assertFalse(session.open_download(res["token"])["ok"])
            self.assertEqual(len(opened_urls), 2)
        finally:
            dlg.close()
            dlg.deleteLater()

        # Verify ViewerWindow Help menu & Settings button integration
        with tempfile.TemporaryDirectory() as td:
            prefs = QSettings(str(Path(td) / "prefs.ini"), QSettings.Format.IniFormat)
            with patch("eeg_window.QSettings", return_value=prefs):
                win = QMainWindow()
                viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), DisplaySink(6.0))
                viewer.timer.stop()
                try:
                    notes_dlg = viewer.open_release_notes_dialog()
                    self.assertEqual(notes_dlg.state, "notes")
                    self.assertGreaterEqual(notes_dlg.summary_layout.count(), 4)
                    notes_dlg.close()
                finally:
                    viewer.plugin_host.unmount_all()
                    win.close()
                    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_third_audit_permuted_archive_csv_exclusivity_flat_ec_and_replay_pacing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 1. Permuted Fz <-> Oz in .gteg preserves true electrode identity in offline import & round-trip
            n = 500
            t = np.arange(n, dtype=np.float64) / 250.0
            raw = np.zeros((n, 17), dtype=np.float32)
            # Put Oz (100 uV) in col 0 and Fz (1 uV) in col 6 with swapped manifest labels!
            raw[:, 0] = (100.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
            raw[:, 6] = (1.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
            raw[:, 15] = np.arange(1, n + 1, dtype=np.float32)
            raw[:, 16] = 1.0
            ts = np.column_stack([np.arange(n, dtype=np.float64), 10.0 + t])
            swapped_montage = ["Oz", "C3", "Cz", "C4", "Pz", "PO7", "Fz", "PO8"]
            swapped_channels = [*swapped_montage, "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "battery_pct", "counter", "validation"]
            perm_gteg = td_path / "permuted.gteg"
            write_gteg(
                perm_gteg,
                raw,
                ts,
                [],
                manifest_extra={"channel_names": swapped_channels, "montage_eeg": swapped_montage},
                extra_members={"reference.csv": b"col_a,col_b\n1,2\n"},
            )
            imp_dir = import_gteg_to_run_dir(perm_gteg, td_path / "imp_run")
            loaded_df = auc.load_raw_eeg_csv(imp_dir / "raw_eeg.csv")
            self.assertLess(float(np.ptp(loaded_df["Fz_uV"])), 5.0)
            self.assertGreater(float(np.ptp(loaded_df["Oz_uV"])), 150.0)
            # Extra attachment survives run-dir export round-trip
            rt_gteg = export_run_dir_to_gteg(imp_dir, td_path / "roundtrip.gteg")
            rt_session = read_gteg(rt_gteg, verify_checksums=True)
            self.assertEqual(rt_session.extra_members.get("reference.csv"), b"col_a,col_b\n1,2\n")

            # 1b. Flatline EC2 block fails overall_hardware_check_ready even when EO1/EC1/EO2 are clean
            n60 = 15_000
            t60 = np.arange(n60, dtype=np.float64) / 250.0
            raw60 = np.zeros((n60, 17), dtype=np.float32)
            for col in range(8):
                raw60[:, col] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t60)).astype(np.float32)
            raw60[11_250:, 6] = 0.0  # Oz flatline throughout EC2
            raw60[:, 15] = np.arange(1, n60 + 1, dtype=np.float32)
            raw60[:, 16] = 1.0
            ts60 = np.column_stack([np.arange(n60, dtype=np.float64), 200.0 + t60])
            ev60 = [
                {"event_id": 1, "phase": "EYES_OPEN_1_START", "condition": "EO", "block_index": 1, "scheduled_elapsed_s": 0.0, "actual_elapsed_s": 0.0, "mono_s": 200.0, "wall_utc_iso": "2026-12-04T00:00:00Z", "sample_index": 0, "hardware_counter": 1},
                {"event_id": 2, "phase": "EYES_CLOSED_1_START", "condition": "EC", "block_index": 2, "scheduled_elapsed_s": 15.0, "actual_elapsed_s": 15.0, "mono_s": 215.0, "wall_utc_iso": "2026-12-04T00:00:15Z", "sample_index": 3750, "hardware_counter": 3751},
                {"event_id": 3, "phase": "EYES_OPEN_2_START", "condition": "EO", "block_index": 3, "scheduled_elapsed_s": 30.0, "actual_elapsed_s": 30.0, "mono_s": 230.0, "wall_utc_iso": "2026-12-04T00:00:30Z", "sample_index": 7500, "hardware_counter": 7501},
                {"event_id": 4, "phase": "EYES_CLOSED_2_START", "condition": "EC", "block_index": 4, "scheduled_elapsed_s": 45.0, "actual_elapsed_s": 45.0, "mono_s": 245.0, "wall_utc_iso": "2026-12-04T00:00:45Z", "sample_index": 11_250, "hardware_counter": 11_251},
                {"event_id": 5, "phase": "PROTOCOL_END", "condition": "POST", "block_index": 5, "scheduled_elapsed_s": 60.0, "actual_elapsed_s": 60.0, "mono_s": 260.0, "wall_utc_iso": "2026-12-04T00:01:00Z", "sample_index": 15_000, "hardware_counter": 15_000},
            ]
            flat_ec2_gteg = td_path / "flat_ec2.gteg"
            write_gteg(flat_ec2_gteg, raw60, ts60, ev60, manifest_extra={"local_mac_bluetooth": True, "source_mode": "live_bluetooth"})
            flat_res = auc.analyze_gteg_file(flat_ec2_gteg, out_dir=td_path / "flat_ec2_out", render_mp4=False)
            self.assertFalse(flat_res["verdicts"]["overall_hardware_check_ready"])
            self.assertEqual(flat_res["verdicts"]["posterior_channels_usable"]["Oz"], "FLAT")

            # 2. Two CsvRecordSink writers started simultaneously never overwrite each other; underrun Time is NaN
            base_csv = td_path / "same_ms.csv"
            s1 = CsvRecordSink(base_csv, sample_rate=250.0, raw=True, notch="off")
            s2 = CsvRecordSink(base_csv, sample_rate=250.0, raw=True, notch="off")
            s1.start()
            s2.start()
            self.assertNotEqual(s1.file_path, s2.file_path)
            # Feed counter=100, two underruns (0, 0), then counter=101, 102 -> monotonic 0.0, nan, nan, 0.004, 0.008
            aux_u = np.zeros((5, 9), dtype=np.float64)
            aux_u[:, 7] = [100, 0, 0, 101, 102]
            aux_u[:, 8] = [1, 0, 0, 1, 1]
            s1.step({"eeg": np.ones((5, 8), dtype=np.float32), "telemetry": aux_u})
            s2.step({"eeg": np.full((5, 8), 2.0, dtype=np.float32), "telemetry": aux_u})
            s1.stop()
            s2.stop()
            assert s1.file_path is not None and s2.file_path is not None
            with s1.file_path.open("r", encoding="utf-8") as fh:
                u_rows = list(csv.DictReader(fh, skipinitialspace=True))
            self.assertEqual(len(u_rows), 5)
            self.assertAlmostEqual(float(u_rows[0]["Time"]), 0.0, places=6)
            self.assertTrue(np.isnan(float(u_rows[1]["Time"])))
            self.assertTrue(np.isnan(float(u_rows[2]["Time"])))
            self.assertAlmostEqual(float(u_rows[3]["Time"]), 0.004, places=6)
            self.assertAlmostEqual(float(u_rows[4]["Time"]), 0.008, places=6)

            # 3. 32-scan short segment with pure 60 Hz or 50 Hz tone is never classified 'good'
            eeg_short = np.zeros((33, 8), dtype=np.float64)
            t33 = np.arange(33, dtype=np.float64) / 250.0
            for ch in range(8):
                eeg_short[:, ch] = 40.0 * np.sin(2.0 * np.pi * 60.0 * t33)
            tel_short = np.ones((33, 9), dtype=np.float64)
            tel_short[:, 7] = np.arange(1, 34, dtype=np.float64)
            tel_short[32, 8] = 0.0  # 32 valid scans + 1 invalid scan
            for hz in (60.0, 50.0):
                q_res = evaluate_channel_quality(eeg_short, tel_short, sampling_rate=250.0, line_hz=hz)
                self.assertNotEqual(q_res[0].status, "good")
                self.assertTrue(np.isnan(q_res[0].line_noise_ratio))

            # 4. Doodle summary with >= 2**24 exact counters_u32 reports 0 dropouts, and gap replay withholds boost
            n_hi = 1000
            t_hi = np.arange(n_hi, dtype=np.float64) / 250.0
            raw_hi = np.zeros((n_hi, 17), dtype=np.float32)
            for col in (5, 6, 7):
                raw_hi[:, col] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t_hi)).astype(np.float32)
            exact_u32 = np.arange(1 << 24, (1 << 24) + n_hi, dtype=np.uint32)
            raw_hi[:, 15] = exact_u32.astype(np.float32)
            raw_hi[:, 16] = 1.0
            ts_hi = np.column_stack([np.arange(n_hi, dtype=np.float64), 100.0 + t_hi])
            # Introduce a 10 s arrival pause after scan 249 so at t_rel=5.0 s only 250 scans have arrived
            ts_hi[250:, 1] += 10.0
            hi_gteg = td_path / "high_counters.gteg"
            write_gteg(
                hi_gteg, raw_hi, ts_hi, [], manifest_extra={"start_mono_s": 100.0}, counters_u32=exact_u32
            )
            summary = nf_doodle_replay.summarize_doodle_session(hi_gteg)
            self.assertEqual(summary["dropout_resets"], 0)
            self.assertIsNotNone(summary["raw_ptp_uv"])

            tl = ArchiveReplayTimeline(read_gteg(hi_gteg))
            st_at_5s = tl.state_at(5.0)
            self.assertEqual(st_at_5s["sample_index"], 250)
            self.assertEqual(st_at_5s["boost_u"], 0.0)
            self.assertIsNone(st_at_5s["oz_uv2"])
            self.assertTrue(st_at_5s["warming_up"])


if __name__ == "__main__":
    unittest.main()
