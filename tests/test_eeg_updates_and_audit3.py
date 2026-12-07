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

    def test_matlab_jet_spectrum_colormap_is_default_256_entry_map(self) -> None:
        self.assertEqual(DEFAULT_SPECTROGRAM_MAP, MATLAB_JET_MAP)
        lut = spectrogram_colormap(MATLAB_JET_MAP).getLookupTable(nPts=256, alpha=False)
        self.assertEqual(lut.shape, (256, 3))

    def test_mac_combobox_popup_width_prevents_item_text_clipping(self) -> None:
        from PySide6.QtGui import QFontMetricsF

        combo = MacComboBox()
        long_option = "Unicorn Suite Band Power Preset (50/60 Hz Analysis)"
        combo.addItems(["System", "MATLAB · Jet (Spectrum)", long_option])
        combo.resize(70, 28)
        combo.show()
        self.app.processEvents()
        try:
            combo.showPopup()
            self.app.processEvents()
            view = combo.view()
            self.assertIsNotNone(view)
            assert view is not None
            self.assertTrue(view.isVisible(), "MacComboBox.showPopup() did not open the popup view")
            widest_text = QFontMetricsF(view.font()).horizontalAdvance(long_option)
            self.assertGreaterEqual(
                view.viewport().width(),
                widest_text,
                f"Popup viewport clipped long item ({view.viewport().width()} < {widest_text:.1f})",
            )
            self.assertGreaterEqual(view.width(), combo._minimum_popup_width())
        finally:
            combo.hidePopup()
            combo.close()
            combo.deleteLater()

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

        self.assertEqual(eeg_updates.REPOSITORY, "myunghyunj/gtec-unicorn_studio")
        self.assertEqual(eeg_updates.APP_DISPLAY_NAME, "gtec-Unicorn Studio")
        self.assertEqual(eeg_updates.PACKAGE_NAME, "gtec-unicorn-studio")

        sample_releases = [
            {
                "tag_name": "v1.1.0",
                "draft": False,
                "prerelease": False,
                "body": notes_md,
                "assets": [
                    {
                        "name": "gtec-unicorn-studio-1.1.0-macos-arm64.dmg",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.1.0/gtec-unicorn-studio-1.1.0-macos-arm64.dmg"
                        ),
                    },
                    {
                        "name": "gtec-unicorn-studio-1.1.0-windows-x64-setup.exe",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.1.0/gtec-unicorn-studio-1.1.0-windows-x64-setup.exe"
                        ),
                    },
                    {
                        "name": "gtec-unicorn-studio-1.1.0-windows-x64.zip",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.1.0/gtec-unicorn-studio-1.1.0-windows-x64.zip"
                        ),
                    },
                ],
            }
        ]

        mac_offer = eeg_updates.select_release_asset(
            sample_releases, platform_name="darwin", machine="arm64", current_version="1.0.0"
        )
        assert mac_offer is not None
        self.assertEqual(mac_offer["asset_name"], "gtec-unicorn-studio-1.1.0-macos-arm64.dmg")
        self.assertEqual(len(mac_offer["release_notes"]), 5)

        # Historical pre-rename `unicorn-viewer-*` assets on the renamed repo remain recognized too
        legacy_releases = [
            {
                "tag_name": "v1.1.1",
                "draft": False,
                "prerelease": False,
                "body": notes_md,
                "assets": [
                    {
                        "name": "unicorn-viewer-1.1.1-macos-arm64.dmg",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.1.1/unicorn-viewer-1.1.1-macos-arm64.dmg"
                        ),
                    }
                ],
            }
        ]
        legacy_mac = eeg_updates.select_release_asset(
            legacy_releases, platform_name="darwin", machine="arm64", current_version="1.0.0"
        )
        assert legacy_mac is not None
        self.assertEqual(legacy_mac["asset_name"], "unicorn-viewer-1.1.1-macos-arm64.dmg")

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
        self.assertEqual(win_offer["asset_name"], "gtec-unicorn-studio-1.1.0-windows-x64-setup.exe")

        for name in ("gtec-unicorn-studio-1.0.0-windows-x64.zip", "gtec-unicorn-studio-1.1.0-macos-arm64.dmg"):
            release = {**sample_releases[0], "assets": [{"name": name, "state": "uploaded",
                       "browser_download_url": f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/v1.1.0/{name}"}]}
            self.assertIsNone(eeg_updates.select_release_asset(
                [release], platform_name="win32", machine="AMD64", current_version="1.0.0"
            ))

    def test_viewer_startup_performs_no_update_check(self) -> None:
        with patch.object(eeg_updates.UpdateCheckSession, "check") as check:
            win = QMainWindow()
            viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), DisplaySink(6.0))
            try:
                self.app.processEvents()
                check.assert_not_called()
            finally:
                viewer.timer.stop()
                viewer.plugin_host.unmount_all()
                win.close()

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
                        "name": "gtec-unicorn-studio-1.2.0-macos-arm64.dmg",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.2.0/gtec-unicorn-studio-1.2.0-macos-arm64.dmg"
                        ),
                    },
                    {
                        "name": "gtec-unicorn-studio-1.2.0-windows-x64-setup.exe",
                        "state": "uploaded",
                        "browser_download_url": (
                            f"https://github.com/{eeg_updates.REPOSITORY}/releases/download/"
                            "v1.2.0/gtec-unicorn-studio-1.2.0-windows-x64-setup.exe"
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
                    notes = eeg_updates.bundled_release_note_items(eeg_updates.installed_version())
                    self.assertTrue(notes)
                    self.assertEqual(notes_dlg.summary_layout.count(), min(len(notes), eeg_updates.SUMMARY_NOTE_LIMIT))
                    notes_dlg.close()
                finally:
                    viewer.plugin_host.unmount_all()
                    win.close()
                    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_third_audit_permuted_archive_csv_exclusivity_flat_ec_and_replay_pacing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 1. Permuted EEG & telemetry in .gteg preserve true electrode/sensor identity across import -> re-export
            n = 500
            t = np.arange(n, dtype=np.float64) / 250.0
            canonical_eeg = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
            canonical_tel = (
                "accel_x_g", "accel_y_g", "accel_z_g",
                "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
                "battery_pct", "counter", "validation",
            )
            expected_by_label: dict[str, np.ndarray] = {}
            for idx, ch in enumerate(canonical_eeg):
                amp = 10.0 * (idx + 1)
                freq = 4.0 + idx * 1.5
                expected_by_label[ch] = (amp * np.sin(2.0 * np.pi * freq * t) + 100.0 * (idx + 1)).astype(np.float32)
            expected_by_label["accel_x_g"] = np.full(n, 0.125, dtype=np.float32)
            expected_by_label["accel_y_g"] = np.full(n, -0.25, dtype=np.float32)
            expected_by_label["accel_z_g"] = np.full(n, 0.995, dtype=np.float32)
            expected_by_label["gyro_x_dps"] = np.full(n, 1.5, dtype=np.float32)
            expected_by_label["gyro_y_dps"] = np.full(n, -2.5, dtype=np.float32)
            expected_by_label["gyro_z_dps"] = np.full(n, 3.25, dtype=np.float32)
            expected_by_label["battery_pct"] = np.full(n, 87.5, dtype=np.float32)
            expected_by_label["counter"] = np.arange(1, n + 1, dtype=np.float32)
            expected_by_label["validation"] = np.ones(n, dtype=np.float32)

            swapped_montage = ["Oz", "C4", "PO7", "Fz", "PO8", "Cz", "C3", "Pz"]
            swapped_tel_aliases = [
                "gyro_z", "accel_y", "battery_pct", "accel_z", "gyro_x",
                "validation", "accel_x", "gyro_y", "counter",
            ]
            alias_to_canon = {
                "accel_x": "accel_x_g", "accel_y": "accel_y_g", "accel_z": "accel_z_g",
                "gyro_x": "gyro_x_dps", "gyro_y": "gyro_y_dps", "gyro_z": "gyro_z_dps",
                "battery_pct": "battery_pct", "counter": "counter", "validation": "validation",
            }
            swapped_channels = [*swapped_montage, *swapped_tel_aliases]
            raw = np.column_stack(
                [expected_by_label[alias_to_canon.get(lbl, lbl)] for lbl in swapped_channels]
            ).astype(np.float32)
            ts = np.column_stack([np.arange(n, dtype=np.float64), 10.0 + t])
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
            for ch in canonical_eeg:
                np.testing.assert_allclose(loaded_df[f"{ch}_uV"], expected_by_label[ch], rtol=1e-5, atol=1e-4)
            # Re-exported archive preserves all 8 EEG + 9 telemetry columns under their declared labels + attachment
            rt_gteg = export_run_dir_to_gteg(imp_dir, td_path / "roundtrip.gteg")
            rt_session = read_gteg(rt_gteg, verify_checksums=True)
            self.assertEqual(rt_session.extra_members.get("reference.csv"), b"col_a,col_b\n1,2\n")
            rt_col_by_label = {lbl: idx for idx, lbl in enumerate(rt_session.channel_names)}
            self.assertEqual(set(rt_col_by_label), set(expected_by_label))
            for lbl, expected_col in expected_by_label.items():
                np.testing.assert_allclose(
                    rt_session.raw_eeg[:, rt_col_by_label[lbl]],
                    expected_col,
                    rtol=1e-5,
                    atol=1e-4,
                    err_msg=f"Re-exported column mismatch for declared channel {lbl!r}",
                )

            # 1b. Paired direct-source Mac run: healthy -> ready=True; flat Oz during EC2 ONLY -> ready=False
            def _make_direct_mac_run(run_dir: Path, *, flat_ec2_oz: bool) -> dict[str, object]:
                import json

                run_dir.mkdir(parents=True, exist_ok=True)
                n60 = 15_000
                t60 = np.arange(n60, dtype=np.float64) / 250.0
                eeg60 = np.zeros((n60, 8), dtype=np.float32)
                for col in range(8):
                    eeg60[:, col] = (15.0 * np.sin(2.0 * np.pi * 10.0 * t60) + 1000.0).astype(np.float32)
                if flat_ec2_oz:
                    eeg60[11_250:, 6] = 0.0  # Change ONLY Oz during EC2
                with (run_dir / "raw_eeg.csv").open("w", encoding="utf-8", newline="") as fh:
                    fh.write(",".join(auc.RAW_CSV_COLUMNS) + "\n")
                    for i in range(n60):
                        fid = i // 10
                        fmono = 200.0 + ((fid + 1) * 10) / 250.0
                        vals = [f"{float(eeg60[i, c]):.6g}" for c in range(8)]
                        fh.write(
                            f"{i},{fid},{fmono:.6f},2026-12-04T00:00:00.000+00:00,"
                            f"{','.join(vals)},0,0,1,0,0,0,90,{i + 1},1\n"
                        )
                with (run_dir / "events.csv").open("w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(auc.EVENTS_CSV_COLUMNS)
                    for row in (
                        [1, "EYES_OPEN_1_START", "EO", 1, "0.000", "0.000000", "200.000000", "2026-12-04T00:00:00Z", 0, 1, "", ""],
                        [2, "EYES_CLOSED_1_START", "EC", 2, "15.000", "15.000000", "215.000000", "2026-12-04T00:00:15Z", 3750, 3751, "", ""],
                        [3, "EYES_OPEN_2_START", "EO", 3, "30.000", "30.000000", "230.000000", "2026-12-04T00:00:30Z", 7500, 7501, "", ""],
                        [4, "EYES_CLOSED_2_START", "EC", 4, "45.000", "45.000000", "245.000000", "2026-12-04T00:00:45Z", 11250, 11251, "", ""],
                        [5, "PROTOCOL_END", "POST", 5, "60.000", "60.000000", "260.000000", "2026-12-04T00:01:00Z", 15000, 15000, "", ""],
                    ):
                        w.writerow(row)
                meta = {
                    "schema_version": "1.0",
                    "run_info": {"run_id": run_dir.name, "run_dir": str(run_dir)},
                    "environment": {"os": "Darwin", "macos_version": "15.1", "arch": "arm64"},
                    "device": {
                        "source_type": "gp.HybridBlack",
                        "local_mac_bluetooth": True,
                        "serial_number": "UN-2026.08.05",
                        "adc_range_from_device": True,
                        "channels": [
                            {"index": c, "label": lbl, "range": [-750000.0, 750000.0]}
                            for c, lbl in enumerate(auc.EEG_LABELS)
                        ],
                    },
                    "acquisition_config": {"test_signal": False, "exclude_transition_s": 2.0},
                    "stage_status": {"failed_stage": None, "protocol_completed": True},
                }
                (run_dir / "metadata_qc.json").write_text(json.dumps(meta), encoding="utf-8")
                return auc.analyze_run_dir(run_dir, render_mp4=False)

            healthy_res = _make_direct_mac_run(td_path / "direct_healthy", flat_ec2_oz=False)
            self.assertEqual(healthy_res["verdicts"]["direct_mac_acquisition"], "PASS")
            self.assertEqual(healthy_res["verdicts"]["stream_signal_qc"], "PASS")
            self.assertEqual(healthy_res["verdicts"]["posterior_channels_usable"]["Oz"], "USABLE")
            self.assertTrue(healthy_res["verdicts"]["overall_hardware_check_ready"])

            flat_res = _make_direct_mac_run(td_path / "direct_flat_ec2", flat_ec2_oz=True)
            self.assertEqual(flat_res["verdicts"]["direct_mac_acquisition"], "PASS")
            self.assertEqual(flat_res["verdicts"]["stream_signal_qc"], "PASS")
            self.assertEqual(flat_res["verdicts"]["posterior_channels_usable"]["Oz"], "FLAT")
            self.assertFalse(flat_res["verdicts"]["overall_hardware_check_ready"])

            # 2. Two CsvRecordSink writers contending concurrently at the exact same millisecond never collide;
            #    underrun Time is NaN
            import datetime as _dt
            import threading

            base_csv = td_path / "same_ms.csv"
            s1 = CsvRecordSink(base_csv, sample_rate=250.0, raw=True, notch="off")
            s2 = CsvRecordSink(base_csv, sample_rate=250.0, raw=True, notch="off")

            class _FrozenDateTime(_dt.datetime):
                @classmethod
                def now(cls, tz=None):
                    return cls(2026, 12, 4, 12, 0, 0, 123000)

            barrier = threading.Barrier(2)
            start_errors: list[BaseException] = []

            def _start_sink(sink_obj: CsvRecordSink) -> None:
                try:
                    barrier.wait(timeout=2.0)
                    sink_obj.start()
                except BaseException as exc:  # noqa: BLE001
                    start_errors.append(exc)

            with patch("eeg_stream.datetime", _FrozenDateTime):
                t1 = threading.Thread(target=_start_sink, args=(s1,))
                t2 = threading.Thread(target=_start_sink, args=(s2,))
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
            self.assertEqual(start_errors, [])
            self.assertIsNotNone(s1.file_path)
            self.assertIsNotNone(s2.file_path)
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
