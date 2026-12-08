"""Offline unit & Qt integration tests for v1.4.0 BDF+/EDF+ export, context-aware
recording defaults (`.bdf` on standard views, `.gteg` on active plugins), `File -> Export…`,
and multi-extension 250 Hz replay (`.gteg`, `.bdf`, `.edf`, `.csv`, and custom extensions).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import view_eeg  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent, QSettings, QStandardPaths  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox  # noqa: E402

from eeg_record_control import RECORD_FILTER_BDF, RECORD_FILTER_EDF, RECORD_FILTER_GTEG  # noqa: E402
from eeg_stream import CsvRecordSink, DisplaySink  # noqa: E402
from eeg_window import ViewerWindow  # noqa: E402
import gteg_export  # noqa: E402
from gteg_export import (  # noqa: E402
    export_gteg,
    load_any_recording_session,
    read_bdf_edf,
    sidecar_path_for,
    validate_bdf_edf_compliance,
)
from gteg_format import MONTAGE_EEG, read_gteg, write_gteg  # noqa: E402

FIXTURE_GTEG = REPO_ROOT / "fixtures" / "sample_replay_check.gteg"
HAS_MNE = importlib.util.find_spec("mne") is not None


class GtegExportAndMultiformatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_fixture_bdf_export_compliance_roundtrip_gaps_padding_and_sidecar(self) -> None:
        self.assertTrue(FIXTURE_GTEG.is_file())
        sha_before = hashlib.sha256(FIXTURE_GTEG.read_bytes()).hexdigest()
        orig = read_gteg(FIXTURE_GTEG, verify_checksums=True)

        out_bdf = self.tmp / "sample_replay_check.bdf"
        rc = gteg_export.main([str(FIXTURE_GTEG), "--format", "bdf", "-o", str(out_bdf)])
        self.assertEqual(rc, 0)
        self.assertTrue(out_bdf.is_file())
        sc_path = sidecar_path_for(out_bdf)
        self.assertTrue(sc_path.is_file())

        # Export is strictly one-way: source .gteg is untouched
        sha_after = hashlib.sha256(FIXTURE_GTEG.read_bytes()).hexdigest()
        self.assertEqual(sha_before, sha_after)

        # Strict byte-level BDF+C compliance (EDFbrowser / Kemp & Olivan 2003 rules)
        self.assertEqual(validate_bdf_edf_compliance(out_bdf), [])

        parsed = read_bdf_edf(out_bdf)
        self.assertEqual(parsed.format, "bdf")
        self.assertEqual(parsed.reserved, "BDF+C")
        self.assertEqual(parsed.patient_id, "X X X X")
        self.assertEqual(len(parsed.signals), 15)  # 8 EEG + 3 Accel + 3 Gyro + 1 Battery

        # Fixture has 2000 rows + 4 dropped counter samples at index 1400 -> 2004 timeline samples -> 9 records (246 padded)
        sidecar = json.loads(sc_path.read_text(encoding="utf-8"))
        self.assertEqual(sidecar["source_sha256"], sha_before)
        self.assertEqual(sidecar["target_format"], "bdf+")
        self.assertEqual(sidecar["source_samples"], 2000)
        self.assertEqual(sidecar["inserted_gap_samples"], 4)
        self.assertEqual(sidecar["exported_samples"], 2004)
        self.assertEqual(sidecar["padded_samples"], 246)
        self.assertEqual(sidecar["num_data_records"], 9)
        self.assertEqual(sidecar["total_clipped_samples"], 0)
        self.assertEqual(sidecar["counter"]["first_counter"], 10001)
        self.assertEqual(sidecar["counter"]["last_counter"], 12004)
        self.assertEqual(len(sidecar["gaps"]), 1)
        self.assertEqual(sidecar["gaps"][0]["missing_samples"], 4)

        # Every EEG sample read back must be within half a digital step of the .gteg float32 value
        segments = sidecar["source_to_exported_segments"]
        for ch_idx, ch_name in enumerate(MONTAGE_EEG):
            lbl = f"EEG {ch_name}"
            step_uv = float(sidecar["channels"][ch_idx]["gain_per_step"])
            self.assertAlmostEqual(step_uv, 1_500_000.0 / 16_777_214.0, places=9)
            readback = parsed.signals[lbl]
            for seg in segments:
                s0, e0, length = seg["source_start"], seg["exported_start"], seg["length"]
                err = np.abs(readback[e0 : e0 + length] - orig.raw_eeg[s0 : s0 + length, ch_idx].astype(np.float64))
                self.assertLessEqual(
                    float(np.max(err)),
                    0.5 * step_uv + 1e-11,
                    f"Channel {lbl} exceeded 0.5 digital step round-trip tolerance",
                )

        # Verify annotations: EO/EC events, validation dropout [630:645], counter gap at 1400, and end_of_data padding
        descs = {ann.description: ann for ann in parsed.annotations}
        self.assertIn("gap", descs)
        self.assertAlmostEqual(descs["gap"].onset_s, 1400.0 / 250.0, places=6)
        self.assertAlmostEqual(descs["gap"].duration_s, 4.0 / 250.0, places=6)
        self.assertIn("dropout", descs)
        self.assertAlmostEqual(descs["dropout"].onset_s, 630.0 / 250.0, places=6)
        self.assertAlmostEqual(descs["dropout"].duration_s, 15.0 / 250.0, places=6)
        self.assertIn("end_of_data", descs)
        self.assertAlmostEqual(descs["end_of_data"].onset_s, 2004.0 / 250.0, places=6)
        self.assertAlmostEqual(descs["end_of_data"].duration_s, 246.0 / 250.0, places=6)
        self.assertTrue(any("EYES_OPEN_1" in d for d in descs))
        self.assertTrue(any("EYES_CLOSED_1" in d for d in descs))

        if HAS_MNE:
            import mne

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                raw_mne = mne.io.read_raw_bdf(str(out_bdf), preload=True, verbose="WARNING")
            self.assertEqual([str(w.message) for w in caught], [])
            self.assertEqual(int(raw_mne.info["sfreq"]), 250)

    def test_edf_dc_offset_removal_clipping_report_round_to_nearest_and_eeg_only_mode(self) -> None:
        n = 310  # non-multiple of 250 -> exercises partial 2nd record (190 padded samples)
        t = np.arange(n, dtype=np.float64) / 250.0
        raw = np.zeros((n, 17), dtype=np.float32)
        # Ch 0 (Fz): huge +42,000 uV DC electrode offset + 12.34 uV sine -> fits cleanly after DC removal!
        raw[:, 0] = (42_000.0 + 12.34 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        # Ch 1 (C3): exact fractional values testing round-to-nearest (0.16 uV -> 0.2 uV, NOT truncated 0.1 uV)
        raw[:, 1] = 0.0
        raw[0, 1] = 0.16
        raw[1, 1] = -0.16
        # Force zero mean on Ch 1 so DC offset is exactly 0.0
        # Ch 6 (Oz): +15,000 uV DC offset + +-5,000 uV excursions on 6 samples -> 6 clipped samples in EDF+!
        raw[:, 6] = 15_000.0
        raw[10:13, 6] = 15_000.0 + 4_500.0
        raw[20:23, 6] = 15_000.0 - 4_500.0
        raw[:, 14] = np.nan  # simulated missing battery
        raw[:, 15] = np.arange(1, n + 1, dtype=np.float32)
        raw[:, 16] = 1.0

        stamps = np.column_stack((np.arange(n, dtype=np.float64) // 10, t))
        src_gteg = self.tmp / "dc_and_clip.gteg"
        write_gteg(
            src_gteg,
            raw,
            stamps,
            [
                {
                    "event_id": 1,
                    "phase": "TRIAL_START",
                    "condition": "WITH_AID",
                    "sample_index": 25,
                    "detail": "With Aid #1 (µV check — non-ASCII)",
                }
            ],
            manifest_extra={
                "start_wall_utc_iso": "2026-12-08T09:15:30.375+00:00",
                "start_mono_s": 100.0,
                "device": {"model": "Unicorn Hybrid Black", "serial": "UN-2026.µV.01"},
                "game": {
                    "protocol_runs": {
                        "runs": [
                            {
                                "display_tag": "Without Aid #1",
                                "participant_id": "P1",
                                "started_mono_s": 100.2,
                                "completed_mono_s": 101.0,
                                "distance_m": 42.5,
                            }
                        ]
                    }
                },
            },
        )

        # Run CLI for EDF+ (--channels eeg) and verify clipped-sample warning is printed on stderr
        out_edf = self.tmp / "dc_and_clip.edf"
        stderr_buf = io.StringIO()
        stdout_buf = io.StringIO()
        with patch("sys.stderr", stderr_buf), patch("sys.stdout", stdout_buf):
            rc = gteg_export.main(
                [
                    str(src_gteg),
                    "--format",
                    "edf",
                    "--channels",
                    "eeg",
                    "--patient",
                    "Subj_µ_01",
                    "-o",
                    str(out_edf),
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("WARNING:", stderr_buf.getvalue())
        self.assertIn("EEG Oz=6", stderr_buf.getvalue())
        self.assertEqual(validate_bdf_edf_compliance(out_edf), [])

        parsed_edf = read_bdf_edf(out_edf)
        self.assertEqual(list(parsed_edf.signals.keys()), [f"EEG {ch}" for ch in MONTAGE_EEG])
        self.assertAlmostEqual(parsed_edf.subsecond_offset_s, 0.375, places=6)
        self.assertEqual(parsed_edf.starttime_raw, "09.15.30")

        # Fz had +42,000 uV DC offset removed -> 0 clipped samples!
        sc = json.loads(sidecar_path_for(out_edf).read_text(encoding="utf-8"))
        self.assertEqual(sc["clipped_by_channel"]["EEG Fz"], 0)
        self.assertEqual(sc["clipped_by_channel"]["EEG Oz"], 6)
        self.assertEqual(sc["total_clipped_samples"], 6)
        self.assertAlmostEqual(sc["channels"][0]["dc_offset_removed_uv"], float(np.mean(raw[:, 0])), places=2)

        # Round-to-nearest check on C3 (0.16 uV -> +0.2 uV = dig +2; truncation would have yielded +0.1 uV = dig +1)
        self.assertEqual(int(parsed_edf.digital_signals["EEG C3"][0]), 2)
        self.assertEqual(int(parsed_edf.digital_signals["EEG C3"][1]), -2)
        self.assertAlmostEqual(float(parsed_edf.signals["EEG C3"][0]), 0.2, places=6)

        # Plugin events & run markers mapped cleanly to TAL annotations
        ann_texts = [a.description for a in parsed_edf.annotations]
        self.assertTrue(any("With Aid #1" in txt for txt in ann_texts))
        self.assertTrue(any("Run Without Aid #1" in txt for txt in ann_texts))
        self.assertTrue(any(txt == "end_of_data" for txt in ann_texts))

        # Exporting the exact same file to 24-bit BDF+ clips ZERO samples!
        out_bdf = self.tmp / "dc_and_clip.bdf"
        res_bdf = export_gteg(src_gteg, out_bdf, fmt="bdf", channels="all")
        self.assertEqual(res_bdf.total_clipped_samples, 0)
        self.assertEqual(validate_bdf_edf_compliance(out_bdf), [])

    def test_context_aware_recording_defaults_and_file_export_menu(self) -> None:
        prefs = QSettings(str(self.tmp / "prefs.ini"), QSettings.Format.IniFormat)
        with (
            patch("eeg_window.QSettings", return_value=prefs),
            patch.object(QStandardPaths, "writableLocation", return_value=str(self.tmp)),
        ):
            win = QMainWindow()
            sink = DisplaySink(6.0, sample_rate=250, notch="60")
            viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), sink)
            viewer.timer.stop()
            win.show()
            self.app.processEvents()
            try:
                # 1. Standard views (Map, Traces, Posterior) MUST default to .bdf (BDF+)
                for switch_fn in (
                    lambda: viewer.show_raw(False),
                    lambda: viewer.show_raw(True),
                    viewer.posterior,
                ):
                    switch_fn()
                    self.app.processEvents()
                    self.assertFalse(viewer.is_plugin_recording_context())
                    self.assertFalse(viewer.recording.is_plugin_context())
                    self.assertEqual(viewer.recording.default_recording_extension(), ".bdf")

                # Verify Save dialog options on standard view default to .bdf with .edf and .gteg selectable
                std_filters, std_ext, std_fname = viewer.recording.save_dialog_options()
                self.assertEqual(
                    std_filters,
                    [RECORD_FILTER_BDF, RECORD_FILTER_EDF, RECORD_FILTER_GTEG],
                )
                self.assertEqual(std_ext, ".bdf")
                self.assertTrue(std_fname.endswith(".bdf"))

                # 2. Mounting & activating a plugin (Doodle Jump) switches default recording format to .gteg!
                doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
                doodle.workspace._tick_timer.stop()
                self.app.processEvents()
                self.assertTrue(viewer.is_plugin_recording_context())
                self.assertEqual(viewer.recording.default_recording_extension(), ".gteg")

                plug_filters, plug_ext, plug_fname = viewer.recording.save_dialog_options()
                self.assertEqual(
                    plug_filters,
                    [RECORD_FILTER_GTEG, RECORD_FILTER_BDF, RECORD_FILTER_EDF],
                )
                self.assertEqual(plug_ext, ".gteg")
                self.assertTrue(plug_fname.endswith(".gteg"))

                # Switching back to Map while Doodle stays mounted (docked in background) returns default to .bdf!
                viewer.map_view_button.click()
                self.app.processEvents()
                self.assertFalse(viewer.is_plugin_recording_context())
                self.assertEqual(viewer.recording.default_recording_extension(), ".bdf")

                # 3. Direct live recording to .bdf produces valid BDF+ + .export.json sidecar
                eeg = np.full((30, 8), 14.5, dtype=np.float32)
                aux = np.ones((30, 9), dtype=np.float32)
                aux[:, 6] = np.nan
                aux[:, 7] = np.arange(30, dtype=np.float32)
                sink.step({"eeg": eeg, "telemetry": aux})
                viewer.refresh(force=True)

                live_bdf = self.tmp / "live_standard_capture.bdf"
                with patch.object(viewer.recording, "choose_file", return_value=live_bdf):
                    viewer.record_button.click()
                sink.step({"eeg": eeg, "telemetry": aux})
                viewer.record_button.click()
                deadline = monotonic() + 20.0
                while viewer.recording.worker is not None and monotonic() < deadline:
                    QTest.qWait(15)
                self.assertIsNone(viewer.recording.worker)
                self.app.processEvents()

                self.assertTrue(live_bdf.is_file())
                self.assertTrue(sidecar_path_for(live_bdf).is_file())
                self.assertEqual(validate_bdf_edf_compliance(live_bdf), [])
                parsed_live = read_bdf_edf(live_bdf)
                np.testing.assert_allclose(parsed_live.signals["EEG Oz"][:30], 14.5, atol=0.05)

                # 4. File -> Export… menu item invokes the same exporter
                menu_titles = [
                    act.menu().title().replace("&", "")
                    for act in win.menuBar().actions()
                    if act.menu() is not None
                ]
                self.assertEqual(menu_titles[:3], ["File", "View", "Plugins"])
                menu_src_gteg = self.tmp / "menu_source.gteg"
                shutil.copy2(FIXTURE_GTEG, menu_src_gteg)
                exported_via_menu = self.tmp / "from_menu.edf"
                with (
                    patch.object(
                        QFileDialog,
                        "getOpenFileName",
                        return_value=(str(menu_src_gteg), "EEG session (*.gteg)"),
                    ),
                    patch.object(
                        QFileDialog,
                        "getSaveFileName",
                        return_value=(
                            str(exported_via_menu),
                            "EDF+ 16-bit EEG — EEG only (*.edf)",
                        ),
                    ),
                ):
                    res_menu = viewer.export_recording_dialog()
                self.assertIsNotNone(res_menu)
                self.assertTrue(exported_via_menu.is_file())
                self.assertTrue(sidecar_path_for(exported_via_menu).is_file())
                self.assertEqual(validate_bdf_edf_compliance(exported_via_menu), [])
                self.assertEqual(len(read_bdf_edf(exported_via_menu).signals), 8)
            finally:
                if viewer.recording.worker is not None:
                    viewer.recording.worker.wait(10_000)
                viewer.gteg_importer.shutdown()
                viewer.plugin_host.unmount_all()
                win.close()
                win.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_import_replay_supports_gteg_bdf_edf_csv_and_arbitrary_extensions(self) -> None:
        # Prepare .bdf, .edf, CsvRecordSink .csv, and renamed custom extensions (.dat / .eegraw)
        bdf_all = self.tmp / "replay_all.bdf"
        bdf_eeg = self.tmp / "replay_eeg.bdf"
        edf_all = self.tmp / "replay_all.edf"
        export_gteg(FIXTURE_GTEG, bdf_all, fmt="bdf", channels="all")
        export_gteg(FIXTURE_GTEG, bdf_eeg, fmt="bdf", channels="eeg")
        export_gteg(FIXTURE_GTEG, edf_all, fmt="edf", channels="all")

        # Remove sidecar next to bdf_eeg to prove standalone BDF+ without .export.json replays & trims via TAL
        sidecar_path_for(bdf_eeg).unlink()

        # Generate a real CsvRecordSink CSV at 250 Hz
        csv_base = self.tmp / "stream_capture.csv"
        csv_sink = CsvRecordSink(file_name=csv_base, sample_rate=250.0, raw=True, notch="off")
        csv_sink.start()
        n_csv = 500
        t_csv = np.arange(n_csv, dtype=np.float32) / 250.0
        eeg_csv = (20.0 * np.sin(2.0 * np.pi * 10.0 * t_csv))[:, None] * np.ones((1, 8), dtype=np.float32)
        aux_csv = np.zeros((n_csv, 9), dtype=np.float32)
        aux_csv[:, 7] = np.arange(n_csv, dtype=np.float32)
        aux_csv[:, 8] = 1.0
        csv_sink.step({"eeg": eeg_csv, "telemetry": aux_csv})
        csv_sink.stop()
        actual_csv = csv_sink.file_path
        assert actual_csv is not None and actual_csv.is_file()

        # Custom/arbitrary extensions wrapping BDF, GTEG, and CSV payloads
        custom_bdf = self.tmp / "external_session.custom_bdf_ext"
        shutil.copy2(bdf_all, custom_bdf)
        custom_gteg = self.tmp / "archived_session.unicorn_archive"
        shutil.copy2(FIXTURE_GTEG, custom_gteg)
        custom_csv = self.tmp / "tabular_session.dat"
        shutil.copy2(actual_csv, custom_csv)

        prefs = QSettings(str(self.tmp / "replay_prefs.ini"), QSettings.Format.IniFormat)
        with patch("eeg_window.QSettings", return_value=prefs):
            win = QMainWindow()
            sink = DisplaySink(10.0, sample_rate=250, notch="off")
            viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate", "--notch", "off"]), sink)
            viewer.timer.stop()
            win.show()
            # Mount Doodle Jump in the background to ensure non-.gteg imports emit ZERO plugin warning modals
            doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=False)
            doodle.workspace._tick_timer.stop()
            viewer.show_raw(True)
            self.app.processEvents()
            try:
                with patch.object(QMessageBox, "warning") as warn_box:
                    for candidate, expected_fmt, expected_batt in (
                        (FIXTURE_GTEG, "gteg", "87%"),
                        (bdf_all, "bdf", "87%"),
                        (bdf_eeg, "bdf", "—"),
                        (edf_all, "edf", "87%"),
                        (actual_csv, "csv", "—"),
                        (custom_bdf, "bdf", "87%"),
                        (custom_gteg, "gteg", "87%"),
                        (custom_csv, "csv", "—"),
                    ):
                        with self.subTest(path=candidate.name):
                            ok = viewer.gteg_importer.import_file(candidate)
                            self.assertTrue(ok, f"Failed importing {candidate.name}")
                            viewer.gteg_importer.timer.stop()
                            self.app.processEvents()
                            self.assertTrue(sink.is_replay)
                            self.assertTrue(viewer.replay_mode)
                            self.assertEqual(viewer.gteg_importer.imported_format, expected_fmt)
                            self.assertEqual(viewer.stream.text(), "Replay")
                            self.assertEqual(viewer.battery_text.text(), expected_batt)
                            self.assertGreater(len(viewer.canvas._samples), 0)
                    warn_box.assert_not_called()

                # Verify standalone BDF+ without sidecar trimmed padded samples using `end_of_data` TAL
                sess_no_sc, _ = load_any_recording_session(bdf_eeg)
                self.assertEqual(sess_no_sc.sample_count, 2004)
            finally:
                if viewer.recording.worker is not None:
                    viewer.recording.worker.wait(10_000)
                viewer.gteg_importer.shutdown()
                viewer.plugin_host.unmount_all()
                win.close()
                win.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_doodle_jump_plugin_replays_uppercase_bdf_via_plugin_button_and_host_import(self) -> None:
        import nf_doodle_replay

        # Create a 6.0 s (1500-sample) recording with strong 10 Hz posterior alpha + Doodle TAL events
        n = 1500
        fs = 250.0
        t = np.arange(n, dtype=np.float64) / fs
        raw = np.zeros((n, 17), dtype=np.float32)
        alpha_wave = (28.0 * np.sin(2.0 * np.pi * 10.0 * t)).astype(np.float32)
        raw[:, 5] = alpha_wave * 0.9
        raw[:, 6] = alpha_wave
        raw[:, 7] = alpha_wave * 0.95
        raw[:, 10] = 1.0
        raw[:, 14] = 91.0
        raw[:, 15] = np.arange(1, n + 1, dtype=np.float32)
        raw[:, 16] = 1.0
        stamps = np.column_stack((np.arange(n, dtype=np.float64) // 10, 50.0 + t))

        src_gteg = self.tmp / "doodle_source.gteg"
        write_gteg(
            src_gteg,
            raw,
            stamps,
            [
                {
                    "event_id": 1,
                    "phase": "CALIBRATION_END",
                    "condition": "CALIBRATION",
                    "sample_index": 10,
                    "mono_s": 50.04,
                    "detail": "baseline=15.00 target=20.00 n=32",
                },
                {
                    "event_id": 2,
                    "phase": "AID_TRIAL_START",
                    "condition": "WITH_AID",
                    "sample_index": 500,
                    "mono_s": 52.0,
                    "detail": 'button="With Aid" attempt=1 press_index=1 participant=P2',
                },
            ],
            manifest_extra={"start_mono_s": 50.0, "sample_rate_hz": fs, "source_mode": "live_bluetooth"},
        )

        # Export to uppercase `.BDF` and delete sidecar to prove standalone `.BDF` plugin replay
        upper_bdf = self.tmp / "PLUGIN_SESSION.BDF"
        export_gteg(src_gteg, upper_bdf, fmt="bdf", channels="all")
        sc_upper = sidecar_path_for(upper_bdf)
        if sc_upper.is_file():
            sc_upper.unlink()

        # Pure-Python summary analyzer also accepts `.BDF`
        summary = nf_doodle_replay.summarize_doodle_session(upper_bdf)
        self.assertEqual(summary["n_samples"], n)
        self.assertGreater(summary["alpha_10hz_count"], 30)

        prefs = QSettings(str(self.tmp / "doodle_bdf_prefs.ini"), QSettings.Format.IniFormat)
        with patch("eeg_window.QSettings", return_value=prefs):
            win = QMainWindow()
            sink = DisplaySink(10.0, sample_rate=250, notch="60")
            viewer = ViewerWindow(win, view_eeg.parse_args(["--simulate"]), sink)
            viewer.timer.stop()
            win.show()
            doodle = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
            ws = doodle.workspace
            ws._tick_timer.stop()
            self.app.processEvents()
            try:
                # 1. Plugin button now reads "Replay" (not "Replay .gteg") and opens multi-format filter
                self.assertEqual(ws.replay_button.text(), "Replay")

                captured_filters: list[str] = []

                def _fake_open_dlg(_parent, _title, _init_dir, flt):
                    captured_filters.append(flt)
                    return str(upper_bdf), flt.split(";;")[0]

                with patch.object(QFileDialog, "getOpenFileName", side_effect=_fake_open_dlg):
                    ws.replay_button.click()
                self.assertTrue(captured_filters and "*.BDF" in captured_filters[0] and "*.bdf" in captured_filters[0])

                viewer.gteg_importer.timer.stop()
                self.app.processEvents()

                # 2. Both host viewer AND Doodle Jump workspace are synchronized in `.bdf` replay!
                self.assertTrue(viewer.replay_mode)
                self.assertTrue(ws.replay_mode)
                self.assertTrue(ws._host_replay.bound)
                self.assertFalse(ws.replay_bar.isHidden())
                self.assertEqual(ws.replay_mode_banner.text(), "REPLAY (.bdf)")
                self.assertEqual(ws.canvas.replay_badge.text(), "REPLAY (.bdf)")
                self.assertEqual(ws.alpha_hud.signal_pill.text(), "REPLAY (.bdf)")
                self.assertEqual(ws.recording_status_label.text(), "Replay (.bdf)")

                # 3. Calibrated baseline recovered from BDF TAL, and synthesized gameplay climbs > 0 m!
                assert ws._archive_timeline is not None
                self.assertAlmostEqual(ws._archive_timeline.base_uv2, 15.0, places=2)
                self.assertAlmostEqual(ws._archive_timeline.target_uv2, 20.0, places=2)

                info_mid = ws.seek_archive_time(4.5)
                self.assertIsNotNone(info_mid["oz_uv2"])
                self.assertGreater(float(info_mid["oz_uv2"]), 100.0)
                self.assertIsNotNone(ws.spectrogram_widget.snapshot)
                self.assertGreater(len(ws._replay_states), 20)
                max_score = max(int(st.get("score", 0)) for st in ws._replay_states)
                max_y = max(float(st.get("player_y", 40.0)) for st in ws._replay_states)
                self.assertGreater(max_y, 60.0)
                self.assertGreaterEqual(max_score, 0)

                # Scrubbing Doodle's replay slider seeks both plugin and host replay sample cursor
                ws._on_replay_scrub(len(ws._replay_states) // 2)
                self.assertGreater(viewer.gteg_importer.position_sample, 500)

                # 4. Exiting replay restores live controls, and loading a `.gteg` still shows `REPLAY (.gteg)`
                ws.exit_replay_mode()
                self.assertFalse(ws.replay_mode)
                self.assertFalse(viewer.replay_mode)

                self.assertTrue(viewer.gteg_importer.import_file(src_gteg))
                viewer.gteg_importer.timer.stop()
                self.assertTrue(ws.replay_mode)
                self.assertEqual(ws.replay_mode_banner.text(), "REPLAY (.gteg)")
                self.assertEqual(ws.recording_status_label.text(), "Replay (.gteg)")
            finally:
                viewer.gteg_importer.shutdown()
                viewer.plugin_host.unmount_all()
                win.close()
                win.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    unittest.main()
