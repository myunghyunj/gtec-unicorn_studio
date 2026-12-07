# Guided Demo v1.1.0 release candidate

The candidate branch is `feat/v1.1-guided-alpha-demo`. Its starting revision is
[`f99326c`](https://github.com/myunghyunj/gtec_unicorn-viewer/commit/f99326ce005d9e71e6e7139d88d8b7eaf01a183a),
verified against GitHub main on December 7, 2026. The previous application release is
[`v1.0.0`](https://github.com/myunghyunj/gtec_unicorn-viewer/releases/tag/v1.0.0).
The game engine and raw archive retain their existing 1.1 and 1.0 contracts.

## Candidate release notes

Doodle now offers a recorded, eyes-open Guided Demo. A personal baseline must pass the clean-data threshold before the character OFF/ON checks, fixed-platform practice and keyboard-steered game. Practice and game share the same continuous alpha boost. A game-over ends the round while the session clock and calibration continue. The original Free Play remains available.

Guided recordings add `doodle_protocol_v1.jsonl` for phase timing, signal quality, calibrations, applied jumps and results. Raw data, counters and legacy alpha columns keep their existing formats. The replay tool can render guided scenes and export a summary with `--summary-only`. Existing recordings open as Free Play. The demonstration measures real-time feedback and gameplay feasibility. [Guide and recorded simulator example](GUIDED_DEMO.md)

## Integration decisions

| Task | Owner and contract |
| --- | --- |
| 00. Acquisition and baseline | `view_eeg.build_pipeline` owns the source. Doodle receives queued raw frames through the existing plugin. |
| 01. Protocol and signal | The GUI owns transitions and acknowledges the requested scene. The tracker and guard supply one estimate per 25 new scans, including the quality of the full 500-scan window. The save worker can drain data without mutating the scene. |
| 02. Calibration | Twenty seconds of eyes-open recording, a maximum 0.50 s admission delay and 80% eligible slot coverage. Freeze the successful baseline, target and configuration together. |
| 03. Pre-flight | Three timed ten-second OFF/ON pairs, with a separate measurement interval and software presentation time for each condition. |
| 04–05. Practice and game | The existing engine owns alpha smoothing and vertical physics. Practice uses one fixed platform. Full game uses keyboard steering and can span several rounds. Durations default to 120 and 600 seconds. |
| 06. Archive and replay | Doodle enriches the recorder's archive under its existing lock. Guided records use an optional member. Replay reads saved phases and does not start acquisition or calibration. |
| 07. Native packages | Existing macOS arm64 and Windows x64 workflows build the distributable payloads. A production tag invokes the release workflow. |

## Evidence

| Check | Status | Evidence or verification to perform |
| --- | --- | --- |
| Handoff reference tests | PASS | All 15 tests passed on CPython 3.12.13. Ran `python -m unittest discover -s reference -p 'test_protocol_core.py' -v` in the supplied handoff. |
| v1.0.0 baseline Doodle and recording tests | PASS | All 33 tests passed in 32.340 s against the starting revision on macOS 27.3 arm64, CPython 3.14.5 and Qt 6.11.3. Ran `QT_QPA_PLATFORM=offscreen python -W error::ResourceWarning -m unittest -v tests.test_nf_doodle_plugin tests.test_eeg_recording`. |
| Four-stage Qt simulation and save | PASS | An injected clock drove real Qt paint events. The host recorder saved 30,550 generated scans. Replay and numerical comparisons verified the raw data and counters, failed calibration and retry, three ON/OFF pairs, manual pause, dropout recovery, manual finish, game-over and a second round. |
| Archive integrity and interpretation | PASS | Regression tests verify byte-identical repeated enrichment, exact high counters, retention of unrelated members, old replay and future-schema preservation. Incomplete pairs return a null contrast. A replay-derived recording keeps its provenance even if the original source was a live headset. |
| Wheel | PASS | An isolated installation found the Doodle manifest, all three protocol modules and the viewer entry point. |
| Local source suite | PENDING | Run the strict full suite against the final candidate snapshot. |
| Native platform CI and checksums | PENDING | Run the full suite on macOS arm64 and Windows x64 with Python 3.12. Build and verify the DMG, portable ZIP, NSIS installer and SHA-256 sidecars. |
| Installed and upgraded applications | PENDING | Exercise a clean first launch, repeated launch, packaged Guided Demo and preservation of user data through upgrade/uninstall on both systems. |
| Live headset | PENDING | On each platform, pair the headset, record all stages, interrupt the signal, verify safe hold and recovery, then reopen the recording and check its source and counter continuity. Verify save on disconnect. |
| Classroom pilot | PENDING | Run one timed session, retain a consented trace and result plot, and record headset, software version and operator observations. Software paint acknowledgements are the available display timing measurement. |
