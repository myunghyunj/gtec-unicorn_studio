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

The table records checks run on implementation commit [5abf229](https://github.com/myunghyunj/gtec_unicorn-viewer/commit/5abf2294514a5eb632afe3f4ca753d1fe8771374). The pull request records subsequent retests, native job results, and the downloadable artifacts for its current head. [Candidate PR and checks](https://github.com/myunghyunj/gtec_unicorn-viewer/pull/1/checks)

| Check | Status | Evidence or verification to perform |
| --- | --- | --- |
| Handoff reference tests | PASS | All 15 tests passed on CPython 3.12.13. Ran `python -m unittest discover -s reference -p 'test_protocol_core.py' -v` in the supplied handoff. |
| v1.0.0 baseline Doodle and recording tests | PASS | All 33 tests passed in 32.340 s against the starting revision on macOS 27.3 arm64, CPython 3.14.5 and Qt 6.11.3. Ran `QT_QPA_PLATFORM=offscreen python -W error::ResourceWarning -m unittest -v tests.test_nf_doodle_plugin tests.test_eeg_recording`. |
| Four-stage Qt simulation and save | PASS | An injected clock drove real Qt paint events. The host recorder saved 30,550 generated scans. Replay and numerical comparisons verified the raw data and counters, failed calibration and retry, three ON/OFF pairs, manual pause, dropout recovery, manual finish, game-over and a second round. |
| Archive integrity and interpretation | PASS | Regression tests verify byte-identical repeated enrichment, exact high counters, retention of unrelated members, old replay and future-schema preservation. Incomplete pairs return a null contrast. A replay-derived recording keeps its provenance even if the original source was a live headset. |
| Wheel | PASS | An isolated installation found the Doodle manifest, all three protocol modules and the viewer entry point. |
| Local source suite | PASS | All 331 tests passed in 124.796 s on macOS arm64, CPython 3.14.5. Ran `python -W error::ResourceWarning -m unittest discover -s tests -t . -v` with offscreen Qt. |
| Local macOS package | PASS | Built the arm64 DMG with a macOS 14.0 deployment target. The extracted app passed strict ad-hoc signature and disk-image verification, launched twice with a pre-provisioned environment and completed the same 30,550-scan simulation. |
| Windows payload staging on macOS | PASS | Audited the staged file list and ran the full simulation from that layout. Native PE, NSIS and upgrade verification run on the Windows job. |
| Independent code reviews | PASS | Two fresh-context reviews reproduced issues involving stale and held features, hidden measurement, worker-only samples, late attachment, partial probe interpretation, save recovery and terminal replay. Targeted rechecks passed on the implementation commit. |
| Hosted native builds and checksums | PENDING at the local checkpoint | Both PR jobs use CPython 3.12, run the full suite, build their native artifacts and verify their sidecars. The per-commit results and downloads are attached to the PR. |
| Fresh install and upgrade | PENDING at the local checkpoint | Hosted jobs exercise clean dependency setup, repeated launch and packaged replay. The Windows installer job upgrades the published v1.0.0 installation and checks preservation of custom plugin and recording files through uninstall. |
| Live headset | PENDING | On each platform, pair the headset, record all stages, interrupt the signal, verify safe hold and recovery, then reopen the recording and check its source and counter continuity. Verify save on disconnect. |
| Classroom pilot | PENDING | Run one timed session, retain a consented trace and result plot, and record headset, software version and operator observations. Software paint acknowledgements are the available display timing measurement. |


## Candidate artifacts

| Payload | Matching checksum file |
| --- | --- |
| `unicorn-viewer-1.1.0-macos-arm64.dmg` | `unicorn-viewer-1.1.0-macos-arm64.dmg.sha256` |
| `unicorn-viewer-1.1.0-windows-x64-setup.exe` | `unicorn-viewer-1.1.0-windows-x64-setup.exe.sha256` |
| `unicorn-viewer-1.1.0-windows-x64.zip` | `unicorn-viewer-1.1.0-windows-x64.zip.sha256` |

Each build produces its own SHA-256 sidecars. Download the sidecar from the same Actions run as the payload. The release workflow checks each payload and the complete set of six filenames before publishing a matching production tag. Development builds use the feature branch. [Release workflow](../.github/workflows/release.yml)
