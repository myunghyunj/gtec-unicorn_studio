# Doodle Guided Demo

Select **Guided Demo** in Doodle. Choose the posterior channel and practice/game durations before starting. The default uses Oz and lasts 13 min 20 s, plus instructions, result screens, pauses and up to 0.50 s to finalize calibration. Start with the viewer in simulation to rehearse.

```sh
python view_eeg.py --simulate --open-plugin doodle_jump
```

For a headset session, connect through the viewer's usual acquisition screen. Confirm that new samples are arriving. Start the demo and choose a new `.gteg` file, or explicitly attach to the active recording. Keep the Doodle canvas visible. Switching away or minimizing during a measured stage ends the run as partial. In Practice or Game, pause before switching away and resume when the canvas is visible again.

| Stage | What the participant does | When to continue |
| --- | --- | --- |
| Calibration · 20 s | Keep eyes open and head still. Look at the stationary character. | Continue after the baseline passes. On failure, check electrode contact, reduce movement and retry. Each attempt remains in the recording. |
| Pre-flight · 60 s | Keep looking at the same location. The character disappears for 10 s and returns for 10 s, three times. | Continue after all six conditions. The response may vary in direction or be too sparse to estimate. |
| Practice · 120 s by default | Watch the character bounce on a fixed normal platform. Posterior alpha changes the boost. | Finish practice early or wait for the time limit. |
| Doodle Jump · 600 s by default | Steer with Left/Right or A/D. The same alpha mapping changes jump strength. | After game-over, start another round with the same calibration, or finish the session. |

![Six actual simulator screens showing calibration, character OFF and ON, fixed-platform practice, full game and results](previews/doodle-guided-demo.png)

**Recording and interruptions.** The host records throughout instructions, holds and pauses. Manual pause in Practice or Game freezes the stage clock. A transient signal hold freezes reward and movement while the clock continues. Resuming control requires a fresh clean window. Stop or disconnect ends the run as partial. A recording explicitly attached to the demo remains under the operator's control. Wait for the viewer's save status before closing. If the viewer reports a raw-only save, the EEG file is available. Select **Retry saving guided data** to attach the retained results to that same recording.

## How alpha affects the game

The existing tracker analyzes a two-second window (500 samples at 250 Hz) every 25 new samples. It integrates Hann-periodogram power across 8–12 Hz. Selecting the posterior mean averages three powers from PO7, Oz and PO8. Calibration discards the first two seconds and, by default, requires at least 144 of the 180 eligible endpoint slots. The baseline B is the median accepted power. The target T equals B + max(0.5 × IQR, 0.25 × B), in µV². Guided calibration requires a positive, usable baseline.

The balanced controller scales the ratio P/B continuously. Each eligible update moves the boost 28% of the way to the new request. Even zero boost gives a basic jump. On a normal platform, takeoff speed ranges from 540 to 821 world units/s, with less gravity during higher-boost ascents. Springs in the full game retain their multiplier. The target T is used to describe time above target.

## Read the results

Open the saved recording in Doodle replay. Guided playback follows the recorded presentation, pauses and world state. A v1.0 Free Play recording opens with its original game behavior. To inspect a machine-readable summary or render a movie, use the replay tool.

```sh
python src/nf_doodle_replay.py --gteg session.gteg --summary-only --summary-json results.json
python src/nf_doodle_replay.py --gteg session.gteg --out-mp4 replay.mp4
```

- **Coverage** gives the fraction of eligible updates with usable data. Signal coverage can exceed online coverage when clean samples arrive too late for feedback. Stage results use disjoint 100 ms hops between contiguous accepted updates. Gaps earn no time. An undefined percentage or contrast appears as null.
- **Pre-flight response** gives one median log-power difference (ON minus OFF) per pair. Read each alongside its two coverage values. These three within-person observations describe a visual response.
- **Game performance** includes rounds and score. Steering, landings, springs and scrolling also affect the score. The demo measures gameplay feasibility. Testing learning would require a separate assessment of voluntary regulation.
- **Timing and provenance** distinguish the software paint acknowledgement, the nominal sample times, the host frame receipt and GUI processing. A paint acknowledgement gives software timing. Physical display onset would require an external measurement. Host metadata distinguishes simulation, hardware test signal and live Bluetooth.

### Example from the simulator

The automated run used a 10 Hz sine wave with amplitudes of 10 µV for OFF and 14 µV for ON. Because power scales with squared amplitude, each pair yielded a log-power difference of approximately 0.673. The trace starts after successful calibration. Breaks indicate excluded or unavailable windows. The run included a manual pause, a dropout, a missed landing and a second round. These values come from generated samples.

![Recorded simulator alpha ratio, gaps and three paired OFF–ON comparisons](previews/doodle-guided-trace.png)

### Archive layout

The `.gteg` container remains version 1.0. Its raw streams, timestamps, exact counters and legacy alpha table retain their formats. Optional `doodle_protocol_v1.jsonl` records identify the run and row sequence. Run and phase records identify settings, presentation, timing and completion. Feature and quality records distinguish clean data from eligibility for live feedback. Jump records link actual impulses to their controlling features where available. `manifest.game.protocol` identifies the extension and runs.

The run summary records whether raw capture covered the run and where coverage began. A run stopped early can still have complete raw data up to Stop. If a file begins partway through a known protocol, the omitted prefix is reported separately. Missing coverage information in an older file remains unknown.

Source sample indices and recording-local sample indices are zero-based and inclusive at both ends. A 500-sample window therefore spans 499 intersample intervals. Phase intervals include onset and exclude the endpoint. Descriptive estimates use clean windows wholly inside the measured phase. Live control also requires delivery within the configured freshness limit (0.50 s by default), the current feedback stage and a clear guard.
