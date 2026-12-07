# Alpha Ring Runner Neurofeedback Plugin — Authoritative Specification

**Status:** Active Specification (`v1.2.0` — Concentric Alpha Modulation, Paired 1-Minute Group Comparison & STFT Pulse-Train Visualization)  
**Package Root:** `plugins/alpha_ring_runner/`  
**Plugin ID:** `"alpha_ring_runner"` (`name="Alpha Ring Runner"`, `menu_title="Open Alpha Ring Runner"`, `segment_label="Runner"`, `shortcut=""`, `order=50`, auto-shortcut `Ctrl+5` / `⌘5` from `AUTO_SHORTCUT_POOL` on default startup, `entrypoint="plugin:create_plugin"`)  
**Companion Guides:** [PLUGIN_ARCHITECTURE.md](PLUGIN_ARCHITECTURE.md), [DOODLE_PLUGIN_SPEC.md](DOODLE_PLUGIN_SPEC.md), [USER_GUIDE.md](USER_GUIDE.md)  
**Shared Host & DSP Dependencies:** `src/eeg_plugin_sdk.py`, `src/eeg_nf_dsp.py`, `src/eeg_spectrum.py`, `src/eeg_colormaps.py`, `src/eeg_materials.py`, `src/eeg_glass.py`, `src/eeg_typography.py`, `src/gteg_format.py`

---

## 1. Purpose, Neurofeedback Hypothesis & Experimental Protocol

Unlike passive one-way alpha maximization—where simply closing one's eyes indefinitely saturates posterior `8.0–12.0 Hz` power—**Alpha Ring Runner** (`동심원 세기 조절`) trains **active, bounded posterior alpha modulation** inside a concentric target annulus while comparing within-subject 1-minute running distance across two conditions (**`Without Aid`** vs. **`With Aid`**) across a multi-participant group (`P1..PN`).

### 1.1 Three-Zone Concentric Alpha Gauge (`plugins/alpha_ring_runner/engine.py`)
Live posterior `8.0–12.0 Hz` power $P_\alpha(t)$ ($\mu\text{V}^2$, computed on `500`-sample `2.0 s` Hann windows at `25`-sample `10 Hz` hops via `eeg_nf_dsp.PosteriorAlphaTracker` on raw unfiltered EEG for `"oz"` or `"posterior_mean"`) is mapped logarithmically from personal low/high anchors $(P_{\text{low}}, P_{\text{high}})$ onto normalized radius $r(t) \in [0.0, 1.0]$ (`R_MAX = 1.00`):

$$s(t) = \frac{\log_{10}\!\left(\max(P_\alpha(t), 10^{-3})\right) - \log_{10} P_{\text{low}}}{\log_{10} P_{\text{high}} - \log_{10} P_{\text{low}}}, \qquad r_{\text{raw}}(t) = \operatorname{clamp}\!\left(0.22 + 0.66\,s(t),\; 0.0,\; 1.0\right)$$

Constants: `ANCHOR_LOW_RADIUS = 0.22`, `ANCHOR_HIGH_RADIUS = 0.88`, `R_IN = 0.42`, `R_OUT = 0.78`, `R_MAX = 1.00`, `MIN_POWER_FLOOR_UV2 = 1e-3`, `DEFAULT_P_LOW_UV2 = 4.0`, `DEFAULT_P_HIGH_UV2 = 12.0`, `MIN_ANCHOR_RATIO = 1.35`, `FALLBACK_ANCHOR_RATIO = 2.20`, `QUICK_CAL_RATIO = 2.40`, `RADIUS_EMA_ALPHA = 0.40`.

* **Anchor Sanitization (`sanitize_anchors(p_low_uv2, p_high_uv2) -> tuple[float, float, bool]`):** Rejects `bool`/non-numeric/non-finite inputs (falling back to `DEFAULT_P_LOW_UV2 = 4.0` and `low * FALLBACK_ANCHOR_RATIO`), clamps powers to `>= 1e-3`, and enforces `p_high >= 1.35 * p_low`; if `p_high_raw < 1.35 * low`, substitutes `2.20 * low` and returns `used_dynamic_range_floor = True`.
* **EMA Radius Smoothing:** On the first valid `AlphaEstimate` after startup, `set_channel_mode`, `set_calibration`, or `reset_calibration_to_defaults`, `live_radius_norm` seeds directly to `r_raw`; subsequent 10 Hz estimates update via `live_radius_norm = clamp(0.40 * r_raw + 0.60 * prev, 0.0, 1.0)`.

| Zone (`classify_ring_zone`) | Normalized Radius Range | Exact $\mu\text{V}^2$ Band (`ring_band_uv2`) | Runner Physics Behavior |
| :--- | :--- | :--- | :--- |
| **`"under"`** (Inner Circle) | $0.00 \le r < 0.42$ (`R_IN`) | $< P_{\text{low}}(P_{\text{high}}/P_{\text{low}})^{10/33}$ | Resting eyes-open baseline ($r = 0.22$ at $P_{\text{low}}$); base jogging velocity `BASE_SPEED_MPS = 2.5 m/s` (`150.0 m / 60 s`). |
| **`"in_ring"`** (Teal Target Annulus) | $0.42 \le r \le 0.78$ (`[R_IN, R_OUT]`) | $[P_{\text{ring,in}},\, P_{\text{ring,out}}]$ | Active modulated alpha matched to the concentric ring; triggers **BOOST** sprint at `BOOST_SPEED_MPS = 7.0 m/s` (`420.0 m / 60 s` ceiling). |
| **`"overshoot"`** (Outer Margin) | $0.78 < r \le 1.00$ (`> R_OUT`) | $> P_{\text{low}}(P_{\text{high}}/P_{\text{low}})^{28/33}$ | Passive eyes-closed saturation ($r = 0.88$ at $P_{\text{high}}$); boost disengages and cuts off active pulses if $r \ge 0.84$ for $\ge 0.35\text{ s}$. |

### 1.2 Dual Boost Mechanics (`VALID_BOOST_MODES = ("pulse", "continuous")`)
1. **`"pulse"` (Discrete Dash Pulse — Default):**
   * Dwelling inside `"in_ring"` (`0.42 <= r <= 0.78`) for `PULSE_TRIGGER_DWELL_S = 0.10 s` while `cooldown_remaining_s <= 0` and `not _requires_reentry_below_rout` triggers a discrete `PULSE_DURATION_S = 1.40 s` sprint dash at `7.0 m/s`, increments `boost_pulse_count`, opens a `(t_start_s, t_end_s)` boost interval, and emits `("BOOST_PULSE", <CONDITION>)`.
   * When a pulse completes normally, `PULSE_COOLDOWN_S = 0.60 s` cooldown begins (`2.5 m/s` base speed; sub-step remainder `rest_dt = dt_eff - pulse_dt` is split precisely between `7.0 m/s` and `2.5 m/s`).
   * **Active Overshoot Cutoff:** If `live_radius_norm >= PULSE_OVERSHOOT_CUTOFF_RADIUS` (`0.84`) accumulates for `>= PULSE_OVERSHOOT_CUTOFF_DWELL_S` (`0.35 s`, decaying linearly at `-dt_eff` below `0.84`) during an active pulse, the pulse terminates early, closes the boost interval, starts `0.60 s` cooldown, latches `_requires_reentry_below_rout = True` until `live_radius_norm <= R_OUT` (`0.78`), and emits `("BOOST_OVERSHOOT_CUTOFF", <CONDITION>)`.
   * Produces rhythmic `ON/OFF` character dashes aligned with `8–12 Hz` alpha bursts (**pulse train**) on the STFT spectrogram.
2. **`"continuous"` (Continuous In-Ring Sprint):**
   * Runner sprints at `7.0 m/s` continuously while `zone == "in_ring"` and `signal_ok == True`, returning to `2.5 m/s` immediately outside `[0.42, 0.78]`. Entering `"in_ring"` increments `boost_pulse_count`, opens a boost interval, and emits `("BOOST_PULSE", <CONDITION>)`; exiting `"in_ring"` closes the interval.

### 1.3 Multi-Participant Paired Protocol & `SIGNAL HOLD` Fairness
For each participant `P1..PN` (`ExperimentStore`):
1. **Participant Selection & Clean Isolation (`AlphaRingRunnerWorkspace.select_participant`):**
   * Selecting or creating a participant (`+ Next` -> `P2, P3, ...`) cancels any active calibration, aborts any running trial (logging `TRIAL_ABORT` if `.gteg` recording is active), clears frozen trial spectrograms, and either restores `rec.calibration` (syncing `engine`, `tracker`, `guard`, `spectrogram`, and `channel_combo`) or calls `engine.reset_calibration_to_defaults()` when `rec.calibration is None` so a new participant never inherits a prior participant's personal anchors.
2. **Personal Calibration (`DualAnchorCalibrator`, `VALID_CAL_MODES = ("dual_20s", "quick_10s")`):**
   * **`"dual_20s"` (Default, `2 x 10.0 s` clean-EEG clock, `DUAL_STAGE_DURATION_S = 10.0`):**
     * Stage 1 (`"low_anchor"`, `10.0 s` Eyes-Open relaxed gaze, skipping initial `min(CAL_SKIP_INITIAL_S=1.5, 0.25 * stage_duration_s)` transient) computes $P_{\text{low}} = \operatorname{median}(\text{clean})$ when `>= MIN_STAGE_ESTIMATES` (`3`) clean positive estimates exist (else `DEFAULT_P_LOW_UV2 = 4.0`, `used_fallback = True`).
     * Stage 2 (`"high_anchor"`, `10.0 s` Eyes-Closed / peak relaxation, skipping initial `1.5 s` transient) computes $P_{\text{high}} = P_{80}(\text{clean})$ when `>= 3` clean estimates exist (else `2.20 * p_low`, `used_fallback = True`), then passes `(p_low, p_high)` through `sanitize_anchors`.
   * **`"quick_10s"` (`QUICK_CAL_DURATION_S = 10.0` clean-EEG clock):** Single Eyes-Open stage setting $P_{\text{high}} = 2.40\,P_{\text{low}}$ (`QUICK_CAL_RATIO = 2.40`).
   * `finish_early()` finalizes immediately from collected clean estimates (or safe defaults).
3. **Optional Warmup (`"warmup"`, `WARMUP_DURATION_S = 15.0 s`):** `aid_visible = True`; logs `rec.warmup_count += 1` and `rec.last_warmup` without modifying 1-minute comparison slots.
4. **Condition A — `Without Aid` (`"without_aid"`, `TRIAL_DURATION_S = 60.0 s`):** Concentric target ring and live radius circle are strictly masked (`aid_visible = False`, `"WITHOUT AID (원 가림)"`). By default `mask_spec_checkbox` (`"Mask live STFT during Without-Aid"`, checked) also masks the live spectrogram during the run so it cannot act as an indirect visual gauge, automatically revealing the frozen `0..60 s` pulse-train spectrogram upon trial completion.
5. **Condition B — `With Aid` (`"with_aid"`, `TRIAL_DURATION_S = 60.0 s`):** Concentric target ring (`[R_IN, R_OUT]`), outer overshoot boundary (`R_MAX`), and live radius circle $r(t)$ are visible in real time (`aid_visible = True`) alongside the boosting character and live `2–25 Hz` STFT spectrogram.
6. **Re-Run & Abort Safety:** `ExperimentStore.record_trial` updates `without_aid` or `with_aid` only when a run reaches `phase == "trial_complete"`; clicking `Stop` (`abort_trial`) preserves any previously completed trial distance for that participant.
7. **`SIGNAL HOLD` Fairness & Spectrogram Clock Lockstep:**
   * Trials and calibrations advance **only** while live valid EEG is streaming cleanly:
     1. Pre-stream startup (`_last_valid_frame_mono_s is None` while a trial or calibration is active) enters `"Waiting for valid EEG samples"` hold (`signal_ok = False`).
     2. `ArtifactAndTiltGuard` dropout, rail clipping, dry-cap AC amplitude (`> 1200 µV` default), or IMU motion artifact (including `0.25 s` post-artifact hold-off) enters `SIGNAL HOLD`.
     3. Live valid-frame stalls exceeding `_STREAM_STALL_TIMEOUT_S = 2.0 s` enter `"EEG stream stalled (>2.0 s without valid data)"` hold across **both** active trials and active calibrations.
     4. Live Bluetooth failure (`AlphaRingRunnerPlugin.on_connection_failed`) drains pre-disconnect queued frames first and immediately latches sticky `"Bluetooth disconnected: <msg>"` `SIGNAL HOLD` until valid frames (`validation == 1.0`) resume.
   * During active-trial `SIGNAL HOLD`, `engine.elapsed_active_s` and `distance_m` pause (`hold_duration_s` and `hold_count` increment) AND `AlphaRingRunnerWorkspace` invokes `PulseSpectrogramBuffer.mark_gap()` (inserting a single idempotent `NaN` seam rather than scrolling held wall-clock samples) so the completed `60.0 s` frozen spectrogram retains the full `0..60 s` active trial aligned 1:1 with `boost_intervals`.

---

## 2. Package Map, Threading & Shared Host Inspector Fold Lease

| Repository-Relative Path | Qt Imports | Responsibility & Public Exports |
| :--- | :--- | :--- |
| `plugins/alpha_ring_runner/plugin.json` | None | Zero-import declarative manifest (`id="alpha_ring_runner"`, `segment_label="Runner"`, `order=50`, `version="1.2.0"`, `entrypoint="plugin:create_plugin"`). |
| `plugins/alpha_ring_runner/__init__.py` | Lazy (`__getattr__`) | PEP-562 lazy package exports; importing `engine`, `spectrogram_buffer`, or `experiment_store` loads `0` `PySide6` modules. |
| `plugins/alpha_ring_runner/engine.py` | **0 Qt** | `R_IN`, `R_OUT`, `R_MAX`, `ANCHOR_LOW_RADIUS`, `ANCHOR_HIGH_RADIUS`, `DEFAULT_P_LOW_UV2`, `DEFAULT_P_HIGH_UV2`, `MIN_ANCHOR_RATIO`, `FALLBACK_ANCHOR_RATIO`, `QUICK_CAL_RATIO`, `MIN_POWER_FLOOR_UV2`, `DUAL_STAGE_DURATION_S`, `QUICK_CAL_DURATION_S`, `CAL_SKIP_INITIAL_S`, `MIN_STAGE_ESTIMATES`, `WARMUP_DURATION_S`, `TRIAL_DURATION_S`, `BASE_SPEED_MPS`, `BOOST_SPEED_MPS`, `PULSE_TRIGGER_DWELL_S`, `PULSE_DURATION_S`, `PULSE_COOLDOWN_S`, `PULSE_OVERSHOOT_CUTOFF_RADIUS`, `PULSE_OVERSHOOT_CUTOFF_DWELL_S`, `RADIUS_EMA_ALPHA`, `VALID_BOOST_MODES`, `VALID_CAL_MODES`, `VALID_CONDITIONS`, `sanitize_anchors`, `compute_normalized_radius`, `ring_band_uv2`, `classify_ring_zone`, `RingCalibrationResult`, `DualAnchorCalibrator`, `TrialRunSummary`, `AlphaRingRunnerEngine`. |
| `plugins/alpha_ring_runner/spectrogram_buffer.py` | **0 Qt** | `SPEC_WIN_SAMPLES` (`250`), `SPEC_HOP_SAMPLES` (`25`), `SPEC_OVERLAP` (`0.90`), `SPEC_FMIN_HZ` (`2.0`), `SPEC_FMAX_HZ` (`25.0`), `ALPHA_FMIN_HZ` (`8.0`), `ALPHA_FMAX_HZ` (`12.0`), `DEFAULT_SPAN_S` (`60.0`), `PSD_DB_FLOOR` (`1e-4`), `SpectrogramSnapshot`, `PulseSpectrogramBuffer` (`push_frame`, `mark_gap`, `compute_live_snapshot`, `freeze_completed_trial`, `clear_frozen_trial`, `reset`, `set_channel_mode`). |
| `plugins/alpha_ring_runner/experiment_store.py` | **0 Qt** | `ParticipantRecord`, `GroupComparisonStats`, `ExperimentStore` (`CSV_COLUMNS`, `normalize_participant_id`, `ensure_participant`, `add_next_participant`, `record_calibration`, `record_trial`, `compute_group_stats`, `to_csv_string`, `export_csv`, `to_manifest_payload`, `export_json`, `clear`). |
| `plugins/alpha_ring_runner/canvas_widgets.py` | `PySide6` | `REPLAY_BADGE_TEXT` (`"REPLAY (.gteg)"`), `ConcentricRingWidget`, `RunnerTrackWidget` (responsive 1-/2-row `top_hud` + `Panels ▸` / `◂ Panels` fold button), `PulseSpectrogramWidget` (`MATLAB · Jet` 256-entry LUT, `6–22 Hz` auto-contrast, `8–12 Hz` dashed guides, `BOOST` pulse ribbon), `PairedComparisonChartWidget`. |
| `plugins/alpha_ring_runner/workspace.py` | `PySide6` | `AlphaRingRunnerWorkspace`: Light/Dark material tokens, empty-backdrop `_DockedRunnerGlass` cards, `Key_Space` `ShortcutOverride` protection, shared host inspector fold lease (`sync_host_inspector_fold` / `release_host_inspector_fold`), isolated host `.gteg` replay buffers, and CSV/JSON export dialogs. |
| `plugins/alpha_ring_runner/plugin.py` | `PySide6` | `PLUGIN_MANIFEST`, `PLUGIN_ENTRY`, `AlphaRingRunnerPlugin(BaseViewerPlugin)`, `create_plugin`, `plugin_menu_actions` (`Fold Side Panels`, `Add & Select Next Participant`, `Export Group Comparison (.csv)…`, `Export Group Comparison (.json)…`), late-mount recording detection, and in-flight/unmount-safe `.gteg` enrichment. |

### 2.1 Threading, UI Responsiveness & Host Inspector Fold Lease
* **Non-Blocking Acquisition Tap (`RawStreamSubscription`):** `DisplaySink` delivers read-only `(eeg_f32, telemetry_f32, arrival_mono_s, recorded_sample_index)` copies onto a `>= 20 s` bounded queue drained on a `16 ms` (`~60 fps`) Qt main-thread `QTimer` under `AlphaRingRunnerWorkspace._dsp_lock` (`threading.RLock`).
* **60 fps UI Rules:** Sidebar cards use `_DockedRunnerGlass` (`_sources = ()`, zero main-thread `widget.grab()` Gaussian blur). `RunnerTrackWidget.top_hud` dynamically measures all five HUD widgets via `QFontMetrics` and wraps cleanly between a 1-row (`42 px`) wide layout and a 2-row (`~64 px`, compact badge/speed text when `inner_w < 430 px`) narrow layout so zero labels clip even at `320 px` viewport width, positioning calibration and `SIGNAL HOLD` banners below `top_hud.geometry().bottom() + 8 px` and clamped within `w - 20 px`.
* **6–22 Hz STFT Contrast Auto-Scaling (`PulseSpectrogramWidget`):** Computes `[12th, 98.5th]` dB percentiles (minimum `10 dB` span, expanding to `+12 dB`) from finite bins inside `6.0–22.0 Hz` (falling back to `2.0–25.0 Hz` only if `6–22 Hz` has no finite values) so residual `2–5 Hz` sub-delta drift cannot compress `8–12 Hz` alpha pulse contrast.
* **Keyboard Focus & `Key_Space` `ShortcutOverride`:** Clicking `Panels ▸` / `◂ Panels` returns focus to `RunnerTrackWidget`, while `AlphaRingRunnerWorkspace.eventFilter` and `event` accept `QEvent.Type.ShortcutOverride` on unmodified `Qt.Key.Key_Space` so `ViewerWindow.freeze_action` never hijacks focused button or checkbox activation.
* **Shared Host Inspector Fold Lease (`eeg_plugin_sdk.sync_host_inspector_fold` / `release_host_inspector_fold`):** Both `DoodleJumpWorkspace` and `AlphaRingRunnerWorkspace` coordinate through a single `_HostInspectorFoldController` attached to `viewer`. Folding hides the plugin's own right sidebar (`284 px` in Doodle, `312 px` in Runner) and suppresses `viewer.inspector_button` while that folded page is the active docked tab—seamlessly preserving folded suppression when switching directly between two folded plugins, restoring the user's pre-fold inspector visibility on `Map` / `Traces` / `Posterior` / `Calm` / Pop-Out / Unmount, and updating the saved user preference whenever the user manually toggles `Ctrl+I`.

---

## 3. Data Models, CSV/JSON Schemas & `.gteg` v1.0 Enrichment

### 3.1 Engine Snapshot & Summary Schemas (`engine.py`)
* **`RingCalibrationResult.to_dict()` (10 keys):** `channel_mode`, `cal_mode`, `p_low_uv2`, `p_high_uv2`, `ring_in_uv2`, `ring_out_uv2`, `n_low_estimates`, `n_high_estimates`, `used_fallback`, `used_dynamic_range_floor`.
* **`TrialRunSummary.to_dict()` (24 keys):** `participant_id`, `condition`, `duration_active_s`, `distance_m`, `in_zone_time_s`, `in_zone_pct`, `under_time_s`, `under_pct`, `overshoot_time_s`, `overshoot_pct`, `boost_time_s`, `boost_pct`, `boost_pulse_count`, `boost_intervals` (`[[t0, t1], ...]`), `mean_alpha_uv2`, `median_alpha_uv2`, `mean_radius_norm`, `hold_duration_s`, `hold_count`, `channel_mode`, `boost_mode`, `p_low_uv2`, `p_high_uv2`, `completed_utc_iso`.
* **`AlphaRingRunnerEngine.snapshot()` (32 keys):** `participant_id`, `phase` (`"idle" | "calibrating" | "warmup" | "without_aid" | "with_aid" | "trial_complete"`), `active_condition`, `aid_visible`, `channel_mode`, `boost_mode`, `p_low_uv2`, `p_high_uv2`, `ring_in_uv2`, `ring_out_uv2`, `po7_uv2`, `oz_uv2`, `po8_uv2`, `alpha_uv2`, `raw_radius_norm`, `live_radius_norm`, `zone`, `boost_active`, `pulse_remaining_s`, `cooldown_remaining_s`, `speed_mps`, `distance_m`, `elapsed_active_s`, `remaining_active_s`, `target_duration_s`, `boost_pulse_count`, `boost_intervals`, `in_zone_pct`, `signal_ok`, `pause_reason`, `hold_duration_s`, `hold_count`.

### 3.2 Group Comparison CSV & JSON Export (`experiment_store.py`)
* **`ExperimentStore.CSV_COLUMNS` (19 columns, UTF-8 atomic write via sibling temp file + `fsync` + `os.replace`, escaping leading `=`, `+`, `-`, `@`, `\t`, `\r` in `participant_id` with `'`):**
  `participant_id`, `is_paired`, `channel_mode`, `boost_mode`, `p_low_uv2`, `p_high_uv2`, `without_aid_distance_m`, `with_aid_distance_m`, `delta_distance_m`, `delta_distance_pct`, `without_aid_in_zone_pct`, `with_aid_in_zone_pct`, `without_aid_boost_pulses`, `with_aid_boost_pulses`, `without_aid_overshoot_pct`, `with_aid_overshoot_pct`, `without_aid_hold_s`, `with_aid_hold_s`, `warmup_count`.
* **`GroupComparisonStats.to_dict()` (14 keys, sample SD `ddof=1` for `n_paired >= 2`, `0.0` for `n_paired == 1`, `None` for `n_paired == 0`):** `n_participants`, `n_paired`, `n_improved` (`count(delta_distance_m > 0)`), `mean_without_aid_m`, `sd_without_aid_m`, `mean_with_aid_m`, `sd_with_aid_m`, `mean_delta_m`, `sd_delta_m`, `mean_delta_pct`, `mean_in_zone_without_pct`, `mean_in_zone_with_pct`, `mean_pulses_without`, `mean_pulses_with`.
* **`manifest["alpha_ring_runner"]` & `export_json` Payload (strict RFC-8259 `allow_nan=False`):**
  `plugin_id` (`"alpha_ring_runner"`), `schema_version` (`"1.2.0"`), `active_participant_id`, `channel_mode`, `boost_mode`, `group_comparison` (`GroupComparisonStats.to_dict()`), `participants` (`[ParticipantRecord.to_dict(), ...]`), plus `alpha_10hz_estimates` and `dropout_resets` on `.gteg` archive saves.

### 3.3 `.gteg` Event Log Contract (`events.json`) & Unload-Safe Enrichment
* When `.gteg` recording is active (including late plugin mounts when `recorder.recording` is already `True`), `AlphaRingRunnerWorkspace` records typed events merged into `events.json` via `enrich_gteg_manifest_key`:
  * `("RUNNER_CALIBRATION_START", "CALIBRATION")`, `("RUNNER_CALIBRATION_END", "CALIBRATION")`
  * `("TRIAL_START", "WARMUP" | "WITHOUT_AID" | "WITH_AID")`
  * `("BOOST_PULSE", "WARMUP" | "WITHOUT_AID" | "WITH_AID")`
  * `("BOOST_OVERSHOOT_CUTOFF", "WARMUP" | "WITHOUT_AID" | "WITH_AID")`
  * `("ARTIFACT_PAUSE", "WARMUP" | "WITHOUT_AID" | "WITH_AID")`, `("ARTIFACT_RESUME", "WARMUP" | "WITHOUT_AID" | "WITH_AID")`
  * `("TRIAL_ABORT", "WARMUP" | "WITHOUT_AID" | "WITH_AID")`, `("TRIAL_COMPLETE", "WARMUP" | "WITHOUT_AID" | "WITH_AID")`
* **Unload Safety:** If `AlphaRingRunnerPlugin` is unloaded either *before* `viewer.recording.finish()` (while `recorder.recording`/`pending` is `True`) **or** *after* `viewer.recording.finish()` (while `RecordControl.worker` `_SaveRecording` is already running in the background), `_make_runner_unmount_enricher` and `_unmount_enrich_runner` / `_last_enriched_worker_id` coordinate under `_enrich_lock` so `manifest["alpha_ring_runner"]` and `events.json` are enriched **exactly once** without data loss or duplicate events.
* **Host `.gteg` Replay Isolation:** When `buffer.is_replay` or `viewer.gteg_importer.is_active` is `True`, `AlphaRingRunnerWorkspace` switches to isolated `_replay_tracker`, `_replay_spectrogram`, and `_replay_engine` instances, displays `REPLAY (.gteg)` badges, disables live calibration/trial buttons, and leaves live `ExperimentStore` comparison records untouched.

---

## 4. Verification

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -W error::ResourceWarning -m unittest tests.test_alpha_ring_runner -v
```
