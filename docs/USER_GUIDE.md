# gtec-Unicorn Studio — User Guide & CLI Reference

Detailed controls, screenshots, recording format specifications, plugin starter templates, and CLI usage for **gtec-Unicorn Studio**.

---

## 1. Views, Controls & Shortcuts

*(Screenshots show macOS Dark and Light modes; Windows uses the same Qt layout with native `Segoe UI`.)*

- **Views & plugins:** Switch between **Map**, **Traces**, **Posterior** (`PO7`, `Oz`, `PO8`), and mounted plugins (**Doodle** `⌘3`, or custom `.py` / `plugin.json` packages via **Plugins**). Inside **Doodle Jump Neurofeedback**, calibrate a 20 s personal baseline, press **`Without Aid`** (bottom-right **Target Alpha Bandpower** ring masked as `Feedback Masked`) or **`With Aid`** (flush bottom-right fluorescent **Target Alpha Bandpower** ring visible with `BELOW TARGET` / `IN TARGET` / `ABOVE TARGET` / `SIGNAL HOLD` states) as many times as needed to record unlimited chronological runs per participant alongside the live **`8–12 Hz` Alpha Pulse-Train Spectrogram**, use the unified top-bar **Record EEG** button (mirrored live in the sidebar `nfRecStatusPill` status readout) to capture `.gteg` archives, and click **`Replay`** or **`Video`** to replay `.bdf`/`.edf`/`.gteg`/`.csv` EEG + spectrogram + gameplay or render an `.mp4` video. Click **`Panels ▸` / `◂ Panels`** in the top game HUD (or use the **Plugins** submenu) to fold or restore both right-hand columns (the macOS-style plugin inspector sidebar and the host inspector) for distraction-free gameplay. Hover over any top-bar icon button for its action bubble and shortcut.
- **Electrode inspection:** Click any electrode for its raw trace, **FFT**, **STFT** (**MATLAB · Jet (Spectrum)** default, Parula, Intan, Viridis, or imported MATLAB RGB CSV via **View → Import MATLAB color map…**), and linear **Band power** meters (**Unicorn Suite** or **g.Pype** presets). Missing scans stay visible as gaps.
- **Stream & telemetry:** Top-bar status shows **Online**, **Offline**, **Disconnected** (+ **Reconnect**), **Replay** (+ **Exit Replay**), or **Simulation**. Device inspector tracks **Missing EEG**, 3D head motion, automatic/manual trace gain, and the latest valid battery reading (held up to 10 s across brief telemetry gaps).
- **Release updates:** Open **Help → Check for Updates…** or click **Check for Updates…** inside **Viewer Settings** (`⌘,`) to check GitHub Releases for macOS Apple Silicon `.dmg` or Windows x64 `-setup.exe` updates.

| Control | Action |
| --- | --- |
| Record / stop | **Record EEG** defaults to 24-bit **BDF+ (`.bdf` + `.export.json`)** on standard EEG views (`Map`, `Traces`, `Posterior`) and lossless **`.gteg`** when a plugin workspace is active (`.bdf`, `.edf`, and `.gteg` are all selectable in the Save dialog). Quit waits for saves to finish. |
| Down arrow (`↓`) | **Import recording** (`⌘O` / **File → Import Recording…**) replays `.bdf`/`.BDF`, `.edf`/`.EDF`, `.gteg`, `.csv`, or custom-extension EEG recordings at 250 Hz across views and mounted plugins (including Doodle Jump). |
| File → Export… | **Export…** (`⌘⇧E`) converts any `.gteg` archive one-way to 24-bit **BDF+** or 16-bit **EDF+** (`all` channels or `eeg`-only) plus a `<stem>.export.json` sidecar without modifying the `.gteg` archive. |
| Pause / play | **Pause / Resume display** (`Space`) freezes the current snapshot across views and electrode windows while acquisition continues. |
| Gear | **Viewer settings** (`⌘,`) configures trace span, FFT epoch, appearance, and 50/60 Hz analysis notch (raw traces remain unfiltered). |
| Split circle / sun / moon | **Appearance** cycles System, Light, and Dark (saved automatically). |
| Eye | **Show / Hide inspector** (`⌘I`) toggles the docked device, motion, and gain panel. |

---

## 2. Interface & Plugin Gallery

| Electrode STFT, Band Power & Analysis Settings (Dark) | Electrode STFT & Band Power (Light) |
| --- | --- |
| ![Oz spectrogram, band power and analysis settings in dark mode](previews/liquid-glass-inspector-dark.png) | ![Oz spectrogram, band power and analysis settings in light mode](previews/liquid-glass-inspector.png) |

| Electrode Map (Dark) | Viewer Settings (Dark & Light) |
| --- | --- |
| ![Electrode map in dark mode](previews/liquid-glass-window-dark.png) | ![Viewer settings in dark mode](previews/viewer-settings-dark.png)<br>![Viewer settings in light mode](previews/viewer-settings-light.png) |

| Doodle Jump Neurofeedback (`⌘3`) | Custom 8-Node Calibrator & Motor Sensor (`eeg_plugin_sdk`) |
| --- | --- |
| ![Doodle Jump Neurofeedback plugin](previews/plugin-doodle-jump-dark.png) | ![Custom 8-node calibrator and motor cortex sensor plugin](previews/plugin-motor-node-calibrator-dark.png) |

---

## 3. Recording Formats, BDF+/EDF+ Export & Trade-Offs

- **Context-aware default recording:**
  - **Standard EEG views (`Map`, `Traces`, `Posterior`):** **Record EEG** defaults to standard 24-bit **BDF+ (`.bdf`)** accompanied by `<stem>.export.json`, ready to open directly in MNE-Python, EEGLAB, and EDFbrowser.
  - **Active plugin workspaces (e.g. Doodle Jump or custom SDK plugins):** **Record EEG** defaults to lossless **`.gteg` v1.0** so plugin state (`game_state.jsonl`, `alpha_10hz.npy`, `manifest["game"]`) is preserved verbatim.
  - You can override the format (`.bdf`, `.edf`, or `.gteg`) in the Save dialog at any time, and **Import recording** (`⌘O`) replays `.gteg`, `.bdf`, `.edf`, `.csv`, or renamed-extension files at 250 Hz.
- **Lossless `.gteg` v1.0 (`src/gteg_format.py`):** Source-of-truth ZIP archive storing unfiltered 17-channel `float32` EEG + telemetry, `float64` monotonic arrival timestamps, exact `uint32` hardware counters, structured events, optional 10 Hz alpha estimates, ~20 Hz plugin state snapshots, and per-member SHA-256 digests.
- **BDF+ vs. EDF+ trade-off (`src/gteg_export.py`, `gteg-export`, and `File → Export…`):**

  | Property | BDF+ (`.bdf`, primary) | EDF+ (`.edf`, compatibility) |
  | --- | --- | --- |
  | Integer width | 24-bit signed (`[-8388607, 8388607]`) | 16-bit signed (`[-32768, 32767]`) |
  | EEG physical range | Full ADS1299 DC input (`±750,000 uV`, `~0.0894 uV/step`) | Per-channel mean DC offset removed, `[-3276.8, 3276.7] uV` (`0.1 uV/step`) |
  | Fidelity | Matches native 24-bit Unicorn ADC within `±0.5` LSB; zero clipping | Explicitly lossy; large electrode drift/artifacts beyond `±3276.8 uV` clip and are counted & reported |
  | Reader support | MNE-Python, EEGLAB, EDFbrowser | Near-universal |

- **Timing, gaps, and partial records:** Export writes continuous 1-second (250-sample) `BDF+C` / `EDF+C` records with anonymous `X X X X` patient headers by default, sub-second start offsets in the first timekeeping TAL, round-to-nearest integer quantization, filled slots + `gap` TAL annotations where hardware counters jump, `dropout` TAL annotations where `validation != 1`, mapped plugin/protocol event TALs (`Without Aid`, `With Aid`, EO/EC cues), and padded final records marked with an `end_of_data` TAL annotation so no samples are lost.
- **What is not preserved in `.bdf` / `.edf` (and stored in `<stem>.export.json` instead):**
  - Raw `uint32` hardware sample counters (exceed 16/24-bit integer width; first/last counter, min/max, and every counter gap are recorded in `<stem>.export.json`).
  - Per-frame host `float64` monotonic arrival timestamps (`timestamps.npy`), plugin `game_state.jsonl` frames, and `alpha_10hz.npy` feature tables (remain in `.gteg`).
  - Source `.gteg` SHA-256 digest, exporter version, per-channel physical/digital scaling, removed DC offsets (EDF+), and exact clipped-sample counts (recorded in `<stem>.export.json`).
- **CSV logging:** Pass `--record session.csv` (`--raw` for unfiltered output, `--notch 50|60|off`) to stream to a unique non-clobbering CSV file alongside live display.

---

## 4. Platform Setup, Live Headset & Local Packaging

### macOS (Apple Silicon, macOS 14+, Python 3.10–3.14)

- **Release `.dmg`:** Drag **gtec-Unicorn-Studio.app** from the disk image to `Applications`, eject the disk image, and open the app. First launch requires an internet connection and either `uv` or a supported Python installation (Python 3.12 recommended); subsequent launches reuse the environment under `~/Library/Application Support/gtec-Unicorn Studio` (setup logs are written to `~/Library/Application Support/gtec-Unicorn Studio/setup.log`). Because releases are ad-hoc signed, use **right-click → Open** or run `xattr -dr com.apple.quarantine /Applications/gtec-Unicorn-Studio.app` if Gatekeeper prompts.
- **Live headset:** Turn on the headset, close other apps using it, open gtec-Unicorn Studio, and grant Bluetooth permission when prompted. To select a specific unit, run `open -a /Applications/gtec-Unicorn-Studio.app --args --serial UN-XXXX.XX.XX` (or `./gtec-Unicorn-Studio.command --serial UN-XXXX.XX.XX` from source).
- **Local `.app` & `.dmg` build:** Run `./scripts/build_macos_app.sh` (`open gtec-Unicorn-Studio.app`) or package a GNCL-compliant `.dmg` with `./packaging/build_macos_dmg.sh`. If `codesign` reports Finder xattrs inside a synced Desktop folder, build from an unsynced folder ([Apple QA1940](https://developer.apple.com/library/archive/qa/qa1940/_index.html)).

### Windows (64-bit Windows 10/11, Python 3.10–3.14)

- **Release installer / portable ZIP:** Run `gtec-unicorn-studio-<version>-windows-x64-setup.exe` (per-user installer, no admin prompt) or extract the portable `.zip` and launch `gtec-Unicorn-Studio.exe`. First launch runs `scripts\setup_windows.ps1` to install PyPI packages into `.venv` without redistributing g.tec GNCL binaries.
- **Live headset:** Pair in **Windows Settings → Bluetooth & devices**, close Unicorn Suite, and launch `gtec-Unicorn-Studio.exe` or `gtec-Unicorn-Studio.bat`.
- **Local Windows build:** From an MSVC x64 Developer Prompt, run `.venv\Scripts\python packaging\build_windows.py`.

---

## 5. CLI Tools & Offline Workflows

```sh
# Launch directly into Doodle Jump Neurofeedback (simulation mode)
./gtec-Unicorn-Studio.command --simulate --open-plugin doodle_jump

# Load an external custom plugin folder alongside Doodle Jump
./gtec-Unicorn-Studio.command --simulate --plugin-dir /path/to/custom_plugins --plugin doodle_jump

# Inspect, export, or import .gteg archives
.venv/bin/python src/gteg_format.py inspect fixtures/sample_replay_check.gteg

# Export .gteg recordings one-way to 24-bit BDF+ (default) or 16-bit EDF+ (+ .export.json sidecar)
gteg-export recording.gteg --format bdf
gteg-export recording.gteg --format edf
gteg-export recording.gteg --format bdf --channels eeg

# Render an offscreen 1280x720 H.264 Doodle Jump replay MP4 & summary JSON (requires ffmpeg/ffprobe)
.venv/bin/python src/nf_doodle_replay.py --gteg session.gteg --out-mp4 replay.mp4 --summary-json summary.json

# Run the 60-second EO/EC hardware check and offline posterior QC analysis
.venv/bin/python src/unicorn_hardware_check.py --serial UN-XXXX.XX.XX
.venv/bin/python src/analyze_unicorn_check.py --gteg session.gteg
```

---

## 6. Quick Plugin Starter

`PluginHost` (`src/eeg_plugin_host.py` + `src/eeg_plugin_catalog.py`) lazily discovers search roots in order — `1) <workspace>/plugins/`, `2) --plugin-dir`, `3) UNICORN_PLUGIN_DIRS`, and `4)` (only when `UNICORN_PLUGIN_DIRS` is unset) existing user Documents plugin folders `~/Documents/gtec-Unicorn Studio/plugins/` and legacy `~/Documents/Unicorn EEG Monitor/plugins/` — plus legacy root `<workspace>/*_plugin.py` at startup without importing plugin code until opened.

1. **Single-file plugin (`plugins/my_alpha_plugin.py`):**

   ```python
   from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget
   from eeg_plugin_sdk import BaseViewerPlugin, PluginContext, PosteriorAlphaTracker

   PLUGIN_MANIFEST = {
       "id": "my_alpha_plugin",
       "name": "My Alpha Monitor",
       "segment_label": "MyAlpha",
       "order": 50,
   }

   class MyAlphaPlugin(BaseViewerPlugin):
       def create_widget(self, ctx: PluginContext) -> QWidget:
           self.tracker = PosteriorAlphaTracker(sampling_rate=ctx.sample_rate_hz)
           panel = QWidget()
           layout = QVBoxLayout(panel)
           self.readout = QLabel(f"Channels: {', '.join(ctx.channel_names)}")
           layout.addWidget(self.readout)
           return panel

       def on_mount(self, ctx: PluginContext) -> None:
           self.raw_sub = self.subscribe_raw_stream(frame_size=10)
           self.create_timer(50, self._tick)

       def _tick(self) -> None:
           for eeg, tel, arrived, rec_idx in self.raw_sub.drain():
               for est in self.tracker.push_frame(eeg, tel, arrived, recorded_sample_index=rec_idx):
                   self.readout.setText(f"Oz alpha: {est.oz_uv2:.1f} µV²")
                   ctx = self.context
                   if ctx is not None and ctx.shared_state is not None:
                       ctx.shared_state["latest_oz_alpha_uv2"] = est.oz_uv2

   def create_plugin():
       return MyAlphaPlugin()
   ```

2. **Multi-file package (`plugins/<my_pkg>/plugin.json`):**

   ```json
   {
     "id": "my_pkg",
     "name": "My Package Plugin",
     "segment_label": "MyPkg",
     "entrypoint": "plugin:create_plugin",
     "order": 60
   }
   ```

3. **Load & test:** Click **Plugins → Reload Plugin List** (or **Load Plugin (.py)…** via `⌘⇧P` / `Ctrl+Shift+P`), or launch with `--simulate --open-plugin my_alpha_plugin`.

For full motor-cortex and 8-node contact calibrator templates, see [Custom Plugins & Templates](CUSTOM_PLUGINS.md) and [Plugin Architecture](PLUGIN_ARCHITECTURE.md).

---

## 7. Tests & References

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -t . -v
```

- **Cap setup & vendor docs:** [Unicorn setup video](https://www.youtube.com/watch?v=UVVUJTwvGnw) · [Official Unicorn GitHub](https://github.com/unicorn-bi) · [g.Pype v4.2.0 release](https://github.com/gtec-neurotechnology/gpype/releases/tag/v4.2.0) · [g.Pype changelog](https://gpype.gtec.at/content/8_appendix/index.html) · [Supported devices](https://gpype.gtec.at/content/1_basic_concepts/supported_devices.html) · [FAQ](https://gpype.gtec.at/content/5_faq/index.html) · [Unicorn Suite bands](https://github.com/unicorn-bi/Unicorn-Bandpower-Hybrid-Black#main-page) · [g.Pype bands](https://gpype.gtec.at/_modules/gpype/backend/transform/band_power.html) · [PyPI `gpype 4.2.0`](https://pypi.org/project/gpype/4.2.0/) · [PyPI `gtec-unicorn 2.0.0`](https://pypi.org/project/gtec-unicorn/2.0.0/)
- **Attributions:** OpenCV Parula LUT ([colormap.cpp](https://github.com/opencv/opencv/blob/3.4.0/modules/imgproc/src/colormap.cpp)) · macOS typography & theme conventions inspired by [nd2wsi-viewer](https://github.com/myunghyunj/nd2wsi-viewer/blob/v2.6.13/nd2wsi/static/style.css#L13-L16).
