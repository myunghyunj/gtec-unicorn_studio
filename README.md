<p align="center">
  <img src="assets/logo.png" alt="Unicorn EEG Monitor logo" width="160" />
</p>

<h1 align="center">Unicorn EEG Monitor</h1>

<p align="center">
  Real-time 8-channel 250 Hz EEG monitor, lossless <code>.gteg</code> recorder/replay tool, and Python plugin SDK for the g.tec Unicorn Hybrid Black — works with live hardware or built-in simulation.
</p>

<p align="center">
  <sub>Originally developed for <strong>430.829 Brain-Computer Interface</strong> (Fall 2026) · Electrical and Computer Engineering, Seoul National University (SNU)</sub>
</p>

| 8-Channel 250 Hz Raw Traces (Dark) | Electrode Map & Motion Inspector (Light) |
| --- | --- |
| ![8-channel 250 Hz raw traces in dark mode](previews/raw-traces-window-dark.png) | ![Electrode map and device inspector in light mode](previews/liquid-glass-window.png) |

## Quick start

Built on g.tec’s **g.Pype v4.2.0** (Nov 11, 2026) and `gtec-unicorn 2.0.0`, which open the Hybrid Black from Python on macOS ARM64, Windows x64, and Linux x86_64 with no separate device license code. First time fitting the cap? See g.tec’s [setup video](https://www.youtube.com/watch?v=UVVUJTwvGnw) · [Official Unicorn GitHub](https://github.com/unicorn-bi) · [g.Pype v4.2.0 release](https://github.com/gtec-neurotechnology/gpype/releases/tag/v4.2.0).

### macOS (Apple Silicon, macOS 14+, Python 3.10–3.14)

Download `unicorn-viewer-<version>-macos-arm64.dmg` from GitHub Releases, drag the entire **Unicorn Viewer** folder to writable storage (such as `Applications` or a local folder) before running `scripts/setup_macos.command` on first launch (macOS ad-hoc signing: use **right-click → Open** or `xattr -dr com.apple.quarantine "/path/to/Unicorn Viewer"`), or run from source:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
./Unicorn-Viewer.command --simulate
```

- **Live headset:** Turn on the headset, close other apps using it, allow Bluetooth access, and run `./Unicorn-Viewer.command` (use `--serial` if multiple units are nearby).
- **Finder app & `.dmg`:** Build `./scripts/build_macos_app.sh` (`open Unicorn-Viewer.app`) or package a GNCL-compliant `.dmg` with `./packaging/build_macos_dmg.sh`. If `codesign` flags Finder xattrs in a synced Desktop folder, build in an unsynced folder ([Apple QA1940](https://developer.apple.com/library/archive/qa/qa1940/_index.html)).

### Windows (64-bit Windows 10/11, Python 3.10–3.14)

Download `unicorn-viewer-<version>-windows-x64-setup.exe` (per-user installer, no admin prompt) or the portable `.zip` from GitHub Releases and launch `Unicorn-Viewer.exe`. First launch runs `scripts\setup_windows.ps1` to install PyPI packages into `.venv` without redistributing g.tec GNCL binaries. Or run from PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python view_eeg.py --simulate
```

- **Live headset:** Pair in **Windows Settings → Bluetooth & devices**, close Unicorn Suite, and launch `Unicorn-Viewer.exe` or `Unicorn-Viewer.bat`.
- **Local Windows build:** From an MSVC x64 Developer Prompt, run `.venv\Scripts\python packaging\build_windows.py`.

## Features & controls

*(Screenshots show macOS Dark and Light modes; Windows uses the same Qt layout with native `Segoe UI`.)*

- **Views & plugins:** Switch between **Map**, **Traces**, **Posterior** (`PO7`, `Oz`, `PO8`), and mounted plugins (**Doodle** `⌘3`, **Calm** `⌘4`, or custom `.py` / `plugin.json` packages via **Plugins**). Hover over any button for its action bubble and shortcut.
- **Electrode inspection:** Click any electrode for its raw trace, **FFT**, **STFT** (Parula, Intan, Viridis, or imported MATLAB RGB CSV via **View → Import MATLAB color map…**), and linear **Band power** meters (**Unicorn Suite** or **g.Pype** presets). Missing scans stay visible as gaps.
- **Stream & telemetry:** Top-bar status shows **Online**, **Offline**, **Disconnected** (+ **Reconnect**), **Replay** (+ **Exit Replay**), or **Simulation**. Device inspector tracks **Missing EEG**, 3D head motion, automatic/manual trace gain, and the latest valid battery reading (held up to 10 s across brief telemetry gaps).
- **Lossless `.gteg` v1.0 & CSV:** `.gteg` (`gteg_format.py`) preserves the Hybrid Black’s DC-coupled 24-bit raw EEG **without compression loss or 16-bit EDF quantization**, storing unfiltered 17-channel `float32` scans, telemetry, timestamps, events, and SHA-256 digests in a lossless ZIP. *(24-bit BDF+ export is planned for clinical/research interoperability.)* Optional filtered/unfiltered CSV logging is available via `--record session.csv` (`--raw` for unfiltered).

| Control | Action |
| --- | --- |
| Record / stop | **Record EEG** saves unfiltered EEG + telemetry to `.gteg`. Quit waits for saves to finish. |
| Down arrow (`↓`) | **Import .gteg recording** (`⌘O`) verifies and replays a `.gteg` file at 250 Hz across all views and plugins. |
| Pause / play | **Pause / Resume display** (`Space`) freezes the current snapshot across views and electrode windows while acquisition continues. |
| Gear | **Viewer settings** (`⌘,`) configures trace span, FFT epoch, appearance, and 50/60 Hz analysis notch (raw traces remain unfiltered). |
| Split circle / sun / moon | **Appearance** cycles System, Light, and Dark (saved automatically). |
| Eye | **Show / Hide inspector** (`⌘I`) toggles the docked device, motion, and gain panel. |

| Electrode STFT, Band Power & Analysis Settings (Dark) | Electrode STFT & Band Power (Light) |
| --- | --- |
| ![Oz spectrogram, band power and analysis settings in dark mode](previews/liquid-glass-inspector-dark.png) | ![Oz spectrogram, band power and analysis settings in light mode](previews/liquid-glass-inspector.png) |

| Electrode Map (Dark) | Viewer Settings (Dark & Light) |
| --- | --- |
| ![Electrode map in dark mode](previews/liquid-glass-window-dark.png) | ![Viewer settings in dark mode](previews/viewer-settings-dark.png)<br>![Viewer settings in light mode](previews/viewer-settings-light.png) |

## Plugins & CLI

`PluginHost` (`eeg_plugin_host.py` + `eeg_plugin_catalog.py`) lazily discovers `plugins/`, `~/Documents/Unicorn EEG Monitor/plugins/`, `--plugin-dir`, `UNICORN_PLUGIN_DIRS`, and `*_plugin.py` at startup without importing plugin code until opened. Custom plugins subclass `BaseViewerPlugin` (`eeg_plugin_sdk.py`) with shared 250 Hz DSP utilities (`eeg_nf_dsp.py`), inter-plugin `ctx.shared_state`, and optional `.gteg` save enrichment.

```sh
./Unicorn-Viewer.command --simulate --open-plugin doodle_jump
./Unicorn-Viewer.command --simulate --plugin doodle_jump --open-plugin alpha_calm_trainer
.venv/bin/python nf_doodle_replay.py --gteg session.gteg
```

### How to make a plugin

1. **Single-file plugin (`plugins/my_alpha_plugin.py`):** Drop a `.py` file into `plugins/` (or `~/Documents/Unicorn EEG Monitor/plugins/`):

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
           self.tracker = PosteriorAlphaTracker(fs_hz=ctx.sample_rate_hz)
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

2. **Multi-file package (`plugins/<my_pkg>/plugin.json`):** Add a `plugin.json` manifest alongside `plugin.py` for multi-module plugins:

   ```json
   {
     "id": "my_pkg",
     "name": "My Package Plugin",
     "segment_label": "MyPkg",
     "entrypoint": "plugin:create_plugin",
     "order": 60
   }
   ```

3. **Load & test on macOS or Windows:** Click **Plugins → Reload Plugin List** (or **Load Plugin (.py)…** via `⌘⇧P` / `Ctrl+Shift+P`), or launch with `--simulate --open-plugin my_alpha_plugin` (macOS: `./Unicorn-Viewer.command`, Windows: `Unicorn-Viewer.exe` or `Unicorn-Viewer.bat`).

Docs: [Custom plugin templates](CUSTOM_PLUGINS.md) · [Plugin architecture](PLUGIN_ARCHITECTURE.md) · [Doodle Jump plugin spec](DOODLE_PLUGIN_SPEC.md) · [Contributing](CONTRIBUTING.md)

| Doodle Jump Neurofeedback (`⌘3`) | Custom 8-Node Calibrator & Motor Sensor (`eeg_plugin_sdk`) |
| --- | --- |
| ![Doodle Jump Neurofeedback plugin](previews/plugin-doodle-jump-dark.png) | ![Custom 8-node calibrator and motor cortex sensor plugin](previews/plugin-motor-node-calibrator-dark.png) |

| Alpha Calm Trainer — Dark (`⌘4`) | Alpha Calm Trainer — Light (`⌘4`) |
| --- | --- |
| ![Alpha Calm Trainer in dark mode](previews/plugin-alpha-calm-dark.png) | ![Alpha Calm Trainer in light mode](previews/plugin-alpha-calm-light.png) |

## Tests

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
```

Runs fully offline with synthetic data (`matplotlib` and `Pillow` come from `requirements.txt`; optional MP4 replay export via `nf_doodle_replay.py --out-mp4` uses `ffmpeg` and `ffprobe` on `PATH`).

## License & references

- **MIT License:** Monitor and launcher source code is licensed under [MIT](LICENSE) (see [Third-Party Notices](THIRD_PARTY_NOTICES.md)).
- **g.tec GNCL:** `g.Pype` and `gtec-unicorn` remain under g.tec’s [Non-Commercial License](https://github.com/gtec-neurotechnology/gpype/blob/v4.2.0/LICENSE-GNCL.txt) (private/academic use; not redistributed — installed from PyPI by the user).
- **Attributions:** OpenCV Parula LUT ([colormap.cpp](https://github.com/opencv/opencv/blob/3.4.0/modules/imgproc/src/colormap.cpp)) · macOS typography & theme conventions inspired by [nd2wsi-viewer](https://github.com/myunghyunj/nd2wsi-viewer/blob/v2.6.13/nd2wsi/static/style.css#L13-L16).
- **Vendor docs:** [g.Pype changelog](https://gpype.gtec.at/content/8_appendix/index.html) · [Supported devices](https://gpype.gtec.at/content/1_basic_concepts/supported_devices.html) · [FAQ](https://gpype.gtec.at/content/5_faq/index.html) · [Unicorn Suite bands](https://github.com/unicorn-bi/Unicorn-Bandpower-Hybrid-Black#main-page) · [g.Pype bands](https://gpype.gtec.at/_modules/gpype/backend/transform/band_power.html) · [PyPI `gpype 4.2.0`](https://pypi.org/project/gpype/4.2.0/) · [PyPI `gtec-unicorn 2.0.0`](https://pypi.org/project/gtec-unicorn/2.0.0/)
