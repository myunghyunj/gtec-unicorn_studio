<p align="center">
  <img src="assets/logo.png" alt="Unicorn EEG Monitor logo" width="150" />
</p>

<h1 align="center">Unicorn EEG Monitor</h1>

<p align="center">
  Cross-platform 8-channel 250 Hz EEG monitor, lossless <code>.gteg</code> recorder/replay tool, and Python plugin SDK for the g.tec Unicorn Hybrid Black — works with live Bluetooth hardware or built-in simulation.
</p>

<p align="center">
  <sub>Developed for Fall 2026 430.829 @SNU ECE</sub>
</p>

| 8-Channel 250 Hz Raw Traces (Dark) | Electrode Map & Motion Inspector (Light) |
| --- | --- |
| ![8-channel 250 Hz raw traces in dark mode](docs/previews/raw-traces-window-dark.png) | ![Electrode map and device inspector in light mode](docs/previews/liquid-glass-window.png) |

## Highlights

- **Live 250 Hz EEG & Spectrum:** Electrode map, 8-channel raw traces, posterior view (`PO7`/`Oz`/`PO8`), per-electrode FFT/STFT (**MATLAB Jet**, Parula, Intan, Viridis, or custom MATLAB RGB CSV), linear band power, and 3D head motion inspector.
- **Lossless `.gteg` v1.0 Archive & Replay:** Unfiltered 17-channel `float32` EEG + telemetry, `float64` timestamps, exact `uint32` counters, and SHA-256 verification — replay at 250 Hz across all views and plugins (`⌘O`).
- **In-Process Plugin SDK:** Built-in **Doodle Jump Neurofeedback** (`⌘3`) and **Alpha Calm Trainer** (`⌘4`), plus zero-import discovery for single-file `.py` and `plugin.json` plugins sharing the single Bluetooth connection.
- **macOS & Windows Ready:** Built on **g.Pype v4.2.0** and `gtec-unicorn 2.0.0` (no separate device license code required) with built-in GitHub Releases update checks (**Help → Check for Updates…**).

## Quick start

Download the latest release from [GitHub Releases](https://github.com/myunghyunj/gtec_unicorn-viewer/releases):
- **macOS (Apple Silicon, macOS 14+)**. Open the DMG, drag **Unicorn-Viewer.app** to Applications, eject the DMG, and open the app. The first launch installs Python dependencies and needs an internet connection.
- **Windows (64-bit Windows 10/11):** `unicorn-viewer-<version>-windows-x64-setup.exe` or portable `.zip` — launch `Unicorn-Viewer.exe` (first launch installs PyPI packages into `.venv`).

Or run from source (`Python 3.10–3.14`):

```sh
# macOS
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
./Unicorn-Viewer.command --simulate
```

```powershell
# Windows (PowerShell)
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python view_eeg.py --simulate
```

Drop `--simulate` to connect to a powered-on Unicorn Hybrid Black headset (see [User Guide](docs/USER_GUIDE.md) for Bluetooth pairing, packaging, and CLI options).

## Doodle Guided Demo

Open **Plugins → Doodle Jump Neurofeedback** and select **Guided Demo**. Record an eyes-open calibration, watch three character OFF/ON pairs, practice jumping in place, then steer through the full game. Both play stages use the same personal alpha baseline. The original game is available as **Free Play**.

See the [operator guide](docs/GUIDED_DEMO.md) for controls, recording and interpretation.

## Documentation

| Guide | Contents |
| --- | --- |
| [User Guide & CLI Reference](docs/USER_GUIDE.md) | Controls, shortcuts, screenshot gallery, `.gteg` v1.0 format, packaging, CLI tools, and vendor docs |
| [Custom Plugins & Templates](docs/CUSTOM_PLUGINS.md) | Copy-paste templates for motor-cortex Mu/Beta sensors and 8-node contact calibrators |
| [Plugin Architecture](docs/PLUGIN_ARCHITECTURE.md) | `PluginHost`, `eeg_plugin_sdk`, `ctx.shared_state`, and `.gteg` enrichment internals |
| [Doodle Jump Plugin Spec](docs/DOODLE_PLUGIN_SPEC.md) | Neurofeedback DSP contract, calibration, dry-cap guard, and offscreen MP4 replay spec |
| [Contributing](docs/CONTRIBUTING.md) | Local development setup, offline test suite (`-W error::ResourceWarning`), and licensing rules |
| [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md) | MIT license scope, g.tec GNCL non-redistribution rules, and colormap attributions |

## Repository layout

```text
├── view_eeg.py              # Main entry point (adds src/ to sys.path)
├── Unicorn-Viewer.{app,command,bat}  # Native macOS & Windows launchers
├── src/                     # Core viewer UI, DSP, streaming, .gteg archive & hardware-check modules
├── plugins/                 # Built-in & drop-in plugins (doodle_jump/, alpha_bar_trainer.py)
├── docs/                    # Guides, architecture specs & preview screenshots
├── packaging/               # macOS .dmg, Windows .exe / NSIS installer & icon builders
├── scripts/                 # First-launch setup & macOS .app signing helpers
├── fixtures/                # Synthetic .gteg test fixture
└── tests/                   # Offline headless unit & Qt integration test suite
```

## License

Monitor, archive, DSP, plugin SDK, and launcher source code is released under the [MIT License](LICENSE). `gpype 4.2.0` and `gtec-unicorn 2.0.0` are installed directly from PyPI by the user under g.tec’s [Non-Commercial License (GNCL)](https://github.com/gtec-neurotechnology/gpype/blob/v4.2.0/LICENSE-GNCL.txt) and are never redistributed in releases. See [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md) for full attributions.
