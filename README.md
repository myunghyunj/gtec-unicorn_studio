<p align="center">
  <img src="assets/logo.png" alt="gtec-Unicorn Studio logo" width="150" />
</p>

<h1 align="center">gtec-Unicorn Studio</h1>

<p align="center">
  Cross-platform 8-channel 250 Hz EEG studio, BDF+/EDF+/<code>.gteg</code> recorder &amp; replay tool, and Python plugin SDK for the g.tec Unicorn Hybrid Black — works with live Bluetooth hardware or built-in simulation.
</p>

<p align="center">
  <sub>Developed for Fall 2026 430.829 @SNU ECE</sub>
</p>

| 8-Channel 250 Hz Raw Traces (Dark) | Electrode Map & Motion Inspector (Light) |
| --- | --- |
| ![8-channel 250 Hz raw traces in dark mode](docs/previews/raw-traces-window-dark.png) | ![Electrode map and device inspector in light mode](docs/previews/liquid-glass-window.png) |

## Highlights

- **Live 250 Hz EEG & Spectrum:** Electrode map, 8-channel raw traces, posterior view (`PO7`/`Oz`/`PO8`), per-electrode FFT/STFT (**MATLAB Jet**, Parula, Intan, Viridis, or custom MATLAB RGB CSV), linear band power, and 3D head motion inspector.
- **Standard BDF+/EDF+ & Lossless `.gteg` Recording, Export & Replay:** Clicking **Record EEG** defaults to standard 24-bit **BDF+ (`.bdf`)** (+ `.export.json` sidecar) on standard EEG views (`Map`, `Traces`, `Posterior`) and lossless **`.gteg` v1.0** when a plugin workspace is active, with `.bdf`, `.edf`, and `.gteg` selectable in the Save dialog. Convert `.gteg` archives anytime via **`gteg-export`** or **File → Export…** (`⌘⇧E`), and import `.gteg`, `.bdf`, `.edf`, `.csv`, or custom-extension recordings for 250 Hz replay (`⌘O`).
- **In-Process Plugin SDK:** Built-in **Doodle Jump Neurofeedback** (`⌘3`) — featuring a flush bottom-right fluorescent **Target Alpha Bandpower** `8–12 Hz` ring (`Without Aid` masked vs. `With Aid` visible), a minimalist macOS-style inspector sidebar with unified top-bar `.gteg` recording status, unlimited chronological run logging, `2–25 Hz` STFT alpha pulse-train spectrogram, and synchronized `.gteg` / `.mp4` replay — plus zero-import discovery for single-file `.py` and `plugin.json` plugins sharing the single Bluetooth connection.
- **macOS & Windows Ready:** Built on **g.Pype v4.2.0** and `gtec-unicorn 2.0.0` (no separate device license code required) with built-in GitHub Releases update checks (**Help → Check for Updates…**).

## Quick start

Download the latest release from [GitHub Releases](https://github.com/myunghyunj/gtec-unicorn_studio/releases):
- **macOS (Apple Silicon, macOS 14+):** `gtec-unicorn-studio-<version>-macos-arm64.dmg` — open the DMG, drag **gtec-Unicorn-Studio.app** to `Applications`, eject the DMG, and open the app (first launch sets up Python dependencies in your user Library using `uv` or `Python 3.10–3.14` and requires an internet connection).
- **Windows (64-bit Windows 10/11):** `gtec-unicorn-studio-<version>-windows-x64-setup.exe` or portable `gtec-unicorn-studio-<version>-windows-x64.zip` — launch `gtec-Unicorn-Studio.exe` (first launch installs PyPI packages into `.venv` using `uv` or `Python 3.10–3.14`).

Or run from source (`Python 3.10–3.14`):

```sh
# macOS
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
./gtec-Unicorn-Studio.command --simulate
```

```powershell
# Windows (PowerShell)
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python view_eeg.py --simulate
```

Drop `--simulate` to connect to a powered-on Unicorn Hybrid Black headset (see [User Guide](docs/USER_GUIDE.md) for Bluetooth pairing, packaging, and CLI options).

## Documentation

| Guide | Contents |
| --- | --- |
| [User Guide & CLI Reference](docs/USER_GUIDE.md) | Controls, shortcuts, screenshot gallery, BDF+/EDF+/`.gteg` formats, `gteg-export`, packaging, CLI tools, and vendor docs |
| [Custom Plugins & Templates](docs/CUSTOM_PLUGINS.md) | Copy-paste templates for motor-cortex Mu/Beta sensors and 8-node contact calibrators |
| [Plugin Architecture](docs/PLUGIN_ARCHITECTURE.md) | `PluginHost`, `eeg_plugin_sdk`, `ctx.shared_state`, and `.gteg` enrichment internals |
| [Doodle Jump Plugin Spec](docs/DOODLE_PLUGIN_SPEC.md) | Neurofeedback DSP contract, flush bottom-right Target Alpha Bandpower ring (`Without Aid` / `With Aid` unlimited chronological runs), macOS-style side panel & unified top-bar recording, `8–12 Hz` pulse-train spectrogram, foldable columns, dry-cap guard, and `.gteg` / `.mp4` replay spec |
| [Contributing](docs/CONTRIBUTING.md) | Local development setup, offline test suite (`-W error::ResourceWarning`), and licensing rules |
| [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md) | MIT license scope, g.tec GNCL non-redistribution rules, and colormap attributions |

## Repository layout

```text
├── view_eeg.py              # Main entry point (adds src/ to sys.path)
├── gtec-Unicorn-Studio.{app,command,bat}  # Native macOS & Windows launchers
├── src/                     # Core studio UI, DSP, streaming, .gteg archive & hardware-check modules
├── plugins/                 # Built-in & drop-in plugins (doodle_jump/)
├── docs/                    # Guides, architecture specs & preview screenshots
├── packaging/               # macOS .dmg, Windows .exe / NSIS installer & icon builders
├── scripts/                 # First-launch setup & macOS .app signing helpers
├── fixtures/                # Synthetic .gteg test fixture
└── tests/                   # Offline headless unit & Qt integration test suite
```

## License

Studio, archive, DSP, plugin SDK, and launcher source code is released under the [MIT License](LICENSE). `gpype 4.2.0` and `gtec-unicorn 2.0.0` are installed directly from PyPI by the user under g.tec’s [Non-Commercial License (GNCL)](https://github.com/gtec-neurotechnology/gpype/blob/v4.2.0/LICENSE-GNCL.txt) and are never redistributed in releases. See [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md) for full attributions.
