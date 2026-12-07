# Contributing to gtec-Unicorn Studio

Contributions, bug fixes, and community plugins (motor-cortex ERD/ERS, P300/SSVEP paradigms, electrode contact calibrators, cognitive workload monitors) are welcome!

## 1. Local Setup (macOS 14+ Apple Silicon)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
./scripts/build_macos_app.sh
```

No physical headset is required for development — pass `--simulate` to stream synthetic 250 Hz EEG + 3D IMU motion:

```sh
./gtec-Unicorn-Studio.command --simulate
```

## 2. Writing a Custom Plugin

- Read [PLUGIN_ARCHITECTURE.md](PLUGIN_ARCHITECTURE.md) for the full `PluginHost` and `eeg_plugin_sdk` reference.
- Read [CUSTOM_PLUGINS.md](CUSTOM_PLUGINS.md) for working templates for a **Motor Cortex (`C3`/`Cz`/`C4`) Mu/Beta Sensor** and an **8-Electrode Node Contact Calibrator**.
- Keep top-level plugin discovery free of side effects (`PLUGIN_MANIFEST` dict or `plugin.json`) so startup catalog scanning stays instant.
- Use `material_tokens(light)` from `eeg_materials.py` for UI chrome so your plugin supports both Light and Dark macOS themes automatically.

## 3. Running the Offline CI Test Suite

All tests run headlessly (`QT_QPA_PLATFORM=offscreen`) with `ResourceWarning` promoted to hard errors and must pass before opening a pull request:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -t . -v
```

## 4. Licensing Rules

- Never commit vendor SDK files from `gpype` or `gtec-unicorn` (covered by g.tec's GNCL) or personal EEG `.gteg` recordings into the repository.
