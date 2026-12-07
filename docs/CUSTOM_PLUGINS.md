# Custom Plugins & Templates for gtec-Unicorn Studio

Because the g.tec Unicorn Hybrid Black allows **only one Bluetooth RFCOMM connection at a time**, custom BCI paradigms, electrode contact calibrators, and neurofeedback apps run **in-process** inside **gtec-Unicorn Studio** via `eeg_plugin_sdk.py`.

Drop a single `.py` file into `plugins/` (or open it via **Plugins → Load Plugin (.py)…** `⌘⇧P` / `Ctrl+Shift+P`), and it automatically gets:
- A top-bar segment button (`Map | Traces | Posterior | <YourLabel>`)
- A **Plugins** menu item & keyboard shortcut (`Ctrl+3 .. Ctrl+9`)
- Non-blocking `250.0 Hz` access to all **8 EEG channels** + **9 auxiliary channels**
- Automatic Light/Dark theme updates (`set_light(bool)`)
- Shared host plugin state (`ctx.shared_state`) and synchronized `.gteg` v1.0 recording manifest enrichment

![Custom 8-Electrode Contact Calibrator and Motor Cortex Mu/Beta Sensor running in-process](previews/plugin-motor-node-calibrator-dark.png)

---

## 1. Specification Template for Automated Code Generation

If you use an AI coding assistant, provide the specification below alongside your experiment requirements:

```text
Write a single-file Python plugin (`plugins/<my_plugin>.py`) for gtec-Unicorn Studio (g.tec Unicorn Hybrid Black) using `PySide6` and `eeg_plugin_sdk`.

Hardware & Stream Contract (250.0 Hz):
- `eeg_f32`: read-only float32 ndarray of shape `(N, 8)` in µV.
  Channel indices (`UNICORN_CHANNEL_NAMES`):
  0="Fz", 1="C3", 2="Cz", 3="C4", 4="Pz", 5="PO7", 6="Oz", 7="PO8"
- `telemetry_f32`: read-only float32 ndarray of shape `(N, 9)`:
  0:3 = accelerometer (g), 3:6 = gyroscope (°/s), 6 = battery (%),
  7 = uint32 sample counter, 8 = hardware validation flag (1.0 = valid).

Required Plugin Structure:
1. Define `PLUGIN_MANIFEST = {"id": "...", "name": "...", "segment_label": "...", "order": 40}`.
2. Subclass `BaseViewerPlugin` from `eeg_plugin_sdk`:
   - `create_widget(self, ctx: PluginContext) -> QWidget`: return the page widget (implement `set_light(self, light: bool)` using `from eeg_materials import material_tokens`). `ctx` provides `channel_names`, `sample_rate_hz`, and `shared_state`.
   - `on_mount(self, ctx: PluginContext) -> None`: call `self.raw_sub = self.subscribe_raw_stream()`, `self.create_timer(50, self._tick)`, and optionally `self.subscribe_recording_enricher(lambda p: enrich_gteg_manifest_key(p, "<key>", {...}))`.
3. Available SDK DSP helpers in `eeg_plugin_sdk`:
   - `MultiChannelBandTracker(channels=("C3", "Cz", "C4"), bands={"mu": (8.0, 13.0), "beta": (13.0, 30.0)})` -> `.push_frame(eeg, tel, arrived, rec_idx)` returns `list[BandEstimate]` with `.channel_powers[ch][band]` and `.band_means[band]`.
   - `evaluate_channel_quality(eeg_window, telemetry_window, sampling_rate=250.0, line_hz=60.0)` -> returns 8 `NodeQualityMetrics` (`channel_name`, `valid_fraction`, `dc_offset_uv`, `ac_rms_uv`, `ptp_uv`, `line_noise_ratio`, `railed`, `status` in `"good"|"warn"|"bad"`).
   - `band_power_uv2(samples_1d, sampling_rate=250.0, fmin_hz=8.0, fmax_hz=13.0)`.
4. Expose `def create_plugin(**_kwargs) -> BaseViewerPlugin:` at module level.
5. Never block the UI thread or use hardcoded hex colors for chrome (use `material_tokens(light)`).

Plugin goal: <DESCRIBE YOUR NODE CALIBRATOR / MOTOR CORTEX SENSOR / BCI PARADIGM HERE>
```

---

## 2. Example A: Motor Cortex (`C3` / `Cz` / `C4`) Mu & Beta Sensor

Save as `plugins/motor_cortex_monitor.py` and click **Plugins → Reload Plugin List**:

```python
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget
from eeg_materials import material_tokens
from eeg_plugin_sdk import BaseViewerPlugin, MultiChannelBandTracker, PluginContext
from eeg_typography import mono_font, ui_font

PLUGIN_MANIFEST = {
    "id": "motor_cortex_monitor",
    "name": "Motor Cortex Mu/Beta Sensor",
    "segment_label": "Motor",
    "order": 40,
}


class MotorCortexPlugin(BaseViewerPlugin):
    def create_widget(self, ctx: PluginContext) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        self.title = QLabel("Sensorimotor Strip (C3 · Cz · C4)")
        self.title.setFont(ui_font(15))
        self.readout = QLabel("Collecting 2.0 s motor-cortex window…")
        self.readout.setFont(mono_font(13))
        layout.addWidget(self.title)
        layout.addWidget(self.readout)
        layout.addStretch(1)
        self._page = page
        self.on_appearance_changed(ctx.light)
        return page

    def on_mount(self, ctx: PluginContext) -> None:
        self.tracker = MultiChannelBandTracker(
            channels=("C3", "Cz", "C4"),
            bands={"mu": (8.0, 13.0), "beta": (13.0, 30.0)},
            sampling_rate=float(ctx.sample_rate_hz),
        )
        self.raw_sub = self.subscribe_raw_stream(fs_hz=float(ctx.sample_rate_hz))
        self.create_timer(50, self._tick)

    def on_appearance_changed(self, light: bool) -> None:
        super().on_appearance_changed(light)
        t = material_tokens(light)
        self._page.setStyleSheet(f"background: {t['canvas']}; color: {t['label']};")

    def _tick(self) -> None:
        for eeg, tel, arrived, rec_idx in self.raw_sub.drain():
            for est in self.tracker.push_frame(eeg, tel, arrived, rec_idx):
                c3_mu = est.channel_powers["C3"]["mu"]
                c4_mu = est.channel_powers["C4"]["mu"]
                lat = (c4_mu - c3_mu) / max(1e-6, c4_mu + c3_mu)
                self.readout.setText(
                    f"C3 Mu: {c3_mu:6.2f} µV²   C4 Mu: {c4_mu:6.2f} µV²   "
                    f"Mean Beta: {est.band_means['beta']:6.2f} µV²   "
                    f"Lateralization: {lat:+.2f}"
                )


def create_plugin(**_kwargs) -> BaseViewerPlugin:
    return MotorCortexPlugin()
```

---

## 3. Example B: 8-Electrode Node Contact Calibrator

Uses `evaluate_channel_quality(raw_eeg, raw_tel, line_hz=60.0)` from `eeg_plugin_sdk` on a rolling 2-second buffer (`500` samples) to display live `GOOD` / `WARN` / `BAD` status, AC RMS (µV), peak-to-peak (µV), and 60 Hz line-noise ratio across `Fz, C3, Cz, C4, Pz, PO7, Oz, PO8` before starting an experiment:

```python
import numpy as np
from PySide6.QtWidgets import QGridLayout, QLabel, QWidget
from eeg_materials import material_tokens
from eeg_plugin_sdk import (
    UNICORN_CHANNEL_NAMES,
    BaseViewerPlugin,
    PluginContext,
    evaluate_channel_quality,
)
from eeg_typography import mono_font

PLUGIN_MANIFEST = {
    "id": "node_calibrator",
    "name": "8-Node Contact Calibrator",
    "segment_label": "Calibrate",
    "order": 35,
}


class NodeCalibratorPlugin(BaseViewerPlugin):
    def create_widget(self, ctx: PluginContext) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        self._labels = []
        for idx, name in enumerate(UNICORN_CHANNEL_NAMES):
            lbl = QLabel(f"{name}: waiting for 2.0 s window…")
            lbl.setFont(mono_font(12))
            grid.addWidget(lbl, idx // 4, idx % 4)
            self._labels.append(lbl)
        self._page = page
        self.on_appearance_changed(ctx.light)
        return page

    def on_mount(self, ctx: PluginContext) -> None:
        self._fs = float(ctx.sample_rate_hz)
        self._eeg = np.zeros((500, 8), dtype=np.float32)
        self._tel = np.ones((500, 9), dtype=np.float32)
        self._filled = 0
        self.raw_sub = self.subscribe_raw_stream(fs_hz=self._fs)
        self.create_timer(100, self._tick)

    def on_appearance_changed(self, light: bool) -> None:
        super().on_appearance_changed(light)
        t = material_tokens(light)
        self._page.setStyleSheet(f"background: {t['canvas']}; color: {t['label']};")

    def _tick(self) -> None:
        for eeg, tel, _arr, _rec in self.raw_sub.drain():
            n = min(500, eeg.shape[0])
            self._eeg = np.roll(self._eeg, -n, axis=0)
            self._tel = np.roll(self._tel, -n, axis=0)
            self._eeg[-n:] = eeg[-n:]
            self._tel[-n:] = tel[-n:]
            self._filled = min(500, self._filled + n)
        if self._filled >= 500:
            metrics = evaluate_channel_quality(
                self._eeg, self._tel, sampling_rate=self._fs, line_hz=60.0
            )
            bad = tuple(m.channel_name for m in metrics if m.status == "bad")
            if self.context is not None and self.context.shared_state is not None:
                self.context.shared_state["bad_channels"] = bad
            for m, lbl in zip(metrics, self._labels):
                lbl.setText(
                    f"{m.channel_name:<3} [{m.status.upper():<4}]  "
                    f"RMS {m.ac_rms_uv:5.1f} µV  60Hz {m.line_noise_ratio * 100.0:4.1f}%"
                )


def create_plugin(**_kwargs) -> BaseViewerPlugin:
    return NodeCalibratorPlugin()
```
