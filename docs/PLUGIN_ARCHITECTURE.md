# Unicorn EEG Viewer — Extensible Plugin Architecture & Developer Guide

**Repository Root:** `./`  
**Core Modules:** `eeg_plugin_catalog.py` (Pure-Stdlib Catalog & Hot-Reload Loader), `eeg_plugin_host.py` (Qt Host Menu & Lifecycle), `eeg_plugin_sdk.py` (Lazy Plugin SDK & Subscriptions), `eeg_nf_dsp.py` & `eeg_channel_dsp.py` (Reusable Neurofeedback & Multi-Channel DSP), `plugins/` (Built-in & Drop-in Plugins)

---

## 1. Design Goals & Layered Architecture

The Unicorn Hybrid Black macOS EEG Viewer (`view_eeg.py` / `Unicorn-Viewer.app`) holds an exclusive RFCOMM Bluetooth connection to the headset (`UN-XXXX.XX.XX`, `250.0 Hz`, 17 channels). Rather than spawning separate acquisition processes that collide on Bluetooth and fracture timestamps, neurofeedback games, BCI paradigms, and custom signal inspectors mount **in-process** as modular plugins.

```mermaid
flowchart LR
    CAT["eeg_plugin_catalog.py (Pure Stdlib AST + plugin.json + Hot-Reload Loader)"] --> PH["PluginHost (eeg_plugin_host.py)"]
    CAT --> SDK["eeg_plugin_sdk.py (Lazy PEP-562 __getattr__)"]
    PH -->|"Lazy Open / CLI --open-plugin"| SDK
    DS["DisplaySink (Read-Only Copy + Atomic rec_idx)"] -->|"add_raw_listener"| SUB["RawStreamSubscription (>= 20 s Bounded Queue)"]
    DSP["eeg_nf_dsp.py (10 Hz Alpha + Dry-Cap Guard + Calibrator)"] --> SDK
    SUB -->|"Qt Timer drain()"| SDK
    RC["RecordControl (_SaveRecording Worker)"] -->|"register_post_save_enricher"| ENR["RecordingEnricherSubscription"]
    SDK --> ENR
    ENR -->|"enrich_gteg_manifest_key"| GTEG["session.gteg (v1.0 ZIP + SHA-256)"]
```

### Core Architectural Invariants
1. **Zero-Import Pure-Stdlib Startup Discovery (`eeg_plugin_catalog.py`):** Both `eeg_plugin_host.py` and `eeg_plugin_sdk.py` share `eeg_plugin_catalog` as their single source of truth (`normalize_plugin_id`, AST/`plugin.json` inspection, and `PluginModuleLoader` hot-reload; `eeg_plugin_host.PluginMetadata` aliases `eeg_plugin_catalog.PluginMetadata`, while `eeg_plugin_sdk.PluginMetadata` is a frozen subclass satisfying `isinstance(..., eeg_plugin_host.PluginMetadata)`). Importing `eeg_plugin_catalog` or `eeg_plugin_sdk` loads **zero** `PySide6`, `scipy`, or plugin modules until accessed.
2. **Two Drop-In Packaging Formats:** Add either a **single `.py` file** (`plugins/my_plugin.py`) or a **folder package** (`plugins/my_plugin/plugin.json` + submodules with relative imports), or load from any external directory via `--plugin-dir`, `UNICORN_PLUGIN_DIRS`, or the **Plugins** menu.
3. **Isolated Non-Blocking 250 Hz Acquisition Tap:** `RawRecorder.capture` returns an atomic `start_sample_index: int | None` under its lock, and `DisplaySink` passes read-only `float32` copies to each listener inside an exception guard. `RawStreamSubscription` enqueues frames into a `>= 20.0 s` bounded queue (drop-oldest on overflow) so macOS `IOBluetooth` callbacks never block or crash.
4. **Co-Existing Multi-Plugin Lifecycle & `.gteg` Enrichment:** Multiple plugins stay mounted simultaneously, switch via `#viewSegment` or `Ctrl+3..Ctrl+9`, expose `Plugins -> <Name> ▸` submenus, enrich independent `manifest[key]` sections on `_SaveRecording` (even if unloaded while a background save is already in flight), and unload cleanly (`Unload Active Plugin`) with zero leaked `QAction`s or timers.

---

## 2. Quickstart: Add a New Plugin in ~30 Lines

Drop a single `.py` file into `plugins/` (for example `plugins/alpha_meter.py`) and click **Plugins → Reload Plugin List** (or launch `view_eeg.py --simulate --open-plugin alpha_meter`):

```python
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget
from eeg_plugin_sdk import (
    BaseViewerPlugin, PluginContext, PosteriorAlphaTracker, enrich_gteg_manifest_key,
)

PLUGIN_MANIFEST = {
    "id": "alpha_meter",
    "name": "Posterior Alpha Meter",
    "segment_label": "Meter",
    "order": 30,
}

class PosteriorMeterPlugin(BaseViewerPlugin):
    def create_widget(self, ctx: PluginContext) -> QWidget:
        page = QWidget()
        self.readout = QLabel("Warming up 2.0 s window…", page)
        QVBoxLayout(page).addWidget(self.readout)
        return page

    def on_mount(self, ctx: PluginContext) -> None:
        self.tracker = PosteriorAlphaTracker()
        self.raw_sub = self.subscribe_raw_stream()
        self.subscribe_recording_enricher(
            lambda path: enrich_gteg_manifest_key(
                path, "alpha_meter", {"estimates": self.tracker.estimate_count}
            )
        )
        self.create_timer(50, self._tick)

    def _tick(self) -> None:
        for eeg, tel, arrived, rec_idx in self.raw_sub.drain():
            for est in self.tracker.push_frame(eeg, tel, arrived, rec_idx):
                self.readout.setText(f"Oz 8–12 Hz: {est.oz_uv2:.1f} µV²")

def create_plugin(**_kwargs) -> BaseViewerPlugin:
    return PosteriorMeterPlugin()
```

When mounted, `BaseViewerPlugin.mount(viewer, buffer)` invokes `viewer.register_plugin(self)`, through which `PluginHost` adds the page to `viewer.pages`, inserts the `"Meter"` `#viewSegment` button, builds the `Plugins -> Posterior Alpha Meter ▸` submenu, and assigns the next free shortcut (`Ctrl+5`). `BaseViewerPlugin` forwards Light/Dark updates (`widget.set_light(bool)`) and detaches all subscriptions and owned `QTimer`s on `unmount()`.

---

## 3. Folder Package Format (`plugins/<pkg>/plugin.json`)

When a plugin grows beyond ~300 lines (custom `QPainter` canvas, HUD widgets, state machines), organize it as a folder package under `plugins/<pkg>/` (or any external `--plugin-dir` directory):

```text
plugins/my_paradigm/
├── plugin.json          # Zero-import declarative manifest
├── __init__.py          # Optional package init (supported with or without __init__.py)
├── widgets.py           # Submodule imported via `from .widgets import ...`
└── plugin.py            # Exposes `create_plugin(**kwargs)`
```

### `plugin.json` Schema
```json
{
  "id": "my_paradigm",
  "name": "My Neurofeedback Paradigm",
  "menu_title": "Open My Neurofeedback Paradigm",
  "segment_label": "Paradigm",
  "shortcut": "Ctrl+5",
  "order": 30,
  "version": "1.0.0",
  "description": "Custom 250 Hz neurofeedback protocol.",
  "entrypoint": "plugin:create_plugin"
}
```
* **`id`** *(string, normalized via `normalize_plugin_id` to lowercase `snake_case`, collapsing non-alphanumeric runs to `_`)*: Canonical deduplication key across all search roots. Defaults to folder or `.py` file stem (legacy `nf_doodle_plugin.py` maps to `"doodle_jump"`).
* **`name`** *(string)*: Full human-readable plugin title shown in menus, tooltips, and header status.
* **`menu_title`** *(string, default `"Open <name>"`)*: Top-level launcher label in the **Plugins** menu.
* **`segment_label`** *(string, default `short_name[:14]` or first word of `name[:14]`)*: Compact checkable button label in the top `#viewSegment` bar (`Map | Traces | Posterior | <segment_label>`).
* **`shortcut`** *(string, optional)*: Desired shortcut (e.g. `"Ctrl+5"`). If empty or already claimed by the window/earlier plugin, `discover_plugin_catalog` auto-assigns the next conflict-free key from `Ctrl+3 .. Ctrl+9`.
* **`order`** *(int, default `100`)*: Menu and shortcut sort priority (`(order, name.lower(), id)`). Built-in `doodle_jump` uses `10`, `alpha_calm_trainer` uses `20`, and `alpha_ring_runner` uses `50` (receiving `Ctrl+5` automatically from `AUTO_SHORTCUT_POOL` when no lower-order custom plugin claims it).
* **`entrypoint`** *(string, default `"plugin:create_plugin"` if `plugin.py` exists else `"__init__:create_plugin"`)*: `"<submodule>:<callable_or_class>"` for folder packages, or `"<callable_or_class>"` for `.py` files (`create_plugin`, `PLUGIN_ENTRY`, or any `*Plugin` class).

---

## 4. Discovery Order, `PluginHost` API & CLI Flags

### 4.1 Three-Pass Zero-Import Catalog Search (`eeg_plugin_catalog.discover_plugin_catalog`)
Search roots are deduplicated in order: `1) <workspace>/plugins/`, `2) --plugin-dir <DIR>` (repeatable), `3) UNICORN_PLUGIN_DIRS` (`os.pathsep`-separated environment variable). `discover_plugin_catalog` executes three passes, keeping the first valid entry per canonical `id`:
1. **Pass 1 — Package manifests across all roots:** Scans `<root>/<pkg>/plugin.json` (skipping `_`/`.*` subdirectories, plus direct `<root>/plugin.json` when a root points directly to a plugin folder), validating that the declared entrypoint `.py` module exists on disk.
2. **Pass 2 — Single-file modules across all roots:** Scans `<root>/<stem>.py` (skipping `__init__.py` and `_`/`.*`), extracting `PLUGIN_MANIFEST` or `*Plugin` class literals via `ast.parse`.
3. **Pass 3 — Legacy workspace root modules:** Scans `<workspace>/*_plugin.py` (`nf_doodle_plugin.py` shares `id="doodle_jump"` and deduplicates behind `plugins/doodle_jump/plugin.json`).

### 4.2 `Plugins` Menu, Dynamic Submenus & `PluginHost` Public Contract (`eeg_plugin_host.py`)
* **Catalog Launchers (top section):** Checkable `Open <Plugin>` actions (`Ctrl+3 .. Ctrl+9`), checked while mounted; clicking invokes `open_plugin(meta.id)` inside an exception guard that surfaces a `QMessageBox.warning` and restores `setChecked` on failure.
* **Mounted Plugin Submenus (`Plugins -> <Plugin Name> ▸`):** Created whenever a mounted plugin defines `plugin_menu_actions(window) -> list[QAction]` or `menu_actions()` (including all `BaseViewerPlugin` subclasses, which default to returning `[]`), containing `Activate <Plugin Name>`, optional custom actions (with recursive shortcut-collision protection), and `Unload <Plugin Name>`. Unloading explicitly `deleteLater()`s custom actions, `submenu.menuAction()`, and `submenu`.
* **Management Actions (bottom section):** `Load Plugin (.py)…` (`Ctrl+Shift+P`), `Load Plugin Folder…`, `Reload Plugin List`, and `Unload Active Plugin` (enabled for both docked plugin pages and companion popped-out plugin windows).
* **`PluginHost(viewer, *, args=None, plugin_dirs=())` Public API (`viewer.plugin_host`):**
  * Attributes & Properties: `menu: QMenu`, `available_plugins -> tuple[PluginMetadata, ...]`, `plugins -> tuple[Any, ...]`, `plugin_dirs -> tuple[Path, ...]`, `segment_buttons -> tuple[QPushButton, ...]`, `doodle_action`, `load_action`, `load_folder_action`, `reload_action`, `unload_active_action`.
  * Discovery & Loading (`PluginModuleLoader` recursive `(rel_path, st_mtime_ns, st_size)` cache invalidation & rollback): `discover_plugins()`, `add_plugin_dirs(dirs)`, `reload_catalog()`, `open_plugin(id_or_path, *, activate=True)`, `mount_plugin(id_or_path)`, `load_plugin_file(path, *, activate=True)`, `load_plugin_folder(path, *, activate=True)`, `prompt_and_load_plugin()`, `prompt_and_load_plugin_folder()`, `open_doodle_plugin()`.
  * Registration, Exception-Isolated Broadcasts & Unload: `register_plugin(plugin, *, widget_hint=None, source_path=None, metadata=None) -> QAction`, `unregister_plugin(plugin) -> bool`, `unload_plugin(plugin_or_id) -> bool`, `unload_active_plugin() -> bool`, `activate_plugin(plugin)`, `entry_for_widget(widget) -> _RegisteredPlugin | None`, `active_plugin_spec(*, reloadable_only=False) -> str | None`, `mounted_plugin_specs() -> tuple[str, ...]`, `sync_segment_buttons(current_widget: QWidget | None) -> _RegisteredPlugin | None`, `notify_appearance(light)`, `notify_connection_error(message)`, `unmount_all()`.
  * Convenience methods forwarded onto `ViewerWindow`: `viewer.open_plugin`, `viewer.unload_plugin`, `viewer.load_plugin_file`, `viewer.load_plugin_folder`, `viewer.reload_plugins`.

### 4.3 `view_eeg.py` CLI Flags
```sh
# Open a built-in plugin immediately at startup (simulation or live hardware)
.venv/bin/python view_eeg.py --simulate --open-plugin doodle_jump
.venv/bin/python view_eeg.py --simulate --open-plugin alpha_calm_trainer
.venv/bin/python view_eeg.py --simulate --open-plugin alpha_ring_runner

# Scan an external plugin directory, mount one plugin in the background, and open another
.venv/bin/python view_eeg.py --simulate \
    --plugin-dir /path/to/my_plugins \
    --plugin alpha_calm_trainer \
    --open-plugin my_custom_plugin
```
`view_eeg.py` validates `--plugin-dir`, `--plugin`, and `--open-plugin` specs **before** opening `gp.HybridBlack` Bluetooth hardware, and `_build_simulation_restart_argv` preserves `--notch`, `--raw`, `--window`, `--epoch`, `--amplitude`, `--frame-size`, `--all-sensors`, `--plugin-dir`, mounted `--plugin` specs, and the active/popped-out `--open-plugin` target across simulation fallback while stripping `--serial` and `--record`.

---

## 5. `eeg_plugin_sdk.py` & `eeg_nf_dsp.py` Reference

`eeg_plugin_sdk.py` is pure Python stdlib at import time (`0` `PySide6` or `scipy` imports on `import eeg_plugin_sdk`), re-exporting catalog primitives from `eeg_plugin_catalog` directly and resolving Qt lifecycle, stream/archive helpers, and `eeg_nf_dsp` DSP classes lazily via PEP-562 `__getattr__`:

| Symbol | Exact Signature & Contract |
| :--- | :--- |
| `PluginMetadata` | Frozen dataclass (`id`, `name`, `segment_label`, `menu_title`, `shortcut=""`, `order=100`, `version="1.0.0"`, `description=""`, `source_path=None`, `entrypoint="create_plugin"`). `eeg_plugin_host.PluginMetadata` aliases `eeg_plugin_catalog.PluginMetadata`; `eeg_plugin_sdk.PluginMetadata` is a frozen subclass of `eeg_plugin_catalog.PluginMetadata` (`isinstance(meta, eeg_plugin_host.PluginMetadata) == True`). |
| `normalize_plugin_id(raw)` | Normalizes `raw` to lowercase `snake_case` (`[^a-z0-9]+ -> "_"`), defaulting empty/non-string input to `"plugin"`. |
| `inspect_plugin_metadata(path)` | Zero-import inspector for `<dir>/plugin.json` (validating entrypoint `.py` existence), `<dir>/plugin.py`, `<dir>/__init__.py`, or `<file>.py`; `eeg_plugin_sdk.inspect_plugin_metadata` returns `PluginMetadata \| None` (`strict=False`), while `eeg_plugin_catalog` / `eeg_plugin_host` default to `strict=True` (raising on malformed JSON/AST/missing entrypoint). |
| `discover_plugin_catalog(...)` / `load_plugin_from_metadata(meta, *, base_dir=None, **kwargs)` / `load_plugin_module(meta_or_path, *, entrypoint="", base_dir=None)` / `instantiate_plugin_from_module(module, *, attr_hint="", metadata=None, kwargs=None)` / `clear_plugin_loader_cache()` | Scans plugin directories with zero imports (`AUTO_SHORTCUT_POOL = ("Ctrl+3", ..., "Ctrl+9")`) and imports/hot-reloads canonical `plugins.<name>` or external package/module specs (supporting relative imports with or without `__init__.py`), overwriting `BASE_PLUGIN_PLACEHOLDERS` (`dict[str, set[str]]`: `{"plugin_id": {"", "custom_plugin"}, "name": {"", "Custom Plugin"}, "segment_label": {"", "Plugin"}, "shortcut": {""}}`) on `BaseViewerPlugin`. |
| `PluginContext` / `PluginSharedStore` | `PluginContext` dataclass passed to `create_widget(ctx)` and `on_mount(ctx)` with `viewer`, `buffer`, `window`, `recording`, `light: bool`, `channel_names: tuple[str, ...]` (`8` Unicorn channels), `sample_rate_hz: float` (`250.0`), and `shared_state: PluginSharedStore` (thread-safe host-scoped dict-like store with `.get`, `.set`, `.update`, `.snapshot`, and `.subscribe(cb)`). |
| `ViewerPlugin` / `BaseViewerPlugin` | `@runtime_checkable Protocol` and base class (`mounted`, `widget`, `context`). Override `create_widget(ctx) -> QWidget` and optional `on_mount(ctx)`, `on_unmount()`, `on_appearance_changed(light)` (`set_light(light)` alias), `on_connection_failed(message)`, `plugin_menu_actions(window) -> list[QAction]`. Tracked helpers: `subscribe_raw_stream(*, frame_size=10, fs_hz=250.0, span_seconds=20.0, on_frame=None)`, `subscribe_recording_enricher(enricher=None, *, on_started=None, on_settled=None)`, `create_timer(interval_ms, callback, *, start=True)`. |
| `RawStreamSubscription` / `RawFrameItem` | `RawStreamSubscription(buffer=None, *, frame_size=10, fs_hz=250.0, span_seconds=20.0, on_frame=None)` attaches to `DisplaySink.add_raw_listener` (with `recorder.capture` / `step` fallbacks); exposes `attach(buffer)`, `drain(max_items=None) -> list[RawFrameItem]`, `clear()`, `detach()`, `attached`, `maxsize`, `received_frames`, `dropped_frames`. |
| `RecordingEnricherSubscription` | `RecordingEnricherSubscription(recording_ctrl=None, *, buffer=None, enricher=None, on_started=None, on_settled=None)` runs `enricher(saved_path: Path) -> Path \| None` on `_SaveRecording` before `settled` / `RecordingQuitGuard` (completing an already in-flight save even if `detach()` runs concurrently, and catching exceptions non-destructively; `RecordControl` also emits `recordingSealed(str)` on `recorder.seal()`). |
| `sync_host_inspector_fold` / `release_host_inspector_fold` | `sync_host_inspector_fold(viewer, page_widget, *, folded: bool)` and `release_host_inspector_fold(viewer, page_widget)` manage a shared host-scoped fold lease over `viewer.inspector_button`, reconciling folded/unfolded state across multi-plugin tab switches, pop-out windows, unmounts, and manual `Ctrl+I` user overrides. |
| `enrich_gteg_manifest_key(gteg_path, key, payload, *, events=None)` | Atomically merges `sanitize_for_json(payload)` under `manifest[key]` (raising `ValueError` on empty or reserved keys `{"format", "version", "sample_count", "optional_members", "sha256"}`), preserving `raw_eeg`, `timestamps`, 8/9-col or structured `alpha_10hz`, `game_state`, sibling plugin manifest keys, and SHA-256 digests. |
| Reusable DSP (`eeg_nf_dsp.py`) | `PosteriorAlphaTracker`, `AlphaEstimate` (including `recorded_window_contiguous: bool`), `MultiChannelBandTracker`, `BandEstimate`, `evaluate_channel_quality`, `NodeQualityMetrics`, `ArtifactAndTiltGuard`, `ArtifactStatus`, `BaselineCalibrator`, `CalibrationResult`, `alpha_power_uv2`, `band_power_uv2`, `resolve_channel_index`, `count_dropout_resets_from_raw`, `compute_max_raw_ptp_uv_from_raw`, `FS_HZ` (`250.0`), `WIN_SAMPLES` (`500`), `HOP_SAMPLES` (`25`), `UNICORN_CHANNEL_NAMES`, `UNICORN_CHANNEL_INDEX`, `MOTOR_CORTEX_INDICES`, `POSTERIOR_INDICES`, `POSTERIOR_LABELS` (`("PO7", "Oz", "PO8")`), `VALID_CHANNEL_MODES`, `VALID_GUARD_MODES`. |

### UI & Performance Best Practices
* **Typography, Focus & Theme Tokens:** Import `ui_font` / `mono_font` / `apply_viewer_font` from `eeg_typography` and `material_tokens(light)` / `material_palette(tokens)` from `eeg_materials`, include `:focus { border: 2px solid <accent>; }` on custom styled controls, and accept `ShortcutOverride` for unmodified `Key_Space` on focused buttons so `ViewerWindow.freeze_action` never steals button activation.
* **60 fps Canvas Rule:** Never place a live-backdrop `GlassSurface` (`set_backdrop(canvas)`) over an animated `60 fps` canvas (`widget.grab()` + Gaussian blur costs ~`160 ms` on the main thread). Keep `GlassSurface` on docked side/bottom chrome with empty backdrop, or use styled `QFrame`s.
* **Stream Stall & Replay Honesty:** Track valid frame timestamps to hold feedback cleanly if the stream stalls `> 2.0 s`, check `bool(getattr(self.viewer, "replay_mode", False))` to label archived playback clearly (`REPLAY (.gteg)`), and implement `exit_replay_mode()` to reset replay buffers and metrics before live resume.

---

## 6. Built-In Plugins & Verification

| Plugin ID | Source Location | Shortcut | Description |
| :--- | :--- | :--- | :--- |
| `doodle_jump` | `plugins/doodle_jump/` (`plugin.json`, `__init__.py`, `engine.py`, `session_tape.py`, `hud_widgets.py`, `canvas.py`, `archive_timeline.py`, `workspace.py`, `plugin.py`) + slim facades `nf_doodle_engine.py` & `nf_doodle_plugin.py` | `Ctrl+3` | 60 fps posterior 8–12 Hz alpha Doodle Jump game, click-to-fold side columns, dry-cap AC guard, 20 s dual-bucket calibration, pop-out window, synchronized `.gteg` `alpha_10hz` + `game_state` enrichment, and offscreen Qt MP4 replay (`nf_doodle_replay.py`). |
| `alpha_calm_trainer` | `plugins/alpha_bar_trainer.py` | `Ctrl+4` | Reference single-file SDK plugin: concentric alpha calm ring, 0.1 Hz (4 s inhale / 6 s exhale) breath pacer, `PO7`/`Oz`/`PO8` bars, 10 s quick baseline, stream-stall-safe calm streak timer, replay-exit state reset, and `manifest["alpha_calm_trainer"]` `.gteg` enrichment. |
| `alpha_ring_runner` | `plugins/alpha_ring_runner/` (`plugin.json`, `__init__.py`, `engine.py`, `spectrogram_buffer.py`, `experiment_store.py`, `canvas_widgets.py`, `workspace.py`, `plugin.py`) | `Ctrl+5` (auto at `order=50`) | Active concentric 8–12 Hz alpha target-ring modulation runner (`[R_IN, R_OUT]` sweet spot + overshoot cutoff), 20 s EO+EC dual-anchor calibration, paired 1-minute `Without Aid` vs. `With Aid` multi-participant comparison, `2–25 Hz` STFT `8–12 Hz` pulse-train spectrogram, click-to-fold side columns, CSV/JSON export, and `manifest["alpha_ring_runner"]` `.gteg` enrichment. |

### Built-In & Multi-Plugin Workspace Previews

![Doodle Jump Neurofeedback mounted alongside Alpha Calm Trainer in the top view switcher](previews/plugin-doodle-jump-dark.png)

| Alpha Calm Trainer (Dark Appearance) | Alpha Calm Trainer (Light Appearance) |
| --- | --- |
| ![Alpha Calm Trainer dark mode](previews/plugin-alpha-calm-dark.png) | ![Alpha Calm Trainer light mode](previews/plugin-alpha-calm-light.png) |

### Offline Test Suite (Zero Bluetooth Required)
```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -t . -v
```
