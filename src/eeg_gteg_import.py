"""Toolbar multi-format EEG session import controller (`.gteg`, `.bdf`, `.edf`, `.csv`) and 250 Hz replay driver."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QSignalBlocker, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QFileDialog, QMessageBox
from shiboken6 import isValid

from eeg_toolbar import ToolbarButton
from gteg_export import load_any_recording_session
from gteg_format import GtegReplaySource, GtegSession, read_gteg

_logger = logging.getLogger(__name__)

__all__ = ["GtegImportController", "IMPORT_RECORDING_FILTER"]

IMPORT_RECORDING_FILTER: str = (
    "EEG recordings (*.bdf *.BDF *.edf *.EDF *.gteg *.GTEG *.csv *.CSV);;"
    "BDF / BDF+ 24-bit EEG (*.bdf *.BDF);;"
    "EDF / EDF+ 16-bit EEG (*.edf *.EDF);;"
    "Unicorn Studio archive (*.gteg *.GTEG);;"
    "CSV EEG recording (*.csv *.CSV);;"
    "All files (*)"
)

CANONICAL_EEG_CHANNELS: tuple[str, ...] = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
CANONICAL_TELEMETRY_CHANNELS: tuple[str, ...] = (
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "battery_pct",
    "counter",
    "validation",
)

_EEG_CANONICAL_MAP: dict[str, str] = {name.lower(): name for name in CANONICAL_EEG_CHANNELS}
_TELEMETRY_ALIAS_MAP: dict[str, str] = {
    "accel_x": "accel_x",
    "accel_x_g": "accel_x",
    "acc_x": "accel_x",
    "acc_x_g": "accel_x",
    "accelerometer_x": "accel_x",
    "ax": "accel_x",
    "accel_y": "accel_y",
    "accel_y_g": "accel_y",
    "acc_y": "accel_y",
    "acc_y_g": "accel_y",
    "accelerometer_y": "accel_y",
    "ay": "accel_y",
    "accel_z": "accel_z",
    "accel_z_g": "accel_z",
    "acc_z": "accel_z",
    "acc_z_g": "accel_z",
    "accelerometer_z": "accel_z",
    "az": "accel_z",
    "gyro_x": "gyro_x",
    "gyro_x_dps": "gyro_x",
    "gyr_x": "gyro_x",
    "gyr_x_dps": "gyro_x",
    "gyroscope_x": "gyro_x",
    "gx": "gyro_x",
    "gyro_y": "gyro_y",
    "gyro_y_dps": "gyro_y",
    "gyr_y": "gyro_y",
    "gyr_y_dps": "gyro_y",
    "gyroscope_y": "gyro_y",
    "gy": "gyro_y",
    "gyro_z": "gyro_z",
    "gyro_z_dps": "gyro_z",
    "gyr_z": "gyro_z",
    "gyr_z_dps": "gyro_z",
    "gyroscope_z": "gyro_z",
    "gz": "gyro_z",
    "battery_pct": "battery_pct",
    "battery": "battery_pct",
    "battery_level": "battery_pct",
    "battery_percent": "battery_pct",
    "batt": "battery_pct",
    "batt_pct": "battery_pct",
    "counter": "counter",
    "sample_counter": "counter",
    "hw_counter": "counter",
    "hardware_counter": "counter",
    "cnt": "counter",
    "validation": "validation",
    "valid": "validation",
    "validation_indicator": "validation",
    "val": "validation",
    "quality": "validation",
}


def _extract_label_sequence(raw: Any, field_name: str) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise ValueError(f"Archive manifest '{field_name}' must be a sequence of channel names.")
    labels: list[str] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, str):
            text = entry.strip()
        elif isinstance(entry, Mapping):
            candidate = entry.get("name")
            if not isinstance(candidate, str) or not candidate.strip():
                candidate = entry.get("label")
            text = candidate.strip() if isinstance(candidate, str) else ""
        else:
            raise ValueError(
                f"Archive manifest '{field_name}[{idx}]' must be a channel name string."
            )
        if not text:
            raise ValueError(f"Archive manifest '{field_name}[{idx}]' must not be empty.")
        labels.append(text)
    return labels


def _normalize_eeg_label(label: str) -> str | None:
    token = label.strip().lower()
    if token in _EEG_CANONICAL_MAP:
        return _EEG_CANONICAL_MAP[token]
    for suffix in ("_uv", "_µv", "_μv"):
        if token.endswith(suffix):
            base = token[: -len(suffix)]
            if base in _EEG_CANONICAL_MAP:
                return _EEG_CANONICAL_MAP[base]
    return None


def _normalize_telemetry_label(label: str) -> str | None:
    token = label.strip().lower().replace("-", "_").replace(" ", "_")
    return _TELEMETRY_ALIAS_MAP.get(token)


def _canonical_token_tuple(labels: Sequence[str] | None) -> tuple[str, ...] | None:
    if labels is None:
        return None
    out: list[str] = []
    for label in labels:
        canon = _normalize_eeg_label(label) or _normalize_telemetry_label(label)
        if canon is None:
            return None
        out.append(canon)
    return tuple(out)


def _merge_explicit_sequences(
    candidates: Sequence[tuple[str, Any]],
    kind_label: str,
) -> list[str] | None:
    chosen: list[str] | None = None
    chosen_tokens: tuple[str, ...] | None = None
    for field_name, raw in candidates:
        if raw is None:
            continue
        seq = _extract_label_sequence(raw, field_name)
        tokens = _canonical_token_tuple(seq)
        if chosen is None:
            chosen = seq
            chosen_tokens = tokens
        else:
            if (
                chosen_tokens is None
                or tokens is None
                or chosen_tokens != tokens
            ):
                if [s.lower() for s in chosen] != [s.lower() for s in seq]:
                    raise ValueError(
                        f"Conflicting {kind_label} definitions in archive manifest ({field_name})."
                    )
    return chosen


def _resolve_channel_layout(session: GtegSession) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate manifest channel schema and return canonical (eeg_indices, telemetry_indices)."""
    raw_eeg = getattr(session, "raw_eeg", None)
    if raw_eeg is None or getattr(raw_eeg, "ndim", 0) != 2 or raw_eeg.shape[1] != 17:
        raise ValueError("Archive raw_eeg must have 17 columns (8 EEG + 9 telemetry).")

    manifest = session.manifest if isinstance(session.manifest, Mapping) else {}
    raw_schema = manifest.get("schema")
    schema = raw_schema if isinstance(raw_schema, Mapping) else {}

    std_channels = (
        _extract_label_sequence(manifest["channel_names"], "channel_names")
        if manifest.get("channel_names") is not None
        else None
    )
    std_montage = (
        _extract_label_sequence(manifest["montage_eeg"], "montage_eeg")
        if manifest.get("montage_eeg") is not None
        else None
    )

    explicit_channels = _merge_explicit_sequences(
        (
            ("channels", manifest.get("channels")),
            ("schema.channels", schema.get("channels")),
            ("schema.channel_names", schema.get("channel_names")),
        ),
        "channel layout",
    )
    explicit_eeg = _merge_explicit_sequences(
        (
            ("eeg_channels", manifest.get("eeg_channels")),
            ("schema.eeg_channels", schema.get("eeg_channels")),
            ("schema.montage_eeg", schema.get("montage_eeg")),
        ),
        "EEG channel",
    )
    explicit_tel = _merge_explicit_sequences(
        (
            ("telemetry_channels", manifest.get("telemetry_channels")),
            ("schema.telemetry_channels", schema.get("telemetry_channels")),
        ),
        "telemetry channel",
    )

    canonical_17 = (*CANONICAL_EEG_CHANNELS, *CANONICAL_TELEMETRY_CHANNELS)
    std_channels_tokens = _canonical_token_tuple(std_channels)
    std_montage_tokens = _canonical_token_tuple(std_montage)
    std_channels_default = std_channels is not None and std_channels_tokens == canonical_17
    std_montage_default = std_montage is not None and std_montage_tokens == CANONICAL_EEG_CHANNELS

    if explicit_channels is not None:
        if len(explicit_channels) != 17:
            raise ValueError(
                f"Archive manifest declares {len(explicit_channels)} channels; expected 17."
            )
        if std_channels is not None and not std_channels_default:
            if _canonical_token_tuple(explicit_channels) != std_channels_tokens:
                raise ValueError(
                    "Archive manifest 'channels' conflicts with 'channel_names'."
                )
        declared_17 = explicit_channels
        if explicit_eeg is not None:
            if len(explicit_eeg) != 8:
                raise ValueError(
                    f"Archive manifest declares {len(explicit_eeg)} EEG channels; expected 8."
                )
            exp_eeg_tokens = _canonical_token_tuple(explicit_eeg)
            decl_eeg_tokens = tuple(
                c for lbl in declared_17 if (c := _normalize_eeg_label(lbl)) is not None
            )
            if exp_eeg_tokens is None or decl_eeg_tokens != exp_eeg_tokens:
                raise ValueError(
                    "Archive manifest 'eeg_channels' conflicts with declared 'channels'."
                )
        if explicit_tel is not None:
            if len(explicit_tel) != 9:
                raise ValueError(
                    f"Archive manifest declares {len(explicit_tel)} telemetry channels; expected 9."
                )
            exp_tel_tokens = _canonical_token_tuple(explicit_tel)
            decl_tel_tokens = tuple(
                c for lbl in declared_17 if (c := _normalize_telemetry_label(lbl)) is not None
            )
            if exp_tel_tokens is None or decl_tel_tokens != exp_tel_tokens:
                raise ValueError(
                    "Archive manifest 'telemetry_channels' conflicts with declared 'channels'."
                )
    elif explicit_eeg is not None or explicit_tel is not None:
        if explicit_eeg is not None:
            if len(explicit_eeg) != 8:
                raise ValueError(
                    f"Archive manifest declares {len(explicit_eeg)} EEG channels; expected 8."
                )
            if std_montage is not None and not std_montage_default:
                if _canonical_token_tuple(explicit_eeg) != std_montage_tokens:
                    raise ValueError(
                        "Archive manifest 'eeg_channels' conflicts with 'montage_eeg'."
                    )
            eeg_8 = explicit_eeg
        elif std_montage is not None and not std_montage_default:
            eeg_8 = std_montage
        elif std_channels is not None and len(std_channels) == 17:
            eeg_8 = std_channels[:8]
        else:
            eeg_8 = list(CANONICAL_EEG_CHANNELS)

        if explicit_tel is not None:
            if len(explicit_tel) != 9:
                raise ValueError(
                    f"Archive manifest declares {len(explicit_tel)} telemetry channels; expected 9."
                )
            tel_9 = explicit_tel
        elif std_channels is not None and len(std_channels) == 17:
            tel_9 = std_channels[8:17]
        else:
            tel_9 = list(CANONICAL_TELEMETRY_CHANNELS)
        declared_17 = [*eeg_8, *tel_9]
    else:
        if std_channels is not None and len(std_channels) != 17:
            raise ValueError(
                f"Archive manifest declares {len(std_channels)} channel_names; expected 17."
            )
        if std_montage is not None and len(std_montage) != 8:
            raise ValueError(
                f"Archive manifest declares {len(std_montage)} montage_eeg channels; expected 8."
            )
        if (
            std_channels is not None
            and not std_channels_default
            and std_montage is not None
            and not std_montage_default
            and _canonical_token_tuple(std_channels[:8]) != std_montage_tokens
        ):
            raise ValueError(
                "Archive manifest 'channel_names' conflicts with 'montage_eeg'."
            )
        if std_channels is not None and not std_channels_default:
            declared_17 = std_channels
        elif std_montage is not None and not std_montage_default:
            base_tel = (
                std_channels[8:17]
                if std_channels is not None
                else list(CANONICAL_TELEMETRY_CHANNELS)
            )
            declared_17 = [*std_montage, *base_tel]
        elif std_channels is not None:
            declared_17 = std_channels
        else:
            declared_17 = list(canonical_17)

    eeg_pos: dict[str, int] = {}
    tel_pos: dict[str, int] = {}
    for col_idx, label in enumerate(declared_17):
        eeg_name = _normalize_eeg_label(label)
        if eeg_name is not None:
            if eeg_name in eeg_pos:
                raise ValueError(
                    f"Archive manifest contains duplicate EEG channel {eeg_name!r}."
                )
            eeg_pos[eeg_name] = col_idx
            continue
        tel_name = _normalize_telemetry_label(label)
        if tel_name is not None:
            if tel_name in tel_pos:
                raise ValueError(
                    f"Archive manifest contains duplicate telemetry channel {tel_name!r}."
                )
            tel_pos[tel_name] = col_idx
            continue
        raise ValueError(
            f"Archive manifest contains unsupported channel label {label!r} at column {col_idx}."
        )

    missing_eeg = [ch for ch in CANONICAL_EEG_CHANNELS if ch not in eeg_pos]
    if missing_eeg:
        raise ValueError(
            f"Archive manifest is missing required EEG channel(s): {', '.join(missing_eeg)}."
        )
    missing_tel = [ch for ch in CANONICAL_TELEMETRY_CHANNELS if ch not in tel_pos]
    if missing_tel:
        raise ValueError(
            f"Archive manifest is missing required telemetry channel(s): {', '.join(missing_tel)}."
        )

    eeg_indices = tuple(eeg_pos[ch] for ch in CANONICAL_EEG_CHANNELS)
    tel_indices = tuple(tel_pos[ch] for ch in CANONICAL_TELEMETRY_CHANNELS)
    return eeg_indices, tel_indices


class GtegImportController(QObject):
    """Manage toolbar `.gteg` archive selection, SHA-256 verification, and 250 Hz replay."""

    replayPositionChanged = Signal(int, float)
    replayPauseChanged = Signal(bool)
    replayLoopReset = Signal()

    def __init__(self, viewer: Any):
        super().__init__(viewer)
        self.viewer = viewer
        native_keys = QKeySequence.SequenceFormat.NativeText
        self.button = ToolbarButton(
            "arrow.down",
            "Import recording",
            shortcut_hint=QKeySequence("Ctrl+O").toString(native_keys),
            hover_bubble="Import recording",
        )
        self.button.setObjectName("importGtegButton")
        self.button.setAccessibleDescription(
            "Import and replay a recorded .gteg, .bdf, .edf, or .csv EEG session."
        )
        self.button.clicked.connect(self.activate)

        self._choosing_file = False
        self._stopping = False
        self._frame_size = 10
        self._source: GtegReplaySource | None = None
        self._session: GtegSession | None = None
        self._path: Path | None = None
        self._imported_format: str = ""
        self._eeg_col_indices: tuple[int, ...] = tuple(range(8))
        self._tel_col_indices: tuple[int, ...] = tuple(range(8, 17))
        self._position_sample: int = 0
        self._prev_raw_counter: int | None = None
        self._emitted_counter: int | None = None
        self._pending_wrap = False
        self._paused_at: float | None = None
        self._is_paused: bool = False
        self._transport_anchor_s: float | None = None
        self._delivered_since_anchor: int = 0

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_timer_tick)

    @property
    def timer(self) -> QTimer:
        return self._timer

    @property
    def current_path(self) -> Path | None:
        return self._path

    @property
    def imported_format(self) -> str:
        return self._imported_format

    @property
    def session(self) -> GtegSession | None:
        return self._session

    @property
    def replay_source(self) -> GtegReplaySource | None:
        return self._source

    @property
    def position_sample(self) -> int:
        return int(self._position_sample)

    @property
    def position_s(self) -> float:
        return self._replay_time_s(self._position_sample)

    @property
    def is_paused(self) -> bool:
        if not self.is_active:
            return False
        return bool(self._is_paused or (isValid(self.viewer) and self.viewer.freeze.isChecked()))

    @property
    def is_active(self) -> bool:
        return self._source is not None and bool(
            getattr(self.viewer.buffer, "is_replay", False)
            or getattr(self.viewer, "replay_mode", False)
        )

    def _is_recording_busy(self) -> bool:
        return bool(
            self.viewer.buffer.recorder.pending or self.viewer.recording.worker is not None
        )

    def _initial_directory(self) -> str:
        saved = self.viewer.preferences.value("import/lastDirectory", "", type=str)
        if isinstance(saved, str) and saved.strip():
            candidate = Path(saved).expanduser()
            if candidate.is_dir():
                return str(candidate)
        here = Path(__file__).resolve().parent
        project_dir = here.parent if here.name == "src" and (here.parent / "pyproject.toml").is_file() else here
        runs_dir = project_dir / "runs"
        try:
            if runs_dir.is_dir() and any(runs_dir.iterdir()):
                return str(runs_dir)
        except OSError:
            pass
        if project_dir.is_dir():
            return str(project_dir)
        docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        return docs or str(Path.home())

    def choose_file(self) -> Path | None:
        if self._choosing_file:
            return None
        self._choosing_file = True
        try:
            selected, _ = QFileDialog.getOpenFileName(
                self.viewer.window_handle,
                "Import EEG Recording",
                self._initial_directory(),
                IMPORT_RECORDING_FILTER,
            )
        finally:
            self._choosing_file = False
        return Path(selected) if selected else None

    def activate(self) -> bool:
        if self._choosing_file or self._is_recording_busy():
            return False
        path = self.choose_file()
        if path is None or self._is_recording_busy():
            return False
        return self.import_file(path)

    @staticmethod
    def _plugin_label(plugin: Any) -> str:
        name = getattr(plugin, "name", None) or getattr(plugin, "plugin_id", None)
        return str(name).strip() if name else type(plugin).__name__

    def _notify_plugin(self, plugin: Any, method_name: str, *args: Any) -> Exception | None:
        for target in (
            plugin,
            getattr(plugin, "workspace", None),
            getattr(plugin, "widget", None),
        ):
            fn = getattr(target, method_name, None) if target is not None else None
            if callable(fn):
                try:
                    fn(*args)
                except Exception as exc:
                    _logger.warning("Plugin %r.%s failed: %s", target, method_name, exc)
                    return exc
                break
        return None

    def _notify_plugins(self, method_name: str, *args: Any) -> None:
        host = getattr(self.viewer, "plugin_host", None)
        if host is None:
            return
        for plugin in tuple(getattr(host, "plugins", ())):
            self._notify_plugin(plugin, method_name, *args)

    def _plugin_supports_session_hook(self, plugin: Any) -> bool:
        for target in (plugin, getattr(plugin, "workspace", None), getattr(plugin, "widget", None)):
            if target is not None and callable(getattr(target, "load_replay_session", None)):
                return True
        return False

    def _load_replay_on_plugin(
        self,
        plugin: Any,
        path: Path,
        *,
        session: GtegSession | None = None,
        imported_format: str = "gteg",
    ) -> str | None:
        if session is not None and self._plugin_supports_session_hook(plugin):
            err = self._notify_plugin(plugin, "load_replay_session", session, path)
            if err is None:
                return None
        elif imported_format == "gteg" and path.suffix.lower() == ".gteg":
            err = self._notify_plugin(plugin, "load_replay_gteg", path)
            if err is None:
                return None
        else:
            # Non-.gteg standard recordings (.bdf/.edf/.csv) do not carry plugin game_state ZIP
            # members; return plugins cleanly to live-stream listener state without warning modals.
            prev_stopping = self._stopping
            self._stopping = True
            try:
                self._notify_plugin(plugin, "exit_replay_mode")
            finally:
                self._stopping = prev_stopping
            return None
        # Ensure the failing plugin exits any previous archive without stopping host replay.
        prev_stopping = self._stopping
        self._stopping = True
        try:
            self._notify_plugin(plugin, "exit_replay_mode")
        finally:
            self._stopping = prev_stopping
        return f"{self._plugin_label(plugin)}: {err}"

    def notify_plugin_replay(self, plugin: Any) -> None:
        """Sync a newly mounted plugin into the active replay session, if any."""
        if self.is_active and self._path is not None:
            failure = self._load_replay_on_plugin(
                plugin,
                self._path,
                session=self._session,
                imported_format=self._imported_format or "gteg",
            )
            if failure is not None:
                QMessageBox.warning(
                    self.viewer.window_handle,
                    "Plugin replay sync warning",
                    "A mounted plugin could not load the active .gteg archive "
                    f"and was returned to non-replay state:\n\n{failure}",
                )
            elif self._session is not None:
                self.replayPositionChanged.emit(
                    self._position_sample,
                    self._replay_time_s(self._position_sample),
                )
                if self.is_paused:
                    self.replayPauseChanged.emit(True)

    def _replay_time_s(self, sample_pos: int) -> float:
        if self._session is None or self._session.sample_rate_hz <= 0.0:
            return 0.0
        return float(sample_pos) / float(self._session.sample_rate_hz)

    def _reset_loop_counter_state(self) -> None:
        self._prev_raw_counter = None
        self._emitted_counter = None

    def _reset_counter_state(self) -> None:
        self._prev_raw_counter = None
        self._emitted_counter = None
        self._pending_wrap = False
        self._paused_at = None
        self._is_paused = False
        self._transport_anchor_s = None
        self._delivered_since_anchor = 0

    def _slice_canonical(self, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        assert self._session is not None
        raw_slice = self._session.raw_eeg[start:end]
        if self._eeg_col_indices == (0, 1, 2, 3, 4, 5, 6, 7):
            eeg_block = raw_slice[:, :8]
        else:
            eeg_block = raw_slice[:, self._eeg_col_indices]
        if self._tel_col_indices == (8, 9, 10, 11, 12, 13, 14, 15, 16):
            tel_block = raw_slice[:, 8:17]
        else:
            tel_block = raw_slice[:, self._tel_col_indices]
        return eeg_block, tel_block

    def _anchor_quantized_counter(self, sample_idx: int, raw_c: int) -> int:
        """Reconstruct a legacy float32-quantized (>= 2**24) counter without masking real rollbacks."""
        session = self._session
        counter_col = (
            session.raw_eeg[:, self._tel_col_indices[7]]
            if session is not None and sample_idx >= 0
            else None
        )
        if raw_c == 4294967296:
            run_len = 1
            if counter_col is not None and sample_idx < len(counter_col):
                limit = min(len(counter_col), sample_idx + 128)
                j = sample_idx + 1
                while j < limit and float(counter_col[j]) == 4294967296.0:
                    j += 1
                run_len = max(1, j - sample_idx)
            return (1 << 32) - run_len

        ulp = int(np.spacing(np.float32(raw_c)))
        if ulp <= 1 or counter_col is None or sample_idx >= len(counter_col):
            return raw_c
        limit = min(len(counter_col), sample_idx + ulp + 2)
        j = sample_idx + 1
        raw_f = float(raw_c)
        while j < limit and float(counter_col[j]) == raw_f:
            j += 1
        run_len = j - sample_idx
        if j < len(counter_col) and float(counter_col[j]) == float(raw_c + ulp):
            hi = raw_c + (ulp // 2)
            while hi > raw_c and float(np.float32(hi)) != raw_f:
                hi -= 1
            return max(raw_c - (ulp // 2), hi - run_len + 1)
        return raw_c

    def _prepare_replay_aux(
        self,
        aux_slice: Any,
        *,
        start_idx: int = 0,
    ) -> np.ndarray:
        """Preserve exact uint32 counters, gaps, and intra-recording rollbacks faithfully."""
        aux_out = np.array(aux_slice, dtype=np.float64, copy=True)
        counters_u32 = (
            getattr(self._session, "counters_u32", None)
            if self._session is not None
            else None
        )
        use_exact_u32 = (
            counters_u32 is not None
            and len(counters_u32) >= start_idx + len(aux_out)
            and start_idx >= 0
        )

        for i in range(len(aux_out)):
            c = float(aux_out[i, 7])
            val = float(aux_out[i, 8])
            if use_exact_u32:
                exact_c = int(counters_u32[start_idx + i])
                if c == 0.0 and val == 0.0 and exact_c == 0:
                    continue
                if not (math.isfinite(c) and c >= 0.0 and math.isfinite(val)):
                    self._prev_raw_counter = None
                    self._emitted_counter = None
                    continue
                aux_out[i, 7] = float(exact_c)
                self._prev_raw_counter = exact_c
                self._emitted_counter = exact_c
                continue

            if c == 0.0 and val == 0.0:
                continue
            if not (
                math.isfinite(c)
                and 0.0 <= c <= 4294967296.0
                and c == math.floor(c)
                and math.isfinite(val)
            ):
                self._prev_raw_counter = None
                self._emitted_counter = None
                continue
            raw_c = int(c)
            if raw_c < (1 << 24):
                # Float32 is bit-exact for all integers < 2**24: pass through untouched so
                # real gaps and real intra-recording counter rollbacks are never erased.
                self._prev_raw_counter = raw_c
                self._emitted_counter = raw_c
                aux_out[i, 7] = float(raw_c)
                continue

            # Legacy archive without counters.npy and counter >= 2**24: dequantize only
            # genuine float32 rounding plateaus where (prev + 1) rounds to raw_c.
            if self._emitted_counter is not None:
                cand = (self._emitted_counter + 1) & 0xFFFFFFFF
                if float(np.float32(cand)) == float(raw_c):
                    emitted = cand
                else:
                    emitted = self._anchor_quantized_counter(start_idx + i, raw_c)
            else:
                emitted = self._anchor_quantized_counter(start_idx + i, raw_c)
            self._prev_raw_counter = raw_c
            self._emitted_counter = emitted
            aux_out[i, 7] = float(emitted)
        return aux_out

    def _schedule_next_timer_interval(self, cur_now: float | None = None) -> None:
        # Keep PreciseTimer running steadily at 16 ms (~62.5 Hz) rather than
        # calling setInterval() every tick (which restarts native OS timers and causes stutter).
        if self._timer.interval() != 16:
            self._timer.setInterval(16)

    def on_display_freeze_changed(self, frozen: bool) -> None:
        """Pause or shift replay timestamps cleanly across user Pause/Resume."""
        if not self.is_active:
            self._paused_at = None
            self._is_paused = False
            return
        flag = bool(frozen)
        if flag:
            if self._paused_at is None:
                self._paused_at = monotonic()
            if not self._is_paused:
                self._is_paused = True
                self.replayPauseChanged.emit(True)
            return
        now = monotonic()
        if self._paused_at is not None:
            elapsed = max(0.0, now - self._paused_at)
            self._paused_at = None
            shift_fn = getattr(self.viewer.buffer, "shift_replay_timestamps", None)
            if callable(shift_fn):
                shift_fn(elapsed)
        self._transport_anchor_s = now
        self._delivered_since_anchor = 0
        self._schedule_next_timer_interval(now)
        if self._is_paused:
            self._is_paused = False
            self.replayPauseChanged.emit(False)

    def import_file(self, path: Path | str) -> bool:
        if self._is_recording_busy():
            return False
        dest = Path(path).expanduser()
        try:
            session, imported_fmt = load_any_recording_session(
                dest,
                default_sample_rate_hz=float(self.viewer.fs),
                target_sample_rate_hz=float(self.viewer.fs),
                verify_checksums=True,
            )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(
                self.viewer.window_handle,
                "Could not import recording",
                str(exc),
            )
            return False

        if session.sample_count <= 0:
            QMessageBox.warning(
                self.viewer.window_handle,
                "Could not import recording",
                f"“{dest.name}” contains 0 EEG samples.",
            )
            return False

        if (
            not math.isfinite(session.sample_rate_hz)
            or abs(session.sample_rate_hz - self.viewer.fs) > 1e-3
        ):
            QMessageBox.warning(
                self.viewer.window_handle,
                "Could not import recording",
                f"“{dest.name}” was recorded at {session.sample_rate_hz:g} Hz, "
                f"which does not match the viewer’s {self.viewer.fs:g} Hz sampling rate.",
            )
            return False

        try:
            eeg_cols, tel_cols = _resolve_channel_layout(session)
        except ValueError as exc:
            QMessageBox.warning(
                self.viewer.window_handle,
                "Could not import recording",
                f"“{dest.name}” has an invalid channel layout: {exc}",
            )
            return False

        resolved = dest.resolve()
        self.viewer.preferences.setValue("import/lastDirectory", str(resolved.parent))

        self._timer.stop()
        self._reset_counter_state()
        self.viewer.buffer.begin_replay()
        flush_fn = getattr(self.viewer.buffer, "flush_raw_listeners", None)
        if callable(flush_fn):
            flush_fn(timeout=2.0)

        seed_n = min(
            session.sample_count,
            max(10, round(max(self.viewer.seconds, self.viewer.epoch_seconds) * self.viewer.fs)),
        )
        source = GtegReplaySource(session, frame_size=self._frame_size, loop=True)
        source.seek_sample(seed_n)

        self._session = session
        self._path = resolved
        self._imported_format = imported_fmt
        self._source = source
        self._eeg_col_indices = eeg_cols
        self._tel_col_indices = tel_cols
        self._position_sample = seed_n
        self._pending_wrap = seed_n >= session.sample_count
        self._is_paused = False
        self._paused_at = None

        freeze_btn = getattr(self.viewer, "freeze", None)
        if (
            freeze_btn is not None
            and callable(getattr(freeze_btn, "isChecked", None))
            and freeze_btn.isChecked()
        ):
            with QSignalBlocker(freeze_btn):
                freeze_btn.setChecked(False)

        failures: list[str] = []
        host = getattr(self.viewer, "plugin_host", None)
        if host is not None:
            for plugin in tuple(getattr(host, "plugins", ())):
                msg = self._load_replay_on_plugin(
                    plugin,
                    resolved,
                    session=session,
                    imported_format=imported_fmt,
                )
                if msg is not None:
                    failures.append(msg)

        seed_eeg, seed_raw_tel = self._slice_canonical(0, seed_n)
        seed_aux = self._prepare_replay_aux(seed_raw_tel, start_idx=0)
        self.viewer.buffer.step_replay(seed_eeg, seed_aux)

        now = monotonic()
        self._transport_anchor_s = now
        self._delivered_since_anchor = 0
        self._schedule_next_timer_interval(now)
        self._timer.start()

        detail = f"{dest.name} · {session.duration_s:.1f} s"
        self.viewer.set_replay_mode(True, detail=detail)
        self.replayPauseChanged.emit(False)
        self.replayPositionChanged.emit(
            self._position_sample,
            self._replay_time_s(self._position_sample),
        )
        if failures:
            QMessageBox.warning(
                self.viewer.window_handle,
                "Plugin replay sync warning",
                "Some mounted plugins could not load the imported .gteg archive "
                "and were returned to non-replay state:\n\n" + "\n".join(failures),
            )
        return True

    def seek_to_sample(self, sample_pos: int, *, emit_signal: bool = True) -> int:
        """Scrub the active `.gteg` replay stream to `sample_pos` and refresh `DisplaySink`."""
        if not self.is_active or self._session is None or self._source is None:
            return 0
        n = self._session.sample_count
        pos = max(0, min(n, int(sample_pos)))
        reset_fn = getattr(self.viewer.buffer, "reset_replay_continuity", None)
        if callable(reset_fn):
            reset_fn()
        self._reset_loop_counter_state()
        if pos > 0:
            buf_max_s = float(getattr(self.viewer.buffer, "max_seconds", self.viewer.seconds) or self.viewer.seconds)
            win_n = max(
                10,
                round(max(self.viewer.seconds, self.viewer.epoch_seconds, buf_max_s) * self.viewer.fs),
            )
            w_start = max(0, pos - win_n)
            eeg_blk, raw_tel = self._slice_canonical(w_start, pos)
            aux_blk = self._prepare_replay_aux(raw_tel, start_idx=w_start)
            self.viewer.buffer.step_replay(eeg_blk, aux_blk)
        self._position_sample = pos
        self._source.seek_sample(pos)
        self._pending_wrap = pos >= n
        self._transport_anchor_s = monotonic()
        self._delivered_since_anchor = 0
        if isValid(self.viewer):
            if hasattr(self.viewer, "_analysis_times"):
                self.viewer._analysis_times.clear()
            if hasattr(self.viewer, "_analysis_revisions"):
                self.viewer._analysis_revisions.clear()
            if hasattr(self.viewer, "_display_revision"):
                self.viewer._display_revision = None
            if hasattr(self.viewer, "_quality_checked_at"):
                self.viewer._quality_checked_at = -math.inf
            freeze_btn = getattr(self.viewer, "freeze", None)
            is_frozen = bool(
                (freeze_btn is not None and callable(getattr(freeze_btn, "isChecked", None)) and freeze_btn.isChecked())
                or getattr(self.viewer, "_frozen_snapshot", None) is not None
            )
            if is_frozen and hasattr(self.viewer, "_frozen_snapshot"):
                max_raw_s = max(self.viewer.seconds, float(getattr(self.viewer.buffer, "max_seconds", 1.0)), 1.0)
                max_spec_s = max(
                    self.viewer.epoch_seconds,
                    float(getattr(self.viewer.buffer, "max_seconds", 30.0)) * 2.1,
                    60.0,
                )
                timed_all = getattr(self.viewer.buffer, "timed_all_signal_snapshot", None)
                if callable(timed_all):
                    self.viewer._frozen_snapshot = timed_all(max_raw_s, analysis_seconds=max_spec_s)
                else:
                    timed_one = getattr(self.viewer.buffer, "timed_signal_snapshot", None)
                    if callable(timed_one):
                        f_raw, f_spec, f_aux, f_age, f_last = timed_one(
                            max_raw_s, analysis_seconds=max_spec_s
                        )
                        self.viewer._frozen_snapshot = (
                            f_raw,
                            {getattr(self.viewer, "notch", "60"): f_spec},
                            f_aux,
                            f_age,
                            f_last,
                        )
            refresh_fn = getattr(self.viewer, "refresh", None)
            if callable(refresh_fn):
                try:
                    refresh_fn(force=True)
                except TypeError:
                    refresh_fn()
        if emit_signal:
            self.replayPositionChanged.emit(
                self._position_sample,
                self._replay_time_s(self._position_sample),
            )
        return pos

    def _deliver_samples(self, count: int) -> int:
        if self._session is None or self._source is None or count <= 0:
            return 0
        n = self._session.sample_count
        if n <= 0:
            return 0
        if self._pending_wrap or self._position_sample >= n:
            reset_fn = getattr(self.viewer.buffer, "reset_replay_continuity", None)
            if callable(reset_fn):
                reset_fn()
            self._reset_loop_counter_state()
            self._position_sample = 0
            self._source.seek_sample(0)
            self._pending_wrap = False
            self.replayLoopReset.emit()
        start = self._position_sample
        take = min(int(count), n - start)
        if take <= 0:
            return 0
        end = start + take
        eeg_block, raw_tel = self._slice_canonical(start, end)
        aux_block = self._prepare_replay_aux(raw_tel, start_idx=start)
        self._position_sample = end
        self._source.seek_sample(end)
        self._delivered_since_anchor += take
        if end >= n:
            self._pending_wrap = True
        self.viewer.buffer.step_replay(eeg_block, aux_block)
        self.replayPositionChanged.emit(
            self._position_sample,
            self._replay_time_s(self._position_sample),
        )
        return take

    def _advance_by_clock(self, cur_now: float, *, allow_manual_fallback: bool) -> int:
        if not isValid(self.viewer) or self._source is None or self._session is None:
            self._timer.stop()
            return 0
        if self.viewer.freeze.isChecked():
            if self._paused_at is None:
                self._paused_at = cur_now
            if not self._is_paused:
                self._is_paused = True
                self.replayPauseChanged.emit(True)
            return 0
        if self._paused_at is not None or self._is_paused:
            self._paused_at = None
            self._is_paused = False
            self._transport_anchor_s = cur_now
            self._delivered_since_anchor = 0
            self.replayPauseChanged.emit(False)
        if self._transport_anchor_s is None:
            self._transport_anchor_s = cur_now
            self._delivered_since_anchor = 0
        fs = self._session.sample_rate_hz
        elapsed = max(0.0, cur_now - self._transport_anchor_s)
        due = int(math.floor(elapsed * fs + 1e-9)) - self._delivered_since_anchor
        if due <= 0:
            if not allow_manual_fallback:
                self._schedule_next_timer_interval(cur_now)
                return 0
            # Direct test invocation without advancing monotonic(): advance one nominal frame.
            self._transport_anchor_s = cur_now
            self._delivered_since_anchor = 0
            delivered = self._deliver_samples(self._frame_size)
            self._delivered_since_anchor = 0
            self._schedule_next_timer_interval(cur_now)
            return delivered
        max_catchup = max(self._frame_size, int(round(max(10.0, self.viewer.seconds) * fs)))
        rebase_after = False
        if due > max_catchup:
            due = max_catchup
            rebase_after = True
        remaining = due
        delivered = 0
        while remaining > 0:
            step = self._deliver_samples(remaining)
            if step <= 0:
                break
            delivered += step
            remaining -= step
            if not self._pending_wrap:
                break
        if rebase_after:
            self._transport_anchor_s = cur_now
            self._delivered_since_anchor = 0
        self._schedule_next_timer_interval(cur_now)
        return delivered

    def _on_timer_tick(self) -> None:
        self._advance_by_clock(monotonic(), allow_manual_fallback=False)

    def _on_replay_tick(self, *, now: float | None = None) -> None:
        if now is not None:
            self._advance_by_clock(float(now), allow_manual_fallback=False)
        else:
            from_timer = self.sender() is self._timer
            self._advance_by_clock(monotonic(), allow_manual_fallback=not from_timer)

    def stop_replay(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        try:
            self._timer.stop()
            self._timer.setInterval(16)
            self._source = None
            self._session = None
            self._path = None
            self._imported_format = ""
            self._eeg_col_indices = tuple(range(8))
            self._tel_col_indices = tuple(range(8, 17))
            self._position_sample = 0
            self._reset_counter_state()
            end_fn = getattr(self.viewer.buffer, "end_replay", None)
            if callable(end_fn):
                end_fn()
            self._notify_plugins("exit_replay_mode")
            if isValid(self.viewer):
                self.viewer.set_replay_mode(False)
                conn_err = str(getattr(self.viewer, "connection_error", "") or "")
                host = getattr(self.viewer, "plugin_host", None)
                if conn_err and host is not None:
                    host.notify_connection_error(conn_err)
        finally:
            self._stopping = False

    def shutdown(self) -> None:
        self._timer.stop()
        self._timer.setInterval(16)
        was_active = self._source is not None or bool(getattr(self.viewer.buffer, "is_replay", False))
        self._source = None
        self._session = None
        self._path = None
        self._imported_format = ""
        self._eeg_col_indices = tuple(range(8))
        self._tel_col_indices = tuple(range(8, 17))
        self._position_sample = 0
        self._reset_counter_state()
        if was_active:
            end_fn = getattr(self.viewer.buffer, "end_replay", None)
            if callable(end_fn):
                end_fn()
        if isValid(self.button):
            self.button.hide_hover_bubble()
