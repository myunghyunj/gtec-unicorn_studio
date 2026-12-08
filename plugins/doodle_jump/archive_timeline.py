"""Pre-indexed O(log N) `.gteg` session timeline seeker for Qt UI replay & MP4 rendering."""

from __future__ import annotations

import bisect
import copy
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Iterator, Optional
import weakref

import numpy as np

if __package__:
    from .hud_widgets import WORKSPACE_DIR
else:
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from hud_widgets import WORKSPACE_DIR  # type: ignore[no-redef]

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from eeg_channel_dsp import compute_ac_bandpass_ptp_uv
from eeg_nf_dsp import (
    CALIBRATION_DURATION_S,
    DEFAULT_BASELINE_UV2,
    MIN_AC_FILTER_SAMPLES,
    VALID_GUARD_MODES,
    AlphaEstimate,
    ArtifactStatus,
    PosteriorAlphaTracker,
    _is_contiguous_counter,
)
from gteg_format import ALPHA_10HZ_COLUMNS, GtegSession
from nf_doodle_replay import resolve_gteg_channel_layout

if __package__:
    from .engine import ALPHA_UPDRAFT_THRESHOLD, GRAVITY, SENSITIVITY_PRESETS, WORLD_WIDTH, DoodleJumpEngine
    from .protocol import (
        ANCHOR_LOW_RADIUS,
        ChronologicalRunStore,
        anchors_from_baseline_and_sensitivity,
        classify_ring_zone,
        compute_normalized_radius,
        ring_band_uv2,
    )
    from .session_tape import enrich_gteg_with_game_session
    from .spectrogram_buffer import ArchiveStftCache, DEFAULT_SPAN_S, SpectrogramSnapshot
else:
    from engine import ALPHA_UPDRAFT_THRESHOLD, GRAVITY, SENSITIVITY_PRESETS, WORLD_WIDTH, DoodleJumpEngine  # type: ignore[no-redef]
    from protocol import (  # type: ignore[no-redef]
        ANCHOR_LOW_RADIUS,
        ChronologicalRunStore,
        anchors_from_baseline_and_sensitivity,
        classify_ring_zone,
        compute_normalized_radius,
        ring_band_uv2,
    )
    from session_tape import enrich_gteg_with_game_session  # type: ignore[no-redef]
    from spectrogram_buffer import ArchiveStftCache, DEFAULT_SPAN_S, SpectrogramSnapshot  # type: ignore[no-redef]


def _finite_pos(val: Any, fallback: float) -> float:
    if isinstance(val, (int, float)) and math.isfinite(val) and float(val) > 0.0:
        return float(val)
    return fallback


def _safe_mono(entry: dict[str, Any], fallback: float) -> float:
    val = entry.get("mono_s")
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return fallback


class _ArchiveTimeline:
    """Fast pre-indexed `.gteg` session timeline for authentic 60 fps Qt UI replay & MP4 rendering."""

    def __init__(
        self,
        session: GtegSession,
        *,
        default_channel_mode: str = "oz",
        default_guard_mode: str = "dry_cap",
        default_sensitivity: str = "balanced",
    ) -> None:
        self.session = session
        self.raw_eeg = session.raw_eeg
        self.timestamps = session.timestamps
        self.eeg_col_indices, self.tel_col_indices = resolve_gteg_channel_layout(session)
        self._is_canonical_layout: bool = (
            self.eeg_col_indices == (0, 1, 2, 3, 4, 5, 6, 7)
            and self.tel_col_indices == (8, 9, 10, 11, 12, 13, 14, 15, 16)
        )
        self._po7_col: int = self.eeg_col_indices[5]
        self._oz_col: int = self.eeg_col_indices[6]
        self._po8_col: int = self.eeg_col_indices[7]
        self._counter_col: int = self.tel_col_indices[7]
        self._validation_col: int = self.tel_col_indices[8]
        self.n_samples: int = int(len(self.raw_eeg))
        self.fs_hz: float = float(session.manifest.get("sample_rate_hz") or 250.0)
        if not math.isfinite(self.fs_hz) or self.fs_hz <= 0.0:
            self.fs_hz = 250.0

        has_ts = (
            self.timestamps is not None
            and self.timestamps.ndim == 2
            and self.timestamps.shape[0] >= self.n_samples
            and self.timestamps.shape[1] >= 2
        )
        self._sample_monos: Optional[np.ndarray] = None
        if self.n_samples > 0 and has_ts:
            ts_col = np.asarray(self.timestamps[: self.n_samples, 1], dtype=np.float64)
            if np.all(np.isfinite(ts_col)):
                # Expand equal-timestamp frame batches smoothly by 1/fs while preserving real gaps.
                interp_ts = ts_col.copy()
                r0 = 0
                while r0 < self.n_samples:
                    r1 = r0 + 1
                    while r1 < self.n_samples and ts_col[r1] == ts_col[r0]:
                        r1 += 1
                    run_len = r1 - r0
                    if run_len > 1:
                        offsets = np.arange(run_len, dtype=np.float64) - float(run_len - 1)
                        interp_ts[r0:r1] = ts_col[r0] + offsets / self.fs_hz
                    r0 = r1
                self._sample_monos = np.maximum.accumulate(interp_ts)

        raw_t0 = session.manifest.get("start_mono_s")
        if isinstance(raw_t0, (int, float)) and math.isfinite(raw_t0):
            self.start_mono_s: float = float(raw_t0)
        elif self._sample_monos is not None and self.n_samples > 0:
            self.start_mono_s = float(self._sample_monos[0]) - 1.0 / self.fs_hz
        elif self.n_samples > 0 and has_ts and math.isfinite(float(self.timestamps[0, 1])):
            self.start_mono_s = float(self.timestamps[0, 1]) - 1.0 / self.fs_hz
        else:
            self.start_mono_s = 0.0

        if self._sample_monos is not None and self.n_samples > 0:
            self.duration_s: float = max(
                self.n_samples / self.fs_hz,
                float(self._sample_monos[-1]) - self.start_mono_s,
            )
        elif self.n_samples > 0 and has_ts and math.isfinite(float(self.timestamps[-1, 1])):
            self.duration_s = max(
                self.n_samples / self.fs_hz,
                float(self.timestamps[-1, 1]) - self.start_mono_s,
            )
        else:
            self.duration_s = self.n_samples / self.fs_hz

        self.source_mode: str = str(session.manifest.get("source_mode") or "unknown")
        dev = session.manifest.get("device")
        self.serial: Optional[str] = dev.get("serial") if isinstance(dev, dict) else None

        game_meta = session.manifest.get("game") or {}
        cal_meta = game_meta.get("calibration") or {}
        has_explicit_base = bool(
            cal_meta.get("baseline_median_uv2") or game_meta.get("baseline_uv2")
        )
        has_explicit_target = bool(
            cal_meta.get("target_uv2") or game_meta.get("target_uv2")
        )
        self.base_uv2: float = _finite_pos(
            cal_meta.get("baseline_median_uv2") or game_meta.get("baseline_uv2"),
            DEFAULT_BASELINE_UV2,
        )
        self.target_uv2: float = _finite_pos(
            cal_meta.get("target_uv2") or game_meta.get("target_uv2"),
            self.base_uv2 * 1.25,
        )
        if not has_explicit_base:
            # Recover calibrated baseline/target from BDF+/EDF+ TAL event annotations when available
            for ev in session.events:
                ph = str(ev.get("phase") or "")
                det = str(ev.get("detail") or "")
                if ph == "CALIBRATION_END" and det:
                    m_b = re.search(r"\bbaseline=([0-9]+(?:\.[0-9]+)?)", det)
                    m_t = re.search(r"\btarget=([0-9]+(?:\.[0-9]+)?)", det)
                    if m_b:
                        self.base_uv2 = _finite_pos(float(m_b.group(1)), self.base_uv2)
                        has_explicit_base = True
                        if m_t:
                            self.target_uv2 = _finite_pos(float(m_t.group(1)), self.base_uv2 * 1.25)
                            has_explicit_target = True
                        elif not has_explicit_target:
                            self.target_uv2 = self.base_uv2 * 1.25
                        break
                elif ph == "ROUND_START" and det and not has_explicit_base:
                    m_rb = re.search(r"\bbaseline_uv2=([0-9]+(?:\.[0-9]+)?)", det)
                    if m_rb:
                        self.base_uv2 = _finite_pos(float(m_rb.group(1)), self.base_uv2)
                        has_explicit_base = True
                        if not has_explicit_target:
                            self.target_uv2 = self.base_uv2 * 1.25
        ch_mode = str(game_meta.get("channel_mode") or default_channel_mode or "oz")
        self.channel_mode: str = ch_mode if ch_mode in ("oz", "posterior_mean") else "oz"
        g_mode = str(game_meta.get("guard_mode") or default_guard_mode or "dry_cap")
        self.guard_mode: str = g_mode if g_mode in VALID_GUARD_MODES else "dry_cap"
        sens = str(game_meta.get("sensitivity") or default_sensitivity or "balanced")
        self.sensitivity: str = sens if sens in SENSITIVITY_PRESETS else "balanced"

        # 1. Precompute exact per-sample validity, 500-sample buffer fill, segment IDs, and BT dropout resets
        self.cum_valid = np.zeros(self.n_samples + 1, dtype=np.int32)
        self.buf_fill_at = np.zeros(self.n_samples + 1, dtype=np.int16)
        self.resets_at = np.zeros(self.n_samples + 1, dtype=np.int32)
        self.seg_id_at = np.zeros(self.n_samples + 1, dtype=np.int32)
        self.row_signal_ok = np.ones(max(1, self.n_samples), dtype=bool)
        if self.n_samples > 0:
            active_cols = (self._oz_col,) if self.channel_mode == "oz" else (self._po7_col, self._oz_col, self._po8_col)
            act_ok = np.isfinite(self.raw_eeg[:, active_cols]).all(axis=1)
            c_u32 = getattr(session, "counters_u32", None)
            if c_u32 is not None and len(c_u32) >= self.n_samples:
                cnt_col = np.asarray(c_u32[: self.n_samples], dtype=np.float64)
            else:
                cnt_col = self.raw_eeg[:, self._counter_col].astype(np.float64)
            val_col = self.raw_eeg[:, self._validation_col].astype(np.float64)
            valid_cnt = 0
            buf_len = 0
            resets = 0
            cur_seg = 1
            in_transport = False
            last_cnt: Optional[float] = None
            for r in range(self.n_samples):
                c = float(cnt_col[r])
                v = float(val_col[r])
                if v != 1.0 or not math.isfinite(c) or c < 0.0:
                    if in_transport:
                        resets += 1
                        in_transport = False
                    if buf_len > 0:
                        cur_seg += 1
                    buf_len = 0
                    last_cnt = None
                    self.row_signal_ok[r] = False
                else:
                    if in_transport and last_cnt is not None and not _is_contiguous_counter(last_cnt, c):
                        resets += 1
                        if buf_len > 0:
                            cur_seg += 1
                        buf_len = 0
                    in_transport = True
                    last_cnt = c
                    if act_ok[r]:
                        valid_cnt += 1
                        if buf_len < 500:
                            buf_len += 1
                        self.row_signal_ok[r] = True
                    else:
                        if buf_len > 0:
                            cur_seg += 1
                        buf_len = 0
                        self.row_signal_ok[r] = False
                self.cum_valid[r + 1] = valid_cnt
                self.buf_fill_at[r + 1] = buf_len
                self.resets_at[r + 1] = resets
                self.seg_id_at[r + 1] = cur_seg

        # 2. Parse or compute 10 Hz posterior alpha estimates
        self.alpha_ests: list[AlphaEstimate] = []
        alpha_arr = session.alpha_10hz
        if alpha_arr is not None and len(alpha_arr) > 0:
            names = alpha_arr.dtype.names
            cols = list(
                getattr(session, "alpha_10hz_columns", None)
                or session.manifest.get("alpha_10hz_columns")
                or ALPHA_10HZ_COLUMNS
            )
            if (
                alpha_arr.ndim == 2
                and len(cols) != alpha_arr.shape[1]
                and alpha_arr.shape[1] == len(ALPHA_10HZ_COLUMNS)
            ):
                cols = list(ALPHA_10HZ_COLUMNS)
            col_map = {name: i for i, name in enumerate(cols)}
            i_seg = col_map.get("segment_id", 0)
            i_ws = col_map.get("window_start_sample_index", 1)
            i_we = col_map.get("window_end_sample_index", 2)
            i_t = col_map.get("window_end_mono_s", 4)
            i_po7 = col_map.get("po7_alpha_uv2", 5)
            i_oz = col_map.get("oz_alpha_uv2", 6)
            i_po8 = col_map.get("po8_alpha_uv2", 7)
            for idx_r, row in enumerate(alpha_arr):
                if names:
                    raw_seg = float(row["segment_id"]) if "segment_id" in names else 1.0
                    seg_id = int(raw_seg) if math.isfinite(raw_seg) else 1
                    raw_ws = float(row["window_start_sample_index"]) if "window_start_sample_index" in names else float(idx_r * 25)
                    w_start = int(raw_ws) if math.isfinite(raw_ws) else idx_r * 25
                    raw_we = float(row["window_end_sample_index"]) if "window_end_sample_index" in names else float(w_start + 499)
                    w_end = int(raw_we) if math.isfinite(raw_we) else w_start + 499
                    t_end = float(row["window_end_mono_s"]) if "window_end_mono_s" in names else self.start_mono_s + idx_r * 0.1
                    po7 = float(row["po7_alpha_uv2"])
                    oz = float(row["oz_alpha_uv2"])
                    po8 = float(row["po8_alpha_uv2"])
                else:
                    seg_id = int(row[i_seg]) if math.isfinite(float(row[i_seg])) else 1
                    w_start = int(row[i_ws]) if math.isfinite(float(row[i_ws])) else idx_r * 25
                    w_end = int(row[i_we]) if math.isfinite(float(row[i_we])) else w_start + 499
                    t_end = float(row[i_t]) if math.isfinite(float(row[i_t])) else self.start_mono_s + idx_r * 0.1
                    po7, oz, po8 = float(row[i_po7]), float(row[i_oz]), float(row[i_po8])
                if not (math.isfinite(po7) or math.isfinite(oz) or math.isfinite(po8)):
                    continue
                if not math.isfinite(t_end):
                    t_end = self.start_mono_s + idx_r * 0.1
                po7_ok, oz_ok, po8_ok = math.isfinite(po7), math.isfinite(oz), math.isfinite(po8)
                comp = ((po7 + oz + po8) / 3.0) if (po7_ok and oz_ok and po8_ok) else math.nan
                self.alpha_ests.append(
                    AlphaEstimate(
                        estimate_index=len(self.alpha_ests),
                        segment_id=seg_id,
                        window_start_sample_index=w_start,
                        window_end_sample_index=w_end,
                        delta_samples_in_segment=None if not self.alpha_ests else 25,
                        window_end_mono_s=t_end,
                        po7_uv2=po7,
                        oz_uv2=oz,
                        po8_uv2=po8,
                        composite_uv2=comp,
                        po7_valid=po7_ok,
                        oz_valid=oz_ok,
                        po8_valid=po8_ok,
                    )
                )
        elif self.n_samples >= 500:
            tracker = PosteriorAlphaTracker(sampling_rate=self.fs_hz)
            for i0 in range(0, self.n_samples, 25):
                i1 = min(self.n_samples, i0 + 25)
                if self._sample_monos is not None:
                    t_mono = float(self._sample_monos[i1 - 1])
                else:
                    raw_tm = float(self.timestamps[i1 - 1, 1]) if has_ts else math.nan
                    t_mono = raw_tm if math.isfinite(raw_tm) else (self.start_mono_s + i1 / self.fs_hz)
                eeg_blk, tel_blk = self.slice_canonical_frame(i0, i1)
                for est in tracker.push_frame(eeg_blk, tel_blk, t_mono, recorded_sample_index=i0):
                    w_end = int(est.window_end_sample_index)
                    if self._sample_monos is not None and 0 <= w_end < self.n_samples:
                        true_end_mono = float(self._sample_monos[w_end])
                        if true_end_mono > est.window_end_mono_s:
                            est = AlphaEstimate(
                                estimate_index=est.estimate_index,
                                segment_id=est.segment_id,
                                window_start_sample_index=est.window_start_sample_index,
                                window_end_sample_index=w_end,
                                delta_samples_in_segment=est.delta_samples_in_segment,
                                window_end_mono_s=true_end_mono,
                                po7_uv2=est.po7_uv2,
                                oz_uv2=est.oz_uv2,
                                po8_uv2=est.po8_uv2,
                                composite_uv2=est.composite_uv2,
                                po7_valid=est.po7_valid,
                                oz_valid=est.oz_valid,
                                po8_valid=est.po8_valid,
                            )
                    self.alpha_ests.append(est)
        self.alpha_monos: list[float] = [est.window_end_mono_s for est in self.alpha_ests]
        self._has_recorded_game_state: bool = bool(session.game_state)

        # For imported non-.gteg files (.bdf/.edf/.csv) without explicit calibration metadata,
        # scale the concentric target ring to the recording's own resting posterior alpha distribution.
        if (
            not self._has_recorded_game_state
            and not has_explicit_base
            and bool(session.manifest.get("imported_from_format"))
            and len(self.alpha_ests) >= 3
        ):
            sample_vals = [
                float(e.oz_uv2 if self.channel_mode == "oz" else e.composite_uv2)
                for e in self.alpha_ests[:200]
            ]
            finite_alpha = [v for v in sample_vals if math.isfinite(v) and v > 0.0]
            if len(finite_alpha) >= 3:
                arr_a = np.asarray(finite_alpha, dtype=np.float64)
                med_a = float(max(0.5, np.median(arr_a)))
                q25_a, q75_a = np.percentile(arr_a, [25.0, 75.0])
                iqr_a = float(max(0.0, q75_a - q25_a))
                self.base_uv2 = med_a
                self.target_uv2 = float(med_a + max(0.5 * iqr_a, 0.25 * med_a))

        # 3. Reconstruct chronological Without-Aid / With-Aid run log & active trial intervals first
        proto_payload = game_meta.get("protocol_runs") if isinstance(game_meta, dict) else None
        self.protocol_run_store: ChronologicalRunStore = ChronologicalRunStore.from_manifest_payload(
            proto_payload if isinstance(proto_payload, dict) else None
        )
        self._aid_trial_intervals: list[tuple[float, float, str, str, str, int]] = []
        open_aid_trial: Optional[tuple[float, str, str, str, int]] = None
        for ev in session.events:
            phase = str(ev.get("phase") or "")
            ev_m = ev.get("mono_s")
            if not isinstance(ev_m, (int, float)) or not math.isfinite(ev_m):
                continue
            ev_mono = float(ev_m)
            if phase == "AID_TRIAL_START":
                cond_raw = str(ev.get("trial_condition") or ev.get("condition") or "").strip().lower()
                cond = "without_aid" if "without" in cond_raw else "with_aid"
                btn_lbl = str(ev.get("button_label") or ("Without Aid" if cond == "without_aid" else "With Aid"))
                pid = str(ev.get("participant_id") or "P1")
                att = int(ev.get("condition_attempt") or 1)
                if open_aid_trial is not None:
                    s0, c0, b0, p0, a0 = open_aid_trial
                    self._aid_trial_intervals.append((s0, ev_mono, c0, b0, p0, a0))
                open_aid_trial = (ev_mono, cond, btn_lbl, pid, att)
            elif phase in ("AID_TRIAL_COMPLETE", "AID_TRIAL_ABORT"):
                if open_aid_trial is not None:
                    s0, c0, b0, p0, a0 = open_aid_trial
                    open_aid_trial = None
                    self._aid_trial_intervals.append((s0, max(s0, ev_mono), c0, b0, p0, a0))
                if phase == "AID_TRIAL_COMPLETE" and not proto_payload:
                    cond_raw = str(ev.get("trial_condition") or ev.get("condition") or "").strip().lower()
                    cond = "without_aid" if "without" in cond_raw else "with_aid"
                    self.protocol_run_store.record_completed_run(
                        condition=cond,
                        participant_id=str(ev.get("participant_id") or "P1"),
                        distance_m=float(ev.get("distance_m") or 0.0),
                        duration_active_s=60.0,
                        in_zone_pct=float(ev.get("in_zone_pct") or 0.0),
                        boost_pulse_count=int(ev.get("boost_pulse_count") or 0),
                        completed_mono_s=ev_mono,
                        completed_utc_iso=str(ev.get("wall_utc_iso") or ""),
                    )
            elif phase.startswith("Run ") and not proto_payload and not self.protocol_run_store.runs:
                # Reconstruct run summary from BDF+/EDF+ `Run With Aid #1 participant=P1 distance=42.5m` TAL
                m_run = re.match(
                    r"^Run\s+(Without Aid|With Aid)(?:\s+#(\d+))?(?:\s+participant=([^\s]+))?(?:\s+distance=([0-9.]+)m)?",
                    phase,
                )
                if m_run:
                    cond_r = "without_aid" if m_run.group(1) == "Without Aid" else "with_aid"
                    att_r = int(m_run.group(2) or 1)
                    pid_r = m_run.group(3) or "P1"
                    dist_r = float(m_run.group(4) or 0.0)
                    dur_r = float(ev.get("duration_s") or 60.0)
                    if not any(abs(iv[0] - ev_mono) < 0.25 for iv in self._aid_trial_intervals):
                        self._aid_trial_intervals.append(
                            (ev_mono, ev_mono + max(1.0, dur_r), cond_r, m_run.group(1), pid_r, att_r)
                        )
                    self.protocol_run_store.record_completed_run(
                        condition=cond_r,
                        participant_id=pid_r,
                        distance_m=dist_r,
                        duration_active_s=max(1.0, dur_r),
                        in_zone_pct=0.0,
                        boost_pulse_count=0,
                        completed_mono_s=ev_mono + max(0.0, dur_r),
                        completed_utc_iso=str(ev.get("wall_utc_iso") or ""),
                    )
        if open_aid_trial is not None:
            s0, c0, b0, p0, a0 = open_aid_trial
            self._aid_trial_intervals.append((s0, self.start_mono_s + self.duration_s + 1.0, c0, b0, p0, a0))

        # 4. Build sorted game_state snapshots (or synthesize active hands-free gameplay when absent, e.g. .BDF)
        self.states: list[dict[str, Any]] = []
        if session.game_state:
            self.states = sorted(
                (dict(s) for s in session.game_state if isinstance(s, dict)),
                key=lambda d: _safe_mono(d, self.start_mono_s),
            )
        elif self.alpha_ests:
            preview_engine = DoodleJumpEngine(
                seed=2026,
                baseline_uv2=self.base_uv2,
                target_uv2=self.target_uv2,
                channel_mode=self.channel_mode,
                sensitivity=self.sensitivity,
            )
            dt_step = 0.05  # 20 Hz deterministic replay snapshots matching GameSessionTape
            m_start = float(self.alpha_ests[0].window_end_mono_s)
            m_end = max(
                float(self.alpha_ests[-1].window_end_mono_s),
                self.start_mono_s + self.duration_s,
            )
            est_cursor = 0
            n_ests = len(self.alpha_ests)
            active_iv_idx: Optional[int] = None
            game_over_since: Optional[float] = None
            m_cur = m_start
            max_synth_steps = max(200, int(math.ceil((m_end - m_start) / dt_step)) + 4)
            step_i = 0
            while m_cur <= m_end + 1e-6 and step_i < max_synth_steps:
                while est_cursor < n_ests and self.alpha_ests[est_cursor].window_end_mono_s <= m_cur + 1e-9:
                    preview_engine.apply_alpha_estimate(self.alpha_ests[est_cursor])
                    est_cursor += 1

                # Match active Without-Aid / With-Aid interval if present, otherwise auto-run free neurofeedback climb
                matched_iv: Optional[int] = None
                for iv_i, (iv_s, iv_e, *_rest) in enumerate(self._aid_trial_intervals):
                    if iv_s <= m_cur < iv_e:
                        matched_iv = iv_i
                        break
                if matched_iv is not None and matched_iv != active_iv_idx:
                    iv_s, iv_e, iv_c, _iv_b, iv_p, iv_a = self._aid_trial_intervals[matched_iv]
                    preview_engine.start_aid_trial(
                        iv_c,
                        participant_id=iv_p,
                        condition_attempt=iv_a,
                        press_index=matched_iv + 1,
                        duration_s=max(1.0, iv_e - iv_s),
                        mono_s=m_cur,
                    )
                    active_iv_idx = matched_iv
                    game_over_since = None
                elif matched_iv is None:
                    if active_iv_idx is not None:
                        active_iv_idx = None
                    if preview_engine.state == "idle":
                        preview_engine.start_round(mono_s=m_cur)
                        game_over_since = None
                    elif preview_engine.state in ("game_over", "trial_complete"):
                        if game_over_since is None:
                            game_over_since = m_cur
                        elif (m_cur - game_over_since) >= 0.75:
                            preview_engine.start_round(mono_s=m_cur)
                            game_over_since = None

                s_idx_cur = self.sample_index_at(m_cur)
                sig_ok_cur = True if (s_idx_cur <= 0 or self.n_samples <= 0) else bool(self.row_signal_ok[min(self.n_samples - 1, s_idx_cur - 1)])
                if sig_ok_cur != preview_engine.signal_ok:
                    preview_engine.apply_signal_status(
                        ArtifactStatus(
                            signal_ok=sig_ok_cur,
                            reason="" if sig_ok_cur else "Invalid or missing EEG scan",
                            category="ok" if sig_ok_cur else "dropout",
                            posterior_ptp_uv=None,
                            accel_mag_g=None,
                            gyro_mag_dps=None,
                            tilt_deg=0.0,
                            tilt_steer=0.0,
                            neutral_calibrated=False,
                            mono_s=m_cur,
                            raw_ptp_uv=None,
                            guard_mode=self.guard_mode,
                        ),
                        m_cur,
                    )

                if step_i > 0 and preview_engine.state == "playing":
                    steer = preview_engine._aid_trial_auto_steer(GRAVITY)
                    preview_engine.step(dt_step, key_steer=steer, use_tilt=False, mono_s=m_cur)

                self.states.append(preview_engine.snapshot(m_cur))
                m_cur += dt_step
                step_i += 1

        if not self.states:
            self.states = [
                DoodleJumpEngine(
                    seed=2026,
                    baseline_uv2=self.base_uv2,
                    target_uv2=self.target_uv2,
                    channel_mode=self.channel_mode,
                    sensitivity=self.sensitivity,
                ).snapshot(self.start_mono_s)
            ]
        self.state_monos: list[float] = [
            _safe_mono(s, self.start_mono_s) for s in self.states
        ]

        # 5. Reconstruct calibration intervals from manifest["game"]["calibration"], events, and state=="calibrating"
        self.cal_intervals: list[tuple[float, float, float, float, str]] = []
        if (
            isinstance(cal_meta, dict)
            and isinstance(cal_meta.get("started_mono_s"), (int, float))
            and isinstance(cal_meta.get("finished_mono_s"), (int, float))
            and math.isfinite(cal_meta["started_mono_s"])
            and math.isfinite(cal_meta["finished_mono_s"])
            and float(cal_meta["finished_mono_s"]) > float(cal_meta["started_mono_s"])
        ):
            c_s = float(cal_meta["started_mono_s"])
            c_e = float(cal_meta["finished_mono_s"])
            c_dur = float(cal_meta.get("duration_s") or max(CALIBRATION_DURATION_S, c_e - c_s))
            c_excl = float(cal_meta.get("exclude_s") if cal_meta.get("exclude_s") is not None else 2.0)
            c_ch = str(cal_meta.get("channel_mode") or self.channel_mode)
            self.cal_intervals.append((c_s, c_e, c_dur, c_excl, c_ch))

        open_cal_start: Optional[tuple[float, str]] = None
        for ev in session.events:
            phase = str(ev.get("phase") or "")
            ev_m = ev.get("mono_s")
            if not isinstance(ev_m, (int, float)) or not math.isfinite(ev_m):
                continue
            ev_mono = float(ev_m)
            if phase == "CALIBRATION_START":
                det = str(ev.get("detail") or "")
                ch = "posterior_mean" if "posterior_mean" in det else self.channel_mode
                open_cal_start = (ev_mono, ch)
            elif phase == "CALIBRATION_END":
                if open_cal_start is not None:
                    c_s, c_ch = open_cal_start
                    open_cal_start = None
                else:
                    c_s, c_ch = ev_mono - CALIBRATION_DURATION_S, self.channel_mode
                c_e = ev_mono
                if not any(abs(c_e - ex_e) < 0.5 for _, ex_e, *_ in self.cal_intervals):
                    self.cal_intervals.append(
                        (c_s, c_e, max(1.0, c_e - c_s), 2.0, c_ch)
                    )
        if open_cal_start is not None:
            c_s, c_ch = open_cal_start
            c_e = c_s + CALIBRATION_DURATION_S
            if not any(abs(c_s - ex_s) < 0.5 for ex_s, *_ in self.cal_intervals):
                self.cal_intervals.append((c_s, c_e, CALIBRATION_DURATION_S, 2.0, c_ch))

        self._warmup_template: dict[str, Any] = DoodleJumpEngine(
            seed=2026,
            baseline_uv2=self.base_uv2,
            target_uv2=self.target_uv2,
            channel_mode=self.channel_mode,
            sensitivity=self.sensitivity,
        ).snapshot(self.start_mono_s)
        self._warmup_template["boost_u"] = 0.0
        self._warmup_template["aura_level"] = 0.0
        self._warmup_template["po7_uv2"] = None
        self._warmup_template["oz_uv2"] = None
        self._warmup_template["po8_uv2"] = None
        self._warmup_template["alpha_uv2"] = None
        self._warmup_template["alpha_ratio"] = None
        self._warmup_template["state"] = "idle"
        self._warmup_template["signal_ok"] = True
        self._warmup_template["pause_reason"] = ""
        self._warmup_template["guard_mode"] = self.guard_mode

        # 6. Precompute gap-honest 10 Hz STFT spectrogram cache & boost pulse intervals
        if self.n_samples > 0:
            oz_raw_col = self.raw_eeg[:, self._oz_col].astype(np.float64)
            mean_raw_col = (
                self.raw_eeg[:, self._po7_col].astype(np.float64)
                + oz_raw_col
                + self.raw_eeg[:, self._po8_col].astype(np.float64)
            ) / 3.0
            c_u32_stft = getattr(session, "counters_u32", None)
            if c_u32_stft is not None and len(c_u32_stft) >= self.n_samples:
                cnt_stft = np.asarray(c_u32_stft[: self.n_samples], dtype=np.float64)
            else:
                cnt_stft = self.raw_eeg[:, self._counter_col].astype(np.float64)
            val_stft = self.raw_eeg[:, self._validation_col].astype(np.float64)
            if self._sample_monos is not None:
                monos_stft = self._sample_monos
            else:
                monos_stft = self.start_mono_s + (np.arange(self.n_samples, dtype=np.float64) + 1.0) / self.fs_hz
        else:
            oz_raw_col = mean_raw_col = cnt_stft = val_stft = monos_stft = np.empty(0, dtype=np.float64)

        self._stft_cache = ArchiveStftCache(
            oz_raw=oz_raw_col,
            mean_raw=mean_raw_col,
            counters=cnt_stft,
            validations=val_stft,
            sample_monos=monos_stft,
            sampling_rate=self.fs_hz,
        )
        self._boost_intervals_mono: tuple[tuple[float, float], ...] = self._extract_boost_intervals_mono()

    def _extract_boost_intervals_mono(self) -> tuple[tuple[float, float], ...]:
        intervals: list[tuple[float, float]] = []
        open_m: Optional[float] = None
        last_m: float = self.start_mono_s
        for st, m in zip(self.states, self.state_monos):
            sig_ok = bool(st.get("signal_ok", True))
            b_flag = st.get("boost_active")
            bu = float(st.get("boost_u") or 0.0)
            active = sig_ok and (bool(b_flag) if isinstance(b_flag, bool) else (bu >= ALPHA_UPDRAFT_THRESHOLD))
            if active:
                if open_m is None:
                    open_m = m
                last_m = m
            elif open_m is not None:
                end_m = max(open_m + 0.08, min(m, last_m + 0.12))
                intervals.append((open_m, end_m))
                open_m = None
        if open_m is not None:
            intervals.append((open_m, max(open_m + 0.08, last_m + 0.05)))
        if not intervals:
            for ev in self.session.events:
                if str(ev.get("phase") or "") == "ALPHA_BOOST":
                    em = ev.get("mono_s")
                    if isinstance(em, (int, float)) and math.isfinite(em):
                        intervals.append((float(em) - 0.08, float(em) + 0.12))
        return tuple(intervals)

    def spectrogram_at(
        self,
        target_mono_s: float,
        *,
        channel_mode: Optional[str] = None,
        span_s: float = DEFAULT_SPAN_S,
    ) -> SpectrogramSnapshot:
        """Return the synchronized `2–25 Hz` STFT `8–12 Hz` alpha pulse-train snapshot at `target_mono_s`."""
        ch = str(channel_mode or self.channel_mode)
        if ch not in ("oz", "posterior_mean"):
            ch = "oz"
        return self._stft_cache.snapshot_at(
            target_mono_s,
            channel_mode=ch,
            span_s=span_s,
            boost_intervals_mono=self._boost_intervals_mono,
        )

    def slice_canonical_frame(self, i0: int, i1: int) -> tuple[np.ndarray, np.ndarray]:
        """Return canonical ``(eeg_8, telemetry_9)`` slice for rows ``[i0:i1)``, preserving ``counters_u32``."""
        chunk = self.raw_eeg[i0:i1]
        if self._is_canonical_layout:
            eeg_blk, tel_blk = chunk[:, :8], chunk[:, 8:17]
        else:
            eeg_blk = chunk[:, list(self.eeg_col_indices)]
            tel_blk = chunk[:, list(self.tel_col_indices)]
        c_u32 = getattr(self.session, "counters_u32", None)
        if c_u32 is not None and len(c_u32) >= i1:
            tel_blk = np.asarray(tel_blk, dtype=np.float64).copy()
            tel_blk[:, 7] = np.asarray(c_u32[i0:i1], dtype=np.float64)
        return eeg_blk, tel_blk

    def sample_index_at(self, target_mono_s: float) -> int:
        """Map archive monotonic timestamp to received sample count via ``timestamps.npy``."""
        if self.n_samples <= 0:
            return 0
        if self._sample_monos is not None:
            idx = int(np.searchsorted(self._sample_monos, float(target_mono_s), side="right"))
            return max(0, min(self.n_samples, idx))
        t_rel = max(0.0, float(target_mono_s) - self.start_mono_s)
        return min(self.n_samples, max(0, int(round(t_rel * self.fs_hz))))

    def time_for_sample(self, sample_idx: int) -> float:
        """Return archive relative seconds corresponding to ``sample_idx``."""
        if self.n_samples <= 0 or sample_idx <= 0:
            return 0.0
        clamped = min(self.n_samples, int(sample_idx))
        if self._sample_monos is not None:
            return max(0.0, float(self._sample_monos[clamped - 1]) - self.start_mono_s)
        return clamped / self.fs_hz

    def _window_ptp_uv(self, sample_idx: int, ch_mode: str) -> tuple[Optional[float], Optional[float], str]:
        """Compute rolling 1.0 s raw & real 1–40 Hz bandpass (+60 Hz notch) AC ptp when absent."""
        if self.n_samples <= 0 or sample_idx <= 1:
            return None, None, "bandpass_1_40hz"
        i1 = min(self.n_samples, max(0, sample_idx))
        win_1s = max(2, int(round(self.fs_hz)))
        i0_raw = max(0, i1 - win_1s)
        blk_raw = self.raw_eeg[i0_raw:i1]
        cols = (self._oz_col,) if ch_mode == "oz" else (self._po7_col, self._oz_col, self._po8_col)
        valid_raw = blk_raw[:, self._validation_col] == 1.0
        sub_raw = blk_raw[valid_raw][:, cols].astype(np.float64)
        sub_raw = sub_raw[np.isfinite(sub_raw).all(axis=1)]
        if len(sub_raw) < 2:
            return None, None, "bandpass_1_40hz"
        centered = sub_raw - np.mean(sub_raw, axis=0, keepdims=True)
        raw_ptp = float(np.max(np.ptp(centered, axis=0)))

        # Walk backward from i1-1 to extract the trailing genuinely contiguous valid segment
        max_ac_lookback = min(i1, win_1s * 2)
        i0_ac = i1 - max_ac_lookback
        blk_ac = self.raw_eeg[i0_ac:i1]
        vals_ac = blk_ac[:, cols].astype(np.float64)
        c_u32 = getattr(self.session, "counters_u32", None)
        if c_u32 is not None and len(c_u32) >= i1:
            cnts_ac = np.asarray(c_u32[i0_ac:i1], dtype=np.float64)
        else:
            cnts_ac = blk_ac[:, self._counter_col].astype(np.float64)
        vld_ac = blk_ac[:, self._validation_col].astype(np.float64)
        seg_start = len(blk_ac)
        next_cnt: Optional[float] = None
        for r in range(len(blk_ac) - 1, -1, -1):
            vr, cr = float(vld_ac[r]), float(cnts_ac[r])
            if vr != 1.0 or not math.isfinite(cr) or cr < 0.0 or not np.all(np.isfinite(vals_ac[r])):
                break
            if next_cnt is not None and not _is_contiguous_counter(cr, next_cnt):
                break
            next_cnt = cr
            seg_start = r
        contig = vals_ac[seg_start:]
        ac_ptp = compute_ac_bandpass_ptp_uv(contig, fs_hz=self.fs_hz, eval_samples=win_1s)
        return ac_ptp, raw_ptp, "bandpass_1_40hz"

    def state_at(
        self,
        t_rel_s: float,
        *,
        explicit_state_idx: Optional[int] = None,
    ) -> dict[str, Any]:
        t_clamped = max(0.0, float(t_rel_s) if math.isfinite(t_rel_s) else 0.0)
        pre_first_state = False
        if explicit_state_idx is not None and 0 <= explicit_state_idx < len(self.states):
            s_idx = int(explicit_state_idx)
            snap = dict(self.states[s_idx])
            target_mono = float(snap.get("mono_s", self.start_mono_s + t_clamped))
            t_clamped = max(0.0, target_mono - self.start_mono_s)
        else:
            target_mono = self.start_mono_s + t_clamped
            pos = bisect.bisect_right(self.state_monos, target_mono) - 1
            if pos < 0:
                pre_first_state = True
                snap = dict(self._warmup_template)
                snap["mono_s"] = target_mono
            else:
                s_idx = min(len(self.states) - 1, pos)
                snap = dict(self.states[s_idx])

                if snap.get("state") == "playing" and (s_idx + 1) < len(self.states):
                    nxt = self.states[s_idx + 1]
                    m0 = self.state_monos[s_idx]
                    m1 = self.state_monos[s_idx + 1]
                    dt_seg = m1 - m0
                    if (
                        nxt.get("state") == "playing"
                        and nxt.get("round_index") == snap.get("round_index")
                        and 0.0 < dt_seg <= 0.25
                        and m0 <= target_mono <= m1
                    ):
                        u = (target_mono - m0) / dt_seg
                        world_w = float(snap.get("world_width", WORLD_WIDTH))
                        x0 = float(snap.get("player_x", world_w * 0.5))
                        x1 = float(nxt.get("player_x", x0))
                        if abs(x1 - x0) <= 0.5 * world_w:
                            snap["player_x"] = x0 + u * (x1 - x0)
                        for k in ("player_y", "player_vy", "camera_y", "boost_u", "aura_level", "ring_radius_norm", "trial_remaining_s", "trial_elapsed_s"):
                            if isinstance(snap.get(k), (int, float)) and isinstance(nxt.get(k), (int, float)):
                                snap[k] = float(snap[k]) + u * (float(nxt[k]) - float(snap[k]))
                        if isinstance(snap.get("ring_radius_norm"), (int, float)):
                            snap["ring_zone"] = classify_ring_zone(float(snap["ring_radius_norm"]))
                        nxt_plats = {p[0]: p for p in nxt.get("platforms", []) if len(p) >= 5}
                        interp_plats = []
                        for p in snap.get("platforms", []):
                            if len(p) >= 5 and p[0] in nxt_plats:
                                np_p = nxt_plats[p[0]]
                                px0, px1 = float(p[1]), float(np_p[1])
                                px = (px0 + u * (px1 - px0)) if abs(px1 - px0) < 40.0 else px0
                                interp_plats.append([p[0], px, float(p[2]), float(p[3]), str(p[4])])
                            else:
                                interp_plats.append(list(p))
                        snap["platforms"] = interp_plats

        sample_idx = self.sample_index_at(target_mono)
        buf_fill = int(self.buf_fill_at[sample_idx]) if self.n_samples > 0 else 500
        bt_resets = int(self.resets_at[sample_idx]) if self.n_samples > 0 else 0
        val1_pct = (
            100.0 * float(self.cum_valid[sample_idx]) / float(sample_idx)
            if sample_idx > 0
            else None
        )

        a_pos = bisect.bisect_right(self.alpha_monos, target_mono) - 1
        if not self._has_recorded_game_state and self.n_samples > 0:
            # In reconstructed mode without recorded game_state, an alpha estimate is eligible
            # ONLY after its final archived scan has arrived AND within the same continuous 500+ scan segment.
            eligible_pos = -1
            if buf_fill >= 500 and sample_idx > 0:
                cur_seg = int(self.seg_id_at[sample_idx])
                probe = min(a_pos, len(self.alpha_ests) - 1) if a_pos >= 0 else (len(self.alpha_ests) - 1)
                while probe >= 0:
                    cand_est = self.alpha_ests[probe]
                    end_row = int(cand_est.window_end_sample_index)
                    if end_row < sample_idx:
                        est_seg = int(self.seg_id_at[min(self.n_samples, end_row + 1)])
                        if est_seg == cur_seg:
                            eligible_pos = probe
                        break
                    probe -= 1
            a_pos = eligible_pos
            if eligible_pos < 0:
                snap["oz_uv2"] = None
                snap["po7_uv2"] = None
                snap["po8_uv2"] = None
                snap["alpha_uv2"] = None
                snap["alpha_ratio"] = None
                snap["boost_u"] = 0.0
                snap["aura_level"] = 0.0
                if sample_idx > 0 and not bool(self.row_signal_ok[sample_idx - 1]):
                    snap["signal_ok"] = False
                    snap["pause_reason"] = "Invalid or missing EEG scan"

        if a_pos >= 0 and snap.get("oz_uv2") is None and not pre_first_state:
            est = self.alpha_ests[a_pos]
            snap["po7_uv2"] = est.po7_uv2 if math.isfinite(est.po7_uv2) else None
            snap["oz_uv2"] = est.oz_uv2 if math.isfinite(est.oz_uv2) else None
            snap["po8_uv2"] = est.po8_uv2 if math.isfinite(est.po8_uv2) else None
            base_u = float(snap.get("baseline_uv2") or self.base_uv2)
            ch_m = str(snap.get("channel_mode") or self.channel_mode)
            a_val = est.oz_uv2 if ch_m == "oz" else est.composite_uv2
            snap["alpha_ratio"] = (a_val / max(base_u, 1e-6)) if math.isfinite(a_val) else None

        warming_up = bool(
            pre_first_state
            or (not self._has_recorded_game_state and self.n_samples > 0 and (buf_fill < 500 or a_pos < 0))
            or (a_pos < 0 and snap.get("oz_uv2") is None)
        )
        if warming_up:
            snap["boost_u"] = 0.0
            snap["aura_level"] = 0.0
            snap["alpha_ratio"] = None
            snap["po7_uv2"] = None
            snap["oz_uv2"] = None
            snap["po8_uv2"] = None
        status_text = f"Warming up… ({buf_fill}/500)" if warming_up else ""

        ch_mode = str(snap.get("channel_mode") or self.channel_mode)
        g_mode = str(snap.get("guard_mode") or self.guard_mode)
        sens = str(snap.get("sensitivity") or self.sensitivity)
        snap.setdefault("channel_mode", ch_mode)
        snap.setdefault("guard_mode", g_mode)
        snap.setdefault("sensitivity", sens)
        snap.setdefault("baseline_uv2", self.base_uv2)
        snap.setdefault("target_uv2", self.target_uv2)

        # Backfill concentric ring & Without-Aid / With-Aid fields when replaying older .gteg files
        if "trial_mode" not in snap:
            matched_aid = None
            for iv_s, iv_e, iv_c, iv_b, iv_p, iv_a in self._aid_trial_intervals:
                if iv_s <= target_mono <= iv_e:
                    matched_aid = (iv_c, iv_b, iv_p, iv_a)
                    break
            if matched_aid is not None:
                iv_c, iv_b, iv_p, iv_a = matched_aid
                snap["trial_mode"] = iv_c
                snap["aid_visible"] = (iv_c != "without_aid")
                snap["button_label"] = iv_b
                snap["participant_id"] = iv_p
                snap["condition_attempt"] = iv_a
            else:
                snap["trial_mode"] = "free"
                snap["aid_visible"] = True
        else:
            snap.setdefault("aid_visible", str(snap.get("trial_mode")) != "without_aid")

        if "ring_in_uv2" not in snap or "ring_out_uv2" not in snap:
            r_lo, r_sp = SENSITIVITY_PRESETS.get(sens, SENSITIVITY_PRESETS["balanced"])
            p_lo, p_hi = anchors_from_baseline_and_sensitivity(float(snap.get("baseline_uv2") or self.base_uv2), r_lo, r_sp)
            ri_u, ro_u = ring_band_uv2(p_lo, p_hi)
            snap.setdefault("p_low_uv2", round(p_lo, 4))
            snap.setdefault("p_high_uv2", round(p_hi, 4))
            snap.setdefault("ring_in_uv2", round(ri_u, 4))
            snap.setdefault("ring_out_uv2", round(ro_u, 4))
        if warming_up:
            snap["ring_radius_norm"] = ANCHOR_LOW_RADIUS
            snap["ring_zone"] = "under"
        elif "ring_radius_norm" not in snap:
            a_cur = snap.get("alpha_uv2")
            if a_cur is None:
                if ch_mode == "posterior_mean" and all(isinstance(snap.get(k), (int, float)) for k in ("po7_uv2", "oz_uv2", "po8_uv2")):
                    a_cur = (float(snap["po7_uv2"]) + float(snap["oz_uv2"]) + float(snap["po8_uv2"])) / 3.0
                else:
                    a_cur = snap.get("oz_uv2")
            if isinstance(a_cur, (int, float)) and math.isfinite(float(a_cur)):
                r_norm = compute_normalized_radius(
                    float(a_cur),
                    float(snap.get("p_low_uv2") or self.base_uv2 * 0.72),
                    float(snap.get("p_high_uv2") or self.base_uv2 * 2.8),
                )
            else:
                r_norm = ANCHOR_LOW_RADIUS
            snap["ring_radius_norm"] = round(r_norm, 4)
            snap["ring_zone"] = classify_ring_zone(r_norm)
        else:
            snap.setdefault("ring_zone", classify_ring_zone(float(snap.get("ring_radius_norm") or ANCHOR_LOW_RADIUS)))

        spec_snapshot = self.spectrogram_at(target_mono, channel_mode=ch_mode)

        ac_ptp = snap.get("posterior_ptp_uv")
        raw_ptp = snap.get("raw_ptp_uv")
        ac_ptp_source = "recorded" if ac_ptp is not None else "bandpass_1_40hz"
        if ac_ptp is None or raw_ptp is None:
            fb_ac, fb_raw, fb_src = self._window_ptp_uv(sample_idx, ch_mode)
            if ac_ptp is None:
                ac_ptp = fb_ac
                ac_ptp_source = fb_src
            if raw_ptp is None:
                raw_ptp = fb_raw

        cal_progress: Optional[float] = None
        cal_remaining_s: float = 0.0
        cal_detail: str = ""
        active_cal: Optional[tuple[float, float, float, float, str]] = None
        for iv in self.cal_intervals:
            if iv[0] <= target_mono < iv[1]:
                active_cal = iv
                break
        if active_cal is None and str(snap.get("state")) == "calibrating" and self.cal_intervals:
            for iv in self.cal_intervals:
                if abs(target_mono - iv[0]) <= iv[2] + 1.0 and target_mono <= iv[1] + 0.15:
                    active_cal = iv
                    break

        if active_cal is not None or str(snap.get("state")) == "calibrating":
            if active_cal is not None:
                c_start, c_end, c_dur, c_excl, c_ch = active_cal
                cal_progress = max(0.0, min(1.0, (target_mono - c_start) / max(c_dur, 1e-3)))
                cal_remaining_s = max(0.0, c_end - target_mono)
            else:
                c_start = self.start_mono_s
                c_excl = 2.0
                c_ch = ch_mode
                cal_progress = max(0.0, min(1.0, t_clamped / CALIBRATION_DURATION_S))
                cal_remaining_s = max(0.0, CALIBRATION_DURATION_S - t_clamped)

            lo_pos = bisect.bisect_left(self.alpha_monos, c_start + c_excl)
            hi_pos = bisect.bisect_right(self.alpha_monos, target_mono)
            if hi_pos > lo_pos:
                vals = [
                    (self.alpha_ests[k].oz_uv2 if c_ch == "oz" else self.alpha_ests[k].composite_uv2)
                    for k in range(lo_pos, hi_pos)
                ]
                col_n = len(vals)
                live_med = float(np.median(np.asarray(vals, dtype=np.float64)))
                cal_detail = (
                    f"Collected: {col_n} est · Live median: {live_med:.1f} µV² · "
                    f"Buffer: {buf_fill}/500"
                )
            elif bt_resets >= 3:
                cal_detail = (
                    f"BT dropout resets ({bt_resets}x) — disconnect Bluetooth "
                    "headphones (AirPods) for clean 2.0 s alpha windows"
                )
            elif buf_fill < 500:
                cal_detail = f"Warming up {buf_fill}/500 (BT resets: {bt_resets})"
            elif not bool(snap.get("signal_ok", True)) and snap.get("pause_reason"):
                cal_detail = f"Signal: {snap.get('pause_reason')}"
            else:
                cal_detail = f"Stabilizing initial 2.0 s · Buffer: {buf_fill}/500"

        return {
            "t_rel_s": t_clamped,
            "target_mono_s": target_mono,
            "sample_index": sample_idx,
            "sample_idx": sample_idx,
            "snapshot": snap,
            "state": str(snap.get("state", "idle")),
            "score": int(snap.get("score", 0)),
            "best_score": int(snap.get("best_score", 0)),
            "round_index": int(snap.get("round_index", 0)),
            "boost_u": float(snap.get("boost_u") or 0.0),
            "oz_uv2": snap.get("oz_uv2"),
            "po7_uv2": snap.get("po7_uv2"),
            "po8_uv2": snap.get("po8_uv2"),
            "baseline_uv2": float(snap.get("baseline_uv2") or self.base_uv2),
            "target_uv2": float(snap.get("target_uv2") or self.target_uv2),
            "channel_mode": ch_mode,
            "guard_mode": g_mode,
            "sensitivity": sens,
            "signal_ok": bool(snap.get("signal_ok", True)),
            "artifact_paused": str(snap.get("state")) == "artifact_pause",
            "artifact_reason": str(snap.get("pause_reason") or ""),
            "buffer_fill": buf_fill,
            "dropout_resets": bt_resets,
            "val1_pct": val1_pct,
            "ac_ptp_uv": ac_ptp,
            "ac_ptp_source": ac_ptp_source,
            "raw_ptp_uv": raw_ptp,
            "warming_up": warming_up,
            "status_text": status_text,
            "calibrating": cal_progress is not None,
            "calibrating_progress": cal_progress,
            "calibrating_remaining_s": cal_remaining_s,
            "calibrating_detail": cal_detail,
            "spectrogram": spec_snapshot,
            "protocol_runs": self.protocol_run_store.runs,
        }


class _HostReplayBridge:
    """Bind/unbind Doodle Jump replay playhead/pause/EOF to host `viewer.gteg_importer`."""

    def __init__(self) -> None:
        self.importer: Any = None
        self.bound: bool = False
        self._slots: tuple[tuple[str, Any], ...] = ()

    def bind(
        self,
        viewer: Any,
        target_path: Optional[Path],
        *,
        on_position: Any,
        on_pause: Any,
        on_loop_reset: Any,
    ) -> tuple[bool, Optional[bool], Optional[int]]:
        self.unbind()
        importer = getattr(viewer, "gteg_importer", None) if viewer is not None else None
        if importer is None or not bool(getattr(importer, "is_active", False)):
            return False, None, None
        imp_path = getattr(importer, "current_path", None)
        if target_path is not None and imp_path is not None:
            try:
                if Path(target_path).resolve() != Path(imp_path).resolve():
                    return False, None, None
            except OSError:
                pass
        slots = (
            ("replayPositionChanged", on_position),
            ("replayPauseChanged", on_pause),
            ("replayLoopReset", on_loop_reset),
        )
        for sig_name, slot in slots:
            sig = getattr(importer, sig_name, None)
            if sig is not None and callable(getattr(sig, "connect", None)):
                try:
                    sig.connect(slot)
                except Exception:  # noqa: BLE001
                    pass
        self.importer = importer
        self.bound = True
        self._slots = slots
        freeze_w = getattr(viewer, "freeze", None)
        frozen = bool(freeze_w.isChecked()) if (freeze_w is not None and callable(getattr(freeze_w, "isChecked", None))) else False
        pos_s = getattr(importer, "position_sample", None)
        return True, frozen, (int(pos_s) if isinstance(pos_s, int) and not isinstance(pos_s, bool) else None)

    def unbind(self) -> None:
        imp, slots = self.importer, self._slots
        self.importer = None
        self.bound = False
        self._slots = ()
        if imp is None:
            return
        for sig_name, slot in slots:
            sig = getattr(imp, sig_name, None)
            if sig is not None and callable(getattr(sig, "disconnect", None)):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass


def format_debug_telemetry_line(
    ts: str,
    *,
    rx_samples: int,
    val1: Optional[float],
    est: Any,
    st: Any,
    engine: Any,
    tracker: Any,
    calibrator: Any,
    rec_samples: int,
) -> str:
    """Format one 1 Hz `[TELEM]` diagnostic line for `debug_telemetry.log`."""
    val1_s = "nan" if val1 is None else f"{val1:.1f}"
    po7_s = "nan" if est is None or not math.isfinite(est.po7_uv2) else f"{est.po7_uv2:.2f}"
    oz_s = "nan" if est is None or not math.isfinite(est.oz_uv2) else f"{est.oz_uv2:.2f}"
    po8_s = "nan" if est is None or not math.isfinite(est.po8_uv2) else f"{est.po8_uv2:.2f}"
    ac_ptp_s = "nan" if st is None or st.posterior_ptp_uv is None else f"{st.posterior_ptp_uv:.1f}"
    raw_ptp_s = "nan" if st is None or st.raw_ptp_uv is None else f"{st.raw_ptp_uv:.1f}"
    accel_s = "nan" if st is None or st.accel_mag_g is None else f"{st.accel_mag_g:.2f}"
    sig_ok = st.signal_ok if st is not None else engine.signal_ok
    cat = st.category if st is not None else "ok"
    reason = (st.reason if st is not None else "").replace('"', "'")
    cal_med = calibrator.live_median_uv2
    cal_med_s = "None" if cal_med is None else f"{cal_med:.2f}"
    return (
        f"{ts} [TELEM] rx_samples={rx_samples} val1_pct={val1_s} "
        f"dropout_resets={tracker.bt_reset_count} buf={tracker.buffer_fill}/{tracker.win_samples} alpha_est_n={tracker.estimate_count} "
        f"po7/oz/po8_uv2={po7_s}/{oz_s}/{po8_s} ac_ptp_uv={ac_ptp_s} raw_ptp_uv={raw_ptp_s} accel_g={accel_s} "
        f"sig_ok={sig_ok} cat={cat} reason=\"{reason}\" "
        f"cal=(active={calibrator.active},clean={calibrator.clean_count},valid={calibrator.valid_count},med={cal_med_s}) "
        f"state={engine.state} boost={engine.boost_u:.2f} score={engine.score} rec_samples={rec_samples}\n"
    )


def make_doodle_unmount_enricher(
    rec_ctrl: Any,
    payload: dict[str, Any],
    game_manifest: dict[str, Any],
    *,
    on_enriched: Optional[Callable[[Path], None]] = None,
    on_exhausted: Optional[Callable[[], None]] = None,
) -> Callable[[Optional[Path | str]], Optional[Path]]:
    """Create a thread-safe pure-Python one-shot enricher surviving unmount & save retries."""
    pay_p = copy.deepcopy(dict(payload))
    pay_m = copy.deepcopy(dict(game_manifest))
    rc_ref = weakref.ref(rec_ctrl) if rec_ctrl is not None else None
    lock = threading.Lock()
    done = [False]

    def _notify_exhausted() -> None:
        if callable(on_exhausted):
            try:
                on_exhausted()
            except Exception:  # noqa: BLE001
                pass

    def _cleanup() -> None:
        rc = rc_ref() if rc_ref is not None else None
        if rc is None:
            return
        unreg = getattr(rc, "unregister_post_save_enricher", None)
        if callable(unreg):
            try:
                unreg(_run_once)
            except Exception:  # noqa: BLE001
                pass
        for sig_name, slot in (("recordingStarted", _cancel), ("settled", _on_settled)):
            if hasattr(rc, sig_name):
                try:
                    getattr(rc, sig_name).disconnect(slot)
                except (RuntimeError, TypeError):
                    pass

    def _cancel(*_a: Any) -> None:
        just_exhausted = False
        with lock:
            if not done[0]:
                done[0] = True
                just_exhausted = True
        _cleanup()
        if just_exhausted:
            _notify_exhausted()

    def _on_settled(ok: bool) -> None:
        rc = rc_ref() if rc_ref is not None else None
        rec = getattr(rc, "recorder", None) if rc is not None else None
        still_pending = bool(rec is not None and getattr(rec, "pending", False))
        if bool(ok) or not still_pending:
            _cancel()

    def _run_once(saved_path: Optional[Path | str]) -> Optional[Path]:
        with lock:
            if done[0]:
                return Path(saved_path) if saved_path is not None else None
            done[0] = True
        _cleanup()
        _notify_exhausted()
        if saved_path is None:
            return None
        target = Path(saved_path)
        if not target.is_file():
            return target
        out_p = enrich_gteg_with_game_session(target, pay_p, game_manifest=pay_m)
        if callable(on_enriched):
            on_enriched(out_p)
        return out_p

    if rec_ctrl is not None and callable(getattr(rec_ctrl, "register_post_save_enricher", None)):
        rec_ctrl.register_post_save_enricher(_run_once)
        for sig_name, slot in (("recordingStarted", _cancel), ("settled", _on_settled)):
            if hasattr(rec_ctrl, sig_name):
                try:
                    getattr(rec_ctrl, sig_name).connect(slot)
                except Exception:  # noqa: BLE001
                    pass
    return _run_once


def install_legacy_deferred_stop(
    recorder: Any,
    orig_stop: Any,
    payload: dict[str, Any],
    game_manifest: dict[str, Any],
    *,
    on_enriched: Optional[Callable[[Path], None]] = None,
) -> None:
    """Install a retry-safe fallback wrapper on ``recorder.stop`` when ``RecordControl`` is absent."""
    runner = make_doodle_unmount_enricher(None, payload, game_manifest, on_enriched=on_enriched)

    def _deferred_stop(path: Any = None, *, overwrite: bool = False, **kw: Any) -> Optional[Path]:
        try:
            saved = orig_stop(path=path, overwrite=overwrite, **kw)
        except TypeError as exc:
            if "end_reason" not in str(exc):
                raise
            saved = orig_stop(path=path, overwrite=overwrite)
        if getattr(recorder, "stop", None) is _deferred_stop:
            recorder.stop = orig_stop
        if saved is not None and Path(saved).is_file():
            return runner(saved)
        return saved

    recorder.stop = _deferred_stop


def iter_menu_actions(menu: Any) -> Iterator[Any]:
    """Yield direct and nested submenu `QAction`s under ``menu`` without infinite cycles."""
    visited: set[int] = set()

    def _walk(m: Any) -> Iterator[Any]:
        if m is None or id(m) in visited:
            return
        visited.add(id(m))
        for act in m.actions():
            yield act
            sub = act.menu()
            if sub is not None:
                yield from _walk(sub)

    yield from _walk(menu)


def flush_buffer_raw_listeners(buffer: Any, timeout: float = 2.0) -> None:
    """Flush queued raw-listener frames on ``buffer`` before plugin detach/unload."""
    flush_fn = getattr(buffer, "flush_raw_listeners", None) if buffer is not None else None
    if not callable(flush_fn):
        return
    try:
        flush_fn(timeout=timeout)
    except TypeError:
        try:
            flush_fn()
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass


ArchiveReplayTimeline = _ArchiveTimeline

__all__ = [
    "ArchiveReplayTimeline",
    "_ArchiveTimeline",
    "_HostReplayBridge",
    "flush_buffer_raw_listeners",
    "format_debug_telemetry_line",
    "install_legacy_deferred_stop",
    "iter_menu_actions",
    "make_doodle_unmount_enricher",
]
