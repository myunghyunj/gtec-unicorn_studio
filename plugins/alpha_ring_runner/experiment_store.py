"""Multi-participant `Without Aid` vs. `With Aid` 1-minute distance store, stats & export.

Pure Python + NumPy (`0` Qt imports) with atomic CSV/JSON export, CSV formula-injection
sanitization, and strict RFC-8259 `.gteg` manifest serialization.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Optional

import numpy as np

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2] / "src", _HERE.parents[2]):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from gteg_format import sanitize_for_json  # noqa: E402

if __package__:
    from .engine import RingCalibrationResult, TrialRunSummary
else:
    from engine import RingCalibrationResult, TrialRunSummary  # type: ignore[no-redef]


_CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def _safe_csv_text(text: str) -> str:
    s = str(text)
    if s.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + s
    return s


def _atomic_write_utf8(target: Path, content: str) -> Path:
    dest = Path(target).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


@dataclass
class ParticipantRecord:
    """Paired `Without Aid` and `With Aid` 1-minute trial record for one participant."""

    participant_id: str
    calibration: Optional[RingCalibrationResult] = None
    without_aid: Optional[TrialRunSummary] = None
    with_aid: Optional[TrialRunSummary] = None
    warmup_count: int = 0
    last_warmup: Optional[TrialRunSummary] = None

    @property
    def is_paired(self) -> bool:
        return self.without_aid is not None and self.with_aid is not None

    @property
    def delta_distance_m(self) -> Optional[float]:
        if self.without_aid is None or self.with_aid is None:
            return None
        return float(self.with_aid.distance_m - self.without_aid.distance_m)

    @property
    def delta_distance_pct(self) -> Optional[float]:
        if self.without_aid is None or self.with_aid is None:
            return None
        base = max(1e-6, float(self.without_aid.distance_m))
        return 100.0 * float(self.with_aid.distance_m - self.without_aid.distance_m) / base

    @property
    def delta_in_zone_pct(self) -> Optional[float]:
        if self.without_aid is None or self.with_aid is None:
            return None
        return float(self.with_aid.in_zone_pct - self.without_aid.in_zone_pct)

    @property
    def delta_boost_pulses(self) -> Optional[int]:
        if self.without_aid is None or self.with_aid is None:
            return None
        return int(self.with_aid.boost_pulse_count - self.without_aid.boost_pulse_count)

    def to_dict(self) -> dict[str, Any]:
        d_m = self.delta_distance_m
        d_pct = self.delta_distance_pct
        d_zone = self.delta_in_zone_pct
        return {
            "participant_id": self.participant_id,
            "is_paired": self.is_paired,
            "warmup_count": int(self.warmup_count),
            "calibration": self.calibration.to_dict() if self.calibration is not None else None,
            "without_aid": self.without_aid.to_dict() if self.without_aid is not None else None,
            "with_aid": self.with_aid.to_dict() if self.with_aid is not None else None,
            "delta_distance_m": None if d_m is None else round(d_m, 3),
            "delta_distance_pct": None if d_pct is None else round(d_pct, 2),
            "delta_in_zone_pct": None if d_zone is None else round(d_zone, 2),
            "delta_boost_pulses": self.delta_boost_pulses,
        }


@dataclass(frozen=True)
class GroupComparisonStats:
    """Group-level summary comparing everyone's 1-minute `Without Aid` vs. `With Aid` runs."""

    n_participants: int
    n_paired: int
    n_improved: int
    mean_without_aid_m: Optional[float]
    sd_without_aid_m: Optional[float]
    mean_with_aid_m: Optional[float]
    sd_with_aid_m: Optional[float]
    mean_delta_m: Optional[float]
    sd_delta_m: Optional[float]
    mean_delta_pct: Optional[float]
    mean_in_zone_without_pct: Optional[float]
    mean_in_zone_with_pct: Optional[float]
    mean_pulses_without: Optional[float]
    mean_pulses_with: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        def _r(val: Optional[float], ndigits: int = 3) -> Optional[float]:
            return None if val is None or not math.isfinite(val) else round(float(val), ndigits)

        return {
            "n_participants": int(self.n_participants),
            "n_paired": int(self.n_paired),
            "n_improved": int(self.n_improved),
            "mean_without_aid_m": _r(self.mean_without_aid_m, 3),
            "sd_without_aid_m": _r(self.sd_without_aid_m, 3),
            "mean_with_aid_m": _r(self.mean_with_aid_m, 3),
            "sd_with_aid_m": _r(self.sd_with_aid_m, 3),
            "mean_delta_m": _r(self.mean_delta_m, 3),
            "sd_delta_m": _r(self.sd_delta_m, 3),
            "mean_delta_pct": _r(self.mean_delta_pct, 2),
            "mean_in_zone_without_pct": _r(self.mean_in_zone_without_pct, 2),
            "mean_in_zone_with_pct": _r(self.mean_in_zone_with_pct, 2),
            "mean_pulses_without": _r(self.mean_pulses_without, 2),
            "mean_pulses_with": _r(self.mean_pulses_with, 2),
        }


def _mean_and_sd(values: list[float]) -> tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return mean_val, sd_val


class ExperimentStore:
    """In-memory multi-participant roster & paired `Without Aid` / `With Aid` comparison store."""

    CSV_COLUMNS: tuple[str, ...] = (
        "participant_id",
        "is_paired",
        "channel_mode",
        "boost_mode",
        "p_low_uv2",
        "p_high_uv2",
        "without_aid_distance_m",
        "with_aid_distance_m",
        "delta_distance_m",
        "delta_distance_pct",
        "without_aid_in_zone_pct",
        "with_aid_in_zone_pct",
        "without_aid_boost_pulses",
        "with_aid_boost_pulses",
        "without_aid_overshoot_pct",
        "with_aid_overshoot_pct",
        "without_aid_hold_s",
        "with_aid_hold_s",
        "warmup_count",
    )

    def __init__(self, initial_participants: tuple[str, ...] = ("P1",)) -> None:
        self._records: dict[str, ParticipantRecord] = {}
        self._order: list[str] = []
        for pid in initial_participants:
            self.ensure_participant(pid)
        if not self._order:
            self.ensure_participant("P1")

    @staticmethod
    def normalize_participant_id(raw: str) -> str:
        cleaned = re.sub(r"\s+", " ", str(raw or "").strip())
        return cleaned[:32] if cleaned else "P1"

    @property
    def participant_ids(self) -> tuple[str, ...]:
        return tuple(self._order)

    @property
    def records(self) -> tuple[ParticipantRecord, ...]:
        return tuple(self._records[pid] for pid in self._order)

    def get_record(self, participant_id: str) -> Optional[ParticipantRecord]:
        pid = self.normalize_participant_id(participant_id)
        return self._records.get(pid)

    def ensure_participant(self, participant_id: str) -> ParticipantRecord:
        pid = self.normalize_participant_id(participant_id)
        rec = self._records.get(pid)
        if rec is None:
            rec = ParticipantRecord(participant_id=pid)
            self._records[pid] = rec
            self._order.append(pid)
        return rec

    def add_next_participant(self) -> ParticipantRecord:
        idx = len(self._order) + 1
        while f"P{idx}" in self._records:
            idx += 1
        return self.ensure_participant(f"P{idx}")

    def record_calibration(self, participant_id: str, result: RingCalibrationResult) -> ParticipantRecord:
        rec = self.ensure_participant(participant_id)
        rec.calibration = result
        return rec

    def record_trial(self, summary: TrialRunSummary) -> ParticipantRecord:
        rec = self.ensure_participant(summary.participant_id)
        if summary.condition == "warmup":
            rec.warmup_count += 1
            rec.last_warmup = summary
        elif summary.condition == "without_aid":
            rec.without_aid = summary
        elif summary.condition == "with_aid":
            rec.with_aid = summary
        else:
            raise ValueError(f"Unsupported trial condition: {summary.condition!r}")
        return rec

    def clear(self) -> None:
        self._records.clear()
        self._order.clear()
        self.ensure_participant("P1")

    def compute_group_stats(self) -> GroupComparisonStats:
        paired = [self._records[pid] for pid in self._order if self._records[pid].is_paired]
        wo_m = [float(r.without_aid.distance_m) for r in paired if r.without_aid is not None]
        wi_m = [float(r.with_aid.distance_m) for r in paired if r.with_aid is not None]
        deltas_m = [float(r.delta_distance_m) for r in paired if r.delta_distance_m is not None]
        deltas_pct = [float(r.delta_distance_pct) for r in paired if r.delta_distance_pct is not None]
        wo_zone = [float(r.without_aid.in_zone_pct) for r in paired if r.without_aid is not None]
        wi_zone = [float(r.with_aid.in_zone_pct) for r in paired if r.with_aid is not None]
        wo_pulses = [float(r.without_aid.boost_pulse_count) for r in paired if r.without_aid is not None]
        wi_pulses = [float(r.with_aid.boost_pulse_count) for r in paired if r.with_aid is not None]

        m_wo, sd_wo = _mean_and_sd(wo_m)
        m_wi, sd_wi = _mean_and_sd(wi_m)
        m_dm, sd_dm = _mean_and_sd(deltas_m)
        m_dpct, _ = _mean_and_sd(deltas_pct)
        m_z_wo, _ = _mean_and_sd(wo_zone)
        m_z_wi, _ = _mean_and_sd(wi_zone)
        m_p_wo, _ = _mean_and_sd(wo_pulses)
        m_p_wi, _ = _mean_and_sd(wi_pulses)
        n_imp = sum(1 for d in deltas_m if d > 0.0)

        return GroupComparisonStats(
            n_participants=len(self._order),
            n_paired=len(paired),
            n_improved=n_imp,
            mean_without_aid_m=m_wo,
            sd_without_aid_m=sd_wo,
            mean_with_aid_m=m_wi,
            sd_with_aid_m=sd_wi,
            mean_delta_m=m_dm,
            sd_delta_m=sd_dm,
            mean_delta_pct=m_dpct,
            mean_in_zone_without_pct=m_z_wo,
            mean_in_zone_with_pct=m_z_wi,
            mean_pulses_without=m_p_wo,
            mean_pulses_with=m_p_wi,
        )

    def to_csv_string(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(self.CSV_COLUMNS)
        for rec in self.records:
            wo = rec.without_aid
            wi = rec.with_aid
            ref = wi or wo
            cal = rec.calibration
            p_low = cal.p_low_uv2 if cal is not None else (ref.p_low_uv2 if ref is not None else None)
            p_high = cal.p_high_uv2 if cal is not None else (ref.p_high_uv2 if ref is not None else None)
            ch_mode = cal.channel_mode if cal is not None else (ref.channel_mode if ref is not None else "")
            b_mode = ref.boost_mode if ref is not None else ""
            writer.writerow([
                _safe_csv_text(rec.participant_id),
                "true" if rec.is_paired else "false",
                ch_mode,
                b_mode,
                "" if p_low is None else f"{p_low:.4f}",
                "" if p_high is None else f"{p_high:.4f}",
                "" if wo is None else f"{wo.distance_m:.3f}",
                "" if wi is None else f"{wi.distance_m:.3f}",
                "" if rec.delta_distance_m is None else f"{rec.delta_distance_m:.3f}",
                "" if rec.delta_distance_pct is None else f"{rec.delta_distance_pct:.2f}",
                "" if wo is None else f"{wo.in_zone_pct:.2f}",
                "" if wi is None else f"{wi.in_zone_pct:.2f}",
                "" if wo is None else str(wo.boost_pulse_count),
                "" if wi is None else str(wi.boost_pulse_count),
                "" if wo is None else f"{wo.overshoot_pct:.2f}",
                "" if wi is None else f"{wi.overshoot_pct:.2f}",
                "" if wo is None else f"{wo.hold_duration_s:.3f}",
                "" if wi is None else f"{wi.hold_duration_s:.3f}",
                str(rec.warmup_count),
            ])
        return buf.getvalue()

    def export_csv(self, path: Path | str) -> Path:
        return _atomic_write_utf8(Path(path), self.to_csv_string())

    def to_manifest_payload(
        self,
        *,
        active_participant_id: str = "P1",
        channel_mode: str = "oz",
        boost_mode: str = "pulse",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "plugin_id": "alpha_ring_runner",
            "schema_version": "1.2.0",
            "active_participant_id": self.normalize_participant_id(active_participant_id),
            "channel_mode": str(channel_mode),
            "boost_mode": str(boost_mode),
            "group_comparison": self.compute_group_stats().to_dict(),
            "participants": [rec.to_dict() for rec in self.records],
        }
        if extra:
            payload.update(extra)
        return sanitize_for_json(payload)

    def export_json(
        self,
        path: Path | str,
        *,
        active_participant_id: str = "P1",
        channel_mode: str = "oz",
        boost_mode: str = "pulse",
    ) -> Path:
        payload = self.to_manifest_payload(
            active_participant_id=active_participant_id,
            channel_mode=channel_mode,
            boost_mode=boost_mode,
        )
        text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
        return _atomic_write_utf8(Path(path), text)


__all__ = [
    "ExperimentStore",
    "GroupComparisonStats",
    "ParticipantRecord",
]
