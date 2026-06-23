"""
Feature engineering.

A deterministic, dependency-light feature builder. Categorical values are mapped
to fixed indices defined in `config`, guaranteeing that the feature vector produced
at inference time has exactly the same layout (and same one-hot positions) as the
one produced at training time. This avoids the classic train/serve skew you get
when fitting a OneHotEncoder on whatever happens to be in a given batch.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

import numpy as np

from app import config


def _safe_index(value: Any, vocab: tuple[str, ...]) -> int:
    """Return the index of `value` in `vocab`, or the last slot as an 'other' bucket."""
    try:
        return vocab.index(str(value))
    except ValueError:
        return len(vocab) - 1


def _onehot(value: Any, vocab: tuple[str, ...]) -> list[float]:
    vec = [0.0] * len(vocab)
    vec[_safe_index(value, vocab)] = 1.0
    return vec


def _parse_dt(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value), fmt)
        except ValueError:
            continue
    # Last resort: ISO parser
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _hour_of(value: Any) -> int:
    dt = _parse_dt(value)
    return dt.hour if dt else 12


def _is_peak(hour: int) -> float:
    in_morning = config.MORNING_PEAK[0] <= hour < config.MORNING_PEAK[1]
    in_evening = config.EVENING_PEAK[0] <= hour < config.EVENING_PEAK[1]
    return 1.0 if (in_morning or in_evening) else 0.0


def _duration_hours(event: Mapping[str, Any]) -> float:
    start = _parse_dt(event.get("start_datetime"))
    end = _parse_dt(event.get("end_datetime"))
    if start and end and end > start:
        return min((end - start).total_seconds() / 3600.0, 72.0)
    return 1.0  # sensible default for still-open / unknown-duration events


@dataclass(frozen=True)
class FeatureSpace:
    """Human-readable names for every column, in order. Useful for model explainability."""

    names: list[str]

    @property
    def dim(self) -> int:
        return len(self.names)


def build_feature_space() -> FeatureSpace:
    names: list[str] = []
    names += [f"event_type={v}" for v in config.EVENT_TYPES]
    names += [f"event_cause={v}" for v in config.EVENT_CAUSES]
    names += [f"priority={v}" for v in config.PRIORITIES]
    names += [f"veh_type={v}" for v in config.VEH_TYPES]
    names += [f"corridor={v}" for v in config.CORRIDORS]
    names += [f"zone={v}" for v in config.ZONES]
    names += [
        "requires_road_closure",
        "cause_severity",
        "priority_weight",
        "corridor_flow_multiplier",
        "hour_sin",
        "hour_cos",
        "is_peak",
        "duration_hours",
    ]
    return FeatureSpace(names=names)


FEATURE_SPACE: FeatureSpace = build_feature_space()


def featurize(event: Mapping[str, Any]) -> np.ndarray:
    """Convert a single raw event dict into a fixed-length float32 feature vector."""
    if not isinstance(event, Mapping):
        raise TypeError(f"event must be a mapping, got {type(event)!r}")

    hour = _hour_of(event.get("start_datetime") or event.get("created_date"))
    cause = str(event.get("event_cause", "vehicle_breakdown"))
    priority = str(event.get("priority", "Low"))
    corridor = str(event.get("corridor", "Non-corridor"))

    vec: list[float] = []
    vec += _onehot(event.get("event_type", "unplanned"), config.EVENT_TYPES)
    vec += _onehot(cause, config.EVENT_CAUSES)
    vec += _onehot(priority, config.PRIORITIES)
    vec += _onehot(event.get("veh_type", "na"), config.VEH_TYPES)
    vec += _onehot(corridor, config.CORRIDORS)
    vec += _onehot(event.get("zone", "Central"), config.ZONES)
    vec += [
        1.0 if bool(event.get("requires_road_closure", False)) else 0.0,
        config.CAUSE_SEVERITY.get(cause, 0.4),
        config.PRIORITY_WEIGHT.get(priority, 1.0),
        config.CORRIDOR_FLOW_MULTIPLIER.get(corridor, 0.8),
        float(np.sin(2 * np.pi * hour / 24.0)),
        float(np.cos(2 * np.pi * hour / 24.0)),
        _is_peak(hour),
        _duration_hours(event),
    ]
    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape[0] != FEATURE_SPACE.dim:
        raise RuntimeError(
            f"Feature width mismatch: built {arr.shape[0]}, expected {FEATURE_SPACE.dim}"
        )
    return arr


def featurize_batch(events: list[Mapping[str, Any]]) -> np.ndarray:
    """Vectorize a list of events into an (N, F) matrix."""
    if not events:
        return np.empty((0, FEATURE_SPACE.dim), dtype=np.float32)
    return np.vstack([featurize(e) for e in events])
