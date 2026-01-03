from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


def parse_iso8601_z(dt_str: str) -> datetime:
    """
    Parse ISO8601 timestamps like:
      "2025-11-05T11:01:44.000Z"
    Returns timezone-aware UTC datetime.
    """
    # Handle trailing 'Z'
    if dt_str.endswith("Z"):
        dt_str = dt_str[:-1] + "+00:00"
    return datetime.fromisoformat(dt_str).astimezone(timezone.utc)


@dataclass(frozen=True)
class TimeBounds:
    min_dt: datetime
    max_dt: datetime


def find_dataset_time_bounds(streams: list[dict]) -> TimeBounds:
    """
    Streams are dicts with 'start_actual' ISO timestamp.
    """
    dts = [parse_iso8601_z(s["start_actual"]) for s in streams if s.get("start_actual")]
    if not dts:
        raise ValueError("No start_actual timestamps found in dataset.")
    return TimeBounds(min(dts), max(dts))
