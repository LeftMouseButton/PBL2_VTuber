from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class WeightConfig:
    # Recency
    half_life_days: float = 180.0
    # Duration soft cap
    soft_cap_seconds: float = 5.0 * 3600.0  # 5 hours


def recency_weight(now_utc: datetime, when_utc: datetime, half_life_days: float) -> float:
    """
    Exponential decay with half-life:
      w = 2^(-age / half_life)
    """
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    if when_utc.tzinfo is None:
        when_utc = when_utc.replace(tzinfo=timezone.utc)

    age_seconds = (now_utc - when_utc).total_seconds()
    if age_seconds <= 0:
        return 1.0
    age_days = age_seconds / (24.0 * 3600.0)
    return 2.0 ** (-age_days / half_life_days)


def softcap_duration(seconds: float, cap: float) -> float:
    """
    Soft-cap after cap seconds.

    - If d <= cap: eff = d
    - If d > cap: eff = cap * (1 + log1p((d-cap)/cap))

    So it continues to increase, but slowly, preventing a marathon stream
    from dominating.
    """
    if seconds <= 0:
        return 0.0
    if seconds <= cap:
        return float(seconds)
    x = (seconds - cap) / cap
    return float(cap) * (1.0 + math.log1p(x))


def stream_edge_weight(
    *,
    now_utc: datetime,
    start_utc: datetime,
    duration_seconds: float,
    cfg: WeightConfig,
) -> float:
    r = recency_weight(now_utc, start_utc, cfg.half_life_days)
    d = softcap_duration(duration_seconds, cfg.soft_cap_seconds)
    # Weight is multiplicative: recent + long matters more
    return r * d
