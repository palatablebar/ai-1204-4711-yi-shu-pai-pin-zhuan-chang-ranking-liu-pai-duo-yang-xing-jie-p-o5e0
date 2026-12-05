"""Point-in-Time collector feature extraction and qualification evaluation engine."""

from __future__ import annotations

import math
from typing import Iterable

from auction_lot_rank.collector_signal.contracts import (
    TIER_MULTIPLIERS,
    CollectorBidEvent,
    CollectorFeatureVector,
    CollectorProfileRecord,
    CollectorQualification,
)


HALF_LIFE_SECONDS = 30.0 * 86400.0
PRIOR_WIN_ALPHA = 1.0
PRIOR_WIN_BETA = 2.0


def evaluate_qualification(profile: CollectorProfileRecord, request_ts: int) -> CollectorQualification:
    """Compute effective buying power and tenure strictly as of request_ts."""
    multiplier = TIER_MULTIPLIERS.get(profile.verified_tier, 0.75)
    base_power = min(profile.credit_limit_cny, profile.deposit_balance_cny * 2.5)
    effective_power = max(0.0, base_power * multiplier)
    tenure_sec = max(0, int(request_ts) - int(profile.registration_ts))
    tenure_days = tenure_sec / 86400.0
    is_eligible = profile.deposit_balance_cny > 0.0 and effective_power > 0.0 and tenure_sec >= 0
    return CollectorQualification(
        collector_id=profile.collector_id,
        verified_tier=profile.verified_tier,
        tier_multiplier=multiplier,
        effective_buying_power_cny=effective_power,
        is_bid_eligible=is_eligible,
        account_tenure_days=tenure_days,
    )


def filter_point_in_time_events(
    events: Iterable[CollectorBidEvent],
    request_ts: int,
) -> tuple[list[CollectorBidEvent], int]:
    """Strictly enforce event_ts <= request_ts to prevent future-data leakage (TRAP-42)."""
    valid_events: list[CollectorBidEvent] = []
    dropped_future = 0
    cutoff = int(request_ts)
    for evt in events:
        if evt.event_ts > cutoff:
            dropped_future += 1
            continue
        valid_events.append(evt)
    valid_events.sort(key=lambda item: (item.event_ts, item.event_id))
    return valid_events, dropped_future


def _recency_decay(event_ts: int, request_ts: int) -> float:
    age_sec = max(0.0, float(request_ts - event_ts))
    return math.exp(-math.log(2.0) * age_sec / HALF_LIFE_SECONDS)


def _normalize_weights(raw_weights: dict[str, float]) -> dict[str, float]:
    total = sum(v for v in raw_weights.values() if v > 0.0)
    if total <= 0.0:
        return {}
    return {key: val / total for key, val in sorted(raw_weights.items()) if val > 0.0}


def build_pit_feature_vector(
    profile: CollectorProfileRecord,
    raw_events: Iterable[CollectorBidEvent],
    request_ts: int,
    extra_future_dropped: int = 0,
) -> CollectorFeatureVector:
    """Assemble recency-weighted collector affinities and bidding stats strictly at request_ts."""
    qualification = evaluate_qualification(profile, request_ts)
    pit_events, inline_dropped = filter_point_in_time_events(raw_events, request_ts)
    total_dropped = inline_dropped + max(0, int(extra_future_dropped))

    school_scores: dict[str, float] = {school: 0.35 for school in profile.declared_schools}
    gallery_scores: dict[str, float] = {gallery: 0.30 for gallery in profile.preferred_galleries}

    bid_count = 0
    view_count = 0
    win_count = 0
    weighted_bid_sum = 0.0
    weighted_bid_denom = 0.0
    latest_ts: int | None = None

    for evt in pit_events:
        decay = _recency_decay(evt.event_ts, request_ts)
        latest_ts = evt.event_ts if latest_ts is None else max(latest_ts, evt.event_ts)
        if evt.event_type == "bid":
            bid_count += 1
            event_gain = 1.45 if evt.won else 1.0
            if evt.won:
                win_count += 1
            weighted_bid_sum += evt.amount_cny * decay
            weighted_bid_denom += decay
            school_scores[evt.school] = school_scores.get(evt.school, 0.0) + event_gain * decay
            gallery_scores[evt.gallery] = gallery_scores.get(evt.gallery, 0.0) + 0.85 * event_gain * decay
        else:
            view_count += 1
            school_scores[evt.school] = school_scores.get(evt.school, 0.0) + 0.35 * decay
            gallery_scores[evt.gallery] = gallery_scores.get(evt.gallery, 0.0) + 0.25 * decay

    pit_win_rate = (win_count + PRIOR_WIN_ALPHA) / (bid_count + PRIOR_WIN_ALPHA + PRIOR_WIN_BETA)
    total_actions = bid_count + view_count
    bid_to_view_ratio = (bid_count + 0.5) / (total_actions + 1.5)
    mean_bid_cny = (weighted_bid_sum / weighted_bid_denom) if weighted_bid_denom > 0.0 else (
        qualification.effective_buying_power_cny * 0.35
    )

    return CollectorFeatureVector(
        collector_id=profile.collector_id,
        request_ts=int(request_ts),
        qualification=qualification,
        pit_event_count=len(pit_events),
        pit_bid_count=bid_count,
        pit_win_rate=pit_win_rate,
        pit_bid_to_view_ratio=bid_to_view_ratio,
        pit_mean_bid_cny=mean_bid_cny,
        school_affinity=_normalize_weights(school_scores),
        gallery_affinity=_normalize_weights(gallery_scores),
        leaked_future_events_dropped=total_dropped,
        latest_pit_event_ts=latest_ts,
    )
