"""Half-open countdown urgency weighting and session schedule overlap engine."""

from __future__ import annotations

import math
from typing import Iterable

from auction_lot_rank.closing_urgency.contracts import (
    AuctionLotRecord,
    LotUrgencyAssessment,
    SessionScheduleRecord,
    UrgencyBandRule,
    WindowConflict,
)


DEFAULT_URGENCY_BANDS: tuple[UrgencyBandRule, ...] = (
    UrgencyBandRule(name="final_hammer", lower_sec=0, upper_sec=300, weight=1.85),
    UrgencyBandRule(name="closing_sprint", lower_sec=300, upper_sec=1800, weight=1.45),
    UrgencyBandRule(name="warming_floor", lower_sec=1800, upper_sec=7200, weight=1.15),
    UrgencyBandRule(name="catalog_preview", lower_sec=7200, upper_sec=864000, weight=1.00),
)


def validate_half_open_bands(bands: Iterable[UrgencyBandRule]) -> list[UrgencyBandRule]:
    """Sort and verify urgency intervals [lower_sec, upper_sec) are disjoint without double counting."""
    ordered = sorted(bands, key=lambda b: (b.lower_sec, b.upper_sec))
    if not ordered:
        return list(DEFAULT_URGENCY_BANDS)
    for idx in range(1, len(ordered)):
        prev = ordered[idx - 1]
        curr = ordered[idx]
        if curr.lower_sec < prev.upper_sec:
            raise ValueError(
                f"Overlapping urgency bands detected: {prev.name}[{prev.lower_sec},{prev.upper_sec}) "
                f"and {curr.name}[{curr.lower_sec},{curr.upper_sec})"
            )
    return ordered


def match_urgency_band(remaining_sec: int, bands: list[UrgencyBandRule]) -> UrgencyBandRule:
    """Assign remaining_sec > 0 to exactly one half-open band [lower_sec, upper_sec) (TRAP-23)."""
    for band in bands:
        if band.lower_sec <= remaining_sec < band.upper_sec:
            return band
    if remaining_sec >= bands[-1].upper_sec:
        return bands[-1]
    return bands[0]


def detect_session_window_conflicts(sessions: Iterable[SessionScheduleRecord]) -> list[WindowConflict]:
    """Detect overlapping active session windows [start, end) within the same venue hall (TRAP-25)."""
    by_hall: dict[str, list[SessionScheduleRecord]] = {}
    for sess in sessions:
        if sess.status != "ACTIVE":
            continue
        if sess.effective_end_ts <= sess.effective_start_ts:
            continue
        by_hall.setdefault(sess.venue_hall, []).append(sess)

    conflicts: list[WindowConflict] = []
    for hall in sorted(by_hall):
        hall_sessions = sorted(
            by_hall[hall],
            key=lambda s: (s.effective_start_ts, s.effective_end_ts, s.session_id),
        )
        for i in range(len(hall_sessions)):
            first = hall_sessions[i]
            for j in range(i + 1, len(hall_sessions)):
                second = hall_sessions[j]
                if second.effective_start_ts >= first.effective_end_ts:
                    break
                overlap_start = max(first.effective_start_ts, second.effective_start_ts)
                overlap_end = min(first.effective_end_ts, second.effective_end_ts)
                if overlap_end > overlap_start:
                    conflicts.append(
                        WindowConflict(
                            venue_hall=hall,
                            session_a=first.session_id,
                            session_b=second.session_id,
                            overlap_start_ts=overlap_start,
                            overlap_end_ts=overlap_end,
                            overlap_seconds=overlap_end - overlap_start,
                        )
                    )
    return conflicts


def evaluate_lot_urgency(
    lot: AuctionLotRecord,
    session: SessionScheduleRecord | None,
    request_ts: int,
    bands: list[UrgencyBandRule],
    conflicted_sessions: set[str],
) -> LotUrgencyAssessment:
    """Evaluate a lot under strict half-open window [open_ts, close_ts) semantics (TRAP-23)."""
    ts = int(request_ts)
    if session is None:
        return LotUrgencyAssessment(
            lot=lot,
            session_version=0,
            remaining_seconds=0,
            band_name="orphan_session",
            band_weight=0.0,
            urgency_score=0.0,
            is_active=False,
            eviction_reason="MISSING_SESSION",
            has_session_conflict=False,
        )

    has_conflict = session.session_id in conflicted_sessions
    if session.status != "ACTIVE":
        return LotUrgencyAssessment(
            lot=lot,
            session_version=session.version,
            remaining_seconds=max(0, lot.close_ts - ts),
            band_name="session_closed",
            band_weight=0.0,
            urgency_score=0.0,
            is_active=False,
            eviction_reason=f"SESSION_{session.status}",
            has_session_conflict=has_conflict,
        )

    if not (session.effective_start_ts <= ts < session.effective_end_ts):
        reason = "SESSION_NOT_OPEN" if ts < session.effective_start_ts else "SESSION_WINDOW_EXPIRED"
        return LotUrgencyAssessment(
            lot=lot,
            session_version=session.version,
            remaining_seconds=lot.close_ts - ts,
            band_name="session_out_of_window",
            band_weight=0.0,
            urgency_score=0.0,
            is_active=False,
            eviction_reason=reason,
            has_session_conflict=has_conflict,
        )

    if ts < lot.open_ts:
        return LotUrgencyAssessment(
            lot=lot,
            session_version=session.version,
            remaining_seconds=lot.close_ts - ts,
            band_name="not_opened",
            band_weight=0.0,
            urgency_score=0.0,
            is_active=False,
            eviction_reason="LOT_NOT_OPENED",
            has_session_conflict=has_conflict,
        )

    remaining = lot.close_ts - ts
    if remaining <= 0:
        return LotUrgencyAssessment(
            lot=lot,
            session_version=session.version,
            remaining_seconds=remaining,
            band_name="closed_evicted",
            band_weight=0.0,
            urgency_score=0.0,
            is_active=False,
            eviction_reason="LOT_CLOSED_EXACT_BOUNDARY" if remaining == 0 else "LOT_CLOSED_PAST",
            has_session_conflict=has_conflict,
        )

    band = match_urgency_band(remaining, bands)
    decay_boost = 1.0 + 0.40 * math.exp(-float(remaining) / 600.0)
    conflict_damp = 0.92 if has_conflict else 1.0
    urgency_score = band.weight * decay_boost * conflict_damp
    return LotUrgencyAssessment(
        lot=lot,
        session_version=session.version,
        remaining_seconds=remaining,
        band_name=band.name,
        band_weight=band.weight,
        urgency_score=urgency_score,
        is_active=True,
        eviction_reason=None,
        has_session_conflict=has_conflict,
    )
