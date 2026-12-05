"""Service facade for M2 closing_urgency."""

from __future__ import annotations

from auction_lot_rank.closing_urgency.contracts import (
    AuctionLotRecord,
    LotUrgencyAssessment,
    SessionScheduleRecord,
    UrgencyBandRule,
    UrgencyEvaluationBatch,
)
from auction_lot_rank.closing_urgency.countdown_window import (
    DEFAULT_URGENCY_BANDS,
    detect_session_window_conflicts,
    evaluate_lot_urgency,
    validate_half_open_bands,
)
from auction_lot_rank.core.auction_store import AuctionStore


class ClosingUrgencyService:
    """Evaluates active auction sessions, schedule conflicts, and closing-urgency tiers."""

    def __init__(self, store: AuctionStore) -> None:
        self._store = store

    def _load_bands(self) -> list[UrgencyBandRule]:
        policy = self._store.get_policy()
        raw_bands = policy.get("urgency_bands")
        if not raw_bands:
            return list(DEFAULT_URGENCY_BANDS)
        return validate_half_open_bands([UrgencyBandRule.from_dict(item) for item in raw_bands])

    def evaluate_catalog_urgency(self, request_ts: int) -> UrgencyEvaluationBatch:
        raw_sessions = self._store.list_sessions()
        sessions = {
            row["session_id"]: SessionScheduleRecord.from_dict(row)
            for row in raw_sessions
        }
        conflicts = detect_session_window_conflicts(sessions.values())
        conflicted_ids = {c.session_a for c in conflicts} | {c.session_b for c in conflicts}
        bands = self._load_bands()
        raw_lots = self._store.list_lots()

        active: list[LotUrgencyAssessment] = []
        evicted: list[LotUrgencyAssessment] = []
        for raw_lot in raw_lots:
            lot = AuctionLotRecord.from_dict(raw_lot)
            assessment = evaluate_lot_urgency(
                lot=lot,
                session=sessions.get(lot.session_id),
                request_ts=request_ts,
                bands=bands,
                conflicted_sessions=conflicted_ids,
            )
            if assessment.is_active:
                active.append(assessment)
            else:
                evicted.append(assessment)

        active.sort(key=lambda item: (-item.urgency_score, item.remaining_seconds, item.lot.lot_id))
        evicted.sort(key=lambda item: (item.lot.lot_id,))
        return UrgencyEvaluationBatch(
            request_ts=int(request_ts),
            state_digest=self._store.compute_live_state_digest(),
            sessions=sessions,
            active_assessments=active,
            evicted_assessments=evicted,
            window_conflicts=conflicts,
        )
