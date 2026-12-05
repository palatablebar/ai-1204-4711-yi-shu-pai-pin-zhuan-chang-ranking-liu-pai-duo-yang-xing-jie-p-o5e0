"""Service facade for M1 collector_signal."""

from __future__ import annotations

from auction_lot_rank.collector_signal.contracts import (
    CollectorBidEvent,
    CollectorFeatureVector,
    CollectorProfileRecord,
)
from auction_lot_rank.collector_signal.pit_profiler import build_pit_feature_vector
from auction_lot_rank.core.auction_store import AuctionStore


class CollectorSignalService:
    """Loads collector profile & Point-in-Time history from SQLite and builds signal vectors."""

    def __init__(self, store: AuctionStore) -> None:
        self._store = store

    def resolve_collector_signals(
        self,
        collector_id: str,
        request_ts: int,
        *,
        audit_future_leakage: bool = True,
    ) -> CollectorFeatureVector:
        raw_profile = self._store.get_collector(collector_id)
        if raw_profile is None:
            raise KeyError(f"Collector profile not found: {collector_id}")
        profile = CollectorProfileRecord.from_dict(raw_profile)
        pit_rows = self._store.fetch_bid_events(collector_id, up_to_ts=request_ts)
        events = [CollectorBidEvent.from_dict(row) for row in pit_rows]
        future_dropped = (
            self._store.count_future_bid_events(collector_id, request_ts)
            if audit_future_leakage
            else 0
        )
        return build_pit_feature_vector(
            profile=profile,
            raw_events=events,
            request_ts=request_ts,
            extra_future_dropped=future_dropped,
        )

    def resolve_from_memory(
        self,
        profile: CollectorProfileRecord,
        events: list[CollectorBidEvent],
        request_ts: int,
    ) -> CollectorFeatureVector:
        return build_pit_feature_vector(
            profile=profile,
            raw_events=events,
            request_ts=request_ts,
            extra_future_dropped=0,
        )
