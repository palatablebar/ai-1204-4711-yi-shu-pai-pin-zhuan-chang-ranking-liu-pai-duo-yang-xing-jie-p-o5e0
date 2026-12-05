"""Service facade for M6 reserve_guard with versioned cache invalidation."""

from __future__ import annotations

from typing import Mapping

from auction_lot_rank.closing_urgency.contracts import SessionScheduleRecord
from auction_lot_rank.collector_signal.contracts import CollectorFeatureVector
from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.reserve_guard.contracts import (
    GuardedCatalogResult,
    ReserveGuardConfig,
)
from auction_lot_rank.reserve_guard.quota_allocator import (
    allocate_largest_remainder_quotas,
    enforce_reserve_guard_and_quotas,
)
from auction_lot_rank.school_mmr.contracts import SchoolMmrBatch


class ReserveGuardService:
    """Enforces reserve guardrails, largest-remainder quotas, and digest-checked caching (TRAP-54)."""

    def __init__(self, store: AuctionStore) -> None:
        self._store = store

    def _load_config(self) -> tuple[ReserveGuardConfig, int]:
        policy = self._store.get_policy()
        cfg = ReserveGuardConfig.from_dict(policy.get("reserve_guard_config"))
        slot_limit = int(policy.get("display_slot_limit", 10))
        return cfg, slot_limit

    @staticmethod
    def build_cache_key(collector_id: str, request_ts: int, slot_limit: int) -> str:
        return f"rerank:{collector_id}:{int(request_ts)}:{int(slot_limit)}"

    def apply_guard_and_quotas(
        self,
        collector: CollectorFeatureVector,
        sessions: Mapping[str, SessionScheduleRecord],
        mmr_batch: SchoolMmrBatch,
        *,
        slot_limit: int | None = None,
        use_cache: bool = True,
        config_override: ReserveGuardConfig | None = None,
    ) -> GuardedCatalogResult:
        cfg, default_slots = self._load_config()
        if config_override is not None:
            cfg = config_override
        target_slots = int(slot_limit) if slot_limit is not None else default_slots
        live_digest = self._store.compute_live_state_digest()
        cache_key = self.build_cache_key(collector.collector_id, mmr_batch.request_ts, target_slots)

        stale_rejected = False
        prev_digest: str | None = None
        cache_status = "MISS_COMPUTED"

        if use_cache:
            cached = self._store.read_rerank_cache(cache_key)
            if cached is not None:
                if cached["status"] == "FRESH" and cached["state_digest"] == live_digest:
                    return GuardedCatalogResult.from_cached_payload(
                        cached["payload"],
                        cache_status="HIT",
                        stale_cache_rejected=False,
                        previous_cached_digest=cached["state_digest"],
                    )
                stale_rejected = True
                prev_digest = str(cached["state_digest"])
                cache_status = "STALE_RECOMPUTED"

        result = enforce_reserve_guard_and_quotas(
            collector=collector,
            sessions=sessions,
            mmr_batch=mmr_batch,
            requested_slots=target_slots,
            config=cfg,
            cache_status=cache_status,
            stale_cache_rejected=stale_rejected,
            previous_cached_digest=prev_digest,
        )
        if use_cache:
            self._store.write_rerank_cache(
                cache_key=cache_key,
                collector_id=collector.collector_id,
                request_ts=mmr_batch.request_ts,
                state_digest=live_digest,
                payload=result.to_dict(),
            )
        return result

    def preview_quota_split(
        self,
        total_slots: int,
        session_weights: Mapping[str, float],
    ) -> dict[str, object]:
        allocated, exact = allocate_largest_remainder_quotas(total_slots, session_weights)
        return {
            "total_slots": total_slots,
            "allocated_sum": sum(allocated.values()),
            "conserved": sum(allocated.values()) == total_slots,
            "allocated": allocated,
            "exact": {k: round(v, 6) for k, v in exact.items()},
        }
