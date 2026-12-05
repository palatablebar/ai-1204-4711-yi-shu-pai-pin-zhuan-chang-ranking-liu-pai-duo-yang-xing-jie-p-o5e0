"""Dedicated unit tests for M6 reserve_guard (including TRAP-24 and TRAP-54)."""

from __future__ import annotations

import unittest

from auction_lot_rank.closing_urgency import SessionScheduleRecord
from auction_lot_rank.collector_signal import (
    CollectorFeatureVector,
    CollectorQualification,
)
from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.reserve_guard import ReserveGuardConfig, ReserveGuardService
from auction_lot_rank.reserve_guard.quota_allocator import (
    allocate_largest_remainder_quotas,
    enforce_reserve_guard_and_quotas,
)
from auction_lot_rank.school_mmr import RerankedLotItem, SchoolMmrBatch


class TestReserveGuard(unittest.TestCase):
    def _collector(self, buying_power: float = 1000000.0, eligible: bool = True) -> CollectorFeatureVector:
        qual = CollectorQualification(
            collector_id="COL-G1",
            verified_tier="B_GOLD",
            tier_multiplier=1.0,
            effective_buying_power_cny=buying_power,
            is_bid_eligible=eligible,
            account_tenure_days=120.0,
        )
        return CollectorFeatureVector(
            collector_id="COL-G1",
            request_ts=1775030400,
            qualification=qual,
            pit_event_count=3,
            pit_bid_count=2,
            pit_win_rate=0.5,
            pit_bid_to_view_ratio=0.6,
            pit_mean_bid_cny=500000.0,
        )

    def _sessions(self) -> dict[str, SessionScheduleRecord]:
        return {
            "SES-A": SessionScheduleRecord("SES-A", "书画", "HALL_A", "组A", 0.43, 1000, 9000, 1, "ACTIVE"),
            "SES-B": SessionScheduleRecord("SES-B", "瓷器", "HALL_B", "组B", 0.34, 1000, 9000, 1, "ACTIVE"),
            "SES-C": SessionScheduleRecord("SES-C", "当代", "HALL_C", "组C", 0.23, 1000, 9000, 1, "ACTIVE"),
        }

    def _mmr_item(self, rank: int, lot_id: str, sid: str, reserve: float, school: str) -> RerankedLotItem:
        return RerankedLotItem(
            rank_position=rank,
            lot_id=lot_id,
            session_id=sid,
            title=f"拍品-{lot_id}",
            school=school,
            gallery="画廊A",
            reserve_price_cny=reserve,
            estimate_mid_cny=reserve * 1.2,
            remaining_seconds=500,
            urgency_band="closing_sprint",
            urgency_score=1.5,
            calibrated_win_prob=0.6,
            adjusted_propensity_score=0.65,
            propensity_rank=rank,
            urgency_rank=rank,
            rrf_score=0.07,
            mmr_diversity_penalty=0.0,
            mmr_objective=0.5,
        )

    def test_largest_remainder_exact_slot_conservation_trap24(self) -> None:
        """TRAP-24: Largest Remainder Method conserves total slots across arbitrary fractional weights."""
        weights = {"SES-A": 1.0, "SES-B": 1.0, "SES-C": 1.0}
        alloc, exact = allocate_largest_remainder_quotas(10, weights)
        self.assertEqual(sum(alloc.values()), 10)
        self.assertEqual(sorted(alloc.values()), [3, 3, 4])
        self.assertAlmostEqual(sum(exact.values()), 10.0, places=9)

        skewed = {"SES-A": 0.43, "SES-B": 0.34, "SES-C": 0.23}
        for k in (1, 5, 7, 10, 13, 25):
            seats, _ = allocate_largest_remainder_quotas(k, skewed)
            self.assertEqual(sum(seats.values()), k)

    def test_largest_remainder_tie_breaking_deterministic_trap24(self) -> None:
        """TRAP-24: equal remainders break deterministically by weight then lexicographical session_id."""
        weights = {"SES-Z": 0.5, "SES-A": 0.5}
        first, _ = allocate_largest_remainder_quotas(5, weights)
        second, _ = allocate_largest_remainder_quotas(5, {"SES-A": 0.5, "SES-Z": 0.5})
        self.assertEqual(first, second)
        self.assertEqual(first["SES-A"], 3)
        self.assertEqual(first["SES-Z"], 2)

    def test_reserve_price_guardrail_filters_unaffordable_lots(self) -> None:
        collector = self._collector(buying_power=1000000.0)
        sessions = self._sessions()
        items = [
            self._mmr_item(1, "L-OK-1", "SES-A", 800000.0, "书画"),
            self._mmr_item(2, "L-TOO-HIGH", "SES-B", 2200000.0, "瓷器"),
            self._mmr_item(3, "L-OK-2", "SES-C", 950000.0, "当代艺术"),
        ]
        batch = SchoolMmrBatch("COL-G1", 1775030400, "dig-1", 3, 1, 1.0, ("L-OK-1", "L-TOO-HIGH", "L-OK-2"), items)
        res = enforce_reserve_guard_and_quotas(
            collector,
            sessions,
            batch,
            requested_slots=3,
            config=ReserveGuardConfig(max_reserve_to_credit_ratio=1.25),
        )
        displayed_ids = [d["lot_id"] for d in res.displayed_lots]
        self.assertNotIn("L-TOO-HIGH", displayed_ids)
        self.assertEqual(len(res.filtered_lots), 1)
        self.assertEqual(res.filtered_lots[0].filter_reason, "RESERVE_EXCEEDS_COLLECTOR_POWER")
        self.assertTrue(res.quota_conserved)

    def test_stale_rerank_cache_rejected_after_session_update_trap54(self) -> None:
        """TRAP-54: extending or closing a session invalidates stale rerank cache and triggers recompute."""
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_policy({"policy_version": "v1", "display_slot_limit": 2})
        for sess in self._sessions().values():
            store.upsert_session(sess.to_dict())

        collector = self._collector()
        sessions = self._sessions()
        items = [
            self._mmr_item(1, "L1", "SES-A", 500000.0, "书画"),
            self._mmr_item(2, "L2", "SES-B", 500000.0, "瓷器"),
        ]
        digest1 = store.compute_live_state_digest()
        batch1 = SchoolMmrBatch("COL-G1", 1775030400, digest1, 2, 1, 1.0, ("L1", "L2"), items)

        svc = ReserveGuardService(store)
        r1 = svc.apply_guard_and_quotas(collector, sessions, batch1, slot_limit=2, use_cache=True)
        r2 = svc.apply_guard_and_quotas(collector, sessions, batch1, slot_limit=2, use_cache=True)
        self.assertEqual(r1.cache_status, "MISS_COMPUTED")
        self.assertEqual(r2.cache_status, "HIT")
        self.assertFalse(r2.stale_cache_rejected)

        # Mutate session schedule in SQLite -> digest changes & cached entry becomes STALE
        update_info = store.update_session_schedule("SES-A", new_effective_end_ts=9600, new_valuation_weight=0.60)
        self.assertEqual(update_info["invalidated_cache_entries"], 1)
        digest2 = store.compute_live_state_digest()
        self.assertNotEqual(digest1, digest2)

        batch2 = SchoolMmrBatch("COL-G1", 1775030400, digest2, 2, 1, 1.0, ("L1", "L2"), items)
        r3 = svc.apply_guard_and_quotas(collector, sessions, batch2, slot_limit=2, use_cache=True)
        self.assertEqual(r3.cache_status, "STALE_RECOMPUTED")
        self.assertTrue(r3.stale_cache_rejected)
        self.assertEqual(r3.previous_cached_digest, digest1)
        self.assertEqual(r3.state_digest, digest2)

    def test_stale_rerank_cache_rejected_after_policy_weight_change_trap54(self) -> None:
        """TRAP-54: updating rerank policy weights in SQLite auto-rejects old cache digest."""
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_policy({"policy_version": "v1", "rerank_config": {"mmr_lambda": 0.68}})
        for sess in self._sessions().values():
            store.upsert_session(sess.to_dict())

        collector = self._collector()
        sessions = self._sessions()
        items = [self._mmr_item(1, "L1", "SES-A", 400000.0, "书画")]
        d1 = store.compute_live_state_digest()
        svc = ReserveGuardService(store)
        svc.apply_guard_and_quotas(
            collector,
            sessions,
            SchoolMmrBatch("COL-G1", 1775030400, d1, 1, 1, 1.0, ("L1",), items),
            slot_limit=1,
            use_cache=True,
        )

        store.patch_policy({"policy_version": "v2", "rerank_config": {"mmr_lambda": 0.50}})
        d2 = store.compute_live_state_digest()
        self.assertNotEqual(d1, d2)

        refreshed = svc.apply_guard_and_quotas(
            collector,
            sessions,
            SchoolMmrBatch("COL-G1", 1775030400, d2, 1, 1, 1.0, ("L1",), items),
            slot_limit=1,
            use_cache=True,
        )
        self.assertTrue(refreshed.stale_cache_rejected)
        self.assertEqual(refreshed.cache_status, "STALE_RECOMPUTED")


if __name__ == "__main__":
    unittest.main()
