"""Dedicated unit tests for M1 collector_signal (including TRAP-42)."""

from __future__ import annotations

import unittest

from auction_lot_rank.collector_signal import (
    CollectorBidEvent,
    CollectorProfileRecord,
    CollectorSignalService,
)
from auction_lot_rank.core.auction_store import AuctionStore


class TestCollectorSignal(unittest.TestCase):
    def _sample_profile(self) -> CollectorProfileRecord:
        return CollectorProfileRecord(
            collector_id="COL-T01",
            display_name="周明轩",
            verified_tier="A_PLATINUM",
            deposit_balance_cny=1000000.0,
            credit_limit_cny=2000000.0,
            declared_schools=("书画", "瓷器"),
            preferred_galleries=("荣宝斋旧藏", "海晏堂"),
            registration_ts=1700000000,
        )

    def test_pit_future_events_mutation_invariant_trap42(self) -> None:
        """TRAP-42: mutating or inserting future bid events (> request_ts) never alters current features."""
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        profile = self._sample_profile()
        store.upsert_collector(profile.to_dict())
        request_ts = 1775030400

        base_events = [
            {
                "event_id": "E1",
                "collector_id": "COL-T01",
                "lot_id": "L1",
                "school": "书画",
                "gallery": "荣宝斋旧藏",
                "event_type": "bid",
                "amount_cny": 500000.0,
                "event_ts": request_ts - 86400,
                "won": 1,
            },
            {
                "event_id": "E2",
                "collector_id": "COL-T01",
                "lot_id": "L2",
                "school": "瓷器",
                "gallery": "海晏堂",
                "event_type": "view",
                "amount_cny": 0.0,
                "event_ts": request_ts - 3600,
                "won": 0,
            },
        ]
        store.insert_bid_events(base_events)
        svc = CollectorSignalService(store)
        baseline = svc.resolve_collector_signals("COL-T01", request_ts)

        # Insert future events after request_ts with extreme amounts and new schools
        store.insert_bid_events(
            [
                {
                    "event_id": "E-FUT-1",
                    "collector_id": "COL-T01",
                    "lot_id": "LF1",
                    "school": "当代艺术",
                    "gallery": "未来画廊",
                    "event_type": "bid",
                    "amount_cny": 9500000.0,
                    "event_ts": request_ts + 1,
                    "won": 1,
                },
                {
                    "event_id": "E-FUT-2",
                    "collector_id": "COL-T01",
                    "lot_id": "LF2",
                    "school": "金石器物",
                    "gallery": "未来画廊",
                    "event_type": "bid",
                    "amount_cny": 8800000.0,
                    "event_ts": request_ts + 7200,
                    "won": 1,
                },
            ]
        )
        after_future_mutation = svc.resolve_collector_signals("COL-T01", request_ts)

        self.assertEqual(baseline.pit_event_count, after_future_mutation.pit_event_count)
        self.assertEqual(baseline.pit_bid_count, after_future_mutation.pit_bid_count)
        self.assertAlmostEqual(baseline.pit_win_rate, after_future_mutation.pit_win_rate, places=10)
        self.assertAlmostEqual(baseline.pit_mean_bid_cny, after_future_mutation.pit_mean_bid_cny, places=6)
        self.assertEqual(baseline.school_affinity, after_future_mutation.school_affinity)
        self.assertEqual(baseline.gallery_affinity, after_future_mutation.gallery_affinity)
        self.assertEqual(after_future_mutation.leaked_future_events_dropped, 2)

    def test_exact_request_timestamp_event_included(self) -> None:
        svc = CollectorSignalService(AuctionStore(":memory:"))
        profile = self._sample_profile()
        ts = 1775030400
        events = [
            CollectorBidEvent("E-EQ", "COL-T01", "L1", "当代艺术", "外滩当代馆", "bid", 600000.0, ts, True),
            CollectorBidEvent("E-GT", "COL-T01", "L2", "金石器物", "古金轩", "bid", 700000.0, ts + 1, True),
        ]
        vec = svc.resolve_from_memory(profile, events, ts)
        self.assertEqual(vec.pit_event_count, 1)
        self.assertEqual(vec.leaked_future_events_dropped, 1)
        self.assertIn("当代艺术", vec.school_affinity)
        self.assertNotIn("金石器物", vec.school_affinity)
        self.assertEqual(vec.latest_pit_event_ts, ts)

    def test_qualification_tier_and_buying_power(self) -> None:
        svc = CollectorSignalService(AuctionStore(":memory:"))
        diamond = CollectorProfileRecord(
            collector_id="COL-DIA",
            display_name="高阶藏家",
            verified_tier="S_DIAMOND",
            deposit_balance_cny=1000000.0,
            credit_limit_cny=2000000.0,
            declared_schools=("书画",),
            preferred_galleries=(),
            registration_ts=1770000000,
        )
        zero_dep = CollectorProfileRecord(
            collector_id="COL-ZERO",
            display_name="未缴保证金",
            verified_tier="C_STANDARD",
            deposit_balance_cny=0.0,
            credit_limit_cny=500000.0,
            declared_schools=("瓷器",),
            preferred_galleries=(),
            registration_ts=1770000000,
        )
        vec_d = svc.resolve_from_memory(diamond, [], 1775030400)
        vec_z = svc.resolve_from_memory(zero_dep, [], 1775030400)
        self.assertTrue(vec_d.qualification.is_bid_eligible)
        self.assertAlmostEqual(vec_d.qualification.effective_buying_power_cny, 2000000.0 * 1.35, places=2)
        self.assertFalse(vec_z.qualification.is_bid_eligible)
        self.assertEqual(vec_z.qualification.effective_buying_power_cny, 0.0)

    def test_recency_decay_prioritizes_recent_bids(self) -> None:
        svc = CollectorSignalService(AuctionStore(":memory:"))
        profile = CollectorProfileRecord(
            collector_id="COL-REC",
            display_name="时效测试",
            verified_tier="B_GOLD",
            deposit_balance_cny=800000.0,
            credit_limit_cny=1200000.0,
            declared_schools=(),
            preferred_galleries=(),
            registration_ts=1700000000,
        )
        ts = 1775030400
        events = [
            CollectorBidEvent("OLD", "COL-REC", "L1", "书画", "荣宝斋旧藏", "bid", 500000.0, ts - 120 * 86400, True),
            CollectorBidEvent("NEW", "COL-REC", "L2", "瓷器", "海晏堂", "bid", 500000.0, ts - 3600, True),
        ]
        vec = svc.resolve_from_memory(profile, events, ts)
        self.assertGreater(vec.school_affinity["瓷器"], vec.school_affinity["书画"])
        self.assertAlmostEqual(sum(vec.school_affinity.values()), 1.0, places=9)

    def test_store_service_counts_leaked_future_events(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_collector(self._sample_profile().to_dict())
        store.insert_bid_events(
            [
                {
                    "event_id": "F1",
                    "collector_id": "COL-T01",
                    "lot_id": "L9",
                    "school": "书画",
                    "gallery": "荣宝斋旧藏",
                    "event_type": "bid",
                    "amount_cny": 400000.0,
                    "event_ts": 1775040000,
                    "won": 0,
                }
            ]
        )
        svc = CollectorSignalService(store)
        vec = svc.resolve_collector_signals("COL-T01", 1775030400)
        self.assertEqual(vec.pit_event_count, 0)
        self.assertEqual(vec.leaked_future_events_dropped, 1)
        with self.assertRaises(KeyError):
            svc.resolve_collector_signals("COL-NON-EXISTENT", 1775030400)


if __name__ == "__main__":
    unittest.main()
