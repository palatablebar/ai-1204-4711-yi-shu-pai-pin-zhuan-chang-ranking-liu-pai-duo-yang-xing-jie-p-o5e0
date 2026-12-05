"""Dedicated unit tests for M2 closing_urgency (including TRAP-23 and TRAP-25)."""

from __future__ import annotations

import unittest

from auction_lot_rank.closing_urgency import (
    AuctionLotRecord,
    ClosingUrgencyService,
    SessionScheduleRecord,
    UrgencyBandRule,
)
from auction_lot_rank.closing_urgency.countdown_window import (
    DEFAULT_URGENCY_BANDS,
    detect_session_window_conflicts,
    evaluate_lot_urgency,
    match_urgency_band,
    validate_half_open_bands,
)
from auction_lot_rank.core.auction_store import AuctionStore


class TestClosingUrgency(unittest.TestCase):
    def _make_session(
        self,
        sid: str,
        hall: str,
        start: int,
        end: int,
        status: str = "ACTIVE",
    ) -> SessionScheduleRecord:
        return SessionScheduleRecord(
            session_id=sid,
            title=f"专场-{sid}",
            venue_hall=hall,
            consignor_group="测试委托组",
            valuation_weight=0.5,
            effective_start_ts=start,
            effective_end_ts=end,
            version=1,
            status=status,
        )

    def _make_lot(self, lot_id: str, sid: str, open_ts: int, close_ts: int) -> AuctionLotRecord:
        return AuctionLotRecord(
            lot_id=lot_id,
            session_id=sid,
            title=f"拍品-{lot_id}",
            school="书画",
            gallery="荣宝斋旧藏",
            open_ts=open_ts,
            close_ts=close_ts,
            reserve_price_cny=500000.0,
            estimate_mid_cny=600000.0,
            school_median_estimate_cny=550000.0,
            appraisal_confidence=0.90,
            historical_slot_pos=2,
            historical_impressions=200,
            historical_bids=14,
            watch_count=40,
            base_quality_logit=1.0,
        )

    def test_half_open_exact_close_boundary_evicted_trap23(self) -> None:
        """TRAP-23: half-open [open_ts, close_ts) immediately evicts lot at exact close_ts."""
        req_ts = 1775030400
        sess = self._make_session("S1", "HALL_A", req_ts - 3600, req_ts + 3600)
        exact_lot = self._make_lot("LOT-EXACT", "S1", req_ts - 3600, req_ts)
        still_open_lot = self._make_lot("LOT-1SEC", "S1", req_ts - 3600, req_ts + 1)

        evicted = evaluate_lot_urgency(exact_lot, sess, req_ts, list(DEFAULT_URGENCY_BANDS), set())
        active = evaluate_lot_urgency(still_open_lot, sess, req_ts, list(DEFAULT_URGENCY_BANDS), set())

        self.assertFalse(evicted.is_active)
        self.assertEqual(evicted.eviction_reason, "LOT_CLOSED_EXACT_BOUNDARY")
        self.assertEqual(evicted.urgency_score, 0.0)
        self.assertTrue(active.is_active)
        self.assertEqual(active.band_name, "final_hammer")
        self.assertGreater(active.urgency_score, 0.0)

    def test_half_open_urgency_band_boundaries_no_double_count_trap23(self) -> None:
        """TRAP-23: exact band cutpoints belong to exactly one [lower, upper) interval."""
        bands = validate_half_open_bands(DEFAULT_URGENCY_BANDS)
        self.assertEqual(match_urgency_band(299, bands).name, "final_hammer")
        self.assertEqual(match_urgency_band(300, bands).name, "closing_sprint")
        self.assertEqual(match_urgency_band(1799, bands).name, "closing_sprint")
        self.assertEqual(match_urgency_band(1800, bands).name, "warming_floor")
        self.assertEqual(match_urgency_band(7199, bands).name, "warming_floor")
        self.assertEqual(match_urgency_band(7200, bands).name, "catalog_preview")

        # Verify every tested boundary matches strictly one band interval
        for rem in (1, 299, 300, 1799, 1800, 7199, 7200):
            hits = [b.name for b in bands if b.lower_sec <= rem < b.upper_sec]
            self.assertEqual(len(hits), 1)

    def test_overlapping_session_windows_flagged_trap25(self) -> None:
        """TRAP-25: overlapping active session schedules in the same hall produce conflict records."""
        s1 = self._make_session("SES-A", "HALL_A", 1000, 2000)
        s2 = self._make_session("SES-B", "HALL_A", 1800, 2600)
        s3 = self._make_session("SES-C", "HALL_B", 1800, 2600)

        conflicts = detect_session_window_conflicts([s1, s2, s3])
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].venue_hall, "HALL_A")
        self.assertEqual(conflicts[0].session_a, "SES-A")
        self.assertEqual(conflicts[0].session_b, "SES-B")
        self.assertEqual(conflicts[0].overlap_seconds, 200)

    def test_adjacent_half_open_session_windows_no_conflict_trap25(self) -> None:
        """TRAP-25: touching half-open windows [1000, 2000) and [2000, 3000) do not conflict."""
        s1 = self._make_session("SES-1", "HALL_A", 1000, 2000)
        s2 = self._make_session("SES-2", "HALL_A", 2000, 3000)
        conflicts = detect_session_window_conflicts([s1, s2])
        self.assertEqual(conflicts, [])

    def test_closed_session_evicts_active_lots(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        req_ts = 1775030400
        store.upsert_session(self._make_session("S-CLOSED", "HALL_A", req_ts - 1000, req_ts + 5000, "CLOSED").to_dict())
        store.upsert_lot(self._make_lot("L-1", "S-CLOSED", req_ts - 500, req_ts + 500).to_dict())
        svc = ClosingUrgencyService(store)
        batch = svc.evaluate_catalog_urgency(req_ts)
        self.assertEqual(len(batch.active_assessments), 0)
        self.assertEqual(len(batch.evicted_assessments), 1)
        self.assertEqual(batch.evicted_assessments[0].eviction_reason, "SESSION_CLOSED")

    def test_overlapping_band_rules_rejected(self) -> None:
        bad_bands = [
            UrgencyBandRule("a", 0, 400, 1.8),
            UrgencyBandRule("b", 300, 1800, 1.4),
        ]
        with self.assertRaises(ValueError):
            validate_half_open_bands(bad_bands)


if __name__ == "__main__":
    unittest.main()
