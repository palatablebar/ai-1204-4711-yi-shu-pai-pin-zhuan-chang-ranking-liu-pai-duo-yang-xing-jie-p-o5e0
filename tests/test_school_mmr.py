"""Dedicated unit tests for M5 school_mmr (including TRAP-50)."""

from __future__ import annotations

import unittest

from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.isotonic_adjust import CalibratedLotCandidate
from auction_lot_rank.school_mmr import RerankConfig, SchoolMmrService
from auction_lot_rank.school_mmr.diversity_reranker import (
    compute_rrf_rankings,
    rerank_with_school_mmr,
)


class TestSchoolMmr(unittest.TestCase):
    def _cand(
        self,
        lot_id: str,
        school: str,
        gallery: str,
        prop_score: float,
        urg_score: float,
        rem_sec: int = 400,
        session_id: str = "SES-1",
    ) -> CalibratedLotCandidate:
        return CalibratedLotCandidate(
            lot_id=lot_id,
            session_id=session_id,
            title=f"拍品-{lot_id}",
            school=school,
            gallery=gallery,
            reserve_price_cny=500000.0,
            estimate_mid_cny=620000.0,
            appraisal_confidence=0.90,
            remaining_seconds=rem_sec,
            urgency_band="closing_sprint",
            urgency_score=urg_score,
            raw_bid_prob=prop_score,
            calibrated_win_prob=prop_score,
            propensity_score=prop_score,
            adjusted_propensity_score=prop_score,
            estimate_to_median_ratio=1.1,
            ood_mad_zscore=0.5,
            is_ood_rejected=False,
        )

    def test_rrf_linear_scale_invariance_on_heterogeneous_scores_trap50(self) -> None:
        """TRAP-50: linearly scaling urgency or propensity scores by 1000x does not change RRF order."""
        base_cands = [
            self._cand("LOT-A", "书画", "荣宝斋旧藏", prop_score=0.88, urg_score=1.20, rem_sec=1500),
            self._cand("LOT-B", "瓷器", "海晏堂", prop_score=0.72, urg_score=2.45, rem_sec=120),
            self._cand("LOT-C", "当代艺术", "外滩当代馆", prop_score=0.81, urg_score=1.95, rem_sec=260),
            self._cand("LOT-D", "金石器物", "古金轩", prop_score=0.65, urg_score=1.40, rem_sec=900),
        ]
        scaled_urgency = [
            self._cand(
                c.lot_id,
                c.school,
                c.gallery,
                prop_score=c.adjusted_propensity_score,
                urg_score=c.urgency_score * 1000.0,
                rem_sec=c.remaining_seconds,
            )
            for c in base_cands
        ]
        scaled_prop = [
            self._cand(
                c.lot_id,
                c.school,
                c.gallery,
                prop_score=c.adjusted_propensity_score * 0.005,
                urg_score=c.urgency_score,
                rem_sec=c.remaining_seconds,
            )
            for c in base_cands
        ]
        cfg = RerankConfig()
        base_batch = rerank_with_school_mmr("COL-1", 1775030400, "d1", base_cands, cfg)
        urg_batch = rerank_with_school_mmr("COL-1", 1775030400, "d1", scaled_urgency, cfg)
        prop_batch = rerank_with_school_mmr("COL-1", 1775030400, "d1", scaled_prop, cfg)

        self.assertEqual(base_batch.rrf_ordered_lot_ids, urg_batch.rrf_ordered_lot_ids)
        self.assertEqual(base_batch.rrf_ordered_lot_ids, prop_batch.rrf_ordered_lot_ids)
        self.assertEqual(
            [i.lot_id for i in base_batch.reranked_items],
            [i.lot_id for i in urg_batch.reranked_items],
        )
        self.assertEqual(
            [i.lot_id for i in base_batch.reranked_items],
            [i.lot_id for i in prop_batch.reranked_items],
        )

    def test_sliding_window_mmr_breaks_same_school_clustering(self) -> None:
        cands = [
            self._cand("INK-1", "书画", "荣宝斋旧藏", 0.92, 2.20, 120, "SES-1"),
            self._cand("INK-2", "书画", "荣宝斋旧藏", 0.90, 2.15, 140, "SES-1"),
            self._cand("INK-3", "书画", "云间雅集", 0.88, 2.10, 160, "SES-1"),
            self._cand("KILN-1", "瓷器", "海晏堂", 0.82, 1.95, 220, "SES-2"),
            self._cand("CONTEMP-1", "当代艺术", "外滩当代馆", 0.78, 1.85, 280, "SES-3"),
        ]
        batch = rerank_with_school_mmr(
            "COL-1",
            1775030400,
            "d2",
            cands,
            RerankConfig(mmr_lambda=0.58, sliding_window_size=3),
        )
        top3_schools = [item.school for item in batch.reranked_items[:3]]
        self.assertEqual(len(set(top3_schools)), 3)
        # Naive RRF placed all 3 书画 lots consecutively (run=3); MMR breaks top-3 clustering
        self.assertEqual(batch.rrf_ordered_lot_ids[:3], ("INK-1", "INK-2", "INK-3"))
        self.assertLess(batch.max_consecutive_same_school, 3)

    def test_same_gallery_penalty_diversifies_within_school(self) -> None:
        cands = [
            self._cand("L1", "书画", "荣宝斋旧藏", 0.95, 2.0, 100),
            self._cand("L2", "书画", "荣宝斋旧藏", 0.90, 1.9, 150),
            self._cand("L3", "书画", "云间雅集", 0.88, 1.85, 180),
        ]
        batch = rerank_with_school_mmr(
            "COL-1",
            1775030400,
            "d3",
            cands,
            RerankConfig(mmr_lambda=0.55, same_gallery_penalty=0.50),
        )
        # Second slot should prefer different gallery (云间雅集) over repeating 荣宝斋旧藏
        self.assertEqual(batch.reranked_items[0].lot_id, "L1")
        self.assertEqual(batch.reranked_items[1].lot_id, "L3")

    def test_diversity_metrics_reflect_school_switch_rate(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        svc = SchoolMmrService(store)
        cands = [
            self._cand("A1", "书画", "荣宝斋旧藏", 0.9, 2.0, 100),
            self._cand("B1", "瓷器", "海晏堂", 0.85, 1.9, 150),
            self._cand("C1", "当代艺术", "外滩当代馆", 0.8, 1.8, 200),
        ]
        preview = svc.preview_rrf_order(cands)
        self.assertEqual(len(preview), 3)
        batch = rerank_with_school_mmr("COL-1", 1775030400, "d4", cands, RerankConfig())
        self.assertEqual(batch.distinct_school_count, 3)
        self.assertAlmostEqual(batch.school_switch_rate, 1.0, places=6)

    def test_empty_candidate_batch_returns_clean_empty_result(self) -> None:
        self.assertEqual(compute_rrf_rankings([], RerankConfig()), [])
        batch = rerank_with_school_mmr("COL-1", 1775030400, "empty", [], RerankConfig())
        self.assertEqual(batch.reranked_items, [])
        self.assertEqual(batch.distinct_school_count, 0)


if __name__ == "__main__":
    unittest.main()
