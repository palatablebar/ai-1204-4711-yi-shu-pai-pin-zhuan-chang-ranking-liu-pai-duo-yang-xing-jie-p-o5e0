"""Dedicated unit tests for M3 bid_propensity (including TRAP-31 and TRAP-50)."""

from __future__ import annotations

import math
import unittest

from auction_lot_rank.bid_propensity import BidPropensityService, IpsConfig
from auction_lot_rank.bid_propensity.ips_scorer import (
    compute_ips_debiased_engagement,
    compute_position_propensity,
    compute_valuation_fit,
    score_propensity_candidates,
    stable_logsumexp,
    stable_sigmoid,
    stable_softmax,
)
from auction_lot_rank.closing_urgency import (
    AuctionLotRecord,
    LotUrgencyAssessment,
)
from auction_lot_rank.collector_signal import (
    CollectorFeatureVector,
    CollectorQualification,
)
from auction_lot_rank.core.auction_store import AuctionStore


class TestBidPropensity(unittest.TestCase):
    def _dummy_collector(self) -> CollectorFeatureVector:
        qual = CollectorQualification(
            collector_id="COL-P1",
            verified_tier="A_PLATINUM",
            tier_multiplier=1.15,
            effective_buying_power_cny=2000000.0,
            is_bid_eligible=True,
            account_tenure_days=300.0,
        )
        return CollectorFeatureVector(
            collector_id="COL-P1",
            request_ts=1775030400,
            qualification=qual,
            pit_event_count=5,
            pit_bid_count=4,
            pit_win_rate=0.6,
            pit_bid_to_view_ratio=0.75,
            pit_mean_bid_cny=700000.0,
            school_affinity={"书画": 0.5, "瓷器": 0.5},
            gallery_affinity={"荣宝斋旧藏": 0.5, "海晏堂": 0.5},
        )

    def _assessment(
        self,
        lot_id: str,
        slot_pos: int,
        bids: int,
        impressions: int,
        logit: float,
    ) -> LotUrgencyAssessment:
        lot = AuctionLotRecord(
            lot_id=lot_id,
            session_id="S1",
            title=f"拍品-{lot_id}",
            school="书画",
            gallery="荣宝斋旧藏",
            open_ts=1775026800,
            close_ts=1775031000,
            reserve_price_cny=500000.0,
            estimate_mid_cny=700000.0,
            school_median_estimate_cny=600000.0,
            appraisal_confidence=0.90,
            historical_slot_pos=slot_pos,
            historical_impressions=impressions,
            historical_bids=bids,
            watch_count=50,
            base_quality_logit=logit,
        )
        return LotUrgencyAssessment(
            lot=lot,
            session_version=1,
            remaining_seconds=600,
            band_name="closing_sprint",
            band_weight=1.45,
            urgency_score=1.65,
            is_active=True,
        )

    def test_extreme_logits_softmax_logsumexp_no_nan_inf_trap31(self) -> None:
        """TRAP-31: extreme scores (±1e6) stay finite with exact sum=1 and no NaN/Inf."""
        extreme_scores = [1_000_000.0, 999_999.0, -1_000_000.0, 0.0]
        lse = stable_logsumexp(extreme_scores)
        probs = stable_softmax(extreme_scores)

        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 1_000_000.0 + math.log(1.0 + math.exp(-1.0)), places=9)
        self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertEqual(stable_sigmoid(1_000_000.0), 1.0)
        self.assertEqual(stable_sigmoid(-1_000_000.0), 0.0)

        # Also test full scorer batch with extreme logits
        collector = self._dummy_collector()
        batch = score_propensity_candidates(
            collector,
            [
                self._assessment("L-HI", 2, 20, 300, 950.0),
                self._assessment("L-LO", 2, 20, 300, -950.0),
            ],
            IpsConfig(),
            state_digest="digest-1",
        )
        self.assertTrue(math.isfinite(batch.logsumexp_normalizer))
        for cand in batch.candidates:
            self.assertTrue(math.isfinite(cand.softmax_share))
            self.assertTrue(math.isfinite(cand.raw_bid_prob))
            self.assertTrue(math.isfinite(cand.propensity_score))

    def test_softmax_shift_invariance_under_large_offset_trap31(self) -> None:
        """TRAP-31: adding a huge constant shift to all logits leaves Softmax probabilities invariant."""
        base = [1.2, -0.4, 2.7, 0.5]
        shifted = [x + 50_000.0 for x in base]
        neg_shifted = [x - 50_000.0 for x in base]
        p_base = stable_softmax(base, temperature=1.5)
        p_pos = stable_softmax(shifted, temperature=1.5)
        p_neg = stable_softmax(neg_shifted, temperature=1.5)

        for a, b, c in zip(p_base, p_pos, p_neg):
            self.assertAlmostEqual(a, b, places=11)
            self.assertAlmostEqual(a, c, places=11)

    def test_ips_position_debiasing_lifts_lower_slot_high_engagement_trap50(self) -> None:
        """TRAP-50: IPS debiasing lifts a lot achieving similar bid rate at slot 8 above a slot-1 lot."""
        collector = self._dummy_collector()
        # Both have raw bid rate ~6.0%, but slot-8 achieved it under much lower examination propensity
        slot1_lot = self._assessment("LOT-SLOT1", slot_pos=1, bids=30, impressions=500, logit=1.0)
        slot8_lot = self._assessment("LOT-SLOT8", slot_pos=8, bids=18, impressions=300, logit=1.0)

        batch = score_propensity_candidates(
            collector=collector,
            active_assessments=[slot1_lot, slot8_lot],
            config=IpsConfig(position_decay_eta=0.70, min_propensity_clip=0.12),
            state_digest="digest-ips",
        )
        self.assertEqual(batch.candidates[0].lot_id, "LOT-SLOT8")
        self.assertGreater(batch.candidates[0].ips_weight, batch.candidates[1].ips_weight)
        self.assertGreater(batch.candidates[0].ips_debiased_engagement, batch.candidates[1].ips_debiased_engagement)

    def test_propensity_clip_prevents_exploding_ips_weight(self) -> None:
        prop, weight = compute_position_propensity(slot_pos=1000, eta=0.9, min_clip=0.15)
        self.assertAlmostEqual(prop, 0.15, places=9)
        self.assertAlmostEqual(weight, 1.0 / 0.15, places=9)
        _, _, eng = compute_ips_debiased_engagement(5, 100, 10, 1000, IpsConfig(min_propensity_clip=0.15))
        self.assertTrue(0.0 < eng < 1.0)

    def test_valuation_fit_peaks_near_collector_mean_bid(self) -> None:
        exact_fit = compute_valuation_fit(700000.0, 700000.0)
        far_fit = compute_valuation_fit(4200000.0, 700000.0)
        self.assertAlmostEqual(exact_fit, 1.0, places=9)
        self.assertLess(far_fit, exact_fit)
        svc = BidPropensityService(AuctionStore(":memory:"))
        norm = svc.normalize_extreme_logits([500.0, 499.0])
        self.assertAlmostEqual(float(norm["probability_sum"]), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
