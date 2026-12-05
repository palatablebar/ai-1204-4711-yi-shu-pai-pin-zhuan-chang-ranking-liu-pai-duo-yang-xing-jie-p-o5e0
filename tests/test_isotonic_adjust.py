"""Dedicated unit tests for M4 isotonic_adjust (including TRAP-44)."""

from __future__ import annotations

import unittest

from auction_lot_rank.bid_propensity import LotPropensityCandidate, PropensityRankingBatch
from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.isotonic_adjust import (
    CalibrationConfig,
    CalibrationObservation,
    IsotonicAdjustService,
)
from auction_lot_rank.isotonic_adjust.pava_calibrator import (
    calibrate_and_filter_batch,
    compute_ece,
    fit_pava_isotonic,
    predict_pava,
)


class TestIsotonicAdjust(unittest.TestCase):
    def _candidate(
        self,
        lot_id: str,
        raw_prob: float,
        estimate_mid: float,
        school_median: float,
        appraisal_conf: float,
    ) -> LotPropensityCandidate:
        return LotPropensityCandidate(
            lot_id=lot_id,
            session_id="SES-1",
            title=f"拍品-{lot_id}",
            school="书画",
            gallery="荣宝斋旧藏",
            reserve_price_cny=estimate_mid * 0.8,
            estimate_mid_cny=estimate_mid,
            school_median_estimate_cny=school_median,
            appraisal_confidence=appraisal_conf,
            remaining_seconds=600,
            urgency_band="closing_sprint",
            urgency_score=1.55,
            historical_slot_pos=3,
            position_propensity=0.48,
            ips_weight=2.08,
            ips_debiased_engagement=0.45,
            collector_affinity=0.55,
            valuation_fit=0.80,
            composite_logit=1.1,
            softmax_share=0.25,
            raw_bid_prob=raw_prob,
            propensity_score=0.60,
        )

    def test_pava_monotonicity_and_ece_reduction_trap44(self) -> None:
        """TRAP-44: PAVA fits a monotonically non-decreasing curve that strictly lowers ECE."""
        # Overconfident uncalibrated scores (scores high while outcomes mostly 0 in mid range)
        obs = [
            CalibrationObservation(0.10, 0),
            CalibrationObservation(0.20, 0),
            CalibrationObservation(0.35, 1),
            CalibrationObservation(0.42, 0),
            CalibrationObservation(0.55, 0),
            CalibrationObservation(0.65, 0),
            CalibrationObservation(0.72, 1),
            CalibrationObservation(0.78, 0),
            CalibrationObservation(0.85, 1),
            CalibrationObservation(0.92, 1),
            CalibrationObservation(0.97, 1),
        ]
        steps = fit_pava_isotonic(obs)
        # Monotonicity check across all fitted steps
        for idx in range(1, len(steps)):
            self.assertLessEqual(steps[idx - 1].calibrated_value, steps[idx].calibrated_value + 1e-12)

        raw_scores = [o.raw_score for o in obs]
        outcomes = [o.outcome for o in obs]
        cal_scores = [predict_pava(o.raw_score, steps) for o in obs]
        ece_before = compute_ece(raw_scores, outcomes, num_bins=5)
        ece_after = compute_ece(cal_scores, outcomes, num_bins=5)
        self.assertLess(ece_after, ece_before)

    def test_ood_forged_high_estimate_and_low_confidence_rejected_trap44(self) -> None:
        """TRAP-44: OOD forged sky-high estimate and low-appraisal lot receives explicit rejection tag."""
        cands = [
            self._candidate("LOT-OK-1", 0.72, 550000.0, 500000.0, 0.92),
            self._candidate("LOT-OK-2", 0.65, 620000.0, 500000.0, 0.89),
            self._candidate("LOT-OK-3", 0.58, 480000.0, 500000.0, 0.91),
            self._candidate("LOT-OOD-FAKE", 0.95, 7500000.0, 500000.0, 0.12),
        ]
        batch = PropensityRankingBatch(
            collector_id="COL-1",
            request_ts=1775030400,
            state_digest="d1",
            logsumexp_normalizer=2.0,
            candidates=cands,
        )
        obs = [
            CalibrationObservation(0.20, 0),
            CalibrationObservation(0.50, 0),
            CalibrationObservation(0.75, 1),
            CalibrationObservation(0.95, 1),
        ]
        result = calibrate_and_filter_batch(batch, obs, CalibrationConfig())

        accepted_ids = [c.lot_id for c in result.accepted_candidates]
        rejected_ids = [c.lot_id for c in result.ood_rejected_candidates]
        self.assertNotIn("LOT-OOD-FAKE", accepted_ids)
        self.assertEqual(rejected_ids, ["LOT-OOD-FAKE"])
        rejected = result.ood_rejected_candidates[0]
        self.assertTrue(rejected.is_ood_rejected)
        self.assertIn("FORGED_HIGH_ESTIMATE_RATIO", rejected.ood_reasons)
        self.assertIn("LOW_APPRAISAL_CONFIDENCE", rejected.ood_reasons)

    def test_pava_piecewise_interpolation_bounds(self) -> None:
        steps = fit_pava_isotonic([CalibrationObservation(0.2, 0), CalibrationObservation(0.8, 1)])
        self.assertEqual(predict_pava(0.05, steps), 0.0)
        self.assertEqual(predict_pava(0.95, steps), 1.0)
        mid = predict_pava(0.5, steps)
        self.assertAlmostEqual(mid, 0.5, places=6)

    def test_clean_catalog_lots_pass_ood_guard(self) -> None:
        cands = [
            self._candidate("LOT-1", 0.60, 520000.0, 500000.0, 0.90),
            self._candidate("LOT-2", 0.70, 580000.0, 500000.0, 0.88),
            self._candidate("LOT-3", 0.80, 610000.0, 500000.0, 0.93),
        ]
        batch = PropensityRankingBatch("COL-1", 1775030400, "d2", 1.5, cands)
        obs = [CalibrationObservation(0.3, 0), CalibrationObservation(0.7, 1)]
        res = calibrate_and_filter_batch(batch, obs, CalibrationConfig())
        self.assertEqual(len(res.ood_rejected_candidates), 0)
        self.assertEqual(len(res.accepted_candidates), 3)

    def test_calibration_service_persisted_curve_inspection(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        store.replace_calibration_observations(
            [
                {"raw_score": 0.15, "outcome": 0, "weight": 1.0},
                {"raw_score": 0.45, "outcome": 0, "weight": 1.0},
                {"raw_score": 0.62, "outcome": 0, "weight": 1.0},
                {"raw_score": 0.75, "outcome": 1, "weight": 1.0},
                {"raw_score": 0.90, "outcome": 1, "weight": 1.0},
            ]
        )
        svc = IsotonicAdjustService(store)
        summary = svc.inspect_calibration_curve()
        self.assertEqual(summary["sample_count"], 5)
        self.assertLessEqual(float(summary["ece_after"]), float(summary["ece_before"]))
        self.assertGreaterEqual(len(summary["steps"]), 2)


if __name__ == "__main__":
    unittest.main()
