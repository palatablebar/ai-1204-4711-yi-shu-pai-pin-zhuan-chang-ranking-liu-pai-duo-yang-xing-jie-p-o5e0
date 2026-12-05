"""TRAP-56 acceptance tests for school-aware PAVA calibration and school-scoped OOD guard.

Covers the task contract:
1. Per-school PAVA curves are fitted and applied (not one pooled global curve).
2. Sparse schools are never hard-fitted; they fall back to the global pooled curve and the
   fallback basis/reason is recorded in machine-readable evidence.
3. Outlier MAD dispersion is scoped to the lot's own school; adding/removing lots in other
   sessions/schools never flips the target lot's interception conclusion.
4. Calibration samples are strictly Point-in-Time filtered at the query timestamp.
5. School curves, fallback basis and interception results are embedded in the signed
   catalog proof receipt and are reachable through the ranking entry (pipeline/CLI/HTTP).
"""

from __future__ import annotations

import io
import json
import math
import sqlite3
import statistics
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from auction_lot_rank.catalog_proof.contracts import CatalogProofReceipt
from auction_lot_rank.catalog_proof.receipt_auditor import verify_catalog_proof
from auction_lot_rank.cli import DEFAULT_DEMO_BUNDLE, DEFAULT_POLICY_PATH, main as cli_main
from auction_lot_rank.core.auction_store import AuctionStore, load_policy_file
from auction_lot_rank.isotonic_adjust import (
    CURVE_BASIS_GLOBAL,
    CURVE_BASIS_SCHOOL,
    CURVE_STATUS_GLOBAL_FALLBACK,
    CURVE_STATUS_IDENTITY_FALLBACK,
    CURVE_STATUS_SCHOOL_FITTED,
    FALLBACK_REASON_INSUFFICIENT_SAMPLES,
    CalibrationConfig,
    CalibrationObservation,
    IsotonicAdjustService,
    calibrate_and_filter_batch,
    fit_pava_isotonic,
    predict_pava,
)
from auction_lot_rank.bid_propensity.contracts import LotPropensityCandidate, PropensityRankingBatch
from auction_lot_rank.cli import execute_ranking_pipeline

CUT_TS = 1775030400


def make_candidate(
    lot_id: str,
    *,
    school: str = "书画",
    raw_prob: float = 0.6,
    estimate_mid: float = 500000.0,
    school_median: float = 500000.0,
    appraisal_conf: float = 0.9,
    session_id: str = "SES-MAIN",
) -> LotPropensityCandidate:
    return LotPropensityCandidate(
        lot_id=lot_id,
        session_id=session_id,
        title=f"拍品-{lot_id}",
        school=school,
        gallery="测试画廊",
        reserve_price_cny=estimate_mid * 0.7,
        estimate_mid_cny=estimate_mid,
        school_median_estimate_cny=school_median,
        appraisal_confidence=appraisal_conf,
        remaining_seconds=900,
        urgency_band="closing_sprint",
        urgency_score=1.45,
        historical_slot_pos=3,
        position_propensity=0.48,
        ips_weight=2.08,
        ips_debiased_engagement=0.45,
        collector_affinity=0.55,
        valuation_fit=0.8,
        composite_logit=0.6,
        softmax_share=0.2,
        raw_bid_prob=raw_prob,
        propensity_score=0.6,
    )


def make_batch(candidates: list[LotPropensityCandidate], *, request_ts: int = CUT_TS) -> PropensityRankingBatch:
    return PropensityRankingBatch(
        collector_id="COL-TEST",
        request_ts=request_ts,
        state_digest="digest-test",
        logsumexp_normalizer=1.0,
        candidates=candidates,
    )


def evidence_by_school(result) -> dict[str, object]:
    return {ev.school: ev for ev in result.curve_evidence}


class TestSchoolAwarePavaCurves(unittest.TestCase):
    def test_each_school_gets_its_own_curve_and_candidate_uses_it(self) -> None:
        cfg = CalibrationConfig(min_school_samples=3, min_dispersion_candidates=99)
        ink_obs = [
            CalibrationObservation(0.10, 0, school="书画"),
            CalibrationObservation(0.35, 0, school="书画"),
            CalibrationObservation(0.55, 1, school="书画"),
            CalibrationObservation(0.85, 1, school="书画"),
        ]
        kiln_obs = [
            CalibrationObservation(0.15, 1, school="瓷器"),
            CalibrationObservation(0.40, 1, school="瓷器"),
            CalibrationObservation(0.60, 0, school="瓷器"),
            CalibrationObservation(0.90, 0, school="瓷器"),
        ]
        cands = [
            make_candidate("LOT-INK", school="书画", raw_prob=0.5),
            make_candidate("LOT-KILN", school="瓷器", raw_prob=0.5, school_median=620000.0),
        ]
        result = calibrate_and_filter_batch(make_batch(cands), ink_obs + kiln_obs, cfg)

        ev = evidence_by_school(result)
        self.assertEqual(ev["书画"].status, CURVE_STATUS_SCHOOL_FITTED)
        self.assertEqual(ev["书画"].basis, CURVE_BASIS_SCHOOL)
        self.assertEqual(ev["瓷器"].status, CURVE_STATUS_SCHOOL_FITTED)

        ink = next(c for c in result.accepted_candidates if c.lot_id == "LOT-INK")
        kiln = next(c for c in result.accepted_candidates if c.lot_id == "LOT-KILN")
        ink_expected = predict_pava(0.5, fit_pava_isotonic(ink_obs))
        kiln_expected = predict_pava(0.5, fit_pava_isotonic(kiln_obs))
        self.assertAlmostEqual(ink.calibrated_win_prob, ink_expected, places=12)
        self.assertAlmostEqual(kiln.calibrated_win_prob, kiln_expected, places=12)
        # The two schools' patterns genuinely differ, so the routed probabilities differ.
        self.assertNotAlmostEqual(ink.calibrated_win_prob, kiln.calibrated_win_prob, places=6)
        self.assertEqual(ink.curve_basis, CURVE_BASIS_SCHOOL)
        self.assertEqual(kiln.curve_basis, CURVE_BASIS_SCHOOL)
        self.assertEqual(ink.curve_school, "书画")

    def test_sparse_school_falls_back_to_global_curve_with_recorded_basis(self) -> None:
        cfg = CalibrationConfig(min_school_samples=5, min_dispersion_candidates=99)
        ink_obs = [
            CalibrationObservation(0.10 + 0.13 * i, i % 2, school="书画")
            for i in range(6)
        ]
        sparse_obs = [
            CalibrationObservation(0.25, 0, school="金石器物"),
            CalibrationObservation(0.80, 1, school="金石器物"),
        ]
        cands = [
            make_candidate("LOT-SPARSE", school="金石器物", raw_prob=0.5, school_median=600000.0),
            make_candidate("LOT-INK", school="书画", raw_prob=0.5),
        ]
        result = calibrate_and_filter_batch(make_batch(cands), ink_obs + sparse_obs, cfg)

        ev = evidence_by_school(result)
        sparse = ev["金石器物"]
        self.assertEqual(sparse.status, CURVE_STATUS_GLOBAL_FALLBACK)
        self.assertEqual(sparse.basis, CURVE_BASIS_GLOBAL)
        self.assertEqual(sparse.fallback_reason, FALLBACK_REASON_INSUFFICIENT_SAMPLES)
        self.assertEqual(sparse.sample_count, 2)
        self.assertEqual(sparse.min_required_samples, 5)
        self.assertEqual(len(sparse.steps), len(result.pava_steps))

        sparse_lot = next(c for c in result.accepted_candidates if c.lot_id == "LOT-SPARSE")
        self.assertEqual(sparse_lot.curve_status, CURVE_STATUS_GLOBAL_FALLBACK)
        self.assertEqual(sparse_lot.curve_basis, CURVE_BASIS_GLOBAL)
        self.assertAlmostEqual(
            sparse_lot.calibrated_win_prob,
            predict_pava(0.5, result.pava_steps),
            places=12,
        )
        # The well-sampled school still gets its own curve rather than the global one.
        self.assertEqual(ev["书画"].status, CURVE_STATUS_SCHOOL_FITTED)
        ink_lot = next(c for c in result.accepted_candidates if c.lot_id == "LOT-INK")
        self.assertEqual(ink_lot.curve_basis, CURVE_BASIS_SCHOOL)
        self.assertAlmostEqual(
            ink_lot.calibrated_win_prob,
            predict_pava(0.5, fit_pava_isotonic(ink_obs)),
            places=12,
        )

    def test_no_pit_samples_uses_identity_fallback(self) -> None:
        cands = [make_candidate("LOT-X", raw_prob=0.37)]
        result = calibrate_and_filter_batch(make_batch(cands), [], CalibrationConfig())
        ev = evidence_by_school(result)
        self.assertEqual(ev["书画"].status, CURVE_STATUS_IDENTITY_FALLBACK)
        self.assertEqual(ev["书画"].fallback_reason, "NO_PIT_VALID_CALIBRATION_SAMPLES")
        self.assertEqual(result.pava_steps, [])
        lot = result.accepted_candidates[0]
        self.assertAlmostEqual(lot.calibrated_win_prob, 0.37, places=12)
        self.assertEqual(lot.curve_status, CURVE_STATUS_IDENTITY_FALLBACK)


class TestPointInTimeCalibrationSamples(unittest.TestCase):
    def test_future_dated_samples_excluded_before_fitting(self) -> None:
        cfg = CalibrationConfig(min_school_samples=5, min_dispersion_candidates=99)
        past = [
            CalibrationObservation(0.10, 0, school="书画", obs_ts=1774000000),
            CalibrationObservation(0.30, 0, school="书画", obs_ts=1774100000),
            CalibrationObservation(0.50, 1, school="书画", obs_ts=1774200000),
            CalibrationObservation(0.70, 1, school="书画", obs_ts=1774300000),
            CalibrationObservation(0.90, 1, school="书画", obs_ts=1774400000),
        ]
        future = [
            CalibrationObservation(0.05, 1, school="书画", obs_ts=CUT_TS + 100),
            CalibrationObservation(0.97, 0, school="书画", obs_ts=CUT_TS + 200),
        ]
        cand = [make_candidate("LOT-INK", school="书画", raw_prob=0.5)]

        contaminated = calibrate_and_filter_batch(make_batch(cand), past + future, cfg)
        clean = calibrate_and_filter_batch(make_batch(cand), past, cfg)

        self.assertEqual(contaminated.pit_summary["total_loaded_sample_count"], 7)
        self.assertEqual(contaminated.pit_summary["pit_valid_sample_count"], 5)
        self.assertEqual(contaminated.pit_summary["future_excluded_sample_count"], 2)
        ev = evidence_by_school(contaminated)["书画"]
        self.assertEqual(ev.status, CURVE_STATUS_SCHOOL_FITTED)
        self.assertEqual(ev.sample_count, 5)
        self.assertEqual(ev.pit_excluded_count, 2)
        contaminated_lot = contaminated.accepted_candidates[0]
        clean_lot = clean.accepted_candidates[0]
        self.assertAlmostEqual(
            contaminated_lot.calibrated_win_prob, clean_lot.calibrated_win_prob, places=12
        )
        expected = predict_pava(0.5, fit_pava_isotonic(past))
        self.assertAlmostEqual(contaminated_lot.calibrated_win_prob, expected, places=12)

    def test_service_layer_applies_request_ts_pit_filter(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        store.replace_calibration_observations(
            [
                {"raw_score": 0.1, "outcome": 0, "school": "书画", "sample_ts": 1774000000},
                {"raw_score": 0.4, "outcome": 0, "school": "书画", "sample_ts": 1774200000},
                {"raw_score": 0.6, "outcome": 1, "school": "书画", "sample_ts": 1774400000},
                {"raw_score": 0.9, "outcome": 1, "school": "书画", "sample_ts": 1774600000},
                {"raw_score": 0.99, "outcome": 0, "school": "书画", "sample_ts": CUT_TS + 5000},
            ]
        )
        svc = IsotonicAdjustService(store)
        batch = make_batch([make_candidate("LOT-INK", raw_prob=0.6)])
        result = svc.calibrate_batch(batch, config_override=CalibrationConfig(min_school_samples=4))
        self.assertEqual(result.pit_summary["future_excluded_sample_count"], 1)
        self.assertEqual(result.pit_summary["pit_valid_sample_count"], 4)
        report = svc.inspect_calibration_curve(request_ts=CUT_TS)
        self.assertEqual(report["future_excluded_sample_count"], 1)
        self.assertEqual(report["pit_valid_sample_count"], 4)


class TestSchoolScopedOutlierInvariance(unittest.TestCase):
    """The same 书画 target must keep its rejection verdict when other schools/sessions change."""

    def _ink_group(self) -> list[LotPropensityCandidate]:
        return [
            make_candidate("LOT-T-TARGET", school="书画", estimate_mid=1_293_000.0, school_median=500_000.0),
            make_candidate("LOT-C1", school="书画", estimate_mid=452_000.0, school_median=500_000.0),
            make_candidate("LOT-C2", school="书画", estimate_mid=500_000.0, school_median=500_000.0),
            make_candidate("LOT-C3", school="书画", estimate_mid=553_000.0, school_median=500_000.0),
        ]

    def _kiln_intruders(self) -> list[LotPropensityCandidate]:
        return [
            make_candidate("LOT-K-X1", school="瓷器", session_id="SES-KILN-OTHER",
                            estimate_mid=12_450_000.0, school_median=620_000.0),
            make_candidate("LOT-K-X2", school="瓷器", session_id="SES-KILN-OTHER",
                            estimate_mid=18_575_000.0, school_median=620_000.0),
            make_candidate("LOT-K-X3", school="瓷器", session_id="SES-KILN-OTHER",
                            estimate_mid=340_000.0, school_median=620_000.0),
            make_candidate("LOT-K-X4", school="瓷器", session_id="SES-KILN-OTHER",
                            estimate_mid=620_000.0, school_median=620_000.0),
        ]

    def _observations(self) -> list[CalibrationObservation]:
        return [
            CalibrationObservation(0.10, 0, school="书画", obs_ts=1774000000 + i * 100000)
            for i in range(6)
        ]

    def _find_record(self, result, lot_id: str):
        for record in list(result.accepted_candidates) + list(result.ood_rejected_candidates):
            if record.lot_id == lot_id:
                return record
        raise AssertionError(f"lot {lot_id} missing from result")

    def test_target_verdict_and_zscore_invariant_to_other_school_addition(self) -> None:
        cfg = CalibrationConfig()  # defaults: MAD threshold 4.2, min dispersion group 4
        obs = self._observations()

        result_a = calibrate_and_filter_batch(make_batch(self._ink_group()), obs, cfg)
        result_b = calibrate_and_filter_batch(
            make_batch(self._ink_group() + self._kiln_intruders()), obs, cfg
        )

        target_a = self._find_record(result_a, "LOT-T-TARGET")
        target_b = self._find_record(result_b, "LOT-T-TARGET")

        # The constructed target is a genuine school-scoped MAD outlier (>4.2 z, ratio > 2.5).
        self.assertIn("LOG_VALUATION_MAD_OUTLIER", target_a.ood_reasons)
        self.assertGreater(target_a.ood_mad_zscore, cfg.ood_mad_threshold)

        # Adding a whole other-school session with extreme valuations changes nothing for target.
        self.assertEqual(target_a.is_ood_rejected, target_b.is_ood_rejected)
        self.assertEqual(target_a.ood_reasons, target_b.ood_reasons)
        self.assertAlmostEqual(target_a.ood_mad_zscore, target_b.ood_mad_zscore, places=12)
        self.assertAlmostEqual(target_a.estimate_to_median_ratio, target_b.estimate_to_median_ratio, places=12)

        for lot in self._ink_group():
            ra = self._find_record(result_a, lot.lot_id)
            rb = self._find_record(result_b, lot.lot_id)
            self.assertAlmostEqual(ra.ood_mad_zscore, rb.ood_mad_zscore, places=12)
            self.assertEqual(ra.ood_reasons, rb.ood_reasons)

        # Counterexample: a naive POOLED MAD across all schools would let the intruders move
        # the target's scale/center; the school-scoped statistic deliberately does not.
        log_ratios = [
            math.log(max(1.0, c.estimate_mid_cny) / max(1.0, c.school_median_estimate_cny))
            for c in self._ink_group() + self._kiln_intruders()
        ]
        center = statistics.median(log_ratios)
        mad = statistics.median([abs(v - center) for v in log_ratios])
        pooled_scale = max(0.18, 1.4826 * mad)
        target_lr = math.log(1_293_000.0 / 500_000.0)
        pooled_z = abs(target_lr - center) / pooled_scale
        self.assertNotAlmostEqual(pooled_z, target_b.ood_mad_zscore, places=3)

    def test_rank_entry_persists_school_scoped_interception_in_signed_proof(self) -> None:
        """End-to-end through the ranking entry (shared by CLI rank and HTTP /api/rank)."""
        policy = load_policy_file(DEFAULT_POLICY_PATH)
        bundle_a = self._build_entry_bundle(extra_kiln=False)
        bundle_b = self._build_entry_bundle(extra_kiln=True)

        out_a = self._run_entry(bundle_a, policy)
        out_b = self._run_entry(bundle_b, policy)

        self.assertTrue(out_a["proof_verification"]["verified_ok"])
        self.assertTrue(out_b["proof_verification"]["verified_ok"])

        ev_a = out_a["proof_receipt"]["calibration_evidence"]
        ev_b = out_b["proof_receipt"]["calibration_evidence"]
        inter_a = {item["lot_id"]: item for item in ev_a["interceptions"]}
        inter_b = {item["lot_id"]: item for item in ev_b["interceptions"]}

        self.assertIn("LOT-T-TARGET", inter_a)
        self.assertIn("LOT-T-TARGET", inter_b)
        self.assertEqual(inter_a["LOT-T-TARGET"]["reasons"], inter_b["LOT-T-TARGET"]["reasons"])
        self.assertIn("LOG_VALUATION_MAD_OUTLIER", inter_b["LOT-T-TARGET"]["reasons"])
        self.assertAlmostEqual(
            inter_a["LOT-T-TARGET"]["ood_mad_zscore"],
            inter_b["LOT-T-TARGET"]["ood_mad_zscore"],
            places=6,
        )

        schools_a = {c["school"]: c["status"] for c in ev_a["school_curves"]}
        schools_b = {c["school"]: c["status"] for c in ev_b["school_curves"]}
        self.assertEqual(schools_a.get("书画"), CURVE_STATUS_SCHOOL_FITTED)
        self.assertEqual(schools_b.get("书画"), CURVE_STATUS_SCHOOL_FITTED)
        # The newly added other-school session has no own samples -> documented global fallback.
        kiln_record = next(c for c in ev_b["school_curves"] if c["school"] == "瓷器")
        self.assertEqual(kiln_record["status"], CURVE_STATUS_GLOBAL_FALLBACK)
        self.assertEqual(kiln_record["fallback_reason"], FALLBACK_REASON_INSUFFICIENT_SAMPLES)

    @staticmethod
    def _run_entry(bundle: dict, policy: dict) -> dict:
        store = AuctionStore(":memory:")
        try:
            store.load_catalog_bundle(bundle, policy)
            return execute_ranking_pipeline(store, "COL-SH-0891", CUT_TS, use_cache=False)
        finally:
            store.close()

    @classmethod
    def _build_entry_bundle(cls, *, extra_kiln: bool) -> dict:
        ink_lots = [
            {
                "lot_id": "LOT-T-TARGET", "session_id": "SES-INK-T", "title": "边界书画目标",
                "school": "书画", "gallery": "测试画廊", "open_ts": 1775026800, "close_ts": 1775031600,
                "reserve_price_cny": 900000.0, "estimate_mid_cny": 1293000.0,
                "school_median_estimate_cny": 500000.0, "appraisal_confidence": 0.9,
                "historical_slot_pos": 3, "historical_impressions": 120, "historical_bids": 12,
                "watch_count": 30, "base_quality_logit": 0.2,
            },
            {
                "lot_id": "LOT-C1", "session_id": "SES-INK-T", "title": "书画陪拍一",
                "school": "书画", "gallery": "测试画廊", "open_ts": 1775026800, "close_ts": 1775031700,
                "reserve_price_cny": 360000.0, "estimate_mid_cny": 452000.0,
                "school_median_estimate_cny": 500000.0, "appraisal_confidence": 0.88,
                "historical_slot_pos": 4, "historical_impressions": 90, "historical_bids": 8,
                "watch_count": 18, "base_quality_logit": 0.1,
            },
            {
                "lot_id": "LOT-C2", "session_id": "SES-INK-T", "title": "书画陪拍二",
                "school": "书画", "gallery": "测试画廊", "open_ts": 1775026800, "close_ts": 1775031800,
                "reserve_price_cny": 400000.0, "estimate_mid_cny": 500000.0,
                "school_median_estimate_cny": 500000.0, "appraisal_confidence": 0.91,
                "historical_slot_pos": 5, "historical_impressions": 110, "historical_bids": 10,
                "watch_count": 22, "base_quality_logit": 0.0,
            },
            {
                "lot_id": "LOT-C3", "session_id": "SES-INK-T", "title": "书画陪拍三",
                "school": "书画", "gallery": "测试画廊", "open_ts": 1775026800, "close_ts": 1775031900,
                "reserve_price_cny": 440000.0, "estimate_mid_cny": 553000.0,
                "school_median_estimate_cny": 500000.0, "appraisal_confidence": 0.87,
                "historical_slot_pos": 6, "historical_impressions": 80, "historical_bids": 7,
                "watch_count": 15, "base_quality_logit": -0.1,
            },
        ]
        sessions = [
            {
                "session_id": "SES-INK-T", "title": "书画测试场", "venue_hall": "HALL-T",
                "consignor_group": "测试委托组", "valuation_weight": 0.5,
                "effective_start_ts": 1775026800, "effective_end_ts": 1775034000,
                "version": 1, "status": "ACTIVE",
            }
        ]
        lots = list(ink_lots)
        if extra_kiln:
            sessions.append(
                {
                    "session_id": "SES-KILN-T", "title": "瓷器加拍场", "venue_hall": "HALL-K",
                    "consignor_group": "瓷器测试组", "valuation_weight": 0.3,
                    "effective_start_ts": 1775026800, "effective_end_ts": 1775034000,
                    "version": 1, "status": "ACTIVE",
                }
            )
            kiln_specs = [
                ("LOT-K-X1", 12_450_000.0),
                ("LOT-K-X2", 18_575_000.0),
                ("LOT-K-X3", 340_000.0),
                ("LOT-K-X4", 620_000.0),
            ]
            for idx, (lot_id, est) in enumerate(kiln_specs):
                lots.append(
                    {
                        "lot_id": lot_id, "session_id": "SES-KILN-T", "title": f"瓷器加拍-{lot_id}",
                        "school": "瓷器", "gallery": "瓷器测试馆", "open_ts": 1775026800,
                        "close_ts": 1775032000 + idx * 100,
                        "reserve_price_cny": est * 0.8, "estimate_mid_cny": est,
                        "school_median_estimate_cny": 620000.0, "appraisal_confidence": 0.9,
                        "historical_slot_pos": 2 + idx, "historical_impressions": 200,
                        "historical_bids": 20, "watch_count": 40, "base_quality_logit": 0.5,
                    }
                )
        return {
            "request_ts": CUT_TS,
            "collector": {
                "collector_id": "COL-SH-0891", "display_name": "林致远", "verified_tier": "A_PLATINUM",
                "deposit_balance_cny": 1800000.0, "credit_limit_cny": 2600000.0,
                "declared_schools": ["书画", "瓷器"], "preferred_galleries": ["测试画廊"],
                "registration_ts": 1704067200,
            },
            "sessions": sessions,
            "lots": lots,
            "bid_history": [],
            "calibration_samples": [
                {"raw_score": 0.10 + 0.15 * i, "outcome": i % 2, "weight": 1.0,
                 "school": "书画", "sample_ts": 1774000000 + i * 100000}
                for i in range(6)
            ],
        }


class TestProofEvidenceAndEntryAcceptance(unittest.TestCase):
    def _run_spring_pipeline(self, store: AuctionStore) -> dict:
        bundle = json.loads(DEFAULT_DEMO_BUNDLE.read_text(encoding="utf-8"))
        policy = load_policy_file(DEFAULT_POLICY_PATH)
        store.load_catalog_bundle(bundle, policy)
        return execute_ranking_pipeline(store, "COL-SH-0891", int(bundle["request_ts"]), use_cache=False)

    def test_spring_proof_carries_fitted_curves_fallback_and_pit(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        out = self._run_spring_pipeline(store)
        receipt_dict = out["proof_receipt"]
        receipt = CatalogProofReceipt.from_dict(receipt_dict)
        report = verify_catalog_proof(receipt)
        self.assertTrue(report.signature_valid, report.findings)
        self.assertTrue(report.verified_ok, report.findings)

        ev = receipt.calibration_evidence
        self.assertEqual(ev["schema_version"], "school_calibration_evidence/v1")
        statuses = {c["school"]: c for c in ev["school_curves"]}
        self.assertEqual(statuses["书画"]["status"], CURVE_STATUS_SCHOOL_FITTED)
        self.assertEqual(statuses["瓷器"]["status"], CURVE_STATUS_SCHOOL_FITTED)
        self.assertEqual(statuses["当代艺术"]["status"], CURVE_STATUS_SCHOOL_FITTED)
        sparse = statuses["金石器物"]
        self.assertEqual(sparse["status"], CURVE_STATUS_GLOBAL_FALLBACK)
        self.assertEqual(sparse["fallback_reason"], FALLBACK_REASON_INSUFFICIENT_SAMPLES)
        self.assertGreaterEqual(sparse["min_required_samples"], 1)
        self.assertEqual(ev["pit"]["future_excluded_sample_count"], 2)
        self.assertEqual(len(ev["interceptions"]), receipt.ood_rejected_count)
        # The same evidence is surfaced in the ranking summary.
        self.assertIn("金石器物", out["calibration_summary"]["school_curve_fallback"][0]["school"])
        self.assertIn("书画", out["calibration_summary"]["school_curve_fitted"])

    def test_tampered_school_curve_breaks_receipt_signature(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        out = self._run_spring_pipeline(store)
        tampered = json.loads(json.dumps(out["proof_receipt"]))
        tampered["calibration_evidence"]["school_curves"][0]["steps"][0]["calibrated_value"] = 0.01
        receipt = CatalogProofReceipt.from_dict(tampered)
        report = verify_catalog_proof(receipt)
        self.assertFalse(report.signature_valid)
        self.assertIn("RECEIPT_SIGNATURE_MISMATCH", report.findings)

    def test_cli_rank_entry_prints_school_evidence_and_verifies(self) -> None:
        buf = io.StringIO()
        argv = [
            "--db", ":memory:", "rank",
            "--bundle-file", str(DEFAULT_DEMO_BUNDLE),
            "--collector-id", "COL-SH-0891",
            "--request-ts", "1775030400",
            "--no-cache",
        ]
        with redirect_stdout(buf):
            code = cli_main(argv)
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        evidence = payload["proof_receipt"]["calibration_evidence"]
        self.assertEqual(len(evidence["school_curves"]), 4)
        self.assertTrue(payload["proof_verification"]["verified_ok"])
        fallback_schools = {
            item["school"] for item in evidence["school_curves"]
            if item["status"] == CURVE_STATUS_GLOBAL_FALLBACK
        }
        self.assertIn("金石器物", fallback_schools)

    def test_store_persists_school_and_ts_columns_with_legacy_migration(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        store.replace_calibration_observations(
            [{"raw_score": 0.5, "outcome": 1, "school": "书画", "sample_ts": 1774000000}]
        )
        rows = store.list_calibration_observations()
        obs = CalibrationObservation.from_dict(rows[0])
        self.assertEqual(obs.school, "书画")
        self.assertEqual(obs.obs_ts, 1774000000)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "legacy.sqlite3"
            legacy = sqlite3.connect(db_file)
            legacy.executescript(
                """
                CREATE TABLE calibration_observations (
                    obs_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    raw_score REAL NOT NULL,
                    outcome INTEGER NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    batch_tag TEXT NOT NULL DEFAULT 'default'
                );
                """
            )
            legacy.commit()
            legacy.close()
            migrated = AuctionStore(db_file)
            try:
                migrated.replace_calibration_observations(
                    [{"raw_score": 0.7, "outcome": 0, "school": "瓷器", "obs_ts": 123}]
                )
                rows = migrated.list_calibration_observations()
                self.assertEqual(CalibrationObservation.from_dict(rows[0]).school, "瓷器")
                self.assertEqual(CalibrationObservation.from_dict(rows[0]).obs_ts, 123)
            finally:
                migrated.close()


if __name__ == "__main__":
    unittest.main()
