"""Dedicated unit tests for M7 catalog_proof."""

from __future__ import annotations

import unittest

from auction_lot_rank.catalog_proof import (
    CatalogProofReceipt,
    CatalogProofService,
)
from auction_lot_rank.catalog_proof.receipt_auditor import (
    build_catalog_proof_receipt,
    verify_catalog_proof,
)
from auction_lot_rank.closing_urgency import (
    SessionScheduleRecord,
    UrgencyEvaluationBatch,
)
from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.isotonic_adjust import CalibrationBatchResult
from auction_lot_rank.reserve_guard import GuardedCatalogResult, SessionQuotaPlan
from auction_lot_rank.school_mmr import SchoolMmrBatch


class TestCatalogProof(unittest.TestCase):
    def _fixture_components(self, state_digest: str = "state-digest-001") -> tuple[
        UrgencyEvaluationBatch,
        CalibrationBatchResult,
        SchoolMmrBatch,
        GuardedCatalogResult,
    ]:
        sessions = {
            "SES-A": SessionScheduleRecord("SES-A", "书画", "HALL_A", "组A", 0.6, 1000, 9000, 1, "ACTIVE"),
            "SES-B": SessionScheduleRecord("SES-B", "瓷器", "HALL_B", "组B", 0.4, 1000, 9000, 1, "ACTIVE"),
        }
        urgency = UrgencyEvaluationBatch(1775030400, state_digest, sessions, [], [], [])
        calib = CalibrationBatchResult("COL-1", 1775030400, state_digest, 0.22, 0.08, [], [], [])
        mmr = SchoolMmrBatch("COL-1", 1775030400, state_digest, 2, 1, 1.0, ("L1", "L2"), [])
        guarded = GuardedCatalogResult(
            collector_id="COL-1",
            request_ts=1775030400,
            state_digest=state_digest,
            requested_slots=2,
            effective_slots=2,
            quota_conserved=True,
            cache_status="MISS_COMPUTED",
            stale_cache_rejected=False,
            previous_cached_digest=None,
            quota_plans=[
                SessionQuotaPlan("SES-A", "组A", 0.6, 1.2, 1, 1, 0),
                SessionQuotaPlan("SES-B", "组B", 0.4, 0.8, 1, 1, 0),
            ],
            filtered_lots=[],
            displayed_lots=[
                {"lot_id": "L1", "school": "书画", "session_id": "SES-A"},
                {"lot_id": "L2", "school": "瓷器", "session_id": "SES-B"},
            ],
        )
        return urgency, calib, mmr, guarded

    def test_receipt_signature_and_quota_conservation_verification(self) -> None:
        urgency, calib, mmr, guarded = self._fixture_components()
        receipt = build_catalog_proof_receipt(
            policy_version="v2026.04.1",
            policy_digest="pol-001",
            urgency_batch=urgency,
            calibration_result=calib,
            mmr_batch=mmr,
            guarded_result=guarded,
        )
        report = verify_catalog_proof(receipt, live_state_digest="state-digest-001")
        self.assertTrue(report.verified_ok)
        self.assertTrue(report.signature_valid)
        self.assertTrue(report.quota_math_valid)
        self.assertTrue(report.state_current)
        self.assertEqual(report.findings, ())

    def test_tampered_displayed_lots_breaks_signature(self) -> None:
        urgency, calib, mmr, guarded = self._fixture_components()
        receipt = build_catalog_proof_receipt(
            policy_version="v2026.04.1",
            policy_digest="pol-001",
            urgency_batch=urgency,
            calibration_result=calib,
            mmr_batch=mmr,
            guarded_result=guarded,
        )
        tampered_dict = receipt.to_dict()
        tampered_dict["displayed_lot_ids"] = ["L2", "L1"]
        tampered = CatalogProofReceipt.from_dict(tampered_dict)
        report = verify_catalog_proof(tampered, live_state_digest="state-digest-001")
        self.assertFalse(report.signature_valid)
        self.assertFalse(report.verified_ok)
        self.assertIn("RECEIPT_SIGNATURE_MISMATCH", report.findings)

    def test_session_mutation_marks_previous_receipt_superseded(self) -> None:
        urgency, calib, mmr, guarded = self._fixture_components("digest-v1")
        receipt = build_catalog_proof_receipt(
            policy_version="v1",
            policy_digest="pol-1",
            urgency_batch=urgency,
            calibration_result=calib,
            mmr_batch=mmr,
            guarded_result=guarded,
        )
        report = verify_catalog_proof(receipt, live_state_digest="digest-v2")
        self.assertTrue(report.signature_valid)
        self.assertFalse(report.state_current)
        self.assertIn("RECEIPT_SUPERSEDED_BY_STATE_CHANGE", report.findings)

    def test_quota_conservation_mismatch_detected(self) -> None:
        urgency, calib, mmr, guarded = self._fixture_components()
        bad_guarded = GuardedCatalogResult(
            collector_id=guarded.collector_id,
            request_ts=guarded.request_ts,
            state_digest=guarded.state_digest,
            requested_slots=3,
            effective_slots=3,
            quota_conserved=False,
            cache_status="MISS_COMPUTED",
            stale_cache_rejected=False,
            previous_cached_digest=None,
            quota_plans=guarded.quota_plans,
            filtered_lots=[],
            displayed_lots=guarded.displayed_lots,
        )
        receipt = build_catalog_proof_receipt(
            policy_version="v1",
            policy_digest="pol-1",
            urgency_batch=urgency,
            calibration_result=calib,
            mmr_batch=mmr,
            guarded_result=bad_guarded,
        )
        report = verify_catalog_proof(receipt)
        self.assertFalse(report.quota_math_valid)
        self.assertFalse(report.verified_ok)
        self.assertIn("QUOTA_CONSERVATION_MISMATCH", report.findings)

    def test_proof_service_persists_and_lists_receipts(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_policy({"policy_version": "v2026.04.1"})
        digest = store.compute_live_state_digest()
        urgency, calib, mmr, guarded = self._fixture_components(digest)

        svc = CatalogProofService(store)
        issued = svc.issue_and_persist_receipt(
            urgency_batch=urgency,
            calibration_result=calib,
            mmr_batch=mmr,
            guarded_result=guarded,
        )
        recent = svc.list_recent_receipts(limit=5)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0].receipt_id, issued.receipt_id)
        latest_check = svc.verify_latest_receipt()
        self.assertTrue(latest_check.verified_ok)
        self.assertTrue(latest_check.state_current)


if __name__ == "__main__":
    unittest.main()
