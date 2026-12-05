"""Service facade for M7 catalog_proof."""

from __future__ import annotations

from auction_lot_rank.catalog_proof.contracts import (
    CatalogProofReceipt,
    ProofVerificationReport,
)
from auction_lot_rank.catalog_proof.receipt_auditor import (
    build_catalog_proof_receipt,
    verify_catalog_proof,
)
from auction_lot_rank.closing_urgency.contracts import UrgencyEvaluationBatch
from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.isotonic_adjust.contracts import CalibrationBatchResult
from auction_lot_rank.reserve_guard.contracts import GuardedCatalogResult
from auction_lot_rank.school_mmr.contracts import SchoolMmrBatch


class CatalogProofService:
    """Issues, persists, and verifies pre-closing auction catalog ranking proof receipts."""

    def __init__(self, store: AuctionStore) -> None:
        self._store = store

    def issue_and_persist_receipt(
        self,
        *,
        urgency_batch: UrgencyEvaluationBatch,
        calibration_result: CalibrationBatchResult,
        mmr_batch: SchoolMmrBatch,
        guarded_result: GuardedCatalogResult,
    ) -> CatalogProofReceipt:
        meta = self._store.get_policy_meta()
        receipt = build_catalog_proof_receipt(
            policy_version=meta["policy_version"],
            policy_digest=meta["policy_digest"],
            urgency_batch=urgency_batch,
            calibration_result=calibration_result,
            mmr_batch=mmr_batch,
            guarded_result=guarded_result,
        )
        self._store.save_proof_receipt(receipt.to_dict())
        return receipt

    def verify_receipt(
        self,
        receipt: CatalogProofReceipt,
        *,
        check_live_state: bool = True,
    ) -> ProofVerificationReport:
        live_digest = self._store.compute_live_state_digest() if check_live_state else None
        return verify_catalog_proof(receipt, live_state_digest=live_digest)

    def list_recent_receipts(self, limit: int = 10) -> list[CatalogProofReceipt]:
        raw_list = self._store.list_proof_receipts(limit=limit)
        return [CatalogProofReceipt.from_dict(item) for item in raw_list]

    def verify_latest_receipt(self) -> ProofVerificationReport:
        recent = self.list_recent_receipts(limit=1)
        if not recent:
            raise KeyError("No catalog proof receipts have been recorded yet.")
        return self.verify_receipt(recent[0], check_live_state=True)
