"""Tamper-evident catalog proof generator and quota-conservation verifier."""

from __future__ import annotations

import hashlib
import json

from auction_lot_rank.catalog_proof.contracts import (
    CatalogProofReceipt,
    ProofVerificationReport,
    QuotaAuditLine,
)
from auction_lot_rank.closing_urgency.contracts import UrgencyEvaluationBatch
from auction_lot_rank.isotonic_adjust.contracts import CalibrationBatchResult
from auction_lot_rank.reserve_guard.contracts import GuardedCatalogResult
from auction_lot_rank.school_mmr.contracts import SchoolMmrBatch


def sign_receipt_payload(core_payload: dict[str, object]) -> str:
    serialized = json.dumps(
        core_payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def build_catalog_proof_receipt(
    *,
    policy_version: str,
    policy_digest: str,
    urgency_batch: UrgencyEvaluationBatch,
    calibration_result: CalibrationBatchResult,
    mmr_batch: SchoolMmrBatch,
    guarded_result: GuardedCatalogResult,
) -> CatalogProofReceipt:
    """Assemble a version-bound, quota-audited pre-closing catalog proof receipt."""
    session_versions = {
        sid: sess.version
        for sid, sess in sorted(urgency_batch.sessions.items())
    }
    audit_lines: list[QuotaAuditLine] = []
    for plan in guarded_result.quota_plans:
        audit_lines.append(
            QuotaAuditLine(
                session_id=plan.session_id,
                consignor_group=plan.consignor_group,
                allocated_slots=plan.allocated_slots,
                filled_slots=plan.filled_slots,
                spillover_slots=plan.spillover_slots,
                delta_slots=plan.filled_slots - plan.allocated_slots,
            )
        )

    allocated_sum = sum(line.allocated_slots for line in audit_lines)
    filled_sum = sum(line.filled_slots for line in audit_lines)
    displayed_ids = tuple(str(item["lot_id"]) for item in guarded_result.displayed_lots)
    displayed_schools = tuple(str(item["school"]) for item in guarded_result.displayed_lots)

    quota_conserved = (
        guarded_result.quota_conserved
        and allocated_sum == guarded_result.effective_slots
        and filled_sum == len(displayed_ids)
    )

    calibration_evidence = calibration_result.evidence_payload()

    draft = CatalogProofReceipt(
        receipt_id="",
        collector_id=guarded_result.collector_id,
        request_ts=guarded_result.request_ts,
        policy_version=policy_version,
        policy_digest=policy_digest,
        state_digest=guarded_result.state_digest,
        session_versions=session_versions,
        effective_slots=guarded_result.effective_slots,
        allocated_slot_sum=allocated_sum,
        filled_slot_sum=filled_sum,
        quota_conserved=quota_conserved,
        displayed_lot_ids=displayed_ids,
        displayed_schools=displayed_schools,
        evicted_closed_count=len(urgency_batch.evicted_assessments),
        window_conflict_count=len(urgency_batch.window_conflicts),
        ood_rejected_count=len(calibration_result.ood_rejected_candidates),
        reserve_filtered_count=len(guarded_result.filtered_lots),
        ece_before=calibration_result.ece_before,
        ece_after=calibration_result.ece_after,
        school_switch_rate=mmr_batch.school_switch_rate,
        cache_status=guarded_result.cache_status,
        stale_cache_rejected=guarded_result.stale_cache_rejected,
        quota_audit=audit_lines,
        calibration_evidence=calibration_evidence,
        receipt_signature="",
    )
    signature = sign_receipt_payload(draft.core_payload())
    receipt_id = f"PRF-{signature[:16].upper()}"
    return CatalogProofReceipt(
        receipt_id=receipt_id,
        collector_id=draft.collector_id,
        request_ts=draft.request_ts,
        policy_version=draft.policy_version,
        policy_digest=draft.policy_digest,
        state_digest=draft.state_digest,
        session_versions=draft.session_versions,
        effective_slots=draft.effective_slots,
        allocated_slot_sum=draft.allocated_slot_sum,
        filled_slot_sum=draft.filled_slot_sum,
        quota_conserved=draft.quota_conserved,
        displayed_lot_ids=draft.displayed_lot_ids,
        displayed_schools=draft.displayed_schools,
        evicted_closed_count=draft.evicted_closed_count,
        window_conflict_count=draft.window_conflict_count,
        ood_rejected_count=draft.ood_rejected_count,
        reserve_filtered_count=draft.reserve_filtered_count,
        ece_before=draft.ece_before,
        ece_after=draft.ece_after,
        school_switch_rate=draft.school_switch_rate,
        cache_status=draft.cache_status,
        stale_cache_rejected=draft.stale_cache_rejected,
        quota_audit=draft.quota_audit,
        calibration_evidence=draft.calibration_evidence,
        receipt_signature=signature,
    )


def verify_catalog_proof(
    receipt: CatalogProofReceipt,
    *,
    live_state_digest: str | None = None,
) -> ProofVerificationReport:
    """Verify cryptographic receipt signature, slot conservation math, and version currency."""
    findings: list[str] = []
    expected_sig = sign_receipt_payload(receipt.core_payload())
    sig_valid = expected_sig == receipt.receipt_signature
    if not sig_valid:
        findings.append("RECEIPT_SIGNATURE_MISMATCH")

    alloc_sum = sum(line.allocated_slots for line in receipt.quota_audit)
    fill_sum = sum(line.filled_slots for line in receipt.quota_audit)
    quota_math_ok = (
        receipt.quota_conserved
        and alloc_sum == receipt.effective_slots
        and alloc_sum == receipt.allocated_slot_sum
        and fill_sum == len(receipt.displayed_lot_ids)
        and fill_sum == receipt.filled_slot_sum
    )
    if not quota_math_ok:
        findings.append("QUOTA_CONSERVATION_MISMATCH")

    if len(set(receipt.displayed_lot_ids)) != len(receipt.displayed_lot_ids):
        quota_math_ok = False
        findings.append("DUPLICATE_DISPLAYED_LOT_ID")

    state_current = True
    if live_state_digest is not None and receipt.state_digest != live_state_digest:
        state_current = False
        findings.append("RECEIPT_SUPERSEDED_BY_STATE_CHANGE")

    verified = sig_valid and quota_math_ok
    return ProofVerificationReport(
        receipt_id=receipt.receipt_id,
        signature_valid=sig_valid,
        quota_math_valid=quota_math_ok,
        state_current=state_current,
        verified_ok=verified,
        findings=tuple(findings),
    )
