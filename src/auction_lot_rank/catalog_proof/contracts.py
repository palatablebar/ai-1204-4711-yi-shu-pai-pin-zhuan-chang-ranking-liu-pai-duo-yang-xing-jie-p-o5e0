"""Contracts for ranking policy version tracking, quota conservation audit, and proof receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QuotaAuditLine:
    session_id: str
    consignor_group: str
    allocated_slots: int
    filled_slots: int
    spillover_slots: int
    delta_slots: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "QuotaAuditLine":
        return cls(
            session_id=str(raw["session_id"]),
            consignor_group=str(raw["consignor_group"]),
            allocated_slots=int(raw["allocated_slots"]),
            filled_slots=int(raw["filled_slots"]),
            spillover_slots=int(raw["spillover_slots"]),
            delta_slots=int(raw["delta_slots"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "consignor_group": self.consignor_group,
            "allocated_slots": self.allocated_slots,
            "filled_slots": self.filled_slots,
            "spillover_slots": self.spillover_slots,
            "delta_slots": self.delta_slots,
        }


@dataclass(frozen=True)
class CatalogProofReceipt:
    receipt_id: str
    collector_id: str
    request_ts: int
    policy_version: str
    policy_digest: str
    state_digest: str
    session_versions: dict[str, int]
    effective_slots: int
    allocated_slot_sum: int
    filled_slot_sum: int
    quota_conserved: bool
    displayed_lot_ids: tuple[str, ...]
    displayed_schools: tuple[str, ...]
    evicted_closed_count: int
    window_conflict_count: int
    ood_rejected_count: int
    reserve_filtered_count: int
    ece_before: float
    ece_after: float
    school_switch_rate: float
    cache_status: str
    stale_cache_rejected: bool
    quota_audit: list[QuotaAuditLine] = field(default_factory=list)
    #: Signed M4 evidence: per-school PAVA curves, fallback basis/reasons, PIT accounting,
    #: school-scoped dispersion and the full OOD interception list (TRAP-56).
    calibration_evidence: dict[str, Any] = field(default_factory=dict)
    receipt_signature: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CatalogProofReceipt":
        return cls(
            receipt_id=str(raw["receipt_id"]),
            collector_id=str(raw["collector_id"]),
            request_ts=int(raw["request_ts"]),
            policy_version=str(raw["policy_version"]),
            policy_digest=str(raw["policy_digest"]),
            state_digest=str(raw["state_digest"]),
            session_versions={str(k): int(v) for k, v in raw.get("session_versions", {}).items()},
            effective_slots=int(raw["effective_slots"]),
            allocated_slot_sum=int(raw["allocated_slot_sum"]),
            filled_slot_sum=int(raw["filled_slot_sum"]),
            quota_conserved=bool(raw["quota_conserved"]),
            displayed_lot_ids=tuple(str(x) for x in raw.get("displayed_lot_ids", ())),
            displayed_schools=tuple(str(x) for x in raw.get("displayed_schools", ())),
            evicted_closed_count=int(raw["evicted_closed_count"]),
            window_conflict_count=int(raw["window_conflict_count"]),
            ood_rejected_count=int(raw["ood_rejected_count"]),
            reserve_filtered_count=int(raw["reserve_filtered_count"]),
            ece_before=float(raw["ece_before"]),
            ece_after=float(raw["ece_after"]),
            school_switch_rate=float(raw["school_switch_rate"]),
            cache_status=str(raw["cache_status"]),
            stale_cache_rejected=bool(raw["stale_cache_rejected"]),
            quota_audit=[QuotaAuditLine.from_dict(item) for item in raw.get("quota_audit", [])],
            calibration_evidence=dict(raw.get("calibration_evidence") or {}),
            receipt_signature=str(raw.get("receipt_signature", "")),
        )

    def core_payload(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "policy_version": self.policy_version,
            "policy_digest": self.policy_digest,
            "state_digest": self.state_digest,
            "session_versions": dict(sorted(self.session_versions.items())),
            "effective_slots": self.effective_slots,
            "allocated_slot_sum": self.allocated_slot_sum,
            "filled_slot_sum": self.filled_slot_sum,
            "quota_conserved": self.quota_conserved,
            "displayed_lot_ids": list(self.displayed_lot_ids),
            "displayed_schools": list(self.displayed_schools),
            "evicted_closed_count": self.evicted_closed_count,
            "window_conflict_count": self.window_conflict_count,
            "ood_rejected_count": self.ood_rejected_count,
            "reserve_filtered_count": self.reserve_filtered_count,
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "school_switch_rate": round(self.school_switch_rate, 6),
            "cache_status": self.cache_status,
            "stale_cache_rejected": self.stale_cache_rejected,
            "quota_audit": [line.to_dict() for line in self.quota_audit],
            "calibration_evidence": dict(self.calibration_evidence),
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.core_payload()
        data["receipt_id"] = self.receipt_id
        data["receipt_signature"] = self.receipt_signature
        return data


@dataclass(frozen=True)
class ProofVerificationReport:
    receipt_id: str
    signature_valid: bool
    quota_math_valid: bool
    state_current: bool
    verified_ok: bool
    findings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "signature_valid": self.signature_valid,
            "quota_math_valid": self.quota_math_valid,
            "state_current": self.state_current,
            "verified_ok": self.verified_ok,
            "findings": list(self.findings),
        }
