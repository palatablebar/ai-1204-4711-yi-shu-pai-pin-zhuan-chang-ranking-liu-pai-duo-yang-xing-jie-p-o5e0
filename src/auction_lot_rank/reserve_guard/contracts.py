"""Contracts for reserve price guardrails, largest-remainder quotas, and versioned cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReserveGuardConfig:
    max_reserve_to_credit_ratio: float = 1.25
    cache_ttl_seconds: int = 900
    enforce_consignor_quotas: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ReserveGuardConfig":
        if not raw:
            return cls()
        return cls(
            max_reserve_to_credit_ratio=max(0.1, float(raw.get("max_reserve_to_credit_ratio", 1.25))),
            cache_ttl_seconds=max(0, int(raw.get("cache_ttl_seconds", 900))),
            enforce_consignor_quotas=bool(raw.get("enforce_consignor_quotas", True)),
        )


@dataclass(frozen=True)
class SessionQuotaPlan:
    session_id: str
    consignor_group: str
    valuation_weight: float
    exact_quota: float
    allocated_slots: int
    filled_slots: int
    spillover_slots: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SessionQuotaPlan":
        return cls(
            session_id=str(raw["session_id"]),
            consignor_group=str(raw["consignor_group"]),
            valuation_weight=float(raw["valuation_weight"]),
            exact_quota=float(raw["exact_quota"]),
            allocated_slots=int(raw["allocated_slots"]),
            filled_slots=int(raw["filled_slots"]),
            spillover_slots=int(raw["spillover_slots"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "consignor_group": self.consignor_group,
            "valuation_weight": round(self.valuation_weight, 6),
            "exact_quota": round(self.exact_quota, 6),
            "allocated_slots": self.allocated_slots,
            "filled_slots": self.filled_slots,
            "spillover_slots": self.spillover_slots,
        }


@dataclass(frozen=True)
class GuardFilteredLot:
    lot_id: str
    session_id: str
    reserve_price_cny: float
    collector_max_reserve_cny: float
    filter_reason: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GuardFilteredLot":
        return cls(
            lot_id=str(raw["lot_id"]),
            session_id=str(raw["session_id"]),
            reserve_price_cny=float(raw["reserve_price_cny"]),
            collector_max_reserve_cny=float(raw["collector_max_reserve_cny"]),
            filter_reason=str(raw["filter_reason"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "session_id": self.session_id,
            "reserve_price_cny": self.reserve_price_cny,
            "collector_max_reserve_cny": round(self.collector_max_reserve_cny, 2),
            "filter_reason": self.filter_reason,
        }


@dataclass(frozen=True)
class GuardedCatalogResult:
    collector_id: str
    request_ts: int
    state_digest: str
    requested_slots: int
    effective_slots: int
    quota_conserved: bool
    cache_status: str
    stale_cache_rejected: bool
    previous_cached_digest: str | None
    quota_plans: list[SessionQuotaPlan] = field(default_factory=list)
    filtered_lots: list[GuardFilteredLot] = field(default_factory=list)
    displayed_lots: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_cached_payload(
        cls,
        payload: dict[str, Any],
        *,
        cache_status: str,
        stale_cache_rejected: bool,
        previous_cached_digest: str | None = None,
    ) -> "GuardedCatalogResult":
        return cls(
            collector_id=str(payload["collector_id"]),
            request_ts=int(payload["request_ts"]),
            state_digest=str(payload["state_digest"]),
            requested_slots=int(payload["requested_slots"]),
            effective_slots=int(payload["effective_slots"]),
            quota_conserved=bool(payload["quota_conserved"]),
            cache_status=cache_status,
            stale_cache_rejected=stale_cache_rejected,
            previous_cached_digest=previous_cached_digest,
            quota_plans=[SessionQuotaPlan.from_dict(p) for p in payload.get("quota_plans", [])],
            filtered_lots=[GuardFilteredLot.from_dict(f) for f in payload.get("filtered_lots", [])],
            displayed_lots=list(payload.get("displayed_lots", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "state_digest": self.state_digest,
            "requested_slots": self.requested_slots,
            "effective_slots": self.effective_slots,
            "quota_conserved": self.quota_conserved,
            "cache_status": self.cache_status,
            "stale_cache_rejected": self.stale_cache_rejected,
            "previous_cached_digest": self.previous_cached_digest,
            "quota_plans": [p.to_dict() for p in self.quota_plans],
            "filtered_lots": [f.to_dict() for f in self.filtered_lots],
            "displayed_lots": list(self.displayed_lots),
        }
