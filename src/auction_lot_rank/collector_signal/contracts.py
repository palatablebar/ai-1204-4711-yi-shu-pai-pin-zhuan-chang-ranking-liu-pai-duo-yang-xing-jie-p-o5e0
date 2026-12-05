"""Contracts for collector qualification parsing and Point-in-Time historical features."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


TIER_MULTIPLIERS: dict[str, float] = {
    "S_DIAMOND": 1.35,
    "A_PLATINUM": 1.15,
    "B_GOLD": 1.00,
    "C_STANDARD": 0.80,
}


@dataclass(frozen=True)
class CollectorProfileRecord:
    collector_id: str
    display_name: str
    verified_tier: str
    deposit_balance_cny: float
    credit_limit_cny: float
    declared_schools: tuple[str, ...]
    preferred_galleries: tuple[str, ...]
    registration_ts: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CollectorProfileRecord":
        return cls(
            collector_id=str(raw["collector_id"]),
            display_name=str(raw["display_name"]),
            verified_tier=str(raw["verified_tier"]).upper(),
            deposit_balance_cny=max(0.0, float(raw["deposit_balance_cny"])),
            credit_limit_cny=max(0.0, float(raw["credit_limit_cny"])),
            declared_schools=tuple(str(item) for item in raw.get("declared_schools", ())),
            preferred_galleries=tuple(str(item) for item in raw.get("preferred_galleries", ())),
            registration_ts=int(raw["registration_ts"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "display_name": self.display_name,
            "verified_tier": self.verified_tier,
            "deposit_balance_cny": self.deposit_balance_cny,
            "credit_limit_cny": self.credit_limit_cny,
            "declared_schools": list(self.declared_schools),
            "preferred_galleries": list(self.preferred_galleries),
            "registration_ts": self.registration_ts,
        }


@dataclass(frozen=True)
class CollectorBidEvent:
    event_id: str
    collector_id: str
    lot_id: str
    school: str
    gallery: str
    event_type: str
    amount_cny: float
    event_ts: int
    won: bool

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CollectorBidEvent":
        return cls(
            event_id=str(raw["event_id"]),
            collector_id=str(raw["collector_id"]),
            lot_id=str(raw["lot_id"]),
            school=str(raw["school"]),
            gallery=str(raw["gallery"]),
            event_type=str(raw["event_type"]).lower(),
            amount_cny=max(0.0, float(raw.get("amount_cny", 0.0))),
            event_ts=int(raw["event_ts"]),
            won=bool(int(raw.get("won", 0))),
        )


@dataclass(frozen=True)
class CollectorQualification:
    collector_id: str
    verified_tier: str
    tier_multiplier: float
    effective_buying_power_cny: float
    is_bid_eligible: bool
    account_tenure_days: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "verified_tier": self.verified_tier,
            "tier_multiplier": round(self.tier_multiplier, 4),
            "effective_buying_power_cny": round(self.effective_buying_power_cny, 2),
            "is_bid_eligible": self.is_bid_eligible,
            "account_tenure_days": round(self.account_tenure_days, 2),
        }


@dataclass(frozen=True)
class CollectorFeatureVector:
    collector_id: str
    request_ts: int
    qualification: CollectorQualification
    pit_event_count: int
    pit_bid_count: int
    pit_win_rate: float
    pit_bid_to_view_ratio: float
    pit_mean_bid_cny: float
    school_affinity: dict[str, float] = field(default_factory=dict)
    gallery_affinity: dict[str, float] = field(default_factory=dict)
    leaked_future_events_dropped: int = 0
    latest_pit_event_ts: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "qualification": self.qualification.to_dict(),
            "pit_event_count": self.pit_event_count,
            "pit_bid_count": self.pit_bid_count,
            "pit_win_rate": round(self.pit_win_rate, 6),
            "pit_bid_to_view_ratio": round(self.pit_bid_to_view_ratio, 6),
            "pit_mean_bid_cny": round(self.pit_mean_bid_cny, 2),
            "school_affinity": {k: round(v, 6) for k, v in sorted(self.school_affinity.items())},
            "gallery_affinity": {k: round(v, 6) for k, v in sorted(self.gallery_affinity.items())},
            "leaked_future_events_dropped": self.leaked_future_events_dropped,
            "latest_pit_event_ts": self.latest_pit_event_ts,
        }
