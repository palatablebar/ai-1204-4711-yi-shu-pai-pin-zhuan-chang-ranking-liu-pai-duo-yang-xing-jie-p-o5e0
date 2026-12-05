"""Contracts for closing-countdown half-open windows and session overlap detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SessionScheduleRecord:
    session_id: str
    title: str
    venue_hall: str
    consignor_group: str
    valuation_weight: float
    effective_start_ts: int
    effective_end_ts: int
    version: int
    status: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SessionScheduleRecord":
        return cls(
            session_id=str(raw["session_id"]),
            title=str(raw["title"]),
            venue_hall=str(raw["venue_hall"]),
            consignor_group=str(raw["consignor_group"]),
            valuation_weight=float(raw["valuation_weight"]),
            effective_start_ts=int(raw["effective_start_ts"]),
            effective_end_ts=int(raw["effective_end_ts"]),
            version=int(raw.get("version", 1)),
            status=str(raw.get("status", "ACTIVE")).upper(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "venue_hall": self.venue_hall,
            "consignor_group": self.consignor_group,
            "valuation_weight": round(self.valuation_weight, 6),
            "effective_start_ts": self.effective_start_ts,
            "effective_end_ts": self.effective_end_ts,
            "version": self.version,
            "status": self.status,
        }


@dataclass(frozen=True)
class AuctionLotRecord:
    lot_id: str
    session_id: str
    title: str
    school: str
    gallery: str
    open_ts: int
    close_ts: int
    reserve_price_cny: float
    estimate_mid_cny: float
    school_median_estimate_cny: float
    appraisal_confidence: float
    historical_slot_pos: int
    historical_impressions: int
    historical_bids: int
    watch_count: int
    base_quality_logit: float
    lot_version: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AuctionLotRecord":
        return cls(
            lot_id=str(raw["lot_id"]),
            session_id=str(raw["session_id"]),
            title=str(raw["title"]),
            school=str(raw["school"]),
            gallery=str(raw["gallery"]),
            open_ts=int(raw["open_ts"]),
            close_ts=int(raw["close_ts"]),
            reserve_price_cny=float(raw["reserve_price_cny"]),
            estimate_mid_cny=float(raw["estimate_mid_cny"]),
            school_median_estimate_cny=float(raw["school_median_estimate_cny"]),
            appraisal_confidence=float(raw["appraisal_confidence"]),
            historical_slot_pos=max(1, int(raw["historical_slot_pos"])),
            historical_impressions=max(0, int(raw["historical_impressions"])),
            historical_bids=max(0, int(raw["historical_bids"])),
            watch_count=max(0, int(raw["watch_count"])),
            base_quality_logit=float(raw["base_quality_logit"]),
            lot_version=int(raw.get("lot_version", 1)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "session_id": self.session_id,
            "title": self.title,
            "school": self.school,
            "gallery": self.gallery,
            "open_ts": self.open_ts,
            "close_ts": self.close_ts,
            "reserve_price_cny": self.reserve_price_cny,
            "estimate_mid_cny": self.estimate_mid_cny,
            "school_median_estimate_cny": self.school_median_estimate_cny,
            "appraisal_confidence": self.appraisal_confidence,
            "historical_slot_pos": self.historical_slot_pos,
            "historical_impressions": self.historical_impressions,
            "historical_bids": self.historical_bids,
            "watch_count": self.watch_count,
            "base_quality_logit": self.base_quality_logit,
            "lot_version": self.lot_version,
        }


@dataclass(frozen=True)
class UrgencyBandRule:
    name: str
    lower_sec: int
    upper_sec: int
    weight: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "UrgencyBandRule":
        lower = int(raw["lower_sec"])
        upper = int(raw["upper_sec"])
        if upper <= lower:
            raise ValueError(f"Urgency band upper_sec must exceed lower_sec: {raw}")
        return cls(
            name=str(raw["name"]),
            lower_sec=lower,
            upper_sec=upper,
            weight=float(raw["weight"]),
        )


@dataclass(frozen=True)
class WindowConflict:
    venue_hall: str
    session_a: str
    session_b: str
    overlap_start_ts: int
    overlap_end_ts: int
    overlap_seconds: int
    conflict_code: str = "SESSION_WINDOW_OVERLAP"

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue_hall": self.venue_hall,
            "session_a": self.session_a,
            "session_b": self.session_b,
            "overlap_start_ts": self.overlap_start_ts,
            "overlap_end_ts": self.overlap_end_ts,
            "overlap_seconds": self.overlap_seconds,
            "conflict_code": self.conflict_code,
        }


@dataclass(frozen=True)
class LotUrgencyAssessment:
    lot: AuctionLotRecord
    session_version: int
    remaining_seconds: int
    band_name: str
    band_weight: float
    urgency_score: float
    is_active: bool
    eviction_reason: str | None = None
    has_session_conflict: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot.lot_id,
            "session_id": self.lot.session_id,
            "session_version": self.session_version,
            "remaining_seconds": self.remaining_seconds,
            "band_name": self.band_name,
            "band_weight": round(self.band_weight, 4),
            "urgency_score": round(self.urgency_score, 6),
            "is_active": self.is_active,
            "eviction_reason": self.eviction_reason,
            "has_session_conflict": self.has_session_conflict,
        }


@dataclass(frozen=True)
class UrgencyEvaluationBatch:
    request_ts: int
    state_digest: str
    sessions: dict[str, SessionScheduleRecord]
    active_assessments: list[LotUrgencyAssessment]
    evicted_assessments: list[LotUrgencyAssessment]
    window_conflicts: list[WindowConflict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_ts": self.request_ts,
            "state_digest": self.state_digest,
            "active_count": len(self.active_assessments),
            "evicted_count": len(self.evicted_assessments),
            "conflict_count": len(self.window_conflicts),
            "window_conflicts": [c.to_dict() for c in self.window_conflicts],
            "active_assessments": [a.to_dict() for a in self.active_assessments],
            "evicted_assessments": [a.to_dict() for a in self.evicted_assessments],
        }
