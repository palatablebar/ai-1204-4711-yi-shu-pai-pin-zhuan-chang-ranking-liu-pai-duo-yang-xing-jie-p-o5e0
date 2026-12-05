"""Contracts for IPS position-debiased bid propensity ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IpsConfig:
    position_decay_eta: float = 0.65
    min_propensity_clip: float = 0.12
    temperature: float = 1.0
    affinity_weight: float = 0.42
    engagement_weight: float = 0.33
    valuation_fit_weight: float = 0.25

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "IpsConfig":
        if not raw:
            return cls()
        return cls(
            position_decay_eta=float(raw.get("position_decay_eta", 0.65)),
            min_propensity_clip=max(0.01, float(raw.get("min_propensity_clip", 0.12))),
            temperature=max(1e-6, float(raw.get("temperature", 1.0))),
            affinity_weight=float(raw.get("affinity_weight", 0.42)),
            engagement_weight=float(raw.get("engagement_weight", 0.33)),
            valuation_fit_weight=float(raw.get("valuation_fit_weight", 0.25)),
        )


@dataclass(frozen=True)
class LotPropensityCandidate:
    lot_id: str
    session_id: str
    title: str
    school: str
    gallery: str
    reserve_price_cny: float
    estimate_mid_cny: float
    school_median_estimate_cny: float
    appraisal_confidence: float
    remaining_seconds: int
    urgency_band: str
    urgency_score: float
    historical_slot_pos: int
    position_propensity: float
    ips_weight: float
    ips_debiased_engagement: float
    collector_affinity: float
    valuation_fit: float
    composite_logit: float
    softmax_share: float
    raw_bid_prob: float
    propensity_score: float
    has_session_conflict: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "session_id": self.session_id,
            "title": self.title,
            "school": self.school,
            "gallery": self.gallery,
            "reserve_price_cny": self.reserve_price_cny,
            "estimate_mid_cny": self.estimate_mid_cny,
            "appraisal_confidence": round(self.appraisal_confidence, 4),
            "remaining_seconds": self.remaining_seconds,
            "urgency_band": self.urgency_band,
            "urgency_score": round(self.urgency_score, 6),
            "historical_slot_pos": self.historical_slot_pos,
            "position_propensity": round(self.position_propensity, 6),
            "ips_weight": round(self.ips_weight, 6),
            "ips_debiased_engagement": round(self.ips_debiased_engagement, 6),
            "collector_affinity": round(self.collector_affinity, 6),
            "valuation_fit": round(self.valuation_fit, 6),
            "composite_logit": round(self.composite_logit, 6),
            "softmax_share": round(self.softmax_share, 8),
            "raw_bid_prob": round(self.raw_bid_prob, 6),
            "propensity_score": round(self.propensity_score, 6),
            "has_session_conflict": self.has_session_conflict,
        }


@dataclass(frozen=True)
class PropensityRankingBatch:
    collector_id: str
    request_ts: int
    state_digest: str
    logsumexp_normalizer: float
    candidates: list[LotPropensityCandidate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "state_digest": self.state_digest,
            "logsumexp_normalizer": round(self.logsumexp_normalizer, 6),
            "candidate_count": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates],
        }
