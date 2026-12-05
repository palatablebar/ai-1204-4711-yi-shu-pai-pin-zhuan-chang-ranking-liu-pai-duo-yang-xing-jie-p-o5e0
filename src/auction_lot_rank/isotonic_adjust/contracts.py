"""Contracts for PAVA isotonic probability calibration and OOD rejection tagging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalibrationConfig:
    ece_bins: int = 5
    min_calibrated_confidence: float = 0.06
    ood_mad_threshold: float = 4.2
    ood_estimate_ratio_cap: float = 6.5
    min_appraisal_confidence: float = 0.25

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "CalibrationConfig":
        if not raw:
            return cls()
        return cls(
            ece_bins=max(2, int(raw.get("ece_bins", 5))),
            min_calibrated_confidence=float(raw.get("min_calibrated_confidence", 0.06)),
            ood_mad_threshold=float(raw.get("ood_mad_threshold", 4.2)),
            ood_estimate_ratio_cap=float(raw.get("ood_estimate_ratio_cap", 6.5)),
            min_appraisal_confidence=float(raw.get("min_appraisal_confidence", 0.25)),
        )


@dataclass(frozen=True)
class CalibrationObservation:
    raw_score: float
    outcome: int
    weight: float = 1.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CalibrationObservation":
        return cls(
            raw_score=float(raw["raw_score"]),
            outcome=1 if int(raw["outcome"]) > 0 else 0,
            weight=max(1e-6, float(raw.get("weight", 1.0))),
        )


@dataclass(frozen=True)
class PavaStep:
    min_x: float
    max_x: float
    calibrated_value: float
    sample_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_x": round(self.min_x, 6),
            "max_x": round(self.max_x, 6),
            "calibrated_value": round(self.calibrated_value, 6),
            "sample_weight": round(self.sample_weight, 4),
        }


@dataclass(frozen=True)
class CalibratedLotCandidate:
    lot_id: str
    session_id: str
    title: str
    school: str
    gallery: str
    reserve_price_cny: float
    estimate_mid_cny: float
    appraisal_confidence: float
    remaining_seconds: int
    urgency_band: str
    urgency_score: float
    raw_bid_prob: float
    calibrated_win_prob: float
    propensity_score: float
    adjusted_propensity_score: float
    estimate_to_median_ratio: float
    ood_mad_zscore: float
    is_ood_rejected: bool
    ood_reasons: tuple[str, ...] = ()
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
            "raw_bid_prob": round(self.raw_bid_prob, 6),
            "calibrated_win_prob": round(self.calibrated_win_prob, 6),
            "propensity_score": round(self.propensity_score, 6),
            "adjusted_propensity_score": round(self.adjusted_propensity_score, 6),
            "estimate_to_median_ratio": round(self.estimate_to_median_ratio, 4),
            "ood_mad_zscore": round(self.ood_mad_zscore, 4),
            "is_ood_rejected": self.is_ood_rejected,
            "ood_reasons": list(self.ood_reasons),
            "has_session_conflict": self.has_session_conflict,
        }


@dataclass(frozen=True)
class CalibrationBatchResult:
    collector_id: str
    request_ts: int
    state_digest: str
    ece_before: float
    ece_after: float
    pava_steps: list[PavaStep]
    accepted_candidates: list[CalibratedLotCandidate] = field(default_factory=list)
    ood_rejected_candidates: list[CalibratedLotCandidate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "state_digest": self.state_digest,
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "ece_reduction": round(self.ece_before - self.ece_after, 6),
            "pava_step_count": len(self.pava_steps),
            "accepted_count": len(self.accepted_candidates),
            "ood_rejected_count": len(self.ood_rejected_candidates),
            "accepted_candidates": [c.to_dict() for c in self.accepted_candidates],
            "ood_rejected_candidates": [c.to_dict() for c in self.ood_rejected_candidates],
        }
