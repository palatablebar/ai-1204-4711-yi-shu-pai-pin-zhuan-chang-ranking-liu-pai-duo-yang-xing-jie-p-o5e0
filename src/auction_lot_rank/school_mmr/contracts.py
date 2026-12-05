"""Contracts for RRF heterogeneous score fusion and sliding-window school/gallery MMR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RerankConfig:
    rrf_k: float = 12.0
    propensity_rrf_weight: float = 0.58
    urgency_rrf_weight: float = 0.42
    mmr_lambda: float = 0.68
    sliding_window_size: int = 3
    same_school_penalty: float = 0.72
    same_gallery_penalty: float = 0.48

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "RerankConfig":
        if not raw:
            return cls()
        return cls(
            rrf_k=max(1.0, float(raw.get("rrf_k", 12.0))),
            propensity_rrf_weight=max(0.0, float(raw.get("propensity_rrf_weight", 0.58))),
            urgency_rrf_weight=max(0.0, float(raw.get("urgency_rrf_weight", 0.42))),
            mmr_lambda=max(0.0, min(1.0, float(raw.get("mmr_lambda", 0.68)))),
            sliding_window_size=max(1, int(raw.get("sliding_window_size", 3))),
            same_school_penalty=max(0.0, min(1.0, float(raw.get("same_school_penalty", 0.72)))),
            same_gallery_penalty=max(0.0, min(1.0, float(raw.get("same_gallery_penalty", 0.48)))),
        )


@dataclass(frozen=True)
class RerankedLotItem:
    rank_position: int
    lot_id: str
    session_id: str
    title: str
    school: str
    gallery: str
    reserve_price_cny: float
    estimate_mid_cny: float
    remaining_seconds: int
    urgency_band: str
    urgency_score: float
    calibrated_win_prob: float
    adjusted_propensity_score: float
    propensity_rank: int
    urgency_rank: int
    rrf_score: float
    mmr_diversity_penalty: float
    mmr_objective: float
    has_session_conflict: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_position": self.rank_position,
            "lot_id": self.lot_id,
            "session_id": self.session_id,
            "title": self.title,
            "school": self.school,
            "gallery": self.gallery,
            "reserve_price_cny": self.reserve_price_cny,
            "estimate_mid_cny": self.estimate_mid_cny,
            "remaining_seconds": self.remaining_seconds,
            "urgency_band": self.urgency_band,
            "urgency_score": round(self.urgency_score, 6),
            "calibrated_win_prob": round(self.calibrated_win_prob, 6),
            "adjusted_propensity_score": round(self.adjusted_propensity_score, 6),
            "propensity_rank": self.propensity_rank,
            "urgency_rank": self.urgency_rank,
            "rrf_score": round(self.rrf_score, 6),
            "mmr_diversity_penalty": round(self.mmr_diversity_penalty, 6),
            "mmr_objective": round(self.mmr_objective, 6),
            "has_session_conflict": self.has_session_conflict,
        }


@dataclass(frozen=True)
class SchoolMmrBatch:
    collector_id: str
    request_ts: int
    state_digest: str
    distinct_school_count: int
    max_consecutive_same_school: int
    school_switch_rate: float
    rrf_ordered_lot_ids: tuple[str, ...] = ()
    reranked_items: list[RerankedLotItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "state_digest": self.state_digest,
            "distinct_school_count": self.distinct_school_count,
            "max_consecutive_same_school": self.max_consecutive_same_school,
            "school_switch_rate": round(self.school_switch_rate, 4),
            "rrf_ordered_lot_ids": list(self.rrf_ordered_lot_ids),
            "reranked_items": [item.to_dict() for item in self.reranked_items],
        }
