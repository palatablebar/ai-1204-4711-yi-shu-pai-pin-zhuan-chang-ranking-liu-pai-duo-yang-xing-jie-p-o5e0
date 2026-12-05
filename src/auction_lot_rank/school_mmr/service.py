"""Service facade for M5 school_mmr."""

from __future__ import annotations

from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.isotonic_adjust.contracts import (
    CalibratedLotCandidate,
    CalibrationBatchResult,
)
from auction_lot_rank.school_mmr.contracts import RerankConfig, SchoolMmrBatch
from auction_lot_rank.school_mmr.diversity_reranker import (
    compute_rrf_rankings,
    rerank_with_school_mmr,
)


class SchoolMmrService:
    """Applies RRF fusion and sliding-window school/gallery MMR diversification."""

    def __init__(self, store: AuctionStore) -> None:
        self._store = store

    def _load_config(self) -> RerankConfig:
        policy = self._store.get_policy()
        return RerankConfig.from_dict(policy.get("rerank_config"))

    def rerank_catalog(
        self,
        calibration_result: CalibrationBatchResult,
        *,
        config_override: RerankConfig | None = None,
    ) -> SchoolMmrBatch:
        cfg = config_override or self._load_config()
        return rerank_with_school_mmr(
            collector_id=calibration_result.collector_id,
            request_ts=calibration_result.request_ts,
            state_digest=calibration_result.state_digest,
            candidates=calibration_result.accepted_candidates,
            config=cfg,
        )

    def preview_rrf_order(
        self,
        candidates: list[CalibratedLotCandidate],
        *,
        config_override: RerankConfig | None = None,
    ) -> list[dict[str, object]]:
        cfg = config_override or self._load_config()
        fused = compute_rrf_rankings(candidates, cfg)
        return [
            {
                "lot_id": cand.lot_id,
                "propensity_rank": p_rank,
                "urgency_rank": u_rank,
                "rrf_score": round(rrf_val, 6),
            }
            for cand, p_rank, u_rank, rrf_val in fused
        ]
