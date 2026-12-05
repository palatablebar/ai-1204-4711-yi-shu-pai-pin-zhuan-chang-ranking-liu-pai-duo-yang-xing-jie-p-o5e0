"""Service facade for M3 bid_propensity."""

from __future__ import annotations

from auction_lot_rank.bid_propensity.contracts import IpsConfig, PropensityRankingBatch
from auction_lot_rank.bid_propensity.ips_scorer import (
    score_propensity_candidates,
    stable_logsumexp,
    stable_softmax,
)
from auction_lot_rank.closing_urgency.contracts import UrgencyEvaluationBatch
from auction_lot_rank.collector_signal.contracts import CollectorFeatureVector
from auction_lot_rank.core.auction_store import AuctionStore


class BidPropensityService:
    """Computes IPS-debiased bid propensity scores using live policy weights from SQLite."""

    def __init__(self, store: AuctionStore) -> None:
        self._store = store

    def _load_config(self) -> IpsConfig:
        policy = self._store.get_policy()
        return IpsConfig.from_dict(policy.get("ips_config"))

    def rank_propensity(
        self,
        collector: CollectorFeatureVector,
        urgency_batch: UrgencyEvaluationBatch,
        *,
        config_override: IpsConfig | None = None,
    ) -> PropensityRankingBatch:
        cfg = config_override or self._load_config()
        return score_propensity_candidates(
            collector=collector,
            active_assessments=urgency_batch.active_assessments,
            config=cfg,
            state_digest=urgency_batch.state_digest,
        )

    def normalize_extreme_logits(self, logits: list[float], temperature: float = 1.0) -> dict[str, object]:
        lse = stable_logsumexp(logits, temperature=temperature)
        probs = stable_softmax(logits, temperature=temperature)
        return {
            "logsumexp": lse,
            "probabilities": probs,
            "probability_sum": sum(probs),
        }
