"""Service facade for M4 isotonic_adjust."""

from __future__ import annotations

from auction_lot_rank.bid_propensity.contracts import PropensityRankingBatch
from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.isotonic_adjust.contracts import (
    CalibrationBatchResult,
    CalibrationConfig,
    CalibrationObservation,
)
from auction_lot_rank.isotonic_adjust.pava_calibrator import (
    calibrate_and_filter_batch,
    compute_ece,
    fit_pava_isotonic,
    predict_pava,
)


class IsotonicAdjustService:
    """Fits PAVA isotonic calibration from SQLite observations and rejects OOD lots."""

    def __init__(self, store: AuctionStore) -> None:
        self._store = store

    def _load_config(self) -> CalibrationConfig:
        policy = self._store.get_policy()
        return CalibrationConfig.from_dict(policy.get("calibration_config"))

    def _load_observations(self, batch_tag: str = "default") -> list[CalibrationObservation]:
        rows = self._store.list_calibration_observations(batch_tag=batch_tag)
        return [CalibrationObservation.from_dict(row) for row in rows]

    def calibrate_batch(
        self,
        propensity_batch: PropensityRankingBatch,
        *,
        batch_tag: str = "default",
        config_override: CalibrationConfig | None = None,
    ) -> CalibrationBatchResult:
        cfg = config_override or self._load_config()
        observations = self._load_observations(batch_tag=batch_tag)
        return calibrate_and_filter_batch(
            propensity_batch=propensity_batch,
            observations=observations,
            config=cfg,
        )

    def inspect_calibration_curve(self, batch_tag: str = "default") -> dict[str, object]:
        cfg = self._load_config()
        observations = self._load_observations(batch_tag=batch_tag)
        steps = fit_pava_isotonic(observations)
        raw_scores = [obs.raw_score for obs in observations]
        outcomes = [obs.outcome for obs in observations]
        cal_scores = [predict_pava(obs.raw_score, steps) for obs in observations]
        return {
            "sample_count": len(observations),
            "ece_before": round(compute_ece(raw_scores, outcomes, cfg.ece_bins), 6),
            "ece_after": round(compute_ece(cal_scores, outcomes, cfg.ece_bins), 6),
            "steps": [step.to_dict() for step in steps],
        }
