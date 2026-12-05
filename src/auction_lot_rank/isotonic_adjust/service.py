"""Service facade for M4 isotonic_adjust (school-aware PAVA calibration, TRAP-56)."""

from __future__ import annotations

from typing import Any

from auction_lot_rank.bid_propensity.contracts import PropensityRankingBatch
from auction_lot_rank.core.auction_store import AuctionStore
from auction_lot_rank.isotonic_adjust.contracts import (
    CalibrationBatchResult,
    CalibrationConfig,
    CalibrationObservation,
)
from auction_lot_rank.isotonic_adjust.pava_calibrator import (
    build_school_curve_plan,
    calibrate_and_filter_batch,
    compute_ece,
    fit_pava_isotonic,
    pit_filter_observations,
    predict_pava,
)


class IsotonicAdjustService:
    """Fits per-school PAVA calibration from SQLite observations and rejects OOD lots."""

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
        as_of_ts: int | None = None,
    ) -> CalibrationBatchResult:
        cfg = config_override or self._load_config()
        observations = self._load_observations(batch_tag=batch_tag)
        return calibrate_and_filter_batch(
            propensity_batch=propensity_batch,
            observations=observations,
            config=cfg,
            as_of_ts=as_of_ts,
        )

    def inspect_calibration_curve(
        self,
        batch_tag: str = "default",
        *,
        request_ts: int | None = None,
        config_override: CalibrationConfig | None = None,
    ) -> dict[str, Any]:
        """Inspect the global pooled curve plus every school's fitted/fallback routing.

        Legacy keys ``sample_count/ece_before/ece_after/steps`` describe the global pooled
        PAVA curve over the Point-in-Time admitted samples (all samples when ``request_ts``
        is omitted, matching the historical inspection behavior).
        """
        cfg = config_override or self._load_config()
        observations = self._load_observations(batch_tag=batch_tag)
        admitted, future_excluded = pit_filter_observations(observations, request_ts)

        steps = fit_pava_isotonic(admitted)
        raw_scores = [obs.raw_score for obs in admitted]
        outcomes = [obs.outcome for obs in admitted]
        cal_scores = [predict_pava(obs.raw_score, steps) for obs in admitted]

        school_labels = sorted({obs.school.strip() for obs in admitted if obs.school.strip()})
        plan = build_school_curve_plan(
            observations,
            cfg,
            as_of_ts=request_ts,
            candidate_schools=school_labels,
        )
        return {
            "sample_count": len(observations),
            "pit_valid_sample_count": len(admitted),
            "future_excluded_sample_count": future_excluded,
            "pit_as_of_ts": request_ts,
            "min_school_samples": cfg.min_school_samples,
            "ece_before": round(compute_ece(raw_scores, outcomes, cfg.ece_bins), 6),
            "ece_after": round(compute_ece(cal_scores, outcomes, cfg.ece_bins), 6),
            "steps": [step.to_dict() for step in steps],
            "school_curves": [evidence.to_dict() for evidence in plan.evidence],
            "pit_summary": dict(plan.pit_summary),
        }
