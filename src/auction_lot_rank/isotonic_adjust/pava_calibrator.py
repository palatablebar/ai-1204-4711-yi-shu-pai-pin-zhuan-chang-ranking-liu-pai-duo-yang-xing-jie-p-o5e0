"""Pool Adjacent Violators Algorithm (PAVA) calibration and OOD anomaly rejection engine."""

from __future__ import annotations

import math
import statistics
from typing import Sequence

from auction_lot_rank.bid_propensity.contracts import (
    LotPropensityCandidate,
    PropensityRankingBatch,
)
from auction_lot_rank.isotonic_adjust.contracts import (
    CalibratedLotCandidate,
    CalibrationBatchResult,
    CalibrationConfig,
    CalibrationObservation,
    PavaStep,
)


def fit_pava_isotonic(observations: Sequence[CalibrationObservation]) -> list[PavaStep]:
    """Fit a monotonically non-decreasing step function via Pool Adjacent Violators (TRAP-44)."""
    if not observations:
        return [PavaStep(min_x=0.0, max_x=1.0, calibrated_value=0.5, sample_weight=1.0)]

    ordered = sorted(observations, key=lambda obs: obs.raw_score)
    # Each block stores [weighted_sum_y, total_weight, min_x, max_x]
    blocks: list[list[float]] = []
    for obs in ordered:
        w = max(1e-6, float(obs.weight))
        blocks.append([float(obs.outcome) * w, w, float(obs.raw_score), float(obs.raw_score)])
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            prev_val = prev[0] / prev[1]
            curr_val = curr[0] / curr[1]
            if prev_val > curr_val + 1e-12:
                prev[0] += curr[0]
                prev[1] += curr[1]
                prev[3] = curr[3]
                blocks.pop()
            else:
                break

    steps: list[PavaStep] = []
    for weighted_y, weight_sum, min_x, max_x in blocks:
        val = max(0.0, min(1.0, weighted_y / weight_sum))
        steps.append(
            PavaStep(
                min_x=min_x,
                max_x=max_x,
                calibrated_value=val,
                sample_weight=weight_sum,
            )
        )
    return steps


def predict_pava(raw_score: float, steps: Sequence[PavaStep]) -> float:
    """Evaluate monotonically non-decreasing PAVA calibration curve at raw_score."""
    if not steps:
        return max(0.0, min(1.0, float(raw_score)))
    x = float(raw_score)
    if x <= steps[0].min_x:
        return steps[0].calibrated_value
    if x >= steps[-1].max_x:
        return steps[-1].calibrated_value

    for idx, step in enumerate(steps):
        if step.min_x <= x <= step.max_x:
            return step.calibrated_value
        if idx + 1 < len(steps):
            nxt = steps[idx + 1]
            if step.max_x < x < nxt.min_x:
                span = nxt.min_x - step.max_x
                if span <= 1e-12:
                    return 0.5 * (step.calibrated_value + nxt.calibrated_value)
                ratio = (x - step.max_x) / span
                return step.calibrated_value + ratio * (nxt.calibrated_value - step.calibrated_value)
    return steps[-1].calibrated_value


def compute_ece(
    probabilities: Sequence[float],
    outcomes: Sequence[int],
    num_bins: int = 5,
) -> float:
    """Compute Expected Calibration Error across equal-width probability bins (TRAP-44)."""
    n = len(probabilities)
    if n == 0 or n != len(outcomes):
        return 0.0
    bins = max(2, int(num_bins))
    bucket_probs: list[list[float]] = [[] for _ in range(bins)]
    bucket_outs: list[list[int]] = [[] for _ in range(bins)]
    for prob, out in zip(probabilities, outcomes):
        clamped = max(0.0, min(1.0, float(prob)))
        idx = min(bins - 1, int(clamped * bins))
        bucket_probs[idx].append(clamped)
        bucket_outs[idx].append(1 if int(out) > 0 else 0)

    ece = 0.0
    for probs_bin, outs_bin in zip(bucket_probs, bucket_outs):
        if not probs_bin:
            continue
        avg_conf = sum(probs_bin) / len(probs_bin)
        avg_acc = sum(outs_bin) / len(outs_bin)
        ece += (len(probs_bin) / n) * abs(avg_acc - avg_conf)
    return ece


def _robust_log_ratio_zscores(candidates: Sequence[LotPropensityCandidate]) -> dict[str, float]:
    if not candidates:
        return {}
    log_ratios: dict[str, float] = {}
    values: list[float] = []
    for cand in candidates:
        med = max(1.0, float(cand.school_median_estimate_cny))
        est = max(1.0, float(cand.estimate_mid_cny))
        lr = math.log(est / med)
        log_ratios[cand.lot_id] = lr
        values.append(lr)

    median_lr = statistics.median(values)
    abs_devs = [abs(v - median_lr) for v in values]
    mad = statistics.median(abs_devs)
    scale = max(0.18, 1.4826 * mad)
    return {lot_id: abs(val - median_lr) / scale for lot_id, val in log_ratios.items()}


def calibrate_and_filter_batch(
    propensity_batch: PropensityRankingBatch,
    observations: Sequence[CalibrationObservation],
    config: CalibrationConfig,
) -> CalibrationBatchResult:
    """Calibrate bid probabilities via PAVA and explicitly reject OOD anomalous lots (TRAP-44)."""
    steps = fit_pava_isotonic(observations)
    raw_obs_scores = [obs.raw_score for obs in observations]
    raw_obs_outcomes = [obs.outcome for obs in observations]
    cal_obs_scores = [predict_pava(obs.raw_score, steps) for obs in observations]

    ece_before = compute_ece(raw_obs_scores, raw_obs_outcomes, num_bins=config.ece_bins)
    ece_after = compute_ece(cal_obs_scores, raw_obs_outcomes, num_bins=config.ece_bins)

    zscores = _robust_log_ratio_zscores(propensity_batch.candidates)
    accepted: list[CalibratedLotCandidate] = []
    rejected: list[CalibratedLotCandidate] = []

    for cand in propensity_batch.candidates:
        cal_prob = predict_pava(cand.raw_bid_prob, steps)
        med = max(1.0, float(cand.school_median_estimate_cny))
        est_ratio = float(cand.estimate_mid_cny) / med
        mad_z = zscores.get(cand.lot_id, 0.0)

        reasons: list[str] = []
        if est_ratio > config.ood_estimate_ratio_cap:
            reasons.append("FORGED_HIGH_ESTIMATE_RATIO")
        if mad_z > config.ood_mad_threshold and est_ratio > 2.5:
            reasons.append("LOG_VALUATION_MAD_OUTLIER")
        if cand.appraisal_confidence < config.min_appraisal_confidence:
            reasons.append("LOW_APPRAISAL_CONFIDENCE")
        if cal_prob < config.min_calibrated_confidence and cand.appraisal_confidence < 0.50:
            reasons.append("LOW_CALIBRATED_CONFIDENCE")

        is_ood = len(reasons) > 0
        adjusted_score = 0.65 * cal_prob + 0.35 * cand.propensity_score
        record = CalibratedLotCandidate(
            lot_id=cand.lot_id,
            session_id=cand.session_id,
            title=cand.title,
            school=cand.school,
            gallery=cand.gallery,
            reserve_price_cny=cand.reserve_price_cny,
            estimate_mid_cny=cand.estimate_mid_cny,
            appraisal_confidence=cand.appraisal_confidence,
            remaining_seconds=cand.remaining_seconds,
            urgency_band=cand.urgency_band,
            urgency_score=cand.urgency_score,
            raw_bid_prob=cand.raw_bid_prob,
            calibrated_win_prob=cal_prob,
            propensity_score=cand.propensity_score,
            adjusted_propensity_score=adjusted_score,
            estimate_to_median_ratio=est_ratio,
            ood_mad_zscore=mad_z,
            is_ood_rejected=is_ood,
            ood_reasons=tuple(reasons),
            has_session_conflict=cand.has_session_conflict,
        )
        if is_ood:
            rejected.append(record)
        else:
            accepted.append(record)

    accepted.sort(key=lambda item: (-item.adjusted_propensity_score, item.lot_id))
    rejected.sort(key=lambda item: (item.lot_id,))
    return CalibrationBatchResult(
        collector_id=propensity_batch.collector_id,
        request_ts=propensity_batch.request_ts,
        state_digest=propensity_batch.state_digest,
        ece_before=ece_before,
        ece_after=ece_after,
        pava_steps=steps,
        accepted_candidates=accepted,
        ood_rejected_candidates=rejected,
    )
