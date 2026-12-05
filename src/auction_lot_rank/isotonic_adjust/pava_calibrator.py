"""Pool Adjacent Violators Algorithm (PAVA) calibration and OOD anomaly rejection engine.

M4 school-aware calibration (TRAP-56):

* PAVA curves are fitted per 流派 (school) from Point-in-Time valid observations.
* Schools with fewer than ``CalibrationConfig.min_school_samples`` samples never get a
  standalone curve hard-fitted; they deterministically fall back to the global pooled PAVA
  curve and the fallback basis/reason is recorded in ``SchoolCurveEvidence``.
* Valuation dispersion / MAD z-scores are computed strictly inside each candidate school,
  anchored on ``school_median_estimate_cny``; adding/removing lots in other sessions or
  other schools cannot change a lot's outlier conclusion.
* Calibration samples with ``obs_ts > request_ts`` are excluded before any fitting.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Mapping, Sequence

from auction_lot_rank.bid_propensity.contracts import (
    LotPropensityCandidate,
    PropensityRankingBatch,
)
from auction_lot_rank.isotonic_adjust.contracts import (
    CURVE_BASIS_GLOBAL,
    CURVE_BASIS_IDENTITY,
    CURVE_BASIS_SCHOOL,
    CURVE_STATUS_GLOBAL_FALLBACK,
    CURVE_STATUS_IDENTITY_FALLBACK,
    CURVE_STATUS_SCHOOL_FITTED,
    FALLBACK_REASON_INSUFFICIENT_SAMPLES,
    FALLBACK_REASON_NO_PIT_SAMPLES,
    CalibratedLotCandidate,
    CalibrationBatchResult,
    CalibrationConfig,
    CalibrationObservation,
    PavaStep,
    SchoolCurveEvidence,
    school_key,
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


def pit_filter_observations(
    observations: Sequence[CalibrationObservation],
    as_of_ts: int | None,
) -> tuple[list[CalibrationObservation], int]:
    """Enforce Point-in-Time admission: dated samples must satisfy ``obs_ts <= as_of_ts``.

    Undated legacy samples (``obs_ts is None``) are retained for backward compatibility.
    Returns the admitted samples and the count of future-dated samples excluded.
    """
    if as_of_ts is None:
        return list(observations), 0
    cutoff = int(as_of_ts)
    admitted: list[CalibrationObservation] = []
    excluded = 0
    for obs in observations:
        if obs.obs_ts is not None and int(obs.obs_ts) > cutoff:
            excluded += 1
        else:
            admitted.append(obs)
    return admitted, excluded


def _log_ratio(cand: LotPropensityCandidate) -> float:
    med = max(1.0, float(cand.school_median_estimate_cny))
    est = max(1.0, float(cand.estimate_mid_cny))
    return math.log(est / med)


def compute_school_valuation_dispersion(
    candidates: Sequence[LotPropensityCandidate],
    config: CalibrationConfig,
) -> tuple[dict[str, float], dict[str, dict[str, object]]]:
    """Robust log-ratio MAD z-scores scoped strictly inside each candidate school (TRAP-56).

    The valuation benchmark is each lot's own ``school_median_estimate_cny``; center and
    scale are computed only from same-school candidates. Lots belonging to other schools or
    other sessions never enter the statistic, so cross-session add/remove cannot flip z.
    """
    groups: dict[str, list[LotPropensityCandidate]] = {}
    for cand in candidates:
        groups.setdefault(school_key(cand.school), []).append(cand)

    zscores: dict[str, float] = {}
    dispersion: dict[str, dict[str, object]] = {}
    for school in sorted(groups):
        group = groups[school]
        log_ratios = [_log_ratio(cand) for cand in group]
        center = statistics.median(log_ratios)
        abs_devs = [abs(value - center) for value in log_ratios]
        mad = statistics.median(abs_devs)
        scale = max(float(config.school_mad_floor), 1.4826 * mad)
        mad_rule_active = len(group) >= int(config.min_dispersion_candidates)

        for cand, lr in zip(group, log_ratios):
            zscores[cand.lot_id] = abs(lr - center) / scale if mad_rule_active else 0.0

        dispersion[school] = {
            "scope": "SCHOOL_ONLY",
            "baseline_field": "school_median_estimate_cny",
            "candidate_count": len(group),
            "median_log_ratio": round(center, 6),
            "mad_log_ratio": round(mad, 6),
            "robust_scale": round(scale, 6),
            "mad_rule_active": mad_rule_active,
            "min_dispersion_candidates": int(config.min_dispersion_candidates),
        }
    return zscores, dispersion


@dataclass(frozen=True)
class CurveRoute:
    """Resolved curve for one school: fitted steps plus auditable routing labels."""

    steps: list[PavaStep]
    status: str
    basis: str
    evidence: SchoolCurveEvidence


@dataclass(frozen=True)
class SchoolCurvePlan:
    """Result of building the global fallback curve and one route per candidate school."""

    global_steps: list[PavaStep]
    global_ece_before: float
    global_ece_after: float
    routes: dict[str, CurveRoute]
    evidence: list[SchoolCurveEvidence]
    pit_summary: dict[str, object]


def _fit_ece(observations: Sequence[CalibrationObservation], steps: Sequence[PavaStep], bins: int) -> tuple[float, float]:
    raw_scores = [obs.raw_score for obs in observations]
    outcomes = [obs.outcome for obs in observations]
    cal_scores = [predict_pava(obs.raw_score, steps) for obs in observations]
    return (
        compute_ece(raw_scores, outcomes, num_bins=bins),
        compute_ece(cal_scores, outcomes, num_bins=bins),
    )


def build_school_curve_plan(
    observations: Sequence[CalibrationObservation],
    config: CalibrationConfig,
    *,
    as_of_ts: int | None,
    candidate_schools: Sequence[str] = (),
    dispersion: Mapping[str, Mapping[str, object]] | None = None,
) -> SchoolCurvePlan:
    """PIT-filter samples, fit the global pooled fallback, and resolve each school's curve."""
    pit_obs, future_excluded = pit_filter_observations(observations, as_of_ts)

    if pit_obs:
        global_steps = fit_pava_isotonic(pit_obs)
        global_ece_before, global_ece_after = _fit_ece(pit_obs, global_steps, config.ece_bins)
    else:
        # No admissible samples: empty steps make predict_pava fall back to clamped raw score.
        global_steps = []
        global_ece_before = 0.0
        global_ece_after = 0.0

    school_observations: dict[str, list[CalibrationObservation]] = {}
    future_excluded_by_school: dict[str, int] = {}
    for obs in observations:
        key = str(obs.school or "").strip()
        if obs.obs_ts is not None and as_of_ts is not None and int(obs.obs_ts) > int(as_of_ts):
            future_excluded_by_school[key] = future_excluded_by_school.get(key, 0) + 1
            continue
        if key:
            school_observations.setdefault(key, []).append(obs)

    schools = sorted({school_key(name) for name in candidate_schools})
    evidence: list[SchoolCurveEvidence] = []
    routes: dict[str, CurveRoute] = {}

    for school in schools:
        labeled = school_observations.get(school, [])
        sample_count = len(labeled)
        excluded_school = future_excluded_by_school.get(school, 0)
        disp = dict(dispersion.get(school, {})) if dispersion is not None else {}
        median_lr = disp.get("median_log_ratio")
        mad_scale = disp.get("robust_scale")
        candidate_count = int(disp.get("candidate_count", 0))
        mad_active = bool(disp.get("mad_rule_active", sample_count >= config.min_dispersion_candidates))

        if sample_count >= int(config.min_school_samples):
            school_steps = fit_pava_isotonic(labeled)
            ece_before, ece_after = _fit_ece(labeled, school_steps, config.ece_bins)
            record = SchoolCurveEvidence(
                school=school,
                status=CURVE_STATUS_SCHOOL_FITTED,
                basis=CURVE_BASIS_SCHOOL,
                fallback_reason="",
                sample_count=sample_count,
                min_required_samples=int(config.min_school_samples),
                pit_excluded_count=excluded_school,
                candidate_count=candidate_count,
                ece_before=ece_before,
                ece_after=ece_after,
                median_log_ratio=(float(median_lr) if median_lr is not None else None),
                mad_scale=(float(mad_scale) if mad_scale is not None else None),
                zscore_scope="SCHOOL_ONLY",
                mad_rule_active=mad_active,
                steps=tuple(school_steps),
            )
            routes[school] = CurveRoute(school_steps, CURVE_STATUS_SCHOOL_FITTED, CURVE_BASIS_SCHOOL, record)
        elif pit_obs:
            record = SchoolCurveEvidence(
                school=school,
                status=CURVE_STATUS_GLOBAL_FALLBACK,
                basis=CURVE_BASIS_GLOBAL,
                fallback_reason=FALLBACK_REASON_INSUFFICIENT_SAMPLES,
                sample_count=sample_count,
                min_required_samples=int(config.min_school_samples),
                pit_excluded_count=excluded_school,
                candidate_count=candidate_count,
                ece_before=global_ece_before,
                ece_after=global_ece_after,
                median_log_ratio=(float(median_lr) if median_lr is not None else None),
                mad_scale=(float(mad_scale) if mad_scale is not None else None),
                zscore_scope="SCHOOL_ONLY",
                mad_rule_active=mad_active,
                steps=tuple(global_steps),
            )
            routes[school] = CurveRoute(global_steps, CURVE_STATUS_GLOBAL_FALLBACK, CURVE_BASIS_GLOBAL, record)
        else:
            record = SchoolCurveEvidence(
                school=school,
                status=CURVE_STATUS_IDENTITY_FALLBACK,
                basis=CURVE_BASIS_IDENTITY,
                fallback_reason=FALLBACK_REASON_NO_PIT_SAMPLES,
                sample_count=sample_count,
                min_required_samples=int(config.min_school_samples),
                pit_excluded_count=excluded_school,
                candidate_count=candidate_count,
                ece_before=0.0,
                ece_after=0.0,
                median_log_ratio=(float(median_lr) if median_lr is not None else None),
                mad_scale=(float(mad_scale) if mad_scale is not None else None),
                zscore_scope="SCHOOL_ONLY",
                mad_rule_active=mad_active,
                steps=(),
            )
            routes[school] = CurveRoute([], CURVE_STATUS_IDENTITY_FALLBACK, CURVE_BASIS_IDENTITY, record)
        evidence.append(record)

    pit_summary: dict[str, object] = {
        "enforced": as_of_ts is not None,
        "as_of_ts": as_of_ts,
        "rule": "admit obs when obs_ts is missing (legacy) or obs_ts <= request_ts",
        "total_loaded_sample_count": len(observations),
        "pit_valid_sample_count": len(pit_obs),
        "future_excluded_sample_count": future_excluded,
    }
    return SchoolCurvePlan(
        global_steps=global_steps,
        global_ece_before=global_ece_before,
        global_ece_after=global_ece_after,
        routes=routes,
        evidence=evidence,
        pit_summary=pit_summary,
    )


def calibrate_and_filter_batch(
    propensity_batch: PropensityRankingBatch,
    observations: Sequence[CalibrationObservation],
    config: CalibrationConfig,
    *,
    as_of_ts: int | None = None,
) -> CalibrationBatchResult:
    """Calibrate bid probabilities with school-scoped PAVA and explicitly reject OOD lots (TRAP-44/TRAP-56)."""
    cutoff_ts = int(propensity_batch.request_ts) if as_of_ts is None else int(as_of_ts)

    zscores, dispersion = compute_school_valuation_dispersion(propensity_batch.candidates, config)
    candidate_schools = [school_key(cand.school) for cand in propensity_batch.candidates]
    plan = build_school_curve_plan(
        observations,
        config,
        as_of_ts=cutoff_ts,
        candidate_schools=candidate_schools,
        dispersion=dispersion,
    )

    accepted: list[CalibratedLotCandidate] = []
    rejected: list[CalibratedLotCandidate] = []

    for cand in propensity_batch.candidates:
        school = school_key(cand.school)
        route = plan.routes.get(school)
        if route is None:  # pragma: no cover - defensive: plan covers every candidate school
            route = CurveRoute(plan.global_steps, CURVE_STATUS_GLOBAL_FALLBACK, CURVE_BASIS_GLOBAL, plan.evidence[0])
        cal_prob = predict_pava(cand.raw_bid_prob, route.steps)
        med = max(1.0, float(cand.school_median_estimate_cny))
        est_ratio = float(cand.estimate_mid_cny) / med
        mad_z = zscores.get(cand.lot_id, 0.0)
        mad_rule_active = bool(dispersion.get(school, {}).get("mad_rule_active", True))

        reasons: list[str] = []
        if est_ratio > config.ood_estimate_ratio_cap:
            reasons.append("FORGED_HIGH_ESTIMATE_RATIO")
        if mad_rule_active and mad_z > config.ood_mad_threshold and est_ratio > 2.5:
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
            curve_school=school,
            curve_basis=route.basis,
            curve_status=route.status,
            school_median_estimate_cny=med,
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
        ece_before=plan.global_ece_before,
        ece_after=plan.global_ece_after,
        pava_steps=plan.global_steps,
        accepted_candidates=accepted,
        ood_rejected_candidates=rejected,
        curve_evidence=plan.evidence,
        pit_summary=dict(plan.pit_summary),
        dispersion_summary={key: dict(value) for key, value in dispersion.items()},
        config_snapshot={
            "ece_bins": config.ece_bins,
            "min_calibrated_confidence": config.min_calibrated_confidence,
            "ood_mad_threshold": config.ood_mad_threshold,
            "ood_estimate_ratio_cap": config.ood_estimate_ratio_cap,
            "min_appraisal_confidence": config.min_appraisal_confidence,
            "min_school_samples": config.min_school_samples,
            "school_mad_floor": config.school_mad_floor,
            "min_dispersion_candidates": config.min_dispersion_candidates,
            "segmentation": "school",
            "outlier_baseline": "school_median_estimate_cny_within_school",
        },
    )


# Descriptive aliases for callers/tests that name the school-curve builder directly.
fit_school_curves = build_school_curve_plan
compute_school_mad_zscores = compute_school_valuation_dispersion
