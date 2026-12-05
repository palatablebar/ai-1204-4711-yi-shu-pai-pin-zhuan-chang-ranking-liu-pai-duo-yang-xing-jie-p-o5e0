"""IPS position-debiased bid propensity scorer and numerically stable Softmax/LogSumExp."""

from __future__ import annotations

import math
from typing import Sequence

from auction_lot_rank.bid_propensity.contracts import (
    IpsConfig,
    LotPropensityCandidate,
    PropensityRankingBatch,
)
from auction_lot_rank.closing_urgency.contracts import LotUrgencyAssessment
from auction_lot_rank.collector_signal.contracts import CollectorFeatureVector


def stable_sigmoid(logit: float) -> float:
    """Overflow-safe logistic sigmoid for extreme positive or negative logits (TRAP-31)."""
    if not math.isfinite(logit):
        raise ValueError(f"Non-finite logit received: {logit}")
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def stable_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Numerically stable LogSumExp with max-shift stabilization (TRAP-31)."""
    if not logits:
        return float("-inf")
    temp = max(1e-6, float(temperature))
    scaled = [float(x) / temp for x in logits]
    for val in scaled:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite score in LogSumExp: {val}")
    anchor = max(scaled)
    accum = sum(math.exp(val - anchor) for val in scaled)
    return anchor + math.log(accum)


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable Softmax guaranteeing finite probabilities summing to 1.0 (TRAP-31)."""
    if not logits:
        return []
    temp = max(1e-6, float(temperature))
    lse = stable_logsumexp(logits, temperature=temp)
    probs = [math.exp((float(x) / temp) - lse) for x in logits]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(probs)
        return [uniform for _ in probs]
    return [p / total for p in probs]


def compute_position_propensity(slot_pos: int, eta: float, min_clip: float) -> tuple[float, float]:
    """Compute examination propensity p(E=1|pos) and clipped IPS inverse weight (TRAP-50)."""
    pos = max(1, int(slot_pos))
    raw_propensity = 1.0 / (float(pos) ** max(0.05, float(eta)))
    clipped = max(float(min_clip), min(1.0, raw_propensity))
    ips_weight = 1.0 / clipped
    return clipped, ips_weight


def compute_ips_debiased_engagement(
    historical_bids: int,
    historical_impressions: int,
    watch_count: int,
    slot_pos: int,
    config: IpsConfig,
) -> tuple[float, float, float]:
    """Debias slot-position click/bid rate using clipped Inverse Propensity Scoring (TRAP-50)."""
    propensity, ips_weight = compute_position_propensity(
        slot_pos=slot_pos,
        eta=config.position_decay_eta,
        min_clip=config.min_propensity_clip,
    )
    smoothed_bid_rate = (float(historical_bids) + 0.6) / (float(historical_impressions) + 12.0)
    watch_lift = math.log1p(max(0, int(watch_count))) / 12.0
    debiased_raw = (smoothed_bid_rate * ips_weight) + (0.22 * watch_lift * math.sqrt(ips_weight))
    bounded_engagement = 1.0 - math.exp(-2.4 * max(0.0, debiased_raw))
    return propensity, ips_weight, bounded_engagement


def compute_valuation_fit(estimate_mid_cny: float, collector_mean_bid_cny: float) -> float:
    """Measure log-scale alignment between lot estimate and collector historical bid ticket size."""
    lot_val = max(1.0, float(estimate_mid_cny))
    ref_val = max(1.0, float(collector_mean_bid_cny))
    log_gap = abs(math.log(lot_val / ref_val))
    return math.exp(-0.55 * log_gap)


def score_propensity_candidates(
    collector: CollectorFeatureVector,
    active_assessments: list[LotUrgencyAssessment],
    config: IpsConfig,
    state_digest: str,
) -> PropensityRankingBatch:
    """Score active lots with IPS position debiasing and stable Softmax/LogSumExp."""
    if not active_assessments:
        return PropensityRankingBatch(
            collector_id=collector.collector_id,
            request_ts=collector.request_ts,
            state_digest=state_digest,
            logsumexp_normalizer=0.0,
            candidates=[],
        )

    staged: list[dict[str, float | LotUrgencyAssessment]] = []
    logits: list[float] = []
    for item in active_assessments:
        lot = item.lot
        propensity, ips_weight, debiased_eng = compute_ips_debiased_engagement(
            historical_bids=lot.historical_bids,
            historical_impressions=lot.historical_impressions,
            watch_count=lot.watch_count,
            slot_pos=lot.historical_slot_pos,
            config=config,
        )
        school_aff = collector.school_affinity.get(lot.school, 0.08)
        gallery_aff = collector.gallery_affinity.get(lot.gallery, 0.05)
        collector_aff = min(1.0, 0.65 * school_aff + 0.35 * gallery_aff + 0.15 * collector.pit_bid_to_view_ratio)
        val_fit = compute_valuation_fit(lot.estimate_mid_cny, collector.pit_mean_bid_cny)

        feature_signal = (
            config.affinity_weight * collector_aff
            + config.engagement_weight * debiased_eng
            + config.valuation_fit_weight * val_fit
        )
        # Preserve extreme base_quality_logit in composite_logit so Softmax/LogSumExp stability is exercised
        composite_logit = lot.base_quality_logit + (2.6 * feature_signal) - 1.15
        logits.append(composite_logit)
        staged.append(
            {
                "assessment": item,
                "propensity": propensity,
                "ips_weight": ips_weight,
                "debiased_eng": debiased_eng,
                "collector_aff": collector_aff,
                "val_fit": val_fit,
                "feature_signal": feature_signal,
                "composite_logit": composite_logit,
            }
        )

    lse_norm = stable_logsumexp(logits, temperature=config.temperature)
    shares = stable_softmax(logits, temperature=config.temperature)

    candidates: list[LotPropensityCandidate] = []
    for entry, share in zip(staged, shares):
        assessment = entry["assessment"]
        assert isinstance(assessment, LotUrgencyAssessment)
        lot = assessment.lot
        comp_logit = float(entry["composite_logit"])
        raw_prob = stable_sigmoid(comp_logit)
        prop_score = 0.55 * raw_prob + 0.30 * float(entry["debiased_eng"]) + 0.15 * share
        candidates.append(
            LotPropensityCandidate(
                lot_id=lot.lot_id,
                session_id=lot.session_id,
                title=lot.title,
                school=lot.school,
                gallery=lot.gallery,
                reserve_price_cny=lot.reserve_price_cny,
                estimate_mid_cny=lot.estimate_mid_cny,
                school_median_estimate_cny=lot.school_median_estimate_cny,
                appraisal_confidence=lot.appraisal_confidence,
                remaining_seconds=assessment.remaining_seconds,
                urgency_band=assessment.band_name,
                urgency_score=assessment.urgency_score,
                historical_slot_pos=lot.historical_slot_pos,
                position_propensity=float(entry["propensity"]),
                ips_weight=float(entry["ips_weight"]),
                ips_debiased_engagement=float(entry["debiased_eng"]),
                collector_affinity=float(entry["collector_aff"]),
                valuation_fit=float(entry["val_fit"]),
                composite_logit=comp_logit,
                softmax_share=share,
                raw_bid_prob=raw_prob,
                propensity_score=prop_score,
                has_session_conflict=assessment.has_session_conflict,
            )
        )

    candidates.sort(key=lambda c: (-c.propensity_score, -c.composite_logit, c.lot_id))
    return PropensityRankingBatch(
        collector_id=collector.collector_id,
        request_ts=collector.request_ts,
        state_digest=state_digest,
        logsumexp_normalizer=lse_norm,
        candidates=candidates,
    )
