"""Heterogeneous RRF fusion and sliding-window school/gallery MMR diversification engine."""

from __future__ import annotations

from typing import Sequence

from auction_lot_rank.isotonic_adjust.contracts import CalibratedLotCandidate
from auction_lot_rank.school_mmr.contracts import (
    RerankConfig,
    RerankedLotItem,
    SchoolMmrBatch,
)


def compute_rrf_rankings(
    candidates: Sequence[CalibratedLotCandidate],
    config: RerankConfig,
) -> list[tuple[CalibratedLotCandidate, int, int, float]]:
    """Fuse heterogeneous propensity and urgency lists via scale-invariant RRF (TRAP-50)."""
    if not candidates:
        return []

    by_prop = sorted(
        candidates,
        key=lambda c: (-c.adjusted_propensity_score, c.lot_id),
    )
    by_urg = sorted(
        candidates,
        key=lambda c: (-c.urgency_score, c.remaining_seconds, c.lot_id),
    )

    prop_rank_map = {cand.lot_id: idx for idx, cand in enumerate(by_prop, start=1)}
    urg_rank_map = {cand.lot_id: idx for idx, cand in enumerate(by_urg, start=1)}

    total_w = config.propensity_rrf_weight + config.urgency_rrf_weight
    w_prop = (config.propensity_rrf_weight / total_w) if total_w > 0.0 else 0.5
    w_urg = (config.urgency_rrf_weight / total_w) if total_w > 0.0 else 0.5

    fused: list[tuple[CalibratedLotCandidate, int, int, float]] = []
    for cand in candidates:
        p_rank = prop_rank_map[cand.lot_id]
        u_rank = urg_rank_map[cand.lot_id]
        rrf_val = (w_prop / (config.rrf_k + p_rank)) + (w_urg / (config.rrf_k + u_rank))
        fused.append((cand, p_rank, u_rank, rrf_val))

    fused.sort(key=lambda entry: (-entry[3], entry[1], entry[2], entry[0].lot_id))
    return fused


def _pairwise_catalog_similarity(
    left: CalibratedLotCandidate,
    right: CalibratedLotCandidate,
    config: RerankConfig,
) -> float:
    sim = 0.0
    if left.school == right.school:
        sim += config.same_school_penalty
    if left.gallery == right.gallery:
        sim += config.same_gallery_penalty
    if left.session_id == right.session_id:
        sim += 0.12
    return min(1.0, sim)


def _window_redundancy_penalty(
    candidate: CalibratedLotCandidate,
    recent_selected: Sequence[CalibratedLotCandidate],
    config: RerankConfig,
) -> float:
    if not recent_selected:
        return 0.0
    window = recent_selected[-config.sliding_window_size :]
    best_penalty = 0.0
    window_len = len(window)
    for offset, prev in enumerate(window):
        recency_dist = window_len - offset
        proximity_factor = 1.0 / float(recency_dist)
        sim = _pairwise_catalog_similarity(candidate, prev, config) * proximity_factor
        if sim > best_penalty:
            best_penalty = sim
    return best_penalty


def _compute_diversity_stats(items: Sequence[RerankedLotItem]) -> tuple[int, int, float]:
    if not items:
        return 0, 0, 0.0
    schools = [item.school for item in items]
    distinct = len(set(schools))
    max_run = 1
    current_run = 1
    switches = 0
    for idx in range(1, len(schools)):
        if schools[idx] == schools[idx - 1]:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            switches += 1
            current_run = 1
    switch_rate = (switches / (len(schools) - 1)) if len(schools) > 1 else 1.0
    return distinct, max_run, switch_rate


def rerank_with_school_mmr(
    collector_id: str,
    request_ts: int,
    state_digest: str,
    candidates: Sequence[CalibratedLotCandidate],
    config: RerankConfig,
) -> SchoolMmrBatch:
    """Combine RRF rank fusion with sliding-window school/gallery MMR diversification."""
    fused = compute_rrf_rankings(candidates, config)
    if not fused:
        return SchoolMmrBatch(
            collector_id=collector_id,
            request_ts=request_ts,
            state_digest=state_digest,
            distinct_school_count=0,
            max_consecutive_same_school=0,
            school_switch_rate=0.0,
            rrf_ordered_lot_ids=(),
            reranked_items=[],
        )

    rrf_order = tuple(entry[0].lot_id for entry in fused)
    rrf_values = [entry[3] for entry in fused]
    max_rrf = max(rrf_values)

    remaining = list(fused)
    selected_cands: list[CalibratedLotCandidate] = []
    reranked: list[RerankedLotItem] = []

    while remaining:
        best_idx = 0
        best_key: tuple[float, float, str] | None = None
        best_penalty = 0.0
        best_obj = 0.0

        for idx, (cand, _p_rank, _u_rank, rrf_val) in enumerate(remaining):
            norm_rel = (rrf_val / max_rrf) if max_rrf > 1e-12 else 1.0
            penalty = _window_redundancy_penalty(cand, selected_cands, config)
            objective = (config.mmr_lambda * norm_rel) - ((1.0 - config.mmr_lambda) * penalty)
            sort_key = (objective, rrf_val, cand.lot_id)
            if best_key is None or (sort_key[0] > best_key[0] + 1e-12) or (
                abs(sort_key[0] - best_key[0]) <= 1e-12
                and (sort_key[1] > best_key[1] + 1e-12 or (abs(sort_key[1] - best_key[1]) <= 1e-12 and sort_key[2] < best_key[2]))
            ):
                best_key = sort_key
                best_idx = idx
                best_penalty = penalty
                best_obj = objective

        cand, p_rank, u_rank, rrf_val = remaining.pop(best_idx)
        selected_cands.append(cand)
        reranked.append(
            RerankedLotItem(
                rank_position=len(reranked) + 1,
                lot_id=cand.lot_id,
                session_id=cand.session_id,
                title=cand.title,
                school=cand.school,
                gallery=cand.gallery,
                reserve_price_cny=cand.reserve_price_cny,
                estimate_mid_cny=cand.estimate_mid_cny,
                remaining_seconds=cand.remaining_seconds,
                urgency_band=cand.urgency_band,
                urgency_score=cand.urgency_score,
                calibrated_win_prob=cand.calibrated_win_prob,
                adjusted_propensity_score=cand.adjusted_propensity_score,
                propensity_rank=p_rank,
                urgency_rank=u_rank,
                rrf_score=rrf_val,
                mmr_diversity_penalty=best_penalty,
                mmr_objective=best_obj,
                has_session_conflict=cand.has_session_conflict,
            )
        )

    distinct_schools, max_run, switch_rate = _compute_diversity_stats(reranked)
    return SchoolMmrBatch(
        collector_id=collector_id,
        request_ts=request_ts,
        state_digest=state_digest,
        distinct_school_count=distinct_schools,
        max_consecutive_same_school=max_run,
        school_switch_rate=switch_rate,
        rrf_ordered_lot_ids=rrf_order,
        reranked_items=reranked,
    )
