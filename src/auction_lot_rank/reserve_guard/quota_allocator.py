"""Reserve price guardrail and exact-conservation Largest Remainder quota allocation engine."""

from __future__ import annotations

import math
from typing import Mapping

from auction_lot_rank.closing_urgency.contracts import SessionScheduleRecord
from auction_lot_rank.collector_signal.contracts import CollectorFeatureVector
from auction_lot_rank.reserve_guard.contracts import (
    GuardedCatalogResult,
    GuardFilteredLot,
    ReserveGuardConfig,
    SessionQuotaPlan,
)
from auction_lot_rank.school_mmr.contracts import RerankedLotItem, SchoolMmrBatch


def allocate_largest_remainder_quotas(
    total_slots: int,
    session_weights: Mapping[str, float],
) -> tuple[dict[str, int], dict[str, float]]:
    """Allocate integer booth slots via Hamilton / Largest Remainder Method (TRAP-24).

    Guarantees exact slot conservation: sum(allocated.values()) == total_slots
    whenever total_slots >= 0 and at least one positive weight exists.
    """
    slots = max(0, int(total_slots))
    positive = {
        sid: float(w)
        for sid, w in session_weights.items()
        if float(w) > 0.0 and math.isfinite(float(w))
    }
    if not positive:
        return {}, {}
    if slots == 0:
        return {sid: 0 for sid in sorted(positive)}, {sid: 0.0 for sid in sorted(positive)}

    total_weight = sum(positive.values())
    exact_quotas: dict[str, float] = {}
    base_alloc: dict[str, int] = {}
    remainders: list[tuple[float, float, str]] = []

    for sid in sorted(positive):
        w = positive[sid]
        exact = (slots * w) / total_weight
        floored = int(math.floor(exact))
        exact_quotas[sid] = exact
        base_alloc[sid] = floored
        remainders.append((exact - floored, w, sid))

    leftover = slots - sum(base_alloc.values())
    remainders.sort(key=lambda entry: (-entry[0], -entry[1], entry[2]))
    for idx in range(leftover):
        _, _, sid = remainders[idx]
        base_alloc[sid] += 1

    return base_alloc, exact_quotas


def _filter_by_reserve_guardrail(
    collector: CollectorFeatureVector,
    items: list[RerankedLotItem],
    config: ReserveGuardConfig,
) -> tuple[list[RerankedLotItem], list[GuardFilteredLot]]:
    max_reserve = collector.qualification.effective_buying_power_cny * config.max_reserve_to_credit_ratio
    eligible: list[RerankedLotItem] = []
    filtered: list[GuardFilteredLot] = []

    for item in items:
        if not collector.qualification.is_bid_eligible:
            filtered.append(
                GuardFilteredLot(
                    lot_id=item.lot_id,
                    session_id=item.session_id,
                    reserve_price_cny=item.reserve_price_cny,
                    collector_max_reserve_cny=max_reserve,
                    filter_reason="COLLECTOR_NOT_ELIGIBLE",
                )
            )
            continue
        if item.reserve_price_cny > max_reserve + 1e-6:
            filtered.append(
                GuardFilteredLot(
                    lot_id=item.lot_id,
                    session_id=item.session_id,
                    reserve_price_cny=item.reserve_price_cny,
                    collector_max_reserve_cny=max_reserve,
                    filter_reason="RESERVE_EXCEEDS_COLLECTOR_POWER",
                )
            )
            continue
        eligible.append(item)

    return eligible, filtered


def _select_quota_balanced_sequence(
    eligible: list[RerankedLotItem],
    target_alloc: dict[str, int],
    effective_slots: int,
    enforce_quotas: bool,
) -> tuple[list[RerankedLotItem], dict[str, int], dict[str, int]]:
    if not eligible or effective_slots <= 0:
        return [], {sid: 0 for sid in target_alloc}, {sid: 0 for sid in target_alloc}

    if not enforce_quotas or not target_alloc:
        chosen = eligible[:effective_slots]
        filled: dict[str, int] = {sid: 0 for sid in target_alloc}
        for item in chosen:
            filled[item.session_id] = filled.get(item.session_id, 0) + 1
        return chosen, filled, {sid: 0 for sid in target_alloc}

    selected: list[RerankedLotItem] = []
    selected_ids: set[str] = set()
    filled_counts: dict[str, int] = {sid: 0 for sid in target_alloc}
    spillover_counts: dict[str, int] = {sid: 0 for sid in target_alloc}

    # First pass: preserve MMR order while filling each session up to its conserved quota
    for item in eligible:
        if len(selected) >= effective_slots:
            break
        sid = item.session_id
        quota = target_alloc.get(sid, 0)
        if filled_counts.get(sid, 0) < quota:
            selected.append(item)
            selected_ids.add(item.lot_id)
            filled_counts[sid] = filled_counts.get(sid, 0) + 1

    # Second pass: deterministic spillover if any session lacked enough eligible lots
    if len(selected) < effective_slots:
        for item in eligible:
            if len(selected) >= effective_slots:
                break
            if item.lot_id in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(item.lot_id)
            sid = item.session_id
            filled_counts[sid] = filled_counts.get(sid, 0) + 1
            spillover_counts[sid] = spillover_counts.get(sid, 0) + 1

    return selected, filled_counts, spillover_counts


def enforce_reserve_guard_and_quotas(
    collector: CollectorFeatureVector,
    sessions: Mapping[str, SessionScheduleRecord],
    mmr_batch: SchoolMmrBatch,
    requested_slots: int,
    config: ReserveGuardConfig,
    *,
    cache_status: str = "MISS_COMPUTED",
    stale_cache_rejected: bool = False,
    previous_cached_digest: str | None = None,
) -> GuardedCatalogResult:
    """Apply reserve guardrails and largest-remainder consignor booth slot quotas."""
    eligible, filtered = _filter_by_reserve_guardrail(collector, mmr_batch.reranked_items, config)
    req_slots = max(0, int(requested_slots))
    eff_slots = min(req_slots, len(eligible))

    active_weights = {
        sid: sess.valuation_weight
        for sid, sess in sessions.items()
        if sess.status == "ACTIVE" and sess.valuation_weight > 0.0
    }
    allocated_map, exact_map = allocate_largest_remainder_quotas(eff_slots, active_weights)
    quota_conserved = (sum(allocated_map.values()) == eff_slots) if active_weights else (eff_slots == 0)

    chosen, filled_counts, spillover_counts = _select_quota_balanced_sequence(
        eligible=eligible,
        target_alloc=allocated_map,
        effective_slots=eff_slots,
        enforce_quotas=config.enforce_consignor_quotas,
    )

    plans: list[SessionQuotaPlan] = []
    for sid in sorted(active_weights):
        sess = sessions[sid]
        plans.append(
            SessionQuotaPlan(
                session_id=sid,
                consignor_group=sess.consignor_group,
                valuation_weight=sess.valuation_weight,
                exact_quota=exact_map.get(sid, 0.0),
                allocated_slots=allocated_map.get(sid, 0),
                filled_slots=filled_counts.get(sid, 0),
                spillover_slots=spillover_counts.get(sid, 0),
            )
        )

    displayed_dicts: list[dict[str, object]] = []
    for pos, item in enumerate(chosen, start=1):
        row = item.to_dict()
        row["display_slot"] = pos
        displayed_dicts.append(row)

    return GuardedCatalogResult(
        collector_id=collector.collector_id,
        request_ts=mmr_batch.request_ts,
        state_digest=mmr_batch.state_digest,
        requested_slots=req_slots,
        effective_slots=eff_slots,
        quota_conserved=quota_conserved,
        cache_status=cache_status,
        stale_cache_rejected=stale_cache_rejected,
        previous_cached_digest=previous_cached_digest,
        quota_plans=plans,
        filtered_lots=filtered,
        displayed_lots=displayed_dicts,
    )
