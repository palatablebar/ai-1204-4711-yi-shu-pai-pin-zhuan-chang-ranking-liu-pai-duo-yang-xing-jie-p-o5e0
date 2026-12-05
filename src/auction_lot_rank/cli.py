"""CLI entrypoint and end-to-end pipeline orchestration for auction_lot_rank."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from auction_lot_rank.bid_propensity import BidPropensityService
from auction_lot_rank.catalog_proof import CatalogProofService
from auction_lot_rank.closing_urgency import ClosingUrgencyService
from auction_lot_rank.collector_signal import CollectorSignalService
from auction_lot_rank.core.auction_store import AuctionStore, load_policy_file
from auction_lot_rank.isotonic_adjust import IsotonicAdjustService
from auction_lot_rank.reserve_guard import ReserveGuardService
from auction_lot_rank.school_mmr import SchoolMmrService


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = PROJECT_ROOT / "configs" / "auction_policy.json"
DEFAULT_DEMO_BUNDLE = PROJECT_ROOT / "sample_data" / "spring_catalog_lots.json"
DEFAULT_PATCH_FILE = PROJECT_ROOT / "sample_data" / "session_extension_patch.json"
DEFAULT_DEGRADED_BUNDLE = PROJECT_ROOT / "sample_data" / "degraded_catalog_dirty.json"


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def execute_ranking_pipeline(
    store: AuctionStore,
    collector_id: str,
    request_ts: int,
    *,
    slot_limit: int | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Execute M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7 ranking and proof pipeline."""
    collector_svc = CollectorSignalService(store)
    urgency_svc = ClosingUrgencyService(store)
    propensity_svc = BidPropensityService(store)
    calib_svc = IsotonicAdjustService(store)
    mmr_svc = SchoolMmrService(store)
    guard_svc = ReserveGuardService(store)
    proof_svc = CatalogProofService(store)

    collector_vec = collector_svc.resolve_collector_signals(collector_id, request_ts)
    urgency_batch = urgency_svc.evaluate_catalog_urgency(request_ts)
    propensity_batch = propensity_svc.rank_propensity(collector_vec, urgency_batch)
    calibration_result = calib_svc.calibrate_batch(propensity_batch)
    mmr_batch = mmr_svc.rerank_catalog(calibration_result)
    guarded_result = guard_svc.apply_guard_and_quotas(
        collector=collector_vec,
        sessions=urgency_batch.sessions,
        mmr_batch=mmr_batch,
        slot_limit=slot_limit,
        use_cache=use_cache,
    )
    receipt = proof_svc.issue_and_persist_receipt(
        urgency_batch=urgency_batch,
        calibration_result=calibration_result,
        mmr_batch=mmr_batch,
        guarded_result=guarded_result,
    )
    verification = proof_svc.verify_receipt(receipt, check_live_state=True)

    return {
        "collector_signals": collector_vec.to_dict(),
        "urgency_summary": {
            "active_count": len(urgency_batch.active_assessments),
            "evicted_count": len(urgency_batch.evicted_assessments),
            "evicted_lots": [a.to_dict() for a in urgency_batch.evicted_assessments],
            "window_conflicts": [c.to_dict() for c in urgency_batch.window_conflicts],
        },
        "propensity_summary": {
            "logsumexp_normalizer": round(propensity_batch.logsumexp_normalizer, 6),
            "candidate_count": len(propensity_batch.candidates),
        },
        "calibration_summary": {
            "ece_before": round(calibration_result.ece_before, 6),
            "ece_after": round(calibration_result.ece_after, 6),
            "accepted_count": len(calibration_result.accepted_candidates),
            "ood_rejected_lots": [c.to_dict() for c in calibration_result.ood_rejected_candidates],
            "pit": dict(calibration_result.pit_summary),
            "school_curve_count": len(calibration_result.curve_evidence),
            "school_curve_fitted": [
                ev.school for ev in calibration_result.curve_evidence
                if ev.status == "SCHOOL_CURVE_FITTED"
            ],
            "school_curve_fallback": [
                {
                    "school": ev.school,
                    "status": ev.status,
                    "basis": ev.basis,
                    "fallback_reason": ev.fallback_reason,
                    "sample_count": ev.sample_count,
                    "min_required_samples": ev.min_required_samples,
                }
                for ev in calibration_result.curve_evidence
                if ev.status != "SCHOOL_CURVE_FITTED"
            ],
            "school_curves": [ev.to_dict() for ev in calibration_result.curve_evidence],
            "valuation_dispersion": dict(calibration_result.dispersion_summary),
        },
        "calibration_evidence": calibration_result.evidence_payload(),
        "mmr_summary": {
            "distinct_school_count": mmr_batch.distinct_school_count,
            "max_consecutive_same_school": mmr_batch.max_consecutive_same_school,
            "school_switch_rate": round(mmr_batch.school_switch_rate, 4),
            "rrf_ordered_lot_ids": list(mmr_batch.rrf_ordered_lot_ids),
        },
        "guarded_catalog": guarded_result.to_dict(),
        "proof_receipt": receipt.to_dict(),
        "proof_verification": verification.to_dict(),
    }


def apply_session_patch(store: AuctionStore, patch_payload: dict[str, Any]) -> dict[str, Any]:
    """Apply session schedule extensions/closing updates and optional policy weight patches."""
    updated_sessions: list[dict[str, Any]] = []
    for item in patch_payload.get("session_updates", []):
        updated = store.update_session_schedule(
            str(item["session_id"]),
            new_effective_end_ts=item.get("new_effective_end_ts"),
            extend_lot_close_seconds=int(item.get("extend_lot_close_seconds", 0)),
            new_valuation_weight=item.get("new_valuation_weight"),
            new_status=item.get("new_status"),
        )
        updated_sessions.append(updated)

    policy_updated = False
    if patch_payload.get("policy_patch"):
        store.patch_policy(dict(patch_payload["policy_patch"]))
        policy_updated = True

    return {
        "update_reason": patch_payload.get("update_reason", "manual_update"),
        "updated_sessions": updated_sessions,
        "policy_updated": policy_updated,
        "policy_meta": store.get_policy_meta(),
        "live_state_digest": store.compute_live_state_digest(),
    }


def run_demo(db_path: str, policy_path: Path) -> dict[str, Any]:
    store = AuctionStore(db_path)
    try:
        policy = load_policy_file(policy_path)
        bundle = _read_json(DEFAULT_DEMO_BUNDLE)
        store.load_catalog_bundle(bundle, policy)
        collector_id = str(bundle["collector"]["collector_id"])
        request_ts = int(bundle["request_ts"])

        first_run = execute_ranking_pipeline(store, collector_id, request_ts, use_cache=True)
        cached_run = execute_ranking_pipeline(store, collector_id, request_ts, use_cache=True)
        patch = _read_json(DEFAULT_PATCH_FILE)
        patch_result = apply_session_patch(store, patch)
        recomputed_run = execute_ranking_pipeline(store, collector_id, request_ts, use_cache=True)

        return {
            "mode": "demo",
            "initial_cache_status": first_run["guarded_catalog"]["cache_status"],
            "second_call_cache_status": cached_run["guarded_catalog"]["cache_status"],
            "post_update_cache_status": recomputed_run["guarded_catalog"]["cache_status"],
            "stale_cache_rejected": recomputed_run["guarded_catalog"]["stale_cache_rejected"],
            "session_update": patch_result,
            "initial_displayed_lot_ids": first_run["proof_receipt"]["displayed_lot_ids"],
            "recomputed_displayed_lot_ids": recomputed_run["proof_receipt"]["displayed_lot_ids"],
            "quota_conserved": recomputed_run["proof_receipt"]["quota_conserved"],
            "ece_before": recomputed_run["calibration_summary"]["ece_before"],
            "ece_after": recomputed_run["calibration_summary"]["ece_after"],
            "school_curve_fitted": recomputed_run["calibration_summary"]["school_curve_fitted"],
            "school_curve_fallback": recomputed_run["calibration_summary"]["school_curve_fallback"],
            "calibration_pit": recomputed_run["calibration_summary"]["pit"],
            "calibration_evidence": recomputed_run["calibration_evidence"],
            "proof_verification": recomputed_run["proof_verification"],
        }
    finally:
        store.close()


def run_degraded(db_path: str, policy_path: Path) -> dict[str, Any]:
    store = AuctionStore(db_path)
    try:
        policy = load_policy_file(policy_path)
        bundle = _read_json(DEFAULT_DEGRADED_BUNDLE)
        store.load_catalog_bundle(bundle, policy)
        collector_id = str(bundle["collector"]["collector_id"])
        request_ts = int(bundle["request_ts"])
        result = execute_ranking_pipeline(store, collector_id, request_ts, use_cache=False)
        return {
            "mode": "degraded",
            "leaked_future_events_dropped": result["collector_signals"]["leaked_future_events_dropped"],
            "evicted_closed_lots": [item["lot_id"] for item in result["urgency_summary"]["evicted_lots"]],
            "window_conflicts": result["urgency_summary"]["window_conflicts"],
            "ood_rejected_lots": [item["lot_id"] for item in result["calibration_summary"]["ood_rejected_lots"]],
            "school_curve_fitted": result["calibration_summary"]["school_curve_fitted"],
            "school_curve_fallback": result["calibration_summary"]["school_curve_fallback"],
            "calibration_pit": result["calibration_summary"]["pit"],
            "calibration_evidence": result["calibration_evidence"],
            "reserve_filtered_lots": [item["lot_id"] for item in result["guarded_catalog"]["filtered_lots"]],
            "displayed_lot_ids": result["proof_receipt"]["displayed_lot_ids"],
            "quota_conserved": result["proof_receipt"]["quota_conserved"],
            "proof_verification": result["proof_verification"],
        }
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auction-lot-rank",
        description="Art auction session precision ranking and closing-urgency reranking CLI.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="SQLite database path (default: :memory: for demo/degraded, or AUCTION_DB_PATH).",
    )
    parser.add_argument(
        "--policy",
        default=os.environ.get("AUCTION_POLICY_PATH", str(DEFAULT_POLICY_PATH)),
        help="Path to auction policy JSON file.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run clean spring auction demo with session update & cache invalidation.")
    sub.add_parser("degraded", help="Run adversarial dirty catalog with future leaks, OOD lots, and conflicts.")

    p_update = sub.add_parser("update-session", help="Update session closing schedule or policy weights.")
    p_update.add_argument("--session-id", help="Session ID to update.")
    p_update.add_argument("--extend-seconds", type=int, default=0, help="Seconds to shift lot closing timestamps.")
    p_update.add_argument("--new-end-ts", type=int, default=None, help="New session effective_end_ts.")
    p_update.add_argument("--new-weight", type=float, default=None, help="New consignor valuation weight.")
    p_update.add_argument("--status", default=None, help="New session status (ACTIVE/CLOSED).")
    p_update.add_argument("--patch-file", default=None, help="Optional JSON patch file.")

    p_rank = sub.add_parser("rank", help="Run full M1..M7 ranking pipeline for a collector.")
    p_rank.add_argument("--bundle-file", default=None, help="Optional catalog JSON bundle to load first.")
    p_rank.add_argument("--collector-id", required=True, help="Target collector ID.")
    p_rank.add_argument("--request-ts", type=int, required=True, help="Point-in-Time request epoch seconds.")
    p_rank.add_argument("--slots", type=int, default=None, help="Override display slot limit.")
    p_rank.add_argument("--no-cache", action="store_true", help="Bypass versioned rerank cache.")

    p_proof = sub.add_parser("proof", help="List or verify persisted catalog proof receipts.")
    p_proof.add_argument("--limit", type=int, default=10, help="Maximum receipts to list.")
    p_proof.add_argument("--verify-latest", action="store_true", help="Verify signature and state of latest receipt.")

    p_calib = sub.add_parser(
        "calibration-curves",
        help="Inspect global pooled and per-school PAVA curves, fallback basis and PIT accounting.",
    )
    p_calib.add_argument("--batch-tag", default="default", help="Calibration sample batch tag.")
    p_calib.add_argument("--request-ts", type=int, default=None, help="Point-in-Time cutoff epoch seconds.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    policy_path = Path(args.policy)

    if args.command == "demo":
        output = run_demo(args.db or ":memory:", policy_path)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        output = run_degraded(args.db or ":memory:", policy_path)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    store = AuctionStore(args.db or os.environ.get("AUCTION_DB_PATH", ":memory:"))
    try:
        if args.command == "update-session":
            if args.patch_file:
                payload = _read_json(args.patch_file)
            else:
                if not args.session_id:
                    parser.error("update-session requires either --patch-file or --session-id")
                payload = {
                    "update_reason": "cli_update_session",
                    "session_updates": [
                        {
                            "session_id": args.session_id,
                            "new_effective_end_ts": args.new_end_ts,
                            "extend_lot_close_seconds": args.extend_seconds,
                            "new_valuation_weight": args.new_weight,
                            "new_status": args.status,
                        }
                    ],
                }
            output = apply_session_patch(store, payload)
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0

        if args.command == "rank":
            if args.bundle_file:
                policy = load_policy_file(policy_path)
                store.load_catalog_bundle(_read_json(args.bundle_file), policy)
            output = execute_ranking_pipeline(
                store,
                collector_id=args.collector_id,
                request_ts=args.request_ts,
                slot_limit=args.slots,
                use_cache=not args.no_cache,
            )
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0

        if args.command == "proof":
            proof_svc = CatalogProofService(store)
            if args.verify_latest:
                report = proof_svc.verify_latest_receipt()
                print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
                return 0 if report.verified_ok else 2
            receipts = [item.to_dict() for item in proof_svc.list_recent_receipts(limit=args.limit)]
            print(json.dumps({"receipt_count": len(receipts), "receipts": receipts}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "calibration-curves":
            calib_svc = IsotonicAdjustService(store)
            report = calib_svc.inspect_calibration_curve(
                batch_tag=args.batch_tag,
                request_ts=args.request_ts,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    finally:
        store.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
