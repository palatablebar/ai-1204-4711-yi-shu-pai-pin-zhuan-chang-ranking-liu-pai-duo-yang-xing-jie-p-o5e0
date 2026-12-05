"""End-to-end integration tests for CLI, HTTP dispatch, WAL propagation, dirty data, and anti-naive counterexamples."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from auction_lot_rank.cli import (
    DEFAULT_DEGRADED_BUNDLE,
    DEFAULT_DEMO_BUNDLE,
    DEFAULT_POLICY_PATH,
    main as cli_main,
)
from auction_lot_rank.core.auction_store import AuctionStore, load_policy_file
from auction_lot_rank.isotonic_adjust import CalibratedLotCandidate
from auction_lot_rank.reserve_guard.quota_allocator import allocate_largest_remainder_quotas
from auction_lot_rank.school_mmr import RerankConfig
from auction_lot_rank.school_mmr.diversity_reranker import compute_rrf_rankings
from auction_lot_rank.server import dispatch_request


class TestEndToEndPipeline(unittest.TestCase):
    def _run_cli_json(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(argv)
        return code, json.loads(buf.getvalue())

    def test_cli_demo_and_degraded_subcommands(self) -> None:
        code_demo, demo_out = self._run_cli_json(["demo"])
        self.assertEqual(code_demo, 0)
        self.assertEqual(demo_out["initial_cache_status"], "MISS_COMPUTED")
        self.assertEqual(demo_out["second_call_cache_status"], "HIT")
        self.assertEqual(demo_out["post_update_cache_status"], "STALE_RECOMPUTED")
        self.assertTrue(demo_out["stale_cache_rejected"])
        self.assertTrue(demo_out["quota_conserved"])
        self.assertLessEqual(demo_out["ece_after"], demo_out["ece_before"])
        self.assertTrue(demo_out["proof_verification"]["verified_ok"])

        code_deg, deg_out = self._run_cli_json(["degraded"])
        self.assertEqual(code_deg, 0)
        self.assertEqual(deg_out["leaked_future_events_dropped"], 2)
        self.assertIn("LOT-EXACT-CLOSE", deg_out["evicted_closed_lots"])
        self.assertIn("LOT-PAST-CLOSED", deg_out["evicted_closed_lots"])
        self.assertEqual(len(deg_out["window_conflicts"]), 1)
        self.assertIn("LOT-OOD-FAKE-HIGH", deg_out["ood_rejected_lots"])
        self.assertIn("LOT-RESERVE-BREACH", deg_out["reserve_filtered_lots"])
        self.assertTrue(deg_out["quota_conserved"])
        self.assertTrue(deg_out["proof_verification"]["verified_ok"])

    def test_http_dispatch_full_lifecycle_and_cache_invalidation(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        bundle = json.loads(DEFAULT_DEMO_BUNDLE.read_text(encoding="utf-8"))
        policy = load_policy_file(DEFAULT_POLICY_PATH)

        code, health = dispatch_request("GET", "/healthz", store=store)
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code, routes = dispatch_request("GET", "/routes", store=store)
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(routes["routes"]), 7)

        code, loaded = dispatch_request(
            "POST",
            "/api/catalog/load",
            {"bundle": bundle, "policy": policy},
            store=store,
        )
        self.assertEqual(code, 200)
        self.assertTrue(loaded["loaded"])

        rank_req = {"collector_id": "COL-SH-0891", "request_ts": 1775030400, "slot_limit": 9}
        code, r1 = dispatch_request("POST", "/api/rank", rank_req, store=store)
        self.assertEqual(code, 200)
        self.assertEqual(r1["guarded_catalog"]["cache_status"], "MISS_COMPUTED")

        code, r2 = dispatch_request("POST", "/api/rank", rank_req, store=store)
        self.assertEqual(code, 200)
        self.assertEqual(r2["guarded_catalog"]["cache_status"], "HIT")

        code, upd = dispatch_request(
            "POST",
            "/api/sessions/update",
            {
                "session_id": "SES-INK-SPRING",
                "extend_lot_close_seconds": 1200,
                "new_valuation_weight": 0.50,
            },
            store=store,
        )
        self.assertEqual(code, 200)
        self.assertEqual(upd["updated_sessions"][0]["version"], 2)

        code, r3 = dispatch_request("POST", "/api/rank", rank_req, store=store)
        self.assertEqual(code, 200)
        self.assertEqual(r3["guarded_catalog"]["cache_status"], "STALE_RECOMPUTED")
        self.assertTrue(r3["guarded_catalog"]["stale_cache_rejected"])

        # Verify older receipt is now superseded, while latest receipt is current
        code, old_verify = dispatch_request(
            "POST",
            "/api/proof/verify",
            {"receipt": r1["proof_receipt"]},
            store=store,
        )
        self.assertEqual(code, 200)
        self.assertTrue(old_verify["signature_valid"])
        self.assertFalse(old_verify["state_current"])

        code, latest_verify = dispatch_request("POST", "/api/proof/verify", {}, store=store)
        self.assertEqual(code, 200)
        self.assertTrue(latest_verify["verified_ok"])
        self.assertTrue(latest_verify["state_current"])

    def test_cross_module_session_extension_propagates_to_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "auction_wal.sqlite3"
            store = AuctionStore(db_file)
            self.assertEqual(store.journal_mode().lower(), "wal")
            store.close()

            code1, rank1 = self._run_cli_json(
                [
                    "--db",
                    str(db_file),
                    "rank",
                    "--bundle-file",
                    str(DEFAULT_DEMO_BUNDLE),
                    "--collector-id",
                    "COL-SH-0891",
                    "--request-ts",
                    "1775030400",
                    "--slots",
                    "8",
                ]
            )
            self.assertEqual(code1, 0)
            self.assertEqual(rank1["proof_receipt"]["session_versions"]["SES-INK-SPRING"], 1)

            code2, upd = self._run_cli_json(
                [
                    "--db",
                    str(db_file),
                    "update-session",
                    "--session-id",
                    "SES-INK-SPRING",
                    "--extend-seconds",
                    "1800",
                    "--new-weight",
                    "0.52",
                ]
            )
            self.assertEqual(code2, 0)
            self.assertEqual(upd["updated_sessions"][0]["version"], 2)

            code3, rank2 = self._run_cli_json(
                [
                    "--db",
                    str(db_file),
                    "rank",
                    "--collector-id",
                    "COL-SH-0891",
                    "--request-ts",
                    "1775030400",
                    "--slots",
                    "8",
                ]
            )
            self.assertEqual(code3, 0)
            self.assertEqual(rank2["proof_receipt"]["session_versions"]["SES-INK-SPRING"], 2)
            self.assertTrue(rank2["guarded_catalog"]["stale_cache_rejected"])

            code4, proof_verify = self._run_cli_json(["--db", str(db_file), "proof", "--verify-latest"])
            self.assertEqual(code4, 0)
            self.assertTrue(proof_verify["verified_ok"])
            self.assertTrue(proof_verify["state_current"])

    def test_dirty_catalog_degradation_all_guardrails_active(self) -> None:
        store = AuctionStore(":memory:")
        self.addCleanup(store.close)
        bundle = json.loads(DEFAULT_DEGRADED_BUNDLE.read_text(encoding="utf-8"))
        policy = load_policy_file(DEFAULT_POLICY_PATH)
        store.load_catalog_bundle(bundle, policy)

        code, ranked = dispatch_request(
            "POST",
            "/api/rank",
            {"collector_id": "COL-BJ-0404", "request_ts": 1775030400, "slot_limit": 6},
            store=store,
        )
        self.assertEqual(code, 200)
        displayed = ranked["proof_receipt"]["displayed_lot_ids"]
        # Valid extreme-logit lots survive without NaN/Inf, while closed/OOD/over-reserve lots are excluded
        self.assertIn("LOT-EXTREME-LOGIT-VALID", displayed)
        self.assertIn("LOT-CLEAN-KILN-01", displayed)
        self.assertNotIn("LOT-EXACT-CLOSE", displayed)
        self.assertNotIn("LOT-OOD-FAKE-HIGH", displayed)
        self.assertNotIn("LOT-RESERVE-BREACH", displayed)
        self.assertEqual(ranked["collector_signals"]["leaked_future_events_dropped"], 2)

    def test_anti_naive_counterexamples_rrf_and_ips_and_largest_remainder(self) -> None:
        """Prove naive weighted sum and naive rounding fail where RRF and Largest Remainder succeed."""
        # 1. Counterexample: naive linear sum flips when urgency is scaled 100x, whereas RRF is invariant
        c1 = CalibratedLotCandidate(
            "LOT-PROP-KING", "S1", "A", "书画", "G1", 400000.0, 500000.0, 0.9,
            1800, "warming_floor", 1.15, 0.92, 0.92, 0.92, 0.92, 1.0, 0.1, False,
        )
        c2 = CalibratedLotCandidate(
            "LOT-URG-KING", "S2", "B", "瓷器", "G2", 400000.0, 500000.0, 0.9,
            100, "final_hammer", 2.10, 0.45, 0.45, 0.45, 0.45, 1.0, 0.1, False,
        )
        naive_unscaled = sorted([c1, c2], key=lambda c: -(0.7 * c.adjusted_propensity_score + 0.3 * (c.urgency_score / 10.0)))
        naive_scaled = sorted([c1, c2], key=lambda c: -(0.7 * c.adjusted_propensity_score + 0.3 * (c.urgency_score * 10.0)))
        self.assertNotEqual([c.lot_id for c in naive_unscaled], [c.lot_id for c in naive_scaled])

        rrf_unscaled = compute_rrf_rankings([c1, c2], RerankConfig(propensity_rrf_weight=0.7, urgency_rrf_weight=0.3))
        c1_scaled = CalibratedLotCandidate(**{**c1.__dict__, "urgency_score": c1.urgency_score * 1000.0})
        c2_scaled = CalibratedLotCandidate(**{**c2.__dict__, "urgency_score": c2.urgency_score * 1000.0})
        rrf_scaled = compute_rrf_rankings([c1_scaled, c2_scaled], RerankConfig(propensity_rrf_weight=0.7, urgency_rrf_weight=0.3))
        self.assertEqual([e[0].lot_id for e in rrf_unscaled], [e[0].lot_id for e in rrf_scaled])

        # 2. Counterexample: naive round() on three equal weights for 10 slots yields 3+3+3=9 != 10
        naive_round_sum = sum(round(10 * (1.0 / 3.0)) for _ in range(3))
        self.assertNotEqual(naive_round_sum, 10)
        conserved_alloc, _ = allocate_largest_remainder_quotas(10, {"S1": 1.0, "S2": 1.0, "S3": 1.0})
        self.assertEqual(sum(conserved_alloc.values()), 10)


if __name__ == "__main__":
    unittest.main()
