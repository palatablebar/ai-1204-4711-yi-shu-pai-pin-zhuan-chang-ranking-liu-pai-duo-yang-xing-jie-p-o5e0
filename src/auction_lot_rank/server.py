"""Pure-stdlib ThreadingHTTPServer API for art auction lot reranking and proof verification."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from auction_lot_rank.catalog_proof import CatalogProofReceipt, CatalogProofService
from auction_lot_rank.cli import (
    DEFAULT_DEMO_BUNDLE,
    DEFAULT_POLICY_PATH,
    apply_session_patch,
    execute_ranking_pipeline,
)
from auction_lot_rank.core.auction_store import AuctionStore, load_policy_file
from auction_lot_rank.isotonic_adjust import IsotonicAdjustService


ROUTE_SPEC: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service health and live state digest"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API endpoints"},
    {"method": "GET", "path": "/api/sessions", "summary": "List auction session schedules and versions"},
    {"method": "POST", "path": "/api/catalog/load", "summary": "Load catalog bundle into SQLite WAL store"},
    {"method": "POST", "path": "/api/sessions/update", "summary": "Update session window/status and invalidate stale caches"},
    {"method": "POST", "path": "/api/rank", "summary": "Execute M1..M7 ranking pipeline and issue proof receipt"},
    {"method": "GET", "path": "/api/proofs", "summary": "List recent persisted catalog proof receipts"},
    {"method": "POST", "path": "/api/proof/verify", "summary": "Verify proof receipt signature, quota math, and state currency"},
    {"method": "GET", "path": "/api/calibration/curves", "summary": "Inspect per-school PAVA curves, fallback basis and PIT accounting"},
]


def dispatch_request(
    method: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
    *,
    store: AuctionStore,
    policy_path: str | Path = DEFAULT_POLICY_PATH,
) -> tuple[int, dict[str, Any]]:
    """In-process HTTP route dispatcher shared by ThreadingHTTPServer and unit tests."""
    verb = method.upper()
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    payload = body if isinstance(body, dict) else {}

    try:
        if verb == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "journal_mode": store.journal_mode(),
                "policy_meta": store.get_policy_meta(),
                "live_state_digest": store.compute_live_state_digest(),
                "session_count": len(store.list_sessions()),
                "lot_count": len(store.list_lots()),
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": ROUTE_SPEC}

        if verb == "GET" and path == "/api/sessions":
            return HTTPStatus.OK, {
                "live_state_digest": store.compute_live_state_digest(),
                "sessions": store.list_sessions(),
            }

        if verb == "POST" and path == "/api/catalog/load":
            policy = payload.get("policy") or load_policy_file(policy_path)
            bundle = payload.get("bundle") or payload
            digest = store.load_catalog_bundle(bundle, policy)
            return HTTPStatus.OK, {
                "loaded": True,
                "live_state_digest": digest,
                "session_count": len(store.list_sessions()),
                "lot_count": len(store.list_lots()),
            }

        if verb == "POST" and path == "/api/sessions/update":
            if "session_updates" not in payload and "session_id" in payload:
                patch_doc = {
                    "update_reason": payload.get("update_reason", "api_session_update"),
                    "session_updates": [payload],
                    "policy_patch": payload.get("policy_patch"),
                }
            else:
                patch_doc = payload
            result = apply_session_patch(store, patch_doc)
            return HTTPStatus.OK, result

        if verb == "POST" and path == "/api/rank":
            collector_id = payload.get("collector_id")
            request_ts = payload.get("request_ts")
            if not collector_id or request_ts is None:
                return HTTPStatus.BAD_REQUEST, {
                    "error": "collector_id and request_ts are required",
                }
            slot_limit = payload.get("slot_limit")
            use_cache = bool(payload.get("use_cache", True))
            ranked = execute_ranking_pipeline(
                store,
                collector_id=str(collector_id),
                request_ts=int(request_ts),
                slot_limit=int(slot_limit) if slot_limit is not None else None,
                use_cache=use_cache,
            )
            return HTTPStatus.OK, ranked

        if verb == "GET" and path == "/api/proofs":
            limit_raw = query.get("limit", ["10"])[0]
            limit = max(1, min(100, int(limit_raw)))
            proof_svc = CatalogProofService(store)
            receipts = [r.to_dict() for r in proof_svc.list_recent_receipts(limit=limit)]
            return HTTPStatus.OK, {"receipt_count": len(receipts), "receipts": receipts}

        if verb == "POST" and path == "/api/proof/verify":
            proof_svc = CatalogProofService(store)
            if "receipt" in payload:
                receipt = CatalogProofReceipt.from_dict(payload["receipt"])
                report = proof_svc.verify_receipt(receipt, check_live_state=True)
            else:
                report = proof_svc.verify_latest_receipt()
            return HTTPStatus.OK, report.to_dict()

        if verb == "GET" and path == "/api/calibration/curves":
            calib_svc = IsotonicAdjustService(store)
            request_ts_raw = query.get("request_ts", [None])[0]
            batch_tag = query.get("batch_tag", ["default"])[0]
            report = calib_svc.inspect_calibration_curve(
                batch_tag=batch_tag,
                request_ts=int(request_ts_raw) if request_ts_raw not in (None, "") else None,
            )
            return HTTPStatus.OK, report

        return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}
    except KeyError as exc:
        return HTTPStatus.NOT_FOUND, {"error": str(exc)}
    except ValueError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}


def create_server(
    host: str,
    port: int,
    store: AuctionStore,
    policy_path: str | Path = DEFAULT_POLICY_PATH,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given AuctionStore."""

    class AuctionRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            code, resp = dispatch_request("GET", self.path, None, store=store, policy_path=policy_path)
            self._send_json(code, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return
            code, resp = dispatch_request("POST", self.path, body, store=store, policy_path=policy_path)
            self._send_json(code, resp)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, int(port)), AuctionRequestHandler)


def bootstrap_store_if_empty(store: AuctionStore, policy_path: Path) -> None:
    if not store.list_sessions() and DEFAULT_DEMO_BUNDLE.is_file():
        with DEFAULT_DEMO_BUNDLE.open("r", encoding="utf-8") as handle:
            bundle = json.load(handle)
        policy = load_policy_file(policy_path)
        store.load_catalog_bundle(bundle, policy)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run auction_lot_rank HTTP API server.")
    parser.add_argument("--host", default=os.environ.get("AUCTION_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AUCTION_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("AUCTION_DB_PATH", "data/auction_rank.sqlite3"))
    parser.add_argument("--policy", default=os.environ.get("AUCTION_POLICY_PATH", str(DEFAULT_POLICY_PATH)))
    args = parser.parse_args(argv)

    policy_path = Path(args.policy)
    store = AuctionStore(args.db)
    bootstrap_store_if_empty(store, policy_path)
    httpd = create_server(args.host, args.port, store, policy_path=policy_path)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
