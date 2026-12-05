"""SQLite WAL persistence layer for auction sessions, PIT logs, rerank caches, and proofs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


def load_policy_file(policy_path: str | Path) -> dict[str, Any]:
    path = Path(policy_path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Policy file must decode to a JSON object: {path}")
    return data


def canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AuctionStore:
    """Thread-safe SQLite WAL repository coordinating cross-module state and cache digests."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            self._conn.commit()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS auction_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    venue_hall TEXT NOT NULL,
                    consignor_group TEXT NOT NULL,
                    valuation_weight REAL NOT NULL,
                    effective_start_ts INTEGER NOT NULL,
                    effective_end_ts INTEGER NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    updated_ts INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS auction_lots (
                    lot_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    school TEXT NOT NULL,
                    gallery TEXT NOT NULL,
                    open_ts INTEGER NOT NULL,
                    close_ts INTEGER NOT NULL,
                    reserve_price_cny REAL NOT NULL,
                    estimate_mid_cny REAL NOT NULL,
                    school_median_estimate_cny REAL NOT NULL,
                    appraisal_confidence REAL NOT NULL,
                    historical_slot_pos INTEGER NOT NULL,
                    historical_impressions INTEGER NOT NULL,
                    historical_bids INTEGER NOT NULL,
                    watch_count INTEGER NOT NULL,
                    base_quality_logit REAL NOT NULL,
                    lot_version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (session_id) REFERENCES auction_sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS collector_profiles (
                    collector_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    verified_tier TEXT NOT NULL,
                    deposit_balance_cny REAL NOT NULL,
                    credit_limit_cny REAL NOT NULL,
                    declared_schools_json TEXT NOT NULL,
                    preferred_galleries_json TEXT NOT NULL,
                    registration_ts INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collector_bid_logs (
                    event_id TEXT PRIMARY KEY,
                    collector_id TEXT NOT NULL,
                    lot_id TEXT NOT NULL,
                    school TEXT NOT NULL,
                    gallery TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    amount_cny REAL NOT NULL,
                    event_ts INTEGER NOT NULL,
                    won INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_bid_logs_collector_ts
                    ON collector_bid_logs (collector_id, event_ts);

                CREATE TABLE IF NOT EXISTS calibration_observations (
                    obs_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    raw_score REAL NOT NULL,
                    outcome INTEGER NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    batch_tag TEXT NOT NULL DEFAULT 'default',
                    school TEXT NOT NULL DEFAULT '',
                    obs_ts INTEGER
                );

                CREATE TABLE IF NOT EXISTS policy_state (
                    policy_key TEXT PRIMARY KEY,
                    policy_version TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    updated_ts INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rerank_cache (
                    cache_key TEXT PRIMARY KEY,
                    collector_id TEXT NOT NULL,
                    request_ts INTEGER NOT NULL,
                    state_digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_ts INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'FRESH'
                );

                CREATE TABLE IF NOT EXISTS catalog_proof_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    collector_id TEXT NOT NULL,
                    request_ts INTEGER NOT NULL,
                    policy_version TEXT NOT NULL,
                    state_digest TEXT NOT NULL,
                    quota_conserved INTEGER NOT NULL,
                    displayed_lot_ids_json TEXT NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_ts INTEGER NOT NULL
                );
                """
            )
            # Lightweight forward migration for pre-TRAP-56 calibration tables.
            existing_cols = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(calibration_observations)").fetchall()
            }
            if "school" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE calibration_observations ADD COLUMN school TEXT NOT NULL DEFAULT ''"
                )
            if "obs_ts" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE calibration_observations ADD COLUMN obs_ts INTEGER"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else "unknown"

    def upsert_policy(self, policy: dict[str, Any]) -> str:
        policy_version = str(policy.get("policy_version", "v1"))
        digest = canonical_digest(policy)
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO policy_state (policy_key, policy_version, policy_json, policy_digest, updated_ts)
                VALUES ('active', ?, ?, ?, ?)
                ON CONFLICT(policy_key) DO UPDATE SET
                    policy_version = excluded.policy_version,
                    policy_json = excluded.policy_json,
                    policy_digest = excluded.policy_digest,
                    updated_ts = excluded.updated_ts
                """,
                (policy_version, json.dumps(policy, ensure_ascii=False, sort_keys=True), digest, now_ts),
            )
            self._conn.commit()
        self.mark_stale_caches()
        return digest

    def get_policy(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT policy_json FROM policy_state WHERE policy_key = 'active'"
            ).fetchone()
            if row is None:
                return {}
            return json.loads(row["policy_json"])

    def get_policy_meta(self) -> dict[str, str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT policy_version, policy_digest FROM policy_state WHERE policy_key = 'active'"
            ).fetchone()
            if row is None:
                return {"policy_version": "uninitialized", "policy_digest": ""}
            return {
                "policy_version": str(row["policy_version"]),
                "policy_digest": str(row["policy_digest"]),
            }

    def patch_policy(self, patch: dict[str, Any]) -> dict[str, Any]:
        current = self.get_policy()
        merged = dict(current)
        for key, value in patch.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                nested = dict(merged[key])
                nested.update(value)
                merged[key] = nested
            else:
                merged[key] = value
        self.upsert_policy(merged)
        return merged

    def upsert_session(self, session: dict[str, Any]) -> None:
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO auction_sessions (
                    session_id, title, venue_hall, consignor_group, valuation_weight,
                    effective_start_ts, effective_end_ts, version, status, updated_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    title = excluded.title,
                    venue_hall = excluded.venue_hall,
                    consignor_group = excluded.consignor_group,
                    valuation_weight = excluded.valuation_weight,
                    effective_start_ts = excluded.effective_start_ts,
                    effective_end_ts = excluded.effective_end_ts,
                    version = excluded.version,
                    status = excluded.status,
                    updated_ts = excluded.updated_ts
                """,
                (
                    str(session["session_id"]),
                    str(session["title"]),
                    str(session["venue_hall"]),
                    str(session["consignor_group"]),
                    float(session["valuation_weight"]),
                    int(session["effective_start_ts"]),
                    int(session["effective_end_ts"]),
                    int(session.get("version", 1)),
                    str(session.get("status", "ACTIVE")),
                    now_ts,
                ),
            )
            self._conn.commit()

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM auction_sessions ORDER BY session_id ASC"
            ).fetchall()
            return [dict(row) for row in rows]

    def update_session_schedule(
        self,
        session_id: str,
        *,
        new_effective_end_ts: int | None = None,
        extend_lot_close_seconds: int = 0,
        new_valuation_weight: float | None = None,
        new_status: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM auction_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown session_id: {session_id}")
            next_version = int(row["version"]) + 1
            eff_end = int(new_effective_end_ts) if new_effective_end_ts is not None else int(row["effective_end_ts"])
            weight = float(new_valuation_weight) if new_valuation_weight is not None else float(row["valuation_weight"])
            status = str(new_status) if new_status is not None else str(row["status"])
            now_ts = int(time.time())
            self._conn.execute(
                """
                UPDATE auction_sessions
                SET effective_end_ts = ?, valuation_weight = ?, status = ?, version = ?, updated_ts = ?
                WHERE session_id = ?
                """,
                (eff_end, weight, status, next_version, now_ts, session_id),
            )
            if extend_lot_close_seconds != 0:
                self._conn.execute(
                    """
                    UPDATE auction_lots
                    SET close_ts = close_ts + ?, lot_version = lot_version + 1
                    WHERE session_id = ?
                    """,
                    (int(extend_lot_close_seconds), session_id),
                )
            elif status.upper() == "CLOSED":
                self._conn.execute(
                    """
                    UPDATE auction_lots
                    SET lot_version = lot_version + 1
                    WHERE session_id = ?
                    """,
                    (session_id,),
                )
            self._conn.commit()
        invalidated = self.mark_stale_caches()
        updated = next(s for s in self.list_sessions() if s["session_id"] == session_id)
        updated["invalidated_cache_entries"] = invalidated
        updated["live_state_digest"] = self.compute_live_state_digest()
        return updated

    def upsert_lot(self, lot: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO auction_lots (
                    lot_id, session_id, title, school, gallery, open_ts, close_ts,
                    reserve_price_cny, estimate_mid_cny, school_median_estimate_cny,
                    appraisal_confidence, historical_slot_pos, historical_impressions,
                    historical_bids, watch_count, base_quality_logit, lot_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lot_id) DO UPDATE SET
                    session_id = excluded.session_id,
                    title = excluded.title,
                    school = excluded.school,
                    gallery = excluded.gallery,
                    open_ts = excluded.open_ts,
                    close_ts = excluded.close_ts,
                    reserve_price_cny = excluded.reserve_price_cny,
                    estimate_mid_cny = excluded.estimate_mid_cny,
                    school_median_estimate_cny = excluded.school_median_estimate_cny,
                    appraisal_confidence = excluded.appraisal_confidence,
                    historical_slot_pos = excluded.historical_slot_pos,
                    historical_impressions = excluded.historical_impressions,
                    historical_bids = excluded.historical_bids,
                    watch_count = excluded.watch_count,
                    base_quality_logit = excluded.base_quality_logit,
                    lot_version = excluded.lot_version
                """,
                (
                    str(lot["lot_id"]),
                    str(lot["session_id"]),
                    str(lot["title"]),
                    str(lot["school"]),
                    str(lot["gallery"]),
                    int(lot["open_ts"]),
                    int(lot["close_ts"]),
                    float(lot["reserve_price_cny"]),
                    float(lot["estimate_mid_cny"]),
                    float(lot["school_median_estimate_cny"]),
                    float(lot["appraisal_confidence"]),
                    int(lot["historical_slot_pos"]),
                    int(lot["historical_impressions"]),
                    int(lot["historical_bids"]),
                    int(lot["watch_count"]),
                    float(lot["base_quality_logit"]),
                    int(lot.get("lot_version", 1)),
                ),
            )
            self._conn.commit()

    def list_lots(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM auction_lots ORDER BY lot_id ASC").fetchall()
            return [dict(row) for row in rows]

    def upsert_collector(self, collector: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO collector_profiles (
                    collector_id, display_name, verified_tier, deposit_balance_cny,
                    credit_limit_cny, declared_schools_json, preferred_galleries_json, registration_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(collector_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    verified_tier = excluded.verified_tier,
                    deposit_balance_cny = excluded.deposit_balance_cny,
                    credit_limit_cny = excluded.credit_limit_cny,
                    declared_schools_json = excluded.declared_schools_json,
                    preferred_galleries_json = excluded.preferred_galleries_json,
                    registration_ts = excluded.registration_ts
                """,
                (
                    str(collector["collector_id"]),
                    str(collector["display_name"]),
                    str(collector["verified_tier"]),
                    float(collector["deposit_balance_cny"]),
                    float(collector["credit_limit_cny"]),
                    json.dumps(list(collector.get("declared_schools", [])), ensure_ascii=False),
                    json.dumps(list(collector.get("preferred_galleries", [])), ensure_ascii=False),
                    int(collector["registration_ts"]),
                ),
            )
            self._conn.commit()

    def get_collector(self, collector_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM collector_profiles WHERE collector_id = ?",
                (collector_id,),
            ).fetchone()
            if row is None:
                return None
            record = dict(row)
            record["declared_schools"] = json.loads(record.pop("declared_schools_json"))
            record["preferred_galleries"] = json.loads(record.pop("preferred_galleries_json"))
            return record

    def insert_bid_events(self, events: list[dict[str, Any]]) -> None:
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO collector_bid_logs (
                    event_id, collector_id, lot_id, school, gallery,
                    event_type, amount_cny, event_ts, won
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    school = excluded.school,
                    gallery = excluded.gallery,
                    event_type = excluded.event_type,
                    amount_cny = excluded.amount_cny,
                    event_ts = excluded.event_ts,
                    won = excluded.won
                """,
                [
                    (
                        str(evt["event_id"]),
                        str(evt["collector_id"]),
                        str(evt["lot_id"]),
                        str(evt["school"]),
                        str(evt["gallery"]),
                        str(evt["event_type"]),
                        float(evt["amount_cny"]),
                        int(evt["event_ts"]),
                        int(evt.get("won", 0)),
                    )
                    for evt in events
                ],
            )
            self._conn.commit()

    def fetch_bid_events(self, collector_id: str, up_to_ts: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if up_to_ts is None:
                rows = self._conn.execute(
                    "SELECT * FROM collector_bid_logs WHERE collector_id = ? ORDER BY event_ts ASC, event_id ASC",
                    (collector_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM collector_bid_logs
                    WHERE collector_id = ? AND event_ts <= ?
                    ORDER BY event_ts ASC, event_id ASC
                    """,
                    (collector_id, int(up_to_ts)),
                ).fetchall()
            return [dict(row) for row in rows]

    def count_future_bid_events(self, collector_id: str, request_ts: int) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM collector_bid_logs WHERE collector_id = ? AND event_ts > ?",
                (collector_id, int(request_ts)),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def replace_calibration_observations(self, samples: list[dict[str, Any]], batch_tag: str = "default") -> None:
        with self._lock:
            self._conn.execute("DELETE FROM calibration_observations WHERE batch_tag = ?", (batch_tag,))
            self._conn.executemany(
                """
                INSERT INTO calibration_observations (raw_score, outcome, weight, batch_tag, school, obs_ts)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        float(item["raw_score"]),
                        int(item["outcome"]),
                        float(item.get("weight", 1.0)),
                        batch_tag,
                        str(item.get("school", item.get("genre", "")) or "").strip(),
                        self._coerce_optional_ts(
                            item.get(
                                "obs_ts",
                                item.get("sample_ts", item.get("calibration_ts", item.get("event_ts"))),
                            )
                        ),
                    )
                    for item in samples
                ],
            )
            self._conn.commit()

    @staticmethod
    def _coerce_optional_ts(value: Any) -> int | None:
        if value is None:
            return None
        return int(value)

    def list_calibration_observations(self, batch_tag: str = "default") -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT obs_id, raw_score, outcome, weight, school, obs_ts
                FROM calibration_observations
                WHERE batch_tag = ?
                ORDER BY raw_score ASC, obs_id ASC
                """,
                (batch_tag,),
            ).fetchall()
            return [dict(row) for row in rows]

    def compute_live_state_digest(self) -> str:
        sessions = [
            {
                "session_id": s["session_id"],
                "version": s["version"],
                "status": s["status"],
                "effective_start_ts": s["effective_start_ts"],
                "effective_end_ts": s["effective_end_ts"],
                "valuation_weight": round(float(s["valuation_weight"]), 6),
            }
            for s in self.list_sessions()
        ]
        lots = [
            {
                "lot_id": item["lot_id"],
                "session_id": item["session_id"],
                "close_ts": item["close_ts"],
                "reserve_price_cny": round(float(item["reserve_price_cny"]), 2),
                "lot_version": item["lot_version"],
            }
            for item in self.list_lots()
        ]
        policy_meta = self.get_policy_meta()
        return canonical_digest(
            {
                "policy_version": policy_meta["policy_version"],
                "policy_digest": policy_meta["policy_digest"],
                "sessions": sessions,
                "lots": lots,
            }
        )

    def write_rerank_cache(
        self,
        cache_key: str,
        collector_id: str,
        request_ts: int,
        state_digest: str,
        payload: dict[str, Any],
    ) -> None:
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO rerank_cache (
                    cache_key, collector_id, request_ts, state_digest, payload_json, created_ts, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'FRESH')
                ON CONFLICT(cache_key) DO UPDATE SET
                    collector_id = excluded.collector_id,
                    request_ts = excluded.request_ts,
                    state_digest = excluded.state_digest,
                    payload_json = excluded.payload_json,
                    created_ts = excluded.created_ts,
                    status = 'FRESH'
                """,
                (
                    cache_key,
                    collector_id,
                    int(request_ts),
                    state_digest,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    now_ts,
                ),
            )
            self._conn.commit()

    def read_rerank_cache(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rerank_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            record = dict(row)
            record["payload"] = json.loads(record.pop("payload_json"))
            return record

    def mark_stale_caches(self) -> int:
        live_digest = self.compute_live_state_digest()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE rerank_cache
                SET status = 'STALE'
                WHERE state_digest != ? AND status = 'FRESH'
                """,
                (live_digest,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def save_proof_receipt(self, receipt: dict[str, Any]) -> None:
        now_ns = int(time.time_ns())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO catalog_proof_receipts (
                    receipt_id, collector_id, request_ts, policy_version, state_digest,
                    quota_conserved, displayed_lot_ids_json, receipt_json, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id) DO UPDATE SET
                    policy_version = excluded.policy_version,
                    state_digest = excluded.state_digest,
                    quota_conserved = excluded.quota_conserved,
                    displayed_lot_ids_json = excluded.displayed_lot_ids_json,
                    receipt_json = excluded.receipt_json,
                    created_ts = excluded.created_ts
                """,
                (
                    str(receipt["receipt_id"]),
                    str(receipt["collector_id"]),
                    int(receipt["request_ts"]),
                    str(receipt["policy_version"]),
                    str(receipt["state_digest"]),
                    1 if receipt.get("quota_conserved", False) else 0,
                    json.dumps(list(receipt.get("displayed_lot_ids", [])), ensure_ascii=False),
                    json.dumps(receipt, ensure_ascii=False, sort_keys=True),
                    now_ns,
                ),
            )
            self._conn.commit()

    def list_proof_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT receipt_json FROM catalog_proof_receipts
                ORDER BY created_ts DESC, rowid DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [json.loads(row["receipt_json"]) for row in rows]

    def load_catalog_bundle(self, bundle: dict[str, Any], policy: dict[str, Any]) -> str:
        self.upsert_policy(policy)
        for session in bundle.get("sessions", []):
            self.upsert_session(session)
        for lot in bundle.get("lots", []):
            self.upsert_lot(lot)
        if "collector" in bundle:
            self.upsert_collector(bundle["collector"])
        for collector in bundle.get("collectors", []):
            self.upsert_collector(collector)
        if bundle.get("bid_history"):
            self.insert_bid_events(bundle["bid_history"])
        if bundle.get("calibration_samples"):
            self.replace_calibration_observations(bundle["calibration_samples"])
        return self.compute_live_state_digest()
