"""SQLite persistence: the single source of truth shared by the bot and the dashboard.

Tables
------
messages   per-channel / per-thread conversation memory (scope_id = channel or thread id)
notes      team notes saved/searched by the Notes tool
cache      exact-match response cache (key = sha256 of tier + normalised prompt)
runs       one telemetry row per agent request (route, latency, tokens, cost, status ...)
approvals  pending / decided Post Announcement actions (the human-in-the-loop queue)

Everything runs on one asyncio event loop (bot + dashboard in the same process),
so plain sqlite3 calls are serialised naturally. The approval decision still
uses a conditional UPDATE ("... WHERE status = 'pending_approval'") so it stays
correct even if the dashboard were moved to a separate process.
"""
from __future__ import annotations

import os
import sqlite3
import time
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id    TEXT    NOT NULL,
    role        TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    author      TEXT,
    content     TEXT    NOT NULL,
    created_at  REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_scope ON messages(scope_id, id);

CREATE TABLE IF NOT EXISTS notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id    TEXT,
    author      TEXT,
    content     TEXT    NOT NULL,
    created_at  REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS cache (
    key         TEXT PRIMARY KEY,
    tier        TEXT NOT NULL,
    model       TEXT NOT NULL,
    prompt      TEXT NOT NULL,
    response    TEXT NOT NULL,
    cost_usd    REAL NOT NULL DEFAULT 0,
    hits        INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at         REAL NOT NULL,
    source             TEXT NOT NULL,          -- mention | slash_ask | slash_tldr | benchmark
    guild_id           TEXT,
    channel_id         TEXT,
    user_name          TEXT,
    prompt             TEXT NOT NULL,
    route              TEXT,                   -- simple | strong | cache
    model              TEXT,
    route_reason       TEXT,
    latency_ms         INTEGER,
    prompt_tokens      INTEGER DEFAULT 0,
    completion_tokens  INTEGER DEFAULT 0,
    cost_usd           REAL    DEFAULT 0,
    cost_saved_usd     REAL    DEFAULT 0,      -- on cache hits: what the original call cost
    cache_hit          INTEGER DEFAULT 0,
    tools_used         TEXT,
    status             TEXT NOT NULL,          -- running | completed | pending_approval | rejected | failed
    error              TEXT,
    response_preview   TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

CREATE TABLE IF NOT EXISTS approvals (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               INTEGER REFERENCES runs(id),
    guild_id             TEXT,
    origin_channel_id    TEXT,                 -- where the request was made
    target_channel       TEXT NOT NULL,        -- channel name to post into
    title                TEXT NOT NULL,
    body                 TEXT NOT NULL,
    requested_by         TEXT,
    status               TEXT NOT NULL,        -- pending_approval | approved | posted | rejected | failed
    decided_by           TEXT,
    decided_via          TEXT,                 -- discord | dashboard
    decided_at           REAL,
    prompt_message_id    TEXT,                 -- the Discord message holding the buttons
    prompt_channel_id    TEXT,
    posted_message_id    TEXT,
    error                TEXT,
    created_at           REAL NOT NULL
);
"""


class Database:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ helpers
    def _one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # ------------------------------------------------------------------ memory
    def add_message(self, scope_id: str, role: str, content: str, author: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO messages (scope_id, role, author, content, created_at) VALUES (?,?,?,?,?)",
            (scope_id, role, author, content, time.time()),
        )

    def recent_messages(self, scope_id: str, turns: int) -> list[dict[str, Any]]:
        """Last `turns` user+assistant pairs for this channel/thread, oldest first."""
        rows = self._all(
            "SELECT role, author, content FROM messages WHERE scope_id=? ORDER BY id DESC LIMIT ?",
            (scope_id, turns * 2),
        )
        return list(reversed(rows))

    # ------------------------------------------------------------------ notes
    def save_note(self, guild_id: str | None, author: str, content: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO notes (guild_id, author, content, created_at) VALUES (?,?,?,?)",
            (guild_id, author, content, time.time()),
        )
        return cur.lastrowid

    def search_notes(self, guild_id: str | None, query: str, limit: int = 5) -> list[dict[str, Any]]:
        # Match any keyword (>2 chars) from the query; newest first.
        words = [w for w in query.lower().split() if len(w) > 2] or [query.lower()]
        clause = " OR ".join("LOWER(content) LIKE ?" for _ in words)
        params: list[Any] = [f"%{w}%" for w in words]
        guild_clause = ""
        if guild_id is not None:
            guild_clause = "guild_id IS ? AND "
            params.insert(0, guild_id)
        return self._all(
            f"SELECT id, author, content, created_at FROM notes WHERE {guild_clause}({clause}) "
            f"ORDER BY id DESC LIMIT ?",
            (*params, limit),
        )

    # ------------------------------------------------------------------ cache
    def cache_get(self, key: str, ttl_s: int) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM cache WHERE key=?", (key,))
        if row and time.time() - row["created_at"] > ttl_s:
            self.conn.execute("DELETE FROM cache WHERE key=?", (key,))
            return None
        if row:
            self.conn.execute("UPDATE cache SET hits = hits + 1 WHERE key=?", (key,))
        return row

    def cache_put(self, key: str, tier: str, model: str, prompt: str, response: str, cost: float) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cache (key, tier, model, prompt, response, cost_usd, hits, created_at) "
            "VALUES (?,?,?,?,?,?,0,?)",
            (key, tier, model, prompt, response, cost, time.time()),
        )

    # ------------------------------------------------------------------ runs (telemetry)
    def create_run(self, source: str, prompt: str, guild_id: str | None, channel_id: str | None,
                   user_name: str | None) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (created_at, source, guild_id, channel_id, user_name, prompt, status) "
            "VALUES (?,?,?,?,?,?, 'running')",
            (time.time(), source, guild_id, channel_id, user_name, prompt[:500]),
        )
        return cur.lastrowid

    def update_run(self, run_id: int, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE runs SET {cols} WHERE id=?", (*fields.values(), run_id))

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM runs WHERE id=?", (run_id,))

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))

    def metrics(self) -> dict[str, Any]:
        r = self._one(
            """
            SELECT COUNT(*)                                              AS total_requests,
                   COALESCE(SUM(cache_hit), 0)                           AS cache_hits,
                   COALESCE(SUM(route='simple'), 0)                      AS simple_count,
                   COALESCE(SUM(route='strong'), 0)                      AS strong_count,
                   COALESCE(SUM(route='cache'), 0)                       AS cache_count,
                   AVG(latency_ms)                                       AS avg_latency_ms,
                   AVG(CASE WHEN cache_hit=0 THEN latency_ms END)        AS avg_model_latency_ms,
                   AVG(CASE WHEN cache_hit=1 THEN latency_ms END)        AS avg_cache_latency_ms,
                   COALESCE(SUM(cost_usd), 0)                            AS total_cost_usd,
                   COALESCE(SUM(cost_saved_usd), 0)                      AS cost_saved_usd,
                   COALESCE(SUM(prompt_tokens + completion_tokens), 0)   AS total_tokens,
                   COALESCE(SUM(status='completed'), 0)                  AS completed,
                   COALESCE(SUM(status='pending_approval'), 0)           AS pending_approval,
                   COALESCE(SUM(status='rejected'), 0)                   AS rejected,
                   COALESCE(SUM(status='failed'), 0)                     AS failed
            FROM runs WHERE status != 'running'
            """
        ) or {}
        total = r.get("total_requests") or 0
        completed = r.get("completed") or 0
        r["cache_hit_rate"] = (r["cache_hits"] / total) if total else 0.0
        r["cost_per_completed_task_usd"] = (r["total_cost_usd"] / completed) if completed else 0.0
        for k in ("avg_latency_ms", "avg_model_latency_ms", "avg_cache_latency_ms"):
            r[k] = round(r[k], 1) if r.get(k) is not None else None
        return r

    # ------------------------------------------------------------------ approvals
    def create_approval(self, run_id: int | None, guild_id: str | None, origin_channel_id: str | None,
                        target_channel: str, title: str, body: str, requested_by: str | None) -> int:
        cur = self.conn.execute(
            "INSERT INTO approvals (run_id, guild_id, origin_channel_id, target_channel, title, body, "
            "requested_by, status, created_at) VALUES (?,?,?,?,?,?,?, 'pending_approval', ?)",
            (run_id, guild_id, origin_channel_id, target_channel, title, body, requested_by, time.time()),
        )
        return cur.lastrowid

    def get_approval(self, approval_id: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM approvals WHERE id=?", (approval_id,))

    def list_approvals(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if status:
            return self._all(
                "SELECT * FROM approvals WHERE status=? ORDER BY id DESC LIMIT ?", (status, limit)
            )
        return self._all("SELECT * FROM approvals ORDER BY id DESC LIMIT ?", (limit,))

    def claim_approval(self, approval_id: int, new_status: str, actor: str, via: str) -> bool:
        """Atomically move pending_approval -> approved/rejected.

        Returns True only for the ONE caller that wins. Any later or concurrent
        caller (other button, dashboard, double click) gets False. This single
        conditional UPDATE is what makes approvals idempotent.
        """
        cur = self.conn.execute(
            "UPDATE approvals SET status=?, decided_by=?, decided_via=?, decided_at=? "
            "WHERE id=? AND status='pending_approval'",
            (new_status, actor, via, time.time(), approval_id),
        )
        return cur.rowcount == 1

    def update_approval(self, approval_id: int, **fields: Any) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE approvals SET {cols} WHERE id=?", (*fields.values(), approval_id))
