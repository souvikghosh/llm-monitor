"""SQLite storage for trace and span data."""

import json
import sqlite3
from pathlib import Path

from llm_monitor.config import settings
from llm_monitor.types import Span, Trace, SpanKind, TokenUsage


class TraceStore:
    """SQLite-backed storage for LLM traces and spans."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or settings.database_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    total_spans INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    total_latency_ms REAL DEFAULT 0,
                    total_cost_usd REAL DEFAULT 0,
                    has_errors INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    model TEXT DEFAULT '',
                    input_text TEXT DEFAULT '',
                    output_text TEXT DEFAULT '',
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0,
                    status TEXT DEFAULT 'ok',
                    error TEXT,
                    metadata TEXT DEFAULT '{}',
                    started_at TEXT NOT NULL,
                    ended_at TEXT DEFAULT '',
                    FOREIGN KEY (trace_id) REFERENCES traces(trace_id)
                );

                CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
                CREATE INDEX IF NOT EXISTS idx_traces_started ON traces(started_at);
            """)

    def save_trace(self, trace: Trace) -> None:
        """Save a complete trace with all its spans."""
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO traces
                   (trace_id, name, started_at, total_spans, total_tokens, total_latency_ms, total_cost_usd, has_errors)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trace.trace_id, trace.name, trace.started_at,
                    len(trace.spans), trace.total_tokens,
                    round(trace.total_latency_ms, 2),
                    round(trace.total_cost, 6),
                    1 if trace.has_errors else 0,
                ),
            )
            for span in trace.spans:
                conn.execute(
                    """INSERT OR REPLACE INTO spans
                       (span_id, trace_id, parent_span_id, kind, name, model,
                        input_text, output_text, input_tokens, output_tokens,
                        latency_ms, status, error, metadata, started_at, ended_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        span.span_id, trace.trace_id, span.parent_span_id,
                        span.kind.value, span.name, span.model,
                        span.input_text, span.output_text,
                        span.tokens.input_tokens, span.tokens.output_tokens,
                        span.latency_ms, span.status, span.error,
                        json.dumps(span.metadata), span.started_at, span.ended_at,
                    ),
                )

    def get_trace(self, trace_id: str) -> dict | None:
        """Get a trace with all its spans."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if not row:
                return None
            trace = dict(row)
            spans = conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY started_at", (trace_id,)
            ).fetchall()
            trace["spans"] = [dict(s) for s in spans]
            return trace

    def list_traces(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """List recent traces (summary, without spans)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM traces ORDER BY started_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stats(self) -> dict:
        """Get aggregate statistics across all traces."""
        with self._connect() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) as total_traces,
                    COALESCE(SUM(total_spans), 0) as total_spans,
                    COALESCE(SUM(total_tokens), 0) as total_tokens,
                    COALESCE(SUM(total_cost_usd), 0) as total_cost_usd,
                    COALESCE(AVG(total_latency_ms), 0) as avg_latency_ms,
                    COALESCE(SUM(has_errors), 0) as error_count
                FROM traces
            """).fetchone()
            stats = dict(row)

            # Model breakdown
            model_rows = conn.execute("""
                SELECT model, COUNT(*) as calls, SUM(input_tokens + output_tokens) as tokens
                FROM spans WHERE model != '' GROUP BY model ORDER BY calls DESC
            """).fetchall()
            stats["models"] = [dict(r) for r in model_rows]

            return stats

    def search_traces(self, query: str, limit: int = 20) -> list[dict]:
        """Search traces by name or span content."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT DISTINCT t.* FROM traces t
                   LEFT JOIN spans s ON t.trace_id = s.trace_id
                   WHERE t.name LIKE ? OR s.input_text LIKE ? OR s.output_text LIKE ?
                   ORDER BY t.started_at DESC LIMIT ?""",
                (f"%{query}%", f"%{query}%", f"%{query}%", limit),
            ).fetchall()
            return [dict(r) for r in rows]
