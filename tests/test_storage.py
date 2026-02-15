"""Tests for SQLite trace storage."""

import tempfile
import os

from llm_monitor.types import Span, Trace, SpanKind, TokenUsage
from llm_monitor.storage.db import TraceStore


def make_store() -> TraceStore:
    """Create a TraceStore with a temp database."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return TraceStore(db_path=path)


def make_trace(name: str = "test_trace", num_spans: int = 2, has_error: bool = False) -> Trace:
    """Create a sample trace for testing."""
    spans = []
    for i in range(num_spans):
        span = Span(
            name=f"span_{i}",
            model="claude-sonnet-4-5-20250929",
            input_text=f"input {i}",
            output_text=f"output {i}",
            tokens=TokenUsage(input_tokens=100 * (i + 1), output_tokens=50 * (i + 1)),
            latency_ms=100.0 * (i + 1),
        )
        if has_error and i == num_spans - 1:
            span.status = "error"
            span.error = "test error"
        spans.append(span)
    return Trace(name=name, spans=spans)


class TestTraceStore:
    def test_save_and_get_trace(self):
        store = make_store()
        trace = make_trace()
        store.save_trace(trace)

        result = store.get_trace(trace.trace_id)
        assert result is not None
        assert result["trace_id"] == trace.trace_id
        assert result["name"] == "test_trace"
        assert len(result["spans"]) == 2

    def test_get_nonexistent_trace(self):
        store = make_store()
        assert store.get_trace("nonexistent") is None

    def test_list_traces(self):
        store = make_store()
        for i in range(5):
            store.save_trace(make_trace(name=f"trace_{i}"))

        results = store.list_traces(limit=3)
        assert len(results) == 3

        all_results = store.list_traces(limit=10)
        assert len(all_results) == 5

    def test_list_traces_offset(self):
        store = make_store()
        for i in range(5):
            store.save_trace(make_trace(name=f"trace_{i}"))

        results = store.list_traces(limit=2, offset=3)
        assert len(results) == 2

    def test_get_stats_empty(self):
        store = make_store()
        stats = store.get_stats()
        assert stats["total_traces"] == 0
        assert stats["total_tokens"] == 0
        assert stats["total_cost_usd"] == 0

    def test_get_stats_with_data(self):
        store = make_store()
        store.save_trace(make_trace("trace_1", num_spans=2))
        store.save_trace(make_trace("trace_2", num_spans=1, has_error=True))

        stats = store.get_stats()
        assert stats["total_traces"] == 2
        assert stats["total_tokens"] > 0
        assert stats["error_count"] == 1
        assert "models" in stats

    def test_search_traces(self):
        store = make_store()
        store.save_trace(make_trace("rag_pipeline"))
        store.save_trace(make_trace("chat_completion"))
        store.save_trace(make_trace("rag_evaluation"))

        results = store.search_traces("rag")
        assert len(results) == 2

    def test_search_no_results(self):
        store = make_store()
        store.save_trace(make_trace("hello"))
        results = store.search_traces("nonexistent_query")
        assert len(results) == 0

    def test_trace_stores_error_flag(self):
        store = make_store()
        trace = make_trace("error_trace", has_error=True)
        store.save_trace(trace)

        result = store.get_trace(trace.trace_id)
        assert result["has_errors"] == 1
