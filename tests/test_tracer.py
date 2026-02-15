"""Tests for the tracer middleware."""

import tempfile
import os

from llm_monitor.types import SpanKind, TokenUsage
from llm_monitor.storage.db import TraceStore
from llm_monitor.middleware.tracer import Tracer


def make_tracer() -> Tracer:
    """Create a Tracer with a temp database."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    store = TraceStore(db_path=path)
    return Tracer(store=store)


class TestTracer:
    def test_trace_context_saves(self):
        tracer = make_tracer()
        with tracer.trace("test_pipeline") as t:
            with tracer.span("step_1") as s:
                s.tokens = TokenUsage(input_tokens=10, output_tokens=5)

        # Trace should have been saved
        result = tracer.store.get_trace(t.trace_id)
        assert result is not None
        assert result["name"] == "test_pipeline"
        assert len(result["spans"]) == 1

    def test_nested_spans(self):
        tracer = make_tracer()
        with tracer.trace("nested") as t:
            with tracer.span("parent", kind=SpanKind.CHAIN) as parent:
                with tracer.span("child", kind=SpanKind.LLM_CALL) as child:
                    child.tokens = TokenUsage(input_tokens=50, output_tokens=25)

        assert len(t.spans) == 2
        # Child exits first so it's appended first, then parent
        child_span = [s for s in t.spans if s.name == "child"][0]
        parent_span = [s for s in t.spans if s.name == "parent"][0]
        assert child_span.parent_span_id == parent_span.span_id

    def test_span_captures_latency(self):
        tracer = make_tracer()
        with tracer.trace("latency_test") as t:
            with tracer.span("slow_op") as s:
                # Simulate some work
                total = sum(range(10000))

        assert t.spans[0].latency_ms > 0
        assert t.spans[0].ended_at != ""

    def test_span_captures_errors(self):
        tracer = make_tracer()
        with tracer.trace("error_test") as t:
            try:
                with tracer.span("failing_call") as s:
                    raise ValueError("test error")
            except ValueError:
                pass

        assert t.spans[0].status == "error"
        assert t.spans[0].error == "test error"

    def test_log_llm_call_within_trace(self):
        tracer = make_tracer()
        with tracer.trace("log_test") as t:
            tracer.log_llm_call(
                name="completion",
                model="claude-sonnet-4-5-20250929",
                input_text="Hello",
                output_text="Hi there!",
                input_tokens=5,
                output_tokens=10,
                latency_ms=120.5,
            )

        assert len(t.spans) == 1
        assert t.spans[0].name == "completion"
        assert t.spans[0].tokens.total_tokens == 15

    def test_log_llm_call_standalone(self):
        tracer = make_tracer()
        span = tracer.log_llm_call(
            name="standalone",
            model="claude-sonnet-4-5-20250929",
            input_text="test",
            output_text="response",
            input_tokens=10,
            output_tokens=20,
        )

        assert span.name == "standalone"
        # Should have created a standalone trace in the store
        stats = tracer.store.get_stats()
        assert stats["total_traces"] == 1

    def test_multiple_spans_in_trace(self):
        tracer = make_tracer()
        with tracer.trace("multi_span") as t:
            with tracer.span("embed", kind=SpanKind.LLM_CALL, model="voyage-3") as s1:
                s1.tokens = TokenUsage(input_tokens=100, output_tokens=0)
            with tracer.span("retrieve", kind=SpanKind.RETRIEVAL) as s2:
                s2.output_text = "retrieved docs"
            with tracer.span("generate", kind=SpanKind.LLM_CALL, model="claude-sonnet-4-5-20250929") as s3:
                s3.tokens = TokenUsage(input_tokens=500, output_tokens=200)

        assert len(t.spans) == 3
        assert t.total_tokens == 800
