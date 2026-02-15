"""Tests for core types."""

from llm_monitor.types import Span, Trace, TokenUsage, SpanKind


class TestTokenUsage:
    def test_total_tokens(self):
        usage = TokenUsage(input_tokens=100, output_tokens=50)
        assert usage.total_tokens == 150

    def test_zero_tokens(self):
        usage = TokenUsage()
        assert usage.total_tokens == 0

    def test_estimated_cost_default_pricing(self):
        usage = TokenUsage(input_tokens=1000, output_tokens=1000)
        # (1000 * 0.003 + 1000 * 0.015) / 1000 = 0.018
        assert abs(usage.estimated_cost() - 0.018) < 1e-9

    def test_estimated_cost_custom_pricing(self):
        usage = TokenUsage(input_tokens=500, output_tokens=200)
        cost = usage.estimated_cost(input_price=0.01, output_price=0.03)
        expected = (500 * 0.01 + 200 * 0.03) / 1000
        assert abs(cost - expected) < 1e-9


class TestSpan:
    def test_defaults(self):
        span = Span()
        assert span.kind == SpanKind.LLM_CALL
        assert span.status == "ok"
        assert span.error is None
        assert span.tokens.total_tokens == 0

    def test_to_dict(self):
        span = Span(
            span_id="s1",
            trace_id="t1",
            name="test_call",
            model="claude-sonnet-4-5-20250929",
            tokens=TokenUsage(input_tokens=10, output_tokens=20),
            latency_ms=150.0,
        )
        d = span.to_dict()
        assert d["span_id"] == "s1"
        assert d["trace_id"] == "t1"
        assert d["total_tokens"] == 30
        assert d["kind"] == "llm_call"
        assert d["latency_ms"] == 150.0

    def test_error_span(self):
        span = Span(status="error", error="Something failed")
        d = span.to_dict()
        assert d["status"] == "error"
        assert d["error"] == "Something failed"


class TestTrace:
    def test_empty_trace(self):
        trace = Trace(name="test")
        assert trace.total_latency_ms == 0
        assert trace.total_tokens == 0
        assert trace.total_cost == 0
        assert trace.has_errors is False

    def test_aggregate_properties(self):
        trace = Trace(
            name="pipeline",
            spans=[
                Span(tokens=TokenUsage(input_tokens=100, output_tokens=50), latency_ms=200),
                Span(tokens=TokenUsage(input_tokens=200, output_tokens=100), latency_ms=300),
            ],
        )
        assert trace.total_latency_ms == 500
        assert trace.total_tokens == 450
        assert trace.total_cost > 0

    def test_has_errors(self):
        trace = Trace(
            name="failing",
            spans=[
                Span(status="ok"),
                Span(status="error", error="timeout"),
            ],
        )
        assert trace.has_errors is True
