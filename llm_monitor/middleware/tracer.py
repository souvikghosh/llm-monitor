"""Tracer — capture LLM calls as spans within traces."""

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from llm_monitor.types import Span, Trace, SpanKind, TokenUsage
from llm_monitor.storage.db import TraceStore

# Context variable to track the current trace
_current_trace: ContextVar[Trace | None] = ContextVar("current_trace", default=None)
_current_span: ContextVar[Span | None] = ContextVar("current_span", default=None)


class Tracer:
    """Captures LLM operations as traces with nested spans.

    Usage:
        tracer = Tracer()
        with tracer.trace("my_rag_pipeline") as t:
            with tracer.span("embed_query", kind=SpanKind.LLM_CALL) as s:
                result = embed(query)
                s.output_text = str(result)
                s.tokens = TokenUsage(input_tokens=10, output_tokens=0)
    """

    def __init__(self, store: TraceStore | None = None):
        self.store = store or TraceStore()

    @contextmanager
    def trace(self, name: str):
        """Start a new trace context."""
        t = Trace(name=name)
        token = _current_trace.set(t)
        try:
            yield t
        finally:
            self.store.save_trace(t)
            _current_trace.reset(token)

    @contextmanager
    def span(self, name: str, kind: SpanKind = SpanKind.LLM_CALL, model: str = ""):
        """Start a new span within the current trace."""
        current_trace = _current_trace.get()
        parent = _current_span.get()

        span = Span(
            trace_id=current_trace.trace_id if current_trace else "",
            parent_span_id=parent.span_id if parent else None,
            kind=kind,
            name=name,
            model=model,
        )

        span_token = _current_span.set(span)
        start_time = time.perf_counter()

        try:
            yield span
            span.status = "ok"
        except Exception as e:
            span.status = "error"
            span.error = str(e)
            raise
        finally:
            elapsed = (time.perf_counter() - start_time) * 1000
            span.latency_ms = round(elapsed, 2)
            span.ended_at = datetime.now(timezone.utc).isoformat()

            if current_trace:
                current_trace.spans.append(span)

            _current_span.reset(span_token)

    def log_llm_call(
        self,
        name: str,
        model: str,
        input_text: str,
        output_text: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        metadata: dict | None = None,
    ) -> Span:
        """Convenience method to log a single LLM call without context manager."""
        current_trace = _current_trace.get()

        span = Span(
            trace_id=current_trace.trace_id if current_trace else str(uuid.uuid4()),
            kind=SpanKind.LLM_CALL,
            name=name,
            model=model,
            input_text=input_text,
            output_text=output_text,
            tokens=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            latency_ms=latency_ms,
            metadata=metadata or {},
            ended_at=datetime.now(timezone.utc).isoformat(),
        )

        if current_trace:
            current_trace.spans.append(span)
        else:
            # Create a standalone trace for this span
            trace = Trace(name=name, spans=[span])
            self.store.save_trace(trace)

        return span
