"""Core types for LLM trace data."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import uuid


class SpanKind(Enum):
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    RETRIEVAL = "retrieval"
    CHAIN = "chain"
    AGENT = "agent"


@dataclass
class TokenUsage:
    """Token usage for an LLM call."""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def estimated_cost(self, input_price: float = 0.003, output_price: float = 0.015) -> float:
        """Estimate cost in USD based on per-1K-token pricing."""
        return (self.input_tokens * input_price + self.output_tokens * output_price) / 1000


@dataclass
class Span:
    """A single span in a trace — represents one operation (LLM call, tool call, etc.)."""
    span_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str = ""
    parent_span_id: str | None = None
    kind: SpanKind = SpanKind.LLM_CALL
    name: str = ""
    model: str = ""
    input_text: str = ""
    output_text: str = ""
    tokens: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    status: str = "ok"  # ok, error
    error: str | None = None
    metadata: dict = field(default_factory=dict)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ended_at: str = ""

    def to_dict(self) -> dict:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "kind": self.kind.value,
            "name": self.name,
            "model": self.model,
            "input_text": self.input_text,
            "output_text": self.output_text,
            "input_tokens": self.tokens.input_tokens,
            "output_tokens": self.tokens.output_tokens,
            "total_tokens": self.tokens.total_tokens,
            "estimated_cost_usd": round(self.tokens.estimated_cost(), 6),
            "latency_ms": self.latency_ms,
            "status": self.status,
            "error": self.error,
            "metadata": self.metadata,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }


@dataclass
class Trace:
    """A complete trace — a tree of spans representing one end-to-end request."""
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    spans: list[Span] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def total_latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.spans)

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens.total_tokens for s in self.spans)

    @property
    def total_cost(self) -> float:
        return sum(s.tokens.estimated_cost() for s in self.spans)

    @property
    def has_errors(self) -> bool:
        return any(s.status == "error" for s in self.spans)
