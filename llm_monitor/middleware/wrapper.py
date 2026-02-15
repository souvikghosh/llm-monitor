"""Drop-in wrapper for Anthropic SDK to auto-capture traces."""

import time
from typing import Any

from llm_monitor.types import TokenUsage, SpanKind
from llm_monitor.middleware.tracer import Tracer


class MonitoredClient:
    """Wrapper around an Anthropic client that auto-logs all LLM calls.

    Usage:
        import anthropic
        from llm_monitor.middleware.wrapper import MonitoredClient

        client = anthropic.Anthropic()
        monitored = MonitoredClient(client)

        # Use exactly like the regular client — traces are captured automatically
        response = monitored.messages_create(
            model="claude-sonnet-4-5-20250929",
            messages=[{"role": "user", "content": "Hello"}],
        )
    """

    def __init__(self, client: Any, tracer: Tracer | None = None):
        self.client = client
        self.tracer = tracer or Tracer()

    def messages_create(self, **kwargs) -> Any:
        """Wrapper for client.messages.create() with automatic tracing."""
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])

        # Extract input text from messages
        input_text = ""
        if messages:
            last_msg = messages[-1]
            if isinstance(last_msg.get("content"), str):
                input_text = last_msg["content"]

        start = time.perf_counter()
        try:
            response = self.client.messages.create(**kwargs)
            latency_ms = (time.perf_counter() - start) * 1000

            # Extract output text and token usage
            output_text = ""
            if response.content:
                output_text = response.content[0].text

            input_tokens = getattr(response.usage, "input_tokens", 0)
            output_tokens = getattr(response.usage, "output_tokens", 0)

            self.tracer.log_llm_call(
                name="messages.create",
                model=model,
                input_text=input_text[:2000],
                output_text=output_text[:2000],
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=round(latency_ms, 2),
                metadata={"max_tokens": kwargs.get("max_tokens")},
            )

            return response

        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            self.tracer.log_llm_call(
                name="messages.create",
                model=model,
                input_text=input_text[:2000],
                output_text="",
                latency_ms=round(latency_ms, 2),
                metadata={"error": str(e)},
            )
            raise
