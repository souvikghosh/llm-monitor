"""Demo showing how to use llm-monitor to trace LLM operations.

This demo works without an API key — it simulates LLM calls to show
how tracing, spans, and the dashboard work together.
"""

from llm_monitor.types import SpanKind, TokenUsage
from llm_monitor.middleware.tracer import Tracer


def main():
    tracer = Tracer()

    # Simulate a RAG pipeline trace
    with tracer.trace("rag_pipeline") as t:
        # Step 1: Embed the query
        with tracer.span("embed_query", kind=SpanKind.LLM_CALL, model="voyage-3") as s:
            s.input_text = "What is retrieval augmented generation?"
            s.output_text = "[0.12, -0.34, 0.56, ...]"
            s.tokens = TokenUsage(input_tokens=12, output_tokens=0)

        # Step 2: Retrieve documents
        with tracer.span("vector_search", kind=SpanKind.RETRIEVAL) as s:
            s.input_text = "query_embedding"
            s.output_text = "Found 3 relevant documents"
            s.metadata = {"top_k": 3, "score_threshold": 0.7}

        # Step 3: Generate answer
        with tracer.span("generate_answer", kind=SpanKind.LLM_CALL, model="claude-sonnet-4-5-20250929") as s:
            s.input_text = "Context: ... Question: What is RAG?"
            s.output_text = "RAG is a technique that combines retrieval with generation..."
            s.tokens = TokenUsage(input_tokens=500, output_tokens=150)

    print(f"Trace saved: {t.trace_id}")
    print(f"  Total spans: {len(t.spans)}")
    print(f"  Total tokens: {t.total_tokens}")
    print(f"  Estimated cost: ${t.total_cost:.6f}")

    # Simulate a chat completion trace
    with tracer.trace("chat_completion") as t:
        with tracer.span("messages.create", kind=SpanKind.LLM_CALL, model="claude-sonnet-4-5-20250929") as s:
            s.input_text = "Explain quantum computing in simple terms"
            s.output_text = "Quantum computing uses quantum bits (qubits)..."
            s.tokens = TokenUsage(input_tokens=15, output_tokens=200)

    print(f"\nTrace saved: {t.trace_id}")
    print(f"  Total tokens: {t.total_tokens}")

    # Check stats
    stats = tracer.store.get_stats()
    print(f"\n--- Stats ---")
    print(f"Total traces: {stats['total_traces']}")
    print(f"Total tokens: {stats['total_tokens']}")
    print(f"Total cost: ${stats['total_cost_usd']:.6f}")
    print(f"\nRun the dashboard: uvicorn llm_monitor.dashboard.app:app --port 8003")


if __name__ == "__main__":
    main()
