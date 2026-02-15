"""FastAPI dashboard for viewing traces, spans, and statistics."""

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from llm_monitor import __version__
from llm_monitor.storage.db import TraceStore

app = FastAPI(
    title="llm-monitor",
    description="Self-hosted LLM observability dashboard",
    version=__version__,
)

_store = TraceStore()


@app.get("/api/v1/health")
async def health():
    return {"status": "healthy", "version": __version__}


@app.get("/api/v1/stats")
async def get_stats():
    """Get aggregate statistics across all traces."""
    return _store.get_stats()


@app.get("/api/v1/traces")
async def list_traces(limit: int = Query(default=50, le=200), offset: int = Query(default=0)):
    """List recent traces."""
    return _store.list_traces(limit=limit, offset=offset)


@app.get("/api/v1/traces/{trace_id}")
async def get_trace(trace_id: str):
    """Get a trace with all its spans."""
    trace = _store.get_trace(trace_id)
    if not trace:
        return {"error": "Trace not found"}
    return trace


@app.get("/api/v1/search")
async def search(q: str = Query(..., min_length=1), limit: int = Query(default=20)):
    """Search traces by name or content."""
    return _store.search_traces(q, limit=limit)


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Simple HTML dashboard for viewing traces."""
    return """<!DOCTYPE html>
<html>
<head>
    <title>llm-monitor Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f172a; color: #e2e8f0; padding: 24px; }
        h1 { color: #60a5fa; margin-bottom: 24px; }
        .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 32px; }
        .stat { background: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155; }
        .stat-value { font-size: 28px; font-weight: bold; color: #60a5fa; }
        .stat-label { font-size: 13px; color: #94a3b8; margin-top: 4px; }
        table { width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 12px; overflow: hidden; }
        th { background: #334155; padding: 12px 16px; text-align: left; font-size: 13px; color: #94a3b8; }
        td { padding: 12px 16px; border-top: 1px solid #334155; font-size: 14px; }
        tr:hover { background: #334155; cursor: pointer; }
        .ok { color: #4ade80; } .error { color: #f87171; }
        #traces { margin-top: 16px; }
    </style>
</head>
<body>
    <h1>llm-monitor Dashboard</h1>
    <div class="stats" id="stats"></div>
    <h2 style="margin-bottom:12px">Recent Traces</h2>
    <table><thead><tr><th>Name</th><th>Spans</th><th>Tokens</th><th>Latency</th><th>Cost</th><th>Status</th><th>Time</th></tr></thead><tbody id="traces"></tbody></table>
    <script>
        async function load() {
            const stats = await (await fetch('/api/v1/stats')).json();
            document.getElementById('stats').innerHTML = `
                <div class="stat"><div class="stat-value">${stats.total_traces}</div><div class="stat-label">Total Traces</div></div>
                <div class="stat"><div class="stat-value">${stats.total_tokens.toLocaleString()}</div><div class="stat-label">Total Tokens</div></div>
                <div class="stat"><div class="stat-value">$${stats.total_cost_usd.toFixed(4)}</div><div class="stat-label">Total Cost</div></div>
                <div class="stat"><div class="stat-value">${Math.round(stats.avg_latency_ms)}ms</div><div class="stat-label">Avg Latency</div></div>
                <div class="stat"><div class="stat-value">${stats.error_count}</div><div class="stat-label">Errors</div></div>
            `;
            const traces = await (await fetch('/api/v1/traces?limit=50')).json();
            document.getElementById('traces').innerHTML = traces.map(t => `
                <tr onclick="location.href='/api/v1/traces/${t.trace_id}'">
                    <td>${t.name}</td><td>${t.total_spans}</td><td>${t.total_tokens.toLocaleString()}</td>
                    <td>${Math.round(t.total_latency_ms)}ms</td><td>$${t.total_cost_usd.toFixed(4)}</td>
                    <td class="${t.has_errors ? 'error' : 'ok'}">${t.has_errors ? 'ERROR' : 'OK'}</td>
                    <td>${new Date(t.started_at).toLocaleString()}</td>
                </tr>`).join('');
        }
        load();
    </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("llm_monitor.dashboard.app:app", host="0.0.0.0", port=8003, reload=True)
