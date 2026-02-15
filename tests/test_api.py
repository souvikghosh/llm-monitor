"""Tests for the dashboard API."""

import tempfile
import os

import pytest
from httpx import AsyncClient, ASGITransport

from llm_monitor.types import Span, Trace, TokenUsage
from llm_monitor.dashboard.app import app, _store


@pytest.fixture(autouse=True)
def temp_db(monkeypatch):
    """Use a temp database for each test."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    from llm_monitor.storage.db import TraceStore
    store = TraceStore(db_path=path)
    monkeypatch.setattr("llm_monitor.dashboard.app._store", store)
    return store


@pytest.fixture
def sample_trace():
    return Trace(
        name="test_pipeline",
        spans=[
            Span(
                name="llm_call",
                model="claude-sonnet-4-5-20250929",
                input_text="Hello",
                output_text="Hi!",
                tokens=TokenUsage(input_tokens=10, output_tokens=5),
                latency_ms=100.0,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_health():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "version" in data


@pytest.mark.asyncio
async def test_get_stats_empty(temp_db):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_traces"] == 0


@pytest.mark.asyncio
async def test_get_stats_with_data(temp_db, sample_trace):
    temp_db.save_trace(sample_trace)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/stats")
        data = resp.json()
        assert data["total_traces"] == 1
        assert data["total_tokens"] == 15


@pytest.mark.asyncio
async def test_list_traces(temp_db, sample_trace):
    temp_db.save_trace(sample_trace)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/traces")
        data = resp.json()
        assert len(data) == 1
        assert data[0]["name"] == "test_pipeline"


@pytest.mark.asyncio
async def test_get_trace(temp_db, sample_trace):
    temp_db.save_trace(sample_trace)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(f"/api/v1/traces/{sample_trace.trace_id}")
        data = resp.json()
        assert data["trace_id"] == sample_trace.trace_id
        assert len(data["spans"]) == 1


@pytest.mark.asyncio
async def test_get_trace_not_found(temp_db):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/traces/nonexistent")
        data = resp.json()
        assert data["error"] == "Trace not found"


@pytest.mark.asyncio
async def test_search(temp_db):
    temp_db.save_trace(Trace(name="rag_pipeline", spans=[
        Span(name="embed", tokens=TokenUsage(10, 0)),
    ]))
    temp_db.save_trace(Trace(name="chat_bot", spans=[
        Span(name="generate", tokens=TokenUsage(50, 25)),
    ]))

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/search", params={"q": "rag"})
        data = resp.json()
        assert len(data) == 1
        assert data[0]["name"] == "rag_pipeline"


@pytest.mark.asyncio
async def test_dashboard_html():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")
        assert resp.status_code == 200
        assert "llm-monitor Dashboard" in resp.text
