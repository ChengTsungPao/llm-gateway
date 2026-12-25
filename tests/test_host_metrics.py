"""Tests for scripts/host_metrics.py and server._host_system_info fallback."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

from llm_gateway.server import _host_system_info

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "host_metrics.py"
_SPEC = importlib.util.spec_from_file_location("host_metrics", _SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["host_metrics"] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_host_metrics_sampler_returns_valid_fields():
    sampler = _MOD.HostMetricsSampler()
    data = sampler.sample()
    assert 0.0 <= data["cpu_percent"] <= 100.0
    assert data["cpu_count"] >= 1
    assert data["memory_total_mb"] > 0
    assert 0 <= data["memory_used_mb"] <= data["memory_total_mb"]
    assert data["source"] == "host"


@pytest.mark.anyio
async def test_host_system_info_uses_remote_and_falls_back():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, json={
                "cpu_percent": 12.5,
                "cpu_count": 12,
                "memory_used_mb": 29000,
                "memory_total_mb": 32768,
                "source": "host",
            })
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        ok = await _host_system_info(client, "http://host.local/metrics")
        assert ok["memory_total_mb"] == 32768
        assert ok["memory_used_mb"] == 29000
        assert ok["cpu_percent"] == 12.5
        assert ok["source"] == "host"

        kept = await _host_system_info(client, "http://host.local/broken", last=ok)
        assert kept == ok

        fb = await _host_system_info(client, "http://host.local/broken")
        assert fb["memory_total_mb"] > 0
        assert "source" not in fb
