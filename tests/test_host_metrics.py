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


def test_engine_controller_rejects_unknown_profile(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"profiles":[{"id":"ext-1","name":"E","backend":"external","engine":"strata","url":"http://127.0.0.1:8080","context":4096}]}',
        encoding="utf-8",
    )
    ctl = _MOD.EngineController(tmp_path)
    code, res = ctl.start("not-a-profile; rm -rf /")
    assert code == 400
    assert "unknown" in res["error"]


@pytest.mark.anyio
async def test_strata_wake_and_release_free_gpu(monkeypatch, tmp_path):
    from llm_gateway.backends import ExternalBackend, free_gpu
    from llm_gateway.config import Config, EngineConfig, Profile

    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen4", "context_length": 262144}]})
        if request.url.path == "/props":
            return httpx.Response(200, json={"is_sleeping": True})
        if request.url.path in ("/v1/load", "/v1/unload", "/engines/stop"):
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    monkeypatch.setenv("HOST_AGENT_URL", "http://agent.local:8791")
    monkeypatch.setenv("HOST_AGENT_TOKEN", "secret-tok")

    prof = Profile(id="qwen4-strata", name="Q", backend="external", engine="strata",
                   model="qwen4", url="http://strata.local:8080", context=262144)
    cfg = Config(host="127.0.0.1", port=8790, api_key="", ollama_url="http://ollama.local:11434",
                 ollama_pinned=(), llamacpp_binary="", llamacpp_port=8799, llamacpp_startup_timeout_s=10,
                 log_dir=tmp_path, profiles=(prof,),
                 engines={"strata": EngineConfig(port=8080, native_unload=True),
                          "llamacpp": EngineConfig(port=8793, process="llama-server")})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = ExternalBackend(prof, cfg, client)
        await backend.load()
        assert ("POST", "http://strata.local:8080/v1/load") in calls

        calls.clear()
        await free_gpu(client, cfg)
        assert ("POST", "http://strata.local:8080/v1/unload?wait=30") in calls
        assert ("POST", "http://agent.local:8791/engines/stop?non_native_only=1") in calls
