"""The external backend: an engine already serving an OpenAI-compatible API (Strata, or a llama-server
started on the host while the gateway runs in Docker). The gateway checks it and forwards to it."""

import json

import httpx
import pytest

from llm_gateway.backends import BackendError, ExternalBackend, make_backend
from llm_gateway.config import ConfigError, load_config
from llm_gateway.manager import weights

STRATA = {"id": "s", "name": "S", "backend": "external", "engine": "strata",
          "url": "http://host.docker.internal:8080", "model": "qwen4-35b-a3b", "context": 32768}
LLAMA_EXT = {"id": "l", "name": "L", "backend": "external", "engine": "llamacpp",
             "url": "http://host.docker.internal:8793/", "context": 16384}


def cfg_for(tmp_path, profiles):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"profiles": profiles}), encoding="utf-8")
    return load_config(p)


def test_external_profiles_need_url_and_known_engine(tmp_path):
    with pytest.raises(ConfigError, match="url"):
        cfg_for(tmp_path, [{k: v for k, v in STRATA.items() if k != "url"}])
    with pytest.raises(ConfigError, match="engine"):
        cfg_for(tmp_path, [dict(STRATA, engine="vllm")])
    cfg = cfg_for(tmp_path, [STRATA, LLAMA_EXT])   # no llamacpp.server_binary needed
    pub = cfg.profiles[0].public()
    assert pub["backend"] == "external" and pub["engine"] == "strata" and pub["model"] == "qwen4-35b-a3b"
    assert cfg.profiles[1].public()["model"] == "llamacpp"


def test_external_think_flag_per_engine(tmp_path):
    cfg = cfg_for(tmp_path, [STRATA, LLAMA_EXT])
    s = ExternalBackend(cfg.profiles[0], cfg, client=None)
    off = s._body({"messages": [], "think": False}, stream=False)
    assert "think" not in off and off["reasoning_effort"] == "off" and off["model"] == "qwen4-35b-a3b"
    on = s._body({"messages": [], "think": True}, stream=True)
    assert "reasoning_effort" not in on and on["stream"] is True   # Strata's own default (high)
    keep = s._body({"messages": [], "think": False, "reasoning_effort": "low"}, stream=False)
    assert keep["reasoning_effort"] == "low"                       # an explicit request wins
    l = ExternalBackend(cfg.profiles[1], cfg, client=None)
    assert l.url == "http://host.docker.internal:8793"
    assert l._body({"messages": [], "think": False}, stream=False)["chat_template_kwargs"]["enable_thinking"] is False
    assert l._body({"messages": [], "think": False}, stream=False)["chat_template_kwargs"]["reasoning_effort"] == "off"


async def test_external_load_checks_the_engine_and_never_stops_it(tmp_path):
    cfg = cfg_for(tmp_path, [STRATA])
    seen = []

    def handler(req):
        seen.append(req.url.path)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b"}]})
        return httpx.Response(200, json={"models": []})   # Ollama /api/ps: nothing to evict

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        b = make_backend(cfg.profiles[0], cfg, client)
        assert isinstance(b, ExternalBackend)
        await b.load()
        await b.unload()
    assert seen[0] == "/v1/models" and "/api/ps" in seen
    assert not any("stop" in p or "generate" in p for p in seen)


async def test_external_load_explains_a_stopped_or_refusing_engine(tmp_path):
    cfg = cfg_for(tmp_path, [STRATA])

    def down(req):
        raise httpx.ConnectError("refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(down)) as client:
        with pytest.raises(BackendError, match="not running"):
            await ExternalBackend(cfg.profiles[0], cfg, client).load()

    def forbidden(req):
        return httpx.Response(403, json={"error": {"message": "Host is not allowed"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(forbidden)) as client:
        with pytest.raises(BackendError, match="403"):
            await ExternalBackend(cfg.profiles[0], cfg, client).load()


def test_profiles_on_different_engines_never_share_weights(tmp_path):
    cfg = cfg_for(tmp_path, [STRATA, dict(STRATA, id="s2", url="http://host.docker.internal:9000")])
    assert weights(cfg.profiles[0]) != weights(cfg.profiles[1])


def test_group_is_exposed_for_the_engine_menu(tmp_path):
    g = "Qwen4 35B-A3B UD-IQ3_XXS"
    cfg = cfg_for(tmp_path, [dict(STRATA, group=g), dict(LLAMA_EXT, group=g)])
    assert [p.public()["group"] for p in cfg.profiles] == [g, g]
    assert [p.public()["engine"] for p in cfg.profiles] == ["strata", "llamacpp"]


async def test_external_load_refuses_an_engine_serving_another_quant(tmp_path):
    cfg = cfg_for(tmp_path, [dict(STRATA, id="qwen4-iq4", model="qwen4-35b-a3b-ud-iq4_xs")])

    def other(req):
        return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b-ud-iq3_xxs"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(other)) as client:
        with pytest.raises(BackendError, match=r"serving qwen4-35b-a3b-ud-iq3_xxs, not qwen4-35b-a3b-ud-iq4_xs.*start qwen4-iq4"):
            await ExternalBackend(cfg.profiles[0], cfg, client).load()


async def test_external_load_refuses_an_engine_started_with_a_shorter_context(tmp_path):
    cfg = cfg_for(tmp_path, [dict(STRATA, id="qwen4-128k", context=131072), dict(STRATA, id="qwen4-32k")])

    def short(req):
        return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b", "context_length": 32768}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(short)) as client:
        with pytest.raises(BackendError, match=r"32768-token context, not 131072.*start qwen4-128k"):
            await ExternalBackend(cfg.profiles[0], cfg, client).load()
        await ExternalBackend(cfg.profiles[1], cfg, client).load()   # the profile it was started for loads
