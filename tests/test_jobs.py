"""The async job queue (jobs.py): priorities, idle-only scavenging, timing, retries, dead letters, persistence."""

import asyncio
import json
import time

import pytest

from llm_gateway.backends import BackendError
from llm_gateway.config import load_config
from llm_gateway.jobs import JobConflict, JobNotFound, JobQueue, classify
from llm_gateway.manager import ModelBusy

OK = {"choices": [{"message": {"content": "done"}}]}


def make(tmp_path, runner, idle=lambda: True, **kw):
    kw.setdefault("poll_s", 0.01)
    kw.setdefault("backoff_base_s", 0.02)
    return JobQueue(tmp_path / "jobs.db", runner, idle, **kw)


async def until(cond, timeout=3.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, "condition not reached in time"
        await asyncio.sleep(0.01)


async def finished(q, job_id, statuses=("succeeded", "failed", "suspended")):
    await until(lambda: q.get(job_id)["status"] in statuses)
    return q.get(job_id)


async def test_job_goes_queued_running_succeeded_and_keeps_its_result(tmp_path):
    gpu = asyncio.Event()
    seen = []

    async def runner(job, mark_running):
        await gpu.wait()                  # waiting for the GPU or a model load: still "queued", no timeout
        mark_running()
        seen.append(job["source"])
        return OK

    q = make(tmp_path, runner)
    q.start()
    j = q.submit({"messages": []}, model="m", priority="high")
    assert j["status"] == "queued" and j["job_id"] == j["id"]
    await asyncio.sleep(0.1)
    assert q.get(j["id"])["status"] == "queued"            # started, but has not been given the GPU yet
    gpu.set()
    done = await finished(q, j["id"])
    assert done["status"] == "succeeded" and done["result"] == OK and seen == ["chat"]
    assert q.stats()["today_requests"] == 1 and q.stats()["today_success"] == 1
    await q.close()


async def test_one_job_at_a_time_in_priority_order(tmp_path):
    order, gate = [], asyncio.Event()

    async def runner(job, mark_running):
        mark_running()
        order.append(job["body"]["n"])
        if job["body"]["n"] == "first":
            await gate.wait()
        return OK

    q = make(tmp_path, runner)
    q.start()
    first = q.submit({"n": "first"}, model="m", priority="normal")
    await until(lambda: q.get(first["id"])["status"] == "running")
    ids = [q.submit({"n": n}, model="m", priority=p)["id"]
           for n, p in (("idle", "idle_only"), ("normal", "normal"), ("high", "high"))]
    assert q.stats()["queue"] == {"high": 1, "normal": 1, "idle_only": 1} and q.stats()["running"]["id"] == first["id"]
    s = q.stats()                                                   # the waiting list is in the order they run
    assert [w["id"] for w in s["waiting"]] == ids[::-1] and [w["priority"] for w in s["waiting"]] == ["high", "normal", "idle_only"]
    assert time.localtime(s["since"])[3:6] == (0, 0, 0) and time.strftime("%Y-%m-%d", time.localtime(s["since"])) == s["date"]
    gate.set()
    for i in ids:
        await finished(q, i)
    assert order == ["first", "high", "normal", "idle"]
    await q.close()


async def test_idle_only_runs_only_when_the_gpu_is_idle(tmp_path):
    idle = {"v": False}

    async def runner(job, mark_running):
        mark_running()
        return OK

    q = make(tmp_path, runner, idle=lambda: idle["v"])
    q.start()
    j = q.submit({}, model="m", priority="idle_only")
    await asyncio.sleep(0.15)
    assert q.get(j["id"])["status"] == "queued"
    idle["v"] = True
    assert (await finished(q, j["id"]))["status"] == "succeeded"
    await q.close()


async def test_idle_only_gives_way_even_to_a_normal_job_that_is_waiting_out_a_backoff(tmp_path):
    ran = []

    async def runner(job, mark_running):
        mark_running()
        ran.append(job["priority"])
        if job["priority"] == "normal" and ran.count("normal") == 1:
            raise BackendError("llama-server error 503: busy")      # retryable: backs off
        return OK

    q = make(tmp_path, runner, backoff_base_s=0.3)
    q.start()
    n = q.submit({}, model="m", priority="normal")
    await until(lambda: q.get(n["id"])["attempts"] == 1)
    i = q.submit({}, model="m", priority="idle_only")
    await asyncio.sleep(0.1)
    assert q.get(i["id"])["status"] == "queued"             # the normal job is only waiting, but it is ahead
    await finished(q, n["id"])
    await finished(q, i["id"])
    assert ran == ["normal", "normal", "idle_only"]
    await q.close()


async def test_retryable_errors_back_off_then_suspend_and_resume_runs_again(tmp_path):
    calls = {"n": 0, "fail": True}

    async def runner(job, mark_running):
        mark_running()
        calls["n"] += 1
        if calls["fail"]:
            raise asyncio.TimeoutError
        return OK

    q = make(tmp_path, runner, max_attempts=3)
    q.start()
    j = q.submit({}, model="m")
    dead = await finished(q, j["id"])
    assert dead["status"] == "suspended" and dead["attempts"] == 3 and calls["n"] == 3
    assert dead["error_kind"] == "timeout"
    s = q.stats()
    assert s["suspended"] == 1 and s["today_failed"] == 1 and s["today_success"] == 0
    calls["fail"] = False
    assert q.resume(j["id"])["status"] == "queued"
    assert (await finished(q, j["id"]))["status"] == "succeeded"
    s = q.stats()                     # the same request, recovered: its failure is now counted as a success
    assert s["suspended"] == 0 and (s["today_requests"], s["today_success"], s["today_failed"]) == (1, 1, 0)
    assert q.get(j["id"])["dead_count"] == 1
    events = [e["event"] for e in q.events(j["id"])]
    assert events == ["recovered", "resumed", "dead_letter"]     # newest first; kept as the record
    await q.close()


async def test_a_dead_letter_recovered_on_a_later_day_moves_on_the_day_it_failed(tmp_path):
    fail = {"on": True}

    async def runner(job, mark_running):
        mark_running()
        if fail["on"]:
            raise asyncio.TimeoutError
        return OK

    q = make(tmp_path, runner, max_attempts=1)
    q.start()
    j = q.submit({}, model="m")
    await finished(q, j["id"])
    with q._lock:                     # pretend it was submitted and failed yesterday
        q._db.execute("UPDATE jobs SET dead_day='2000-01-01' WHERE id=?", (j["id"],))
        q._db.execute("UPDATE daily SET day='2000-01-01'")
    fail["on"] = False
    q.resume(j["id"])
    assert (await finished(q, j["id"]))["status"] == "succeeded"
    with q._lock:
        old = q._db.execute("SELECT requests, success, failed FROM daily WHERE day='2000-01-01'").fetchone()
    assert tuple(old) == (1, 1, 0)                                     # yesterday: failure became a success
    s = q.stats()
    assert (s["today_requests"], s["today_success"], s["today_failed"]) == (0, 0, 0)   # today untouched
    await q.close()


def test_an_existing_jobs_db_gains_the_new_columns(tmp_path):
    import sqlite3
    db = sqlite3.connect(tmp_path / "jobs.db")       # the schema of the first release, with one job in it
    db.executescript("""CREATE TABLE jobs (id TEXT PRIMARY KEY, dedup_key TEXT UNIQUE, priority TEXT NOT NULL,
        model TEXT NOT NULL, body TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL, timeout_s REAL NOT NULL, next_run_at REAL NOT NULL, error TEXT,
        error_kind TEXT, result TEXT, created REAL NOT NULL, started REAL, finished REAL);
        INSERT INTO jobs VALUES ('old', 'k', 'normal', 'm', '{}', 'suspended', 5, 5, 60, 0, 'e', 'timeout',
                                 NULL, 0, NULL, 0);""")
    db.close()
    q = make(tmp_path, lambda job, mark: None)
    assert q.get("old")["dead_count"] == 0 and q.events() == []


async def test_fatal_errors_fail_at_once_without_retrying(tmp_path):
    calls = []

    async def runner(job, mark_running):
        mark_running()
        calls.append(1)
        raise BackendError("Ollama error 400: bad request")

    q = make(tmp_path, runner)
    q.start()
    j = q.submit({}, model="m")
    done = await finished(q, j["id"])
    assert done["status"] == "failed" and done["attempts"] == 1 and len(calls) == 1
    assert done["error_kind"] == "http_400"
    await q.close()


def test_which_errors_are_worth_retrying():
    assert classify(asyncio.TimeoutError()) == (True, "timeout")
    assert classify(BackendError("Ollama error 429: slow down")) == (True, "http_429")
    assert classify(BackendError("llama-server error 503: x")) == (True, "http_503")
    assert classify(BackendError("llama-server error 401: no")) == (False, "http_401")
    assert classify(BackendError("Ollama failed to load qwen: out of memory"))[0] is True
    assert classify(ModelBusy("m", "queue_timeout"))[0] is True
    assert classify(KeyError("unknown"))[0] is False


async def test_same_dedup_key_is_the_same_job_and_a_discarded_one_stays_dropped(tmp_path):
    async def runner(job, mark_running):
        raise BackendError("Ollama error 400: bad")

    q = make(tmp_path, runner)
    a = q.submit({}, model="m", dedup_key="L1:s1:0_10")
    b = q.submit({}, model="m", dedup_key="L1:s1:0_10")
    assert a["id"] == b["id"] and q.stats()["today_requests"] == 1
    q.start()
    await finished(q, a["id"])                                  # fatal: failed
    again = q.submit({}, model="m", dedup_key="L1:s1:0_10")     # the caller asks again: runs again
    assert again["id"] == a["id"] and again["status"] == "queued" and again["attempts"] == 0
    await finished(q, a["id"])
    assert q.discard(a["id"])["status"] == "discarded"
    assert q.submit({}, model="m", dedup_key="L1:s1:0_10")["status"] == "discarded"   # the user dropped it
    await q.close()


async def test_resume_and_discard_only_where_they_make_sense(tmp_path):
    gate = asyncio.Event()

    async def runner(job, mark_running):
        mark_running()
        await gate.wait()
        return OK

    q = make(tmp_path, runner)
    q.start()
    j = q.submit({}, model="m")
    with pytest.raises(JobConflict):
        q.resume(j["id"])                                       # not suspended
    await until(lambda: q.get(j["id"])["status"] == "running")
    with pytest.raises(JobConflict):
        q.discard(j["id"])                                      # running
    with pytest.raises(JobNotFound):
        q.get("nope")
    gate.set()
    await finished(q, j["id"])
    await q.close()


async def test_state_survives_a_restart_and_an_interrupted_job_is_queued_again(tmp_path):
    async def stuck(job, mark_running):
        mark_running()
        await asyncio.sleep(60)

    q = make(tmp_path, stuck, max_attempts=1)
    q.start()
    running = q.submit({"x": 1}, model="m", dedup_key="k-running")
    await until(lambda: q.get(running["id"])["status"] == "running")
    await q.close()                                             # the gateway stops mid-job

    async def fail(job, mark_running):
        mark_running()
        raise asyncio.TimeoutError

    q2 = make(tmp_path, fail, max_attempts=1)
    assert q2.get(running["id"])["status"] == "queued"          # it did not finish: run it again
    q2.start()
    dead = await finished(q2, running["id"])
    assert dead["status"] == "suspended"
    await q2.close()

    q3 = make(tmp_path, fail)                                   # restart: the dead letter and today's numbers stay
    assert q3.get(running["id"])["status"] == "suspended"
    assert q3.stats()["suspended"] == 1 and q3.stats()["today_requests"] == 1 and q3.stats()["today_failed"] == 1
    assert [j["id"] for j in q3.list(["suspended"])] == [running["id"]]
    assert [j["id"] for j in q3.list(key_prefix="k-")] == [running["id"]]
    assert q3.list(key_prefix="other") == []
    await q3.close()


async def test_jobs_are_never_lost_when_the_runner_is_cancelled(tmp_path):
    async def slow(job, mark_running):
        mark_running()
        await asyncio.sleep(60)

    q = make(tmp_path, slow)
    q.start()
    j = q.submit({}, model="m")
    await until(lambda: q.get(j["id"])["status"] == "running")
    await q.close()
    assert make(tmp_path, slow).get(j["id"])["status"] == "queued"


# ── the HTTP routes (the worker is not started: no GPU, no Ollama) ────────


def app_client(tmp_path):
    from fastapi.testclient import TestClient
    from llm_gateway.server import create_app

    cfg = {"llamacpp": {"server_binary": "llama-server"}, "profiles": [
        {"id": "a", "name": "A", "backend": "ollama", "model": "a:1b", "context": 4096}]}
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return TestClient(create_app(load_config(tmp_path / "config.json")))


def test_http_submit_poll_list_stats_resume_discard(tmp_path):
    c = app_client(tmp_path)
    r = c.post("/v1/async/chat/completions", json={
        "model": "a", "messages": [{"role": "user", "content": "hi"}], "priority": "idle_only",
        "dedup_key": "L1:s:0_5", "stream": True})
    assert r.status_code == 202
    job = r.json()
    assert job["status"] == "queued" and job["priority"] == "idle_only" and job["dedup_key"] == "L1:s:0_5"
    assert c.post("/v1/async/chat/completions", json={"model": "a", "messages": [], "dedup_key": "L1:s:0_5"}
                  ).json()["id"] == job["id"]                    # idempotent
    assert c.get(f"/v1/jobs/{job['id']}").json()["status"] == "queued"
    assert [j["id"] for j in c.get("/v1/jobs", params={"key_prefix": "L1:s:"}).json()["jobs"]] == [job["id"]]
    s = c.get("/v1/jobs/stats").json()
    assert s["today_requests"] == 1 and s["queue"]["idle_only"] == 1 and s["suspended"] == 0
    assert "jobs" in c.get("/api/status").json()
    assert c.post(f"/v1/jobs/{job['id']}/resume").status_code == 409     # only for suspended or failed
    assert c.delete(f"/v1/jobs/{job['id']}").json()["status"] == "discarded"
    ev = c.get("/v1/jobs/events", params={"job_id": job["id"]}).json()["events"]   # not taken as a job id
    assert [e["event"] for e in ev] == ["discarded"]


def test_http_errors(tmp_path):
    c = app_client(tmp_path)
    assert c.get("/v1/jobs/unknown").status_code == 404                 # the caller must treat this as a lost job
    assert c.post("/v1/jobs/unknown/resume").status_code == 404
    assert c.post("/v1/async/chat/completions", json={"model": "nope", "messages": []}).status_code == 404
    assert c.post("/v1/async/chat/completions",
                  json={"model": "a", "messages": [], "priority": "urgent"}).status_code == 400


async def test_dedup_cache_hit_counts_request_and_cache(tmp_path):
    async def runner(job, mark_running):
        mark_running()
        return {"choices": [{"message": {"content": "ok"}}]}

    q = make(tmp_path, runner)
    q.start()
    a = q.submit({}, model="m", dedup_key="cache-test")
    await finished(q, a["id"])
    s1 = q.stats()
    assert s1["today_requests"] == 1 and s1["today_success"] == 1 and s1["today_cached"] == 0

    # Submit again with same dedup_key: returns succeeded job as cache hit
    b = q.submit({}, model="m", dedup_key="cache-test")
    assert b["id"] == a["id"] and b["status"] == "succeeded"
    s2 = q.stats()
    assert s2["today_requests"] == 2      # Request includes cache
    assert s2["today_cached"] == 1        # cache genuinely counted
    assert s2["today_success"] == 2       # cache hit counts as success too
    assert s2["today_requests"] >= s2["today_success"]
    await q.close()


def test_job_queue_record_methods(tmp_path):
    q = make(tmp_path, lambda j, mr: OK)
    s0 = q.stats()
    assert s0["today_requests"] == 0 and s0["today_success"] == 0 and s0["today_failed"] == 0

    q.record_request()
    assert q.stats()["today_requests"] == 1

    q.record_success()
    assert q.stats()["today_success"] == 1

    q.record_failed()
    assert q.stats()["today_failed"] == 1

    q.record_cancelled()
    assert q.stats()["today_cancelled"] == 1


def test_stream_cancellation_counted_as_cancelled(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from llm_gateway import server as srv

    class SlowStreamBackend:
        async def load(self):
            pass

        async def unload(self):
            pass

        async def chat_stream(self, body):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            raise asyncio.CancelledError()

    monkeypatch.setattr(srv, "make_backend", lambda profile, cfg, client: SlowStreamBackend())
    cfg = {"profiles": [{"id": "a", "name": "A", "backend": "ollama", "model": "a:1b", "context": 4096}]}
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    c = TestClient(srv.create_app(load_config(tmp_path / "config.json")))
    with c.stream("POST", "/v1/chat/completions",
                  json={"model": "a", "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as r:
        for _ in r.iter_lines():
            pass
    s = c.get("/v1/jobs/stats").json()
    assert s["today_requests"] == 1
    assert s["today_cancelled"] == 1
    assert s["today_success"] == 0 and s["today_failed"] == 0


def test_api_chat_completions_tracked_in_stats(tmp_path):
    c = app_client(tmp_path)
    s0 = c.get("/v1/jobs/stats").json()
    assert s0["today_requests"] == 0 and s0["today_failed"] == 0

    # Failed request with invalid model
    r = c.post("/v1/chat/completions", json={"model": "non-existent", "messages": []})
    assert r.status_code == 404
    s1 = c.get("/v1/jobs/stats").json()
    assert s1["today_requests"] == 1
    assert s1["today_failed"] == 1


async def test_omp_protection_defers_normal_and_idle_but_allows_high_and_respects_max_defer(tmp_path):
    protected = {"v": True}
    ran = []

    async def runner(job, mark_running):
        mark_running()
        ran.append(job["body"]["n"])
        return OK

    q = make(tmp_path, runner, protect_omp=lambda: protected["v"], max_defer_s=60)
    q.start()
    normal = q.submit({"n": "normal"}, model="m", priority="normal")
    idle = q.submit({"n": "idle"}, model="m", priority="idle_only")
    high = q.submit({"n": "high"}, model="m", priority="high")
    await finished(q, high["id"])
    await asyncio.sleep(0.05)
    assert ran == ["high"]
    assert q.get(normal["id"])["status"] == "queued"
    assert q.get(idle["id"])["status"] == "queued"

    # Past max_defer_s: starvation guard lets normal/idle_only run even while OMP is still active
    with q._lock:
        q._db.execute("UPDATE jobs SET created = created - 120 WHERE id IN (?, ?)", (normal["id"], idle["id"]))
    q._wake.set()
    await finished(q, normal["id"])
    await finished(q, idle["id"])
    assert ran == ["high", "normal", "idle"]
    await q.close()


def test_omp_default_reasoning_effort_and_latency_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from llm_gateway import server as srv

    seen = []

    class FakeExternal:
        async def load(self):
            pass

        async def unload(self):
            pass

        async def chat(self, body):
            seen.append(dict(body))
            return {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                          "prompt_tokens_details": {"cached_tokens": 80}},
                "timings": {"prompt_ms": 25.0, "predicted_n": 10, "predicted_per_second": 55.0},
            }

    monkeypatch.setattr(srv, "make_backend", lambda profile, cfg, client: FakeExternal())
    cfg = {
        "profiles": [{
            "id": "qwen4-35b-a3b-iq4xs-256k-strata", "name": "Qwen4", "backend": "external",
            "engine": "strata", "url": "http://127.0.0.1:8080", "model": "qwen4", "context": 262144,
        }]
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    c = TestClient(srv.create_app(load_config(tmp_path / "config.json")))

    # OMP without reasoning_effort or think -> defaults to low
    r1 = c.post("/v1/chat/completions", headers={"X-LLM-Gateway-Source": "omp"},
                json={"model": "qwen4-35b-a3b-iq4xs-256k-strata", "messages": [{"role": "user", "content": "hi"}]})
    assert r1.status_code == 200 and seen[-1]["reasoning_effort"] == "low"

    # Explicit reasoning_effort is preserved
    r2 = c.post("/v1/chat/completions", headers={"X-LLM-Gateway-Source": "omp"},
                json={"model": "qwen4-35b-a3b-iq4xs-256k-strata", "reasoning_effort": "high",
                      "messages": [{"role": "user", "content": "hi"}]})
    assert r2.status_code == 200 and seen[-1]["reasoning_effort"] == "high"

    # Explicit think=false is not overridden with reasoning_effort=low
    r3 = c.post("/v1/chat/completions", headers={"X-LLM-Gateway-Source": "omp"},
                json={"model": "qwen4-35b-a3b-iq4xs-256k-strata", "think": False,
                      "messages": [{"role": "user", "content": "hi"}]})
    assert r3.status_code == 200 and "reasoning_effort" not in seen[-1]

    # /api/latency exposes recent metrics and OMP protection state
    lat = c.get("/api/latency").json()
    assert len(lat["recent"]) == 3
    assert lat["recent"][0]["source"] == "omp"
    assert lat["recent"][0]["cached_tokens"] == 80
    assert lat["omp"]["remaining_s"] > 0

    # Hot-switch OMP default thinking via /api/omp/thinking
    assert c.post("/api/omp/thinking", json={"effort": "invalid"}).status_code == 400
    assert c.post("/api/omp/thinking", json={"effort": "high"}).json() == {"effort": "high"}
    assert c.get("/api/status").json()["omp"]["thinking"] == "high"
    c.post("/v1/chat/completions", headers={"X-LLM-Gateway-Source": "omp"},
           json={"model": "qwen4-35b-a3b-iq4xs-256k-strata", "messages": [{"role": "user", "content": "hi"}]})
    assert seen[-1]["reasoning_effort"] == "high"

    # Switching to 'default' omits reasoning_effort so engine default applies
    assert c.post("/api/omp/thinking", json={"effort": "default"}).json() == {"effort": "default"}
    c.post("/v1/chat/completions", headers={"X-LLM-Gateway-Source": "omp"},
           json={"model": "qwen4-35b-a3b-iq4xs-256k-strata", "messages": [{"role": "user", "content": "hi"}]})
    assert "reasoning_effort" not in seen[-1]

    # /api/settings hot-updates default_thinking, protected_sources, omp_grace_s, omp_max_defer_s and persists
    assert c.post("/api/settings", json={"default_thinking": "off", "protected_sources": ["claude-code", "opencode"],
                                         "omp_grace_s": 300, "omp_max_defer_s": 900}).status_code == 200
    c.post("/v1/chat/completions", headers={"X-LLM-Gateway-Source": "opencode"},
           json={"model": "qwen4-35b-a3b-iq4xs-256k-strata", "messages": [{"role": "user", "content": "hi"}]})
    assert seen[-1]["reasoning_effort"] == "off"
    prot = c.get("/api/status").json()["protection"]
    assert prot["grace_s"] == 300 and prot["owner"] == "opencode" and prot["remaining_s"] > 0
    assert sorted(prot["sources"]) == ["claude-code", "opencode"]

    # /api/help describes headers, extra fields, and active settings
    help_doc = c.get("/api/help").json()
    assert "X-LLM-Gateway-Source" in help_doc["headers"]
    assert help_doc["active_settings"]["default_thinking"] == "off"
    assert help_doc["active_settings"]["protected_sources"] == ["claude-code", "opencode"]

    # New app instance reloads persisted settings from jobs.db
    c2 = TestClient(srv.create_app(load_config(tmp_path / "config.json")))
    s2 = c2.get("/api/settings").json()["settings"]
    assert s2["default_thinking"] == "off" and s2["protected_sources"] == ["claude-code", "opencode"]
    assert s2["omp_grace_s"] == 300 and s2["omp_max_defer_s"] == 900

    # Reset restores defaults
    r_reset = c2.post("/api/settings/reset").json()["settings"]
    assert r_reset["default_thinking"] == "low" and r_reset["protected_sources"] == ["omp"]
    assert r_reset["omp_grace_s"] == 600 and r_reset["omp_max_defer_s"] == 1800


async def test_cross_midnight_outcome_credited_to_arrival_day(tmp_path):
    async def ok(job, mark_running):
        mark_running()
        return {"ok": True}

    q = make(tmp_path, ok)
    # 1) Direct request API: started on day1, completed after midnight
    q._bump("requests", day="2026-12-23")
    q.record_success(day="2026-12-23")
    row23 = q._db.execute("SELECT requests, success FROM daily WHERE day='2026-12-23'").fetchone()
    assert row23["requests"] == 1 and row23["success"] == 1
    assert q.stats()["today_success"] == 0

    # 2) Async job: created yesterday, finishes today -> success credited to yesterday
    j = q.submit({}, model="m")
    yesterday_ts = time.time() - 86400
    yesterday = time.strftime("%Y-%m-%d", time.localtime(yesterday_ts))
    today = time.strftime("%Y-%m-%d")
    q._db.execute("UPDATE jobs SET created=? WHERE id=?", (yesterday_ts, j["id"]))
    q._db.execute("UPDATE daily SET requests=MAX(0, requests-1) WHERE day=?", (today,))
    q._bump("requests", day=yesterday)
    q.start()
    await finished(q, j["id"])
    assert q.stats()["today_success"] == 0
    await q.close()


async def test_memory_guard_defers_without_burning_attempts(tmp_path):
    ran: list[str] = []
    allow = [False]

    async def ok(job, mark_running):
        mark_running()
        ran.append(job["id"])
        return {"ok": True}

    q = JobQueue(tmp_path / "jobs.db", ok, lambda: True, poll_s=0.02,
                 can_auto_load=lambda _m: allow[0])
    j = q.submit({}, model="big-model")
    q.start()
    await until(lambda: q.deferred_memory == 1)
    assert q.get(j["id"])["status"] == "queued"
    assert q.get(j["id"])["attempts"] == 0
    assert ran == []

    # Once RAM recovers, the queued job runs automatically
    allow[0] = True
    q._wake.set()
    done = await finished(q, j["id"])
    assert done["status"] == "succeeded"
    assert q.deferred_memory == 0
    await q.close()


