import json
import statistics

from llm_gateway.speed import MIN_TOKENS, SpeedLog, Timed, last_timings


def reply(tps: float, n: int = 300, prompt_tps: float | None = 800.0) -> dict:
    t = {"predicted_n": n, "predicted_per_second": tps, "prompt_n": 40, "prompt_ms": 50.0}
    if prompt_tps:
        t["prompt_per_second"] = prompt_tps
    return {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": n}, "timings": t}


def test_summary_statistics(tmp_path):
    log = SpeedLog(tmp_path / "jobs.db")
    speeds = [40.0, 45.0, 50.0, 55.0, 60.0]
    for s in speeds:
        log.record("m", "api", reply(s))
    log.record("m", "api", reply(12.0, n=3))                 # too short: counted, not in the statistics
    log.record("m", "api", {"usage": {"completion_tokens": 9}})   # no timings: not recorded
    m = log.summary(7)["models"]["m"]
    assert (m["requests"], m["n"]) == (6, 5)
    assert m["mean"] == 50.0 and m["median"] == 50.0
    assert m["std"] == round(statistics.stdev(speeds), 1)
    assert (m["p10"], m["p90"]) == (42.0, 58.0)
    assert m["histogram"]["bins"] == [[40, 1], [45, 1], [50, 1], [55, 1], [60, 1]]
    assert [p[1] for p in m["points"]] == speeds
    assert m["prompt_tps_median"] == 800 and m["prompt_ms_median"] == 50


def test_one_reply_has_no_std(tmp_path):
    log = SpeedLog(tmp_path / "jobs.db")
    log.record("m", "api", reply(30.0, n=MIN_TOKENS))
    assert log.summary(None)["models"]["m"]["std"] is None


def test_last_timings_reads_the_final_chunk():
    final = {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": {"predicted_per_second": 61.5}}
    stream = (b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n'
              + b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")
    assert last_timings(stream)["timings"]["predicted_per_second"] == 61.5
    assert last_timings(b'data: {"choices": []}\n\ndata: [DONE]\n\n') is None


class FakeBackend:
    label = "fake"

    async def chat(self, body):
        return reply(44.0)

    async def chat_stream(self, body):
        data = b"data: " + json.dumps(reply(52.0)).encode() + b"\n\ndata: [DONE]\n\n"
        for i in range(0, len(data), 7):          # split mid-line, as a network read can
            yield data[i:i + 7]


async def test_timed_records_chat_and_stream(tmp_path):
    log = SpeedLog(tmp_path / "jobs.db")
    t = Timed(FakeBackend(), log, "m", "api")
    assert t.label == "fake"                      # other attributes pass through
    await t.chat({})
    pieces = [p async for p in t.chat_stream({})]
    assert b"".join(pieces).endswith(b"[DONE]\n\n")
    assert [p[1] for p in log.summary(1)["models"]["m"]["points"]] == [44.0, 52.0]
