"""Generation speed of real requests: one row per reply, summed up per model for the Models page.

Every reply that passes through a backend is recorded with the engine's own timings (llama.cpp and Strata
send `timings`; the Ollama backend fills in the same fields). Stored in jobs.db, table `request_speed`;
rows older than KEEP_DAYS are deleted.
"""

from collections import deque

import json
import math
import sqlite3
import statistics
import threading
import time
from pathlib import Path
from typing import AsyncIterator

KEEP_DAYS = 90
LATENCY_KEEP_DAYS = 7    # per-request latency/cache rows kept locally in jobs.db
LATENCY_UI_LIMIT = 300   # latest rows loaded into memory and returned by /api/latency
MIN_TOKENS = 50          # shorter replies are counted but left out of the statistics: their speed is mostly start-up
HIST_STEP = 5            # tok/s per histogram bar
MAX_POINTS = 500         # newest points per model sent for the over-time chart

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_speed (at REAL NOT NULL, model TEXT NOT NULL, source TEXT,
                                          prompt_tokens INTEGER, output_tokens INTEGER,
                                          decode_tps REAL, prompt_tps REAL, prompt_ms REAL);
CREATE INDEX IF NOT EXISTS request_speed_at ON request_speed (at);
CREATE TABLE IF NOT EXISTS request_latency (
    at REAL NOT NULL, source TEXT, model TEXT NOT NULL,
    queue_ms INTEGER, prefill_ms REAL, ttft_ms INTEGER, visible_ms INTEGER, total_ms INTEGER,
    decode_tps REAL, input_tokens INTEGER, output_tokens INTEGER,
    cached_tokens INTEGER, reasoning_tokens INTEGER,
    thinking TEXT, vram_used_mb INTEGER, ram_used_mb INTEGER, pagefile_used_mb INTEGER,
    engine_ram_mb INTEGER, expert_hit_rate REAL, pcie_share REAL, file_mb REAL
);
CREATE INDEX IF NOT EXISTS request_latency_at ON request_latency (at);
CREATE TABLE IF NOT EXISTS latency_rollup (
    day TEXT NOT NULL, source TEXT NOT NULL, model TEXT NOT NULL,
    samples INTEGER NOT NULL,
    prefill_p50_ms REAL, ttft_p50_ms REAL, answer_p50_ms REAL, decode_p50_tps REAL,
    input_tokens_sum INTEGER NOT NULL DEFAULT 0, cached_tokens_sum INTEGER NOT NULL DEFAULT 0,
    zero_reuse_count INTEGER NOT NULL DEFAULT 0, reasoning_tokens_sum INTEGER NOT NULL DEFAULT 0,
    vram_peak_mb INTEGER, engine_ram_peak_mb INTEGER, ram_peak_mb INTEGER,
    expert_hit_p50 REAL, ssd_spill_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, source, model)
);
"""

LATENCY_COLS = (
    "at", "source", "model", "queue_ms", "prefill_ms", "ttft_ms", "visible_ms", "total_ms",
    "decode_tps", "input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens",
    "thinking", "vram_used_mb", "ram_used_mb", "pagefile_used_mb",
    "engine_ram_mb", "expert_hit_rate", "pcie_share", "file_mb",
)
LATENCY_MIGRATIONS = {
    "thinking": "TEXT",
    "vram_used_mb": "INTEGER",
    "ram_used_mb": "INTEGER",
    "pagefile_used_mb": "INTEGER",
    "engine_ram_mb": "INTEGER",
    "expert_hit_rate": "REAL",
    "pcie_share": "REAL",
    "file_mb": "REAL",
}
ROLLUP_MIGRATIONS = {
    "vram_peak_mb": "INTEGER",
    "engine_ram_peak_mb": "INTEGER",
    "ram_peak_mb": "INTEGER",
    "expert_hit_p50": "REAL",
    "ssd_spill_count": "INTEGER NOT NULL DEFAULT 0",
}


def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 else None


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks, like numpy's default."""
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


class SpeedLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.recent = deque(maxlen=LATENCY_UI_LIMIT)
        self.snapshot_fn = None
        self._lock = threading.Lock()
        self._last_prune = time.time()
        with self._lock:
            self._db.executescript(SCHEMA)
            have_lat = {r[1] for r in self._db.execute("PRAGMA table_info(request_latency)")}
            for col, decl in LATENCY_MIGRATIONS.items():
                if col not in have_lat:
                    self._db.execute(f"ALTER TABLE request_latency ADD COLUMN {col} {decl}")
            have_roll = {r[1] for r in self._db.execute("PRAGMA table_info(latency_rollup)")}
            for col, decl in ROLLUP_MIGRATIONS.items():
                if col not in have_roll:
                    self._db.execute(f"ALTER TABLE latency_rollup ADD COLUMN {col} {decl}")
            now = time.time()
            self._db.execute("DELETE FROM request_speed WHERE at < ?", (now - KEEP_DAYS * 86400,))
            self._rollup_and_prune(now)
            rows = self._db.execute(
                f"SELECT {', '.join(LATENCY_COLS)} FROM request_latency ORDER BY at DESC LIMIT ?",
                (LATENCY_UI_LIMIT,),
            ).fetchall()
            for r in rows:
                self.recent.append(dict(zip(LATENCY_COLS, r)))

    def _rollup_and_prune(self, now: float) -> None:      # caller holds _lock
        cutoff = now - LATENCY_KEEP_DAYS * 86400
        old = self._db.execute(
            f"SELECT {', '.join(LATENCY_COLS)} FROM request_latency WHERE at < ?", (cutoff,)
        ).fetchall()
        if not old:
            return
        groups: dict[tuple[str, str, str], list[dict]] = {}
        for r in old:
            item = dict(zip(LATENCY_COLS, r))
            day = time.strftime("%Y-%m-%d", time.localtime(item["at"]))
            key = (day, item.get("source") or "api", item.get("model") or "unknown")
            groups.setdefault(key, []).append(item)
        for (day, source, model), items in groups.items():
            p50 = lambda k: (round(_percentile(vs, 0.5), 1) if (vs := sorted(x[k] for x in items if x.get(k) is not None)) else None)  # noqa: E731
            in_sum = sum(x["input_tokens"] or 0 for x in items)
            ca_sum = sum(x["cached_tokens"] or 0 for x in items)
            zero_c = sum(1 for x in items if (x.get("input_tokens") or 0) > 0 and (x.get("cached_tokens") or 0) == 0)
            rs_sum = sum(x["reasoning_tokens"] or 0 for x in items)
            peak = lambda k: (max(vs) if (vs := [x[k] for x in items if x.get(k) is not None]) else None)  # noqa: E731
            hit_p50 = (round(_percentile(vs, 0.5), 4) if (vs := sorted(x["expert_hit_rate"] for x in items if x.get("expert_hit_rate") is not None)) else None)
            spill_c = sum(1 for x in items if (x.get("file_mb") or 0) > 0)
            self._db.execute(
                "INSERT INTO latency_rollup VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(day, source, model) DO UPDATE SET "
                "samples=excluded.samples, prefill_p50_ms=excluded.prefill_p50_ms, ttft_p50_ms=excluded.ttft_p50_ms, "
                "answer_p50_ms=excluded.answer_p50_ms, decode_p50_tps=excluded.decode_p50_tps, "
                "input_tokens_sum=excluded.input_tokens_sum, cached_tokens_sum=excluded.cached_tokens_sum, "
                "zero_reuse_count=excluded.zero_reuse_count, reasoning_tokens_sum=excluded.reasoning_tokens_sum, "
                "vram_peak_mb=excluded.vram_peak_mb, engine_ram_peak_mb=excluded.engine_ram_peak_mb, "
                "ram_peak_mb=excluded.ram_peak_mb, expert_hit_p50=excluded.expert_hit_p50, "
                "ssd_spill_count=excluded.ssd_spill_count",
                (day, source, model, len(items), p50("prefill_ms"), p50("ttft_ms"), p50("visible_ms"),
                 p50("decode_tps"), in_sum, ca_sum, zero_c, rs_sum,
                 peak("vram_used_mb"), peak("engine_ram_mb"), peak("ram_used_mb"), hit_p50, spill_c),
            )
        self._db.execute("DELETE FROM request_latency WHERE at < ?", (cutoff,))

    def record_latency(self, entry: dict) -> None:
        self.recent.appendleft(entry)
        now = time.time()
        with self._lock:
            self._db.execute(
                f"INSERT INTO request_latency ({', '.join(LATENCY_COLS)}) VALUES ({','.join('?' * len(LATENCY_COLS))})",
                tuple(entry.get(c) for c in LATENCY_COLS),
            )
            if now - self._last_prune > 3600:
                self._rollup_and_prune(now)
                self._last_prune = now

    def monitor_status(self) -> dict:
        now = time.time()
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(LATENCY_COLS)} FROM request_latency ORDER BY at DESC"
            ).fetchall()
            rollups = self._db.execute("SELECT COUNT(*), COALESCE(SUM(samples), 0) FROM latency_rollup").fetchone()
        items = [dict(zip(LATENCY_COLS, r)) for r in rows]
        oldest_at = items[-1]["at"] if items else None
        newest_at = items[0]["at"] if items else None
        days_left = round(max(0.0, LATENCY_KEEP_DAYS - (now - oldest_at) / 86400), 1) if oldest_at else float(LATENCY_KEEP_DAYS)
        by_source: dict[str, list[dict]] = {}
        for x in items:
            by_source.setdefault(x.get("source") or "api", []).append(x)
        sources_summary = {}
        for src, grp in sorted(by_source.items()):
            p50 = lambda k: (round(_percentile(vs, 0.5), 1) if (vs := sorted(x[k] for x in grp if x.get(k) is not None)) else None)  # noqa: E731
            in_sum = sum(x["input_tokens"] or 0 for x in grp)
            ca_sum = sum(x["cached_tokens"] or 0 for x in grp)
            sources_summary[src] = {
                "samples": len(grp),
                "prefill_p50_ms": p50("prefill_ms"),
                "answer_p50_ms": p50("visible_ms"),
                "decode_p50_tps": p50("decode_tps"),
                "reuse_pct": round(100 * ca_sum / in_sum, 1) if in_sum else None,
            }
        peak = lambda k: (max(vs) if (vs := [x[k] for x in items if x.get(k) is not None]) else None)  # noqa: E731
        hits = sorted(x["expert_hit_rate"] for x in items if x.get("expert_hit_rate") is not None)
        pcies = sorted(x["pcie_share"] for x in items if x.get("pcie_share") is not None)
        memory_summary = {
            "vram_peak_mb": peak("vram_used_mb"),
            "engine_ram_peak_mb": peak("engine_ram_mb"),
            "ram_peak_mb": peak("ram_used_mb"),
            "pagefile_peak_mb": peak("pagefile_used_mb"),
            "expert_hit_p50_pct": round(100 * _percentile(hits, 0.5), 1) if hits else None,
            "pcie_share_p50_pct": round(100 * _percentile(pcies, 0.5), 1) if pcies else None,
            "ssd_spill_count": sum(1 for x in items if (x.get("file_mb") or 0) > 0),
        }
        return {
            "raw_count": len(items),
            "keep_days": LATENCY_KEEP_DAYS,
            "oldest_at": oldest_at,
            "newest_at": newest_at,
            "days_until_prune": days_left,
            "rollup_buckets": rollups[0] if rollups else 0,
            "rollup_samples": rollups[1] if rollups else 0,
            "by_source": sources_summary,
            "memory": memory_summary,
        }

    def record(self, model: str, source: str, reply: dict) -> None:
        """reply: a chat.completion or its last stream chunk (the one with `timings` / `usage`)."""
        t = reply.get("timings") or {}
        u = reply.get("usage") or {}
        decode = _num(t.get("predicted_per_second"))
        if decode is None:
            return
        out = t.get("predicted_n") or u.get("completion_tokens")
        with self._lock:
            self._db.execute("INSERT INTO request_speed VALUES (?,?,?,?,?,?,?,?)",
                             (time.time(), model, source, t.get("prompt_n") or u.get("prompt_tokens"), out,
                              decode, _num(t.get("prompt_per_second")), _num(t.get("prompt_ms"))))

    def summary(self, days: float | None) -> dict:
        since = time.time() - days * 86400 if days else 0
        with self._lock:
            rows = self._db.execute("SELECT at, model, output_tokens, decode_tps, prompt_tps, prompt_ms "
                                    "FROM request_speed WHERE at >= ? ORDER BY at", (since,)).fetchall()
        by_model: dict[str, list] = {}
        for r in rows:
            by_model.setdefault(r[1], []).append(r)
        models = {}
        for model, rs in by_model.items():
            used = [r for r in rs if (r[2] or 0) >= MIN_TOKENS]
            speeds = sorted(r[3] for r in used)
            m = {"requests": len(rs), "n": len(speeds)}
            if speeds:
                m |= {"mean": round(statistics.fmean(speeds), 1), "median": round(_percentile(speeds, 0.5), 1),
                      "p10": round(_percentile(speeds, 0.1), 1), "p90": round(_percentile(speeds, 0.9), 1),
                      "min": round(speeds[0], 1), "max": round(speeds[-1], 1),
                      "std": round(statistics.stdev(speeds), 1) if len(speeds) > 1 else None}
                bins: dict[int, int] = {}
                for s in speeds:
                    b = int(s // HIST_STEP) * HIST_STEP
                    bins[b] = bins.get(b, 0) + 1
                m["histogram"] = {"step": HIST_STEP, "bins": [[b, bins[b]] for b in sorted(bins)]}
                m["points"] = [[round(r[0]), round(r[3], 1)] for r in used[-MAX_POINTS:]]
                prompt = sorted(r[4] for r in used if r[4])
                ttft = sorted(r[5] for r in used if r[5])
                if prompt:
                    m["prompt_tps_median"] = round(_percentile(prompt, 0.5))
                if ttft:
                    m["prompt_ms_median"] = round(_percentile(ttft, 0.5))
            models[model] = m
        return {"days": days, "since": since, "min_tokens": MIN_TOKENS, "models": models}


def last_timings(tail: bytes) -> dict | None:
    """The last SSE `data:` event in tail that carries timings or usage (the stream's final chunk)."""
    for line in reversed(tail.split(b"\n")):
        line = line.strip()
        if not line.startswith(b"data:") or (b'"timings"' not in line and b'"usage"' not in line):
            continue
        try:
            return json.loads(line[5:])
        except ValueError:
            return None
    return None


class Timed:
    """A backend whose replies are recorded in a SpeedLog; everything else passes through."""

    def __init__(self, backend, log: SpeedLog, model: str, source: str,
                 created: float | None = None, started: float | None = None):
        self._arrival = created or time.time()
        self._queue_ms = max(0, round(1000 * ((started or self._arrival) - self._arrival)))
        self._backend, self._log, self._model, self._source = backend, log, model, source

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def _record(self, reply, first=None, visible=None):
        usage = reply.get("usage") or {}
        timing = reply.get("timings") or {}
        def count(value):
            return value if type(value) is int and value >= 0 else None
        def elapsed(at):
            return max(0, round(1000 * (at - self._arrival))) if at is not None else None
        extra = self._log.snapshot_fn() if callable(self._log.snapshot_fn) else {}
        self._log.record_latency({
            "at": time.time(), "source": self._source, "model": self._model,
            "queue_ms": self._queue_ms, "ttft_ms": elapsed(first), "visible_ms": elapsed(visible),
            "total_ms": elapsed(time.time()), "prefill_ms": _num(timing.get("prompt_ms")),
            "decode_tps": _num(timing.get("predicted_per_second")),
            "input_tokens": count(usage.get("prompt_tokens")),
            "output_tokens": count(usage.get("completion_tokens")),
            "cached_tokens": count((usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
            "reasoning_tokens": count((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
            "thinking": extra.get("thinking"),
            "vram_used_mb": extra.get("vram_used_mb"),
            "ram_used_mb": extra.get("ram_used_mb"),
            "pagefile_used_mb": extra.get("pagefile_used_mb"),
            "engine_ram_mb": extra.get("engine_ram_mb"),
            "expert_hit_rate": extra.get("expert_hit_rate"),
            "pcie_share": extra.get("pcie_share"),
            "file_mb": extra.get("file_mb"),
        })
        self._log.record(self._model, self._source, reply)

    async def chat(self, body: dict) -> dict:
        d = await self._backend.chat(body)
        self._record(d)
        return d

    async def chat_stream(self, body: dict) -> AsyncIterator[bytes]:
        pending = b""
        first = visible = None
        stats = {}
        async for piece in self._backend.chat_stream(body):
            lines = (pending + piece).split(b"\n")
            pending = lines.pop()[-65536:]
            for line in lines:
                if not line.startswith(b"data:"):
                    continue
                try:
                    chunk = json.loads(line[5:])
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                for key in ("timings", "usage"):
                    if isinstance(chunk.get(key), dict) and chunk[key]:
                        stats[key] = chunk[key]
                if visible is not None or not chunk.get("choices"):
                    continue
                delta = chunk["choices"][0].get("delta") or {}
                text = delta.get("content")
                if first is None and (text or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls")):
                    first = time.time()
                if isinstance(text, str) and text.strip():
                    visible = time.time()
            yield piece
        self._record(stats, first, visible)
