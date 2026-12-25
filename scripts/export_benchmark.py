"""Export organized real-use monitor metrics from llm-gateway to local-llm-benchmarks.

Reads `request_latency` and `settings` from `data/jobs.db` plus `device` / `profiles` from `config.json`,
summarizes the data by source and prompt-size bucket, writes an experiment folder under
`<benchmark-repo>/devices/<device-id>/<model-id>/<date>-gateway-real-use/`, refreshes the benchmark index
(`scripts/devices.py`), and optionally commits, pushes, and opens a PR (`--push`).

No prompt or completion text is ever stored or exported (metadata only).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

GATEWAY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCH_REPO = Path(r"D:\program\Github\local-llm-benchmarks")
LATENCY_COLS = (
    "at", "source", "model", "queue_ms", "prefill_ms", "ttft_ms", "visible_ms", "total_ms",
    "decode_tps", "input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens",
    "thinking", "vram_used_mb", "ram_used_mb", "pagefile_used_mb",
    "engine_ram_mb", "expert_hit_rate", "pcie_share", "file_mb",
)
BUCKETS = (
    ("<32K", 0, 32768),
    ("32K-90K", 32768, 90000),
    ("90K-128K", 90000, 131072),
    (">128K", 131072, 10**9),
)


def percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def fmt_s(ms: float | None) -> str:
    return f"{ms / 1000:.2f}s" if ms is not None else "—"


def fmt_num(v: float | None, suffix: str = "") -> str:
    return f"{v:.1f}{suffix}" if v is not None else "—"


def summarize(rows: list[dict]) -> dict:
    in_sum = sum(r["input_tokens"] or 0 for r in rows)
    ca_sum = sum(r["cached_tokens"] or 0 for r in rows)
    zero_reuse = sum(1 for r in rows if (r["input_tokens"] or 0) > 0 and (r["cached_tokens"] or 0) == 0)
    return {
        "n": len(rows),
        "prefill_p50": percentile([r["prefill_ms"] for r in rows if r["prefill_ms"] is not None], 0.5),
        "prefill_p90": percentile([r["prefill_ms"] for r in rows if r["prefill_ms"] is not None], 0.9),
        "ttft_p50": percentile([r["ttft_ms"] for r in rows if r["ttft_ms"] is not None], 0.5),
        "answer_p50": percentile([r["visible_ms"] for r in rows if r["visible_ms"] is not None], 0.5),
        "decode_p50": percentile([r["decode_tps"] for r in rows if r["decode_tps"] is not None], 0.5),
        "reason_p50": percentile([r["reasoning_tokens"] for r in rows if r["reasoning_tokens"] is not None], 0.5),
        "weighted_reuse_pct": (100.0 * ca_sum / in_sum) if in_sum else None,
        "zero_reuse": zero_reuse,
    }


def resolve_model_slug(bench_repo: Path, gateway_model: str, profile: dict | None) -> str:
    """Match an existing models/<slug>.json in local-llm-benchmarks or derive a clean slug."""
    models_dir = bench_repo / "models"
    if models_dir.is_dir():
        # Match against known model slugs (e.g. qwen4-35b-a3b-iq4xs-* -> qwen4-35b-a3b-ud-iq4-xs)
        norm_gw = re.sub(r"[^a-z0-9]", "", (profile or {}).get("model", gateway_model).lower())
        for p in sorted(models_dir.glob("*.json")):
            if re.sub(r"[^a-z0-9]", "", p.stem.lower()) == norm_gw:
                return p.stem
    raw = (profile or {}).get("model") or gateway_model
    return re.sub(r"[^a-z0-9-]+", "-", raw.lower().replace("_", "-")).strip("-")


def fetch_strata_engine_snapshot() -> dict:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/metrics", timeout=2) as r:
            eng = json.loads(r.read()).get("engine") or {}
        keys = ("version", "context", "kv", "kv_resident", "expert_cache_mib",
                "arena_mib", "conversation_cache_mib", "conversation_cache_slots")
        return {k: eng[k] for k in keys if eng.get(k) is not None}
    except Exception:
        return {}


def fmt_gb(mb: float | None) -> str:
    return f"{mb / 1024:.2f} GB" if mb is not None else "—"


def render_report(device: dict, model_id: str, gw_model: str, profile: dict | None,
                  settings: dict, rows: list[dict], date_str: str,
                  engine_snap: dict | None = None) -> str:
    overall = summarize(rows)
    t_min = datetime.fromtimestamp(min(r["at"] for r in rows), tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
    t_max = datetime.fromtimestamp(max(r["at"] for r in rows), tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")

    by_src: dict[str, list[dict]] = {}
    for r in rows:
        by_src.setdefault(r["source"] or "api", []).append(r)

    src_lines = []
    for src, grp in sorted(by_src.items(), key=lambda kv: -len(kv[1])):
        s = summarize(grp)
        src_lines.append(
            f"| `{src}` | {s['n']} | {fmt_num(s['weighted_reuse_pct'], '%')} | {s['zero_reuse']} "
            f"| {fmt_s(s['prefill_p50'])} | {fmt_s(s['prefill_p90'])} | {fmt_s(s['answer_p50'])} "
            f"| {fmt_num(s['decode_p50'], ' tok/s')} | {fmt_num(s['reason_p50'])} |"
        )

    bucket_lines = []
    for label, lo, hi in BUCKETS:
        grp = [r for r in rows if (r["input_tokens"] or 0) >= lo and (r["input_tokens"] or 0) < hi]
        if not grp:
            continue
        s = summarize(grp)
        bucket_lines.append(
            f"| {label} | {s['n']} | {fmt_num(s['weighted_reuse_pct'], '%')} | {s['zero_reuse']} "
            f"| {fmt_s(s['prefill_p50'])} | {fmt_s(s['answer_p50'])} | {fmt_num(s['decode_p50'], ' tok/s')} |"
        )

    engine_name = (profile or {}).get("engine") or (profile or {}).get("backend") or "unknown"
    ctx_k = round(((profile or {}).get("context") or 0) / 1024)
    thinking = settings.get("default_thinking", "low")
    protected = ", ".join(settings.get("protected_sources") or ["omp"]) or "off"
    grace_s = settings.get("omp_grace_s", 600)

    peak = lambda k: (max(vs) if (vs := [r[k] for r in rows if r.get(k) is not None]) else None)  # noqa: E731
    hit_p50 = percentile([r["expert_hit_rate"] * 100 for r in rows if r.get("expert_hit_rate") is not None], 0.5)
    pcie_p50 = percentile([r["pcie_share"] * 100 for r in rows if r.get("pcie_share") is not None], 0.5)
    spill_n = sum(1 for r in rows if (r.get("file_mb") or 0) > 0)
    mem_rows = [
        f"| Peak GPU VRAM | {fmt_gb(peak('vram_used_mb'))} |",
        f"| Peak Engine RAM (`strata` / `llama-server`) | {fmt_gb(peak('engine_ram_mb'))} |",
        f"| Peak Host RAM | {fmt_gb(peak('ram_used_mb'))} |",
        f"| Peak Windows Pagefile | {fmt_gb(peak('pagefile_used_mb'))} |",
        f"| Expert Cache Hit p50 / PCIe Share p50 | {fmt_num(hit_p50, '%')} / {fmt_num(pcie_p50, '%')} |",
        f"| SSD Spill Requests (`file_mb > 0`) | {spill_n} |",
    ]
    snap_line = ""
    if engine_snap:
        parts = [f"{k}={v}" for k, v in engine_snap.items()]
        snap_line = f"| Engine Snapshot | `{', '.join(parts)}` |"

    return "\n".join([
        f"# Real-Use Monitor Summary · {date_str}",
        "",
        f"Auto-exported from `llm-gateway` (`{gw_model}`) before the 7-day raw buffer rolls over.",
        "",
        "## Environment & Gateway Settings",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Device | `{device.get('id', 'unknown')}` ({device.get('cpu', '')} · {device.get('gpu', '')} {device.get('vram_gb', '')} GB · {device.get('ram_gb', '')} GB RAM) |",
        f"| Model / Profile | `{model_id}` (`{gw_model}`) |",
        f"| Engine / Context | {engine_name} · {ctx_k}K |",
        *([snap_line] if snap_line else []),
        f"| Gateway Thinking Default | `{thinking}` |",
        f"| Session Protection | `{protected}` (grace `{grace_s}s`) |",
        f"| Window | {t_min} ~ {t_max} ({overall['n']} replies) |",
        "",
        "## Memory & Engine Health",
        "",
        "| Metric | Value |",
        "|---|---|",
        *mem_rows,
        "",
        "## Summary by Source",
        "",
        "| Source | Samples | Weighted Reuse | Zero Reuse | Prefill p50 | Prefill p90 | Answer p50 | Decode p50 | Reason p50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *src_lines,
        "",
        "## Summary by Input Length",
        "",
        "| Input Bucket | Samples | Weighted Reuse | Zero Reuse | Prefill p50 | Answer p50 | Decode p50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(bucket_lines or ["| (no token counts) | 0 | — | 0 | — | — | — |"]),
        "",
        "Raw de-identified metadata snapshot: [results/measurements.csv](results/measurements.csv) (no prompts or completions stored).",
        "",
    ])


def record_export_in_db(db_path: Path, samples: int, experiment: str, pr_url: str) -> None:
    record = {"at": time.time(), "samples": samples, "experiment": experiment, "pr_url": pr_url}
    con = sqlite3.connect(str(db_path), isolation_level=None)
    con.execute(
        "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    con.execute(
        "INSERT INTO settings (key, value) VALUES ('last_benchmark_export', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (json.dumps(record),),
    )
    con.close()


def run(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=check)


def main() -> int:
    ap = argparse.ArgumentParser(description="Export llm-gateway monitor metrics to local-llm-benchmarks.")
    ap.add_argument("--config", type=Path, default=GATEWAY_ROOT / "config.json")
    ap.add_argument("--db", type=Path, default=GATEWAY_ROOT / "data" / "jobs.db")
    ap.add_argument("--benchmark-repo", type=Path, default=DEFAULT_BENCH_REPO)
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--min-samples", type=int, default=5)
    ap.add_argument("--model", default="", help="Gateway profile id to export (defaults to most-used model)")
    ap.add_argument("--dry-run", action="store_true", help="Print summary without writing files or pushing")
    ap.add_argument("--push", action="store_true", help="Create a branch, commit, push, and open a PR in benchmark repo")
    args = ap.parse_args()

    if not args.db.is_file():
        print(f"jobs.db not found at {args.db}", file=sys.stderr)
        return 1

    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config.is_file() else {}
    device = cfg.get("device") or {}
    device_id = device.get("id") or "unassigned"
    profiles = {p["id"]: p for p in cfg.get("profiles", [])}

    con = sqlite3.connect(str(args.db))
    con.row_factory = sqlite3.Row
    since = time.time() - args.days * 86400
    have_cols = {r[1] for r in con.execute("PRAGMA table_info(request_latency)")}
    select_cols = [c for c in LATENCY_COLS if c in have_cols]
    all_rows = [
        dict(r) for r in con.execute(
            f"SELECT {', '.join(select_cols)} FROM request_latency WHERE at >= ? ORDER BY at ASC", (since,)
        ).fetchall()
    ]
    settings: dict = {}
    try:
        for r in con.execute("SELECT key, value FROM settings").fetchall():
            try:
                settings[r["key"]] = json.loads(r["value"])
            except ValueError:
                pass
    except sqlite3.OperationalError:
        pass
    con.close()

    if not all_rows:
        print("No latency records found in window; nothing to export.")
        return 0

    if args.model:
        gw_model = args.model
    else:
        counts: dict[str, int] = {}
        for r in all_rows:
            counts[r["model"]] = counts.get(r["model"], 0) + 1
        gw_model = max(counts, key=counts.get)

    rows = [r for r in all_rows if r["model"] == gw_model]
    if len(rows) < args.min_samples:
        print(f"Only {len(rows)} samples for {gw_model} (< --min-samples {args.min_samples}); skipping export.")
        return 0

    profile = profiles.get(gw_model)
    model_slug = resolve_model_slug(args.benchmark_repo, gw_model, profile)
    date_str = time.strftime("%Y-%m-%d")
    exp_name = f"{date_str}-gateway-real-use"
    exp_dir = args.benchmark_repo / "devices" / device_id / model_slug / exp_name
    engine_snap = fetch_strata_engine_snapshot() if (profile or {}).get("engine") == "strata" else {}
    report_md = render_report(device, model_slug, gw_model, profile, settings, rows, date_str, engine_snap)

    if args.dry_run:
        print(f"[dry-run] Target: {exp_dir}")
        print(f"[dry-run] Samples: {len(rows)} for {gw_model} -> {model_slug}")
        print(report_md)
        return 0

    if not args.benchmark_repo.is_dir():
        print(f"Benchmark repo not found: {args.benchmark_repo}", file=sys.stderr)
        return 1

    # Ensure hardware.json exists for this device
    hw_path = args.benchmark_repo / "devices" / device_id / "hardware.json"
    if not hw_path.exists() and device.get("cpu"):
        hw_path.parent.mkdir(parents=True, exist_ok=True)
        hw_json = {k: device[k] for k in ("cpu", "gpu", "vram_gb", "ram_gb", "ram_type", "os") if k in device}
        hw_path.write_text(json.dumps(hw_json, indent=2) + "\n", encoding="utf-8")

    # Write experiment files
    results_dir = exp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    exp_meta = {
        "engine": (profile or {}).get("engine") or (profile or {}).get("backend") or "strata",
        "context_tokens": (profile or {}).get("context") or 0,
        "gateway_model": gw_model,
        "kind": "gateway-real-use",
        "samples": len(rows),
        "default_thinking": settings.get("default_thinking", "low"),
        "protected_sources": settings.get("protected_sources", ["omp"]),
        "omp_grace_s": settings.get("omp_grace_s", 600),
        **({"engine_config": engine_snap} if engine_snap else {}),
    }
    (exp_dir / "experiment.json").write_text(json.dumps(exp_meta, indent=2) + "\n", encoding="utf-8")
    (exp_dir / "README.md").write_text(report_md, encoding="utf-8")

    csv_path = results_dir / "measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(LATENCY_COLS))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in LATENCY_COLS})

    # Refresh local-llm-benchmarks index if scripts/devices.py exists
    devices_script = args.benchmark_repo / "scripts" / "devices.py"
    if devices_script.is_file():
        run([sys.executable, str(devices_script)], cwd=args.benchmark_repo)
        run([sys.executable, str(devices_script), "--check"], cwd=args.benchmark_repo)

    pr_url = ""
    if args.push:
        branch = f"data/real-use-{date_str}"
        run(["git", "checkout", "-B", branch], cwd=args.benchmark_repo)
        run(["git", "add", "README.md", "devices/"], cwd=args.benchmark_repo)
        st = run(["git", "status", "--porcelain"], cwd=args.benchmark_repo)
        if st.stdout.strip():
            msg = (
                f"data({model_slug}): add {date_str} gateway real-use summary ({len(rows)} samples)\n\n"
                "Co-authored-by: Antigravity <347312419+antigravity-code@users.noreply.github.com>"
            )
            run(["git", "commit", "-m", msg], cwd=args.benchmark_repo)
            run(["git", "push", "-u", "origin", branch], cwd=args.benchmark_repo)
            pr = run(
                ["gh", "pr", "create", "--head", branch, "--base", "main",
                 "--title", f"data({model_slug}): {date_str} gateway real-use summary ({len(rows)} samples)",
                 "--body", f"Automated weekly real-use monitor export from `llm-gateway` (`{device_id}`, {len(rows)} samples, metadata only)."],
                cwd=args.benchmark_repo, check=False,
            )
            if pr.returncode == 0:
                pr_url = pr.stdout.strip().splitlines()[-1]
        run(["git", "checkout", "main"], cwd=args.benchmark_repo, check=False)

    record_export_in_db(args.db, len(rows), exp_name, pr_url)
    print(f"Exported {len(rows)} samples to {exp_dir}" + (f" (PR: {pr_url})" if pr_url else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
