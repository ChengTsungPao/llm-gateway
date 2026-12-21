# llm-gateway

Run local models on one consumer GPU behind a single API, with a web UI, a coding agent, and
support for Claude Code, Codex, and oh-my-pi. Built and measured on an RTX 3060 12 GB.

## Architecture

```mermaid
flowchart LR
    subgraph clients [Clients]
        UI["Web UI<br/>desktop · phone"]
        SDK["OpenAI SDK / tools<br/>oh-my-pi"]
        CC["Claude Code"]
        CX["Codex"]
        CLI["llm-agent CLI<br/>agent runs locally"]
    end

    subgraph gw ["llm-gateway (FastAPI, :8790)"]
        V1["/v1 OpenAI API<br/>+ auto-compaction"]
        MGMT["/api status · latency · models<br/>CPU · RAM · GPU · VRAM"]
        AG["/api/agent<br/>PodHost"]
        MM["Scheduler (ModelManager)<br/>one model · priority · OMP guard"]
    end

    subgraph gpu ["RTX 3060 12 GB"]
        OL["Ollama"]
        LC["llama-server<br/>MoE offload · draft models"]
    end

    subgraph host ["Windows host · external engines (scripts/engines.ps1)"]
        ST["Strata<br/>Qwen4 · hot experts on the GPU"]
        LQ["llama-server<br/>Qwen4 GGUF"]
    end

    subgraph k8s ["Kubernetes (Docker Desktop) · namespace llm-agents"]
        P1["pod agent-a<br/>agent loop + tools"]
        P2["pod agent-b<br/>agent loop + tools"]
    end

    UI --> V1
    UI --> MGMT
    UI --> AG
    SDK --> V1
    CC -- "/v1/messages" --> V1
    CX -- "/v1/responses" --> V1
    CLI --> V1
    V1 --> MM
    MM --> OL
    MM --> LC
    MM -- "external" --> ST
    MM -- "external" --> LQ
    AG -- "kubectl proxy" --> P1
    AG -- "kubectl proxy" --> P2
    P1 -- "host.docker.internal/v1" --> V1
    P2 --> V1
```

## Current setup

### Active engine & launch parameters

The gateway supports three engine paths (**Strata**, **llama.cpp**, and **Ollama**). The active daily setup
uses **[Strata](https://github.com/Niko1221/Strata)** on the Windows host (`127.0.0.1:8080`, reached from
Docker as `http://host.docker.internal:8080`) serving **Qwen4 35B-A3B UD-IQ4_XS (256K)** (`qwen4-35b-a3b-iq4xs-256k-strata`):

| Parameter | Active value | Notes |
|---|---|---|
| **Engine** | `strata` (`external` backend) | Started on host via `scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-256k-strata` |
| **Model / Context** | `qwen4-35b-a3b-ud-iq4_xs` · `256k` | `--family qwen4-35b-a3b --model ud-iq4_xs --context 256k` |
| **Concurrency / Features** | `--parallel 1 --vision off --mtp off` | Single active sequence, no vision or MTP draft |
| **Memory budgets** | `--ram-budget-gib 8 --vram-budget-gib 10` | Plus `--set STRATA_RESIDENT_HEADROOM_GIB=1` to keep experts in RAM |
| **KV Cache (Strata default)** | INT8 quantization · 16K VRAM resident | Overflow KV stays in system RAM |
| **Request priority** | `chat` (0) → `agent`/`omp` (1) → `api` (2) → `admin` (3) | OMP sends `X-LLM-Gateway-Source: omp` |
| **OMP session protection** | `omp_grace_s = 600`, `omp_max_defer_s = 1800` | Defers `normal`/`idle_only` async jobs (e.g. Memory Hub) for 10 min after OMP activity to preserve prefix cache (30 min max defer); `high` and `chat` are not blocked |
| **OMP thinking default** | `reasoning_effort = "low"` (Strata `qwen4-*`) | Only applied when `reasoning_effort` and `think` are omitted |
| **Latency & cache metrics** | `GET /api/latency` + `/api/status` | Records queue/prefill/TTFT/visible latency and `cached_tokens` (metadata only) |

### Where configuration files live

| File | What it configures |
|---|---|
| `config.json` (template: [`config.example.json`](config.example.json)) | Gateway port/API key, model profiles, agent sandbox, `jobs` (`omp_grace_s`, `omp_max_defer_s`) |
| `.env` (template: [`.env.example`](.env.example)) | Machine-specific paths (`STRATA_CMD`, `STRATA_DATA_DIR`, `QWEN4_GGUF_IQ4XS`, `OLLAMA_URL`, `API_KEY`, `TZ`) |
| [`scripts/engines.ps1`](scripts/engines.ps1) | Host engine launch commands and flags for Strata and Qwen4 `llama-server` |
| [`docker-compose.yml`](docker-compose.yml) | Container port (`8790`), mounted config/data/logs volumes, GPU access |
| `~/.omp/agent/models.yml` (host) | oh-my-pi provider URL, `X-LLM-Gateway-Source: omp` header, `compat.supportsReasoningEffort`, and model list |

### Thinking / reasoning precedence

Thinking can be configured at 4 layers (earliest explicit value wins; details in [docs/configuration.md](docs/configuration.md#workload-headers-and-thinking-default)):

1. **Client request** — explicit `reasoning_effort` or `think` sent by the client. In OMP `models.yml`, `compat.supportsReasoningEffort: false` omits it so the gateway default applies (set `true` to control effort per session in OMP). Note: OMP `config.yml`'s `hideThinkingBlock: true` only hides the UI block; it does not disable reasoning.
2. **Gateway default** — for `X-LLM-Gateway-Source: omp` on Strata `qwen4-*`, defaults `reasoning_effort` to `"low"` when neither `reasoning_effort` nor `think` is provided; translates Web UI `think: false` to Strata `reasoning_effort: "off"` or llama.cpp `chat_template_kwargs`.
3. **Engine default** — Strata (`scripts/engines.ps1`) does not force a reasoning level, so requests without `reasoning_effort` fall back to Strata's default (deep reasoning on Qwen4).
4. **Model template** — the model's chat template interprets `reasoning_effort` (`off` / `low` / `medium` / `high`); non-thinking models ignore it.

## Quick start

Needs [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), and optionally
[Strata](https://github.com/Niko1221/Strata) / CUDA [llama.cpp](https://github.com/ggml-org/llama.cpp/releases).

```bash
cp .env.example .env                 # machine-specific paths, binaries, API key
cp config.example.json config.json   # model profiles; refers to .env as ${NAME}
docker compose up -d                 # or: uv run llm-gateway  -> http://127.0.0.1:8790
```

For Qwen4 external profiles, start the host engine first:

```powershell
scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-256k-strata
```

## What it does

- **One endpoint, many clients:** OpenAI Chat (`/v1/chat/completions`), Anthropic Messages (`/v1/messages`), and OpenAI Responses (`/v1/responses`), all streaming with tool calls and auto-compaction.
- **One GPU, scheduled:** Queues requests instead of failing; shares compatible loads; protects active agent leases and OMP sessions from background jobs.
- **Web UI (desktop + phone):** Chat, Agent, API, and Models pages with live CPU/RAM/GPU/VRAM, GPU queue, OMP protection status, and recent latency table under **Resources**.
- **Coding agent:** Claude Code-style harness running locally (`uv run llm-agent`) or in per-task Kubernetes pods.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/models` | Profiles with `context_length` and `active` |
| POST | `/v1/chat/completions` | OpenAI chat (stream, tools; extra field `think`) |
| POST | `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages (Claude Code) |
| POST | `/v1/responses` | OpenAI Responses (Codex), stateless |
| POST | `/v1/async/chat/completions` | Persistent background job queue (`GET /v1/jobs/{id}`, `/v1/jobs/stats`) |
| GET | `/api/status` | Loaded model, GPU queue, OMP protection, recent latency, CPU/RAM/GPU/VRAM |
| GET | `/api/latency` | Latest 300 replies' queue/prefill/TTFT/answer latency, decode tok/s, and cached tokens (persisted 7 days in `jobs.db`; HTML view at `/latency`) |
| GET | `/api/speed?days=7` | Historical per-model real-use speed stats from `jobs.db` |
| POST | `/api/activate`, `/api/unload` | Preload a model or release the GPU (`?force=true` stops immediately) |

## Docs

- **[Configuration, external engines & client setup](docs/configuration.md)** — `.env`, `config.json`, `scripts/engines.ps1`, workload headers, thinking defaults, `/api/latency` fields, and Claude Code / Codex / oh-my-pi snippets.
- **[Models & benchmarks](docs/models.md)** — Model ID naming, measured speeds on RTX 3060 12 GB, Qwen4 long-context behavior, and agent model selection.
- **[Async jobs & OMP session protection](docs/async-jobs.md)** — Priorities, retries, dead letters, `omp_grace_s`, and `omp_max_defer_s`.
- **[Coding agent](docs/agent.md)** & **[Agent evaluation](docs/agent-eval.md)** — Harness architecture, Kubernetes pods, and benchmark tasks.

## Scripts

| Command | Purpose |
|---|---|
| `uv run llm-agent` | Terminal coding agent (`-p "task"`, `--resume <id>`, `/help`) |
| `scripts\engines.ps1 start\|stop\|status [id]` | Manage host Strata / Qwen4 `llama-server` engines |
| `uv run python scripts/measure.py --write config.json [ids]` | Benchmark models and write speeds to `config.json` |
| `uv run --group dev pytest` | Run test suite |

## License

[MIT](LICENSE). Built with **Claude Code**, **Antigravity**, and **Codex**.
