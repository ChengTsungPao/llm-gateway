# Configuration and tuning

## `.env`: values that belong to this machine

Model folders, binaries, the project folder, the Kubernetes context and the API key live in `.env`
(not committed; `.env.example` lists every variable). `config.json` refers to them as `${NAME}` or
`${NAME:-default}`, e.g. `"server_binary": "${LLAMA_SERVER}"`. Real environment variables win over
`.env`; a missing variable without a default stops the gateway with a message naming it.

## `config.json`

Not committed either; `config.example.json` is the template.

| Key | Meaning |
|---|---|
| `server.host` / `server.port` | Bind address. `127.0.0.1` = this machine only; `0.0.0.0` = reachable from your LAN / Tailscale (e.g. a phone). |
| `server.auto_compact` | Summarize older messages when a conversation outgrows the context (default `true`). |
| `server.api_key` | If set, every `/api` and `/v1` call needs `Authorization: Bearer <key>` (or `x-api-key`). Set one before exposing the gateway beyond your own machine. |
| `ollama.url` | Ollama server. |
| `ollama.pinned` | Ollama models that are never unloaded (e.g. an embedding model another service uses). |
| `llamacpp.server_binary` / `port` / `startup_timeout_s` / `log_dir` | The managed `llama-server`: binary, local port, load timeout, log folder. |
| `agent.sandbox` | `local`: agents run in the gateway and act on this computer. `k8s`: each agent runs in its own Kubernetes pod and only sees its own folder ([details](agent.md#pods-agentsandbox-k8s)). |
| `agent.k8s.*` | `agents_dir` (host folder; agent `<id>` gets `<agents_dir>/<id>/` at `/agent`), `namespace`, `image`, `kube_context`, `cpu` / `memory` per pod, `gateway_url`, `host_mount_prefix`. |
| `agent.workspaces` / `agent.default_workspace` | Local sandbox: folders the web agent may use, and the empty folder new tasks start in. |
| `agent.data_dir` | Saved sessions, user-wide `AGENTS.md` and `skills/` (default `data`). |
| `agent.default_mode` | `plan`, `default`, `accept_edits` or `bypass` ([safety model](agent.md#6-safety-model)). |
| `agent.max_steps` | Model calls per agent turn before it stops and asks you to continue. |
| `agent.max_running` | Agent tasks running at the same time (default 1). |
| `agent.hooks`, `agent.mcp_servers` | Shell hooks and MCP servers for the agent ([examples](agent.md#7-extending-it)). |
| `jobs.max_attempts`, `backoff_base_s`, `backoff_cap_s`, `timeout_s` | Async job retry/backoff and execution timeout settings ([docs/async-jobs.md](async-jobs.md)). |
| `jobs.omp_grace_s` | Seconds to keep deferring `normal` / `idle_only` async jobs after an `omp` request finishes (default `600`; `0` disables). |
| `jobs.omp_max_defer_s` | Maximum seconds an async job may be deferred by OMP protection before running anyway (default `1800`). |

Each entry in `profiles`:

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Used as `model` in API calls. |
| `name` | yes | Display name. |
| `backend` | yes | `ollama`, `llamacpp` or `external` (see below). |
| `context` | yes | Context window to load the model with (tokens). |
| `model` | ollama | Ollama tag, e.g. `qwen3:8b`. External: the model name the engine expects. |
| `url`, `engine` | external | The engine's base URL, and `strata`, `llamacpp` or `openai` (how `think` is passed on). |
| `model_path` | llamacpp | GGUF file. |
| `args` | no | Extra `llama-server` flags, e.g. `["-ngl","99","-ncmoe","12"]`. |
| `tools` | no | `true`: recommended for agent work, listed first in the Agent menu (every model is offered; see the README for how models are chosen). |
| `placement` | no | `gpu` or `gpu+cpu`, shown as a tag. |
| `max_context`, `type`, `size_gb`, `notes`, `quant`, `bits`, `params_b` | no | Shown in the UI. `bits` = file size × 8 ÷ parameters (includes unquantized parts, so above the nominal bits). |
| `speed_tps`, `speed_zh_tps` | no | Measured tok/s on an English coding and a Chinese chat prompt (`scripts/measure.py --write config.json`). |

## External engines

An `external` profile points at an engine the gateway does not start or stop. It must already serve an
OpenAI-compatible API at `url`; the gateway checks it on load, clears Ollama's models off the GPU, and
forwards requests to it. Use it for engines that run on the Windows host while the gateway runs in Docker
(a Linux container cannot start Windows programs), such as [Strata](https://github.com/Niko1221/Strata) or
a newer `llama-server`.

```powershell
scripts\engines.ps1 start qwen4-35b-a3b-compact-32k-strata    # Strata, Qwen4-35B-A3B Compact (port 8080)
scripts\engines.ps1 start qwen4-35b-a3b-iq3xxs-32k-strata     # Strata, UD-IQ3_XXS GGUF (port 8080)
scripts\engines.ps1 start qwen4-35b-a3b-iq3xxs-32k-llamacpp   # llama.cpp, the same GGUF and settings (port 8793)
scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-32k-strata      # the same two for UD-IQ4_XS (QWEN4_GGUF_IQ4XS)
scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-32k-llamacpp
scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-128k-strata     # 64k, 128k, 256k: the same Strata profile, longer context
scripts\engines.ps1 stop                           # before using an Ollama profile again
```

`start` stops the other engine first, so only one holds the GPU. The gateway cannot stop an external
engine: stop it before loading an Ollama or `llamacpp` profile, or both share the GPU and the second
spills into system RAM. Strata refuses requests addressed to `host.docker.internal` (DNS rebinding
protection); the script allows that name with `STRATA_ALLOWED_HOSTS` and Strata still listens on
127.0.0.1 only.

- **One model id, many contexts.** The 32K–256K Strata profiles of one GGUF share Strata's model id, so
  the gateway also checks the context Strata was started with and refuses a profile when it is shorter;
  run that profile's `start` command to restart Strata with the right one.
- **Stop Strata with the script** (`engines.ps1 stop`, which runs `strata launch --stop`). Stopping only
  the engine process lets Strata's manager start a new 32K engine, which then shares the GPU with the next one.
- **The first request after a start is slow:** Strata's expert cache is empty (12.9 instead of 59 tok/s
  until one full answer has warmed it up). `scripts/measure.py` warms up with a full answer for this reason.
- **Memory limits.** The script starts Strata with RAM and VRAM budgets; 128K with no limits froze
  a 32 GB PC. It also passes `--cache-ram 0` to `llama-server`, whose default keeps 8 GB of RAM for a prompt cache.

`Qwen/Qwen4-35B-A3B-FP8` has no profile: FP8 safetensors need an engine such as vLLM and about 35 GB of
GPU memory; neither Strata nor llama.cpp loads them.

## Workload headers and thinking default

Clients can tag requests with `X-LLM-Gateway-Source` (`chat`, `agent`, `omp`, or `api` by default):

- **Queue priority (`manager.py`):** `chat` (0) → `agent` / `omp` (1) → `api` (2) → `admin` (3).
- **OMP session protection:** `X-LLM-Gateway-Source: omp` activates the async-job grace window
  (`jobs.omp_grace_s` / `jobs.omp_max_defer_s`; see [docs/async-jobs.md](async-jobs.md#omp-session-protection)).
- **Thinking default for OMP on Strata Qwen4:** when `source == "omp"` calls a Strata `qwen4-*` profile
  via `/v1/chat/completions`, the gateway defaults `reasoning_effort` to `"low"` **only if** the request
  does not already specify `reasoning_effort` or `think`. Explicit client settings always win.
- **4-layer thinking precedence:**
  1. **Client (`~/.omp/agent/models.yml`, Web UI, API):** explicit `reasoning_effort` or `think`. With
     `compat.supportsReasoningEffort: false`, OMP omits `reasoning_effort` and lets the gateway default
     apply (`config.yml`'s `hideThinkingBlock: true` only hides the display, not generation).
  2. **Gateway (`server.py` / `backends.py`):** applies the OMP Strata `qwen4-*` `"low"` default when
     unspecified, and maps `think: false` to Strata `reasoning_effort: "off"` or llama.cpp
     `chat_template_kwargs` (`enable_thinking: false`, `reasoning_effort: "off"`).
  3. **Engine (`scripts/engines.ps1` / Strata):** no fixed reasoning flag is passed at launch, so
     unspecified requests use the engine's default.
  4. **Model chat template:** applies the requested effort (`off` / `low` / `medium` / `high`), or
     ignores it on non-thinking models.

## Request latency and cache metrics

Every request executed through `ModelManager` is wrapped by `speed.Timed` and saved to `jobs.db`
(`request_latency`, retained for 7 days, metadata only—no prompts or completions stored). The latest
300 entries are kept ready in memory and reloaded on restart:

- `GET /latency` serves a styled table view of the latest 300 replies.
- `GET /api/latency` returns `{"recent": [...], "omp": {"active": bool, "remaining_s": float}}`.
- `GET /api/status` includes the latest 5 entries in `recent_latency` plus `omp` protection settings and countdown.

Fields recorded per request: `at`, `source`, `model`, `queue_ms`, `prefill_ms`, `ttft_ms`, `visible_ms`,
`total_ms`, `decode_tps`, `input_tokens`, `output_tokens`, `cached_tokens`, and `reasoning_tokens`.

## Client setup (Claude Code, Codex, oh-my-pi)

Claude Code (~20K) and Codex (~13K) have large system prompts and tool definitions, so use at least a
64K profile (e.g. `qwen3.5-9b-q4km-64k-ollama` or `qwen4-35b-a3b-iq4xs-256k-strata`).

```bash
# Claude Code
ANTHROPIC_BASE_URL=http://127.0.0.1:8790
ANTHROPIC_AUTH_TOKEN=local
ANTHROPIC_MODEL=qwen3.5-9b-q4km-64k-ollama
ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.5-9b-q4km-64k-ollama
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536
CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192
CLAUDE_CODE_ATTRIBUTION_HEADER=0
```

```toml
# Codex: ~/.codex/config.toml (on Windows: --sandbox danger-full-access)
model = "qwen3.5-9b-q4km-64k-ollama"
model_provider = "llmgw"
model_context_window = 65536
[model_providers.llmgw]
name = "llm-gateway"
base_url = "http://127.0.0.1:8790/v1"
wire_api = "responses"
```

```yaml
# oh-my-pi: ~/.omp/agent/models.yml
providers:
  llm-gateway:
    baseUrl: http://127.0.0.1:8790/v1
    api: openai-completions
    auth: none
    headers:
      X-LLM-Gateway-Source: omp
    compat: {supportsDeveloperRole: false, supportsReasoningEffort: false}
    models: [{id: qwen4-35b-a3b-iq4xs-256k-strata, contextWindow: 262144}]
```

## Where the models come from

- Ollama profiles use the Ollama tag shown in the UI.
- llama.cpp profiles load GGUF files directly. Most are the blobs of Ollama tags (`gemma4:26b-a4b-it-qat`, `gpt-oss:20b`, `qwen3.6:35b-a3b`, `qwen3:14b`, `qwen3:0.6b` as a draft model). Muse is an Unsloth UD-IQ2_XXS GGUF.
- `gemma4-12b-qat-mtp-8k-ollama` is a local Ollama model: Gemma 4 12B QAT weights plus Gemma's MTP draft model.

## What changes the speed

- **Free GPU memory.** Desktop apps use it too, and a pinned embedding model takes ~0.6 GB. A model that no longer fits spills into shared memory and gets 5–10× slower without any error.
- **Free system RAM**, for GPU+CPU models: `qwen3.6-35b-a3b-q4km-8k-llamacpp` keeps ~14 GB of experts in RAM.
- **Strata's RAM headroom.** Strata keeps 8 GiB of RAM free by default and reads the experts that do not fit
  from the SSD: on a 32 GB PC the 32K IQ4_XS profile then ran at 26.6 tok/s. `engines.ps1` sets
  `STRATA_RESIDENT_HEADROOM_GIB=1`, so every expert that is not on the GPU stays in RAM (about 67 tok/s).
  A longer context needs more RAM for the KV cache. At 256K the automatic expert cache then left some experts on
  the SSD, so `engines.ps1` sets `expert-cache=4200`, `prefill=2048` and `vram-reserve-mib=128` for the IQ4_XS 256K
  profile: 0 SSD reads and 67.5 tok/s on an RTX 3060 with bge-m3 loaded (2026-12-28). It needs the display on the
  integrated GPU and about 17 GB of free RAM before the start. If the display uses the same card, set
  `QWEN4_EXPERT_CACHE_256K=auto` in `.env`. Check `blob reads` in Strata's engine log: it should stay at 0.
- **Context size.** More context needs more GPU memory: MoE profiles need more expert layers on the CPU (`-ncmoe`), dense models may spill.
- **Language.** A draft model speeds up English code but can slow Chinese down.
- **Thinking.** Reasoning tokens come before the answer; with a low `max_tokens` a thinking model can return nothing.
- **Disk.** Models on a HDD load in seconds when still in the OS file cache, minutes when not.

Test machine: RTX 3060 12 GB (driver 591.59), Core i5-11400, 32 GB DDR4 RAM, Windows 11. Qwen4 GGUFs and
Strata's files on an NVMe SSD, Ollama models and the other GGUFs on a HDD. Ollama 0.40.21; Strata 0.2.33
(engine 0.1.83, CUDA 13); Qwen4 on llama.cpp uses the `llama-server` bundled with Ollama, the other
llama.cpp profiles build 11756 (CUDA), which predates Qwen4 support.

## Troubleshooting

- **A model is suddenly several times slower.** Something else holds GPU memory and the model spilled. Check `nvidia-smi` for GPU-heavy apps or leftover `llama-server` processes (the gateway refuses to start one while an old one holds its port).
- **A Qwen4 profile is refused** with "is serving …, not …" or "was started with a …-token context": the engine runs another
  GGUF or a shorter context. Run the `scripts\engines.ps1 start <profile id>` that the message names.
- **Empty answer.** A thinking model spent `max_tokens` on reasoning: raise it or send `"think": false`.
- **Ollama fails to load a model with a draft (MTP).** Not enough GPU memory for the draft: lower the profile's `context`.
- **Agent pods: `git clone` times out.** The mounted Windows folder is slow for many small files; the agent is told to clone big repositories into `/tmp` ([details](agent.md#pods-agentsandbox-k8s)).
