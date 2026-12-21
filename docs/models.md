# Models & Benchmarks (RTX 3060 12 GB)

Speeds are tokens/s through the gateway (`scripts/measure.py`) on a Chinese chat prompt and an English
coding prompt; the Models page draws them as bars, with a dashed line at 30 tok/s. **Agent** = recommended
for agent work: listed first in the Agent menu, which offers every model.

To re-measure, with the gateway running (all profiles if no id is given; `--write` stores the results in
`config.json`):

```bash
uv run python scripts/measure.py --write config.json qwen4-35b-a3b-iq4xs-32k-strata
```

Below the measured bars on the Models page, **Real use** shows the speed of the replies the gateway actually
served: the mean ± one standard deviation, a histogram, speed over time, median, p10/p90 and prompt reading
speed. Every reply's engine timings are kept in `jobs.db` for 90 days (`GET /api/speed?days=7`); only
replies of 50 tokens or more count, since a short reply's speed is mostly start-up.

## Model ID naming

Model IDs read `<model>-<quant>-<context>-<engine>`, e.g. `qwen4-35b-a3b-iq4xs-256k-strata` is Qwen4
35B-A3B with UD-IQ4_XS weights and a 256K context, served by Strata.

| Part | Values |
|---|---|
| model | family and size: `qwen4-35b-a3b`, `gemma4-12b`, `llama3.1-8b` |
| quant | `q4km` (Q4_K_M), `q40` (Q4_0), `qat` (Gemma QAT Q4_0), `mxfp4`, `iq4xs` / `iq3xxs` / `iq2xxs` (Unsloth UD), `compact` (Strata's own pack) |
| context | `4k`, `8k`, `32k`, `64k`, `128k`, `256k` |
| engine | `strata`, `llamacpp` (llama-server), or `ollama` (an Ollama model; Ollama runs it with llama.cpp) |

Extras such as `mtp` or `draft` (speculative decoding) sit before the context:
`gemma4-12b-qat-mtp-8k-ollama`, `qwen3-14b-draft-q4km-8k-llamacpp`.

## Measured speeds

| Model | Context | Engine | Runs on | Chinese | English | Agent |
|---|---|---|---|---:|---:|:---:|
| **30B and up** | | | | | | |
| Qwen4 35B-A3B UD-IQ4_XS | 32K | Strata / llama.cpp | GPU+CPU | 61.7 / 33.8 | 61.2 / 34.0 | not evaluated |
| Qwen4 35B-A3B UD-IQ4_XS | 64K / 128K / 256K | Strata | GPU+CPU | — | 67.2 / 63.9 / 56.8 | not evaluated |
| Qwen4 35B-A3B UD-IQ3_XXS | 32K | Strata / llama.cpp | GPU+CPU | 62.9 / 23.7 | 64.9 / 24.2 | not evaluated |
| Qwen4 35B-A3B Compact | 32K | Strata | GPU+CPU | 47.6 | 65.2 | not evaluated |
| Qwen3.6 35B-A3B | 8K / 32K | llama.cpp | GPU+CPU | 30.5 / 13.6 | 20.1 / 14.0 | not evaluated |
| Muse Glimmer 30B (2-bit) | 8K | llama.cpp | GPU | 22.0 | 22.1 | — |
| **14–29B** | | | | | | |
| Qwen3 14B (/ + 0.6B draft) | 8K | llama.cpp (Ollama) / llama.cpp | GPU | 34.0 / 24.6 | 33.9 / 47.2 | — |
| Gemma 4 26B-A4B QAT | 8K / 32K | llama.cpp | GPU+CPU | 45.1 / 24.0 | 45.0 / 32.4 | not evaluated |
| gpt-oss 20B (/ MoE offload) | 8K | llama.cpp (Ollama) / llama.cpp | GPU+CPU | 45.4 / 48.9 | 45.2 / 48.9 | — |
| **10–13B** | | | | | | |
| Gemma 4 12B QAT + MTP | 8K | llama.cpp (Ollama) | GPU | 46.1 | **74.4** | — |
| Gemma 4 12B (MTP) | 4K | llama.cpp (Ollama) | GPU | 49.7 | 72.9 | — |
| Gemma 4 12B QAT | 32K | llama.cpp (Ollama) | GPU | 40.4 | 40.4 | ✓ |
| Mistral Nemo 12B | 8K / 32K | llama.cpp (Ollama) | GPU | 44.8 / 20.2 | 44.7 / 20.3 | — |
| **Under 10B** | | | | | | |
| Qwen3.5 9B | 8K / 32K / 64K | llama.cpp (Ollama) | GPU | 50.0 / 49.8 / 50.9 | 49.9 / 50.3 / 51.2 | ✓ (32K, 64K) |
| Qwen3 8B | 8K / 32K | llama.cpp (Ollama) | GPU | 58.5 / 58.3 | 58.4 / 58.3 | ✓ (32K) |
| Llama 3.1 8B | 8K / 32K | llama.cpp (Ollama) | GPU | 61.8 / **63.4** | 62.4 / 63.4 | — |

Sections and order match the Models page: by size, then Qwen, Gemma and others, newer first.
Where profiles share weights, the 8K one is for fast chat and the larger one for agents (64K for
Claude Code / Codex). Larger contexts mostly cost speed on GPU+CPU models, whose extra context pushes
more expert layers to the CPU; Mistral Nemo 12B also drops at 32K. The two Qwen4 UD-IQ rows list the
same weights on Strata and on llama.cpp. The 64K–256K Strata row was measured on 2026-12-20 with an
English coding prompt (400 tokens, warmed up), not with `scripts/measure.py`, so it has no Chinese figure
yet; the other Qwen4 rows are `measure.py` results from 2026-12-17. "llama.cpp (Ollama)" means an Ollama
model, which Ollama runs with llama.cpp. Per-profile details (quantization, launch flags) are on the Models page.

## Qwen4 at long context

- **Context costs RAM, not VRAM.** Strata keeps a fixed part of the KV cache on the GPU and the rest in
  RAM, so a longer context pushes experts out of RAM, not off the GPU. Up to 128K every expert that is
  not on the GPU fits in RAM; at 256K about 1.7 GiB of experts are read from the SSD and generation is
  about 15% slower than at 32K. **128K is the fastest long-context point; 256K is used when sessions exceed 128K.**
- **Generation barely slows down with context.** Per its model card, Qwen4-35B-A3B has no full-attention
  layers: 30 of its 40 layers are Gated DeltaNet (a fixed-size state) and 10 are sparse attention that
  reads at most 2,048 past tokens per step.
- **The first read of a long prompt is the slow part.** Prefill runs at about 1,800 tok/s, so a cold
  128K prompt waits about 74 s for the first token. A request that repeats an earlier prefix reuses
  Strata's KV cache: adding 1K tokens to a 128K conversation takes about 1 s. Any change early in the
  prompt means recomputing from that point on.

## How agent models are chosen

Every model can be picked in the Agent menu. A model is marked `"tools": true` (recommended, listed
first) if it succeeds in **at least 60%** of a real-task evaluation: 6 coding tasks × 3 runs, each run
checked automatically.

| Model | Result |
|---|---|
| Gemma 4 12B QAT | 78% |
| Qwen3.5 9B | 72% |
| Qwen3 8B | 61% |
| Llama 3.1 8B | 6% |
| Mistral Nemo 12B | 6% |

The tasks, per-task results and method are in [docs/agent-eval.md](agent-eval.md). Even the best
small local model fails some tasks, so check its work.

### Why some models are chat-only

- **Below 60% in the evaluation:** Llama 3.1 8B (broken tool calls), Mistral Nemo 12B (answers without doing the task).
- **Tool calls not usable:** gpt-oss through llama.cpp returns its tool calls as text the server does not parse.
- **No room for an agent's context:** Gemma 4 12B with the MTP draft model and Muse 30B do not fit 32K on 12 GB. The draft-free Gemma 4 12B QAT (32K) is the agent version.
- **Not evaluated yet:** Gemma 4 26B and Qwen3.6 35B keep experts in system RAM (up to ~14 GB), and the run was stopped for lack of memory. Run `scripts/agent_eval.py --models gemma4-26b-a4b-qat-32k-llamacpp qwen3.6-35b-a3b-q4km-32k-llamacpp` with RAM free.
