# Upstream vLLM XPU engine

This folder runs **upstream's own** XPU image, `vllm/vllm-openai-xpu`, rather than
Intel's fork used by `scaler/`. It serves the same OpenAI-compatible API on the
same port, so it's a drop-in replacement for the other two engines here.

It's configured for **four validated models**: `gemma-4-26B-A4B-it`,
`Qwen3.8-27B`, `Qwen4-35B-A3B` and `gpt-oss-20b`. Switching between them is a
`.env` edit plus a recreate. It is also the only engine in this repo that can
load gemma-4 or Qwen4.

This page covers the engine and what every model shares. What's specific to
one model has its own page: [GEMMA_4_26B_A4B.md](GEMMA_4_26B_A4B.md),
[QWEN3_8_27B.md](QWEN3_8_27B.md) and [QWEN4_35B_A3B.md](QWEN4_35B_A3B.md).

Every measurement says which card it was taken on. The B70 runs gemma-4 about
1.3× faster than the B60 at decode, so don't compare numbers across cards. The
settings that depend on the card are in [INTEL_ARC_B60.md](../INTEL_ARC_B60.md)
and [INTEL_ARC_B70.md](../INTEL_ARC_B70.md). Where a number is a prediction
rather than a measurement, it says so.

> **One GPU, one engine.** Exactly one may run at a time — `docker compose down`
> in `vllm_xpu/` or `scaler/` before starting this one. All three deliberately
> share the Compose project name `llm` so they reuse the `hf-cache` volume, which
> is also why you must **never pass `--remove-orphans`**: in a shared project it
> deletes the other engines' containers.

**Current state**

| | |
|---|---|
| GPU | Arc Pro B70 |
| Image | `vllm/vllm-openai-xpu:v0.36.0` |
| XPU graphs | on, the default since 0.31.0 (0.16 GiB for Qwen4) |
| Model served | `Qwen4-35B-A3B`, offline MXFP4 and FP8, held at one commit because it runs Python from the model's repo — see [*Checkpoint*](QWEN4_35B_A3B.md#checkpoint) |
| Context | 950,000 |
| KV pool | 972,329 tokens = 1.02× concurrency, 4-bit, from a 6.5 GiB `VLLM_KV_CACHE_MEMORY` pin — see [*A 950,000-token context*](QWEN4_35B_A3B.md#a-950000-token-context) |
| N-gram table | 19 GiB, read from the model files on disk — see [*The n-gram table*](QWEN4_35B_A3B.md#the-n-gram-table) |
| Speculative decoding | on, Qwen4's own MTP head with 2 tokens: about 1.6× faster decode, measured with the 16-bit KV cache — see [*Speculative decoding*](QWEN4_35B_A3B.md#speculative-decoding) |
| Reasoning | on by default, at the model's own default effort, `high`; a request can change the effort or turn it off — see [*Thinking*](QWEN4_35B_A3B.md#thinking) |
| Attention | `auto`: Qwen4's own kernel, on Triton, with image input — see [*What the log shows*](QWEN4_35B_A3B.md#what-the-log-shows) |
| Per-request stats | on — `metrics` in chat and completions responses; a stream needs `include_usage` |
| `smoke.sh` | ALL PASS, with reasoning on and off |
| ⚠ Known issue | gemma-4 only: it can get stuck thinking in long coding-agent sessions and repeat itself until the token limit — see [*Known issue: thinking loops in agent sessions*](GEMMA_4_26B_A4B.md#known-issue-thinking-loops-in-agent-sessions) |

---

## Contents

- [Quick start](#quick-start)
- [Configuration — `.env`](#configuration--env)
- [The models](#the-models)
- [Switching models](#switching-models)
- [Verifying which model is live](#verifying-which-model-is-live)
- [Reasoning / thinking](#reasoning--thinking)
- [Model names and clients](#model-names-and-clients)
- [`bench.sh` and `smoke.sh`](#benchsh-and-smokesh)
- [Per-request stats — TTFT and tok/s](#per-request-stats--ttft-and-toks)
- [Performance](#performance)
- [Why it is configured this way](#why-it-is-configured-this-way)
- [Shared project and volumes](#shared-project-and-volumes)
- [Troubleshooting](#troubleshooting)
- [Open questions](#open-questions)

Other pages in this folder:

- [GEMMA_4_26B_A4B.md](GEMMA_4_26B_A4B.md): gemma-4's checkpoint, context, prefill, Intel attention, draft
  model, prefix cache and the known thinking-loop issue
- [QWEN3_8_27B.md](QWEN3_8_27B.md): Qwen3.8's checkpoint, Intel attention with images, MTP with
  an FP8 output layer, and the web addresses it can make up
- [QWEN4_35B_A3B.md](QWEN4_35B_A3B.md): Qwen4's checkpoint, its n-gram table, the Python it runs
  from the model repo, and MTP
- [chat_templates/CHAT_TEMPLATES.md](chat_templates/CHAT_TEMPLATES.md): edited chat templates, such as
  Qwen3.8's that accepts several system messages

---

## Quick start

```bash
cd vllm_openai_xpu
docker compose up -d
cd ..                                   # the scripts live at the repo root
./smoke.sh        # correctness: served, content, reasoning, tool-calling
./bench.sh 400    # speed: TTFT and tok/s
```

Cold boot is ~2.5 min. `/v1/models` starts answering **before** generation is
ready, so trust `smoke.sh` over the first `200`.

### Applying a `.env` change

A plain `docker compose up -d` applies it: Compose recreates the container
whenever any filled-in setting changes, even by one byte. Two things do **not**
pick up an edit: `docker compose restart`, which keeps the old settings, and an
`export`ed shell variable, which beats `.env` until you `unset` it. Use
`--force-recreate` only for a fresh container with the same settings, for
example to empty the prefix cache.

---

## Configuration — `.env`

`compose.yaml` takes its settings from `.env` in this folder: the model ones
below and the ones for your host under *Host settings*, so you never edit the
compose file. Copy the template and edit:

```bash
[ -f .env ] || cp .env.example .env    # never clobber an existing .env
```

The template has Qwen4-35B-A3B turned on, sized for the B70. Its first start
downloads about 41 GB, and it runs Python from the model's repo
([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#it-runs-python-from-the-model-repo)). On a
B60, turn on the gpt-oss or gemma-4 block instead.

`.env` is gitignored; `.env.example` documents every variable. Each model block
in it sets all of the variables below, because they belong together. `!` marks
the ones whose wrong value breaks the boot or quietly makes things worse.

| Variable | What it sets |
|----------|--------------|
| `VLLM_MODEL` | Hugging Face repo ID, or a local folder inside the container |
| `VLLM_MODEL_REVISION` | Which version of that repo to load: a branch, tag or commit. `main` (default) is the newest upload, checked at every boot. Qwen4's block names one commit, because its Python files run at boot ([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#checkpoint)). A commit exists only in its own repo, so the other blocks set `main` |
| `VLLM_SERVED_MODEL_NAME` | The id clients call it by — see *Model names and clients* |
| `VLLM_REASONING_PARSER` | Model-family specific; wrong value = empty reasoning, **not** a crash |
| `VLLM_TOOL_CALL_PARSER` | Model-family specific, same quiet failure mode |
| `VLLM_MAX_MODEL_LEN` **!** | Context window; must fit VRAM after weights |
| `VLLM_KV_CACHE_MEMORY` **!** | KV pool in **absolute bytes**; overrides util, skips profiling, and OOMs rather than shrinking |
| `VLLM_KV_CACHE_DTYPE` | How the KV cache is stored. `auto` (default) keeps the model's own 16-bit format. Qwen4's block sets `nvfp4`, a 4-bit format it was trained for, which holds about 3.6 times as many tokens in the same memory ([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#a-950000-token-context)). Not tested with the other models |
| `VLLM_INDEXER_KV_DTYPE` | The format of the index Qwen4's full-attention layers keep next to the cache: `fp8` in Qwen4's block, `auto` (default) in the others |
| `VLLM_EAGER_FLAG` **!** | `--enforce-eager` (required by gpt-oss's 8.0 GiB B60 pin) or `--no-enforce-eager` (gemma-4 and both Qwen models, measured fine). Passed whole — `--enforce-eager=False` does not parse |
| `VLLM_DEFAULT_CHAT_TEMPLATE_KWARGS` | Server-side chat-template defaults. The gemma-4 block sets `{"enable_thinking":true}`, which turns reasoning on for every request; `null` leaves it to each request. Qwen3.8's block writes out `{"reasoning_effort":"xhigh"}`, its template's own default, so it's easy to change to `medium` or `low`. Qwen4's sets `null`: with an effort set here, a request that turns thinking off could fail ([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#thinking)) |
| `VLLM_CHAT_TEMPLATE` | A chat template to use instead of the model's own, as a path inside the container. Empty (default) keeps the model's. Qwen3.8's block points it at an edited copy in `chat_templates/` that merges several system messages into one ([CHAT_TEMPLATES.md](chat_templates/CHAT_TEMPLATES.md)). Must be empty for Qwen4, which answers 400 while a template is set |
| `VLLM_ATTN_BACKEND` | `auto` (default) lets vLLM choose. For gemma-4 that is Triton for steps with image tokens and Intel's kernel otherwise. `FLASH_ATTN` puts everything on Intel's kernel — see [*Intel attention for gemma-4*](GEMMA_4_26B_A4B.md#intel-attention-for-gemma-4) |
| `VLLM_TEXT_ONLY_FLAG` | `--no-language-model-only` (default) or `--language-model-only`, which turns image input off and gives gemma-4 about 5% more KV pool. Passed whole, like `VLLM_EAGER_FLAG` |
| `VLLM_SPECULATIVE_CONFIG` | Speculative decoding as JSON; `null` (default) is off. The gemma-4 block names Google's draft model with 3 draft tokens ([GEMMA_4_26B_A4B.md](GEMMA_4_26B_A4B.md#faster-decode-with-a-draft-model)). Qwen3.8's block uses the MTP head its checkpoint ships, `{"method":"mtp","num_speculative_tokens":3}` ([QWEN3_8_27B.md](QWEN3_8_27B.md#faster-decode-mtp-and-an-fp8-output-layer)), and Qwen4's does the same with 2 tokens ([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#speculative-decoding)). Each draft fits only its own model, so gpt-oss's block sets `null` |
| `VLLM_QUANTIZATION_CONFIG` | Layers to quantize as the checkpoint loads, as JSON; `None` (default) is off, and `null` doesn't parse. Qwen3.8's block converts its output layer to FP8 ([QWEN3_8_27B.md](QWEN3_8_27B.md#faster-decode-mtp-and-an-fp8-output-layer)); the value holds a `$`, so `.env` keeps it in single quotes. The other blocks set `None` |
| `VLLM_MAX_NUM_SEQS` | Most requests at once; 256 (default) is vLLM's own. Qwen3.8's block sets 128, because graph capture needs one linear-attention state block per request and its KV setting holds only 154. Qwen4's sets 32, the value it was tested with |
| `VLLM_ENGRAM_CONFIG` **!** | Where Qwen4 keeps its 19 GiB n-gram table, as JSON. `{"disk_offload":true}` reads it from the model files; `None` (default) puts it in host RAM. Every other model needs `None` and refuses to boot with a value set ([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#the-n-gram-table)) |
| `VLLM_REMOTE_CODE_FLAG` **!** | `--no-trust-remote-code` (default) or `--trust-remote-code`, which runs the Python files in the model's repo. Only Qwen4 needs it ([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#it-runs-python-from-the-model-repo)). Passed whole, like `VLLM_EAGER_FLAG` |

> **Switch a whole block at once.** `VLLM_KV_CACHE_MEMORY` is sized for one
> model's weights on one card, and the boot fails rather than shrinking it: on
> a B60, gemma-4's weights plus gpt-oss's KV value don't fit. Use the value for
> your card; each card file lists them.

### Host settings

These stay the same whichever model runs. Leave them commented and you get the
defaults.

| Variable | Default | What it sets |
|----------|---------|--------------|
| `VLLM_IMAGE` | the pinned `vllm/vllm-openai-xpu` tag | The image. A value in `.env` keeps you on it after the repo moves on, so leave it commented unless you're testing another version |
| `VLLM_HOST_PORT` | `8000` | The host side of the port. `192.168.x.x:8000` listens on your LAN address only; clients on this host, `smoke.sh` and `bench.sh` then need that address too (`VLLM_ENDPOINT`) |
| `VLLM_RESTART` | `no` | Docker's restart policy. `no` stops a forgotten engine from coming back and fighting another for the GPU; `unless-stopped` suits the one you keep running, and brings it back after a reboot or a Docker upgrade |
| `RENDER_GID`, `VIDEO_GID` | `992`, `44` | The host's `render` and `video` group IDs; see *Device passthrough* |
| `VLLM_NO_USAGE_STATS` | `1` | `1` stops vLLM's usage reports; `0` turns them on. See below |

**What the engine sends out.** By default vLLM reports your hardware, its version
and some engine settings to `stats.vllm.ai` at every boot and every 10 minutes.
No prompts are in it. Compose turns that off. What remains is Hugging Face:
vLLM checks there for the model files at boot, and downloads them the first
time. With the reports off, a boot of 0.36.0 made no connection to the report
server (measured on 2026-12-26).

---

## The models

| | gpt-oss-20b | gemma-4-26B-A4B-it (int4) | Qwen3.8-27B (int4) | Qwen4-35B-A3B (MXFP4 and FP8) |
|---|---|---|---|---|
| type | MoE | MoE | dense, with linear-attention layers | MoE, with linear-attention layers |
| weights on device | 12.87 GiB | 15.76 GiB (`adeepv`) | 17.56 GiB, 18.28 with MTP and an FP8 output layer | 20.86 GiB, 21.74 with MTP |
| max context | 131,072 | 262,144 on the B70; 131,072 on the B60 (ceiling 162,496 at its 4.25 GiB pin) | 200,000 on the B70 (262,144 native) | 950,000 on the B70 with a 4-bit KV cache (1,048,576 native) |
| reasoning | always on, no off switch | opt-in per request | on by default, a request can turn it off | on by default, a request can turn it off |
| large cold prompts | linear, fine | **quadratic on Triton — see warning**; fast with Intel attention | fast with Intel attention, slow on Triton | fast, 2.6× Qwen3.8 |
| image input | no | yes, also with Intel attention | yes, also with Intel attention | yes |
| decode on the B70 | not measured | 137–156 tok/s with Intel attention and the draft model, 86 without the draft | 32.9 tok/s with Intel attention, 65.8 with MTP and an FP8 output layer | 106 tok/s with MTP; with a 16-bit KV cache 111, and 70 without MTP |

The decode figures come from different test scripts, so compare them loosely.
The one same-script comparison is Qwen3.8 against Qwen4: 59.9 against 106
tok/s ([*Measured against Qwen3.8-27B*](QWEN4_35B_A3B.md#measured-against-qwen38-27b)).

Each card's measurements are in its card file:
[B60](../INTEL_ARC_B60.md#measured-results) and
[B70](../INTEL_ARC_B70.md#measured-gemma-4-on-the-upstream-engine). gemma-4
has the highest decode figure on the B70; with Intel attention it reads a
24k-token prompt in 4.2 s there and still takes images. Qwen4 is the newest and
comes second. Qwen3.8-27B decodes at well under half gemma-4's rate. The details
are in [GEMMA_4_26B_A4B.md](GEMMA_4_26B_A4B.md), [QWEN3_8_27B.md](QWEN3_8_27B.md)
and [QWEN4_35B_A3B.md](QWEN4_35B_A3B.md). On the B60, gpt-oss decoded at 83.2 tok/s.

> ⚠ **`bench.sh` counts stream chunks, not tokens.** With reasoning on, gemma-4
> packs 1.15 tokens per chunk, so `bench.sh` reads about 15% low. For true
> rates, use the usage chunk (`stream_options.include_usage`) or the `metrics`
> object — see *Per-request stats*. gpt-oss always reasons, so its 83.2 is a
> chunk count too and understated by an unknown amount.

---

## Switching models

### Temporary — shell overrides

Shell variables beat `.env`, so this reverts by itself and edits nothing. To run
gpt-oss-20b while `.env` is configured for another model, **paste the whole
block** — a shell variable only wins for the variables you actually name, so
every value `.env` sets for that model has to be overridden here. That includes
the ones only one model uses: gpt-oss refuses to boot with the
`VLLM_ENGRAM_CONFIG` that Qwen4's block sets:

```bash
cd vllm_openai_xpu
docker compose down

VLLM_MODEL=openai/gpt-oss-20b \
VLLM_MODEL_REVISION=main \
VLLM_SERVED_MODEL_NAME=gpt-oss-20b \
VLLM_REASONING_PARSER=openai_gptoss \
VLLM_TOOL_CALL_PARSER=openai \
VLLM_MAX_MODEL_LEN=131072 \
VLLM_KV_CACHE_MEMORY=8603448832 \
VLLM_KV_CACHE_DTYPE=auto \
VLLM_INDEXER_KV_DTYPE=auto \
VLLM_EAGER_FLAG=--enforce-eager \
VLLM_DEFAULT_CHAT_TEMPLATE_KWARGS=null \
VLLM_CHAT_TEMPLATE= \
VLLM_ATTN_BACKEND=auto \
VLLM_TEXT_ONLY_FLAG=--no-language-model-only \
VLLM_SPECULATIVE_CONFIG=null \
VLLM_QUANTIZATION_CONFIG=None \
VLLM_MAX_NUM_SEQS=256 \
VLLM_ENGRAM_CONFIG=None \
VLLM_REMOTE_CODE_FLAG=--no-trust-remote-code \
docker compose up -d
```

The same for Qwen3.8-27B on the B70, with MTP and the output layer converted
to FP8 as it loads
([QWEN3_8_27B.md](QWEN3_8_27B.md#faster-decode-mtp-and-an-fp8-output-layer)).
To run it without speculative decoding, set `VLLM_SPECULATIVE_CONFIG` to `null`
and `VLLM_QUANTIZATION_CONFIG` to `None`:

```bash
cd vllm_openai_xpu
docker compose down

VLLM_MODEL=RedHatAI/Qwen3.8-27B-INT4 \
VLLM_MODEL_REVISION=main \
VLLM_SERVED_MODEL_NAME=qwen3.8-27b \
VLLM_REASONING_PARSER=qwen3 \
VLLM_TOOL_CALL_PARSER=qwen3_coder \
VLLM_MAX_MODEL_LEN=200000 \
VLLM_KV_CACHE_MEMORY=8603448832 \
VLLM_KV_CACHE_DTYPE=auto \
VLLM_INDEXER_KV_DTYPE=auto \
VLLM_EAGER_FLAG=--no-enforce-eager \
VLLM_DEFAULT_CHAT_TEMPLATE_KWARGS='{"reasoning_effort":"xhigh"}' \
VLLM_CHAT_TEMPLATE=/opt/chat-templates/qwen3_8_merge_system.jinja \
VLLM_ATTN_BACKEND=FLASH_ATTN \
VLLM_TEXT_ONLY_FLAG=--no-language-model-only \
VLLM_MAX_NUM_SEQS=128 \
VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":3}' \
VLLM_QUANTIZATION_CONFIG='{"targets":{"re:.*lm_head$":{"weight":"fp8_per_channel_static","activation":null}}}' \
VLLM_ENGRAM_CONFIG=None \
VLLM_REMOTE_CODE_FLAG=--no-trust-remote-code \
docker compose up -d
```

And Qwen4-35B-A3B on the B70, with MTP. The first start downloads about 41 GB,
and it runs Python from the model's repo
([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#it-runs-python-from-the-model-repo)):

```bash
cd vllm_openai_xpu
docker compose down

VLLM_MODEL=RedHatAI/Qwen4-35B-A3B-MXFP4xFP8 \
VLLM_MODEL_REVISION=13888cda94277889a5c60ac5a555e91f782bf06c \
VLLM_SERVED_MODEL_NAME=qwen4-35b-a3b \
VLLM_REASONING_PARSER=qwen4 \
VLLM_TOOL_CALL_PARSER=qwen4 \
VLLM_MAX_MODEL_LEN=950000 \
VLLM_KV_CACHE_MEMORY=6979321856 \
VLLM_KV_CACHE_DTYPE=nvfp4 \
VLLM_INDEXER_KV_DTYPE=fp8 \
VLLM_EAGER_FLAG=--no-enforce-eager \
VLLM_DEFAULT_CHAT_TEMPLATE_KWARGS=null \
VLLM_CHAT_TEMPLATE= \
VLLM_ATTN_BACKEND=auto \
VLLM_TEXT_ONLY_FLAG=--no-language-model-only \
VLLM_MAX_NUM_SEQS=32 \
VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"revision":"13888cda94277889a5c60ac5a555e91f782bf06c"}' \
VLLM_QUANTIZATION_CONFIG=None \
VLLM_ENGRAM_CONFIG='{"disk_offload":true}' \
VLLM_REMOTE_CODE_FLAG=--trust-remote-code \
docker compose up -d
```

Confirm it took over before trusting it:

```bash
cd .. && ./smoke.sh          # should report the new id -> its checkpoint
```

The gpt-oss KV value is the B60's. gpt-oss has no B70 value yet; the B60 one
should boot there but leaves memory unused (inferred). On the B60, leaving out
`VLLM_EAGER_FLAG=--enforce-eager` makes the gpt-oss boot fail, and leaving out
its KV value roughly halves the pool.

The served name changes with the model, so update your client's model mapping
too — see *Model names and clients*.

### Back to whatever `.env` says

```bash
docker compose down
docker compose up -d
```

No variables. If you used `export` rather than a one-line prefix, the old values
are still in your shell and will silently win:

```bash
env | grep ^VLLM_     # expect no output
```

Clear them with `unset`, or just open a new terminal.

### Permanent — edit `.env`

Comment out the active model block in `.env` and uncomment another, then
`docker compose up -d`. `.env.example` ships all four blocks ready to swap,
and each one sets every model-specific variable.

---

## Verifying which model is live

The model id is a configured label, not proof of what loaded. `root` always
reports the real checkpoint:

```bash
curl -s localhost:8000/v1/models \
  | python3 -c 'import sys,json;[print(m["id"],"->",m["root"]) for m in json.load(sys.stdin)["data"]]'
```

It also reports `max_model_len`, the context that's actually live; `.env`
only says what the next container will get. Expected in the container log:

| model | log line |
|---|---|
| gpt-oss-20b | `Model loading took 12.87 GiB` |
| gemma-4 | `Model loading took 15.76 GiB`, or 14.69 GiB with Intel attention, or 15.47 GiB with Intel attention and the draft model, or 16.55 GiB with images on as well |
| Qwen3.8-27B | `Model loading took 17.56 GiB`, or 18.28 GiB with MTP and the FP8 output layer |
| Qwen4-35B-A3B | `Model loading took 20.86 GiB`, or 21.74 GiB with MTP |

The pool size comes next, as `XPU KV cache size: … tokens, Maximum concurrency
for … tokens per request: …x`. It depends on the card and the KV setting: on
the B70, gemma-4 with Intel attention, the draft model and images on shows
393,915 tokens and 3.01× at the 11.0 GiB setting.

For gemma-4 the log should also show the int4 kernels in use:

```
Using XPUwNa16LinearKernel for CompressedTensorsWNA16
Using CompressedTensorsWNA16MoEMethod
Using 'XPU' WNA16 MoE backend.
Using XPUExpertsWNA16
```

---

## Reasoning / thinking

vLLM puts the trace in **`message.reasoning`** (`delta.reasoning` when
streaming), **never `reasoning_content`**. A client that reads
`reasoning_content` sees nothing and looks like a broken parser.

- **gpt-oss-20b** always reasons; there's no off switch.
- **gemma-4** reasons only when asked. A request turns it on with
  `"chat_template_kwargs": {"enable_thinking": true}`. The gemma-4 block in
  `.env.example` turns it on for every request with
  `VLLM_DEFAULT_CHAT_TEMPLATE_KWARGS={"enable_thinking":true}`, and a request
  can still turn it off. The compose default, `null`, adds nothing (not `{}`:
  a brace inside `${VAR:-default}` breaks Compose).
- **Qwen3.8-27B** and **Qwen4-35B-A3B** think by default. A request turns it off
  with `"chat_template_kwargs": {"enable_thinking": false}`.

### What reasoning actually costs

**Not decode speed, but tokens.** On the B60, one word problem took 433 tokens
in 7.8 s with thinking off and 1,033 tokens in 19.4 s with it on: 56.2 against
53.7 tok/s, and the same correct answer. Reasoning is worth it only for the
requests that need it. For finer control than on/off, route `enable_thinking`
per client at the gateway.

**Capping the thinking.** `enable_thinking` is on or off; gemma-4's template
has nothing in between. Since 0.30.0, vLLM has a per-request cap,
`thinking_token_budget`, which works on gemma-4 with just the `gemma4`
reasoning parser. Measured: a budget of 64 gives exactly 64 reasoning tokens
and then the answer. The server has no default for it, so each request has to
send it.

### ⚠ Never use `max_tokens` as a thinking cap

Reasoning uses up `max_tokens` **first**. If it runs out mid-trace you get
`finish_reason: length` and **no answer at all**. Measured: a prompt with no
clean solution burned 6,000 tokens over 133 seconds and returned nothing. With
reasoning on, allow 1,500+ tokens for ordinary work, or cap the thinking with
`thinking_token_budget` instead.

---

## Model names and clients

Each model is served under its own name: `gpt-oss-20b`, `gemma-4-26b-a4b`,
`qwen3.8-27b` and `qwen4-35b-a3b`, set by `VLLM_SERVED_MODEL_NAME`. Don't reuse one name to hide a
swap. The models behave very differently (gemma-4 on Triton takes minutes over
a large cold prompt that gpt-oss reads in seconds), and a fixed name makes that
look like a gateway fault. A swap means updating the client's model mapping,
and until then the client gets a `404`. `smoke.sh` prints which name maps to
which checkpoint.

The endpoint is OpenAI-compatible and **unauthenticated** — see *Firewall* in
the [top-level README](../README.md). Any AI gateway works; point it at
`http://<host>:8000/v1`. Two things break quietly: a client reading
`reasoning_content` instead of `reasoning`, and a gateway that doesn't pass
`chat_template_kwargs` when you rely on it to turn gemma-4's thinking on or off.

---

## `bench.sh` and `smoke.sh`

Both live at the repo root and work against any engine. Two conveniences matter
here:

- **`MODEL` is auto-detected** from `/v1/models` when unset, so neither script
  needs editing across a model swap. The output labels which path was used
  (`auto-detected` vs `explicit`).
- **`THINKING` is tri-state**, which is what makes the deployed reasoning default
  observable:

| `THINKING` | sends | asserts / reports |
|---|---|---|
| `auto` (default) | nothing | whatever the **server** default does |
| `1` | `enable_thinking: true` | a reasoning trace comes back |
| `0` | `enable_thinking: false` | reasoning is **suppressed** (`smoke.sh` inverts the check) |

```bash
./smoke.sh                 # ALL PASS on every model as shipped
THINKING=1 ./smoke.sh      # proves a request can opt in to the trace
./bench.sh 1500            # reasoning needs the larger budget
VLLM_ENDPOINT=http://<host>:8000 ./smoke.sh        # remote target

# MODEL is only needed to pin an id explicitly; it must match what is loaded,
# or you get a 404 that names the served id back to you.
MODEL=gemma-4-26b-a4b ./bench.sh 400
```

---

## Per-request stats — TTFT and tok/s

The OpenAI API returns token counts (`usage`) but no timing. This engine adds
timing with `--enable-per-request-metrics`: a `/v1/chat/completions` or
`/v1/completions` response then carries a `metrics` object.

| Field | What it measures |
|---|---|
| `time_to_first_token_ms` | From when the scheduler picks the request up to the first token, so the whole prefill |
| `time_to_first_content_token_ms` | From the same point to the first answer token, after any reasoning. New in 0.35.0; filled in streams only, `null` in a non-streamed response |
| `queue_time_ms` | Time spent waiting before that, when the engine was busy |
| `generation_time_ms` | First token to last token — decode only |
| `mean_itl_ms` | Average gap between tokens during decode; `null` if only one token came back |
| `tokens_per_second` | All generated tokens ÷ (prefill + decode) |
| `speculative_decoding` | Stays `null`, even with the draft model on: vLLM fills it only with `per_request_spec_decode_metrics`, which isn't set here. The engine log's `SpecDecoding metrics` lines carry the same numbers every 10 s |

A real one, from gemma-4 on the B70 (29-token prompt, 193 tokens back,
thinking off, rounded):

```json
"metrics": {
  "time_to_first_token_ms": 79.3,
  "generation_time_ms": 2691.1,
  "queue_time_ms": 0.01,
  "mean_itl_ms": 14.02,
  "tokens_per_second": 69.7,
  "speculative_decoding": null
}
```

**A stream carries `metrics` only if it asks for usage**, in the final chunk:

```json
"stream": true,
"stream_options": {"include_usage": true}
```

Reading the numbers:

- **`tokens_per_second` is not the decode rate.** It includes prefill. The
  decode rate is `1000 / mean_itl_ms`. Measured on the B70 with an 8,097-token
  cold prompt: decode 47.7 tok/s, but `tokens_per_second` only 7.9.
- **TTFT leaves out queueing and the HTTP side** (template, tokenizing,
  network). Under load, add `queue_time_ms`.
- **Reasoning counts.** With thinking on, TTFT is the time to the first
  reasoning token, and the rates include the trace. In a stream,
  `time_to_first_content_token_ms` is when the answer itself started:
  Qwen3.8 with a short reasoning trace measured 81 ms to the first token
  and 330 ms to the first answer token.

Don't add `--enable-force-include-usage` to spare clients the
`stream_options`: it puts a running `usage` total on every chunk, and Open
WebUI adds them up, so its token counts come out inflated. Open WebUI
(checked on v0.11.4) ignores `metrics` anyway; it reads only `usage` and
llama.cpp's `timings`.

---

## Performance

### Eager vs compiled — take compiled on gemma-4

gemma-4 and both Qwen models run compiled (`VLLM_EAGER_FLAG=--no-enforce-eager`). On the
B60, compiled decoded gemma-4 at about 56 tok/s against eager's 52.0 (+7%),
with the same KV pool. It costs about 34 s of `torch.compile` on the first boot;
later boots load it from the compile cache.

The compose default is eager because of gpt-oss on the B60: the compile
buffers aren't covered by `--gpu-memory-utilization`, and with gpt-oss's
8.0 GiB KV value they left too little memory for 131,072 tokens and the boot
failed. The buffers grow with `max_num_batched_tokens`, not with context, so a
longer context doesn't change this. That budget is vLLM's 2048 for cards
under 70 GiB, raised to 2496 for gemma-4 with image input on.

Compiled doesn't help prefill; only the attention backend does. On 0.30.0,
the release's new fused XPU kernels ran only in eager mode, and compiled still
beat them (56.46 against 53.25 tok/s, measured on the B60).

**XPU graphs are on from 0.31.0.** Compiled mode now also captures XPU graphs,
and the old `VLLM_XPU_ENABLE_XPU_GRAPH` switch is gone (the log calls it an
unknown variable if it's still set). On the B70 they fit next to each model's
KV setting: 0.74 GiB for gemma-4 on 0.31.0 and 0.31 GiB on 0.32.0; 0.96 GiB
for Qwen3.8 on 0.31.0 through 0.33.0, 1.06 GiB on 0.34.0 and 1.16 GiB on
0.35.0 and 0.36.0; for Qwen4 on 0.36.0, 0.42 GiB with a 16-bit KV cache and
0.16 GiB with the 4-bit one. They make gemma-4 decode about
8% faster after a long prompt and change little else (see *0.30.0 → 0.31.0* below). Qwen3.8 needs
`VLLM_MAX_NUM_SEQS=128` for the capture to fit. On 0.30.0 graphs gave only
+0.5% on the B60 for 1.54 GiB, and at 131,072 context they didn't fit there;
0.31.0 and newer haven't been booted on a B60.

### Against the scaler and across vLLM versions

For gpt-oss-20b on the B60 the scaler is about 3% faster (85.6 against 83.1
tok/s) with a slightly larger pool, so there's no speed reason to move gpt-oss
here. This engine's case is that it is mainline vLLM, several versions newer,
and **the only engine here that runs gemma-4 and Qwen4**. Going from 0.29.0 to 0.30.0
changed nothing measurable on gemma-4 (decode, prefill, concurrency and pool
all within 0.3%), and the same `.env` values carried over. Warm the engine up
before measuring after an upgrade: the first concurrent batch after a cache
wipe reads about 9% slow while Triton compiles new shapes.

### 0.30.0 → 0.31.0

Measured on the B70 on 2026-10-05, same `.env` values, same benchmark (three
512-token answers with thinking off, a long prompt with a hidden code, and 6
requests at once), warm engines:

| | 0.30.0 | 0.31.0, graphs off | 0.31.0, graphs on |
|---|---|---|---|
| gemma-4 decode, temperature 0 | 148 tok/s | 147 | 149 |
| gemma-4 decode after a 12,940-token prompt | 107.7 tok/s | 119.0 | **128.0** |
| gemma-4, 6 requests at once | 392 tok/s | 394–396 | 389–397 |
| Qwen3.8 decode, temperature 0 | 69–71 tok/s | 65–66 | 65–66 |
| Qwen3.8 decode after a 14,386-token prompt | 67.4 tok/s | 68.2 | 70.3 |
| Qwen3.8, 6 requests at once | 217–219 tok/s | 220–221 | 218–220 |

First-token times and KV pools didn't change, and `smoke.sh` passed on every
boot. gemma-4 with Intel attention and the draft model gains the most after a
long prompt. Qwen3.8's lower temperature-0 figure comes entirely from one of
the three test prompts, the other two are unchanged; why is unknown. 0.31.0
also uses about 2 GiB less card memory for Qwen3.8. The head-size check that
the head-512 plugin of that release patched was unchanged, so it worked as
before.

The run above was text-only. 0.31.0 also lets gemma-4 keep image input on
Intel attention, which 0.30.0 refused at boot. That costs 4.7% of the KV pool
and no decode speed; see
[*Images with Intel attention*](GEMMA_4_26B_A4B.md#images-with-intel-attention).

### 0.31.0 → 0.32.0

Measured on the B70 on 2026-10-18, same `.env` values, draft model with 3
tokens and XPU graphs on both. Three 512-token answers, two cold prompts of
about 15,600 tokens, and 6 requests at once, warm engines:

| | 0.31.0 | 0.32.0 |
|---|---|---|
| gemma-4 decode, temperature 0 | 139.5 / 170.6 / 135.7 tok/s | 139.4 / 170.4 / 135.5 |
| gemma-4 decode, sampling | 130.3 / 154.5 / 127.0 tok/s | 127.2 / 151.2 / 122.5 |
| gemma-4 draft tokens accepted | 59.0% | 58.1% |
| gemma-4 first token, 15,600-token cold prompt | 2.42 s | 2.41 s |
| gemma-4, 6 requests at once | 416–437 tok/s | 429–431 |
| gemma-4 XPU graph memory | 0.73 GiB | 0.31 GiB |
| Qwen3.8 decode, temperature 0 | 67.5 / 78.8 / 66.8 tok/s | 70.6 / 79.7 / 65.7 |
| Qwen3.8 decode, sampling | 60.5 / 77.9 / 61.5 tok/s | 59.8 / 75.3 / 60.4 |
| Qwen3.8 draft tokens accepted | 62.4% | 60.5% |
| Qwen3.8 first token, 15,600-token cold prompt | 10.62 s | 10.58 s |
| Qwen3.8, 6 requests at once | 234–250 tok/s | 249–251 |
| Qwen3.8 XPU graph memory | 0.96 GiB | 0.96 GiB |

No speed change: temperature-0 decode is within 0.1% on gemma-4, and the
sampling rows move with the random draws. KV pools are the same (468,077
tokens for gemma-4, 220,000 for Qwen3.8), and `smoke.sh` and an image request
passed on every boot. Both releases ship the same torch, Triton and Intel
kernel versions, so this is what the source predicts. The head-size check
that the head-512 plugin of that release patched was unchanged.

0.32.0 adds a boot-time check that the attention block size still suits
the backend after it's rounded up for Qwen3.8's linear-attention layers. It
passes here (block size 1,600).

Changes in 0.32.0 that a client can notice:

- **CORS is closed by default.** A web page that calls port 8000 straight
  from the browser is now refused; add `--allowed-origins` to allow it.
  Servers that sit in between, such as Open WebUI or a gateway, aren't
  affected.
- **`max_tokens` is only an upper bound.** It's no longer reserved from the
  context, so a long prompt with a large `max_tokens` isn't rejected.
- **Chat templates must render within 30 seconds**
  (`VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT`).
- **Responses API streams name reasoning events differently**
  (`response.content_part.*` instead of `response.reasoning_part.*`).

### 0.32.0 → 0.33.0

Measured on the B70 on 2026-11-02 with Qwen3.8 (FP8 output layer, MTP with
3 tokens, 200,000 context, XPU graphs on), same `.env` values on both. Three
512-token answers per row with thinking off, two cold prompts of about
23,100 tokens, the first of them sent again, and 6 requests at once. The
0.33.0 engine was warmed up with one full run first:

| | 0.32.0 | 0.33.0 |
|---|---|---|
| decode, temperature 0 | 57.9–58.5 tok/s | 53.0–58.3, average 55.9 over 14 answers |
| decode, sampling | 51.8–53.7 tok/s | 52.8–55.3 |
| draft tokens accepted | 43.4% | 42.2–44.1% |
| first token, 23,100-token cold prompt | 16.9 s | 16.8–16.9 s |
| **the same prompt sent again** | **2.06 s, 20,800 tokens from cache** | **0.73–0.76 s, 22,400 from cache** |
| 6 requests at once | 216–219 tok/s | 216–222 |
| KV pool / XPU graph memory | 220,000 tokens / 0.96 GiB | 220,000 / 0.96 GiB |

Cold prefill, concurrency and memory are the same. Decode moved in both
directions: temperature 0 averaged about 4% lower, sampling about 2% higher,
and the draft model accepted the same share of tokens. Every prompt carries a
random tag, so each answer is different text; with a draft model that alone
moves the rate by several percent. `smoke.sh` and an image request passed.

**The repeated prompt is the real gain.** On 0.32.0 the prompt above found
13 of its 14 full cache blocks in the prefix cache; on 0.33.0 it found all
14. Qwen3.8's blocks are 1,600 tokens, so 1,600 fewer tokens were computed
again and the first token came 2.8× sooner. The release notes name the fix:
with a draft model, the last full block of a prompt now gets its cache key
too ("lookahead block hashes", vLLM PR 61589). Each turn of a chat sends the
whole conversation again, so this helps every turn after the first.
gemma-4's blocks are 64 tokens, so it had at most 64 to win back; not
measured.

**What 0.33.0 changes for gemma-4:**

- vLLM now accepts head size 512 for Intel's kernel on its own, so the
  `head512_plugin/` that earlier releases of this repo mounted is gone.
  gemma-4 booted on 0.33.0 without it on 2026-11-02, with `FLASH_ATTN`,
  `Using Flash Attention backend.` in the log and no kernel fallback.
- The log line `FA4 not available, forcing TRITON_ATTN backend.` is gone on
  XPU. It now says `Leaving the attention backend choice to the XPU
  platform.` (measured on the same boot).
- With `VLLM_ATTN_BACKEND=auto`, gemma-4 gets a new mix, `TRITON_FLASH_ATTN`:
  a step that processes image tokens runs on Triton, which keeps gemma-4's
  rule for images, and every other step runs on Intel's kernel. On 0.32.0,
  `auto` meant Triton for everything. Read from the source, not booted here.
  See [*Images with Intel attention*](GEMMA_4_26B_A4B.md#images-with-intel-attention).
- `FLASH_ATTN`, as the gemma-4 block sets it, works as before.

Torch, Triton and Intel's kernel library are the same versions as in 0.32.0,
and so is the model code for gemma-4 and Qwen3.8.

Changes in 0.33.0 that a client or an operator can notice:

- **A request sent while generation is paused gets HTTP 503.**
- **`--reasoning-effort-map`** rewrites a request's `reasoning_effort` to
  one the chat template knows, for example `{"high":"xhigh"}`. Compose
  doesn't pass it.
- **`--mamba-cache-mode` is deprecated** and has no effect. Compose doesn't
  use it.

### 0.33.0 → 0.34.0

Measured on the B70 on 2026-11-18 with Qwen3.8 (FP8 output layer, MTP with
3 tokens, 200,000 context, XPU graphs on), same `.env` values on both. Each
engine was warmed up with one full run and then measured twice: three
512-token answers per row with thinking off and a fixed seed, a cold prompt
of about 35,200 tokens sent twice, the first of them sent again, and 6
requests at once.

| | 0.33.0 | 0.34.0 |
|---|---|---|
| decode, temperature 0 | 75.3 / 57.3 / 62.8–67.2 tok/s | 75.3 / 54.5 / 62.4–64.7 |
| decode, sampling | 69.7 / 52.9 / 61.4–64.2 tok/s | 70.9 / 52.9 / 59.3–60.8 |
| draft tokens accepted, temperature 0 | 54.8–56.9% | 53.0–54.1% |
| first token, 35,200-token cold prompt | 28.3 s | 27.3 s |
| the same prompt sent again, 33,600 tokens from cache | 1.59–1.60 s | 1.51 s |
| 6 requests at once | 228–236 tok/s | 227–240 |
| KV pool / XPU graph memory | 220,000 tokens / 0.96 GiB | 220,000 / 1.06 GiB |

Prefill is about 3% faster: the cold prompt's first token came a second
sooner in all four runs. Decode and concurrency are the same. The second
answer is 5% slower at temperature 0 in both runs, and the draft model
accepted fewer of its tokens; the new kernels may write slightly different
text there, but the answers weren't compared. `smoke.sh` passed with
reasoning on, off and at the default, and an image request passed. The first
boot on the new image spends about 37 s compiling.

**What 0.34.0 changes on Intel GPUs** (read from the source):

- **A new Intel software stack**, the first since 0.31.0: torch 2.15, Triton
  for XPU 3.9, Intel's kernel library `vllm_xpu_kernels` 0.1.17, and the
  GPU driver packages now come from Intel's apt repository instead of fixed
  versions. This is why speed can move after this upgrade when it didn't
  after the two before it.
- **The V1 model runner is gone**, and with it the
  `VLLM_USE_V2_MODEL_RUNNER` switch. Compose no longer passes it; any value
  other than `1` now stops the boot.
- **The headline memory changes don't apply here.** The extensible KV cache
  runs only on NVIDIA and AMD cards, and `--kv-cache-memory-bytes` turns it
  off anyway. The new default block size of 64 changes neither Qwen3.8's
  1,600 nor gemma-4's 64.
- **Qwen3.8**: the linear-attention layers now reuse their step metadata on
  XPU too. The Intel M-RoPE kernel named in the release notes isn't used:
  its XPU path returns the Triton one on its first line.
- **gemma-4** (not booted on 0.34.0): the MoE routing kernel now masks the
  padding rows that graph replay adds, and images are normalized on the GPU
  by default. Send an image request after switching to gemma-4.

Changes in 0.34.0 that a client can notice:

- **A broken or oversized image gets HTTP 400**, not 500.
- **Streamed usage reports cached prompt tokens**, for a stream that asks
  for it with `include_usage`.

### 0.34.0 → 0.35.0

**gemma-4 decodes about 11% faster; Qwen3.8 is unchanged.** Measured on the
B70 on 2026-12-08, same settings on both versions. Each engine was warmed
up with one full run and then measured twice: three 512-token answers per
row with thinking off and a fixed seed, two cold prompts, the first of them
sent again, and 6 requests at once.

gemma-4, with the gemma-4 block of `.env.example` (adeepv int4, Google's
draft model with 3 tokens, Intel attention, images on, 131,072 context,
11.0 GiB KV), started with the shell overrides from
[*Switching models*](#switching-models):

| | 0.34.0 | 0.35.0 |
|---|---|---|
| decode, temperature 0 | 138.7–139.0 / 124.8–125.0 / 136.2–136.3 tok/s | **155.8–155.9 / 140.5 / 147.2–147.3** |
| decode, sampling | 132.2–132.4 / 117.8 / 109.7 tok/s | **136.3 / 130.7 / 133.3–133.4** |
| draft tokens accepted, temperature 0 | 53.6% | 54.7% |
| first token, 26,500-token cold prompt | 4.56–4.58 s | 4.44–4.45 s |
| the same prompt sent again | 0.10 s | 0.09 s |
| 6 requests at once | 454–456 tok/s | **481–482** |
| KV pool / XPU graph memory | 393,915 tokens / 0.00 GiB | 393,915 / 0.16 GiB |

Temperature-0 decode averaged 133.3 tok/s on 0.34.0 and 147.9 on 0.35.0
(+11%), sampling 119.9 and 133.5 (+11%); every run repeated its numbers to
within 0.3 tok/s. Prefill is 3% faster and 6 requests at once 6% faster.
The draft model accepted only slightly more tokens, so most of the gain is
the model itself running faster. The likely reason is the MoE change in
Intel's kernel library below, since gemma-4 is an MoE model and Qwen3.8,
which didn't move, is not; that is inferred, not profiled. `smoke.sh` passed
with reasoning on, off and at the default, an image request passed, and
the log showed no kernel fallback.

Qwen3.8, with its FP8 output layer, MTP with 3 tokens and 200,000 context:

| | 0.34.0 | 0.35.0 |
|---|---|---|
| decode, temperature 0 | 64.3–67.1 / 62.4–64.3 / 64.3–65.0 tok/s | 64.7 / 61.8–63.7 / 64.1–65.4 |
| decode, sampling | 58.1–58.4 / 58.9–59.8 / 60.7–61.9 tok/s | 56.0–59.8 / 57.6–58.1 / 60.4–60.5 |
| draft tokens accepted, temperature 0 | 55.0–55.7% | 54.5–56.2% |
| first token, 29,500-token cold prompt | 21.93–21.99 s | 21.91–21.96 s |
| the same prompt sent again | 0.68 s | 0.67 s |
| 6 requests at once | 264–266 tok/s | 265–268 |
| KV pool / XPU graph memory | 220,000 tokens / 1.06 GiB | 215,384 / 1.16 GiB |

No speed change for Qwen3.8. Temperature-0 decode averaged 64.6 tok/s on
0.34.0 and 64.1 on 0.35.0, sampling 59.6 and 58.7; two runs of the same
prompt differ by more than that. Prefill, the cached re-send and
concurrency are the same to within 1%. `smoke.sh` passed with reasoning on,
off and at the default, and an image request passed. Both models answered
health checks about 100 s after `up -d`.

**Qwen3.8's KV pool is 2% smaller.** 0.35.0 sets aside room for image
embeddings inside `VLLM_KV_CACHE_MEMORY`, and the log says so: `Encoder
cache can hold 16384 tokens of image embeddings across requests (0.16 GiB,
taken from the KV cache)`. That is about the 4,616 tokens the pool lost. A
full 200,000-token request still fits. gemma-4's reserve is 2,496 tokens,
0.01 GiB, and its pool didn't change.

**What 0.35.0 changes on Intel GPUs** (read from the source):

- **Intel's kernel library `vllm_xpu_kernels` goes from 0.1.17 to 0.1.18**;
  torch stays at 2.15. The image now runs Python 3.14.
- **The XPU graph change in the release notes doesn't apply here.** It
  turns graphs on in vLLM's own example recipes, which ran eager; this
  compose already captured them on 0.34.0.
- **New block-size check on XPU**: attention blocks must be a multiple of
  16 tokens. Qwen3.8's 1,600 and gemma-4's 64 pass.
- **The log no longer prints `Using Flash Attention backend.`** A
  `Backends selected for …` table lists every layer type with its kernel
  instead; see [QWEN3_8_27B.md](QWEN3_8_27B.md#intel-attention-with-images).
- **vLLM can quantize the output layer to FP8 at load time**, on XPU too,
  with `--quantization-config`. Measured on Qwen3.8 against a copy of the
  checkpoint converted beforehand: same speed, 1.19 GiB more model memory.
  The recipe now uses it, as `VLLM_QUANTIZATION_CONFIG` in `.env`. See
  [QWEN3_8_27B.md](QWEN3_8_27B.md#faster-decode-mtp-and-an-fp8-output-layer).
- **MoE models**: the release notes list MoE weight prepacking in Intel's
  kernel library. gemma-4's experts run on it (`XPUExpertsWNA16` in the
  backend table); Qwen3.8 has no experts.

Changes in 0.35.0 that a client or an operator can notice:

- **`time_to_first_content_token_ms`** joins the per-request `metrics` in
  streams: the time to the first answer token, after any reasoning. See
  [*Per-request stats*](#per-request-stats--ttft-and-toks).
- **`--mamba-cache-mode` is gone**, after being deprecated in 0.33.0. Compose
  doesn't pass it.

### 0.35.0 → 0.36.0

**Qwen3.8 is unchanged, and Qwen4-35B-A3B now runs.** 0.35.0 refuses Qwen4 on
Intel GPUs. Measured on the B70 on 2026-12-26 with Qwen3.8 (FP8 output layer,
MTP with 3 tokens, 200,000 context), same settings on both versions, thinking
on, 500-token answers:

| | 0.35.0 | 0.36.0 |
|---|---|---|
| decode, temperature 0, average of 4 | 59.4 tok/s | 59.9 |
| decode, sampling | 51.6, 49.6 tok/s | 50.1, 46.2 |
| first token, 29,300-token cold prompt | 21.9 s | 22.0 s |
| the same prompt sent again | 0.61 s | 0.61 s |
| 6 requests at once | 191 tok/s | 199 |
| KV pool / XPU graph memory | 215,384 tokens / 1.16 GiB | 215,384 / 1.16 GiB |

This is a newer, shorter script than the one behind the tables above, so its
numbers don't compare with theirs. `smoke.sh` passed with reasoning on, off and
at the default, and an image request passed. gemma-4 and gpt-oss haven't been
booted on 0.36.0.

Qwen4 decodes at 106 tok/s with MTP and its 4-bit KV cache on the same card,
1.8× Qwen3.8 in the same script; see [QWEN4_35B_A3B.md](QWEN4_35B_A3B.md).

**What 0.36.0 changes on Intel GPUs** (read from the source and the release
notes):

- **Qwen4 MoE is supported**, with kernels for its experts, FP8 layers, n-gram
  table and draft head.
- **The software stack is the same**: torch 2.15 and Intel's kernel library
  `vllm_xpu_kernels` 0.1.18, as in 0.35.0.
- **`XPU_ATTN` is a new attention backend you can choose.** What `auto` picks for
  the models here hasn't changed, and Intel's own test shows no speed
  difference. Not tried here.
- **The extensible KV cache now exists for Intel GPUs but stays off** unless it's
  switched on.

Changes in 0.36.0 that a client can notice:

- **An image link the engine can't reach gets HTTP 422**, after a few tries.
- **A `top_k` that's out of range gets HTTP 400.**

---

## Why it is configured this way

### Why this engine exists

Upstream vLLM lists **Intel Arc Pro B-Series** as validated hardware and
supports MXFP4 on XPU, so a B-series card doesn't need Intel's fork. gpt-oss's
MXFP4 weights load natively, at 12.87 GiB. Being in upstream's model list says
the architecture is supported, not that it fits: `gpt-oss-120b` is listed too,
and its 60.7 GiB fit neither card.

The XPU images are in their own Docker Hub repo, `vllm/vllm-openai-xpu`, not
`vllm/vllm-openai`, which has no XPU tags. `latest` there tracks the newest
release, but compose pins a version so an upgrade is a deliberate change.
`VLLM_IMAGE` in `.env` overrides the pin, for example to test the next
version before the repo moves.

### `SYCL_CACHE_PERSISTENT=0` — mandatory

With `1`, the engine segfaults at boot, in `getSortedImages`, with no Python
traceback. Its warm-up exercises `torch.topk` (for logprobs, which this setup
never asks for), and the XPU kernel crashes while loading from the persistent
SYCL code cache. No setting skips that warm-up, so the cache stays off; the
cost is a kernel rebuild on every boot. Not yet reported upstream. The stock
engine in `vllm_xpu/` runs fine with `1`.

### `--kv-cache-memory-bytes` — the big capacity lever

`--gpu-memory-utilization` leaves memory unused: on the B60, 0.80 left about
4.5 GiB idle. On boot the engine prints the exact byte value that would use it
all:

```
Replace gpu_memory_utilization config with
  `--kv-cache-memory=8603448832` (8.01 GiB) to fully utilize gpu memory
```

Taking it doubled gpt-oss's pool on the B60, from 169,123 to 338,928 tokens, at
the same speed. That value is what `VLLM_KV_CACHE_MEMORY` holds. Before you
change it:

1. **It's absolute.** It replaces the utilization setting and skips memory
   profiling, and it **fails the boot instead of shrinking** if it doesn't fit.
2. **It belongs to one model, one card and one runner.** Re-derive it after an
   image or runner change: comment it out for one boot and read the value back.
3. **Leave room for the compile buffers.** On the B70 the boot advised 11.1 GiB
   for gemma-4 text-only, and 10.5 GiB was used, keeping about 1.1 GiB free.
   With the draft model and images on it's 11.0 GiB, found by a load test
   rather than the boot's advice, and the margin under full load is thin —
   see [*Images with Intel attention*](GEMMA_4_26B_A4B.md#images-with-intel-attention).

The log spells it `--kv-cache-memory`, which works only as an abbreviation; the
full flag is `--kv-cache-memory-bytes`. Each card's values are in
[INTEL_ARC_B60.md](../INTEL_ARC_B60.md#settings-for-this-card) and
[INTEL_ARC_B70.md](../INTEL_ARC_B70.md#settings-for-this-card).

### Device passthrough

The container gets the whole `/dev/dri` device **and** a read-only
`/dev/dri/by-path` bind, because oneCCL finds devices through `by-path`. That's
upstream's documented recipe. Since 0.29.0 the bind may be unnecessary on one
GPU, but it stays until a boot without it proves that.

Upstream's example uses `--privileged` and `--network=host`. This repo uses
`group_add` (the `render` and `video` groups) and a normal port mapping instead,
which is enough. The group IDs differ per host: check yours with
`getent group render video` and set `RENDER_GID` and `VIDEO_GID` in `.env` if
they aren't `992` and `44`.

---

## Shared project and volumes

All three engine folders use the Compose project name `llm`, so their
`hf-cache:` volume is the same real volume, `llm_hf-cache`, and they share the
weights. Compile caches stay per engine, because the kernels belong to the
image.

| | |
|---|---|
| Project | `llm` (shared with `vllm_xpu/`, `scaler/`) |
| Weights (shared) | `llm_hf-cache` |
| Compile cache (own) | `llm_vllm-openai-cache` |

- **Orphan-container warnings are expected** when another engine's container
  lingers. Fix by running `down` in that folder. **Never `--remove-orphans`** —
  in one shared project it deletes the other engines' containers.
- **`down -v` from any engine folder deletes `llm_hf-cache`** and the weights
  in it. Use plain `down`.
- **`HF_CACHE` points the weights at a host folder** instead of `llm_hf-cache`,
  and `VLLM_USER` runs the engine as you so the files stay yours. Engines still
  share the weights as long as every folder's `.env` uses the same `HF_CACHE`,
  and `down -v` can't delete a host folder. [../README.md](../README.md) *Volumes*

**Swap procedure** — one GPU, so exactly one engine runs at a time:

```bash
docker compose -f vllm_xpu/compose.yaml down     # if the stock engine is up
docker compose -f scaler/compose.yaml down       # if the scaler is up
docker compose -f vllm_openai_xpu/compose.yaml up -d
```

Stop any other server on the GPU and port 8000 first, such as a `llama.cpp`
stack; if a process supervisor runs it, it will come back by itself.

### Compile cache

Clear it once after every image change, because its kernels belong to the old
image. If you set `VLLM_USER`, also run this before the very first start:

```bash
cd vllm_openai_xpu
docker compose down
docker run --rm -v llm_vllm-openai-cache:/c alpine \
  sh -c 'find /c -mindepth 1 -delete; chown 1000:1000 /c'
docker compose up -d
```

Use your own `VLLM_USER` value in place of `1000:1000`. Don't delete the volume
instead: Docker creates the new one owned by root, and an engine that runs as
you can't write to it.

Run before the very first start, it makes Compose warn that the volume "already
exists but was not created by Docker Compose". That's harmless.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `.env` edit had no effect | `docker compose restart` was used (it keeps the old settings; use `up -d`), the file wasn't saved, or an `export`ed shell variable is overriding it (`env \| grep VLLM_`) |
| `HTTP 404 ... model does not exist` | Stale `MODEL` in your shell, or the gateway still asks for the previous block's name. `bench.sh` prints what *is* served |
| Reasoning field always empty | Two candidates: gemma-4 without `enable_thinking` (opt-in unless `VLLM_DEFAULT_CHAT_TEMPLATE_KWARGS` sets it), or the client reading `reasoning_content` instead of `reasoning` |
| Trace returned but no answer | Reasoning consumed the whole `max_tokens`. Raise it — and note a hard prompt can burn 6,000 tokens without closing the trace |
| Thinking never ends and the same sentence repeats, in an agent session | The known gemma-4 thinking loop. Stop the request; the next one normally works. See [*Known issue: thinking loops in agent sessions*](GEMMA_4_26B_A4B.md#known-issue-thinking-loops-in-agent-sessions) |
| Boot refuses `--engram-config` | `VLLM_ENGRAM_CONFIG` still holds Qwen4's value; every other model needs `None` |
| Qwen4 doesn't boot, or asks for `trust_remote_code` | `VLLM_REMOTE_CODE_FLAG=--trust-remote-code` is missing; use the whole Block D |
| Every request to Qwen4 gets a `400` about the chat template | `VLLM_CHAT_TEMPLATE` still names Qwen3.8's template; leave it empty |
| OOM at boot | KV pin from the other model; `VLLM_KV_CACHE_MEMORY` is absolute and OOMs rather than shrinking |
| `400` on long prompts | Above the cap: 131,072 for gpt-oss and for gemma-4 on the B60, 262,144 for gemma-4 on the B70, 200,000 for Qwen3.8, 950,000 for Qwen4. On the B60 gemma-4's cap can go up to 162,496, which costs no VRAM |
| A big prompt seems to hang | Not hung — quadratic prefill on Triton. 9.6k ≈ 26 s, 32k ≈ 5 min, 64.7k ≈ 22 min (B60). Raise your client timeout, or switch on Intel attention |
| Log warns `prefix-LM bidirectional mask cannot be applied, so image/video inputs will produce incorrect results` | Expected for gemma-4 on Intel attention with images on. Nine test images gave the same answers as on Triton — see [*Images with Intel attention*](GEMMA_4_26B_A4B.md#images-with-intel-attention) |
| Log warns `max_num_scheduled_tokens is set to 2048` (or 2496) `based on the speculative decoding settings` | Harmless here. vLLM prints it whenever the draft model is on and the per-step budget is under 8192, which is the default only on cards of 70 GiB or more. With 3 draft tokens 2048 still fits 512 requests per step. Don't raise `--max-num-batched-tokens`: it lowers gemma-4's context ceiling |
| `400 At most 0 image(s) may be provided in one prompt` | `--language-model-only` is set. Set `VLLM_TEXT_ONLY_FLAG=--no-language-model-only` and `up -d` to get images back; gemma-4 keeps Intel attention with it |
| Much slower than [*Intel attention for gemma-4*](GEMMA_4_26B_A4B.md#intel-attention-for-gemma-4) says, after an image upgrade | Look for `XPU kernel not compiled … falling back` in the log: a kernel variant is missing from the new image |
| Context ceiling dropped after a tuning change | You raised `--max-num-batched-tokens`; it inflates the sliding-window reservation |
| Boot fails: `max_num_seqs (256) exceeds available Mamba cache blocks` | Qwen3.8 with graphs needs `VLLM_MAX_NUM_SEQS=128` (or anything up to the number in the message) |
| Boot segfaults in `getSortedImages` | `SYCL_CACHE_PERSISTENT=1`. Must stay `0` |
| `metrics` is `null` or missing | Engine not recreated since the flag was added; the stream didn't send `stream_options.include_usage`; the request went through a gateway that drops it; `n` > 1 or a `/v1/completions` call with a list of prompts; or the endpoint is `/v1/responses` or `/v1/messages`. Only `mean_itl_ms` `null` just means one token came back |
| Same id listed twice | A `--served-model-name` value is repeated in `compose.yaml`; vLLM does not dedupe |
| Orphan-container warning | The other engine's container lingers; `down` that folder. Never `--remove-orphans` |

---

## Open questions

gemma-4's own are in [GEMMA_4_26B_A4B.md](GEMMA_4_26B_A4B.md#open-questions),
Qwen4's in [QWEN4_35B_A3B.md](QWEN4_35B_A3B.md#not-tested).

1. **Heavier concurrent load.** The only real test is 6 requests at a time,
   512 tokens each (323 tok/s in total, 386 with the draft model). Every other
   concurrency figure is allocated capacity, and `bench.sh` sends one request.
2. **Report the `SYCL_CACHE_PERSISTENT=1` segfault upstream.** It reproduces
   cleanly, and there's no existing issue.
3. **The stock `intel/vllm:0.21.0` baseline** in `vllm_xpu/`, still unmeasured.

---

See also: the [top-level README](../README.md) for the stack overview, firewall
and volumes; [`scaler/SCALER.md`](../scaler/SCALER.md) for the alternative engine
and its measurement log; [`vllm_xpu/VLLM_XPU.md`](../vllm_xpu/VLLM_XPU.md) for the
stock Intel baseline.
