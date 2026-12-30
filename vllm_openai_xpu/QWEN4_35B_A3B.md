# Qwen4-35B-A3B on the upstream XPU engine

How Qwen4-35B-A3B runs on this engine: which checkpoint loads, where its large
n-gram table goes, and what MTP adds. Starting, switching models and the
settings every model shares are in [VLLM_OPENAI_XPU.md](VLLM_OPENAI_XPU.md).

| | |
|---|---|
| Checkpoint | `RedHatAI/Qwen4-35B-A3B-MXFP4xFP8`, 21.74 GiB on the card with MTP |
| Needs | vLLM 0.36.0 or newer, about 41 GB of disk, `--trust-remote-code` |
| Speculative decoding | its own MTP head, 2 tokens: 106 tok/s greedy on the B70 |
| Context | 950,000 in the `.env.example` block, with a 4-bit KV cache; 1,048,576 native |
| Reasoning | on by default, at effort `high` |
| Image input | works |

It's Block D in `.env.example`, the one that's turned on. In the same benchmark
on the B70 it decodes 1.8× as fast as Qwen3.8-27B and reads a long prompt 2.6×
as fast. Whether its answers are as good in real work hasn't been compared.

## Contents

- [Checkpoint](#checkpoint)
- [The n-gram table](#the-n-gram-table)
- [It runs Python from the model repo](#it-runs-python-from-the-model-repo)
- [A 950,000-token context](#a-950000-token-context)
- [Speculative decoding](#speculative-decoding)
- [Measured against Qwen3.8-27B](#measured-against-qwen38-27b)
- [What the log shows](#what-the-log-shows)
- [Thinking](#thinking)
- [Sampling](#sampling)
- [System messages](#system-messages)
- [Made-up web addresses](#made-up-web-addresses)
- [Not tested](#not-tested)

---

## Checkpoint

It's a mixture-of-experts model: 40 layers with 256 experts each, 8 of them
used per token. 30 layers are linear attention and 10 are full attention, so
the KV cache grows with only those 10.

`RedHatAI/Qwen4-35B-A3B-MXFP4xFP8` keeps the experts in 4-bit (MXFP4) and most
other layers in FP8. It loads as 20.86 GiB, or 21.74 GiB with MTP. Intel's
kernels run the experts with 16-bit activations, while Red Hat's published
scores used FP8 activations, so expect similar scores, not identical ones.

Other builds of the model, read from their files and the v0.36.0 source, not
booted:

| Build | On one B70 |
|---|---|
| NVFP4 | no: vLLM has no Intel kernel for NVFP4 weights |
| FP8 and the original BF16 | no: too big for 32 GB |

Block D holds the repo at the commit that was measured, so a new upload doesn't
load by itself:

```dotenv
VLLM_MODEL_REVISION=13888cda94277889a5c60ac5a555e91f782bf06c
```

vLLM loads the MTP head as a second model with its own `revision`. Without one
it takes the newest upload, so Block D passes the commit in
`VLLM_SPECULATIVE_CONFIG` as well. To move to a newer upload, read its Python
files first (*It runs Python from the model repo* below), then change that one
line; the other one follows it.

## The n-gram table

Qwen4 looks up part of its input in a table indexed by the last few tokens. In
this build the table takes 19.07 GiB, on top of the weights on the card. vLLM
keeps it in host RAM, or reads it from the model files as needed:

```dotenv
VLLM_ENGRAM_CONFIG={"disk_offload":true}
```

Block D sets the second one. The engine then uses about 8 GiB of host RAM,
measured on a host with 29 GiB. `None`, the compose default, puts the whole
table in host RAM; that should read prompts faster but wasn't tested. Keep the
model files on an SSD.

Every other model needs `None`. vLLM refuses to start a model without such a
table while this is set.

## It runs Python from the model repo

Qwen4's tokenizer and prompt builder are Python files in the model repo, so
vLLM needs `--trust-remote-code` to load it:

```dotenv
VLLM_REMOTE_CODE_FLAG=--trust-remote-code
```

That runs whatever Python the repo holds, inside the container, at every boot.
At the pinned commit there are four `.py` files; none opens a network connection
or starts another program. A new upload can change them, which is why Block D
names a commit instead of `main`. Read them again before you change it. Only
Block D sets this flag, and no other model here needs it.

## A 950,000-token context

Qwen4 was trained to work with a 4-bit KV cache as well as the usual 16-bit one.
The same memory then holds about 3.6 times as many tokens. Block D turns it on:

```dotenv
VLLM_KV_CACHE_DTYPE=nvfp4
VLLM_INDEXER_KV_DTYPE=fp8
VLLM_KV_CACHE_MEMORY=6979321856
VLLM_MAX_MODEL_LEN=950000
```

The second line is the format of the small index its full-attention layers use to
find their way in the cache. Red Hat's model card and vLLM's recipe for Qwen4
both use this pair.

Measured on the B70 on 2026-12-26, same script on both, MTP with 2 tokens:

| | 16-bit cache | **4-bit cache** |
|---|---|---|
| KV setting | 6.0 GiB | 6.5 GiB |
| KV pool | 247,804 tokens | **972,329 tokens** |
| context limit | 200,000 | **950,000** |
| decode, temperature 0, four essays | 85.6–94.0 tok/s | 85.9–96.5 |
| decode, sampling | 85.7, 86.7 tok/s | 84.3, 88.6 |
| 6 requests at once | 390 tok/s | 370 |
| first token, 27,845-token cold prompt | 7.9 s | 9.2 s |
| the same prompt sent again | 0.25 s | 0.52 s |
| maths questions, thinking on | 16 of 16 | 16 of 16 |

These essays decode slower than the prompts in the two sections below, so
compare the two columns with each other only.

**Finding things in a long prompt.** The prompt was a long list of people's
locker numbers, old and current ones mixed, and the model had to give the
current number of 20 people:

| Prompt | 16-bit: right, first token | 4-bit: right, first token |
|---|---|---|
| 28,808 tokens | 20 of 20, 8.1 s | 20 of 20, 8.6 s |
| 95,603 tokens | 20 of 20, 30.1 s | 20 of 20, 28.6 s |
| 181,556 tokens | 20 of 20, 64.7 s | 20 of 20, 55.1 s |
| 238,850 tokens | over the limit | 20 of 20, 73.1 s |
| 930,477 tokens | over the limit | 19 of 20, 325 s |

The one miss gave the number of another person with the same first name. It's a
single run, so don't rely on perfect recall at that length.

- **The long wait comes once.** A follow-up question in the 930,000-token
  conversation started after 0.8 s, because the text was still in the cache.
- **One conversation of that length fills the pool.** Another large request can
  push it out, and the next question then reads everything again.
- **Card memory is nearly full.** Text alone peaked at 32,100 of 32,656 MiB.
  With images it reached 32,616, but nothing failed: eight 4K images, a
  181,556-token prompt and four text requests at once were all answered
  correctly, and the memory went down again afterwards.
- **Change the last two lines together.** The boot fails when the context limit
  is larger than the KV pool.

To go back to the 16-bit cache, set both formats to `auto`,
`VLLM_KV_CACHE_MEMORY=6442450944` and `VLLM_MAX_MODEL_LEN=200000`.

## Speculative decoding

The checkpoint ships a small draft head (MTP) that guesses the next tokens, and
the main model checks them in one step. With 2 tokens it decodes 1.6× as fast.
Measured on the B70 on 2026-12-30 with vLLM 0.36.0 and Block D, where only the
MTP setting changed, two runs each:

| | no MTP | **MTP, 2 tokens** | MTP, 3 tokens |
|---|---|---|---|
| decode, temperature 0, average of 4 | 65.0, 65.1 tok/s | **106.2, 105.4** | 103.8, 104.3 |
| decode, sampling | 63.6–63.7 tok/s | **91.5–106.3** | 90.9–108.2 |
| 6 requests at once | 278, 289 tok/s | **357, 356** | 332, 340 |
| first token, 29,300-token cold prompt | 7.4 s, 7.3 s | 8.3 s, 8.3 s | 9.5 s, 8.4 s |
| the same prompt sent again | 0.46 s, 0.46 s | 0.31 s, 0.32 s | 0.33 s, 0.32 s |
| on the card | 20.86 GiB | 21.74 GiB | 21.74 GiB |
| KV pool from 6.5 GiB | 1,092,902 tokens | 972,329 | 960,021 |

Two tokens is the setting in Block D: as fast as three for one request, and 6%
faster with six. MTP makes a new long prompt about 1 s slower here.

The 16-bit cache gave the same picture on 2026-12-26: 70.5 tok/s without MTP,
111.4 with 2 tokens and 110.6 with 3.

## Measured against Qwen3.8-27B

Same card, same script, vLLM 0.36.0. Qwen3.8 and the 4-bit column use their
`.env.example` blocks; the 16-bit column is Qwen4 with 200,000 context. Each run
is four 500-token answers at temperature 0 and two with sampling, thinking on:

| | Qwen3.8-27B | Qwen4, 16-bit cache | **Qwen4, 4-bit cache** |
|---|---|---|---|
| measured | 2026-12-26, one run | 2026-12-26, one run | 2026-12-30, two runs |
| decode, temperature 0, average of 4 | 59.9 tok/s | 111.4 | **106.2, 105.4** |
| decode, sampling | 50.1, 46.2 tok/s | 106.9, 105.5 | **91.5–106.3** |
| 6 requests at once | 199 tok/s | 365 | **357, 356** |
| first token, 29,300-token cold prompt | 22.0 s | 9.1 s | **8.3 s, 8.3 s** |
| the same prompt sent again | 0.61 s | 0.34 s | **0.31 s, 0.32 s** |
| on the card | 18.28 GiB | 21.74 GiB | 21.74 GiB |
| KV pool | 215,384 tokens (1.08×) | 247,804 (1.24×) | 972,329 (1.02×) |
| start to ready | about 90 s | 133 s | 146 s |

The 4-bit cache decodes about 5% slower here. In the test further up the two
were level, and single answers vary by more than that.

**Long prompts next to other requests.** A 192,566-token prompt with a hidden
code, sent together with four 600-token requests, came back with the right code
in 139 s, without running out of memory. That was with the 16-bit cache.

**Correctness.** Seven checks with known answers passed without MTP and with 3
draft tokens: two images, arithmetic, primes, a word problem, French, and a code
hidden in a long prompt. `smoke.sh` passed with reasoning on, off and at the default; it was
run without MTP.

## What the log shows

A `Backends selected for …` table lists the kernel of every layer type:

| Layers | Backend |
|---|---|
| 40 expert layers | `XPUExpertsMxFp4 [w=mxfp4, a=none]` |
| FP8 layers | `XPUW8A16Fp8LinearKernel` |
| 10 full-attention layers | `QWEN4_EXP_QSA_TRITON [kv_cache=nvfp4]`, the 4-bit cache |
| 30 linear-attention layers | `GDN_ATTN` |
| experts of the MTP head | `TritonExperts` |

Two warnings are harmless: the tokenizer is called slow, because it's Python,
and the model type `qwen4_moe` is reported as unexpected. A third says FP8
activations run unquantized, which is what this card does with FP8 weights.

`VLLM_ATTN_BACKEND=auto` is right here: Qwen4's full-attention layers have their
own kernel, which runs on Triton.

## Thinking

Qwen4 thinks before it answers. `reasoning_effort` in the request sets how much.
Every value was sent to v0.36.0 on the B70 on 2026-12-26:

| `reasoning_effort` | Result |
|---|---|
| `low` | works: fast answers with minimal thinking |
| `high` | works: common tasks, and the default |
| `xhigh` | works: complex tasks where quality matters most |
| `none` | works: thinking is off |
| `off` | 400: Qwen's model card lists it, but vLLM's API doesn't accept the word |
| `medium`, `minimal`, `max` | 400: Qwen4 doesn't have them |

What each level is for comes from
[Qwen's model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).

- **Coming from Qwen3.8**, it's the other way round: Qwen3.8 accepts `medium`
  and rejects `high`. A client or gateway that sends `medium` needs `high` or
  `low` here.
- **`"chat_template_kwargs": {"enable_thinking": false}`** turns thinking off as
  well. Together with an effort level it's a 400, so send one or the other.
- **Block D leaves `VLLM_DEFAULT_CHAT_TEMPLATE_KWARGS` at `null`** for that
  reason: with an effort set on the server, a request that turns thinking off
  could fail. That case wasn't tested.

## Sampling

What Qwen recommends, from its model card and vLLM's recipe:

| | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| thinking on | 1.0 | 0.95 | 20 | – |
| thinking off | 0.7 | 0.8 | 20 | 1.5 |

The first row is what the engine uses when a request sets nothing, because it's
in the model's `generation_config.json`. With thinking off, the client has to
send the second row itself.

## System messages

Qwen4 takes several system messages, anywhere in the conversation, so it needs
no edited chat template. Tested the same day with two at the start, an empty
second one, one in the middle and one after the user message: all were accepted,
and the answers followed the instructions in them. Leave `VLLM_CHAT_TEMPLATE`
empty: vLLM answers 400 when one is set for this model.

The file in [chat_templates/](chat_templates/CHAT_TEMPLATES.md),
`qwen3_8_merge_system.jinja`, is for Qwen3.8 only. Compose mounts the folder
for every model, but Qwen4 doesn't load it: with `VLLM_CHAT_TEMPLATE` empty,
it builds its prompts with its own `encoding_qwen4.py`.

## Made-up web addresses

Qwen3.8 can invent an Alibaba storage address when a web request fails; see
[*Made-up web addresses*](QWEN3_8_27B.md#made-up-web-addresses) on its page.
Qwen4 didn't in the same test: 0 of 384 answers, including the ones forced to
start with `http://`. The advice there is still worth following for any model
that can open web pages or run commands.

## Not tested

- Answer quality against Qwen3.8 or gemma-4 in real work.
- The n-gram table in host RAM instead of on disk.
- The full 1,048,576 tokens. With MTP it needs, by calculation, a KV setting of
  about 6.95 GiB, which leaves almost nothing free on the B70. Without MTP the
  6.5 GiB pool is large enough.
- Answer quality with the 4-bit KV cache beyond the maths and recall tests above.
- The Arc Pro B60. 21.74 GiB of weights leaves almost nothing of its 24 GB.
