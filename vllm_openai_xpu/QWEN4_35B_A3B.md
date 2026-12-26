# Qwen4-35B-A3B on the upstream XPU engine

How Qwen4-35B-A3B runs on this engine: which checkpoint loads, where its large
n-gram table goes, and what MTP adds. Starting, switching models and the
settings every model shares are in [VLLM_OPENAI_XPU.md](VLLM_OPENAI_XPU.md).

| | |
|---|---|
| Checkpoint | `RedHatAI/Qwen4-35B-A3B-MXFP4xFP8`, 21.74 GiB on the card with MTP |
| Needs | vLLM 0.36.0 or newer, about 41 GB of disk, `--trust-remote-code` |
| Speculative decoding | its own MTP head, 2 tokens: 111 tok/s greedy on the B70 |
| Context | 200,000 in the `.env.example` block; 1,048,576 native |
| Reasoning | on by default, at effort `high` |
| Image input | works |

It's Block D in `.env.example`, the one that's turned on. In the same benchmark
on the B70 it decodes 1.9× as fast as Qwen3.8-27B and reads a long prompt 2.4×
as fast. Whether its answers are as good in real work hasn't been compared.

## Contents

- [Checkpoint](#checkpoint)
- [The n-gram table](#the-n-gram-table)
- [It runs Python from the model repo](#it-runs-python-from-the-model-repo)
- [Speculative decoding](#speculative-decoding)
- [Measured against Qwen3.8-27B](#measured-against-qwen38-27b)
- [What the log shows](#what-the-log-shows)
- [Thinking](#thinking)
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

## Speculative decoding

The checkpoint ships a small draft head (MTP) that guesses the next tokens, and
the main model checks them in one step. Measured on the B70 on 2026-12-26 with
vLLM 0.36.0:

| | no MTP | **MTP, 2 tokens** | MTP, 3 tokens |
|---|---|---|---|
| decode, temperature 0 | 70.5 tok/s | **111.4** | 110.6 |
| decode, sampling | 69.0, 68.9 tok/s | **106.9, 105.5** | 97.4, 107.4 |
| 6 requests at once | 299 tok/s | **365** | 348 |
| first token, 29,300-token cold prompt | 6.9 s | 9.1 s | 8.0 s |
| the same prompt sent again | 0.28 s | 0.34 s | 0.33 s |
| on the card | 20.86 GiB | 21.74 GiB | 21.74 GiB |
| KV setting and pool | 5 GiB, 227,908 tokens | 6 GiB, 247,804 | 6 GiB, 243,062 |

Two tokens is the setting in Block D: as fast as three for one request, and 5%
faster with six. MTP slows down reading a long prompt; each figure in that row
is a single run.

## Measured against Qwen3.8-27B

Same card, same day, same script, vLLM 0.36.0, each model with its
`.env.example` block. Four 512-token answers at temperature 0 and two with
sampling, thinking off:

| | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|
| decode, temperature 0 | 59.9 tok/s | **111.4** |
| decode, sampling | 50.1, 46.2 tok/s | **106.9, 105.5** |
| 6 requests at once | 199 tok/s | **365** |
| first token, 29,300-token cold prompt | 22.0 s | **9.1 s** |
| the same prompt sent again | 0.61 s | **0.34 s** |
| on the card | 18.28 GiB | 21.74 GiB |
| KV pool | 215,384 tokens (1.08×) | 247,804 tokens (1.24×) |
| start to ready | about 90 s | 133 s |

**Long prompts fit.** A 192,566-token prompt with a hidden code, sent together
with four 600-token requests, came back with the right code in 139 s, without
running out of memory.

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
| 10 full-attention layers | `QWEN4_EXP_QSA_TRITON` |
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
- A KV setting above 6 GiB, or a context above 200,000.
- The Arc Pro B60. 21.74 GiB of weights leaves almost nothing of its 24 GB.
