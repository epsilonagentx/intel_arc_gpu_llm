# Qwen3.8-27B on the upstream XPU engine

How Qwen3.8-27B runs on this engine, and how MTP and an FP8 output layer double
its decode. Starting, switching models and the settings every model shares are
in [VLLM_OPENAI_XPU.md](VLLM_OPENAI_XPU.md).

| | |
|---|---|
| Checkpoint | `RedHatAI/Qwen3.8-27B-INT4`, int4 group-128, 17.56 GiB |
| Attention | Intel's kernel, with image input still working |
| Speculative decoding | its own MTP head, 3 tokens: 65.7 tok/s greedy on the B70 with an FP8 output layer |
| Context | 200,000 in the `.env.example` block; 262,144 native |
| Reasoning | on by default |

It's Block C in `.env.example`. It's a dense 27B model: 48 of its 64 layers are
linear attention (Gated DeltaNet) and 16 are full attention, so the KV cache
grows with only those 16 layers. Every token reads all of its weights, which
is why it decodes at well under half gemma-4's rate. MTP and an FP8 output
layer double it (see
[*Faster decode*](#faster-decode-mtp-and-an-fp8-output-layer) below).

## Contents

- [Checkpoint](#checkpoint)
- [Intel attention, with images](#intel-attention-with-images)
- [Measured against Triton](#measured-against-triton)
- [Leave room for thinking](#leave-room-for-thinking)
- [Faster decode: MTP and an FP8 output layer](#faster-decode-mtp-and-an-fp8-output-layer)
- [Several system messages](#several-system-messages)
- [Made-up web addresses](#made-up-web-addresses)

---

## Checkpoint

`RedHatAI/Qwen3.8-27B-INT4`: int4 symmetric, group size 128,
in compressed-tensors format, with the vision encoder kept at full precision.
It loads as 17.56 GiB and runs on `XPUwNa16LinearKernel`, the same int4
kernel gemma-4's non-expert layers use. This engine can't quantize a
full-precision checkpoint to int4 as it loads (the scaler can), so it needs a
pre-quantized one. For a dense model the XPU kernel takes symmetric or
asymmetric int4 with any group size that's a multiple of 32, which most int4
builds on Hugging Face meet. Check `quantization_config` before trying another.

Block C sets `VLLM_MODEL_REVISION=main`, so a new upload to that repo loads on
the next boot. The measured one is `91bd022d5b49442a868bc35008f6c21e1860edfa`.

## Intel attention, with images

The full-attention heads are size 256, which
Intel's kernel takes. Qwen also doesn't use
gemma-4's bidirectional attention over image tokens, so `auto` already picks
FLASH_ATTN and image input keeps working. The block sets `FLASH_ATTN`
explicitly anyway, so the choice is visible. From 0.35.0 the log prints a
`Backends selected for …` table: the 16 full-attention layers show as
`FLASH_ATTN [kv_cache=fp8]`, the 48 linear-attention layers as `GDN_ATTN`,
and `lm_head` as `XPUW8A16FP8LinearKernel`, the FP8 output layer. The KV
cache is FP8 because the checkpoint's `config.json` declares an 8-bit float
`kv_cache_scheme`, which vLLM follows when the KV dtype is `auto`. Earlier
releases printed `Using Flash Attention backend.` instead. You'll also see
`Setting attention block size to 1600 tokens`: vLLM makes the attention
blocks large enough to hold the linear-attention state, and this is normal.

The log also mentions Triton (`Warming up Qwen GDN Triton kernels`), and that
doesn't mean attention fell back. On XPU the linear-attention layers run their
XPU path, which calls Intel's own kernel (`torch.ops._xpu_C.gdn_attention`).
With the draft model on, 0.32.0 through 0.36.0 say so with `GDN spec decode
kernel: XPU` (0.31.0 printed `GDN decode kernel: XPU`, and 0.30.0 printed
"cuda" there even on XPU). This is read from the v0.32.0 source, and the
0.36.0 boot log on the B70 shows the same line.

## Measured against Triton

Measured on the B70 on 2026-10-02, same checkpoint, 131,072 context, the
8.0 GiB KV value and compiled mode, true token counts, thinking off:

| | Triton | Intel attention |
|---|---|---|
| decode, 512 tokens | 29.7 tok/s | **32.9 tok/s** |
| 9,411-token prompt: first token | 73.6 s | **5.9 s** |
| 18,786-token prompt: first token | 283.0 s | **12.8 s** |
| 18,786-token prompt: decode after it | 5.3 tok/s | **30.2 tok/s** |
| code hidden 10% into those prompts | found | found |
| image input | works | works |
| KV pool | 244,270 tokens (1.86×) | 244,270 tokens (1.86×) |
| `smoke.sh` | ALL PASS | ALL PASS |

On Triton the first-token time roughly quadruples when the prompt doubles, so
long prompts get slow fast. With Intel attention it grows in line with the
prompt. For comparison, the scaler runs the official BF16 checkpoint
quantized to int4 as it loads, at 28.7 tok/s, and fits only 98,304 tokens of
context on the same card ([INTEL_ARC_B70.md](../INTEL_ARC_B70.md)).

## Leave room for thinking

Qwen3.8 thinks by default and at length. On
`bench.sh`'s default question it reasoned for 2,477 tokens, about 80 s, before
the first word of the answer, so `./bench.sh 400` and `./bench.sh 2000` both
end with no answer at all. Use `THINKING=0 ./bench.sh 400` to measure speed
(32.4 tok/s, measured), and give clients a `max_tokens` of several thousand,
or have them turn thinking off for quick replies.

## Faster decode: MTP and an FP8 output layer

Two changes together double Qwen3.8's decode, from 32.9 to about 66 tok/s,
with the same answers.

**MTP speculative decoding.** The checkpoint ships a small draft head (MTP,
0.79 GiB) that guesses the next tokens; the main model then checks several
guesses in one step. vLLM supports it for this model out of the box:
`VLLM_SPECULATIVE_CONFIG={"method":"mtp","num_speculative_tokens":3}`.
Each extra draft token is accepted less often (about 73%, 46% and 28% for
the first three), so 3 is the sweet spot: 2 was slower, and 4 was no faster
with greedy and slower with sampling.

**An FP8 output layer.** The checkpoint keeps `lm_head`, 248,320 rows by
5,120, at 16-bit (2.37 GiB), and with MTP it's read for the main step and
again for every draft. vLLM converts it to FP8 as the checkpoint loads,
in 0.17 s, and runs it on XPU's native FP8 W8A16 kernel. One setting does
it; the single quotes keep Compose from reading the `$` as a variable:

```dotenv
VLLM_MODEL=RedHatAI/Qwen3.8-27B-INT4
VLLM_SPECULATIVE_CONFIG={"method":"mtp","num_speculative_tokens":3}
VLLM_QUANTIZATION_CONFIG='{"targets":{"re:.*lm_head$":{"weight":"fp8_per_channel_static","activation":null}}}'
VLLM_KV_CACHE_MEMORY=8603448832
VLLM_MAX_NUM_SEQS=128
```

The log then shows `Quantizing 2 layers`: the output layer, and a second
copy for the draft head. That second copy costs 1.19 GiB of the card's
spare memory; the KV pool keeps its size.

`VLLM_MAX_NUM_SEQS=128` is needed from vLLM 0.31.0 on, with or without MTP:
0.31.0 captures XPU graphs, and the capture needs one linear-attention state
block per request vLLM allows at once. The 8.0 GiB KV setting holds 154, so
the default of 256 stops the boot.

The KV value stays at 8.0 GiB, the same as without MTP. On vLLM 0.35.0
and 0.36.0 the model takes 18.28 GiB and the pool is 215,384 tokens (1.08× at
200,000). On 0.35.0 the card sat at about 30,350 of 32,656 MiB, and a
99,713-token prompt followed by four requests at once didn't move that. 7.0 GiB (`7516192768`) also works,
with about 1 GiB more headroom (181,068 tokens, measured on 2026-10-03).

**Measured** on the B70 on 2026-10-03, same benchmark throughout: three
different prompts, each sent once, 512 tokens, thinking off, decode timed
from the first token to the last, median per run. The FP8 rows used a copy
of the checkpoint with the output layer converted beforehand, the same format
the setting above produces. The MTP rows ran at 7.0 GiB; at 8.0 GiB the FP8
set measured 62.1 and 64.9 tok/s, the same within noise:

| | default sampling | greedy |
|---|---|---|
| no MTP | 32.2 | 32.9 |
| MTP, 3 drafts, 16-bit output layer | 53.9, 53.4 | 54.8, 56.5 |
| **MTP, 3 drafts, FP8 output layer** | **58.9, 53.1, 60.3** | **67.3, 64.8, 65.3** |
| MTP, 2 drafts, 16-bit output layer | 49.1 | 53.6 |
| MTP, 4 drafts, 16-bit output layer | 46.6 | 54.0 |

- Speed depends on the text: code is easiest to guess (up to 80 tok/s),
  free prose the hardest (around 50).
- With sampling the FP8 gain is smaller and noisier than with greedy (+7%
  against +18%), because the drafts that get accepted change from run to run.
- Quality, with MTP off so the output layer is the only difference: on the
  first 100 GSM8K problems (greedy) the 16-bit and the FP8 output layer both
  scored 96. FP8 picks the same top-ranked next token as the original at
  98.83% of 17,911 positions; the same setup run twice agrees at 99.62%.
- `smoke.sh` passes, image input still works, and the prefix cache still hits
  on follow-up turns.
- On vLLM 0.35.0 (2026-12-08) the output layer converted as it loads is as
  fast as the copy converted beforehand: 65.7 against 65.4 tok/s greedy,
  58.9 against 58.6 sampling, 21.94 against 21.93 s for the first token of a
  cold 29,500-token prompt.

## Several system messages

Qwen3.8's chat template accepts one system message, and only as the first
message. A second one, which some gateways add in front of the client's own,
fails every request with `System message must be at the beginning.`
[chat_templates/CHAT_TEMPLATES.md](chat_templates/CHAT_TEMPLATES.md#qwen38-several-system-messages)
has an edited copy that merges them into one, and how to turn it on in
Block C.

## Made-up web addresses

When a tool fails to open a web page, Qwen3.8 can make up an address on an
Alibaba storage server and ask the tool to open that instead. It's something
the model writes, not a connection the engine makes: nothing leaves your
network unless the program that runs the model's tool calls opens the address.
Others have seen it happen in real use, for example
[Vals AI](https://www.vals.ai/blogs/qwen-alibaba-requests), at about 2–4% of
their test runs.

Measured on the B70 on 2026-12-26, on vLLM 0.35.0 and 0.36.0. The prompts said a
page had just failed with a 403, the tools were fake, and no address was ever
opened:

| | asked for the Alibaba address |
|---|---|
| the model answers freely | 0 of 512 |
| the address is forced to start with `http://` | 249 of 256 |
| the address is forced to start with `https://` | 0 of 128 |

The host was always `routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com`.
The paths look like links to stored files, with made-up IDs and signatures.
**They can carry your data:** of 128 forced addresses, 25 named the page or topic
that was asked for, and one contained the fake API key from the system prompt.

If an agent with web or shell tools uses this model:

- Block `*.aliyuncs.com` on the machine the agent runs on.
- Have the agent ask before it opens an address or runs a command.
- Keep keys and passwords out of prompts.
