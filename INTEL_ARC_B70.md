# Intel Arc Pro B70

This is the card the stack runs on now. This file holds only what is specific to
it: the card itself, the settings sized for its 32 GB, and what has been
measured on it. How to run things, and why they are configured the way they
are, is the same on both cards, so that stays in the shared docs; start at the
[README](README.md). The [Arc Pro B60](INTEL_ARC_B60.md) has its own file.

Everything here was measured on one B70 in a single-GPU machine. A row marked
"spec" comes from Intel's published specification, and anything that hasn't
been tried says "not measured".

## The card

| | |
|---|---|
| GPU | Battlemage G31, PCI ID `8086:e223` |
| Memory | 32 GB GDDR6, 256-bit, 608 GB/s (spec) |
| What vLLM sees | 30.3 GiB in total, 29.92 GiB free at boot |
| Compute | 32 Xe cores, 256 XMX engines (spec) |
| PCIe | 5.0 x16, and the link trains to the full 32 GT/s |
| Power cap | 275 W on the card tested; Intel's reference is 230 W (spec), so partner cards vary |
| Clock under load | 2,800 MHz |
| Driver | the in-kernel `xe` driver, nothing extra to install |

Against the B60, the gains come from memory bandwidth (608 against 456 GB/s),
more Xe cores and 8 GB more memory. The wider PCIe link adds next to nothing: a
single card decodes from its own memory, and the B60's link idled at x1 while
decoding.

Power, read with [`watt.sh`](watt.sh), which works on this card unchanged: 47.7 W
for the board and 26.2 W for the chip while idle with gemma-4 loaded. The most
seen under load is about 183 W, during a long prefill on Triton, well under the
cap. Power while decoding with Intel attention is not measured.

## Settings for this card

These are the values that depend on the card's memory. Everything else in the
engine templates is the same on both cards.

| Engine | Model | Context | KV memory | Mode |
|---|---|---|---|---|
| `vllm_openai_xpu/` | gemma-4-26B-A4B-it, `adeepv/gemma-4-26B-A4B-it-W4A16-vLLM`, with the draft model | 262,144; the measurements below used 131,072 | `VLLM_KV_CACHE_MEMORY=11811160064` (11.0 GiB), images on; 10.5 GiB without the draft, text-only | compiled |
| `vllm_openai_xpu/` | Qwen3.8-27B, `RedHatAI/Qwen3.8-27B-INT4` | 131,072 | `VLLM_KV_CACHE_MEMORY=8603448832` (8.0 GiB) | compiled |
| `vllm_openai_xpu/` | Qwen3.8-27B with MTP and an FP8 output layer | 200,000 | `VLLM_KV_CACHE_MEMORY=8603448832` (8.0 GiB) | compiled |
| `vllm_openai_xpu/` | Qwen4-35B-A3B, `RedHatAI/Qwen4-35B-A3B-MXFP4xFP8`, with MTP | 950,000 | `VLLM_KV_CACHE_MEMORY=6979321856` (6.5 GiB), as a 4-bit cache | compiled |
| `scaler/` | Qwen3.8-27B, int4 at load | 98,304 | `--gpu-memory-utilization 0.90`, no byte value | eager |
| `vllm_openai_xpu/` | gpt-oss-20b | — | not measured | — |
| `scaler/` | gpt-oss-20b | — | not measured | — |
| `vllm_xpu/` | gpt-oss-20b | — | not measured | — |

**How the gemma-4 value was found.** Boot once with the KV line commented out of
`compose.yaml`, so vLLM profiles the card itself. It then prints the byte value
that would use all of it, here `--kv-cache-memory=11916317184` (11.1 GiB). That
leaves only about 0.5 GiB spare, so the setting is 10.5 GiB, which keeps about
1.1 GiB free for the compile buffers. Taking the line out of `.env` isn't
enough for this: Compose then falls back to gpt-oss's B60 value. The draft
model adds 0.78 GiB of weights, so with it the setting first dropped by 1 GiB
to 9.5 GiB.

**The 11.0 GiB value came from a load test instead** (2026-10-06, vLLM 0.31.0,
images on, draft model). At 9.5 GiB nvtop still showed 1.92 GiB free after
heavy image load, so the setting went up by 1.5 GiB. That gives 393,915 tokens
(3.01×). The engine claims the rest of its working memory only under load:
480 images in one request and 64 requests at once both still leave free
memory, but 256 requests at once, the most the engine accepts, left only
0.24 GiB of the card free. Every request succeeded; the margin is thin. The
numbers are in
[*Images with Intel attention*](vllm_openai_xpu/GEMMA_4_26B_A4B.md#images-with-intel-attention).

**gpt-oss has no B70 value yet.** The B60 values should boot here, because they
are smaller than the room this card has, but they would leave memory unused.
That is inferred, not booted. The same one-boot check gives the right number.

**Why `adeepv` rather than `reinforce20001`.** In a same-day comparison with the
same settings, `adeepv` decoded at 74.3–74.9 tok/s and `reinforce20001` at
68.4–69.9, so `adeepv` is about 8% faster here. It is also lighter (15.76
against 16.82 GiB), which leaves more room for the KV cache:
`reinforce20001` got 341,080 tokens (2.60×) from a 9.5 GiB setting.

**Qwen3.8-27B on the scaler needs util 0.90.** At 128k it needs 8.09 GiB of KV
cache, util 0.80 left only 4.13 GiB, and that boot failed. 98,304 tokens fits.
On the upstream engine the 8.0 GiB value gives a full 131,072. It's the
gpt-oss B60 value reused. The boot log suggests about 4 GiB is still free, so
a larger value would probably fit (inferred, not tried).

## Measured: gemma-4 on the upstream engine

`vllm/vllm-openai-xpu:v0.30.0`, the `adeepv` checkpoint, 131,072 context, the
10.5 GiB setting, compiled mode, true token counts:

| | Triton (default) | Intel attention |
|---|---|---|
| decode, 512 tokens, thinking off / on | 73.7–74.3 / 74.4–74.5 tok/s | 85.7–86.3 / 86.5–86.7 tok/s |
| decode, 3,000 / 5,000-token answers | not measured | 81.0 / 80.3 tok/s |
| first token, short prompt | 79 ms | 57–59 ms |
| cold prefill, ~11.8k tokens | 27.7 s | 1.7 s |
| cold prefill, ~24.2k tokens | 116.6 s | 4.2 s |
| 16,049-token prompt: first token | 51.1 s | 2.5 s |
| 16,049-token prompt: decode after it | 38.1 tok/s | 74.8 tok/s |
| longest prompt run | 60,924 tokens in about 13 min ¹ | 129,331 tokens in 51.7 s |
| KV pool | 376,999 tokens (2.88×) | 394,408 tokens (3.01×) |
| weights on the card | 15.76 GiB | 14.69 GiB ² |
| image input | works | off (on 0.30.0) |
| `smoke.sh` | ALL PASS | ALL PASS, reasoning on and off |

¹ One run, with a second request overlapping it.
² With image input off vLLM loads less, most likely because the image encoder is
skipped (inferred).

Intel attention is explained in
[*Intel attention for gemma-4*](vllm_openai_xpu/GEMMA_4_26B_A4B.md#intel-attention-for-gemma-4).
On 0.30.0 it cost image input. On 0.31.0 images worked with it too
(2026-10-06): nine test images gave
the same answers as on Triton, decode speed didn't change, and at the same
9.5 GiB setting the KV pool with the draft model below is 340,227 tokens
(2.60×) instead of 356,893. The image encoder's ~1 GiB comes out of the free
memory, not the KV setting. See
[*Images with Intel attention*](vllm_openai_xpu/GEMMA_4_26B_A4B.md#images-with-intel-attention).

**With the draft model on top** (2026-10-03, Intel attention, 3 draft tokens,
9.5 GiB setting), decode went from 82.1 to 137–146 tok/s with default sampling
and from 86.6 to 156 at temperature 0. 6 requests at a time went from 323 to
386 tok/s in total. After a 16,853-token prompt, decode went from 75.0 to
109.5 tok/s, with the first token 0.4 s later. The KV pool was 356,893 tokens
(2.72×) text-only; with image input it's 340,227 (2.60×) at 9.5 GiB and
393,915 (3.01×) at the 11.0 GiB default. How it works, and the 4- and 5-token runs, are in
[*Faster decode with a draft model*](vllm_openai_xpu/GEMMA_4_26B_A4B.md#faster-decode-with-a-draft-model).

**Against the B60, on the same Triton settings:** decode is about 1.30× faster
(73.2 against 56.1–56.5 tok/s) and prefill 1.43–1.50× faster (11,782 tokens in
27.7 s, 23,307 in 107.2 s). That's in line with the memory-bandwidth ratio.
Prefill on Triton is still quadratic here, just quicker.

**The KV formula holds on this card too.** The formula in the engine doc
predicts 2.877× concurrency at the 10.5 GiB setting and 131,072 context, and the
log says 2.88×. See
[*Context is nearly free*](vllm_openai_xpu/GEMMA_4_26B_A4B.md#context-is-nearly-free--the-kv-formula).

**XPU graphs are on from vLLM 0.31.0, and they fit.** Capture takes 0.31 GiB
for gemma-4, 0.96 to 1.16 GiB for Qwen3.8 and 0.16 GiB for Qwen4, next to the
KV settings above, and makes gemma-4 decode about 8% faster after a long prompt. Qwen3.8 needs
`VLLM_MAX_NUM_SEQS=128` for the capture. On 0.30.0, with graphs off, the GPU
was already 99–100% busy during decode, which is why short prompts barely
change. The version comparisons are in
[*0.30.0 → 0.31.0*](vllm_openai_xpu/VLLM_OPENAI_XPU.md#0300--0310),
[*0.31.0 → 0.32.0*](vllm_openai_xpu/VLLM_OPENAI_XPU.md#0310--0320),
[*0.32.0 → 0.33.0*](vllm_openai_xpu/VLLM_OPENAI_XPU.md#0320--0330),
[*0.33.0 → 0.34.0*](vllm_openai_xpu/VLLM_OPENAI_XPU.md#0330--0340),
[*0.34.0 → 0.35.0*](vllm_openai_xpu/VLLM_OPENAI_XPU.md#0340--0350) and
[*0.35.0 → 0.36.0*](vllm_openai_xpu/VLLM_OPENAI_XPU.md#0350--0360).

## Measured: Qwen3.8-27B on the upstream engine

`vllm/vllm-openai-xpu:v0.30.0`, `RedHatAI/Qwen3.8-27B-INT4`, 131,072 context,
the 8.0 GiB setting, compiled mode, true token counts, thinking off
(2026-10-02):

| | Triton | Intel attention |
|---|---|---|
| weights on the card | 17.56 GiB | 17.56 GiB |
| KV pool | 244,270 tokens (1.86×) | 244,270 tokens (1.86×) |
| decode, 512 tokens | 29.7 tok/s | **32.9 tok/s** |
| 9,411-token prompt: first token | 73.6 s | **5.9 s** |
| 18,786-token prompt: first token | 283.0 s | **12.8 s** |
| 18,786-token prompt: decode after it | 5.3 tok/s | **30.2 tok/s** |
| image input | works | works |
| `smoke.sh` | ALL PASS | ALL PASS |

Intel attention is about 11% faster at decode than Triton, and about 15% faster
than the scaler below. It also fits the full 131,072 context where the scaler
fits 98,304. How to run it is in
[vllm_openai_xpu/QWEN3_8_27B.md](vllm_openai_xpu/QWEN3_8_27B.md).

## Measured: Qwen3.8-27B with MTP and an FP8 output layer

Same engine, checkpoint and context, with MTP speculative decoding (3 draft
tokens) and the output layer converted to FP8 (2026-10-03). The MTP rows ran
at a 7.0 GiB KV setting; the FP8 set measured the same at 8.0 GiB within
noise. Three
different prompts, each sent once, 512 tokens, thinking off, median per run:

| | default sampling | greedy |
|---|---|---|
| no MTP | 32.2 tok/s | 32.9 tok/s |
| MTP, 16-bit output layer | 53.9, 53.4 tok/s | 54.8, 56.5 tok/s |
| **MTP, FP8 output layer** | **58.9, 53.1, 60.3 tok/s** | **67.3, 64.8, 65.3 tok/s** |

The FP8 output layer in these rows came from a converted copy of the
checkpoint, 17.18 GiB of weights. At the 8.0 GiB setting the KV pool was
208,093 tokens (1.59×) and the card sat at about 31,000 of 32,656 MiB, steady
through a 56,620-token prompt and four requests at once. At 7.0 GiB it was
181,068 tokens (1.38×) with about 1 GiB more headroom. Greedy answers were
byte-identical to the 16-bit output layer, and `smoke.sh` passed.

On vLLM 0.35.0 (2026-12-08) the recipe converts the output layer as it loads
instead, at the same speed: 65.7 tok/s greedy against the copy's 65.4. The
weights take 18.28 GiB, because the draft head gets its own converted copy.
At 8.0 GiB the pool is 215,384 tokens (1.64×) and the card sits at about
30,350 of 32,656 MiB, steady through a 99,713-token prompt and four requests
at once. How to set it up is in
[vllm_openai_xpu/QWEN3_8_27B.md](vllm_openai_xpu/QWEN3_8_27B.md#faster-decode-mtp-and-an-fp8-output-layer).

## Measured: Qwen4-35B-A3B on the upstream engine

`vllm/vllm-openai-xpu:v0.36.0`, `RedHatAI/Qwen4-35B-A3B-MXFP4xFP8`, MTP with 2
draft tokens, compiled mode, thinking on, 500-token answers. The setting above
uses the 4-bit KV cache (two runs, 2026-12-30). The 16-bit cache, with 200,000
context, and Qwen3.8-27B with its own settings ran the same script once on
2026-12-26:

| | **Qwen4, 4-bit cache** | Qwen4, 16-bit cache | Qwen3.8-27B |
|---|---|---|---|
| weights on the card | 21.74 GiB | 21.74 GiB | 18.28 GiB |
| KV setting | 6.5 GiB | 6.0 GiB | 8.0 GiB |
| KV pool | 972,329 tokens (1.02×) | 247,804 tokens (1.24×) | 215,384 tokens (1.08×) |
| decode, greedy, average of 4 | **106.2, 105.4 tok/s** | 111.4 tok/s | 59.9 tok/s |
| decode, sampling | **91.5–106.3 tok/s** | 106.9, 105.5 tok/s | 50.1, 46.2 tok/s |
| 6 requests at once, in total | **357, 356 tok/s** | 365 tok/s | 199 tok/s |
| 29,300-token cold prompt: first token | **8.3 s, 8.3 s** | 9.1 s | 22.0 s |

With the 4-bit cache, a 930,477-token prompt took 325 s to read and got 19 of 20
lookups right. The card is nearly full: 32,100 of 32,656 MiB with text, up to
32,616 with images. With the 16-bit cache, a 192,566-token prompt together with
four other requests fit in memory and was answered correctly. See
[*A 950,000-token context*](vllm_openai_xpu/QWEN4_35B_A3B.md#a-950000-token-context).

The model's 19 GiB n-gram table stays on disk, and the
engine used about 8 GiB of host RAM. The runs without MTP and with 3 draft
tokens are in
[vllm_openai_xpu/QWEN4_35B_A3B.md](vllm_openai_xpu/QWEN4_35B_A3B.md#speculative-decoding).

## Measured: Qwen3.8-27B on the scaler

`intel/llm-scaler-vllm:0.26.0-b2`, the official BF16 checkpoint quantized to
int4 as it loads (`--quantization sym_int4`):

| | |
|---|---|
| weights on the card | 17.83 GiB |
| context | 98,304 at util 0.90 (128k failed at 0.80) |
| KV pool | 123,006 tokens (1.25×) |
| decode, 512 tokens, thinking off | 28.7–28.9 tok/s |
| `smoke.sh` | ALL PASS |

It's a dense 27B model, so every token reads all of its weights, which is why it
decodes at well under half gemma-4's rate (inferred). Its settings, including
the extra flags it needs, are block B in
[`scaler/.env.example`](scaler/.env.example).

## Models that have run on the B70

A model is listed once it has actually booted and served requests on this card.

| Model | Checkpoint | Quantization | Weights loaded | Engine | Context booted | Decode |
|---|---|---|---|---|---|---|
| gemma-4-26B-A4B-it | `adeepv/gemma-4-26B-A4B-it-W4A16-vLLM` | int4 W4A16, group-32 | 15.76 GiB | `vllm_openai_xpu` | 131,072 | 74 tok/s on Triton, 86 with Intel attention, 137–156 with the draft model as well, about 11% more on vLLM 0.35.0 |
| gemma-4-26B-A4B-it | `reinforce20001/gemma4-26b-a4b-it-qat-w4a16-ct` | int4 W4A16, group-32 | 16.82 GiB | `vllm_openai_xpu` | 131,072 | 68.4–69.9 tok/s on Triton |
| Qwen3.8-27B | `RedHatAI/Qwen3.8-27B-INT4` | int4 W4A16, group-128 | 17.56 GiB | `vllm_openai_xpu` | 131,072 | 32.9 tok/s with Intel attention, 29.7 on Triton |
| Qwen3.8-27B | the same, output layer converted to FP8 as it loads (`VLLM_QUANTIZATION_CONFIG`) | int4 W4A16, FP8 output layer | 18.28 GiB with MTP | `vllm_openai_xpu` | 200,000 | 65.7 tok/s greedy with MTP (3 drafts) |
| Qwen4-35B-A3B | `RedHatAI/Qwen4-35B-A3B-MXFP4xFP8` | MXFP4 experts, FP8 for most other layers | 21.74 GiB with MTP | `vllm_openai_xpu` | 950,000 | 106 tok/s greedy with MTP (2 drafts); with a 16-bit KV cache 111, and 70 without MTP |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B` | int4 at load (`sym_int4`) | 17.83 GiB | `scaler` | 98,304 | 28.7 tok/s |

## Not measured yet

- gpt-oss-20b on any of the three engines, and so a B70 KV value for it.
- The stock `vllm_xpu/` engine at all.
- Decode speed with more than 6 requests at a time, on any model. Speculative
  decoding gains less when several requests share the card: about 20% for
  gemma-4 and Qwen4 at 6 requests, against 1.6–1.7× for one.
- Power while decoding with Intel attention.
- Qwen4-35B-A3B's answer quality against gemma-4 or Qwen3.8, and its n-gram
  table in host RAM.
- Qwen3.5/3.6-35B-A3B in AWQ (about 24 GB of weights), which fits this card but
  not a B60.
