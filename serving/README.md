# Serving track

This folder contains my final scored patch for the serving track.
The patch changes SGLang so that it serves Muse Spark Open faster on one node with eight NVIDIA H200 GPUs.
The serving track closed on 20 November 2026.

| File | Contents |
|---|---|
| [sglang-297e54fd.patch](sglang-297e54fd.patch) | The patch, 351,656 bytes, 23 files under `python/sglang/`. sha256 starts `4385591d48a57745`. |
| [flags.txt](flags.txt) | The launch flags of the scored run. The last two lines are mine; the rest are the organizers' base line. |

## Result

The final score is **1.672×** stock SGLang, job `9243e804b03a4ba0`.
The organizers published the run as [pull request 148](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/148) of 356 on the public board.
The best public score is 4.494×.

| Users | 1 | 4 | 16 | 32 |
|---|---:|---:|---:|---:|
| Stock SGLang, tokens/s per GPU | 6,512 | 9,887 | 12,298 | 12,638 |
| This patch, tokens/s per GPU at stock's per-user speed | 11,433 | 16,558 | 20,230 | 20,433 |
| Throughput relative to stock | 1.76 | 1.67 | 1.65 | 1.62 |

The judge reported decode KL 0.011 (limit 0.035), prefill KL 0.047 (limit 0.11) and GPU memory 3.2 GB under stock.

## Score by scored run

| Date (UTC) | Score | Step | Added |
|---|---|---|---|
| 12 Nov | 1.331× | | MoE and attention kernels from the kernel track |
| 14 Nov | 1.520× | +14.2% | Sequence-parallel prefill |
| 15 Nov | 1.529× | +0.6% | Its token threshold lowered from 2048 to 1024 |
| 16 Nov | 1.585× | +3.7% | Sliced pooler and unpooler at verify sizes |
| 17 Nov | 1.606× | +1.3% | Prompt lookup for the draft tail |
| 18 Nov | 1.630× | +1.5% | Sharded draft context projection |
| 19 Nov | 1.638× | +0.5% | Fused sequence-parallel collectives |
| 20 Nov | 1.672× | +2.1% | pf7 MoE kernel for 512–8192-token prefills |

Sequence-parallel prefill gave more than all the later steps together.

## What the patch contains

The kernels and collectives test themselves at start-up on every GPU and fall back to the stock path if a test fails.

| Part | File in the patch | What it does |
|---|---|---|
| MoE experts | `srt/layers/okc_moe.py` | NVFP4 W4A16 expert kernels from one weight bank. They replace the Marlin path. |
| MoE for mid-size prefills | `srt/layers/okc_pf7.py` | Two persistent W4A16 kernels on warpgroup MMA for prefills of 512 to 8,191 tokens. |
| Verify attention | `srt/layers/attention/okc_attn.py` | A CUDA kernel for the full-attention layers in DFlash verify steps. It keeps stock's rounding points. |
| Sequence-parallel prefill | `srt/layers/layernorm_sp.py`, `srt/layers/okc_sp_moe.py` | Turns on SGLang's LayerNorm sequence parallelism on Hopper. The expert input is all-gathered and the partial sums are reduce-scattered. |
| Fused collectives | `srt/layers/okc_sp_symm.py` | All-gather + GEMM and GEMM + reduce-scatter on torch symmetric memory. Each half has its own test. |
| Sliced pooler and unpooler | `srt/layers/okc_verify_shard.py` | Each GPU reads its slice of the two BF16 weights at small batch sizes, then a multicast gather joins the slices. |
| Sharded draft projection | `srt/speculative/okc_fc_shard.py` | Each GPU projects its own rows of the DFlash context before the gather. |
| Prompt lookup | `srt/speculative/okc_ngram.py` | Replaces the draft tail with the tokens that followed the same 8–24-token suffix earlier in the request. A miss keeps the DFlash draft. |

## Apply

```bash
git clone https://github.com/sgl-project/sglang && cd sglang
git checkout 297e54fd
git apply /path/to/sglang-297e54fd.patch
```

Start the server with the flags in [flags.txt](flags.txt).
The server log prints a PASS or FAIL line for most parts.

## What the top entries did that this patch does not

I compared the patch with the organizers' [conclusion post](https://www.paradigm.xyz/writing/muse-spark-open-kernel-challenge-conclusion) and the winning pull request.

| Technique | This patch |
|---|---|
| KV cache retune (`--swa-full-tokens-ratio`, free out-of-window slots) | Not used. I proposed a ratio of 0.3 on 13 November and did not send it. |
| Verify steps carried inside prefill batches | Not used. I rejected mixed batches because stock falls back to one-token decode. |
| Hot experts copied or lent to other GPUs | Not used. |
| Direct writes into other GPUs' memory, with transfers overlapped with compute | Not used. The fused collectives here are a weaker form. |
| Merged one-token cache copies to host memory | Found on 19 November, not built. |
| Draft trees | Not built. |

I never obtained an 8×H200 node of my own, so I judged these ideas from estimates and not from a profile.

## Accuracy and measurement

Serving patches must be lossless within the judge's tolerances, so the approximate math of the kernel track is not used here.
The scored run passed the judge's KL and agreement tests.
A check's score varies by 3–5% from day to day.
From 16 November I compared each candidate with a control sent in the same hour.
