# Open Kernel Challenge

This repository contains my final scored work for both tracks of the Open Kernel Challenge on Muse Spark Open.

| Track | Hardware | Result | Files |
|---|---|---|---|
| Kernels, closed 5 November 2026 | One NVIDIA H200 | Overall rank 93 | [kernels/](kernels/) |
| Serving, closed 20 November 2026 | Eight NVIDIA H200 | 1.672× stock SGLang | [serving/](serving/) |

## Serving track

[serving/sglang-297e54fd.patch](serving/sglang-297e54fd.patch) is my final scored patch to SGLang.
It serves Muse Spark Open on eight NVIDIA H200 GPUs.
The serving track closed on 20 November 2026.

| Users | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| Speed-up over stock SGLang | 1.76× | 1.67× | 1.65× | 1.62× |

The final score is **1.672×**, job `9243e804b03a4ba0`. The best public score is 4.494×.

| Change | Score step |
|---|---|
| My kernel-track MoE and attention kernels in the server | First score, 1.331× |
| Sequence-parallel prefill on Hopper | +14.8% |
| Sliced pooler and unpooler at verify sizes | +3.7% |
| Prompt lookup, sharded draft projection, fused collectives | +3.3% |
| pf7 MoE kernel for mid-size prefills | +2.1% |

[serving/README.md](serving/README.md) has the full results, the patch contents and what the top entries did that I missed.

# Kernel track

Each Python file in `kernels/` builds its CUDA kernels for one NVIDIA H200.

## Results

Speed-up compares each kernel with stock SGLang.
The table lists my best scored run for each board.
Ranks are the final values after the organizers' review, read on 12 November 2026.

| Board | Kernel file | Speed-up | Final rank | Job ID |
|---|---|---|---|---|
| Decode layer | [muse_decode_layer.py](kernels/muse_decode_layer.py) | 2.297× | 105 of 1,296 | `92b2961dcb7d4888` |
| Attention decode | [muse_attention_decode.py](kernels/muse_attention_decode.py) | 2.731× | 84 of 1,379 | `609f3fb0074244eb` |
| MoE, W4A16 | [muse_moe_w4a16.py](kernels/muse_moe_w4a16.py) | 2.400× | 203 of 1,422 | `fa71127eb0e844da` |
| BF16 projections | [muse_bf16_proj.py](kernels/muse_bf16_proj.py) | 1.596× | 79 of 1,740 | `384dce8f584741df` |
| Prefill layer | [muse_prefill_layer.py](kernels/muse_prefill_layer.py) | 1.922× | 91 of 895 | `4e0002f8678540f2` |

The final overall rank is **93**. The organizers publish only the top of the overall board, not its total.
The files retain the final scored code, technical comments, and experiment references.

## Best scored profile

![Best scored kernels: results, decode layer steps, and GPU profile times](assets/best-scored.png)

The image shows the saved GPU profiles.
For decode batch 32 with sliding attention, the kernel times total 158.3 µs.
GPU busy time is 153.2 µs because kernels overlap.
The benchmark mean is 150.7 µs.
The image uses benchmark means for the times marked “judged”.

The source files give these corrections to the image's warp labels:

| Component | Correct warp count |
|---|---|
| Decode layer boundaries at batch 32 | 32 warps for each boundary kernel. |
| Fused pooler and router | 12 warps per thread block. |
| Small MoE builds | The batch-8 build uses 10 warps. Batches 5–7 can use this build after self-tests. Other small builds use 9 warps. |

## My changes

Source comments identify my changes with `ethduke` or `Change by ethduke`.
The main changes are:

| Kernel | Changes |
|---|---|
| Decode layer | The build uses the attention board flags. MID serves 5–8 tokens, and narrow sk2 serves one token. Projection size selection extends after self-tests. The batch-16 and batch-32 graft paths stay on. Attention uses FP16 QKᵀ, and SwiGLU uses fast tanh. Programmatic dependent launch links rq GEMMs, and unfused sk2 kernels read activations directly. |
| Attention decode | Query length 8 uses FP16 QKᵀ and approximate exp2. The full-layer verify path uses the base attention kernels. |
| MoE | SwiGLU uses fast tanh. After self-tests, the batch-8 build also serves 5–7 tokens. |
| BF16 projections | prepare() compares each kernel choice with FP64 results on normal inputs and inputs at 30 times the normal scale. It selects the default choice if a test fails. |
| Prefill layer | Attention uses approximate exp2. kernel_fn() sets the primary CUDA context on new threads. The lazy-rescale threshold increases from 0.75 to 1.5 in log2 units. |

Two parallel agents supplied the final decode layer changes.
[METHOD.md](METHOD.md) describes the fork-and-flush rounds and their measured results.

## Accuracy and measurement

The kernels use approximate math and FP16 accumulation in some attention paths.
The kernel rules of 3 November 2026 permit these methods.
All five scored runs passed the judge's correctness tests.
The kernels target the challenge shapes and the NVIDIA H200.
Some sizes use fallback paths.

Board scores vary between runs.
Paired checks compare each candidate with its parent on the same inputs.
A/A checks and identical kernel builds measure timing noise.
Two separate paired checks confirmed the final decode layer changes.

## Sources and license

These files contain third-party kernels, which provide most of the performance gain.
[NOTICE](NOTICE) identifies the source repositories, authors, components, and licenses.
The source files retain their attribution comments.

The repository uses [Apache License 2.0](LICENSE).
[NOTICE](NOTICE) and the source files also contain the applicable MIT and BSD-3-Clause notices.

# Runs and agent traces

| Dataset | Contents |
|---|---|
| [paradigmxyz/muse-spark-open-kernel-challenge](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge) | The organizers' record of every scored run in both tracks, with code, flags and scores. My runs have `github_login` `ethduke`. |
| [ethduke/okc-gpu-kernel-sglang-agent-traces](https://huggingface.co/datasets/ethduke/okc-gpu-kernel-sglang-agent-traces) | My coding-agent traces from both tracks, with judge runs, code edits and negative results. Licensed CC BY 4.0. |
