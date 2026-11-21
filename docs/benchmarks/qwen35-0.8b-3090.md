# Qwen3.5-0.8B (Float16) on one RTX 3090: batched decode, Skein against llama.cpp and vLLM

Round 84, 2026-11-21, all in one session. RTX 3090 24 GB, driver 580.196.07.

| Contender | Weights | Path |
|---|---|---|
| Skein, ggml-cuda | `~/models/qwen35-0.8b-bf16` loaded as Float16 | `tools/benchmarks/qwen38-27b/skein_batch.php`: one `Generator` with 32 slots, B fibers, each a `generate()` of its own 128-token prompt (the 27B baseline's ids, rotated by 7 a sequence), 128 new tokens, greedy |
| llama.cpp `29b52d3` (scratch clone) | the same checkpoint as F16 GGUF | `llama-batched-bench -ngl 99 -c 8448 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8,16,32`, TG phase. Its prompts are its own, not the ids above |
| vLLM 0.26.0 (torch 2.11.0+cu128) | the same HF checkpoint, `dtype float16` | `tools/benchmarks/qwen35-0.8b/vllm_batch.py`: offline `LLM.generate` of B prompts (the same ids), `max_tokens` 128, temperature 0, CUDA graphs on, `VLLM_USE_FLASHINFER_SAMPLER=0` (its sampler does not JIT-compile here) |

Every run was under `systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0`.

## Aggregate decode tokens/s

Decode is counted from the moment every sequence has its first token, as llama.cpp's TG phase counts it. For vLLM it is B * 127 / (the time of
128 tokens - the time of 1 token).

| B | Skein | llama.cpp TG | vLLM | Skein before round 84 |
|---|---|---|---|---|
| 1 | 242.9 | 303.3 | 248.6 | 239.5 |
| 2 | 410.0 | 560.0 | 637.8 | 396.4 |
| 4 | 675.6 | 902.4 | 1,108.4 | 621.7 |
| 8 | 946.7 | 1,405.0 | 1,997.5 | 818.3 |
| 16 | 1,192.7 | 1,922.6 | 3,700.7 | 962.7 |
| 32 | 1,249.6 | 2,442.9 | 6,531.3 | 797.3 |

End to end, prompts included (Skein; vLLM): B = 1 222.9; 218.9, 2 387.5; 503.6, 4 617.2; 898.9, 8 861.2; 1,608.0, 16 1,087.7; 2,996.8,
32 1,144.3; 5,145.2.

Per sequence (Skein): 242.9 / 205.0 / 168.9 / 118.3 / 74.5 / 39.0 tok/s.

Coalescing (Skein, each B's warm-up and measured rounds): 2 calls a run at B = 2 (266 calls, 134 runs), 4.0 at B = 4 (534 in 134), 8.0 at B = 8
(1,070 in 134), 16.0 at B = 16 (2,142 in 134), 32.0 at B = 32 (4,286 in 134). Every step of every sequence ran in one run with the others.

The single-stream Generator without slots does 302 tok/s on this model (round 84, host-time pass); B = 1 here goes through the slot pools.

Files: `runs/r84/batch/q08-skein-final.jsonl`, `q08-skein.jsonl` (before), `q08-llama.txt`, `q08-vllm.jsonl`.

## One batched step at B = 32 (round 84)

Measured with nsys (`GGML_CUDA_DISABLE_GRAPHS=1` to see each kernel) and `SKEIN_GGML_TRACE=1` (graphs on).

| | before | after |
|---|---|---|
| kernels a step | 1,776 | 1,477 |
| GPU busy a step | 27.5 ms | 17.3 ms |
| the plugin's compute, graphs on | 26.6 ms | 17.0 ms |
| host between two runs (no GPU work) | 12.9 ms | 8.3 ms |
| step | about 40 ms | about 25.6 ms |

What changed, by general rules:

1. **Products with more than 16 rows of a Float16 or BFloat16 weight** (plugins/ggml `Tr::mul_mat_f32`). ggml-cuda gives these to cuBLAS,
   which at Float32 precision converts the whole weight to Float32 at every run: 6 of the 27 ms. They now run in parts of 16 rows on
   ggml-cuda's own kernels, while the parts read fewer bytes than the conversion moves (up to 64 rows). The parts have the numerics of 16 rows.
2. **Attention over slot pools with several rows**: the rows' slots are gathered with one get_rows, and one flash attention runs with a mask
   per row. Before, there was one flash attention per row and layer (192 at B = 32, 4.6 ms), joined by concats.
3. **Argmax**: about 44 passes over [vocabulary, B] went down to about 24. `x == x` (IsNan) is now `step(|x| + 1)` instead of 12 passes; the
   first index of the largest is now `(1 + sgn(x - m)) * (n - iota)`, broadcast instead of copied; the NaN count needs one pass fewer.
4. **The batcher's compatibility check** (core `launch()`): it was run against the head of the queue on every poll of every waiting call,
   comparing every input: at B = 32 that was a third of the host's time. It is now done once per call and head.
5. **A concat of one operand with itself** is now one REPEAT. On the 27B at B = 8, the linear attention's q and k heads were repeated for its
   value heads with 1,536 concat kernels a step, because ggml-cuda runs a concat of a batch as one kernel per row.

What remains, B = 32:
- **GPU, 17.3 ms busy.**
  - The products: 4.8 ms, two parts of 16 rows each.
  - The gated-delta states:
    - gathered out of the pool with get_rows: 1.5 ms;
    - written back with set_rows: 1.5 ms;
    - read by the kernel: 1.5 ms.

    That is 1 MB a row and layer each way; llama.cpp copies its states as well.
  - Argmax: about 2.5 ms.
  - Attention: 0.8 ms.
- **Host, 8.3 ms a step, about 260 µs a row.** Profiled with an in-process sampler (perf is off on this machine):
  - No single function dominates. The main parts are each call's two `sk_run`s (the project's pipeline and its stage) with their bindings, name strings and hash maps, an eventfd channel per call, and PHP's generator and fiber switches.
  - Each row's next step depends on its own token, so this host time is not overlapped with the GPU.
  - Halving it means reworking the per-call path, which is not a one-rule fix.
- **Against vLLM.** vLLM's figure grows almost linearly with B. Its batched step costs about what one row costs, because its sampler, its paged attention and its whole-step CUDA graph run without per-row host work.

## Commands

```
# Skein (B list, new tokens, prompt tokens)
tools/benchmarks/qwen38-27b/skein_batch.sh $B out.peak ~/models/qwen35-0.8b-bf16 ggml-cuda:0 1,2,4,8,16,32
# llama.cpp
llama-batched-bench -m qwen35-0.8b-f16.gguf -ngl 99 -c 8448 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8,16,32
# vLLM (~/vllm-env)
VLLM_USE_FLASHINFER_SAMPLER=0 python tools/benchmarks/qwen35-0.8b/vllm_batch.py ~/models/qwen35-0.8b-bf16 1,2,4,8,16,32
```
