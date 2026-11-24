# Qwen3.5-0.8B (Float16) on one RTX 3090: batched decode, Skein against llama.cpp and vLLM

Round 85, 2026-11-21, all in one session, each run under a lock that kept other GPU work off the card (round 84's tables are kept below). RTX 3090
24 GB, driver 580.196.07.

| Contender | Weights | Path |
|---|---|---|
| Skein, ggml-cuda | `~/models/qwen35-0.8b-bf16` loaded as Float16 | `tools/benchmarks/qwen38-27b/skein_batch.php`: one `Generator` with 32 slots, B fibers, each a `generate()` of its own 128-token prompt (the 27B baseline's ids, rotated by 7 a sequence), 128 new tokens, greedy |
| llama.cpp `29b52d3` (scratch clone) | the same checkpoint as F16 GGUF | `llama-batched-bench -ngl 99 -c 8448 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8,16,32`, TG phase. Its prompts are its own, not the ids above |
| vLLM 0.26.0 (torch 2.11.0+cu128) | the same HF checkpoint, `dtype float16` | `tools/benchmarks/qwen35-0.8b/vllm_batch.py`: offline `LLM.generate` of B prompts (the same ids), `max_tokens` 128, temperature 0, CUDA graphs on, `VLLM_USE_FLASHINFER_SAMPLER=0` (its sampler does not JIT-compile here) |

Every run was under `systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0` (round 84: 30G).

## How the figures are measured (round 87): pinned to the GPU's NUMA node, five runs

This machine has two sockets (Xeon E5-2697 v3, NUMA nodes 0: CPUs 0-13,28-41 and 1: CPUs 14-27,42-55); the RTX 3090 hangs off node 0
(`nvidia-smi topo -m`). llama-batched-bench's spread at B = 32 (2,443, 1,925, 1,589, 1,281 in earlier rounds) was where the scheduler put it,
not the clocks (P0, 1,980 MHz throughout) or the load (1.4):

| llama-batched-bench, B = 32, TG tok/s | five runs |
|---|---|
| unpinned (default threads) | 2,401, 1,529, 1,251, 1,308, 2,432 |
| unpinned, `-t 8` | 1,247, 1,272, 1,300, 1,255, 1,247 |
| `numactl --cpunodebind=0 --membind=0` | 2,430, 2,427, 2,428, 2,432, 2,432 |
| `numactl --cpunodebind=1 --membind=1` | 1,269, 1,295, 1,290 (three runs) |

llama.cpp's host thread on the far node halves its batched decode (its host work at B = 32 sits between the steps: every launch and
synchronization crosses the socket link). Skein is not sensitive to it: B = 32 unpinned 1,897-1,950 (five runs, before round 87's pass cap),
node 0 2,586-2,602 and node 1 2,577-2,598 (three runs each, after it). From round 87 every contender runs under `numactl --cpunodebind=0
--membind=0` (the GPU's node: best for each), each figure the median of five runs with the range beside it. Skein does not choose a node
itself: it gains nothing measurable here, and a node is a deployment's choice (the same command line pins it).

## Round 96: one sequence, and transformers generate() (2026-11-24, GPU lock, NUMA node 0)

These rows come from the frozen copy of commit 845c73d, in the 27B's single session (`runs/r96/tables-b1.sh`, `pipe/matrix.sh`), with 128 new
tokens. The best of three runs is shown.

| Skein mode, B = 1 | Greedy | Sampled (T 0.8, top_p 0.95, min_p 0.02, seed 42) |
|---|---|---|
| step by step (the token read back each step) | 315.7 | 235.9 (on the device) |
| the device loop | 339.3 | 309.5 |
| the device loop, inside a phasync fiber | 338.8 | 309.8 |
| the host Sampler (round 95's path) | | 69.8 |

Sampling on the device costs about 180 us of GPU per token without top_k/top_p, and about 360 us with them: 9 % of a 0.8B step, 1.4 % of a 27B
step. A fused sampling kernel is planned as a named operation.

**transformers 5.24 generate()** (torch 2.11, Float16, greedy; `tools/benchmarks/qwen35-0.8b/hf_batch.py`, the 27B baseline's prompt, 128
new tokens; decode tok/s):

| Mode | B = 1 | B = 8 | B = 16 |
|---|---|---|---|
| eager (a dynamic cache) | 15.8, 17.1 | 122.6, 133.2 | 244.8, 266.6 |
| torch.compile, mode default (a static cache, no CUDA graphs) | 60.1, 57.2 | 406.7 | 816.9 |
| torch.compile, mode reduce-overhead (CUDA graphs) | core dump | core dump | core dump |

- reduce-overhead: inductor skips its CUDA graphs because of mutated inputs (54 instances, `conv_state.copy_` in Qwen3.5's
  `causal_conv1d_update`), and then the process dumps core. This happened in both runs, during the warm-up at B = 1.
- mode default: the first run stopped after B = 1 with no message; the second completed all three.
- The model's linear attention runs on transformers' PyTorch fallback here: no fla/causal-conv1d kernels are installed in its venv, as
  installed by transformers' own requirements.

## Round 90: pjrt (2026-11-22, GPU lock, NUMA node 0)

Skein on pjrt (the XLA CUDA plugin of the jax venv, `runs/r90/pjrt.sh`: `skein_batch.php` with the device `pjrt`), three runs (median, range);
ggml-cuda is round 89's, vLLM round 87's.

| B | Skein pjrt | Skein ggml-cuda (round 89) | vLLM (round 87) |
|---|---|---|---|
| 1 | 129.1 (122.6-131.4) | 266.5 | 339.4 |
| 2 | 228.3 (218.6-239.8) | 539.0 | 647.2 |
| 4 | 384.7 (370.9-430.2) | 971.3 | 1,247.0 |
| 8 | 550.0 (527.4-600.5) | 1,603.2 | 2,361.2 |
| 16 | 817.7 (796.7-923.2) | 2,314.7 | 4,356.2 |
| 32 | 1,078.4 (1,056.0-1,164.5) | 2,894.5 | 6,822.5 |

pjrt's single stream moves a lot between processes: 150.5, 129.1, 122.6, 131.4, 104.8 and 60.3 tok/s in this session's runs. XLA's command
buffers: the plugin passes no command-buffer option, so XLA's defaults apply. One run each with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`
(off) gave 96.9 and with `--xla_gpu_graph_min_graph_size=1` 104.4, against 60.3 with the defaults in the same series: inside the spread, so
there is no conclusion yet. The nsys trace of a run (`-t cuda`) held the compilation and autotuning (1,888 RedzoneAllocator kernels,
1,009 cuMemHostRegister calls, 0.54 s, and 2,337 cuEventCreate, 1.6 s) but no kernels of the decode steps and no cuGraphLaunch, so where a
step's ~7 ms go is still open (STATUS.md, round 90).

## Round 89 (2026-11-22, GPU lock, NUMA node 0, Skein only)

Skein five runs (`runs/r89/tables.sh`, `runs/r89/tables/`): the median, the range in brackets. llama.cpp and vLLM are round 87's (the same
binaries, below). Single stream (greedy, maxLen 256): 304.4 / 303.5 tok/s.

| B | Skein | llama.cpp TG (round 87) | vLLM (round 87) | Skein, round 87 |
|---|---|---|---|---|
| 1 | 266.5 (262.7-273.0; one run 128.3) | 313.6 | 339.4 | 256.0 |
| 2 | 539.0 (525.2-539.6) | 559.6 | 647.2 | 510.2 |
| 4 | 971.3 (889.4-972.6) | 901.2 | 1,247.0 | 886.4 |
| 8 | 1,603.2 (1,417.2-1,609.7) | 1,407.9 | 2,361.2 | 1,382.3 |
| 16 | 2,314.7 (2,279.6-2,324.9) | 1,924.6 | 4,356.2 | 1,858.0 |
| 32 | 2,894.5 (2,792.8-2,906.4) | 2,465.5 | 6,822.5 | 2,599.4 |

The change is the batched attention (STATUS.md, round 89): the slots gathered in Float16 on ggml-cuda, and the Generator's caches a
multiple of 256 positions on ggml (the benchmark's maxLen 264 is held in caches of 512), so that ggml's flash attention takes its
grouped-query and vector paths. Skein is now ahead of llama.cpp's TG from B = 4 on. One B = 1 run of five measured 128.3 (the others
262.7-273.0): one slow run, not repeated in the 25 others.

## Round 87 (2026-11-21, one session, GPU lock, every contender on NUMA node 0)

Five runs of each batched contender, interleaved (`runs/r87/tables.sh`, `runs/r87/tables/`): the median, the range in brackets.
Single stream (greedy): Skein `Generator` without slots 303.1 / 304.8 tok/s; llama-cli 270.8 / 271.5.

| B | Skein | llama.cpp TG | vLLM | Skein, round 86 |
|---|---|---|---|---|
| 1 | 256.0 (254.8-258.0) | 313.6 (312.4-314.6) | 339.4 (320.1-363.0) | 260.0 |
| 2 | 510.2 (504.1-511.5) | 559.6 (556.0-560.5) | 647.2 (645.0-693.4) | 503.9 |
| 4 | 886.4 (882.0-893.7) | 901.2 (894.0-902.7) | 1,247.0 (1,211.7-1,340.3) | 895.2 |
| 8 | 1,382.3 (1,374.9-1,395.4) | 1,407.9 (1,401.5-1,410.2) | 2,361.2 (2,317.5-2,490.5) | 1,399.3 |
| 16 | 1,858.0 (1,846.2-1,869.7) | 1,924.6 (1,917.2-1,927.9) | 4,356.2 (4,202.2-4,387.6) | 1,869.3 |
| 32 | 2,599.4 (2,594.1-2,601.1) | 2,465.5 (2,453.4-2,469.9) | 6,822.5 (6,720.8-6,967.0) | 1,944.9 |

llama.cpp pinned is steady (a range of 0.7% at B = 32) and well above round 86's unpinned figures (1,281 at B = 32). Skein's change at
B = 32: batched passes of at most 16 rows, the rows ggml-cuda's Float16 products take in one part, so that the calls of one pass take their
results while the other runs (STATUS.md, "the B = 32 gap to vLLM"). The rest of the gap to vLLM is GPU time a step (11.0 ms of kernels
for 32 rows against 4.6 ms: products, flash attention, copies) and the host's per-call work, about 0.2 ms a call, which the two passes
hide.

## Round 86 (2026-11-21, one session, GPU lock)

Single stream (greedy): Skein `Generator` without slots 304.5 / 302.7 tok/s; llama-cli 264.0 / 264.8; llama-bench tg50 / tg256 311.8 / 318.2.

| B | Skein | llama.cpp TG | vLLM | Skein, round 85 |
|---|---|---|---|---|
| 1 | 260.0 | 310.1 | 344.5 | 254.6 |
| 2 | 503.9 | 532.2 | 636.3 | 493.4 |
| 4 | 895.2 | 741.1 | 1,231.2 | 831.9 |
| 8 | 1,399.3 | 966.5 | 2,272.1 | 1,276.4 |
| 16 | 1,869.3 | 1,136.5 | 4,217.0 | 1,515.6 |
| 32 | 1,944.9 | 1,281.0 | 6,896.2 | 1,600.2 |

The Skein and llama.cpp columns are the second pass of the session (`runs/r86/tables/again.out`): in the first, another agent's runs shared the card
(Skein B = 1 118.8, llama-cli 134 t/s). llama-batched-bench's TG figures move a lot from run to run with the same binary and command: at B = 32
1,925 (round 85), 1,589 and 1,281 (round 86's two passes); at B = 8 957, 1,226 and 966.

Round 86's change behind the Skein column: a batched call of a model on one device goes straight to the graph's coalescing queue (before: a
pipeline call, a piece and a second `sk_run` per row), and completion eventfds are reused. What remains per row is mostly PHP's: a stream per
call for the waiter, the bindings (about 50 of a slot pool's states) converted per call, and the Generator's arrays (STATUS.md).

## Round 85

### Single stream (tokens/s, greedy)

| Contender | tokens/s |
|---|---|
| Skein `Generator` without slots (sampleK 8, 200 new tokens; two runs) | 301.6, 304.0 |
| llama-cli `-n 200 --temp 0 --ignore-eos` (two runs) | 264.5, 270.2 |
| llama-bench tg50 / tg256 | 307.5 / 317.9 |

## Aggregate decode tokens/s (round 85)

Decode is counted from the moment every sequence has its first token, as llama.cpp's TG phase counts it. For vLLM it is B * 127 / (the time of
128 tokens - the time of 1 token).

| B | Skein | llama.cpp TG | vLLM | Skein, round 84 |
|---|---|---|---|---|
| 1 | 254.6 | 303.7 | 324.0 | 242.9 |
| 2 | 493.4 | 521.2 | 635.9 | 410.0 |
| 4 | 831.9 | 729.8 | 1,226.6 | 675.6 |
| 8 | 1,276.4 | 957.1 | 2,320.6 | 946.7 |
| 16 | 1,515.6 | 1,247.9 | 4,234.0 | 1,192.7 |
| 32 | 1,600.2 | 1,925.2 | 6,945.7 | 1,249.6 |

End to end, prompts included (Skein; vLLM): B = 1 233.5; 286.7, 2 461.0; 500.2, 4 761.4; 972.9, 8 1,150.5; 1,848.5, 16 1,361.0; 3,413.0,
32 1,435.8; 5,434.2. Per sequence (Skein): 254.6 / 246.7 / 208.0 / 159.5 / 94.7 / 50.0 tok/s.

llama.cpp's batched figures in this session are below its round 84 ones at B = 2..16 (521 against 560 at B = 2, 957 against 1,405 at B = 8)
with the same binary and command; its B = 1 and B = 32 agree. Files: `runs/r85/tables/` (`all.out`, `q08-skein.jsonl`, `q08-llama.txt`,
`q08-vllm.jsonl`).

Round 85's changes behind the Skein column (by general rules, each with a test):
1. **Gated-delta states in place** (plugins/ggml/gdn_slots.cu): the states of a batched run advance where they sit in the slot pool, by
   ggml-cuda's kernel with the slots as indices, instead of get_rows, gated_delta_net and set_rows (about 3 ms a step at B = 32). Built with
   ggml-cuda's `-use_fast_math`, it is bit-equal to the path it replaces (tests/ggml/gdn_slots.phpt, 16 heads of 128).
2. **Argmax in one pass** on ggml-cuda (one block a row; the NaN rows of skein-std's Argmax from the same pass): 2.5 ms a step at B = 32 before.
3. **Host-read set_rows indices checked on the host**, and an index of take() along an axis of 1 guarded once: 220 small kernels a slot step.
4. **Host time a call**: the batch policy is resolved once per set of options, and a queued call reuses the name map of the last one (host time
   between runs at B = 32: 9.8 to 7.1 ms).

What remains: the host path is still per row (one fiber, one call, one eventfd and one PHP stream a sequence: STATUS.md has the design of a
fast path), and the single stream does not yet overlap its runs (STATUS.md: the Generator overlap design).

## Round 84

### Aggregate decode tokens/s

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
# llama.cpp (from round 87 every contender under numactl --cpunodebind=0 --membind=0, the GPU's NUMA node; five runs each)
llama-batched-bench -m qwen35-0.8b-f16.gguf -ngl 99 -c 8448 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8,16,32
# vLLM (~/vllm-env)
VLLM_USE_FLASHINFER_SAMPLER=0 python tools/benchmarks/qwen35-0.8b/vllm_batch.py ~/models/qwen35-0.8b-bf16 1,2,4,8,16,32
```
