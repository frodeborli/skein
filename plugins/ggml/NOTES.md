# ggml backend: notes

Operations are written here by their name in the operation table (`take`, `set_rows`, `rms_norm_grad`, ...): the name `$e->op` and `op_schema()` give. Since round 61
each is a class, `Op::Take` being `Skein\Take`, `Op::SetRows` `Skein\SetRows`; no function of that name exists any more. Notes of earlier rounds keep their wording.

## The first measurement (round 10, before the plugin): ggml's matrix-vector product at the 27B's shapes

`bench-gemv.c` (built against ggml from llama.cpp's tree with CUDA and Vulkan, on the RTX 3090): one row of x (Float32) times a weight, eight products in one
graph (`REPS=8`, the per-graph cost shared), 30 runs; GB/s of the weight tensor's bytes, blocks with their scales (Q4_1: 20 bytes per 32 weights, Q4_K: 144 per
256, Q4_0: 18 per 32). The card's bandwidth is 936 GB/s (about 900 in practice).

| shape (N x K) | cuda Q4_1 | cuda Q4_K | vulkan Q4_1 | vulkan Q4_K | vulkan Q4_0, float activations | vulkan Q4_1, float activations |
|---|---|---|---|---|---|---|
| gate, up 17408 x 5120 | 851 | 839 | 632 | 601 | 600 | 615 |
| down 5120 x 17408 | 850 | 827 | 644 | 527 | 601 | 621 |
| in_proj_qkv 10240 x 5120 | 817 | 796 | 537 | 476 | 494 | 513 |
| in_proj_z 6144 x 5120 | 764 | 736 | 415 | 402 | 376 | 399 |
| q_proj 12288 x 5120 | 832 | 814 | 568 | 534 | 538 | 547 |
| k, v 1024 x 5120 | 428 | 381 | 109 | 97 | 100 | 111 |
| lm_head F16 248320 x 5120 (one product a graph) | 908 | | 891 | | | |

For comparison (round 9): our CUDA int4 kernel about 860 GB/s, ONNX Runtime's MatMulNBits 740-810, IREE int4 72-111 on CUDA and about 1 on Vulkan.
ggml-vulkan reaches 64-69 % of the bandwidth on the large products (one product a graph: 340 GB/s; the per-graph cost is about 47 us on Vulkan, 6 us on
CUDA), above the 50 % of the decision rule: the plugin is built.

Numerics: ggml quantises the activation to 8-bit blocks (Q8_1) for its integer dot products on CUDA (MMVQ, one row) and on Vulkan for NVIDIA when K > 4096.
That is not the meaning of a product with a dequantised weight; with `GGML_VK_DISABLE_MMVQ=1` Vulkan dequantises and multiplies in floating point at the
same speed (the two right-hand columns), so the plugin sets it.

AWQ (group 32, zero points) on Q4_1 (d = s, m = -z s): **not exact**. m is rounded to Float16 (z s needs up to 15 bits); on random AWQ blocks 55 % of the
values differ, by up to 0.7 % of a scale step. Exact instead: (q - z) s = (q - 8) s + (8 - z) s, so W x = Q4_0(q, d = s) x + C b(x) with C [N, K/32]
= (8 - z) s in Float32 (exact: a 5-bit integer times a Float16) and b(x) the sums of x over each block of 32. 22 bytes per 32 weights against Q4_1's 20.

## The plugin (round 10, step 3)

`libskein-backend-ggml.so`, dlopen'd like the other plugins (`-DSKEIN_PLUGIN_GGML=ON -DGGML_LIB_DIR=... -DGGML_INCLUDE_DIR=...`; built here against
llama.cpp's ggml with CUDA (arch 86) and Vulkan). Devices `ggml-vulkan:N`, `ggml-cuda:N` (`ggml-hip:N` when ggml has HIP); PHP `Skein\ggml\Device`.

**The ggml it is built and tested against (ternary round 2): upstream llama.cpp `29b52d398b294509746ec0a3f28948a3107c0213` (tag b12600,
2026-11-20; ggml 1.0.0: the Q2_0/Q1_0 blocks, the fast Walsh-Hadamard transform, ggml_prec_set_acc/src)**, here a clone in
`/home-lvm/frode/skein/build/ternary-llama.cpp`, built in `build/ternary-ggml` (as below, plus `-DGGML_RPC=ON`). The plugin still builds against
the previous pin, `1269cb1ff1598751f846241be90083ae9ad036fb` (tag b10259, 2026-08-04; ggml 0.18.0; round 25), what the API differences are
detected from (CMakeLists.txt: SKEIN_GGML_HAS_Q2_0, SKEIN_GGML_PREC_ACC, SKEIN_GGML_OPTIMIZE_PARAMS, SKEIN_GGML_RMS_NORM_VEC, SKEIN_GGML_GDN_COLS),
a clean clone in `/home-lvm/frode/skein/third_party/llama.cpp`, built in `third_party/ggml-build`:

    cmake -S third_party/llama.cpp -B third_party/ggml-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_VULKAN=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_MTMD=OFF \
      (and the Vulkan SDK's glslc, include dir, SPIRV-Headers_DIR)
    libskein: -DSKEIN_PLUGIN_GGML=ON -DGGML_LIB_DIR=third_party/ggml-build/bin -DGGML_INCLUDE_DIR=third_party/llama.cpp/ggml/include

The llama.cpp oracles (`tools/gguf/llama-greedy.c`, llama-quantize) link the same build (`third_party/llama-build-cpu`: the CPU-only build of the same
tree, for llama-quantize). Before round 25 the plugin built against ~/llama.cpp, which is not a git checkout: its ggml/ is byte-identical to this
commit, its src/, common/ and tools/server/ carry local changes that are not Skein's.

* Named operations it claims, and their numerics: see the header of `backend.cpp`. `tests/ggml/named_ops.phpt` runs every named operation on every
  ggml device against the reference backend within the contract of `tests/named_ops.inc`. Not run (listed as known): attention with a boolean mask
  (ggml's mask is additive Float16) and gated_delta_rule with dk != dv (ggml_gated_delta_net has square states) are not claimed and their
  decompositions need 5-dimensional values (ggml has 4); ggml-cuda's flash attention has no kernel for 16 features per head (the test's; the models'
  64 .. 256 it has).
* Qwen3.5-0.8B (Float16, greedy, 50 tokens) on ggml-vulkan:0 and on ggml-cuda:0: the same tokens as onnxruntime-cuda and IREE-cuda.
  82-95 tokens/s on Vulkan (onnxruntime-cuda with CUDA graphs: 280-294): the step graph is about 3,000 nodes, 7.8 ms, and ggml-vulkan spends
  about 2.5-3.5 us per node: the speed is the node count, not the bandwidth.
* AWQ on Vulkan: the first form, Q4_0(q, s) x + C b(x), cost two more nodes and a Float32 product over K/32 per projection (2.4 ms of a 27B
  stage of 15.7 ms). Q5_0 holds the exact weights in one block type: q - z + 16 is in [1, 31], d = s, so (q5 - 16) d = (q - z) s. 22 bytes per
  32 weights; its matrix-vector product runs at about 775 GB/s on the 27B's gate/up shapes inside the step graph.
* The "ggml-vulkan Float16 defect" of round 10 was ours (round 11): every ggml-vulkan buffer's device addresses start at the same fake base
  (0x1000), and the plugin took a result for its destination when their addresses were equal, without comparing the buffers. With Float16
  activations the argmax landed at offset 0 of the compute buffer, the address of the token tensor's own buffer: the copy was skipped and the
  token stayed 0. Fixed (`same_memory`), test `tests/ggml/into.phpt`; Float16 activations now go into the products on Vulkan as on CUDA. It has
  nothing to do with IREE-vulkan's Qwen NaN (IREE has no part of this plugin). Found with `repro/replay.c`: `SKEIN_GGML_EXPORT=file` writes the
  graph of a run (every tensor, the leaves' bytes, the buffers and offsets), replay runs it with plain ggml on a device and on the CPU; the
  graph replayed right, which put the fault outside ggml.
* The process exits through ggml's registry unloading its backend libraries under the threads of the NVIDIA driver; the plugin pins them
  (RTLD_NODELETE) at initialisation.
* `SKEIN_GGML_TRACE=1`: the dispatched nodes of each large plan per skein operation, and the time of each run.
* `SKEIN_GGML_NO_JOIN=1`: products of one activation are not joined (round 83, `Tr::join_products()`); for comparing with and without the
  join (the test `ggml/joined_products.phpt`). `SKEIN_GGML_TRACE` prints the joins of each plan, and backend_info counts them (`joined_products`).

## The split (round 10, step 4): onnxruntime-cuda + ggml-vulkan on the one RTX 3090

This and the next two sections (rounds 10 to 12) are a record: the onnxruntime plugin they measure was removed in round 37 (tag `pre-ort-iree-removal`), so
the splits cannot be run again as written. The planner and `devices` placement stayed; ggml-cuda + ggml-vulkan is the split that exists now.

Placement with `devices` {onnxruntime:cuda:0, ggml:ggml-vulkan:0}, the profile below (`SKEIN_PROFILE`; without one the default speeds put the two
GPUs alike and the plan alternates between them every few layers), greedy decoding, the hidden state (and the logits, for the argmax on
onnxruntime) handed over through host memory.

```json
{"devices": {"onnxruntime:cuda:0": {"bw_gbps": 700, "op_latency_us": 5, "run_overhead_us": 50, "hop_latency_us": 30},
             "ggml:ggml-vulkan:0": {"bw_gbps": 600, "op_latency_us": 7, "run_overhead_us": 450, "hop_latency_us": 30}}}
```

| model | caps | stages (weights) | ms per stage | hand-overs | tok/s | tokens |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B Float16 | ort 1200M, vk 1500M | ort 396 MB, vk 1,109 MB (lm_head included), ort argmax | 3.7, 5.6, 1.4 | 973 KB, 0.8-1.2 ms | 93-95 | as onnxruntime alone (50 tokens) |
| Qwen3.5-27B AWQ int4 | ort 13G, vk 10G | ort 6.07 GB, vk 4.57 GB (5.4 GB as Q5_0), ort 6.07 GB + head | 11.6, 14.8, 9.3 | 20 KB, 0.1 ms | 27.0 | 256 tokens: greedy_agrees (first difference at 134, a near-tie, as MTP's) |

27B, the bandwidth model (each target's products at the speed of its own kernels: onnxruntime's MatMulNBits about 780 GB/s, ggml-vulkan's Q5_0
about 775 GB/s; 12.1 GB + 5.4 GB) predicts 22.7 ms a step; measured 37.0 ms: **61 %**, short of the 90 % aimed at. Per target: the onnxruntime
stages 566 GB/s (60 % of 936; alone, with CUDA graphs, onnxruntime does the whole model at 725 GB/s: a stage of a split runs without them), the
ggml-vulkan stage 365 GB/s on its Q5_0 bytes (39 %): its kernels are 14 ms of GPU time of which the products are 7.5, and the rest is about
1,900 small nodes (casts, conts, elementwise) at 3-4 us each. The hop is not the cost (0.1 ms).

What the split needed in libskein (round 10): physical ids that match across plugins (ggml reports the NVML UUID, as the onnxruntime and IREE plugins did), the
process memory on the card from NVML for ggml, the learned overhead of a card divided among its targets (it was counted once per target: twice
on one card), copies and transfers between two backends' devices through host memory, and the Generator moving its states to the stages of the
plan that actually runs (the plan for fresh states and the plan for states in device memory can differ by a layer at each boundary, and a state
on the wrong device crosses the host at every step: 7 MB and 1.4 ms a step on the 27B before).

## Fewer nodes on Vulkan (round 11)

The 27B's ggml-vulkan stage (20 layers, 4.6 GB of AWQ weights as 5.4 GB of Q5_0), per decode step:

| | dispatched nodes | GPU time | of which the Q5_0 products | stage |
|---|---|---|---|---|
| round 10 | 2,841 | 14.5 ms | 7.9 ms | 14.8 ms |
| round 11 | 2,153 | 12.8 ms | 7.9 ms | 14.7 ms |

What went: Float16 activations into the products (no cast before each; the defect above), slices and reshapes as strided views where the
strides allow (numpy's no-copy reshape), concat without casts, the l2 norms of the delta rule as ggml_l2_norm, causal_conv1d claimed
(ggml_ssm_conv; ggml-cuda's kernel takes other shapes: there the taps as products), silu(a) * b as ggml's GLU, weights that are converted to
Float32 converted once when the plan is made. What remains: the casts around Float16 values that ggml computes in Float32 (each product's
result, each norm's input and output), and the delta rule's state transposes. `SKEIN_GGML_TRACE=1` prints the nodes per skein operation.

## The split after round 11

The same split (onnxruntime-cuda + ggml-vulkan on the RTX 3090, greedy), the planner's own profile from `bin/skein-profile` (which then measured
ggml targets, the 4-bit product's bandwidth per target as op_gbps.matmul_nbits, and onnxruntime's times with CUDA graphs):

| model | caps | stages (weights) | ms per stage | hand-over | tok/s | tokens |
|---|---|---|---|---|---|---|
| Qwen3.5-27B AWQ | ort 13G, vk 10G | ort 6.07 GB, vk 4.57 GB (5.4 GB as Q5_0), ort 6.07 GB + head | 10.0, 12.6, 8.9 | 20 KB, 0.09 ms | 33.1 (round 10: 27.0) | as the baseline up to the near-tie at 134 (greedy_agrees, 256 tokens) |
| Qwen3.5-0.8B Float16 | ort 1200M, vk 1500M (hand profile) | ort 498 MB, vk 1,007 MB, ort argmax | 1.7, 3.9, 0.5 | 973 KB, 0.23 ms | 175 (round 10: 95) | as onnxruntime alone |

27B: the bandwidth model (onnxruntime's MatMulNBits 771 GB/s and ggml-vulkan's 4-bit product as measured, 12.1 GB + 5.4 GB) predicts 22.7 ms;
measured 29.9 ms: **76 %** (round 10: 61 %). Per target: the onnxruntime stages 607 and 686 GB/s (with CUDA graphs; 566 without), the
ggml-vulkan stage 432 GB/s of its Q5_0 bytes (365 before). The planner's own profile places the 27B exactly as the hand-written one did. For the
0.8B it does worse (144 against 160 tok/s at caps 1200M / 2600M): its operations are latency, and a skein operation is about 1.5 ggml nodes on
Vulkan where onnxruntime replays one graph; the profile's per-operation latency (a chain of small products) does not see that.

## Round 12: the casts that stay

Without changing a result (Frode's rule: each operation keeps its defined rounding), these went: a Float16 key or value written into a Float16
cache as it is (set_rows takes Float16), and the causal convolution's window built in Float16 (the new state is part of it, the same values;
one cast of the window to Float32 for the kernel instead of two). What stays, per decode step of the 27B's ggml stage, and why:

* the result of every product (128) and of every norm (66) rounded to Float16: ggml's kernels compute in Float32 and write Float32, the model's
  value is the Float16 rounding of it, and no ggml kernel writes Float16 from a Float32 accumulation;
* Float16 values widened to Float32 for kernels that only take Float32 (rms_norm's input where it computes in Float32, the delta rule's q, k, v,
  rope, the convolution window): exact, but a node each, as ggml has no such kernel with Float16 input and Float32 arithmetic;
* the model's own casts (64).

## Round 12 and where the one-card work stops

The split on the RTX 3090, each operation keeping its defined rounding (no Float16-throughout path), greedy, CUDA graphs in the onnxruntime
stages, placed by the planner from `bin/skein-profile`'s own measurements (no hand-written profile):

| model | caps | stages (weights) | ms per stage | hand-over | tok/s | tokens |
|---|---|---|---|---|---|---|
| Qwen3.5-27B AWQ | ort 13G, vk 10G | ort 10.0 GB, vk 4.1 GB (4.9 GB as Q5_0), ort lm_head 2.5 GB | 16.4, 11.0, 3.1 | 20 KB, 0.13 ms | 34.2 | identical to the baseline (256 tokens) |
| Qwen3.5-0.8B Float16 | ort 1200M, vk 2600M | vk 985 MB (embedding included), ort 1,029 MB | 2.9, 2.6 | 2.5 KB, 0.14 ms | 193 | identical to onnxruntime alone (100 tokens) |

27B: the bandwidth model (each target's own kernels: onnxruntime's 4-bit product 771 GB/s and its Float16 product about 810, ggml-vulkan's
Q5_0 775) predicts 22.4 ms a step; measured 29.2: **77 %**. Per target: onnxruntime 613 GB/s on its layers (alone, the whole model: 725),
815 on the lm_head; ggml-vulkan 447 GB/s of Q5_0 bytes. Round 10 began at 61 % (27.0 tok/s).

What the split costs now, against onnxruntime alone on the card (41 tok/s): the ggml-vulkan stage, at 58 % of its kernels' bandwidth. Of its
11 ms, the Q5_0 products are about 6.3 ms of GPU time and about 5 ms the rest: ~2,250 nodes at 2-4 us each, half of them casts and copies
that each operation's rounding needs (ggml computes in Float32 and writes Float32; a Float16 model rounds after each operation). Its CPU work
(about 7 ms a run, ggml-vulkan recording command buffers) overlaps the GPU and is not on the critical path. The onnxruntime stages run at
85 % of onnxruntime alone; the hand-over (20 KB through the host) costs nothing that shows.

On real two-GPU hardware (e.g. the 3090 and an MI50 through ggml's HIP backend, or ggml-vulkan on the MI50), measure first:
1. each target's own 4-bit product bandwidth and per-node cost (`bin/skein-profile`: op_gbps.matmul_nbits, op_latency_us), since the split
   follows them; on HIP, whether ggml quantises the activation of its products (as ggml-cuda does: then not claimable as defined numerics);
2. the hand-over across PCIe between two cards (here both stages share one card's memory system; with two cards the host round-trip per
   step is real: hop_latency_us and link_gbps), and whether a peer copy is available;
3. whether the two cards then run concurrently (with one card the stages queue behind each other; pipelining two sequences, or speculative
   decoding's verify on one and draft on the other, is where two cards gain over one).

## Round 13: GGUF models from the public mirrors

Greedy decoding against llama.cpp's on the same file (its CPU build as the oracle: `tools/gguf/llama-greedy.c`), the chat turns written by
hand, tok/s of a steady decode step, and llama.cpp's own speed on the same file (`llama-bench -ngl 99 -n 128`):

| model (file) | tokens vs llama.cpp | ggml-vulkan | ggml-cuda | llama.cpp CUDA | llama.cpp Vulkan |
|---|---|---|---|---|---|
| Llama-3.2-1B-Instruct Q8_0 | identical (32) | 181 | 58 | 461 | 391 |
| Llama-3.2-1B-Instruct Q4_K_M | identical (32) | 200 | 57 | 595 | 477 |
| gemma-3-1b-it Q8_0 | identical (32) | 114 | 64 | 348 | 284 |
| Mistral-7B-Instruct-v0.3 Q4_K_M | identical (32) | 80 | 11 | 155 | 123 |
| Phi-3.5-mini-instruct Q4_K_M | identical (32) | 110 | 21 | 234 | 194 |
| Qwen3-1.7B Q8_0 | identical (32) | 110 | 41 | 304 | 273 |
| Qwen3-30B-A3B Q4_K_M (MoE) | first difference at 5 (of 24): the same two candidates, llama.cpp 0.049 apart one way, ours 0.125 the other | 57 | - (dense: 60 GB) | 207 | 152 |

The removed onnxruntime plugin ran none of these files (it had no kernels for GGUF's block types: feature ledger row 48). The tokenizers give llama.cpp's ids
on 72 texts. ggml-vulkan reaches 35-65 % of llama.cpp's CUDA build (52-80 % of its Vulkan one): the per-node cost of the graphs as translated
(more nodes than llama.cpp's hand-written graphs: casts for each operation's rounding). ggml-cuda dequantises block-quantised weights to
Float16 once (its own products quantise the activation) and is CPU-bound at about 12 us a node, cause not found (ledger row 50).

## Round 14: Float32 activations, the sliding window, ggml-cuda, ggml-cpu

GGUF models are built as llama.cpp defines them: Float32 activations, Float16 key/value caches (`CausalLM::$cacheDtype`). Gemma 3's local
layers attend over their window (`new AttentionKv(..., window: 512)`). Steady decode tok/s; tokens against llama.cpp's CPU build (32 or 24 steps);
llama.cpp from round 13 (CUDA, Vulkan: `llama-bench -ngl 99`), CPU `llama-bench -ngl 0 -t 8` on the 2 x 14-core Xeon E5-2697 v3:

| model (file) | nodes/step | tokens vs llama.cpp | ggml-vulkan | ggml-cuda | ggml-cpu (8 thr.) | llama.cpp CUDA | Vulkan | CPU |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B-Instruct Q8_0 | 1,049 | identical | 227-243 | 136 | 7.1 | 461 | 391 | 17.0 |
| Llama-3.2-1B-Instruct Q4_K_M | 1,049 | identical | 248 | 135 | 5.7 | 595 | 477 | 34.0 |
| gemma-3-1b-it Q8_0 | 1,567 | identical | 154 | 148 | 8.2 | 348 | 284 | 20.8 |
| Qwen3-1.7B Q8_0 | 1,529 | identical | 165 | 105 | 4.0 | 304 | 273 | 13.7 |
| Phi-3.5-mini-instruct Q4_K_M | 1,680 | identical | 143 | 54 | 1.9 | 234 | 194 | 12.4 |
| Mistral-7B-Instruct-v0.3 Q4_K_M | 2,056 | identical | 97 | - (dense: 29 GB) | not run (29 GB) | 155 | 123 | 5.9 |
| Qwen3-30B-A3B Q4_K_M | 4,509 | swap at 5 (llama.cpp CPU gap 0.049); identical to llama.cpp's CUDA and Vulkan builds | 87 | - | - | 207 | 152 | 7.5 |

Float32 activations are faster than round 13's Float16 on Vulkan (181 -> 227-243 for Llama 1B): fewer casts, and the product kernels take
Float32 activations natively. The MoE's token-5 swap is llama.cpp's CPU against its own GPUs: on CUDA and Vulkan llama.cpp picks the token we pick.

Gemma 3 beyond the window (1,253 prompt + 600 tokens, teacher-forced along llama.cpp's tokens): our logit of its best token is 0.059 from its top
logit on average against llama.cpp Vulkan (0.12 against its CPU, which disagrees with its own CUDA build at token 1), 3 argmax swaps, all where
llama.cpp's two best were within 0.072. Without the window 547 of 600 steps differ (mean 20).

ggml-cuda (nsys, Llama 1B): its CUDA graphs engage (46 graph launches for 47 steps, 1.7 ms of CPU each); the round-13 hypothesis (graphs not
used) does not hold for Float32. The step is GPU-bound on the dense Float32 weights: mul_mat_vec_f reads 4 bytes a weight (5 GB a step for 1B,
~900 GB/s), where llama.cpp's MMVQ reads ~1 byte and quantises the activation to q8_1. ggml-cuda has no kernel that multiplies a block-quantised
weight by a float activation: MMVQ/MMQ quantise the activation, cuBLAS rounds the dequantised weight to Float16. Experiment (not committed):
ggml-cuda with its own quantised products gives Llama 1B 268 tok/s (tokens identical over 32), Mistral 7B 111 (first difference at 25, gap
0.41). Matching llama.cpp CUDA needs that numerics decision (an opt-in "ggml's quantised products" option would be one form), not plugin work.
The ggml-cuda concat kernels of rope (about 20 launches a rope, 0.84 ms of 7.4 ms a step) are gone: rope is roll(x) times a signed sin table.

ggml-cpu (device ggml-cpu:0, option threads=N, default half the hardware threads): it quantises the activation of block-quantised products
(vec_dot_type Q8_0/Q8_K) and rounds the activation to Float16 for Float16 weights, so both kinds of weight become dense Float32 (exact); its
tanh gelu reads a Float16 table, so that one is built from ggml's tanh. Flash attention with a Float16 cache reads q in Float16 (llama.cpp's CPU
does the same; within attention's 1e-3 contract). Bound by memory on the dense weights: 0.25-0.4 of llama.cpp's CPU speed; 7B and larger need
the dense size in RAM. Thread scaling on this two-socket box is flat to negative past 8 (NUMA): llama.cpp's is too (17.7 at 28, 11.8 at 56).

## macOS / Metal (prepared round 14, no Mac work yet)

The audit of 2026-11-07 (B1-B5, R1-R4, W1-W8, S1-S4) is fixed in the repo where it was code: link.h/dl_iterate_phdr only on Linux (elsewhere the
plugin pins libggml through dladdr), libggml by CMAKE_SHARED_LIBRARY_SUFFIX, the (since removed) onnxruntime plugin off by default on Apple, tools/build.sh fails
on warnings only on Linux, MTL devices are ggml-metal:N (kind metal, placement's PL_METAL), unified devices (Metal, ggml-cpu) report
host_accessible and physical id "host" so the planner counts that memory once, the host's RAM through hw.memsize, skein-profile and
hardware-test without /proc or nproc, phpt expectations without device names. `tools/macos-bringup.sh` builds and checks it all on the Mac.

Metal and quantised products (from the audit, not measured): ggml-metal has no activation quantisation. Its matrix-vector kernels (decode,
batches up to 8) read float activations and accumulate in float: the plugin treats Metal as Vulkan (float_qmm: block-quantised weights are used
as they are, mul_mat_id for experts). Its matrix-matrix kernel (batches over 8: prefill chunks) stages activation and weight tiles as half, as
llama.cpp's Metal build does: prefill logits then carry Float16 rounding of the activation. Compare with llama.cpp Metal (NGL=99) as the control.

Round 26 (the Mac bring-up, integrated): Metal widens the activation of block-quantised products to Float32, builds RMS_NORM_BACK,
SOFT_MAX_BACK and front padding from operations it has, claims gated_delta_rule only for dv % 32 == 0; a program is supported when any ggml device
runs it. On Apple the plugin's ggml is built with GGML_ACCELERATE=OFF and GGML_BLAS=OFF (tools/macos-bringup.sh): Accelerate's vDSP sums
vec_sum in Float32 where ggml sums in double on Linux, which moved ggml-cpu's gradients past 1e-5; without it ggml-cpu has one meaning.
Matmul precision on ggml-metal (round 28, measured on the Mac against sum |a b|): matrix-vector products (8 rows or fewer) are Float32
(2^-25 .. 2^-27); the batched kernel (mul_mm) stages Float32 inputs as Float16: 2^-14 .. 2^-16 within Float16's range, INF for inputs of 1e5,
a relative error of 1.6e-3 for inputs of 1e-6 (Float16 subnormals). That meets no level of the contract ('medium' and 'high' keep Float32's range),
so ggml-metal declines a Float32 x Float32 product of more than 8 rows at every level; products with quantised or Float16 weights are not concerned.
ggml 1.0 (llama.cpp 29b52d3, ternary round 2) on the 3090's ggml-vulkan (a device with cooperative matrices 2): the matrix-vector kernels take 4
columns, not 8, so Float32 x Float32 products of 5 rows or more are Float16-staged (measured: (1 + 2^-20)^2 summed 20 times is 20 from 5 rows,
exact up to 4; runs/ternary/r1/vkprobe). The plugin measures the most rows of 8, 4, 2, 1 whose products are Float32 (product_class(): chunk_rows)
and computes products above 'medium' on that device in parts of that many rows; at 'medium' and below the batched products run as they are (the
Float16 staging is what 'medium' allowed there before). ggml_prec_set_src(F32) on the product does not help: ggml-vulkan then declines it, and
ggml-cuda declines it on Ampere. Block-quantised products on ggml-vulkan say their activation may be Float16, not quantised
(ggml_prec_set_src(F16) on devices with float_qmm), since ggml 1.0's batched Vulkan products may quantise it to Q8_1 otherwise.
**Open (not built):** (1) ggml-metal has no GET_ROWS_BACK, so scatter_add (the gradient of take: an embedding's gradient) does not run on Metal;
(2) Gemma 3 on ggml-cpu (NEON) with numerics "llama.cpp" differs from llama.cpp at step 0; lead: NEON's Float16 dot products accumulate in half.

Left for Monday and later: weights without a copy on unified memory (S2: ggml_backend_dev_buffer_from_host_ptr over the mapped GGUF, tensors
placed with ggml_backend_tensor_alloc; halves peak memory at load, no effect on tok/s); host reads of Metal results without a copy (S3);
kDLMetal export (S4); ASan with clang's runtime (tools/asan.sh).
NVML memory reporting has its fallback already (process_mem fails without NVML: used = total - free from ggml).

## Round 15: llama.cpp's numerics as a model definition

`Skein\models\load($gguf, numerics: 'llama.cpp')` quantises the activation of each product with a Q8_0, Q4_K, Q5_K or Q6_K weight to Q8_1
(`new Cast($x, 'q8_1')`, once `Skein\quantize()`; quantize_row_q8_1_ref bit for bit); the default stays exact. Why those four types: ggml-cuda's MMVQ for them is the
product of the two dequantised operands (integer dot products, the K-quants' minimums times the integer sum of q); for Q4_0, Q4_1, Q5_0 and
Q5_1 it uses the float sum of the unquantised activation for the offsets, and its MMQ (more than 8 rows) does that for Q4_K/Q5_K too:
not a product of dequantised operands, so not part of the definition. The plugin holds a Q8_1 value as ggml's Q8_0, made by ggml's own
quantiser of the device (ggml_cast to Q8_0), and feeds its dequantisation to the product: ggml's integer products requantise those values to
exactly the same q and d (d' = 127 d / 127, q' = q in any rounding mode), so ggml-cuda multiplies the block-quantised weight as it is, for every
batch (MMQ's block sums become d * sum(q)). **Correction (round 26): the first quantisation is not quantize_row_q8_1_ref's.** d is the same
(amax / 127 in Float32, then Float16), but ggml-cpu (AVX2 quantize_row_q8_0 and the repacked quantize_mat) and ggml-vulkan compute
x * (127 / amax) and round half to even, where the reference computes x * (1 / d) and rounds half away from zero; ggml-cuda divides x / d. Where
the scaled value is within a Float32 ulp of a half-integer a q differs by one, and that element of the activation by d. The Mac bring-up's case
(K 6912, N 256, T 16, scale 2000, Q8_0 weight): x = -1617.33203 in a block of amax 1965.5614, x * (127 / amax) = -104.5 in Float32 (-104.500000776
exactly): ggml-cpu and ggml-vulkan q = -104, the reference -105, the product 1.7e-4 of the largest off (deterministic, Linux and macOS alike;
ggml-vulkan has 3 such q in that activation, ggml-cuda none). This is the "rounds a q the other way" of the contract of `Cast` to q8_1 (`Skein\quantize()` until round 61) (relative
1e-3 of the largest result), not a requantisation error. Kept rather than replaced by exact ops in the graph: the reference's q needs each block's
maximum in front of every product, and llama.cpp's own activations are these device quantisers' (numerics "llama.cpp" stays what llama.cpp does). ggml-cpu
does the same for weights whose dot type is Q8_0 or Q8_1; its K-quants quantise to 256-element Q8_K blocks, which cannot hold these values:
a dense Float32 weight there. Vulkan and Metal multiply the dequantised activation by the weight in floating point. Vulkan's MMVQ is not used:
GGML_VK_DISABLE_MMVQ / FORCE_MMVQ are read once per device for the whole process (no per-product choice), and on the 3090 it is not faster
(llama-bench Llama 1B: Q8_0 386 forced / 395 off, Q4_K_M 473 / 482).

Steady decode tok/s; tokens against llama.cpp on the same device (CUDA vs CUDA, Vulkan vs Vulkan, CPU vs CPU: `llama-greedy`, NGL=99);
exact-definition numbers from round 14 in brackets; CPU 8 threads:

| model | ggml-cuda | ggml-vulkan | ggml-cpu | llama.cpp CUDA / Vulkan / CPU | tokens (CUDA / Vulkan / CPU) |
|---|---|---|---|---|---|
| Llama 3.2 1B Q8_0 | 242 (136) | 215 (243) | 22.3 (7.1) | 461 / 391 / 17.0 | identical / identical / identical |
| Llama 3.2 1B Q4_K_M | 286 (135) | 232 (248) | 5.4 (5.7, dense) | 595 / 477 / 34.0 | identical / identical / identical |
| Gemma 3 1B Q8_0 | 215 (148) | 143 (154) | 18.1 (8.2) | 348 / 284 / 20.8 | first token (llama gap 0.23) / identical / identical |
| Qwen3 1.7B Q8_0 | 201 (105) | 146 (165) | 10.8 (4.0) | 304 / 273 / 13.7 | identical / at 4 (gap 0.19) / at 4 (gap 0.02) |
| Phi-3.5 Q4_K_M | 167 (54) | 130 (143) | - | 234 / 194 / 12.4 | identical / identical / - |
| Mistral 7B Q4_K_M | 100 (did not fit) | 90 (97) | - | 155 / 123 / 5.9 | at 25 (gap 0.07) / identical / - |
| Qwen3-30B-A3B Q4_K_M | 115 (-) | 78 (87) | - | 207 / 152 / 7.5 | at 5 (gap 0.09) / identical / - |

Closeness to llama.cpp, teacher-forced along its tokens (mean |our logit of its best token - its top logit|): the Q8_1 activation does not
bring us measurably closer. Llama 1B Q8_0 vs llama.cpp CUDA 0.068 (exact 0.061), Q4_K_M 0.078 (0.073); vs llama.cpp CPU 0.075 (0.072); Qwen3
1.7B vs CPU 0.090 (0.107); Gemma 3 vs CUDA 0.30 (0.21). The activation's quantisation moves the logits about as much as llama.cpp's other
float differences (fusions, attention reading q in Float16, summation order), so tokens agree up to near-ties either way. What the definition
buys is speed and memory: ggml-cuda 1.7-3x (Mistral 7B now fits), ggml-cpu on Q8_0 models at llama.cpp's speed. Vulkan pays 5-12 % for the
explicit quantise/dequantise pair (one per activation, shared by q/k/v and gate/up).

### After the node work (round 15, final)

Nodes of one decode step (ours from SKEIN_GGML_TRACE; llama.cpp's by walking its graph with cb_eval, the same step; "compute" leaves out
reshape/view/permute/transpose):

| model | ours total / compute | llama.cpp total / compute | the difference |
|---|---|---|---|
| Llama 3.2 1B | 817 / 432 (was 1,049) | 502 / 310 | rope: 4 kernels (2 mul, roll, add) against ggml's one ROPE (96); the Q8_1 pairs in llama.cpp numerics |
| Gemma 3 1B | 1,411 / 901 | 1,047 / 735 | rope (156); the embedding scale and Gemma's extra norms are the same in both |
| Qwen3 1.7B | 1,389 / 844 | 986 / 650 | rope (168); q/k norms the same |

ggml's ROPE computes its own angles (powf of the base per pair), not the model's cos/sin tables, so it is not the same operation and is not used.
Closed this round: the copies around rope (it now runs in the heads' layout; interleaved pairs roll within the pair), the copies of attention_kv's
inputs, the Float16 cast of new keys and values (set_rows converts), gelu(a) * b as GEGLU.

Final tok/s (CPU 8 threads); tokens against llama.cpp on the same device:

| model | definition | ggml-cuda | ggml-vulkan | ggml-cpu | tokens CUDA / Vulkan / CPU |
|---|---|---|---|---|---|
| Llama 3.2 1B Q8_0 | exact | 156 | 271 | 5.7 | = / = / = |
| | llama.cpp | 338 | 251 | 20.2 | = / = / = |
| Llama 3.2 1B Q4_K_M | exact | 155 | 283 | 5.7 | = / = / = |
| | llama.cpp | 421 | 282 | 5.8 (dense K-quants) | = / = / = |
| Gemma 3 1B Q8_0 | exact | 158 | 184 | 6.4 | token 0 (gap 0.23) / = / = |
| | llama.cpp | 239 | 157 | 20.2 | token 0 (gap 0.23) / = / = |
| Qwen3 1.7B Q8_0 | exact | 108 | 184 | 4.0 | = / = / = |
| | llama.cpp | 223 | 151 | 17.0 | = / 4 (0.19) / 4 (0.02) |
| Phi-3.5 Q4_K_M | exact | 55 | 164 | - | = / = / - |
| | llama.cpp | 178 | 141 | - | = / = / - |
| Mistral 7B Q4_K_M | exact | does not fit | 105 | - | - / 25 (0.03) / - |
| | llama.cpp | 125 | 98 | - | 25 (0.07) / = / - |
| Qwen3-30B-A3B Q4_K_M | exact | - | 97 | - | - / = / - |
| | llama.cpp | 120 | 86 | - | 5 (0.09) / = / - |

llama.cpp itself: CUDA 461 / 595 / 348 / 304 / 234 / 155 / 207, Vulkan 391 / 477 / 284 / 273 / 194 / 123 / 152, CPU 17.0 / 34.0 / 20.8 / 13.7 /
12.4 / 5.9 / 7.5 (same order). ggml-vulkan with the exact definition is now 55-80 % of llama.cpp Vulkan, ggml-cuda with llama.cpp's numerics
55-81 % of llama.cpp CUDA, ggml-cpu on Q8_0 models with llama.cpp's numerics at or above llama.cpp's CPU speed (it quantises activations to Q8_0
blocks itself; we quantise once per activation and share it).

## Round 17: every GGUF model, both definitions (after parametric rope, two-pass argmax)

tok/s, CPU 8 threads; tokens against llama.cpp on the same device ("=" identical, else the first difference and llama.cpp's gap there); nodes per step
on ggml-vulkan (exact):

| model | nodes | definition | ggml-cuda | ggml-vulkan | ggml-cpu | tokens CUDA / Vulkan / CPU |
|---|---|---|---|---|---|---|
| Llama 3.2 1B Q8_0 | 636 | exact | 162 | 338 | 5.6 | = / = / = |
| | | llama.cpp | 372 | 310 | 23.8 | = / = / = |
| Llama 3.2 1B Q4_K_M | 636 | exact | 162 | 404 | 5.7 | = / = / = |
| | | llama.cpp | 435 | 336 | 4.1 (dense K-quants) | = / = / = |
| Gemma 3 1B Q8_0 | 1,205 | exact | 167 | 233 | 5.9 | 0 (0.23) / = / = |
| | | llama.cpp | 267 | 210 | 15.5 | 0 (0.23) / = / = |
| Qwen3 1.7B Q8_0 | 1,180 | exact | 112 | 237 | 4.2 | = / = / = |
| | | llama.cpp | 235 | 193 | 12.9 | = / 4 (0.19) / 4 (0.02) |
| Phi-3.5 Q4_K_M | 1,276 | exact | 56 | 181 | - | = / = / - |
| | | llama.cpp | 190 | 160 | - | = / = / - |
| Mistral 7B Q4_K_M | 1,212 | exact | does not fit | 114 | - | - / 25 (0.03) / - |
| | | llama.cpp | 130 | 106 | - | = / 25 (0.03) / - |
| Qwen3-30B-A3B Q4_K_M | 3,852 | exact | - | 115 | - | - / = / - |
| | | llama.cpp | 128 | 98 | - | = / = / - |

llama.cpp itself (same order): CUDA 461 / 595 / 348 / 304 / 234 / 155 / 207, Vulkan 391 / 477 / 284 / 273 / 194 / 123 / 152, CPU 17.0 / 34.0 / 20.8 /
13.7 / 12.4 / 5.9 / 7.5. ggml-vulkan (exact) is now 75-93 % of llama.cpp Vulkan (Mistral 93 %, Llama Q4_K_M 85 %); ggml-cuda with llama.cpp's numerics
63-84 % of llama.cpp CUDA. (The CPU columns vary with the box's load: two runs of Llama Q8_0 gave 20.2 and 23.8.)

## Round 17: the shapes ggml fuses

### What ggml fuses (llama.cpp 1269cb1ff, the tree the plugin builds against)

ggml-vulkan (ggml_backend_vk_graph_compute, in this order; every pattern needs consecutive nodes, each intermediate read by the next only, and the
same shapes along the chain — ggml_can_fuse / ggml_can_fuse_subgraph with explicit edges):
- MULTI_ADD: a run of ADDs, all Float32, the same shape, aligned (one kernel for up to 9).
- MUL_MAT_ADD, MUL_MAT_ADD_ADD: a matrix-vector product (one row) then adds of a same-shape, same-stride Float32 operand (bias, residual).
- MUL_MAT_ID_ADD_ID(_MUL), MUL_MAT_ID_MUL: experts' product, bias by expert id, scale [1, k] per expert (mat-vec only, contiguous scale).
- RMS_NORM_MUL_ROPE_VIEW_SET_ROWS, RMS_NORM_MUL_ROPE, RMS_NORM_MUL: Float32 contiguous; the rope NORM or NEOX, rows of at most 1024; the view
  must flatten two dims of the rope's result into one (the cache row of all heads of a position), set_rows with I64 rows.
- ROPE_VIEW_SET_ROWS (the same view condition), SSM_CONV(+ADD)+SILU, SNAKE (mul, sin, sqr, mul, add).
- TOPK_MOE in five shapes (early softmax with and without the normalisation, late softmax, sigmoid and sqrt(softplus) with bias): the exact node
  sequences of llama.cpp's build_moe_ffn, e.g. soft_max, reshape, argsort, view, get_rows, reshape, sum_rows, clamp, div, reshape.
- ggml_vk_graph_optimize reorders a graph so these become consecutive: it pulls a ROPE to its RMS_NORM+MUL only when the rope's positions (and
  factors) are leaves, and a VIEW+SET_ROWS to its ROPE; it keeps TOPK_MOE and SNAKE sequences that are already in order.

ggml-cuda (ggml_cuda_graph_evaluate_and_capture): topk_moe (the same sequences), ROPE+VIEW+SET_ROWS, SNAKE, runs of ADD or MUL, MUL_MAT(+bias)+
MUL_MAT(+bias)+GLU (gate, up and the GLU in one product kernel, also for MUL_MAT_ID), MUL_MAT+ADD bias, RMS_NORM+MUL(+ADD), SSM_CONV(+ADD)+SILU,
UNARY+MUL (silu, sigmoid, softplus), RELU+SQR, SCALE+TANH+SCALE. ggml-cuda's graph_optimize exists too.

Neither backend caches recorded work between identical steps on Vulkan: ggml-vulkan records every node's dispatch on every compute (batched
submits overlap the recording with the GPU). Our usage does not defeat anything there (no cache to hit; the plan's graph, allocation and bound
addresses stay the same from step to step). The host side: about 1.9 ms of CPU for 595 nodes (about 7 us a dispatch) against 2.5 ms of GPU for
Llama 3.2 1B, overlapped. ggml-cuda's CUDA graphs do engage (round 14).

### What changed (commits 981640d, c183f51 and the one after)

- The plugin calls the backend's graph_optimize (ggml_backend_sched does it before every compute; we compute the graph directly).
- rope's positions written position + iota(T) become an I32 leaf (as llama.cpp's inp_pos) without a reshape node: Vulkan's RMS_NORM_MUL_ROPE
  now fires for every q/k norm (Qwen3, Gemma 3, Qwen3-30B-A3B).
- llama.cpp numerics on CUDA and the CPU: the integer products get the unquantised activation and quantise it themselves (no quantise and
  dequantise pair: 130 kernels a step for Llama 1B, 192 for the MoE).
- The MoE: the router as llama.cpp's sequence (TOPK_MOE_EARLY_SOFTMAX_NORM), the expert weighting on mul_mat_id's result (MUL_MAT_ID_MUL), the
  sum over experts as views and adds (MULTI_ADD, the residual add joining), the gate/up GLU on mul_mat_id's results with shared activation and
  ids tensors (CUDA's fused gate+up+GLU product).

| model | Vulkan dispatches (ours / llama.cpp) | CUDA kernels (ours / llama.cpp) | ggml-vulkan exact (llama.cpp Vulkan) | ggml-cuda llama.cpp numerics (llama.cpp CUDA) |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0 | 279 -> 272 / 229 | 483 -> 353 / 310 | 338 -> 342-349 (391) | 372 -> 406-415 (461) |
| Qwen3 1.7B Q8_0 | 515 -> 452 / 397 | 649 / 594 | 237 -> 247-252 (273) | 235 -> 279-283 (304) |
| Gemma 3 1B Q8_0 | 527 / 499 | 658 / 657 | 233 -> 250-274 (284) | 267 -> 302-329 (348) |
| Qwen3-30B-A3B Q4_K_M | 1,376 -> 898 / 821 | 1,665 -> 1,329 / 1,254 | 115 -> 144 (152) | 128 -> 183-185 (207) |

(Ranges: two runs; the 3090's clocks vary by a few percent between runs.) Tokens: unchanged against llama.cpp on each device (identical, but
Gemma 3 on CUDA at token 0 and Qwen3 with llama.cpp numerics on Vulkan at token 4, both near-ties as in round 15).

### The gap left, and why

- **KV cache writes (16-28 dispatches a step):** llama.cpp's cache is row-major per position ([MAX, Hk*D]); a rope's result is viewed flat and
  written with set_rows, which ggml fuses into the rope (ROPE_VIEW_SET_ROWS, and with the norm on Vulkan). attention_kv's cache is [B, Hk, MAX, D]
  (the layout of ONNX's GroupQueryAttention); set_rows writes per head, and no ggml fusion covers that. Changing the cache layout would change
  attention_kv's definition; not done.
- **Argmax on the GPU (about 25 dispatches, ~100 us a step):** llama.cpp samples on the host from the logits; skein's step computes the first
  index of the largest on the device (two-pass now, round 16). Small, but it is most of the remaining CUDA/Vulkan kernel difference for 1B models.
- **Host time outside the plan (~0.25 ms a step):** skein-std's Generator in PHP (feeding the token, reading the result).
- Gemma 3 on Vulkan matches llama.cpp's dispatch count closely; its remaining difference is the cache writes.

### Candidate upstream contributions (drafts; nothing goes upstream without Frode)

1. **ROPE + PERMUTE/VIEW + SET_ROWS into a head-major cache** (ggml-vulkan and ggml-cuda). Pattern: rope (NORM/NEOX) of [D, H, T], a permute or
   view to [D, T, H], set_rows into a [D, MAX, H] cache with I64 rows (per head). The fused shader already writes rows; it would index the
   destination per head instead of one flattened row. Expected gain: one dispatch per layer per K cache (16-48 a step on our models), about
   3 us each on the 3090 (2-4 % of a 1B step on Vulkan), for every frontend that keeps ONNX/BNSH-layout caches.
2. **A multi-workgroup argmax** (Vulkan, CUDA): ggml_argmax runs a row in one workgroup (245 us for 128k values on the 3090). A two-pass
   argmax (rows of 1024, then the best of the bests) takes 2 dispatches and ~9 us; with "the first index of the largest" as the tie rule it
   would also make an exact greedy argmax one op. Expected gain for any graph that argmaxes a vocabulary on the device: ~240 us a step.
3. **Recorded command buffers for repeated identical graphs** (Vulkan): replaying a recorded step when the graph, its allocation and the bound
   addresses are unchanged (what CUDA graphs give ggml-cuda). Expected gain: ~1.9 ms of host CPU a step recorded once instead of each step;
   the GPU time does not change, but small models are close to host-bound on Vulkan.

RotaryEmbedding (round 17, A3) is not claimed. In an nsys profile of Qwen3.5 0.8B on onnxruntime CUDA the rope's decomposition (sin/cos,
concat, elementwise) is 1-3 % of the kernel time, and the operator wants cos/sin caches by position_ids (a maximum position to size them).

## Round 18 (A2): attention_kv's cache by positions; graph_optimize kept; the "duplicate rope" explained

- **cache_layout** (attention_kv): 0 "heads" [B, Hk, MAX, D] (the default) or 1 "positions" [B, MAX, Hk, D], a position's keys of all heads together as
  llama.cpp keeps them; a layout of the state, the same meaning (the decomposition writes the slice along axis 1 and attends over a permutation).
  GGUF models use positions. The ggml plugin makes such a cache a leaf of rows [D * Hk, MAX] (set_rows' destination as a leaf, as llama.cpp's: with
  a reshape in between ggml-vulkan sees the cache as a source of the fused nodes overlapping their result and does not fuse), the new keys as a flat
  view of the rope that made them, and expands the set_rows at once. The onnxruntime plugin refused it (GroupQueryAttention is BNSH): the decomposition.
- **graph_optimize** (ggml-backend-impl.h of the pinned tree; a static_assert makes its absence a compile error; ggml/fusion_order.phpt checks the
  fusions it must keep on Vulkan): it does more than keep fusions together: it groups independent nodes so ggml-vulkan needs fewer barriers.
  Without it Llama 3.2 1B ran 321 tok/s, with it 354, although it then separates Llama's (normless) key rope from its view and set_rows (16
  dispatches more; pulling them back together after it cost more than it saved: 337). Models with a key norm keep the 5-node fusion.
- **The Gemma "duplicate rope"** (round 17): not a duplicate. The plugin's graph had 52 ROPE nodes and no node twice after graph_optimize.
  ggml-vulkan disables a fusion it has matched when the fused result overlaps a source outside the group (here: set_rows' destination given as a
  reshape node, and ggml-alloc's reuse once same-shape reshapes were dropped) and then runs the nodes one by one, but its perf logger keeps the
  fused name for the first of them: the log showed the fusion and the separate MUL and ROPE both. Candidate upstream fix (draft): clear
  fusion_string when need_disable is set.

| model | Vulkan dispatches (llama.cpp) | CUDA kernels (llama.cpp) | ggml-vulkan exact (llama.cpp Vulkan) | ggml-cuda llama.cpp numerics (llama.cpp CUDA) |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0 | 272 (229) | 353 -> 337 (310) | 341-357 (391) | 406-415 -> 438 (461) |
| Qwen3 1.7B Q8_0 | 452 -> 424 (397) | 649 -> 621 (594) | 244-251 (273) | 276-281 (304) |
| Gemma 3 1B Q8_0 | 527 -> 501 (499) | 658 -> 632 (657) | 238-268 (284) | 327-329 (348) |
| Qwen3-30B-A3B Q4_K_M | 898 -> 848 (821) | 1,329 -> 1,281 (1,254) | 144 -> 152 (152) | 184-185 (207) |

## Round 18 (B): backward graphs on ggml

`Skein\grad()` writes gradients in primitives (a named operation's through its decomposition; its forward value stays the named node). The plugin
now translates what those graphs use (all exact, checked against the reference backend on every device in tests/ggml/primitives.phpt):

| primitive | ggml |
|---|---|
| `where` | `get_rows` on the pairs (a, b) of each element, row `1 - c`: exact for infinities and NaN, which `c*a + (1-c)*b` is not (attention's `-inf` mask) |
| `less`, `equal` | `step(b - a)`, `1 - step(abs(a - b))` (Bool held as Float32 0/1; NaN == x comes out true: left out of the tests) |
| Bool `and`, `or`, `xor` | `mul`, `a + b - ab`, `abs(a - b)` |
| `maximum` (general) | the select above on `step(b - a)` |
| `max` along axes | reduced axes innermost, `argmax`, `get_rows` of the value at it (batched over the rows: no index arithmetic) |
| `full` | `ggml_fill` (or `scale_bias` of an `arange`) |
| `pad` with a value | `pad_ext` plus value times the padding |
| `update_slice` | `ggml_set` on a copy; a run-time start: `set_rows` along that axis (the axis made the outer one of a matrix) |
| `slice` | a run-time start: `get_rows`; a step on the innermost axis: the span viewed, then `get_rows` (a view cannot stride its innermost axis: before, such slices were wrong) |
| `take` | any axis, vectors: `get_rows` on the matrix [rest, axis] |
| `scatter_add` | `get_rows_back` on the same matrices, plus x |
| `pow` | `exp(b log|a|)`, the sign for odd integer b, NaN for negative a and fractional b, 1 for b = 0 (within 1 ulp) |
| `erf` | Abramowitz and Stegun 7.1.26 (`|error| <= 1.5e-7`; ggml has no erf) |
| casts | to Bool, from Bool, float to integer (truncation), Int32 <-> Int64 |
| Int64 captured tensors | converted to I32 once, when the plan is made |
| values of 5 dimensions | the leading ones of 1 dropped before translation (attention's decomposition, `[B, Hk, G, T, D]` with B = 1) |

Claims changed: `attention` and `attention_kv` only for head sizes ggml-cuda's flash attention has (40, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512, 576),
`gated_delta_rule` only for ggml-vulkan's (16, 32, 64, 128); others run as the decomposition, which now translates (claims are per program, not per device).
The known defects of tests/ggml/named_ops.phpt went from 34 to 4 (Vulkan's precision, below).

What runs where in a training step (tiny Llama, ggml-cuda; SKEIN_GGML_TRACE): forward kernels `RMS_NORM`, `ROPE`, `SILU` (Qwen3.5 also `GATED_DELTA_NET`,
`SSM_CONV`, `L2_NORM`); everything of the backward as primitives: `MUL` 96, `CONT` 89 (permutes), `ADD` 60, `MUL_MAT` 59, `SUM_ROWS` 49, `DIV` 29, then `SET`,
`SET_ROWS`, `GET_ROWS`, `GET_ROWS_BACK`, `ARGMAX`, `FILL`, `STEP`, `CONCAT`. ggml's backward kernels (`RMS_NORM_BACK`, `SOFT_MAX_BACK`, `ROPE_BACK`, `SILU_BACK`,
`CROSS_ENTROPY_LOSS_BACK` (CUDA only), `OUT_PROD`, `OPT_STEP_ADAMW`) are not used: that needs backward operations in the IR (next step).

Precision. ggml's Float32 x Float32 `mul_mat` is not Float32 on the GPUs of this box (plain ggml, plugins/ggml repro-style test, 16x64x128): ggml-cpu 8.9e-8,
ggml-cuda 5.9e-4 (its MMF kernels use TF32 mma; cuBLAS is set to TF32 too; `NVIDIA_TF32_OVERRIDE=0` and `GGML_CUDA_FORCE_CUBLAS` change nothing), ggml-vulkan 2.6e-4
(the shaders stage Float32 operands as Float16, coopmat or not). So gradients on the GPUs are within ~1e-2 relative (tiny Llama: CUDA worst 3.3e-3, Vulkan 1.2e-3;
Qwen3.5: 9.1e-3 / 1.2e-2), on ggml-cpu like the reference. A 3xTF32 split (hi/lo operands) would buy Float32 accuracy for 3 products: not done.

Upstream: ggml-cuda's and ggml-cpu's `supports_op` claim `ADD`/`MUL`/... with a Float32 src0 and a Float16 src1 into Float32, but binbcast.cu reads src1 as float
(asserts) and binary-ops.cpp aborts. The plugin gives that combination to ggml-vulkan only.

## Round 21: training on ggml (step 5 of the training track)

grad() now writes named backward operations, each defined as the gradient of its operation's decomposition (a backend runs its kernel, every
other backend the decomposition): attention_grad, rms_norm_grad (with a weight), softmax_grad, silu_grad, rope_grad (x; the frequency factors get
none), cross_entropy_grad; and cross_entropy and adamw are named operations. The plugin claims, in Float32:

| operation | ggml | tolerance (op_schema) |
|---|---|---|
| rms_norm_grad | RMS_NORM_BACK(dy w', x); dw: the sum over rows of dy rms_norm(x) (a transpose and SUM_ROWS) | relative 1e-5 |
| softmax_grad | SOFT_MAX_BACK(dy, SOFT_MAX(x)) (the last axis) | relative 1e-5 |
| silu_grad | SILU_BACK | relative 1e-5 |
| rope_grad | ROPE_BACK with the forward's parameters | as rope's |
| cross_entropy, cross_entropy_grad | CROSS_ENTROPY_LOSS(_BACK) on one-hot labels [V, N] (CUDA, CPU); Vulkan, which has neither: the same formulas with ggml's SOFT_MAX | relative 1e-5 |
| adamw | OPT_STEP_ADAMW on copies of p, m, v; its parameters (with 1 / (1 - b^t)) made in the graph from the step | relative 1e-6 |

tests/ggml/backward_kernels.phpt runs them with require_kernels on every device; ggml/grad.phpt and the tiny models' gradients pass as before.
Two decompositions changed meaning-preservingly for ggml's sake: attention's mask is added (a select on [Tq, S] only, not on the scores) and the
cross-entropy's pick is a product with the one-hot mask (ggml's exact select, get_rows on value pairs, is slow on 65M elements; and the flat
index i * V + t of the earlier take exceeded 2^24, which ggml's Float32 index arithmetic cannot hold: the 1B LoRA's loss on ggml was wrong).

Training measured (Float32 models; ggml-cuda's products are TF32, ggml-vulkan's Float16-staged: compare with PyTorch TF32):

| | tiny Llama, 50 AdamW steps: max \|loss - PyTorch\| | tiny Qwen3.5 | Llama 3.2 1B LoRA tokens/s | 1B LoRA max \|loss - PyTorch TF32\| (300 steps) |
|---|---|---|---|---|
| reference | 1.2e-5 | 1.3e-5 | | |
| ggml-cuda | 1.5e-3 | 1.8e-3 | 614 -> 1889 (decomposition fixes) -> 2450 (backward kernels) | 1.2e-3 |
| ggml-vulkan | 2.6e-4 | 4.3e-4 | 660 -> 1137 -> 2149 | 4.7e-2 |
| XLA (pjrt) 'default' | | | 4331 | 1.4e-3 |
| PyTorch + PEFT TF32 | | | 4239 | |

ggml-cuda's LoRA step (nsys, 200 ms of GPU work per step, GPU-bound): TF32 GEMMs 85 ms; what attention's decomposition costs (it is not claimed:
see below): the row maxima as ARGMAX + GET_ROWS 15 ms, transposes and copies (CPY) 25 ms (the attention's permutes and the transposed weights of the
backward products), elementwise 40 ms.

### What ggml lacks for training (drafts for upstream; nothing sent)

1. **Flash attention backward on the GPUs.** ggml has FLASH_ATTN_BACK on the CPU only. Attention with a causal mask (training) is decomposed
   on ggml now, forward recompute and backward: about 55 ms of the 200 ms step (the scores [H, T, T] through ~15 elementwise passes, the row
   maxima, the copies). A fused backward (and a forward that keeps the log-sum-exp) would save most of it: an estimated 1.3x on the 1B LoRA.
   The forward alone could be claimed today (FLASH_ATTN_EXT with a causal mask tensor made in the plan: no upstream change); the gain is small
   without the backward, which recomputes the forward.
2. **Products with transposed operands.** mul_mat contracts the first dimension of both; the backward's dX = dY W and dW = X^T dY need a
   transposed copy of one operand (CPY transpose: 13 ms per step, mostly the 2048 x 8192 weights). A mul_mat flag for transposed src0, or
   OUT_PROD on the GPUs for all shapes, would remove them: an estimated 5-8 %.
3. **Float32 GEMM in Float32 (CUDA) and without Float16 staging (Vulkan).** ggml-cuda's F32 x F32 products are TF32 and ggml-vulkan stages them
   as Float16: training curves drift (Vulkan: 4.7e-2 from PyTorch over 300 steps of the 1B LoRA, CUDA 1.2e-3). A precision op param honoured by
   both (GGML_PREC_F32 means TF32 off / Float32 shared memory) would make the Float32 run comparable with XLA's 'highest'.
4. **A cross-entropy that takes class indices.** CROSS_ENTROPY_LOSS(_BACK) take labels [V, N] (the one-hot made in the graph: 250 MB for N = 512,
   V = 128,256); CUDA only for the backward (Vulkan has neither). Indices would save the one-hot and its comparisons (~5 ms per step).
5. **A row maximum and an exact select.** No MAX reduction (we use ARGMAX + GET_ROWS) and no select (GET_ROWS on value pairs): both are slow
   on large tensors; they appear in every decomposition with a softmax or a mask.
6. **AdamW in place on the caller's tensors.** OPT_STEP_ADAMW updates its operands in place; with Skein's functional semantics the plugin copies
   p, m and v first (3 copies of the trainable parameters per step; negligible for LoRA, a full fine-tune's parameter memory times 3).

## Round 28: slot pools

- `set_rows(pool, slots, rows)` is `ggml_set_rows` on the pool leaf seen as rows [R, S], in place (the pool is an alias target: its result is a view
  of the bound memory). Claimed only for a pool that is an input of the program and that nothing reads after the write (the take of the rows'
  states before it is an ancestor).
- `attention_kv` with slots: the positions and the slots are read on the host before a run (inputs, or inputs concatenated: the calls of a coalesced
  run). The new keys and values go in with one `ggml_set_rows` per cache at rows computed on the host (positions layout: slot * MAX + p + t of rows
  [D * Hk]; heads layout: (slot * Hk + h) * MAX + p + t of rows [D]). Attention is one flash attention per row over a view of its slot: the view is
  made once with offset 0 and its offset (slot * MAX * Hk * D) is set before each run, after the allocation (ggml-cuda's graph capture sees the
  changed address and updates). Each row has its own Float16 mask tensor (a view per row of one mask broke ggml-vulkan's offset alignment).
- rope with positions per row [B, 1, T]: the B * T tokens as one sequence ([D, H, T * B]).
- Reading a ggml device tensor from the host takes the plugin's lock that the worker holds while a run executes: a Generator with slots keeps each
  sequence's small inputs and outputs in host memory, else a sequence's read waits for the other's run and the two never coalesce.

### Round 28: batched decode of the 27B (what it took, in the order found)

Qwen3.8-27B Q4_K_M, slots 8, ggml-cuda; aggregate decode tok/s at B = 1/2/4/8, first 11.6 / 12 / out of memory, now 31.9 / 49.1 / 62.5 / 68.3.

- `where(c, a, b)` is a get_rows over pairs (exact for every value). With rows of one element it ran at a few GB/s (190 us for a million
  elements): a recurrent state's reset at position 0 (`where(equal(positions, 0), 0, take(pool, slots))`) cost 9 ms a step on the 0.8B. A c that is
  the same along the inner dimensions now picks whole rows of them.
- `take(pool, slots, 0)` of an input at indices read on the host: a view per row (SlotView: offset set each run, bounds checked against the pool);
  one row is no copy. A view must be made in its final shape: a reshape of a view keeps the offset the view had when the reshape was made.
- gated_delta_rule's state from a slot pool (`take`, or `where(c per row, scalar, take)`), its new state written back only by `set_rows` of the same
  pool and slots, a program result: the pool's memory holds ggml's order (LAYOUT_HEADS_T), no transposes in and out per step.
- Graph memory: one `ggml_gallocr` per device for every plan (they run one at a time). Each composition of a coalesced batch and each prefill
  chunk is a plan; their memories added up did not fit next to a 27B. A plan allocates again when another ran since; the tensors the allocator
  placed are cleared first (`ggml_gallocr_alloc_graph` places only tensors without memory: the old addresses were kept, CUDA error invalid argument).
- Inputs of 16 MB and more (slot pools, caches) have no memory of their own until a run uploads one (bound to the caller's tensor otherwise):
  each plan held 1.2 GB of pool leaves it never used.
- Scalars (the program's constants) are uploaded when their value changes: a slot step has about 200 of them, each upload a synchronous copy (5 ms a
  step on the 27B), and the dtype of each was looked up over every step every run.
- A product of a 2-D weight with a batch of activations [K, T, B] is one product of [K, T * B] on CUDA: as a batch, the quantised products read the
  weight per batch entry (B = 2 cost twice B = 1). Not on Vulkan: there the batch form is faster (0.8B, 2 rows: 136 tok/s as a batch, 48 flattened).
- Dynamic batching leapfrogged: a call queued while a run was in flight launched alone the moment the run finished, before the finished call's
  caller had issued its next call; two sequences alternated single-row runs. A batcher now starts no run while a finished run's calls are owed to
  their callers (core, `Batcher::owed`).
- Not yet: about 12 ms a step per row beyond the first on the 27B (B = 8: 117 ms against 31 ms), not the products (llama.cpp's B = 8 step with the same
  kernels takes 77 ms). Prefill of B coalesced prompts is one plan of B * T tokens (B = 8 x 128: 1,024 tokens of Float32 activations).

## Round 29: batched decode made fast

The 27B (Q4_K_M, ggml-cuda, 3090, driver 580), aggregate decode tok/s at B = 1/2/4/8 (`skein_batch.php`): round 28 31.9 / 49.1 / 62.5 / 68.3, now
see docs/benchmarks/qwen38-27b-3090.md. One sequence through a slot (B = 1) runs as fast as the plain step without slots (36.3 against 35.7).
Found with nsys (`--cuda-graph-trace=node`: the kernels inside ggml-cuda's CUDA graphs; `QdstrmImporter`, then `nsys export -t sqlite`), in the order found:

- **The reset of a recurrent state at position 0** (`where(equal(positions, 0), 0, take(pool, slots))`) was a select: both sides concatenated as pairs of
  rows, then a get_rows, every step, for every linear-attention layer (48 on the 27B: 3 MB states), plus ~6 scalar kernels per `equal`. 2.6 ms a step at
  B = 1. Now a pattern (`Tr::slot_reset`): c = equal(x, k) per row with x and the slots read on the host, a scalar fill, the pool an input read only by
  this take and written back by set_rows at the same slots. The rows that start a sequence are filled in place before the run (`SlotReset`: a memset for
  0); the where is the take (a view at B = 1). The pool's rows are written by the set_rows anyway, so filling them first changes nothing else.
- **take(pool, slots) of B rows** was a view per row and a chain of B - 1 concats: B^2 / 2 rows copied (the 27B at B = 8: 26 ms a step). Now one
  `ggml_get_rows` of whole rows (ggml-cuda's vectorised kernel copies 3 MB rows at memory speed: the note of round 28 about slow get_rows was the
  scalar kernel, for rows of one element); the slots are bounds-checked on the host before the run (`slot_checks`).
- **Views made of a slot view** (a reshape of the take's view, which `sum` or a cast made) kept the offset the slot view had when they were made: a row
  in any slot but 0 read slot 0's state. Every view derived from a slot view is now found after translation (`Plan::slot_deps`) and moved with it each
  run. Regression: tests/slots.inc (the reset of a pool state, B = 1 and 3, fills 0 and 1.5, an infinity and a NaN in the reset rows).
- The gated delta rule's new state went through a copy (`ggml_cont` of a contiguous view) before set_rows: read where ggml made it.
- **argmax of B rows** (a batched step's `next`): the two-pass pattern took one row only, and B rows ran as the decomposition, a select over
  [B, vocabulary] (2.4 ms at B = 8). Now every row at once (positions held in Float32: below 2^24 elements). Test: ggml/argmax_rows.phpt.
- **take along an axis of size 1** (the last token of a decode step, `take(x, t - 1, 1)` with T = 1) is x itself: no permute, get_rows and permute back.

After these the GPU time of a B = 8 step was 68 ms, the step 83 ms: **the host**. Per call of a sequence 1.6 ms (the 8th, which launches the coalesced
run, 3.4 ms), measured by timing the fibers' resumes against the plugin's runs (`SKEIN_GGML_TRACE` now prints the time since the last run):
- the host embedding lookup (`Weights::rows()` of a quantised table) built and compiled a graph per call (0.76 ms): `Skein\dequantize_blocks()` (0.16 ms);
- `prepare()` went through 131 bindings by name, chose the backend and built the shape signature as strings every call (0.5 ms): the last call's
  preparation is remembered (`Bound::Memo`: the same names in the same places, the same dtypes, devices and shapes, the same policy, the same backend
  registry and context options);
- a launch looked up every input of every call by name (131 x 8 x 131 string compares in `compatible()` and the bindings): an index per queued call.
Per call now about 0.8 ms (0.3 ms in libskein, the rest PHP), the launch 1 ms.

Remaining at B = 8 (GPU, per step): the products 42 ms (mmvq with 8 columns: twice its B = 1 time), flash attention per row 3 ms (one kernel per row per
layer), the states' gather and set_rows 5.6 ms (both copy B x 3 MB per layer; llama.cpp copies them as well).

The batch form of the other models (Llama, Gemma3, Qwen3Moe; skein-std): the same slot pools and leading batch axis as Qwen3_5. For the mixture of
experts two patterns took rows of a higher rank: the router (`Tr::moe_router`, softmax -> topk -> normalised, now over the rows of [E, T, B]; the
top-k indices are a view of the sort, made contiguous before their reshape), and the expert products (`ggml_mul_mat_id` with the leading dims of the
4-D batch form as rows). The batch analysis lets `broadcast_to` read the batch size at the axis the broadcast value already carries the batch on
(each token's activation, once per chosen expert). Test: ggml/experts_batch.phpt. Slot gates (B = 1, B = 2, 40 tokens) identical on ggml-cuda and
ggml-vulkan for Llama-3.2-1B, gemma-3-1b, Qwen3-1.7B and Qwen3-30B-A3B (the MoE without the Float32 near-tie check: its second copy does not fit).

**The form of a batched product per backend** (one 2-D weight times activations [K, T, B]): ggml-cuda flattens the batch into the columns of one
product ([K, T * B]: its block-quantised products as a batch read the weight once per entry); ggml-vulkan keeps the batch form (2 rows of the
0.8B: 136 tok/s as a batch, 48 flattened); ggml-metal keeps the batch form: measured on the Mac (`runs/r29/bbench.php`, B fibers
over 8 slots, aggregate tok/s at B = 1/2/4/8), both forms give the same within 0.5 %: Qwen3-1.7B Q8_0 42.9 / 73.4 / 84.2 / 87.8 (flattened
42.7 / 73.3 / 84.1 / 87.7), Llama-3.2-1B Q4_K_M 88.9 / 126.6 / 137.5 / 141.9 (88.5 / 126.3 / 137.1 / 141.6), Mistral-7B Q4_K_M 18.6 / 26.1 / 26.6 /
26.5 (the same). ggml-metal's mul_mv kernels read a broadcast weight once for the whole batch, so the form makes no difference there; the batch
form is kept (no reshape around the product). Metal's scaling stops at B = 4 for another reason (not the products; not investigated).

## Round 30: pipeline stages

- One worker per device (was one for the plugin): a pipeline's stages on two ggml devices run at the same time. Each device has its own recursive
  lock (taken before the plugin's `g_mu`, which `run_plan` releases around `ggml_backend_graph_compute`), so a compile or a run on one device does
  not wait for a compute on another.
- Plan option `host_results=true`: results without a destination are host tensors (malloc'd). A pipeline's stage graphs use it for their hand-overs,
  which the next stage reads through host memory; the worker of the device that made them copies them out.
- A weight that a plan makes on the host when it is compiled (a block-quantised weight dequantised for an exact product, a Float16 weight widened, an
  AWQ weight repacked as Q4_0/Q5_0) is looked up in the weight cache before its bytes are made: the other plans of the model (each prompt length, each
  batch size) use the device's copy. A 1B model with exact numerics took 10 s per new plan before (ggml/dequantised_once.phpt).

## Round 31: numerics per stage, cut points

- Devices report `SK_DEVICE_Q8_1_PRODUCTS` (ggml-cuda, ggml-cpu: MMVQ/MMQ and vec_dot take a quantised activation; not ggml-vulkan, whose MMVQ is
  off, nor ggml-metal). The graph setting `numerics` 'auto' keeps the activation quantisations on such a device under prefer 'speed' and removes them
  elsewhere, per pipeline stage (libskein removes them before compile(): the plugin never sees a Q8_1 it would only dequantise).
- Llama-3.2-1B Q8_0, slots 4, B=1 decode on the 3090: ggml-cuda alone 383.7 tok/s, ggml-vulkan alone 380.8; split cuda + vulkan (caps 3.7 GB
  each) 213.7 before (the whole pipeline exact: the CUDA stage multiplied dequantised Float32 weights), 334.7 after (CUDA stage llama.cpp's
  numerics, Vulkan stage exact). The 0.37 ms a token over the single-device runs is the hand-over through host memory and the second stage's launch.
- Never handed over: Bool values (ggml computes comparisons as Float32 inside a plan and cannot output a Bool: Qwen3.5's `equal(position, 0)`
  failed placement with "No target of the placement can run 'equal'") and Q8_1 activations (held as Q8_0: no CPY out). A stage computes them
  again. Qwen3.5's state pools were written (set_rows, at the end of program order) in the last stage but read in the first: the placer now keeps
  a pool's reads and its write in one stage and orders a set_rows chain right after the layer that made its rows. Qwen3.5-0.8B over cuda +
  vulkan with slots: 170.2 tok/s at B=1, tokens identical (vulkan alone 175.4).
- Host dequantisation and repacking of weights run on up to 16 threads (rows split, serial below 1M elements), into vectors without a zero
  fill. Llama-3.2-1B Q8_0 'exact' on CUDA, first compile 9.36 s -> 0.89 s translation + 1.9 s upload; first token 9.7 -> 3.1 s.
- ggml-rpc: `SKEIN_GGML_RPC=host:port[,...]` registers a device per server (`ggml-rpc:N`, through the "RPC" reg's `ggml_backend_rpc_add_server`;
  needs the plugin built against a ggml with GGML_RPC). An RPC device is treated as Metal-class (float products, precision 0: ggml-rpc does not
  forward supports_op). Mistral-7B Q4_K_M, the Mac M4 (Metal, `ggml-rpc-server -d MTL0` through an ssh tunnel) as stage 0 with a 560 MB cap
  (about 1/8 of the layers) and the 3090 for the rest: B=1/2/4/8 decode 47.0 / 50.3 / 59.9 / 62.7 tok/s (64 new tokens, skein_batch.php);
  the 3090 alone 135.6 at B=1; llama.cpp's own RPC split (1/8 on the Mac) 51.7. Greedy tokens identical to the 3090 alone at B=1 and B=2 (48
  tokens, default numerics: the CUDA stage llama.cpp's, the Mac stage exact).
- Stage coalescing across a pipeline: a stage waits for the calls on their way to it (the rows of a coalesced pass of the stage before, until
  they arrive; the calls through the first stage, until their callers take the results), unless it has a full pass. Before, the first caller
  back ran alone in the first stage and the rest followed one pass behind; the groups chased each other through the stages and never joined
  (passes about equal to rows). With the rule a decode round is one pass per stage, and stages overlap only when there is more than one full pass
  of work (decode is memory-bound: one pass of B rows costs about one of 1 row, so groups that alternate gain nothing over one group). Mistral
  over 3090 + Mac (1/4 on the Mac): B=8 11.3 -> 55.1 tok/s, B=4 51.6 -> 51.9, B=2 55.2 -> 44.5 (two one-row groups alternating had hidden the
  Mac stage behind the CUDA one at B=2: that is all the overlap decode had). 1B Q8_0 forced over cuda + vulkan (1.4 GB caps): B=1/2/4/8
  263.2/296.2/368.6/445.5 -> 272.1/350.6/453.1/511.1. Test: ggml/pipeline_rounds.phpt (4 callers, 12 rounds: 40 and 25 passes per stage before,
  at most 13 after).
- Round 103 replaced that rule (the barrier) with the measured gather rule (README-PHP's pipeline section): a queue runs what it has when its
  device is free unless rows due within about a pass make a pass cheaper per token; max_batch 'auto' grows from 8 while full passes leave
  calls waiting and doubling still pays. Test: ggml/pipeline_flow.phpt (a stage made 15x slower with the test hook `pass_delay_us`).
  Qwen3.8-27B Q4_K_M on the 3090 alone, decode B=32: 237 -> 553 tok/s (the fixed 8 rows a pass was the limit), B=8 unchanged (233).
- Round 104: the 35B (Qwen3.8-35B-A3B Q4_K_M) on the 3090 at B=64 (428 tok/s against 637 at B=32 in round 103's matrix) was the gather
  rule, not memory or plans. Decode on one device settled into two groups of rows (12 + 21 at B=32, 55 + 9 at B=64), each a pass every step:
  the MoE's pass costs about a full read of the touched experts whatever its rows (12 rows 25 ms, 21 rows 33 ms, 33 rows 47 ms, 64 rows
  85-89 ms), so a step cost 58 ms against 47 merged. The rule weighed one step's completion times: it waited only where the queued rows cost
  less than a pass's fixed cost, so groups never joined, and how they split changed from run to run (B=32 measured 347, 565, 637 in different
  runs). Two fixes in run.cpp for a graph on one device: a wait pays when the wait and one pass of all is shorter than the two passes (the
  steady state: the groups come back every step); and callers are expected back with their next call (a pass's end plus the measured
  turnaround, as a pipeline's first stage expects them), so the first one back no longer runs alone. B=32 603-635, B=64 604-624 tok/s once
  measured (its first runs grow the rows-a-pass cap from 32); B=1/8 unchanged (149, 452). B=64 is no faster than B=32 a token for this
  model: a pass of 64 rows costs 1.36 ms a token against 1.47 at 32 (nearly every expert is read at 32 rows already). Test:
  ggml/batch_groups_merge.phpt (the hook `pass_delay_us` now takes `<us>+<us a row>`).
- Round 104, the first run at a new batch size (35B, B=32, three processes: 489/486/479 tok/s, then 602-619): the rows-a-pass cap now starts
  at the rows waiting (ggml/batch_first_step.phpt), so the passes are full from the first step. What remains is one compile inside the
  first run's decode, of a pass of another row count (31 or 30 rows: a plan per size, static shapes): 0.74-0.80 s, of which ordering 0.21 s
  (graph_optimize, writes_after_reads) and ggml's memory plan 0.52 s; translation 0.02 s. It writes no weights: a graph's plans share them
  on the device (keyed by the weight and its conversion, refcounted WBufs; 20,176 MiB shared, 0 written), and the device holds them once
  (ggml/plans_share_weights.phpt; plan_info weights_uploaded / weights_shared; SKEIN_TIMING splits a compile's time this way). Not done:
  padding a pass to a compiled size (30 and 31 rows in the 32-row plan), which would remove that compile.
- Round 104, compositions that do not depend on the timing (the gates' gen-gates.sh: the 0.8B BF16 and the AWQ 27B gave 2 or 3 token
  sums in 10 runs after this round's batching changes; round 103: 1). A graph on one device now waits for every caller expected back
  (no weighing by measured times), given up only far past its due time (a failure guard: 4x its turnaround + 4x the deviation + 10 ms,
  a pass's callers together); callers of a pass come back one after another (the first's turnaround + i x the measured spacing: the
  Mac's 16 callers over 17 ms, ggml/batch_groups_merge.phpt); decode calls only (a prefill neither waits for nor counts as a caller back:
  prefill compositions changed the AWQ 27B's tokens); a deterministic plan keeps round 103's rules (the first round of calls has no
  measured history: two identical rounds ran in other compositions, other bits on Metal, batching.phpt (f)); the queue's timer is set
  only to an earlier time (a timer a caller back woke the calls of later steps: the 0.8B's step 6.3 -> 6.9 ms); synchronous passes set
  the pass end (callers were measured from their own take). gen-gate, class and recipe interleaved, 3+3 runs: the tokens of round 103
  at B=8 and 16 (0.8B BF16, AWQ 27B), 1 sum each; the 0.8B's decode step 6.45 ms (round 103's build 6.31-6.45); the AWQ 27B at B=8
  270 tok/s (round 103 160-174). 35B on the 3090: B=32 500/644/642 and 506/640/640, B=64 649/652/651 and 645/649/648 (two processes).
  Test: ggml/batch_compositions_stable.phpt (six projects, the second round's passes; round 103 and 36678c4 fail it). The cost: a
  caller that leaves (its sequence ended) holds the others until its guard (about 10-60 ms), once, unless it says so:
  sk_graph_batch_leave() / Project::leave() (the Generator calls it when a sequence ends) drops its expectation at once (the one its
  thread's last results made: a caller a step ahead of the others left, the newest of theirs went instead, and they waited its guard).
  ggml/batch_leave.phpt: 16 callers, one leaves after its 4th step, each says so: no step longer than the others by 2 ms (unsaid: 30-45
  ms). Callers back are matched to the newest pass's expectations (oldest first, one that never came was replaced each step and the
  next pass waited for it every step).
- ggml-rpc to black's RTX PRO 6000 over the home LAN (round 103; ggml-rpc-server built from the pinned ggml, runs/r103): the link probe
  measured 0.185 GB/s and a 149 us hop. Qwen3.8-27B Q4_K_M decode over rpc alone: B=1 26.9, B=8 93.7, B=32 121, B=64 136 tok/s (the
  3090: 37.4 / 233 / 553 / does not fit). The overhead is ggml-rpc's own, not Skein's: a pass sends the serialized graph (1.6 MB at B=1, 2.0
  MB at B=32; only token ids come back, 0.1-2 KB), and the server spends about 220 ms of a B=32 pass inside graph_compute (perf:
  ggml_backend_cuda_synchronize, sched_yield; its build is native sm_120a, CUDA graphs off). llama.cpp's own llama-batched-bench on the same
  pinned source shows it: the RTX PRO directly 60 / 266 / 657 tok/s at B=1/8/32, over rpc 36 / 78 / 97.
- Placement over the 3090 and the remote device (round 103): the activation estimate was fixed (gated_delta_rule and the slot pools'
  set_rows asked at the run's sizes, a pool written in place counted once: 27B at 8 slots 27.2 -> 23.7 GB on a 23.7 GB card), and a
  Generator with slots over several devices times the placement's plan and each device alone once (generateBatch() of min(slots, 32) rows,
  cached in the tuning file, Generator::stats()['placement_trial']). The 27B on both: B=1 37.2, B=8 230.4, B=32 547.6 tok/s, the 3090
  chosen each time (the 3090 alone: 37.4 / 230.5 / 551.2): a device added does not make the default slower. Forced into two stages (the
  remote device capped at 11 GB): 29.6 / 102.4 / 167.2 at B=1/8/32, the remote stage busy about 40% and its link most of its time;
  ggml-rpc's per-pass cost decides, not the scheduler (a Skein-native remote stage is its own round).
- Gemma 3 12B Q4_K_M's greedy contract (round 103 gates: BROKEN, prompt 0 token 34, gap 0.359) is the own Q4_K product's atomic sums, not a
  round-103 change: HEAD three times gave kept, kept, BROKEN (prompt 0 equal; equal; token 34), and the build before the round broke
  prompt 4 once; with q4k_mma_sums 'ordered' three runs were bit-identical and kept (643 equal positions). An earlier near-tie decided by
  the order of the sums leads to a later gap above the bound, as Qwen3-8B's did in round 102.
- Gemma 3 12B Q4_K_M prompt 4, token 30 (round 104: correct.sh's atomic run "would be BROKEN" at a gap of 2.08): the 2.08 is llama.cpp's margin
  there (106 over 107, its top logit 48.1), not a swing of Skein's. Teacher-forced along llama.cpp's tokens (runs/r104/logs/gemma-p4/), Skein's
  own margin at token 30 is 0.55 with ordered sums (bit-identical run to run), 1.12 with the dense product (q4k_mma off), 0.2 to 1.5 in five
  atomic runs (106 kept in all five; the gate's run went just below 0). The atomic runs' max |logit difference| from ordered, 0.18 to 0.56
  per position up to 29 and 1.8 to 2.9 at 30, is the dense product's (0.26 to 0.60; 2.6), another correct order of the same sums: the
  model amplifies rounding, the atomic path is not wrong. One Q4_K product, atomic against ordered: 1e-7 of its largest value (K 3840 and
  15360, 1 to 600 rows, three runs each; a lost or doubled K slice would be about 1/16). Open: Skein's logits there are 1.1 to 3.7 below
  llama.cpp's top (44.4 to 47.3 against 48.1) with every product; a degenerate stretch of the output (106 and 107 repeated).
- Pipelines on unified memory (round 103): the project's turns were per physical device, and ggml-metal and ggml-cpu are both "host": the
  two stages of a pipeline on a Mac took turns (72 rows a second against 147). Turns are per device in host memory now (project.cpp).
- Bugs found on the way (round 103), each with a test: a pipeline piece's row views of device tensors (generateBatch() of 16+ rows on a
  GPU fell back to the reference backend); a Generator without slots as a pipeline (placed for each shape now); an MoE's gathered expert
  weights counted as activations (Qwen3.8-35B-A3B "did not fit" 70 GB); a failed run that freed its caller's destinations (a pipeline
  call's error was a crash); an out-of-memory compile retried without end (2.5 days); test hooks pass_delay_us=-1 (runs fail) and -2
  (compiles out of memory).
- Plan option `mmq_from=<type>:<rows>[,...]` (ggml-cuda): a product of that weight type with that many activation rows or more, up to ggml's
  MMVQ limit of 8, runs as MMQ (the activation padded to 9 rows, the padding's rows dropped). On the 3090 for Q4_K, ggml alone crosses at 4
  rows (MMQ 101 us against MMVQ 117 at 4 rows and 198 at 8; `tools/kbench/ggml_mm.cpp`, `runs/r31/xover.out`). Through Skein's path (padding,
  the activation's round trip) it crosses at 6. llama.cpp #26079 tables only Ada, Blackwell and DGX Spark, so the pin was not bumped.
  CausalLM::autoTune() measures the crossover per type and the Generators pass it on: 27B decode at B=8 101.3 -> 123.8 tok/s, chat load at 8
  users 88.8 -> 106.6.
- A weight dequantised for Float32 products is made once per plan, not once per product that reads it (a plan of 9 products of the 27B's
  248320-row head asked for 45 GB).
- Design notes: docs/design/marlin-q4k.md (built in round 32, below) and docs/design/vulkan-coopmat-probe.md (not built: ggml-vulkan's Q8_0 matrix path is 5x slower at B=16 than at B=4; Q4_K at B=1 runs at 28 GB/s).


## Round 32: the plugin's own Q4_K product on ggml-cuda (marlin.cu)

- `marlin_q4k.cuh` / `marlin.cu`: a Q4_K weight repacked once into mma.cuh's tile<16,8,half2> A-fragment order (4.5 bits a weight, scales kept
  packed), unpacked in registers, the activation scaled per row and superblock by a power of two and staged as fp16, fp32 sums (fp16 sums of a
  chunk's 64 products first above 8 rows), K split a superblock a block with fp32 atomicAdd. Used for Q4_K products under numerics 'exact' at
  matmul precision 'medium', not deterministic, compute capability 7.5+, N a multiple of 128; plan option `q4k_mma=off` gives the dense path.
  |error| about 1e-4 of sum |w x|. On the 27B's shapes 63-67 µs from B=1 to 8, 74 at 16, 105 at 32 (the dense path: 405-490 µs; ggml's best
  Q4_K kernel through llama.cpp's numerics: 66-102 µs from 1 to 8, 109-119 at 16-32). Numbers, gate and the 27B: docs/design/marlin-q4k.md.
- ggml-cuda runs no custom ops: a plan with own nodes is computed in parts between them (graph views, each part its own CUDA graph) and the
  own nodes launched on the backend's stream between the parts.
- Weights the graph does not read are not uploaded: a dequantised (or repacked) weight's block-quantised original used to stay on the device too.
- Found, not fixed: ggml-vulkan's batched products (more than 8 rows) of a block-quantised weight stage the activation as Float16: rows beyond its
  range (1e5) or below its normals (1e-30) come out wrong (|error| / sum |w x| 0.2-0.26). As Metal's; tests/ggml/q4k_products.phpt leaves those
  rows out for vulkan and metal. (ggml 1.0 on the 3090: from 5 rows, the test's limit moved with it.)

## Round 34: numerics 'mixed'; the ONNX op models on ggml; weights folded once

- Numerics `mixed` (SK_NUMERICS_MIXED; what `auto` resolves to under prefer 'speed' on ggml-cuda and ggml-cpu): the graph keeps its Q8_1
  activation quantisations and the plugin may run a product with another kernel than llama.cpp's. On ggml-cuda a Q4_K product of `q4k_mma_rows`
  rows (plan option `<from>:<to>`, default 3:32; CausalLM::autoTune() measures it per device) is the plugin's own (marlin.cu) of the Q8_1
  activation's source; every other product is ggml's MMVQ/MMQ as under `llama.cpp`. A plan for 1 or 2 rows has no own nodes and is one graph
  (stats()' backend_info: nodes, own_nodes, parts), so ggml-cuda keeps its fused gate+up+GLU MMVQ there. `llama.cpp` stays llama.cpp's bit for bit.
- The plugin's product reads the Q4_K weight as ggml holds it (marlin_q4k.cuh ORIG): with the round-32 repacking, a 27B whose B=1/2 plans use
  MMVQ and B>=3 plans the plugin's product held its FFN weights twice and did not fit ("no memory for the weights" at B=4). A lane reads 8
  bytes of two rows' quants a chunk (both nibbles: two sub-blocks, so two scale decodes a row and chunk), the B fragment permuted to match.
  As first written it was 15-20% slower than the repacked kernel (79 against 69 us at B=1 on the 27B's gate weight); not the extra scale
  decodes (removing them changed nothing) but the order of the blocks: with the K slices of a row group launched together (grid x = K slice)
  the 144-byte blocks of a row are read by neighbouring blocks, and it is within 1-9% of the repacked kernel (69.5/71.4/73.3/81.0/113.4 us at
  B=1/4/8/16/32 against 68.9/69.3/72.3/78.1/104.2).
- The own nodes are moved as early as their operands allow (group_own_ops: a layer's q, k, v products and its gate and up products together),
  and a part of views alone is not given to ggml: Llama-3.2-1B at B=4, 97 -> 57 parts.
- Deterministic (the policy `deterministic`): the plugin's product stores each K slice's sums and adds them in slice order (q4k_mma_reduce)
  instead of atomicAdd; also under 'exact' it was not offered before (the dense weight instead). +9-12% a product at 1 row, +70-83% at 32.
- The 27B Q4_K_M on the 3090 (`runs/r34`), decode tok/s at B=1/2/4/8 35.2/60.4/83.6/124.6 -> 35.3/59.7/100.3/144.3, chat 1/2/4/8 users
  33.6/52.3/72.8/106.7 -> 33.4/52.2/90.5/127.8 (tables, autoTune entries and greedy agreement: docs/design/marlin-q4k.md, round 34).
- The 141 ONNX op models (tests/onnx): 138 run on ggml-cpu, ggml-cuda and ggml-vulkan and agree with the reference (3 are opaque). What it took:
  Int8/UInt8/Int16/UInt16 and Bool values held (held(): integers as Int32, Bool as Float32 0/1, converted where values cross into and out of
  ggml memory), floor_divide and remainder (corrected quotient), prod (a tree of products), flip and negative slice steps (get_rows of reversed
  or stepped indices), take() along any axis with negative indices (an out-of-bounds get_rows aborted ggml-cpu), topk of several rows, of the
  smallest and along any axis, products whose batch dimensions both broadcast, 5-D values whose two outermost dimensions are not told apart
  (held as 4: reshapes, concat along an inner axis, broadcasts). Test: ggml/onnx_ops.phpt.
- A weight made of captured tensors only (an FP8 weight times its per-channel or block scales: load()'s expression) was multiplied out on the
  device at every run (the FP8 bytes converted once to Float32, the scale product each step). Now made on the host once per plan (folded():
  casts to Float32, reshapes, take() of captured indices, + - * / with broadcasting, rounded as the reference rounds) and shared like a
  dequantised weight. An NVFP4 weight divided by its global scale stays NVFP4: the product, then the division. Test: ggml/folded_weights.phpt.

## Round 37: the 4-bit AWQ 27B on ggml-cuda (parity with the removed onnxruntime plugin)

- **Host weights streamed.** The weights a plan makes on the host (dequantised, widened, repacked) are written when they are uploaded, one at a
  time (`HostFill`), instead of all during translation: the host holds one at most. The AWQ 27B under exact numerics made its 399 products dense
  Float32 (about 100 GB) and the OOM killer took the process at 59 GB; now the plan fails at the device allocation ("no memory for the weights")
  having made nothing. tests/ggml/host_weights_streamed.phpt.
- **AWQ under 'mixed'.** skein-std's models put llama.cpp's Q8_1 activation before matmul_nbits under 'mixed' and 'auto'. The plugin then
  repacks the weight to Q4_1 exactly as libskein's loader converts AWQ (d = s, m = -z s rounded to Float16) and runs ggml's MMVQ (up to 8 rows,
  of the activation's source) or MMQ. Bit for bit the product with `Skein\load()`'s tensor (tests/ggml/awq_products.phpt). Q5_0 (exact
  weights, 5.5 bits) measured 33.2 / 53.3 tok/s (k = 0 / 3); Q4_1 (5 bits) 35.9 / 61.5.
- **Float16 weights on ggml-cuda.** ggml-cuda gives every product of a Float16 activation to cuBLAS, which at Float32 precision copies the whole
  weight to Float32 first (5 GB for the 27B's head): the activation is Float32 on CUDA (few rows then run on mmvf), and more than 16 rows of a
  large Float16 weight are computed in parts of 256 MB of the weight (joined with concat). Not under numerics 'llama.cpp': there the Float32
  activation changed Qwen3-30B-A3B's batched slots (runs/r34/mgates6.sh, B2 first difference at tokens 27 and 16, deterministic), so
  'llama.cpp' keeps the Float16 activation as before. ggml-cuda's Float16 products of one row and of two rows are not bit-identical
  either way (5 seeds), so no unit test pins it: the gate's A3B line is the regression check.
- Per decode step of the 27B (k = 0, nsys): MMVQ 19.5 ms of 29.5 (Q5_0), the head (mmvf, Float16) 3.2 ms, the Float16 rounding copies
  (cpy_scalar_contiguous, about 1,600 a step) 2 ms. The rest of the gap to onnxruntime's 40.8 tok/s is the weight bytes (Q4_1: 5 bits against
  MatMulNBits' 4.625) and those copies.

## Round 42: memory that is bounded and measured

What a plan needs is measured when it is compiled, before anything is allocated: ggml's allocator lays the graph out without memory
(`ggml_gallocr_reserve_n_size`), and `plan_memory` reports that plus the plan's own tensors. `plan_memory_shared` reports the part every plan of
the device uses in turn (the one graph buffer per device). A plan that does not fit fails with `SK_E_OUT_OF_MEMORY` and what it needs, and
placement plans again with that much kept free. Nothing is learned from the process's memory on the card any more (`memory_in_use` is gone
from the plugin ABI, version 4).

Training graphs, Qwen3.5 0.8B with AdamW, 32 tokens (one 24 GB card, the CPU as a store):

| | graph buffer | the step |
|---|---|---|
| round 41 | aborted the process (ggml-alloc: "out of free blocks") | none |
| measure only, the stage split in two by placement | | 46 s, 4 stages, the CPU holding 28 GB |
| + nodes in program order, inputs without memory of their own | 7.3 GB on the card | about 9 s, 2 stages, 19.5 GB on the card (NVML: 21.1 GB for the process) |

What was wrong:
- The weights and inputs of a plan were laid out by the allocator as values of the graph (3554 leaves without memory yet), and ggml_fill()'s
  shape templates made 900 more leaves. Each freed in its own place, they left more holes than ggml's allocator tracks (256 per buffer) and it
  aborted the process. Now they are marked as having memory while the graph is measured, and a constant is an arange scaled in place. Where the
  allocator still gives up, the abort is caught (ggml's abort callback, a longjmp out of the measuring) and placement splits the stage.
- ggml orders a graph depth first from each result: a training step's first result (a weight of the first layer, updated) pulled in the whole
  backward pass, and every other gradient stayed alive until its update came. The graph now keeps the order the program makes its nodes in,
  where that measures smaller (each gradient is used by its update right away): 25 % less graph memory for the 135M and 0.5B models.
- Every input below 16 MB had a copy of its own made at compile time, used or not (a training step's weights from the step before are on the
  device already). Now an input has memory of its own only when a run uploads it, and ggml-cpu reads a host input where it is.

## Round 43: checkpointing that saves memory, random numbers

- Activation checkpointing saved nothing on ggml: the backward pass computed each layer again where the program's order put it, and that order
  (depth first from the results) computed every layer's values early and kept them until their weight gradients came at the end. Each step now
  says its place in the order the program was written (sk_step.made: the order its expressions were made in; plugin ABI 5): there the backward
  pass computes a layer again, its weight gradients, and the layer's input gradient one layer after another. The plugin measures four orders
  (ggml's; the written one; the program's steps as they are, round 42's; each node just before its first reader) and keeps the smallest.
  Another order can change which neighbouring kernels a backend fuses: ggml-vulkan's AdamW gradients in grad.phpt went from 5e-3 to 5.8e-3
  off; that test's GPU tolerance is now the 1e-2 README-PHP.md gives.
  SmolLM2-135M, 4096 tokens, on ggml-cuda: 10.3 GB without checkpointing, 7.5 GB with it (the graph's values 7.2 and 4.4 GB). At 1024 tokens
  the largest part is the optimizer's update of every weight, which checkpointing does not touch: 5.0 GB either way.
- The planner's estimate of a decomposed scan was its largest value; it is now what its iterations hold at once in the written order, and the
  margin. The costs of every decomposition of more than one operand had been zero (the operands of the decomposition were all named '#', and two
  inputs of one name are an error): fixed. A result of a step of several (an optimizer's update) was not counted as the program's result.
- philox (random numbers: dropout, a VAE's noise) had no ggml form: ggml has no 32-bit unsigned integers. The plugin claims philox where its bits
  are only read as random_uniform() reads them (shifted, then a float), and computes those floats itself on the host where the graph reaches them
  (an own operation, as the q4_K kernel is): the same numbers as every other backend. The seed and the offset are held as Int32 there (below 2^31).

## Diffusion and vision kernels on ggml-cuda (vision.cu)

The plugin's own operations for convolutional models, each a custom node the plugin runs on ggml-cuda's stream between the graph's parts (as
marlin.cu and attn_decode.cu are). Activations are Float32 in the graph; a kernel rounds what it multiplies to 16 bits and sums in Float32.
Elsewhere (ggml-cpu, ggml-vulkan, Metal) the same named operations run as ggml's operations: conv2d as ggml_im2col (Float32) and a product at
the step's precision, group_norm and layer_norm as their sums. All written from the definitions; no other project's kernels were read.

- **conv2d** (the named operation, core/src/ops.cpp; groups = 1 here, groups > 1 runs as the decomposition). The weight must be a constant:
  Float16 at matmul precision up to 'high', BFloat16 up to 'medium', Float32 at 'medium' or lower rounded to BFloat16 once when the plan is
  made. Otherwise ggml's im2col and a Float32 product (exact in parts at 'high' and 'highest', as matmul). Two kernels:
  - *staged* (`conv2d_kernel=gemm`): the columns of a band of output rows staged in the weight's 16-bit dtype (at most 128 MiB at a time,
    so a 1024 x 1024 convolution does not need its 9x copy), then cuBLAS's GEMM with 16-bit operands and a Float32 result, the bias added
    by the GEMM's beta. The columns are laid out so that neither operand is transposed.
  - *implicit* (`conv2d_kernel=implicit`): no columns. A block computes 64 output channels at 16 x 16 output positions (8 x 8 for small
    outputs and for strides whose patch does not fit), 16 input channels at a time: the patch of the input those positions read is staged
    once in shared memory (each input value converted once per block, not once per tap), the weights come from a copy repacked when the plan
    is made ([O][C / 16][tap][16]), and each tap is one m16n8k16 product per 16 x 8 results. Kernels up to 9 taps.
  Which one runs is a rule of the shape, not of the device: the implicit kernel for kernels larger than 1 x 1 with at least 1024 output
  positions a sample and no more output channels than positions. A 1 x 1 convolution is a product already; with few positions or a weight
  matrix larger than the columns' the staged product's matrices are large, cuBLAS has the better of it and the columns are a small part of
  the work. The options force either.
- **group_norm**, and `silu(group_norm(x))` as one kernel when nothing else reads the norm: three passes (sums, centred sums of squares,
  apply), Float32 within a thread and double across; the same partial order every run.
- **layer_norm**: a warp per row; rows of up to 1280 values are read once and kept in registers.
- **Nearest upsampling** by an integer (`reshape(broadcast_to(reshape(x)))` read by nothing else): one gather, bit-identical.
- **Attention of many queries** (no mask, not causal, 64 queries or more, head dimensions 40, 64, 80, 96, 128): keys and values staged in
  shared memory 32 at a time in Float16, the scores an m16n8k16 product, the softmax online (running maximum and sum per query, in base 2),
  the weights the A operand of the product with the values; 64 queries a block. Under `fused_kernels` and not at 'highest', as ggml's
  flash attention it replaces there. Operands that are a model's permute of [B, rows, heads, D] to heads first, and a result read only by
  the permute back, are read and written where they are: the four copies around each attention are gone (560 of them in SDXL's UNet).
- **A Float16 weight's product of 128 rows or more** (a transformer block's linears over an image's tokens): the rows staged in Float16,
  cuBLAS's GEMM with a Float32 result written where it belongs. **GEGLU of such a product**, `f[..., :D] * gelu(f[..., D:])` with
  `f = x @ W^T + b` read by nothing else: the product goes to scratch memory and one pass makes the result, so the 2 D values a row never
  enter the graph's memory (SDXL's 64 x 64 blocks: 2.4 ms to 1.4 ms).

Options (a Project's backend options): `conv2d_kernel=off|gemm|implicit`, `group_norm_kernel=off` (group_norm and layer_norm),
`upsample_kernel=off`, `attention_kernel=off`, `linear_kernel=off` (the products and GEGLU): ggml's operations instead;
`attention_grad_kernel=off`: attention_grad as its decomposition (below).

**attention_grad, fused** (widen round 7, vision.cu): FlashAttention-2's backward (the paper's algorithm) on the tensor cores, head
dimensions 32 to 128 (q, k and v alike), causal or no mask; a mask operand or a softcap is declined to the decomposition. Four kernels:
a power of two c per sample and key head that brings the largest |dy| to (1/2, 1] (the gradients are linear in dy: a loss's dy keeps
Float16's precision), the row statistics (lse and Dr = rowsum(dy o) computed as sum P dP, the forward's output not being an operand),
dk and dv per block of 64 keys over the query heads of its key head (summed in registers, no atomics), and dq per block of 64 queries
(its own pass, not atomic sums: the same bits on every run). The decomposition (scores, softmax, SOFT_MAX_BACK, four products) stays
its reference and what other devices run. Test: tests/ggml/attention_grad_fused.phpt.

Tests: tests/ggml/conv2d.phpt, group_norm.phpt, upsample.phpt, attention_many.phpt, attention_grad_fused.phpt, linear_many.phpt, geglu.phpt (against the reference within each contract; the cases in
tests/vision.inc). Benchmarks: tools/benchmarks/diffusion (ops.php / ops.py per operation at Stable Diffusion's shapes; sd.php / sd.py a
UNet step and the VAE decoder; unet_check.php against diffusers' outputs).

**Float16 sums (option `f16_sums=on`, off by default).** The Float16 products of many rows and GEGLU summed in Float16 (cuBLAS's COMPUTE_16F,
what PyTorch's fp16 does) for rows of at most 8192 products; the Float16 result goes to scratch memory and is converted (GEGLU reads it
there). A looser contract, for callers that ask for speed over the default's accuracy: each of a row's K additions rounds to Float16, so
the error is within (2^-10 + K 2^-11) sum |x w| at worst and far less in practice, and a partial sum past 65504 is INF (nothing checks for
it: the option is for models whose activations stay in Float16's range, as PyTorch's fp16 assumes). Measured (development runs, the same
session as the default's): SDXL's UNet at 1024 x 1024 305 ms to 257 ms (diffusers fp16: 244), SD 1.5's 51.6 to 48.2 (51.3), GEGLU
[2, 4096, 640 -> 2560] 1.27 to 0.84 ms (PyTorch 1.09). Against diffusers in Float32: SD 1.5's UNet output largest difference 0.0036 and mean
0.00023 (Float32 sums: 0.0015 and 0.00018), SDXL's 0.0021 and 0.00022 (0.0020 and 0.00016); the VAE decoders unchanged (no such products).
A whole SD 1.5 sampling run of 20 steps at 512 x 512 (`tools/benchmarks/diffusion/sample.php`): the image is 65.2 dB PSNR from the Float32
sums' image (largest difference 0.05 of a -1 .. 1 range, mean 0.0007). The convolutions keep Float32 sums: cuBLAS's Float16 sums would
help only the staged kernel, which the implicit one beats where it matters. libskein has no priority above 'speed' yet that this could be
the meaning of; until it has, the option is the switch (`new Project(backend: 'ggml', options: ['device' => ..., 'f16_sums' => 'on'])`).

Measured and not kept: attention blocks of 128 queries (8 warps; 1.82 ms against 1.68 ms for 2 x 10 heads of 4096 x 4096); layer_norm as a block
of 4 warps per row (0.23 ms against 0.14 ms for [2, 4096, 640]). cuBLAS's GEMM of 16-bit operands on this card: 56 to 75 TFLOP/s with a
Float32 or a Float16 result at COMPUTE_32F, 96 to 121 with Float16 sums (COMPUTE_16F: what PyTorch's fp16 uses; not ours, the sums stay
Float32): the product itself is not what separates a Float16 product here from PyTorch's, the Float32 activations around it are.

## Archs round 3: experts grouped by expert, attention soft-capping, Q4_0 files

- The mixture of experts' products (`RoutedExperts`: Take of the chosen experts' rows from the stacked tensors, then MatMul) were `ggml_mul_mat_id`
  with the ids as one row of T * k (n_tokens = 1, n_used = T * k): a mat-vec per token and expert, every chosen expert's weights read again for
  every token (Granite-MoE 1B prefill 2130 tok/s against llama.cpp's 21526; Qwen3.8-35B-A3B pp512 803 against 3435). The ids of a mixture are a
  reshape of the router's top-k indices [.., T, k]: the plugin now takes the last axis of that tensor as n_used and the rest as n_tokens
  (ids [k, T], the activation [K, k, T]), the product llama.cpp builds, which ggml-cuda and ggml-vulkan run per expert over the tokens that chose it
  (MMQ by expert: each expert's weights read once for a prefill chunk). Granite-MoE 1B pp512 15113, Qwen3.8-35B-A3B pp512 2552 (llama.cpp 3435; the
  last 0.74x is not the products, not looked at); decode B=8 of the 35B 458 -> 523 (llama.cpp 450); B=1 unchanged. Numerics (round 4): given the original activation, ggml-cuda's MMQ for Q4_K/Q5_K (more than 8 tokens in the group) sums the minimums with the float sum of
  that activation: 0.8-1.1% of the largest value off the definition (the product of the dequantised Q8_1 activation; the per-token MMVQ product is that to 1e-7),
  measured on Granite 3B's layer-0 and layer-5 experts (runs/archs/expt2.php). Given the dequantised Q8_1 values (as a dense product of many rows is) it is 0.1%.
  The grouped branch hands the dequantised values for Q4_K/Q5_K above 8 tokens: Granite 3B's contract is kept (404 equal positions, no arbiter), the top-logit
  distance to llama.cpp over its 8 prompts is the same for both paths (0.22 per-token, 0.24 grouped with the source). On by default; SKEIN_GGML_NO_EXPERT_GROUP=1
  gives the per-token products. Test: tests/ggml/experts_grouped.phpt.
  ggml-cpu: the same products (Q4_0/Q5_0/Q8_0 experts) for the CPU too: Mixtral 8x7B Q4_0 on ggml-cpu fits (the per-token gather made 90 GB of rows).
- `attention` and `attention_kv` have a `softcap` attribute (0: none): scores = cap * tanh(scores / cap) before the mask (Gemma 2: 50). ggml's
  flash attention takes it as `logit_softcap`; ggml-cuda has it for head dimensions 128, 256 and 512 only (the other instances are not compiled:
  "no device code compatible"), so the plugin declines the operation for other head dimensions and the decomposition runs. The PJRT plugin and the
  ONNX writer decline a softcap too (cuDNN's fused attention and GroupQueryAttention's definitions as the plugin's claim: the decomposition).
- A Q4_0 or Q5_0 weight (Ollama's default files of Gemma 2 and Mixtral; Q4_1 keeps its path: the AWQ products are bit for bit those of a Q4_1 file) was a dense Float32 weight under numerics 'auto': the model's `act()`
  kept the activation unquantised for these formats and the plugin dequantised the weight once (Gemma 2 2B: 7.7 GB of weights, 91 tok/s). Now
  the activation is quantised to Q8_1 (as the other block formats) and handed to ggml as its source, for any number of rows (the offset of these
  formats is folded with the float sum of the original activation, which ggml-cuda's Q8_1 holds: the dequantised values' sum is not it): the
  weights stay blocks, llama.cpp's product. Gemma 2 2B decode 91 -> 280 (B=1) and 589 -> 1132 (B=8) tok/s, pp512 6360 -> 11421 (llama.cpp 270,
  1186, 10123).

## Archs round 5: head dimension 512 attention_kv

ggml-cuda's flash attention takes a head dimension of 512 only over key lengths that are multiples of 256 (llama.cpp pads its cache). The slot form of attention_kv is now claimed for such heads when the cache has MAX a multiple of 256; Gemma4's stateSpec rounds the cache length up to 256 (the mask hides the padding). Other forms keep the decomposition. Gemma 4 E2B on the 3090: decode 153 -> 197 tok/s at B=1, 725 -> 1125 at B=8; prefill 512 5232 -> 4960.

### Archs round 5: LFM3 and ggml-cuda's ssm_conv kernel sizes

ggml-cuda's ssm_conv takes kernel sizes 3, 4, 5, 9 and 15 only (it asserts on the others while supports_op says yes; LFM3's short convolution has 7 taps). causal_conv1d on CUDA now makes a kernel of fewer taps one of those sizes with zero taps in front of the taps and of the window (the same sums, in the same order); the slot-pool kernel (gdn_slots.cu) also takes 6, 7 and 8. Tests: tests/ggml/conv_kernel_sizes.phpt, conv_slots.phpt (K 7).
LFM3 1.7B Q4_K_M on the 3090: decode B=1 382 tok/s (llama.cpp 378), B=8 1506 (llama.cpp 2387, not investigated), prefill 512 10377 (llama.cpp 12993). The model is noise-sensitive: llama.cpp's own CPU and GPU runs differ at every one of the eight prompts; against its GPU run Skein has 3 broken positions (the CPU arbiter keeps 1, 2 stay), against its CPU run 1 (gap 0.26); Skein's free-run tokens equal llama.cpp's CPU run on prompt 5.

## Archs round 6: ggml asserts while translating are refusals (skein-node)

A program arrives at a skein-node from a client, so a shape ggml asserts on must not abort the node. While translate() runs, ggml's abort
callback throws `GgmlRefused` (gated by a thread_local, so an assert on any other thread aborts as before); translate() catches it and answers
"unsupported" with the step, operation, dims and operand dims, and the node logs it as an ERROR. The plan's contexts are the plan's own (no
backend buffers exist before compile), so a refused translation leaves nothing behind but a freed Plan.

- It relies on unwind tables in libggml (the GCC and Clang defaults on x86-64 and aarch64; a build without them terminates as before), and on
  no ggml lock being held at the assert (true for the graph builders, not for ggml_init).
- The primary defence is the fix itself. An assert caught here is a bug to report and fix, not a normal path. The one found this way:
  translate's dequantised-weight memo was keyed by the weight's host bytes, null when a node checks a program without them, so every
  block-quantised product took the first one's weight (Nemotron-H 30B prefill; node_quantised_products.phpt). Keys made from pointers must have
  a step-based form when there are no bytes.
- Tests: node_refuses_bad_shapes.phpt (the hook SKEIN_GGML_TEST_REFUSE; a good program runs on the same node afterwards).

## Archs round 7: attention sinks (gpt-oss)

attention_kv (and attention, with a mask) take a sink logit per query head as the last operand (attribute `sinks` on attention_kv). The plugin maps them to
`ggml_flash_attn_ext_add_sinks` in the slot-pool and the single-sequence forms; plain `attention` with sinks is declined (decomposition).

Known gap: the plugin's own decode attention (attn_decode.cu, slot pools, T <= 16) has no sinks, so it is bypassed when sinks are present and gpt-oss decode
runs ggml's flash attention path (the gather per row for B > 1). A kernel with sinks is the follow-up if measurement shows the gap to llama.cpp matters.

## Known differences from the reference: clamp and NaN (archs round 7)

The reference's clamp propagates NaN (as torch.clamp does). The plugin claims `clamp` as ggml's CLAMP (fminf(fmaxf(x, min), max) on ggml-cuda, MAX(MIN(x, max), min) on ggml-cpu): a NaN becomes a limit there (min on CUDA). The operation's numerics note says so. Infinities and finite values agree exactly (tests/ggml/clamp_kernel.phpt).

Remaining gpt-oss gap (20b on the 3090: decode B=1 164 vs llama.cpp 200, B=8 474 vs 634, prefill 4355 vs 5796): topk's NaN guard (about six small nodes per layer: the router's logits are not provable NaN-free, so moe_router() does not take gpt-oss's topk-then-softmax form), and the experts' bias gathers, adds and broadcast as separate nodes.
