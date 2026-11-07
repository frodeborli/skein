# ggml backend: notes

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

## The split (round 10, step 4): onnxruntime-cuda + ggml-vulkan on the one RTX 3090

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

What the split needed in libskein (round 10): physical ids that match across plugins (ggml reports the NVML UUID, as onnxruntime and IREE do), the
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

The same split (onnxruntime-cuda + ggml-vulkan on the RTX 3090, greedy), the planner's own profile from `bin/skein-profile` (which now measures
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

onnxruntime runs none of these files (it has no kernels for GGUF's block types: feature ledger row 48). The tokenizers give llama.cpp's ids
on 72 texts. ggml-vulkan reaches 35-65 % of llama.cpp's CUDA build (52-80 % of its Vulkan one): the per-node cost of the graphs as translated
(more nodes than llama.cpp's hand-written graphs: casts for each operation's rounding). ggml-cuda dequantises block-quantised weights to
Float16 once (its own products quantise the activation) and is CPU-bound at about 12 us a node, cause not found (ledger row 50).
