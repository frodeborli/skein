# IREE backend: performance findings (round 7, parked)

Measured on the RTX 3090 host (2 x E5-2697v3), SmolLM2-135M fp16, greedy, `bindings/php/examples/llm/generate.php`, libskein with the plugins
of this repository. Tokens were identical to transformers on every target.

| target | tok/s | notes |
|---|---|---|
| onnxruntime cuda | 123-134 | not the CUDA graph / in-place KV path |
| onnxruntime cpu | 32-33 | |
| iree cuda | 25-29 | KV cache in host memory (the example's default) |
| iree cuda, `--device=iree-cuda:0` | 30.6 (18 under nsys) | KV cache in device memory |
| iree cuda, static shapes (`SKEIN_IREE_STATIC_SHAPES=1`, checks off) | 31.4 | the module call still 24 ms |
| iree vulkan | 4.6-5.1 | |
| iree cpu | 5.5-7.2 | |

One iree-cuda decode step (nsys):

* 698 dispatches, 3.3 ms of kernel time, but the step spans 12-19 ms on the GPU and 27-34 ms in all: the kernels are 10-18% of the time.
* With the KV cache in host memory, every step uploads and reads back the whole cache: 27 host-to-device and 58 device-to-host copies, 637 KB
  each way. With `--device=iree-cuda:0` (new in generate.php: the cache in iree device memory) the host copies go, 81 device-to-device copies
  of 728 KB remain (the results are copied into the destination tensors: `copy_view_into()`, there is no in-place output yet).
* 33 small device-to-host reads per step remain: `tensor.extract` of scalars computed on the device, for shape arithmetic and for the run-time
  checks (bounds of take, update_slice, slice), each a synchronisation.
* The plugin's own costs are small (arguments 0.3 ms, results 2.5-6.9 ms of copies); `iree_runtime_call_invoke` takes 21-30 ms per step.

Dynamic shapes: the module of the ONNX graph is fully dynamic (28,038 tensor types with `?`, 4,334 `dynamic_*` operations, 120
`tensor.extract`), because the program's symbolic dimensions (sequence and cache lengths) and the ONNX shape arithmetic (Shape, Gather,
Concat, Reshape) reach the backend unresolved.

What was built: libskein specialises a program to the input shapes of a run for a backend with `SK_BACKEND_STATIC_SHAPES` (core/src/specialize.cpp:
dimensions from the inputs, shape values computed at compile time, reshape/broadcast_to/full/arange/slice operands that were shape values
become constants; one plan per input shape signature). With it the SmolLM2 module goes from 99,300 to 12,704 lines and from 28,038 to 120
dynamic types; `--fixed` (implied for iree) keeps the shapes of every decode step the same. The output is correct (reference backend with
`SKEIN_SPECIALIZE_ALL=1`, iree with the checks off), but:

1. with the checks on, the static module raises a false "take(): an index is out of bounds": the check emission (hlo.c, scalars through
   `tensor.extract`) is wrong for some step of the static program; not found yet;
2. the 120 `tensor.extract` remain (scalar arguments, index arithmetic through compare/select that the value tracking does not evaluate,
   the checks), and the call time did not drop: 24 ms. The next things to look at: where `iree_runtime_call_invoke` spends its time (a CPU
   profile: perf needs perf_event_paranoid <= 2 here; an LD_PRELOAD sampler was started in /home-lvm/frode/skein/runs/r5/sampler), checks
   computed on the device (one Bool vector read once), command buffer reuse (`--iree-hal-memoization`, `--iree-hal-indirect-command-buffers`),
   results written in place (`iree.abi.output` storage) instead of copied.

Other leads not yet tried: `--iree-llvmcpu-enable-ukernels` and data tiling on the CPU; the Vulkan target settings.

topk (round 8): a sort of a whole vocabulary runs in one workgroup on a GPU (shared memory: 49,152 Float32 keys need 196,608 bytes, the 3090
has 166,912) and serially (a 16,384-long chunk took seconds). hlo.c now lowers topk with k <= 16 on a static axis longer than 256 to k
variadic reductions (key, position) in levels over chunks of 256, removing each winner before the next; larger k sorts in rounds of chunks no
longer than the target allows (`hlo_opts.sort_chunk`: CUDA 16,384, Vulkan and HIP 4,096, CPU 2,048: its stack limit is 32 KB) and as short as 4k. The comparison carries the
original positions, so values, indices, ties (the lower index wins) and NaN (the greatest) are those of one sort. 2 x 248,320, a call
including the upload: k = 1 4.7 ms cuda, 3.3 ms vulkan, 1.1 ms cpu; k = 8 5.1, 4.4, 7.8 ms (the single reduction before the levels: 8.7 ms of
kernel time on cuda). tests/iree/topk_vocab.phpt checks the full vocabulary on every target. A topk over a dynamic axis is still one sort.

# Round 8: the runtime for many graphs (measured on the RTX 3090 host)

SmolLM2-135M fp16, `examples/llm/generate.php`, prompt 1, 50 tokens, steady tok/s; tokens identical to transformers on every target (one fp16
near-tie on prompt 2 with split-K, which greedy_agrees accepts). `--device=<target>`: the KV cache in that device's memory.

| target | start of round 8 | end of round 8 | what moved it |
|---|---|---|---|
| iree-cuda, cache on the device | 39.5 | 89 | caching allocator 54; static shapes + no copy of results already in place 71-76; split-K 80; plan signature cache 89 |
| iree-cuda, checks on, static shapes | failed (false take() check) | 89 (the default) | one flag per check |
| iree-vulkan, cache on the device | 4.7 | 9.6-13 | static shapes, split-K |
| iree-cpu | 5.5-8.5 | 20-29.5 | static shapes (the default) |
| onnxruntime cuda (cache on the device, no CUDA graph / CUDA graph) | 159 / 540 | same | - |
| onnxruntime cpu | 24-36 | same | - |

Gap iree-cuda vs onnxruntime-cuda without its CUDA graph: 1.8x (159 / 89). With static shapes a decode step is 1,096 dispatches and
4.1 ms of kernels on the GPU, but 11 ms on the host: IREE's CUDA HAL in stream mode costs 8-10 us of host time per dispatch (the VM, the
command buffer, cuLaunchKernel), so the step is bound by the dispatch count, not by the GPU. IREE's own remedies do not apply here: graph
command buffers re-record every call (25-30 tok/s) and stop at "exceeded max concurrent node limit" for these modules; memoization and
indirect command buffers change nothing (75-79). What remains on our side is fewer dispatches (the 270 reductions of split-K and softmax,
180 copies for concatenations and cache updates); a concatenation rewritten as selects over padded operands was slower (73).

Per run (one elementwise dispatch, computeInto into a device tensor): cpu 49 us, cuda 54 us, vulkan 600 us (compute() with a new result:
1.3 ms). On Vulkan the IREE call itself takes 1.2 ms (submit and wait): the limit there is IREE's Vulkan HAL, not the plugin.

Qwen3.5-0.8B (skein-std Generator, plain greedy): iree-cuda 15.6 tok/s with the tokens of onnxruntime (285 tok/s); before this round it
generated token 0 (wrong argmax, see below); iree-cpu correct; iree-vulkan: the logits are NaN (the first token is 248320, then take() fails):
open. The gap to onnxruntime is the composites (gated delta rule, conv, norms, attention) running as their decompositions: thousands of
dispatches per step.

## Correctness fixed this round (all pre-existing, found by tools/hardware-test.php and the new tests)

* IREE writes an imported buffer in place when it is the base of an update (dynamic_update_slice, scatter, a sort): the caller's input
  (or the device copy of a captured tensor) changed. Such arguments get a copy unless the input is also the destination of the result.
* The maximum of signed integers is padded with 0 on GPUs (max of negative values = 0; min(), written -max(-x), wrong: every argmax).
  Reduced as unsigned with the sign bit flipped. 64-bit reductions do not compile for CUDA ("failed to distribute"): a tree of elementwise
  operations. Integer reductions read a materialised operand; a comparison with a reduction's result passes a barrier (Vulkan).
* topk: the positions sorted in place were hoisted into a module constant that CUDA did not fill again (a wrong order on the next run).
* Static shapes: and-ing several check flags in one module was miscompiled (a false "take(): an index is out of bounds").
* AOT: PTX 7.1+ for sm_86 and later; AMD before CDNA (gfx906) gets the generic Vulkan target (the named one crashed the compiler); HIP
  takes --iree-rocm-target and needs the ROCm bitcode; this IREE has no HIP target for gfx906 (MI50/MI60 run through Vulkan, RADV).

## KV cache and residency

With static shapes the cache update is `dynamic_update_slice` of the input; IREE updates the imported buffer in place, the result is the
destination's memory, and the copy into it is skipped (same allocated buffer and offset): no host round trip, no copy of the cache per step.
The update offsets are host scalars (one read of the position per step: IREE reads the offset of a dynamic_update_slice to the host in any
case; a scatter with device indices is not accepted by IREE's scatter for a non-leading axis). Results with a static shape whose destination
is on the device are written there (iree.abi.output); inputs that are destinations are passed with iree.abi.consume.

## Placement across onnxruntime and IREE on one card

A placed plan expands every composite as soon as one target does not name it, so an onnxruntime stage next to an IREE stage runs primitives
instead of its fused operators: SmolLM2 split onnxruntime-cuda + iree-cuda 27.6 tok/s against 139 for onnxruntime alone (3,650 kernels a
step instead of 600). The hand-over itself is 2.2 KB, 0.03 ms. Keeping the composites whole for the targets that name them makes the
planner put every layer on onnxruntime (149 tok/s, no split); a real split needs the decomposition per stage (a composite decomposed only in
the stage of a backend that does not name it): open.

Round 10: done (each stage keeps what its backend claims). SmolLM2, the same caps (onnxruntime-cuda 690M, iree-cuda 700M, `--fixed`, the learned
memory reset): 3 stages (the embedding on the host, about 55 % of the layers on onnxruntime, the rest and the head on IREE), 44-48 tok/s against
27.6; the stages measured after the first run: onnxruntime 6.2-7.3 ms, IREE 8.8-9.1 ms a step, the hand-over 3 tensors, 4.5 KB, 0.05 ms. Placed
on onnxruntime alone: 133-166 tok/s. What is left is IREE's own time per dispatch (section above), not the decompositions. Two placement fixes on
the way: the planner propagates the sizes through named operations and ONNX nodes with a decomposition (their declared outputs had unknown
dimensions: the lm_head was estimated at 428 MB, so the plan did not fit), and the memory a backend keeps for itself is learned per physical card
(the stages of the other backend on the same card were counted as the first one's own memory).

## 4-bit weights (round 9)

UInt4 and Int4 are element types of the plugin (byte lengths from bits; ui4/i4 in the StableHLO). Vulkan cannot load i4 ("failed to
legalize vector.bitcast to i4"): there the plugin passes the bytes as ui8 [.., n/2] and unpacks them in the module (and, shift, concatenate;
SKEIN_IREE_UNPACK4=1/0 overrides, default on for Vulkan only: on CUDA the unpacked form is 6x slower).

matmul_nbits of one row: IREE does not fuse a dequantisation into dot_general (nor into transpose + vecmat); the f16 weight is materialised
every step. Written as elementwise dequant * broadcast(x) and a reduce over the blocks (skein-std's decomposition for one row) it is one
`matvec_like` dispatch with no intermediate buffer. Measured at the 27B shapes (group 32, zero points), weight GB/s:

| form                                   | iree-cuda      | iree-vulkan |
|----------------------------------------|----------------|-------------|
| dequant + dot (before)                 | 27-45          | ~1          |
| fused multiply + reduce                | 72-111 (k/v 43)| ~1          |
| fp16 W[N,K]·x, no quantisation         | ~770 (kernel)  | ~146 (kernel), 20-146 by shape |
| our CUDA int4 kernel / ORT MatMulNBits | 860 / 740-810  |             |

So IREE's int4 GEMV is ~12 % of the 3090's bandwidth on CUDA and ~0.1 % on Vulkan; fp16 GEMV is fine on CUDA, poor on Vulkan.

Dispatches per decode step, Qwen3.5-0.8B on iree-cuda (nsys, 6 steps): split-K on 1,081 dispatches, 11.8 ms kernels, 14.6 ms GPU span,
11.1 tok/s (90 ms a token: the per-dispatch host cost, not the kernels); split-K off 840 dispatches, 29.6 ms kernels, 7.9 tok/s.

## The 27B on iree-cuda

The UInt4 weights load (section above), but at ~100 GB/s for the int4 products a step reads 14 GB at about 11 % of the card's bandwidth:
not a backend for the 27B's matrix products.

## Round 10: named operations

IREE claims no named operation: libskein hands it the decompositions (per stage of a placement, too). tests/iree/named_ops.phpt compiles every named
operation's decomposition on every target against the reference backend: all within the contracts on iree-cpu, iree-cuda and iree-vulkan, except
`attention_kv` in Float16 for one token on iree-cuda, whose output has non-finite values (Float32, and Float16 on Vulkan and the CPU, are right). A
known defect of IREE's CUDA code (the test lists it), not looked into further: IREE is kept as it is for the CPU and Float16 (round 10).

