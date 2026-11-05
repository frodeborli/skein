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
   profile: perf needs perf_event_paranoid <= 2 here; an LD_PRELOAD sampler was started in /home-lvm/frode/skein-r5/sampler), checks
   computed on the device (one Bool vector read once), command buffer reuse (`--iree-hal-memoization`, `--iree-hal-indirect-command-buffers`),
   results written in place (`iree.abi.output` storage) instead of copied.

Other leads not yet tried: `--iree-llvmcpu-enable-ukernels` and data tiling on the CPU; the Vulkan target settings.

topk on the CUDA target: `topk(.., 1)` over a vocabulary of 49,152 lowers to one sort dispatch that needs 196,608 bytes of shared memory (the
3090 has 166,912), so the compile fails. A chunked lowering (top-k per chunk, then over the chunk winners) is the fix; until then
examples/llm/generate.php picks the next token with reductions (max, where) on iree.
