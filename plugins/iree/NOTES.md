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

topk (round 8): a sort of a whole vocabulary runs in one workgroup on a GPU (shared memory: 49,152 Float32 keys need 196,608 bytes, the 3090
has 166,912) and serially (a 16,384-long chunk took seconds). hlo.c now lowers topk with k <= 16 on a static axis longer than 256 to k
variadic reductions (key, position) in levels over chunks of 256, removing each winner before the next; larger k sorts in rounds of chunks no
longer than the target allows (`hlo_opts.sort_chunk`: CUDA 16,384, Vulkan and HIP 4,096, CPU 2,048: its stack limit is 32 KB) and as short as 4k. The comparison carries the
original positions, so values, indices, ties (the lower index wins) and NaN (the greatest) are those of one sort. 2 x 248,320, a call
including the upload: k = 1 4.7 ms cuda, 3.3 ms vulkan, 1.1 ms cpu; k = 8 5.1, 4.4, 7.8 ms (the single reduction before the levels: 8.7 ms of
kernel time on cuda). tests/iree/topk_vocab.phpt checks the full vocabulary on every target. A topk over a dynamic axis is still one sort.
