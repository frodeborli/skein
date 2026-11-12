# Vulkan cooperative-matrix layout probe (design, round 31)

Status: **not built**. This round wrote the design and measured where ggml-vulkan's quantised products fall short on the 3090. The probe lives
in `tools/kbench/` when it is built.

## What the numbers say (ggml-vulkan at the pin, RTX 3090, `tools/kbench/ggml_mm.cpp`, µs per product)

| weight | B=1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Q8_0 5120 -> 10240 | 92.4 | 95.9 | 97.9 | 134.8 | 511.2 | 512.1 |
| Q4_K 5120 -> 17408 | 1786 | 1792 | 854 | 870 | 993 | 1020 |
| (ggml-cuda Q4_K, same shape) | 66 | 70 | 101 (MMQ) | 101 (MMQ) | 110 | 119 |

- Q8_0 up to B=4 runs at 570–600 GB/s, which is fine. From B=16, the matrix-matrix path (coopmat) takes 5.2x longer than B=4: it dequantises
  the weight tile into shared memory and loads it with coopMatLoad, and at small B it moves the weight through shared memory for few columns.
- Q4_K at B=1/2 at 28 GB/s is not a layout question: it is about 20x slower than Q8_0 per byte. It needs its own investigation (the
  mul_mat_vec Q4_K shader for K=5120, or the random scale bytes of the benchmark's weight). That is to do before any model on ggml-vulkan relies
  on Q4_K.

## The probe

One compute shader per variant, run on the 27B's shapes at B = 8, 16, 32 (where coopmat starts). Output is checked against a host reference.

- (a) **Shared memory, then coopMatLoad.** This is ggml-vulkan's current shape. A workgroup dequantises a 64 x 32 weight tile to fp16 in
  shared memory, then each subgroup coopMatLoads 16 x 16 A tiles from it. X is staged the same way.
- (b) **Dequantise in registers.** Each invocation dequantises the elements it owns in a cooperative-matrix fragment. With
  VK_NV_cooperative_matrix2 that is a decode callback (coopMatLoadTensorNV with a decodeFunc). With plain KHR_cooperative_matrix it is a
  per-lane decode into a private array, then a coopMatLoad from a small per-subgroup shared scratch of exactly one fragment. The fragment
  layout is opaque under KHR, so (b) under KHR is "one fragment of shared memory per subgroup", not "no shared memory".
- **Self-check and fallback.** At startup the probe runs both variants on a fixed 64 x 64 x 32 problem and compares them with the host
  reference (max relative error 1e-3 in fp16). A variant that fails, or whose extension is missing, is reported and skipped. The plugin
  would choose the same way per device. (KHR does not fix the fragment layout, so a wrong assumption has to show up as a failed check, not
  as wrong tokens.)
- Report µs and GB/s per variant and B, next to ggml-vulkan's own (the table above), as JSON lines like ggml_mm's.

## Decision rule

Integrate (b) only if it is at least 1.3x (a) at B=16 and 32 on the 3090, and no slower at B=8. Before that, decide whether the ggml-vulkan
path matters enough to carry a Skein-side shader rather than wait for upstream: the 3090 has CUDA, and the case for Vulkan is AMD/Intel and
the Mac (MoltenVK), where the probe has to run too.
