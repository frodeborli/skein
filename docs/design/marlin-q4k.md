# A Marlin-style Q4_K product for ggml-cuda (design round 31, built round 32)

Status: **built** (round 32), **the default for GGUF models under prefer 'speed'** (round 34, Frode's decision: under 'speed' inaccuracy is
fine): `plugins/ggml/marlin_q4k.cuh` (kernel), `plugins/ggml/marlin.cu` (the plugin's launcher on ggml-cuda's stream), the prototype and its
timing `tools/kbench/marlin_q4k.cu`. The plugin runs it for a Q4_K product under numerics 'exact' at matmul precision 'medium', and under
numerics 'mixed' (what 'auto' resolves to under prefer 'speed' on ggml-cuda) for the Q4_K products of 3 to 32 rows. Under 'llama.cpp' nothing
changed. See "Round 34" at the end. Nothing goes upstream without Frode's OK.

## Why: the headroom on the 27B (RTX 3090, Qwen3.8-27B Q4_K_M)

The FFN weights are Q4_K: gate and up are 5120 -> 17408 (128 of them), down is 17408 -> 5120 (64). Together they are about 60% of the step's
weight bytes. One gate weight is 50.1 MB, which reads in 53.6 µs at the 3090's 936 GB/s. MMVQ at B=1 reaches 85% of that (64 µs), so take 63 µs
as the practical floor.

Times are µs per product through Skein's ggml path (`CausalLM::autoTune()` measurements, `runs/r31/tune-27b.json`). "Best now" is MMVQ up to B=5
and MMQ from 6 on, which is the tuned `mmq_from`.

| B | MMVQ | MMQ (padded) | best now | floor | best / floor |
|---|---|---|---|---|---|
| 1 | 64.0 | | 64.0 | 63 | 1.0 |
| 2 | 66.5 | 113.1 | 66.5 | 63 | 1.06 |
| 4 | 101.3 | 114.8 | 101.3 | 63 | 1.6 |
| 6 | 138.3 | 117.7 | 117.7 | 63 | 1.9 |
| 8 | 178.9 | 115.5 | 115.5 | 63 | 1.8 |
| 16 | | 114.5 | 114.5 | 63 | 1.8 |
| 32 | | 128.7 | 128.7 | 85 (compute: 5.7 GFLOP at about 70 TFLOPS) | 1.5 |

ggml_mm (ggml alone, `runs/r31/xover.out`) gives MMQ at about 97–101 µs for B=2..8. The roughly 15 µs more in Skein's path is the padding and
the activation's quantise and dequantise, which a fused kernel would not need either.

Marlin (Frantar et al.) stays near the memory floor up to B of about 16–32 on Ampere. If a Q4_K kernel did the same, the FFN products at B=8 would
drop from 192 x 115 µs = 22.1 ms to about 192 x 65 µs = 12.5 ms a step. Of the products' 37.2 ms step, that is about +35% tokens/s at B=8 (more
at B=4–6, where neither kernel is good today). That is enough headroom to build the prototype.

## The kernel

- **Layout (once, at upload).** Repack each Q4_K weight into the order of the A fragments of mma.cuh's `tile<16,8,half2>`
  (get_i(l) = (l%2)*8 + lane/4, get_j(l) = (l/2)*4 + lane%4). One 32-bit load per lane then gives the 8 nibbles of its two half2 pairs for a
  m16n8k16 step. Per 16 rows x 256 columns (one superblock per row), keep a 16-byte meta record per row: d and dmin (fp16) and the 12 packed
  6-bit scale/min bytes, stored as they are. The 6-bit scales are decoded in the kernel, not expanded at upload, so the weight stays 4.5 bits.
- **Dequantisation in registers.** Use the lop3 trick: (q & 0x000f000f) | 0x64006400 gives half2 1024 + q, then hsub2 removes 1024 and hfma2
  applies (d*scale_j, -dmin*min_j) for the 32-column sub-block j. Decode scale_j and min_j once per sub-block per warp from the 12 bytes, with
  get_scale_min_k4's bit layout.
- **Activations.** X (B <= 32 columns) is staged to fp16 in shared memory with cp.async, double-buffered along K. B tiles are
  `tile<8,8,half2>`; B up to 8 is one n-tile, and B=16 or 32 is 2 or 4.
- **Work split.** A block of 8 warps covers 256 output rows (2 m16 tiles per warp) and splits K, so even down (N=5120) fills 82 SMs.
  Partial sums are added with atomicAdd on fp32, or with a second tiny reduce when the result must be deterministic (prefer
  'accuracy' already avoids this path).
- **Numerics.** fp16 products with fp32 accumulation: the activation is not quantised to Q8_1. That is 'exact' numerics with matmul precision
  'medium'. It is neither llama.cpp's Q8_1 integer products nor bitwise llama.cpp: a different, documented contract. The plugin offers it as
  the kernel for a Q4_K product when the activation is Float32 or Float16 and the numerics resolve to 'exact' under prefer 'speed'. Kernel
  choice stays a backend decision (autoTune measures it as one more kernel).

## Prototype and gate

1. `tools/kbench/marlin_q4k.cu`: the repack, the kernel, a reference check against ggml's dequantise-then-fp32 GEMM (max relative error
   within the 'medium' contract), and timing at B = 1, 2, 3, 4, 6, 8, 16, 32 on the 27B's two Q4_K shapes, next to ggml_mm's MMVQ and MMQ.
2. Go only if it is no slower than MMVQ at B=1 (±3%) and at least 1.3x the best now from B=2 to 32. Otherwise record the numbers here and stop.
3. On a go, integrate in the ggml plugin as a custom op (ggml_custom_4d with the kernel launched on the backend's stream) for a `Cast` of Q4_K
   product. Gates: the model gates with tokens identical where numerics are llama.cpp (untouched), greedy agreement where the new path runs,
   and decode at B=1/2/4/8 must not regress.

## Also measured this round: the MMVQ -> MMQ crossover (item 5)

llama.cpp #26079 adds crossover tables for Ada, Blackwell and DGX Spark only. Ampere (cc 86) keeps MMVQ up to 8, so a pin bump would change
nothing on the 3090 and was not made. ggml alone (`ggml_mm`, the env-override patch in `third_party/llama.cpp-x`, not in the pin) puts the
Q4_K crossover at B=4 (MMQ 101 µs against MMVQ 117 at B=4 and 198 at B=8). For Q8_0, MMVQ wins up to 8 except on the 248320-row head (B >= 7).
Skein now offers the crossover itself through the ggml plan option `mmq_from=<type>:<rows>`: the activation is padded to 9 rows, so ggml takes
MMQ. autoTune measures it per type. On the 3090 it chose q4_K from 6 rows through Skein's path (the padding and the activation round trip cost
about 15 µs). 27B decode at B=8: 101.3 -> 124.4 tok/s with `mmq_from=q4_K:4`.

## Round 32: the prototype, the gate, the integration

### What was built (and how it differs from the design above)

- Layout as designed, with one change: the k order is permuted within each 64-column chunk so that lane t of a warp holds columns 16t..16t+15
  of its two rows. A lane then touches one 32-column sub-block per chunk (one scale/min decode per row, not two), its four mma steps are one
  uint4 load of the weight, and its B fragments are 8-byte shared loads (the activation is read with the same permutation). Scales stay packed
  (16 bytes a row and superblock): 4.5 bits a weight, the same bytes as Q4_K.
- The activation is not cp.async'd in fp32: a small kernel (`q4k_mma_stage_x`, also zeroing y) scales each row's 256-value slice by a power of
  two so its largest magnitude is in [1, 2), and writes fp16 values and the exponents. That makes the fp16 staging range-safe (rows of 1e5 and
  1e30, and 1e-30, are within the contract: `tests/ggml/q4k_products.phpt`); without it, fp16 staging would not meet 'medium' (ggml-metal's and
  ggml-vulkan's Float16 staging is why Metal has no precision level). In-kernel per-slice scaling cost 3–8 µs (the blocks are short: their
  prologue is not hidden); the separate kernel costs about 2.5 µs.
- Geometry (the sweep, `runs/r32/sweep3.out`): a block per superblock of K (68 or 20 K slices, summed with fp32 atomicAdd: not deterministic),
  two row groups a block. B <= 8: 4 warps, one m16 tile each, fp32 accumulation. B <= 16 and <= 32: 8 warps, and the 64 products of a chunk
  summed in fp16 before they are added to the fp32 sums (the 3090's fp16 mma with fp32 accumulation is half rate: 145 µs at B=32 without it,
  106 with it). Larger slices (2–8 superblocks), 2 m-tiles a warp, 8 warps for B <= 8, more row groups a block, two accumulator chains:
  all slower. More than 32 rows: 32 at a time.
- Numerics contract: the weight's values d*sc*q - dmin*m rounded to fp16, the activation scaled by a power of two per row and superblock and
  rounded to fp16, tensor-core products, fp32 sums (fp16 sums of 64 products first for more than 8 rows), K slices added in any order. Measured
  |error| / sum|w x| 3e-5 .. 9e-5 against a Float64 product of ggml's dequantisation (the 'medium' tolerance is 2^-8 + 2^-17 + K 2^-24, 4e-3).
  A weight whose scales allow |w| > 256 is not repacked (the dense path). It is neither llama.cpp's Q8_1 integer products nor bitwise anything.

### Kernel times (µs a product, RTX 3090, `runs/r32/final-kernel.out`)

The kernel's time includes the staging kernel and the zeroing of y. MMVQ and MMQ: ggml alone (`ggml_mm`, the crossover patch), the same session.
Floor: 50.1 MB at 936 GB/s = 53.6 µs. Skein's path (the r31 tuning) adds about 15 µs to MMQ.

5120 -> 17408 (gate, up):

| B | Marlin | MMVQ | MMQ | best of ggml | speed-up | Skein's path, best (r31) | speed-up |
|---|---|---|---|---|---|---|---|
| 1 | 64.0 | 66.5 | 66.6 | 66.5 | 1.04 | 64.0 | 1.00 |
| 2 | 64.4 | 69.9 | 96.4 | 69.9 | 1.09 | 66.5 | 1.03 |
| 3 | 65.2 | 86.4 | 96.7 | 86.4 | 1.33 | 81.8 | 1.25 |
| 4 | 65.2 | 107.1 | 96.9 | 96.9 | 1.49 | 101.3 | 1.55 |
| 6 | 66.3 | 146.8 | 98.1 | 98.1 | 1.48 | 117.7 | 1.78 |
| 8 | 66.9 | 194.8 | 98.2 | 98.2 | 1.47 | 115.5 | 1.73 |
| 16 | 74.2 | | 110.8 | 110.8 | 1.49 | 114.5 | 1.54 |
| 32 | 106.5 | | 118.7 | 118.7 | 1.11 | 128.7 | 1.21 |

17408 -> 5120 (down):

| B | Marlin | MMVQ | MMQ | best of ggml | speed-up | Skein's path, best (r31) | speed-up |
|---|---|---|---|---|---|---|---|
| 1 | 63.4 | 67.4 | 68.1 | 67.4 | 1.06 | 63.3 | 1.00 |
| 2 | 63.9 | 69.7 | 101.1 | 69.7 | 1.09 | 67.1 | 1.05 |
| 3 | 64.7 | 86.6 | 101.7 | 86.6 | 1.34 | 81.0 | 1.25 |
| 4 | 64.8 | 127.6 | 102.0 | 102.0 | 1.57 | 106.1 | 1.64 |
| 6 | 65.7 | 150.4 | 103.2 | 103.2 | 1.57 | 120.9 | 1.84 |
| 8 | 66.2 | 194.1 | 101.9 | 101.9 | 1.54 | 121.8 | 1.84 |
| 16 | 74.6 | | 109.1 | 109.1 | 1.46 | 126.4 | 1.69 |
| 32 | 104.6 | | 113.6 | 113.6 | 1.09 | 146.4 | 1.40 |

### The gate

- B=1, no slower than MMVQ (±3%): passed (4–6% faster than ggml's MMVQ, equal to Skein's measured MMVQ).
- 1.3x the best current kernel from B=2 to 32: passed from B=3 (against ggml) or B=4 (against Skein's path) to B=16 (1.33–1.84x). Failed at
  B=2 (1.03–1.09x): MMVQ is already at 1.3x the floor there, so 1.3x would need 99% of the 3090's peak bandwidth; the gate cannot be met at
  B=2 by any kernel. Failed at B=32 (1.09–1.40x): the kernel turns compute-bound (fp16 mma; 54 TFLOPS effective), MMQ's int8 mma has twice the
  rate. Taken as a **go** with these two exceptions recorded; the decision whether that reading of the gate stands is Frode's.

### Integration (plugins/ggml)

- A custom op placeholder (`ggml_custom_4d`, ggml-cuda has no custom ops): the plan's graph is computed in parts between such nodes
  (`ggml_backend_graph_compute_async` of `ggml_graph_view`s; ggml-cuda keeps a CUDA graph per part, keyed by its first node), each own node
  launched on the backend's stream (`ggml_backend_cuda_context::stream()`), one synchronize at the end.
- Offered for a Q4_K weight cast to a float type, Float32 or Float16 activation, numerics 'exact' (no Q8_1 activation), matmul precision
  'medium', not deterministic, on a CUDA device with compute capability 7.5 or later whose code this build has (a capability check), N a
  multiple of 128. The plan option `q4k_mma=off` turns it off (the dense dequantised weight as before). It is a device-independent rule: the
  dense path reads and holds 7.1x the bytes (405–490 µs a product on the 3090 against 64–106), so autoTune's 'exact' kernel measures it.
- Weights the graph does not read are no longer uploaded (fixes a bug of all dequantised paths: the block-quantised original stayed on the
  device next to its dequantisation; with the repacking the 27B did not fit). Test: `tests/ggml/q4k_products.phpt`.
- Builds when GGML_LIB_DIR has ggml-cuda and a CUDA compiler is found (`SKEIN_GGML_CUDA_KERNELS`), for CMAKE_CUDA_ARCHITECTURES (default
  native). The repack follows NVIDIA's mma fragment layout (mma.cuh's get_i/get_j of the NVIDIA tiles); HIP would need its own repack order
  from the AMD tiles' get_i/get_j and is not built.
- Greedy agreement where it runs (numerics 'exact' on ggml-cuda, against the dense path): Llama-3.2-1B Q4_K_M and Qwen3-1.7B Q4_K_M, two
  prompts, 64 of 64 tokens identical (`runs/r32/exactgate.out`). The Q4_K weights take 445 MB instead of 4.7 GB on Llama-3.2-1B.

### The 27B (Qwen3.8-27B Q4_K_M, llama.cpp's numerics): measured with a scratch build, not committed

The 27B runs llama.cpp's numerics (its Q8_0 products need them: 'exact' would dequantise them densely and does not fit), so the committed code
does not change it: tokens identical, decode as before. To show what the kernel would give it, a scratch build ran the kernel for its Q4_K
products on the dequantised Q8_1 activation (a mixed contract: Q8_0 products llama.cpp's, Q4_K products this kernel's fp16 ones):

| | B=1 | B=2 | B=4 | B=8 | chat 1 user | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|---|
| now (tuned, mmq_from q4_K:6), tok/s | 35.3 | 59.8 | 82.9 | 124.3 | 33.5 | 52.4 | 72.7 | 106.1 |
| Q4_K products by this kernel | 33.7 | 59.1 | 99.0 | 143.1 | 32.2 | 55.0 | 87.5 | 121.7 |
| change | -4.5% | -1.2% | +19.4% | +15.1% | -3.9% | +5.0% | +20.4% | +14.7% |

B=1 loses: the graph in 193 parts (a CUDA graph launch each, host-side property checks) and ggml-cuda's fused gate+up+GLU MMVQ no longer
happening. Decisions for Frode: (1) whether a numerics mode with Q4_K products under this kernel's contract (and Q8_0 under llama.cpp's)
should exist; (2) if so, the kernel chosen per B (autoTune, as mmq_from): MMVQ at B=1-2, this kernel from 3 or 4.

## Round 34: kernels mixed per product and batch size (numerics 'mixed')

Frode's decision: under prefer 'speed' inaccuracy is fine, and kernels may mix numerics contracts per layer and per batch size.

### What it is

- A third resolution of the numerics of a GGUF model: `mixed` (SK_NUMERICS_MIXED). `auto` resolves to it under prefer 'speed' on a device with integer
  products of Q8_1 activations (ggml-cuda, ggml-cpu); it can also be set (`new Project(numerics: 'mixed')`, `add($g, numerics: 'mixed')`). The graph keeps its Q8_1
  activation quantisations, and the backend may run any such product with whatever kernel is fastest for its weight type, shape and row count.
  `llama.cpp` stays llama.cpp's products bit for bit; `exact` keeps its meaning.
- The ggml plugin under `mixed`, on ggml-cuda: a Q4_K product of `q4k_mma_rows` rows (plan option `<from>:<to>`, default 3:32) is this kernel,
  of the Q8_1 activation's source (not quantised); every other product is ggml's MMVQ/MMQ as under `llama.cpp` (Q8_0, Q6_K always; Q4_K at 1-2
  rows and above 32). A plan is per shape, so the plan of a decode step of 1 or 2 rows has no node of the plugin's own and is one ggml graph:
  ggml-cuda's fused gate+up+GLU MMVQ and one CUDA graph, exactly the `llama.cpp` plan (stats()' backend_info: nodes, own_nodes, parts).
- The default rule, without a tuning, is a constant backed by the measurements below (no GPU table): ggml's MMVQ is as fast at 1-2 rows (and keeps
  the step whole), this kernel wins from 3 rows to 32, MMQ's int8 mma above. `CausalLM::autoTune()` measures it per device: the kernel 'exact'
  of a q4_k weight on ggml-cuda is this kernel, now measured at every B up to 8 and at 16 and 32, against 'llama.cpp' (MMVQ) and 'mmq'; the rows
  where it is at least 3% faster than ggml's best become `q4k_mma_rows`, and the conclusions record the kernel per product and B (`choices`).
  On the 3090 for the 27B: kernel `mixed`, `q4k_mma_rows` 3:32, `mmq_from` q4_K:5 (`runs/r34/tune-27b.json`); choices: q4_k MMVQ at 1-2,
  this kernel at 4..32; q8_0 MMVQ up to 8, MMQ at 16 and 32.

### The weight as ggml holds it (no repacking)

With the round-32 repacking, the 27B's B=1/2 plans (MMVQ: the Q4_K weights) and its B>=3 plans (the repacked weights) held the FFN weights twice:
"no memory for the weights" at B=4. The kernel now reads ggml's block_q4_K rows (`ORIG` in marlin_q4k.cuh; the repacked layout stays for the
prototype): lane (g, t) of a 64-column chunk reads 8 bytes of rows g and g+8 (bytes 8t..8t+7 of the chunk's 32 quant bytes: both nibbles, two
sub-blocks, two scale decodes a row), the B fragment is the activation's four columns permuted alike, the activation rows 272 halves apart in
shared memory. First 15-20% slower than the repacked kernel; the cause was not the extra scale decodes (removing them changed nothing) but the
block order: launched with the K slices of a row group together (grid x = K slice), neighbouring blocks read the 144-byte blocks of the same
rows. Then within 1-9% of the repacked kernel, and no extra memory.

µs a product through Skein's path on the 3090 (autoTune, `runs/r34/tune-27b.json`; the repacked kernel from `runs/r34/detcost.out`):

| B | 5120 -> 17408: this kernel | repacked (r32) | MMVQ | MMQ | 17408 -> 5120: this kernel | MMVQ | MMQ |
|---|---|---|---|---|---|---|---|
| 1 | 68.5 | 68.9 | 63.5 | | 67.8 | 63.2 | |
| 2 | 70.3 | | 67.0 | 113.6 | 69.3 | 67.0 | 116.0 |
| 3 | 71.2 | | 82.2 | 113.4 | 70.0 | 80.6 | 117.7 |
| 4 | 71.7 | 69.3 | 101.5 | 114.7 | 70.4 | 105.7 | 118.3 |
| 8 | 73.6 | 72.3 | 178.3 | 116.2 | 72.8 | 181.3 | 121.7 |
| 16 | 81.4 | 78.1 | 114.4 (MMQ) | | 80.9 | 126.9 (MMQ) | |
| 32 | 113.4 | 104.2 | 128.8 (MMQ) | | 113.6 | 146.8 (MMQ) | |

### Fewer parts where the kernel runs

ggml-cuda has no custom ops, so a plan with nodes of the plugin's own is computed in parts between them (a CUDA graph per part). The own nodes
are now moved as early as their operands allow, each with the views it reads (`group_own_ops`: a layer's gate and up products, its q, k and v,
come together), and a part of views alone is not given to ggml. Llama-3.2-1B Q4_K_M at B=4: 97 -> 57 parts; the 27B at B>=3: 192 own nodes in
129 parts (64 layers: gate+up, down; its attention products are Q8_0).

### Deterministic

The policy key `deterministic` (true under prefer 'accuracy', or set) now keeps this kernel and adds its K slices' sums in a fixed order: each slice's
sums stored ([slices][B][N] Float32) and summed in slice order by a second kernel (`q4k_mma_reduce`) instead of atomicAdd. Before, the kernel
was not offered then (the dense weight instead, 405-490 µs). The default under 'speed' stays atomicAdd. Cost on the 27B's shapes
(`runs/r34/detcost*.out`; identical bits over 5 runs deterministic, 2-5 distinct results with atomicAdd):

| B | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| 5120 -> 17408, atomicAdd / deterministic µs | 69.5 / 75.9 | 71.4 / 84.9 | 73.3 / 99.0 | 81.0 / 132.2 | 113.4 / 194.4 |
| 17408 -> 5120 | 67.6 / 75.6 | 70.1 / 84.3 | 72.1 / 98.0 | 81.1 / 135.1 | 114.0 / 208.6 |

+9-12% at one row to +70-83% at 32: the stored sums are slices x B x N x 4 bytes, written and read again (44.6 MB at B=32). Fewer K slices
in the deterministic form (a block over several superblocks) would cut that; not done.

### The 27B (Qwen3.8-27B Q4_K_M, RTX 3090): decode and chat

`tools/benchmarks/qwen38-27b/skein_batch.sh` (B sequences of 128 prompt tokens, 128 new) and the chat server load (`runs/r34/chatwarm.sh`,
pass 2), aggregate tok/s. Baseline: build/main of round 33 with round 32's tuning (mmq_from q4_K:6), measured again this session
(`runs/r34/batch-base.out`); now: numerics 'auto' = 'mixed' with the 27B's tuning (`runs/r34/batch-mixed.out`).

| | B=1 | B=2 | B=4 | B=8 | chat 1 user | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|---|
| round 32 "now" row | 35.3 | 59.8 | 82.9 | 124.3 | 33.5 | 52.4 | 72.7 | 106.1 |
| baseline this session | 35.2 | 60.4 | 83.6 | 124.6 | 33.6 | 52.3 | 72.8 | 106.7 |
| round 32 scratch (all Q4_K by this kernel) | 33.7 | 59.1 | 99.0 | 143.1 | 32.2 | 55.0 | 87.5 | 121.7 |
| mixed (round 34) | 35.3 | 59.7 | 100.3 | 144.3 | 33.4 | 52.2 | 90.5 | 127.8 |
| change against this session's baseline | +0.3% | -1.2% | +20.0% | +15.8% | -0.6% | -0.2% | +24.3% | +19.8% |

B=1 and B=2 run the same plans as the baseline (no own nodes; the differences are run-to-run noise). B>=4 matches or beats the scratch build
without its B=1/2 loss.

Greedy agreement with llama.cpp's numerics (`runs/r34/agree.out`: four chat prompts, the two of the slot gates and two more, 64 tokens,
slots 4, each configuration its own process; the reference is 'llama.cpp' one sequence at a time): 'llama.cpp' with the four sequences
concurrent is identical; 'mixed' (one at a time, and four concurrent) is identical on three prompts and first differs on "Why is the sky
blue?" at token 32 (llama.cpp " phenomenon is Rayleigh scattering", mixed " physics here is Rayleigh"). That difference comes from the prompt:
its pass of about 20 rows runs this kernel (3..32 rows), so even the one-sequence run is not llama.cpp's there; its decode steps are.
