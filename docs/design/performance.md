# Performance by design: the compiler's plan

Status: plan (2026-12-10). Nothing here beyond "What exists" is built yet. It records the direction agreed for the compiler track, so each
round's brief can point at one document.

## The principle

Skein should be fast by default because of its design (what the language tells the compiler, what the compiler generates, how the runtime
schedules, places and plans memory), not because of narrow effort spent on one model on one card. Speed has four sources, and benchmarks
label them:

| source | counts as |
|---|---|
| building on ggml's kernels | Skein's own speed: borrowing a good library is honest, and a limit (we cannot fuse into its products) |
| SkeinLang compiling: generated kernels | Skein's own speed |
| architecture: graph building, scheduling, memory planning, placement | Skein's own speed |
| a hand-made kernel or megakernel for a model and a device | "cheating": allowed, and useful as the compiler's ceiling |

A hand-made kernel is the measured target the compiler must reach for that pattern; when a generated kernel matches it, the hand-made one
can go. Benchmarks against vLLM compare defaults first (Skein with no options against vLLM with no options); a tuned vLLM is a second row.
Fastest is the default; deterministic sums stay opt-in.

## What exists

- Graph → fusion groups → kernel-level SkeinLang → Slang → PTX; the `skein.kernel` external node with its decomposition (every backend that
  does not claim it runs the decomposition); kernels cached by source, dtypes, device, architecture and Slang version. CUDA only.
- Fusion of any graph at placement (on by default; `SKEIN_FUSE=0` for tracing only): element-wise operations, casts, views, row reductions,
  the standard library's norms, softmax and activations and their gradients. Not: products, integer arithmetic, lookups of stored tables.
- CSE on bound graphs. Generated kernels take the row count at run time, so one kernel serves every prompt length.
- The cost model of fusion (2026-12-21, order item 1's first form): a fusion group is a kernel only where the kernel is measured faster
  than its operations on the device. The kernel and its decomposition are compiled as two small programs at the plan's sizes and timed in
  turn on the device (the least of 16 to 96 runs each); the kernel stays if it is faster by more than the measurement tells apart: the
  kernel's program is timed twice among the others, and the margin is twice what the two differ by (2026-12-22; until then a twentieth of
  the operations' time, 3 us of the 57 a run of one row costs, as much as one launch for three saves).
  Kept per kernel source, backend, device, build and rows by powers of two, in the process and beside the compiled kernels
  (`<cache>/kernels/<hash>.cost`). A kernel the code asked for (a SkeinLang loop lowered with kernels) is not measured: it runs as written.
  `SKEIN_FUSE_MEASURE=0` forms every claimed group (the tests of the kernels themselves). What it cannot see is what a kernel does to its
  surroundings; measuring a plan with and without its kernels over its first runs is the form that can, and is not built.
- A kernel of element-wise rows reads its operands once (2026-12-21): each element a thread needs is read into a register at the kernel's
  start, the reductions and results are computed from registers, and nothing is read between the barriers or after a store. A thread
  waits for each read in turn, and after a store the compiler must read again (an operand and a result may be the same memory, as far
  as it knows): add + rms_norm read their operands three times and their constants once an element. Measured on an RTX 3090 inside a
  captured run (16 rows of 1024): 3.1 us a launch before, 1.5 after; the operations apart 3.1. Several reductions a row over a multiple
  of 32 elements (the q and k norms: 16 and 8 results of 128) are joined warp by warp instead of one thread a result reading its
  elements in turn. A value of another lane is exchanged with the whole warp named (`__shfl_sync` on CUDA): Slang's `WaveReadLaneAt`
  keeps the mask of active lanes with a vote at every branch (7.1 us a launch against 2.3 in a loop). `SKEIN_KERNEL_NO_HOIST=1`: the
  reads where the values are used, as before (measuring). Decode of 16 rows of Qwen3-0.6B: the step with every kernel formed 4.42 ->
  4.12 ms, with the cost model choosing 4.07, without fusion 4.22.
- An operand whose rows lie apart is read as it is (2026-12-21, CUDA): where every read of an operand takes the row itself as the index
  of its outermost axis, the operand's row stride is a parameter of the launch (the node's `in_rowstride`, the source's
  `// skein-row-strides:` line), and the ggml plugin hands a view of the rows of a wider value (the q, k and v of one joined product)
  without the copy it made before: 56 copies a decode step of 16 rows of Qwen3-0.6B, 4.16 -> 4.07 ms with every kernel formed. On
  other targets the stride is the operand's elements a row and the copy stays. `SKEIN_KERNEL_NO_ROW_STRIDE=1`: the copies (measuring).
- The backend's own operations stay whole: `sk_backend.own_steps` names the steps a backend computes inside an operation of its own that
  spans several (ggml: skein-std's Argmax, with the head's product before it on CUDA), and fusion leaves them. A kernel over two steps of
  such an operation hid it from the backend: a decode step of 16 rows of Qwen3-0.6B took 6.3 ms, 4.2 without fusion.
- A kernel's results are values of their own (2026-12-22): on ggml a node each, written by the kernel's node, freed after its own last
  reader, of its own element size. The memory rule counts them so, and lets a group take memory where the plan is below its peak (the
  bytes alive at each position of the written order, unfused). A decode step of one row of Qwen3-0.6B forms its 110 add + norm kernels:
  about 430 tokens/s against 375 without fusion. Test: `fusion_results_own_memory.phpt`.
- Fusion's cache: the kernels a plan kept are the groups tried for the next plan of the same program and shape class (the inputs' sizes by
  powers of two); a class that kept none forms none.
- What did not become a kernel is in the plan: `Project::stats()` has `kernels_declined` per plan (`[what and why, how many]`), and
  `explain()` lists them, each with the id `SKEIN_KERNEL_DECLINE` takes: a group the backend does not run (its group of threads needs more
  memory than the device gives one), or one measured slower than its operations, with both times. An implementation of the standard
  library that attention's measurement had no kernel for is listed there too, with why (2026-12-23): it is timed as a row of small
  kernels, or not at all, and loses.
- The arrays a kernel keeps in its group's memory are shared across sizes (2026-12-23): which values share an array is decided
  when the whole kernel is written, the largest value first, each into an array no value alive at the same time has. A loop over
  tiles whose last tile is shorter needs no memory beyond the full tiles'
  (flashAttention at 126, 127 or 191 tokens was 512 bytes over the 48 KiB of a CUDA group, and ran as 21 kernels).
- Attention chooses its implementation by measurement (2026-12-21): for an attention of one batch without mask, sinks or soft cap, in
  Float32, of sizes known when the graph is built, the candidates are the attention as the backend runs it (its own kernel, or the
  decomposition where it has none), the standard library's `flashAttention` and, for one query a head, its `flashDecoding`, lowered as
  written with their loops as generated kernels on the node's own operands (tiles of at most 32 that divide the sizes). Each is a small
  program at the plan's sizes timed on the device; one faster than the backend's by more than a twentieth runs, and the plan says so
  (`Project::stats()`: `attention_choices`). Kept like the fusion costs. Since 2026-12-23 any length (a shorter last tile, the
  loop's tiles of every shape in ONE kernel) and `flashDecoding` measured in parts of two, four and eight tiles, the fastest kept.
  Measured on the 3090 at 16 query heads over 8 of dimension 128, Float32, one element of the result fetched (us, the backend's
  attention / the library's): one query a head over 499, 997, 4001, 16001 keys: CUDA 81 / 89, 111 / 102, 279 / 187, 858 / 640;
  Vulkan 221 / 142, 257 / 154, 510 / 230, 1448 / 497. A prompt's attention
  (as many queries as keys, causal) is NOT won: at 100, 500 and 1000 tokens CUDA 78 / 239, 181 / 2523, 478 / 8565 and Vulkan
  222 / 343, 480 / 2772, 1079 / 8976: ggml's attention is 5 to 18 times faster there (matrix units; the library's Float32 tile
  product is one thread a result). The measurement keeps the backend's in those cases. On the 3090: ggml's flash attention wins where it exists (6 heads
  over 3, 32 x 48, d 64: 64 us against 90); where it does not (a head dimension of 16) the library's kernel wins (45 us against 82 for the
  fused decomposition). `SKEIN_ATTENTION_MEASURE=0`: the backend's. Not covered: `attention_kv` and the pooled caches (other
  operations), batches, masks, sizes known only when running. Any length known when building is covered (decision 42, 2026-12-22: the
  library's tiles end in a shorter one where they do not divide the axis; tiles of the largest divisor up to 32 that is at least 8,
  else 32).
- Partial graphs: a program placed over several devices is compiled stage by stage. The cuts are chosen on the program's operations; each stage's
  fusion groups are then formed from its own operations and compiled for its own device (CUDA's PTX, SPIR-V, or the operations themselves where
  the device has no generated kernels), so no kernel lies across a cut and a stage's compile needs nothing of the other stages. A stage on a
  skein-node is compiled on the node, for the node's device. Tests: `fusion_split_stages*.phpt`, `node_split_kernels.phpt`.
- The gap ledger (runs/compiler/gaps.md): generated against `SKEIN_FUSE=0`. Training step 2.26x, small-model decode 1.5x, gpt-oss decode
  1.19x, gpt-oss prefill 0.74x.

## Measuring

- The gap ledger gets two columns: generated against ggml (as now) and generated against our hand-made kernel for the same pattern (the
  ceiling) where one exists.
- A mode without our hand-made plugin kernels (ggml's stay): the honest design baseline. Candidates: the ternary Q2_0 and AWQ kernels,
  attn_decode.cu, the fused add-norm kernels.
- Compile time is gated like memory: a new prompt length's plan must stay cheap (today 50-150 ms). A compiler change that makes it cost
  a second is a failure, not a surprise.
  `tools/benchmarks/general/plan_cost.php <model> [limit ms]` measures it (the first token of a new prompt length against the same length
  again) and fails above the limit. Fusion groups are formed only where a kernel can run (`sk_backend.runs_kernels`), so a device without
  generated kernels pays nothing for them.
- One kernel inside a model: `SKEIN_KERNEL_DECLINE=<id>,...` (the ids `SKEIN_FUSE_DEBUG=1` prints; `all`) runs those kernels as their
  operations, the rest as generated code: the difference in the model's step time is what that kernel costs or saves there, graph splitting
  included. It is the switch the cost model's measurements use, not a setting.
- Success criteria for the compiler:
  - **generality**: one compiler change improves several unrelated architectures, with no model-specific rule; a change must improve the
    ledger as a whole, not one row;
  - **portability**: the same generated kernel passes the numerics gates on CUDA, Vulkan and Metal and is competitive on each, with
    per-device choices made by measurement;
  - **composability**: generated kernels and borrowed kernels run inside automatically placed graphs over several devices with no help from
    the application.

## The order

General performance first; search-based tuning (below) only once the compiler can express fast code.

1. **A cost model, and autotune cached per device.** Fusion may decline a group where measurement shows ggml's own kernels faster. The
   compiler stays always on: declining a fusion is a decision of the compiler, not a switch. Measured once per device and kernel family,
   cached like other learned values; never a per-model or per-device rule.
2. **Generated attention.** Plain attention in SkeinLang, compiled to the tiled streaming-softmax form, so every variant (windows, sinks,
   grouped heads, soft-capping) gets it.
3. **Generated quantised products, with epilogue fusion.** Block-quantised formats (Q4_K and the K-quants, Q2_0 ternary, AWQ) as types the
   compiler knows, unpacked inside the product. This is what lets the norm, activation or residual add after a product live in its
   epilogue. Clean-room work.
4. **Generated decode megakernels.** Small-batch decode is bound by launches and memory traffic; a compiler that sees the step graph can make
   it one persistent kernel. SkeinApp's qwen3.8 megakernels are the ceiling.
5. **Numeric types chosen by proving ranges.** The KV-cache rule (kvBound: a bound on keys and values from the weights, Float16 only where
   proved) generalised: interval analysis over the graph from weights, norms and the operations' guarantees, choosing the cheapest safe type
   (Float16, BFloat16, FP8, integers) per intermediate. Can start early.
6. **Vulkan (SPIR-V), Metal and CPU generation** from the same intermediate form; tiling, subgroups and layout chosen per device by
   measurement, not per vendor by hand. *Vulkan, round 1 (2026-12-16; opt in: `SKEIN_VULKAN_KERNELS=1`, off by default):* the generated kernels compile to SPIR-V with the same bundled
   `libslang-compiler.so` (nothing more of Slang's files is needed: all 81 kernels of the conformance suite compile) and run on ggml-vulkan
   (`plugins/ggml/gen_vulkan.cpp`): the SkeinLang kernels pass runs 23 of 33 as generated code on `ggml-vulkan:0`, as on ggml-cuda. They are slower
   than ggml's own operations there (Float32 SmolLM2 training -8%, a qwen3-0.6b decode of 4 sequences 2.9 times slower): ggml-vulkan has no
   hook to record a plugin's kernel in its own command stream, so each kernel ends ggml's part (a graph compute and its wait) and is submitted with
   a wait of its own, about 0.14 ms each; a hook there (a custom operation ggml-vulkan records into its current command buffer) is the fix. That cost is why they are off by default: ggml-vulkan claims no generated kernel unless `SKEIN_VULKAN_KERNELS=1`, and a fused group placed there runs as its
   decomposition, as without the compiler (a qwen3-0.6b decode of 4 sequences: 475 tokens/s unfused, 165 with the kernels on). They go on by default when
   ggml-vulkan has that hook (record a plugin's operation into ggml's command buffer, no graph split, no wait of its own); until then the switch is for
   testing and for programs whose fused groups are large enough to win back the split.
7. **Training**: gradients fused across layers, the planner choosing what to recompute from the memory estimate, fused optimiser steps.
8. **Multi-device splits in the compiler** (below).

Items 1 and 5 can run alongside the others; 2-4 build on each other.

## Language: what lets the compiler go fast

The language states what may be done, not how; the device stays the compiler's business ("no device burden").

- Parallel and sequential loops are different constructs (`foreach`, `foreach sequential`): parallelism is declared, not guessed.
- A precision contract per operation (what may regroup, what rounds once): the compiler may reorder anything within it.
- Explicit references and in-place updates (`&`): aliasing is known, not inferred.
- Sizes known only when running, symbolic but bounded (rows <= N), so one kernel serves every size.
- Ragged batches as a type (also needed by the mixed decode-and-prompt serving pass).
- No user-written schedules (Halide style). Schedules are learned by measurement and cached per device; at most an optional hint.

## Multi-device: longitudinal and latitudinal splits

- **Longitudinal** (along the program: pipeline stages, hand-overs between devices): placement does it today, by measured cost and memory.
- **Latitudinal** (each operation split over devices, partial results combined: tensor parallel): built on the tp track (layouts whole,
  split, partial; collectives; attention by heads and key/value groups), correct on CPUs and the 3090 + CPU, stalled with several GPUs in
  one process.

The plan:

1. Fix the multi-GPU stall.
2. Placement chooses between the two directions by cost per region of the graph (compute per device, communication over the measured
   links, memory fit), instead of an explicit `placement: 'tensor'`.
3. Layouts propagated through the graph from the operations' structure (which axis a product sums over), so the efficient pattern (an MLP's
   first product split by columns, the second by rows: one combine instead of two; attention by heads) is derived for any model.
4. Fusion around the combines (combine + residual add + norm in one kernel) and overlap of computation with communication.
5. Uneven shares for uneven devices; prefill and decode choose their own activation strategy over one shared weight split.

Measured on lw1 (3x L4, PCIe): one decode row's all-reduce over three GPUs is about 21 us, so about 1.3 ms a token for two combines in
32 layers against about 21 ms of weight reads a device: latitudinal splitting pays even without NVLink. Ceiling to beat: llama.cpp's
tensor split, 30.0 tok/s, against Skein's 16.6 (pipeline).

Precedent: Alpa, GSPMD, FlexFlow/Unity search or propagate such splits for uniform devices and data-centre links, for training throughput.
The difference here: mixed devices (GPUs of different speed, the CPU, other machines), the memory estimate as a hard constraint, decode
latency as a goal, and costs measured on the machine.

## Later: search before deployment

Once the compiler expresses fast code, a deployment can spend a budget (say two hours) searching compile variants by measurement:

- **Tiers, successive halving**: cost-model estimate (no compile) → fast compile and a short timing → a longer timing → the expensive final
  compile of the best few **and their neighbours** (a cut moved by one layer, a split of 70/30 tried as 65/35 and 75/25, two fusion groups
  merged or one split, one tensor's type changed within its proved range, a serving piece size one step either way).
- **Structural decisions in the search** (placement, splits, fusion groups, types); **local polish in the final stage** (tiles, threads,
  unrolling, layout within a kernel). Anything that can change the ranking (epilogue fusion) must be visible to the fast stage in cheap form.
- **Rules**: every candidate passes the numerics gates before it is timed; the compiler's default is always a candidate and the winner must
  beat it by more than the noise; the memory estimate refuses a candidate before it runs; anytime (the best so far is kept); the real
  workload is measured (a serving mix of prompt lengths and concurrency, not one shape); results are kept per machine, build and driver.
- **The result is an artifact**: plan, compiled kernels, placement; a deployed model loads it and starts without compiling.
- Kernel-level results depend only on the device and the kernel's shape: they carry over between models, and could be shared opt-in per GPU
  model and driver.
- What it cannot do: find speed the compiler cannot express. A tuned result far below a hand-made ceiling says what the compiler lacks.
