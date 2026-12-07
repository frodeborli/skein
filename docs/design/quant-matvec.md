# Skein's own quantised products for 1 to 16 rows (design)

Status: round 91 built AWQ (`plugins/ggml/qmv_awq.cuh`, `awq.cu`); Q4_K (folding in `marlin_q4k.cuh`), Q8_0, Q5_K, Q4_0/Q4_1/Q5_0 follow in
this structure. What was built differs from the design below where marked "Built:".
Skein's own code under MIT OR Apache-2.0, written from the Marlin paper (Frantar et al., "MARLIN: Mixed-Precision Auto-Regressive Parallel
Inference on Large Language Models"), the published int4 -> fp16 bit tricks (OR into the mantissa of 1024.0), NVIDIA's documented `mma.sync`
fragment layouts (as ggml's `mma.cuh` names them) and Skein's `docs/design/marlin-q4k.md`. No Marlin, vLLM or ExLlama kernel source was read.

## What the profile says (round 91, Qwen3.8-27B on the 3090, one decode token, `runs/r91/prof/`)

| | Skein AWQ | vLLM AWQ | Skein Q4_K_M | llama.cpp Q4_K_M |
|---|---|---|---|---|
| quantised products, µs | 18,485 | 17,928 | 21,401 | 21,180 |
| their bytes, MB | 15,204 (Q4_1) | 14,109 (AWQ) | 18,667 | 18,667 |
| achieved GB/s (peak 936) | 822 | 787 | 814 | 822 |
| everything else, µs | 8,395 | 4,950 | 6,171 | 4,556 |

- At one row every runtime's quantised product is at 84-95% of the 3090's bandwidth. A new kernel wins at one row only by reading fewer
  bytes: Skein reads AWQ as Q4_1 (5.0 bits a weight, made at load) against AWQ's 4.625 (4 bits, a Float16 scale and a 4-bit zero per 32).
  Native AWQ at Skein's 822 GB/s saves about 1.3 ms a token (5%).
- From 2 to 16 rows the kernel is what matters: ggml's MMVQ costs about the floor times the rows' share of its compute (round 32: 1.6x the
  floor at 4 rows, 1.8x at 8), MMQ is 1.8x the floor from 6 to 16. Marlin-style kernels stay near the floor to about 16 rows. On the 27B
  table Skein AWQ does 184 tok/s at 8 sequences against vLLM's 307.
- The rest (elementwise, the Q8_1 quantisation of activations, copies) is a separate pass of this round; with native AWQ on the
  tensor-core path the activation goes in as Float16, so the Q8_1 quantisation of those products' inputs goes too (part of the AWQ gain).

## One kernel structure, a format as a few functions

A format provides, per output row r and group G of its K (32 values for AWQ, Q4_0/1, Q5_0, Q8_0 and the sub-blocks of the K-quants):

- `q`: the group's small integers, exact in Float16 and Float32, with an integer zero point already subtracted where the format has one
  (AWQ: `q - z` in [-15, 15]; Q4_0: `q - 8`; Q5_0: `q - 16`; Q8_0: q);
- `a[r][G]`, `b[r][G]`: the weight is `a q + b` (AWQ, Q4_0, Q5_0, Q8_0: `a` the scale, `b = 0`; Q4_1: `b = m`; Q4_K, Q5_K: `a = d sc`,
  `b = -dmin m`). An integer zero is subtracted before the product, not as `b`: `z s` times the sum of x would cancel against the sum of
  q x and lose the low bits of a small result.

The product is then `y[r] = sum_G a[r][G] * (sum over G of q x) + b[r][G] * (sum over G of x)`. The inner sums are of exact integers times the
activation; the per-group sums of x are the same for every output row, made once per activation row (the staging step). Both kernel shapes
compute exactly this; they differ in who multiplies q by x.

- **Unpack.** 4-bit values become Float16 by the mantissa trick: `(w & 0x000f000f) | 0x64006400` is the half2 `(1024 + q0, 1024 + q1)`, one
  `hsub2` of 1024 leaves `(q0, q1)` exactly. For a byte holding two neighbouring values (AWQ, Q4_0: low nibble first) a `prmt` puts the two
  nibbles 16 bits apart first. On the CUDA cores (the mat-vec) the same trick with Float32 (`0x4b000000 | q`, minus 2^23) avoids the slow
  integer-to-float conversion.
- **Exactness.** `q` is exact in Float16 for every format here (|q| <= 128). `a` and `b` are applied in Float32 to the Float32 group sums, so
  no dequantised weight is rounded to Float16 (the condition q4k_mma_in_range checks today disappears for this form). The activation is
  multiplied as it arrives: Float16 activations (the AWQ models compute in Float16) exactly; Float32 activations on the tensor cores are
  rounded to Float16 only where the matmul precision allows it, with the power-of-two scaling per row and group that `q4k_mma_stage_x` does
  (range safety). The contract: Float32 accumulation, products and sums in any order.

## Two shapes

### Mat-vec (1 to a few rows), CUDA cores

- A warp owns R output rows (R = 4: the activation's loads are shared by the rows) and a stretch of K. Each lane reads 16 bytes of each row
  per step (`ld.global.cs`: evict-first streaming, the weights are read once a token), two steps in flight, and the activation values of
  those columns once for the R rows (Float32 from L1; the activation is small and stays there).
- Dequantisation in registers (shift, `lop3`, one subtract, one FMA a value and row), behind the loads.
- Partial sums per lane, then shuffle reductions; a block of W warps on the same rows splits K (split-K for matrices with few rows: the 1024
  rows of k_proj and v_proj, the 48 of the gated-delta gates), reduced in shared memory in a fixed order: deterministic.
- Per activation row the group sums of x come from the staging kernel only where `b != 0`.

### Tensor cores (about 2 to 16 rows)

- `mma.sync m16n8k16`, Float16 inputs, Float32 accumulators, the round-32 kernel's geometry: a block per K slice and row group, warps of
  m16 tiles, the activation staged in shared memory once per block, the next tile's weights in flight while this one is multiplied.
- A k16 step covers one group's half: each group's two steps accumulate into a fresh Float32 tile, which is then added to the row's sums
  times `a` (and `b` times the group sum of x): two FMAs per accumulator element per group.
- More than 16 rows (prefill): the weight dequantised to Float16 in a scratch buffer and the dense product of gemm_f16.cu (cuBLAS,
  Float32 compute), so every row count reads the one device copy.
  Built: not that. On the 3090 Float16 tensor cores summing in Float32 run at half the rate of the integer ones, so cuBLAS would be no
  faster than passes of 16 of the tensor-core kernel (about 5.3 us a row on 5120 -> 17408 either way). Under numerics 'mixed' (the
  activation may be rounded to Q8_1) a product of `awq_mmq_from` rows or more (default 128) writes the device copy out as ggml's Q5_0
  blocks (`awq_to_q5_0`: d = s, the value q - z + 16, exact) into a scratch buffer and calls ggml's MMQ (about 2.4 us a row plus 0.34 ms
  a product for the copy): the 27B AWQ's prompt of 1024 tokens at 1055 tok/s against 540 in passes of 16 and 1136 by the old Q4_1 copy.
  Under 'exact', passes of 16. (Ternary round 5) The copy stages a thread block's 256 blocks in shared memory and writes them as 16-byte
  words: 0.34 -> 0.14 ms on 5120 -> 17408 (790-950 GB/s; written from each thread as 22 bytes in 2-byte stores it ran at 270-310).

### Where one gives way to the other

Measured, not tabled: the plan option `qmv_rows=<to>` (the mat-vec up to that many rows, the tensor cores above, to 16) with a default backed
by this round's kernel tables, and autoTune measuring the crossover per device and format as it measures `q4k_mma_rows` today.

Built: option `awq_mv_rows` (default 1): the tensor-core kernel was faster from 2 rows on every 27B shape (5120 -> 17408: 67.5 us at 2 rows
against the mat-vec's 84). The mat-vec's K split (warps a block) is a rule of the shape and the SM count: about four 128-value chunks a
quad, at least 16 warps an SM, and odd from 3 (even splits from 4 put a block's quads a power-of-two number of KB apart and were 8-11%
slower on 17408 -> 5120 and 13824 -> 5120: DRAM channel interleaving). Not in autoTune yet.

## Repacking at upload

The device copy is separate from the host bytes (which stay zero-copy, read from the file), so it may have any layout at no extra memory:

- AWQ: per row, per chunk of 128 values (4 groups, 64 bytes), lane t of a quad gets bytes 4t..4t+3 of each of the 4 groups next to each other
  (`dst[16t + 4G + j] = src[16G + 4t + j]`), so one 16-byte load gives a lane its part of 4 groups. The mat-vec reads the same layout (a
  lane's 8 values of each of 4 groups), the tensor-core lanes of rows g and g+8 read two 16-byte loads per 128 values. Scales (Float16
  [N][K/32]) and zeros (4-bit [N][K/32]) stay as they are, each row padded to whole chunks. 4.625 bits a weight on the device.
- K not a multiple of 128: the row is padded with groups of q = z = 0, s = 0 (they add nothing); the activation's tail is read with a bound.
- Q4_K: the kernel reads ggml's own blocks (round 34's ORIG layout) so that ggml's MMQ can share them for longer prompts; whether a repacked
  copy pays is measured when Q4_K is folded in.

## Integration

- An own node per product (ggml-cuda has no custom ops). Every own node cuts ggml's graph into one more part, and each part costs a CUDA graph
  launch and host checks (round 32: 193 parts made the 27B 4.5% slower at one row). So a plan with own nodes on ggml-cuda runs as one CUDA
  graph of the whole run (run_graph.cu, round 88), per plan: ggml's own graphs are switched off only for that plan's parts, not process-wide.
  Built (option `run_graph`, default on; `SKEIN_GGML_RUN_GRAPHS=0` turns it off process-wide): ggml-cuda keeps a disable flag per part's
  CUDA graph (`disable_due_to_gpu_arch`), set before each part of a captured plan. Faster or equal at every B on the 27B (AWQ: B = 1
  37.9 -> 38.5, 8 232 -> 242, 16 352 -> 366 tok/s; Q4_K_M: equal at 1 and 2, +1-2% from 4).
- Numerics: the kernel is exact for the weights and keeps a Float16 activation as it is, so it serves 'exact' and 'mixed' alike (under
  'mixed' the product takes the Q8_1 cast's source, as the Q4_1 path does at up to 8 rows).
- Off switch: plan option `awq_kernel=off` (ggml's Q4_1/Q5_0 path as before).

## Tests

Per format, every row count from 1 to 16 and both shapes forced (the option): bit-exact against the reference backend's dequantisation and
product on inputs where every product and sum is exact in Float32 (small integer activations, power-of-two scales, so any order of summation
gives the same bits); random inputs within the Float32-accumulation tolerance; odd N, K with a tail chunk, zero points and none.
compute-sanitizer memcheck and racecheck on each kernel (`tests/kernels_sanitize.sh` of the kernels branch shows the invocation here).
