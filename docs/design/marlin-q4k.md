# A Marlin-style Q4_K product for ggml-cuda (design, round 31)

Status: **not built**. This round measured the headroom and wrote the design. Building the prototype is the next step. Integration waits for the
prototype's go/no-go: no slower at B=1, and clearly faster from B=2 to 32 on the 27B's shapes. Nothing goes upstream without Frode's OK.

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
  Partial sums are added with atomicAdd on fp32, or with a second tiny reduce when the result must be deterministic (priority
  'accurate' already avoids this path).
- **Numerics.** fp16 products with fp32 accumulation: the activation is not quantised to Q8_1. That is 'exact' numerics with matmul precision
  'medium'. It is neither llama.cpp's Q8_1 integer products nor bitwise llama.cpp: a different, documented contract. The plugin offers it as
  the kernel for a Q4_K product when the activation is Float32 or Float16 and the numerics resolve to 'exact' at priority 'fastest'. Kernel
  choice stays a backend decision (autoTune measures it as one more kernel).

## Prototype and gate

1. `tools/kbench/marlin_q4k.cu`: the repack, the kernel, a reference check against ggml's dequantise-then-fp32 GEMM (max relative error
   within the 'medium' contract), and timing at B = 1, 2, 3, 4, 6, 8, 16, 32 on the 27B's two Q4_K shapes, next to ggml_mm's MMVQ and MMQ.
2. Go only if it is no slower than MMVQ at B=1 (±3%) and at least 1.3x the best now from B=2 to 32. Otherwise record the numbers here and stop.
3. On a go, integrate in the ggml plugin as a custom op (ggml_custom_4d with the kernel launched on the backend's stream) for a cast(Q4_K)
   product. Gates: the model gates with tokens identical where numerics are llama.cpp (untouched), greedy agreement where the new path runs,
   and decode at B=1/2/4/8 must not regress.

## Also measured this round: the MMVQ -> MMQ crossover (item 5)

llama.cpp #26079 adds crossover tables for Ada, Blackwell and DGX Spark only. Ampere (cc 86) keeps MMVQ up to 8, so a pin bump would change
nothing on the 3090 and was not made. ggml alone (`ggml_mm`, the env-override patch in `third_party/llama.cpp-x`, not in the pin) puts the
Q4_K crossover at B=4 (MMQ 101 µs against MMVQ 117 at B=4 and 198 at B=8). For Q8_0, MMVQ wins up to 8 except on the 248320-row head (B >= 7).
Skein now offers the crossover itself through the ggml plan option `mmq_from=<type>:<rows>`: the activation is padded to 9 rows, so ggml takes
MMQ. autoTune measures it per type. On the 3090 it chose q4_K from 6 rows through Skein's path (the padding and the activation round trip cost
about 15 µs). 27B decode at B=8: 101.3 -> 124.4 tok/s with `mmq_from=q4_K:4`.
