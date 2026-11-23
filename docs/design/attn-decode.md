# Skein's own decode attention over slot pools (design)

Status: built in round 93 (`plugins/ggml/attn_decode.cuh`, `attn_decode.cu`; option `attn_decode`, default on). Skein's own code under MIT
OR Apache-2.0, written from the definition of attention, the online-softmax rescaling (Milakov and Gimelshein, "Online normalizer
calculation for softmax") and NVIDIA's documented `mma.sync` fragment layouts as ggml's `mma.cuh` names them. No FlashAttention,
FlashInfer or vLLM source was read.

## Why

Round 92's profile of a 27B decode step at 8 rows (`runs/r92/prof/`) had attention, its caches and rope at 1.66 ms against vLLM's
0.37 ms. Two costs made it:
- The caches' slots were gathered whole before attention: about 233 us, which grows with the cache's size and not with what is filled.
- ggml's flash_attn_ext took 76 us a call at 8 rows, against 21 us for vLLM's kernel.

The step graph is static: one graph serves every context length. So the kernel cannot hand long contexts to another one. It has to be
good at every length.

## What it does

`attention_kv` with slots, on ggml-cuda, for T up to 16 tokens a row and head dimension 64, 128 or 256 (backend.cpp picks it; the other
shapes keep the gather and ggml's flash attention).

- **No gather.** Each row reads its keys and values where they sit in its slot (`sp[b] = {slot, position of its first query}`, an Int32
  input made from the slots and positions), up to its filled length. Element (slot, position, head, d) is at
  `slot * s_slot + position * s_pos + head * s_head + d`, so both cache layouts (heads first, positions first) are served.
- **GQA.** A block takes one row, one key head and up to 16 of its group's queries (query heads of that key head x T tokens). Each key
  and value row is read from memory once for the whole group.
- **Split-KV.** The key range of a row is cut into stretches. A block computes one stretch and writes its partial sums (sum of p v, the
  maximum m and the sum l, in log2 units). A second kernel folds the stretches in order. The number of stretches is
  `min(ceil(L_max / 128), about 1.5 blocks an SM over all the rows and groups)`: enough blocks to fill the GPU at few rows, no split at
  many. A formula of the SM count, measured, not a per-GPU table. A stretch beyond a row's filled length returns at once.
- **Masking**: key k is seen by the query at position p when `k < length`, `k <= p` and, with a window w, `p - k < w`.
- **Float16 pools**: the tensor cores. Four warps, each takes 16 keys a tile: S = Q K^T by `mma.sync m16n8k16`, with K read straight
  from the pool (all loads of a tile issued before the products); the softmax online in Float32; P V with V staged a warp at a time by
  `cp.async` and read with `ldmatrix.trans`. Q is staged once in shared memory.
- **Float32 pools**: the CUDA cores (one warp a key, the queries of the group in registers), the same split and fold.

## Measured (round 93, RTX 3090, `runs/r93/kbench/table.md`)

27B shape (24 query heads, 4 key heads, D 256), us, against ggml's flash_attn_ext on contiguous keys. ggml's gather is not counted: this
is its best case.

| B | 256 | 2k | 8k | 32k |
|---|---|---|---|---|
| 1 | 14.8 (ggml 9.3) | 27.1 (19.8) | 69.4 (49.3) | 190.6 (163.9) |
| 2 | 15.1 (11.1) | 33.8 (31.5) | 80.4 (88.9) | 288.4 (316.5) |
| 4 | 15.7 (12.8) | 58.1 (49.9) | 175.4 (163.7) | 634.2 (619.0) |
| 8 | 20.2 (22.1) | 96.0 (91.3) | 326.0 (320.0) | 1239 (1227) |
| 16 | 33.8 (27.7) | 171.5 (162.3) | 629 (618) | 2453 (2438) |

From 2 rows at 8k both kernels read at 830 to 930 GB/s, the memory's speed. In the model the gather is gone as well: at 8 rows the
attention group fell from 1663 to 432 us a step.

Tried and not kept: folding in the last block of a group to finish (a counter a group, no second kernel). It was slower at every size
(B = 1, 2k: 102 us against 27).

## Open

- A single short row (B = 1, 256 to 2k keys) is 5 to 7 us behind ggml's kernel: the fixed cost of the split and the fold.
- Head dimensions other than 64, 128 and 256 keep the old path.

## Tests

- `bindings/php/tests/ggml/attn_decode.phpt`: uneven lengths, a row of length 1, GQA 6:1 and 4:1, D 256/128/64, T 1 and 4, Float16 and
  Float32 pools, both layouts, a window. Within 1e-3 of the reference backend and of `attn_decode=off`.
- `tools/kbench/attn_decode.cu`: against a Float64 reference, and the timings above.
- compute-sanitizer memcheck, racecheck and synccheck: clean (`runs/r93/sanitize-attn-decode.txt`).
