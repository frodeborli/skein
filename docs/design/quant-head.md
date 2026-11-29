# The output head under greedy decoding: a 4-bit copy and the dense rows of the candidates

Status: round 98, built (`plugins/ggml/qhead.cu`, `Tr::quant_head()` in `plugins/ggml/backend.cpp`), ggml-cuda. Skein's own code under
MIT OR Apache-2.0; it reuses Skein's AWQ layout and kernels (`qmv_awq.cuh`, [quant-matvec.md](quant-matvec.md)).

## Why

One decode token of Qwen3.8-27B AWQ reads about 17 GB of weights, and at one row every product runs near the card's memory bandwidth. Of
those bytes 2.5 GB are the output head, a dense Float16 weight of 248320 x 5120 (2.86 ms of a 23.9 ms step, round 96). Greedy decoding wants
one number from it: the index of the largest value. That does not need 16 bits of every weight.

## What runs

For `argmax(matmul(x, permute(W)))` where W is a dense Float16 or BFloat16 weight with at least 32768 rows and nothing but the argmax reads
the product:

1. **A 4-bit copy of W**, made once when the plan's weights are made: per row and group of 32 values the smallest range that holds them and
   zero, in 16 steps (a Float16 step s and a 4-bit zero point): the AWQ layout, 4.625 bits a weight. The largest of the rows' means of s^2
   is kept with it.
2. **The approximate product** with Skein's AWQ kernels (the mat-vec up to 4 rows, the tensor cores to 16), and its argmax (`skein_argmax`).
3. **The candidates**: every row whose approximate value is within `quant_head_sigmas` (default 6) standard deviations of the largest. The
   deviation is that of the copy's rounding error in one value: `sqrt(max row mean of s^2 / 12) * |x|` (errors uniform within half a step,
   independent, |x|^2 spread over the groups).
4. **The candidates' dense values**: each from W's own Float16 row, summed in Float32 in a fixed order. The largest of them (the lowest index
   among equal ones) is the result.

A row with a NaN gives what the argmax of the approximate values gives (the first NaN, as before). More candidates than the buffer holds
(1024 a row) leaves the approximate argmax; this is counted.

## Contract

The result is the argmax of the dense product summed in Float32, except when the dense product's largest row is further than the bound below
the largest approximate value. At 6 deviations of one value's error that is about 4.2 deviations of the difference of two.
It differs from the argmax ggml's own Float16 product gives only by the order of the Float32 sums: two values within Float32 rounding of
each other may change places, as between any two kernels. Deterministic: the same inputs give the same index.

So it runs under the default numerics and under 'mixed' and 'auto', at the matmul precisions at which a narrow weight's product reads the
weight narrow (Float16: up to 'high'; BFloat16: 'medium'). It does not run under numerics 'llama.cpp' or 'exact', at 'highest', or when
anything else reads the product (sampling from the logits, top-k, log-probabilities): those read the dense weight as before.
Plan options: `quant_head=off`, `quant_head_sigmas=<x>`. `backend_info`'s `quant_heads` counts the argmaxes a plan runs this way.

## Measured (Qwen3.8-27B AWQ, the 3090, round 98)

- Memory: the copy is 735 MB next to the dense head's 2.5 GB (the dense head stays on the device: the candidates' rows are read from it).
- Candidates a row: 1.47 on average, 18 at most, over 2056 decode steps of 8 prompts (`tools/benchmarks/greedy_agree.php`).
- The 4-bit copy alone would have chosen another token in 35 of those 2056 steps (1.7 %); with the candidates' dense values, 0 of 2056
  differ from the argmax of every row's dense value (`SKEIN_QHEAD_CHECK=1` computes that next to it and counts; `SKEIN_QHEAD_STATS=1`
  prints the counters at exit).
- Speed: see STATUS.md, round 98.

## Not done

- More than 16 rows (the product is then made in parts of 16 rows, which the rule does not see).
- Sampling: the candidates' exact values with the approximate tail would be a different contract (the tail's probabilities move by the
  copy's error); not built.
- The dense head in host memory (only the candidates' rows are read: the mapped-table path of round 96 would do), which would give back
  about 1.8 GB of device memory.
- Fewer bits for the copy (the candidates absorb the error; a 2-bit copy would halve the remaining 0.9 ms).
