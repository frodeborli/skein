# Feature ledger

What the models in this package needed from the library, and what was decided about each need. The point of the exercise is not that the models run (they do, and match
transformers and vLLM, see the README): it is that the library has what it takes for someone to design such a model **by hand** in PHP. Loading `config.json`, a safetensors
file or an ONNX file is only a consumer that tests whether the library is complete.

Every need gets one of four decisions, in this order of preference:

1. **Compose**: write it in the existing primitives (a PHP function in this package). Runs on every backend, nothing to maintain in C.
2. **New primitive**: only if broadly useful across model families, a clean mapping to ONNX *and* StableHLO, and implementable in the reference backend. Reference implementation,
   ONNX mapping, NumPy oracle (fuzz), C API schema and tests all come with it.
3. **Named composite**: a decomposition (so that every backend runs it) plus a name and attributes by which a backend may substitute a fused kernel (`Skein\composite()`).
4. **Out of scope / too fringe**: documented here with the workaround.

Counts: **34 needs (rows 32 and 33 from round 6, 34 and 35 from round 7): 21 compose, 1 new primitive (`topk`, round 7), 6 named composites (`matmul_nbits`, `attention_kv`, `rms_norm`, `gated_delta_rule_step`, `causal_conv1d_update` and `attention_gqa`; the first five have fused kernels in onnxruntime, the fourth and fifth our own CUDA kernels), 6 out of scope or deferred.** No primitive had to be added to *run*
Llama-family models, the Qwen3.5 hybrid (gated delta-rule linear attention + gated GQA attention) and 4-bit quantised weights; `topk` was added to keep sampling on the device (and MoE routing will need it). What was added to the *libraries* is mechanism, otherwise,
not operations: `Skein\composite()` (named composites defined in PHP, ext-buffers-graph), `Buffer::fromString(..., writable)` and `Buffer::readOnly()` (ext-buffers),
the MatMulNBits translation of one named composite (ext-buffers-onnx), and a compile-time check removal for `max()` over a known non-empty dimension.

Mapping columns: the ONNX operators the primitives become on the onnxruntime backend, and the StableHLO operations they become on the iree backend (the mapping of the
*primitives* is the iree backend's; this ledger names what the composite needs of it).

## New primitive (decision 2)

| # | Need | Primitive | ONNX | StableHLO |
|---|---|---|---|---|
| 30 | The k highest values and their indices along an axis (sampling on the device, MoE routing) | `topk(x, int $k, int $axis = -1, bool $largest = true): array{values, indices}`: indices Int64, **the lower index wins ties** (a stable sort), NaN sorts as the greatest, `largest: false` gives the k lowest. Reference backend (stable merge sort), ONNX mapping, NumPy oracle in the fuzz (`np.argsort(kind="stable")`), C API schema (`BUFFERS_OP_TOPK_VALUES`, `BUFFERS_OP_TOPK_INDICES`, graph API 10) and tests | `TopK` (NaN replaced by +inf for the ordering, values read back with `GatherElements` so that NaNs and signed zeros survive; Int and Float16 types go through Float32/Int64) | `chlo.top_k` (`mhlo.topk`) for the last axis (other axes: transpose around it); `largest: false` = top_k of the negated input for signed floats and ints. `chlo.top_k` leaves the order of ties unspecified, so a compiler lowering that wants the lower index first must use a stable `sort` of (key, iota) pairs and a slice |

## Compose (decision 1)

| # | Need | Written as | ONNX | StableHLO |
|---|---|---|---|---|
| 1 | Embedding lookup | `take(table, ids)`; on the host, `Weights::row()` reads one row of the mapped table (a table of gigabytes must not be cast or copied per step) | Gather | gather / dynamic_slice |
| 2 | RMSNorm (Llama and Qwen `1 + w` conventions), LayerNorm | `rms_norm`, `layer_norm`: `mean` = `sum / n`, `rsqrt` = `reciprocal(sqrt)`, statistics in Float32 | ReduceSum, Mul, Sqrt, Reciprocal (ORT could fuse to SimplifiedLayerNormalization: candidate, see below) | reduce, multiply, sqrt, divide |
| 3 | SiLU, GELU (erf and tanh forms), softplus | `silu`, `gelu`, `softplus` (`max(x,0) + log(1 + exp(-abs(x)))`, stable) | Sigmoid, Erf, Tanh, Exp, Log | logistic, erf, tanh, exponential, log |
| 4 | softmax, log-softmax | `softmax`, `log_softmax` (max, exp, sum, divide, in Float32) | ReduceMax, Exp, ReduceSum, Div | reduce, exponential, divide |
| 5 | argmax | `argmax`: `equal(x, max(x))`, `where` on an Int32 index, `min`; **Int32 because a 64-bit integer max is not available in onnxruntime** (it is wrong for some values). Not a primitive: one reduction with a mask is as good, and the result is the *first* maximum like NumPy | Equal, Where, ReduceMax | compare, select, reduce |
| 6 | abs, min, minimum, mean, log1p, rsqrt | one-liners over `maximum`, `neg`, `sum`, `log`, `reciprocal`, `sqrt` | Max, Neg, ReduceSum, ... | maximum, negate, ... |
| 7 | Rotary embeddings: full and **partial** (Qwen3.5 rotates 64 of 256 features), rotate-half layout | `rope_inv_freq`, `rope_cos_sin`, `rotate_half`, `apply_rope` (`slice`, `concat`, `sin`, `cos`; angles in Float32) | Slice, Concat, Sin, Cos, Mul | slice, concatenate, sine, cosine |
| 8 | Multimodal rotary (mrope, interleaved sections) | Text only: the three position components are equal, so mrope *is* the ordinary rotary embedding and the interleaving does not matter. A model with images needs the three components: `slice` with a stride and `concat` express it, nothing new | same | same |
| 10 | Output gate and QK-norm of Qwen3.5 attention | `sigmoid(gate) * out`, `rms_norm` on the head dimension | Sigmoid, Mul | same |
| 11 | KV cache with a fixed shape | `cache_set`: `where(equal(iota, position), new, cache)`. The alternative, `update_slice` with a run-time start, exists; the masked write has a much simpler translation (no shape computations, so CUDA graphs can replay it) and the same cost at the cache sizes that matter | Where, Equal, Range | select, compare, iota |
| 12 | Causal depthwise convolution (kernel 4) with state | `concat([state, x])`, multiply by the taps, `sum` over the window, `slice` for the new state. No convolution primitive: a depthwise conv of 4 taps is four multiplies | Concat, Mul, ReduceSum, Slice | same (a `convolution` primitive would only map to `convolution`) |
| 13 | Gated delta rule, one token (the recurrent form) | outer products by broadcasting, `sum` over the key axis: `S = S*exp(g); d = (v - sum(S*k)) * beta; S += k (x) d; o = sum(S*q)`. The state is Float32, [Hv, Dk, Dv] | Mul, ReduceSum, Exp, Add | same |
| 14 | `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`, l2-normalised q and k, head repeat | `softplus`, `l2_normalize`, `repeat_interleave` (`reshape`, `broadcast_to`) | | |
| 15 | Gated RMSNorm of the linear attention (`norm(x) * w * silu(z)`) | `rms_norm`, `silu` | | |
| 16 | Tied input and output embeddings | the same Tensor is an operand twice | | |
| 17 | Weights in another dtype than the computation (bf16 checkpoints) | `cast`. **Not left in the graph**: onnxruntime does not fold a cast of a mapped (external) constant, so it ran at every step (for a 2.5 GB embedding table: 0.8 s per token). `Weights::converted()` casts once, at load, into a read-only buffer (`Buffer::readOnly()`) | Cast | convert |
| 18 | Causal mask, position masks | `tril_mask`, `iota` + `less` | Range, Less | iota, compare |
| 19 | Sliding-window attention, other mask patterns | masks of `less`/`greater` and `where`: composes; not needed by these models | | |
| 20 | Dequantisation of block-quantised weights (the decomposition of the named composite below) | `cast` of the UInt4 tensors, subtract the zero point, multiply by the scale (`dequantize_nbits`) | (not on onnxruntime: it has no 4-bit element types here; it uses the fused kernel) | convert, subtract, multiply |
| 21 | Zero points of compressed-tensors (Int32, eight rows to an integer) as a UInt4 [N, K/block] tensor | `repack_zero_points`: `remainder(floor_divide(z, 16^r), 16)` per nibble, `concat`, `reshape`, once at load | | |

## Speculative decoding with the model's MTP head (round 6)

| # | Need | Decision | ONNX | StableHLO |
|---|---|---|---|---|
| 33 | Draft k tokens with the checkpoint's multi-token-prediction layer, verify them in one pass of the model over k + 1 positions, keep the longest agreeing prefix, roll the states back to it | **Compose**: `Qwen3_5::speculative(maxLen, k)` is one graph per round (fixed shapes, replayed from a CUDA graph): the model over k + 1 tokens, `topk(.., 1)` per position (argmax with the same ties, row 30), the accepted count as a product and sum of `equal`s, the MTP layer (a full attention layer, `attention_kv`, row 31) over the k + 1 rows and then k - 1 single steps. **Rollback** without snapshots: the key/value caches only by their length (later rounds write over what followed), the linear attention states by running the chunked delta rule (the next section) again with `g = 0, beta = 0` for the rejected tokens (such a token leaves the state as it is), and the convolution state by a `take` of the window at the accepted position. No new primitive. **Identity**: the tokens are those of plain greedy decoding except at fp16 ties (the two highest logits within two Float16 steps), where the batched verification may round the other way; `Skein\models\greedy_agrees()` checks exactly that. 27B: k = 3, 56 tokens/s against 31.4 | Equal, Mul, Add, Where, TopK, Gather | compare, select, gather |

## Parallel prompt processing (the chunked delta rule)

The decode step takes one token. The prompt can go through the model in chunks of tokens (`$model->prefill($maxLen, $chunk)`, `Generator` option `prefillChunk`), which needs, for
the linear attention layers: a cumulative sum over the chunk (**compose**: `matmul` with a triangular matrix of ones), the inverse of a unit lower-triangular matrix (**compose**:
the Neumann series `(I + N)(I + N^2)(I + N^4)...`, ceil(log2 T) matmuls of T x T matrices, because `N` is nilpotent), causal masks (**compose**), a causal convolution (**compose**:
the taps as shifted slices) and, for the full attention layers, a cache write of T tokens (**compose**: `cache_set_chunk`, a product with a one-hot matrix). All of it exists as
`gated_delta_rule_chunk()` and the chunk paths of the builders; no scan or loop primitive was needed or added (decision 1). The prompt is split into whole chunks plus single
steps, so the graph shapes stay static. Verified: the chunked delta rule equals the token-by-token recurrence (`tests/FunctionsTest.php`), prefilled tiny models give transformers' logits on both backends,
and Qwen3.5-0.8B gives the same tokens with and without it. Cost: a second graph is a second session, so a GPU holds the weights twice (not used for the 27B run).

## Named composite (decision 3)

| # | Need | Why not just compose | Name and layout | ONNX | StableHLO |
|---|---|---|---|---|---|
| 9 | Grouped-query attention, causal mask, Float32 scores | The decomposition is complete (the query heads of a group are a batch dimension of `matmul`; the K and V heads are not repeated; mask by `where(mask, s, -inf)`). It is a *named* composite (`attention_gqa`); the models use the next row, which includes the cache write, so that a fused kernel can keep the cache in place. `attention_gqa` itself has no fused kernel | `attention_gqa(q, k, v, mask?)`, attributes scale, compute dtype | MatMul, Where, Softmax parts (candidate: GroupQueryAttention) | dot_general, select (candidate: a fused attention custom call) |
| 31 | Attention over a key/value cache, cache write included (one decode or prefill step of a full attention layer) | `where(equal(iota, pos), new, cache)` computes the whole cache at every step, and the whole length of the cache is attended to (9.7 tokens/s at 16K context on the 27B). The write is part of the composite so that a backend can do it in place and attend only to the filled part | `attention_kv(q, k, v, kCache, vCache, position, heads, kvHeads)`: q [B,T,Hq*D], k and v [B,T,Hk*D] (rotary done), caches [B,Hk,MAX,D], position Int64 [1]; returns [out [B,T,Hq*D], key cache, value cache]. Decomposition: `update_slice` at the device-side position + masked `attention_gqa`. **A cache output written over its input cache is updated in place; positions at and beyond position+T of a cache that is not written in place are unspecified (nothing reads them).** The Generator does not ping-pong the key/value caches (`inPlaceStates()`) | `GroupQueryAttention` (com.microsoft) with one shared past/present buffer, `seqlens_k = position + T - 1`, `total_sequence_length = MAX`, `do_rotary = 0` (FlashAttention on CUDA, CUDA-graph compatible) | `dynamic_update_slice` (in place after buffer donation) + dot_general / softmax; a fused attention custom call is the candidate |
| 22 | 4-bit block-quantised matrix product (AWQ / GPTQ checkpoints in compressed-tensors format) | The decomposition (dequantise, then `matmul`) materialises the dense weights at every step: 54 GB for a 27B model. Only a fused kernel keeps the weights in 4 bits | `matmul_nbits(x, B, scales, zeros, N, K, block)`; B UInt4 [N, K], scales [N, K/block], zeros UInt4 [N, K/block] (the packed integers of the checkpoint are used **in place**, a UInt4 view of the mapped file; the bytes are the ones MatMulNBits takes) | `MatMulNBits` (com.microsoft), ORT CPU and CUDA | decomposition (and, shift, convert, multiply, dot_general); a compiler can fuse the dequantisation into the dot |

| 32 | RMSNorm as one kernel (round 6: the profile of a 27B decode step on the 3090 had about 210 norms of about nine kernels each) | The decomposition (row 2) is exact and stays the definition; a GPU step of the 27B is 35.6 ms with 6,762 kernels, 6,000 of them small (elementwise, reductions, casts) | `rms_norm(x, w, eps, offset, castBeforeScale)` is the composite `rms_norm` (attributes `eps`, `offset`, `cast_before_scale`; operands x and the optional weight), decomposition `rms_norm_decomposed()`. `SKEIN_NO_FUSED_NORM=1` turns it off | `SimplifiedLayerNormalization` (axis -1, `stash_type` 1) on x in Float32 with the scale `1 + w` (or `w`) in Float32, then a cast to the dtype of x: the arithmetic of the decomposition. The Llama form normalises by ones, casts, and multiplies in the dtype of x. **Measured**: 27B direct decode 29.8 -> 31.5 tokens/s, the tokens identical; the Qwen forms equal the decomposition exactly, the Llama form in Float16 within 2 ulp (tests/FunctionsTest.php) | the decomposition |

| 34 | One decode step of the gated delta rule with the gated RMSNorm of its output as one kernel (round 7: the 48 linear attention layers of the 27B were most of the 5,100 kernels of a step) | The decomposition (rows 13-15: the recurrence by broadcasting and sums, l2 norms, the head repeat, rms_norm, silu) is about forty small kernels per layer; ONNX Runtime has no operator for it | `gated_delta_rule_decode(q, k, v, g, beta, state, normWeight, z, eps, l2)`: q, k with the key heads (repeated by the kernel), v and z [B, Hv, dv], the state Float32; returns [y in the dtype of q, the new state]. Composite `gated_delta_rule_step` (attributes `scale`, `eps`, `l2`, `gated`). `SKEIN_NO_FUSED_DELTA_RULE=1` turns it off | **Our own operator**: `skein.GatedDeltaRuleStepF16/F32` of the onnxruntime plugin (plugins/onnxruntime/ops.c, kernels/gdr.cu): a CUDA kernel (one block per head, one thread per value column, the l2 norms, decay, delta update, output and gated norm in one pass; built with nvcc into the plugin) on the CUDA provider, C loops with the same arithmetic on the CPU provider. Equal to the decomposition within 1e-6 (Float32) and one Float16 step (tests/FunctionsTest.php). **Measured**: 27B 31.5 -> 36.1 tokens/s, 256 tokens identical; Qwen3.5-0.8B 187.5 -> 224 tokens/s, identical | the decomposition |

| 35 | The decode step of the short causal convolution (Mamba, gated DeltaNet), and the gates of the gated delta rule (round 7) | The decomposition (row 12: concat, a slice and a product per tap, sums, silu; softplus with NaN propagation, exp, sigmoid) is about 35 small kernels per linear attention layer | `causal_conv1d_update(x, state, w, silu)` -> [y, new state]: composite `causal_conv1d_update`. `gated_delta_rule_decode(..., rawGates: [a, b, A_log, dt_bias])`: the composite of row 34 with 10 operands, the gates `g = -exp(A_log) softplus(a + dt_bias)`, `beta = sigmoid(b)` computed by the kernel. `SKEIN_NO_FUSED_CONV=1` turns the convolution off | `skein.CausalConv1dUpdateF16/F32` (CUDA: a thread per channel; each product and partial sum rounded to the dtype as the decomposition does, and silu in Float16 as ONNX Runtime's own kernel computes it, so the tokens stay the same as with ONNX Runtime running the decomposition); the gates inside `skein.GatedDeltaRuleStep` (attribute `raw`). **Measured**: 27B 36.1 -> 38.8 tokens/s, 256 tokens identical; Qwen3.5-0.8B 224 -> 266 tokens/s, 128 tokens identical | the decomposition |

Candidates for the same treatment, **deferred** (measured or estimated, performance only; the decompositions are correct and tested):

* Residual add + RMSNorm -> `SkipSimplifiedLayerNormalization`: its scale is in the dtype of x (Float16), not Float32: `1 + w` rounded to Float16 changes the result, so it would not be token-identical; the saving is about 128 kernels (add, two casts) per step.
* Rotary -> `RotaryEmbedding`, or rotary inside `GroupQueryAttention` (`do_rotary`): 16 of the 64 layers of the 27B have full attention; a few dozen small kernels per step.
* The chunked delta rule (prefill and the verification of speculative decoding) as a kernel: still the decomposition.

## Out of scope or deferred (decision 4)

| # | Need | Decision and workaround |
|---|---|---|
| 23 | Sampling: temperature, top-k, top-p | With the `Generator` option `sampleK` the graph picks the K highest logits with `topk` (row 30) and only K values and K token ids leave the device (the full logits are not read: 250000 floats at about 100 ms per token before); `Sampler::sampleCandidates()` applies temperature, top-k and top-p to the K candidates in PHP, greedy is `indices[0]`. Sampling is then limited to the K most likely tokens. Without the option, `Sampler` works on the full logits as before |
| 24 | MoE routing (Qwen3.5-MoE, Mixtral) | needs `topk` (now a primitive) and a gather of expert weights: the gather part is deferred |
| 25 | Random numbers in the graph (dropout, Gumbel sampling) | Inference only. Noise is an input |
| 26 | The vision tower | Ignored by the loader (text only); never read from the files. The multi-token-prediction head (`mtp.*`) is used since round 6: row 33 |
| 27 | AutoAWQ GEMM and GPTQ checkpoint layouts, 8-bit, FP8 and other quantisation formats | Only compressed-tensors `pack-quantized` 4-bit is implemented (the format of the checkpoint available here). The AutoAWQ layout (`qweight [K, N/8]`, nibble order 0 2 4 6 1 3 5 7) needs a repack into the MatMulNBits layout, like the zero points; no checkpoint to verify it against |
| 28 | Tokenizers other than byte-level BPE (WordPiece, Unigram, byte fallback), chat templates (Jinja) | `Tokenizer` refuses what it does not know. Chat prompts are written by hand (`<|im_start|>user ...`); a Jinja engine is not part of a tensor library |
| 29 | Calling back into PHP from inside a graph (`callback()`) | Not available (stage 2 of the graph layer). Everything above is expressed without it; custom operations would be named composites with a PHP decomposition |
