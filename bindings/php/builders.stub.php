<?php // SPDX-License-Identifier: MIT OR Apache-2.0

/*
 * The builders of the operation classes (not part of the PHP API: nothing registers these functions). Each declaration is the signature of a
 * class's constructor: tools/gen-ops.php reads them (and their docblocks: the doc of an operation whose table entry has none) and writes the
 * classes into ops.stub.php; the C function of the same name (zif_Skein_<name>, fn.c) builds the node in the constructor's call. A builder
 * gives one Expression, a list of them (an operation of several results, in the table's order), or for control flow the groups of its
 * results keyed as the caller's arrays (['carries' => [...], 'values' => [...]]).
 */

namespace Skein;

/** Shapes ($shape of Reshape, BroadcastTo, Full) may contain 0-d integer Tensors or Expressions (for example $x->shape[0]): resolved when computing. */
function reshape(\Buffers\TensorAggregate|int|float|bool $x, array $shape): Expression {}
function permute(\Buffers\TensorAggregate|int|float|bool $x, array $axes): Expression {}
function broadcast_to(\Buffers\TensorAggregate|int|float|bool $x, array $shape): Expression {}
function slice(\Buffers\TensorAggregate|int|float|bool $x, array $ranges): Expression {}
function pad(\Buffers\TensorAggregate|int|float|bool $x, array $widths, int|float|bool $value = 0): Expression {}
function flip(\Buffers\TensorAggregate|int|float|bool $x, int|array|null $axis = null): Expression {}
/** $start: the position of the region, one int or 0-d integer Tensor/Expression per axis */
function update_slice(\Buffers\TensorAggregate|int|float|bool $x, \Buffers\TensorAggregate|int|float|bool $values, array $start): Expression {}

function neg(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function exp(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function log(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function sqrt(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function sin(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function reciprocal(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
/** cos, tanh, erf and sigmoid (1 / (1 + exp(-x))) are defined for real floating point types only. */
function cos(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function tanh(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function erf(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
function sigmoid(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
/** Joins tensors along an existing axis. The dtype is the promotion of all operands; the other dimensions must agree. At least one tensor (no scalars). */
function concat(array $tensors, int $axis = 0): Expression {}

function add(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function sub(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function mul(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
/** True division: the result is always floating point (or complex). */
function div(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function pow(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function maximum(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function less(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function equal(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function floor_divide(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
/** The remainder of floor division: the sign of the divisor (Python's %, NumPy's remainder); an integer divisor of 0 gives 0. PHP's % is Fmod. */
function remainder(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
/**
 * The remainder of truncated division: the sign of the dividend (PHP's %, C's fmod, PyTorch's fmod); exact for floats. An integer divisor of 0 is a
 * DivisionByZeroError ("Modulo by zero") when computed.
 */
function fmod(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function bitwise_and(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function bitwise_or(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function bitwise_xor(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function bitwise_left_shift(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function bitwise_right_shift(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
function where(\Buffers\TensorAggregate|int|float|bool $cond, \Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b): Expression {}
/**
 * $x as $dtype. $dtype 'q8_1': $x quantised as llama.cpp quantises the activation of its integer products, blocks of 32 along the last axis (whole
 * blocks), d = max|x| / 127 (Float16), q = round(x * (1 / d)) half away from zero (quantize_row_q8_1_ref, bit for bit, of x as Float32). Like a
 * Quantized tensor, the result is read by a Cast only: new Cast(new Cast($x, 'q8_1'), DType::Float32) is q * d. Kernels that multiply it by a
 * block-quantised weight with integer dot products (ggml-cuda's MMVQ, ggml-cpu's vec_dot; on ggml the quantisation itself is the device's
 * quantiser) may round a q the other way where x / d is within a few ulps of a half-integer (their division or reciprocal rounds differently),
 * and sum in their own order: relative 1e-3 of the largest result.
 */
function cast(\Buffers\TensorAggregate|int|float|bool $x, \Buffers\DType|string $dtype): Expression {}

/** $x's bytes read as $dtype, of the same size: the bits kept, not the value (integers and floating point of whole bytes; not Bool, complex or packed dtypes). */
function bitcast(\Buffers\TensorAggregate|int|float|bool $x, \Buffers\DType $dtype): Expression {}
/** The real part of a complex tensor in its component dtype (Complex64: Float32); a real floating point tensor is its own real part (torch.real). */
function real(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
/** The imaginary part of a complex tensor in its component dtype (Complex64: Float32) (torch.imag). */
function imag(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
/** re + i im (torch.complex): two real floating point tensors of one shape or broadcast, the complex dtype of their promotion (Float32: Complex64, Float64: Complex128). The gradients of complex values follow torch's convention (the conjugate Wirtinger derivative). */
function complex(\Buffers\TensorAggregate|int|float|bool $re, \Buffers\TensorAggregate|int|float|bool $im): Expression {}

/** $axis: an int, a list of ints, or null for all axes. Integer and Bool sums accumulate in Int64 (UInt64 for unsigned types). */
function sum(\Buffers\TensorAggregate|int|float|bool $x, int|array|null $axis = null, bool $keepdims = false): Expression {}
function max(\Buffers\TensorAggregate|int|float|bool $x, int|array|null $axis = null, bool $keepdims = false): Expression {}
function prod(\Buffers\TensorAggregate|int|float|bool $x, int|array|null $axis = null, bool $keepdims = false): Expression {}
/**
 * The matrix product (NumPy's matmul: batch axes broadcast, vectors as one row or column). $precision: of a Float32 x Float32 product, PyTorch's
 * levels: 'highest' (Float32), 'high' (TF32 or BFloat16x3: at least TF32's accuracy), 'medium' (BFloat16 inputs, Float32 accumulation); null: the
 * recipe's (Project::add(matmulPrecision: ...)), the project's (new Project(matmulPrecision: ...)), else what prefer implies ('medium' under 'speed'). The tolerances: op_schema('matmul').
 */
function matmul(\Buffers\TensorAggregate|int|float|bool $a, \Buffers\TensorAggregate|int|float|bool $b, ?string $precision = null): Expression {}
function take(\Buffers\TensorAggregate|int|float|bool $x, \Buffers\TensorAggregate|int|float|bool $indices, int $axis = 0): Expression {}
function full(array $shape, int|float|bool $value, ?\Buffers\DType $dtype = null): Expression {}
function arange(int|float|\Buffers\TensorAggregate $start, int|float|\Buffers\TensorAggregate|null $stop = null, int|float|\Buffers\TensorAggregate $step = 1, ?\Buffers\DType $dtype = null): Expression {}
function contiguous(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
/**
 * The $k largest ($largest = false: smallest) elements along $axis, in order. Ties are broken by the lower index, as a stable sort does; a NaN
 * counts as greater than every number (the largest are NaNs first, the smallest end with them). Defined for integer and real floating point tensors; $k must not exceed the size of the axis.
 * One node of two results: the object is the values ($topk->values is itself), $topk->indices their positions (Int64), in the same order; every
 * backend computes both with one sort. Gradients flow through the values.
 */
function topk(\Buffers\TensorAggregate|int|float|bool $x, int $k, int $axis = -1, bool $largest = true): array {}

/** $x with $updates added at the positions $indices along $axis (functional; duplicate indices accumulate; negative indices count from the end). $updates has the shape of new Take($x, $indices, $axis). The gradient of Take. */
function scatter_add(\Buffers\TensorAggregate|int|float|bool $x, \Buffers\TensorAggregate|int|float|bool $indices, \Buffers\TensorAggregate|int|float|bool $updates, int $axis = 0): Expression {}
/** $x with each position that $indices reach along $axis set to the largest of the $updates there ($x's own value does not take part, as torch's scatter_reduce amax with include_self=False; NaN wins); the other positions as in $x. $updates has the shape of new Take($x, $indices, $axis). */
function scatter_max(\Buffers\TensorAggregate|int|float|bool $x, \Buffers\TensorAggregate|int|float|bool $indices, \Buffers\TensorAggregate|int|float|bool $updates, int $axis = 0): Expression {}
/** $x with each position that $indices reach along $axis set to the smallest of the $updates there ($x's own value does not take part, as torch's scatter_reduce amin with include_self=False; NaN wins); the other positions as in $x. $updates has the shape of new Take($x, $indices, $axis). */
function scatter_min(\Buffers\TensorAggregate|int|float|bool $x, \Buffers\TensorAggregate|int|float|bool $indices, \Buffers\TensorAggregate|int|float|bool $updates, int $axis = 0): Expression {}
/** The dimensions of $x as a 1-D Int64 Expression (the rank must be known). */
function shape_of(\Buffers\TensorAggregate|int|float|bool $x): Expression {}
/** dimension $axis of $x as a 0-d Int64 Expression: its size when it is known, else resolved when computing (a symbolic dimension: $x->shape[$axis] gives one) */
function dim(\Buffers\TensorAggregate $x, int $axis): Expression {}
/** a scalar as an Expression of its own: weak, it takes the dtype of the values it meets (the operands of $x + 1 hold one) */
function constant(int|float|bool $value): Expression {}
/*
 * The named operations: each is defined by its decomposition into the primitives above (which the reference backend runs, and every backend
 * that does not claim the operation); a backend that claims one runs a kernel of its own within the operation's numerical contract
 * (Skein\op_schema()). Project::placement() and the "decomposed" entries of a backend's plan say which ran how; requireKernels: true (new Project(), add())
 * makes a decomposition an error.
 */
/** x * rsqrt(mean(x^2 over the last axis) + eps) * w (offset: 1 + w): statistics in Float32, the result in the dtype of x; castBeforeScale: rounded to that dtype before the weight (Llama) */
function rms_norm(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate|null $weight = null, float $eps = 1e-6, bool $offset = false, bool $castBeforeScale = false): Expression {}
/** layer normalisation over the last axis, statistics in Float32 */
function layer_norm(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate|null $weight = null, \Buffers\TensorAggregate|null $bias = null, float $eps = 1e-5): Expression {}
/**
 * The 2-d convolution of $x [N, C, H, W] with $weight [O, C / $groups, KH, KW], plus $bias [O] (torch.nn.functional.conv2d: a cross-correlation,
 * zeros as padding on both sides): [N, O, Ho, Wo]. $stride, $padding and $dilation: one int for both axes, or [height, width]. Its products
 * are matrix products at the matmul precision in force (Project's matmulPrecision): a kernel may round its operands as that level allows
 */
function conv2d(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate $weight, \Buffers\TensorAggregate|null $bias = null, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1, int $groups = 1): Expression {}
/**
 * Group normalisation of $x [N, C, ...] (torch.nn.functional.group_norm): the channels in $groups groups, each sample's group normalised with its
 * own mean and variance (no running statistics), times $weight, plus $bias ([C] each); statistics in Float32, the result in the dtype of x
 */
function group_norm(\Buffers\TensorAggregate $x, int $groups, \Buffers\TensorAggregate|null $weight = null, \Buffers\TensorAggregate|null $bias = null, float $eps = 1e-5): Expression {}
/** softmax along $axis, in Float32 (Float64 for Float64), the result in the dtype of x */
function softmax(\Buffers\TensorAggregate $x, int $axis = -1): Expression {}
/**
 * the cross-entropy of the logits $input [..., V] against the class indices $target [...] (torch.nn.functional.cross_entropy(input, target)): -log_softmax(input)[target], stable, in
 * Float32 (Float64 for Float64); $reduction 'mean' (a scalar), 'sum' (a scalar) or 'none' (the shape of $target); a target equal to $ignoreIndex (padding)
 * counts 0 and is left out of the mean. A named operation (a backend's kernel: ggml's, for 'mean' of [N, V] without ignoreIndex) whose gradient is cross_entropy_grad
 */
function cross_entropy(\Buffers\TensorAggregate $input, \Buffers\TensorAggregate $target, string $reduction = 'mean', ?int $ignoreIndex = null): Expression {}
/** x * sigmoid(x) */
function silu(\Buffers\TensorAggregate $x): Expression {}
/** 0.5 x (1 + erf(x / sqrt 2)); $approximate: the tanh form */
function gelu(\Buffers\TensorAggregate $x, bool $approximate = false): Expression {}
/** log(1 + exp(x)) */
function softplus(\Buffers\TensorAggregate $x): Expression {}
/**
 * $x limited to [$min, $max] (torch.clamp; a null limit: none on that side). NaN stays NaN; an integer $x takes the limits rounded inwards;
 * $min above $max is a ValueError. For limits that are tensors: Maximum and Minimum
 */
function clamp(\Buffers\TensorAggregate|int|float $x, int|float|null $min = null, int|float|null $max = null): Expression {}
/**
 * rotary position embedding of the first $rotaryDim features (0: all) of x [.., T, D] at integer $positions (broadcastable against x without its last axis, e.g. [T]):
 * frequencies 1 / $theta^(2i / rotaryDim) (Float32), divided by $scaling['freq_factors'] (Float32 [rotaryDim / 2]: Llama 3's rope_freqs, LongRoPE's short or long
 * factors), angles position * frequency, cos and sin times $scaling['attn_factor'] (LongRoPE's magnitude scale, default 1), then RopeTables: the halves rotated, or
 * the pairs ($interleaved). Kernels may compute the angles themselves within the contract (Skein\op_schema('rope'))
 */
function rope(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate $positions, float $theta, int $rotaryDim = 0, bool $interleaved = false, array $scaling = []): Expression {}
/** rotary position embedding with given tables (custom position schemes): x cos + rotate(x) sin over the first $rotaryDim features (0: all), rotate = [-x2, x1] of the halves (or of the pairs, $interleaved); $cos, $sin: $rotaryDim features, broadcastable */
function rope_tables(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate $cos, \Buffers\TensorAggregate $sin, int $rotaryDim = 0, bool $interleaved = false): Expression {}
/** softmax(q k^T * scale, masked) v: q [B, Hq, Tq, D], k [B, Hk, S, D], v [B, Hk, S, Dv] (grouped heads); $masked Bool [Tq, S] or [B, 1, Tq, S], true where a query may NOT look at a key (PyTorch's boolean attn_mask; a padding key: true); scale default 1 / sqrt(D); $causal: query i sees only the keys j <= i + S - Tq (with $masked too: either masks) */
function attention(\Buffers\TensorAggregate $q, \Buffers\TensorAggregate $k, \Buffers\TensorAggregate $v, \Buffers\TensorAggregate|null $masked = null, ?float $scale = null, bool $causal = false, float $softcap = 0.0, \Buffers\TensorAggregate|null $sinks = null): Expression {}
/**
 * causal attention over a key/value cache [B, Hk, MAX, D] with the new keys and values (q, k, v [B, T, H*D]) written at $position (Int64 [1]): [output [B, T, Hq*D], key cache, value cache];
 * $window > 0: the token at p sees the keys p - $window + 1 .. p only; $cacheLayout "heads" ([B, Hk, MAX, D]) or "positions" ([B, MAX, Hk, D]: a position's keys of all heads together,
 * llama.cpp's): a layout of the state, the same meaning. With $slots (Int64 [B]): the caches are slot pools [S, Hk, MAX, D] (or [S, MAX, Hk, D]), $position is per row (Int64 [B]),
 * and row b reads and writes the cache in slot $slots[b] (distinct slots); the results are the pools. $sinks (Float32 [heads]): a sink logit per query head (gpt-oss): a key of that
 * score and a zero value in every softmax, so that a head's weights over the real keys sum to less than 1. With $starts (Int64 [S + 1], with $slots):
 * a flat token batch (FlashAttention's varlen): q, k, v [1, N, ..] hold every sequence's tokens one after another, sequence s the tokens $starts[s]
 * .. $starts[s + 1] - 1, from position $position[s] in slot $slots[s] (Int64 [S] each); a sequence of no tokens changes nothing
 */
function attention_kv(\Buffers\TensorAggregate $q, \Buffers\TensorAggregate $k, \Buffers\TensorAggregate $v, \Buffers\TensorAggregate $kCache, \Buffers\TensorAggregate $vCache, \Buffers\TensorAggregate $position, int $heads, int $kvHeads, ?float $scale = null, int $window = 0, string $cacheLayout = 'heads', \Buffers\TensorAggregate|null $slots = null, float $softcap = 0.0, \Buffers\TensorAggregate|null $sinks = null, \Buffers\TensorAggregate|null $starts = null): array {}
/** $pool [S, ...] with row $indices[b] replaced by $rows[b] ([B, ...]) for every b: the state of B sequences written into their slots of a pool (indices distinct, in 0 .. S-1) */
function set_rows(\Buffers\TensorAggregate $pool, \Buffers\TensorAggregate $indices, \Buffers\TensorAggregate $rows): Expression {}
/** the gated delta rule over T tokens: q, k [B, T, Hk, dk], v [B, T, Hv, dv], g (log decay) and beta [B, T, Hv], the state [B, Hv, dk, dv]: [o [B, T, Hv, dv], the new state], Float32 (Float64 when q is); $l2: q and k l2-normalised; scale default 1 / sqrt(dk). With $starts (Int64 [S + 1]): a flat token batch, q .. beta [1, N, ..] every sequence's tokens one after another (sequence s the tokens $starts[s] .. $starts[s + 1] - 1), the states [S, Hv, dk, dv] one per sequence */
function gated_delta_rule(\Buffers\TensorAggregate $q, \Buffers\TensorAggregate $k, \Buffers\TensorAggregate $v, \Buffers\TensorAggregate $g, \Buffers\TensorAggregate $beta, \Buffers\TensorAggregate $state, ?float $scale = null, bool $l2 = true, \Buffers\TensorAggregate|null $starts = null): array {}
/**
 * $x itself, laid out over a device mesh for SPMD partitioning: $axes lists, per dimension, the mesh axis it is split along (0, 1, ...) or null (whole on every
 * device). On an input: how the input is split over the devices; inside a graph: a sharding constraint; on an output: how it comes back. The mesh is the
 * backend's (pjrt: the option 'mesh', e.g. '4' or '2x2'); other backends compute $x
 */
function shard(\Buffers\TensorAggregate $x, array $axes): Expression {}
/**
 * Random bits: Philox4x32-10 (Random123) of $seed and the counter $offset (ints or 0-d integer Tensors/Expressions: graph inputs, so a
 * training loop moves them without a new plan), UInt32 of $shape; element 4j+i is word i of block $offset+j. The same bits on every
 * backend that runs integer arithmetic (reference, pjrt; not ggml). skein-std's RandomUniform, RandomNormal and Skein\train\Rng build on it
 */
function philox(\Buffers\TensorAggregate|int $seed, \Buffers\TensorAggregate|int $offset, array $shape): Expression {}
/** one AdamW update (torch.optim.AdamW's, no amsgrad) of the parameter $p with the gradient $g and the moments $m, $v at step $t (1, 2, ...): [p, m, v]; a named operation (ggml: its optimizer step kernel). The hyperparameters: floats (attributes: part of the compiled plan) or, all five, 0-d Tensors/Expressions (values of the run: a schedule changes them without a new plan) */
function adamw(\Buffers\TensorAggregate $p, \Buffers\TensorAggregate $g, \Buffers\TensorAggregate $m, \Buffers\TensorAggregate $v, \Buffers\TensorAggregate $t, float|\Buffers\TensorAggregate $lr = 1e-3, float|\Buffers\TensorAggregate $beta1 = 0.9, float|\Buffers\TensorAggregate $beta2 = 0.999, float|\Buffers\TensorAggregate $eps = 1e-8, float|\Buffers\TensorAggregate $weightDecay = 1e-2): array {}
/** a short causal depthwise convolution over T tokens: x [B, T, C], the state [B, C, K-1], the taps [C, K]: [y [B, T, C] (through silu with $silu), the new state]. With $starts (Int64 [S + 1]): a flat token batch, x [1, N, C] every sequence's tokens one after another, the states [S, C, K-1] one per sequence */
function causal_conv1d(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate $state, \Buffers\TensorAggregate $weight, bool $silu = false, \Buffers\TensorAggregate|null $starts = null): array {}
/** the Mamba2 state space recurrence over T tokens: x [B, T, H, P], $dt [B, T, H] (before the softplus), $a [H] (negative), $b and $c [B, T, G, N], the $state [B, H, P, N]: [y [B, T, H, P], the new state]; a named operation (ggml: ssm_scan). With $starts (Int64 [S + 1]): a flat token batch, x .. c [1, N, ..] every sequence's tokens one after another, the states [S, H, P, N] one per sequence */
function ssm_scan(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate $dt, \Buffers\TensorAggregate $a, \Buffers\TensorAggregate $b, \Buffers\TensorAggregate $c, \Buffers\TensorAggregate $state, \Buffers\TensorAggregate|null $starts = null): array {}
/** x [.., K] times the transpose of a 4-bit block-quantised weight: B UInt4 [N, K], scales [N, K/block], zero points UInt4 [N, K/block] or null (8) */
function matmul_nbits(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate $b, \Buffers\TensorAggregate $scales, \Buffers\TensorAggregate|null $zeros, int $n, int $k, int $blockSize = 32): Expression {}
/*
 * The gradient operations: what grad() writes for attention, rms_norm (with a weight), softmax, silu, rope and cross_entropy (a backend's backward
 * kernel where it has one, else the gradient of the decomposition: their definition). $dy is the gradient of the forward operation's result; the
 * other arguments are the forward operation's.
 */
/** the gradients of Attention for $dy, the gradient of its result: [dq, dk, dv] */
function attention_grad(\Buffers\TensorAggregate $q, \Buffers\TensorAggregate $k, \Buffers\TensorAggregate $v, \Buffers\TensorAggregate $dy, \Buffers\TensorAggregate|null $masked = null, ?float $scale = null, bool $causal = false): array {}
/** the gradients of RmsNorm with a weight for $dy, the gradient of its result: [dx, dw] */
function rms_norm_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x, \Buffers\TensorAggregate $weight, float $eps = 1e-6, bool $offset = false, bool $castBeforeScale = false): array {}
/** the gradient of Softmax for $dy, the gradient of its result */
function softmax_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x, int $axis = -1): Expression {}
/** the gradient of Silu for $dy, the gradient of its result */
/** batch normalisation of x [N, C, ...] with the batch's statistics: [y, the mean [C], the biased variance [C]] (statistics in Float32); the running statistics are the caller's */
function batch_norm(\Buffers\TensorAggregate $x, \Buffers\TensorAggregate|null $weight = null, \Buffers\TensorAggregate|null $bias = null, float $eps = 1e-5): array {}
/** the gradients of layer_norm with a weight and a bias: dy, x, the weight and the bias: [dx, dweight, dbias] (a backend's backward kernel, else the gradient of layer_norm's decomposition) */
function layer_norm_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x, \Buffers\TensorAggregate $weight, \Buffers\TensorAggregate $bias, float $eps = 1e-5): array {}
/** the gradient of Gelu for $dy, the gradient of its result */
function gelu_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x, bool $approximate = false): Expression {}
/** the gradients of batch_norm's y: dy, x, the weight and the bias: [dx, dweight, dbias] (a backend's backward kernels, else the gradient of batch_norm's decomposition) */
function batch_norm_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x, \Buffers\TensorAggregate $weight, \Buffers\TensorAggregate $bias, float $eps = 1e-5): array {}
/** the gradients of conv2d: dy [N, O, Ho, Wo], x [N, C, H, W], the weight [O, C / groups, KH, KW] and conv2d's settings: [dx, dw] (a backend's backward kernels, else the gradient of conv2d's decomposition) */
function conv2d_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x, \Buffers\TensorAggregate $weight, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1, int $groups = 1): array {}
function silu_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x): Expression {}
/** the gradient of Rope with respect to $x for $dy, the gradient of its result */
function rope_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $x, \Buffers\TensorAggregate $positions, float $theta, int $rotaryDim = 0, bool $interleaved = false, array $scaling = []): Expression {}
/** the gradient of CrossEntropy with respect to the logits $input for $dy, the gradient of its result */
function cross_entropy_grad(\Buffers\TensorAggregate $dy, \Buffers\TensorAggregate $input, \Buffers\TensorAggregate $target, string $reduction = 'mean', ?int $ignoreIndex = null): Expression {}

/*
 * Control flow: one operation each, whose bodies are traced once from callables over stand-in Inputs (of the dtypes and shapes of the values
 * given). The callables may read any value from outside (inputs, tensors, expressions of them): those become operands of the operation.
 */
/**
 * A loop over the leading axis of stacked tensors, as one operation (JAX's lax.scan): $body(array $carry, callable $row) returns [array
 * $nextCarry, array $values]; $row($stacked) gives the iteration's row of a [$length, ...] tensor (the stacked weights of a layer). The results:
 * ->carries, the final carries under the keys of $init, and ->values, the values stacked over the iterations under the keys the body gave them
 * (each [$length, ...], row i from iteration i). The meaning is the unrolled loop; the pjrt backend runs one stablehlo.while, so the body
 * compiles once. grad() of it is a reverse scan; $checkpoint: activation checkpointing (grad() keeps only the carries of each iteration and
 * computes the rest again). $reverse: the iterations from $length - 1 down to 0.
 */
function scan(callable $body, array $init, int $length, bool $reverse = false, bool $checkpoint = false): array {}
/**
 * A loop while a predicate holds, as one operation (JAX's lax.while_loop): $cond(array $carry) returns a 0-d Bool, $body(array $carry) the next
 * carries under the keys of $init (same dtypes and shapes). The result: ->carries, the final carries. $maxIterations: the loop also stops after
 * that many iterations, and grad() of it works (the iterations run backwards over the carries the loop keeps per iteration: $maxIterations x
 * their size of memory, only when the gradient is computed); null: unbounded, no gradient. The pjrt backend compiles it (stablehlo.while);
 * elsewhere libskein drives the loop, reading the predicate after each iteration (one small read per iteration; on ggml each iteration is one
 * run of a compiled plan).
 */
function while_loop(callable $cond, callable $body, array $init, ?int $maxIterations = null): array {}
/**
 * One of two branches, as one operation (JAX's lax.cond): $pred a 0-d Bool; $true(array $operands) and $false(array $operands) return values
 * of the same dtypes and shapes (one Expression, or an array of them under the same keys). Only the chosen branch runs. The result: ->results,
 * the chosen branch's values under their keys (one Expression: key 0). The branches may also read values from outside directly; $operands just
 * names them. grad() of it is the gradient of the branch taken.
 */
function cond(\Buffers\TensorAggregate $pred, callable $true, callable $false, array $operands = []): array {}
/**
 * A function with a gradient of its own (JAX's custom_vjp, torch.autograd.Function): $f(array $args) returns an Expression or an array of them;
 * $bwd(array $args, $outputs, $cotangents) returns the gradients of the arguments under their keys (a key left out, or null: none), where
 * $outputs and $cotangents have the shape of $f's result. The result: ->results, $f($args) under its keys (one Expression: key 0); grad() uses
 * $bwd instead of differentiating $f. Values $f reads from outside get no gradient through it (pass them in $args).
 */
function custom_vjp(callable $f, callable $bwd, array $args): array {}
