// SPDX-License-Identifier: MIT OR Apache-2.0
/* Contexts and the operation registry (the schema of every operation). */
#include "graph.h"
#include <cstdlib>
#include <cmath>

namespace sk {

namespace {

struct OpDef {
	const char *name;
	sk_op_kind kind;
	const char *doc;
	std::vector<sk_param_schema> operands;
	std::vector<sk_attr_schema> attrs;
	std::vector<const char *> outputs;
	const char *contract;
	const char *onnx, *stablehlo;
};

sk_param_schema P(const char *name, const char *dt = "any", bool optional = false, bool variadic = false)
{
	sk_param_schema p{};
	p.name = name; p.doc = ""; p.optional = optional; p.variadic = variadic; p.dtype_constraint = dt; p.min_rank = -1; p.max_rank = -1;
	return p;
}

sk_attr_schema A(const char *name, sk_attr_kind kind, const char *doc, bool has_default = false, int64_t def = 0)
{
	sk_attr_schema a{};
	a.name = name; a.doc = doc; a.kind = kind; a.has_default = has_default;
	a.default_value.name = name; a.default_value.kind = kind;
	if (kind == SK_ATTR_BOOL) a.default_value.u.b = def != 0; else a.default_value.u.i = def;
	return a;
}

sk_attr_schema AF(const char *name, const char *doc, double def)
{
	sk_attr_schema a = A(name, SK_ATTR_FLOAT, doc, true);
	a.default_value.u.f = def;
	return a;
}

std::vector<OpDef> &defs()
{
	static std::vector<OpDef> d;
	static std::once_flag once;

	std::call_once(once, [] {
		auto unary = [](const char *n, const char *dt, const char *onnx, const char *hlo) {
			return OpDef{ n, SK_OP_PRIMITIVE, "", { P("x", dt) }, {}, { "y" }, "float: computed in double precision, rounded once", onnx, hlo };
		};
		auto binary = [](const char *n, const char *onnx, const char *hlo, const char *contract) {
			return OpDef{ n, SK_OP_PRIMITIVE, "", { P("a"), P("b") }, {}, { "y" }, contract, onnx, hlo };
		};
		const char *exact = "exact";
		const char *flt = "float: computed in double precision, rounded once";
		d = {
			{ "reshape", SK_OP_PRIMITIVE, "", { P("x") }, { A("shape", SK_ATTR_DIMS, "target shape; one -1 is inferred; symbols are dynamic dimensions") }, { "y" }, exact, "Reshape", "stablehlo.reshape" },
			{ "permute", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "a permutation") }, { "y" }, exact, "Transpose", "stablehlo.transpose" },
			{ "broadcast_to", SK_OP_PRIMITIVE, "", { P("x") }, { A("shape", SK_ATTR_DIMS, "target shape") }, { "y" }, exact, "Expand", "stablehlo.broadcast_in_dim" },
			{ "slice", SK_OP_PRIMITIVE, "", { P("x") }, { A("start", SK_ATTR_DIMS, "per leading axis; symbols are dynamic"), A("stop", SK_ATTR_DIMS, "per leading axis"), A("step", SK_ATTR_INTS, "per leading axis, not 0"), A("omit", SK_ATTR_INTS, "per axis: bit 0 start is None, bit 1 stop is None", true) }, { "y" }, exact, "Slice", "stablehlo.slice" },
			{ "pad", SK_OP_PRIMITIVE, "", { P("x") }, { A("widths", SK_ATTR_INTS, "lo0, hi0, lo1, hi1, ..."), A("value", SK_ATTR_FLOAT, "a weak scalar (bool, int or float)", true) }, { "y" }, exact, "Pad", "stablehlo.pad" },
			{ "flip", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all axes", true) }, { "y" }, exact, "Slice (negative steps)", "stablehlo.reverse" },
			{ "update_slice", SK_OP_PRIMITIVE, "", { P("x"), P("values") }, { A("start", SK_ATTR_DIMS, "per axis; symbols are dynamic") }, { "y" }, exact, "ScatterND", "stablehlo.dynamic_update_slice" },
			unary("neg", "number", "Neg", "stablehlo.negate"),
			unary("exp", "float|complex", "Exp", "stablehlo.exponential"),
			unary("log", "float|complex", "Log", "stablehlo.log"),
			unary("sqrt", "float|complex", "Sqrt", "stablehlo.sqrt"),
			unary("sin", "float|complex", "Sin", "stablehlo.sine"),
			unary("reciprocal", "float|complex", "Reciprocal", "stablehlo.divide"),
			binary("add", "Add", "stablehlo.add", flt),
			binary("sub", "Sub", "stablehlo.subtract", flt),
			binary("mul", "Mul", "stablehlo.multiply", flt),
			binary("div", "Div", "stablehlo.divide", flt),
			binary("pow", "Pow", "stablehlo.power", flt),
			binary("maximum", "Max", "stablehlo.maximum", exact),
			binary("less", "Less", "stablehlo.compare LT", exact),
			binary("equal", "Equal", "stablehlo.compare EQ", exact),
			binary("floor_divide", "Div + Floor", "stablehlo.divide + floor", exact),
			binary("remainder", "Mod + sign fix", "stablehlo.remainder + sign fix", exact),
			binary("fmod", "Mod (fmod=1)", "stablehlo.remainder", exact),
			binary("bitwise_and", "BitwiseAnd", "stablehlo.and", exact),
			binary("bitwise_or", "BitwiseOr", "stablehlo.or", exact),
			binary("bitwise_xor", "BitwiseXor", "stablehlo.xor", exact),
			binary("bitwise_left_shift", "BitShift", "stablehlo.shift_left", exact),
			binary("bitwise_right_shift", "BitShift", "stablehlo.shift_right_arithmetic", exact),
			{ "where", SK_OP_PRIMITIVE, "", { P("cond", "bool"), P("a"), P("b") }, {}, { "y" }, exact, "Where", "stablehlo.select" },
			{ "cast", SK_OP_PRIMITIVE, "", { P("x") }, { A("dtype", SK_ATTR_DTYPE, "the target dtype") }, { "y" }, exact, "Cast", "stablehlo.convert" },
			{ "sum", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all", true), A("keepdims", SK_ATTR_BOOL, "", true, 0) }, { "y" }, "float: summation order is free", "ReduceSum", "stablehlo.reduce add" },
			{ "max", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all", true), A("keepdims", SK_ATTR_BOOL, "", true, 0) }, { "y" }, exact, "ReduceMax", "stablehlo.reduce max" },
			{ "prod", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all", true), A("keepdims", SK_ATTR_BOOL, "", true, 0) }, { "y" }, "float: order is free", "ReduceProd", "stablehlo.reduce multiply" },
			{ "matmul", SK_OP_PRIMITIVE, "", { P("a", "number"), P("b", "number") }, { A("precision", SK_ATTR_STRING, "Float32 products: 'medium' | 'high' | 'highest' (PyTorch's levels; absent: the project's setting matmul_precision for the recipe, then what prefer implies)", true) }, { "y" }, "float: summation order is free; Float32 x Float32 at a precision, relative to S = sum |a b|: highest K 2^-24 S, high (2^-10 + K 2^-24) S, medium (2^-7 + 2^-16 + K 2^-24) S (both operands rounded to BFloat16)", "MatMul", "stablehlo.dot_general" },
			{ "take", SK_OP_PRIMITIVE, "", { P("x"), P("indices", "integer") }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, exact, "Gather", "stablehlo.gather" },
			{ "full", SK_OP_PRIMITIVE, "", {}, { A("shape", SK_ATTR_DIMS, ""), A("value", SK_ATTR_FLOAT, "bool, int or float"), A("dtype", SK_ATTR_DTYPE, "default: from the value", true) }, { "y" }, exact, "ConstantOfShape", "stablehlo.broadcast_in_dim" },
			{ "arange", SK_OP_PRIMITIVE, "", { P("start", "integer", true), P("stop", "integer"), P("step", "integer", true) }, { A("dtype", SK_ATTR_DTYPE, "", true) }, { "y" }, exact, "Range", "stablehlo.iota" },
			unary("contiguous", "any", "Identity", "(none)"),
			{ "scatter_add", SK_OP_PRIMITIVE, "", { P("x"), P("indices", "integer"), P("updates") }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, "float: accumulation order is free", "ScatterElements add", "stablehlo.scatter add" },
			unary("shape_of", "any", "Shape", "stablehlo.get_dimension_size"),
			{ "concat", SK_OP_PRIMITIVE, "", { P("tensors", "any", false, true) }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, exact, "Concat", "stablehlo.concatenate" },
			unary("cos", "float|complex", "Cos", "stablehlo.cosine"),
			unary("tanh", "float", "Tanh", "stablehlo.tanh"),
			unary("erf", "float", "Erf", "chlo.erf"),
			unary("sigmoid", "float", "Sigmoid", "stablehlo.logistic"),
			{ "external", SK_OP_PSEUDO, "an external node (sk_external)", {}, {}, {}, "", "", "" },
			{ "result", SK_OP_PSEUDO, "one result of a node with several (an external node, a named operation)", { P("node") }, { A("index", SK_ATTR_INT, "") }, { "y" }, "", "", "" },
			{ "input", SK_OP_PSEUDO, "a named placeholder (sk_input)", {}, {}, { "y" }, "", "", "" },
			{ "constant", SK_OP_PSEUDO, "a weak scalar", {}, { A("value", SK_ATTR_FLOAT, "") }, { "y" }, "", "", "" },
			{ "dim", SK_OP_PSEUDO, "one dimension of a tensor, 0-d Int64", { P("x") }, { A("axis", SK_ATTR_INT, "") }, { "y" }, exact, "Shape + Gather", "stablehlo.get_dimension_size" },
			{ "topk_values", SK_OP_PRIMITIVE, "", { P("x", "integer|float") }, { A("k", SK_ATTR_INT, ""), A("axis", SK_ATTR_INT, ""), A("largest", SK_ATTR_BOOL, "") }, { "values" }, exact, "TopK", "chlo.top_k" },
			{ "topk_indices", SK_OP_PRIMITIVE, "", { P("x", "integer|float") }, { A("k", SK_ATTR_INT, ""), A("axis", SK_ATTR_INT, ""), A("largest", SK_ATTR_BOOL, "") }, { "indices" }, exact, "TopK", "chlo.top_k" },
			{ "scatter_max", SK_OP_PRIMITIVE, "x with each position that an index reaches (along the axis) the largest of the updates there (x's own value does not take part: include_self=False); the other positions as in x. NaN wins", { P("x", "integer|float"), P("indices", "integer"), P("updates") }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, exact, "ScatterElements max (after the reached positions are set to the lowest value)", "stablehlo.scatter max" },
			{ "scatter_min", SK_OP_PRIMITIVE, "x with each position that an index reaches (along the axis) the smallest of the updates there (x's own value does not take part: include_self=False); the other positions as in x. NaN wins", { P("x", "integer|float"), P("indices", "integer"), P("updates") }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, exact, "ScatterElements min (after the reached positions are set to the highest value)", "stablehlo.scatter min" },
			{ "bitcast", SK_OP_PRIMITIVE, "x's bytes read as the dtype, of the same size (integers and floating point of whole bytes: the bits kept, not the value)", { P("x", "integer|float") }, { A("dtype", SK_ATTR_DTYPE, "the dtype to read the bytes as") }, { "y" }, exact, "(none: ONNX has no bitcast)", "stablehlo.bitcast_convert" },
			{ "real", SK_OP_PRIMITIVE, "the real part of a complex x, in its component dtype (Complex64: Float32); of a real floating point x, x", { P("x", "float|complex") }, {}, { "y" }, exact, "(none: ONNX has no complex tensors)", "stablehlo.real" },
			{ "imag", SK_OP_PRIMITIVE, "the imaginary part of a complex x, in its component dtype (Complex64: Float32)", { P("x", "complex") }, {}, { "y" }, exact, "(none: ONNX has no complex tensors)", "stablehlo.imag" },
			{ "complex", SK_OP_PRIMITIVE, "re + i im (torch.complex): two real floating point tensors (broadcast), the complex dtype of their promotion (Float32: Complex64)", { P("re", "float"), P("im", "float") }, {}, { "y" }, exact, "(none: ONNX has no complex tensors)", "stablehlo.complex" },
			/* the named operations: each defined by its decomposition (ops.cpp); a backend that claims one runs a kernel within the contract */
			{ "rms_norm", SK_OP_NAMED, "x * rsqrt(mean(x^2, last axis) + eps) * w (offset: 1 + w), the statistics in Float32 (Float64 for Float64), the result in the dtype of x; cast_before_scale: rounded to that dtype before the weight (Llama)",
				{ P("x", "float"), P("weight", "float", true) }, { AF("eps", "", 1e-6), A("offset", SK_ATTR_BOOL, "the weight is applied as 1 + w", true, 0), A("cast_before_scale", SK_ATTR_BOOL, "", true, 0) }, { "y" },
				"float: relative 1e-5 of the Float32 statistics, then the rounding to the dtype of x", "SimplifiedLayerNormalization", "(decomposition)" },
			{ "layer_norm", SK_OP_NAMED, "(x - mean) * rsqrt(var + eps) * weight + bias over the last axis, statistics in Float32 (Float64 for Float64)", { P("x", "float"), P("weight", "float", true), P("bias", "float", true) },
				{ AF("eps", "", 1e-5) }, { "y" }, "float: relative 1e-5 of the Float32 statistics", "LayerNormalization", "(decomposition)" },
			{ "softmax", SK_OP_NAMED, "exp(x - max) / sum(exp(x - max)) along an axis, in Float32 (Float64 for Float64)", { P("x", "float") }, { A("axis", SK_ATTR_INT, "", true, -1) }, { "y" },
				"float: summation order is free", "Softmax", "(decomposition)" },
			{ "silu", SK_OP_NAMED, "x * sigmoid(x)", { P("x", "float") }, {}, { "y" }, "float: as its decomposition, in the dtype of x", "Sigmoid + Mul", "(decomposition)" },
			{ "gelu", SK_OP_NAMED, "0.5 x (1 + erf(x / sqrt 2)); approximate: the tanh form", { P("x", "float") }, { A("approximate", SK_ATTR_BOOL, "", true, 0) }, { "y" },
				"float: as its decomposition", "Gelu", "(decomposition)" },
			{ "softplus", SK_OP_NAMED, "log(1 + exp(x)), as max(x, 0) + log(1 + exp(-|x|))", { P("x", "float") }, {}, { "y" }, "float: as its decomposition", "Softplus", "(decomposition)" },
			{ "rope", SK_OP_NAMED, "rotary position embedding of the first rotary_dim features (0: all) of x [.., T, D] at integer positions (broadcastable against x without its last axis): the frequencies inv_i = 1 / theta^(2i / rotary_dim) (in double, rounded to Float32), divided by freq_factors (Float32 [rotary_dim / 2]: Llama 3's rope_freqs, LongRoPE's short or long factors), the angles position * inv (Float32), cos and sin times attn_factor (LongRoPE's magnitude scale); then rope_tables",
				{ P("x", "float"), P("positions", "integer"), P("freq_factors", "float", true) },
				{ A("theta", SK_ATTR_FLOAT, "the frequency base"), A("rotary_dim", SK_ATTR_INT, "", true, 0), A("interleaved", SK_ATTR_BOOL, "", true, 0), AF("attn_factor", "", 1.0) }, { "y" },
				"float: as its decomposition, but a kernel may compute the angles itself (powers of theta in its own order, sin and cos in Float32): each result within 1e-6 (1 + |position|) attn_factor max|x| of the decomposition (ggml's ROPE: up to 2.5e-7 (1 + position), measured to 131072)", "RotaryEmbedding", "(decomposition)" },
			{ "rope_tables", SK_OP_NAMED, "rotary position embedding of the first rotary_dim features (0: all) of x with the tables cos, sin (rotary_dim features, broadcastable): x cos + rotate(x) sin, rotate = [-x2, x1] of the halves, or of the pairs when interleaved (custom position schemes; rope makes the usual tables)",
				{ P("x", "float"), P("cos", "float"), P("sin", "float") }, { A("rotary_dim", SK_ATTR_INT, "", true, 0), A("interleaved", SK_ATTR_BOOL, "", true, 0) }, { "y" },
				"float: as its decomposition", "RotaryEmbedding", "(decomposition)" },
			{ "attention", SK_OP_NAMED, "softmax(q k^T * scale, masked) v for q [B, Hq, Tq, D], k [B, Hk, S, D], v [B, Hk, S, Dv] (Hq a multiple of Hk: grouped heads); masked Bool [Tq, S] or [B, 1, Tq, S], true where masked (not looked at: PyTorch's boolean attn_mask); scores in Float32 (Float64 for Float64)",
				{ P("q", "float"), P("k", "float"), P("v", "float"), P("masked", "bool", true), P("sinks", "float", true) }, { AF("scale", "default 1 / sqrt(D)", 0), A("causal", SK_ATTR_BOOL, "query i (of Tq) sees the keys j <= i + S - Tq (also with a mask: either masks)", true, 0), AF("softcap", "0: none; else the scores are cap * tanh(scores / cap) before the mask (Gemma 2)", 0) }, { "y" },
				"float: relative 1e-3 (summation order and the online softmax of a kernel are free)", "Attention / GroupQueryAttention", "(decomposition)" },
			{ "attention_kv", SK_OP_NAMED, "one layer's causal attention over a key/value cache [B, Hk, MAX, D] with the new keys and values of q, k, v [B, T, H*D] written at position .. position + T - 1; with a window, the token at p sees the keys p - window + 1 .. p only (sliding-window attention); results: the output and the two caches",
				{ P("q", "float"), P("k", "float"), P("v", "float"), P("k_cache", "float"), P("v_cache", "float"), P("position", "integer") },
				{ A("heads", SK_ATTR_INT, ""), A("kv_heads", SK_ATTR_INT, ""), AF("scale", "default 1 / sqrt(D)", 0), A("window", SK_ATTR_INT, "0: none", true, 0), A("cache_layout", SK_ATTR_INT, "0: heads [B, Hk, MAX, D]; 1: positions [B, MAX, Hk, D] (a position's keys of all heads together, llama.cpp's); a layout of the state, the same meaning", true, 0), AF("softcap", "0: none; else the scores are cap * tanh(scores / cap) before the mask (Gemma 2)", 0), A("sinks", SK_ATTR_BOOL, "the last operand is the sinks: a Float32 [heads] logit per query head, a key of that score and a zero value in every softmax (gpt-oss)", true, 0), A("varlen", SK_ATTR_BOOL, "a flat token batch (FlashAttention's varlen): q, k, v [1, N, ..] hold every sequence's tokens one after another; the operands after the position (then per sequence, [S]): the slots [S] and the starts [S + 1], sequence s the tokens starts[s] .. starts[s + 1] - 1 from position[s] in its slot", true, 0) }, { "y", "k_cache", "v_cache" },
				"float: as attention; the caches exact", "com.microsoft.GroupQueryAttention", "(decomposition)" },
			{ "gated_delta_rule", SK_OP_NAMED, "the gated delta rule (Gated DeltaNet) over T tokens: q, k [B, T, Hk, dk] (l2: l2-normalised, eps 1e-6; q times scale), v [B, T, Hv, dv], g (log decay), beta [B, T, Hv], the state [B, Hv, dk, dv]; results: o [B, T, Hv, dv] and the new state, Float32 (Float64 when q is; a Float16 state is read as Float32 and the new one stored rounded to Float16)",
				{ P("q", "float"), P("k", "float"), P("v", "float"), P("g", "float"), P("beta", "float"), P("state", "float") }, { AF("scale", "default 1 / sqrt(dk)", 0), A("l2", SK_ATTR_BOOL, "", true, 1) }, { "o", "state" },
				"float: relative 1e-4 (recurrent and chunked forms differ in summation order)", "(skein.GatedDeltaRuleStep)", "(decomposition)" },
			{ "causal_conv1d", SK_OP_NAMED, "a short causal depthwise convolution over T tokens: x [B, T, C], the state [B, C, K-1] (the inputs before), the taps [C, K]; results: y [B, T, C] (silu: through silu) and the new state",
				{ P("x", "float"), P("state", "float"), P("weight", "float") }, { A("silu", SK_ATTR_BOOL, "", true, 0) }, { "y", "state" },
				"float: as its decomposition (products and partial sums in the dtype of x)", "(skein.CausalConv1dUpdate)", "(decomposition)" },
			{ "matmul_nbits", SK_OP_NAMED, "x [.., K] times the transpose of a block-quantised weight: B UInt4 [N, K], scales [N, K/block], zero points UInt4 [N, K/block] (absent: 8); value = (nibble - zero) * scale",
				{ P("x", "float"), P("b", "uint4"), P("scales", "float"), P("zero_points", "uint4", true) },
				{ A("N", SK_ATTR_INT, ""), A("K", SK_ATTR_INT, ""), A("bits", SK_ATTR_INT, "", true, 4), A("block_size", SK_ATTR_INT, "", true, 32) }, { "y" },
				"float: summation order is free", "com.microsoft.MatMulNBits", "(decomposition)" },
			{ "attention_grad", SK_OP_NAMED, "the gradients of attention (what grad() writes for it): q, k, v, dy (the gradient of attention's result), masked; results dq, dk, dv. Defined by its decomposition: grad() of attention's",
				{ P("q", "float"), P("k", "float"), P("v", "float"), P("dy", "float"), P("masked", "bool", true) }, { AF("scale", "default 1 / sqrt(D)", 0), A("causal", SK_ATTR_BOOL, "as attention's", true, 0), AF("softcap", "as attention's", 0) }, { "dq", "dk", "dv" },
				"float: relative 1e-3 (as attention's)", "", "(decomposition)" },
			{ "rms_norm_grad", SK_OP_NAMED, "the gradients of rms_norm with a weight (what grad() writes for it): dy, x, weight; results dx, dw. Defined by its decomposition: grad() of rms_norm's",
				{ P("dy", "float"), P("x", "float"), P("weight", "float") }, { AF("eps", "", 1e-6), A("offset", SK_ATTR_BOOL, "", true, 0), A("cast_before_scale", SK_ATTR_BOOL, "", true, 0) }, { "dx", "dw" },
				"float: relative 1e-5 of the Float32 statistics (as rms_norm's)", "", "(decomposition)" },
			{ "softmax_grad", SK_OP_NAMED, "the gradient of softmax: dy, x; result dx. Defined by its decomposition: grad() of softmax's. of_output: the second operand is softmax's result y, not x, and dx = y (dy - sum(y dy)) along the axis (PyTorch's _softmax_backward_data; what grad() writes: y is kept for the backward, x need not be)", { P("dy", "float"), P("x", "float") },
				{ A("axis", SK_ATTR_INT, "", true, -1), A("of_output", SK_ATTR_BOOL, "", true, 0) }, { "dx" }, "float: relative 1e-5", "", "(decomposition)" },
			{ "silu_grad", SK_OP_NAMED, "the gradient of silu: dy, x; result dx. Defined by its decomposition: grad() of silu's", { P("dy", "float"), P("x", "float") }, {}, { "dx" },
				"float: relative 1e-5", "", "(decomposition)" },
			{ "rope_grad", SK_OP_NAMED, "the gradient of rope with respect to x (what grad() writes for it; the frequency factors, a constant of the model, get none): dy, x, positions, freq_factors; result dx",
				{ P("dy", "float"), P("x", "float"), P("positions", "integer"), P("freq_factors", "float", true) },
				{ A("theta", SK_ATTR_FLOAT, ""), A("rotary_dim", SK_ATTR_INT, "", true, 0), A("interleaved", SK_ATTR_BOOL, "", true, 0), AF("attn_factor", "", 1.0) }, { "dx" },
				"float: as rope's (a kernel computing its own angles: 1e-6 (1 + position) attn_factor max|dy|)", "", "(decomposition)" },
			{ "cross_entropy", SK_OP_NAMED, "the cross-entropy of logits [..., V] against class indices [...]: -log_softmax(logits)[target], its mean (reduction 0), sum (1) or every one (2, the shape of the targets), in Float32 (Float64 for Float64); targets equal to ignore_index count 0 and are left out of the mean (PyTorch's)",
				{ P("logits", "float"), P("targets", "integer") }, { A("reduction", SK_ATTR_INT, "0 mean, 1 sum, 2 none", true, 0), A("ignore_index", SK_ATTR_INT, "a target that counts for nothing (SK_NO_IGNORE_INDEX: none)", true, SK_NO_IGNORE_INDEX) }, { "loss" }, "float: relative 1e-5", "SoftmaxCrossEntropyLoss", "(decomposition)" },
			{ "cross_entropy_grad", SK_OP_NAMED, "the gradient of cross_entropy with respect to the logits: dy, logits, targets; result dlogits ((softmax - one_hot) dy / N for the mean). Defined by its decomposition",
				{ P("dy", "float"), P("logits", "float"), P("targets", "integer") }, { A("reduction", SK_ATTR_INT, "as cross_entropy's", true, 0), A("ignore_index", SK_ATTR_INT, "as cross_entropy's", true, SK_NO_IGNORE_INDEX) }, { "dlogits" }, "float: relative 1e-5", "", "(decomposition)" },
			{ "adamw", SK_OP_NAMED, "one AdamW update (torch.optim.AdamW, no amsgrad): p, g, m, v, t (the step, from 1) -> p (1 - lr wd) - lr m' / (1 - b1^t) / (sqrt(v' / (1 - b2^t)) + eps), m' = b1 m + (1 - b1) g, v' = b2 v + (1 - b2) g^2",
				{ P("p", "float"), P("g", "float"), P("m", "float"), P("v", "float"), P("t", "float"), P("lr", "float", true), P("beta1", "float", true), P("beta2", "float", true), P("eps", "float", true), P("weight_decay", "float", true) },
				{ AF("lr", "", 1e-3), AF("beta1", "", 0.9), AF("beta2", "", 0.999), AF("eps", "", 1e-8), AF("weight_decay", "", 1e-2) }, { "p", "m", "v" },
				"float: relative 1e-6 of the largest (the order of the operations of a kernel)", "", "(decomposition)" },
			{ "shard", SK_OP_NAMED, "x itself, laid out over a device mesh (SPMD partitioning): axes, per dimension of x the mesh axis it is split along (-1: the dimension whole on every device). The mesh is the backend's (pjrt: the option mesh); elsewhere nothing",
				{ P("x") }, { A("axes", SK_ATTR_INTS, "per dimension: a mesh axis (0, 1, ...) or -1") }, { "y" }, exact, "", "sdy.sharding (an argument's, a result's) or sdy.sharding_constraint" },
			{ "philox", SK_OP_NAMED, "random bits: Philox4x32-10 (Random123) of a seed and a counter offset, UInt32 [shape]; element 4j+i is word i of block offset+j (counter (j lo, j hi, 0, 0), key (seed lo, seed hi)); the same bits on every backend",
				{ P("seed", "integer"), P("offset", "integer") }, { A("shape", SK_ATTR_INTS, "the shape of the result") }, { "bits" }, exact, "", "(decomposition)" },
			{ "set_rows", SK_OP_NAMED, "pool [S, ...] with row idx[b] replaced by rows[b] [B, ...] for every b (the other rows as they are): the state of B sequences written into their slots of a pool; the indices distinct and in 0 .. S-1 (a repeated index: one of its rows, which one is not specified)",
				{ P("pool", "any"), P("indices", "integer"), P("rows", "any") }, {}, { "y" }, exact, "ScatterND", "stablehlo.scatter" },
			{ "scan", SK_OP_NAMED, "a loop over the leading axis of stacked tensors (JAX's lax.scan), made by sk_scan() from a body of expressions: the carries, then the values stacked over the iterations ([length, ...]); its meaning is its unrolling; a backend that claims it compiles the body once (pjrt: stablehlo.while)",
				{ P("init", "any", false, true), P("xs", "any", true, true) }, { A("length", SK_ATTR_INT, "iterations"), A("reverse", SK_ATTR_BOOL, "iterations length-1 .. 0", true, 0), A("ncarry", SK_ATTR_INT, "carries"), A("nxs", SK_ATTR_INT, "stacked operands") },
				{ "carries", "stacked" }, "as its body's operations", "Scan", "stablehlo.while" },
			{ "while_loop", SK_OP_NAMED, "a loop while a predicate of the carries holds (JAX's lax.while_loop), made by sk_while_loop() from a body of expressions: the predicate and the next carries; with max_trips > 0 it stops after that many iterations too, and it also carries an iteration counter and the stacks of the carries per iteration (results that grad() reads; computed only where read). No decomposition: a backend that claims it compiles the body (pjrt: stablehlo.while); elsewhere libskein runs the graph in parts and drives the loop",
				{ P("init", "any", false, true) }, { A("ncarry", SK_ATTR_INT, "carries (the counter and the stacks included)"), A("max_trips", SK_ATTR_INT, "the most iterations (-1: unbounded; grad() needs it)", true, -1), A("counter", SK_ATTR_INT, "the carry that counts the iterations (-1: none); the stacks follow it", true, -1) },
				{ "carries" }, "as its body's operations", "Loop", "stablehlo.while" },
			{ "cond", SK_OP_NAMED, "one of two branches by a 0-d Bool predicate (JAX's lax.cond), made by sk_cond() from the branches' expressions; only the chosen branch runs. No decomposition: a backend that claims it compiles both (pjrt: stablehlo.if); elsewhere libskein runs the chosen branch",
				{ P("pred", "bool"), P("operands", "any", true, true) }, { A("nout", SK_ATTR_INT, "results") }, { "results" }, "as its branches' operations", "If", "stablehlo.if" },
			{ "custom_vjp", SK_OP_NAMED, "a function with a gradient of its own (JAX's custom_vjp), made by sk_custom_vjp(): its value is the function (its decomposition), grad() uses the gradient expressions given with it",
				{ P("operands", "any", true, true) }, { A("nout", SK_ATTR_INT, "results") }, { "results" }, "as its function's operations", "(decomposition)", "(decomposition)" },
			{ "clamp", SK_OP_NAMED, "x limited to [min, max]: min where x < min, max where x > max, else x (NaN stays NaN; an integer x: the limits rounded inwards); without a limit, no limit on that side",
				{ P("x", "integer|float") }, { AF("min", "the lower limit (absent: none)", -INFINITY), AF("max", "the upper limit (absent: none)", INFINITY) }, { "y" }, "exact (every value but NaN: a kernel may turn a NaN into a limit, as ggml's CLAMP does, fminf(fmaxf(x, min), max))", "Clip", "stablehlo.clamp" },
			{ "callback", SK_OP_NAMED, "the binding's code run on the real numbers of its operands (sk_callback; a Skein\\Callback in PHP): no decomposition and no backend claims it, so libskein runs the graph in parts around it and calls it on the binding's thread between them; gradients stop at it",
				{ P("operands", "any", true, true) }, { A("nout", SK_ATTR_INT, "results") }, { "results" }, "the binding's code", "", "" },
			{ "topk", SK_OP_NAMED, "the k largest (or smallest) along an axis, best first, and their indices (Int64); ties by the lower index; NaN greater than every number. One node of two results, computed with one sort",
				{ P("x", "integer|float") }, { A("k", SK_ATTR_INT, ""), A("axis", SK_ATTR_INT, "", true, -1), A("largest", SK_ATTR_BOOL, "", true, 1) }, { "values", "indices" }, exact, "TopK", "chlo.top_k" },
			{ "conv2d", SK_OP_NAMED, "the 2-d convolution (cross-correlation, as torch.nn.functional.conv2d) of x [N, C, H, W] with weight [O, C / groups, KH, KW], plus bias [O]: [N, O, Ho, Wo], Ho = (H + 2 pad_h - dilation_h (KH - 1) - 1) / stride_h + 1; zero padding on both sides; the result in the dtype x and the weight promote to. Its products are matrix products at the matmul precision in force (matmul's levels and tolerances: a kernel may round its operands as that level allows and sums in Float32); with a Float16 or BFloat16 weight, as matmul's product of such a weight (the activation may be rounded to the weight's dtype)",
				{ P("x", "float"), P("weight", "float"), P("bias", "float", true) },
				{ A("stride_h", SK_ATTR_INT, "", true, 1), A("stride_w", SK_ATTR_INT, "", true, 1), A("pad_h", SK_ATTR_INT, "zeros before and after along H", true, 0), A("pad_w", SK_ATTR_INT, "", true, 0),
				  A("dilation_h", SK_ATTR_INT, "", true, 1), A("dilation_w", SK_ATTR_INT, "", true, 1), A("groups", SK_ATTR_INT, "the channels in this many groups, each convolved on its own", true, 1) }, { "y" },
				"float: as matmul at the same precision, over the sums of C / groups KH KW terms", "Conv", "stablehlo.convolution" },
			{ "group_norm", SK_OP_NAMED, "group normalisation of x [N, C, ...] (torch.nn.functional.group_norm): the channels in groups, each sample's group (x - mean) * rsqrt(var + eps) with its own mean and (biased) variance, times weight [C], plus bias [C]; statistics in Float32 (Float64 for Float64), the result in the dtype of x",
				{ P("x", "float"), P("weight", "float", true), P("bias", "float", true) }, { A("groups", SK_ATTR_INT, "the number of groups (divides C)"), AF("eps", "", 1e-5) }, { "y" },
				"float: relative 1e-5 of the Float32 statistics (a sum of many values: its order is the kernel's)", "GroupNormalization", "(decomposition)" },
			{ "ssm_scan", SK_OP_NAMED, "the Mamba2 state space recurrence over T tokens (ggml's ssm_scan): per head h (group g = h / (H / G)) S_t = exp(dt_t A) S_{t-1} + dt_t x_t (x) B_t, y_t = S_t C_t with dt_t = softplus(the operand dt): x [B, T, H, P], dt [B, T, H] (before the softplus), A [H] (negative), B and C [B, T, G, N], the state [B, H, P, N]; results: y [B, T, H, P] and the new state, Float32 (Float64 for Float64). The skip connection D x is the caller's",
				{ P("x", "float"), P("dt", "float"), P("A", "float"), P("B", "float"), P("C", "float"), P("state", "float") }, {}, { "y", "state" },
				"float: relative 1e-4 (the dual form's and the recurrence's sums differ in order)", "", "(decomposition)" },
			{ "conv2d_grad", SK_OP_NAMED, "the gradients of conv2d (what grad() writes for it): dy [N, O, Ho, Wo], x [N, C, H, W], weight [O, C / groups, KH, KW] and conv2d's attributes; results dx (x's type) and dw (the weight's). Defined by its decomposition: grad() of conv2d's. Its products as conv2d's (the matmul precision in force)",
				{ P("dy", "float"), P("x", "float"), P("weight", "float") }, { A("stride_h", SK_ATTR_INT, "", true, 1), A("stride_w", SK_ATTR_INT, "", true, 1), A("pad_h", SK_ATTR_INT, "", true, 0), A("pad_w", SK_ATTR_INT, "", true, 0),
				  A("dilation_h", SK_ATTR_INT, "", true, 1), A("dilation_w", SK_ATTR_INT, "", true, 1), A("groups", SK_ATTR_INT, "", true, 1) }, { "dx", "dw" },
				"float: as conv2d's products (the matmul precision in force), the sums over positions in another order", "", "(decomposition)" },
			{ "batch_norm", SK_OP_NAMED, "batch normalisation of x [N, C, ...] with the batch's statistics (torch.nn.functional.batch_norm in training): per channel the mean and the biased variance over N and every axis after C, (x - mean) * rsqrt(var + eps) * weight [C] + bias [C]; results y (x's dtype), the mean and the variance [C] (Float32; Float64 for Float64). Running statistics are the caller's",
				{ P("x", "float"), P("weight", "float", true), P("bias", "float", true) }, { AF("eps", "", 1e-5) }, { "y", "mean", "var" },
				"float: relative 1e-5 of the Float32 statistics (sums of many values: their order is the kernel's)", "BatchNormalization", "(decomposition)" },
			{ "batch_norm_grad", SK_OP_NAMED, "the gradients of batch_norm's y (what grad() writes for it when only y has a gradient): dy, x, weight, bias and eps; results dx, dweight, dbias. Defined by its decomposition: grad() of batch_norm's",
				{ P("dy", "float"), P("x", "float"), P("weight", "float"), P("bias", "float") }, { AF("eps", "", 1e-5) }, { "dx", "dweight", "dbias" },
				"float: relative 1e-5 of the Float32 sums", "", "(decomposition)" },
			{ "layer_norm_grad", SK_OP_NAMED, "the gradients of layer_norm with a weight and a bias (what grad() writes for it): dy, x, weight, bias and eps; results dx, dweight, dbias. Defined by its decomposition: grad() of layer_norm's",
				{ P("dy", "float"), P("x", "float"), P("weight", "float"), P("bias", "float") }, { AF("eps", "", 1e-5) }, { "dx", "dweight", "dbias" },
				"float: relative 1e-5 of the Float32 sums", "", "(decomposition)" },
			{ "gelu_grad", SK_OP_NAMED, "the gradient of gelu: dy, x; result dx. Defined by its decomposition: grad() of gelu's", { P("dy", "float"), P("x", "float") },
				{ A("approximate", SK_ATTR_BOOL, "as gelu's", true, 0) }, { "dx" }, "float: relative 1e-5", "", "(decomposition)" },
			{ "tensor", SK_OP_PSEUDO, "a captured tensor (sk_constant)", {}, {}, { "y" }, "", "", "" },
		};
	});
	return d;
}

} // namespace

void schemas_init(sk_context *ctx)
{
	std::vector<OpDef> &d = defs();

	ctx->schemas.resize(d.size());
	for (size_t i = 0; i < d.size(); i++) {
		sk_op_schema &s = ctx->schemas[i];
		OpDef &o = d[i];

		memset(&s, 0, sizeof s);
		s.id = (sk_op_id)i;
		s.name = o.name;
		s.doc = o.doc;
		s.kind = o.kind;
		s.effect = SK_EFFECT_PURE;
		s.noperands = o.operands.size(); s.operands = o.operands.data();
		s.nattrs = o.attrs.size(); s.attrs = o.attrs.data();
		s.noutputs = o.outputs.size(); s.output_names = o.outputs.data();
		s.numerical_contract = o.contract;
		s.deterministic = true;
		s.onnx = o.onnx;
		s.stablehlo = o.stablehlo;
		s.since = "0.1.0";
	}
}

} // namespace sk

using namespace sk;

extern "C" {

SK_API sk_status sk_context_create(const sk_context_options *o, sk_context **out)
{
	sk_context *ctx;

	if (!out) return fail(SK_E_INVALID_ARGUMENT, "sk_context_create(): NULL argument");
	/* (no C++ exception leaves the C API: a std::bad_alloc here, in a process short of memory, ended it as uncaught: device_start_fails.phpt) */
	ctx = nullptr;
	try {
		ctx = new sk_context;
		ctx->plans = new PlanCache;
		if (o) {
			ctx->hint = o->hint;
			ctx->hint_user_data = o->hint_user_data;
			if (o->cache_dir) ctx->cache_dir = o->cache_dir;
		}
		{ HintScope hs(ctx); backends_init(o ? o->plugin_paths : nullptr); }   /* (a plugin that does not load: the caller's hint, a warning) */
		schemas_init(ctx);
	} catch (const std::bad_alloc &) {
		if (ctx) { delete ctx->plans; delete ctx; }
		return fail(SK_E_OUT_OF_MEMORY, "sk_context_create(): out of memory");
	} catch (const std::exception &e) {
		if (ctx) { delete ctx->plans; delete ctx; }
		return fail(SK_E_INTERNAL, "sk_context_create(): %s", e.what());
	}
	*out = ctx;
	return SK_OK;
}

SK_API void sk_context_retain(sk_context *ctx) { if (ctx) ctx->rc.fetch_add(1); }

SK_API void sk_context_release(sk_context *ctx)
{
	if (!ctx || ctx->rc.fetch_sub(1) != 1) return;
	jobs_quiesce(ctx);
	plans_clear(ctx);
	delete ctx->plans;
	delete ctx->jobs;
	delete ctx;
}

SK_API const char *sk_prefer_name(sk_prefer p)
{
	switch (p) { case SK_PREFER_SPEED: return "speed"; case SK_PREFER_BALANCE: return "balance"; case SK_PREFER_ACCURACY: return "accuracy"; default: return "default"; }
}

SK_API sk_status sk_prefer_parse(const char *n, sk_prefer *out)
{
	if (!n || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_prefer_parse(): NULL argument");
	if (!strcmp(n, "speed")) *out = SK_PREFER_SPEED;
	else if (!strcmp(n, "balance")) *out = SK_PREFER_BALANCE;
	else if (!strcmp(n, "accuracy")) *out = SK_PREFER_ACCURACY;
	else if (!strcmp(n, "default") || !*n) *out = SK_PREFER_UNSET;
	else return fail(SK_E_VALUE, "prefer is 'speed', 'balance', 'accuracy' or 'default', not '%s'", n);
	return SK_OK;
}

SK_API const char *sk_precision_name(sk_precision p)
{
	switch (p) { case SK_PRECISION_MEDIUM: return "medium"; case SK_PRECISION_HIGH: return "high"; case SK_PRECISION_HIGHEST: return "highest"; default: return "default"; }
}

SK_API sk_status sk_precision_parse(const char *n, sk_precision *out)
{
	if (!n || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_precision_parse(): NULL argument");
	if (!strcmp(n, "medium")) *out = SK_PRECISION_MEDIUM;
	else if (!strcmp(n, "high")) *out = SK_PRECISION_HIGH;
	else if (!strcmp(n, "highest")) *out = SK_PRECISION_HIGHEST;
	else if (!strcmp(n, "default") || !*n) *out = SK_PRECISION_DEFAULT;
	else return fail(SK_E_VALUE, "The matmul precision is 'medium', 'high', 'highest' or 'default', not '%s'", n);
	return SK_OK;
}

SK_API void sk_set_call_site(sk_context *ctx, const char *file, int32_t line) { (void)ctx; (void)file; (void)line; }

SK_API void sk_memory_stats_get(sk_context *ctx, sk_memory_stats *out) { (void)ctx; memset(out, 0, sizeof *out); }

SK_API sk_status sk_op_count(sk_context *ctx, size_t *out) { *out = ctx->schemas.size(); return SK_OK; }

SK_API sk_status sk_op_describe(sk_context *ctx, sk_op_id op, const sk_op_schema **out)
{
	if (op < 0 || (size_t)op >= ctx->schemas.size()) return fail(SK_E_INVALID_ARGUMENT, "sk_op_describe(): no operation %d", (int)op);
	*out = &ctx->schemas[op];
	return SK_OK;
}

}
