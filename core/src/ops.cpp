// SPDX-License-Identifier: MIT OR Apache-2.0
/* The named operations: operations beyond the primitives that libskein knows by name (SKOP_FIRST_NAMED ..). Each one exists because a
 * compiler could not derive its fast kernel from the primitives (attention with an online softmax, the chunked gated delta rule) or
 * because it is a common named concept across model families (rms_norm, layer_norm, softmax, silu, gelu, softplus, rope). Each one is
 * DEFINED by its decomposition into primitives here: the reference backend runs it, and every backend that does not claim the operation
 * (sk_backend.claims) gets it substituted. A backend's kernel must agree with the decomposition within the operation's numerical
 * contract (context.cpp). Fusions (a SwiGLU of two quantised products, an add before a norm) are not operations: a backend finds them
 * in the program. */
#include "graph.h"
#include "build.h"
#include <cmath>

namespace sk {

namespace {

using namespace bld;

/* ---- attributes ---- */

struct NAttr { const char *name; sk_attr_kind kind; double def; bool required; };
struct NOp {
	const char *name;
	uint32_t min_ops, max_ops;
	uint32_t nout;
	std::vector<NAttr> attrs;
};

const double AUTO = NAN;   /* a default computed from the operands (the scale of attention: 1 / sqrt(D)) */

const NOp &nop(int op)
{
	static const NOp t[SKOP_COUNT - SKOP_FIRST_NAMED] = {
		{ "rms_norm", 1, 2, 1, { { "eps", SK_ATTR_FLOAT, 1e-6, false }, { "offset", SK_ATTR_BOOL, 0, false }, { "cast_before_scale", SK_ATTR_BOOL, 0, false } } },
		{ "layer_norm", 1, 3, 1, { { "eps", SK_ATTR_FLOAT, 1e-5, false } } },
		{ "softmax", 1, 1, 1, { { "axis", SK_ATTR_INT, -1, false } } },
		{ "silu", 1, 1, 1, {} },
		{ "gelu", 1, 1, 1, { { "approximate", SK_ATTR_BOOL, 0, false } } },
		{ "softplus", 1, 1, 1, {} },
		{ "rope", 2, 3, 1, { { "theta", SK_ATTR_FLOAT, 0, true }, { "rotary_dim", SK_ATTR_INT, 0, false }, { "interleaved", SK_ATTR_BOOL, 0, false }, { "attn_factor", SK_ATTR_FLOAT, 1.0, false } } },
		{ "rope_tables", 3, 3, 1, { { "rotary_dim", SK_ATTR_INT, 0, false }, { "interleaved", SK_ATTR_BOOL, 0, false } } },
		{ "attention", 3, 5, 1, { { "scale", SK_ATTR_FLOAT, AUTO, false }, { "causal", SK_ATTR_BOOL, 0, false }, { "softcap", SK_ATTR_FLOAT, 0, false } } },
		{ "attention_kv", 6, 9, 3, { { "heads", SK_ATTR_INT, 0, true }, { "kv_heads", SK_ATTR_INT, 0, true }, { "scale", SK_ATTR_FLOAT, AUTO, false }, { "window", SK_ATTR_INT, 0, false }, { "cache_layout", SK_ATTR_INT, 0, false }, { "softcap", SK_ATTR_FLOAT, 0, false }, { "sinks", SK_ATTR_BOOL, 0, false }, { "varlen", SK_ATTR_BOOL, 0, false } } },
		{ "gated_delta_rule", 6, 7, 2, { { "scale", SK_ATTR_FLOAT, AUTO, false }, { "l2", SK_ATTR_BOOL, 1, false } } },
		{ "causal_conv1d", 3, 4, 2, { { "silu", SK_ATTR_BOOL, 0, false } } },
		{ "matmul_nbits", 3, 4, 1, { { "N", SK_ATTR_INT, 0, true }, { "K", SK_ATTR_INT, 0, true }, { "bits", SK_ATTR_INT, 4, false }, { "block_size", SK_ATTR_INT, 32, false } } },
		{ "attention_grad", 4, 5, 3, { { "scale", SK_ATTR_FLOAT, AUTO, false }, { "causal", SK_ATTR_BOOL, 0, false }, { "softcap", SK_ATTR_FLOAT, 0, false } } },
		{ "rms_norm_grad", 3, 3, 2, { { "eps", SK_ATTR_FLOAT, 1e-6, false }, { "offset", SK_ATTR_BOOL, 0, false }, { "cast_before_scale", SK_ATTR_BOOL, 0, false } } },
		{ "softmax_grad", 2, 2, 1, { { "axis", SK_ATTR_INT, -1, false }, { "of_output", SK_ATTR_BOOL, 0, false } } },
		{ "silu_grad", 2, 2, 1, {} },
		{ "rope_grad", 3, 4, 1, { { "theta", SK_ATTR_FLOAT, 0, true }, { "rotary_dim", SK_ATTR_INT, 0, false }, { "interleaved", SK_ATTR_BOOL, 0, false }, { "attn_factor", SK_ATTR_FLOAT, 1.0, false } } },
		{ "cross_entropy", 2, 2, 1, { { "reduction", SK_ATTR_INT, 0, false }, { "ignore_index", SK_ATTR_INT, (double)SK_NO_IGNORE_INDEX, false } } },   /* reduction: 0 mean, 1 sum, 2 none */
		{ "cross_entropy_grad", 3, 3, 1, { { "reduction", SK_ATTR_INT, 0, false }, { "ignore_index", SK_ATTR_INT, (double)SK_NO_IGNORE_INDEX, false } } },
		{ "adamw", 5, 10, 3, { { "lr", SK_ATTR_FLOAT, 1e-3, false }, { "beta1", SK_ATTR_FLOAT, 0.9, false }, { "beta2", SK_ATTR_FLOAT, 0.999, false }, { "eps", SK_ATTR_FLOAT, 1e-8, false }, { "weight_decay", SK_ATTR_FLOAT, 1e-2, false } } },
		{ "shard", 1, 1, 1, { { "axes", SK_ATTR_INTS, 0, true } } },
		{ "philox", 2, 2, 1, { { "shape", SK_ATTR_INTS, 0, true } } },
		{ "set_rows", 3, 3, 1, {} },
		{ "scan", 0, 1u << 20, 0, { { "length", SK_ATTR_INT, 0, true }, { "reverse", SK_ATTR_BOOL, 0, false }, { "ncarry", SK_ATTR_INT, 0, true }, { "nxs", SK_ATTR_INT, 0, true } } },   /* (made by sk_scan: results ext->outputs) */
		{ "while_loop", 0, 1u << 20, 0, { { "ncarry", SK_ATTR_INT, 0, true }, { "max_trips", SK_ATTR_INT, -1, false }, { "counter", SK_ATTR_INT, -1, false } } },   /* (made by sk_while_loop) */
		{ "cond", 1, 1u << 20, 0, { { "nout", SK_ATTR_INT, 0, true } } },   /* (made by sk_cond) */
		{ "custom_vjp", 0, 1u << 20, 0, { { "nout", SK_ATTR_INT, 0, true } } },   /* (made by sk_custom_vjp) */
		{ "clamp", 1, 1, 1, { { "min", SK_ATTR_FLOAT, -INFINITY, false }, { "max", SK_ATTR_FLOAT, INFINITY, false } } },
		{ "callback", 0, 1u << 20, 0, { { "nout", SK_ATTR_INT, 0, true } } },   /* (made by sk_callback) */
		{ "topk", 1, 1, 2, { { "k", SK_ATTR_INT, 0, true }, { "axis", SK_ATTR_INT, -1, false }, { "largest", SK_ATTR_BOOL, 1, false } } },
		{ "conv2d", 2, 3, 1, { { "stride_h", SK_ATTR_INT, 1, false }, { "stride_w", SK_ATTR_INT, 1, false }, { "pad_h", SK_ATTR_INT, 0, false }, { "pad_w", SK_ATTR_INT, 0, false },
			{ "dilation_h", SK_ATTR_INT, 1, false }, { "dilation_w", SK_ATTR_INT, 1, false }, { "groups", SK_ATTR_INT, 1, false } } },
		{ "group_norm", 1, 3, 1, { { "groups", SK_ATTR_INT, 0, true }, { "eps", SK_ATTR_FLOAT, 1e-5, false } } },
		{ "ssm_scan", 6, 7, 2, {} },
		{ "conv2d_grad", 3, 3, 2, { { "stride_h", SK_ATTR_INT, 1, false }, { "stride_w", SK_ATTR_INT, 1, false }, { "pad_h", SK_ATTR_INT, 0, false }, { "pad_w", SK_ATTR_INT, 0, false },
			{ "dilation_h", SK_ATTR_INT, 1, false }, { "dilation_w", SK_ATTR_INT, 1, false }, { "groups", SK_ATTR_INT, 1, false } } },
		{ "batch_norm", 1, 3, 3, { { "eps", SK_ATTR_FLOAT, 1e-5, false } } },
		{ "batch_norm_grad", 4, 4, 3, { { "eps", SK_ATTR_FLOAT, 1e-5, false } } },
		{ "layer_norm_grad", 4, 4, 3, { { "eps", SK_ATTR_FLOAT, 1e-5, false } } },
		{ "gelu_grad", 2, 2, 1, { { "approximate", SK_ATTR_BOOL, 0, false } } },
	};
	return t[op - SKOP_FIRST_NAMED];
}

const sk_attr *find_attr(const sk_attr *a, size_t n, const char *name)
{
	for (size_t i = 0; i < n; i++) if (a[i].name && !strcmp(a[i].name, name)) return &a[i];
	return nullptr;
}

/* the attributes in schema order, every one present (defaults filled in; AUTO ones as NaN until the operands say) */
bool normalise(int op, const sk_attr *in, size_t n, AttrList &out)
{
	const NOp &d = nop(op);

	for (size_t i = 0; i < n; i++) {
		bool known = false;
		for (const NAttr &a : d.attrs) if (in[i].name && !strcmp(in[i].name, a.name)) known = true;
		if (!known) { fail(SK_E_INVALID_ARGUMENT, "%s(): unknown attribute '%s'", d.name, in[i].name ? in[i].name : "(null)"); return false; }
	}
	for (const NAttr &a : d.attrs) {
		const sk_attr *g = find_attr(in, n, a.name);
		sk_attr r{};

		r.name = a.name;
		r.kind = a.kind;
		if (!g) {
			if (a.required) { fail(SK_E_INVALID_ARGUMENT, "%s(): the attribute '%s' is required", d.name, a.name); return false; }
			if (a.kind == SK_ATTR_FLOAT) r.u.f = a.def; else if (a.kind == SK_ATTR_BOOL) r.u.b = a.def != 0; else r.u.i = (int64_t)a.def;
		} else if (a.kind == SK_ATTR_INTS) {
			if (g->kind != SK_ATTR_INTS) { fail(SK_E_INVALID_ARGUMENT, "%s(): the attribute '%s' must be a list of ints", d.name, a.name); return false; }
			r.u.ints = g->u.ints;
		} else if (a.kind == SK_ATTR_FLOAT) {
			if (g->kind == SK_ATTR_FLOAT) r.u.f = g->u.f;
			else if (g->kind == SK_ATTR_INT) r.u.f = (double)g->u.i;
			else { fail(SK_E_INVALID_ARGUMENT, "%s(): the attribute '%s' must be a number", d.name, a.name); return false; }
		} else {
			int64_t v;
			if (g->kind == SK_ATTR_INT) v = g->u.i;
			else if (g->kind == SK_ATTR_BOOL) v = g->u.b;
			else if (g->kind == SK_ATTR_FLOAT && g->u.f == std::floor(g->u.f) && std::fabs(g->u.f) < 9e15) v = (int64_t)g->u.f;
			else { fail(SK_E_INVALID_ARGUMENT, "%s(): the attribute '%s' must be an %s", d.name, a.name, a.kind == SK_ATTR_BOOL ? "bool" : "int"); return false; }
			if (a.kind == SK_ATTR_BOOL) r.u.b = v != 0; else r.u.i = v;
		}
		out.add(r);
	}
	return true;
}

double attr_f(const AttrList &a, const char *n) { const sk_attr *x = a.find(n); return x ? x->u.f : 0; }
int64_t attr_i(const AttrList &a, const char *n) { const sk_attr *x = a.find(n); return !x ? 0 : x->kind == SK_ATTR_BOOL ? x->u.b : x->u.i; }
void set_f(AttrList &a, const char *n, double v) { for (sk_attr &x : a.v) if (!strcmp(x.name, n)) x.u.f = v; }

/* ---- inference: the types of the results ---- */

bool is_floatish(int dt) { return dt < 0 || is_float(dt); }

Type like(const Type &t, int dtype, std::initializer_list<int64_t> dims)
{
	Type r;
	r.dtype = dtype;
	r.ndim = (int)dims.size();
	int i = 0;
	for (int64_t d : dims) r.dims[i++] = d < 0 ? -1 : d;
	(void)t;
	return r;
}

int64_t dim(const sk_expr *x, int a) { return x->t.ndim > a && a >= 0 ? x->t.dims[a] : -1; }

bool rank(const NOp &d, const sk_expr *x, int n, const char *what)
{
	if (x->t.ndim >= 0 && x->t.ndim != n) { fail(SK_E_VALUE, "%s(): %s must have %d dimensions, not %d", d.name, what, n, x->t.ndim); return false; }
	return true;
}

/* b (a weight, the positions' tables) broadcasts to x's shape: else the error here (a backend's kernel would read past it, or abort) */
static bool to_shape(const NOp &d, const Type &b, const Type &x, const char *what)
{
	if (b.ndim < 0 || x.ndim < 0) return true;
	bool ok = true;
	for (int i = 0; i < b.ndim && ok; i++) {
		int xi = x.ndim - b.ndim + i;
		int64_t bd = b.dims[i];
		if (xi < 0) ok = bd == 1 || bd < 0;
		else if (bd >= 0 && x.dims[xi] >= 0) ok = bd == 1 || bd == x.dims[xi];
	}
	if (!ok) {
		std::string sb = "[", sx = "[";
		for (int i = 0; i < b.ndim; i++) sb += (i ? ", " : "") + std::to_string(b.dims[i]);
		for (int i = 0; i < x.ndim; i++) sx += (i ? ", " : "") + std::to_string(x.dims[i]);
		fail(SK_E_SHAPE, "%s(): %s %s] does not broadcast to x %s]", d.name, what, sb.c_str(), sx.c_str());
	}
	return ok;
}

bool infer_named(int op, sk_expr *const *in, uint32_t n, AttrList &at, std::vector<Type> &outs)
{
	const NOp &d = nop(op);
	sk_expr *x = in[0];

	for (uint32_t k = 0; k < n; k++) if (in[k]->t.dtype >= 0 && is_quant(in[k]->t.dtype)) { fail(SK_E_TYPE, "%s() cannot read a %s tensor: cast() it first (the dequantisation)", d.name, dtname(in[k]->t.dtype)); return false; }
	if (n < d.min_ops || n > d.max_ops) {
		if (d.min_ops == d.max_ops) fail(SK_E_INVALID_ARGUMENT, "%s() takes %u operands, %u given", d.name, d.min_ops, n);
		else fail(SK_E_INVALID_ARGUMENT, "%s() takes %u to %u operands, %u given", d.name, d.min_ops, d.max_ops, n);
		return false;
	}
	switch (op) {
	case SKOP_TOPK: {   /* the types of the two primitives it decomposes into */
		Type v, ix;
		Err e;
		const int64_t iv[3] = { attr_i(at, "k"), attr_i(at, "axis"), attr_i(at, "largest") };
		if (!infer(SKOP_TOPK_VALUES, iv, 3, -1, &x->t, 1, &v, &e) || !infer(SKOP_TOPK_INDICES, iv, 3, -1, &x->t, 1, &ix, &e)) { fail_err(e); return false; }
		outs.push_back(v);
		outs.push_back(ix);
		return true;
	}
	case SKOP_CLAMP:
		if (x->t.dtype >= 0 && x->t.dtype == SK_BOOL) { fail(SK_E_TYPE, "clamp(): x must be numbers, not Bool"); return false; }
		if (attr_f(at, "min") > attr_f(at, "max")) { fail(SK_E_VALUE, "clamp(): min %g is above max %g", attr_f(at, "min"), attr_f(at, "max")); return false; }
		outs.push_back(x->t);
		return true;
	case SKOP_RMS_NORM: case SKOP_LAYER_NORM: case SKOP_SOFTMAX: case SKOP_SILU: case SKOP_GELU: case SKOP_SOFTPLUS:
		if (!is_floatish(x->t.dtype)) { fail(SK_E_TYPE, "%s(): x must be of a floating point dtype, not %s", d.name, dtname(x->t.dtype)); return false; }
		if ((op == SKOP_RMS_NORM || op == SKOP_LAYER_NORM) && x->t.ndim == 0) { fail(SK_E_SHAPE, "%s(): x needs an axis to normalise (it is 0-d)", d.name); return false; }
		if (op == SKOP_RMS_NORM && n > 1 && !to_shape(d, in[1]->t, x->t, "the weight")) return false;
		if (op == SKOP_LAYER_NORM && ((n > 1 && !to_shape(d, in[1]->t, x->t, "the weight")) || (n > 2 && !to_shape(d, in[2]->t, x->t, "the bias")))) return false;
		if (op == SKOP_SOFTMAX && x->t.ndim >= 0) {
			int64_t ax = attr_i(at, "axis");
			if (ax < -x->t.ndim || ax >= x->t.ndim) { fail(SK_E_VALUE, "softmax(): axis %" PRId64 " is out of bounds for %d dimensions", ax, x->t.ndim); return false; }
		}
		outs.push_back(x->t);
		return true;
	case SKOP_ROPE:
		if (n > 1 && in[1]->t.dtype >= 0 && !is_int(in[1]->t.dtype)) { fail(SK_E_TYPE, "rope(): the positions must be integers"); return false; }
		if (n > 2 && in[2]->t.dtype >= 0 && in[2]->t.dtype != SK_FLOAT32) { fail(SK_E_TYPE, "rope(): the frequency factors must be Float32"); return false; }
		if (!(attr_f(at, "theta") > 0)) { fail(SK_E_VALUE, "rope(): theta must be positive"); return false; }
		/* fall through */
	case SKOP_ROPE_TABLES: {
		int64_t rd = attr_i(at, "rotary_dim"), last = dim(x, x->t.ndim - 1);
		if (!is_floatish(x->t.dtype)) { fail(SK_E_TYPE, "rope(): x must be of a floating point dtype"); return false; }
		if (x->t.ndim == 0) { fail(SK_E_VALUE, "rope(): x needs a feature axis"); return false; }
		if (rd < 0 || rd % 2 || (last >= 0 && rd > last)) { fail(SK_E_VALUE, "rope(): rotary_dim %" PRId64 " must be even and at most the last dimension", rd); return false; }
		if (last >= 0 && rd == 0 && last % 2) { fail(SK_E_VALUE, "rope(): the last dimension must be even"); return false; }
		if (n > 1 && in[1]->t.ndim >= 0 && x->t.ndim > 0) {   /* the tables: the positions' shape (rope_tables(): cos's but its last) and the feature axis */
			Type tb = in[1]->t;
			if (op == SKOP_ROPE_TABLES) tb.ndim = tb.ndim > 0 ? tb.ndim - 1 : 0;
			if (tb.ndim + 1 <= MAX_NDIM) {
				tb.dims[tb.ndim++] = last;
				if (!to_shape(d, tb, x->t, op == SKOP_ROPE ? "the positions' tables" : "cos and sin")) return false;
			}
		}
		outs.push_back(x->t);
		return true;
	}
	case SKOP_ATTENTION: {
		if (!rank(d, in[0], 4, "q") || !rank(d, in[1], 4, "k") || !rank(d, in[2], 4, "v")) return false;
		int64_t hq = dim(in[0], 1), hk = dim(in[1], 1);
		if (hq > 0 && hk > 0 && hq % hk) { fail(SK_E_VALUE, "attention(): %" PRId64 " query heads are not a multiple of %" PRId64 " key heads", hq, hk); return false; }
		if (n >= 4 && in[3]->t.dtype >= 0 && in[3]->t.dtype != SK_BOOL) { fail(SK_E_TYPE, "attention(): the mask must be Bool"); return false; }
		if (n == 5 && !rank(d, in[4], 1, "the sinks")) return false;   /* (gpt-oss) one logit per query head: the 5th operand, after the mask */
		if (n == 5 && dim(in[4], 0) >= 0 && hq > 0 && dim(in[4], 0) != hq) { fail(SK_E_SHAPE, "attention(): %" PRId64 " sinks for %" PRId64 " query heads", dim(in[4], 0), hq); return false; }
		if (std::isnan(attr_f(at, "scale")) && dim(in[0], 3) > 0) set_f(at, "scale", 1.0 / std::sqrt((double)dim(in[0], 3)));
		outs.push_back(like(x->t, x->t.dtype, { dim(in[0], 0), hq, dim(in[0], 2), dim(in[2], 3) }));
		return true;
	}
	case SKOP_ATTENTION_KV: {
		int64_t h = attr_i(at, "heads"), hk = attr_i(at, "kv_heads"), hd = dim(in[0], 2);
		if (!rank(d, in[0], 3, "q") || !rank(d, in[3], 4, "the key cache") || !rank(d, in[4], 4, "the value cache")) return false;
		if (h < 1 || hk < 1 || h % hk) { fail(SK_E_VALUE, "attention_kv(): heads %" PRId64 " must be a positive multiple of kv_heads %" PRId64, h, hk); return false; }
		if (hd >= 0 && hd % h) { fail(SK_E_VALUE, "attention_kv(): the last dimension of q (%" PRId64 ") is not a multiple of %" PRId64 " heads", hd, h); return false; }
		if (attr_i(at, "window") < 0) { fail(SK_E_VALUE, "attention_kv(): window %" PRId64 " is negative (0: no window)", attr_i(at, "window")); return false; }
		if (attr_i(at, "cache_layout") != 0 && attr_i(at, "cache_layout") != 1) { fail(SK_E_VALUE, "attention_kv(): cache_layout 0 (heads: [B, Hk, MAX, D]) or 1 (positions: [B, MAX, Hk, D])"); return false; }
		const bool sk = attr_i(at, "sinks") != 0;   /* the last operand: one sink logit per query head (gpt-oss) */
		const bool vl = attr_i(at, "varlen") != 0;   /* (compiler 4, item 1+4) the flat token batch: q, k, v [1, N, ..], positions and slots per sequence, its starts */
		const int64_t core_n = n - (sk ? 1 : 0);
		if (sk && n < 7) { fail(SK_E_VALUE, "attention_kv(): sinks without the sink operand"); return false; }
		if (vl ? core_n != 8 : core_n > 7) { fail(SK_E_VALUE, vl ? "attention_kv(): varlen takes q, k, v, the caches, positions, slots and starts (and the sinks)" : "attention_kv(): %d operands without sinks or varlen", (int)n); return false; }
		if (vl) {   /* sequence s: the tokens starts[s] .. starts[s + 1] - 1, from position positions[s] of the slot slots[s] */
			if (!rank(d, in[5], 1, "the positions (one per sequence)") || !rank(d, in[6], 1, "the slots (one per sequence)") || !rank(d, in[7], 1, "the starts (one per sequence and one past the last)")) return false;
			for (int j = 5; j < 8; j++) if (in[j]->t.dtype >= 0 && !is_int(in[j]->t.dtype)) { fail(SK_E_TYPE, "attention_kv(): the positions, the slots and the starts must be integers"); return false; }
			if (dim(in[0], 0) >= 0 && dim(in[0], 0) != 1) { fail(SK_E_SHAPE, "attention_kv(): varlen: q is [1, N, H*D], one row of all the tokens (%" PRId64 " rows)", dim(in[0], 0)); return false; }
			for (int j = 5; j < 7; j++) if (dim(in[j], 0) >= 0 && dim(in[7], 0) >= 0 && dim(in[j], 0) + 1 != dim(in[7], 0)) { fail(SK_E_SHAPE, "attention_kv(): varlen: %" PRId64 " starts for %" PRId64 " %s (one more starts than sequences)", dim(in[7], 0), dim(in[j], 0), j == 5 ? "positions" : "slots"); return false; }
		}
		if (sk && (!rank(d, in[n - 1], 1, "the sinks") || (dim(in[n - 1], 0) >= 0 && dim(in[n - 1], 0) != h))) { fail(SK_E_SHAPE, "attention_kv(): the sinks must be [heads] (%" PRId64 ")", h); return false; }
		if (!vl && core_n == 7) {   /* slot pools: the caches [S, ...], per row b a position and a slot */
			if (!rank(d, in[5], 1, "the positions (one per row, with slots)") || !rank(d, in[6], 1, "the slots")) return false;
			for (int j = 5; j < 7; j++) if (in[j]->t.dtype >= 0 && !is_int(in[j]->t.dtype)) { fail(SK_E_TYPE, "attention_kv(): the positions and the slots must be integers"); return false; }
			for (int j = 5; j < 7; j++) if (dim(in[j], 0) >= 0 && dim(in[0], 0) >= 0 && dim(in[j], 0) != dim(in[0], 0)) { fail(SK_E_SHAPE, "attention_kv(): %" PRId64 " rows, %" PRId64 " %s", dim(in[0], 0), dim(in[j], 0), j == 5 ? "positions" : "slots"); return false; }
		}
		if (std::isnan(attr_f(at, "scale")) && hd > 0) set_f(at, "scale", 1.0 / std::sqrt((double)(hd / h)));
		outs.push_back(x->t);
		outs.push_back(in[3]->t);
		outs.push_back(in[4]->t);
		return true;
	}
	case SKOP_SSM_SCAN: {
		if (!rank(d, in[0], 4, "x") || !rank(d, in[1], 3, "dt") || !rank(d, in[2], 1, "A") || !rank(d, in[3], 4, "B") || !rank(d, in[4], 4, "C") || !rank(d, in[5], 4, "the state")) return false;
		int64_t h = dim(in[0], 2), g = dim(in[3], 2);
		if (h > 0 && g > 0 && h % g) { fail(SK_E_VALUE, "ssm_scan(): %" PRId64 " heads are not a multiple of %" PRId64 " groups", h, g); return false; }
		if (n == 7) {   /* (compiler 4, item 1+4) a flat token batch: x .. C [1, N, ..], the states [S, H, P, N], the starts [S + 1] */
			if (!rank(d, in[6], 1, "the starts (one per sequence and one past the last)")) return false;
			if (in[6]->t.dtype >= 0 && !is_int(in[6]->t.dtype)) { fail(SK_E_TYPE, "ssm_scan(): the starts must be integers"); return false; }
			if (dim(in[0], 0) >= 0 && dim(in[0], 0) != 1) { fail(SK_E_SHAPE, "ssm_scan(): with starts, x is [1, N, H, P], one row of all the tokens (%" PRId64 " rows)", dim(in[0], 0)); return false; }
			if (dim(in[5], 0) >= 0 && dim(in[6], 0) >= 0 && dim(in[5], 0) + 1 != dim(in[6], 0)) { fail(SK_E_SHAPE, "ssm_scan(): %" PRId64 " starts for %" PRId64 " states (one more starts than sequences)", dim(in[6], 0), dim(in[5], 0)); return false; }
		}
		int f = in[0]->t.dtype == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32;
		outs.push_back(like(x->t, f, { dim(in[0], 0), dim(in[0], 1), h, dim(in[0], 3) }));
		Type s = in[5]->t; s.dtype = f;
		outs.push_back(s);
		return true;
	}
	case SKOP_GATED_DELTA_RULE: {
		if (!rank(d, in[0], 4, "q") || !rank(d, in[1], 4, "k") || !rank(d, in[2], 4, "v") || !rank(d, in[3], 3, "g") || !rank(d, in[4], 3, "beta") || !rank(d, in[5], 4, "the state")) return false;
		int64_t hk = dim(in[0], 2), hv = dim(in[2], 2), dk = dim(in[0], 3);
		if (hk > 0 && hv > 0 && hv % hk) { fail(SK_E_VALUE, "gated_delta_rule(): %" PRId64 " value heads are not a multiple of %" PRId64 " key heads", hv, hk); return false; }
		if (n == 7) {   /* (compiler 4, item 1+4) a flat token batch: q .. beta [1, N, ..], the states [S, ..], the starts [S + 1] */
			if (!rank(d, in[6], 1, "the starts (one per sequence and one past the last)")) return false;
			if (in[6]->t.dtype >= 0 && !is_int(in[6]->t.dtype)) { fail(SK_E_TYPE, "gated_delta_rule(): the starts must be integers"); return false; }
			if (dim(in[0], 0) >= 0 && dim(in[0], 0) != 1) { fail(SK_E_SHAPE, "gated_delta_rule(): with starts, q is [1, N, Hk, dk], one row of all the tokens (%" PRId64 " rows)", dim(in[0], 0)); return false; }
			if (dim(in[5], 0) >= 0 && dim(in[6], 0) >= 0 && dim(in[5], 0) + 1 != dim(in[6], 0)) { fail(SK_E_SHAPE, "gated_delta_rule(): %" PRId64 " starts for %" PRId64 " states (one more starts than sequences)", dim(in[6], 0), dim(in[5], 0)); return false; }
		}
		if (std::isnan(attr_f(at, "scale")) && dk > 0) set_f(at, "scale", 1.0 / std::sqrt((double)dk));
		int f = in[0]->t.dtype == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32;   /* (Float64 stays Float64) */
		outs.push_back(like(x->t, f, { dim(in[2], 0), dim(in[2], 1), hv, dim(in[2], 3) }));
		Type s = in[5]->t; s.dtype = in[5]->t.dtype == SK_FLOAT16 && f == SK_FLOAT32 ? SK_FLOAT16 : f;   /* (round 93) a Float16 state: read as Float32, the new one rounded to Float16 */
		outs.push_back(s);
		return true;
	}
	case SKOP_CAUSAL_CONV1D: {
		if (!rank(d, in[0], 3, "x") || !rank(d, in[1], 3, "the state") || !rank(d, in[2], 2, "the taps")) return false;
		int64_t k = dim(in[2], 1), s = dim(in[1], 2);
		if (k > 0 && s >= 0 && s != k - 1) { fail(SK_E_VALUE, "causal_conv1d(): the state holds %" PRId64 " inputs, the taps need %" PRId64, s, k - 1); return false; }
		if (n == 4) {   /* (compiler 4, item 1+4) a flat token batch: x [1, N, C], the states [S, C, K-1], the starts [S + 1] */
			if (!rank(d, in[3], 1, "the starts (one per sequence and one past the last)")) return false;
			if (in[3]->t.dtype >= 0 && !is_int(in[3]->t.dtype)) { fail(SK_E_TYPE, "causal_conv1d(): the starts must be integers"); return false; }
			if (dim(in[0], 0) >= 0 && dim(in[0], 0) != 1) { fail(SK_E_SHAPE, "causal_conv1d(): with starts, x is [1, N, C], one row of all the tokens (%" PRId64 " rows)", dim(in[0], 0)); return false; }
			if (dim(in[1], 0) >= 0 && dim(in[3], 0) >= 0 && dim(in[1], 0) + 1 != dim(in[3], 0)) { fail(SK_E_SHAPE, "causal_conv1d(): %" PRId64 " starts for %" PRId64 " states (one more starts than sequences)", dim(in[3], 0), dim(in[1], 0)); return false; }
		}
		outs.push_back(x->t);
		Type st = in[1]->t;
		st.dtype = x->t.dtype;
		outs.push_back(st);
		return true;
	}
	case SKOP_RMS_NORM_GRAD: outs.push_back(in[1]->t); outs.push_back(in[2]->t); return true;   /* dy, x, w: dx, dw */
	case SKOP_SOFTMAX_GRAD: case SKOP_SILU_GRAD: case SKOP_ROPE_GRAD: case SKOP_GELU_GRAD: outs.push_back(in[1]->t); return true;   /* dy, x, ...: dx */
	case SKOP_CROSS_ENTROPY: {   /* logits [..., V], targets [...]: -log_softmax(logits)[target], its mean, sum or every one (Float32, Float64 for Float64) */
		int64_t red = attr_i(at, "reduction");
		if (red < 0 || red > 2) { fail(SK_E_VALUE, "cross_entropy(): the reduction is 0 (mean), 1 (sum) or 2 (none), not %" PRId64, red); return false; }
		if (x->t.ndim == 0) { fail(SK_E_SHAPE, "cross_entropy(): the logits need an axis of classes"); return false; }
		if (x->t.ndim > 0 && in[1]->t.ndim >= 0) {
			bool ok = in[1]->t.ndim == x->t.ndim - 1;
			for (int a = 0; ok && a < in[1]->t.ndim; a++) ok = x->t.dims[a] < 0 || in[1]->t.dims[a] < 0 || x->t.dims[a] == in[1]->t.dims[a];
			if (!ok) { fail(SK_E_SHAPE, "cross_entropy(): the targets have the shape of the logits without their last axis (the classes)"); return false; }
		}
		if (in[1]->t.dtype >= 0 && !is_int(in[1]->t.dtype)) { fail(SK_E_TYPE, "cross_entropy(): the targets must be integers"); return false; }
		Type t = x->t;
		t.ndim = 0;
		if (red == 2) t = in[1]->t;
		t.dtype = x->t.dtype == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32;
		outs.push_back(t);
		return true;
	}
	case SKOP_CROSS_ENTROPY_GRAD: outs.push_back(in[1]->t); return true;   /* dy, logits, targets: dlogits */
	case SKOP_CONV2D_GRAD:   /* dy, x, w: dx, dw */
		if (!rank(d, in[0], 4, "dy") || !rank(d, in[1], 4, "x") || !rank(d, in[2], 4, "the weight")) return false;
		outs.push_back(in[1]->t); outs.push_back(in[2]->t); return true;
	case SKOP_BATCH_NORM: {   /* x [N, C, ...], weight [C], bias [C]: y, mean [C], var [C] */
		if (!is_floatish(x->t.dtype)) { fail(SK_E_TYPE, "batch_norm(): x must be of a floating point dtype, not %s", dtname(x->t.dtype)); return false; }
		if (x->t.ndim >= 0 && x->t.ndim < 2) { fail(SK_E_SHAPE, "batch_norm(): x needs a channel axis ([N, C, ...]), it has %d dimensions", x->t.ndim); return false; }
		const int64_t c = dim(x, 1);
		for (uint32_t k = 1; k < n; k++) {
			if (!rank(d, in[k], 1, k == 1 ? "the weight" : "the bias")) return false;
			if (!is_floatish(in[k]->t.dtype)) { fail(SK_E_TYPE, "batch_norm(): %s must be of a floating point dtype", k == 1 ? "the weight" : "the bias"); return false; }
			if (dim(in[k], 0) >= 0 && c >= 0 && dim(in[k], 0) != c) { fail(SK_E_SHAPE, "batch_norm(): %s has %" PRId64 " values, x %" PRId64 " channels", k == 1 ? "the weight" : "the bias", dim(in[k], 0), c); return false; }
		}
		outs.push_back(x->t);
		Type st = x->t;
		st.ndim = 1; st.dims[0] = c; st.dtype = x->t.dtype == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32;
		outs.push_back(st); outs.push_back(st);
		return true;
	}
	case SKOP_BATCH_NORM_GRAD: case SKOP_LAYER_NORM_GRAD:   /* dy, x, weight, bias: dx, dweight, dbias */
		outs.push_back(in[1]->t); outs.push_back(in[2]->t); outs.push_back(in[3]->t); return true;
	case SKOP_ADAMW:   /* p, g, m, v, t[, lr, beta1, beta2, eps, weight_decay]: p, m, v */
		if (n != 5 && n != 10) { fail(SK_E_VALUE, "adamw(): p, g, m, v, t and, as values of the run, all five of lr, beta1, beta2, eps, weight_decay or none (%u operands given)", n); return false; }
		for (uint32_t k = 4; k < n; k++) if (in[k]->t.ndim > 0) { fail(SK_E_SHAPE, "adamw(): operand %u (the step or a hyperparameter) must be 0-d", k); return false; }
		outs.push_back(in[0]->t); outs.push_back(in[2]->t); outs.push_back(in[3]->t); return true;
	case SKOP_SET_ROWS: {   /* pool [S, ...], indices [B] (integers), rows [B, ...]: the pool */
		const sk_expr *ix = in[1], *rw = in[2];
		if (ix->t.dtype >= 0 && !is_int(ix->t.dtype)) { fail(SK_E_TYPE, "set_rows(): the indices must be integers"); return false; }
		if (!rank(d, ix, 1, "the indices")) return false;
		if (x->t.ndim == 0) { fail(SK_E_SHAPE, "set_rows(): the pool needs a leading axis of rows"); return false; }
		if (x->t.ndim >= 0 && !rank(d, rw, x->t.ndim, "the rows")) return false;
		if (x->t.dtype >= 0 && rw->t.dtype >= 0 && x->t.dtype != rw->t.dtype) { fail(SK_E_TYPE, "set_rows(): rows of %s for a pool of %s", dtname(rw->t.dtype), dtname(x->t.dtype)); return false; }
		for (int a = 1; a < x->t.ndim && a < rw->t.ndim; a++)
			if (x->t.dims[a] >= 0 && rw->t.dims[a] >= 0 && x->t.dims[a] != rw->t.dims[a]) { fail(SK_E_SHAPE, "set_rows(): a row of the pool has dimension %d of %" PRId64 ", a row given %" PRId64, a, x->t.dims[a], rw->t.dims[a]); return false; }
		if (dim(ix, 0) >= 0 && dim(rw, 0) >= 0 && dim(ix, 0) != dim(rw, 0)) { fail(SK_E_SHAPE, "set_rows(): %" PRId64 " indices for %" PRId64 " rows", dim(ix, 0), dim(rw, 0)); return false; }
		outs.push_back(x->t);
		return true;
	}
	case SKOP_PHILOX: {   /* seed, offset (integers, 0-d): UInt32 [shape] */
		const sk_attr *sh = at.find("shape");
		for (uint32_t k = 0; k < 2; k++) {
			if (in[k]->t.dtype >= 0 && !is_int(in[k]->t.dtype)) { fail(SK_E_TYPE, "philox(): the seed and the offset are integers"); return false; }
			if (in[k]->t.ndim > 0) { fail(SK_E_SHAPE, "philox(): the seed and the offset are 0-d"); return false; }
		}
		if (sh->u.ints.count > MAX_NDIM) { fail(SK_E_VALUE, "philox(): more than %d dimensions", MAX_NDIM); return false; }
		Type t;
		t.dtype = SK_UINT32;
		t.ndim = (int)sh->u.ints.count;
		for (int a = 0; a < t.ndim; a++) { if (sh->u.ints.data[a] < 0) { fail(SK_E_VALUE, "philox(): a dimension of %" PRId64, sh->u.ints.data[a]); return false; } t.dims[a] = sh->u.ints.data[a]; }
		outs.push_back(t);
		return true;
	}
	case SKOP_SHARD: {   /* x; axes: per dimension a mesh axis (0, 1, ...) or -1 */
		const sk_attr *ax = at.find("axes");
		if (x->t.ndim >= 0 && (int64_t)ax->u.ints.count != x->t.ndim) { fail(SK_E_VALUE, "shard(): %zu axes for a tensor of rank %d (one per dimension: a mesh axis, or -1)", ax->u.ints.count, x->t.ndim); return false; }
		for (size_t k = 0; k < ax->u.ints.count; k++) {
			if (ax->u.ints.data[k] < -1) { fail(SK_E_VALUE, "shard(): a mesh axis is 0, 1, ... (or -1: the dimension whole), not %" PRId64, ax->u.ints.data[k]); return false; }
			for (size_t j = 0; j < k; j++) if (ax->u.ints.data[k] >= 0 && ax->u.ints.data[j] == ax->u.ints.data[k]) { fail(SK_E_VALUE, "shard(): mesh axis %" PRId64 " splits two dimensions", ax->u.ints.data[k]); return false; }
		}
		outs.push_back(x->t);
		return true;
	}
	case SKOP_ATTENTION_GRAD: {   /* q, k, v, dy (the gradient of attention's result), mask: dq, dk, dv */
		if (!rank(d, in[0], 4, "q") || !rank(d, in[1], 4, "k") || !rank(d, in[2], 4, "v") || !rank(d, in[3], 4, "dy")) return false;
		if (std::isnan(attr_f(at, "scale")) && dim(in[0], 3) > 0) set_f(at, "scale", 1.0 / std::sqrt((double)dim(in[0], 3)));
		outs.push_back(in[0]->t); outs.push_back(in[1]->t); outs.push_back(in[2]->t);
		return true;
	}
	case SKOP_MATMUL_NBITS: {
		int64_t nn = attr_i(at, "N"), kk = attr_i(at, "K"), bs = attr_i(at, "block_size"), bits = attr_i(at, "bits");
		if (bits != 4) { fail(SK_E_VALUE, "matmul_nbits(): only 4 bits"); return false; }
		if (nn < 1 || kk < 1 || bs < 2 || kk % bs) { fail(SK_E_VALUE, "matmul_nbits(): K (%" PRId64 ") must be a multiple of block_size (%" PRId64 ")", kk, bs); return false; }
		if (in[1]->t.dtype >= 0 && in[1]->t.dtype != SK_UINT4) { fail(SK_E_TYPE, "matmul_nbits(): the weight must be UInt4"); return false; }
		if (n == 4 && in[3]->t.dtype >= 0 && in[3]->t.dtype != SK_UINT4) { fail(SK_E_TYPE, "matmul_nbits(): the zero points must be UInt4"); return false; }
		if (x->t.ndim == 0) { fail(SK_E_VALUE, "matmul_nbits(): x needs a feature axis"); return false; }
		if (dim(x, x->t.ndim - 1) >= 0 && dim(x, x->t.ndim - 1) != kk) { fail(SK_E_VALUE, "matmul_nbits(): x has %" PRId64 " features, K is %" PRId64, dim(x, x->t.ndim - 1), kk); return false; }
		Type t = x->t;
		if (t.ndim > 0) t.dims[t.ndim - 1] = nn;
		outs.push_back(t);
		return true;
	}
	case SKOP_CONV2D: {   /* x [N, C, H, W], w [O, C / groups, KH, KW], bias [O]: [N, O, Ho, Wo] in the dtype x and w promote to */
		const sk_expr *w = in[1];
		if (!rank(d, x, 4, "x") || !rank(d, w, 4, "the weight") || (n > 2 && !rank(d, in[2], 1, "the bias"))) return false;
		for (uint32_t k = 0; k < n; k++) if (!is_floatish(in[k]->t.dtype)) { fail(SK_E_TYPE, "conv2d(): %s must be of a floating point dtype, not %s", k == 0 ? "x" : k == 1 ? "the weight" : "the bias", dtname(in[k]->t.dtype)); return false; }
		const int64_t sh = attr_i(at, "stride_h"), sw = attr_i(at, "stride_w"), ph = attr_i(at, "pad_h"), pw = attr_i(at, "pad_w"), dh = attr_i(at, "dilation_h"), dw = attr_i(at, "dilation_w"), g = attr_i(at, "groups");
		const int64_t lim = (int64_t)1 << 30;
		if (sh < 1 || sw < 1 || sh > lim || sw > lim) { fail(SK_E_VALUE, "conv2d(): the strides (%" PRId64 ", %" PRId64 ") must be positive", sh, sw); return false; }
		if (dh < 1 || dw < 1 || dh > lim || dw > lim) { fail(SK_E_VALUE, "conv2d(): the dilations (%" PRId64 ", %" PRId64 ") must be positive", dh, dw); return false; }
		if (ph < 0 || pw < 0 || ph > lim || pw > lim) { fail(SK_E_VALUE, "conv2d(): the padding (%" PRId64 ", %" PRId64 ") must not be negative", ph, pw); return false; }
		if (g < 1) { fail(SK_E_VALUE, "conv2d(): groups %" PRId64 " must be positive", g); return false; }
		const int64_t c = dim(x, 1), o = dim(w, 0), cg = dim(w, 1);
		if (c >= 0 && c % g) { fail(SK_E_SHAPE, "conv2d(): %" PRId64 " input channels do not divide into %" PRId64 " groups", c, g); return false; }
		if (o >= 0 && o % g) { fail(SK_E_SHAPE, "conv2d(): %" PRId64 " output channels do not divide into %" PRId64 " groups", o, g); return false; }
		if (c >= 0 && cg >= 0 && cg != c / g) { fail(SK_E_SHAPE, "conv2d(): the weight has %" PRId64 " input channels per group, x %" PRId64 " in %" PRId64 " groups", cg, c, g); return false; }
		if (n > 2 && dim(in[2], 0) >= 0 && o >= 0 && dim(in[2], 0) != o) { fail(SK_E_SHAPE, "conv2d(): the bias has %" PRId64 " values, the weight %" PRId64 " output channels", dim(in[2], 0), o); return false; }
		Type t = x->t;
		if (x->t.dtype >= 0 && w->t.dtype >= 0) {
			Err e;
			if ((t.dtype = promote(x->t.dtype, w->t.dtype, &e)) == -2) { fail_err(e); return false; }
		} else t.dtype = -1;
		t.ndim = 4;
		t.dims[0] = dim(x, 0);
		t.dims[1] = o;
		for (int a = 0; a < 2; a++) {
			const int64_t size = dim(x, 2 + a), k = dim(w, 2 + a), s = a ? sw : sh, p = a ? pw : ph, dl = a ? dw : dh;
			t.dims[2 + a] = -1;
			if (k == 0) { fail(SK_E_SHAPE, "conv2d(): a kernel of size 0"); return false; }
			if (size < 0 || k < 0) continue;
			if (k > lim || size > lim) { fail(SK_E_SHAPE, "conv2d(): sizes above 2^30"); return false; }
			const int64_t span = size + 2 * p - dl * (k - 1) - 1;
			if (span < 0) { fail(SK_E_SHAPE, "conv2d(): the kernel (%" PRId64 " with dilation %" PRId64 ") is larger than the padded input (%" PRId64 ")", k, dl, size + 2 * p); return false; }
			t.dims[2 + a] = span / s + 1;
		}
		outs.push_back(t);
		return true;
	}
	case SKOP_GROUP_NORM: {
		if (!is_floatish(x->t.dtype)) { fail(SK_E_TYPE, "group_norm(): x must be of a floating point dtype, not %s", dtname(x->t.dtype)); return false; }
		if (x->t.ndim >= 0 && x->t.ndim < 2) { fail(SK_E_SHAPE, "group_norm(): x needs a channel axis ([N, C, ...]), it has %d dimensions", x->t.ndim); return false; }
		const int64_t g = attr_i(at, "groups"), c = dim(x, 1);
		if (g < 1) { fail(SK_E_VALUE, "group_norm(): groups %" PRId64 " must be positive", g); return false; }
		if (c >= 0 && c % g) { fail(SK_E_SHAPE, "group_norm(): %" PRId64 " channels do not divide into %" PRId64 " groups", c, g); return false; }
		for (uint32_t k = 1; k < n; k++) {
			if (!rank(d, in[k], 1, k == 1 ? "the weight" : "the bias")) return false;
			if (!is_floatish(in[k]->t.dtype)) { fail(SK_E_TYPE, "group_norm(): %s must be of a floating point dtype", k == 1 ? "the weight" : "the bias"); return false; }
			if (dim(in[k], 0) >= 0 && c >= 0 && dim(in[k], 0) != c) { fail(SK_E_SHAPE, "group_norm(): %s has %" PRId64 " values, x %" PRId64 " channels", k == 1 ? "the weight" : "the bias", dim(in[k], 0), c); return false; }
		}
		outs.push_back(x->t);
		return true;
	}
	}
	fail(SK_E_INTERNAL, "not a named operation: %d", op);
	return false;
}

/* ---- decompositions ---- */

struct Dec : Builder {
	using Builder::Builder;

	Ref mean_last(const Ref &x)
	{
		int nd = ndim(x);
		Item n = dim(x, nd - 1);
		return div(sum1(x, nd - 1, true), n.is_int ? Opd(n.v) : Opd(mul(1, n.e)));
	}
	Ref rsqrt(const Opd &x) { return un("reciprocal", Ref(un("sqrt", x))); }
	Ref silu(const Ref &x) { return apply("silu", { x }); }
	Ref sigmoid(const Ref &x) { return un("sigmoid", x); }
	Ref ex(const Opd &x) { return un("exp", x); }
	Ref neg(const Opd &x) { return un("neg", x); }
	std::vector<Range> all(int n) { return std::vector<Range>((size_t)n); }
	Range rng(const bld::Bound &a, const bld::Bound &b) { Range r; r.start = a; r.stop = b; return r; }
	/* reshape(arange(0, n), [1 .. n at axis .. 1]) */
	Ref iota(int nd, int axis, const Item &n)
	{
		Items s((size_t)nd, Item(1));
		s[(size_t)axis] = n;
		return reshape(arange(0, n.opd(), 1, SK_INT64), s);
	}
	Ref l2(const Ref &x) { return mul(x, rsqrt(add(sum1(mul(x, x), ndim(x) - 1, true), 1e-6))); }
	Ref repeat_interleave(const Ref &x, int64_t times, int ax)
	{
		if (times == 1) return x;
		Items s = dims(x), before(s.begin(), s.begin() + ax + 1), after(s.begin() + ax + 1, s.end()), target, joined(s.begin(), s.begin() + ax);
		Items ex1 = before;
		ex1.push_back(Item(1));
		ex1.insert(ex1.end(), after.begin(), after.end());
		target = before;
		target.push_back(Item(times));
		target.insert(target.end(), after.begin(), after.end());
		if (!s[(size_t)ax].is_int) raise(SK_E_VALUE, "repeat_interleave() needs a known dimension");
		joined.push_back(Item(s[(size_t)ax].v * times));
		joined.insert(joined.end(), after.begin(), after.end());
		return reshape(broadcast_to(reshape(x, ex1), target), joined);
	}
	int64_t known(const Item &i, const char *what) { if (!i.is_int) raise(SK_E_VALUE, "%s must be known when the graph is built", what); return i.v; }
};

/* rope's tables within one expansion (RopeMemoScope) */
struct RopeMemo { Ref pos, ff; double theta, af; int64_t rd; bool il, f64; Ref cs, sn; };
struct Memos { std::vector<RopeMemo> v; };
thread_local Memos *tl_rope_memo = nullptr;

/* a Float32 vector constant of the decomposition (its own bytes) */
struct F32Vec { DLManagedTensorVersioned m; int64_t shape[1]; std::vector<float> v; };
Ref f32_vector(Dec &b, const std::vector<float> &v)
{
	F32Vec *c = new F32Vec;
	memset(&c->m, 0, sizeof c->m);
	c->v = v.empty() ? std::vector<float>(1) : v;
	c->shape[0] = (int64_t)v.size();
	c->m.version.major = DLPACK_MAJOR_VERSION; c->m.version.minor = DLPACK_MINOR_VERSION;
	c->m.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
	c->m.manager_ctx = c;
	c->m.deleter = [](DLManagedTensorVersioned *t) { delete (F32Vec *)t->manager_ctx; };
	c->m.dl_tensor.device = { kDLCPU, 0 };
	c->m.dl_tensor.ndim = 1;
	c->m.dl_tensor.dtype = { kDLFloat, 32, 1 };
	c->m.dl_tensor.shape = c->shape;
	c->m.dl_tensor.data = c->v.data();
	sk_expr *e = nullptr;
	if (sk_constant(b.ctx, &c->m, &e) != SK_OK) { c->m.deleter(&c->m); raise_last(); }
	return Ref(e);
}

int compute_of(int in) { return in == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32; }   /* the named operations compute in Float32, Float64 in Float64 */

Ref rms_norm(Dec &b, const Ref &x, const Ref *w, double eps, bool offset, bool before)
{
	int in = dtype(x), c = compute_of(in);
	Ref h = in == c ? x : b.cast(x, c);

	h = b.mul(h, b.rsqrt(b.add(b.mean_last(b.mul(h, h)), eps)));
	if (before && in >= 0 && in != c) h = b.cast(h, in);
	if (w) {
		int hd = dtype(h);
		Ref wv = dtype(*w) == hd ? *w : b.cast(*w, hd >= 0 ? hd : c);
		h = b.mul(h, offset ? b.add(wv, 1.0) : wv);
	}
	return in >= 0 && dtype(h) != in ? b.cast(h, in) : h;
}

Ref softmax(Dec &b, const Ref &x, int64_t axis)
{
	int in = dtype(x), c = compute_of(in), nd = ndim(x);
	Ref h = in == c ? x : b.cast(x, c);
	if (axis < 0) axis += nd;
	Ref e = b.ex(b.sub(h, b.max1(h, axis, true)));
	Ref p = b.div(e, b.sum1(e, axis, true));
	return in >= 0 && dtype(p) != in ? b.cast(p, in) : p;
}

/* the attention of q [B, Hq, Tq, D] over k [B, Hk, S, D], v [B, Hk, S, Dv]: the query heads of a group are a batch dimension of the
 * products (the key and value heads are not repeated); scores and softmax in Float32 */
Ref attention(Dec &b, const Ref &q, const Ref &k, const Ref &v, const Ref *mask, double scale, double softcap = 0, const Ref *sinks = nullptr)
{
	Items qd = b.dims(q), kd = b.dims(k), vd = b.dims(v);
	int64_t hq = b.known(qd[1], "the number of query heads"), hk = b.known(kd[1], "the number of key heads");
	Item bb = qd[0], tq = qd[2], d = qd[3], s = kd[2], dv = vd[3];
	if (hk <= 0 || hq % hk) raise(SK_E_SHAPE, "attention(): %lld query heads in groups over %lld key heads", (long long)hq, (long long)hk);   /* (0 key heads: a division by zero, round 56) */
	int64_t g = hq / hk;
	int in = dtype(q);
	Ref q5 = b.reshape(q, { bb, hk, g, tq, d });
	Ref k5 = b.permute(b.reshape(k, { bb, hk, 1, s, d }), { 0, 1, 2, 4, 3 });
	int c = compute_of(in);
	Ref sc = b.mul(b.cast(b.matmul(q5, k5), c), scale);
	if (softcap != 0) sc = b.mul(b.un("tanh", Ref(b.div(sc, softcap))), softcap);   /* (Gemma 2) scores = cap * tanh(scores / cap), before the mask */

	if (mask) {
		Ref m = ndim(*mask) == 2 ? b.reshape(*mask, { 1, 1, 1, tq, s }) : b.reshape(*mask, { bb, 1, 1, tq, s });
		sc = b.add(sc, b.where(m, -INFINITY, b.full(Items{}, 0.0, c)));   /* true: masked, not looked at (PyTorch's attn_mask); an additive mask: the select on [Tq, S] only, sc + 0 is sc, sc - inf is -inf */
	}
	Ref mx = b.max1(sc, 4, true), den;
	Ref sk;
	if (sinks) {   /* (gpt-oss) a sink per query head: a key with that score and a zero value, in the softmax's maximum and its sum */
		sk = b.reshape(dtype(*sinks) == c ? *sinks : b.cast(*sinks, c), { 1, hk, g, 1, 1 });
		mx = b.maximum(mx, sk);
	}
	Ref e = b.ex(b.sub(sc, mx));
	den = b.sum1(e, 4, true);
	if (sinks) den = b.add(den, b.ex(b.sub(sk, mx)));
	Ref p = b.div(e, den);
	if (in >= 0 && in != c) p = b.cast(p, in);
	return b.reshape(b.matmul(p, b.reshape(v, { bb, hk, 1, s, dv })), { bb, hq, tq, dv });
}

/* attention_kv with slot pools: q, k, v [B, T, ..], the caches [S, Hk, MAX, D] (or [S, MAX, Hk, D]), positions [B], slots [B]. Row b reads its slot's
 * cache, writes its T keys and values at positions[b] .. positions[b] + T - 1 (entry m takes token m - positions[b], a gather from the B * T rows),
 * attends causally over it, and the caches go back with set_rows */
std::vector<Ref> attention_kv_slots(Dec &b, const std::vector<Ref> &o, const AttrList &at)
{
	const Ref &q = o[0], &k = o[1], &v = o[2], &kp = o[3], &vp = o[4], &pos = o[5], &slots = o[6];
	Items qd = b.dims(q), cd = b.dims(kp);
	int64_t h = attr_i(at, "heads"), hk = attr_i(at, "kv_heads"), d = b.known(qd[2], "the feature dimension of q") / h;
	bool bypos = attr_i(at, "cache_layout") == 1;
	Item bb = qd[0], t = qd[1], mx = bypos ? cd[1] : cd[2];
	Item bt = bb.is_int && t.is_int ? Item(bb.v * t.v) : Item(b.mul(bb.opd(), t.opd()));
	Ref p = b.reshape(b.cast(pos, SK_INT64), { bb, 1 });
	Ref rel = b.sub(b.iota(2, 1, mx), p);                                                   /* [B, MAX]: the token entry m takes */
	Ref inw = b.bin("bitwise_and", b.less((int64_t)-1, rel), b.less(rel, t.opd()));
	Ref src = b.add(b.mul(b.iota(2, 0, bb), t.opd()), b.where(inw, rel, (int64_t)0));       /* [B, MAX]: its row of the B * T */
	auto write = [&](const Ref &x, const Ref &pool) {
		Ref c = b.take(pool, slots, 0);                                                       /* [B, ..]: the rows' caches */
		Ref g = b.take(b.reshape(x, { bt, hk, d }), src, 0);                                  /* [B, MAX, Hk, D] */
		if (!bypos) g = b.permute(g, { 0, 2, 1, 3 });
		Ref m = bypos ? b.reshape(inw, { bb, mx, 1, 1 }) : b.reshape(inw, { bb, 1, mx, 1 });
		return b.where(m, g, c);
	};
	Ref kc = write(k, kp), vc = write(v, vp);
	Ref kh = bypos ? b.permute(kc, { 0, 2, 1, 3 }) : kc, vh = bypos ? b.permute(vc, { 0, 2, 1, 3 }) : vc;
	Ref qp = b.add(b.reshape(p, { bb, 1, 1, 1 }), b.iota(4, 2, t)), km = b.iota(4, 3, mx);
	Ref mask = b.less(qp, km);                                                               /* [B, 1, T, MAX]: masked, the keys after the token */
	if (int64_t w = attr_i(at, "window")) mask = b.bin("bitwise_or", mask, b.less(km, b.sub(qp, w - 1)));   /* and those window or more before it */
	Ref q4 = b.permute(b.reshape(q, { bb, t, h, d }), { 0, 2, 1, 3 });
	std::vector<sk_attr> sa{ Builder::a_float("scale", attr_f(at, "scale")), Builder::a_float("softcap", attr_f(at, "softcap")) };
	std::vector<bld::Opd> ao{ q4, kh, vh, mask };
	if (attr_i(at, "sinks")) ao.push_back(o.back());
	Ref a = b.apply("attention", ao, sa);
	return { b.reshape(b.permute(a, { 0, 2, 1, 3 }), { bb, t, Item(h * d) }), b.apply("set_rows", { kp, slots, kc }), b.apply("set_rows", { vp, slots, vc }) };
}

/* (compiler 4, item 1+4) attention_kv over a flat token batch (FlashAttention's varlen, vLLM's flat batch): q, k, v [1, N, ..], the caches pools
 * [S', Hk, MAX, D] (or [S', MAX, Hk, D]); sequence s is the tokens starts[s] .. starts[s + 1] - 1, from position positions[s] of the slot slots[s].
 * Its slot's cache takes its keys and values at positions[s] .., each token attends causally over its own sequence's cache up to its position.
 * The reference: the rows' caches written as attention_kv_slots's, then the tokens in blocks of one sequence, a block's queries over its cache */
static std::vector<Ref> attention_kv_varlen(Dec &b, const std::vector<Ref> &o, const AttrList &at)
{
	const Ref &q = o[0], &k = o[1], &v = o[2], &kp = o[3], &vp = o[4], &slots = o[6];
	Items qd = b.dims(q), cd = b.dims(kp), sd = b.dims(o[5]);
	int64_t h = attr_i(at, "heads"), hk = attr_i(at, "kv_heads"), d = b.known(qd[2], "the feature dimension of q") / h;
	bool bypos = attr_i(at, "cache_layout") == 1;
	Item n = qd[1], ns = sd[0], mx = bypos ? cd[1] : cd[2];
	Ref pos = b.cast(o[5], SK_INT64), st = b.cast(o[7], SK_INT64);
	Ref st0 = b.slice(st, { bld::Range{ bld::Bound((int64_t)0), bld::Bound(ns), 1 } }), st1 = b.slice(st, { bld::Range{ bld::Bound((int64_t)1), bld::Bound(), 1 } });   /* [S]: each sequence's first token, and one past its last */
	/* the caches: entry m of sequence s takes token starts[s] + m - positions[s], where that is one of its tokens */
	Ref p = b.reshape(pos, { ns, 1 });
	Ref rel = b.sub(b.iota(2, 1, mx), p);                                                            /* [S, MAX] */
	Ref inw = b.bin("bitwise_and", b.less((int64_t)-1, rel), b.less(rel, b.reshape(b.sub(st1, st0), { ns, 1 })));
	Ref src = b.add(b.reshape(st0, { ns, 1 }), b.where(inw, rel, (int64_t)0));                        /* [S, MAX]: its token of the N */
	auto write = [&](const Ref &x, const Ref &pool) {
		Ref c = b.take(pool, slots, 0);
		Ref g = b.take(b.reshape(x, { n, hk, d }), b.where(inw, src, (int64_t)0), 0);                    /* [S, MAX, Hk, D] */
		if (!bypos) g = b.permute(g, { 0, 2, 1, 3 });
		Ref m = bypos ? b.reshape(inw, { ns, mx, 1, 1 }) : b.reshape(inw, { ns, 1, mx, 1 });
		return b.where(m, g, c);
	};
	Ref kc = write(k, kp), vc = write(v, vp);
	/* every token: its sequence (those that end at or before it) */
	Ref ti = b.iota(1, 0, n);                                                                            /* [N] */
	Ref seq = b.sub(ns.opd(), b.sum1(b.cast(b.less(b.reshape(ti, { n, 1 }), b.reshape(st1, { 1, ns })), SK_INT64), 1, false));
	std::vector<sk_attr> sa{ Builder::a_float("scale", attr_f(at, "scale")), Builder::a_float("softcap", attr_f(at, "softcap")) };
	/* every token a row of one query over its sequence's cache: [N, Hk, MAX, D] gathered. Where that is 2^31 elements or more (a 32-bit index's
	 * reach: qwen3_5-tiny's pass of 1,072 tokens at 32,768 positions, issue #24's Generator, refused on ggml) the blocks below instead */
	/* (the token count's largest value: the plan's bound where the plan serves a range of counts) */
	int64_t nmax = n.is_int ? n.v : -1;
	if (!n.is_int && bld::tl_dim_max) { auto it = bld::tl_dim_max->find(q.p); if (it != bld::tl_dim_max->end() && it->second.size() > 1) nmax = it->second[1]; }
	if (!mx.is_int || nmax < 0 || (double)nmax * (double)mx.v * (double)(hk * d) < 2147483648.0) {
		Ref tpos = b.add(b.take(pos, seq, 0), b.sub(ti, b.take(st0, seq, 0)));                          /* [N] */
		Ref kh = b.take(bypos ? b.permute(kc, { 0, 2, 1, 3 }) : kc, seq, 0), vh = b.take(bypos ? b.permute(vc, { 0, 2, 1, 3 }) : vc, seq, 0);   /* [N, Hk, MAX, D] */
		Ref qp = b.reshape(tpos, { n, 1, 1, 1 }), km = b.iota(4, 3, mx);
		Ref mask = b.less(qp, km);                                                                       /* [N, 1, 1, MAX] */
		if (int64_t w = attr_i(at, "window")) mask = b.bin("bitwise_or", mask, b.less(km, b.sub(qp, w - 1)));
		std::vector<bld::Opd> ao{ b.reshape(q, { n, h, 1, d }), kh, vh, mask };
		if (attr_i(at, "sinks")) ao.push_back(o.back());
		Ref a = b.apply("attention", ao, sa);                                                            /* [N, H, 1, D] */
		return { b.reshape(a, { Item(1), n, Item(h * d) }), b.apply("set_rows", { kp, slots, kc }), b.apply("set_rows", { vp, slots, vc }) };
	}
	/* (compiler 4) the tokens in blocks of VB of one sequence each, a block a row of VB queries over its sequence's cache (the plugin's form on
	 * ggml-cuda, FlashAttention varlen's tiles): a sequence of L tokens takes ceil(L / VB) blocks, so NB = ceil(N / VB) + S blocks hold any
	 * batch: [NB, Hk, MAX, D] gathered, 100 blocks for that pass. Its count of blocks is no polynomial of N: a plan for a bound is not made of it,
	 * a plan per count is (the per-token form keeps one) */
	constexpr int64_t VB = 16;
	const Item nb = n.is_int && ns.is_int ? Item((n.v + VB - 1) / VB + ns.v) : Item(b.add(b.bin("floor_divide", b.add(n.opd(), VB - 1), VB), ns.opd()));
	Ref len = b.sub(st1, st0);                                                                           /* [S] */
	Ref nbs = b.bin("floor_divide", b.add(len, VB - 1), VB);                                             /* [S]: its blocks */
	Ref upto = b.cast(b.less(b.iota(2, 1, ns), b.add(b.iota(2, 0, ns), 1)), SK_INT64);                /* [S, S']: s' <= s */
	Ref cbe = b.sum1(b.mul(upto, b.reshape(nbs, { Item(1), ns })), 1, false), cb0 = b.sub(cbe, nbs);   /* [S]: its blocks' end and start */
	Ref bj = b.iota(1, 0, nb);                                                                           /* [NB] */
	Ref bseq = b.sum1(b.cast(b.less(b.reshape(cbe, { Item(1), ns }), b.add(b.reshape(bj, { nb, 1 }), 1)), SK_INT64), 1, false);   /* [NB]: the sequences whose blocks end at or before it */
	Ref bok = b.less(bseq, ns.opd());
	Ref bs = b.where(bok, bseq, (int64_t)0);
	Ref bfirst = b.add(b.take(st0, bs, 0), b.mul(b.sub(bj, b.take(cb0, bs, 0)), VB));                 /* [NB]: its first token */
	Ref tk = b.add(b.reshape(bfirst, { nb, Item(1) }), b.iota(2, 1, Item(VB)));                       /* [NB, VB] */
	Ref tok = b.bin("bitwise_and", b.reshape(bok, { nb, Item(1) }), b.less(tk, b.reshape(b.take(st1, bs, 0), { nb, Item(1) })));
	Ref tki = b.where(tok, tk, (int64_t)0);
	/* its tokens' positions (a block's padding at 0: a key to attend to, its rows read by no token) */
	Ref tpos = b.where(tok, b.add(b.reshape(b.take(pos, bs, 0), { nb, Item(1) }), b.sub(tk, b.reshape(b.take(st0, bs, 0), { nb, Item(1) }))), (int64_t)0);
	Ref kh = b.take(bypos ? b.permute(kc, { 0, 2, 1, 3 }) : kc, bs, 0), vh = b.take(bypos ? b.permute(vc, { 0, 2, 1, 3 }) : vc, bs, 0);   /* [NB, Hk, MAX, D] */
	Ref qp = b.reshape(tpos, { nb, Item(1), Item(VB), Item(1) }), km = b.iota(4, 3, mx);
	Ref mask = b.less(qp, km);                                                                           /* [NB, 1, VB, MAX] */
	if (int64_t w = attr_i(at, "window")) mask = b.bin("bitwise_or", mask, b.less(km, b.sub(qp, w - 1)));
	Item nbv = nb.is_int ? Item(nb.v * VB) : Item(b.mul(nb.opd(), VB));
	Ref qb = b.take(b.reshape(q, { n, Item(h * d) }), b.reshape(tki, { nbv }), 0);                     /* [NB * VB, H * D] */
	Ref q4 = b.permute(b.reshape(qb, { nb, Item(VB), Item(h), Item(d) }), { 0, 2, 1, 3 });             /* [NB, H, VB, D] */
	std::vector<bld::Opd> ao{ q4, kh, vh, mask };
	if (attr_i(at, "sinks")) ao.push_back(o.back());
	Ref a = b.reshape(b.permute(b.apply("attention", ao, sa), { 0, 2, 1, 3 }), { nbv, Item(h * d) });   /* [NB * VB, H * D] */
	/* every token: its block and place there */
	Ref within = b.sub(ti, b.take(st0, seq, 0));
	Ref at_ = b.add(b.mul(b.add(b.take(cb0, seq, 0), b.bin("floor_divide", within, VB)), VB), b.bin("remainder", within, VB));
	return { b.reshape(b.take(a, at_, 0), { Item(1), n, Item(h * d) }), b.apply("set_rows", { kp, slots, kc }), b.apply("set_rows", { vp, slots, vc }) };
}

/* (compiler 4, item 1+4) the flat token batch's sequences: starts [S + 1] -> each sequence's first token st0 and one past its last st1 [S],
 * and every one of the N tokens' sequence (those that end at or before it) */
struct Seqs { Ref st0, st1, seq; };
static Seqs seqs_of(Dec &b, const Ref &starts, const Item &ns, const Item &n)
{
	Ref st = b.cast(starts, SK_INT64);
	Seqs r;
	r.st0 = b.slice(st, { bld::Range{ bld::Bound((int64_t)0), bld::Bound(ns), 1 } });
	r.st1 = b.slice(st, { bld::Range{ bld::Bound((int64_t)1), bld::Bound(), 1 } });
	r.seq = b.sub(ns.opd(), b.sum1(b.cast(b.less(b.reshape(b.iota(1, 0, n), { n, 1 }), b.reshape(r.st1, { 1, ns })), SK_INT64), 1, false));
	return r;
}

/* gated_delta_rule over a flat token batch (FLA's chunk_gated_delta_rule with cu_seqlens): q, k [1, N, Hk, dk], v [1, N, Hv, dv], g, beta [1, N, Hv],
 * the states [S, Hv, dk, dv], starts [S + 1]; a sequence of no tokens keeps its state.
 * The chunked form of FLA (flash-linear-attention, MIT: chunk_gated_delta_rule; Yang, Kautz, Hatamizadeh, "Gated Delta Networks", the WY form of
 * Yang et al.'s DeltaNet), the algorithm only: the flat token axis in chunks of C = 64 tokens (N padded with tokens of no sequence), a chunk's
 * tokens of one sequence depending on each other inside it and on their sequence's state at the chunk's start. Per chunk (all chunks at once):
 * gc the decays summed within the chunk and the sequence; A = beta_i k_i . k_j exp(gc_i - gc_j) below the diagonal (one sequence);
 * T = (I + A)^-1 by forward substitution, row after row (FLA's solve_tril substitutes in blocks of 16 rows and joins them: the same solve);
 * u = T (beta v), w = T (beta k exp(gc)). Then the chunks in order, the states carried: vnew = u - w S, o = q exp(gc) S + (q k^T exp(gc_i -
 * gc_j), lower, one sequence) vnew, S' = S exp(G) + sum_t k_t exp(G - gc_t) (x) vnew_t with G the sequence's decays summed in the chunk.
 * (It was one block over all N tokens, its inverse as Neumann squarings of an N x N matrix: unstable in Float32 from about 24 tokens on a
 * GPU (Qwen3.5-0.8B's state 7311 for 2.7 at 40 tokens on ggml-cuda), and O(N^3 log N).) Steps: C for the solve, a fixed number a chunk */
static std::vector<Ref> gated_delta_rule_varlen(Dec &b, const std::vector<Ref> &o, const AttrList &at)
{
	constexpr int64_t C = 64;
	/* its products at the highest precision (Float32 operands as they are): the solve and the states' recurrence through them are within the
	 * operation's 1e-4 only so (a GPU's default rounds them: named_ops' dk != dv case on ggml-cuda 2e-5 of 0.049) */
	struct Prec { Dec &b; int64_t was; ~Prec() { b.prec = was; } } keep{ b, b.prec };
	b.prec = SK_PRECISION_HIGHEST;
	Ref q = o[0], k = o[1], v = o[2], g = o[3], beta = o[4], st = o[5];
	const bool st16 = dtype(st) == SK_FLOAT16 && compute_of(dtype(q)) == SK_FLOAT32;
	Items qd = b.dims(q), vd = b.dims(v), sd = b.dims(st);
	int64_t t = b.known(qd[1], "the number of tokens of gated_delta_rule()"), hk = b.known(qd[2], "the key heads"), hv = b.known(vd[2], "the value heads");
	int64_t dk = b.known(qd[3], "dk"), dv = b.known(vd[3], "dv"), h = hv;
	int64_t ns = b.known(sd[0], "the number of states");
	Item n(t);
	double scale = attr_f(at, "scale");
	int f = compute_of(dtype(q));
	if (st16) st = b.cast(st, f);
	if (hv != hk) { q = b.repeat_interleave(q, hv / hk, 2); k = b.repeat_interleave(k, hv / hk, 2); }
	q = b.cast(q, f);
	k = b.cast(k, f);
	if (attr_i(at, "l2")) { q = b.l2(q); k = b.l2(k); }
	const int64_t nc = (t + C - 1) / C, np = nc * C;
	/* [H, NC, C, d] and [H, NC, C]: the tokens in chunks, the padding zero */
	auto chunked = [&](const Ref &x, int64_t dd) {
		Ref y = b.permute(b.reshape(b.cast(x, f), { n, Item(h), Item(dd) }), { 1, 0, 2 });
		if (np > t) y = b.pad(y, { 0, 0, 0, np - t, 0, 0 }, 0.0);
		return b.reshape(y, { Item(h), Item(nc), Item(C), Item(dd) });
	};
	auto chunked1 = [&](const Ref &x) {
		Ref y = b.permute(b.reshape(b.cast(x, f), { n, Item(h) }), { 1, 0 });
		if (np > t) y = b.pad(y, { 0, 0, 0, np - t }, 0.0);
		return b.reshape(y, { Item(h), Item(nc), Item(C) });
	};
	q = b.mul(chunked(q, dk), scale);
	k = chunked(k, dk);
	v = chunked(v, dv);
	g = chunked1(g);
	beta = chunked1(beta);
	Seqs sq = seqs_of(b, o[6], Item(ns), n);
	Ref seq = sq.seq;                                                                          /* [N]; padding: ns, no sequence */
	if (np > t) seq = b.pad(seq, { 0, np - t }, (int64_t)ns);
	seq = b.reshape(seq, { Item(nc), Item(C) });
	Ref same = b.equal(b.reshape(seq, { Item(nc), Item(C), Item(1) }), b.reshape(seq, { Item(nc), Item(1), Item(C) }));   /* [NC, C, C] */
	Ref ri = b.iota(2, 0, Item(C)), ci = b.iota(2, 1, Item(C));
	Ref upper = b.cast(b.bin("bitwise_and", b.less(ri, b.add(ci, 1)), same), f);                  /* [j, i]: j <= i, one sequence */
	Ref gc = b.reshape(b.matmul(b.reshape(g, { Item(h), Item(nc), Item(1), Item(C) }), upper), { Item(h), Item(nc), Item(C) });
	Ref lower = b.bin("bitwise_and", b.less(ci, b.add(ri, 1)), same);
	Ref strict = b.bin("bitwise_and", b.less(ci, ri), same);
	Ref diff = b.sub(b.reshape(gc, { Item(h), Item(nc), Item(C), Item(1) }), b.reshape(gc, { Item(h), Item(nc), Item(1), Item(C) }));
	Ref decay = b.ex(b.where(lower, diff, -INFINITY));                                         /* [H, NC, C, C] */
	Ref kt = b.permute(k, { 0, 1, 3, 2 });
	Ref kb = b.mul(k, b.reshape(beta, { Item(h), Item(nc), Item(C), Item(1) }));
	Ref a = b.where(strict, b.mul(b.matmul(kb, kt), decay), 0.0);
	/* T = (I + A)^-1, A strictly lower: row i of T is e_i - A_i T (A_i is zero from i on, so only the rows before i, already final, count) */
	Ref eye = b.cast(b.equal(ri, ci), f);
	Ref tm = b.add(b.mul(a, 0.0), eye);
	for (int64_t r = 1; r < C; r++) {
		std::vector<Range> rr = b.all(2);   /* (A's row r: [H, NC, 1, C]) */
		rr.push_back(b.rng(r, r + 1));
		Ref row = b.sub(b.reshape(b.cast(b.equal(b.iota(1, 0, Item(C)), r), f), { Item(1), Item(1), Item(1), Item(C) }), b.matmul(b.slice(a, rr), tm));
		tm = b.where(b.equal(b.iota(2, 0, Item(C)), r), row, tm);
	}
	Ref egc = b.ex(gc);
	Ref u = b.matmul(tm, b.mul(v, b.reshape(beta, { Item(h), Item(nc), Item(C), Item(1) })));   /* [H, NC, C, dv] */
	Ref w = b.matmul(tm, b.mul(kb, b.reshape(egc, { Item(h), Item(nc), Item(C), Item(1) })));   /* [H, NC, C, dk] */
	Ref qg = b.mul(q, b.reshape(egc, { Item(h), Item(nc), Item(C), Item(1) }));
	Ref attn = b.mul(b.matmul(q, kt), decay);                                                  /* [H, NC, C, C] */
	Ref member = b.equal(b.reshape(b.iota(1, 0, Item(ns)), { Item(1), Item(ns), Item(1) }), b.reshape(seq, { Item(nc), Item(1), Item(C) }));   /* [NC, S, C] */
	Ref mf = b.cast(member, f);
	Ref gsum = b.sum1(b.mul(b.reshape(g, { Item(h), Item(nc), Item(1), Item(C) }), b.reshape(mf, { Item(1), Item(nc), Item(ns), Item(C) })), 3, false);   /* [H, NC, S] */
	Ref wt = b.ex(b.where(b.reshape(member, { Item(1), Item(nc), Item(ns), Item(C) }),
		b.sub(b.reshape(gsum, { Item(h), Item(nc), Item(ns), Item(1) }), b.reshape(gc, { Item(h), Item(nc), Item(1), Item(C) })), -INFINITY));   /* [H, NC, S, C] */
	Ref s = b.permute(st, { 1, 0, 2, 3 });                                                     /* [H, S, dk, dv] */
	auto chunk = [&](const Ref &x, int64_t c, int ax = 1) {   /* chunk c of x, its chunk axis ax ([H, NC, ...]; mf [NC, ...]: 0) dropped */
		std::vector<Range> rr = b.all(ax);
		rr.push_back(b.rng(c, c + 1));
		Items d = b.dims(x);
		d.erase(d.begin() + ax);
		return b.reshape(b.slice(x, rr), d);
	};
	std::vector<Ref> outs;
	for (int64_t c = 0; c < nc; c++) {
		Ref m = b.reshape(chunk(mf, c, 0), { Item(1), Item(ns), Item(C), Item(1) });             /* [1, S, C, 1] */
		auto times_state = [&](const Ref &x) {   /* x [H, C, dk]: each token's row times its sequence's state -> [H, C, dv] */
			return b.sum1(b.matmul(b.mul(b.reshape(x, { Item(h), Item(1), Item(C), Item(dk) }), m), s), 1, false);
		};
		Ref vnew = b.sub(chunk(u, c), times_state(chunk(w, c)));                               /* [H, C, dv] */
		outs.push_back(b.add(times_state(chunk(qg, c)), b.matmul(chunk(attn, c), vnew)));
		Ref kw = b.mul(b.reshape(chunk(wt, c), { Item(h), Item(ns), Item(C), Item(1) }), b.reshape(chunk(k, c), { Item(h), Item(1), Item(C), Item(dk) }));   /* [H, S, C, dk] */
		Ref add = b.matmul(b.permute(kw, { 0, 1, 3, 2 }), b.reshape(vnew, { Item(h), Item(1), Item(C), Item(dv) }));   /* [H, S, dk, dv] */
		s = b.add(b.mul(s, b.reshape(b.ex(chunk(gsum, c)), { Item(h), Item(ns), Item(1), Item(1) })), add);
	}
	Ref out = outs.size() == 1 ? outs[0] : b.concat(outs, 1);                                  /* [H, NP, dv] */
	if (np > t) { std::vector<Range> rr = b.all(1); rr.push_back(b.rng((int64_t)0, n)); out = b.slice(out, rr); }
	Ref so = b.permute(s, { 1, 0, 2, 3 });
	return { b.reshape(b.permute(out, { 1, 0, 2 }), { Item(1), n, Item(h), Item(dv) }), st16 ? b.cast(so, SK_FLOAT16) : so };
}

/* causal_conv1d over a flat token batch: x [1, N, C], the states [S, C, K-1], the taps [C, K], starts [S + 1]. A token's window is the K-1
 * inputs before it in its sequence, the sequence's state where they are before its first token; a sequence's new state its last K-1 inputs
 * (with its state's where it has fewer tokens) */
static std::vector<Ref> causal_conv1d_varlen(Dec &b, const std::vector<Ref> &o, const AttrList &at)
{
	const Ref &x = o[0], &st = o[1], &w = o[2];
	Items xd = b.dims(x), sd = b.dims(st);
	Item n = xd[1], c = xd[2], ns = sd[0];
	int64_t kk = b.known(b.dim(w, 1), "the number of taps"), k1 = kk - 1;
	Seqs sq = seqs_of(b, o[3], ns, n);
	Ref xf = b.reshape(x, { n, c });
	Ref sf = b.reshape(b.permute(st, { 0, 2, 1 }), { ns.is_int ? Item(ns.v * k1) : Item(b.mul(ns.e, k1)), c });   /* [S * (K-1), C]: state row s * (K-1) + i */
	Ref ti = b.iota(1, 0, n);
	Ref r = b.sub(ti, b.take(sq.st0, sq.seq, 0));                                             /* [N]: the token's place in its sequence */
	/* the input `rel` places before position `base` of a sequence: x where that is one of its tokens, else its state's entry (K-1) + rel */
	auto at_rel = [&](const Ref &rel, const Ref &first, const Ref &seqi) {
		Ref inx = b.less((int64_t)-1, rel);
		Ref xv = b.take(xf, b.where(inx, b.add(first, rel), (int64_t)0), 0);
		Ref sv = b.take(sf, b.add(b.mul(seqi, k1), b.where(inx, (int64_t)0, b.add(rel, k1))), 0);
		Items is = b.dims(rel);
		return b.where(b.reshape(inx, { is[0], Item(1) }), xv, sv);
	};
	Ref acc;
	Ref first = b.take(sq.st0, sq.seq, 0);
	for (int64_t j = 0; j < kk; j++) {
		Ref term = b.mul(at_rel(b.add(r, j - k1), first, sq.seq), b.reshape(b.slice(w, { bld::Range{ bld::Bound(), bld::Bound(), 1 }, bld::Range{ bld::Bound(j), bld::Bound(j + 1), 1 } }), { Item(1), c }));
		acc = acc ? b.add(acc, term) : term;
	}
	if (attr_i(at, "silu")) acc = b.silu(acc);
	Ref len = b.sub(sq.st1, sq.st0), si = b.iota(1, 0, ns);
	std::vector<Ref> cols;
	for (int64_t m = 0; m < k1; m++) cols.push_back(b.reshape(at_rel(b.add(len, m - k1), sq.st0, si), { ns, c, Item(1) }));
	Ref ns_ = k1 == 1 ? cols[0] : b.concat(cols, 2);
	if (dtype(ns_) != dtype(x)) ns_ = b.cast(ns_, dtype(x));
	return { b.reshape(acc, { Item(1), n, c }), ns_ };
}

/* ssm_scan over a flat token batch (Mamba2's varlen form, vLLM's mamba_chunk_scan with cu_seqlens): x [1, N, H, P], dt [1, N, H], A [H],
 * B, C [1, N, G, Ns], the states [S, H, P, Ns], starts [S + 1]. The dual form over all N tokens with the decays block-diagonal by sequence
 * (the running sums of dt A restart at each sequence's first token), each token reading its sequence's state; a sequence's new state from its
 * tokens (one of no tokens: its state as it was) */
static std::vector<Ref> ssm_scan_varlen(Dec &b, const std::vector<Ref> &o)
{
	Ref x = o[0], dt = o[1], aa = o[2], bm = o[3], cm = o[4], st = o[5];
	Items xd = b.dims(x), sd = b.dims(st);
	const int f = compute_of(dtype(x));
	int64_t t = b.known(xd[1], "the number of tokens of ssm_scan()"), h = b.known(xd[2], "the heads"), p = b.known(xd[3], "the head dimension");
	int64_t g = b.known(b.dims(bm)[2], "the groups"), dn = b.known(b.dims(bm)[3], "the state size");
	Item ns = sd[0], n(t);
	x = b.cast(x, f); dt = b.cast(dt, f); aa = b.cast(aa, f); bm = b.cast(bm, f); cm = b.cast(cm, f); st = b.cast(st, f);
	Ref xh = b.permute(b.reshape(x, { n, Item(h), Item(p) }), { 1, 0, 2 });                     /* [H, N, P] */
	Ref dtp = b.un("softplus", b.reshape(dt, { n, Item(h) }));                                    /* [N, H] */
	Ref a = b.permute(b.mul(dtp, b.reshape(aa, { 1, h })), { 1, 0 });                             /* [H, N]: dt A */
	Ref dtt = b.permute(dtp, { 1, 0 });
	auto heads = [&](const Ref &m) { Ref r = b.reshape(m, { n, Item(g), Item(dn) }); return b.permute(h == g ? r : b.repeat_interleave(r, h / g, 1), { 1, 0, 2 }); };   /* [H, N, Ns] */
	Ref bh = heads(bm), ch = heads(cm);
	Seqs sq = seqs_of(b, o[6], ns, n);
	Ref same = b.equal(b.reshape(sq.seq, { n, 1 }), b.reshape(sq.seq, { 1, n }));              /* [N, N]: the two tokens of one sequence */
	Ref ri = b.iota(2, 0, n), ci = b.iota(2, 1, n);
	Ref upper = b.reshape(b.cast(b.bin("bitwise_and", b.less(ri, b.add(ci, 1)), same), f), { 1, t, t });
	Ref gc = b.reshape(b.matmul(b.reshape(a, { h, 1, t }), upper), { h, t });                   /* each token's sum of dt A from its sequence's first */
	Ref lower = b.bin("bitwise_and", b.less(ci, b.add(ri, 1)), same);
	Ref diff = b.sub(b.reshape(gc, { h, t, 1 }), b.reshape(gc, { h, 1, t }));
	Ref decay = b.ex(b.where(lower, diff, -INFINITY));                                            /* [H, N, N] */
	Ref cb = b.matmul(ch, b.permute(bh, { 0, 2, 1 }));                                            /* C_i . B_j */
	Ref xdt = b.mul(xh, b.reshape(dtt, { h, t, 1 }));
	Ref sh = b.permute(st, { 1, 0, 2, 3 });                                                       /* [H, S, P, Ns] */
	Ref stt = b.take(sh, sq.seq, 1);                                                              /* [H, N, P, Ns]: each token's sequence's state */
	Ref read = b.sum1(b.mul(b.reshape(ch, { h, t, 1, dn }), stt), 3, false);                      /* [H, N, P]: the state read by C */
	Ref y = b.add(b.matmul(b.mul(decay, cb), xdt), b.mul(read, b.reshape(b.ex(gc), { h, t, 1 })));
	/* the new states: S_s exp(G_s) + sum over its tokens j of exp(G_s - gc_j) dt_j x_j (x) B_j, G_s its last token's gc (none: 0) */
	Ref nonempty = b.less(sq.st0, sq.st1);
	Ref last = b.where(nonempty, b.sub(sq.st1, (int64_t)1), (int64_t)0);
	Ref lastg = b.where(b.reshape(nonempty, { 1, ns }), b.take(gc, last, 1), 0.0);               /* [H, S] */
	Ref member = b.equal(b.reshape(b.iota(1, 0, ns), { ns, 1 }), b.reshape(sq.seq, { 1, n }));    /* [S, N] */
	Ref w = b.mul(b.ex(b.where(b.reshape(member, { 1, ns, n }), b.sub(b.reshape(lastg, { h, ns, 1 }), b.reshape(gc, { h, 1, t })), -INFINITY)), b.reshape(dtt, { h, 1, t }));   /* [H, S, N] */
	Ref xw = b.mul(b.reshape(w, { h, ns, n, 1 }), b.reshape(xh, { h, 1, t, p }));                 /* [H, S, N, P] */
	Ref add = b.matmul(b.permute(xw, { 0, 1, 3, 2 }), b.reshape(bh, { h, 1, t, dn }));            /* [H, S, P, Ns] */
	Ref s = b.permute(b.add(b.mul(sh, b.reshape(b.ex(lastg), { h, ns, 1, 1 })), add), { 1, 0, 2, 3 });
	return { b.reshape(b.permute(y, { 1, 0, 2 }), { Item(1), n, Item(h), Item(p) }), s };
}

std::vector<Ref> decompose_op(Dec &b, int op, const std::vector<Ref> &o, const AttrList &at)
{
	switch (op) {
	case SKOP_TOPK: {   /* the two primitives over the operand (the axis made non-negative); a backend computes both with one sort */
		int nd = ndim(o[0]);
		int64_t ax = attr_i(at, "axis");
		if (ax < 0 && nd > 0) ax += nd;
		const int64_t iv[3] = { attr_i(at, "k"), ax, attr_i(at, "largest") };
		Operand in;
		in.e = o[0].p;
		sk_expr *v = build(b.ctx, SKOP_TOPK_VALUES, &in, 1, iv, 3, 0, -1);
		if (!v) raise_last();
		sk_expr *ix = build(b.ctx, SKOP_TOPK_INDICES, &in, 1, iv, 3, 0, -1);
		if (!ix) { sk_expr_release(v); raise_last(); }
		return { Ref(v), Ref(ix) };
	}
	case SKOP_RMS_NORM: return { rms_norm(b, o[0], o.size() > 1 ? &o[1] : nullptr, attr_f(at, "eps"), attr_i(at, "offset"), attr_i(at, "cast_before_scale")) };
	case SKOP_LAYER_NORM: {
		int in = dtype(o[0]), f = compute_of(in);
		Ref h = in == f ? o[0] : b.cast(o[0], f);
		Ref c = b.sub(h, b.mean_last(h));
		h = b.mul(c, b.rsqrt(b.add(b.mean_last(b.mul(c, c)), attr_f(at, "eps"))));
		if (o.size() > 1) h = b.mul(h, dtype(o[1]) == f ? o[1] : b.cast(o[1], f));
		if (o.size() > 2) h = b.add(h, dtype(o[2]) == f ? o[2] : b.cast(o[2], f));
		return { in >= 0 && in != f ? b.cast(h, in) : h };
	}
	case SKOP_SOFTMAX: return { softmax(b, o[0], attr_i(at, "axis")) };
	/* (compiler round 2) the activations compute in Float32 (Float64 for Float64) as the other named operations do, the result rounded to x's dtype
	 * once: a backend's kernel computes them so (ggml, torch's autocast); rounding each step of the decomposition to BFloat16 was pure loss
	 * where a generated kernel computes the decomposition */
	case SKOP_SILU: {
		int in = dtype(o[0]), c = in == SK_FLOAT16 || in == SK_BFLOAT16 ? SK_FLOAT32 : in;   /* (a half-precision x: Float32) */
		Ref x = in == c ? o[0] : b.cast(o[0], c);
		Ref y = b.mul(x, b.sigmoid(x));
		return { in != c ? b.cast(y, in) : y };
	}
	case SKOP_CLAMP: {   /* NaN stays (both comparisons false); an integer x: the limits rounded inwards, in its dtype */
		Ref y = o[0];
		int dt = dtype(y);
		double lo = attr_f(at, "min"), hi = attr_f(at, "max");
		auto lim = [&](double v, bool up) -> Ref {
			if (dt >= 0 && is_int(dt)) return b.full({}, (int64_t)(up ? std::ceil(v) : std::floor(v)), dt);
			return b.full({}, v, dt >= 0 ? dt : SK_FLOAT32);
		};
		if (std::isfinite(lo)) { Ref l = lim(lo, true); y = b.where(b.less(y, l), l, y); }
		if (std::isfinite(hi)) { Ref h = lim(hi, false); y = b.where(b.less(h, y), h, y); }
		return { y.p == o[0].p ? b.add(y, dt >= 0 && is_int(dt) ? Opd((int64_t)0) : Opd(0.0)) : y };
	}
	case SKOP_GELU: {
		int in = dtype(o[0]), c = in == SK_FLOAT16 || in == SK_BFLOAT16 ? SK_FLOAT32 : in;   /* (a half-precision x: Float32) */
		Ref x = in == c ? o[0] : b.cast(o[0], c), y;
		if (attr_i(at, "approximate"))
			y = b.mul(b.mul(0.5, x), b.add(1.0, b.un("tanh", Ref(b.mul(0.7978845608028654, b.add(x, b.mul(b.mul(b.mul(0.044715, x), x), x)))))));
		else y = b.mul(b.mul(0.5, x), b.add(1.0, b.un("erf", Ref(b.mul(x, 0.7071067811865476)))));
		return { in != c ? b.cast(y, in) : y };
	}
	case SKOP_SOFTPLUS: {
		int in = dtype(o[0]), c = in == SK_FLOAT16 || in == SK_BFLOAT16 ? SK_FLOAT32 : in;   /* (a half-precision x: Float32) */
		Ref x = in == c ? o[0] : b.cast(o[0], c);
		Ref y = b.add(b.maximum(x, 0.0), b.un("log", Ref(b.add(1.0, b.ex(b.neg(b.maximum(x, b.neg(x))))))));
		return { in != c ? b.cast(y, in) : y };
	}
	case SKOP_ROPE: {   /* the tables of positions p and theta: inv_i = 1 / theta^(2i / rd) (double, rounded to Float32) / factor_i, angles p inv (Float32), the
	                     * frequencies twice (halves) or each twice (pairs), cos and sin times attn_factor; then rope_tables */
		const Ref &x = o[0], &pos = o[1];
		int nd = ndim(x);
		int64_t d = b.known(b.dim(x, nd - 1), "the feature dimension of rope()"), rd = attr_i(at, "rotary_dim");
		if (!rd) rd = d;
		bool il = attr_i(at, "interleaved") != 0;
		double theta = attr_f(at, "theta"), af = attr_f(at, "attn_factor");
		/* the tables of the same positions and parameters are made once: every rope of a model's step reads the same ones (q and k of every layer: a
		 * backend that does not merge equal subgraphs computed them 2 x layers times, round 24) */
		Memos *memo = tl_rope_memo;   /* (NULL outside an expansion: no sharing) */
		bool f64 = dtype(x) == SK_FLOAT64;
		const sk_expr *ffp = o.size() > 2 ? o[2].p : nullptr;
		{
			Ref cs0, sn0;
			if (memo) {
				for (const RopeMemo &m : memo->v)
					if (m.pos.p == pos.p && m.ff.p == ffp && m.theta == theta && m.af == af && m.rd == rd && m.il == il && m.f64 == f64) { cs0 = m.cs; sn0 = m.sn; break; }
			}
			if (cs0.p) {
				std::vector<sk_attr> ra{ Builder::a_int("rotary_dim", attr_i(at, "rotary_dim")), Builder::a_bool("interleaved", il) };
				return { b.apply("rope_tables", { x, cs0, sn0 }, ra) };
			}
		}
		std::vector<float> inv;
		for (int64_t i = 0; i < rd; i += 2) inv.push_back((float)(1.0 / std::pow(theta, (double)i / (double)rd)));
		if (il) { std::vector<float> two; for (float f : inv) { two.push_back(f); two.push_back(f); } inv = two; }
		Ref fr = f32_vector(b, inv);
		if (o.size() > 2) {
			Ref ff = o[2];
			if (il) { Items fd = b.dims(ff); ff = b.reshape(b.broadcast_to(b.reshape(ff, { fd[0], 1 }), { fd[0], 2 }), { Item(rd) }); }
			fr = b.div(fr, ff);
		}
		Items pd = b.dims(pos);
		pd.push_back(Item(1));
		Ref p = b.reshape(b.cast(pos, SK_FLOAT32), pd), emb = b.mul(p, fr);
		if (!il) emb = b.concat({ emb, emb }, -1);
		Ref cs = b.un("cos", emb), sn = b.un("sin", emb);
		if (af != 1.0) { cs = b.mul(cs, af); sn = b.mul(sn, af); }
		if (dtype(x) == SK_FLOAT64) { cs = b.cast(cs, SK_FLOAT64); sn = b.cast(sn, SK_FLOAT64); }   /* (the angles in Float32 still; x not rounded) */
		if (memo) {
			if (memo->v.size() >= 16) memo->v.erase(memo->v.begin());   /* (a few entries: the positions of the graph being expanded; they hold their nodes until the expansion ends) */
			memo->v.push_back({ pos, o.size() > 2 ? o[2] : Ref(), theta, af, rd, il, f64, cs, sn });
		}
		std::vector<sk_attr> ra{ Builder::a_int("rotary_dim", attr_i(at, "rotary_dim")), Builder::a_bool("interleaved", il) };
		return { b.apply("rope_tables", { x, cs, sn }, ra) };
	}
	case SKOP_ROPE_TABLES: {
		const Ref &x = o[0], &cs = o[1], &sn = o[2];
		int nd = ndim(x), in = dtype(x);
		int64_t d = b.known(b.dim(x, nd - 1), "the feature dimension of rope()"), rd = attr_i(at, "rotary_dim");
		if (!rd) rd = d;
		std::vector<Range> head = b.all(nd - 1);
		auto last = [&](const bld::Bound &lo, const bld::Bound &hi) { std::vector<Range> r = head; r.push_back(b.rng(lo, hi)); return r; };
		Ref xr = rd == d ? x : b.slice(x, last(0, rd));
		if (in >= 0 && in != dtype(cs)) xr = b.cast(xr, dtype(cs));
		Ref rot;
		if (attr_i(at, "interleaved")) {   /* pairs (x0, x1), (x2, x3) ...: [-x1, x0, -x3, x2 ...] */
			Items s = b.dims(xr), p = s;
			p.back() = Item(rd / 2);
			p.push_back(Item(2));
			Ref xp = b.reshape(xr, p);
			std::vector<Range> h2 = b.all(nd);
			std::vector<Range> r0 = h2, r1 = h2;
			r0.push_back(b.rng(0, 1));
			r1.push_back(b.rng(1, 2));
			rot = b.reshape(b.concat({ b.neg(b.slice(xp, r1)), b.slice(xp, r0) }, -1), s);
		} else {   /* rotate half: [-x2, x1] */
			rot = b.concat({ b.neg(b.slice(xr, last(rd / 2, bld::Bound()))), b.slice(xr, last(0, rd / 2)) }, -1);
		}
		Ref r = b.add(b.mul(xr, cs), b.mul(rot, sn));
		if (in >= 0 && in != dtype(r)) r = b.cast(r, in);
		return { rd == d ? r : b.concat({ r, b.slice(x, last(rd, bld::Bound())) }, -1) };
	}
	case SKOP_ATTENTION: {
		const Ref *sinks = o.size() > 4 ? &o[4] : nullptr;
		if (!attr_i(at, "causal")) return { attention(b, o[0], o[1], o[2], o.size() > 3 ? &o[3] : nullptr, attr_f(at, "scale"), attr_f(at, "softcap"), sinks) };
		/* causal: query i (of Tq, the last Tq of the S keys' positions) sees the keys j <= i + S - Tq (masked: j > i + S - Tq); and the mask, when there is one */
		Items qd = b.dims(o[0]), kd = b.dims(o[1]);
		Ref qi = b.add(b.iota(2, 0, qd[2]), b.sub(kd[2].opd(), qd[2].opd())), kj = b.iota(2, 1, kd[2]);
		Ref m = b.less(qi, kj);
		if (o.size() > 3) m = b.bin("bitwise_or", o[3], m);
		return { attention(b, o[0], o[1], o[2], &m, attr_f(at, "scale"), attr_f(at, "softcap"), sinks) };
	}
	case SKOP_SET_ROWS: {   /* slot s takes the row j(s) = the last b with idx[b] == s, where there is one: where(any_b, take(rows, j), pool) (exact for every dtype) */
		const Ref &pool = o[0], &idx = o[1], &rows = o[2];
		int nd = ndim(pool);
		Item S = b.dim(pool, 0), B = b.dim(idx, 0);
		Ref hit = b.equal(b.reshape(b.cast(idx, SK_INT64), { 1, B }), b.iota(2, 0, S));   /* [S, B] */
		Ref none = b.cast(b.full(Items{}, (int64_t)-1, SK_INT64), SK_INT32);
		/* [S]: the row written to slot s, or -1 (Int32: not every backend has a 64-bit integer max); a column of -1 first, so that no rows (B = 0) reduce too */
		Ref j = b.max1(b.concat({ b.broadcast_to(none, { S, 1 }), b.where(hit, b.cast(b.iota(2, 1, B), SK_INT32), none) }, 1), 1, false);
		Ref any = b.less((int64_t)-1, j);
		Items cs((size_t)nd, Item(1));
		cs[0] = S;
		/* (rows past S: none taken.) A number of rows that may be 0 (unknown, or 0): a zero row after them, so that the index 0, which the slots that no
		 * row reaches take, exists */
		Ref ext = rows;
		if (!B.is_int || B.v == 0) {
			Items zr = b.dims(rows);
			zr[0] = Item(1);
			ext = b.concat({ rows, b.cast(b.full(zr, (int64_t)0, SK_INT8), dtype(rows)) }, 0);
		}
		return { b.where(b.reshape(any, cs), b.take(ext, b.maximum(j, (int64_t)0), 0), pool) };
	}
	case SKOP_ATTENTION_KV: {
		if (attr_i(at, "varlen")) return attention_kv_varlen(b, o, at);
		if (o.size() - (attr_i(at, "sinks") ? 1 : 0) > 6) return attention_kv_slots(b, o, at);
		const Ref &q = o[0], &k = o[1], &v = o[2], &kc = o[3], &vc = o[4], &pos = o[5];
		Items qd = b.dims(q), cd = b.dims(kc);
		int64_t h = attr_i(at, "heads"), hk = attr_i(at, "kv_heads"), d = b.known(qd[2], "the feature dimension of q") / h;
		bool bypos = attr_i(at, "cache_layout") == 1;   /* positions: the caches [B, MAX, Hk, D], a position's keys of all heads together (llama.cpp's) */
		Item bb = qd[0], t = qd[1], mx = bypos ? cd[1] : cd[2];
		Ref q4 = b.permute(b.reshape(q, { bb, t, h, d }), { 0, 2, 1, 3 });
		Ref p = b.reshape(pos, {});
		Ref kc2, vc2, kh, vh;
		if (bypos) {
			kc2 = b.update_slice(kc, b.reshape(k, { bb, t, hk, d }), { 0, Item(p), 0, 0 });
			vc2 = b.update_slice(vc, b.reshape(v, { bb, t, hk, d }), { 0, Item(p), 0, 0 });
			kh = b.permute(kc2, { 0, 2, 1, 3 });
			vh = b.permute(vc2, { 0, 2, 1, 3 });
		} else {
			Ref k4 = b.permute(b.reshape(k, { bb, t, hk, d }), { 0, 2, 1, 3 });
			Ref v4 = b.permute(b.reshape(v, { bb, t, hk, d }), { 0, 2, 1, 3 });
			kh = kc2 = b.update_slice(kc, k4, { 0, 0, Item(p), 0 });
			vh = vc2 = b.update_slice(vc, v4, { 0, 0, Item(p), 0 });
		}
		Ref qp = b.add(b.reshape(pos, { 1, 1 }), b.iota(2, 0, t)), km = b.iota(2, 1, mx);
		Ref mask = b.less(qp, km);   /* [T, MAX]: key m is masked for the token at p + i when m > p + i */
		if (int64_t w = attr_i(at, "window")) mask = b.bin("bitwise_or", mask, b.less(km, b.sub(qp, w - 1)));   /* and when p + i - m >= window */
		std::vector<sk_attr> sa{ Builder::a_float("scale", attr_f(at, "scale")), Builder::a_float("softcap", attr_f(at, "softcap")) };
		std::vector<bld::Opd> ao{ q4, kh, vh, mask };
		if (attr_i(at, "sinks")) ao.push_back(o.back());
		Ref a = b.apply("attention", ao, sa);
		return { b.reshape(b.permute(a, { 0, 2, 1, 3 }), { bb, t, Item(h * d) }), kc2, vc2 };
	}
	case SKOP_GATED_DELTA_RULE: {
		if (o.size() == 7) return gated_delta_rule_varlen(b, o, at);
		{   /* (compiler 4) T > 1 tokens of B rows (known): B sequences of T tokens of a flat batch, the chunked form above (this form inverted one
			 * T x T matrix by Neumann squarings: off on real inputs, Qwen3.5-0.8B's 40-token prefill state 2.710 for 2.761, on the reference backend too) */
			Items d0 = b.dims(o[0]), dv0 = b.dims(o[2]);
			if (d0[0].is_int && d0[1].is_int && d0[1].v > 1) {
				const int64_t B = d0[0].v, T = d0[1].v;
				const Item bt(B * T);
				Ref starts = b.mul(b.arange((int64_t)0, B + 1, (int64_t)1, SK_INT64), T);
				std::vector<Ref> r = gated_delta_rule_varlen(b, { b.reshape(o[0], { Item(1), bt, d0[2], d0[3] }), b.reshape(o[1], { Item(1), bt, d0[2], d0[3] }),
					b.reshape(o[2], { Item(1), bt, dv0[2], dv0[3] }), b.reshape(o[3], { Item(1), bt, dv0[2] }), b.reshape(o[4], { Item(1), bt, dv0[2] }), o[5], starts }, at);
				return { b.reshape(r[0], { Item(B), Item(T), dv0[2], dv0[3] }), r[1] };
			}
		}
		Ref q = o[0], k = o[1], v = o[2], g = o[3], beta = o[4], st = o[5];
		const bool st16 = dtype(st) == SK_FLOAT16 && compute_of(dtype(q)) == SK_FLOAT32;   /* (round 93) a Float16 state: computed in Float32, stored rounded */
		Items qd = b.dims(q), vd = b.dims(v);
		int64_t t = b.known(qd[1], "the number of tokens of gated_delta_rule()"), hk = b.known(qd[2], "the key heads"), hv = b.known(vd[2], "the value heads");
		int64_t dk = b.known(qd[3], "dk"), dv = b.known(vd[3], "dv");
		Item bb = qd[0];
		double scale = attr_f(at, "scale");
		bool l2 = attr_i(at, "l2");
		int f = compute_of(dtype(q));
		if (st16) st = b.cast(st, f);
		if (hv != hk) { q = b.repeat_interleave(q, hv / hk, 2); k = b.repeat_interleave(k, hv / hk, 2); }
		if (t == 1) {   /* the recurrent form: S' = S * exp(g); d = (v - sum_k(S' * k)) * beta; S'' = S' + k (x) d; o = sum_k(S'' * q) */
			int64_t h = hv;
			q = b.reshape(q, { bb, h, dk });
			k = b.reshape(k, { bb, h, dk });
			if (l2) { q = b.l2(b.cast(q, f)); k = b.l2(b.cast(k, f)); }
			else { q = b.cast(q, f); k = b.cast(k, f); }
			q = b.mul(q, scale);
			Ref s = b.mul(st, b.reshape(b.ex(b.cast(b.reshape(g, { bb, h }), f)), { bb, h, 1, 1 }));
			Ref kv = b.reshape(k, { bb, h, dk, 1 });
			Ref mem = b.sum1(b.mul(s, kv), 2, false);
			Ref delta = b.mul(b.sub(b.cast(b.reshape(v, { bb, h, dv }), f), mem), b.reshape(b.cast(b.reshape(beta, { bb, h }), f), { bb, h, 1 }));
			s = b.add(s, b.mul(kv, b.reshape(delta, { bb, h, 1, dv })));
			Ref out = b.sum1(b.mul(s, b.reshape(q, { bb, h, dk, 1 })), 2, false);
			return { b.reshape(out, { bb, 1, h, dv }), st16 ? b.cast(s, SK_FLOAT16) : s };
		}
		/* T tokens: the chunked form of the FLA kernels (cumulative decays as a product with a triangular matrix, the dependence of each token
		 * on the earlier ones of the chunk as the Neumann series of a nilpotent matrix: ceil(log2 T) squarings) */
		int64_t h = hv;
		q = b.cast(q, f);
		k = b.cast(k, f);
		if (l2) { q = b.l2(q); k = b.l2(k); }
		auto to = [&](const Ref &x) { return b.permute(b.cast(x, f), { 0, 2, 1, 3 }); };
		q = b.mul(to(q), scale);
		k = to(k);
		v = to(v);
		g = b.permute(b.cast(g, f), { 0, 2, 1 });
		beta = b.permute(b.cast(beta, f), { 0, 2, 1 });
		Ref vb = b.mul(v, b.reshape(beta, { bb, h, t, 1 }));
		Ref kb = b.mul(k, b.reshape(beta, { bb, h, t, 1 }));
		Ref upper = b.reshape(b.cast(b.less(b.iota(2, 0, t), b.add(b.iota(2, 1, t), 1)), f), { 1, 1, t, t });
		Ref gc = b.reshape(b.matmul(b.reshape(g, { bb, h, 1, t }), upper), { bb, h, t });
		Ref lower = b.less(b.iota(2, 1, t), b.add(b.iota(2, 0, t), 1));
		Ref strict = b.less(b.iota(2, 1, t), b.add(b.iota(2, 0, t), 0));
		Ref diff = b.sub(b.reshape(gc, { bb, h, t, 1 }), b.reshape(gc, { bb, h, 1, t }));
		Ref decay = b.ex(b.where(lower, diff, -INFINITY));
		Ref nil = b.neg(b.where(strict, b.mul(b.matmul(kb, b.permute(k, { 0, 1, 3, 2 })), decay), 0.0));
		Ref eye = b.cast(b.equal(b.iota(2, 0, t), b.iota(2, 1, t)), f);
		Ref m = b.add(eye, nil), pw = nil;
		for (int64_t e = 2; e < t; e *= 2) { pw = b.matmul(pw, pw); m = b.matmul(m, b.add(eye, pw)); }
		Ref value = b.matmul(m, vb);
		Ref kcum = b.matmul(m, b.mul(kb, b.reshape(b.ex(gc), { bb, h, t, 1 })));
		Ref attn = b.mul(b.matmul(q, b.permute(k, { 0, 1, 3, 2 })), decay);
		Ref vnew = b.sub(value, b.matmul(kcum, st));
		Ref out = b.add(b.matmul(b.mul(q, b.reshape(b.ex(gc), { bb, h, t, 1 })), st), b.matmul(attn, vnew));
		std::vector<Range> lr = b.all(2);
		lr.push_back(b.rng(-1, bld::Bound()));
		Ref lastg = b.slice(gc, lr);
		Ref s = b.add(b.mul(st, b.reshape(b.ex(lastg), { bb, h, 1, 1 })),
			b.matmul(b.permute(b.mul(k, b.reshape(b.ex(b.sub(lastg, gc)), { bb, h, t, 1 })), { 0, 1, 3, 2 }), vnew));
		return { b.permute(out, { 0, 2, 1, 3 }), st16 ? b.cast(s, SK_FLOAT16) : s };
	}
	case SKOP_CAUSAL_CONV1D: {
		if (o.size() == 4) return causal_conv1d_varlen(b, o, at);
		const Ref &x = o[0], &st = o[1], &w = o[2];
		Items xd = b.dims(x);
		Item bb = xd[0], c = xd[2];
		Item t = xd[1];   /* the number of tokens: known, or symbolic (the slices below then have run-time bounds) */
		int64_t kk = b.known(b.dim(w, 1), "the number of taps");
		auto plus = [&](int64_t j) -> Item { return t.is_int ? Item(t.v + j) : Item(b.add(t.e, j)); };
		bool act = attr_i(at, "silu");
		std::vector<Range> two = b.all(2);
		if (t.is_int && t.v == 1) {   /* one step: sum_j window_j * w_j */
			Ref win = b.concat({ st, b.reshape(x, { bb, c, 1 }) }, 2);
			Ref acc;
			for (int64_t j = 0; j < kk; j++) {
				std::vector<Range> rw = two, ru = b.all(1);
				rw.push_back(b.rng(j, j + 1));
				ru.push_back(b.rng(j, j + 1));
				Ref term = b.mul(b.reshape(b.slice(win, rw), { bb, c }), b.reshape(b.slice(w, ru), { 1, c }));
				acc = acc ? b.add(acc, term) : term;
			}
			std::vector<Range> rs = two;
			rs.push_back(b.rng(1, kk));
			return { b.reshape(act ? b.silu(acc) : acc, { bb, 1, c }), b.slice(win, rs) };
		}
		Ref win = b.concat({ st, b.permute(x, { 0, 2, 1 }) }, 2);   /* [B, C, K-1+T] */
		Ref w3 = b.reshape(w, { 1, c, kk });
		Ref acc;
		for (int64_t j = 0; j < kk; j++) {
			std::vector<Range> rw = two, ru = two;
			rw.push_back(b.rng(j, plus(j)));
			ru.push_back(b.rng(j, j + 1));
			Ref term = b.mul(b.slice(win, rw), b.reshape(b.slice(w3, ru), { 1, c, 1 }));
			acc = acc ? b.add(acc, term) : term;
		}
		std::vector<Range> rs = two;
		rs.push_back(b.rng(t, plus(kk - 1)));
		return { b.permute(act ? b.silu(acc) : acc, { 0, 2, 1 }), b.slice(win, rs) };
	}
	case SKOP_MATMUL_NBITS: {
		const Ref &x = o[0], &bw = o[1], &sc = o[2];
		int64_t n = attr_i(at, "N"), k = attr_i(at, "K"), bs = attr_i(at, "block_size"), nb = k / bs;
		int f = SK_FLOAT32, xdt = dtype(x) >= 0 ? dtype(x) : f;
		Items lead = b.dims(x);
		lead.pop_back();
		bool one = true;
		for (const Item &i : lead) if (!i.is_int || i.v != 1) one = false;
		Ref q = b.reshape(b.cast(bw, f), { n, nb, bs });
		Opd z = o.size() > 3 ? Opd(b.reshape(b.cast(o[3], f), { n, nb, 1 })) : Opd(8.0);
		Ref wq = b.mul(b.sub(q, z), b.reshape(b.cast(sc, f), { n, nb, 1 }));
		if (one) {   /* one row (a decode step): elementwise and a reduction, which a compiler fuses into one pass over the 4-bit weight */
			Ref y = b.sum(b.mul(wq, b.reshape(b.cast(x, f), { 1, nb, bs })), { 1, 2 }, false);
			Items s = lead;
			s.push_back(Item(n));
			return { b.cast(b.reshape(y, s), xdt) };
		}
		Ref wd = b.cast(b.reshape(wq, { n, k }), xdt);
		return { b.matmul(x, b.permute(wd, { 1, 0 })) };
	}
	case SKOP_RMS_NORM_GRAD: case SKOP_SOFTMAX_GRAD: case SKOP_SILU_GRAD: case SKOP_ROPE_GRAD: case SKOP_CROSS_ENTROPY_GRAD: case SKOP_CONV2D_GRAD: case SKOP_BATCH_NORM_GRAD:
	case SKOP_LAYER_NORM_GRAD: case SKOP_GELU_GRAD: {
		/* the gradients of the decomposition of the operation (its operands: o[1..]) for the gradient o[0] of its result; rope: of x only (its frequency
		 * factors, a constant of the model, get none); cross_entropy: of the logits; conv2d: of x and the weight */
		int base = op == SKOP_RMS_NORM_GRAD ? SKOP_RMS_NORM : op == SKOP_SOFTMAX_GRAD ? SKOP_SOFTMAX : op == SKOP_SILU_GRAD ? SKOP_SILU : op == SKOP_ROPE_GRAD ? SKOP_ROPE
			: op == SKOP_CONV2D_GRAD ? SKOP_CONV2D : op == SKOP_BATCH_NORM_GRAD ? SKOP_BATCH_NORM : op == SKOP_LAYER_NORM_GRAD ? SKOP_LAYER_NORM : op == SKOP_GELU_GRAD ? SKOP_GELU : SKOP_CROSS_ENTROPY;
		if (op == SKOP_SOFTMAX_GRAD && attr_i(at, "of_output")) {   /* y = softmax(x) given: dx = y (dy - sum(y dy)), in y's compute dtype */
			int yt = dtype(o[1]), c = compute_of(yt), nd = ndim(o[1]);
			int64_t ax = attr_i(at, "axis"); if (ax < 0) ax += nd;
			Ref y = yt == c ? o[1] : b.cast(o[1], c), dy = dtype(o[0]) == c ? o[0] : b.cast(o[0], c);
			Ref dx = b.mul(y, b.sub(dy, b.sum1(b.mul(y, dy), ax, true)));
			return { dtype(dx) != yt ? b.cast(dx, yt) : dx };
		}
		std::vector<Ref> ao(o.begin() + 1, o.end());
		Ref y = decompose_op(b, base, ao, at)[0];
		uint32_t nw = op == SKOP_BATCH_NORM_GRAD || op == SKOP_LAYER_NORM_GRAD ? 3 : op == SKOP_RMS_NORM_GRAD || op == SKOP_CONV2D_GRAD ? 2 : 1;
		sk_expr *wrt[3] = { o[1].p, nw > 1 ? o[2].p : nullptr, nw > 2 ? o[3].p : nullptr }, *g[3] = { nullptr, nullptr, nullptr };
		if (sk_grad(b.ctx, y.p, o[0].p, wrt, nw, g) != SK_OK) raise_last();
		std::vector<Ref> r;
		for (uint32_t k = 0; k < nw; k++) r.push_back(Ref(g[k]));
		return r;
	}
	case SKOP_CROSS_ENTROPY: {   /* -sum(log_softmax(logits) * one_hot(targets), classes): no index arithmetic (N * V can exceed what Float32 indices hold) */
		Ref l = o[0];
		int in = dtype(l), c = in == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32, r = ndim(l);
		int64_t red = attr_i(at, "reduction"), ig = attr_i(at, "ignore_index");
		if (in != c) l = b.cast(l, c);
		Items d = b.dims(l), lead(d.begin(), d.end() - 1), col = lead;
		col.push_back(Item(1));
		Ref t = b.cast(o[1], SK_INT64);
		Ref s = b.sub(l, b.max1(l, r - 1, true));
		Ref ls = b.sub(s, b.un("log", Ref(b.sum1(b.ex(s), r - 1, true))));
		Ref hot = b.equal(b.iota(r, r - 1, d[r - 1]), b.reshape(t, col));
		Ref loss = b.neg(b.sum1(b.mul(ls, b.cast(hot, c)), r - 1, false));   /* (log_softmax is finite: ls * 1 is ls, ls * 0 is 0) */
		Ref keep;   /* the targets that count (ignore_index: as PyTorch's, a loss of 0 and out of the mean's count) */
		Ref hits = b.sum1(b.cast(hot, c), r - 1, false);   /* (1 where the target is a class; 0 where it is not one: out of range) */
		if (ig != SK_NO_IGNORE_INDEX) {
			keep = b.sub(1.0, b.cast(b.equal(t, ig), c));
			loss = b.mul(loss, keep);
			hits = b.add(hits, b.sub(1.0, keep));
		}
		loss = b.where(b.less(hits, 0.5), NAN, loss);   /* a target that is not a class (nor ignore_index): a NaN loss, not 0 (torch raises; a device cannot) */
		if (red == 2 || r == 1) {
			if (red != 0 || !keep.p) return { loss };
			return { b.div(loss, keep) };   /* (one target: its loss, or NaN when ignored, as PyTorch's 0 / 0) */
		}
		std::vector<int64_t> ax;
		for (int a = 0; a < r - 1; a++) ax.push_back(a);
		Ref total = b.sum(loss, ax, false);
		if (red == 1) return { total };
		if (keep.p) return { b.div(total, b.sum(keep, ax, false)) };
		Ref n = b.cast(lead[0].opd(), c);
		for (size_t a = 1; a < lead.size(); a++) n = b.mul(n, b.cast(lead[a].opd(), c));
		return { b.div(total, n) };
	}
	case SKOP_ADAMW: {   /* torch.optim.AdamW: p (1 - lr wd) - lr (m' / (1 - b1^t)) / (sqrt(v' / (1 - b2^t)) + eps), m' = b1 m + (1 - b1) g, v' = b2 v + (1 - b2) g^2 */
		const Ref &p = o[0], &g = o[1], &m = o[2], &v = o[3];
		int dt = dtype(p);
		double lr = attr_f(at, "lr"), b1 = attr_f(at, "beta1"), b2 = attr_f(at, "beta2"), eps = attr_f(at, "eps"), wd = attr_f(at, "weight_decay");
		Ref t = b.cast(o[4], dt);
		Ref m2 = b.add(b.mul(m, b1), b.mul(g, 1 - b1)), v2 = b.add(b.mul(v, b2), b.mul(b.mul(g, g), 1 - b2));
		Ref c1 = b.sub(1.0, b.bin("pow", b1, t)), c2 = b.sub(1.0, b.bin("pow", b2, t));
		if (o.size() > 5) {   /* the hyperparameters as operands (lr, beta1, beta2, eps, weight_decay: 0-d values of the run, not part of the plan) */
			/* the scalar arithmetic (1 - beta, the bias corrections, 1 - lr wd) in the hyperparameters' own dtype (Float64: as PyTorch's Python floats), then
			 * the values in the parameter's */
			const Ref &L = o[5], &B1 = o[6], &B2 = o[7], &E = o[8], &W = o[9];
			Ref th = b.cast(o[4], dtype(B1));
			auto d = [&](const Ref &x) { return b.cast(x, dt); };
			m2 = b.add(b.mul(m, d(B1)), b.mul(g, d(b.sub(1.0, B1))));
			v2 = b.add(b.mul(v, d(B2)), b.mul(b.mul(g, g), d(b.sub(1.0, B2))));
			c1 = d(b.sub(1.0, b.bin("pow", B1, th))); c2 = d(b.sub(1.0, b.bin("pow", B2, th)));
			Ref p3 = b.sub(b.mul(p, d(b.sub(1.0, b.mul(L, W)))), b.mul(b.div(b.div(m2, c1), b.add(b.un("sqrt", Ref(b.div(v2, c2))), d(E))), d(L)));
			return { p3, m2, v2 };
		}
		Ref p2 = b.sub(b.mul(p, 1 - lr * wd), b.mul(b.div(b.div(m2, c1), b.add(b.un("sqrt", Ref(b.div(v2, c2))), eps)), lr));
		return { p2, m2, v2 };
	}
	case SKOP_SHARD: return { b.reshape(o[0], b.dims(o[0])) };
	case SKOP_PHILOX: {   /* Philox4x32-10 (Salmon et al. 2011, Random123): block j (from offset) counter (j lo, j hi, 0, 0), key (seed lo, seed hi); its 4 words are
	                     * elements 4j .. 4j+3 of the flat result. In UInt64 tensors, every value below 2^32 */
		const sk_attr *sh = at.find("shape");
		int64_t n = 1;
		Items shape;
		for (size_t a = 0; a < sh->u.ints.count; a++) { n *= sh->u.ints.data[a]; shape.push_back(Item(sh->u.ints.data[a])); }
		int64_t m = (n + 3) / 4;
		const int U = SK_UINT64;
		const int64_t mask = 0xffffffffLL;
		auto lo = [&](const Ref &x) { return b.bin("bitwise_and", x, mask); };
		auto hi = [&](const Ref &x) { return b.bin("bitwise_right_shift", x, (int64_t)32); };
		Ref seed = b.cast(o[0], U), off = b.cast(o[1], U);
		Ref ctr = b.add(b.arange((int64_t)0, m, (int64_t)1, U), off);
		Ref c0 = lo(ctr), c1 = hi(ctr), c2 = b.mul(c0, (int64_t)0), c3 = c2;
		Ref k0 = lo(seed), k1 = hi(seed);
		for (int r = 0; r < 10; r++) {
			if (r) { k0 = lo(b.add(k0, (int64_t)0x9E3779B9LL)); k1 = lo(b.add(k1, (int64_t)0xBB67AE85LL)); }
			Ref p0 = b.mul(c0, (int64_t)0xD2511F53LL), p1 = b.mul(c2, (int64_t)0xCD9E8D57LL);
			Ref n0 = b.bin("bitwise_xor", b.bin("bitwise_xor", hi(p1), c1), k0);
			Ref n2 = b.bin("bitwise_xor", b.bin("bitwise_xor", hi(p0), c3), k1);
			c1 = lo(p1); c3 = lo(p0); c0 = n0; c2 = n2;
		}
		Ref words = b.reshape(b.concat({ b.reshape(c0, { m, 1 }), b.reshape(c1, { m, 1 }), b.reshape(c2, { m, 1 }), b.reshape(c3, { m, 1 }) }, 1), { 4 * m });
		std::vector<Range> r(1);
		r[0].start = bld::Bound((int64_t)0); r[0].stop = bld::Bound(n);
		Ref flat = 4 * m == n ? words : b.slice(words, r);
		return { b.cast(b.reshape(flat, shape), SK_UINT32) };
	}   /* (a layout only: the value is x) */
	case SKOP_ATTENTION_GRAD: {   /* the gradients of attention's decomposition (grad()) for the gradient dy of its result */
		std::vector<Ref> ao{ o[0], o[1], o[2] };
		if (o.size() > 4) ao.push_back(o[4]);
		Ref y = decompose_op(b, SKOP_ATTENTION, ao, at)[0];   /* (the same attributes: scale, causal) */
		sk_expr *wrt[3] = { o[0].p, o[1].p, o[2].p }, *g[3] = { nullptr, nullptr, nullptr };
		if (sk_grad(b.ctx, y.p, o[3].p, wrt, 3, g) != SK_OK) raise_last();
		return { Ref(g[0]), Ref(g[1]), Ref(g[2]) };
	}
	case SKOP_CONV2D: {   /* per group: the KH KW shifted (strided, dilated) views of the padded x side by side ([N, C KH KW, Ho Wo]), then one product with the weight's rows */
		const Ref &w = o[1];
		Items xd = b.dims(o[0]), wd = b.dims(w);
		const Item nb = xd[0];   /* (the batch: known or symbolic) */
		const int64_t c = b.known(xd[1], "conv2d(): the number of channels"), h = b.known(xd[2], "conv2d(): the height"), wid = b.known(xd[3], "conv2d(): the width");
		const int64_t oc = b.known(wd[0], "conv2d(): the output channels"), kh = b.known(wd[2], "conv2d(): the kernel's height"), kw = b.known(wd[3], "conv2d(): the kernel's width");
		const int64_t sh = attr_i(at, "stride_h"), sw = attr_i(at, "stride_w"), ph = attr_i(at, "pad_h"), pw = attr_i(at, "pad_w"), dh = attr_i(at, "dilation_h"), dw = attr_i(at, "dilation_w"), g = attr_i(at, "groups");
		const int64_t ho = (h + 2 * ph - dh * (kh - 1) - 1) / sh + 1, wo = (wid + 2 * pw - dw * (kw - 1) - 1) / sw + 1, cg = c / g, og = oc / g;
		Ref x = o[0];
		if (ph || pw) x = b.pad(x, { 0, 0, 0, 0, ph, ph, pw, pw }, 0.0);
		std::vector<Ref> ys;
		for (int64_t q = 0; q < g; q++) {
			std::vector<Ref> cols;
			for (int64_t i = 0; i < kh; i++) for (int64_t j = 0; j < kw; j++) {
				std::vector<Range> r = b.all(1);
				r.push_back(b.rng(q * cg, (q + 1) * cg));
				Range rows = b.rng(i * dh, i * dh + sh * (ho - 1) + 1), columns = b.rng(j * dw, j * dw + sw * (wo - 1) + 1);
				rows.step = sh; columns.step = sw;
				r.push_back(rows); r.push_back(columns);
				cols.push_back(b.reshape(b.slice(x, r), { nb, cg, 1, ho * wo }));
			}
			Ref col = b.reshape(cols.size() == 1 ? cols[0] : b.concat(cols, 2), { nb, cg * kh * kw, ho * wo });
			Ref wq = g == 1 ? w : b.slice(w, { b.rng(q * og, (q + 1) * og) });
			ys.push_back(b.matmul(b.reshape(wq, { og, cg * kh * kw }), col));
		}
		Ref y = b.reshape(ys.size() == 1 ? ys[0] : b.concat(ys, 1), { nb, oc, ho, wo });
		if (o.size() > 2) {
			int yd = dtype(y);
			Ref bias = b.reshape(o[2], { 1, oc, 1, 1 });
			y = b.add(y, yd >= 0 && dtype(bias) != yd ? b.cast(bias, yd) : bias);
		}
		return { y };
	}
	case SKOP_SSM_SCAN: {   /* Mamba2's state space duality over the T tokens of a run (quadratic in T): decays exp(cs_i - cs_j) of the running sums of dt A, y = (L o C B^T)(dt x) + the state read by C, decayed */
		if (o.size() == 7) return ssm_scan_varlen(b, o);
		Ref x = o[0], dt = o[1], aa = o[2], bm = o[3], cm = o[4], st = o[5];
		Items xd = b.dims(x);
		const int f = compute_of(dtype(x));
		int64_t t = b.known(xd[1], "the number of tokens of ssm_scan()"), h = b.known(xd[2], "the heads"), g = b.known(b.dims(bm)[2], "the groups");
		Item bb = xd[0];
		x = b.cast(x, f); dt = b.cast(dt, f); aa = b.cast(aa, f); bm = b.cast(bm, f); cm = b.cast(cm, f); st = b.cast(st, f);
		Ref xh = b.permute(x, { 0, 2, 1, 3 });                                                      /* [B, H, T, P] */
		Ref dtp = b.un("softplus", Ref(dt));
		Ref a = b.permute(b.mul(dtp, b.reshape(aa, { 1, 1, h })), { 0, 2, 1 });                     /* [B, H, T]: dt A */
		Ref dtt = b.permute(dtp, { 0, 2, 1 });
		Ref bh = b.permute(h == g ? bm : b.repeat_interleave(bm, h / g, 2), { 0, 2, 1, 3 });        /* [B, H, T, N] */
		Ref ch = b.permute(h == g ? cm : b.repeat_interleave(cm, h / g, 2), { 0, 2, 1, 3 });
		Ref upper = b.reshape(b.cast(b.less(b.iota(2, 0, t), b.add(b.iota(2, 1, t), 1)), f), { 1, 1, t, t });
		Ref gc = b.reshape(b.matmul(b.reshape(a, { bb, h, 1, t }), upper), { bb, h, t });          /* the running sums */
		Ref lower = b.less(b.iota(2, 1, t), b.add(b.iota(2, 0, t), 1));
		Ref diff = b.sub(b.reshape(gc, { bb, h, t, 1 }), b.reshape(gc, { bb, h, 1, t }));
		Ref decay = b.ex(b.where(lower, diff, -INFINITY));
		Ref cb = b.matmul(ch, b.permute(bh, { 0, 1, 3, 2 }));                                       /* [B, H, T, T]: C_i . B_j */
		Ref xdt = b.mul(xh, b.reshape(dtt, { bb, h, t, 1 }));
		Ref y = b.add(b.matmul(b.mul(decay, cb), xdt), b.mul(b.matmul(ch, b.permute(st, { 0, 1, 3, 2 })), b.reshape(b.ex(gc), { bb, h, t, 1 })));
		std::vector<Range> lr = b.all(2);
		lr.push_back(b.rng(-1, bld::Bound()));
		Ref lastg = b.slice(gc, lr);                                                                 /* [B, H, 1] */
		Ref wj = b.mul(b.ex(b.sub(lastg, gc)), dtt);
		Ref s = b.add(b.mul(st, b.reshape(b.ex(lastg), { bb, h, 1, 1 })),
			b.matmul(b.permute(b.mul(xh, b.reshape(wj, { bb, h, t, 1 })), { 0, 1, 3, 2 }), bh));
		return { b.permute(y, { 0, 2, 1, 3 }), s };
	}
	case SKOP_GROUP_NORM: {   /* each sample's group of channels with its own mean and variance (no running statistics), in Float32 */
		Items xd = b.dims(o[0]);
		const int in = dtype(o[0]), f = compute_of(in);
		const int64_t g = attr_i(at, "groups"), c = b.known(xd[1], "group_norm(): the number of channels");
		/* [N, groups, the rest]: the rest is C / groups times the dimensions after the channels, which may be of unknown size (a sequence) */
		Ref h = b.reshape(in == f ? o[0] : b.cast(o[0], f), { xd[0], g, Item(-1) });
		Ref cen = b.sub(h, b.mean_last(h));
		h = b.reshape(b.mul(cen, b.rsqrt(b.add(b.mean_last(b.mul(cen, cen)), attr_f(at, "eps")))), xd);
		Items per_channel(xd.size(), Item(1));
		per_channel[1] = Item(c);
		for (size_t k = 1; k < o.size(); k++) {
			Ref v = b.reshape(dtype(o[k]) == f ? o[k] : b.cast(o[k], f), per_channel);
			h = k == 1 ? b.mul(h, v) : b.add(h, v);
		}
		return { in >= 0 && in != f ? b.cast(h, in) : h };
	}
	case SKOP_BATCH_NORM: {   /* (widen round 11) the batch's mean and biased variance per channel (over N and every axis after C), in Float32 */
		Items xd = b.dims(o[0]);
		const int in = dtype(o[0]), f = compute_of(in);
		const int64_t c = b.known(xd[1], "batch_norm(): the number of channels");
		auto mean_ax = [&](const Ref &t, int64_t ax) { Item n = b.dims(t)[(size_t)ax]; return b.div(b.sum1(t, ax, true), n.is_int ? Opd(n.v) : Opd(b.mul(1, n.e))); };
		Ref h = b.reshape(in == f ? o[0] : b.cast(o[0], f), { xd[0], Item(c), Item(-1) });   /* [N, C, the rest] */
		Ref m = mean_ax(mean_ax(h, 2), 0), cen = b.sub(h, m);
		Ref v = mean_ax(mean_ax(b.mul(cen, cen), 2), 0);
		h = b.reshape(b.mul(cen, b.rsqrt(b.add(v, attr_f(at, "eps")))), xd);
		Items per_channel(xd.size(), Item(1));
		per_channel[1] = Item(c);
		for (size_t k = 1; k < o.size(); k++) {
			Ref w = b.reshape(dtype(o[k]) == f ? o[k] : b.cast(o[k], f), per_channel);
			h = k == 1 ? b.mul(h, w) : b.add(h, w);
		}
		return { in >= 0 && in != f ? b.cast(h, in) : h, b.reshape(m, { Item(c) }), b.reshape(v, { Item(c) }) };
	}
	}
	raise(SK_E_INTERNAL, "no decomposition for operation %d", op);
}

} // namespace

/* ---- what the rest of libskein uses ---- */

const char *named_name(int op) { return nop(op).name; }
uint32_t named_noutputs(int op) { return nop(op).nout; }

/* the node of a named operation (its value, or with several results the node the RESULT nodes read); ops borrowed */
sk_expr *named_node(sk_context *ctx, int op, sk_expr *const *ops, uint32_t n, const sk_attr *attrs, size_t nattrs, const sk_expr *like)
{
	auto ext = std::make_shared<Ext>();
	std::vector<Type> outs;
	Type t;

	if (!normalise(op, attrs, nattrs, ext->attrs)) return nullptr;
	for (uint32_t i = 0; i < n; i++) if (!ops[i]) { fail(SK_E_INVALID_ARGUMENT, "%s(): operand %u is missing", nop(op).name, i); return nullptr; }
	ext->name = nop(op).name;
	ext->key = ext->name;
	if (op == SKOP_SCAN) {   /* a scan is made by sk_scan(); rebuilt (new operands of the same types) it keeps its body */
		if (!like || like->op != SKOP_SCAN || !like->ext->scan) { fail(SK_E_INVALID_ARGUMENT, "scan(): made by sk_scan() (a body), not sk_apply()"); return nullptr; }
		if (!scan_retype(like, ops, n, outs)) return nullptr;
		ext->scan = like->ext->scan;
		ext->key = like->ext->key;
	} else if (is_ctl(op)) {   /* likewise: made by sk_while_loop(), sk_cond(), sk_custom_vjp() */
		if (!like || like->op != op || !like->ext->ctl) { fail(SK_E_INVALID_ARGUMENT, "%s(): made from a body, not sk_apply()", nop(op).name); return nullptr; }
		if (!ctl_retype(like, ops, n, outs)) return nullptr;
		ext->ctl = like->ext->ctl;
		ext->key = like->ext->key;
		ext->attrs.v.clear();
		for (const sk_attr &a : like->ext->attrs.v) ext->attrs.add(a);
	} else if (!infer_named(op, ops, n, ext->attrs, outs)) return nullptr;
	ext->outputs = outs;
	ext->ctx = ctx;
	if (outs.size() == 1) t = outs[0];
	std::vector<sk_expr *> in(ops, ops + n);
	for (sk_expr *e : in) retain(e);
	sk_expr *x = expr_new(ctx, op, t, in.data(), n, nullptr, 0, 0);
	x->ext = ext;
	return x;
}

/* sk_apply() of a named operation: out[0] (one result) or out[0 .. nout) */
sk_status apply_named(sk_context *ctx, int op, sk_expr *const *ops, uint32_t n, const sk_attr *attrs, size_t nattrs, sk_expr **out, size_t nout)
{
	uint32_t k = nop(op).nout;
	sk_expr *x;

	if (nout < k) return fail(SK_E_INVALID_ARGUMENT, "%s() has %u results: no room for them", nop(op).name, k);
	if (!(x = named_node(ctx, op, ops, n, attrs, nattrs))) return last_status();
	if (k == 1) { out[0] = x; return SK_OK; }
	for (uint32_t i = 0; i < k; i++) {
		int64_t iv = i;
		sk_expr *in[1] = { retain(x) };
		out[i] = expr_new(ctx, SKOP_RESULT, x->ext->outputs[i], in, 1, &iv, 1, 0);
	}
	release(x);
	return SK_OK;
}

/* the decomposition of the named node x applied to ops (x's operands, or replacements of them): new references in outs */
/* (compiler round 4, item 3) attention as one of the standard library's implementations, where the graph's compiler chose one for a node by
 * measurement (graph.cpp: attention_choice): the node's decomposition is then that function of skeinlang/std.skein, lowered with its
 * loops as generated kernels, on the node's own operands. impl 1: flashAttention, 2: flashDecoding (one query a head).
 * attention_std_fits(): the attentions the two are written for: one batch, no mask, sinks or soft cap, the default scale, Float32, Float16 or
 * BFloat16 operands (compiler round 12: q, k and v each of its own type; the result of q's, as the library returns it),
 * queries and keys of sizes known when building. flashDecoding's tiles of at most 32 (the library's default): the largest that divides
 * the length, or 32 with a shorter last tile where none of at least 8 does (decision 42: the library takes any length) */
thread_local const std::map<const sk_expr *, int> *tl_attention_impl = nullptr;
/* the largest tile of at most 32 that divides n, when it is of at least 8 (or n itself); else 32, the last tile shorter */
static int64_t attention_tile(int64_t n)
{
	for (int64_t d = n < 32 ? n : 32; d >= 1; d--) if (n % d == 0) return d >= 8 || d == n ? d : 32;
	return 32;
}
/* (compiler round 10) flashDecoding's parts for s keys: parts of about `tpp` tiles (0: four), whatever the tiles divide into (a part
 * may end in a shorter tile, and the last part be shorter: one kernel all the same). The choice among tpp is the measurement's
 * (graph.cpp attention_measure): on an RTX 3090, CUDA and Vulkan, 4000 keys took 1775 us in one part, 544 in four, 207 in 32 */
int64_t attention_std_chunks(int64_t s, int tpp)
{
	const int64_t kt = attention_tile(s), tiles = (s + kt - 1) / kt, per = tpp > 0 ? tpp : 4;
	return std::max<int64_t>(1, (tiles + per - 1) / per);
}
bool attention_std_tiles_differ(int64_t t, int64_t s)
{
	return (t >= 64 && attention_tile(t) != 32) || (s >= 64 && attention_tile(s) != 32);
}
bool attention_std_fits(const sk_expr *x)
{
	if (x->op != SKOP_ATTENTION || x->n != 3 || !x->ext) return false;
	const AttrList &at = x->ext->attrs;
	const Type &q = x->in[0]->t, &k = x->in[1]->t, &v = x->in[2]->t;
	if (q.ndim != 4 || k.ndim != 4 || v.ndim != 4 || q.dims[0] != 1 || k.dims[0] != 1 || v.dims[0] != 1) return false;
	/* (compiler round 12) Float32, Float16 or BFloat16 operands, each its own (the library converts what it reads and returns q's type) */
	for (const Type *t : { &q, &k, &v }) if (t->dtype != SK_FLOAT32 && t->dtype != SK_FLOAT16 && t->dtype != SK_BFLOAT16) return false;
	if (x->t.dtype != q.dtype) return false;
	if (q.dims[1] <= 0 || k.dims[1] <= 0 || q.dims[3] <= 0 || v.dims[3] <= 0) return false;
	if (q.dims[2] <= 0 || k.dims[2] <= 0) return false;   /* (sizes known when building) */
	double sc = attr_f(at, "scale"), cap = attr_f(at, "softcap");
	if (cap != 0 && !std::isnan(cap)) return false;
	return std::isnan(sc) || std::fabs(sc * std::sqrt((double)q.dims[3]) - 1.0) < 1e-6;
}
static Ref attention_std(Dec &b, const std::vector<Ref> &o, const AttrList &at, int impl)
{
	Items qd = b.dims(o[0]), kd = b.dims(o[1]), vd = b.dims(o[2]);
	Ref q = b.reshape(o[0], { qd[1], qd[2], qd[3] }), k = b.reshape(o[1], { kd[1], kd[2], kd[3] }), v = b.reshape(o[2], { vd[1], vd[2], vd[3] });
	auto tn = [&](const Ref &r) { int dt = dtype(r); return dt == SK_FLOAT16 ? "f16" : dt == SK_BFLOAT16 ? "bf16" : "f32"; };
	std::string src = std::string("skein 1;\n(q: ") + tn(q) + "[hq, t, d], k: " + tn(k) + "[hk, s, d], v: " + tn(v) + "[hk, s, dv]) => ";
	if (!qd[2].is_int || !kd[2].is_int) raise(SK_E_VALUE, "the standard library's attention: sizes not known when building");
	const int tpp = impl >> 8;   /* (flashDecoding: the tiles a part, as measured; 0: not measured, four) */
	impl &= 0xff;
	int64_t qt = attention_tile(qd[2].v), kt = attention_tile(kd[2].v);
	/* (compiler round 12) flashAttention, `tpp` 1: the library's own tiles of 32 from 64 queries / keys on, the last tile shorter, where
	 * the measurement found them faster than the tile that divides the length (graph.cpp attention_measure: 25 for 500 or 1000 was
	 * 16 to 22% slower on CUDA, up to 12% on Vulkan; some lengths are no single kernel with a short tile, and keep the dividing one) */
	if (impl != 2 && tpp == 1) { if (qd[2].v >= 64) qt = 32; if (kd[2].v >= 64) kt = 32; }
	const int64_t chunks = attention_std_chunks(kd[2].v, tpp);
	if (impl == 2) src += "flashDecoding(q, k, v, chunks: " + std::to_string(chunks) + ", ktile: " + std::to_string(kt) + ")";
	else src += std::string("flashAttention(q, k, v") + (attr_i(at, "causal") ? ", causal: true" : "") + ", qtile: " + std::to_string(qt) + ", ktile: " + std::to_string(kt) + ")";
	src += "\n";
	sk_lang_arg args[3] = { { "q", nullptr, q.p, nullptr, nullptr }, { "k", nullptr, k.p, nullptr, nullptr }, { "v", nullptr, v.p, nullptr, nullptr } };
	const char *opts[1] = { "kernels=true" };
	sk_named_expr *outs = nullptr;
	sk_lang_run_check *checks = nullptr;
	size_t nouts = 0, nchecks = 0;
	char *json = nullptr;
	sk_status st = sk_lang_build(b.ctx, "<attention>", src.c_str(), src.size(), args, 3, opts, 1, &outs, &nouts, &checks, &nchecks, &json);
	if (json) sk_free_string(json);
	if (st != SK_OK) raise_last();
	Ref y = nouts == 1 && !nchecks && outs[0].expr ? Ref::borrow(outs[0].expr) : Ref();
	sk_lang_free_built(outs, nouts, checks, nchecks);
	if (!y.p) raise(SK_E_VALUE, "the standard library's %s as attention: not one value without run checks", impl == 2 ? "flashDecoding" : "flashAttention");
	return b.reshape(y, { qd[0], qd[1], qd[2], vd[3] });
}

namespace {
/* (DecompMemoScope) a decomposition over inputs of the operands' types: the inputs, and what the decomposition gave (held) */
struct DecompMemo { std::vector<sk_expr *> ins, outs, consts; bool ok = true; };   /* (consts: its scalar constants, made again at each use as a
                                                                                    * fresh decomposition makes them: the same steps either way; ok: false where it has other leaves) */
struct DecompMemos { sk_context *ctx = nullptr; std::map<std::string, DecompMemo> m; };
thread_local DecompMemos *tl_decomp_memo = nullptr;
bool decompose_once(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs);
/* the key of x's decomposition over operands of these types, or "" where it is not kept: an operation decomposed by autodiff, operands of
 * known sizes and none a constant (a decomposition may fold a constant), attributes of single values */
std::string decomp_key(const sk_expr *x, const std::vector<sk_expr *> &ops)
{
	switch (x->op) {
	case SKOP_RMS_NORM_GRAD: case SKOP_SOFTMAX_GRAD: case SKOP_SILU_GRAD: case SKOP_ROPE_GRAD: case SKOP_LAYER_NORM_GRAD: case SKOP_GELU_GRAD: break;
	default: return "";
	}
	std::string k = std::to_string(x->op);
	for (const sk_expr *o : ops) {
		if (o->op == SKOP_CONSTANT || o->t.ndim < 0 || o->t.dtype < 0) return "";
		k += "|" + std::to_string(o->t.dtype) + ":";
		for (int a = 0; a < o->t.ndim; a++) { if (o->t.dims[a] < 0) return ""; k += std::to_string(o->t.dims[a]) + ","; }
	}
	char b[64];
	for (const sk_attr &a : x->ext->attrs.v) {
		k += std::string("|") + (a.name ? a.name : "") + "=";
		switch (a.kind) {
		case SK_ATTR_INT: k += std::to_string(a.u.i); break;
		case SK_ATTR_FLOAT: snprintf(b, sizeof b, "%a", a.u.f); k += b; break;
		case SK_ATTR_BOOL: k += a.u.b ? "1" : "0"; break;
		case SK_ATTR_DTYPE: k += std::to_string((int)a.u.dtype); break;
		case SK_ATTR_STRING: k += a.u.s ? a.u.s : ""; break;
		default: return "";
		}
	}
	return k;
}
}

bool decompose_named(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs)
{
	std::string key = tl_decomp_memo && (!tl_decomp_memo->ctx || tl_decomp_memo->ctx == ctx) ? decomp_key(x, ops) : "";
	if (key.empty()) return decompose_once(ctx, x, ops, outs);
	tl_decomp_memo->ctx = ctx;
	auto it = tl_decomp_memo->m.find(key);
	if (it == tl_decomp_memo->m.end()) {
		DecompMemo d;
		for (size_t j = 0; j < ops.size(); j++) {
			d.ins.push_back(expr_new(ctx, SKOP_INPUT, ops[j]->t, nullptr, 0, nullptr, 0, 0));
			d.ins.back()->name = strdup(("dm" + std::to_string(j)).c_str());
		}
		if (!decompose_once(ctx, x, d.ins, d.outs)) { for (sk_expr *e : d.ins) release(e); return false; }
		std::set<const sk_expr *> seen(d.ins.begin(), d.ins.end());
		std::vector<sk_expr *> st;
		for (sk_expr *o : d.outs) if (o) st.push_back(o);
		while (!st.empty()) {
			sk_expr *y = st.back();
			st.pop_back();
			if (!seen.insert(y).second) continue;
			if (y->n == 0) { if (y->op == SKOP_CONSTANT && !y->tensor && y->t.ndim == 0) d.consts.push_back(y); else d.ok = false; }
			for (uint32_t k = 0; k < y->n; k++) st.push_back(y->in[k]);
		}
		it = tl_decomp_memo->m.emplace(key, std::move(d)).first;
	}
	if (!it->second.ok) return decompose_once(ctx, x, ops, outs);
	/* (the operands in the inputs' places and new constants: the decomposition's nodes made again, new) */
	std::map<const sk_expr *, sk_expr *> put;
	std::vector<sk_expr *> made;
	for (size_t j = 0; j < ops.size(); j++) put[it->second.ins[j]] = ops[j];
	for (const sk_expr *c : it->second.consts) { made.push_back(expr_new(ctx, SKOP_CONSTANT, c->t, nullptr, 0, c->iv.data(), (uint32_t)c->iv.size(), c->fv)); put[c] = made.back(); }
	std::vector<sk_expr *> roots, res;
	for (sk_expr *o : it->second.outs) if (o) roots.push_back(o);
	const bool done = substitute(ctx, nullptr, 0, roots, res, nullptr, nullptr, &put);
	for (sk_expr *m : made) release(m);
	if (!done) return false;
	outs.clear();
	size_t k = 0;
	for (sk_expr *o : it->second.outs) outs.push_back(o ? res[k++] : nullptr);
	return true;
}

namespace {
bool decompose_once(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs)
{
	if (x->op == SKOP_SCAN) return scan_unroll(ctx, x, ops, outs);
	if (is_ctl(x->op)) return ctl_decompose(ctx, x, ops, outs);
	try {
		Dec b(ctx);
		std::vector<Ref> o;
		for (sk_expr *e : ops) o.push_back(Ref::borrow(e));
		/* results of no elements: empty, whatever the operation (a reduction inside its decomposition over an empty axis would refuse: softmax of [4, 0]) */
		bool empty = !x->ext->outputs.empty();
		for (const Type &t : x->ext->outputs) {
			bool none = t.ndim >= 0 && t.dtype >= 0;
			for (int a = 0; none && a < t.ndim; a++) none = t.dims[a] >= 0;
			if (none) { none = false; for (int a = 0; a < t.ndim; a++) if (t.dims[a] == 0) none = true; }
			if (!none) empty = false;
		}
		std::vector<Ref> r;
		if (empty) for (const Type &t : x->ext->outputs) { Items d; for (int a = 0; a < t.ndim; a++) d.push_back(Item(t.dims[a])); r.push_back(b.full(d, (int64_t)0, t.dtype)); }
		else if (x->op == SKOP_ATTENTION && tl_attention_impl && tl_attention_impl->count(x)) r = { attention_std(b, o, x->ext->attrs, tl_attention_impl->at(x)) };
		else r = decompose_op(b, x->op, o, x->ext->attrs);
		outs.clear();
		for (Ref &e : r) { outs.push_back(e.p); e.p = nullptr; }
		return true;
	} catch (const Fail &f) {
		fail(f.st, "The decomposition of %s(): %s", nop(x->op).name, f.msg.c_str());
		return false;
	}
}
}

DecompMemoScope::DecompMemoScope() : outer(tl_decomp_memo == nullptr) { if (outer) tl_decomp_memo = new DecompMemos; }
DecompMemoScope::~DecompMemoScope()
{
	if (!outer) return;
	for (auto &kv : tl_decomp_memo->m) { for (sk_expr *e : kv.second.ins) release(e); for (sk_expr *e : kv.second.outs) if (e) release(e); }
	delete tl_decomp_memo;
	tl_decomp_memo = nullptr;
}

} // namespace sk

namespace sk {
RopeMemoScope::RopeMemoScope() : outer(tl_rope_memo == nullptr) { if (outer) tl_rope_memo = new Memos; }
RopeMemoScope::~RopeMemoScope() { if (outer) { delete tl_rope_memo; tl_rope_memo = nullptr; } }
}

namespace sk { namespace bld { thread_local std::map<const sk_expr *, std::vector<int64_t>> *tl_dim_hint = nullptr, *tl_dim_max = nullptr; } }
