// SPDX-License-Identifier: MIT OR Apache-2.0
/* Type promotion and the inference of dtype and shape for every operation. Shared by the builders (build time, with unknowns)
 * and by backends that re-check at run time (exact types). Ported from ext-buffers-graph (infer.c). */
#include "core.h"
#include <cinttypes>
#include <cstdio>

namespace sk {

const char *const op_names[OP_REGISTRY_COUNT] = {
	"reshape", "permute", "broadcast_to", "slice", "pad", "flip", "update_slice",
	"neg", "exp", "log", "sqrt", "sin", "reciprocal",
	"add", "sub", "mul", "div", "pow", "maximum", "less", "equal", "floor_divide", "remainder", "fmod",
	"bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift",
	"where", "cast", "sum", "max", "prod", "matmul", "take", "full", "arange", "contiguous",
	"scatter_add", "shape_of", "concat", "cos", "tanh", "erf", "sigmoid",
	"external", "result", "input", "constant", "dim", "topk_values", "topk_indices", "scatter_max", "scatter_min", "bitcast", "real", "imag", "complex",
	"rms_norm", "layer_norm", "softmax", "silu", "gelu", "softplus", "rope", "rope_tables",
	"attention", "attention_kv", "gated_delta_rule", "causal_conv1d", "matmul_nbits", "attention_grad", "rms_norm_grad", "softmax_grad", "silu_grad", "rope_grad", "cross_entropy", "cross_entropy_grad", "adamw", "shard", "philox", "set_rows", "scan", "while_loop", "cond", "custom_vjp", "clamp", "callback", "topk", "conv2d", "group_norm", "ssm_scan", "conv2d_grad", "batch_norm", "batch_norm_grad", "layer_norm_grad", "gelu_grad",
	"tensor",
};

bool int_fits(int dt, int64_t v)
{
	int k = kind_of(dt), bits = desc(dt).bits;

	if (k == K_INT) return bits >= 64 || (v >= -((int64_t)1 << (bits - 1)) && v < ((int64_t)1 << (bits - 1)));
	if (k == K_UINT) return v >= 0 && (bits >= 64 || v < ((int64_t)1 << bits));
	return true;
}

void shape_fmt(char *buf, size_t n, const int64_t *dims, int ndim)
{
	size_t o = 0;

	if (ndim < 0) { snprintf(buf, n, "[unknown rank]"); return; }
	buf[o++] = '[';
	for (int i = 0; i < ndim && o + 24 < n; i++) {
		if (i) { buf[o++] = ','; buf[o++] = ' '; }
		if (dims[i] < 0) buf[o++] = '?';
		else o += snprintf(buf + o, n - o, "%" PRId64, dims[i]);
	}
	buf[o++] = ']';
	buf[o] = 0;
}

/* ---- promotion ------------------------------------------------------------------------ */

/* the floating point format of a floating or complex dtype, -1 for the others */
static int fcomp(int dt)
{
	switch (dt) {
	case SK_COMPLEX32: return SK_FLOAT16;
	case SK_BCOMPLEX32: return SK_BFLOAT16;
	case SK_COMPLEX64: return SK_FLOAT32;
	case SK_COMPLEX128: return SK_FLOAT64;
	}
	return kind_of(dt) == K_FLOAT ? dt : -1;
}

static bool lowprec(int f) { return f != SK_FLOAT32 && f != SK_FLOAT64; }

static int promote_float(int a, int b, Err *e)
{
	if (a == b) return a;
	if (lowprec(a) && lowprec(b)) {
		ETYPE(e, "Cannot promote %s and %s: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))", dtname(a), dtname(b));
		return -2;
	}
	if (lowprec(a)) return b;
	if (lowprec(b)) return a;
	return SK_FLOAT64;
}

static int complex_of(int f, Err *e)
{
	switch (f) {
	case SK_FLOAT16: return SK_COMPLEX32;
	case SK_BFLOAT16: return SK_BCOMPLEX32;
	case SK_FLOAT32: return SK_COMPLEX64;
	case SK_FLOAT64: return SK_COMPLEX128;
	}
	ETYPE(e, "There is no complex type with %s components; cast() the operands to Complex64 (cast($x, DType::Complex64))", dtname(f));
	return -2;
}

static int signed_with_bits(int bits)
{
	switch (bits) {
	case 2: return SK_INT2;
	case 4: return SK_INT4;
	case 8: return SK_INT8;
	case 16: return SK_INT16;
	case 32: return SK_INT32;
	}
	return SK_INT64;
}

int promote(int a, int b, Err *e)
{
	int ka, kb, fa, fb, f;

	if (a == b) return a;
	ka = kind_of(a); kb = kind_of(b);
	if (ka == K_BOOL) return b;
	if (kb == K_BOOL) return a;
	if (ka == K_COMPLEX || kb == K_COMPLEX) {
		fa = fcomp(a); fb = fcomp(b);
		f = fa < 0 ? fb : fb < 0 ? fa : promote_float(fa, fb, e);
		return f < 0 ? -2 : complex_of(f, e);
	}
	if (ka == K_FLOAT || kb == K_FLOAT) {
		if (ka != K_FLOAT) return b;
		if (kb != K_FLOAT) return a;
		return promote_float(a, b, e);
	}
	{
		int ba = desc(a).bits, bb = desc(b).bits;

		if (ka == kb) return ba >= bb ? a : b;
		{
			int sbits = ka == K_INT ? ba : bb, ubits = ka == K_INT ? bb : ba;
			int need = sbits > ubits + 1 ? sbits : ubits + 1;

			if (need > 64) {
				ETYPE(e, "Cannot promote %s and %s: no integer type holds both; cast() both to Float64 (cast($x, DType::Float64)), or one of them to the other's type", dtname(a), dtname(b));
				return -2;
			}
			return signed_with_bits(need <= 2 ? 2 : need <= 4 ? 4 : need <= 8 ? 8 : need <= 16 ? 16 : need <= 32 ? 32 : 64);
		}
	}
}

int default_dtype(int weak)
{
	return weak == 1 ? SK_BOOL : weak == 2 ? SK_INT64 : SK_FLOAT64;
}

int resolve(const Type *ts, int n, Err *e)
{
	int p = -3, wk = 0;
	bool any_weak = false;

	/* an operand of unknown dtype: nothing is decided now (it could make the others promotable, e.g. a complex operand of concat);
	 * the run checks it with the exact types */
	for (int i = 0; i < n; i++) if (!ts[i].weak && ts[i].dtype < 0) return -1;
	for (int i = 0; i < n; i++) {
		if (ts[i].weak) {
			any_weak = true;
			if (ts[i].weak > wk) wk = ts[i].weak;
		} else if (p == -3) {
			p = ts[i].dtype;
		} else if ((p = promote(p, ts[i].dtype, e)) == -2) {
			return -2;
		}
	}
	if (p == -3) {
		return any_weak ? default_dtype(wk) : -1;
	}
	for (int i = 0; i < n; i++) {
		if (ts[i].weak == 2 && kind_of(p) == K_BOOL) p = SK_INT64;
		else if (ts[i].weak == 3 && kind_of(p) != K_FLOAT && kind_of(p) != K_COMPLEX) {
			if ((p = promote(p, SK_FLOAT64, e)) == -2) return -2;
		}
	}
	return p;
}

/* ---- shapes ---------------------------------------------------------------------------- */

static bool broadcast(const Type *a, const Type *b, Type *out, Err *e)
{
	int nd;

	if (a->ndim < 0 || b->ndim < 0) { out->ndim = -1; return true; }
	nd = a->ndim > b->ndim ? a->ndim : b->ndim;
	out->ndim = nd;
	for (int i = 0; i < nd; i++) {
		int64_t x = i < nd - a->ndim ? 1 : a->dims[i - (nd - a->ndim)];
		int64_t y = i < nd - b->ndim ? 1 : b->dims[i - (nd - b->ndim)];

		if (x >= 0 && y >= 0) {
			if (x != y && x != 1 && y != 1) {
				char sa[96], sb[96];
				shape_fmt(sa, sizeof sa, a->dims, a->ndim);
				shape_fmt(sb, sizeof sb, b->dims, b->ndim);
				EVALUE(e, "Shapes %s and %s cannot be broadcast together", sa, sb);
				return false;
			}
			out->dims[i] = x == 1 ? y : x;
		} else if (x == 1) {
			out->dims[i] = y;
		} else if (y == 1) {
			out->dims[i] = x;
		} else {
			out->dims[i] = x >= 0 ? x : y;   /* an unknown dimension is checked when computing */
		}
	}
	return true;
}

int64_t slice_range(int64_t dim, int64_t start, int64_t stop, int64_t step, int flags, int64_t *first)
{
	bool none_start = flags & 1, none_stop = flags & 2;
	int64_t lo, hi;

	if (step > 0) {
		lo = none_start ? 0 : start;
		hi = none_stop ? dim : stop;
		if (lo < 0) { lo += dim; if (lo < 0) lo = 0; } else if (lo > dim) lo = dim;
		if (hi < 0) { hi += dim; if (hi < 0) hi = 0; } else if (hi > dim) hi = dim;
		*first = lo;
		return hi > lo ? (hi - lo - 1) / step + 1 : 0;
	}
	lo = none_start ? dim - 1 : start;
	hi = none_stop ? -1 : stop;
	if (!none_start) { if (lo < 0) { lo += dim; if (lo < 0) lo = -1; } else if (lo >= dim) lo = dim - 1; }
	if (!none_stop) { if (hi < 0) { hi += dim; if (hi < 0) hi = -1; } else if (hi >= dim) hi = dim - 1; }
	*first = lo;
	return lo > hi ? (lo - hi - 1) / (-step) + 1 : 0;
}

static int64_t known_total(const Type *t)
{
	int64_t n = 1;

	if (t->ndim < 0) return -1;
	for (int i = 0; i < t->ndim; i++) {
		if (t->dims[i] < 0) return -1;
		if (t->dims[i] && n > INT64_MAX / t->dims[i]) return -1;
		n *= t->dims[i];
	}
	return n;
}

/* ---- per operation ---------------------------------------------------------------------- */

static int floatify(int dt)
{
	if (dt < 0) return -1;
	return kind_of(dt) == K_FLOAT || kind_of(dt) == K_COMPLEX ? dt : SK_FLOAT64;
}

static bool infer_binary(int op, const Type *in, Type *out, Err *e)
{
	int c = resolve(in, 2, e), k;

	if (c == -2) return false;
	if (c >= 0) {
		k = kind_of(c);
		switch (op) {
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_POW: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD:
			if (k == K_BOOL) { ETYPE(e, "%s() is not defined for bool operands; use bitwise_and()/bitwise_or() for logic, or cast() them to a number first (cast($x, DType::Int64))", op_names[op]); return false; }
			if (k == K_COMPLEX && (op == SKOP_FLOOR_DIVIDE || op == SKOP_REMAINDER || op == SKOP_FMOD)) { ETYPE(e, "%s() is not defined for complex operands; use div() and the real or imaginary parts instead", op_names[op]); return false; }
			break;
		case SKOP_MAXIMUM: case SKOP_LESS:
			if (k == K_COMPLEX || (k == K_BOOL && op == SKOP_MAXIMUM)) { ETYPE(e, "%s() is not defined for %s operands: they have no order%s", op_names[op], dtname(c), k == K_BOOL ? "; cast() them to Int8 first" : ""); return false; }
			break;
		case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR:
			if (k != K_BOOL && k != K_INT && k != K_UINT) { ETYPE(e, "%s() needs integer or bool operands, got %s; cast() them to an integer type (cast($x, DType::Int64))", op_names[op], dtname(c)); return false; }
			break;
		case SKOP_BITWISE_LEFT_SHIFT: case SKOP_BITWISE_RIGHT_SHIFT:
			if (k != K_INT && k != K_UINT) { ETYPE(e, "%s() needs integer operands, got %s; cast() them to an integer type (cast($x, DType::Int64))", op_names[op], dtname(c)); return false; }
			break;
		}
	}
	out->dtype = op == SKOP_LESS || op == SKOP_EQUAL ? SK_BOOL : op == SKOP_DIV ? floatify(c) : c;
	return broadcast(&in[0], &in[1], out, e);
}

/* the axes of a reduction, normalised: marks them in mask[]; ndim is known */
static bool reduce_axes(const int64_t *iv, uint32_t niv, int ndim, bool *mask, Err *e)
{
	memset(mask, 0, MAX_NDIM);
	if (iv[1]) {
		for (int i = 0; i < ndim; i++) mask[i] = true;
		return true;
	}
	for (uint32_t i = 2; i < niv; i++) {
		int64_t a = iv[i];

		if (a < -ndim || a >= ndim) { EVALUE(e, "axis %" PRId64 " is out of bounds for a tensor of %d dimensions", a, ndim); return false; }
		if (a < 0) a += ndim;
		if (mask[a]) { EVALUE(e, "duplicate axis %" PRId64 " in a reduction", a); return false; }
		mask[a] = true;
	}
	return true;
}

bool infer(int op, const int64_t *iv, uint32_t niv, int adt, const Type *in, uint32_t n, Type *out, Err *e)
{
	const Type *x = n ? &in[0] : NULL;
	char sa[96], sb[96];

	*out = Type();
	out->dtype = -1;
	out->ndim = -1;
	for (uint32_t k = 0; k < n; k++) {   /* a block-quantised tensor is read by cast() only (the dequantisation), and taken along an axis before its
	                                      * last (whole rows of blocks: the experts of a mixture, the rows of an embedding) */
		bool rows = op == SKOP_TAKE && k == 0 && niv > 0 && in[0].ndim > 1 && (iv[0] < 0 ? iv[0] + in[0].ndim : iv[0]) < in[0].ndim - 1;
		if (in[k].dtype >= 0 && is_quant(in[k].dtype) && op != SKOP_CAST && !rows) {
			ETYPE(e, "%s() cannot read a %s tensor: cast() it to a floating point dtype (the dequantisation) first", op_names[op], dtname(in[k].dtype));
			return false;
		}
	}
	switch (op) {
	case SKOP_RESHAPE: {
		int64_t tot = known_total(x), others = 1;
		int infer = -1;
		bool all_known = true;

		out->dtype = x->dtype;
		out->ndim = (int)niv;
		for (uint32_t k = 0; k < niv; k++) {
			int64_t v = iv[k];

			if (v <= -DYN) { out->dims[k] = -1; all_known = false; continue; }   /* a dimension read when computing */
			if (v >= 0) out->dims[k] = v;
			else if (v == -1) { infer = (int)k; out->dims[k] = -1; all_known = false; continue; }
			else {
				int64_t c = -v - 2;
				if (x->ndim < 0 || c >= x->ndim) { EVALUE(e, "reshape: operand has no dimension %" PRId64, c); return false; }
				out->dims[k] = x->dims[c];
				if (out->dims[k] < 0) { all_known = false; continue; }
			}
			if (out->dims[k] && others > INT64_MAX / out->dims[k]) { EVALUE(e, "The shape is too large"); return false; }
			others *= out->dims[k];
		}
		if (infer >= 0) {
			bool rest_known = true;
			for (uint32_t k = 0; k < niv; k++) if ((int)k != infer && out->dims[k] < 0) rest_known = false;
			if (tot >= 0 && rest_known) {
				if (others == 0 || tot % others) {
					shape_fmt(sa, sizeof sa, x->dims, x->ndim);
					EVALUE(e, "Cannot reshape a tensor of shape %s (%" PRId64 " elements) into the requested shape with one inferred dimension", sa, tot);
					return false;
				}
				out->dims[infer] = tot / others;
			}
		} else if (all_known && tot >= 0 && tot != others) {
			shape_fmt(sa, sizeof sa, x->dims, x->ndim);
			shape_fmt(sb, sizeof sb, out->dims, out->ndim);
			EVALUE(e, "Cannot reshape a tensor of shape %s into %s", sa, sb);
			return false;
		}
		return true;
	}
	case SKOP_PERMUTE_DIMS: {
		bool seen[MAX_NDIM] = {0};

		if (x->ndim < 0) { EVALUE(e, "permute() needs a known rank"); return false; }
		if ((int)niv != x->ndim) { EVALUE(e, "permute(): %u axes given for %d dimensions", niv, x->ndim); return false; }
		out->dtype = x->dtype;
		out->ndim = x->ndim;
		for (uint32_t k = 0; k < niv; k++) {
			if (iv[k] < 0 || iv[k] >= x->ndim || seen[iv[k]]) { EVALUE(e, "permute(): the axes are not a permutation"); return false; }
			seen[iv[k]] = true;
			out->dims[k] = x->dims[iv[k]];
		}
		return true;
	}
	case SKOP_BROADCAST_TO:
		out->dtype = x->dtype;
		out->ndim = (int)niv;
		for (uint32_t k = 0; k < niv; k++) out->dims[k] = iv[k] < 0 ? -1 : iv[k];
		if (x->ndim >= 0) {
			if (x->ndim > (int)niv) goto bad_bcast;
			for (int i = 0; i < x->ndim; i++) {
				int64_t xd = x->dims[x->ndim - 1 - i], t = iv[niv - 1 - i];
				if (xd >= 0 && t >= 0 && xd != 1 && xd != t) goto bad_bcast;
			}
		}
		return true;
	bad_bcast:
		shape_fmt(sa, sizeof sa, x->dims, x->ndim);
		shape_fmt(sb, sizeof sb, out->dims, out->ndim);
		EVALUE(e, "Cannot broadcast a tensor of shape %s to %s", sa, sb);
		return false;
	case SKOP_SLICE: {
		uint32_t na = niv / 4;

		if (x->ndim < 0) { EVALUE(e, "slice() needs a known rank"); return false; }
		if ((int)na > x->ndim) { EVALUE(e, "slice(): %u ranges for a tensor of %d dimensions", na, x->ndim); return false; }
		out->dtype = x->dtype;
		out->ndim = x->ndim;
		for (int i = 0; i < x->ndim; i++) out->dims[i] = x->dims[i];
		for (uint32_t i = 0; i < na; i++) {
			int64_t step = iv[4 * i + 2], flags = iv[4 * i + 3], first;

			if (step == 0) { EVALUE(e, "slice(): the step cannot be zero"); return false; }
			if ((flags >> 8) & 0xff || (flags >> 16) & 0xff || x->dims[i] < 0) { out->dims[i] = -1; continue; }
			out->dims[i] = slice_range(x->dims[i], iv[4 * i], iv[4 * i + 1], step, (int)(flags & 3), &first);
		}
		return true;
	}
	case SKOP_PAD:
		if (x->ndim < 0) { EVALUE(e, "pad() needs a known rank"); return false; }
		if (niv != (uint32_t)(2 * x->ndim + 1)) { EVALUE(e, "pad(): %u width pairs for a tensor of %d dimensions", niv / 2, x->ndim); return false; }
		out->dtype = x->dtype;
		out->ndim = x->ndim;
		for (int i = 0; i < x->ndim; i++) out->dims[i] = x->dims[i] < 0 ? -1 : x->dims[i] + iv[2 * i] + iv[2 * i + 1];
		return true;
	case SKOP_FLIP: case SKOP_CONTIGUOUS:
		*out = *x;
		out->weak = 0;
		return true;
	case SKOP_UPDATE_SLICE: {
		const Type *v = &in[1];

		if (x->dtype >= 0 && v->dtype >= 0 && x->dtype != v->dtype) {
			ETYPE(e, "update_slice(): the values are %s but the tensor is %s; cast() the values to %s", dtname(v->dtype), dtname(x->dtype), dtname(x->dtype));
			return false;
		}
		if (x->ndim >= 0 && v->ndim >= 0 && x->ndim != v->ndim) {
			EVALUE(e, "update_slice(): the values have %d dimensions but the tensor has %d", v->ndim, x->ndim);
			return false;
		}
		if (x->ndim >= 0 && niv != (uint32_t)(2 * x->ndim)) { EVALUE(e, "update_slice(): %u start positions for a tensor of %d dimensions", niv / 2, x->ndim); return false; }
		if (x->ndim >= 0 && v->ndim >= 0) {
			for (int i = 0; i < x->ndim; i++) {
				if (x->dims[i] >= 0 && v->dims[i] >= 0) {
					if (v->dims[i] > x->dims[i] || (!iv[2 * i + 1] && iv[2 * i] + v->dims[i] > x->dims[i])) {
						EVALUE(e, "update_slice(): the region does not fit axis %d (length %" PRId64 ")", i, x->dims[i]);
						return false;
					}
				}
			}
		}
		*out = *x;
		out->weak = 0;
		return true;
	}
	SKOP_CASES_UNARY_FLOAT
		if (x->dtype >= 0) {
			int k = kind_of(x->dtype);
			bool real_only = op == SKOP_TANH || op == SKOP_ERF || op == SKOP_SIGMOID;   /* (cos of complex values: widen round 15, sin's gradient) */
			if (op == SKOP_NEG ? k == K_BOOL : (real_only ? k != K_FLOAT : (k != K_FLOAT && k != K_COMPLEX))) {
				ETYPE(e, op == SKOP_NEG ? "%s() is not defined for %s; cast() it to a number first (cast($x, DType::Int8))" : "%s() is not defined for %s; cast() it to a floating point type first (cast($x, DType::Float32))", op_names[op], dtname(x->dtype));
				return false;
			}
		}
		*out = *x;
		out->weak = 0;
		return true;
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM:
	case SKOP_LESS: case SKOP_EQUAL: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD:
	case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR:
	case SKOP_BITWISE_LEFT_SHIFT: case SKOP_BITWISE_RIGHT_SHIFT:
		return infer_binary(op, in, out, e);
	case SKOP_WHERE: {
		Type ab;
		int c;

		if (in[0].dtype >= 0 && in[0].dtype != SK_BOOL) {
			ETYPE(e, "where(): the condition must be bool, got %s; compare it first, e.g. less(0, $c), or cast($c, DType::Bool)", dtname(in[0].dtype));
			return false;
		}
		c = resolve(in + 1, 2, e);
		if (c == -2) return false;
		ab = Type();
		if (broadcast(&in[1], &in[2], &ab, e) == false) return false;
		if (broadcast(&in[0], &ab, out, e) == false) return false;
		out->dtype = c;
		return true;
	}
	case SKOP_CAST:
		if (adt >= 0 && is_quant(adt) && x->dtype != adt && adt != SK_Q8_1) { ETYPE(e, "cast() cannot make a %s tensor (the block-quantised formats are read only, but Q8_1)", dtname(adt)); return false; }
		if (adt == SK_Q8_1 && x->dtype >= 0 && x->dtype != SK_Q8_1) {   /* (quantize_row_q8_1: a float x whose last dimension is whole blocks of 32) */
			if (!is_float(x->dtype)) { ETYPE(e, "cast() to Q8_1 quantises a floating point tensor, not %s", dtname(x->dtype)); return false; }
			if (x->ndim == 0 || (x->ndim > 0 && x->dims[x->ndim - 1] >= 0 && x->dims[x->ndim - 1] % 32)) { ETYPE(e, "cast() to Q8_1 needs a last dimension of whole blocks of 32"); return false; }
		}
		if (x->dtype >= 0 && is_quant(x->dtype) && adt >= 0 && !is_float(adt)) { ETYPE(e, "a %s tensor dequantises to a floating point dtype, not %s", dtname(x->dtype), dtname(adt)); return false; }
		*out = *x;
		out->weak = 0;
		out->dtype = adt;
		return true;
	case SKOP_REAL: case SKOP_IMAG:   /* (widen round 15) a complex x's parts, in its component dtype; real() of a real x is x */
		*out = *x;
		out->weak = 0;
		if (x->dtype >= 0) {
			int k = kind_of(x->dtype);
			if (k == K_COMPLEX) out->dtype = fcomp(x->dtype);
			else if (op == SKOP_IMAG || k != K_FLOAT) { ETYPE(e, "%s() takes a complex tensor%s, not %s", op_names[op], op == SKOP_REAL ? " (or a floating point one: itself)" : "", dtname(x->dtype)); return false; }
		}
		return true;
	case SKOP_COMPLEX: {   /* (widen round 15) re + i im: real floating point operands, broadcast; the complex type of their promotion */
		int c;
		for (uint32_t i = 0; i < 2; i++) if (in[i].dtype >= 0 && !(kind_of(in[i].dtype) == K_FLOAT && !is_quant(in[i].dtype))) {
			ETYPE(e, "complex() makes a complex tensor of two real floating point ones, not of %s; cast() it to Float32 or Float64 first", dtname(in[i].dtype));
			return false;
		}
		c = resolve(in, 2, e);
		if (c == -2) return false;
		if (!broadcast(&in[0], &in[1], out, e)) return false;
		out->weak = 0;
		out->dtype = c >= 0 ? complex_of(c, e) : -1;
		return out->dtype != -2;
	}
	case SKOP_BITCAST:   /* (the bytes of x as adt: one size, no Bool, no complex, no packed or block-quantised dtype) */
		if (adt < 0) { ETYPE(e, "bitcast() needs a dtype"); return false; }
		if (x->dtype >= 0) {
			auto ok = [](int d) { return !is_quant(d) && kind_of(d) != K_BOOL && kind_of(d) != K_COMPLEX && sk_dtype_bytes((sk_dtype)d, 8) == 8 * sk_dtype_bytes((sk_dtype)d, 1); };
			if (!ok(x->dtype) || !ok(adt)) { ETYPE(e, "bitcast() reads the bytes of a whole-byte integer or floating point dtype, not %s to %s", dtname(x->dtype), dtname(adt)); return false; }
			if (sk_dtype_bytes((sk_dtype)x->dtype, 1) != sk_dtype_bytes((sk_dtype)adt, 1)) { ETYPE(e, "bitcast() between dtypes of different sizes: %s and %s", dtname(x->dtype), dtname(adt)); return false; }
		}
		*out = *x;
		out->weak = 0;
		out->dtype = adt;
		return true;
	case SKOP_SUM: case SKOP_PROD: case SKOP_MAX: {
		bool mask[MAX_NDIM];

		if (x->dtype >= 0) {
			int k = kind_of(x->dtype);
			if (op == SKOP_MAX && k == K_COMPLEX) { ETYPE(e, "max() is not defined for complex tensors: they have no order; use the magnitude, sqrt(re*re + im*im), first"); return false; }
			out->dtype = op == SKOP_MAX ? x->dtype : k == K_BOOL || k == K_INT ? SK_INT64 : k == K_UINT ? SK_UINT64 : x->dtype;
		}
		if (x->ndim < 0) {
			out->ndim = iv[1] && !iv[0] ? 0 : -1;
			return true;
		}
		if (reduce_axes(iv, niv, x->ndim, mask, e) == false) return false;
		out->ndim = 0;
		for (int i = 0; i < x->ndim; i++) {
			if (mask[i] && op == SKOP_MAX && x->dims[i] == 0) {
				int64_t tot = 1;
				for (int j = 0; j < x->ndim; j++) if (!mask[j]) tot = x->dims[j] < 0 ? -1 : tot < 0 ? -1 : tot * x->dims[j];
				if (tot > 0) { EVALUE(e, "max(): zero-size tensor to a reduction that has no identity"); return false; }
			}
			if (!mask[i]) out->dims[out->ndim++] = x->dims[i];
			else if (iv[0]) out->dims[out->ndim++] = 1;
		}
		return true;
	}
	case SKOP_MATMUL: {
		const Type *a = &in[0], *b = &in[1];
		int c = resolve(in, 2, e);
		Type ba, bb, bo;
		int na, nb;
		int64_t ak, bk;

		if (c == -2) return false;
		if (c >= 0 && kind_of(c) == K_BOOL) { ETYPE(e, "matmul() is not defined for bool tensors; cast() them to a number first (cast($x, DType::Float32))"); return false; }
		out->dtype = c;
		/* (compiler 4) iv[1]: the dtype the product accumulates and writes in, when it is not the operands' (StableHLO dot_general's
		 * preferred_element_type). Internal: only libskein's compute-dtypes pass writes it, for the backend that declared the product
		 * (BFloat16 copies of Float32 operands, a Float32 result); a float at least as wide as the operands' */
		if (niv >= 2) {
			auto rank = [](int d) { return d == SK_FLOAT16 || d == SK_BFLOAT16 ? 1 : d == SK_FLOAT32 ? 2 : d == SK_FLOAT64 ? 3 : 0; };
			const int r = (int)iv[1];
			if (c < 0 || !rank(c) || !rank(r) || rank(r) < rank(c)) { ETYPE(e, "matmul(): a result dtype of %s for %s operands (a float at least as wide as the operands)", r >= 0 && r < SK_DTYPE_COUNT ? dtname(r) : "?", c >= 0 ? dtname(c) : "unknown"); return false; }
			out->dtype = r;
		}
		if ((a->ndim == 0) || (b->ndim == 0)) { EVALUE(e, "matmul() does not accept 0-d operands"); return false; }
		if (a->ndim < 0 || b->ndim < 0) return true;
		na = a->ndim; nb = b->ndim;
		ak = a->dims[na - 1];
		bk = b->dims[nb >= 2 ? nb - 2 : 0];
		if (ak >= 0 && bk >= 0 && ak != bk) {
			shape_fmt(sa, sizeof sa, a->dims, a->ndim);
			shape_fmt(sb, sizeof sb, b->dims, b->ndim);
			EVALUE(e, "matmul(): shapes %s and %s do not match (%" PRId64 " vs %" PRId64 ")", sa, sb, ak, bk);
			return false;
		}
		ba = Type(); bb = Type(); bo = Type();
		ba.ndim = na > 2 ? na - 2 : 0; bb.ndim = nb > 2 ? nb - 2 : 0;
		for (int i = 0; i < ba.ndim; i++) ba.dims[i] = a->dims[i];
		for (int i = 0; i < bb.ndim; i++) bb.dims[i] = b->dims[i];
		if (broadcast(&ba, &bb, &bo, e) == false) return false;
		out->ndim = bo.ndim;
		for (int i = 0; i < bo.ndim; i++) out->dims[i] = bo.dims[i];
		if (na >= 2) out->dims[out->ndim++] = a->dims[na - 2];
		if (nb >= 2) out->dims[out->ndim++] = b->dims[nb - 1];
		return true;
	}
	case SKOP_TAKE: {
		const Type *idx = &in[1];
		int64_t ax = iv[0];

		if (idx->dtype >= 0 && kind_of(idx->dtype) != K_INT && kind_of(idx->dtype) != K_UINT) {
			ETYPE(e, "take(): the indices must be integers, got %s; cast() them to Int64 (cast($i, DType::Int64))", dtname(idx->dtype));
			return false;
		}
		out->dtype = x->dtype;
		if (x->ndim == 0) { EVALUE(e, "take() does not accept a 0-d tensor"); return false; }
		if (x->ndim < 0 || idx->ndim < 0) return true;
		if (ax < -x->ndim || ax >= x->ndim) { EVALUE(e, "take(): axis %" PRId64 " is out of bounds for a tensor of %d dimensions", ax, x->ndim); return false; }
		if (ax < 0) ax += x->ndim;
		if (x->ndim - 1 + idx->ndim > MAX_NDIM) { EVALUE(e, "take(): the result would have more than %d dimensions", MAX_NDIM); return false; }
		out->ndim = 0;
		for (int i = 0; i < ax; i++) out->dims[out->ndim++] = x->dims[i];
		for (int i = 0; i < idx->ndim; i++) out->dims[out->ndim++] = idx->dims[i];
		for (int i = (int)ax + 1; i < x->ndim; i++) out->dims[out->ndim++] = x->dims[i];
		return true;
	}
	case SKOP_SHAPE_OF:
		if (x->ndim < 0) { EVALUE(e, "shape_of() needs a known rank"); return false; }
		out->dtype = SK_INT64;
		out->ndim = 1;
		out->dims[0] = x->ndim;
		return true;
	case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: {
		const char *fn = op == SKOP_SCATTER_ADD ? "scatter_add" : op == SKOP_SCATTER_MAX ? "scatter_max" : "scatter_min";
		const Type *idx = &in[1], *upd = &in[2];
		int64_t ax = iv[0];
		Type tk;
		int c;

		if (idx->dtype >= 0 && kind_of(idx->dtype) != K_INT && kind_of(idx->dtype) != K_UINT) {
			ETYPE(e, "%s(): the indices must be integers, got %s; cast() them to Int64 (cast($i, DType::Int64))", fn, dtname(idx->dtype));
			return false;
		}
		if (x->dtype >= 0 && kind_of(x->dtype) == K_BOOL) { ETYPE(e, "%s() is not defined for bool tensors; cast() them to a number first (cast($x, DType::Int32))", fn); return false; }
		if (op != SKOP_SCATTER_ADD && x->dtype >= 0 && kind_of(x->dtype) == K_COMPLEX) { ETYPE(e, "%s() is not defined for complex tensors (they have no order)", fn); return false; }
		c = x->dtype >= 0 && !upd->weak && upd->dtype >= 0 ? promote(x->dtype, upd->dtype, e) : -1;
		if (c == -2) return false;
		if (c >= 0 && c != x->dtype) {
			ETYPE(e, "%s(): the updates are %s but the tensor is %s; cast() the updates to %s (cast($u, DType::%s))", fn, dtname(upd->dtype), dtname(x->dtype), dtname(x->dtype), dtname(x->dtype));
			return false;
		}
		if (x->ndim == 0) { EVALUE(e, "%s() does not accept a 0-d tensor", fn); return false; }
		*out = *x;
		out->weak = 0;
		if (x->ndim < 0 || idx->ndim < 0 || upd->ndim < 0) return true;
		if (ax < -x->ndim || ax >= x->ndim) { EVALUE(e, "%s(): axis %" PRId64 " is out of bounds for a tensor of %d dimensions", fn, ax, x->ndim); return false; }
		if (ax < 0) ax += x->ndim;
		{
			int64_t tiv[1] = { ax };
			Type tin[2];

			tin[0] = *x; tin[1] = *idx;
			if (idx->dtype < 0) tin[1].dtype = SK_INT64;
			if (infer(SKOP_TAKE, tiv, 1, -1, tin, 2, &tk, e) == false) return false;
		}
		if (tk.ndim != upd->ndim) goto bad_updates;
		for (int i = 0; i < tk.ndim; i++) if (tk.dims[i] >= 0 && upd->dims[i] >= 0 && tk.dims[i] != upd->dims[i]) goto bad_updates;
		return true;
	bad_updates:
		shape_fmt(sa, sizeof sa, upd->dims, upd->ndim);
		shape_fmt(sb, sizeof sb, tk.dims, tk.ndim);
		EVALUE(e, "%s(): the updates have shape %s but take(x, indices, axis) has shape %s", fn, sa, sb);
		return false;
	}
	case SKOP_DIM:
		out->dtype = SK_INT64;
		out->ndim = 0;
		return true;
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: {
		int64_t k = iv[0], ax = iv[1];

		if (x->dtype >= 0 && kind_of(x->dtype) != K_INT && kind_of(x->dtype) != K_UINT && kind_of(x->dtype) != K_FLOAT) {
			ETYPE(e, "topk() is defined for integer and real floating point tensors, not for %s", dtname(x->dtype));
			return false;
		}
		if (x->ndim == 0) { EVALUE(e, "topk() does not accept a 0-d tensor"); return false; }
		if (k < 0) { EVALUE(e, "topk(): k must not be negative, got %" PRId64, k); return false; }
		*out = *x;
		out->weak = 0;
		if (op == SKOP_TOPK_INDICES) out->dtype = SK_INT64;
		if (x->ndim < 0) return true;
		if (ax < -x->ndim || ax >= x->ndim) { EVALUE(e, "topk(): axis %" PRId64 " is out of bounds for a tensor of %d dimensions", ax, x->ndim); return false; }
		if (ax < 0) ax += x->ndim;
		if (x->dims[ax] >= 0 && k > x->dims[ax]) { EVALUE(e, "topk(): k = %" PRId64 " is larger than the size %" PRId64 " of axis %" PRId64, k, x->dims[ax], ax); return false; }
		out->dims[ax] = k;
		return true;
	}
	case SKOP_CONCAT: {
		int64_t axis = iv[0], total = 0;
		bool known = true;
		int c = resolve(in, (int)n, e);

		if (c == -2) return false;
		*out = in[0];
		out->weak = 0;
		out->dtype = c;
		for (uint32_t i = 0; i < n; i++) {
			if (in[i].ndim == 0) { EVALUE(e, "concat(): a 0-d tensor cannot be concatenated; reshape() it first"); return false; }
			if (in[i].ndim >= 0 && out->ndim < 0) { *out = in[i]; out->dtype = c; out->weak = 0; for (int d = 0; d < out->ndim; d++) out->dims[d] = d == axis ? -1 : in[i].dims[d]; }
		}
		for (uint32_t i = 0; i < n; i++) {
			if (in[i].ndim < 0) { known = false; continue; }
			if (out->ndim >= 0 && in[i].ndim != out->ndim) {
				EVALUE(e, "concat(): all tensors must have the same number of dimensions, got %d and %d", out->ndim, in[i].ndim);
				return false;
			}
			if (axis >= in[i].ndim) { EVALUE(e, "concat(): axis %" PRId64 " is out of bounds for a tensor of %d dimensions", axis, in[i].ndim); return false; }
			for (int d = 0; d < in[i].ndim; d++) {
				if (d == axis) { if (in[i].dims[d] < 0 || total < 0) total = -1; else total += in[i].dims[d]; continue; }
				if (in[i].dims[d] >= 0 && out->dims[d] >= 0 && in[i].dims[d] != out->dims[d]) {
					EVALUE(e, "concat(): the dimensions other than axis %" PRId64 " must agree, but dimension %d is %" PRId64 " and %" PRId64, axis, d, out->dims[d], in[i].dims[d]);
					return false;
				}
				if (out->dims[d] < 0) out->dims[d] = in[i].dims[d];
			}
		}
		if (out->ndim >= 0) out->dims[axis] = known && total >= 0 ? total : -1;
		return true;
	}
	}
	EVALUE(e, "Cannot infer the type of operation %d", op);
	return false;
}

} // namespace sk
