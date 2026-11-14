/* The translation of a libskein program (or a part of it) to an ONNX model, written with the protobuf writer of pb.h.
 *
 * The semantics are those of the reference backend: where an ONNX operator differs (integer division by zero, floor_divide and remainder of
 * negative numbers, NaN in maximum, narrow integers that wrap), the model is built from several operators. Integer arithmetic runs in Int64 and
 * is cast back (which wraps, like the reference backend), floats in Float32 (Float64 stays) and are cast back. Dtypes that ONNX Runtime has no
 * kernels for (Float8, packed formats, complex) and a few operations (shifts, integer pow, UInt64 arithmetic) are not translated:
 * ow_step_supported() says so and the graph layer falls back to the reference backend. */
#define OW_EXT_MIN (1u << 20)
#include "onnxw.h"
#include <math.h>
#include <inttypes.h>
#include <stdarg.h>

enum { OT_FLOAT = 1, OT_UINT8 = 2, OT_INT8 = 3, OT_UINT16 = 4, OT_INT16 = 5, OT_INT32 = 6, OT_INT64 = 7, OT_BOOL = 9, OT_FLOAT16 = 10, OT_DOUBLE = 11,
	OT_UINT32 = 12, OT_UINT64 = 13, OT_BFLOAT16 = 16 };

int ow_onnx_type(int dt)
{
	switch (dt) {
	case SK_BOOL: return OT_BOOL;
	case SK_INT8: return OT_INT8; case SK_INT16: return OT_INT16; case SK_INT32: return OT_INT32; case SK_INT64: return OT_INT64;
	case SK_UINT8: return OT_UINT8; case SK_UINT16: return OT_UINT16; case SK_UINT32: return OT_UINT32; case SK_UINT64: return OT_UINT64;
	case SK_FLOAT16: return OT_FLOAT16; case SK_FLOAT32: return OT_FLOAT; case SK_FLOAT64: return OT_DOUBLE; case SK_BFLOAT16: return OT_BFLOAT16;
	}
	return 0;
}

int ow_dtype_from_onnx(int t)
{
	for (int dt = 0; dt < SK_DTYPE_COUNT; dt++) if (ow_onnx_type(dt) == t) return dt;
	return -1;
}

static bool is_float(int dt) { return dt == SK_FLOAT16 || dt == SK_FLOAT32 || dt == SK_FLOAT64 || dt == SK_BFLOAT16; }
static bool is_int(int dt) { return ow_onnx_type(dt) && !is_float(dt) && dt != SK_BOOL; }

/* the dtype that arithmetic on `dt` runs in; -1 where it is not translated */
static _Thread_local bool g_half_native;   /* set by ow_translate for the duration of a translation */
static _Thread_local bool g_cuda_kernels;  /* the same: the plugin's CUDA-only operators can be used */
static _Thread_local bool g_portable;      /* the same: no operators of the plugin's skein domain */

static int wk(int dt)
{
	if (dt == SK_FLOAT16 && g_half_native) return SK_FLOAT16;
	if (dt == SK_FLOAT64) return SK_FLOAT64;
	if (is_float(dt)) return SK_FLOAT32;
	if (dt == SK_UINT64) return -1;
	return ow_onnx_type(dt) ? SK_INT64 : -1;
}

static bool is_packed4(int dt) { return dt == SK_UINT4 || dt == SK_INT4; }

/* the dtype a data movement operator is run in, for those whose kernels lack some types */
static int kw(int dt)
{
	switch (dt) {
	case SK_FLOAT16: case SK_BFLOAT16: return SK_FLOAT32;
	case SK_INT16: case SK_UINT16: case SK_UINT64: return SK_INT64;
	case SK_BOOL: return SK_UINT8;
	}
	return dt;
}

/* ---- the translation context ---------------------------------------------------------------------------------- */

typedef struct { const char *name; int dt; } V;

typedef struct {
	const sk_program *p;
	pb nodes, inits;
	uint32_t uniq;
	char **arena; uint32_t narena, cap;
	V *val;
	char **checks; const char **check_msg; uint32_t nchecks;   /* bool scalar results that must be true: errors the model cannot raise itself */
	char *err; size_t errlen;
	bool failed;
	char ***extout; uint32_t *extn;       /* per slot of an ONNX node: the names of its results */
	const bool *defined;                  /* per slot: a step of this translation (else an input or initializer of the model) */
	const char *vi_name[256]; int32_t vi_step[256]; uint32_t nvi;     /* results of passed-through nodes, with their types, as value_info (an importer needs them for operators it cannot type) */
	const char *domain[8]; int64_t domain_version[8]; uint32_t ndomains;   /* the operator sets that the passed-through nodes need */
	const int32_t *grp;                   /* per slot: its fusion (-1: none) */
	bool *done;                           /* per slot: translated */
	struct { int32_t src; int64_t k, axis, largest; const char *values, *indices; } topk[16]; uint32_t ntopk;   /* TopK nodes made: topk_values and topk_indices share one */
	int64_t (*bdecl)[3];                  /* per slot: the 4-bit weights of matmul_nbits declared as MatMulNBits's [N, K/block, block/2] ({0}: as they are) */
} T;

static void fail(T *c, const char *fmt, ...)
{
	va_list ap;

	if (c->failed) return;
	c->failed = true;
	va_start(ap, fmt);
	vsnprintf(c->err, c->errlen, fmt, ap);
	va_end(ap);
}

static char *own(T *c, const char *str)
{
	char *s = estrdup(str);

	if (c->narena == c->cap) { c->cap = c->cap ? c->cap * 2 : 64; c->arena = erealloc(c->arena, c->cap * sizeof(char *)); }
	c->arena[c->narena++] = s;
	return s;
}

static char *nm(T *c, const char *prefix)
{
	char buf[32];

	snprintf(buf, sizeof buf, "_%s%u", prefix, c->uniq++);
	return own(c, buf);
}

typedef struct { const char *name; int kind; int64_t i; float f; const int64_t *ints; uint32_t n; const char *s; int tdt; const uint8_t *traw; size_t tlen; } A;
#define AI(nm_, v) ((A){ .name = nm_, .kind = 1, .i = (v) })
#define AF(nm_, v) ((A){ .name = nm_, .kind = 2, .f = (v) })
#define AS(nm_, v) ((A){ .name = nm_, .kind = 3, .s = (v) })
#define AINTS(nm_, v, cnt) ((A){ .name = nm_, .kind = 4, .ints = (v), .n = (cnt) })

static void encode_attr(pb *out, const A *a)
{
	pb at;

	pb_init(&at);
	pb_str(&at, 1, a->name);
	switch (a->kind) {
	case 1: pb_int(&at, 3, a->i); pb_int(&at, 20, 2); break;
	case 2: pb_float(&at, 2, a->f); pb_int(&at, 20, 1); break;
	case 3: pb_str(&at, 4, a->s); pb_int(&at, 20, 3); break;
	case 4: for (uint32_t i = 0; i < a->n; i++) pb_int(&at, 8, a->ints[i]); pb_int(&at, 20, 7); break;
	case 6: pb_bytes(&at, 6, a->traw, a->tlen); pb_int(&at, 20, 5); break;   /* a GraphProto (If's branches, Loop's body) */
	case 5: {
		pb t;

		pb_init(&t);
		pb_int(&t, 1, 1);
		pb_int(&t, 2, a->tdt);
		pb_bytes(&t, 9, a->traw, a->tlen);
		pb_msg(&at, 5, &t);
		pb_free(&t);
		pb_int(&at, 20, 4);
		break;
	}
	}
	pb_msg(out, 5, &at);
	pb_free(&at);
}

/* one node; returns the name of its (single) output */
static const char *node(T *c, const char *op, uint32_t nin, const char *const *in, const A *attrs, uint32_t na)
{
	pb n;
	const char *out = nm(c, "n");

	pb_init(&n);
	for (uint32_t i = 0; i < nin; i++) pb_str(&n, 1, in[i] ? in[i] : "");
	pb_str(&n, 2, out);
	pb_str(&n, 3, out);
	pb_str(&n, 4, op);
	for (uint32_t i = 0; i < na; i++) encode_attr(&n, &attrs[i]);
	pb_msg(&c->nodes, 1, &n);
	pb_free(&n);
	return out;
}

/* a node with two results (TopK): their names are returned in out[0], out[1] */
static void node_2out(T *c, const char *op, uint32_t nin, const char *const *in, const A *attrs, uint32_t na, const char **o0, const char **o1)
{
	pb n;

	*o0 = nm(c, "n");
	*o1 = nm(c, "n");
	pb_init(&n);
	for (uint32_t i = 0; i < nin; i++) pb_str(&n, 1, in[i]);
	pb_str(&n, 2, *o0);
	pb_str(&n, 2, *o1);
	pb_str(&n, 3, *o0);
	pb_str(&n, 4, op);
	for (uint32_t i = 0; i < na; i++) encode_attr(&n, &attrs[i]);
	pb_msg(&c->nodes, 1, &n);
	pb_free(&n);
}

/* a node of another operator domain (com.microsoft ...) */
static const char *node_domain(T *c, const char *op, const char *domain, uint32_t nin, const char *const *in, const A *attrs, uint32_t na)
{
	pb n;
	const char *out = nm(c, "n");

	pb_init(&n);
	for (uint32_t i = 0; i < nin; i++) pb_str(&n, 1, in[i] ? in[i] : "");
	pb_str(&n, 2, out);
	pb_str(&n, 3, out);
	pb_str(&n, 4, op);
	for (uint32_t i = 0; i < na; i++) encode_attr(&n, &attrs[i]);
	pb_str(&n, 7, domain);
	pb_msg(&c->nodes, 1, &n);
	pb_free(&n);
	return out;
}

static const char *n1(T *c, const char *op, const char *a) { return node(c, op, 1, &a, NULL, 0); }
static const char *n2(T *c, const char *op, const char *a, const char *b) { const char *in[2] = { a, b }; return node(c, op, 2, in, NULL, 0); }
static const char *n3(T *c, const char *op, const char *a, const char *b, const char *d) { const char *in[3] = { a, b, d }; return node(c, op, 3, in, NULL, 0); }
static const char *n1a(T *c, const char *op, const char *a, A at) { return node(c, op, 1, &a, &at, 1); }
static const char *n2a(T *c, const char *op, const char *a, const char *b, A at) { const char *in[2] = { a, b }; return node(c, op, 2, in, &at, 1); }

/* ---- constants (initializers) ----------------------------------------------------------------------------------- */

static const char *tensor_init(T *c, int dt, const int64_t *dims, uint32_t nd, const void *raw, size_t len)
{
	pb t;
	const char *name = nm(c, "k");

	pb_init(&t);
	for (uint32_t i = 0; i < nd; i++) pb_int(&t, 1, dims[i]);
	pb_int(&t, 2, ow_onnx_type(dt));
	pb_str(&t, 8, name);
	pb_bytes(&t, 9, raw, len);
	pb_msg(&c->inits, 5, &t);
	pb_free(&t);
	return name;
}

/* the little-endian bytes of one value of dtype dt */
static size_t scalar_bytes(int dt, int64_t i, double f, uint8_t *buf)
{
	if (is_float(dt)) ow_convert(SK_FLOAT64, &f, dt, buf);
	else ow_convert(SK_INT64, &i, dt, buf);
	return ow_dt_size(dt);
}

static const char *k_scalar(T *c, int dt, int64_t i, double f)
{
	uint8_t buf[16];
	size_t n = scalar_bytes(dt, i, f, buf);

	return tensor_init(c, dt, NULL, 0, buf, n);
}

static const char *k_i64s(T *c, const int64_t *v, uint32_t n)
{
	int64_t d[1] = { n };

	return tensor_init(c, SK_INT64, d, 1, v, n * sizeof(int64_t));
}

static const char *k_i64(T *c, int64_t v) { return k_i64s(c, &v, 1); }

/* ---- values -------------------------------------------------------------------------------------------------------- */

static V cv(T *c, V v, int to)
{
	V r;

	if (v.dt == to) return v;
	r.name = n1a(c, "Cast", v.name, AI("to", ow_onnx_type(to)));
	r.dt = to;
	return r;
}

static V mk(const char *name, int dt) { V v = { name, dt }; return v; }

/* an operand of an operation whose dtype is cdt, as the work type of cdt: through cdt itself first where that rounds (Float16 overflows to inf) */
static V to_work(T *c, V v, int cdt)
{
	if ((cdt == SK_FLOAT16 || cdt == SK_BFLOAT16) && v.dt != cdt) v = cv(c, v, cdt);
	return cv(c, v, wk(cdt));
}

static const char *shape_of(T *c, const char *x) { return n1(c, "Shape", x); }

/* a dimension operand (a 0-d integer tensor) as a 1-element Int64 vector */
static const char *dim_vec(T *c, V v)
{
	V i = cv(c, v, SK_INT64);

	return n2(c, "Reshape", i.name, k_i64(c, 1));
}

static const char *concat(T *c, const char *const *parts, uint32_t n)
{
	if (n == 1) return parts[0];
	return node(c, "Concat", n, parts, &AI("axis", 0), 1);
}

/* the int64 vector of a shape attribute: >= 0 and -1 literal, -2..-9 copy dimension (-v - 2) of x, <= -SK_DYN the operand -v - SK_DYN */
static const char *dims_tensor(T *c, const sk_step *s, uint32_t first, uint32_t n, const char *x)
{
	bool simple = true;
	const char *parts[SK_MAX_NDIM];

	for (uint32_t k = 0; k < n; k++) if (s->iv[first + k] < -1) simple = false;
	if (simple) return k_i64s(c, s->iv + first, n);
	for (uint32_t k = 0; k < n; k++) {
		int64_t v = s->iv[first + k];

		if (v >= -1) parts[k] = k_i64(c, v);
		else if (v > -SK_DYN) parts[k] = n2a(c, "Gather", shape_of(c, x), k_i64(c, -v - 2), AI("axis", 0));
		else parts[k] = dim_vec(c, c->val[s->operands[-v - SK_DYN]]);
	}
	return concat(c, parts, n);
}

/* ---- the operations ------------------------------------------------------------------------------------------------- */

#define OPV(j) (c->val[s->operands[j]])

static V tr_arith(T *c, const char *op, V a, V b, int out)
{
	int w = wk(out);
	V x = to_work(c, a, out), y = to_work(c, b, out);

	return cv(c, mk(n2(c, op, x.name, y.name), w), out);
}

static V tr_fdr(T *c, int op, V a, V b, int out)
{
	int w = wk(out);
	V x = to_work(c, a, out), y = to_work(c, b, out), r;
	const char *zero = k_scalar(c, w, 0, 0), *one = k_scalar(c, w, 1, 1);

	if (is_float(w)) {
		const char *m = node(c, "Mod", 2, (const char *[]){ x.name, y.name }, &AI("fmod", 1), 1);
		const char *adj = n2(c, "And", n1(c, "Not", n2(c, "Equal", m, zero)), n2(c, "Xor", n2(c, "Less", y.name, zero), n2(c, "Less", m, zero)));
		const char *modv = n3(c, "Where", adj, n2(c, "Add", m, y.name), m);

		if (op == SKOP_REMAINDER) {
			/* a zero result takes the sign of the divisor. ONNX Runtime's Where does not keep a negative zero, so the sign is put on by a product: +0 first, times 1 or -1 */
			const char *r2p = n3(c, "Where", n2(c, "Equal", modv, zero), zero, modv);   /* every zero becomes +0 (an Add of 0 would be removed by the optimizer) */
			const char *sgn = n3(c, "Where", n2(c, "Less", y.name, zero), k_scalar(c, w, 0, -1.0), one);
			const char *f = n3(c, "Where", n2(c, "Equal", r2p, zero), sgn, one);

			return cv(c, mk(n2(c, "Mul", r2p, f), w), out);
		}
		{
			const char *div = n2(c, "Div", n2(c, "Sub", x.name, m), y.name);
			const char *dadj = n3(c, "Where", adj, n2(c, "Sub", div, one), div);
			const char *fl = n1(c, "Floor", dadj);
			const char *half = k_scalar(c, w, 0, 0.5);
			const char *fl2 = n3(c, "Where", n2(c, "Greater", n2(c, "Sub", dadj, fl), half), n2(c, "Add", fl, one), fl);
			const char *q = n2(c, "Div", x.name, y.name);
			const char *res = n3(c, "Where", n2(c, "Equal", y.name, zero), q, fl2);
			/* a zero result has the sign of the quotient (-0 included: 1 / q is -inf for it): the sign is put on by a product, Where does not keep a negative zero in ONNX Runtime */
			const char *sgnq = n3(c, "Where", n2(c, "Less", n1(c, "Reciprocal", q), zero), k_scalar(c, w, 0, -1.0), one);
			const char *res0 = n3(c, "Where", n2(c, "Equal", res, zero), zero, res);
			const char *signed_res = n2(c, "Mul", res0, n3(c, "Where", n2(c, "Equal", res0, zero), sgnq, one));

			return cv(c, mk(signed_res, w), out);
		}
	} else {
		const char *minus1 = k_scalar(c, w, -1, 0);
		const char *bz = n2(c, "Equal", y.name, zero), *bm = n2(c, "Equal", y.name, minus1);
		const char *guard = n2(c, "Or", bz, bm);
		const char *bs = n3(c, "Where", guard, one, y.name);

		if (op == SKOP_REMAINDER) {
			const char *rr = node(c, "Mod", 2, (const char *[]){ x.name, bs }, &AI("fmod", 0), 1);

			r = mk(n3(c, "Where", guard, zero, rr), w);
		} else {
			const char *q = n2(c, "Div", x.name, bs);
			const char *rem = n2(c, "Sub", x.name, n2(c, "Mul", q, bs));
			const char *adj = n2(c, "And", n1(c, "Not", n2(c, "Equal", rem, zero)), n2(c, "Xor", n2(c, "Less", rem, zero), n2(c, "Less", bs, zero)));
			const char *q2 = n2(c, "Sub", q, cv(c, mk(adj, SK_BOOL), w).name);

			r = mk(n3(c, "Where", bz, zero, n3(c, "Where", bm, n1(c, "Neg", x.name), q2)), w);
		}
		return cv(c, r, out);
	}
	return mk(NULL, out);
}

static void add_check(T *c, const char *flag, const char *msg)
{
	c->checks = erealloc(c->checks, (c->nchecks + 1) * sizeof(char *));
	c->check_msg = erealloc(c->check_msg, (c->nchecks + 1) * sizeof(char *));
	c->check_msg[c->nchecks] = msg;
	c->checks[c->nchecks++] = (char *)flag;
}

static bool tr_reduce(T *c, int slot, const sk_step *s)
{
	V x = OPV(0);
	bool keep = s->iv[0], all = s->iv[1];
	uint32_t naxes = s->niv - 2;
	int out = s->dtype;
	const char *axes = NULL;
	int w;
	V xv, r;
	const char *op = s->op == SKOP_SUM ? "ReduceSum" : s->op == SKOP_PROD ? "ReduceProd" : "ReduceMax";
	const char *in[2];
	A attrs[2];

	if (x.dt == SK_BOOL) w = s->op == SKOP_MAX ? SK_INT32 : SK_INT64;
	else if (s->op == SKOP_MAX && is_int(x.dt)) w = SK_FLOAT64;   /* ReduceMax of Int64 is wrong for some large values; a double holds any integer of 32 bits or fewer */
	else w = wk(x.dt);
	xv = cv(c, x, w);
	if (!all && naxes == 0) {   /* no axes: nothing is reduced */
		c->val[slot] = cv(c, mk(n1(c, "Identity", xv.name), w), out);
		return true;
	}
	if (!all) axes = k_i64s(c, s->iv + 2, naxes);
	in[0] = xv.name;
	in[1] = axes;
	attrs[0] = AI("keepdims", keep ? 1 : 0);
	attrs[1] = AI("noop_with_empty_axes", 0);
	if (s->op == SKOP_SUM && x.dt == SK_INT64 && !g_half_native) {
		/* (not on a GPU plan: the bit operations of this have no CUDA kernel, and a CUDA graph needs every node there; sums beyond 2^53 are inexact there)
		 * ONNX Runtime sums Int64 through a double: exact only up to 2^53. The halves of 32 bits are summed apart (exact for 2^21 elements) and joined with wrap-around. */
		const char *lo = n2(c, "BitwiseAnd", xv.name, k_scalar(c, SK_INT64, 0xFFFFFFFFLL, 0));
		const char *hi = n2(c, "Div", n2(c, "Sub", xv.name, lo), k_scalar(c, SK_INT64, 1LL << 32, 0));
		const char *rl, *rh;

		in[0] = lo; rl = node(c, op, axes ? 2 : 1, in, attrs, 2);
		in[0] = hi; rh = node(c, op, axes ? 2 : 1, in, attrs, 2);
		r = mk(n2(c, "Add", n2(c, "Mul", rh, k_scalar(c, SK_INT64, 1LL << 32, 0)), rl), w);
	} else r = mk(node(c, op, axes ? 2 : 1, in, attrs, 2), w);
	if (s->op == SKOP_MAX) {
		/* a reduced dimension that is known to be non-empty needs no run-time check (and a CUDA graph cannot have the extra output) */
		const sk_step *xs = &c->p->steps[s->operands[0]];
		bool known = xs->ndim >= 0;

		for (int d = 0; known && d < xs->ndim; d++) {
			bool reduced = all;

			for (uint32_t q = 0; !reduced && q < naxes; q++) if (s->iv[2 + q] == d || s->iv[2 + q] + xs->ndim == d) reduced = true;
			if (reduced && xs->dims[d] <= 0) known = false;
		}
		if (known) goto nocheck;
	}
	if (s->op == SKOP_MAX) {   /* max of nothing is an error: a reduced dimension must not be empty */
		const char *shp = n1(c, "Shape", x.name);
		const char *dims = all ? shp : node(c, "Gather", 2, (const char *[]){ shp, axes }, &AI("axis", 0), 1);
		const char *pos = n1a(c, "Cast", n2(c, "Greater", dims, k_scalar(c, SK_INT64, 0, 0)), AI("to", OT_INT32));

		add_check(c, n1a(c, "Cast", n1a(c, "ReduceMin", pos, AI("keepdims", 0)), AI("to", OT_BOOL)), "max(): cannot reduce over an empty dimension");
	}
nocheck:
	if (s->op == SKOP_MAX && is_float(w)) {   /* a NaN anywhere in the reduced group gives NaN */
		V nanf = cv(c, mk(n1(c, "IsNaN", xv.name), SK_BOOL), w);
		const char *nin[2] = { nanf.name, axes };
		const char *anynan = node(c, "ReduceMax", axes ? 2 : 1, nin, attrs, 2);
		const char *isnan = n1a(c, "Cast", anynan, AI("to", OT_BOOL));
		const char *nanv = k_scalar(c, w, 0, NAN);

		r = mk(n3(c, "Where", isnan, nanv, r.name), w);
	}
	if (s->op == SKOP_MAX && x.dt == SK_BOOL) r = cv(c, r, SK_BOOL);
	c->val[slot] = cv(c, r, out);
	return true;
}

/* the dtype an operand of a data movement operator with limited kernels is run in */
static bool tr_step_inner(T *c, int slot, const sk_step *s);

/* Data movement on BFloat16: ONNX Runtime lacks some kernels (Expand, ...): run them in Float32 and cast back (exact) */
static bool tr_step(T *c, int slot, const sk_step *s)
{
	if (s->op != SKOP_EXTERNAL && s->op != SKOP_MATMUL_NBITS) {
		for (uint32_t j = 0; j < s->noperands; j++) {
			if (is_packed4(c->p->steps[s->operands[j]].dtype)) { fail(c, "a 4-bit tensor can only be an operand of matmul_nbits on this backend (cast it on the reference backend)"); return false; }
		}
	}
	bool movement = false;
	V saved = { NULL, 0 };
	int32_t sl0 = s->noperands ? s->operands[0] : -1;
	bool ok;

	switch (s->op) {
	case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_FLIP: case SKOP_CONTIGUOUS:
	case SKOP_TAKE: movement = true; break;
	}
	if (movement && sl0 >= 0 && c->val[sl0].dt == SK_BFLOAT16) {
		saved = c->val[sl0];
		c->val[sl0] = cv(c, saved, SK_FLOAT32);
		ok = tr_step_inner(c, slot, s);
		c->val[sl0] = saved;
		if (ok) c->val[slot] = cv(c, mk(c->val[slot].name, SK_FLOAT32), SK_BFLOAT16);
		return ok;
	}
	return tr_step_inner(c, slot, s);
}

/* the attribute `key` of a named operation (default def) */
#define cattr_int(s, key, def) ow_attr_int((s), (key), (def))
#define cattr_dbl(s, key, def) ow_attr_dbl((s), (key), (def))

/* a node of another operator domain with several results */
static void node_domain_n(T *c, const char *op, const char *domain, uint32_t nin, const char *const *in, const A *attrs, uint32_t na, uint32_t nout, const char **outs)
{
	pb n;

	for (uint32_t k = 0; k < nout; k++) outs[k] = nm(c, "n");
	pb_init(&n);
	for (uint32_t i = 0; i < nin; i++) pb_str(&n, 1, in[i] ? in[i] : "");
	for (uint32_t k = 0; k < nout; k++) pb_str(&n, 2, outs[k]);
	pb_str(&n, 3, outs[0]);
	pb_str(&n, 4, op);
	for (uint32_t i = 0; i < na; i++) encode_attr(&n, &attrs[i]);
	pb_str(&n, 7, domain);
	pb_msg(&c->nodes, 1, &n);
	pb_free(&n);
}

static void add_domain(T *c, const char *domain, int64_t version)
{
	for (uint32_t i = 0; i < c->ndomains; i++) if (!strcmp(c->domain[i], domain)) return;
	if (c->ndomains < 8) { c->domain[c->ndomains] = own(c, domain); c->domain_version[c->ndomains++] = version; }
}

/* com.microsoft MatMulNBits of A and the 4-bit weight b (UInt4 [N, K], given to it as bytes [N, K/block, block/2]) with its scales and zero points (NULL: none) */
/* the 4-bit weights of a matmul_nbits as MatMulNBits takes them, [N, K/block, block/2]: the initializer itself when it is declared so (a Reshape of a
 * constant is a constant that ONNX Runtime makes again, a copy of the weight per session that the weights shared between sessions do not cover) */
static const char *mnb_b(T *c, int32_t bslot, const int64_t bdims[3])
{
	if (c->bdecl && c->bdecl[bslot][0] == bdims[0] && c->bdecl[bslot][1] == bdims[1] && c->bdecl[bslot][2] == bdims[2]) return c->val[bslot].name;
	return n2(c, "Reshape", c->val[bslot].name, k_i64s(c, bdims, 3));
}

static const char *mnb(T *c, const sk_step *attrs, const char *a, int32_t bslot, const char *scales, const char *zeros)
{
	int64_t kk = cattr_int(attrs, "K", 0), nn = cattr_int(attrs, "N", 0), bsz = cattr_int(attrs, "block_size", 32);
	int64_t bdims[3] = { nn, bsz ? kk / bsz : 0, bsz / 2 };
	const char *in[4] = { a, mnb_b(c, bslot, bdims), scales, zeros };
	A at[4] = { AI("K", kk), AI("N", nn), AI("bits", cattr_int(attrs, "bits", 4)), AI("block_size", bsz) };
	const char *out = node_domain(c, "MatMulNBits", "com.microsoft", zeros ? 4 : 3, in, at, 4);

	add_domain(c, "com.microsoft", 1);
	return out;
}

/* can the matmul_nbits step s be skein.MatMulNBitsM1F16: one row of Float16, the plugin's CUDA kernels, a block of 32, 64 or 128, N a multiple of 8 (where
 * MatMulNBits runs its kernel for one row, whose arithmetic the plugin's repeats) */
static bool mnb_m1_ok(T *c, const sk_step *s)
{
	const sk_step *xs = &c->p->steps[s->operands[0]];
	int64_t kk = cattr_int(s, "K", 0), nn = cattr_int(s, "N", 0), bsz = cattr_int(s, "block_size", 32), rows = 1;

	for (int a = 0; a + 1 < xs->ndim; a++) rows = xs->dims[a] > 0 && rows > 0 ? rows * xs->dims[a] : -1;
	return g_cuda_kernels && xs->dtype == SK_FLOAT16 && rows == 1 && nn > 0 && nn % 8 == 0 && kk % 8 == 0 && (bsz == 32 || bsz == 64 || bsz == 128) && kk / bsz <= 512;
}

/* ---- fusions: the canonical decompositions around a named operation that one kernel of the plugin runs -------------------------------
 *
 * The program says what to compute with named operations and primitives; a fusion is this backend's choice (not an operation): a pattern of
 * steps whose intermediate values nothing else reads, emitted as one node. The same matchers decide claims (ow_claims) and the translation. */

enum { FU_NONE, FU_SWIGLU, FU_ADDNORM, FU_GDR, FU_LINEAR };
#define FU_MAX 24
typedef struct {
	int kind;
	uint32_t n; int32_t m[FU_MAX];          /* the member steps (m[0]: the anchor: the mul, the add, the gated delta rule) */
	int32_t out;                             /* SWIGLU: the mul; ADDNORM: the norm; GDR: the step whose value is y (-1: no gated norm); LINEAR: the matmul */
	int32_t g_mul, a, b, alog, dtb;          /* GDR: the raw gates (a, b, A_log, dt_bias; -1: g and beta as they are) */
	int32_t r0, norm, z;                     /* GDR: the result o, the norm (its weight and eps), z */
} ow_fusion;

static bool op_is(const sk_program *p, int32_t i, int op) { return i >= 0 && (uint32_t)i < p->nsteps && p->steps[i].kind == SK_STEP_OP && p->steps[i].op == op; }

/* how many times each step is read: by the program's steps, its outputs, and the extra slots (the outputs of a translation) */
static uint32_t *uses_of(const sk_program *p, const int32_t *extra, uint32_t nextra)
{
	uint32_t *u = ecalloc(p->nsteps ? p->nsteps : 1, sizeof(uint32_t));

	for (uint32_t i = 0; i < p->nsteps; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) u[p->steps[i].operands[j]]++;
	for (uint32_t i = 0; i < p->noutputs; i++) u[p->outputs[i]]++;
	for (uint32_t i = 0; i < nextra; i++) u[extra[i]]++;
	return u;
}

static void fu_add(ow_fusion *f, int32_t s) { if (f->n < FU_MAX) f->m[f->n++] = s; }
static int64_t rows_of(const sk_step *x) { int64_t r = 1; for (int a = 0; a + 1 < x->ndim; a++) r = x->dims[a] > 0 && r > 0 ? r * x->dims[a] : -1; return r; }

/* the plugin's SwiGLU kernel: mul(silu(matmul_nbits(x, Wg)), matmul_nbits(x, Wu)), one row of Float16 */
static bool match_swiglu(const sk_program *p, const uint32_t *uses, int32_t m, ow_fusion *f)
{
	const sk_step *ms = &p->steps[m], *g, *u, *xs;
	int32_t si = -1, gi, ui = -1;

	if (!op_is(p, m, SKOP_MUL) || ms->noperands != 2) return false;
	for (int k = 0; k < 2; k++) if (op_is(p, ms->operands[k], SKOP_SILU)) { si = ms->operands[k]; ui = ms->operands[1 - k]; }
	if (si < 0 || !op_is(p, ui, SKOP_MATMUL_NBITS)) return false;
	gi = p->steps[si].operands[0];
	if (!op_is(p, gi, SKOP_MATMUL_NBITS) || gi == ui || uses[si] != 1 || uses[gi] != 1 || uses[ui] != 1) return false;
	g = &p->steps[gi]; u = &p->steps[ui]; xs = &p->steps[g->operands[0]];
	int64_t kk = ow_attr_int(g, "K", 0), nn = ow_attr_int(g, "N", 0), bsz = ow_attr_int(g, "block_size", 32);
	if (g->operands[0] != u->operands[0] || g->noperands != u->noperands || kk != ow_attr_int(u, "K", 0) || nn != ow_attr_int(u, "N", 0) || bsz != ow_attr_int(u, "block_size", 32)) return false;
	if (xs->dtype != SK_FLOAT16 || ms->dtype != SK_FLOAT16 || rows_of(xs) != 1 || nn % 4 || kk % 8 || (bsz != 32 && bsz != 64 && bsz != 128) || kk / bsz > 512) return false;
	memset(f, 0, sizeof *f);
	f->kind = FU_SWIGLU;
	fu_add(f, m); fu_add(f, si); fu_add(f, gi); fu_add(f, ui);
	f->out = m;
	return true;
}

/* the plugin's AddRmsNorm: rms_norm(x + r, w) and x + r, Float16 or Float32 */
static bool match_addnorm(const sk_program *p, int32_t a, int32_t r, ow_fusion *f)
{
	const sk_step *as = &p->steps[a], *rs = &p->steps[r];

	if (!op_is(p, a, SKOP_ADD) || !op_is(p, r, SKOP_RMS_NORM) || rs->operands[0] != a || rs->noperands != 2 || ow_attr_int(rs, "cast_before_scale", 0)) return false;
	if ((as->dtype != SK_FLOAT16 && as->dtype != SK_FLOAT32) || as->ndim < 1 || as->dims[as->ndim - 1] < 1) return false;
	for (uint32_t j = 0; j < 2; j++) {
		const sk_step *o = &p->steps[as->operands[j]];
		if (o->dtype != as->dtype || o->ndim != as->ndim) return false;
		for (int d = 0; d < o->ndim; d++) if (o->dims[d] != as->dims[d] || o->dims[d] < 0) return false;   /* no broadcasting: the kernel adds elementwise */
	}
	memset(f, 0, sizeof *f);
	f->kind = FU_ADDNORM;
	fu_add(f, a); fu_add(f, r);
	f->out = r;
	return true;
}

/* matmul(x, permute_dims(W, [1, 0])) with W read by the translation (a weight): Gemm with transB, so that W is read as it is. ONNX Runtime would
 * fold a Transpose of a constant into a constant of the session's own (a copy of the weight per session, and none of the weights shared) */
static bool match_linear(const sk_program *p, const bool *defined, const uint32_t *uses, int32_t m, ow_fusion *f)
{
	const sk_step *ms = &p->steps[m], *ts, *ws, *xs;
	int32_t t;

	if (!op_is(p, m, SKOP_MATMUL) || ms->noperands != 2) return false;
	t = ms->operands[1];
	if (!op_is(p, t, SKOP_PERMUTE_DIMS) || uses[t] != 1) return false;
	ts = &p->steps[t]; ws = &p->steps[ts->operands[0]]; xs = &p->steps[ms->operands[0]];
	if (defined[ts->operands[0]] || ws->ndim != 2 || ts->niv != 2 || ts->iv[0] != 1 || ts->iv[1] != 0 || ws->dims[0] < 1 || ws->dims[1] < 1) return false;
	if (xs->ndim < 2 || xs->dims[xs->ndim - 1] != ws->dims[1] || xs->dtype != ws->dtype || ms->dtype != ws->dtype || (ws->dtype != SK_FLOAT16 && ws->dtype != SK_FLOAT32)) return false;
	memset(f, 0, sizeof *f);
	f->kind = FU_LINEAR;
	fu_add(f, m); fu_add(f, t);
	f->out = m;
	return true;
}

/* can the gated delta rule step i run as the plugin's kernel (one token, Float16 or Float32)? */
static bool gdr_ok(const sk_program *p, int32_t i, char *why, size_t whylen)
{
	const sk_step *s = &p->steps[i], *qs = &p->steps[s->operands[0]], *ks = &p->steps[s->operands[1]], *vs = &p->steps[s->operands[2]];

#define WHY(...) do { if (why && whylen) snprintf(why, whylen, __VA_ARGS__); return false; } while (0)
	if (qs->ndim != 4 || vs->ndim != 4 || qs->dims[1] != 1) WHY("gated_delta_rule: the kernel runs one token (T = %" PRId64 ")", qs->ndim == 4 ? qs->dims[1] : -1);
	for (int d = 1; d < 4; d++) if (qs->dims[d] < 1 || vs->dims[d] < 1) WHY("gated_delta_rule: unknown dimensions");
	if (qs->dtype != SK_FLOAT16 && qs->dtype != SK_FLOAT32) WHY("gated_delta_rule in %s (the kernel takes Float16 or Float32)", ow_dt_name(qs->dtype));
	if (ks->dtype != qs->dtype || (vs->dtype != SK_FLOAT16 && vs->dtype != SK_FLOAT32)) WHY("gated_delta_rule: q and k of one dtype");
	if (vs->dims[3] > 1024) WHY("gated_delta_rule: a value head of more than 1024");
	return true;
#undef WHY
}

/* the gated delta rule G with the gates computed from the raw a, b (g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)) and the gated
 * RMSNorm of its output (rms_norm(o, w) * silu(z), rounded to the dtype of q): what the plugin's GatedDeltaRuleStep computes in one kernel */
static void match_gdr(const sk_program *p, const uint32_t *uses, int32_t gi, ow_fusion *f)
{
	const sk_step *G = &p->steps[gi];
	int T = p->steps[G->operands[0]].dtype;

	memset(f, 0, sizeof *f);
	f->kind = FU_GDR;
	f->out = f->g_mul = f->a = f->b = f->alog = f->dtb = f->r0 = f->norm = f->z = -1;
	fu_add(f, gi);
	{   /* the gates */
		int32_t gm = G->operands[3], bt = G->operands[4], ng = -1, sp = -1, ex = -1, ad = -1, ca = -1, sg = -1, cb = -1, a = -1, b = -1;

		if (op_is(p, gm, SKOP_MUL) && uses[gm] == 1) {
			for (int k = 0; k < 2; k++) if (op_is(p, p->steps[gm].operands[k], SKOP_NEG) && op_is(p, p->steps[gm].operands[1 - k], SKOP_SOFTPLUS)) { ng = p->steps[gm].operands[k]; sp = p->steps[gm].operands[1 - k]; }
		}
		if (ng >= 0 && uses[ng] == 1 && uses[sp] == 1 && op_is(p, p->steps[ng].operands[0], SKOP_EXP) && uses[p->steps[ng].operands[0]] == 1) ex = p->steps[ng].operands[0];
		if (ex >= 0 && op_is(p, p->steps[sp].operands[0], SKOP_ADD) && uses[p->steps[sp].operands[0]] == 1) ad = p->steps[sp].operands[0];
		if (ad >= 0) {
			int32_t o0 = p->steps[ad].operands[0], o1 = p->steps[ad].operands[1];
			if (op_is(p, o0, SKOP_CAST) && uses[o0] == 1 && p->steps[o0].dtype == SK_FLOAT32) { ca = o0; a = p->steps[o0].operands[0]; }
			else if (p->steps[o0].dtype == SK_FLOAT32) a = o0;
			if (p->steps[o1].dtype != SK_FLOAT32 || p->steps[p->steps[ex].operands[0]].dtype != SK_FLOAT32) a = -1;
		}
		if (op_is(p, bt, SKOP_CAST) && uses[bt] == 1 && p->steps[bt].dtype == SK_FLOAT32 && op_is(p, p->steps[bt].operands[0], SKOP_SIGMOID) && uses[p->steps[bt].operands[0]] == 1) { cb = bt; sg = p->steps[bt].operands[0]; }
		else if (op_is(p, bt, SKOP_SIGMOID) && uses[bt] == 1 && p->steps[bt].dtype == SK_FLOAT32) sg = bt;
		if (sg >= 0) b = p->steps[sg].operands[0];
		if (a >= 0 && b >= 0 && p->steps[a].dtype == p->steps[b].dtype && (p->steps[a].dtype == SK_FLOAT16 || p->steps[a].dtype == SK_FLOAT32)) {
			f->g_mul = gm; f->a = a; f->b = b; f->alog = p->steps[ex].operands[0]; f->dtb = p->steps[ad].operands[1];
			fu_add(f, gm); fu_add(f, ng); fu_add(f, ex); fu_add(f, sp); fu_add(f, ad); if (ca >= 0) fu_add(f, ca);
			fu_add(f, sg); if (cb >= 0) fu_add(f, cb);
		}
	}
	{   /* the gated norm of the output */
		int32_t r0 = -1, rn = -1, mu = -1, sl = -1, cz = -1, z = -1, cf = -1;

		for (uint32_t i = (uint32_t)gi + 1; i < p->nsteps; i++) if (op_is(p, (int32_t)i, SKOP_RESULT) && p->steps[i].operands[0] == gi && p->steps[i].iv[0] == 0) r0 = (int32_t)i;
		if (r0 < 0 || uses[r0] != 1) return;
		for (uint32_t i = (uint32_t)r0 + 1; i < p->nsteps && rn < 0; i++) if (op_is(p, (int32_t)i, SKOP_RMS_NORM) && p->steps[i].operands[0] == r0) rn = (int32_t)i;
		if (rn < 0 || uses[rn] != 1 || p->steps[rn].noperands != 2 || ow_attr_int(&p->steps[rn], "offset", 0) || ow_attr_int(&p->steps[rn], "cast_before_scale", 0) || p->steps[rn].dtype != SK_FLOAT32) return;
		if (p->steps[p->steps[rn].operands[1]].dtype != SK_FLOAT32) return;
		for (uint32_t i = (uint32_t)rn + 1; i < p->nsteps && mu < 0; i++) {
			const sk_step *q = &p->steps[i];
			if (op_is(p, (int32_t)i, SKOP_MUL) && q->noperands == 2 && (q->operands[0] == rn || q->operands[1] == rn)) mu = (int32_t)i;
		}
		if (mu < 0 || p->steps[mu].dtype != SK_FLOAT32) return;
		sl = p->steps[mu].operands[0] == rn ? p->steps[mu].operands[1] : p->steps[mu].operands[0];
		if (!op_is(p, sl, SKOP_SILU) || uses[sl] != 1) return;
		z = p->steps[sl].operands[0];
		if (op_is(p, z, SKOP_CAST) && uses[z] == 1 && p->steps[z].dtype == SK_FLOAT32 && p->steps[p->steps[z].operands[0]].dtype == T) { cz = z; z = p->steps[z].operands[0]; }
		else if (p->steps[z].dtype != SK_FLOAT32 || T != SK_FLOAT32) return;
		if (T != SK_FLOAT32) {   /* y in the dtype of q: the product rounded once */
			if (uses[mu] != 1) return;
			for (uint32_t i = (uint32_t)mu + 1; i < p->nsteps && cf < 0; i++) if (op_is(p, (int32_t)i, SKOP_CAST) && p->steps[i].operands[0] == mu) cf = (int32_t)i;
			if (cf < 0 || p->steps[cf].dtype != T) return;
		}
		f->r0 = r0; f->norm = rn; f->z = z;
		fu_add(f, r0); fu_add(f, rn); fu_add(f, sl); if (cz >= 0) fu_add(f, cz); fu_add(f, mu); if (cf >= 0) fu_add(f, cf);
		f->out = cf >= 0 ? cf : mu;
	}
}

/* the fusions of a translation: per step, its group (-1: none). Members are steps of the job whose intermediate values nothing else reads */
static int32_t *plan_fusions(const sk_program *p, const bool *defined, const int32_t *extra, uint32_t nextra, bool cuda, ow_fusion **out, uint32_t *nout)
{
	uint32_t *uses = uses_of(p, extra, nextra);
	int32_t *grp = emalloc((p->nsteps ? p->nsteps : 1) * sizeof(int32_t));
	ow_fusion *fs = NULL, f;
	uint32_t nf = 0;

	for (uint32_t i = 0; i < p->nsteps; i++) grp[i] = -1;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		bool ok = false;

		if (!defined[i] || grp[i] >= 0 || g_portable) continue;   /* (the fusions are the plugin's kernels) */
		if (op_is(p, (int32_t)i, SKOP_MUL) && cuda) ok = match_swiglu(p, uses, (int32_t)i, &f);
		else if (op_is(p, (int32_t)i, SKOP_MATMUL) && cuda) ok = match_linear(p, defined, uses, (int32_t)i, &f);
		else if (op_is(p, (int32_t)i, SKOP_ADD)) {
			for (uint32_t r = i + 1; r < p->nsteps && !ok; r++) if (defined[r] && grp[r] < 0 && op_is(p, (int32_t)r, SKOP_RMS_NORM) && p->steps[r].operands[0] == (int32_t)i) ok = match_addnorm(p, (int32_t)i, (int32_t)r, &f);
		} else if (op_is(p, (int32_t)i, SKOP_GATED_DELTA_RULE) && gdr_ok(p, (int32_t)i, NULL, 0)) { match_gdr(p, uses, (int32_t)i, &f); ok = true; }
		for (uint32_t k = 0; ok && k < f.n; k++) if (!defined[f.m[k]] || grp[f.m[k]] >= 0) ok = false;
		if (!ok) continue;
		fs = erealloc(fs, (nf + 1) * sizeof *fs);
		fs[nf] = f;
		for (uint32_t k = 0; k < f.n; k++) grp[f.m[k]] = (int32_t)nf;
		nf++;
	}
	efree(uses);
	*out = fs; *nout = nf;
	return grp;
}

/* ---- claims: the named operations (and external nodes) that this backend runs whole ---- */

bool ow_claims(const sk_program *p, uint32_t i, bool cuda_kernels, char *why, size_t whylen)
{
	const sk_step *s = &p->steps[i];

#define NOC(...) do { if (why && whylen) snprintf(why, whylen, __VA_ARGS__); return false; } while (0)
	if (s->kind != SK_STEP_OP) NOC("not an operation");
	switch (s->op) {
	case SKOP_EXTERNAL: {
		ow_node nd;
		if (ow_node_of(s, &nd) || ow_attr(s, "onnx_model")) return true;
		NOC("'%s' is an external node of another backend", s->name ? s->name : "external");
	}
	case SKOP_MATMUL_NBITS:
		if (s->noperands == 4 && ow_attr_int(s, "block_size", 32) && (ow_attr_int(s, "K", 0) / ow_attr_int(s, "block_size", 32)) % 2) NOC("MatMulNBits with zero points needs an even number of blocks");
		if (!ow_onnx_type(p->steps[s->operands[0]].dtype) || !is_float(p->steps[s->operands[0]].dtype)) NOC("matmul_nbits of %s", ow_dt_name(p->steps[s->operands[0]].dtype));
		return true;
	case SKOP_RMS_NORM: {
		const sk_step *xs = &p->steps[s->operands[0]];
		if (xs->ndim < 1 || xs->dims[xs->ndim - 1] < 1) NOC("rms_norm needs a known last dimension");
		if (xs->dtype != SK_FLOAT16 && xs->dtype != SK_FLOAT32 && xs->dtype != SK_BFLOAT16) NOC("rms_norm of %s", ow_dt_name(xs->dtype));
		return true;
	}
	case SKOP_SILU:   /* Sigmoid and Mul as its decomposition translates (exact), or inside a fusion */
		if (s->dtype != SK_FLOAT16 && s->dtype != SK_FLOAT32 && s->dtype != SK_BFLOAT16 && s->dtype != SK_FLOAT64) NOC("silu of %s", ow_dt_name(s->dtype));
		return true;
	case SKOP_SOFTPLUS: {   /* only as the gate of a gated delta rule that the kernel computes */
		uint32_t *uses = uses_of(p, NULL, 0);
		bool found = false;
		ow_fusion f;
		for (uint32_t g = i + 1; g < p->nsteps && !found; g++) {
			if (!op_is(p, (int32_t)g, SKOP_GATED_DELTA_RULE) || !gdr_ok(p, (int32_t)g, NULL, 0)) continue;
			match_gdr(p, uses, (int32_t)g, &f);
			for (uint32_t k = 0; k < f.n; k++) if (f.m[k] == (int32_t)i) found = true;
		}
		efree(uses);
		if (!found) NOC("softplus has no kernel of its own (only as the gate of the gated delta rule kernel)");
		return true;
	}
	case SKOP_SET_ROWS:   /* (ONNX Runtime 1.2x's ScatterND on CUDA: 14 ms for rows of a 4 MB pool, its decomposition 0.2 ms) */
		NOC("set_rows: ONNX Runtime's ScatterND is slower than the decomposition (a where over the pool)");
	case SKOP_ATTENTION_KV: {
		const sk_step *qs = &p->steps[s->operands[0]], *cs = &p->steps[s->operands[3]];
		if (s->noperands > 6) NOC("attention_kv with slots: its decomposition (a gather of the rows' caches, GroupQueryAttention, ScatterND)");
		if (qs->ndim != 3 || qs->dims[0] < 1 || qs->dims[1] < 1 || cs->ndim != 4 || cs->dims[2] < 1) NOC("attention_kv: GroupQueryAttention needs static shapes");
		if (ow_attr_int(s, "cache_layout", 0) != 0) NOC("attention_kv: GroupQueryAttention keeps its caches by heads (BNSH), not by positions");
		if (qs->dtype != SK_FLOAT16 && qs->dtype != SK_FLOAT32 && qs->dtype != SK_BFLOAT16) NOC("attention_kv in %s (GroupQueryAttention takes Float16, BFloat16 or Float32)", ow_dt_name(qs->dtype));
		if (p->steps[s->operands[1]].dtype != qs->dtype || cs->dtype != qs->dtype || p->steps[s->operands[4]].dtype != qs->dtype) NOC("attention_kv: q, k, v and the caches of one dtype");
		return true;
	}
	case SKOP_GATED_DELTA_RULE: return gdr_ok(p, (int32_t)i, why, whylen);
	case SKOP_CAUSAL_CONV1D: {
		const sk_step *xs = &p->steps[s->operands[0]], *ss = &p->steps[s->operands[1]], *ws = &p->steps[s->operands[2]];
		if (xs->ndim != 3 || xs->dims[1] != 1 || xs->dims[2] < 1 || ss->ndim != 3) NOC("causal_conv1d: the kernel runs one token");
		if (xs->dtype != SK_FLOAT16 && xs->dtype != SK_FLOAT32) NOC("causal_conv1d in %s", ow_dt_name(xs->dtype));
		if (ss->dtype != xs->dtype || ws->dtype != xs->dtype) NOC("causal_conv1d: x, the state and the taps of one dtype (the kernel computes in it)");
		return true;
	}
	default:
		NOC("%s has no kernel in this backend", s->op_name ? s->op_name : "the operation");
	}
#undef NOC
	(void)cuda_kernels;
}

/* x [B, 1, ...] as [B, ...] (one token): a Reshape of known trailing dimensions, the batch copied */
static const char *drop_t(T *c, const char *x, const int64_t *tail, uint32_t n)
{
	int64_t d[SK_MAX_NDIM];
	d[0] = 0;
	for (uint32_t k = 0; k < n; k++) d[k + 1] = tail[k];
	return n2(c, "Reshape", x, k_i64s(c, d, n + 1));
}
static const char *add_t(T *c, const char *x, const int64_t *tail, uint32_t n)
{
	int64_t d[SK_MAX_NDIM];
	d[0] = 0; d[1] = 1;
	for (uint32_t k = 0; k < n; k++) d[k + 2] = tail[k];
	return n2(c, "Reshape", x, k_i64s(c, d, n + 2));
}

/* the results of a node with several, for the RESULT steps */
static void set_results(T *c, int slot, const char **outs, uint32_t n)
{
	c->extout[slot] = safe_emalloc(n, sizeof(char *), 0);
	c->extn[slot] = n;
	for (uint32_t k = 0; k < n; k++) c->extout[slot][k] = (char *)outs[k];
	c->val[slot] = mk("", SK_FLOAT32);
}

/* the plugin's GatedDeltaRuleStep for the gated delta rule step G, with the gates and the gated norm of the fusion f (NULL: neither) */
static bool tr_gdr(T *c, int32_t gi, const ow_fusion *f)
{
	const sk_step *s = &c->p->steps[gi], *qs = &c->p->steps[s->operands[0]], *vs = &c->p->steps[s->operands[2]];
	bool raw = f && f->a >= 0, gated = f && f->norm >= 0;
	int t = gated ? qs->dtype : SK_FLOAT32;   /* without the norm the output is o itself, Float32 */
	int64_t hk = qs->dims[2], dk = qs->dims[3], hv = vs->dims[2], dv = vs->dims[3], qd[2] = { hk, dk }, vd[2] = { hv, dv }, gd[1] = { hv };
	const sk_step *ns = gated ? &c->p->steps[f->norm] : NULL;
	const char *in[10], *outs[2];
	A at[5] = { AF("scale", (float)cattr_dbl(s, "scale", 1.0)), AF("eps", (float)(ns ? cattr_dbl(ns, "eps", 1e-6) : 1e-6)), AI("l2", cattr_int(s, "l2", 1)), AI("gated", gated), AI("raw", raw) };

	in[0] = drop_t(c, cv(c, OPV(0), t).name, qd, 2);
	in[1] = drop_t(c, cv(c, OPV(1), t).name, qd, 2);
	in[2] = drop_t(c, cv(c, OPV(2), t).name, vd, 2);
	if (raw) {
		V a = c->val[f->a], b = c->val[f->b];
		if (a.dt == SK_FLOAT16 && b.dt == SK_FLOAT16) { in[3] = drop_t(c, a.name, gd, 1); in[4] = drop_t(c, b.name, gd, 1); }   /* raw Float16 gates: the kernel reads them (exact) */
		else { in[3] = drop_t(c, cv(c, a, SK_FLOAT32).name, gd, 1); in[4] = drop_t(c, cv(c, b, SK_FLOAT32).name, gd, 1); }
		in[8] = cv(c, c->val[f->alog], SK_FLOAT32).name;
		in[9] = cv(c, c->val[f->dtb], SK_FLOAT32).name;
	} else {
		in[3] = drop_t(c, cv(c, OPV(3), SK_FLOAT32).name, gd, 1);
		in[4] = drop_t(c, cv(c, OPV(4), SK_FLOAT32).name, gd, 1);
		in[8] = in[9] = k_scalar(c, SK_FLOAT32, 0, 0.0);
	}
	in[5] = cv(c, OPV(5), SK_FLOAT32).name;
	if (gated) {
		in[6] = cv(c, c->val[c->p->steps[f->norm].operands[1]], SK_FLOAT32).name;
		in[7] = drop_t(c, cv(c, c->val[f->z], t).name, vd, 2);
	} else {
		in[6] = k_scalar(c, SK_FLOAT32, 0, 0.0);
		in[7] = in[2];
	}
	node_domain_n(c, t == SK_FLOAT16 ? "GatedDeltaRuleStepF16" : "GatedDeltaRuleStepF32", "skein", 10, in, at, 5, 2, outs);
	add_domain(c, "skein", 1);
	{
		const char *y = add_t(c, outs[0], vd, 2), *res[2] = { y, outs[1] };
		set_results(c, gi, res, 2);
		if (gated) c->val[f->out] = mk(y, c->p->steps[f->out].dtype);
	}
	return true;
}

/* the named operations this backend claims, and the fusions */
static bool tr_named(T *c, int slot, const sk_step *s)
{
	const sk_step *attrs = s;

	switch (s->op) {
	case SKOP_MATMUL_NBITS: {
		/* operands: A [.., K], B UInt4 [N, K], scales [N, K/block], zero points UInt4 [N, K/block] (optional): com.microsoft MatMulNBits */
		if (!is_packed4(c->p->steps[s->operands[1]].dtype) || (s->noperands == 4 && !is_packed4(c->p->steps[s->operands[3]].dtype))) { fail(c, "matmul_nbits: the weights and the zero points must be UInt4 tensors"); return false; }
		if (c->val[slot].name) return true;   /* made with an earlier matmul_nbits of the same x (below) */
		if (mnb_m1_ok(c, s)) {
			/* one row of Float16 where the plugin has its CUDA kernels: skein.MatMulNBitsM1F16, MatMulNBits bit for bit, for this product and the later ones
			 * of this translation that multiply the same x by another weight (two to four in one launch) */
			int32_t sl[4] = { slot };
			uint32_t np = 1, ni = 1;
			int64_t ns[4] = { cattr_int(attrs, "N", 0) }, bdims[3];
			const char *in[13], *outs[4];
			A at[3];

			for (uint32_t j = (uint32_t)slot + 1; j < c->p->nsteps && np < 4; j++) {
				const sk_step *t = &c->p->steps[j];
				bool ok = c->defined[j] && op_is(c->p, (int32_t)j, SKOP_MATMUL_NBITS) && !c->val[j].name && (!c->grp || c->grp[j] < 0)
					&& t->noperands == s->noperands && t->operands[0] == s->operands[0] && cattr_int(t, "K", 0) == cattr_int(attrs, "K", 0)
					&& cattr_int(t, "block_size", 32) == cattr_int(attrs, "block_size", 32) && mnb_m1_ok(c, t);

				for (uint32_t q = 1; ok && q < t->noperands; q++) ok = !c->defined[t->operands[q]];   /* the weights are inputs or initializers: there already */
				if (ok) { sl[np] = (int32_t)j; ns[np++] = cattr_int(t, "N", 0); }
			}
			if (np == 1) goto plain;   /* alone, MatMulNBits's own launch is as fast (the kernel's gain is the launches it saves) */
			in[0] = OPV(0).name;
			for (uint32_t q = 0; q < np; q++) {
				const sk_step *t = &c->p->steps[sl[q]];
				int64_t bsz = cattr_int(t, "block_size", 32);

				bdims[0] = ns[q]; bdims[1] = cattr_int(t, "K", 0) / bsz; bdims[2] = bsz / 2;
				in[ni++] = mnb_b(c, t->operands[1], bdims);
				in[ni++] = c->val[t->operands[2]].name;
				in[ni++] = t->noperands == 4 ? c->val[t->operands[3]].name : "";
			}
			at[0] = AI("K", cattr_int(attrs, "K", 0));
			at[1] = AI("block_size", cattr_int(attrs, "block_size", 32));
			at[2] = AINTS("Ns", ns, np);
			node_domain_n(c, "MatMulNBitsM1F16", "skein", ni, in, at, 3, np, outs);
			add_domain(c, "skein", 1);
			for (uint32_t q = 0; q < np; q++) { c->val[sl[q]] = mk(outs[q], c->p->steps[sl[q]].dtype); if (c->done) c->done[sl[q]] = true; }
			return true;
		}
	plain:
		c->val[slot] = mk(mnb(c, attrs, OPV(0).name, s->operands[1], OPV(2).name, s->noperands == 4 ? OPV(3).name : NULL), s->dtype);
		return true;
	}
	case SKOP_SILU: {   /* x * sigmoid(x), as the decomposition's primitives translate */
		V x = OPV(0), sg = cv(c, mk(n1(c, "Sigmoid", to_work(c, x, s->dtype).name), wk(s->dtype)), s->dtype);
		c->val[slot] = tr_arith(c, "Mul", x, sg, s->dtype);
		return true;
	}
	case SKOP_ATTENTION_KV: {
		/* operands: q [B, T, Hq*D], k [B, T, Hk*D], v [B, T, Hk*D], key cache [B, Hk, MAX, D], value cache, position Int64 [1]. com.microsoft GroupQueryAttention over one shared past/present buffer:
		 * the new keys and values are written into the caches at seqlens_k - T + 1 (in place when the output cache is the memory of the input cache), attention is causal, rotary is done by the model. */
		const sk_step *qs = &c->p->steps[s->operands[0]], *cs = &c->p->steps[s->operands[3]];
		int64_t t = qs->dims[1], bsz = qs->dims[0], max = cs->dims[2];
		const char *in[7], *outs[3], *seq;
		A at[5];

		if (s->noperands != 6 || qs->ndim != 3 || cs->ndim != 4 || bsz < 1 || max < 1 || t < 1) { fail(c, "attention_kv needs static shapes"); return false; }
		seq = n2(c, "Add", cv(c, OPV(5), SK_INT32).name, k_scalar(c, SK_INT32, t - 1, 0));
		if (bsz > 1) seq = n2(c, "Expand", seq, k_i64(c, bsz));
		in[0] = OPV(0).name; in[1] = OPV(1).name; in[2] = OPV(2).name; in[3] = OPV(3).name; in[4] = OPV(4).name;
		in[5] = seq;
		in[6] = k_scalar(c, SK_INT32, max, 0);
		at[0] = AI("num_heads", cattr_int(attrs, "heads", 1));
		at[1] = AI("kv_num_heads", cattr_int(attrs, "kv_heads", 1));
		at[2] = AF("scale", (float)cattr_dbl(attrs, "scale", 1.0));
		at[3] = AI("do_rotary", 0);
		int64_t w = cattr_int(attrs, "window", 0);
		at[4] = AI("local_window_size", w > 0 ? w : -1);   /* local_window_size: the keys a token sees, itself included (ONNX Runtime 1.31, CPU and CUDA: measured, named_ops cases) */
		node_domain_n(c, "GroupQueryAttention", "com.microsoft", 7, in, at, 5, 3, outs);
		add_domain(c, "com.microsoft", 1);
		set_results(c, slot, outs, 3);
		return true;
	}
	case SKOP_RMS_NORM: {
		/* operands: x [..., D], the weight [D] (optional). SimplifiedLayerNormalization over the last axis in Float32 (the statistics and the product with the weight: what the
		 * decomposition does), the result in the dtype of x. offset: the weight is (1 + w); cast_before_scale: the normalised value is rounded to the dtype of x before the
		 * product (Llama), done here as a Float32 normalisation by ones, a cast and the product in the dtype of x. */
		const sk_step *xs = &c->p->steps[s->operands[0]];
		int64_t d = xs->ndim > 0 ? xs->dims[xs->ndim - 1] : -1;
		bool offset = cattr_int(attrs, "offset", 0) != 0, before = cattr_int(attrs, "cast_before_scale", 0) != 0;
		int xdt = xs->dtype;
		V x32 = cv(c, OPV(0), SK_FLOAT32);
		const char *scale = NULL, *ones, *in[2];
		A at[3] = { AI("axis", -1), AF("epsilon", (float)cattr_dbl(attrs, "eps", 1e-6)), AI("stash_type", 1) };
		V y;

		if (d < 1) { fail(c, "rms_norm needs a known last dimension"); return false; }
		if (!before && !g_portable && s->noperands >= 2 && (xdt == SK_FLOAT16 || xdt == SK_FLOAT32)) {   /* the plugin's kernel: x read in its dtype, the statistics in Float32, rounded once */
			const char *rin[2] = { OPV(0).name, cv(c, OPV(1), SK_FLOAT32).name };
			A rat[2] = { AF("eps", (float)cattr_dbl(attrs, "eps", 1e-6)), AI("offset", offset) };
			const char *ro[1];
			node_domain_n(c, xdt == SK_FLOAT16 ? "RmsNormF16" : "RmsNormF32", "skein", 2, rin, rat, 2, 1, ro);
			add_domain(c, "skein", 1);
			c->val[slot] = mk(ro[0], s->dtype);
			return true;
		}
		ones = n2(c, "Expand", k_scalar(c, SK_FLOAT32, 0, 1.0), k_i64(c, d));
		if (s->noperands >= 2) {
			scale = cv(c, OPV(1), SK_FLOAT32).name;
			if (offset) scale = n2(c, "Add", scale, k_scalar(c, SK_FLOAT32, 0, 1.0));
		}
		in[0] = x32.name;
		in[1] = before || !scale ? ones : scale;
		y = mk(node(c, "SimplifiedLayerNormalization", 2, in, at, 3), SK_FLOAT32);
		if (before && scale) y = mk(n2(c, "Mul", cv(c, y, xdt).name, cv(c, mk(scale, SK_FLOAT32), xdt).name), xdt);
		c->val[slot] = cv(c, y, xdt);
		return true;
	}
	case SKOP_GATED_DELTA_RULE:
		if (g_portable) { fail(c, "gated_delta_rule is an operator of skein's own ONNX domain (no ONNX runtime has it)"); return false; }
		return tr_gdr(c, slot, NULL);
	case SKOP_CAUSAL_CONV1D: {
		if (g_portable) { fail(c, "causal_conv1d is an operator of skein's own ONNX domain (no ONNX runtime has it)"); return false; }
		/* operands: x [B, 1, C], the state [B, C, K-1], the taps [C, K]: skein.CausalConv1dUpdate of the onnxruntime plugin (all in the dtype of x). Results: y, the new state */
		int t = c->p->steps[s->operands[0]].dtype;
		int64_t ch = c->p->steps[s->operands[0]].dims[2];
		const char *in[3], *outs[2];
		A at[1] = { AI("act", cattr_int(attrs, "silu", 0)) };

		in[0] = drop_t(c, OPV(0).name, &ch, 1); in[1] = OPV(1).name; in[2] = OPV(2).name;
		node_domain_n(c, t == SK_FLOAT16 ? "CausalConv1dUpdateF16" : "CausalConv1dUpdateF32", "skein", 3, in, at, 1, 2, outs);
		add_domain(c, "skein", 1);
		outs[0] = add_t(c, outs[0], &ch, 1);
		set_results(c, slot, outs, 2);
		return true;
	}
	}
	fail(c, "%s is not claimed by this backend", s->op_name ? s->op_name : "the operation");
	return false;
}

/* a fusion, when the values it reads are all there: one node for its members */
static bool tr_fusion(T *c, const ow_fusion *f)
{
	const sk_program *p = c->p;

	switch (f->kind) {
	case FU_SWIGLU: {
		const sk_step *m = &p->steps[f->m[0]], *g = &p->steps[f->m[2]], *u = &p->steps[f->m[3]];
		bool zp = g->noperands == 4;
		int64_t kk = cattr_int(g, "K", 0), nn = cattr_int(g, "N", 0), bsz = cattr_int(g, "block_size", 32);
		int64_t bdims[3] = { nn, kk / bsz, bsz / 2 };
		const char *in[7], *out[1];
		A at[3] = { AI("K", kk), AI("N", nn), AI("block_size", bsz) };
		V *v = c->val;

		in[0] = v[g->operands[0]].name;
		in[1] = mnb_b(c, g->operands[1], bdims); in[2] = v[g->operands[2]].name; in[3] = zp ? v[g->operands[3]].name : "";
		in[4] = mnb_b(c, u->operands[1], bdims); in[5] = v[u->operands[2]].name; in[6] = zp ? v[u->operands[3]].name : "";
		node_domain_n(c, "MatMulNBitsSwiGLUF16", "skein", 7, in, at, 3, 1, out);
		add_domain(c, "skein", 1);
		c->val[f->m[0]] = mk(out[0], m->dtype);
		return true;
	}
	case FU_ADDNORM: {
		const sk_step *a = &p->steps[f->m[0]], *r = &p->steps[f->m[1]];
		int t = a->dtype;
		const char *in[3] = { c->val[a->operands[0]].name, c->val[a->operands[1]].name, cv(c, c->val[r->operands[1]], SK_FLOAT32).name }, *outs[2];
		A at[2] = { AF("eps", (float)cattr_dbl(r, "eps", 1e-6)), AI("offset", cattr_int(r, "offset", 0)) };

		node_domain_n(c, t == SK_FLOAT16 ? "AddRmsNormF16" : "AddRmsNormF32", "skein", 3, in, at, 2, 2, outs);
		add_domain(c, "skein", 1);
		c->val[f->m[1]] = mk(outs[0], r->dtype);
		c->val[f->m[0]] = mk(outs[1], a->dtype);
		return true;
	}
	case FU_GDR: return tr_gdr(c, f->m[0], f);
	case FU_LINEAR: {   /* [.., K] -> [rows, K], Gemm(x, W, transB), -> [.., N] */
		const sk_step *m = &p->steps[f->m[0]], *t = &p->steps[f->m[1]], *xs = &p->steps[m->operands[0]], *ws = &p->steps[t->operands[0]];
		int64_t two[2] = { -1, ws->dims[1] };
		const char *x = c->val[m->operands[0]].name, *y;

		y = n2a(c, "Gemm", xs->ndim == 2 ? x : n2(c, "Reshape", x, k_i64s(c, two, 2)), c->val[t->operands[0]].name, AI("transB", 1));
		if (xs->ndim != 2) {
			const char *parts[2] = { node(c, "Slice", 3, (const char *[]){ shape_of(c, x), k_i64(c, 0), k_i64(c, xs->ndim - 1) }, NULL, 0), k_i64(c, ws->dims[0]) };
			y = n2(c, "Reshape", y, node(c, "Concat", 2, parts, &AI("axis", 0), 1));
		}
		c->val[f->m[0]] = mk(y, m->dtype);
		return true;
	}
	}
	return false;
}

/* ---- control flow: a while_loop as an ONNX Loop, a cond as an If ---- */

static void value_info(pb *out, int field, const char *name, int dt, const sk_step *shape_of_step);

/* the steps of body bp that the wanted outputs need, translated into nodes and inits (names owned by c): INPUT step k is in[k]; out[k]: the
 * wanted outputs */
static bool body_into(T *c, pb *nodes, pb *inits, const sk_program *bp, const V *in, uint32_t nin, const bool *want, V *out)
{
	T b;
	uint32_t ns = bp->nsteps ? bp->nsteps : 1, sp = 0, cap = ns;
	bool *need = ecalloc(ns, 1), *def = ecalloc(ns, 1);
	int32_t *grp = emalloc(ns * sizeof(int32_t)), *st = emalloc(cap * sizeof(int32_t));

	memset(&b, 0, sizeof b);
	b.p = bp; b.err = c->err; b.errlen = c->errlen; b.uniq = c->uniq;
	b.val = ecalloc(ns, sizeof(V));
	b.extout = ecalloc(ns, sizeof(char **));
	b.extn = ecalloc(ns, sizeof(uint32_t));
	b.done = ecalloc(ns, 1);
	b.bdecl = ecalloc(ns, sizeof *b.bdecl);
	b.defined = def;
	b.grp = grp;
	pb_init(&b.nodes); pb_init(&b.inits);
	for (uint32_t i = 0; i < ns; i++) grp[i] = -1;
	for (uint32_t k = 0; k < bp->noutputs; k++) if (!want || want[k]) st[sp++] = bp->outputs[k];
	while (sp) {
		int32_t i = st[--sp];
		if (need[i]) continue;
		need[i] = true;
		const sk_step *q = &bp->steps[i];
		if (q->kind != SK_STEP_OP) continue;
		for (uint32_t j = 0; j < q->noperands; j++) {
			if (sp == cap) { cap *= 2; st = erealloc(st, cap * sizeof(int32_t)); }
			st[sp++] = q->operands[j];
		}
	}
	for (uint32_t i = 0; i < bp->nsteps && !b.failed; i++) {
		const sk_step *q = &bp->steps[i];
		if (!need[i]) continue;
		if (q->kind == SK_STEP_OP && q->op == SKOP_CONSTANT) {
			const sk_scalar *sv = bp->scalar_values ? &bp->scalar_values[q->index] : NULL;
			if (!sv || q->dtype < 0) { fail(&b, "a constant of a loop's or branch's body without a value"); break; }
			b.val[i] = mk(k_scalar(&b, q->dtype, sv->i, sv->d), q->dtype);
		} else if (q->kind == SK_STEP_OP) def[i] = true;
		else if (q->kind == SK_STEP_PARAM) {
			const DLManagedTensorVersioned *m = bp->params ? bp->params[q->index] : NULL;
			size_t nb = ow_dt_size(q->dtype);
			for (int a = 0; a < q->ndim; a++) nb *= (size_t)q->dims[a];
			if (!m || m->dl_tensor.device.device_type != kDLCPU || m->dl_tensor.strides) { fail(&b, "a tensor in a loop's or branch's body that is not contiguous host memory"); break; }
			b.val[i] = mk(tensor_init(&b, q->dtype, q->dims, (uint32_t)q->ndim, (const uint8_t *)m->dl_tensor.data + m->dl_tensor.byte_offset, nb), q->dtype);
		} else if (q->kind == SK_STEP_INPUT) {
			if (q->index < 0 || (uint32_t)q->index >= nin || !in[q->index].name) { fail(&b, "a loop's or branch's body reads a value it was not given"); break; }
			b.val[i] = in[q->index];
		}
	}
	for (uint32_t i = 0; i < bp->nsteps && !b.failed; i++) if (def[i]) { tr_step(&b, (int)i, &bp->steps[i]); b.done[i] = true; }
	if (!b.failed) for (uint32_t k = 0; k < bp->noutputs; k++) if (!want || want[k]) out[k] = mk(own(c, b.val[bp->outputs[k]].name), b.val[bp->outputs[k]].dt);
	pb_raw(nodes, b.nodes.p, b.nodes.n);
	pb_raw(inits, b.inits.p, b.inits.n);
	for (uint32_t i = 0; i < b.ndomains; i++) {
		bool known = false;
		for (uint32_t j = 0; j < c->ndomains; j++) if (!strcmp(c->domain[j], b.domain[i])) known = true;
		if (!known && c->ndomains < 8) { c->domain[c->ndomains] = own(c, b.domain[i]); c->domain_version[c->ndomains++] = b.domain_version[i]; }
	}
	c->uniq = b.uniq;
	if (b.failed) c->failed = true;
	pb_free(&b.nodes); pb_free(&b.inits);
	for (uint32_t i = 0; i < b.narena; i++) efree(b.arena[i]);
	if (b.arena) efree(b.arena);
	if (b.checks) efree(b.checks);
	if (b.check_msg) efree(b.check_msg);
	for (uint32_t i = 0; i < ns; i++) if (b.extout[i]) efree(b.extout[i]);
	efree(b.extout); efree(b.extn); efree(b.val); efree(b.done); efree(b.bdecl); efree(need); efree(def); efree(grp); efree(st);
	return !c->failed;
}

/* a GraphProto of nodes and inits, its inputs (formal: names, the steps of their types) and its outputs (Identity nodes from the values) */
static void graph_proto(T *c, pb *g, const char *name, pb *nodes, pb *inits, const char *const *in_names, const int *in_dt, const sk_step *const *in_step, uint32_t nin,
	const V *outs, const sk_step *const *out_step, uint32_t nout)
{
	pb_init(g);
	pb_raw(g, nodes->p, nodes->n);
	for (uint32_t k = 0; k < nout; k++) {
		pb nd;
		char *on = nm(c, "o");
		pb_init(&nd);
		pb_str(&nd, 1, outs[k].name);
		pb_str(&nd, 2, on);
		pb_str(&nd, 3, on);
		pb_str(&nd, 4, "Identity");
		pb_msg(g, 1, &nd);
		pb_free(&nd);
		((V *)outs)[k].name = on;
	}
	pb_str(g, 2, name);
	pb_raw(g, inits->p, inits->n);
	for (uint32_t k = 0; k < nin; k++) value_info(g, 11, in_names[k], in_dt[k], in_step[k]);
	for (uint32_t k = 0; k < nout; k++) value_info(g, 12, outs[k].name, out_step[k]->dtype, out_step[k]);
}

/* a node with several results and attributes */
static void node_multi(T *c, const char *op, uint32_t nin, const char *const *in, uint32_t nout, const char *const *outs, const A *attrs, uint32_t na)
{
	pb n;
	pb_init(&n);
	for (uint32_t i = 0; i < nin; i++) pb_str(&n, 1, in[i] ? in[i] : "");
	for (uint32_t i = 0; i < nout; i++) pb_str(&n, 2, outs[i]);
	pb_str(&n, 3, nm(c, "node"));
	pb_str(&n, 4, op);
	for (uint32_t i = 0; i < na; i++) encode_attr(&n, &attrs[i]);
	pb_msg(&c->nodes, 1, &n);
	pb_free(&n);
}

static int64_t sattr_ctl(const sk_step *s, const char *k, int64_t def) { return ow_attr_int(s, k, def); }

/* the carries of a while_loop step the Loop carries: the caller's, and those a RESULT step reads (a stack: the counter too) */
static uint32_t loop_live(const sk_program *p, int slot, bool *live, uint32_t n0)
{
	const sk_step *s = &p->steps[slot];
	int32_t ctr = (int32_t)sattr_ctl(s, "counter", -1);
	uint32_t n = 0;
	for (uint32_t j = 0; j < n0; j++) live[j] = ctr < 0 || (int32_t)j < ctr;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *q = &p->steps[i];
		if (q->kind == SK_STEP_OP && q->op == SKOP_RESULT && q->operands[0] == slot && q->iv[0] >= 0 && (uint64_t)q->iv[0] < n0) {
			live[q->iv[0]] = true;
			if (ctr >= 0 && q->iv[0] > ctr) live[ctr] = true;
		}
	}
	for (uint32_t j = 0; j < n0; j++) n += live[j];
	return n;
}

static bool tr_ctl(T *c, int slot, const sk_step *s)
{
	const sk_program *bp = s->body;
	uint32_t nin = s->noperands;
	bool ok = true;

	if (!bp) { fail(c, "%s without its body", s->op_name); return false; }
	if (s->op == SKOP_COND) {
		uint32_t no = (uint32_t)sattr_ctl(s, "nout", 0);
		V *in = ecalloc(nin + 1, sizeof(V)), *out = ecalloc(2 * no + 1, sizeof(V));
		bool *want = ecalloc(2 * no + 1, 1);
		const sk_step **ost = ecalloc(no + 1, sizeof(sk_step *));
		const char **res = ecalloc(no + 1, sizeof(char *));
		pb g[2];
		for (uint32_t k = 0; k + 1 < nin; k++) in[k] = OPV(1 + k);
		for (uint32_t k = 0; k < no; k++) ost[k] = &bp->steps[bp->outputs[k]];
		for (int br = 0; br < 2 && ok; br++) {
			pb nodes, inits;
			pb_init(&nodes); pb_init(&inits);
			for (uint32_t k = 0; k < 2 * no; k++) want[k] = (k < no) == (br == 0);
			ok = body_into(c, &nodes, &inits, bp, in, nin - 1, want, out);
			if (ok) graph_proto(c, &g[br], br ? "else" : "then", &nodes, &inits, NULL, NULL, NULL, 0, out + br * no, ost, no);
			else pb_init(&g[br]);
			pb_free(&nodes); pb_free(&inits);
		}
		if (ok) {
			const char *pr = OPV(0).name;
			A at[2] = { { .name = "then_branch", .kind = 6, .traw = g[0].p, .tlen = g[0].n }, { .name = "else_branch", .kind = 6, .traw = g[1].p, .tlen = g[1].n } };
			for (uint32_t k = 0; k < no; k++) res[k] = nm(c, "if");
			node_multi(c, "If", 1, &pr, no, res, at, 2);
			set_results(c, slot, res, no);   /* (copies the list) */
		}
		pb_free(&g[0]); pb_free(&g[1]);
		efree(in); efree(out); efree(want); efree(ost); efree(res);
		return ok;
	}
	/* a while_loop */
	uint32_t n0 = (uint32_t)sattr_ctl(s, "ncarry", 0), nf = nin - n0, nl;
	int64_t mt = sattr_ctl(s, "max_trips", -1);
	bool *live = ecalloc(n0 + 1, 1), *want = ecalloc(bp->noutputs + 1, 1);
	V *in = ecalloc(n0 + nf + 1, sizeof(V)), *out = ecalloc(bp->noutputs + 1, sizeof(V)), *bo = ecalloc(n0 + 2, sizeof(V));
	const char **fn = ecalloc(n0 + 3, sizeof(char *)), **ins = ecalloc(n0 + 3, sizeof(char *)), **res = ecalloc(n0 + 1, sizeof(char *)), **lres = ecalloc(n0 + 1, sizeof(char *));
	int *fdt = ecalloc(n0 + 3, sizeof(int));
	const sk_step **fst = ecalloc(n0 + 3, sizeof(sk_step *)), **ost = ecalloc(n0 + 2, sizeof(sk_step *));
	static const sk_step scalar_i64 = { .kind = SK_STEP_INPUT, .dtype = SK_INT64, .ndim = 0 }, scalar_bool = { .kind = SK_STEP_INPUT, .dtype = SK_BOOL, .ndim = 0 };
	pb nodes, inits, g;

	pb_init(&nodes); pb_init(&inits); pb_init(&g);
	nl = loop_live(c->p, slot, live, n0);
	/* the first predicate, outside */
	for (uint32_t k = 0; k < n0 + nf; k++) in[k] = OPV(k);
	want[0] = true;
	ok = body_into(c, &c->nodes, &c->inits, bp, in, n0 + nf, want, out);
	ins[0] = mt > 0 ? k_scalar(c, SK_INT64, mt, 0) : "";
	ins[1] = ok ? out[0].name : "";
	/* the body: (iteration, condition, the live carries) -> (condition, the next carries) */
	fn[0] = nm(c, "it"); fdt[0] = SK_INT64; fst[0] = &scalar_i64;
	fn[1] = nm(c, "cn"); fdt[1] = SK_BOOL; fst[1] = &scalar_bool;
	{
		uint32_t q = 2;
		for (uint32_t j = 0; j < n0; j++) {
			if (!live[j]) { memset(&in[j], 0, sizeof in[j]); continue; }
			ins[q] = OPV(j).name;
			fn[q] = nm(c, "lv"); fdt[q] = c->p->steps[s->operands[j]].dtype; fst[q] = &c->p->steps[s->operands[j]];
			in[j] = mk(fn[q], fdt[q]);
			q++;
		}
	}
	memset(want, 0, bp->noutputs);
	for (uint32_t j = 0; j < n0; j++) want[1 + j] = live[j];
	if (ok) ok = body_into(c, &nodes, &inits, bp, in, n0 + nf, want, out);
	if (ok) {   /* the condition of the next carries */
		V *in2 = ecalloc(n0 + nf + 1, sizeof(V)), *out2 = ecalloc(bp->noutputs + 1, sizeof(V));
		memcpy(in2, in, (n0 + nf) * sizeof(V));
		for (uint32_t j = 0; j < n0; j++) if (live[j]) in2[j] = out[1 + j];
		memset(want, 0, bp->noutputs);   /* (want has an entry per output of the body: only the predicate) */
		want[0] = true;
		ok = body_into(c, &nodes, &inits, bp, in2, n0 + nf, want, out2);
		bo[0] = out2[0];
		efree(in2); efree(out2);
	}
	if (ok) {
		uint32_t q = 1;
		ost[0] = &scalar_bool;
		for (uint32_t j = 0; j < n0; j++) if (live[j]) { bo[q] = out[1 + j]; ost[q] = &bp->steps[bp->outputs[1 + j]]; q++; }
		graph_proto(c, &g, "body", &nodes, &inits, fn, fdt, fst, 2 + nl, bo, ost, 1 + nl);
		A at = { .name = "body", .kind = 6, .traw = g.p, .tlen = g.n };
		for (uint32_t k = 0; k < nl; k++) lres[k] = nm(c, "lp");
		node_multi(c, "Loop", 2 + nl, ins, nl, lres, &at, 1);
		q = 0;
		for (uint32_t j = 0; j < n0; j++) res[j] = live[j] ? lres[q++] : "";
		set_results(c, slot, res, n0);
	}
	pb_free(&nodes); pb_free(&inits); pb_free(&g);
	efree(live); efree(want); efree(in); efree(out); efree(bo); efree(fn); efree(ins); efree(lres); efree(fdt); efree(fst); efree(ost); efree(res);
	return ok;
}

static bool tr_step_inner(T *c, int slot, const sk_step *s)
{
	int out = s->dtype;
	V r = { NULL, out };

	if (s->op == SKOP_WHILE_LOOP || s->op == SKOP_COND) return tr_ctl(c, slot, s);
	if (SKOP_IS_NAMED(s->op)) return tr_named(c, slot, s);
	switch (s->op) {
	case SKOP_RESHAPE: {
		V x = OPV(0);

		r.name = n2a(c, "Reshape", x.name, dims_tensor(c, s, 0, s->niv, x.name), AI("allowzero", 1));
		break;
	}
	case SKOP_PERMUTE_DIMS: r.name = n1a(c, "Transpose", OPV(0).name, AINTS("perm", s->iv, s->niv)); break;
	case SKOP_BROADCAST_TO: r.name = n2(c, "Expand", OPV(0).name, dims_tensor(c, s, 0, s->niv, OPV(0).name)); break;
	case SKOP_CONTIGUOUS: r.name = n1(c, "Identity", OPV(0).name); break;
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: {
		/* ONNX TopK on Float32, Float64 or Int64 (the other types are converted; the values are converted back). A NaN is replaced by +inf for the ordering (it must sort as the greatest: where a slice
		 * holds both a NaN and an +inf, they are ordered by position), and the values are read back from the original by position, so that NaNs and signed zeros survive. */
		int64_t k = s->iv[0], ax = s->iv[1], largest = s->iv[2];
		V x = OPV(0);
		int w = x.dt == SK_FLOAT64 ? SK_FLOAT64 : is_float(x.dt) ? SK_FLOAT32 : SK_INT64;
		V xw = cv(c, x, w);
		uint32_t m;
		const char *vals = NULL, *idx = NULL;

		for (m = 0; m < c->ntopk; m++) if (c->topk[m].src == s->operands[0] && c->topk[m].k == k && c->topk[m].axis == ax && c->topk[m].largest == largest) break;
		if (m == c->ntopk) {
			const char *key = is_float(x.dt) ? n3(c, "Where", n1(c, "IsNaN", xw.name), k_scalar(c, w, 0, INFINITY), xw.name) : xw.name;
			const char *in[2] = { key, k_i64s(c, &k, 1) };
			A at[3] = { AI("axis", ax), AI("largest", largest), AI("sorted", 1) };

			if (m == 16) { fail(c, "more than 16 different topk() operations in one model"); return false; }
			node_2out(c, "TopK", 2, in, at, 3, &vals, &idx);
			if (is_float(x.dt)) vals = n2a(c, "GatherElements", xw.name, idx, AI("axis", ax));
			c->topk[m].src = s->operands[0]; c->topk[m].k = k; c->topk[m].axis = ax; c->topk[m].largest = largest; c->topk[m].values = vals; c->topk[m].indices = idx;
			c->ntopk++;
		}
		if (s->op == SKOP_TOPK_INDICES) { r.name = c->topk[m].indices; break; }
		r = cv(c, mk(c->topk[m].values, w), s->dtype);
		if (r.name == c->topk[m].values) r.name = n1(c, "Identity", r.name);
		break;
	}
	case SKOP_SHAPE_OF: r.name = shape_of(c, OPV(0).name); break;
	case SKOP_DIM: r.name = n2a(c, "Gather", shape_of(c, OPV(0).name), k_scalar(c, SK_INT64, s->iv[0], 0), AI("axis", 0)); break;
	case SKOP_SLICE: {
		uint32_t na = s->niv / 4;
		const char *st[SK_MAX_NDIM], *en[SK_MAX_NDIM];
		int64_t axes[SK_MAX_NDIM], steps[SK_MAX_NDIM];

		for (uint32_t i = 0; i < na; i++) {
			int64_t flags = s->iv[4 * i + 3], step = s->iv[4 * i + 2];
			int ds = (int)((flags >> 8) & 0xff), de = (int)((flags >> 16) & 0xff);

			axes[i] = i;
			steps[i] = step;
			if (ds) st[i] = dim_vec(c, OPV(ds));
			else st[i] = k_i64(c, (flags & 1) ? (step > 0 ? 0 : INT64_MAX) : s->iv[4 * i]);
			if (de) en[i] = dim_vec(c, OPV(de));
			else en[i] = k_i64(c, (flags & 2) ? (step > 0 ? INT64_MAX : -INT64_MAX) : s->iv[4 * i + 1]);
		}
		if (na == 0) { r.name = n1(c, "Identity", OPV(0).name); break; }
		r.name = node(c, "Slice", 5, (const char *[]){ OPV(0).name, concat(c, st, na), concat(c, en, na), k_i64s(c, axes, na), k_i64s(c, steps, na) }, NULL, 0);
		break;
	}
	case SKOP_FLIP: {
		int64_t axes[SK_MAX_NDIM], starts[SK_MAX_NDIM], ends[SK_MAX_NDIM], steps[SK_MAX_NDIM];

		if (s->niv == 0) { r.name = n1(c, "Identity", OPV(0).name); break; }
		for (uint32_t i = 0; i < s->niv; i++) { axes[i] = s->iv[i]; starts[i] = -1; ends[i] = -INT64_MAX; steps[i] = -1; }
		r.name = node(c, "Slice", 5, (const char *[]){ OPV(0).name, k_i64s(c, starts, s->niv), k_i64s(c, ends, s->niv), k_i64s(c, axes, s->niv), k_i64s(c, steps, s->niv) }, NULL, 0);
		break;
	}
	case SKOP_PAD: {
		V x = OPV(0);
		int kd = kw(x.dt), n = (int)(s->niv - 1) / 2;
		V xk = cv(c, x, kd);
		int64_t pads[2 * SK_MAX_NDIM];
		int64_t vi = s->iv[s->niv - 1];
		const char *padded;

		if (n == 0) { r.name = n1(c, "Identity", x.name); break; }
		for (int i = 0; i < n; i++) { pads[i] = s->iv[2 * i]; pads[n + i] = s->iv[2 * i + 1]; }
		padded = node(c, "Pad", 3, (const char *[]){ xk.name, k_i64s(c, pads, 2 * n), k_scalar(c, kd, vi, s->fv) }, &AS("mode", "constant"), 1);
		r = cv(c, mk(padded, kd), out);
		break;
	}
	case SKOP_UPDATE_SLICE: {
		V x = OPV(0), v = OPV(1);
		int nd = s->niv / 2, kd = kw(x.dt);
		const char *starts[SK_MAX_NDIM] = { 0 }, *xs = shape_of(c, x.name), *vs = shape_of(c, v.name), *pads, *endp, *vp, *mask, *vk;

		for (int i = 0; i < nd; i++) starts[i] = s->iv[2 * i + 1] ? dim_vec(c, OPV(s->iv[2 * i + 1])) : k_i64(c, s->iv[2 * i]);
		{
			const char *st = concat(c, starts, nd);

			endp = n2(c, "Sub", n2(c, "Sub", xs, vs), st);
			pads = concat(c, (const char *[]){ st, endp }, 2);
		}
		if (nd > 0) {   /* the region must lie inside the tensor: a check output, the backend raises the ValueError */
			const char *st = concat(c, starts, nd), *zero64 = k_scalar(c, SK_INT64, 0, 0);
			const char *ge = n2(c, "GreaterOrEqual", st, zero64), *le = n2(c, "LessOrEqual", n2(c, "Add", st, vs), xs);
			const char *both = n1a(c, "Cast", n2(c, "And", ge, le), AI("to", OT_INT32));
			const char *mn = n1a(c, "ReduceMin", both, AI("keepdims", 0));

			add_check(c, n1a(c, "Cast", mn, AI("to", OT_BOOL)), "update_slice(): the region does not fit the tensor");
		}
		vk = cv(c, v, kd).name;
		vp = node(c, "Pad", 3, (const char *[]){ vk, pads, k_scalar(c, kd, 0, 0) }, &AS("mode", "constant"), 1);
		{
			uint8_t one = 1, zero = 0;
			A val = { .name = "value", .kind = 5, .tdt = OT_UINT8, .traw = &one, .tlen = 1 };
			const char *ones = node(c, "ConstantOfShape", 1, &vs, &val, 1);

			mask = n1a(c, "Cast", node(c, "Pad", 3, (const char *[]){ ones, pads, tensor_init(c, SK_UINT8, NULL, 0, &zero, 1) }, &AS("mode", "constant"), 1), AI("to", OT_BOOL));
		}
		r = cv(c, mk(n3(c, "Where", mask, vp, cv(c, x, kd).name), kd), out);
		break;
	}
	case SKOP_NEG: {
		int w = wk(out);
		V x = to_work(c, OPV(0), out);

		r = cv(c, mk(n1(c, "Neg", x.name), w), out);
		break;
	}
	case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_RECIPROCAL:
	case SKOP_COS: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID: {
		int w = wk(out);
		V x = to_work(c, OPV(0), out);
		const char *op = s->op == SKOP_EXP ? "Exp" : s->op == SKOP_LOG ? "Log" : s->op == SKOP_SQRT ? "Sqrt" : s->op == SKOP_SIN ? "Sin"
			: s->op == SKOP_COS ? "Cos" : s->op == SKOP_TANH ? "Tanh" : s->op == SKOP_ERF ? "Erf" : s->op == SKOP_SIGMOID ? "Sigmoid" : "Reciprocal";

		r = cv(c, mk(n1(c, op, x.name), w), out);
		break;
	}
	case SKOP_CONCAT: {
		const char **parts = safe_emalloc(s->noperands, sizeof(char *), 0);

		for (uint32_t j = 0; j < s->noperands; j++) parts[j] = to_work(c, OPV(j), out).name;
		{   /* ONNX Runtime skips empty operands without comparing shapes: where a dimension is not known, the other dimensions are checked when running */
			bool unknown = false;
			int nd = c->p->steps[s->operands[0]].ndim;

			for (uint32_t j = 0; j < s->noperands && nd > 0; j++) {
				const sk_step *o = &c->p->steps[s->operands[j]];

				for (int d = 0; d < nd; d++) if (d != s->iv[0] && (o->ndim != nd || o->dims[d] < 0)) unknown = true;
			}
			if (unknown && s->noperands > 1) {
				int64_t mask[SK_MAX_NDIM];
				const char *m, *s0, *ok = NULL;

				for (int d = 0; d < nd; d++) mask[d] = d == s->iv[0] ? 0 : 1;
				m = k_i64s(c, mask, (uint32_t)nd);
				s0 = n2(c, "Mul", shape_of(c, parts[0]), m);
				for (uint32_t j = 1; j < s->noperands; j++) {
					const char *eq = n2(c, "Equal", n2(c, "Mul", shape_of(c, parts[j]), m), s0);
					const char *all = n1a(c, "Cast", n1a(c, "ReduceMin", n1a(c, "Cast", eq, AI("to", OT_INT32)), AI("keepdims", 0)), AI("to", OT_BOOL));

					ok = ok ? n2(c, "And", ok, all) : all;
				}
				add_check(c, ok, "concat(): the dimensions other than the axis must agree");
			}
		}
		r = cv(c, mk(node(c, "Concat", s->noperands, parts, &AI("axis", s->iv[0]), 1), wk(out)), out);
		efree(parts);
		break;
	}
	case SKOP_ADD: r = tr_arith(c, "Add", OPV(0), OPV(1), out); break;
	case SKOP_SUB: r = tr_arith(c, "Sub", OPV(0), OPV(1), out); break;
	case SKOP_MUL: r = tr_arith(c, "Mul", OPV(0), OPV(1), out); break;
	case SKOP_DIV: r = tr_arith(c, "Div", OPV(0), OPV(1), out); break;
	case SKOP_POW: r = tr_arith(c, "Pow", OPV(0), OPV(1), out); break;
	case SKOP_MAXIMUM: {
		int w = wk(out);
		V x = to_work(c, OPV(0), out), y = to_work(c, OPV(1), out);
		const char *m;

		if (is_float(w)) {
			const char *nan = n2(c, "Or", n1(c, "IsNaN", x.name), n1(c, "IsNaN", y.name));

			m = n3(c, "Where", nan, k_scalar(c, w, 0, NAN), n2(c, "Max", x.name, y.name));
		} else {   /* ONNX Runtime's Max and Min for Int64 compare wrongly values from 2^31 to 2^32 */
			m = n3(c, "Where", n2(c, "Less", x.name, y.name), y.name, x.name);
		}
		r = cv(c, mk(m, w), out);
		break;
	}
	case SKOP_LESS: case SKOP_EQUAL: {
		int cdt = ow_promote(OPV(0).dt, OPV(1).dt);
		V x = to_work(c, OPV(0), cdt), y = to_work(c, OPV(1), cdt);

		r.name = n2(c, s->op == SKOP_LESS ? "Less" : "Equal", x.name, y.name);
		break;
	}
	case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: r = tr_fdr(c, s->op, OPV(0), OPV(1), out); break;
	case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: {
		const char *lo = s->op == SKOP_BITWISE_AND ? "And" : s->op == SKOP_BITWISE_OR ? "Or" : "Xor";
		const char *bw = s->op == SKOP_BITWISE_AND ? "BitwiseAnd" : s->op == SKOP_BITWISE_OR ? "BitwiseOr" : "BitwiseXor";

		if (out == SK_BOOL) {
			r.name = n2(c, lo, cv(c, OPV(0), SK_BOOL).name, cv(c, OPV(1), SK_BOOL).name);
		} else {
			r = cv(c, mk(n2(c, bw, cv(c, OPV(0), SK_INT64).name, cv(c, OPV(1), SK_INT64).name), SK_INT64), out);
		}
		break;
	}
	case SKOP_WHERE: {
		int kd = kw(out);
		V a = cv(c, cv(c, OPV(1), out), kd), b = cv(c, cv(c, OPV(2), out), kd);

		r = cv(c, mk(n3(c, "Where", OPV(0).name, a.name, b.name), kd), out);
		break;
	}
	case SKOP_CAST: {
		V x = OPV(0);

		/* float -> integer narrower than 64 bits: through Int64, so that the result wraps like the reference backend (ONNX Runtime saturates or is undefined) */
		if (is_float(x.dt) && is_int(out) && out != SK_INT64) {
			x = cv(c, x, SK_INT64);
			if (out != SK_UINT64) {   /* the mask keeps ONNX Runtime from fusing the two casts into one saturating conversion */
				x = mk(n2(c, "BitwiseAnd", x.name, k_scalar(c, SK_INT64, (int64_t)((1ull << ow_dt_bits(out)) - 1), 0)), SK_INT64);
			}
		}
		r = cv(c, x, out);
		if (r.name == x.name) r.name = n1(c, "Identity", x.name);
		break;
	}
	case SKOP_SUM: case SKOP_PROD: case SKOP_MAX: return tr_reduce(c, slot, s);
	case SKOP_MATMUL: {
		int w = wk(out);
		V x = to_work(c, OPV(0), out), y = to_work(c, OPV(1), out);

		r = cv(c, mk(n2(c, "MatMul", x.name, y.name), w), out);
		break;
	}
	case SKOP_TAKE: {
		V idx = OPV(1);

		if (idx.dt != SK_INT32 && idx.dt != SK_INT64) idx = cv(c, idx, SK_INT64);
		r.name = n2a(c, "Gather", OPV(0).name, idx.name, AI("axis", s->iv[0]));
		break;
	}
	case SKOP_SCATTER_ADD: {
		V x = OPV(0), idx = cv(c, OPV(1), SK_INT64), upd = OPV(2);
		int64_t ax = s->iv[0];
		int nd = c->p->steps[s->operands[0]].ndim, rid = c->p->steps[s->operands[1]].ndim;
		int w = x.dt == SK_UINT64 ? SK_INT64 : wk(x.dt);
		V xw, uw;
		const char *us, *head, *tail, *total, *uflat, *iflat, *ir, *ie, *parts[3];
		int64_t ones[SK_MAX_NDIM];

		if (ax < 0) ax += nd;
		xw = out == SK_UINT64 ? cv(c, x, w) : to_work(c, x, out);   /* the operands are brought to the dtype of the result first (a Float16 result rounds its updates) */
		uw = out == SK_UINT64 ? cv(c, upd, w) : to_work(c, upd, out);
		us = shape_of(c, uw.name);
		head = node(c, "Slice", 4, (const char *[]){ us, k_i64(c, 0), k_i64(c, ax), k_i64(c, 0) }, NULL, 0);
		tail = node(c, "Slice", 4, (const char *[]){ us, k_i64(c, ax + rid), k_i64(c, INT64_MAX), k_i64(c, 0) }, NULL, 0);
		total = node(c, "ReduceProd", 1, (const char *[]){ shape_of(c, idx.name) }, &AI("keepdims", 1), 1);
		parts[0] = head; parts[1] = total; parts[2] = tail;
		uflat = n2a(c, "Reshape", uw.name, node(c, "Concat", 3, parts, &AI("axis", 0), 1), AI("allowzero", 1));
		iflat = n2(c, "Reshape", idx.name, total);
		for (int i = 0; i < SK_MAX_NDIM; i++) ones[i] = 1;
		parts[0] = k_i64s(c, ones, (uint32_t)ax); parts[1] = total; parts[2] = k_i64s(c, ones, (uint32_t)(nd - 1 - ax));
		ir = n2(c, "Reshape", iflat, node(c, "Concat", 3, parts, &AI("axis", 0), 1));
		ie = n2(c, "Expand", ir, shape_of(c, uflat));
		{
			A at[2] = { AI("axis", ax), AS("reduction", "add") };

			r = cv(c, mk(node(c, "ScatterElements", 3, (const char *[]){ xw.name, ie, uflat }, at, 2), w), out);
		}
		break;
	}
	case SKOP_FULL: {
		uint8_t buf[16];
		size_t n = scalar_bytes(out, s->iv[s->niv - 1], s->fv, buf);
		A val = { .name = "value", .kind = 5, .tdt = ow_onnx_type(out), .traw = buf, .tlen = n };
		const char *shp = s->niv - 1 == 0 ? k_i64s(c, NULL, 0) : dims_tensor(c, s, 0, s->niv - 1, NULL);

		r.name = node(c, "ConstantOfShape", 1, &shp, &val, 1);
		break;
	}
	case SKOP_ARANGE: {
		bool is_f = s->iv[3];
		uint32_t mask = (uint32_t)s->iv[5], next = 0;
		int w = is_f ? SK_FLOAT64 : SK_INT64;
		const char *b[3];

		for (int k = 0; k < 3; k++) {
			if (mask & (1u << k)) {
				V d = cv(c, c->val[s->operands[next++]], w);

				b[k] = d.name;
			} else if (is_f) {
				double d;

				memcpy(&d, &s->iv[k], 8);
				b[k] = k_scalar(c, w, 0, d);
			} else {
				b[k] = k_scalar(c, w, s->iv[k], 0);
			}
		}
		r = cv(c, mk(n3(c, "Range", b[0], b[1], b[2]), w), out);
		break;
	}
	case SKOP_EXTERNAL: {   /* an ONNX node of the imported model, emitted again as it was */
		ow_node nodev, *nd = &nodev;
		const char **ins, **outs;
		bool *used;
		uint32_t k = 0;
		pb n;

		if (!ow_node_of(s, nd)) { fail(c, "'%s' is an external node of another backend", s->name ? s->name : "external"); return false; }
		ins = safe_emalloc(nd->nin ? nd->nin : 1, sizeof(char *), 0);
		outs = safe_emalloc(nd->nout ? nd->nout : 1, sizeof(char *), 0);
		used = ecalloc(nd->nout ? nd->nout : 1, 1);
		for (uint32_t i = 0; i < nd->nin; i++) ins[i] = nd->present[i] ? OPV(k++).name : "";
		for (uint32_t j = 0; j < c->p->nsteps; j++) {   /* results that nothing asks for are left out: some are optional and expensive */
			const sk_step *o = &c->p->steps[j];

			if (o->kind == SK_STEP_OP && o->op == SKOP_RESULT && o->operands[0] == slot && (uint32_t)o->iv[0] < nd->nout) used[o->iv[0]] = true;
		}
		c->extout[slot] = safe_emalloc(nd->nout ? nd->nout : 1, sizeof(char *), 0);
		c->extn[slot] = nd->nout;
		for (uint32_t i = 0; i < nd->nout; i++) {
			c->extout[slot][i] = used[i] ? nm(c, "x") : "";
			outs[i] = c->extout[slot][i];
		}
		pb_init(&n);
		ow_node_emit(nd, ins, outs, nm(c, "node"), &n);
		pb_msg(&c->nodes, 1, &n);
		pb_free(&n);
		if (nd->domain[0]) {
			bool known = false;

			for (uint32_t i = 0; i < c->ndomains; i++) if (!strcmp(c->domain[i], nd->domain)) known = true;
			if (!known && c->ndomains < 8) { c->domain[c->ndomains] = own(c, nd->domain); c->domain_version[c->ndomains++] = nd->opset; }
		}
		efree(ins); efree(outs); efree(used);
		c->val[slot] = r;
		return true;
	}
	case SKOP_RESULT: {
		int32_t es = s->operands[0];
		uint32_t k = (uint32_t)s->iv[0];

		if (!c->extout[es] || k >= c->extn[es] || !c->extout[es][k][0]) { fail(c, "the result %u of %s is not available", k, c->p->steps[es].op_name); return false; }
		r.name = c->extout[es][k];
		if (c->nvi < 256) { c->vi_name[c->nvi] = r.name; c->vi_step[c->nvi++] = slot; }
		break;
	}
	default:
		fail(c, "operation %d is not translated", s->op);
		return false;
	}
	c->val[slot] = r;
	return !c->failed;
}

/* ---- support check --------------------------------------------------------------------------------------------------- */

bool ow_step_supported(const sk_program *p, uint32_t i, char *why, size_t whylen)
{
	const sk_step *s = &p->steps[i];
	bool arith;

#define NO(...) do { snprintf(why, whylen, __VA_ARGS__); return false; } while (0)
	if (s->kind != SK_STEP_OP) {
		for (int a = 0; a < s->ndim; a++) if (s->dims[a] == 0) NO("a tensor with a zero-length dimension (the reference backend defines those)");
		if (s->kind == SK_STEP_PARAM && (s->dtype == SK_UINT4 || s->dtype == SK_INT4)) return true;   /* a 4-bit weight: only matmul_nbits can use it (checked when translating) */
		if (!ow_onnx_type(s->dtype)) NO("input of dtype %s has no ONNX Runtime kernels", ow_dt_name(s->dtype));
		return true;
	}
	if (s->op == SKOP_WHILE_LOOP || s->op == SKOP_COND) {   /* an ONNX Loop or If: every step of the body written */
		const sk_program *bp = s->body;
		if (!bp) NO("%s without its body", s->op_name);
		for (uint32_t k = 0; k < bp->nsteps; k++) if (!ow_step_supported(bp, k, why, whylen)) return false;
		return true;
	}
	if (s->op == SKOP_EXTERNAL || SKOP_IS_NAMED(s->op)) {   /* only claimed ones reach the writer (the rest are decomposed) */
		if (!ow_claims(p, i, true, why, whylen)) return false;
		if (SKOP_IS_NAMED(s->op) && s->op != SKOP_MATMUL_NBITS && s->op != SKOP_GATED_DELTA_RULE && !ow_onnx_type(s->dtype < 0 ? SK_FLOAT32 : s->dtype)) NO("%s of dtype %s", s->op_name, ow_dt_name(s->dtype));
		return true;
	}
	if (s->op == SKOP_RESULT) return ow_onnx_type(s->dtype) != 0 || (snprintf(why, whylen, "model output of dtype %d", s->dtype), false);
	if (s->op == SKOP_CONSTANT) {
		if (s->dtype < 0) NO("a scalar whose dtype is not known yet");
		if (!ow_onnx_type(s->dtype)) NO("scalar of dtype %s", ow_dt_name(s->dtype));
		return true;
	}
	if (!ow_onnx_type(s->dtype)) NO("%s of dtype %s has no ONNX Runtime kernels", "an operation", ow_dt_name(s->dtype));
	for (int a = 0; a < s->ndim; a++) if (s->dims[a] == 0) NO("a tensor with a zero-length dimension (the reference backend defines those)");
	for (uint32_t j = 0; j < s->noperands; j++) {
		int dt = p->steps[s->operands[j]].dtype;

		if (!ow_onnx_type(dt)) NO("an operand of dtype %s has no ONNX Runtime kernels", ow_dt_name(dt));
	}
	arith = true;
	switch (s->op) {
	case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_PAD: case SKOP_FLIP:
	case SKOP_UPDATE_SLICE: case SKOP_CONTIGUOUS: case SKOP_TAKE: case SKOP_FULL: case SKOP_SHAPE_OF: case SKOP_DIM:
	case SKOP_CAST: case SKOP_SCATTER_ADD: case SKOP_WHERE:
		arith = false;
		break;
	}
	if (s->op == SKOP_BITWISE_LEFT_SHIFT || s->op == SKOP_BITWISE_RIGHT_SHIFT) NO("shifts (ONNX leaves the result for shifts of at least the bit width undefined)");
	if (s->op == SKOP_ERF && s->dtype == SK_FLOAT64) NO("Erf of Float64 (ONNX Runtime has no double kernel)");
	if (s->op == SKOP_POW && is_int(s->dtype)) NO("integer pow (a negative exponent must be an error)");
	if (s->op == SKOP_ARANGE && !ow_onnx_type(s->dtype)) NO("arange of this dtype");
	if (arith) {
		for (uint32_t j = 0; j < s->noperands; j++) if (p->steps[s->operands[j]].dtype == SK_UINT64) NO("UInt64 arithmetic");
		if (s->dtype == SK_UINT64 && s->op != SKOP_SUM && s->op != SKOP_PROD && s->op != SKOP_ARANGE) NO("UInt64 arithmetic");
	}
	if (s->op == SKOP_SCATTER_ADD && (p->steps[s->operands[0]].ndim < 0 || p->steps[s->operands[1]].ndim < 0)) NO("scatter_add of tensors of unknown rank");
	if (s->op == SKOP_SLICE) {
		for (uint32_t i = 0; i < s->niv / 4; i++) {
			int64_t flags = s->iv[4 * i + 3];

			/* ONNX clamps a negative start below -dim to 0, Python (and the reference) to -1: an empty result */
			if (s->iv[4 * i + 2] < 0 && !(flags & 1) && (((flags >> 8) & 0xff) || s->iv[4 * i] < 0)) NO("slice with a negative step and a negative or run-time start");
		}
	}
	if (s->op == SKOP_MAX && (p->steps[s->operands[0]].dtype == SK_UINT64 || p->steps[s->operands[0]].dtype == SK_INT64)) NO("64-bit integer max (ONNX Runtime compares wrongly)");
	if (s->op == SKOP_PROD && is_int(p->steps[s->operands[0]].dtype)) NO("integer prod (an overflow must wrap, ONNX Runtime saturates)");
	return true;
#undef NO
}

/* ---- a segment -------------------------------------------------------------------------------------------------------- */

void ow_model_free(ow_model *m)
{
	for (uint32_t i = 0; i < m->next; i++) efree(m->ext[i].name);
	if (m->ext) efree(m->ext);
	for (uint32_t i = 0; i < m->nfiles; i++) efree(m->files[i]);
	if (m->files) efree(m->files);
	if (m->model) free(m->model);
	if (m->in_slot) efree(m->in_slot);
	if (m->out_slot) efree(m->out_slot);
	for (uint32_t i = 0; i < m->nin; i++) efree(m->in_name[i]);
	for (uint32_t i = 0; i < m->nout; i++) efree(m->out_name[i]);
	for (uint32_t i = 0; i < m->nchk; i++) efree(m->chk_name[i]);
	if (m->chk_name) efree(m->chk_name);
	if (m->chk_msg) efree(m->chk_msg);
	if (m->in_name) efree(m->in_name);
	if (m->out_name) efree(m->out_name);
	memset(m, 0, sizeof *m);
}

static void value_info(pb *out, int field, const char *name, int dt, const sk_step *shape_of_step)
{
	pb vi, ty, tt, sh;

	pb_init(&vi); pb_init(&ty); pb_init(&tt); pb_init(&sh);
	pb_str(&vi, 1, name);
	pb_int(&tt, 1, ow_onnx_type(dt));
	if (shape_of_step && shape_of_step->ndim >= 0) {
		for (int i = 0; i < shape_of_step->ndim; i++) {
			pb dim;
			char pn[48];

			pb_init(&dim);
			if (shape_of_step->dims[i] >= 0) pb_int(&dim, 1, shape_of_step->dims[i]);
			else { snprintf(pn, sizeof pn, "%s_d%d", name, i); pb_str(&dim, 2, pn); }
			pb_msg(&sh, 1, &dim);
			pb_free(&dim);
		}
		pb_msg(&tt, 2, &sh);   /* a 0-d tensor has an empty shape message */
	}
	pb_msg(&ty, 1, &tt);
	pb_msg(&vi, 2, &ty);
	pb_msg(out, field, &vi);
	pb_free(&vi); pb_free(&ty); pb_free(&tt); pb_free(&sh);
}

static bool ow_translate_inner(const sk_program *p, const ow_job *job, ow_model *out, char *err, size_t errlen);

bool ow_translate(const sk_program *p, const ow_job *job, ow_model *out, char *err, size_t errlen)
{
	bool r;

	g_half_native = job->half_native;
	g_cuda_kernels = job->cuda_kernels;
	g_portable = job->portable;
	r = ow_translate_inner(p, job, out, err, errlen);
	g_half_native = g_cuda_kernels = g_portable = false;
	return r;
}

static bool ow_translate_inner(const sk_program *p, const ow_job *job, ow_model *out, char *err, size_t errlen)
{
	T c;
	bool *defined = ecalloc(p->nsteps ? p->nsteps : 1, 1), *is_in = ecalloc(p->nsteps ? p->nsteps : 1, 1);
	pb graph, model, opset;
	bool ok = true;
	uint32_t k;
	const int32_t *steps = job->steps;
	uint32_t n = job->n;

	memset(&c, 0, sizeof c);
	c.p = p; c.err = err; c.errlen = errlen;
	c.val = ecalloc(p->nsteps ? p->nsteps : 1, sizeof(V));
	c.extout = ecalloc(p->nsteps ? p->nsteps : 1, sizeof(char **));
	c.extn = ecalloc(p->nsteps ? p->nsteps : 1, sizeof(uint32_t));
	c.defined = defined;
	pb_init(&c.nodes); pb_init(&c.inits);
	memset(out, 0, sizeof *out);
	for (k = 0; k < n; k++) defined[steps[k]] = true;
	{   /* a weight that only matmul_nbits steps read, all with one block shape: declared in that shape */
		uint32_t *uses = uses_of(p, job->out_slots, job->nout), *mnbu = ecalloc(p->nsteps ? p->nsteps : 1, sizeof(uint32_t));

		c.bdecl = ecalloc(p->nsteps ? p->nsteps : 1, sizeof *c.bdecl);
		for (k = 0; k < p->nsteps; k++) {
			const sk_step *t = &p->steps[k];
			int64_t bsz, d[3];
			int32_t b;

			if (!op_is(p, (int32_t)k, SKOP_MATMUL_NBITS) || t->noperands < 3) continue;
			b = t->operands[1];
			bsz = cattr_int(t, "block_size", 32);
			d[0] = cattr_int(t, "N", 0); d[1] = bsz ? cattr_int(t, "K", 0) / bsz : 0; d[2] = bsz / 2;
			if (mnbu[b]++ == 0) memcpy(c.bdecl[b], d, sizeof d);
			else if (memcmp(c.bdecl[b], d, sizeof d)) c.bdecl[b][0] = -1;
		}
		for (k = 0; k < p->nsteps; k++) if (!mnbu[k] || mnbu[k] != uses[k] || defined[k] || c.bdecl[k][0] < 1 || c.bdecl[k][1] < 1 || c.bdecl[k][2] < 1) memset(c.bdecl[k], 0, sizeof c.bdecl[k]);
		efree(uses); efree(mnbu);
	}
	out->in_slot = safe_emalloc(p->nsteps ? p->nsteps : 1, sizeof(int32_t), 0);
	out->in_name = safe_emalloc(p->nsteps ? p->nsteps : 1, sizeof(char *), 0);
	/* the slots that the steps and the outputs use but the steps do not define: inputs (or initializers), in order of first use */
	for (k = 0; k < n + job->nout; k++) {
		uint32_t cnt;
		const int32_t *list;
		int32_t one;

		if (k < n) { cnt = p->steps[steps[k]].noperands; list = p->steps[steps[k]].operands; }
		else { one = job->out_slots[k - n]; cnt = 1; list = &one; }
		for (uint32_t j = 0; j < cnt; j++) {
			int32_t sl = list[j];
			char buf[32];
			const sk_step *st = &p->steps[sl];
			int cdt;
			const int64_t *cdims;
			int cnd;
			const void *craw;
			size_t clen;

			if (defined[sl] || is_in[sl]) continue;
			is_in[sl] = true;
			if (job->slot_names && job->slot_names[sl]) snprintf(buf, sizeof buf, "%s", job->slot_names[sl]); else snprintf(buf, sizeof buf, "_i%d", sl);
			int64_t bd[3];

			memcpy(bd, c.bdecl[sl], sizeof bd);
			memset(c.bdecl[sl], 0, sizeof bd);   /* (a graph input stays as it is declared) */
			if (job->consts && job->consts->get(job->consts->ctx, sl, &cdt, &cdims, &cnd, &craw, &clen)) {
				pb t;

				pb_init(&t);
				if (bd[0] && cdt == SK_UINT8 && (size_t)(bd[0] * bd[1] * bd[2]) == clen) {   /* in MatMulNBits's shape (bdecl) */
					memcpy(c.bdecl[sl], bd, sizeof bd);
					cdims = c.bdecl[sl]; cnd = 3;
				}
				for (int d = 0; d < cnd; d++) pb_int(&t, 1, cdims[d]);
				pb_int(&t, 2, ow_onnx_type(cdt));
				pb_str(&t, 8, buf);
				if (clen >= OW_EXT_MIN && !getenv("SKEIN_ONNXRUNTIME_NO_EXTERNAL")) {
					/* a large constant stays where it is: the model says "external data" and the session is given the memory, or (file_mode) the file */
					const char *kv[3][2] = { { "location", "buffers" }, { "offset", "0" }, { "length", NULL } };
					char lenbuf[24], offbuf[24], locbuf[24];
					ow_ext *e;
					bool in_blob = false;
					uint64_t boff = 0;

					out->file_mode = job->file_mode;
					if (job->file_mode) {
						const char *fp;
						uint64_t fo;

						if (job->consts->origin && job->consts->origin(job->consts->ctx, sl, &fp, &fo)) {
							uint32_t fi = 0;

							while (fi < out->nfiles && strcmp(out->files[fi], fp)) fi++;
							if (fi == out->nfiles) { out->files = safe_erealloc(out->files, out->nfiles + 1, sizeof(char *), 0); out->files[out->nfiles++] = estrdup(fp); }
							snprintf(locbuf, sizeof locbuf, "f%u", fi);
							snprintf(offbuf, sizeof offbuf, "%" PRIu64, fo);
						} else {
							boff = (out->blob_len + 63) & ~(size_t)63;
							out->blob_len = boff + clen;
							in_blob = true;
							snprintf(locbuf, sizeof locbuf, "%s", job->blob_name ? job->blob_name : "data.bin");
							snprintf(offbuf, sizeof offbuf, "%" PRIu64, boff);
						}
						kv[0][1] = locbuf;
						kv[1][1] = offbuf;
					}
					snprintf(lenbuf, sizeof lenbuf, "%zu", clen);
					kv[2][1] = lenbuf;
					for (int q = 0; q < 3; q++) {
						pb ent;

						pb_init(&ent);
						pb_str(&ent, 1, kv[q][0]);
						pb_str(&ent, 2, kv[q][1]);
						pb_msg(&t, 13, &ent);
						pb_free(&ent);
					}
					pb_int(&t, 14, 1);   /* data_location: EXTERNAL */
					out->ext = safe_erealloc(out->ext, out->next + 1, sizeof(ow_ext), 0);
					e = &out->ext[out->next++];
					memset(e, 0, sizeof *e);
					e->name = estrdup(buf);
					e->ptr = craw; e->len = clen; e->dtype = cdt; e->nd = cnd;
					e->in_blob = in_blob; e->blob_off = boff;
					for (int d = 0; d < cnd; d++) e->dims[d] = cdims[d];
				} else {
					pb_bytes(&t, 9, craw, clen);
				}
				pb_msg(&c.inits, 5, &t);
				pb_free(&t);
				c.val[sl] = mk(own(&c, buf), st->dtype);
				continue;
			}
			out->in_name[out->nin] = estrdup(buf);
			out->in_slot[out->nin++] = sl;
			c.val[sl] = mk(out->in_name[out->nin - 1], st->dtype);
		}
	}
	{   /* the steps in program order, a fusion as soon as everything it reads is there (its members may come before or after that point) */
		ow_fusion *fs = NULL;
		uint32_t nfs = 0, left = n;
		int32_t *grp = plan_fusions(p, defined, job->out_slots, job->nout, job->cuda_kernels, &fs, &nfs);
		bool *done = ecalloc(p->nsteps ? p->nsteps : 1, 1), *fdone = ecalloc(nfs ? nfs : 1, 1);

		c.grp = grp;
		c.done = done;
		while (left && ok) {
			uint32_t before = left;

			for (k = 0; k < n && ok; k++) {
				int32_t sl = steps[k];
				const sk_step *st = &p->steps[sl];
				bool ready = true;

				if (done[sl]) continue;
				if (grp[sl] >= 0) {
					const ow_fusion *f = &fs[grp[sl]];
					if (fdone[grp[sl]]) { done[sl] = true; continue; }
					for (uint32_t q = 0; q < f->n && ready; q++) {
						const sk_step *ms = &p->steps[f->m[q]];
						for (uint32_t j = 0; j < ms->noperands && ready; j++) {
							int32_t o = ms->operands[j];
							if (defined[o] && !done[o] && grp[o] != grp[sl]) ready = false;
						}
					}
					if (!ready) continue;
					ok = tr_fusion(&c, f);
					fdone[grp[sl]] = true;
					for (uint32_t q = 0; q < f->n; q++) done[f->m[q]] = true;
					continue;
				}
				for (uint32_t j = 0; j < st->noperands && ready; j++) if (defined[st->operands[j]] && !done[st->operands[j]]) ready = false;
				if (!ready) continue;
				ok = tr_step(&c, sl, st);
				done[sl] = true;
			}
			left = 0;
			for (k = 0; k < n; k++) if (!done[steps[k]]) left++;
			if (ok && left == before) { fail(&c, "the translation cannot order %u steps (a fusion that reads its own result?)", left); ok = false; }
		}
		efree(grp); efree(done); efree(fdone); if (fs) efree(fs);
		c.grp = NULL; c.done = NULL;
	}
	if (ok) {
		out->out_slot = safe_emalloc(job->nout ? job->nout : 1, sizeof(int32_t), 0);
		out->out_name = safe_emalloc(job->nout ? job->nout : 1, sizeof(char *), 0);
		for (k = 0; k < job->nout; k++) {
			int32_t sl = job->out_slots[k];
			pb nd;

			out->out_name[out->nout] = estrdup(job->out_names[k]);
			out->out_slot[out->nout++] = sl;
			pb_init(&nd);   /* an output is an Identity from the value, named as asked */
			pb_str(&nd, 1, c.val[sl].name);
			pb_str(&nd, 2, job->out_names[k]);
			pb_str(&nd, 3, job->out_names[k]);
			pb_str(&nd, 4, "Identity");
			pb_msg(&c.nodes, 1, &nd);
			pb_free(&nd);
		}
		if (c.nchecks) { out->chk_name = safe_emalloc(c.nchecks, sizeof(char *), 0); out->chk_msg = safe_emalloc(c.nchecks, sizeof(char *), 0); }
		for (uint32_t j = 0; j < c.nchecks; j++) {
			pb nd;
			char buf[32];

			snprintf(buf, sizeof buf, "_chk%u", j);
			out->chk_msg[out->nchk] = c.check_msg[j];
			out->chk_name[out->nchk++] = estrdup(buf);
			pb_init(&nd);
			pb_str(&nd, 1, c.checks[j]);
			pb_str(&nd, 2, buf);
			pb_str(&nd, 3, buf);
			pb_str(&nd, 4, "Identity");
			pb_msg(&c.nodes, 1, &nd);
			pb_free(&nd);
		}
		/* the graph is written into the model without a copy of its initializers (they can be the weights of a language model): its head, then c.inits, then its tail */
		pb_init(&graph);   /* the tail: inputs, outputs, value_info */
		for (uint32_t i = 0; i < out->nin; i++) value_info(&graph, 11, out->in_name[i], p->steps[out->in_slot[i]].dtype, &p->steps[out->in_slot[i]]);
		for (uint32_t i = 0; i < out->nout; i++) value_info(&graph, 12, out->out_name[i], p->steps[out->out_slot[i]].dtype, &p->steps[out->out_slot[i]]);
		for (uint32_t i = 0; i < out->nchk; i++) value_info(&graph, 12, out->chk_name[i], SK_BOOL, NULL);
		for (uint32_t i = 0; i < c.nvi; i++) value_info(&graph, 13, c.vi_name[i], p->steps[c.vi_step[i]].dtype, &p->steps[c.vi_step[i]]);
		pb_init(&opset);   /* the name of the graph, as the second part of the head */
		pb_str(&opset, 2, "skein");
		pb_init(&model);
		pb_int(&model, 1, 10);                 /* ir_version */
		pb_str(&model, 2, "skein");
		{
			size_t glen = c.nodes.n + opset.n + c.inits.n + graph.n;

			pb_tag(&model, 7, 2);
			pb_varint(&model, glen);
			pb_reserve(&model, glen);
			pb_raw(&model, c.nodes.p, c.nodes.n);
			pb_raw(&model, opset.p, opset.n);
			pb_free(&c.nodes);
			pb_raw(&model, c.inits.p, c.inits.n);
			pb_free(&c.inits);
			pb_raw(&model, graph.p, graph.n);
		}
		pb_free(&opset);
		pb_init(&opset);
		pb_int(&opset, 2, 21);
		pb_msg(&model, 8, &opset);
		pb_free(&opset);
		for (uint32_t i = 0; i < c.ndomains; i++) {
			pb_init(&opset);
			pb_str(&opset, 1, c.domain[i]);
			pb_int(&opset, 2, c.domain_version[i]);
			pb_msg(&model, 8, &opset);
			pb_free(&opset);
		}
		pb_free(&graph);
		out->model = model.p;
		out->model_len = model.n;
	}
	pb_free(&c.nodes); pb_free(&c.inits);
	for (uint32_t i = 0; i < c.narena; i++) efree(c.arena[i]);
	if (c.arena) efree(c.arena);
	if (c.checks) efree(c.checks);
	if (c.check_msg) efree(c.check_msg);
	for (uint32_t i = 0; i < p->nsteps; i++) if (c.extout[i]) efree(c.extout[i]);
	efree(c.extout); efree(c.extn);
	efree(c.val); efree(c.bdecl); efree(defined); efree(is_in);
	if (!ok) ow_model_free(out);
	return ok;
}
