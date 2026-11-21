// SPDX-License-Identifier: MIT OR Apache-2.0
/* The translation of a libskein program to StableHLO (MLIR text), which the pjrt backend (plugins/pjrt) compiles with XLA.
 *
 * The program has static shapes (pjrt declares SK_BACKEND_STATIC_SHAPES: libskein specialises the program to the input shapes of each run), so
 * every value is a tensor whose dimensions are known here, and most steps become one StableHLO operation or a few. Where StableHLO or XLA
 * define an operation differently from the reference backend, the translation spells out the reference semantics: integer division by zero,
 * floor_divide and remainder of negative numbers (NumPy's algorithm), wrapping float -> integer casts (XLA saturates), sums of integers in 64
 * bits, topk's order (NaN the greatest, equal keys by position).
 *
 * Errors that only the values of a run reveal (an index out of range, a region that does not fit, an integer to a negative power) are run-time
 * checks: a 0-d Bool per kind of error, true when the run is fine. The module's last result is the vector of them (hlo_module.nchk), and the
 * backend fails the run with the message of the first that is false. */
#include "hlo.h"
#include <stdarg.h>
#include <math.h>

#define ND SK_MAX_NDIM

/* a value: the SSA name n of a tensor of dtype dt and dimensions d[nd]. w: for a Float16/BFloat16 result, the name of the same value in Float32
 * before it was rounded (excess precision, as XLA allows it: a chain of elementwise operations is not rounded in between; none with exact_half) */
typedef struct { int dt, nd; int64_t d[ND]; char n[24]; char w[24]; } V;

/* the state of a translation (of the module's function, or of a loop's or a branch's region) */
typedef struct {
	const sk_program *p;
	const hlo_opts *o;
	smart_str b;            /* the text of the function or region */
	uint32_t uniq;          /* the next number of an SSA name */
	V *val;                 /* per step of p: its value */
	char **arena; uint32_t narena, cap;   /* strings that live as long as the translation */
	char *err; size_t errlen; bool failed;
	V *chk; const char **chk_msg; uint32_t nchk, capchk;   /* the run-time checks: per message a 0-d Bool, true when fine */
	struct { int slot; int64_t iv[3]; V key, idx; } tk[8]; uint32_t ntk;   /* topk: the sorted operand and its positions, for the values and the indices */
} T;

const char *hlo_element_type(int dt)
{
	switch (dt) {
	case SK_BOOL: return "i1";
	case SK_INT8: return "i8"; case SK_INT16: return "i16"; case SK_INT32: return "i32"; case SK_INT64: return "i64";
	case SK_UINT8: return "ui8"; case SK_UINT16: return "ui16"; case SK_UINT32: return "ui32"; case SK_UINT64: return "ui64";
	case SK_FLOAT16: return "f16"; case SK_FLOAT32: return "f32"; case SK_FLOAT64: return "f64"; case SK_BFLOAT16: return "bf16";
	case SK_UINT4: return "ui4"; case SK_INT4: return "i4";   /* packed two to a byte (4-bit weights) */
	}
	return NULL;
}

/* the precision of a product (step s, operands of dtypes da and db): the legacy hlo_opts.dot_precision for every dot_general; else with dot_algorithms
 * a Float32 x Float32 product at its level (sk_step_precision: the step's own, else hlo_opts.matmul_precision): highest ", precision = [HIGHEST,
 * HIGHEST]", high the TF32 dot algorithm, medium BFloat16 inputs with Float32 accumulation (XLA's ALG_DOT_TF32_TF32_F32, ALG_DOT_BF16_BF16_F32) */
static const char *prec_text(const hlo_opts *o, const sk_step *s, int da, int db, char *buf, size_t n)
{
	if (o->dot_precision && *o->dot_precision) { snprintf(buf, n, ", precision = [%s, %s]", o->dot_precision, o->dot_precision); return buf; }
	if (!o->dot_algorithms || da != SK_FLOAT32 || db != SK_FLOAT32) return "";
	int32_t lv = s && s->op == SKOP_MATMUL && s->niv > 0 && s->iv[0] > 0 ? (int32_t)s->iv[0] : o->matmul_precision > 0 ? o->matmul_precision : SK_MATMUL_PRECISION_DEFAULT;
	const char *t = lv == SK_PRECISION_MEDIUM ? "bf16" : lv == SK_PRECISION_HIGH ? "tf32" : NULL;
	if (!t) snprintf(buf, n, ", precision = [HIGHEST, HIGHEST]");
	else snprintf(buf, n, ", algorithm = <lhs_precision_type = %s, rhs_precision_type = %s, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>", t, t);
	return buf;
}
#define PREC(c, s, x, y) prec_text((c)->o, (s), (x).dt, (y).dt, (char[320]){0}, 320)

static bool is_float(int dt) { return dt == SK_FLOAT16 || dt == SK_FLOAT32 || dt == SK_FLOAT64 || dt == SK_BFLOAT16; }
static bool is_low(int dt) { return dt == SK_FLOAT16 || dt == SK_BFLOAT16; }
static bool is_uint(int dt) { return dt >= SK_UINT8 && dt <= SK_UINT64 && hlo_element_type(dt); }
static bool is_sint(int dt) { return dt >= SK_INT8 && dt <= SK_INT64; }
static bool is_int(int dt) { return is_sint(dt) || is_uint(dt); }
static int bits(int dt) { return hlo_dt_bits(dt); }

static void fail(T *c, const char *fmt, ...)
{
	va_list ap;

	if (c->failed) return;
	c->failed = true;
	va_start(ap, fmt);
	vsnprintf(c->err, c->errlen, fmt, ap);
	va_end(ap);
}

/* a step whose dimensions are all known (a translated program has static shapes) */
static bool static_step(T *c, const sk_step *s)
{
	for (int a = 0; a < s->ndim; a++) if (s->dims[a] < 0) { fail(c, "a dimension whose size is known only at run time (XLA compiles static shapes)"); return false; }
	return true;
}

static void E(T *c, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;
	int n;

	va_start(ap, fmt);
	n = vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (n >= (int)sizeof buf) {   /* a long attribute list: format again with the exact size */
		char *big = emalloc((size_t)n + 1);

		va_start(ap, fmt);
		vsnprintf(big, (size_t)n + 1, fmt, ap);
		va_end(ap);
		smart_str_appendl(&c->b, big, (size_t)n);
		efree(big);
		return;
	}
	smart_str_appendl(&c->b, buf, (size_t)n);
}

static const char *own(T *c, const char *s)
{
	char *d = estrdup(s);

	if (c->narena == c->cap) { c->cap = c->cap ? c->cap * 2 : 128; c->arena = erealloc(c->arena, c->cap * sizeof(char *)); }
	c->arena[c->narena++] = d;
	return d;
}

static const char *sn(T *c)   /* a fresh SSA name */
{
	char b[24];

	snprintf(b, sizeof b, "%%s%u", c->uniq++);
	return own(c, b);
}

/* ---- types ---- */

static const char *TYD(int dt, int nd, const int64_t *d)
{
	static _Thread_local char ring[8][320];
	static _Thread_local int k;
	char *o = ring[k++ & 7], *p = o;

	p += sprintf(p, "tensor<");
	for (int i = 0; i < nd; i++) p += sprintf(p, "%" PRId64 "x", d[i]);
	sprintf(p, "%s>", hlo_element_type(dt));
	return o;
}
static const char *TY(const V *v) { return TYD(v->dt, v->nd, v->d); }
static const char *TYS(int dt) { return TYD(dt, 0, NULL); }

static V nv(T *c, int dt, int nd, const int64_t *d)
{
	V v;

	memset(&v, 0, sizeof v);
	v.dt = dt; v.nd = nd;
	for (int i = 0; i < nd; i++) v.d[i] = d[i];
	snprintf(v.n, sizeof v.n, "%%v%u", c->uniq++);
	return v;
}
static V nvlike(T *c, const V *x, int dt) { return nv(c, dt, x->nd, x->d); }
static bool same_shape(const V *x, int nd, const int64_t *d) { if (x->nd != nd) return false; for (int i = 0; i < nd; i++) if (x->d[i] != d[i]) return false; return true; }

/* ---- constants ---- */

static void lit(char *o, size_t n, int dt, int64_t i, double f)
{
	if (is_float(dt)) {
		uint8_t buf[8] = {0};
		uint64_t bitsv = 0;
		int w = dt == SK_FLOAT64 ? 8 : dt == SK_FLOAT32 ? 4 : 2;

		hlo_convert(SK_FLOAT64, (const uint8_t *)&f, 1, dt, buf, 1, 1);
		memcpy(&bitsv, buf, (size_t)w);
		snprintf(o, n, "0x%0*" PRIX64, w * 2, bitsv);
	} else if (dt == SK_BOOL) {
		snprintf(o, n, i ? "true" : "false");
	} else if (is_uint(dt)) {
		snprintf(o, n, "%" PRIu64, (uint64_t)((uint64_t)i & (bits(dt) == 64 ? UINT64_MAX : (((uint64_t)1 << bits(dt)) - 1))));
	} else {
		snprintf(o, n, "%" PRId64, i);
	}
}

static V konst(T *c, int dt, int64_t i, double f)
{
	V v = nv(c, dt, 0, NULL);
	char l[40];

	lit(l, sizeof l, dt, i, f);
	E(c, "    %s = stablehlo.constant dense<%s> : %s\n", v.n, l, TYS(dt));
	return v;
}

/* the 0-d k broadcast to the shape of like */
static V fillt(T *c, V k, const V *like)
{
	V r;

	if (like->nd == 0) return k;
	r = nvlike(c, like, k.dt);
	E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [] : (%s) -> %s\n", r.n, k.n, TY(&k), TY(&r));
	return r;
}
/* a constant of the type of x */
static V fillv(T *c, const V *x, int64_t i, double f) { return fillt(c, konst(c, x->dt, i, f), x); }

/* ---- elementary builders ---- */

static V un(T *c, const char *op, V x)
{
	V r = nvlike(c, &x, x.dt);

	E(c, "    %s = stablehlo.%s %s : %s\n", r.n, op, x.n, TY(&x));
	return r;
}
static V bin(T *c, const char *op, V a, V b)
{
	V r = nvlike(c, &a, a.dt);

	E(c, "    %s = stablehlo.%s %s, %s : %s\n", r.n, op, a.n, b.n, TY(&a));
	return r;
}
static V cmp(T *c, const char *dir, V a, V b)
{
	V r = nvlike(c, &a, SK_BOOL);

	E(c, "    %s = stablehlo.compare %s, %s, %s, %s : (%s, %s) -> %s\n", r.n, dir, a.n, b.n, is_float(a.dt) ? "FLOAT" : is_sint(a.dt) ? "SIGNED" : "UNSIGNED", TY(&a), TY(&b), TY(&r));
	return r;
}
static V sel(T *c, V p, V a, V b)
{
	V r = nvlike(c, &a, a.dt);

	E(c, "    %s = stablehlo.select %s, %s, %s : (%s, %s, %s) -> %s\n", r.n, p.n, a.n, b.n, TY(&p), TY(&a), TY(&b), TY(&r));
	return r;
}

static V cmpz(T *c, V x, const char *dir);
static V convert(T *c, V x, int dt)
{
	V r;

	if (x.dt == dt) return x;
	if (x.w[0] && (dt == SK_FLOAT32 || dt == SK_FLOAT64 || dt == SK_BOOL)) {   /* the unrounded value */
		V wide = x;

		wide.dt = SK_FLOAT32;
		snprintf(wide.n, sizeof wide.n, "%s", x.w);
		wide.w[0] = 0;
		if (dt == SK_FLOAT32) return wide;
		return convert(c, wide, dt);
	}
	if (dt == SK_BOOL) return cmp(c, "NE", x, fillv(c, &x, 0, 0));   /* nonzero (NaN too) is true */
	if (is_float(x.dt) && is_int(dt)) {   /* PHP's (int) (ext-buffers' rule; XLA saturates): truncated, NaN and infinities 0, wrapped modulo 2^64, in Float64
	                                       * (out of range only: exact there), then wrapped to the dtype by an integer convert */
		V f = x.dt == SK_FLOAT64 ? x : convert(c, x, SK_FLOAT64), fin = nvlike(c, &f, SK_BOOL), fl, t, m, i;
		E(c, "    %s = stablehlo.is_finite %s : (%s) -> %s\n", fin.n, f.n, TY(&f), TY(&fin));
		fl = un(c, "floor", un(c, "abs", f));
		t = sel(c, cmpz(c, f, "LT"), un(c, "negate", fl), fl);
		t = sel(c, fin, t, fillv(c, &t, 0, 0));
		m = bin(c, "subtract", t, bin(c, "multiply", un(c, "floor", bin(c, "multiply", t, fillv(c, &t, 0, 0x1p-64))), fillv(c, &t, 0, 0x1p64)));
		m = sel(c, cmp(c, "GE", m, fillv(c, &m, 0, 0x1p63)), bin(c, "subtract", m, fillv(c, &m, 0, 0x1p64)), m);
		m = sel(c, cmp(c, "GE", un(c, "abs", t), fillv(c, &t, 0, 0x1p63)), m, t);   /* (only out of range: there t is a multiple of 2^11, so the wrap is exact) */
		i = nvlike(c, &m, SK_INT64);
		E(c, "    %s = stablehlo.convert %s : (%s) -> %s\n", i.n, m.n, TY(&m), TY(&i));
		return convert(c, i, dt);
	}
	if (is_int(x.dt) && bits(x.dt) > 24 && dt == SK_BFLOAT16) {   /* rounded once (XLA goes through Float32, rounding twice): the Float32 rounded to odd (the
	                                                              * nearest, one step toward zero where that was away from x, its last bit set where inexact), then BFloat16 */
		V f = nvlike(c, &x, SK_FLOAT32), back = nvlike(c, &x, x.dt), fb = nvlike(c, &x, SK_INT32), away, inexact, ob, of;
		E(c, "    %s = stablehlo.convert %s : (%s) -> %s\n", f.n, x.n, TY(&x), TY(&f));
		E(c, "    %s = stablehlo.convert %s : (%s) -> %s\n", back.n, f.n, TY(&f), TY(&back));   /* (exact, or saturated at the top: then f is the rounding) */
		E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", fb.n, f.n, TY(&f), TY(&fb));
		away = is_uint(x.dt) ? cmp(c, "GT", back, x) : sel(c, cmpz(c, x, "GE"), cmp(c, "GT", back, x), cmp(c, "LT", back, x));
		inexact = cmp(c, "NE", back, x);
		ob = sel(c, away, bin(c, "subtract", fb, fillv(c, &fb, 1, 1)), fb);
		ob = sel(c, inexact, bin(c, "or", ob, fillv(c, &ob, 1, 1)), ob);
		of = nvlike(c, &x, SK_FLOAT32);
		E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", of.n, ob.n, TY(&ob), TY(&of));
		r = nvlike(c, &x, dt);
		E(c, "    %s = stablehlo.convert %s : (%s) -> %s\n", r.n, of.n, TY(&of), TY(&r));
		return r;
	}
	r = nvlike(c, &x, dt);
	E(c, "    %s = stablehlo.convert %s : (%s) -> %s\n", r.n, x.n, TY(&x), TY(&r));
	return r;
}

/* r is a Float32 result of an operation on Float16/BFloat16 values: the value of dtype dt, remembering r */
static V round_wide(T *c, V r, int dt)
{
	V y;

	if (!is_low(dt) || r.dt != SK_FLOAT32) return convert(c, r, dt);
	y = convert(c, r, dt);
	if (!c->o->exact_half) snprintf(y.w, sizeof y.w, "%s", r.n);
	return y;
}

static V reshape_to(T *c, V x, int nd, const int64_t *d)
{
	V r = nv(c, x.dt, nd, d);

	E(c, "    %s = stablehlo.reshape %s : (%s) -> %s\n", r.n, x.n, TY(&x), TY(&r));
	return r;
}

/* ---- run-time checks ---- */

/* ok: a 0-d Bool, false when the run is wrong (msg says how); checks with the same message are and-ed */
static void add_chk(T *c, V ok, const char *msg)
{
	for (uint32_t k = 0; k < c->nchk; k++) if (!strcmp(c->chk_msg[k], msg)) { c->chk[k] = bin(c, "and", c->chk[k], ok); return; }
	if (c->nchk == c->capchk) {
		c->capchk = c->capchk ? c->capchk * 2 : 16;
		c->chk = erealloc(c->chk, c->capchk * sizeof(V));
		c->chk_msg = erealloc(c->chk_msg, c->capchk * sizeof(char *));
	}
	c->chk[c->nchk] = ok;
	c->chk_msg[c->nchk++] = own(c, msg);
}

/* the check that every element of the Bool tensor ok is true */
static void chk_all(T *c, V ok, const char *msg)
{
	if (ok.nd) {
		V t = konst(c, SK_BOOL, 1, 0), r = nv(c, SK_BOOL, 0, NULL);

		E(c, "    %s = stablehlo.reduce(%s init: %s) applies stablehlo.and across dimensions = [", r.n, ok.n, t.n);
		for (int i = 0; i < ok.nd; i++) E(c, "%s%d", i ? ", " : "", i);
		E(c, "] : (%s, %s) -> %s\n", TY(&ok), TYS(SK_BOOL), TYS(SK_BOOL));
		ok = r;
	}
	add_chk(c, ok, msg);
}

/* ---- broadcasting ---- */

/* NumPy broadcasting of the operands of an elementwise operation to the result's shape (nd, d): an operand's dimensions are the result's last
 * ones (broadcast_in_dim's dims), and a dimension of 1 stretches */
static bool align(T *c, V *ops, int n, int nd, const int64_t *d)
{
	for (int i = 0; i < n; i++) {
		V x = ops[i];
		int off = nd - x.nd;
		char dims[96] = "";
		size_t p = 0;

		if (same_shape(&x, nd, d)) continue;
		if (off < 0) { fail(c, "an operand of %d dimensions broadcast to %d", x.nd, nd); return false; }
		for (int a = 0; a < x.nd; a++) {
			if (x.d[a] != d[a + off] && x.d[a] != 1) { fail(c, "operand dimensions %" PRId64 " and %" PRId64 " cannot be broadcast", x.d[a], d[a + off]); return false; }
			p += snprintf(dims + p, sizeof dims - p, "%s%d", a ? ", " : "", a + off);
		}
		ops[i] = nv(c, x.dt, nd, d);
		E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [%s] : (%s) -> %s\n", ops[i].n, x.n, dims, TY(&x), TY(&ops[i]));
	}
	return true;
}

/* ---- elementwise arithmetic (operands already in the dtype and shape of the computation) ---- */

static V cmpz(T *c, V x, const char *dir) { V z = fillv(c, &x, 0, 0); return cmp(c, dir, x, z); }

/* numpy's floor_divide / remainder of floats (npy_divmod) */
static V fdivmod(T *c, int op, V a, V b)
{
	V m = bin(c, "remainder", a, b), diff = bin(c, "subtract", a, m), div = bin(c, "divide", diff, b);
	V mnz = cmpz(c, m, "NE"), bneg = cmpz(c, b, "LT"), mneg = cmpz(c, m, "LT");
	V adjust = bin(c, "and", mnz, cmp(c, "NE", bneg, mneg));
	V m2 = sel(c, adjust, bin(c, "add", m, b), m);

	if (op == SKOP_REMAINDER) return m2;
	{
		V one = fillv(c, &a, 1, 1.0), d2 = sel(c, adjust, bin(c, "subtract", div, one), div);
		V fl = un(c, "floor", d2), frac = bin(c, "subtract", d2, fl), half = fillv(c, &a, 0, 0.5);
		V fl2 = sel(c, cmp(c, "GT", frac, half), bin(c, "add", fl, one), fl);
		V bz = cmpz(c, b, "EQ"), q = bin(c, "divide", a, b);

		return sel(c, bz, q, fl2);
	}
}

/* integer floor_divide / remainder: NumPy's (rounding toward negative infinity, the remainder has the divisor's sign; by 0: 0, MIN / -1: MIN).
 * StableHLO's divide and remainder truncate, and a divisor of 0 or -1 (MIN / -1 overflows) is replaced by 1 first */
static V idivmod(T *c, int op, V a, V b)
{
	V zero = fillv(c, &b, 0, 0), one = fillv(c, &b, 1, 0), bz = cmp(c, "EQ", b, zero);

	if (is_uint(a.dt)) {
		V bs = sel(c, bz, one, b), q = bin(c, op == SKOP_REMAINDER ? "remainder" : "divide", a, bs);

		return sel(c, bz, zero, q);
	} else {
		V m1 = fillv(c, &b, -1, 0), bm = cmp(c, "EQ", b, m1), unsafe = bin(c, "or", bz, bm), bs = sel(c, unsafe, one, b);
		V q = bin(c, "divide", a, bs), r = bin(c, "remainder", a, bs);
		V rnz = cmp(c, "NE", r, zero), rneg = cmp(c, "LT", r, zero), bneg = cmp(c, "LT", bs, zero);
		V adjust = bin(c, "and", rnz, cmp(c, "NE", rneg, bneg));

		if (op == SKOP_REMAINDER) {
			V r2 = sel(c, adjust, bin(c, "add", r, bs), r);

			return sel(c, unsafe, zero, r2);   /* b == 0 and b == -1 give 0 */
		} else {
			V q2 = sel(c, adjust, bin(c, "subtract", q, one), q), neg = bin(c, "subtract", zero, a);

			return sel(c, bz, zero, sel(c, bm, neg, q2));
		}
	}
}

static V num2(T *c, int op, V a, V b)
{
	switch (op) {
	case SKOP_ADD: return bin(c, "add", a, b);
	case SKOP_SUB: return bin(c, "subtract", a, b);
	case SKOP_MUL: return bin(c, "multiply", a, b);
	case SKOP_DIV: return bin(c, "divide", a, b);
	case SKOP_POW: return bin(c, "power", a, b);
	case SKOP_MAXIMUM: return bin(c, "maximum", a, b);
	case SKOP_LESS: return cmp(c, "LT", a, b);
	case SKOP_EQUAL: return cmp(c, "EQ", a, b);
	case SKOP_BITWISE_AND: return bin(c, "and", a, b);
	case SKOP_BITWISE_OR: return bin(c, "or", a, b);
	case SKOP_BITWISE_XOR: return bin(c, "xor", a, b);
	/* shifts: a count of the width or more shifts everything out (0, or -1 for a negative value shifted right arithmetically), as the
	 * reference backend does; StableHLO takes the count as unsigned (a negative count is a run-time check, binary_step()) */
	case SKOP_BITWISE_LEFT_SHIFT: return bin(c, "shift_left", a, b);
	case SKOP_BITWISE_RIGHT_SHIFT: return bin(c, is_sint(a.dt) ? "shift_right_arithmetic" : "shift_right_logical", a, b);
	case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: return is_float(a.dt) ? fdivmod(c, op, a, b) : idivmod(c, op, a, b);
	case SKOP_FMOD:   /* StableHLO's remainder is C's (the sign of the dividend); for integers a divisor of 0 is a run-time check and -1 gives 0 (MIN % -1
	                   * overflows) */
		if (is_float(a.dt)) return bin(c, "remainder", a, b);
		{
			V zero = fillv(c, &b, 0, 0), one = fillv(c, &b, 1, 1.0), bz = cmp(c, "EQ", b, zero);
			V unsafe = is_uint(a.dt) ? bz : bin(c, "or", bz, cmp(c, "EQ", b, fillv(c, &b, -1, 0)));

			chk_all(c, un(c, "not", bz), SK_MSG_MODULO_BY_ZERO);
			return sel(c, unsafe, fillv(c, &a, 0, 0), bin(c, "remainder", a, sel(c, unsafe, one, b)));
		}
	}
	fail(c, "operation %d is not an elementwise operation", op);
	return a;
}

/* a binary elementwise step: both operands in the dtype of the computation (Float16/BFloat16 in Float32, the result rounded), broadcast */
static V binary_step(T *c, const sk_step *s, V a, V b)
{
	int cdt = s->op == SKOP_LESS || s->op == SKOP_EQUAL ? hlo_promote(a.dt, b.dt) : s->dtype, wdt;
	V ops[2], r;

	if (cdt < 0 || !hlo_element_type(cdt)) { fail(c, "no common dtype"); return a; }
	wdt = is_low(cdt) ? SK_FLOAT32 : cdt;
	ops[0] = convert(c, a, wdt); ops[1] = convert(c, b, wdt);
	if (!align(c, ops, 2, s->ndim, s->dims)) return a;
	if ((s->op == SKOP_BITWISE_LEFT_SHIFT || s->op == SKOP_BITWISE_RIGHT_SHIFT) && is_sint(wdt))
		chk_all(c, cmp(c, "GE", ops[1], fillv(c, &ops[1], 0, 0)), SK_MSG_NEGATIVE_SHIFT);
	r = num2(c, s->op, ops[0], ops[1]);
	if (s->op == SKOP_LESS || s->op == SKOP_EQUAL) return r;
	return round_wide(c, r, s->dtype);
}

/* ---- reductions ---- */

static void axes_list(char *o, size_t n, const bool *mask, int nd)
{
	size_t p = 0;
	bool first = true;

	o[0] = 0;
	for (int i = 0; i < nd; i++) if (mask[i]) { p += snprintf(o + p, n - p, "%s%d", first ? "" : ", ", i); first = false; }
}

/* sum, prod and max over the axes iv[2..] (iv[1]: all of them; iv[0]: keepdims). Integers and Bool add and multiply in Int64 (unsigned: UInt64),
 * as the reference backend; Float16/BFloat16 in Float32. The maximum starts from the lowest value (Bool: false, so it is their or) */
static V reduce_step(T *c, const sk_step *s, V x)
{
	bool mask[ND] = {0}, keep = s->iv[0];
	int acc, nd = x.nd, od = 0;
	int64_t rd[ND];
	char ax[64];
	V init, xv, r;
	const char *fn = s->op == SKOP_SUM ? "add" : s->op == SKOP_PROD ? "multiply" : "maximum";

	if (s->iv[1]) { for (int i = 0; i < nd; i++) mask[i] = true; }
	else for (uint32_t k = 2; k < s->niv; k++) mask[s->iv[k] < 0 ? s->iv[k] + nd : s->iv[k]] = true;
	for (int i = 0; i < nd; i++) if (!mask[i]) rd[od++] = x.d[i];
	if (s->op == SKOP_MAX) acc = x.dt;
	else if (x.dt == SK_BOOL || is_sint(x.dt)) acc = SK_INT64;
	else if (is_uint(x.dt)) acc = SK_UINT64;
	else acc = is_low(x.dt) ? SK_FLOAT32 : x.dt;
	xv = convert(c, x, acc);
	if (s->op != SKOP_MAX) init = konst(c, acc, s->op == SKOP_SUM ? 0 : 1, s->op == SKOP_SUM ? 0.0 : 1.0);
	else if (is_float(acc)) init = konst(c, acc, 0, -INFINITY);
	else if (is_sint(acc)) init = konst(c, acc, bits(acc) == 64 ? INT64_MIN : -(1LL << (bits(acc) - 1)), 0);
	else init = konst(c, acc, 0, 0);   /* unsigned: 0; Bool: false */
	r = nv(c, acc, od, rd);
	axes_list(ax, sizeof ax, mask, nd);
	E(c, "    %s = stablehlo.reduce(%s init: %s) applies stablehlo.%s across dimensions = [%s] : (%s, %s) -> %s\n", r.n, xv.n, init.n, fn, ax, TY(&xv), TYS(acc), TY(&r));
	if (keep) {
		int64_t kd[ND];

		for (int i = 0; i < nd; i++) kd[i] = mask[i] ? 1 : x.d[i];
		r = reshape_to(c, r, nd, kd);
	}
	return s->op == SKOP_MAX ? convert(c, r, s->dtype) : round_wide(c, r, s->dtype);
}

/* ---- matmul ---- */

/* NumPy's matmul as one dot_general: a vector operand becomes a matrix of one row or column (that dimension is removed from the result again);
 * [..., m, k] x [k, n] contracts with a's leading dimensions as free dimensions, otherwise both operands are broadcast to the common batch shape
 * (batching_dims). Float16/BFloat16 products accumulate in Float32 */
static V matmul_step(T *c, const sk_step *s, V a, V b, int in)
{
	int out = s->dtype, accdt = is_low(out) || is_low(in) ? SK_FLOAT32 : out;
	bool a1 = a.nd == 1, b1 = b.nd == 1;
	int64_t rd[ND];
	int rn = 0;
	V r;

	a = convert(c, a, in); b = convert(c, b, in);
	if (a1) a = reshape_to(c, a, 2, (int64_t[]){ 1, a.d[0] });
	if (b1) b = reshape_to(c, b, 2, (int64_t[]){ b.d[0], 1 });
	if (b.nd == 2) {
		for (int k = 0; k < a.nd - 1; k++) rd[rn++] = a.d[k];
		rd[rn++] = b.d[1];
		r = nv(c, accdt, rn, rd);
		E(c, "    %s = stablehlo.dot_general %s, %s, contracting_dims = [%d] x [0]%s : (%s, %s) -> %s\n", r.n, a.n, b.n, a.nd - 1, PREC(c, s, a, b), TY(&a), TY(&b), TY(&r));
	} else {
		int nbat = (a.nd > b.nd ? a.nd : b.nd) - 2;
		int64_t ta[ND], tb[ND];
		char bat[64] = "";
		size_t p = 0;

		for (int k = 0; k < nbat; k++) {   /* the batch shape */
			int ia = k - (nbat - (a.nd - 2)), ib = k - (nbat - (b.nd - 2));
			int64_t da = ia >= 0 ? a.d[ia] : 1, db = ib >= 0 ? b.d[ib] : 1;

			ta[k] = tb[k] = rd[rn++] = da == 1 ? db : da;
			p += snprintf(bat + p, sizeof bat - p, "%s%d", k ? ", " : "", k);
		}
		ta[nbat] = a.d[a.nd - 2]; ta[nbat + 1] = a.d[a.nd - 1];
		tb[nbat] = b.d[b.nd - 2]; tb[nbat + 1] = b.d[b.nd - 1];
		if (!align(c, &a, 1, nbat + 2, ta) || !align(c, &b, 1, nbat + 2, tb)) return a;
		rd[rn++] = a.d[nbat]; rd[rn++] = b.d[nbat + 1];
		r = nv(c, accdt, rn, rd);
		E(c, "    %s = stablehlo.dot_general %s, %s, batching_dims = [%s] x [%s], contracting_dims = [%d] x [%d]%s : (%s, %s) -> %s\n", r.n, a.n, b.n, bat, bat,
			nbat + 1, nbat, PREC(c, s, a, b), TY(&a), TY(&b), TY(&r));
	}
	if (a1 || b1) {   /* the added dimensions out again */
		int64_t d2[ND];
		int n2 = 0;

		for (int k = 0; k < r.nd; k++) if (!(a1 && k == r.nd - 2) && !(b1 && k == r.nd - 1)) d2[n2++] = r.d[k];
		r = reshape_to(c, r, n2, d2);
	}
	return round_wide(c, r, out);
}

static V reverse_v(T *c, V x, const char *dims)
{
	V r = nvlike(c, &x, x.dt);

	E(c, "    %s = stablehlo.reverse %s, dims = [%s] : %s\n", r.n, x.n, dims, TY(&x));
	return r;
}

/* ---- movement ---- */

#define OPV(i) getv(c, s->operands[i])

static V getv(T *c, int32_t slot);

/* Python slice semantics: the length, and the first index in *first (dim >= 0) */
static int64_t slice_range(int64_t dim, int64_t start, int64_t stop, int64_t step, int flags, int64_t *first)
{
	int64_t lo = step > 0 ? 0 : -1, hi = step > 0 ? dim : dim - 1, s, e;

	if (flags & 1) s = step > 0 ? 0 : dim - 1; else { s = start < 0 ? start + dim : start; s = s < lo ? lo : s > hi ? hi : s; }
	if (flags & 2) e = step > 0 ? dim : -1; else { e = stop < 0 ? stop + dim : stop; e = e < lo ? lo : e > hi ? hi : e; }
	*first = s;
	if (step > 0) return e > s ? (e - s + step - 1) / step : 0;
	return s > e ? (s - e - step - 1) / -step : 0;
}

/* slice(): per sliced axis (start, stop, step, flags: 1 start is None, 2 stop is None; constants: hlo_step_supported refuses bounds that are values
 * of the run) Python's semantics. stablehlo.slice takes ascending ranges: a negative step slices the same elements ascending, then reverses them */
static V slice_step(T *c, const sk_step *s, V x)
{
	uint32_t na = s->niv / 4;
	char rev[64] = "", spec[256] = "";
	size_t rp = 0, sp = 0;
	int nrev = 0;
	V r;

	if (na == 0) return x;
	for (int a = 0; a < x.nd; a++) {
		int64_t st = 0, lim = x.d[a], stp = 1;

		if ((uint32_t)a < na) {
			int64_t first, len, flags = s->iv[4 * a + 3];

			stp = s->iv[4 * a + 2];
			len = slice_range(x.d[a], s->iv[4 * a], s->iv[4 * a + 1], stp, (int)flags, &first);
			if (stp > 0) { st = first; lim = first + (len ? (len - 1) * stp + 1 : 0); }
			else { int64_t last = first + (len - 1) * stp; st = len ? last : 0; lim = len ? first + 1 : 0; stp = -stp; rp += snprintf(rev + rp, sizeof rev - rp, "%s%d", nrev++ ? ", " : "", a); }
		}
		sp += snprintf(spec + sp, sizeof spec - sp, "%s%" PRId64 ":%" PRId64 ":%" PRId64, a ? ", " : "", st, lim, stp);
	}
	r = nv(c, x.dt, s->ndim, s->dims);
	E(c, "    %s = stablehlo.slice %s [%s] : (%s) -> %s\n", r.n, x.n, spec, TY(&x), TY(&r));
	return nrev ? reverse_v(c, r, rev) : r;
}

/* Int64 indices into an axis of size n: negative ones count from the end. Each must be in [-n, n): a run-time check (fn: the operation) */
static V wrap_index(T *c, V i, int64_t n, const char *fn, int ax)
{
	V nb = fillt(c, konst(c, SK_INT64, n, 0), &i), zb = fillv(c, &i, 0, 0);
	char msg[160];

	snprintf(msg, sizeof msg, "%s(): an index is out of bounds for axis %d with size %" PRId64, fn, ax, n);
	chk_all(c, bin(c, "and", cmp(c, "GE", i, bin(c, "subtract", zb, nb)), cmp(c, "LT", i, nb)), msg);
	return sel(c, cmp(c, "LT", i, zb), bin(c, "add", i, nb), i);
}

/* take(x, idx, axis): a gather of the slice of x at each index: the result has x's dimensions before the axis, idx's, then x's after it */
static V take_step(T *c, const sk_step *s, V x, V idx)
{
	int ax = (int)s->iv[0], xn = x.nd, in = idx.nd, no = 0;
	V r = nv(c, x.dt, s->ndim, s->dims), ix;
	int64_t d2[ND];
	char off[64] = "", ss[96] = "";
	size_t p = 0, q = 0;

	if (ax < 0) ax += xn;
	for (int k = 0; k < in; k++) d2[k] = idx.d[k];
	d2[in] = 1;
	ix = reshape_to(c, wrap_index(c, convert(c, idx, SK_INT64), x.d[ax], "take", ax), in + 1, d2);   /* (the index vector: a last dimension of 1) */
	if (x.d[ax] == 0) return fillv(c, &r, 0, 0);   /* (an empty axis has no slice of size 1 to gather: every index is out of range, so there are none) */
	for (int a = 0; a < xn; a++) {
		q += snprintf(ss + q, sizeof ss - q, "%s%" PRId64, a ? ", " : "", a == ax ? 1 : x.d[a]);
		if (a != ax) p += snprintf(off + p, sizeof off - p, "%s%d", no++ ? ", " : "", a < ax ? a : a - 1 + in);
	}
	E(c, "    %s = \"stablehlo.gather\"(%s, %s) <{dimension_numbers = #stablehlo.gather<offset_dims = [%s], collapsed_slice_dims = [%d], start_index_map = [%d], index_vector_dim = %d>, indices_are_sorted = false, slice_sizes = array<i64: %s>}> : (%s, %s) -> %s\n",
		r.n, x.n, ix.n, off, ax, ax, in, ss, TY(&x), TY(&ix), TY(&r));
	return r;
}

/* scatter_add(x, idx, upd, axis): x with upd added at the positions idx along the axis (duplicates accumulate). upd has the shape of take(x, idx,
 * axis): its window dimensions are x's other axes, in their places around idx's. Float16/BFloat16 accumulate in Float32. scatter_max, scatter_min:
 * the reached positions first set to one of their updates (a scatter that keeps the update), then the largest (smallest) combined into them: x's own
 * value does not take part (include_self=False); exact in every dtype */
static V scatter_one(T *c, V xx, V ix, V uu, const char *win, int ax, int in, const char *comb)
{
	int wd = xx.dt;
	V r = nvlike(c, &xx, xx.dt);
	unsigned u = c->uniq++;

	if (comb) E(c, "    %s = \"stablehlo.scatter\"(%s, %s, %s) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [%s], inserted_window_dims = [%d], scatter_dims_to_operand_dims = [%d], index_vector_dim = %d>, indices_are_sorted = false, unique_indices = false}> ({\n"
		"      ^bb0(%%a%u: %s, %%b%u: %s):\n        %%s%u = stablehlo.%s %%a%u, %%b%u : %s\n        stablehlo.return %%s%u : %s\n    }) : (%s, %s, %s) -> %s\n",
		r.n, xx.n, ix.n, uu.n, win, ax, ax, in, u, TYS(wd), u, TYS(wd), u, comb, u, u, TYS(wd), u, TYS(wd), TY(&xx), TY(&ix), TY(&uu), TY(&r));
	else E(c, "    %s = \"stablehlo.scatter\"(%s, %s, %s) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [%s], inserted_window_dims = [%d], scatter_dims_to_operand_dims = [%d], index_vector_dim = %d>, indices_are_sorted = false, unique_indices = false}> ({\n"
		"      ^bb0(%%a%u: %s, %%b%u: %s):\n        stablehlo.return %%b%u : %s\n    }) : (%s, %s, %s) -> %s\n",
		r.n, xx.n, ix.n, uu.n, win, ax, ax, in, u, TYS(wd), u, TYS(wd), u, TYS(wd), TY(&xx), TY(&ix), TY(&uu), TY(&r));
	return r;
}

static V scatter_step(T *c, const sk_step *s, V x, V idx, V upd)
{
	bool add = s->op == SKOP_SCATTER_ADD;
	const char *fn = add ? "scatter_add" : s->op == SKOP_SCATTER_MAX ? "scatter_max" : "scatter_min";
	int ax = (int)s->iv[0], xn = x.nd, in = idx.nd, wd = add && is_low(x.dt) ? SK_FLOAT32 : x.dt, nw = 0;
	V xx = convert(c, x, wd), uu = convert(c, upd, wd), ix, r;
	int64_t d2[ND];
	char win[64] = "";
	size_t p = 0;

	if (ax < 0) ax += xn;
	for (int k = 0; k < in; k++) d2[k] = idx.d[k];
	d2[in] = 1;
	ix = reshape_to(c, wrap_index(c, convert(c, idx, SK_INT64), x.d[ax], fn, ax), in + 1, d2);
	if (x.d[ax] == 0) return convert(c, x, s->dtype);   /* (an empty axis: no index is in range, so there are none) */
	for (int a = 0; a < xn; a++) if (a != ax) p += snprintf(win + p, sizeof win - p, "%s%d", nw++ ? ", " : "", a < ax ? a : a - 1 + in);
	if (add) r = scatter_one(c, xx, ix, uu, win, ax, in, "add");
	else r = scatter_one(c, scatter_one(c, xx, ix, uu, win, ax, in, NULL), ix, uu, win, ax, in, s->op == SKOP_SCATTER_MAX ? "maximum" : "minimum");
	return convert(c, r, s->dtype);
}

/* ---- topk ---- */

/* The body of "(l, li) goes before (r, ri)" in the order of topk(): the key order (largest or smallest first, NaN the greatest), equal keys by
 * position. Block arguments %l<u>, %r<u> (keys) and %li<u>, %ri<u> (positions); the result is %fin<u>. */
static void before_text(char *cmpk, size_t len, unsigned u, int wdt, int idt, bool largest)
{
	char before1[700], before2[700];
	bool fl = is_float(wdt);

	for (int side = 0; side < 2; side++) {
		const char *x1 = side ? "r" : "l", *y1 = side ? "l" : "r";
		char *dst = side ? before2 : before1;
		unsigned v = u * 2 + (unsigned)side;

		if (fl) snprintf(dst, 700,
			"        %%g%u = stablehlo.compare %s, %%%s%u, %%%s%u, FLOAT : (%s, %s) -> tensor<i1>\n"
			"        %%nl%u = stablehlo.compare NE, %%%s%u, %%%s%u, FLOAT : (%s, %s) -> tensor<i1>\n"
			"        %%nr%u = stablehlo.compare NE, %%%s%u, %%%s%u, FLOAT : (%s, %s) -> tensor<i1>\n"
			"        %%q%u = stablehlo.not %%%s%u : tensor<i1>\n"
			"        %%a%u = stablehlo.and %%%s%u, %%q%u : tensor<i1>\n"
			"        %%o%u = stablehlo.or %%g%u, %%a%u : tensor<i1>\n",
			v, largest ? "GT" : "LT", x1, u, y1, u, TYS(wdt), TYS(wdt),
			v, x1, u, x1, u, TYS(wdt), TYS(wdt),
			v, y1, u, y1, u, TYS(wdt), TYS(wdt),
			v, largest ? "nr" : "nl", v,
			v, largest ? "nl" : "nr", v, v,
			v, v, v);
		else snprintf(dst, 700, "        %%o%u = stablehlo.compare %s, %%%s%u, %%%s%u, %s : (%s, %s) -> tensor<i1>\n", v, largest ? "GT" : "LT", x1, u, y1, u,
			is_sint(wdt) ? "SIGNED" : "UNSIGNED", TYS(wdt), TYS(wdt));
	}
	snprintf(cmpk, len, "%s%s"
		"        %%t1%u = stablehlo.not %%o%u : tensor<i1>\n"
		"        %%t2%u = stablehlo.not %%o%u : tensor<i1>\n"
		"        %%tie%u = stablehlo.and %%t1%u, %%t2%u : tensor<i1>\n"
		"        %%pos%u = stablehlo.compare LT, %%li%u, %%ri%u, SIGNED : (%s, %s) -> tensor<i1>\n"
		"        %%w%u = stablehlo.and %%tie%u, %%pos%u : tensor<i1>\n"
		"        %%fin%u = stablehlo.or %%o%u, %%w%u : tensor<i1>\n",
		before1, before2, u, u * 2, u, u * 2 + 1, u, u, u, u, u, u, TYS(idt), TYS(idt), u, u, u, u, u * 2, u);
}

/* A sort of key with the positions idx along dim in the order of topk(): the result is the same whether the sort is stable or not. The sorted key
 * and positions in *ok, *oi. */
static void sort_kv(T *c, V key, V idx, int dim, bool largest, V *ok, V *oi)
{
	int wdt = key.dt, idt = idx.dt;
	unsigned u = c->uniq++;
	char cmpk[2600];
	const char *tn = sn(c);
	V ik = nvlike(c, &key, wdt), ii = nvlike(c, &idx, idt);

	before_text(cmpk, sizeof cmpk, u, wdt, idt, largest);
	E(c, "    %s:2 = \"stablehlo.sort\"(%s, %s) <{dimension = %d : i64, is_stable = true}> ({\n"
		"      ^bb0(%%l%u: %s, %%r%u: %s, %%li%u: %s, %%ri%u: %s):\n%s        stablehlo.return %%fin%u : tensor<i1>\n"
		"    }) : (%s, %s) -> (%s, %s)\n", tn, key.n, idx.n, dim, u, TYS(wdt), u, TYS(wdt), u, TYS(idt), u, TYS(idt), cmpk, u, TY(&key), TY(&idx), TY(&ik), TY(&ii));
	snprintf(ik.n, sizeof ik.n, "%s#0", tn);
	snprintf(ii.n, sizeof ii.n, "%s#1", tn);
	*ok = ik; *oi = ii;
}

/* the key that goes after every other in the order of topk() (with a position after every real one): largest: -inf or the lowest integer;
 * smallest: NaN (the greatest) or the largest integer. As the element's bits (floats) or value (integers) */
static uint64_t last_bits(int wdt, bool largest)
{
	int b = bits(wdt);

	if (wdt == SK_FLOAT64) return largest ? 0xFFF0000000000000ull : 0x7FF8000000000000ull;
	if (wdt == SK_FLOAT32) return largest ? 0xFF800000u : 0x7FC00000u;
	if (is_uint(wdt)) return largest ? 0 : b == 64 ? UINT64_MAX : ((uint64_t)1 << b) - 1;
	return largest ? (uint64_t)(b == 64 ? INT64_MIN : -((int64_t)1 << (b - 1))) : (uint64_t)(b == 64 ? INT64_MAX : ((int64_t)1 << (b - 1)) - 1);
}

/* the 0-d constant of dtype dt with the bits (floats) or the value (integers) v */
static V bits_const(T *c, int dt, uint64_t v)
{
	V r = nv(c, dt, 0, NULL);

	if (is_float(dt)) E(c, "    %s = stablehlo.constant dense<0x%0*" PRIX64 "> : %s\n", r.n, (int)hlo_dt_size(dt) * 2, v, TYS(dt));
	else if (is_uint(dt)) E(c, "    %s = stablehlo.constant dense<%" PRIu64 "> : %s\n", r.n, v, TYS(dt));
	else E(c, "    %s = stablehlo.constant dense<%" PRId64 "> : %s\n", r.n, (int64_t)v, TYS(dt));
	return r;
}

/* one variadic reduction of (key, idx) over dimension dim to the first in the order of topk() (lk, lp: the initial key and position, which go last) */
static void reduce_best(T *c, V key, V idx, int dim, bool largest, V lk, V lp, V *ok, V *oi)
{
	int wdt = key.dt, idt = idx.dt, nr = 0;
	int64_t rd[ND] = { 0 };
	unsigned u = c->uniq++;
	char body[2800], sk[64], si[64], tk[320], ti[320], tbk[320], tbi[320];   /* TY() has a ring of 8 results: the types of this statement first */
	const char *rn = sn(c);
	V bk, bi;

	for (int a = 0; a < key.nd; a++) if (a != dim) rd[nr++] = key.d[a];
	bk = nv(c, wdt, nr, rd); bi = nv(c, idt, nr, rd);
	before_text(body, sizeof body, u, wdt, idt, largest);
	snprintf(sk, sizeof sk, "%s", TYS(wdt)); snprintf(si, sizeof si, "%s", TYS(idt));
	snprintf(tk, sizeof tk, "%s", TY(&key)); snprintf(ti, sizeof ti, "%s", TY(&idx)); snprintf(tbk, sizeof tbk, "%s", TY(&bk)); snprintf(tbi, sizeof tbi, "%s", TY(&bi));
	E(c, "    %s:2 = \"stablehlo.reduce\"(%s, %s, %s, %s) <{dimensions = array<i64: %d>}> ({\n"
		"      ^bb0(%%l%u: %s, %%li%u: %s, %%r%u: %s, %%ri%u: %s):\n%s"
		"        %%sk%u = stablehlo.select %%fin%u, %%l%u, %%r%u : tensor<i1>, %s\n"
		"        %%si%u = stablehlo.select %%fin%u, %%li%u, %%ri%u : tensor<i1>, %s\n"
		"        stablehlo.return %%sk%u, %%si%u : %s, %s\n"
		"    }) : (%s, %s, %s, %s) -> (%s, %s)\n",
		rn, key.n, idx.n, lk.n, lp.n, dim, u, sk, u, si, u, sk, u, si, body,
		u, u, u, u, sk, u, u, u, u, si, u, u, sk, si,
		tk, ti, sk, si, tbk, tbi);
	snprintf(bk.n, sizeof bk.n, "%s#0", rn);
	snprintf(bi.n, sizeof bi.n, "%s#1", rn);
	*ok = bk; *oi = bi;
}

/* topk() for a small k by k reductions instead of a sort, on key [R, n] (the axis last): each finds the first key in the order of topk() with its
 * position, and the winner is replaced by the key that goes last, at a position after every real one. Results [R, k] in *ok, *oi. */
static void topk_reduce(T *c, V key, int64_t k, bool largest, V *ok, V *oi)
{
	int wdt = key.dt, idt = SK_INT64;
	int64_t R = key.d[0], n = key.d[1], d1[2] = { R, 1 }, dk[2] = { R, k };
	V lk = bits_const(c, wdt, last_bits(wdt, largest)), lp = bits_const(c, idt, (uint64_t)n);
	V idx = nv(c, idt, 2, key.d), vals[16], poss[16];

	E(c, "    %s = stablehlo.iota dim = 1 : %s\n", idx.n, TY(&idx));
	for (int64_t r = 0; r < k; r++) {
		V bk, bi;

		reduce_best(c, key, idx, 1, largest, lk, lp, &bk, &bi);
		vals[r] = reshape_to(c, bk, 2, d1); poss[r] = reshape_to(c, bi, 2, d1);
		if (r + 1 < k) {   /* the winner out of the race */
			V full = nv(c, idt, 2, key.d), eq;
			char tb[320];

			snprintf(tb, sizeof tb, "%s", TY(&bi));
			E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [0] : (%s) -> %s\n", full.n, bi.n, tb, TY(&full));
			eq = cmp(c, "EQ", idx, full);
			key = sel(c, eq, fillt(c, lk, &key), key);
			idx = sel(c, eq, fillt(c, lp, &idx), idx);
		}
	}
	if (k == 1) { *ok = vals[0]; *oi = poss[0]; return; }
	{
		smart_str vl = {0}, pl = {0}, vt = {0}, pt = {0};
		V rk = nv(c, wdt, 2, dk), ri = nv(c, idt, 2, dk);

		for (int64_t r = 0; r < k; r++) {
			smart_str_append_printf(&vl, "%s%s", r ? ", " : "", vals[r].n); smart_str_append_printf(&vt, "%s%s", r ? ", " : "", TY(&vals[r]));
			smart_str_append_printf(&pl, "%s%s", r ? ", " : "", poss[r].n); smart_str_append_printf(&pt, "%s%s", r ? ", " : "", TY(&poss[r]));
		}
		smart_str_0(&vl); smart_str_0(&pl); smart_str_0(&vt); smart_str_0(&pt);
		E(c, "    %s = stablehlo.concatenate %s, dim = 1 : (%s) -> %s\n", rk.n, ZSTR_VAL(vl.s), ZSTR_VAL(vt.s), TY(&rk));
		E(c, "    %s = stablehlo.concatenate %s, dim = 1 : (%s) -> %s\n", ri.n, ZSTR_VAL(pl.s), ZSTR_VAL(pt.s), TY(&ri));
		smart_str_free(&vl); smart_str_free(&pl); smart_str_free(&vt); smart_str_free(&pt);
		*ok = rk; *oi = ri;
	}
}

/* topk(): the keys (Float16/BFloat16 in Float32) with their positions (Int64) along the axis, sorted in topk()'s order (largest or smallest first,
 * NaN the greatest, equal keys by position), and the first k of them. For a small k on a long axis, k reductions take the place of the sort
 * (k passes over the axis cost less than sorting it). The values and the indices are two steps over the same operand: sorted once (c->tk). */
static V topk_step(T *c, const sk_step *s, V x)
{
	int64_t k = s->iv[0];
	int ax = (int)s->iv[1], nd = x.nd, wdt = is_low(x.dt) ? SK_FLOAT32 : x.dt;
	bool largest = s->iv[2] != 0;
	char spec[256] = "";
	size_t sp = 0;
	uint32_t ci;
	V src, r;

	for (ci = 0; ci < c->ntk; ci++) if (c->tk[ci].slot == s->operands[0] && c->tk[ci].iv[0] == s->iv[0] && c->tk[ci].iv[1] == s->iv[1] && c->tk[ci].iv[2] == s->iv[2]) break;
	if (ci == c->ntk) {
		V ky = convert(c, x, wdt), ik, ii;

		if (c->ntk == 8) { fail(c, "too many topk operations in one module"); return x; }
		if (k <= 16 && x.d[ax] > 256) {   /* the axis last, the other dimensions as rows: [R, n] */
			int perm[ND], inv[ND], m = 0;
			int64_t R = 1, td[ND], bd[ND] = { 0 }, od[ND];
			char ps[128] = "", pi[128] = "";
			size_t pp = 0, pq = 0;
			V t = ky;

			for (int a = 0; a < nd; a++) if (a != ax) { perm[m++] = a; R *= x.d[a]; }
			perm[m] = ax;
			for (int a = 0; a < nd; a++) { td[a] = x.d[perm[a]]; inv[perm[a]] = a; pp += (size_t)snprintf(ps + pp, sizeof ps - pp, "%s%d", a ? ", " : "", perm[a]); }
			if (ax != nd - 1) {
				t = nv(c, wdt, nd, td);
				E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", t.n, ky.n, ps, TY(&ky), TY(&t));
			}
			topk_reduce(c, reshape_to(c, t, 2, (int64_t[]){ R, x.d[ax] }), k, largest, &ik, &ii);
			for (int a = 0; a < nd; a++) bd[a] = a == nd - 1 ? k : td[a];   /* back to the operand's layout, the axis now k long */
			ik = reshape_to(c, ik, nd, bd); ii = reshape_to(c, ii, nd, bd);
			if (ax != nd - 1) {
				V tk, ti;

				for (int a = 0; a < nd; a++) { od[a] = bd[inv[a]]; pq += (size_t)snprintf(pi + pq, sizeof pi - pq, "%s%d", a ? ", " : "", inv[a]); }
				tk = nv(c, wdt, nd, od); ti = nv(c, SK_INT64, nd, od);
				E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", tk.n, ik.n, pi, TY(&ik), TY(&tk));
				E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", ti.n, ii.n, pi, TY(&ii), TY(&ti));
				ik = tk; ii = ti;
			}
		} else {
			V io = nv(c, SK_INT64, nd, x.d);

			E(c, "    %s = stablehlo.iota dim = %d : %s\n", io.n, ax, TY(&io));
			sort_kv(c, ky, io, ax, largest, &ik, &ii);
		}
		c->tk[ci].slot = s->operands[0]; memcpy(c->tk[ci].iv, s->iv, sizeof c->tk[ci].iv); c->tk[ci].key = ik; c->tk[ci].idx = ii;
		c->ntk++;
	}
	src = s->op == SKOP_TOPK_INDICES ? c->tk[ci].idx : c->tk[ci].key;
	for (int a = 0; a < nd; a++) sp += (size_t)snprintf(spec + sp, sizeof spec - sp, "%s0:%" PRId64 ":1", a ? ", " : "", a == ax ? k : x.d[a]);
	r = nv(c, src.dt, s->ndim, s->dims);
	E(c, "    %s = stablehlo.slice %s [%s] : (%s) -> %s\n", r.n, src.n, spec, TY(&src), TY(&r));
	return convert(c, r, s->dtype);   /* the values in the dtype of x, the indices in Int64 */
}

/* update_slice(x, v, start): v written into x at start, per axis a constant or a 0-d integer operand (iv[2a + 1]: its operand; a value of the run:
 * the position of a KV cache). The region must fit: a run-time check where the start is a value of the run (stablehlo.dynamic_update_slice would
 * move it until the region fits) */
static V update_slice_step(T *c, const sk_step *s, V x, V v)
{
	char al[512] = "", ty[512] = "", msg[200];
	size_t p = 0, q = 0;
	V r;

	v = convert(c, v, x.dt);
	for (int a = 0; a < x.nd; a++) {
		V st;

		if (s->iv[2 * a + 1]) {
			st = convert(c, getv(c, s->operands[s->iv[2 * a + 1]]), SK_INT64);
			snprintf(msg, sizeof msg, "update_slice(): the region of length %" PRId64 " does not fit axis %d (length %" PRId64 ") at its start", v.d[a], a, x.d[a]);
			add_chk(c, bin(c, "and", cmp(c, "GE", st, konst(c, SK_INT64, 0, 0)), cmp(c, "LE", st, konst(c, SK_INT64, x.d[a] - v.d[a], 0))), msg);
		} else st = konst(c, SK_INT64, s->iv[2 * a], 0);
		p += snprintf(al + p, sizeof al - p, ", %s", st.n);
		q += snprintf(ty + q, sizeof ty - q, ", %s", TYS(SK_INT64));
	}
	r = nvlike(c, &x, x.dt);
	E(c, "    %s = stablehlo.dynamic_update_slice %s, %s%s : (%s, %s%s) -> %s\n", r.n, x.n, v.n, al, TY(&x), TY(&v), ty, TY(&r));
	return r;
}

/* ---- the step switch ---- */

typedef struct { T *c; int32_t *arg_slot; uint32_t narg, cap; bool *defined; char (*arg_ty)[200]; } G;
static _Thread_local G *cur_g;

/* the value of a slot; one not computed by the translated steps is an argument of the function (a captured tensor, an input, a scalar of the
 * run, a value computed outside) */
static V *getp(T *c, int32_t slot)
{
	G *g = cur_g;
	V *v = &c->val[slot];

	if (!g->defined[slot] && !v->n[0]) {
		const sk_step *s = &c->p->steps[slot];

		if (s->ndim < 0) { fail(c, "a value of unknown rank"); v->dt = SK_FLOAT32; snprintf(v->n, sizeof v->n, "%%bad"); return v; }
		if (s->dtype < 0 || !hlo_element_type(s->dtype)) { fail(c, "a value of dtype %s", s->dtype < 0 ? "unknown" : hlo_dt_name(s->dtype)); v->dt = SK_FLOAT32; snprintf(v->n, sizeof v->n, "%%bad"); return v; }
		v->dt = s->dtype; v->nd = s->ndim;
		for (int i = 0; i < s->ndim; i++) v->d[i] = s->dims[i];
		snprintf(v->n, sizeof v->n, "%%arg%u", g->narg);
		if (g->narg == g->cap) { g->cap = g->cap ? g->cap * 2 : 16; g->arg_slot = erealloc(g->arg_slot, g->cap * sizeof(int32_t)); g->arg_ty = erealloc(g->arg_ty, g->cap * sizeof *g->arg_ty); }
		g->arg_slot[g->narg] = slot;
		if (c->o->unpack4 && (v->dt == SK_UINT4 || v->dt == SK_INT4) && v->nd > 0 && v->d[v->nd - 1] > 0 && v->d[v->nd - 1] % 2 == 0) {
			/* 4-bit values come as their bytes ([..., n/2] UInt8, the first in the low nibble) and are unpacked here (XLA's host layout of
			 * a 4-bit buffer is a byte per value) */
			bool sgn = v->dt == SK_INT4;
			V by = *v, lo, hi, l2, h2, pr, out;
			int64_t n = v->d[v->nd - 1], d2[ND + 1], d1[ND];

			by.dt = SK_UINT8; by.d[by.nd - 1] = n / 2;
			snprintf(g->arg_ty[g->narg], sizeof g->arg_ty[0], "%s", TY(&by));
			lo = nvlike(c, &by, SK_UINT8); hi = nvlike(c, &by, SK_UINT8);
			E(c, "    %s = stablehlo.and %s, %s : %s\n", lo.n, by.n, fillt(c, konst(c, SK_UINT8, 15, 0), &by).n, TY(&by));
			E(c, "    %s = stablehlo.shift_right_logical %s, %s : %s\n", hi.n, by.n, fillt(c, konst(c, SK_UINT8, 4, 0), &by).n, TY(&by));
			for (int i = 0; i < by.nd; i++) d2[i] = by.d[i];
			d2[by.nd] = 1;
			l2 = reshape_to(c, lo, by.nd + 1, d2); h2 = reshape_to(c, hi, by.nd + 1, d2);
			d2[by.nd] = 2;
			pr = nv(c, SK_UINT8, by.nd + 1, d2);
			E(c, "    %s = stablehlo.concatenate %s, %s, dim = %d : (%s, %s) -> %s\n", pr.n, l2.n, h2.n, by.nd, TY(&l2), TY(&h2), TY(&pr));
			for (int i = 0; i < v->nd; i++) d1[i] = v->d[i];
			out = reshape_to(c, pr, v->nd, d1);
			if (sgn) {   /* two's complement nibbles: v - 16 where v >= 8 */
				V w = convert(c, out, SK_INT8), big = cmp(c, "GE", w, fillt(c, konst(c, SK_INT8, 8, 0), &w));
				out = sel(c, big, bin(c, "subtract", w, fillt(c, konst(c, SK_INT8, 16, 0), &w)), w);
			}
			*v = out;
		} else snprintf(g->arg_ty[g->narg], sizeof g->arg_ty[0], "%s", TY(v));
		g->narg++;
	}
	return v;
}
static V getv(T *c, int32_t slot) { return *getp(c, slot); }


/* arange: iota * step + start in Int64 (integer bounds) or Float64, then the dtype. The length is static; start and step are constants (iv[0],
 * iv[2]) or operands (iv[5]: a mask of start, stop, step that are; a value of the run) */
static V arange_step(T *c, const sk_step *s)
{
	bool is_f = s->iv[3];
	uint32_t mask = (uint32_t)s->iv[5], next = 0;
	int w = is_f ? SK_FLOAT64 : SK_INT64;
	V b[3], io = nv(c, w, 1, s->dims);

	for (int k = 0; k < 3; k++) {
		double f;

		if (mask & (1u << k)) b[k] = convert(c, getv(c, s->operands[next++]), w);
		else if (is_f) { memcpy(&f, &s->iv[k], 8); b[k] = konst(c, w, 0, f); }
		else b[k] = konst(c, w, s->iv[k], 0);
	}
	E(c, "    %s = stablehlo.iota dim = 0 : %s\n", io.n, TY(&io));
	return convert(c, bin(c, "add", bin(c, "multiply", io, fillt(c, b[2], &io)), fillt(c, b[0], &io)), s->dtype);
}

static V full_step(T *c, const sk_step *s)
{
	V k = konst(c, s->dtype, s->iv[s->niv - 1], s->fv), r;

	if (s->ndim == 0) return k;
	r = nv(c, s->dtype, s->ndim, s->dims);
	E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [] : (%s) -> %s\n", r.n, k.n, TYS(s->dtype), TY(&r));
	return r;
}

static V unary_step(T *c, const sk_step *s, V x)
{
	int out = s->dtype, wdt = is_low(out) ? SK_FLOAT32 : out;
	V r, xx;

	if (s->op == SKOP_NEG) {
		x = convert(c, x, out);
		if (is_uint(out)) return bin(c, "subtract", fillv(c, &x, 0, 0), x);
		return un(c, "negate", x);
	}
	xx = convert(c, x, wdt);
	switch (s->op) {
	case SKOP_EXP: r = un(c, "exponential", xx); break;
	case SKOP_LOG: r = un(c, "log", xx); break;
	case SKOP_SQRT: r = un(c, "sqrt", xx); break;
	case SKOP_SIN: r = un(c, "sine", xx); break;
	case SKOP_COS: r = un(c, "cosine", xx); break;
	case SKOP_TANH: r = un(c, "tanh", xx); break;
	case SKOP_SIGMOID: r = un(c, "logistic", xx); break;
	case SKOP_ERF: r = nvlike(c, &xx, xx.dt); E(c, "    %s = chlo.erf %s : %s -> %s\n", r.n, xx.n, TY(&xx), TY(&r)); break;
	case SKOP_RECIPROCAL: r = bin(c, "divide", fillv(c, &xx, 1, 1.0), xx); break;
	default: fail(c, "unary operation %d", s->op); return x;
	}
	return round_wide(c, r, out);
}

/* ---- XLA's cuDNN fused attention (hlo_opts.cudnn_attention: a backend that claims attention and attention_grad for it) ----
 * The custom calls and backend config of JAX's dot_product_attention(implementation='cudnn'), layout BNTH (ours: q [B, N, T, D]): forward
 * __cudnn$fmhaSoftmax (inference: [O, workspace]; training: [O, softmax statistics Float32 [B, N, T], workspace]), backward
 * __cudnn$fmhaSoftmaxBackward (q, k, v, statistics, dO, O -> dq, dk, dv, workspace). */
static void fmha_config(T *c, smart_str *b, const V *q, const V *k, double scale, bool causal, bool bwd)
{
	const char *et = q->dt == SK_BFLOAT16 ? "BF16" : "F16";
	const char *dn = bwd
		? "\\22bmm1_grad_gemm1_dot_dimension_numbers\\22: {\\22lhs_contracting_dimensions\\22: [\\222\\22], \\22rhs_contracting_dimensions\\22: [\\222\\22], \\22lhs_batch_dimensions\\22: [\\220\\22, \\221\\22], \\22rhs_batch_dimensions\\22: [\\220\\22, \\221\\22]}, "
		  "\\22bmm1_grad_gemm2_dot_dimension_numbers\\22: {\\22lhs_contracting_dimensions\\22: [\\223\\22], \\22rhs_contracting_dimensions\\22: [\\222\\22], \\22lhs_batch_dimensions\\22: [\\220\\22, \\221\\22], \\22rhs_batch_dimensions\\22: [\\220\\22, \\221\\22]}, "
		  "\\22bmm2_grad_gemm1_dot_dimension_numbers\\22: {\\22lhs_contracting_dimensions\\22: [\\222\\22], \\22rhs_contracting_dimensions\\22: [\\222\\22], \\22lhs_batch_dimensions\\22: [\\220\\22, \\221\\22], \\22rhs_batch_dimensions\\22: [\\220\\22, \\221\\22]}, "
		  "\\22bmm2_grad_gemm2_dot_dimension_numbers\\22: {\\22lhs_contracting_dimensions\\22: [\\223\\22], \\22rhs_contracting_dimensions\\22: [\\223\\22], \\22lhs_batch_dimensions\\22: [\\220\\22, \\221\\22], \\22rhs_batch_dimensions\\22: [\\220\\22, \\221\\22]}, "
		: "\\22bmm1_dot_dimension_numbers\\22: {\\22lhs_contracting_dimensions\\22: [\\223\\22], \\22rhs_contracting_dimensions\\22: [\\223\\22], \\22lhs_batch_dimensions\\22: [\\220\\22, \\221\\22], \\22rhs_batch_dimensions\\22: [\\220\\22, \\221\\22]}, "
		  "\\22bmm2_dot_dimension_numbers\\22: {\\22lhs_contracting_dimensions\\22: [\\223\\22], \\22rhs_contracting_dimensions\\22: [\\222\\22], \\22lhs_batch_dimensions\\22: [\\220\\22, \\221\\22], \\22rhs_batch_dimensions\\22: [\\220\\22, \\221\\22]}, ";
	(void)c;
	smart_str_append_printf(b, "{\\22operation_queue_id\\22: \\220\\22, \\22cudnn_fmha_backend_config\\22: {\\22algorithm\\22: {\\22algo_id\\22: \\220\\22, \\22math_type\\22: \\22TENSOR_OP_MATH\\22, "
		"\\22tuning_knobs\\22: {\\2217\\22: \\221\\22, \\2224\\22: \\220\\22}, \\22is_cudnn_frontend\\22: true, \\22workspace_size\\22: \\220\\22}, \\22fmha_scale\\22: %.17g, "
		"\\22intermediate_tensor_shape\\22: {\\22element_type\\22: \\22%s\\22, \\22dimensions\\22: [\\22%" PRId64 "\\22, \\22%" PRId64 "\\22, \\22%" PRId64 "\\22, \\22%" PRId64 "\\22], \\22tuple_shapes\\22: [], "
		"\\22layout\\22: {\\22dim_level_types\\22: [], \\22dim_unique\\22: [], \\22dim_ordered\\22: [], \\22minor_to_major\\22: [\\223\\22, \\222\\22, \\221\\22, \\220\\22], \\22tiles\\22: [], "
		"\\22element_size_in_bits\\22: \\220\\22, \\22memory_space\\22: \\220\\22, \\22index_primitive_type\\22: \\22PRIMITIVE_TYPE_INVALID\\22, \\22pointer_primitive_type\\22: \\22PRIMITIVE_TYPE_INVALID\\22, "
		"\\22dynamic_shape_metadata_prefix_bytes\\22: \\220\\22}, \\22is_dynamic_dimension\\22: [false, false, false, false]}, \\22is_flash_attention\\22: true, \\22mask_type\\22: \\22%s\\22, "
		"%s\\22dropout_rate\\22: 0.0, \\22seed\\22: 42, \\22sliding_window_length\\22: 0, \\22max_seg_per_batch\\22: 1, \\22is_paged_attention\\22: false}}",
		scale, et, q->d[0], q->d[1], q->d[2], k->d[2], causal ? "CAUSAL" : "NO_MASK", dn);
}

#define L4 "dense<[3, 2, 1, 0]> : tensor<4xindex>"
static V fmha_step(T *c, const sk_step *s, int slot)
{
	V q = OPV(0), k = OPV(1), v = OPV(2), r;
	double scale = 0;
	bool causal = false;
	smart_str cfg = {0};

	for (uint32_t a = 0; a < s->nattrs; a++) {
		if (!strcmp(s->attrs[a].name, "scale")) scale = s->attrs[a].kind == SK_ATTR_FLOAT ? s->attrs[a].u.f : (double)s->attrs[a].u.i;
		if (!strcmp(s->attrs[a].name, "causal")) causal = s->attrs[a].kind == SK_ATTR_BOOL ? s->attrs[a].u.b : s->attrs[a].u.i != 0;
	}
	if (s->op == SKOP_ATTENTION) {   /* [O, workspace] */
		int64_t od[4] = { q.d[0], q.d[1], q.d[2], v.d[3] };
		r = nv(c, q.dt, 4, od);
		fmha_config(c, &cfg, &q, &k, scale, causal, false);
		E(c, "    %s:2 = stablehlo.custom_call @__cudnn$fmhaSoftmax(%s, %s, %s) {api_version = 2 : i32, backend_config = \"%s\", operand_layouts = [" L4 ", " L4 ", " L4 "], "
			"result_layouts = [" L4 ", dense<0> : tensor<1xindex>]} : (%s, %s, %s) -> (%s, tensor<0xui8>)\n", r.n, q.n, k.n, v.n, ZSTR_VAL(cfg.s), TY(&q), TY(&k), TY(&v), TY(&r));
		smart_str_free(&cfg);
		strcat(r.n, "#0");
		return r;
	}
	/* attention_grad: the forward for training (O and the statistics), then the backward */
	V dy = OPV(3);
	int64_t od[4] = { q.d[0], q.d[1], q.d[2], v.d[3] }, sd[3] = { q.d[0], q.d[1], q.d[2] };
	V o = nv(c, q.dt, 4, od), st = nv(c, SK_FLOAT32, 3, sd), g = nv(c, q.dt, 4, q.d);
	dy = convert(c, dy, q.dt);
	fmha_config(c, &cfg, &q, &k, scale, causal, false);
	E(c, "    %s:3 = stablehlo.custom_call @__cudnn$fmhaSoftmax(%s, %s, %s) {api_version = 2 : i32, backend_config = \"%s\", operand_layouts = [" L4 ", " L4 ", " L4 "], "
		"result_layouts = [" L4 ", dense<[2, 1, 0]> : tensor<3xindex>, dense<0> : tensor<1xindex>]} : (%s, %s, %s) -> (%s, %s, tensor<0xui8>)\n", o.n, q.n, k.n, v.n, ZSTR_VAL(cfg.s),
		TY(&q), TY(&k), TY(&v), TY(&o), TY(&st));
	smart_str_free(&cfg);
	char on[32], sn[32];
	snprintf(on, sizeof on, "%s#0", o.n); snprintf(sn, sizeof sn, "%s#1", o.n);
	fmha_config(c, &cfg, &q, &k, scale, causal, true);
	char tq[96], tk[96], tv[96], ts[96], to[96];   /* (TY() has a few buffers only) */
	snprintf(tq, sizeof tq, "%s", TY(&q)); snprintf(tk, sizeof tk, "%s", TY(&k)); snprintf(tv, sizeof tv, "%s", TY(&v)); snprintf(ts, sizeof ts, "%s", TY(&st)); snprintf(to, sizeof to, "%s", TY(&o));
	E(c, "    %s:4 = stablehlo.custom_call @__cudnn$fmhaSoftmaxBackward(%s, %s, %s, %s, %s, %s) {api_version = 2 : i32, backend_config = \"%s\", operand_layouts = [" L4 ", " L4 ", " L4 ", "
		"dense<[2, 1, 0]> : tensor<3xindex>, " L4 ", " L4 "], result_layouts = [" L4 ", " L4 ", " L4 ", dense<0> : tensor<1xindex>]} : (%s, %s, %s, %s, %s, %s) -> (%s, %s, %s, tensor<0xui8>)\n",
		g.n, q.n, k.n, v.n, sn, dy.n, on, ZSTR_VAL(cfg.s), tq, tk, tv, ts, to, to, tq, tk, tv);
	smart_str_free(&cfg);
	(void)slot;
	return g;   /* (the group: RESULT steps read #0, #1, #2) */
}

const int64_t *hlo_shard_axes(const sk_step *s)
{
	if (s->kind != SK_STEP_OP || s->op != SKOP_SHARD) return NULL;
	for (uint32_t a = 0; a < s->nattrs; a++) if (!strcmp(s->attrs[a].name, "axes")) return s->attrs[a].u.ints.data;
	return NULL;
}

const int64_t *hlo_arg_axes(const sk_program *p, int32_t slot)
{
	for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_SHARD && (int32_t)p->steps[i].operands[0] == slot) return hlo_shard_axes(&p->steps[i]);
	return NULL;
}

/* #sdy.sharding<@mesh, [{"a0"}, {}]>: per dimension the mesh axis it is split along (axes NULL: whole) */
static void sdy_sharding(smart_str *s, const int64_t *axes, int nd)
{
	smart_str_appends(s, "#sdy.sharding<@mesh, [");
	for (int d = 0; d < nd; d++) {
		if (d) smart_str_appends(s, ", ");
		if (axes && axes[d] >= 0) smart_str_append_printf(s, "{\"a%" PRId64 "\"}", axes[d]);
		else smart_str_appends(s, "{}");
	}
	smart_str_appends(s, "]>");
}


/* ---- control flow ----
 * A scan, a while_loop and a cond have a body (a program of their own) that becomes a region of a stablehlo.while or stablehlo.if. A region is
 * translated with a context of its own; its run-time checks leave it as extra results (a loop carries them, and-ed per iteration). */

static void step_op(T *c, int slot);
static int64_t sattr(const sk_step *s, const char *n, int64_t def)
{
	for (uint32_t a = 0; a < s->nattrs; a++) if (!strcmp(s->attrs[a].name, n)) return s->attrs[a].kind == SK_ATTR_BOOL ? s->attrs[a].u.b : s->attrs[a].u.i;
	return def;
}

/* the steps of a control flow body bp that the wanted outputs need (want: NULL all), translated into c's text as the inside of a region: INPUT
 * step k takes in[k] (values of the enclosing scope, or the region's arguments); out[k]: output k's value. The body's constants and small
 * tensors become constants of the region. The region's checks: *nchk values of it (0-d Bool) in *chk, their messages in *msg (owned by c) */
static void region(T *c, const sk_program *bp, const V *in, uint32_t nin, const bool *want, V *out, V **chk, const char ***msg, uint32_t *nchk)
{
	T b;
	G gb, *outer = cur_g;
	hlo_opts o2 = *c->o;
	uint32_t ns = bp->nsteps ? bp->nsteps : 1;
	int32_t *st = emalloc(ns * sizeof(int32_t));
	uint32_t sp = 0;
	uint8_t *need = ecalloc(ns, 1);

	memset(&b, 0, sizeof b);
	memset(&gb, 0, sizeof gb);
	o2.alias_output = NULL; o2.nmesh = 0;
	b.p = bp; b.o = &o2; b.err = c->err; b.errlen = c->errlen; b.uniq = c->uniq;
	b.val = ecalloc(ns, sizeof(V));
	gb.c = &b;
	gb.defined = ecalloc(ns, 1);
	for (uint32_t k = 0; k < bp->noutputs; k++) if (!want || want[k]) { if (sp < ns) st[sp++] = bp->outputs[k]; }
	while (sp) {   /* (the steps the wanted outputs read) */
		int32_t i = st[--sp];
		if (need[i]) continue;
		need[i] = 1;
		const sk_step *q = &bp->steps[i];
		if (q->kind == SK_STEP_OP) for (uint32_t j = 0; j < q->noperands; j++) {
			if (sp == ns) { ns *= 2; st = erealloc(st, ns * sizeof(int32_t)); }
			st[sp++] = q->operands[j];
		}
	}
	for (uint32_t i = 0; i < bp->nsteps; i++) if (need[i] && bp->steps[i].kind == SK_STEP_OP && bp->steps[i].op != SKOP_CONSTANT) gb.defined[i] = true;
	cur_g = &gb;
	for (uint32_t i = 0; i < bp->nsteps && !b.failed; i++) {
		const sk_step *q = &bp->steps[i];
		if (!need[i]) continue;
		if (q->kind != SK_STEP_OP || q->op != SKOP_RESULT) static_step(&b, q);
		if (q->kind == SK_STEP_OP && q->op == SKOP_CONSTANT) {   /* a fixed value of the body */
			const sk_scalar *sv = bp->scalar_values ? &bp->scalar_values[q->index] : NULL;
			if (q->dtype < 0 || !sv) { fail(&b, "control flow: a constant of the body without a dtype or a value"); break; }
			b.val[i] = konst(&b, q->dtype, sv->i, sv->d);
		} else if (q->kind == SK_STEP_PARAM) {   /* a tensor a decomposition made: a constant of the body */
			const DLManagedTensorVersioned *m = bp->params ? bp->params[q->index] : NULL;
			size_t nb = hlo_dt_size(q->dtype);
			for (int a = 0; a < q->ndim; a++) nb *= (size_t)q->dims[a];
			if (!m || m->dl_tensor.device.device_type != kDLCPU || nb > (1u << 20) || q->dtype == SK_UINT4 || q->dtype == SK_INT4) { fail(&b, "control flow: a tensor in the body that is not a small host constant"); break; }
			const DLTensor *t = &m->dl_tensor;
			int64_t acc = 1;
			bool contig = true;
			for (int a = t->ndim - 1; a >= 0; a--) { if (t->strides && t->shape[a] > 1 && t->strides[a] != acc) contig = false; acc *= t->shape[a]; }
			if (!contig) { fail(&b, "control flow: a strided tensor in the body"); break; }
			const uint8_t *src = (const uint8_t *)t->data + t->byte_offset;
			char *hex = emalloc(nb * 2 + 1);
			for (size_t k = 0; k < nb; k++) snprintf(hex + 2 * k, 3, "%02X", src[k]);
			V v = nv(&b, q->dtype, q->ndim, q->dims);
			E(&b, "    %s = stablehlo.constant dense<\"0x%s\"> : %s\n", v.n, hex, TY(&v));
			efree(hex);
			b.val[i] = v;
		} else if (q->kind == SK_STEP_INPUT) {
			if (q->index < 0 || (uint32_t)q->index >= nin || !in[q->index].n[0]) { fail(&b, "control flow: the body reads a value it was not given"); break; }
			b.val[i] = in[q->index];
		}
	}
	for (uint32_t i = 0; i < bp->nsteps && !b.failed; i++) if (gb.defined[i]) step_op(&b, (int)i);
	if (gb.narg && !b.failed) fail(&b, "control flow: the body reads a value it was not given");
	for (uint32_t k = 0; k < bp->noutputs && !b.failed; k++) if (!want || want[k]) out[k] = getv(&b, bp->outputs[k]);
	cur_g = outer;
	c->uniq = b.uniq;
	*chk = NULL; *msg = NULL; *nchk = 0;
	if (b.failed) c->failed = true;
	else {
		if (b.b.s) smart_str_appendl(&c->b, ZSTR_VAL(b.b.s), ZSTR_LEN(b.b.s));
		if (b.nchk) {
			*chk = emalloc(b.nchk * sizeof(V));
			*msg = emalloc(b.nchk * sizeof(char *));
			for (uint32_t k = 0; k < b.nchk; k++) { (*chk)[k] = b.chk[k]; (*msg)[k] = own(c, b.chk_msg[k]); }
			*nchk = b.nchk;
		}
	}
	smart_str_free(&b.b);
	for (uint32_t i = 0; i < b.narena; i++) efree(b.arena[i]);
	if (b.arena) efree(b.arena);
	if (b.chk) efree(b.chk);
	if (b.chk_msg) efree(b.chk_msg);
	if (gb.arg_slot) efree(gb.arg_slot);
	if (gb.arg_ty) efree(gb.arg_ty);
	efree(b.val); efree(gb.defined); efree(need); efree(st);
}

/* a value of a region as its name and type alone (its other names belong to the scope it was made in) */
static V plain(V v, const char *name)
{
	V r;
	memset(&r, 0, sizeof r);
	r.dt = v.dt; r.nd = v.nd;
	memcpy(r.d, v.d, sizeof r.d);
	snprintf(r.n, sizeof r.n, "%s", name ? name : v.n);
	return r;
}

/* the loop state's check carries: "%w<u>_<at + j> = true" and their types; after the loop, result at + j of %w<u> is check j of c */
static void chk_carries(T *c, smart_str *init, smart_str *ty, unsigned u, uint32_t at, uint32_t nchk)
{
	V t;

	if (!nchk) return;
	t = konst(c, SK_BOOL, 1, 0);
	for (uint32_t j = 0; j < nchk; j++) {
		smart_str_append_printf(init, ", %%w%u_%u = %s", u, at + j, t.n);
		smart_str_appends(ty, ", tensor<i1>");
	}
}
static void chk_and(T *c, unsigned u, uint32_t at, const V *chk, uint32_t nchk, smart_str *ret)   /* (in the loop's body: carry and this iteration's) */
{
	for (uint32_t j = 0; j < nchk; j++) {
		V a = nv(c, SK_BOOL, 0, NULL);
		E(c, "    %s = stablehlo.and %%w%u_%u, %s : tensor<i1>\n", a.n, u, at + j, chk[j].n);
		smart_str_append_printf(ret, ", %s", a.n);
	}
}
static void chk_after(T *c, const char *group, uint32_t at, const char *const *msg, uint32_t nchk)   /* (the loop's or the if's results) */
{
	for (uint32_t j = 0; j < nchk; j++) {
		V ok = nv(c, SK_BOOL, 0, NULL);
		snprintf(ok.n, sizeof ok.n, "%s#%u", group, at + j);
		add_chk(c, ok, msg[j]);
	}
}

/* a scan: one stablehlo.while over (the counter, the carries, the stacked operands, the loop-invariant values, the stacked results, the body's
 * checks). Its body takes row i of each stacked operand (dynamic_slice), runs the step's program as a region and writes row i of each stacked
 * result (dynamic_update_slice) */
static void scan_step(T *c, const sk_step *s, int slot)
{
	const sk_program *bp = s->body;
	int64_t n = sattr(s, "length", 0);
	bool rev = sattr(s, "reverse", 0) != 0;
	uint32_t nc = (uint32_t)sattr(s, "ncarry", 0), nx = (uint32_t)sattr(s, "nxs", 0), nin = s->noperands, ny, ns, nchk = 0;
	unsigned u = c->uniq++;
	V *st, *in, *out, *chk = NULL, r;
	const char **msg = NULL;
	smart_str outer, body = {0}, ty = {0}, init = {0}, ret = {0};

	if (!bp) { fail(c, "scan: no body"); return; }
	ny = bp->noutputs - nc;
	ns = 1 + nin + ny;
	st = emalloc(ns * sizeof(V));
	in = ecalloc(nin + 1, sizeof(V));
	out = ecalloc(bp->noutputs + 1, sizeof(V));
	st[0] = konst(c, SK_INT64, 0, 0);   /* the initial state */
	for (uint32_t k = 0; k < nin; k++) st[1 + k] = getv(c, s->operands[k]);
	for (uint32_t k = 0; k < ny; k++) {
		const sk_step *y = &bp->steps[bp->outputs[nc + k]];
		int64_t d[ND + 1];
		d[0] = n;
		for (int a = 0; a < y->ndim; a++) d[a + 1] = y->dims[a];
		V z = nv(c, y->dtype, y->ndim + 1, d);
		st[1 + nin + k] = fillv(c, &z, 0, 0.0);
	}
	if (c->failed) goto done;
	/* the body, as a text of its own (the loop carries its checks: known once it is translated) */
	outer = c->b;
	c->b = (smart_str){0};
	{
		char nm[24];
		V idx, zero;

		snprintf(nm, sizeof nm, "%%w%u_0", u);
		idx = plain(st[0], nm);
		zero = konst(c, SK_INT64, 0, 0);
		if (rev) {   /* row n - 1 - i */
			V last = konst(c, SK_INT64, n - 1, 0);
			idx = bin(c, "subtract", last, idx);
		}
		for (uint32_t k = 0; k < nin; k++) {
			snprintf(nm, sizeof nm, "%%w%u_%u", u, 1 + k);
			in[k] = plain(st[1 + k], nm);
			if (k >= nc && k < nc + nx) {   /* row idx of a stacked operand */
				V xs = in[k], sl;
				int64_t d1[ND + 1];
				smart_str ix = {0}, it = {0}, sz = {0};
				d1[0] = 1;
				for (int a = 1; a < xs.nd; a++) d1[a] = xs.d[a];
				sl = nv(c, xs.dt, xs.nd, d1);
				for (int a = 0; a < xs.nd; a++) {
					smart_str_append_printf(&ix, ", %s", a ? zero.n : idx.n);
					smart_str_appends(&it, ", tensor<i64>");
					smart_str_append_printf(&sz, "%s%" PRId64, a ? ", " : "", d1[a]);
				}
				smart_str_0(&ix); smart_str_0(&it); smart_str_0(&sz);
				E(c, "    %s = stablehlo.dynamic_slice %s%s, sizes = [%s] : (%s%s) -> %s\n", sl.n, xs.n, ZSTR_VAL(ix.s), ZSTR_VAL(sz.s), TY(&xs), ZSTR_VAL(it.s), TY(&sl));
				smart_str_free(&ix); smart_str_free(&it); smart_str_free(&sz);
				in[k] = reshape_to(c, sl, xs.nd - 1, xs.d + 1);
			}
		}
		region(c, bp, in, nin, NULL, out, &chk, &msg, &nchk);
		if (!c->failed) {
			V one = konst(c, SK_INT64, 1, 0), i2 = nv(c, SK_INT64, 0, NULL);
			E(c, "    %s = stablehlo.add %%w%u_0, %s : tensor<i64>\n", i2.n, u, one.n);
			smart_str_appends(&ret, i2.n);
			for (uint32_t k = 0; k < nc; k++) smart_str_append_printf(&ret, ", %s", out[k].n);
			for (uint32_t k = nc; k < nin; k++) smart_str_append_printf(&ret, ", %%w%u_%u", u, 1 + k);   /* (the stacked operands and the invariants as they are) */
			for (uint32_t k = 0; k < ny; k++) {   /* row idx of each stacked result */
				V y = out[nc + k], acc = st[1 + nin + k], up, nw;
				int64_t d1[ND + 1];
				smart_str ix = {0}, it = {0};
				snprintf(acc.n, sizeof acc.n, "%%w%u_%u", u, 1 + nin + k);
				d1[0] = 1;
				for (int a = 0; a < y.nd; a++) d1[a + 1] = y.d[a];
				up = reshape_to(c, y, y.nd + 1, d1);
				nw = nvlike(c, &acc, acc.dt);
				for (int a = 0; a < acc.nd; a++) { smart_str_append_printf(&ix, ", %s", a ? zero.n : idx.n); smart_str_appends(&it, ", tensor<i64>"); }
				smart_str_0(&ix); smart_str_0(&it);
				E(c, "    %s = stablehlo.dynamic_update_slice %s, %s%s : (%s, %s%s) -> %s\n", nw.n, acc.n, up.n, ZSTR_VAL(ix.s), TY(&acc), TY(&up), ZSTR_VAL(it.s), TY(&nw));
				smart_str_free(&ix); smart_str_free(&it);
				smart_str_append_printf(&ret, ", %s", nw.n);
			}
			chk_and(c, u, ns, chk, nchk, &ret);
		}
	}
	body = c->b;
	c->b = outer;
	if (c->failed) goto done;
	for (uint32_t k = 0; k < ns; k++) {
		if (k) { smart_str_appends(&ty, ", "); smart_str_appends(&init, ", "); }
		smart_str_appends(&ty, TY(&st[k]));
		smart_str_append_printf(&init, "%%w%u_%u = %s", u, k, st[k].n);
	}
	chk_carries(c, &init, &ty, u, ns, nchk);
	smart_str_0(&ty); smart_str_0(&init); smart_str_0(&ret);
	E(c, "    %%w%u:%u = stablehlo.while(%s) : %s\n     cond {\n", u, ns + nchk, ZSTR_VAL(init.s), ZSTR_VAL(ty.s));
	E(c, "      %%w%u_n = stablehlo.constant dense<%" PRId64 "> : tensor<i64>\n", u, n);
	E(c, "      %%w%u_lt = stablehlo.compare LT, %%w%u_0, %%w%u_n, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>\n", u, u, u);
	E(c, "      stablehlo.return %%w%u_lt : tensor<i1>\n    } do {\n", u);
	smart_str_append_smart_str(&c->b, &body);
	E(c, "    stablehlo.return %s : %s\n    }\n", ZSTR_VAL(ret.s), ZSTR_VAL(ty.s));
	{
		char g[24];
		snprintf(g, sizeof g, "%%w%u", u);
		chk_after(c, g, ns, msg, nchk);
	}
	memset(&r, 0, sizeof r);
	r.dt = -1;
	snprintf(r.n, sizeof r.n, "%%w%u", u);
	c->val[slot] = r;
done:
	smart_str_free(&body); smart_str_free(&ty); smart_str_free(&init); smart_str_free(&ret);
	efree(st); efree(in); efree(out);
	if (chk) efree(chk);
	if (msg) efree(msg);
}

/* the carries of a while_loop step that its loop carries (live[k]): the caller's, the counter, and the stacks some RESULT step of p reads;
 * returns how many */
static uint32_t while_live(const sk_program *p, int slot, bool *live, uint32_t n0)
{
	int32_t ctr = (int32_t)sattr(&p->steps[slot], "counter", -1);
	uint32_t n = 0;
	for (uint32_t j = 0; j < n0; j++) live[j] = ctr < 0 || (int32_t)j <= ctr;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *q = &p->steps[i];
		if (q->kind == SK_STEP_OP && q->op == SKOP_RESULT && q->operands[0] == slot && q->iv[0] >= 0 && (uint64_t)q->iv[0] < n0) live[q->iv[0]] = true;
	}
	for (uint32_t j = 0; j < n0; j++) n += live[j];
	return n;
}

/* a while_loop: one stablehlo.while over (the live carries, the loop-invariant values, the body's checks); its cond region computes the body's
 * predicate (and the counter's bound), its body region the next carries */
static void while_step(T *c, const sk_step *s, int slot)
{
	const sk_program *bp = s->body;
	uint32_t n0 = (uint32_t)sattr(s, "ncarry", 0), nf = s->noperands - n0, nl, ns, nchk = 0, ncc = 0;
	int64_t mt = sattr(s, "max_trips", -1);
	int32_t ctr = (int32_t)sattr(s, "counter", -1);
	unsigned u = c->uniq++;
	bool *live, *want;
	V *st, *in, *out, *chk = NULL, *cchk = NULL, r;
	const char **msg = NULL, **cmsg = NULL;
	uint32_t *pos;
	smart_str outer, ctext = {0}, btext = {0}, ty = {0}, init = {0}, ret = {0};

	if (!bp || bp->noutputs != 1 + n0) { fail(c, "while_loop: no body"); return; }
	live = ecalloc(n0 ? n0 : 1, sizeof(bool));
	pos = ecalloc(n0 + nf + 1, sizeof(uint32_t));
	nl = while_live(c->p, slot, live, n0);
	ns = nl + nf;
	st = ecalloc(ns + 1, sizeof(V));
	in = ecalloc(n0 + nf + 1, sizeof(V));
	out = ecalloc(bp->noutputs, sizeof(V));
	want = ecalloc(bp->noutputs, sizeof(bool));
	{
		uint32_t q = 0;
		for (uint32_t k = 0; k < n0 + nf; k++) {
			if (k < n0 && !live[k]) continue;
			pos[k] = q;
			st[q++] = getv(c, s->operands[k]);
		}
	}
	if (c->failed) goto done;
	for (uint32_t k = 0; k < n0 + nf; k++) {
		char nm[24];
		if (k < n0 && !live[k]) continue;
		snprintf(nm, sizeof nm, "%%w%u_%u", u, pos[k]);
		in[k] = plain(st[pos[k]], nm);
	}
	outer = c->b;
	c->b = (smart_str){0};   /* the cond region */
	want[0] = true;
	region(c, bp, in, n0 + nf, want, out, &cchk, &cmsg, &ncc);
	if (ncc) fail(c, "while_loop: its predicate computes something that is checked at run time (%s): a cond region has no results to report it", cmsg[0]);
	if (!c->failed) {
		V p = out[0];
		if (ctr >= 0) {   /* and the counter below max_trips */
			V m = konst(c, SK_INT64, mt, 0), lt = nv(c, SK_BOOL, 0, NULL), both = nv(c, SK_BOOL, 0, NULL);
			E(c, "    %s = stablehlo.compare LT, %s, %s, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>\n", lt.n, in[ctr].n, m.n);
			E(c, "    %s = stablehlo.and %s, %s : tensor<i1>\n", both.n, p.n, lt.n);
			p = both;
		}
		E(c, "      stablehlo.return %s : tensor<i1>\n", p.n);
	}
	ctext = c->b;
	c->b = (smart_str){0};   /* the body region */
	if (!c->failed) {
		uint32_t q = 0;
		want[0] = false;
		for (uint32_t j = 0; j < n0; j++) want[1 + j] = live[j];
		region(c, bp, in, n0 + nf, want, out, &chk, &msg, &nchk);
		for (uint32_t j = 0; j < n0 && !c->failed; j++) if (live[j]) smart_str_append_printf(&ret, "%s%s", q++ ? ", " : "", out[1 + j].n);
		for (uint32_t k = 0; k < nf; k++) smart_str_append_printf(&ret, "%s%s", q++ ? ", " : "", in[n0 + k].n);
		if (!c->failed) chk_and(c, u, ns, chk, nchk, &ret);
	}
	btext = c->b;
	c->b = outer;
	if (c->failed) goto done;
	for (uint32_t k = 0; k < ns; k++) {
		if (k) { smart_str_appends(&ty, ", "); smart_str_appends(&init, ", "); }
		smart_str_appends(&ty, TY(&st[k]));
		smart_str_append_printf(&init, "%%w%u_%u = %s", u, k, st[k].n);
	}
	chk_carries(c, &init, &ty, u, ns, nchk);
	smart_str_0(&ty); smart_str_0(&init); smart_str_0(&ret);
	E(c, "    %%w%u:%u = stablehlo.while(%s) : %s\n     cond {\n", u, ns + nchk, ZSTR_VAL(init.s), ZSTR_VAL(ty.s));
	smart_str_append_smart_str(&c->b, &ctext);
	E(c, "    } do {\n");
	smart_str_append_smart_str(&c->b, &btext);
	E(c, "    stablehlo.return %s : %s\n    }\n", ZSTR_VAL(ret.s), ZSTR_VAL(ty.s));
	{
		char g[24];
		snprintf(g, sizeof g, "%%w%u", u);
		chk_after(c, g, ns, msg, nchk);
	}
	memset(&r, 0, sizeof r);
	r.dt = -1;
	snprintf(r.n, sizeof r.n, "%%w%u", u);
	c->val[slot] = r;
done:
	smart_str_free(&ctext); smart_str_free(&btext); smart_str_free(&ty); smart_str_free(&init); smart_str_free(&ret);
	efree(live); efree(pos); efree(st); efree(in); efree(out); efree(want);
	if (chk) efree(chk);
	if (msg) efree(msg);
	if (cchk) efree(cchk);
	if (cmsg) efree(cmsg);
}

/* a cond: one stablehlo.if; its regions are the branches (they read the operands from the enclosing scope). Each branch's checks are results of
 * the if, the other branch gives true for them */
static void cond_step(T *c, const sk_step *s, int slot)
{
	const sk_program *bp = s->body;
	uint32_t no = (uint32_t)sattr(s, "nout", 0), nin = s->noperands - 1, nchk[2] = { 0, 0 };
	unsigned u = c->uniq++;
	V pr, *in, *out, *chk[2] = { NULL, NULL }, r;
	const char **msg[2] = { NULL, NULL };
	bool *want;
	smart_str outer, text[2] = { {0}, {0} }, ty = {0};

	if (!bp || bp->noutputs != 2 * no) { fail(c, "cond: no body"); return; }
	pr = getv(c, s->operands[0]);
	in = ecalloc(nin + 1, sizeof(V));
	out = ecalloc(2 * no, sizeof(V));
	want = ecalloc(2 * no, sizeof(bool));
	for (uint32_t k = 0; k < nin; k++) in[k] = getv(c, s->operands[1 + k]);
	for (uint32_t k = 0; k < no; k++) {
		const sk_step *q = &bp->steps[bp->outputs[k]];
		if (k) smart_str_appends(&ty, ", ");
		smart_str_appends(&ty, TYD(q->dtype, q->ndim, q->dims));
	}
	outer = c->b;
	for (int br = 0; br < 2 && !c->failed; br++) {
		c->b = (smart_str){0};
		for (uint32_t k = 0; k < 2 * no; k++) want[k] = (k < no) == (br == 0);
		region(c, bp, in, nin, want, out, &chk[br], &msg[br], &nchk[br]);
		text[br] = c->b;
	}
	for (uint32_t j = 0; j < nchk[0] + nchk[1]; j++) smart_str_appends(&ty, ", tensor<i1>");
	smart_str_0(&ty);
	for (int br = 0; br < 2 && !c->failed; br++) {   /* the branch's results: its outputs, the checks of branch 0, those of branch 1 */
		c->b = text[br];
		V t = nchk[0] + nchk[1] ? konst(c, SK_BOOL, 1, 0) : (V){0};
		E(c, "    \"stablehlo.return\"(");
		for (uint32_t k = 0; k < no; k++) E(c, "%s%s", k ? ", " : "", out[br * no + k].n);
		for (int q = 0; q < 2; q++) for (uint32_t j = 0; j < nchk[q]; j++) E(c, ", %s", q == br ? chk[q][j].n : t.n);
		E(c, ") : (%s) -> ()\n", ZSTR_VAL(ty.s));
		text[br] = c->b;
	}
	c->b = outer;
	if (c->failed) goto done;
	E(c, "    %%c%u:%u = \"stablehlo.if\"(%s) ({\n", u, no + nchk[0] + nchk[1], pr.n);
	smart_str_append_smart_str(&c->b, &text[0]);
	E(c, "    }, {\n");
	smart_str_append_smart_str(&c->b, &text[1]);
	E(c, "    }) : (tensor<i1>) -> (%s)\n", ZSTR_VAL(ty.s));
	{
		char g[24];
		snprintf(g, sizeof g, "%%c%u", u);
		chk_after(c, g, no, msg[0], nchk[0]);
		chk_after(c, g, no + nchk[0], msg[1], nchk[1]);
	}
	memset(&r, 0, sizeof r);
	r.dt = -1;
	snprintf(r.n, sizeof r.n, "%%c%u", u);
	c->val[slot] = r;
done:
	smart_str_free(&ty); smart_str_free(&text[0]); smart_str_free(&text[1]);
	efree(in); efree(out); efree(want);
	for (int q = 0; q < 2; q++) { if (chk[q]) efree(chk[q]); if (msg[q]) efree(msg[q]); }
}

static void step_op(T *c, int slot)
{
	const sk_step *s = &c->p->steps[slot];
	V r;

	switch (s->op) {
	case SKOP_CONSTANT: fail(c, "internal: a CONSTANT in the translated steps"); return;
	case SKOP_ATTENTION: case SKOP_ATTENTION_GRAD:
		if (!c->o->cudnn_attention) { fail(c, "%s: a named operation (the backend gets its decomposition unless it claims it)", s->op == SKOP_ATTENTION ? "attention" : "attention_grad"); return; }
		c->val[slot] = fmha_step(c, s, slot);
		return;
	case SKOP_SCAN: scan_step(c, s, slot); return;
	case SKOP_WHILE_LOOP: while_step(c, s, slot); return;
	case SKOP_COND: cond_step(c, s, slot); return;
	case SKOP_RESULT:
		if (c->p->steps[s->operands[0]].op == SKOP_WHILE_LOOP || c->p->steps[s->operands[0]].op == SKOP_COND) {   /* a loop's carry (its place among the live ones), a branch's result */
			const sk_step *w = &c->p->steps[s->operands[0]];
			uint32_t k = (uint32_t)s->iv[0], at = k;
			V g = OPV(0);
			if (w->op == SKOP_WHILE_LOOP) {
				uint32_t n0 = (uint32_t)sattr(w, "ncarry", 0);
				bool *live = ecalloc(n0 ? n0 : 1, sizeof(bool));
				while_live(c->p, s->operands[0], live, n0);
				at = 0;
				for (uint32_t j = 0; j < k && j < n0; j++) at += live[j];
				efree(live);
			}
			r = nv(c, s->dtype, s->ndim, s->dims);
			snprintf(r.n, sizeof r.n, "%.12s#%u", g.n, at);
			c->val[slot] = r;
			return;
		}
		if (c->p->steps[s->operands[0]].op == SKOP_SCAN) {   /* a result of a scan: the loop's carries, then its stacked results (after the stacked operands and the invariants) */
			const sk_step *sc = &c->p->steps[s->operands[0]];
			uint32_t nc = (uint32_t)sattr(sc, "ncarry", 0), k = (uint32_t)s->iv[0];
			V g = OPV(0);
			r = nv(c, s->dtype, s->ndim, s->dims);
			snprintf(r.n, sizeof r.n, "%.12s#%u", g.n, k < nc ? 1 + k : 1 + sc->noperands + (k - nc));
			c->val[slot] = r;
			return;
		}
		if (c->p->steps[s->operands[0]].op == SKOP_ATTENTION_GRAD && c->o->cudnn_attention) {   /* a result of the backward custom call */
			V g = OPV(0);
			r = nv(c, s->dtype, s->ndim, s->dims);
			snprintf(r.n, sizeof r.n, "%.20s#%d", g.n, (int)s->iv[0]);
			c->val[slot] = r;
			return;
		}
		/* fall through */
	case SKOP_EXTERNAL:
		fail(c, "'%s' is an opaque external node (an operator without a decomposition into primitives): only the backend that names it can run it", s->name ? s->name : "?");
		return;
	case SKOP_SHARD: {   /* an argument's or a result's layout (the module's signature), else a constraint the partitioner keeps */
		const int64_t *ax = hlo_shard_axes(s);
		V x = OPV(0);
		bool arg = !cur_g->defined[s->operands[0]];

		if (!c->o->nmesh || arg) { c->val[slot] = x; return; }
		for (int d = 0; d < s->ndim; d++) if (ax[d] >= c->o->nmesh) { fail(c, "shard(): mesh axis %" PRId64 " of a mesh of %d axes", ax[d], c->o->nmesh); return; }
		smart_str t = {0};
		sdy_sharding(&t, ax, s->ndim);
		smart_str_0(&t);
		r = nvlike(c, &x, x.dt);
		E(c, "    %s = sdy.sharding_constraint %s %s : %s\n", r.n, x.n, ZSTR_VAL(t.s) + strlen("#sdy.sharding"), TY(&x));
		smart_str_free(&t);
		break;
	}
	case SKOP_RESHAPE: r = reshape_to(c, OPV(0), s->ndim, s->dims); break;   /* (the target shape's operands, if any, were shape values: s->dims has them) */
	case SKOP_BROADCAST_TO: r = OPV(0); if (!align(c, &r, 1, s->ndim, s->dims)) return; break;
	case SKOP_PERMUTE_DIMS: {
		V x = OPV(0);
		char p[64] = "";
		size_t o = 0;

		r = nv(c, x.dt, s->ndim, s->dims);
		for (uint32_t i = 0; i < s->niv; i++) o += snprintf(p + o, sizeof p - o, "%s%" PRId64, i ? ", " : "", s->iv[i]);
		E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", r.n, x.n, p, TY(&x), TY(&r));
		break;
	}
	case SKOP_SLICE: r = slice_step(c, s, OPV(0)); break;
	case SKOP_PAD: {
		V x = OPV(0), pv = konst(c, x.dt, s->iv[s->niv - 1], s->fv);
		int n = (int)(s->niv - 1) / 2;
		char lo[96] = "", hi[96] = "", in[96] = "";
		size_t a = 0, b = 0, d = 0;

		r = nv(c, x.dt, s->ndim, s->dims);
		for (int i = 0; i < n; i++) {
			a += snprintf(lo + a, sizeof lo - a, "%s%" PRId64, i ? ", " : "", s->iv[2 * i]);
			b += snprintf(hi + b, sizeof hi - b, "%s%" PRId64, i ? ", " : "", s->iv[2 * i + 1]);
			d += snprintf(in + d, sizeof in - d, "%s0", i ? ", " : "");
		}
		E(c, "    %s = stablehlo.pad %s, %s, low = [%s], high = [%s], interior = [%s] : (%s, %s) -> %s\n", r.n, x.n, pv.n, lo, hi, in, TY(&x), TYS(x.dt), TY(&r));
		break;
	}
	case SKOP_FLIP: {
		V x = OPV(0);
		char p[64] = "";
		size_t o = 0;

		if (s->niv == 0) { r = x; break; }
		for (uint32_t i = 0; i < s->niv; i++) o += snprintf(p + o, sizeof p - o, "%s%" PRId64, i ? ", " : "", s->iv[i]);
		r = reverse_v(c, x, p);
		break;
	}
	case SKOP_UPDATE_SLICE: r = update_slice_step(c, s, OPV(0), OPV(1)); break;
	case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_RECIPROCAL:
	case SKOP_COS: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID:
		r = unary_step(c, s, OPV(0)); break;
	case SKOP_POW:
		if (is_sint(s->dtype)) {   /* an integer to a negative power is an error (the reference backend's); XLA's integer power wraps as the reference does */
			V e = convert(c, OPV(1), s->dtype);

			chk_all(c, cmp(c, "GE", e, fillv(c, &e, 0, 0)), SK_MSG_NEGATIVE_POWER);
		}
		/* fall through */
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_MAXIMUM:
	case SKOP_DIV: case SKOP_LESS: case SKOP_EQUAL: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD:
	case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: case SKOP_BITWISE_LEFT_SHIFT: case SKOP_BITWISE_RIGHT_SHIFT:
		r = binary_step(c, s, OPV(0), OPV(1));
		break;
	case SKOP_WHERE: {
		int wdt = is_low(s->dtype) ? SK_FLOAT32 : s->dtype;
		V ops[3] = { OPV(0), convert(c, OPV(1), wdt), convert(c, OPV(2), wdt) };

		if (!align(c, ops, 3, s->ndim, s->dims)) return;
		r = round_wide(c, sel(c, ops[0], ops[1], ops[2]), s->dtype);
		break;
	}
	case SKOP_CAST: r = convert(c, OPV(0), s->dtype); break;
	case SKOP_BITCAST: {
		V x = OPV(0);

		r = nvlike(c, &x, s->dtype);
		E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", r.n, x.n, TY(&x), TY(&r));
		break;
	}
	case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: r = reduce_step(c, s, OPV(0)); break;
	case SKOP_MATMUL: {
		/* (round 83) a Float32 product with a weight widened from Float16 or BFloat16 (cast(w), or a transpose of it: a model holding its weights
		 * narrow and computing in Float32): the product of the narrow weight as it is and the activation rounded to its dtype, accumulated in
		 * Float32, so that XLA never widens the weight (a copy of every weight in Float32 at every run); where the product's precision allows
		 * the rounding (Float16: high, BFloat16: medium; under 'highest' the product stays exact) */
		int k = -1, low = 0;
		for (int j = 1; j >= 0 && s->dtype == SK_FLOAT32 && k < 0; j--) {
			const sk_step *o = &c->p->steps[s->operands[j]];
			if (o->kind == SK_STEP_OP && o->op == SKOP_PERMUTE_DIMS) o = &c->p->steps[o->operands[0]];
			int ld = o->kind == SK_STEP_OP && o->op == SKOP_CAST && o->dtype == SK_FLOAT32 ? c->p->steps[o->operands[0]].dtype : 0;
			if (is_low(ld) && c->p->steps[o->operands[0]].kind != SK_STEP_OP
				&& sk_step_precision(c->p, s) <= (ld == SK_FLOAT16 ? SK_PRECISION_HIGH : SK_PRECISION_MEDIUM)) { k = j; low = ld; }
		}
		if (k < 0) { r = matmul_step(c, s, OPV(0), OPV(1), s->dtype); break; }
		const sk_step *w = &c->p->steps[s->operands[k]];
		V nw;
		if (w->op == SKOP_PERMUTE_DIMS) {
			V x = getv(c, c->p->steps[w->operands[0]].operands[0]);
			char pd[64] = "";
			size_t o = 0;

			nw = nv(c, x.dt, w->ndim, w->dims);
			for (uint32_t i = 0; i < w->niv; i++) o += snprintf(pd + o, sizeof pd - o, "%s%" PRId64, i ? ", " : "", w->iv[i]);
			E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", nw.n, x.n, pd, TY(&x), TY(&nw));
		} else nw = getv(c, w->operands[0]);
		r = k == 1 ? matmul_step(c, s, OPV(0), nw, low) : matmul_step(c, s, nw, OPV(1), low);
		break;
	}
	case SKOP_TAKE: r = take_step(c, s, OPV(0), OPV(1)); break;
	case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: r = scatter_step(c, s, OPV(0), OPV(1), OPV(2)); break;
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: r = topk_step(c, s, OPV(0)); break;
	case SKOP_FULL: r = full_step(c, s); break;
	case SKOP_ARANGE: r = arange_step(c, s); break;
	case SKOP_CONTIGUOUS: r = OPV(0); break;
	case SKOP_SHAPE_OF: {   /* the operand's dimensions: a constant */
		V x = OPV(0);
		int64_t n = x.nd;

		r = nv(c, SK_INT64, 1, &n);
		E(c, "    %s = stablehlo.constant dense<[", r.n);
		for (int a = 0; a < x.nd; a++) E(c, "%s%" PRId64, a ? ", " : "", x.d[a]);
		E(c, "]> : %s\n", TY(&r));
		break;
	}
	case SKOP_DIM: {   /* a size: a constant */
		V x = OPV(0);

		r = konst(c, SK_INT64, x.d[s->iv[0] < 0 ? s->iv[0] + x.nd : s->iv[0]], 0);
		break;
	}
	case SKOP_CONCAT: {
		V ops[64];
		char list[2048] = "", tys[4096] = "";
		size_t a = 0, b = 0;

		if (s->noperands > 64) { fail(c, "concat of more than 64 tensors"); return; }
		r = nv(c, s->dtype, s->ndim, s->dims);
		for (uint32_t j = 0; j < s->noperands; j++) {
			ops[j] = convert(c, OPV(j), s->dtype);
			a += snprintf(list + a, sizeof list - a, "%s%s", j ? ", " : "", ops[j].n);
			b += snprintf(tys + b, sizeof tys - b, "%s%s", j ? ", " : "", TY(&ops[j]));
		}
		E(c, "    %s = stablehlo.concatenate %s, dim = %" PRId64 " : (%s) -> %s\n", r.n, list, s->iv[0], tys, TY(&r));
		break;
	}
	default: fail(c, "operation %d is not translated", s->op); return;
	}
	if (c->failed) return;
	if (!same_shape(&r, s->ndim, s->dims)) { fail(c, "internal: step %d (%s) was translated to %s", slot, s->op_name ? s->op_name : "?", TY(&r)); return; }
	c->val[slot] = r;
}

/* ---- support ---- */

bool hlo_step_supported(const sk_program *p, uint32_t i, char *why, size_t whylen)
{
	const sk_step *s = &p->steps[i];

#define NO(...) do { snprintf(why, whylen, __VA_ARGS__); return false; } while (0)
	if (s->kind == SK_STEP_OP && (s->op == SKOP_EXTERNAL || s->op == SKOP_RESULT)) NO("'%s' is an opaque external node: only the backend that names it can run it", s->name ? s->name : "external");
	if (s->dtype < 0) NO("a value whose dtype is not known at build time");
	if (!hlo_element_type(s->dtype)) NO("dtype %s has no StableHLO type here", hlo_dt_name(s->dtype));
	if (s->ndim < 0) NO("a value of unknown rank");
	for (int a = 0; a < s->ndim; a++) if (s->dims[a] < 0) NO("a dimension whose size depends on the values of the run (XLA compiles static shapes)");
	if (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT) return true;
	for (uint32_t j = 0; j < s->noperands; j++) {
		const sk_step *o = &p->steps[s->operands[j]];

		if (o->op == SKOP_EXTERNAL) continue;
		if (o->dtype < 0 || !hlo_element_type(o->dtype)) NO("an operand of dtype %s", o->dtype < 0 ? "unknown (a weak scalar)" : hlo_dt_name(o->dtype));
		if (o->ndim < 0) NO("an operand of unknown rank");
	}
	if (s->op == SKOP_SLICE) for (uint32_t k = 0; k < s->niv / 4; k++) if (s->iv[4 * k + 3] & 0xffff00) NO("a slice whose bounds are values of the run");
	return true;
#undef NO
}

/* ---- the module ---- */

bool hlo_translate(const sk_program *p, const int32_t *steps, uint32_t n, const int32_t *out_slots, uint32_t nout, const hlo_opts *o, hlo_module *m, char *err, size_t errlen)
{
	T c;
	G g;
	smart_str head = {0};
	bool ok;

	memset(&c, 0, sizeof c);
	memset(&g, 0, sizeof g);
	memset(m, 0, sizeof *m);
	c.p = p; c.o = o; c.err = err; c.errlen = errlen;
	c.val = ecalloc(p->nsteps ? p->nsteps : 1, sizeof(V));
	g.defined = ecalloc(p->nsteps ? p->nsteps : 1, 1);
	cur_g = &g;
	for (uint32_t i = 0; i < n; i++) {
		const sk_step *s = &p->steps[steps[i]];

		if (s->kind == SK_STEP_OP && s->op != SKOP_CONSTANT) g.defined[steps[i]] = true;
		for (uint32_t j = 0; j < (s->kind == SK_STEP_OP ? s->noperands : 0); j++) static_step(&c, &p->steps[s->operands[j]]);
		static_step(&c, s);
	}
	for (uint32_t i = 0; i < n && !c.failed; i++) if (g.defined[steps[i]]) step_op(&c, steps[i]);
	ok = !c.failed;
	if (ok) {
		V *ret = emalloc((nout + 1) * sizeof(V));
		uint32_t nr = 0;

		for (uint32_t k = 0; k < nout; k++) {
			V *v = getp(&c, out_slots[k]);

			if (!v->n[0] || c.failed) { ok = false; break; }
			ret[nr++] = *v;
		}
		if (ok && c.nchk) {   /* the checks: the last result, a Bool vector */
			int64_t cnt = c.nchk;
			V chk = nv(&c, SK_BOOL, 1, &cnt);
			smart_str list = {0}, tys = {0};

			for (uint32_t k = 0; k < c.nchk; k++) {
				V one = reshape_to(&c, c.chk[k], 1, (int64_t[]){ 1 });

				smart_str_append_printf(&list, "%s%s", k ? ", " : "", one.n);
				smart_str_append_printf(&tys, "%s%s", k ? ", " : "", TY(&one));
			}
			smart_str_0(&list); smart_str_0(&tys);
			E(&c, "    %s = stablehlo.concatenate %s, dim = 0 : (%s) -> %s\n", chk.n, ZSTR_VAL(list.s), ZSTR_VAL(tys.s), TY(&chk));
			smart_str_free(&list); smart_str_free(&tys);
			ret[nr++] = chk;
		}
		if (ok) {
			if (o->nmesh) {   /* the mesh (axes a0, a1, ...) and the number of partitions */
				int64_t parts = 1;
				for (int a = 0; a < o->nmesh; a++) parts *= o->mesh[a];
				smart_str_append_printf(&head, "module @m attributes {mhlo.num_partitions = %" PRId64 " : i32, mhlo.num_replicas = 1 : i32} {\n  sdy.mesh @mesh = <[", parts);
				for (int a = 0; a < o->nmesh; a++) smart_str_append_printf(&head, "%s\"a%d\"=%" PRId64, a ? ", " : "", a, o->mesh[a]);
				smart_str_appends(&head, "]>\n  func.func @main(");
			} else smart_str_appends(&head, "module @m {\n  func.func @main(");
			for (uint32_t i = 0; i < g.narg; i++) {
				smart_str_append_printf(&head, "%s%%arg%u: %s", i ? ", " : "", i, g.arg_ty[i]);
				if (o->alias_output && o->alias_output[g.arg_slot[i]]) smart_str_append_printf(&head, " {tf.aliasing_output = %d : i32}", o->alias_output[g.arg_slot[i]] - 1);
				else if (o->nmesh) {
					smart_str_appends(&head, " {sdy.sharding = ");
					sdy_sharding(&head, hlo_arg_axes(p, g.arg_slot[i]), p->steps[g.arg_slot[i]].ndim);
					smart_str_appends(&head, "}");
				}
			}
			smart_str_appends(&head, ") -> (");
			for (uint32_t i = 0; i < nr; i++) {
				if (i) smart_str_appends(&head, ", ");
				smart_str_appends(&head, TY(&ret[i]));
				if (o->nmesh) {   /* a result laid out as its shard step says, else whole on every device */
					smart_str_appends(&head, " {sdy.sharding = ");
					sdy_sharding(&head, i < nout ? hlo_shard_axes(&p->steps[out_slots[i]]) : NULL, ret[i].nd);
					smart_str_appends(&head, "}");
				}
			}
			smart_str_appends(&head, ") {\n");
			smart_str_append_smart_str(&head, &c.b);
			smart_str_appends(&head, "    return ");
			for (uint32_t i = 0; i < nr; i++) { if (i) smart_str_appends(&head, ", "); smart_str_appends(&head, ret[i].n); }
			smart_str_appends(&head, " : ");
			for (uint32_t i = 0; i < nr; i++) { if (i) smart_str_appends(&head, ", "); smart_str_appends(&head, TY(&ret[i])); }
			smart_str_appends(&head, "\n  }\n}\n");
			smart_str_0(&head);
			{   /* an empty list is spelled array<i64> */
				static const char pat[] = "array<i64: >";
				smart_str t = {0};
				const char *q = ZSTR_VAL(head.s), *hit;

				while ((hit = strstr(q, pat))) { smart_str_appendl(&t, q, (size_t)(hit - q)); smart_str_appends(&t, "array<i64>"); q = hit + sizeof pat - 1; }
				smart_str_appends(&t, q);
				smart_str_free(&head);
				head = t;
			}
			m->text = head;
			m->narg = g.narg;
			m->arg_slot = g.arg_slot;
			m->nout = nout;
			m->out_slot = nout ? emalloc(nout * sizeof(int32_t)) : NULL;
			for (uint32_t k = 0; k < nout; k++) m->out_slot[k] = out_slots[k];
			m->nchk = c.nchk;
			m->chk_msg = c.nchk ? emalloc(c.nchk * sizeof(char *)) : NULL;
			for (uint32_t k = 0; k < c.nchk; k++) m->chk_msg[k] = estrdup(c.chk_msg[k]);
			g.arg_slot = NULL;
		}
		efree(ret);
	}
	smart_str_free(&c.b);
	if (!ok) { smart_str_free(&head); if (g.arg_slot) efree(g.arg_slot); }
	if (g.arg_ty) efree(g.arg_ty);
	for (uint32_t i = 0; i < c.narena; i++) efree(c.arena[i]);
	if (c.arena) efree(c.arena);
	if (c.chk) efree(c.chk);
	if (c.chk_msg) efree(c.chk_msg);
	efree(c.val); efree(g.defined);
	cur_g = NULL;
	return ok;
}

void hlo_module_free(hlo_module *m)
{
	smart_str_free(&m->text);
	if (m->arg_slot) efree(m->arg_slot);
	if (m->out_slot) efree(m->out_slot);
	for (uint32_t i = 0; i < m->nchk; i++) efree(m->chk_msg[i]);
	if (m->chk_msg) efree(m->chk_msg);
	memset(m, 0, sizeof *m);
}

void smart_str_append_printf(smart_str *s, const char *fmt, ...)
{
	char buf[1024];
	va_list ap;
	int n;

	va_start(ap, fmt);
	n = vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (n < (int)sizeof buf) { smart_str_appendl(s, buf, (size_t)n); return; }
	{
		char *big = malloc((size_t)n + 1);

		va_start(ap, fmt);
		vsnprintf(big, (size_t)n + 1, fmt, ap);
		va_end(ap);
		smart_str_appendl(s, big, (size_t)n);
		free(big);
	}
}
