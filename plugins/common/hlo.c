/* The translation of a libskein program to StableHLO (MLIR text).
 *
 * Semantics are those of the reference backend where StableHLO differs: integer division by zero, floor_divide and remainder of negative numbers
 * (NumPy's algorithm), shifts of at least the bit width, wrapping float -> integer casts, sums of integers in 64 bits, NaN propagating maximum.
 * Shapes with dimensions that are unknown at build time become `?`; the arithmetic on them is written with the arith and tensor dialects (scalar
 * i64 values, tensor.dim), which every MLIR based consumer has. Where a consumer lacks a lowering, the quirk is isolated in one helper:
 * reshape_to() (tensor.reshape for dynamic results), take (torch_index_select for dynamic shapes: gather's lowering in IREE fails), update_slice
 * (index_select and a mask for dynamic shapes: dynamic_update_slice needs static shapes), broadcasts of dimensions of unknown size (an index select that is the
 * identity for equal sizes: dynamic_broadcast_in_dim needs to be told which dimensions expand, and a stablehlo.if with tensors cannot run on IREE's host devices). Nothing here knows IREE. */
#include "hlo.h"
#include <stdarg.h>
#include <math.h>
#include <stdarg.h>

#define ND SK_MAX_NDIM

typedef struct { int dt, nd; int64_t d[ND]; int sy[ND]; char n[24]; char hv[24]; char w[24]; } V;   /* w: for Float16 and BFloat16 results, the same value in Float32 before it was rounded (excess precision, as XLA allows it: a chain of elementwise operations is not rounded in between); sy: the symbol of a dimension of unknown size: equal symbols are equal sizes */   /* hv: the value as a host i64 scalar, for 0-d integers computed from dimensions */

typedef struct {
	const sk_program *p;
	const hlo_opts *o;
	smart_str b;
	uint32_t uniq;
	V *val;
	char **arena; uint32_t narena, cap;
	char *err; size_t errlen; bool failed;
	struct { int64_t v; const char *n; } ic[256]; uint32_t nic;
	struct { char x[24]; int ax; const char *n; } dc[256]; uint32_t ndc;
	V *chk; char **chk_msg; uint32_t nchk, capchk;
	struct { const char *msg, *acc; } sg[64]; uint32_t nsg;
	struct { int slot; int64_t iv[3]; V key, idx; } tk[8]; uint32_t ntk;   /* topk: the sorted operand and positions, for the values and the indices */   /* checks of host scalars (i1), and-ed per message as they come */
	int ifdepth;
	int nsym;
	bool libm64;
	uint8_t *mut;   /* per slot: the base of an update_slice or scatter (through reshapes): IREE may update that buffer in place, an argument's included */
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
	for (int i = 0; i < nd; i++) {
		if (d[i] < 0) p += sprintf(p, "?x"); else p += sprintf(p, "%" PRId64 "x", d[i]);
	}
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
	for (int i = 0; i < nd; i++) { v.d[i] = d && d[i] >= 0 ? d[i] : -1; if (v.d[i] < 0) v.sy[i] = ++c->nsym; }
	snprintf(v.n, sizeof v.n, "%%v%u", c->uniq++);
	return v;
}
static V nvlike(T *c, const V *x, int dt) { V v = nv(c, dt, x->nd, x->d); memcpy(v.sy, x->sy, sizeof v.sy); return v; }
static bool dynamic(const V *x) { for (int i = 0; i < x->nd; i++) if (x->d[i] < 0) return true; return false; }

/* ---- scalars (host i64 values) ---- */

static const char *ic(T *c, int64_t v)
{
	char b[24];
	const char *n;

	for (uint32_t i = 0; i < c->nic; i++) if (c->ic[i].v == v) return c->ic[i].n;
	n = sn(c);
	E(c, "    %s = arith.constant %" PRId64 " : i64\n", n, v);
	snprintf(b, sizeof b, "%s", n);
	if (c->nic < 256 && c->ifdepth == 0) { c->ic[c->nic].v = v; c->ic[c->nic++].n = n; }
	return n;
}

static const char *ar2(T *c, const char *op, const char *a, const char *b)
{
	const char *n = sn(c);

	E(c, "    %s = arith.%s %s, %s : i64\n", n, op, a, b);
	return n;
}
static const char *arsel(T *c, const char *cond, const char *a, const char *b)
{
	const char *n = sn(c);

	E(c, "    %s = arith.select %s, %s, %s : i64\n", n, cond, a, b);
	return n;
}
static const char *arcmp(T *c, const char *pred, const char *a, const char *b)   /* an i1 */
{
	const char *n = sn(c);

	E(c, "    %s = arith.cmpi %s, %s, %s : i64\n", n, pred, a, b);
	return n;
}
static const char *arb(T *c, const char *op, const char *a, const char *b)   /* i1 and/or */
{
	const char *n = sn(c);

	E(c, "    %s = arith.%s %s, %s : i1\n", n, op, a, b);
	return n;
}

/* the tensor dialect's ops do not take unsigned element types: a signless bitcast of the same value */
static V signless(T *c, V x)
{
	V r;
	int dt;

	if (!is_uint(x.dt)) return x;
	dt = x.dt == SK_UINT8 ? SK_INT8 : x.dt == SK_UINT16 ? SK_INT16 : x.dt == SK_UINT32 ? SK_INT32 : SK_INT64;
	r = nvlike(c, &x, dt);
	E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", r.n, x.n, TY(&x), TY(&r));
	return r;
}
static V unsigned_again(T *c, V y, int dt)
{
	V r;

	if (y.dt == dt) return y;
	r = nvlike(c, &y, dt);
	E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", r.n, y.n, TY(&y), TY(&r));
	return r;
}

static const char *dimv(T *c, const V *x0, int ax)
{
	const char *idx, *d, *r;
	V xs;
	const V *x = x0;

	if (x0->d[ax] < 0 && is_uint(x0->dt)) { xs = signless(c, *x0); xs.d[ax] = -1; x = &xs; }

	if (x->d[ax] >= 0) return ic(c, x->d[ax]);
	for (uint32_t i = 0; i < c->ndc; i++) if (c->dc[i].ax == ax && !strcmp(c->dc[i].x, x->n)) return c->dc[i].n;
	idx = sn(c); d = sn(c); r = sn(c);
	E(c, "    %s = arith.constant %d : index\n    %s = tensor.dim %s, %s : %s\n    %s = arith.index_cast %s : index to i64\n", idx, ax, d, x->n, idx, TY(x), r, d);
	if (c->ndc < 256 && c->ifdepth == 0 && x == x0) { snprintf(c->dc[c->ndc].x, 24, "%s", x->n); c->dc[c->ndc].ax = ax; c->dc[c->ndc++].n = r; }
	return r;
}

/* a tensor<Nxi64> from scalars */
static const char *shape_tensor(T *c, const char *const *v, int n)
{
	const char *r = sn(c);

	E(c, "    %s = tensor.from_elements", r);
	for (int i = 0; i < n; i++) E(c, "%s %s", i ? "," : "", v[i]);
	E(c, " : tensor<%dxi64>\n", n);
	return r;
}

static V convert(T *c, V x, int dt);
static V fillt(T *c, V k, const V *like);

/* the value of a 0-d integer tensor as a host i64 */
static const char *scalarv(T *c, const V *x)
{
	V t;
	const char *r = sn(c);

	if (x->hv[0]) return x->hv;
	t = convert(c, *x, SK_INT64);
	E(c, "    %s = tensor.extract %s[] : %s\n", r, t.n, TY(&t));
	return r;
}

/* a 0-d tensor of dtype dt from a host i64 (values of other widths wrap) */
static V tensor_from_scalar(T *c, const char *s, int dt)
{
	V t = nv(c, SK_INT64, 0, NULL), r;

	E(c, "    %s = tensor.from_elements %s : tensor<i64>\n", t.n, s);
	if (dt == SK_INT64) return t;
	r = convert(c, t, dt);
	return r;
}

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

/* a constant of the same type as x */
static V fillv(T *c, const V *x, int64_t i, double f)
{
	V k = konst(c, x->dt, i, f), r = nvlike(c, x, x->dt);

	if (x->nd == 0) return k;
	if (dynamic(x)) {
		const char *dims[ND];
		const char *sh;
		int n = x->nd;

		for (int a = 0; a < n; a++) dims[a] = dimv(c, x, a);
		sh = shape_tensor(c, dims, n);
		E(c, "    %s = \"stablehlo.dynamic_broadcast_in_dim\"(%s, %s) <{broadcast_dimensions = array<i64>, known_expanding_dimensions = array<i64>, known_nonexpanding_dimensions = array<i64>}> : (%s, tensor<%dxi64>) -> %s\n",
			r.n, k.n, sh, TYS(x->dt), n, TY(&r));
	} else {
		E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [] : (%s) -> %s\n", r.n, k.n, TYS(x->dt), TY(&r));
	}
	return r;
}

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
	if (dt == SK_BOOL) {
		V z = fillv(c, &x, 0, 0);

		return cmp(c, "NE", x, z);
	}
	if (x.dt == SK_BOOL) {   /* a select: IREE converts an i1 that it fuses into a contraction as a signed integer (true is -1) */
		V one = fillt(c, konst(c, dt, 1, 1.0), &x), zero = fillt(c, konst(c, dt, 0, 0.0), &x);

		return sel(c, x, one, zero);
	}
	if (is_float(x.dt) && is_int(dt) && dt != SK_INT64) {   /* through Int64, so that the result wraps like the reference backend (StableHLO saturates or is undefined) */
		x = convert(c, x, SK_INT64);
	}
	if (c->o->soft_bf16 && (x.dt == SK_BFLOAT16 || dt == SK_BFLOAT16)) {
		if (x.dt == SK_BFLOAT16 && dt != SK_FLOAT32) return convert(c, convert(c, x, SK_FLOAT32), dt);
		if (dt == SK_BFLOAT16 && x.dt != SK_FLOAT32) return convert(c, convert(c, x, SK_FLOAT32), dt);
		if (x.dt == SK_BFLOAT16) {   /* the bits, shifted into the high half of a float */
			V u = nvlike(c, &x, SK_UINT16), w, sh, k16, f;

			E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", u.n, x.n, TY(&x), TY(&u));
			w = convert(c, u, SK_UINT32);
			k16 = fillv(c, &w, 16, 0);
			sh = bin(c, "shift_left", w, k16);
			f = nvlike(c, &x, SK_FLOAT32);
			E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", f.n, sh.n, TY(&sh), TY(&f));
			return f;
		} else {   /* round to nearest even; NaN stays NaN */
			V u = nvlike(c, &x, SK_UINT32), k16, one, rnd, lsb, sum, hi, h16, nanv, isnan, quiet, res, b;

			E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", u.n, x.n, TY(&x), TY(&u));
			k16 = fillv(c, &u, 16, 0);
			one = fillv(c, &u, 1, 0);
			lsb = bin(c, "and", bin(c, "shift_right_logical", u, k16), one);
			rnd = bin(c, "add", fillv(c, &u, 0x7FFF, 0), lsb);
			sum = bin(c, "add", u, rnd);
			hi = bin(c, "shift_right_logical", sum, k16);
			quiet = bin(c, "or", bin(c, "shift_right_logical", u, k16), fillv(c, &u, 0x40, 0));
			isnan = cmp(c, "NE", x, x);
			nanv = quiet;
			res = sel(c, isnan, nanv, hi);
			h16 = convert(c, res, SK_UINT16);
			b = nvlike(c, &x, SK_BFLOAT16);
			E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", b.n, h16.n, TY(&h16), TY(&b));
			return b;
		}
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

/* the type of x with dimensions replaced where x has a different spelling (static where the step knows more): tensor.cast */
static V castto(T *c, V x, const int64_t *d)
{
	V r = nv(c, x.dt, x.nd, d);
	bool same = true;

	memcpy(r.sy, x.sy, sizeof r.sy);
	for (int i = 0; i < x.nd; i++) if (x.d[i] != r.d[i]) same = false;
	if (same) return x;
	if (is_uint(x.dt)) {
		V xs = signless(c, x), rs = nv(c, xs.dt, x.nd, d);

		E(c, "    %s = tensor.cast %s : %s to %s\n", rs.n, xs.n, TY(&xs), TY(&rs));
		r = unsigned_again(c, rs, x.dt);
		memcpy(r.sy, x.sy, sizeof r.sy);
		return r;
	}
	E(c, "    %s = tensor.cast %s : %s to %s\n", r.n, x.n, TY(&x), TY(&r));
	return r;
}

/* reshape to dimensions that are literal (>= 0) or host scalars (names in dv, used where d < 0) */
static V reshape_to(T *c, V x, int nd, const int64_t *d, const char **dv)
{
	V r = nv(c, x.dt, nd, d);

	if (!dynamic(&r)) {
		E(c, "    %s = stablehlo.reshape %s : (%s) -> %s\n", r.n, x.n, TY(&x), TY(&r));
	} else {
		const char *sc[ND];
		const char *sh;
		V xs = signless(c, x), rs = nv(c, xs.dt, nd, d);

		for (int i = 0; i < nd; i++) sc[i] = d[i] >= 0 ? ic(c, d[i]) : dv[i];
		sh = shape_tensor(c, sc, nd);
		E(c, "    %s = tensor.reshape %s(%s) : (%s, tensor<%dxi64>) -> %s\n", rs.n, xs.n, sh, TY(&xs), nd, TY(&rs));
		if (xs.dt != x.dt) { r = unsigned_again(c, rs, x.dt); memcpy(r.sy, rs.sy, sizeof r.sy); } else r = rs;
	}
	return r;
}

static void add_chk(T *c, V flag, const char *msg)   /* flag: a 0-d Int32, 0 = the error */
{
	if (!c->o->checks) return;
	if (c->nchk == c->capchk) {
		c->capchk = c->capchk ? c->capchk * 2 : 16;
		c->chk = erealloc(c->chk, c->capchk * sizeof(V));
		c->chk_msg = erealloc(c->chk_msg, c->capchk * sizeof(char *));
	}
	c->chk[c->nchk] = flag;
	c->chk_msg[c->nchk++] = (char *)msg;
}

static V bool_scalar(T *c, const char *i1)
{
	/* through an i64 tensor: IREE mis-folds reshapes of tensor.from_elements of i1 */
	const char *w = sn(c);
	V t = nv(c, SK_INT64, 0, NULL), z = konst(c, SK_INT64, 0, 0);

	E(c, "    %s = arith.extui %s : i1 to i64\n", w, i1);
	E(c, "    %s = tensor.from_elements %s : tensor<i64>\n", t.n, w);
	return cmp(c, "NE", t, z);
}

/* the flag of a check: a 0-d Int32 (1 = fine). Checks stay out of narrow (i1, i8) tensors: a tiny tensor of narrow elements races on Vulkan */
static V chk_scalar(T *c, const char *i1)
{
	const char *w = sn(c);
	V t = nv(c, SK_INT32, 0, NULL);

	E(c, "    %s = arith.extui %s : i1 to i32\n", w, i1);
	E(c, "    %s = tensor.from_elements %s : tensor<i32>\n", t.n, w);
	return t;
}

/* a check on host scalars: and-ed with the earlier checks of the same message on the host (a tree of tiny tensor reductions miscomputes on Vulkan) */
static void add_chk_i1(T *c, const char *i1, const char *msg)
{
	uint32_t g;

	if (!c->o->checks) return;
	for (g = 0; g < c->nsg; g++) if (!strcmp(c->sg[g].msg, msg)) break;
	if (g == c->nsg) {
		if (g == 64) { fail(c, "too many kinds of checks"); return; }
		c->sg[g].msg = msg; c->sg[g].acc = i1; c->nsg++;
		return;
	}
	{
		const char *w = sn(c);

		E(c, "    %s = arith.andi %s, %s : i1\n", w, c->sg[g].acc, i1);
		c->sg[g].acc = w;
	}
}

static void flush_chk_i1(T *c)
{
	for (uint32_t g = 0; g < c->nsg; g++) add_chk(c, chk_scalar(c, c->sg[g].acc), c->sg[g].msg);
	c->nsg = 0;
}

/* a 0-d Int32 flag: every element of the Bool tensor x is true */
static V all_true(T *c, V x)
{
	V t, init, r;

	if (x.nd == 0) return convert(c, x, SK_INT32);
	t = convert(c, x, SK_INT32);
	init = konst(c, SK_INT32, 1, 0);
	r = nv(c, SK_INT32, 0, NULL);
	E(c, "    %s = stablehlo.reduce(%s init: %s) applies stablehlo.minimum across dimensions = [", r.n, t.n, init.n);   /* flags 0 or 1: the minimum is their and */
	for (int i = 0; i < x.nd; i++) E(c, "%s%d", i ? ", " : "", i);
	E(c, "] : (%s, %s) -> %s\n", TY(&t), TYS(SK_INT32), TYS(SK_INT32));
	return r;
}

/* ---- broadcasting ---- */

/* The index vector idx[j] = (dx == 1) ? 0 : j, j < n: expands a dimension of size 1 and keeps one of size n; with torch_index_select it is the
 * general case of a dimension of unknown size. */
static V expand_axis(T *c, V x, int ax, const char *outdim)
{
	V io = nv(c, SK_INT64, 1, (int64_t[]){ -1 }), z, one, isone, r;
	const char *sh = shape_tensor(c, (const char *[]){ outdim }, 1);
	int64_t d[ND];

	E(c, "    %s = \"stablehlo.dynamic_iota\"(%s) <{iota_dimension = 0 : i64}> : (tensor<1xi64>) -> %s\n", io.n, sh, TY(&io));
	z = fillv(c, &io, 0, 0);
	{   /* dx == 1 as a tensor */
		V k = fillv(c, &io, 0, 0);
		const char *dx = dimv(c, &x, ax), *e = arcmp(c, "eq", dx, ic(c, 1));
		V p = bool_scalar(c, e);
		V pb = nvlike(c, &io, SK_BOOL);

		(void)k; (void)one; (void)isone;
		E(c, "    %s = \"stablehlo.dynamic_broadcast_in_dim\"(%s, %s) <{broadcast_dimensions = array<i64>, known_expanding_dimensions = array<i64>, known_nonexpanding_dimensions = array<i64>}> : (tensor<i1>, tensor<1xi64>) -> %s\n", pb.n, p.n, sh, TY(&pb));
		io = sel(c, pb, z, io);
	}
	memcpy(d, x.d, sizeof d);
	d[ax] = -1;
	r = nv(c, x.dt, x.nd, d);
	E(c, "    %s = \"stablehlo.torch_index_select\"(%s, %s) <{dim = %d : i64, batch_dims = 0 : i64}> : (%s, %s) -> %s\n", r.n, x.n, io.n, ax, TY(&x), TY(&io), TY(&r));
	return r;
}

/* The shape the broadcast result has: its symbols too (equal where every operand with a dimension there agrees) */
static void result_syms(const V *ops, int n, int rnd, const int64_t *rd, int *rs)
{
	for (int k = 0; k < rnd; k++) {
		int sym = 0;
		bool agree = true;

		rs[k] = 0;
		if (rd[k] >= 0) continue;
		for (int i = 0; i < n; i++) {
			int oi = k - (rnd - ops[i].nd);

			if (oi < 0 || ops[i].d[oi] == 1) continue;
			if (ops[i].d[oi] >= 0 || !ops[i].sy[oi]) { agree = false; continue; }
			if (!sym) sym = ops[i].sy[oi]; else if (sym != ops[i].sy[oi]) agree = false;
		}
		rs[k] = agree ? sym : 0;
	}
}

static V bcast_dyn(T *c, V x, int rnd, const int64_t *rd, const char *const *dv, const char *dims, const char *ex, const char *nex)
{
	V r = nv(c, x.dt, rnd, rd);
	const char *sh = shape_tensor(c, dv, rnd);

	E(c, "    %s = \"stablehlo.dynamic_broadcast_in_dim\"(%s, %s) <{broadcast_dimensions = array<i64: %s>, known_expanding_dimensions = array<i64: %s>, known_nonexpanding_dimensions = array<i64: %s>}> : (%s, tensor<%dxi64>) -> %s\n",
		r.n, x.n, sh, dims, ex, nex, TY(&x), rnd, TY(&r));
	return r;
}

/* Brings the operands of an elementwise operation to the shape rd by NumPy broadcasting. A dimension of unknown size that is not provably the result's (no common
 * symbol with its peers) is assumed to be, with a run-time branch for the case that it is 1 (stablehlo.if): dynamic_broadcast_in_dim cannot be lowered without
 * knowing which dimensions expand. */
static bool align_ex(T *c, V *ops, int n, int rnd, const int64_t *rd, const char *const *dvo)
{
	const char *outd[ND];
	int rs[ND];

	result_syms(ops, n, rnd, rd, rs);
	for (int k = 0; k < rnd; k++) {
		outd[k] = NULL;
		if (rd[k] >= 0) { outd[k] = ic(c, rd[k]); continue; }
		if (dvo) { outd[k] = dvo[k]; continue; }
		for (int i = 0; i < n; i++) {
			int oi = k - (rnd - ops[i].nd);

			if (oi < 0) continue;
			{
				const char *dv = dimv(c, &ops[i], oi);

				outd[k] = outd[k] ? arsel(c, arcmp(c, "eq", outd[k], ic(c, 1)), dv, outd[k]) : dv;   /* a size of 1 stretches to the other, also to 0 */
			}
		}
		if (!outd[k]) outd[k] = ic(c, 1);
	}
	for (int i = 0; i < n; i++) {
		V x = ops[i];
		int off = rnd - x.nd;
		bool need = x.nd != rnd, unknown = false, unk[ND] = {false};
		const char *okc = NULL;
		char dims[96] = "", ex[96] = "", nex[96] = "";
		size_t p1 = 0, p2 = 0, p3 = 0;
		int ne = 0, nn = 0;
		const char *dv[ND];

		for (int a = 0; a < x.nd; a++) {
			int k = a + off;
			bool expanding = false;

			if (x.d[a] >= 0 && rd[k] >= 0) {
				if (x.d[a] != rd[k]) { if (x.d[a] == 1) { expanding = true; need = true; } else { fail(c, "operand dimensions %" PRId64 " and %" PRId64 " cannot be broadcast", x.d[a], rd[k]); return false; } }
			} else if (x.d[a] >= 0) {
				if (x.d[a] == 1) { expanding = true; need = true; }
				else if (dvo) add_chk_i1(c, (arcmp(c, "eq", ic(c, x.d[a]), outd[k])), "broadcast_to(): the shapes do not match");
			} else {
				bool free_ = true;

				for (int j = 0; j < n; j++) {
					int pj = k - (rnd - ops[j].nd);

					if (j == i || pj < 0 || ops[j].d[pj] == 1) continue;
					if (ops[j].d[pj] >= 0 || !ops[j].sy[pj] || ops[j].sy[pj] != x.sy[a]) free_ = false;
				}
				if (!x.sy[a] && n > 1) free_ = false;
				if (rd[k] >= 0 && rd[k] != 1) free_ = false;
				if (!free_) {
					const char *dx = dimv(c, &x, a), *ok = arb(c, "ori", arcmp(c, "eq", dx, outd[k]), arcmp(c, "eq", dx, ic(c, 1)));

					unknown = true;
					unk[a] = true;
					okc = okc ? arb(c, "andi", okc, ok) : ok;
				}
			}
			p1 += snprintf(dims + p1, sizeof dims - p1, "%s%d", a ? ", " : "", k);
			if (expanding) { p2 += snprintf(ex + p2, sizeof ex - p2, "%s%d", ne++ ? ", " : "", a); }
			else { p3 += snprintf(nex + p3, sizeof nex - p3, "%s%d", nn++ ? ", " : "", a); }
		}
		if (!need && !unknown) {
			V y = castto(c, x, rd);

			memcpy(y.sy, rs, sizeof rs);
			ops[i] = y;
			continue;
		}
		for (int k = 0; k < rnd; k++) dv[k] = outd[k];
		if (unknown && !c->o->expand_unknown) {   /* assumed equal to the result's: checked at run time, an error says that this target cannot do the broadcast */
			if (c->o->checks) {
				const char *eqall = NULL;

				for (int a = 0; a < x.nd; a++) if (unk[a]) { const char *e = arcmp(c, "eq", dimv(c, &x, a), outd[a + off]); eqall = eqall ? arb(c, "andi", eqall, e) : e; }
				add_chk_i1(c, (eqall), "the iree backend cannot translate this graph for this device: operands have dimensions of unknown size that differ (one would have to broadcast from 1)");
			}
			unknown = false;
			for (int a = 0; a < x.nd; a++) unk[a] = false;
		}
		if (unknown) {   /* a dimension that may be 1 or the result's: expanded with an index select (idx = size 1 ? 0 : j), which is also the identity for the equal size. No branch: a stablehlo.if with tensors cannot run on the host devices of IREE */
			if (okc) add_chk_i1(c, (okc), "operands cannot be broadcast together (a dimension of unknown size differs)");
			for (int a = 0; a < x.nd; a++) if (unk[a]) x = expand_axis(c, x, a, outd[a + off]);
		}
		{
			V r;
			bool dyn_out = false;

			for (int k = 0; k < rnd; k++) if (rd[k] < 0) dyn_out = true;
			if (!dyn_out) {
				r = nv(c, x.dt, rnd, rd);
				E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [%s] : (%s) -> %s\n", r.n, x.n, dims, TY(&x), TY(&r));
			} else r = bcast_dyn(c, x, rnd, rd, dv, dims, ex, nex);
			memcpy(r.sy, rs, sizeof rs);
			ops[i] = r;
		}
	}
	return !c->failed;
}

static bool align(T *c, V *ops, int n, int rnd, const int64_t *rd, bool unused) { (void)unused; return align_ex(c, ops, n, rnd, rd, NULL); }

/* ---- elementwise arithmetic (operands already in the dtype and shape of the computation) ---- */

static V cmpz(T *c, V x, const char *dir) { V z = fillv(c, &x, 0, 0); return cmp(c, dir, x, z); }

/* numpy's floor_divide / remainder of floats (npy_divmod) */
static V fdivmod(T *c, int op, V a, V b)
{
	if (a.dt == SK_FLOAT64) c->libm64 = true;
	V m = bin(c, "remainder", a, b), diff = bin(c, "subtract", a, m), div = bin(c, "divide", diff, b);
	V mnz = cmpz(c, m, "NE"), bneg = cmpz(c, b, "LT"), mneg = cmpz(c, m, "LT");
	V adjust = bin(c, "and", mnz, cmp(c, "NE", bneg, mneg));   /* bool tensors: and/xor are fine on i1 */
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

/* C's pow for floats: IREE lowers power as exp(y*log(x)), which is NaN for a negative base and wrong for pow(x, 0) with x NaN */
static V fpow(T *c, V a, V b)
{
	V ax = un(c, "abs", a), p = bin(c, "power", ax, b), zero = fillv(c, &a, 0, 0), one = fillv(c, &a, 1, 1.0), two = fillv(c, &a, 0, 2.0), half = fillv(c, &a, 0, 0.5);
	V neg = cmp(c, "LT", a, zero), yint = cmp(c, "EQ", un(c, "floor", b), b);
	V odd = bin(c, "and", yint, cmp(c, "NE", bin(c, "multiply", un(c, "floor", bin(c, "multiply", b, half)), two), b));
	V nanv = bin(c, "divide", zero, zero), np = un(c, "negate", p);
	V r = sel(c, neg, sel(c, yint, sel(c, odd, np, p), nanv), p);
	V trivial = bin(c, "or", cmp(c, "EQ", b, zero), cmp(c, "EQ", a, one));

	return sel(c, trivial, one, r);
}

static V num2(T *c, int op, V a, V b)
{
	switch (op) {
	case SKOP_ADD: return bin(c, "add", a, b);
	case SKOP_SUB: return bin(c, "subtract", a, b);
	case SKOP_MUL: return bin(c, "multiply", a, b);
	case SKOP_DIV: return bin(c, "divide", a, b);
	case SKOP_POW: if (a.dt == SK_FLOAT64) c->libm64 = true; return is_float(a.dt) ? fpow(c, a, b) : bin(c, "power", a, b);
	case SKOP_MAXIMUM: return bin(c, "maximum", a, b);
	case SKOP_LESS: return cmp(c, "LT", a, b);
	case SKOP_EQUAL: return cmp(c, "EQ", a, b);
	case SKOP_BITWISE_AND: return bin(c, "and", a, b);
	case SKOP_BITWISE_OR: return bin(c, "or", a, b);
	case SKOP_BITWISE_XOR: return bin(c, "xor", a, b);
	case SKOP_BITWISE_LEFT_SHIFT: return bin(c, "shift_left", a, b);
	case SKOP_BITWISE_RIGHT_SHIFT: return bin(c, is_sint(a.dt) ? "shift_right_arithmetic" : "shift_right_logical", a, b);
	case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: return is_float(a.dt) ? fdivmod(c, op, a, b) : idivmod(c, op, a, b);
	}
	fail(c, "operation %d is not an elementwise operation", op);
	return a;
}

/* shifts: a negative signed count gives 0 (or -1 for negative right shifts), as the reference backend; StableHLO treats the count as unsigned, which does the same */

static V binary_step(T *c, const sk_step *s, V a, V b)
{
	int cdt = s->dtype;
	V ops[2];

	if (s->op == SKOP_LESS || s->op == SKOP_EQUAL) cdt = hlo_promote(a.dt, b.dt);
	if (cdt < 0 || !hlo_element_type(cdt)) { fail(c, "no common dtype"); return a; }
	{
		int wdt = cdt;
		bool lowf = is_low(cdt);   /* in Float32, the rounded result remembers the unrounded one */

		if (lowf) wdt = SK_FLOAT32;
		ops[0] = convert(c, a, wdt); ops[1] = convert(c, b, wdt);
		if (!align(c, ops, 2, s->ndim, s->dims, false)) return a;
		{
			V r = num2(c, s->op, ops[0], ops[1]);

			if (s->op == SKOP_LESS || s->op == SKOP_EQUAL) return r;
			return round_wide(c, r, s->dtype);
		}
	}
}

/* ---- reductions ---- */

static void axes_list(char *o, size_t n, const bool *mask, int nd)
{
	size_t p = 0;
	bool first = true;

	o[0] = 0;
	for (int i = 0; i < nd; i++) if (mask[i]) { p += snprintf(o + p, n - p, "%s%d", first ? "" : ", ", i); first = false; }
}

/* A reduction of 64-bit values over the masked axes as a tree of elementwise operations (static shapes): IREE's CUDA code does not compile 64-bit
 * reductions ("failed to distribute", round 8). The reduced axes go last and become one; each level pads it to an even length with the identity and
 * combines the two halves of [.., n/2, 2]. fn: "add", "multiply" or "maximum"; init: the identity. Result: the reduced shape (rd, od) in x.dt */
static V tree_reduce(T *c, V x, const bool *mask, const char *fn, V init, const int64_t *rd, int od)
{
	int nd = x.nd, perm[ND], np = 0;
	int64_t td[ND], R = 1, n = 1, d2[2];
	char ps[128] = "";
	size_t pp = 0;
	V t = x;

	for (int i = 0; i < nd; i++) if (!mask[i]) { perm[np++] = i; R *= x.d[i]; }
	for (int i = 0; i < nd; i++) if (mask[i]) { perm[np++] = i; n *= x.d[i]; }
	for (int i = 0; i < nd; i++) { td[i] = x.d[perm[i]]; pp += (size_t)snprintf(ps + pp, sizeof ps - pp, "%s%d", i ? ", " : "", perm[i]); }
	if (nd) {
		bool ident = true;

		for (int i = 0; i < nd; i++) if (perm[i] != i) ident = false;
		if (!ident) { t = nv(c, x.dt, nd, td); E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", t.n, x.n, ps, TY(&x), TY(&t)); }
	}
	d2[0] = R; d2[1] = n;
	t = reshape_to(c, t, 2, d2, NULL);
	while (t.d[1] > 1) {
		int64_t L = t.d[1], P = (L + 1) / 2 * 2, d3[3] = { R, P / 2, 2 }, dh[2] = { R, P / 2 };
		V a, b, lo, hi;

		if (P != L) {
			V pt = nv(c, x.dt, 2, (int64_t[]){ R, P });

			E(c, "    %s = stablehlo.pad %s, %s, low = [0, 0], high = [0, 1], interior = [0, 0] : (%s, %s) -> %s\n", pt.n, t.n, init.n, TY(&t), TYS(x.dt), TY(&pt));
			t = pt;
		}
		a = reshape_to(c, t, 3, d3, NULL);
		lo = nv(c, x.dt, 3, (int64_t[]){ R, P / 2, 1 }); hi = nv(c, x.dt, 3, (int64_t[]){ R, P / 2, 1 });
		E(c, "    %s = stablehlo.slice %s [0:%" PRId64 ":1, 0:%" PRId64 ":1, 0:1:1] : (%s) -> %s\n", lo.n, a.n, R, P / 2, TY(&a), TY(&lo));
		E(c, "    %s = stablehlo.slice %s [0:%" PRId64 ":1, 0:%" PRId64 ":1, 1:2:1] : (%s) -> %s\n", hi.n, a.n, R, P / 2, TY(&a), TY(&hi));
		b = nv(c, x.dt, 3, (int64_t[]){ R, P / 2, 1 });
		E(c, "    %s = stablehlo.%s %s, %s : %s\n", b.n, fn, lo.n, hi.n, TY(&lo));
		t = reshape_to(c, b, 2, dh, NULL);
	}
	return reshape_to(c, t, od, rd, NULL);
}

static V getv(T *c, int32_t slot);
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
	if (s->op == SKOP_MAX) {
		acc = x.dt == SK_BOOL ? SK_UINT8 : x.dt;
	} else if (x.dt == SK_BOOL || is_sint(x.dt)) acc = SK_INT64;
	else if (is_uint(x.dt)) acc = SK_UINT64;
	else acc = is_low(x.dt) ? SK_FLOAT32 : x.dt;
	if (c->o->reduce_barrier && !is_float(x.dt) && !dynamic(&x)) {
		/* integer reductions read a materialised operand: fused with what computes it (positions from an iota: argmax), the Vulkan target
		 * could not compile it (workgroup memory of indices) and CUDA computed it wrongly (round 8) */
		V b = nvlike(c, &x, x.dt);

		E(c, "    %s = stablehlo.optimization_barrier %s : %s\n", b.n, x.n, TY(&x));
		x = b;
	}
	if (c->o->int_reduce_float && s->op == SKOP_MAX && is_sint(x.dt) && bits(x.dt) <= 32) {
		/* IREE's CUDA code pads a maximum of signed integers with 0 instead of the lowest value (the maximum of negative values comes out 0,
		 * so min(), written -max(-x), was wrong: an argmax over a vocabulary, round 8). As unsigned integers with the sign bit flipped (the same
		 * order, 0 the lowest) the padding is harmless */
		V w32 = convert(c, x, SK_INT32), u = nvlike(c, &w32, SK_UINT32), fl = nvlike(c, &w32, SK_UINT32), red, back, sres;
		char sgn[64];

		E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", u.n, w32.n, TY(&w32), TY(&u));
		snprintf(sgn, sizeof sgn, "%s", fillt(c, konst(c, SK_UINT32, 0x80000000LL, 0), &u).n);
		E(c, "    %s = stablehlo.xor %s, %s : %s\n", fl.n, u.n, sgn, TY(&u));
		init = konst(c, SK_UINT32, 0, 0);
		red = nv(c, SK_UINT32, od, rd);
		{ int q = 0; for (int i = 0; i < nd; i++) if (!mask[i]) red.sy[q++] = x.sy[i]; }
		axes_list(ax, sizeof ax, mask, nd);
		E(c, "    %s = stablehlo.reduce(%s init: %s) applies stablehlo.maximum across dimensions = [%s] : (%s, %s) -> %s\n", red.n, fl.n, init.n, ax, TY(&fl), TYS(SK_UINT32), TY(&red));
		back = nvlike(c, &red, SK_UINT32);
		E(c, "    %s = stablehlo.xor %s, %s : %s\n", back.n, red.n, fillt(c, konst(c, SK_UINT32, 0x80000000LL, 0), &red).n, TY(&red));
		sres = nvlike(c, &red, SK_INT32);
		E(c, "    %s = stablehlo.bitcast_convert %s : (%s) -> %s\n", sres.n, back.n, TY(&back), TY(&sres));
		r = sres;
		if (keep) {
			const char *dv[ND];
			int64_t kd[ND] = {0};

			for (int i = 0; i < nd; i++) { kd[i] = mask[i] ? 1 : x.d[i]; dv[i] = mask[i] ? NULL : dimv(c, &x, i); }
			r = reshape_to(c, r, nd, kd, dv);
			for (int i = 0; i < nd; i++) if (!mask[i]) r.sy[i] = x.sy[i];
		}
		return convert(c, r, s->dtype);
	}
	xv = convert(c, x, acc);
	if (s->op == SKOP_MAX) {
		if (is_float(acc)) init = konst(c, acc, 0, -INFINITY);
		else if (is_uint(acc)) init = konst(c, acc, 0, 0);
		else init = konst(c, acc, bits(acc) == 64 ? INT64_MIN : -(1LL << (bits(acc) - 1)), 0);
	} else init = konst(c, acc, s->op == SKOP_SUM ? 0 : 1, s->op == SKOP_SUM ? 0.0 : 1.0);
	if (c->o->int_reduce_float && bits(acc) == 64 && !dynamic(&x)) r = tree_reduce(c, xv, mask, fn, init, rd, od);   /* (CUDA: see tree_reduce) */
	else {
		r = nv(c, acc, od, rd);
		{ int q = 0; for (int i = 0; i < nd; i++) if (!mask[i]) r.sy[q++] = x.sy[i]; }
		axes_list(ax, sizeof ax, mask, nd);
		E(c, "    %s = stablehlo.reduce(%s init: %s) applies stablehlo.%s across dimensions = [%s] : (%s, %s) -> %s\n", r.n, xv.n, init.n, fn, ax, TY(&xv), TYS(acc), TY(&r));
	}
	if (keep) {
		const char *dv[ND];
		int64_t kd[ND] = {0};

		for (int i = 0; i < nd; i++) { kd[i] = mask[i] ? 1 : x.d[i]; dv[i] = mask[i] ? NULL : dimv(c, &x, i); }
		r = reshape_to(c, r, nd, kd, dv);
		for (int i = 0; i < nd; i++) if (!mask[i]) r.sy[i] = x.sy[i];
	}
	if (x.dt == SK_BOOL && s->op == SKOP_MAX) return convert(c, r, SK_BOOL);
	return s->op == SKOP_MAX ? convert(c, r, s->dtype) : round_wide(c, r, s->dtype);
}

/* ---- matmul ---- */

static V matmul_step(T *c, const sk_step *s, V a, V b)
{
	int out = s->dtype, accdt = is_low(out) ? SK_FLOAT32 : out;
	int na = a.nd, nb = b.nd;
	V r;
	int64_t rd[ND];
	char bat[64] = "", con[64] = "";
	bool a1 = na == 1, b1 = nb == 1;

	a = convert(c, a, out); b = convert(c, b, out);
	if (a1) {   /* [k] -> [1,k] */
		int64_t d2[2] = { 1, a.d[0] };
		const char *dv[2] = { NULL, dimv(c, &a, 0) };

		a = reshape_to(c, a, 2, d2, dv); na = 2;
	}
	if (b1) {
		int64_t d2[2] = { b.d[0], 1 };
		const char *dv[2] = { dimv(c, &b, 0), NULL };

		b = reshape_to(c, b, 2, d2, dv); nb = 2;
	}
	if (nb == 2 && b.d[1] == 1 && b.d[0] >= 0 && dynamic(&a) && na >= 2) {   /* a matrix-vector product with a dynamic number of rows: IREE cannot legalize the dot (a reshape with a dynamic result): multiply and reduce */
		V aa = convert(c, a, accdt), bb = convert(c, b, accdt), brow, prod, init, red;
		int64_t kd[1] = { b.d[0] }, od[ND];
		const char *dv[ND], *dvo[ND];
		char ax[16];

		brow = reshape_to(c, bb, 1, kd, NULL);
		for (int k = 0; k < na; k++) dv[k] = dimv(c, &aa, k);
		{
			V bcast = nv(c, accdt, na, aa.d);
			const char *sh = shape_tensor(c, dv, na);

			E(c, "    %s = \"stablehlo.dynamic_broadcast_in_dim\"(%s, %s) <{broadcast_dimensions = array<i64: %d>, known_expanding_dimensions = array<i64>, known_nonexpanding_dimensions = array<i64: 0>}> : (%s, tensor<%dxi64>) -> %s\n",
				bcast.n, brow.n, sh, na - 1, TY(&brow), na, TY(&bcast));
			prod = bin(c, "multiply", aa, bcast);
		}
		init = konst(c, accdt, 0, 0.0);
		for (int k = 0; k < na - 1; k++) od[k] = aa.d[k];
		red = nv(c, accdt, na - 1, od);
		snprintf(ax, sizeof ax, "%d", na - 1);
		E(c, "    %s = stablehlo.reduce(%s init: %s) applies stablehlo.add across dimensions = [%s] : (%s, %s) -> %s\n", red.n, prod.n, init.n, ax, TY(&prod), TYS(accdt), TY(&red));
		for (int k = 0; k < na - 1; k++) { dvo[k] = aa.d[k] < 0 ? dimv(c, &aa, k) : NULL; }
		od[na - 1] = 1; dvo[na - 1] = NULL;
		if (b1) {   /* a vector: the added dimension is not kept */
			for (int k = 0; k < na - 1; k++) red.sy[k] = a.sy[k];
			return round_wide(c, red, out);
		}
		{
			V r2 = reshape_to(c, red, na, od, dvo);

			for (int k = 0; k < na - 1; k++) r2.sy[k] = a.sy[k];
			return round_wide(c, r2, out);
		}
	}
	if (nb == 2 && na > 2 && dynamic(&a)) {   /* IREE cannot legalize the flattening that dot_general of a dynamic [..., k] by [k, n] needs: do it here */
		int64_t fd[2] = { -1, a.d[na - 1] };
		const char *cnt = ic(c, 1), *dv2[2];
		int64_t n1 = 1;
		bool stat = true;
		V fa, fr;
		int64_t rd2[2], od[ND];
		const char *dvo[ND];

		for (int k = 0; k < na - 1; k++) { cnt = ar2(c, "muli", cnt, dimv(c, &a, k)); if (a.d[k] < 0) stat = false; else n1 *= a.d[k]; }
		if (stat) fd[0] = n1;
		dv2[0] = cnt; dv2[1] = NULL;
		fa = reshape_to(c, a, 2, fd, dv2);
		rd2[0] = fd[0]; rd2[1] = b.d[1];
		fr = nv(c, accdt, 2, rd2);
		E(c, "    %s = stablehlo.dot_general %s, %s, contracting_dims = [1] x [0]%s : (%s, %s) -> %s\n", fr.n, fa.n, b.n, PREC(c, s, fa, b), TY(&fa), TY(&b), TY(&fr));
		for (int k = 0; k < na - 1; k++) { od[k] = a.d[k]; dvo[k] = a.d[k] < 0 ? dimv(c, &a, k) : NULL; }
		od[na - 1] = b.d[1]; dvo[na - 1] = NULL;
		r = reshape_to(c, fr, na, od, dvo);
		for (int k = 0; k < na - 1; k++) r.sy[k] = a.sy[k];
		return round_wide(c, r, out);
	}
	if (c->o->split_k && nb == 2 && !dynamic(&a) && !dynamic(&b)) {
		/* one row times a matrix (a decode step's projections): IREE's GPU code for a vector-matrix product with a small N runs few workgroups over the
		 * whole K (36.8 us for 576 x 1536 on a 3090). Split K into S chunks of about 192: a batched product [S, 1, K/S] x [S, K/S, N] and a sum over S
		 * (11.8 + 2.1 us). The sums are in the accumulation type either way */
		int64_t m = 1, K = a.d[na - 1], N = b.d[1], S = 0, best = 0;

		for (int k = 0; k < na - 1; k++) m *= a.d[k];
		for (int64_t q = 2; m == 1 && K >= 384 && N <= 8192 && q <= K / 64; q++) {   /* (a large N has workgroups enough: a head over a vocabulary is faster whole) */
			int64_t ch = K / q;

			if (K % q || ch > 256) continue;
			if (!S || (ch > best ? ch - 192 : 192 - ch) < (best > 192 ? best - 192 : 192 - best)) { S = q; best = ch; }
		}
		if (S) {
			int64_t d3a[3] = { S, 1, K / S }, d3b[3] = { S, K / S, N }, dr[3] = { S, 1, N }, dn[2] = { 1, N }, od[ND];
			V a3 = reshape_to(c, a, 3, d3a, NULL), b3 = reshape_to(c, b, 3, d3b, NULL), p3 = nv(c, accdt, 3, dr), sm = nv(c, accdt, 2, dn), init = konst(c, accdt, 0, 0.0), rr;

			E(c, "    %s = stablehlo.dot_general %s, %s, batching_dims = [0] x [0], contracting_dims = [2] x [1]%s : (%s, %s) -> %s\n", p3.n, a3.n, b3.n, PREC(c, s, a3, b3), TY(&a3), TY(&b3), TY(&p3));
			E(c, "    %s = stablehlo.reduce(%s init: %s) applies stablehlo.add across dimensions = [0] : (%s, %s) -> %s\n", sm.n, p3.n, init.n, TY(&p3), TYS(accdt), TY(&sm));
			for (int k = 0; k < na - 1; k++) od[k] = a.d[k];
			od[na - 1] = N;
			rr = reshape_to(c, sm, na, od, NULL);
			if (b1) {   /* a vector times a vector: the dimension of size 1 that was added */
				int64_t d1[ND];

				for (int k = 0; k < na - 1; k++) d1[k] = a.d[k];
				rr = reshape_to(c, rr, na - 1, d1, NULL);
			}
			if (a1) {
				int64_t d1[1] = { N };

				rr = reshape_to(c, rr, 1, d1, NULL);
			}
			return round_wide(c, rr, out);
		}
	}
	{
		int nbat = nb > 2 ? (na > 2 ? (na < nb ? nb : na) - 2 : nb - 2) : 0;
		int64_t bd[ND];

		if (nb > 2) {
			/* batch dimensions: broadcast both operands to the common batch shape; dimensions of unknown size must be statically the same */
			int64_t ra[ND], rb[ND];
			V ab[2];

			for (int k = 0; k < nbat; k++) {
				int ia = k - (nbat - (na - 2)), ib = k - (nbat - (nb - 2));
				int64_t da = ia >= 0 ? a.d[ia] : 1, db = ib >= 0 ? b.d[ib] : 1;

				if (da < 0 || db < 0) { if (!(da < 0 && db < 0) && !(da < 0 ? db == 1 : da == 1)) {} }
				bd[k] = da < 0 || db < 0 ? -1 : (da == 1 ? db : da);
				if ((da < 0 && db != 1 && db >= 0) || (db < 0 && da != 1 && da >= 0) || (da < 0 && db < 0)) { /* equality assumed, see hlo_step_supported */ }
				if (da < 0 || db < 0) bd[k] = da < 0 ? da : db;
			}
			for (int k = 0; k < nbat; k++) { ra[k] = bd[k]; rb[k] = bd[k]; }
			ra[nbat] = a.d[na - 2]; ra[nbat + 1] = a.d[na - 1]; rb[nbat] = b.d[nb - 2]; rb[nbat + 1] = b.d[nb - 1];
			ab[0] = a; ab[1] = b;
			for (int k = 0; k < 2; k++) {
				V x = ab[k];

				if (x.nd == nbat + 2) { bool same = true; for (int q = 0; q < nbat; q++) if (x.d[q] != bd[q]) same = false; if (same) continue; }
				{   /* a static expansion */
					int64_t *rr = k == 0 ? ra : rb;
					V one = x;
					V y = nv(c, x.dt, nbat + 2, rr);
					char dims[64] = "";
					size_t p = 0;

					for (int q = 0; q < x.nd; q++) p += snprintf(dims + p, sizeof dims - p, "%s%d", q ? ", " : "", q + (nbat + 2 - x.nd));
					if (dynamic(&y)) { fail(c, "matmul: batch dimensions of unknown size that differ in rank"); return a; }
					E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [%s] : (%s) -> %s\n", y.n, one.n, dims, TY(&one), TY(&y));
					ab[k] = y;
				}
			}
			a = ab[0]; b = ab[1]; na = a.nd; nb = b.nd;
			{
				size_t p = 0, q = 0;

				for (int k = 0; k < nbat; k++) {
					p += snprintf(bat + p, sizeof bat - p, "%s%d", k ? ", " : "", k);
					(void)q;
				}
			}
		}
		{
			int rn = 0;
			char bs[160] = "";

			if (nb > 2) {
				snprintf(bs, sizeof bs, "batching_dims = [%s] x [%s], ", bat, bat);
				for (int k = 0; k < nbat; k++) rd[rn++] = bd[k];
			}
			for (int k = 0; k < na - 1 - (nb > 2 ? nbat : 0) ; k++) rd[rn++] = a.d[(nb > 2 ? nbat : 0) + k];
			rd[rn++] = b.d[nb - 1];
			snprintf(con, sizeof con, "contracting_dims = [%d] x [%d]", na - 1, nb > 2 ? nbat : 0);
			r = nv(c, accdt, rn, rd);
			{ int q = 0; if (nb > 2) for (int k = 0; k < nbat; k++) r.sy[q++] = a.sy[k]; for (int k = 0; k < na - 1 - (nb > 2 ? nbat : 0); k++) r.sy[q++] = a.sy[(nb > 2 ? nbat : 0) + k]; r.sy[q] = b.sy[nb - 1]; }
			E(c, "    %s = stablehlo.dot_general %s, %s, %s%s%s : (%s, %s) -> %s\n", r.n, a.n, b.n, bs, con, PREC(c, s, a, b), TY(&a), TY(&b), TY(&r));
		}
	}
	if (a1 || b1) {   /* remove the added dimensions */
		int64_t d2[ND];
		const char *dv[ND];
		int n2 = 0;

		for (int k = 0; k < r.nd; k++) {
			bool drop = (a1 && k == r.nd - 2) || (b1 && k == r.nd - 1);

			if (a1 && b1 && (k == r.nd - 2 || k == r.nd - 1)) drop = true;
			if (!drop) { d2[n2] = r.d[k]; dv[n2++] = r.d[k] < 0 ? dimv(c, &r, k) : NULL; }
		}
		r = reshape_to(c, r, n2, d2, dv);
	}
	return round_wide(c, r, out);
}

/* reverse; unsigned elements go through a signless bitcast (IREE cannot legalize the reversal of unsigned values) */
static V reverse_v(T *c, V x, const char *dims)
{
	V xs = signless(c, x), r = nvlike(c, &xs, xs.dt);

	E(c, "    %s = stablehlo.reverse %s, dims = [%s] : %s\n", r.n, xs.n, dims, TY(&xs));
	if (xs.dt != x.dt) { V u = unsigned_again(c, r, x.dt); memcpy(u.sy, x.sy, sizeof u.sy); return u; }
	memcpy(r.sy, x.sy, sizeof r.sy);
	return r;
}

/* ---- movement ---- */

#define OPV(i) getv(c, s->operands[i])

static V getv(T *c, int32_t slot);
static V *getp(T *c, int32_t slot);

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

/* a scalar broadcast to the shape of `like` */
static V fillt(T *c, V k, const V *like)
{
	V r = nvlike(c, like, k.dt);
	const char *dims[ND], *sh;

	if (like->nd == 0) return k;
	for (int a = 0; a < like->nd; a++) dims[a] = dimv(c, like, a);
	sh = shape_tensor(c, dims, like->nd);
	E(c, "    %s = \"stablehlo.dynamic_broadcast_in_dim\"(%s, %s) <{broadcast_dimensions = array<i64>, known_expanding_dimensions = array<i64>, known_nonexpanding_dimensions = array<i64>}> : (%s, tensor<%dxi64>) -> %s\n",
		r.n, k.n, sh, TY(&k), like->nd, TY(&r));
	return r;
}

/* a Bool 0-d from a Bool tensor and a message */
static void chk_tensor(T *c, V ok, const char *msg) { if (c->o->checks) add_chk(c, all_true(c, ok), msg); }

/* Python slice normalisation as host scalars; n is the dimension. start/stop: NULL for None. Positive step: [s, e), else on the reversed axis */
static void slice_bounds(T *c, const char *n, const char *start, const char *stop, int64_t step, const char **so, const char **eo)
{
	const char *zero = ic(c, 0), *m1 = ic(c, -1), *s, *e;

	if (step > 0) {
		if (start) { s = arsel(c, arcmp(c, "slt", start, zero), ar2(c, "addi", start, n), start); s = ar2(c, "maxsi", s, zero); s = ar2(c, "minsi", s, n); } else s = zero;
		if (stop) { e = arsel(c, arcmp(c, "slt", stop, zero), ar2(c, "addi", stop, n), stop); e = ar2(c, "maxsi", e, zero); e = ar2(c, "minsi", e, n); } else e = n;
		e = ar2(c, "maxsi", e, s);
		*so = s; *eo = e;
	} else {
		const char *nm1 = ar2(c, "addi", n, m1);

		if (start) { s = arsel(c, arcmp(c, "slt", start, zero), ar2(c, "addi", start, n), start); s = ar2(c, "maxsi", s, m1); s = ar2(c, "minsi", s, nm1); } else s = nm1;
		if (stop) { e = arsel(c, arcmp(c, "slt", stop, zero), ar2(c, "addi", stop, n), stop); e = ar2(c, "maxsi", e, m1); e = ar2(c, "minsi", e, nm1); } else e = m1;
		{   /* on the reversed axis: s' = n-1-s, e' = n-1-e */
			const char *s2 = ar2(c, "subi", nm1, s), *e2 = ar2(c, "subi", nm1, e);

			e2 = ar2(c, "maxsi", e2, s2);
			*so = s2; *eo = e2;
		}
	}
}

static V slice_step(T *c, const sk_step *s, V x)
{
	uint32_t na = s->niv / 4;
	V r = nv(c, x.dt, s->ndim, s->dims);
	bool dyn_needed = false;

	for (int a = (int)na; a < x.nd; a++) r.sy[a] = x.sy[a];

	for (uint32_t i = 0; i < na; i++) {
		int64_t flags = s->iv[4 * i + 3];

		if (((flags >> 8) & 0xff) || ((flags >> 16) & 0xff) || x.d[i] < 0) dyn_needed = true;
	}
	if (na == 0) return x;
	if (!dyn_needed) {
		char rev[64] = "";
		size_t rp = 0;
		char spec[256] = "";
		size_t sp = 0;
		int nrev = 0;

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
		if (nrev) {   /* a negative step: slice (ascending) then reverse */
			V t = nv(c, x.dt, s->ndim, s->dims);

			E(c, "    %s = stablehlo.slice %s [%s] : (%s) -> %s\n", t.n, x.n, spec, TY(&x), TY(&t));
			r = reverse_v(c, t, rev);
			return r;
		}
		E(c, "    %s = stablehlo.slice %s [%s] : (%s) -> %s\n", r.n, x.n, spec, TY(&x), TY(&r));
		return r;
	}
	{
		const char *st[ND], *li[ND], *sr[ND], *sh_s, *sh_l, *sh_r;
		V cur = x;
		char rev[64] = "";
		size_t rp = 0;
		int nrev = 0;

		for (int a = 0; a < x.nd; a++) {
			if ((uint32_t)a < na && s->iv[4 * a + 2] < 0) { rp += snprintf(rev + rp, sizeof rev - rp, "%s%d", nrev++ ? ", " : "", a); }
		}
		if (nrev) cur = reverse_v(c, x, rev);
		for (int a = 0; a < x.nd; a++) {
			const char *n = dimv(c, &x, a);

			if ((uint32_t)a < na) {
				int64_t stp = s->iv[4 * a + 2], flags = s->iv[4 * a + 3];
				int ds = (int)((flags >> 8) & 0xff), de = (int)((flags >> 16) & 0xff);
				const char *a0 = (flags & 1) ? NULL : ds ? scalarv(c, getp(c, s->operands[ds])) : ic(c, s->iv[4 * a]);
				const char *a1 = (flags & 2) ? NULL : de ? scalarv(c, getp(c, s->operands[de])) : ic(c, s->iv[4 * a + 1]);

				if (ds && !(flags & 1)) a0 = scalarv(c, getp(c, s->operands[ds]));
				slice_bounds(c, n, a0, a1, stp, &st[a], &li[a]);
				sr[a] = ic(c, stp < 0 ? -stp : stp);
			} else { st[a] = ic(c, 0); li[a] = n; sr[a] = ic(c, 1); }
		}
		sh_s = shape_tensor(c, st, x.nd); sh_l = shape_tensor(c, li, x.nd); sh_r = shape_tensor(c, sr, x.nd);
		{
			V t = nv(c, x.dt, s->ndim, s->dims);

			for (int a = (int)na; a < x.nd; a++) t.sy[a] = x.sy[a];
			E(c, "    %s = stablehlo.real_dynamic_slice %s, %s, %s, %s : (%s, tensor<%dxi64>, tensor<%dxi64>, tensor<%dxi64>) -> %s\n", t.n, cur.n, sh_s, sh_l, sh_r, TY(&cur), x.nd, x.nd, x.nd, TY(&t));
			if (nrev) {   /* the result was cut from the reversed axes: its order is already the python order */
				return t;
			}
			return t;
		}
	}
}

/* indices into [0, n): what an out of range index becomes once the check has recorded it (a gather or scatter of IREE does not bounds check on the CPU) */
static V clamp_index(T *c, V v, V nb, V zb)
{
	V hi = bin(c, "subtract", nb, fillt(c, konst(c, SK_INT64, 1, 0), &v));

	v = sel(c, cmp(c, "GT", v, hi), hi, v);
	return sel(c, cmp(c, "LT", v, zb), zb, v);
}

static V take_step(T *c, const sk_step *s, V x, V idx)
{
	int ax = (int)s->iv[0], xn = x.nd, in = idx.nd;
	V r = nv(c, x.dt, s->ndim, s->dims);
	V i64v = convert(c, idx, SK_INT64);

	if (ax < 0) ax += xn;
	{ int q = 0; for (int a = 0; a < ax; a++) r.sy[q++] = x.sy[a]; for (int k = 0; k < in; k++) r.sy[q++] = idx.sy[k]; for (int a = ax + 1; a < xn; a++) r.sy[q++] = x.sy[a]; }
	{   /* negative indices count from the end: -n <= idx < n */
		V n = tensor_from_scalar(c, dimv(c, &x, ax), SK_INT64), z = konst(c, SK_INT64, 0, 0);
		V nb = fillt(c, n, &i64v), zb = fillt(c, z, &i64v);
		V neg = cmp(c, "LT", i64v, zb);

		if (c->o->checks) {
			V ge = cmp(c, "GE", i64v, bin(c, "subtract", zb, nb)), lt = cmp(c, "LT", i64v, nb);

			if (getenv("SKEIN_IREE_DEBUG_CHECKS")) {   /* each take its own check, named by its step and shapes */
				char m[200];

				int mod = atoi(getenv("SKEIN_IREE_DEBUG_CHECKS"));

				static int ntake;

				if (mod < 0) { int q = ntake++; snprintf(m, sizeof m, "take(): an index is out of bounds (pair %d)", q / -mod); if (getenv("SKEIN_IREE_DEBUG")) fprintf(stderr, "take #%d step %d %s %s\n", q, (int)(s - c->p->steps), TY(&x), TY(&idx)); }
				else if (mod > 1) snprintf(m, sizeof m, "take(): an index is out of bounds (group %d)", (int)(s - c->p->steps) % mod);
				else snprintf(m, sizeof m, "take(): an index is out of bounds (step %d, axis %d of %s, index %s)", (int)(s - c->p->steps), ax, TY(&x), TY(&idx));
				chk_tensor(c, bin(c, "and", ge, lt), own(c, m));
			} else chk_tensor(c, bin(c, "and", ge, lt), "take(): an index is out of bounds");
		}
		i64v = sel(c, neg, bin(c, "add", i64v, nb), i64v);
		i64v = clamp_index(c, i64v, nb, zb);
	}
	if (dynamic(&x) || dynamic(&idx)) {
		/* IREE lowers index_select with dynamic shapes only for a vector of indices: flatten them, select, and reshape the result */
		V flat = i64v, sel_;
		int64_t fd[1] = { -1 }, od[ND];
		const char *dv1[1], *dvo[ND];
		int q = 0;

		if (idx.nd != 1) {
			const char *cnt = ic(c, 1);

			for (int k = 0; k < idx.nd; k++) cnt = ar2(c, "muli", cnt, dimv(c, &idx, k));
			dv1[0] = cnt;
			fd[0] = -1;
			{
				bool stat = true;
				int64_t n1 = 1;

				for (int k = 0; k < idx.nd; k++) { if (idx.d[k] < 0) stat = false; else n1 *= idx.d[k]; }
				if (stat) fd[0] = n1;
			}
			flat = reshape_to(c, i64v, 1, fd, dv1);
		}
		{
			int64_t sd[ND];

			for (int a = 0; a < xn; a++) sd[a] = a == ax ? flat.d[0] : x.d[a];
			sel_ = nv(c, x.dt, xn, sd);
			E(c, "    %s = \"stablehlo.torch_index_select\"(%s, %s) <{dim = %d : i64, batch_dims = 0 : i64}> : (%s, %s) -> %s\n", sel_.n, x.n, flat.n, ax, TY(&x), TY(&flat), TY(&sel_));
		}
		if (idx.nd == 1) { memcpy(r.sy, sel_.sy, sizeof r.sy); return castto(c, sel_, r.d); }
		for (int a = 0; a < ax; a++) { od[q] = x.d[a]; dvo[q++] = x.d[a] >= 0 ? NULL : dimv(c, &x, a); }
		for (int k = 0; k < idx.nd; k++) { od[q] = idx.d[k]; dvo[q++] = idx.d[k] >= 0 ? NULL : dimv(c, &idx, k); }
		for (int a = ax + 1; a < xn; a++) { od[q] = x.d[a]; dvo[q++] = x.d[a] >= 0 ? NULL : dimv(c, &x, a); }
		{
			V out = reshape_to(c, sel_, q, od, dvo);

			memcpy(out.sy, r.sy, sizeof out.sy);
			return castto(c, out, r.d);
		}
	}
	{
		int64_t d2[ND];
		V ix;
		char off[64] = "", ss[96] = "";
		size_t p = 0, q = 0;
		int no = 0;

		for (int k = 0; k < in; k++) d2[k] = idx.d[k];
		d2[in] = 1;
		ix = nv(c, SK_INT64, in + 1, d2);
		E(c, "    %s = stablehlo.reshape %s : (%s) -> %s\n", ix.n, i64v.n, TY(&i64v), TY(&ix));
		for (int a = 0; a < xn; a++) {
			q += snprintf(ss + q, sizeof ss - q, "%s%" PRId64, a ? ", " : "", a == ax ? 1 : x.d[a]);
			if (a != ax) p += snprintf(off + p, sizeof off - p, "%s%d", no++ ? ", " : "", a < ax ? a : a - 1 + in);
		}
		E(c, "    %s = \"stablehlo.gather\"(%s, %s) <{dimension_numbers = #stablehlo.gather<offset_dims = [%s], collapsed_slice_dims = [%d], start_index_map = [%d], index_vector_dim = %d>, indices_are_sorted = false, slice_sizes = array<i64: %s>}> : (%s, %s) -> %s\n",
			r.n, x.n, ix.n, off, ax, ax, in, ss, TY(&x), TY(&ix), TY(&r));
	}
	return r;
}

static V scatter_step(T *c, const sk_step *s, V x, V idx, V upd)
{
	int ax = (int)s->iv[0], xn = x.nd, in = idx.nd, wd = x.dt;
	V i64v = convert(c, idx, SK_INT64), n, z, neg, ix, r, xx, uu;
	int64_t d2[ND];
	char win[64] = "";
	size_t p = 0;
	int nw = 0;

	if (ax < 0) ax += xn;
	n = tensor_from_scalar(c, dimv(c, &x, ax), SK_INT64);
	z = konst(c, SK_INT64, 0, 0);
	neg = cmp(c, "LT", i64v, fillt(c, z, &i64v));
	i64v = sel(c, neg, bin(c, "add", i64v, fillt(c, n, &i64v)), i64v);
	if (c->o->checks) {
		V ge = cmp(c, "GE", i64v, fillt(c, z, &i64v)), lt = cmp(c, "LT", i64v, fillt(c, n, &i64v));

		chk_tensor(c, bin(c, "and", ge, lt), "scatter_add(): an index is out of range");
	}
	i64v = clamp_index(c, i64v, fillt(c, n, &i64v), fillt(c, z, &i64v));
	for (int k = 0; k < in; k++) d2[k] = idx.d[k];
	d2[in] = 1;
	ix = nv(c, SK_INT64, in + 1, d2);
	{
		const char *dv[ND];

		for (int k = 0; k < in; k++) dv[k] = idx.d[k] < 0 ? dimv(c, &idx, k) : NULL;
		dv[in] = NULL;
		ix = reshape_to(c, i64v, in + 1, d2, dv);
	}
	for (int a = 0; a < xn; a++) if (a != ax) p += snprintf(win + p, sizeof win - p, "%s%d", nw++ ? ", " : "", a < ax ? a : a - 1 + in);
	if (is_low(wd)) { xx = convert(c, x, SK_FLOAT32); uu = convert(c, upd, SK_FLOAT32); } else { xx = x; uu = convert(c, upd, wd); }
	{   /* the updates take the static sizes that the indices and x know (IREE compares them statically) */
		int64_t md[ND] = {0};
		int q = 0;

		for (int k = 0; k < ax; k++, q++) md[q] = xx.d[k] >= 0 ? xx.d[k] : uu.d[q];
		for (int k = 0; k < in; k++, q++) md[q] = idx.d[k] >= 0 ? idx.d[k] : uu.d[q];
		for (int k = ax + 1; k < xn; k++, q++) md[q] = xx.d[k] >= 0 ? xx.d[k] : uu.d[q];
		uu = castto(c, uu, md);
	}
	{   /* IREE's scatter wants the update dimensions as [indices..., window...]: transpose */
		int perm[ND], np_ = 0;
		int64_t td[ND];
		char pl[96] = "";
		size_t pp = 0;
		V tu;

		for (int k = ax; k < ax + in; k++) perm[np_++] = k;
		for (int k = 0; k < ax; k++) perm[np_++] = k;
		for (int k = ax + in; k < uu.nd; k++) perm[np_++] = k;
		for (int k = 0; k < np_; k++) { td[k] = uu.d[perm[k]]; pp += snprintf(pl + pp, sizeof pl - pp, "%s%d", k ? ", " : "", perm[k]); }
		tu = nv(c, uu.dt, uu.nd, td);
		E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", tu.n, uu.n, pl, TY(&uu), TY(&tu));
		uu = tu;
		win[0] = 0;
		pp = 0;
		for (int k = 0; k < xn - 1; k++) pp += snprintf(win + pp, sizeof win - pp, "%s%d", k ? ", " : "", in + k);
	}
	r = nvlike(c, &xx, xx.dt);
	E(c, "    %s = \"stablehlo.scatter\"(%s, %s, %s) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [%s], inserted_window_dims = [%d], scatter_dims_to_operand_dims = [%d], index_vector_dim = %d>, indices_are_sorted = false, unique_indices = false}> ({\n"
		"      ^bb0(%%a%u: %s, %%b%u: %s):\n        %%s%u = stablehlo.add %%a%u, %%b%u : %s\n        stablehlo.return %%s%u : %s\n    }) : (%s, %s, %s) -> %s\n",
		r.n, xx.n, ix.n, uu.n, win, ax, ax, in, c->uniq, TYS(xx.dt), c->uniq, TYS(xx.dt), c->uniq, c->uniq, c->uniq, TYS(xx.dt), c->uniq, TYS(xx.dt), TY(&xx), TY(&ix), TY(&uu), TY(&r));
	c->uniq++;
	return convert(c, r, s->dtype);
}

/* A sort of key (the order of topk(): largest or smallest first, NaN the greatest) with the positions idx along dim, equal keys by position: the
 * result is the same whether the sort is stable or not. The sorted key and positions in *ok, *oi. */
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
		else snprintf(dst, 700, "        %%o%u = stablehlo.compare %s, %%%s%u, %%%s%u, SIGNED : (%s, %s) -> tensor<i1>\n", v, largest ? "GT" : "LT", x1, u, y1, u, TYS(wdt), TYS(wdt));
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

/* the scalar constant v (bits: the element's bit pattern for floats, the value for integers) of dtype dt */
static const char *bits_const(T *c, int dt, uint64_t bits)
{
	const char *n = sn(c);

	if (is_float(dt)) E(c, "    %s = stablehlo.constant dense<0x%0*" PRIX64 "> : %s\n", n, (int)hlo_dt_size(dt) * 2, bits, TYS(dt));
	else E(c, "    %s = stablehlo.constant dense<%" PRId64 "> : %s\n", n, (int64_t)bits, TYS(dt));
	return n;
}

/* the scalar n broadcast to the shape of like (static) */
static const char *bcast_scalar(T *c, const char *n, int dt, const V *like)
{
	V r = nv(c, dt, like->nd, like->d);

	E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [] : (%s) -> %s\n", r.n, n, TYS(dt), TY(&r));
	return own(c, r.n);
}

/* the key that goes after every other in the order of topk() (with a position after every real one): largest: -inf or the lowest integer; smallest:
 * NaN (the greatest) or the largest integer */
static uint64_t last_bits(int wdt, bool largest)
{
	if (wdt == SK_FLOAT64) return largest ? 0xFFF0000000000000ull : 0x7FF8000000000000ull;
	if (is_float(wdt)) return largest ? 0xFF800000u : 0x7FC00000u;
	if (wdt == SK_INT64) return largest ? (uint64_t)INT64_MIN : (uint64_t)INT64_MAX;
	return largest ? (uint64_t)(int64_t)INT32_MIN : (uint64_t)INT32_MAX;
}

static void pad_rows(T *c, V *key, V *idx, int64_t q, bool largest, int64_t npos);

/* one variadic reduction of (key, idx) over dimension dim to the first in the order of topk() */
static void reduce_best(T *c, V key, V idx, int dim, bool largest, const char *lk, const char *lp, V *ok, V *oi)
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
		rn, key.n, idx.n, lk, lp, dim, u, sk, u, si, u, sk, u, si, body,
		u, u, u, u, sk, u, u, u, u, si, u, u, sk, si,
		tk, ti, sk, si, tbk, tbi);
	snprintf(bk.n, sizeof bk.n, "%s#0", rn);
	snprintf(bi.n, sizeof bi.n, "%s#1", rn);
	*ok = bk; *oi = bi;
}

/* topk() for a small k by k reductions instead of a sort, on key [R, n] (the axis last): each finds the first key in the order of topk() with its
 * position, which is then replaced by the key that goes last at a position after every real one. Each reduction runs in levels over chunks of 256
 * (IREE gives a variadic reduction one workgroup a row: a whole vocabulary in one is milliseconds). A sort of the axis would run in one workgroup
 * too, in shared memory (a 248,320-entry vocabulary does not fit) and slowly. Results [R, k] in *ok, *oi. */
static void topk_reduce(T *c, V key, int64_t k, bool largest, int idt, V *ok, V *oi)
{
	const int64_t C = 256;
	int wdt = key.dt;
	int64_t R = key.d[0], n = key.d[1], d1[2] = { R, 1 }, dk[2] = { R, k };
	const char *lk = bits_const(c, wdt, last_bits(wdt, largest)), *lp = bits_const(c, idt, (uint64_t)n);
	V idx = nv(c, idt, 2, key.d), vals[16], poss[16];

	E(c, "    %s = stablehlo.iota dim = 1 : %s\n", idx.n, TY(&idx));
	for (int64_t r = 0; r < k; r++) {
		V t = key, io = idx, bk, bi;

		while (t.d[1] > C) {   /* the best of each chunk */
			int64_t d3[3], d2[2];

			pad_rows(c, &t, &io, C, largest, n);
			d3[0] = R; d3[1] = t.d[1] / C; d3[2] = C;
			t = reshape_to(c, t, 3, d3, NULL); io = reshape_to(c, io, 3, d3, NULL);
			reduce_best(c, t, io, 2, largest, lk, lp, &t, &io);
			d2[0] = R; d2[1] = d3[1];
			(void)d2;
		}
		reduce_best(c, t, io, 1, largest, lk, lp, &bk, &bi);
		vals[r] = reshape_to(c, bk, 2, d1, NULL); poss[r] = reshape_to(c, bi, 2, d1, NULL);
		if (r + 1 < k) {   /* the winner out of the race */
			V full = nv(c, idt, 2, key.d), eq = nv(c, SK_BOOL, 2, key.d), nk = nv(c, wdt, 2, key.d), ni = nv(c, idt, 2, key.d);
			const char *bl = bcast_scalar(c, lk, wdt, &key), *bp = bcast_scalar(c, lp, idt, &idx);
			char tb[320];

			snprintf(tb, sizeof tb, "%s", TY(&bi));
			E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [0] : (%s) -> %s\n", full.n, bi.n, tb, TY(&full));
			E(c, "    %s = stablehlo.compare EQ, %s, %s, SIGNED : (%s, %s) -> %s\n", eq.n, idx.n, full.n, TY(&idx), TY(&full), TY(&eq));
			E(c, "    %s = stablehlo.select %s, %s, %s : (%s, %s, %s) -> %s\n", nk.n, eq.n, bl, key.n, TY(&eq), TY(&key), TY(&key), TY(&nk));
			E(c, "    %s = stablehlo.select %s, %s, %s : (%s, %s, %s) -> %s\n", ni.n, eq.n, bp, idx.n, TY(&eq), TY(&idx), TY(&idx), TY(&ni));
			key = nk; idx = ni;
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

/* [R, L] -> [R, L padded to a multiple of q]: key with the value that sorts after every real one (largest: -inf or the lowest integer, which loses
 * ties to a real one by position; smallest: NaN, the greatest, or the largest integer), positions with npos (after every real position) */
static void pad_rows(T *c, V *key, V *idx, int64_t q, bool largest, int64_t npos)
{
	int64_t L = key->d[1], P = (L + q - 1) / q * q, d[2] = { key->d[0], P };
	int wdt = key->dt;
	uint64_t pk;
	V nk, ni;

	if (P == L) return;
	pk = last_bits(wdt, largest);
	{
		const char *pv = bits_const(c, wdt, pk), *pi = bits_const(c, idx->dt, (uint64_t)npos);

		nk = nv(c, wdt, 2, d); ni = nv(c, idx->dt, 2, d);
		E(c, "    %s = stablehlo.pad %s, %s, low = [0, 0], high = [0, %" PRId64 "], interior = [0, 0] : (%s, %s) -> %s\n", nk.n, key->n, pv, P - L, TY(key), TYS(wdt), TY(&nk));
		E(c, "    %s = stablehlo.pad %s, %s, low = [0, 0], high = [0, %" PRId64 "], interior = [0, 0] : (%s, %s) -> %s\n", ni.n, idx->n, pi, P - L, TY(idx), TYS(idx->dt), TY(&ni));
	}
	*key = nk; *idx = ni;
}

/* topk(): a stable sort of the operand along the axis with its positions (NaN is the greatest, ties keep the lower position first), then the first k.
 * Where the axis is longer than the target can sort in one dispatch (hlo_opts.sort_chunk: a GPU sorts in shared memory, so a vocabulary of 248,320
 * does not fit), in rounds: the axis cut into chunks, the first k of each chunk kept, the survivors (in the order of their positions) sorted again.
 * The comparison carries the original positions, so the result is that of the one sort: the same values, indices and ties. */
static V topk_step(T *c, const sk_step *s, int slot, V x)
{
	int64_t k = s->iv[0];
	int ax = (int)s->iv[1], nd = x.nd, wdt = is_low(x.dt) ? SK_FLOAT32 : x.dt;
	bool largest = s->iv[2] != 0, dyn = false;
	V key, idx, r;
	uint32_t ci;

	(void)slot;
	for (int a = 0; a < nd; a++) if (x.d[a] < 0) dyn = true;
	/* the positions in Int32 when the axis fits (IREE turns the sort and slice into chlo.top_k, which only takes Int32 indices), converted at the end */
	int idt = !dyn && x.d[ax] <= INT32_MAX ? SK_INT32 : SK_INT64;
	/* the chunk of a sort round: as short as k allows (a GPU sorts one chunk in one workgroup, in time that grows faster than its length), at most
	 * what the target sorts in one dispatch */
	int64_t C = c->o->sort_chunk;
	if (C > 0) { int64_t q = 256; while (q < 4 * k) q *= 2; if (q < C) C = q; }
	for (ci = 0; ci < c->ntk; ci++) if (c->tk[ci].slot == s->operands[0] && c->tk[ci].iv[0] == s->iv[0] && c->tk[ci].iv[1] == s->iv[1] && c->tk[ci].iv[2] == s->iv[2]) break;
	if (ci == c->ntk) {
		V ky = convert(c, x, wdt), ik, ii;

		if (c->ntk == 8) { fail(c, "too many topk operations in one module"); return x; }
		bool small = !dyn && k <= 16 && x.d[ax] > 256;   /* k reductions (any target: it is faster than the sort everywhere) */

		if (small || (!dyn && C > 0 && x.d[ax] > C && 2 * k <= C)) {
			/* the axis last, the other dimensions as rows: [R, n] */
			int perm[ND], inv[ND], m = 0;
			int64_t R = 1, n = x.d[ax], td[ND], d2[2], d3[3];
			V t = ky, io;

			for (int a = 0; a < nd; a++) if (a != ax) { perm[m++] = a; R *= x.d[a]; }
			perm[m] = ax;
			for (int a = 0; a < nd; a++) { td[a] = x.d[perm[a]]; inv[perm[a]] = a; }
			if (ax != nd - 1) {
				char ps[128] = "";
				size_t pp = 0;

				for (int a = 0; a < nd; a++) pp += (size_t)snprintf(ps + pp, sizeof ps - pp, "%s%d", a ? ", " : "", perm[a]);
				t = nv(c, wdt, nd, td);
				E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", t.n, ky.n, ps, TY(&ky), TY(&t));
			}
			d2[0] = R; d2[1] = n;
			t = reshape_to(c, t, 2, d2, NULL);
			if (small) topk_reduce(c, t, k, largest, idt, &ik, &ii);
			else {
			io = nv(c, idt, 2, d2);
			E(c, "    %s = stablehlo.iota dim = 1 : %s\n", io.n, TY(&io));
			{   /* not a constant of the module: it is sorted in place (see below) */
				V b = nvlike(c, &io, idt);

				E(c, "    %s = stablehlo.optimization_barrier %s : %s\n", b.n, io.n, TY(&io));
				io = b;
			}
			while (t.d[1] > C) {
				int64_t L, mc;
				V sk, si, a, b;

				pad_rows(c, &t, &io, C, largest, n);
				L = t.d[1]; mc = L / C;
				d3[0] = R; d3[1] = mc; d3[2] = C;
				a = reshape_to(c, t, 3, d3, NULL); b = reshape_to(c, io, 3, d3, NULL);
				sort_kv(c, a, b, 2, largest, &sk, &si);
				{   /* the first k of each chunk, in chunk order (so in order of position among equal keys) */
					int64_t ds[3] = { R, mc, k };
					V tk = nv(c, wdt, 3, ds), ti = nv(c, idt, 3, ds);

					E(c, "    %s = stablehlo.slice %s [0:%" PRId64 ":1, 0:%" PRId64 ":1, 0:%" PRId64 ":1] : (%s) -> %s\n", tk.n, sk.n, R, mc, k, TY(&sk), TY(&tk));
					E(c, "    %s = stablehlo.slice %s [0:%" PRId64 ":1, 0:%" PRId64 ":1, 0:%" PRId64 ":1] : (%s) -> %s\n", ti.n, si.n, R, mc, k, TY(&si), TY(&ti));
					d2[0] = R; d2[1] = mc * k;
					t = reshape_to(c, tk, 2, d2, NULL); io = reshape_to(c, ti, 2, d2, NULL);
				}
				{   /* the survivors as values of their own: IREE's CUDA code generation cannot bufferize a sort fused with the previous sort's slice */
					const char *ob = sn(c);
					V bt = nvlike(c, &t, t.dt), bi = nvlike(c, &io, io.dt);

					E(c, "    %s:2 = stablehlo.optimization_barrier %s, %s : %s, %s\n", ob, t.n, io.n, TY(&t), TY(&io));
					snprintf(bt.n, sizeof bt.n, "%s#0", ob); snprintf(bi.n, sizeof bi.n, "%s#1", ob);
					t = bt; io = bi;
				}
			}
			sort_kv(c, t, io, 1, largest, &ik, &ii);
			}
			/* back to the operand's layout, the axis now k ... t.d[1] long */
			{
				int64_t L = ik.d[1], od[ND] = { 0 }, bd[ND] = { 0 };
				char ps[128] = "";
				size_t pp = 0;

				for (int a = 0; a < nd; a++) bd[a] = a == nd - 1 ? L : td[a];
				ik = reshape_to(c, ik, nd, bd, NULL); ii = reshape_to(c, ii, nd, bd, NULL);
				if (ax != nd - 1) {
					V tk, ti;

					for (int a = 0; a < nd; a++) { od[a] = bd[inv[a]]; pp += (size_t)snprintf(ps + pp, sizeof ps - pp, "%s%d", a ? ", " : "", inv[a]); }
					tk = nv(c, wdt, nd, od); ti = nv(c, idt, nd, od);
					E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", tk.n, ik.n, ps, TY(&ik), TY(&tk));
					E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", ti.n, ii.n, ps, TY(&ii), TY(&ti));
					ik = tk; ii = ti;
				}
			}
		} else {
			V io = nv(c, idt, nd, x.d);

			if (!dyn) E(c, "    %s = stablehlo.iota dim = %d : %s\n", io.n, ax, TY(&io));
			else {
				const char *dv[ND];

				for (int a = 0; a < nd; a++) dv[a] = dimv(c, &x, a);
				E(c, "    %s = \"stablehlo.dynamic_iota\"(%s) <{iota_dimension = %d : i64}> : (tensor<%dxi64>) -> %s\n", io.n, shape_tensor(c, dv, nd), ax, nd, TY(&io));
			}
			memcpy(io.sy, x.sy, sizeof io.sy);
			if (!dyn) {   /* the positions as a value of the run: hoisted into a constant of the module, IREE's CUDA code sorted a buffer it had not
				 * filled when the memory was reused (a wrong order on the second run, round 8) */
				V b = nvlike(c, &io, idt);

				E(c, "    %s = stablehlo.optimization_barrier %s : %s\n", b.n, io.n, TY(&io));
				io = b;
			}
			sort_kv(c, ky, io, ax, largest, &ik, &ii);
		}
		c->tk[ci].slot = s->operands[0]; memcpy(c->tk[ci].iv, s->iv, sizeof c->tk[ci].iv); c->tk[ci].key = ik; c->tk[ci].idx = ii;
		c->ntk++;
		if (c->o->checks && x.d[ax] < 0) add_chk_i1(c, arcmp(c, "sle", ic(c, k), dimv(c, &x, ax)), "topk(): k is larger than the axis");
	}
	key = c->tk[ci].key; idx = c->tk[ci].idx;
	{
		V src = s->op == SKOP_TOPK_INDICES ? idx : key;

		r = nv(c, src.dt, s->ndim, s->dims);
		for (int a = 0; a < nd; a++) if (a != ax) r.sy[a] = x.sy[a];
		if (!dyn) {
			char spec[256] = "";
			size_t sp = 0;

			for (int a = 0; a < nd; a++) sp += (size_t)snprintf(spec + sp, sizeof spec - sp, "%s0:%" PRId64 ":1", a ? ", " : "", a == ax ? k : x.d[a]);
			E(c, "    %s = stablehlo.slice %s [%s] : (%s) -> %s\n", r.n, src.n, spec, TY(&src), TY(&r));
		} else {
			const char *st[ND], *li[ND], *sr[ND];

			for (int a = 0; a < nd; a++) { st[a] = ic(c, 0); li[a] = a == ax ? ic(c, k) : dimv(c, &x, a); sr[a] = ic(c, 1); }
			E(c, "    %s = stablehlo.real_dynamic_slice %s, %s, %s, %s : (%s, tensor<%dxi64>, tensor<%dxi64>, tensor<%dxi64>) -> %s\n", r.n, src.n, shape_tensor(c, st, nd), shape_tensor(c, li, nd), shape_tensor(c, sr, nd), TY(&src), nd, nd, nd, TY(&r));
		}
		if (r.dt != s->dtype) r = convert(c, r, s->dtype);   /* the values in the dtype of x, the indices in Int64 */
	}
	return r;
}

static void mark_mut(T *c, int32_t slot);
/* whether the slot is the result of a reduction (through reshapes and broadcasts) */
static bool from_reduce(T *c, int32_t slot)
{
	while (slot >= 0) {
		const sk_step *s = &c->p->steps[slot];

		if (s->kind != SK_STEP_OP) return false;
		if (s->op == SKOP_SUM || s->op == SKOP_MAX || s->op == SKOP_PROD) return true;
		if ((s->op != SKOP_RESHAPE && s->op != SKOP_BROADCAST_TO) || !s->noperands) return false;
		slot = s->operands[0];
	}
	return false;
}

/* the slot whose buffer IREE may write in place (the base of an update): followed through reshapes, which are views */
static void mark_mut(T *c, int32_t slot)
{
	while (slot >= 0) {
		const sk_step *s = &c->p->steps[slot];

		c->mut[slot] = 1;
		if (s->kind != SK_STEP_OP || s->op != SKOP_RESHAPE || !s->noperands) break;
		slot = s->operands[0];
	}
}

static V update_slice_step(T *c, const sk_step *s, V x, V v)
{
	int nd = x.nd;
	const char *st[ND];
	V r;
	const char *okc = NULL;

	for (int a = 0; a < nd; a++) {
		/* the starts as host scalars: IREE reads the offsets of a dynamic_update_slice to the host anyway, once per value here (a start computed on
		 * the device and given to the update as a tensor costs a read-back per update) */
		const char *start = s->iv[2 * a + 1] ? scalarv(c, getp(c, s->operands[s->iv[2 * a + 1]])) : ic(c, s->iv[2 * a]);
		const char *fits = arb(c, "andi", arcmp(c, "sge", start, ic(c, 0)), arcmp(c, "sle", ar2(c, "addi", start, dimv(c, &v, a)), dimv(c, &x, a)));

		st[a] = start;
		okc = okc ? arb(c, "andi", okc, fits) : fits;
	}
	if (okc && c->o->checks) add_chk_i1(c, (okc), "update_slice(): the region does not fit the tensor");
	v = convert(c, v, x.dt);
	if (!dynamic(&x) && !dynamic(&v)) {
		V idx[ND];
		char al[512] = "", ty[512] = "";
		size_t p = 0, q = 0;

		for (int a = 0; a < nd; a++) {
			idx[a] = s->iv[2 * a + 1] ? convert(c, getv(c, s->operands[s->iv[2 * a + 1]]), SK_INT64) : konst(c, SK_INT64, s->iv[2 * a], 0);
			p += snprintf(al + p, sizeof al - p, ", %s", idx[a].n);
			q += snprintf(ty + q, sizeof ty - q, ", %s", TYS(SK_INT64));
		}
		r = nvlike(c, &x, x.dt);
		E(c, "    %s = stablehlo.dynamic_update_slice %s, %s%s : (%s, %s%s) -> %s\n", r.n, x.n, v.n, al, TY(&x), TY(&v), ty, TY(&r));
		return r;
	}
	/* dynamic shapes: v is expanded to the size of x along every axis with an index select (clamped), and a mask picks the region */
	{
		V g = v, mask = fillv(c, &x, 1, 0);
		V mk;

		(void)mk;
		mask = nvlike(c, &x, SK_BOOL);
		{
			V tr = konst(c, SK_BOOL, 1, 0);

			mask = fillt(c, tr, &x);
		}
		for (int a = 0; a < nd; a++) {
			const char *xd = dimv(c, &x, a), *vd = dimv(c, &v, a);
			V io = nv(c, SK_INT64, 1, (int64_t[]){ -1 }), ix, sk, lo, hi, cl;
			const char *sh = shape_tensor(c, (const char *[]){ xd }, 1);
			int64_t gd[ND];
			V ng;

			E(c, "    %s = \"stablehlo.dynamic_iota\"(%s) <{iota_dimension = 0 : i64}> : (tensor<1xi64>) -> %s\n", io.n, sh, TY(&io));
			sk = tensor_from_scalar(c, st[a], SK_INT64);
			{
				V skb = fillt(c, sk, &io), rel = bin(c, "subtract", io, skb);
				V z = konst(c, SK_INT64, 0, 0), top = tensor_from_scalar(c, ar2(c, "subi", vd, ic(c, 1)), SK_INT64);

				lo = z; hi = top;
				cl = nvlike(c, &rel, SK_INT64);
				E(c, "    %s = stablehlo.clamp %s, %s, %s : (%s, %s, %s) -> %s\n", cl.n, lo.n, rel.n, hi.n, TYS(SK_INT64), TY(&rel), TYS(SK_INT64), TY(&cl));
				ix = cl;
				{
					V inr = bin(c, "and", cmp(c, "GE", rel, fillt(c, z, &rel)), cmp(c, "LT", rel, fillt(c, tensor_from_scalar(c, vd, SK_INT64), &rel)));
					V bm = nvlike(c, &x, SK_BOOL);
					const char *dv[ND], *shx;

					for (int k = 0; k < nd; k++) dv[k] = dimv(c, &x, k);
					shx = shape_tensor(c, dv, nd);
					E(c, "    %s = \"stablehlo.dynamic_broadcast_in_dim\"(%s, %s) <{broadcast_dimensions = array<i64: %d>, known_expanding_dimensions = array<i64>, known_nonexpanding_dimensions = array<i64: 0>}> : (%s, tensor<%dxi64>) -> %s\n",
						bm.n, inr.n, shx, a, TY(&inr), nd, TY(&bm));
					mask = bin(c, "and", mask, bm);
				}
			}
			memcpy(gd, g.d, sizeof gd);
			gd[a] = x.d[a];
			ng = nv(c, g.dt, nd, gd);
			E(c, "    %s = \"stablehlo.torch_index_select\"(%s, %s) <{dim = %d : i64, batch_dims = 0 : i64}> : (%s, %s) -> %s\n", ng.n, g.n, ix.n, a, TY(&g), TY(&ix), TY(&ng));
			g = ng;
		}
		{
			V gx = castto(c, g, x.d);

			return sel(c, mask, gx, x);
		}
	}
}

/* ---- the step switch ---- */

typedef struct { T *c; int32_t *arg_slot; uint32_t narg, cap; bool *defined; char (*arg_ty)[200]; } G;
static _Thread_local G *cur_g;

static V *getp(T *c, int32_t slot)
{
	G *g = cur_g;
	V *v = &c->val[slot];

	if (!g->defined[slot] && !v->n[0]) {
		const sk_step *s = &c->p->steps[slot];

		if (s->ndim < 0) { fail(c, "a value of unknown rank"); v->dt = SK_FLOAT32; snprintf(v->n, sizeof v->n, "%%bad"); return v; }
		if (s->dtype < 0 || !hlo_element_type(s->dtype)) { fail(c, "a value of dtype %s", s->dtype < 0 ? "unknown" : hlo_dt_name(s->dtype)); v->dt = SK_FLOAT32; snprintf(v->n, sizeof v->n, "%%bad"); return v; }
		v->dt = s->dtype; v->nd = s->ndim;
		for (int i = 0; i < s->ndim; i++) { v->d[i] = s->dims[i] >= 0 ? s->dims[i] : -1; if (v->d[i] < 0) v->sy[i] = ++c->nsym; }
		snprintf(v->n, sizeof v->n, "%%arg%u", g->narg);
		if (g->narg == g->cap) { g->cap = g->cap ? g->cap * 2 : 16; g->arg_slot = erealloc(g->arg_slot, g->cap * sizeof(int32_t)); g->arg_ty = erealloc(g->arg_ty, g->cap * sizeof *g->arg_ty); }
		g->arg_slot[g->narg] = slot;
		if (c->o->unpack4 && (v->dt == SK_UINT4 || v->dt == SK_INT4) && v->nd > 0 && v->d[v->nd - 1] > 0 && v->d[v->nd - 1] % 2 == 0) {
			/* 4-bit values come as their bytes ([..., n/2] UInt8, the first in the low nibble) and are unpacked here: the Vulkan target has no
			 * 4-bit types (vector.bitcast to i4 does not legalize) */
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
			l2 = reshape_to(c, lo, by.nd + 1, d2, NULL); h2 = reshape_to(c, hi, by.nd + 1, d2, NULL);
			d2[by.nd] = 2;
			pr = nv(c, SK_UINT8, by.nd + 1, d2);
			E(c, "    %s = stablehlo.concatenate %s, %s, dim = %d : (%s, %s) -> %s\n", pr.n, l2.n, h2.n, by.nd, TY(&l2), TY(&h2), TY(&pr));
			for (int i = 0; i < v->nd; i++) d1[i] = v->d[i];
			out = reshape_to(c, pr, v->nd, d1, NULL);
			if (sgn) {   /* two's complement nibbles: v - 16 where v >= 8 */
				V w = convert(c, out, SK_INT8), big = cmp(c, "GE", w, fillt(c, konst(c, SK_INT8, 8, 0), &w));
				out = sel(c, big, bin(c, "subtract", w, fillt(c, konst(c, SK_INT8, 16, 0), &w)), w);
			}
			memcpy(out.sy, v->sy, sizeof out.sy);
			*v = out;
		} else snprintf(g->arg_ty[g->narg], sizeof g->arg_ty[0], "%s", TY(v));
		g->narg++;
	}
	return v;
}
static V getv(T *c, int32_t slot) { return *getp(c, slot); }

static V arange_step(T *c, const sk_step *s)
{
	bool is_f = s->iv[3];
	uint32_t mask = (uint32_t)s->iv[5], next = 0;
	int w = is_f ? SK_FLOAT64 : SK_INT64;
	V io, r;
	int64_t len = s->iv[4];
	const char *bnd[3] = { NULL, NULL, NULL };
	double fb[3] = {0};
	int64_t ib[3] = {0};

	for (int k = 0; k < 3; k++) {
		if (mask & (1u << k)) bnd[k] = scalarv(c, getp(c, s->operands[next++]));
		else if (is_f) memcpy(&fb[k], &s->iv[k], 8);
		else ib[k] = s->iv[k];
	}
	if (is_f && mask) { fail(c, "arange of floating point values with run-time bounds"); return konst(c, SK_FLOAT32, 0, 0); }
	if (!is_f && !mask && len >= 0 && (s->dtype == SK_INT32 || s->dtype == SK_FLOAT32)) {
		/* static bounds that fit 32 bits (exactly, for Float32): computed in Int32, without the 64-bit integers that IREE's GPU code handles badly
		 * (an argmax over a vocabulary went wrong on CUDA, round 8) */
		int64_t last = ib[0] + ib[2] * (len > 0 ? len - 1 : 0), lim = s->dtype == SK_INT32 ? INT32_MAX : (1 << 24);

		if (ib[0] >= -lim && ib[0] <= lim && last >= -lim && last <= lim) w = SK_INT32;
	}
	if (len >= 0) {
		io = nv(c, w, 1, &len);
		E(c, "    %s = stablehlo.iota dim = 0 : %s\n", io.n, TY(&io));
	} else {   /* run-time bounds: length = max(0, ceil((stop - start) / step)) */
		const char *a = bnd[0] ? bnd[0] : ic(c, ib[0]), *b = bnd[1] ? bnd[1] : ic(c, ib[1]), *st = bnd[2] ? bnd[2] : ic(c, ib[2]);
		const char *diff = ar2(c, "subi", b, a), *one = ic(c, 1), *neg = arcmp(c, "slt", st, ic(c, 0));
		const char *num = arsel(c, neg, ar2(c, "subi", diff, ar2(c, "addi", st, ar2(c, "subi", ic(c, 0), one))), ar2(c, "addi", diff, ar2(c, "subi", st, one)));
		const char *ln = ar2(c, "maxsi", ic(c, 0), ar2(c, "divsi", num, st));
		const char *sh = shape_tensor(c, &ln, 1);

		io = nv(c, w, 1, (int64_t[]){ -1 });
		E(c, "    %s = \"stablehlo.dynamic_iota\"(%s) <{iota_dimension = 0 : i64}> : (tensor<1xi64>) -> %s\n", io.n, sh, TY(&io));
	}
	{
		V st, a0, prod, sum;

		if (is_f) { st = konst(c, w, 0, fb[2]); a0 = konst(c, w, 0, fb[0]); }
		else {
			st = bnd[2] ? tensor_from_scalar(c, bnd[2], w) : konst(c, w, ib[2], 0);
			a0 = bnd[0] ? tensor_from_scalar(c, bnd[0], w) : konst(c, w, ib[0], 0);
		}
		prod = bin(c, "multiply", io, fillt(c, st, &io));
		sum = bin(c, "add", prod, fillt(c, a0, &io));
		r = convert(c, sum, s->dtype);
	}
	return r;
}

static V full_step(T *c, const sk_step *s)
{
	int nd = (int)s->niv - 1;
	V k = konst(c, s->dtype, s->iv[s->niv - 1], s->fv), r;
	int64_t d[ND] = {0};
	const char *dv[ND];
	bool dyn = false;

	for (int a = 0; a < nd; a++) {
		int64_t e = s->iv[a];

		if (e <= -SK_DYN) { d[a] = -1; dv[a] = scalarv(c, getp(c, s->operands[-e - SK_DYN])); dyn = true; }
		else { d[a] = e; dv[a] = ic(c, e); }
	}
	r = nv(c, s->dtype, nd, d);
	if (nd == 0) return k;
	if (!dyn) { E(c, "    %s = stablehlo.broadcast_in_dim %s, dims = [] : (%s) -> %s\n", r.n, k.n, TYS(s->dtype), TY(&r)); return r; }
	{
		const char *sh = shape_tensor(c, dv, nd);

		E(c, "    %s = \"stablehlo.dynamic_broadcast_in_dim\"(%s, %s) <{broadcast_dimensions = array<i64>, known_expanding_dimensions = array<i64>, known_nonexpanding_dimensions = array<i64>}> : (%s, tensor<%dxi64>) -> %s\n", r.n, k.n, sh, TYS(s->dtype), nd, TY(&r));
	}
	return r;
}

/* dimension values of a reshape/broadcast target; entries: literal, -1 (inferred, reshape), -9..-2 (copy), <= -1000 (operand). `dv` receives the scalars */
static V reshape_step(T *c, const sk_step *s, V x)
{
	int nd = (int)s->niv;
	int64_t d[ND];
	const char *dv[ND], *infer_at = NULL;
	int inf = -1;
	bool dyn = false;

	for (int a = 0; a < nd; a++) {
		int64_t e = s->iv[a];

		d[a] = s->dims[a] >= 0 ? s->dims[a] : -1;
		if (e >= 0) dv[a] = ic(c, e);
		else if (e == -1) { dv[a] = NULL; inf = a; }
		else if (e >= -9) dv[a] = dimv(c, &x, (int)(-e - 2));
		else if (e <= -SK_DYN) dv[a] = scalarv(c, getp(c, s->operands[-e - SK_DYN]));
		else { fail(c, "bad reshape attribute"); return x; }
		if (d[a] < 0) dyn = true;
	}
	if (inf >= 0 && d[inf] < 0) {
		const char *tot = ic(c, 1), *oth = ic(c, 1);

		for (int a = 0; a < x.nd; a++) tot = ar2(c, "muli", tot, dimv(c, &x, a));
		for (int a = 0; a < nd; a++) if (a != inf) oth = ar2(c, "muli", oth, dv[a]);
		dv[inf] = ar2(c, "divsi", tot, oth);
		infer_at = dv[inf];
	} else if (inf >= 0) dv[inf] = ic(c, d[inf]);
	(void)infer_at;
	if (c->o->checks && dyn) {   /* the element count must be preserved */
		const char *tot = ic(c, 1), *prod = ic(c, 1);

		for (int a = 0; a < x.nd; a++) tot = ar2(c, "muli", tot, dimv(c, &x, a));
		for (int a = 0; a < nd; a++) prod = ar2(c, "muli", prod, dv[a]);
		add_chk_i1(c, (arcmp(c, "eq", tot, prod)), "reshape(): the number of elements does not match the target shape");
	}
	return reshape_to(c, x, nd, d, dv);
}

static V broadcast_step(T *c, const sk_step *s, V x)
{
	int nd = (int)s->niv;
	V one[1] = { x };
	int64_t d[ND];
	const char *dv[ND];
	bool dyn = false;

	for (int a = 0; a < nd; a++) {
		int64_t e = s->iv[a];

		d[a] = s->dims[a] >= 0 ? s->dims[a] : -1;
		if (e >= 0) dv[a] = ic(c, e);
		else dv[a] = scalarv(c, getp(c, s->operands[-e - SK_DYN]));
		if (d[a] < 0) dyn = true;
	}
	if (!dyn) {
		if (!align(c, one, 1, nd, d, true)) return x;
		return one[0];
	}
	/* dimensions known only at run time */
	if (!align_ex(c, one, 1, nd, d, dv)) return x;
	return one[0];
}

static V unary_step(T *c, const sk_step *s, V x)
{
	int out = s->dtype;

	if (s->op == SKOP_NEG) {
		x = convert(c, x, out);
		if (is_uint(out)) return bin(c, "subtract", fillv(c, &x, 0, 0), x);
		return un(c, "negate", x);
	}
	{
		int wdt = is_low(out) ? SK_FLOAT32 : out;
		V r, xx = convert(c, x, wdt);

		if (wdt == SK_FLOAT64 && s->op != SKOP_SQRT && s->op != SKOP_RECIPROCAL) c->libm64 = true;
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
}

static bool host_binary(T *c, const sk_step *s, int slot)
{
	const char *op = NULL, *a, *b, *r;
	V *va, *vb, t;

	if (s->ndim != 0 || s->dtype != SK_INT64 || s->noperands != 2) return false;
	switch (s->op) {
	case SKOP_ADD: op = "addi"; break; case SKOP_SUB: op = "subi"; break; case SKOP_MUL: op = "muli"; break;
	case SKOP_MAXIMUM: op = "maxsi"; break;
	default: return false;
	}
	va = getp(c, s->operands[0]); vb = getp(c, s->operands[1]);
	if (!va->hv[0] && !vb->hv[0]) return false;
	if (va->nd != 0 || vb->nd != 0 || !is_int(va->dt) || !is_int(vb->dt)) return false;
	a = scalarv(c, va); b = scalarv(c, vb);
	r = ar2(c, op, a, b);
	t = tensor_from_scalar(c, r, SK_INT64);
	snprintf(t.hv, sizeof t.hv, "%s", r);
	c->val[slot] = t;
	return true;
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

static void step_op(T *c, int slot);
static int64_t sattr(const sk_step *s, const char *n, int64_t def)
{
	for (uint32_t a = 0; a < s->nattrs; a++) if (!strcmp(s->attrs[a].name, n)) return s->attrs[a].kind == SK_ATTR_BOOL ? s->attrs[a].u.b : s->attrs[a].u.i;
	return def;
}

/* a scan: one stablehlo.while over (the counter, the carries, the stacked operands, the loop-invariant values, the stacked results); its body is the
 * step's program translated into the loop's region (its own names, constants and caches; no arguments of its own) */
static void scan_step(T *c, const sk_step *s, int slot)
{
	const sk_program *bp = s->body;
	int64_t n = sattr(s, "length", 0);
	bool rev = sattr(s, "reverse", 0) != 0;
	uint32_t nc = (uint32_t)sattr(s, "ncarry", 0), nx = (uint32_t)sattr(s, "nxs", 0), nf = s->noperands - nc - nx, ny, ns;
	unsigned u = c->uniq++;
	V *st, r;
	smart_str ty = {0};

	if (!bp) { fail(c, "scan: no body"); return; }
	ny = bp->noutputs - nc;
	ns = 1 + nc + nx + nf + ny;
	st = emalloc(ns * sizeof(V));
	/* the initial state */
	{
		V i0 = konst(c, SK_INT64, 0, 0);
		st[0] = i0;
	}
	for (uint32_t k = 0; k < nc + nx + nf; k++) st[1 + k] = getv(c, s->operands[k]);
	for (uint32_t k = 0; k < ny; k++) {
		const sk_step *y = &bp->steps[bp->outputs[nc + k]];
		int64_t d[ND + 1];
		d[0] = n;
		for (int a = 0; a < y->ndim; a++) d[a + 1] = y->dims[a];
		V z = nv(c, y->dtype, y->ndim + 1, d);
		st[1 + nc + nx + nf + k] = fillv(c, &z, 0, 0.0);
	}
	if (c->failed) { efree(st); return; }
	for (uint32_t k = 0; k < ns; k++) { if (k) smart_str_appends(&ty, ", "); smart_str_appends(&ty, TY(&st[k])); }
	smart_str_0(&ty);
	{
		smart_str h = {0};
		smart_str_append_printf(&h, "    %%w%u:%u = stablehlo.while(", u, ns);
		for (uint32_t k = 0; k < ns; k++) smart_str_append_printf(&h, "%s%%w%u_%u = %s", k ? ", " : "", u, k, st[k].n);
		smart_str_append_printf(&h, ") : %s\n     cond {\n", ZSTR_VAL(ty.s));
		smart_str_append_printf(&h, "      %%w%u_n = stablehlo.constant dense<%" PRId64 "> : tensor<i64>\n", u, n);
		smart_str_append_printf(&h, "      %%w%u_lt = stablehlo.compare LT, %%w%u_0, %%w%u_n, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>\n", u, u, u);
		smart_str_append_printf(&h, "      stablehlo.return %%w%u_lt : tensor<i1>\n    } do {\n", u);
		smart_str_0(&h);
		smart_str_appendl(&c->b, ZSTR_VAL(h.s), ZSTR_LEN(h.s));
		smart_str_free(&h);
	}
	/* the body, translated with a context of its own */
	{
		T b;
		G gb, *outer = cur_g;
		hlo_opts o2 = *c->o;
		V idx, zero, one, *res;

		memset(&b, 0, sizeof b);
		memset(&gb, 0, sizeof gb);
		o2.checks = false; o2.alias_output = NULL; o2.consume = NULL; o2.out_storage = NULL; o2.nmesh = 0;
		b.p = bp; b.o = &o2; b.err = c->err; b.errlen = c->errlen; b.uniq = c->uniq; b.nsym = c->nsym; b.libm64 = c->libm64;
		b.val = ecalloc(bp->nsteps ? bp->nsteps : 1, sizeof(V));
		b.mut = ecalloc(bp->nsteps ? bp->nsteps : 1, 1);
		gb.c = &b;
		gb.defined = ecalloc(bp->nsteps ? bp->nsteps : 1, 1);
		for (uint32_t i = 0; i < bp->nsteps; i++) if (bp->steps[i].kind == SK_STEP_OP && bp->steps[i].op != SKOP_CONSTANT) gb.defined[i] = true;
		cur_g = &gb;
		{   /* the loop's values: the counter, the row index */
			V i = st[0];
			snprintf(i.n, sizeof i.n, "%%w%u_0", u);
			zero = konst(&b, SK_INT64, 0, 0);
			one = konst(&b, SK_INT64, 1, 0);
			if (rev) {
				V last = konst(&b, SK_INT64, n - 1, 0);
				idx = nv(&b, SK_INT64, 0, NULL);
				E(&b, "    %s = stablehlo.subtract %s, %s : tensor<i64>\n", idx.n, last.n, i.n);
			} else idx = i;
			for (uint32_t i2 = 0; i2 < bp->nsteps && !b.failed; i2++) {
				const sk_step *q = &bp->steps[i2];
				if (q->kind == SK_STEP_OP && q->op == SKOP_CONSTANT) {   /* a fixed value of the body */
					const sk_scalar *sv = bp->scalar_values ? &bp->scalar_values[q->index] : NULL;
					if (q->dtype < 0 || !sv) { fail(&b, "scan: a constant of the body without a dtype or a value"); break; }
					b.val[i2] = konst(&b, q->dtype, sv->i, sv->d);
					continue;
				}
				if (q->kind == SK_STEP_PARAM) {   /* a tensor a decomposition made: a constant of the body */
					const DLManagedTensorVersioned *m = bp->params ? bp->params[q->index] : NULL;
					size_t es = hlo_dt_size(q->dtype), nb = es;
					for (int a = 0; a < q->ndim; a++) nb *= (size_t)q->dims[a];
					if (!m || m->dl_tensor.device.device_type != kDLCPU || nb > (1u << 20) || (q->dtype == SK_UINT4 || q->dtype == SK_INT4)) { fail(&b, "scan: a tensor in the body that is not a small host constant"); break; }
					const DLTensor *t = &m->dl_tensor;
					bool contig = true;
					int64_t acc = 1;
					for (int a = t->ndim - 1; a >= 0; a--) { if (t->strides && t->shape[a] > 1 && t->strides[a] != acc) contig = false; acc *= t->shape[a]; }
					if (!contig) { fail(&b, "scan: a strided tensor in the body"); break; }
					const uint8_t *src = (const uint8_t *)t->data + t->byte_offset;
					char *hex = emalloc(nb * 2 + 1);
					for (size_t k = 0; k < nb; k++) snprintf(hex + 2 * k, 3, "%02X", src[k]);
					V v = nv(&b, q->dtype, q->ndim, q->dims);
					E(&b, "    %s = stablehlo.constant dense<\"0x%s\"> : %s\n", v.n, hex, TY(&v));
					efree(hex);
					b.val[i2] = v;
					continue;
				}
				if (q->kind != SK_STEP_INPUT) continue;
				uint32_t k = (uint32_t)q->index;
				V v = st[1 + k];
				snprintf(v.n, sizeof v.n, "%%w%u_%u", u, 1 + k);
				if (k >= nc && k < nc + nx) {   /* row idx of a stacked operand */
					V xs = v, sl;
					int64_t d1[ND + 1], d0[ND];
					d1[0] = 1;
					for (int a = 1; a < xs.nd; a++) d1[a] = xs.d[a];
					sl = nv(&b, xs.dt, xs.nd, d1);
					smart_str ix = {0}, it = {0}, sz = {0};
					for (int a = 0; a < xs.nd; a++) {
						smart_str_append_printf(&ix, ", %s", a ? zero.n : idx.n);
						smart_str_appends(&it, ", tensor<i64>");
						smart_str_append_printf(&sz, "%s%" PRId64, a ? ", " : "", d1[a]);
					}
					smart_str_0(&ix); smart_str_0(&it); smart_str_0(&sz);
					E(&b, "    %s = stablehlo.dynamic_slice %s%s, sizes = [%s] : (%s%s) -> %s\n", sl.n, xs.n, ZSTR_VAL(ix.s), ZSTR_VAL(sz.s), TY(&xs), ZSTR_VAL(it.s), TY(&sl));
					smart_str_free(&ix); smart_str_free(&it); smart_str_free(&sz);
					for (int a = 1; a < xs.nd; a++) d0[a - 1] = xs.d[a];
					v = reshape_to(&b, sl, xs.nd - 1, d0, NULL);
				}
				b.val[i2] = v;
			}
		}
		for (uint32_t i2 = 0; i2 < bp->nsteps && !b.failed; i2++) if (gb.defined[i2]) step_op(&b, (int)i2);
		if (gb.narg && !b.failed) fail(&b, "scan: the body reads a value it was not given");
		res = emalloc(ns * sizeof(V));
		if (!b.failed) {
			V i2 = nv(&b, SK_INT64, 0, NULL);
			E(&b, "    %s = stablehlo.add %%w%u_0, %s : tensor<i64>\n", i2.n, u, one.n);
			res[0] = i2;
			for (uint32_t k = 0; k < nc; k++) res[1 + k] = getv(&b, bp->outputs[k]);
			for (uint32_t k = 0; k < nx + nf; k++) { res[1 + nc + k] = st[1 + nc + k]; snprintf(res[1 + nc + k].n, sizeof res[0].n, "%%w%u_%u", u, 1 + nc + k); }
			for (uint32_t k = 0; k < ny && !b.failed; k++) {
				V y = getv(&b, bp->outputs[nc + k]), acc = st[1 + nc + nx + nf + k], up, nw;
				int64_t d1[ND + 1];
				snprintf(acc.n, sizeof acc.n, "%%w%u_%u", u, 1 + nc + nx + nf + k);
				d1[0] = 1;
				for (int a = 0; a < y.nd; a++) d1[a + 1] = y.d[a];
				up = reshape_to(&b, y, y.nd + 1, d1, NULL);
				nw = nvlike(&b, &acc, acc.dt);
				smart_str ix = {0}, it = {0};
				for (int a = 0; a < acc.nd; a++) { smart_str_append_printf(&ix, ", %s", a ? zero.n : idx.n); smart_str_appends(&it, ", tensor<i64>"); }
				smart_str_0(&ix); smart_str_0(&it);
				E(&b, "    %s = stablehlo.dynamic_update_slice %s, %s%s : (%s, %s%s) -> %s\n", nw.n, acc.n, up.n, ZSTR_VAL(ix.s), TY(&acc), TY(&up), ZSTR_VAL(it.s), TY(&nw));
				smart_str_free(&ix); smart_str_free(&it);
				res[1 + nc + nx + nf + k] = nw;
			}
			E(&b, "    stablehlo.return ");
			for (uint32_t k = 0; k < ns; k++) E(&b, "%s%s", k ? ", " : "", res[k].n);
			E(&b, " : %s\n", ZSTR_VAL(ty.s));
		}
		cur_g = outer;
		c->uniq = b.uniq; c->nsym = b.nsym; c->libm64 = c->libm64 || b.libm64;
		if (b.failed) { c->failed = true; }
		else if (b.b.s) smart_str_appendl(&c->b, ZSTR_VAL(b.b.s), ZSTR_LEN(b.b.s));
		smart_str_free(&b.b);
		for (uint32_t i2 = 0; i2 < b.narena; i2++) efree(b.arena[i2]);
		if (b.arena) efree(b.arena);
		if (b.chk) efree(b.chk);
		if (b.chk_msg) efree(b.chk_msg);
		if (gb.arg_slot) efree(gb.arg_slot);
		if (gb.arg_ty) efree(gb.arg_ty);
		efree(b.val); efree(b.mut); efree(gb.defined); efree(res);
	}
	smart_str_appends(&c->b, "    }\n");
	memset(&r, 0, sizeof r);
	r.dt = -1;
	snprintf(r.n, sizeof r.n, "%%w%u", u);
	c->val[slot] = r;
	smart_str_free(&ty);
	efree(st);
}

/* the steps of a control flow body bp that the wanted outputs need (want: NULL all), translated into c's text as the inside of a region: INPUT
 * step k takes in[k] (values of the enclosing scope, or the region's arguments); out[k]: output k's value. The body's constants and small
 * tensors become constants of the region. */
static void region(T *c, const sk_program *bp, const V *in, uint32_t nin, const bool *want, V *out)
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
	o2.checks = false; o2.alias_output = NULL; o2.consume = NULL; o2.out_storage = NULL; o2.nmesh = 0;
	b.p = bp; b.o = &o2; b.err = c->err; b.errlen = c->errlen; b.uniq = c->uniq; b.nsym = c->nsym; b.libm64 = c->libm64;
	b.val = ecalloc(ns, sizeof(V));
	b.mut = ecalloc(ns, 1);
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
	c->uniq = b.uniq; c->nsym = b.nsym; c->libm64 = c->libm64 || b.libm64;
	if (b.failed) c->failed = true;
	else if (b.b.s) smart_str_appendl(&c->b, ZSTR_VAL(b.b.s), ZSTR_LEN(b.b.s));
	smart_str_free(&b.b);
	for (uint32_t i = 0; i < b.narena; i++) efree(b.arena[i]);
	if (b.arena) efree(b.arena);
	if (b.chk) efree(b.chk);
	if (b.chk_msg) efree(b.chk_msg);
	if (gb.arg_slot) efree(gb.arg_slot);
	if (gb.arg_ty) efree(gb.arg_ty);
	efree(b.val); efree(b.mut); efree(gb.defined); efree(need); efree(st);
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

/* a while_loop: one stablehlo.while over (the live carries, the loop-invariant values); its cond region computes the body's predicate (and the
 * counter's bound), its body region the next carries */
static void while_step(T *c, const sk_step *s, int slot)
{
	const sk_program *bp = s->body;
	uint32_t n0 = (uint32_t)sattr(s, "ncarry", 0), nf = s->noperands - n0, nl, ns;
	int64_t mt = sattr(s, "max_trips", -1);
	int32_t ctr = (int32_t)sattr(s, "counter", -1);
	unsigned u = c->uniq++;
	bool *live, *want;
	V *st, *in, *out, r;
	uint32_t *pos;
	smart_str ty = {0};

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
	for (uint32_t k = 0; k < ns; k++) { if (k) smart_str_appends(&ty, ", "); smart_str_appends(&ty, TY(&st[k])); }
	smart_str_0(&ty);
	for (uint32_t k = 0; k < n0 + nf; k++) {
		char nm[24];
		if (k < n0 && !live[k]) continue;
		snprintf(nm, sizeof nm, "%%w%u_%u", u, pos[k]);
		in[k] = plain(st[pos[k]], nm);
	}
	E(c, "    %%w%u:%u = stablehlo.while(", u, ns);
	for (uint32_t k = 0; k < ns; k++) E(c, "%s%%w%u_%u = %s", k ? ", " : "", u, k, st[k].n);
	E(c, ") : %s\n     cond {\n", ZSTR_VAL(ty.s));
	want[0] = true;
	region(c, bp, in, n0 + nf, want, out);
	if (c->failed) goto done;
	{
		V p = out[0];
		if (ctr >= 0) {   /* and the counter below max_trips */
			V m = konst(c, SK_INT64, mt, 0), lt = nv(c, SK_BOOL, 0, NULL), both = nv(c, SK_BOOL, 0, NULL);
			E(c, "    %s = stablehlo.compare LT, %s, %s, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>\n", lt.n, in[ctr].n, m.n);
			E(c, "    %s = stablehlo.and %s, %s : tensor<i1>\n", both.n, p.n, lt.n);
			p = both;
		}
		E(c, "      stablehlo.return %s : tensor<i1>\n    } do {\n", p.n);
	}
	want[0] = false;
	for (uint32_t j = 0; j < n0; j++) want[1 + j] = live[j];
	region(c, bp, in, n0 + nf, want, out);
	if (c->failed) goto done;
	E(c, "    stablehlo.return ");
	{
		uint32_t q = 0;
		for (uint32_t j = 0; j < n0; j++) if (live[j]) E(c, "%s%s", q++ ? ", " : "", out[1 + j].n);
		for (uint32_t k = 0; k < nf; k++) E(c, "%s%s", q++ ? ", " : "", in[n0 + k].n);
	}
	E(c, " : %s\n    }\n", ZSTR_VAL(ty.s));
	memset(&r, 0, sizeof r);
	r.dt = -1;
	snprintf(r.n, sizeof r.n, "%%w%u", u);
	c->val[slot] = r;
done:
	smart_str_free(&ty);
	efree(live); efree(pos); efree(st); efree(in); efree(out); efree(want);
}

/* a cond: one stablehlo.if; its regions are the branches (they read the operands from the enclosing scope) */
static void cond_step(T *c, const sk_step *s, int slot)
{
	const sk_program *bp = s->body;
	uint32_t no = (uint32_t)sattr(s, "nout", 0), nin = s->noperands - 1;
	unsigned u = c->uniq++;
	V pr, *in, *out, r;
	bool *want;
	smart_str ty = {0};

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
	smart_str_0(&ty);
	if (c->failed) goto done;
	E(c, "    %%c%u:%u = \"stablehlo.if\"(%s) ({\n", u, no, pr.n);
	for (int br = 0; br < 2 && !c->failed; br++) {
		for (uint32_t k = 0; k < 2 * no; k++) want[k] = (k < no) == (br == 0);
		region(c, bp, in, nin, want, out);
		if (c->failed) break;
		E(c, "    \"stablehlo.return\"(");
		for (uint32_t k = 0; k < no; k++) E(c, "%s%s", k ? ", " : "", out[br * no + k].n);
		E(c, ") : (%s) -> ()\n    }%s", ZSTR_VAL(ty.s), br == 0 ? ", {\n" : ") : (tensor<i1>) -> (");
	}
	if (c->failed) goto done;
	E(c, "%s)\n", ZSTR_VAL(ty.s));
	memset(&r, 0, sizeof r);
	r.dt = -1;
	snprintf(r.n, sizeof r.n, "%%c%u", u);
	c->val[slot] = r;
done:
	smart_str_free(&ty);
	efree(in); efree(out); efree(want);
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
	case SKOP_RESHAPE: r = reshape_step(c, s, OPV(0)); break;
	case SKOP_PERMUTE_DIMS: {
		V x = OPV(0);
		char p[64] = "";
		size_t o = 0;

		r = nv(c, x.dt, s->ndim, s->dims);
		for (uint32_t i = 0; i < s->niv; i++) { o += snprintf(p + o, sizeof p - o, "%s%" PRId64, i ? ", " : "", s->iv[i]); r.sy[i] = x.sy[s->iv[i]]; }
		E(c, "    %s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s\n", r.n, x.n, p, TY(&x), TY(&r));
		break;
	}
	case SKOP_BROADCAST_TO: r = broadcast_step(c, s, OPV(0)); break;
	case SKOP_SLICE: r = slice_step(c, s, OPV(0)); break;
	case SKOP_PAD: {
		V x = OPV(0), pv = konst(c, x.dt, s->iv[s->niv - 1], s->fv);
		int n = (int)(s->niv - 1) / 2;
		char lo[96] = "", hi[96] = "", in[96] = "";
		size_t a = 0, b = 0, d = 0;

		r = nv(c, x.dt, s->ndim, s->dims);
		for (int i = 0; i < n; i++) if (s->iv[2 * i] == 0 && s->iv[2 * i + 1] == 0) r.sy[i] = x.sy[i];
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
	case SKOP_UPDATE_SLICE: mark_mut(c, s->operands[0]); r = update_slice_step(c, s, OPV(0), OPV(1)); break;
	case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_RECIPROCAL:
	case SKOP_COS: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID:
		r = unary_step(c, s, OPV(0)); break;
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_MAXIMUM:
		if (host_binary(c, s, slot)) return;
		/* fall through */
	case SKOP_DIV: case SKOP_POW: case SKOP_LESS: case SKOP_EQUAL: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER:
	case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: case SKOP_BITWISE_LEFT_SHIFT: case SKOP_BITWISE_RIGHT_SHIFT: {
		V a = OPV(0), b = OPV(1);

		if ((s->op == SKOP_LESS || s->op == SKOP_EQUAL) && c->o->reduce_barrier) {
			/* a comparison with a reduction's result (x == max(x): argmax, a mask of the maximum): IREE's CUDA code fuses that with a following
			 * reduction into one dispatch and computes it wrongly or not at all (round 8): the reduced value as a value of its own */
			V *ops[2] = { &a, &b };

			for (int j = 0; j < 2; j++) if (from_reduce(c, s->operands[j])) {
				V bv = nvlike(c, ops[j], ops[j]->dt);

				memcpy(bv.hv, ops[j]->hv, sizeof bv.hv);
				E(c, "    %s = stablehlo.optimization_barrier %s : %s\n", bv.n, ops[j]->n, TY(ops[j]));
				*ops[j] = bv;
			}
		}

		if (s->op == SKOP_POW && is_sint(s->dtype) && c->o->checks) {   /* a negative integer exponent is an error */
			V e = convert(c, b, s->dtype), z = fillv(c, &e, 0, 0);

			chk_tensor(c, cmp(c, "GE", e, z), "pow(): integers to negative integer powers are not allowed");
		}
		r = binary_step(c, s, a, b);
		break;
	}
	case SKOP_WHERE: {
		int wdt = is_low(s->dtype) ? SK_FLOAT32 : s->dtype;
		V cnd = OPV(0), a = convert(c, OPV(1), wdt), b = convert(c, OPV(2), wdt), ops[3];

		ops[0] = cnd; ops[1] = a; ops[2] = b;
		if (!align(c, ops, 3, s->ndim, s->dims, false)) return;
		r = round_wide(c, sel(c, ops[0], ops[1], ops[2]), s->dtype);
		break;
	}
	case SKOP_CAST: r = convert(c, OPV(0), s->dtype); if (r.n == OPV(0).n || !strcmp(r.n, OPV(0).n)) { /* same dtype: still a new value */ } break;
	case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: r = reduce_step(c, s, OPV(0)); break;
	case SKOP_MATMUL: r = matmul_step(c, s, OPV(0), OPV(1)); break;
	case SKOP_TAKE: r = take_step(c, s, OPV(0), OPV(1)); break;
	case SKOP_SCATTER_ADD: mark_mut(c, s->operands[0]); r = scatter_step(c, s, OPV(0), OPV(1), OPV(2)); break;
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: mark_mut(c, s->operands[0]); r = topk_step(c, s, slot, OPV(0)); break;   /* a sort runs in place on its operand */
	case SKOP_FULL: r = full_step(c, s); break;
	case SKOP_ARANGE: r = arange_step(c, s); break;
	case SKOP_CONTIGUOUS: r = OPV(0); break;
	case SKOP_SHAPE_OF: {
		V x = OPV(0);
		const char *dv[ND];
		int64_t n = x.nd;

		for (int a = 0; a < x.nd; a++) dv[a] = dimv(c, &x, a);
		r = nv(c, SK_INT64, 1, &n);
		E(c, "    %s = tensor.from_elements", r.n);
		for (int a = 0; a < x.nd; a++) E(c, "%s %s", a ? "," : "", dv[a]);
		E(c, " : %s\n", TY(&r));
		break;
	}
	case SKOP_DIM: {
		V x = OPV(0);

		if (s->iv[0] >= 0 && s->iv[0] < x.nd && x.d[s->iv[0]] >= 0) { r = konst(c, SK_INT64, x.d[s->iv[0]], 0); break; }   /* a known size: a constant (XLA has no arith) */
		const char *d = dimv(c, &x, (int)s->iv[0]);
		r = tensor_from_scalar(c, d, SK_INT64);
		snprintf(r.hv, sizeof r.hv, "%s", d);
		break;
	}
	case SKOP_CONCAT: {
		V ops[64], x;
		char list[2048] = "", tys[4096] = "";
		size_t a = 0, b = 0;

		if (s->noperands > 64) { fail(c, "concat of more than 64 tensors"); return; }
		r = nv(c, s->dtype, s->ndim, s->dims);
		for (uint32_t j = 0; j < s->noperands; j++) {
			ops[j] = convert(c, OPV(j), s->dtype);
			a += snprintf(list + a, sizeof list - a, "%s%s", j ? ", " : "", ops[j].n);
			b += snprintf(tys + b, sizeof tys - b, "%s%s", j ? ", " : "", TY(&ops[j]));
		}
		x = ops[0];
		for (int a = 0; a < r.nd; a++) if (a != s->iv[0]) r.sy[a] = x.sy[a];
		E(c, "    %s = stablehlo.concatenate %s, dim = %" PRId64 " : (%s) -> %s\n", r.n, list, s->iv[0], tys, TY(&r));
		break;
	}
	default: fail(c, "operation %d is not translated", s->op); return;
	}
	if (c->failed) return;
	/* the declared type of the step wins where this translation knows less (a dimension the builder resolved): tensor.cast */
	if (r.nd == s->ndim && s->ndim > 0 && r.dt == s->dtype) {
		int64_t d[ND] = {0};

		for (int i = 0; i < s->ndim; i++) d[i] = s->dims[i] >= 0 ? s->dims[i] : -1;
		r = castto(c, r, d);
	}
	c->val[slot] = r;
}

/* ---- support ---- */

bool hlo_step_supported(const sk_program *p, uint32_t i, char *why, size_t whylen)
{
	const sk_step *s = &p->steps[i];

#define NO(...) do { snprintf(why, whylen, __VA_ARGS__); return false; } while (0)
	if (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT) {
		if (s->dtype < 0) NO("a value whose dtype is not known yet");
		if (!hlo_element_type(s->dtype)) NO("dtype %s has no StableHLO type here", hlo_dt_name(s->dtype));
		if (s->ndim < 0) NO("a value of unknown rank");
		for (int a = 0; a < s->ndim; a++) if (s->dims[a] == 0) NO("a tensor with a zero-length dimension (the reference backend defines those)");
		return true;
	}
	if (s->op == SKOP_EXTERNAL || s->op == SKOP_RESULT) NO("'%s' is an opaque external node: only the backend that names it can run it", s->name ? s->name : "external");
	if (s->dtype >= 0 && !hlo_element_type(s->dtype)) NO("an operation of dtype %s has no StableHLO type here", hlo_dt_name(s->dtype));
	if (s->dtype < 0 || s->ndim < 0) NO("an operation whose dtype or rank is not known at build time");
	for (int a = 0; a < s->ndim; a++) if (s->dims[a] == 0) NO("a tensor with a zero-length dimension (the reference backend defines those)");
	if (is_uint(s->dtype)) for (int a = 0; a < s->ndim; a++) if (s->dims[a] < 0) NO("an unsigned tensor with a dimension of unknown size (IREE cannot legalize the dimension queries of unsigned types)");
	for (uint32_t j = 0; j < s->noperands; j++) {
		const sk_step *o = &p->steps[s->operands[j]];

		if (o->op == SKOP_EXTERNAL) continue;
		if (o->dtype >= 0 && is_uint(o->dtype)) for (int a = 0; a < o->ndim; a++) if (o->dims[a] < 0) NO("an unsigned tensor with a dimension of unknown size (IREE cannot legalize the dimension queries of unsigned types)");
		if (o->dtype < 0 || !hlo_element_type(o->dtype)) NO("an operand of dtype %s", o->dtype < 0 ? "unknown (a weak scalar)" : hlo_dt_name(o->dtype));
		if (o->ndim < 0) NO("an operand of unknown rank");
	}
	if (s->op == SKOP_SLICE) for (uint32_t k = 0; k < s->niv / 4; k++) if (s->iv[4 * k + 2] < -1) NO("a slice with a negative step other than -1 (IREE miscompiles a strided slice that is reversed)");
	if (s->op == SKOP_FLIP) {
		const sk_step *o = &p->steps[s->operands[0]];

		if (o->kind == SK_STEP_OP && o->op == SKOP_SLICE) for (uint32_t k = 0; k < o->niv / 4; k++) if (o->iv[4 * k + 2] > 1) NO("a flip of a strided slice (IREE miscompiles it)");
	}
	switch (s->op) {
	case SKOP_MATMUL: {
		const sk_step *a = &p->steps[s->operands[0]], *b = &p->steps[s->operands[1]];

		if (is_uint(a->dtype) && a->dtype != s->dtype) NO("a matmul of an unsigned operand converted to another dtype (IREE sign extends it wrongly when it fuses the conversion into the contraction)");
		if (is_uint(b->dtype) && b->dtype != s->dtype) NO("a matmul of an unsigned operand converted to another dtype (IREE sign extends it wrongly when it fuses the conversion into the contraction)");
		if (!is_float(s->dtype) && (a->dtype != s->dtype || b->dtype != s->dtype)) NO("an integer matmul of operands of other dtypes than the result (IREE sign extends them wrongly after the conversion)");

		if (b->ndim > 2 && a->ndim > 2) {
			int nb = (a->ndim > b->ndim ? a->ndim : b->ndim) - 2;

			for (int k = 0; k < nb; k++) {
				int ia = k - (nb - (a->ndim - 2)), ib = k - (nb - (b->ndim - 2));
				int64_t da = ia >= 0 ? a->dims[ia] : 1, db = ib >= 0 ? b->dims[ib] : 1;

				if ((da < 0) != (db < 0) && da != 1 && db != 1) NO("matmul with batch dimensions of which only one is known");
				if (da < 0 && db < 0 && ia != ib) NO("matmul with batch dimensions of unknown size and different ranks");
			}
		}
		break;
	}
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES:
		if (is_uint(p->steps[s->operands[0]].dtype)) NO("topk of unsigned integers (kept to the reference backend)");
		break;
	case SKOP_ARANGE:
		if (s->iv[3] && s->iv[5]) NO("arange of floating point values with run-time bounds");
		break;
	case SKOP_BITWISE_LEFT_SHIFT: case SKOP_BITWISE_RIGHT_SHIFT:
		break;
	case SKOP_POW:
		if (is_int(s->dtype)) NO("integer pow (IREE's does not wrap like the reference backend)");
		break;
	}
	return true;
#undef NO
}

/* The conjunction of n 0-d Bool tensors, in a tree of chunks of 8: each chunk is a concatenation and a reduction, one dispatch of at most 9 buffers (CUDA allows 16 buffers per
 * dispatch, and a chain of elementwise `and` of hundreds of checks would be fused into one) */
#define AND_FAN 8
static V and_many(T *c, V *f, uint32_t n)
{
	while (n > 1) {
		uint32_t m = 0;

		for (uint32_t i = 0; i < n; i += AND_FAN) {
			uint32_t k = n - i < AND_FAN ? n - i : AND_FAN;

			if (k == 1) { f[m++] = f[i]; continue; }
			{
				smart_str list = {0}, tys = {0};
				int64_t cnt = k;
				V vec;

				for (uint32_t j = 0; j < k; j++) {
					V one = nv(c, SK_INT32, 1, (int64_t[]){ 1 });
					V w = convert(c, f[i + j], SK_INT32);

					E(c, "    %s = stablehlo.reshape %s : (tensor<i32>) -> tensor<1xi32>\n", one.n, w.n);
					if (j) { smart_str_appends(&list, ", "); smart_str_appends(&tys, ", "); }
					smart_str_appends(&list, one.n);
					smart_str_appends(&tys, "tensor<1xi32>");
				}
				smart_str_0(&list); smart_str_0(&tys);
				vec = nv(c, SK_INT32, 1, &cnt);
				E(c, "    %s = stablehlo.concatenate %s, dim = 0 : (%s) -> %s\n", vec.n, ZSTR_VAL(list.s), ZSTR_VAL(tys.s), TY(&vec));
				smart_str_free(&list); smart_str_free(&tys);
				{   /* the flags as a value of their own before they are reduced: fused with what computes them, the reduction was miscompiled (round 8) */
					V b = nvlike(c, &vec, SK_INT32);

					E(c, "    %s = stablehlo.optimization_barrier %s : %s\n", b.n, vec.n, TY(&vec));
					vec = b;
				}
				f[m++] = all_true(c, vec);
			}
		}
		n = m;
	}
	return f[0];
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
	c.val = ecalloc(p->nsteps, sizeof(V));
	c.mut = ecalloc(p->nsteps ? p->nsteps : 1, 1);
	g.defined = ecalloc(p->nsteps, 1);
	cur_g = &g;
	for (uint32_t i = 0; i < n; i++) {
		const sk_step *s = &p->steps[steps[i]];

		if (s->kind == SK_STEP_OP && s->op != SKOP_CONSTANT) g.defined[steps[i]] = true;
	}
	for (uint32_t i = 0; i < n && !c.failed; i++) {
		if (!g.defined[steps[i]]) continue;
		step_op(&c, steps[i]);
	}
	ok = !c.failed;
	if (ok) flush_chk_i1(&c);
	if (ok) {
		V *ret = emalloc((nout + 2) * sizeof(V));   /* (a training step: every parameter and its moments are results) */
		uint32_t nr = 0;
		V chk = {0};

		for (uint32_t k = 0; k < nout; k++) {
			V *v = getp(&c, out_slots[k]);

			if (!v->n[0] || c.failed) { ok = false; break; }
			ret[nr++] = *v;
		}
		if (ok && c.nchk) {
			/* the checks: 0-d Bool tensors; those with the same message are and-ed, and the vector of them is the last result */
			uint32_t ng = 0;
			V *grp = emalloc(c.nchk * sizeof(V));
			char **gmsg = emalloc(c.nchk * sizeof(char *));
			smart_str list = {0}, tys = {0};
			int64_t cnt;

			{
				V **lists = emalloc(c.nchk * sizeof(V *));
				uint32_t *cnts = ecalloc(c.nchk, sizeof(uint32_t));

				for (uint32_t k = 0; k < c.nchk; k++) {
					uint32_t g;

					/* every check a flag of its own: and-ing the flags of several checks in the module was miscompiled with static shapes (a take
					 * whose indices are in range read as failing once its flag was combined with others, round 8) */
					g = ng;
					if (g == ng) { gmsg[ng] = c.chk_msg[k]; lists[ng] = emalloc(c.nchk * sizeof(V)); cnts[ng] = 0; ng++; }
					lists[g][cnts[g]++] = c.chk[k];
				}
				for (uint32_t g = 0; g < ng; g++) { grp[g] = and_many(&c, lists[g], cnts[g]); efree(lists[g]); }
				efree(lists); efree(cnts);
			}
			for (uint32_t g = 0; g < ng; g++) {   /* as 32-bit integers: narrow stores of tiny tensors race on Vulkan */
				V f32 = convert(&c, grp[g], SK_INT32), one = nv(&c, SK_INT32, 1, (int64_t[]){ 1 });

				E(&c, "    %s = stablehlo.reshape %s : (tensor<i32>) -> tensor<1xi32>\n", one.n, f32.n);
				if (g) { smart_str_appends(&list, ", "); smart_str_appends(&tys, ", "); }
				smart_str_appends(&list, one.n);
				smart_str_appends(&tys, "tensor<1xi32>");
				c.chk_msg[g] = gmsg[g];
			}
			smart_str_0(&list); smart_str_0(&tys);
			cnt = (int64_t)ng;
			c.nchk = ng;
			chk = nv(&c, SK_INT32, 1, &cnt);
			if (ng == 1) snprintf(chk.n, sizeof chk.n, "%s", ZSTR_VAL(list.s));   /* (IREE cannot lower the concatenation of one vector) */
			else E(&c, "    %s = stablehlo.concatenate %s, dim = 0 : (%s) -> %s\n", chk.n, ZSTR_VAL(list.s), ZSTR_VAL(tys.s), TY(&chk));
			ret[nr++] = chk;
			smart_str_free(&list); smart_str_free(&tys);
			efree(grp); efree(gmsg);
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
				char an[24];

				snprintf(an, sizeof an, "%%arg%u", i);
				smart_str_appends(&head, i ? ", " : "");
				smart_str_appends(&head, an);
				smart_str_appends(&head, ": ");
				smart_str_appends(&head, g.arg_ty[i]);
				if (o->consume && o->consume[g.arg_slot[i]]) smart_str_appends(&head, " {iree.abi.consume}");
				else if (o->alias_output && o->alias_output[g.arg_slot[i]]) smart_str_append_printf(&head, " {tf.aliasing_output = %d : i32}", o->alias_output[g.arg_slot[i]] - 1);
				else if (o->nmesh) {
					smart_str_appends(&head, " {sdy.sharding = ");
					sdy_sharding(&head, hlo_arg_axes(p, g.arg_slot[i]), p->steps[g.arg_slot[i]].ndim);
					smart_str_appends(&head, "}");
				}
			}
			for (uint32_t i = 0; i < nout && o->out_storage; i++) if (o->out_storage[i]) {   /* the caller's memory for result i: written there, not into a new buffer */
				char sa[96];

				snprintf(sa, sizeof sa, "%s%%sto%u: !hal.buffer {iree.abi.output = %u : index}", g.narg || i ? ", " : "", i, i);
				smart_str_appends(&head, sa);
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
			m->arg_mutable = g.narg ? ecalloc(g.narg, 1) : NULL;
			for (uint32_t i = 0; i < g.narg; i++) m->arg_mutable[i] = c.mut[g.arg_slot[i]];
			m->out_slot = nout ? emalloc(nout * sizeof(int32_t)) : NULL;
			m->out_dynamic = ecalloc(nout ? nout : 1, 1);
			for (uint32_t k = 0; k < nout; k++) { m->out_slot[k] = out_slots[k]; m->out_dynamic[k] = dynamic(&ret[k]); }
			m->libm64 = c.libm64;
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
	efree(c.val); efree(g.defined); efree(c.mut);
	cur_g = NULL;
	return ok;
}

void hlo_module_free(hlo_module *m)
{
	smart_str_free(&m->text);
	if (m->arg_slot) efree(m->arg_slot);
	if (m->out_slot) efree(m->out_slot);
	if (m->out_dynamic) efree(m->out_dynamic);
	if (m->arg_mutable) efree(m->arg_mutable);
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
