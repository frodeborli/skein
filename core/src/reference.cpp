// SPDX-License-Identifier: MIT OR Apache-2.0
/* The "reference" backend: a naive interpreter on host memory, one primitive at a time, any strides, every dtype.
 *
 * Every value is held in a contiguous C-order "work" array of one of four classes: int64 (Bool and Int*), uint64 (UInt*),
 * double (floats of every width) or a pair of doubles (complex). After every operation the result is rounded to its dtype
 * (decoded after encoding with convert()), so a Float16 or Int8 result has exactly the values a tensor of that dtype can hold.
 * Correctness over speed: it is the oracle for other backends. Ported from ext-buffers-graph (reference.c). */
#include <unistd.h>
#include "graph.h"
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace sk {
namespace {

enum { W_I, W_U, W_F, W_C };
static const int wdt[4] = { SK_INT64, SK_UINT64, SK_FLOAT64, SK_COMPLEX128 };
static const size_t wsz[4] = { 8, 8, 8, 16 };

typedef struct { double re, im; } cx;

typedef struct {
	int dt, cls, ndim, weak;          /* weak: a Python scalar that takes the dtype of its partner (dt is then the default of its kind) */
	int64_t shape[MAX_NDIM];
	int64_t n;
	void *data;
} rv;

static int cls_of(int dt)
{
	switch (kind_of(dt)) {
	case K_UINT: return W_U;
	case K_FLOAT: return W_F;
	case K_COMPLEX: return W_C;
	}
	return W_I;
}

static rv *rv_new(int dt, int ndim, const int64_t *shape)
{
	rv *r = (rv *)calloc(1, sizeof *r);
	int64_t n = 1;

	r->dt = dt;
	r->cls = cls_of(dt);
	r->ndim = ndim;
	for (int i = 0; i < ndim; i++) {
		r->shape[i] = shape[i];
		if (shape[i] && n > INT64_MAX / shape[i] / 16) { free(r); fail(SK_E_OUT_OF_MEMORY, "The result is too large"); return NULL; }
		n *= shape[i];
	}
	r->n = n;
	/* (more than the process may hold of host memory: refused before it is allocated. Linux refuses such a calloc() above the machine's memory;
	 * macOS gives it, lazily, and the run then fills swap: round 56's huge broadcasts on the Mac. Cleanup round 1: the limit is the process's
	 * (its cgroup's, the memory nodes it is bound to; memory.cpp), as the placement plans with, not the machine's) */
	const double phys = (double)host_memory_total();
	double bytes = (double)n * (double)wsz[r->cls];
	if (phys > 0 && bytes > phys) { free(r); fail(SK_E_OUT_OF_MEMORY, "The reference backend cannot hold %" PRId64 " elements (%.3g GB, more than the process may hold, %.3g GB)", n, bytes / 1e9, phys / 1e9); return NULL; }
	r->data = calloc(n ? (size_t)n : 1, wsz[r->cls]);
	if (!r->data) { free(r); fail(SK_E_OUT_OF_MEMORY, "The reference backend cannot allocate %" PRId64 " elements", n); return NULL; }
	return r;
}

static void rv_free(rv *r)
{
	if (r) { free(r->data); free(r); }
}

static void rv_type(const rv *r, Type *t)
{
	*t = Type();
	t->dtype = r->weak ? -1 : r->dt;
	t->weak = r->weak;
	t->ndim = r->ndim;
	for (int i = 0; i < r->ndim; i++) t->dims[i] = r->shape[i];
}

#define CHUNK 256

/* r = x converted to dtype dt (rounded to that format), as a new value; dst_cls is the class of dt */
static rv *rv_convert(const rv *x, int dt)
{
	rv *r = rv_new(dt, x->ndim, x->shape);
	uint8_t tmp[CHUNK * 16];

	if (!r) return NULL;
	for (int64_t off = 0; off < x->n; off += CHUNK) {
		int64_t m = x->n - off < CHUNK ? x->n - off : CHUNK;

		convert(wdt[x->cls], (const uint8_t *)x->data + off * wsz[x->cls], 1, dt, tmp, 1, m);
		convert(dt, tmp, 1, wdt[r->cls], (uint8_t *)r->data + off * wsz[r->cls], 1, m);
	}
	return r;
}

/* x's bytes (in its dtype) read as dtype dt, of the same size (bitcast) */
static rv *rv_bitcast(const rv *x, int dt)
{
	rv *r = rv_new(dt, x->ndim, x->shape);
	uint8_t tmp[CHUNK * 16];

	if (!r) return NULL;
	for (int64_t off = 0; off < x->n; off += CHUNK) {
		int64_t m = x->n - off < CHUNK ? x->n - off : CHUNK;

		convert(wdt[x->cls], (const uint8_t *)x->data + off * wsz[x->cls], 1, x->dt, tmp, 1, m);
		convert(dt, tmp, 1, wdt[r->cls], (uint8_t *)r->data + off * wsz[r->cls], 1, m);
	}
	return r;
}

/* rounds the values to what dtype r->dt can hold (in place) */
static void rv_quantize(rv *r)
{
	uint8_t tmp[CHUNK * 16];

	if (r->dt == wdt[r->cls]) return;
	for (int64_t off = 0; off < r->n; off += CHUNK) {
		int64_t m = r->n - off < CHUNK ? r->n - off : CHUNK;
		uint8_t *p = (uint8_t *)r->data + off * wsz[r->cls];

		convert(wdt[r->cls], p, 1, r->dt, tmp, 1, m);
		convert(r->dt, tmp, 1, wdt[r->cls], p, 1, m);
	}
}

/* x as dtype dt: x itself when it already is (the caller must not free it), else a converted copy that is stored in *own */
static rv *rv_as(rv *x, int dt, rv **own)
{
	*own = NULL;
	if (x->dt == dt && !x->weak) return x;
	if (x->weak == 2 && x->cls == W_I && !int_fits(dt, ((int64_t *)x->data)[0])) {
		fail(SK_E_VALUE, "%" PRId64 " is out of range for %s; cast() the tensor first", ((int64_t *)x->data)[0], dtname(dt));
		return *own = NULL;
	}
	return *own = rv_convert(x, dt);
}

/* ---- tensors <-> values ------------------------------------------------------------------------------ */

static void odo1(int nd, const int64_t *shape, int64_t *idx)
{
	for (int a = nd - 1; a >= 0; a--) {
		if (++idx[a] < shape[a]) return;
		idx[a] = 0;
	}
}

static rv *rv_from_tensor(const DLManagedTensorVersioned *m)
{
	const DLTensor &t = m->dl_tensor;
	Type ti;
	rv *r;
	int64_t idx[MAX_NDIM] = {0}, st[MAX_NDIM];
	const uint8_t *data = (const uint8_t *)t.data + t.byte_offset;

	if (!type_of_tensor(m, &ti)) { fail(SK_E_TYPE, "The reference backend cannot read a tensor of this dtype"); return NULL; }
	if (!device_is_host(t.device)) {   /* (round 97) a device tensor: read from a copy in host memory, made by the backend that owns it */
		DLManagedTensorVersioned *h = nullptr;
		if (sk_transfer(nullptr, m, "cpu", &h) != SK_OK) return NULL;
		r = rv_from_tensor(h);
		if (r) {
			AutoCopies &a = auto_copies();
			a.to_host_for_reference++;
			a.to_host_for_reference_bytes += (uint64_t)r->n * desc(ti.dtype).bits / 8;
		}
		h->deleter(h);
		return r;
	}
	const DTypeDesc &d = desc(ti.dtype);
	{
		int64_t acc = 1;
		for (int i = t.ndim - 1; i >= 0; i--) { st[i] = t.strides ? t.strides[i] : acc; acc *= t.shape[i] ? t.shape[i] : 1; }
	}
	r = rv_new(ti.dtype, ti.ndim, ti.dims);
	if (!r || r->n == 0) return r;
	if (ti.ndim == 0) {
		convert(ti.dtype, data, 1, wdt[r->cls], (uint8_t *)r->data, 1, 1);
		return r;
	}
	for (int64_t row = 0, rows = r->n / ti.dims[ti.ndim - 1]; row < rows; row++) {
		int64_t off = 0;

		for (int a = 0; a < ti.ndim - 1; a++) off += d.block ? (int64_t)bytes_of(ti.dtype, idx[a] * st[a]) : idx[a] * st[a] * (d.size ? (int64_t)d.size : (int64_t)d.bits) / (d.size ? 1 : 8);
		convert(ti.dtype, data + off, st[ti.ndim - 1], wdt[r->cls], (uint8_t *)r->data + row * ti.dims[ti.ndim - 1] * wsz[r->cls], 1, ti.dims[ti.ndim - 1]);
		odo1(ti.ndim - 1, ti.dims, idx);
	}
	return r;
}

struct RefTensor {
	DLManagedTensorVersioned m;
	int64_t shape[MAX_NDIM], strides[MAX_NDIM];
};

static void ref_tensor_deleter(DLManagedTensorVersioned *m)
{
	free(m->dl_tensor.data);
	delete (RefTensor *)m->manager_ctx;
}

static DLManagedTensorVersioned *rv_to_tensor(const rv *r)
{
	const DTypeDesc &d = desc(r->dt);
	int64_t idx[MAX_NDIM] = {0}, elems = 1;
	size_t bytes;
	int nd = r->ndim;
	RefTensor *t = new RefTensor;
	uint8_t *base;

	memset(&t->m, 0, sizeof t->m);
	if (d.size) {
		int64_t acc = 1;
		bytes = (size_t)r->n * d.size;
		for (int i = nd - 1; i >= 0; i--) { t->strides[i] = acc; acc *= r->shape[i] ? r->shape[i] : 1; }
	} else {   /* packed: every row starts on a byte boundary */
		int step = d.bits == 4 ? 2 : 4;
		int64_t acc = 1;

		for (int i = nd - 1; i >= 0; i--) {
			int64_t dim = r->shape[i] ? r->shape[i] : 1;

			if (i < nd - 1) acc = (acc + step - 1) / step * step;
			t->strides[i] = acc;
			acc *= dim;
		}
		if (nd == 0) elems = 1;
		else if (r->n == 0) elems = 0;
		else if (nd == 1) elems = r->shape[0];
		else elems = t->strides[0] * r->shape[0];
		bytes = (size_t)((elems * d.bits + 7) / 8);
	}
	base = (uint8_t *)calloc(bytes ? bytes : 1, 1);
	if (!base) { delete t; fail(SK_E_OUT_OF_MEMORY, "The reference backend cannot allocate %zu bytes", bytes); return NULL; }
	if (r->n) {
		if (nd == 0) {
			convert(wdt[r->cls], (const uint8_t *)r->data, 1, r->dt, base, 1, 1);
		} else {
			for (int64_t row = 0, rows = r->n / r->shape[nd - 1]; row < rows; row++) {
				int64_t off = 0;

				for (int a = 0; a < nd - 1; a++) off += idx[a] * t->strides[a] * (d.size ? (int64_t)d.size : (int64_t)d.bits) / (d.size ? 1 : 8);
				convert(wdt[r->cls], (const uint8_t *)r->data + row * r->shape[nd - 1] * wsz[r->cls], 1, r->dt, base + off, 1, r->shape[nd - 1]);
				odo1(nd - 1, r->shape, idx);
			}
		}
	}
	for (int i = 0; i < nd; i++) t->shape[i] = r->shape[i];
	t->m.version.major = DLPACK_MAJOR_VERSION;
	t->m.version.minor = DLPACK_MINOR_VERSION;
	t->m.manager_ctx = t;
	t->m.deleter = ref_tensor_deleter;
	t->m.dl_tensor.data = base;
	t->m.dl_tensor.device = { kDLCPU, 0 };
	t->m.dl_tensor.ndim = nd;
	t->m.dl_tensor.dtype = { d.dlpack_code, d.bits, 1 };
	t->m.dl_tensor.shape = t->shape;
	t->m.dl_tensor.strides = t->strides;
	t->m.dl_tensor.byte_offset = 0;
	return &t->m;
}

/* ---- shapes and strides ---------------------------------------------------------------------------------- */

static void cstrides(const rv *x, int64_t *st)
{
	int64_t acc = 1;

	for (int i = x->ndim - 1; i >= 0; i--) { st[i] = acc; acc *= x->shape[i] ? x->shape[i] : 1; }
}

/* strides of x broadcast to a shape of nd dimensions (0 on broadcast axes) */
static void bstrides(const rv *x, int nd, const int64_t *shape, int64_t *st)
{
	int64_t cs[MAX_NDIM];

	cstrides(x, cs);
	for (int i = 0; i < nd; i++) {
		int xi = i - (nd - x->ndim);

		st[i] = xi < 0 || x->shape[xi] == 1 ? 0 : cs[xi];
		(void)shape;
	}
}

static void odo(int nd, const int64_t *shape, int64_t *idx, int nop, int64_t (*st)[MAX_NDIM], int64_t *off)
{
	for (int a = nd - 1; a >= 0; a--) {
		idx[a]++;
		for (int o = 0; o < nop; o++) off[o] += st[o][a];
		if (idx[a] < shape[a]) return;
		for (int o = 0; o < nop; o++) off[o] -= st[o][a] * shape[a];
		idx[a] = 0;
	}
}

/* out[idx] = x[base + sum(idx * st)] (strides in elements), result of dtype x->dt */
static rv *gather(const rv *x, int nd, const int64_t *shape, const int64_t *st, int64_t base)
{
	rv *r = rv_new(x->dt, nd, shape);
	int64_t idx[MAX_NDIM] = {0}, off[1], s[1][MAX_NDIM];
	size_t w = wsz[x->cls];

	if (!r) return NULL;
	memcpy(s[0], st, sizeof(int64_t) * nd);
	off[0] = base;
	for (int64_t k = 0; k < r->n; k++) {
		memcpy((uint8_t *)r->data + k * w, (const uint8_t *)x->data + off[0] * w, w);
		odo(nd, shape, idx, 1, s, off);
	}
	return r;
}

/* dst[base + sum(idx * st)] = src[k] */
static void scatter(rv *dst, int64_t base, const int64_t *st, const rv *src)
{
	int64_t idx[MAX_NDIM] = {0}, off[1], s[1][MAX_NDIM];
	size_t w = wsz[dst->cls];

	memcpy(s[0], st, sizeof(int64_t) * src->ndim);
	off[0] = base;
	for (int64_t k = 0; k < src->n; k++) {
		memcpy((uint8_t *)dst->data + off[0] * w, (const uint8_t *)src->data + k * w, w);
		odo(src->ndim, src->shape, idx, 1, s, off);
	}
}

/* ---- scalar kernels ---------------------------------------------------------------------------------------- */

static uint64_t ipow(uint64_t a, uint64_t b)
{
	uint64_t r = 1;

	while (b) { if (b & 1) r *= a; a *= a; b >>= 1; }
	return r;
}

/* integer kernels on bit patterns. sgn: values are int64; bits: width of the operation's dtype. *bad is set to the error of a value: 1 a negative
 * integer power, 2 fmod by zero, 3 a shift by a negative count (PHP's errors, ext-buffers' wording: bad_message()) */
static uint64_t ikern(int op, uint64_t a, uint64_t b, bool sgn, int bits, int *bad)
{
	int64_t sa = (int64_t)a, sb = (int64_t)b;

	switch (op) {
	case SKOP_ADD: return a + b;
	case SKOP_SUB: return a - b;
	case SKOP_MUL: return a * b;
	case SKOP_MAXIMUM: return sgn ? (sa > sb ? a : b) : (a > b ? a : b);
	case SKOP_LESS: return sgn ? sa < sb : a < b;
	case SKOP_EQUAL: return a == b;
	case SKOP_FLOOR_DIVIDE:
		if (b == 0) return 0;
		if (!sgn) return a / b;
		if (sb == -1) return (uint64_t)0 - a;
		{ int64_t q = sa / sb; if ((sa % sb != 0) && ((sa < 0) != (sb < 0))) q--; return (uint64_t)q; }
	case SKOP_REMAINDER:
		if (b == 0) return 0;
		if (!sgn) return a % b;
		if (sb == -1) return 0;
		{ int64_t r = sa % sb; if (r != 0 && ((r < 0) != (sb < 0))) r += sb; return (uint64_t)r; }
	case SKOP_POW:
		if (sgn && sb < 0) { *bad = 1; return 0; }
		return ipow(a, b);
	case SKOP_BITWISE_AND: return a & b;
	case SKOP_BITWISE_OR: return a | b;
	case SKOP_BITWISE_XOR: return a ^ b;
	case SKOP_FMOD:   /* C's %: the sign of the dividend */
		if (b == 0) { *bad = 2; return 0; }
		if (!sgn) return a % b;
		return sb == -1 ? 0 : (uint64_t)(sa % sb);
	case SKOP_BITWISE_LEFT_SHIFT:
		if (sgn && sb < 0) { *bad = 3; return 0; }
		return (!sgn && b >= (uint64_t)bits) || (sgn && sb >= bits) ? 0 : a << b;
	case SKOP_BITWISE_RIGHT_SHIFT:
		if (sgn && sb < 0) { *bad = 3; return 0; }
		if (sgn) return sb >= bits ? (uint64_t)(sa < 0 ? -1 : 0) : (uint64_t)(sa >> sb);
		return b >= (uint64_t)bits ? 0 : a >> b;
	}
	return 0;
}

/* NumPy's npy_divmod */
static double fdivmod(double a, double b, double *mod)
{
	double m, div, fl;

	if (!b) { *mod = fmod(a, b); return a / b; }
	m = fmod(a, b);
	div = (a - m) / b;
	if (m) {
		if (std::isless(b, 0) != std::isless(m, 0)) { m += b; div -= 1.0; }
	} else {
		m = copysign(0.0, b);
	}
	if (div) {
		fl = floor(div);
		if (std::isgreater(div - fl, 0.5)) fl += 1.0;
	} else {
		fl = copysign(0.0, a / b);
	}
	*mod = m;
	return fl;
}

static double fkern(int op, double a, double b)
{
	double m;

	switch (op) {
	case SKOP_ADD: return a + b;
	case SKOP_SUB: return a - b;
	case SKOP_MUL: return a * b;
	case SKOP_DIV: return a / b;
	case SKOP_POW: return pow(a, b);
	case SKOP_MAXIMUM: return a != a || b != b ? NAN : (a > b ? a : b);
	case SKOP_LESS: return a < b;
	case SKOP_EQUAL: return a == b;
	case SKOP_FLOOR_DIVIDE: return fdivmod(a, b, &m);
	case SKOP_REMAINDER: fdivmod(a, b, &m); return m;
	case SKOP_FMOD: return fmod(a, b);
	}
	return 0;
}

static cx cmul(cx a, cx b) { cx r = { a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re }; return r; }

static cx cdiv(cx a, cx b)
{
	double ar = fabs(b.re), ai = fabs(b.im), rat, scl;
	cx r;

	if (ar >= ai) {
		if (ar == 0 && ai == 0) { r.re = a.re / ar; r.im = a.im / ar; return r; }
		rat = b.im / b.re;
		scl = 1.0 / (b.re + b.im * rat);
		r.re = (a.re + a.im * rat) * scl;
		r.im = (a.im - a.re * rat) * scl;
	} else {
		rat = b.re / b.im;
		scl = 1.0 / (b.im + b.re * rat);
		r.re = (a.re * rat + a.im) * scl;
		r.im = (a.im * rat - a.re) * scl;
	}
	return r;
}

static cx cexp_(cx a) { double e = exp(a.re); cx r = { e * cos(a.im), a.im == 0 ? a.im : e * sin(a.im) }; return r; }
static cx clog_(cx a) { cx r = { log(hypot(a.re, a.im)), atan2(a.im, a.re) }; return r; }

static cx csqrt_(cx a)
{
	cx r;
	double m = hypot(a.re, a.im);

	if (a.re == 0 && a.im == 0) { r.re = 0; r.im = a.im; return r; }
	if (a.re >= 0) {
		r.re = sqrt(0.5 * (m + a.re));
		r.im = a.im / (2 * r.re);
	} else {
		r.im = copysign(sqrt(0.5 * (m - a.re)), a.im);
		r.re = a.im / (2 * r.im);
	}
	return r;
}

/* (widen round 15) cos(x + iy) = cos x cosh y - i sin x sinh y (C99's ccos: the imaginary part of cos(x + 0i) is -sin(x) * 0) */
static cx ccos_(cx a)
{
	double s = sin(a.re);
	cx r = { cos(a.re) * cosh(a.im), a.im == 0 ? (s != s ? a.im : -s * a.im) : -s * sinh(a.im) };
	return r;
}

static cx csin_(cx a)
{
	double c = cos(a.re);
	cx r = { sin(a.re) * cosh(a.im), a.im == 0 ? (c != c ? a.im : c * a.im) : c * sinh(a.im) };   /* sin(x + 0i): the sign of the zero is that of cos(x) * 0 */
	return r;
}

static cx cpow_(cx a, cx b)
{
	cx r, l;

	if (b.re == 0 && b.im == 0) { r.re = 1; r.im = 0; return r; }
	if (a.re == 0 && a.im == 0) {
		if (b.re > 0) { r.re = r.im = 0; }   /* exp(b * log 0): the real part of the exponent decides */
		else { r.re = r.im = NAN; }
		return r;
	}
	if (b.im == 0 && b.re == floor(b.re) && fabs(b.re) <= 100) {   /* a small integer power: repeated multiplication, like NumPy, so that (1+2i)**2 is exactly -3+4i */
		int n = (int)fabs(b.re);
		cx acc = {1, 0}, base = a;

		while (n) { if (n & 1) acc = cmul(acc, base); base = cmul(base, base); n >>= 1; }
		if (b.re < 0) { cx one = {1, 0}; acc = cdiv(one, acc); }
		return acc;
	}
	l = clog_(a);
	return cexp_(cmul(b, l));
}

static cx ckern(int op, cx a, cx b)
{
	cx r = {0, 0};

	switch (op) {
	case SKOP_ADD: r.re = a.re + b.re; r.im = a.im + b.im; break;
	case SKOP_SUB: r.re = a.re - b.re; r.im = a.im - b.im; break;
	case SKOP_MUL: r = cmul(a, b); break;
	case SKOP_DIV: r = cdiv(a, b); break;
	case SKOP_POW: r = cpow_(a, b); break;
	case SKOP_EQUAL: r.re = a.re == b.re && a.im == b.im; break;
	}
	return r;
}

/* ---- elementwise ------------------------------------------------------------------------------------------ */

static bool infer_or_throw(int op, const int64_t *iv, uint32_t niv, int adt, rv **ops, uint32_t n, Type *out)
{
	Type small[4];
	std::vector<Type> big(n > 4 ? n : 0);
	Type *ts = n > 4 ? big.data() : small;
	Err e;

	for (uint32_t i = 0; i < n; i++) rv_type(ops[i], &ts[i]);
	if (infer(op, iv, niv, adt, ts, n, out, &e) == false) { fail_err(e); return false; }
	return true;
}

static rv *do_unary(int op, rv *x)
{
	Type out;
	rv *r;

	if (!infer_or_throw(op, NULL, 0, -1, &x, 1, &out)) return NULL;
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) return NULL;
	for (int64_t k = 0; k < r->n; k++) {
		switch (r->cls) {
		case W_I: case W_U: ((uint64_t *)r->data)[k] = (uint64_t)0 - ((uint64_t *)x->data)[k]; break;
		case W_F: {
			double a = ((double *)x->data)[k], v = 0;

			switch (op) {
			case SKOP_NEG: v = -a; break;
			case SKOP_EXP: v = exp(a); break;
			case SKOP_LOG: v = log(a); break;
			case SKOP_SQRT: v = sqrt(a); break;
			case SKOP_SIN: v = sin(a); break;
			case SKOP_RECIPROCAL: v = 1.0 / a; break;
			case SKOP_COS: v = cos(a); break;
			case SKOP_TANH: v = tanh(a); break;
			case SKOP_ERF: v = erf(a); break;
			case SKOP_SIGMOID: v = 1.0 / (1.0 + exp(-a)); break;
			}
			((double *)r->data)[k] = v;
			break;
		}
		case W_C: {
			cx a = ((cx *)x->data)[k], v = {0, 0}, one = {1, 0};

			switch (op) {
			case SKOP_NEG: v.re = -a.re; v.im = -a.im; break;
			case SKOP_EXP: v = cexp_(a); break;
			case SKOP_LOG: v = clog_(a); break;
			case SKOP_SQRT: v = csqrt_(a); break;
			case SKOP_SIN: v = csin_(a); break;
			case SKOP_COS: v = ccos_(a); break;
			case SKOP_RECIPROCAL: v = cdiv(one, a); break;
			}
			((cx *)r->data)[k] = v;
			break;
		}
		}
	}
	rv_quantize(r);
	return r;
}

static rv *do_binary(int op, rv *a, rv *b)
{
	rv *ops[2] = { a, b }, *x, *y, *ox = NULL, *oy = NULL, *r = NULL;
	Type out, ts[2];
	Err e;
	int cdt;
	int64_t idx[MAX_NDIM] = {0}, off[2] = {0, 0}, st[2][MAX_NDIM];
	int bad = 0;
	bool sgn;
	int bits;

	if (!infer_or_throw(op, NULL, 0, -1, ops, 2, &out)) return NULL;
	rv_type(a, &ts[0]);
	rv_type(b, &ts[1]);
	cdt = resolve(ts, 2, &e);
	if (cdt < 0) { fail_err(e); return NULL; }
	if (op == SKOP_DIV) cdt = out.dtype;
	x = rv_as(a, cdt, &ox);
	y = rv_as(b, cdt, &oy);
	if (!x || !y) goto done;
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) goto done;
	bstrides(x, out.ndim, out.dims, st[0]);
	bstrides(y, out.ndim, out.dims, st[1]);
	sgn = kind_of(cdt) == K_INT || kind_of(cdt) == K_BOOL;
	bits = desc(cdt).bits;
	for (int64_t k = 0; k < r->n && !bad; k++) {
		switch (x->cls) {
		case W_I: case W_U: {
			uint64_t v = ikern(op, ((uint64_t *)x->data)[off[0]], ((uint64_t *)y->data)[off[1]], sgn, bits, &bad);

			((uint64_t *)r->data)[k] = v;
			break;
		}
		case W_F: {
			double v = fkern(op, ((double *)x->data)[off[0]], ((double *)y->data)[off[1]]);

			if (r->cls == W_F) ((double *)r->data)[k] = v;
			else ((int64_t *)r->data)[k] = (int64_t)v;   /* less, equal: Bool */
			break;
		}
		case W_C: {
			cx v = ckern(op, ((cx *)x->data)[off[0]], ((cx *)y->data)[off[1]]);

			if (r->cls == W_C) ((cx *)r->data)[k] = v;
			else ((int64_t *)r->data)[k] = (int64_t)v.re;   /* equal */
			break;
		}
		}
		odo(out.ndim, out.dims, idx, 2, st, off);
	}
	if (bad) { rv_free(r); r = NULL; fail(SK_E_VALUE, "%s", bad == 1 ? SK_MSG_NEGATIVE_POWER : bad == 2 ? SK_MSG_MODULO_BY_ZERO : SK_MSG_NEGATIVE_SHIFT); goto done; }
	rv_quantize(r);
done:
	rv_free(ox);
	rv_free(oy);
	return r;
}

static rv *do_copy(const rv *x, const int64_t *shape, int nd);

/* (widen round 15) the real or imaginary part of a complex x (real() of a real x: a copy), in the component dtype */
static rv *do_part(int op, rv *x)
{
	Type out;
	rv *r;

	if (!infer_or_throw(op, NULL, 0, -1, &x, 1, &out)) return NULL;
	if (x->cls != W_C) return do_copy(x, x->shape, x->ndim);
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) return NULL;
	for (int64_t k = 0; k < r->n; k++) ((double *)r->data)[k] = op == SKOP_REAL ? ((cx *)x->data)[k].re : ((cx *)x->data)[k].im;
	rv_quantize(r);
	return r;
}

/* (widen round 15) re + i im, broadcast, in the complex dtype of the operands' promotion (each part as the component dtype holds it) */
static rv *do_complex(rv *a, rv *b)
{
	rv *ops[2] = { a, b }, *x, *y, *ox = NULL, *oy = NULL, *r = NULL;
	Type out;
	int64_t idx[MAX_NDIM] = {0}, off[2] = {0, 0}, st[2][MAX_NDIM];

	if (!infer_or_throw(SKOP_COMPLEX, NULL, 0, -1, ops, 2, &out)) return NULL;
	x = rv_as(a, SK_FLOAT64, &ox);
	y = x ? rv_as(b, SK_FLOAT64, &oy) : NULL;
	if (x && y && (r = rv_new(out.dtype, out.ndim, out.dims))) {
		bstrides(x, out.ndim, out.dims, st[0]);
		bstrides(y, out.ndim, out.dims, st[1]);
		for (int64_t k = 0; k < r->n; k++) {
			((cx *)r->data)[k].re = ((double *)x->data)[off[0]];
			((cx *)r->data)[k].im = ((double *)y->data)[off[1]];
			odo(out.ndim, out.dims, idx, 2, st, off);
		}
		rv_quantize(r);
	}
	rv_free(ox);
	rv_free(oy);
	return r;
}

static rv *do_where(rv *c, rv *a, rv *b)
{
	rv *ops[3] = { c, a, b }, *x, *y, *ox = NULL, *oy = NULL, *r = NULL;
	Type out;
	int64_t idx[MAX_NDIM] = {0}, off[3] = {0, 0, 0}, st[3][MAX_NDIM];
	size_t w;

	if (!infer_or_throw(SKOP_WHERE, NULL, 0, -1, ops, 3, &out)) return NULL;
	x = rv_as(a, out.dtype, &ox);
	y = rv_as(b, out.dtype, &oy);
	if (!x || !y) goto done;
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) goto done;
	w = wsz[r->cls];
	bstrides(c, out.ndim, out.dims, st[0]);
	bstrides(x, out.ndim, out.dims, st[1]);
	bstrides(y, out.ndim, out.dims, st[2]);
	for (int64_t k = 0; k < r->n; k++) {
		const rv *src = ((int64_t *)c->data)[off[0]] ? x : y;

		memcpy((uint8_t *)r->data + k * w, (const uint8_t *)src->data + off[src == x ? 1 : 2] * w, w);
		odo(out.ndim, out.dims, idx, 3, st, off);
	}
done:
	rv_free(ox);
	rv_free(oy);
	return r;
}

/* ---- movement ------------------------------------------------------------------------------------------------ */

static int64_t first_int(const rv *v)
{
	return v->cls == W_F ? (int64_t)((double *)v->data)[0] : ((int64_t *)v->data)[0];
}

static rv *do_slice(const sk_step *s, rv **ops, uint32_t n)
{
	rv *x = ops[0];
	Type out;
	int64_t st[MAX_NDIM], base = 0, shape[MAX_NDIM], cs[MAX_NDIM];

	if (!infer_or_throw(SKOP_SLICE, s->iv, s->niv, -1, ops, n, &out)) return NULL;
	cstrides(x, cs);
	for (int i = 0; i < x->ndim; i++) {
		int64_t start = 0, stop = 0, step = 1, first = 0, flags = 0, len;

		if ((uint32_t)i < s->niv / 4) {
			int ds, de;

			flags = s->iv[4 * i + 3];
			start = s->iv[4 * i]; stop = s->iv[4 * i + 1]; step = s->iv[4 * i + 2];
			ds = (int)((flags >> 8) & 0xff); de = (int)((flags >> 16) & 0xff);
			if (ds) start = first_int(ops[ds]);
			if (de) stop = first_int(ops[de]);
			len = slice_range(x->shape[i], start, stop, step, (int)(flags & 3), &first);
		} else {
			len = x->shape[i];
		}
		shape[i] = len;
		st[i] = cs[i] * step;
		base += first * cs[i];
	}
	(void)out;
	return gather(x, x->ndim, shape, st, base);
}

static rv *do_pad(const sk_step *s, rv *x)
{
	Type out;
	rv *ops[1] = { x }, *r;
	int64_t st[MAX_NDIM], base = 0, cs[MAX_NDIM];

	if (!infer_or_throw(SKOP_PAD, s->iv, s->niv, -1, ops, 1, &out)) return NULL;
	r = rv_new(x->dt, out.ndim, out.dims);
	if (!r) return NULL;
	for (int64_t k = 0; k < r->n; k++) {
		switch (r->cls) {
		case W_I: case W_U: ((int64_t *)r->data)[k] = s->iv[s->niv - 1]; break;
		case W_F: ((double *)r->data)[k] = s->fv; break;
		case W_C: ((cx *)r->data)[k].re = s->fv; break;
		}
	}
	rv_quantize(r);
	cstrides(r, cs);
	for (int i = 0; i < r->ndim; i++) { st[i] = cs[i]; base += s->iv[2 * i] * cs[i]; }
	scatter(r, base, st, x);
	return r;
}

static rv *do_update_slice(const sk_step *s, rv **ops, uint32_t n)
{
	rv *x = ops[0], *v = ops[1], *r;
	Type out;
	int64_t st[MAX_NDIM], base = 0, cs[MAX_NDIM];

	if (!infer_or_throw(SKOP_UPDATE_SLICE, s->iv, s->niv, -1, ops, n, &out)) return NULL;
	if (x->dt != v->dt) { fail(SK_E_TYPE, "update_slice(): the values are %s but the tensor is %s; use cast()", dtname(v->dt), dtname(x->dt)); return NULL; }
	cstrides(x, cs);
	for (int i = 0; i < x->ndim; i++) {
		int64_t start = s->iv[2 * i];

		if (s->iv[2 * i + 1]) start = first_int(ops[s->iv[2 * i + 1]]);
		if (start < 0 || start + v->shape[i] > x->shape[i]) {
			fail(SK_E_VALUE, "update_slice(): the region at %" PRId64 " of length %" PRId64 " does not fit axis %d (length %" PRId64 ")", start, v->shape[i], i, x->shape[i]);
			return NULL;
		}
		st[i] = cs[i];
		base += start * cs[i];
	}
	r = rv_new(x->dt, x->ndim, x->shape);
	if (!r) return NULL;
	memcpy(r->data, x->data, (size_t)x->n * wsz[x->cls]);
	scatter(r, base, st, v);
	return r;
}

static rv *do_copy(const rv *x, const int64_t *shape, int nd)
{
	rv *r = rv_new(x->dt, nd, shape);

	if (!r) return NULL;
	memcpy(r->data, x->data, (size_t)x->n * wsz[x->cls]);
	return r;
}

static rv *do_movement(int op, const sk_step *s, rv *x)
{
	Type out;
	rv *ops[1] = { x };
	int64_t st[MAX_NDIM], cs[MAX_NDIM], base = 0;

	if (!infer_or_throw(op, s->iv, s->niv, -1, ops, 1, &out)) return NULL;
	cstrides(x, cs);
	switch (op) {
	case SKOP_RESHAPE: case SKOP_CONTIGUOUS: return do_copy(x, out.dims, out.ndim);
	case SKOP_PERMUTE_DIMS:
		for (int i = 0; i < out.ndim; i++) st[i] = cs[s->iv[i]];
		return gather(x, out.ndim, out.dims, st, 0);
	case SKOP_BROADCAST_TO:
		bstrides(x, out.ndim, out.dims, st);
		return gather(x, out.ndim, out.dims, st, 0);
	case SKOP_FLIP:
		for (int i = 0; i < x->ndim; i++) st[i] = cs[i];
		for (uint32_t k = 0; k < s->niv; k++) {
			int64_t a = s->iv[k];

			if (a < -x->ndim || a >= x->ndim) { fail(SK_E_VALUE, "flip(): axis %" PRId64 " is out of bounds for a tensor of %d dimensions", a, x->ndim); return NULL; }
			if (a < 0) a += x->ndim;
			if (x->shape[a] > 0) base += (x->shape[a] - 1) * cs[a];
			st[a] = -cs[a];
		}
		return gather(x, x->ndim, x->shape, st, base);
	}
	return NULL;
}

/* every index must be in [-dim, dim), even when nothing is gathered */
static bool check_indices(const rv *idx, int64_t dim, int64_t ax, const char *fn)
{
	for (int64_t t = 0; t < idx->n; t++) {
		int64_t i = ((int64_t *)idx->data)[t];

		if (idx->cls == W_U && (uint64_t)i > (uint64_t)INT64_MAX) i = INT64_MAX;
		if (i < -dim || i >= dim) {
			fail(SK_E_VALUE, "%s(): index %" PRId64 " is out of bounds for axis %" PRId64 " with size %" PRId64, fn, i, ax, dim);
			return false;
		}
	}
	return true;
}

static rv *do_take(const sk_step *s, rv *x, rv *idx)
{
	rv *ops[2] = { x, idx }, *r;
	Type out;
	int64_t ax = s->iv[0], outer = 1, inner = 1, dim, o, t, p;
	int64_t niv[1];

	if (x->ndim > 0 && ax < 0) ax += x->ndim;
	niv[0] = ax;
	if (!infer_or_throw(SKOP_TAKE, niv, 1, -1, ops, 2, &out)) return NULL;
	for (int i = 0; i < ax; i++) outer *= x->shape[i];
	for (int i = (int)ax + 1; i < x->ndim; i++) inner *= x->shape[i];
	dim = x->shape[ax];
	r = rv_new(x->dt, out.ndim, out.dims);
	if (!r) return NULL;
	for (o = 0; o < outer; o++) {
		for (t = 0; t < idx->n; t++) {
			int64_t i = ((int64_t *)idx->data)[t];

			if (idx->cls == W_U && (uint64_t)i > (uint64_t)INT64_MAX) i = INT64_MAX;
			if (i < -dim || i >= dim) {
				rv_free(r);
				fail(SK_E_VALUE, "take(): index %" PRId64 " is out of bounds for axis %" PRId64 " with size %" PRId64, i, ax, dim);
				return NULL;
			}
			if (i < 0) i += dim;
			for (p = 0; p < inner; p++) {
				memcpy((uint8_t *)r->data + ((o * idx->n + t) * inner + p) * wsz[r->cls], (uint8_t *)x->data + ((o * dim + i) * inner + p) * wsz[x->cls], wsz[x->cls]);
			}
		}
	}
	return r;
}

/* ---- topk ----------------------------------------------------------------------------------------------------- */

/* does element a of the slice come strictly before element b? Values only; the index breaks ties (the sort below is stable). NaN counts as greater than every number. */
static bool topk_before(const rv *x, int64_t pa, int64_t pb, bool largest)
{
	switch (x->cls) {
	case W_F: {
		double a = ((const double *)x->data)[pa], b = ((const double *)x->data)[pb];
		bool na = a != a, nb = b != b;

		if (na || nb) return na == nb ? false : (largest ? na : nb);
		return largest ? a > b : a < b;
	}
	case W_U: {
		uint64_t a = ((const uint64_t *)x->data)[pa], b = ((const uint64_t *)x->data)[pb];

		return largest ? a > b : a < b;
	}
	default: {
		int64_t a = ((const int64_t *)x->data)[pa], b = ((const int64_t *)x->data)[pb];

		return largest ? a > b : a < b;
	}
	}
}

/* stable merge sort of the positions idx[0..n) (a base offset and stride into x) */
static void topk_sort(int64_t *idx, int64_t *tmp, int64_t n, const rv *x, int64_t base, int64_t stride, bool largest)
{
	if (n < 2) return;
	{
		int64_t h = n / 2, i = 0, j = h, o = 0;

		topk_sort(idx, tmp, h, x, base, stride, largest);
		topk_sort(idx + h, tmp, n - h, x, base, stride, largest);
		while (i < h && j < n) {
			/* take from the right only if it is strictly before the left: equal values keep their order */
			if (topk_before(x, base + idx[j] * stride, base + idx[i] * stride, largest)) tmp[o++] = idx[j++];
			else tmp[o++] = idx[i++];
		}
		while (i < h) tmp[o++] = idx[i++];
		while (j < n) tmp[o++] = idx[j++];
		memcpy(idx, tmp, (size_t)n * sizeof *idx);
	}
}

/* order: the first k positions of every row, [outer * inner * k]; given filled (have), the sort is skipped (topk's two results: one sort) */
static rv *do_topk(int op, const sk_step *s, rv *x, std::vector<int64_t> *order = nullptr, bool have = false)
{
	rv *ops[1] = { x }, *r;
	Type out;
	int64_t k = s->iv[0], ax = s->iv[1], outer = 1, inner = 1, dim, *idx, *tmp;
	bool largest = s->iv[2] != 0;

	if (x->ndim > 0 && ax < 0) ax += x->ndim;
	if (!infer_or_throw(op, s->iv, s->niv, -1, ops, 1, &out)) return NULL;
	for (int i = 0; i < ax; i++) outer *= x->shape[i];
	for (int i = (int)ax + 1; i < x->ndim; i++) inner *= x->shape[i];
	dim = x->shape[ax];
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) return NULL;
	idx = (int64_t *)malloc((dim ? dim : 1) * sizeof *idx);
	tmp = (int64_t *)malloc((dim ? dim : 1) * sizeof *tmp);
	if (order && !have) order->assign((size_t)(outer * inner * k), 0);
	for (int64_t o = 0; o < outer; o++) {
		for (int64_t p = 0; p < inner; p++) {
			int64_t base = o * dim * inner + p, *row = order ? order->data() + (o * inner + p) * k : nullptr;

			if (row && have) memcpy(idx, row, (size_t)k * sizeof *idx);
			else {
				for (int64_t i = 0; i < dim; i++) idx[i] = i;
				topk_sort(idx, tmp, dim, x, base, inner, largest);
				if (row) memcpy(row, idx, (size_t)k * sizeof *idx);
			}
			for (int64_t t = 0; t < k; t++) {
				int64_t dst = (o * k + t) * inner + p;

				if (op == SKOP_TOPK_INDICES) ((int64_t *)r->data)[dst] = idx[t];
				else memcpy((uint8_t *)r->data + dst * wsz[r->cls], (uint8_t *)x->data + (base + idx[t] * inner) * wsz[x->cls], wsz[x->cls]);
			}
		}
	}
	free(idx); free(tmp);
	return r;
}

/* ---- reductions and matmul ----------------------------------------------------------------------------------- */

static rv *do_reduce(int op, const sk_step *s, rv *x)
{
	rv *ops[1] = { x }, *r;
	Type out;
	bool mask[MAX_NDIM] = {0};
	int64_t xs[1][MAX_NDIM], idx[MAX_NDIM] = {0}, off[1] = {0};
	int64_t os[MAX_NDIM];
	int oa = 0;

	if (!infer_or_throw(op, s->iv, s->niv, -1, ops, 1, &out)) return NULL;
	if (s->iv[1]) for (int i = 0; i < x->ndim; i++) mask[i] = true;
	else for (uint32_t i = 2; i < s->niv; i++) mask[s->iv[i] < 0 ? s->iv[i] + x->ndim : s->iv[i]] = true;
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) return NULL;
	{
		int64_t acc = 1;
		for (int i = out.ndim - 1; i >= 0; i--) { os[i] = acc; acc *= out.dims[i] ? out.dims[i] : 1; }
	}
	for (int i = 0; i < x->ndim; i++) {
		if (!mask[i]) xs[0][i] = os[oa++];
		else { xs[0][i] = 0; if (s->iv[0]) oa++; }
	}
	/* identity */
	for (int64_t k = 0; k < r->n; k++) {
		switch (r->cls) {
		case W_I: ((int64_t *)r->data)[k] = op == SKOP_SUM ? 0 : op == SKOP_PROD ? 1 : INT64_MIN; break;
		case W_U: ((uint64_t *)r->data)[k] = op == SKOP_SUM ? 0 : op == SKOP_PROD ? 1 : 0; break;
		case W_F: ((double *)r->data)[k] = op == SKOP_SUM ? 0 : op == SKOP_PROD ? 1 : -INFINITY; break;
		case W_C: ((cx *)r->data)[k].re = op == SKOP_PROD ? 1 : 0; break;
		}
	}
	for (int64_t k = 0; k < x->n; k++) {
		int64_t o = off[0];

		switch (x->cls) {
		case W_I: case W_U: {
			uint64_t *acc = &((uint64_t *)r->data)[o], v = ((uint64_t *)x->data)[k];

			if (op == SKOP_SUM) *acc += v;
			else if (op == SKOP_PROD) *acc *= v;
			else if (x->cls == W_I ? (int64_t)v > (int64_t)*acc : v > *acc) *acc = v;
			break;
		}
		case W_F: {
			double *acc = &((double *)r->data)[o], v = ((double *)x->data)[k];

			if (op == SKOP_SUM) *acc += v;
			else if (op == SKOP_PROD) *acc *= v;
			else if (v != v || (*acc == *acc && v > *acc)) *acc = v;
			break;
		}
		case W_C: {
			cx *acc = &((cx *)r->data)[o], v = ((cx *)x->data)[k];

			if (op == SKOP_SUM) { acc->re += v.re; acc->im += v.im; }
			else *acc = cmul(*acc, v);
			break;
		}
		}
		odo(x->ndim, x->shape, idx, 1, xs, off);
	}
	rv_quantize(r);
	return r;
}

static rv *do_matmul(rv *a, rv *b)
{
	rv *ops[2] = { a, b }, *x, *y, *ox = NULL, *oy = NULL, *r = NULL;
	Type out, ts[2];
	Err e;
	int cdt, nb, ba, bb;
	int64_t m, k, n, bshape[MAX_NDIM], idx[MAX_NDIM] = {0}, off[2] = {0, 0}, st[2][MAX_NDIM], nbatch = 1;
	bool a1 = a->ndim == 1, b1 = b->ndim == 1;

	if (!infer_or_throw(SKOP_MATMUL, NULL, 0, -1, ops, 2, &out)) return NULL;
	rv_type(a, &ts[0]);
	rv_type(b, &ts[1]);
	cdt = resolve(ts, 2, &e);
	x = rv_as(a, cdt, &ox);
	y = rv_as(b, cdt, &oy);
	if (!x || !y) goto done;
	m = a1 ? 1 : x->shape[x->ndim - 2];
	k = x->shape[x->ndim - 1];
	n = b1 ? 1 : y->shape[y->ndim - 1];
	nb = out.ndim - (a1 ? 0 : 1) - (b1 ? 0 : 1);
	ba = x->ndim - (a1 ? 1 : 2);
	bb = y->ndim - (b1 ? 1 : 2);
	for (int i = 0; i < nb; i++) { bshape[i] = out.dims[i]; nbatch *= bshape[i]; }
	{
		/* batch strides in elements of x and y (0 where broadcast) */
		int64_t xs = m * k, ys = k * n;

		for (int i = nb - 1; i >= 0; i--) {
			int xi = i - (nb - ba), yi = i - (nb - bb);

			st[0][i] = xi < 0 || x->shape[xi] == 1 ? 0 : xs;
			st[1][i] = yi < 0 || y->shape[yi] == 1 ? 0 : ys;
			if (xi >= 0) xs *= x->shape[xi];
			if (yi >= 0) ys *= y->shape[yi];
		}
	}
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) goto done;
	for (int64_t bt = 0; bt < nbatch; bt++) {
		for (int64_t i = 0; i < m; i++) {
			for (int64_t j = 0; j < n; j++) {
				int64_t o = bt * m * n + i * n + j;

				switch (x->cls) {
				case W_I: case W_U: {
					uint64_t acc = 0;
					for (int64_t t = 0; t < k; t++) acc += ((uint64_t *)x->data)[off[0] + i * k + t] * ((uint64_t *)y->data)[off[1] + t * n + j];
					((uint64_t *)r->data)[o] = acc;
					break;
				}
				case W_F: {
					double acc = 0;
					for (int64_t t = 0; t < k; t++) acc += ((double *)x->data)[off[0] + i * k + t] * ((double *)y->data)[off[1] + t * n + j];
					((double *)r->data)[o] = acc;
					break;
				}
				case W_C: {
					cx acc = {0, 0};
					for (int64_t t = 0; t < k; t++) {
						cx p = cmul(((cx *)x->data)[off[0] + i * k + t], ((cx *)y->data)[off[1] + t * n + j]);
						acc.re += p.re; acc.im += p.im;
					}
					((cx *)r->data)[o] = acc;
					break;
				}
				}
			}
		}
		odo(nb, bshape, idx, 2, st, off);
	}
	rv_quantize(r);
done:
	rv_free(ox);
	rv_free(oy);
	return r;
}

/* ---- leaves ---------------------------------------------------------------------------------------------------- */

static rv *do_constant(const sk_step *s, const sk_scalar *sc)
{
	int dt = s->dtype, weak = 0;
	rv *r;

	if (dt < 0) {
		weak = (int)s->iv[1] + 1;
		dt = default_dtype(weak);
	}
	r = rv_new(dt, 0, NULL);
	if (!r) return NULL;
	r->weak = weak;
	switch (r->cls) {
	case W_I: case W_U: ((int64_t *)r->data)[0] = sc->i; break;
	case W_F: ((double *)r->data)[0] = sc->d; break;
	case W_C: ((cx *)r->data)[0].re = sc->d; break;
	}
	if (!weak || dt != wdt[r->cls]) rv_quantize(r);
	return r;
}

/* the dynamic dimensions of a shape attribute replaced by the values of their operands */
static bool resolve_shape(const sk_step *s, rv **ops, uint32_t n, int64_t *out)
{
	for (uint32_t k = 0; k < n; k++) {
		int64_t v = s->iv[k];

		if (v <= -DYN) {
			v = first_int(ops[-v - DYN]);
			if (v < 0) { fail(SK_E_VALUE, "A dynamic dimension is %" PRId64 ": dimensions cannot be negative", v); return false; }
		}
		out[k] = v;
	}
	return true;
}

static rv *do_full(const sk_step *s, rv **ops)
{
	int64_t sh[MAX_NDIM];
	rv *r;

	if (!resolve_shape(s, ops, (uint32_t)s->ndim, sh)) return NULL;
	r = rv_new(s->dtype, s->ndim, sh);
	if (!r) return NULL;
	for (int64_t k = 0; k < r->n; k++) {
		switch (r->cls) {
		case W_I: case W_U: ((int64_t *)r->data)[k] = s->iv[s->niv - 1]; break;
		case W_F: ((double *)r->data)[k] = s->fv; break;
		case W_C: ((cx *)r->data)[k].re = s->fv; break;
		}
	}
	rv_quantize(r);
	return r;
}

static rv *do_arange(const sk_step *s, rv **ops)
{
	bool is_float = s->iv[3];
	int64_t l[3] = {0, 0, 1}, len = s->iv[4], dim[1];
	double d[3] = {0, 0, 1};
	uint32_t mask = (uint32_t)s->iv[5], next = 0;
	rv *r;

	for (int k = 0; k < 3; k++) {
		if (mask & (1u << k)) { l[k] = first_int(ops[next++]); d[k] = (double)l[k]; }
		else if (is_float) memcpy(&d[k], &s->iv[k], 8);
		else { l[k] = s->iv[k]; d[k] = (double)l[k]; }
	}
	if (mask) {
		if (is_float ? d[2] == 0 : l[2] == 0) { fail(SK_E_VALUE, "arange(): the step must not be zero"); return NULL; }
		if (is_float) {
			double n = ceil((d[1] - d[0]) / d[2]);

			if (!(n > -1e18 && n < 1e18)) { fail(SK_E_VALUE, "The length of the range is not finite or too large"); return NULL; }
			len = n > 0 ? (int64_t)n : 0;
		} else if (l[2] > 0) {
			len = l[0] < l[1] ? (int64_t)(((uint64_t)l[1] - (uint64_t)l[0] - 1) / (uint64_t)l[2]) + 1 : 0;
		} else {
			len = l[0] > l[1] ? (int64_t)(((uint64_t)l[0] - (uint64_t)l[1] - 1) / ((uint64_t)0 - (uint64_t)l[2])) + 1 : 0;
		}
		if (len < 0) { fail(SK_E_VALUE, "The length of the range is too large"); return NULL; }
	}
	dim[0] = len;
	r = rv_new(s->dtype, 1, dim);
	if (!r) return NULL;
	for (int64_t k = 0; k < r->n; k++) {
		if (is_float) {
			double v = d[0] + (double)k * d[2];
			if (r->cls == W_C) ((cx *)r->data)[k].re = v; else ((double *)r->data)[k] = v;
		} else {
			((uint64_t *)r->data)[k] = (uint64_t)l[0] + (uint64_t)k * (uint64_t)l[2];
		}
	}
	rv_quantize(r);
	return r;
}

/* scatter_add, scatter_max, scatter_min: x with the updates combined into the positions the indices reach (max, min: the reached positions take the
 * largest (smallest) update, x's value not taking part; NaN wins) */
static rv *do_scatter_add(const sk_step *s, rv *x, rv *idx, rv *upd)
{
	const char *fn = s->op == SKOP_SCATTER_ADD ? "scatter_add" : s->op == SKOP_SCATTER_MAX ? "scatter_max" : "scatter_min";
	bool add = s->op == SKOP_SCATTER_ADD, mx = s->op == SKOP_SCATTER_MAX;
	std::vector<uint8_t> seen;
	rv *ops[3] = { x, idx, upd }, *r, *u, *ou = NULL;
	Type out;
	int64_t ax = s->iv[0], outer = 1, inner = 1, dim;

	if (x->ndim > 0 && ax < 0) ax += x->ndim;
	{
		int64_t iv[1] = { ax };
		if (!infer_or_throw(s->op, iv, 1, -1, ops, 3, &out)) return NULL;
	}
	for (int i = 0; i < ax; i++) outer *= x->shape[i];
	for (int i = (int)ax + 1; i < x->ndim; i++) inner *= x->shape[i];
	dim = x->shape[ax];
	if (!check_indices(idx, dim, ax, fn)) return NULL;
	u = rv_as(upd, x->dt, &ou);
	if (!u) return NULL;
	{
		Type tk, tin[2];
		int64_t tiv[1] = { ax };
		Err e;

		rv_type(x, &tin[0]); rv_type(idx, &tin[1]);
		if (infer(SKOP_TAKE, tiv, 1, -1, tin, 2, &tk, &e) == false) { fail_err(e); rv_free(ou); return NULL; }
		if (tk.ndim != u->ndim) goto bad;
		for (int i = 0; i < tk.ndim; i++) if (tk.dims[i] != u->shape[i]) goto bad;
	}
	r = do_copy(x, x->shape, x->ndim);
	if (!r) { rv_free(ou); return NULL; }
	if (!add) seen.assign((size_t)r->n, 0);
	for (int64_t o = 0; o < outer; o++) {
		for (int64_t t = 0; t < idx->n; t++) {
			int64_t i = ((int64_t *)idx->data)[t];

			if (idx->cls == W_U && (uint64_t)i > (uint64_t)INT64_MAX) i = INT64_MAX;
			if (i < -dim || i >= dim) {
				rv_free(r); rv_free(ou);
				fail(SK_E_VALUE, "%s(): index %" PRId64 " is out of bounds for axis %" PRId64 " with size %" PRId64, fn, i, ax, dim);
				return NULL;
			}
			if (i < 0) i += dim;
			for (int64_t p = 0; p < inner; p++) {
				int64_t dst = (o * dim + i) * inner + p, src = (o * idx->n + t) * inner + p;

				if (!add) {   /* the first update replaces x's value, the others combine with it */
					bool first = !seen[dst];
					seen[dst] = 1;
					switch (r->cls) {
					case W_I: { int64_t *d = (int64_t *)r->data, v = ((int64_t *)u->data)[src]; if (first || (mx ? v > d[dst] : v < d[dst])) d[dst] = v; break; }
					case W_U: { uint64_t *d = (uint64_t *)r->data, v = ((uint64_t *)u->data)[src]; if (first || (mx ? v > d[dst] : v < d[dst])) d[dst] = v; break; }
					case W_F: { double *d = (double *)r->data, v = ((double *)u->data)[src]; if (first || std::isnan(v) || (!std::isnan(d[dst]) && (mx ? v > d[dst] : v < d[dst]))) d[dst] = v; break; }
					}
					continue;
				}
				switch (r->cls) {
				case W_I: case W_U: ((uint64_t *)r->data)[dst] += ((uint64_t *)u->data)[src]; break;
				case W_F: ((double *)r->data)[dst] += ((double *)u->data)[src]; break;
				case W_C: ((cx *)r->data)[dst].re += ((cx *)u->data)[src].re; ((cx *)r->data)[dst].im += ((cx *)u->data)[src].im; break;
				}
			}
		}
	}
	rv_free(ou);
	rv_quantize(r);
	return r;
bad:
	rv_free(ou);
	fail(SK_E_VALUE, "%s(): the updates do not have the shape of take(x, indices, axis)", fn);
	return NULL;
}

static rv *do_concat(const sk_step *s, rv **ops, uint32_t n)
{
	std::vector<Type> ts(n);
	Type out;
	rv *r, *own[64] = {0};
	int64_t axis = s->iv[0], outer = 1, inner = 1, off = 0;
	size_t es;
	Err e;
	bool ok = true;

	for (uint32_t i = 0; i < n; i++) rv_type(ops[i], &ts[i]);
	if (infer(SKOP_CONCAT, s->iv, s->niv, -1, ts.data(), n, &out, &e) == false) { fail_err(e); return NULL; }
	r = rv_new(out.dtype, out.ndim, out.dims);
	if (!r) return NULL;
	es = wsz[r->cls];
	for (int i = 0; i < axis; i++) outer *= out.dims[i];
	for (int i = (int)axis + 1; i < out.ndim; i++) inner *= out.dims[i];
	for (uint32_t k = 0; k < n && ok; k++) {
		rv *x = rv_as(ops[k], out.dtype, &own[k]);
		int64_t len;

		if (!x) { ok = false; break; }
		len = x->shape[axis] * inner;
		for (int64_t o = 0; o < outer; o++) memcpy((char *)r->data + ((o * out.dims[axis]) * inner + off * inner) * es, (char *)x->data + o * len * es, (size_t)len * es);
		off += x->shape[axis];
	}
	for (uint32_t k = 0; k < n; k++) rv_free(own[k]);
	if (!ok) { rv_free(r); return NULL; }
	return r;
}

static rv *do_shape_of(rv *x)
{
	int64_t n = x->ndim;
	rv *r = rv_new(SK_INT64, 1, &n);

	if (r) for (int i = 0; i < x->ndim; i++) ((int64_t *)r->data)[i] = x->shape[i];
	return r;
}

/* ---- the interpreter ---- */

struct RefPlan { const sk_program *p; std::vector<int32_t> last, twin; };   /* twin: a topk part's other part (one operand, one k, axis and order), or -1 */

rv *eval_step(const sk_step *s, rv **ops, const sk_scalar *scalars)
{
	switch (s->op) {
	case SKOP_RESHAPE: case SKOP_BROADCAST_TO: {
		int64_t iv[MAX_NDIM];
		sk_step s2 = *s;

		if (!resolve_shape(s, ops, s->niv, iv)) return NULL;
		s2.iv = iv;
		return do_movement(s->op, &s2, ops[0]);
	}
	case SKOP_PERMUTE_DIMS: case SKOP_FLIP: case SKOP_CONTIGUOUS:
		return do_movement(s->op, s, ops[0]);
	case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: return do_scatter_add(s, ops[0], ops[1], ops[2]);
	case SKOP_SHAPE_OF: return do_shape_of(ops[0]);
	case SKOP_SLICE: return do_slice(s, ops, s->noperands);
	case SKOP_PAD: return do_pad(s, ops[0]);
	case SKOP_UPDATE_SLICE: return do_update_slice(s, ops, s->noperands);
	SKOP_CASES_UNARY_FLOAT
		return do_unary(s->op, ops[0]);
	case SKOP_CONCAT: return do_concat(s, ops, s->noperands);
	case SKOP_WHERE: return do_where(ops[0], ops[1], ops[2]);
	case SKOP_CAST: return ops[0]->dt == s->dtype && !ops[0]->weak ? do_copy(ops[0], ops[0]->shape, ops[0]->ndim) : rv_convert(ops[0], s->dtype);
	case SKOP_BITCAST: return rv_bitcast(ops[0], s->dtype);
	case SKOP_REAL: case SKOP_IMAG: return do_part(s->op, ops[0]);
	case SKOP_COMPLEX: return do_complex(ops[0], ops[1]);
	case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: return do_reduce(s->op, s, ops[0]);
	case SKOP_MATMUL: return do_matmul(ops[0], ops[1]);
	case SKOP_TAKE: return do_take(s, ops[0], ops[1]);
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: return do_topk(s->op, s, ops[0]);
	case SKOP_FULL: return do_full(s, ops);
	case SKOP_ARANGE: return do_arange(s, ops);
	case SKOP_CONSTANT: return do_constant(s, &scalars[s->index]);
	case SKOP_DIM: {
		int64_t ax = s->iv[0], v;
		rv *r;

		if (ax < 0 || ax >= ops[0]->ndim) { fail(SK_E_VALUE, "Dimension %" PRId64 " does not exist", ax); return NULL; }
		v = ops[0]->shape[ax];
		r = rv_new(SK_INT64, 0, NULL);
		if (r) ((int64_t *)r->data)[0] = v;
		return r;
	}
	default:
		if (s->op >= SKOP_ADD && s->op <= SKOP_BITWISE_RIGHT_SHIFT) return do_binary(s->op, ops[0], ops[1]);
	}
	fail(SK_E_UNSUPPORTED, "The reference backend cannot compute operation %s", s->op_name ? s->op_name : "?");
	return NULL;
}

sk_status ref_compile(void *, const sk_program *p, const char *const *, size_t, void **plan_out)
{
	/* (compiler 4) a product with a result dtype of its own (matmul's iv[1]) is another backend's, as its compute-dtypes pass wrote it: refused,
	 * not computed in the operands' dtype (a constant part folded here, a plan made again on this backend) */
	for (uint32_t i = 0; i < p->nsteps; i++)
		if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_MATMUL && p->steps[i].niv >= 2)
			return fail(SK_E_INTERNAL, "step %u: a product with a result dtype of its own (libskein's compute-dtypes pass) reached the reference backend, which does not declare compute dtypes", i);
	RefPlan *pl = new RefPlan;

	pl->p = p;
	pl->last.assign(p->nsteps, -1);
	for (uint32_t i = 0; i < p->nsteps; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) pl->last[p->steps[i].operands[j]] = (int32_t)i;
	for (uint32_t i = 0; i < p->noutputs; i++) pl->last[p->outputs[i]] = INT32_MAX;
	pl->twin.assign(p->nsteps, -1);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *a = &p->steps[i];
		if (a->kind != SK_STEP_OP || (a->op != SKOP_TOPK_VALUES && a->op != SKOP_TOPK_INDICES) || pl->twin[i] >= 0) continue;
		for (uint32_t j = i + 1; j < p->nsteps; j++) {
			const sk_step *b = &p->steps[j];
			if (b->kind == SK_STEP_OP && b->op == (a->op == SKOP_TOPK_VALUES ? SKOP_TOPK_INDICES : SKOP_TOPK_VALUES) && pl->twin[j] < 0 && b->operands[0] == a->operands[0]
			    && b->niv == a->niv && !memcmp(b->iv, a->iv, a->niv * sizeof *a->iv)) {
				pl->twin[i] = (int32_t)j; pl->twin[j] = (int32_t)i;
				break;
			}
		}
	}
	*plan_out = pl;
	return SK_OK;
}

void ref_free(void *, void *plan) { delete (RefPlan *)plan; }

sk_status ref_run(void *, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	RefPlan *pl = (RefPlan *)plan;
	const sk_program *p = pl->p;
	std::vector<rv *> slots(p->nsteps, nullptr);
	std::vector<DLManagedTensorVersioned *> made(p->noutputs, nullptr);
	std::vector<std::vector<int64_t>> orders;   /* a topk's sorted positions, from its first part to its second */
	std::vector<int32_t> order_of(p->nsteps, -1);
	bool ok = true;

	for (uint32_t i = 0; i < p->nsteps && ok; i++) {
		const sk_step *s = &p->steps[i];
		rv *ops[64];

		if (s->kind == SK_STEP_INPUT) slots[i] = rv_from_tensor(inputs[s->index]);
		else if (s->kind == SK_STEP_PARAM) slots[i] = rv_from_tensor(params[s->index]);
		else {
			for (uint32_t j = 0; j < s->noperands; j++) ops[j] = slots[s->operands[j]];
			int32_t tw = pl->twin[i];
			if (tw >= 0 && order_of[tw] >= 0) {   /* the second part: the first one's sort */
				slots[i] = do_topk(s->op, s, ops[0], &orders[order_of[tw]], true);
				orders[order_of[tw]].clear();
				orders[order_of[tw]].shrink_to_fit();
			} else if (tw >= 0) {
				order_of[i] = (int32_t)orders.size();
				orders.emplace_back();
				slots[i] = do_topk(s->op, s, ops[0], &orders.back(), false);
			} else slots[i] = eval_step(s, ops, scalars);
		}
		if (!slots[i]) { ok = false; break; }
		for (uint32_t j = 0; j < s->noperands; j++) {
			int32_t sl = s->operands[j];

			if (pl->last[sl] == (int32_t)i && slots[sl]) { rv_free(slots[sl]); slots[sl] = NULL; }
		}
		if (pl->last[i] == -1) { rv_free(slots[i]); slots[i] = NULL; }
	}
	for (uint32_t k = 0; ok && k < p->noutputs; k++) {
		made[k] = rv_to_tensor(slots[p->outputs[k]]);
		if (!made[k]) ok = false;
	}
	/* destinations: written from the fresh result, so a destination that aliases an input is never read half-written */
	for (uint32_t k = 0; ok && k < p->noutputs; k++) {
		char what[64];

		if (!outputs[k]) continue;
		snprintf(what, sizeof what, "output %u", k);
		if (copy_any(nullptr, outputs[k], made[k], what) != SK_OK) ok = false;
	}
	for (uint32_t k = 0; k < p->noutputs; k++) {
		if (ok && !outputs[k]) { outputs[k] = made[k]; continue; }
		if (made[k]) made[k]->deleter(made[k]);
	}
	for (rv *r : slots) rv_free(r);
	return ok ? SK_OK : last_status();
}

const sk_backend_device ref_devices[] = { { sizeof(sk_backend_device), "cpu", "host", kDLCPU, 0, 0, true, 0, SK_DEVICE_KIND_CPU, 0 } };

sk_status ref_devices_fn(void *, const sk_backend_device **out, size_t *count) { *out = ref_devices; *count = 1; return SK_OK; }

/* the reference backend cannot run an external node */
bool ref_supports(void *, const sk_program *p, char *why, size_t n)
{
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_EXTERNAL) {
			if (why && n) snprintf(why, n, "it contains '%s', an external node", p->steps[i].name);
			return false;
		}
	}
	return true;
}

} // namespace

const sk_backend reference_backend = {
	sizeof(sk_backend), "reference", 0, SK_BACKEND_SPECIALIZE_SYMBOLIC, nullptr,   /* (a decomposition chooses its form by the sizes: gated_delta_rule over T tokens) */
	ref_devices_fn, ref_supports, ref_compile, ref_free, nullptr, ref_run, nullptr, nullptr, nullptr, nullptr, nullptr,
};

} // namespace sk
