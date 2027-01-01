// SPDX-License-Identifier: MIT OR Apache-2.0
/* Expressions: nodes, the builder (weak scalars, inference), sk_apply() with the attributes of every operation, introspection. */
#include "core.h"
#include "mapped.h"
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace sk {

static char *dupstr(const char *s) { size_t n = strlen(s) + 1; char *r = (char *)malloc(n); memcpy(r, s, n); return r; }

static std::mutex &results_mu() { static std::mutex m; return m; }

static std::atomic<uint64_t> made{0};
uint64_t expr_serial_now() { return made.load(); }
thread_local int backprop_depth = 0;

sk_expr *expr_new(sk_context *ctx, int op, const Type &t, sk_expr **operands, uint32_t n, const int64_t *iv, uint32_t niv, double fv)
{
	sk_expr *x = new sk_expr;

	x->serial = ++made;
	x->made = x->serial;
	x->grad = backprop_depth > 0;
	x->ctx = ctx;
	x->op = op;
	x->t = t;
	x->n = n;
	if (n) {
		x->in = n <= 4 ? x->in_inline : new sk_expr *[n];
		memcpy(x->in, operands, n * sizeof(sk_expr *));
	}
	if (niv) x->iv.assign(iv, iv + niv);
	x->fv = fv;
	if (op == SKOP_RESULT && n && niv && iv[0] >= 0) {   /* (the node's result k: found again by sk_expr_result()) */
		std::lock_guard<std::mutex> l(results_mu());
		sk_expr *o = operands[0];
		if (!o->results) o->results = new std::vector<sk_expr *>();
		if (o->results->size() <= (size_t)iv[0]) o->results->resize((size_t)iv[0] + 1, nullptr);
		if (!(*o->results)[(size_t)iv[0]]) (*o->results)[(size_t)iv[0]] = x;
	}
	return x;
}

sk_expr *constant_new(sk_context *ctx, int kind, int64_t i, double d, int dtype)
{
	Type t;
	int64_t iv[2] = { i, kind - 1 };

	t.dtype = dtype;
	t.ndim = 0;
	t.weak = dtype < 0 ? kind : 0;
	return expr_new(ctx, SKOP_CONSTANT, t, nullptr, 0, iv, 2, d);
}

bool type_of_tensor(const DLManagedTensorVersioned *m, Type *out)
{
	const DLTensor *d = &m->dl_tensor;
	int dt = dtype_from_dlpack(d->dtype.code, d->dtype.bits, d->dtype.lanes);

	*out = Type();
	if (dt < 0 || d->ndim < 0 || d->ndim > MAX_NDIM) return false;
	out->dtype = dt;
	out->ndim = d->ndim;
	for (int i = 0; i < d->ndim; i++) out->dims[i] = d->shape[i];
	return true;
}

sk_expr *tensor_new(sk_context *ctx, DLManagedTensorVersioned *m)
{
	Type t;
	sk_expr *x;

	if (!type_of_tensor(m, &t)) {
		fail(SK_E_TYPE, "The tensor has a dtype (code %u, %u bits, %u lanes) or a rank (%d) that libskein does not support",
			(unsigned)m->dl_tensor.dtype.code, (unsigned)m->dl_tensor.dtype.bits, (unsigned)m->dl_tensor.dtype.lanes, (int)m->dl_tensor.ndim);
		return nullptr;
	}
	if (is_quant(t.dtype)) {   /* whole blocks per row, stored block after block */
		const DLTensor &d = m->dl_tensor;
		int64_t acc = 1;
		bool contig = true;
		if (t.ndim < 1 || t.dims[t.ndim - 1] % desc(t.dtype).block) {
			fail(SK_E_VALUE, "A %s tensor needs a last dimension of whole blocks of %d", dtname(t.dtype), (int)desc(t.dtype).block);
			return nullptr;
		}
		for (int i = d.ndim - 1; i >= 0 && d.strides; i--) { if (d.shape[i] > 1 && d.strides[i] != acc) contig = false; acc *= d.shape[i]; }
		if (!contig) { fail(SK_E_VALUE, "A %s tensor must be contiguous", dtname(t.dtype)); return nullptr; }
	}
	x = expr_new(ctx, OP_TENSOR, t, nullptr, 0, nullptr, 0, 0);
	x->tensor = m;
	return x;
}

static void destroy(sk_expr *x)
{
	if (x->op == SKOP_RESULT && x->n && x->iv.size()) {   /* (its node forgets it; the node is not destroyed yet: release() destroys operands after) */
		std::lock_guard<std::mutex> l(results_mu());
		std::vector<sk_expr *> *r = x->in[0]->results;
		if (r && (size_t)x->iv[0] < r->size() && (*r)[(size_t)x->iv[0]] == x) (*r)[(size_t)x->iv[0]] = nullptr;
	}
	delete x->results;
	if (x->in != x->in_inline) delete[] x->in;
	free(x->name);
	if (x->dim_names) {
		for (int i = 0; i < x->t.ndim; i++) free(x->dim_names[i]);
		free(x->dim_names);
	}
	if (x->tensor && x->tensor->deleter) x->tensor->deleter(x->tensor);
	free(x->origin_path);
	free(x->label);
	if (x->eager_value && x->eager_value->deleter) x->eager_value->deleter(x->eager_value);
	delete x->info_attrs.load();
	delete[] x->info_dims.load();
	delete x;
}

/* Releasing a long chain must not recurse once per node (a chain of 100000 would exhaust the C stack): an explicit stack. */
void release(sk_expr *e)
{
	if (!e || e->rc.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
	SmallVec<sk_expr *, 32> stack;

	stack.push_back(e);
	while (!stack.empty()) {
		sk_expr *x = stack.back();

		stack.n--;
		for (uint32_t i = 0; i < x->n; i++) {
			if (x->in[i]->rc.fetch_sub(1, std::memory_order_acq_rel) == 1) stack.push_back(x->in[i]);
		}
		destroy(x);
	}
}

int scalar_info(const Operand &o, int64_t *i, double *d)
{
	if (o.kind) { *i = o.i; *d = o.d; return o.kind; }
	if (o.e && o.e->op == SKOP_CONSTANT && o.e->t.weak) { *i = o.e->iv[0]; *d = o.e->fv; return o.e->t.weak; }
	return 0;
}

thread_local bool tl_constant_sizes = false;

/* (compiler 4) a cast from `from` to `to` that keeps every value exactly: Float16 and BFloat16 to Float32 or Float64, Float32 to Float64 */
static bool cast_widens_exactly(int from, int to)
{
	if (from == SK_FLOAT16 || from == SK_BFLOAT16) return to == SK_FLOAT32 || to == SK_FLOAT64;
	return from == SK_FLOAT32 && to == SK_FLOAT64;
}

/* whether each value of x is one of dtype dt's: x an exact widening from dt, or movement of such values (reshape, permute, slice, concat,
 * an update of a slice or of rows: their float operands each such), at most depth deep */
static bool cast_exact_in(const sk_expr *x, int dt, int depth)
{
	if (depth <= 0 || x->t.weak) return false;
	if (x->op == SKOP_CAST) return x->n == 1 && x->in[0]->t.dtype == dt && !x->in[0]->t.weak && cast_widens_exactly(dt, x->t.dtype);
	switch (x->op) {
	case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_SLICE: case SKOP_CONCAT: case SKOP_UPDATE_SLICE: case SKOP_SET_ROWS: {
		bool any = false;
		for (uint32_t i = 0; i < x->n; i++) {
			const sk_expr *o = x->in[i];
			if (o->t.dtype != x->t.dtype) continue;   /* (an index, a start) */
			if (!cast_exact_in(o, dt, depth - 1)) return false;
			any = true;
		}
		return any;
	}
	default: return false;
	}
}

sk_expr *build(sk_context *ctx, int op, const Operand *ops, uint32_t n, const int64_t *iv, uint32_t niv, double fv, int adt)
{
	Type tsbuf[4], out;
	std::unique_ptr<Type[]> big;
	Type *ts = tsbuf;
	sk_expr *res[64];
	int kinds[64];
	int64_t vi[64];
	double vd[64];
	int lo = 0, hi = 0, c = -1;
	Err err;

	if (n > 64) { fail(SK_E_VALUE, "Too many operands"); return nullptr; }
	if (n > 4) { big.reset(new Type[n]); ts = big.get(); }
	if (op >= SKOP_ADD && op <= SKOP_BITWISE_RIGHT_SHIFT) { lo = 0; hi = 2; }
	else if (op == SKOP_WHERE) { lo = 1; hi = 3; }
	else if (op == SKOP_CONCAT) { lo = 0; hi = (int)n; }
	for (uint32_t i = 0; i < n; i++) {
		kinds[i] = scalar_info(ops[i], &vi[i], &vd[i]);
		if (kinds[i]) { ts[i] = Type(); ts[i].ndim = 0; ts[i].weak = kinds[i]; }
		else ts[i] = ops[i].e->t;
	}
	if (hi > lo && (c = resolve(ts + lo, hi - lo, &err)) == -2) { fail_err(err); return nullptr; }
	if (op == SKOP_DIV && c >= 0 && !is_float(c) && !is_complex(c)) c = SK_FLOAT64;   /* true division works in floating point */
	for (uint32_t i = 0; i < n; i++) {
		if (kinds[i]) {
			int dt = (int)i >= lo && (int)i < hi ? c : default_dtype(kinds[i]);

			if (kinds[i] == 2 && dt >= 0 && !int_fits(dt, vi[i])) {
				for (uint32_t j = 0; j < i; j++) release(res[j]);
				fail(SK_E_VALUE, "%" PRId64 " is out of range for %s; cast() the tensor first", vi[i], dtname(dt));
				return nullptr;
			}
			res[i] = constant_new(ctx, kinds[i], vi[i], vd[i], dt);
			ts[i].dtype = dt;
			ts[i].weak = dt < 0 ? kinds[i] : 0;
		} else {
			res[i] = retain(ops[i].e);
		}
	}
	/* (compiler round 4) under result_types() (tl_constant_sizes): a dimension read from an operand that is a known integer constant, inferred as
	 * that size (the node keeps reading the operand). An operation of a kernel's decomposition rebuilt over the sizes of a run (specialize.cpp result_types(): its shape values given as
	 * constants) has its result's sizes known, which a reshape to a dynamic token count left unknown */
	std::vector<int64_t> ivk;
	if (tl_constant_sizes && (op == SKOP_RESHAPE || op == SKOP_BROADCAST_TO) && iv)
		for (uint32_t k = 0; k < niv; k++) {
			if (iv[k] > -DYN) continue;
			const int64_t j = -iv[k] - DYN;
			const sk_expr *c0 = j >= 0 && j < (int64_t)n ? res[j] : nullptr;
			if (!c0 || c0->op != SKOP_CONSTANT || c0->t.ndim != 0 || c0->iv.size() < 2 || c0->iv[1] != 1 || c0->iv[0] < 0) continue;
			if (ivk.empty()) ivk.assign(iv, iv + niv);
			ivk[k] = c0->iv[0];
		}
	if (!infer(op, ivk.empty() ? iv : ivk.data(), niv, adt, ts, n, &out, &err)) {
		for (uint32_t i = 0; i < n; i++) release(res[i]);
		fail_err(err);
		return nullptr;
	}
	/* (widen round 9) where() of a condition that is one known value (a constant, or one value of a captured host tensor: a layer's 'training'
	 * hole filled with true by Graph::withInputs(), as the Trainer fills it): the branch it picks, when that branch is already the result's type.
	 * Both branches were computed and selected, and grad() gave each a masked gradient: a ResNet's 53 batch norms ran their running-statistics
	 * branch too, forward and backward */
	if (op == SKOP_WHERE && n == 3) {
		int on = -1;
		const sk_expr *c0 = res[0];
		if (c0->op == SKOP_CONSTANT && c0->iv.size() >= 2) on = c0->iv[1] == 2 ? c0->fv != 0.0 : c0->iv[0] != 0;
		else if (c0->op == OP_TENSOR && c0->tensor) {
			const DLTensor &d = c0->tensor->dl_tensor;
			int64_t cnt = 1;
			for (int a = 0; a < d.ndim; a++) cnt *= d.shape[a];
			if (cnt == 1 && d.data && device_is_host(d.device) && d.dtype.lanes == 1 && (d.dtype.bits == 8 || d.dtype.bits == 16 || d.dtype.bits == 32 || d.dtype.bits == 64)
				&& (d.dtype.code == kDLBool || d.dtype.code == kDLInt || d.dtype.code == kDLUInt || (d.dtype.code == kDLFloat && d.dtype.bits >= 32))) {
				const uint8_t *b = (const uint8_t *)d.data + d.byte_offset;
				bool v = false;
				if (d.dtype.code == kDLFloat) v = d.dtype.bits == 32 ? *(const float *)b != 0.0f : *(const double *)b != 0.0;
				else for (int k = 0; k < d.dtype.bits / 8; k++) v = v || b[k];
				on = v;
			}
		}
		if (on >= 0 && res[on ? 1 : 2]->op == SKOP_CONSTANT && out.ndim == 0) on = -1;   /* (a scalar result that would be a constant stays a where: the eager
		                                                                                  * interpreter, SkeinLang's `j <= i ? 0 : -inf`, holds no tensor for a constant) */
		if (on >= 0) {
			/* the branch in the result's dtype and shape (broadcast where the condition or the other branch was larger) */
			bool known = out.dtype >= 0 && out.ndim >= 0;
			for (int a = 0; known && a < out.ndim; a++) known = out.dims[a] >= 0;
			if (known) {
				sk_expr *e = retain(res[on ? 1 : 2]);
				if (e && (e->t.weak || e->t.dtype != out.dtype)) {
					Operand o1; o1.e = e;
					sk_expr *c = build(ctx, SKOP_CAST, &o1, 1, nullptr, 0, 0, out.dtype);
					release(e); e = c;
				}
				bool same = e && e->t.ndim == out.ndim;
				for (int a = 0; same && a < out.ndim; a++) same = e->t.dims[a] == out.dims[a];
				if (e && !same) {
					Operand o1; o1.e = e;
					sk_expr *b = build(ctx, SKOP_BROADCAST_TO, &o1, 1, out.dims, (uint32_t)out.ndim, 0, -1);
					release(e); e = b;
				}
				if (e) {
					for (uint32_t i = 0; i < n; i++) release(res[i]);
					return e;
				}
				clear_error();
			}
		}
	}
	/* (compiler 4) casts that give the value back: a narrowing of an exact widening (BFloat16 -> Float32 -> BFloat16) is the value, and a
	 * widening of a narrowing is the value where it is exact in the narrow dtype (cast_exact_in()). libskein's compute-dtypes pass and
	 * autocast write such pairs (an operation computed in Float32 between two BFloat16 ones), each a conversion kernel. Not where an
	 * operation came between (x * 3 rounds): the value is another */
	if (op == SKOP_CAST && n == 1 && res[0]->op == SKOP_CAST && out.dtype >= 0 && !out.weak) {
		const sk_expr *inner = res[0], *v = inner->in[0];
		sk_expr *same = nullptr;
		if (v->t.dtype == out.dtype && !v->t.weak && cast_widens_exactly(v->t.dtype, inner->t.dtype)) same = inner->in[0];
		else if (v->t.dtype == out.dtype && !v->t.weak && cast_exact_in(v, inner->t.dtype, 8)) same = inner->in[0];
		if (same) {
			retain(same);
			for (uint32_t i = 0; i < n; i++) release(res[i]);
			return same;
		}
	}
	/* (compiler 4) a cast of a permute is the permute of the cast: the same elements, moved the same way (a cast is element by element). A product's permuted operand (a weight's gradient reads x transposed) cast after its permute was laid out transposed in Float32 and
	 * then converted; cast first, the backend's copy is of the source, read as a view (chess's step under the compute-dtypes pass: 4 transposing
	 * copies and 5 conversions a step). No rule moves a permute out through a cast, so this does not go round. Not through a reshape: a cast
	 * of a reshaped value is what ggml fuses into a cache's row write (RMS_NORM_MUL_ROPE_VIEW_SET_ROWS, fusion_order.phpt), and moved, a
	 * tile loop's f16(x) left its generated kernel (kernel_product_blocks.phpt) */
	if (op == SKOP_CAST && n == 1 && res[0]->op == SKOP_PERMUTE_DIMS && res[0]->n == 1 && out.dtype >= 0 && !out.weak
		&& res[0]->in[0]->t.dtype >= 0 && !res[0]->in[0]->t.weak) {
		const sk_expr *mv = res[0];
		Operand oc; oc.e = mv->in[0];
		if (sk_expr *c = build(ctx, SKOP_CAST, &oc, 1, nullptr, 0, 0, out.dtype)) {
			Operand om; om.e = c;
			sk_expr *r = build(ctx, mv->op, &om, 1, mv->iv.data(), (uint32_t)mv->iv.size(), 0, -1);
			release(c);
			if (r && r->t.dtype == out.dtype) { for (uint32_t i = 0; i < n; i++) release(res[i]); return r; }
			if (r) release(r);
		}
		clear_error();
	}
	return expr_new(ctx, op, out, res, n, iv, niv, fv);
}

} // namespace sk

using namespace sk;

/* ---- sk_apply: the attributes of every operation ---- */

namespace {

struct Args {
	sk_context *ctx;
	const sk_attr *attrs;
	size_t nattrs;
	SmallVec<Operand, 8> ops;
	SmallVec<sk_expr *, 4> made;      /* nodes made here for tensor operands (their tensors go back to the caller on failure) */

	const sk_attr *get(const char *name) const
	{
		for (size_t i = 0; i < nattrs; i++) if (attrs[i].name && !strcmp(attrs[i].name, name)) return &attrs[i];
		return nullptr;
	}
	bool get_int(const char *name, int64_t def, int64_t *out, const char *fn) const
	{
		const sk_attr *a = get(name);

		*out = def;
		if (!a) return true;
		if (a->kind == SK_ATTR_INT) { *out = a->u.i; return true; }
		if (a->kind == SK_ATTR_BOOL) { *out = a->u.b; return true; }
		fail(SK_E_INVALID_ARGUMENT, "%s(): attribute '%s' must be an int", fn, name);
		return false;
	}
	bool get_bool(const char *name, bool def, bool *out, const char *fn) const
	{
		int64_t v;

		if (!get_int(name, def, &v, fn)) return false;
		*out = v != 0;
		return true;
	}
	bool get_ints(const char *name, std::vector<int64_t> &out, bool *present, const char *fn) const
	{
		const sk_attr *a = get(name);

		out.clear();
		*present = a != nullptr;
		if (!a) return true;
		if (a->kind == SK_ATTR_INT) { out.push_back(a->u.i); return true; }
		if (a->kind != SK_ATTR_INTS) { fail(SK_E_INVALID_ARGUMENT, "%s(): attribute '%s' must be a list of ints", fn, name); return false; }
		if (a->u.ints.count > MAX_NDIM * 4) { fail(SK_E_VALUE, "%s(): attribute '%s' has too many entries", fn, name); return false; }
		out.assign(a->u.ints.data, a->u.ints.data + a->u.ints.count);
		return true;
	}
	/* a scalar attribute (pad, full): kind 1 bool, 2 int, 3 float; 0 when absent */
	int get_scalar(const char *name, int64_t *i, double *d) const
	{
		const sk_attr *a = get(name);

		*i = 0; *d = 0;
		if (!a) return 0;
		switch (a->kind) {
		case SK_ATTR_BOOL: *i = a->u.b; *d = a->u.b; return 1;
		case SK_ATTR_INT: *i = a->u.i; *d = (double)a->u.i; return 2;
		case SK_ATTR_FLOAT: *d = a->u.f; return 3;
		default: return -1;
		}
	}
	/* a dimension list; dynamic entries (a symbol) are appended to ops and coded -DYN - (their operand index). allow_infer: -1 is the
	 * inferred dimension. */
	bool get_shape(const char *name, std::vector<int64_t> &iv, bool allow_infer, const char *fn)
	{
		const sk_attr *a = get(name);

		iv.clear();
		if (!a) { fail(SK_E_INVALID_ARGUMENT, "%s(): attribute '%s' is required", fn, name); return false; }
		if (a->kind == SK_ATTR_INTS) {
			for (size_t k = 0; k < a->u.ints.count; k++) iv.push_back(a->u.ints.data[k]);
		} else if (a->kind == SK_ATTR_DIMS) {
			for (size_t k = 0; k < a->u.dims.count; k++) {
				const sk_dim &d = a->u.dims.data[k];

				if (d.symbol) {
					if (!dynamic_ok(d.symbol, fn)) return false;
					iv.push_back(-DYN - (int64_t)ops.size());
					Operand o; o.e = d.symbol;
					ops.push_back(o);
				} else {
					iv.push_back(d.value);
				}
			}
		} else {
			fail(SK_E_INVALID_ARGUMENT, "%s(): attribute '%s' must be a list of dimensions", fn, name);
			return false;
		}
		if (iv.size() > MAX_NDIM) { fail(SK_E_VALUE, "%s(): at most %d dimensions", fn, MAX_NDIM); return false; }
		int minus = 0;
		for (int64_t v : iv) {
			if (v <= -DYN) continue;
			if (v == -1 && allow_infer) { minus++; continue; }
			if (v < 0) { fail(SK_E_VALUE, "%s(): dimensions must not be negative, got %" PRId64, fn, v); return false; }
		}
		if (minus > 1) { fail(SK_E_VALUE, "%s(): at most one -1 in a shape", fn); return false; }
		return true;
	}
	bool dynamic_ok(sk_expr *s, const char *fn) const
	{
		if (s->t.ndim != 0) { fail(SK_E_VALUE, "%s(): a dynamic dimension must be a 0-d tensor", fn); return false; }
		if (s->t.dtype >= 0 && !is_int(s->t.dtype)) { fail(SK_E_TYPE, "%s(): a dynamic dimension must be an integer tensor, %s given", fn, dtname(s->t.dtype)); return false; }
		if (ops.size() >= 60) { fail(SK_E_VALUE, "%s(): too many dynamic dimensions", fn); return false; }
		return true;
	}
};

int ndim_of(const Operand &o) { return o.kind ? 0 : o.e->t.ndim; }

/* axes: absent (all), normalised, sorted and checked when the rank is known */
bool norm_axes(std::vector<int64_t> &ax, int ndim, const char *fn)
{
	if (ndim < 0) return true;
	bool seen[MAX_NDIM] = {false};

	for (int64_t &a : ax) {
		if (a < -ndim || a >= ndim) { fail(SK_E_VALUE, "%s(): axis %" PRId64 " is out of bounds for a tensor of %d dimensions", fn, a, ndim); return false; }
		if (a < 0) a += ndim;
		if (seen[a]) { fail(SK_E_VALUE, "%s(): axis %" PRId64 " is given twice", fn, a); return false; }
		seen[a] = true;
	}
	for (size_t i = 1; i < ax.size(); i++) {
		int64_t k = ax[i];
		size_t j = i;
		while (j > 0 && ax[j - 1] > k) { ax[j] = ax[j - 1]; j--; }
		ax[j] = k;
	}
	return true;
}

/* a scalar stored in a tensor of dtype dt (-1: not known yet) */
bool scalar_for_dtype(int kind, int64_t vi, int dt, const char *fn)
{
	if (kind == 3 && dt >= 0 && !is_float(dt) && !is_complex(dt)) { fail(SK_E_TYPE, "%s(): the float value does not fit a %s tensor; use cast()", fn, dtname(dt)); return false; }
	if (kind == 2 && dt >= 0 && !int_fits(dt, vi)) { fail(SK_E_VALUE, "%s(): %" PRId64 " is out of range for %s; cast() the tensor first", fn, vi, dtname(dt)); return false; }
	if (dt == SK_BOOL && kind != 1) { fail(SK_E_TYPE, "%s(): a bool tensor can only hold bool values", fn); return false; }
	return true;
}

sk_expr *leaf(sk_context *ctx, int op, const Operand *ops, size_t nops, const int64_t *iv, uint32_t niv, double fv, int dtype, int ndim, const int64_t *dims)
{
	Type t;
	sk_expr *in[64];

	t.dtype = dtype;
	t.ndim = ndim;
	for (int i = 0; i < ndim; i++) t.dims[i] = dims[i] < 0 ? -1 : dims[i];
	for (size_t i = 0; i < nops && i < 64; i++) in[i] = retain(ops[i].e);
	return expr_new(ctx, op, t, in, (uint32_t)nops, iv, niv, fv);
}

sk_status apply(Args &A, int op, sk_expr **out, size_t nout)
{
	const char *fn = op < OP_REGISTRY_COUNT ? op_names[op] : "?";
	std::vector<int64_t> iv;
	SmallVec<Operand, 8> &ops = A.ops;
	uint32_t n = (uint32_t)ops.size();
	bool present;
	sk_expr *r = nullptr;
	auto need = [&](uint32_t lo, uint32_t hi) {
		if (n < lo || n > hi) { fail(SK_E_INVALID_ARGUMENT, "%s() takes %u to %u operands, %u given", fn, lo, hi, n); return false; }
		return true;
	};
	auto tensors_only = [&](uint32_t from) {
		for (uint32_t i = from; i < n; i++) if (ops[i].kind) { fail(SK_E_TYPE, "%s(): operand %u must be a tensor, not a scalar", fn, i); return false; }
		return true;
	};

	if (nout < 1) return fail(SK_E_INVALID_ARGUMENT, "%s(): no room for the result", fn);
	if (SKOP_IS_NAMED(op)) {
		std::vector<sk_expr *> es;
		if (!tensors_only(0)) return last_status();
		for (uint32_t i = 0; i < n; i++) es.push_back(ops[i].e);
		return apply_named(A.ctx, op, es.data(), n, A.attrs, A.nattrs, out, nout);
	}
	switch (op) {
	SKOP_CASES_UNARY_FLOAT case SKOP_CONTIGUOUS: case SKOP_SHAPE_OF: case SKOP_REAL: case SKOP_IMAG:
		if (!need(1, 1)) return last_status();
		r = build(A.ctx, op, ops.data(), 1, nullptr, 0, 0, -1);
		break;
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_LESS: case SKOP_EQUAL:
	case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD: case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR:
	case SKOP_BITWISE_LEFT_SHIFT: case SKOP_BITWISE_RIGHT_SHIFT: case SKOP_COMPLEX:
		if (!need(2, 2)) return last_status();
		r = build(A.ctx, op, ops.data(), 2, nullptr, 0, 0, -1);
		break;
	case SKOP_MATMUL: {   /* the attribute precision: an sk_precision (int) or its name; absent or "default": the program's */
		const sk_attr *a = A.get("precision");
		sk_precision pr = SK_PRECISION_DEFAULT;
		int64_t iv[1];

		if (!need(2, 2)) return last_status();
		if (a && a->kind == SK_ATTR_STRING) { if (sk_precision_parse(a->u.s, &pr) != SK_OK) return last_status(); }
		else if (a && a->kind == SK_ATTR_INT && a->u.i >= 0 && a->u.i <= 3) pr = (sk_precision)a->u.i;
		else if (a) return fail(SK_E_VALUE, "matmul(): precision is 'medium', 'high', 'highest' or 'default'");
		iv[0] = pr;
		r = build(A.ctx, op, ops.data(), 2, pr ? iv : nullptr, pr ? 1 : 0, 0, -1);
		break;
	}
	case SKOP_WHERE:
		if (!need(3, 3)) return last_status();
		r = build(A.ctx, op, ops.data(), 3, nullptr, 0, 0, -1);
		break;
	case SKOP_CAST: case SKOP_BITCAST: {
		const sk_attr *a = A.get("dtype");

		if (!need(1, 1)) return last_status();
		if (!a || a->kind != SK_ATTR_DTYPE || a->u.dtype < 0 || a->u.dtype >= SK_DTYPE_COUNT) return fail(SK_E_INVALID_ARGUMENT, "%s(): attribute 'dtype' (a dtype) is required", op == SKOP_CAST ? "cast" : "bitcast");
		r = build(A.ctx, op, ops.data(), 1, nullptr, 0, 0, a->u.dtype);
		break;
	}
	case SKOP_CONCAT: {
		int64_t axis;
		int nd;

		if (!need(1, 64) || !tensors_only(0) || !A.get_int("axis", 0, &axis, fn)) return last_status();
		nd = ndim_of(ops[0]);
		if (nd == 0) return fail(SK_E_VALUE, "concat(): a 0-d tensor cannot be concatenated; reshape() it first");
		if (axis < 0 && nd >= 0) axis += nd;
		if (axis < 0 || (nd >= 0 && axis >= nd)) return fail(SK_E_VALUE, "concat(): axis is out of bounds for tensors of %d dimensions", nd);
		iv.push_back(axis);
		r = build(A.ctx, op, ops.data(), n, iv.data(), 1, 0, -1);
		break;
	}
	case SKOP_RESHAPE: case SKOP_BROADCAST_TO:
		if (!need(1, 1) || !A.get_shape("shape", iv, op == SKOP_RESHAPE, fn)) return last_status();
		r = build(A.ctx, op, ops.data(), (uint32_t)ops.size(), iv.data(), (uint32_t)iv.size(), 0, -1);
		break;
	case SKOP_PERMUTE_DIMS: {
		int nd;

		if (!need(1, 1) || !A.get_ints("axes", iv, &present, fn)) return last_status();
		if (!present) return fail(SK_E_INVALID_ARGUMENT, "permute(): attribute 'axes' is required");
		nd = ndim_of(ops[0]);
		for (int64_t &v : iv) if (nd >= 0 && v < 0 && v >= -nd) v += nd;
		r = build(A.ctx, op, ops.data(), 1, iv.data(), (uint32_t)iv.size(), 0, -1);
		break;
	}
	case SKOP_FLIP: {
		int nd;

		if (!need(1, 1) || !A.get_ints("axes", iv, &present, fn)) return last_status();
		nd = ndim_of(ops[0]);
		if (!present) {
			if (nd < 0) return fail(SK_E_VALUE, "flip(): needs a known rank to flip all axes");
			for (int i = 0; i < nd; i++) iv.push_back(i);
		} else if (!norm_axes(iv, nd, fn)) return last_status();
		r = build(A.ctx, op, ops.data(), 1, iv.data(), (uint32_t)iv.size(), 0, -1);
		break;
	}
	case SKOP_SLICE: {
		const sk_attr *st = A.get("start"), *sp = A.get("stop");
		std::vector<int64_t> steps, omit;
		bool has_steps, has_omit;
		size_t na;

		if (!need(1, 1) || !A.get_ints("step", steps, &has_steps, fn) || !A.get_ints("omit", omit, &has_omit, fn)) return last_status();
		na = st ? (st->kind == SK_ATTR_DIMS ? st->u.dims.count : st->kind == SK_ATTR_INTS ? st->u.ints.count : 0) : has_steps ? steps.size() : 0;
		if (na > MAX_NDIM) return fail(SK_E_VALUE, "slice(): more than %d ranges", MAX_NDIM);
		for (size_t i = 0; i < na; i++) {
			int64_t v[2] = { 0, 0 }, flags = i < omit.size() ? omit[i] & 3 : 0, step = i < steps.size() ? steps[i] : 1;
			const sk_attr *b[2] = { st, sp };

			for (int k = 0; k < 2; k++) {
				if (flags & (1 << k)) continue;
				if (!b[k]) { flags |= 1 << k; continue; }
				if (b[k]->kind == SK_ATTR_INTS) {
					if (i >= b[k]->u.ints.count) { flags |= 1 << k; continue; }
					v[k] = b[k]->u.ints.data[i];
				} else if (b[k]->kind == SK_ATTR_DIMS) {
					if (i >= b[k]->u.dims.count) { flags |= 1 << k; continue; }
					const sk_dim &d = b[k]->u.dims.data[i];
					if (d.symbol) {
						if (d.symbol->t.ndim != 0) return fail(SK_E_VALUE, "slice(): a dynamic start or stop must be a 0-d tensor");
						if (d.symbol->t.dtype >= 0 && !is_int(d.symbol->t.dtype)) return fail(SK_E_TYPE, "slice(): a dynamic start or stop must be an integer tensor, %s given", dtname(d.symbol->t.dtype));
						if (ops.size() >= 63) return fail(SK_E_VALUE, "slice(): too many dynamic bounds");
						flags |= (int64_t)ops.size() << (8 + 8 * k);
						Operand o; o.e = d.symbol;
						ops.push_back(o);
					} else v[k] = d.value;
				} else return fail(SK_E_INVALID_ARGUMENT, "slice(): attributes 'start' and 'stop' must be lists of dimensions");
			}
			if (step == 0) return fail(SK_E_VALUE, "slice(): the step cannot be zero");
			iv.push_back(v[0]); iv.push_back(v[1]); iv.push_back(step); iv.push_back(flags);
		}
		r = build(A.ctx, op, ops.data(), (uint32_t)ops.size(), iv.data(), (uint32_t)iv.size(), 0, -1);
		break;
	}
	case SKOP_PAD: {
		int64_t vi;
		double vd;
		int kind, dt;

		if (!need(1, 1) || !A.get_ints("widths", iv, &present, fn)) return last_status();
		if (!present || iv.size() % 2) return fail(SK_E_INVALID_ARGUMENT, "pad(): attribute 'widths' (pairs of ints) is required");
		for (int64_t v : iv) if (v < 0) return fail(SK_E_VALUE, "pad(): widths must be non-negative ints");
		kind = A.get_scalar("value", &vi, &vd);
		if (kind < 0) return fail(SK_E_INVALID_ARGUMENT, "pad(): attribute 'value' must be a bool, int or float");
		dt = ops[0].kind ? -1 : ops[0].e->t.dtype;
		if (kind && !scalar_for_dtype(kind, vi, dt, fn)) return last_status();
		iv.push_back(vi);
		r = build(A.ctx, op, ops.data(), 1, iv.data(), (uint32_t)iv.size(), vd, -1);
		break;
	}
	case SKOP_UPDATE_SLICE: {
		const sk_attr *a = A.get("start");
		sk_expr *vals = nullptr;

		if (!need(2, 2)) return last_status();
		if (!a || (a->kind != SK_ATTR_DIMS && a->kind != SK_ATTR_INTS)) return fail(SK_E_INVALID_ARGUMENT, "update_slice(): attribute 'start' (a list of dimensions) is required");
		if (ops[1].kind) {   /* a scalar is weak: it takes the dtype of the tensor and writes one element */
			int dt = ops[0].kind ? -1 : ops[0].e->t.dtype, nd = ndim_of(ops[0]);
			int64_t ones[MAX_NDIM];
			Operand c;

			if (nd < 0) return fail(SK_E_VALUE, "update_slice(): a scalar needs a tensor of known rank");
			if (!scalar_for_dtype(ops[1].kind, ops[1].i, dt, fn)) return last_status();
			c.e = constant_new(A.ctx, ops[1].kind, ops[1].i, ops[1].d, dt);
			for (int k = 0; k < nd; k++) ones[k] = 1;
			vals = build(A.ctx, SKOP_RESHAPE, &c, 1, ones, (uint32_t)nd, 0, -1);
			release(c.e);
			if (!vals) return last_status();
			ops[1] = Operand();
			ops[1].e = vals;
		}
		size_t cnt = a->kind == SK_ATTR_DIMS ? a->u.dims.count : a->u.ints.count;
		for (size_t k = 0; k < cnt && iv.size() < 2 * MAX_NDIM; k++) {
			if (a->kind == SK_ATTR_DIMS && a->u.dims.data[k].symbol) {
				sk_expr *s = a->u.dims.data[k].symbol;
				if (s->t.ndim != 0) { release(vals); return fail(SK_E_VALUE, "update_slice(): a dynamic position must be a 0-d tensor"); }
				if (s->t.dtype >= 0 && !is_int(s->t.dtype)) { release(vals); return fail(SK_E_TYPE, "update_slice(): a dynamic position must be an integer tensor"); }
				iv.push_back(0);
				iv.push_back((int64_t)ops.size());
				Operand o; o.e = s;
				ops.push_back(o);
			} else {
				int64_t v = a->kind == SK_ATTR_DIMS ? a->u.dims.data[k].value : a->u.ints.data[k];
				if (v < 0) { release(vals); return fail(SK_E_VALUE, "update_slice(): positions must not be negative"); }
				iv.push_back(v);
				iv.push_back(0);
			}
		}
		r = build(A.ctx, op, ops.data(), (uint32_t)ops.size(), iv.data(), (uint32_t)iv.size(), 0, -1);
		release(vals);
		break;
	}
	case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: {
		std::vector<int64_t> axes;
		bool keep;

		if (!need(1, 1) || !A.get_ints("axes", axes, &present, fn) || !A.get_bool("keepdims", false, &keep, fn)) return last_status();
		if (present && !norm_axes(axes, ndim_of(ops[0]), fn)) return last_status();
		iv.push_back(keep);
		iv.push_back(!present);
		iv.insert(iv.end(), axes.begin(), axes.end());
		r = build(A.ctx, op, ops.data(), 1, iv.data(), (uint32_t)iv.size(), 0, -1);
		break;
	}
	case SKOP_TAKE: case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: {
		int64_t axis;
		int nd;

		if (!need(op == SKOP_TAKE ? 2 : 3, op == SKOP_TAKE ? 2 : 3) || !A.get_int("axis", 0, &axis, fn)) return last_status();
		nd = ndim_of(ops[0]);
		if (nd > 0) {
			if (axis < -nd || axis >= nd) return fail(SK_E_VALUE, "%s(): axis %" PRId64 " is out of bounds for a tensor of %d dimensions", fn, axis, nd);
			if (axis < 0) axis += nd;
		}
		iv.push_back(axis);
		r = build(A.ctx, op, ops.data(), n, iv.data(), 1, 0, -1);
		break;
	}
	case SKOP_FULL: {
		const sk_attr *dta = A.get("dtype");
		int64_t vi;
		double vd;
		int kind, dtype;

		if (!need(0, 0) || !A.get_shape("shape", iv, false, fn)) return last_status();
		kind = A.get_scalar("value", &vi, &vd);
		if (kind <= 0) return fail(SK_E_INVALID_ARGUMENT, "full(): attribute 'value' (a bool, int or float) is required");
		dtype = dta && dta->kind == SK_ATTR_DTYPE && dta->u.dtype >= 0 ? dta->u.dtype : kind == 3 ? SK_FLOAT64 : kind == 2 ? SK_INT64 : SK_BOOL;
		if (!scalar_for_dtype(kind, vi, dtype, fn)) return last_status();
		size_t nd = iv.size();
		iv.push_back(vi);
		r = leaf(A.ctx, SKOP_FULL, ops.data(), ops.size(), iv.data(), (uint32_t)iv.size(), vd, dtype, (int)nd, iv.data());
		break;
	}
	case SKOP_ARANGE: {
		const sk_attr *dta = A.get("dtype");
		const Operand *v[3] = { nullptr, nullptr, nullptr };
		Operand dyn[3];
		size_t ndyn = 0;
		double d[3];
		int64_t l[3], len, dims[1];
		uint32_t mask = 0;
		bool is_float_ = false;
		int dtype;

		if (!need(1, 3)) return last_status();
		if (n == 1) v[1] = &ops[0];
		else { v[0] = &ops[0]; v[1] = &ops[1]; if (n == 3) v[2] = &ops[2]; }
		for (int k = 0; k < 3; k++) {
			if (!v[k]) { l[k] = k == 0 ? 0 : 1; d[k] = (double)l[k]; continue; }
			if (v[k]->kind == 2) { l[k] = v[k]->i; d[k] = (double)l[k]; }
			else if (v[k]->kind == 3) { d[k] = v[k]->d; l[k] = 0; is_float_ = true; }
			else if (v[k]->kind == 1) return fail(SK_E_TYPE, "arange(): the bounds must be int, float or 0-d integer tensors, bool given");
			else {
				const sk_expr *e = v[k]->e;
				if (e->t.ndim != 0 || (e->t.dtype >= 0 && !is_int(e->t.dtype))) return fail(SK_E_TYPE, "arange(): a dynamic bound must be a 0-d integer tensor");
				mask |= 1u << k;
				dyn[ndyn++] = *v[k];
				l[k] = 0; d[k] = 0;
			}
		}
		if (dta && dta->kind == SK_ATTR_DTYPE && dta->u.dtype >= 0) {
			dtype = dta->u.dtype;
			if (!is_int(dtype) && !is_float(dtype)) return fail(SK_E_TYPE, "arange(): the dtype must be an integer or floating point type");
			if (is_int(dtype) && is_float_) return fail(SK_E_TYPE, "arange(): the dtype cannot be an integer type when a bound is a float");
			is_float_ = is_float_ || is_float(dtype);
		} else {
			dtype = is_float_ ? SK_FLOAT64 : SK_INT64;
		}
		if (!(mask & 4) && (is_float_ ? d[2] == 0 : l[2] == 0)) return fail(SK_E_VALUE, "arange(): the step must not be zero");
		iv.assign(6, 0);
		if (mask) {
			len = -1;
			for (int k = 0; k < 3; k++) { if (is_float_) memcpy(&iv[k], &d[k], 8); else iv[k] = l[k]; }
		} else if (is_float_) {
			double cnt = ceil((d[1] - d[0]) / d[2]);
			if (!(cnt > -1e18 && cnt < 1e18)) return fail(SK_E_VALUE, "The length of the range is not finite or too large");
			len = cnt > 0 ? (int64_t)cnt : 0;
			for (int k = 0; k < 3; k++) memcpy(&iv[k], &d[k], 8);
		} else {
			if (l[2] > 0) len = l[0] < l[1] ? (int64_t)(((uint64_t)l[1] - (uint64_t)l[0] - 1) / (uint64_t)l[2]) + 1 : 0;
			else len = l[0] > l[1] ? (int64_t)(((uint64_t)l[0] - (uint64_t)l[1] - 1) / ((uint64_t)0 - (uint64_t)l[2])) + 1 : 0;
			if (len < 0) return fail(SK_E_VALUE, "The length of the range is too large");
			for (int k = 0; k < 3; k++) iv[k] = l[k];
		}
		iv[3] = is_float_;
		iv[4] = len;
		iv[5] = mask;
		dims[0] = len;
		r = leaf(A.ctx, SKOP_ARANGE, dyn, ndyn, iv.data(), 6, 0, dtype, 1, dims);
		break;
	}
	case SKOP_DIM: {
		int64_t axis;
		Type t;
		sk_expr *x;

		if (!need(1, 1) || !tensors_only(0) || !A.get_int("axis", 0, &axis, fn)) return last_status();
		x = ops[0].e;
		if (x->t.ndim >= 0 && (axis < 0 || axis >= x->t.ndim)) return fail(SK_E_VALUE, "dim(): dimension %" PRId64 " does not exist", axis);
		t.dtype = SK_INT64;
		t.ndim = 0;
		sk_expr *in[1] = { retain(x) };
		r = expr_new(A.ctx, SKOP_DIM, t, in, 1, &axis, 1, 0);
		break;
	}
	default:
		return fail(SK_E_INVALID_ARGUMENT, "Operation '%s' cannot be applied with sk_apply()%s", fn,
			op == SKOP_INPUT ? ": use sk_input()" : op == OP_TENSOR ? ": use sk_constant()" : op == SKOP_EXTERNAL ? ": use sk_external()" : "");
	}
	if (!r) return last_status();
	out[0] = r;
	return SK_OK;
}

} // namespace

extern "C" {

SK_API sk_status sk_op_lookup(sk_context *ctx, const char *name, sk_op_id *out)
{
	(void)ctx;
	for (int i = 0; i < OP_REGISTRY_COUNT; i++) if (!strcmp(op_names[i], name)) { *out = i; return SK_OK; }
	return fail(SK_E_INVALID_ARGUMENT, "Unknown operation '%s'", name);
}

SK_API sk_status sk_apply(sk_context *ctx, sk_op_id op, const sk_operand *operands, size_t noperands, const sk_attr *attrs, size_t nattrs, sk_expr **out, size_t nout)
{
	Args A;
	sk_status st;

	if (!ctx || (noperands && !operands) || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_apply(): NULL argument");
	if (op < 0 || op >= OP_REGISTRY_COUNT) return fail(SK_E_INVALID_ARGUMENT, "sk_apply(): unknown operation %d", (int)op);
	if (noperands > 64) return fail(SK_E_VALUE, "%s(): at most 64 operands", op_names[op]);
	A.ctx = ctx;
	A.attrs = attrs;
	A.nattrs = nattrs;
	for (size_t i = 0; i < noperands; i++) {
		Operand o;

		switch (operands[i].kind) {
		case SK_OPERAND_EXPR:
			if (!operands[i].u.expr) return fail(SK_E_INVALID_ARGUMENT, "sk_apply(): operand %zu is NULL", i);
			o.e = operands[i].u.expr;
			break;
		case SK_OPERAND_TENSOR: {
			sk_expr *t = tensor_new(ctx, operands[i].u.tensor);
			if (!t) { st = last_status(); goto fail_tensors; }
			A.made.push_back(t);
			o.e = t;
			break;
		}
		case SK_OPERAND_INT: o.kind = 2; o.i = operands[i].u.i; o.d = (double)o.i; break;
		case SK_OPERAND_FLOAT: o.kind = 3; o.d = operands[i].u.f; o.i = o.d >= -9.2e18 && o.d <= 9.2e18 ? (int64_t)o.d : 0; break;
		case SK_OPERAND_BOOL: o.kind = 1; o.i = operands[i].u.b; o.d = o.i; break;
		default: return fail(SK_E_INVALID_ARGUMENT, "sk_apply(): operand %zu has an unknown kind", i);
		}
		A.ops.push_back(o);
	}
	st = apply(A, op, out, nout);
	if (st == SK_OK) {
		for (sk_expr *t : A.made) release(t);   /* the result holds them */
		return SK_OK;
	}
fail_tensors:
	for (sk_expr *t : A.made) { t->tensor = nullptr; release(t); }   /* the caller keeps its tensors */
	return st;
}

SK_API sk_status sk_input(sk_context *ctx, const char *name, sk_dtype dtype, int32_t ndim, const sk_dim *dims, sk_expr **out)
{
	Type t;
	sk_expr *x;
	bool named = false;

	if (!ctx || !name || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_input(): NULL argument");
	if (!*name) return fail(SK_E_INVALID_ARGUMENT, "An input needs a name");
	if (ndim > MAX_NDIM) return fail(SK_E_VALUE, "An input has at most %d dimensions", MAX_NDIM);
	if (dtype < SK_DTYPE_UNKNOWN || dtype >= SK_DTYPE_COUNT) return fail(SK_E_INVALID_ARGUMENT, "sk_input(): not a dtype");
	t.dtype = dtype;
	t.ndim = ndim < 0 ? -1 : ndim;
	for (int i = 0; i < t.ndim; i++) { t.dims[i] = dims[i].value < 0 ? -1 : dims[i].value; if (dims[i].name && *dims[i].name) named = true; }
	x = expr_new(ctx, SKOP_INPUT, t, nullptr, 0, nullptr, 0, 0);
	x->name = dupstr(name);
	if (named) {
		x->dim_names = (char **)calloc((size_t)t.ndim, sizeof(char *));
		for (int i = 0; i < t.ndim; i++) if (dims[i].name && *dims[i].name) x->dim_names[i] = dupstr(dims[i].name);
	}
	*out = x;
	return SK_OK;
}

SK_API sk_status sk_constant(sk_context *ctx, DLManagedTensorVersioned *tensor, sk_expr **out)
{
	if (!ctx || !tensor || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_constant(): NULL argument");
	*out = tensor_new(ctx, tensor);
	if (!*out) return last_status();
	{   /* memory of a file libskein mapped (a loaded weight handed back by a binding): that file is its origin */
		std::string path;
		uint64_t off;
		if (tensor->dl_tensor.data && mapped_origin((const uint8_t *)tensor->dl_tensor.data + tensor->dl_tensor.byte_offset, path, off)) { (*out)->origin_path = dupstr(path.c_str()); (*out)->origin_off = off; }
	}
	return SK_OK;
}

SK_API sk_status sk_constant_file(sk_context *ctx, DLManagedTensorVersioned *tensor, const char *path, uint64_t offset, sk_expr **out)
{
	sk_status st = sk_constant(ctx, tensor, out);

	if (st == SK_OK && path) { free((*out)->origin_path); (*out)->origin_path = dupstr(path); (*out)->origin_off = offset; }
	return st;
}

static sk_status make_external(sk_context *ctx, const sk_external_def *def, sk_decompose_fn decompose, const sk_operand *operands, size_t n, sk_expr **out, size_t nout)
{
	std::vector<sk_expr *> ops;
	std::shared_ptr<Ext> ext;
	sk_expr *node;
	Type t;

	if (!ctx || !def || !def->name || (n && !operands) || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_external(): NULL argument");
	if (nout < def->noutputs) return fail(SK_E_INVALID_ARGUMENT, "sk_external(): no room for the %zu outputs", def->noutputs);
	for (size_t i = 0; i < n; i++) {
		if (operands[i].kind == SK_OPERAND_EXPR && operands[i].u.expr) ops.push_back(retain(operands[i].u.expr));
		else if (operands[i].kind == SK_OPERAND_TENSOR) {
			sk_expr *x = tensor_new(ctx, operands[i].u.tensor);
			if (!x) { for (sk_expr *o : ops) release(o); return last_status(); }
			ops.push_back(x);
		} else {
			for (sk_expr *o : ops) release(o);
			return fail(SK_E_TYPE, "An operand of '%s' must be a tensor or an expression", def->name);
		}
	}
	ext = std::make_shared<Ext>();
	ext->name = def->name;
	ext->key = def->key ? def->key : def->name;
	ext->attrs.copy_from(def->attrs, def->nattrs);
	for (size_t k = 0; k < def->noutputs; k++) {
		Type o;
		o.dtype = def->output_dtypes ? def->output_dtypes[k] : -1;
		o.ndim = def->output_ndims ? def->output_ndims[k] : -1;
		if (o.ndim > MAX_NDIM) o.ndim = -1;
		for (int i = 0; i < o.ndim; i++) o.dims[i] = def->output_dims && def->output_dims[k] && def->output_dims[k][i] >= 0 ? def->output_dims[k][i] : -1;
		ext->outputs.push_back(o);
	}
	ext->decompose = decompose;
	ext->user_data = def->user_data;
	ext->free_user_data = def->free_user_data;
	ext->ctx = ctx;
	node = expr_new(ctx, SKOP_EXTERNAL, t, ops.data(), (uint32_t)ops.size(), nullptr, 0, 0);
	node->ext = ext;
	for (size_t k = 0; k < def->noutputs; k++) {
		int64_t iv = (int64_t)k;
		sk_expr *in[1] = { retain(node) };
		out[k] = expr_new(ctx, SKOP_RESULT, ext->outputs[k], in, 1, &iv, 1, 0);
	}
	release(node);
	return SK_OK;
}

SK_API sk_status sk_external(sk_context *ctx, const sk_external_def *def, const sk_operand *operands, size_t n, sk_expr **out, size_t nout)
{
	return make_external(ctx, def, nullptr, operands, n, out, nout);
}

SK_API void sk_expr_retain(sk_expr *e) { if (e) retain(e); }
SK_API void sk_expr_set_binding_data(sk_expr *e, void *data) { e->binding = data; }
SK_API void *sk_expr_binding_data(const sk_expr *e) { return e->binding; }
SK_API void sk_expr_release(sk_expr *e) { release(e); }

SK_API sk_status sk_expr_dim(const sk_expr *e, int32_t axis, sk_expr **out)
{
	Type t;
	int64_t iv = axis;

	if (!e || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_dim(): NULL argument");
	if (e->t.ndim < 0) return fail(SK_E_STATE, "The rank of this Expression is unknown");
	if (axis < 0 || axis >= e->t.ndim) return fail(SK_E_VALUE, "Dimension %d does not exist", (int)axis);
	t.dtype = SK_INT64;
	t.ndim = 0;
	sk_expr *in[1] = { retain(const_cast<sk_expr *>(e)) };
	*out = expr_new(e->ctx, SKOP_DIM, t, in, 1, &iv, 1, 0);
	return SK_OK;
}

SK_API sk_status sk_expr_scalar(sk_context *ctx, const sk_operand *v, sk_expr **out)
{
	if (!ctx || !v || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_scalar(): NULL argument");
	switch (v->kind) {
	case SK_OPERAND_INT: *out = constant_new(ctx, 2, v->u.i, (double)v->u.i, -1); break;
	case SK_OPERAND_FLOAT: *out = constant_new(ctx, 3, 0, v->u.f, -1); break;
	case SK_OPERAND_BOOL: *out = constant_new(ctx, 1, v->u.b, v->u.b, -1); break;
	default: return fail(SK_E_TYPE, "sk_expr_scalar(): an int, a float or a bool");
	}
	return *out ? SK_OK : last_status();
}

/* the node a "result" expression stands for, and the number of results of a node (one, unless it is an external node or a named one of several) */
static const sk_expr *owner_of(const sk_expr *e) { return e->op == SKOP_RESULT && e->n == 1 ? e->in[0] : e; }
static size_t results_of(const sk_expr *x) { return x->ext && (x->op == SKOP_EXTERNAL || SKOP_IS_NAMED(x->op)) ? x->ext->outputs.size() : 1; }

SK_API sk_status sk_expr_results(const sk_expr *e, size_t *n)
{
	if (!e || !n) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_results(): NULL argument");
	*n = results_of(owner_of(e));
	return SK_OK;
}

SK_API sk_status sk_expr_result(const sk_expr *e, size_t k, sk_expr **out)
{
	if (!e || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_result(): NULL argument");
	const sk_expr *x = owner_of(e);
	size_t n = results_of(x);
	if (k >= n) return fail(SK_E_VALUE, "Result %zu does not exist: the operation has %zu", k, n);
	if (x != e ? (size_t)e->iv[0] == k : x->op != SKOP_EXTERNAL && n == 1) { *out = retain(const_cast<sk_expr *>(e)); return SK_OK; }
	{   /* the result asked for before, while it lives (taken only if it is not being released) */
		std::lock_guard<std::mutex> l(results_mu());
		if (x->results && k < x->results->size() && (*x->results)[k]) {
			sk_expr *r = (*x->results)[k];
			uint32_t c = r->rc.load();
			while (c && !r->rc.compare_exchange_weak(c, c + 1)) {}
			if (c) { *out = r; return SK_OK; }
		}
	}
	int64_t iv = (int64_t)k;
	sk_expr *in[1] = { retain(const_cast<sk_expr *>(x)) };
	*out = expr_new(x->ctx, SKOP_RESULT, x->ext->outputs[k], in, 1, &iv, 1, 0);
	return SK_OK;
}

}

sk_status sk::external_decomposable(sk_context *ctx, const sk_external_def *def, sk_decompose_fn decompose, const sk_operand *operands, size_t n, sk_expr **out, size_t nout)
{
	return make_external(ctx, def, decompose, operands, n, out, nout);
}

/* ---- introspection ---- */

namespace {

void add_int(AttrList &l, const char *name, int64_t v) { sk_attr a{}; a.name = name; a.kind = SK_ATTR_INT; a.u.i = v; l.add(a); }
void add_bool(AttrList &l, const char *name, bool v) { sk_attr a{}; a.name = name; a.kind = SK_ATTR_BOOL; a.u.b = v; l.add(a); }
void add_float(AttrList &l, const char *name, double v) { sk_attr a{}; a.name = name; a.kind = SK_ATTR_FLOAT; a.u.f = v; l.add(a); }
void add_ints(AttrList &l, const char *name, const int64_t *v, size_t n) { sk_attr a{}; a.name = name; a.kind = SK_ATTR_INTS; a.u.ints.data = v; a.u.ints.count = n; l.add(a); }
void add_value(AttrList &l, const char *name, int dtype, int64_t i, double d)
{
	if (dtype >= 0 && (is_float(dtype) || is_complex(dtype))) add_float(l, name, d);
	else if (dtype == SK_BOOL) add_bool(l, name, i != 0);
	else add_int(l, name, i);
}
/* DIMS whose dynamic entries point at the operands that hold them (borrowed); AttrList::add() drops symbols, so they are set after */
void add_dims(AttrList &l, const char *name, const std::vector<sk_dim> &d)
{
	sk_attr a{};
	a.name = name; a.kind = SK_ATTR_DIMS; a.u.dims.data = d.data(); a.u.dims.count = d.size();
	l.add(a);
	sk_dim *mine = const_cast<sk_dim *>(l.v.back().u.dims.data);
	for (size_t i = 0; i < d.size(); i++) mine[i].symbol = d[i].symbol;
}
sk_dim dim_of_code(const sk_expr *x, int64_t v)
{
	sk_dim d{};
	if (v <= -DYN) { d.value = -1; d.symbol = x->in[-v - DYN]; }
	else d.value = v;
	return d;
}

AttrList *make_attrs(const sk_expr *x)
{
	AttrList *l = new AttrList;
	const int64_t *iv = x->iv.data();
	uint32_t niv = (uint32_t)x->iv.size();
	std::vector<sk_dim> d;

	switch (x->op) {
	case SKOP_RESHAPE: case SKOP_BROADCAST_TO:
		for (uint32_t i = 0; i < niv; i++) d.push_back(dim_of_code(x, iv[i]));
		add_dims(*l, "shape", d);
		break;
	case SKOP_PERMUTE_DIMS: case SKOP_FLIP: add_ints(*l, "axes", iv, niv); break;
	case SKOP_SLICE: {
		std::vector<sk_dim> st, sp;
		std::vector<int64_t> steps, omit;
		for (uint32_t i = 0; i < niv / 4; i++) {
			int64_t f = iv[4 * i + 3];
			for (int k = 0; k < 2; k++) {
				sk_dim e{};
				int dyn = (int)((f >> (8 + 8 * k)) & 0xff);
				if (dyn) { e.value = -1; e.symbol = x->in[dyn]; } else e.value = iv[4 * i + k];
				(k ? sp : st).push_back(e);
			}
			steps.push_back(iv[4 * i + 2]);
			omit.push_back(f & 3);
		}
		add_dims(*l, "start", st);
		add_dims(*l, "stop", sp);
		add_ints(*l, "step", steps.data(), steps.size());
		add_ints(*l, "omit", omit.data(), omit.size());
		break;
	}
	case SKOP_PAD:
		add_ints(*l, "widths", iv, niv - 1);
		add_value(*l, "value", x->t.dtype, iv[niv - 1], x->fv);
		break;
	case SKOP_UPDATE_SLICE:
		for (uint32_t i = 0; i < niv / 2; i++) {
			sk_dim e{};
			if (iv[2 * i + 1]) { e.value = -1; e.symbol = x->in[iv[2 * i + 1]]; } else e.value = iv[2 * i];
			d.push_back(e);
		}
		add_dims(*l, "start", d);
		break;
	case SKOP_SUM: case SKOP_MAX: case SKOP_PROD:
		if (!iv[1]) add_ints(*l, "axes", iv + 2, niv - 2);
		add_bool(*l, "keepdims", iv[0] != 0);
		break;
	case SKOP_TAKE: case SKOP_DIM: case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: case SKOP_CONCAT: add_int(*l, "axis", iv[0]); break;
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES:
		add_int(*l, "k", iv[0]); add_int(*l, "axis", iv[1]); add_bool(*l, "largest", iv[2] != 0);
		break;
	case SKOP_CAST: case SKOP_BITCAST: { sk_attr a{}; a.name = "dtype"; a.kind = SK_ATTR_DTYPE; a.u.dtype = (sk_dtype)x->t.dtype; l->add(a); break; }
	case SKOP_FULL:
		for (uint32_t i = 0; i + 1 < niv; i++) d.push_back(dim_of_code(x, iv[i]));
		add_dims(*l, "shape", d);
		add_value(*l, "value", x->t.dtype, iv[niv - 1], x->fv);
		break;
	case SKOP_ARANGE: {
		const char *names[3] = { "start", "stop", "step" };
		uint32_t next = 0;
		for (int k = 0; k < 3; k++) {
			if (iv[5] & (1 << k)) { std::vector<sk_dim> one(1); one[0].value = -1; one[0].symbol = x->in[next++]; add_dims(*l, names[k], one); }
			else if (iv[3]) { double v; memcpy(&v, &iv[k], 8); add_float(*l, names[k], v); }
			else add_int(*l, names[k], iv[k]);
		}
		break;
	}
	case SKOP_CONSTANT:
		if (iv[1] == 0) add_bool(*l, "value", iv[0] != 0);
		else if (iv[1] == 1) add_int(*l, "value", iv[0]);
		else add_float(*l, "value", x->fv);
		break;
	case SKOP_RESULT: add_int(*l, "index", iv[0]); break;
	default: if (x->ext) for (const sk_attr &a : x->ext->attrs.v) l->add(a); break;   /* external nodes and the named operations */
	}
	return l;
}

size_t attr_count(const sk_expr *x)
{
	switch (x->op) {
	case SKOP_SLICE: return 4;
	case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES: case SKOP_ARANGE: return 3;
	case SKOP_PAD: case SKOP_FULL: return 2;
	case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: return x->iv[1] ? 1 : 2;
	case SKOP_RESHAPE: case SKOP_BROADCAST_TO: case SKOP_PERMUTE_DIMS: case SKOP_FLIP: case SKOP_UPDATE_SLICE: case SKOP_TAKE: case SKOP_DIM:
	case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: case SKOP_CONCAT: case SKOP_CAST: case SKOP_BITCAST: case SKOP_CONSTANT: case SKOP_RESULT: return 1;
	}
	return x->ext ? x->ext->attrs.v.size() : 0;
}

/* built on first use; two threads may race to build it: one wins, the other's copy is dropped */
template <typename T> T *lazy(std::atomic<T *> &slot, T *(*make)(const sk_expr *), void (*drop)(T *), const sk_expr *x)
{
	T *cur = slot.load(std::memory_order_acquire);
	if (cur) return cur;
	T *made = make(x);
	if (slot.compare_exchange_strong(cur, made, std::memory_order_acq_rel)) return made;
	drop(made);
	return cur;
}

sk_dim *make_dims(const sk_expr *x)
{
	sk_dim *d = new sk_dim[x->t.ndim];
	for (int i = 0; i < x->t.ndim; i++) { d[i].value = x->t.dims[i]; d[i].symbol = nullptr; d[i].name = x->dim_names ? x->dim_names[i] : nullptr; }
	return d;
}
void drop_dims(sk_dim *d) { delete[] d; }
void drop_attrs(AttrList *l) { delete l; }

} // namespace

extern "C" {

SK_API sk_status sk_expr_get_info(const sk_expr *e, sk_expr_info *out)
{
	sk_expr *x = const_cast<sk_expr *>(e);

	if (!e || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_get_info(): NULL argument");
	memset(out, 0, sizeof *out);
	out->op = x->op;
	out->op_name = op_names[x->op];
	out->name = x->name ? x->name : x->ext ? x->ext->name.c_str() : nullptr;
	out->dtype = (sk_dtype)x->t.dtype;
	out->ndim = x->t.ndim;
	out->dims = x->t.ndim > 0 ? lazy<sk_dim>(x->info_dims, make_dims, drop_dims, x) : nullptr;
	out->noperands = x->n;
	out->nattrs = attr_count(x);
	out->effect = SK_EFFECT_PURE;
	out->structural_hash = 0;
	out->decomposable = SKOP_IS_NAMED(x->op) || (x->ext && x->ext->decompose);
	out->tensor = x->tensor;
	return SK_OK;
}

SK_API sk_status sk_expr_operand(const sk_expr *e, size_t index, sk_operand *out)
{
	if (!e || !out || index >= e->n) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_operand(): no operand %zu", index);
	out->kind = SK_OPERAND_EXPR;
	out->u.expr = e->in[index];
	return SK_OK;
}

SK_API sk_status sk_expr_attr(const sk_expr *e, size_t index, sk_attr *out)
{
	AttrList *l;

	if (!e || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_attr(): NULL argument");
	l = lazy<AttrList>(const_cast<sk_expr *>(e)->info_attrs, make_attrs, drop_attrs, e);
	if (index >= l->v.size()) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_attr(): no attribute %zu", index);
	*out = l->v[index];
	return SK_OK;
}

}
