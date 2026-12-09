// SPDX-License-Identifier: MIT OR Apache-2.0
/* Tensor parallelism (tp round 3): one graph over a group of k devices, each device computing a part of every large product.
 *
 * The partitioner gives every value of the graph a layout over the group: whole (every device has all of it), split (device d has a
 * contiguous block of one axis, blocks in device order, sizes per device: uneven splits are allowed) or partial (every device has a
 * full-shape value; the value is their sum: what a product over a split contraction axis leaves). Captured tensors read by products are
 * split where the rules want them split (a view of the tensor's rows when the block is contiguous, else a copy of the block); a product
 * of a whole activation and a weight split on its output axis is split (Megatron's column split), one of a split activation and a weight
 * split on the contraction axis is partial (the row split). A partial value becomes whole by an all-reduce at the first operation that
 * cannot read it partial, a split one by an all-gather. Each device's part of the graph is a graph of its own (a shard graph) on that
 * device; the collectives are host callbacks in it (the generic path: correct on every backend, a host round trip each), which meet in
 * a rendezvous: the partial sums are added in Float32 in device order (0 + 1 + ... + k-1) whatever the dtype, so every device gets the
 * same bits and the result does not depend on which device arrived first. A device that never arrives fails the run after the group's
 * timeout (option tp_timeout_ms, default 60000): no device waits for ever.
 *
 * Asked for by the placement option "tensor" with the devices of the group (a device may be listed more than once: k parts on one
 * device, for tests): sk_run() runs the shard graphs, rank 0's on the calling thread (its job is the caller's), the others on threads of
 * their own. The graph's outputs are whole on every device; rank 0's are returned.
 */
#include "graph.h"
#include <condition_variable>
#include <thread>
#include <chrono>
#include <cstring>

namespace sk {

namespace {

enum { L_WHOLE = 0, L_SPLIT = 1, L_PARTIAL = 2 };

struct Lay {
	int kind = L_WHOLE;
	int axis = -1;
	std::vector<int64_t> sizes;   /* split: per device, along axis */
	bool same(const Lay &o) const { return kind == o.kind && axis == o.axis && sizes == o.sizes; }
};

/* ---- the host collectives ---- */

struct HostT {
	DLManagedTensorVersioned m;
	int64_t shape[MAX_NDIM];
	void *data;
};
void hostt_free(DLManagedTensorVersioned *m) { HostT *h = (HostT *)m->manager_ctx; free(h->data); delete h; }
DLManagedTensorVersioned *host_tensor(DLDataType dt, int ndim, const int64_t *shape, size_t bytes)
{
	HostT *h = new HostT();
	h->data = malloc(bytes ? bytes : 1);
	memset(&h->m, 0, sizeof h->m);
	h->m.version.major = DLPACK_MAJOR_VERSION; h->m.version.minor = DLPACK_MINOR_VERSION;
	h->m.manager_ctx = h; h->m.deleter = hostt_free;
	for (int a = 0; a < ndim; a++) h->shape[a] = shape[a];
	h->m.dl_tensor.data = h->data; h->m.dl_tensor.device = { kDLCPU, 0 };
	h->m.dl_tensor.ndim = ndim; h->m.dl_tensor.shape = h->shape; h->m.dl_tensor.dtype = dt;
	return &h->m;
}
bool compact(const DLTensor &t)
{
	if (!t.strides) return true;
	int64_t acc = 1;
	for (int a = t.ndim - 1; a >= 0; a--) { if (t.shape[a] != 1 && t.strides[a] != acc) return false; acc *= t.shape[a]; }
	return true;
}
int64_t numel(const DLTensor &t) { int64_t n = 1; for (int a = 0; a < t.ndim; a++) n *= t.shape[a]; return n; }

struct Group;
struct Point {
	int kind = 0;   /* 0 all-reduce (the sum), 1 all-gather along axis */
	int axis = 0;
	std::string what;
	uint64_t gen = 0;
	int arrived = 0;
	std::vector<const DLManagedTensorVersioned *> in;
	DLManagedTensorVersioned *out = nullptr;   /* the result (owned), each device takes a copy */
	int taken = 0;
};

struct Group {
	int k = 0;
	int64_t timeout_ms = 60000;
	int late_rank = -1;   /* (option tp_test_late_rank: a test makes that device arrive after the timeout) */
	std::mutex mu;
	std::condition_variable cv;
	uint64_t gen = 0;     /* the run in progress */
	bool failed = false;
	std::string why;
	std::vector<Point> points;
	void fail_all(const std::string &m) { if (!failed) { failed = true; why = m; } cv.notify_all(); }
};

struct CbData { std::shared_ptr<Group> g; int point = 0; int rank = 0; };
void cb_free(void *p) { delete (CbData *)p; }

/* the result of point p from the k devices' values (in rank order); false: why says why */
bool combine(Point &p, int k, std::string &why)
{
	const DLTensor &t0 = p.in[0]->dl_tensor;
	sk_dtype dt;
	if (sk_dtype_from_dlpack(t0.dtype, &dt) != SK_OK) { why = "a dtype without a code"; return false; }
	for (int r = 0; r < k; r++) if (!compact(p.in[r]->dl_tensor) || !device_is_host(p.in[r]->dl_tensor.device)) { why = "a value not in host memory as a dense array"; return false; }
	if (p.kind == 0) {
		int64_t n = numel(t0);
		for (int r = 1; r < k; r++) if (numel(p.in[r]->dl_tensor) != n || memcmp(&p.in[r]->dl_tensor.dtype, &t0.dtype, sizeof t0.dtype)) { why = "partial values of different shapes"; return false; }
		std::vector<float> acc((size_t)n), tmp((size_t)n);
		/* (the partial sums in Float32, added in device order, whatever their dtype: every device gets these bits) */
		sk_convert(dt, (const uint8_t *)t0.data + t0.byte_offset, 1, SK_FLOAT32, acc.data(), 1, n);
		for (int r = 1; r < k; r++) {
			const DLTensor &t = p.in[r]->dl_tensor;
			sk_convert(dt, (const uint8_t *)t.data + t.byte_offset, 1, SK_FLOAT32, tmp.data(), 1, n);
			for (int64_t i = 0; i < n; i++) acc[(size_t)i] += tmp[(size_t)i];
		}
		p.out = host_tensor(t0.dtype, t0.ndim, t0.shape, (size_t)sk_dtype_bytes(dt, n));
		sk_convert(SK_FLOAT32, acc.data(), 1, dt, p.out->dl_tensor.data, 1, n);
		return true;
	}
	/* all-gather along axis: the blocks in rank order */
	int ax = p.axis, nd = t0.ndim;
	if (ax < 0 || ax >= nd) { why = "an axis out of range"; return false; }
	int64_t shape[MAX_NDIM], outer = 1, inner = 1;
	for (int a = 0; a < nd; a++) shape[a] = t0.shape[a];
	for (int a = 0; a < ax; a++) outer *= t0.shape[a];
	for (int a = ax + 1; a < nd; a++) inner *= t0.shape[a];
	shape[ax] = 0;
	for (int r = 0; r < k; r++) {
		const DLTensor &t = p.in[r]->dl_tensor;
		if (t.ndim != nd) { why = "blocks of different ranks"; return false; }
		for (int a = 0; a < nd; a++) if (a != ax && t.shape[a] != t0.shape[a]) { why = "blocks of different shapes"; return false; }
		shape[ax] += t.shape[ax];
	}
	int64_t total = outer * shape[ax] * inner;
	p.out = host_tensor(t0.dtype, nd, shape, (size_t)sk_dtype_bytes(dt, total));
	uint8_t *o = (uint8_t *)p.out->dl_tensor.data;
	size_t off = 0;
	for (int64_t q = 0; q < outer; q++)
		for (int r = 0; r < k; r++) {
			const DLTensor &t = p.in[r]->dl_tensor;
			size_t b = (size_t)sk_dtype_bytes(dt, t.shape[ax] * inner);
			memcpy(o + off, (const uint8_t *)t.data + t.byte_offset + (size_t)q * b, b);
			off += b;
		}
	return true;
}

sk_status collective(void *ud, const DLManagedTensorVersioned *const *in, size_t nin, DLManagedTensorVersioned **out, size_t nout)
{
	CbData &c = *(CbData *)ud;
	Group &g = *c.g;
	if (nin != 1 || nout != 1) return fail(SK_E_INTERNAL, "tensor-parallel collective: %zu values in, %zu out", nin, nout);
	if (c.rank == g.late_rank) std::this_thread::sleep_for(std::chrono::milliseconds(3 * g.timeout_ms));
	std::unique_lock<std::mutex> l(g.mu);
	if (g.failed) return fail(SK_E_BACKEND, "tensor-parallel run failed: %s", g.why.c_str());
	Point &p = g.points[(size_t)c.point];
	if (p.gen != g.gen) { p.gen = g.gen; p.arrived = 0; p.taken = 0; p.in.assign((size_t)g.k, nullptr); if (p.out) { p.out->deleter(p.out); p.out = nullptr; } }
	p.in[(size_t)c.rank] = in[0];
	if (++p.arrived == g.k) {
		std::string why;
		if (!combine(p, g.k, why)) { g.fail_all("the " + p.what + ": " + why); return fail(SK_E_BACKEND, "tensor-parallel %s: %s", p.what.c_str(), why.c_str()); }
		g.cv.notify_all();
	} else {
		uint64_t gen = g.gen;
		bool done = g.cv.wait_for(l, std::chrono::milliseconds(g.timeout_ms), [&] { return g.failed || (p.gen == gen && p.out); });
		if (!done) {
			std::string missing;
			for (int r = 0; r < g.k; r++) if (!p.in[(size_t)r]) missing += (missing.empty() ? "" : ", ") + std::to_string(r);
			char m[512];
			snprintf(m, sizeof m, "device %d waited %lld ms at the %s for device%s %s, which never arrived (option tp_timeout_ms)", c.rank, (long long)g.timeout_ms, p.what.c_str(),
				missing.find(',') != std::string::npos ? "s" : "", missing.c_str());
			g.fail_all(m);
			return fail(SK_E_DEVICE, "tensor-parallel run failed: %s", m);
		}
		if (g.failed) return fail(SK_E_BACKEND, "tensor-parallel run failed: %s", g.why.c_str());
	}
	const DLTensor &r = p.out->dl_tensor;
	sk_dtype dt;
	sk_dtype_from_dlpack(r.dtype, &dt);
	size_t bytes = (size_t)sk_dtype_bytes(dt, numel(r));
	out[0] = host_tensor(r.dtype, r.ndim, r.shape, bytes);
	memcpy(out[0]->dl_tensor.data, r.data, bytes);
	p.in[(size_t)c.rank] = nullptr;   /* (borrowed for the call only) */
	if (++p.taken == g.k) { p.out->deleter(p.out); p.out = nullptr; p.in.assign((size_t)g.k, nullptr); }
	return SK_OK;
}

/* ---- the partitioner ---- */

struct Val {
	Lay lay;
	std::vector<sk_expr *> x;      /* per device (owned) */
	std::vector<sk_expr *> whole;  /* per device, the whole value once asked for (owned) */
};

struct Part {
	sk_context *ctx = nullptr;
	int k = 0;
	std::shared_ptr<Group> grp;
	std::unordered_map<const sk_expr *, Val> v;
	std::string err;
	int nreduce = 0, ngather = 0;

	~Part() { for (auto &e : v) { for (sk_expr *x : e.second.x) if (x) release(x); for (sk_expr *x : e.second.whole) if (x) release(x); } }

	static bool is_leaf(const sk_expr *e) { return e->op == OP_TENSOR || e->op == SKOP_INPUT || e->op == SKOP_CONSTANT; }
	/* a captured tensor read through casts, permutes and static reshapes only: split by splitting the tensor */
	static bool const_chain(const sk_expr *e)
	{
		while (e->op == SKOP_CAST || e->op == SKOP_PERMUTE_DIMS || (e->op == SKOP_RESHAPE && e->n == 1)) e = e->in[0];
		return e->op == OP_TENSOR;
	}
	static std::vector<int64_t> even(int64_t n, int k, int64_t unit)
	{
		std::vector<int64_t> s((size_t)k, 0);
		int64_t units = n / unit;
		for (int d = 0; d < k; d++) s[(size_t)d] = (units / k + (d < units % k ? 1 : 0)) * unit;
		s[(size_t)k - 1] += n - units * unit;   /* (a remainder below the unit: the last device) */
		return s;
	}
	/* the unit a weight's output axis is split at: the largest power of two up to 128 that divides it and leaves every device a block */
	static int64_t unit_of(int64_t n, int k)
	{
		int64_t u = 128;
		while (u > 1 && (n % u || n / u < k)) u /= 2;
		return u;
	}

	sk_expr *mk(int op, std::initializer_list<sk_expr *> ops, const int64_t *iv, uint32_t niv, double fv = 0, int adt = -1)
	{
		std::vector<Operand> o;
		for (sk_expr *e : ops) { Operand q; q.e = e; o.push_back(q); }
		sk_expr *r = build(ctx, op, o.data(), (uint32_t)o.size(), iv, niv, fv, adt);
		if (!r && err.empty()) err = last_error()->message;
		return r;
	}
	/* x's block [off, off + size) of axis (a slice: each device takes its block of a whole value) */
	sk_expr *slice(sk_expr *x, int axis, int64_t off, int64_t size)
	{
		std::vector<int64_t> iv;
		for (int a = 0; a < axis; a++) { iv.push_back(0); iv.push_back(0); iv.push_back(1); iv.push_back(3); }
		iv.push_back(off); iv.push_back(off + size); iv.push_back(1); iv.push_back(0);
		return mk(SKOP_SLICE, { x }, iv.data(), (uint32_t)iv.size());
	}
	/* a host tensor's block: a view of its rows (axis 0 of a dense tensor), else a copy of the block */
	sk_expr *tensor_block(sk_expr *t, int axis, int64_t off, int64_t size)
	{
		const DLTensor &s = t->tensor->dl_tensor;
		sk_dtype dt;
		sk_dtype_info di;
		if (!device_is_host(s.device) || !compact(s) || sk_dtype_from_dlpack(s.dtype, &dt) != SK_OK || sk_dtype_describe(dt, &di) != SK_OK) return nullptr;
		int64_t outer = 1, inner = 1;
		for (int a = 0; a < axis; a++) outer *= s.shape[a];
		for (int a = axis + 1; a < s.ndim; a++) inner *= s.shape[a];
		if (di.block_elems && ((off * inner) % (int64_t)di.block_elems || (size * inner) % (int64_t)di.block_elems)) return nullptr;   /* (whole blocks of a block-quantised format only) */
		int64_t shape[MAX_NDIM];
		for (int a = 0; a < s.ndim; a++) shape[a] = s.shape[a];
		shape[axis] = size;
		size_t row = (size_t)sk_dtype_bytes(dt, s.shape[axis] * inner), blk = (size_t)sk_dtype_bytes(dt, size * inner), at = (size_t)sk_dtype_bytes(dt, off * inner);
		DLManagedTensorVersioned *m = host_tensor(s.dtype, s.ndim, shape, (size_t)outer * blk);
		const uint8_t *src = (const uint8_t *)s.data + s.byte_offset;
		for (int64_t q = 0; q < outer; q++) memcpy((uint8_t *)m->dl_tensor.data + (size_t)q * blk, src + (size_t)q * row + at, blk);
		m->flags = DLPACK_FLAG_BITMASK_READ_ONLY;
		return tensor_new(ctx, m);
	}
	/* a const chain split on axis: the tensor split where the chain says, the chain made again over each block */
	bool split_const(sk_expr *e, int axis, const std::vector<int64_t> &sizes, std::vector<sk_expr *> &out)
	{
		if (e->op == OP_TENSOR) {
			int64_t off = 0;
			for (int d = 0; d < k; d++) {
				sk_expr *b = tensor_block(e, axis, off, sizes[(size_t)d]);
				if (!b) { for (sk_expr *x : out) release(x); out.clear(); return false; }
				out.push_back(b);
				off += sizes[(size_t)d];
			}
			return true;
		}
		int ia = axis;
		if (e->op == SKOP_PERMUTE_DIMS) ia = (int)e->iv[(size_t)axis];
		else if (e->op == SKOP_RESHAPE) {   /* only a reshape that keeps the axis (the same dimensions before it and from it on) */
			const Type &a = e->in[0]->t, &b = e->t;
			if (a.ndim != b.ndim) return false;
			for (int q = 0; q < a.ndim; q++) if (a.dims[q] != b.dims[q] || a.dims[q] < 0) return false;
		}
		std::vector<sk_expr *> in;
		if (!split_const(e->in[0], ia, sizes, in)) return false;
		for (int d = 0; d < k; d++) {
			sk_expr *r = nullptr;
			if (e->op == SKOP_RESHAPE) {
				std::vector<int64_t> iv(e->iv.begin(), e->iv.end());
				iv[(size_t)axis] = sizes[(size_t)d];
				r = mk(SKOP_RESHAPE, { in[(size_t)d] }, iv.data(), (uint32_t)iv.size());
			} else if (sk_expr_with_operands(e, &in[(size_t)d], 1, &r) != SK_OK) r = nullptr;
			release(in[(size_t)d]);
			if (!r) { for (sk_expr *x : out) release(x); out.clear(); for (int q = d + 1; q < k; q++) release(in[(size_t)q]); return false; }
			out.push_back(r);
		}
		return true;
	}

	/* a host collective over the devices' values of x: all-reduce (kind 0) or all-gather along axis (1) */
	bool coll(int kind, int axis, const std::vector<sk_expr *> &x, const sk_expr *orig, std::vector<sk_expr *> &out)
	{
		int pt = (int)grp->points.size();
		Point p;
		p.kind = kind; p.axis = axis;
		char w[160];
		if (kind == 0) snprintf(w, sizeof w, "all-reduce %d (%s)", ++nreduce, orig->ext ? orig->ext->name.c_str() : "a sum of partial products");
		else snprintf(w, sizeof w, "all-gather %d along axis %d", ++ngather, axis);
		p.what = w;
		grp->points.push_back(p);
		for (int d = 0; d < k; d++) {
			CbData *cd = new CbData{ grp, pt, d };
			sk_callback_def def{};
			sk_dtype odt = (sk_dtype)x[(size_t)d]->t.dtype;   /* (a partial's dtype: Float32 for a narrower product's, rounded after the sum) */
			int32_t ond = orig->t.ndim;
			std::vector<sk_dim> dims((size_t)std::max(ond, 1));
			for (int a = 0; a < ond; a++) { dims[(size_t)a].value = orig->t.dims[a]; dims[(size_t)a].symbol = nullptr; dims[(size_t)a].name = nullptr; }
			const sk_dim *dp = dims.data();
			def.fn = collective; def.user_data = cd; def.free_user_data = cb_free; def.noutputs = 1;
			def.output_dtypes = &odt; def.output_ndims = &ond; def.output_dims = &dp;
			sk_operand op; op.kind = SK_OPERAND_EXPR; op.u.expr = x[(size_t)d];
			sk_expr *r = nullptr;
			if (sk_callback(ctx, &def, &op, 1, &r, 1) != SK_OK) { if (err.empty()) err = last_error()->message; return false; }
			out.push_back(r);
		}
		return true;
	}

	/* the whole value of e on every device (borrowed) */
	const std::vector<sk_expr *> *whole(const sk_expr *e)
	{
		Val &w = v[e];
		if (w.lay.kind == L_WHOLE) return &w.x;
		if (!w.whole.empty()) return &w.whole;
		std::vector<sk_expr *> src = w.x, out;
		std::vector<sk_expr *> casted;
		if (w.lay.kind == L_PARTIAL) {
			if (!coll(0, 0, src, e, out)) return nullptr;
			if (!out.empty() && out[0]->t.dtype != e->t.dtype && e->t.dtype >= 0)   /* (the Float32 sum of a narrower product's partials, rounded once) */
				for (auto &x : out) { sk_expr *c = mk(SKOP_CAST, { x }, nullptr, 0, 0, e->t.dtype); release(x); x = c; if (!c) return nullptr; }
		} else {
			if (!coll(1, w.lay.axis, src, e, out)) return nullptr;
		}
		w.whole = out;
		return &w.whole;
	}
	/* e's value on every device in layout `to` (new references): split from whole by slicing, whole by a collective */
	bool as(const sk_expr *e, const Lay &to, std::vector<sk_expr *> &out)
	{
		Val &w = v[e];
		if (w.lay.same(to)) { for (sk_expr *x : w.x) out.push_back(retain(x)); return true; }
		if (to.kind == L_PARTIAL) return false;
		const std::vector<sk_expr *> *wh = whole(e);
		if (!wh) return false;
		if (to.kind == L_WHOLE) { for (sk_expr *x : *wh) out.push_back(retain(x)); return true; }
		int64_t off = 0;
		for (int d = 0; d < k; d++) {
			sk_expr *s = slice((*wh)[(size_t)d], to.axis, off, to.sizes[(size_t)d]);
			if (!s) { for (sk_expr *x : out) release(x); out.clear(); return false; }
			out.push_back(s);
			off += to.sizes[(size_t)d];
		}
		return true;
	}

	/* the same operation on every device over the operands in these layouts (new references in res) */
	bool apply(const sk_expr *e, const std::vector<std::vector<sk_expr *>> &ops, std::vector<sk_expr *> &res)
	{
		for (int d = 0; d < k; d++) {
			std::vector<sk_expr *> o;
			for (auto &q : ops) o.push_back(q[(size_t)d]);
			sk_expr *r = nullptr;
			if (e->op == SKOP_RESULT) {
				if (sk_expr_result(o[0], (size_t)e->iv[0], &r) != SK_OK) r = nullptr;
			} else if (sk_expr_with_operands(e, o.data(), o.size(), &r) != SK_OK) r = nullptr;
			if (!r) { if (err.empty()) err = last_error()->message; for (sk_expr *x : res) release(x); res.clear(); return false; }
			res.push_back(r);
		}
		return true;
	}
	bool all_whole(const sk_expr *e, Val &out)
	{
		std::vector<std::vector<sk_expr *>> ops;
		bool ok = true;
		for (uint32_t i = 0; i < e->n && ok; i++) { ops.emplace_back(); ok = as(e->in[i], Lay(), ops.back()); }
		if (ok) ok = apply(e, ops, out.x);
		for (auto &q : ops) for (sk_expr *x : q) release(x);
		out.lay = Lay();
		return ok;
	}

	static bool elementwise(int op)
	{
		switch (op) {
		case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_COS: case SKOP_RECIPROCAL: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID:
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_LESS: case SKOP_EQUAL:
		case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD: case SKOP_WHERE: case SKOP_CAST: case SKOP_CONTIGUOUS:
		case SKOP_SILU: case SKOP_GELU: case SKOP_SOFTPLUS: case SKOP_CLAMP:
			return true;
		default: return false;
		}
	}

	/* the rule of each operation: e's layout and its value on every device */
	bool visit(const sk_expr *e)
	{
		Val out;
		if (is_leaf(e)) {
			out.x.assign((size_t)k, nullptr);
			for (int d = 0; d < k; d++) out.x[(size_t)d] = retain(const_cast<sk_expr *>(e));
			v[e] = std::move(out);
			return true;
		}
		const int op = e->op, nd = e->t.ndim;
		bool done = false, ok = true;
		if (op == SKOP_MATMUL && e->n == 2 && nd >= 2 && e->in[0]->t.ndim >= 2 && e->in[1]->t.ndim == 2 && const_chain(e->in[1])) {
			/* x [.., M, K] @ w [K, N] */
			const sk_expr *x = e->in[0], *w = e->in[1];
			Val &xv = v[x];
			int xa = x->t.ndim;
			int64_t K = w->t.dims[0], N = w->t.dims[1];
			std::vector<sk_expr *> xs, ws;
			if (xv.lay.kind == L_SPLIT && xv.lay.axis == xa - 1 && K > 0) {   /* the row split: w split on K as x is; the products partial */
				ok = split_const(const_cast<sk_expr *>(w), 0, xv.lay.sizes, ws);
				if (ok) {
					/* (a narrower float product: its activation block in Float32, so that the partials are Float32 (the weights stay as they are) and
					 * are rounded to the product's dtype once, after their sum: as one device rounds the whole product) */
					bool widen = e->t.dtype != SK_FLOAT32 && e->t.dtype != SK_FLOAT64 && (e->t.dtype == SK_BFLOAT16 || e->t.dtype == SK_FLOAT16);
					for (sk_expr *q : xv.x) {
						sk_expr *c = widen ? mk(SKOP_CAST, { q }, nullptr, 0, 0, SK_FLOAT32) : retain(q);
						if (!c) { ok = false; break; }
						xs.push_back(c);
					}
					out.lay.kind = L_PARTIAL; done = ok;
				} else ok = true;
			} else if (N > 0 && N >= k && (xv.lay.kind != L_SPLIT || xv.lay.axis < xa - 2)) {   /* the column split: x as it is (whole, or split on a batch axis made whole), w on N */
				Lay sl; sl.kind = L_SPLIT; sl.axis = 1; sl.sizes = even(N, k, unit_of(N, k));
				if (split_const(const_cast<sk_expr *>(w), 1, sl.sizes, ws)) {
					ok = as(x, Lay(), xs);
					out.lay.kind = L_SPLIT; out.lay.axis = nd - 1; out.lay.sizes = sl.sizes; done = ok;
				}
			}
			if (done) {
				std::vector<std::vector<sk_expr *>> ops{ xs, ws };
				ok = apply(e, ops, out.x);
			}
			for (sk_expr *q : xs) release(q);
			for (sk_expr *q : ws) release(q);
			if (!ok) return false;
		} else if (op == SKOP_MATMUL && e->n == 2 && nd >= 2 && e->in[0]->t.ndim == nd && e->in[1]->t.ndim == nd) {
			/* a [.., M, K] @ b [.., K, N], both computed (attention's scores and its weighted values): split on the same batch axis (heads), a on M
			 * with b whole, b on N with a whole, or both on K (partial); otherwise whole */
			const Val &a = v[e->in[0]], &b = v[e->in[1]];
			int kind = -1;
			if (a.lay.kind == L_SPLIT && b.lay.kind == L_SPLIT && a.lay.axis == b.lay.axis && a.lay.sizes == b.lay.sizes && a.lay.axis < nd - 2) kind = 0;
			else if (a.lay.kind == L_SPLIT && a.lay.axis == nd - 2 && b.lay.kind == L_WHOLE) kind = 1;
			else if (b.lay.kind == L_SPLIT && b.lay.axis == nd - 1 && a.lay.kind == L_WHOLE) kind = 2;
			else if (a.lay.kind == L_SPLIT && a.lay.axis == nd - 1 && b.lay.kind == L_SPLIT && b.lay.axis == nd - 2 && a.lay.sizes == b.lay.sizes) kind = 3;
			if (kind >= 0) {
				std::vector<std::vector<sk_expr *>> ops(2);
				for (sk_expr *x : a.x) ops[0].push_back(retain(x));
				for (sk_expr *x : b.x) ops[1].push_back(retain(x));
				ok = apply(e, ops, out.x);
				for (auto &z : ops) for (sk_expr *x : z) release(x);
				if (kind == 3) out.lay.kind = L_PARTIAL;
				else { out.lay = kind == 2 ? b.lay : a.lay; }
				done = true;
				if (!ok) return false;
			}
		} else if (elementwise(op) && nd >= 0) {
			/* the split of the first split operand (result axes: operands aligned to the right); partial through additions of partials only */
			Lay target;
			bool any_partial = false, all_partial = true;
			for (uint32_t i = 0; i < e->n; i++) {
				const Val &q = v[e->in[i]];
				if (e->in[i]->t.ndim == 0 && q.lay.kind == L_WHOLE) continue;   /* (a scalar) */
				if (q.lay.kind == L_PARTIAL) any_partial = true; else all_partial = false;
				if (q.lay.kind == L_SPLIT && target.kind == L_WHOLE) { target = q.lay; target.axis = q.lay.axis + (nd - e->in[i]->t.ndim); }
			}
			if (any_partial && all_partial && (op == SKOP_ADD || op == SKOP_SUB || op == SKOP_NEG || op == SKOP_CONTIGUOUS || (op == SKOP_CAST && e->t.dtype == SK_FLOAT32))) {
				std::vector<std::vector<sk_expr *>> ops;
				for (uint32_t i = 0; i < e->n && ok; i++) { ops.emplace_back(); const Val &q = v[e->in[i]]; for (sk_expr *x : q.x) ops.back().push_back(retain(x)); }
				ok = apply(e, ops, out.x);
				for (auto &q : ops) for (sk_expr *x : q) release(x);
				out.lay.kind = L_PARTIAL;
				done = true;
			} else if (target.kind == L_SPLIT) {
				std::vector<std::vector<sk_expr *>> ops;
				for (uint32_t i = 0; i < e->n && ok; i++) {
					const sk_expr *o = e->in[i];
					ops.emplace_back();
					int oa = target.axis - (nd - o->t.ndim);
					if (oa < 0 || o->t.dims[oa] == 1) ok = as(o, Lay(), ops.back());   /* (broadcast along the split axis: the whole of it) */
					else { Lay ol = target; ol.axis = oa; ok = as(o, ol, ops.back()); }
				}
				if (ok) ok = apply(e, ops, out.x);
				for (auto &q : ops) for (sk_expr *x : q) release(x);
				out.lay = target;
				done = true;
			}
			if (!ok) return false;
		} else if ((op == SKOP_RESHAPE || op == SKOP_PERMUTE_DIMS) && e->n == 1) {
			const Val &q = v[e->in[0]];
			if (q.lay.kind == L_PARTIAL) {   /* (linear: the parts stay parts) */
				std::vector<std::vector<sk_expr *>> ops(1);
				for (sk_expr *x : q.x) ops[0].push_back(retain(x));
				ok = apply(e, ops, out.x);
				for (sk_expr *x : ops[0]) release(x);
				out.lay.kind = L_PARTIAL; done = true;
			} else if (q.lay.kind == L_SPLIT && op == SKOP_PERMUTE_DIMS) {
				int b = -1;
				for (int a = 0; a < nd; a++) if (e->iv[(size_t)a] == q.lay.axis) b = a;
				std::vector<std::vector<sk_expr *>> ops(1);
				for (sk_expr *x : q.x) ops[0].push_back(retain(x));
				ok = apply(e, ops, out.x);
				for (sk_expr *x : ops[0]) release(x);
				out.lay = q.lay; out.lay.axis = b; done = true;
			} else if (q.lay.kind == L_SPLIT) {
				/* the split axis kept: the same dimensions before it, and a dimension after it whose blocks are whole rows of what follows */
				const Type &a = e->in[0]->t;
				int ax = q.lay.axis;
				int64_t inner = 1;
				bool known = true;
				for (int c = ax + 1; c < a.ndim; c++) { if (a.dims[c] < 0) known = false; inner *= a.dims[c]; }
				int b = -1;
				std::vector<int64_t> osz;
				for (int c = 0; known && c < nd && b < 0; c++) {
					bool pre = c == ax;
					for (int z = 0; pre && z < ax; z++) pre = a.dims[z] == e->t.dims[z];
					if (!pre || e->t.dims[c] < 0) continue;
					int64_t oin = 1;
					bool kn = true;
					for (int z = c + 1; z < nd; z++) { if (e->t.dims[z] < 0) kn = false; oin *= e->t.dims[z]; }
					if (!kn || oin <= 0 || e->t.dims[c] * oin != a.dims[ax] * inner) continue;
					std::vector<int64_t> s;
					bool fits = true;
					for (int d = 0; d < k; d++) { int64_t el = q.lay.sizes[(size_t)d] * inner; if (el % oin) fits = false; s.push_back(el / oin); }
					if (fits && (size_t)c < e->iv.size() && (e->iv[(size_t)c] >= 0 || e->iv[(size_t)c] == -1)) { b = c; osz = s; }
				}
				if (b >= 0) {
					for (int d = 0; d < k && ok; d++) {
						std::vector<int64_t> iv(e->iv.begin(), e->iv.end());
						for (auto &z : iv) if (z == -1) { ok = false; break; }   /* (an inferred dimension: left to the rule below) */
						if (!ok) break;
						iv[(size_t)b] = osz[(size_t)d];
						sk_expr *r = mk(SKOP_RESHAPE, { q.x[(size_t)d] }, iv.data(), (uint32_t)iv.size());
						if (!r) ok = false; else out.x.push_back(r);
					}
					if (ok) { out.lay.kind = L_SPLIT; out.lay.axis = b; out.lay.sizes = osz; done = true; }
					else { for (sk_expr *x : out.x) release(x); out.x.clear(); ok = true; }
				}
			}
			if (!ok) return false;
		} else if ((op == SKOP_RMS_NORM || op == SKOP_LAYER_NORM || op == SKOP_SOFTMAX) && nd > 0) {
			/* along the last axis (softmax: its axis): a split elsewhere passes, the weights whole */
			const Val &q = v[e->in[0]];
			int ax = nd - 1;
			if (op == SKOP_SOFTMAX && e->ext) { const sk_attr *at = e->ext->attrs.find("axis"); if (at) ax = (int)(at->u.i < 0 ? at->u.i + nd : at->u.i); }
			if (q.lay.kind == L_SPLIT && q.lay.axis != ax) {
				std::vector<std::vector<sk_expr *>> ops(e->n);
				for (sk_expr *x : q.x) ops[0].push_back(retain(x));
				for (uint32_t i = 1; i < e->n && ok; i++) ok = as(e->in[i], Lay(), ops[i]);
				if (ok) ok = apply(e, ops, out.x);
				for (auto &z : ops) for (sk_expr *x : z) release(x);
				out.lay = q.lay; done = true;
				if (!ok) return false;
			}
		}
		if (!done && !all_whole(e, out)) return false;
		v[e] = std::move(out);
		return true;
	}

	/* the values the outputs need, operands first (by serial: operands are older) */
	bool run(const std::vector<sk_expr *> &outs)
	{
		std::vector<const sk_expr *> order, stack(outs.begin(), outs.end());
		std::set<const sk_expr *> seen;
		while (!stack.empty()) {
			const sk_expr *e = stack.back();
			stack.pop_back();
			if (!seen.insert(e).second) continue;
			if (e->op == SKOP_CALLBACK || e->op == SKOP_WHILE_LOOP || e->op == SKOP_COND || e->op == SKOP_SCAN) { err = "a graph with control flow, scans or callbacks is not split (tensor parallelism of those: later)"; return false; }
			order.push_back(e);
			for (uint32_t i = 0; i < e->n; i++) stack.push_back(e->in[i]);
		}
		std::sort(order.begin(), order.end(), [](const sk_expr *a, const sk_expr *b) { return a->serial < b->serial; });
		for (const sk_expr *e : order) if (!visit(e)) { if (err.empty()) err = "the partitioner failed"; return false; }
		return true;
	}
};

struct TpPlan {
	std::shared_ptr<Group> grp;
	std::vector<sk_graph *> shards;   /* held */
	std::vector<std::string> devices;
	std::mutex run_mu;                /* (one run of the group at a time: the collectives' points are the group's) */
	int nreduce = 0, ngather = 0;
	std::vector<uint64_t> weights;    /* per device: the bytes of the captured tensors its part reads */
	~TpPlan() { for (sk_graph *s : shards) sk_graph_release(s); }
};

std::string opt_value(const sk_graph *g, const char *key)
{
	size_t n = strlen(key);
	for (const std::string &o : g->options) if (o.size() > n && !o.compare(0, n, key) && o[n] == '=') return o.substr(n + 1);
	return "";
}

std::vector<std::string> json_strings(const std::string &s)
{
	std::vector<std::string> r;
	for (size_t i = 0; i < s.size(); i++) {
		if (s[i] != '"') continue;
		std::string v;
		for (i++; i < s.size() && s[i] != '"'; i++) { if (s[i] == '\\' && i + 1 < s.size()) i++; v += s[i]; }
		r.push_back(v);
	}
	return r;
}


std::shared_ptr<TpPlan> make_plan(sk_graph *g, const std::vector<uint32_t> &req)
{
	auto pl = std::make_shared<TpPlan>();
	pl->devices = json_strings(opt_value(g, "devices"));
	int k = (int)pl->devices.size();
	if (k < 2) { fail(SK_E_VALUE, "The placement 'tensor' needs the devices of its group (two or more; one may be listed several times)"); return nullptr; }
	pl->grp = std::make_shared<Group>();
	pl->grp->k = k;
	std::string to = opt_value(g, "tp_timeout_ms"), lr = opt_value(g, "tp_test_late_rank");
	if (!to.empty()) pl->grp->timeout_ms = std::max<int64_t>(1, strtoll(to.c_str(), nullptr, 10));
	if (!lr.empty()) pl->grp->late_rank = (int)strtol(lr.c_str(), nullptr, 10);
	Part p;
	p.ctx = g->ctx; p.k = k; p.grp = pl->grp;
	std::vector<sk_expr *> outs;
	for (uint32_t i : req) outs.push_back(g->outs[i]);
	if (!p.run(outs)) { fail(SK_E_VALUE, "The placement 'tensor': %s", p.err.c_str()); return nullptr; }
	for (int d = 0; d < k; d++) {
		std::vector<std::string> names;
		std::vector<sk_expr *> os;
		for (size_t q = 0; q < req.size(); q++) {
			const std::vector<sk_expr *> *w = p.whole(outs[q]);
			if (!w) { fail(SK_E_VALUE, "The placement 'tensor': %s", p.err.c_str()); return nullptr; }
			names.push_back(g->out_names[req[q]]);
			os.push_back(retain((*w)[(size_t)d]));
		}
		{   /* (the captured tensors this device's part reads) */
			std::set<const sk_expr *> seen;
			std::vector<const sk_expr *> st(os.begin(), os.end());
			uint64_t b = 0;
			while (!st.empty()) {
				const sk_expr *x = st.back();
				st.pop_back();
				if (!seen.insert(x).second) continue;
				if (x->op == OP_TENSOR && x->tensor) { sk_dtype dt; if (sk_dtype_from_dlpack(x->tensor->dl_tensor.dtype, &dt) == SK_OK) b += sk_dtype_bytes(dt, numel(x->tensor->dl_tensor)); }
				for (uint32_t i = 0; i < x->n; i++) st.push_back(x->in[i]);
			}
			pl->weights.push_back(b);
		}
		sk_graph *s = graph_with_outputs(g, names, os);
		if (!s) return nullptr;
		const std::string &dev = pl->devices[(size_t)d];
		size_t c = dev.find(':');
		s->backend = c == std::string::npos ? dev : dev.substr(0, c);
		std::vector<std::string> keep;
		for (const std::string &o : s->options) {
			std::string kk = o.substr(0, o.find('='));
			if (kk == "devices" || kk == "placement" || kk == "device" || kk == "tp_timeout_ms" || kk == "tp_test_late_rank") continue;
			keep.push_back(o);
		}
		if (c != std::string::npos) keep.push_back("device=\"" + dev.substr(c + 1) + "\"");
		s->options = keep;
		s->opt_key.clear();
		for (const std::string &o : s->options) { s->opt_key.append(o); s->opt_key.push_back(0); }
		s->where_named = true;
		/* (one device listed several times, for tests: its parts would wait for each other's turn there, each holding it while it waits at a
		 * collective; they run outside the project) */
		if (s->project && std::count(pl->devices.begin(), pl->devices.end(), dev) > 1) { sk_project_release(s->project); s->project = nullptr; }
		s->views();
		pl->shards.push_back(s);
	}
	pl->nreduce = p.nreduce; pl->ngather = p.ngather;   /* (the outputs' collectives included) */
	return pl;
}

} // namespace

/* placement() of a tensor-parallel graph: its group, what each device holds of the weights, and the collectives of a run */
sk_status tp_placement(sk_graph *g, char **json_out)
{
	std::vector<uint32_t> req;
	for (uint32_t i = 0; i < g->outs.size(); i++) req.push_back(i);
	std::shared_ptr<TpPlan> pl;
	{
		std::lock_guard<std::recursive_mutex> l(g->mu);
		auto it = g->tp_plans.find(req);
		if (it != g->tp_plans.end()) pl = std::static_pointer_cast<TpPlan>(it->second);
		else {
			clear_error();
			if (!(pl = make_plan(g, req))) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "The placement 'tensor'");
			g->tp_plans[req] = pl;
		}
	}
	std::string j = "{\"placement\":\"tensor\",\"devices\":[";
	for (size_t d = 0; d < pl->devices.size(); d++) j += (d ? ",\"" : "\"") + pl->devices[d] + "\"";
	j += "],\"weights\":[";
	for (size_t d = 0; d < pl->weights.size(); d++) j += (d ? "," : "") + std::to_string(pl->weights[d]);
	j += "],\"all_reduces\":" + std::to_string(pl->nreduce) + ",\"all_gathers\":" + std::to_string(pl->ngather) + ",\"collectives\":[";
	for (size_t q = 0; q < pl->grp->points.size(); q++) {
		const Point &pt = pl->grp->points[q];
		j += (q ? ",{" : "{") + std::string("\"kind\":\"") + (pt.kind ? "all-gather" : "all-reduce") + "\",\"axis\":" + std::to_string(pt.kind ? pt.axis : -1) + ",\"what\":\"" + pt.what + "\"}";
	}
	j += "],\"stages\":[]}";
	*json_out = (char *)malloc(j.size() + 1);
	memcpy(*json_out, j.c_str(), j.size() + 1);
	return SK_OK;
}

bool tp_wanted(const sk_graph *g)
{
	for (const std::string &o : g->options) if (!o.compare(0, 10, "placement=") && o.find("tensor") != std::string::npos) return true;
	return false;
}

sk_status tp_run(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, const sk_run_options *opts, sk_job **out)
{
	std::shared_ptr<TpPlan> pl;
	{   /* (the graph's: they go with it) */
		std::lock_guard<std::recursive_mutex> l(g->mu);
		auto it = g->tp_plans.find(req);
		if (it != g->tp_plans.end()) pl = std::static_pointer_cast<TpPlan>(it->second);
		else {
			clear_error();
			if (!(pl = make_plan(g, req))) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "The placement 'tensor'");
			g->tp_plans[req] = pl;
		}
	}
	std::lock_guard<std::mutex> rl(pl->run_mu);
	Group &grp = *pl->grp;
	{
		std::lock_guard<std::mutex> l(grp.mu);
		grp.gen++;
		grp.failed = false;
		grp.why.clear();
	}
	int k = grp.k;
	std::vector<sk_binding> bs(inputs, inputs + ninputs);
	std::vector<std::string> on;
	for (const std::string &n : pl->shards[0]->out_names) on.push_back(n);
	std::vector<sk_status> st((size_t)k, SK_OK);
	std::vector<std::string> msg((size_t)k);
	auto rank_run = [&](int d, sk_job **jo) -> sk_status {
		std::vector<const char *> o;
		for (const std::string &n : on) o.push_back(n.c_str());
		sk_run_options ro = opts ? *opts : sk_run_options{ sizeof(sk_run_options), nullptr, 0, nullptr, 0, -1 };
		ro.outputs = o.data(); ro.noutputs = o.size();
		if (d) { ro.into = nullptr; ro.ninto = 0; }
		ro.async_min_ns = INT64_MAX;
		sk_job *j = nullptr;
		sk_status s = sk_run(pl->shards[(size_t)d], bs.data(), bs.size(), &ro, &j);
		if (s == SK_OK && !jo) {
			sk_job_state js;
			s = sk_job_wait(j, -1, &js);
			if (s == SK_OK && js == SK_JOB_FAILED) { sk_error e; sk_job_error(j, &e); s = e.status != SK_OK ? e.status : SK_E_BACKEND; msg[(size_t)d] = e.message ? e.message : ""; }
			sk_job_release(j);
		} else if (s == SK_OK) *jo = j;
		if (s != SK_OK) {
			if (msg[(size_t)d].empty()) msg[(size_t)d] = last_error()->message;
			std::lock_guard<std::mutex> l(grp.mu);
			grp.fail_all("device " + std::to_string(d) + " (" + pl->devices[(size_t)d] + ") failed: " + msg[(size_t)d]);
		}
		return s;
	};
	std::vector<std::thread> th;
	for (int d = 1; d < k; d++) th.emplace_back([&, d] { st[(size_t)d] = rank_run(d, nullptr); });
	st[0] = rank_run(0, out);
	for (auto &t : th) t.join();
	for (int d = 0; d < k; d++)
		if (st[(size_t)d] != SK_OK) {
			if (*out) { sk_job_release(*out); *out = nullptr; }
			std::string why;
			{ std::lock_guard<std::mutex> l(grp.mu); why = grp.why; }
			return fail(st[(size_t)d], "tensor-parallel run over %d devices failed: %s", k, why.empty() ? msg[(size_t)d].c_str() : why.c_str());
		}
	return SK_OK;
}

} // namespace sk
