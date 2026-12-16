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
#include <atomic>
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
struct View {   /* a view of a captured tensor's rows */
	DLManagedTensorVersioned m;
	int64_t shape[MAX_NDIM];
	sk_expr *src;
};
void view_free(DLManagedTensorVersioned *m) { View *v = (View *)m->manager_ctx; release(v->src); delete v; }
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
	int late_rank = -1;   /* (option tp_test_late_rank: a test keeps that device from the group's first run: it never arrives) */
	int fail_rank = -1;   /* (option tp_test_fail_rank: in the group's first run that device fails on its own, before it runs) */
	int delay_rank = -1; int64_t delay_ms = 0;   /* (options tp_test_delay_rank, tp_test_delay_ms: in every run that device starts that late, the others already running: the launch order of tp_arrive's regression test) */
	int64_t id = 0;       /* device collectives: the group's id in the ggml plugin (0: host callbacks) */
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
	std::vector<Lay> rlay;         /* a node of several results: each result's layout (lay: the first's) */
	std::vector<sk_expr *> x;      /* per device (owned) */
	std::vector<sk_expr *> whole;  /* per device, the whole value once asked for (owned) */
	bool used = false;             /* (a leaf: read by an operation already) */
};

/* a cache state held split on the group's devices between runs (tp round 3): an input that attention_kv reads and whose new value the caller
 * writes over it (computeInto with the same tensor: the Generator's caches), each device's heads of it in that device's memory */
struct Resident {
	std::string name, out;        /* the input, and the output written over it */
	int axis = 0;
	std::vector<int64_t> sizes;   /* per device, along axis */
};

struct Part {
	sk_context *ctx = nullptr;
	int k = 0;
	std::shared_ptr<Group> grp;
	std::unordered_map<const sk_expr *, Val> v;
	std::string err;
	int nreduce = 0, ngather = 0;
	std::unordered_map<const sk_expr *, std::vector<int64_t>> want;   /* a product's split of its output axis, as attention_kv's heads want it */
	std::set<std::string> aliased;                                     /* the inputs the call writes an output over (resident candidates) */
	std::vector<Resident> resident;
	std::map<std::pair<const sk_expr *, int>, int> res_out;            /* (attention_kv node, result) -> its resident cache */
	std::unordered_map<const sk_expr *, int> cb_point;                 /* a collective's callback node (and its result) -> its point */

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
		if (outer == 1) {   /* (contiguous: a view of the tensor's bytes, which the view keeps alive: no copy of the weights) */
			View *vw = new View();
			memset(&vw->m, 0, sizeof vw->m);
			vw->m.version.major = DLPACK_MAJOR_VERSION; vw->m.version.minor = DLPACK_MINOR_VERSION;
			vw->m.manager_ctx = vw; vw->m.deleter = view_free;
			vw->src = retain(t);
			for (int a = 0; a < s.ndim; a++) vw->shape[a] = shape[a];
			vw->m.dl_tensor = s;
			vw->m.dl_tensor.shape = vw->shape; vw->m.dl_tensor.strides = nullptr;
			vw->m.dl_tensor.byte_offset = s.byte_offset + (uint64_t)sk_dtype_bytes(dt, off * inner);
			vw->m.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
			return tensor_new(ctx, &vw->m);
		}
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
	bool coll(int kind, int axis, const std::vector<int64_t> &sizes, const std::vector<sk_expr *> &x, const sk_expr *orig, std::vector<sk_expr *> &out)
	{
		int pt = (int)grp->points.size();
		Point p;
		p.kind = kind; p.axis = axis;
		char w[160];
		if (kind == 0) snprintf(w, sizeof w, "all-reduce %d (%s)", ++nreduce, orig->ext ? orig->ext->name.c_str() : "a sum of partial products");
		else snprintf(w, sizeof w, "all-gather %d along axis %d", ++ngather, axis);
		p.what = w;
		grp->points.push_back(p);
		if (grp->id) {   /* device collectives: the ggml plugin's node "skein.tp_collective", in Float32 (its sums, its blocks), on every device of the group */
			for (int d = 0; d < k; d++) {
				sk_expr *xin = x[(size_t)d]->t.dtype == SK_FLOAT32 ? retain(x[(size_t)d]) : mk(SKOP_CAST, { x[(size_t)d] }, nullptr, 0, 0, SK_FLOAT32);
				if (!xin) return false;
				std::vector<sk_attr> at(8);
				memset(at.data(), 0, at.size() * sizeof(sk_attr));
				const char *nm[] = { "group", "rank", "size", "kind", "axis", "timeout_ms", "point" };
				int64_t vals[] = { grp->id, d, k, kind, axis, grp->timeout_ms, pt };
				for (int q = 0; q < 7; q++) { at[(size_t)q].name = nm[q]; at[(size_t)q].kind = SK_ATTR_INT; at[(size_t)q].u.i = vals[q]; }
				at[7].name = "sizes"; at[7].kind = SK_ATTR_INTS; at[7].u.ints.data = sizes.data(); at[7].u.ints.count = sizes.size();
				sk_dtype odt = SK_FLOAT32;
				int32_t ond = orig->t.ndim;
				std::vector<int64_t> dims(orig->t.dims, orig->t.dims + std::max(ond, 0));
				const int64_t *dp = dims.data();
				sk_external_def def{};
				def.struct_size = sizeof def;
				def.name = "skein.tp_collective";
				def.attrs = at.data(); def.nattrs = kind == 1 ? 8 : 7;
				def.noutputs = 1; def.output_dtypes = &odt; def.output_ndims = &ond; def.output_dims = &dp;
				sk_operand op; op.kind = SK_OPERAND_EXPR; op.u.expr = xin;
				sk_expr *r = nullptr;
				sk_status st = sk_external(ctx, &def, &op, 1, &r, 1);
				release(xin);
				if (st != SK_OK) { if (err.empty()) err = last_error()->message; return false; }
				cb_point[r] = pt;
				if (r->op == SKOP_RESULT && r->n == 1) cb_point[r->in[0]] = pt;
				{   /* (an external node's result has the sizes it declares, unknown ones unknown for good: its operand's sizes given it again by a
					 * reshape, as symbolic dimensions are, so that a graph made for a shape knows them) */
					bool unknown = false;
					for (int a = 0; a < ond; a++) if (dims[(size_t)a] < 0) unknown = true;
					if (unknown) {
						std::vector<Operand> o(1);
						o[0].e = r;
						std::vector<int64_t> iv;
						std::vector<sk_expr *> held;
						bool ok2 = true;
						for (int a = 0; a < ond && ok2; a++) {
							if (dims[(size_t)a] >= 0) { iv.push_back(dims[(size_t)a]); continue; }
							sk_expr *de = nullptr;
							if (sk_expr_dim(x[(size_t)d], a, &de) != SK_OK) { ok2 = false; break; }
							held.push_back(de);
							Operand q; q.e = de; o.push_back(q);
							iv.push_back(-DYN - (int64_t)(o.size() - 1));
						}
						sk_expr *rr = ok2 ? build(ctx, SKOP_RESHAPE, o.data(), (uint32_t)o.size(), iv.data(), (uint32_t)iv.size(), 0, -1) : nullptr;
						for (sk_expr *h : held) release(h);
						if (!rr) { if (err.empty()) err = last_error()->message; release(r); return false; }
						release(r);
						r = rr;
					}
				}
				if (kind == 1 && orig->t.dtype != SK_FLOAT32) { sk_expr *c = mk(SKOP_CAST, { r }, nullptr, 0, 0, orig->t.dtype); release(r); if (!c) return false; r = c; }
				out.push_back(r);
			}
			return true;
		}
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
			cb_point[r] = pt;
			if (r->op == SKOP_RESULT && r->n == 1) cb_point[r->in[0]] = pt;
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
			if (!coll(0, 0, {}, src, e, out)) return nullptr;
			if (!out.empty() && out[0]->t.dtype != e->t.dtype && e->t.dtype >= 0)   /* (the Float32 sum of a narrower product's partials, rounded once) */
				for (auto &x : out) { sk_expr *c = mk(SKOP_CAST, { x }, nullptr, 0, 0, e->t.dtype); release(x); x = c; if (!c) return nullptr; }
		} else {
			if (!coll(1, w.lay.axis, w.lay.sizes, src, e, out)) return nullptr;
		}
		w.whole = out;
		return &w.whole;
	}
	/* e's value on every device in layout `to` (new references): split from whole by slicing, whole by a collective */
	bool as(const sk_expr *e, const Lay &to, std::vector<sk_expr *> &out)
	{
		Val &w = v[e];
		w.used = true;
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

	static int64_t attr_int(const sk_expr *e, const char *n) { const sk_attr *a = e->ext ? e->ext->attrs.find(n) : nullptr; return a ? a->u.i : 0; }
	/* attention_kv's heads over the devices: whole groups of key/value heads (the query heads of a group with them), as evenly as they go; empty
	 * when some device would have none */
	std::vector<int64_t> kv_groups(const sk_expr *e)
	{
		int64_t h = attr_int(e, "heads"), hk = attr_int(e, "kv_heads");
		if (h <= 0 || hk <= 0 || h % hk || hk < k) return {};
		return even(hk, k, 1);
	}
	/* before the rules: the products that make attention_kv's q, k and v (through reshapes, permutes, casts, rope, per-head norms and biases) take
	 * its split, so that every device has whole heads and the query heads of its key/value heads */
	void prepass(const std::vector<const sk_expr *> &order)
	{
		for (const sk_expr *e : order) {
			if (e->op != SKOP_ATTENTION_KV || !e->ext || e->n < 3) continue;
			std::vector<int64_t> g = kv_groups(e);
			if (g.empty()) continue;
			int64_t h = attr_int(e, "heads"), hk = attr_int(e, "kv_heads");
			for (int j = 0; j < 3; j++) {
				const sk_expr *o = e->in[j];
				int64_t f = o->t.ndim > 0 ? o->t.dims[o->t.ndim - 1] : -1;
				int64_t per = j == 0 ? h : hk;
				if (f <= 0 || f % per) continue;
				std::vector<int64_t> s;
				for (int d = 0; d < k; d++) s.push_back(g[(size_t)d] * (j == 0 ? h / hk : 1) * (f / per));
				std::vector<const sk_expr *> st;
				st.push_back(o);
				std::set<const sk_expr *> seen;
				while (!st.empty()) {
					const sk_expr *x = st.back();
					st.pop_back();
					if (!seen.insert(x).second) continue;
					if (x->op == SKOP_MATMUL && x->n == 2 && x->in[1]->t.ndim == 2 && const_chain(x->in[1])) { want.emplace(x, s); continue; }
					if (x->op == SKOP_RESHAPE || x->op == SKOP_PERMUTE_DIMS || x->op == SKOP_CAST || x->op == SKOP_CONTIGUOUS || x->op == SKOP_ROPE || x->op == SKOP_RMS_NORM) st.push_back(x->in[0]);
					else if (x->op == SKOP_ADD) for (uint32_t i = 0; i < x->n; i++) if (!is_leaf(x->in[i])) st.push_back(x->in[i]);
				}
			}
		}
	}
	/* attention_kv over a device's heads: q split by whole groups of heads, k and v by their key/value heads, the caches by those heads (held
	 * split between runs when the call writes them in place: resident), the positions and slots whole, the sinks by query head */
	bool attention_kv(const sk_expr *e, Val &out)
	{
		std::vector<int64_t> g = kv_groups(e);
		if (g.empty()) return false;
		int64_t h = attr_int(e, "heads"), hk = attr_int(e, "kv_heads"), G = h / hk;
		const sk_expr *q = e->in[0];
		const Val &qv = v[q];
		int qa = q->t.ndim - 1;
		if (qv.lay.kind != L_SPLIT || qv.lay.axis != qa || q->t.dims[qa] <= 0 || q->t.dims[qa] % h) return false;
		int64_t D = q->t.dims[qa] / h;
		for (int d = 0; d < k; d++) if (qv.lay.sizes[(size_t)d] != g[(size_t)d] * G * D) return false;
		bool sinks = attr_int(e, "sinks") != 0;
		uint32_t nops = e->n;
		std::vector<std::vector<sk_expr *>> ops(nops);
		bool ok = true;
		for (sk_expr *x : qv.x) ops[0].push_back(retain(x));
		Lay kl, vl, cl;
		for (int j = 1; j < 3 && ok; j++) {
			const sk_expr *o = e->in[j];
			int64_t f = o->t.ndim > 0 ? o->t.dims[o->t.ndim - 1] : -1;
			if (f <= 0 || f % hk) { ok = false; break; }
			Lay &l = j == 1 ? kl : vl;
			l.kind = L_SPLIT; l.axis = o->t.ndim - 1;
			for (int d = 0; d < k; d++) l.sizes.push_back(g[(size_t)d] * (f / hk));
			ok = as(o, l, ops[(size_t)j]);
		}
		cl.kind = L_SPLIT; cl.axis = attr_int(e, "cache_layout") == 1 ? 2 : 1; cl.sizes = g;
		int res_idx[2] = { -1, -1 };
		for (int j = 3; j < 5 && ok; j++) {
			const sk_expr *c = e->in[j];
			Val &cv = v[c];
			if (c->op == SKOP_INPUT && c->name && !cv.used && aliased.count(c->name) && c->t.ndim > cl.axis && c->t.dims[cl.axis] == hk) {
				/* resident: each device's part of the graph reads an input of its own, its heads of the cache */
				for (sk_expr *x : cv.x) release(x);
				cv.x.clear();
				for (int d = 0; d < k && ok; d++) {
					std::vector<sk_dim> dims((size_t)c->t.ndim);
					for (int a = 0; a < c->t.ndim; a++) { dims[(size_t)a].value = a == cl.axis ? g[(size_t)d] : c->t.dims[a]; dims[(size_t)a].symbol = nullptr; dims[(size_t)a].name = c->dim_names ? c->dim_names[a] : nullptr; }
					sk_expr *in = nullptr;
					if (sk_input(ctx, c->name, (sk_dtype)c->t.dtype, c->t.ndim, dims.data(), &in) != SK_OK) { ok = false; if (err.empty()) err = last_error()->message; break; }
					cv.x.push_back(in);
				}
				cv.lay = cl;
				cv.used = true;
				Resident r;
				r.name = c->name; r.axis = cl.axis; r.sizes = g;
				res_idx[j - 3] = (int)resident.size();
				resident.push_back(r);
			}
			if (ok) ok = as(c, cl, ops[(size_t)j]);
		}
		for (uint32_t j = 5; j < nops && ok; j++) {
			if (sinks && j == nops - 1) {
				Lay sl; sl.kind = L_SPLIT; sl.axis = 0;
				for (int d = 0; d < k; d++) sl.sizes.push_back(g[(size_t)d] * G);
				ok = as(e->in[j], sl, ops[j]);
			} else ok = as(e->in[j], Lay(), ops[j]);
		}
		for (int d = 0; d < k && ok; d++) {
			std::vector<sk_attr> at(e->ext->attrs.v.begin(), e->ext->attrs.v.end());
			for (sk_attr &a : at) {
				if (!strcmp(a.name, "heads")) a.u.i = g[(size_t)d] * G;
				else if (!strcmp(a.name, "kv_heads")) a.u.i = g[(size_t)d];
			}
			std::vector<sk_expr *> o;
			for (auto &z : ops) o.push_back(z[(size_t)d]);
			sk_expr *r = named_node(ctx, SKOP_ATTENTION_KV, o.data(), (uint32_t)o.size(), at.data(), at.size(), e);
			if (!r) { ok = false; if (err.empty()) err = last_error()->message; break; }
			out.x.push_back(r);
		}
		for (auto &z : ops) for (sk_expr *x : z) release(x);
		if (!ok) { for (sk_expr *x : out.x) release(x); out.x.clear(); if (err.empty()) err = "attention_kv could not be split"; return false; }
		Lay yl;
		yl.kind = L_SPLIT; yl.axis = (int)e->t.ndim - 1;
		int64_t yf = e->ext->outputs.empty() ? -1 : e->ext->outputs[0].dims[e->ext->outputs[0].ndim - 1];
		if (yf <= 0 || yf % h) yf = h * D;
		for (int d = 0; d < k; d++) yl.sizes.push_back(g[(size_t)d] * G * (yf / h));
		if (!e->ext->outputs.empty()) yl.axis = e->ext->outputs[0].ndim - 1;
		out.rlay = { yl, cl, cl };
		out.lay = yl;
		for (int j = 0; j < 2; j++) if (res_idx[j] >= 0) res_out[{ e, j + 1 }] = res_idx[j];
		return true;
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
				auto wt = want.find(e);
				if (wt != want.end()) { int64_t sum = 0; for (int64_t z : wt->second) sum += z; if (sum == N) sl.sizes = wt->second; }   /* (whole heads, whole key/value groups) */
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
		} else if (op == SKOP_RESULT && e->n == 1 && !v[e->in[0]].rlay.empty()) {   /* a result of a node split per result */
			const Val &nv = v[e->in[0]];
			std::vector<std::vector<sk_expr *>> ops(1);
			for (sk_expr *x : nv.x) ops[0].push_back(retain(x));
			ok = apply(e, ops, out.x);
			for (sk_expr *x : ops[0]) release(x);
			if (!ok) return false;
			out.lay = nv.rlay[(size_t)e->iv[0]];
			done = true;
		} else if (op == SKOP_ATTENTION_KV && e->ext) {
			if (!attention_kv(e, out)) { if (!err.empty()) return false; }
			else done = true;
		} else if (op == SKOP_ROPE && e->n >= 2 && nd > 0 && v[e->in[0]].lay.kind == L_SPLIT && v[e->in[0]].lay.axis < nd - 1) {
			/* per position and feature pair: a split of another axis (the heads) passes; the positions broadcast against x without its last axis */
			const Val &q = v[e->in[0]];
			std::vector<std::vector<sk_expr *>> ops(e->n);
			for (sk_expr *x : q.x) ops[0].push_back(retain(x));
			const sk_expr *ps = e->in[1];
			int pa = q.lay.axis - ((nd - 1) - ps->t.ndim);
			if (pa >= 0 && ps->t.dims[pa] != 1) { Lay pl = q.lay; pl.axis = pa; ok = as(ps, pl, ops[1]); }
			else ok = as(ps, Lay(), ops[1]);
			for (uint32_t i = 2; i < e->n && ok; i++) ok = as(e->in[i], Lay(), ops[i]);
			if (ok) ok = apply(e, ops, out.x);
			for (auto &z : ops) for (sk_expr *x : z) release(x);
			if (!ok) return false;
			out.lay = q.lay;
			done = true;
		} else if (elementwise(op) && nd >= 0 && (e->t.dtype == SK_FLOAT32 || e->t.dtype == SK_BFLOAT16 || e->t.dtype == SK_FLOAT16 || e->t.dtype == SK_FLOAT64)) {
			/* (integer and boolean results stay whole: an argmax made of comparisons reads the gathered logits, and no collective carries integers) */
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
		} else if ((op == SKOP_RESHAPE && e->n >= 1) || (op == SKOP_PERMUTE_DIMS && e->n == 1)) {   /* (a reshape's further operands: its symbolic sizes, whole) */
			const Val &q = v[e->in[0]];
			std::vector<std::vector<sk_expr *>> extra(e->n > 1 ? e->n - 1 : 0);
			for (uint32_t i = 1; i < e->n && ok; i++) ok = as(e->in[i], Lay(), extra[i - 1]);
			if (q.lay.kind == L_PARTIAL && ok) {   /* (linear: the parts stay parts) */
				std::vector<std::vector<sk_expr *>> ops(1);
				for (sk_expr *x : q.x) ops[0].push_back(retain(x));
				for (auto &z : extra) ops.push_back(z);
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
			} else if (q.lay.kind == L_SPLIT && ok) {
				/* the split kept on the output axis b whose leading dimensions hold as many elements as the input's before the split axis (the same
				 * dimensions, or known and of the same product) and whose blocks are whole rows of the dimensions after it */
				const Type &a = e->in[0]->t;
				int ax = q.lay.axis;
				int64_t inner = 1, outer = 1;
				bool known = true, oknown = true;
				for (int c = ax + 1; c < a.ndim; c++) { if (a.dims[c] < 0) known = false; inner *= a.dims[c]; }
				for (int c = 0; c < ax; c++) { if (a.dims[c] < 0) oknown = false; outer *= a.dims[c]; }
				int b = -1;
				std::vector<int64_t> osz;
				for (int c = 0; known && c < nd && b < 0; c++) {
					bool pre = c == ax;
					for (int z = 0; pre && z < ax; z++) pre = a.dims[z] == e->t.dims[z];
					if (!pre && oknown) {
						int64_t po = 1;
						bool pk = true;
						for (int z = 0; z < c; z++) { if (e->t.dims[z] < 0) pk = false; po *= e->t.dims[z]; }
						pre = pk && po == outer;
					}
					if (!pre || e->t.dims[c] < 0) continue;
					int64_t oin = 1;
					bool kn = true;
					for (int z = c + 1; z < nd; z++) { if (e->t.dims[z] < 0) kn = false; oin *= e->t.dims[z]; }
					if (!kn || oin <= 0 || e->t.dims[c] * oin != a.dims[ax] * inner) continue;
					std::vector<int64_t> sz;
					bool fits = true;
					for (int d = 0; d < k; d++) { int64_t el = q.lay.sizes[(size_t)d] * inner; if (el % oin) fits = false; sz.push_back(el / oin); }
					if (fits && (size_t)c < e->iv.size() && e->iv[(size_t)c] >= 0) { b = c; osz = sz; }
				}
				if (b >= 0) {
					for (int d = 0; d < k && ok; d++) {
						std::vector<int64_t> iv(e->iv.begin(), e->iv.end());
						for (auto &z : iv) if (z == -1) { ok = false; break; }   /* (an inferred dimension: left to the rule below) */
						if (!ok) break;
						iv[(size_t)b] = osz[(size_t)d];
						std::vector<Operand> o(1);
						o[0].e = q.x[(size_t)d];
						for (auto &z : extra) { Operand w; w.e = z[(size_t)d]; o.push_back(w); }
						sk_expr *r = build(ctx, SKOP_RESHAPE, o.data(), (uint32_t)o.size(), iv.data(), (uint32_t)iv.size(), 0, -1);
						if (!r) { ok = false; if (err.empty()) err = last_error()->message; }
						else out.x.push_back(r);
					}
					if (ok) { out.lay.kind = L_SPLIT; out.lay.axis = b; out.lay.sizes = osz; done = true; }
					else { for (sk_expr *x : out.x) release(x); out.x.clear(); ok = true; err.clear(); }
				}
			}
			for (auto &z : extra) for (sk_expr *x : z) release(x);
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
		std::vector<const sk_expr *> order, stack;
		for (sk_expr *o : outs) stack.push_back(o);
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
		prepass(order);
		for (const sk_expr *e : order) if (!visit(e)) { if (err.empty()) err = "the partitioner failed"; return false; }
		return true;
	}
};

struct TpPlan {
	std::shared_ptr<Group> grp;
	std::vector<sk_graph *> shards;   /* held */
	std::vector<sk_graph *> planned;  /* held: each device's part with its collectives as stand-ins of their shapes, for placement() (the placer
	                                   * cannot run a host callback: the part runs in pieces around them) */
	std::vector<std::string> devices;
	std::mutex run_mu;                /* (one run of the group at a time: the collectives' points are the group's) */
	int nreduce = 0, ngather = 0;
	std::vector<uint64_t> weights;    /* per device: the bytes of the captured tensors its part reads */
	struct Held {                     /* a resident cache: each device's heads of it, made from the caller's tensor when it is first bound (or bound anew) */
		Resident r;
		const void *key = nullptr;    /* the caller's tensor it was made from: its bytes and shape */
		std::vector<int64_t> shape;
		std::vector<DLManagedTensorVersioned *> shard;
	};
	std::vector<Held> held;
	std::string stages;               /* placement()'s stages of the devices' parts, as last placed for given inputs */
	sk_context *ctx = nullptr;
	~TpPlan()
	{
		if (grp && grp->id && ctx) {   /* (the plugin's memory of the group: its staging, flags and counters) */
			void *f = nullptr;
			if (sk_plugin_symbol(ctx, "ggml", "skein_ggml_tp_release", &f) == SK_OK && f) ((void (*)(int64_t))f)(grp->id);
			clear_error();
		}
		for (sk_graph *s : shards) sk_graph_release(s);
		for (sk_graph *s : planned) sk_graph_release(s);
		for (Held &h : held) for (DLManagedTensorVersioned *m : h.shard) if (m && m->deleter) m->deleter(m);
	}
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


/* x with its collectives replaced by stand-ins of their shapes (an all-reduce: its operand; an all-gather: copies of the block, concatenated and
 * cut to the whole length): what placement() plans for a device */
sk_expr *stand_in(sk_context *ctx, const std::vector<Point> &points, const std::unordered_map<const sk_expr *, int> &cbp, const sk_expr *x, std::unordered_map<const sk_expr *, sk_expr *> &memo)
{
	auto it = memo.find(x);
	if (it != memo.end()) return retain(it->second);
	sk_expr *r = nullptr;
	auto cf = cbp.find(x);
	const sk_expr *cb = cf == cbp.end() ? nullptr : x->op == SKOP_RESULT && x->n == 1 ? x->in[0] : x;
	if (cb && cb->n == 1) {
		const Point &p = points[(size_t)cf->second];
		sk_expr *o = stand_in(ctx, points, cbp, cb->in[0], memo);
		if (!o) return nullptr;
		if (p.kind == 0) r = o;
		else {
			int64_t blk = o->t.dims[p.axis], total = x->t.dims[p.axis];
			if (blk <= 0 || total <= 0) r = o;
			else {
				std::vector<Operand> ops;
				for (int64_t n = 0; n * blk < total; n++) { Operand q; q.e = o; ops.push_back(q); }
				int64_t ax = p.axis;
				sk_expr *c2 = build(ctx, SKOP_CONCAT, ops.data(), (uint32_t)ops.size(), &ax, 1, 0, -1);
				release(o);
				if (!c2) return nullptr;
				std::vector<int64_t> iv;
				for (int a = 0; a < p.axis; a++) { iv.push_back(0); iv.push_back(0); iv.push_back(1); iv.push_back(3); }
				iv.push_back(0); iv.push_back(total); iv.push_back(1); iv.push_back(0);
				Operand q; q.e = c2;
				r = build(ctx, SKOP_SLICE, &q, 1, iv.data(), (uint32_t)iv.size(), 0, -1);
				release(c2);
			}
		}
	} else if (!x->n) r = retain(const_cast<sk_expr *>(x));
	else if (x->op == SKOP_RESULT && x->n == 1) {
		sk_expr *nd = stand_in(ctx, points, cbp, x->in[0], memo);
		if (!nd) return nullptr;
		if (nd == x->in[0]) r = retain(const_cast<sk_expr *>(x));
		else if (sk_expr_result(nd, (size_t)x->iv[0], &r) != SK_OK) r = nullptr;
		release(nd);
	} else {
		std::vector<sk_expr *> ops;
		bool same = true, ok = true;
		for (uint32_t i = 0; i < x->n && ok; i++) { sk_expr *o = stand_in(ctx, points, cbp, x->in[i], memo); if (!o) ok = false; else { ops.push_back(o); if (o != x->in[i]) same = false; } }
		if (ok) {
			if (same) r = retain(const_cast<sk_expr *>(x));
			else if (sk_expr_with_operands(x, ops.data(), ops.size(), &r) != SK_OK) r = nullptr;
		}
		for (sk_expr *o : ops) release(o);
	}
	if (r) memo[x] = retain(r);
	return r;
}

std::shared_ptr<TpPlan> make_plan(sk_graph *g, const std::vector<uint32_t> &req, std::map<std::string, std::string> alias)
{
	auto pl = std::make_shared<TpPlan>();
	pl->ctx = g->ctx;
	pl->devices = json_strings(opt_value(g, "devices"));
	int k = (int)pl->devices.size();
	if (k < 2) { fail(SK_E_VALUE, "The placement 'tensor' needs the devices of its group (two or more; one may be listed several times)"); return nullptr; }
	pl->grp = std::make_shared<Group>();
	pl->grp->k = k;
	std::string to = opt_value(g, "tp_timeout_ms"), lr = opt_value(g, "tp_test_late_rank");
	if (!to.empty()) pl->grp->timeout_ms = std::max<int64_t>(1, strtoll(to.c_str(), nullptr, 10));
	if (!lr.empty()) pl->grp->late_rank = (int)strtol(lr.c_str(), nullptr, 10);
	if (std::string fr = opt_value(g, "tp_test_fail_rank"); !fr.empty()) pl->grp->fail_rank = (int)strtol(fr.c_str(), nullptr, 10);
	if (std::string dr = opt_value(g, "tp_test_delay_rank"), dm = opt_value(g, "tp_test_delay_ms"); !dr.empty() && !dm.empty()) { pl->grp->delay_rank = (int)strtol(dr.c_str(), nullptr, 10); pl->grp->delay_ms = strtoll(dm.c_str(), nullptr, 10); }
	{   /* device collectives (the ggml plugin's, through pinned host memory: tp round 3): every device a ggml device, none listed twice (two parts on one
		 * device take turns there: one would wait at a collective for the other, which cannot start), unless tp_collectives says 'host' */
		std::string mode = opt_value(g, "tp_collectives");
		bool dev = mode != "\"host\"" && mode != "host";
		for (int d = 0; d < k && dev; d++) {
			if (pl->devices[(size_t)d].compare(0, 14, "ggml:ggml-cuda") && pl->devices[(size_t)d].compare(0, 13, "ggml:ggml-cpu")) dev = false;
			if (std::count(pl->devices.begin(), pl->devices.end(), pl->devices[(size_t)d]) > 1) dev = false;
		}
		static std::atomic<int64_t> next_id{ 1 };
		if (dev) pl->grp->id = next_id++;
	}
	std::vector<sk_expr *> outs;
	for (uint32_t i : req) outs.push_back(g->outs[i]);
	/* (a cache is resident only when the output written over it is its attention_kv's new cache: else partitioned again without it) */
	std::unique_ptr<Part> pp;
	std::vector<int> res_of_out;
	for (int attempt = 0; ; attempt++) {
		pp.reset(new Part());
		Part &p = *pp;
		p.ctx = g->ctx; p.k = k;
		p.grp = std::make_shared<Group>();
		p.grp->k = k; p.grp->timeout_ms = pl->grp->timeout_ms; p.grp->late_rank = pl->grp->late_rank; p.grp->fail_rank = pl->grp->fail_rank; p.grp->delay_rank = pl->grp->delay_rank; p.grp->delay_ms = pl->grp->delay_ms; p.grp->id = pl->grp->id;
		for (auto &a : alias) p.aliased.insert(a.second);
		if (!p.run(outs)) { fail(SK_E_VALUE, "The placement 'tensor': %s", p.err.c_str()); return nullptr; }
		res_of_out.assign(req.size(), -1);
		for (size_t q = 0; q < req.size(); q++) {
			const sk_expr *o = outs[q];
			if (o->op != SKOP_RESULT || o->n != 1) continue;
			auto it = p.res_out.find({ o->in[0], (int)o->iv[0] });
			if (it == p.res_out.end()) continue;
			const std::string &on = g->out_names[req[q]];
			if (alias.count(on) && alias[on] == p.resident[(size_t)it->second].name && p.resident[(size_t)it->second].out.empty()) { res_of_out[q] = it->second; p.resident[(size_t)it->second].out = on; }
		}
		std::string bad;
		for (const Resident &r : p.resident) if (r.out.empty()) bad = r.name;
		if (bad.empty()) break;
		for (auto it = alias.begin(); it != alias.end();) it = it->second == bad ? alias.erase(it) : std::next(it);
		if (attempt > 64) { fail(SK_E_INTERNAL, "The placement 'tensor': the resident caches did not settle"); return nullptr; }
	}
	Part &p = *pp;
	pl->grp = p.grp;   /* (the group the callbacks were made with) */
	for (const Resident &r : p.resident) { TpPlan::Held h; h.r = r; h.shard.assign((size_t)k, nullptr); pl->held.push_back(h); }
	for (int d = 0; d < k; d++) {
		std::vector<std::string> names;
		std::vector<sk_expr *> os;
		for (size_t q = 0; q < req.size(); q++) {
			names.push_back(g->out_names[req[q]]);
			if (res_of_out[q] >= 0) { os.push_back(retain(p.v[outs[q]].x[(size_t)d])); continue; }   /* (a resident cache: this device's heads) */
			const std::vector<sk_expr *> *w = p.whole(outs[q]);
			if (!w) { fail(SK_E_VALUE, "The placement 'tensor': %s", p.err.c_str()); return nullptr; }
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
			if (kk == "devices" || kk == "placement" || kk == "device" || kk == "tp_timeout_ms" || kk == "tp_test_late_rank" || kk == "tp_test_fail_rank" || kk == "tp_test_delay_rank" || kk == "tp_test_delay_ms" || kk == "tp_collectives") continue;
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
		{
			std::unordered_map<const sk_expr *, sk_expr *> memo;
			std::vector<sk_expr *> po;
			bool ok = true;
			for (sk_expr *o : s->outs) { sk_expr *r = stand_in(g->ctx, pl->grp->points, p.cb_point, o, memo); if (!r) { ok = false; break; } po.push_back(r); }
			for (auto &mm : memo) release(mm.second);
			sk_graph *ps = ok ? graph_with_outputs(s, s->out_names, po) : nullptr;
			if (!ps) { for (sk_expr *r : po) release(r); return nullptr; }
			pl->planned.push_back(ps);
		}
	}
	pl->nreduce = p.nreduce; pl->ngather = p.ngather;   /* (the outputs' collectives included) */
	return pl;
}

/* the device a shard graph runs on, as sk_devices() names it ("cpu": host memory) */
std::string device_name(const std::string &dev)
{
	size_t c = dev.find(':');
	std::string b = c == std::string::npos ? dev : dev.substr(0, c), n = c == std::string::npos ? "" : dev.substr(c + 1);
	return b == "reference" || n.empty() ? "cpu" : n;
}

/* each device's heads of the caller's cache w: a copy of its block along the head axis, in that device's memory */
bool make_shards(sk_context *ctx, TpPlan &pl, TpPlan::Held &h, const DLManagedTensorVersioned *w)
{
	for (DLManagedTensorVersioned *&m : h.shard) { if (m && m->deleter) m->deleter(m); m = nullptr; }
	DLManagedTensorVersioned *hw = nullptr;
	const DLTensor *src = &w->dl_tensor;
	if (!device_is_host(src->device)) {
		if (sk_transfer(ctx, w, "cpu", &hw) != SK_OK) return false;
		src = &hw->dl_tensor;
	}
	struct Free { DLManagedTensorVersioned *m; ~Free() { if (m && m->deleter) m->deleter(m); } } fh{ hw };
	sk_dtype dt;
	if (sk_dtype_from_dlpack(src->dtype, &dt) != SK_OK || !compact(*src)) { fail(SK_E_VALUE, "The cache '%s' is not a dense tensor", h.r.name.c_str()); return false; }
	int ax = h.r.axis, nd = src->ndim;
	int64_t total = 0;
	for (int64_t z : h.r.sizes) total += z;
	if (ax >= nd || src->shape[ax] != total) { fail(SK_E_SHAPE, "The cache '%s' has %lld heads along axis %d, the plan %lld", h.r.name.c_str(), ax < nd ? (long long)src->shape[ax] : -1LL, ax, (long long)total); return false; }
	int64_t outer = 1, inner = 1;
	for (int a = 0; a < ax; a++) outer *= src->shape[a];
	for (int a = ax + 1; a < nd; a++) inner *= src->shape[a];
	const sk_device_info *devs = nullptr;
	size_t ndev = 0;
	sk_devices(ctx, &devs, &ndev);
	int64_t off = 0;
	for (size_t d = 0; d < pl.devices.size(); d++) {
		int64_t sz = h.r.sizes[d];
		int64_t shape[MAX_NDIM];
		for (int a = 0; a < nd; a++) shape[a] = src->shape[a];
		shape[ax] = sz;
		size_t row = (size_t)sk_dtype_bytes(dt, src->shape[ax] * inner), blk = (size_t)sk_dtype_bytes(dt, sz * inner), at = (size_t)sk_dtype_bytes(dt, off * inner);
		DLManagedTensorVersioned *m = host_tensor(src->dtype, nd, shape, (size_t)outer * blk);
		const uint8_t *sp = (const uint8_t *)src->data + src->byte_offset;
		for (int64_t q = 0; q < outer; q++) memcpy((uint8_t *)m->dl_tensor.data + (size_t)q * blk, sp + (size_t)q * row + at, blk);
		off += sz;
		std::string dn = device_name(pl.devices[d]);
		bool host = dn == "cpu";
		for (size_t i = 0; i < ndev && !host; i++) if (dn == devs[i].name && devs[i].host_accessible) host = true;
		if (!host) {
			DLManagedTensorVersioned *dv = nullptr;
			sk_status st = sk_transfer(ctx, m, dn.c_str(), &dv);
			m->deleter(m);
			if (st != SK_OK) return false;
			m = dv;
		}
		h.shard[d] = m;
	}
	return true;
}

} // namespace

namespace {

/* the plan of these outputs for a call that writes `alias` (output -> input) over its inputs: made once, kept on the graph */
std::shared_ptr<TpPlan> plan_of(sk_graph *g, const std::vector<uint32_t> &req, const std::map<std::string, std::string> &alias)
{
	std::vector<uint32_t> key = req;
	for (size_t i = 0; i < req.size(); i++)
		if (alias.count(g->out_names[req[i]])) { if (key.size() == req.size()) key.push_back(UINT32_MAX); key.push_back((uint32_t)i); }
	std::lock_guard<std::recursive_mutex> l(g->mu);
	auto it = g->tp_plans.find(key);
	if (it != g->tp_plans.end()) return std::static_pointer_cast<TpPlan>(it->second);
	clear_error();
	std::shared_ptr<TpPlan> pl = make_plan(g, req, alias);
	if (!pl) { if (last_status() == SK_OK) fail(SK_E_INTERNAL, "The placement 'tensor'"); return nullptr; }
	g->tp_plans[key] = pl;
	return pl;
}

/* the text of a top-level member of a JSON object (an array or object: brackets matched, strings skipped); "" when absent */
std::string raw_member(const char *j, const char *key)
{
	std::string pat = std::string("\"") + key + "\":";
	int depth = 0;
	for (const char *p = j; *p; p++) {
		if (*p == '"') {
			if (depth == 1 && !strncmp(p, pat.c_str(), pat.size())) {
				const char *v = p + pat.size(), *q = v;
				int dd = 0;
				for (; *q; q++) {
					if (*q == '"') { for (q++; *q && *q != '"'; q++) if (*q == '\\' && q[1]) q++; continue; }
					if (*q == '[' || *q == '{') dd++;
					else if (*q == ']' || *q == '}') { if (--dd == 0) { q++; break; } }
					else if (dd == 0 && (*q == ',')) break;
				}
				return std::string(v, (size_t)(q - v));
			}
			for (p++; *p && *p != '"'; p++) if (*p == '\\' && p[1]) p++;
			continue;
		}
		if (*p == '{' || *p == '[') depth++;
		else if (*p == '}' || *p == ']') depth--;
	}
	return "";
}

struct ShapeView {   /* a tensor's bytes seen with another (smaller) shape: a shard's shape for planning (only the sizes count) */
	DLManagedTensorVersioned m;
	int64_t shape[MAX_NDIM];
};

} // namespace

/* placement() of a tensor-parallel graph: its group, what each device holds of the weights, the resident caches, the collectives of a run, and
 * each device's part as placed there (its stages: the weights, states and activations it holds), planned for a call that writes every output
 * out.<name> over its input <name> (the Generator's states) */
sk_status tp_placement(sk_graph *g, const sk_binding *inputs, size_t n, char **json_out)
{
	std::vector<uint32_t> req;
	for (uint32_t i = 0; i < g->outs.size(); i++) req.push_back(i);
	std::map<std::string, std::string> alias;
	for (uint32_t i = 0; i < g->outs.size(); i++) {
		const std::string &o = g->out_names[i];
		if (o.compare(0, 4, "out.")) continue;
		for (const std::string &in : g->in_names) if (in == o.substr(4)) alias[o] = in;
	}
	std::shared_ptr<TpPlan> pl = plan_of(g, req, alias);
	if (!pl) return last_status();
	std::string stages;
	for (size_t d = 0; n && d < pl->shards.size(); d++) {   /* (no inputs: the stages of the last inputs given; their symbolic sizes have no value) */
		std::vector<sk_binding> bs(inputs, inputs + n);
		std::vector<std::unique_ptr<ShapeView>> views;
		for (const TpPlan::Held &h : pl->held)
			for (sk_binding &b : bs) {
				if (!b.name || h.r.name != b.name || b.value.kind != SK_OPERAND_TENSOR || !b.value.u.tensor) continue;
				std::unique_ptr<ShapeView> v(new ShapeView());
				v->m = *b.value.u.tensor;
				v->m.manager_ctx = nullptr; v->m.deleter = nullptr;
				for (int a = 0; a < v->m.dl_tensor.ndim; a++) v->shape[a] = a == h.r.axis ? h.r.sizes[d] : b.value.u.tensor->dl_tensor.shape[a];
				v->m.dl_tensor.shape = v->shape; v->m.dl_tensor.strides = nullptr;
				b.value.u.tensor = &v->m;
				views.push_back(std::move(v));
			}
		char *sj = nullptr;
		if (sk_graph_placement(pl->planned[d], bs.data(), bs.size(), &sj) != SK_OK) return last_status();
		std::string st = raw_member(sj, "stages");
		sk_free_string(sj);
		if (st.size() > 2) stages += (stages.empty() ? "" : ",") + st.substr(1, st.size() - 2);
	}
	if (n) pl->stages = stages;
	else stages = pl->stages;
	std::string j = "{\"placement\":\"tensor\",\"devices\":[";
	for (size_t d = 0; d < pl->devices.size(); d++) j += (d ? ",\"" : "\"") + pl->devices[d] + "\"";
	j += "],\"weights\":[";
	for (size_t d = 0; d < pl->weights.size(); d++) j += (d ? "," : "") + std::to_string(pl->weights[d]);
	j += "],\"resident\":[";
	for (size_t q = 0; q < pl->held.size(); q++) j += (q ? ",\"" : "\"") + pl->held[q].r.name + "\"";
	j += "],\"all_reduces\":" + std::to_string(pl->nreduce) + ",\"all_gathers\":" + std::to_string(pl->ngather) + ",\"collectives\":[";
	for (size_t q = 0; q < pl->grp->points.size(); q++) {
		const Point &pt = pl->grp->points[q];
		j += (q ? ",{" : "{") + std::string("\"kind\":\"") + (pt.kind ? "all-gather" : "all-reduce") + "\",\"axis\":" + std::to_string(pt.kind ? pt.axis : -1) + ",\"what\":\"" + pt.what + "\"}";
	}
	j += "],\"stages\":[" + stages + "]}";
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
	/* the outputs the call writes over an input (computeInto with the same tensor): the caches that may stay split on the devices */
	std::map<std::string, std::string> alias;
	if (opts && opts->ninto)
		for (size_t i = 0; i < req.size() && i < opts->ninto; i++) {
			const DLManagedTensorVersioned *t = opts->into[i];
			if (!t) continue;
			for (size_t b = 0; b < ninputs; b++)
				if (inputs[b].name && inputs[b].value.kind == SK_OPERAND_TENSOR && inputs[b].value.u.tensor && inputs[b].value.u.tensor->dl_tensor.data == t->dl_tensor.data
					&& inputs[b].value.u.tensor->dl_tensor.byte_offset == t->dl_tensor.byte_offset) {
					alias.emplace(g->out_names[req[i]], inputs[b].name);
					break;
				}
		}
	std::shared_ptr<TpPlan> pl = plan_of(g, req, alias);
	if (!pl) return last_status();
	std::lock_guard<std::mutex> rl(pl->run_mu);
	Group &grp = *pl->grp;
	uint64_t run_no = 0;
	{
		std::lock_guard<std::mutex> l(grp.mu);
		grp.gen++;
		run_no = grp.gen;
		grp.failed = false;
		grp.why.clear();
	}
	int k = grp.k;
	std::vector<std::string> on;
	for (const std::string &n : pl->shards[0]->out_names) on.push_back(n);
	/* each device's bindings and destinations: its heads of the resident caches (made from the caller's tensor when it is new to the plan) */
	std::vector<std::vector<sk_binding>> bs((size_t)k, std::vector<sk_binding>(inputs, inputs + ninputs));
	std::vector<std::vector<DLManagedTensorVersioned *>> into((size_t)k, std::vector<DLManagedTensorVersioned *>(on.size(), nullptr));
	if (opts && opts->ninto) for (size_t i = 0; i < on.size() && i < opts->ninto; i++) into[0][i] = opts->into[i];
	for (TpPlan::Held &h : pl->held) {
		const DLManagedTensorVersioned *w = nullptr;
		size_t bi = 0;
		for (size_t b = 0; b < ninputs; b++) if (inputs[b].name && h.r.name == inputs[b].name && inputs[b].value.kind == SK_OPERAND_TENSOR) { w = inputs[b].value.u.tensor; bi = b; }
		if (!w) return fail(SK_E_UNBOUND, "The input '%s' is not bound", h.r.name.c_str());
		std::vector<int64_t> shape(w->dl_tensor.shape, w->dl_tensor.shape + w->dl_tensor.ndim);
		const void *kk = (const uint8_t *)w->dl_tensor.data + w->dl_tensor.byte_offset;
		if (h.key != kk || h.shape != shape || !h.shard[0]) {
			if (!make_shards(g->ctx, *pl, h, w)) return last_status();
			h.key = kk; h.shape = shape;
		}
		size_t oi = 0;
		for (; oi < on.size() && on[oi] != h.r.out; oi++) {}
		for (int d = 0; d < k; d++) {
			bs[(size_t)d][bi].value.u.tensor = h.shard[(size_t)d];
			if (oi < on.size()) into[(size_t)d][oi] = h.shard[(size_t)d];   /* (written in place: the caller's tensor is not) */
		}
	}
	std::vector<sk_status> st((size_t)k, SK_OK);
	std::vector<std::string> msg((size_t)k);
	auto rank_run = [&](int d, sk_job **jo) -> sk_status {
		std::vector<const char *> o;
		for (const std::string &n : on) o.push_back(n.c_str());
		sk_run_options ro = opts ? *opts : sk_run_options{ sizeof(sk_run_options), nullptr, 0, nullptr, 0, -1 };
		ro.outputs = o.data(); ro.noutputs = o.size();
		bool any = false;
		for (DLManagedTensorVersioned *t : into[(size_t)d]) if (t) any = true;
		ro.into = any ? into[(size_t)d].data() : nullptr; ro.ninto = any ? into[(size_t)d].size() : 0;
		ro.async_min_ns = INT64_MAX;
		ro.flags = 0;   /* (no deferred run, no gathering of calls: every part runs now and is waited for; a device collective's error is read after the run) */
		if (d == grp.late_rank && run_no == 1) return SK_OK;   /* (the test of a device that never arrives: in the group's first run it does not run at all) */
		if (d == grp.delay_rank && grp.delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(grp.delay_ms));
		sk_job *j = nullptr;
		sk_status s = d == grp.fail_rank && run_no == 1 ? fail(SK_E_DEVICE, "test failure (option tp_test_fail_rank)")
		                                                : sk_run(pl->shards[(size_t)d], bs[(size_t)d].data(), bs[(size_t)d].size(), &ro, &j);
		if (s == SK_OK && !jo) {
			sk_job_state js;
			s = sk_job_wait(j, -1, &js);
			if (s == SK_OK && js == SK_JOB_FAILED) { sk_error e; sk_job_error(j, &e); s = e.status != SK_OK ? e.status : SK_E_BACKEND; msg[(size_t)d] = e.message ? e.message : ""; }
			sk_job_release(j);
		} else if (s == SK_OK) *jo = j;
		if (s != SK_OK) {
			if (msg[(size_t)d].empty()) msg[(size_t)d] = last_error()->message;
			if (grp.id) {   /* (the others stop waiting for this device: the group's error in the plugin) */
				void *f = nullptr;
				if (sk_plugin_symbol(g->ctx, "ggml", "skein_ggml_tp_fail", &f) == SK_OK && f) ((void (*)(int64_t, int, int))f)(grp.id, k, d);
			}
			std::lock_guard<std::mutex> l(grp.mu);
			grp.fail_all("device " + std::to_string(d) + " (" + pl->devices[(size_t)d] + ") failed: " + msg[(size_t)d]);
		}
		return s;
	};
	std::vector<std::thread> th;
	for (int d = 1; d < k; d++) th.emplace_back([&, d] { st[(size_t)d] = rank_run(d, nullptr); });
	st[0] = rank_run(0, out);
	if (st[0] == SK_OK && *out) {   /* (rank 0's job, waited for (and its host work pumped) while the others run: a run that failed in it fails the group, which is reset) */
		sk_job_state js;
		sk_status ws = sk_job_wait(*out, -1, &js);   /* (a failed job: its error's status, the state FAILED) */
		if (js == SK_JOB_FAILED || ws != SK_OK) {
			sk_error e;
			sk_job_error(*out, &e);
			st[0] = e.status != SK_OK ? e.status : SK_E_BACKEND;
			msg[0] = e.message ? e.message : "";
			if (grp.id) { void *f = nullptr; if (sk_plugin_symbol(g->ctx, "ggml", "skein_ggml_tp_fail", &f) == SK_OK && f) ((void (*)(int64_t, int, int))f)(grp.id, k, 0); }
			std::lock_guard<std::mutex> l(grp.mu);
			grp.fail_all("device 0 (" + pl->devices[0] + ") failed: " + msg[0]);
		}
	}
	for (auto &t : th) t.join();
	for (int d = 0; d < k; d++)
		if (st[(size_t)d] != SK_OK) {
			if (*out) { sk_job_release(*out); *out = nullptr; }
			if (grp.id) {   /* (the devices' counters and flags back to the start: every part has ended, each wait being bounded) */
				void *f = nullptr;
				if (sk_plugin_symbol(g->ctx, "ggml", "skein_ggml_tp_reset", &f) == SK_OK && f) ((void (*)(int64_t))f)(grp.id);
			}
			std::string why;   /* (every device's own error: the first to fail is not always the first reported) */
			for (int q = 0; q < k; q++) if (st[(size_t)q] != SK_OK) why += (why.empty() ? "" : "; ") + std::string("device ") + std::to_string(q) + " (" + pl->devices[(size_t)q] + "): " + msg[(size_t)q];
			return fail(st[(size_t)d], "tensor-parallel run over %d devices failed: %s", k, why.c_str());
		}
	return SK_OK;
}

} // namespace sk
