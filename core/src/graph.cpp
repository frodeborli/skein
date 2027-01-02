// SPDX-License-Identifier: MIT OR Apache-2.0
/* Graphs: program construction from an expression DAG, plan caching, backend selection, substitution (with_inputs, decompositions),
 * synchronous runs and copies. Ported from ext-buffers-graph (graph.c, backend.c). */
#ifndef _WIN32
#include <unistd.h>
#include <sys/stat.h>
extern char **environ;   /* (POSIX: declared by no header on macOS) */
#endif
#include "graph.h"
#include "kernel.h"
#include "kcost.h"
#include <algorithm>
#include <set>
#include <deque>
#include <unordered_set>
#include <functional>
#include <cstddef>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <unordered_map>
#include <string_view>
#include <dlfcn.h>

namespace sk {
namespace bld { extern thread_local std::map<const sk_expr *, std::vector<int64_t>> *tl_dim_hint, *tl_dim_max; }
extern thread_local const sk_graph *tl_compiling;   /* (below: the graph prepared on this thread) */
/* a node that substitute() made anew in place of x has x's known sizes (the hint of a decomposition per shape) */
static void hint_follow(const sk_expr *x, const sk_expr *nv)
{
	if (!bld::tl_dim_hint || !nv || nv == x) return;
	auto it = bld::tl_dim_hint->find(x);
	if (it != bld::tl_dim_hint->end()) { std::vector<int64_t> d = it->second; (*bld::tl_dim_hint)[nv] = d; }
}

/* the shapes of one run, for a backend that specialises a program with symbolic dimensions: its claims and the decompositions of what it does not
 * claim are decided with the sizes known (sig: the shape signature, part of the cache keys) */
struct ShapeCtx {
	std::string sig;
	std::function<const DLManagedTensorVersioned *(const std::string &)> input;   /* an input tensor by name */
	/* (compiler round 4) a plan made once for a bound: the sizes above are the typical ones, asked of the backend's claims and measured by the cost
	 * model, but the decompositions and fusion get no sizes (the program stays symbolic: its kernels take the rows when they run) */
	bool bounded = false;
	/* (compiler round 4) a bounded plan's inputs at other counts (the ends of the range and around the typical one): a size the same at every
	 * one of them is known to the decompositions and the fusion, one that changes stays unknown (sized_steps()). Without them a step graph
	 * whose rows are 1 in a run (a slot pool's prompt pass) kept its rows unknown in a reshape's result too, and fusion took no group of two
	 * unknown dimensions: the 8B's prompt plan in a slot pool formed no generated kernel (71 per shape). (Two counts are not enough: a size
	 * of ceil(N / 64) is the same at 200 and 201) */
	std::vector<std::function<const DLManagedTensorVersioned *(const std::string &)>> others;
};

/* ---- depth first walk (iterative: a long chain of expressions must not exhaust the stack) ---- */

struct Dfs {
	std::vector<sk_expr *> order;
	std::unordered_map<const sk_expr *, uint32_t> seen;   /* discovery index + 1 (0 while on the stack) */
	const std::map<const sk_expr *, sk_expr *> *stop = nullptr;   /* (compiler 4) nodes visited but not their operands */

	void visit(sk_expr *root)
	{
		struct Frame { sk_expr *o; uint32_t i; };
		std::vector<Frame> stack;

		if (seen.count(root)) return;
		seen[root] = 0;
		stack.push_back({ root, 0 });
		while (!stack.empty()) {
			Frame &f = stack.back();

			if (f.i < f.o->n && !(stop && stop->count(f.o))) {
				sk_expr *c = f.o->in[f.i++];

				if (!seen.count(c)) {
					seen[c] = 0;
					stack.push_back({ c, 0 });
				}
			} else {
				order.push_back(f.o);
				seen[f.o] = (uint32_t)order.size();
				stack.pop_back();
			}
		}
	}
	uint32_t index(const sk_expr *o) const { return seen.at(o) - 1; }
	/* the nodes in the order they were made (substitute(): the replacements are then made in the order of the originals, and a
	 * program's sk_step.made keeps the order it was written in through decompositions) */
	void by_creation()
	{
		std::stable_sort(order.begin(), order.end(), [](const sk_expr *a, const sk_expr *b) { return a->serial < b->serial; });
		for (uint32_t i = 0; i < order.size(); i++) seen[order[i]] = i + 1;
	}
};

Compiled::~Compiled()
{
	if (plan) be->b.free_plan(be->b.state, plan);
	if (front) lookup_front_free(front);   /* (after the plan: it is of the front's program) */
	for (auto &e : ref_plans) reference_backend.free_plan(nullptr, e.second);
	for (sk_expr *e : held) release(e);
}

Bound::~Bound()
{
	for (sk_expr *e : params) release(e);
	for (sk_expr *e : roots) release(e);
}

/* ---- the value ranges of integer steps (round 73) ---- */

namespace {
struct Rng { int64_t lo, hi; };
bool dtype_bounds(int32_t dt, Rng &r)
{
	switch (dt) {
	case SK_BOOL: r = { 0, 1 }; return true;
	case SK_INT2: r = { -2, 1 }; return true;
	case SK_INT4: r = { -8, 7 }; return true;
	case SK_INT8: r = { INT8_MIN, INT8_MAX }; return true;
	case SK_INT16: r = { INT16_MIN, INT16_MAX }; return true;
	case SK_INT32: r = { INT32_MIN, INT32_MAX }; return true;
	case SK_INT64: case SK_UINT64: r = { INT64_MIN, INT64_MAX }; return true;   /* (UInt64 past 2^63: no bound) */
	case SK_UINT2: r = { 0, 3 }; return true;
	case SK_UINT4: r = { 0, 15 }; return true;
	case SK_UINT8: r = { 0, UINT8_MAX }; return true;
	case SK_UINT16: r = { 0, UINT16_MAX }; return true;
	case SK_UINT32: r = { 0, UINT32_MAX }; return true;
	default: return false;
	}
}
int64_t sat(__int128 v) { return v > INT64_MAX ? INT64_MAX : v < INT64_MIN ? INT64_MIN : (int64_t)v; }
Rng mul(Rng a, Rng b)
{
	__int128 c[4] = { (__int128)a.lo * b.lo, (__int128)a.lo * b.hi, (__int128)a.hi * b.lo, (__int128)a.hi * b.hi };
	__int128 lo = c[0], hi = c[0];
	for (__int128 x : c) { lo = x < lo ? x : lo; hi = x > hi ? x : hi; }
	return { sat(lo), sat(hi) };
}
int64_t mag(Rng a) { return std::max(a.lo == INT64_MIN ? INT64_MAX : std::llabs(a.lo), std::llabs(a.hi)); }
}

int bit_length(int64_t v) { int k = 0; for (uint64_t m = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v; m; m >>= 1) k++; return k; }

/* sk_step.has_range, lo, hi of every integer and Bool step of p: from shapes, literal values (FULL, ARANGE) and dtype bounds; an integer
 * CONSTANT (scalars: the values of this program's) by its sign and bit length, which the plan key of a backend that reads the ranges says
 * (constant_buckets(): those whose plans are of the captured memory, SK_BACKEND_CONST_PARAMS, ggml and the placement; others share one plan
 * for every value) */
void value_ranges(sk_step *steps, uint32_t n, const sk_scalar *scalars, bool keep_constants = false)
{
	for (uint32_t i = 0; i < n; i++) {
		sk_step &s = steps[i];
		Rng d, r;
		if (s.has_range && s.kind != SK_STEP_OP) continue;   /* (a stage's operand from elsewhere: as it was) */
		if (keep_constants && s.has_range && s.op == SKOP_CONSTANT) continue;   /* (compiler round 4: a program sized again: its scalars' ranges as they were) */
		s.has_range = 0;
		bool weak_int = s.kind == SK_STEP_OP && s.op == SKOP_CONSTANT && s.dtype < 0 && s.niv >= 2 && s.iv[1] == 1;   /* (a weak integer scalar) */
		if (weak_int) d = { INT64_MIN, INT64_MAX };
		else if (!dtype_bounds(s.dtype, d)) continue;
		r = d;
		auto R = [&](uint32_t j) -> Rng { const sk_step &o = steps[s.operands[j]]; if (o.has_range == 1) return { o.lo, o.hi }; Rng x; if (!dtype_bounds(o.dtype, x)) x = { INT64_MIN, INT64_MAX }; return x; };
		auto known = [&](const sk_step &o, int64_t &cnt) { cnt = 1; if (o.ndim < 0) return false; for (int a = 0; a < o.ndim; a++) { if (o.dims[a] < 0) return false; cnt = sat((__int128)cnt * o.dims[a]); } return true; };
		auto uni = [](Rng a, Rng b) { return Rng{ std::min(a.lo, b.lo), std::max(a.hi, b.hi) }; };
		if (s.kind == SK_STEP_OP) switch (s.op) {
		case SKOP_CONSTANT:
			if (scalars && s.dtype != SK_BOOL) {
				int64_t v = scalars[s.index].i;
				int k = bit_length(v);
				int64_t top = k >= 63 ? INT64_MAX : (((int64_t)1 << k) - 1);
				r = v < 0 ? Rng{ -top, -1 } : Rng{ 0, top };
			}
			break;
		case SKOP_FULL: if (s.niv > 0) r = { s.iv[s.niv - 1], s.iv[s.niv - 1] }; break;
		case SKOP_ARANGE:
			if (s.niv >= 6 && !s.iv[3] && !s.iv[5] && s.iv[4] > 0) { int64_t last = sat((__int128)s.iv[0] + (__int128)(s.iv[4] - 1) * s.iv[2]); r = { std::min(s.iv[0], last), std::max(s.iv[0], last) }; }
			else if (s.niv >= 6 && !s.iv[3] && !(s.iv[5] & 4)) {   /* (dynamic bounds, a fixed step: the values lie between start and stop) */
				uint32_t k = 0;
				Rng a = { s.iv[0], s.iv[0] }, b = { s.iv[1], s.iv[1] };
				if (s.iv[5] & 1) a = R(k++);
				if (s.iv[5] & 2) b = R(k++);
				r = uni(a, b);
			}
			break;
		case SKOP_DIM: { const sk_step &o = steps[s.operands[0]]; if (s.niv && s.iv[0] >= 0 && s.iv[0] < o.ndim && o.dims[s.iv[0]] >= 0) r = { o.dims[s.iv[0]], o.dims[s.iv[0]] }; else r = { 0, d.hi }; break; }
		case SKOP_SHAPE_OF: { const sk_step &o = steps[s.operands[0]]; int64_t c; if (known(o, c) && o.ndim > 0) { r = { INT64_MAX, 0 }; for (int a = 0; a < o.ndim; a++) r = { std::min(r.lo, o.dims[a]), std::max(r.hi, o.dims[a]) }; } else r = { 0, d.hi }; break; }
		case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_FLIP: case SKOP_CONTIGUOUS: case SKOP_TAKE:
		case SKOP_TOPK_VALUES: case SKOP_MAX: case SKOP_SHARD: case SKOP_CLAMP:
			r = R(0); break;
		case SKOP_PAD: r = R(0); if (s.niv) r = uni(r, { s.iv[s.niv - 1], s.iv[s.niv - 1] }); break;
		case SKOP_UPDATE_SLICE: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: r = uni(R(0), R(s.op == SKOP_UPDATE_SLICE ? 1 : 2)); break;
		case SKOP_SET_ROWS: r = uni(R(0), R(2)); break;
		case SKOP_CONCAT: r = R(0); for (uint32_t j = 1; j < s.noperands; j++) r = uni(r, R(j)); break;
		case SKOP_WHERE: {   /* where(a < b, ., .) of a branch that is a or b: that branch's values on its side of the comparison (clamp()'s decomposition) */
			Rng t = R(1), e = R(2);
			const sk_step &c = steps[s.operands[0]];
			Rng cb;
			if (c.kind == SK_STEP_OP && c.op == SKOP_LESS && c.noperands == 2 && dtype_bounds(steps[c.operands[0]].dtype, cb) && steps[c.operands[0]].dtype != SK_BOOL) {
				int32_t l = c.operands[0], g = c.operands[1];
				auto Rs = [&](int32_t k) -> Rng { const sk_step &o = steps[k]; if (o.has_range == 1) return { o.lo, o.hi }; Rng x; if (!dtype_bounds(o.dtype, x)) x = { INT64_MIN, INT64_MAX }; return x; };
				Rng L = Rs(l), G = Rs(g);
				if (s.operands[1] == l) t = { t.lo, std::min(t.hi, sat((__int128)G.hi - 1)) };   /* (l < g: l <= g - 1) */
				if (s.operands[1] == g) t = { std::max(t.lo, sat((__int128)L.lo + 1)), t.hi };
				if (s.operands[2] == l) e = { std::max(e.lo, G.lo), e.hi };                        /* (l >= g) */
				if (s.operands[2] == g) e = { e.lo, std::min(e.hi, L.hi) };
			}
			r = t.lo > t.hi ? e : e.lo > e.hi ? t : uni(t, e);
			break;
		}
		case SKOP_MAXIMUM: { Rng a = R(0), b = R(1); r = { std::max(a.lo, b.lo), std::max(a.hi, b.hi) }; break; }
		case SKOP_TOPK_INDICES: { const sk_step &o = steps[s.operands[0]]; if (s.niv >= 2 && s.iv[1] >= 0 && s.iv[1] < o.ndim && o.dims[s.iv[1]] > 0) r = { 0, o.dims[s.iv[1]] - 1 }; break; }
		case SKOP_CAST: { const sk_step &o = steps[s.operands[0]]; Rng a; if ((o.has_range || dtype_bounds(o.dtype, a)) && o.dtype != SK_FLOAT64) { a = R(0); if (a.lo >= d.lo && a.hi <= d.hi) r = a; } break; }
		case SKOP_NEG: { Rng a = R(0); r = { sat(-(__int128)a.hi), sat(-(__int128)a.lo) }; break; }
		case SKOP_ADD: { Rng a = R(0), b = R(1); r = { sat((__int128)a.lo + b.lo), sat((__int128)a.hi + b.hi) }; break; }
		case SKOP_SUB: { Rng a = R(0), b = R(1); r = { sat((__int128)a.lo - b.hi), sat((__int128)a.hi - b.lo) }; break; }
		case SKOP_MUL: r = mul(R(0), R(1)); break;
		case SKOP_SUM: { int64_t c; const sk_step &o = steps[s.operands[0]], &q = s; int64_t co; if (known(o, co) && known(q, c) && c > 0) { Rng a = mul(R(0), { co / c, co / c }); r = { std::min<int64_t>(0, a.lo), std::max<int64_t>(0, a.hi) }; } break; }
		case SKOP_MATMUL: { const sk_step &o = steps[s.operands[0]]; if (o.ndim >= 1 && o.dims[o.ndim - 1] >= 0) { Rng p = mul(mul(R(0), R(1)), { o.dims[o.ndim - 1], o.dims[o.ndim - 1] }); r = { std::min<int64_t>(0, p.lo), std::max<int64_t>(0, p.hi) }; } break; }
		case SKOP_FLOOR_DIVIDE: { Rng a = R(0), b = R(1); int64_t m = mag(a); r = a.lo >= 0 && b.lo >= 0 ? Rng{ 0, a.hi } : Rng{ -m, m }; break; }
		case SKOP_REMAINDER: case SKOP_FMOD: { Rng a = R(0), b = R(1); int64_t m = mag(b); m = m > 0 ? m - 1 : 0; r = a.lo >= 0 && b.lo >= 0 ? Rng{ 0, std::min(m, a.hi) } : Rng{ -m, m }; break; }
		case SKOP_LESS: case SKOP_EQUAL: r = { 0, 1 }; break;
		case SKOP_BITWISE_AND: { Rng a = R(0), b = R(1); if (a.lo >= 0 && b.lo >= 0) r = { 0, std::min(a.hi, b.hi) }; else if (a.lo >= 0) r = { 0, a.hi }; else if (b.lo >= 0) r = { 0, b.hi }; break; }
		case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: { Rng a = R(0), b = R(1); if (a.lo >= 0 && b.lo >= 0) { uint64_t m = (uint64_t)std::max(a.hi, b.hi), t = 1; while (t <= m && t < ((uint64_t)1 << 62)) t <<= 1; r = { 0, (int64_t)(t - 1) }; if (t >= ((uint64_t)1 << 62)) r = d; } break; }
		case SKOP_SCATTER_ADD: { Rng x = R(0), u = R(2); int64_t m; if (known(steps[s.operands[2]], m)) { Rng a = mul(u, { m, m }); r = { sat((__int128)x.lo + std::min<int64_t>(0, a.lo)), sat((__int128)x.hi + std::max<int64_t>(0, a.hi)) }; } break; }
		default: break;
		}
		if (r.lo > r.hi) r = d;
		s.has_range = r.lo < d.lo || r.hi > d.hi ? 2 : 1;   /* (2: past the dtype, the result wraps; lo, hi the arithmetic's own values) */
		s.lo = r.lo; s.hi = r.hi;
	}
}

void host_value_ranges(const sk_program *p, int64_t bound, int32_t *has, int64_t *lo, int64_t *hi)
{
	std::vector<sk_step> st(p->steps, p->steps + p->nsteps);
	for (sk_step &s : st) {
		if (s.kind == SK_STEP_OP && s.op != SKOP_CONSTANT) { s.has_range = 0; continue; }
		if ((s.kind == SK_STEP_INPUT || (s.kind == SK_STEP_OP && s.op == SKOP_CONSTANT)) && s.has_range == 1 && (s.lo <= INT32_MIN || s.hi >= INT32_MAX) && bound > 0) { s.lo = std::max(s.lo, -bound); s.hi = std::min(s.hi, bound); }
		/* a captured integer tensor in host memory (a backend whose plans are of the captured memory, SK_BACKEND_CONST_PARAMS: p->params): its values */
		const DLManagedTensorVersioned *t = s.kind == SK_STEP_PARAM && p->params && s.index >= 0 && (uint32_t)s.index < p->nparams ? p->params[s.index] : nullptr;
		if (t && s.has_range == 1 && (t->dl_tensor.device.device_type == kDLCPU || t->dl_tensor.device.device_type == kDLCUDAHost) && t->dl_tensor.dtype.lanes == 1
		    && (t->dl_tensor.dtype.code == kDLInt || t->dl_tensor.dtype.code == kDLUInt) && (t->dl_tensor.dtype.bits == 8 || t->dl_tensor.dtype.bits == 16 || t->dl_tensor.dtype.bits == 32 || t->dl_tensor.dtype.bits == 64)) {
			const DLTensor &d = t->dl_tensor;
			int64_t n = 1;
			bool dense = true;
			for (int a = 0; a < d.ndim; a++) n *= d.shape[a];
			if (d.strides) for (int a = d.ndim - 1, want = 1; a >= 0; want *= (int)d.shape[a], a--) if (d.shape[a] != 1 && d.strides[a] != want) dense = false;
			if (dense && n > 0 && n <= ((int64_t)1 << 24)) {
				const uint8_t *b = (const uint8_t *)d.data + d.byte_offset;
				bool u = d.dtype.code == kDLUInt;
				int64_t lo = INT64_MAX, hi = INT64_MIN;
				for (int64_t q = 0; q < n; q++) {
					int64_t v;
					switch (d.dtype.bits) {
					case 8: v = u ? (int64_t)((const uint8_t *)b)[q] : (int64_t)((const int8_t *)b)[q]; break;
					case 16: v = u ? (int64_t)((const uint16_t *)b)[q] : (int64_t)((const int16_t *)b)[q]; break;
					case 32: v = u ? (int64_t)((const uint32_t *)b)[q] : (int64_t)((const int32_t *)b)[q]; break;
					default: v = u && ((const uint64_t *)b)[q] > (uint64_t)INT64_MAX ? INT64_MAX : ((const int64_t *)b)[q]; break;
					}
					lo = std::min(lo, v); hi = std::max(hi, v);
				}
				s.lo = lo; s.hi = hi;
			}
		}
	}
	for (sk_step &s : st) if (s.kind == SK_STEP_OP && s.op == SKOP_CONSTANT) s.kind = SK_STEP_PARAM;   /* (kept as narrowed: value_ranges() keeps leaves) */
	value_ranges(st.data(), p->nsteps, nullptr);
	for (uint32_t i = 0; i < p->nsteps; i++) { has[i] = st[i].has_range; lo[i] = st[i].lo; hi[i] = st[i].hi; }
}

/* the plan key's part of the integer CONSTANTs' values: their signs and bit lengths, which value_ranges() reads */
static void constant_buckets(const Prog &prog, const std::vector<sk_scalar> &scalars, std::string &key)
{
	for (const sk_step &s : prog.steps) {
		if (s.kind != SK_STEP_OP || s.op != SKOP_CONSTANT || s.dtype == SK_BOOL || (size_t)s.index >= scalars.size()) continue;
		Rng d;
		if (s.dtype < 0 ? !(s.niv >= 2 && s.iv[1] == 1) : !dtype_bounds(s.dtype, d)) continue;
		int64_t v = scalars[s.index].i;
		key.push_back((char)(bit_length(v) + (v < 0 ? 64 : 0)));
	}
}

/* ---- building a program ---- */

static sk_expr *rebuild(sk_context *ctx, const sk_expr *x, std::vector<sk_expr *> &ops);

/* (compiler round 2) common subexpressions: a primitive operation of the same operands, attributes and type as one made before it is that one
 * (a model's layers each cast the same positions or slot indices: once a step). Leaves stay apart (a constant's value is the run's), named
 * operations and external nodes too (their attributes), and labelled nodes (taps). False: nothing shared, res untouched; else res the roots */
static bool cse(const std::vector<sk_expr *> &roots, std::vector<sk_expr *> &res)
{
	Dfs d;
	for (sk_expr *r : roots) d.visit(r);
	d.by_creation();
	std::unordered_map<const sk_expr *, sk_expr *> memo;   /* node -> its node after sharing (held when it differs) */
	std::unordered_map<std::string, sk_expr *> seen;
	bool any = false;
	auto keyable = [](const sk_expr *x) {
		if (x->label || SKOP_IS_NAMED(x->op)) return false;
		switch (x->op) {
		/* (only values: not the graph's leaves, not a host step, not an update of a value a backend may write in place (a pool's rows, a scatter
		 * into a destination); named operations (random bits, slot pools, loops) not at all; Philox of one seed and offset is one draw by its
		 * contract, an Rng's draws differ in their offsets) */
		case SKOP_EXTERNAL: case SKOP_RESULT: case SKOP_INPUT: case SKOP_CONSTANT: case SKOP_CALLBACK:
		case SKOP_SCATTER_ADD: case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: case SKOP_UPDATE_SLICE: return false;
		case SKOP_FULL: case SKOP_ARANGE: return true;
		default: return x->op < SKOP_FIRST_NAMED && x->n > 0;
		}
	};
	std::unordered_set<const sk_expr *> root(roots.begin(), roots.end());   /* (a result the graph names keeps its node: equal results stay two) */
	for (sk_expr *x : d.order) {
		std::vector<sk_expr *> ops(x->n);
		bool changed = false;
		for (uint32_t k = 0; k < x->n; k++) { auto it = memo.find(x->in[k]); ops[k] = it != memo.end() ? it->second : x->in[k]; if (ops[k] != x->in[k]) changed = true; }
		sk_expr *y = x;
		if (keyable(x)) {
			std::string key((const char *)&x->op, sizeof x->op);
			int32_t hdr[4] = { x->t.dtype, x->t.ndim, x->t.weak, (int32_t)x->n };
			key.append((const char *)hdr, sizeof hdr);
			if (x->t.ndim > 0) key.append((const char *)x->t.dims, sizeof(int64_t) * (size_t)x->t.ndim);
			key.append((const char *)&x->fv, sizeof x->fv);
			for (int64_t v : x->iv) key.append((const char *)&v, sizeof v);
			key.push_back('|');
			for (sk_expr *o : ops) key.append((const char *)&o, sizeof o);
			auto it = root.count(x) ? seen.end() : seen.find(key);
			if (it != seen.end()) { y = retain(it->second); any = true; }
			else {
				if (changed && !(y = rebuild(x->ctx, x, ops))) { for (auto &kv : memo) release(kv.second); clear_error(); return false; }
				seen[key] = y;
			}
		} else if (changed && !(y = rebuild(x->ctx, x, ops))) { for (auto &kv : memo) release(kv.second); clear_error(); return false; }
		if (y != x) memo[x] = y;   /* (a reference memo holds) */
	}
	if (!any) { for (auto &kv : memo) release(kv.second); return false; }
	for (sk_expr *r : roots) { auto it = memo.find(r); res.push_back(retain(it != memo.end() ? it->second : r)); }
	for (auto &kv : memo) release(kv.second);
	return true;
}

/* (cleanup round 1) whether x is read from a block-quantised tensor, through views, casts and takes (a mixture's chosen experts) */
static bool block_quantised(const sk_expr *x)
{
	for (int d = 0; x && d < 32; d++) {
		if (is_quant(x->t.dtype) && x->t.dtype != SK_Q8_1) return true;
		switch (x->op) {
		case SKOP_CAST: case SKOP_PERMUTE_DIMS: case SKOP_RESHAPE: case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_TAKE:
			x = x->n ? x->in[0] : nullptr; break;
		default: return false;
		}
	}
	return false;
}

/* (cleanup round 1) the operand of x that reads a quantised activation at this level (quantised_level()), else -1: x @ w with w block-quantised and x
 * a float value of whole blocks of 32 in its last dimension (what Q8_1 quantises), not quantised already; matmul_nbits's x at level 2 */
static int quantised_operand(const sk_expr *x, int level)
{
	int a = -1;
	if (x->op == SKOP_MATMUL && x->n == 2 && block_quantised(x->in[1]) && !block_quantised(x->in[0])) a = 0;
	else if (level >= 2 && x->ext && x->ext->name == "matmul_nbits" && x->n >= 1) a = 0;
	if (a < 0) return -1;
	const sk_expr *v = x->in[a];
	if (v->t.dtype != SK_FLOAT32 && v->t.dtype != SK_FLOAT16 && v->t.dtype != SK_BFLOAT16) return -1;
	if (v->t.ndim < 1 || v->t.dims[v->t.ndim - 1] <= 0 || v->t.dims[v->t.ndim - 1] % 32) return -1;
	if (v->op == SKOP_CAST && v->n == 1 && v->in[0]->op == SKOP_CAST && v->in[0]->t.dtype == SK_Q8_1) return -1;   /* (written by the graph) */
	return a;
}

static uint64_t options_gen(const sk_graph *g);
int quantised_level(const sk_graph *g)
{
	const uint64_t gen = options_gen(g);   /* (per run: the settings' generation, as policy_key_of()) */
	if (gen && g->q8_gen == gen) return g->q8l;
	int level = 0;
	auto see = [&](const std::string &o) {
		if (o.compare(0, 9, "numerics=") && o.find(".numerics=") == std::string::npos) return;
		std::string v = o.substr(o.find('=') + 1);
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		level = std::max(level, v == "llama.cpp" ? 1 : v == "mixed" || v == "auto" ? 2 : 0);
	};
	/* (the settings graph_options() is made of, without a placed graph's budgets: asking project_caps() here arranged the project before the
	 * graph's program was bound, and the arrangement kept that graph's estimate of nothing, project_arrange.phpt) */
	for (const std::string &o : project_policy(g)) see(o);
	for (const std::string &o : g->options) see(o);
	{
		std::lock_guard<std::mutex> l(g->config->mu);   /* (every stage's: a placed graph's stages each resolve their own) */
		for (const std::string &o : g->config->kv) see(o);
		for (auto &st : g->config->stage) for (const std::string &o : st.second) see(o);
	}
	if (gen) { const_cast<sk_graph *>(g)->q8l = level; const_cast<sk_graph *>(g)->q8_gen = gen; }   /* (g->mu held by every caller) */
	return level;
}


/* (cleanup round 1) roots with the activation quantisations of quantised_level() written in (rebuilt per node, as cse()); false: none */
static bool quantise_activations(const std::vector<sk_expr *> &roots, int level, std::vector<sk_expr *> &res)
{
	Dfs d;
	for (sk_expr *r : roots) d.visit(r);
	d.by_creation();
	std::unordered_map<const sk_expr *, sk_expr *> memo, q8;   /* node -> its node after (held when it differs); an activation -> its read-back (held) */
	bool any = false, ok = true;
	for (sk_expr *x : d.order) {
		std::vector<sk_expr *> ops(x->n);
		bool changed = false;
		for (uint32_t k = 0; k < x->n; k++) { auto it = memo.find(x->in[k]); ops[k] = it != memo.end() ? it->second : x->in[k]; if (ops[k] != x->in[k]) changed = true; }
		int a = quantised_operand(x, level);
		if (a >= 0) {
			sk_expr *v = ops[(size_t)a], *&r = q8[v];
			if (!r) {
				Operand o[1];
				o[0].e = v;
				sk_expr *f = v->t.dtype == SK_FLOAT32 ? retain(v) : build(x->ctx, SKOP_CAST, o, 1, nullptr, 0, 0, SK_FLOAT32), *q = nullptr;
				if (f) { o[0].e = f; q = build(x->ctx, SKOP_CAST, o, 1, nullptr, 0, 0, SK_Q8_1); }
				if (q) { o[0].e = q; r = build(x->ctx, SKOP_CAST, o, 1, nullptr, 0, 0, v->t.dtype); }
				if (f) release(f);
				if (q) release(q);
				if (!r) { q8.erase(v); ok = false; break; }
			}
			ops[(size_t)a] = r;
			changed = any = true;
		}
		if (!changed) continue;
		sk_expr *y = rebuild(x->ctx, x, ops);
		if (!y) { ok = false; break; }
		memo[x] = y;
	}
	if (ok && any) for (sk_expr *r : roots) { auto it = memo.find(r); res.push_back(retain(it != memo.end() ? it->second : r)); }
	for (auto &kv : memo) release(kv.second);
	for (auto &kv : q8) release(kv.second);
	if (!ok) clear_error();
	return ok && any;
}

/* (compiler 4, item A) Autocast of a training step, as torch's autocast (its op lists, torch/csrc/autograd/autocast_mode.cpp, PyTorch, BSD-3-Clause;
 * mapped onto Skein's operations, not copied): the dtype of each value, decided here once for every backend.
 * - lower precision (1): products, convolutions and attention (matmul, conv2d, attention and their gradients): float operands in the lower dtype (BFloat16;
 *   Float16 for a model whose weights are Float16: sk_low_dtype()), the result too (Float32 sums);
 * - Float32 (2), the sensitive set: exp, log, pow, reciprocal, sum, prod, softmax, the norms, the losses, AdamW (master weights and moments) and
 *   their gradients: BFloat16 operands widened to Float32;
 * - everything else (0) in its operands' dtype; mixed BFloat16 and Float32 operands promote to Float32, but for a linear layer's bias (a
 *   Float32 value broadcast over a BFloat16 product's rows, as torch's linear casts its bias): the bias in BFloat16.
 * Each value is cast once per dtype (a weight's BFloat16 copy shared by the forward product, dx and dW: autocast's weight cache). A product read
 * only by its widening cast writes Float32 (the backend's: its sums are Float32). The graph's outputs keep their dtypes. Only a step that
 * updates weights (an optimizer's update in the graph) or a graph of grad()'s (sk_expr::grad): torch's autocast region is the training step's
 * forward and backward pass. One switch point: autocast_level() */
static int autocast_class(const sk_expr *x)
{
	if (SKOP_IS_NAMED(x->op) && x->ext) {
		const std::string &n = x->ext->name;
		if (n == "conv2d" || n == "conv2d_grad") return 1;
		if (n == "softmax" || n == "softmax_grad" || n == "layer_norm" || n == "layer_norm_grad" || n == "rms_norm" || n == "rms_norm_grad" || n == "group_norm"
			|| n == "group_norm_grad" || n == "batch_norm" || n == "batch_norm_grad" || n == "cross_entropy" || n == "cross_entropy_grad" || n == "adamw"
			|| n == "softplus" || n == "log_softmax") return 2;
		/* (attention and its gradient: lower precision, as torch's autocast lists scaled_dot_product_attention: q, k and v in BFloat16, a
		 * fused qkv product and its bias stored so for the backward pass, half the bytes) */
		if (n == "attention" || n == "attention_grad") return 1;
		return 0;
	}
	switch (x->op) {
	case SKOP_MATMUL: return x->iv.size() >= 1 && x->iv[0] == SK_PRECISION_HIGHEST ? 0 : 1;
	case SKOP_ATTENTION: return 1;   /* (the primitive's forward: as the named one's) */
	case SKOP_EXP: case SKOP_LOG: case SKOP_POW: case SKOP_RECIPROCAL: case SKOP_SUM: case SKOP_PROD: return 2;
	default: return 0;
	}
}

static bool autocast_values(const std::vector<sk_expr *> &roots, std::vector<sk_expr *> &res)
{
	Dfs d;
	for (sk_expr *r : roots) d.visit(r);
	d.by_creation();
	bool training = false;
	for (sk_expr *x : d.order) if (x->grad || (SKOP_IS_NAMED(x->op) && x->ext && x->ext->name == "adamw")) { training = true; break; }
	if (!training) return false;
	/* (the lower dtype: sk_low_dtype()'s rule over the graph's given values, Float16 for a model whose weights are Float16) */
	bool f16 = false, b16 = false;
	for (sk_expr *x : d.order) if (x->n == 0 && x->t.ndim >= 2) { f16 = f16 || x->t.dtype == SK_FLOAT16; b16 = b16 || x->t.dtype == SK_BFLOAT16; }
	const int low = sk_low_dtype(f16, b16);
	std::unordered_map<const sk_expr *, sk_expr *> memo;                       /* node -> its node after (held when it differs) */
	std::map<std::pair<const sk_expr *, int>, sk_expr *> casts;               /* (value, dtype) -> its cast (held): each once */
	auto floaty = [low](int dt) { return dt == SK_FLOAT32 || dt == low; };
	/* widened: a value every reader of which computes in Float32 (the sensitive set, an output, or an operation whose own readers all do): an
	 * operation of the other class computes it in Float32 too (a product's bias added where the sum goes on to attention or a norm), and a product
	 * read only so writes Float32 (its widening cast is its only reader) */
	std::unordered_map<const sk_expr *, std::vector<const sk_expr *>> readers;
	for (sk_expr *x : d.order) for (uint32_t k = 0; k < x->n; k++) readers[x->in[k]].push_back(x);
	std::unordered_set<const sk_expr *> root_set(roots.begin(), roots.end()), widened;
	for (size_t i = d.order.size(); i-- > 0;) {
		const sk_expr *x = d.order[i];
		if (!floaty(x->t.dtype)) continue;
		bool all = true, some = false;
		if (root_set.count(x) && x->t.dtype == SK_FLOAT32) some = true;
		else if (root_set.count(x)) all = false;
		auto it = readers.find(x);
		if (it != readers.end()) for (const sk_expr *c : it->second) {
			some = true;
			const int k = autocast_class(c);
			if (!(k == 2 || (k == 0 && widened.count(c)))) { all = false; break; }
		}
		if (all && some) widened.insert(x);
	}
	/* (a rearrangement of a value, a weight's transpose: the value cast and rearranged again, its bytes converted in their own order, one copy for
	 * every rearrangement of it: the forward's W^T and dx's W) */
	auto moves = [](const sk_expr *v) { return !SKOP_IS_NAMED(v->op) && (v->op == SKOP_PERMUTE_DIMS || v->op == SKOP_RESHAPE || v->op == SKOP_BROADCAST_TO || v->op == SKOP_SLICE || v->op == SKOP_CONTIGUOUS) && v->n >= 1; };
	/* (pushed through the rearrangements to the value rearranged, cast once in its bytes' order: a weight's BFloat16 copy shared by the forward's
	 * product and dx's, an activation's by the forward's product and dW's (which then keeps the copy for the backward pass, not the Float32
	 * value: autocast's saved BFloat16 input), and a widening to the value that is widened, which its producer can write in Float32 itself) */
	auto pushed = [&](const sk_expr *, int) { return true; };
	std::function<sk_expr *(sk_expr *, int)> cast_to = [&](sk_expr *v, int dt) -> sk_expr * {
		sk_expr *&c = casts[{ v, dt }];
		if (c) return c;
		sk_expr *made = nullptr;
		/* (a widening of a value of that dtype, a BFloat16 weight cast to Float32 as written: that value itself, exactly; a cast of the widening was a
		 * copy of the weight, which the placement counted as weights of their own) */
		if (!SKOP_IS_NAMED(v->op) && v->op == SKOP_CAST && v->n == 1 && v->in[0]->t.dtype == dt && v->t.dtype == SK_FLOAT32) { made = retain(v->in[0]); casts[{ v, dt }] = made; return made; }
		if (moves(v) && floaty(v->in[0]->t.dtype) && pushed(v, dt)) {
			sk_expr *in0 = cast_to(v->in[0], dt);
			if (!in0) return nullptr;
			std::vector<sk_expr *> ops(v->in, v->in + v->n);
			ops[0] = in0;
			made = rebuild(v->ctx, v, ops);
		} else { Operand o[1]; o[0].e = v; made = build(v->ctx, SKOP_CAST, o, 1, nullptr, 0, 0, dt); }
		casts[{ v, dt }] = made;
		return made;
	};
	auto elems = [](const sk_expr *v) { int64_t n = 1; for (int a = 0; a < v->t.ndim; a++) n = v->t.dims[a] < 0 ? -1 : n * v->t.dims[a]; return n; };
	bool any = false, ok = true;
	for (sk_expr *x : d.order) {
		if (x->n == 0) continue;
		std::vector<sk_expr *> ops(x->n);
		bool changed = false;
		for (uint32_t k = 0; k < x->n; k++) { auto it = memo.find(x->in[k]); ops[k] = it != memo.end() ? it->second : x->in[k]; if (ops[k] != x->in[k]) changed = true; }
		/* (a value of the backward read outside it, by the update or an output: in its dtype as written, as torch's .grad of a Float32 parameter is
		 * Float32, rounded once from the BFloat16 product; clip_grad_norm_ squares it in Float32. Narrowed, the clip norm's squares and the clipped
		 * gradient were BFloat16 products: compiler round 4, autocast_grad_boundary.phpt. A named operation (AdamW's update) reads the narrow
		 * value: it computes in Float32 from it, the same numbers, and no Float32 copy is made for it) */
		if (!x->grad && !SKOP_IS_NAMED(x->op))
			for (uint32_t k = 0; k < x->n; k++) {
				const int wdt = x->in[k]->t.dtype;
				if (!x->in[k]->grad || ops[k]->t.dtype == wdt || !floaty(wdt) || !floaty(ops[k]->t.dtype)) continue;
				sk_expr *c = cast_to(ops[k], wdt);
				if (!c) { ok = false; break; }
				ops[k] = c;
				changed = true;
			}
		if (!ok) break;
		/* (a cast to the dtype its operand had, an identity as written: the value as autocast made it, not a widening) */
		if (!SKOP_IS_NAMED(x->op) && x->op == SKOP_CAST && x->n == 1 && x->t.dtype == x->in[0]->t.dtype && floaty(x->t.dtype) && ops[0] != x->in[0]) {
			memo[x] = retain(ops[0]);
			any = true;
			continue;
		}
		int cls = autocast_class(x);
		/* (a product of Float32 values that only Float32 readers read: as written, its backend rounds the operands to BFloat16 itself at this
		 * precision and writes the Float32 sums where they are read, its bias added in its epilogue) */
		if (cls == 1 && widened.count(x)) { bool f = true; for (uint32_t k = 0; k < x->n; k++) f = f && ops[k]->t.dtype != low; if (f) cls = 0; }
		int want = cls == 1 ? low : cls == 2 ? SK_FLOAT32 : -1;
		if (cls == 0 && x->n >= 2 && floaty(x->t.dtype)) {   /* (mixed float operands: promoted, but for a bias of a product's rows) */
			int nb = 0, nf = 0;
			for (uint32_t k = 0; k < x->n; k++) { if (ops[k]->t.dtype == low) nb++; else if (ops[k]->t.dtype == SK_FLOAT32) nf++; }
			if (nb && nf) {
				want = SK_FLOAT32;
				if ((x->op == SKOP_ADD || x->op == SKOP_SUB) && x->n == 2 && !widened.count(x)) {
					const int b = ops[0]->t.dtype == low ? 0 : 1;
					const sk_expr *f = ops[1 - b];
					const int64_t nfv = elems(f), nbv = elems(ops[b]);
					if (nfv > 0 && nbv > 0 && nfv < nbv && f->t.ndim >= 1 && ops[b]->t.ndim >= 1 && nfv == f->t.dims[f->t.ndim - 1] && f->t.dims[f->t.ndim - 1] == ops[b]->t.dims[ops[b]->t.ndim - 1])
						want = low;   /* (a linear layer's bias) */
				}
			}
		}
		if (want >= 0)
			for (uint32_t k = 0; k < x->n; k++) {
				if (!floaty(ops[k]->t.dtype) || ops[k]->t.dtype == want) continue;
				if (x->op == SKOP_POW && k == 1) continue;
				sk_expr *c = cast_to(ops[k], want);
				if (!c) { ok = false; break; }
				ops[k] = c;
				changed = true;
			}
		if (!ok) break;
		if (!changed) continue;
		sk_expr *y = rebuild(x->ctx, x, ops);
		if (!y) { ok = false; break; }
		/* (a backward operation of the Float32 set whose result was written in the lower dtype: the gradient of a value stored so, rounded to it
		 * as torch's is (the gradient of a BFloat16 tensor is BFloat16: autocast's cast back in its backward). Kept in Float32, cross_entropy's
		 * gradient of BFloat16 logits was 0.0031 from the reference, cross_entropy_kernel.phpt) */
		if (x->grad && cls == 2 && !x->results && x->t.dtype == low && y->t.dtype == SK_FLOAT32) {
			Operand o[1]; o[0].e = y;
			sk_expr *r = build(x->ctx, SKOP_CAST, o, 1, nullptr, 0, 0, low);
			release(y);
			if (!r) { ok = false; break; }
			y = r;
		}
		memo[x] = y;
		any = true;
	}
	if (ok && any)
		for (sk_expr *r : roots) {
			auto it = memo.find(r);
			sk_expr *v = it != memo.end() ? it->second : r;
			if (v->t.dtype != r->t.dtype && floaty(v->t.dtype) && floaty(r->t.dtype)) { sk_expr *c = cast_to(v, r->t.dtype); if (!c) { ok = false; break; } res.push_back(retain(c)); }
			else res.push_back(retain(v));
		}
	if (!ok) { for (sk_expr *r : res) release(r); res.clear(); }
	for (auto &kv : memo) release(kv.second);
	for (auto &kv : casts) if (kv.second) release(kv.second);
	if (!ok) clear_error();
	return ok && any;
}

Bound *bound_graph(const std::vector<sk_expr *> &roots, const std::vector<sk_dim_range> &ranges, int q8_level, int autocast)
{
	std::vector<sk_expr *> q, ac, res;
	bool quantised = q8_level > 0 && quantise_activations(roots, q8_level, q);
	const std::vector<sk_expr *> &in0 = quantised ? q : roots;
	bool cast = autocast > 0 && autocast_values(in0, ac);
	const std::vector<sk_expr *> &in = cast ? ac : in0;
	Bound *b;
	if (cse(in, res)) {   /* (compiler round 2) shared subexpressions once */
		b = bound_build(res, ranges);
		for (sk_expr *r : res) release(r);
	} else b = bound_build(in, ranges);
	for (sk_expr *r : q) release(r);
	for (sk_expr *r : ac) release(r);
	if (b) { b->q8_level = q8_level; b->autocast = autocast; }
	return b;
}

Bound *bound_build(const std::vector<sk_expr *> &roots, const std::vector<sk_dim_range> &ranges)
{
	Dfs d;
	std::unique_ptr<Bound> b(new Bound);
	auto prog = std::make_shared<Prog>();
	std::map<std::string, sk_expr *> names;
	std::vector<int32_t> expr_slot;
	std::vector<std::vector<int32_t>> slot_lists;
	std::vector<std::vector<int64_t>> iv_lists;
	std::string extkeys;
	uint32_t nscalars = 0;

	for (sk_expr *r : roots) d.visit(r);
	std::vector<uint32_t> made(d.order.size());   /* (each step's place among the steps by the order their expressions were made) */
	{
		std::vector<uint32_t> ix(d.order.size());
		for (uint32_t i = 0; i < ix.size(); i++) ix[i] = i;
		std::stable_sort(ix.begin(), ix.end(), [&](uint32_t a, uint32_t b) { return d.order[a]->made < d.order[b]->made; });
		for (uint32_t r = 0; r < ix.size(); r++) made[ix[r]] = r;
	}
	expr_slot.resize(d.order.size());
	slot_lists.resize(d.order.size());
	iv_lists.resize(d.order.size());
	prog->dims.assign(d.order.size() * MAX_NDIM, 0);
	prog->dimnames.resize(d.order.size());
	for (uint32_t oi = 0; oi < d.order.size(); oi++) {
		sk_expr *x = d.order[oi];
		sk_step s{};

		s.made = made[oi];
		s.op = x->op;
		s.op_name = op_names[x->op];
		if (x->op == SKOP_INPUT) {
			auto it = names.find(x->name);

			if (it != names.end() && it->second != x) { fail(SK_E_VALUE, "Two different inputs are named '%s': name them apart (new Input('left', ...), a layer's input: new Linear(8, 4, input: 'left')), or pass one Input to both to share it", x->name); return nullptr; }
			names[x->name] = x;
			s.kind = SK_STEP_INPUT;
			s.index = (int32_t)b->names.size();
			b->names.push_back(x->name);
			b->in_step.push_back((int32_t)prog->steps.size());
			b->input_nodes.push_back(x);
			if (x->dim_names) {   /* copied: a plan outlives the inputs of the graph that made it */
				for (int q = 0; q < x->t.ndim; q++) {
					if (x->dim_names[q]) { prog->strs.emplace_back(new std::string(x->dim_names[q])); prog->dimnames[oi].push_back(prog->strs.back()->c_str()); }
					else prog->dimnames[oi].push_back(nullptr);
				}
			}
		} else if (x->op == OP_TENSOR) {
			s.kind = SK_STEP_PARAM;
			s.op = SKOP_CONSTANT;   /* not an operation: PARAM steps are identified by their kind */
			s.op_name = "tensor";
			s.index = (int32_t)b->params.size();
			b->params.push_back(retain(x));
			prog->params.push_back(x->tensor);
			prog->param_paths.push_back(x->origin_path);
			prog->param_offsets.push_back(x->origin_off);
		} else {
			for (uint32_t j = 0; j < x->n; j++) slot_lists[oi].push_back(expr_slot[d.index(x->in[j])]);
			s.kind = SK_STEP_OP;
			if (x->op == SKOP_CAST && x->n == 1 && x->in[0]->op == SKOP_CAST && x->in[0]->t.dtype == SK_Q8_1) b->has_q8_1 = true;
			iv_lists[oi].assign(x->iv.begin(), x->iv.end());
			s.fv = x->fv;
			if (x->ext) {   /* an external node or a named operation */
				s.name = x->ext->name.c_str();
				s.attrs = x->ext->attrs.v.data();
				s.nattrs = (uint32_t)x->ext->attrs.v.size();
				s.decomposable = SKOP_IS_NAMED(x->op) || x->ext->decompose != nullptr;
				if (s.decomposable) b->has_named = true;
				prog->exts.push_back(x->ext);
				if (x->op == SKOP_SCAN) { Bound *bb = scan_body(x->ctx, x); s.body = bb ? &bb->prog->p : nullptr; }
				if (x->op == SKOP_WHILE_LOOP || x->op == SKOP_COND) { Bound *bb = ctl_body(x); s.body = bb ? &bb->prog->p : nullptr; }
				extkeys.append(x->ext->key);
				extkeys.push_back(0);
				x->ext->attrs.key(extkeys);
				extkeys.push_back(0);
			}
			if (x->op == SKOP_CONSTANT) {   /* the value is a run-time parameter: it must not make plans differ */
				s.index = (int32_t)nscalars++;
				b->scalars.push_back({ x->iv[0], x->fv });
				iv_lists[oi][0] = 0;
				if (x->t.dtype >= 0) iv_lists[oi][1] = 0;   /* the kind only matters while the dtype is unknown */
				s.fv = 0;
			}
		}
		s.dtype = x->t.dtype;
		s.ndim = x->t.ndim;
		for (int i = 0; i < x->t.ndim; i++) prog->dims[oi * MAX_NDIM + i] = x->t.dims[i];
		expr_slot[oi] = (int32_t)prog->steps.size();
		prog->steps.push_back(s);
		prog->step_expr.push_back(x);
	}
	/* outputs */
	{
		std::vector<int32_t> comp_of_slot(prog->steps.size(), 0);

		for (sk_expr *o : roots) {
			int32_t sl = expr_slot[d.index(o)];
			const sk_step &st = prog->steps[sl];

			b->roots.push_back(retain(o));
			b->out_slot.push_back(sl);
			if (st.kind == SK_STEP_INPUT) { b->amap.push_back({ ALIAS_INPUT, st.index }); continue; }
			if (st.kind == SK_STEP_PARAM) { b->amap.push_back({ ALIAS_PARAM, st.index }); continue; }
			if (!comp_of_slot[sl]) { prog->outs.push_back(sl); comp_of_slot[sl] = (int32_t)prog->outs.size(); }
			b->amap.push_back({ ALIAS_COMPUTED, comp_of_slot[sl] - 1 });
		}
	}
	/* the pointers into the arrays, now that they do not move */
	{
		size_t nslots = 0, niv = 0;

		for (auto &l : slot_lists) nslots += l.size();
		for (auto &l : iv_lists) niv += l.size();
		prog->slots.reserve(nslots);
		prog->ivs.reserve(niv);
		for (uint32_t i = 0; i < prog->steps.size(); i++) {
			sk_step &s = prog->steps[i];

			s.operands = prog->slots.data() + prog->slots.size();
			s.noperands = (uint32_t)slot_lists[i].size();
			prog->slots.insert(prog->slots.end(), slot_lists[i].begin(), slot_lists[i].end());
			s.iv = prog->ivs.data() + prog->ivs.size();
			s.niv = (uint32_t)iv_lists[i].size();
			prog->ivs.insert(prog->ivs.end(), iv_lists[i].begin(), iv_lists[i].end());
			s.dims = &prog->dims[i * MAX_NDIM];
			s.dim_names = prog->dimnames[i].empty() ? nullptr : prog->dimnames[i].data();
		}
	}
	prog->ranges = ranges;
	value_ranges(prog->steps.data(), (uint32_t)prog->steps.size(), b->scalars.empty() ? nullptr : b->scalars.data());
	prog->p.nsteps = (uint32_t)prog->steps.size();
	prog->p.steps = prog->steps.data();
	prog->p.nparams = (uint32_t)b->params.size();
	prog->p.ninputs = (uint32_t)b->names.size();
	prog->p.nscalars = nscalars;
	prog->p.noutputs = (uint32_t)prog->outs.size();
	prog->p.outputs = prog->outs.data();
	prog->p.ndim_ranges = (uint32_t)prog->ranges.size();
	prog->p.dim_ranges = prog->ranges.data();
	/* the structure of the program is the key of its plan: never the values of captured tensors */
	for (const sk_step &s : prog->steps) {
		int32_t hdr[5] = { (int32_t)s.kind, s.op, s.index, s.dtype, s.ndim };

		b->key.append((const char *)hdr, sizeof hdr);
		if (s.ndim > 0) b->key.append((const char *)s.dims, sizeof(int64_t) * s.ndim);
		b->key.append((const char *)&s.noperands, sizeof s.noperands);
		if (s.noperands) b->key.append((const char *)s.operands, sizeof(int32_t) * s.noperands);
		b->key.append((const char *)&s.niv, sizeof s.niv);
		if (s.niv) b->key.append((const char *)s.iv, sizeof(int64_t) * s.niv);
		b->key.append((const char *)&s.fv, sizeof s.fv);
		if (s.dim_names) for (int q = 0; q < s.ndim; q++) { if (s.dim_names[q]) b->key.append(s.dim_names[q]); b->key.push_back(0); }
	}
	{
		uint32_t nc = prog->p.noutputs;
		b->key.append((const char *)&nc, sizeof nc);
		if (nc) b->key.append((const char *)prog->outs.data(), sizeof(int32_t) * nc);
	}
	for (const sk_dim_range &r : prog->ranges) { b->key.append(r.name); b->key.push_back(0); b->key.append((const char *)&r.min, 24); }
	b->key.append(extkeys);
	b->prog = prog;
	return b.release();
}

/* ---- substitution (with_inputs, decompositions) ---- */

static sk_expr *value_node(sk_context *ctx, const sk_operand &v)
{
	switch (v.kind) {
	case SK_OPERAND_EXPR: return v.u.expr ? retain(v.u.expr) : nullptr;
	case SK_OPERAND_TENSOR: return tensor_new(ctx, v.u.tensor);
	case SK_OPERAND_INT: return constant_new(ctx, 2, v.u.i, (double)v.u.i, -1);
	case SK_OPERAND_FLOAT: return constant_new(ctx, 3, 0, v.u.f, -1);
	case SK_OPERAND_BOOL: return constant_new(ctx, 1, v.u.b, v.u.b, -1);
	}
	return nullptr;
}

/* a rebuilt node: inference again (it may now know more), except for the leaves whose type is their own */
static sk_expr *rebuild(sk_context *ctx, const sk_expr *x, std::vector<sk_expr *> &ops)
{
	if (SKOP_IS_NAMED(x->op)) return named_node(ctx, x->op, ops.data(), (uint32_t)ops.size(), x->ext->attrs.v.data(), x->ext->attrs.v.size(), x);
	if (x->op == SKOP_FULL || x->op == SKOP_ARANGE || x->op == SKOP_EXTERNAL || x->op == SKOP_RESULT) {
		Type t = x->t;
		if (x->op == SKOP_RESULT && SKOP_IS_NAMED(ops[0]->op) && (size_t)x->iv[0] < ops[0]->ext->outputs.size()) t = ops[0]->ext->outputs[(size_t)x->iv[0]];   /* inferred again */
		for (sk_expr *o : ops) retain(o);
		sk_expr *r = expr_new(ctx, x->op, t, ops.data(), (uint32_t)ops.size(), x->iv.data(), (uint32_t)x->iv.size(), x->fv);
		r->ext = x->ext;
		return r;
	}
	std::vector<Operand> o(ops.size());
	for (size_t j = 0; j < ops.size(); j++) o[j].e = ops[j];
	return build(ctx, x->op, o.data(), (uint32_t)o.size(), x->iv.data(), (uint32_t)x->iv.size(), x->fv, x->op == SKOP_CAST || x->op == SKOP_BITCAST ? x->t.dtype : -1);
}

/* a node rebuilt by fusion takes the place of the one it replaces among the steps (but never before its operands': a kernel's result, new, is made late). Only fusion's rewrite keeps places: the other rewrites' nodes (a checkpointed loop's recompute) are made in the order they are built */
static sk_expr *rebuild_placed(sk_context *ctx, const sk_expr *x, std::vector<sk_expr *> &ops)
{
	uint64_t before = expr_serial_now();
	sk_expr *r = rebuild(ctx, x, ops);
	if (r && r->serial > before) {
		uint64_t m = x->made;
		for (sk_expr *o : ops) if (o->op != SKOP_CONSTANT) m = std::max(m, o->made);   /* (a constant is not computed: no place to come after; see the kernels' places in for_backend) */
		r->made = m;
	}
	return r;
}

bool substitute(sk_context *ctx, const sk_binding *bindings, size_t nb, const std::vector<sk_expr *> &roots, std::vector<sk_expr *> &results,
	const std::vector<std::string> *known_inputs, const std::set<const sk_expr *> *expand, const std::map<const sk_expr *, sk_expr *> *replace, bool placed)
{
	Dfs d;
	/* (compiler 4) without bindings, a replaced node's operands are not walked: a generated kernel's part, its operands replaced by themselves
	 * (kgen's expand_named()), was walked back to the model's inputs at every try of a group, a part of it or a split (Qwen3-0.6B's first step:
	 * 300 of them, 0.5 s) */
	if (replace && !nb) d.stop = replace;
	RopeMemoScope rope_tables;   /* (the expansion's ropes share their tables) */
	std::unordered_map<const sk_expr *, sk_expr *> memo;                     /* node -> its replacement (owned) */
	std::unordered_map<const sk_expr *, std::vector<sk_expr *>> xout;        /* a node with several results -> the outputs of its decomposition (owned) */
	std::vector<bool> used(nb, false);
	bool ok = true;

	for (sk_expr *r : roots) d.visit(r);
	d.by_creation();
	for (uint32_t oi = 0; oi < d.order.size() && ok; oi++) {
		sk_expr *x = d.order[oi], *nv = nullptr;

		if (replace) {
			auto rit = replace->find(x);
			if (rit != replace->end()) { memo[x] = retain(rit->second); continue; }
		}

		if (expand && x->op == SKOP_RESULT) {
			auto it = xout.find(x->in[0]);

			if (it != xout.end()) {
				size_t k = (size_t)x->iv[0];

				if (k >= it->second.size() || !it->second[k]) {
					fail(SK_E_INTERNAL, "The decomposition of '%s' does not provide result %zu", x->in[0]->ext->name.c_str(), k);
					ok = false;
					break;
				}
				memo[x] = retain(it->second[k]);
				hint_follow(x, memo[x]);
				continue;
			}
		}
		if (x->op == SKOP_INPUT) {
			const sk_binding *bnd = nullptr;

			for (size_t i = 0; i < nb; i++) if (bindings[i].name && !strcmp(bindings[i].name, x->name)) { bnd = &bindings[i]; used[i] = true; }
			if (bnd) {
				nv = value_node(ctx, bnd->value);
				if (!nv) {
					if (last_status() == SK_OK) fail(SK_E_TYPE, "An input can be replaced by a tensor, an expression, an int, a float or a bool");
					ok = false;
					break;
				}
			} else nv = retain(x);
		} else if (x->n == 0) {
			nv = retain(x);
		} else {
			std::vector<sk_expr *> ops(x->n);
			bool changed = false;

			for (uint32_t j = 0; j < x->n; j++) {
				ops[j] = memo.at(x->in[j]);
				if (ops[j] != x->in[j]) changed = true;
			}
			if (expand && expand->count(x) && x->op == SKOP_CAST && x->in[0]->op == SKOP_CAST && x->in[0]->t.dtype == SK_Q8_1 && memo.count(x->in[0]->in[0])) {
				/* an activation quantisation read back, removed (numerics 'exact'): the quantised value's source, in this cast's dtype */
				sk_expr *y = memo.at(x->in[0]->in[0]);
				int f = y->op == SKOP_CAST && y->n == 1 ? y->in[0]->t.dtype : -1;   /* (y an exact widening of a value of this cast's dtype: that value) */
				if (f == x->t.dtype && y->t.dtype == SK_FLOAT32 && (f == SK_FLOAT16 || f == SK_BFLOAT16)) nv = retain(y->in[0]);
				else if (y->t.dtype == x->t.dtype) nv = retain(y);
				else {
					Operand o[1];
					o[0].e = y;
					if (!(nv = build(ctx, SKOP_CAST, o, 1, x->iv.data(), (uint32_t)x->iv.size(), x->fv, x->t.dtype))) { ok = false; break; }
				}
			} else if (expand && expand->count(x) && SKOP_IS_NAMED(x->op)) {
				std::vector<sk_expr *> outs;

				clear_error();
				if (!decompose_named(ctx, x, ops, outs)) { ok = false; break; }
				if (named_noutputs(x->op) == 1) nv = outs[0];   /* the value itself */
				else { xout[x] = outs; nv = outs.size() == 1 && outs[0] ? retain(outs[0]) : nullptr; }   /* (a scan, cond ... of one result is a value itself
				                                                                                    * when it is not projected by a result: a root of grad()'s) */
			} else if (expand && expand->count(x) && x->op == SKOP_EXTERNAL && x->ext->decompose) {
				std::vector<sk_expr *> outs(x->ext->outputs.size(), nullptr);
				sk_status st;

				clear_error();
				st = x->ext->decompose(x->ext->user_data, ctx, (const sk_expr *const *)ops.data(), ops.size(), x->ext->attrs.v.data(), x->ext->attrs.v.size(), outs.data(), outs.size());
				if (st != SK_OK) {
					for (sk_expr *o : outs) release(o);
					if (last_status() == SK_OK) fail(st, "The decomposition of '%s' failed", x->ext->name.c_str());
					ok = false;
					break;
				}
				xout[x] = outs;
				nv = nullptr;
			} else if (changed && x->op == SKOP_EXTERNAL) {
				std::vector<sk_expr *> cp(ops);

				for (uint32_t j = 0; j < x->n; j++) {
					/* a scalar bound to an input of a model takes the dtype that the input declared */
					sk_expr *c = cp[j];
					int odt = x->in[j]->t.dtype;

					if (c->op != SKOP_CONSTANT || c->t.dtype >= 0 || odt < 0) continue;
					if (is_int(odt) && c->t.weak == 2 && !int_fits(odt, c->iv[0])) {
						fail(SK_E_VALUE, "%" PRId64 " is out of range for %s, the dtype of input %u of '%s'", c->iv[0], dtname(odt), j, x->ext->name.c_str());
						ok = false;
						break;
					}
					cp[j] = constant_new(ctx, (int)(c->iv[1] + 1), c->iv[0], c->fv, odt);
					memo[cp[j]] = cp[j];   /* owned through the memo, released at the end */
				}
				if (ok) nv = placed ? rebuild_placed(ctx, x, cp) : rebuild(ctx, x, cp);
			} else if (changed) {
				nv = placed ? rebuild_placed(ctx, x, ops) : rebuild(ctx, x, ops);
				if (!nv) { ok = false; break; }
			} else {
				nv = retain(x);
			}
		}
		if (!ok) break;
		if (nv && nv != x && x->label && !nv->label) nv->label = strdup(x->label);   /* (a label survives a rebuild) */
		hint_follow(x, nv);
		memo[x] = nv;
	}
	if (ok) {
		results.clear();
		for (sk_expr *r : roots) {
			if (!memo.at(r)) { fail(SK_E_INTERNAL, "A node of several results is a root: take one of them"); ok = false; break; }
			results.push_back(retain(memo.at(r)));
		}
		if (!ok) { for (sk_expr *r : results) release(r); results.clear(); }
		/* every binding must name an input of the trees */
		for (size_t i = 0; i < nb && ok; i++) {
			bool found = used[i];

			if (!found && known_inputs) for (const std::string &k : *known_inputs) if (k == bindings[i].name) found = true;
			if (!found) {
				fail(SK_E_VALUE, "Unknown input '%s'", bindings[i].name ? bindings[i].name : "");
				for (sk_expr *r : results) release(r);
				results.clear();
				ok = false;
			}
		}
	}
	for (auto &kv : memo) if (kv.second) release(kv.second);
	for (auto &kv : xout) for (sk_expr *o : kv.second) release(o);
	return ok;
}

/* ---- devices and backend selection ---- */

bool device_is_host(const DLDevice &d)
{
	return d.device_type == kDLCPU || d.device_type == kDLCUDAHost || d.device_type == kDLROCMHost || d.device_type == kDLCUDAManaged;
}

static bool backend_lists(BackendRec *r, const DLDevice *dev)
{
	const sk_backend_device *ds;
	size_t n = 0;

	if (!r->b.devices) return !dev;
	if (backend_devices(r, &ds, &n) != SK_OK) return false;
	for (size_t i = 0; i < n; i++) {
		if (!dev ? !strcmp(ds[i].name, "cpu") : (ds[i].dlpack_device_type == dev->device_type && ds[i].dlpack_device_id == dev->device_id)) return true;
	}
	return false;
}

std::string device_name_of(const DLDevice &d)
{
	char buf[64];

	if (device_is_host(d)) return "cpu";
	/* (compiler 4) the names found before, while the backends are the same ones: a backend's list of devices is asked of the plugin and copied
	 * (with the host's memory read again), for every backend before this one, at each call. A placed training step asked it of each tensor it
	 * binds on the device (whole_program_stage(): 461 of the chess model's, 0.17 ms a step on the 3090) */
	struct Named { int32_t type, id; size_t backends; std::string name; };
	thread_local std::vector<Named> named;
	const size_t nb = backend_count();
	for (const Named &x : named) if (x.type == (int32_t)d.device_type && x.id == d.device_id && x.backends == nb) return x.name;
	auto keep = [&](std::string n) { if (named.size() >= 16) named.erase(named.begin()); named.push_back({ (int32_t)d.device_type, d.device_id, nb, n }); return n; };
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds;
		size_t n = 0;

		if (r->b.devices && backend_devices(r, &ds, &n) == SK_OK) {
			for (size_t k = 0; k < n; k++) if (ds[k].dlpack_device_type == d.device_type && ds[k].dlpack_device_id == d.device_id) return keep(ds[k].name);
		}
	}
	snprintf(buf, sizeof buf, "dlpack:%d:%d", (int)d.device_type, (int)d.device_id);
	return buf;   /* (not kept: a device a backend may list later) */
}

static bool supports(BackendRec *r, const sk_program *p, char *why, size_t n)
{
	if (why && n) why[0] = 0;
	return !r->b.supports || r->b.supports(r->b.state, p, why, n);
}

/* The policy of a plan: the policy keys of the graph's options (prefer, matmul_precision, deterministic, fused_kernels: taken out of what the backend
 * gets), else what prefer implies (sk_prefer). The resolved values are part of the plan key. */
const char *numerics_name(int32_t n);

struct Policy {
	int32_t prio = 0, prec = 0, det = -1, fused = -1;
	int32_t num = -1;                               /* the numerics of activation quantisations (SK_NUMERICS_*; -1 unset: as written) */
	std::string device;                             /* the option "device" (what the numerics 'auto' resolve for; empty: the backend's first) */
	int32_t batching = -1; int64_t max_batch = 0;   /* dynamic batching (run.cpp): 0 dynamic, 1 off (-1: unset); rows per run (0: unset). Not part of the plans */
	int64_t max_batch_tokens = -1;                  /* tokens per coalesced run (rows times the sizes of the batched inputs' other symbolic dimensions); 0 no cap, -1 unset */
	std::string record;                             /* (round 99) plan: a recorded plan (sk_graph_plan_json) a deterministic graph replays. Not part of the plans' key */
	bool replan = false;                            /* (round 99) replan: a recorded plan that cannot be replayed exactly (a device missing, another build of Skein or
	                                                 * a plugin) or a device failing at run time is a warning and a new plan, not an error. Not part of the plans' key */
	std::string key() const { return std::string(1, (char)('0' + prio)) + (char)('0' + prec) + (char)('0' + det) + (char)('0' + fused) + (char)('0' + num); }
	void apply(sk_program &p) const { p.prefer = prio; p.matmul_precision = prec; p.deterministic = det; p.fused_kernels = fused; p.numerics = num; p.device = device.empty() ? nullptr : interned(device); }
	std::string json() const
	{
		return std::string("{\"prefer\":\"") + sk_prefer_name((sk_prefer)prio) + "\",\"matmul_precision\":\"" + sk_precision_name((sk_precision)prec)
			+ "\",\"deterministic\":" + (det ? "true" : "false") + ",\"fused_kernels\":" + (fused ? "true" : "false") + ",\"numerics\":" + (num > 0 ? std::string("\"") + numerics_name(num) + "\"" : std::string("null")) + "}";
	}
};

const char *numerics_name(int32_t n)
{
	return n == SK_NUMERICS_EXACT ? "exact" : n == SK_NUMERICS_LLAMACPP ? "llama.cpp" : n == SK_NUMERICS_AUTO ? "auto" : n == SK_NUMERICS_MIXED ? "mixed" : "as written";
}

/* (see graph.h) 'auto' keeps the quantisations where the device has integer products of Q8_1 activations (SK_DEVICE_Q8_1_PRODUCTS) and prefer is
 * 'speed'; 'mixed' on such a device under any prefer; 'llama.cpp' and as written everywhere */
int32_t numerics_for(int32_t num, int32_t prio, BackendRec *be, const std::string &device)
{
	if (num != SK_NUMERICS_AUTO && num != SK_NUMERICS_MIXED) return num;
	if ((num == SK_NUMERICS_AUTO && prio != SK_PREFER_SPEED) || !be || !be->b.devices) return SK_NUMERICS_EXACT;
	const sk_backend_device *ds = nullptr;
	size_t n = 0;
	if (backend_devices(be, &ds, &n) != SK_OK) { clear_error(); return SK_NUMERICS_EXACT; }
	int d = device_index(be, ds, n, device);
	return d >= 0 && (ds[d].flags & SK_DEVICE_Q8_1_PRODUCTS) ? SK_NUMERICS_MIXED : SK_NUMERICS_EXACT;
}

static bool policy_value(const std::string &k, std::string v, Policy &pol)
{
	if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
	auto flag = [&](int32_t &f) {
		if (v == "true" || v == "1") f = 1;
		else if (v == "false" || v == "0") f = 0;
		else if (v == "default" || v.empty()) f = -1;
		else { fail(SK_E_VALUE, "The policy key %s is true or false, not '%s'", k.c_str(), v.c_str()); return false; }
		return true;
	};
	if (k == "prefer") { sk_prefer p; if (sk_prefer_parse(v.c_str(), &p) != SK_OK) return false; pol.prio = p; return true; }
	if (k == "matmul_precision") { sk_precision p; if (sk_precision_parse(v.c_str(), &p) != SK_OK) return false; pol.prec = p; return true; }
	if (k == "deterministic") return flag(pol.det);
	if (k == "fused_kernels") return flag(pol.fused);
	if (k == "numerics") {
		if (v == "exact") pol.num = SK_NUMERICS_EXACT;
		else if (v == "llama.cpp") pol.num = SK_NUMERICS_LLAMACPP;
		else if (v == "auto") pol.num = SK_NUMERICS_AUTO;
		else if (v == "mixed") pol.num = SK_NUMERICS_MIXED;
		else if (v == "default" || v.empty()) pol.num = -1;
		else { fail(SK_E_VALUE, "numerics is 'exact', 'llama.cpp', 'mixed' or 'auto', not '%s'", v.c_str()); return false; }
		return true;
	}
	if (k == "batching") {
		if (v == "dynamic") pol.batching = 0;
		else if (v == "off") pol.batching = 1;
		else if (v == "default" || v.empty()) pol.batching = -1;
		else { fail(SK_E_VALUE, "batching is 'dynamic' or 'off', not '%s'", v.c_str()); return false; }
		return true;
	}
	if (k == "max_batch" || k == "max_batch_tokens") {
		char *end = nullptr;
		long long n = k == "max_batch" && v == "auto" ? 0 : strtoll(v.c_str(), &end, 10);   /* (round 103) max_batch 'auto' (0): measured per stage */
		if (v.empty() || (end && *end) || n < 0) { fail(SK_E_VALUE, "%s is a number of %s (%s), not '%s'", k.c_str(), k == "max_batch" ? "rows" : "tokens", k == "max_batch" ? "0 or 'auto': measured" : "0: no cap", v.c_str()); return false; }
		(k == "max_batch" ? pol.max_batch : pol.max_batch_tokens) = n;
		return true;
	}
	if (k == "replan") { int32_t f = -1; if (!flag(f)) return false; pol.replan = f > 0; return true; }
	if (k == "plan") {
		if (v.empty() || v == "default") { pol.record.clear(); return true; }
		skj *d = skj_parse(v.c_str());
		bool ok = d && d->kind == SKJ_OBJ && skj_get(d, "plans");
		skj_free(d);
		if (!ok) { fail(SK_E_VALUE, "plan is a recorded plan (Project::plan(), sk_graph_plan_json(): a JSON object with \"plans\"), not '%.80s'", v.c_str()); return false; }
		pol.record = v;
		return true;
	}
	return true;
}

static bool is_policy_key(const std::string &k) { return k == "prefer" || k == "matmul_precision" || k == "deterministic" || k == "fused_kernels" || k == "numerics" || k == "batching" || k == "max_batch" || k == "max_batch_tokens" || k == "plan" || k == "replan"; }

/* (round 99) the batcher's policy of a recorded plan ({"batching": {"batching", "max_batch", "max_batch_tokens"}}); parsed once per record */
static bool record_batching(const std::string &rec, int32_t &bt, int64_t &mb, int64_t &mt)
{
	struct B { bool ok; int32_t bt; int64_t mb, mt; };
	static std::mutex mu;
	static std::unordered_map<std::string, B> seen;
	std::lock_guard<std::mutex> l(mu);
	auto it = seen.find(rec);
	if (it == seen.end()) {
		B x{ false, -1, 0, -1 };
		skj *d = skj_parse(rec.c_str());
		const skj *b = d ? skj_get(d, "batching") : nullptr;
		if (b && b->kind == SKJ_OBJ) {
			const skj *v = skj_get(b, "batching");
			x.bt = v && v->kind == SKJ_STR && !strcmp(v->str, "off") ? 1 : 0;
			x.mb = skj_int(skj_get(b, "max_batch"), 8);
			x.mt = skj_int(skj_get(b, "max_batch_tokens"), 0);
			x.ok = true;
		}
		skj_free(d);
		if (seen.size() > 64) seen.clear();
		it = seen.emplace(rec, x).first;
	}
	if (!it->second.ok) return false;
	bt = it->second.bt; mb = it->second.mb; mt = it->second.mt;
	return true;
}

/* false after fail() */
static bool resolve_policy(sk_context *ctx, std::vector<std::string> &opts, Policy &pol)
{
	pol = Policy();
	for (size_t i = 0; i < opts.size();) {
		size_t eq = opts[i].find('=');
		std::string k = eq == std::string::npos ? opts[i] : opts[i].substr(0, eq);
		if (k == "device" && eq != std::string::npos) { pol.device = opts[i].substr(eq + 1); if (pol.device.size() >= 2 && pol.device.front() == '"') pol.device = pol.device.substr(1, pol.device.size() - 2); }
		if (!is_policy_key(k)) { i++; continue; }
		if (!policy_value(k, opts[i].substr(eq + 1), pol)) return false;
		opts.erase(opts.begin() + (long)i);
	}
	(void)ctx;   /* (round 60: no settings of the context; a project's are in the options) */
	if (!pol.prio) pol.prio = SK_PREFER_DEFAULT;
	if (!pol.prec) pol.prec = pol.prio == SK_PREFER_ACCURACY ? SK_PRECISION_HIGHEST : pol.prio == SK_PREFER_BALANCE ? SK_PRECISION_HIGH : SK_MATMUL_PRECISION_DEFAULT;
	if (pol.det < 0) pol.det = pol.prio == SK_PREFER_ACCURACY;
	if (pol.det && !pol.record.empty()) {   /* (round 99) a recorded plan replayed: the batcher's policy it was recorded with (the batch composition is an input) */
		int32_t bt = -1; int64_t mb = 0, mt = -1;
		if (record_batching(pol.record, bt, mb, mt)) { pol.batching = bt; pol.max_batch = mb; pol.max_batch_tokens = mt; }
	}
	if (pol.fused < 0) pol.fused = pol.prio != SK_PREFER_ACCURACY;
	if (pol.num < 0) pol.num = SK_NUMERICS_AS_WRITTEN;
	if (pol.batching < 0) pol.batching = 0;
	if (!pol.max_batch && pol.det) pol.max_batch = 8;   /* (round 103) unset: 0, 'auto', each stage's rows a pass measured (run.cpp, Batcher::cap()); a
	                                                   * deterministic recipe keeps the fixed default of 8 (a recorded plan's batcher policy holds it) */
	if (pol.max_batch_tokens < 0) pol.max_batch_tokens = 0;
	return true;
}

bool apply_policy_of(std::vector<std::string> opts, sk_program &p)
{
	Policy pol;
	if (!resolve_policy(nullptr, opts, pol)) return false;
	pol.apply(p);
	return true;
}

static std::string option_of(const std::vector<std::string> &opts, const char *key)
{
	size_t n = strlen(key);
	for (const std::string &o : opts) if (!o.compare(0, n, key) && o.size() > n && o[n] == '=') {
		std::string v = o.substr(n + 1);
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		return v;
	}
	return "";
}

/* g's options, then its configured settings; a pipeline stage's graph (and a graph on one device: the one stage of its pipeline) adds what is
 * configured for its stage, by index then by device */
std::vector<std::string> graph_options(const sk_graph *g, bool with_caps)
{
	std::vector<std::string> o = project_policy(g);   /* (the project's settings first: the graph's own win) */
	o.insert(o.end(), g->options.begin(), g->options.end());
	int st = g->stage >= 0 ? g->stage : placement_requested(g->options) ? -1 : 0;
	std::string dev = st >= 0 ? option_of(g->options, "device") : std::string();
	{
		std::lock_guard<std::mutex> l(g->config->mu);
		o.insert(o.end(), g->config->kv.begin(), g->config->kv.end());
		auto add = [&](const std::string &sel) { auto it = g->config->stage.find(sel); if (it != g->config->stage.end()) o.insert(o.end(), it->second.begin(), it->second.end()); };
		if (st >= 0) add(std::to_string(st));
		if (!dev.empty()) add(dev);
	}
	if (st < 0 && with_caps) {   /* a placed graph in a project with budgets (an explicit project: arranged with its other placed graphs): placed within them */
		std::string caps = project_caps(g);
		if (!caps.empty()) o.push_back("project_caps=" + caps);
		std::string pc = project_cache(g);
		if (!pc.empty()) o.push_back("project_cache=\"" + pc + "\"");
	}
	return o;
}

/* (compiler 4) the one switch point of autocast_values(): on (1) where the plan's matmul precision is 'medium' or lower, resolved as the plan's
 * policy is (resolve_policy: the setting matmul_precision from any of the places a setting comes from, else what prefer implies: 'accuracy'
 * 'highest', 'balance' 'high', 'speed' 'medium'); 'high' and 'highest' keep the values as written. Not on the reference backend: it computes
 * the graph as written, the oracle of every other (torch's autocast is per device type, and off on the CPU unless asked for) */
int autocast_level(const sk_graph *g)
{
	if (g->backend == "reference") return 0;
	/* (the options without the project's budgets: those are its arrangement, which plans the graph's bound, and this is asked while it is bound:
	 * project_caps() then found no program and arranged the graph as 0 KB, project_arrange.phpt) */
	std::vector<std::string> o = graph_options(g, false);
	Policy pol;
	if (!resolve_policy(g->ctx, o, pol)) { clear_error(); return 0; }
	if (pol.prec > SK_PRECISION_MEDIUM) return 0;
	/* (torch's autocast is per device type, off on the CPU unless asked for) not where the graph runs on a CPU: the device it names, or a backend
	 * that has no other. On ggml-cpu the BFloat16 values were rounding: control.phpt's while_loop 0.00094 off, grad.phpt's attention 0.0059 */
	/* (a placed graph: the devices its option lists; all of them CPUs, as a step given ggml-cpu alone: placement_widened_weights.phpt counted the
	 * weights' BFloat16 copies as weights of their own) */
	for (const std::string &op : o) if (!op.compare(0, 8, "devices=")) {
		const std::string v = op.substr(8);
		bool cpu = false, other = false;
		for (size_t i = 0; i < backend_count(); i++) {
			const sk_backend_device *ds = nullptr;
			size_t n = 0;
			if (backend_devices(backend_at(i), &ds, &n) != SK_OK) { clear_error(); continue; }
			for (size_t j = 0; j < n; j++) if (ds[j].name && v.find(ds[j].name) != std::string::npos) (ds[j].kind == SK_DEVICE_KIND_CPU ? cpu : other) = true;
		}
		if (cpu && !other) return 0;
	}
	if (BackendRec *be = backend_find(g->backend.c_str())) {
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (backend_devices(be, &ds, &n) != SK_OK) { clear_error(); return 1; }
		bool other = false;
		for (size_t i = 0; i < n; i++) {
			if (!pol.device.empty() && ds[i].name && pol.device == ds[i].name) return ds[i].kind == SK_DEVICE_KIND_CPU ? 0 : 1;
			other = other || ds[i].kind != SK_DEVICE_KIND_CPU;
		}
		if (!other) return 0;
	}
	return 1;
}

/* how sk_run batches g's runs: coalescing on (batching 'dynamic' and not deterministic: a run's numerics would depend on its company), rows and tokens
 * per run: the graph's settings, then what is configured for its stage `stage` (its index, or its device) */
std::atomic<uint64_t> settings_gen{1};
std::atomic<int64_t> runs_live{0};
thread_local bool tl_measuring = false;
thread_local int64_t tl_runs_here = 0;
thread_local bool tl_compile_thread = false;   /* (compiler 4) libskein's compile thread (compile_loop()) */
thread_local std::chrono::steady_clock::time_point tl_compile_t0;   /* (compiler 4) when this thread's outermost compile began (prepare()) */
std::atomic<uint64_t> run_starts{0};

/* (round 88) the generation of the settings a graph's options are made of, 0 when they are not only those (a placed graph's options carry its
 * project's budgets) */
static uint64_t options_gen(const sk_graph *g)
{
	int st = g->stage >= 0 ? g->stage : placement_requested(g->options) ? -1 : 0;
	return st < 0 ? 0 : settings_gen.load() * 1000003u + selection_gen.load() + 1;
}

bool batch_policy(sk_graph *g, int64_t *max_rows, int64_t *max_tokens, int stage, const char *device)
{
	const uint64_t gen = options_gen(g);
	if (gen) {
		std::lock_guard<std::mutex> l(g->bp_mu);
		if (g->bp_gen == gen) { *max_rows = g->bp_rows; if (max_tokens) *max_tokens = g->bp_tokens; return g->bp_on; }
	}
	std::vector<std::string> po = graph_options(g);   /* (with its stage's settings) */
	std::string key;   /* (round 85: resolved once per set of options, not at every call; stage and device are not read: graph_options() has them) */
	for (const std::string &o : po) { key += o; key += '\n'; }
	{
		std::lock_guard<std::mutex> l(g->bp_mu);
		if (!g->bp_key.empty() && g->bp_key == key) { *max_rows = g->bp_rows; if (max_tokens) *max_tokens = g->bp_tokens; return g->bp_on; }
	}
	Policy pol;
	if (!resolve_policy(g->ctx, po, pol)) { clear_error(); return false; }
	*max_rows = pol.max_batch;
	if (max_tokens) *max_tokens = pol.max_batch_tokens;
	const bool on = pol.batching == 0;   /* (round 99: deterministic too; the batch composition is an input, the 2026-11-23 rule) */
	std::lock_guard<std::mutex> l(g->bp_mu);
	g->bp_key = key.empty() ? std::string("\n") : key; g->bp_rows = pol.max_batch; g->bp_tokens = pol.max_batch_tokens; g->bp_on = on; g->bp_gen = gen;
	return on;
}

/* the kernels formed (per kernel, its nodes) are exactly the groups asked for: the same members, not only as many (fusion's cache replays) */
static bool same_groups(const std::vector<std::vector<const sk_expr *>> &want, const std::map<const void *, std::vector<const sk_expr *>> &got)
{
	if (want.size() != got.size()) return false;
	std::set<std::set<const sk_expr *>> have;
	for (const auto &kv : got) have.insert(std::set<const sk_expr *>(kv.second.begin(), kv.second.end()));
	for (const auto &g : want) if (!have.count(std::set<const sk_expr *>(g.begin(), g.end()))) return false;
	return true;
}

static Bound *for_backend(sk_context *ctx, Bound *b, BackendRec *be, bool require, const Policy &pol, const ShapeCtx *sc = nullptr, bool fuse = true);
static bool specialises(const BackendRec *be);
static bool has_symbolic(const sk_program &p);
static void sized_steps(const Bound *cur, const ShapeCtx &sc, std::vector<int64_t> &sdims, std::vector<std::vector<int64_t>> &sivs, std::vector<sk_step> &ssteps,
                        std::map<const sk_expr *, std::vector<int64_t>> &hint, std::map<const sk_expr *, std::vector<int64_t>> *hmax = nullptr);

/* the backend that runs b: the named one, else by the device of the tensors, the default backend and priority, the first that supports
 * the program it would get (its bound: the named operations it does not claim decomposed). *eb: that bound. */
static BackendRec *select_backend(sk_graph *g, Bound *b, const std::vector<const DLManagedTensorVersioned *> &params, const std::vector<const DLManagedTensorVersioned *> &ins, Bound **eb,
	const ShapeCtx *sc = nullptr, const ShapeCtx *bsc = nullptr)
{
	sk_context *ctx = g->ctx;
	const std::string &explicit_name = g->backend;
	bool require = kernels_required(graph_options(g));
	std::vector<std::string> gopts = graph_options(g);
	Policy pol;
	if (!resolve_policy(ctx, gopts, pol)) return nullptr;
	pol.apply(b->prog->p);   /* (what supports() and claims() see) */
	const sk_program *p = &b->prog->p;
	auto prog_for = [&](BackendRec *r) -> const sk_program * {
		/* (compiler round 3, open) a bound of primitives only is not fused here, though it is when placed over this device alone: fusing it changes
		 * what four tests of the plugin's own paths rely on (a take() out of range is refused by ggml, clamped in a kernel; the argmax head's 4-bit
		 * copy, the select kernel and the gelu gradient's node count are matched on unfused primitives): runs/merge/compiler3/STATE.md */
		const ShapeCtx *use = bsc && (r->b.flags & SK_BACKEND_BOUNDED_SHAPES) ? bsc : sc && specialises(r) && has_symbolic(b->prog->p) ? sc : nullptr;   /* (compiler round 4: bounded, decided once) */
		Bound *x = b->has_named || b->has_q8_1 ? for_backend(ctx, b, r, require, pol, use) : b;
		if (!x) return nullptr;
		*eb = x;
		return &x->prog->p;
	};
	auto runs = [&](BackendRec *r) -> bool {
		const sk_program *q = prog_for(r);
		if (!q) { clear_error(); return false; }
		return supports(r, q, nullptr, 0);
	};
	const DLDevice *dev = nullptr;
	std::string devname = "cpu";

	*eb = b;
	if (!explicit_name.empty()) {
		BackendRec *r = backend_find(explicit_name.c_str());
		if (!r) { fail(SK_E_VALUE, "Unknown backend '%s'", explicit_name.c_str()); return nullptr; }
		return prog_for(r) ? r : nullptr;
	}
	for (size_t q = 0; q < params.size() + ins.size(); q++) {
		const DLDevice &d = (q < params.size() ? params[q] : ins[q - params.size()])->dl_tensor.device;

		if (device_is_host(d)) continue;
		if (dev && (dev->device_type != d.device_type || dev->device_id != d.device_id)) {
			fail(SK_E_VALUE, "The tensors are on different devices (%s and %s)", device_name_of(*dev).c_str(), device_name_of(d).c_str());
			return nullptr;
		}
		dev = &d;
	}
	if (dev) devname = device_name_of(*dev);
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		if (backend_lists(r, dev) && runs(r)) return r;
	}
	if (require) {   /* the reason: the first candidate's decomposition */
		for (size_t i = 0; i < backend_count(); i++) if (backend_lists(backend_at(i), dev) && !prog_for(backend_at(i))) return nullptr;
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_EXTERNAL) {
			fail(SK_E_UNSUPPORTED, "The graph contains '%s', which only an external backend can run (an ONNX operator without a mapping: no backend here runs it); the reference backend cannot", p->steps[i].name);
			return nullptr;
		}
	}
	fail(SK_E_UNSUPPORTED, "No backend can compute this graph on the device '%s'", devname.c_str());
	return nullptr;
}

/* ---- compiled plans (cached by structure, backend and options) ---- */

void plans_clear(sk_context *ctx)
{
	if (!ctx->plans) return;
	std::lock_guard<std::mutex> g(ctx->plans->mu);
	ctx->plans->m.clear();
	ctx->plans->keep.clear();
	ctx->plans->keep_bytes = 0;
}

/* (cleanup 12) the cache does not hold plans: a plan lives as long as the graphs that use it, and goes with the last of them (its weights, the tensors
 * it captured, its device memory) */

static void tensor_identity(std::string &k, const DLManagedTensorVersioned *m)
{
	const DLTensor &t = m->dl_tensor;
	uintptr_t p = (uintptr_t)t.data;

	k.append((const char *)&p, sizeof p);
	k.append((const char *)&t.byte_offset, sizeof t.byte_offset);
	k.append((const char *)&t.dtype, sizeof t.dtype);
	k.append((const char *)&t.device, sizeof t.device);
	k.append((const char *)&t.ndim, sizeof t.ndim);
	if (t.ndim > 0) {
		k.append((const char *)t.shape, sizeof(int64_t) * t.ndim);
		if (t.strides) k.append((const char *)t.strides, sizeof(int64_t) * t.ndim);
	}
	k.push_back((m->flags & DLPACK_FLAG_BITMASK_READ_ONLY) ? 1 : 0);
}

std::string project_graph_name(const sk_graph *g);   /* (project.cpp) */
static thread_local bool tl_plan_declined;   /* plan_for() failed because the backend does not run the program */

/* ---- (round 99) recorded plans: what a deterministic graph planned, fixed and replayed (sk_graph_plan_json) ---- */

static uint64_t fnv64(const std::string &s, uint64_t h = 1469598103934665603ull)
{
	for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
	return h;
}
static std::string hex64(uint64_t h) { char b[20]; snprintf(b, sizeof b, "%016" PRIx64, h); return b; }

/* the build of the shared object that has `sym`: its contents hashed (once per object and process); "" if it cannot be read */
static std::string build_of(const void *sym)
{
	static std::mutex mu;
	static std::map<std::string, std::string> done;
	Dl_info di;
	if (!dladdr(sym, &di) || !di.dli_fname) return "";
	std::lock_guard<std::mutex> l(mu);
	auto it = done.find(di.dli_fname);
	if (it != done.end()) return it->second;
	std::string h;
	if (FILE *f = fopen(di.dli_fname, "rb")) {
		uint64_t x = 1469598103934665603ull;
		char buf[1 << 16];
		size_t n;
		while ((n = fread(buf, 1, sizeof buf, f)) > 0) x = fnv64(std::string(buf, n), x);
		fclose(f);
		h = hex64(x);
	}
	return done[di.dli_fname] = h;
}
std::string skein_build() { return std::string(sk_version()) + "+" + build_of((const void *)&sk_version); }
static std::string plugin_build(BackendRec *be) { return be->builtin || !be->b.compile ? skein_build() : build_of((const void *)be->b.compile); }

/* a device "backend:device" here, with that physical id ("": any) */
static bool device_here(const std::string &target, const std::string &phys)
{
	size_t c = target.find(':');
	BackendRec *be = c == std::string::npos ? nullptr : backend_find(target.substr(0, c).c_str());
	if (!be) return false;
	std::string dev = target.substr(c + 1);
	const sk_backend_device *ds = nullptr;
	size_t n = 0;
	if (!be->b.devices) return be->builtin;   /* (the reference backend: the host) */
	if (backend_devices(be, &ds, &n) != SK_OK) { clear_error(); return false; }
	for (size_t i = 0; i < n; i++)
		if (ds[i].name && dev == ds[i].name) return phys.empty() || (ds[i].physical_id && phys == ds[i].physical_id) || (!ds[i].physical_id && phys == dev);
	return false;
}

/* the options a recorded plan holds: what its backend was given, without a project's cache directory, a label, a profile or a project's
 * budgets (recorded apart: "profile", "caps") and the replay's own */
static bool recorded_option(const std::string &o)
{
	for (const char *k : { "project_cache=", "label=", "profile=", "project_caps=", "__replay=", "__replan=" }) if (!o.compare(0, strlen(k), k)) return false;
	return true;
}
static std::string jtext(const skj *v) { return v && v->kind == SKJ_STR && v->str ? v->str : ""; }
/* (compiler 4) a program for be holds a product with a result dtype of its own (matmul's iv[1]) only where be declares compute dtypes: only
 * libskein's compute-dtypes pass writes one, for the backend that declared it. Anywhere else (a fallback, a placement made again, a recorded
 * plan) the backend would compute it in its operands' dtype without a word: an error naming the step */
bool typed_products_ok(const BackendRec *be, const sk_program *p)
{
	if (be->b.struct_size >= offsetof(sk_backend, compute_dtypes) + sizeof be->b.compute_dtypes && be->b.compute_dtypes) return true;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &s = p->steps[i];
		if (s.kind == SK_STEP_OP && s.op == SKOP_MATMUL && s.niv >= 2) {
			fail(SK_E_INTERNAL, "step %u: a product with a result dtype of its own (%s, libskein's compute-dtypes pass) reached the %s backend, which does not declare compute dtypes", i, s.iv[1] >= 0 && s.iv[1] < SK_DTYPE_COUNT ? dtname((int)s.iv[1]) : "?", be->name.c_str());
			return false;
		}
	}
	return true;
}

/* (compiler 4) the backend's plan_info() of a plan, whole: asked again with more room while it fills the buffer (sk_backend.plan_info: cut
 * there). A fixed 4 KB buffer left a big plan's "kernels" out without a word. "" without the function */
SK_API std::string plan_info_of(const sk_backend &b, void *plan)
{
	if (!plan || b.struct_size < offsetof(sk_backend, plan_info) + sizeof b.plan_info || !b.plan_info) return "";
	for (size_t n = 4096; n <= ((size_t)1 << 24); n *= 4) {
		std::string s(n, '\0');
		b.plan_info(b.state, plan, &s[0], n);
		size_t l = strlen(s.c_str());
		if (l + 1 < n) { s.resize(l); return s; }
	}
	return "";
}

static std::string json_s(const std::string &t) { std::string r = "\""; for (char c : t) { if (c == '"' || c == '\\') r += '\\'; if ((unsigned char)c < 0x20) { r += ' '; continue; } r += c; } return r + "\""; }

/* one compiled plan as recorded: {"key", "backend", "device", "policy", "options", "caps", "placement", "info", "profile"} ("": a
 * placed plan not placed yet). *core: what a replay must give again (all but info and profile) */
static std::string plan_entry(Compiled *c, std::string *core)
{
	std::string dev = "null", caps = "null", place = "null", info = "null", prof = "null";
	std::vector<std::string> o;
	for (const std::string &x : c->opts) {
		if (!x.compare(0, 13, "project_caps=")) caps = x.substr(13);
		else if (recorded_option(x)) o.push_back(x);
	}
	std::sort(o.begin(), o.end());
	std::string opts = "[";
	for (size_t i = 0; i < o.size(); i++) opts += (i ? "," : "") + json_s(o[i]);
	opts += "]";
	if (c->be == &placer_rec) {
		place = placement_record(c->plan, &info, &prof);
		if (place.empty()) return "";
	} else {
		if (const sk_backend_device *bd = backend_device(c->be, c->opts)) {
			char m[48];
			snprintf(m, sizeof m, ",\"memory\":%" PRIu64 "}", bd->memory_bytes);
			dev = "{\"target\":" + json_s(c->be->name + ":" + (bd->name ? bd->name : "")) + ",\"physical\":" + json_s(bd->physical_id ? bd->physical_id : "") + m;
		}
		{
			std::string buf = plan_info_of(c->be->b, c->plan);
			if (skj *d = !buf.empty() ? skj_parse(buf.c_str()) : nullptr) { info = skj_json(d, "run_"); skj_free(d); }
		}
	}
	std::string k = "{\"key\":" + json_s(c->rkey) + ",\"backend\":" + json_s(c->be->name) + ",\"device\":" + dev + ",\"policy\":" + (c->policy.empty() ? "null" : c->policy)
		+ ",\"options\":" + opts + ",\"caps\":" + caps + ",\"placement\":" + place;
	if (core) *core = k + "}";
	return k + ",\"info\":" + info + ",\"profile\":" + prof + "}";
}

/* what of a recorded entry a replay compares: its core members, written out the same way */
static std::string entry_core(const skj *e)
{
	std::string s;
	for (const char *k : { "key", "backend", "device", "policy", "options", "caps", "placement" }) s += std::string(k) + "=" + skj_json(skj_get(e, k), nullptr) + "\n";
	return s;
}

/* (cleanup) the one target a placement's option "devices" lists ("ggml:ggml-cuda:0"), not simulated; "" otherwise */
static std::string one_target(const std::vector<std::string> &options)
{
	if (option_of(options, "simulate").size()) return "";
	const std::string devs = option_of(options, "devices");
	if (devs.size() > 4 && devs.front() == '[' && devs.back() == ']' && std::count(devs.begin(), devs.end(), '"') == 2 && devs[1] == '"' && devs[devs.size() - 2] == '"') return devs.substr(2, devs.size() - 4);
	return "";
}

/* (cleanup) the names of a plan's program inputs: a placement through a front plans the front's program, whose inputs are the program's and the
 * rows of its lookups */
static std::vector<std::string> front_names(const Compiled *c, const std::vector<std::string> &names)
{
	if (!c || !c->front) return names;
	std::vector<std::string> r;
	for (int32_t k : lookup_front_inputs(c->front)) r.push_back(k >= 0 && (size_t)k < names.size() ? names[k] : std::string("(rows looked up)"));
	return r;
}

/* A plan whose graph is gone is kept for the next graph of the same structure (PlanCache::keep) only when it lives in host memory (a plan of a
 * device has its memory, its queued runs and the errors of its deferred runs: all go with its graph and project, as plans_released_with_project,
 * deferred_guard_freed and oom_replaced have it) and holds next to nothing: at most
 * KEEP_CAPTURED bytes of captured tensors (a recipe's own constants, a scalar or a small table: 64 KB is far above those and far below the
 * smallest weight worth sharing, so a model's Parameters are never pinned by it) and at most KEEP_DEVICE on its device (a small graph's
 * working memory: 1 MiB is a few hundred times a tiny init or loss graph's, and a model's plan holds its weights, orders of magnitude more) */
static const uint64_t KEEP_CAPTURED = 64u << 10, KEEP_DEVICE = 1u << 20;

/* the bytes of the tensors a plan captured (a run's params: the plan's program's are those of the graph that made it, freed with that graph where the
 * plan is shared without holding them: see rows_of()): a recipe's own constants are a few bytes, a model's weights are not */
static uint64_t captured_bytes(const std::vector<const DLManagedTensorVersioned *> &params)
{
	uint64_t bytes = 0;
	for (const DLManagedTensorVersioned *t : params) {
		if (!t) continue;
		uint64_t n = 1;
		for (int d = 0; d < t->dl_tensor.ndim; d++) n *= (uint64_t)t->dl_tensor.shape[d];
		bytes += n * ((uint64_t)t->dl_tensor.dtype.bits * t->dl_tensor.dtype.lanes + 7) / 8;
	}
	return bytes;
}

static std::shared_ptr<Compiled> plan_for(sk_context *ctx, Bound *b, BackendRec *be, const std::string &opt_key, const std::vector<std::string> &options_in,
	std::shared_ptr<Prog> sprog = nullptr, const std::string &spec_key = "", const sk_graph *g = nullptr)
{
	std::vector<std::string> options = options_in;
	tl_plan_declined = false;
	/* (cleanup 6) an option that was deleted is an error, not ignored: lookup_tables kept the tables a graph only looks rows up in on the device; the
	 * placement decides where they are (lookup_front_make(), mapped_params()) */
	for (const std::string &o : options) if (o.compare(0, 14, "lookup_tables=") == 0 || o == "lookup_tables") { fail(SK_E_VALUE, "The option 'lookup_tables' is gone (cleanup round 1): a table the graph only looks rows up in stays in host memory, by the placement's rule; a table already in device memory stays there"); return nullptr; }
	Policy pol;
	if (!resolve_policy(ctx, options, pol)) return nullptr;
	const std::string rkey = hex64(fnv64(b->key + spec_key));
	/* (round 99) a deterministic graph with a recorded plan replays it: the plan of this program in the record (by its key) with the policy,
	 * the options (autoTune's kernel choices among them), the budgets and, placed, the device profile it was made with; then what comes out
	 * is checked against the record. A record of another build of Skein or a plugin, one without this program, or one whose devices are not
	 * all here is an error (replan: a warning, and a new plan) */
	if (be == &placer_rec && pol.det && pol.replan) options.push_back("__replan=true");
	std::string replay_core;   /* (what the plan must give again; "": no replay) */
	if (pol.det && !pol.record.empty()) {
		std::unique_ptr<skj, void (*)(skj *)> rec(skj_parse(pol.record.c_str()), skj_free);
		const skj *entry = nullptr, *plans = rec ? skj_get(rec.get(), "plans") : nullptr;
		for (const skj *e = plans && plans->kind == SKJ_ARR ? plans->child : nullptr; e && !entry; e = e->next) {
			const skj *k = skj_get(e, "key");
			if (k && k->kind == SKJ_STR && rkey == k->str) entry = e;
		}
		std::string fp = jtext(rec ? skj_get(rec.get(), "fingerprint") : nullptr), why;
		sk_status code = SK_E_STATE;
		const skj *sb = rec ? skj_get(rec.get(), "skein") : nullptr;
		std::string bv = jtext(sb ? skj_get(sb, "build") : nullptr);
		if (skein_build() != bv) why = "it was recorded with another build of Skein (" + (bv.empty() ? std::string("none") : bv) + "; this is " + skein_build() + ")";
		else if (!entry) why = "it has no plan for this program (" + rkey + "): it was recorded for another graph, other input shapes or other settings";
		else {
			const skj *pb = skj_get(rec.get(), "plugins");
			std::vector<std::pair<std::string, std::string>> devs;   /* (target, physical) */
			const skj *d = skj_get(entry, "device"), *pl = skj_get(entry, "placement");
			if (d && d->kind == SKJ_OBJ) devs.push_back({ jtext(skj_get(d, "target")), jtext(skj_get(d, "physical")) });
			const skj *pd = pl ? skj_get(pl, "devices") : nullptr;
			for (const skj *x = pd && pd->kind == SKJ_ARR ? pd->child : nullptr; x; x = x->next) devs.push_back({ jtext(skj_get(x, "target")), jtext(skj_get(x, "physical")) });
			for (auto &dv : devs) if (why.empty() && !device_here(dv.first, dv.second)) { why = "it runs on " + dv.first + (dv.second.empty() ? "" : " (" + dv.second + ")") + ", which is not here"; code = SK_E_DEVICE; }
			std::set<std::string> bes;
			for (auto &dv : devs) bes.insert(dv.first.substr(0, dv.first.find(':')));
			for (const std::string &bn : bes) {
				BackendRec *r = backend_find(bn.c_str());
				std::string want = jtext(pb ? skj_get(pb, bn.c_str()) : nullptr);
				if (why.empty() && r && plugin_build(r) != want) why = "it was recorded with another build of the backend " + bn + " (" + (want.empty() ? std::string("none") : want) + "; this is " + plugin_build(r) + ")";
			}
			std::string rb = jtext(skj_get(entry, "backend"));
			if (why.empty() && be->name != rb) why = "it runs on the backend " + rb + ", and here the graph goes to " + be->name;
		}
		if (!why.empty()) {
			std::string msg = "deterministic: the recorded plan" + (fp.empty() ? std::string() : " " + fp) + " cannot be replayed: " + why;
			if (!pol.replan) { fail(code, "%s. Record it again (Project::plan()), or allow a new plan with a warning (replan: true)", msg.c_str()); return nullptr; }
			hint(SK_HINT_WARNING, (msg + "; planned anew (replan: true)").c_str());
		} else {
			const skj *po = skj_get(entry, "policy");   /* (the policy it was recorded under; deterministic stays) */
			sk_prefer pr; sk_precision pc;
			if (po && sk_prefer_parse(jtext(skj_get(po, "prefer")).c_str(), &pr) == SK_OK) pol.prio = pr;
			if (po && sk_precision_parse(jtext(skj_get(po, "matmul_precision")).c_str(), &pc) == SK_OK) pol.prec = pc;
			clear_error();
			if (po && skj_get(po, "fused_kernels")) pol.fused = skj_true(skj_get(po, "fused_kernels"));
			if (po) { const skj *nu = skj_get(po, "numerics"); pol.num = nu && nu->kind == SKJ_STR ? (!strcmp(nu->str, "exact") ? SK_NUMERICS_EXACT : !strcmp(nu->str, "llama.cpp") ? SK_NUMERICS_LLAMACPP : !strcmp(nu->str, "mixed") ? SK_NUMERICS_MIXED : SK_NUMERICS_AUTO) : SK_NUMERICS_AS_WRITTEN; }
			std::vector<std::string> kept;   /* (the options as recorded; this run's cache directory and label stay) */
			for (const std::string &o : options) if (!recorded_option(o) && o.compare(0, 8, "profile=") && o.compare(0, 13, "project_caps=")) kept.push_back(o);
			const skj *ro = skj_get(entry, "options");
			for (const skj *x = ro && ro->kind == SKJ_ARR ? ro->child : nullptr; x; x = x->next) if (x->kind == SKJ_STR) kept.push_back(x->str);
			const skj *cp = skj_get(entry, "caps"), *pf = skj_get(entry, "profile"), *pl = skj_get(entry, "placement");
			if (cp && cp->kind == SKJ_OBJ) kept.push_back("project_caps=" + skj_json(cp, nullptr));
			if (be == &placer_rec && pf && pf->kind == SKJ_OBJ) kept.push_back("profile={\"devices\":" + skj_json(pf, nullptr) + "}");
			if (be == &placer_rec && pl && pl->kind == SKJ_OBJ) kept.push_back("__replay=" + skj_json(skj_get(pl, "stages"), nullptr));
			options.swap(kept);
			replay_core = entry_core(entry);
		}
	}
	if (be != &placer_rec) pol.num = numerics_for(pol.num, pol.prio, be, pol.device);   /* (resolved for the device; a placement resolves it per stage) */
	std::string key = b->key + spec_key;
	std::shared_ptr<Prog> prog = sprog ? sprog : b->prog;  
	std::shared_ptr<Compiled> c;
	char why[300];

	key.push_back(0);
	key.append(be->name);
	key.push_back(0);
	key.append(opt_key);
	key.push_back(0);
	key.append(pol.key());   /* (the resolved policy: a context's settings make their own plans) */
	if (!replay_core.empty() || (pol.det && pol.replan)) for (const std::string &o : options) { key.push_back(0); key.append(o); }   /* (round 99: a replayed plan
	                                                                                                                  * is made from the record's options, and replan changes what a failure does: plans of their own) */
	for (const std::string &o : options) if (o.compare(0, 13, "project_caps=") == 0 || o.compare(0, 14, "project_cache=") == 0) { key.push_back(0); key.append(o); }   /* (a project's budgets and cache: their own placement and plans) */
	pol.apply(prog->p);
	/* round 67: the tables the program only looks rows up in stay in host memory (a front: the backend compiles the program without those
	 * lookups); the decision is part of the plan's key (it follows where the captured tensors are) */
	/* (round 104: with the files the captured tensors are views of, which the front's program keeps: it lost them, and a skein-node was sent
	 * every weight of a model with a lookup table as bytes) */
	prog->p.param_paths = prog->param_paths.data(); prog->p.param_offsets = prog->param_offsets.data();
	std::unique_ptr<LookupFront, void (*)(LookupFront *)> front(be != &placer_rec && be->b.run != reference_backend.run ? lookup_front_make(be, &prog->p, prog->params.data(), options) : nullptr, lookup_front_free);
	/* (cleanup) a placement of one target (a graph's placement() on its one device, skein-std's sizing probe of one device) has the front its
	 * one-device compile has: the same tables kept out, the same integer subgraph of their indices on the host. Without it the placer planned
	 * those lookups itself, by its narrower rule (no table read through a cast, no indices the program computes): Qwen4-35B-A3B's n-gram table
	 * (10.81 GB, block-quantised, at hashed indices) was placed with the work and its dequantisation (20,480,458,752 elements) on reference:cpu,
	 * a plan the compiled program never makes. Only for a program at its sizes (a placement plans each shape: placement_specialises(); a report
	 * of one target is specialised to the inputs it is given), as the one-device compile is: the front's program is a sub-program, in which the
	 * shapes of named operations cannot be inferred again (result_types() reads a Prog's expressions) */
	if (be == &placer_rec && !has_symbolic(prog->p) && one_target(options).size()) {
		{
			const std::string t = one_target(options);
			const size_t colon = t.find(':');
			BackendRec *tb = colon == std::string::npos ? nullptr : backend_find(t.substr(0, colon).c_str());
			if (tb && tb != &placer_rec && tb->b.run != reference_backend.run) {
				std::vector<std::string> o = options;
				o.push_back("device=\"" + t.substr(colon + 1) + "\"");
				front.reset(lookup_front_make(tb, &prog->p, prog->params.data(), o));
				if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: one target %s: %s\n", t.c_str(), front ? "the lookup front of its one-device compile" : "no lookup front");
			}
		}
	}
	prog->p.param_paths = nullptr; prog->p.param_offsets = nullptr;
	if (front) { key.push_back(0); key.append(lookup_front_key(front.get())); }
	{   /* (widen round 13) the SKEIN_ settings of the environment: a backend reads switches there when it compiles (SKEIN_GGML_NO_OWN_ERF ...), so a
	     * plan made under other settings is not this one. A test that turned a switch on with putenv() was given the plan made without it */
		key.push_back(0);
#ifdef _WIN32
		char **env = _environ;
#else
		char **env = environ;
#endif
		for (char **e = env; e && *e; e++) if (!strncmp(*e, "SKEIN_", 6)) { key.append(*e); key.push_back(0); }
	}
	if (be->b.flags & SK_BACKEND_CONST_PARAMS) {   /* the plan holds the values of these very tensors, and may rely on its integer scalars' ranges */
		key.push_back(0);
		for (const DLManagedTensorVersioned *t : prog->params) tensor_identity(key, t);
		key.push_back(0);
		constant_buckets(*prog, b->scalars, key);
	}
	{
		std::lock_guard<std::mutex> g(ctx->plans->mu);
		auto it = ctx->plans->m.find(key);
		if (it != ctx->plans->m.end()) {
			if (std::shared_ptr<Compiled> live = it->second.lock()) { live->hits++; return live; }
			ctx->plans->m.erase(it);   /* (its last graph is gone) */
		}
	}
	bool asked;
	{   /* (a backend that may bake the captured tensors sees them when asked too: their values may decide, e.g. ggml's integer ranges) */
		sk_program *ap = front ? (sk_program *)lookup_front_program(front.get()) : &prog->p;
		if (be->b.flags & SK_BACKEND_CONST_PARAMS) ap->params = front ? lookup_front_params(front.get()) : prog->params.data();
		asked = supports(be, ap, why, sizeof why);
		ap->params = nullptr;
	}
	if (!asked) {   /* (with a front: what the backend compiles, without the lookups) */
		tl_plan_declined = true;
		for (const sk_step &s : prog->steps) {
			if (s.kind == SK_STEP_OP && s.op == SKOP_EXTERNAL) {
				char why[200];
				if (backend_claims(be, &prog->p, (uint32_t)(&s - prog->steps.data()), why, sizeof why)) continue;
				fail(SK_E_UNSUPPORTED, "Backend '%s' cannot run this graph: it contains '%s', an external node that only a backend that claims it can run", be->name.c_str(), s.name);
				return nullptr;
			}
		}
		if (why[0]) fail(SK_E_UNSUPPORTED, "Backend '%s' cannot run this graph: %s. To run it anyway, list several devices (a project's devices, or the backend option devices of backend 'auto'): each part then runs on a device that can run it; or use another backend, or change what the message names (for example a dtype this backend holds)", be->name.c_str(), why);
		else fail(SK_E_UNSUPPORTED, "Backend '%s' cannot run this graph", be->name.c_str());
		return nullptr;
	}
	{
		std::vector<const char *> opts;
		void *plan = nullptr;
		sk_status st;

		for (const std::string &o : options) opts.push_back(o.c_str());
		sk_program *cp = front ? (sk_program *)lookup_front_program(front.get()) : &prog->p;
		/* (cleanup 6) the tables the device reads where they are in host memory: libskein's decision, given with the program */
		const std::vector<uint8_t> mapped = be != &placer_rec && be->b.run != reference_backend.run ? mapped_params(cp, front ? lookup_front_params(front.get()) : prog->params.data(), backend_device(be, options)) : std::vector<uint8_t>();
		cp->param_mapped = mapped.empty() ? nullptr : mapped.data();
		if (be->b.flags & SK_BACKEND_CONST_PARAMS) {   /* only a backend that may bake them sees the captured tensors */
			cp->params = front ? lookup_front_params(front.get()) : prog->params.data();
			cp->param_paths = front ? lookup_front_param_paths(front.get()) : prog->param_paths.data();
			cp->param_offsets = front ? lookup_front_param_offsets(front.get()) : prog->param_offsets.data();
		}
		clear_error();
		auto tc = std::chrono::steady_clock::now();
		st = typed_products_ok(be, cp) ? be->b.compile(be->b.state, cp, opts.data(), opts.size(), &plan) : last_status();
		cp->param_mapped = nullptr;
		cp->params = nullptr;
		cp->param_paths = nullptr;
		cp->param_offsets = nullptr;
		if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: compile of %u steps by %s %.2f s\n", prog->p.nsteps, be->name.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count());
		prog->p.params = nullptr;
		prog->p.param_paths = nullptr;
		prog->p.param_offsets = nullptr;
		if (st != SK_OK || !plan) {
			if (last_status() == SK_OK) fail(st != SK_OK ? st : SK_E_BACKEND, "Backend '%s' could not compile the graph", be->name.c_str());
			/* (0.1.0-beta2) SK_E_UNSUPPORTED from compile: the backend declines the program on the device the options name, which its supports()
			 * (asked without options) could not tell: a decline as that one's (a default device falls back: ggml-cuda has no copy out of Q4_K) */
			if (st == SK_E_UNSUPPORTED) tl_plan_declined = true;
			return nullptr;
		}
		c = std::make_shared<Compiled>();
		c->compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
		{   /* every compile is a hint (code "compile"), here where it happens: on the caller's thread or on libskein's compile thread (which hands it to the caller's) */
			std::vector<std::string> shapes;
			for (const sk_step &s : prog->steps) {
				if (s.kind != SK_STEP_INPUT) continue;
				std::string sh = std::string((size_t)s.index < b->names.size() ? b->names[s.index] : "?") + "[";
				for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) sh += (a ? "," : "") + (s.dims[a] >= 0 ? std::to_string(s.dims[a]) : std::string("?"));
				shapes.push_back(sh + "]");
			}
			const sk_backend_device *bd = be != &placer_rec && be->b.run != reference_backend.run ? backend_device(be, options) : nullptr;
			std::string m = "compile: " + (g ? project_graph_name(g) : std::string("graph")) + " on " + be->name + (bd && bd->name ? std::string(":") + bd->name : std::string()) + ", " + std::to_string(prog->p.nsteps) + " steps, inputs";
			for (const std::string &sh : shapes) m += " " + sh;
			char tm[48];
			snprintf(tm, sizeof tm, ", %.2f s", c->compile_ms / 1e3);
			m += tm;
			if (!b->last_shapes.empty()) {   /* the graph has been compiled before: what is different now */
				std::string ch;
				for (size_t i = 0; i < shapes.size() && i < b->last_shapes.size(); i++) if (shapes[i] != b->last_shapes[i]) ch += (ch.empty() ? "" : "; ") + b->last_shapes[i] + " -> " + shapes[i];
				m += ch.empty() ? ", compiled again, same shapes" : ", shape changed: " + ch;
			}
			b->last_shapes = shapes;
			HintScope hs(tl_hint_sink ? tl_hint_ctx : ctx);
			hint_code(SK_HINT_HINT, "compile", m.c_str());
		}
		c->policy = pol.json();
		c->rkey = rkey;
		c->opts = options;
		c->be = be;
		c->plan = plan;
		c->prog = prog;
		c->front = front.release();
		if (be != &placer_rec && be->b.run != reference_backend.run) {   /* (round 67: for explain(), the tables that stay on the device and why) */
			const sk_backend_device *bd = backend_device(be, options);
			if (bd) { c->dev_type = bd->dlpack_device_type; c->dev_id = bd->dlpack_device_id; }
			if (bd && !bd->host_accessible) c->lookup_kept = lookup_kept_words(&prog->p, prog->params.data(), bd);
		}
		/* a CONST_PARAMS plan is shared by the graphs of the same structure and the same captured tensors (the plan cache): it holds those tensors, and
		 * the expressions its program borrows (Prog::step_expr, read when the placer decomposes and infers sizes: another graph's call of placement()
		 * after the graph that made the plan is gone read freed expressions) */
		c->kernels_declined = b->kernels_declined;
		c->fusion_peak[0] = b->fusion_peak[0]; c->fusion_peak[1] = b->fusion_peak[1];
		for (const std::string &w : b->decomposed) if (!w.compare(0, 13, "attention on ") && w.find("the standard library's ") != std::string::npos) c->attention_choices.push_back(w);
			if (be->b.flags & SK_BACKEND_CONST_PARAMS) {
			for (sk_expr *e : b->params) c->held.push_back(retain(e));
			for (sk_expr *e : b->roots) c->held.push_back(retain(e));
		}
		if (!replay_core.empty() && be != &placer_rec) {   /* (round 99: a placed plan is checked when it is placed, at its first run) */
			std::string core;
			plan_entry(c.get(), &core);
			skj *mine = skj_parse(core.c_str());
			std::string now = mine ? entry_core(mine) : "";
			skj_free(mine);
			if (now != replay_core) {
				fail(SK_E_STATE, "deterministic: the recorded plan was not reproduced (another device, other options or kernels): recorded %.600s; now %.600s", replay_core.c_str(), now.c_str());
				return nullptr;
			}
		}
	}
	{
		std::lock_guard<std::mutex> g(ctx->plans->mu);
		if (ctx->plans->m.size() >= 512)   /* bounded: the entries of plans that are gone */
			for (auto it = ctx->plans->m.begin(); it != ctx->plans->m.end();) it = it->second.expired() ? ctx->plans->m.erase(it) : std::next(it);
		ctx->plans->m[key] = c;
		/* (a plan that holds next to nothing, see KEEP_CAPTURED and KEEP_DEVICE, and no tables kept in host memory is held: see PlanCache::keep) */
		uint64_t dev_bytes = 0;
		const bool has_mem = be->b.struct_size >= offsetof(sk_backend, plan_memory) + sizeof be->b.plan_memory && be->b.plan_memory;
		const uint64_t cap = captured_bytes(prog->params);
		const sk_backend_device *kd = be != &placer_rec && be->b.run != reference_backend.run ? backend_device(be, options) : nullptr;
		const bool in_host = be->b.run == reference_backend.run || (kd && kd->host_accessible);
		if (be != &placer_rec && in_host && !c->front && cap <= KEEP_CAPTURED && !(has_mem && be->b.plan_memory(be->b.state, c->plan, &dev_bytes) == SK_OK && dev_bytes > KEEP_DEVICE))
			ctx->plans->hold(c, cap + dev_bytes);
	}
	return c;
}

/* ---- inputs ---- */

static bool check_input(const sk_step &s, const std::string &name, const DLManagedTensorVersioned *t)
{
	Type ti;

	if (!type_of_tensor(t, &ti)) { fail(SK_E_TYPE, "Input '%s' has a dtype or rank libskein does not support", name.c_str()); return false; }
	if (s.dtype >= 0 && s.dtype != ti.dtype) {
		fail(SK_E_VALUE, "Input '%s' must be %s, got %s", name.c_str(), dtname(s.dtype), dtname(ti.dtype));
		return false;
	}
	if (s.ndim >= 0) {
		bool ok = s.ndim == ti.ndim;

		for (int i = 0; ok && i < ti.ndim; i++) if (s.dims[i] >= 0 && s.dims[i] != ti.dims[i]) ok = false;
		if (!ok) {
			char a[96], b[96];
			shape_fmt(a, sizeof a, s.dims, s.ndim);
			shape_fmt(b, sizeof b, ti.dims, ti.ndim);
			fail(SK_E_VALUE, "Input '%s' must have shape %s, got %s", name.c_str(), a, b);
			return false;
		}
	}
	return true;
}

static bool check_unknown(Bound *b, const sk_binding *bindings, size_t n, const std::vector<std::string> *known)
{
	for (size_t i = 0; i < n; i++) {
		bool found = false;
		const char *k = bindings[i].name ? bindings[i].name : "";

		for (const std::string &nm : b->names) if (nm == k) { found = true; break; }
		if (!found && known) for (const std::string &nm : *known) if (nm == k) { found = true; break; }
		if (!found) { fail(SK_E_VALUE, "Unknown input '%s'", k); return false; }
	}
	return true;
}

static bool check_dims(sk_graph *g, const sk_binding *bindings, size_t n)
{
	if (g->dims.empty()) return true;
	for (size_t q = 0; q < g->ins.size(); q++) {
		sk_expr *x = g->ins[q];
		const DLManagedTensorVersioned *t = nullptr;

		if (!x->dim_names) continue;
		for (size_t i = 0; i < n; i++) if (bindings[i].name && g->in_names[q] == bindings[i].name && bindings[i].value.kind == SK_OPERAND_TENSOR) t = bindings[i].value.u.tensor;
		if (!t) continue;
		for (int i = 0; i < x->t.ndim && i < t->dl_tensor.ndim; i++) {
			if (!x->dim_names[i]) continue;
			for (const DimBound &d : g->dims) {
				int64_t v = t->dl_tensor.shape[i];

				if (d.name != x->dim_names[i]) continue;
				if (v > d.max) { fail(SK_E_VALUE, "The input '%s' has %" PRId64 " in dimension %d ('%s'), above the declared maximum of %" PRId64 " (Graph::withDimensions())", g->in_names[q].c_str(), v, i, x->dim_names[i], d.max); return false; }
				if (v < d.min) { fail(SK_E_VALUE, "The input '%s' has %" PRId64 " in dimension %d ('%s'), below the declared minimum of %" PRId64 " (Graph::withDimensions())", g->in_names[q].c_str(), v, i, x->dim_names[i], d.min); return false; }
			}
		}
	}
	return true;
}

/* fusion into generated kernels: on (compiler round 2: always used, its gaps closed rather than avoided); SKEIN_FUSE=0 turns it off, a switch for
 * tracing a difference. Read each time (a test turns it off and on) */
/* (compiler round 8, decision 45) a plan made where nothing may be compiled and run (a project arranging its graphs holds its lock: an estimate):
 * the cost model answers what it knows and measures nothing; an answer it did not know (the kernel formed, the backend's attention kept) is
 * noted in tl_cost_assumed */
thread_local int tl_cost_known_only = 0;
thread_local bool tl_cost_assumed = false;
std::atomic<uint64_t> g_fusion_passes{0};   /* (compiler 4, item 1+4) fusion passes in this process (explain()) */
bool fusion_wanted() { const char *e = getenv("SKEIN_FUSE"); return !e || !*e || atoi(e) > 0; }

/* roots with nodes replaced (repl: node -> its replacement, borrowed), in an order that follows the replacements' operands (made from the graph's
 * nodes before any was replaced: they are rewritten too, or a replacement would read the old graph and the plan compute both). The nodes kept
 * their places among the steps (rebuild_placed()). res: the roots after (held); false after an error */
static bool rewrite_roots(sk_context *ctx, const std::vector<sk_expr *> &roots, const std::map<const sk_expr *, sk_expr *> &repl, std::vector<sk_expr *> &res)
{
	bool ok = true;
	std::unordered_map<const sk_expr *, sk_expr *> memo;   /* node -> its node in the result (held) */
	std::unordered_map<const sk_expr *, int> state;        /* 1 on the stack, 2 done */
	auto kids = [&](const sk_expr *x, std::vector<sk_expr *> &k) {
		auto it = repl.find(x);
		if (it != repl.end()) k.assign(1, it->second); else k.assign(x->in, x->in + x->n);
	};
	struct Fr { const sk_expr *x; std::vector<sk_expr *> k; size_t i; };
	for (sk_expr *r : roots) {
		if (state[r] == 2 || !ok) continue;
		std::vector<Fr> st;
		st.push_back({ r, {}, 0 }); kids(r, st.back().k); state[r] = 1;
		while (!st.empty() && ok) {
			Fr &f = st.back();
			if (f.i < f.k.size()) {
				sk_expr *c = f.k[f.i++];
				int &cs = state[c];
				if (cs == 1) { ok = false; break; }   /* (a cycle: not expected) */
				if (cs == 0) { cs = 1; st.push_back({ c, {}, 0 }); kids(c, st.back().k); }
				continue;
			}
			const sk_expr *x = f.x;
			sk_expr *y;
			if (repl.count(x)) y = retain(memo.at(repl.at(x)));
			else {
				std::vector<sk_expr *> ops(x->n);
				bool changed = false;
				for (uint32_t k = 0; k < x->n; k++) { ops[k] = memo.at(x->in[k]); if (ops[k] != x->in[k]) changed = true; }
				y = changed ? rebuild_placed(ctx, x, ops) : retain(const_cast<sk_expr *>(x));
				if (!y) { ok = false; break; }
			}
			memo[x] = y; state[x] = 2;
			st.pop_back();
		}
	}
	if (ok) for (sk_expr *r : roots) res.push_back(retain(memo.at(r)));
	for (auto &kv : memo) release(kv.second);
	return ok;
}

/* (compiler 4) b with the backend's compute dtypes made steps (sk_backend.compute_dtypes): each step the backend computes in another dtype than
 * its own computed in it, its float operands cast to it (each value once a dtype) and its result cast back to the step's dtype; null where it
 * has none (or after an error). Fusion and the folds of casts then see the conversions the backend's translation made unseen after them (about
 * 360 of the 513 of Qwen3-0.6B's BFloat16 training step), as PyTorch Inductor sees autocast's casts. p: b's program as the backend is asked
 * about it (at the run's sizes) */
Bound *bound_typed(sk_context *ctx, Bound *b, BackendRec *be, const sk_program *p)
{
	if (!be || be->b.struct_size < offsetof(sk_backend, compute_dtypes) + sizeof be->b.compute_dtypes || !be->b.compute_dtypes) return nullptr;
	std::vector<int32_t> dts(p->nsteps, -1);
	auto t0 = std::chrono::steady_clock::now();
	const uint32_t ntyped = be->b.compute_dtypes(be->b.state, p, dts.data());
	auto t1 = std::chrono::steady_clock::now();
	clear_error();
	if (!ntyped) return nullptr;
	auto floaty = [](int dt) { return dt == SK_FLOAT32 || dt == SK_BFLOAT16 || dt == SK_FLOAT16; };
	std::map<const sk_expr *, sk_expr *> repl;
	std::map<std::pair<const sk_expr *, int>, sk_expr *> casts;   /* (value, dtype) -> its cast (held) */
	auto cast_to = [&](sk_expr *v, int dt, uint64_t made) -> sk_expr * {   /* (of a permute: the permute of the cast, build()'s rule) */
		sk_expr *&c = casts[{ v, dt }];
		if (!c) { Operand o[1]; o[0].e = v; if ((c = build(ctx, SKOP_CAST, o, 1, nullptr, 0, 0, dt))) c->made = made; }
		return c;
	};
	/* a product's operand: its copy is of the bytes its reshapes and permutes read, those taken again of the copy. A product reads a value through
	 * a reshape of its own (a gradient's dy as [rows, classes] for dW, [rows, boards, classes] for dx): cast after them, one value had two
	 * copies (chess's step: the policy gradient, 4168 x 8192, converted twice), and a cast after a reshape stayed out of its producer's kernel
	 * (the rows differ: the tiles' bias, the concat of the board features and the copy, three kernels where to16 had kept one). Only here:
	 * in build() a cast of a reshape stays one (ggml fuses it into a cache's row write; a tile loop's f16(x) keeps its kernel) */
	std::function<sk_expr *(sk_expr *, int, uint64_t)> operand_cast = [&](sk_expr *v, int dt, uint64_t made) -> sk_expr * {
		if ((v->op == SKOP_RESHAPE || v->op == SKOP_PERMUTE_DIMS) && v->n == 1 && floaty(v->in[0]->t.dtype) && !v->in[0]->t.weak) {
			sk_expr *&c = casts[{ v, dt }];
			if (c) return c;
			if (sk_expr *s = operand_cast(v->in[0], dt, v->in[0]->made)) {
				std::vector<sk_expr *> o1{ s };
				sk_expr *m = rebuild(ctx, v, o1);
				if (m && m->t.dtype == dt) { m->made = made; return c = m; }
				if (m) release(m);
				clear_error();
			}
		}
		return cast_to(v, dt, made);
	};
	for (uint32_t i = 0; i < p->nsteps && i < b->prog->step_expr.size(); i++) {
		sk_expr *x = b->prog->step_expr[i];
		const int c = dts[i];
		if (!x || c < 0 || x->t.dtype == c || x->n == 0 || !floaty(c) || !floaty(x->t.dtype) || repl.count(x)) continue;
		std::vector<sk_expr *> ops(x->in, x->in + x->n);
		bool ok = true;
		for (sk_expr *&o : ops) if (floaty(o->t.dtype) && o->t.dtype != c && !(o = x->op == SKOP_MATMUL ? operand_cast(o, c, o->made) : cast_to(o, c, o->made))) ok = false;
		if (x->op == SKOP_MATMUL) {   /* (a product: c is its operands' dtype; it accumulates and writes in its own, matmul's iv[1]) */
			if (!ok || x->n != 2 || x->iv.size() > 1) continue;
			Operand o2[2]; o2[0].e = ops[0]; o2[1].e = ops[1];
			const int64_t iv2[2] = { x->iv.empty() ? 0 : x->iv[0], x->t.dtype };
			sk_expr *y = build(ctx, SKOP_MATMUL, o2, 2, iv2, 2, 0, -1);
			if (!y || y->t.dtype != x->t.dtype) { if (y) release(y); clear_error(); continue; }
			y->made = x->made;
			repl[x] = y;
			continue;
		}
		sk_expr *y = ok ? rebuild(ctx, x, ops) : nullptr;
		if (!y || y->t.dtype != c) { if (y) release(y); clear_error(); continue; }
		y->made = x->made;   /* (in the place of the step it computes: the order, and the memory laid out by it, as written) */
		Operand o[1]; o[0].e = y;
		sk_expr *z = build(ctx, SKOP_CAST, o, 1, nullptr, 0, 0, x->t.dtype);
		release(y);
		if (!z) { clear_error(); continue; }
		z->made = x->made;
		repl[x] = z;
	}
	std::vector<sk_expr *> res;
	const bool ok = !repl.empty() && rewrite_roots(ctx, b->roots, repl, res);
	for (auto &kv : repl) release(kv.second);
	for (auto &kv : casts) if (kv.second) release(kv.second);
	if (!ok) { for (sk_expr *r : res) release(r); clear_error(); return nullptr; }
	Bound *nb = bound_build(res, b->prog->ranges);
	for (sk_expr *r : res) release(r);
	if (!nb) clear_error();
	else nb->decomposed = b->decomposed;
	if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: compute dtypes of %u steps for %s: asked in %.1f ms, %u steps typed in %.1f ms\n", (unsigned)p->nsteps, be->name.c_str(),
		std::chrono::duration<double, std::milli>(t1 - t0).count(), ntyped, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
	return nb;
}

/* b with its fusion groups formed into generated kernels (kernel.cpp, kgen::fuse); null when none was formed (or after an error) */
/* groups: the groups another plan of the same shape class kept, formed as they are (fusion's cache); members: per kernel formed, its nodes */
Bound *bound_fused(sk_context *ctx, Bound *b, const std::map<const sk_expr *, std::vector<int64_t>> *sizes, BackendRec *be, const sk_program *sized, const std::vector<std::vector<const sk_expr *>> *groups,
	std::map<const void *, std::vector<const sk_expr *>> *members)
{
	std::map<const sk_expr *, sk_expr *> repl;
	std::vector<std::string> notes;
	/* (compiler round 4) the steps the backend computes inside operations of its own (sk_backend.own_steps): no group takes them */
	std::set<const sk_expr *> leave;
	if (!groups && be && be->b.struct_size >= offsetof(sk_backend, own_steps) + sizeof be->b.own_steps && be->b.own_steps) {
		const sk_program *p = sized ? sized : &b->prog->p;
		std::vector<uint8_t> taken(p->nsteps, 0);
		if (be->b.own_steps(be->b.state, p, taken.data()))
			for (uint32_t i = 0; i < p->nsteps && i < b->prog->step_expr.size(); i++) if (taken[i] && b->prog->step_expr[i]) leave.insert(b->prog->step_expr[i]);
		clear_error();
		if (getenv("SKEIN_FUSE_DEBUG") && !leave.empty()) {   /* (and which operations: how many of each) */
			std::map<std::string, int> by;
			for (const sk_expr *x : leave) by[op_names[x->op]]++;
			std::string l;
			for (auto &kv : by) l += " " + kv.first + " " + std::to_string(kv.second);
			fprintf(stderr, "fusion: %zu steps left to %s's own operations:%s\n", leave.size(), be->name.c_str(), l.c_str());
		}
	}
	g_fusion_passes++;
	double peak[2] = { -1, -1 };
	kgen::fuse_strict = tl_compiling && tl_compiling->fuse_strict;   /* (the plan of a graph whose plan with the margin did not fit) */
	kgen::fuse(ctx, b->roots, repl, notes, sizes, leave.empty() ? nullptr : &leave, members, groups, peak);
	b->fusion_peak[0] = peak[0]; b->fusion_peak[1] = peak[1];   /* (the plan's figures whether or not a kernel formed) */
	if (getenv("SKEIN_FUSE_DEBUG")) for (const std::string &n : notes) fprintf(stderr, "fusion: %s\n", n.c_str());
	if (repl.empty()) { clear_error(); return nullptr; }
	/* a kernel runs where its operands are made, and each of its results where the value it stands for was (rebuild_placed() keeps these places) */
	for (auto &kv : repl) {
		sk_expr *y = kv.second, *k = y->op == SKOP_RESULT ? y->in[0] : nullptr;
		if (!k) continue;
		/* (compiler round 6) the operands that are computed: a constant the kernel's making wrote (the 1 of a sigmoid's gradient) is made
		 * after every node of the graph, and a kernel placed by it, and with it everything that reads it, came after all that was written
		 * before: in a checkpointed training step every layer's gradients after every layer's recomputation (762 MB held where the
		 * unfused step holds 247; tests/ggml/fusion_checkpoint_memory.phpt) */
		uint64_t m = 0;
		for (uint32_t i = 0; i < k->n; i++) if (k->in[i]->op != SKOP_CONSTANT) m = std::max(m, k->in[i]->made);
		k->made = m;
		y->made = std::max(kv.first->made, m);
	}
	/* the graph with each group's values read from its kernel */
	std::vector<sk_expr *> res;
	bool ok = rewrite_roots(ctx, b->roots, repl, res);
	for (auto &kv : repl) release(kv.second);
	if (!ok) {
		if (getenv("SKEIN_FUSE_DEBUG")) fprintf(stderr, "fusion: the graph with its kernels was not made: %s\n", last_error() && last_error()->message ? last_error()->message : "a cycle");
		for (sk_expr *r : res) release(r);
		clear_error();
		return nullptr;
	}
	Bound *nb = bound_build(res, b->prog->ranges);
	for (sk_expr *r : res) release(r);
	if (!nb && getenv("SKEIN_FUSE_DEBUG")) fprintf(stderr, "fusion: the program with its kernels was not made: %s\n", last_error() && last_error()->message ? last_error()->message : "?");
	if (!nb) clear_error();
	else { nb->decomposed = b->decomposed; nb->fusion_peak[0] = peak[0]; nb->fusion_peak[1] = peak[1]; }   /* (what b decomposed and why, as its expansions keep it: the plan's attention_choices) */
	return nb;
}

/* the generated kernels among b's steps */
int fused_kernels_in(const Bound *b)
{
	int n = 0;
	for (const sk_step &s : b->prog->steps) if (s.kind == SK_STEP_OP && s.op == SKOP_EXTERNAL && s.name && !strcmp(s.name, kgen::KERNEL_NAME)) n++;
	return n;
}

/* the same outputs with these nodes replaced by their decompositions */
Bound *bound_expand(sk_context *ctx, Bound *b, const std::set<const sk_expr *> &nodes)
{
	std::vector<sk_expr *> res;
	Bound *nb;
	/* (compiler round 4) generated kernels decomposed again (a group the backend does not claim, or one measured slower than its operations):
	 * the operations and every node after them keep the places the fused graph's nodes had among the steps, as fusion's own rewrite keeps
	 * them. Made in the order they are built, the nodes after a declined kernel came last in the written order (the order a backend lays a
	 * plan's memory out by): a checkpointed training step with one kernel of two declined held 720 MB where it holds 247 with both or none */
	bool placed = !nodes.empty();
	for (const sk_expr *x : nodes) if (!(x->op == SKOP_EXTERNAL && x->ext && x->ext->name == kgen::KERNEL_NAME)) placed = false;

	if (!substitute(ctx, nullptr, 0, b->roots, res, nullptr, &nodes, nullptr, placed)) return nullptr;
	nb = bound_build(res, b->prog->ranges);
	for (sk_expr *r : res) release(r);
	return nb;
}

/* every decomposable step, until none is left (a decomposition may hold named operations); owned by b ("*"). sc: a run's shapes, for a program
 * of symbolic sizes whose decompositions need one (gated_delta_rule's number of tokens): decomposed for those shapes, owned per shape */
static Bound *decomposed_chain(sk_context *ctx, Bound *b, const ShapeCtx *sc = nullptr)
{
	Bound *cur = b;

	for (int round = 0; round < 16; round++) {
		std::set<const sk_expr *> nodes;
		for (uint32_t i = 0; i < cur->prog->steps.size(); i++) {
			const sk_step &s = cur->prog->steps[i];
			if (s.decomposable && s.op != SKOP_WHILE_LOOP && s.op != SKOP_COND) nodes.insert(cur->prog->step_expr[i]);   /* (loops and branches stay: ctl_bodies_decomposed()) */
		}
		if (nodes.empty()) return cur;
		std::unique_ptr<Bound> &slot = cur->expanded[sc ? "*" + sc->sig : std::string("*")];
		if (!slot) {
			std::vector<int64_t> sdims;
			std::vector<std::vector<int64_t>> sivs;
			std::vector<sk_step> ssteps;
			std::map<const sk_expr *, std::vector<int64_t>> hint, hmax;
			if (sc) sized_steps(cur, *sc, sdims, sivs, ssteps, hint, &hmax);
			bld::tl_dim_hint = sc ? &hint : nullptr;
			bld::tl_dim_max = sc && sc->bounded ? &hmax : nullptr;
			slot.reset(bound_expand(ctx, cur, nodes));
			bld::tl_dim_hint = bld::tl_dim_max = nullptr;
			if (!slot) return nullptr;
		}
		cur = slot.get();
	}
	fail(SK_E_INTERNAL, "The decompositions do not end");
	return nullptr;
}

/* the bodies of b's while_loop and cond steps (and of those inside them) with their named operations decomposed as well (owned by the bodies) */
static bool ctl_bodies_decomposed(sk_context *ctx, Bound *b)
{
	for (uint32_t i = 0; i < b->prog->steps.size(); i++) {
		sk_step &s = b->prog->steps[i];
		if (s.kind != SK_STEP_OP || (s.op != SKOP_WHILE_LOOP && s.op != SKOP_COND) || i >= b->prog->step_expr.size()) continue;
		const sk_expr *x = b->prog->step_expr[i];
		Bound *eb = ctl_body(x) ? decomposed_chain(ctx, ctl_body(x)) : nullptr;
		if (!eb) return false;
		ctl_patch(eb, x);
		if (!ctl_bodies_decomposed(ctx, eb)) return false;
		s.body = &eb->prog->p;
	}
	return true;
}

/* a copy that its caller owns: graph_program_primitives() */
Bound *bound_decomposed(sk_context *ctx, Bound *b)
{
	Bound *d = decomposed_chain(ctx, b);
	if (!d) return nullptr;
	std::vector<sk_dim_range> r = d->prog->ranges;
	Bound *nb = bound_build(d->roots, r);
	if (nb && !ctl_bodies_decomposed(ctx, nb)) { delete nb; return nullptr; }
	return nb;
}

static bool elementwise_op(int32_t op)
{
	switch (op) {
	SKOP_CASES_FLOAT_KERNEL return true;
	default: return false;
	}
}

/* what running the decomposition of x on inputs of types `in` costs: its operations, the bytes of its values, and the most memory alive at once
 * (with the stage's margin). A loop's decomposition keeps the named operations of its iterations whole, as the backend that runs the loop
 * claims them; one that backend `be` does not claim (any, without `be`) runs as its own decomposition there, and the most alive while it runs
 * is the loop's values alive then and its decomposition's peak (round 54: a checkpointed model's backward loop recomputes each layer, and
 * ggml decomposes the attention's gradient, whose scores [heads, T, T] were not counted: 0.8 GB short at 4096 tokens). policy: the program
 * whose resolved policy (precision, prefer, fused kernels) the claims see */
bool decomposition_stats(const sk_expr *x, const std::vector<Type> &in, uint32_t *ops, uint64_t *bytes, uint64_t *peak, BackendRec *be, const sk_program *policy, int depth,
	uint64_t *peak_emulated, uint64_t align)
{
	sk_context *ctx = x->ctx;
	std::vector<sk_expr *> ph, outs;
	bool ok = true;

	*ops = 0; *bytes = 0; *peak = 0;
	uint64_t emul = 0;   /* (peak_emulated: the most alive while a Float32 product above 'medium' runs emulated, with its temporaries; placement.cpp) */
	for (size_t j = 0; j < in.size() && ok; j++) {
		sk_dim d[SK_MAX_NDIM];
		sk_expr *e = nullptr;
		for (int a = 0; a < in[j].ndim && a < SK_MAX_NDIM; a++) { d[a].value = in[j].dims[a]; d[a].symbol = nullptr; d[a].name = nullptr; }
		std::string name = "#" + std::to_string(j);   /* (each its own name: one program cannot have two inputs of one name) */
		if (sk_input(ctx, name.c_str(), (sk_dtype)in[j].dtype, in[j].ndim, d, &e) != SK_OK) ok = false; else ph.push_back(e);
	}
	if (ok && SKOP_IS_NAMED(x->op)) ok = decompose_named(ctx, x, ph, outs);
	else if (ok && x->ext && x->ext->decompose) {
		outs.assign(x->ext->outputs.size(), nullptr);
		ok = x->ext->decompose(x->ext->user_data, ctx, (const sk_expr *const *)ph.data(), ph.size(), x->ext->attrs.v.data(), x->ext->attrs.v.size(), outs.data(), outs.size()) == SK_OK;
	} else ok = false;
	for (sk_expr *e : outs) if (!e) ok = false;
	if (ok) {
		std::unique_ptr<Bound> b(bound_build(outs, {}));
		Bound *d = !b ? nullptr : x->op == SKOP_SCAN ? b.get() : decomposed_chain(ctx, b.get());   /* (a loop: its iterations as they are, the named operations in them whole, as the backend that runs the loop would claim them) */
		if (!d) ok = false;
		/* (compiler round 2) the decomposition as the stage runs it: its element-wise and row-wise operations fused into generated kernels, where
		 * the backend claims every kernel formed (a kernel's results are one node, held until the last reader of any of them, each kernel's own
		 * node: 56 kernels of an LSTM and a GRU over 5 steps held 6.5 KB more on ggml-cuda than the unfused walk counted). SKEIN_FUSE=0: unfused */
		std::unique_ptr<Bound> fz;
		if (ok && be && policy && fusion_wanted() && !d->fused && backend_runs_kernels(be, policy->device)) {
			fz.reset(bound_fused(ctx, d, nullptr));
			if (fz) {
				fz->prog->p.prefer = policy->prefer; fz->prog->p.matmul_precision = policy->matmul_precision; fz->prog->p.deterministic = policy->deterministic;
				fz->prog->p.fused_kernels = policy->fused_kernels; fz->prog->p.numerics = policy->numerics; fz->prog->p.device = policy->device;
				bool all = true;
				for (uint32_t i = 0; i < fz->prog->p.nsteps && all; i++) {
					const sk_step &q = fz->prog->steps[i];
					if (q.kind == SK_STEP_OP && q.op == SKOP_EXTERNAL && q.name && !strcmp(q.name, kgen::KERNEL_NAME)) all = backend_claims(be, &fz->prog->p, i, nullptr, 0);
				}
				if (all && fused_kernels_in(fz.get())) d = fz.get(); else fz.reset();
			}
		}
		uint32_t ns = ok ? d->prog->p.nsteps : 0;
		const sk_step *st = ok ? d->prog->steps.data() : nullptr;
		std::vector<uint32_t> at(ns), pos(ns), last(ns, 0);   /* at: the steps in the order they were made (what a backend that schedules runs) */
		for (uint32_t i = 0; i < ns; i++) at[i] = i;
		auto claims_with = [&](uint32_t i) {   /* (the loop's program under the enclosing program's policy) */
			if (policy) { d->prog->p.matmul_precision = policy->matmul_precision; d->prog->p.prefer = policy->prefer; d->prog->p.deterministic = policy->deterministic;
				d->prog->p.fused_kernels = policy->fused_kernels; d->prog->p.numerics = policy->numerics; }
			return backend_claims(be, &d->prog->p, i, nullptr, 0);
		};
		/* (widen round 10) the steps that read a named operation of the loop that runs as its decomposition, directly or not, come after every
		 * step that does not: a decomposition replaces its operation by new steps, made after every step it leaves as it was, and the backend
		 * computes in the order steps were made. In an unrolled checkpointed loop whose BFloat16 silu_grad, rms_norm_grad or rope_grad is
		 * decomposed (prefer 'accuracy': no fused kernels) every layer's recomputation runs before the first gradient and is held until its
		 * layer's gradient: SmolLM2-135M's step at 4096 tokens held 1.13 times its estimate on ggml-cuda (runs/widen/r9: 28 layers' gate and up
		 * products alive at once) */
		std::vector<char> late(ns, 0);
		if (x->op == SKOP_SCAN && depth < 3)
			for (uint32_t i = 0; i < ns; i++) {   /* (the steps are in an order their operands come first) */
				bool l = st[i].kind == SK_STEP_OP && SKOP_IS_NAMED(st[i].op) && st[i].decomposable && i < d->prog->step_expr.size() && d->prog->step_expr[i] && (!be || !claims_with(i));
				for (uint32_t j = 0; j < st[i].noperands && !l; j++) l = (uint32_t)st[i].operands[j] < i && late[st[i].operands[j]];
				late[i] = l;
			}
		std::stable_sort(at.begin(), at.end(), [&](uint32_t a, uint32_t b) { return late[a] != late[b] ? late[a] < late[b] : st[a].made < st[b].made; });
		for (uint32_t k = 0; k < ns; k++) pos[at[k]] = k;
		for (uint32_t i = 0; i < ns; i++) for (uint32_t j = 0; j < st[i].noperands; j++) last[st[i].operands[j]] = std::max(last[st[i].operands[j]], pos[i]);
		for (uint32_t k = 0; ok && k < d->prog->p.noutputs; k++) last[d->prog->p.outputs[k]] = ns - 1;   /* (its results too: a stacking copy makes them while its rows are alive) */
		/* (a generated kernel: its results are values of their own, each alive from the kernel to its own last reader; compiler round 6:
		 * until then one node of all of them, alive until the last reader of any) */
		std::vector<std::vector<std::pair<uint64_t, uint32_t>>> kres(ns);   /* per kernel, per result read: its bytes and its last reader's position */
		std::vector<char> kernel(ns, 0);
		for (uint32_t i = 0; ok && i < ns; i++) {
			const sk_step &q = st[i];
			if (q.kind == SK_STEP_OP && q.op == SKOP_EXTERNAL && q.name && !strcmp(q.name, kgen::KERNEL_NAME)) kernel[i] = 1;
		}
		for (uint32_t k = ns; ok && k-- > 0;) {   /* (in reverse: a result's last reader is known when its kernel is reached) */
			const sk_step &q = st[at[k]];
			if (q.kind != SK_STEP_OP || q.op != SKOP_RESULT || q.noperands < 1 || !kernel[q.operands[0]] || q.dtype < 0 || q.ndim < 0) continue;
			uint64_t n = 1;
			for (int a = 0; a < q.ndim; a++) n *= q.dims[a] > 0 ? (uint64_t)q.dims[a] : 1;
			kres[q.operands[0]].push_back({ (n * desc(q.dtype).bits + 7) / 8, last[at[k]] });
		}
		std::vector<uint64_t> freed(ns + 1, 0), sz(ns, 0);   /* sz: the bytes a step's value takes (0: a view, an input) */
		std::vector<bool> is_result(ns, false);
		for (uint32_t k = 0; ok && k < d->prog->p.noutputs; k++) is_result[d->prog->p.outputs[k]] = true;
		uint64_t live = 0, largest = 0;
		/* (widen round 10) per Float16 or BFloat16 value: read by a 16-bit element-wise step or kernel (ggml computes those in Float32 and keeps one
		 * widened Float32 copy of the operand for all its readers, alive with it), or a permute read by a product (made contiguous: ggml's 16-bit
		 * products read no transposed operand). Counted as a view and at its own size, the checkpointed BFloat16 loop of
		 * estimate_checkpoint_recompute held 1.24 times its estimate under prefer 'accuracy' (its gradients decomposed: runs/widen/r10/ck3.out) */
		std::vector<char> widened(ns, 0), made_cont(ns, 0);
		/* (widen round 15) a permutation its readers read where it is, never copied (the ggml plugin's): a weight's transpose [1, 0] read only as the
		 * second operand of products at precision 'high' or above (ggml_mul_mat(W, a) reads W as it is; a model's every linear layer; at 'medium'
		 * ggml-cuda multiplies a BFloat16 copy: tests/ggml/estimate_decomposed_scan_alignment.phpt held 1.007 times its estimate), and the swap of axes 1 and 2 of 4 read by
		 * one rope (ROPE of the source in its own layout). Counted as copies (widen round 14), the checkpointed 12-layer llama of PlacementMemoryTest's
		 * round-43 case was estimated 18.9 MB of activations against 8.4 MB held on ggml-cpu (25.0 against 18.3 without checkpointing); with
		 * these read in place 17.3 MB */
		std::vector<char> read_in_place(ns, 0);
		if (ok) {
			std::vector<int> readers(ns, 0), fit(ns, 0);
			for (uint32_t r = 0; r < ns; r++) {
				const sk_step &q = st[r];
				if (q.kind != SK_STEP_OP) continue;
				for (uint32_t j = 0; j < q.noperands; j++) {
					uint32_t o = (uint32_t)q.operands[j];
					const sk_step &os = st[o];
					if (os.kind != SK_STEP_OP || os.op != SKOP_PERMUTE_DIMS) continue;
					readers[o]++;
					bool wt = os.ndim == 2 && os.niv >= 2 && os.iv[0] == 1 && os.iv[1] == 0 && q.op == SKOP_MATMUL && j == 1
						&& sk_step_precision(policy, &q) >= SK_PRECISION_HIGH;   /* (at 'medium' a GPU's product takes a BFloat16 copy of a Float32 weight: the cast cache) */
					bool heads = os.ndim == 4 && os.niv >= 4 && os.iv[0] == 0 && os.iv[1] == 2 && os.iv[2] == 1 && os.iv[3] == 3 && q.op == SKOP_ROPE && j == 0;
					if (wt) fit[o] |= 1; else if (heads) fit[o] |= 2; else fit[o] |= 4;
				}
			}
			for (uint32_t i = 0; i < ns; i++)
				read_in_place[i] = !is_result[i] && readers[i] > 0 && (fit[i] == 1 || (fit[i] == 2 && readers[i] == 1));
		}
		for (uint32_t i = 0; ok && i < ns; i++) {
			const sk_step &r = st[i];
			if (r.kind != SK_STEP_OP) continue;
			bool narrow_f32 = (r.dtype == SK_BFLOAT16 || r.dtype == SK_FLOAT16) && (elementwise_op(r.op) || SKOP_IS_NAMED(r.op));
			for (uint32_t j = 0; j < r.noperands; j++) {
				const sk_step &o = st[r.operands[j]];
				if (o.dtype != SK_BFLOAT16 && o.dtype != SK_FLOAT16) continue;
				if (narrow_f32) widened[r.operands[j]] = 1;
				if (r.op == SKOP_MATMUL && o.kind == SK_STEP_OP && o.op == SKOP_PERMUTE_DIMS) made_cont[r.operands[j]] = 1;
			}
		}
		for (uint32_t k = 0; k < ns; k++) {   /* the values alive at once in that order */
			uint32_t i = at[k];
			const sk_step &s = st[i];
			uint64_t n = 1;
			if (kernel[i]) {   /* (compiler round 2) a generated kernel: its results are written by the kernel, not in place; (round 6) each a value of its own */
				(*ops)++;
				for (const auto &kr : kres[i]) {
					n = kr.first;
					*bytes += n;
					if (align > 1) n = (n + align - 1) / align * align;
					largest = std::max(largest, n);
					live += n; freed[std::max(kr.second, k)] += n; sz[i] += n;
				}
			} else if (s.kind == SK_STEP_OP && s.op != SKOP_CONSTANT && s.op != SKOP_RESULT) {
				(*ops)++;
				if (s.dtype >= 0 && s.ndim >= 0) {
					for (int a = 0; a < s.ndim; a++) n *= s.dims[a] > 0 ? (uint64_t)s.dims[a] : 1;
					/* (widen round 9) a Float16 or BFloat16 product: held as ggml makes it, in Float32 (its readers widen it anyway) */
					n = s.op == SKOP_MATMUL && (s.dtype == SK_BFLOAT16 || s.dtype == SK_FLOAT16) ? 4 * n : (n * desc(s.dtype).bits + 7) / 8;
					*bytes += n;
					/* (widen round 14) alive, a value takes its bytes rounded up to the device's alignment (sk_backend_device.value_alignment, as place.c
					 * counts a stage's own values): the memory gate's RNN step (its scans decomposed into a few hundred values of 24 to 96 bytes,
					 * each 128 on ggml-cuda) held 1.05 times the estimate once the emulation's extra at 'high' no longer covered it */
					if (align > 1) n = (n + align - 1) / align * align;
					largest = std::max(largest, n);
					bool view = s.op == SKOP_RESHAPE || s.op == SKOP_PERMUTE_DIMS || s.op == SKOP_SLICE || s.op == SKOP_BROADCAST_TO;   /* (backends make these views, or read them as they are) */
					/* (widen round 14) but a permutation that moves an axis of more than one element is a copy where the backend's operations
					 * want their rows contiguous (ggml: permute() made contiguous), and a broadcast one where it is not read by a broadcasting
					 * operation (ggml's REPEAT): values of their own, alive until their last reader. The memory gate's RNN step on ggml-cuda (its
					 * scans decomposed: 105 such copies and 49 repeats of 24 to 96 bytes, each 128 there) held 1.015 times the estimate with the
					 * values aligned */
					if (view && (s.op == SKOP_PERMUTE_DIMS || s.op == SKOP_BROADCAST_TO) && !read_in_place[i]) {
						bool moves = s.op == SKOP_BROADCAST_TO;
						if (!moves) {
							const sk_step &o = st[s.operands[0]];
							int last_ax = -1;   /* (the axes of more than one element in the result's order: a copy unless still in their order) */
							for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) {
								int src = (int)s.iv[a];
								if (src < 0 || src >= o.ndim || o.dims[src] == 1) continue;
								if (src < last_ax) moves = true;
								last_ax = src;
							}
						}
						if (moves) view = false;
					}
					if (made_cont[i]) view = false;
					if (widened[i] && !view && s.op != SKOP_MATMUL) n *= 3;   /* (its 16 bits and the 32 of its widened copy; a product's is held in Float32 already) */
					/* inside a loop's named operation (depth > 0): an elementwise step writes over an operand of its size that it reads last, as
					 * ggml's allocator does (in place), so it adds nothing; at depth 0 every value its own (the estimate as it was) */
					int32_t over = -1;
					if (depth && !view && elementwise_op(s.op))
						for (uint32_t j = 0; j < s.noperands && over < 0; j++) { int32_t o = s.operands[j]; if (sz[o] == n && last[o] == k && !is_result[o]) over = o; }
					if (over >= 0) { freed[k] -= sz[over]; freed[std::max(last[i], k)] += n; sz[i] = n; }
					else if (!view) { live += n; freed[std::max(last[i], k)] += n; sz[i] = n; }
				}
			}
			*peak = std::max(*peak, live);
			if (s.kind == SK_STEP_OP && (s.dtype == SK_BFLOAT16 || s.dtype == SK_FLOAT16) && s.ndim >= 0 && (s.op == SKOP_MATMUL || elementwise_op(s.op) || SKOP_IS_NAMED(s.op))) {
				/* (widen round 9) a Float16 or BFloat16 product, element-wise operation or kernel computed in Float32 (ggml's products write Float32,
				 * its element-wise kernels read it): while it runs, its result in Float32 and its 16-bit operands widened, beyond the values (place.c's
				 * bf16_staging() for a stage's own steps; the loop's were not counted: a checkpointed BFloat16 loop held 1.3 times its estimate) */
				uint64_t w = s.op == SKOP_MATMUL ? 0 : 2 * n;
				for (uint32_t j = 0; j < s.noperands; j++) {
					const sk_step &o = st[s.operands[j]];
					if (o.dtype != SK_BFLOAT16 && o.dtype != SK_FLOAT16) continue;
					uint64_t m = 4;
					for (int a = 0; a < o.ndim; a++) m *= o.dims[a] > 0 ? (uint64_t)o.dims[a] : 1;
					w += m;
				}
				*peak = std::max(*peak, live + w);
			}
			if (peak_emulated && s.kind == SK_STEP_OP && s.op == SKOP_MATMUL && s.noperands == 2 && st[s.operands[0]].dtype == SK_FLOAT32 && st[s.operands[1]].dtype == SK_FLOAT32
				&& sk_step_precision(policy ? policy : &d->prog->p, &s) > SK_PRECISION_MEDIUM) {
				auto by = [&](uint32_t k) { uint64_t m = 4; for (int a = 0; a < st[k].ndim; a++) m *= st[k].dims[a] > 0 ? (uint64_t)st[k].dims[a] : 1; return m; };
				emul = std::max(emul, live + 3 * (by(s.operands[0]) + by(s.operands[1])) + 5 * by(i));   /* (as placement.cpp's decomp_costs() for a product of the program) */
			}
			if (x->op == SKOP_SCAN && s.kind == SK_STEP_OP && SKOP_IS_NAMED(s.op) && s.decomposable && depth < 3 && i < d->prog->step_expr.size() && d->prog->step_expr[i]
				&& (!be || !claims_with(i))) {   /* a named operation of the loop that runs as its decomposition */
				std::vector<Type> ti(s.noperands);
				for (uint32_t j = 0; j < s.noperands; j++) {
					const sk_step &os = st[s.operands[j]];
					ti[j].dtype = os.dtype; ti[j].ndim = os.ndim;
					for (int a = 0; a < os.ndim && a < SK_MAX_NDIM; a++) ti[j].dims[a] = os.dims[a];
				}
				uint32_t io = 0; uint64_t ib = 0, ip = 0;
				if (decomposition_stats(d->prog->step_expr[i], ti, &io, &ib, &ip, be, policy, depth + 1, nullptr, align) && ip > n) *peak = std::max(*peak, live + ip - n);
			}
			live -= freed[k];
		}
		if (!depth) *peak += 2 * largest + (align > 1 ? align : 0);   /* (compiler round 2: and the buffer the backend lays its values in is itself rounded up to the device's alignment: the unfused scan of estimate_decomposed_scan_alignment held 128 bytes more than the walk once shared subexpressions took values out of it) */   /* (the margin of a backend's temporaries, twice the largest value: once, not again for a named operation inside;
		                                     * round 58: three times, with place.c's stage margin on top, estimated a recurrent network's run at twice what it held) */
		if (peak_emulated) *peak_emulated = std::max(*peak, emul + (depth ? 0 : 2 * largest + (align > 1 ? align : 0)));
	}
	for (sk_expr *e : outs) if (e) release(e);
	for (sk_expr *e : ph) release(e);
	if (!ok) clear_error();
	return ok;
}

bool kernels_required(const std::vector<std::string> &options)
{
	for (const std::string &o : options) if (o == "require_kernels=true" || o == "require_kernels=1") return true;
	return false;
}

bool backend_claims(BackendRec *be, const sk_program *p, uint32_t i, char *why, size_t whylen)
{
	if (why && whylen) why[0] = 0;
	if (!be->b.claims || be->b.struct_size < offsetof(sk_backend, claims) + sizeof be->b.claims) {
		if (why && whylen) snprintf(why, whylen, "the backend claims no operations");
		return false;
	}
	/* (compiler round 3) SKEIN_KERNEL_DECLINE=<id>,<id>... (the ids of SKEIN_FUSE_DEBUG's notes; "all": every one): those generated kernels run as
	 * their operations on every device, as if their backend had declined them. A switch for measuring what one kernel costs or saves inside a
	 * model's graph (read each time; plans made before keep their kernels) */
	if (const char *dl = getenv("SKEIN_KERNEL_DECLINE"); dl && *dl && p->steps[i].op == SKOP_EXTERNAL && p->steps[i].name && !strcmp(p->steps[i].name, kgen::KERNEL_NAME)) {
		std::string id = kgen::kernel_id(p->steps[i]);
		if (!strcmp(dl, "all") || (!id.empty() && strstr(dl, id.c_str()))) { if (why && whylen) snprintf(why, whylen, "generated kernel %s is declined (SKEIN_KERNEL_DECLINE)", id.c_str()); return false; }
	}
	return be->b.claims(be->b.state, p, i, why, whylen);
}

/* (compiler round 3) whether a generated kernel can run in a program on be's `device` (null or "": the program names none): fusion groups are
 * formed only then. A backend that claims nothing runs none (the reference backend formed every graph's groups and decomposed them again: 6.5 ms
 * of a 24-layer stack's 8 ms plan); one with runs_kernels() says (ggml-cpu, ggml-vulkan with its generated kernels off); another is asked kernel
 * by kernel, as before */
bool backend_runs_kernels(BackendRec *be, const char *device)
{
	if (!be->b.claims || be->b.struct_size < offsetof(sk_backend, claims) + sizeof be->b.claims) return false;
	if (be->b.struct_size < offsetof(sk_backend, runs_kernels) + sizeof be->b.runs_kernels || !be->b.runs_kernels) return true;
	return be->b.runs_kernels(be->b.state, device && *device ? device : nullptr, nullptr, 0);
}

/* ---- (compiler round 4) fusion's cost model: a group is a kernel only where the kernel is measured faster than its operations ----
 * A kernel that fusion formed (not one the code asked for: a SkeinLang loop lowered with kernels is run as written) is timed once against its
 * decomposition, on the device it would run on, at the sizes of the plan that first meets it: two small programs (the kernel alone; the
 * operations it replaces, as the backend runs them unfused), the same operands on the device, the median time of a run of each. The answer is
 * kept per kernel source, backend, device and number of rows (by powers of two), in the process and beside the compiled kernels on disk
 * (<cache>/kernels/<hash>.cost: "kernel-us operations-us"; SKEIN_KERNEL_NOCACHE: not on disk), for the builds of libskein and the plugin that
 * measured it. No list of operations and no device's figures are written here: what is slower on the device at hand is not formed there.
 * SKEIN_FUSE_MEASURE=0: every group the backend claims is a kernel, unmeasured (tests of the kernels themselves; tracing a difference). */
namespace {
struct KCost { double k = 0, d = 0, r = -1; };   /* us a run: the kernel, its operations (0: could not be measured: the kernel is kept); r: what the measurement tells apart (-1: not measured) */
std::mutex g_kcost_mu;
std::map<std::string, KCost> g_kcost;
thread_local int tl_kcost_measuring = 0;   /* inside a measurement: its own programs are compiled as they are */

const sk_attr *kstep_attr(const sk_step &s, const char *name)
{
	for (uint32_t k = 0; k < s.nattrs; k++) if (!strcmp(s.attrs[k].name, name)) return &s.attrs[k];
	return nullptr;
}

/* (the least of the runs: what a run costs when nothing else delays it; a median moved by 3 us between two measurements of one kernel) */
double kcost_least(const std::vector<double> &v) { return v.empty() ? 0 : *std::min_element(v.begin(), v.end()); }
/* (compiler 4) the median of the runs, as PyTorch Inductor's autotuning (do_bench) takes of its repetitions: a kernel's decision is made on it.
 * The least is the run nothing delayed, which a program of more launches reaches less often: one of 96 lucky runs decided */
static double kcost_median(std::vector<double> v)
{
	if (v.empty()) return 0;
	std::sort(v.begin(), v.end());
	return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

/* formed: the kernel, unless it is measured slower than its operations by more than the measurement tells apart. (compiler round 6) What the
 * measurement tells apart is measured: the kernel's program is timed twice among the others, and the two differ by r. (compiler 4, decision)
 * The kernel is declined only where it is slower by more than twice that and by more than a twentieth of the operations' time; within the
 * margin it is formed. Until then the operations stayed within the margin: a decision of the noise, made again in each fresh cache and kept
 * on disk. The gelu and bias add of the chess encoder's step at d = 512 (141 against 168 us alone, 10.9 us apart) was formed in one process
 * and declined in the next, and in the step the kernel costs some 97 us where its operations cost 140: declined, the step paid 0.5 ms of GPU
 * time more. A kernel holds one launch and one pass over its values where its operations hold several; a measurement of each alone, its
 * operands warm in the cache, favours the operations. (r < 0, a test's figures: the twentieth alone) */
/* (compiler 4) the one rule of a measured choice: an alternative (alt us a run) takes the place of the default (def us) only where it is faster by
 * more than the measurement tells apart: a twentieth of its time, and twice r, the default's two times in the same measurement apart (r < 0: not
 * measured, a test's figures: the twentieth alone). thin: it does, but by less than twice that: kept in the process, not on disk, so that the next
 * process measures again (one sample under load, 8 % apart, decided attention_many's D 48 for the library and every later process kept it) */
static double leave_margin(double alt, double r) { return std::max(0.05 * alt, r >= 0 ? 2 * r : 0.0); }
static bool leaves_default(double def, double alt, double r) { return def > 0 && alt > 0 && def - alt > leave_margin(alt, r); }
static bool thin_lead(double def, double alt, double r) { return leaves_default(def, alt, r) && def - alt <= 2 * leave_margin(alt, r); }
bool kcost_faster(const KCost &c) { return c.k > 0 && !leaves_default(c.k, c.d, c.r); }

/* the kernel of step i (node x) and its operations, each timed alone on be's `device` at the step's sizes */
/* the least time of a run of each of n programs (bounds as be runs them, of inputs of the same names and sizes) on the device, in us:
 * compiled at their sizes, inputs of ones on the device, 4 runs each first (they lay the plan out and capture it where the backend replays
 * runs), then the programs in turn until the fastest is 15% from the next or 96 runs of each are in. false: not measured (fail_at) */
static bool time_bounds(BackendRec *be, Policy pol, const std::string &device, Bound **eb, int n, double *least, std::string &fail_at, bool median = false)
{
	bool ok = true;
	std::vector<void *> plans((size_t)n, nullptr);
	std::vector<std::shared_ptr<Prog>> spec((size_t)n);   /* (a program whose sizes follow from its integers, a reshape to computed sizes: at those sizes, as a plan is made) */
	std::map<std::string, DLManagedTensorVersioned *> on_dev;
	/* (perf2) what the measurement holds on the device: its inputs (once a name) and, at most, every value of each program (the plans are held
	 * together). Measured where that fits in half of what is free there now. Until then an operand of more than 16M elements was never
	 * measured, whatever the device had free: its kernel was kept unmeasured. Where it does not fit the kernel is kept, said why: it holds
	 * fewer values than its operations, which is what a device short of room needs */
	{
		auto bytes = [](const sk_step &st) -> uint64_t {
			sk_dtype_info di;
			if (st.dtype < 0 || st.ndim < 0 || sk_dtype_describe((sk_dtype)st.dtype, &di) != SK_OK) { clear_error(); return 0; }
			double m = 1;
			for (int a = 0; a < st.ndim; a++) m *= st.dims[a] > 0 ? (double)st.dims[a] : 1;
			return (uint64_t)std::min(m * (double)(di.size ? di.size : 1), 1e18);
		};
		uint64_t need = 0;
		std::set<std::string> seen;
		for (int w = 0; w < n; w++) {
			const sk_program &pp = eb[w]->prog->p;
			std::set<uint32_t> ins;
			for (size_t q = 0; q < eb[w]->names.size(); q++) {
				ins.insert(eb[w]->in_step[q]);
				if (seen.insert(eb[w]->names[q]).second) need += bytes(pp.steps[eb[w]->in_step[q]]);
			}
			for (uint32_t k = 0; k < pp.nsteps; k++) if (!ins.count(k) && pp.steps[k].kind == SK_STEP_OP) need += bytes(pp.steps[k]);
		}
		uint64_t room = device_room(be, device.c_str(), true).free_now;
		if (!room) { const uint64_t left = host_memory_left(false); room = left == UINT64_MAX ? 0 : left; }   /* (a device of host memory: what the process may still take) */
		if (room && need > room / 2) {
			char m[160];
			snprintf(m, sizeof m, "the measurement would hold %.0f MB, more than half of the %.0f MB free on the device", need / 1e6, room / 1e6);
			ok = false; fail_at = m;
		}
	}
	std::string dopt = "device=\"" + device + "\"";
	const char *ov[1] = { dopt.c_str() };
	for (int w = 0; w < n && ok; w++) {
		spec[w] = prog_specialised(eb[w], [](const sk_step &is, int a) -> int64_t { return a < is.ndim ? is.dims[a] : -1; }, [](const sk_step &, std::vector<int64_t> &) { return false; });
		clear_error();
		Prog *pg = spec[w] ? spec[w].get() : eb[w]->prog.get();
		pol.apply(pg->p);
		if (be->b.flags & SK_BACKEND_CONST_PARAMS) { pg->p.params = pg->params.data(); pg->p.param_paths = pg->param_paths.data(); pg->p.param_offsets = pg->param_offsets.data(); }
		if (!typed_products_ok(be, &pg->p) || be->b.compile(be->b.state, &pg->p, ov, 1, &plans[w]) != SK_OK || !plans[w]) { ok = false; fail_at = "the plan of program " + std::to_string(w) + ": " + (last_error()->message ? last_error()->message : ""); }
		pg->p.params = nullptr; pg->p.param_paths = nullptr; pg->p.param_offsets = nullptr;
	}
	/* the inputs, on the device: ones (a time does not depend on the values; ones divide and index without a fault) */
	for (int w = 0; w < n && ok; w++) for (size_t q = 0; q < eb[w]->names.size() && ok; q++) {
		if (on_dev.count(eb[w]->names[q])) continue;
		const sk_step &is = (spec[w] ? spec[w].get() : eb[w]->prog.get())->p.steps[eb[w]->in_step[q]];
		sk_dtype_info di;
		int64_t m = 1, shape[MAX_NDIM];
		for (int a = 0; a < is.ndim; a++) { shape[a] = is.dims[a]; m *= is.dims[a]; }
		if (is.dtype < 0 || is.ndim < 0 || m < 0 || sk_dtype_describe((sk_dtype)is.dtype, &di) != SK_OK || !di.size) { ok = false; fail_at = "an operand's type"; break; }
		std::vector<uint8_t> host((size_t)m * di.size + 8, 0);
		const float one = 1.0f;
		sk_convert(SK_FLOAT32, &one, 0, (sk_dtype)is.dtype, host.data(), 1, m);
		DLManagedTensorVersioned h{}, *d = nullptr;
		h.dl_tensor.data = host.data(); h.dl_tensor.device = { kDLCPU, 0 }; h.dl_tensor.ndim = is.ndim; h.dl_tensor.shape = shape;
		sk_dtype_to_dlpack((sk_dtype)is.dtype, &h.dl_tensor.dtype);
		if (sk_transfer(nullptr, &h, device.c_str(), &d) != SK_OK || !d) { ok = false; fail_at = std::string("an operand to the device: ") + (last_error()->message ? last_error()->message : ""); break; }
		on_dev[eb[w]->names[q]] = d;
	}
	auto run = [&](int w) -> double {
		Bound *e = eb[w];
		std::vector<const DLManagedTensorVersioned *> prm, in;
		for (sk_expr *pe : e->params) prm.push_back(pe->tensor);
		for (const std::string &nm : e->names) in.push_back(on_dev[nm]);
		std::vector<DLManagedTensorVersioned *> out(e->prog->p.noutputs, nullptr);
		auto t0 = std::chrono::steady_clock::now();
		sk_status st = be->b.run(be->b.state, plans[w], prm.data(), in.data(), e->scalars.data(), out.data());
		double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
		for (DLManagedTensorVersioned *o : out) if (o && o->deleter) o->deleter(o);
		if (st != SK_OK && fail_at.empty()) fail_at = "the run of program " + std::to_string(w) + ": " + (last_error()->message ? last_error()->message : "");
		return st == SK_OK ? us : -1;
	};
	for (int r = 0; r < 4 && ok; r++) for (int w = 0; w < n; w++) if (run(w) < 0) ok = false;
	std::vector<std::vector<double>> t((size_t)n);
	const auto m0 = std::chrono::steady_clock::now();
	for (int r = 0; r < 96 && ok; r++) {
		for (int w = 0; w < n; w++) { double us = run(w); if (us < 0) ok = false; t[w].push_back(us); }
		if (ok && ((r + 1) % 16 == 0 || r + 1 == 4)) {   /* (kcost.h) */
			std::vector<double> l;
			for (int w = 0; w < n; w++) l.push_back(kcost_least(t[w]));
			if (kcost_enough(l, r + 1, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count())) break;
		}
	}
	for (int w = 0; w < n; w++) least[w] = ok ? (median ? kcost_median(t[w]) : kcost_least(t[w])) : 0;   /* (median: a kernel's decision, kernel_measure()) */
	for (void *pl : plans) if (pl) be->b.free_plan(be->b.state, pl);
	for (auto &kv : on_dev) if (kv.second && kv.second->deleter) kv.second->deleter(kv.second);
	return ok;
}

/* (compiler 4, item ii) what kernel_measure() reads of the program, copied: a measurement refused under load is kept with it (Pending) and timed
 * later, when the program may be gone. Per operand: 0 the expression itself (a captured tensor or a constant), 1 a size of a value of type t,
 * 2 a value of type t */
struct KIn { size_t nres = 0; std::vector<int> mode; std::vector<Type> t; };
static bool kin_of(const sk_program *p, uint32_t i, const sk_expr *x, KIn &k, std::string &fail_at)
{
	const sk_step &s = p->steps[i];
	const sk_attr *re = kstep_attr(s, "row_elems");
	if (!re || re->kind != SK_ATTR_INTS || x->n != s.noperands) { fail_at = "its step's operands"; return false; }
	k.nres = re->u.ints.count;
	for (uint32_t j = 0; j < x->n; j++) {
		const sk_expr *u = x->in[j];
		Type t;
		if (u->n == 0 && u->op != SKOP_INPUT) { k.mode.push_back(0); k.t.push_back(t); continue; }
		const sk_step &os = p->steps[s.operands[j]];
		const bool dim = os.kind == SK_STEP_OP && os.op == SKOP_DIM && os.noperands == 1 && u->n == 1;
		const sk_step &ts = dim ? p->steps[os.operands[0]] : os;
		t.dtype = ts.dtype; t.ndim = ts.ndim;
		bool ok = ts.dtype >= 0 && ts.ndim >= 0 && ts.ndim <= MAX_NDIM;
		for (int a = 0; ok && a < ts.ndim; a++) { t.dims[a] = ts.dims[a]; if (ts.dims[a] < 0) ok = false; }
		if (!ok) { fail_at = "operand " + std::to_string(j) + (dim ? ": a size not known" : " of sizes not known"); return false; }
		k.mode.push_back(dim ? 1 : 2); k.t.push_back(t);
	}
	return true;
}
static Policy policy_of_prog(const sk_program *p)
{
	Policy pol;
	pol.prio = p->prefer; pol.prec = p->matmul_precision; pol.det = p->deterministic; pol.fused = p->fused_kernels; pol.num = p->numerics; pol.device = p->device ? p->device : "";
	return pol;
}

KCost kernel_measure(BackendRec *be, const KIn &kin, const sk_expr *x, const Policy &pol, const std::string &device, std::string &fail_at)
{
	KCost c;
	sk_context *ctx = x->ctx;
	std::vector<sk_expr *> ins, roots;
	std::unique_ptr<Bound> bk, bd;
	Bound *eb[2] = { nullptr, nullptr };
	bool ok = true;
	/* the operands: a captured tensor or a constant as it is (the plan holds it as the model's plan does), a computed value an input of its size;
	 * (a size of one of the program's values, which a reshape of the decomposition takes its sizes from: the size of an input of that value's
	 * sizes, so that the plans know it as the model's plan does) */
	for (uint32_t j = 0; j < x->n && ok; j++) {
		sk_expr *u = x->in[j];
		if (kin.mode[j] == 0) { ins.push_back(retain(u)); continue; }
		sk_expr *in = expr_new(ctx, SKOP_INPUT, kin.t[j], nullptr, 0, nullptr, 0, 0);
		in->name = strdup(((kin.mode[j] == 1 ? "kd" : "k") + std::to_string(j)).c_str());
		if (kin.mode[j] == 2) { ins.push_back(in); continue; }
		std::vector<sk_expr *> one{ in };
		sk_expr *d = rebuild(ctx, u, one);
		release(in);
		if (!d) { ok = false; fail_at = "operand " + std::to_string(j) + ": its size"; break; }
		ins.push_back(d);
	}
	sk_expr *y = ok ? rebuild(ctx, x, ins) : nullptr;
	if (ok && !y) fail_at = std::string("the kernel's node: ") + (last_error()->message ? last_error()->message : "");
	for (size_t k = 0; y && k < kin.nres; k++) {
		sk_expr *r = nullptr;
		if (sk_expr_result(y, k, &r) != SK_OK || !r) { ok = false; break; }
		/* (the program's result is one element of each: a model reads a kernel's results where they are, and so does the reader of the
		 * operations' results; whole results handed out would be copied, a permuted one element by element) */
		std::vector<int64_t> one;
		for (int a = 0; a < r->t.ndim; a++) { one.push_back(0); one.push_back(1); one.push_back(1); one.push_back(0); }
		Operand ro;
		ro.e = r;
		sk_expr *sl = r->t.ndim > 0 ? build(ctx, SKOP_SLICE, &ro, 1, one.data(), (uint32_t)one.size(), 0, -1) : retain(r);
		release(r);
		if (!sl) { ok = false; fail_at = std::string("a result's element: ") + (last_error()->message ? last_error()->message : ""); break; }
		roots.push_back(sl);
	}
	tl_kcost_measuring++;
	if (y && ok && !roots.empty()) {
		bk.reset(bound_build(roots, {}));
		if (bk) { std::set<const sk_expr *> nodes{ y }; bd.reset(bound_expand(ctx, bk.get(), nodes)); }
	}
	if (bk && bd) {
		eb[0] = for_backend(ctx, bk.get(), be, false, pol, nullptr, false);
		eb[1] = for_backend(ctx, bd.get(), be, false, pol, nullptr, false);
		ok = eb[0] && eb[1] && fused_kernels_in(eb[0]) == 1 && fused_kernels_in(eb[1]) == 0;
		if (!ok) fail_at = std::string("the two programs for the backend: ") + (last_error()->message ? last_error()->message : "");
		double least[3] = { 0, 0, 0 };
		Bound *three[3] = { eb[0], eb[1], eb[0] };   /* (the kernel's twice: what the measurement tells apart) */
		if (ok && time_bounds(be, pol, device, three, 3, least, fail_at, true)) { c.k = std::min(least[0], least[2]); c.d = least[1]; c.r = std::max(least[0], least[2]) - c.k; }
	}
	tl_kcost_measuring--;
	bk.reset(); bd.reset();
	for (sk_expr *r : roots) release(r);
	if (y) release(y);
	for (sk_expr *o : ins) release(o);
	clear_error();
	return c;
}
} // namespace

/* (compiler round 13) ACost::note: the library's implementations that were timed without a kernel their code asked for (the backend
 * did not take it: its group needs more memory than the device gives one), each with why; lines "<implementation>: <kernel and why>".
 * The plan names them among its "kernels_declined": such a candidate is timed as a row of small kernels and loses, or is not timed
 * at all, and nothing said so */
/* (compiler round 4, item 3) attention chooses its implementation by measurement on the target. For the attention of step i, which be
 * runs (x its node): the attention as the backend runs it, the standard library's flashAttention and, for one query a head, its flashDecoding
 * (skeinlang/std.skein, lowered with their loops as generated kernels: ops.cpp attention_std), each a small program at the plan's sizes
 * timed in turn on the device (the backend's: its own kernel where it claims the attention, else the decomposition, fused as a plan has it). 0: the backend's (also when nothing can be measured: sizes not known, an attention the two are not written
 * for, a device without generated kernels); 1: flashAttention; 2: flashDecoding, when it is faster than the backend's by more than a
 * twentieth, with why. Kept as the fusion costs are: by backend, device, builds, heads, sizes (queries and keys by powers of two), in the
 * process and in <cache>/kernels/<hash>.cost. SKEIN_ATTENTION_MEASURE=0: the backend's, unmeasured.
 * (tests) SKEIN_TEST_ATTENTION_COST="<backend us> <flashAttention us> <flashDecoding us> [<tiles a part> <1: tiles of 32>]": every measurement's answer */
namespace {
struct ACost { double t[3] = { 0, 0, 0 }; int tpp = 0, ft = 0; std::string note; bool none = false; double r = -1; };   /* (r, compiler 4: the backend's two times apart, leaves_default()) */   /* (none, compiler round 14: no implementation of the library had a kernel here, nothing was timed: an answer too, remembered as one) */   /* (tpp: flashDecoding's tiles a part of the fastest measured; 0: none. ft: flashAttention's tiles, 1: the library's 32 measured faster than the dividing tile) */
std::mutex g_acost_mu;
std::map<std::string, ACost> g_acost;
int acost_best(const ACost &c)
{
	int best = 0;
	for (int w = 1; w < 3; w++) if (leaves_default(c.t[0], c.t[w], c.r) && (!best || c.t[w] < c.t[best])) best = w;
	return best;
}
ACost attention_measure(BackendRec *be, const Policy &pol, const sk_expr *x, const int64_t *qd, const int64_t *kd, const int64_t *vd, const std::string &device, std::string &fail_at)
{
	ACost c;
	sk_context *ctx = x->ctx;
	std::vector<sk_expr *> ins;
	const int64_t *dd[3] = { qd, kd, vd };
	const char *nm[3] = { "aq", "ak", "av" };
	for (int j = 0; j < 3; j++) {
		Type t;
		t.dtype = x->in[j]->t.dtype; t.ndim = 4;
		for (int a = 0; a < 4; a++) t.dims[a] = dd[j][a];
		sk_expr *in = expr_new(ctx, SKOP_INPUT, t, nullptr, 0, nullptr, 0, 0);
		in->name = strdup(nm[j]);
		ins.push_back(in);
	}
	sk_expr *y = rebuild(ctx, x, ins), *root = nullptr;
	if (y) {   /* (one element of the result: no copy of it is timed) */
		std::vector<int64_t> one;
		for (int a = 0; a < y->t.ndim; a++) { one.push_back(0); one.push_back(1); one.push_back(1); one.push_back(0); }
		Operand ro;
		ro.e = y;
		root = build(ctx, SKOP_SLICE, &ro, 1, one.data(), (uint32_t)one.size(), 0, -1);
	}
	if (!root) fail_at = std::string("the attention's node: ") + (last_error()->message ? last_error()->message : "");
	tl_kcost_measuring++;
	/* (compiler round 10) flashDecoding in parts of 2, 4 and 8 tiles (where those are different numbers of parts): the fastest is its time */
	struct Cand { int w, tpp; };
	std::vector<Cand> cands{ { 0, 0 }, { 1, 0 } };
	if (attention_std_tiles_differ(qd[2], kd[2])) cands.push_back({ 1, 1 });   /* (compiler round 12: flashAttention with tiles of 32 and a shorter last one) */
	if (qd[2] == 1) for (int tpp : { 2, 4, 8 }) {
		bool dup = false;
		for (const Cand &o : cands) if (o.w == 2 && attention_std_chunks(kd[2], o.tpp) == attention_std_chunks(kd[2], tpp)) dup = true;
		if (!dup) cands.push_back({ 2, tpp });
	}
	std::unique_ptr<Bound> b[6];
	Bound *eb[6] = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
	int which[6], n = 0;
	bool unformed = false;
	for (int ci = 0; root && ci < (int)cands.size(); ci++) {
		const int w = cands[(size_t)ci].w;
		if (!w) b[0].reset(bound_build({ root }, {}));
		else if (b[0]) {
			std::map<const sk_expr *, int> impl{ { y, w | (cands[(size_t)ci].tpp << 8) } };
			std::set<const sk_expr *> nodes{ y };
			tl_attention_impl = &impl;
			b[ci].reset(bound_expand(ctx, b[0].get(), nodes));
			tl_attention_impl = nullptr;
		}
		/* (as a plan has them: fusion on. While measuring, fusion's own cost model is off: every claimed group a kernel) */
		Bound *e = b[ci] ? for_backend(ctx, b[ci].get(), be, false, pol, nullptr, true) : nullptr;
		clear_error();
		/* (the library's: its loop a generated kernel be runs, one the code asked for, not that kernel's decomposition) */
		bool loop_kernel = false;
		if (e) for (const sk_step &q : e->prog->steps) if (q.kind == SK_STEP_OP && q.op == SKOP_EXTERNAL && q.name && !strcmp(q.name, kgen::KERNEL_NAME)) { const char *lb = kernel_label(q); if (lb && !strstr(lb, "fused from")) loop_kernel = true; }
		if (e && w) for (const std::string &dw : e->kernels_declined) if (dw.find("fused from") == std::string::npos) {
			const std::string ln = std::string(w == 2 ? "flashDecoding" : cands[(size_t)ci].tpp ? "flashAttention in tiles of 32" : "flashAttention") + ": " + dw + "\n";
			if (c.note.find(ln) == std::string::npos && c.note.size() < 2000) c.note += ln;
		}
		if (w && !e) unformed = true;   /* (not lowered at all: an error, perhaps of the moment; not an answer to remember) */
		if (!e || (w && !loop_kernel)) { if (!w) { fail_at = "the attention as the backend runs it"; break; } continue; }
		eb[n] = e; which[n++] = ci;
	}
	/* (compiler 4) the backend's program timed twice among the others, the medians, as kernel_measure(): r, what the measurement tells apart */
	double least[7] = { 0, 0, 0, 0, 0, 0, 0 };
	const int nt = n >= 2 ? n + 1 : n;
	Bound *et[7];
	for (int k = 0; k < n; k++) et[k] = eb[k];
	if (n >= 2) et[n] = eb[0];
	if (n >= 2 && which[0] == 0 && time_bounds(be, pol, device, et, nt, least, fail_at, true)) for (int k = 0; k < n; k++) {
		if (k == 0) { c.r = least[0] > least[n] ? least[0] - least[n] : least[n] - least[0]; least[0] = std::min(least[0], least[n]); }
		const Cand &cd = cands[(size_t)which[k]];
		if (cd.w && c.t[cd.w] > 0 && c.t[cd.w] <= least[k]) continue;
		c.t[cd.w] = least[k];
		if (cd.w == 2) c.tpp = cd.tpp; else if (cd.w == 1) c.ft = cd.tpp;
	}
	else if (n == 1 && fail_at.empty()) { fail_at = "no implementation of the standard library runs as a generated kernel here"; c.none = !unformed; }
	tl_kcost_measuring--;
	for (auto &u : b) u.reset();
	if (root) release(root);
	if (y) release(y);
	for (sk_expr *o : ins) release(o);
	clear_error();
	return c;
}
} // namespace

std::atomic<uint64_t> g_timed{0};   /* the measurements made (kernel_measure(), attention_measure() whose time was kept) */
/* a measurement's answer kept: in <cache>/kernels/<hash>.cost (written whole, then renamed) and, for attention, in the process (kernels: the caller) */
static void cost_file(const std::string &path, const std::string &text)
{
	const std::string dir = path.substr(0, path.rfind('/'));
	mkdir(std::string(host_cache_dir()).c_str(), 0777);
	mkdir(dir.c_str(), 0777);
	std::string tmp = path + ".tmp" + std::to_string(getpid());
	if (FILE *f = fopen(tmp.c_str(), "wb")) {
		bool ok = fputs(text.c_str(), f) >= 0;
		ok = fclose(f) == 0 && ok;
		if (!ok || rename(tmp.c_str(), path.c_str()) != 0) unlink(tmp.c_str());
	}
}
static void kcost_keep(const std::string &key, const std::string &path, const KCost &c, bool disk)
{
	(void)key;
	if (c.k > 0) g_timed++;
	if (c.k > 0 && disk && !thin_lead(c.k, c.d, c.r)) { char b[100]; snprintf(b, sizeof b, "%.3f %.3f %.3f\n", c.k, c.d, c.r); cost_file(path, b); }   /* (a thin lead: measured again by the next process) */
}
static void acost_keep(const std::string &key, const std::string &path, const ACost &c, bool disk, bool memory = true)
{
	if (c.t[0] > 0) g_timed++;
	const int w = acost_best(c);
	if ((c.t[0] > 0 || c.none) && disk && !(w && thin_lead(c.t[0], c.t[w], c.r))) {
		char b[200];
		char rb[40] = "";
		if (c.r >= 0) snprintf(rb, sizeof rb, " r %.3f", c.r);   /* (compiler 4: the backend's two times apart) */
		snprintf(b, sizeof b, "%.3f %.3f %.3f %d %d%s%s\n", c.t[0], c.t[1], c.t[2], c.tpp, c.ft, c.none ? " none" : "", rb);
		cost_file(path, b + c.note);
	}
	if (!memory) return;
	std::lock_guard<std::mutex> lk(g_acost_mu);
	if (g_acost.size() >= 4096) g_acost.clear();
	g_acost[key] = c;
}

/* (compiler 4, item ii) the measurements refused under load, to be timed when no run is live (retime_one(), on the compile thread): each with a copy
 * of what it reads of its program, its node held. Once per key: a formation that finds its key here keeps the default as the first did */
struct Pending {
	bool attention = false;
	BackendRec *be = nullptr;
	sk_expr *x = nullptr;
	KIn kin;
	int64_t d[3][4] = {};
	Policy pol;
	std::string device, key, path, what;
	bool disk = true;
};
/* (never destroyed, as the compile queue: the compile thread reads them until the process ends; destroyed at exit, a 35B serving run crashed
 * at its end, the thread waking on the freed list) */
struct PendState { std::mutex mu; std::deque<Pending> q; std::set<std::string> keys; std::mutex timing; };
PendState &pends() { static PendState *s = new PendState(); return *s; }
std::atomic<bool> g_exiting{false};
/* (at exit: no measurement begins, and one under way ends first: the plugins' and CUDA's state is torn down after). Also from sk_shutdown(), before
 * the backends shut down: PHP's module shutdown runs before the process's exit handlers, and a measurement still running on the compile thread ran
 * a plan of a backend already shut down (estimate_own_tensors.phpt: GGML_ASSERT(device >= 0) in ggml_cuda_set_device at the process's end), or read
 * a function's static already destroyed by an exit handler registered after this one (pending_measure_exit.phpt: skein_gen_device()'s map) */
void timing_stop() { g_exiting = true; std::lock_guard<std::mutex> l(pends().timing); }
static void retime_at_exit() { timing_stop(); }
static void pend(Pending &&e)
{
	{
		std::lock_guard<std::mutex> l(pends().mu);
		if (!pends().keys.insert(e.key).second) return;
		static std::once_flag once;
		std::call_once(once, [] { atexit(retime_at_exit); });
		if (getenv("SKEIN_TIMING") || getenv("SKEIN_FUSE_DEBUG")) fprintf(stderr, "%s on %s not timed while other runs run: the default kept, to be timed when none is\n", e.what.c_str(), e.device.c_str());
		e.x = retain(const_cast<sk_expr *>(e.x));
		/* (and its context: the measurement builds graphs in it. Released by its owner first (PHP's module shutdown releases the context, then
		 * sk_shutdown() stops the timing), a measurement under way retained a freed context: heap-use-after-free under ASan, "corrupted
		 * double-linked list" without; released by retime_one() once measured, inside the timing lock, so before the backends are shut down.
		 * One never measured (the process ending) keeps it, reachable from the queue, as it keeps its node) */
		if (e.x->ctx) sk_context_retain(e.x->ctx);
		pends().q.push_back(std::move(e));
	}
	compile_thread_wake();
}
/* (compiler 4) on the compile thread, a measurement that finds runs live waits for a quiet moment first, bounded by the compile's own time so far
 * (at least 20 ms, a measurement's order; at most 2 s): a compile waits at most as long again as it has taken, and a measurement still refused
 * keeps the default (pend_kernel()). On the caller's thread no wait: the live runs may be its own fibers', which end only when it goes on */
static bool quiet_wait()
{
	if (runs_live.load() == 0) return true;
	if (!tl_compile_thread) return false;
	using namespace std::chrono;
	const auto now = steady_clock::now(), until = now + std::min<steady_clock::duration>(seconds(2), std::max<steady_clock::duration>(milliseconds(20), now - tl_compile_t0));
	while (runs_live.load() != 0) {
		if (steady_clock::now() >= until || g_exiting) return false;
		std::this_thread::sleep_for(microseconds(500));
	}
	return true;
}
/* (compiler 4) a measurement refused under load: the default (kernel kept, the backend's attention) is this process's answer for the key from now
 * on, as a measured one is (the first answer per key per process wins); the late timing goes to the disk cache only, for the next process. It was
 * kept in memory too, and a compile after it took another plan than the ones before it: plan_same_twice.phpt's fingerprint changed at its third
 * compile under the gate's load */
static void pend_kernel(BackendRec *be, const KIn &kin, const sk_expr *x, const Policy &pol, const std::string &device, const std::string &key, const std::string &path, bool disk, const std::string &what)
{
	{
		std::lock_guard<std::mutex> lk(g_kcost_mu);
		g_kcost[key] = KCost();   /* (k 0: kept) */
	}
	Pending e;
	e.be = be; e.x = const_cast<sk_expr *>(x); e.kin = kin; e.pol = pol; e.device = device; e.key = key; e.path = path; e.disk = disk; e.what = "fusion: kernel " + what;
	pend(std::move(e));
}
static void pend_attention(BackendRec *be, const Policy &pol, const sk_expr *x, const int64_t (&d)[3][4], const std::string &device, const std::string &key, const std::string &path, bool disk)
{
	{
		std::lock_guard<std::mutex> lk(g_acost_mu);
		if (g_acost.size() >= 4096) g_acost.clear();
		g_acost[key] = ACost();   /* (no times: the backend's) */
	}
	Pending e;
	e.attention = true; e.be = be; e.x = const_cast<sk_expr *>(x); memcpy(e.d, d, sizeof e.d); e.pol = pol; e.device = device; e.key = key; e.path = path; e.disk = disk; e.what = "attention";
	pend(std::move(e));
}

int attention_choice(BackendRec *be, const sk_program *p, uint32_t i, const sk_expr *x, char *why, size_t whylen, std::vector<std::string> *declined)
{
	const sk_step &s = p->steps[i];
	if (tl_kcost_measuring || !x || s.kind != SK_STEP_OP || s.op != SKOP_ATTENTION || s.noperands != 3 || !attention_std_fits(x)) return 0;
	if (const char *e = getenv("SKEIN_ATTENTION_MEASURE"); e && *e && atoi(e) <= 0) return 0;
	int64_t d[3][4];
	for (int j = 0; j < 3; j++) {
		const sk_step &os = p->steps[s.operands[j]];
		if (os.ndim != 4 || !os.dims) return 0;
		for (int a = 0; a < 4; a++) if ((d[j][a] = os.dims[a]) <= 0) return 0;   /* (sizes known only when it runs: nothing to measure at) */
	}
	std::string device = p->device ? p->device : "";
	if (device.empty()) {
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		const int i0 = be->b.devices && backend_devices(be, &ds, &n) == SK_OK ? device_index(be, ds, n, "") : -1;   /* (the first available) */
		if (i0 < 0 || !ds[i0].name) { clear_error(); return 0; }
		device = ds[i0].name;
	}
	if (!backend_runs_kernels(be, device.c_str())) return 0;
	static const char *const names[3] = { "the attention as the backend runs it", "flashAttention", "flashDecoding" };
	auto say = [&](const ACost &c, int w) {
		if (why && whylen) snprintf(why, whylen, "the standard library's %s measured faster than the attention as the backend runs it on %s at %" PRId64 " queries over %" PRId64 " keys: %.1f us against %.1f us", names[w], device.c_str(), d[0][2], d[1][2], c.t[w], c.t[0]);
		return w | ((w == 2 ? c.tpp : c.ft) << 8);
	};
	if (const char *e = getenv("SKEIN_TEST_ATTENTION_COST"); e && *e) {
		ACost t;
		if (sscanf(e, "%lf %lf %lf %d %d %lf", &t.t[0], &t.t[1], &t.t[2], &t.tpp, &t.ft, &t.r) < 3) return 0;   /* (then flashDecoding's tiles a part and flashAttention's tiles, as measured; compiler 4: the backend's two times apart, r) */
		if (d[0][2] != 1) t.t[2] = 0;
		int w = acost_best(t);
		return w ? say(t, w) : 0;
	}
	auto bucket = [](int64_t v) { int64_t b = 1; while (b < v) b <<= 1; return b; };
	char shape[200];
	const sk_attr *ca = kstep_attr(s, "causal");
	snprintf(shape, sizeof shape, "attention %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %d %d %d %d", d[0][1], d[1][1], bucket(d[0][2]), bucket(d[1][2]), d[0][3], d[2][3], (int)s.dtype, ca && (ca->kind == SK_ATTR_BOOL ? (int)ca->u.b : (int)(ca->u.i != 0)) ? 1 : 0, (int)p->steps[s.operands[1]].dtype, (int)p->steps[s.operands[2]].dtype);   /* (the keys' and values' types: compiler round 12) */
	std::string key = be->name + "\n" + device + "\n" + skein_build() + "\n" + plugin_build(be) + "\n" + shape;
	ACost c;
	bool known = false;
	{
		std::lock_guard<std::mutex> lk(g_acost_mu);
		auto it = g_acost.find(key);
		if (it != g_acost.end()) { c = it->second; known = true; }
	}
	char kh[40];
	snprintf(kh, sizeof kh, "%016" PRIx64, fnv64(key));
	std::string dir = std::string(host_cache_dir()) + "/kernels", path = dir + "/" + kh + ".cost";
	const bool disk = !getenv("SKEIN_KERNEL_NOCACHE");
	if (!known && disk) {
		if (FILE *f = fopen(path.c_str(), "rb")) {
			/* (compiler round 14) "none" after the numbers: no implementation of the library had a kernel at these sizes, so nothing was timed. It
			 * was not written, and every process formed the candidates again to learn it (2.4 s for heads of 320) */
			char ln[1200];   /* (the rest of the first line, then the note's lines) */
			const int got = fscanf(f, "%lf %lf %lf %d %d", &c.t[0], &c.t[1], &c.t[2], &c.tpp, &c.ft);
			const bool rest = got >= 3 && fgets(ln, sizeof ln, f);
			if (rest) { const char *rr = strstr(ln, " r "); if (rr) c.r = atof(rr + 3); }
			const bool none = rest && c.t[0] == 0 && !strncmp(ln, " none", 5);
			if (got >= 3 && (c.t[0] > 0 || none) && c.tpp >= 0 && c.tpp <= 64 && (c.ft == 0 || c.ft == 1)) { known = true; c.none = none; } else c = ACost();
			if (known && rest) while (fgets(ln, sizeof ln, f)) if (strchr(ln, '\n')) c.note += ln;
			fclose(f);
		}
	}
	if (!known && tl_cost_known_only) { tl_cost_assumed = true; return 0; }
	if (!known) {
		auto t0 = std::chrono::steady_clock::now();
		std::string fail_at;
		/* (item ii: as kernel_cost_declines(): under load not tried, the backend's kept, and the measurement marked to be timed when no run is live) */
		if (!quiet_wait()) { pend_attention(be, policy_of_prog(p), x, d, device, key, path, disk); return 0; }
		const uint64_t starts0 = run_starts.load();
		tl_measuring = true;
		c = attention_measure(be, policy_of_prog(p), x, d[0], d[1], d[2], device, fail_at);
		tl_measuring = false;
		if (runs_live.load() != 0 || run_starts.load() != starts0) { pend_attention(be, policy_of_prog(p), x, d, device, key, path, disk); return 0; }
		if (getenv("SKEIN_TIMING") || getenv("SKEIN_FUSE_DEBUG"))
			fprintf(stderr, "attention: %" PRId64 " heads over %" PRId64 ", %" PRId64 " queries over %" PRId64 " keys on %s measured in %.1f ms: the backend's %.1f us, flashAttention %.1f us, flashDecoding %.1f us%s\n",
				d[0][1], d[1][1], d[0][2], d[1][2], device.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), c.t[0], c.t[1], c.t[2],
				c.t[0] <= 0 ? (" (not measured, the backend's kept: " + fail_at + ")").c_str() : (std::string(": ") + names[acost_best(c)]).c_str());
		if (getenv("SKEIN_TIMING") || getenv("SKEIN_FUSE_DEBUG")) for (size_t a = 0, e; (e = c.note.find('\n', a)) != std::string::npos; a = e + 1) fprintf(stderr, "attention: measured without its kernel: %s\n", c.note.substr(a, e - a).c_str());
		acost_keep(key, path, c, disk);
	}
	if (declined) for (size_t a = 0, e; (e = c.note.find('\n', a)) != std::string::npos; a = e + 1) {
		const std::string ln = c.note.substr(a, e - a);   /* (the kernel is the measurement's: of the first sizes seen of the shape class) */
		const size_t colon = ln.find(": ");
		declined->push_back("attention on " + be->name + ": the standard library's " + ln.substr(0, colon) + " had no kernel of its own when this attention's implementations were measured: " + ln.substr(colon == std::string::npos ? 0 : colon + 2));
	}
	int w = acost_best(c);
	return w ? say(c, w) : 0;
}

/* whether the generated kernel of step i (a fusion group be claims; x its node) is slower than its operations on the program's device: then
 * why says so with both times and the kernel is not formed (the step is decomposed, as one the backend does not claim) */
bool kernel_cost_declines(BackendRec *be, const sk_program *p, uint32_t i, const sk_expr *x, char *why, size_t whylen, bool known_only)
{
	const sk_step &s = p->steps[i];
	if (tl_kcost_measuring || !x || s.op != SKOP_EXTERNAL || !s.name || strcmp(s.name, kgen::KERNEL_NAME)) return false;
	const char *lb = kernel_label(s);
	if (!lb || !strstr(lb, "fused from")) return false;   /* (a kernel the code asked for is run as written) */
	if (const char *e = getenv("SKEIN_FUSE_MEASURE"); e && *e && atoi(e) <= 0) return false;
	const sk_attr *src = kstep_attr(s, "source"), *re = kstep_attr(s, "row_elems");
	if (!src || src->kind != SK_ATTR_STRING || !re || re->kind != SK_ATTR_INTS || !re->u.ints.count || re->u.ints.data[0] <= 0) return false;
	/* the rows: of the first result's step */
	int64_t rows = -1;
	for (uint32_t j = i + 1; j < p->nsteps; j++) {
		const sk_step &rs = p->steps[j];
		if (rs.kind != SK_STEP_OP || rs.op != SKOP_RESULT || rs.operands[0] != (int32_t)i || rs.niv < 1 || rs.iv[0] != 0) continue;
		int64_t n = 1;
		for (int a = 0; a < rs.ndim; a++) n = rs.dims[a] < 0 || n < 0 ? -1 : n * rs.dims[a];
		if (n >= 0) rows = n / re->u.ints.data[0];
		break;
	}
	if (rows < 1) return false;   /* (sizes known only when it runs: nothing to measure at) */
	int64_t bucket = 1;
	while (bucket < rows) bucket <<= 1;
	std::string device = p->device ? p->device : "";
	if (device.empty()) {
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		const int i0 = be->b.devices && backend_devices(be, &ds, &n) == SK_OK ? device_index(be, ds, n, "") : -1;   /* (the first available) */
		if (i0 < 0 || !ds[i0].name) { clear_error(); return false; }
		device = ds[i0].name;
	}
	std::string key = be->name + "\n" + device + "\n" + skein_build() + "\n" + plugin_build(be) + "\n" + std::to_string(bucket) + "\n" + src->u.s;
	/* (tests) SKEIN_TEST_KERNEL_COST="<kernel us> <operations us>[ <text>]": every measurement's answer (text: of the kernels whose label has
	 * it; the others are formed), neither made nor kept */
	if (const char *e = getenv("SKEIN_TEST_KERNEL_COST"); e && *e) {
		KCost t;
		int used = 0;
		if (sscanf(e, "%lf %lf %n", &t.k, &t.d, &used) < 2 || t.k <= 0 || kcost_faster(t)) return false;
		if (used > 0 && e[used] && !strstr(lb, e + used)) return false;
		if (why && whylen) snprintf(why, whylen, "measured slower than its operations on %s at %" PRId64 " rows: %.1f us against %.1f us", device.c_str(), rows, t.k, t.d);
		return true;
	}
	KCost c;
	bool known = false;
	{
		std::lock_guard<std::mutex> lk(g_kcost_mu);
		auto it = g_kcost.find(key);
		if (it != g_kcost.end()) { c = it->second; known = true; }
	}
	char kh[40];
	snprintf(kh, sizeof kh, "%016" PRIx64, fnv64(key));
	std::string dir = std::string(host_cache_dir()) + "/kernels", path = dir + "/" + kh + ".cost";
	const bool disk = !getenv("SKEIN_KERNEL_NOCACHE");
	if (!known && disk) {
		if (FILE *f = fopen(path.c_str(), "rb")) {
			if (fscanf(f, "%lf %lf %lf", &c.k, &c.d, &c.r) == 3 && c.k > 0 && c.d > 0 && c.r >= 0) known = true; else c = KCost();
			fclose(f);
		}
	}
	if (!known && known_only) return false;   /* (asked before the backend's claim, which compiles the kernel: a kernel known to be slower is not compiled) */
	if (!known && tl_cost_known_only) { tl_cost_assumed = true; return false; }
	if (!known) {
		auto t0 = std::chrono::steady_clock::now();
		std::string fail_at;
		/* (compiler 4, item ii) timed only while nothing else runs: a compile on the compile thread times kernels beside the serving runs (decode on the
		 * same device), and a time taken under load chose a lowering by the load (placement's learned costs, 295d6136). Under load not even tried
		 * (on the 35B every new shape formed its kernels again under load and timed each: 3,827 measuring compiles in one round of 16 streams, each
		 * holding the device, TTFT 47 s against 9 s): the kernel kept (formed) and the measurement marked to be timed (Pending: once per key),
		 * which retime_one() does when no run is live */
		KIn kin;
		if (!kin_of(p, i, x, kin, fail_at)) c = KCost();
		else if (!quiet_wait()) {
			pend_kernel(be, kin, x, policy_of_prog(p), device, key, path, disk, kgen::kernel_id(s) + " at " + std::to_string(rows) + " rows");
			return false;
		} else {
			const uint64_t starts0 = run_starts.load();
			tl_measuring = true;
			c = kernel_measure(be, kin, x, policy_of_prog(p), device, fail_at);
			tl_measuring = false;
			if (runs_live.load() != 0 || run_starts.load() != starts0) {   /* (a run began meanwhile: the time is not used) */
				pend_kernel(be, kin, x, policy_of_prog(p), device, key, path, disk, kgen::kernel_id(s) + " at " + std::to_string(rows) + " rows");
				return false;
			}
		}
		if (getenv("SKEIN_TIMING") || getenv("SKEIN_FUSE_DEBUG"))
			fprintf(stderr, "fusion: kernel %s at %" PRId64 " rows on %s measured in %.1f ms: %.1f us (twice, %.1f us apart), its operations %.1f us%s\n", kgen::kernel_id(s).c_str(), rows, device.c_str(),
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), c.k, c.r, c.d, c.k <= 0 ? (" (not measured, kept: " + fail_at + ")").c_str() : kcost_faster(c) ? "" : ": not formed");
		kcost_keep(key, path, c, disk);
	}
	{
		std::lock_guard<std::mutex> lk(g_kcost_mu);
		g_kcost[key] = c;
	}
	if (c.k <= 0 || kcost_faster(c)) return false;
	if (why && whylen) snprintf(why, whylen, "measured slower than its operations on %s at %" PRId64 " rows: %.1f us against %.1f us", device.c_str(), rows, c.k, c.d);
	return true;
}

/* (compiler 4, item ii) one measurement refused under load timed now, if no run is live (the compile thread, idle): kept on disk only, for the next
 * processes (this one keeps the default it answered with: the first answer per key per process wins, pend_kernel()). One whose time a run disturbed
 * waits for the next quiet moment. True while any wait */
bool retime_one()
{
	Pending e;
	std::lock_guard<std::mutex> tl(pends().timing);
	if (g_exiting) return false;
	{
		std::lock_guard<std::mutex> l(pends().mu);
		if (pends().q.empty()) return false;
		if (runs_live.load() != 0) return true;
		e = std::move(pends().q.front());
		pends().q.pop_front();
	}
	const uint64_t starts0 = run_starts.load();
	std::string fail_at;
	auto t0 = std::chrono::steady_clock::now();
	KCost kc;
	ACost ac;
	tl_measuring = true;
	if (e.attention) ac = attention_measure(e.be, e.pol, e.x, e.d[0], e.d[1], e.d[2], e.device, fail_at);
	else kc = kernel_measure(e.be, e.kin, e.x, e.pol, e.device, fail_at);
	tl_measuring = false;
	clear_error();
	if (runs_live.load() != 0 || run_starts.load() != starts0) {
		std::lock_guard<std::mutex> l(pends().mu);
		pends().q.push_back(std::move(e));
		return true;
	}
	if (getenv("SKEIN_TIMING") || getenv("SKEIN_FUSE_DEBUG"))
		fprintf(stderr, "%s on %s timed when no run was live, in %.1f ms: %s\n", e.what.c_str(), e.device.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
			e.attention ? (std::to_string(ac.t[0]) + " us the backend's, " + std::to_string(ac.t[1]) + " flashAttention, " + std::to_string(ac.t[2]) + " flashDecoding").c_str()
			            : (std::to_string(kc.k) + " us, its operations " + std::to_string(kc.d) + (kc.k > 0 && !kcost_faster(kc) ? ": not formed from now on" : "")).c_str());
	if (e.attention) acost_keep(e.key, e.path, ac, e.disk, false);   /* (the disk only: this process keeps the default it answered with, pend_kernel()) */
	else kcost_keep(e.key, e.path, kc, e.disk);
	sk_context *ctx = e.x->ctx;
	release(e.x);
	if (ctx) sk_context_release(ctx);
	std::lock_guard<std::mutex> l(pends().mu);
	pends().keys.erase(e.key);
	return !pends().q.empty();
}
bool retime_waiting() { std::lock_guard<std::mutex> l(pends().mu); return !g_exiting && !pends().q.empty(); }
/* (waiting: the keys pended and not yet kept, so the one being timed now too: it was left out when this counted the queue, which retime_one() has taken it from
 * by then, and a caller that waits for 0 read it before the measurement was counted: fusion_timed_once saw 5 measured, 0 waiting on a loaded machine) */
void timing_counts(uint64_t *timed, uint64_t *waiting) { std::lock_guard<std::mutex> l(pends().mu); *timed = g_timed.load(); *waiting = pends().keys.size(); }

std::set<const sk_expr *> q8_1_readbacks(const Bound *b)
{
	std::set<const sk_expr *> nodes;
	for (uint32_t i = 0; i < b->prog->steps.size(); i++) {
		const sk_expr *x = i < b->prog->step_expr.size() ? b->prog->step_expr[i] : nullptr;
		if (x && x->op == SKOP_CAST && x->n == 1 && x->in[0]->op == SKOP_CAST && x->in[0]->t.dtype == SK_Q8_1) nodes.insert(x);
	}
	return nodes;
}

/* the steps of cur's program with the sizes and integer values of a run's shapes (sc's inputs) where they follow from them (sdims: SK_MAX_NDIM a
 * step; ssteps point into sdims and sivs), and hint: each step's expression -> those sizes (bld::tl_dim_hint, for decompositions that need a
 * size: gated_delta_rule's number of tokens) */
static void sized_steps(const Bound *cur, const ShapeCtx &sc, std::vector<int64_t> &sdims, std::vector<std::vector<int64_t>> &sivs, std::vector<sk_step> &ssteps,
                        std::map<const sk_expr *, std::vector<int64_t>> &hint, std::map<const sk_expr *, std::vector<int64_t>> *hmax)
{
	const sk_program *p = &cur->prog->p;
	std::vector<const DLManagedTensorVersioned *> prm;
	for (sk_expr *e : cur->params) prm.push_back(e->tensor);
	propagate(p, prm.empty() ? nullptr : prm.data(), cur->scalars.empty() ? nullptr : cur->scalars.data(),
		[&](const sk_step &s, int a) -> int64_t {
			const DLManagedTensorVersioned *t = (size_t)s.index < cur->names.size() ? sc.input(cur->names[(size_t)s.index]) : nullptr;
			return t && a < t->dl_tensor.ndim ? t->dl_tensor.shape[a] : -1;
		}, sdims, &sivs);
	std::vector<std::vector<int64_t>> dims2(sc.bounded ? sc.others.size() : 0);   /* (bounded: the sizes at the other counts) */
	for (size_t q = 0; q < dims2.size(); q++) {
		std::vector<std::vector<int64_t>> ivs2;
		const auto &in2 = sc.others[q];
		propagate(p, prm.empty() ? nullptr : prm.data(), cur->scalars.empty() ? nullptr : cur->scalars.data(),
			[&](const sk_step &s, int a) -> int64_t {
				const DLManagedTensorVersioned *t = (size_t)s.index < cur->names.size() ? in2(cur->names[(size_t)s.index]) : nullptr;
				return t && a < t->dl_tensor.ndim ? t->dl_tensor.shape[a] : -1;
			}, dims2[q], &ivs2);
	}
	ssteps.assign(p->steps, p->steps + p->nsteps);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		sk_step &s = ssteps[i];
		int64_t *d = &sdims[(size_t)i * SK_MAX_NDIM];
		for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) if (d[a] < 0) d[a] = s.dims[a];
		if (s.ndim > 0) s.dims = d;
		if (!sivs[i].empty()) { s.iv = sivs[i].data(); s.niv = (uint32_t)sivs[i].size(); }
		if (i >= cur->prog->step_expr.size() || !cur->prog->step_expr[i]) continue;
		std::vector<int64_t> h(d, d + (s.ndim > 0 ? s.ndim : 0));
		if (sc.bounded) for (int a = 0; a < (int)h.size(); a++) {
			if (dims2.empty()) h[a] = -1;
			for (const std::vector<int64_t> &d2 : dims2) if (d2.size() < (size_t)(i + 1) * SK_MAX_NDIM || d2[(size_t)i * SK_MAX_NDIM + a] != h[a]) h[a] = -1;
		}
		if (hmax && sc.bounded) {   /* (compiler 4) the largest size of each axis over the counts the plan serves (the bound among them; -1: not known) */
			std::vector<int64_t> m(d, d + (s.ndim > 0 ? s.ndim : 0));
			for (int a = 0; a < (int)m.size(); a++)
				for (const std::vector<int64_t> &d2 : dims2) { const int64_t v = d2.size() >= (size_t)(i + 1) * SK_MAX_NDIM ? d2[(size_t)i * SK_MAX_NDIM + a] : -1; m[a] = v < 0 || m[a] < 0 ? -1 : std::max(m[a], v); }
			(*hmax)[cur->prog->step_expr[i]] = m;
		}
		hint[cur->prog->step_expr[i]] = h;
	}
}

/* the bound backend `be` runs: the steps it does not claim replaced by their decompositions, again on the result until it claims every
 * named step left. require: the decomposition of a named operation is an error (require_kernels). Cached per backend. */
static std::mutex g_fuse_class_mu;
struct FuseClass { std::vector<std::vector<uint32_t>> groups; std::vector<std::string> declined; };   /* groups: per kernel kept, the steps it computes */
static std::map<std::string, FuseClass> g_fuse_class;   /* (compiler round 4) fusion's cache: program, backend, device, policy and shape class -> the steps of the kernels kept */

static Bound *for_backend(sk_context *ctx, Bound *b, BackendRec *be, bool require, const Policy &pol, const ShapeCtx *sc, bool fuse)
{
	/* the numerics resolved for this backend's device: activation quantisations removed (exact) or kept */
	Policy rp = pol;
	rp.num = numerics_for(pol.num, pol.prio, be, pol.device);
	bool strip = b->has_q8_1 && rp.num == SK_NUMERICS_EXACT;
	std::string rkey = be->name + '\0' + rp.key() + (strip ? "x" : "") + (sc ? sc->sig : std::string()) + '\0' + pol.device + (fuse ? "" : "\x01nofuse");   /* (and the device: compiler round 1) */
	const bool strict = tl_compiling && tl_compiling->fuse_strict;   /* (compiler 4) fusion's memory rule without its margin: its own bounds and classes */
	if (strict) rkey += "\x01strict";   /* (claims may depend on the policy: the precision of products, fused kernels; and with sc on the sizes) */
	auto it = b->resolved.find(rkey);
	if (it != b->resolved.end()) { rp.apply(it->second->prog->p); return it->second; }
	Bound *cur = b;
	if (strip) {
		std::unique_ptr<Bound> &slot = cur->expanded["\x01exact"];
		if (!slot && !(slot.reset(bound_expand(ctx, cur, q8_1_readbacks(cur))), slot)) return nullptr;
		cur = slot.get();
	}
	/* the steps be does not claim decomposed, again on the result until it claims every one left */
	std::vector<std::string> attn_declined;   /* (compiler round 13: what an attention's measurement timed without its kernel) */
	auto settle = [&](Bound *cur) -> Bound * {
	for (int round = 0; round < 16 && cur->has_named; round++) {
		std::set<const sk_expr *> nodes;
		std::vector<std::string> why_all;
		std::map<const sk_expr *, int> attn;   /* (attentions that run as an implementation of the standard library: attention_choice) */
		rp.apply(cur->prog->p);
		const sk_program *p = &cur->prog->p;
		/* sc: the claims see the program specialised to the run's shapes, and the decompositions those sizes */
		sk_program sp;
		std::vector<sk_step> ssteps;
		std::vector<int64_t> sdims;
		std::vector<std::vector<int64_t>> sivs;
		std::map<const sk_expr *, std::vector<int64_t>> hint, hmax;
		if (sc) {
			sized_steps(cur, *sc, sdims, sivs, ssteps, hint, &hmax);
			sp = *p;
			sp.steps = ssteps.data();
			p = &sp;
		}
		/* (compiler round 4) a plan for a bound: the program at the other counts too, so that a step is claimed only where the backend runs it at
		 * every count sampled (a generated kernel made at the typical count and launched at 64 tokens of Qwen4-35B-A3B's read past its operand) */
		struct Alt { sk_program p; std::vector<sk_step> steps; std::vector<int64_t> dims; std::vector<std::vector<int64_t>> ivs; };
		std::vector<Alt> alts(sc && sc->bounded ? sc->others.size() : 0);
		for (size_t q = 0; q < alts.size(); q++) {
			ShapeCtx one;
			one.input = sc->others[q];
			std::map<const sk_expr *, std::vector<int64_t>> h2;
			sized_steps(cur, one, alts[q].dims, alts[q].ivs, alts[q].steps, h2);
			alts[q].p = cur->prog->p;
			alts[q].p.steps = alts[q].steps.data();
		}
		auto claimed_everywhere = [&](uint32_t i, char *why, size_t n) {
			for (Alt &a : alts) if (!backend_claims(be, &a.p, i, why, n)) return false;
			return true;
		};

		for (uint32_t i = 0; i < p->nsteps; i++) {
			const sk_step &s = p->steps[i];
			char why[200];

			if (!s.decomposable) continue;
			/* (compiler round 4) a fusion group is a kernel where the backend claims it and it is not measured slower than its operations there */
			/* (compiler round 4, item 3) an attention whose implementation in the standard library measures faster here than the attention as
			 * be runs it (its own kernel, or the decomposition where it has none for this attention): that one */
			if (s.op == SKOP_ATTENTION) {
				char aw[300];
				std::vector<std::string> ad;
				const int impl = attention_choice(be, p, i, cur->prog->step_expr[i], aw, sizeof aw, &ad);
				for (const std::string &w : ad) if (std::find(attn_declined.begin(), attn_declined.end(), w) == attn_declined.end()) attn_declined.push_back(w);
				if (impl) {
					attn[cur->prog->step_expr[i]] = impl;
					nodes.insert(cur->prog->step_expr[i]);
					why_all.push_back(std::string("attention on ") + be->name + ": " + aw);
					continue;
				}
			}
			if (!kernel_cost_declines(be, p, i, cur->prog->step_expr[i], why, sizeof why, true) && backend_claims(be, p, i, why, sizeof why) && claimed_everywhere(i, why, sizeof why) && !kernel_cost_declines(be, p, i, cur->prog->step_expr[i], why, sizeof why, false)) continue;
			if (s.op == SKOP_CALLBACK) {   /* (no decomposition, whatever its operands: the graph runs in parts around it; round 58: one of no operands was copied, not
				                         * refused, and the expansion repeated until memory ran out) */
				tl_ctl_unclaimed = true;
				fail(SK_E_UNSUPPORTED, "callback() has no decomposition: the backend does not claim it (libskein runs the graph in parts around it)");
				return nullptr;
			}
			if (require && SKOP_IS_NAMED(s.op)) {
				fail(SK_E_VALUE, "require_kernels: %s (step %u) would be decomposed on %s: %s", s.op_name, i, be->name.c_str(), why[0] ? why : "not claimed");
				return nullptr;
			}
			nodes.insert(cur->prog->step_expr[i]);
			if (SKOP_IS_NAMED(s.op)) why_all.push_back(std::string(s.op_name) + " on " + be->name + ": " + (why[0] ? why : "not claimed"));
			else if (s.op == SKOP_EXTERNAL && s.name && !strcmp(s.name, "skein.kernel")) why_all.push_back(std::string("generated kernel ") + kgen::kernel_id(s) + " (" + kernel_label(s) + ") on " + be->name + ": " + (why[0] ? why : "not claimed"));   /* (its id: what SKEIN_KERNEL_DECLINE takes) */
		}
		if (nodes.empty()) break;
		if (getenv("SKEIN_PLACE_DEBUG")) for (const std::string &w : why_all) fprintf(stderr, "decomposed (round %d, policy %s): %s\n", round, rp.key().c_str(), w.c_str());
		std::unique_ptr<Bound> &slot = cur->expanded[be->name + (sc ? sc->sig : std::string())];
		if (!slot) {
			bld::tl_dim_hint = sc && (!sc->bounded || !sc->others.empty()) ? &hint : nullptr;   /* (bounded: the sizes that do not follow the count) */
			bld::tl_dim_max = sc && sc->bounded && !sc->others.empty() ? &hmax : nullptr;   /* (and their largest) */
			tl_attention_impl = attn.empty() ? nullptr : &attn;
			slot.reset(bound_expand(ctx, cur, nodes));
			tl_attention_impl = nullptr;
			bld::tl_dim_hint = bld::tl_dim_max = nullptr;
			if (!slot) return nullptr;
			slot->decomposed = cur->decomposed;
			slot->decomposed.insert(slot->decomposed.end(), why_all.begin(), why_all.end());
			slot->fused = cur->fused; slot->typed = cur->typed;
		}
		cur = slot.get();
	}
	return cur;
	};
	if (!(cur = settle(cur))) return nullptr;
	/* (compiler round 4) the kernels the graph came with (a SkeinLang loop lowered with kernels) that be does not run: named in the plan, with
	 * why (stats "kernels_declined", explain()): one whose group needs more memory than the device gives a group ran as its operations
	 * without a word */
	/* (b a bound made from one that went through here, its constant parts folded: what that one had, and what is decomposed now) */
	std::vector<std::string> lowered_declined = b->kernels_declined;
	for (size_t k = b->kernels_declined.empty() ? 0 : std::min(b->decomposed.size(), cur->decomposed.size()); k < cur->decomposed.size(); k++)
		if (!cur->decomposed[k].compare(0, 17, "generated kernel ")) lowered_declined.push_back(cur->decomposed[k]);
	for (const std::string &w : attn_declined) if (std::find(lowered_declined.begin(), lowered_declined.end(), w) == lowered_declined.end()) lowered_declined.push_back(w);
	if (!lowered_declined.empty() && cur->kernels_declined.empty()) cur->kernels_declined = lowered_declined;
	/* (compiler round 2) the element-wise and row-wise operations left fused into generated kernels, where be launches them (those it does not
	 * claim decomposed again: the operations they were) */
	/* (compiler 4) the conversions the backend computes its steps with, steps of the graph before fusion (bound_typed()): on every device the
	 * backend declares them for, fused there or not (the graph states what is computed; ggml-cpu's lowering reads the casts as it made them) */
	if (fuse && fusion_wanted() && !cur->fused && !cur->typed) {
		std::unique_ptr<Bound> &slot = cur->expanded["\x03typed" + be->name + '\0' + pol.device + (sc ? sc->sig : std::string())];   /* (by device: their declarations differ) */
		if (!slot) {
			std::vector<int64_t> sdims; std::vector<std::vector<int64_t>> sivs; std::vector<sk_step> ssteps;
			std::map<const sk_expr *, std::vector<int64_t>> hint;
			rp.apply(cur->prog->p);
			sk_program sp = cur->prog->p;
			if (sc) { sized_steps(cur, *sc, sdims, sivs, ssteps, hint); sp.steps = ssteps.data(); }
			if (slot.reset(bound_typed(ctx, cur, be, &sp)), slot) slot->typed = true;
		}
		if (slot) {
			Bound *t = settle(slot.get());
			if (!t) return nullptr;
			cur = t;
		}
	}
	if (fuse && fusion_wanted() && !cur->fused && backend_runs_kernels(be, pol.device.c_str())) {
		std::unique_ptr<Bound> &slot = cur->expanded[(strict ? "\x02fused\x01strict" : "\x02fused") + be->name + '\0' + pol.device + (sc ? sc->sig : std::string())];   /* (by device: their declarations differ) */
		std::map<const sk_expr *, std::vector<int64_t>> hint;   /* (at the run's sizes: kernels made for them) */
		std::vector<int64_t> sdims; std::vector<std::vector<int64_t>> sivs; std::vector<sk_step> ssteps;
		rp.apply(cur->prog->p);
		sk_program sp = cur->prog->p;   /* (the program as the backend is asked about it: at the run's sizes) */
		if (!slot && sc) { sized_steps(cur, *sc, sdims, sivs, ssteps, hint); sp.steps = ssteps.data(); }
		const bool made = !slot;
		auto tf = std::chrono::steady_clock::now();
		/* (compiler round 4) fusion's cache: the kernels a plan of this program kept (claimed, and not slower than their operations) are the
		 * groups tried for the next plan of the same shape class (every input's sizes by powers of two: the classes the cost model measures
		 * in). A batched decode meets a new composition of rows every few steps; each formed every group again (20 to 45 ms) to keep the same
		 * few, or none. Kept by the program's structure (Bound::key: a decomposition made again for other sizes is another Bound of the same
		 * steps), as the steps the kept kernels compute */
		std::string ckey;
		std::vector<std::vector<uint32_t>> kept;
		std::vector<std::string> declined;   /* (the groups that are not kernels, and why: the plan's "kernels_declined") */
		bool known = false;
		Bound *const unfused = cur;
		std::map<const void *, std::vector<const sk_expr *>> members;
		if (!slot) {
			ckey = be->name + '\0' + pol.device + '\0' + rp.key() + '\0' + cur->key + '\0' + (strict ? "strict" : "") + '\0';
#ifdef _WIN32
			char **env0 = _environ;
#else
			char **env0 = environ;
#endif
			for (char **e = env0; e && *e; e++) if (!strncmp(*e, "SKEIN_", 6)) { ckey += *e; ckey += '\0'; }   /* (the SKEIN_ switches: fusion and the backend's claims read them, as a plan's key has them) */
			ckey += '\0';
			if (sc) for (const std::string &nm : cur->names) {
				const DLManagedTensorVersioned *t = sc->input(nm);
				ckey += nm + ":";
				for (int a = 0; t && a < t->dl_tensor.ndim; a++) { int64_t bk = 1; while (bk < t->dl_tensor.shape[a]) bk <<= 1; ckey += std::to_string(bk) + ","; }
				ckey += ";";
			}
			{
				std::lock_guard<std::mutex> lk(g_fuse_class_mu);
				auto it = g_fuse_class.find(ckey);
				if (it != g_fuse_class.end()) { kept = it->second.groups; declined = it->second.declined; known = true; }
			}
			/* a known class: its kept groups formed as they were, or, if one of them no longer forms here (another peak), the plan fused from scratch, and
			 * the entry replaced: never part of the groups */
			if (known && !kept.empty()) {
				std::vector<std::vector<const sk_expr *>> replay;
				bool whole = true;
				for (const std::vector<uint32_t> &g : kept) {
					replay.emplace_back();
					for (uint32_t k : g) { if (k < cur->prog->step_expr.size() && cur->prog->step_expr[k]) replay.back().push_back(cur->prog->step_expr[k]); else whole = false; }
				}
				std::map<const void *, std::vector<const sk_expr *>> again;
				if (whole && (slot.reset(bound_fused(ctx, cur, sc && (!sc->bounded || !sc->others.empty()) ? &hint : nullptr, be, &sp, &replay, &again)), slot) && same_groups(replay, again)) slot->fused = true;
				else { slot.reset(); known = false; declined.clear(); kept.clear(); }
			}
			if (!known) { if ((slot.reset(bound_fused(ctx, cur, sc && (!sc->bounded || !sc->others.empty()) ? &hint : nullptr, be, &sp, nullptr, &members)), slot)) slot->fused = true; }
		}
		auto ts = std::chrono::steady_clock::now();
		if (slot) {
			Bound *f = settle(slot.get());
			if (!f) return nullptr;
			if (f->fusion_peak[0] < 0) { f->fusion_peak[0] = slot->fusion_peak[0]; f->fusion_peak[1] = slot->fusion_peak[1]; }   /* (its kernels declined: decomposed again) */
			if (made && !known) for (const std::string &w : f->decomposed) if (!w.compare(0, 17, "generated kernel ")) declined.push_back(w);
			if (fused_kernels_in(f)) cur = f;
		}
		if (made) {
			/* (a bound folded from one fused already forms the groups of its remaining operations again: a group declined both times is named once) */
			std::map<std::string, int> had;
			for (const std::string &w : lowered_declined) had[w.substr(0, 25)]++;   /* ("generated kernel <id>": the reason's figures may be another plan's of the class) */
			cur->kernels_declined = lowered_declined;
			for (const std::string &w : declined) if (had[w.substr(0, 25)]-- <= 0) cur->kernels_declined.push_back(w);
		}
		if (made && !known) {   /* the steps of the kernels that stayed */
			std::unordered_map<const sk_expr *, uint32_t> at;
			for (uint32_t k = 0; k < unfused->prog->step_expr.size(); k++) if (unfused->prog->step_expr[k]) at[unfused->prog->step_expr[k]] = k;
			if (cur != unfused) for (uint32_t k = 0; k < cur->prog->steps.size() && k < cur->prog->step_expr.size(); k++) {
				const sk_step &q = cur->prog->steps[k];
				const sk_expr *e = cur->prog->step_expr[k];
				if (q.kind != SK_STEP_OP || q.op != SKOP_EXTERNAL || !q.name || strcmp(q.name, kgen::KERNEL_NAME) || !e || !e->ext) continue;
				auto it = members.find(e->ext.get());
				if (it != members.end()) { kept.emplace_back(); for (const sk_expr *m : it->second) { auto a = at.find(m); if (a != at.end()) kept.back().push_back(a->second); } }
			}
			std::lock_guard<std::mutex> lk(g_fuse_class_mu);
			if (g_fuse_class.size() >= 4096) g_fuse_class.clear();
			g_fuse_class[ckey] = FuseClass{ kept, declined };
		}
		if (made && getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: fusion of %u steps for %s: groups formed in %.1f ms, claimed in %.1f ms (%d kernels)\n", (unsigned)b->prog->p.nsteps, be->name.c_str(),
			std::chrono::duration<double, std::milli>(ts - tf).count(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count(), slot ? fused_kernels_in(cur) : 0);
	}
	/* a claimed scan: its body as this backend runs it (its named operations decomposed where the backend does not claim them) */
	for (uint32_t i = 0; i < cur->prog->steps.size(); i++) {
		sk_step &s = cur->prog->steps[i];
		if (s.kind != SK_STEP_OP || (s.op != SKOP_SCAN && s.op != SKOP_WHILE_LOOP && s.op != SKOP_COND) || i >= cur->prog->step_expr.size()) continue;
		const sk_expr *x = cur->prog->step_expr[i];
		Bound *body = s.op == SKOP_SCAN ? scan_body(ctx, x) : ctl_body(x), *eb = body ? for_backend(ctx, body, be, require, pol, nullptr, fuse) : nullptr;
		if (!eb) return nullptr;
		if (s.op == SKOP_SCAN) scan_patch(eb, x); else ctl_patch(eb, x);
		s.body = &eb->prog->p;
	}
	rp.apply(cur->prog->p);
	b->resolved[rkey] = cur;
	return cur;
}

/* whether a backend compiles programs specialised to the shapes of each run (a program with symbolic dimensions, at least) */
static bool specialises(const BackendRec *be)
{
	return (be->b.flags & (SK_BACKEND_STATIC_SHAPES | SK_BACKEND_SPECIALIZE_SYMBOLIC)) != 0;
}

/* whether a program has a dimension that is not known before it runs */
static bool has_symbolic(const sk_program &p)   /* (an input of unknown type or rank too, round 58: a hole without declared type is the usual one) */
{
	for (uint32_t i = 0; i < p.nsteps; i++) {
		if (p.steps[i].kind == SK_STEP_INPUT && (p.steps[i].dtype < 0 || p.steps[i].ndim < 0)) return true;
		for (int a = 0; a < p.steps[i].ndim; a++) if (p.steps[i].dims[a] < 0) return true;
	}
	return false;
}

/* the plan of b's program specialised to the shapes of rp's inputs (and the scalars that shape values were computed from), or b's own plan when
 * nothing about the program changes with them */
/* the key of b's plan for inputs of these shapes (and the scalars sr marks as read for sizes): Bound::spec */
static std::string spec_signature(const Bound *b, const std::vector<const DLManagedTensorVersioned *> &ins, const std::vector<bool> &sr)
{
	std::string sig = "\x01shapes";
	for (const DLManagedTensorVersioned *t : ins) {
		char buf[32];
		snprintf(buf, sizeof buf, ";%d:", t->dl_tensor.ndim);
		sig += buf;
		for (int a = 0; a < t->dl_tensor.ndim; a++) { snprintf(buf, sizeof buf, "%" PRId64 ",", t->dl_tensor.shape[a]); sig += buf; }
	}
	for (size_t k = 0; k < sr.size(); k++) if (sr[k]) { char buf[48]; snprintf(buf, sizeof buf, ";s%zu=%" PRId64, k, b->scalars[k].i); sig += buf; }
	return sig;
}

static std::shared_ptr<Compiled> specialised(sk_graph *g, Bound *b, BackendRec *be, RunPrep &rp)
{
	const sk_program *p = &b->prog->p;
	std::vector<int64_t> dims;
	std::vector<std::vector<int64_t>> ivs;
	std::vector<bool> sread;
	Err perr;
	auto signature = [&](const std::vector<bool> &sr) { return spec_signature(b, rp.ins, sr); };

	if (b->spec_sread_known) {   /* the plan of a signature seen before: found without going through the program again (a run of a decode step) */
		auto it = b->spec.find(signature(b->spec_sread));
		if (it != b->spec.end()) return it->second;
	}
	propagate(p, rp.params.empty() ? nullptr : rp.params.data(), b->scalars.empty() ? nullptr : b->scalars.data(),
		[&](const sk_step &s, int a) -> int64_t { const DLManagedTensorVersioned *t = rp.ins[s.index]; return t && a < t->dl_tensor.ndim ? t->dl_tensor.shape[a] : -1; },
		dims, &ivs, &sread, &perr);
	if (perr.st != SK_OK) { fail(perr.st, "%s", perr.msg); return nullptr; }
	b->spec_sread = sread; b->spec_sread_known = true;
	std::string sig = signature(sread);
	bool changed = false;
	for (uint32_t i = 0; i < p->nsteps && !changed; i++) {
		const sk_step &s = p->steps[i];
		if (!ivs[i].empty()) changed = true;
		for (int a = 0; a < s.ndim && a < SK_MAX_NDIM && !changed; a++) if (s.dims[a] < 0 && dims[(size_t)i * SK_MAX_NDIM + a] >= 0) changed = true;
	}
	if (!changed) {
		if (!b->compiled) {   /* (lazy: nothing symbolic was left to resolve after all) */
			std::vector<std::string> opts = graph_options(g);
			std::string key = g->opt_key;
			if (be == &placer_rec) { opts.push_back("__backend=\"" + g->backend + "\""); key += g->backend; }
			if (!(b->compiled = plan_for(g->ctx, b, be, key, opts, nullptr, "", g))) return nullptr;
		}
		b->spec[sig] = b->compiled;
		return b->compiled;
	}
	auto it = b->spec.find(sig);
	if (it != b->spec.end()) return it->second;
	/* a program whose steps say the known dimensions and shape values; everything else is still the base's storage */
	auto sp = std::make_shared<Prog>();
	sp->base = b->prog;
	sp->p = *p;
	sp->steps.assign(p->steps, p->steps + p->nsteps);
	sp->dims = dims;
	sp->spec_ivs = ivs;
	sp->params = b->prog->params;
	sp->param_paths = b->prog->param_paths;
	sp->param_offsets = b->prog->param_offsets;
	sp->step_expr = b->prog->step_expr;   /* (archs round 8) the base's expressions: a stage on a target that does not claim a named operation decomposes
	                                       * from them (placement.cpp, decompose_stage); without them a placed run of gpt-oss failed there */
	for (uint32_t i = 0; i < p->nsteps; i++) {
		sk_step &s = sp->steps[i];
		if (s.ndim > 0) {
			int64_t *d = &sp->dims[(size_t)i * SK_MAX_NDIM];
			for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) if (d[a] < 0) d[a] = s.dims[a];
			s.dims = d;
		}
		if (!sp->spec_ivs[i].empty()) { s.iv = sp->spec_ivs[i].data(); s.niv = (uint32_t)sp->spec_ivs[i].size(); }
	}
	value_ranges(sp->steps.data(), (uint32_t)sp->steps.size(), b->scalars.empty() ? nullptr : b->scalars.data());   /* (the dimensions known now) */
	sp->p.steps = sp->steps.data();
	std::vector<std::string> opts = graph_options(g);
	std::string key = g->opt_key;
	if (be == &placer_rec) { opts.push_back("__backend=\"" + g->backend + "\""); key += g->backend; }
	std::shared_ptr<Compiled> c = plan_for(g->ctx, b, be, key, opts, sp, sig, g);
	if (c) b->spec[sig] = c;
	return c;
}

/* (archs round 10) b's program with the dimensions and shape values input_dim gives its inputs (a placed stage's decomposition, made from the
 * base's symbolic expressions: decompose_stage); nullptr when nothing symbolic is resolved or the shapes do not fit */
std::shared_ptr<Prog> prog_specialised(const Bound *b, const std::function<int64_t(const sk_step &, int)> &input_dim, const std::function<bool(const sk_step &, std::vector<int64_t> &)> &input_val)
{
	const sk_program *p = &b->prog->p;
	if (!has_symbolic(*p)) return nullptr;
	std::vector<int64_t> dims;
	std::vector<std::vector<int64_t>> ivs;
	Err perr;
	propagate(p, b->prog->params.empty() ? nullptr : b->prog->params.data(), b->scalars.empty() ? nullptr : b->scalars.data(), input_dim, dims, &ivs, nullptr, &perr, nullptr, &input_val);
	if (perr.st != SK_OK) return nullptr;
	auto sp = std::make_shared<Prog>();
	sp->base = b->prog;
	sp->p = *p;
	sp->steps.assign(p->steps, p->steps + p->nsteps);
	sp->dims = dims;
	sp->spec_ivs = ivs;
	sp->params = b->prog->params;
	sp->param_paths = b->prog->param_paths;
	sp->param_offsets = b->prog->param_offsets;
	sp->step_expr = b->prog->step_expr;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		sk_step &s = sp->steps[i];
		if (s.ndim > 0) {
			int64_t *d = &sp->dims[(size_t)i * SK_MAX_NDIM];
			for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) if (d[a] < 0) d[a] = s.dims[a];
			s.dims = d;
		}
		if (!sp->spec_ivs[i].empty()) { s.iv = sp->spec_ivs[i].data(); s.niv = (uint32_t)sp->spec_ivs[i].size(); }
	}
	value_ranges(sp->steps.data(), (uint32_t)sp->steps.size(), b->scalars.empty() ? nullptr : b->scalars.data());
	sp->p.steps = sp->steps.data();
	return sp;
}

/* ---- (compiler round 4) one plan per program up to a bound ----
 * A program whose one free symbolic dimension is a named dimension with a range (withDimensions: the token count N) is planned once, at the
 * bound, for a backend with SK_BACKEND_BOUNDED_SHAPES. Every size of the program is then a class: a function of N that propagate() finds at a
 * few counts of the range, fitted as c0 + c1 N + c2 N^2 with integer coefficients and checked at the other counts (8 in all: both ends, their
 * neighbours and four inside, of every residue a rounding could show). A size that is no such function (one computed from a run's scalar, a
 * rounding the fit does not hold at, unknown at the bound) and the program is not bounded: it is specialised per shape as before. The idea of
 * named dimension classes with ranges is PyTorch's (symbolic_shapes.py: ShapeEnv, ValueRanges) and JAX's (shape_poly.py: a dimension expression
 * as a polynomial of the dimension variables), taken without guards or a symbolic algebra: the sizes come from the one shape engine
 * (propagate), evaluated at points, which also gives each class's size, which a union-find of equal unknowns would not. */

/* the free named dimension of b's program: the one named dimension its inputs have an unknown axis of; "" (and why) when there is none, or more */
static std::string free_dim(const Prog &pg, const sk_dim_range **range, std::string *why)
{
	std::string name;
	*range = nullptr;
	for (uint32_t i = 0; i < pg.p.nsteps; i++) {
		const sk_step &s = pg.p.steps[i];
		if (s.kind != SK_STEP_INPUT) continue;
		if (s.dtype < 0 || s.ndim < 0) { if (why) *why = "an input of unknown type or rank"; return ""; }
		for (int a = 0; a < s.ndim; a++) {
			if (s.dims[a] >= 0) continue;
			const char *n = s.dim_names ? s.dim_names[a] : nullptr;
			if (!n) { if (why) *why = "an input's dimension without a name"; return ""; }
			if (name.empty()) name = n;
			else if (name != n) { if (why) *why = "two named dimensions free (" + name + ", " + n + ")"; return ""; }
		}
	}
	if (name.empty()) { if (why) *why = "no free dimension"; return ""; }
	for (const sk_dim_range &r : pg.ranges) if (name == r.name) *range = &r;
	if (!*range || (*range)->max < 2) {
		if (why) *why = "'" + name + "' has no bound (withDimensions)";
		return "";
	}
	return name;
}

/* exact integer c0 + c1 x + c2 x^2 through three points, false when there is none with integer coefficients */
static bool fit2(const int64_t *x, const int64_t *y, int64_t c[3])
{
	__int128 e1 = x[1] - x[0], e2 = x[2] - x[0], d1 = y[1] - y[0], d2 = y[2] - y[0], w = x[2] - x[1];
	__int128 num = d2 * e1 - d1 * e2, den = e1 * e2 * w;
	if (den == 0 || num % den) return false;
	__int128 c2 = num / den, r = d1 - c2 * ((__int128)x[1] * x[1] - (__int128)x[0] * x[0]);
	if (r % e1) return false;
	__int128 c1 = r / e1, c0 = y[0] - c1 * x[0] - c2 * (__int128)x[0] * x[0];
	if (c0 > INT64_MAX || c0 < INT64_MIN || c1 > INT64_MAX || c1 < INT64_MIN || c2 > INT64_MAX || c2 < INT64_MIN) return false;
	c[0] = (int64_t)c0; c[1] = (int64_t)c1; c[2] = (int64_t)c2;
	return true;
}
static int64_t at_n(const sk_dim_class &k, int64_t n) { return k.c0 + k.c1 * n + k.c2 * n * n; }

/* the program of b at its bound, with the classes of its sizes (Prog::dimcls, ivcls, classes); nullptr (and why) when b is not bounded */
std::shared_ptr<Prog> bounded_prog(const Bound *b, const std::vector<const DLManagedTensorVersioned *> &params, std::string &why)
{
	const Prog &pg = *b->prog;
	const sk_program *p = &pg.p;
	const sk_dim_range *rg = nullptr;
	std::string name = free_dim(pg, &rg, &why);
	if (name.empty()) return nullptr;
	const int64_t hi = rg->max, lo = std::max<int64_t>(2, rg->min);   /* (a count of 1 has a plan of its own: the dimension specialised) */
	if (lo > hi) { why = "'" + name + "' is never more than 1"; return nullptr; }
	std::vector<int64_t> xs;
	auto add = [&](int64_t v) { if (v >= lo && v <= hi && std::find(xs.begin(), xs.end(), v) == xs.end()) xs.push_back(v); };
	add(hi); add(lo); add(lo + (hi - lo) / 5 * 2 + 1); add(hi - 1); add(lo + 1); add(lo + (hi - lo) / 3); add(lo + (hi - lo) / 2 + 3); add(lo + (hi - lo) * 4 / 5 + 2);
	if (xs.size() < 3) { why = "'" + name + "' of fewer than 3 counts"; return nullptr; }
	const size_t S = xs.size(), M = SK_MAX_NDIM;
	std::vector<std::vector<int64_t>> dims(S);
	std::vector<std::vector<std::vector<int64_t>>> ivs(S);
	std::vector<std::vector<bool>> sread(S);
	for (size_t k = 0; k < S; k++) {
		Err e;
		propagate(p, params.empty() ? nullptr : params.data(), b->scalars.empty() ? nullptr : b->scalars.data(),
			[&](const sk_step &st, int a) -> int64_t { return a < st.ndim && st.dims[a] >= 0 ? st.dims[a] : xs[k]; }, dims[k], &ivs[k], &sread[k], &e);
		if (e.st != SK_OK) { why = std::string("at ") + name + " = " + std::to_string(xs[k]) + ": " + e.msg; return nullptr; }
		for (bool r : sread[k]) if (r) { why = "a size computed from a run's scalar"; return nullptr; }
	}
	auto sp = std::make_shared<Prog>();
	std::map<std::tuple<int64_t, int64_t, int64_t>, int32_t> cls;
	auto classify = [&](const std::vector<int64_t> &y) -> int32_t {   /* the class of the sizes y at xs; -1 fixed; -2 none */
		bool same = true;
		for (size_t k = 1; k < S; k++) if (y[k] != y[0]) same = false;
		if (same) return -1;
		int64_t c[3];
		if (!fit2(xs.data(), y.data(), c)) return -2;
		for (size_t k = 3; k < S; k++) if (c[0] + c[1] * xs[k] + c[2] * xs[k] * xs[k] != y[k]) return -2;
		auto key = std::make_tuple(c[0], c[1], c[2]);
		auto it = cls.find(key);
		if (it != cls.end()) return it->second;
		sk_dim_class dc{ c[0], c[1], c[2], INT64_MAX, INT64_MIN };
		for (size_t k = 0; k < S; k++) { dc.lo = std::min(dc.lo, y[k]); dc.hi = std::max(dc.hi, y[k]); }
		/* (the ends of the range: a size of a class is monotonic in N on it unless its vertex lies inside) */
		dc.lo = std::min({ dc.lo, at_n(dc, lo), at_n(dc, hi) }); dc.hi = std::max({ dc.hi, at_n(dc, lo), at_n(dc, hi) });
		if (dc.c2 != 0) { double v = -(double)dc.c1 / (2.0 * dc.c2); if (v > lo && v < hi) { int64_t n = (int64_t)v; dc.lo = std::min({ dc.lo, at_n(dc, n), at_n(dc, n + 1) }); dc.hi = std::max({ dc.hi, at_n(dc, n), at_n(dc, n + 1) }); } }
		int32_t id = (int32_t)sp->classes.size();
		sp->classes.push_back(dc);
		cls[key] = id;
		return id;
	};
	sp->dimcls.assign((size_t)p->nsteps * M, -1);
	sp->ivcls.assign(p->nsteps, {});
	std::vector<int64_t> y(S);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &st = p->steps[i];
		for (int a = 0; a < st.ndim && a < (int)M; a++) {
			if (st.dims[a] >= 0) continue;
			for (size_t k = 0; k < S; k++) { y[k] = dims[k][(size_t)i * M + a]; if (y[k] < 0) { why = std::string("the size of step ") + std::to_string(i) + " (" + (st.op_name ? st.op_name : "?") + ") is not known at " + name + " = " + std::to_string(xs[k]);
				return nullptr; } }
			int32_t c = classify(y);
			if (c == -2) { why = std::string("the size of step ") + std::to_string(i) + " (" + (st.op_name ? st.op_name : "?") + ") axis " + std::to_string(a) + " is no polynomial of " + name; return nullptr; }
			sp->dimcls[(size_t)i * M + a] = c;
		}
		const size_t n0 = ivs[0][i].size();
		for (size_t k = 1; k < S; k++) if (ivs[k][i].size() != n0) { why = std::string("the shape operands of step ") + std::to_string(i) + " change form with " + name; return nullptr; }
		if (!n0) continue;
		std::vector<int32_t> &ic = sp->ivcls[i];
		ic.assign(n0, -1);
		bool any = false;
		for (size_t q = 0; q < n0; q++) {
			for (size_t k = 0; k < S; k++) y[k] = ivs[k][i][q];
			int32_t c = classify(y);
			if (c == -2) { why = std::string("a shape operand of step ") + std::to_string(i) + " (" + (st.op_name ? st.op_name : "?") + ") is no polynomial of " + name; return nullptr; }
			ic[q] = c;
			if (c >= 0) any = true;
		}
		if (!any) ic.clear();
	}
	/* the program at the bound (xs[0]), as specialised() makes it, with the classes */
	sp->base = b->prog;
	sp->p = *p;
	sp->steps.assign(p->steps, p->steps + p->nsteps);
	sp->dims = dims[0];
	sp->spec_ivs = ivs[0];
	sp->params = pg.params;
	sp->param_paths = pg.param_paths;
	sp->param_offsets = pg.param_offsets;
	sp->step_expr = pg.step_expr;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		sk_step &st = sp->steps[i];
		bool anyc = false;
		if (st.ndim > 0) {
			int64_t *d = &sp->dims[(size_t)i * M];
			for (int a = 0; a < st.ndim && a < (int)M; a++) { if (d[a] < 0) d[a] = st.dims[a]; if (sp->dimcls[(size_t)i * M + a] >= 0) anyc = true; }
			st.dims = d;
		}
		st.dim_class = anyc ? &sp->dimcls[(size_t)i * M] : nullptr;
		if (!sp->spec_ivs[i].empty()) { st.iv = sp->spec_ivs[i].data(); st.niv = (uint32_t)sp->spec_ivs[i].size(); }
		st.iv_class = sp->ivcls[i].empty() ? nullptr : sp->ivcls[i].data();
	}
	value_ranges(sp->steps.data(), (uint32_t)sp->steps.size(), b->scalars.empty() ? nullptr : b->scalars.data());
	sp->p.steps = sp->steps.data();
	sp->p.ndim_classes = (uint32_t)sp->classes.size();
	sp->p.dim_classes = sp->classes.data();
	sp->p.n_lo = lo; sp->p.n_hi = hi;
	if (sp->classes.empty()) { why = "no size follows '" + name + "'"; return nullptr; }
	return sp;
}

} // namespace sk

/* the program sized for a run's token count (skein_plugin.h) */
struct SizedProg { sk_sized_program out; std::vector<sk_step> steps; std::vector<int64_t> dims; std::vector<std::vector<int64_t>> ivs; };

/* (compiler round 4) the token count of a run of a program made for a bound, from its inputs' axes of a class */
sk_status sk::program_count(const sk_program *p, const DLManagedTensorVersioned *const *inputs, int64_t *n_out)
{
	const size_t M = SK_MAX_NDIM;
	int64_t n = -1;
	for (uint32_t i = 0; i < p->nsteps; i++) {   /* the count: from the inputs' axes of a class */
		const sk_step &s = p->steps[i];
		if (s.kind != SK_STEP_INPUT || !s.dim_class) continue;
		const DLManagedTensorVersioned *t = inputs ? inputs[s.index] : nullptr;
		if (!t || t->dl_tensor.ndim != s.ndim) return fail(SK_E_VALUE, "sk_program_sized(): input %d is not of rank %d", s.index, s.ndim);
		for (int a = 0; a < s.ndim && a < (int)M; a++) {
			if (s.dim_class[a] < 0) continue;
			const sk_dim_class &k = p->dim_classes[s.dim_class[a]];
			int64_t v = t->dl_tensor.shape[a], m = -1;
			if (k.c2 == 0 && k.c1 != 0 && (v - k.c0) % k.c1 == 0) m = (v - k.c0) / k.c1;
			else if (k.c2 != 0) for (int64_t c = p->n_lo; c <= p->n_hi; c++) if (k.c0 + k.c1 * c + k.c2 * c * c == v) { m = c; break; }
			if (m < 0) return fail(SK_E_VALUE, "sk_program_sized(): input %d has %" PRId64 " in axis %d, no count of the program's", s.index, v, a);
			if (n >= 0 && m != n) return fail(SK_E_VALUE, "sk_program_sized(): the inputs give two counts (%" PRId64 " and %" PRId64 ")", n, m);
			n = m;
		}
	}
	if (n < 0) return fail(SK_E_VALUE, "sk_program_sized(): no input gives the count");
	if (n < p->n_lo || n > p->n_hi) return fail(SK_E_VALUE, "sk_program_sized(): the count %" PRId64 " is outside the program's %" PRId64 " .. %" PRId64, n, p->n_lo, p->n_hi);
	*n_out = n;
	return SK_OK;
}

SK_API sk_status sk_program_sized(const sk_program *p, const DLManagedTensorVersioned *const *inputs, int64_t *n_out, sk_sized_program **out)
{
	using namespace sk;
	if (!p || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_program_sized(): NULL argument");
	*out = nullptr;
	if (!p->ndim_classes || !p->dim_classes) return fail(SK_E_VALUE, "sk_program_sized(): the program was not made for a bound");
	const size_t M = SK_MAX_NDIM;
	int64_t n = -1;
	if (sk_status st = program_count(p, inputs, &n); st != SK_OK) return st;
	auto *sp = new SizedProg();
	sp->out.p = *p;
	sp->out.internal = sp;
	sp->steps.assign(p->steps, p->steps + p->nsteps);
	sp->dims.assign((size_t)p->nsteps * M, 0);
	sp->ivs.resize(p->nsteps);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		sk_step &s = sp->steps[i];
		if (s.dim_class && s.ndim > 0) {
			int64_t *d = &sp->dims[(size_t)i * M];
			for (int a = 0; a < s.ndim && a < (int)M; a++) d[a] = s.dim_class[a] >= 0 ? at_n(p->dim_classes[s.dim_class[a]], n) : s.dims[a];
			s.dims = d;
		}
		if (s.iv_class && s.niv) {
			std::vector<int64_t> &v = sp->ivs[i];
			v.assign(s.iv, s.iv + s.niv);
			for (uint32_t q = 0; q < s.niv; q++) if (s.iv_class[q] >= 0) v[q] = at_n(p->dim_classes[s.iv_class[q]], n);
			s.iv = v.data();
		}
	}
	value_ranges(sp->steps.data(), p->nsteps, nullptr, true);   /* (the integer ranges at this count: a size's value, T - 1, is one) */
	sp->out.p.steps = sp->steps.data();
	if (n_out) *n_out = n;
	*out = &sp->out;
	return SK_OK;
}

SK_API void sk_program_sized_free(sk_sized_program *p) { if (p) delete (SizedProg *)p->internal; }

SK_API sk_status sk_program_count(const sk_program *p, const DLManagedTensorVersioned *const *inputs, int64_t *n_out)
{
	if (!p || !n_out) return sk::fail(SK_E_INVALID_ARGUMENT, "sk_program_count(): NULL argument");
	if (!p->ndim_classes || !p->dim_classes) return sk::fail(SK_E_VALUE, "sk_program_count(): the program was not made for a bound");
	return sk::program_count(p, inputs, n_out);
}

namespace sk {

/* (compiler round 4) b with the named dimensions that are 1 in this run's inputs specialised to 1 (owned by b); b when there is none; nullptr after fail() */
static Bound *ones_specialised(sk_context *ctx, Bound *b, const std::vector<const DLManagedTensorVersioned *> &ins)
{
	std::map<std::string, int> one;   /* per name: 1 while every axis of it is 1 in the run, 0 otherwise */
	for (size_t i = 0; i < b->names.size(); i++) {
		const sk_step &s = b->prog->p.steps[b->in_step[i]];
		if (!s.dim_names || s.ndim < 0 || !ins[i] || ins[i]->dl_tensor.ndim != s.ndim) continue;
		for (int a = 0; a < s.ndim; a++) if (s.dims[a] < 0 && s.dim_names[a]) { auto it = one.find(s.dim_names[a]); bool is1 = ins[i]->dl_tensor.shape[a] == 1; if (it == one.end()) one[s.dim_names[a]] = is1; else if (!is1) it->second = 0; }
	}
	std::string key = "\x03ones";
	for (auto &kv : one) if (kv.second) key += ";" + kv.first;
	if (key.size() == 5) return b;
	auto it = b->expanded.find(key);
	if (it != b->expanded.end()) return it->second.get();
	std::map<const sk_expr *, sk_expr *> rep;
	bool ok = true;
	for (size_t i = 0; i < b->names.size() && ok; i++) {
		const sk_step &s = b->prog->p.steps[b->in_step[i]];
		if (!s.dim_names || s.ndim < 0) continue;
		sk_dim d[SK_MAX_NDIM];
		bool any = false;
		for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) {
			bool is1 = s.dims[a] < 0 && s.dim_names[a] && one[s.dim_names[a]];
			d[a].value = is1 ? 1 : s.dims[a]; d[a].symbol = nullptr; d[a].name = s.dim_names[a];   /* (the name kept: the dimension the caller declared, its size 1 here) */
			any |= is1;
		}
		if (!any) continue;
		sk_expr *h = nullptr;
		if (sk_input(ctx, b->names[i].c_str(), (sk_dtype)s.dtype, s.ndim, d, &h) != SK_OK) ok = false;
		else rep[b->input_nodes[i]] = h;
	}
	std::vector<sk_expr *> res;
	Bound *tb = ok && substitute(ctx, nullptr, 0, b->roots, res, nullptr, nullptr, &rep) ? bound_build(res, b->prog->ranges) : nullptr;
	for (sk_expr *r : res) release(r);
	for (auto &kv : rep) release(kv.second);
	if (!tb) return nullptr;
	tb->decomposed = b->decomposed;
	return b->expanded.emplace(key, std::unique_ptr<Bound>(tb)).first->second.get();
}

/* an input's dtype, device and shape as integers (Bound::Memo) */
static void memo_key(const std::vector<const DLManagedTensorVersioned *> &ins, std::vector<int64_t> &key)
{
	key.clear();
	for (const DLManagedTensorVersioned *t : ins) {
		const DLTensor &d = t->dl_tensor;
		key.push_back(((int64_t)d.dtype.code << 32) | ((int64_t)d.dtype.bits << 16) | d.dtype.lanes);
		key.push_back(((int64_t)d.device.device_type << 32) | (uint32_t)d.device.device_id);
		key.push_back(d.ndim);
		for (int a = 0; a < d.ndim; a++) key.push_back(d.shape[a]);
	}
}

/* (ternary round 6) whether the inputs have the key's dtypes, devices and shapes: compared in place (a key made at every call: 7 us of the 27B's) */
static bool memo_same(const std::vector<const DLManagedTensorVersioned *> &ins, const std::vector<int64_t> &key)
{
	size_t at = 0;
	for (const DLManagedTensorVersioned *t : ins) {
		const DLTensor &d = t->dl_tensor;
		if (at + 3 + (size_t)std::max(d.ndim, 0) > key.size()) return false;
		if (key[at] != (((int64_t)d.dtype.code << 32) | ((int64_t)d.dtype.bits << 16) | d.dtype.lanes)
			|| key[at + 1] != (((int64_t)d.device.device_type << 32) | (uint32_t)d.device.device_id) || key[at + 2] != d.ndim) return false;
		at += 3;
		for (int a = 0; a < d.ndim; a++, at++) if (key[at] != d.shape[a] && (key[at] >= 0 || d.shape[a] < 2 || d.shape[a] > -1 - key[at])) return false;   /* (-1 - m: any count 2 .. m, a plan for a bound) */
	}
	return at == key.size();
}

static sk_status prepare_bound_full(sk_graph *g, Bound *b, const sk_binding *bindings, size_t nb, RunPrep &rp);

static thread_local bool tl_shape_keyed = false;   /* (item ii) this preparation took a bound made for the run's shapes (a decomposition per shape) */
static std::string policy_key_of(sk_graph *g, bool *ok)   /* (g->mu held) */
{
	const uint64_t gen = options_gen(g);
	if (gen && g->pk_gen == gen) { *ok = true; return g->pk; }
	std::vector<std::string> po = graph_options(g);
	Policy pol;
	*ok = resolve_policy(g->ctx, po, pol);
	if (*ok && gen) { g->pk = pol.key(); g->pk_gen = gen; }
	return *ok ? pol.key() : std::string();
}

static sk_status prepare_bound(sk_graph *g, Bound *b, const sk_binding *bindings, size_t nb, RunPrep &rp)
{
	for (int q = 0; q < 2; q++) {
	Bound::Memo &m = b->memo[q];
	if (m.valid && m.nb == nb && m.gen == sk::selection_gen.load()) {   /* as a recent run: the same names in the same places, the same dtypes, devices and shapes, the same policy */
		bool same = true;
		rp.ins.assign(m.map.size(), nullptr);
		for (size_t i = 0; i < m.map.size() && same; i++) {
			const sk_binding &z = bindings[m.map[i]];
			if (!z.name || (z.name != m.name_ptrs[i] && strcmp(z.name, m.eb->names[i].c_str())) || z.value.kind != SK_OPERAND_TENSOR || !z.value.u.tensor) same = false;
			else rp.ins[i] = z.value.u.tensor;
		}
		if (same) {
			bool ok;
			same = memo_same(rp.ins, m.key) && policy_key_of(g, &ok) == m.pkey && ok;
		}
		if (same) {
			rp.params = m.params;   /* (ternary round 6: one copy, not a read of each param's expression: about 1000 cache misses a call of the 27B's) */
			rp.b = m.eb;
			rp.ctx = g->ctx;
			rp.c = m.c;
			b->memo_next = q ^ 1;   /* (the other is replaced next) */
			return SK_OK;
		}
		rp.ins.clear();
	}
	}
	Bound::Memo &m = b->memo[b->memo_next];
	b->memo_next ^= 1;
	m.valid = false;
	/* (ternary round 6) the dimensions' bounds checked here: a call as the memo's has the shapes of a call that passed them (7 us a call of the 27B's) */
	if (!check_dims(g, bindings, nb)) return last_status();
	uint64_t gen = sk::selection_gen.load();
	tl_shape_keyed = false;
	sk_status st = prepare_bound_full(g, b, bindings, nb, rp);
	if (st != SK_OK || !rp.c || placement_requested(g->options) || rp.b->names.size() != nb) return st;   /* (every binding an input: an unknown name is an error each time) */
	/* remembered: where each input of the bound that runs is among the bindings */
	m.map.assign(rp.b->names.size(), -1);
	m.name_ptrs.assign(rp.b->names.size(), nullptr);
	for (size_t i = 0; i < rp.b->names.size(); i++)
		for (size_t k = 0; k < nb && m.map[i] < 0; k++) if (bindings[k].name && rp.b->names[i] == bindings[k].name) { m.map[i] = (int)k; m.name_ptrs[i] = bindings[k].name; }
	for (int k : m.map) if (k < 0) return st;
	bool ok;
	m.pkey = policy_key_of(g, &ok);
	if (!ok) { clear_error(); return st; }
	memo_key(rp.ins, m.key);
	if (rp.c->prog && rp.c->prog->p.ndim_classes) {   /* (compiler round 4) a plan for a bound: its inputs' axes of a class take any count up to it */
		size_t at = 0;
		for (size_t i = 0; i < rp.ins.size(); i++) {
			const int nd = rp.ins[i]->dl_tensor.ndim;
			const sk_step &st = rp.c->prog->p.steps[rp.b->in_step[i]];
			for (int a = 0; a < nd && st.dim_class && a < st.ndim; a++) if (st.dim_class[a] >= 0) m.key[at + 3 + (size_t)a] = -1 - rp.c->prog->p.dim_classes[st.dim_class[a]].hi;
			at += 3 + (size_t)std::max(nd, 0);
		}
	}
	m.params = rp.params;
	m.nb = nb;
	m.eb = rp.b;
	m.c = rp.c;
	m.gen = gen;
	m.valid = true;
	if (const uint64_t og = options_gen(g)) {   /* (compiler 4, item ii) and in the graph's prepared runs, which a run reads without g->mu */
		std::lock_guard<std::mutex> hl(g->hit_mu);
		auto &hs = g->hits;
		for (size_t h = 0; h < hs.size(); h++)
			if (hs[h].req == g->last_req && hs[h].nb == nb && hs[h].map == m.map && (hs[h].key == m.key || (hs[h].any_shape && rp.any_shape && hs[h].eb == m.eb))) { hs.erase(hs.begin() + (long)h); break; }
		if (hs.size() >= 64) hs.erase(hs.begin());
		sk_graph::Hit e;
		e.req = g->last_req; e.gen = og; e.nb = nb; e.name_ptrs = m.name_ptrs; e.map = m.map; e.key = m.key; e.params = m.params; e.eb = m.eb; e.c = m.c; e.any_shape = rp.any_shape; e.bounded = rp.bounded;
		hs.push_back(std::move(e));
	}
	return st;
}

static sk_status prepare_bound_full(sk_graph *g, Bound *b, const sk_binding *bindings, size_t nb, RunPrep &rp)
{
	sk_context *ctx = g->ctx;
	BackendRec *be;
	bool bounded = false;   /* (compiler round 4) the program is planned once for its bound (below) */

	rp.ins.assign(b->names.size(), nullptr);
	/* (perf2) the bindings by name, the last of a name as the search found it: searched for every input, a Trainer's step of 461 inputs compared
	 * 212K names, 1.2 ms of every step (a placed graph's runs are prepared here each time: no memo) */
	/* (the bindings where the last run with a table of them found them: the names compared, no table made. A name twice among the bindings is not
	 * found so: the last of it is the table's, and the places held name each input once) */
	bool ordered = nb == b->names.size() && b->place_map.size() == nb;
	for (size_t i = 0; ordered && i < nb; i++) { const sk_binding &z0 = bindings[(size_t)b->place_map[i]]; ordered = z0.name && !strcmp(z0.name, b->names[i].c_str()); }
	std::unordered_map<std::string_view, const sk_binding *> by_name;
	if (!ordered) {
		by_name.reserve(nb);
		for (size_t k = 0; k < nb; k++) if (bindings[k].name) by_name[bindings[k].name] = &bindings[k];
	}
	std::vector<int> found;
	if (!ordered && nb == b->names.size()) found.assign(nb, -1);
	for (size_t i = 0; i < b->names.size(); i++) {
		const sk_binding *z = nullptr;
		if (ordered) z = &bindings[(size_t)b->place_map[i]];
		else { auto zi = by_name.find(b->names[i]); z = zi == by_name.end() ? nullptr : zi->second; if (z && !found.empty()) found[i] = (int)(z - bindings); }
		if (!z) {
			if (nb && !check_unknown(b, bindings, nb, &g->in_names)) return last_status();
			return fail(SK_E_VALUE, "Missing input '%s'", b->names[i].c_str());
		}
		if (z->value.kind != SK_OPERAND_TENSOR || !z->value.u.tensor) return fail(SK_E_TYPE, "Input '%s' must be a tensor", b->names[i].c_str());
		if (!check_input(b->prog->steps[b->in_step[i]], b->names[i], z->value.u.tensor)) return last_status();
		rp.ins[i] = z->value.u.tensor;
	}
	if (!ordered && !found.empty() && std::find(found.begin(), found.end(), -1) == found.end()) b->place_map = found;
	if (nb > b->names.size() && !check_unknown(b, bindings, nb, &g->in_names)) return last_status();
	{   /* inputs of unknown type or rank (a hole without declared type: the usual one, round 58): the program made again with them typed as the run's
		 * tensors (its dimensions still symbolic), once per type signature; before, the backends could not claim its operations and it ran on the reference */
		std::string tk;
		for (size_t i = 0; i < b->names.size(); i++) {
			const sk_step &s = b->prog->steps[b->in_step[i]];
			if (s.dtype >= 0 && s.ndim >= 0) continue;
			sk_dtype dt;
			if (sk_dtype_from_dlpack(rp.ins[i]->dl_tensor.dtype, &dt) != SK_OK) return last_status();
			char buf[48];
			snprintf(buf, sizeof buf, ";%zu:%d:%d", i, (int)dt, rp.ins[i]->dl_tensor.ndim);
			tk += buf;
		}
		if (!tk.empty()) {
			tk = "\x02typed" + tk;
			auto it = b->expanded.find(tk);
			if (it == b->expanded.end()) {
				std::map<const sk_expr *, sk_expr *> rep;
				bool ok = true;
				for (size_t i = 0; i < b->names.size() && ok; i++) {
					const sk_step &s = b->prog->steps[b->in_step[i]];
					if (s.dtype >= 0 && s.ndim >= 0) continue;
					sk_dtype dt;
					sk_dim d[SK_MAX_NDIM];
					int nd = rp.ins[i]->dl_tensor.ndim;
					sk_dtype_from_dlpack(rp.ins[i]->dl_tensor.dtype, &dt);
					for (int a = 0; a < nd && a < SK_MAX_NDIM; a++) { d[a].value = s.ndim == nd && s.dims[a] >= 0 ? s.dims[a] : -1; d[a].symbol = nullptr; d[a].name = nullptr; }
					sk_expr *h = nullptr;
					if (sk_input(ctx, b->names[i].c_str(), s.dtype >= 0 ? (sk_dtype)s.dtype : dt, nd, d, &h) != SK_OK) ok = false;
					else rep[b->input_nodes[i]] = h;
				}
				std::vector<sk_expr *> res;
				Bound *tb = ok && substitute(ctx, nullptr, 0, b->roots, res, nullptr, nullptr, &rep) ? bound_build(res, b->prog->ranges) : nullptr;
				for (sk_expr *r : res) release(r);
				for (auto &kv : rep) release(kv.second);
				if (!tb) return last_status();
				it = b->expanded.emplace(tk, std::unique_ptr<Bound>(tb)).first;
			}
			return prepare_bound_full(g, it->second.get(), bindings, nb, rp);
		}
	}
	/* (ternary round 5) the parts of only weights and constants computed once, as weights of their own: before a backend is chosen (what it claims
	 * may depend on it: matmul_nbits of a reordered 4-bit weight is claimed when the weight is a captured tensor, and was decomposed into a dense
	 * product otherwise), and again on what a backend's decompositions make (this runs for each bound they give) */
	if (Bound *fb = bound_folded(ctx, b); fb != b) return prepare_bound_full(g, fb, bindings, nb, rp);
	rp.params.clear();
	for (sk_expr *p : b->params) rp.params.push_back(p->tensor);
	if (placement_requested(g->options)) {
		/* a host callback: the placer's stages cannot run it; the graph runs in parts around it (control.cpp), each part placed (round 77:
		 * SkeinLang's host steps on a ggml device that needs reference:cpu as well failed here with "callback() has no decomposition") */
		for (uint32_t i = 0; i < b->prog->p.nsteps; i++)
			if (b->prog->p.steps[i].op == SKOP_CALLBACK) { tl_ctl_unclaimed = true; return fail(SK_E_UNSUPPORTED, "callback(): the placer runs the graph in parts around it"); }
		be = &placer_rec;   /* several targets: the placer runs the stages (and decomposes per stage) */
		/* placed for each shape (placement_specialises()), on devices of one backend: the named operations that backend does not claim decomposed for
		 * these shapes first, as for one device (a stage decomposes from the program's expressions, which keep the symbolic sizes) */
		BackendRec *one = has_symbolic(b->prog->p) && (placement_specialises(g->options) || !batch_info(g).ok) ? backend_find(placement_backend(g->options).c_str()) : nullptr;
		if (one && (b->has_named || b->has_q8_1)) {
			ShapeCtx sc;
			char buf[32];
			for (size_t i = 0; i < b->names.size(); i++) {
				sc.sig += ";" + b->names[i] + ":";
				for (int a = 0; a < rp.ins[i]->dl_tensor.ndim; a++) { snprintf(buf, sizeof buf, "%" PRId64 ",", rp.ins[i]->dl_tensor.shape[a]); sc.sig += buf; }
			}
			sc.input = [&](const std::string &name) -> const DLManagedTensorVersioned * {
				for (size_t k = 0; k < nb; k++) if (bindings[k].name && name == bindings[k].name && bindings[k].value.kind == SK_OPERAND_TENSOR) return bindings[k].value.u.tensor;
				return nullptr;
			};
			std::vector<std::string> po = graph_options(g);
			Policy pol;
			if (!resolve_policy(ctx, po, pol)) return last_status();
			/* (compiler round 3) no generated kernels here: a kernel is formed in a stage, from the stage's own operations, for the stage's device
			 * (decompose_stage). The option "device" beside "devices" names no stage's device: with it the kernels formed here, over the whole
			 * program, were claimed for that device and placed as opaque steps, so the operations in them left their pins and a group lay
			 * across what would be a cut (tanh pinned to ggml-cuda:0 and rms_norm to ggml-vulkan:0: one stage on ggml-vulkan:0) */
			pol.device.clear();
			Bound *eb = for_backend(ctx, b, one, kernels_required(po), pol, &sc, false);
			if (!eb) return last_status();
			if (eb != b) { tl_shape_keyed = true; return prepare_bound_full(g, eb, bindings, nb, rp); }
		}
	} else {
		Bound *eb = b;
		ShapeCtx sc, bsc;
		std::vector<std::vector<int64_t>> fshape;   /* (bsc's inputs: the run's shapes with the free dimension at its typical size) */
		std::vector<DLManagedTensorVersioned> fake;
		if (has_symbolic(b->prog->p)) {
			/* (compiler round 4) a named dimension of size 1 in this run (a decode step's tokens, a prompt's one row): the program specialised to it,
			 * once, as PyTorch specialises sizes 0 and 1 (broadcasting differs there, and a decode step is another regime than a prompt's) */
			{
				Bound *ob = ones_specialised(ctx, b, rp.ins);
				if (!ob) return last_status();
				if (ob != b) return prepare_bound_full(g, ob, bindings, nb, rp);
			}
			char buf[32];
			for (size_t i = 0; i < b->names.size(); i++) {
				sc.sig += ";" + b->names[i] + ":";
				for (int a = 0; a < rp.ins[i]->dl_tensor.ndim; a++) { snprintf(buf, sizeof buf, "%" PRId64 ",", rp.ins[i]->dl_tensor.shape[a]); sc.sig += buf; }
			}
			sc.input = [&](const std::string &name) -> const DLManagedTensorVersioned * {
				for (size_t k = 0; k < nb; k++) if (bindings[k].name && name == bindings[k].name && bindings[k].value.kind == SK_OPERAND_TENSOR) return bindings[k].value.u.tensor;
				return nullptr;
			};
			/* (compiler round 4) the program bounded in one free named dimension: decided once for every count (bsc), at its typical size */
			const sk_dim_range *rg = nullptr;
			std::string fwhy;
			if (!b->unbounded_why.empty()) {}   /* (known not to be bounded: per shape) */
			else if (free_dim(*b->prog, &rg, &fwhy).empty()) { if (getenv("SKEIN_TIMING") && fwhy != "no free dimension") fprintf(stderr, "[timing] libskein: not one plan for a bound: %s\n", fwhy.c_str()); b->unbounded_why = fwhy; }
			else {
				const int64_t typ = std::max<int64_t>(2, rg->typical > 0 ? rg->typical : rg->max);
				std::vector<int64_t> counts{ typ };   /* (the typical count first; then the others, where the range has them) */
				for (int64_t c : { (int64_t)2, (int64_t)3, typ - 1, typ + 1, rg->max - 1, rg->max })
					if (c >= std::max<int64_t>(2, rg->min) && c <= rg->max && std::find(counts.begin(), counts.end(), c) == counts.end()) counts.push_back(c);
				const size_t nn = b->names.size();
				fshape.resize(counts.size() * nn);
				fake.resize(counts.size() * nn);
				for (size_t j = 0; j < counts.size() * nn; j++) {
					const size_t i = j % nn;
					const sk_step &st = b->prog->p.steps[b->in_step[i]];
					fshape[j].assign(rp.ins[i]->dl_tensor.shape, rp.ins[i]->dl_tensor.shape + rp.ins[i]->dl_tensor.ndim);
					for (int a = 0; a < st.ndim && a < (int)fshape[j].size(); a++) if (st.dims[a] < 0) fshape[j][a] = counts[j / nn];
					fake[j] = *rp.ins[i];
					fake[j].dl_tensor.shape = fshape[j].data();
					fake[j].dl_tensor.strides = nullptr;
				}
				bsc.bounded = true;
				bsc.sig = std::string("\x04bounded:") + rg->name;
				bsc.input = [&](const std::string &name) -> const DLManagedTensorVersioned * {
					for (size_t k = 0; k < b->names.size(); k++) if (b->names[k] == name) return &fake[k];
					return nullptr;
				};
				for (size_t q = 1; q < counts.size(); q++) bsc.others.push_back([&fake, b, q](const std::string &name) -> const DLManagedTensorVersioned * {
					for (size_t k = 0; k < b->names.size(); k++) if (b->names[k] == name) return &fake[q * b->names.size() + k];
					return nullptr;
				});
			}
		}
		be = select_backend(g, b, rp.params, rp.ins, &eb, sc.sig.empty() ? nullptr : &sc, bsc.bounded ? &bsc : nullptr);
		if (!be && bsc.bounded) {   /* (compiler 4, item 1+4) a decomposition that needs a size the bound leaves free (gated_delta_rule's tokens, where the backend
			                         * does not claim it): the plan per shape, as for a program that is not bounded */
			b->unbounded_why = last_error() && last_error()->message ? last_error()->message : "a decomposition needs the count";
			if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: a plan per shape: %s\n", b->unbounded_why.c_str());
			clear_error();
			bsc.bounded = false;
			eb = b;
			be = select_backend(g, b, rp.params, rp.ins, &eb, sc.sig.empty() ? nullptr : &sc, nullptr);
		}
		if (!be) return last_status();
		bounded = bsc.bounded && (be->b.flags & SK_BACKEND_BOUNDED_SHAPES);
		if (bounded && eb != b) {   /* (compiler round 4) the program as the backend runs it (decomposed and fused for every count): is it one for its bound?
			                         * If not, it is decomposed and fused again for this run's sizes (the per-shape plan), as before */
			if (!eb->bounded_tried) {
				eb->bounded_tried = true;
				std::vector<const DLManagedTensorVersioned *> ep;
				for (sk_expr *e : eb->params) ep.push_back(e->tensor);
				eb->bounded_sp = bounded_prog(eb, ep, eb->unbounded_why);
			}
			if (!eb->bounded_sp) {
				b->unbounded_why = eb->unbounded_why;
				if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: a plan per shape: %s\n", b->unbounded_why.c_str());
				bounded = false;
				eb = b;
				if (!(be = select_backend(g, b, rp.params, rp.ins, &eb, sc.sig.empty() ? nullptr : &sc, nullptr))) return last_status();
			}
		}
		if (eb != b) { if (!sc.sig.empty() && !bounded) tl_shape_keyed = true; return prepare_bound_full(g, eb, bindings, nb, rp); }   /* the named operations it does not claim, decomposed: inputs and params as that bound has them (compiler 4, item 1+4: a bounded program's, decomposed for every count, is not per shape) */
	}
	std::string pkey;
	bool det = false;
	{
		std::vector<std::string> po = graph_options(g);
		Policy pol;
		if (!resolve_policy(ctx, po, pol)) return last_status();
		pkey = pol.key();
		det = pol.det > 0;
	}
	/* a backend with static shapes compiles a program with symbolic dimensions only specialised to the shapes of each run (its support of the
	 * operations is decided there too: an unknown dimension is not something it runs) */
	/* (round 103) a pipeline whose rows are not independent (a Generator without slots: one cache for the call) never runs as a pipeline: the placer
	 * runs it, and its stages' backends need fixed shapes too ("No target of the placement can run the operation 'dim'": every static-shape
	 * target refused the stage) */
	bool spec = be == &placer_rec ? has_symbolic(b->prog->p) && (placement_specialises(g->options) || !batch_info(g).ok)   /* (a placement for each shape: its stages' backends see fixed shapes) */
		: (be->b.flags & SK_BACKEND_STATIC_SHAPES) || ((be->b.flags & SK_BACKEND_SPECIALIZE_SYMBOLIC) && has_symbolic(b->prog->p));
	bool lazy = spec && has_symbolic(b->prog->p);
	if (b->be != be || (!b->compiled && !lazy) || b->policy_key != pkey) {
		std::shared_ptr<Compiled> c;
		if (!lazy) {
			std::vector<std::string> opts = graph_options(g);
			std::string key = g->opt_key;
			if (be == &placer_rec) { opts.push_back("__backend=\"" + g->backend + "\""); key += g->backend; }
			c = plan_for(ctx, b, be, key, opts, nullptr, "", g);
			if (!c) return last_status();
		}
		b->compiled = c;
		b->be = be;
		if (b->policy_key != pkey) b->spec.clear();
		b->policy_key = pkey;
	}
	rp.b = b;
	rp.ctx = ctx;
	rp.c = b->compiled;
	bool empty = false;   /* an input with a zero-length dimension: a backend that only specialises for speed runs its general plan (which passes such a run on) */
	if (spec && be != &placer_rec && !(be->b.flags & SK_BACKEND_STATIC_SHAPES))
		for (const DLManagedTensorVersioned *t : rp.ins) for (int a = 0; t && a < t->dl_tensor.ndim; a++) if (t->dl_tensor.shape[a] == 0) empty = true;
	rp.any_shape = !spec && !tl_shape_keyed;
	if (bounded) {   /* (compiler round 4) one plan for every count up to the bound, made the first time; or why the program is not bounded (then per shape) */
		static const std::string BK = "\x04bounded";
		auto it = b->spec.find(BK);
		std::shared_ptr<Compiled> c;
		if (it != b->spec.end()) c = it->second;
		else {
			std::string why;
			std::shared_ptr<Prog> sp = b->bounded_tried ? b->bounded_sp : bounded_prog(b, rp.params, why);
			if (b->bounded_tried) why = b->unbounded_why;
			if (sp) {
				std::vector<std::string> opts = graph_options(g);
				if (!(c = plan_for(ctx, b, be, g->opt_key, opts, sp, BK))) return last_status();
			} else {
				b->unbounded_why = why;
				if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: a plan per shape: %s\n", why.c_str());
			}
			b->spec[BK] = c;
		}
		if (c) { c->bounded = true; rp.c = c; rp.any_shape = !tl_shape_keyed; rp.bounded = true; return SK_OK; }   /* (compiler 4, item 1+4: every count up to the bound: a hit for any size) */
	}
	if (spec && !empty) {   /* the program specialised to these input shapes, compiled once per shape signature */
		std::shared_ptr<Compiled> c = specialised(g, b, be, rp);
		if (!c) return last_status();
		rp.c = c;
		if (be == &placer_rec) { g->last_placed = c; g->last_placed_names = front_names(c.get(), b->names); g->pipe_at.clear(); g->pipe_dt.clear(); }
	} else if (!rp.c || (be == &placer_rec && !det && b->caps != project_caps(g))) {   /* (placed: made again when the project's budgets changed; not
		                                                                                * when deterministic, round 99: its plan is fixed once made) */
		b->caps = project_caps(g);
		std::shared_ptr<Compiled> c = plan_for(ctx, b, be, g->opt_key, graph_options(g), nullptr, "", g);
		if (!c) return last_status();
		b->compiled = rp.c = c;
	}
	return SK_OK;
}

/* (0.1.0-beta1) The default project put a graph that names no device on the best device found (default_target()), and that device's backend
 * declines it (an operation or a dtype it does not run): instead of failing, the graph moves to the next of: placed over that device, its
 * backend's CPU device and the reference backend (the parts the device does not run go to the others, the rest stays); that CPU device alone;
 * the reference backend. The graph keeps the stage it got to; explain() lists each move and why (the default project's events). */
static sk_status default_fall_back(sk_graph *g, Bound *b, const sk_binding *inputs, size_t ninputs, RunPrep &rp)
{
	std::string why = last_error() && last_error()->message ? last_error()->message : "it declines the graph";
	if (size_t cut = why.find(". To run it anyway"); cut != std::string::npos) why.erase(cut);   /* (the advice: what this does) */
	if (!why.empty() && why.back() == '.') why.pop_back();
	std::vector<std::string> kept;   /* (the graph's policy keys stay: the recipe's settings) */
	for (const std::string &o : g->options) { std::string k = o.substr(0, o.find('=')); if (is_policy_key(k) || k == "require_kernels") kept.push_back(o); }
	std::string from = g->default_stage == 0 ? g->default_dev : g->default_stage == 1 ? "a placement over " + g->default_dev + (g->default_cpu.empty() ? "" : ", " + g->default_cpu) + " and reference:cpu" : g->default_cpu;
	g->default_stage++;
	if (g->default_stage == 2 && g->default_cpu.empty()) g->default_stage = 3;
	g->options.clear();
	hits_clear(g);
	std::string to;
	if (g->default_stage == 1) {
		g->backend = "";
		std::string d = "devices=[\"" + g->default_dev + "\"" + (g->default_cpu.empty() ? "" : ",\"" + g->default_cpu + "\"") + ",\"reference:cpu\"]";
		g->options.push_back(d);
		g->options.push_back("__default_fallback=1");
		to = "placed over " + g->default_dev + (g->default_cpu.empty() ? "" : ", " + g->default_cpu) + " and reference:cpu (the parts " + g->default_dev + " does not run go to the others)";
	} else if (g->default_stage == 2) {
		size_t c = g->default_cpu.find(':');
		g->backend = g->default_cpu.substr(0, c);
		g->options.push_back("device=\"" + g->default_cpu.substr(c + 1) + "\"");
		to = "on " + g->default_cpu;
	} else {
		g->backend = "reference";
		to = "on the reference backend";
	}
	for (const std::string &o : kept) g->options.push_back(o);
	g->opt_key.clear();
	for (const std::string &o : g->options) { g->opt_key.append(o); g->opt_key.push_back(0); }
	clear_error();
	default_project_event("a graph that names no device (outputs " + (g->out_names.empty() ? std::string("none") : g->out_names[0] + (g->out_names.size() > 1 ? ", ..." : "")) + ") does not run "
		+ (g->default_stage == 1 ? "on " : "as ") + from + ": " + why + ". It runs " + to + " from now on");
	RunPrep fresh;
	fresh.names = rp.names;
	rp = fresh;
	return prepare_bound(g, b, inputs, ninputs, rp);
}

thread_local const sk_graph *tl_run_graph = nullptr;
/* (a plugin's host api) the project of the run being made on this thread: the graph's project, 1 for the default project; 0 outside a run */
uint64_t host_run_owner_api(void) { return tl_run_graph ? (uint64_t)(uintptr_t)(tl_run_graph->project ? (const void *)tl_run_graph->project : (const void *)1) : 0; }
thread_local bool tl_report = false;

/* (tp round 1) the graph whose plans this thread compiles (sk_host_api.device_memory_left: its project's budgets) */
thread_local const sk_graph *tl_compiling = nullptr;

/* (item ii) memo_same() without the sizes: the dtypes, devices and ranks */
static bool memo_same_ranks(const std::vector<const DLManagedTensorVersioned *> &ins, const std::vector<int64_t> &key)
{
	size_t at = 0;
	for (const DLManagedTensorVersioned *t : ins) {
		const DLTensor &d = t->dl_tensor;
		if (at + 3 + (size_t)std::max(d.ndim, 0) > key.size()) return false;
		if (key[at] != (((int64_t)d.dtype.code << 32) | ((int64_t)d.dtype.bits << 16) | d.dtype.lanes)
			|| key[at + 1] != (((int64_t)d.device.device_type << 32) | (uint32_t)d.device.device_id) || key[at + 2] != d.ndim) return false;
		at += 3 + (size_t)d.ndim;
	}
	return at == key.size();
}

/* (compiler 4, item ii) a run as one prepared before (the same outputs, the same names in the same places, the same dtypes, devices and shapes, the
 * same settings generation): rp filled as prepare() would, without g->mu, which a compile of another shape may hold for seconds. false: prepare() */
bool prepare_hit(sk_graph *g, const sk_binding *bindings, size_t nb, const std::vector<uint32_t> &req, RunPrep &rp)
{
	const uint64_t gen = options_gen(g);
	if (!gen) return false;
	std::lock_guard<std::mutex> hl(g->hit_mu);
	for (size_t h = g->hits.size(); h-- > 0;) {
		sk_graph::Hit &e = g->hits[h];
		if (e.gen != gen || e.nb != nb || e.req != req) continue;
		bool same = true;
		rp.ins.assign(e.map.size(), nullptr);
		for (size_t i = 0; i < e.map.size() && same; i++) {
			const sk_binding &z = bindings[e.map[i]];
			if (!z.name || (z.name != e.name_ptrs[i] && strcmp(z.name, e.eb->names[i].c_str())) || z.value.kind != SK_OPERAND_TENSOR || !z.value.u.tensor) same = false;
			else rp.ins[i] = z.value.u.tensor;
		}
		if (!same || !(e.any_shape ? memo_same_ranks(rp.ins, e.key) : memo_same(rp.ins, e.key))) continue;
		if (e.any_shape) {   /* (other sizes: the declared shapes and bounds; outside them prepare() says so) */
			bool fits = check_dims(g, bindings, nb);
			for (size_t i = 0; i < rp.ins.size() && fits; i++) fits = check_input(e.eb->prog->steps[e.eb->in_step[i]], e.eb->names[i], rp.ins[i]);
			for (size_t i = 0; i < rp.ins.size() && fits && e.bounded; i++) {   /* (a count of 1 is not the bound's: its own plan) */
				const sk_step &st = e.eb->prog->steps[e.eb->in_step[i]];
				for (int a = 0; a < st.ndim && a < rp.ins[i]->dl_tensor.ndim; a++) if (st.dims[a] < 0 && rp.ins[i]->dl_tensor.shape[a] == 1) fits = false;
			}
			if (!fits) { clear_error(); continue; }
		}
		rp.g = g;
		for (uint32_t i : req) rp.names.push_back(g->out_names[i].c_str());
		rp.params = e.params;
		rp.b = e.eb;
		rp.ctx = g->ctx;
		rp.c = e.c.lock();
		if (!rp.c) { rp.params.clear(); rp.names.clear(); rp.b = nullptr; continue; }   /* (its plan trimmed: prepared again) */
		if (g->last_req != req) g->last_req = req;
		return true;
	}
	rp.ins.clear();
	return false;
}

/* (compiler 4, item ii) whether g's runs can be hits at all (prepare_hit()): not a placed graph's, whose options carry its project's budgets (hits
 * for them, keyed by the project's generation, measured slower on the 35B: B 105 against 98 ms a token) */
bool hits_possible(const sk_graph *g) { return options_gen(g) != 0; }

/* (compiler 4, item ii) the prepared runs forgotten: a Bound they point into is replaced or freed (g->mu held) */
void hits_clear(sk_graph *g)
{
	std::lock_guard<std::mutex> hl(g->hit_mu);
	g->hits.clear();
}

sk_status prepare(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, RunPrep &rp)
{
	if (prepare_hit(g, inputs, ninputs, req, rp)) return SK_OK;
	struct Compiling { const sk_graph *was; Compiling(const sk_graph *g) : was(tl_compiling) { if (!was) tl_compile_t0 = std::chrono::steady_clock::now(); tl_compiling = g; } ~Compiling() { tl_compiling = was; } } compiling(g);
	std::lock_guard<std::recursive_mutex> lock(g->mu);
	if (prepare_hit(g, inputs, ninputs, req, rp)) return SK_OK;   /* (another thread compiled it while this one waited for the lock: one compile per shape) */
	rp.g = g;
	std::unique_ptr<Bound> &slot = g->cache[req];
	{ std::lock_guard<std::mutex> hl(g->hit_mu); g->last_req = req; }

	const int q8l = quantised_level(g), acl = autocast_level(g);
	if (!slot || slot->q8_level != q8l || slot->autocast != acl) {   /* (cleanup round 1: a numerics setting that asks for other activation quantisations binds it again; compiler 4: autocast too) */
		if (slot) hits_clear(g);
		std::vector<sk_expr *> roots;
		std::vector<sk_dim_range> ranges;

		for (uint32_t i : req) roots.push_back(g->outs[i]);
		for (const DimBound &d : g->dims) ranges.push_back({ d.name.c_str(), d.min, d.typical, d.max });
		auto tb = std::chrono::steady_clock::now();
		slot.reset(bound_graph(roots, ranges, q8l, acl));
		if (!slot) { g->cache.erase(req); return last_status(); }
		if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: program of %u steps %.2f s\n", slot->prog->p.nsteps, std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count());
	}
	for (uint32_t i : req) rp.names.push_back(g->out_names[i].c_str());
	sk_status st = prepare_bound(g, slot.get(), inputs, ninputs, rp);
	while (st != SK_OK && tl_plan_declined && g->default_soft && g->default_stage < 3) st = default_fall_back(g, slot.get(), inputs, ninputs, rp);
	return st;
}

/* ---- running ---- */

/* a run the backend handed back (SK_E_UNSUPPORTED), on the reference backend: with every named operation decomposed (it runs none of them), its
 * inputs found by name and its params and scalars as the decomposed bound has them */
static sk_status run_reference(RunPrep &rp, DLManagedTensorVersioned **outs)
{
	Compiled *c = rp.c.get();
	Bound *rb = rp.b;
	void *plan = nullptr;
	{
		std::lock_guard<std::mutex> g(c->ref_mu);
		/* (ternary round 2) of a program of symbolic sizes, for this run's shapes: the decomposition of gated_delta_rule needs its number of
		 * tokens, and a run handed back by a backend that refused it (ggml 1.0's ggml-vulkan, a split decode's Float32 products) failed here
		 * with "the number of tokens of gated_delta_rule() must be known when the graph is built" */
		ShapeCtx sc;
		if (rb->has_named && has_symbolic(rb->prog->p)) {
			char buf[32];
			for (size_t i = 0; i < rb->names.size() && i < rp.ins.size(); i++) {
				sc.sig += ";" + rb->names[i] + ":";
				for (int a = 0; rp.ins[i] && a < rp.ins[i]->dl_tensor.ndim; a++) { snprintf(buf, sizeof buf, "%" PRId64 ",", rp.ins[i]->dl_tensor.shape[a]); sc.sig += buf; }
			}
			sc.input = [&](const std::string &name) -> const DLManagedTensorVersioned * {
				for (size_t k = 0; k < rp.b->names.size() && k < rp.ins.size(); k++) if (rp.b->names[k] == name) return rp.ins[k];
				return nullptr;
			};
		}
		if (rb->has_named && !(rb = decomposed_chain(rp.ctx, rp.b, sc.sig.empty() ? nullptr : &sc))) return last_status();   /* owned by rp.b */
		/* (the plan of this program: round 56 ran one bound's program with the plan of another's, freed with it) */
		for (auto &e : c->ref_plans) if (e.first == rb->prog) plan = e.second;
		if (!plan) {
			if (reference_backend.compile(nullptr, &rb->prog->p, nullptr, 0, &plan) != SK_OK) return last_status();
			c->ref_plans.push_back({ rb->prog, plan });
		}
	}
	if (rb == rp.b) return reference_backend.run(nullptr, plan, rp.params.data(), rp.ins.data(), rp.b->scalars.data(), outs);
	std::vector<const DLManagedTensorVersioned *> ins(rb->names.size(), nullptr), params;
	for (size_t i = 0; i < rb->names.size(); i++)
		for (size_t k = 0; k < rp.b->names.size(); k++) if (rp.b->names[k] == rb->names[i]) ins[i] = rp.ins[k];
	for (sk_expr *x : rb->params) params.push_back(x->tensor);
	return reference_backend.run(nullptr, plan, params.data(), ins.data(), rb->scalars.data(), outs);
}

/* ---- residency (docs/design/residency.md): a host tensor a plan on a device reads (or writes) in every run, run after run, is better off there ----
 * The ledger notes, per run of a plan on a device, the caller's host tensors it was bound to (as inputs, or as destinations the backend wrote); a tensor
 * seen in two runs of the same plan in a row, large enough to be a transfer and not a call, is promoted: sk_residency_take() hands the binding (which
 * knows the tensor's object) the device it should move to. Nothing is moved here: the caller's buffer is the caller's. */
namespace {
struct ResEntry { const void *plan; uint64_t run; int streak; sk_context *ctx; int offers; bool carry; bool host_read; };   /* (carry: sk_residency_declined() set offers for a tensor not seen yet at this address: its first run backs off, not 1) */   /* (offers: how often it was handed to its owner; each time the next is further off; host_read: a run on the CPU read it: it stays in host memory) */
struct ResPromo { uint64_t id; uintptr_t p; sk_context *ctx; sk_residency r; std::shared_ptr<ResCharges> ctr; };
std::map<uint64_t, std::pair<std::shared_ptr<ResCharges>, uint64_t>> res_tokens;   /* handed out by sk_residency_take(): the project's count and the bytes, until charged */
uint64_t res_next_token = 1;
std::map<uint64_t, const void *> res_token_host;   /* per token: the host memory of the tensor (placement_release_input_copies) */
std::mutex res_mu;
std::unordered_map<uint64_t, std::unordered_map<uintptr_t, ResEntry>> res_ledger;   /* by the identity the caller gave the tensor (its Buffer's), then the data address in it */
std::unordered_map<const void *, uint64_t> res_graph_runs;   /* runs noted per graph: plans of one structure are shared by graphs, so a plan's own count is not a graph's runs */
std::vector<ResPromo> res_promos;
size_t res_peak = 64;   /* the most tensors one run noted */
bool res_whole_host(const DLTensor &t, uint64_t *bytes, bool lossy64)
{
	if (!device_is_host(t.device) || t.byte_offset || !t.data) return false;
	/* (what the device holds exactly: ggml holds Float64 values as Float32, SK_DEVICE_HOLDS_64BIT_AS_32: made resident there such a tensor would lose its low bits, a finite difference of 1e-6 among them) */
	if (lossy64 && (t.dtype.code == kDLFloat || t.dtype.code == kDLComplex) && t.dtype.bits >= 64) return false;
	uint64_t n = 1, stride = 1;
	for (int d = t.ndim - 1; d >= 0; d--) {
		if (t.strides && t.shape[d] > 1 && t.strides[d] != (int64_t)stride) return false;
		stride *= (uint64_t)t.shape[d];
		n *= (uint64_t)t.shape[d];
	}
	*bytes = (n * t.dtype.bits + 7) / 8;
	return true;
}
}
/* the identity a caller gave a host tensor bound to a run: its manager_ctx, if it has no deleter (a borrowed tensor: nobody else uses the field). 0: none, and the
 * tensor is never promoted: an address says nothing about which tensor is there (memory is freed and the same address handed out again) */
uint64_t residency_identity(const DLManagedTensorVersioned *t) { return t && !t->deleter ? (uint64_t)(uintptr_t)t->manager_ctx : 0; }
static uint32_t device_kind_of_name(const std::string &name);
/* a run on the CPU read these host tensors: they are never made resident (a plan on another device reads the same memory) */
void residency_host_read(const DLManagedTensorVersioned *const *ins, size_t nin)
{
	std::lock_guard<std::mutex> l(res_mu);
	for (size_t i = 0; i < nin; i++) {
		const uint64_t id = ins[i] && device_is_host(ins[i]->dl_tensor.device) ? residency_identity(ins[i]) : 0;
		if (!id) continue;
		ResEntry &e = res_ledger[id][(uintptr_t)ins[i]->dl_tensor.data];
		e.host_read = true;
		e.streak = 0;
	}
}
/* (residency) every run on a device passes here, plain (run_sync) or placed (the whole-program stage, each stage): what was bound to it from host memory */
void residency_note(const ResSite &s, const DLManagedTensorVersioned *const *ins, size_t nin, const DLManagedTensorVersioned *const *outs, size_t nout)
{
	if (device_is_host(s.dev) || !s.g) return;
	if (device_kind_of_name(s.target.substr(s.target.find(':') == std::string::npos ? 0 : s.target.find(':') + 1)) == SK_DEVICE_KIND_CPU) { residency_host_read(ins, nin); return; }   /* (a CPU device reads host memory where it is: nothing to make resident, and what it reads must stay there: a tensor-parallel run over a GPU and the CPU reads one input) */
	if (getenv("SKEIN_PLACE_DEBUG")) {
		size_t host = 0, named = 0;
		for (size_t i = 0; i < nin; i++) if (ins[i] && device_is_host(ins[i]->dl_tensor.device)) { host++; if (residency_identity(ins[i])) named++; }
		fprintf(stderr, "residency: run %" PRIu64 " of a plan on %s: %zu inputs (%zu in host memory, %zu with an identity), %zu destinations\n", s.run, s.target.c_str(), nin, host, named, nout);
	}
	std::vector<std::pair<uint64_t, uintptr_t>> flagged;
	uint64_t run = 0;
	const bool lossy64 = (device_flags_of_name(s.target.substr(s.target.find(':') == std::string::npos ? 0 : s.target.find(':') + 1)) & SK_DEVICE_HOLDS_64BIT_AS_32) != 0;
	auto note = [&](const DLManagedTensorVersioned *t, int32_t directions) {
		uint64_t bytes;
		if (!t || !res_whole_host(t->dl_tensor, &bytes, lossy64) || !bytes) return;
		const uint64_t id = residency_identity(t);
		if (!id) return;
		const uintptr_t p = (uintptr_t)t->dl_tensor.data;
		ResEntry &e = res_ledger[id][p];
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency:   %p %" PRIu64 " bytes, seen run %" PRIu64 " streak %d\n", (void *)p, bytes, e.run, e.streak);
		if (e.host_read) return;   /* (read by a CPU run too) */
		if (e.plan == (const void *)s.g && e.ctx == s.ctx && run > e.run && run - e.run <= 64)   /* (a placed run notes once per stage: a run or two apart is still the next run) */ { if (e.streak < 1000000 && ++e.streak >= 2 && std::none_of(res_promos.begin(), res_promos.end(), [&](const ResPromo &q) { return q.id == id && q.p == p && q.ctx == s.ctx; })) { res_promos.push_back({ id, p, s.ctx, { s.dev, directions, bytes, UINT64_MAX, 0 }, nullptr }); flagged.push_back({ id, p }); } }
		else if (e.plan == (const void *)s.g && e.ctx == s.ctx && e.run == run) { /* the same run twice (an input bound to two names) */ }
		else if (e.carry) { e.carry = false; e.streak = 2 - (1 << e.offers); }
		else e.streak = 1;
		e.plan = s.g; e.run = run; e.ctx = s.ctx;
	};
	{
		std::lock_guard<std::mutex> l(res_mu);
		res_peak = std::max<size_t>(res_peak, nin + nout);   /* (the tables follow what a run holds: a few runs' worth, then stale entries (batches that were new each run) go) */
		if (res_ledger.size() > 8 * res_peak) res_ledger.clear();
		if (res_promos.size() > 8 * res_peak) res_promos.clear();
		if (res_graph_runs.size() > 8 * res_peak) res_graph_runs.clear();
		run = ++res_graph_runs[s.g];
		for (size_t i = 0; i < nin; i++) note(ins[i], 1);
		for (size_t i = 0; i < nout; i++) note(outs[i], 2);   /* (a destination is read back: its crossing is the other way) */
	}
	for (const auto &f : flagged) {   /* (the room the project gives it, asked without the ledger's lock: it takes the project's) */
		std::shared_ptr<ResCharges> ctr;
		const uint64_t room = project_promote_room(s.g, s.target, &ctr);
		std::lock_guard<std::mutex> l(res_mu);
		for (ResPromo &q : res_promos) if (q.id == f.first && q.p == f.second && q.ctx == s.ctx && !q.ctr) { q.r.room = room; q.ctr = ctr; }
	}
}
/* what computes on a device by name (sk_device_kind; 0: not known): a plugin's CPU device has the DLPack type of its own devices, its memory is the host's */
static uint32_t device_kind_of_name(const std::string &name)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds;
		size_t n = 0;
		if (r->b.devices && backend_devices(r, &ds, &n) == SK_OK)
			for (size_t k = 0; k < n; k++) if (name == ds[k].name) return ds[k].struct_size >= offsetof(sk_backend_device, kind) + sizeof ds[k].kind ? ds[k].kind : 0;
	}
	return 0;
}
uint32_t device_flags_of_name(const std::string &name)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds;
		size_t n = 0;
		if (r->b.devices && backend_devices(r, &ds, &n) == SK_OK)
			for (size_t k = 0; k < n; k++) if (name == ds[k].name) return ds[k].struct_size >= offsetof(sk_backend_device, flags) + sizeof ds[k].flags ? ds[k].flags : 0;
	}
	return 0;
}
bool device_of_name(const std::string &name, DLDevice *out)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds;
		size_t n = 0;
		if (r->b.devices && backend_devices(r, &ds, &n) == SK_OK)
			for (size_t k = 0; k < n; k++) if (name == ds[k].name) { *out = DLDevice{ (DLDeviceType)ds[k].dlpack_device_type, ds[k].dlpack_device_id }; return true; }
	}
	return false;
}
/* the owner is about to make the tensor of this token resident: the stages' own device copies of it are let go first, so that the memory the device copy takes is theirs again (the
 * backend keeps freed device memory to hand out again: freed after, the card would hold both) */
extern "C" SK_API void sk_residency_prepare(uint64_t token)
{
	const void *host = nullptr;
	{
		std::lock_guard<std::mutex> l(res_mu);
		auto it = res_token_host.find(token);
		if (it != res_token_host.end()) host = it->second;
	}
	if (host) placement_release_input_copies(host);
}
extern "C" SK_API void *sk_residency_charge(uint64_t token, const void *key)
{
	std::shared_ptr<ResCharges> list;
	uint64_t bytes;
	{
		std::lock_guard<std::mutex> l(res_mu);
		auto it = res_tokens.find(token);
		if (it == res_tokens.end()) return nullptr;
		list = it->second.first;
		bytes = it->second.second;
		res_tokens.erase(it);
		res_token_host.erase(token);
	}
	if (!list) return nullptr;   /* (no budget: nothing is charged) */
	auto *c = new std::shared_ptr<ResCharge>(new ResCharge{ bytes, key });
	std::lock_guard<std::mutex> l(list->mu);
	list->v.push_back(*c);
	return c;
}
std::mutex res_lists_mu;
std::vector<std::weak_ptr<ResCharges>> res_lists;
void residency_register_list(const std::shared_ptr<ResCharges> &l) { std::lock_guard<std::mutex> g(res_lists_mu); res_lists.push_back(l); }
extern "C" SK_API size_t sk_residency_giveback(const void **keys, size_t cap)
{
	size_t n = 0;
	std::lock_guard<std::mutex> g(res_lists_mu);
	for (size_t i = 0; i < res_lists.size();) {
		auto l = res_lists[i].lock();
		if (!l) { res_lists.erase(res_lists.begin() + (long)i); continue; }
		std::lock_guard<std::mutex> ll(l->mu);
		for (auto &w : l->v) if (auto c = w.lock()) if (c->alive && c->give_back.exchange(false) && n < cap) keys[n++] = c->key;
		i++;
	}
	return n;
}
extern "C" SK_API void sk_residency_release(void *charge)
{
	auto *c = (std::shared_ptr<ResCharge> *)charge;
	if (!c) return;
	(*c)->alive = false;   /* (one atomic store: the storage is being freed, on any thread) */
	delete c;
}
/* the owner of the tensors with this identity let them go (its Buffer was freed): nothing the ledger noted of them is kept, whatever is made of the memory next */
/* a tensor made resident was taken back to the host because the owner's code asked for host memory (an operator): a tensor used by plans and by such code in turn must
 * not cross in both directions at every step. The host tensor `t` (its new place) goes on as one already declined `times` times: its next offer is 2, 4, 8 ... runs off */
extern "C" SK_API void sk_residency_declined(const DLManagedTensorVersioned *t, int times)
{
	const uint64_t id = residency_identity(t);
	if (!id || !t->dl_tensor.data) return;
	std::lock_guard<std::mutex> l(res_mu);
	ResEntry &e = res_ledger[id][(uintptr_t)t->dl_tensor.data];
	e.offers = std::max(0, std::min(times, 10));
	e.carry = true;
	e.streak = 1 - (1 << e.offers);
}

extern "C" SK_API void sk_residency_forget(uint64_t identity)
{
	std::lock_guard<std::mutex> l(res_mu);
	res_ledger.erase(identity);
	res_promos.erase(std::remove_if(res_promos.begin(), res_promos.end(), [&](const ResPromo &q) { return q.id == identity; }), res_promos.end());
}
extern "C" SK_API size_t sk_residency_take(sk_context *ctx, const DLManagedTensorVersioned *const *tensors, size_t n, sk_residency *out)
{
	size_t got = 0;
	std::lock_guard<std::mutex> l(res_mu);
	if (res_tokens.size() > 8 * n + 64) { res_tokens.clear(); res_token_host.clear(); }   /* (tokens nobody charged) */
	for (size_t i = 0; i < n; i++) {
		out[i] = sk_residency{ DLDevice{ (DLDeviceType)0, 0 }, 0, 0, 0, 0 };
		if (!tensors[i] || res_promos.empty()) continue;
		const uint64_t id = residency_identity(tensors[i]);
		const uintptr_t p = (uintptr_t)tensors[i]->dl_tensor.data;
		for (size_t k = 0; k < res_promos.size(); k++)
			if (id && res_promos[k].id == id && res_promos[k].p == p && res_promos[k].ctx == ctx) {
				out[i] = res_promos[k].r;
				{ out[i].token = res_next_token++; res_tokens[out[i].token] = { res_promos[k].ctr, res_promos[k].r.bytes }; res_token_host[out[i].token] = (const void *)p; }   /* (a project with no budget has no count to charge: the token still says which memory) */
				{   /* (the owner decides together for all it is offered whether the copies are worth it, and says nothing when they are not: the next offer of this tensor is 2, 4, 8 ... runs off, not the next run's) */
					auto li = res_ledger.find(id);
					if (li != res_ledger.end()) { auto ei = li->second.find(p); if (ei != li->second.end()) { ResEntry &e = ei->second; if (e.offers < 10) e.offers++; e.streak = 1 - (1 << e.offers); } }
				}
				res_promos.erase(res_promos.begin() + (long)k); got++; break;
			}
	}
	return got;
}

sk_status run_sync(RunPrep &rp, DLManagedTensorVersioned **dst, DLManagedTensorVersioned **outs, bool *wrote)
{
	Compiled *c = rp.c.get();
	uint32_t nc = c->prog->p.noutputs;
	auto t0 = std::chrono::steady_clock::now();
	bool builtin = c->be->b.run == reference_backend.run;
	sk_status st;

	/* the reference backend makes fresh results; libskein copies them into the destinations (with the names of the outputs) */
	*wrote = dst && !builtin;
	for (uint32_t i = 0; i < nc; i++) outs[i] = *wrote ? dst[i] : nullptr;
	if (!nc) return SK_OK;
	/* (round 103) a run that fails leaves no results: its destinations stay the caller's (they were handed back as its results, and a pipeline
	 * call freed a piece's row views of its destination twice: a crash for an error) */
	auto failed = [&](sk_status s) { for (uint32_t i = 0; i < nc; i++) if (*wrote) outs[i] = nullptr; *wrote = false; return s; };
	clear_error();
	/* (round 97) an input on a device other than the plan's: copied to host memory for this run (the backend uploads it), as the placement moves
	 * tensors between devices; counted for explain(). Such a run is not deferred: the copies live until it returns. They stand in rp.ins for the run
	 * only: on return rp.ins holds the caller's tensors again. Before, it kept the freed copies, and the job's result for an output that is an input
	 * was a view of a freed tensor (job_finish(): control.phpt's intermittent segfault in view_of(), its parts run on a device other than their
	 * inputs' when the GPU was short of memory; without the crash, the result read freed memory) */
	std::vector<DLManagedTensorVersioned *> moved;
	struct FreeMoved {
		std::vector<DLManagedTensorVersioned *> &v;
		std::vector<const DLManagedTensorVersioned *> &ins, orig;
		~FreeMoved() { if (!v.empty()) ins = orig; for (auto *m : v) m->deleter(m); }
	} free_moved{ moved, rp.ins, {} };
	if (!builtin && c->dev_type >= 0)
		for (const DLManagedTensorVersioned *&in : rp.ins) {
			if (!in || device_is_host(in->dl_tensor.device) || (in->dl_tensor.device.device_type == c->dev_type && in->dl_tensor.device.device_id == c->dev_id)) continue;
			if (moved.empty()) free_moved.orig = rp.ins;
			DLManagedTensorVersioned *h = nullptr;
			if (sk_transfer(nullptr, in, "cpu", &h) != SK_OK) return failed(last_status());
			moved.push_back(h);
			in = h;
			uint64_t n = 1;
			for (int d = 0; d < h->dl_tensor.ndim; d++) n *= (uint64_t)h->dl_tensor.shape[d];
			AutoCopies &a = auto_copies();
			a.between_devices++;
			a.between_devices_bytes += n * h->dl_tensor.dtype.bits / 8;
		}
	if (!moved.empty()) rp.defer = false;
	auto tr = std::chrono::steady_clock::now();
	RunGraph rg(rp.g);
	if (c->front) {   /* round 67: the rows the run looks up, from the tables in host memory */
		if ((st = lookup_front_prepare(c->front, rp.params.data(), rp.ins.data(), rp.b->scalars.data(), rp.fr)) != SK_OK) return failed(st);
		st = c->be->b.run(c->be->b.state, c->plan, rp.fr->params.data(), rp.fr->ins.data(), rp.fr->scalars.data(), outs);
		rp.fr.reset();
	} else if (rp.defer && c->be->b.struct_size >= offsetof(sk_backend, run_deferred) + sizeof(c->be->b.run_deferred) && c->be->b.run_deferred)
		st = c->be->b.run_deferred(c->be->b.state, c->plan, rp.params.data(), rp.ins.data(), rp.b->scalars.data(), outs);
	else
	st = c->be->b.run(c->be->b.state, c->plan, rp.params.data(), rp.ins.data(), rp.b->scalars.data(), outs);
	if (st == SK_OK) { c->runs++; if (!rp.defer) c->run_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tr).count(); }   /* (a deferred run's time is not its work's) */
	if (st == SK_OK && c->be == &placer_rec && !c->keep_checked.exchange(true) && !c->front && placement_holds_nothing(c->plan)) {
		/* (a placed plan is made at its first run: only now is known whether it holds device memory. One that holds none, and only a recipe's own
		 * small constants of captured tensors (a scalar), is kept like an unplaced one) */
		const uint64_t cap = captured_bytes(rp.params);
		if (cap <= KEEP_CAPTURED) {
			std::lock_guard<std::mutex> g(rp.ctx->plans->mu);
			rp.ctx->plans->hold(rp.c, cap);
		}
	}
	if (st == SK_OK && !builtin && c->dev_type >= 0) {
		const DLDevice dev{ (DLDeviceType)c->dev_type, c->dev_id };
		if (moved.empty() && !device_is_host(dev))
			residency_note({ rp.ctx, rp.g, c, c->runs.load(), dev, c->be->name + ":" + device_name_of(dev) },
			             rp.ins.data(), rp.ins.size(), *wrote ? dst : nullptr, *wrote ? nc : 0);
	}
	if (st == SK_E_UNSUPPORTED && !builtin) {
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "run: backend '%s' does not run this (%s); the reference backend instead\n", c->be->name.c_str(), last_error()->message);
		/* (compiler 4) the reference backend computes in host memory, every value in 8 bytes an element (16 complex): an input in device memory it
		 * reads through a copy the placement never counted. A decode step of 20 slots handed back on ggml-cuda copied every layer's slot pools to
		 * host memory (14 GB at 1,024 positions, over the 40 GB cap at 10,240: killed). A run whose device inputs, and results as large, do not fit
		 * the host memory left is not handed back: it fails with the backend's reason. (Its destinations in device memory are written through
		 * their backend's copy, a whole tensor's: the optimizers' states on ggml are; a part of one, the 20 slots' pieces, was not, which the plugin
		 * now runs itself) */
		{
			std::string why;
			uint64_t dev = 0;
			for (const DLManagedTensorVersioned *in : rp.ins) {
				if (!in || device_is_host(in->dl_tensor.device)) continue;
				uint64_t n = 1;
				for (int d = 0; d < in->dl_tensor.ndim; d++) n *= (uint64_t)in->dl_tensor.shape[d];
				dev += n * (in->dl_tensor.dtype.code == kDLComplex ? 16 : 8);
			}
			const uint64_t left = dev ? host_memory_left(false) : 0;
			if (why.empty() && dev && 2 * dev > left) {   /* (its inputs' copies, and results as large: a state written in place) */
				char b[200];
				snprintf(b, sizeof b, "the reference backend would hold its device inputs in host memory, %.2f GB, and as much for its results; %.2f GB is left", dev / 1e9, left / 1e9);
				why = b;
			}
			if (!why.empty()) {
				const std::string m = last_error()->message;
				return failed(fail(SK_E_UNSUPPORTED, "%s (not run on the reference backend instead: %s)", m.c_str(), why.c_str()));
			}
		}
		for (uint32_t i = 0; i < nc; i++) outs[i] = nullptr;
		*wrote = false;
		clear_error();
		st = run_reference(rp, outs);
	}
	if (st != SK_OK) {
		if (last_status() == SK_OK) fail(st, "Backend '%s' failed to run the graph", c->be->name.c_str());
		if (st == SK_E_OUT_OF_MEMORY && !builtin) {   /* (memory round) the device ran out of memory in the run (a result, the graph's values grown): a refusal, as at compile */
			std::string m = last_error()->message;
			fail(SK_E_DOES_NOT_FIT, "The program does not fit the devices as they are now: %s", m.c_str());
			return failed(SK_E_DOES_NOT_FIT);
		}
		return failed(st);
	}
	{
		uint64_t d = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
		uint32_t n = rp.b->nruns.load();
		if (n < 2 && getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: run %u on %s %.2f s\n", n + 1, c->be->name.c_str(), (double)d / 1e9);
		rp.b->avg_ns = n ? (rp.b->avg_ns.load() * 3 + d) / 4 : d;
		rp.b->nruns = n + 1;
	}
	return SK_OK;
}

/* ---- copies and views ---- */

struct ViewHolder {
	DLManagedTensorVersioned m;
	int64_t shape[MAX_NDIM], strides[MAX_NDIM];
	void (*release)(void *);
	void *ctx;
};

static void view_deleter(DLManagedTensorVersioned *m)
{
	ViewHolder *h = (ViewHolder *)m->manager_ctx;

	if (h->release) h->release(h->ctx);
	delete h;
}

DLManagedTensorVersioned *view_of(const DLManagedTensorVersioned *t, void (*rel)(void *), void *ctx)
{
	ViewHolder *h = new ViewHolder;
	const DLTensor &s = t->dl_tensor;

	memset(&h->m, 0, sizeof h->m);
	h->m.version.major = DLPACK_MAJOR_VERSION;
	h->m.version.minor = DLPACK_MINOR_VERSION;
	h->m.manager_ctx = h;
	h->m.deleter = view_deleter;
	h->m.flags = t->flags;
	h->m.dl_tensor = s;
	for (int i = 0; i < s.ndim; i++) {
		h->shape[i] = s.shape[i];
		if (s.strides) h->strides[i] = s.strides[i];
	}
	if (!s.strides) {
		int64_t acc = 1;
		for (int i = s.ndim - 1; i >= 0; i--) { h->strides[i] = acc; acc *= s.shape[i] ? s.shape[i] : 1; }
	}
	h->m.dl_tensor.shape = h->shape;
	h->m.dl_tensor.strides = h->strides;
	h->release = rel;
	h->ctx = ctx;
	return &h->m;
}

struct Shared { DLManagedTensorVersioned *t; std::atomic<int> rc; };
static void shared_release(void *p)
{
	Shared *s = (Shared *)p;
	if (s->rc.fetch_sub(1) == 1) { if (s->t->deleter) s->t->deleter(s->t); delete s; }
}

/* uses > 1: t (handed over) is shared by `uses` views; the views are appended to `views` */
DLManagedTensorVersioned *shared_view(DLManagedTensorVersioned *t, int uses, std::vector<DLManagedTensorVersioned *> &views)
{
	if (uses <= 1) { views.push_back(t); return t; }
	Shared *s = new Shared{ t, { uses } };
	for (int i = 0; i < uses; i++) views.push_back(view_of(t, shared_release, s));
	return views.back();
}

static int64_t elements(const DLTensor &t) { int64_t n = 1; for (int i = 0; i < t.ndim; i++) n *= t.shape[i]; return n; }

static void strides_of(const DLTensor &t, int64_t *st)
{
	int64_t acc = 1;
	for (int i = t.ndim - 1; i >= 0; i--) { st[i] = t.strides ? t.strides[i] : acc; acc *= t.shape[i] ? t.shape[i] : 1; }
}

/* the bytes a tensor spans [lo, hi) */
static void span(const DLTensor &t, size_t es, const uint8_t **lo, const uint8_t **hi)
{
	int64_t st[MAX_NDIM], a = 0, b = 0;
	const uint8_t *base = (const uint8_t *)t.data + t.byte_offset;

	strides_of(t, st);
	for (int i = 0; i < t.ndim; i++) {
		if (t.shape[i] == 0) { *lo = *hi = base; return; }
		if (st[i] < 0) a += st[i] * (t.shape[i] - 1); else b += st[i] * (t.shape[i] - 1);
	}
	*lo = base + a * (int64_t)es;
	*hi = base + (b + 1) * (int64_t)es;
}

sk_status copy_host(DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src, const char *what)
{
	Type dt, st;
	const DLTensor &d = dst->dl_tensor, &s = src->dl_tensor;
	int64_t n, ds[MAX_NDIM], ss[MAX_NDIM], idx[MAX_NDIM] = {0}, doff = 0, soff = 0;
	size_t es;
	std::vector<uint8_t> tmp;
	const uint8_t *sp;
	uint8_t *dp;
	bool dcont = true, scont = true;

	if (!type_of_tensor(dst, &dt) || !type_of_tensor(src, &st)) return fail(SK_E_TYPE, "%s: a dtype libskein does not support", what);
	if (dt.dtype != st.dtype) return fail(SK_E_VALUE, "%s is %s, but the tensor to write it to is %s", what, dtname(st.dtype), dtname(dt.dtype));
	if (dt.ndim != st.ndim) goto shape;
	for (int i = 0; i < dt.ndim; i++) if (dt.dims[i] != st.dims[i]) goto shape;
	if (dst->flags & DLPACK_FLAG_BITMASK_READ_ONLY) return fail(SK_E_STATE, "%s cannot be written: the buffer of the tensor is read-only", what);
	if (!device_is_host(d.device) || !device_is_host(s.device)) return fail(SK_E_UNSUPPORTED, "%s: the tensors are not on host memory (this backend cannot compute into device memory)", what);
	if (is_packed(dt.dtype)) return fail(SK_E_UNSUPPORTED, "%s: packed %s tensors cannot be written by computeInto()", what, dtname(dt.dtype));
	es = desc(dt.dtype).size;
	n = elements(d);
	if (n == 0) return SK_OK;
	strides_of(d, ds);
	strides_of(s, ss);
	{
		int64_t da = 1, sa = 1;
		for (int i = d.ndim - 1; i >= 0; i--) {
			if (d.shape[i] > 1 && ds[i] != da) dcont = false;
			if (s.shape[i] > 1 && ss[i] != sa) scont = false;
			da *= d.shape[i] ? d.shape[i] : 1;
			sa *= s.shape[i] ? s.shape[i] : 1;
		}
	}
	sp = (const uint8_t *)s.data + s.byte_offset;
	dp = (uint8_t *)d.data + d.byte_offset;
	{   /* overlapping memory: read src first */
		const uint8_t *s0, *s1, *d0, *d1;

		span(s, es, &s0, &s1);
		span(d, es, &d0, &d1);
		if (s0 < d1 && d0 < s1 && !(dcont && scont && sp == dp)) {
			tmp.resize((size_t)n * es);
			if (scont) memcpy(tmp.data(), sp, (size_t)n * es);
			else {
				int64_t i2[MAX_NDIM] = {0}, o = 0;
				for (int64_t k = 0; k < n; k++) {
					memcpy(tmp.data() + k * es, sp + o * (int64_t)es, es);
					for (int a = s.ndim - 1; a >= 0; a--) { o += ss[a]; if (++i2[a] < s.shape[a]) break; o -= ss[a] * s.shape[a]; i2[a] = 0; }
				}
			}
			sp = tmp.data();
			scont = true;
			if (dcont) { memmove(dp, sp, (size_t)n * es); return SK_OK; }
		}
	}
	if (dcont && scont) { if (dp != sp) memcpy(dp, sp, (size_t)n * es); return SK_OK; }
	for (int64_t k = 0; k < n; k++) {
		memcpy(dp + doff * (int64_t)es, sp + (scont ? k : soff) * (int64_t)es, es);
		for (int a = d.ndim - 1; a >= 0; a--) {
			doff += ds[a];
			if (!scont) soff += ss[a];
			if (++idx[a] < d.shape[a]) break;
			doff -= ds[a] * d.shape[a];
			if (!scont) soff -= ss[a] * s.shape[a];
			idx[a] = 0;
		}
	}
	return SK_OK;
shape: {
		char a[96], b[96];

		shape_fmt(a, sizeof a, st.dims, st.ndim);
		shape_fmt(b, sizeof b, dt.dims, dt.ndim);
		return fail(SK_E_VALUE, "%s has shape %s, but the tensor to write it to has shape %s", what, a, b);
	}
}

sk_status copy_any(sk_context *ctx, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src, const char *what)
{
	(void)ctx;
	if (device_is_host(dst->dl_tensor.device) && device_is_host(src->dl_tensor.device)) return copy_host(dst, src, what);
	{   /* the same dtype and shape before a backend copies (a backend copied the bytes of a smaller tensor into a larger one: round 37) */
		Type dt, st;
		bool same = type_of_tensor(dst, &dt) && type_of_tensor(src, &st) && dt.dtype == st.dtype && dt.ndim == st.ndim;
		for (int i = 0; same && i < dt.ndim; i++) same = dt.dims[i] == st.dims[i];
		if (!same) return copy_host(dst, src, what);   /* (says how they differ) */
	}
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		sk_status st;

		if (!r->b.copy) continue;
		if (!(device_is_host(dst->dl_tensor.device) || backend_lists(r, &dst->dl_tensor.device))) continue;
		if (!(device_is_host(src->dl_tensor.device) || backend_lists(r, &src->dl_tensor.device))) continue;
		clear_error();
		st = r->b.copy(r->b.state, dst, src);
		if (st == SK_OK) return SK_OK;
		if (st != SK_E_UNSUPPORTED) {
			if (last_status() == SK_OK) fail(st, "%s: the copy failed", what);
			return st;
		}
	}
	if (!device_is_host(dst->dl_tensor.device) && !device_is_host(src->dl_tensor.device)) {   /* between two backends' devices: through host memory */
		DLManagedTensorVersioned *h = nullptr;
		clear_error();
		if (sk_transfer(nullptr, src, "cpu", &h) == SK_OK) {
			sk_status st = copy_any(ctx, dst, h, what);
			h->deleter(h);
			return st;
		}
	}
	return copy_host(dst, src, what);   /* says why it cannot */
}

} // namespace sk

using namespace sk;

/* ---- the graph object ---- */

void sk_graph::views()
{
	outs_view.clear();
	ins_view.clear();
	for (size_t i = 0; i < outs.size(); i++) outs_view.push_back({ out_names[i].c_str(), outs[i] });
	for (size_t i = 0; i < ins.size(); i++) ins_view.push_back({ in_names[i].c_str(), ins[i] });
}

static bool discover(sk_graph *g)
{
	Dfs d;
	std::map<std::string, sk_expr *> names;

	for (sk_expr *o : g->outs) d.visit(o);
	for (sk_expr *x : d.order) {
		if (x->op != SKOP_INPUT) continue;
		auto it = names.find(x->name);
		if (it != names.end()) {
			if (it->second != x) { fail(SK_E_VALUE, "Two different inputs are named '%s': name them apart (new Input('left', ...), a layer's input: new Linear(8, 4, input: 'left')), or pass one Input to both to share it", x->name); return false; }
			continue;
		}
		names[x->name] = x;
		g->in_names.push_back(x->name);
		g->ins.push_back(retain(x));
	}
	return true;
}

static sk_graph *graph_new(sk_context *ctx)
{
	sk_graph *g = new sk_graph;
	g->ctx = ctx;
	sk_context_retain(ctx);
	return g;
}

static sk_graph *graph_copy(const sk_graph *g, bool with_outputs)
{
	sk_graph *n = graph_new(g->ctx);

	if (with_outputs) {
		n->out_names = g->out_names;
		for (sk_expr *o : g->outs) n->outs.push_back(retain(o));
		n->in_names = g->in_names;
		for (sk_expr *o : g->ins) n->ins.push_back(retain(o));
	}
	n->backend = g->backend;
	n->where_named = g->where_named;
	n->default_soft = g->default_soft;
	n->default_dev = g->default_dev;
	n->default_cpu = g->default_cpu;
	n->default_stage = g->default_stage;
	n->options = g->options;
	n->opt_key = g->opt_key;
	n->dims = g->dims;
	n->metadata = g->metadata;
	if ((n->project = g->project)) sk_project_retain(n->project);
	n->proj_name = g->proj_name;
	n->proj_rank = g->proj_rank;
	{   /* the settings as they are now: the copy is configured on its own from here on */
		std::lock_guard<std::mutex> l(g->config->mu);
		n->config->kv = g->config->kv;
		n->config->stage = g->config->stage;
	}
	return n;
}

namespace sk {

/* a copy of g (backend, options, dimensions) with other outputs (their references are taken); NULL after fail() */
sk_graph *graph_with_outputs(const sk_graph *g, std::vector<std::string> names, std::vector<sk_expr *> outs)
{
	sk_graph *n = graph_copy(g, false);

	n->out_names = std::move(names);
	n->outs = std::move(outs);
	if (!discover(n)) { sk_graph_release(n); return nullptr; }
	n->views();
	return n;
}

/* A placed graph whose rows are batched as a pipeline: its placement's stages, each a graph of its own over the graph's expressions (run.cpp runs
 * them, each with its own queue). A stage's graph computes the requested outputs made in that stage and the values later stages read; a value of an
 * earlier stage whose rows are the batch comes in as an input "#<step>" (its batch axis named batch), a value the rows share is computed again where
 * it is read (it depends on no row). A slot pool written in one stage and read in another, or a stage's graph whose rows are not independent:
 * no pipeline (pl.why), the placement runs as it did, its stages one after another. */
bool pipeline_split(sk_graph *g, const sk_binding *inputs, size_t n, Pipeline &pl)
{
	RunGraph rg(g);
	const BatchInfo &bi = batch_info(g);
	std::vector<uint32_t> req;
	for (uint32_t i = 0; i < g->outs.size(); i++) req.push_back(i);
	std::unique_ptr<Bound> &slot = g->cache[req];
	const int q8l = quantised_level(g), acl = autocast_level(g);
	if (!slot || slot->q8_level != q8l || slot->autocast != acl) {
		std::vector<sk_dim_range> ranges;
		for (const DimBound &d : g->dims) ranges.push_back({ d.name.c_str(), d.min, d.typical, d.max });
		hits_clear(g);
		slot.reset(bound_graph(g->outs, ranges, q8l, acl));
		if (!slot) { g->cache.erase(req); return false; }
	}
	Bound *b = slot.get();
	std::vector<std::string> opts = graph_options(g);
	opts.push_back("__backend=\"" + g->backend + "\"");
	std::shared_ptr<Compiled> c = plan_for(g->ctx, b, &placer_rec, g->opt_key + g->backend, opts, nullptr, "", g);
	if (!c) return false;
	/* planned for one row of one token (the decode step a pipeline is for: the same plan whatever the first call is, and placement() for such inputs
	 * says where the states go), unless the graph has bounds: the symbolic dimensions of the inputs as 1 (shapes only: never read) */
	std::vector<const DLManagedTensorVersioned *> ins(b->names.size(), nullptr);
	std::vector<DLManagedTensorVersioned *> shapes;
	for (size_t k = 0; k < n; k++)
		for (size_t i = 0; i < b->names.size(); i++) {
			if (!inputs[k].name || b->names[i] != inputs[k].name || inputs[k].value.kind != SK_OPERAND_TENSOR) continue;
			const sk_step &is = b->prog->steps[b->in_step[i]];
			ins[i] = inputs[k].value.u.tensor;
			if (!g->dims.empty()) continue;
			DLManagedTensorVersioned *v = nullptr;
			for (int a = 0; a < is.ndim && a < ins[i]->dl_tensor.ndim; a++) if (is.dims[a] < 0) { if (!v) v = view_of(ins[i], nullptr, nullptr); v->dl_tensor.shape[a] = 1; }
			if (v) { shapes.push_back(v); ins[i] = v; }
		}
	std::vector<int32_t> step_stage;
	std::vector<SplitStage> ss;
	sk_status pst = placement_split(c->plan, ins.data(), step_stage, ss);
	std::vector<std::vector<int64_t>> sizes(ins.size());   /* (what placement() of g reports once its stages run: this plan at these sizes) */
	std::vector<DLDataType> at_dt(ins.size(), DLDataType{ 0, 0, 0 });
	for (size_t i = 0; i < ins.size(); i++) if (ins[i]) { sizes[i].assign(ins[i]->dl_tensor.shape, ins[i]->dl_tensor.shape + ins[i]->dl_tensor.ndim); at_dt[i] = ins[i]->dl_tensor.dtype; }
	for (DLManagedTensorVersioned *v : shapes) v->deleter(v);
	if (pst != SK_OK) {
		pl.why = std::string("the placement: ") + last_error()->message;
		clear_error();
		return true;
	}
	if (ss.empty()) { pl.why = "no stage"; return true; }
	const Prog *P = b->prog.get();
	std::unordered_map<const sk_expr *, int> stage_of;
	for (uint32_t i = 0; i < P->p.nsteps; i++) if (P->steps[i].kind == SK_STEP_OP && step_stage[i] >= 0) stage_of[P->step_expr[i]] = step_stage[i];
	for (uint32_t i = 0; i < P->p.nsteps; i++)   /* (the results of a node of several: its stage) */
		if (P->steps[i].kind == SK_STEP_OP && P->steps[i].op == SKOP_RESULT && stage_of.count(P->step_expr[P->steps[i].operands[0]])) stage_of[P->step_expr[i]] = stage_of[P->step_expr[P->steps[i].operands[0]]];
	std::unordered_map<const sk_expr *, int32_t> step_of;
	for (uint32_t i = 0; i < P->p.nsteps; i++) step_of[P->step_expr[i]] = (int32_t)i;
	auto stage = [&](const sk_expr *x) { auto it = stage_of.find(x); return it == stage_of.end() ? -1 : it->second; };
	auto axis = [&](const sk_expr *x) { auto it = bi.axis.find(x); return it == bi.axis.end() ? -1 : it->second; };
	const int S = (int)ss.size();
	std::vector<std::set<const sk_expr *>> needed(S);   /* per stage: its values that later stages read */
	std::vector<sk_graph *> made(S, nullptr);
	auto give_up = [&](const std::string &why) { for (sk_graph *m : made) if (m) sk_graph_release(m); pl.why = why; return true; };
	sk_context *ctx = g->ctx;
	for (int s = S - 1; s >= 0; s--) {
		std::vector<sk_expr *> roots;
		std::vector<std::string> names;
		for (size_t k = 0; k < g->outs.size(); k++) {
			int t = stage(g->outs[k]);
			if (t == s || (t < 0 && s == S - 1)) { roots.push_back(g->outs[k]); names.push_back(g->out_names[k]); }
		}
		for (const sk_expr *x : needed[s]) { roots.push_back(const_cast<sk_expr *>(x)); names.push_back("#" + std::to_string(step_of.at(x))); }
		if (roots.empty()) continue;   /* (a stage of nothing a later one reads, e.g. a weight's cast: whoever reads it computes it) */
		/* what the stage reads of earlier stages: values whose rows are the batch (placeholders), the rest computed again */
		std::map<const sk_expr *, sk_expr *> repl;
		std::vector<sk_expr *> holders;
		std::set<const sk_expr *> seen;
		std::vector<const sk_expr *> st(roots.begin(), roots.end());
		std::string bad;
		while (!st.empty() && bad.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (!seen.insert(x).second) continue;
			for (uint32_t j = 0; j < x->n; j++) {
				const sk_expr *o = x->in[j];
				int t = stage(o), a = axis(o);
				if (t > s) { bad = "a value of a later stage is read"; break; }
				if (t >= 0 && t < s && a == BATCH_POOL) { bad = "a slot pool is written in one stage and read in another"; break; }
				if (t >= 0 && t < s && a >= 0 && o->t.dtype != SK_BOOL && o->t.dtype != SK_Q8_1) {   /* (a Bool or a Q8_1 activation is computed again: placement.cpp, recomputed()) */
					if (!repl.count(o)) {
						needed[t].insert(o);
						sk_dim dims[SK_MAX_NDIM];
						for (int d = 0; d < o->t.ndim && d < SK_MAX_NDIM; d++) dims[d] = sk_dim{ o->t.dims[d] < 0 || d == a ? -1 : o->t.dims[d], nullptr, d == a ? "batch" : nullptr };
						std::string nm = "#" + std::to_string(step_of.at(o));
						sk_expr *h = nullptr;
						if (o->t.ndim < 0 || sk_input(ctx, nm.c_str(), (sk_dtype)o->t.dtype, o->t.ndim, dims, &h) != SK_OK) { clear_error(); bad = "a hand-over of unknown type"; break; }
						holders.push_back(h);
						repl[o] = h;
						auto lr = pl.last_reader.find(nm);
						if (lr == pl.last_reader.end() || (int)lr->second < s) pl.last_reader[nm] = (size_t)s;
					}
					continue;
				}
				st.push_back(o);
			}
		}
		if (!bad.empty()) { for (sk_expr *h : holders) release(h); return give_up(bad); }
		std::vector<sk_expr *> res;
		bool ok = substitute(ctx, nullptr, 0, roots, res, nullptr, nullptr, &repl);
		for (sk_expr *h : holders) release(h);
		if (!ok) { std::string w = last_error()->message; clear_error(); return give_up("the stage's expressions: " + w); }
		sk_graph *sg = graph_with_outputs(g, names, res);
		if (!sg) { std::string w = last_error()->message; clear_error(); return give_up("the stage's graph: " + w); }
		sg->backend = ss[s].backend;
		sg->options = ss[s].options;
		for (const std::string &o : project_policy(g)) sg->options.push_back(o);   /* (its project's settings, then the graph's own) */
		for (const std::string &o : g->options) { std::string k = o.substr(0, o.find('=')); if (is_policy_key(k) || k == "require_kernels") sg->options.push_back(o); }
		if (ss[s].backend == "ggml") sg->options.push_back("host_results=true");   /* (its results are handed on through host memory, read by the device's own worker) */
		sg->opt_key.clear();
		for (const std::string &o : sg->options) { sg->opt_key.append(o); sg->opt_key.push_back(0); }
		sg->config = g->config;
		sg->views();
		const BatchInfo &sbi = batch_info(sg);
		made[s] = sg;
		if (!sbi.ok) return give_up("stage " + std::to_string(s) + ": " + sbi.reason);
	}
	std::vector<size_t> at(S, 0);   /* the stages that compute something, numbered again */
	for (int s = 0; s < S; s++) if (made[s]) { at[s] = pl.st.size(); made[s]->stage = (int)pl.st.size(); pl.st.push_back(PStage{ made[s], true, ss[s].device }); }
	for (auto &lr : pl.last_reader) lr.second = at[lr.second];
	if (pl.st.empty()) { pl.why = "no stage computes anything"; return true; }
	/* (backlog sprint) g's runs go through its stages' graphs, which are not placed: nothing recorded the placement they use, and placement() of g
	 * with no inputs planned the program afresh at unknown sizes (reference:cpu, while the stages ran on ggml-cuda:0) */
	g->pipe_at = std::move(sizes);
	g->pipe_dt = std::move(at_dt);
	g->last_placed.reset();
	return true;
}

}

extern "C" {

/* (cleanup 8d) the numerics a graph of the setting `numerics` runs with on a device, as numerics_for() resolves them there (the one owner) */
SK_API sk_status sk_numerics_resolved(const char *numerics, const char *prefer, const char *target, const char **out)
{
	const std::string v = numerics ? numerics : "";
	const int32_t num = v == "exact" ? SK_NUMERICS_EXACT : v == "llama.cpp" ? SK_NUMERICS_LLAMACPP : v == "auto" ? SK_NUMERICS_AUTO : v == "mixed" ? SK_NUMERICS_MIXED : -1;
	if (num < 0) return fail(SK_E_VALUE, "numerics is 'exact', 'llama.cpp', 'mixed' or 'auto', not '%s'", v.c_str());
	sk_prefer pr = SK_PREFER_DEFAULT;
	if (prefer && *prefer && sk_prefer_parse(prefer, &pr) != SK_OK) return SK_E_VALUE;
	const std::string t = target ? target : "";
	const size_t c = t.find(':');
	BackendRec *be = backend_find(t.substr(0, c).c_str());
	if (!be) return fail(SK_E_VALUE, "No backend '%s' (a target is \"backend:device\")", t.substr(0, c).c_str());
	const std::string dev = c == std::string::npos ? "" : t.substr(c + 1);
	if (!dev.empty() && be->b.devices) {
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (backend_devices(be, &ds, &n) != SK_OK || device_index(be, ds, n, dev) < 0) { clear_error(); return fail(SK_E_VALUE, "No device '%s' of the backend '%s'", dev.c_str(), be->name.c_str()); }
	}
	*out = numerics_name(numerics_for(num, pr, be, dev));
	return SK_OK;
}

SK_API sk_status sk_graph_create(sk_context *ctx, const sk_named_expr *outputs, size_t noutputs, sk_expr *const *inputs, size_t ninputs, sk_graph **out)
{
	sk_graph *g;

	if (!ctx || (noutputs && !outputs) || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_create(): NULL argument");
	g = graph_new(ctx);
	for (size_t i = 0; i < noutputs; i++) {
		if (!outputs[i].expr || !outputs[i].name) { sk_graph_release(g); return fail(SK_E_INVALID_ARGUMENT, "sk_graph_create(): output %zu is NULL", i); }
		g->out_names.push_back(outputs[i].name);
		g->outs.push_back(retain(outputs[i].expr));
	}
	if (!discover(g)) { sk_graph_release(g); return last_status(); }
	if (inputs) {
		std::vector<std::string> names;
		std::vector<sk_expr *> fixed;

		for (size_t i = 0; i < ninputs; i++) {
			sk_expr *e = inputs[i];
			bool found = false;

			if (!e || e->op != SKOP_INPUT) { sk_graph_release(g); return fail(SK_E_TYPE, "The inputs must be a list of Input expressions"); }
			for (size_t k = 0; k < g->ins.size(); k++) if (g->ins[k] == e) found = true;
			if (!found) { sk_graph_release(g); return fail(SK_E_VALUE, "Input '%s' is not used by the outputs", e->name); }
			for (const std::string &nm : names) if (nm == e->name) { sk_graph_release(g); return fail(SK_E_VALUE, "Input '%s' is listed twice", e->name); }
			names.push_back(e->name);
			fixed.push_back(e);
		}
		if (fixed.size() != g->ins.size()) {
			std::string missing;
			for (size_t k = 0; k < g->ins.size(); k++) {
				bool has = false;
				for (sk_expr *f : fixed) if (f == g->ins[k]) has = true;
				if (!has) { missing = g->in_names[k]; break; }
			}
			sk_graph_release(g);
			return fail(SK_E_VALUE, "The inputs list is missing input '%s'", missing.c_str());
		}
		for (sk_expr *e : g->ins) release(e);
		g->ins.clear();
		g->in_names = names;
		for (sk_expr *e : fixed) g->ins.push_back(retain(e));
	}
	g->views();
	*out = g;
	return SK_OK;
}

SK_API void sk_graph_retain(sk_graph *g) { if (g) g->rc.fetch_add(1); }

SK_API void sk_graph_release(sk_graph *g)
{
	if (!g || g->rc.fetch_sub(1) != 1) return;
	HintScope hs(g->ctx);   /* (the plans it frees may have a warning to give: a deferred run's error nobody was told of) */
	project_forget_recipe(g);
	project_forget(g);
	if (g->project) sk_project_release(g->project);
	hits_clear(g);
	g->cache.clear();
	for (sk_expr *e : g->outs) release(e);
	for (sk_expr *e : g->ins) release(e);
	sk_context *ctx = g->ctx;
	delete g;
	sk_context_release(ctx);
}

SK_API sk_status sk_graph_inputs(const sk_graph *g, const sk_named_expr **out, size_t *count)
{
	*out = g->ins_view.data();
	*count = g->ins_view.size();
	return SK_OK;
}

SK_API sk_status sk_graph_outputs(const sk_graph *g, const sk_named_expr **out, size_t *count)
{
	*out = g->outs_view.data();
	*count = g->outs_view.size();
	return SK_OK;
}

SK_API sk_status sk_graph_metadata(const sk_graph *g, const char *const **kv, size_t *count)
{
	sk_graph *m = const_cast<sk_graph *>(g);
	m->metadata_view.clear();
	for (const std::string &x : g->metadata) m->metadata_view.push_back(x.c_str());
	*kv = m->metadata_view.data();
	*count = m->metadata_view.size();
	return SK_OK;
}

SK_API sk_status sk_graph_with_metadata(const sk_graph *g, const char *const *kv, size_t n, sk_graph **out)
{
	if (!g || !out || (n && !kv)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_with_metadata(): NULL argument");
	for (size_t i = 0; i < n; i++) if (!strchr(kv[i], '=')) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_with_metadata(): '%s' is not key=value", kv[i]);
	sk_graph *ng = graph_copy(g, true);
	for (size_t i = 0; i < n; i++) {   /* a key replaces the graph's own */
		std::string k(kv[i], strchr(kv[i], '=') - kv[i] + 1);
		for (size_t j = 0; j < ng->metadata.size();) { if (!ng->metadata[j].compare(0, k.size(), k)) ng->metadata.erase(ng->metadata.begin() + (long)j); else j++; }
		ng->metadata.push_back(kv[i]);
	}
	ng->views();
	*out = ng;
	return SK_OK;
}

/* the graph's metadata as a JSON object of strings */
static std::string json_str(const std::string &t) { std::string r = "\""; for (char c : t) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r + "\""; }

static std::string metadata_json(const sk_graph *g)
{
	std::string s = "{";
	for (size_t i = 0; i < g->metadata.size(); i++) {
		const std::string &m = g->metadata[i];
		size_t eq = m.find('=');
		auto q = [](const std::string &t) { std::string r = "\""; for (char c : t) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r + "\""; };
		s += (i ? "," : "") + q(m.substr(0, eq)) + ":" + q(m.substr(eq + 1));
	}
	return s + "}";
}

SK_API sk_status sk_graph_with_inputs(const sk_graph *g, const sk_binding *bindings, size_t n, sk_graph **out)
{
	std::vector<sk_expr *> res;
	sk_graph *ng;

	if (!substitute(g->ctx, bindings, n, g->outs, res, &g->in_names, 0)) return last_status();
	ng = graph_copy(g, false);
	ng->out_names = g->out_names;
	ng->outs = res;
	if (!discover(ng)) { sk_graph_release(ng); return last_status(); }
	ng->views();
	*out = ng;
	return SK_OK;
}

SK_API sk_status sk_graph_with_dimensions(const sk_graph *g, const sk_dim_bound *bounds, size_t n, sk_graph **out)
{
	std::vector<std::string> known;
	sk_graph *ng;

	for (sk_expr *x : g->ins) {
		if (!x->dim_names) continue;
		for (int i = 0; i < x->t.ndim; i++) {
			if (!x->dim_names[i]) continue;
			bool have = false;
			for (const std::string &k : known) if (k == x->dim_names[i]) have = true;
			if (!have) known.push_back(x->dim_names[i]);
		}
	}
	ng = graph_copy(g, true);
	for (size_t i = 0; i < n; i++) {
		const sk_dim_bound &b = bounds[i];
		bool found = false;

		for (const std::string &k : known) if (b.name && k == b.name) found = true;
		if (!found) {
			std::string names;
			for (const std::string &k : known) { if (!names.empty()) names += ", "; names += k; }
			sk_graph_release(ng);
			return fail(SK_E_VALUE, "withDimensions(): the graph has no symbolic dimension named '%s'%s%s", b.name ? b.name : "",
				names.empty() ? " (name the dimensions of the Inputs: new Input('x', DType::Float32, ['batch', 64]))" : "; it has: ", names.c_str());
		}
		if (b.min < 0 || b.min > b.typical || b.typical > b.max || b.max < 1) {
			sk_graph_release(ng);
			return fail(SK_E_VALUE, "withDimensions(): '%s' must be the maximum size (an int >= 1) or [min, opt, max] with 0 <= min <= opt <= max", b.name);
		}
		bool replaced = false;
		for (DimBound &d : ng->dims) if (d.name == b.name) { d.min = b.min; d.typical = b.typical; d.max = b.max; replaced = true; }
		if (!replaced) ng->dims.push_back({ b.name, b.min, b.typical, b.max });
	}
	ng->views();
	*out = ng;
	return SK_OK;
}

SK_API sk_status sk_graph_with_policy(const sk_graph *g, const char *const *kv, size_t n, sk_graph **out)
{
	sk_graph *ng;

	if (!g || !out || (n && !kv)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_with_policy(): NULL argument");
	for (size_t i = 0; i < n; i++) {   /* validated here, not at the first run */
		const char *eq = strchr(kv[i], '=');
		Policy t;
		if (!eq) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_with_policy(): '%s' is not key=value", kv[i]);
		std::string k(kv[i], eq - kv[i]);
		if (k != "require_kernels" && !is_policy_key(k)) return fail(SK_E_VALUE, "sk_graph_with_policy(): no policy key '%s' (prefer, matmul_precision, deterministic, fused_kernels, require_kernels)", k.c_str());
		if (is_policy_key(k) && !policy_value(k, eq + 1, t)) return last_status();
	}
	ng = graph_copy(g, true);
	for (size_t i = 0; i < n; i++) {   /* a key replaces the graph's own setting of it */
		std::string k(kv[i], strchr(kv[i], '=') - kv[i]);
		for (size_t j = 0; j < ng->options.size();) { if (!ng->options[j].compare(0, k.size() + 1, k + "=")) ng->options.erase(ng->options.begin() + (long)j); else j++; }
		ng->options.push_back(kv[i]);
	}
	ng->opt_key.clear();
	for (const std::string &o : ng->options) { ng->opt_key.append(o); ng->opt_key.push_back(0); }
	ng->views();
	*out = ng;
	return SK_OK;
}

SK_API sk_status sk_graph_config(sk_graph *g, const char *const *kv, size_t n)
{
	if (!g || (n && !kv)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_config(): NULL argument");
	struct Item { std::string stage, key, val; };
	std::vector<Item> items;
	for (size_t i = 0; i < n; i++) {   /* validated first: a bad key changes nothing */
		const char *eq = kv[i] ? strchr(kv[i], '=') : nullptr;
		if (!eq) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_config(): '%s' is not key=value", kv[i] ? kv[i] : "(null)");
		Item it;
		it.key.assign(kv[i], eq - kv[i]);
		it.val = eq + 1;
		if (!it.key.compare(0, 6, "stage.")) {   /* stage.<index or device>.<key> */
			size_t dot = it.key.rfind('.');
			if (dot <= 6) return fail(SK_E_VALUE, "sk_graph_config(): '%s' is not stage.<stage>.<key>", it.key.c_str());
			it.stage = it.key.substr(6, dot - 6);
			it.key = it.key.substr(dot + 1);
			if (it.key != "max_batch" && it.key != "max_batch_tokens" && it.key != "numerics") return fail(SK_E_VALUE, "sk_graph_config(): a stage has max_batch, max_batch_tokens and numerics of its own, not '%s'", it.key.c_str());
		} else if (!is_policy_key(it.key)) return fail(SK_E_VALUE, "sk_graph_config(): no setting '%s' (batching, max_batch, max_batch_tokens, prefer, matmul_precision, deterministic, fused_kernels, numerics, stage.<stage>.<key>)", it.key.c_str());
		Policy t;
		if (!it.val.empty() && it.val != "default" && !policy_value(it.key, it.val, t)) return last_status();
		items.push_back(it);
	}
	std::lock_guard<std::mutex> l(g->config->mu);
	for (const Item &it : items) {   /* a key replaces its earlier setting; an empty value (or "default") unsets it */
		std::vector<std::string> &v = it.stage.empty() ? g->config->kv : g->config->stage[it.stage];
		for (size_t j = 0; j < v.size();) { if (!v[j].compare(0, it.key.size() + 1, it.key + "=")) v.erase(v.begin() + (long)j); else j++; }
		if (!it.val.empty() && it.val != "default") v.push_back(it.key + "=" + it.val);
		if (!it.stage.empty() && v.empty()) g->config->stage.erase(it.stage);
	}
	sk::settings_gen++;
	return SK_OK;
}

SK_API sk_status sk_graph_config_json(sk_graph *g, char **json_out)
{
	if (!g || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_config_json(): NULL argument");
	std::vector<std::string> po = graph_options(g);
	Policy pol;
	if (!resolve_policy(g->ctx, po, pol)) return last_status();
	char b[200];
	std::string s = pol.json();
	snprintf(b, sizeof b, ",\"batching\":\"%s\",\"max_batch\":%s,\"max_batch_tokens\":%" PRId64, pol.batching == 1 ? "off" : "dynamic", pol.max_batch ? std::to_string(pol.max_batch).c_str() : "\"auto\"", pol.max_batch_tokens);
	s.pop_back();
	s += b;
	/* per stage: the configured settings, and once the graph's pipeline is made, each stage's resolved ones (by index; its numerics resolved for
	 * its device): config() takes them back to pin them */
	std::map<std::string, std::map<std::string, std::string>> stages;
	std::shared_ptr<Pipeline> pl;
	{
		std::lock_guard<std::mutex> lk(g->hit_mu);
		pl = g->pipeline;
	}
	for (size_t k = 0; pl && k < pl->st.size(); k++) {
		sk_graph *sg = pl->st[k].g;
		std::vector<std::string> so = graph_options(sg);
		Policy sp;
		if (!resolve_policy(sg->ctx, so, sp)) return last_status();
		std::map<std::string, std::string> &e = stages[std::to_string(k)];
		e["max_batch"] = sp.max_batch ? std::to_string(sp.max_batch) : "\"auto\"";
		e["max_batch_tokens"] = std::to_string(sp.max_batch_tokens);
		BackendRec *be = sg->backend.empty() ? nullptr : backend_find(sg->backend.c_str());
		if (be) sp.num = numerics_for(sp.num, sp.prio, be, sp.device);
		if (sp.num > 0) e["numerics"] = std::string("\"") + numerics_name(sp.num) + "\"";
	}
	{
		std::lock_guard<std::mutex> l(g->config->mu);
		for (const auto &e : g->config->stage)
			for (const std::string &kv : e.second) { size_t q = kv.find('='); std::string v = kv.substr(q + 1); stages[e.first][kv.substr(0, q)] = !v.empty() && (isdigit((unsigned char)v[0]) || v[0] == '"') ? v : "\"" + v + "\""; }
	}
	s += ",\"stages\":{";
	bool first = true;
	for (const auto &e : stages) {
		s += (first ? "\"" : ",\"") + e.first + "\":{";
		first = false;
		bool f2 = true;
		for (const auto &kv : e.second) { s += (f2 ? "\"" : ",\"") + kv.first + "\":" + kv.second; f2 = false; }
		s += "}";
	}
	s += "}}";
	*json_out = strdup(s.c_str());
	return SK_OK;
}

SK_API sk_status sk_graph_with_backend(const sk_graph *g, const sk_backend_spec *spec, sk_graph **out)
{
	sk_graph *ng;

	if (!spec) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_with_backend(): NULL spec");
	bool automatic = !spec->backend || !*spec->backend || !strcmp(spec->backend, "auto");
	if (!automatic && !backend_find(spec->backend)) return fail(SK_E_VALUE, "Unknown backend '%s'", spec->backend);
	ng = graph_copy(g, true);
	ng->backend = automatic ? "" : spec->backend;
	ng->where_named = true;
	std::vector<std::string> kept;   /* the graph's policy keys stay unless the spec sets them (the recipe's settings, then where its project runs it) */
	for (const std::string &o : ng->options) {
		std::string k = o.substr(0, o.find('='));
		if (!is_policy_key(k) && k != "require_kernels") continue;
		bool given = false;
		for (size_t i = 0; i < spec->noptions; i++) if (!strncmp(spec->options[i], (k + "=").c_str(), k.size() + 1)) given = true;
		if (!given) kept.push_back(o);
	}
	ng->options.clear();
	ng->opt_key.clear();
	for (size_t i = 0; i < spec->noptions; i++) ng->options.push_back(spec->options[i]);
	for (const std::string &o : kept) ng->options.push_back(o);
	if (spec->ndevices) {   /* the spec's devices and placement: the placement options */
		std::string d = "devices=[";
		for (size_t i = 0; i < spec->ndevices; i++) {
			d += i ? ",\"" : "\"";
			for (const char *c = spec->devices[i]; *c; c++) { if (*c == '"' || *c == '\\') d += '\\'; d += *c; }
			d += "\"";
		}
		ng->options.push_back(d + "]");
	}
	if (spec->placement && *spec->placement) ng->options.push_back(std::string("placement=\"") + spec->placement + "\"");
	for (const std::string &o : ng->options) { ng->opt_key.append(o); ng->opt_key.push_back(0); }
	ng->views();
	*out = ng;
	return SK_OK;
}

SK_API sk_status sk_graph_plan_json(sk_graph *g, char **json_out)
{
	if (!g || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_plan_json(): NULL argument");
	std::lock_guard<std::recursive_mutex> lock(g->mu);
	std::set<Compiled *> done;
	std::vector<Compiled *> cs;
	std::function<void(Bound *)> walk = [&](Bound *b) {
		if (!b) return;
		if (b->compiled && done.insert(b->compiled.get()).second) cs.push_back(b->compiled.get());
		for (auto &e : b->spec) if (e.second && done.insert(e.second.get()).second) cs.push_back(e.second.get());
		for (auto &e : b->expanded) walk(e.second.get());
	};
	for (auto &e : g->cache) walk(e.second.get());
	std::vector<std::string> po = graph_options(g);
	Policy pol;
	if (!resolve_policy(g->ctx, po, pol)) return last_status();
	char bt[128];
	snprintf(bt, sizeof bt, "{\"batching\":\"%s\",\"max_batch\":%" PRId64 ",\"max_batch_tokens\":%" PRId64 "}", pol.batching == 1 ? "off" : "dynamic", pol.max_batch, pol.max_batch_tokens);
	std::map<std::string, std::string> entries;   /* by key: the record's order does not depend on the order the plans were made in */
	std::string fp = std::string(bt) + "\n" + skein_build() + "\n";
	std::set<std::string> bes;
	for (Compiled *c : cs) {
		if (c->rkey.empty()) continue;
		std::string core, e = plan_entry(c, &core);
		if (e.empty()) continue;   /* (placed, not placed yet: it has not run) */
		entries[c->rkey + "\n" + core] = e;
		if (c->be == &placer_rec) {
			skj *d = skj_parse(placement_record(c->plan, nullptr, nullptr).c_str());
			const skj *ds = d ? skj_get(d, "devices") : nullptr;
			for (const skj *x = ds && ds->kind == SKJ_ARR ? ds->child : nullptr; x; x = x->next) { std::string t = jtext(skj_get(x, "target")); bes.insert(t.substr(0, t.find(':'))); }
			skj_free(d);
		} else bes.insert(c->be->name);
	}
	std::string plugins = "{";
	for (const std::string &bn : bes) {
		BackendRec *r = backend_find(bn.c_str());
		if (!r) continue;
		plugins += std::string(plugins.size() > 1 ? "," : "") + json_s(bn) + ":" + json_s(plugin_build(r));
		fp += bn + "=" + plugin_build(r) + "\n";
	}
	plugins += "}";
	std::string plans = "[";
	for (auto &e : entries) {
		plans += (plans.size() > 1 ? "," : "") + e.second;
		skj *d = skj_parse(e.second.c_str());   /* (the fingerprint: every member but the profile, an input of the placement, not what it chose) */
		if (d) {
			/* (compiler 4) the plan's info as it was chosen: not what its device holds or took when it was measured, the device's temporaries
			 * (ggml-cuda's pools, grown by the process's other plans: 50 MiB at the record, 52 at its replay in one process, another
			 * fingerprint, TuneTest's "autoTune and deterministic"), its fixed part, a time */
			fp += entry_core(d);
			const skj *in = skj_get(d, "info");
			for (const skj *m = in && in->kind == SKJ_OBJ ? in->child : nullptr; m; m = m->next)
				if (m->key && strcmp(m->key, "temporaries") && strcmp(m->key, "fixed_bytes") && strcmp(m->key, "weights_prefetch_ms")) fp += std::string(m->key) + "=" + skj_json(m, nullptr) + ";";
			if (in && in->kind != SKJ_OBJ) fp += skj_json(in, nullptr);
			fp += "\n";
			skj_free(d);
		}
	}
	plans += "]";
	std::string s = "{\"fingerprint\":\"" + hex64(fnv64(fp)) + "\",\"deterministic\":" + (pol.det ? "true" : "false") + ",\"skein\":{\"version\":" + json_s(sk_version())
		+ ",\"build\":" + json_s(skein_build()) + "},\"plugins\":" + plugins + ",\"batching\":" + bt + ",\"plans\":" + plans + "}";
	*json_out = strdup(s.c_str());
	return *json_out ? SK_OK : fail(SK_E_OUT_OF_MEMORY, "sk_graph_plan_json(): out of memory");
}

/* (round 103) the time a graph's plans spent copying their inputs in and their results out (the link: host memory, or a remote device's
 * network), as the backend counts it (plan_info's run_io_ns, run_ns, run_count) */
static void plans_io(sk_graph *g, int64_t &io, int64_t &all, int64_t &n)
{
	std::lock_guard<std::recursive_mutex> lock(g->mu);
	std::set<Compiled *> done;
	std::function<void(Bound *)> walk = [&](Bound *b) {
		if (!b) return;
		std::vector<Compiled *> cs;
		if (b->compiled) cs.push_back(b->compiled.get());
		for (auto &e : b->spec) if (e.second) cs.push_back(e.second.get());
		for (Compiled *c : cs) {
			if (!done.insert(c).second || !c->plan) continue;
			const std::string info = plan_info_of(c->be->b, c->plan);
			auto num = [&](const char *k) { const char *at = strstr(info.c_str(), k); return at ? atoll(at + strlen(k)) : 0LL; };
			io += num("\"run_io_ns\":"); all += num("\"run_ns\":"); n += num("\"run_count\":");
		}
		for (auto &e : b->expanded) walk(e.second.get());
	};
	for (auto &e : g->cache) walk(e.second.get());
}

SK_API sk_status sk_graph_stats(sk_graph *g, char **json_out)
{
	if (!g || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_stats(): NULL argument");
	std::lock_guard<std::recursive_mutex> lock(g->mu);
	std::vector<std::pair<std::string, Compiled *>> seen;   /* (outputs, plan) */
	std::set<Compiled *> done;
	std::map<Compiled *, Bound *> of;   /* (each plan's bound in this graph: its captured tensors, not the plan's program's, another graph's once shared) */
	std::function<void(Bound *, const std::string &)> walk = [&](Bound *b, const std::string &outs) {
		if (!b) return;
		if (b->compiled && done.insert(b->compiled.get()).second) { seen.push_back({ outs, b->compiled.get() }); of[b->compiled.get()] = b; }
		for (auto &e : b->spec) if (e.second && done.insert(e.second.get()).second) { seen.push_back({ outs, e.second.get() }); of[e.second.get()] = b; }
		for (auto &e : b->expanded) walk(e.second.get(), outs);
	};
	for (auto &e : g->cache) {
		std::string outs = "[";
		for (size_t i = 0; i < e.first.size(); i++) outs += (i ? "," : "") + std::string("\"") + g->out_names[e.first[i]] + "\"";
		walk(e.second.get(), outs + "]");
	}
	/* (compiler round 4) in the order they were made: a run of a named dimension of size 1 has its plan in a bound of its own (ones_specialised()),
	 * which the walk meets after the other shapes' plans */
	std::stable_sort(seen.begin(), seen.end(), [](const std::pair<std::string, Compiled *> &a, const std::pair<std::string, Compiled *> &b) { return a.second->made < b.second->made; });
	std::string s = "{\"metadata\":" + metadata_json(g) + ",";
	s += "\"fold_evaluations\":" + std::to_string(fold_evaluations()) + ",";   /* (ternary round 5: of the process) */
	s += "\"fold_loads\":" + std::to_string(fold_loads()) + ",";   /* (ternary round 6: parts mapped from the fold cache) */
	s += "\"fold_swept\":" + std::to_string(fold_swept()) + ",";   /* (ternary round 7: the fold cache's stale files removed) */
	{
		const BatchInfo &bi = batch_info(g);
		uint64_t runs, calls, passes, rows;
		batch_counts(g, &runs, &calls, &passes, &rows);
		if (bi.declared) s += std::string("\"batching\":{\"enabled\":") + (bi.ok ? "true" : "false") + (bi.ok ? "" : ",\"reason\":" + json_str(bi.reason))
			+ ",\"coalesced_runs\":" + std::to_string(runs) + ",\"coalesced_calls\":" + std::to_string(calls) + ",\"passes\":" + std::to_string(passes) + ",\"rows\":" + std::to_string(rows) + batch_detail(g, nullptr) + "},";
	}
	{   /* the pipeline: its stages (graphs of their own, each with its queue), or why a placed graph runs as one stage */
		std::shared_ptr<Pipeline> pl;
		{ std::lock_guard<std::mutex> l(g->hit_mu); pl = g->pipeline; }
		if (pl && (pl->st.size() > 1 || pl->st[0].own || !pl->why.empty())) {
			s += "\"pipeline\":{\"stages\":[";
			for (size_t i = 0; i < pl->st.size(); i++) {
				uint64_t runs, calls, passes, rows;
				batch_counts(pl->st[i].g, &runs, &calls, &passes, &rows);
				const sk_graph *sg = pl->st[i].g;
				std::vector<sk_graph *> comp;
				std::string det = batch_detail(pl->st[i].g, &comp);
				int64_t io = 0, all = 0, nr = 0;
				plans_io(pl->st[i].g, io, all, nr);
				for (sk_graph *c : comp) { plans_io(c, io, all, nr); sk_graph_release(c); }
				char lk[160];
				snprintf(lk, sizeof lk, ",\"link_ms\":%.3f,\"link_share\":%.4f", io / 1e6, all > 0 ? (double)io / (double)all : 0.0);   /* (of the runs' time) */
				s += std::string(i ? "," : "") + "{\"backend\":" + json_str(sg->backend) + ",\"device\":" + json_str(pl->st[i].device) + ",\"passes\":" + std::to_string(passes) + ",\"rows\":" + std::to_string(rows) + ",\"coalesced_runs\":" + std::to_string(runs) + ",\"coalesced_calls\":" + std::to_string(calls)
					+ ",\"inputs\":" + std::to_string(sg->ins.size()) + ",\"outputs\":" + std::to_string(sg->outs.size()) + det + lk + "}";
			}
			s += "]" + (pl->why.empty() ? std::string() : ",\"why\":" + json_str(pl->why)) + "},";
		}
	}
	s += "\"plans\":[";
	for (size_t i = 0; i < seen.size(); i++) {
		Compiled *c = seen[i].second;
		uint64_t runs = c->runs.load();
		char buf[512];
		s += std::string(i ? "," : "") + "{\"backend\":\"" + c->be->name + "\",\"outputs\":" + seen[i].first;   /* (the outputs: any length) */
		snprintf(buf, sizeof buf, ",\"operations\":%u,\"compile_ms\":%.17g,\"plan_cache_hits\":%llu,\"runs\":%llu,\"ms_per_run\":%.17g",
			c->prog ? c->prog->p.nsteps : 0u, c->compile_ms, (unsigned long long)c->hits.load(), (unsigned long long)runs,
			runs ? (double)c->run_ns.load() / (double)runs / 1e6 : 0.0);
		s += buf;
		if (c->bounded) s += ",\"bounded\":true";   /* (compiler 4, item 1+4) one plan for every count of its free dimension */
		if (of[c]->prog) {   /* (ternary round 5) its captured tensors that libskein folded */
			uint32_t nf = 0;
			for (const DLManagedTensorVersioned *t : of[c]->prog->params) if (fold_recipe_of(t)) nf++;
			s += ",\"folded\":" + std::to_string(nf);
		}
		if (c->prog) {   /* (compiler 4, autocast) the dtypes the program's values are stored in: its operations' and its products', by dtype name */
			std::map<std::string, int> all, mm;
			for (uint32_t k = 0; k < c->prog->p.nsteps; k++) {
				const sk_step &st = c->prog->p.steps[k];
				if (st.kind != SK_STEP_OP || st.dtype < 0) continue;
				const char *nm = sk_dtype_name((sk_dtype)st.dtype);
				all[nm]++;
				if (st.op == SKOP_MATMUL) mm[nm]++;
			}
			auto obj = [](const std::map<std::string, int> &m) { std::string o = "{"; for (auto &kv : m) o += (o.size() > 1 ? "," : "") + json_str(kv.first) + ":" + std::to_string(kv.second); return o + "}"; };
			s += ",\"value_dtypes\":" + obj(all) + ",\"product_dtypes\":" + obj(mm);
		}
		if (!c->policy.empty()) { s += ",\"policy\":"; s += c->policy; }
		/* (compiler 4) fusion's measure of the plan's peak: [unfused, its groups formed] (the memory rule's figures) */
		if (c->fusion_peak[0] >= 0) s += ",\"fusion_peak_bytes\":[" + std::to_string((long long)c->fusion_peak[0]) + "," + std::to_string((long long)c->fusion_peak[1]) + "]";
		/* (compiler round 4) the generated kernels that run as their operations, and the attentions that run as an implementation of the
		 * standard library, each with why: [what and why, how many] */
		for (const auto &kv : { std::make_pair("kernels_declined", &c->kernels_declined), std::make_pair("attention_choices", &c->attention_choices) }) {
			if (kv.second->empty()) continue;
			std::map<std::string, int> cnt;
			std::vector<std::string> ord;
			for (const std::string &w : *kv.second) if (!cnt[w]++) ord.push_back(w);
			s += std::string(",\"") + kv.first + "\":[";
			for (size_t q = 0; q < ord.size(); q++) s += std::string(q ? "," : "") + "[" + json_str(ord[q]) + "," + std::to_string(cnt[ord[q]]) + "]";
			s += "]";
		}
		if (c->front) { s += ",\"lookups\":"; s += lookup_front_json(c->front); }
		{
			const std::string info = plan_info_of(c->be->b, c->plan);
			if (!info.empty()) { s += ",\"backend_info\":"; s += info; }
		}
		if (c->be->name == "placement") {   /* a placed plan: what each stage's backend knows of its own plan (the counters of its compile, e.g. the ggml plugin's matmul_bf16_weights), in stage order */
			std::string stage_info;
			if (!placement_record(c->plan, &stage_info, nullptr, true).empty()) s += ",\"stage_info\":" + stage_info;
			s += ",\"whole_program_runs\":" + std::to_string(placement_whole_runs(c->plan));
			s += ",\"in_place_searches\":" + std::to_string(placement_in_place_searches(c->plan));
		}
		s += "}";
	}
	s += "]}";
	*json_out = strdup(s.c_str());
	return SK_OK;
}

SK_API sk_status sk_graph_placement(sk_graph *g, const sk_binding *inputs, size_t n, char **json_out)
{
	return sk_graph_placement_into(g, inputs, n, nullptr, 0, json_out);
}

SK_API sk_status sk_graph_placement_into(sk_graph *g, const sk_binding *inputs, size_t n, const sk_binding *into, size_t ninto, char **json_out)
{
	if (!g || !json_out || (n && !inputs) || (ninto && !into)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_placement(): NULL argument");
	*json_out = nullptr;
	if (tp_wanted(g)) return tp_placement(g, inputs, n, json_out);   /* (tp round 3) */
	RunGraph rg(g);   /* (archs round 9) the plan it shows is the one the graph runs: placed with what its project holds */
	ReportScope rs;
	/* a graph on one device (a backend and its option device): the plan of the one-device placement (what the device holds, by kind) */
	std::string one = placement_requested(g->options) ? std::string() : option_of(g->options, "device");
	if (one.empty() && !placement_requested(g->options)) {
		if (g->backend == "reference") one = "cpu";
		else return fail(SK_E_VALUE, "placement(): the graph names no device (backend options 'devices' or 'device')");
	}
	HintScope hs(g->ctx);
	std::lock_guard<std::recursive_mutex> lock(g->mu);
	std::vector<uint32_t> req;
	std::vector<char> ip;   /* (widen round 15) with destinations: which of them are the memory of an input, on which devices */
	std::set<std::string> ip_on;
	std::vector<std::pair<int32_t, std::string>> ip_at;   /* (compiler round 14) and of which input (here: the binding's index, the program's input below) */
	if (ninto) {
		auto tensor_of = [](const sk_binding &x) -> const DLManagedTensorVersioned * {   /* (a binding's tensor, also as an expression: ps_bindings()) */
			if (x.value.kind == SK_OPERAND_TENSOR) return x.value.u.tensor;
			return x.value.kind == SK_OPERAND_EXPR && x.value.u.expr && x.value.u.expr->op == OP_TENSOR ? x.value.u.expr->tensor : nullptr;
		};
		for (size_t i = 0; i < ninto; i++) {
			uint32_t k = 0;
			while (k < g->out_names.size() && (!into[i].name || g->out_names[k] != into[i].name)) k++;
			if (k == g->out_names.size()) return fail(SK_E_VALUE, "Unknown output '%s'", into[i].name ? into[i].name : "(null)");
			const DLManagedTensorVersioned *o = tensor_of(into[i]);
			if (!o) return fail(SK_E_VALUE, "placement(): the destination of '%s' is not a tensor", into[i].name);
			req.push_back(k);
			char same = 0;
			int32_t of = -1;
			for (size_t j = 0; j < n && !same && o->dl_tensor.data; j++) {
				const DLManagedTensorVersioned *t = tensor_of(inputs[j]);
				same = t && t->dl_tensor.data && (const char *)t->dl_tensor.data + t->dl_tensor.byte_offset == (const char *)o->dl_tensor.data + o->dl_tensor.byte_offset
					&& t->dl_tensor.device.device_type == o->dl_tensor.device.device_type && t->dl_tensor.device.device_id == o->dl_tensor.device.device_id;
				if (same) of = (int32_t)j;
			}
			ip.push_back(same);
			if (same) ip_on.insert(device_name_of(o->dl_tensor.device));
			ip_at.emplace_back(of, same ? device_name_of(o->dl_tensor.device) : std::string());
		}
	} else {
		for (uint32_t i = 0; i < g->outs.size(); i++) req.push_back(i);
		std::vector<uint32_t> last;
		{ std::lock_guard<std::mutex> hl(g->hit_mu); last = g->last_req; }
		if (!last.empty() && g->cache.count(last)) req = last;   /* the plan of the last run (computeInto() of some outputs): the hand-over counts are its */
	}
	std::unique_ptr<Bound> &slot = g->cache[req];
	if (!slot || slot->q8_level != quantised_level(g) || slot->autocast != autocast_level(g)) {
		std::vector<sk_dim_range> ranges;
		for (const DimBound &d : g->dims) ranges.push_back({ d.name.c_str(), d.min, d.typical, d.max });
		/* (compiler round 16) the program of the outputs asked for, in the order asked, as a run makes it (prepare()): this slot is the run's
		 * too. It was the program of every output in the graph's order: after placement() with destinations in another order,
		 * computeInto() of the same destinations ran that program against them ("output 'update.bn1.running_mean' has shape [8, 1, 3, 3],
		 * but the tensor to write it to has shape [8]"), and the in-place marks below were read against the wrong outputs */
		std::vector<sk_expr *> roots;
		for (uint32_t i : req) roots.push_back(g->outs[i]);
		hits_clear(g);
		slot.reset(bound_graph(roots, ranges, quantised_level(g), autocast_level(g)));
		if (!slot) { g->cache.erase(req); return last_status(); }
	}
	Bound *b = bound_folded(g->ctx, slot.get());   /* (ternary round 5: placed as it runs, its parts of only weights and constants folded into weights) */
	if (!n && !ninto && g->last_placed) {   /* (placed per shape: the last run's) */
		std::string json;
		sk_status st = placement_json(g->last_placed->plan, nullptr, g->last_placed_names, json);
		if (st != SK_OK) return st;
		if (!json.empty() && json[0] == '{') json = "{\"metadata\":" + metadata_json(g) + ",\"policy\":" + (g->last_placed->policy.empty() ? "null" : g->last_placed->policy) + "," + json.substr(1);
		*json_out = strdup(json.c_str());
		return SK_OK;
	}
	std::vector<std::string> opts = graph_options(g);
	opts.push_back("__backend=\"" + g->backend + "\"");
	if (!one.empty()) opts.push_back("devices=[\"" + g->backend + ":" + one + "\"]");
	std::vector<const DLManagedTensorVersioned *> ins(b->names.size(), nullptr);
	for (size_t k = 0; k < n; k++) {
		for (size_t i = 0; i < b->names.size(); i++) {
			if (!inputs[k].name || b->names[i] != inputs[k].name) continue;
			if (inputs[k].value.kind == SK_OPERAND_TENSOR) ins[i] = inputs[k].value.u.tensor;
			else if (inputs[k].value.kind == SK_OPERAND_EXPR && inputs[k].value.u.expr && inputs[k].value.u.expr->op == OP_TENSOR) ins[i] = inputs[k].value.u.expr->tensor;   /* (a binding's tensor as an expression: its sizes) */
		}
	}
	/* (backlog sprint) a graph whose runs went through its pipeline, asked with no inputs: the pipeline's placement, at the sizes it was planned at
	 * (shapes only: never read) */
	std::vector<DLManagedTensorVersioned> pipe(g->pipe_at.size());
	const bool at_pipe = !n && !ninto && g->pipe_at.size() == ins.size() && !ins.empty();
	for (size_t i = 0; at_pipe && i < ins.size(); i++) {
		if (g->pipe_dt[i].bits == 0) continue;
		pipe[i] = DLManagedTensorVersioned{};
		pipe[i].dl_tensor.device = DLDevice{ kDLCPU, 0 };
		pipe[i].dl_tensor.dtype = g->pipe_dt[i];
		pipe[i].dl_tensor.ndim = (int32_t)g->pipe_at[i].size();
		pipe[i].dl_tensor.shape = g->pipe_at[i].data();
		ins[i] = &pipe[i];
	}
	const bool given = n || at_pipe;   /* (sizes known: given, or the pipeline's) */
	/* (compiler round 17) a graph placed for each shape, asked with inputs of a shape it has run with: that run's plan, with what its stages
	 * measured. The report was of the program with its sizes unknown, a plan no run uses: its memory a guess, no runs, and under a host
	 * limit it was refused for the memory the running plan itself holds */
	std::shared_ptr<Compiled> c;
	if (given && !ninto && b->spec_sread_known && std::find(ins.begin(), ins.end(), nullptr) == ins.end()) {
		auto it = b->spec.find(spec_signature(b, ins, b->spec_sread));
		if (it != b->spec.end() && it->second->be == &placer_rec) c = it->second;
	}
	/* (cleanup) a placement of one target, asked with every input: planned at their sizes, as its runs are (placement_specialises()) and as the
	 * one-device compile it stands for is, with that compile's lookup front */
	if (!c && given && one_target(opts).size() && has_symbolic(b->prog->p) && placement_specialises(opts) && std::find(ins.begin(), ins.end(), nullptr) == ins.end()) {
		std::string sig = "report:";
		for (const DLManagedTensorVersioned *t : ins) { for (int a = 0; a < t->dl_tensor.ndim; a++) sig += std::to_string(t->dl_tensor.shape[a]) + ","; sig += ";"; }
		std::shared_ptr<Prog> sp = prog_specialised(b, [&](const sk_step &s, int a) -> int64_t { const DLManagedTensorVersioned *t = ins[s.index]; return t && a < t->dl_tensor.ndim ? t->dl_tensor.shape[a] : -1; }, nullptr);
		if (sp) c = plan_for(g->ctx, b, &placer_rec, g->opt_key + g->backend, opts, sp, sig, g);
		else clear_error();
	}
	if (!c) c = plan_for(g->ctx, b, &placer_rec, g->opt_key + g->backend, opts, nullptr, "", g);
	if (!c) return last_status();
	for (auto &a : ip_at) {   /* (the binding's index -> the program's input of that name) */
		int32_t of = -1;
		for (size_t i = 0; a.first >= 0 && i < b->names.size(); i++) if (inputs[a.first].name && b->names[i] == inputs[a.first].name) of = (int32_t)i;
		a.first = of;
	}
	/* (cleanup) planned through a front (a placement of one target): its program's inputs are the program's and the rows the lookups read, the
	 * rows gathered from the inputs given (not counted as runs of the tables), and the destinations' inputs are the front program's */
	std::vector<const DLManagedTensorVersioned *> fins;
	std::shared_ptr<FrontRun> fr;
	std::vector<std::pair<int32_t, std::string>> fat, flast;
	const std::vector<std::string> names = front_names(c.get(), b->names);
	auto at_front = [&](const std::vector<std::pair<int32_t, std::string>> &a) {
		std::vector<std::pair<int32_t, std::string>> r = a;
		const std::vector<int32_t> &map = lookup_front_inputs(c->front);
		for (auto &x : r) { int32_t k = -1; for (size_t i = 0; i < map.size() && k < 0; i++) if (map[i] == x.first) k = (int32_t)i; x.first = x.first >= 0 ? k : x.first; }
		return r;
	};
	if (c->front) {
		const std::vector<int32_t> &map = lookup_front_inputs(c->front);
		const bool all = n && std::find(ins.begin(), ins.end(), nullptr) == ins.end();
		if (all && lookup_front_prepare(c->front, b->prog->params.data(), ins.data(), b->scalars.data(), fr, false) == SK_OK) fins = fr->ins;   /* (b's: c may be another graph's plan) */
		else { clear_error(); for (int32_t k : map) fins.push_back(k >= 0 && (size_t)k < ins.size() ? ins[k] : nullptr); }
		fat = at_front(ip_at);
	}
	const DLManagedTensorVersioned *const *pins = !given ? nullptr : c->front ? fins.data() : ins.data();
	std::string json;
	bool last_ip = ninto;
	if (!ninto) {   /* (the last run's answer, copied: a run writes it under hit_mu, item ii) */
		std::lock_guard<std::mutex> hl(g->hit_mu);
		last_ip = req == g->last_req;
		if (last_ip) ip = g->last_in_place;
		ip_on = g->last_in_place_on;
		ip_at = g->last_in_place_at;
	}
	if (c->front && !ninto) flast = at_front(ip_at);
	sk_status st = placement_json(c->plan, pins, names, json, last_ip ? &ip : nullptr, &ip_on, c->front ? (ninto ? &fat : &flast) : &ip_at);
	if (st == SK_OK && !json.empty() && json[0] == '{') json = "{\"metadata\":" + metadata_json(g) + ",\"policy\":" + (c->policy.empty() ? "null" : c->policy) + "," + json.substr(1);   /* (what describes the plan: the model's numerics, the resolved policy) */
	if (st != SK_OK) return st;
	project_placed(g, c);
	*json_out = strdup(json.c_str());
	return SK_OK;
}

SK_API sk_status sk_devices_fingerprint(sk_context *ctx, char **out)
{
	(void)ctx;
	if (!out) return fail(SK_E_INVALID_ARGUMENT, "sk_devices_fingerprint(): NULL argument");
	*out = strdup(profile_fingerprint().c_str());
	return SK_OK;
}

SK_API sk_status sk_expr_with_inputs(const sk_expr *e, const sk_binding *bindings, size_t n, sk_expr **out)
{
	std::vector<sk_expr *> roots{ const_cast<sk_expr *>(e) }, res;

	if (!substitute(e->ctx, bindings, n, roots, res, nullptr, 0)) return last_status();
	if (res[0]->op == OP_TENSOR) {   /* the whole expression was an input that became a tensor */
		Operand o;
		o.e = res[0];
		*out = build(e->ctx, SKOP_CONTIGUOUS, &o, 1, nullptr, 0, 0, -1);
		release(res[0]);
		return *out ? SK_OK : last_status();
	}
	*out = res[0];
	return SK_OK;
}

SK_API sk_status sk_expr_with_operands(const sk_expr *e, sk_expr *const *operands, size_t n, sk_expr **out)
{
	if (!e || !out || (n && !operands)) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_with_operands(): NULL argument");
	clear_error();
	const sk_expr *x = e->op == SKOP_RESULT && e->n == 1 ? e->in[0] : e;   /* (a result stands for its node) */
	if (n != x->n) return fail(SK_E_VALUE, "The operation has %u operands, %zu given", x->n, n);
	for (size_t i = 0; i < n; i++) if (!operands[i]) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_with_operands(): operand %zu is NULL", i);
	if (!n) { *out = retain(const_cast<sk_expr *>(e)); return SK_OK; }
	std::vector<sk_expr *> ops(operands, operands + n);
	sk_expr *nx = rebuild(e->ctx, x, ops);
	if (!nx) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "The operation could not be rebuilt");
	if (x != e) {
		std::vector<sk_expr *> r{ nx };
		sk_expr *res = rebuild(e->ctx, e, r);
		release(nx);
		if (!res) return last_status();
		nx = res;
	}
	*out = nx;
	return SK_OK;
}

}
