// SPDX-License-Identifier: MIT OR Apache-2.0
/* Generated kernels (compiler round 1; skeinlang/LANGUAGE.md, "Code generation for the kernel level").
 *
 * A part of a graph becomes one kernel written in Slang, which Slang compiles for the device's target (CUDA's PTX first; SPIR-V and Metal
 * later): the outputs of a parallel foreach over rows, and everything made for them since the loop started. The kernel runs one group of
 * threads per row. Its code is the part's values computed element by element, each from the elements of its operands it needs (an
 * "elemental" generator: element-wise operations, broadcasts, reshapes, permutations, slices, concatenations and gathers are index arithmetic),
 * except the values that need a loop of their own, which are computed once per row and kept in the group's shared memory:
 *   - a reduction (sum, max, prod over some axes): its row's elements, the threads splitting the reduced elements of each (a tree over the
 *     group) or the elements among them;
 *   - a scan (a foreach sequential inside the row's loop): run by one thread of the group, element after element, its carries in registers,
 *     its stacked values in shared memory.
 *   - (round 3) a scan whose state per row is tensors, or whose body has a reduction or a product (a foreach over tiles with a running state:
 *     FlashAttention's online softmax): run by the whole group, step after step; its state in shared memory (two copies: a new element may
 *     read any old one), its reductions and products computed there each step (group_scan());
 *   - (round 3) a product, inside such a loop's row: each element of a @ b by one thread, a loop over the inner dimension (product()); and a
 *     value that costs a transcendental and is read at least twice per element by what follows (kept_values()).
 * The rest is computed where it is read, and the outputs are written by the group's threads, element by element.
 *
 * The node is an EXTERNAL node "skein.kernel" (skein_plugin.h) whose decomposition is the part as the lowering made it: a backend that does not
 * claim it (the reference backend, a device without a Slang target, a kernel that does not compile) runs that. Its operands are the values the
 * part reads from outside (the graph's values made before the loop, constants, tensors); the scalars of the program stay run-time values.
 *
 * What is not a kernel here (form_rows() says why, and the lowering keeps its graph): a product outside a loop with state (products of whole
 * rows keep their own kernels: cuBLAS, ggml's, the plugin's), named operations other than those that decompose into what is below, Float64
 * and the narrow integers, dynamic sizes, data-dependent slices, a scan inside a scan, a tensor-state scan's values per step read. */
#include <atomic>
#include "kernel.h"
#include "graph.h"
#include <algorithm>
#include <climits>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#ifdef SKEIN_HAVE_SLANG
#include <slang.h>
#endif

namespace sk {

const char *kernel_label(const sk_step &s)
{
	for (uint32_t k = 0; k < s.nattrs; k++) if (!strcmp(s.attrs[k].name, "label") && s.attrs[k].kind == SK_ATTR_STRING) return s.attrs[k].u.s;
	return "?";
}

namespace kgen {
thread_local bool fuse_strict = false;
namespace {

bool leaf_op(const sk_expr *x) { return x->op == SKOP_CONSTANT || x->op == SKOP_INPUT || x->op == OP_TENSOR; }

/* the computing types of the generated code: Float32, Float16 and BFloat16 are float (the 16-bit ones rounded after each operation, which for
 * + - * / and sqrt is their own arithmetic: float has more than twice their bits), Int32 int, Int64 int64_t, Bool bool */
enum { C_F, C_I32, C_I64, C_B };
int ctype(int dt)
{
	switch (dt) {
	case SK_FLOAT32: case SK_FLOAT16: case SK_BFLOAT16: return C_F;
	case SK_INT32: return C_I32;
	case SK_INT64: return C_I64;
	case SK_BOOL: return C_B;
	}
	return -1;
}
const char *ctname(int dt) { switch (ctype(dt)) { case C_F: return "float"; case C_I32: return "int"; case C_I64: return "int64_t"; default: return "bool"; } }
const char *dshort(int dt)
{
	switch (dt) {
	case SK_FLOAT32: return "f32"; case SK_FLOAT16: return "f16"; case SK_BFLOAT16: return "bf16"; case SK_INT32: return "i32"; case SK_INT64: return "i64";
	case SK_BOOL: return "bool";
	}
	return "?";
}
int64_t numel(const Type &t) { int64_t n = 1; for (int a = 0; a < t.ndim; a++) n *= t.dims[a]; return n; }
bool is_lit(const std::string &s) { if (s.empty()) return false; for (char c : s) if (!isdigit((unsigned char)c)) return false; return true; }
bool is_ident(const std::string &s) { if (s.empty() || isdigit((unsigned char)s[0])) return false; for (char c : s) if (!isalnum((unsigned char)c) && c != '_') return false; return true; }

std::string flit(double v)
{
	if (std::isnan(v)) return "(0.0f / 0.0f)";
	if (std::isinf(v)) return v > 0 ? "(1.0f / 0.0f)" : "(-1.0f / 0.0f)";
	char b[64];
	snprintf(b, sizeof b, "%.9g", (double)(float)v);
	std::string s = b;
	if (s.find_first_of(".eE") == std::string::npos) s += ".0";
	return "float(" + s + ")";
}
std::string ilit(int64_t v, int dt)
{
	if (dt == SK_INT64) return v == INT64_MIN ? "int64_t(-9223372036854775807ll - 1ll)" : "int64_t(" + std::to_string(v) + "ll)";
	return v == INT32_MIN ? "int(-2147483647 - 1)" : "int(" + std::to_string(v) + ")";
}
std::string dlit(double v) { char b[64]; snprintf(b, sizeof b, "%.17g", v); std::string s = b; if (s.find_first_of(".eEn") == std::string::npos) s += ".0"; return "double(" + s + ")"; }

/* a scan in the part: its body (its named operations decomposed), and how it runs */
struct ScanX {
	std::vector<sk_expr *> params, roots;   /* params borrowed from the node; roots: held */
	uint32_t nc = 0, nx = 0, nf = 0, ny = 0;
	int64_t length = 0;
	bool reverse = false;
	int ax = -1;                            /* the row axis of an iteration's values (carries, rows, stacked values per iteration) */
	int id = 0;
	std::set<int> used_y;                   /* the stacked values read */
};

using Idx = std::vector<std::string>;

struct Gen {
	sk_context *ctx = nullptr;
	uint64_t start = 0;
	int64_t N = 0;                                   /* the rows; -1: known when it runs (a dimension of the graph's that is symbolic) */
	const std::set<const sk_expr *> *regset = nullptr;   /* (round 2, fusion) the nodes of the part, when it is not the nodes made since `start` */
	std::vector<int> oax;                            /* per output: its row axis (the axes before it of size 1) */
	std::string why;
	std::vector<sk_expr *> held;                     /* references this object holds */
	std::vector<sk_expr *> outs;                     /* the outputs, named operations decomposed (held) */
	std::set<const sk_expr *> region;                /* the nodes the kernel computes (not the scans' bodies) */
	std::map<const sk_expr *, int> ax;               /* per node of the part and of the bodies: its row axis (-1 none) */
	std::map<const sk_expr *, int64_t> mult;         /* per node with a row axis: that axis holds rows * mult elements (a reshape joined the rows
	                                                  * with the axes after them: mult > 1, its index row * mult + ...; such a node is never computed
	                                                  * once per row: no reduction or scan) */
	std::map<const sk_expr *, std::pair<int, int64_t>> lax;   /* the operands read along the rows: their row axis and multiplier (-1: two) */
	std::map<const sk_expr *, ScanX> scans;
	std::set<const sk_expr *> mat;                   /* the values computed once per row (reductions, scans' results) */
	std::map<const sk_expr *, std::string> mat_name;
	std::map<const sk_expr *, int64_t> mat_count;    /* elements per row */
	std::map<const sk_expr *, std::string> stacked;  /* a scan's stacked result read: its shared array, one number per step */
	/* the operands: a node of the graph (and, for a weak scalar, the dtype it is read as) */
	struct Leaf { const sk_expr *node; int dtype; };
	std::vector<Leaf> leaves;
	std::map<std::pair<const sk_expr *, int>, int> leaf_ix;
	int T = 32;
	bool lit_consts = false;                         /* (round 3) the kernel has a loop: its scalar constants are written as values, not operands */
	bool split = false;                              /* (fusion) a row with no reductions or scans may be split over several groups: see S */
	int S = 1;                                       /* the groups a row is split over: its elements are independent, and few rows would leave the device idle */
	int R = 1;                                       /* (compiler 4) rows a group: a warp a row (T 32), set by rows_a_group() after the code is made */
	int64_t Q = 1;                                   /* (compiler 4) sub-rows: each row run as Q rows of its elements / Q (sub_rows()) */
	int64_t max_row_work = 0;                        /* (round 2) the most elements a row's loop goes over */
	int64_t shared_bytes = 0;
	int nreductions = 0, nscans = 0;
	bool uses_erf = false, uses_sub0 = false;
	/* (compiler round 10) a part of a joined kernel (form_joined): the threads a group the parts agreed on (0: its own), and where a row's
	 * elements lie in the joined result: jbase + (row / jcols) * jstride + (row % jcols) * its elements a row (jbase < 0: row * elements).
	 * join_groups: on the joined kernel's own Gen, the groups of all its parts (the node then says one row, split over them) */
	int forceT = 0;
	int64_t jbase = -1, jcols = 1, jstride = 0, join_groups = 0;
	/* (round 10) views made before the part (the tiles of a run: a block of the loop's source, reshaped) that the part reads THROUGH:
	 * their positions are computed and the tensor under them is the operand, where the view itself as an operand is a copy of the
	 * block whenever its rows do not lie evenly (a block that leaves the short tiles out) */
	const std::set<const sk_expr *> *through = nullptr;
	/* the code */
	std::string body, globals;
	int ind = 1, nv = 0;
	std::vector<std::map<std::string, std::string>> memo;
	std::vector<std::map<const sk_expr *, std::function<std::string(const Idx &)>>> binds;   /* a scan body's Inputs while its iteration is written */
	std::vector<std::pair<uint32_t, Idx>> *state_reads = nullptr;   /* (round 3) the reads of a group-run scan's state while its new state is written */

	~Gen() { for (sk_expr *e : held) release(e); }
	bool no(const std::string &w) { if (why.empty()) why = w; return false; }

	bool in_part(const sk_expr *x) const { return !leaf_op(x) && (x->serial > start || (regset && regset->count(x))); }

	/* ---- the part: named operations decomposed, the nodes collected, checked ---- */
	bool expand_named(std::vector<sk_expr *> &roots, bool owned_inputs, const std::set<const sk_expr *> *stop)
	{
		for (int round = 0; round < 8; round++) {
			std::set<const sk_expr *> named, seen;
			std::map<const sk_expr *, sk_expr *> edge;   /* (what the part reads: kept as it is, and substitute() walks no further) */
			std::vector<const sk_expr *> st(roots.begin(), roots.end());
			while (!st.empty()) {
				const sk_expr *x = st.back();
				st.pop_back();
				if (!seen.insert(x).second) continue;
				if (stop ? stop->count(x) || leaf_op(x) : !in_part(x)) { edge[x] = const_cast<sk_expr *>(x); continue; }
				if (x->op == SKOP_SCAN) continue;   /* (its body: expanded on its own; the loop itself stays a loop: a scan is among the named operations
				                                     * now, and decomposing it here unrolled every loop of a kernel, one copy of its body per step) */
				if (SKOP_IS_NAMED(x->op)) named.insert(x);
				for (uint32_t k = 0; k < x->n; k++) st.push_back(x->in[k]);
			}
			if (named.empty()) return true;
			std::vector<sk_expr *> res;
			if (!substitute(ctx, nullptr, 0, roots, res, nullptr, &named, &edge)) return no(std::string("its named operations do not decompose: ") + (last_error()->message ? last_error()->message : ""));
			if (owned_inputs) for (sk_expr *r : roots) release(r);
			roots = res;
			owned_inputs = true;
		}
		return no("its named operations do not decompose in 8 rounds");
	}

	bool supported(const sk_expr *x)
	{
		if (x->op == SKOP_SCAN) return true;
		if (x->t.ndim < 0) return no(std::string(op_names[x->op]) + " of unknown rank");
		/* (round 2) a dimension known only when it runs: on the rows only (the axes found below; index arithmetic never needs its size) */
		int nsym = 0;
		for (int a = 0; a < x->t.ndim; a++) if (x->t.dims[a] < 0) nsym++;
		if (nsym > 1) {
			std::string d;
			for (int a = 0; a < x->t.ndim; a++) d += (a ? "," : "") + std::to_string(x->t.dims[a]);
			return no(std::string(op_names[x->op]) + " of two dimensions known only when it runs ([" + d + "])");
		}
		if (!nsym && numel(x->t) >= ((int64_t)1 << 31)) return no(std::string(op_names[x->op]) + " of 2^31 elements or more");
		if (!nsym && numel(x->t) == 0) return no(std::string(op_names[x->op]) + " of no elements (nothing to compute)");   /* (s65: index arithmetic over a dimension of 0) */
		if (nsym && N >= 0) return no(std::string(op_names[x->op]) + " of a dimension known only when it runs (the rows are not)");
		if (ctype(x->t.dtype) < 0 && !(x->op == SKOP_CONSTANT && x->t.dtype < 0))
			return no(std::string(op_names[x->op]) + " of " + dtname(x->t.dtype) + " (the generator knows Float32, Float16, BFloat16, Int32, Int64 and Bool)");
		if (x->op == SKOP_FLIP) for (int64_t a : x->iv) if (a >= 0 && a < x->t.ndim && x->t.dims[a] < 0) return no("a flip of a dimension known only when it runs");   /* (its index counts from the end) */
		switch (x->op) {
		case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_BROADCAST_TO: case SKOP_FLIP: case SKOP_CONTIGUOUS: case SKOP_CONCAT: case SKOP_TAKE: case SKOP_PAD:
		case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_COS: case SKOP_TANH: case SKOP_SIGMOID: case SKOP_RECIPROCAL:
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_MAXIMUM: case SKOP_LESS: case SKOP_EQUAL: case SKOP_WHERE: case SKOP_CAST:
		case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD:
		case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR:
		case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: case SKOP_FULL: case SKOP_ARANGE: case SKOP_RESULT: case SKOP_SCAN: case SKOP_CONSTANT: case SKOP_INPUT:
			break;
		case SKOP_ERF: uses_erf = true; break;
		case SKOP_DIV: case SKOP_POW: if (ctype(x->t.dtype) != C_F) return no(std::string(op_names[x->op]) + " of integers"); break;
		case SKOP_SLICE:
			for (uint32_t k = 0; k + 3 < x->iv.size(); k += 4) if ((x->iv[k + 3] >> 8) & 0xffff) return no("a slice at a position from the data");
			/* (compiler round 4) along a dimension known only when it runs the first index is known only where it does not count from the
			 * end: a start of none or of 0 or more, a step above 0 (slice_range() clamped a start to the size, -1, and the kernel of Qwen4-35B's
			 * gate in a slot pool's prompt plan read the row before its own: tests/ggml/bounded_kernel_slice.phpt) */
			for (uint32_t k = 0; k + 3 < x->iv.size() && (int)(k / 4) < x->in[0]->t.ndim; k += 4)
				if (x->in[0]->t.dims[k / 4] < 0 && (x->iv[k + 2] <= 0 || (!(x->iv[k + 3] & 1) && x->iv[k] < 0)))
					return no("a slice from the end of a dimension known only when it runs");
			break;
		case SKOP_MATMUL:   /* (round 3) a product of the row's own values: its elements computed by the group's threads (product()) */
			if (x->in[0]->t.ndim < 2 || x->in[1]->t.ndim < 2) return no("a product of a vector");
			if (ctype(x->t.dtype) != C_F || ctype(x->in[0]->t.dtype) != C_F || ctype(x->in[1]->t.dtype) != C_F) return no("a product of integers");
			break;
		default: return no(std::string("the generator does not know ") + op_names[x->op]);
		}
		if (x->op == SKOP_RESULT && x->in[0]->op != SKOP_SCAN) return no(std::string("a result of ") + op_names[x->in[0]->op]);
		if ((x->op == SKOP_FULL || x->op == SKOP_ARANGE) && x->n) return no(std::string(op_names[x->op]) + " of a size from the data");
		if (x->op == SKOP_ARANGE && (x->iv.size() < 6 || x->iv[5])) return no("arange of bounds from the data");
		return true;
	}

	/* the nodes from the roots down to the operands (stop: what is not computed here), in the order they were made */
	std::vector<const sk_expr *> collect(const std::vector<sk_expr *> &roots, const std::function<bool(const sk_expr *)> &inside)
	{
		std::set<const sk_expr *> seen;
		std::vector<const sk_expr *> st(roots.begin(), roots.end()), order;
		while (!st.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (!seen.insert(x).second || !inside(x)) continue;
			order.push_back(x);
			for (uint32_t k = 0; k < x->n; k++) st.push_back(x->in[k]);
		}
		std::sort(order.begin(), order.end(), [](const sk_expr *a, const sk_expr *b) { return a->serial < b->serial; });
		return order;
	}

	/* ---- the row axis of each value: from the outputs (axis 0) back to the operands ---- */
	/* x's row axis is a, holding rows * c elements (c > 1: the rows joined with the axes after them by a reshape) */
	bool set_ax(const sk_expr *x, int a, const std::function<bool(const sk_expr *)> &inside, int64_t c = 1)
	{
		if (a < 0) return true;
		if (!inside(x)) {   /* an operand: where its rows are (a run's sizes are checked against them: the launch) */
			auto it = lax.find(x);
			if (it == lax.end()) lax[x] = { a, c };
			else if (it->second != std::make_pair(a, c)) it->second = { -1, 0 };
			return true;
		}
		if (a >= x->t.ndim) return no(std::string("the rows of ") + op_names[x->op] + " are not on one axis");
		int64_t d = x->t.dims[a];
		if (N >= 0 ? d != N * c : d >= 0) return no(std::string("the rows of ") + op_names[x->op] + " are not on one axis");
		auto it = ax.find(x);
		if (it == ax.end() || it->second < 0) { ax[x] = a; mult[x] = c; return true; }
		if (it->second != a || mult[x] != c) return no(std::string("the rows of ") + op_names[x->op] + " are on two axes");
		return true;
	}
	/* the axis of operand x of y (rank ry) where y's axis r is, as an elementwise operand broadcast to y's shape (a dimension known only when it
	 * runs is taken as not broadcast: the launch checks the run's sizes) */
	int bc_ax(const sk_expr *y, const sk_expr *x, int r)
	{
		int a = r - (y->t.ndim - x->t.ndim);
		if (a < 0) return -1;
		if (y->t.dims[r] < 0) return x->t.dims[a] != 1 ? a : -1;
		return x->t.dims[a] == y->t.dims[r] && y->t.dims[r] > 1 ? a : -1;
	}
	bool propagate(const std::vector<const sk_expr *> &order, const std::function<bool(const sk_expr *)> &inside)
	{
		for (size_t i = order.size(); i-- > 0;) {
			const sk_expr *y = order[i];
			auto it = ax.find(y);
			int r = it == ax.end() ? -1 : it->second;
			const int64_t c = r >= 0 && mult.count(y) ? mult[y] : 1;
			if (y->op == SKOP_SCAN) {
				ScanX &s = scans[y];
				int ia = s.ax;
				for (uint32_t k = 0; k < y->n; k++) {
					int a = -1;
					if (ia >= 0) {
						if (k < s.nc) a = ia;
						else if (k < s.nc + s.nx) {   /* (round 3) a sequence without rows (the key tiles every row reads): no row axis */
							auto f = ax.find(s.params[k]);
							a = f == ax.end() || f->second < 0 ? -1 : f->second + 1;
						} else {
							auto f = ax.find(s.params[k]);
							a = f == ax.end() ? -1 : f->second;
						}
					}
					if (!set_ax(y->in[k], a, inside)) return false;
				}
				continue;
			}
			if (r < 0) continue;
			switch (y->op) {
			case SKOP_RESULT: {
				if (c != 1) return no("a scan's result whose rows a reshape joined");
				const sk_expr *sc = y->in[0];
				ScanX &s = scans[sc];
				int k = (int)y->iv[0], ia = k < (int)s.nc ? r : r - 1;
				if (ia < 0) return no("a scan along the rows");
				if (s.ax >= 0 && s.ax != ia) return no("a scan whose rows are on two axes");
				s.ax = ia;
				/* the body: from its roots, the row axis of the iteration's values */
				std::set<const sk_expr *> ps(s.params.begin(), s.params.end());
				auto in_body = [&](const sk_expr *b) { return !leaf_op(b) || ps.count(b); };
				std::vector<const sk_expr *> bo = collect(s.roots, in_body);
				for (size_t j = 0; j < s.roots.size(); j++) if (!set_ax(s.roots[j], ia, in_body)) return false;
				if (!propagate(bo, in_body)) return false;
				break;
			}
			case SKOP_PERMUTE_DIMS: if (!set_ax(y->in[0], (int)y->iv[r], inside, c)) return false; break;
			case SKOP_SLICE: case SKOP_FLIP: case SKOP_PAD:
				if (y->in[0]->t.dims[r] != y->t.dims[r] || c != 1) return no(std::string(op_names[y->op]) + " along the rows");
				if (y->op == SKOP_SLICE && y->t.dims[r] < 0 && (size_t)r * 4 + 3 < y->iv.size()) {   /* (rows known only when they run: all of them, in order) */
					const int64_t *v = &y->iv[(size_t)r * 4];
					if (!((v[3] & 1) || v[0] == 0) || v[2] != 1 || !(v[3] & 2)) return no("a slice of some of the rows, known only when it runs");
				}
				if (!set_ax(y->in[0], r, inside)) return false;
				break;
			case SKOP_RESHAPE: {
				/* x's axis that starts where y's row axis does (the same number of elements before it): it holds the rows times the elements
				 * after them in y over those after it in x (the rows joined with the axes after them when that is more than y's c) */
				const sk_expr *x = y->in[0];
				int64_t before = 1, after = 1;
				for (int a = 0; a < r; a++) { if (y->t.dims[a] < 0) return no("a reshape of a dimension known only when it runs before the rows"); before *= y->t.dims[a]; }
				for (int a = r + 1; a < y->t.ndim; a++) after *= y->t.dims[a];
				int64_t p = 1;
				int found = -1;
				for (int a = 0; a < x->t.ndim && p <= before; a++) {
					if (p == before && x->t.dims[a] != 1) { found = a; break; }
					if (x->t.dims[a] < 0) break;
					p *= x->t.dims[a];
				}
				int64_t xafter = 1;
				if (found >= 0) for (int a = found + 1; a < x->t.ndim; a++) { if (x->t.dims[a] < 0) { found = -1; break; } xafter *= x->t.dims[a]; }
				if (found < 0 || xafter == 0 || (c * after) % xafter) return no("a reshape that splits the rows");
				if (!set_ax(x, found, inside, c * after / xafter)) return false;
				break;
			}
			case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: {
				const sk_expr *x = y->in[0];
				bool keep = y->iv.size() > 0 && y->iv[0], all = y->iv.size() > 1 && y->iv[1] == 1;
				std::vector<bool> red((size_t)x->t.ndim, all);
				for (size_t j = 2; j < y->iv.size(); j++) red[(size_t)y->iv[j]] = true;
				int a = -1;
				if (keep) a = red[(size_t)r] ? -1 : r;
				else { int c = 0; for (int q = 0; q < x->t.ndim; q++) { if (red[(size_t)q]) continue; if (c == r) { a = q; break; } c++; } }
				if (a < 0) return no("a reduction over the rows");
				if (c != 1) return no("a reduction of rows a reshape joined");
				if (!set_ax(x, a, inside)) return false;
				break;
			}
			case SKOP_MATMUL: {
				if (c != 1) return no("a product of rows a reshape joined");
				for (uint32_t k = 0; k < 2; k++) {
					const sk_expr *x = y->in[k];
					int a = -1;
					if (r < y->t.ndim - 2) { int q = r - (y->t.ndim - x->t.ndim); if (q >= 0 && q < x->t.ndim - 2 && x->t.dims[q] != 1) a = q; }
					else if (r == y->t.ndim - 2) { if (k == 0) a = x->t.ndim - 2; }
					else if (k == 1) a = x->t.ndim - 1;
					if (!set_ax(x, a, inside)) return false;
				}
				break;
			}
			case SKOP_CONCAT:
				if ((int)y->iv[0] == r) return no("a concatenation along the rows");
				for (uint32_t k = 0; k < y->n; k++) if (!set_ax(y->in[k], r, inside, c)) return false;
				break;
			case SKOP_TAKE: {
				int a = (int)y->iv[0];
				const sk_expr *x = y->in[0], *ix = y->in[1];
				if (r < a) { if (!set_ax(x, r, inside, c)) return false; }
				else if (r < a + ix->t.ndim) { if (!set_ax(ix, r - a, inside, c)) return false; }
				else if (!set_ax(x, r - ix->t.ndim + 1, inside, c)) return false;
				break;
			}
			default:
				for (uint32_t k = 0; k < y->n; k++) if (!set_ax(y->in[k], bc_ax(y, y->in[k], r), inside, c)) return false;
			}
		}
		return true;
	}

	/* ---- code ---- */
	void line(const std::string &s) { body += std::string((size_t)ind, '\t') + s + "\n"; }
	std::string var(const char *type, const std::string &expr) { std::string v = "v" + std::to_string(++nv); line(std::string(type) + " " + v + " = " + expr + ";"); return v; }
	std::string *found(const std::string &k) { for (size_t i = memo.size(); i-- > 0;) { auto it = memo[i].find(k); if (it != memo[i].end()) return &it->second; } return nullptr; }
	void push() { memo.emplace_back(); }
	void pop() { memo.pop_back(); }
	/* an integer index expression as a name or a literal */
	std::string ix(const std::string &e)
	{
		if (is_lit(e) || is_ident(e)) return e;
		std::string k = "#" + e;
		if (std::string *v = found(k)) return *v;
		std::string v = "i" + std::to_string(++nv);
		line("int " + v + " = " + e + ";");
		memo.back()[k] = v;
		ixdef[v] = e;
		return v;
	}
	/* ---- (round 5) the operands read once ----
	 * A kernel of element-wise rows (no loop with state, no product) reads each element of its operands that a thread needs ONCE, at its start,
	 * into the thread's registers; the reductions and the results are then computed from registers and nothing is read between the barriers
	 * or after a store. Why: a thread waits for each read in turn, and a store ends the compiler's knowledge of what was read (an operand
	 * and a result may be the same memory, as far as it knows), so the three loops of add + rms_norm read the same elements three times
	 * and their constants once an element: measured on an RTX 3090 inside a captured run, 3.1 us a launch against 1.5 with one read
	 * (the operations apart: 3.1). The loops over a row that share their trip (the first such loop's count and step, at most 32 elements a
	 * thread) are written over `it`, the thread's it-th element; the reads go to a prologue as they are met (hoist_load), kept per operand
	 * and index. (compiler 4: 32, not 16: a row of up to 1024 is a warp's (the warp a row below), and a layer norm of 768, 24 elements a
	 * thread, read its operands four times, 227 us against torch.compile's 107 on an RTX 3090) */
	bool hoist_on = false, in_dom = false;
	int guarded = 0;   /* inside a branch of a concatenation or a padding */
	int64_t dom_C = 0, dom_stride = 0, dom_P = 0;
	size_t pro_at = 0;
	int nreg = 0;
	int64_t reg_elems = 0;
	std::map<std::string, std::string> ixdef, hoisted;
	std::string pro_decl, pro_scalar, pro_loop;
	void loop_open(int64_t C, int64_t stride, bool row_loop = false)
	{
		in_dom = false;
		if (row_loop && Q > 1) {   /* (sub-rows: the sub-row's C / Q elements of the row's C; e the row's element) */
			const int64_t c = C / Q;
			const std::string cs = std::to_string(c);
			if (hoist_on) {
				if (!dom_C) { int64_t P = (c + stride - 1) / stride; if (P <= 32) { dom_C = C; dom_stride = stride; dom_P = P; } else dom_C = -1; }
				in_dom = dom_C == C && dom_stride == stride;
			}
			if (in_dom) line("for (int it = 0; it < " + std::to_string(dom_P) + "; it++) { int e_ = lane + it * " + std::to_string(stride) + ";" + (c % stride ? " if (e_ >= " + cs + ") break;" : "") + " int e = sub * " + cs + " + e_;");
			else line("for (int e_ = lane; e_ < " + cs + "; e_ += " + std::to_string(stride) + ") { int e = sub * " + cs + " + e_;");
			ind++; push();
			return;
		}
		if (hoist_on) {
			if (!dom_C) { int64_t P = (C + stride - 1) / stride; if (P <= 32) { dom_C = C; dom_stride = stride; dom_P = P; } else dom_C = -1; }
			in_dom = dom_C == C && dom_stride == stride;
		}
		if (in_dom) line("for (int it = 0; it < " + std::to_string(dom_P) + "; it++) { int e = lane + it * " + std::to_string(stride) + ";" + (C % stride ? " if (e >= " + std::to_string(C) + ") break;" : ""));
		else line("for (int e = lane; e < " + std::to_string(C) + "; e += " + std::to_string(stride) + ") {");
		ind++; push();
	}
	void loop_close() { pop(); ind--; line("}"); in_dom = false; }
	/* an index expression with the names ix() gave written out: over e and row only (has_e: e is in it), or false */
	bool expand_ix(std::string &s, bool &has_e, int depth = 0)
	{
		std::string r;
		for (size_t i = 0; i < s.size();) {
			if (!isalpha((unsigned char)s[i]) && s[i] != '_') { r += s[i++]; continue; }
			size_t j = i;
			while (j < s.size() && (isalnum((unsigned char)s[j]) || s[j] == '_')) j++;
			std::string id = s.substr(i, j - i);
			i = j;
			if (id == "e") { has_e = true; r += id; continue; }
			if (id == "row" || id == "sub") { r += id; continue; }
			auto it = ixdef.find(id);
			if (it == ixdef.end() || depth > 8) return false;
			std::string d = it->second;
			if (!expand_ix(d, has_e, depth + 1)) return false;
			r += "(" + d + ")";
		}
		s = r;
		return true;
	}
	/* (round 5) the position of operand k's element at index I. Where the index along the operand's outermost axis is the row itself, the
	 * position is row * SK_RS_k + the rest: SK_RS_k is the operand's elements a row, or, where every read of the operand has this form
	 * and the target takes it, a parameter of the launch (the operand's row stride: a backend then hands a view whose rows lie apart,
	 * a slice of a wider product's rows, as it is, without a copy). rs_use: per operand bit 1 read so, bit 2 read otherwise */
	std::vector<int> rs_use;
	std::string leaf_at(int k, const sk_expr *x, const Idx &I)
	{
		if (rs_use.size() <= (size_t)k) rs_use.resize((size_t)k + 1, 0);
		const int a0 = first_axis(x->t, -1);
		bool inner = a0 >= 0 && a0 + 1 < x->t.ndim;
		for (int a = a0 + 1; inner && a < x->t.ndim; a++) if (x->t.dims[a] < 0) inner = false;
		if (inner && I[(size_t)a0] == "row") {
			Idx J = I;
			J[(size_t)a0] = "0";
			rs_use[(size_t)k] |= 1;
			return ix(add("row * SK_RS_" + std::to_string(k), lin(J, x->t)));
		}
		rs_use[(size_t)k] |= 2;
		return lin(I, x->t);
	}
	/* per operand: its elements a row where the launch gives its row stride, else 0 */
	std::vector<int64_t> row_strides() const
	{
		std::vector<int64_t> r(leaves.size(), 0);
		for (size_t k = 0; k < leaves.size() && k < rs_use.size(); k++) if (rs_use[k] == 1) { const Type &t = leaves[k].node->t; r[k] = per_row(t, first_axis(t, -1)); }
		return r;
	}
	/* the register that holds operand k at index I, its read added to the prologue; "" where it is read in place (an index that depends on
	 * a value, the registers full) */
	std::string hoist_load(int k, const sk_expr *x, const Idx &I)
	{
		Idx J = I;
		bool has_e = false;
		for (std::string &q : J) if (!expand_ix(q, has_e)) return "";
		std::string key = std::to_string(k);
		for (const std::string &q : J) key += "," + q;
		auto it = hoisted.find(key);
		if (it != hoisted.end()) return it->second;
		if (reg_elems + (has_e ? dom_P : 1) > 96) return "";
		std::string saved, lines;
		std::swap(saved, body);
		const int si = ind;
		ind = has_e ? 2 : 1;
		push();
		std::string ld = "LD_" + std::to_string(k) + "(" + leaf_at(k, x, J) + ")";
		pop();
		ind = si;
		std::swap(lines, body);
		std::swap(saved, body);
		std::string r = "r" + std::to_string(nreg++);
		const char *ct = ctname(leaves[(size_t)k].dtype);
		if (has_e) {
			pro_decl += std::string("\t") + ct + " " + r + "[" + std::to_string(dom_P) + "];\n";
			pro_loop += lines + "\t\t" + r + "[it] = " + ld + ";\n";
			r += "[it]";
			reg_elems += dom_P;
		} else {
			pro_scalar += lines + "\t" + ct + " " + r + " = " + ld + ";\n";
			reg_elems++;
		}
		return hoisted[key] = r;
	}
	std::string mul(const std::string &a, int64_t m) { if (a == "0" || m == 0) return "0"; if (m == 1) return a; if (is_lit(a)) return std::to_string(std::stoll(a) * m); return a + " * " + std::to_string(m); }
	std::string add(const std::string &a, const std::string &b) { if (a == "0") return b; if (b == "0") return a; if (is_lit(a) && is_lit(b)) return std::to_string(std::stoll(a) + std::stoll(b)); return "(" + a + " + " + b + ")"; }
	std::string lin(const Idx &I, const Type &t, int skip = -1)
	{
		std::vector<int64_t> s((size_t)t.ndim);
		int64_t m = 1;   /* (-1 past a dimension known only when it runs: no axis before it may be indexed) */
		for (int a = t.ndim - 1; a >= 0; a--) { s[(size_t)a] = m; if (a != skip && m >= 0) m = t.dims[a] < 0 ? -1 : m * t.dims[a]; }
		std::string r = "0";
		for (int a = 0; a < t.ndim; a++) {
			if (a == skip || t.dims[a] == 1) continue;
			if (s[(size_t)a] < 0) { if (I[(size_t)a] != "0") no("an index past a dimension known only when it runs"); continue; }
			r = add(r, mul(I[(size_t)a], s[(size_t)a]));
		}
		return ix(r);
	}
	/* the index of linear position e (an int expression) over t's axes but skip (set to `at`) */
	Idx delin(const std::string &e, const Type &t, int skip = -1, const std::string &at = "row")
	{
		Idx I((size_t)t.ndim, "0");
		int64_t m = 1;
		const int first = first_axis(t, skip);   /* (the outermost: no modulo; its size may be known only when it runs) */
		for (int a = t.ndim - 1; a >= 0; a--) {
			if (a == skip) { I[(size_t)a] = at; continue; }
			if (t.dims[a] == 1) continue;
			if (m < 0 || (a != first && t.dims[a] < 0)) { no("a position over a dimension known only when it runs"); return I; }
			std::string q = m == 1 ? e : "(" + e + ") / " + std::to_string(m);
			I[(size_t)a] = ix(a == first ? q : "(" + q + ") % " + std::to_string(t.dims[a]));
			m = t.dims[a] < 0 ? -1 : m * t.dims[a];
		}
		return I;
	}
	/* the elements of t but its axis a (-1: all of them); -1 when one of those is known only when it runs */
	static int64_t per_row(const Type &t, int a) { int64_t n = 1; for (int q = 0; q < t.ndim; q++) { if (q == a) continue; if (t.dims[q] < 0) return -1; n *= t.dims[q]; } return n; }
	static int first_axis(const Type &t, int skip) { for (int a = 0; a < t.ndim; a++) if (a != skip && t.dims[a] != 1) return a; return -1; }
	/* the index of operand x for y's index I, x broadcast to y's shape (right-aligned) */
	Idx bc(const Idx &I, const sk_expr *y, const sk_expr *x)
	{
		Idx J((size_t)std::max(x->t.ndim, 0), "0");
		int off = y->t.ndim - x->t.ndim;
		for (int a = 0; a < x->t.ndim; a++) if (x->t.dims[a] != 1 && a + off >= 0) J[(size_t)a] = I[(size_t)(a + off)];
		return J;
	}
	static std::string rnd(int dt, const std::string &e)
	{
		if (dt == SK_FLOAT16) return "sk_rh(" + e + ")";
		if (dt == SK_BFLOAT16) return "sk_rb(" + e + ")";
		return e;
	}
	/* value v (a computing expression of dtype from) as dtype to */
	static std::string conv(const std::string &v, int from, int to)
	{
		if (from == to) return v;
		int cf = ctype(from), ct = ctype(to);
		if (cf == ct) return ct == C_F ? rnd(to, v) : v;
		if (cf == C_B) return ct == C_F ? "(" + v + " ? 1.0f : 0.0f)" : std::string("(") + v + " ? " + ctname(to) + "(1) : " + ctname(to) + "(0))";
		if (ct == C_B) return "(" + v + " != " + (cf == C_F ? "0.0f" : std::string(ctname(from)) + "(0)") + ")";
		return rnd(to, std::string(ctname(to)) + "(" + v + ")");
	}
	int leaf(const sk_expr *x, int dt)
	{
		auto k = std::make_pair(x, x->t.dtype >= 0 ? x->t.dtype : dt);
		auto it = leaf_ix.find(k);
		if (it != leaf_ix.end()) return it->second;
		if (ctype(k.second) < 0) no(std::string("an operand of ") + dtname(k.second));
		leaves.push_back({ x, k.second });
		return leaf_ix[k] = (int)leaves.size() - 1;
	}
	/* operand k of y at index J, read as dtype want */
	std::string opnd(const sk_expr *y, uint32_t k, const Idx &J, int want)
	{
		const sk_expr *x = y->in[k];
		if (x->t.dtype < 0) {   /* a weak scalar: an operand of the kernel of the dtype it is read as */
			if (x->op != SKOP_CONSTANT) { no("a weak value that is not a scalar"); return "0"; }
			return val(x, J, want);
		}
		return conv(val(x, J, x->t.dtype), x->t.dtype, want);
	}
	/* the value of x at index I (dtype: x's; for a weak scalar the dtype dt) */
	std::string val(const sk_expr *x, const Idx &I, int dt = -1)
	{
		for (size_t b = binds.size(); b-- > 0;) { auto it = binds[b].find(x); if (it != binds[b].end()) return it->second(I); }
		if (auto st = stacked.find(x); st != stacked.end()) return st->second + "[" + I[0] + "]";
		if (mat.count(x)) {
			auto it = ax.find(x);
			int a = it == ax.end() ? -1 : it->second;
			if (mat_count[x] == 1 || (Q > 1 && mat_count[x] == Q)) return mat_name[x];
			return mat_name[x] + "[" + lin(I, x->t, a) + "]";
		}
		std::string key = std::to_string(x->serial) + ":" + std::to_string(dt);
		for (const std::string &s : I) key += "," + s;
		if (std::string *v = found(key)) return *v;
		std::string r = compute(x, I, dt);
		if (!is_ident(r) && r.rfind("float(", 0) != 0 && r.rfind("int(", 0) != 0 && r.rfind("int64_t(", 0) != 0 && r != "true" && r != "false")
			r = var(ctname(x->t.dtype >= 0 ? x->t.dtype : dt), r);
		memo.back()[key] = r;
		return r;
	}
	/* (compiler round 10) a small Int64 tensor made when building (the positions of a loop's tiles, the head of each) in a kernel with a
	 * loop: written into the code as its values, as the scalar constants of such a kernel are (round 3), not an operand of the node.
	 * The name of its table; "" where it stays an operand (more than 4096 positions, not in host memory). SKEIN_KERNEL_NO_TABLES=1:
	 * always an operand (measuring) */
	bool tables_on = false;   /* (a part of a joined kernel: its tables written whether it has a loop or not) */
	std::vector<std::pair<const sk_expr *, std::string>> tables;   /* (in the order met: the names are by position, so the source is the same for the same program) */
	std::string table_of(const sk_expr *x)
	{
		for (size_t k = 0; k < tables.size(); k++) if (tables[k].first == x) return "skt" + std::to_string(k);
		if (x->t.dtype != SK_INT64 || x->t.ndim < 1 || !x->tensor || getenv("SKEIN_KERNEL_NO_TABLES")) return "";
		const DLTensor &d = x->tensor->dl_tensor;
		int64_t n = 1;
		for (int a = 0; a < x->t.ndim; a++) { if (x->t.dims[a] < 0) return ""; n *= x->t.dims[a]; }
		if (n < 1 || n > 4096 || d.device.device_type != kDLCPU || !d.data || d.strides || d.dtype.code != kDLInt || d.dtype.bits != 64) return "";
		const int64_t *v = (const int64_t *)((const char *)d.data + d.byte_offset);
		const std::string name = "skt" + std::to_string(tables.size());
		std::string decl = "static const int64_t " + name + "[" + std::to_string(n) + "] = { ";
		for (int64_t q = 0; q < n; q++) decl += (q ? ", " : "") + (v[q] == INT64_MIN ? ilit(v[q], SK_INT64) : std::to_string(v[q]) + "ll");
		tables.push_back({ x, decl + " };\n" });
		return name;
	}
	std::string compute(const sk_expr *x, const Idx &I, int dt)
	{
		const int odt = x->t.dtype;
		if ((leaf_op(x) || !in_part(x)) && !(through && through->count(x))) {
			if (x->op == SKOP_CONSTANT && (lit_consts || (!binds.empty() && !top_level_leaf(x)))) {   /* a scan body's constants: fixed values of the body;
				                                                                                   * (round 3) and those of a kernel with a loop: the loop's first step is written before it, the same code */
				int d = odt >= 0 ? odt : dt;
				if (ctype(d) == C_F) return flit(x->fv);
				if (ctype(d) == C_B) return x->iv[0] ? "true" : "false";
				return ilit(x->iv[0], d);
			}
			if (x->op == SKOP_INPUT && !top_level_leaf(x)) { no("an input of a scan's body it does not know"); return "0"; }
			if (x->op == OP_TENSOR && (lit_consts || tables_on)) { std::string t = table_of(x); if (!t.empty()) return t + "[" + lin(I, x->t) + "]"; }
			int k = leaf(x, dt);
			if (in_dom && !guarded && binds.empty() && why.empty()) { std::string h = hoist_load(k, x, I); if (!h.empty()) return h; }
			return "LD_" + std::to_string(k) + "(" + leaf_at(k, x, I) + ")";
		}
		auto O = [&](uint32_t k, int want) { return opnd(x, k, bc(I, x, x->in[k]), want); };
		switch (x->op) {
		case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: return opnd(x, 0, bc(I, x, x->in[0]), odt);
		case SKOP_RESHAPE: {
			const sk_expr *a = x->in[0];
			/* (round 3) the axes the two shapes share in front and at the end keep their indices; only the axes between are joined and split
			 * (tiles of rows: [tiles, tile, d] of [n, d] is tiles * tile + row and the same column: no division per element) */
			bool known = true;
			for (int q = 0; q < x->t.ndim; q++) if (x->t.dims[q] < 0) known = false;
			for (int q = 0; q < a->t.ndim; q++) if (a->t.dims[q] < 0) known = false;
			if (known) {
				const int ny = x->t.ndim, na = a->t.ndim;
				int lead = 0, trail = 0;
				while (lead < ny && lead < na && x->t.dims[lead] == a->t.dims[lead]) lead++;
				while (trail < ny - lead && trail < na - lead && x->t.dims[ny - 1 - trail] == a->t.dims[na - 1 - trail]) trail++;
				Type ym, am;
				ym.ndim = ny - lead - trail; am.ndim = na - lead - trail;
				Idx IM;
				for (int q = 0; q < ym.ndim; q++) { ym.dims[q] = x->t.dims[lead + q]; IM.push_back(I[(size_t)(lead + q)]); }
				for (int q = 0; q < am.ndim; q++) am.dims[q] = a->t.dims[lead + q];
				Idx J(I.begin(), I.begin() + lead);
				if (am.ndim > 0) {
					Idx JM = delin(ym.ndim > 0 ? lin(IM, ym) : std::string("0"), am, -1);
					J.insert(J.end(), JM.begin(), JM.end());
				}
				J.insert(J.end(), I.end() - trail, I.end());
				return opnd(x, 0, J, odt);
			}
			std::string e = lin(I, x->t);
			return opnd(x, 0, delin(e, a->t), odt);
		}
		case SKOP_PERMUTE_DIMS: {
			Idx J((size_t)x->t.ndim);
			for (int a = 0; a < x->t.ndim; a++) J[(size_t)x->iv[(size_t)a]] = I[(size_t)a];
			return opnd(x, 0, J, odt);
		}
		case SKOP_SLICE: {
			const sk_expr *a = x->in[0];
			Idx J = I;
			for (size_t q = 0; q * 4 + 3 < x->iv.size() && (int)q < a->t.ndim; q++) {
				int64_t first = 0, step = x->iv[q * 4 + 2];
				if (a->t.dims[q] < 0) first = (x->iv[q * 4 + 3] & 1) ? 0 : x->iv[q * 4];   /* (supported(): from the start) */
				else slice_range(a->t.dims[q], x->iv[q * 4], x->iv[q * 4 + 1], step, (int)(x->iv[q * 4 + 3] & 3), &first);
				J[q] = ix(add(mul(I[q], step), std::to_string(first)));
			}
			return opnd(x, 0, J, odt);
		}
		case SKOP_FLIP: {
			Idx J = I;
			for (int64_t a : x->iv) J[(size_t)a] = ix(std::to_string(x->t.dims[a] - 1) + " - " + I[(size_t)a]);
			return opnd(x, 0, J, odt);
		}
		case SKOP_CONCAT: case SKOP_PAD: {
			/* (what is read inside is read only where its branch is taken: the index is outside the operand elsewhere, so those reads
			 * stay in their branch and are not moved to the kernel's start) */
			struct Guard { int &g; Guard(int &x) : g(x) { g++; } ~Guard() { g--; } } guard(guarded);
			std::string r = "v" + std::to_string(++nv);
			line(std::string(ctname(odt)) + " " + r + ";");
			if (x->op == SKOP_CONCAT) {
				int c = (int)x->iv[0];
				int64_t off = 0;
				for (uint32_t k = 0; k < x->n; k++) {
					int64_t n = x->in[k]->t.dims[c];
					line(std::string(k ? "else " : "") + (k + 1 < x->n ? "if (" + I[(size_t)c] + " < " + std::to_string(off + n) + ") " : "") + "{");
					ind++; push();
					Idx J = I;
					J[(size_t)c] = ix(off ? I[(size_t)c] + " - " + std::to_string(off) : I[(size_t)c]);
					line(r + " = " + opnd(x, k, J, odt) + ";");
					pop(); ind--;
					line("}");
					off += n;
				}
			} else {
				const sk_expr *a = x->in[0];
				std::string cond;
				Idx J = I;
				for (int q = 0; q < a->t.ndim; q++) {
					int64_t lo = x->iv[(size_t)q * 2];
					if (lo == 0 && x->iv[(size_t)q * 2 + 1] == 0) continue;
					J[(size_t)q] = ix(add(I[(size_t)q], std::to_string(-lo)));
					std::string c = J[(size_t)q] + " >= 0 && " + J[(size_t)q] + " < " + std::to_string(a->t.dims[q]);
					cond += (cond.empty() ? "" : " && ") + c;
				}
				std::string pv = ctype(odt) == C_F ? flit(x->fv) : ctype(odt) == C_B ? (x->iv[x->iv.size() - 1] ? "true" : "false") : ilit(x->iv[x->iv.size() - 1], odt);
				line("if (" + (cond.empty() ? std::string("true") : cond) + ") {");
				ind++; push();
				line(r + " = " + opnd(x, 0, J, odt) + ";");
				pop(); ind--;
				line("} else " + r + " = " + pv + ";");
			}
			return r;
		}
		case SKOP_TAKE: {
			int a = (int)x->iv[0];
			const sk_expr *d = x->in[0], *ixe = x->in[1];
			Idx K(I.begin() + a, I.begin() + a + ixe->t.ndim);
			std::string p = opnd(x, 1, K, SK_INT32);
			int64_t n = d->t.dims[a];
			std::string q = ix("clamp(" + p + " < 0 ? " + p + " + " + std::to_string(n) + " : " + p + ", 0, " + std::to_string(n - 1) + ")");
			Idx J;
			for (int k = 0; k < a; k++) J.push_back(I[(size_t)k]);
			J.push_back(q);
			for (int k = a + ixe->t.ndim; k < x->t.ndim; k++) J.push_back(I[(size_t)k]);
			return opnd(x, 0, J, odt);
		}
		case SKOP_FULL: {
			if (ctype(odt) == C_F) return flit(x->fv);
			int64_t v = x->iv.empty() ? 0 : x->iv[x->iv.size() - 1];
			return ctype(odt) == C_B ? (v ? "true" : "false") : ilit(v, odt);
		}
		case SKOP_ARANGE: {
			if (x->iv[3] == 1) {
				double s, st;
				memcpy(&s, &x->iv[0], 8); memcpy(&st, &x->iv[2], 8);
				return rnd(odt, "float(" + dlit(s) + " + double(" + I[0] + ") * " + dlit(st) + ")");
			}
			return conv(add(ilit(x->iv[0], SK_INT64), "int64_t(" + I[0] + ") * " + ilit(x->iv[2], SK_INT64)), SK_INT64, odt);
		}
		case SKOP_CAST: {
			int from = x->in[0]->t.dtype >= 0 ? x->in[0]->t.dtype : default_dtype(x->in[0]->t.weak);
			if (ctype(from) < 0) { no(std::string("a cast from ") + dtname(from)); return "0"; }
			return conv(opnd(x, 0, bc(I, x, x->in[0]), from), from, odt);
		}
		case SKOP_NEG: return rnd(odt, "-" + O(0, odt));
		case SKOP_EXP: return rnd(odt, "exp(" + O(0, odt) + ")");
		case SKOP_LOG: return rnd(odt, "log(" + O(0, odt) + ")");
		case SKOP_SQRT: return rnd(odt, "sqrt(" + O(0, odt) + ")");
		case SKOP_SIN: return rnd(odt, "sin(" + O(0, odt) + ")");
		case SKOP_COS: return rnd(odt, "cos(" + O(0, odt) + ")");
		case SKOP_TANH: return rnd(odt, "tanh(" + O(0, odt) + ")");
		case SKOP_ERF: return rnd(odt, "sk_erf(" + O(0, odt) + ")");
		case SKOP_SIGMOID: return rnd(odt, "1.0f / (1.0f + exp(-" + O(0, odt) + "))");
		case SKOP_RECIPROCAL: return rnd(odt, "1.0f / " + O(0, odt));
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD:
		case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: {
			std::string a = O(0, odt), b = O(1, odt);
			bool f = ctype(odt) == C_F;
			switch (x->op) {
			case SKOP_ADD: return rnd(odt, a + " + " + b);
			/* (x - x: Slang folds it to 0 whatever the floating point mode, where it is NaN for NaN and infinity: the test of IsFinite; an opaque source text) */
			case SKOP_SUB: if (f && a == b) { uses_sub0 = true; return rnd(odt, "sk_sub0(" + a + ")"); } return rnd(odt, a + " - " + b);
			case SKOP_MUL: return rnd(odt, a + " * " + b);
			case SKOP_DIV: return rnd(odt, a + " / " + b);
			case SKOP_POW: return rnd(odt, "pow(" + a + ", " + b + ")");
			case SKOP_MAXIMUM: return ctype(odt) == C_B ? "(" + a + " || " + b + ")" : f ? "sk_max(" + a + ", " + b + ")" : "max(" + a + ", " + b + ")";
			case SKOP_FLOOR_DIVIDE: return f ? rnd(odt, "sk_fdiv(" + a + ", " + b + ")") : std::string("sk_idiv_") + ctname(odt) + "(" + a + ", " + b + ")";
			case SKOP_REMAINDER: return f ? rnd(odt, "sk_fmodp(" + a + ", " + b + ")") : std::string("sk_imod_") + ctname(odt) + "(" + a + ", " + b + ")";
			case SKOP_FMOD: return f ? rnd(odt, "fmod(" + a + ", " + b + ")") : "(" + b + " == 0 ? " + ctname(odt) + "(0) : SK_SREM(" + a + ", " + b + "))";
			case SKOP_BITWISE_AND: return "(" + a + (ctype(odt) == C_B ? " && " : " & ") + b + ")";
			case SKOP_BITWISE_OR: return "(" + a + (ctype(odt) == C_B ? " || " : " | ") + b + ")";
			default: return "(" + a + (ctype(odt) == C_B ? " != " : " ^ ") + b + ")";
			}
		}
		case SKOP_LESS: case SKOP_EQUAL: {
			Type ts[2] = { x->in[0]->t, x->in[1]->t };
			Err e;
			int w = resolve(ts, 2, &e);
			if (w < 0 || ctype(w) < 0) { no("a comparison of values of no common dtype the generator knows"); return "false"; }
			return "(" + O(0, w) + (x->op == SKOP_LESS ? " < " : " == ") + O(1, w) + ")";
		}
		case SKOP_WHERE: return "(" + O(0, SK_BOOL) + " ? " + O(1, odt) + " : " + O(2, odt) + ")";
		}
		no(std::string("the generator does not know ") + op_names[x->op]);
		return "0";
	}
	std::map<const sk_expr *, std::vector<const sk_expr *>> results_of_scan;
	std::set<const sk_expr *> top_leaves;   /* the part's own operands (not a scan body's Inputs and constants) */
	bool top_level_leaf(const sk_expr *x) const { return top_leaves.count(x) > 0; }

	/* ---- the phases ---- */
	std::string identity(int op, int dt)
	{
		int c = ctype(dt);
		if (op == SKOP_SUM) return c == C_F ? "0.0f" : c == C_B ? "false" : std::string(ctname(dt)) + "(0)";
		if (op == SKOP_PROD) return c == C_F ? "1.0f" : c == C_B ? "true" : std::string(ctname(dt)) + "(1)";
		return c == C_F ? "(-1.0f / 0.0f)" : c == C_B ? "false" : ilit(c == C_I32 ? INT32_MIN : INT64_MIN, dt);
	}
	std::string combine(int op, int dt, const std::string &a, const std::string &b)
	{
		int c = ctype(dt);
		if (op == SKOP_SUM) return c == C_B ? "(" + a + " || " + b + ")" : a + " + " + b;
		if (op == SKOP_PROD) return c == C_B ? "(" + a + " && " + b + ")" : a + " * " + b;
		return c == C_F ? "sk_max(" + a + ", " + b + ")" : c == C_B ? "(" + a + " || " + b + ")" : "max(" + a + ", " + b + ")";
	}
	bool reduction(const sk_expr *m)
	{
		const sk_expr *x = m->in[0];
		int dt = m->t.dtype;
		int a = ax.count(m) ? ax[m] : -1, xa = -1;
		if (a >= 0 && mult.count(m) && mult[m] != 1) return no("a reduction of rows a reshape joined");
		bool keep = m->iv.size() > 0 && m->iv[0], all = m->iv.size() > 1 && m->iv[1] == 1;
		std::vector<bool> red((size_t)x->t.ndim, all);
		for (size_t j = 2; j < m->iv.size(); j++) red[(size_t)m->iv[j]] = true;
		if (a >= 0) {
			if (keep) xa = a;
			else { int c = 0; for (int q = 0; q < x->t.ndim; q++) { if (red[(size_t)q]) continue; if (c == a) { xa = q; break; } c++; } }
		}
		int64_t K = 1;
		Type kt;   /* the reduced axes */
		kt.ndim = 0;
		std::vector<int> kax;
		for (int q = 0; q < x->t.ndim; q++) if (red[(size_t)q]) { if (x->t.dims[q] < 0) return no("a reduction over a dimension known only when it runs"); K *= x->t.dims[q]; kt.dims[kt.ndim++] = x->t.dims[q]; kax.push_back(q); }
		int64_t M = per_row(m->t, a);
		if (M < 0) return no("a reduction whose results per row are known only when it runs");
		std::string name = "m" + std::to_string(nreductions++);
		mat_count[m] = M;
		const char *ct = ctname(dt);
		const bool sum16 = ctype(dt) == C_F;   /* (accumulated in float, rounded to the dtype at the end) */
		/* the operand's index for result index MI (over m's axes) and reduced position k */
		auto xidx = [&](const Idx &MI, const Idx &KI) {
			Idx J((size_t)x->t.ndim, "0");
			int c = 0, r = 0;
			for (int q = 0; q < x->t.ndim; q++) {
				if (red[(size_t)q]) { J[(size_t)q] = KI[(size_t)r++]; if (keep) c++; }
				else J[(size_t)q] = MI[(size_t)c++];
			}
			return J;
		};
		if (M == 1 || (Q > 1 && M == Q)) {   /* (sub-rows: one result a sub-row) */
			if (!(T == 32 && (ctype(dt) == C_F || ctype(dt) == C_I32))) {
				globals += "groupshared " + std::string(ct) + " sh_" + name + "[" + std::to_string(T) + "];\n";
				shared_bytes += (int64_t)T * (ctype(dt) == C_I64 ? 8 : 4);
			}
			line(std::string(ct) + " " + name + ";");
			line("{");
			ind++; push();
			line(std::string(ct) + " acc = " + identity(m->op, dt) + ";");
			Idx MI((size_t)m->t.ndim, "0"), KI;
			if (Q > 1) {   /* (sub-rows: e the row's element, as the row's loops have it, so the operands read once serve both) */
				loop_open(M * K, T, true);
				MI = delin(ix("(e) / " + std::to_string(K)), m->t, a);
				KI = delin(ix("(e) % " + std::to_string(K)), kt, -1);
			} else {
				loop_open(K, T);
				if (a >= 0) MI[(size_t)a] = "row";
				KI = delin("e", kt, -1);
			}
			std::string v = opnd(m, 0, xidx(MI, KI), dt);
			line("acc = " + combine(m->op, dt, "acc", v) + ";");
			loop_close();
			if (T == 32 && (ctype(dt) == C_F || ctype(dt) == C_I32)) {   /* (compiler 4) one warp: the butterfly leaves every lane the sum, no group memory */
				line("for (int s = 16; s > 0; s >>= 1) acc = " + combine(m->op, dt, "acc", "sk_shfl(acc, (lane & 31) ^ s)") + ";");
				line(name + " = " + (sum16 ? rnd(dt, "acc") : "acc") + ";");
			} else if (ctype(dt) == C_F || ctype(dt) == C_I32) {
				/* (round 2) within each warp of 32 by exchanging registers (a butterfly: every lane ends with the warp's result), then the warps'
				 * results by the first warp: two barriers, where the tree over the group took one per level */
				const std::string sh = "sh_" + name, bf = "for (int s = 16; s > 0; s >>= 1) acc = " + combine(m->op, dt, "acc", "sk_shfl(acc, (lane & 31) ^ s)") + ";";
				line(bf);
				line("if ((lane & 31) == 0) " + sh + "[lane >> 5] = acc;");
				line("GroupMemoryBarrierWithGroupSync();");
				line("if (lane < 32) { acc = lane < " + std::to_string(T / 32) + " ? " + sh + "[lane] : " + identity(m->op, dt) + "; " + bf + " if (lane == 0) " + sh + "[0] = acc; }");
				line("GroupMemoryBarrierWithGroupSync();");
			} else {
				line("sh_" + name + "[lane] = acc;");
				line("GroupMemoryBarrierWithGroupSync();");
				line("for (int s = " + std::to_string(T / 2) + "; s > 0; s >>= 1) { if (lane < s) sh_" + name + "[lane] = " + combine(m->op, dt, "sh_" + name + "[lane]", "sh_" + name + "[lane + s]") + "; GroupMemoryBarrierWithGroupSync(); }");
			}
			if (!(T == 32 && (ctype(dt) == C_F || ctype(dt) == C_I32))) line(name + " = " + (sum16 ? rnd(dt, "sh_" + name + "[0]") : "sh_" + name + "[0]") + ";");
			pop(); ind--;
			line("}");
		} else if (hoist_on && (ctype(dt) == C_F || ctype(dt) == C_I32) && K % 32 == 0 && M * (K / 32) <= 4096 && M * K < ((int64_t)1 << 30)) {
			/* (round 5) several results a row, each over a multiple of 32 elements: the group's threads take the row's M * K reduced
			 * elements in turn, each warp's 32 are of one result and joined by exchanging registers, the warps' parts are kept in the
			 * group's memory and each result is joined from its K / 32 parts by one thread. Before, thread o read the K elements of
			 * result o one after the other and the other threads waited: the q and k norms of a decode step (16 and 8 results of 128
			 * elements a row) ran 16 and 8 of their 256 threads, each waiting for 128 reads in turn */
			const int64_t KW = K / 32;
			const std::string part = "sh_" + name + "p";
			globals += "groupshared " + std::string(ct) + " " + part + "[" + std::to_string(M * KW) + "];\n";
			shared_bytes += M * KW * 4;
			name = sh_alloc(name, ct, M, m, 4);
			loop_open(M * K, T);
			Idx MI = delin(ix("(e) / " + std::to_string(K)), m->t, a);
			std::string v = opnd(m, 0, xidx(MI, delin(ix("(e) % " + std::to_string(K)), kt, -1)), dt);
			line(std::string(ct) + " acc = " + v + ";");
			line("for (int s = 16; s > 0; s >>= 1) acc = " + combine(m->op, dt, "acc", "sk_shfl(acc, (lane & 31) ^ s)") + ";");
			line("if ((lane & 31) == 0) " + part + "[(e) / 32] = acc;");
			loop_close();
			line("GroupMemoryBarrierWithGroupSync();");
			line("for (int o = lane; o < " + std::to_string(M) + "; o += " + std::to_string(T) + ") { " + ct + " acc = " + identity(m->op, dt) + "; for (int j = 0; j < " + std::to_string(KW) + "; j++) acc = " + combine(m->op, dt, "acc", part + "[o * " + std::to_string(KW) + " + j]") + "; " + name + "[o] = " + (sum16 ? rnd(dt, "acc") : std::string("acc")) + "; }");
			line("GroupMemoryBarrierWithGroupSync();");
		} else {
			if (M * (ctype(dt) == C_I64 ? 8 : 4) > (1 << 20)) return no("a reduction of more than 1 MiB per row");
			name = sh_alloc(name, ct, M, m, ctype(dt) == C_I64 ? 8 : 4);
			line("for (int o = lane; o < " + std::to_string(M) + "; o += " + std::to_string(T) + ") {");
			ind++; push();
			Idx MI = delin("o", m->t, a);
			line(std::string(ct) + " acc = " + identity(m->op, dt) + ";");
			line("for (int e = 0; e < " + std::to_string(K) + "; e++) {");
			ind++; push();
			std::string v = opnd(m, 0, xidx(MI, delin("e", kt, -1)), dt);
			line("acc = " + combine(m->op, dt, "acc", v) + ";");
			pop(); ind--;
			line("}");
			line(name + "[o] = " + (sum16 ? rnd(dt, "acc") : std::string("acc")) + ";");
			pop(); ind--;
			line("}");
			line("GroupMemoryBarrierWithGroupSync();");
		}
		(void)xa;
		mat_name[m] = name;
		mat.insert(m);
		return why.empty();
	}
	/* (round 3) the arrays of the group's memory, shared: one whose value is no longer read (the first step of a loop, written before the loop,
	 * once the loop's state is set; a step's own values after the loop) serves a later value of the same type. Without it FlashAttention
	 * in tiles of 32 x 32 of dimension 64 held its first step's products twice and passed the 48 KiB a group has on CUDA.
	 * (round 13) Which values share an array is decided when the whole kernel is written (sh_layout), from when each value is made and
	 * when it is last read: before, a value took a free array as it was made, and only one of exactly its size. A loop over tiles
	 * whose last tile is shorter runs its steps twice, the short tile's values of 31 x 32 after the full tiles' of 32 x 32: lengths
	 * ending in a tile of 30 or 31 (126, 127, 191 tokens) passed the 48 KiB by 512 bytes and were no kernel, where 124 tokens were */
	struct ShArr { std::string name, ct; int64_t n, bytes; const sk_expr *node; bool free; int born, died; };
	std::vector<ShArr> sharr;
	int sh_clock = 0;
	std::string sh_alloc(const std::string &name0, const char *ct, int64_t n, const sk_expr *node, int64_t bytes)
	{
		std::string name = name0;
		for (const ShArr &a : sharr) if (a.name == name) { name = name0 + "_" + std::to_string(sharr.size()); break; }
		globals += "groupshared " + std::string(ct) + " " + name + "[" + std::to_string(n) + "];\n";
		shared_bytes += n * bytes;
		sharr.push_back({ name, ct, n, bytes, node, false, ++sh_clock, INT_MAX });
		return name;
	}
	void sh_free(ShArr &a, int at) { a.free = true; a.died = at; }
	/* the values' arrays: the largest value first, each into an array of its type that no value alive at the same time has (every
	 * array there is at least as large), else its own. The code names the arrays the values share */
	void sh_layout()
	{
		if (sharr.size() < 2) return;
		std::vector<size_t> by(sharr.size());
		for (size_t k = 0; k < by.size(); k++) by[k] = k;
		std::stable_sort(by.begin(), by.end(), [&](size_t x, size_t y) { return sharr[x].n > sharr[y].n; });
		std::vector<std::vector<size_t>> slots;
		std::map<std::string, std::string> nm;
		for (size_t k : by) {
			const ShArr &a = sharr[k];
			size_t to = slots.size();
			for (size_t q = 0; q < slots.size(); q++) {
				bool fits = sharr[slots[q][0]].ct == a.ct;
				for (size_t m = 0; fits && m < slots[q].size(); m++) { const ShArr &o = sharr[slots[q][m]]; if (a.born < o.died && o.born < a.died) fits = false; }
				if (fits) to = q;   /* (the smallest of them: the last) */
			}
			if (to == slots.size()) { slots.push_back({ k }); continue; }
			const std::string decl = "groupshared " + a.ct + " " + a.name + "[" + std::to_string(a.n) + "];\n";
			const size_t at = globals.find(decl);
			if (at == std::string::npos) { slots.push_back({ k }); continue; }
			globals.erase(at, decl.size());
			shared_bytes -= a.n * a.bytes;
			nm[a.name] = sharr[slots[to][0]].name;
			slots[to].push_back(k);
		}
		if (nm.empty()) return;
		std::string r;
		for (size_t p0 = 0; p0 < body.size(); ) {
			const unsigned char c = (unsigned char)body[p0];
			if (!(isalpha(c) || c == '_')) { r += body[p0++]; continue; }
			size_t e = p0;
			while (e < body.size() && (isalnum((unsigned char)body[e]) || body[e] == '_')) e++;
			const std::string id = body.substr(p0, e - p0);
			auto it = nm.find(id);
			r += it == nm.end() ? id : it->second;
			p0 = e;
		}
		body = r;
	}
	/* the arrays whose values nothing read after scan `sn`'s state is set: free */
	void sh_release_before(const sk_expr *sn)
	{
		std::set<const sk_expr *> live, seen, held_nodes;
		for (const ShArr &a : sharr) if (!a.free) held_nodes.insert(a.node);
		std::vector<const sk_expr *> st(outs.begin(), outs.end());
		const ScanX &s = scans[sn];
		while (!st.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (!seen.insert(x).second || !region.count(x)) continue;
			if (held_nodes.count(x)) { live.insert(x); continue; }   /* (kept: what it was made of is not read again) */
			if (x == sn) { for (uint32_t k = s.nc; k < x->n; k++) st.push_back(x->in[k]); continue; }   /* (its starting state is set; the rest is read at every step) */
			for (uint32_t k = 0; k < x->n; k++) st.push_back(x->in[k]);
		}
		const int at = ++sh_clock;
		for (ShArr &a : sharr) if (!a.free && !live.count(a.node)) sh_free(a, at);
	}

	/* (round 3) a value kept in the group's memory: its elements of a row, each computed by one thread */
	bool keep_shared(const sk_expr *x, const std::string &name0, const std::function<std::string(const Idx &)> &value, const std::function<void(const std::string &)> &units = nullptr, const std::function<void(const std::string &)> &coop = nullptr, const std::function<void(const std::string &)> &blocks = nullptr)
	{
		int a = ax.count(x) ? ax[x] : -1;
		if (a >= 0 && mult.count(x) && mult[x] != 1) { std::string sh; for (int q = 0; q < x->t.ndim; q++) sh += (q ? ", " : "") + std::to_string(x->t.dims[q]); return no(std::string("a value kept per row whose rows a reshape joined (") + op_names[x->op] + " [" + sh + "], rows on axis " + std::to_string(a) + " x " + std::to_string(mult[x]) + ")"); }
		const int64_t M = per_row(x->t, a);
		const int dt = x->t.dtype;
		if (M < 0) return no("a value kept per row whose size is known only when it runs");
		if (M * (ctype(dt) == C_I64 ? 8 : 4) > (1 << 20)) return no("a value of more than 1 MiB per row");
		const std::string name = sh_alloc(name0, ctname(dt), M, x, ctype(dt) == C_I64 ? 8 : 4);
		if (units) { line("#if defined(SK_MMA)"); units(name); }   /* (the target's matrix units where it has them: product()) */
		if (units && coop) { line("#elif defined(SK_COOP)"); coop(name); }
		if (units) line("#else");
		if (blocks) blocks(name);   /* (a product: a block of results a thread, product()) */
		else {
			line("for (int o = lane; o < " + std::to_string(M) + "; o += " + std::to_string(T) + ") {");
			ind++; push();
			std::string v = value(delin("o", x->t, a));
			line(name + "[o] = " + v + ";");
			pop(); ind--;
			line("}");
		}
		if (units) line("#endif");
		line("GroupMemoryBarrierWithGroupSync();");
		mat_name[x] = M == 1 ? name + "[0]" : name;
		mat_count[x] = M;
		mat.insert(x);
		return why.empty();
	}
	/* (round 3) a product a @ b of the row's values: each element of the result by one thread, a loop over the inner dimension, accumulated in
	 * Float32 and rounded once.
	 * Where the target has matrix units and the product can use them, the same product by them (the code carries both; SK_MMA, which
	 * sk_kernel_compile defines for a target that has the units, picks). CUDA's tensor cores (mma.sync m16n8k16, Float16 operands, Float32
	 * accumulation; compute capability 8.0 on): a warp computes a block of 16 x 8 results, 16 of the inner dimension a step, each thread holding
	 * its 8 elements of a's block and 4 of b's (the instruction's layout: thread l of the warp, g = l / 4, t = l % 4, holds a[g | g + 8][2t, 2t + 1 |
	 * 2t + 8, 2t + 9], b[2t, 2t + 1 | 2t + 8, 2t + 9][g] and results [g | g + 8][2t, 2t + 1]). Only where BOTH operands' values are Float16's
	 * (Float16 values, or casts of them: f32(q) @ f32(k).transpose() of Float16 q and k): then the units' result is the Float32 product of the
	 * same numbers, in another order of summation. A Float32 operand keeps the arithmetic loop: rounding it to use the units is the code's
	 * to ask for (f16(p) @ v), never the compiler's. Any static sizes: a block past the product's edge holds zeros */
	std::map<const sk_expr *, const sk_expr *> param_src;   /* a loop body's parameter that is a value of outside the loop: that value */
	bool f16_valued(const sk_expr *x)
	{
		for (;;) {
			if (x->t.dtype == SK_FLOAT16) return true;
			auto ps = param_src.find(x);
			if (ps != param_src.end()) { x = ps->second; continue; }   /* (f32(q) made before the loop and read in it) */
			if (x->op != SKOP_CAST && x->op != SKOP_TAKE && x->op != SKOP_RESHAPE && x->op != SKOP_PERMUTE_DIMS && x->op != SKOP_SLICE && x->op != SKOP_BROADCAST_TO && x->op != SKOP_CONTIGUOUS) return false;
			x = x->in[0];
		}
	}
	bool uses_mma = false, uses_coop = false;
	int ncoop = 0;
	int64_t coop_bytes = 0, coop_pad = 0;
	bool product(const sk_expr *m)
	{
		const sk_expr *A = m->in[0], *B = m->in[1];
		const int64_t K = A->t.dims[A->t.ndim - 1];
		if (K < 0) return no("a product over a dimension known only when it runs");
		const int dt = m->t.dtype, nd = m->t.ndim;
		auto operands = [&](const Idx &MI, const std::string &e, Idx &JA, Idx &JB) {
			JA.assign((size_t)A->t.ndim, "0"); JB.assign((size_t)B->t.ndim, "0");
			for (int q = 0; q < A->t.ndim - 2; q++) if (A->t.dims[q] != 1) JA[(size_t)q] = MI[(size_t)(q + nd - A->t.ndim)];
			for (int q = 0; q < B->t.ndim - 2; q++) if (B->t.dims[q] != 1) JB[(size_t)q] = MI[(size_t)(q + nd - B->t.ndim)];
			JA[(size_t)A->t.ndim - 2] = MI[(size_t)nd - 2]; JA[(size_t)A->t.ndim - 1] = e;
			JB[(size_t)B->t.ndim - 2] = e; JB[(size_t)B->t.ndim - 1] = MI[(size_t)nd - 1];
		};
		const int a = ax.count(m) ? ax[m] : -1;
		const int64_t R = nd >= 2 ? m->t.dims[nd - 2] : -1, C = nd >= 2 ? m->t.dims[nd - 1] : -1, all = per_row(m->t, a);
		std::function<void(const std::string &)> units;
		if (R > 0 && C > 0 && all > 0 && a < nd - 2 && A->t.ndim >= 2 && B->t.ndim >= 2 && f16_valued(A) && f16_valued(B) && !getenv("SKEIN_KERNEL_NO_UNITS"))
			units = [&, a, R, C, all](const std::string &name) {   /* (a size that is no multiple of the block's: zeros around it, its results not written) */
				const std::string sR = std::to_string(R), sC = std::to_string(C), sK = std::to_string(K);
				const int64_t nbc = (C + 7) / 8, nbr = (R + 15) / 16;
				uses_mma = true;
				line("for (int blk = lane / 32; blk < " + std::to_string(all / (R * C) * nbc * nbr) + "; blk += " + std::to_string(T / 32) + ") {");
				ind++; push();
				line("int g = (lane % 32) >> 2, t4 = (lane % 32) & 3;");
				line("int bc = blk % " + std::to_string(nbc) + ", br = (blk / " + std::to_string(nbc) + ") % " + std::to_string(nbr) + ", ld = blk / " + std::to_string(nbc * nbr) + ";");
				line("float4 d = float4(0.0f, 0.0f, 0.0f, 0.0f);");
				line("for (int k0 = 0; k0 < " + sK + "; k0 += 16) {");
				ind++; push();
				line("float fa[8];");
				line("float fb[4];");
				Idx JA, JB;
				line("for (int u = 0; u < 8; u++) {");
				ind++; push();
				line("int ra = br * 16 + g + ((u >> 1) & 1) * 8, ea = k0 + 2 * t4 + (u >> 2) * 8 + (u & 1);");
				line("bool ina = ra < " + sR + " && ea < " + sK + ";");
				line("ea = min(ea, " + std::to_string(K - 1) + ");");
				line("int oa = (ld * " + sR + " + min(ra, " + std::to_string(R - 1) + ")) * " + sC + ";");
				operands(delin("oa", m->t, a), "ea", JA, JB);
				line("fa[u] = ina ? " + opnd(m, 0, JA, SK_FLOAT32) + " : 0.0f;");
				pop(); ind--;
				line("}");
				line("for (int u = 0; u < 4; u++) {");
				ind++; push();
				line("int cb = bc * 8 + g, eb = k0 + 2 * t4 + (u >> 1) * 8 + (u & 1);");
				line("bool inb = cb < " + sC + " && eb < " + sK + ";");
				line("eb = min(eb, " + std::to_string(K - 1) + ");");
				line("int ob = ld * " + std::to_string(R * C) + " + min(cb, " + std::to_string(C - 1) + ");");
				operands(delin("ob", m->t, a), "eb", JA, JB);
				line("fb[u] = inb ? " + opnd(m, 1, JB, SK_FLOAT32) + " : 0.0f;");
				pop(); ind--;
				line("}");
				line("d = sk_mma(fa[0], fa[1], fa[2], fa[3], fa[4], fa[5], fa[6], fa[7], fb[0], fb[1], fb[2], fb[3], d);");
				pop(); ind--;
				line("}");
				line("int rc = br * 16 + g, cc = bc * 8 + 2 * t4, oc = (ld * " + sR + " + rc) * " + sC + " + cc;");
				line("if (rc < " + sR + " && cc < " + sC + ") " + name + "[oc] = " + rnd(dt, "d.x") + ";");
				line("if (rc < " + sR + " && cc + 1 < " + sC + ") " + name + "[oc + 1] = " + rnd(dt, "d.y") + ";");
				line("if (rc + 8 < " + sR + " && cc < " + sC + ") " + name + "[oc + " + std::to_string(8 * C) + "] = " + rnd(dt, "d.z") + ";");
				line("if (rc + 8 < " + sR + " && cc + 1 < " + sC + ") " + name + "[oc + " + std::to_string(8 * C + 1) + "] = " + rnd(dt, "d.w") + ";");
				pop(); ind--;
				line("}");
			};
		/* Vulkan's cooperative matrices (VK_KHR_cooperative_matrix; SK_COOP, defined where the device has 16 x 16 x 16 Float16 matrices with a
		 * Float32 accumulator): they are loaded from memory, so the two operands' elements are first put in the group's memory as Float16
		 * (a's rows; b's columns as rows), then each subgroup computes blocks of 16 x 16 results, 16 of the inner dimension a step, and stores
		 * the accumulator into the product's array. A Float32 result for now; else the arithmetic loop */
		std::function<void(const std::string &)> coop;
		if (units && dt == SK_FLOAT32 && all * 4 <= (1 << 20))
			coop = [&, a, R, C, all](const std::string &name) {   /* (sizes that are no multiples of 16: zeros around the copies, the results through a padded array) */
				const int64_t Rp = (R + 15) / 16 * 16, Cp = (C + 15) / 16 * 16, Kp = (K + 15) / 16 * 16;
				const int64_t L = all / (R * C), na = L * Rp * Kp, nb = L * Cp * Kp, nc = L * Rp * Cp, nbc = Cp / 16, nbr = Rp / 16;
				const bool pad = Rp != R || Cp != C;
				const std::string sKp = std::to_string(Kp), id = std::to_string(ncoop++);
				const std::string sa = "ca" + id, sb = "cb" + id, sc = pad ? "cc" + id : name;
				globals += "#ifdef SK_COOP\ngroupshared half " + sa + "[" + std::to_string(na) + "];\ngroupshared half " + sb + "[" + std::to_string(nb) + "];\n" + (pad ? "groupshared float " + sc + "[" + std::to_string(nc) + "];\n" : "") + "#endif\n";
				coop_bytes = std::max(coop_bytes, 2 * (na + nb) + (pad ? 4 * nc : 0));   /* (counted apart: only a target with the matrices holds them) */
				uses_coop = true;
				Idx JA, JB;
				line("for (int o = lane; o < " + std::to_string(na) + "; o += " + std::to_string(T) + ") {");
				ind++; push();
				line("int ea = o % " + sKp + ", ra = (o / " + sKp + ") % " + std::to_string(Rp) + ";");
				line("bool ina = ra < " + std::to_string(R) + " && ea < " + std::to_string(K) + ";");
				line("ea = min(ea, " + std::to_string(K - 1) + ");");
				line("int oa = ((o / " + std::to_string(Rp * Kp) + ") * " + std::to_string(R) + " + min(ra, " + std::to_string(R - 1) + ")) * " + std::to_string(C) + ";");
				operands(delin("oa", m->t, a), "ea", JA, JB);
				line(sa + "[o] = ina ? half(" + opnd(m, 0, JA, SK_FLOAT32) + ") : half(0.0f);");
				pop(); ind--;
				line("}");
				line("for (int o = lane; o < " + std::to_string(nb) + "; o += " + std::to_string(T) + ") {");
				ind++; push();
				line("int eb = o % " + sKp + ", cb = (o / " + sKp + ") % " + std::to_string(Cp) + ";");
				line("bool inb = cb < " + std::to_string(C) + " && eb < " + std::to_string(K) + ";");
				line("eb = min(eb, " + std::to_string(K - 1) + ");");
				line("int ob = (o / " + std::to_string(Cp * Kp) + ") * " + std::to_string(R * C) + " + min(cb, " + std::to_string(C - 1) + ");");
				operands(delin("ob", m->t, a), "eb", JA, JB);
				line(sb + "[o] = inb ? half(" + opnd(m, 1, JB, SK_FLOAT32) + ") : half(0.0f);");
				pop(); ind--;
				line("}");
				line("GroupMemoryBarrierWithGroupSync();");
				line("for (int blk = int(sk_subgroup()); blk < " + std::to_string(L * nbc * nbr) + "; blk += " + std::to_string((T + 31) / 32) + ") {");
				ind++;
				line("int bc = blk % " + std::to_string(nbc) + ", br = (blk / " + std::to_string(nbc) + ") % " + std::to_string(nbr) + ", ld = blk / " + std::to_string(nbc * nbr) + ";");
				line("var cacc = linalg.CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixAccumulator>(0.0f);");
				line("for (int k0 = 0; k0 < " + sKp + "; k0 += 16) {");
				ind++;
				line("let ma = linalg.coopMatLoad<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA, linalg.CoopMatMatrixLayout.RowMajor, " + std::to_string(na) + ">(" + sa + ", uint((ld * " + std::to_string(Rp) + " + br * 16) * " + sKp + " + k0), " + sKp + "u);");
				line("let mb = linalg.coopMatLoad<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB, linalg.CoopMatMatrixLayout.ColumnMajor, " + std::to_string(nb) + ">(" + sb + ", uint((ld * " + std::to_string(Cp) + " + bc * 16) * " + sKp + " + k0), " + sKp + "u);");
				line("cacc = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(ma, mb, cacc);");
				ind--;
				line("}");
				line("cacc.Store<linalg.CoopMatMatrixLayout.RowMajor, " + std::to_string(pad ? nc : all) + ">(" + sc + ", uint((ld * " + std::to_string(Rp) + " + br * 16) * " + std::to_string(Cp) + " + bc * 16), " + std::to_string(Cp) + "u);");
				ind--;
				line("}");
				if (pad) {
					line("GroupMemoryBarrierWithGroupSync();");
					line("for (int o = lane; o < " + std::to_string(all) + "; o += " + std::to_string(T) + ") " + name + "[o] = " + sc + "[((o / " + std::to_string(R * C) + ") * " + std::to_string(Rp) + " + (o / " + std::to_string(C) + ") % " + std::to_string(R) + ") * " + std::to_string(Cp) + " + o % " + std::to_string(C) + "];");
				}
			};
		/* (compiler round 11) the arithmetic loop, a BLOCK of results a thread: br x bc results of neighbouring rows and columns computed
		 * together, so that an element of a's row serves bc results and one of b's column br of them (br + bc reads for br * bc products
		 * each step of the inner dimension, where a result a thread read two for one). Each result is still the sum over the inner
		 * dimension in order, in Float32: the same bits as before. The block is 4 x 4 where the product has four rows and four columns
		 * (measured on CUDA and Vulkan: flashAttention's tiles of 32 x 32 over 128 run 3.3 to 5.4 times faster at 500 to 1000 tokens,
		 * and faster also with two groups, where three of four threads are left without a block); a narrower product (a decode step's
		 * one or two queries a group) takes the largest block that leaves every thread of the group one, which there measures as a
		 * result a thread did (a forced 2 x 4: 15 to 35% slower). SKEIN_KERNEL_BLOCK=<rows>x<columns> | fit: measuring. A block past
		 * the product's edge computes the edge again and does not store it */
		std::function<void(const std::string &)> blocks;
		if (R > 0 && C > 0 && all > 0 && a < nd - 2 && A->t.ndim >= 2 && B->t.ndim >= 2) {
			int64_t BR = 1, BC = 1;
			const int64_t L = all / (R * C);
			auto count = [&](int64_t r, int64_t c) { return L * ((R + r - 1) / r) * ((C + c - 1) / c); };
			for (;;) {   /* (the wider side first: the block stays about as the product is) */
				const bool row_first = (R + BR - 1) / BR >= (C + BC - 1) / BC;
				bool grew = false;
				for (int side = 0; side < 2 && !grew; side++) {
					const bool rows = (side == 0) == row_first;
					const int64_t r2 = rows ? BR * 2 : BR, c2 = rows ? BC : BC * 2;
					if (r2 <= 4 && c2 <= 4 && r2 <= R && c2 <= C && count(r2, c2) >= T) { BR = r2; BC = c2; grew = true; }
				}
				if (!grew) break;
			}
			const char *env = getenv("SKEIN_KERNEL_BLOCK");
			if (R >= 4 && C >= 4 && !(env && !strcmp(env, "fit"))) BR = BC = 4;
			if (env) { int r = 0, c = 0; if (sscanf(env, "%dx%d", &r, &c) == 2 && r >= 1 && c >= 1 && r <= 8 && c <= 8) { BR = std::min<int64_t>(r, R); BC = std::min<int64_t>(c, C); } }
			if (BR * BC > 1) blocks = [&, a, R, C, BR, BC, L](const std::string &name) {
				const int64_t nbr = (R + BR - 1) / BR, nbc = (C + BC - 1) / BC;
				const std::string sR = std::to_string(R), sC = std::to_string(C);
				line("for (int blk = lane; blk < " + std::to_string(L * nbr * nbc) + "; blk += " + std::to_string(T) + ") {");
				ind++; push();
				line("int bc = blk % " + std::to_string(nbc) + ", br = (blk / " + std::to_string(nbc) + ") % " + std::to_string(nbr) + ", ld = blk / " + std::to_string(nbc * nbr) + ";");
				std::vector<Idx> IA, IB;
				for (int64_t u = 0; u < BR; u++) {
					const std::string oa = "oa" + std::to_string(u);
					line("int " + oa + " = (ld * " + sR + " + " + (R % BR ? "min(br * " + std::to_string(BR) + " + " + std::to_string(u) + ", " + std::to_string(R - 1) + ")" : "br * " + std::to_string(BR) + " + " + std::to_string(u)) + ") * " + sC + ";");
					IA.push_back(delin(oa, m->t, a));
				}
				for (int64_t w = 0; w < BC; w++) {
					const std::string ob = "ob" + std::to_string(w);
					line("int " + ob + " = ld * " + std::to_string(R * C) + " + " + (C % BC ? "min(bc * " + std::to_string(BC) + " + " + std::to_string(w) + ", " + std::to_string(C - 1) + ")" : "bc * " + std::to_string(BC) + " + " + std::to_string(w)) + ";");
					IB.push_back(delin(ob, m->t, a));
				}
				for (int64_t u = 0; u < BR; u++) for (int64_t w = 0; w < BC; w++) line("float c" + std::to_string(u) + "_" + std::to_string(w) + " = 0.0f;");
				line("for (int e = 0; e < " + std::to_string(K) + "; e++) {");
				ind++; push();
				Idx JA, JB;
				for (int64_t u = 0; u < BR; u++) { operands(IA[(size_t)u], "e", JA, JB); line("float fa" + std::to_string(u) + " = " + opnd(m, 0, JA, SK_FLOAT32) + ";"); }
				for (int64_t w = 0; w < BC; w++) { operands(IB[(size_t)w], "e", JA, JB); line("float fb" + std::to_string(w) + " = " + opnd(m, 1, JB, SK_FLOAT32) + ";"); }
				for (int64_t u = 0; u < BR; u++) for (int64_t w = 0; w < BC; w++) line("c" + std::to_string(u) + "_" + std::to_string(w) + " += fa" + std::to_string(u) + " * fb" + std::to_string(w) + ";");
				pop(); ind--;
				line("}");
				for (int64_t u = 0; u < BR; u++) for (int64_t w = 0; w < BC; w++) {
					std::string cond;
					if (R % BR && u) cond = "br * " + std::to_string(BR) + " + " + std::to_string(u) + " < " + sR;
					if (C % BC && w) cond += std::string(cond.empty() ? "" : " && ") + "bc * " + std::to_string(BC) + " + " + std::to_string(w) + " < " + sC;
					line((cond.empty() ? "" : "if (" + cond + ") ") + name + "[oa" + std::to_string(u) + " + bc * " + std::to_string(BC) + " + " + std::to_string(w) + "] = " + rnd(dt, "c" + std::to_string(u) + "_" + std::to_string(w)) + ";");
				}
				pop(); ind--;
				line("}");
			};
		}
		return keep_shared(m, "pr" + std::to_string(nreductions++), [&](const Idx &MI) {
			line("float acc = 0.0f;");
			line("for (int e = 0; e < " + std::to_string(K) + "; e++) {");
			ind++; push();
			Idx JA, JB;
			operands(MI, "e", JA, JB);
			line("acc += " + opnd(m, 0, JA, SK_FLOAT32) + " * " + opnd(m, 1, JB, SK_FLOAT32) + ";");
			pop(); ind--;
			line("}");
			return rnd(dt, "acc");
		}, units, coop, blocks);
	}
	/* (round 3) the values among `nodes` (in the order they were made) to compute once per row and keep in the group's memory, where the code has
	 * products or a loop the group runs: a value read at least twice per element by what follows (a product reads each element of an operand once
	 * per element of its other side; a broadcast reads a [tile, 1] value once per column) and that costs a transcendental to compute. `roots`: the
	 * values read at the end, and the elements read of each. Reductions and products are kept anyway; views are never kept (index arithmetic) */
	std::set<const sk_expr *> kept_values(const std::vector<const sk_expr *> &nodes, const std::vector<std::pair<const sk_expr *, int64_t>> &roots)
	{
		std::set<const sk_expr *> in(nodes.begin(), nodes.end()), r;
		auto elems = [&](const sk_expr *x) { return per_row(x->t, ax.count(x) ? ax[x] : -1); };
		auto natural = [](const sk_expr *x) { return x->op == SKOP_SUM || x->op == SKOP_MAX || x->op == SKOP_PROD || x->op == SKOP_MATMUL || x->op == SKOP_RESULT || x->op == SKOP_SCAN; };
		auto view = [](const sk_expr *x) { return x->op == SKOP_RESHAPE || x->op == SKOP_PERMUTE_DIMS || x->op == SKOP_SLICE || x->op == SKOP_BROADCAST_TO || x->op == SKOP_CONTIGUOUS || x->op == SKOP_FLIP || x->op == SKOP_TAKE || x->op == SKOP_FULL || x->op == SKOP_ARANGE || x->op == SKOP_CAST; };
		std::map<const sk_expr *, bool> heavy;
		for (const sk_expr *x : nodes) {
			bool h = x->op == SKOP_EXP || x->op == SKOP_LOG || x->op == SKOP_SQRT || x->op == SKOP_SIN || x->op == SKOP_COS || x->op == SKOP_TANH || x->op == SKOP_ERF || x->op == SKOP_SIGMOID || x->op == SKOP_POW;   /* (a division is not: keeping scores / sqrt(d) cost a tile of memory and a pass) */
			if (!natural(x)) for (uint32_t k = 0; k < x->n && !h; k++) if (in.count(x->in[k]) && !natural(x->in[k]) && heavy[x->in[k]]) h = true;
			heavy[x] = h;
		}
		std::map<const sk_expr *, int64_t> D;
		for (auto &rt : roots) D[rt.first] += rt.second;
		for (size_t i = nodes.size(); i-- > 0;) {
			const sk_expr *y = nodes[i];
			const int64_t n = elems(y);
			int64_t P = D[y];
			if (y->op == SKOP_SCAN || y->op == SKOP_RESULT) continue;
			if (n < 0) P = 0;
			else if (y->op == SKOP_MATMUL) P = n * std::max<int64_t>(1, y->in[0]->t.dims[y->in[0]->t.ndim - 1]);
			else if (natural(y)) P = std::max<int64_t>(0, elems(y->in[0]));
			else if (!view(y) && heavy[y] && D[y] >= 2 * n && !(ax.count(y) && ax[y] >= 0 && mult.count(y) && mult[y] != 1)) { r.insert(y); P = n; }
			for (uint32_t k = 0; k < y->n; k++) if (in.count(y->in[k])) D[y->in[k]] += P;
		}
		return r;
	}
	/* (round 3) a scan whose state per row is tensors (a foreach over tiles inside the row's loop with a running state: FlashAttention's online
	 * softmax): the group runs it together. Its state is in the group's memory; each step computes the body's reductions and products there, then
	 * every thread its share of the new state's elements (into a second copy: a new element may read any element of the old state) */
	bool group_scan(const sk_expr *sn)
	{
		ScanX &s = scans[sn];
		const std::string id = "s" + std::to_string(s.id);
		const int64_t L = s.length;
		if (!s.used_y.empty()) return no("a scan of tensors per row whose values per step are read (only its last state)");
		std::set<const sk_expr *> ps(s.params.begin(), s.params.end());
		/* a step a row does not take: every new state is where(c, .., the old state) with one c, a single value a row (an `if` on the loop's
		 * and the row's positions around the step: a tile of keys wholly after a tile of queries). The step is then run only where c holds:
		 * `if (c) { the step }`, the same for every thread of the group. The code's condition decides; nothing is assumed about its form */
		std::vector<const sk_expr *> roots(s.roots.begin(), s.roots.begin() + s.nc);
		const sk_expr *taken = nullptr;
		{
			auto base = [](const sk_expr *x) { while (x->op == SKOP_BROADCAST_TO || x->op == SKOP_RESHAPE || x->op == SKOP_CONTIGUOUS) x = x->in[0]; return x; };
			bool all = s.nc > 0;
			const sk_expr *c = nullptr;
			for (uint32_t k = 0; k < s.nc && all; k++) {
				const sk_expr *r = s.roots[k];
				if (r->op != SKOP_WHERE || r->n != 3 || base(r->in[2]) != s.params[k] || (c && base(r->in[0]) != c)) { all = false; break; }
				c = base(r->in[0]);
			}
			if (all && c && !ps.count(c) && per_row(c->t, ax.count(c) ? ax[c] : -1) == 1) {
				taken = c;
				for (uint32_t k = 0; k < s.nc; k++) roots[k] = s.roots[k]->in[1];
			}
		}
		std::vector<sk_expr *> from;
		for (const sk_expr *r : roots) from.push_back(const_cast<sk_expr *>(r));
		if (taken) from.push_back(const_cast<sk_expr *>(taken));
		std::vector<const sk_expr *> bo = collect(from, [&](const sk_expr *e) { return !leaf_op(e) && !ps.count(e); });
		for (const sk_expr *b : bo) {
			if (b->op == SKOP_SCAN || b->op == SKOP_RESULT) return no("a scan inside a scan's body");
			if (!supported(b)) return false;
		}
		std::vector<std::string> cur(s.nc), nxt(s.nc);
		std::vector<int64_t> M(s.nc);
		for (uint32_t k = 0; k < s.nc; k++) {
			const sk_expr *pk = s.params[k];
			const int dt = pk->t.dtype;
			if (ax.count(pk) && ax[pk] >= 0 && ax[pk] != s.ax) return no("a scan whose state has its rows on another axis");
			M[k] = per_row(pk->t, s.ax);
			if (M[k] < 0) return no("a scan whose state per row is of a size known only when it runs");
			if (M[k] * (ctype(dt) == C_I64 ? 8 : 4) > (1 << 20)) return no("a scan whose state is more than 1 MiB per row");
			cur[k] = id + "c" + std::to_string(k); nxt[k] = id + "n" + std::to_string(k);
			globals += "groupshared " + std::string(ctname(dt)) + " " + cur[k] + "[" + std::to_string(M[k]) + "];\n";
			shared_bytes += M[k] * (ctype(dt) == C_I64 ? 8 : 4);
			/* the state the loop starts with */
			line("for (int o = lane; o < " + std::to_string(M[k]) + "; o += " + std::to_string(T) + ") {");
			ind++; push();
			Idx I = delin("o", pk->t, s.ax), J((size_t)sn->in[k]->t.ndim, "0");
			const int off = pk->t.ndim - sn->in[k]->t.ndim;
			for (int q = 0; q < sn->in[k]->t.ndim; q++) if (sn->in[k]->t.dims[q] != 1 && q + off >= 0) J[(size_t)q] = I[(size_t)(q + off)];
			line(cur[k] + "[o] = " + opnd(sn, k, J, dt) + ";");
			pop(); ind--;
			line("}");
		}
		line("GroupMemoryBarrierWithGroupSync();");
		sh_release_before(sn);
		const std::set<const sk_expr *> body_nodes(bo.begin(), bo.end());
		line("for (int it = 0; it < " + std::to_string(L) + "; it++) {");
		ind++; push();
		line("int j = " + std::string(s.reverse ? std::to_string(L - 1) + " - it" : "it") + ";");
		binds.emplace_back();
		for (uint32_t k = 0; k < s.nc; k++) {
			const sk_expr *pk = s.params[k];
			std::string cv = cur[k];
			const int a = s.ax;
			binds.back()[pk] = [this, cv, pk, a, k](const Idx &I) { if (state_reads) state_reads->push_back({ k, I }); return cv + "[" + lin(I, pk->t, a) + "]"; };
		}
		for (uint32_t k = 0; k < s.nx; k++) {
			uint32_t o = s.nc + k;
			binds.back()[s.params[o]] = [this, sn, o](const Idx &I) {
				Idx J{ "j" };
				J.insert(J.end(), I.begin(), I.end());
				return opnd(sn, o, J, sn->in[o]->t.dtype);
			};
		}
		for (uint32_t k = 0; k < s.nf; k++) {
			uint32_t o = s.nc + s.nx + k;
			binds.back()[s.params[o]] = [this, sn, o](const Idx &I) { return opnd(sn, o, I, sn->in[o]->t.dtype); };
			param_src[s.params[o]] = sn->in[o];
		}
		if (taken) {
			line("if (" + val(taken, delin("0", taken->t, ax.count(taken) ? ax[taken] : -1), taken->t.dtype) + ") {");
			ind++; push();
		}
		std::vector<std::pair<const sk_expr *, int64_t>> ends;
		for (uint32_t k = 0; k < s.nc; k++) ends.push_back({ roots[k], M[k] });
		const std::set<const sk_expr *> keep = kept_values(bo, ends);
		for (const sk_expr *b : bo) {
			if ((b->op == SKOP_SUM || b->op == SKOP_MAX || b->op == SKOP_PROD) && !reduction(b)) return false;
			if (b->op == SKOP_MATMUL && !product(b)) return false;
			if (keep.count(b) && !keep_shared(b, "k" + std::to_string(nreductions++), [&](const Idx &I) { return compute_kept(b, I); })) return false;
		}
		/* the new state. Where each new element reads of the old state its own element only (the online softmax's: m = max(m, ..), l = l * c + ..,
		 * acc = acc * c + .., c kept), it is written in place; else into a second copy that then replaces the first (a new element may read any) */
		const size_t mark = body.size();
		bool in_place = true;
		for (uint32_t k = 0; k < s.nc; k++) {
			const sk_expr *r = roots[k];
			line("for (int o = lane; o < " + std::to_string(M[k]) + "; o += " + std::to_string(T) + ") {");
			ind++; push();
			Idx I = delin("o", s.params[k]->t, s.ax), J((size_t)r->t.ndim, "0");
			const int off = s.params[k]->t.ndim - r->t.ndim;
			for (int q = 0; q < r->t.ndim; q++) if (r->t.dims[q] != 1 && q + off >= 0) J[(size_t)q] = I[(size_t)(q + off)];
			std::vector<std::pair<uint32_t, Idx>> reads;
			state_reads = &reads;
			std::string nv2 = conv(val(r, J, r->t.dtype), r->t.dtype, s.params[k]->t.dtype);
			state_reads = nullptr;
			for (auto &rd : reads) if (rd.first != k || rd.second != I) in_place = false;
			line(nxt[k] + "[o] = " + nv2 + ";");
			pop(); ind--;
			line("}");
		}
		line("GroupMemoryBarrierWithGroupSync();");
		if (in_place) {
			std::string seg = body.substr(mark);
			for (uint32_t k = 0; k < s.nc; k++) {
				const std::string from = nxt[k] + "[o] = ", to = cur[k] + "[o] = ";
				for (size_t at = seg.find(from); at != std::string::npos; at = seg.find(from, at + to.size())) seg.replace(at, from.size(), to);
			}
			body.resize(mark);
			body += seg;
		} else {
			for (uint32_t k = 0; k < s.nc; k++) {
				const int dt = s.params[k]->t.dtype;
				globals += "groupshared " + std::string(ctname(dt)) + " " + nxt[k] + "[" + std::to_string(M[k]) + "];\n";
				shared_bytes += M[k] * (ctype(dt) == C_I64 ? 8 : 4);
				line("for (int o = lane; o < " + std::to_string(M[k]) + "; o += " + std::to_string(T) + ") " + cur[k] + "[o] = " + nxt[k] + "[o];");
			}
			line("GroupMemoryBarrierWithGroupSync();");
		}
		if (taken) { pop(); ind--; line("}"); }
		binds.pop_back();
		pop(); ind--;
		line("}");
		nscans++;
		{ const int at = ++sh_clock; for (ShArr &a : sharr) if (!a.free && body_nodes.count(a.node)) sh_free(a, at); }   /* (a step's own values: not read after the loop) */
		for (const sk_expr *r : results_of_scan[sn]) {
			uint32_t k = (uint32_t)r->iv[0];
			mat.insert(r); mat_count[r] = M[k]; mat_name[r] = M[k] == 1 ? cur[k] + "[0]" : cur[k];
		}
		return why.empty();
	}
	/* the value of a node about to be kept, computed (val() would read the kept copy once it is marked) */
	std::string compute_kept(const sk_expr *x, const Idx &I)
	{
		std::string r = compute(x, I, x->t.dtype);
		return r;
	}
	bool scan(const sk_expr *sn)
	{
		ScanX &s = scans[sn];
		const std::string id = "s" + std::to_string(s.id);
		const int64_t L = s.length;
		if (L < 0) return no("a scan of a length known only when it runs");
		{   /* (round 3) state of more than a number per row, or a reduction or product in the body: run by the group together */
			bool group = false;
			for (uint32_t k = 0; k < s.nc; k++) if (per_row(s.params[k]->t, s.ax) != 1) group = true;
			std::set<const sk_expr *> ps(s.params.begin(), s.params.end());
			for (const sk_expr *b : collect(s.roots, [&](const sk_expr *e) { return !leaf_op(e) && !ps.count(e); })) if (b->op == SKOP_SUM || b->op == SKOP_MAX || b->op == SKOP_PROD || b->op == SKOP_MATMUL) group = true;
			if (group) return group_scan(sn);
		}
		for (uint32_t k = 0; k < s.nc; k++) if (per_row(s.params[k]->t, s.ax) != 1) return no("a scan whose state per row is more than one number");
		for (uint32_t k = 0; k < s.ny; k++) if (per_row(s.roots[s.nc + k]->t, s.ax) != 1) return no("a scan that yields more than one number per row and step");
		/* every value of the body: no reduction, no scan */
		{
			std::set<const sk_expr *> ps(s.params.begin(), s.params.end());
			for (const sk_expr *b : collect(s.roots, [&](const sk_expr *e) { return !leaf_op(e) && !ps.count(e); })) {
				if (b->op == SKOP_SUM || b->op == SKOP_MAX || b->op == SKOP_PROD || b->op == SKOP_SCAN) return no("a reduction or a scan inside a scan's body");
				if (!supported(b)) return false;
			}
		}
		/* its results: the final carries (groupshared, one per row) and the stacked values read (one per step) */
		for (uint32_t k = 0; k < s.nc; k++) {
			int dt = s.params[k]->t.dtype;
			globals += "groupshared " + std::string(ctname(dt)) + " " + id + "c" + std::to_string(k) + ";\n";
			shared_bytes += 8;
		}
		for (int k : s.used_y) {
			int dt = s.roots[s.nc + (size_t)k]->t.dtype;
			globals += "groupshared " + std::string(ctname(dt)) + " " + id + "y" + std::to_string(k) + "[" + std::to_string(L) + "];\n";
			shared_bytes += L * (ctype(dt) == C_I64 ? 8 : 4);
		}
		/* one per row: one thread runs it, element after element */
		auto at_row = [&](const Type &t, int a) { Idx I((size_t)t.ndim, "0"); if (a >= 0 && a < t.ndim) I[(size_t)a] = "row"; return I; };
		line("if (lane == 0) {");
		ind++; push();
		std::vector<std::string> c(s.nc);
		for (uint32_t k = 0; k < s.nc; k++) {
			int dt = s.params[k]->t.dtype;
			c[k] = "c" + std::to_string(++nv);
			line(std::string(ctname(dt)) + " " + c[k] + " = " + opnd(sn, k, at_row(sn->in[k]->t, s.ax), dt) + ";");
		}
		line("for (int it = 0; it < " + std::to_string(L) + "; it++) {");
		ind++; push();
		line("int j = " + std::string(s.reverse ? std::to_string(L - 1) + " - it" : "it") + ";");
		binds.emplace_back();
		for (uint32_t k = 0; k < s.nc; k++) { std::string cv = c[k]; binds.back()[s.params[k]] = [cv](const Idx &) { return cv; }; }
		for (uint32_t k = 0; k < s.nx; k++) {
			uint32_t o = s.nc + k;
			binds.back()[s.params[o]] = [this, sn, o](const Idx &I) {
				Idx J{ "j" };
				J.insert(J.end(), I.begin(), I.end());
				return opnd(sn, o, J, sn->in[o]->t.dtype);
			};
		}
		for (uint32_t k = 0; k < s.nf; k++) {
			uint32_t o = s.nc + s.nx + k;
			binds.back()[s.params[o]] = [this, sn, o](const Idx &I) { return opnd(sn, o, I, sn->in[o]->t.dtype); };
			param_src[s.params[o]] = sn->in[o];
		}
		std::vector<std::string> next(s.nc);
		for (int k : s.used_y) {
			const sk_expr *r = s.roots[s.nc + (size_t)k];
			line(id + "y" + std::to_string(k) + "[j] = " + val(r, at_row(r->t, s.ax), r->t.dtype) + ";");
		}
		for (uint32_t k = 0; k < s.nc; k++) next[k] = val(s.roots[k], at_row(s.roots[k]->t, s.ax), s.roots[k]->t.dtype);
		for (uint32_t k = 0; k < s.nc; k++) line(c[k] + " = " + next[k] + ";");
		binds.pop_back();
		pop(); ind--;
		line("}");
		for (uint32_t k = 0; k < s.nc; k++) line(id + "c" + std::to_string(k) + " = " + c[k] + ";");
		pop(); ind--;
		line("}");
		line("GroupMemoryBarrierWithGroupSync();");
		nscans++;
		/* its results, as later code reads them */
		for (const sk_expr *r : results_of_scan[sn]) {
			uint32_t k = (uint32_t)r->iv[0];
			if (k < s.nc) { mat.insert(r); mat_count[r] = 1; mat_name[r] = id + "c" + std::to_string(k); }
			else stacked[r] = id + "y" + std::to_string(k - s.nc);
		}
		return why.empty();
	}

	/* ---- everything ---- */
	bool form(std::vector<sk_expr *> &in_outs)
	{
		for (sk_expr *o : in_outs) { held.push_back(retain(o)); }
		outs = in_outs;
		for (sk_expr *o : outs) retain(o);
		if (!expand_named(outs, true, nullptr)) return false;
		for (sk_expr *o : outs) held.push_back(o);
		if (oax.empty()) oax.assign(outs.size(), 0);
		for (size_t j = 0; j < outs.size(); j++) {
			const sk_expr *o = outs[j];
			if (!in_part(o)) return no("an output computed before the loop");
			int a = oax[j];
			if (o->t.ndim < 1 || a < 0 || a >= o->t.ndim || (N >= 0 ? o->t.dims[a] != N : o->t.dims[a] >= 0)) return no("an output that is not one value per row");
			for (int q = 0; q < a; q++) if (o->t.dims[q] != 1) return no("an output with axes before its rows");
		}
		auto inside = [&](const sk_expr *x) { return in_part(x); };
		std::vector<const sk_expr *> order = collect(outs, inside);
		for (const sk_expr *x : order) {
			region.insert(x);
			if (!supported(x)) return false;
			if (x->op == SKOP_SCAN) {
				ScanView v;
				if (!scan_view(x, v)) return no("a scan without its body");
				ScanX &s = scans[x];
				s.params = v.params;
				s.roots.assign(v.roots.begin(), v.roots.begin() + v.nc + v.ny);
				std::set<const sk_expr *> ps(s.params.begin(), s.params.end());
				for (sk_expr *r : s.roots) retain(r);
				if (!expand_named(s.roots, true, &ps)) return false;
				for (sk_expr *r : s.roots) held.push_back(r);
				s.nc = v.nc; s.nx = v.nx; s.nf = v.nf; s.ny = v.ny; s.length = v.length; s.reverse = v.reverse;
				s.id = (int)scans.size() - 1;
			}
			if (x->op == SKOP_RESULT) {
				ScanX &s = scans[x->in[0]];
				if ((uint32_t)x->iv[0] >= s.nc + s.ny) return no("a scan's residuals read (a gradient)");
				if ((uint32_t)x->iv[0] >= s.nc) s.used_y.insert((int)x->iv[0] - (int)s.nc);
				results_of_scan[x->in[0]].push_back(x);
			}
		}
		{   /* (round 3) a product is generated only where the row's code is a loop with state (tile after tile: the code says how it runs); a
			 * product of whole rows keeps its own kernel (cuBLAS, ggml's, the plugin's) as before */
			bool prod = false, loop = false;
			for (const sk_expr *x : order) { if (x->op == SKOP_MATMUL) prod = true; if (x->op == SKOP_SCAN) loop = true; }
			if (prod && !loop) return no("a product (products keep their own kernels)");
			lit_consts = loop;
		}
		for (const sk_expr *x : order) for (uint32_t k = 0; k < x->n; k++) if (!inside(x->in[k])) top_leaves.insert(x->in[k]);
		if (through) for (const sk_expr *v : *through) for (uint32_t k = 0; k < v->n; k++) top_leaves.insert(v->in[k]);
		/* the row axes */
		if (N != 1) {
			for (size_t j = 0; j < outs.size(); j++) if (!set_ax(outs[j], oax[j], inside)) return false;
			if (!propagate(order, inside)) return false;
		}
		for (auto &kv : scans) if (N != 1 && kv.second.ax < 0) return no("a scan whose rows are not found");
		/* the threads of a group: about four elements of the widest loop each, a power of two from 32 to 256 (autotune: a later round) */
		int64_t W = 1;
		for (size_t j = 0; j < outs.size(); j++) W = std::max(W, row_elems(j));
		for (const sk_expr *x : order) if (x->op == SKOP_SUM || x->op == SKOP_MAX || x->op == SKOP_PROD) W = std::max(W, per_row(x->in[0]->t, -1) / std::max<int64_t>(1, per_row(x->t, -1)));   /* (-1 / -1: a reduction over static axes of symbolic values: about right) */
		{   /* (round 3) the products, and the state and products of the scans the group runs together: an element a thread */
			std::vector<const sk_expr *> all(order.begin(), order.end());
			for (auto &kv : scans) {
				std::set<const sk_expr *> ps(kv.second.params.begin(), kv.second.params.end());
				for (const sk_expr *b : collect(kv.second.roots, [&](const sk_expr *e) { return !leaf_op(e) && !ps.count(e); })) all.push_back(b);
				for (uint32_t k = 0; k < kv.second.nc; k++) W = std::max(W, per_row(kv.second.params[k]->t, kv.second.ax));
			}
			for (const sk_expr *x : all) if (x->op == SKOP_MATMUL) W = std::max(W, per_row(x->t, ax.count(x) ? ax[x] : -1));
		}
		if (!sub_rows(order)) return false;
		if (Q > 1) {   /* (the widest loop of a sub-row) */
			W = 1;
			for (size_t j = 0; j < outs.size(); j++) W = std::max(W, row_elems(j) / Q);
			for (const sk_expr *x : order) if (x->op == SKOP_SUM || x->op == SKOP_MAX || x->op == SKOP_PROD) W = std::max(W, per_row(x->in[0]->t, -1) / std::max<int64_t>(1, per_row(x->t, -1)));
		}
		max_row_work = W;
		T = 32;
		while (T < 256 && (int64_t)T * 4 < W) T *= 2;
		{   /* (compiler 4) a row of reductions up to 1024 elements wide: a warp a row, its sums by exchanging registers alone, several rows a group
			 * (rows_a_group()), as Inductor's persistent reductions take a row of up to 1024 in one warp. 256 threads a row and two barriers a
			 * sum made the chess step's residual add and layer norm, fused, slower than the plugin's layer norm and the add apart */
			bool red = false, tiled = false;
			for (const sk_expr *x : order) { red |= x->op == SKOP_SUM || x->op == SKOP_MAX || x->op == SKOP_PROD || x->op == SKOP_LAYER_NORM || x->op == SKOP_RMS_NORM || x->op == SKOP_SOFTMAX || x->op == SKOP_RMS_NORM_GRAD || x->op == SKOP_SOFTMAX_GRAD; tiled |= x->op == SKOP_MATMUL || x->op == SKOP_SCAN; }
			if (red && !tiled && W <= 1024 && N * Q >= 512) T = 32;
		}
		if (forceT) T = forceT;
		/* the code: the reductions and scans in order, then the outputs */
		{
			bool tiled = false;
			for (const sk_expr *x : order) if (x->op == SKOP_MATMUL || x->op == SKOP_SCAN) tiled = true;
			hoist_on = !tiled;
			pro_at = body.size();
		}
		push();
		std::set<const sk_expr *> keep;
		{   /* (only where the code has a product or a loop the group runs: the kernels of element-wise rows stay as they were) */
			bool tiled = false;
			for (const sk_expr *x : order) if (x->op == SKOP_MATMUL || x->op == SKOP_SCAN) tiled = true;
			std::vector<std::pair<const sk_expr *, int64_t>> ends;
			for (size_t j = 0; j < outs.size(); j++) ends.push_back({ outs[j], std::max<int64_t>(0, row_elems(j)) });
			for (const sk_expr *x : order) if (x->op == SKOP_SCAN) for (uint32_t k = 0; k < x->n; k++) ends.push_back({ x->in[k], std::max<int64_t>(0, per_row(x->in[k]->t, ax.count(x->in[k]) ? ax[x->in[k]] : -1)) });
			if (tiled) keep = kept_values(order, ends);
		}
		for (const sk_expr *x : order) {
			if ((x->op == SKOP_SUM || x->op == SKOP_MAX || x->op == SKOP_PROD) && !reduction(x)) return false;
			if (x->op == SKOP_MATMUL && !product(x)) return false;
			if (x->op == SKOP_SCAN && !scan(x)) return false;
			if (keep.count(x) && !keep_shared(x, "k" + std::to_string(nreductions++), [&](const Idx &I) { return compute_kept(x, I); })) return false;
		}
		/* a row with no reductions or scans has independent elements: split over groups of about 16 elements a thread (a [4, 1024, 576] sum was
		 * 4 groups of 256 threads, 0.76 ms; a short row stays one group) */
		if (split && !nreductions && !nscans && !shared_bytes) {
			int64_t per = (int64_t)T * 16, S0 = (W + per - 1) / per;
			S = (int)std::max<int64_t>(1, std::min<int64_t>(S0, ((int64_t)1 << 30) / std::max<int64_t>(1, N)));
		}
		for (size_t j = 0; j < outs.size(); j++) {
			const sk_expr *o = outs[j];
			int64_t C = row_elems(j);
			if (C < 0) return no("an output whose elements per row are known only when it runs");
			loop_open(C, (int64_t)T * S, true);
			Idx I = delin("e", o->t, oax[j], "row");
			std::string at = "row * " + std::to_string(C);
			if (jbase >= 0) at = std::to_string(jbase) + (jcols == 1 ? " + row * " + std::to_string(jstride) : " + (row / " + std::to_string(jcols) + ") * " + std::to_string(jstride) + " + (row % " + std::to_string(jcols) + ") * " + std::to_string(C));
			line("ST_" + std::to_string(j) + "(" + at + " + e, " + val(o, I, o->t.dtype) + ");");
			loop_close();
		}
		pop();
		if (!hoisted.empty()) {
			std::string pro = pro_decl + pro_scalar;
			if (!pro_loop.empty() && Q > 1) pro += "\tfor (int it = 0; it < " + std::to_string(dom_P) + "; it++) { int e_ = lane + it * " + std::to_string(dom_stride) + ";" + ((dom_C / Q) % dom_stride ? " if (e_ >= " + std::to_string(dom_C / Q) + ") break;" : "") + " int e = sub * " + std::to_string(dom_C / Q) + " + e_;\n" + pro_loop + "\t}\n";   /* (sub-rows) */
			else if (!pro_loop.empty()) pro += "\tfor (int it = 0; it < " + std::to_string(dom_P) + "; it++) { int e = lane + it * " + std::to_string(dom_stride) + ";" + (dom_C % dom_stride ? " if (e >= " + std::to_string(dom_C) + ") break;" : "") + "\n" + pro_loop + "\t}\n";
			body.insert(pro_at, pro);
		}
		if (!why.empty()) return false;
		if (leaves.size() + outs.size() > 32) return no("more than 32 operands and results");
		sh_layout();
		return true;
	}

	/* (compiler 4) sub-rows. Where every reduction of a row has Q > 1 results, over axes after the one after the row's axis, and every value
	 * of the part with a row axis has that next axis of Q, the row is Q independent rows: the chess step's add and layer norm over a
	 * board's 64 squares of 512 had 64 or 256 rows of 32768 elements, a group of 256 threads each and its 64 norms through the group's
	 * memory. As Inductor takes the reduction's row for the kernel's, the kernel then runs rows * Q rows of the row's elements / Q, a
	 * result of each reduction a row, so a warp a row and several a group where there are enough (rows_a_group) */
	bool sub_rows(const std::vector<const sk_expr *> &order)
	{
		Q = 1;
		if (N == 1 || join_groups || jbase >= 0 || !scans.empty()) return true;
		int64_t q = 0;
		/* (compiler 4) the sub-rows' axes: those after the row's axis a whose sizes make q, the last of them (-1: they do not). One axis or
		 * several: a per-head norm over [batch, tokens, heads, head_dim] has tokens x heads sub-rows (Qwen3's q and k norms; their gradients
		 * ran as 4 rows of 1M elements, a thread a norm in turn: 3.8 ms against 0.16 for their operations) */
		auto span = [](const Type &t, int a, int64_t want) -> int {
			int64_t m = 1;
			for (int b = a + 1; b < t.ndim && m < want; b++) { if (t.dims[b] == 1) continue; m *= t.dims[b]; if (m == want) return b; }
			return -1;
		};
		std::vector<const sk_expr *> perms;
		for (const sk_expr *x : order) {
			if (x->op == SKOP_MATMUL || x->op == SKOP_SCAN) return true;
			/* (the values that move elements between positions: a permute's element of a sub-row reads the reductions of another; the
			 * softcapped attention's backward, its probabilities stored transposed, read the softmax of the wrong row. A reshape that
			 * only adds or drops axes of 1 moves none. A permute of the sub-rows' axes alone over what reads only the part's operands
			 * element by element moves no reduction's result: checked below) */
			if (x->op == SKOP_PERMUTE_DIMS) { perms.push_back(x); continue; }
			if (x->op == SKOP_FLIP || x->op == SKOP_CONCAT || x->op == SKOP_TAKE || x->op == SKOP_PAD || x->op == SKOP_SLICE) return true;
			if (x->op == SKOP_RESHAPE) {
				std::vector<int64_t> p, q;
				for (int b = 0; b < x->t.ndim; b++) if (x->t.dims[b] != 1) p.push_back(x->t.dims[b]);
				for (int b = 0; b < x->in[0]->t.ndim; b++) if (x->in[0]->t.dims[b] != 1) q.push_back(x->in[0]->t.dims[b]);
				if (p != q) return true;
			}
			if (x->op != SKOP_SUM && x->op != SKOP_MAX && x->op != SKOP_PROD) continue;
			auto it = ax.find(x);
			if (it == ax.end() || it->second < 0) return true;
			const int64_t M = per_row(x->t, it->second);
			if (M <= 1 || (q && M != q)) return true;
			q = M;
			const sk_expr *in = x->in[0];
			auto ii = ax.find(in);
			int ia = ii != ax.end() ? ii->second : first_axis(in->t, -1);
			int b = ia < 0 ? -1 : span(in->t, ia, q);
			if (b < 0) return true;
			if (x->iv.size() > 1 && x->iv[1] == 1) return true;
			for (size_t j = 2; j < x->iv.size(); j++) if (x->iv[j] <= b) return true;   /* (the sub-rows' axes, or one before them, reduced) */
		}
		if (q <= 1) return true;
		for (const sk_expr *y : order) {
			auto it = ax.find(y);
			if (it == ax.end() || it->second < 0) continue;
			if (mult.count(y) && mult[y] != 1) return true;
			if (span(y->t, it->second, q) < 0) return true;
		}
		for (size_t j = 0; j < outs.size(); j++) if (span(outs[j]->t, oax[j], q) < 0 || row_elems(j) % q) return true;
		for (const sk_expr *x : perms) {
			auto it = ax.find(x);
			if (it == ax.end() || it->second < 0) return true;
			const int a = it->second, b = span(x->t, a, q);
			if (b < 0 || x->iv.size() != (size_t)x->t.ndim) return true;
			for (int k = 0; k < x->t.ndim; k++) if ((k <= a || k > b) && x->iv[k] != k) return true;   /* (the row's axis and the sub-rows' elements stay) */
			/* (below it only what reads the part's operands element by element: no reduction's result to move) */
			std::vector<const sk_expr *> st(1, x->in[0]);
			std::set<const sk_expr *> seen;
			while (!st.empty()) {
				const sk_expr *y = st.back();
				st.pop_back();
				if (!seen.insert(y).second || !in_part(y)) continue;
				if (y->op == SKOP_SUM || y->op == SKOP_MAX || y->op == SKOP_PROD || y->op == SKOP_PERMUTE_DIMS || y->op == SKOP_BROADCAST_TO || y->op == SKOP_RESHAPE) return true;
				for (uint32_t k = 0; k < y->n; k++) st.push_back(y->in[k]);
			}
		}
		Q = q;
		return true;
	}
	/* the elements of output j a row (all of them when there is one row) */
	int64_t row_elems(size_t j) const { return N == 1 ? per_row(outs[j]->t, -1) : per_row(outs[j]->t, oax[j]); }

	std::string source(const std::string &label)
	{
		std::string s = "// skein-kernel:";
		for (const Leaf &l : leaves) s += std::string(" ") + dshort(l.dtype);
		s += " ;";
		for (sk_expr *o : outs) s += std::string(" ") + dshort(o->t.dtype);
		s += "\n// " + label + "\n";
		{   /* (round 5) the operands whose row stride the launch gives (their elements a row; 0: none), read by sk_kernel_compile; the others' fixed */
			std::vector<int64_t> rs = row_strides();
			bool any = false;
			for (int64_t v : rs) if (v) any = true;
			if (any) { s += "// skein-row-strides:"; for (int64_t v : rs) s += " " + std::to_string(v); s += "\n"; }
			for (size_t k = 0; k < leaves.size() && k < rs_use.size(); k++) if (rs_use[k] == 3) { const Type &t = leaves[k].node->t; s += "#define SK_RS_" + std::to_string(k) + " " + std::to_string(per_row(t, first_axis(t, -1))) + "\n"; }
		}
		s += "float sk_rh(float x) { return float(half(x)); }\n";
		s += "float sk_rb(float x) { uint u = asuint(x); if ((u & 0x7fffffffu) > 0x7f800000u) return asfloat(u | 0x400000u); u += 0x7fffu + ((u >> 16) & 1u); return asfloat(u & 0xffff0000u); }\n";
		s += "float sk_max(float a, float b) { return isnan(a) || isnan(b) ? a + b : max(a, b); }\n";
		if (uses_mma) s += std::string("#ifdef SK_MMA\n") + R"SK(float4 sk_mma(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, float b0, float b1, float b2, float b3, float4 c)
{
	__target_switch {
	case cuda:
		__requirePrelude(R"(static __forceinline__ __device__ float4 sk_mma_impl(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, float b0, float b1, float b2, float b3, float4 c) { float d0 = c.x, d1 = c.y, d2 = c.z, d3 = c.w; asm volatile("{ .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7, g0, g1, g2, g3; .reg .b32 A0, A1, A2, A3, B0, B1; cvt.rn.f16.f32 h0, %4; cvt.rn.f16.f32 h1, %5; cvt.rn.f16.f32 h2, %6; cvt.rn.f16.f32 h3, %7; cvt.rn.f16.f32 h4, %8; cvt.rn.f16.f32 h5, %9; cvt.rn.f16.f32 h6, %10; cvt.rn.f16.f32 h7, %11; cvt.rn.f16.f32 g0, %12; cvt.rn.f16.f32 g1, %13; cvt.rn.f16.f32 g2, %14; cvt.rn.f16.f32 g3, %15; mov.b32 A0, {h0, h1}; mov.b32 A1, {h2, h3}; mov.b32 A2, {h4, h5}; mov.b32 A3, {h6, h7}; mov.b32 B0, {g0, g1}; mov.b32 B1, {g2, g3}; mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {A0, A1, A2, A3}, {B0, B1}, {%0, %1, %2, %3}; }" : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(a4), "f"(a5), "f"(a6), "f"(a7), "f"(b0), "f"(b1), "f"(b2), "f"(b3)); return make_float4(d0, d1, d2, d3); })");
		__intrinsic_asm "sk_mma_impl($0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)";
	}
}
)SK" + "#endif\n";
		if (uses_coop) s += "#ifdef SK_COOP\nuint sk_subgroup() { return spirv_asm { OpCapability GroupNonUniform; result:$$uint = OpLoad builtin(SubgroupId:uint); }; }\n#endif\n";
		/* NumPy's divmod (the reference backend's), in float */
		s += "float sk_fmodp(float a, float b) { if (b == 0.0f) return fmod(a, b); float m = fmod(a, b); if (m != 0.0f) { if ((b < 0.0f) != (m < 0.0f)) m += b; } else m = asfloat(asuint(b) & 0x80000000u); return m; }\n";
		s += "float sk_fdiv(float a, float b) { if (b == 0.0f) return a / b; float m = fmod(a, b); float d = (a - m) / b; if (m != 0.0f) { if ((b < 0.0f) != (m < 0.0f)) d -= 1.0f; } float fl; if (d != 0.0f) { fl = floor(d); if (d - fl > 0.5f) fl += 1.0f; } else fl = asfloat(asuint(a / b) & 0x80000000u); return fl; }\n";
		for (const char *t : { "int", "int64_t" }) {
			std::string T(t);
			s += T + " sk_idiv_" + T + "(" + T + " a, " + T + " b) { if (b == " + T + "(0)) return " + T + "(0); " + T + " q = a / b; if ((SK_SREM(a, b) != " + T + "(0)) && ((a < " + T + "(0)) != (b < " + T + "(0)))) q -= " + T + "(1); return q; }\n";
			s += T + " sk_imod_" + T + "(" + T + " a, " + T + " b) { if (b == " + T + "(0)) return " + T + "(0); " + T + " r = SK_SREM(a, b); if (r != " + T + "(0) && ((r < " + T + "(0)) != (b < " + T + "(0)))) r += b; return r; }\n";
		}
		/* (round 5) a value of another lane of the warp. On CUDA with the whole warp named: Slang's WaveReadLaneAt keeps the mask of the
		 * lanes that reached the call, which it makes with a vote at every branch on the way (the reduction of several results a row,
		 * its exchange inside a loop: 7.1 us a launch against 1.9 with this, RTX 3090). Every exchange here is run by whole warps */
		if (body.find("sk_shfl(") != std::string::npos)
			for (const char *t : { "float", "int" })
				s += std::string(t) + " sk_shfl(" + t + " x, int l) { __target_switch { case cuda: __intrinsic_asm \"__shfl_sync(0xffffffffu, $0, $1)\"; default: return WaveReadLaneAt(x, l); } }\n";
		if (uses_sub0) s += "float sk_sub0(float x) { __target_switch { case cuda: __intrinsic_asm \"($0 - $0)\"; } }\n";
		if (uses_erf) s += "float sk_erf(float x) { __target_switch { case cuda: __intrinsic_asm \"erff($0)\"; } }\n";
		for (auto &t : tables) s += t.second;
		if (uses_coop) {
			/* The group's arrays with the matrices in use: each a multiple of 16 elements, a value alone followed by 15 more. Measured on
			 * NVIDIA's driver 580 (RTX 3090): a cooperative matrix loaded from or stored to the group's memory hangs the device when the
			 * arrays declared before it leave it at an offset that is no multiple of 16 bytes (arrays of 1, 2, 3, 5, 6 Float32 elements
			 * hung; of 4, 8, 12, 16 did not). SK_SH rounds only where the matrices are compiled in */
			s += "#ifdef SK_COOP\n#define SK_SH(n) (((n) + 15) / 16 * 16)\n#else\n#define SK_SH(n) (n)\n#endif\n";
			size_t p0 = 0;
			while (p0 < globals.size()) {
				size_t e = globals.find('\n', p0);
				std::string ln = globals.substr(p0, e - p0);
				p0 = e + 1;
				size_t a0 = ln.find('[');
				if (ln.compare(0, 12, "groupshared ")) s += ln + "\n";
				else if (a0 != std::string::npos) s += ln.substr(0, a0 + 1) + "SK_SH(" + ln.substr(a0 + 1, ln.find(']') - a0 - 1) + ")" + ln.substr(ln.find(']')) + "\n";
				else s += ln + "\n#ifdef SK_COOP\n" + ln.substr(0, ln.size() - 1) + "_pad[15];\n#endif\n";
				if (!ln.compare(0, 12, "groupshared ")) coop_pad += 15 * 8;
			}
		} else
		s += globals;
		/* (compiler 4) a warp a row with no group memory and no barrier: 4 rows a group (128 threads), where the rows divide */
		R = 1;
		if (T == 32 && S == 1 && !join_groups && jbase < 0 && N * Q >= 512 && globals.find("groupshared") == std::string::npos && body.find("GroupMemoryBarrier") == std::string::npos) R = 4;
		if (R > 1) s += "// skein-rows-param\n";
		s += "[shader(\"compute\")]\n[numthreads(" + std::to_string(T * R) + ", 1, 1)]\n";
		s += "void skein_kernel(uint3 sk_group : SV_GroupID, uint3 sk_thread : SV_GroupThreadID, SK_PARAMS)\n{\n";
		const std::string rv = Q > 1 ? "rq" : "row";   /* (sub-rows: the kernel's row rq is sub-row rq % Q of row rq / Q) */
		if (R > 1) s += "\tint " + rv + " = int(sk_group.x) * " + std::to_string(R) + " + int(sk_thread.x) / 32;\n\tint lane = int(sk_thread.x) % 32;\n#ifdef SK_ROWS\n\tif (" + rv + " >= SK_ROWS) return;\n#endif\n";   /* (the rows the launch gives: sk_kernel_compile, skein-rows-param) */
		else if (Q > 1) s += "\tint rq = int(sk_group.x);\n\tint lane = int(sk_thread.x);\n";
		else if (S > 1) s += "\tint row = int(sk_group.x) / " + std::to_string(S) + ";\n\tint lane = (int(sk_group.x) % " + std::to_string(S) + ") * " + std::to_string(T) + " + int(sk_thread.x);\n";
		else s += "\tint row = int(sk_group.x);\n\tint lane = int(sk_thread.x);\n";
		if (Q > 1) s += "\tint row = rq / " + std::to_string(Q) + ";\n\tint sub = rq % " + std::to_string(Q) + ";\n";
		s += body;
		s += "}\n";
		return s;
	}
};

/* ---- the node's decomposition: the part as the lowering made it, over the node's operands ---- */
struct Dec {
	std::vector<sk_expr *> outs;   /* held */
	std::vector<sk_expr *> from;   /* per operand: the node of the part it stands for (held), or null */
	~Dec() { for (sk_expr *e : outs) release(e); for (sk_expr *e : from) if (e) release(e); }
};
void dec_free(void *p) { delete (Dec *)p; }
sk_status dec_run(void *ud, sk_context *ctx, const sk_expr *const *ops, size_t n, const sk_attr *, size_t, sk_expr **out, size_t nout)
{
	const Dec *d = (const Dec *)ud;
	std::map<const sk_expr *, sk_expr *> repl;
	for (size_t i = 0; i < n && i < d->from.size(); i++) if (d->from[i] && d->from[i] != ops[i] && !repl.count(d->from[i])) repl[d->from[i]] = const_cast<sk_expr *>(ops[i]);
	std::vector<sk_expr *> res;
	const uint64_t before = expr_serial_now();
	if (!substitute(ctx, nullptr, 0, d->outs, res, nullptr, nullptr, &repl)) return last_status();
	/* (compiler round 4) the operations take the places the group's nodes had among the steps (never before their operands'), as fusion's own
	 * rewrite keeps them: made anew they were last in the written order, the order a backend lays a plan's memory out by, and a
	 * checkpointed training step with one kernel of two declined held 722 MB where the unfused step holds 247 */
	{
		std::set<const sk_expr *> seen;
		std::function<void(const sk_expr *, sk_expr *)> place = [&](const sk_expr *o, sk_expr *nw) {
			if (nw->serial <= before || !seen.insert(nw).second) return;   /* (an operand of the kernel, or a node placed already) */
			uint64_t m = o->made;
			if (nw->op == o->op && nw->n == o->n) for (uint32_t k = 0; k < nw->n; k++) place(o->in[k], nw->in[k]);
			for (uint32_t k = 0; k < nw->n; k++) m = std::max(m, nw->in[k]->made);
			nw->made = m;
		};
		for (size_t k = 0; k < res.size() && k < d->outs.size(); k++) if (res[k]) place(d->outs[k], res[k]);
	}
	for (size_t k = 0; k < nout && k < res.size(); k++) out[k] = res[k];
	for (size_t k = nout; k < res.size(); k++) release(res[k]);
	return SK_OK;
}

/* a weak scalar as a constant of dtype dt (the kind of value it holds converted: an int read as a float is that float) */
sk_expr *typed_constant(sk_context *ctx, const sk_expr *x, int dt)
{
	const int wk = x->t.weak ? x->t.weak : (int)x->iv[1] + 1;
	const double d = wk == 3 ? x->fv : (double)x->iv[0];
	const int64_t i = wk == 3 ? (int64_t)x->fv : x->iv[0];
	const int c = ctype(dt);
	return c == C_F ? constant_new(ctx, 3, 0, d, dt) : c == C_B ? constant_new(ctx, 1, i != 0, (double)(i != 0), dt) : constant_new(ctx, 2, i, (double)i, dt);
}

uint64_t fnv(const std::string &s, uint64_t h = 1469598103934665603ull) { for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } return h; }
std::string hex(uint64_t v) { char b[20]; snprintf(b, sizeof b, "%016" PRIx64, v); return b; }

} // namespace

std::string kernel_id(const sk_step &s)
{
	for (uint32_t k = 0; k < s.nattrs; k++) if (!strcmp(s.attrs[k].name, "source") && s.attrs[k].kind == SK_ATTR_STRING) return hex(fnv(s.attrs[k].u.s)).substr(0, 8);
	return "";
}

namespace {
/* the node of a formed kernel (g), its results replacing outs */
/* real: (fusion at a run's sizes) the graph's nodes the part's stand-ins of known sizes stand for: the node's operands */
/* dec_out: (a joined kernel) what the node decomposes into in place of outs[0]: the same value from the same operands */
bool node_of(sk_context *ctx, Gen &g, std::vector<sk_expr *> &outs, const char *lb, std::string &note, const std::map<const sk_expr *, sk_expr *> *real = nullptr, sk_expr *dec_out = nullptr)
{
	auto real_of = [&](const sk_expr *x) -> sk_expr * { if (real) { auto it = real->find(x); if (it != real->end()) return it->second; } return const_cast<sk_expr *>(x); };
	const int64_t rows = g.join_groups ? 1 : g.N;   /* (a joined kernel: one row, the whole result, over the groups of its parts) */
	std::string src = g.source(lb);
	std::string key = hex(fnv(src));
	/* the node: operands (weak scalars as constants of the dtype the kernel reads them in), results of the outputs' types */
	std::vector<sk_expr *> ops;
	Dec *dec = new Dec();
	for (const Gen::Leaf &l : g.leaves) {
		sk_expr *x = real_of(l.node);
		if (x->t.dtype < 0) x = typed_constant(ctx, x, l.dtype);
		else retain(x);
		ops.push_back(x);
		dec->from.push_back(retain(const_cast<sk_expr *>(l.node)));
	}
	/* the decomposition's operands that the kernel does not read (a named operation's operand its expansion left out): operands too, unread */
	{
		std::set<const sk_expr *> have;
		for (const Gen::Leaf &l : g.leaves) have.insert(l.node);
		std::set<const sk_expr *> seen;
		std::vector<const sk_expr *> st(outs.begin(), outs.end());
		while (!st.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (!seen.insert(x).second) continue;
			if (!g.in_part(x)) {
				bool written = false;   /* (round 10: a table of positions written into the code likewise) */
				for (auto &t : g.tables) if (t.first == x) written = true;
				if (!have.count(x) && x->op != SKOP_SCAN && x->op != SKOP_CONSTANT && !written) {   /* (round 3: a constant written into the kernel stays a constant of the decomposition) */
					int dt = x->t.dtype >= 0 ? x->t.dtype : default_dtype(x->t.weak);
					if (ctype(dt) < 0 && x->t.dtype >= 0) { delete dec; for (sk_expr *o : ops) release(o); note = std::string("an operand of ") + dtname(x->t.dtype); return false; }
					sk_expr *y = x->t.dtype < 0 ? typed_constant(ctx, x, dt) : retain(real_of(x));
					ops.push_back(y);
					dec->from.push_back(retain(const_cast<sk_expr *>(x)));
					have.insert(x);
				}
				continue;
			}
			for (uint32_t k = 0; k < x->n; k++) st.push_back(x->in[k]);
		}
	}
	if (ops.size() + outs.size() > 32) { delete dec; for (sk_expr *o : ops) release(o); note = "more than 32 operands and results"; return false; }
	for (sk_expr *o : outs) dec->outs.push_back(retain(dec_out ? dec_out : o));
	/* the source names every operand the decomposition has: those after the kernel's own leaves are declared but not read */
	if (ops.size() > g.leaves.size()) {
		std::string extra;
		for (size_t i = g.leaves.size(); i < ops.size(); i++) extra += std::string(" ") + dshort(ops[i]->t.dtype);
		size_t semi = src.find(" ;");
		src.insert(semi, extra);
		key = hex(fnv(src));
	}
	/* (round 2) sizes for the launch: per result its elements a row; per operand the number of rows its elements are a multiple of (in_mult, 0:
	 * not read along the rows) and that multiple (in_static): a run whose sizes differ is not launched (its sizes known only when it runs) */
	std::vector<int64_t> oel, odts, imult, istat;
	for (size_t j = 0; j < outs.size(); j++) { oel.push_back(g.join_groups ? numel(outs[j]->t) : g.row_elems(j)); odts.push_back(outs[j]->t.dtype); }
	for (size_t i = 0; i < ops.size(); i++) {
		const sk_expr *x = dec->from[i];
		int sym = -1;
		for (int a = 0; a < x->t.ndim; a++) if (x->t.dims[a] < 0) sym = a;
		if (sym < 0) { imult.push_back(0); istat.push_back(x->t.ndim < 0 ? 1 : numel(x->t)); continue; }
		auto it = g.lax.find(x);
		if (i >= g.leaves.size()) { imult.push_back(-1); istat.push_back(0); continue; }   /* (not read: not checked) */
		if (it == g.lax.end() || it->second.first != sym) { delete dec; for (sk_expr *o : ops) release(o); note = "an operand of a size known only when it runs, not along the rows"; return false; }
		imult.push_back(it->second.second);
		istat.push_back(Gen::per_row(x->t, sym));
	}
	std::vector<int64_t> irs = g.row_strides();   /* (round 5) per operand: its elements a row where the launch gives its row stride (0: not) */
	irs.resize(ops.size(), 0);
	std::vector<sk_attr> at(15);
	memset(at.data(), 0, sizeof(sk_attr) * at.size());
	at[0].name = "source"; at[0].kind = SK_ATTR_STRING; at[0].u.s = src.c_str();
	at[1].name = "entry"; at[1].kind = SK_ATTR_STRING; at[1].u.s = "skein_kernel";
	at[2].name = "threads"; at[2].kind = SK_ATTR_INT; at[2].u.i = g.T * g.R;
	at[3].name = "rows"; at[3].kind = SK_ATTR_INT; at[3].u.i = rows;
	at[4].name = "shared"; at[4].kind = SK_ATTR_INT; at[4].u.i = g.shared_bytes;
	at[5].name = "label"; at[5].kind = SK_ATTR_STRING; at[5].u.s = lb;
	at[6].name = "row_elems"; at[6].kind = SK_ATTR_INTS; at[6].u.ints.data = oel.data(); at[6].u.ints.count = oel.size();
	at[7].name = "out_dtypes"; at[7].kind = SK_ATTR_INTS; at[7].u.ints.data = odts.data(); at[7].u.ints.count = odts.size();
	at[8].name = "in_mult"; at[8].kind = SK_ATTR_INTS; at[8].u.ints.data = imult.data(); at[8].u.ints.count = imult.size();
	at[10].name = "splits"; at[10].kind = SK_ATTR_INT; at[10].u.i = g.join_groups ? g.join_groups : g.S;
	at[11].name = "shared_units"; at[11].kind = SK_ATTR_INT; at[11].u.i = g.coop_bytes ? g.coop_bytes + g.coop_pad : 0;   /* (more of the group's memory where the target's matrix units are used: the operands' copies and the arrays' rounding) */
	at[9].name = "in_static"; at[9].kind = SK_ATTR_INTS; at[9].u.ints.data = istat.data(); at[9].u.ints.count = istat.size();
	at[12].name = "in_rowstride"; at[12].kind = SK_ATTR_INTS; at[12].u.ints.data = irs.data(); at[12].u.ints.count = irs.size();
	at[14].name = "sub_rows"; at[14].kind = SK_ATTR_INT; at[14].u.i = g.Q;   /* (compiler 4) each row run as sub_rows rows: rows * sub_rows / rows_a_group the groups */
	at[13].name = "rows_a_group"; at[13].kind = SK_ATTR_INT; at[13].u.i = g.R;   /* (compiler 4) rows a group: threads is the group's, rows / rows_a_group the groups */
	std::vector<sk_dtype> odt;
	std::vector<int32_t> ond;
	std::vector<std::vector<int64_t>> odims;
	std::vector<const int64_t *> odp;
	for (sk_expr *o : outs) {
		odt.push_back((sk_dtype)o->t.dtype);
		ond.push_back(o->t.ndim);
		odims.emplace_back(o->t.dims, o->t.dims + o->t.ndim);
	}
	for (auto &d : odims) odp.push_back(d.data());
	std::string k = std::string(KERNEL_NAME) + ":" + key;
	sk_external_def def;
	memset(&def, 0, sizeof def);
	def.struct_size = sizeof def;
	def.name = KERNEL_NAME; def.key = k.c_str();
	def.attrs = at.data(); def.nattrs = at.size();
	def.noutputs = outs.size(); def.output_dtypes = odt.data(); def.output_ndims = ond.data(); def.output_dims = odp.data();
	def.user_data = dec; def.free_user_data = dec_free;
	std::vector<sk_operand> opv(ops.size());
	for (size_t i = 0; i < ops.size(); i++) { memset(&opv[i], 0, sizeof opv[i]); opv[i].kind = SK_OPERAND_EXPR; opv[i].u.expr = ops[i]; }
	std::vector<sk_expr *> res(outs.size(), nullptr);
	sk_status st = external_decomposable(ctx, &def, dec_run, opv.data(), opv.size(), res.data(), res.size());
	for (sk_expr *o : ops) release(o);
	if (st != SK_OK) { delete dec; note = std::string("the node: ") + (last_error()->message ? last_error()->message : ""); return false; }
	for (size_t i = 0; i < outs.size(); i++) { release(outs[i]); outs[i] = res[i]; }
	note = std::string("kernel ") + key.substr(0, 8) + ": " + lb;
	if (getenv("SKEIN_KERNEL_DEBUG")) fprintf(stderr, "---- generated kernel %s\n%s", key.c_str(), src.c_str());
	return true;
}
} // namespace

bool form_rows(sk_context *ctx, uint64_t start, std::vector<sk_expr *> &outs, int64_t rows, const std::string &origin, std::string &note)
{
	Gen g;
	g.ctx = ctx; g.start = start; g.N = rows;
	if (rows < 1) { note = "no rows"; return false; }
	if (!g.form(outs)) { note = g.why; return false; }
	char lb[300];
	snprintf(lb, sizeof lb, "%" PRId64 " rows, %d threads a row, from %s: %d reductions, %d scans, %zu operands", rows, g.T, origin.c_str(), g.nreductions, g.nscans, g.leaves.size());
	return node_of(ctx, g, outs, lb, note);
}

/* (compiler round 10, decision 42 step 5) the runs of one loop over tiles of several shapes as ONE kernel. Each part is formed as the
 * kernel it would be alone (its own rows, its own code), over one list of operands; the kernel's code is the parts' one after another,
 * a group running the part its number falls in, and each part stores its rows where they lie in the joined value. The group's arrays
 * are the parts' in common: the parts are the same code at other sizes, so their arrays pair off, each as large as its largest use.
 * The node says one row (the whole joined value) split over the groups of all the parts. Its decomposition is `apart`: the same value
 * as the caller makes it with a kernel per part, so a backend that does not take the joined node runs what it ran before. */
bool form_joined(sk_context *ctx, const std::vector<JoinPart> &parts, uint64_t src_start, uint64_t join_start, sk_expr *&joined, sk_expr *apart, const std::string &origin, std::string &note)
{
	if (parts.size() < 2) { note = "one part"; return false; }
	for (int a = 0; a < joined->t.ndim; a++) if (joined->t.dims[a] < 0) { note = "a joined value of a size known only when it runs"; return false; }
	/* the views each part reads through: from its nodes down, the slices, reshapes and permutations made since src_start (the loop's
	 * source: its tiles) */
	std::vector<std::set<const sk_expr *>> views(parts.size());
	for (size_t k = 0; k < parts.size(); k++) {
		std::vector<const sk_expr *> st{ parts[k].out };
		std::set<const sk_expr *> seen;
		while (!st.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (leaf_op(x) || !seen.insert(x).second) continue;
			if (x->serial <= parts[k].start) {
				if (x->serial <= src_start || (x->op != SKOP_SLICE && x->op != SKOP_RESHAPE && x->op != SKOP_PERMUTE_DIMS && x->op != SKOP_CONTIGUOUS)) continue;
				views[k].insert(x);
			}
			for (uint32_t q = 0; q < x->n; q++) st.push_back(x->in[q]);
		}
	}
	std::vector<std::unique_ptr<Gen>> gs;
	auto form_all = [&](bool through) {
		int T = 0;
		for (int round = 0; round < 2; round++) {
			gs.clear();
			int Tm = 0;
			bool same = true;
			for (size_t k = 0; k < parts.size(); k++) {
				const JoinPart &p = parts[k];
				std::unique_ptr<Gen> g(new Gen());
				g->ctx = ctx; g->start = p.start; g->N = p.rows; g->forceT = T; g->tables_on = true;
				g->jbase = p.base; g->jcols = p.cols; g->jstride = p.stride;
				if (through && !views[k].empty()) g->through = &views[k];
				if (!gs.empty()) { g->leaves = gs.back()->leaves; g->leaf_ix = gs.back()->leaf_ix; g->rs_use = gs.back()->rs_use; g->tables = gs.back()->tables; }
				std::vector<sk_expr *> o{ p.out };
				if (p.rows < 1) { note = "a part of no rows"; return false; }
				if (!g->form(o)) { note = g->why; return false; }
				if (g->S != 1) { note = "a part whose rows are split over groups"; return false; }
				if (p.out->t.dtype != joined->t.dtype) { note = "parts of other dtypes than the joined value"; return false; }
				if (Tm && g->T != Tm) same = false;
				Tm = std::max(Tm, g->T);
				gs.push_back(std::move(g));
			}
			if (same) return true;
			T = Tm;
		}
		note = "parts of different threads a group";
		return false;
	};
	bool through = false;
	for (auto &v : views) if (!v.empty()) through = true;
	if (through && !form_all(true)) through = false;
	if (!through && !form_all(false)) return false;
	Gen &f = *gs.back();
	/* the group's arrays: each part's, largest first within a kind (its type, an array or one value, of the matrix units or not), take
	 * the joined kernel's arrays of that kind in order, each as large as its largest use; the parts' code names them anew */
	struct Slot { std::string kind; int64_t n; };
	std::vector<Slot> slots;
	std::vector<std::map<std::string, std::string>> names(gs.size());
	for (size_t k = 0; k < gs.size(); k++) {
		std::map<std::string, std::vector<std::pair<int64_t, std::string>>> mine;
		bool units = false;
		for (size_t p0 = 0; p0 < gs[k]->globals.size(); ) {
			size_t e = gs[k]->globals.find('\n', p0);
			std::string l = gs[k]->globals.substr(p0, e - p0);
			p0 = e + 1;
			if (!l.compare(0, 6, "#ifdef")) { units = true; continue; }
			if (!l.compare(0, 6, "#endif")) { units = false; continue; }
			size_t t1 = l.find(' ', 12), a0 = l.find('['), end = l.find(';');
			if (l.compare(0, 12, "groupshared ") || t1 == std::string::npos || end == std::string::npos) { note = "a part's group memory the join does not know: " + l; return false; }
			const std::string type = l.substr(12, t1 - 12), name = l.substr(t1 + 1, (a0 == std::string::npos ? end : a0) - t1 - 1);
			mine[std::string(units ? "u " : "g ") + (a0 == std::string::npos ? "1 " : "n ") + type].push_back({ a0 == std::string::npos ? 1 : atoll(l.c_str() + a0 + 1), name });
		}
		for (auto &kv : mine) {
			std::stable_sort(kv.second.begin(), kv.second.end(), [](const std::pair<int64_t, std::string> &a, const std::pair<int64_t, std::string> &b) { return a.first > b.first; });
			size_t q = 0;
			for (auto &an : kv.second) {
				while (q < slots.size() && slots[q].kind != kv.first) q++;
				if (q == slots.size()) slots.push_back({ kv.first, 0 });
				slots[q].n = std::max(slots[q].n, an.first);
				names[k][an.second] = "sg" + std::to_string(q++);
			}
		}
	}
	std::string globals;
	int64_t shared = 0, groups = 0, coop = 0;
	for (int units = 0; units < 2; units++) {
		bool any = false;
		for (size_t q = 0; q < slots.size(); q++) {
			const Slot &sl = slots[q];
			if ((sl.kind[0] == 'u') != (units == 1)) continue;
			if (units && !any) globals += "#ifdef SK_COOP\n";
			any = true;
			const std::string type = sl.kind.substr(4);
			globals += "groupshared " + type + " sg" + std::to_string(q) + (sl.kind[2] == 'n' ? "[" + std::to_string(sl.n) + "]" : "") + ";\n";
			if (!units) shared += sl.kind[2] == 'n' ? sl.n * (type == "int64_t" ? 8 : 4) : 8;
		}
		if (units && any) globals += "#endif\n";
	}
	auto renamed = [](const std::string &code, const std::map<std::string, std::string> &nm) {
		std::string r;
		for (size_t p0 = 0; p0 < code.size(); ) {
			const unsigned char c = (unsigned char)code[p0];
			if (!(isalpha(c) || c == '_')) { r += code[p0++]; continue; }
			size_t e = p0;
			while (e < code.size() && (isalnum((unsigned char)code[e]) || code[e] == '_')) e++;
			const std::string id = code.substr(p0, e - p0);
			auto it = nm.find(id);
			r += it == nm.end() ? id : it->second;
			p0 = e;
		}
		return r;
	};
	std::string body;
	int reductions = 0, nscans = 0;
	for (size_t k = 0; k < gs.size(); k++) {
		body += k ? "\telse " : "\t";
		if (k + 1 < gs.size()) body += "if (row < " + std::to_string(groups + gs[k]->N) + ") ";
		body += "{\n";
		if (groups) body += "\trow -= " + std::to_string(groups) + ";\n";
		body += renamed(gs[k]->body, names[k]) + "\t}\n";
		groups += gs[k]->N;
		coop = std::max(coop, gs[k]->coop_bytes);
		reductions += gs[k]->nreductions; nscans += gs[k]->nscans;
		f.uses_erf |= gs[k]->uses_erf; f.uses_sub0 |= gs[k]->uses_sub0; f.uses_mma |= gs[k]->uses_mma; f.uses_coop |= gs[k]->uses_coop;
	}
	if (groups >= ((int64_t)1 << 30)) { note = "2^30 groups or more"; return false; }
	f.body = body; f.globals = globals; f.shared_bytes = shared; f.coop_bytes = coop; f.join_groups = groups; f.S = 1;
	for (int &u : f.rs_use) if (u & 1) u = 3;   /* (no row stride from the launch: the parts' rows are not the node's) */
	/* what the node computes: the parts and the nodes that join them (reshapes and concatenations made after the parts) */
	std::set<const sk_expr *> reg;
	for (size_t k = 0; k < gs.size(); k++) {
		const uint64_t st = parts[k].start;
		std::vector<sk_expr *> o{ parts[k].out };
		for (const sk_expr *x : gs[k]->collect(o, [&](const sk_expr *e) { return !leaf_op(e) && (e->serial > st || (through && views[k].count(e))); })) reg.insert(x);
	}
	{
		std::vector<const sk_expr *> st{ joined };
		std::set<const sk_expr *> seen;
		while (!st.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (reg.count(x) || !seen.insert(x).second) continue;
			if (x->serial <= join_start || (x->op != SKOP_RESHAPE && x->op != SKOP_CONCAT)) { note = std::string("the parts' values joined through ") + op_names[x->op]; return false; }
			for (uint32_t q = 0; q < x->n; q++) st.push_back(x->in[q]);
		}
		reg.insert(seen.begin(), seen.end());
	}
	f.regset = &reg; f.start = UINT64_MAX;
	char lb[300];
	snprintf(lb, sizeof lb, "%" PRId64 " rows in %zu parts, %d threads a row, from %s: %d reductions, %d scans, %zu operands", groups, gs.size(), f.T, origin.c_str(), reductions, nscans, f.leaves.size());
	std::vector<sk_expr *> outs{ joined };
	if (!node_of(ctx, f, outs, lb, note, nullptr, apart)) return false;
	joined = outs[0];
	return true;
}

/* ---- (round 2) fusion: the element-wise and row-wise operations of a graph in groups, each group one generated kernel ---- */
namespace {
/* (compiler 4) the row's own result of a norm's gradient (rms_norm_grad, layer_norm_grad: dx, of dy's shape; the weight's and the bias's are
 * sums over the rows): its operation, else null. The result is a member, its operation computed inside the kernel from the operation's
 * operands; the other results stay the operation's (the backend computes what is read of it). The result of a node of several results was
 * never a member, and Qwen3's backward norms stayed the backend's apart from the products' widenings and the residual adds around them, where
 * torch.compile makes each one kernel */
const sk_expr *row_result_of(const sk_expr *x)
{
	if (x->op != SKOP_RESULT || x->n != 1 || x->iv.empty() || x->iv[0] != 0) return nullptr;
	const sk_expr *o = x->in[0];
	if ((o->op != SKOP_RMS_NORM_GRAD && o->op != SKOP_LAYER_NORM_GRAD) || o->n < 2) return nullptr;
	const sk::Type &d = o->in[0]->t;
	if (d.ndim != x->t.ndim) return nullptr;
	for (int a = 0; a < d.ndim; a++) if (d.dims[a] != x->t.dims[a]) return nullptr;
	return o;
}
/* a node's operands as grouping sees them: a row result's are its operation's */
std::pair<sk_expr *const *, uint32_t> group_operands(const sk_expr *x)
{
	const sk_expr *o = row_result_of(x);
	return o ? std::make_pair((sk_expr *const *)o->in, o->n) : std::make_pair((sk_expr *const *)x->in, x->n);
}

/* an operation a kernel can compute, by itself (a group's member): the generator's primitives, and the named operations whose decompositions are
 * made of them (the products, attention, sorting and the rest keep their kernels: cuBLAS, ggml's, the plugin's) */
bool fusable_op(const sk_expr *x)
{
	switch (x->op) {
	case SKOP_RESULT: if (!row_result_of(x)) return false; break;
	SKOP_CASES_UNARY_FLOAT case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_BROADCAST_TO: case SKOP_FLIP: case SKOP_CONTIGUOUS: case SKOP_CONCAT: case SKOP_TAKE: case SKOP_PAD: case SKOP_SLICE: case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_LESS: case SKOP_EQUAL: case SKOP_WHERE: case SKOP_CAST: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD:   /* (compiler 4) of floats (integers: below): the generator's sk_fdiv. Left to the backend, ggml's
	                                                   * lowering is about 20 operations over the value (the chess step's board bits: 2.3 ms) */
	case SKOP_SUM: case SKOP_MAX:
	case SKOP_RMS_NORM: case SKOP_LAYER_NORM: case SKOP_SOFTMAX: case SKOP_SILU: case SKOP_GELU: case SKOP_SOFTPLUS: case SKOP_CLAMP:
	case SKOP_RMS_NORM_GRAD: case SKOP_SOFTMAX_GRAD: case SKOP_SILU_GRAD:
		break;
	default: return false;
	}
	if (ctype(x->t.dtype) < 0) return false;
	/* (integer values stay the backend's: its proof that they are within range (ggml computes integers in Float32, 2^24) reads the operations
	 * that make them, which a kernel's result hides; index arithmetic is cheap) */
	if (ctype(x->t.dtype) == C_I32 || ctype(x->t.dtype) == C_I64) return false;
	const auto in = group_operands(x);
	for (uint32_t k = 0; k < in.second; k++) if (in.first[k]->t.dtype >= 0 && ctype(in.first[k]->t.dtype) < 0) return false;   /* (a block-quantised operand: its own kernel) */
	for (uint32_t k = 0; k < in.second; k++) {   /* (a block-quantised value widened: a backend may hold the widened value in its blocks (ggml reads a weight so)) */
		const sk_expr *o = in.first[k];
		while (o->op == SKOP_RESHAPE || o->op == SKOP_PERMUTE_DIMS || o->op == SKOP_BROADCAST_TO || o->op == SKOP_SLICE) o = o->in[0];
		if (o->op == SKOP_CAST && o->in[0]->t.dtype >= 0 && ctype(o->in[0]->t.dtype) < 0) return false;
	}
	return true;
}
/* an operation that costs a kernel of its own when it is not fused (a view, a broadcast read in place, does not) */
bool costs_kernel(const sk_expr *x) { return x->op != SKOP_RESHAPE && x->op != SKOP_BROADCAST_TO && x->op != SKOP_PERMUTE_DIMS && x->op != SKOP_SLICE; }

struct Bits {
	std::vector<uint64_t> w;
	void set(size_t i) { if (w.size() <= i / 64) w.resize(i / 64 + 1, 0); w[i / 64] |= 1ull << (i % 64); }
	void merge(const Bits &o) { if (w.size() < o.w.size()) w.resize(o.w.size(), 0); for (size_t i = 0; i < o.w.size(); i++) w[i] |= o.w[i]; }
	bool meets(const Bits &o) const { for (size_t i = 0; i < w.size() && i < o.w.size(); i++) if (w[i] & o.w[i]) return true; return false; }
};
} // namespace

void fuse(sk_context *ctx, const std::vector<sk_expr *> &roots, std::map<const sk_expr *, sk_expr *> &replace, std::vector<std::string> &notes,
	const std::map<const sk_expr *, std::vector<int64_t>> *sizes, const std::set<const sk_expr *> *leave, std::map<const void *, std::vector<const sk_expr *>> *formed,
	const std::vector<std::vector<const sk_expr *>> *replay, double *peak)
{
	DecompMemoScope decomps;   /* (a gradient operation decomposed once for every try of its groups: core.h) */
	/* the nodes, operands first */
	std::vector<const sk_expr *> order;
	{
		std::set<const sk_expr *> seen;
		std::vector<const sk_expr *> st(roots.begin(), roots.end());
		while (!st.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (!seen.insert(x).second) continue;
			order.push_back(x);
			if (x->op == SKOP_SCAN || x->op == SKOP_WHILE_LOOP || x->op == SKOP_COND) {}   /* (their bodies are not this graph's nodes) */
			for (uint32_t k = 0; k < x->n; k++) st.push_back(x->in[k]);
		}
		std::sort(order.begin(), order.end(), [](const sk_expr *a, const sk_expr *b) { return a->serial < b->serial; });
	}
	std::unordered_map<const sk_expr *, size_t> pos;
	for (size_t i = 0; i < order.size(); i++) pos[order[i]] = i;
	/* a product's weight as its backend reads it (a tensor, through views, casts and a take of chosen rows: an indexed product, ggml's MUL_MAT_ID)
	 * stays as it is: fused, the product would get a computed copy */
	std::set<const sk_expr *> keep;
	if (leave) keep = *leave;   /* (compiler round 4) what the backend computes inside operations of its own */
	{
		std::function<bool(const sk_expr *)> weightside = [&](const sk_expr *x) -> bool {
			if (x->op == OP_TENSOR) return true;
			switch (x->op) {
			case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_CAST: case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_TAKE: return weightside(x->in[0]);
			default: return false;
			}
		};
		/* (a GLU, silu or gelu of one product times another of the same activation: the backend that computes it inside its products' kernel
		 * says so, sk_backend.own_steps. A rule here kept every such pair from fusion, where under autocast the products are the plugin's own
		 * BFloat16 ones and ggml-cuda fuses nothing: Qwen3's MLP ran as silu and mul with five conversions around them, 28 layers) */
		for (const sk_expr *x : order) {
			if (x->op != SKOP_MATMUL) continue;
			for (uint32_t k = 0; k < x->n; k++) {
				if (!weightside(x->in[k])) continue;
				for (const sk_expr *y = x->in[k]; y->op != OP_TENSOR; y = y->in[0]) keep.insert(y);
			}
		}
		/* a lookup of a stored table's rows (an embedding): the backend's gather, from where the table is (a table the graph only looks rows up in
		 * stays in host memory: round 67); fused, the kernel would read the whole table on the device */
		for (const sk_expr *x : order) {
			if (x->op != SKOP_TAKE || !weightside(x->in[0])) continue;
			keep.insert(x);
			for (const sk_expr *y = x->in[0]; y->op != OP_TENSOR; y = y->in[0]) keep.insert(y);
		}
		/* (compiler round 3) and every other take(): an index out of range is an error (the reference backend's, the language's "positions are
		 * checked", the ggml plugin's check of the indices before or after a run). A generated kernel clamps the index and has no way to report
		 * it, so fused the error was lost. The take stays the backend's operation; what is around it fuses. (The kernels the SkeinLang lowering
		 * forms keep their takes: its positions are known when building, or carry the lowering's own check) */
		for (const sk_expr *x : order) if (x->op == SKOP_TAKE) keep.insert(x);
	}
	/* groups: each fusable node starts one; a node joins its operands' groups unless that makes a cycle (a path from a group back into it through a
	 * node outside it). reach[v]: the groups (first ids) with a path to v; mask: the first ids of a group's merged ids */
	std::vector<int> gid(order.size(), -1), parent;
	std::vector<Bits> reach(order.size()), ids;
	std::function<int(int)> find = [&](int g) { while (parent[(size_t)g] != g) g = parent[(size_t)g] = parent[(size_t)parent[(size_t)g]]; return g; };
	std::vector<std::vector<size_t>> members;
	for (size_t i = 0; i < order.size(); i++) {
		const sk_expr *x = order[i];
		Bits rin;   /* what reaches x through its operands */
		for (uint32_t k = 0; k < x->n; k++) rin.merge(reach[pos[x->in[k]]]);
		if (!leaf_op(x) && fusable_op(x) && !keep.count(x)) {
			int g = (int)parent.size();
			parent.push_back(g);
			ids.emplace_back(); ids.back().set((size_t)g);
			members.emplace_back();
			/* the operands' groups, joined one by one while no path leaves the union and comes back */
			const auto xin = group_operands(x);
			for (uint32_t k = 0; k < xin.second; k++) {
				const sk_expr *u = xin.first[k];
				int ug = gid[pos[u]] >= 0 ? find(gid[pos[u]]) : -1;
				if (ug < 0 || ug == find(g)) continue;
				Bits S = ids[(size_t)find(g)];
				S.merge(ids[(size_t)ug]);
				bool cyc = false;
				/* x's other operands outside the union must not be reached from it */
				for (uint32_t j = 0; j < xin.second && !cyc; j++) {
					const sk_expr *w = xin.first[j];
					int wg = gid[pos[w]] >= 0 ? find(gid[pos[w]]) : -1;
					if (wg == ug || wg == find(g)) continue;
					if (reach[pos[w]].meets(S)) cyc = true;
				}
				/* the members' operands outside the union likewise */
				for (int gg : { ug, find(g) }) for (size_t m : members[(size_t)gg]) for (uint32_t j = 0; j < group_operands(order[m]).second && !cyc; j++) {
					const sk_expr *w = group_operands(order[m]).first[j];
					int wg = gid[pos[w]] >= 0 ? find(gid[pos[w]]) : -1;
					if (wg == ug || wg == find(g)) continue;
					if (reach[pos[w]].meets(S)) cyc = true;
				}
				if (cyc) continue;
				int a = find(g);
				parent[(size_t)a] = ug;
				ids[(size_t)ug].merge(ids[(size_t)a]);
				members[(size_t)ug].insert(members[(size_t)ug].end(), members[(size_t)a].begin(), members[(size_t)a].end());
				members[(size_t)a].clear();
			}
			int r = find(g);
			gid[i] = r;
			members[(size_t)r].push_back(i);
			rin.set((size_t)g);
		}
		reach[i] = rin;
	}
	/* (cleanup 12) the groups of an earlier plan of the class, as they were: not the groups formed again from the nodes it kept (left out, the nodes
	 * of declined groups changed how the rest joined: another partition, other kernels, other rounding) */
	if (replay) {
		members.clear(); parent.clear();
		for (const auto &g : *replay) {
			std::vector<size_t> m;
			for (const sk_expr *e : g) { auto it = pos.find(e); if (it != pos.end()) m.push_back(it->second); }
			std::sort(m.begin(), m.end());
			parent.push_back((int)members.size());
			members.push_back(std::move(m));
		}
	}
	/* the reach sets name first ids; a group's members' reach holds its own first ids too (that is not a cycle: the checks above skip members) */
	/* each group: its outputs (members read from outside it, or roots), formed into one kernel */
	std::set<const sk_expr *> rootset(roots.begin(), roots.end());
	std::unordered_map<const sk_expr *, std::vector<const sk_expr *>> users;
	for (const sk_expr *x : order) for (uint32_t k = 0; k < x->n; k++) users[x->in[k]].push_back(x);
	/* a group: formed, else split in two along the order its nodes were made (each half still has no cycle: a path from the later half back into
	 * the earlier one would run against that order), each half tried in turn */
	/* x's type at the run's sizes (sizes: per node its dimensions in the program specialised to them) */
	auto sized = [&](const sk_expr *x) {
		Type t = x->t;
		if (!sizes) return t;
		auto it = sizes->find(x);
		if (it != sizes->end() && (int)it->second.size() == t.ndim) for (int a = 0; a < t.ndim; a++) if (t.dims[a] < 0 && it->second[(size_t)a] >= 0) t.dims[a] = it->second[(size_t)a];
		return t;
	};
	auto symbolic = [](const Type &t) { for (int a = 0; a < t.ndim; a++) if (t.dims[a] < 0) return true; return false; };
	/* (compiler round 6) the bytes alive at each position of that order, unfused, and their peak: what a group may add where the plan
	 * holds less (the memory rule below). Made at the first group that asks; a formed group's change is added */
	std::vector<double> alive;
	double alive_peak = 0, leaves = 0;   /* (leaves: the weights, inputs and constants the plan reads, held throughout) */
	auto value_bytes = [&](const sk_expr *x) -> double {
		return type_bytes(sized(x));
	};
	auto alive_made = [&]() {
		if (!alive.empty()) return;
		alive.assign(order.size() + 1, 0.0);
		for (size_t i = 0; i < order.size(); i++) {
			const sk_expr *x = order[i];
			if (leaf_op(x)) { leaves += value_bytes(x); continue; }
			if (x->op == SKOP_RESHAPE) continue;   /* (what is a view counts nothing toward the peak: see the rule) */
			size_t last = rootset.count(x) ? order.size() : i;
			for (const sk_expr *u : users[x]) last = std::max(last, pos[u]);
			double b = value_bytes(x);
			alive[i] += b;   /* (a difference per value, summed below: a training graph's values live across it) */
			if (last + 1 < alive.size()) alive[last + 1] -= b;
		}
		for (size_t q = 1; q < alive.size(); q++) alive[q] += alive[q - 1];
		for (double a : alive) alive_peak = std::max(alive_peak, a);
	};
	std::function<bool(std::vector<size_t>, int)> try_group = [&](std::vector<size_t> mem, int depth) -> bool {   /* (whether a kernel formed of the group or of a part of it) */
		std::set<const sk_expr *> reg0;
		for (size_t m : mem) reg0.insert(order[m]);
		/* (compiler 4) a reshape of a member that no member reads is left out: the kernel's result is the member, and the reshape a view of
		 * it after the kernel. As a result it was a copy in another layout of rows, and the group was refused for it: a Linear's weight
		 * gradient reads its input reshaped to rows x features, the input the GELU of [batch, tokens, features] (the chess step's 12 MLPs,
		 * the GELU alone each, tests/ggml/fusion_reshape_result.phpt) */
		for (bool more = true; more;) {
			more = false;
			for (size_t k = 0; k < mem.size(); k++) {
				const sk_expr *x = order[mem[k]];
				if (x->op != SKOP_RESHAPE || x->n != 1 || !reg0.count(x->in[0])) continue;
				bool read = false;
				for (const sk_expr *u : users[x]) if (reg0.count(u)) read = true;
				if (read) continue;
				reg0.erase(x); mem.erase(mem.begin() + (long)k); more = true; break;
			}
		}
		/* (compiler 4) a row result's operation that only members read is inside the kernel: what it reads is not read outside for it */
		for (size_t m : mem) if (const sk_expr *o = row_result_of(order[m])) {
			bool inside = !rootset.count(o);
			for (const sk_expr *u : users[o]) if (!reg0.count(u)) inside = false;
			if (inside) reg0.insert(o);
		}
		/* (compiler 4) where it stays (its weight's gradient read outside), a widening among the members that only it reads outside is not a
		 * result: the operation kept reads the narrow value as it is (the backend widens it for itself), as torch's weight gradient reads
		 * the BFloat16 values. As a result the kernel wrote both Float32 widenings for it, 16 MB of a [2048, 1024] norm: the chess step's
		 * layer norms fused so, 150.5 -> 155 ms */
		std::set<const sk_expr *> narrow_for;   /* (those widenings) */
		for (size_t m : mem) {
			const sk_expr *x = order[m];
			if (x->op != SKOP_CAST || x->n != 1 || x->t.dtype != SK_FLOAT32 || reg0.count(x->in[0]) || rootset.count(x)) continue;
			if (x->in[0]->t.dtype != SK_BFLOAT16 && x->in[0]->t.dtype != SK_FLOAT16) continue;
			bool only = false, other = false;
			for (const sk_expr *u : users[x]) {
				if (reg0.count(u)) continue;
				bool kept = false;
				for (size_t q : mem) if (row_result_of(order[q]) == u) kept = true;
				(kept ? only : other) = true;
			}
			if (only && !other) narrow_for.insert(x);
		}
		int cost = 0;
		for (size_t m : mem) if (costs_kernel(order[m])) cost++;
		/* (compiler 4) floor_divide, remainder and fmod of floats: one operation here, several of a backend's (ggml lowers each as about 20). A
		 * group of one is formed, and measured against the backend's operations as any group (a backend with its own keeps it) */
		for (size_t m : mem) if (order[m]->op == SKOP_FLOOR_DIVIDE || order[m]->op == SKOP_REMAINDER || order[m]->op == SKOP_FMOD) cost++;
		if (cost < 2) return false;
		std::vector<const sk_expr *> outs0;
		for (size_t m : mem) {
			const sk_expr *x = order[m];
			bool out = rootset.count(x) > 0;
			for (const sk_expr *u : users[x]) if (!reg0.count(u)) out = true;
			if (out && !narrow_for.count(x)) outs0.push_back(x);
		}
		std::sort(outs0.begin(), outs0.end(), [](const sk_expr *a, const sk_expr *b) { return a->serial < b->serial; });
		/* (compiler round 6) a kernel's results are values of their own, each alive from the kernel's place to its own last reader (the backend
		 * that runs the kernel holds them so: skein_plugin.h). The group is formed if its memory over time (bytes x positions in the order the
		 * nodes were made) is no more than the same nodes' unfused: each result from the kernel's place, not its member's, to its last reader,
		 * against each member from its own place to its last reader, the internal values the kernel no longer makes included; and the operands
		 * the kernel holds longer than the members did (below). Else split, as one that does not form. (The aim is the peak of the liveness
		 * walk; this is its local measure. Until round 6 the results were one node alive until the last reader of any: a residual sum and its
		 * norm in one kernel held the normed value for a whole layer, and every such group of a decode step or a prompt's run was refused) */
		std::string w0;
		std::vector<size_t> late;   /* (the members that are results nothing reads, held to the end in the kernel: the group is tried without them) */
		/* (position, the bytes the group formed adds there, or takes): between the group's first member and the kernel's place; after it
		 * nothing changes but for a result that was a view unfused (copies: from, to, bytes) */
		std::vector<std::pair<size_t, double>> delta;
		std::vector<std::tuple<size_t, size_t, double>> copies;
		{
			auto &bytes = value_bytes;
			size_t place = 0;   /* (the kernel runs after its last member) */
			std::unordered_map<const sk_expr *, size_t> lastuse;
			for (size_t m : mem) place = std::max(place, m);
			for (size_t m : mem) {
				const sk_expr *x = order[m];
				size_t last = rootset.count(x) ? order.size() : 0, inner = 0;
				for (const sk_expr *u : users[x]) { if (reg0.count(u)) inner = std::max(inner, pos[u]); else last = std::max(last, pos[u]); }
				lastuse[x] = last ? last : inner;
			}
			double fused = 0, unfused = 0;
			bool held_to_end = false;   /* (a result nothing reads, made at the kernel's place: below) */
			/* (where the kernel runs: after its last member, but before the first reader outside it of any member; a member made after that
			 * reader is made earlier in the kernel: the Float16 copy of a norm, made last, in the kernel the norm's product reads) */
			size_t runs_at = place;
			for (size_t m : mem) for (const sk_expr *u : users[order[m]]) if (!reg0.count(u) && pos[u] > 0) runs_at = std::min(runs_at, pos[u] - 1);
			for (size_t m : mem) {
				const sk_expr *x = order[m];
				bool out = false;
				for (const sk_expr *o : outs0) if (o == x) out = true;
				double b = bytes(x);
				/* (compiler round 6) a reshape of a value from outside the group is counted as a view unfused (no bytes); as a kernel's
				 * result it is a copy. (A gradient's group with the product's cast among its results copied it, 8 MB a layer of
				 * tests/ggml/fusion_checkpoint_memory.phpt.) (compiler 4) A cast is a value of its own: it was counted as a view while ggml
				 * held a BFloat16 product in Float32 (its widening the product itself). The plugin holds BFloat16 as it is now, and its
				 * widening is a copy: counted as none, the unfused plan's peak was 2.5 times below ggml's (16.8 MB against 41.9 of a norm
				 * and residual add of BFloat16 rows), and Qwen3's backward norms with their widenings were refused as holding more
				 * (tests/ggml/fusion_peak_casts.phpt) */
				bool view = false;
				for (const sk_expr *y = x; y->op == SKOP_RESHAPE && y->n == 1; y = y->in[0]) if (!reg0.count(y->in[0])) { view = true; break; }
				/* (compiler round 4) a result of the graph that nothing reads: unfused, the plan may make it last (its order is chosen by the memory
				 * it holds: order_for_memory()); in a kernel it is made at the kernel's place and held from there to the end, through every peak
				 * after it, those of what the backend holds too (the weights' copies it makes for its products, which this measure does not see):
				 * the group is not formed so. A norm's Float16 copy in the kernel of the residual sum and the norm was held through the six products
				 * after it, 32 KiB above the unfused plan's peak (tests/ggml/fusion_results_own_memory.phpt) */
				if (rootset.count(x) && users[x].empty()) {
					if (runs_at + 1 < order.size()) { held_to_end = true; late.push_back(m); }
					continue;
				}
				if (out) { fused += b * (double)(lastuse[x] > place ? lastuse[x] - place : 0); if (!view) unfused += b * (double)(lastuse[x] - m); }
				else if (!view) unfused += b * (double)(lastuse[x] - m);
				/* (the positions: unfused alive from m to its last reader; fused a result from the kernel's place, the rest never) */
				const bool counted = x->op != SKOP_RESHAPE;   /* (as alive_made counts them) */
				if (counted) for (size_t q = m; q <= std::max(m, lastuse[x]) && (out ? q < place : q <= place); q++) delta.push_back({ q, -b });
				if (out && !counted) copies.push_back(std::make_tuple(place, std::max(place, lastuse[x]), b));
			}
			/* the operands outside the group: read at the members' places unfused, all at the kernel's place fused (a sum of the gradients of
			 * eight layers keeps all eight until the last is made); only where no other reader of the operand is as late */
			std::unordered_map<const sk_expr *, size_t> opl;
			for (size_t m : mem) for (uint32_t j = 0; j < group_operands(order[m]).second; j++) {
				const sk_expr *o = group_operands(order[m]).first[j];
				if (reg0.count(o)) continue;
				if (leaf_op(o)) continue;   /* (compiler round 3) an input, a weight or a constant is held whenever it is read: the plan frees none of them (a chain that reads the graph's inputs first and ends ten operations later was refused for holding them) */
				size_t &l = opl[o];
				l = std::max(l, m);
			}
			for (auto &kv : opl) {
				const sk_expr *o = kv.first;
				bool later = rootset.count(o) > 0;
				for (const sk_expr *u : users[o]) if (!reg0.count(u) && pos[u] >= place) later = true;
				if (!later && place > kv.second) fused += bytes(o) * (double)(place - kv.second);
				if (!later) {   /* (held from its last reader to the kernel's place; a view holds what it is a view of: counted as that) */
					size_t lo = pos.count(o) ? pos[o] : 0;
					for (const sk_expr *u : users[o]) if (pos[u] < place) lo = std::max(lo, pos[u]);
					for (size_t q = lo + 1; q <= place; q++) delta.push_back({ q, bytes(o) });
				}
			}
			static const bool rule_off = getenv("SKEIN_FUSE_MEMORY_RULE") && !atoi(getenv("SKEIN_FUSE_MEMORY_RULE"));   /* (a measuring switch: SKEIN_FUSE_MEMORY_RULE=0 forms the groups the rule declines) */
			/* (compiler round 6) more memory over time, but nowhere above what the plan holds at its peak: formed. The measure above is
			 * local; what it protects is the plan's peak. A residual add and the norm that reads it hold the add's two operands one
			 * position longer (4 values of a row's width alive where the unfused nodes have 3) in a plan whose peak is the MLP's
			 * products, three times as wide: every such group of a decode step of one row was refused, 165 launches of 760 a token */
			bool over = fused > unfused;
			if (over && !rule_off && copies.empty()) {
				alive_made();
				std::map<size_t, double> at;
				for (auto &d : delta) at[d.first] += d.second;
				over = false;
				/* (compiler 4) within the margin of what the plan holds at its peak, weights and inputs counted. Every position of a backward
				 * pass was at its peak once the tied head's gradient (Qwen3-0.6B: [151936, 1024] Float32, 622 MB) was held from the head's
				 * product to the embedding's scatter: the 56 groups of the GLU's gradient, 48 to 60 MB each of a 7.3 GB peak, were refused,
				 * 6 ms a step (tests/ggml/fusion_peak_margin.phpt) */
				const double limit = (alive_peak + leaves) * (1 + (fuse_strict ? 0.0 : FUSE_MEMORY_MARGIN)) - leaves;
				for (auto &kv : at) if (kv.second > 0 && kv.first < alive.size() && alive[kv.first] + kv.second > limit) over = true;
			}
			if (over && !rule_off) w0 = "it would hold more than the unfused nodes where the plan is at its peak: operands held until the kernel";
			if (held_to_end && !rule_off) w0 = "a result nothing reads would be made at the kernel's place and held to the end (unfused it is made last)";
		}
		/* at a run's sizes: the group made again over stand-ins of its operands whose sizes the graph knows only when it runs, every node of
		 * the sizes the run gives it (the kernel is made for them; its operands are the graph's nodes: real) */
		std::map<const sk_expr *, sk_expr *> clone, real;
		std::vector<sk_expr *> made;
		if (sizes) {
			std::vector<const sk_expr *> ms;
			for (size_t m : mem) ms.push_back(order[m]);
			for (size_t m : mem) if (const sk_expr *o = row_result_of(order[m])) if (std::find(ms.begin(), ms.end(), o) == ms.end()) ms.push_back(o);   /* (a row result's operation: computed inside) */
			std::sort(ms.begin(), ms.end(), [](const sk_expr *a, const sk_expr *b) { return a->serial < b->serial; });
			for (const sk_expr *x : ms) {
				std::vector<sk_expr *> ops;
				for (uint32_t k = 0; k < x->n; k++) {
					const sk_expr *u = x->in[k];
					auto c = clone.find(u);
					if (c != clone.end()) { ops.push_back(retain(c->second)); continue; }
					if (!symbolic(u->t)) { ops.push_back(retain(const_cast<sk_expr *>(u))); continue; }   /* (an operand of known sizes: itself) */
					sk_expr *in = expr_new(ctx, SKOP_INPUT, sized(u), nullptr, 0, nullptr, 0, 0);   /* (else a stand-in of the run's) */
					in->name = strdup("#fused");
					clone[u] = in; real[in] = const_cast<sk_expr *>(u); made.push_back(in);
					ops.push_back(retain(in));
				}
				sk_expr *y = expr_new(ctx, x->op, sized(x), ops.data(), (uint32_t)ops.size(), x->iv.data(), (uint32_t)x->iv.size(), x->fv);
				y->ext = x->ext;
				y->made = x->made;   /* (its place among the steps: the node's it stands for; a kernel decomposed again puts its operations back there: dec_run) */
				clone[x] = y; made.push_back(y);
			}
		}
		std::set<const sk_expr *> reg;
		for (const sk_expr *x : reg0) reg.insert(sizes ? clone[x] : x);
		for (const sk_expr *x : reg0) if (const sk_expr *o = row_result_of(x)) reg.insert(sizes ? clone[o] : o);   /* (inside the kernel: read by its result there) */
		std::vector<sk_expr *> outs;
		for (const sk_expr *x : outs0) outs.push_back(retain(sizes ? clone[x] : const_cast<sk_expr *>(x)));
		/* the rows: each output's dimension known only when it runs, else its outermost dimension above 1 */
		std::vector<int> oax;
		int64_t N = 0;
		std::string w = w0;
		for (sk_expr *o : outs) {
			/* (the innermost axis is a row's own: a [1, 1, H] value is one row of H, not H rows of one) */
			int a = -1;
			for (int q = 0; q < o->t.ndim; q++) if (o->t.dims[q] < 0) { a = q; break; }
			if (a < 0) for (int q = 0; q + 1 < o->t.ndim; q++) if (o->t.dims[q] != 1) { a = q; break; }
			int64_t n = a < 0 ? 1 : o->t.dims[a];
			if (a < 0) a = 0;
			if (o->t.ndim < 1) { w = "an output of no dimensions"; break; }
			if (N == 0) N = n;
			else if (N != n) { w = "outputs of different rows"; break; }
			oax.push_back(a);
		}
		std::vector<sk_expr *> res(outs);
		for (sk_expr *o : res) retain(o);
		bool ok = false;
		if (w.empty()) {
			Gen g;
			g.ctx = ctx; g.start = expr_serial_now(); g.N = N; g.regset = &reg; g.oax = oax; g.split = true;
			if (!g.form(res)) w = g.why;
			else if (N == 1 && g.max_row_work > ((int64_t)1 << 14)) w = "one row of " + std::to_string(g.max_row_work) + " elements (one group of threads: the backend's kernels spread such a row over the device)";
			else {
				char lb[300];   /* (not the number of rows: one source for every number) */
				snprintf(lb, sizeof lb, "%d threads a row, fused from %zu operations (%d kernels): %d reductions, %zu operands", g.T, reg.size(), cost, g.nreductions, g.leaves.size());
				ok = node_of(ctx, g, res, lb, w, sizes ? &real : nullptr);
			}
		}
		for (sk_expr *m : made) release(m);   /* (what the kernel's decomposition needs, it holds) */
		if (ok) {
			if (!alive.empty()) {   /* (the peak stays the unfused plan's) */
				for (auto &d : delta) if (d.first < alive.size()) alive[d.first] += d.second;
				for (auto &c : copies) for (size_t q = std::get<0>(c); q <= std::get<1>(c) && q < alive.size(); q++) alive[q] += std::get<2>(c);
			}
			for (size_t j = 0; j < outs.size(); j++) replace[outs0[j]] = res[j];   /* (res: the kernel's results, references taken over) */
			if (!narrow_for.empty()) {   /* (the operation kept, its widenings among the members: made again of the narrow values; its results read there) */
				for (size_t m : mem) if (const sk_expr *o = row_result_of(order[m])) {
					if (reg0.count(o)) continue;
					std::vector<sk_expr *> ops;
					for (uint32_t k = 0; k < o->n; k++) ops.push_back(retain(narrow_for.count(o->in[k]) ? o->in[k]->in[0] : o->in[k]));
					sk_expr *o2 = expr_new(ctx, o->op, o->t, ops.data(), (uint32_t)ops.size(), o->iv.data(), (uint32_t)o->iv.size(), o->fv);
					o2->ext = o->ext;
					o2->made = o->made;
					for (const sk_expr *u : users[o]) {
						if (reg0.count(u) || u->op != SKOP_RESULT || replace.count(u)) continue;
						sk_expr *in1[1] = { retain(o2) };
						sk_expr *r = expr_new(ctx, SKOP_RESULT, u->t, in1, 1, u->iv.data(), (uint32_t)u->iv.size(), u->fv);
						r->made = u->made;
						replace[u] = r;   /* (held by the map, as a kernel's results) */
					}
					release(o2);
				}
			}
			if (formed && !res.empty() && res[0]->op == SKOP_RESULT && res[0]->n == 1 && res[0]->in[0]->ext) {   /* (the members: not a row result's operation inside) */
				std::vector<const sk_expr *> &f = (*formed)[res[0]->in[0]->ext.get()];
				f.clear();
				for (const sk_expr *x : reg0) if (std::find_if(mem.begin(), mem.end(), [&](size_t m) { return order[m] == x; }) != mem.end()) f.push_back(x);
			}
			{   /* (the members' operations named, as a refusal's are: which operations a kernel took) */
				std::string ops;
				for (const sk_expr *x : reg) if (ops.size() < 200) ops += std::string(ops.empty() ? "" : " ") + op_names[x->op];
				notes.push_back(w + " (" + ops + ")");
			}
		} else {
			/* (compiler 4) outputs of different rows where some are views (a reshape or permute of a member, as a product's transposed operand
			 * reads it): the group without those views, which cost no kernel of their own, and without the members only they read. Halved
			 * instead, the cut fell between a residual add and the layer norm that reads it: the add a kernel of its own, its result read back
			 * by the norm (the chess step's 24 a step) */
			if (w == "outputs of different rows" && depth < 8) {
				std::map<int64_t, int> count;
				std::vector<int64_t> rows_of(outs0.size());
				for (size_t j = 0; j < outs0.size(); j++) {
					const Type &t = outs[j]->t;
					int a = -1;
					for (int q = 0; q < t.ndim; q++) if (t.dims[q] < 0) { a = q; break; }
					if (a < 0) for (int q = 0; q + 1 < t.ndim; q++) if (t.dims[q] != 1) { a = q; break; }
					rows_of[j] = a < 0 ? 1 : t.dims[a];
					count[rows_of[j]] += costs_kernel(outs0[j]) ? 2 : 1;   /* (the rows of the outputs that are kernels' count more) */
				}
				int64_t main_rows = 0; int best = -1;
				for (auto &kv : count) if (kv.second > best) { best = kv.second; main_rows = kv.first; }
				std::set<const sk_expr *> drop;
				bool views_only = true;
				for (size_t j = 0; j < outs0.size(); j++) if (rows_of[j] != main_rows) { if (costs_kernel(outs0[j])) views_only = false; drop.insert(outs0[j]); }
				for (bool more = true; more && views_only;) {   /* (and the members only the dropped read) */
					more = false;
					for (size_t m : mem) {
						const sk_expr *x = order[m];
						if (drop.count(x) || rootset.count(x) || users[x].empty()) continue;
						bool only = true;
						for (const sk_expr *u : users[x]) if (!drop.count(u)) only = false;
						if (only && !costs_kernel(x)) { drop.insert(x); more = true; }
					}
				}
				std::vector<size_t> rest;
				for (size_t m : mem) if (!drop.count(order[m])) rest.push_back(m);
				if (views_only && !drop.empty() && rest.size() >= 2 && rest.size() < mem.size()) {
					/* (not formed either, the fallbacks below: without its late results, halves. The retry's group declined where it would hold
					 * more at the plan's peak was the end of the group: the chess-like layers' cast and add a kernel no more, their Float32 sums
					 * held to the backward, saved_activations_bf16.phpt) */
					for (sk_expr *o : outs) release(o);
					if (try_group(rest, depth + 1)) { for (sk_expr *r : res) release(r); return true; }   /* (res too: with a run's sizes they are clones; LSan) */
					for (sk_expr *o : outs) retain(o);
				}
			}
			for (sk_expr *r : res) release(r);
			if (!late.empty() && late.size() < mem.size() && depth < 8) {   /* (the group without the results nothing reads, made later) */
				std::vector<size_t> rest;
				for (size_t m : mem) if (std::find(late.begin(), late.end(), m) == late.end()) rest.push_back(m);
				for (sk_expr *o : outs) release(o);
				return try_group(rest, depth + 1);
			}
			if (mem.size() >= 4 && depth < 8) {
				std::sort(mem.begin(), mem.end());   /* (positions in `order`: the order the nodes were made) */
				size_t h = mem.size() / 2;
				for (sk_expr *o : outs) release(o);
				const bool a = try_group(std::vector<size_t>(mem.begin(), mem.begin() + h), depth + 1);
				const bool b = try_group(std::vector<size_t>(mem.begin() + h, mem.end()), depth + 1);
				return a || b;
			}
			std::string ops;
			for (const sk_expr *x : reg) if (ops.size() < 200) ops += std::string(ops.empty() ? "" : " ") + op_names[x->op];
			notes.push_back("not a kernel (" + ops + "): " + w);
		}
		for (sk_expr *o : outs) release(o);
		return ok;
	};
	if (peak) alive_made();   /* (made before the groups: each formed one's change is added to it) */
	for (size_t gi = 0; gi < members.size(); gi++) if (!members[gi].empty() && find((int)gi) == (int)gi) try_group(members[gi], replay ? 8 : 0);   /* (a replayed group is not split) */
	if (peak) {   /* (alive_peak: the unfused plan's; the formed groups' changes are in alive) */
		alive_made();
		peak[0] = alive_peak; peak[1] = 0;
		for (double a : alive) peak[1] = std::max(peak[1], a);
	}
}

} // namespace kgen

/* ---- Slang: the kernel's source compiled for a target ---- */
namespace {

int dt_of_short(const std::string &s)
{
	static const std::pair<const char *, int> m[] = { { "f32", SK_FLOAT32 }, { "f16", SK_FLOAT16 }, { "bf16", SK_BFLOAT16 }, { "i32", SK_INT32 }, { "i64", SK_INT64 }, { "bool", SK_BOOL } };
	for (auto &p : m) if (s == p.first) return p.second;
	return -1;
}
/* the storage type of a held dtype, and the expressions that read (and write) a value of logical dtype `dt` held as `h` */
const char *stor(int h)
{
	switch (h) {
	case SK_FLOAT32: return "float"; case SK_FLOAT16: return "half"; case SK_BFLOAT16: return "uint16_t"; case SK_INT32: return "int"; case SK_INT64: return "int64_t";
	case SK_BOOL: return "uint8_t"; case SK_FLOAT64: return "double";
	}
	return nullptr;
}
bool load_expr(int dt, int h, const std::string &p, std::string &out)
{
	std::string r = h == SK_FLOAT32 ? p : h == SK_FLOAT16 ? "float(" + p + ")" : h == SK_BFLOAT16 ? "asfloat(uint(" + p + ") << 16)" : h == SK_INT32 || h == SK_INT64 || h == SK_BOOL ? p : "";
	if (r.empty()) return false;
	bool hf = h == SK_FLOAT32 || h == SK_FLOAT16 || h == SK_BFLOAT16;
	switch (dt) {
	case SK_FLOAT32: out = hf ? r : "float(" + r + ")"; break;
	case SK_FLOAT16: out = hf ? (h == SK_FLOAT32 ? "float(half(" + r + "))" : r) : "float(half(float(" + r + ")))"; break;
	case SK_BFLOAT16: out = hf ? (h == SK_FLOAT32 ? "sk_rb(" + r + ")" : r) : "sk_rb(float(" + r + "))"; break;
	case SK_INT32: out = "int(" + r + ")"; break;
	case SK_INT64: out = "int64_t(" + r + ")"; break;
	case SK_BOOL: out = "(" + r + (hf ? " != 0.0f)" : " != 0)"); break;
	default: return false;
	}
	return true;
}
bool store_expr(int dt, int h, const std::string &p, std::string &out)
{
	std::string v;
	if (dt == SK_BOOL) v = h == SK_FLOAT32 ? "((v) ? 1.0f : 0.0f)" : h == SK_FLOAT16 ? "half((v) ? 1.0f : 0.0f)" : std::string(stor(h) ? stor(h) : "int") + "((v) ? 1 : 0)";
	else if (h == SK_FLOAT32) v = "float(v)";
	else if (h == SK_FLOAT16) v = "half(float(v))";
	else if (h == SK_BFLOAT16) v = "uint16_t(asuint(sk_rb(float(v))) >> 16)";
	else if (h == SK_INT32) v = "int(v)";
	else if (h == SK_INT64) v = "int64_t(v)";
	else return false;
	out = p + " = " + v;
	return true;
}

#ifdef SKEIN_HAVE_SLANG
/* a SPIR-V module (words) with the execution mode SignedZeroInfNanPreserve (width 32) for its entry point, and the capability and extension it needs:
 * Vulkan does not otherwise promise that infinity and NaN, or a signed zero, survive an operation (the isfinite test, x - x). The module's header
 * is 5 words; the capabilities, extensions and the rest follow in the order the specification gives: the capability goes before the first
 * instruction that is not OpCapability, the extension after the last OpExtension (OpExtInstImport and the rest come after those), the execution
 * mode after the OpEntryPoint (and its OpExecutionMode instructions). Done once a kernel; false: not a module this can patch */
bool spv_preserve_infnan(std::string &bin)
{
	if (bin.size() < 24 || bin.size() % 4) return false;
	std::vector<uint32_t> w(bin.size() / 4);
	memcpy(w.data(), bin.data(), bin.size());
	if (w[0] != 0x07230203u) return false;
	std::vector<uint32_t> o(w.begin(), w.begin() + 5);
	size_t i = 5;
	uint32_t entry = 0;
	bool cap = false, ext = false, mode = false, has_ext = false;
	auto word_count = [&](size_t at) { return (size_t)(w[at] >> 16); };
	auto op = [&](size_t at) { return w[at] & 0xffff; };
	const uint32_t OpCapability = 17, OpExtension = 10, OpEntryPoint = 15, OpExecutionMode = 16;
	for (; i < w.size();) {
		size_t n = word_count(i);
		if (!n || i + n > w.size()) return false;
		uint32_t c = op(i);
		if (c == OpCapability && w[i + 1] == 4466) return true;   /* (already there) */
		if (c == OpExtension) {
			const char *nm = (const char *)&w[i + 1];
			if (!strcmp(nm, "SPV_KHR_float_controls")) has_ext = true;
		}
		/* where each goes: before the first instruction after the capabilities; after the last extension; after the entry point and the modes */
		if (!cap && c != OpCapability) {
			o.push_back((2u << 16) | OpCapability); o.push_back(4466);   /* SignedZeroInfNanPreserve */
			cap = true;
		}
		if (!ext && c != OpCapability && c != OpExtension) {
			if (!has_ext) {
				const char nm[] = "SPV_KHR_float_controls";   /* 22 characters and a NUL: 6 words */
				uint32_t ws[6] = {};
				memcpy(ws, nm, sizeof nm);
				o.push_back((7u << 16) | OpExtension);
				for (uint32_t x : ws) o.push_back(x);
			}
			ext = true;
		}
		if (c == OpEntryPoint) entry = w[i + 2];
		if (!mode && ext && c != OpEntryPoint && c != OpExecutionMode && entry) {
			o.push_back((4u << 16) | OpExecutionMode); o.push_back(entry); o.push_back(4461); o.push_back(32);   /* SignedZeroInfNanPreserve, 32 bits */
			mode = true;
		}
		o.insert(o.end(), w.begin() + i, w.begin() + i + n);
		i += n;
	}
	if (!cap || !ext || !mode) return false;
	bin.assign((const char *)o.data(), o.size() * 4);
	return true;
}
struct Slang {
	std::mutex mu;
	bool tried = false;
	std::string err;
	void *dl = nullptr;
	slang::IGlobalSession *gs = nullptr;
	std::string version;
};
Slang &slang_lib() { static Slang *s = new Slang(); return *s; }   /* (never unloaded: Slang's global session lives as long as the process) */
/* the directory libskein's own library file is in (resolved), where the bundled Slang is: <it>/slang/libslang-compiler.so (CMake's install and the
 * build tree, tools/pie/native.sh's <extension_dir>/skein/ all have this layout) */
std::string self_dir()
{
	Dl_info di;
	if (!dladdr((void *)&self_dir, &di) || !di.dli_fname) return "";
	char buf[4096];
	std::string p = realpath(di.dli_fname, buf) ? buf : di.dli_fname;
	size_t k = p.rfind('/');
	return k == std::string::npos ? "." : p.substr(0, k);
}
/* the global session, made once. The library: SKEIN_SLANG_LIB if set (an override: when it does not load, that is the answer, not a fallback to
 * the bundled one), else the copy bundled beside libskein, else the loader's path */
bool slang_open(Slang &s)
{
	if (s.tried) return s.gs != nullptr;
	s.tried = true;
	std::vector<std::string> cands;
	const char *e = getenv("SKEIN_SLANG_LIB");
	if (e && *e) cands.push_back(e);
	else {
		std::string d = self_dir();
		if (!d.empty()) cands.push_back(d + "/slang/libslang-compiler.so");
		cands.push_back("libslang-compiler.so");
		cands.push_back("libslang.so");
	}
	std::string tried;
	for (const std::string &c : cands) {
		s.dl = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (s.dl) break;
		const char *de = dlerror();
		tried += (tried.empty() ? "" : "; ") + (de ? std::string(de) : c);
	}
	if (!s.dl) {
		s.err = std::string(e && *e ? "the library SKEIN_SLANG_LIB names does not load (" : "Slang's library does not load (bundled beside libskein, else the loader's path: ") + tried + ")";
		return false;
	}
	auto create = (SlangResult(*)(SlangInt, slang::IGlobalSession **))dlsym(s.dl, "slang_createGlobalSession");
	if (!create || create(SLANG_API_VERSION, &s.gs) < 0 || !s.gs) { s.err = "Slang's global session could not be made"; s.gs = nullptr; return false; }
	s.version = s.gs->getBuildTagString() ? s.gs->getBuildTagString() : "?";
	return true;
}

bool mkdirs(const std::string &d)
{
	for (size_t i = 1; i <= d.size(); i++) if (i == d.size() || d[i] == '/') { std::string p = d.substr(0, i); mkdir(p.c_str(), 0755); }
	struct stat st;
	return stat(d.c_str(), &st) == 0;
}
#endif

} // namespace

} // namespace sk

using namespace sk;

SK_API sk_status sk_kernel_available(const char *target)
{
#ifdef SKEIN_HAVE_SLANG
	if (!target || (strcmp(target, "cuda") && strcmp(target, "spirv"))) return fail(SK_E_UNSUPPORTED, "generated kernels: the target '%s' is not one libskein compiles for yet (cuda, spirv)", target ? target : "");
	Slang &s = slang_lib();
	std::lock_guard<std::mutex> lk(s.mu);
	if (!slang_open(s)) return fail(SK_E_UNSUPPORTED, "generated kernels: %s", s.err.c_str());
	return SK_OK;
#else
	(void)target;
	return fail(SK_E_UNSUPPORTED, "generated kernels: libskein was built without Slang (-DSKEIN_SLANG=OFF, or no CUDA kernels in the build: docs/install.md)");
#endif
}

SK_API void sk_kernel_code_free(sk_kernel_code *code)
{
	if (code && code->code) { free(code->code); code->code = nullptr; code->size = 0; }
}

std::atomic<uint64_t> sk::g_kernel_compiles{0};   /* (compiler 4, item 1+4) Slang compiles in this process (explain()) */
SK_API sk_status sk_kernel_compile(const char *source, const char *entry, const sk_kernel_target *target, sk_kernel_code *out)
{
	sk::g_kernel_compiles++;
	if (!source || !entry || !target || !out || !target->target) return fail(SK_E_INVALID_ARGUMENT, "sk_kernel_compile(): NULL argument");
	memset(out, 0, sizeof *out);
	/* the operands' and results' dtypes (the source's first line) and how the backend holds them: the parameters and their reads and writes */
	std::string src = source;
	if (src.rfind("// skein-kernel:", 0) != 0) return fail(SK_E_VALUE, "sk_kernel_compile(): not a generated kernel's source");
	std::istringstream hl(src.substr(16, src.find('\n') - 16));
	std::vector<int> ins, outs;
	bool after = false;
	for (std::string w; hl >> w;) { if (w == ";") { after = true; continue; } int d = dt_of_short(w); if (d < 0) return fail(SK_E_VALUE, "sk_kernel_compile(): dtype '%s'", w.c_str()); (after ? outs : ins).push_back(d); }
	if (target->nheld != ins.size() + outs.size() || !target->held) return fail(SK_E_VALUE, "sk_kernel_compile(): %zu held dtypes for %zu operands and %zu results", target->nheld, ins.size(), outs.size());
	std::string pre, params;
	for (size_t i = 0; i < ins.size() + outs.size(); i++) {
		bool in = i < ins.size();
		size_t k = in ? i : i - ins.size();
		int h = target->held[i], dt = in ? ins[k] : outs[k];
		const char *st = stor(h);
		std::string p = (in ? "p" : "q") + std::to_string(k), e;
		if (!st) return fail(SK_E_UNSUPPORTED, "generated kernels: a value held as %s", sk_dtype_name((sk_dtype)h));
		params += std::string(params.empty() ? "" : ", ") + "uniform " + st + "* " + p;
		if (in ? !load_expr(dt, h, p + "[(o)]", e) : !store_expr(dt, h, p + "[(o)]", e)) return fail(SK_E_UNSUPPORTED, "generated kernels: %s held as %s", sk_dtype_name((sk_dtype)dt), sk_dtype_name((sk_dtype)h));
		pre += in ? "#define LD_" + std::to_string(k) + "(o) (" + e + ")\n" : "#define ST_" + std::to_string(k) + "(o, v) " + e + "\n";
	}
	{   /* (round 5) the row strides the launch gives: Int32 parameters after the addresses on CUDA; elsewhere the operand's elements a row (the
		 * backend hands such a target contiguous operands) */
		size_t rl = src.find("\n// skein-row-strides:");
		if (rl != std::string::npos) {
			std::istringstream rs(src.substr(rl + 22, src.find('\n', rl + 1) - rl - 22));
			size_t k = 0;
			for (int64_t v; rs >> v; k++) {
				if (!v) continue;
				if (!strcmp(target->target, "cuda")) { params += ", uniform int rs" + std::to_string(k); pre += "#define SK_RS_" + std::to_string(k) + " rs" + std::to_string(k) + "\n"; }
				else pre += "#define SK_RS_" + std::to_string(k) + " " + std::to_string(v) + "\n";
			}
		}
	}
	/* (compiler 4) a kernel of several rows a group: the rows the launch gives, an Int32 parameter after the row strides on CUDA (elsewhere none: the
	 * backend launches it where the rows fill its groups) */
	if (src.find("\n// skein-rows-param") != std::string::npos && !strcmp(target->target, "cuda")) { params += ", uniform int sk_rows"; pre += "#define SK_ROWS sk_rows\n"; }
	pre += "#define SK_PARAMS " + params + "\n";
	/* the remainder of signed integers, as C's (the dividend's sign): the SPIR-V OpSRem Slang emits is not that on NVIDIA's Vulkan driver (a negative
	 * dividend gives the remainder of its unsigned value: -6 % 3 is 1), so there it is made of the quotient, which is truncated */
	pre += !strcmp(target->target, "spirv") ? "#define SK_SREM(a, b) ((a) - ((a) / (b)) * (b))\n" : "#define SK_SREM(a, b) ((a) % (b))\n";
	/* (compiler round 3) the target's matrix units, where a kernel's products can use them (Gen::product): CUDA's tensor cores from compute capability 8.0 */
	if (!strcmp(target->target, "cuda") && target->arch && !strncmp(target->arch, "sm_", 3) && atoi(target->arch + 3) >= 80) pre += "#define SK_MMA 1\n";
	/* Vulkan's cooperative matrices: where the backend says the device has them ("coopmat" among the features) */
	if (!strcmp(target->target, "spirv") && target->arch && strstr(target->arch, "coopmat")) pre += "#define SK_COOP 1\n";
	/* the line after the header: the label; the macros go after the helper functions' line (sk_rb is used by the reads) */
	size_t at = src.find("float sk_max");
	if (at == std::string::npos) return fail(SK_E_VALUE, "sk_kernel_compile(): the source's helpers are missing");
	src.insert(at, pre);
#ifdef SKEIN_HAVE_SLANG
	const bool spv = !strcmp(target->target, "spirv");
	if (!spv && strcmp(target->target, "cuda")) return fail(SK_E_UNSUPPORTED, "generated kernels: the target '%s' is not one libskein compiles for yet (cuda, spirv)", target->target);
	/* (vulkan round 1) SPIR-V: Slang has no erf for it; x - x is made opaque by |x| * 0 (the CUDA form is an inline asm); `arch` is the device's
	 * features the code must hold to, a comma separated list: "denorm" (denormals preserved), "infnan" (infinity and NaN, signed zero preserved:
	 * the execution mode SignedZeroInfNanPreserve, which is added to the module) */
	if (spv) {
		if (src.find("sk_erf(") != std::string::npos) return fail(SK_E_UNSUPPORTED, "generated kernels: erf has no SPIR-V implementation");
		size_t k = src.find("float sk_sub0(float x) { __target_switch { case cuda: __intrinsic_asm \"($0 - $0)\"; } }");
		if (k != std::string::npos) src.replace(k, strlen("float sk_sub0(float x) { __target_switch { case cuda: __intrinsic_asm \"($0 - $0)\"; } }"), "float sk_sub0(float x) { return abs(x) * 0.0f; }");
	}
	Slang &s = slang_lib();
	std::lock_guard<std::mutex> lk(s.mu);
	if (!slang_open(s)) return fail(SK_E_UNSUPPORTED, "generated kernels: %s", s.err.c_str());
	std::string arch = target->arch ? target->arch : "";
	std::string key = std::string(spv ? "spirv\n" : "cuda\n") + arch + "\n" + (target->device_key ? target->device_key : "") + "\n" + s.version + "\n" + entry + "\n" + src;
	char kh[40];
	snprintf(kh, sizeof kh, "%016" PRIx64, kgen::fnv(key));
	std::string dir = std::string(host_cache_dir()) + "/kernels", path = dir + "/" + kh + (spv ? ".spv" : ".ptx");
	if (!getenv("SKEIN_KERNEL_NOCACHE")) {
		std::ifstream f(path, std::ios::binary);
		if (f) {
			std::string c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
			if (!c.empty()) {
				out->code = malloc(c.size() + 1);
				memcpy(out->code, c.data(), c.size());
				((char *)out->code)[c.size()] = 0;
				out->size = c.size();
				out->cached = true;
				return SK_OK;
			}
		}
	}
	auto t0 = std::chrono::steady_clock::now();
	slang::TargetDesc td;
	td.format = spv ? SLANG_SPIRV : SLANG_PTX;
	slang::CompilerOptionEntry opt[2];
	std::string garch = !spv && arch.rfind("sm_", 0) == 0 ? "--gpu-architecture=compute_" + arch.substr(3) : "";
	bool denorm = false, infnan = false;
	if (spv) {   /* (an expression is evaluated as written: NoContraction, as nvrtc's --fmad=false) */
		td.profile = s.gs->findProfile("spirv_1_5");
		td.floatingPointMode = SLANG_FLOATING_POINT_MODE_PRECISE;
		denorm = arch.find("denorm") != std::string::npos;
		infnan = arch.find("infnan") != std::string::npos;
		opt[0].name = slang::CompilerOptionName::DenormalModeFp32;
		opt[0].value.kind = slang::CompilerOptionValueKind::Int;
		opt[0].value.intValue0 = denorm ? SLANG_FP_DENORM_MODE_PRESERVE : SLANG_FP_DENORM_MODE_ANY;
		td.compilerOptionEntries = opt;
		td.compilerOptionEntryCount = 1;
	} else {
	opt[0].name = slang::CompilerOptionName::DownstreamArgs;
	opt[0].value.kind = slang::CompilerOptionValueKind::String;
	opt[0].value.stringValue0 = "nvrtc";
	opt[0].value.stringValue1 = "--fmad=false";   /* (no contraction into fused multiply-adds: an expression is evaluated as written, LANGUAGE.md) */
	opt[1] = opt[0];
	opt[1].value.stringValue1 = garch.c_str();
	td.compilerOptionEntries = opt;
	td.compilerOptionEntryCount = garch.empty() ? 1 : 2;
	}
	slang::SessionDesc sd;
	sd.targets = &td;
	sd.targetCount = 1;
	slang::ISession *ses = nullptr;
	if (s.gs->createSession(sd, &ses) < 0 || !ses) return fail(SK_E_BACKEND, "generated kernels: Slang's session could not be made");
	slang::IBlob *diag = nullptr;
	std::string name = std::string("k") + kh;
	slang::IModule *mod = ses->loadModuleFromSourceString(name.c_str(), (name + ".slang").c_str(), src.c_str(), &diag);
	auto diag_text = [&]() { std::string d = diag ? std::string((const char *)diag->getBufferPointer(), diag->getBufferSize()) : std::string(); if (diag) { diag->release(); diag = nullptr; } return d; };
	if (!mod) { std::string d = diag_text(); ses->release(); return fail(SK_E_BACKEND, "generated kernels: Slang does not compile the kernel: %s", d.c_str()); }
	slang::IEntryPoint *ep = nullptr;
	if (mod->findEntryPointByName(entry, &ep) < 0 || !ep) { ses->release(); return fail(SK_E_BACKEND, "generated kernels: no entry point %s", entry); }
	slang::IComponentType *parts[2] = { mod, ep }, *comp = nullptr, *linked = nullptr;
	slang::IBlob *code = nullptr;
	sk_status st = SK_OK;
	std::string d;
	if (ses->createCompositeComponentType(parts, 2, &comp, &diag) < 0 || !comp || comp->link(&linked, &diag) < 0 || !linked || linked->getEntryPointCode(0, 0, &code, &diag) < 0 || !code) {
		d = diag_text();
		st = fail(SK_E_BACKEND, "generated kernels: Slang does not compile the kernel for %s: %s", spv ? "Vulkan" : "CUDA", d.c_str());
	} else {
		diag_text();
		std::string bin((const char *)code->getBufferPointer(), code->getBufferSize());
		if (spv && infnan && !spv_preserve_infnan(bin)) { d = "the SPIR-V module could not be given SignedZeroInfNanPreserve"; st = fail(SK_E_BACKEND, "generated kernels: %s", d.c_str()); goto done; }
		out->size = bin.size();
		out->code = malloc(out->size + 1);
		memcpy(out->code, bin.data(), out->size);
		((char *)out->code)[out->size] = 0;
		out->compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		if (mkdirs(dir)) {   /* (written whole, then renamed: a reader never sees half a file) */
			std::string tmp = path + ".tmp" + std::to_string(getpid());
			FILE *f = fopen(tmp.c_str(), "wb");
			if (f) {
				bool ok = fwrite(out->code, 1, out->size, f) == out->size;
				ok = fclose(f) == 0 && ok;
				if (!ok || rename(tmp.c_str(), path.c_str()) != 0) unlink(tmp.c_str());
			}
		}
	}
done:
	if (code) code->release();
	if (linked) linked->release();
	if (comp) comp->release();
	ep->release();
	ses->release();
	return st;
#else
	return fail(SK_E_UNSUPPORTED, "generated kernels: libskein was built without Slang (-DSKEIN_SLANG=OFF, or no CUDA kernels in the build: docs/install.md)");
#endif
}
