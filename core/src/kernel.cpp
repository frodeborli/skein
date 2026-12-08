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
 * The rest is computed where it is read, and the outputs are written by the group's threads, element by element.
 *
 * The node is an EXTERNAL node "skein.kernel" (skein_plugin.h) whose decomposition is the part as the lowering made it: a backend that does not
 * claim it (the reference backend, a device without a Slang target, a kernel that does not compile) runs that. Its operands are the values the
 * part reads from outside (the graph's values made before the loop, constants, tensors); the scalars of the program stay run-time values.
 *
 * What is not a kernel here (form_rows() says why, and the lowering keeps its graph): products (they keep their own kernels: cuBLAS, ggml's,
 * the plugin's), named operations other than those that decompose into what is below, Float64 and the narrow integers, dynamic sizes,
 * data-dependent slices, reductions inside a scan, a scan whose state per row is more than one number. */
#include "kernel.h"
#include "graph.h"
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <map>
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
	int64_t N = 0;
	std::string why;
	std::vector<sk_expr *> held;                     /* references this object holds */
	std::vector<sk_expr *> outs;                     /* the outputs, named operations decomposed (held) */
	std::set<const sk_expr *> region;                /* the nodes the kernel computes (not the scans' bodies) */
	std::map<const sk_expr *, int> ax;               /* per node of the part and of the bodies: its row axis (-1 none) */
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
	int64_t shared_bytes = 0;
	int nreductions = 0, nscans = 0;
	bool uses_erf = false;
	/* the code */
	std::string body, globals;
	int ind = 1, nv = 0;
	std::vector<std::map<std::string, std::string>> memo;
	std::vector<std::map<const sk_expr *, std::function<std::string(const Idx &)>>> binds;   /* a scan body's Inputs while its iteration is written */

	~Gen() { for (sk_expr *e : held) release(e); }
	bool no(const std::string &w) { if (why.empty()) why = w; return false; }

	bool in_part(const sk_expr *x) const { return x->serial > start && !leaf_op(x); }

	/* ---- the part: named operations decomposed, the nodes collected, checked ---- */
	bool expand_named(std::vector<sk_expr *> &roots, bool owned_inputs, const std::set<const sk_expr *> *stop)
	{
		for (int round = 0; round < 8; round++) {
			std::set<const sk_expr *> named, seen;
			std::vector<const sk_expr *> st(roots.begin(), roots.end());
			while (!st.empty()) {
				const sk_expr *x = st.back();
				st.pop_back();
				if (!seen.insert(x).second) continue;
				if (stop ? stop->count(x) || leaf_op(x) : !in_part(x)) continue;
				if (SKOP_IS_NAMED(x->op)) named.insert(x);
				if (x->op == SKOP_SCAN) continue;   /* (its body: expanded on its own) */
				for (uint32_t k = 0; k < x->n; k++) st.push_back(x->in[k]);
			}
			if (named.empty()) return true;
			std::vector<sk_expr *> res;
			if (!substitute(ctx, nullptr, 0, roots, res, nullptr, &named)) return no(std::string("its named operations do not decompose: ") + (last_error()->message ? last_error()->message : ""));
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
		for (int a = 0; a < x->t.ndim; a++) if (x->t.dims[a] < 0) return no(std::string(op_names[x->op]) + " of a dimension known only when it runs");
		if (numel(x->t) >= ((int64_t)1 << 31)) return no(std::string(op_names[x->op]) + " of 2^31 elements or more");
		if (numel(x->t) == 0) return no(std::string(op_names[x->op]) + " of no elements (nothing to compute)");   /* (s65: index arithmetic over a dimension of 0) */
		if (ctype(x->t.dtype) < 0 && !(x->op == SKOP_CONSTANT && x->t.dtype < 0))
			return no(std::string(op_names[x->op]) + " of " + dtname(x->t.dtype) + " (the generator knows Float32, Float16, BFloat16, Int32, Int64 and Bool)");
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
			break;
		case SKOP_MATMUL: return no("a product (products keep their own kernels)");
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
	bool set_ax(const sk_expr *x, int a, const std::function<bool(const sk_expr *)> &inside)
	{
		if (a < 0 || !inside(x)) return true;
		if (a >= x->t.ndim || x->t.dims[a] != N) return no(std::string("the rows of ") + op_names[x->op] + " are not on one axis");
		auto it = ax.find(x);
		if (it == ax.end() || it->second < 0) { ax[x] = a; return true; }
		if (it->second != a) return no(std::string("the rows of ") + op_names[x->op] + " are on two axes");
		return true;
	}
	/* the axis of operand x of y (rank ry) where y's axis r is, as an elementwise operand broadcast to y's shape */
	int bc_ax(const sk_expr *y, const sk_expr *x, int r)
	{
		int a = r - (y->t.ndim - x->t.ndim);
		return a >= 0 && x->t.dims[a] == y->t.dims[r] && y->t.dims[r] > 1 ? a : -1;
	}
	bool propagate(const std::vector<const sk_expr *> &order, const std::function<bool(const sk_expr *)> &inside)
	{
		for (size_t i = order.size(); i-- > 0;) {
			const sk_expr *y = order[i];
			auto it = ax.find(y);
			int r = it == ax.end() ? -1 : it->second;
			if (y->op == SKOP_SCAN) {
				ScanX &s = scans[y];
				int ia = s.ax;
				for (uint32_t k = 0; k < y->n; k++) {
					int a = -1;
					if (ia >= 0) {
						if (k < s.nc) a = ia;
						else if (k < s.nc + s.nx) a = ia + 1;
						else {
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
			case SKOP_PERMUTE_DIMS: if (!set_ax(y->in[0], (int)y->iv[r], inside)) return false; break;
			case SKOP_SLICE: case SKOP_FLIP: case SKOP_PAD:
				if (y->in[0]->t.dims[r] != y->t.dims[r]) return no(std::string(op_names[y->op]) + " along the rows");
				if (!set_ax(y->in[0], r, inside)) return false;
				break;
			case SKOP_RESHAPE: {
				const sk_expr *x = y->in[0];
				int64_t before = 1;
				for (int a = 0; a < r; a++) before *= y->t.dims[a];
				int64_t p = 1;
				int found = -1;
				for (int a = 0; a < x->t.ndim; a++) { if (p == before && x->t.dims[a] == N) { found = a; break; } p *= x->t.dims[a]; }
				if (found < 0) return no("a reshape that splits or joins the rows");
				if (!set_ax(x, found, inside)) return false;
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
				if (!set_ax(x, a, inside)) return false;
				break;
			}
			case SKOP_CONCAT:
				if ((int)y->iv[0] == r) return no("a concatenation along the rows");
				for (uint32_t k = 0; k < y->n; k++) if (!set_ax(y->in[k], r, inside)) return false;
				break;
			case SKOP_TAKE: {
				int a = (int)y->iv[0];
				const sk_expr *x = y->in[0], *ix = y->in[1];
				if (r < a) { if (!set_ax(x, r, inside)) return false; }
				else if (r < a + ix->t.ndim) { if (!set_ax(ix, r - a, inside)) return false; }
				else if (!set_ax(x, r - ix->t.ndim + 1, inside)) return false;
				break;
			}
			default:
				for (uint32_t k = 0; k < y->n; k++) if (!set_ax(y->in[k], bc_ax(y, y->in[k], r), inside)) return false;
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
		return v;
	}
	std::string mul(const std::string &a, int64_t m) { if (a == "0" || m == 0) return "0"; if (m == 1) return a; if (is_lit(a)) return std::to_string(std::stoll(a) * m); return a + " * " + std::to_string(m); }
	std::string add(const std::string &a, const std::string &b) { if (a == "0") return b; if (b == "0") return a; if (is_lit(a) && is_lit(b)) return std::to_string(std::stoll(a) + std::stoll(b)); return "(" + a + " + " + b + ")"; }
	std::string lin(const Idx &I, const Type &t, int skip = -1)
	{
		std::vector<int64_t> s((size_t)t.ndim);
		int64_t m = 1;
		for (int a = t.ndim - 1; a >= 0; a--) { s[(size_t)a] = m; if (a != skip) m *= t.dims[a]; }
		std::string r = "0";
		for (int a = 0; a < t.ndim; a++) if (a != skip && t.dims[a] > 1) r = add(r, mul(I[(size_t)a], s[(size_t)a]));
		return ix(r);
	}
	/* the index of linear position e (an int expression) over t's axes but skip (set to `at`) */
	Idx delin(const std::string &e, const Type &t, int skip = -1, const std::string &at = "row")
	{
		Idx I((size_t)t.ndim, "0");
		int64_t m = 1;
		const int first = first_axis(t, skip);   /* (the outermost: no modulo) */
		for (int a = t.ndim - 1; a >= 0; a--) {
			if (a == skip) { I[(size_t)a] = at; continue; }
			if (t.dims[a] == 1) continue;
			std::string q = m == 1 ? e : "(" + e + ") / " + std::to_string(m);
			I[(size_t)a] = ix(a == first ? q : "(" + q + ") % " + std::to_string(t.dims[a]));
			m *= t.dims[a];
		}
		return I;
	}
	static int first_axis(const Type &t, int skip) { for (int a = 0; a < t.ndim; a++) if (a != skip && t.dims[a] > 1) return a; return -1; }
	/* the index of operand x for y's index I, x broadcast to y's shape (right-aligned) */
	Idx bc(const Idx &I, const sk_expr *y, const sk_expr *x)
	{
		Idx J((size_t)std::max(x->t.ndim, 0), "0");
		int off = y->t.ndim - x->t.ndim;
		for (int a = 0; a < x->t.ndim; a++) if (x->t.dims[a] > 1 && a + off >= 0) J[(size_t)a] = I[(size_t)(a + off)];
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
			if (mat_count[x] == 1) return mat_name[x];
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
	std::string compute(const sk_expr *x, const Idx &I, int dt)
	{
		const int odt = x->t.dtype;
		if (leaf_op(x) || !in_part(x)) {
			if (x->op == SKOP_CONSTANT && !binds.empty() && !top_level_leaf(x)) {   /* a scan body's constants: fixed values of the body */
				int d = odt >= 0 ? odt : dt;
				if (ctype(d) == C_F) return flit(x->fv);
				if (ctype(d) == C_B) return x->iv[0] ? "true" : "false";
				return ilit(x->iv[0], d);
			}
			if (x->op == SKOP_INPUT && !top_level_leaf(x)) { no("an input of a scan's body it does not know"); return "0"; }
			int k = leaf(x, dt);
			return "LD_" + std::to_string(k) + "(" + lin(I, x->t) + ")";
		}
		auto O = [&](uint32_t k, int want) { return opnd(x, k, bc(I, x, x->in[k]), want); };
		switch (x->op) {
		case SKOP_CONTIGUOUS: case SKOP_BROADCAST_TO: return opnd(x, 0, bc(I, x, x->in[0]), odt);
		case SKOP_RESHAPE: {
			const sk_expr *a = x->in[0];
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
				slice_range(a->t.dims[q], x->iv[q * 4], x->iv[q * 4 + 1], step, (int)(x->iv[q * 4 + 3] & 3), &first);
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
			case SKOP_SUB: return rnd(odt, a + " - " + b);
			case SKOP_MUL: return rnd(odt, a + " * " + b);
			case SKOP_DIV: return rnd(odt, a + " / " + b);
			case SKOP_POW: return rnd(odt, "pow(" + a + ", " + b + ")");
			case SKOP_MAXIMUM: return ctype(odt) == C_B ? "(" + a + " || " + b + ")" : f ? "sk_max(" + a + ", " + b + ")" : "max(" + a + ", " + b + ")";
			case SKOP_FLOOR_DIVIDE: return f ? rnd(odt, "sk_fdiv(" + a + ", " + b + ")") : std::string("sk_idiv_") + ctname(odt) + "(" + a + ", " + b + ")";
			case SKOP_REMAINDER: return f ? rnd(odt, "sk_fmodp(" + a + ", " + b + ")") : std::string("sk_imod_") + ctname(odt) + "(" + a + ", " + b + ")";
			case SKOP_FMOD: return f ? rnd(odt, "fmod(" + a + ", " + b + ")") : "(" + b + " == 0 ? " + ctname(odt) + "(0) : " + a + " % " + b + ")";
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
		for (int q = 0; q < x->t.ndim; q++) if (red[(size_t)q]) { K *= x->t.dims[q]; kt.dims[kt.ndim++] = x->t.dims[q]; kax.push_back(q); }
		int64_t M = numel(m->t) / (a >= 0 ? N : 1);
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
		if (M == 1) {
			globals += "groupshared " + std::string(ct) + " sh_" + name + "[" + std::to_string(T) + "];\n";
			shared_bytes += (int64_t)T * (ctype(dt) == C_I64 ? 8 : 4);
			line(std::string(ct) + " " + name + ";");
			line("{");
			ind++; push();
			line(std::string(ct) + " acc = " + identity(m->op, dt) + ";");
			line("for (int e = lane; e < " + std::to_string(K) + "; e += " + std::to_string(T) + ") {");
			ind++; push();
			Idx MI((size_t)m->t.ndim, "0");
			if (a >= 0) MI[(size_t)a] = "row";
			std::string v = opnd(m, 0, xidx(MI, delin("e", kt, -1)), dt);
			line("acc = " + combine(m->op, dt, "acc", v) + ";");
			pop(); ind--;
			line("}");
			line("sh_" + name + "[lane] = acc;");
			line("GroupMemoryBarrierWithGroupSync();");
			line("for (int s = " + std::to_string(T / 2) + "; s > 0; s >>= 1) { if (lane < s) sh_" + name + "[lane] = " + combine(m->op, dt, "sh_" + name + "[lane]", "sh_" + name + "[lane + s]") + "; GroupMemoryBarrierWithGroupSync(); }");
			line(name + " = " + (sum16 ? rnd(dt, "sh_" + name + "[0]") : "sh_" + name + "[0]") + ";");
			pop(); ind--;
			line("}");
		} else {
			if (M * (ctype(dt) == C_I64 ? 8 : 4) > (1 << 20)) return no("a reduction of more than 1 MiB per row");
			globals += "groupshared " + std::string(ct) + " " + name + "[" + std::to_string(M) + "];\n";
			shared_bytes += M * (ctype(dt) == C_I64 ? 8 : 4);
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
	bool scan(const sk_expr *sn)
	{
		ScanX &s = scans[sn];
		const std::string id = "s" + std::to_string(s.id);
		const int64_t L = s.length;
		auto per_row = [&](const Type &t, int a) { return numel(t) / (a >= 0 && a < t.ndim ? t.dims[a] : 1); };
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
		for (sk_expr *o : outs) {
			if (!in_part(o)) return no("an output computed before the loop");
			if (o->t.ndim < 1 || o->t.dims[0] != N) return no("an output that is not one value per row");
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
		for (const sk_expr *x : order) for (uint32_t k = 0; k < x->n; k++) if (!inside(x->in[k])) top_leaves.insert(x->in[k]);
		/* the row axes */
		if (N > 1) {
			for (sk_expr *o : outs) if (!set_ax(o, 0, inside)) return false;
			if (!propagate(order, inside)) return false;
		}
		for (auto &kv : scans) if (N > 1 && kv.second.ax < 0) return no("a scan whose rows are not found");
		/* the threads of a group: about four elements of the widest loop each, a power of two from 32 to 256 (autotune: a later round) */
		int64_t W = 1;
		for (sk_expr *o : outs) W = std::max(W, numel(o->t) / N);
		for (const sk_expr *x : order) if (x->op == SKOP_SUM || x->op == SKOP_MAX || x->op == SKOP_PROD) W = std::max(W, numel(x->in[0]->t) / std::max<int64_t>(1, numel(x->t)));
		T = 32;
		while (T < 256 && (int64_t)T * 4 < W) T *= 2;
		/* the code: the reductions and scans in order, then the outputs */
		push();
		for (const sk_expr *x : order) {
			if ((x->op == SKOP_SUM || x->op == SKOP_MAX || x->op == SKOP_PROD) && !reduction(x)) return false;
			if (x->op == SKOP_SCAN && !scan(x)) return false;
		}
		for (size_t j = 0; j < outs.size(); j++) {
			const sk_expr *o = outs[j];
			int64_t C = numel(o->t) / N;
			line("for (int e = lane; e < " + std::to_string(C) + "; e += " + std::to_string(T) + ") {");
			ind++; push();
			Idx I = delin("e", o->t, 0, "row");
			line("ST_" + std::to_string(j) + "(row * " + std::to_string(C) + " + e, " + val(o, I, o->t.dtype) + ");");
			pop(); ind--;
			line("}");
		}
		pop();
		if (!why.empty()) return false;
		if (leaves.size() + outs.size() > 32) return no("more than 32 operands and results");
		return true;
	}

	std::string source(const std::string &label)
	{
		std::string s = "// skein-kernel:";
		for (const Leaf &l : leaves) s += std::string(" ") + dshort(l.dtype);
		s += " ;";
		for (sk_expr *o : outs) s += std::string(" ") + dshort(o->t.dtype);
		s += "\n// " + label + "\n";
		s += "float sk_rh(float x) { return float(half(x)); }\n";
		s += "float sk_rb(float x) { uint u = asuint(x); if ((u & 0x7fffffffu) > 0x7f800000u) return asfloat(u | 0x400000u); u += 0x7fffu + ((u >> 16) & 1u); return asfloat(u & 0xffff0000u); }\n";
		s += "float sk_max(float a, float b) { return isnan(a) || isnan(b) ? a + b : max(a, b); }\n";
		/* NumPy's divmod (the reference backend's), in float */
		s += "float sk_fmodp(float a, float b) { if (b == 0.0f) return fmod(a, b); float m = fmod(a, b); if (m != 0.0f) { if ((b < 0.0f) != (m < 0.0f)) m += b; } else m = asfloat(asuint(b) & 0x80000000u); return m; }\n";
		s += "float sk_fdiv(float a, float b) { if (b == 0.0f) return a / b; float m = fmod(a, b); float d = (a - m) / b; if (m != 0.0f) { if ((b < 0.0f) != (m < 0.0f)) d -= 1.0f; } float fl; if (d != 0.0f) { fl = floor(d); if (d - fl > 0.5f) fl += 1.0f; } else fl = asfloat(asuint(a / b) & 0x80000000u); return fl; }\n";
		for (const char *t : { "int", "int64_t" }) {
			std::string T(t);
			s += T + " sk_idiv_" + T + "(" + T + " a, " + T + " b) { if (b == " + T + "(0)) return " + T + "(0); " + T + " q = a / b; if ((a % b != " + T + "(0)) && ((a < " + T + "(0)) != (b < " + T + "(0)))) q -= " + T + "(1); return q; }\n";
			s += T + " sk_imod_" + T + "(" + T + " a, " + T + " b) { if (b == " + T + "(0)) return " + T + "(0); " + T + " r = a % b; if (r != " + T + "(0) && ((r < " + T + "(0)) != (b < " + T + "(0)))) r += b; return r; }\n";
		}
		if (uses_erf) s += "float sk_erf(float x) { __target_switch { case cuda: __intrinsic_asm \"erff($0)\"; } }\n";
		s += globals;
		s += "[shader(\"compute\")]\n[numthreads(" + std::to_string(T) + ", 1, 1)]\n";
		s += "void skein_kernel(uint3 sk_group : SV_GroupID, uint3 sk_thread : SV_GroupThreadID, SK_PARAMS)\n{\n";
		s += "\tint row = int(sk_group.x);\n\tint lane = int(sk_thread.x);\n";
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
	if (!substitute(ctx, nullptr, 0, d->outs, res, nullptr, nullptr, &repl)) return last_status();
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

bool form_rows(sk_context *ctx, uint64_t start, std::vector<sk_expr *> &outs, int64_t rows, const std::string &origin, std::string &note)
{
	Gen g;
	g.ctx = ctx; g.start = start; g.N = rows;
	if (rows < 1) { note = "no rows"; return false; }
	if (!g.form(outs)) { note = g.why; return false; }
	char lb[300];
	snprintf(lb, sizeof lb, "%" PRId64 " rows, %d threads a row, from %s: %d reductions, %d scans, %zu operands", rows, g.T, origin.c_str(), g.nreductions, g.nscans, g.leaves.size());
	std::string src = g.source(lb);
	std::string key = hex(fnv(src));
	/* the node: operands (weak scalars as constants of the dtype the kernel reads them in), results of the outputs' types */
	std::vector<sk_expr *> ops;
	Dec *dec = new Dec();
	for (const Gen::Leaf &l : g.leaves) {
		sk_expr *x = const_cast<sk_expr *>(l.node);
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
				if (!have.count(x) && x->op != SKOP_SCAN) {
					int dt = x->t.dtype >= 0 ? x->t.dtype : default_dtype(x->t.weak);
					if (ctype(dt) < 0 && x->t.dtype >= 0) { delete dec; for (sk_expr *o : ops) release(o); note = std::string("an operand of ") + dtname(x->t.dtype); return false; }
					sk_expr *y = x->t.dtype < 0 ? typed_constant(ctx, x, dt) : retain(const_cast<sk_expr *>(x));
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
	for (sk_expr *o : outs) dec->outs.push_back(retain(o));
	/* the source names every operand the decomposition has: those after the kernel's own leaves are declared but not read */
	if (ops.size() > g.leaves.size()) {
		std::string extra;
		for (size_t i = g.leaves.size(); i < ops.size(); i++) extra += std::string(" ") + dshort(ops[i]->t.dtype);
		size_t semi = src.find(" ;");
		src.insert(semi, extra);
		key = hex(fnv(src));
	}
	std::vector<int64_t> oel, odts;
	for (sk_expr *o : outs) { oel.push_back(numel(o->t)); odts.push_back(o->t.dtype); }
	std::vector<sk_attr> at(8);
	memset(at.data(), 0, sizeof(sk_attr) * at.size());
	at[0].name = "source"; at[0].kind = SK_ATTR_STRING; at[0].u.s = src.c_str();
	at[1].name = "entry"; at[1].kind = SK_ATTR_STRING; at[1].u.s = "skein_kernel";
	at[2].name = "threads"; at[2].kind = SK_ATTR_INT; at[2].u.i = g.T;
	at[3].name = "rows"; at[3].kind = SK_ATTR_INT; at[3].u.i = rows;
	at[4].name = "shared"; at[4].kind = SK_ATTR_INT; at[4].u.i = g.shared_bytes;
	at[5].name = "label"; at[5].kind = SK_ATTR_STRING; at[5].u.s = lb;
	at[6].name = "out_elems"; at[6].kind = SK_ATTR_INTS; at[6].u.ints.data = oel.data(); at[6].u.ints.count = oel.size();
	at[7].name = "out_dtypes"; at[7].kind = SK_ATTR_INTS; at[7].u.ints.data = odts.data(); at[7].u.ints.count = odts.size();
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
struct Slang {
	std::mutex mu;
	bool tried = false;
	std::string err;
	void *dl = nullptr;
	slang::IGlobalSession *gs = nullptr;
	std::string version;
};
Slang &slang_lib() { static Slang *s = new Slang(); return *s; }   /* (never unloaded: Slang's global session lives as long as the process) */
/* the global session, made once: SKEIN_SLANG_LIB, else the library beside the headers libskein was built with, else the loader's path */
bool slang_open(Slang &s)
{
	if (s.tried) return s.gs != nullptr;
	s.tried = true;
	std::vector<std::string> cands;
	if (const char *e = getenv("SKEIN_SLANG_LIB")) cands.push_back(e);
#ifdef SKEIN_SLANG_LIBDIR
	cands.push_back(std::string(SKEIN_SLANG_LIBDIR) + "/libslang-compiler.so");
	cands.push_back(std::string(SKEIN_SLANG_LIBDIR) + "/libslang.so");
#endif
	cands.push_back("libslang-compiler.so");
	cands.push_back("libslang.so");
	std::string tried;
	for (const std::string &c : cands) {
		s.dl = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (s.dl) break;
		tried += (tried.empty() ? "" : ", ") + c;
	}
	if (!s.dl) { s.err = "Slang's library is not found (" + tried + "): SKEIN_SLANG_LIB names it"; return false; }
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
	if (!target || strcmp(target, "cuda")) return fail(SK_E_UNSUPPORTED, "generated kernels: the target '%s' is not one libskein compiles for yet (cuda)", target ? target : "");
	Slang &s = slang_lib();
	std::lock_guard<std::mutex> lk(s.mu);
	if (!slang_open(s)) return fail(SK_E_UNSUPPORTED, "generated kernels: %s", s.err.c_str());
	return SK_OK;
#else
	(void)target;
	return fail(SK_E_UNSUPPORTED, "generated kernels: libskein was built without Slang (SKEIN_SLANG_DIR)");
#endif
}

SK_API void sk_kernel_code_free(sk_kernel_code *code)
{
	if (code && code->code) { free(code->code); code->code = nullptr; code->size = 0; }
}

SK_API sk_status sk_kernel_compile(const char *source, const char *entry, const sk_kernel_target *target, sk_kernel_code *out)
{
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
	pre += "#define SK_PARAMS " + params + "\n";
	/* the line after the header: the label; the macros go after the helper functions' line (sk_rb is used by the reads) */
	size_t at = src.find("float sk_max");
	if (at == std::string::npos) return fail(SK_E_VALUE, "sk_kernel_compile(): the source's helpers are missing");
	src.insert(at, pre);
#ifdef SKEIN_HAVE_SLANG
	if (strcmp(target->target, "cuda")) return fail(SK_E_UNSUPPORTED, "generated kernels: the target '%s' is not one libskein compiles for yet (cuda)", target->target);
	Slang &s = slang_lib();
	std::lock_guard<std::mutex> lk(s.mu);
	if (!slang_open(s)) return fail(SK_E_UNSUPPORTED, "generated kernels: %s", s.err.c_str());
	std::string arch = target->arch ? target->arch : "";
	std::string key = std::string("cuda\n") + arch + "\n" + (target->device_key ? target->device_key : "") + "\n" + s.version + "\n" + entry + "\n" + src;
	char kh[40];
	snprintf(kh, sizeof kh, "%016" PRIx64, kgen::fnv(key));
	std::string dir = std::string(host_cache_dir()) + "/kernels", path = dir + "/" + kh + ".ptx";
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
	td.format = SLANG_PTX;
	slang::CompilerOptionEntry opt[2];
	std::string garch = arch.rfind("sm_", 0) == 0 ? "--gpu-architecture=compute_" + arch.substr(3) : "";
	opt[0].name = slang::CompilerOptionName::DownstreamArgs;
	opt[0].value.kind = slang::CompilerOptionValueKind::String;
	opt[0].value.stringValue0 = "nvrtc";
	opt[0].value.stringValue1 = "--fmad=false";   /* (no contraction into fused multiply-adds: an expression is evaluated as written, LANGUAGE.md) */
	opt[1] = opt[0];
	opt[1].value.stringValue1 = garch.c_str();
	td.compilerOptionEntries = opt;
	td.compilerOptionEntryCount = garch.empty() ? 1 : 2;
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
		st = fail(SK_E_BACKEND, "generated kernels: Slang does not compile the kernel for CUDA: %s", d.c_str());
	} else {
		diag_text();
		out->size = code->getBufferSize();
		out->code = malloc(out->size + 1);
		memcpy(out->code, code->getBufferPointer(), out->size);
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
	if (code) code->release();
	if (linked) linked->release();
	if (comp) comp->release();
	ep->release();
	ses->release();
	return st;
#else
	return fail(SK_E_UNSUPPORTED, "generated kernels: libskein was built without Slang (SKEIN_SLANG_DIR)");
#endif
}
