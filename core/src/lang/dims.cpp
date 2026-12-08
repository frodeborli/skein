// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * (round 95) Run-time sizes in sk_lang_build: a recipe built for arguments whose dimensions are symbolic ("batch", "seq": a Graph's Inputs,
 * bound when it is computed, bounded by withDimensions()).
 *
 * The interpreter computes with sizes known when building. A build for symbolic arguments is three builds of the same program for arguments
 * of the same dtypes whose symbolic dimensions are probe sizes (distinct primes per probe and per symbol), and one graph made of them: the
 * three graphs are walked together, and every place where they differ is a value of the sizes, which must be c * m + o with m a symbol or a
 * product of two (b, t, b * t, t * t), c and o integers, the same in all three (two of them give c and o, the third checks). That value becomes
 * an expression of the arguments' dimensions (dim(tokens, 1) * 1024 - 1) where libskein takes one: a dimension of a shape (reshape, full,
 * broadcast, slice bounds) or a scalar operand (arange's ends, a position). Anything else that differs is a build error that names the place:
 * a loop run element by element over a run-time size (its structure differs), a size in an integer attribute (an axis, top-k's k), a captured
 * tensor whose numbers or shape depend on a size.
 */
#include <functional>
#include "lang.h"
#include "../core.h"
#include "../build.h"
#include "../dtype.h"
#include <array>
#include <cinttypes>
#include <cstring>
#include <map>

using namespace sk;
using namespace sk::lang;
using bld::Ref;

namespace {

struct Sym { std::string name; sk_expr *src; int axis; };
constexpr int NPROBE = 3;
const int64_t PRIMES[NPROBE][6] = { { 1009, 1213, 1427, 1663, 1873, 2087 }, { 1301, 1531, 1741, 1949, 2153, 2357 }, { 1103, 1319, 1553, 1787, 1999, 2213 } };

struct Rewriter {
	sk_context *ctx;
	std::string path;
	std::vector<Sym> syms;
	std::vector<std::vector<sk_expr *>> probe_in;   /* per probe, per argument: its probe input (null: the argument as it is) */
	std::vector<sk_expr *> orig;                     /* per argument: the caller's expression */
	std::map<std::array<sk_expr *, NPROBE>, Ref> memo;
	std::vector<Ref> dim_of;                         /* per symbol: dim(src, axis), made once */
	bld::Builder B;

	Rewriter(sk_context *c, const std::string &p) : ctx(c), path(p), B(c) {}

	[[noreturn]] void err(const std::string &msg)
	{
		Diag d;
		d.severity = "error"; d.phase = "build"; d.file = path;
		d.message = msg;
		throw Error{ d };
	}

	std::string names() const { std::string s; for (const Sym &y : syms) s += (s.empty() ? "'" : ", '") + y.name + "'"; return s; }

	Ref dim(size_t s)
	{
		if (dim_of.size() <= s) dim_of.resize(syms.size());
		if (!dim_of[s]) { sk_expr *d = nullptr; if (sk_expr_dim(syms[s].src, syms[s].axis, &d) != SK_OK) bld::raise_last(); dim_of[s] = Ref(d); }
		return dim_of[s];
	}

	/* the value of v (one per probe) as c * m + o of the sizes, an Int64 0-d expression; what it is in words (for errors) */
	Ref decode(const int64_t v[NPROBE], const std::string &where)
	{
		struct Cand { int64_t c, o; size_t a, b; int deg; };
		std::vector<Cand> cs;
		auto try_m = [&](size_t a, size_t b, int deg) {
			int64_t m[NPROBE];
			for (int k = 0; k < NPROBE; k++) m[k] = PRIMES[k][a] * (deg == 2 ? PRIMES[k][b] : 1);
			if (m[0] == m[1] || (v[0] - v[1]) % (m[0] - m[1])) return;
			int64_t c = (v[0] - v[1]) / (m[0] - m[1]), o = v[0] - c * m[0];
			if (!c) return;
			for (int k = 1; k < NPROBE; k++) if (v[k] != c * m[k] + o) return;
			cs.push_back({ c, o, a, b, deg });
		};
		for (size_t a = 0; a < syms.size(); a++) try_m(a, a, 1);
		for (size_t a = 0; a < syms.size(); a++) for (size_t b = a; b < syms.size(); b++) try_m(a, b, 2);
		if (cs.empty())
			err("a run-time size reaches " + where + " in a form libskein cannot express (" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2])
			    + " for the probe sizes): only c * d + o with d one of " + names() + " or a product of two");
		const Cand *best = &cs[0];
		for (const Cand &c : cs) if (std::llabs(c.o) < std::llabs(best->o) || (std::llabs(c.o) == std::llabs(best->o) && c.deg < best->deg)) best = &c;
		Ref e = dim(best->a);
		if (best->deg == 2) e = B.mul(bld::Opd(e), bld::Opd(dim(best->b)));
		if (best->c != 1) e = B.mul(bld::Opd(e), bld::Opd(best->c));
		if (best->o) e = B.add(bld::Opd(e), bld::Opd(best->o));
		return e;
	}

	static bool same_tensor(const DLManagedTensorVersioned *a, const DLManagedTensorVersioned *b)
	{
		const DLTensor &x = a->dl_tensor, &y = b->dl_tensor;
		if (x.ndim != y.ndim || x.dtype.code != y.dtype.code || x.dtype.bits != y.dtype.bits || x.dtype.lanes != y.dtype.lanes) return false;
		int64_t n = 1;
		for (int d = 0; d < x.ndim; d++) { if (x.shape[d] != y.shape[d]) return false; n *= x.shape[d]; }
		if (x.device.device_type != kDLCPU || y.device.device_type != kDLCPU) return x.data == y.data && x.byte_offset == y.byte_offset;
		size_t bytes = (size_t)n * ((x.dtype.bits * x.dtype.lanes + 7) / 8);
		return !memcmp((const uint8_t *)x.data + x.byte_offset, (const uint8_t *)y.data + y.byte_offset, bytes);   /* (captured constants are contiguous) */
	}

	static bool same_attr(const sk_attr &a, const sk_attr &b)
	{
		if (a.kind != b.kind) return false;
		switch (a.kind) {
		case SK_ATTR_INT: return a.u.i == b.u.i;
		case SK_ATTR_FLOAT: return a.u.f == b.u.f || (a.u.f != a.u.f && b.u.f != b.u.f);
		case SK_ATTR_BOOL: return a.u.b == b.u.b;
		case SK_ATTR_STRING: return !strcmp(a.u.s ? a.u.s : "", b.u.s ? b.u.s : "");
		case SK_ATTR_DTYPE: return a.u.dtype == b.u.dtype;
		case SK_ATTR_INTS: return a.u.ints.count == b.u.ints.count && (!a.u.ints.count || !memcmp(a.u.ints.data, b.u.ints.data, a.u.ints.count * sizeof(int64_t)));
		case SK_ATTR_DIMS:
			if (a.u.dims.count != b.u.dims.count) return false;
			for (size_t k = 0; k < a.u.dims.count; k++) if (a.u.dims.data[k].value != b.u.dims.data[k].value || a.u.dims.data[k].symbol || b.u.dims.data[k].symbol) return false;
			return true;
		case SK_ATTR_BYTES: return a.u.bytes.size == b.u.bytes.size && !memcmp(a.u.bytes.data, b.u.bytes.data, a.u.bytes.size);
		}
		return false;
	}

	/* element k of a captured host tensor as a double / an int64 (its dtype an int or float of up to 64 bits) */
	static bool elem(const sk_expr *t, int64_t k, int64_t &i, double &d)
	{
		const DLTensor &x = t->tensor->dl_tensor;
		if (x.device.device_type != kDLCPU || x.dtype.lanes != 1) return false;
		const uint8_t *p = (const uint8_t *)x.data + x.byte_offset + (size_t)k * (x.dtype.bits / 8);
		switch (x.dtype.code) {
		case kDLInt: if (x.dtype.bits == 64) i = *(const int64_t *)p; else if (x.dtype.bits == 32) i = *(const int32_t *)p; else if (x.dtype.bits == 16) i = *(const int16_t *)p; else if (x.dtype.bits == 8) i = *(const int8_t *)p; else return false; d = (double)i; return true;
		case kDLUInt: if (x.dtype.bits == 8) i = *(const uint8_t *)p; else if (x.dtype.bits == 32) i = *(const uint32_t *)p; else return false; d = (double)i; return true;
		case kDLBool: i = *p != 0; d = (double)i; return true;
		case kDLFloat: if (x.dtype.bits == 32) d = *(const float *)p; else if (x.dtype.bits == 64) d = *(const double *)p; else return false; i = (int64_t)d; return true;
		default: return false;
		}
	}

	/* a captured tensor that differs between the probes, made of run-time values where libskein can: one value everywhere (zeros of a run-time
	 * shape) as full(shape, value); a 1-d progression a * i + c (a range) as arange; a few integers (an index list such as [t - 1]) element by element */
	Ref tensor_of_sizes(const std::array<sk_expr *, NPROBE> &x)
	{
		sk_expr *const e = x[NPROBE - 1];
		const int nd = e->t.ndim, dt = e->t.dtype;
		std::vector<int64_t> n(NPROBE, 1);
		for (int k = 0; k < NPROBE; k++) { if (x[(size_t)k]->t.ndim != nd) return Ref(); for (int d = 0; d < nd; d++) n[(size_t)k] *= x[(size_t)k]->t.dims[d]; }
		int64_t i0, i1; double d0, d1;
		/* the shape, as dimensions (each the same in all probes, or a value of the sizes) */
		bld::Items shape;
		bool shape_same = true;
		for (int d = 0; d < nd; d++) {
			int64_t v[NPROBE];
			bool eq = true;
			for (int k = 0; k < NPROBE; k++) { v[k] = x[(size_t)k]->t.dims[d]; eq = eq && v[k] == v[0]; }
			shape_same = shape_same && eq;
			shape.push_back(eq ? bld::Item(v[0]) : bld::Item(decode(v, "the shape of a tensor computed when building")));
		}
		/* one value everywhere */
		bool uniform = true;
		for (int k = 0; k < NPROBE && uniform; k++) {
			if (!n[(size_t)k] || !elem(x[(size_t)k], 0, i0, d0)) { uniform = false; break; }
			for (int64_t q = 1; q < n[(size_t)k] && uniform; q++) { if (!elem(x[(size_t)k], q, i1, d1)) uniform = false; else uniform = d1 == d0 && i1 == i0; }
			if (k > 0) { elem(x[0], 0, i1, d1); uniform = uniform && d1 == d0 && i1 == i0; }
		}
		if (uniform) {
			elem(e, 0, i0, d0);
			return B.full(shape, is_int(dt) || dt == SK_BOOL ? (dt == SK_BOOL ? bld::Opd(i0 != 0) : bld::Opd(i0)) : bld::Opd(d0), dt);
		}
		/* a 1-d progression of integers */
		if (nd == 1 && is_int(dt)) {
			bool prog = true;
			int64_t a = 0, c = 0;
			for (int k = 0; k < NPROBE && prog; k++) {
				if (n[(size_t)k] < 2 || !elem(x[(size_t)k], 0, i0, d0) || !elem(x[(size_t)k], 1, i1, d1)) { prog = false; break; }
				if (k == 0) { c = i0; a = i1 - i0; }
				prog = i0 == c && i1 - i0 == a && a != 0;
				for (int64_t q = 2; q < n[(size_t)k] && prog; q++) prog = elem(x[(size_t)k], q, i1, d1) && i1 == c + a * q;
			}
			if (prog) {
				bld::Opd stop = shape[0].is_int ? bld::Opd(c + a * shape[0].v) : bld::Opd(B.add(bld::Opd(B.mul(bld::Opd(shape[0].e), bld::Opd(a))), bld::Opd(c)));
				return B.arange(bld::Opd(c), stop, bld::Opd(a), dt);
			}
		}
		/* a few integers of the same shape: each the same or a value of the sizes */
		if (shape_same && is_int(dt) && n[0] <= 16) {
			std::vector<Ref> parts;
			for (int64_t q = 0; q < n[0]; q++) {
				int64_t v[NPROBE];
				bool eq = true;
				for (int k = 0; k < NPROBE; k++) { if (!elem(x[(size_t)k], q, v[k], d0)) return Ref(); eq = eq && v[k] == v[0]; }
				Ref s = eq ? B.full({}, bld::Opd(v[0]), SK_INT64) : decode(v, "an index computed when building");
				parts.push_back(B.reshape(bld::Opd(s), { bld::Item((int64_t)1) }));
			}
			Ref r = parts.size() == 1 ? parts[0] : B.concat(parts, 0);
			if (dt != SK_INT64) r = B.cast(bld::Opd(r), dt);
			return B.reshape(bld::Opd(r), shape);
		}
		return Ref();
	}

	/* slice(x) whose start or stop differs between the probes while its length stop - start does not (x.slice(t - 1, 1)): the static axes sliced
	 * as they are, each such axis a take of start + arange(0, len); null when the lengths differ too (then a slice of run-time bounds) */
	Ref slice_of_sizes(const std::array<sk_expr *, NPROBE> &x, const std::vector<std::vector<sk_attr>> &at, sk_expr *src)
	{
		auto find = [&](int k, const char *n) -> const sk_attr * { for (const sk_attr &a : at[(size_t)k]) if (a.name && !strcmp(a.name, n)) return &a; return nullptr; };
		const sk_attr *st = find(NPROBE - 1, "start"), *sp = find(NPROBE - 1, "stop"), *steps = find(NPROBE - 1, "step"), *omit = find(NPROBE - 1, "omit");
		if (!st || !sp || st->kind != SK_ATTR_DIMS || sp->kind != SK_ATTR_DIMS || st->u.dims.count != sp->u.dims.count) return Ref();
		const size_t na = st->u.dims.count;
		std::vector<sk_dim> s2(st->u.dims.data, st->u.dims.data + na), p2(sp->u.dims.data, sp->u.dims.data + na);
		std::vector<int64_t> om(na, 0);
		if (omit && omit->kind == SK_ATTR_INTS) for (size_t a = 0; a < na && a < omit->u.ints.count; a++) om[a] = omit->u.ints.data[a];
		struct Win { size_t axis; Ref start; int64_t len; };
		std::vector<Win> wins;
		for (size_t a = 0; a < na; a++) {
			int64_t vs[NPROBE], vp[NPROBE];
			bool eq = true;
			for (int k = 0; k < NPROBE; k++) {
				const sk_attr *ks = find(k, "start"), *kp = find(k, "stop");
				if (!ks || !kp || ks->u.dims.count != na || kp->u.dims.count != na) return Ref();
				vs[k] = ks->u.dims.data[a].value; vp[k] = kp->u.dims.data[a].value;
				eq = eq && vs[k] == vs[0] && vp[k] == vp[0];
			}
			if (eq) continue;
			if ((steps && steps->kind == SK_ATTR_INTS && a < steps->u.ints.count && steps->u.ints.data[a] != 1) || (om[a] & 3)) return Ref();
			for (int k = 1; k < NPROBE; k++) if (vp[k] - vs[k] != vp[0] - vs[0]) return Ref();
			bool s_eq = vs[0] == vs[1] && vs[1] == vs[2];
			wins.push_back({ a, s_eq ? Ref() : decode(vs, "the start of a slice"), vp[0] - vs[0] });
			if (s_eq) wins.back().start = B.full({}, bld::Opd(vs[0]), SK_INT64);
			memset(&s2[a], 0, sizeof s2[a]); memset(&p2[a], 0, sizeof p2[a]);
			om[a] = 3;   /* (the whole axis: the take picks the window) */
		}
		if (wins.empty()) return Ref();
		std::vector<sk_attr> na2;
		for (const sk_attr &a : at[NPROBE - 1]) {
			sk_attr c = a;
			if (a.name && !strcmp(a.name, "start")) c.u.dims.data = s2.data();
			else if (a.name && !strcmp(a.name, "stop")) c.u.dims.data = p2.data();
			else if (a.name && !strcmp(a.name, "omit")) { c.kind = SK_ATTR_INTS; c.u.ints.data = om.data(); c.u.ints.count = om.size(); }
			na2.push_back(c);
		}
		if (!omit) na2.push_back(bld::Builder::a_ints("omit", om));
		sk_operand v; memset(&v, 0, sizeof v); v.kind = SK_OPERAND_EXPR; v.u.expr = src;
		sk_expr *o = nullptr;
		if (sk_apply(ctx, x[NPROBE - 1]->op, &v, 1, na2.data(), na2.size(), &o, 1) != SK_OK) bld::raise_last();
		Ref r(o);
		for (const Win &w : wins) {
			Ref idx = w.len == 1 ? B.reshape(bld::Opd(w.start), { bld::Item((int64_t)1) }) : B.add(bld::Opd(B.arange(bld::Opd((int64_t)0), bld::Opd(w.len), bld::Opd((int64_t)1), SK_INT64)), bld::Opd(w.start));
			r = B.take(r, bld::Opd(idx), (int64_t)w.axis);
		}
		return r;
	}

	/* the three probes' node as one node of the caller's graph */
	/* (iterative: a 64-layer model's chain is thousands of nodes deep, and a Generator builds in a fiber) */
	Ref node(const std::array<sk_expr *, NPROBE> &root)
	{
		using Key = std::array<sk_expr *, NPROBE>;
		std::vector<std::pair<Key, bool>> st{ { root, false } };
		while (!st.empty()) {
			Key x = st.back().first;
			if (memo.count(x)) { st.pop_back(); continue; }
			if (!st.back().second) {
				st.back().second = true;
				bool same = true, shape = true;
				for (int k = 1; k < NPROBE; k++) { same = same && x[(size_t)k] == x[0]; shape = shape && x[(size_t)k]->n == x[0]->n; }
				if (!same && shape && x[0]->op != SKOP_INPUT && x[0]->op != SKOP_CONSTANT && x[0]->op != OP_TENSOR)
					for (uint32_t j = x[0]->n; j-- > 0;) {
						Key o;
						for (int k = 0; k < NPROBE; k++) o[(size_t)k] = x[(size_t)k]->in[j];
						if (!memo.count(o)) st.push_back({ o, false });
					}
				continue;
			}
			st.pop_back();
			memo[x] = make(x);
		}
		return memo.at(root);
	}

	Ref make(const std::array<sk_expr *, NPROBE> &x)
	{
		bool same = true;
		for (int k = 1; k < NPROBE; k++) same = same && x[k] == x[0];
		if (same) return Ref::borrow(x[0]);   /* (the caller's own expressions, the weights: the same in every probe) */
		sk_expr *const e = x[NPROBE - 1];
		sk_expr_info ei; sk_expr_get_info(e, &ei);
		const char *opn = ei.op_name ? ei.op_name : "?";
		for (int k = 0; k < NPROBE - 1; k++)
			if (x[k]->op != e->op || x[k]->n != e->n || x[k]->t.ndim != e->t.ndim || x[k]->t.dtype != e->t.dtype)
				err(std::string("the program's structure depends on a run-time size (") + names() + "): at '" + opn + "' the probe builds differ (a loop over it run element by element, or a choice made on it)");
		if (e->op == SKOP_INPUT) {
			for (size_t a = 0; a < orig.size(); a++) {
				bool all = true;
				for (int k = 0; k < NPROBE; k++) all = all && probe_in[(size_t)k][a] == x[(size_t)k];
				if (all) return Ref::borrow(orig[a]);
			}
			err(std::string("an input '") + (e->name ? e->name : "") + "' that is not an argument, made while building for run-time sizes");
		}
		if (e->op == SKOP_CONSTANT) {   /* a scalar: the same, or a value of the sizes */
			bool eq = true;
			for (int k = 0; k < NPROBE - 1; k++) eq = eq && x[k]->iv.size() == e->iv.size() && std::equal(e->iv.begin(), e->iv.end(), x[k]->iv.begin()) && (x[k]->fv == e->fv || (x[k]->fv != x[k]->fv && e->fv != e->fv));
			if (eq) return Ref::borrow(e);
			if (e->t.weak == 3 || (e->t.dtype >= 0 && !is_int(e->t.dtype))) err("a run-time size reaches a floating point scalar (say 1 / t): convert the size where it is used, or keep it out of float arithmetic");
			int64_t v[NPROBE];
			for (int k = 0; k < NPROBE; k++) v[k] = x[(size_t)k]->iv[0];
			Ref d = decode(v, "a scalar");
			if (e->t.dtype >= 0 && e->t.dtype != SK_INT64) d = B.cast(bld::Opd(d), e->t.dtype);
			return d;
		}
		if (e->op == OP_TENSOR) {
			bool eq = true;
			for (int k = 0; k < NPROBE - 1; k++) eq = eq && same_tensor(x[(size_t)k]->tensor, e->tensor);
			if (eq) return Ref::borrow(e);
			Ref r = tensor_of_sizes(x);
			if (!r) err("a run-time size (" + names() + ") reaches the numbers or the shape of a tensor computed when building (an index list made on the host, " + std::to_string(e->t.ndim) + "-d): write it with values computed at run time");
			return r;
		}
		/* an operation: its operands, then the node again where an attribute is a value of the sizes */
		std::vector<Ref> ops(e->n);
		std::vector<bool> scalar_made(e->n, false);
		for (uint32_t j = 0; j < e->n; j++) {
			std::array<sk_expr *, NPROBE> o;
			for (int k = 0; k < NPROBE; k++) o[(size_t)k] = x[(size_t)k]->in[j];
			ops[j] = node(o);
			scalar_made[j] = e->in[j]->op == SKOP_CONSTANT && e->in[j]->t.weak && ops[j].p->op != SKOP_CONSTANT;
		}
		/* a weak scalar operand that became an Int64 expression: the dtype of the integer operand it meets */
		for (uint32_t j = 0; j < e->n; j++) {
			if (!scalar_made[j]) continue;
			int dt = -1;
			for (uint32_t q = 0; q < e->n && dt < 0; q++) if (q != j && !scalar_made[q] && ops[q].p->t.dtype >= 0 && is_int(ops[q].p->t.dtype)) dt = ops[q].p->t.dtype;
			if (dt >= 0 && dt != SK_INT64) ops[j] = B.cast(bld::Opd(ops[j]), dt);
		}
		if (e->op == SKOP_RESULT) {   /* a result of a node of several: that node's result */
			sk_expr *r = nullptr;
			if (sk_expr_result(ops[0].p, (size_t)e->iv[0], &r) != SK_OK) bld::raise_last();
			return Ref(r);
		}
		const sk_expr_info &inf = ei;
		std::vector<std::vector<sk_attr>> at(NPROBE);
		bool attrs_same = true;
		for (int k = 0; k < NPROBE; k++) {
			sk_expr_info ik; sk_expr_get_info(x[(size_t)k], &ik);
			if (ik.nattrs != inf.nattrs) err(std::string("the program's structure depends on a run-time size: '") + opn + "' has other attributes in the probe builds");
			at[(size_t)k].resize(inf.nattrs);
			for (size_t a = 0; a < inf.nattrs; a++) if (sk_expr_attr(x[(size_t)k], a, &at[(size_t)k][a]) != SK_OK) bld::raise_last();
		}
		for (size_t a = 0; a < inf.nattrs; a++) for (int k = 0; k < NPROBE - 1; k++) attrs_same = attrs_same && same_attr(at[(size_t)k][a], at[NPROBE - 1][a]);
		std::vector<sk_expr *> raw(e->n);
		for (uint32_t j = 0; j < e->n; j++) raw[j] = ops[j].p;
		if (attrs_same) {
			sk_expr *r = nullptr;
			if (sk_expr_with_operands(e, raw.data(), raw.size(), &r) != SK_OK) bld::raise_last();
			return Ref(r);
		}
		if (e->op == SKOP_ARANGE) {   /* (its ends are attributes when known, operands when not) */
			bld::Opd b3[3] = { bld::Opd((int64_t)0), bld::Opd((int64_t)0), bld::Opd((int64_t)1) };
			int dt = SK_INT64;
			for (size_t a = 0; a < inf.nattrs; a++) {
				const sk_attr &l = at[NPROBE - 1][a];
				if (!l.name) continue;
				if (!strcmp(l.name, "dtype")) { dt = l.u.dtype; continue; }
				int w = !strcmp(l.name, "start") ? 0 : !strcmp(l.name, "stop") ? 1 : !strcmp(l.name, "step") ? 2 : -1;
				if (w < 0) continue;
				if (l.kind == SK_ATTR_FLOAT) { b3[w] = bld::Opd(l.u.f); continue; }
				if (l.kind != SK_ATTR_INT) err("arange with a dynamic bound while building for run-time sizes");
				int64_t v[NPROBE];
				bool eq = true;
				for (int k = 0; k < NPROBE; k++) { v[k] = at[(size_t)k][a].u.i; eq = eq && v[k] == v[0]; }
				b3[w] = eq ? bld::Opd(v[0]) : bld::Opd(decode(v, "the bounds of an arange"));
			}
			return B.arange(b3[0], b3[1], b3[2], dt);
		}
		if (!strcmp(opn, "slice")) {   /* a window at a run-time start: a take of its positions (start + 0 .. len - 1), its length known */
			Ref r = slice_of_sizes(x, at, raw[0]);
			if (r) return r;
		}
		/* the attributes again, a dimension that differs as an expression of the sizes */
		std::vector<sk_attr> na(at[NPROBE - 1]);
		std::vector<std::vector<sk_dim>> dims(inf.nattrs);
		std::vector<Ref> keep;
		for (size_t a = 0; a < inf.nattrs; a++) {
			bool eq = true;
			for (int k = 0; k < NPROBE - 1; k++) eq = eq && same_attr(at[(size_t)k][a], at[NPROBE - 1][a]);
			if (eq) continue;
			const sk_attr &l = at[NPROBE - 1][a];
			std::string where = std::string("attribute '") + (l.name ? l.name : "?") + "' of '" + opn + "'";
			if (l.kind != SK_ATTR_DIMS) err("a run-time size (" + names() + ") reaches the " + where + ", which must be known when building");
			dims[a].assign(l.u.dims.data, l.u.dims.data + l.u.dims.count);
			for (size_t q = 0; q < dims[a].size(); q++) {
				int64_t v[NPROBE];
				bool d_eq = true;
				for (int k = 0; k < NPROBE; k++) {
					if (at[(size_t)k][a].u.dims.count != dims[a].size()) err("the program's structure depends on a run-time size: the " + where + " has another length in the probe builds");
					v[k] = at[(size_t)k][a].u.dims.data[q].value;
					d_eq = d_eq && v[k] == v[0];
				}
				if (d_eq) continue;
				Ref d = decode(v, "the " + where);
				dims[a][q].value = -1;
				dims[a][q].symbol = d.p;
				dims[a][q].name = nullptr;
				keep.push_back(d);
			}
			na[a].u.dims.data = dims[a].data();
		}
		size_t nout = 1;
		if (sk_expr_results(e, &nout) != SK_OK) nout = 1;
		std::vector<sk_operand> vals(e->n);
		for (uint32_t j = 0; j < e->n; j++) { memset(&vals[j], 0, sizeof vals[j]); vals[j].kind = SK_OPERAND_EXPR; vals[j].u.expr = raw[j]; }
		std::vector<sk_expr *> outs(nout ? nout : 1, nullptr);
		if (sk_apply(ctx, inf.op, vals.data(), vals.size(), na.data(), na.size(), outs.data(), outs.size()) != SK_OK) bld::raise_last();
		for (size_t k = 1; k < outs.size(); k++) if (outs[k]) sk_expr_release(outs[k]);
		return Ref(outs[0]);
	}
};

} // namespace

namespace sk {
namespace lang {

Built build_dims(Module &m, sk_context *ctx, const std::vector<BuildArg> &args, const RunOptions &opt)
{
	Rewriter R(ctx, m.main ? m.main->path : std::string());   /* (errors name the recipe) */
	std::map<std::string, size_t> by_name;
	for (const BuildArg &a : args) {
		if (!a.expr) continue;
		sk_expr_info i; sk_expr_get_info(a.expr, &i);
		for (int d = 0; d < i.ndim; d++) {
			if (i.dims[d].value >= 0) continue;
			std::string key = i.dims[d].name ? i.dims[d].name : a.name + (a.key.empty() ? "" : "[\"" + a.key + "\"]") + ".shape[" + std::to_string(d) + "]";
			if (!by_name.count(key)) { by_name[key] = R.syms.size(); R.syms.push_back({ key, a.expr, d }); }
		}
	}
	if (R.syms.empty()) return build(m, ctx, args, opt);
	if (R.syms.size() > 6) throw Error{ { "error", "build", R.path, 0, 0, "more than six run-time sizes among the arguments" } };
	std::vector<Built> probes;
	const size_t ndiag = m.diags.size();
	RunOptions popt = opt;
	popt.kernels = false;   /* (compiler round 1: generated kernels need sizes known when building; a probe's are not the run's) */
	/* a build with the run-time sizes `size` (q: the symbol's index); pin: the probe inputs made for the arguments */
	auto probe = [&](const std::function<int64_t(size_t)> &size, std::vector<sk_expr *> &pin, const std::string &what) {
		std::vector<BuildArg> pa = args;
		pin.assign(args.size(), nullptr);
		std::vector<Ref> hold;
		for (size_t a = 0; a < args.size(); a++) {
			if (!args[a].expr) continue;
			sk_expr_info i; sk_expr_get_info(args[a].expr, &i);
			bool sym = false;
			sk_dim d[SK_MAX_NDIM];
			for (int q = 0; q < i.ndim; q++) {
				memset(&d[q], 0, sizeof d[q]);
				d[q].value = i.dims[q].value;
				if (i.dims[q].value >= 0) continue;
				sym = true;
				std::string key = i.dims[q].name ? i.dims[q].name : args[a].name + (args[a].key.empty() ? "" : "[\"" + args[a].key + "\"]") + ".shape[" + std::to_string(q) + "]";
				d[q].value = size(by_name[key]);
			}
			if (!sym) continue;
			sk_expr *p = nullptr;
			if (sk_input(ctx, i.name ? i.name : args[a].name.c_str(), i.dtype, i.ndim, d, &p) != SK_OK) bld::raise_last();
			hold.push_back(Ref(p));
			pa[a].expr = p;
			pin[a] = p;
		}
		try {
			return build(m, ctx, pa, popt);
		} catch (Error &e) {   /* (an error at a probe size: say so, the numbers in it are the probe's) */
			std::string sz;
			for (size_t q = 0; q < R.syms.size(); q++) sz += (q ? ", " : "") + R.syms[q].name + " = " + std::to_string(size(q));
			e.d.message += "\n  (built for run-time sizes, here " + what + " " + sz + ": a number above may be one of them)";
			throw;
		}
	};
	/* the first choice made when building that differs between two builds: an error at its line (a recipe branching on a run-time size,
	 * as `if (t > 1)` choosing a prefill path, is one graph only if both ways build the same program: it is refused) */
	auto same_choices = [&](const Built &a, const Built &b, const std::string &when) {
		size_t n = std::min(a.decisions.size(), b.decisions.size());
		for (size_t i = 0; i <= n; i++) {
			if (i < n && a.decisions[i].at == b.decisions[i].at && a.decisions[i].v == b.decisions[i].v) continue;
			if (i == n && a.decisions.size() == b.decisions.size()) return;
			const Decision &dd = i < b.decisions.size() ? b.decisions[i] : a.decisions[i];
			const Node *at = dd.at;
			Diag d;
			d.severity = "error"; d.phase = "build"; d.file = at->file ? at->file->path : R.path; d.line = at->line; d.col = at->col;
			bool loop = dd.loop || (i < n && a.decisions[i].loop);
			d.message = loop ? "this loop runs element by element as many times as a run-time size (" + R.names() + ") gives: one graph cannot serve every size (a loop over a run-time size is a parallel foreach, or one scan)"
			                 : "this condition depends on a run-time size (" + R.names() + "): it is decided " + when +
				", so one graph cannot serve every size (choose with data, as where(), or build one program per case)";
			throw Error{ d };
		}
	};
	for (int k = 0; k < NPROBE; k++) {
		std::vector<sk_expr *> pin;
		probes.push_back(probe([k](size_t q) { return PRIMES[k][q]; }, pin, "at the probe sizes"));
		R.probe_in.push_back(pin);
		if (k > 0) same_choices(probes[0], probes[(size_t)k], "one way at some probe sizes and the other way at others");
		if (k < NPROBE - 1) m.diags.resize(ndiag);   /* (the notes once) */
	}
	{   /* every size 1 (the probes are large primes: a choice made on t > 1 or t == 1 decides the same at all of them) */
		const size_t nd = m.diags.size();
		std::vector<sk_expr *> pin;
		Built one = probe([](size_t) { return (int64_t)1; }, pin, "at the sizes");
		m.diags.resize(nd);
		same_choices(probes[0], one, "another way when a size is 1 than when it is large");
	}
	for (const BuildArg &a : args) R.orig.push_back(a.expr);
	for (int k = 1; k < NPROBE; k++)
		if (probes[(size_t)k].outs.size() != probes[0].outs.size() || probes[(size_t)k].checks.size() != probes[0].checks.size())
			throw Error{ { "error", "build", R.path, 0, 0, "the program's outputs depend on a run-time size (" + R.names() + ")" } };
	Built r;
	r.notes = probes[NPROBE - 1].notes;
	for (size_t o = 0; o < probes[0].outs.size(); o++) {
		std::array<sk_expr *, NPROBE> x;
		for (int k = 0; k < NPROBE; k++) {
			if (probes[(size_t)k].outs[o].first != probes[0].outs[o].first) throw Error{ { "error", "build", R.path, 0, 0, "the program's outputs depend on a run-time size" } };
			x[(size_t)k] = probes[(size_t)k].outs[o].second.p;
		}
		r.outs.push_back({ probes[0].outs[o].first, R.node(x) });
	}
	for (size_t c = 0; c < probes[0].checks.size(); c++) {
		std::array<sk_expr *, NPROBE> b, v;
		for (int k = 0; k < NPROBE; k++) { b[(size_t)k] = probes[(size_t)k].checks[c].bad.p; v[(size_t)k] = probes[(size_t)k].checks[c].val.p; }
		BuiltCheck ch = probes[NPROBE - 1].checks[c];
		ch.bad = R.node(b);
		ch.val = R.node(v);
		r.checks.push_back(ch);
	}
	return r;
}

} // namespace lang
} // namespace sk
