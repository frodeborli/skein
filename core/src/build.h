// SPDX-License-Identifier: MIT OR Apache-2.0
/* Building expressions from C++ with the public API (sk_apply): references, operands and the primitives with the arguments the
 * bindings give them. Errors throw Fail; the entry points (the ONNX importer, the decompositions of the named operations) turn it into
 * the thread's error. Used by onnx.cpp and ops.cpp. */
#pragma once

#include "core.h"
#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <map>
#include <string>
#include <vector>

namespace sk {
namespace bld {

/* ---- errors: the importer throws, the API entry points turn it into the thread's error ---- */

struct Fail {
	sk_status st;
	std::string msg;
};

[[noreturn]] void raise(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
[[noreturn]] inline void raise(sk_status st, const char *fmt, ...)
{
	char buf[1200];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	throw Fail{ st, buf };
}

[[noreturn]] inline void raise_last()
{
	const sk_error *e = sk_last_error();
	throw Fail{ e->status != SK_OK ? e->status : SK_E_INTERNAL, e->message ? e->message : "" };
}

/* ---- expressions: references, operands and the primitives with the arguments php-skein's functions give them ---- */

struct Ref {
	sk_expr *p = nullptr;
	Ref() = default;
	explicit Ref(sk_expr *take) : p(take) {}
	Ref(const Ref &o) : p(o.p) { if (p) sk_expr_retain(p); }
	Ref(Ref &&o) noexcept : p(o.p) { o.p = nullptr; }
	Ref &operator=(Ref o) { std::swap(p, o.p); return *this; }
	~Ref() { if (p) sk_expr_release(p); }
	static Ref borrow(const sk_expr *e) { sk_expr_retain((sk_expr *)e); return Ref((sk_expr *)e); }
	explicit operator bool() const { return p != nullptr; }
};

struct Info {
	sk_expr_info i;
	explicit Info(const Ref &e) { sk_expr_get_info(e.p, &i); }
};

inline int ndim(const Ref &e) { return Info(e).i.ndim; }
inline int dtype(const Ref &e) { return Info(e).i.dtype; }
inline bool is_tensor(const Ref &e) { return !strcmp(Info(e).i.op_name, "tensor"); }   /* a captured constant (a Tensor in PHP terms) */

/* an operand: an expression or a weak scalar (1 bool, 2 int, 3 float) */
struct Opd {
	Ref e;
	int kind = 0;
	int64_t i = 0;
	double d = 0;
	Opd(const Ref &r) : e(r) {}
	Opd(int v) : kind(2), i(v), d(v) {}
	Opd(int64_t v) : kind(2), i(v), d((double)v) {}
	Opd(double v) : kind(3), i(0), d(v) {}
	Opd(bool v) : kind(1), i(v), d(v) {}
	sk_operand value() const
	{
		sk_operand v;
		memset(&v, 0, sizeof v);
		switch (kind) {
		case 0: v.kind = SK_OPERAND_EXPR; v.u.expr = e.p; break;
		case 1: v.kind = SK_OPERAND_BOOL; v.u.b = i != 0; break;
		case 2: v.kind = SK_OPERAND_INT; v.u.i = i; break;
		default: v.kind = SK_OPERAND_FLOAT; v.u.f = d; break;
		}
		return v;
	}
};

/* a dimension, an index, a slice bound: a known int, or a 0-d integer expression */
struct Item {
	bool is_int = true;
	int64_t v = 0;
	Ref e;
	Item() = default;
	Item(int64_t x) : v(x) {}
	Item(const Ref &r) : is_int(false), e(r) {}
	Opd opd() const { return is_int ? Opd(v) : Opd(e); }
};
using Items = std::vector<Item>;

/* integer arithmetic of the model's shape values wraps (as int64 tensors do): no undefined behaviour on damaged input */
inline int64_t wadd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
inline int64_t wsub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
inline int64_t wmul(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }

/* an optional slice bound: null, or an item */
struct Bound {
	bool null = true;
	Item it;
	Bound() = default;
	Bound(const Item &x) : null(false), it(x) {}
	Bound(int64_t x) : null(false), it(x) {}
};
struct Range { Bound start, stop; int64_t step = 1; };

/* sizes of values that a program specialised to a run's shapes knows (expression -> its dimensions, -1 unknown): set while a backend that
 * specialises (SK_BACKEND_STATIC_SHAPES, SK_BACKEND_SPECIALIZE_SYMBOLIC) has its named operations decomposed for one shape signature, so that
 * a decomposition that depends on a size (the number of tokens of gated_delta_rule) sees it (graph.cpp, for_backend) */
extern thread_local std::map<const sk_expr *, std::vector<int64_t>> *tl_dim_hint;
/* (compiler 4) a plan made for a bound: each step's largest size of an axis over the counts it serves (-1: not known), for a decomposition whose form
 * depends on the sizes (attention_kv over a flat batch: the per-token gather while it stays within 32-bit indices) */
extern thread_local std::map<const sk_expr *, std::vector<int64_t>> *tl_dim_max;

struct Builder {
	sk_context *ctx;
	std::map<std::string, sk_op_id> ids;

	explicit Builder(sk_context *c) : ctx(c) {}

	sk_op_id id(const char *name)
	{
		auto it = ids.find(name);
		if (it != ids.end()) return it->second;
		sk_op_id o;
		if (sk_op_lookup(ctx, name, &o) != SK_OK) raise_last();
		ids[name] = o;
		return o;
	}

	Ref apply(const char *op, const std::vector<Opd> &ops, const std::vector<sk_attr> &attrs = {})
	{
		std::vector<sk_operand> v;
		sk_expr *out = nullptr;

		for (const Opd &o : ops) v.push_back(o.value());
		if (sk_apply(ctx, id(op), v.data(), v.size(), attrs.data(), attrs.size(), &out, 1) != SK_OK) raise_last();
		return Ref(out);
	}

	/* an operation of several results */
	std::vector<Ref> apply_n(const char *op, const std::vector<Opd> &ops, const std::vector<sk_attr> &attrs, size_t nout)
	{
		std::vector<sk_operand> v;
		std::vector<sk_expr *> out(nout, nullptr);
		for (const Opd &o : ops) v.push_back(o.value());
		if (sk_apply(ctx, id(op), v.data(), v.size(), attrs.data(), attrs.size(), out.data(), nout) != SK_OK) raise_last();
		std::vector<Ref> r;
		for (sk_expr *e : out) r.push_back(Ref(e));
		return r;
	}

	static sk_attr a_int(const char *n, int64_t v) { sk_attr a; memset(&a, 0, sizeof a); a.name = n; a.kind = SK_ATTR_INT; a.u.i = v; return a; }
	static sk_attr a_bool(const char *n, bool v) { sk_attr a; memset(&a, 0, sizeof a); a.name = n; a.kind = SK_ATTR_BOOL; a.u.b = v; return a; }
	static sk_attr a_float(const char *n, double v) { sk_attr a; memset(&a, 0, sizeof a); a.name = n; a.kind = SK_ATTR_FLOAT; a.u.f = v; return a; }
	static sk_attr a_dtype(const char *n, int dt) { sk_attr a; memset(&a, 0, sizeof a); a.name = n; a.kind = SK_ATTR_DTYPE; a.u.dtype = (sk_dtype)dt; return a; }
	static sk_attr a_ints(const char *n, const std::vector<int64_t> &v) { sk_attr a; memset(&a, 0, sizeof a); a.name = n; a.kind = SK_ATTR_INTS; a.u.ints.data = v.data(); a.u.ints.count = v.size(); return a; }
	static sk_attr a_dims(const char *n, const std::vector<sk_dim> &v) { sk_attr a; memset(&a, 0, sizeof a); a.name = n; a.kind = SK_ATTR_DIMS; a.u.dims.data = v.data(); a.u.dims.count = v.size(); return a; }
	static sk_attr a_scalar(const char *n, const Opd &s)
	{
		if (s.kind == 1) return a_bool(n, s.i != 0);
		if (s.kind == 2) return a_int(n, s.i);
		return a_float(n, s.d);
	}

	static std::vector<sk_dim> dims_of(const Items &items)
	{
		std::vector<sk_dim> d(items.size());
		for (size_t i = 0; i < items.size(); i++) {
			memset(&d[i], 0, sizeof d[i]);
			if (items[i].is_int) d[i].value = items[i].v;
			else { d[i].value = -1; d[i].symbol = items[i].e.p; }
		}
		return d;
	}

	/* the dimensions of a value: known ints, else 0-d Int64 "dim" expressions (Expression::$shape) */
	Items dims(const Ref &x)
	{
		Info inf(x);
		Items out;

		if (inf.i.ndim < 0) raise(SK_E_VALUE, "The rank of a value of the model is not known");
		for (int a = 0; a < inf.i.ndim; a++) {
			if (inf.i.dims[a].value >= 0) out.push_back(Item(inf.i.dims[a].value));
			else if (tl_dim_hint && tl_dim_hint->count(x.p) && tl_dim_hint->at(x.p).size() > (size_t)a && tl_dim_hint->at(x.p)[(size_t)a] >= 0) out.push_back(Item(tl_dim_hint->at(x.p)[(size_t)a]));
			else {
				sk_expr *d = nullptr;
				if (sk_expr_dim(x.p, a, &d) != SK_OK) raise_last();
				out.push_back(Item(Ref(d)));
			}
		}
		return out;
	}
	Item dim(const Ref &x, int a) { Items d = dims(x); if (a < 0 || a >= (int)d.size()) raise(SK_E_VALUE, "Axis %d is out of range", a); return d[a]; }

	Ref un(const char *op, const Opd &x) { return apply(op, { x }); }
	Ref bin(const char *op, const Opd &x, const Opd &y) { return apply(op, { x, y }); }
	Ref add(const Opd &x, const Opd &y) { return bin("add", x, y); }
	Ref sub(const Opd &x, const Opd &y) { return bin("sub", x, y); }
	Ref mul(const Opd &x, const Opd &y) { return bin("mul", x, y); }
	Ref div(const Opd &x, const Opd &y) { return bin("div", x, y); }
	Ref where(const Opd &c, const Opd &x, const Opd &y) { return apply("where", { c, x, y }); }
	Ref less(const Opd &x, const Opd &y) { return bin("less", x, y); }
	Ref equal(const Opd &x, const Opd &y) { return bin("equal", x, y); }
	Ref maximum(const Opd &x, const Opd &y) { return bin("maximum", x, y); }
	/* the precision of the products this builder makes (0: the program's): a matmul's gradients use the matmul's */
	int64_t prec = 0;
	Ref matmul(const Opd &x, const Opd &y) { return prec ? apply("matmul", { x, y }, { a_int("precision", prec) }) : bin("matmul", x, y); }
	Ref cast(const Opd &x, int dt) { return apply("cast", { x }, { a_dtype("dtype", dt) }); }

	Ref concat(const std::vector<Ref> &xs, int64_t axis)
	{
		std::vector<Opd> ops;
		int nd = xs.empty() ? 0 : ndim(xs[0]);

		if (xs.empty()) raise(SK_E_VALUE, "concat(): no tensors");
		if (axis < 0 && nd >= 0) axis += nd;
		if (xs.size() > 64) {   /* an operation takes at most 64 operands (sk_apply): concatenations of up to 64, then of those */
			std::vector<Ref> parts;
			for (size_t i = 0; i < xs.size(); i += 64) parts.push_back(concat(std::vector<Ref>(xs.begin() + i, xs.begin() + std::min(xs.size(), i + 64)), axis));
			return concat(parts, axis);
		}
		for (const Ref &x : xs) ops.push_back(x);
		return apply("concat", ops, { a_int("axis", axis) });
	}

	Ref reshape(const Opd &x, const Items &shape) { std::vector<sk_dim> d = dims_of(shape); return apply("reshape", { x }, { a_dims("shape", d) }); }
	Ref broadcast_to(const Opd &x, const Items &shape) { std::vector<sk_dim> d = dims_of(shape); return apply("broadcast_to", { x }, { a_dims("shape", d) }); }

	Ref permute(const Ref &x, std::vector<int64_t> axes)
	{
		int nd = ndim(x);
		for (int64_t &a : axes) if (nd >= 0 && a < 0 && a >= -nd) a += nd;
		return apply("permute", { x }, { a_ints("axes", axes) });
	}

	/* axes: normalised and sorted against the rank, as php-skein does */
	static std::vector<int64_t> norm_axes(std::vector<int64_t> axes, int nd)
	{
		if (nd >= 0) {
			for (int64_t &a : axes) {
				if (a < -nd || a >= nd) raise(SK_E_VALUE, "axis %" PRId64 " is out of bounds for a tensor of %d dimensions", a, nd);
				if (a < 0) a += nd;
			}
			std::sort(axes.begin(), axes.end());
			for (size_t i = 1; i < axes.size(); i++) if (axes[i] == axes[i - 1]) raise(SK_E_VALUE, "axis %" PRId64 " appears twice", axes[i]);
		}
		return axes;
	}

	Ref flip(const Ref &x)   /* every axis */
	{
		int nd = ndim(x);
		std::vector<int64_t> axes;
		if (nd < 0) raise(SK_E_VALUE, "flip() needs a known rank");
		for (int i = 0; i < nd; i++) axes.push_back(i);
		return apply("flip", { x }, { a_ints("axes", axes) });
	}

	/* sum/max/prod over axes (none: all of them) */
	Ref reduce(const char *op, const Ref &x, const std::vector<int64_t> *axes, bool keep)
	{
		if (!axes) return apply(op, { x }, { a_bool("keepdims", keep) });
		std::vector<int64_t> a = norm_axes(*axes, ndim(x));
		return apply(op, { x }, { a_bool("keepdims", keep), a_ints("axes", a) });
	}
	Ref sum(const Ref &x, const std::vector<int64_t> &axes, bool keep) { return reduce("sum", x, &axes, keep); }
	Ref sum1(const Ref &x, int64_t axis, bool keep) { std::vector<int64_t> a{ axis }; return reduce("sum", x, &a, keep); }
	Ref max1(const Ref &x, int64_t axis, bool keep) { std::vector<int64_t> a{ axis }; return reduce("max", x, &a, keep); }

	Ref take(const Ref &x, const Opd &idx, int64_t axis)
	{
		int nd = ndim(x);
		if (nd > 0) {
			if (axis < -nd || axis >= nd) raise(SK_E_VALUE, "axis %" PRId64 " is out of bounds for a tensor of %d dimensions", axis, nd);
			if (axis < 0) axis += nd;
		}
		return apply("take", { x, idx }, { a_int("axis", axis) });
	}

	Ref slice(const Ref &x, const std::vector<Range> &ranges)
	{
		std::vector<sk_dim> st(ranges.size()), sp(ranges.size());
		std::vector<int64_t> steps, omit;

		for (size_t k = 0; k < ranges.size(); k++) {
			int64_t flags = 0;
			memset(&st[k], 0, sizeof st[k]);
			memset(&sp[k], 0, sizeof sp[k]);
			if (ranges[k].start.null) flags |= 1;
			else if (ranges[k].start.it.is_int) st[k].value = ranges[k].start.it.v;
			else { st[k].value = -1; st[k].symbol = ranges[k].start.it.e.p; }
			if (ranges[k].stop.null) flags |= 2;
			else if (ranges[k].stop.it.is_int) sp[k].value = ranges[k].stop.it.v;
			else { sp[k].value = -1; sp[k].symbol = ranges[k].stop.it.e.p; }
			if (ranges[k].step == 0) raise(SK_E_VALUE, "slice(): the step cannot be zero");
			steps.push_back(ranges[k].step);
			omit.push_back(flags);
		}
		return apply("slice", { x }, { a_dims("start", st), a_dims("stop", sp), a_ints("step", steps), a_ints("omit", omit) });
	}

	Ref pad(const Ref &x, const std::vector<int64_t> &widths, const Opd &value)
	{
		return apply("pad", { x }, { a_ints("widths", widths), a_scalar("value", value) });
	}

	Ref update_slice(const Ref &x, const Ref &v, const Items &start)
	{
		std::vector<sk_dim> d = dims_of(start);
		return apply("update_slice", { x, v }, { a_dims("start", d) });
	}

	Ref full(const Items &shape, const Opd &value, int dt)
	{
		std::vector<sk_dim> d = dims_of(shape);
		return apply("full", {}, { a_dims("shape", d), a_scalar("value", value), a_dtype("dtype", dt) });
	}

	Ref arange(const Opd &start, const Opd &stop, const Opd &step, int dt)
	{
		return apply("arange", { start, stop, step }, { a_dtype("dtype", dt) });
	}
};

} // namespace bld
} // namespace sk
