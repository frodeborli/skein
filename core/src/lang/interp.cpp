// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang's reference interpreter: slow, plain and meant to be obviously correct, the oracle for a later lowering.
 *
 * It walks the checked tree over host tensors. The primitive computations (arithmetic, comparisons, exp, matmul, reductions, casts ...) are
 * libskein's reference backend, one operation at a time (an expression of constants evaluated eagerly). What is new is the language: foreach
 * (yield, keyed yields and their reductions, state, `&` write-back, sequential, merge), broadcasting, zip, records, function values and
 * `if` expressions. Data movement (elements, views, brackets, stacking yields, scatters) is plain C++ over bytes. Combining values by key
 * and through brackets (`x[i] += v`) is element by element in order, each operation computed in double (or 64-bit integers) and rounded
 * once to the dtype: the in-order result.
 *
 * Numbers are weak scalars, as in libskein: they take the dtype of the tensor they meet; alone, an integer is Int64, a float Float64, a
 * Bool Bool. Errors are build errors (what dtypes, shapes and the arguments decide) or run errors (what the data decides), with the file,
 * line and column of the node. */
#include "lang.h"
#include "../build.h"
#include "../core.h"
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cinttypes>
#include <cstring>
#include <functional>

namespace sk {
namespace lang {

namespace {

using bld::Builder;
using bld::Fail;
using bld::Opd;
using bld::Ref;

/* ---------------------------------------------------------------------------------------------------------------------------------
 * tensors on the host
 * --------------------------------------------------------------------------------------------------------------------------------- */

int64_t numel(const std::vector<int64_t> &s) { int64_t n = 1; for (int64_t d : s) n *= d; return n; }

struct Ten {
	int dt = SK_FLOAT32;
	std::vector<int64_t> shape;
	std::shared_ptr<const std::vector<uint8_t>> buf;
	int64_t n() const { return numel(shape); }
	const uint8_t *data() const { return buf->data(); }
};

sk_dtype_info info(int dt) { sk_dtype_info i; memset(&i, 0, sizeof i); sk_dtype_describe((sk_dtype)dt, &i); return i; }
size_t esize(int dt) { return info(dt).size; }
bool is_float(int dt) { return info(dt).kind == SK_KIND_FLOAT; }
bool is_int(int dt) { sk_dtype_kind k = info(dt).kind; return k == SK_KIND_INT || k == SK_KIND_UINT; }
bool is_uint(int dt) { return info(dt).kind == SK_KIND_UINT; }

Ten make(int dt, const std::vector<int64_t> &shape)
{
	Ten t;
	t.dt = dt; t.shape = shape;
	t.buf = std::make_shared<std::vector<uint8_t>>((size_t)(t.n() * (int64_t)esize(dt)), (uint8_t)0);
	return t;
}
uint8_t *wdata(Ten &t) { return const_cast<uint8_t *>(t.buf->data()); }

/* one element as double / int64 (unsigned: its bits), and back (rounded once to the dtype) */
double getd(const Ten &t, int64_t i) { double d; sk_convert((sk_dtype)t.dt, t.data() + i * esize(t.dt), 1, SK_FLOAT64, &d, 1, 1); return d; }
int64_t geti(const Ten &t, int64_t i)
{
	if (is_uint(t.dt)) { uint64_t u; sk_convert((sk_dtype)t.dt, t.data() + i * esize(t.dt), 1, SK_UINT64, &u, 1, 1); return (int64_t)u; }
	int64_t v; sk_convert((sk_dtype)t.dt, t.data() + i * esize(t.dt), 1, SK_INT64, &v, 1, 1); return v;
}
void setd(Ten &t, int64_t i, double d) { sk_convert(SK_FLOAT64, &d, 1, (sk_dtype)t.dt, wdata(t) + i * esize(t.dt), 1, 1); }
void seti(Ten &t, int64_t i, int64_t v)
{
	if (is_uint(t.dt)) { uint64_t u = (uint64_t)v; sk_convert(SK_UINT64, &u, 1, (sk_dtype)t.dt, wdata(t) + i * esize(t.dt), 1, 1); return; }
	sk_convert(SK_INT64, &v, 1, (sk_dtype)t.dt, wdata(t) + i * esize(t.dt), 1, 1);
}

/* the elements of t at the flat positions off (a tensor of Int64 with the result's shape) */
Ten gather(const Ten &t, const Ten &off)
{
	Ten r = make(t.dt, off.shape);
	size_t es = esize(t.dt);
	const int64_t *o = (const int64_t *)off.data();
	for (int64_t k = 0; k < off.n(); k++) memcpy(wdata(r) + k * es, t.data() + o[k] * es, es);
	return r;
}

Ten iota(const std::vector<int64_t> &shape)
{
	Ten r = make(SK_INT64, shape);
	int64_t *o = (int64_t *)wdata(r);
	for (int64_t k = 0; k < r.n(); k++) o[k] = k;
	return r;
}

std::vector<int64_t> strides_of(const std::vector<int64_t> &s)
{
	std::vector<int64_t> st(s.size(), 1);
	for (size_t a = s.size(); a-- > 1;) st[a - 1] = st[a] * s[a];
	return st;
}

/* positions along one axis: the axis keeps its place with pos.size() entries */
Ten take_axis(const Ten &t, size_t axis, const std::vector<int64_t> &pos)
{
	std::vector<int64_t> shape = t.shape;
	shape[axis] = (int64_t)pos.size();
	Ten r = make(t.dt, shape);
	size_t es = esize(t.dt);
	int64_t outer = 1, inner = 1;
	for (size_t a = 0; a < axis; a++) outer *= t.shape[a];
	for (size_t a = axis + 1; a < t.shape.size(); a++) inner *= t.shape[a];
	for (int64_t o = 0; o < outer; o++)
		for (size_t p = 0; p < pos.size(); p++)
			memcpy(wdata(r) + ((o * (int64_t)pos.size() + (int64_t)p) * inner) * es, t.data() + ((o * t.shape[axis] + pos[p]) * inner) * es, (size_t)inner * es);
	return r;
}

/* element i along the first axis (the axis removed) */
Ten element(const Ten &t, int64_t i)
{
	Ten r;
	r.dt = t.dt;
	r.shape.assign(t.shape.begin() + 1, t.shape.end());
	size_t bytes = (size_t)r.n() * esize(t.dt);
	r.buf = std::make_shared<std::vector<uint8_t>>(t.data() + (size_t)i * bytes, t.data() + (size_t)(i + 1) * bytes);
	return r;
}

Ten stack(const std::vector<Ten> &parts, int dt, const std::vector<int64_t> &eshape)
{
	std::vector<int64_t> shape{ (int64_t)parts.size() };
	shape.insert(shape.end(), eshape.begin(), eshape.end());
	Ten r = make(dt, shape);
	size_t bytes = (size_t)numel(eshape) * esize(dt);
	for (size_t k = 0; k < parts.size(); k++) memcpy(wdata(r) + k * bytes, parts[k].data(), bytes);
	return r;
}

std::string shape_str(const std::vector<int64_t> &s)
{
	std::string o = "[";
	for (size_t i = 0; i < s.size(); i++) o += (i ? ", " : "") + std::to_string(s[i]);
	return o + "]";
}

const char *dt_short(int dt)
{
	switch (dt) {
	case SK_BOOL: return "bool"; case SK_INT8: return "i8"; case SK_INT16: return "i16"; case SK_INT32: return "i32"; case SK_INT64: return "i64";
	case SK_UINT8: return "u8"; case SK_UINT16: return "u16"; case SK_UINT32: return "u32"; case SK_UINT64: return "u64";
	case SK_FLOAT16: return "f16"; case SK_FLOAT32: return "f32"; case SK_FLOAT64: return "f64"; case SK_BFLOAT16: return "bf16";
	default: return sk_dtype_name((sk_dtype)dt);
	}
}
int dt_of_name(const std::string &n)
{
	static const std::map<std::string, int> m = { { "bool", SK_BOOL }, { "i8", SK_INT8 }, { "i16", SK_INT16 }, { "i32", SK_INT32 }, { "i64", SK_INT64 },
		{ "u8", SK_UINT8 }, { "u16", SK_UINT16 }, { "u32", SK_UINT32 }, { "u64", SK_UINT64 }, { "f16", SK_FLOAT16 }, { "f32", SK_FLOAT32 },
		{ "f64", SK_FLOAT64 }, { "bf16", SK_BFLOAT16 } };
	auto it = m.find(n);
	return it == m.end() ? -1 : it->second;
}

/* ---------------------------------------------------------------------------------------------------------------------------------
 * values
 * --------------------------------------------------------------------------------------------------------------------------------- */

struct Value;
struct Closure;
struct KeyedItem;

struct Value {
	enum T { Void, Num, Boolw, Tensor, Str, Arr, Rec, Fn, Keyed, Zip, DType } t = Void;
	bool isint = false;
	int64_t i = 0;
	double d = 0;
	bool b = false;
	Ten ten;
	std::string str;
	int dt = -1;
	std::shared_ptr<const std::vector<Value>> arr;                               /* Arr, Zip */
	std::shared_ptr<const std::vector<std::pair<std::string, Value>>> rec;       /* Rec */
	std::shared_ptr<const Closure> fn;
	std::shared_ptr<const std::vector<KeyedItem>> keyed;

	static Value num_i(int64_t v) { Value x; x.t = Num; x.isint = true; x.i = v; x.d = (double)v; return x; }
	static Value num_d(double v) { Value x; x.t = Num; x.d = v; return x; }
	static Value boolean(bool v) { Value x; x.t = Boolw; x.b = v; return x; }
	static Value tensor(const Ten &t) { Value x; x.t = Tensor; x.ten = t; return x; }
	static Value array(std::vector<Value> v) { Value x; x.t = Arr; x.arr = std::make_shared<const std::vector<Value>>(std::move(v)); return x; }
	static Value record(std::vector<std::pair<std::string, Value>> v) { Value x; x.t = Rec; x.rec = std::make_shared<const std::vector<std::pair<std::string, Value>>>(std::move(v)); return x; }
	bool weak() const { return t == Num || t == Boolw; }
};

struct KeyedItem { int64_t key; Value v; Node *at; };

struct Closure {
	Node *def = nullptr;          /* a func or lambda node */
	std::string builtin;          /* or a standard-library function */
	std::map<std::string, Value> captured;
};

const char *kind_name(const Value &v)
{
	switch (v.t) {
	case Value::Void: return "no value"; case Value::Num: return "a number"; case Value::Boolw: return "a bool"; case Value::Tensor: return "a tensor";
	case Value::Str: return "a string"; case Value::Arr: return "an array"; case Value::Rec: return "a record"; case Value::Fn: return "a function";
	case Value::Keyed: return "keyed yields"; case Value::Zip: return "a zip"; case Value::DType: return "a dtype";
	}
	return "?";
}

std::string describe(const Value &v)
{
	if (v.t == Value::Tensor) return std::string(dt_short(v.ten.dt)) + shape_str(v.ten.shape);
	if (v.t == Value::Num) { char b[64]; if (v.isint) snprintf(b, sizeof b, "%" PRId64, v.i); else snprintf(b, sizeof b, "%.17g", v.d); return b; }
	return kind_name(v);
}

/* ---------------------------------------------------------------------------------------------------------------------------------
 * the interpreter
 * --------------------------------------------------------------------------------------------------------------------------------- */

struct Env {
	File *file = nullptr;
	std::vector<std::map<std::string, Value>> scopes;
	Value *find(const std::string &n)
	{
		for (size_t i = scopes.size(); i-- > 0;) { auto it = scopes[i].find(n); if (it != scopes[i].end()) return &it->second; }
		return nullptr;
	}
};

struct DLHold {
	DLManagedTensorVersioned t;
	std::vector<int64_t> shape;
	std::vector<uint8_t> data;
};
void dl_delete(DLManagedTensorVersioned *t) { delete (DLHold *)t->manager_ctx; }

struct Interp {
	Module &m;
	RunOptions opt;
	sk_context *ctx = nullptr;
	std::unique_ptr<Builder> B;
	uint64_t gen = 0;
	std::vector<Node *> active;                 /* the definitions being evaluated (recursion through function values) */
	std::vector<std::string> active_names;
	std::vector<int64_t> last_len;              /* LAST: the length of the axis being indexed */
	std::vector<int64_t> range_len;             /* x[a..b]: the length of x's first axis, from x.from(a) to its .first(b - a) */
	struct Collector { std::vector<Value> plain; std::vector<KeyedItem> keyed; };
	std::vector<Collector *> collectors;

	Interp(Module &mm, const RunOptions &o) : m(mm), opt(o)
	{
		if (sk_context_create(nullptr, &ctx) != SK_OK) throw Error{ { "error", "build", "", 0, 0, "cannot create a libskein context" } };
		B.reset(new Builder(ctx));
	}
	~Interp() { B.reset(); if (ctx) sk_context_release(ctx); }

	[[noreturn]] void fail(const char *phase, const Node *n, const std::string &msg)
	{
		Diag d;
		d.severity = "error"; d.phase = phase; d.file = n && n->file ? n->file->path : (m.main ? m.main->path : "");
		d.line = n ? n->line : 0; d.col = n ? n->col : 0; d.message = msg;
		throw Error{ d };
	}

	/* ---- the reference backend, one operation at a time ---- */

	Ref constant(const Ten &t)
	{
		DLHold *h = new DLHold;
		memset(&h->t, 0, sizeof h->t);
		h->shape = t.shape;
		h->data.assign(t.data(), t.data() + t.buf->size());
		if (h->data.empty()) h->data.resize(1);
		h->t.version.major = DLPACK_MAJOR_VERSION; h->t.version.minor = DLPACK_MINOR_VERSION;
		h->t.manager_ctx = h; h->t.deleter = dl_delete; h->t.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
		h->t.dl_tensor.data = h->data.data();
		h->t.dl_tensor.device.device_type = kDLCPU;
		h->t.dl_tensor.ndim = (int32_t)t.shape.size();
		sk_dtype_to_dlpack((sk_dtype)t.dt, &h->t.dl_tensor.dtype);
		h->t.dl_tensor.shape = h->shape.empty() ? nullptr : h->shape.data();
		sk_expr *e = nullptr;
		if (sk_constant(ctx, &h->t, &e) != SK_OK) { dl_delete(&h->t); bld::raise_last(); }
		return Ref(e);
	}

	Ten copy_out(const DLManagedTensorVersioned *dl)
	{
		Ten r;
		sk_dtype dt;
		if (sk_dtype_from_dlpack(dl->dl_tensor.dtype, &dt) != SK_OK) bld::raise(SK_E_INTERNAL, "a result of an unknown dtype");
		std::vector<int64_t> shape(dl->dl_tensor.shape, dl->dl_tensor.shape + dl->dl_tensor.ndim);
		r = make(dt, shape);
		size_t es = esize(dt);
		const uint8_t *src = (const uint8_t *)dl->dl_tensor.data + dl->dl_tensor.byte_offset;
		if (!dl->dl_tensor.strides) { memcpy(wdata(r), src, r.buf->size()); return r; }
		std::vector<int64_t> idx(shape.size(), 0);
		for (int64_t k = 0; k < r.n(); k++) {
			int64_t off = 0;
			for (size_t a = 0; a < shape.size(); a++) off += idx[a] * dl->dl_tensor.strides[a];
			memcpy(wdata(r) + k * es, src + off * (int64_t)es, es);
			for (size_t a = shape.size(); a-- > 0;) { if (++idx[a] < shape[a]) break; idx[a] = 0; }
		}
		return r;
	}

	Ten evaluate(const Ref &e)
	{
		const DLManagedTensorVersioned *dl = nullptr;
		if (sk_expr_eager(e.p, nullptr, 0, nullptr, ++gen, &dl) != SK_OK || !dl) bld::raise_last();
		return copy_out(dl);
	}

	/* a weak scalar as a 0-d tensor of its default dtype */
	Ten materialise(const Value &v)
	{
		if (v.t == Value::Boolw) { Ten t = make(SK_BOOL, {}); wdata(t)[0] = v.b; return t; }
		if (v.isint) { Ten t = make(SK_INT64, {}); memcpy(wdata(t), &v.i, 8); return t; }
		Ten t = make(SK_FLOAT64, {}); memcpy(wdata(t), &v.d, 8); return t;
	}
	Value weaken(const Ten &t)
	{
		if (t.dt == SK_BOOL) return Value::boolean(t.data()[0] != 0);
		if (is_int(t.dt)) return Value::num_i(geti(t, 0));
		return Value::num_d(getd(t, 0));
	}

	Opd opd(const Value &v, bool all_weak)
	{
		if (v.t == Value::Tensor) return Opd(constant(v.ten));
		if (all_weak) return Opd(constant(materialise(v)));
		if (v.t == Value::Boolw) return Opd(v.b);
		if (v.isint) return Opd(v.i);
		return Opd(v.d);
	}

	/* run one primitive: build(opd...) on the operands, evaluated on the reference backend. All operands weak: the result is weak. */
	Value prim(const Node *at, const std::vector<Value> &ops, const std::function<Ref(std::vector<Opd> &)> &build)
	{
		bool all_weak = true;
		for (const Value &v : ops) {
			if (v.t != Value::Tensor && !v.weak()) fail("build", at, std::string("expected a tensor or a number, got ") + kind_name(v));
			if (v.t == Value::Tensor) all_weak = false;
		}
		Ten r;
		try {
			std::vector<Opd> o;
			for (const Value &v : ops) o.push_back(opd(v, all_weak));
			Ref e = build(o);
			try { r = evaluate(e); }
			catch (Fail &f) { fail("run", at, f.msg); }
		} catch (Fail &f) { fail("build", at, f.msg); }
		if (all_weak && r.shape.empty()) return weaken(r);
		return Value::tensor(r);
	}
	Value prim1(const Node *at, const char *op, const Value &a) { return prim(at, { a }, [&](std::vector<Opd> &o) { return B->un(op, o[0]); }); }
	Value prim2(const Node *at, const char *op, const Value &a, const Value &b) { return prim(at, { a, b }, [&](std::vector<Opd> &o) { return B->bin(op, o[0], o[1]); }); }

	/* a float-only function of a weak integer: the integer as a float */
	Value floatish(const Value &v) { return v.t == Value::Num && v.isint ? Value::num_d((double)v.i) : v; }

	Value need_tensor(const Node *at, const Value &v, const char *what)
	{
		if (v.t == Value::Tensor) return v;
		if (v.weak()) return Value::tensor(materialise(v));
		fail("build", at, std::string(what) + " needs a tensor, got " + kind_name(v));
	}

	/* ---- native element-wise helpers ---- */

	Value not_(const Node *at, const Value &v)
	{
		if (v.t == Value::Boolw) return Value::boolean(!v.b);
		if (v.t != Value::Tensor || v.ten.dt != SK_BOOL) fail("build", at, "! needs a Bool, got " + describe(v));
		Ten r = make(SK_BOOL, v.ten.shape);
		for (int64_t k = 0; k < r.n(); k++) wdata(r)[k] = !v.ten.data()[k];
		return Value::tensor(r);
	}
	Value bitnot(const Node *at, const Value &v)
	{
		if (v.t == Value::Boolw) return Value::boolean(!v.b);
		if (v.t == Value::Num && v.isint) return Value::num_i(~v.i);
		if (v.t != Value::Tensor || (!is_int(v.ten.dt) && v.ten.dt != SK_BOOL)) fail("build", at, "~ needs integers or bools, got " + describe(v));
		Ten r = make(v.ten.dt, v.ten.shape);
		if (v.ten.dt == SK_BOOL) for (int64_t k = 0; k < r.n(); k++) wdata(r)[k] = !v.ten.data()[k];
		else for (size_t k = 0; k < v.ten.buf->size(); k++) wdata(r)[k] = (uint8_t)~v.ten.data()[k];
		return Value::tensor(r);
	}
	/* floor, ceil, round (half to even), trunc: exact in double */
	Value rounding(const Node *at, const Value &v, int mode)
	{
		auto f = [mode](double x) {
			switch (mode) {
			case 0: return std::floor(x);
			case 1: return std::ceil(x);
			case 2: { int old = fegetround(); fesetround(FE_TONEAREST); double r = std::nearbyint(x); fesetround(old); return r; }
			default: return std::trunc(x);
			}
		};
		if (v.t == Value::Num) return v.isint ? v : Value::num_d(f(v.d));
		if (v.t != Value::Tensor) fail("build", at, std::string("expected a number or a tensor, got ") + kind_name(v));
		if (!is_float(v.ten.dt)) return v;
		Ten r = make(v.ten.dt, v.ten.shape);
		for (int64_t k = 0; k < r.n(); k++) setd(r, k, f(getd(v.ten, k)));
		return Value::tensor(r);
	}

	/* ---- binary operators ---- */

	Value binop(const Node *at, const std::string &op, const Value &a, const Value &b)
	{
		if (a.t == Value::Str || b.t == Value::Str) {
			if (a.t == Value::Str && b.t == Value::Str && (op == "==" || op == "!=")) return Value::boolean((a.str == b.str) == (op == "=="));
			fail("build", at, "strings support only == and !=, got " + describe(a) + " " + op + " " + describe(b));
		}
		if (a.t == Value::DType || b.t == Value::DType) {
			if (a.t == b.t && (op == "==" || op == "!=")) return Value::boolean((a.dt == b.dt) == (op == "=="));
			fail("build", at, "dtypes support only == and !=");
		}
		static const std::map<std::string, const char *> simple = {
			{ "+", "add" }, { "-", "sub" }, { "*", "mul" }, { "/", "div" }, { "%", "fmod" }, { "**", "pow" }, { "@", "matmul" },
			{ "&", "bitwise_and" }, { "|", "bitwise_or" }, { "^", "bitwise_xor" }, { "<<", "bitwise_left_shift" }, { ">>", "bitwise_right_shift" },
			{ "==", "equal" }, { "max", "maximum" },
		};
		auto it = simple.find(op);
		if (it != simple.end()) {
			if (op == "@" && (a.t != Value::Tensor || b.t != Value::Tensor)) fail("build", at, "@ needs two tensors, got " + describe(a) + " @ " + describe(b));
			return prim2(at, it->second, a, b);
		}
		if (op == "!=") return not_(at, prim2(at, "equal", a, b));
		if (op == "<") return prim2(at, "less", a, b);
		if (op == ">") return prim2(at, "less", b, a);
		if (op == "<=") return prim(at, { a, b }, [&](std::vector<Opd> &o) { return B->bin("bitwise_or", B->less(o[0], o[1]), B->equal(o[0], o[1])); });
		if (op == ">=") return prim(at, { a, b }, [&](std::vector<Opd> &o) { return B->bin("bitwise_or", B->less(o[1], o[0]), B->equal(o[0], o[1])); });
		if (op == "min") {
			bool flt = (a.t == Value::Tensor && is_float(a.ten.dt)) || (b.t == Value::Tensor && is_float(b.ten.dt)) || (a.t == Value::Num && !a.isint) || (b.t == Value::Num && !b.isint);
			if (flt) return prim(at, { a, b }, [&](std::vector<Opd> &o) { return B->un("neg", B->maximum(B->un("neg", o[0]), B->un("neg", o[1]))); });
			return prim(at, { a, b }, [&](std::vector<Opd> &o) { return B->where(B->less(o[1], o[0]), o[1], o[0]); });
		}
		if (op == "&&" || op == "||") {
			auto isbool = [](const Value &v) { return v.t == Value::Boolw || (v.t == Value::Tensor && v.ten.dt == SK_BOOL); };
			if (!isbool(a) || !isbool(b)) fail("build", at, op + " needs Bool operands, got " + describe(a) + " and " + describe(b));
			return prim2(at, op == "&&" ? "bitwise_and" : "bitwise_or", a, b);
		}
		fail("build", at, "unknown operator " + op);
	}

	/* ---- scalar combining (keyed reductions, x[i] op= v): in double or 64-bit integers, rounded once ---- */

	void combine(const Node *at, Ten &t, int64_t k, const std::string &op, const Ten &v, int64_t vk)
	{
		if (is_float(t.dt)) {
			double a = getd(t, k), b = is_float(v.dt) ? getd(v, vk) : (double)geti(v, vk), r;
			if (op == "+") r = a + b; else if (op == "-") r = a - b; else if (op == "*") r = a * b; else if (op == "/") r = a / b;
			else if (op == "%") r = std::fmod(a, b); else if (op == "**") r = std::pow(a, b);
			else if (op == "max") r = std::isnan(a) || std::isnan(b) ? NAN : std::max(a, b);
			else if (op == "min") r = std::isnan(a) || std::isnan(b) ? NAN : std::min(a, b);
			else if (op == "=") r = b;
			else fail("build", at, "the operator " + op + "= is not defined for " + std::string(dt_short(t.dt)));
			setd(t, k, r);
			return;
		}
		int64_t a = geti(t, k), b = geti(v, vk), r;
		uint64_t ua = (uint64_t)a, ub = (uint64_t)b;
		if (op == "+") r = (int64_t)(ua + ub); else if (op == "-") r = (int64_t)(ua - ub); else if (op == "*") r = (int64_t)(ua * ub);
		else if (op == "%") { if (b == 0) fail("run", at, SK_MSG_MODULO_BY_ZERO); r = (b == -1) ? 0 : a % b; }
		else if (op == "&") r = a & b; else if (op == "|") r = a | b; else if (op == "^") r = a ^ b;
		else if (op == "<<" || op == ">>") { if (b < 0) fail("run", at, SK_MSG_NEGATIVE_SHIFT); r = b >= 64 ? (op == "<<" || a >= 0 ? 0 : -1) : op == "<<" ? (int64_t)(ua << b) : a >> b; }
		else if (op == "max") r = is_uint(t.dt) ? (int64_t)std::max(ua, ub) : std::max(a, b);
		else if (op == "min") r = is_uint(t.dt) ? (int64_t)std::min(ua, ub) : std::min(a, b);
		else if (op == "=") r = b;
		else fail("build", at, "the operator " + op + "= is not defined for " + std::string(dt_short(t.dt)) + " elements in place (its result would not be " + dt_short(t.dt) + ")");
		seti(t, k, r);
	}

	/* v converted (a weak scalar) or checked (a tensor) to dtype dt and broadcast to shape */
	Ten conform(const Node *at, const Value &v, int dt, const std::vector<int64_t> &shape, const std::string &what)
	{
		Ten t;
		if (v.weak()) {
			t = make(dt, {});
			if (v.t == Value::Boolw) seti(t, 0, v.b);
			else if (v.isint) seti(t, 0, v.i);
			else { if (!is_float(dt)) fail("build", at, what + ": the float " + describe(v) + " into " + dt_short(dt) + " elements (conversion is explicit: " + dt_short(dt) + "(...))"); setd(t, 0, v.d); }
		} else if (v.t == Value::Tensor) {
			if (v.ten.dt != dt) fail("build", at, what + ": a " + describe(v) + " into " + dt_short(dt) + " elements (conversion is explicit: " + dt_short(dt) + "(...))");
			t = v.ten;
		} else fail("build", at, what + ": " + kind_name(v) + " is not a tensor");
		if (t.shape == shape) return t;
		try {
			std::vector<sk_dim> d(shape.size());
			for (size_t a = 0; a < shape.size(); a++) { memset(&d[a], 0, sizeof d[a]); d[a].value = shape[a]; }
			Ref e = B->apply("broadcast_to", { Opd(constant(t)) }, { Builder::a_dims("shape", d) });
			return evaluate(e);
		} catch (Fail &) {
			fail("build", at, what + ": a value of shape " + shape_str(t.shape) + " does not broadcast to " + shape_str(shape));
		}
	}

	/* ---- names ---- */

	Node *user_func(File *f, const std::string &name)
	{
		auto it = f->funcs.find(name);
		if (it != f->funcs.end()) return it->second;
		auto im = f->imported.find(name);
		return im != f->imported.end() ? im->second.first : nullptr;
	}

	Value fn_value(Node *def) { Value v; v.t = Value::Fn; auto c = std::make_shared<Closure>(); c->def = def; v.fn = c; return v; }
	Value builtin_value(const std::string &name) { Value v; v.t = Value::Fn; auto c = std::make_shared<Closure>(); c->builtin = name; v.fn = c; return v; }

	Value name(Node *n, Env &env)
	{
		if (Value *v = env.find(n->s)) return *v;
		if (Node *fn = user_func(env.file, n->s)) return fn_value(fn);
		const std::string &s = n->s;
		if (s == "inf") return Value::num_d(INFINITY);
		if (s == "nan") return Value::num_d(NAN);
		if (s == "pi") return Value::num_d(M_PI);
		if (s == "e") return Value::num_d(M_E);
		if (is_dtype_name(s)) { Value v; v.t = Value::DType; v.dt = dt_of_name(s); return v; }
		if (is_builtin(s)) return builtin_value(s);
		fail("build", n, "unknown name '" + s + "'");
	}

	/* ---- annotations: they only check ---- */

	void check_type(const Node *ty, const Value &v, Env &env, std::map<std::string, int> &tvars, const std::string &what)
	{
		if (!ty) return;
		const std::string &dt = ty->s;
		if (!dt.empty()) {
			int have = v.t == Value::Tensor ? v.ten.dt : -1;
			std::string conv;
			bool ok;
			if (v.t == Value::Tensor || v.weak()) {
				bool weakf = v.t == Value::Num && !v.isint, weaki = v.t == Value::Num && v.isint, weakb = v.t == Value::Boolw;
				if (dt == "any") ok = true;
				else if (dt == "float") ok = have >= 0 ? is_float(have) : weakf || weaki;
				else if (dt == "int") ok = have >= 0 ? is_int(have) : weaki;
				else if (is_dtype_name(dt)) {
					int want = dt_of_name(dt);
					ok = have >= 0 ? have == want : (want == SK_BOOL ? weakb : is_float(want) ? (weakf || weaki) : weaki);
					conv = dt;
				} else {   /* a type variable */
					int k = have >= 0 ? have : -1;
					auto it = tvars.find(dt);
					if (k < 0) ok = true;
					else if (it == tvars.end()) { tvars[dt] = k; ok = true; }
					else ok = it->second == k;
				}
				if (!ok) fail("build", ty, what + " is " + describe(v) + ", but its annotation says " + dt + (conv.empty() ? std::string() : " (annotations only check; convert with " + conv + "(...))"));
			} else if (dt != "any") fail("build", ty, what + " is " + kind_name(v) + ", but its annotation says " + dt);
		}
		if (!ty->flag) return;
		if (v.t != Value::Tensor) fail("build", ty, what + " is " + kind_name(v) + ", but its annotation gives it a shape");
		const std::vector<int64_t> &s = v.ten.shape;
		const std::vector<std::string> &d = ty->strs;
		size_t dots = d.size();
		for (size_t i = 0; i < d.size(); i++) if (d[i] == "...") dots = i;
		size_t fixed = dots == d.size() ? d.size() : d.size() - 1;
		if (dots == d.size() ? s.size() != fixed : s.size() < fixed)
			fail("build", ty, what + " has shape " + shape_str(s) + ", but its annotation has " + std::to_string(fixed) + (dots == d.size() ? "" : " or more") + " dimensions");
		for (size_t i = 0; i < d.size(); i++) {
			if (i == dots || d[i] == "?") continue;
			size_t axis = i < dots ? i : s.size() - (d.size() - i);
			int64_t size = s[axis];
			if (isdigit((unsigned char)d[i][0])) {
				if (std::stoll(d[i]) != size) fail("build", ty, what + " has shape " + shape_str(s) + ": dimension " + std::to_string(axis) + " is " + std::to_string(size) + ", the annotation says " + d[i]);
				continue;
			}
			Value *have = env.find(d[i]);
			if (have) {
				if (!(have->t == Value::Num && have->isint)) fail("build", ty, "the dimension name '" + d[i] + "' is a variable that is not a size");
				if (have->i != size) fail("build", ty, "dimension '" + d[i] + "' is " + std::to_string(have->i) + " and " + std::to_string(size) + " (" + what + " has shape " + shape_str(s) + ")");
			} else env.scopes.back()[d[i]] = Value::num_i(size);
		}
	}

	/* a binding: a name or a destructuring list */
	void bind(Node *n, const Node *ty, const Value &v, Env &env, std::map<std::string, int> &tvars, const char *what)
	{
		if (n->binds.empty()) {
			check_type(ty, v, env, tvars, std::string(what) + " '" + n->s + "'");
			env.scopes.back()[n->s] = v;
			return;
		}
		std::vector<Value> parts = destructure(n, v, n->binds.size());
		for (size_t i = 0; i < parts.size(); i++) {
			Node *b = n->binds[i];
			check_type(b->y, parts[i], env, tvars, std::string(what) + " '" + b->s + "'");
			env.scopes.back()[b->s] = parts[i];
		}
	}

	std::vector<Value> destructure(const Node *at, const Value &v, size_t k)
	{
		std::vector<Value> out;
		if (v.t == Value::Arr) out = *v.arr;
		else if (v.t == Value::Tensor && !v.ten.shape.empty()) for (int64_t i = 0; i < v.ten.shape[0]; i++) out.push_back(Value::tensor(element(v.ten, i)));
		else fail("build", at, std::string("cannot destructure ") + describe(v) + " into " + std::to_string(k) + " names");
		if (out.size() != k) fail("build", at, "cannot destructure " + std::to_string(out.size()) + " values (" + describe(v) + ") into " + std::to_string(k) + " names");
		return out;
	}

	/* ---- calls ---- */

	struct Args { std::vector<Value> pos; std::vector<std::pair<std::string, Value>> named; };

	Args args(Node *call, Env &env, const std::vector<Node *> &list, const Value *first = nullptr)
	{
		Args a;
		if (first) a.pos.push_back(*first);
		for (Node *x : list) {
			if (x->k == K::NamedArg) a.named.push_back({ x->s, eval(x->x, env) });
			else {
				if (!a.named.empty()) fail("build", x, "a positional argument after a named one");
				a.pos.push_back(eval(x, env));
			}
		}
		(void)call;
		return a;
	}

	Value call_value(Node *at, const Value &f, Args &a)
	{
		if (f.t != Value::Fn) fail("build", at, std::string("cannot call ") + kind_name(f));
		if (!f.fn->builtin.empty()) return builtin(at, f.fn->builtin, a);
		return call_def(at, f.fn->def, &f.fn->captured, a);
	}

	std::string def_name(const Node *d) { return d->k == K::Func ? d->s : "the lambda at " + d->file->path + ":" + std::to_string(d->line) + ":" + std::to_string(d->col); }

	Value call_def(Node *at, Node *def, const std::map<std::string, Value> *captured, Args &a)
	{
		for (size_t i = 0; i < active.size(); i++) {
			if (active[i] != def) continue;
			std::string path;
			for (size_t j = i; j < active.size(); j++) path += active_names[j] + " -> ";
			path += def_name(def);
			fail("build", at, "recursion through function values: " + path + " (a definition entered while it is already active; this also rejects some programs that would end, such as twice(twice(inc)))");
		}
		Env env;
		env.file = def->file;
		if (captured && !captured->empty()) env.scopes.push_back(*captured);
		env.scopes.emplace_back();
		const std::vector<Node *> &params = def->v;
		if (a.pos.size() > params.size()) fail("build", at, def_name(def) + " takes " + std::to_string(params.size()) + " arguments, got " + std::to_string(a.pos.size()));
		std::vector<const Value *> given(params.size(), nullptr);
		for (size_t i = 0; i < a.pos.size(); i++) given[i] = &a.pos[i];
		for (auto &na : a.named) {
			size_t k = params.size();
			for (size_t i = 0; i < params.size(); i++) if (params[i]->binds.empty() && params[i]->s == na.first) k = i;
			if (k == params.size()) fail("build", at, def_name(def) + " has no parameter '" + na.first + "'");
			if (given[k]) fail("build", at, "the parameter '" + na.first + "' is given twice");
			given[k] = &na.second;
		}
		std::map<std::string, int> tvars;
		std::vector<Value> defaults(params.size());
		for (size_t i = 0; i < params.size(); i++) {
			if (!given[i]) {
				if (!params[i]->z) fail("build", at, def_name(def) + ": no value for the parameter '" + (params[i]->binds.empty() ? params[i]->s : std::string("[...]")) + "'");
				Env denv;
				denv.file = def->file;
				denv.scopes.emplace_back();
				defaults[i] = eval(params[i]->z, denv);
				given[i] = &defaults[i];
			}
			bind(params[i], params[i]->y, *given[i], env, tvars, "the argument");
		}
		active.push_back(def);
		active_names.push_back(def_name(def));
		std::vector<Collector *> saved;
		saved.swap(collectors);   /* a function's own loops collect their own yields */
		Value r;
		try { r = eval(def->x, env); }
		catch (...) { collectors.swap(saved); active.pop_back(); active_names.pop_back(); throw; }
		collectors.swap(saved);
		active.pop_back();
		active_names.pop_back();
		return r;
	}

	Value call_named(Node *at, Env &env, const std::string &fname, Args &a)
	{
		if (Node *fn = user_func(env.file, fname)) return call_def(at, fn, nullptr, a);
		if (is_builtin(fname)) return builtin(at, fname, a);
		fail("build", at, "unknown function '" + fname + "'");
	}

	/* a method's arguments; x[a..b] (desugared into from and first, marked "range"): LAST in a and b is x's last position */
	Args method_args(Node *n, Env &env, const Value &recv)
	{
		if (n->s2 != "range") return args(n, env, n->v, &recv);
		int64_t len;
		if (n->s == "from") {
			len = recv.t == Value::Tensor && !recv.ten.shape.empty() ? recv.ten.shape[0] : 0;
			range_len.push_back(len);
		} else { len = range_len.back(); range_len.pop_back(); }
		last_len.push_back(len);
		Args a;
		try { a = args(n, env, n->v, &recv); } catch (...) { last_len.pop_back(); throw; }
		last_len.pop_back();
		return a;
	}
	Value method(Node *n, Env &env, Args &a) { return n->s2 == "range" ? builtin(n, n->s, a) : call_named(n, env, n->s, a); }

	/* ---- the standard library ---- */

	const Value *named(Args &a, const char *n)
	{
		for (auto &p : a.named) if (p.first == n) return &p.second;
		return nullptr;
	}
	void only(Node *at, const std::string &f, Args &a, size_t npos_min, size_t npos_max, std::initializer_list<const char *> names)
	{
		if (a.pos.size() < npos_min || a.pos.size() > npos_max)
			fail("build", at, f + "() takes " + (npos_min == npos_max ? std::to_string(npos_min) : std::to_string(npos_min) + " to " + std::to_string(npos_max)) + " positional arguments, got " + std::to_string(a.pos.size()));
		for (auto &p : a.named) {
			bool ok = false;
			for (const char *n : names) if (p.first == n) ok = true;
			if (!ok) fail("build", at, f + "() has no argument '" + p.first + "'");
		}
	}
	int64_t int_arg(Node *at, const Value &v, const std::string &what)
	{
		if (v.t == Value::Num && v.isint) return v.i;
		if (v.t == Value::Tensor && v.ten.shape.empty() && is_int(v.ten.dt)) return geti(v.ten, 0);
		fail("build", at, what + " must be an integer, got " + describe(v));
	}
	std::vector<int64_t> shape_arg(Node *at, const Value &v, const std::string &what)
	{
		std::vector<int64_t> s;
		if (v.t == Value::Arr) for (const Value &x : *v.arr) s.push_back(int_arg(at, x, what));
		else if (v.t == Value::Tensor && v.ten.shape.size() == 1 && is_int(v.ten.dt)) for (int64_t i = 0; i < v.ten.n(); i++) s.push_back(geti(v.ten, i));
		else fail("build", at, what + " must be an array of sizes, got " + describe(v));
		for (int64_t d : s) if (d < 0) fail("build", at, what + ": a negative size " + std::to_string(d));
		return s;
	}
	int64_t axis_arg(Node *at, Args &a, size_t ndim, int64_t def)
	{
		const Value *v = named(a, "axis");
		int64_t ax = v ? int_arg(at, *v, "axis") : def;
		if (ax < -(int64_t)ndim || ax >= (int64_t)ndim) fail("build", at, "axis " + std::to_string(ax) + " is out of range for a tensor of " + std::to_string(ndim) + " dimensions");
		return ax < 0 ? ax + (int64_t)ndim : ax;
	}
	Ten ten_arg(Node *at, const Value &v, const std::string &f)
	{
		if (v.t == Value::Tensor) return v.ten;
		if (v.weak()) return materialise(v);
		fail("build", at, f + "() needs a tensor, got " + kind_name(v));
	}

	/* a nested array of numbers as a tensor of dtype dt */
	void flatten(Node *at, const Value &v, std::vector<int64_t> &shape, size_t depth, std::vector<Value> &out)
	{
		if (v.t == Value::Arr) {
			if (depth == shape.size()) shape.push_back((int64_t)v.arr->size());
			else if (shape[depth] != (int64_t)v.arr->size()) fail("build", at, "the array is not rectangular");
			for (const Value &x : *v.arr) flatten(at, x, shape, depth + 1, out);
			return;
		}
		if (depth != shape.size()) fail("build", at, "the array is not rectangular");
		if (!v.weak()) fail("build", at, std::string("an array to convert may hold only numbers and bools, not ") + kind_name(v));
		out.push_back(v);
	}

	Value convert(Node *at, const Value &v, int dt)
	{
		if (v.t == Value::Tensor) return prim(at, { v }, [&](std::vector<Opd> &o) { return B->cast(o[0], dt); });
		if (v.weak() || v.t == Value::Arr) {
			std::vector<int64_t> shape;
			std::vector<Value> items;
			if (v.t == Value::Arr) {
				flatten(at, v, shape, 0, items);
				if (v.arr->empty()) shape = { 0 };
			} else items.push_back(v);
			Ten r = make(dt, shape);
			for (size_t k = 0; k < items.size(); k++) {
				const Value &x = items[k];
				if (x.t == Value::Boolw) seti(r, (int64_t)k, x.b);
				else if (x.isint && !is_float(dt)) seti(r, (int64_t)k, x.i);
				else if (is_float(dt)) setd(r, (int64_t)k, x.isint ? (double)x.i : x.d);
				else {   /* float to integer: truncate toward zero, NaN and infinities 0, wrap (ext-buffers') */
					Ten f = make(SK_FLOAT64, {});
					setd(f, 0, x.d);
					Value c = prim(at, { Value::tensor(f) }, [&](std::vector<Opd> &o) { return B->cast(o[0], dt); });
					memcpy(wdata(r) + k * esize(dt), c.ten.data(), esize(dt));
				}
			}
			return Value::tensor(r);
		}
		fail("build", at, std::string("cannot convert ") + kind_name(v) + " to " + dt_short(dt));
	}

	Value reduce(Node *at, const std::string &f, Args &a)
	{
		Value x = a.pos[0];
		if (x.t == Value::Keyed) return keyed_reduce(at, f, x, a);
		if (f == "put") fail("build", at, "put(n) combines keyed yields (foreach (...) { yield k => v; }.put(n))");
		only(at, f, a, 1, 2, { "axis", "keepdims" });
		if (a.pos.size() == 2) {
			if (f == "max" || f == "min") fail("build", at, f + "() is a reduction of one tensor (and axis:, keepdims:); the element-wise " + f + " of two values is " + (f == "max" ? "maximum" : "minimum") + "(a, b)");
			fail("build", at, f + "() takes one tensor (and axis:, keepdims:)");
		}
		bool weak = x.weak();
		Ten t = ten_arg(at, x, f);
		std::vector<int64_t> axes;
		const Value *av = named(a, "axis");
		if (av) {
			if (av->t == Value::Arr) for (const Value &e : *av->arr) axes.push_back(int_arg(at, e, "axis"));
			else axes.push_back(int_arg(at, *av, "axis"));
			for (int64_t &ax : axes) {
				if (ax < -(int64_t)t.shape.size() || ax >= (int64_t)t.shape.size()) fail("build", at, "axis " + std::to_string(ax) + " is out of range for " + describe(x));
				if (ax < 0) ax += (int64_t)t.shape.size();
			}
		} else for (size_t i = 0; i < t.shape.size(); i++) axes.push_back((int64_t)i);
		const Value *kv = named(a, "keepdims");
		bool keep = false;
		if (kv) { if (kv->t != Value::Boolw) fail("build", at, "keepdims must be true or false"); keep = kv->b; }
		int64_t count = 1;
		for (int64_t ax : axes) count *= t.shape[(size_t)ax];
		if ((f == "max" || f == "min") && count == 0) fail("run", at, f + "() of no elements");
		Value r;
		Value tv = Value::tensor(t);
		if (f == "sum" || f == "mean") {
			r = prim(at, { tv }, [&](std::vector<Opd> &o) { return B->sum(o[0].e, axes, keep); });
			if (f == "mean") r = binop(at, "/", r, Value::num_i(count));
		} else if (f == "max") {
			if (t.dt == SK_BOOL) r = prim(at, { tv }, [&](std::vector<Opd> &o) { return B->cast(B->reduce("max", B->cast(o[0], SK_INT8), &axes, keep), SK_BOOL); });
			else r = prim(at, { tv }, [&](std::vector<Opd> &o) { return B->reduce("max", o[0].e, &axes, keep); });
		} else {   /* min: max of the negation (floats), of the complement (integers) */
			if (is_float(t.dt)) r = prim(at, { tv }, [&](std::vector<Opd> &o) { return B->un("neg", B->reduce("max", B->un("neg", o[0]), &axes, keep)); });
			else if (t.dt == SK_BOOL) r = prim(at, { tv }, [&](std::vector<Opd> &o) { return B->cast(B->un("neg", B->reduce("max", B->un("neg", B->cast(o[0], SK_INT8)), &axes, keep)), SK_BOOL); });
			else r = bitnot(at, prim(at, { bitnot(at, tv) }, [&](std::vector<Opd> &o) { return B->reduce("max", o[0].e, &axes, keep); }));
		}
		if (weak && r.t == Value::Tensor && r.ten.shape.empty()) return weaken(r.ten);
		return r;
	}

	Value keyed_reduce(Node *at, const std::string &f, const Value &x, Args &a)
	{
		only(at, f, a, 2, 2, {});
		int64_t n = int_arg(at, a.pos[1], f + "(n)");
		if (n < 0) fail("run", at, f + "(n) with a negative n " + std::to_string(n));
		const std::vector<KeyedItem> &items = *x.keyed;
		/* the values' dtype and shape */
		int dt = -1;
		std::vector<int64_t> eshape;
		bool have_shape = false;
		int weakk = 0;
		for (const KeyedItem &it : items) {
			if (it.v.t == Value::Tensor) {
				if (dt >= 0 && dt != it.v.ten.dt) fail("build", it.at, std::string("keyed yields of different dtypes: ") + dt_short(dt) + " and " + dt_short(it.v.ten.dt));
				dt = it.v.ten.dt;
				if (have_shape && eshape != it.v.ten.shape) fail("build", it.at, "keyed yields of different shapes: " + shape_str(eshape) + " and " + shape_str(it.v.ten.shape));
				eshape = it.v.ten.shape; have_shape = true;
			} else if (it.v.weak()) weakk = std::max(weakk, it.v.t == Value::Boolw ? 1 : it.v.isint ? 2 : 3);
			else fail("build", it.at, std::string("a keyed yield of ") + kind_name(it.v) + ": only numbers and tensors are combined");
		}
		if (dt < 0) dt = weakk == 1 ? SK_BOOL : weakk == 3 ? SK_FLOAT64 : weakk == 2 ? SK_INT64 : SK_FLOAT64;
		std::vector<int64_t> shape{ n };
		shape.insert(shape.end(), eshape.begin(), eshape.end());
		Ten r = make(dt, shape);
		int64_t per = numel(eshape);
		if (f == "max" || f == "min") {
			for (int64_t k = 0; k < r.n(); k++) {
				if (is_float(dt)) setd(r, k, f == "max" ? -INFINITY : INFINITY);
				else if (dt == SK_BOOL) seti(r, k, f == "max" ? 0 : 1);
				else if (is_uint(dt)) seti(r, k, f == "max" ? 0 : -1);
				else { int bits = (int)info(dt).bits; int64_t lo = bits >= 64 ? INT64_MIN : -(int64_t(1) << (bits - 1)); seti(r, k, f == "max" ? lo : ~lo); }
			}
		}
		std::vector<char> seen((size_t)n, 0);
		for (const KeyedItem &it : items) {
			if (it.key < 0 || it.key >= n) fail("run", it.at, "the key " + std::to_string(it.key) + " is out of range for " + f + "(" + std::to_string(n) + ")");
			if (f == "put" && seen[(size_t)it.key]) fail("run", it.at, "put(" + std::to_string(n) + "): two values for the key " + std::to_string(it.key));
			seen[(size_t)it.key] = 1;
			Ten v = conform(it.at, it.v, dt, eshape, "a keyed yield");
			std::string op = f == "sum" ? "+" : f == "put" ? "=" : f;
			for (int64_t e = 0; e < per; e++) combine(it.at, r, it.key * per + e, op, v, e);
		}
		if (f == "put") for (int64_t k = 0; k < n; k++) if (!seen[(size_t)k]) fail("run", at, "put(" + std::to_string(n) + "): no value for the key " + std::to_string(k) + " (every position needs exactly one)");
		return Value::tensor(r);
	}

	/* views and selections along an axis */
	Value select(Node *at, const std::string &f, Args &a)
	{
		Value x = a.pos[0];
		if (x.t != Value::Tensor) fail("build", at, f + "() needs a tensor, got " + kind_name(x));
		const Ten &t = x.ten;
		if (t.shape.empty()) fail("build", at, f + "() of a 0-d tensor: it has no elements to select");
		auto count_arg = [&](const char *what) {
			if (a.pos.size() != 2) fail("build", at, f + "(" + what + ") takes one argument");
			int64_t n = int_arg(at, a.pos[1], f + "(" + what + ")");
			if (n < 0) fail("run", at, f + "(" + what + ") with a negative argument " + std::to_string(n));
			return n;
		};
		if (f == "firstElement" || f == "lastElement") {
			only(at, f, a, 1, 1, {});
			if (t.shape[0] == 0) fail("run", at, f + "() of an empty tensor: there is no element");
			return Value::tensor(element(t, f == "firstElement" ? 0 : t.shape[0] - 1));
		}
		only(at, f, a, 1, 2, { "axis" });
		size_t ax = (size_t)axis_arg(at, a, t.shape.size(), 0);
		int64_t len = t.shape[ax];
		std::vector<int64_t> pos;
		if (f == "first" || f == "last") {
			int64_t n = std::min(count_arg("n"), len);
			for (int64_t i = 0; i < n; i++) pos.push_back(f == "first" ? i : len - n + i);
		} else if (f == "from") {
			int64_t i0 = count_arg("i");
			for (int64_t i = i0; i < len; i++) pos.push_back(i);
		} else if (f == "reverse") {
			only(at, f, a, 1, 1, { "axis" });
			for (int64_t i = len; i-- > 0;) pos.push_back(i);
		} else if (f == "step") {
			int64_t k = count_arg("k");
			if (k == 0) fail("run", at, "step(0): the step must be at least 1");
			for (int64_t i = 0; i < len; i += k) pos.push_back(i);
		}
		return Value::tensor(take_axis(t, ax, pos));
	}

	Value builtin(Node *at, const std::string &f, Args &a)
	{
		static const std::map<std::string, const char *> unary = {
			{ "exp", "exp" }, { "log", "log" }, { "sqrt", "sqrt" }, { "sin", "sin" }, { "cos", "cos" }, { "tanh", "tanh" }, { "erf", "erf" }, { "sigmoid", "sigmoid" },
		};
		auto u = unary.find(f);
		if (u != unary.end()) { only(at, f, a, 1, 1, {}); return prim1(at, u->second, floatish(a.pos[0])); }
		if (f == "abs") {
			only(at, f, a, 1, 1, {});
			return prim(at, { a.pos[0] }, [&](std::vector<Opd> &o) { return B->where(B->less(o[0], Opd(0)), B->un("neg", o[0]), o[0]); });
		}
		if (f == "floor" || f == "ceil" || f == "round" || f == "trunc") { only(at, f, a, 1, 1, {}); return rounding(at, a.pos[0], f == "floor" ? 0 : f == "ceil" ? 1 : f == "round" ? 2 : 3); }
		if (f == "isNan") { only(at, f, a, 1, 1, {}); return not_(at, prim2(at, "equal", floatish(a.pos[0]), floatish(a.pos[0]))); }
		if (f == "isInf") { only(at, f, a, 1, 1, {}); Value x = floatish(a.pos[0]); return prim(at, { x }, [&](std::vector<Opd> &o) { return B->equal(B->where(B->less(o[0], Opd(0.0)), B->un("neg", o[0]), o[0]), Opd(INFINITY)); }); }
		if (f == "fma") {
			only(at, f, a, 3, 3, {});
			/* in one rounding: the common dtype and shape first (by the reference's own promotion and broadcasting), then fma per element */
			Value s = prim(at, { a.pos[0], a.pos[1], a.pos[2] }, [&](std::vector<Opd> &o) { return B->add(B->add(o[0], o[1]), o[2]); });
			Ten shape = s.t == Value::Tensor ? s.ten : materialise(s);
			if (!is_float(shape.dt)) fail("build", at, "fma() needs floats, got " + describe(s));
			Ten x = conform(at, a.pos[0].t == Value::Tensor ? convert(at, a.pos[0], shape.dt) : a.pos[0], shape.dt, shape.shape, "fma");
			Ten y = conform(at, a.pos[1].t == Value::Tensor ? convert(at, a.pos[1], shape.dt) : a.pos[1], shape.dt, shape.shape, "fma");
			Ten z = conform(at, a.pos[2].t == Value::Tensor ? convert(at, a.pos[2], shape.dt) : a.pos[2], shape.dt, shape.shape, "fma");
			Ten r = make(shape.dt, shape.shape);
			for (int64_t k = 0; k < r.n(); k++) {
				if (shape.dt == SK_FLOAT32) { float v = std::fmaf((float)getd(x, k), (float)getd(y, k), (float)getd(z, k)); setd(r, k, v); }
				else setd(r, k, std::fma(getd(x, k), getd(y, k), getd(z, k)));
			}
			if (s.weak()) return weaken(r);
			return Value::tensor(r);
		}
		if (f == "maximum" || f == "minimum") { only(at, f, a, 2, 2, {}); return binop(at, f == "maximum" ? "max" : "min", a.pos[0], a.pos[1]); }
		if (f == "sum" || f == "max" || f == "min" || f == "mean" || f == "put") {
			if (a.pos.empty()) fail("build", at, f + "() needs an argument");
			return reduce(at, f, a);
		}
		if (f == "zeros") {
			only(at, f, a, 1, 1, { "dtype" });
			const Value *d = named(a, "dtype");
			int dt = SK_FLOAT32;
			if (d) { if (d->t != Value::DType) fail("build", at, "zeros(dtype: ...) needs a dtype such as f32"); dt = d->dt; }
			return Value::tensor(make(dt, shape_arg(at, a.pos[0], "zeros()")));
		}
		if (f == "range") {
			only(at, f, a, 1, 1, {});
			int64_t n = int_arg(at, a.pos[0], "range(n)");
			if (n < 0) fail("run", at, "range(" + std::to_string(n) + "): a negative length");
			Ten r = make(SK_INT64, { n });
			for (int64_t i = 0; i < n; i++) ((int64_t *)wdata(r))[i] = i;
			return Value::tensor(r);
		}
		if (f == "zip") {
			if (a.pos.size() < 2 || !a.named.empty()) fail("build", at, "zip() takes two or more collections");
			Value z; z.t = Value::Zip; z.arr = std::make_shared<const std::vector<Value>>(a.pos);
			return z;
		}
		if (f == "bitcast") {
			only(at, f, a, 2, 2, {});
			if (a.pos[0].t != Value::Tensor || a.pos[1].t != Value::DType) fail("build", at, "bitcast(x, dtype) needs a tensor and a dtype");
			const Ten &t = a.pos[0].ten;
			int dt = a.pos[1].dt;
			if (esize(dt) != esize(t.dt)) fail("build", at, std::string("bitcast() between dtypes of different sizes: ") + dt_short(t.dt) + " and " + dt_short(dt));
			Ten r = t; r.dt = dt;
			return Value::tensor(r);
		}
		if (int dt = dt_of_name(f); dt >= 0) { only(at, f, a, 1, 1, {}); return convert(at, a.pos[0], dt); }
		if (f == "rows" || f == "columns") {
			only(at, f, a, 1, 1, {});
			const Value &x = a.pos[0];
			if (x.t != Value::Tensor || x.ten.shape.size() != 2) fail("build", at, f + "() needs a 2-d tensor, got " + describe(x));
			if (f == "rows") return x;
			return prim(at, { x }, [&](std::vector<Opd> &o) { return B->permute(o[0].e, { 1, 0 }); });
		}
		if (f == "tiles") {
			if (a.pos.size() < 2 || a.pos.size() > 3 || !a.named.empty()) fail("build", at, "tiles() takes one or two tile sizes");
			const Value &x = a.pos[0];
			size_t k = a.pos.size() - 1;
			if (x.t != Value::Tensor || x.ten.shape.size() < k) fail("build", at, "tiles() needs a tensor of at least " + std::to_string(k) + " dimensions, got " + describe(x));
			const Ten &t = x.ten;
			std::vector<int64_t> ts, nt;
			for (size_t i = 0; i < k; i++) {
				int64_t s = int_arg(at, a.pos[i + 1], "a tile size");
				if (s <= 0) fail("build", at, "a tile size must be positive, got " + std::to_string(s));
				if (t.shape[i] % s) fail("build", at, "tiles(): dimension " + std::to_string(i) + " of " + describe(x) + " is not a multiple of " + std::to_string(s) + " (partial tiles are not specified)");
				ts.push_back(s); nt.push_back(t.shape[i] / s);
			}
			/* [tiles (row-major), tile..., the remaining axes] as offsets, then gathered */
			std::vector<int64_t> shape{ numel(nt) };
			shape.insert(shape.end(), ts.begin(), ts.end());
			shape.insert(shape.end(), t.shape.begin() + (long)k, t.shape.end());
			Ten off = make(SK_INT64, shape);
			std::vector<int64_t> st = strides_of(t.shape), idx(shape.size(), 0);
			for (int64_t q = 0; q < off.n(); q++) {
				int64_t tile = idx[0], o = 0;
				for (size_t i = k; i-- > 0;) { int64_t ti = tile % nt[i]; tile /= nt[i]; o += (ti * ts[i] + idx[1 + i]) * st[i]; }
				for (size_t i = k; i < t.shape.size(); i++) o += idx[1 + k + (i - k)] * st[i];
				((int64_t *)wdata(off))[q] = o;
				for (size_t d = shape.size(); d-- > 0;) { if (++idx[d] < shape[d]) break; idx[d] = 0; }
			}
			return Value::tensor(gather(t, off));
		}
		if (f == "first" || f == "last" || f == "from" || f == "reverse" || f == "step" || f == "firstElement" || f == "lastElement") {
			if (a.pos.empty()) fail("build", at, f + "() needs a tensor");
			return select(at, f, a);
		}
		if (f == "unsqueeze") {
			only(at, f, a, 2, 2, {});
			const Value &x = a.pos[0];
			if (x.t != Value::Tensor) fail("build", at, "unsqueeze() needs a tensor");
			int64_t ax = int_arg(at, a.pos[1], "unsqueeze(axis)"), nd = (int64_t)x.ten.shape.size() + 1;
			if (ax < -nd || ax >= nd) fail("build", at, "unsqueeze(" + std::to_string(ax) + ") is out of range for " + describe(x));
			if (ax < 0) ax += nd;
			Ten r = x.ten;
			r.shape.insert(r.shape.begin() + ax, 1);
			return Value::tensor(r);
		}
		if (f == "compress") {
			only(at, f, a, 2, 2, {});
			const Value &x = a.pos[0], &mask = a.pos[1];
			if (x.t != Value::Tensor || x.ten.shape.empty()) fail("build", at, "compress() needs a tensor of at least one dimension");
			if (mask.t != Value::Tensor || mask.ten.dt != SK_BOOL || mask.ten.shape.size() != 1 || mask.ten.shape[0] != x.ten.shape[0])
				fail("build", at, "compress(mask) needs a 1-d Bool mask as long as the first axis (" + std::to_string(x.ten.shape[0]) + "), got " + describe(mask));
			std::vector<int64_t> pos;
			for (int64_t i = 0; i < x.ten.shape[0]; i++) if (mask.ten.data()[i]) pos.push_back(i);
			return Value::tensor(take_axis(x.ten, 0, pos));
		}
		if (f == "broadcastTo") {
			only(at, f, a, 2, 2, {});
			std::vector<int64_t> s = shape_arg(at, a.pos[1], "broadcastTo()");
			if (a.pos[0].t != Value::Tensor && !a.pos[0].weak()) fail("build", at, "broadcastTo() needs a tensor");
			Ten t = ten_arg(at, a.pos[0], f);
			return Value::tensor(conform(at, Value::tensor(t), t.dt, s, "broadcastTo()"));
		}
		if (f == "inf" || f == "nan" || f == "pi" || f == "e") fail("build", at, "'" + f + "' is a constant, not a function");
		fail("build", at, "unknown function '" + f + "'");
	}

	/* ---- brackets ---- */

	/* the number of axes an index item takes: zip(a, b, ...) as many as its collections, ... the rest, others one */
	static size_t axes_of(const Node *it)
	{
		if (it->k == K::Ellipsis) return 0;
		if (it->k == K::At && it->x->k == K::Call && it->x->x->k == K::Name && it->x->x->s == "zip") return it->x->v.size();
		return 1;
	}

	/* the flat positions x[items] selects (Int64, the result's shape) */
	Ten offsets(Node *at, const Ten &x, const std::vector<Node *> &items, Env &env)
	{
		size_t nd = x.shape.size(), used = 0, nell = 0;
		for (Node *it : items) { used += axes_of(it); if (it->k == K::Ellipsis) nell++; }
		if (nell > 1) fail("build", at, "'...' may appear once in brackets");
		if (used > nd) fail("build", at, "too many indices (" + std::to_string(used) + ") for " + std::string(dt_short(x.dt)) + shape_str(x.shape));
		struct Group { std::vector<size_t> axes; std::vector<int64_t> dims; std::vector<std::vector<int64_t>> tuples; };
		std::vector<Group> groups;
		size_t axis = 0;
		auto full = [&](size_t a) {
			Group g; g.axes = { a }; g.dims = { x.shape[a] };
			for (int64_t i = 0; i < x.shape[a]; i++) g.tuples.push_back({ i });
			groups.push_back(g);
		};
		auto check_pos = [&](Node *n, int64_t p, int64_t len) {
			if (p < 0) fail("run", n, "the position " + std::to_string(p) + " is negative (nothing counts from the end: use " + (p == -1 ? std::string("LAST") : "LAST - " + std::to_string(-p - 1)) + ")");
			if (p >= len) fail("run", n, "the position " + std::to_string(p) + " is out of range for an axis of length " + std::to_string(len) + " (nothing is clamped)");
		};
		auto positions = [&](Node *n, const Value &v, int64_t len, std::vector<int64_t> &dims, std::vector<int64_t> &out) {
			if (v.t == Value::Num) { if (!v.isint) fail("build", n, "a position must be an integer, got " + describe(v)); check_pos(n, v.i, len); out.push_back(v.i); return; }
			if (v.t == Value::Boolw || (v.t == Value::Tensor && v.ten.dt == SK_BOOL))
				fail("build", n, "a Bool inside brackets selects nothing: use y.compress(mask) to select by a mask, or a predicate x[v => ...]");
			if (v.t != Value::Tensor || !is_int(v.ten.dt)) fail("build", n, "an index must be an integer, an integer tensor, zip(...) or a predicate, got " + describe(v));
			dims = v.ten.shape;
			for (int64_t k = 0; k < v.ten.n(); k++) { int64_t p = geti(v.ten, k); check_pos(n, p, len); out.push_back(p); }
		};
		for (size_t q = 0; q < items.size(); q++) {
			Node *it = items[q];
			if (it->k == K::Ellipsis) { size_t rest = nd - used; for (size_t r = 0; r < rest; r++) full(axis++); continue; }
			if (it->k != K::At) fail("build", it, "a range must be the only index in brackets");
			size_t k = axes_of(it);
			if (k > 1) {   /* zip: paired */
				std::vector<Value> src;
				for (Node *e : it->x->v) {
					if (e->k == K::NamedArg) fail("build", e, "zip() takes no named arguments");
					last_len.push_back(x.shape[axis + src.size()]);
					src.push_back(eval(e, env));
					last_len.pop_back();
				}
				Group g;
				std::vector<std::vector<int64_t>> cols;
				for (size_t s = 0; s < src.size(); s++) {
					std::vector<int64_t> dims, pos;
					positions(it, src[s], x.shape[axis + s], dims, pos);
					if (s == 0) g.dims = dims;
					else if (dims != g.dims) fail("build", it, "zip() inside brackets pairs indices of equal shapes, got " + shape_str(g.dims) + " and " + shape_str(dims));
					cols.push_back(pos);
					g.axes.push_back(axis + s);
				}
				for (size_t e = 0; e < cols[0].size(); e++) { std::vector<int64_t> t; for (auto &c : cols) t.push_back(c[e]); g.tuples.push_back(t); }
				groups.push_back(g);
				axis += k;
				continue;
			}
			int64_t len = x.shape[axis];
			if (it->x->k == K::Lambda) {   /* a predicate over the elements along this axis */
				if (items.size() != 1) fail("build", it, "a predicate must be the only index (x[v => ...])");
				Value pred = eval(it->x, env);
				Group g; g.axes = { axis };
				for (int64_t i = 0; i < len; i++) {
					Args aa; aa.pos.push_back(Value::tensor(element(x, i)));
					Value r = call_value(it, pred, aa);
					bool keep;
					if (r.t == Value::Boolw) keep = r.b;
					else if (r.t == Value::Tensor && r.ten.dt == SK_BOOL && r.ten.shape.empty()) keep = r.ten.data()[0] != 0;
					else fail("build", it, "a predicate must return a Bool, got " + describe(r));
					if (keep) g.tuples.push_back({ i });
				}
				g.dims = { (int64_t)g.tuples.size() };
				groups.push_back(g);
				axis++;
				continue;
			}
			last_len.push_back(len);
			Value v = eval(it->x, env);
			last_len.pop_back();
			if (v.t == Value::Zip) fail("build", it, "zip(...) inside brackets must be written there (x[zip(rows, cols)])");
			Group g; g.axes = { axis };
			std::vector<int64_t> pos;
			positions(it, v, len, g.dims, pos);
			for (int64_t p : pos) g.tuples.push_back({ p });
			groups.push_back(g);
			axis++;
		}
		while (axis < nd) full(axis++);
		std::vector<int64_t> shape;
		for (auto &g : groups) shape.insert(shape.end(), g.dims.begin(), g.dims.end());
		Ten off = make(SK_INT64, shape);
		std::vector<int64_t> st = strides_of(x.shape);
		std::vector<size_t> sel(groups.size(), 0);
		for (int64_t q = 0; q < off.n(); q++) {
			int64_t o = 0;
			for (size_t g = 0; g < groups.size(); g++) for (size_t j = 0; j < groups[g].axes.size(); j++) o += groups[g].tuples[sel[g]][j] * st[groups[g].axes[j]];
			((int64_t *)wdata(off))[q] = o;
			for (size_t g = groups.size(); g-- > 0;) { if (++sel[g] < groups[g].tuples.size()) break; sel[g] = 0; }
		}
		return off;
	}

	Value index(Node *n, Env &env)
	{
		Value x = eval(n->x, env);
		if (x.t == Value::Arr) {
			if (n->v.size() != 1 || n->v[0]->k != K::At) fail("build", n, "an array takes one position in brackets");
			last_len.push_back((int64_t)x.arr->size());
			Value p = eval(n->v[0]->x, env);
			last_len.pop_back();
			int64_t i = int_arg(n, p, "a position");
			if (i < 0 || i >= (int64_t)x.arr->size()) fail("run", n->v[0], "the position " + std::to_string(i) + " is out of range for an array of " + std::to_string(x.arr->size()));
			return (*x.arr)[(size_t)i];
		}
		if (x.t != Value::Tensor) fail("build", n, std::string("cannot index ") + kind_name(x));
		return Value::tensor(gather(x.ten, offsets(n, x.ten, n->v, env)));
	}

	/* ---- places: what assignments and & loops write to ---- */

	struct Place { std::string var; std::vector<std::string> fields; Node *chain_start = nullptr; };

	/* the variable and fields at the start of a chain, and the chain's outermost field node */
	Node *place_of(Node *t, Place &p)
	{
		std::vector<Node *> chain;
		Node *x = t;
		while (x->k == K::Field || x->k == K::Index || x->k == K::Method) { chain.push_back(x); x = x->x; }
		p.var = x->s;
		Node *top = x;
		for (size_t i = chain.size(); i-- > 0;) {
			if (chain[i]->k != K::Field) break;
			p.fields.push_back(chain[i]->s);
			top = chain[i];
		}
		return top;
	}

	Value get_field(Node *at, const Value &r, const std::string &f)
	{
		if (r.t == Value::Rec) { for (auto &kv : *r.rec) if (kv.first == f) return kv.second; fail("build", at, "the record has no field '" + f + "'"); }
		fail("build", at, std::string("cannot read the field '") + f + "' of " + kind_name(r));
	}
	Value with_field(Node *at, const Value &r, const std::vector<std::string> &path, size_t k, const Value &v)
	{
		if (k == path.size()) return v;
		if (r.t != Value::Rec) fail("build", at, std::string("cannot set the field '") + path[k] + "' of " + kind_name(r));
		std::vector<std::pair<std::string, Value>> fs = *r.rec;
		for (auto &kv : fs) if (kv.first == path[k]) { kv.second = with_field(at, kv.second, path, k + 1, v); return Value::record(fs); }
		fail("build", at, "the record has no field '" + path[k] + "' (assignment does not add fields)");
	}
	Value place_value(Node *at, Env &env, const Place &p)
	{
		Value *v = env.find(p.var);
		if (!v) fail("build", at, "unknown variable '" + p.var + "'");
		Value r = *v;
		for (const std::string &f : p.fields) r = get_field(at, r, f);
		return r;
	}
	void place_set(Node *at, Env &env, const Place &p, const Value &nv)
	{
		Value *v = env.find(p.var);
		if (!v) fail("build", at, "unknown variable '" + p.var + "'");
		*v = with_field(at, *v, p.fields, 0, nv);
	}

	/* the flat positions in the root tensor that a chain of brackets and view methods selects: the chain applied to the data (a predicate
	 * reads it) and, step for step, to the positions (an Int64 tensor of the root's shape holding 0, 1, 2 ...) */
	Ten chain_offsets(Node *n, Node *top, const Ten &root, Env &env)
	{
		Value data = Value::tensor(root), off = Value::tensor(iota(root.shape));
		std::vector<Node *> steps;
		for (Node *x = n; x != top; x = x->x) steps.push_back(x);
		for (size_t i = steps.size(); i-- > 0;) {
			Node *st = steps[i];
			if (st->k == K::Index) {
				Ten o = offsets(st, data.ten, st->v, env);
				data = Value::tensor(gather(data.ten, o));
				off = Value::tensor(gather(off.ten, o));
			} else if (st->k == K::Method) {
				Args a = method_args(st, env, data);
				Args b = a;
				b.pos[0] = off;
				data = builtin(st, st->s, a);
				off = builtin(st, st->s, b);
			} else fail("build", st, "a field after a view: assign or write back through fields first, then views");
			if (data.t != Value::Tensor || off.t != Value::Tensor) fail("build", st, "a view must be a tensor");
		}
		return off.ten;
	}

	Value field(Node *n, const Value &o)
	{
		if (o.t == Value::Tensor) {
			if (n->s == "T") {
				if (o.ten.shape.size() < 2) fail("build", n, "x.T swaps the last two axes; " + describe(o) + " has fewer than two");
				std::vector<int64_t> p;
				for (size_t i = 0; i < o.ten.shape.size(); i++) p.push_back((int64_t)i);
				std::swap(p[p.size() - 1], p[p.size() - 2]);
				return prim(n, { o }, [&](std::vector<Opd> &op) { return B->permute(op[0].e, p); });
			}
			fail("build", n, "a tensor has no property '" + n->s + "' (properties: T)");
		}
		return get_field(n, o, n->s);
	}

	Value assign(Node *n, Env &env)
	{
		Value v = eval(n->y, env);
		std::string op = n->s.substr(0, n->s.size() - 1);   /* "+=" -> "+", "=" -> "" */
		Node *t = n->x;
		if (t->k == K::Name || t->k == K::Field) {
			Place p;
			place_of(t, p);
			Value nv = v;
			if (!op.empty()) nv = binop(n, op, place_value(n, env, p), v);
			place_set(n, env, p, nv);
			return nv;
		}
		/* brackets: x[...] = v, x[...] op= v (a scatter: duplicate positions combine in order; plain = with duplicates is an error) */
		Place p;
		Node *top = place_of(t, p);
		Value root = place_value(n, env, p);
		if (root.t != Value::Tensor) fail("build", t, std::string("cannot assign through brackets into ") + kind_name(root));
		Ten off = chain_offsets(t, top, root.ten, env);
		const int64_t *o = (const int64_t *)off.data();
		if (op.empty()) {
			std::set<int64_t> seen;
			for (int64_t k = 0; k < off.n(); k++) if (!seen.insert(o[k]).second) fail("run", n, "x[...] = v selects one position twice: plain assignment needs distinct positions (op= combines duplicates)");
		}
		Ten val = conform(n, v, root.ten.dt, off.shape, "the assigned value");
		Ten r = root.ten;
		r.buf = std::make_shared<std::vector<uint8_t>>(*root.ten.buf);
		for (int64_t k = 0; k < off.n(); k++) combine(n, r, o[k], op.empty() ? "=" : op, val, k);
		place_set(n, env, p, Value::tensor(r));
		return Value::tensor(gather(r, off));
	}

	/* ---- foreach ---- */

	struct Source {
		int64_t n = 0;
		std::vector<Value> parts;      /* the collections (one, or a zip's) */
		bool zip = false;
		Value at(int64_t i) const
		{
			auto one = [&](const Value &c) -> Value { return c.t == Value::Arr ? (*c.arr)[(size_t)i] : Value::tensor(element(c.ten, i)); };
			if (!zip) return one(parts[0]);
			std::vector<Value> e;
			for (const Value &c : parts) e.push_back(one(c));
			return Value::array(e);
		}
	};

	int64_t length_of(Node *at, const Value &c)
	{
		if (c.t == Value::Arr) return (int64_t)c.arr->size();
		if (c.t == Value::Tensor) { if (c.ten.shape.empty()) fail("build", at, "foreach over a 0-d tensor: it has no elements"); return c.ten.shape[0]; }
		fail("build", at, std::string("foreach needs a tensor, an array or zip(...), got ") + kind_name(c));
	}

	Source source(Node *at, const Value &v)
	{
		Source s;
		if (v.t == Value::Zip) {
			s.zip = true;
			s.parts = *v.arr;
			for (size_t k = 0; k < s.parts.size(); k++) {
				int64_t len = length_of(at, s.parts[k]);
				if (k == 0) s.n = len;
				else if (len != s.n) fail("build", at, "zip() of collections of lengths " + std::to_string(s.n) + " and " + std::to_string(len) + ": zip never broadcasts (use .broadcastTo() to stretch one)");
			}
			return s;
		}
		s.parts = { v };
		s.n = length_of(at, v);
		return s;
	}

	struct LoopOut {
		std::vector<Value> yields;
		std::vector<KeyedItem> keyed;
		Ten written;                   /* & loops over a tensor view: the source's root after the write-backs */
		std::vector<Value> arr_written;   /* & loops over an array: its elements after the loop */
		std::vector<Value> state;      /* the state variables after the loop (Node::state order) */
	};

	/* the elements [b, e) of a loop, the state starting from what env holds */
	LoopOut run_elements(Node *n, Env &env, const Source &src, int64_t b, int64_t e, const Ten *ref_off, const Ten *ref_root)
	{
		LoopOut out;
		Collector col;
		collectors.push_back(&col);
		if (ref_root) { out.written = *ref_root; out.written.buf = std::make_shared<std::vector<uint8_t>>(*ref_root->buf); }
		try {
			for (int64_t i = b; i < e; i++) {
				env.scopes.emplace_back();
				std::map<std::string, int> tvars;
				if (!n->s2.empty()) env.scopes.back()[n->s2] = Value::num_i(i);
				Value el;
				Ten eoff;
				if (ref_off) { eoff = element(*ref_off, i); el = Value::tensor(gather(*ref_root, eoff)); }
				else el = src.at(i);
				bind(n, nullptr, el, env, tvars, "the element");
				eval_block(n->y, env, false);
				if (ref_off) {
					Value nv = env.scopes.back()[n->s];
					Ten w = conform(n, nv, ref_root->dt, eoff.shape, "the element written back to '" + n->s + "'");
					const int64_t *o = (const int64_t *)eoff.data();
					for (int64_t k = 0; k < eoff.n(); k++) combine(n, out.written, o[k], "=", w, k);
				}
				if (n->ref && !ref_off) out.arr_written.push_back(env.scopes.back()[n->s]);
				env.scopes.pop_back();
			}
		} catch (...) { collectors.pop_back(); throw; }
		collectors.pop_back();
		out.yields = col.plain;
		out.keyed = col.keyed;
		for (auto &s : n->state) { Value *v = env.find(s.name); out.state.push_back(v ? *v : Value()); }
		return out;
	}

	Value identity_of(const std::string &op, const Value &like)
	{
		bool b = like.t == Value::Boolw || (like.t == Value::Tensor && like.ten.dt == SK_BOOL);
		if (op == "+=" || op == "|=" || op == "^=") return b ? Value::boolean(false) : Value::num_i(0);
		if (op == "*=") return Value::num_i(1);
		if (op == "&=") return b ? Value::boolean(true) : Value::num_i(-1);
		bool flt = (like.t == Value::Num && !like.isint) || (like.t == Value::Tensor && is_float(like.ten.dt));
		if (op == "max=") return flt ? Value::num_d(-INFINITY) : Value::num_i(INT64_MIN);
		return flt ? Value::num_d(INFINITY) : Value::num_i(INT64_MAX);
	}

	/* the first difference between two values (within rounding: floats relative to the dtype), or "" */
	std::string differ(const Value &a, const Value &b, const std::string &path)
	{
		if (a.weak() && b.weak()) {
			double x = a.t == Value::Boolw ? a.b : a.isint ? (double)a.i : a.d, y = b.t == Value::Boolw ? b.b : b.isint ? (double)b.i : b.d;
			if ((std::isnan(x) && std::isnan(y)) || x == y || std::fabs(x - y) <= 1e-9 * std::max(std::fabs(x), std::fabs(y))) return "";
			char buf[160]; snprintf(buf, sizeof buf, "%s is %.9g in order and %.9g split", path.empty() ? "the value" : path.c_str(), x, y); return buf;
		}
		if (a.weak() != b.weak() && (a.t == Value::Tensor || b.t == Value::Tensor)) {
			Value x = a.weak() ? Value::tensor(materialise(a)) : a, y = b.weak() ? Value::tensor(materialise(b)) : b;
			if (x.ten.shape.empty() && y.ten.shape.empty()) return differ(weaken(x.ten), weaken(y.ten), path);
		}
		if (a.t != b.t) return (path.empty() ? std::string("the value") : path) + " is " + kind_name(a) + " in order and " + kind_name(b) + " split";
		if (a.t == Value::Rec) {
			for (size_t i = 0; i < a.rec->size() && i < b.rec->size(); i++) {
				std::string d = differ((*a.rec)[i].second, (*b.rec)[i].second, path + "." + (*a.rec)[i].first);
				if (!d.empty()) return d;
			}
			return "";
		}
		if (a.t == Value::Arr) {
			if (a.arr->size() != b.arr->size()) return path + ": " + std::to_string(a.arr->size()) + " values in order, " + std::to_string(b.arr->size()) + " split";
			for (size_t i = 0; i < a.arr->size(); i++) { std::string d = differ((*a.arr)[i], (*b.arr)[i], path + "[" + std::to_string(i) + "]"); if (!d.empty()) return d; }
			return "";
		}
		if (a.t != Value::Tensor) return "";
		const Ten &x = a.ten, &y = b.ten;
		if (x.shape != y.shape || x.dt != y.dt) return path + " is " + describe(a) + " in order and " + describe(b) + " split";
		double rtol = x.dt == SK_FLOAT64 ? 1e-9 : x.dt == SK_FLOAT32 ? 1e-4 : 1e-2, big = 0;
		if (is_float(x.dt)) for (int64_t k = 0; k < x.n(); k++) { double v = std::fabs(getd(x, k)); if (std::isfinite(v)) big = std::max(big, v); }
		std::vector<int64_t> st = strides_of(x.shape);
		for (int64_t k = 0; k < x.n(); k++) {
			bool same;
			double u = 0, w = 0;
			if (is_float(x.dt)) {
				u = getd(x, k); w = getd(y, k);
				same = (std::isnan(u) && std::isnan(w)) || u == w || std::fabs(u - w) <= rtol * (std::max(std::fabs(u), std::fabs(w)) + big);
			} else { same = geti(x, k) == geti(y, k); u = (double)geti(x, k); w = (double)geti(y, k); }
			if (same) continue;
			std::string at;
			if (!st.empty()) { at = "["; for (size_t d = 0; d < st.size(); d++) at += (d ? ", " : "") + std::to_string((k / st[d]) % x.shape[d]); at += "]"; }
			char buf[200]; snprintf(buf, sizeof buf, " is %.9g in order and %.9g split", u, w);
			return (path.empty() ? std::string("the value") : path) + at + buf;
		}
		return "";
	}

	std::string split_name(const std::vector<int64_t> &sizes) { std::string s = "["; for (size_t i = 0; i < sizes.size(); i++) s += (i ? ", " : "") + std::to_string(sizes[i]); return s + "]"; }

	/* checked mode: the loop split into chunks, the chunks' states combined by the merge rules (and the reductions by their operators), must
	 * give the in-order result within rounding; and the initial state must be an identity of each merge rule */
	void merge_check(Node *n, Env &env, const Source &src, const LoopOut &inorder, const std::vector<Value> &initial, const Ten *ref_off, const Ten *ref_root)
	{
		std::map<std::string, Value> rules;
		for (Node *r : n->v) rules[r->s] = eval(r->x, env);
		auto merge = [&](size_t s, const Value &a, const Value &b) {
			Args aa; aa.pos = { a, b };
			return call_value(n, rules[n->state[s].name], aa);
		};
		auto set_state = [&](const std::vector<Value> &vals) {
			for (size_t s = 0; s < n->state.size(); s++) *env.find(n->state[s].name) = vals[s];
		};
		/* the identity */
		for (size_t s = 0; s < n->state.size(); s++) {
			if (n->state[s].op != "merge") continue;
			const std::string &nm = n->state[s].name;
			struct { Value a, b, want; const char *what; } cases[] = {
				{ initial[s], inorder.state[s], inorder.state[s], "merge(initial, s)" },
				{ inorder.state[s], initial[s], inorder.state[s], "merge(s, initial)" },
				{ initial[s], initial[s], initial[s], "merge(initial, initial)" },
			};
			for (auto &c : cases) {
				std::string d = differ(c.want, merge(s, c.a, c.b), nm);
				if (!d.empty()) fail("run", n, "the merge rule for '" + nm + "' does not treat the initial state as an identity: " + c.what + " is not s (" + d + ")");
			}
		}
		/* the splits */
		std::vector<std::vector<int64_t>> splits;
		int64_t N = src.n;
		auto add = [&](std::vector<int64_t> s) { std::vector<int64_t> c; for (int64_t x : s) if (x > 0) c.push_back(x); if (c.size() > 1 && std::find(splits.begin(), splits.end(), c) == splits.end()) splits.push_back(c); };
		add(std::vector<int64_t>((size_t)N, 1));
		add({ N / 2, N - N / 2 });
		add({ 1, N - 1 });
		add({ N - 1, 1 });
		for (int64_t c : { 2, 3 }) { std::vector<int64_t> s; for (int64_t i = 0; i < N; i += c) s.push_back(std::min(c, N - i)); add(s); }
		for (auto &sizes : splits) {
			std::vector<Value> acc;
			std::vector<Value> ys;
			std::vector<KeyedItem> ks;
			int64_t b = 0;
			for (size_t c = 0; c < sizes.size(); c++) {
				std::vector<Value> start;
				for (size_t s = 0; s < n->state.size(); s++) start.push_back(n->state[s].op == "merge" ? initial[s] : identity_of(n->state[s].op, initial[s]));
				set_state(start);
				LoopOut o = run_elements(n, env, src, b, b + sizes[c], ref_off, ref_root);
				b += sizes[c];
				ys.insert(ys.end(), o.yields.begin(), o.yields.end());
				ks.insert(ks.end(), o.keyed.begin(), o.keyed.end());
				if (c == 0) {
					acc = o.state;
					for (size_t s = 0; s < n->state.size(); s++)
						if (n->state[s].op != "merge") { std::string op = n->state[s].op.substr(0, n->state[s].op.size() - 1); acc[s] = binop(n, op == "max" || op == "min" ? op : op, initial[s], o.state[s]); }
					continue;
				}
				for (size_t s = 0; s < n->state.size(); s++) {
					if (n->state[s].op == "merge") acc[s] = merge(s, acc[s], o.state[s]);
					else { std::string op = n->state[s].op.substr(0, n->state[s].op.size() - 1); acc[s] = binop(n, op, acc[s], o.state[s]); }
				}
			}
			for (size_t s = 0; s < n->state.size(); s++) {
				std::string d = differ(inorder.state[s], acc[s], n->state[s].name);
				if (!d.empty()) fail("run", n, "the merge rule for '" + n->state[s].name + "' does not give the in-order result when the loop is split into chunks " + split_name(sizes) + ": " + d + " (a merge rule must be associative, with the initial state as its identity)");
			}
			std::string d = differ(Value::array(inorder.yields), Value::array(ys), "the yields");
			if (!d.empty()) fail("run", n, "the loop's yields differ when it is split into chunks " + split_name(sizes) + ": " + d);
		}
		set_state(inorder.state);
	}

	Value foreach(Node *n, Env &env)
	{
		Source src;
		Ten ref_off, ref_root;
		bool by_offsets = false;
		Place rp;
		Value srcv;
		if (n->ref) {
			Node *top = place_of(n->x, rp);
			Value root = place_value(n, env, rp);
			if (root.t == Value::Tensor) {
				ref_root = root.ten;
				ref_off = chain_offsets(n->x, top, root.ten, env);
				std::set<int64_t> seen;
				for (int64_t k = 0; k < ref_off.n(); k++) if (!seen.insert(((const int64_t *)ref_off.data())[k]).second) fail("run", n->x, "& over a view that holds one position twice: the write-backs would collide");
				by_offsets = true;
				srcv = Value::tensor(gather(ref_root, ref_off));
			} else if (root.t == Value::Arr && top == n->x) {
				srcv = root;
			} else fail("build", n->x, std::string("& needs a tensor or an array variable, got ") + kind_name(root));
		} else srcv = eval(n->x, env);
		src = source(n->x, srcv);

		std::vector<Value> initial;
		for (auto &s : n->state) { Value *v = env.find(s.name); initial.push_back(v ? *v : Value()); }
		LoopOut out = run_elements(n, env, src, 0, src.n, by_offsets ? &ref_off : nullptr, by_offsets ? &ref_root : nullptr);
		bool merged = false;
		for (auto &s : n->state) if (s.op == "merge") merged = true;
		if (opt.merge_check && merged && !n->flag) merge_check(n, env, src, out, initial, by_offsets ? &ref_off : nullptr, by_offsets ? &ref_root : nullptr);

		if (n->ref) {
			if (by_offsets) place_set(n, env, rp, Value::tensor(out.written));
			else place_set(n, env, rp, Value::array(out.arr_written));
		}
		if (n->yields == 2) { Value k; k.t = Value::Keyed; k.keyed = std::make_shared<const std::vector<KeyedItem>>(out.keyed); return k; }
		if (n->yields == 0) return Value();
		return stack_yields(n, out.yields, srcv);
	}

	Value stack_yields(Node *n, const std::vector<Value> &ys, const Value &srcv)
	{
		if (ys.empty()) {   /* nothing yielded: an empty tensor (shape [0], the source's dtype; the element's shape is not known) */
			int dt = srcv.t == Value::Tensor ? srcv.ten.dt : SK_FLOAT64;
			return Value::tensor(make(dt, { 0 }));
		}
		bool tensors = true;
		for (const Value &y : ys) if (y.t != Value::Tensor && !y.weak()) tensors = false;
		if (!tensors) {
			for (const Value &y : ys) if (y.t == Value::Tensor || y.weak()) fail("build", n, "the loop yields both tensors and " + std::string(kind_name(y.t == Value::Tensor || y.weak() ? ys[0] : y)) + "s");
			return Value::array(ys);
		}
		int dt = -1, weakk = 0;
		std::vector<int64_t> eshape;
		bool have = false;
		for (const Value &y : ys) {
			if (y.t == Value::Tensor) {
				if (dt >= 0 && y.ten.dt != dt) fail("build", n, std::string("the loop yields values of different dtypes: ") + dt_short(dt) + " and " + dt_short(y.ten.dt));
				dt = y.ten.dt;
				if (have && y.ten.shape != eshape) fail("build", n, "the loop yields values of different shapes: " + shape_str(eshape) + " and " + shape_str(y.ten.shape));
				eshape = y.ten.shape; have = true;
			} else weakk = std::max(weakk, y.t == Value::Boolw ? 1 : y.isint ? 2 : 3);
		}
		if (dt < 0) dt = weakk == 1 ? SK_BOOL : weakk == 2 ? SK_INT64 : SK_FLOAT64;
		if (have && !eshape.empty()) for (const Value &y : ys) if (y.weak()) fail("build", n, "the loop yields numbers and tensors of shape " + shape_str(eshape));
		std::vector<Ten> parts;
		for (const Value &y : ys) parts.push_back(conform(n, y, dt, eshape, "a yielded value"));
		return Value::tensor(stack(parts, dt, eshape));
	}

	/* ---- statements and expressions ---- */

	Value eval_block(Node *b, Env &env, bool scope = true)
	{
		if (scope) env.scopes.emplace_back();
		Value r;
		try {
			for (Node *s : b->v) exec(s, env);
			if (b->x) r = eval(b->x, env);
		} catch (...) { if (scope) env.scopes.pop_back(); throw; }
		if (scope) env.scopes.pop_back();
		return r;
	}

	void exec(Node *s, Env &env)
	{
		switch (s->k) {
		case K::Let: {
			Value v = eval(s->x, env);
			std::map<std::string, int> tvars;
			bind(s, s->y, v, env, tvars, "the variable");
			break;
		}
		case K::Yield: {
			if (collectors.empty()) fail("build", s, "yield outside a foreach body");
			Value v = eval(s->x, env);
			if (s->y) {
				Value k = eval(s->y, env);
				int64_t key;
				if (k.t == Value::Num && k.isint) key = k.i;
				else if (k.t == Value::Tensor && k.ten.shape.empty() && is_int(k.ten.dt)) key = geti(k.ten, 0);
				else fail("build", s->y, "a key must be an integer, got " + describe(k));
				collectors.back()->keyed.push_back({ key, v, s });
			} else collectors.back()->plain.push_back(v);
			break;
		}
		case K::ExprStmt: eval(s->x, env); break;
		default: eval(s, env); break;
		}
	}

	bool condition(Node *at, const Value &c)
	{
		if (c.t == Value::Boolw) return c.b;
		if (c.t == Value::Tensor && c.ten.dt == SK_BOOL && c.ten.shape.empty()) return c.ten.data()[0] != 0;
		fail("build", at, "a condition must be a Bool (a 0-d Bool tensor or true/false), got " + describe(c) + (c.t == Value::Tensor && c.ten.dt == SK_BOOL ? " (element-wise choice: c ? a : b)" : ""));
	}

	Value number(Node *n)
	{
		std::string t;
		for (char c : n->s) if (c != '_') t += c;
		bool hex = t.size() > 1 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X');
		if (!hex && t.find_first_of(".eE") != std::string::npos) return Value::num_d(strtod(t.c_str(), nullptr));
		errno = 0;
		unsigned long long u = strtoull(t.c_str(), nullptr, hex ? 16 : 10);
		if (errno == ERANGE || u > (unsigned long long)INT64_MAX) fail("build", n, "the integer " + n->s + " does not fit in 64 bits");
		return Value::num_i((int64_t)u);
	}

	Value eval(Node *n, Env &env)
	{
		switch (n->k) {
		case K::Number: return number(n);
		case K::String: { Value v; v.t = Value::Str; v.str = n->s; return v; }
		case K::Bool: return Value::boolean(n->flag);
		case K::Name: return name(n, env);
		case K::Last:
			if (last_len.empty()) fail("build", n, "LAST outside brackets");
			if (last_len.back() == 0) fail("run", n, "LAST of an empty axis: there is no last position");
			return Value::num_i(last_len.back() - 1);
		case K::Array: { std::vector<Value> v; for (Node *i : n->v) v.push_back(eval(i, env)); return Value::array(v); }
		case K::Record: { std::vector<std::pair<std::string, Value>> f; for (Node *fi : n->v) f.push_back({ fi->s, eval(fi->x, env) }); return Value::record(f); }
		case K::Block: return eval_block(n, env);
		case K::If: {
			if (condition(n->x, eval(n->x, env))) return eval_block(n->y, env);
			if (!n->z) return Value();
			return n->z->k == K::If ? eval(n->z, env) : eval_block(n->z, env);
		}
		case K::Ternary: {
			Value c = eval(n->x, env);
			if (c.t == Value::Boolw) return eval(c.b ? n->y : n->z, env);
			if (c.t == Value::Tensor && c.ten.dt == SK_BOOL) {
				Value a = eval(n->y, env), b = eval(n->z, env);
				return prim(n, { c, a, b }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
			}
			fail("build", n->x, "the condition of ?: must be a Bool or a Bool tensor, got " + describe(c));
		}
		case K::Binary: {
			if (n->s == "&&" || n->s == "||") {
				Value a = eval(n->x, env);
				if (a.t == Value::Boolw && (n->s == "&&" ? !a.b : a.b)) return a;
				Value b = eval(n->y, env);
				if (a.t == Value::Boolw && b.t == Value::Boolw) return b;
				return binop(n, n->s, a, b);
			}
			Value a = eval(n->x, env), b = eval(n->y, env);
			return binop(n, n->s, a, b);
		}
		case K::Unary: {
			Value a = eval(n->x, env);
			if (n->s == "-") {
				if (a.t == Value::Num) return a.isint ? Value::num_i((int64_t)(0 - (uint64_t)a.i)) : Value::num_d(-a.d);
				return prim1(n, "neg", a);
			}
			if (n->s == "!") return not_(n, a);
			return bitnot(n, a);
		}
		case K::Assign: return assign(n, env);
		case K::Lambda: {
			Value v; v.t = Value::Fn;
			auto c = std::make_shared<Closure>();
			c->def = n;
			for (auto &sc : env.scopes) for (auto &kv : sc) c->captured[kv.first] = kv.second;
			v.fn = c;
			return v;
		}
		case K::Foreach: return foreach(n, env);
		case K::Field: return field(n, eval(n->x, env));
		case K::Index: return index(n, env);
		case K::Call: {
			Node *c = n->x;
			if (c->k == K::Name && !env.find(c->s)) { Args a = args(n, env, n->v); return call_named(n, env, c->s, a); }
			Value f = eval(c, env);
			Args a = args(n, env, n->v);
			return call_value(n, f, a);
		}
		case K::Method: {
			Value r = eval(n->x, env);
			Args a = method_args(n, env, r);
			return method(n, env, a);
		}
		default: fail("build", n, "unexpected syntax here");
		}
	}

	/* ---- the script ---- */

	void flatten_out(Node *at, const std::string &name, const Value &v, std::vector<std::pair<std::string, HostTensor>> &out)
	{
		auto host = [](const Ten &t) { HostTensor h; h.dtype = t.dt; h.shape = t.shape; h.data = *t.buf; return h; };
		switch (v.t) {
		case Value::Tensor: out.push_back({ name, host(v.ten) }); return;
		case Value::Num: case Value::Boolw: out.push_back({ name, host(materialise(v)) }); return;
		case Value::Rec: for (auto &kv : *v.rec) flatten_out(at, name.empty() ? kv.first : name + "." + kv.first, kv.second, out); return;
		case Value::Arr: for (size_t i = 0; i < v.arr->size(); i++) flatten_out(at, name.empty() ? std::to_string(i) : name + "." + std::to_string(i), (*v.arr)[i], out); return;
		default: fail("build", at, "the script's value" + (name.empty() ? std::string() : " '" + name + "'") + " is " + kind_name(v) + ", not a tensor");
		}
	}

	std::vector<std::pair<std::string, HostTensor>> script(const std::vector<std::pair<std::string, HostTensor>> &inputs)
	{
		File *f = m.main;
		Node *p = f->prog;
		Env env;
		env.file = f;
		env.scopes.emplace_back();
		for (Node *it : p->v) if (it->k != K::Func && it->k != K::Use) exec(it, env);
		if (!p->x) fail("build", p, "the script has no value (its last item is not an expression)");
		Value v = eval(p->x, env);
		if (v.t == Value::Fn && v.fn->def && !inputs.empty()) {
			Args a;
			for (auto &in : inputs) {
				Ten t = make(in.second.dtype, in.second.shape);
				if (t.buf->size() != in.second.data.size()) fail("build", p->x, "the input '" + in.first + "' has " + std::to_string(in.second.data.size()) + " bytes, its shape and dtype need " + std::to_string(t.buf->size()));
				memcpy(wdata(t), in.second.data.data(), t.buf->size());
				a.named.push_back({ in.first, Value::tensor(t) });
			}
			v = call_value(p->x, v, a);
		} else if (!inputs.empty()) {
			fail("build", p->x, "inputs were given, but the script's value is " + std::string(kind_name(v)) + ", not a function of them");
		} else if (v.t == Value::Fn && v.fn->def) {
			bool needs = false;
			for (Node *prm : v.fn->def->v) if (!prm->z) needs = true;
			if (needs) fail("build", p->x, "the script's value is a function of its inputs: give them by name");
			Args a;
			v = call_value(p->x, v, a);
		}
		std::vector<std::pair<std::string, HostTensor>> out;
		flatten_out(p->x, "", v, out);
		return out;
	}
};

} // namespace

std::vector<std::pair<std::string, HostTensor>> run(Module &m, const std::vector<std::pair<std::string, HostTensor>> &inputs, const RunOptions &opt)
{
	if (!m.main || m.failed()) throw Error{ { "error", "load", m.main ? m.main->path : "", 0, 0, "the script did not load" } };
	Interp I(m, opt);
	return I.script(inputs);
}

} // namespace lang
} // namespace sk
