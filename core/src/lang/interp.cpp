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
#include "../tensorfile.h"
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
	std::vector<int64_t> shape;                          /* the element's shape (lowering: without the loop axes in front) */
	std::shared_ptr<const std::vector<uint8_t>> buf;     /* the data (the interpreter; lowering: helper tensors such as positions) */
	/* lowering: the value as an expression of the graph being built */
	Ref sym;
	std::vector<int64_t> batch;                          /* the axes of the batched loops around it, in front of shape (1: the same for every element) */
	bool weak = false;                                   /* a number computed in the graph (0-d): it takes the dtype of the tensor it meets */
	Ref mask;                                            /* a selection whose length depends on the data: the elements (first axis) where mask holds */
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

struct KeyedItem { int64_t key; Value v; Node *at; Value kv; Ten mask; };   /* lowering: kv the key as a value, mask (sym or none) */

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
	struct Collector { std::vector<Value> plain; std::vector<Ten> masks; std::vector<KeyedItem> keyed; };
	std::vector<Collector *> collectors;

	/* lowering (RunOptions::lower): the program built as one graph of libskein expressions, then run on a backend */
	bool lowering = false;
	std::vector<int64_t> loops;        /* the sizes of the batched loops around the code being built: their axes lead every value inside */
	bool compile_only = false;         /* sk_lang_compile: the lowered program built, not run */
	int lb = 0;                        /* prim(): the loop axes in front of its operands, for builds that name axes */
	std::vector<Ten> path;             /* the conditions of the symbolic ifs around the code being built (each the conjunction so far) */
	struct Check { Diag d; Ref bad, val; std::function<std::string(int64_t)> msg; };
	std::vector<Check> checks;         /* the lowered program's run checks: the first element where bad holds fails, in order */
	int nparams = 0;
	std::vector<Ref> lowered_inputs;
	std::vector<Diag> notes;           /* warnings of the run (a lowered program placed partly on the host) */

	Interp(Module &mm, const RunOptions &o) : m(mm), opt(o)
	{
		lowering = !o.lower.empty();
		if (sk_context_create(nullptr, &ctx) != SK_OK) throw Error{ { "error", "build", "", 0, 0, "cannot create a libskein context" } };
		B.reset(new Builder(ctx));
	}
	~Interp() { release_lowered(); B.reset(); if (ctx) sk_context_release(ctx); }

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
	Value prim(const Node *at, const std::vector<Value> &ops, const std::function<Ref(std::vector<Opd> &)> &build, bool ew = true)
	{
		bool all_weak = true, any_sym = false;
		for (const Value &v : ops) {
			if (v.t != Value::Tensor && !v.weak()) fail("build", at, std::string("expected a tensor or a number, got ") + kind_name(v));
			if (v.t == Value::Tensor) { all_weak = false; if (v.ten.sym) any_sym = true; }
		}
		if (any_sym) return prim_sym(at, ops, build, ew);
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
		if (v.ten.sym) return prim2(at, "bitwise_xor", v, Value::boolean(true));
		Ten r = make(SK_BOOL, v.ten.shape);
		for (int64_t k = 0; k < r.n(); k++) wdata(r)[k] = !v.ten.data()[k];
		return Value::tensor(r);
	}
	Value bitnot(const Node *at, const Value &v)
	{
		if (v.t == Value::Boolw) return Value::boolean(!v.b);
		if (v.t == Value::Num && v.isint) return Value::num_i(~v.i);
		if (v.t != Value::Tensor || (!is_int(v.ten.dt) && v.ten.dt != SK_BOOL)) fail("build", at, "~ needs integers or bools, got " + describe(v));
		if (v.ten.sym) return v.ten.dt == SK_BOOL ? prim2(at, "bitwise_xor", v, Value::boolean(true)) : prim2(at, "bitwise_xor", v, Value::num_i(is_uint(v.ten.dt) && info(v.ten.dt).bits < 64 ? (int64_t)((uint64_t(1) << info(v.ten.dt).bits) - 1) : -1));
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
		if (v.ten.sym) return rounding_sym(at, v, mode);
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
			if (op == "@" && (a.ten.sym || b.ten.sym)) return matmul_sym(at, a, b);
			if (op == "%" && lowering) modulo_check(at, a, b);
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
		} else if (v.t == Value::Tensor && v.ten.sym) {
			return conform_sym(at, v, dt, shape, what);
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
		if (im != f->imported.end()) return im->second.first;
		return f == m.std ? nullptr : m.std_func(name);   /* (the standard library's SkeinLang functions) */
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
			bool wsym = v.t == Value::Tensor && v.ten.weak;
			int have = v.t == Value::Tensor && !wsym ? v.ten.dt : -1;
			std::string conv;
			bool ok;
			if (v.t == Value::Tensor || v.weak()) {
				bool weakf = (v.t == Value::Num && !v.isint) || (wsym && is_float(v.ten.dt)), weaki = (v.t == Value::Num && v.isint) || (wsym && is_int(v.ten.dt)),
				     weakb = v.t == Value::Boolw || (wsym && v.ten.dt == SK_BOOL);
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
		else if (v.t == Value::Tensor && !v.ten.shape.empty()) for (int64_t i = 0; i < v.ten.shape[0]; i++) out.push_back(Value::tensor(element_any(v.ten, i)));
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
		if (lowering && def->file == m.std) {   /* a standard-library function that is one of libskein's named operations: that operation */
			Value r;
			if (named_op(at, def->s, env, r)) return r;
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
		if (v.t == Value::Tensor && v.ten.sym && v.ten.shape.empty() && is_int(v.ten.dt)) not_lowered(at, what + " that depends on the data (sizes, counts and positions in an array must be known when the program is built)");
		if (v.t == Value::Tensor && v.ten.shape.empty() && is_int(v.ten.dt)) return geti(v.ten, 0);
		fail("build", at, what + " must be an integer, got " + describe(v));
	}
	std::vector<int64_t> shape_arg(Node *at, const Value &v, const std::string &what)
	{
		std::vector<int64_t> s;
		if (v.t == Value::Arr) for (const Value &x : *v.arr) s.push_back(int_arg(at, x, what));
		else if (v.t == Value::Tensor && v.ten.sym) not_lowered(at, what + " that depends on the data (a shape must be known when the program is built)");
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
			return Value::tensor(lowering ? to_sym(r) : r);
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
		if (x.t == Value::Tensor && x.ten.mask) x = unmask_for_reduce(at, f, x, a);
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
		auto ax = [&]() { std::vector<int64_t> s2; for (int64_t x2 : axes) s2.push_back(x2 + lb); return s2; };   /* (lowering: after the loop axes) */
		if (f == "sum" || f == "mean") {
			r = prim(at, { tv }, [&](std::vector<Opd> &o) { return B->sum(o[0].e, ax(), keep); }, false);
			if (f == "mean") r = binop(at, "/", r, Value::num_i(count));
		} else if (f == "max") {
			if (t.dt == SK_BOOL) r = prim(at, { tv }, [&](std::vector<Opd> &o) { std::vector<int64_t> a2 = ax(); return B->cast(B->reduce("max", B->cast(o[0], SK_INT8), &a2, keep), SK_BOOL); }, false);
			else r = prim(at, { tv }, [&](std::vector<Opd> &o) { std::vector<int64_t> a2 = ax(); return B->reduce("max", o[0].e, &a2, keep); }, false);
		} else {   /* min: max of the negation (floats), of the complement (integers) */
			if (is_float(t.dt)) r = prim(at, { tv }, [&](std::vector<Opd> &o) { std::vector<int64_t> a2 = ax(); return B->un("neg", B->reduce("max", B->un("neg", o[0]), &a2, keep)); }, false);
			else if (t.dt == SK_BOOL) r = prim(at, { tv }, [&](std::vector<Opd> &o) { std::vector<int64_t> a2 = ax(); return B->cast(B->un("neg", B->reduce("max", B->un("neg", B->cast(o[0], SK_INT8)), &a2, keep)), SK_BOOL); }, false);
			else r = bitnot(at, prim(at, { bitnot(at, tv) }, [&](std::vector<Opd> &o) { std::vector<int64_t> a2 = ax(); return B->reduce("max", o[0].e, &a2, keep); }, false));
		}
		if (weak && r.t == Value::Tensor && r.ten.shape.empty()) return weaken(r.ten);
		return r;
	}

	Value keyed_reduce(Node *at, const std::string &f, const Value &x, Args &a)
	{
		only(at, f, a, 2, 2, {});
		int64_t n = int_arg(at, a.pos[1], f + "(n)");
		if (n < 0) fail("run", at, f + "(n) with a negative n " + std::to_string(n));
		if (lowering) return keyed_reduce_sym(at, f, x, n);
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
			return Value::tensor(element_any(t, f == "firstElement" ? 0 : t.shape[0] - 1));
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
		return Value::tensor(take_axis_any(t, ax, pos));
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
			for (const Value &v : a.pos) if (v.t == Value::Tensor && v.ten.sym) not_lowered(at, "fma(): libskein's core has no fused multiply-add (one rounding)");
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
			Ten z = make(dt, shape_arg(at, a.pos[0], "zeros()"));
			return Value::tensor(lowering ? to_sym(z) : z);
		}
		if (f == "range") {
			only(at, f, a, 1, 1, {});
			int64_t n = int_arg(at, a.pos[0], "range(n)");
			if (n < 0) fail("run", at, "range(" + std::to_string(n) + "): a negative length");
			Ten r = make(SK_INT64, { n });
			for (int64_t i = 0; i < n; i++) ((int64_t *)wdata(r))[i] = i;
			return Value::tensor(lowering ? to_sym(r) : r);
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
			if (t.sym) not_lowered(at, "bitcast(): libskein's core has no bitcast operation");
			Ten r = t; r.dt = dt;
			return Value::tensor(r);
		}
		if (int dt = dt_of_name(f); dt >= 0) { only(at, f, a, 1, 1, {}); return convert(at, a.pos[0], dt); }
		if (f == "rows" || f == "columns") {
			only(at, f, a, 1, 1, {});
			const Value &x = a.pos[0];
			if (x.t != Value::Tensor || x.ten.shape.size() != 2) fail("build", at, f + "() needs a 2-d tensor, got " + describe(x));
			if (f == "rows") return x;
			return prim(at, { x }, [&](std::vector<Opd> &o) { std::vector<int64_t> q; for (int i = 0; i < lb; i++) q.push_back(i); q.push_back(lb + 1); q.push_back(lb); return B->permute(o[0].e, q); }, false);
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
			return Value::tensor(gather_any(t, off));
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
			if (r.sym) { std::vector<int64_t> s2 = r.batch; s2.insert(s2.end(), r.shape.begin(), r.shape.end()); r.sym = reshape(r.sym, s2); }
			return Value::tensor(r);
		}
		if (f == "reshape") {   /* reshape(x, [sizes]): row-major, one size may be -1 (what the others leave) */
			only(at, f, a, 2, 2, {});
			if (a.pos[0].t != Value::Tensor) fail("build", at, "reshape() needs a tensor, got " + describe(a.pos[0]));
			const Ten &x = a.pos[0].ten;
			if (x.mask) not_lowered(at, "reshape() of a conditional yield (its length depends on the data)");
			std::vector<int64_t> s;
			const Value &sv = a.pos[1];
			if (sv.t == Value::Arr) for (const Value &v : *sv.arr) s.push_back(int_arg(at, v, "reshape(shape)"));
			else fail("build", at, "reshape(x, shape): the shape must be an array of sizes, got " + describe(sv));
			int64_t known = 1, free_ = -1;
			for (size_t k = 0; k < s.size(); k++) {
				if (s[k] == -1 && free_ < 0) { free_ = (int64_t)k; continue; }
				if (s[k] < 0) fail("build", at, "reshape(): a size " + std::to_string(s[k]) + " (only one size may be -1)");
				known *= s[k];
			}
			if (free_ >= 0) { if (known == 0 || x.n() % known) fail("build", at, "reshape(): " + describe(a.pos[0]) + " has " + std::to_string(x.n()) + " elements, which " + shape_str(s) + " cannot hold"); s[(size_t)free_] = x.n() / known; known *= s[(size_t)free_]; }
			if (known != x.n()) fail("build", at, "reshape(): " + describe(a.pos[0]) + " has " + std::to_string(x.n()) + " elements, " + shape_str(s) + " holds " + std::to_string(known));
			Ten r = x;
			r.shape = s;
			if (r.sym) r.sym = reshape(r.sym, cat(r.batch, s));
			return Value::tensor(r);
		}
		if (f == "permute") {   /* permute(x, [axes]): axis k of the result is axis axes[k] of x */
			only(at, f, a, 2, 2, {});
			if (a.pos[0].t != Value::Tensor) fail("build", at, "permute() needs a tensor, got " + describe(a.pos[0]));
			size_t nd = a.pos[0].ten.shape.size();
			std::vector<int64_t> p;
			if (a.pos[1].t == Value::Arr) for (const Value &v : *a.pos[1].arr) p.push_back(int_arg(at, v, "permute(axes)"));
			else fail("build", at, "permute(x, axes): the axes must be an array, got " + describe(a.pos[1]));
			std::vector<bool> seen(nd, false);
			if (p.size() != nd) fail("build", at, "permute(): " + std::to_string(p.size()) + " axes for " + describe(a.pos[0]));
			for (int64_t &ax : p) {
				if (ax < -(int64_t)nd || ax >= (int64_t)nd) fail("build", at, "permute(): axis " + std::to_string(ax) + " is out of range for " + describe(a.pos[0]));
				if (ax < 0) ax += (int64_t)nd;
				if (seen[(size_t)ax]) fail("build", at, "permute(): axis " + std::to_string(ax) + " twice");
				seen[(size_t)ax] = true;
			}
			return prim(at, { a.pos[0] }, [&](std::vector<Opd> &op) { std::vector<int64_t> q; for (int i = 0; i < lb; i++) q.push_back(i); for (int64_t x : p) q.push_back(x + lb); return B->permute(op[0].e, q); }, false);
		}
		if (f == "concat") {   /* concat([a, b, ...], axis: 0): the tensors joined along an axis; the other sizes equal */
			only(at, f, a, 1, 1, { "axis" });
			if (a.pos[0].t != Value::Arr || a.pos[0].arr->empty()) fail("build", at, "concat() takes an array of tensors, got " + describe(a.pos[0]));
			const std::vector<Value> &xs = *a.pos[0].arr;
			for (const Value &v : xs) if (v.t != Value::Tensor) fail("build", at, "concat(): an element is " + describe(v) + ", not a tensor");
			const Ten &x0 = xs[0].ten;
			int64_t ax = axis_arg(at, a, x0.shape.size(), 0);
			for (const Value &v : xs) {
				if (v.ten.mask) not_lowered(at, "concat() of a conditional yield (its length depends on the data)");
				if (v.ten.dt != x0.dt) fail("build", at, "concat(): " + describe(v) + " and " + describe(xs[0]) + " (conversion is explicit)");
				bool ok = v.ten.shape.size() == x0.shape.size();
				for (size_t k = 0; ok && k < x0.shape.size(); k++) if ((int64_t)k != ax && v.ten.shape[k] != x0.shape[k]) ok = false;
				if (!ok) fail("build", at, "concat() along axis " + std::to_string(ax) + ": " + describe(xs[0]) + " and " + describe(v) + " differ on another axis");
			}
			bool sym = false;
			std::vector<int64_t> bt;
			for (const Value &v : xs) if (v.ten.sym) { sym = true; bt = batch_of(bt, v.ten.batch); }
			if (!sym) return prim(at, xs, [&](std::vector<Opd> &op) { std::vector<Ref> r; for (Opd &o : op) r.push_back(o.e); return B->concat(r, ax); }, false);
			std::vector<Ref> parts;
			for (const Value &v : xs) {   /* (each with the loops' axes of all: broadcast where it is the same for every element) */
				Ten t = to_sym(v.ten);
				std::vector<int64_t> tb = t.batch;
				tb.resize(bt.size(), 1);
				Ref e = reshape(expr_of(t), cat(tb, t.shape));
				parts.push_back(bcast(e, cat(bt, t.shape)));
			}
			return Value::tensor(of_expr(B->concat(parts, ax + (int64_t)bt.size()), bt.size()));
		}
		if (f == "compress") {
			only(at, f, a, 2, 2, {});
			const Value &x = a.pos[0], &mask = a.pos[1];
			if (x.t != Value::Tensor || x.ten.shape.empty()) fail("build", at, "compress() needs a tensor of at least one dimension");
			if (mask.t != Value::Tensor || mask.ten.dt != SK_BOOL || mask.ten.shape.size() != 1 || mask.ten.shape[0] != x.ten.shape[0])
				fail("build", at, "compress(mask) needs a 1-d Bool mask as long as the first axis (" + std::to_string(x.ten.shape[0]) + "), got " + describe(mask));
			if (mask.ten.sym) not_lowered(at, "compress() by a mask computed from the data (its length depends on the data)");
			std::vector<int64_t> pos;
			for (int64_t i = 0; i < x.ten.shape[0]; i++) if (mask.ten.data()[i]) pos.push_back(i);
			return Value::tensor(take_axis_any(x.ten, 0, pos));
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
		struct Group { std::vector<size_t> axes; std::vector<int64_t> dims; std::vector<std::vector<int64_t>> tuples; std::vector<Ten> sym; };   /* sym: lowering, positions from the data (per axis) */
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
			if (v.ten.sym) return;
			for (int64_t k = 0; k < v.ten.n(); k++) { int64_t p = geti(v.ten, k); check_pos(n, p, len); out.push_back(p); }
		};
		bool any_sym = false;
		auto sympos = [&](Node *n, const Value &v, int64_t len, Group &g) {   /* lowering: positions computed in the graph, checked when it runs */
			if (!(v.t == Value::Tensor && v.ten.sym)) { g.sym.push_back(Ten()); return; }
			if (v.ten.mask) not_lowered(n, "an index that is a conditional yield (its length depends on the data)");
			any_sym = true;
			Ten idx = v.ten;
			if (idx.dt != SK_INT64) idx = prim(n, { v }, [&](std::vector<Opd> &o) { return B->cast(o[0], SK_INT64); }).ten;
			idx.weak = false;
			check_positions(n, idx, len);
			g.sym.push_back(idx);
		};
		for (size_t q = 0; q < items.size(); q++) {
			Node *it = items[q];
			if (it->k == K::Ellipsis) { size_t rest = nd - used; for (size_t r = 0; r < rest; r++) { full(axis++); groups.back().sym.push_back(Ten()); } continue; }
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
					sympos(it, src[s], x.shape[axis + s], g);
					if (s == 0) g.dims = dims;
					else if (dims != g.dims) fail("build", it, "zip() inside brackets pairs indices of equal shapes, got " + shape_str(g.dims) + " and " + shape_str(dims));
					cols.push_back(pos);
					g.axes.push_back(axis + s);
				}
				if (any_sym) for (size_t s2 = 0; s2 < src.size(); s2++) if (!g.sym[s2].sym) g.sym[s2] = to_sym(tuple_tensor(cols[s2], g.dims));
				for (size_t e = 0; e < cols[0].size(); e++) { std::vector<int64_t> t; for (auto &c : cols) t.push_back(c[e]); g.tuples.push_back(t); }
				groups.push_back(g);
				axis += k;
				continue;
			}
			int64_t len = x.shape[axis];
			if (it->x->k == K::Lambda) {   /* a predicate over the elements along this axis */
				if (items.size() != 1) fail("build", it, "a predicate must be the only index (x[v => ...])");
				if (x.sym) not_lowered(it, "a predicate in brackets selects a number of elements that depends on the data (assigning through it is lowered: x[v => ...] = e)");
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
			sympos(it, v, len, g);
			for (int64_t p : pos) g.tuples.push_back({ p });
			groups.push_back(g);
			axis++;
		}
		while (axis < nd) { full(axis++); groups.back().sym.push_back(Ten()); }
		for (auto &g : groups) if (g.sym.empty()) g.sym.push_back(Ten());
		std::vector<int64_t> shape;
		for (auto &g : groups) shape.insert(shape.end(), g.dims.begin(), g.dims.end());
		std::vector<int64_t> st = strides_of(x.shape);
		if (any_sym) {   /* lowering: the flat positions as an expression, a sum of one term per axis (each in its group's place) */
			size_t nb = 0, before = 0;
			for (auto &g : groups) for (auto &t : g.sym) if (t.sym) nb = std::max(nb, t.batch.size());
			Ref acc;
			for (auto &g : groups) {
				for (size_t j = 0; j < g.axes.size(); j++) {
					Ten t = g.sym[j].sym ? g.sym[j] : to_sym(tuple_tensor([&] { std::vector<int64_t> c; for (auto &tu : g.tuples) c.push_back(tu[j]); return c; }(), g.dims));
					std::vector<int64_t> s2 = t.batch;
					s2.resize(nb, 1);
					for (size_t k = 0; k < before; k++) s2.push_back(1);
					s2.insert(s2.end(), g.dims.begin(), g.dims.end());
					for (size_t k = before + g.dims.size(); k < shape.size(); k++) s2.push_back(1);
					Ref term = B->mul(Opd(reshape(t.sym, s2)), Opd(st[g.axes[j]]));
					acc = acc ? B->add(Opd(acc), Opd(term)) : term;
				}
				before += g.dims.size();
			}
			if (!acc) return make(SK_INT64, {});
			std::vector<int64_t> fs;
			{ Ten a0 = of_expr(acc, nb); fs = a0.batch; }
			fs.insert(fs.end(), shape.begin(), shape.end());
			return of_expr(bcast(acc, fs), nb);
		}
		Ten off = make(SK_INT64, shape);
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
		if (x.ten.mask) not_lowered(n, "indexing a conditional yield (its length depends on the data)");
		/* lowering: x[i] of positions along the first axis (an embedding's rows at the tokens): take() along that axis, not a gather of the
		 * flattened x at element offsets (round 72: a backend that computes integers in Float32, ggml, rounded those offsets past 2^24, and
		 * flattening a weight copies it) */
		if (x.ten.sym && x.ten.batch.empty() && !x.ten.shape.empty() && n->v.size() == 1 && n->v[0]->k == K::At && axes_of(n->v[0]) == 1 && n->v[0]->x->k != K::Lambda) {
			int64_t len = x.ten.shape[0];
			last_len.push_back(len);
			Value p = eval(n->v[0]->x, env);
			last_len.pop_back();
			Ten idx;
			bool one = false;
			if (p.t == Value::Num && p.isint) {
				if (p.i < 0 || p.i >= len) offsets(n, x.ten, n->v, env);   /* (its error) */
				idx = make(SK_INT64, { 1 });
				((int64_t *)wdata(idx))[0] = p.i;
				one = true;
			} else if (p.t == Value::Tensor && is_int(p.ten.dt) && p.ten.batch.empty() && !p.ten.mask) {
				idx = p.ten;
				if (idx.sym) {
					if (idx.dt != SK_INT64) idx = prim(n, { p }, [&](std::vector<Opd> &o) { return B->cast(o[0], SK_INT64); }).ten;
					idx.weak = false;
					check_positions(n->v[0], idx, len);
				} else {
					for (int64_t k = 0; k < idx.n(); k++) if (geti(idx, k) < 0 || geti(idx, k) >= len) offsets(n, x.ten, n->v, env);   /* (its error) */
				}
			}
			if (idx.buf || idx.sym) {
				std::vector<int64_t> shape = one ? std::vector<int64_t>{} : idx.shape;
				shape.insert(shape.end(), x.ten.shape.begin() + 1, x.ten.shape.end());
				Ten is = to_sym(idx);
				Ref e = B->take(x.ten.sym, Opd(reshape(is.sym, { is.n() })), 0);
				return Value::tensor(of_expr(reshape(e, shape), 0));
			}
		}
		return Value::tensor(gather_any(x.ten, offsets(n, x.ten, n->v, env)));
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
				data = Value::tensor(gather_any(data.ten, o));
				off = Value::tensor(gather_any(off.ten, o));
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
				return prim(n, { o }, [&](std::vector<Opd> &op) { std::vector<int64_t> q; for (int i = 0; i < lb; i++) q.push_back(i); for (int64_t x : p) q.push_back(x + lb); return B->permute(op[0].e, q); }, false);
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
		if (lowering && root.ten.sym && t->k == K::Index && t->x == top && t->v.size() == 1 && t->v[0]->k == K::At && t->v[0]->x->k == K::Lambda)
			return assign_pred(n, env, p, root.ten, v, op, t->v[0]);
		/* lowering: x[i] = v of rows along the first axis (a cache's rows: cache[pos + range(t)] = rows): update_slice for one position known
		 * when building, set_rows for positions; not a set of the flattened x at element offsets (round 73: set_rows of a [layers, cap, hk, d]
		 * cache at 131072 offsets compares every offset with every element) */
		if (lowering && op.empty() && t->k == K::Index && t->x == top && t->v.size() == 1 && t->v[0]->k == K::At && axes_of(t->v[0]) == 1 && t->v[0]->x->k != K::Lambda
		    && root.ten.batch.empty() && !root.ten.shape.empty() && !root.ten.mask && (v.t != Value::Tensor || (v.ten.batch.empty() && !v.ten.mask))) {
			int64_t len = root.ten.shape[0];
			last_len.push_back(len);
			Value pv = eval(t->v[0]->x, env);
			last_len.pop_back();
			std::vector<int64_t> rest(root.ten.shape.begin() + 1, root.ten.shape.end());
			Ten r0 = to_sym(root.ten);
			if (pv.t == Value::Num && pv.isint && pv.i >= 0 && pv.i < len) {
				Ten val = to_sym(conform(n, v, root.ten.dt, rest, "the assigned value"));
				std::vector<bld::Item> st(root.ten.shape.size(), bld::Item((int64_t)0));
				st[0] = bld::Item(pv.i);
				Ref nr = B->update_slice(expr_of(r0), reshape(expr_of(val), cat({ 1 }, rest)), st);
				place_set(n, env, p, Value::tensor(of_expr(nr, 0)));
				return Value::tensor(val);
			}
			if (pv.t == Value::Tensor && is_int(pv.ten.dt) && pv.ten.batch.empty() && !pv.ten.mask && pv.ten.shape.size() == 1) {
				Ten idx = pv.ten;
				int64_t m = idx.shape[0];
				if (idx.sym) {
					if (idx.dt != SK_INT64) idx = prim(t, { pv }, [&](std::vector<Opd> &o) { return B->cast(o[0], SK_INT64); }).ten;
					idx.weak = false;
					check_positions(t->v[0], idx, len);
					Ref cnt = B->apply("scatter_add", { Opd(B->full({ bld::Item(len) }, Opd((int64_t)0), SK_INT64)), Opd(expr_of(idx)), Opd(B->full({ bld::Item(m) }, Opd((int64_t)1), SK_INT64)) }, { Builder::a_int("axis", 0) });
					add_check(n, of_expr(B->less(Opd((int64_t)1), Opd(cnt)), 0), Ten(), [](int64_t) { return std::string("x[...] = v selects one position twice: plain assignment needs distinct positions (op= combines duplicates)"); });
				} else {
					std::set<int64_t> seen;
					for (int64_t k = 0; k < m; k++) {
						int64_t q = geti(idx, k);
						if (q < 0 || q >= len) { offsets(n, root.ten, t->v, env); break; }   /* (its error) */
						if (!seen.insert(q).second) fail("run", n, "x[...] = v selects one position twice: plain assignment needs distinct positions (op= combines duplicates)");
					}
				}
				Ten val = to_sym(conform(n, v, root.ten.dt, cat({ m }, rest), "the assigned value"));
				Ref nr = B->apply("set_rows", { Opd(expr_of(r0)), Opd(expr_of(to_sym(idx))), Opd(expr_of(val)) });
				place_set(n, env, p, Value::tensor(of_expr(nr, 0)));
				return Value::tensor(val);
			}
		}
		Ten off = chain_offsets(t, top, root.ten, env);
		if (lowering && (root.ten.sym || off.sym || (v.t == Value::Tensor && v.ten.sym))) {
			if (op.empty() && !off.sym) {
				std::set<int64_t> seen;
				for (int64_t k = 0; k < off.n(); k++) if (!seen.insert(((const int64_t *)off.data())[k]).second) fail("run", n, "x[...] = v selects one position twice: plain assignment needs distinct positions (op= combines duplicates)");
			}
			Ten nr = scatter_into(n, root.ten, off, conform(n, v, root.ten.dt, off.shape, "the assigned value"), op);
			place_set(n, env, p, Value::tensor(nr));
			return Value::tensor(gather_any(nr, off));
		}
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
		for (const Ten &mk : col.masks) if (mk.sym) not_lowered(n, "a conditional yield in a loop over an array (its length depends on the data)");
		for (const KeyedItem &it : col.keyed) out.keyed.push_back(it);
		col.keyed.clear();
		out.yields = col.plain;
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
				if (ref_off.sym) not_lowered(n->x, "& over a view chosen by the data");
				std::set<int64_t> seen;
				for (int64_t k = 0; k < ref_off.n(); k++) if (!seen.insert(((const int64_t *)ref_off.data())[k]).second) fail("run", n->x, "& over a view that holds one position twice: the write-backs would collide");
				by_offsets = true;
				srcv = Value::tensor(gather_any(ref_root, ref_off));
			} else if (root.t == Value::Arr && top == n->x) {
				srcv = root;
			} else fail("build", n->x, std::string("& needs a tensor or an array variable, got ") + kind_name(root));
		} else srcv = eval(n->x, env);
		src = source(n->x, srcv);
		if (lowering) {
			bool arrays = true, tensors = true;
			for (const Value &c : src.parts) { if (c.t == Value::Tensor) arrays = false; else tensors = false; }
			if (tensors) {
				bool seq = n->flag;
				for (auto &st : n->state) if (st.op == "merge") seq = true;
				return seq ? loop_scan(n, env, src, srcv, by_offsets, ref_off, ref_root, rp) : loop_batched(n, env, src, srcv, by_offsets, ref_off, ref_root, rp);
			}
			if (!arrays) not_lowered(n->x, "zip() of an array and a tensor");
		}

		std::vector<Value> initial;
		for (auto &s : n->state) { Value *v = env.find(s.name); initial.push_back(v ? *v : Value()); }
		LoopOut out = run_elements(n, env, src, 0, src.n, by_offsets ? &ref_off : nullptr, by_offsets ? &ref_root : nullptr);
		bool merged = false;
		for (auto &s : n->state) if (s.op == "merge") merged = true;
		if (opt.merge_check && merged && !n->flag && !lowering) merge_check(n, env, src, out, initial, by_offsets ? &ref_off : nullptr, by_offsets ? &ref_root : nullptr);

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
		bool syms = false;
		for (const Value &y : ys) { parts.push_back(conform(n, y, dt, eshape, "a yielded value")); if (parts.back().sym) syms = true; }
		if (syms) return Value::tensor(stack_sym(parts, eshape));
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
			Ten mask = path.empty() ? Ten() : path.back();
			if (s->y) {
				Value k = eval(s->y, env);
				int64_t key = 0;
				if (k.t == Value::Num && k.isint) key = k.i;
				else if (k.t == Value::Tensor && k.ten.shape.empty() && is_int(k.ten.dt) && k.ten.sym) {}
				else if (k.t == Value::Tensor && k.ten.shape.empty() && is_int(k.ten.dt)) key = geti(k.ten, 0);
				else fail("build", s->y, "a key must be an integer, got " + describe(k));
				collectors.back()->keyed.push_back({ key, v, s, k, mask });
			} else { collectors.back()->plain.push_back(v); collectors.back()->masks.push_back(mask); }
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
			Value c = eval(n->x, env);
			if (c.t == Value::Tensor && c.ten.sym) return if_sym(n, env, c);
			if (condition(n->x, c)) return eval_block(n->y, env);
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

	/* =============================================================================================================================
	 * lowering: the same walk over the tree, building one graph of libskein expressions (RunOptions::lower). Tensors are expressions
	 * (Ten::sym); helper tensors (positions, offsets) stay on the host. A parallel foreach is batched: its body is built once, with
	 * the loop's axis in front of every value that depends on the element (Ten::batch: one axis per enclosing loop, 1 where a value
	 * is the same for every element). A sequential foreach, or one with a merge rule, is sk_scan (its first iteration built as the
	 * interpreter runs it, which fixes the types of its state). An if on data builds both branches and selects (a run error in one
	 * branch becomes a check of the condition). Checks that depend on the data (positions, keys) are extra outputs, read after the
	 * run. What can't be lowered yet is a build error that says "not lowered yet".
	 * ============================================================================================================================= */

	[[noreturn]] void not_lowered(const Node *at, const std::string &what) { fail("build", at, "not lowered yet: " + what); }

	std::vector<int64_t> dims_of(const Ten &t) { std::vector<int64_t> s2 = t.batch; s2.insert(s2.end(), t.shape.begin(), t.shape.end()); return s2; }
	Ref reshape(const Ref &e, const std::vector<int64_t> &s2) { bld::Items it; for (int64_t d : s2) it.push_back(bld::Item(d)); return B->reshape(Opd(e), it); }
	Ref bcast(const Ref &e, const std::vector<int64_t> &s2)
	{
		sk_expr_info i; sk_expr_get_info(e.p, &i);
		std::vector<int64_t> have;
		for (int d = 0; d < i.ndim; d++) have.push_back(i.dims[d].value);
		if (have == s2) return e;
		bld::Items it; for (int64_t d : s2) it.push_back(bld::Item(d));
		return B->broadcast_to(Opd(e), it);
	}
	Ref expr_of(const Ten &t) { return t.sym ? t.sym : constant(t); }
	Ten of_expr(const Ref &e, size_t nb, bool weak = false)
	{
		sk_expr_info i; sk_expr_get_info(e.p, &i);
		Ten t; t.dt = i.dtype; t.sym = e; t.weak = weak;
		for (int d = 0; d < i.ndim; d++) ((size_t)d < nb ? t.batch : t.shape).push_back(i.dims[d].value);
		return t;
	}
	Ten to_sym(const Ten &t) { return t.sym ? t : of_expr(constant(t), 0); }
	/* t with nb loop axes (1 where it has none) and its element padded to rank r with leading 1s */
	Ref lifted(const Ten &t, size_t nb, size_t r)
	{
		std::vector<int64_t> s2 = t.batch;
		if (s2.size() > nb) bld::raise(SK_E_INTERNAL, "a value with more loop axes than the code around it");
		s2.resize(nb, 1);
		for (size_t k = t.shape.size(); k < r; k++) s2.push_back(1);
		s2.insert(s2.end(), t.shape.begin(), t.shape.end());
		Ref e = expr_of(t);
		return s2 == dims_of(t) ? e : reshape(e, s2);
	}
	/* the loop axes two values broadcast to */
	static std::vector<int64_t> batch_of(std::vector<int64_t> a, std::vector<int64_t> b)
	{
		size_t n = std::max(a.size(), b.size());
		a.resize(n, 1); b.resize(n, 1);
		for (size_t k = 0; k < n; k++) a[k] = std::max(a[k], b[k]);
		return a;
	}
	static std::vector<int64_t> cat(std::vector<int64_t> a, const std::vector<int64_t> &b) { a.insert(a.end(), b.begin(), b.end()); return a; }
	Ten tuple_tensor(const std::vector<int64_t> &vals, const std::vector<int64_t> &shape)
	{
		Ten t = make(SK_INT64, shape);
		if (!vals.empty()) memcpy(wdata(t), vals.data(), vals.size() * 8);
		return t;
	}
	/* an Int64 tensor of the shape bt + [1] * rank holding k * per at loop position k (flat positions per loop element) */
	Ten base_offsets(const std::vector<int64_t> &bt, size_t rank, int64_t per)
	{
		std::vector<int64_t> s2 = bt;
		for (size_t k = 0; k < rank; k++) s2.push_back(1);
		Ten t = make(SK_INT64, s2);
		for (int64_t k = 0; k < t.n(); k++) ((int64_t *)wdata(t))[k] = k * per;
		return t;
	}
	int promote(const Node *at, int a, int b)
	{
		sk_dtype r;
		if (sk_dtype_promote((sk_dtype)a, (sk_dtype)b, &r) != SK_OK) fail("build", at, std::string("no common dtype for ") + dt_short(a) + " and " + dt_short(b));
		return r;
	}
	/* the dtype a weak number of dtype w takes next to tensors of dtype p (libskein's rule) */
	int weak_target(const Node *at, int p, int w)
	{
		if (is_int(w)) return p == SK_BOOL ? SK_INT64 : p;
		if (is_float(w)) return is_float(p) ? p : promote(at, p, SK_FLOAT64);
		return w;   /* a Bool stays a Bool (a condition) */
	}

	Value prim_sym(const Node *at, const std::vector<Value> &ops, const std::function<Ref(std::vector<Opd> &)> &build, bool ew)
	{
		size_t nb = 0, r = 0;
		bool all_weak = true;
		int p = -1;
		for (const Value &v : ops) {
			if (v.t != Value::Tensor) continue;
			if (v.ten.mask) not_lowered(at, "a conditional yield used as a tensor (a filter: its length depends on the data); sum, max, min and mean consume one");
			nb = std::max(nb, v.ten.batch.size());
			r = std::max(r, v.ten.shape.size());
			if (!v.ten.weak) { all_weak = false; p = p < 0 ? v.ten.dt : promote(at, p, v.ten.dt); }
		}
		try {
			std::vector<Opd> o;
			for (const Value &v : ops) {
				if (v.t != Value::Tensor) { o.push_back(v.t == Value::Boolw ? Opd(v.b) : v.isint ? Opd(v.i) : Opd(v.d)); continue; }
				Ref e = lifted(v.ten, nb, ew ? r : v.ten.shape.size());
				if (v.ten.weak && !all_weak) { int t = weak_target(at, p, v.ten.dt); if (t != v.ten.dt) e = B->cast(Opd(e), t); }
				o.push_back(Opd(e));
			}
			lb = (int)nb;
			Ref e = build(o);
			lb = 0;
			return Value::tensor(of_expr(e, nb, all_weak));
		} catch (Fail &f) { lb = 0; fail("build", at, f.msg); }
	}

	/* a @ b with loop axes: vectors as matrices of one row or column, then those axes removed */
	Value matmul_sym(const Node *at, const Value &a, const Value &b)
	{
		Ten x = a.ten, y = b.ten;
		if (x.shape.empty() || y.shape.empty()) fail("build", at, "@ needs tensors of at least one dimension, got " + describe(a) + " @ " + describe(b));
		bool xv = x.shape.size() == 1, yv = y.shape.size() == 1;
		if (xv) x = of_expr(reshape(expr_of(x), cat(x.batch, { 1, x.shape[0] })), x.batch.size());
		if (yv) y = of_expr(reshape(expr_of(y), cat(y.batch, { y.shape[0], 1 })), y.batch.size());
		size_t r = std::max(x.shape.size(), y.shape.size());
		Value m = prim(at, { Value::tensor(x), Value::tensor(y) }, [&](std::vector<Opd> &o) {
			size_t nb = (size_t)lb;
			Ref e = B->matmul(Opd(lifted(of_expr(o[0].e, nb), nb, r)), Opd(lifted(of_expr(o[1].e, nb), nb, r)));
			return e;
		}, false);
		if (!xv && !yv) return m;
		std::vector<int64_t> s2 = m.ten.shape;
		if (yv) s2.pop_back();
		if (xv) s2.erase(s2.end() - 1 - (yv ? 0 : 1));
		return Value::tensor(of_expr(reshape(m.ten.sym, cat(m.ten.batch, s2)), m.ten.batch.size()));
	}

	/* a symbolic value as dtype dt broadcast to the element shape (its loop axes stay) */
	Ten conform_sym(const Node *at, const Value &v, int dt, const std::vector<int64_t> &shape, const std::string &what)
	{
		Ten t = v.ten;
		if (t.mask) not_lowered(at, what + ": a conditional yield (its length depends on the data)");
		if (t.weak) {
			if (is_float(t.dt) && !is_float(dt)) fail("build", at, what + ": a float into " + dt_short(dt) + " elements (conversion is explicit: " + dt_short(dt) + "(...))");
			if (t.dt != dt) t = of_expr(B->cast(Opd(t.sym), dt), t.batch.size());
		} else if (t.dt != dt) fail("build", at, what + ": a " + describe(v) + " into " + dt_short(dt) + " elements (conversion is explicit: " + dt_short(dt) + "(...))");
		if (t.shape == shape) return t;
		size_t r = std::max(t.shape.size(), shape.size());
		bool ok = t.shape.size() <= shape.size();
		for (size_t k = 0; ok && k < t.shape.size(); k++) { int64_t a = t.shape[t.shape.size() - 1 - k], b = shape[shape.size() - 1 - k]; if (a != b && a != 1) ok = false; }
		if (!ok) fail("build", at, what + ": a value of shape " + shape_str(t.shape) + " does not broadcast to " + shape_str(shape));
		std::vector<int64_t> bt = t.batch;
		return of_expr(bcast(lifted(t, bt.size(), r), cat(bt, shape)), bt.size());
	}

	Ten take_axis_any(const Ten &t, size_t axis, const std::vector<int64_t> &pos)
	{
		if (!t.sym) return take_axis(t, axis, pos);
		if (t.mask) bld::raise(SK_E_VALUE, "a conditional yield (its length depends on the data)");
		size_t nb = t.batch.size();
		return of_expr(B->take(t.sym, Opd(constant(tuple_tensor(pos, { (int64_t)pos.size() }))), (int64_t)(nb + axis)), nb);
	}
	Ten element_any(const Ten &t, int64_t i)
	{
		if (!t.sym) return element(t, i);
		Ten r = take_axis_any(t, 0, { i });
		std::vector<int64_t> s2 = r.batch;
		s2.insert(s2.end(), r.shape.begin() + 1, r.shape.end());
		return of_expr(reshape(r.sym, s2), r.batch.size());
	}
	/* the elements of x at the flat positions off (off's shape; either may have loop axes) */
	Ten gather_any(const Ten &x, const Ten &off)
	{
		if (!x.sym && !off.sym) return gather(x, off);
		int64_t N = x.n();
		bool varies = false;
		for (int64_t d : x.batch) if (d != 1) varies = true;
		if (!varies) return of_expr(B->take(reshape(expr_of(x), { N }), Opd(expr_of(off)), 0), off.batch.size());
		size_t nb = std::max(x.batch.size(), off.batch.size());
		std::vector<int64_t> xb = x.batch, bt = batch_of(x.batch, off.batch);
		xb.resize(nb, 1);
		Ref xf = reshape(bcast(reshape(expr_of(x), cat(xb, { N })), cat(bt, { N })), { numel(bt) * N });
		Ref o = B->add(Opd(lifted(off, nb, off.shape.size())), Opd(constant(base_offsets(bt, off.shape.size(), N))));
		return of_expr(B->take(xf, Opd(o), 0), nb);
	}
	/* root with the flat positions off set to (op "") or combined with (op "+", "-": a scatter-add) val (off's shape) */
	Ten scatter_into(const Node *at, const Ten &root, const Ten &off, const Ten &val, const std::string &op)
	{
		int64_t N = root.n(), M = off.n();
		size_t nb = std::max({ root.batch.size(), off.batch.size(), val.batch.size() });
		std::vector<int64_t> bt = batch_of(batch_of(root.batch, off.batch), val.batch);
		bt.resize(nb, 1);
		int64_t Bt = numel(bt);
		Ref rf = reshape(bcast(lifted(root, nb, root.shape.size()), cat(bt, root.shape)), { Bt * N });
		Ref idx = reshape(bcast(B->add(Opd(lifted(off, nb, off.shape.size())), Opd(constant(base_offsets(bt, off.shape.size(), N)))), cat(bt, off.shape)), { Bt * M });
		Ref vf = reshape(bcast(lifted(val, nb, off.shape.size()), cat(bt, off.shape)), { Bt * M });
		Ref nr;
		try {
			if (op.empty()) {
				if (off.sym) {   /* distinct positions: checked when the program runs */
					Ref cnt = B->apply("scatter_add", { Opd(B->full({ bld::Item(Bt * N) }, Opd((int64_t)0), SK_INT64)), Opd(idx), Opd(B->full({ bld::Item(Bt * M) }, Opd((int64_t)1), SK_INT64)) }, { Builder::a_int("axis", 0) });
					add_check(at, of_expr(B->less(Opd((int64_t)1), Opd(cnt)), 0), Ten(), [](int64_t) { return std::string("x[...] = v selects one position twice: plain assignment needs distinct positions (op= combines duplicates)"); });
				}
				nr = B->apply("set_rows", { Opd(rf), Opd(idx), Opd(vf) });
			} else if (op == "+" || op == "-") {
				nr = B->apply("scatter_add", { Opd(rf), Opd(idx), Opd(op == "-" ? B->un("neg", Opd(vf)) : vf) }, { Builder::a_int("axis", 0) });
			} else if (op == "max" || op == "min") {   /* x's own value takes part: the reduction of the updates (duplicates too), then with x */
				bool b8 = root.dt == SK_BOOL;
				Ref r8 = b8 ? B->cast(Opd(rf), SK_INT8) : rf, v8 = b8 ? B->cast(Opd(vf), SK_INT8) : vf;
				Ref sc = B->apply(op == "max" ? "scatter_max" : "scatter_min", { Opd(r8), Opd(idx), Opd(v8) }, { Builder::a_int("axis", 0) });
				if (op == "max") nr = B->maximum(Opd(r8), Opd(sc));
				else if (is_float(root.dt)) nr = B->un("neg", Opd(B->maximum(Opd(B->un("neg", Opd(r8))), Opd(B->un("neg", Opd(sc))))));   /* (NaN wins, as in maximum) */
				else nr = B->where(Opd(B->less(Opd(sc), Opd(r8))), Opd(sc), Opd(r8));
				if (b8) nr = B->cast(Opd(nr), SK_BOOL);
			} else {
				if (off.sym) not_lowered(at, "x[i] " + op + "= v with positions from the data (libskein's core scatters by adding or setting)");
				std::set<int64_t> seen;
				for (int64_t k = 0; k < off.n(); k++) if (!seen.insert(((const int64_t *)off.data())[k]).second) not_lowered(at, "x[i] " + op + "= v with a position twice (combined in order)");
				Value g = Value::tensor(of_expr(B->take(rf, Opd(idx), 0), 0));
				Ten vflat = val;
				if (!val.sym && Bt == 1) vflat.shape = { M };   /* (a value known when building: its checks then too) */
				Value c = binop(at, op, g, !val.sym && Bt == 1 ? Value::tensor(vflat) : Value::tensor(of_expr(vf, 0)));
				Ten ct = conform(at, c, root.dt, { Bt * M }, "the combined value");
				nr = B->apply("set_rows", { Opd(rf), Opd(idx), Opd(expr_of(ct)) });
			}
		} catch (Fail &f) { fail("build", at, f.msg); }
		return of_expr(reshape(nr, cat(bt, root.shape)), nb);
	}

	/* ---- run checks of the lowered program ---- */

	Diag diag_at(const Node *n, const std::string &phase, const std::string &msg)
	{
		Diag d;
		d.severity = "error"; d.phase = phase; d.file = n && n->file ? n->file->path : (m.main ? m.main->path : "");
		d.line = n ? n->line : 0; d.col = n ? n->col : 0; d.message = msg;
		return d;
	}
	/* fails when the program runs if bad holds anywhere (where the ifs around it hold): msg of val there (the first such element) */
	void add_check(const Node *at, Ten bad, Ten val, std::function<std::string(int64_t)> msg) { add_check_d(diag_at(at, "run", ""), bad, val, msg); }
	void add_check_d(const Diag &d, Ten bad, Ten val, std::function<std::string(int64_t)> msg)
	{
		if (!path.empty()) bad = binop(nullptr, "&&", Value::tensor(bad), Value::tensor(path.back())).ten;
		if (!val.sym && !val.buf) val = make(SK_INT64, {});
		size_t nb = std::max(bad.batch.size(), val.batch.size()), r = std::max(bad.shape.size(), val.shape.size());
		Ref b = lifted(to_sym(bad), nb, r), v = lifted(to_sym(val), nb, r);
		if (val.dt != SK_INT64) v = B->cast(Opd(v), SK_INT64);
		Ref both = B->where(Opd(b), Opd(v), Opd(v));   /* (the shape both broadcast to) */
		sk_expr_info i; sk_expr_get_info(both.p, &i);
		std::vector<int64_t> s2;
		for (int k = 0; k < i.ndim; k++) s2.push_back(i.dims[k].value);
		checks.push_back({ d, bcast(b, s2), both, msg });
	}
	void check_positions(const Node *n, const Ten &idx, int64_t len)
	{
		Value iv = Value::tensor(idx);
		Value bad = binop(n, "||", prim2(n, "less", iv, Value::num_i(0)), not_(n, prim2(n, "less", iv, Value::num_i(len))));
		add_check(n, bad.ten, idx, [len](int64_t p) {
			if (p < 0) return "the position " + std::to_string(p) + " is negative (nothing counts from the end: use " + (p == -1 ? std::string("LAST") : "LAST - " + std::to_string(-p - 1)) + ")";
			return "the position " + std::to_string(p) + " is out of range for an axis of length " + std::to_string(len) + " (nothing is clamped)";
		});
	}
	void modulo_check(const Node *at, const Value &a, const Value &b)
	{
		auto isint = [](const Value &v) { return (v.t == Value::Num && v.isint) || (v.t == Value::Tensor && is_int(v.ten.dt)); };
		if (!isint(a) || !isint(b) || !((a.t == Value::Tensor && a.ten.sym) || (b.t == Value::Tensor && b.ten.sym))) return;
		if (b.t == Value::Num) { if (b.i == 0) fail("run", at, SK_MSG_MODULO_BY_ZERO); return; }
		if (!b.ten.sym) { for (int64_t k = 0; k < b.ten.n(); k++) if (geti(b.ten, k) == 0) fail("run", at, SK_MSG_MODULO_BY_ZERO); return; }
		add_check(at, prim2(at, "equal", b, Value::num_i(0)).ten, b.ten, [](int64_t) { return std::string(SK_MSG_MODULO_BY_ZERO); });
	}

	/* ---- floor, ceil, round (half to even), trunc in the graph ---- */
	Value rounding_sym(const Node *at, const Value &v, int mode)
	{
		auto fl = [&](const Value &x) { return prim(at, { x }, [&](std::vector<Opd> &o) { return B->bin("floor_divide", o[0], Opd(1.0)); }); };
		auto sel = [&](const Value &c, const Value &a, const Value &b) { return prim(at, { c, a, b }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); }); };
		Value f = fl(v);
		if (mode == 0) return f;
		Value c = prim1(at, "neg", fl(prim1(at, "neg", v)));
		if (mode == 1) return c;
		if (mode == 3) return sel(prim2(at, "less", v, Value::num_d(0.0)), c, f);
		Value d = binop(at, "-", v, f), f1 = binop(at, "+", f, Value::num_i(1));
		Value even = binop(at, "==", binop(at, "%", f, Value::num_d(2.0)), Value::num_d(0.0));
		return sel(binop(at, ">", d, Value::num_d(0.5)), f1, sel(binop(at, "==", d, Value::num_d(0.5)), sel(even, f, f1), f));
	}

	/* ---- if on data: both branches, then select ---- */

	bool same(const Value &a, const Value &b)
	{
		if (a.t != b.t) return false;
		switch (a.t) {
		case Value::Void: return true;
		case Value::Num: return a.isint == b.isint && (a.isint ? a.i == b.i : (a.d == b.d || (std::isnan(a.d) && std::isnan(b.d))));
		case Value::Boolw: return a.b == b.b;
		case Value::Tensor: return a.ten.sym ? a.ten.sym.p == b.ten.sym.p && a.ten.mask.p == b.ten.mask.p : a.ten.buf == b.ten.buf && a.ten.dt == b.ten.dt && a.ten.shape == b.ten.shape;
		case Value::Str: return a.str == b.str;
		case Value::DType: return a.dt == b.dt;
		case Value::Arr: case Value::Zip:
			if (a.arr == b.arr) return true;
			if (a.arr->size() != b.arr->size()) return false;
			for (size_t i = 0; i < a.arr->size(); i++) if (!same((*a.arr)[i], (*b.arr)[i])) return false;
			return true;
		case Value::Rec:
			if (a.rec == b.rec) return true;
			if (a.rec->size() != b.rec->size()) return false;
			for (size_t i = 0; i < a.rec->size(); i++) if ((*a.rec)[i].first != (*b.rec)[i].first || !same((*a.rec)[i].second, (*b.rec)[i].second)) return false;
			return true;
		case Value::Fn: return a.fn == b.fn;
		case Value::Keyed: return a.keyed == b.keyed;
		}
		return false;
	}
	Value choose(const Node *at, const Value &c, const Value &a, const Value &b)
	{
		if (same(a, b)) return a;
		if (a.t == Value::Rec && b.t == Value::Rec && a.rec->size() == b.rec->size()) {
			std::vector<std::pair<std::string, Value>> f;
			for (size_t i = 0; i < a.rec->size(); i++) {
				if ((*a.rec)[i].first != (*b.rec)[i].first) not_lowered(at, "an if on data whose branches give records of different fields");
				f.push_back({ (*a.rec)[i].first, choose(at, c, (*a.rec)[i].second, (*b.rec)[i].second) });
			}
			return Value::record(f);
		}
		if (a.t == Value::Arr && b.t == Value::Arr && a.arr->size() == b.arr->size()) {
			std::vector<Value> v;
			for (size_t i = 0; i < a.arr->size(); i++) v.push_back(choose(at, c, (*a.arr)[i], (*b.arr)[i]));
			return Value::array(v);
		}
		bool ta = a.t == Value::Tensor || a.weak(), tb = b.t == Value::Tensor || b.weak();
		if (!ta || !tb) not_lowered(at, std::string("an if on data that chooses between ") + kind_name(a) + " and " + kind_name(b));
		if ((a.t == Value::Tensor && a.ten.mask) || (b.t == Value::Tensor && b.ten.mask)) not_lowered(at, "an if on data that chooses between conditional yields");
		bool weak = (a.weak() || (a.t == Value::Tensor && a.ten.weak)) && (b.weak() || (b.t == Value::Tensor && b.ten.weak));
		Value r = prim(at, { c, a, b }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
		if (weak && r.ten.shape.empty()) r.ten.weak = true;
		return r;
	}
	Value if_sym(Node *n, Env &env, const Value &c)
	{
		if (c.ten.dt != SK_BOOL || !c.ten.shape.empty()) condition(n->x, c);   /* (its error) */
		Value notc = not_(n->x, c);
		Ten gthen = path.empty() ? c.ten : binop(n, "&&", Value::tensor(path.back()), c).ten;
		Ten gelse = path.empty() ? notc.ten : binop(n, "&&", Value::tensor(path.back()), notc).ten;
		auto snapshot = env.scopes;
		struct Branch { Value v; std::vector<std::map<std::string, Value>> scopes; bool dead = false; Diag err; };
		size_t nchecks = checks.size();
		auto run = [&](Node *body, const Ten &g, Branch &br) {
			env.scopes = snapshot;
			path.push_back(g);
			try {
				if (body) br.v = body->k == K::If ? eval(body, env) : eval_block(body, env);
			} catch (Error &e) {
				path.pop_back();
				env.scopes = snapshot;
				if (e.d.phase != "run") throw;
				br.dead = true; br.err = e.d;   /* a branch that always fails: a check that its condition never holds */
				Diag d = e.d;
				add_check_d(d, g, Ten(), [d](int64_t) { return d.message; });
				return;
			}
			path.pop_back();
			br.scopes = env.scopes;
		};
		Branch t, f;
		run(n->y, gthen, t);
		run(n->z, gelse, f);
		env.scopes = snapshot;
		if (t.dead && f.dead) { checks.resize(nchecks); throw Error{ t.err }; }
		if (t.dead) { env.scopes = f.scopes; return f.v; }
		if (f.dead) { env.scopes = t.scopes; return t.v; }
		for (size_t sc = 0; sc < snapshot.size(); sc++)
			for (auto &kv : snapshot[sc]) {
				const Value &a = t.scopes[sc][kv.first], &b = f.scopes[sc][kv.first];
				if (same(a, kv.second) && same(b, kv.second)) continue;
				env.scopes[sc][kv.first] = choose(n, c, a, b);
			}
		if (t.v.t == Value::Void || f.v.t == Value::Void) return Value();
		return choose(n, c, t.v, f.v);
	}

	/* ---- assignment through a predicate: x[v => ...] = e ---- */
	Value assign_pred(Node *n, Env &env, const Place &p, const Ten &root, const Value &v, const std::string &op, Node *it)
	{
		if (root.shape.empty()) fail("build", it, "a predicate needs a tensor of at least one dimension");
		size_t D = loops.size();
		int64_t len = root.shape[0];
		Value pred = eval(it->x, env);
		Ten el = of_expr(lifted(root, D, root.shape.size()), D + 1);
		loops.push_back(len);
		Args aa; aa.pos.push_back(Value::tensor(el));
		Value r;
		try { r = call_value(it, pred, aa); } catch (...) { loops.pop_back(); throw; }
		loops.pop_back();
		if (!(r.t == Value::Tensor && r.ten.dt == SK_BOOL && r.ten.shape.empty()) && r.t != Value::Boolw) fail("build", it, "a predicate must return a Bool, got " + describe(r));
		Ten mk = r.t == Value::Boolw ? to_sym(materialise(r)) : r.ten;
		std::vector<int64_t> ms = mk.batch;
		ms.resize(D + 1, 1);
		ms[D] = len;
		for (size_t k = 1; k < root.shape.size(); k++) ms.push_back(1);
		Ten m = of_expr(reshape(bcast(lifted(mk, D + 1, 0), std::vector<int64_t>(ms.begin(), ms.begin() + D + 1)), ms), D);
		Value cur = Value::tensor(root);
		std::vector<int64_t> rest(root.shape.begin() + 1, root.shape.end());
		Value nv = op.empty() ? Value::tensor(conform(n, v, root.dt, rest, "the assigned value")) : binop(n, op, cur, v);
		Value r2 = prim(n, { Value::tensor(m), nv, cur }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
		Ten nr = conform(n, r2, root.dt, root.shape, "the assigned value");
		place_set(n, env, p, Value::tensor(nr));
		Ten sel = nr;
		sel.mask = reshape(m.sym, cat(m.batch, { len }));
		return Value::tensor(sel);
	}

	/* ---- a filter consumed by a reduction: masked out elements as the reduction's identity ---- */
	Value unmask_for_reduce(Node *at, const std::string &f, const Value &x, Args &a)
	{
		const Value *av = named(a, "axis");
		if (av && !(av->t == Value::Num && av->isint && (av->i == 0 || av->i == -(int64_t)x.ten.shape.size()))) not_lowered(at, f + "() of a conditional yield along another axis than the first");
		if (f == "mean" && av) not_lowered(at, "mean() of a conditional yield along an axis");
		Ten t = x.ten;
		Ten mk = of_expr(t.mask, t.batch.size());
		std::vector<int64_t> ms = cat(mk.batch, mk.shape);
		for (size_t k = 1; k < t.shape.size(); k++) ms.push_back(1);
		Value m = Value::tensor(of_expr(reshape(t.mask, ms), t.batch.size()));
		t.mask = Ref();
		Value id = f == "max" ? (is_float(t.dt) ? Value::num_d(-INFINITY) : Value::num_i(is_uint(t.dt) ? 0 : INT64_MIN)) : f == "min" ? (is_float(t.dt) ? Value::num_d(INFINITY) : Value::num_i(INT64_MAX)) : Value::num_i(0);
		if (!is_float(t.dt) && (f == "max" || f == "min")) {
			int bits = (int)info(t.dt).bits;
			int64_t lo = is_uint(t.dt) ? 0 : bits >= 64 ? INT64_MIN : -(int64_t(1) << (bits - 1)), hi = is_uint(t.dt) ? (bits >= 64 ? -1 : (int64_t)((uint64_t(1) << bits) - 1)) : ~lo;
			id = Value::num_i(f == "max" ? lo : hi);
		}
		if (f == "max" || f == "min") {
			Value none = not_(at, reduce_any(at, Value::tensor(of_expr(t.mask.p ? t.mask : x.ten.mask, t.batch.size()))));
			add_check(at, none.ten, Ten(), [f](int64_t) { return f + "() of no elements"; });
		}
		Value d = prim(at, { m, Value::tensor(t), id }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
		if (f == "mean") {   /* the sum over the count of the elements kept */
			Value cnt = prim(at, { Value::tensor(mk) }, [&](std::vector<Opd> &o) { std::vector<int64_t> a2{ lb }; return B->sum(B->cast(o[0], SK_INT64), a2, false); }, false);
			int64_t per = numel(std::vector<int64_t>(t.shape.begin() + 1, t.shape.end()));
			Args s; s.pos.push_back(d);
			Value tot = reduce(at, "sum", s);
			return binop(at, "/", tot, binop(at, "*", cnt, Value::num_i(per)));
		}
		return d;
	}
	Value reduce_any(const Node *at, const Value &m)   /* any(m) over its element (a Bool) */
	{
		return prim(at, { m }, [&](std::vector<Opd> &o) {
			std::vector<int64_t> a2;
			for (size_t k = 0; k < m.ten.shape.size(); k++) a2.push_back((int64_t)k + lb);
			return B->cast(B->reduce("max", B->cast(o[0], SK_INT8), &a2, false), SK_BOOL);
		}, false);
	}

	/* ---- foreach ---- */

	/* v (with loop axes up to D + 1, the last of size N or 1) as the loop axis D: the reduction of a state's contributions */
	Value reduce_loop(Node *at, const std::string &op, const Value &c, size_t D, int64_t N)
	{
		std::string o = op.substr(0, op.size() - 1);
		if (c.weak()) {   /* the same contribution from every element */
			Value acc = identity_of(op, c);
			for (int64_t k = 0; k < N; k++) acc = binop(at, o, acc, c);
			return acc;
		}
		Ten t = c.ten;
		std::vector<int64_t> bt = t.batch;
		bt.resize(D + 1, 1);
		for (size_t k = 0; k < D; k++) bt[k] = t.batch.size() > k ? t.batch[k] : 1;
		bt[D] = N;
		Ten x = of_expr(bcast(lifted(t, D + 1, t.shape.size()), cat(bt, t.shape)), D + 1);
		Value xv = Value::tensor(x);
		auto red = [&](const char *rop, const Value &v) {
			return prim(at, { v }, [&](std::vector<Opd> &q) { std::vector<int64_t> a2{ (int64_t)D }; return B->reduce(rop, q[0].e, &a2, false); }, false);
		};
		Value r;
		if (o == "+") r = red("sum", xv);
		else if (o == "*") r = red("prod", xv);
		else if (o == "max" || (o == "|" && t.dt == SK_BOOL)) r = t.dt == SK_BOOL ? Value::tensor(of_expr(B->cast(Opd(red("max", prim(at, { xv }, [&](std::vector<Opd> &q) { return B->cast(q[0], SK_INT8); })).ten.sym), SK_BOOL), D)) : red("max", xv);
		else if (o == "min" || (o == "&" && t.dt == SK_BOOL)) {
			if (is_float(t.dt)) r = prim1(at, "neg", red("max", prim1(at, "neg", xv)));
			else if (t.dt == SK_BOOL) r = not_(at, Value::tensor(of_expr(B->cast(Opd(red("max", prim(at, { not_(at, xv) }, [&](std::vector<Opd> &q) { return B->cast(q[0], SK_INT8); })).ten.sym), SK_BOOL), D)));
			else r = bitnot(at, red("max", bitnot(at, xv)));
		} else if (o == "^" && t.dt == SK_BOOL) {
			Value s2 = red("sum", prim(at, { xv }, [&](std::vector<Opd> &q) { return B->cast(q[0], SK_INT64); }));
			r = prim2(at, "equal", binop(at, "%", s2, Value::num_i(2)), Value::num_i(1));
		} else {   /* & | ^ of integers: folded element by element (libskein has no such reduction) */
			r = Value::tensor(element_axis(x, D, 0));
			for (int64_t k = 1; k < N; k++) r = binop(at, o, r, Value::tensor(element_axis(x, D, k)));
			if (N == 0) return identity_of(op, c);
		}
		r.ten.weak = t.weak && r.ten.shape.empty();
		return r;
	}
	Ten element_axis(const Ten &x, size_t D, int64_t k)   /* loop position k of loop axis D: that axis removed */
	{
		Ref e = B->take(x.sym, Opd(constant(tuple_tensor({ k }, { 1 }))), (int64_t)D);
		std::vector<int64_t> s2 = dims_of(x);
		s2.erase(s2.begin() + (long)D);
		return of_expr(reshape(e, s2), D);
	}

	/* the collection's elements as values with the loop axis D (of size N) in front */
	Value batched_element(const Source &src, size_t D)
	{
		std::vector<Value> parts;
		for (const Value &c : src.parts) {
			if (c.ten.mask) bld::raise(SK_E_VALUE, "a conditional yield as a foreach source");
			parts.push_back(Value::tensor(of_expr(lifted(c.ten, D, c.ten.shape.size()), D + 1)));
		}
		return src.zip ? Value::array(parts) : parts[0];
	}
	Value loop_key(int64_t N, size_t D)
	{
		std::vector<int64_t> s2(D, 1);
		s2.push_back(N);
		return Value::tensor(of_expr(reshape(constant(iota({ N })), s2), D + 1, true));
	}
	int source_dt(const Value &srcv)
	{
		if (srcv.t == Value::Tensor) return srcv.ten.dt;
		if (srcv.t == Value::Zip && !srcv.arr->empty() && (*srcv.arr)[0].t == Value::Tensor) return (*srcv.arr)[0].ten.dt;
		return SK_FLOAT64;
	}

	/* the yields of a loop: per statement k (in order) a value with the loop axis D (size N) or the loop axes of the scan, stacked into
	 * [.., N * k, element] (the element's yields next to each other); masks make it a selection whose length depends on the data */
	Value stack_loop(Node *n, const std::vector<Value> &ys, const std::vector<Ten> &masks, size_t D, int64_t N, const Value &srcv)
	{
		if (N == 0 || ys.empty()) return Value::tensor(to_sym(make(source_dt(srcv), { 0 })));
		int dt = -1, weakk = 0;
		std::vector<int64_t> eshape;
		bool have = false;
		for (const Value &y : ys) {
			if (y.t == Value::Tensor && !y.ten.weak) {
				if (dt >= 0 && y.ten.dt != dt) fail("build", n, std::string("the loop yields values of different dtypes: ") + dt_short(dt) + " and " + dt_short(y.ten.dt));
				dt = y.ten.dt;
				if (have && y.ten.shape != eshape) fail("build", n, "the loop yields values of different shapes: " + shape_str(eshape) + " and " + shape_str(y.ten.shape));
				eshape = y.ten.shape; have = true;
			} else if (y.t == Value::Tensor) weakk = std::max(weakk, y.ten.dt == SK_BOOL ? 1 : is_int(y.ten.dt) ? 2 : 3);
			else if (y.weak()) weakk = std::max(weakk, y.t == Value::Boolw ? 1 : y.isint ? 2 : 3);
			else not_lowered(n, std::string("a loop over a tensor that yields ") + kind_name(y) + "s");
		}
		if (dt < 0) dt = weakk == 1 ? SK_BOOL : weakk == 2 ? SK_INT64 : SK_FLOAT64;
		std::vector<int64_t> bt(D + 1, 1);
		for (size_t k = 0; k < D; k++) bt[k] = loops[k];
		bt[D] = N;
		std::vector<Ref> vals, mks;
		bool any_mask = false;
		for (size_t k = 0; k < ys.size(); k++) {
			Ten t = conform(n, ys[k], dt, eshape, "a yielded value");
			vals.push_back(reshape(bcast(lifted(t, D + 1, eshape.size()), cat(bt, eshape)), cat(cat(bt, { 1 }), eshape)));
			if (masks[k].sym) any_mask = true;
		}
		for (size_t k = 0; k < ys.size(); k++)
			mks.push_back(masks[k].sym ? reshape(bcast(lifted(masks[k], D + 1, 0), bt), cat(bt, { 1 })) : B->full([&] { bld::Items it; for (int64_t d : cat(bt, { 1 })) it.push_back(bld::Item(d)); return it; }(), Opd(true), SK_BOOL));
		std::vector<int64_t> out(bt.begin(), bt.begin() + (long)D);
		out.push_back(N * (int64_t)ys.size());
		Ref data = reshape(vals.size() == 1 ? vals[0] : B->concat(vals, (int64_t)D + 1), cat(out, eshape));
		Ten r = of_expr(data, D);
		if (any_mask) r.mask = reshape(mks.size() == 1 ? mks[0] : B->concat(mks, (int64_t)D + 1), out);
		return Value::tensor(r);
	}

	/* & write-back: the element values w (loop axis D of size N, element shape) into the root at the positions ref_off ([N, element]) */
	void write_back(Node *n, const Place &rp, const Ten &root, const Ten &ref_off, const Value &w, size_t D, Env &env)
	{
		std::vector<int64_t> es(ref_off.shape.begin() + 1, ref_off.shape.end());
		Ten t = conform(n, w, root.dt, es, "the element written back to '" + n->s + "'");
		std::vector<int64_t> bt = t.batch;
		bt.resize(D + 1, 1);
		bt[D] = ref_off.shape[0];
		Ten v = of_expr(bcast(lifted(t, D + 1, es.size()), cat(bt, es)), D);
		place_set(n, env, rp, Value::tensor(scatter_into(n, root, ref_off, v, "")));
	}

	Value loop_batched(Node *n, Env &env, const Source &src, const Value &srcv, bool by_ref, const Ten &ref_off, const Ten &ref_root, const Place &rp)
	{
		int64_t N = src.n;
		size_t D = loops.size();
		std::vector<Value> initial, ident;
		for (auto &st : n->state) { Value *v = env.find(st.name); initial.push_back(v ? *v : Value()); ident.push_back(identity_of(st.op, initial.back())); if (v) *v = ident.back(); }
		Value el = batched_element(src, D);
		Collector col;
		collectors.push_back(&col);
		loops.push_back(N);
		env.scopes.emplace_back();
		Value written;
		try {
			std::map<std::string, int> tvars;
			if (!n->s2.empty()) env.scopes.back()[n->s2] = loop_key(N, D);
			bind(n, nullptr, el, env, tvars, "the element");
			eval_block(n->y, env, false);
			if (by_ref) written = env.scopes.back()[n->s];
		} catch (...) {
			env.scopes.pop_back(); loops.pop_back(); collectors.pop_back();
			for (size_t i = 0; i < n->state.size(); i++) if (Value *v = env.find(n->state[i].name)) *v = initial[i];
			throw;
		}
		env.scopes.pop_back(); loops.pop_back(); collectors.pop_back();
		for (size_t i = 0; i < n->state.size(); i++) {
			Value *v = env.find(n->state[i].name);
			if (!v) continue;
			Value c = *v;
			if (same(c, ident[i])) { *v = initial[i]; continue; }
			std::string op = n->state[i].op.substr(0, n->state[i].op.size() - 1);
			*v = binop(n, op, initial[i], reduce_loop(n, n->state[i].op, c, D, N));
		}
		if (by_ref) write_back(n, rp, ref_root, ref_off, written, D, env);
		if (n->yields == 2) { Value k; k.t = Value::Keyed; k.keyed = std::make_shared<const std::vector<KeyedItem>>(col.keyed); return k; }
		if (n->yields == 0) return Value();
		return stack_loop(n, col.plain, col.masks, D, N, srcv);
	}

	/* the variables a body assigns (its targets' names; & sources) */
	void assigned(Node *x, std::set<std::string> &out)
	{
		if (!x || x->k == K::Lambda || x->k == K::Func) return;
		auto base = [&](Node *t) { while (t && (t->k == K::Field || t->k == K::Index || t->k == K::Method)) t = t->x; if (t && t->k == K::Name) out.insert(t->s); };
		if (x->k == K::Assign) base(x->x);
		if (x->k == K::Foreach && x->ref) base(x->x);
		assigned(x->x, out); assigned(x->y, out); assigned(x->z, out);
		for (Node *c : x->v) assigned(c, out);
	}
	/* the tensors of a state value, in order (records and arrays walked); numbers as weak tensors */
	void leaves(const Node *at, const Value &v, std::vector<Ten> &out)
	{
		switch (v.t) {
		case Value::Tensor: if (v.ten.mask) not_lowered(at, "a conditional yield as loop state"); out.push_back(v.ten); return;
		case Value::Num: case Value::Boolw: { Ten t = to_sym(materialise(v)); t.weak = true; out.push_back(t); return; }
		case Value::Rec: for (auto &kv : *v.rec) leaves(at, kv.second, out); return;
		case Value::Arr: for (const Value &x : *v.arr) leaves(at, x, out); return;
		default: return;   /* strings, functions ...: they stay as they are */
		}
	}
	Value rebuild(const Value &like, const std::vector<Ten> &vals, size_t &k)
	{
		switch (like.t) {
		case Value::Tensor: case Value::Num: case Value::Boolw: return Value::tensor(vals[k++]);
		case Value::Rec: { std::vector<std::pair<std::string, Value>> f; for (auto &kv : *like.rec) f.push_back({ kv.first, rebuild(kv.second, vals, k) }); return Value::record(f); }
		case Value::Arr: { std::vector<Value> a; for (const Value &x : *like.arr) a.push_back(rebuild(x, vals, k)); return Value::array(a); }
		default: return like;
		}
	}
	bool same_shape(const Value &a, const Value &b)
	{
		bool ta = a.t == Value::Tensor || a.weak(), tb = b.t == Value::Tensor || b.weak();
		if (ta || tb) return ta && tb;
		if (a.t != b.t) return false;
		if (a.t == Value::Rec) { if (a.rec->size() != b.rec->size()) return false; for (size_t i = 0; i < a.rec->size(); i++) if ((*a.rec)[i].first != (*b.rec)[i].first || !same_shape((*a.rec)[i].second, (*b.rec)[i].second)) return false; return true; }
		if (a.t == Value::Arr) { if (a.arr->size() != b.arr->size()) return false; for (size_t i = 0; i < a.arr->size(); i++) if (!same_shape((*a.arr)[i], (*b.arr)[i])) return false; return true; }
		return same(a, b);
	}
	Ref input_like(int dt, const std::vector<int64_t> &dims)
	{
		std::vector<sk_dim> d(dims.size());
		for (size_t k = 0; k < dims.size(); k++) { memset(&d[k], 0, sizeof d[k]); d[k].value = dims[k]; }
		std::string nm = "__skl_" + std::to_string(nparams++);
		sk_expr *e = nullptr;
		if (sk_input(ctx, nm.c_str(), (sk_dtype)dt, (int32_t)dims.size(), d.data(), &e) != SK_OK) bld::raise_last();
		return Ref(e);
	}
	/* a value with the scan's loop axes (all of loops) */
	Ref full_batch(const Ten &t)
	{
		size_t D = loops.size();
		return bcast(lifted(t, D, t.shape.size()), cat(loops, t.shape));
	}

	Value loop_scan(Node *n, Env &env, const Source &src, const Value &srcv, bool by_ref, const Ten &ref_off, const Ten &ref_root, const Place &rp)
	{
		int64_t N = src.n;
		size_t D = loops.size();
		std::set<std::string> names;
		assigned(n->y, names);
		std::vector<std::string> carries;
		for (const std::string &nm : names) if (env.find(nm) && !(by_ref && nm == rp.var)) carries.push_back(nm);
		if (N == 0) {
			if (n->yields == 2) { Value k; k.t = Value::Keyed; k.keyed = std::make_shared<const std::vector<KeyedItem>>(); return k; }
			return n->yields == 0 ? Value() : Value::tensor(to_sym(make(source_dt(srcv), { 0 })));
		}
		auto element_at = [&](int64_t i) {
			std::vector<Value> e;
			for (const Value &c : src.parts) { if (c.ten.mask) not_lowered(n->x, "a conditional yield as a foreach source"); e.push_back(Value::tensor(element_any(c.ten, i))); }
			return src.zip ? Value::array(e) : e[0];
		};
		/* iteration 0, as the interpreter runs it */
		Collector col0;
		collectors.push_back(&col0);
		env.scopes.emplace_back();
		Value w0;
		try {
			std::map<std::string, int> tvars;
			if (!n->s2.empty()) env.scopes.back()[n->s2] = Value::num_i(0);
			bind(n, nullptr, element_at(0), env, tvars, "the element");
			eval_block(n->y, env, false);
			if (by_ref) w0 = env.scopes.back()[n->s];
		} catch (...) { env.scopes.pop_back(); collectors.pop_back(); throw; }
		env.scopes.pop_back(); collectors.pop_back();
		std::vector<Value> c0;
		for (const std::string &nm : carries) c0.push_back(*env.find(nm));
		/* per yield statement: its values over the iterations; and masks, keys */
		size_t ny = col0.plain.size(), nk = col0.keyed.size();
		std::vector<Ten> yv(ny), ym(ny), kk(nk), kv(nk), km(nk);
		bool body_masked = false;
		Ten wv;
		auto first_row = [&](const Ten &t) { Ten u = to_sym(t); return of_expr(reshape(full_batch(u), cat(cat(loops, { 1 }), u.shape)), D); };   /* [loops.., 1, element] */
		auto bool_true = [&]() { return to_sym(materialise(Value::boolean(true))); };
		std::vector<int> ydt(ny);
		std::vector<std::vector<int64_t>> yshape(ny);
		auto y_type = [&](size_t k, const Value &v) -> Ten {   /* a yield as a tensor of the statement's dtype (from iteration 0) */
			if (v.t == Value::Tensor && !v.ten.weak) return v.ten;
			if (v.weak()) return to_sym(materialise(v));
			if (v.t == Value::Tensor) return v.ten;
			not_lowered(n, std::string("a loop over a tensor that yields ") + kind_name(v) + "s");
			(void)k;
		};
		for (size_t k = 0; k < ny; k++) { Ten t = y_type(k, col0.plain[k]); ydt[k] = t.dt; yshape[k] = t.shape; yv[k] = first_row(t); ym[k] = first_row(col0.masks[k].sym ? col0.masks[k] : bool_true()); }
		for (size_t k = 0; k < nk; k++) {
			const KeyedItem &it = col0.keyed[k];
			kk[k] = first_row(it.kv.t == Value::Tensor ? (it.kv.ten.dt == SK_INT64 ? it.kv.ten : of_expr(B->cast(Opd(to_sym(it.kv.ten).sym), SK_INT64), it.kv.ten.batch.size())) : materialise(Value::num_i(it.key)));
			Ten v = y_type(k, it.v);
			kv[k] = first_row(v);
			km[k] = first_row(it.mask.sym ? it.mask : bool_true());
		}
		if (by_ref) {
			std::vector<int64_t> es(ref_off.shape.begin() + 1, ref_off.shape.end());
			wv = first_row(conform(n, w0, ref_root.dt, es, "the element written back to '" + n->s + "'"));
		}
		if (N > 1) {
			/* the state: its tensors as carries, of the types iteration 0 gave them, with every loop axis */
			std::vector<Ten> l0;
			for (const Value &v : c0) leaves(n, v, l0);
			std::vector<Ref> cparams, init;
			std::vector<Ten> cp;
			for (const Ten &t : l0) {
				Ref p = input_like(t.dt, cat(loops, t.shape));
				cparams.push_back(p);
				init.push_back(full_batch(t));
				cp.push_back(of_expr(p, D, t.weak));
			}
			/* the rows: the collection with its loop axis first, from row 1 */
			std::vector<Ref> xparams, xs;
			std::vector<Value> parts;
			for (const Value &c : src.parts) {
				const Ten &t = c.ten;
				std::vector<int64_t> rest(t.shape.begin() + 1, t.shape.end());
				Ref full = bcast(lifted(t, D, t.shape.size()), cat(loops, t.shape));
				std::vector<int64_t> perm{ (int64_t)D };
				for (size_t k = 0; k < D; k++) perm.push_back((int64_t)k);
				for (size_t k = D + 1; k < D + t.shape.size(); k++) perm.push_back((int64_t)k);
				Ref rows = B->permute(full, perm);
				bld::Range r1; r1.start = bld::Bound((int64_t)1); r1.stop = bld::Bound(N);
				xs.push_back(B->slice(rows, { r1 }));
				Ref p = input_like(t.dt, cat(loops, rest));
				xparams.push_back(p);
				parts.push_back(Value::tensor(of_expr(p, D)));
			}
			Ref kp = input_like(SK_INT64, {});
			{
				Ten ks = make(SK_INT64, { N - 1 });
				for (int64_t i = 1; i < N; i++) ((int64_t *)wdata(ks))[i - 1] = i;
				xs.push_back(constant(ks));
				xparams.push_back(kp);
			}
			/* the body, once, over the parameters */
			Collector col;
			std::vector<Value> saved;
			for (size_t i = 0; i < carries.size(); i++) {
				Value *v = env.find(carries[i]);
				saved.push_back(*v);
			}
			size_t k0 = 0;
			for (size_t i = 0; i < carries.size(); i++) *env.find(carries[i]) = rebuild(c0[i], cp, k0);
			size_t nchecks = checks.size();
			collectors.push_back(&col);
			env.scopes.emplace_back();
			Value w1;
			std::vector<Value> c1;
			try {
				std::map<std::string, int> tvars;
				if (!n->s2.empty()) env.scopes.back()[n->s2] = Value::tensor(of_expr(kp, 0, true));
				bind(n, nullptr, src.zip ? Value::array(parts) : parts[0], env, tvars, "the element");
				eval_block(n->y, env, false);
				if (by_ref) w1 = env.scopes.back()[n->s];
				for (const std::string &nm : carries) c1.push_back(*env.find(nm));
			} catch (...) {
				env.scopes.pop_back(); collectors.pop_back();
				for (size_t i = 0; i < carries.size(); i++) *env.find(carries[i]) = saved[i];
				throw;
			}
			env.scopes.pop_back(); collectors.pop_back();
			std::vector<Ref> body;
			for (size_t i = 0; i < carries.size(); i++) {
				if (!same_shape(c0[i], c1[i])) not_lowered(n, "the state '" + carries[i] + "' changes its kind from one iteration to the next");
			}
			std::vector<Ten> l1;
			for (const Value &v : c1) leaves(n, v, l1);
			if (l1.size() != l0.size()) not_lowered(n, "the loop's state changes its structure from one iteration to the next");
			for (size_t i = 0; i < l1.size(); i++) {
				Ten t = l1[i];
				if (t.weak && t.dt != l0[i].dt) t = of_expr(B->cast(Opd(t.sym), l0[i].dt), t.batch.size(), true);
				if (t.dt != l0[i].dt || t.shape != l0[i].shape) not_lowered(n, std::string("a state value that changes from ") + dt_short(l0[i].dt) + shape_str(l0[i].shape) + " to " + dt_short(t.dt) + shape_str(t.shape) + " from one iteration to the next");
				body.push_back(full_batch(t));
			}
			if (col.plain.size() != ny || col.keyed.size() != nk) not_lowered(n, "a loop whose first iteration yields a different number of times than the others");
			for (const Ten &mk : col.masks) if (mk.sym) body_masked = true;
			auto as_type = [&](const Value &v, int dt, const std::vector<int64_t> &shape, const char *what) {
				Ten t = conform(n, v.weak() ? v : (v.t == Value::Tensor && v.ten.weak ? v : v), dt, shape, what);
				return full_batch(t);
			};
			for (size_t k = 0; k < ny; k++) {
				body.push_back(as_type(col.plain[k], ydt[k], yshape[k], "a yielded value"));
				body.push_back(full_batch(col.masks[k].sym ? col.masks[k] : bool_true()));
			}
			for (size_t k = 0; k < nk; k++) {
				const KeyedItem &it = col.keyed[k];
				Value key = it.kv.t == Value::Tensor ? it.kv : Value::num_i(it.key);
				body.push_back(full_batch(key.t == Value::Tensor ? (key.ten.dt == SK_INT64 ? key.ten : of_expr(B->cast(Opd(to_sym(key.ten).sym), SK_INT64), key.ten.batch.size())) : to_sym(materialise(key))));
				Ten v0 = y_type(k, col0.keyed[k].v);
				body.push_back(as_type(it.v, v0.dt, v0.shape, "a keyed yield"));
				body.push_back(full_batch(it.mask.sym ? it.mask : bool_true()));
			}
			if (by_ref) {
				std::vector<int64_t> es(ref_off.shape.begin() + 1, ref_off.shape.end());
				body.push_back(full_batch(conform(n, w1, ref_root.dt, es, "the element written back to '" + n->s + "'")));
			}
			/* the checks the body added: their values over the iterations */
			std::vector<Check> body_checks(checks.begin() + (long)nchecks, checks.end());
			checks.resize(nchecks);
			for (const Check &ch : body_checks) { body.push_back(ch.bad); body.push_back(ch.val); }
			/* the loop */
			std::vector<sk_expr *> bo, cpp, xpp, ip, xsp;
			for (Ref &r : body) bo.push_back(r.p);
			for (Ref &r : cparams) cpp.push_back(r.p);
			for (Ref &r : xparams) xpp.push_back(r.p);
			for (Ref &r : init) ip.push_back(r.p);
			for (Ref &r : xs) xsp.push_back(r.p);
			std::vector<sk_expr *> out(bo.size(), nullptr);
			if (sk_scan(ctx, bo.data(), bo.size(), cpp.data(), cpp.size(), xpp.data(), xpp.size(), ip.data(), xs.data() ? xsp.data() : nullptr, N - 1, 0, out.data()) != SK_OK) {
				const sk_error *e = sk_last_error();
				fail("build", n, std::string("sk_scan(): ") + (e && e->message ? e->message : "failed"));
			}
			std::vector<Ref> res;
			for (sk_expr *e : out) res.push_back(Ref(e));
			size_t q = 0;
			std::vector<Ten> lf;
			for (size_t i = 0; i < l0.size(); i++) lf.push_back(of_expr(res[q++], D, l0[i].weak));
			size_t k1 = 0;
			for (size_t i = 0; i < carries.size(); i++) *env.find(carries[i]) = rebuild(c0[i], lf, k1);
			/* stacked [N - 1, loops.., element] -> [loops.., N - 1, element], after iteration 0's row */
			auto rows_after = [&](const Ten &first, const Ref &st) {
				sk_expr_info i; sk_expr_get_info(st.p, &i);
				std::vector<int64_t> perm;
				for (size_t k = 1; k <= D; k++) perm.push_back((int64_t)k);
				perm.push_back(0);
				for (int k = (int)D + 1; k < i.ndim; k++) perm.push_back(k);
				return of_expr(B->concat({ first.sym, B->permute(st, perm) }, (int64_t)D), D);
			};
			for (size_t k = 0; k < ny; k++) { yv[k] = rows_after(yv[k], res[q++]); ym[k] = rows_after(ym[k], res[q++]); }
			for (size_t k = 0; k < nk; k++) { kk[k] = rows_after(kk[k], res[q++]); kv[k] = rows_after(kv[k], res[q++]); km[k] = rows_after(km[k], res[q++]); }
			if (by_ref) wv = rows_after(wv, res[q++]);
			for (Check ch : body_checks) { ch.bad = res[q++]; ch.val = res[q++]; checks.push_back(ch); }
		}
		/* the results: rows of [loops.., N, element] with the loop axis D */
		auto as_loop = [&](const Ten &t) { return of_expr(t.sym, D + 1); };
		if (by_ref) {
			Ten w = as_loop(wv);
			write_back(n, rp, ref_root, ref_off, Value::tensor(w), D, env);
		}
		if (n->yields == 2) {
			std::vector<KeyedItem> items;
			for (size_t k = 0; k < nk; k++) items.push_back({ 0, Value::tensor(as_loop(kv[k])), col0.keyed[k].at, Value::tensor(as_loop(kk[k])), as_loop(km[k]) });
			Value r; r.t = Value::Keyed; r.keyed = std::make_shared<const std::vector<KeyedItem>>(items);
			return r;
		}
		if (n->yields == 0) return Value();
		std::vector<Value> ys;
		std::vector<Ten> ms;
		bool any_mask = body_masked;
		for (size_t k = 0; k < ny; k++) if (col0.masks[k].sym) any_mask = true;
		for (size_t k = 0; k < ny; k++) { ys.push_back(Value::tensor(as_loop(yv[k]))); ms.push_back(any_mask ? as_loop(ym[k]) : Ten()); }
		return stack_loop(n, ys, ms, D, N, srcv);
	}

	/* ---- keyed yields: .sum(n) scatter_add, .max(n), .min(n) scatter_max, scatter_min into their identity, .put(n) set_rows (checked) ---- */
	Value keyed_reduce_sym(Node *at, const std::string &f, const Value &x, int64_t n)
	{
		const std::vector<KeyedItem> &items = *x.keyed;
		int dt = -1, weakk = 0;
		std::vector<int64_t> eshape;
		bool have_shape = false;
		for (const KeyedItem &it : items) {
			if (it.v.t == Value::Tensor && !it.v.ten.weak) {
				if (dt >= 0 && dt != it.v.ten.dt) fail("build", it.at, std::string("keyed yields of different dtypes: ") + dt_short(dt) + " and " + dt_short(it.v.ten.dt));
				dt = it.v.ten.dt;
				if (have_shape && eshape != it.v.ten.shape) fail("build", it.at, "keyed yields of different shapes: " + shape_str(eshape) + " and " + shape_str(it.v.ten.shape));
				eshape = it.v.ten.shape; have_shape = true;
			} else if (it.v.t == Value::Tensor) weakk = std::max(weakk, it.v.ten.dt == SK_BOOL ? 1 : is_int(it.v.ten.dt) ? 2 : 3);
			else if (it.v.weak()) weakk = std::max(weakk, it.v.t == Value::Boolw ? 1 : it.v.isint ? 2 : 3);
			else fail("build", it.at, std::string("a keyed yield of ") + kind_name(it.v) + ": only numbers and tensors are combined");
		}
		if (dt < 0) dt = weakk == 1 ? SK_BOOL : weakk == 3 ? SK_FLOAT64 : weakk == 2 ? SK_INT64 : SK_FLOAT64;
		size_t D = loops.size();
		int64_t E = numel(eshape);
		std::vector<int64_t> bo(loops.begin(), loops.end());
		int64_t O = numel(bo);
		std::vector<Ref> K, V, M;
		for (const KeyedItem &it : items) {
			Ten kt = it.kv.t == Value::Tensor ? it.kv.ten : materialise(Value::num_i(it.key));
			kt = to_sym(kt);
			if (kt.dt != SK_INT64) kt = of_expr(B->cast(Opd(kt.sym), SK_INT64), kt.batch.size());
			Ten vt = conform(it.at, it.v, dt, eshape, "a keyed yield");
			Ten mt = it.mask.sym ? it.mask : to_sym(materialise(Value::boolean(true)));
			int64_t Ni = 1;
			for (const Ten *t : { &kt, &vt, &mt }) if (t->batch.size() > D) Ni = std::max(Ni, t->batch[D]);
			std::vector<int64_t> bi = cat(bo, { Ni });
			K.push_back(reshape(bcast(lifted(kt, D + 1, 0), bi), { O, Ni }));
			V.push_back(reshape(bcast(lifted(to_sym(vt), D + 1, eshape.size()), cat(bi, eshape)), { O, Ni, E }));
			M.push_back(reshape(bcast(lifted(mt, D + 1, 0), bi), { O, Ni }));
		}
		std::vector<int64_t> rs = cat(cat(bo, { n }), eshape);
		if (items.empty()) {
			if (f == "put" && n > 0) fail("run", at, "put(" + std::to_string(n) + "): no value for the key 0 (every position needs exactly one)");
			return Value::tensor(to_sym(make(dt, rs)));
		}
		Ref k = K.size() == 1 ? K[0] : B->concat(K, 1), v = V.size() == 1 ? V[0] : B->concat(V, 1), mk = M.size() == 1 ? M[0] : B->concat(M, 1);
		sk_expr_info ki; sk_expr_get_info(k.p, &ki);
		int64_t Mn = ki.dims[1].value;
		Ten keys = of_expr(k, 0), mask = of_expr(mk, 0);
		Value kvv = Value::tensor(keys);
		Value bad = binop(at, "&&", Value::tensor(mask), binop(at, "||", prim2(at, "less", kvv, Value::num_i(0)), not_(at, prim2(at, "less", kvv, Value::num_i(n)))));
		const KeyedItem &first = items[0];
		add_check(first.at, bad.ten, keys, [f, n](int64_t key) { return "the key " + std::to_string(key) + " is out of range for " + f + "(" + std::to_string(n) + ")"; });
		/* the flat slot of each value: its loop position * n + its key; masked out or out of range: a spare slot O * n */
		Ref slot = B->add(Opd(k), Opd(constant(base_offsets({ O }, 1, n))));
		Ref ok = B->bin("bitwise_and", Opd(mk), Opd(B->equal(Opd(bad.ten.sym), Opd(false))));
		slot = reshape(B->where(Opd(ok), Opd(slot), Opd(O * n)), { O * Mn });
		Ref vals = reshape(v, { O * Mn, E });
		Ref r;
		try {
			if (f == "sum") {
				r = B->apply("scatter_add", { Opd(B->full({ bld::Item(O * n + 1), bld::Item(E) }, Opd((int64_t)0), dt)), Opd(slot), Opd(vals) }, { Builder::a_int("axis", 0) });
			} else if (f == "max" || f == "min") {   /* the positions no key reaches: the identity (-inf/+inf, the integer's limits; Bool false/true) */
				bool mx = f == "max";
				int wdt = dt == SK_BOOL ? SK_INT8 : dt;
				Opd id = Opd((int64_t)0);
				if (is_float(wdt)) id = Opd(mx ? -INFINITY : INFINITY);
				else if (dt == SK_BOOL) id = Opd((int64_t)(mx ? 0 : 1));
				else if (is_uint(wdt)) {
					int bits = (int)info(wdt).bits;
					if (!mx && bits >= 64) not_lowered(at, "keyed .min(n) of UInt64 (its identity, 2^64 - 1, is no Int64)");
					id = Opd((int64_t)(mx ? 0 : (int64_t)((uint64_t(1) << bits) - 1)));
				} else { int bits = (int)info(wdt).bits; int64_t lo = bits >= 64 ? INT64_MIN : -(int64_t(1) << (bits - 1)); id = Opd(mx ? lo : ~lo); }
				Ref v2 = dt == SK_BOOL ? B->cast(Opd(vals), SK_INT8) : vals;
				r = B->apply(mx ? "scatter_max" : "scatter_min", { Opd(B->full({ bld::Item(O * n + 1), bld::Item(E) }, id, wdt)), Opd(slot), Opd(v2) }, { Builder::a_int("axis", 0) });
				if (dt == SK_BOOL) r = B->cast(Opd(r), SK_BOOL);
			} else {
				Ref cnt = B->apply("scatter_add", { Opd(B->full({ bld::Item(O * n + 1) }, Opd((int64_t)0), SK_INT64)), Opd(slot), Opd(B->full({ bld::Item(O * Mn) }, Opd((int64_t)1), SK_INT64)) }, { Builder::a_int("axis", 0) });
				bld::Range r0; r0.start = bld::Bound((int64_t)0); r0.stop = bld::Bound(O * n);
				Ten c = of_expr(B->slice(cnt, { r0 }), 0);
				Ten pos = to_sym(iota({ O * n }));
				std::string fs = "put(" + std::to_string(n) + ")";
				add_check(first.at, prim2(at, "less", Value::num_i(1), Value::tensor(c)).ten, pos, [fs, n](int64_t p) { return fs + ": two values for the key " + std::to_string(p % n); });
				add_check(at, prim2(at, "equal", Value::tensor(c), Value::num_i(0)).ten, pos, [fs, n](int64_t p) { return fs + ": no value for the key " + std::to_string(p % n) + " (every position needs exactly one)"; });
				r = B->apply("set_rows", { Opd(B->full({ bld::Item(O * n + 1), bld::Item(E) }, Opd((int64_t)0), dt)), Opd(slot), Opd(vals) });
			}
			bld::Range r0; r0.start = bld::Bound((int64_t)0); r0.stop = bld::Bound(O * n);
			r = reshape(B->slice(r, { r0 }), rs);
		} catch (Fail &e) { fail("build", at, e.msg); }
		return Value::tensor(of_expr(r, D));
	}

	/* the yields of an unrolled loop (an array source) stacked: [k, element] after the loop axes */
	Ten stack_sym(const std::vector<Ten> &parts, const std::vector<int64_t> &eshape)
	{
		size_t nb = 0;
		std::vector<int64_t> bt;
		for (const Ten &t : parts) { nb = std::max(nb, t.batch.size()); bt = batch_of(bt, t.batch); }
		bt.resize(nb, 1);
		std::vector<Ref> rs;
		for (const Ten &t : parts) rs.push_back(reshape(bcast(lifted(to_sym(t), nb, eshape.size()), cat(bt, eshape)), cat(cat(bt, { 1 }), eshape)));
		return of_expr(B->concat(rs, (int64_t)nb), nb);
	}

	/* ---- the standard library's named operations ---- */

	/* when lowering, a call of std.skein's silu, softmax, rmsNorm, rope or attention whose arguments the named operation takes (Float32 or
	 * Float64 tensors, attention without loop axes): libskein's named operation, so that a backend's kernel applies (the definition is its
	 * meaning; conformance std_*.skein checks that they agree); otherwise the definition */
	std::map<std::string, int> named_used;   /* (explain) */
	bool named_op(Node *at, const std::string &f, Env &env, Value &out)
	{
		auto get = [&](const char *n) -> const Value * { auto it = env.scopes.back().find(n); return it == env.scopes.back().end() ? nullptr : &it->second; };
		auto flt = [](const Value *v) { return v && v->t == Value::Tensor && !v->ten.mask && !v->ten.weak && (v->ten.dt == SK_FLOAT32 || v->ten.dt == SK_FLOAT64); };
		auto num = [](const Value *v, double &d) { if (!v || v->t != Value::Num) return false; d = v->isint ? (double)v->i : v->d; return true; };
		const Value *x = get("x");
		double d = 0;
		if (f == "silu") {
			if (!flt(x)) return false;
			out = prim(at, { *x }, [&](std::vector<Opd> &o) { return B->apply("silu", { o[0] }); });
		} else if (f == "softmax") {
			if (!flt(x) || !num(get("axis"), d) || x->ten.shape.empty()) return false;
			int64_t ax = (int64_t)d, nd = (int64_t)x->ten.shape.size();
			if (ax < -nd || ax >= nd) return false;   /* (the definition's error) */
			out = prim(at, { *x }, [&](std::vector<Opd> &o) { return B->apply("softmax", { o[0] }, { Builder::a_int("axis", ax < 0 ? ax : ax + lb) }); }, false);
		} else if (f == "rmsNorm") {
			const Value *w = get("weight");
			if (!flt(x) || !flt(w) || w->ten.dt != x->ten.dt || !w->ten.batch.empty() || !num(get("eps"), d)) return false;
			out = prim(at, { *x, *w }, [&](std::vector<Opd> &o) { return B->apply("rms_norm", { o[0], o[1] }, { Builder::a_float("eps", d) }); });
		} else if (f == "rope") {
			const Value *p = get("positions");
			if (!flt(x) || !p || p->t != Value::Tensor || p->ten.weak || !is_int(p->ten.dt) || !p->ten.batch.empty() || p->ten.mask || !num(get("theta"), d)) return false;
			out = prim(at, { *x, *p }, [&](std::vector<Opd> &o) { return B->apply("rope", { o[0], o[1] }, { Builder::a_float("theta", d) }); }, false);
		} else if (f == "attention") {
			const Value *k = get("k"), *v = get("v"), *c = get("causal");
			if (!flt(x = get("q")) || !flt(k) || !flt(v) || !c || c->t != Value::Boolw) return false;
			for (const Value *t : { x, k, v }) if (!t->ten.batch.empty() || t->ten.shape.size() != 3 || t->ten.dt != x->ten.dt) return false;
			auto r4 = [&](const Ten &t) { return reshape(expr_of(t), { 1, t.shape[0], t.shape[1], t.shape[2] }); };
			Ref a = B->apply("attention", { Opd(r4(x->ten)), Opd(r4(k->ten)), Opd(r4(v->ten)) }, { Builder::a_bool("causal", c->b) });
			out = Value::tensor(of_expr(reshape(a, { x->ten.shape[0], x->ten.shape[1], v->ten.shape[2] }), 0));
		} else if (f == "attentionKv") {   /* attention_kv with the positions layout (cache_layout 1): q, k, v as [1, t, heads * d], the caches [1, cap, hk, d] */
			const Value *k = get("k"), *v = get("v"), *kc = get("kCache"), *vc = get("vCache"), *p = get("pos");
			if (!flt(x = get("q")) || !flt(k) || !flt(v) || !flt(kc) || !flt(vc) || !p || p->t != Value::Tensor || !is_int(p->ten.dt) || p->ten.mask || p->ten.weak) return false;
			for (const Value *t : { x, k, v, kc, vc }) if (!t->ten.batch.empty() || t->ten.shape.size() != 3 || t->ten.dt != x->ten.dt) return false;
			if (!p->ten.batch.empty() || p->ten.n() != 1) return false;
			int64_t hq = x->ten.shape[0], t = x->ten.shape[1], d = x->ten.shape[2], hk = k->ten.shape[0], dv = v->ten.shape[2], cap = kc->ten.shape[0];
			if (d != dv || k->ten.shape[2] != d || hq % hk || kc->ten.shape[1] != hk || kc->ten.shape[2] != d || vc->ten.shape != kc->ten.shape || v->ten.shape[0] != hk || k->ten.shape[1] != t || v->ten.shape[1] != t) return false;
			auto merged = [&](const Ten &a, int64_t h) { return reshape(B->permute(expr_of(a), { 1, 0, 2 }), { 1, t, h * d }); };
			Ref pos = reshape(expr_of(to_sym(p->ten)), { 1 });
			if (p->ten.dt != SK_INT64) pos = B->cast(Opd(pos), SK_INT64);
			std::vector<Ref> r = B->apply_n("attention_kv", { Opd(merged(x->ten, hq)), Opd(merged(k->ten, hk)), Opd(merged(v->ten, hk)), Opd(reshape(expr_of(to_sym(kc->ten)), { 1, cap, hk, d })),
			                                  Opd(reshape(expr_of(to_sym(vc->ten)), { 1, cap, hk, d })), Opd(pos) },
			                                { Builder::a_int("heads", hq), Builder::a_int("kv_heads", hk), Builder::a_int("cache_layout", 1) }, 3);
			Ref o = B->permute(reshape(r[0], { t, hq, d }), { 1, 0, 2 });
			out = Value::record({ { "out", Value::tensor(of_expr(o, 0)) }, { "k", Value::tensor(of_expr(reshape(r[1], { cap, hk, d }), 0)) },
			                      { "v", Value::tensor(of_expr(reshape(r[2], { cap, hk, d }), 0)) } });
		} else return false;
		named_used[f]++;
		return true;
	}

	/* ---- running the lowered program ---- */

	DLManagedTensorVersioned *host_dl(const HostTensor &h)
	{
		DLHold *x = new DLHold;
		memset(&x->t, 0, sizeof x->t);
		x->shape = h.shape;
		x->data = h.data;
		if (x->data.empty()) x->data.resize(1);
		x->t.version.major = DLPACK_MAJOR_VERSION; x->t.version.minor = DLPACK_MINOR_VERSION;
		x->t.manager_ctx = x; x->t.deleter = dl_delete;
		x->t.dl_tensor.data = x->data.data();
		x->t.dl_tensor.device.device_type = kDLCPU;
		x->t.dl_tensor.ndim = (int32_t)h.shape.size();
		sk_dtype_to_dlpack((sk_dtype)h.dtype, &x->t.dl_tensor.dtype);
		x->t.dl_tensor.shape = x->shape.empty() ? nullptr : x->shape.data();
		return &x->t;
	}

	/* ---- the lowered program: built once (prepare_lowered), run with each input binding (run_prepared; sk_lang_compile runs it many times) ---- */
	struct Lowered {
		sk_graph *g = nullptr, *gp = nullptr;   /* the graph; the graph on its target, with the policy (made at the first run) */
		bool split = false;                     /* placed over the ggml device and reference:cpu */
		std::vector<std::string> names;         /* the outputs, then each run check's two */
		size_t nout = 0;
		Node *at = nullptr;
	} L;
	void release_lowered() { if (L.gp) sk_graph_release(L.gp); if (L.g) sk_graph_release(L.g); L.gp = L.g = nullptr; }

	void prepare_lowered(Node *at, const std::vector<std::pair<std::string, Ten>> &outs, const std::vector<Ref> &inputs)
	{
		std::vector<Ref> exprs;
		L.at = at; L.nout = outs.size(); L.names.clear();
		for (auto &o : outs) { L.names.push_back(o.first); exprs.push_back(expr_of(o.second)); }
		for (size_t k = 0; k < checks.size(); k++) {
			L.names.push_back("__check" + std::to_string(k) + "_bad"); exprs.push_back(checks[k].bad);
			L.names.push_back("__check" + std::to_string(k) + "_val"); exprs.push_back(checks[k].val);
		}
		std::vector<sk_named_expr> ne;
		for (size_t k = 0; k < L.names.size(); k++) ne.push_back({ L.names[k].c_str(), exprs[k].p });
		std::vector<sk_expr *> ins;
		for (const Ref &r : inputs) ins.push_back(r.p);
		if (sk_graph_create(ctx, ne.data(), ne.size(), ins.data(), ins.size(), &L.g) != SK_OK) {
			const sk_error *e = sk_last_error();
			fail("run", at, "the lowered program does not build on " + opt.lower + ": " + (e && e->message ? e->message : "failed"));
		}
	}

	std::vector<std::pair<std::string, HostTensor>> run_prepared(const std::vector<std::pair<std::string, HostTensor>> &host)
	{
		Node *at = L.at;
		auto failed = [&](const char *what) {
			const sk_error *e = sk_last_error();
			fail("run", at, std::string(what) + " on " + opt.lower + ": " + (e && e->message ? e->message : "failed"));
		};
		/* the target; a ggml device that can't hold a step (Float64, integer bit operations ...) runs the graph placed over it and the host
		 * (reference:cpu), and the diagnostics say so */
		auto on = [&](bool split, sk_graph **out) {
			std::string be = opt.lower, dev;
			if (be != "reference" && be != "pjrt") { dev = split ? "devices=[\"ggml:" + be + "\", \"reference:cpu\"]" : "device=" + be; be = split ? "auto" : "ggml"; }
			const char *optv[1] = { dev.c_str() };
			sk_backend_spec spec;
			memset(&spec, 0, sizeof spec);
			spec.struct_size = sizeof spec; spec.backend = be.c_str();
			if (!dev.empty()) { spec.options = optv; spec.noptions = 1; }
			std::vector<std::string> pv = { "prefer=accuracy", "matmul_precision=highest" };
			pv.insert(pv.end(), opt.policy.begin(), opt.policy.end());   /* (later keys replace earlier ones) */
			std::vector<const char *> pol;
			for (const std::string &x : pv) pol.push_back(x.c_str());
			sk_graph *gb = nullptr;
			bool ok = sk_graph_with_backend(L.g, &spec, &gb) == SK_OK && sk_graph_with_policy(gb, pol.data(), pol.size(), out) == SK_OK;
			if (gb) sk_graph_release(gb);
			return ok;
		};
		std::vector<sk_binding> binds;
		std::vector<DLManagedTensorVersioned *> held;
		struct Release { std::vector<DLManagedTensorVersioned *> &h; ~Release() { for (auto *x : h) x->deleter(x); } } rel{ held };   /* (an output may be a view of an input) */
		for (auto &h : host) {
			held.push_back(host_dl(h.second));
			sk_binding b; memset(&b, 0, sizeof b);
			b.name = h.first.c_str(); b.value.kind = SK_VALUE_TENSOR; b.value.u.tensor = held.back();
			binds.push_back(b);
		}
		std::vector<DLManagedTensorVersioned *> res(L.names.size(), nullptr);
		/* explain=true: which standard-library calls became named operations, and the operations of each stage of the placement */
		auto explain = [&](sk_graph *gx) {
			if (!opt.explain) return;
			std::string msg = "lowered onto " + opt.lower + "; the standard library's calls that became libskein's named operations:";
			if (named_used.empty()) msg += " none";
			for (auto &kv : named_used) msg += " " + kv.first + " " + std::to_string(kv.second);
			char *pj = nullptr;
			if (sk_graph_placement(gx, binds.data(), binds.size(), &pj) == SK_OK && pj) {
				tf::Json j;
				if (j.parse(pj)) {
					for (skj *m = j.v->child; m; m = m->next) {
						if (!m->key || strcmp(m->key, "stages") != 0) continue;
						int si = 0;
						for (skj *st = m->child; st; st = st->next, si++) {
							std::string be, dev, ops;
							for (skj *f = st->child; f; f = f->next) {
								if (!f->key) continue;
								if (!strcmp(f->key, "backend") && f->str) be = f->str;
								if (!strcmp(f->key, "device") && f->str) dev = f->str;
								if (!strcmp(f->key, "op_counts")) for (skj *o = f->child; o; o = o->next) ops += std::string(ops.empty() ? "" : ", ") + o->key + " " + std::to_string((long long)o->num);
							}
							msg += "; stage " + std::to_string(si) + " (" + be + (dev.empty() ? "" : " " + dev) + "): " + ops;
						}
					}
				}
			}
			sk_free_string(pj);
			char *sj = nullptr;   /* (a graph on one device has no placement: its compiled plans) */
			if (msg.find("; stage ") == std::string::npos && sk_graph_stats(gx, &sj) == SK_OK && sj) msg += std::string("; the plans: ") + sj;
			sk_free_string(sj);
			Diag d = diag_at(at, "run", msg);
			d.severity = "info";
			notes.push_back(d);
		};
		sk_status st;
		if (L.gp) st = sk_run_sync(L.gp, binds.data(), binds.size(), nullptr, res.data(), res.size());
		else {   /* the first run: the target alone, or, when it can't run the graph, over it and the host */
			bool ok = on(false, &L.gp);
			st = ok ? sk_run_sync(L.gp, binds.data(), binds.size(), nullptr, res.data(), res.size()) : SK_E_VALUE;
			if (st != SK_OK && opt.lower != "reference" && opt.lower != "pjrt" && strstr(sk_last_error()->message ? sk_last_error()->message : "", "cannot run this graph")) {
				std::string why = sk_last_error()->message;
				size_t a = why.find("cannot run this graph: "), b2 = why.find(". To run it anyway");
				why = a == std::string::npos ? why : why.substr(a + 23, b2 == std::string::npos ? std::string::npos : b2 - a - 23);
				if (L.gp) sk_graph_release(L.gp);
				L.gp = nullptr;
				ok = on(true, &L.gp);
				L.split = true;
				st = ok ? sk_run_sync(L.gp, binds.data(), binds.size(), nullptr, res.data(), res.size()) : SK_E_VALUE;
				Diag d = diag_at(at, "run", "the lowered program ran partly on reference:cpu: " + opt.lower + " cannot run " + why);
				d.severity = "warning";
				notes.push_back(d);
			}
			if (st == SK_OK) explain(L.gp);
			else if (L.gp) { sk_graph_release(L.gp); L.gp = nullptr; }
		}
		if (st != SK_OK) failed("the lowered program failed");
		std::vector<Ten> got;
		for (DLManagedTensorVersioned *r : res) {
			DLManagedTensorVersioned *h = r;
			if (r->dl_tensor.device.device_type != kDLCPU && r->dl_tensor.device.device_type != kDLCUDAHost) {
				if (sk_transfer(ctx, r, "cpu", &h) != SK_OK) { for (auto *x : res) if (x && x->deleter) x->deleter(x); failed("reading a result"); }
			}
			got.push_back(copy_out(h));
			if (h != r && h->deleter) h->deleter(h);
		}
		for (auto *x : res) if (x && x->deleter) x->deleter(x);
		for (size_t k = 0; k < checks.size(); k++) {
			const Ten &bad = got[L.nout + 2 * k], &val = got[L.nout + 2 * k + 1];
			for (int64_t j = 0; j < bad.n(); j++) {
				if (!bad.data()[j]) continue;
				Diag d = checks[k].d;
				d.message = checks[k].msg(geti(val, j));
				throw Error{ d };
			}
		}
		std::vector<std::pair<std::string, HostTensor>> out;
		for (size_t k = 0; k < L.nout; k++) {
			HostTensor h; h.dtype = got[k].dt; h.shape = got[k].shape; h.data = *got[k].buf;
			out.push_back({ L.names[k], h });
		}
		return out;
	}

	std::vector<std::pair<std::string, HostTensor>> run_lowered(Node *at, const std::vector<std::pair<std::string, Ten>> &outs, const std::vector<Ref> &inputs,
	                                                            const std::vector<std::pair<std::string, HostTensor>> &host)
	{
		prepare_lowered(at, outs, inputs);
		return run_prepared(host);
	}

	void flatten_sym(Node *at, const std::string &name, const Value &v, std::vector<std::pair<std::string, Ten>> &out)
	{
		switch (v.t) {
		case Value::Tensor: if (v.ten.mask) not_lowered(at, "a conditional yield as a result (a filter: its length depends on the data)"); out.push_back({ name, v.ten }); return;
		case Value::Num: case Value::Boolw: out.push_back({ name, materialise(v) }); return;
		case Value::Rec: for (auto &kv : *v.rec) flatten_sym(at, name.empty() ? kv.first : name + "." + kv.first, kv.second, out); return;
		case Value::Arr: for (size_t i = 0; i < v.arr->size(); i++) flatten_sym(at, name.empty() ? std::to_string(i) : name + "." + std::to_string(i), (*v.arr)[i], out); return;
		default: fail("build", at, "the script's value" + (name.empty() ? std::string() : " '" + name + "'") + " is " + kind_name(v) + ", not a tensor");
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

	/* ---- inputs bound to files (RunOptions::binds) ---- */

	Value json_value(const skj *v)
	{
		switch (v->kind) {
		case SKJ_BOOL: return Value::boolean(v->b);
		case SKJ_NUM: return v->num == std::floor(v->num) && std::fabs(v->num) < 9007199254740992.0 ? Value::num_i((int64_t)v->num) : Value::num_d(v->num);
		case SKJ_STR: { Value x; x.t = Value::Str; x.str = v->str ? v->str : ""; return x; }
		case SKJ_ARR: { std::vector<Value> a; for (const skj *c = v->child; c; c = c->next) if (c->kind != SKJ_NULL) a.push_back(json_value(c)); return Value::array(a); }
		case SKJ_OBJ: { std::vector<std::pair<std::string, Value>> r; for (const skj *c = v->child; c; c = c->next) if (c->kind != SKJ_NULL && c->key) r.push_back({ c->key, json_value(c) }); return Value::record(r); }
		default: return Value();
		}
	}
	/* the tensors by dotted names as nested records; parts that are all numbers 0 .. n-1 make an array */
	struct Tree { Ten t; bool leaf = false; std::vector<std::pair<std::string, Tree>> kids; };
	Value tree_value(const Tree &n)
	{
		if (n.leaf) return Value::tensor(n.t);
		bool arr = !n.kids.empty();
		for (size_t i = 0; i < n.kids.size() && arr; i++) {
			const std::string &k = n.kids[i].first;
			arr = !k.empty() && k.find_first_not_of("0123456789") == std::string::npos;
		}
		if (arr) {
			std::vector<const Tree *> by(n.kids.size(), nullptr);
			for (auto &kv : n.kids) { size_t i = (size_t)std::stoull(kv.first); if (i >= by.size() || by[i]) { arr = false; break; } by[i] = &kv.second; }
			if (arr) { std::vector<Value> a; for (const Tree *t : by) a.push_back(tree_value(*t)); return Value::array(a); }
		}
		std::vector<std::pair<std::string, Value>> r;
		for (auto &kv : n.kids) r.push_back({ kv.first, tree_value(kv.second) });
		return Value::record(r);
	}
	Value bind_value(Node *at, const std::string &name, const std::string &path)
	{
		auto bad = [&](const std::string &why) { fail("build", at, "the input '" + name + "' bound to " + path + ": " + why); };
		if (path.size() > 5 && path.compare(path.size() - 5, 5, ".json") == 0) {
			std::string text;
			if (!tf::read_file(path, text)) bad("cannot read it");
			tf::Json j;
			if (!j.parse(text.c_str())) bad("not JSON");
			return json_value(j.v);
		}
		sk_graph *g = nullptr;
		if (sk_load(ctx, path.c_str(), nullptr, 0, &g) != SK_OK) bad(sk_last_error()->message ? sk_last_error()->message : "cannot load it");
		const sk_named_expr *outs = nullptr;
		size_t n = 0;
		sk_graph_outputs(g, &outs, &n);
		std::vector<Ten> vals(n);
		if (lowering) {
			for (size_t i = 0; i < n; i++) vals[i] = of_expr(Ref::borrow(outs[i].expr), 0);   /* (the file's mapped tensors: constants of the graph) */
		} else {   /* read: the reference backend computes the outputs (views of the file; conversions of quantised layouts) */
			sk_backend_spec spec;
			memset(&spec, 0, sizeof spec);
			spec.struct_size = sizeof spec; spec.backend = "reference";
			sk_graph *gr = nullptr;
			std::vector<DLManagedTensorVersioned *> res(n, nullptr);
			if (sk_graph_with_backend(g, &spec, &gr) != SK_OK || sk_run_sync(gr, nullptr, 0, nullptr, res.data(), n) != SK_OK) { if (gr) sk_graph_release(gr); sk_graph_release(g); bad(sk_last_error()->message ? sk_last_error()->message : "cannot read it"); }
			sk_graph_release(gr);
			for (size_t i = 0; i < n; i++) { vals[i] = copy_out(res[i]); res[i]->deleter(res[i]); }
		}
		Tree root;
		for (size_t i = 0; i < n; i++) {
			Tree *cur = &root;
			std::string nm = outs[i].name;
			size_t st = 0;
			while (true) {
				size_t dot = nm.find('.', st);
				std::string part = nm.substr(st, dot == std::string::npos ? std::string::npos : dot - st);
				Tree *next = nullptr;
				for (auto &kv : cur->kids) if (kv.first == part) next = &kv.second;
				if (!next) { cur->kids.push_back({ part, Tree() }); next = &cur->kids.back().second; }
				cur = next;
				if (dot == std::string::npos) break;
				st = dot + 1;
			}
			if (cur->leaf || !cur->kids.empty()) { sk_graph_release(g); bad("the name '" + nm + "' is also a group of others"); }
			cur->leaf = true; cur->t = vals[i];
		}
		sk_graph_release(g);
		return tree_value(root);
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
		if (v.t == Value::Fn && v.fn->def && (!inputs.empty() || !opt.binds.empty())) {
			Args a;
			for (auto &b : opt.binds) a.named.push_back({ b.first, bind_value(p->x, b.first, b.second) });
			for (auto &in : inputs) {
				Ten t = make(in.second.dtype, in.second.shape);
				if (t.buf->size() != in.second.data.size()) fail("build", p->x, "the input '" + in.first + "' has " + std::to_string(in.second.data.size()) + " bytes, its shape and dtype need " + std::to_string(t.buf->size()));
				if (lowering) {
					std::vector<sk_dim> d(in.second.shape.size());
					for (size_t k = 0; k < d.size(); k++) { memset(&d[k], 0, sizeof d[k]); d[k].value = in.second.shape[k]; }
					sk_expr *e = nullptr;
					if (sk_input(ctx, in.first.c_str(), (sk_dtype)in.second.dtype, (int32_t)d.size(), d.data(), &e) != SK_OK) fail("build", p->x, "the input '" + in.first + "': " + sk_last_error()->message);
					lowered_inputs.push_back(Ref(e));
					a.named.push_back({ in.first, Value::tensor(of_expr(lowered_inputs.back(), 0)) });
					continue;
				}
				memcpy(wdata(t), in.second.data.data(), t.buf->size());
				a.named.push_back({ in.first, Value::tensor(t) });
			}
			v = call_value(p->x, v, a);
		} else if (!inputs.empty() || !opt.binds.empty()) {
			fail("build", p->x, "inputs were given, but the script's value is " + std::string(kind_name(v)) + ", not a function of them");
		} else if (v.t == Value::Fn && v.fn->def) {
			bool needs = false;
			for (Node *prm : v.fn->def->v) if (!prm->z) needs = true;
			if (needs) fail("build", p->x, "the script's value is a function of its inputs: give them by name");
			Args a;
			v = call_value(p->x, v, a);
		}
		if (lowering) {
			std::vector<std::pair<std::string, Ten>> outs;
			flatten_sym(p->x, "", v, outs);
			if (compile_only) { prepare_lowered(p->x, outs, lowered_inputs); return {}; }
			return run_lowered(p->x, outs, lowered_inputs, inputs);
		}
		std::vector<std::pair<std::string, HostTensor>> out;
		flatten_out(p->x, "", v, out);
		return out;
	}
};

} // namespace

struct Program {
	std::unique_ptr<Module> m;
	std::unique_ptr<Interp> I;
	std::vector<std::pair<std::string, std::pair<int, std::vector<int64_t>>>> ins;   /* the inputs' names, dtypes and shapes */
};
std::shared_ptr<Program> compile(std::unique_ptr<Module> m, const std::vector<std::pair<std::string, HostTensor>> &inputs, const RunOptions &opt)
{
	if (!m->main || m->failed()) throw Error{ { "error", "load", m->main ? m->main->path : "", 0, 0, "the script did not load" } };
	if (opt.lower.empty()) throw Error{ { "error", "build", m->main->path, 0, 0, "sk_lang_compile() needs lower=<target>: it keeps the lowered program" } };
	std::shared_ptr<Program> p(new Program);
	p->m = std::move(m);
	p->I.reset(new Interp(*p->m, opt));
	p->I->compile_only = true;
	p->I->script(inputs);
	p->I->compile_only = false;
	for (auto &in : inputs) p->ins.push_back({ in.first, { in.second.dtype, in.second.shape } });
	return p;
}
std::vector<std::pair<std::string, HostTensor>> run(Program &p, const std::vector<std::pair<std::string, HostTensor>> &inputs, std::vector<Diag> &diags)
{
	if (inputs.size() != p.ins.size()) throw Error{ { "error", "run", p.m->main->path, 0, 0, "the program takes " + std::to_string(p.ins.size()) + " inputs, got " + std::to_string(inputs.size()) } };
	std::vector<std::pair<std::string, HostTensor>> in;
	for (auto &want : p.ins) {   /* (by name, in the order the program was compiled with; the same dtype and shape) */
		const HostTensor *h = nullptr;
		for (auto &x : inputs) if (x.first == want.first) h = &x.second;
		if (!h) throw Error{ { "error", "run", p.m->main->path, 0, 0, "the input '" + want.first + "' is missing" } };
		if (h->dtype != want.second.first || h->shape != want.second.second)
			throw Error{ { "error", "run", p.m->main->path, 0, 0, "the input '" + want.first + "' is " + dt_short(h->dtype) + shape_str(h->shape) + "; the program was compiled for " + dt_short(want.second.first) + shape_str(want.second.second) } };
		in.push_back({ want.first, *h });
	}
	size_t before = p.I->notes.size();
	std::vector<std::pair<std::string, HostTensor>> out = p.I->run_prepared(in);
	diags.assign(p.I->notes.begin() + (long)before, p.I->notes.end());
	return out;
}
std::vector<Diag> compile_notes(Program &p) { std::vector<Diag> d = p.m->diags; d.insert(d.end(), p.I->notes.begin(), p.I->notes.end()); return d; }

std::vector<std::pair<std::string, HostTensor>> run(Module &m, const std::vector<std::pair<std::string, HostTensor>> &inputs, const RunOptions &opt)
{
	if (!m.main || m.failed()) throw Error{ { "error", "load", m.main ? m.main->path : "", 0, 0, "the script did not load" } };
	Interp I(m, opt);
	std::vector<std::pair<std::string, HostTensor>> out = I.script(inputs);
	m.diags.insert(m.diags.end(), I.notes.begin(), I.notes.end());
	return out;
}

} // namespace lang
} // namespace sk
