// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang's reference interpreter: slow, plain and meant to be obviously correct, the oracle for a later lowering.
 *
 * It walks the checked tree over host tensors. The primitive computations (arithmetic, comparisons, exp, matmul, reductions, casts ...) are
 * libskein's reference backend, one operation at a time (an expression of constants evaluated eagerly). What is new is the language: foreach
 * (yield, state, `&` write-back, sequential, merge), broadcasting, zip, records, function values and
 * `if` expressions. Data movement (elements, views, brackets, stacking yields, scatters) is plain C++ over bytes. Combining values by key
 * and through brackets (`x[i] += v`) is element by element in order, each operation computed in double (or 64-bit integers) and rounded
 * once to the dtype: the in-order result.
 *
 * Numbers are weak scalars, as in libskein: they take the dtype of the tensor they meet; alone, an integer is Int64, a float Float64, a
 * Bool Bool. Errors are build errors (what dtypes, shapes and the arguments decide) or run errors (what the data decides), with the file,
 * line and column of the node. */
#include "lang.h"
#include <climits>
#include "../build.h"
#include "../core.h"
#include "../tensorfile.h"
#include "../kernel.h"
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cinttypes>
#include <cstring>
#include <functional>
#include <mutex>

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
	bool weak = false;                                   /* a number computed in the graph (0-d), a list literal or a range: it takes the dtype of the tensor it meets */
	bool anykind = false;                                /* (weak) the empty literal []: of no kind yet */
	std::shared_ptr<const std::vector<uint8_t>> host;    /* lowering: a list literal's values, known when building (sizes, axes, positions) */
	bool known = false;                                  /* its values are known when building (a literal, a range of known ends, a .shape,
	                                                        what is computed from them only): its positions and asserts are checked then */
	Ref mask;                                            /* a selection whose length depends on the data: the elements (first axis) where mask holds */
	/* lowering: an integer a * i + b of one batched loop's position i (loop: its axis; -1 none; -2: range(n) itself, whose elements in a
	 * loop over it are its positions): brackets with it are a strided slice */
	struct Affine {
		int loop = -1; int64_t a = 1, b = 0, div = 1;
		/* (partial tiles) a position that is no a * i + b: its value for every element of loop axis tloop, known when building (the
		 * key of a tile in a loop over the tiles of one shape, which are not consecutive when two axes are tiled). Apart from loop,
		 * which stays -1: what reads a, b and div sees an ordinary value */
		int tloop = -1;
		std::shared_ptr<const std::vector<int64_t>> table;
	} affine;   /* (compiler round 3) div: (a * i + b) \\ div, a position counted in groups (the head of a tile) */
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
	if (bytes) for (size_t k = 0; k < parts.size(); k++) memcpy(wdata(r) + k * bytes, parts[k].data(), bytes);   /* (round 84: parts of no elements have no data, and memcpy(nullptr, nullptr, 0) is undefined; UBSan) */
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
struct Lazy;
/* x.tiles(t) of a length that is no multiple of t (decision 42): the tiles are of two shapes (four with two tiled axes), so they are no
 * one tensor. They are held as runs, each the tiles of one shape as a tensor [tiles, tile..., the other axes]; a foreach over them builds
 * its body once per run. A run's tiles lie in a block of the tile grid: `rows` tile rows by `cols` tiles a row (one axis tiled: every
 * tile is a row, cols = 1). Runs of one `group` are the same tile rows, side by side. keys: each tile's position among all the tiles
 * (row-major, the order of the yields) */
struct TileRuns {
	struct Run { int group = 0; int64_t rows = 0, cols = 0; std::vector<int64_t> keys; };
	std::vector<Run> runs;
	int64_t n = 0;   /* the tiles in all */
	bool same(const TileRuns &o) const
	{
		if (runs.size() != o.runs.size()) return false;
		for (size_t k = 0; k < runs.size(); k++) if (runs[k].group != o.runs[k].group || runs[k].keys != o.runs[k].keys) return false;
		return true;
	}
};

struct Value {
	enum T { Void, Num, Boolw, Tensor, Str, Arr, Rec, Fn, Zip, DType, Later, Tiles } t = Void;
	bool isint = false;
	bool big = false;           /* an integer literal above i64 (i holds its 64 bits): it meets only u64 */
	int64_t i = 0;
	double d = 0;
	bool b = false;
	Ten ten;
	std::string str;
	int dt = -1;
	std::shared_ptr<const std::vector<Value>> arr;                               /* Arr, Zip */
	std::shared_ptr<const std::vector<std::pair<std::string, Value>>> rec;       /* Rec */
	std::shared_ptr<const Closure> fn;
	std::shared_ptr<Lazy> lazy;                                                  /* Later: a value not built yet (Interp::eval_lazy) */
	std::shared_ptr<const TileRuns> runs;                                        /* Tiles: x.tiles(t) with a shorter last tile; arr holds a tensor [tiles, tile...] per run */
	/* (round 94) a record field of sk_lang_build given by a resolver: made the first time it is read (get_field); Void until then */
	struct Field { std::function<sk_expr *()> make; std::shared_ptr<Value> made; };
	std::shared_ptr<Field> field;

	static Value num_i(int64_t v) { Value x; x.t = Num; x.isint = true; x.i = v; x.d = (double)v; return x; }
	static Value num_d(double v) { Value x; x.t = Num; x.d = v; return x; }
	static Value boolean(bool v) { Value x; x.t = Boolw; x.b = v; return x; }
	static Value tensor(const Ten &t) { Value x; x.t = Tensor; x.ten = t; return x; }
	static Value array(std::vector<Value> v) { Value x; x.t = Arr; x.arr = std::make_shared<const std::vector<Value>>(std::move(v)); return x; }
	static Value record(std::vector<std::pair<std::string, Value>> v) { Value x; x.t = Rec; x.rec = std::make_shared<const std::vector<std::pair<std::string, Value>>>(std::move(v)); return x; }
	bool weak() const { return t == Num || t == Boolw; }
};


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
	case Value::Zip: return "a zip"; case Value::DType: return "a dtype"; case Value::Later: return "a value";
	case Value::Tiles: return "tiles with a shorter last tile (they are of two shapes, so they can only be looped over: foreach (x.tiles(t) as tile))";
	}
	return "?";
}

std::string describe(const Value &v)
{
	if (v.t == Value::Tensor) return std::string(dt_short(v.ten.dt)) + shape_str(v.ten.shape);
	if (v.t == Value::Num) { char b[64]; if (v.isint) snprintf(b, sizeof b, "%" PRId64, v.i); else snprintf(b, sizeof b, "%.17g", v.d); return b; }
	if (v.t == Value::Str) { std::string t = v.str.size() > 24 ? v.str.substr(0, 21) + "..." : v.str; return "\"" + t + "\""; }
	if (v.t == Value::Boolw) return v.b ? "true" : "false";
	if (v.t == Value::Rec && v.rec) {   /* (a short preview: its first fields) */
		std::string r = "record {";
		size_t n = 0;
		for (auto &kv : *v.rec) { if (n == 3) { r += ", ..."; break; } r += (n++ ? ", " : " ") + kv.first; }
		return r + (n ? " }" : "}");
	}
	if (v.t == Value::Arr) return "list of " + std::to_string(v.arr->size());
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

/* a foreach's result (or a pure block ending in one, or an element-wise function of such) not built yet: reading part of it builds only
 * that part (Interp::restrict); anything else builds all of it once (Interp::force). It keeps the variables and the loop context of where
 * it was written */
struct Lazy {
	int kind = 0;                       /* 0 a foreach, 1 a block ending in one, 2 an element-wise call */
	Node *n = nullptr;
	Env env;
	std::vector<int64_t> loops;
	std::vector<Ten> path;
	int lb = 0;
	Value f;                            /* 2: the function and its arguments (some of them Later) */
	std::vector<Value> args;
	std::shared_ptr<Value> full;        /* built: the whole value */
};

struct DLHold {
	DLManagedTensorVersioned t;
	std::vector<int64_t> shape;
	std::vector<uint8_t> data;
};
void dl_delete(DLManagedTensorVersioned *t) { delete (DLHold *)t->manager_ctx; }
bool dl_contiguous(const DLTensor &t)   /* (row-major, or no strides) */
{
	if (!t.strides) return true;
	int64_t want = 1;
	for (int a = t.ndim - 1; a >= 0; a--) { if (t.shape[a] != 1 && t.strides[a] != want) return false; want *= t.shape[a]; }
	return true;
}

struct Interp {
	Module &m;
	RunOptions opt;
	sk_context *ctx = nullptr;
	std::unique_ptr<Builder> B;
	uint64_t gen = 0;
	std::vector<Node *> active;                 /* the definitions being evaluated (recursion through function values) */
	std::vector<std::string> active_names;
	/* a named function's calls being built (build-time recursion, round 76): per call its arguments' measures (per argument: its rank and
	 * its length for a tensor, its length for a list, its value for a non-negative integer known when building; -1 none) and which of
	 * them have shrunk at every recursive call so far */
	struct Measured { Node *def; std::vector<int64_t> m; std::vector<bool> cand; };
	std::vector<Measured> measured;
	/* a nest's yields: plain (each one value, or, spread[k] > 0, a statement loop's yields passed on: spread[k] values stacked on its first
	 * axis), their masks */
	struct Collector { std::vector<Value> plain; std::vector<Ten> masks; std::vector<int64_t> spread; std::vector<Node *> ats; };
	std::vector<Collector *> collectors;

	/* lowering (RunOptions::lower): the program built as one graph of libskein expressions, then run on a backend */
	bool lowering = false;
	std::vector<int64_t> loops;        /* the sizes of the batched loops around the code being built: their axes lead every value inside */
	std::map<const Node *, size_t> loop_axis;   /* a batched loop being built: its axis among loops */
	bool compile_only = false;         /* sk_lang_compile: the lowered program built, not run */
	int lb = 0;                        /* prim(): the loop axes in front of its operands, for builds that name axes */
	std::vector<Ten> path;             /* the conditions of the symbolic ifs around the code being built (each the conjunction so far) */
	struct Check { Diag d; Ref bad, val; std::function<std::string(int64_t)> msg; };
	std::vector<Check> checks;         /* the lowered program's run checks: the first element where bad holds fails, in order */
	int nparams = 0;
	std::vector<Ref> lowered_inputs;
	std::vector<Diag> notes;           /* warnings of the run (a lowered program placed partly on the host) */

	std::shared_ptr<sk_context> shared_ctx;   /* (programs with states: one context for all, so that their device tensors pass between them) */
	/* a state kept on the device between runs (RunOptions::states), shared by programs that share states */
	struct Held { DLManagedTensorVersioned *t = nullptr; ~Held() { if (t && t->deleter) t->deleter(t); } };
	std::map<std::string, std::shared_ptr<Held>> kept;

	static std::shared_ptr<sk_context> states_context()
	{
		static std::mutex mu;
		static std::weak_ptr<sk_context> w;
		std::lock_guard<std::mutex> g(mu);
		std::shared_ptr<sk_context> c = w.lock();
		if (c) return c;
		sk_context *x = nullptr;
		if (sk_context_create(nullptr, &x) != SK_OK) throw Error{ { "error", "build", "", 0, 0, "cannot create a libskein context" } };
		c.reset(x, [](sk_context *y) { sk_context_release(y); });
		w = c;
		return c;
	}
	Interp(Module &mm, const RunOptions &o) : m(mm), opt(o)
	{
		lowering = !o.lower.empty();
		if (!o.states.empty()) { shared_ctx = states_context(); ctx = shared_ctx.get(); }
		else if (sk_context_create(nullptr, &ctx) != SK_OK) throw Error{ { "error", "build", "", 0, 0, "cannot create a libskein context" } };
		B.reset(new Builder(ctx));
	}
	/* (round 94, sk_lang_build) built into the caller's context: the expressions are the caller's, nothing runs here */
	bool external_ctx = false;
	Interp(Module &mm, const RunOptions &o, sk_context *external) : m(mm), opt(o), external_ctx(true)
	{
		lowering = true;
		ctx = external;
		B.reset(new Builder(ctx));
	}
	~Interp() { release_lowered(); B.reset(); kept.clear(); if (ctx && !shared_ctx && !external_ctx) sk_context_release(ctx); }

	/* the calls being built (call_def): an error inside the standard library is reported at the program's call into it (round 76: std.skein
	 * holds definitions such as reshape, whose asserts are the caller's errors) */
	std::vector<const Node *> sites;
	const Node *user_at(const Node *n)
	{
		if (!n || !m.std || n->file != m.std) return n;
		for (size_t i = sites.size(); i-- > 0;) if (sites[i] && sites[i]->file != m.std) return sites[i];
		return n;
	}
	/* ---- one error format (round 76): the location, the source line, the failing operation's operand underlined (spans nest: a["x"][0]
	 * underlines its whole left side), and "op needs X, got Y" with a short preview of the value ---- */
	/* the one function errors go through: op needs X, got Y (located at the operand, its span underlined) */
	[[noreturn]] void need(const char *phase, const Node *at, const Node *operand, const std::string &op, const std::string &needs, const Value &got, const std::string &hint = "")
	{
		const Node *o = user_at(operand ? operand : at);
		if (o != (operand ? operand : at)) operand = nullptr;   /* (inside the standard library: the call site, as other errors) */
		std::string msg = op + " needs " + needs + ", got " + describe(got) + (hint.empty() ? "" : ": " + hint);
		Diag d;
		d.severity = "error"; d.phase = phase;
		const Node *n = operand ? operand : o;
		int line = n ? n->line : 0, col = n ? n->col : 0;
		if (operand) { line = INT_MAX; col = INT_MAX; span_start(operand, line, col); if (operand->paren && col > 1) col--; }
		d.file = n && n->file ? n->file->path : (m.main ? m.main->path : "");
		d.line = line; d.col = col; d.message = msg + (operand ? excerpt(operand) : "");
		throw Error{ d };
	}

	[[noreturn]] void fail(const char *phase, const Node *n, const std::string &msg)
	{
		n = user_at(n);
		Diag d;
		d.severity = "error"; d.phase = phase; d.file = n && n->file ? n->file->path : (m.main ? m.main->path : "");
		d.line = n ? n->line : 0; d.col = n ? n->col : 0; d.message = msg;
		throw Error{ d };
	}

	/* ---- the reference backend, one operation at a time ---- */

	std::map<std::string, Ref> interned;   /* (compiler round 3) constant(): small position tensors by content */
	Ref constant(const Ten &t)
	{
		/* (compiler round 3) a tensor of one value everywhere (the zeros and fills a loop's state starts with): full(), which a generated kernel
		 * writes as that value, not a tensor operand of the graph */
		if (!t.shape.empty() && t.n() > 1 && (t.dt == SK_FLOAT32 || t.dt == SK_INT64 || t.dt == SK_BOOL)) {
			const size_t es = t.dt == SK_INT64 ? 8 : t.dt == SK_BOOL ? 1 : 4;
			const uint8_t *d = (const uint8_t *)t.data();
			bool same = t.buf && t.buf->size() >= (size_t)t.n() * es;
			for (int64_t q = 1; q < t.n() && same; q++) if (memcmp(d, d + (size_t)q * es, es)) same = false;
			if (same) {
				bld::Items it;
				for (int64_t n : t.shape) it.push_back(bld::Item(n));
				if (t.dt == SK_FLOAT32) { float f; memcpy(&f, d, 4); return B->full(it, Opd((double)f), (sk_dtype)t.dt); }
				if (t.dt == SK_BOOL) return B->full(it, Opd(*d != 0), (sk_dtype)t.dt);
				int64_t v; memcpy(&v, d, 8);
				return B->full(it, Opd(v), (sk_dtype)t.dt);
			}
		}
		/* (compiler round 3) equal small tensors of positions made when building (k[h] and v[h] of one h) are one constant of the graph */
		const bool small = (t.dt == SK_INT64 || t.dt == SK_BOOL) && t.buf && t.buf->size() <= 65536 && !t.shape.empty();
		std::string key;
		if (small) {
			key = std::to_string(t.dt);
			for (int64_t n : t.shape) key += "," + std::to_string(n);
			key += ":" + std::string((const char *)t.data(), (size_t)t.n() * (t.dt == SK_INT64 ? 8 : 1));
			auto it = interned.find(key);
			if (it != interned.end()) return it->second;
		}
		DLManagedTensorVersioned *dl = dl_of(t);
		sk_expr *e = nullptr;
		if (sk_constant(ctx, dl, &e) != SK_OK) { dl->deleter(dl); bld::raise_last(); }
		if (small) { interned[key] = Ref(e); return interned[key]; }
		return Ref(e);
	}
	/* a host tensor as a DLPack tensor (read only; its deleter frees it) */
	DLManagedTensorVersioned *dl_of(const Ten &t)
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
		return &h->t;
	}

	/* ---- host steps (round 77): an operation no backend has (fma in one rounding, a Bool's bitcast, a filter's rows compacted) runs on the host
	 * inside the lowered graph as a callback (sk_callback: the graph runs in parts around it), exactly as interpreted ---- */
	struct HostFn { std::function<Ten(const std::vector<Ten> &)> f; Interp *self; };
	static sk_status host_cb(void *ud, const DLManagedTensorVersioned *const *in, size_t n, DLManagedTensorVersioned **out, size_t nout)
	{
		HostFn *h = (HostFn *)ud;
		try {
			std::vector<Ten> ts;
			for (size_t k = 0; k < n; k++) ts.push_back(h->self->copy_out(in[k]));
			out[0] = h->self->dl_of(h->f(ts));
		} catch (...) { return SK_E_INTERNAL; }
		(void)nout;
		return SK_OK;
	}
	/* the step's one result: dtype dt, rank ndim (-1: the first operand's shape) of the sizes dims (-1: known only when it runs) */
	Ref host_step(const std::vector<Ref> &ops, int dt, int ndim, const std::vector<int64_t> &dims, const std::function<Ten(const std::vector<Ten> &)> &f)
	{
		sk_callback_def d;
		memset(&d, 0, sizeof d);
		d.fn = host_cb; d.user_data = new HostFn{ f, this }; d.free_user_data = [](void *u) { delete (HostFn *)u; }; d.noutputs = 1;
		sk_dtype odt = (sk_dtype)dt;
		int32_t nd = ndim;
		std::vector<sk_dim> sd(dims.size());
		for (size_t k = 0; k < dims.size(); k++) { sd[k].value = dims[k]; sd[k].symbol = nullptr; sd[k].name = nullptr; }
		const sk_dim *pd = sd.data();
		d.output_dtypes = &odt; d.output_ndims = &nd; d.output_dims = ndim >= 0 ? &pd : nullptr;
		std::vector<sk_operand> v(ops.size());
		for (size_t k = 0; k < ops.size(); k++) { v[k].kind = SK_OPERAND_EXPR; v[k].u.expr = ops[k].p; }
		sk_expr *e = nullptr;
		if (sk_callback(ctx, &d, v.data(), v.size(), &e, 1) != SK_OK) { delete (HostFn *)d.user_data; bld::raise_last(); }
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
	Value prim(const Node *at, const std::vector<Value> &ops0, const std::function<Ref(std::vector<Opd> &)> &build, bool ew = true)
	{
		/* lowering: values known when building (a literal, a .shape, arithmetic of them: Ten::host) are computed now, so sizes made from
		 * them stay known (round 76: the SkeinLang reshape's sizes) */
		bool known = lowering, any_host = false;
		for (const Value &v : ops0) if (v.t == Value::Tensor && (v.ten.sym ? !v.ten.host || !v.ten.batch.empty() || !v.ten.known : true)) known = false; else if (v.t == Value::Tensor) any_host = true;
		std::vector<Value> hostops;
		if (known && any_host) {
			hostops = ops0;
			for (Value &v : hostops) if (v.t == Value::Tensor) { Ten h = v.ten; h.sym = Ref(); h.buf = v.ten.host; h.host = nullptr; v.ten = h; }
			lowering = false;
			Value r;
			try { r = prim(at, hostops, build, ew); } catch (...) { lowering = true; throw; }
			lowering = true;
			if (r.t != Value::Tensor) return r;
			Ten q = to_sym(r.ten); q.weak = r.ten.weak; q.known = true; q.host = r.ten.buf;
			return Value::tensor(q);
		}
		const std::vector<Value> &ops = ops0;
		bool all_weak = true, any_sym = false, weak_ten = false;
		int p = -1;
		for (const Value &v : ops) {
			if (v.t != Value::Tensor && !v.weak()) fail("build", at, std::string("expected a tensor or a number, got ") + kind_name(v));
			if (v.t == Value::Tensor) {
				if (v.ten.sym) any_sym = true;
				if (v.ten.weak) weak_ten = true;
				else { all_weak = false; p = p < 0 ? v.ten.dt : promote(at, p, v.ten.dt); }
			}
		}
		if (any_sym) return prim_sym(at, ops, build, ew);
		Ten r;
		try {
			std::vector<Opd> o;
			for (const Value &v : ops) {
				if (v.t == Value::Tensor && v.ten.weak && p >= 0) { int t = weak_target(at, p, v.ten.dt); Ref c = constant(v.ten); o.push_back(Opd(t == v.ten.dt ? c : B->cast(Opd(c), t))); }   /* (a weak tensor, a list literal: the typed one's dtype) */
				else o.push_back(opd(v, all_weak && !weak_ten));
			}
			Ref e = build(o);
			try { r = evaluate(e); }
			catch (Fail &f) { fail("run", at, f.msg); }
		} catch (Fail &f) { fail("build", at, f.msg); }
		r.known = true;
		for (const Value &v : ops) if (v.t == Value::Tensor && !v.ten.known) r.known = false;
		if (all_weak && r.shape.empty() && (r.known || !weak_ten)) return weaken(r);   /* (known numbers: a number again) */
		if (all_weak) r.weak = true;   /* (weak tensors and numbers only: still weak) */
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
			Value r = prim2(at, it->second, a, b);
			/* an affine function of a loop's position stays one: i + b, i - b, b + i, a * i, i * a (b, a built-time integers) */
			if (lowering && r.t == Value::Tensor && (op == "+" || op == "-" || op == "*")) {
				const Value *t = a.t == Value::Tensor ? &a : &b, *k = a.t == Value::Tensor ? &b : &a;
				if (t->t == Value::Tensor && t->ten.affine.loop >= 0 && t->ten.affine.div == 1 && k->t == Value::Num && k->isint) {
					Ten::Affine af = t->ten.affine;
					if (op == "+") af.b += k->i;
					else if (op == "-") { if (t == &a) af.b -= k->i; else { af.a = -af.a; af.b = k->i - af.b; } }
					else { af.a *= k->i; af.b *= k->i; }
					r.ten.affine = af;
				}
			}
			if (lowering && r.t == Value::Tensor && (op == "+" || op == "-" || op == "*" || op == "%")) {   /* (partial tiles: a table of positions stays one) */
				const Value *t = a.t == Value::Tensor ? &a : &b, *k = a.t == Value::Tensor ? &b : &a;
				if (t->t == Value::Tensor && t->ten.affine.tloop >= 0 && k->t == Value::Num && k->isint && !(op == "%" && (t != &a || k->i <= 0))) {
					auto tb = std::make_shared<std::vector<int64_t>>(*t->ten.affine.table);
					for (int64_t &v : *tb) v = op == "+" ? v + k->i : op == "*" ? v * k->i : op == "-" ? (t == &a ? v - k->i : k->i - v) : ((v % k->i) + k->i) % k->i;
					r.ten.affine.tloop = t->ten.affine.tloop; r.ten.affine.table = tb;
				}
			}
			return r;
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

	/* ---- scalar combining (x[i] op= v): in double or 64-bit integers, rounded once ---- */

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
			t = v.ten;
			if (v.ten.dt != dt && v.ten.weak && (is_float(dt) || (is_int(dt) && is_int(v.ten.dt)))) {   /* (a weak tensor takes the dtype, as a number does) */
				Ten c = make(dt, t.shape); sk_convert((sk_dtype)t.dt, t.data(), 1, (sk_dtype)dt, wdata(c), 1, (uint64_t)t.n()); t = c;
			} else if (v.ten.dt != dt) fail("build", at, what + ": a " + describe(v) + " into " + dt_short(dt) + " elements (conversion is explicit: " + dt_short(dt) + "(...))");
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

	/* ---- names: the scopes, then the standard library ---- */

	Value builtin_value(const std::string &name) { Value v; v.t = Value::Fn; auto c = std::make_shared<Closure>(); c->builtin = name; v.fn = c; return v; }
	/* a function (named or lambda) made here: it captures the values of the names it sees now */
	Value closure(Node *def, Env &env)
	{
		Value v; v.t = Value::Fn;
		auto c = std::make_shared<Closure>();
		c->def = def;
		for (auto &sc : env.scopes) for (auto &kv : sc) c->captured[kv.first] = kv.second;
		v.fn = c;
		return v;
	}
	std::map<File *, std::shared_ptr<std::map<std::string, Value>>> modules;
	/* a used file's top level, run once: its named functions as values (what a use imports) */
	const std::map<std::string, Value> &module(File *g)
	{
		auto it = modules.find(g);
		if (it != modules.end()) return *it->second;
		Env env;
		env.file = g;
		env.scopes.emplace_back();
		for (Node *x : g->prog->v) exec(x, env);
		auto r = std::make_shared<std::map<std::string, Value>>();
		for (auto &kv : g->funcs) { auto f = env.scopes[0].find(kv.first); if (f != env.scopes[0].end()) (*r)[kv.first] = f->second; }
		modules[g] = r;
		return *r;
	}
	/* a name of the standard library: a function of std.skein, a built-in, a constant or a dtype */
	bool std_value(const std::string &s, Value &out)
	{
		if (m.std && m.std->funcs.count(s)) { const auto &mod = module(m.std); auto f = mod.find(s); if (f != mod.end()) { out = f->second; return true; } }
		if (s == "inf") { out = Value::num_d(INFINITY); return true; }
		if (s == "?") { out = Value::num_i(-1); return true; }   /* (the size that makes a reshape fit; -1 anywhere else) */
		if (s == "nan") { out = Value::num_d(NAN); return true; }
		if (s == "pi") { out = Value::num_d(M_PI); return true; }
		if (s == "e") { out = Value::num_d(M_E); return true; }
		if (is_dtype_name(s)) { out.t = Value::DType; out.dt = dt_of_name(s); return true; }
		if (is_builtin(s)) { out = builtin_value(s); return true; }
		return false;
	}
	std::set<std::string> failed_unused;   /* names of unused lets whose value failed to compute (see exec) */
	Value name(Node *n, Env &env)
	{
		if (Value *v = env.find(n->s)) return v->t == Value::Later ? force(*v) : *v;
		if (failed_unused.count(n->s)) fail("run", n, "'" + n->s + "' is an unused value that failed to compute");
		Value r;
		if (std_value(n->s, r)) return r;
		fail("build", n, "unknown name '" + n->s + "'");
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
				if (dt == "float") ok = have >= 0 ? is_float(have) : weakf || weaki;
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
			} else fail("build", ty, what + " is " + kind_name(v) + ", but its annotation says " + dt);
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
		for (size_t i = 0; i < active.size() && def->k != K::Func; i++) {   /* (a named function: its measure below) */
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
				defaults[i] = eval(params[i]->z, env);   /* (it sees the parameters before it: softmax(x, axis = x.shape.length - 1)) */
				given[i] = &defaults[i];
			}
			bind(params[i], params[i]->y, *given[i], env, tvars, "the argument");
		}
		if (def->file == m.std && def->s == "__text" && given.size() == 1) {   /* a template literal's ${x} (round 82): a string as it is, an integer
			* known when building as its digits (computed here, as the definition gives it: round 81, 308 keys took 0.14 s through the
			* recursion), anything else a build error */
			const Value &v = *given[0];
			auto no = [&](const std::string &what) {
				fail("build", at, "${} takes a string or an integer known when building, not " + what);
			};
			if (v.t == Value::Str) return v;   /* (concat takes it as u8) */
			if (v.t == Value::Tensor && v.ten.dt == SK_UINT8 && v.ten.shape.size() == 1 && v.ten.batch.empty()) return v;
			if (v.t == Value::Num && !v.isint) no("a float");
			if (v.t == Value::Rec) no("a record");
			if (v.t == Value::Boolw || (v.t == Value::Tensor && v.ten.dt == SK_BOOL)) no("a Bool");
			if (v.t != Value::Num && v.t != Value::Tensor) no("this value (" + std::string(v.t == Value::Arr ? "a list" : v.t == Value::Fn ? "a function" : "not a tensor") + ")");
			if (v.t == Value::Tensor) {
				if (!v.ten.shape.empty() || !v.ten.batch.empty()) no("a tensor of shape " + shape_str(v.ten.shape) + " (only a u8 string of one axis or one integer)");
				if (!is_int(v.ten.dt)) no(std::string("a float (") + dt_short(v.ten.dt) + ")");
				if (!v.ten.known || (v.ten.sym ? !v.ten.host : !v.ten.buf)) no("a run-time value (known only when the program runs: an input, data computed from one, or the position of a loop of more than 4096 elements)");
			}
			bool ok = false; int64_t k = 0;
			if (v.t == Value::Num && v.isint) { ok = true; k = v.i; }
			else if (v.t == Value::Tensor && v.ten.shape.empty() && v.ten.batch.empty() && is_int(v.ten.dt) && v.ten.known && (!v.ten.sym ? v.ten.buf : v.ten.host)) {
				Ten h = v.ten; if (h.sym) h.buf = h.host;
				ok = true; k = geti(h, 0);
			}
			if (ok) {
				Ten t = str_tensor(std::to_string(k));
				if (!lowering) return Value::tensor(t);
				Ten q = to_sym(t); q.known = true; q.host = t.buf;
				return Value::tensor(q);
			}
		}
		if (lowering && def->file == m.std) {   /* a standard-library function that is one of libskein's named operations: that operation */
			Value r;
			if (named_op(at, def->s, env, r)) return r;
		}
		size_t nmeasured = measured.size();
		if (def->k == K::Func) {
			Measured me{ def, {}, {} };
			for (const Value *g : given) {
				const Value &v = *g;
				int64_t rank = -1, len = -1;
				if (v.t == Value::Tensor && !v.ten.mask) {
					rank = (int64_t)v.ten.shape.size(); if (rank) len = v.ten.shape[0];
					else if (is_int(v.ten.dt) && v.ten.batch.empty() && (!v.ten.sym ? v.ten.buf : v.ten.host)) {   /* (a known 0-d integer: its value, round 80) */
						Ten h = v.ten; if (h.sym) h.buf = h.host;
						int64_t x = geti(h, 0); if (x >= 0) len = x;
					}
				}
				else if (v.t == Value::Arr) len = (int64_t)v.arr->size();
				else if (v.t == Value::Num && v.isint && v.i >= 0) len = v.i;
				me.m.push_back(rank); me.m.push_back(len);
			}
			me.cand.assign(me.m.size(), true);
			for (size_t i = measured.size(); i-- > 0;) {
				if (measured[i].def != def) continue;
				const Measured &pr = measured[i];
				bool any = false;
				for (size_t k = 0; k < me.m.size(); k++) { me.cand[k] = pr.cand[k] && me.m[k] >= 0 && pr.m[k] >= 0 && me.m[k] < pr.m[k]; any = any || me.cand[k]; }
				if (!any) {
					std::string args;
					for (size_t k = 0; k < given.size(); k++) args += (k ? ", " : "") + describe(*given[k]);
					std::string msg = def->s + " calls itself (" + args + ") without shrinking a measure known when building: some argument's rank, list length or non-negative integer must be smaller at every recursive call, so the recursion ends when the program is built";
					for (const Value *g : given)   /* (an integer from run-time data: a loop whose position it is runs element by element, its positions known; round 80) */
						if (g->t == Value::Tensor && g->ten.shape.empty() && is_int(g->ten.dt) && (g->ten.sym ? !g->ten.host : !g->ten.known)) { NeedsKnown nk; nk.d.severity = "error"; nk.d.phase = "build"; try { fail("build", at, msg); } catch (Error &e) { nk.d = e.d; } throw nk; }
					fail("build", at, msg);
				}
				break;
			}
			measured.push_back(me);
			env.scopes.back().emplace(def->s, [&] { Value v; v.t = Value::Fn; auto c = std::make_shared<Closure>(); c->def = def; if (captured) c->captured = *captured; v.fn = c; return v; }());   /* (it sees its own name, unless a parameter has it) */
		}
		active.push_back(def);
		active_names.push_back(def_name(def));
		sites.push_back(at);
		std::vector<Collector *> saved;
		saved.swap(collectors);   /* a function's own loops collect their own yields */
		Value r;
		try { r = eval(def->x, env); }
		catch (...) { collectors.swap(saved); active.pop_back(); active_names.pop_back(); sites.pop_back(); measured.resize(nmeasured); throw; }
		measured.resize(nmeasured);
		sites.pop_back();
		collectors.swap(saved);
		active.pop_back();
		active_names.pop_back();
		return r;
	}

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
		if (v.t == Value::Tensor && v.ten.sym && v.ten.known && v.ten.host && v.ten.shape.empty() && is_int(v.ten.dt)) { Ten h = v.ten; h.buf = v.ten.host; return geti(h, 0); }   /* (round 94: i64(...) of a number known when building) */
		if (v.t == Value::Tensor && v.ten.sym && v.ten.shape.empty() && is_int(v.ten.dt)) not_lowered(at, what + " that depends on the data (sizes, counts and positions in an array must be known when the program is built)");
		if (v.t == Value::Tensor && v.ten.shape.empty() && is_int(v.ten.dt)) return geti(v.ten, 0);
		fail("build", at, what + " must be an integer, got " + describe(v));
	}
	std::vector<int64_t> shape_arg(Node *at, const Value &v, const std::string &what)
	{
		std::vector<int64_t> s = int_list(at, v, what);
		for (int64_t d : s) if (d < 0) fail("build", at, what + ": a negative size " + std::to_string(d));
		return s;
	}
	/* an axis: 0 .. rank - 1 (nothing counts from the end) */
	void check_axis(Node *at, int64_t ax, size_t rank, const std::string &what = "a tensor")
	{
		if (ax < 0 || ax >= (int64_t)rank)
			fail("build", at, "axis " + std::to_string(ax) + " is out of bounds for " + what + " of rank " + std::to_string(rank) +
			     (rank ? " (axes 0.." + std::to_string(rank - 1) + ")" : " (it has no axes)"));
	}
	/* axis: (def: the axis without one; -1 the last) */
	int64_t axis_arg(Node *at, Args &a, size_t ndim, int64_t def)
	{
		const Value *v = named(a, "axis");
		if (!v) return def < 0 ? (int64_t)ndim - 1 : def;
		int64_t ax = int_arg(at, *v, "axis");
		check_axis(at, ax, ndim);
		return ax;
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
		if (v.t == Value::Tensor) {   /* (a conversion types a weak tensor: [1, 2].f32() is f32) */
			/* (round 94) to the dtype it has: itself, no cast step (a backend's patterns read a weight as it is: ggml's joined products) */
			Value r = prim(at, { v }, [&](std::vector<Opd> &o) { if (v.ten.dt == dt && o[0].e.p) return o[0].e; return B->cast(o[0], dt); });
			if (r.t == Value::Tensor) { r.ten.weak = false; r.ten.anykind = false; r.ten.known = v.ten.known && (!lowering || r.ten.host); }
			return r;
		}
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
			r.known = true;   /* (numbers and literals converted: known when building, round 80: i64(42) as digits' argument) */
			if (!lowering) return Value::tensor(r);
			Ten q = to_sym(r); q.known = true; q.host = r.buf;
			return Value::tensor(q);
		}
		fail("build", at, std::string("cannot convert ") + kind_name(v) + " to " + dt_short(dt));
	}

	Value reduce(Node *at, const std::string &f, Args &a)
	{
		Value x = a.pos[0];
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
			if (av->t == Value::Arr || (av->t == Value::Tensor && av->ten.shape.size() == 1)) axes = int_list(at, *av, "axis");   /* (a list, a literal, a to b) */
			else axes.push_back(int_arg(at, *av, "axis"));
			for (int64_t &ax : axes) check_axis(at, ax, t.shape.size());
			std::set<int64_t> once(axes.begin(), axes.end());
			if (once.size() != axes.size()) fail("build", at, f + "(): an axis twice");
			if (axes.empty()) return x;   /* (a reduction over no axes: each element alone) */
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
		if (f == "prod") r = prim(at, { tv }, [&](std::vector<Opd> &o) { std::vector<int64_t> a2 = ax(); return B->reduce("prod", o[0].e, &a2, keep); }, false);
		else if (f == "sum" || f == "mean") {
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
		if (f == "firstElement" || f == "lastElement") {   /* (the axis removed) */
			only(at, f, a, 1, 1, { "axis" });
			size_t ax = (size_t)axis_arg(at, a, t.shape.size(), 0);
			if (t.shape[ax] == 0) fail("run", at, f + "() of an empty axis: there is no element");
			Ten r = take_axis_any(t, ax, { f == "firstElement" ? 0 : t.shape[ax] - 1 });
			r.shape.erase(r.shape.begin() + (long)ax);
			if (r.sym) r.sym = reshape(r.sym, cat(r.batch, r.shape));
			return Value::tensor(r);
		}
		only(at, f, a, 1, 2, { "axis" });
		size_t ax = (size_t)axis_arg(at, a, t.shape.size(), 0);
		int64_t len = t.shape[ax];
		std::vector<int64_t> pos;
		if (f == "first" || f == "last") {
			int64_t n = std::min(count_arg("n"), len);
			for (int64_t i = 0; i < n; i++) pos.push_back(f == "first" ? i : len - n + i);
		} else if (f == "from") {
			if (a.pos.size() != 2) fail("build", at, "from(i) takes one argument");
			int64_t i0 = int_arg(at, a.pos[1], "from(i)");
			if (i0 < 0) fail("run", at, "position " + std::to_string(i0) + " is out of bounds for from() (positions start at 0; past the end, from() is empty)");
			for (int64_t i = i0; i < len; i++) pos.push_back(i);
		} else if (f == "reverse") {
			only(at, f, a, 1, 1, { "axis" });
			for (int64_t i = len; i-- > 0;) pos.push_back(i);
		} else if (f == "step") {
			int64_t k = count_arg("k");
			if (k == 0) fail("run", at, "step(0): the step must be at least 1");
			for (int64_t i = 0; i < len; i += k) pos.push_back(i);
		}
		if (t.mask) not_lowered(at, f + "() of a conditional yield (its length depends on the data)");   /* (was an uncaught builder error: round 75) */
		return Value::tensor(take_axis_any(t, ax, pos));
	}

	/* ---- kinds don't mix (round 76) ----
	 * A plain number is weak, of a kind: bool, int or float. Two typed tensors mix only of one dtype; a weak int meets int and float tensors
	 * and must fit the dtype exactly; a weak float meets float tensors and may round but not overflow; a weak bool meets only Bools; weak
	 * numbers of different kinds mix only int with float */
	static int kind_of_dt(int dt) { return dt == SK_BOOL ? 0 : is_int(dt) ? 1 : 2; }
	static const char *kind_word(int k) { return k == 0 ? "a Bool" : k == 1 ? "an integer" : "a float"; }
	/* whether the weak number v (kind 1 or 2) is held by dt exactly (an integer) or without overflowing (a float) */
	bool weak_fits(const Value &v, int dt, std::string &why)
	{
		char b[96];
		if (v.isint) {
			if (v.big) { if (dt == SK_UINT64) return true; snprintf(b, sizeof b, "%llu", (unsigned long long)v.i); why = std::string(b) + " is above i64: only u64 holds it"; return false; }
			if (is_int(dt)) {
				int bits = (int)esize(dt) * 8;
				bool ok = is_uint(dt) ? v.i >= 0 && (bits == 64 || v.i < ((int64_t)1 << bits)) : (bits == 64 || (v.i >= -((int64_t)1 << (bits - 1)) && v.i < ((int64_t)1 << (bits - 1))));
				if (!ok) { snprintf(b, sizeof b, "%lld", (long long)v.i); why = std::string(b) + " does not fit " + dt_short(dt); }
				return ok;
			}
			double d = (double)v.i, r = d;
			bool exact = d < 9223372036854775807.0 && d >= -9223372036854775808.0 && (int64_t)d == v.i;
			if (exact) { std::vector<uint8_t> tmp(esize(dt)); sk_convert(SK_FLOAT64, &d, 1, (sk_dtype)dt, tmp.data(), 1, 1); sk_convert((sk_dtype)dt, tmp.data(), 1, SK_FLOAT64, &r, 1, 1); exact = r == d; }
			if (!exact) { snprintf(b, sizeof b, "%lld", (long long)v.i); why = std::string(b) + " is not exactly a " + dt_short(dt) + " (convert it: " + dt_short(dt) + "(...))"; }
			return exact;
		}
		if (!std::isfinite(v.d) || dt == SK_FLOAT64) return true;
		double d = v.d, r = 0;
		std::vector<uint8_t> tmp(esize(dt));
		sk_convert(SK_FLOAT64, &d, 1, (sk_dtype)dt, tmp.data(), 1, 1);
		sk_convert((sk_dtype)dt, tmp.data(), 1, SK_FLOAT64, &r, 1, 1);
		if (std::isfinite(r)) return true;
		snprintf(b, sizeof b, "%.17g", v.d);
		why = std::string(b) + " overflows " + dt_short(dt);
		return false;
	}
	void kinds(const Node *at, const std::vector<const Value *> &vs)
	{
		int typed = -1, wkind = -1;
		const Value *tv = nullptr;
		for (const Value *v : vs) {
			if (v->t == Value::Tensor && !v->ten.weak) {
				if (typed >= 0 && typed != v->ten.dt) fail("build", at, std::string(dt_short(typed)) + " and " + dt_short(v->ten.dt) + " do not mix: two tensors of different dtypes never do (convert one: " + dt_short(typed) + "(x))");
				typed = v->ten.dt; tv = v;
			}
		}
		for (const Value *v : vs) {
			int k;
			if (v->t == Value::Boolw) k = 0;
			else if (v->t == Value::Num) k = v->isint ? 1 : 2;
			else if (v->t == Value::Tensor && v->ten.weak && !v->ten.anykind) k = kind_of_dt(v->ten.dt);
			else continue;
			if (typed >= 0) {
				int tk = kind_of_dt(typed);
				bool ok = k == 0 ? tk == 0 : k == 1 ? tk != 0 : tk == 2;
				if (!ok) fail("build", at, (v->t == Value::Tensor ? std::string(kind_word(k)) + " value" : describe(*v)) + " does not mix with " + describe(*tv) + ": kinds don't mix (" +
					(k == 0 ? "a Bool meets only Bools" : k == 1 ? "an integer meets integer and float tensors" : "a float meets only float tensors") + "; convert: " + dt_short(typed) + "(...))");
				std::string why;
				if (v->t == Value::Num && !weak_fits(*v, typed, why)) fail("build", at, why);
				if (v->t == Value::Tensor && (!v->ten.sym || v->ten.host) && k > 0) {   /* (a list literal's numbers, each) */
					Ten h = v->ten; if (h.sym) h.buf = h.host;
					for (int64_t q = 0; q < h.n(); q++) { Value e = k == 1 ? Value::num_i(geti(h, q)) : Value::num_d(getd(h, q)); if (!weak_fits(e, typed, why)) fail("build", at, why); }
				}
				if (v->t == Value::Tensor && v->ten.sym && v->ten.affine.loop == -2 && v->ten.shape.size() == 1 && v->ten.shape[0] > 0)   /* (a range: its ends) */
					for (int64_t e : { v->ten.affine.b, v->ten.affine.b + v->ten.affine.a * (v->ten.shape[0] - 1) }) if (!weak_fits(Value::num_i(e), typed, why)) fail("build", at, why);
			} else {
				if (wkind >= 0 && (wkind == 0) != (k == 0)) fail("build", at, std::string(kind_word(wkind)) + " and " + kind_word(k) + " do not mix: kinds don't mix (true + 1 is an error; convert: i64(b))");
				if (v->t == Value::Num && v->big) fail("build", at, "an integer above i64 meets only u64 tensors");
				wkind = wkind < 0 ? k : std::max(wkind, k);
			}
		}
	}

	/* x.tiles(t) where every tiled axis is a multiple of its tile: one tensor [tiles (row-major), tile..., the remaining axes] */
	Value tiles_exact(Node *at, const Value &x, const std::vector<int64_t> &ts)
	{
		const size_t k = ts.size();
		const Ten &t = x.ten;
		std::vector<int64_t> nt;
		for (size_t i = 0; i < k; i++) nt.push_back(t.shape[i] / ts[i]);
		(void)at;
		/* (compiler round 3) of a graph's value of known sizes: a view (a reshape; two tile axes: with a permutation between), no offsets. The
		 * gather below read an Int64 offset per element (8 bytes for each 4 of data) and gave a kernel one more operand per tiled tensor */
		if (t.sym) {
			bool known = true;
			for (int64_t d : t.shape) if (d < 0) known = false;
			for (int64_t d : t.batch) if (d < 0) known = false;
			if (known) {
				const size_t nb = t.batch.size();
				std::vector<int64_t> split = t.batch, perm, joined = t.batch;
				for (size_t i = 0; i < k; i++) { split.push_back(nt[i]); split.push_back(ts[i]); }
				split.insert(split.end(), t.shape.begin() + (long)k, t.shape.end());
				for (size_t i = 0; i < nb; i++) perm.push_back((int64_t)i);
				for (size_t i = 0; i < k; i++) perm.push_back((int64_t)(nb + 2 * i));
				for (size_t i = 0; i < k; i++) perm.push_back((int64_t)(nb + 2 * i + 1));
				for (size_t i = nb + 2 * k; i < split.size(); i++) perm.push_back((int64_t)i);
				joined.push_back(numel(nt));
				joined.insert(joined.end(), ts.begin(), ts.end());
				joined.insert(joined.end(), t.shape.begin() + (long)k, t.shape.end());
				Ref e = reshape(expr_of(t), split);
				if (k > 1) e = B->permute(e, perm);
				return Value::tensor(of_expr(reshape(e, joined), nb));
			}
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
	/* x.tiles(t) with a shorter last tile along some axis (decision 42): the tiles of each shape as a run (TileRuns), each run the
	 * exact tiles of a block of x. As PHP's array_chunk: tiles of t, then one of what is left; never an empty tile, no fill value */
	Value tiles_partial(Node *at, const Value &x, const std::vector<int64_t> &ts)
	{
		const size_t k = ts.size();
		struct Seg { int64_t start, len, tile, count; };
		std::vector<std::vector<Seg>> segs(k);   /* per axis: the full tiles, then the short one */
		std::vector<int64_t> nt(k);
		for (size_t i = 0; i < k; i++) {
			int64_t n = x.ten.shape[i], nf = n / ts[i], r = n % ts[i];
			if (nf) segs[i].push_back({ 0, nf * ts[i], ts[i], nf });
			if (r) segs[i].push_back({ nf * ts[i], r, r, 1 });
			nt[i] = nf + (r ? 1 : 0);
		}
		auto block = [&](const Value &v, size_t axis, const Seg &g) {
			if (g.start == 0 && g.len == v.ten.shape[axis]) return v;
			Args q; q.pos = { v, Value::num_i(g.start), Value::num_i(g.len) }; q.named.push_back({ "axis", Value::num_i((int64_t)axis) });
			return slice(at, q);
		};
		auto R = std::make_shared<TileRuns>();
		std::vector<Value> parts;
		int group = 0;
		int64_t row0 = 0;
		const int64_t width = k > 1 ? nt[1] : 1;
		for (const Seg &g0 : segs[0]) {
			Value rows = block(x, 0, g0);
			int64_t col0 = 0;
			for (const Seg &g1 : k > 1 ? segs[1] : std::vector<Seg>{ Seg{ 0, 0, 0, 1 } }) {
				TileRuns::Run run;
				run.group = group; run.rows = g0.count; run.cols = g1.count;
				for (int64_t r = 0; r < g0.count; r++) for (int64_t c = 0; c < g1.count; c++) run.keys.push_back((row0 + r) * width + col0 + c);
				std::vector<int64_t> tile{ g0.tile };
				if (k > 1) tile.push_back(g1.tile);
				parts.push_back(tiles_exact(at, k > 1 ? block(rows, 1, g1) : rows, tile));
				R->runs.push_back(run);
				R->n += g0.count * g1.count;
				col0 += g1.count;
			}
			row0 += g0.count;
			group++;
		}
		Value v; v.t = Value::Tiles; v.arr = std::make_shared<const std::vector<Value>>(parts); v.runs = R;
		return v;
	}
	Value builtin(Node *at, const std::string &f, Args &a)
	{
		/* the operators' canonical forms */
		static const std::map<std::string, const char *> ops = {
			{ "add", "+" }, { "subtract", "-" }, { "multiply", "*" }, { "divide", "/" }, { "fmod", "%" }, { "pow", "**" }, { "matmul", "@" },
			{ "equal", "==" }, { "notEqual", "!=" }, { "less", "<" }, { "lessEqual", "<=" }, { "greater", ">" }, { "greaterEqual", ">=" },
			{ "bitwiseAnd", "&" }, { "bitwiseOr", "|" }, { "bitwiseXor", "^" }, { "leftShift", "<<" }, { "rightShift", ">>" },
		};
		auto op = ops.find(f);
		if (op != ops.end()) {
			only(at, f, a, 2, 2, {});
			kinds(at, { &a.pos[0], &a.pos[1] });
			for (Value &v : a.pos) if (v.t == Value::Num && v.big) { Ten u = make(SK_UINT64, {}); memcpy(wdata(u), &v.i, 8); v = Value::tensor(u); }   /* (it met u64: its 64 bits) */
			return binop(at, op->second, a.pos[0], a.pos[1]);
		}
		if (f == "logicalAnd" || f == "logicalOr") {
			only(at, f, a, 2, 2, {});
			kinds(at, { &a.pos[0], &a.pos[1] });
			const Value &x = a.pos[0], &y = a.pos[1];
			if (x.t == Value::Boolw && y.t == Value::Boolw) return Value::boolean(f == "logicalAnd" ? x.b && y.b : x.b || y.b);
			return binop(at, f == "logicalAnd" ? "&&" : "||", x, y);
		}
		if (f == "negative") {
			only(at, f, a, 1, 1, {});
			const Value &x = a.pos[0];
			if (x.t == Value::Num) return x.isint ? Value::num_i((int64_t)(0 - (uint64_t)x.i)) : Value::num_d(-x.d);
			return prim1(at, "neg", x);
		}
		if (f == "logicalNot") { only(at, f, a, 1, 1, {}); return not_(at, a.pos[0]); }
		if (f == "bitwiseNot") { only(at, f, a, 1, 1, {}); return bitnot(at, a.pos[0]); }
		if (f == "where") {
			only(at, f, a, 3, 3, {});
			const Value &c = a.pos[0];
			if (c.t == Value::Boolw) return c.b ? a.pos[1] : a.pos[2];
			if (c.t != Value::Tensor || c.ten.dt != SK_BOOL) fail("build", at, "where(c, a, b): the condition must be a Bool or a Bool tensor, got " + describe(c));
			kinds(at, { &a.pos[1], &a.pos[2] });
			return prim(at, { c, a.pos[1], a.pos[2] }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
		}
		if (f == "intdiv") { only(at, f, a, 2, 2, {}); return intdiv(at, a.pos[0], a.pos[1]); }
		if (f == "argmax" || f == "argmin") {   /* (1-axis tensors only, round 76: per row is foreach (x as row) => row.argmax()) */
			if (named(a, "axis")) fail("build", at, f + "() takes a 1-axis tensor and no axis: per row, foreach (x as row) => row." + f + "()");
			only(at, f, a, 1, 1, {});
			return argmax(at, a, f == "argmin");
		}
		if (f == "take") { only(at, f, a, 2, 2, { "axis" }); return take(at, a.pos[0], a.pos[1], a); }
		if (f == "put" && a.pos.size() == 3) { only(at, f, a, 3, 3, {}); return put(at, a.pos[0], a.pos[1], a.pos[2], ""); }
		if (f == "scatter") {
			only(at, f, a, 4, 4, {});
			if (a.pos[3].t != Value::Str) fail("build", at, "scatter(x, i, v, op): op is a string such as \"+\"");
			return put(at, a.pos[0], a.pos[1], a.pos[2], a.pos[3].str == "=" ? "" : a.pos[3].str);   /* ("=": set, a position twice is a run error) */
		}
		if (f == "slice") { only(at, f, a, 3, 3, { "axis" }); return slice(at, a); }
		if (f == "length") { only(at, f, a, 1, 1, {}); return length(at, a.pos[0]); }
		if (f == "has") {   /* has(r, "k"): whether the record has the field (a null one too); the checker decides it when it sees the record */
			only(at, f, a, 2, 2, {});
			if (a.pos[0].t != Value::Rec) need("build", at, argn(at, 0), "has()", "a record", a.pos[0]);
			std::string key;
			int k = key_of(a.pos[1], key);
			if (k == 0) need("build", at, argn(at, 1), "has()", "a field name, a string", a.pos[1]);
			if (k == 2) unknown_key(at, argn(at, 1), "has()", a.pos[1]);
			for (auto &kv : *a.pos[0].rec) if (kv.first == key) return Value::boolean(true);
			return Value::boolean(false);
		}
		if (f == "topk") {   /* topk(x, k, largest: true): the k largest (smallest) of a 1-axis tensor, best first, and their positions: { values, indices } */
			only(at, f, a, 2, 2, { "largest" });
			const Value &x = a.pos[0];
			if (x.t != Value::Tensor || x.ten.shape.size() != 1 || x.ten.mask) fail("build", at, "topk(x, k) takes a 1-axis tensor, got " + describe(x) + " (per row: foreach (x as row) => row.topk(k))");
			int64_t k = int_arg(at, a.pos[1], "topk(x, k): k");
			if (k < 0 || k > x.ten.shape[0]) fail("build", at, "topk(x, k): k is " + std::to_string(k) + ", x has " + std::to_string(x.ten.shape[0]) + " elements");
			const Value *lg = named(a, "largest");
			if (lg && lg->t != Value::Boolw) fail("build", at, "topk(largest: ...) is a Bool known when building");
			bool largest = lg ? lg->b : true;
			auto part = [&](size_t which) { return prim(at, { x }, [&](std::vector<Opd> &o) { return B->apply_n("topk", { o[0] }, { Builder::a_int("k", k), Builder::a_int("axis", lb), Builder::a_bool("largest", largest) }, 2)[which]; }, false); };
			Value v = part(0), ix = part(1);
			if (v.t == Value::Tensor) v.ten.known = false;
			return Value::record({ { "values", v }, { "indices", ix } });
		}
		if (f == "transpose") { only(at, f, a, 1, 1, {}); return transpose(at, a.pos[0]); }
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
			bool sym = false;
			for (const Value &v : a.pos) if (v.t == Value::Tensor && v.ten.sym) sym = true;
			if (sym) {   /* (no backend has a one-rounding fma: a host step on the operands in their common dtype and shape) */
				return prim(at, { a.pos[0], a.pos[1], a.pos[2] }, [&](std::vector<Opd> &o) {
					Ref s = B->add(B->add(o[0], o[1]), o[2]);
					sk_expr_info si; sk_expr_get_info(s.p, &si);
					int dt = (int)si.dtype;
					if (!is_float(dt)) fail("build", at, std::string("fma() needs floats, got ") + dt_short(dt));
					std::vector<int64_t> dims;
					for (int k = 0; k < si.ndim; k++) dims.push_back(si.dims[k].value);
					std::vector<Ref> xs;
					for (Opd &op : o) {
						if (op.e.p) { Ref c = B->cast(op, (sk_dtype)dt); xs.push_back(bcast(c, dims)); }
						else { bld::Items it; for (int64_t d : dims) it.push_back(bld::Item(d)); xs.push_back(B->full(it, op, (sk_dtype)dt)); }
					}
					return host_step(xs, dt, -1, {}, [dt](const std::vector<Ten> &in) {
						Ten r = make(dt, in[0].shape);
						for (int64_t k = 0; k < r.n(); k++) {
							if (dt == SK_FLOAT32) setd(r, k, std::fmaf((float)getd(in[0], k), (float)getd(in[1], k), (float)getd(in[2], k)));
							else setd(r, k, std::fma(getd(in[0], k), getd(in[1], k), getd(in[2], k)));
						}
						return r;
					});
				});
			}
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
		if (f == "maximum" || f == "minimum") { only(at, f, a, 2, 2, {}); kinds(at, { &a.pos[0], &a.pos[1] }); return binop(at, f == "maximum" ? "max" : "min", a.pos[0], a.pos[1]); }
		if (f == "sum" || f == "max" || f == "min" || f == "mean" || f == "put" || f == "prod") {
			if (a.pos.empty()) fail("build", at, f + "() needs an argument");
			return reduce(at, f, a);
		}
		if (f == "zeros") {
			only(at, f, a, 1, 2, { "dtype" });
			const Value *d = a.pos.size() == 2 ? &a.pos[1] : named(a, "dtype");
			if (a.pos.size() == 2 && named(a, "dtype")) fail("build", at, "zeros(): the dtype twice");
			if (!d) fail("build", at, "zeros() needs its dtype: zeros(shape, f32) (there is no default; zerosLike(t) takes t's)");
			if (d->t != Value::DType) fail("build", at, "zeros(dtype: ...) needs a dtype such as f32");
			int dt = d->dt;
			std::vector<int64_t> zs = shape_arg(at, a.pos[0], "zeros()");
			if (lowering && numel(zs) > 4096) {   /* (round 95) a large one as full(): no host buffer of it (a pending [b, t, hidden] at build-time probe sizes) */
				bld::Items it; for (int64_t q : zs) it.push_back(bld::Item(q));
				Ten z = of_expr(B->full(it, dt == SK_BOOL ? Opd(false) : is_float(dt) ? Opd(0.0) : Opd((int64_t)0), dt), 0);
				return Value::tensor(z);
			}
			Ten z = make(dt, zs);
			return Value::tensor(lowering ? to_sym(z) : z);
		}
		if (f == "equals") {   /* one Bool: the same shape and the same values (element-wise ==, so a NaN is never equal) */
			only(at, f, a, 2, 2, {});
			auto shape_of = [&](const Value &v) -> std::vector<int64_t> { if (v.t == Value::Tensor) return v.ten.shape; if (v.weak()) return {}; fail("build", at, "equals() compares tensors and numbers, got " + describe(v)); };
			if (shape_of(a.pos[0]) != shape_of(a.pos[1])) return Value::boolean(false);
			Value eq = prim2(at, "equal", a.pos[0], a.pos[1]);
			Value all;
			std_value("all", all);
			Args aa; aa.pos = { eq };
			return call_value(at, all, aa);
		}
		if (f == "assert") {   /* assert(cond, msg): false known when building, a build error; from the data, a run error */
			only(at, f, a, 2, 2, {});
			if (a.pos[1].t != Value::Str) fail("build", at, "assert(cond, msg): msg is a string");
			const Value &c = a.pos[0];
			const std::string &msg = a.pos[1].str;
			if (c.t == Value::Boolw) { if (!c.b) fail("build", at, msg); return Value(); }
			if (c.t == Value::Tensor && c.ten.known && c.ten.shape.empty() && (!c.ten.sym || c.ten.host)) { Ten h = c.ten; if (h.sym) h.buf = h.host; if (!geti(h, 0)) fail("build", at, msg); return Value(); }   /* (known when building) */
			if (c.t != Value::Tensor || c.ten.dt != SK_BOOL || !c.ten.shape.empty()) fail("build", at, "assert(cond, msg): cond is one Bool, got " + describe(c) + " (all() or any() of a Bool tensor)");
			if (c.ten.sym || !c.ten.batch.empty()) { add_check(at, not_(at, c).ten, Ten(), [msg](int64_t) { return msg; }); return Value(); }
			if (!condition(at, c)) fail("run", at, msg);
			return Value();
		}
		if (f == "#count") return Value::num_i(source(at, a.pos[0]).n);   /* (a foreach's length: the checker's one loop form) */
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
			Ten r = t; r.dt = dt; r.affine = Ten::Affine();
			if (t.sym) {   /* (libskein's bitcast primitive, round 78; a Bool's bytes: a host step) */
				if (t.dt == SK_BOOL || dt == SK_BOOL) r.sym = host_step({ t.sym }, dt, -1, {}, [dt](const std::vector<Ten> &in) { Ten o = in[0]; o.dt = dt; return o; });
				else r.sym = B->apply("bitcast", { Opd(t.sym) }, { bld::Builder::a_dtype("dtype", dt) });
				r.host = nullptr; r.known = false; r.mask = t.mask;
			}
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
			std::vector<int64_t> ts;
			bool partial = false;
			for (size_t i = 0; i < k; i++) {
				int64_t s = int_arg(at, a.pos[i + 1], "a tile size");
				if (s <= 0) fail("build", at, "a tile size must be positive, got " + std::to_string(s));
				if (x.ten.shape[i] < 0) fail("build", at, "tiles(): dimension " + std::to_string(i) + " of " + describe(x) + " is not known when building");
				if (x.ten.shape[i] % s) partial = true;
				ts.push_back(s);
			}
			return partial ? tiles_partial(at, x, ts) : tiles_exact(at, x, ts);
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
			check_axis(at, ax, (size_t)nd, "the result");
			Ten r = x.ten;
			r.affine = Ten::Affine();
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
			s = int_list(at, sv, "reshape(x, shape): the shape");
			int64_t known = 1, free_ = -1;
			for (size_t k = 0; k < s.size(); k++) {
				if (s[k] == -1 && free_ < 0) { free_ = (int64_t)k; continue; }
				if (s[k] < 0) fail("build", at, "reshape(): a size " + std::to_string(s[k]) + " (only one size may be -1)");
				known *= s[k];
			}
			if (free_ >= 0) { if (known == 0 || x.n() % known) fail("build", at, "reshape(): " + describe(a.pos[0]) + " has " + std::to_string(x.n()) + " elements, which " + shape_str(s) + " cannot hold"); s[(size_t)free_] = x.n() / known; known *= s[(size_t)free_]; }
			if (known != x.n()) fail("build", at, "reshape(): " + describe(a.pos[0]) + " has " + std::to_string(x.n()) + " elements, " + shape_str(s) + " holds " + std::to_string(known));
			Ten r = x;
			r.affine = Ten::Affine();
			r.shape = s;
			if (r.sym) r.sym = reshape(r.sym, cat(r.batch, s));
			return Value::tensor(r);
		}
		if (f == "permute") {   /* permute(x, [axes]): axis k of the result is axis axes[k] of x */
			only(at, f, a, 2, 2, {});
			if (a.pos[0].t != Value::Tensor) fail("build", at, "permute() needs a tensor, got " + describe(a.pos[0]));
			size_t nd = a.pos[0].ten.shape.size();
			std::vector<int64_t> p;
			p = int_list(at, a.pos[1], "permute(x, axes): the axes");
			std::vector<bool> seen(nd, false);
			if (p.size() != nd) fail("build", at, "permute(): " + std::to_string(p.size()) + " axes for " + describe(a.pos[0]));
			for (int64_t &ax : p) {
				check_axis(at, ax, nd);
				if (seen[(size_t)ax]) fail("build", at, "permute(): axis " + std::to_string(ax) + " twice");
				seen[(size_t)ax] = true;
			}
			return prim(at, { a.pos[0] }, [&](std::vector<Opd> &op) { std::vector<int64_t> q; for (int i = 0; i < lb; i++) q.push_back(i); for (int64_t x : p) q.push_back(x + lb); return B->permute(op[0].e, q); }, false);
		}
		if (f == "concat") {   /* concat([a, b, ...], axis: 0): the tensors joined along an axis; the other sizes equal */
			only(at, f, a, 1, 1, { "axis" });
			if (a.pos[0].t == Value::Tensor && !a.pos[0].ten.shape.empty() && a.pos[0].ten.shape[0] > 0) {   /* (a literal of same-shaped tensors stacked: its rows) */
				std::vector<Value> rows;
				for (int64_t k = 0; k < a.pos[0].ten.shape[0]; k++) { Args none; rows.push_back(take(at, a.pos[0], Value::num_i(k), none)); }
				a.pos[0] = Value::array(rows);
			}
			if (a.pos[0].t != Value::Arr || a.pos[0].arr->empty()) fail("build", at, "concat() takes a list of tensors, got " + describe(a.pos[0]));
			std::vector<Value> xs_ = *a.pos[0].arr;
			for (Value &v : xs_) if (v.t == Value::Str) v = Value::tensor(str_tensor(v.str));   /* (a string is a UInt8 tensor: strings join; round 80) */
			const std::vector<Value> &xs = xs_;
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
			bool all_known = lowering;   /* (lowering, parts known when building: joined now, the result known: a key; round 80) */
			for (const Value &v : xs) if (!(v.ten.sym ? v.ten.host && v.ten.known && v.ten.batch.empty() : true)) all_known = false;
			if (all_known) {
				std::vector<Value> hs;
				for (const Value &v : xs) { Ten h = v.ten; if (h.sym) { h.sym = Ref(); h.buf = v.ten.host; h.host = nullptr; } hs.push_back(Value::tensor(h)); }
				Args ha; ha.pos.push_back(Value::array(hs)); ha.named = a.named;
				lowering = false;
				Value r;
				try { r = builtin(at, "concat", ha); } catch (...) { lowering = true; throw; }
				lowering = true;
				Ten q = to_sym(r.ten); q.known = true; q.host = r.ten.buf;
				return Value::tensor(q);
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
			if (mask.ten.sym) {   /* (round 77: its rows under a mask, as a filter's result is: reductions read the mask, a result is compacted after the run) */
				if (!x.ten.batch.empty() || !mask.ten.batch.empty() || x.ten.mask) not_lowered(at, "compress() by a mask from the data inside a loop or of a filtered tensor");
				Ten r = to_sym(x.ten);
				r.mask = to_sym(mask.ten).sym;
				r.affine = Ten::Affine(); r.known = false; r.host = nullptr;
				return Value::tensor(r);
			}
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

	/* ---- a to b step c: the integers a, a + c, ... not past b (b when on the grid); built, never listed when lowering (arange) ---- */
	Value to_range(Node *n, Env &env)
	{
		bool known = true;
		auto get = [&](Node *e, const char *what) -> int64_t {
			Value v = eval(e, env);
			if (v.t == Value::Num && v.isint) return v.i;
			if (!(v.t == Value::Tensor && v.ten.known)) known = false;
			if (v.t == Value::Num || (v.t == Value::Tensor && is_float(v.ten.dt))) fail("build", e, std::string("a to b [step c] counts in integers: ") + what + " is " + describe(v) + " (evenly spaced floats: linspace(a, b, count, dtype))");
			if (v.t == Value::Tensor && v.ten.shape.empty() && is_int(v.ten.dt) && !v.ten.sym) return geti(v.ten, 0);
			if (v.t == Value::Tensor && v.ten.shape.empty() && is_int(v.ten.dt)) not_lowered(e, std::string("a to b [step c] whose ") + what + " depends on the data (its length must be known when the program is built)");
			fail("build", e, std::string("a to b [step c]: ") + what + " must be an integer, got " + describe(v));
		};
		int64_t a = get(n->x, "the start"), b = get(n->y, "the end"), c = n->z ? get(n->z, "the step") : 1;
		if (c == 0) fail("build", n->z, "step 0: a to b step c needs a step that is not 0");
		int64_t cnt = c > 0 ? (b < a ? 0 : (int64_t)(((uint64_t)b - (uint64_t)a) / (uint64_t)c) + 1) : (a < b ? 0 : (int64_t)(((uint64_t)a - (uint64_t)b) / (uint64_t)(-c)) + 1);
		Ten r;
		r.dt = SK_INT64; r.shape = { cnt };
		if (lowering) r.sym = cnt ? B->arange(Opd(a), Opd(a + c * cnt), Opd(c), SK_INT64) : expr_of(make(SK_INT64, { 0 }));
		else {
			if (cnt > ((int64_t)1 << 32)) fail("run", n, std::to_string(cnt) + " integers are too many for the interpreter to list (lowered, a to b is never listed)");
			r = make(SK_INT64, { cnt });
			for (int64_t i = 0; i < cnt; i++) ((int64_t *)wdata(r))[i] = a + c * i;
		}
		r.affine.loop = -2; r.affine.a = c; r.affine.b = a;   /* (in a loop over it, the element is c * i + a; as an index, a slice) */
		r.weak = !n->flag;   /* a weak int, as the literal [0, 1, 2] (a foreach's own positions, n->flag: i64) */
		r.known = known;
		return Value::tensor(r);
	}

	/* x[k] op= v in a parallel foreach on a variable from outside it (the checker's std.scatter("x", k, v, "op"), its callee's decl the loop; its callee's decl the
	 * outermost parallel loop of the reduction): a reduction into position k, duplicates combined. Run element by element, x is updated in
	 * place (the ops are commutative); built, each contribution is kept with its condition (over the loop axes from that loop's in) and
	 * all are scattered into x once that loop is built (scatter_pending), those under a false condition into a spare slot */
	struct Contrib { Node *at; std::string op; Ref k, m, v; };
	std::map<const Node *, std::map<std::string, std::set<int64_t>>> set_seen;   /* x[k] = v in a parallel foreach, run element by element: the positions written */
	static int64_t len_of(const Value &x) { return x.t == Value::Tensor && !x.ten.shape.empty() ? x.ten.shape[0] : 0; }
	static std::string twice_msg(const std::string &name)
	{
		return name + "[k] = v in a parallel foreach writes one position twice: positions written in a parallel loop must be distinct (to combine them: " + name + "[k] += v, or " + name + "[k] = maximum(" + name + "[k], v))";
	}   /* k, m [O, P] (O: the loops outside, P: the contributions), v [O, P, R] */
	std::map<const Node *, std::map<std::string, std::vector<Contrib>>> pending;
	Value loop_scatter(Node *n, Env &env)
	{
		const std::string &name = n->v[0]->s, &op = n->v[3]->s;
		Value *x = env.find(name);
		if (!x) fail("build", n, "'" + name + "' is not defined");
		if (x->t != Value::Tensor || x->ten.shape.empty()) fail("build", n, "brackets need a tensor of at least one dimension, got " + describe(*x));
		Value k = eval(n->v[1], env), v = eval(n->v[2], env);
		auto ax = loop_axis.find(n->x->decl);
		if (!lowering || ax == loop_axis.end()) {
			(void)index_of(n->v[1], k, len_of(*x));   /* (out of bounds: reported at the position, as the lowered check does) */
			if (op == "=") {   /* (a position written by two iterations: a run error, as the lowered check reports) */
				if (x->ten.sym) fail("build", n, "internal: x[k] = v of a built tensor element by element");
				Ten off = take_offsets(x->ten, 0, index_of(n->v[1], k, len_of(*x)));
				std::set<int64_t> &seen = set_seen[n->x->decl][name];
				for (int64_t q = 0; q < off.n(); q++) if (!seen.insert(((const int64_t *)off.data())[q]).second) fail("run", n, twice_msg(name));
				*x = put(n, *x, k, v, "");
				return Value();
			}
			*x = put(n, *x, k, v, op);
			return Value();
		}
		size_t D = ax->second, L = loops.size();
		const Ten &root = x->ten;
		int64_t len = root.shape[0];
		std::vector<int64_t> rest(root.shape.begin() + 1, root.shape.end());
		int64_t R = numel(rest);
		if (k.t == Value::Num && k.isint) k = Value::tensor(materialise(k));
		if (k.t != Value::Tensor || !is_int(k.ten.dt) || k.ten.mask) fail("build", n->v[1], "a position must be an integer or a tensor of integers, got " + describe(k));
		Ten kt = to_sym(k.ten);
		if (kt.dt != SK_INT64) kt = of_expr(B->cast(Opd(kt.sym), SK_INT64), kt.batch.size());
		std::vector<int64_t> ks = kt.shape;
		Ten vt = to_sym(conform(n, v, root.dt, cat(ks, rest), "the value combined into '" + name + "'"));
		Ten mt = path.empty() ? to_sym(materialise(Value::boolean(true))) : to_sym(path.back());
		std::vector<int64_t> outer(loops.begin(), loops.begin() + (long)D), all(loops.begin(), loops.end());
		int64_t O = numel(outer), P = numel(all) / std::max<int64_t>(O, 1) * numel(ks);
		Ref kf = reshape(bcast(lifted(kt, L, ks.size()), cat(all, ks)), { O, P });
		Ref mf = reshape(bcast(lifted(mt, L, ks.size()), cat(all, ks)), { O, P });
		Ref vf = reshape(bcast(lifted(vt, L, ks.size() + rest.size()), cat(all, cat(ks, rest))), { O, P, R });
		Value kv = Value::tensor(of_expr(kf, 0));
		Value bad = binop(n, "&&", Value::tensor(of_expr(mf, 0)), binop(n, "||", prim2(n, "less", kv, Value::num_i(0)), not_(n, prim2(n, "less", kv, Value::num_i(len)))));
		add_check(n->v[1], bad.ten, kv.ten, [len](int64_t key) { return "position " + std::to_string(key) + " is out of bounds for length " + std::to_string(len); });
		Ref ok = B->bin("bitwise_and", Opd(mf), Opd(B->equal(Opd(bad.ten.sym), Opd(false))));
		pending[n->x->decl][name].push_back({ n, op, kf, ok, vf });
		return Value();
	}
	/* the loop n built: its pending contributions scattered into their variables (now outside it) */
	void scatter_pending(const Node *n, Env &env)
	{
		set_seen.erase(n);
		auto it = pending.find(n);
		if (it == pending.end()) return;
		std::map<std::string, std::vector<Contrib>> all = std::move(it->second);
		pending.erase(it);
		for (auto &kv : all) {
			Value *x = env.find(kv.first);
			const std::vector<Contrib> &cs = kv.second;
			Ten root = to_sym(x->ten);
			size_t D = loops.size();
			std::vector<int64_t> outer(loops.begin(), loops.end());
			if (root.batch.size() > D) fail("build", cs[0].at, "internal: the reduced variable has the loop's axes");
			int64_t O = numel(outer), len = root.shape[0], R = numel(std::vector<int64_t>(root.shape.begin() + 1, root.shape.end()));
			std::vector<Ref> K, M, V;
			for (const Contrib &c : cs) { K.push_back(c.k); M.push_back(c.m); V.push_back(c.v); }
			Ref k = K.size() == 1 ? K[0] : B->concat(K, 1), m = M.size() == 1 ? M[0] : B->concat(M, 1), v = V.size() == 1 ? V[0] : B->concat(V, 1);
			sk_expr_info ki; sk_expr_get_info(k.p, &ki);
			int64_t P = ki.dims[1].value;
			/* flat slots: loop position o * len * R + key * R + r; masked out or out of bounds: the spare slot O * len * R */
			Ref slot = B->add(Opd(B->mul(Opd(k), Opd(R))), Opd(constant(base_offsets({ O }, 1, len * R))));
			slot = B->where(Opd(m), Opd(slot), Opd(O * len * R));
			Ten rr = make(SK_INT64, { 1, 1, R });
			for (int64_t r = 0; r < R; r++) ((int64_t *)wdata(rr))[r] = r;
			slot = reshape(B->add(Opd(reshape(slot, { O, P, 1 })), Opd(constant(rr))), { O * P * R });
			Ref rf = reshape(bcast(lifted(root, D, root.shape.size()), cat(outer, root.shape)), { O * len * R });
			rf = B->concat({ rf, expr_of(make(root.dt, { R })) }, 0);   /* (the spare row) */
			std::string op = cs[0].op;
			for (const Contrib &c : cs) if (c.op != op) fail("build", c.at, "'" + kv.first + "' is written into by different operations in one parallel foreach (" + (op == "=" ? "=" : op + "=") + " and " + (c.op == "=" ? "=" : c.op + "=") + ")");
			if (op == "=") {   /* distinct positions (the spare slot apart): checked when the program runs */
				Ref cnt = B->apply("scatter_add", { Opd(B->full({ bld::Item(O * len * R + R) }, Opd((int64_t)0), SK_INT64)), Opd(slot), Opd(B->full({ bld::Item(O * P * R) }, Opd((int64_t)1), SK_INT64)) }, { Builder::a_int("axis", 0) });
				std::vector<bld::Range> cr(1);
				cr[0].start = bld::Bound((int64_t)0); cr[0].stop = bld::Bound(O * len * R);
				std::string name = kv.first;
				add_check(cs[0].at, of_expr(B->less(Opd((int64_t)1), Opd(B->slice(cnt, cr))), 0), Ten(), [name](int64_t) { return twice_msg(name); });
				op = "=!";
			}
			Ten nr = scatter_into(cs[0].at, of_expr(rf, 0), of_expr(slot, 0), of_expr(reshape(v, { O * P * R }), 0), op);
			std::vector<bld::Range> rs(1);
			rs[0].start = bld::Bound((int64_t)0); rs[0].stop = bld::Bound(O * len * R);
			*x = Value::tensor(of_expr(reshape(B->slice(expr_of(nr), rs), cat(outer, root.shape)), D));
		}
	}

	/* ---- reading part of a foreach's result computes only that part (pushdown) ----
	 * A let of a pure foreach (no state, no &, one yield per element, or a filter), of a pure block ending in one (a scan whose state
	 * is the block's own), or of an element-wise function of such values holds it unbuilt (Value::Later). first, last, from, slice, x[i],
	 * x[a to b], x[ids], firstElement and lastElement of it build the loop over only the elements they read (row k of such a result is
	 * element k's), through chains of such loops and element-wise calls; a scan only its first k steps, a filter (interpreted) only up to
	 * its k-th match. Anything else builds the whole value, once */
	static const std::set<std::string> &reading_forms()
	{
		static const std::set<std::string> r = { "first", "last", "from", "slice", "take", "firstElement", "lastElement" };
		return r;
	}
	static const std::set<std::string> &elementwise_fns()
	{
		static const std::set<std::string> r = { "add", "subtract", "multiply", "divide", "pow", "fmod", "intdiv", "maximum", "minimum", "exp", "log",
			"sqrt", "sin", "cos", "tanh", "erf", "sigmoid", "abs", "negative", "logicalNot", "bitwiseNot", "equal", "notEqual", "less", "lessEqual",
			"greater", "greaterEqual", "logicalAnd", "logicalOr", "bitwiseAnd", "bitwiseOr", "bitwiseXor", "floor", "ceil", "round", "trunc", "where",
			"isNan", "isInf", "silu" };
		return r;
	}
	bool lazy_loop(const Node *n) { return n->k == K::Foreach && ((n->pure && !n->flag) || n->state_dead) && (n->one_yield || n->filter); }
	bool lazy_block(const Node *n) { return n->k == K::Block && n->pure && n->x->one_yield; }
	/* the element-wise function a call names (its callee a std name or an unshadowed one), or "" */
	std::string elementwise_callee(Node *n, Env &env)
	{
		if (n->k != K::Call) return "";
		Node *c = n->x;
		std::string nm;
		if (c->k == K::Std) nm = c->s;
		else if (c->k == K::Name && !env.find(c->s) && !(m.std && m.std->funcs.count(c->s))) nm = c->s;
		if (is_dtype_name(nm)) return nm;
		return elementwise_fns().count(nm) ? nm : "";
	}
	bool could_be_lazy(Node *n, Env &env)
	{
		if (n->k == K::Name) { Value *v = env.find(n->s); return v && v->t == Value::Later; }
		if (lazy_loop(n) || lazy_block(n)) return true;
		if (!elementwise_callee(n, env).empty()) for (Node *a : n->v) if (a->k != K::NamedArg && could_be_lazy(a, env)) return true;
		return false;
	}
	Value later(int kind, Node *n, Env &env)
	{
		auto L = std::make_shared<Lazy>();
		L->kind = kind; L->n = n; L->env = env; L->loops = loops; L->path = path; L->lb = lb;
		Value v; v.t = Value::Later; v.lazy = L;
		return v;
	}
	Value eval_lazy(Node *n, Env &env)
	{
		if (!opt.pushdown) return eval(n, env);
		if (n->k == K::Name) { Value *v = env.find(n->s); if (v && v->t == Value::Later) return *v; return eval(n, env); }
		if (lazy_loop(n)) return later(0, n, env);
		if (lazy_block(n)) return later(1, n, env);
		std::string fn = elementwise_callee(n, env);
		if (fn.empty() || !could_be_lazy(n, env)) return eval(n, env);
		std::vector<Value> av;
		bool ok = true;
		for (Node *a : n->v) {
			if (a->k == K::NamedArg) { ok = false; break; }
			av.push_back(eval_lazy(a, env));
			const Value &v = av.back();
			if (v.t != Value::Later && !v.weak() && !(v.t == Value::Tensor && v.ten.shape.empty() && v.ten.batch.empty())) ok = false;   /* (only scalars beside) */
		}
		Value f;
		if (is_dtype_name(fn)) { f.t = Value::DType; f.dt = dt_of_name(fn); } else f = builtin_value(fn);
		if (!ok || n->v.empty()) {
			for (Value &v : av) if (v.t == Value::Later) v = force(v);
			return apply_fn(n, f, av);
		}
		Value v = later(2, n, env);
		v.lazy->f = f; v.lazy->args = av;
		return v;
	}
	Value apply_fn(Node *n, const Value &f, std::vector<Value> av)
	{
		Args a; a.pos = std::move(av);
		if (f.t == Value::DType) { only(n, dt_short(f.dt), a, 1, 1, {}); return convert(n, a.pos[0], f.dt); }
		return call_value(n, f, a);
	}
	/* run f in the loop context the value was written in */
	template <class F> Value in_context(Lazy &L, F f)
	{
		std::swap(loops, L.loops); std::swap(path, L.path); std::swap(lb, L.lb);
		auto back = [&]() { std::swap(loops, L.loops); std::swap(path, L.path); std::swap(lb, L.lb); };
		try { Value r = f(); back(); return r; } catch (...) { back(); throw; }
	}
	Value force(const Value &v)
	{
		if (v.t != Value::Later) return v;
		Lazy &L = *v.lazy;
		if (L.full) return *L.full;
		Value r = in_context(L, [&]() {
			if (L.kind == 2) {
				std::vector<Value> av;
				for (const Value &a : L.args) av.push_back(force(a));
				return apply_fn(L.n, L.f, av);
			}
			Env e = L.env;
			return eval(L.n, e);
		});
		L.full = std::make_shared<Value>(r);
		return r;
	}
	/* the rows a reading form takes: a range (start, count, step > 0) or the positions in idx (1-d) */
	struct Sel { bool range = true; int64_t start = 0, count = 0, step = 1; Value idx; };
	int64_t later_length(Node *at, const Value &v)
	{
		Lazy &L = *v.lazy;
		if (L.full) return length_of(at, *L.full);
		if (L.kind == 2) { for (const Value &a : L.args) if (a.t == Value::Later) return later_length(at, a); }
		Node *loop = L.kind == 0 ? L.n : L.n->x;
		if (loop->filter) return -1;   /* (its length depends on the data) */
		return in_context(L, [&]() {
			Env e = L.env;
			if (L.kind == 1) { e.scopes.emplace_back(); for (Node *st : L.n->v) exec(st, e); }
			Value src = eval_lazy(loop->w->x, e);
			return Value::num_i(src.t == Value::Later ? later_length(at, src) : source(loop->w->x, src).n);
		}).i;
	}
	bool sel_ok(const Value &v, const Sel &s)
	{
		Lazy &L = *v.lazy;
		if (L.full) return true;
		bool prefix = s.range && s.start == 0 && s.step == 1;
		if (L.kind == 2) { for (const Value &a : L.args) if (a.t == Value::Later && !sel_ok(a, s)) return false; return true; }
		Node *loop = L.kind == 0 ? L.n : L.n->x;
		if (loop->filter) return prefix && !lowering;
		if ((loop->flag || !loop->state.empty()) && !prefix) return false;   /* (a scan: its first steps) */
		if (loop->s2.empty() || loop->s2[0] != '#') return prefix;           /* (the element's position read: the same only for a prefix) */
		return true;
	}
	/* the selected rows of a built collection */
	Value select_rows(Node *at, const Value &v, const Sel &s)
	{
		if (v.t == Value::Zip) {
			std::vector<Value> parts;
			for (const Value &c : *v.arr) parts.push_back(select_rows(at, c, s));
			Value z; z.t = Value::Zip; z.arr = std::make_shared<const std::vector<Value>>(parts);
			return z;
		}
		if (v.t == Value::Arr) {
			std::vector<Value> e;
			if (s.range) for (int64_t k = 0; k < s.count; k++) e.push_back((*v.arr)[(size_t)(s.start + s.step * k)]);
			else { Ten ix = materialise(s.idx); for (int64_t k = 0; k < ix.n(); k++) e.push_back((*v.arr)[(size_t)geti(ix, k)]); }
			return Value::array(e);
		}
		Args none;
		return take(at, v, s.range ? range_value(s.start, s.count, s.step) : s.idx, none);
	}
	Value range_value(int64_t a, int64_t cnt, int64_t c)
	{
		Ten r;
		r.dt = SK_INT64; r.shape = { cnt };
		if (lowering) r.sym = cnt ? B->arange(Opd(a), Opd(a + c * cnt), Opd(c), SK_INT64) : expr_of(make(SK_INT64, { 0 }));
		else { r = make(SK_INT64, { cnt }); for (int64_t i = 0; i < cnt; i++) ((int64_t *)wdata(r))[i] = a + c * i; }
		r.affine.loop = -2; r.affine.a = c; r.affine.b = a;
		return Value::tensor(r);
	}
	std::vector<std::string> pushed;   /* explain: the parts read */
	Value restrict(Node *at, const Value &v, const Sel &s)
	{
		Lazy &L = *v.lazy;
		if (L.full) return select_rows(at, *L.full, s);
		return in_context(L, [&]() {
			if (L.kind == 2) {
				std::vector<Value> av;
				for (const Value &a : L.args) av.push_back(a.t == Value::Later ? restrict(at, a, s) : a);
				return apply_fn(L.n, L.f, av);
			}
			Env e = L.env;
			Node *loop = L.n;
			if (L.kind == 1) { e.scopes.emplace_back(); for (Node *st : L.n->v) exec(st, e); loop = L.n->x; }
			if (loop->filter) return first_matches(loop, e, s.count);
			Value src = eval_lazy(loop->w->x, e);
			if (src.t != Value::Later && tile_runs(loop->w->x, src)) return select_rows(at, foreach(loop, e, &src), s);   /* (tiles with a shorter last tile: no part of them is a tensor) */
			Value part = src.t == Value::Later ? restrict(at, src, s) : select_rows(at, src, s);
			return foreach(loop, e, &part);
		});
	}
	/* a filter's first k matches (interpreted): its elements in order until k of them yielded */
	Value first_matches(Node *n, Env &env, int64_t k)
	{
		Value srcv = eval(n->w->x, env);
		env.scopes.emplace_back();
		env.scopes.back()[n->w->s] = srcv;
		Source src = source(n->w->x, srcv);
		std::vector<Value> ys;
		std::vector<Node *> ats;
		try {
			for (int64_t i = 0; i < src.n && (int64_t)ys.size() < k; i++) {
				LoopOut o = run_elements(n, env, src, i, i + 1, nullptr, nullptr);
				for (size_t j = 0; j < o.yields.size() && (int64_t)ys.size() < k; j++) { ys.push_back(o.yields[j]); ats.push_back(o.yield_ats[j]); }
			}
		} catch (...) { env.scopes.pop_back(); throw; }
		env.scopes.pop_back();
		return stack_yields(n, ys, srcv, &ats);
	}
	/* a reading form f(x, ...) of a Later x: the part built (true), or false (then the whole is built and read as usual) */
	bool read_part(Node *at, const std::string &f, Args &a, Value &out)
	{
		if (!a.named.empty()) return false;
		const Value &x = a.pos[0];
		int64_t N = later_length(at, x);
		auto num = [&](size_t k, int64_t &r) { if (a.pos.size() <= k) return false; const Value &v = a.pos[k]; if (v.t == Value::Num && v.isint) { r = v.i; return true; } if (v.t == Value::Tensor && v.ten.shape.empty() && is_int(v.ten.dt) && !v.ten.sym && v.ten.batch.empty()) { r = geti(v.ten, 0); return true; } return false; };
		Sel s;
		bool element = false;
		int64_t k = 0, c = 0;
		if (f == "first" && a.pos.size() == 2 && num(1, k) && k >= 0) { if (N >= 0) k = std::min(k, N); s.start = 0; s.count = k; }
		else if (N < 0) return false;
		else if (f == "first") return false;
		else if (f == "last" && a.pos.size() == 2 && num(1, k) && k >= 0) { k = std::min(k, N); s.start = N - k; s.count = k; }
		else if (f == "from" && a.pos.size() == 2 && num(1, k) && k >= 0) { k = std::min(k, N); s.start = k; s.count = N - k; }
		else if (f == "slice" && a.pos.size() == 3 && num(1, k) && num(2, c) && k >= 0 && c >= 0) { k = std::min(k, N); s.start = k; s.count = std::min(c, N - k); }
		else if ((f == "firstElement" || f == "lastElement") && a.pos.size() == 1 && N > 0) { s.start = f == "firstElement" ? 0 : N - 1; s.count = 1; element = true; }
		else if (f == "take" && a.pos.size() == 2) {
			const Value &i = a.pos[1];
			if (num(1, k)) { if (k < 0 || k >= N) return false; s.start = k; s.count = 1; element = true; }
			else if (i.t == Value::Tensor && i.ten.affine.loop == -2 && i.ten.shape.size() == 1 && i.ten.batch.empty() && i.ten.affine.a > 0) {
				int64_t cnt = i.ten.shape[0], lo = i.ten.affine.b, hi = lo + i.ten.affine.a * (cnt - 1);
				if (cnt && (lo < 0 || hi >= N)) return false;
				s.start = lo; s.count = cnt; s.step = i.ten.affine.a;
			} else if (i.t == Value::Tensor && i.ten.shape.size() == 1 && is_int(i.ten.dt) && i.ten.batch.empty() && !i.ten.mask) { s.range = false; s.idx = i; s.count = i.ten.shape[0]; }
			else return false;
		} else return false;
		if (!sel_ok(x, s)) return false;
		Value r = restrict(at, x, s);
		if (element) { Args none; r = take(at, r, Value::num_i(0), none); }
		Node *loop = x.lazy->kind == 0 ? x.lazy->n : x.lazy->kind == 1 ? x.lazy->n->x : x.lazy->n;
		pushed.push_back(f + " at " + std::to_string(at->line) + ":" + std::to_string(at->col) + " built " + (s.range ? std::to_string(s.count) : std::to_string(s.count) + " gathered") +
			" of " + (N >= 0 ? std::to_string(N) : std::string("?")) + " rows of the " + (x.lazy->kind == 2 ? "element-wise value" : "foreach") + " at " + std::to_string(loop->line) + ":" + std::to_string(loop->col));
		out = r;
		return true;
	}

	/* ---- selections: take (x[i]), put (x[i] = v), scatter (x[i] op= v), slice, length, transpose, argmax, intdiv ---- */

	static std::string oob_msg(int64_t p, int64_t len) { return "position " + std::to_string(p) + " is out of bounds for length " + std::to_string(len); }
	/* (known: a position known when building, a number or a literal: checked then, whether its value is used or not; round 76) */
	void check_pos(const Node *n, int64_t p, int64_t len, bool known = false) { if (p < 0 || p >= len) fail(known ? "build" : "run", n, oob_msg(p, len)); }
	/* an index: one integer (a number or a 0-d integer tensor) or an integer tensor; on the host its positions, checked; lowered from the
	 * data, an Int64 expression whose positions are checked when the program runs */
	struct Index { bool one = false; std::vector<int64_t> shape; std::vector<int64_t> pos; Ten sym; };
	Index index_of(const Node *at, const Value &v, int64_t len)
	{
		Index ix;
		if (v.t == Value::Boolw || (v.t == Value::Tensor && v.ten.dt == SK_BOOL))
			fail("build", at, "a Bool inside brackets selects nothing: use y.compress(mask) to select by a mask, or filter with foreach");
		if (v.t == Value::Num) {
			if (!v.isint) fail("build", at, "a position must be an integer, got " + describe(v));
			check_pos(at, v.i, len, true);
			ix.one = true; ix.pos = { v.i };
			return ix;
		}
		if (v.t != Value::Tensor || !is_int(v.ten.dt)) fail("build", at, "an index must be an integer or an integer tensor, got " + describe(v));
		if (v.ten.mask) not_lowered(at, "an index that is a conditional yield (its length depends on the data)");
		if (v.ten.shape.size() > 1)
			fail("build", at, "brackets take one integer or a 1-axis integer tensor, got " + describe(v) + ": for each row of positions, foreach (idx as row) => x[row]");
		bool known = v.ten.known;   /* (a literal, a range of known ends, what is computed from them: known when building) */
		ix.one = v.ten.shape.empty();
		ix.shape = v.ten.shape;
		if (v.ten.sym) {
			Ten idx = v.ten;
			if (idx.dt != SK_INT64) idx = prim(at, { v }, [&](std::vector<Opd> &o) { return B->cast(o[0], SK_INT64); }).ten;
			idx.weak = false;
			idx.affine = v.ten.affine;
			if (idx.affine.loop == -2 && idx.batch.empty() && idx.shape.size() == 1) {   /* a to b step c: its ends are known now */
				int64_t cnt = idx.shape[0], lo = idx.affine.b, hi = idx.affine.b + idx.affine.a * (cnt - 1);
				if (cnt) { check_pos(at, lo, len, known); check_pos(at, hi, len, known); }   /* (the others lie between) */
			} else if (known && v.ten.host) { Ten h = v.ten; h.buf = h.host; for (int64_t k = 0; k < h.n(); k++) check_pos(at, geti(h, k), len, true); }
			else if (idx.affine.loop >= 0 && idx.shape.empty() && !idx.mask && (size_t)idx.affine.loop < idx.batch.size() && idx.batch[(size_t)idx.affine.loop] > 0 && idx.affine.a > 0
				&& idx.affine.b >= 0 && (idx.affine.b + idx.affine.a * (idx.batch[(size_t)idx.affine.loop] - 1)) / idx.affine.div < len) {
				/* (compiler round 3) a function of a loop's position alone, in range for every element: nothing to check when it runs */
			}
			else if (table_index(idx, len)) { }   /* (partial tiles: the same, its values listed) */
			else if (opt.checks) idx = check_positions(at, idx, len);   /* (round 94: checks=false, the host vouches for its positions) */
			ix.sym = idx;
			return ix;
		}
		for (int64_t k = 0; k < v.ten.n(); k++) { int64_t p = geti(v.ten, k); check_pos(at, p, len, known); ix.pos.push_back(p); }
		return ix;
	}
	/* the flat positions in x that x taken at ix along axis ax holds (x.shape[:ax] + the index's shape + x.shape[ax + 1:]; loop axes from the
	 * index in front) */
	Ten take_offsets(const Ten &x, size_t ax, const Index &ix)
	{
		std::vector<int64_t> pre(x.shape.begin(), x.shape.begin() + (long)ax), post(x.shape.begin() + (long)ax + 1, x.shape.end());
		std::vector<int64_t> st = strides_of(x.shape), shape = cat(cat(pre, ix.shape), post);
		int64_t np = numel(pre), nq = numel(post);
		/* the offsets of the other axes: [pre, 1 (per index axis), post] */
		std::vector<int64_t> cs = pre;
		for (size_t k = 0; k < ix.shape.size(); k++) cs.push_back(1);
		cs.insert(cs.end(), post.begin(), post.end());
		Ten c = make(SK_INT64, cs);
		for (int64_t p = 0; p < np; p++) for (int64_t q = 0; q < nq; q++) {
			int64_t o = 0, r = p;
			for (size_t k = pre.size(); k-- > 0;) { o += (r % pre[k]) * st[k]; r /= pre[k]; }
			r = q;
			for (size_t k = post.size(); k-- > 0;) { o += (r % post[k]) * st[ax + 1 + k]; r /= post[k]; }
			((int64_t *)wdata(c))[p * nq + q] = o;
		}
		if (!ix.sym.sym) {
			Ten off = make(SK_INT64, shape);
			int64_t ni = (int64_t)ix.pos.size();
			for (int64_t p = 0; p < np; p++) for (int64_t i = 0; i < ni; i++) for (int64_t q = 0; q < nq; q++)
				((int64_t *)wdata(off))[(p * ni + i) * nq + q] = ((const int64_t *)c.data())[p * nq + q] + ix.pos[(size_t)i] * st[ax];
			return off;
		}
		const Ten &idx = ix.sym;
		size_t nb = idx.batch.size();
		std::vector<int64_t> is = idx.batch;
		for (size_t k = 0; k < pre.size(); k++) is.push_back(1);
		is.insert(is.end(), ix.shape.begin(), ix.shape.end());
		for (size_t k = 0; k < post.size(); k++) is.push_back(1);
		std::vector<int64_t> cb(nb, 1);
		Ref sum = B->add(Opd(B->mul(Opd(reshape(idx.sym, is)), Opd(st[ax]))), Opd(reshape(constant(c), cat(cb, cs))));
		return of_expr(bcast(sum, cat(idx.batch, shape)), nb);
	}
	/* ---- record keys (round 80): a string, or a 1-axis UInt8 tensor known when building (concat, digits); 0: not a key, 1: a key, 2: computed
	 * from run-time data ---- */
	static Ten str_tensor(const std::string &s) { Ten b = make(SK_UINT8, { (int64_t)s.size() }); if (!s.empty()) memcpy(wdata(b), s.data(), s.size()); b.known = true; return b; }   /* (round 84: the empty key's tensor has no data; UBSan) */
	static int key_of(const Value &k, std::string &out)
	{
		if (k.t == Value::Str) { out = k.str; return 1; }
		if (k.t != Value::Tensor || k.ten.dt != SK_UINT8 || k.ten.shape.size() != 1) return 0;
		if (!k.ten.batch.empty()) return 2;   /* (one per element of a batched loop: from its position, not known when building) */
		std::shared_ptr<const std::vector<uint8_t>> b = !k.ten.sym ? k.ten.buf : k.ten.host;
		if (!b || k.ten.mask || !k.ten.known) return 2;   /* (interpreted, data is a tensor with its values too: known says which) */
		out.assign((const char *)b->data(), (size_t)k.ten.shape[0]);
		return 1;
	}
	/* ---- round 81: whether a loop's body uses its position (or anything computed from it) where a value known when building is required:
	 * digits(), has()'s key, a size (zeros, ones, full, reshape, first, last, from, tiles), directly or through the functions it calls (their
	 * parameters given such values) and the lambdas it makes. Such a loop runs element by element, its positions known (a layer loop
	 * building weight names); every other loop is a scan or batched. Static, so nothing is built twice ---- */
	std::map<const Node *, bool> position_memo;
	static bool reads_any(const Node *e, const std::set<std::string> &d)
	{
		if (!e) return false;
		if (e->k == K::Name && d.count(e->s)) return true;
		/* (partial tiles) a shape or a dtype read is no read of the value: an element's shape is the same at every position of a loop
		 * over a tensor, known when building (a body that sizes its state by its tile, length(tile), stays one loop) */
		if (e->k == K::Field && (e->s == "shape" || e->s == "dtype")) return false;
		if (e->k == K::Call && e->x && (e->x->k == K::Std || (e->x->k == K::Name && !e->x->decl)) && e->x->s == "length") return false;
		for (const Node *c : { e->x, e->y, e->z }) if (reads_any(c, d)) return true;
		for (const Node *c : e->v) if (reads_any(c, d)) return true;
		return false;
	}
	static void derive(const Node *e, std::set<std::string> &d)   /* (names bound to values computed from d, to a fixpoint; scopes ignored) */
	{
		for (bool grew = true; grew;) {
			grew = false;
			std::function<void(const Node *)> walk = [&](const Node *n) {
				if (!n) return;
				if ((n->k == K::Let || n->k == K::Assign) && n->y && reads_any(n->y, d)) {
					const Node *t = n->k == K::Let ? n : n->x;
					if (t && !t->s.empty() && d.insert(t->s).second) grew = true;
					for (const Node *b : n->binds) if (d.insert(b->s).second) grew = true;
				}
				if (n->k == K::Let && n->x && n->x != n->y && reads_any(n->x, d) && !n->s.empty() && d.insert(n->s).second) grew = true;
				for (const Node *c : { n->x, n->y, n->z }) walk(c);
				for (const Node *c : n->v) walk(c);
			};
			walk(e);
		}
	}
	bool needs_known(const Node *e, const std::set<std::string> &d, int depth)
	{
		if (!e || depth > 8) return false;
		static const std::set<std::string> sizes = { "zeros", "ones", "full", "reshape", "first", "last", "from", "tiles" };
		if (e->k == K::Call || e->k == K::Method) {
			const Node *cal = e->k == K::Call ? e->x : nullptr;
			std::string nm = e->k == K::Method ? e->s : cal && (cal->k == K::Std || cal->k == K::Name) ? cal->s : "";
			std::vector<const Node *> args(e->v.begin(), e->v.end());
			bool user = cal && cal->k == K::Name && cal->decl;
			/* (compiler round 3) a standard library function called from the standard library is not looked into, as when a script calls it (K::Std):
			 * its sizes come from its tensors' shapes, not from the caller's position (flashAttention's max() and sum() made its loop run tile by tile) */
			if (user && cal->decl->file && cal->decl->file->path == "<std>") user = false;
			if (nm == "__text") for (const Node *a : args) if (reads_any(a, d)) return true;
			if (nm == "has" && args.size() == 2 && reads_any(args[1], d)) return true;
			if (sizes.count(nm)) {   /* (the sizes only: zeros, ones, full take the shape first; reshape(x, s), first(x, n) ...: after x) */
				size_t from = e->k == K::Method || nm == "zeros" || nm == "ones" || nm == "full" ? 0 : 1;
				size_t to = nm == "zeros" || nm == "ones" || nm == "full" ? 1 : args.size();
				for (size_t k = from; k < to && k < args.size(); k++) if (args[k]->k != K::NamedArg && reads_any(args[k], d)) return true;
			}
			if (user) {   /* (a function or a lambda: its parameters given values computed from d) */
				const Node *def = cal->decl;
				if (def->k == K::Let && def->x && def->x->k == K::Lambda) def = def->x;
				if (def->k == K::Func || def->k == K::Lambda) {
					std::set<std::string> pd;   /* (a function sees its parameters; a lambda also the names around it) */
					if (def->k == K::Lambda) pd = d;
					bool any = false;
					for (size_t k = 0; k < def->v.size() && k < args.size(); k++) if (args[k]->k != K::NamedArg && reads_any(args[k], d)) { pd.insert(def->v[k]->s); any = true; }
					for (const Node *a : args) if (a->k == K::NamedArg && reads_any(a->x, d)) { pd.insert(a->s); any = true; }
					if (any || (def->k == K::Lambda && !pd.empty())) {
						derive(def->x, pd);
						if (needs_known(def->x, pd, depth + 1)) return true;
					}
				}
			}
			bool fed = false;   /* (round 82: a lambda given as an argument next to a value computed from d, apply((j) => r[`k${j}`], i): the
				* callee may give it that value, so its parameters count as computed from d) */
			for (const Node *a : args) if (reads_any(a->k == K::NamedArg ? a->x : a, d)) { fed = true; break; }
			if (fed) for (const Node *a : args) {
				const Node *l = a->k == K::NamedArg ? a->x : a;
				if (!l || l->k != K::Lambda) continue;
				std::set<std::string> pd = d;
				for (const Node *p : l->v) { if (!p->s.empty()) pd.insert(p->s); for (const Node *b : p->binds) pd.insert(b->s); }
				derive(l->x, pd);
				if (needs_known(l->x, pd, depth + 1)) return true;
			}
		}
		for (const Node *c : { e->x, e->y, e->z }) if (c && c->k != K::Func && needs_known(c, d, depth)) return true;
		for (const Node *c : e->v) if (needs_known(c, d, depth)) return true;
		return false;
	}
	bool position_needed(const Node *n)
	{
		auto it = position_memo.find(n);
		if (it != position_memo.end()) return it->second;
		std::set<std::string> d;
		if (!n->s2.empty()) d.insert(n->s2);
		if (n->z && n->z->k == K::Let) {   /* (the element: let v = #s[k]; a range's element is its position) */
			if (!n->z->s.empty()) d.insert(n->z->s);
			for (const Node *b : n->z->binds) d.insert(b->s);
		}
		derive(n->y, d);
		bool r = needs_known(n->y, d, 0);
		position_memo[n] = r;
		return r;
	}

	/* a key computed from run-time data: an error, which a loop whose position makes the key catches to run element by element with its
	 * positions known when building (round 80: a layer loop building weight names), then raised as it is if the key is still not known */
	struct NeedsKnown : Error {};
	[[noreturn]] void unknown_key(Node *at, const Node *operand, const std::string &op, const Value &k)
	{
		try { need("build", at, operand, op, "a key known when building", k, "a record's fields are known when building, so a key computed from run-time data reads none"); }
		catch (Error &e) { NeedsKnown nk; nk.d = e.d; throw nk; }
	}
	/* the record r's field named key, read at `at`; missing: a build error naming the closest key (did you mean) */
	/* a record field's value: as stored, or (round 94) one of sk_lang_build given by a resolver, made the first time it is read */
	Value resolved(Node *at, const Value &v, const std::string &key)
	{
		if (!v.field) return v;
		Value::Field &lf = *v.field;
		if (!lf.made) {
			sk_expr *e = lf.make();
			if (!e) fail("build", at, "the field '" + key + "' could not be made" + (sk_last_error()->message ? std::string(": ") + sk_last_error()->message : std::string()));
			lf.made = std::make_shared<Value>(Value::tensor(of_expr(Ref(e), 0)));
		}
		return *lf.made;
	}
	Value keyed(Node *at, const Value &r, const std::string &key)
	{
		for (auto &kv : *r.rec) if (kv.first == key) return resolved(at, kv.second, key);
		fail("build", at, "the record has no field '" + key + "' (" + key_hint(r, key) + ")");
	}
	static std::string key_hint(const Value &r, const std::string &key)
	{
		std::string best, have;
		size_t bd = SIZE_MAX, n = 0;
		for (auto &kv : *r.rec) {
			size_t e = edit_distance(key, kv.first);
			if (e < bd) { bd = e; best = kv.first; }
			if (n++ < 6) have += (have.empty() ? "" : ", ") + kv.first; else if (n == 7) have += ", ...";
		}
		if (!best.empty() && bd < key.size() && bd <= std::max<size_t>(1, key.size() / 3)) return "did you mean '" + best + "'?";
		for (auto &kv : *r.rec) if (kv.first.compare(0, key.size() + 1, key + ".") == 0)   /* (a dotted name read as nested records: round 72's form) */
			return "its keys are whole names such as '" + kv.first + "', and the dots mean nothing: write r[\"" + kv.first + "\"] (round 80)";
		return "its fields: " + (have.empty() ? std::string("none") : have);
	}
	Value take(Node *at, const Value &x, const Value &i, Args &a)
	{
		if (x.t == Value::Rec) {   /* r[key]: a key known when building (round 80: computed ones too) */
			std::string key;
			int k = key_of(i, key);
			if (k == 1) { if (named(a, "axis")) fail("build", at, "a record's field is read without an axis"); return keyed(at, x, key); }
			if (k == 2) unknown_key(at, argn(at, 1), "[]", i);
		}
		if (i.t == Value::Str) need("build", at, argn(at, 1), "[]", "an integer position", i);
		if (lowering && x.t == Value::Tensor && x.ten.sym && x.ten.affine.loop == -2 && x.ten.shape.size() == 1 && x.ten.batch.empty() && a.named.empty()
		    && ((i.t == Value::Num && i.isint) || (i.t == Value::Tensor && !i.ten.sym && i.ten.known && i.ten.shape.empty() && i.ten.batch.empty() && is_int(i.ten.dt)))) {
			int64_t k = i.t == Value::Num ? i.i : geti(i.ten, 0);   /* (an element of a range at a known position: known, round 80) */
			check_pos(at, k, x.ten.shape[0], true);
			Ten h = make(SK_INT64, {}); int64_t v = x.ten.affine.b + x.ten.affine.a * k; memcpy(wdata(h), &v, 8); h.known = true;
			return Value::tensor(h);   /* (a constant, as the element's position is) */
		}
		if (lowering && x.t == Value::Tensor && x.ten.sym && x.ten.host && x.ten.known && x.ten.batch.empty() && !x.ten.mask && a.named.empty()
		    && (i.t == Value::Num || (i.t == Value::Tensor && !i.ten.sym && i.ten.known && i.ten.batch.empty()))) {   /* (a known value at a known position:
			* known, round 80: the elements of a range in a loop run element by element, so that a key or a recursion can use them) */
			Ten h = x.ten; h.sym = Ref(); h.buf = x.ten.host; h.host = nullptr;
			lowering = false;
			Value r;
			try { r = take(at, Value::tensor(h), i, a); } catch (...) { lowering = true; throw; }
			lowering = true;
			if (r.t != Value::Tensor) return r;
			Ten q = to_sym(r.ten); q.weak = r.ten.weak; q.known = true; q.host = r.ten.buf;
			return Value::tensor(q);
		}
		if (x.t == Value::Zip) {   /* (a foreach's element of zip(...): the array of the parts' elements) */
			std::vector<Value> e;
			for (const Value &c : *x.arr) e.push_back(take(at, c, i, a));
			return Value::array(e);
		}
		if (x.t == Value::Arr) {
			if (named(a, "axis")) fail("build", at, "take() of an array takes no axis");
			int64_t k = int_arg(at, i, "a position");
			check_pos(at, k, (int64_t)x.arr->size(), true);   /* (an array is a build-time value: its positions are known when building; round 79) */
			return (*x.arr)[(size_t)k];
		}
		if (x.t == Value::Str) return take(at, Value::tensor(str_tensor(x.str)), i, a);   /* a string is a UInt8 tensor of its UTF-8 bytes (positions are byte offsets, round 76) */
		if (x.t != Value::Tensor) fail("build", at, std::string("cannot index ") + kind_name(x));
		const Ten &t = x.ten;
		if (t.mask) not_lowered(at, "indexing a conditional yield (its length depends on the data)");
		if (t.shape.empty()) fail("build", at, "brackets need a tensor of at least one dimension, got " + describe(x));
		size_t ax = (size_t)axis_arg(at, a, t.shape.size(), 0);
		Index ix = index_of(at, i, t.shape[ax]);
		std::vector<int64_t> pre(t.shape.begin(), t.shape.begin() + (long)ax), post(t.shape.begin() + (long)ax + 1, t.shape.end());
		std::vector<int64_t> shape = cat(cat(pre, ix.shape), post);
		if (!t.sym && !ix.sym.sym) {   /* on the host */
			Ten r = take_axis(t, ax, ix.pos);
			r.shape = shape;
			r.known = t.known && (i.t == Value::Num || (i.t == Value::Tensor && i.ten.known));
			if (t.weak) { if (shape.empty() && !t.anykind && r.known) return weaken(r); r.weak = true; }   /* (a literal's elements: still known numbers) */
			return Value::tensor(r);
		}
		if (t.known && t.host && !ix.sym.sym && (i.t == Value::Num || (i.t == Value::Tensor && i.ten.known))) {   /* (lowering: a literal's elements, known when building) */
			Ten h = t; h.sym = Ref(); h.buf = t.host; h.batch.clear();
			Ten r = take_axis(h, ax, ix.pos);
			r.shape = shape;
			if (shape.empty() && t.weak) return weaken(r);
			r.weak = t.weak;
			Ten q = to_sym(r); q.weak = t.weak; q.known = true; q.host = r.buf;
			return Value::tensor(q);
		}
		if (t.batch.empty()) {
			/* an index affine in one loop's position (a * i + b, from a batched foreach): a strided slice of x, not a gather (round 74) */
			const Ten::Affine &af = ix.sym.affine;
			int64_t N = af.loop >= 0 && (size_t)af.loop < ix.sym.batch.size() ? ix.sym.batch[(size_t)af.loop] : 0;
			const bool tabled = table_index(ix.sym, t.shape[ax]);
			if (tabled) N = (int64_t)af.table->size();
			if (tabled || (ix.sym.sym && af.loop >= 0 && af.div > 1 && ix.shape.empty() && af.a > 0 && N > 0 && af.b >= 0 && (af.b + af.a * (N - 1)) / af.div < t.shape[ax])) {
				/* (compiler round 3) positions counted in groups, (a * i + b) \ div: the rows of x at positions known now, one take.
				 * (partial tiles) and positions listed for every element of the loop */
				const int la = tabled ? af.tloop : af.loop;
				Ten off = make(SK_INT64, { N });
				for (int64_t q = 0; q < N; q++) ((int64_t *)wdata(off))[q] = tabled ? (*af.table)[(size_t)q] : (af.b + af.a * q) / af.div;
				Ref e = B->take(expr_of(to_sym(t)), Opd(constant(off)), (int64_t)ax);   /* [pre, N, post] */
				std::vector<int64_t> perm{ (int64_t)ax };
				for (size_t k = 0; k < t.shape.size(); k++) if (k != ax) perm.push_back((int64_t)k);
				if (ax) e = B->permute(e, perm);
				std::vector<int64_t> bt(ix.sym.batch.size(), 1);
				bt[(size_t)la] = N;
				gathers++;
				return Value::tensor(of_expr(reshape(e, cat(bt, shape)), bt.size()));
			}
			if (ix.sym.sym && af.loop >= 0 && af.div == 1 && ix.shape.empty() && af.a > 0 && N > 0 && af.b >= 0 && af.b + af.a * (N - 1) < t.shape[ax]) {
				bld::Range r; r.start = bld::Bound(af.b); r.stop = bld::Bound(af.b + af.a * (N - 1) + 1); r.step = af.a;
				std::vector<bld::Range> rs(t.shape.size());
				for (size_t k = 0; k < rs.size(); k++) if (k != ax) { rs[k].start = bld::Bound((int64_t)0); rs[k].stop = bld::Bound(t.shape[k]); }
				rs[ax] = r;
				Ref e = B->slice(expr_of(to_sym(t)), rs);   /* [pre, N, post] */
				std::vector<int64_t> perm{ (int64_t)ax };
				for (size_t k = 0; k < t.shape.size(); k++) if (k != ax) perm.push_back((int64_t)k);
				if (ax) e = B->permute(e, perm);
				std::vector<int64_t> bt(ix.sym.batch.size(), 1);
				bt[(size_t)af.loop] = N;
				affine_slices++;
				return Value::tensor(of_expr(reshape(e, cat(bt, shape)), bt.size()));
			}
			if (ix.sym.sym && ix.sym.affine.loop == -2 && ix.sym.batch.empty() && ix.shape.size() == 1 && ix.sym.affine.a > 0) {   /* x[a to b step c]: a slice (a view) */
				int64_t cnt = ix.shape[0], a0 = ix.sym.affine.b, c = ix.sym.affine.a;
				std::vector<bld::Range> rs(t.shape.size());
				for (size_t k = 0; k < rs.size(); k++) { rs[k].start = bld::Bound((int64_t)0); rs[k].stop = bld::Bound(t.shape[k]); }
				rs[ax].start = bld::Bound(a0); rs[ax].stop = bld::Bound(cnt ? a0 + c * (cnt - 1) + 1 : a0); rs[ax].step = c;
				affine_slices++;
				return Value::tensor(of_expr(B->slice(expr_of(to_sym(t)), rs), 0));
			}
			if (ax == 0 && ix.sym.sym && !ix.sym.batch.empty() && !ix.sym.mask) {   /* (round 95) rows of x at positions of a batched loop (an embedding of tokens [b, t]):
				 * one take with the index as it is, [batch..., idx..., post], not a gather of flattened offsets (a batch axis read only as itself) */
				Ref e = B->take(expr_of(to_sym(t)), Opd(ix.sym.sym), 0);
				return Value::tensor(of_expr(e, ix.sym.batch.size()));
			}
			if (ix.sym.batch.empty()) {   /* take() along the axis, not a gather of the flattened x (round 72: offsets past 2^24 in Float32) */
				Ten is = ix.sym.sym ? ix.sym : to_sym(tuple_tensor(ix.pos, { (int64_t)ix.pos.size() }));
				Ref e = B->take(expr_of(to_sym(t)), Opd(reshape(is.sym, { is.n() })), (int64_t)ax);
				return Value::tensor(of_expr(reshape(e, shape), 0));
			}
		}
		gathers++;
		return Value::tensor(gather_any(t, take_offsets(t, ax, ix)));
	}
	int affine_slices = 0, gathers = 0;   /* (explain: the brackets lowered as slices, and as gathers) */
	/* x with v put at the positions i of its first axis (op ""), or combined with what is there (op "+" ...: duplicates combine in order) */
	Value put(Node *at, const Value &x, const Value &i, const Value &v, const std::string &op)
	{
		if (x.t == Value::Rec && op.empty()) {   /* (round 94) r[key] = v: a field the record has, its key known when building (a computed one too, as reading takes) */
			std::string key;
			int k = key_of(i, key);
			if (k == 2) unknown_key(at, argn(at, 1), "[]", i);
			if (k == 1) {
				std::vector<std::pair<std::string, Value>> fs = *x.rec;
				for (auto &kv : fs) if (kv.first == key) { kv.second = v; return Value::record(fs); }
				fs.push_back({ key, v });   /* (round 95) a new field, after the others: a record built field by field (a model's states per layer) */
				return Value::record(fs);
			}
		}
		if (x.t != Value::Tensor) fail("build", at, std::string("cannot assign through brackets into ") + kind_name(x));
		const Ten &root = x.ten;
		if (root.shape.empty()) fail("build", at, "brackets need a tensor of at least one dimension, got " + describe(x));
		int64_t len = root.shape[0];
		std::vector<int64_t> rest(root.shape.begin() + 1, root.shape.end());
		Index ix = index_of(at, i, len);
		/* lowering: rows along the first axis (a cache's rows: cache[pos + range(t)] = rows): update_slice for one position known when building,
		 * set_rows for positions; not a set of the flattened x at element offsets (round 73: set_rows of a [layers, cap, hk, d] cache at
		 * 131072 offsets compares every offset with every element) */
		if (lowering && op.empty() && root.batch.empty() && !root.mask && (v.t != Value::Tensor || (v.ten.batch.empty() && !v.ten.mask))
		    && (!ix.sym.sym || ix.sym.batch.empty()) && ix.shape.size() <= 1) {
			Ten r0 = to_sym(root);
			if (!ix.sym.sym && ix.one) {
				Ten val = to_sym(conform(at, v, root.dt, rest, "the assigned value"));
				std::vector<bld::Item> st(root.shape.size(), bld::Item((int64_t)0));
				st[0] = bld::Item(ix.pos[0]);
				return Value::tensor(of_expr(B->update_slice(expr_of(r0), reshape(expr_of(val), cat({ 1 }, rest)), st), 0));
			}
			if (!ix.one) {
				int64_t m = ix.shape[0];
				Ten idx;
				if (ix.sym.sym && !opt.checks) idx = ix.sym;   /* (round 94: checks=false, distinct positions vouched for by the host) */
				else if (ix.sym.sym) {
					idx = ix.sym;
					Ref cnt = B->apply("scatter_add", { Opd(B->full({ bld::Item(len) }, Opd((int64_t)0), SK_INT64)), Opd(expr_of(idx)), Opd(B->full({ bld::Item(m) }, Opd((int64_t)1), SK_INT64)) }, { Builder::a_int("axis", 0) });
					add_check(at, of_expr(B->less(Opd((int64_t)1), Opd(cnt)), 0), Ten(), [](int64_t) { return std::string("x[i] = v selects one position twice: brackets outside a parallel foreach need distinct positions (duplicates combine only in a reduction in a parallel foreach: foreach (i as k) { x[k] += v; })"); });
				} else {
					std::set<int64_t> seen;
					for (int64_t q : ix.pos) if (!seen.insert(q).second) fail("run", at, "x[i] = v selects one position twice: brackets outside a parallel foreach need distinct positions (duplicates combine only in a reduction in a parallel foreach: foreach (i as k) { x[k] += v; })");
					idx = tuple_tensor(ix.pos, { m });
				}
				Ten val = to_sym(conform(at, v, root.dt, cat({ m }, rest), "the assigned value"));
				return Value::tensor(of_expr(B->apply("set_rows", { Opd(expr_of(r0)), Opd(expr_of(to_sym(idx))), Opd(expr_of(val)) }), 0));
			}
		}
		Ten off = take_offsets(root, 0, ix);
		if (lowering && (root.sym || off.sym || (v.t == Value::Tensor && v.ten.sym))) {
			if (op.empty() && !off.sym) {
				std::set<int64_t> seen;
				for (int64_t k = 0; k < off.n(); k++) if (!seen.insert(((const int64_t *)off.data())[k]).second) fail("run", at, "x[i] = v selects one position twice: brackets outside a parallel foreach need distinct positions (duplicates combine only in a reduction in a parallel foreach: foreach (i as k) { x[k] += v; })");
			}
			return Value::tensor(scatter_into(at, root, off, conform(at, v, root.dt, off.shape, "the assigned value"), op));
		}
		const int64_t *o = (const int64_t *)off.data();
		if (op.empty()) {
			std::set<int64_t> seen;
			for (int64_t k = 0; k < off.n(); k++) if (!seen.insert(o[k]).second) fail("run", at, "x[i] = v selects one position twice: brackets outside a parallel foreach need distinct positions (duplicates combine only in a reduction in a parallel foreach: foreach (i as k) { x[k] += v; })");
		}
		Ten val = conform(at, v, root.dt, off.shape, "the assigned value");
		Ten r = root;
		r.buf = std::make_shared<std::vector<uint8_t>>(*root.buf);
		for (int64_t k = 0; k < off.n(); k++) combine(at, r, o[k], op.empty() ? "=" : op, val, k);
		return Value::tensor(r);
	}
	/* slice(x, start, count, axis: 0): count elements from start (clamped as from and first are) */
	Value slice(Node *at, Args &a)
	{
		/* (round 95) a tensor: one selection of the positions start .. start + n, not from() then first(), whose two slices a backend copies
		 * twice (Qwen3.5's split of the convolution's output); a negative start or n: from()'s and first()'s errors */
		const Value &x = a.pos[0];
		if (x.t == Value::Tensor && !x.ten.shape.empty() && !x.ten.mask) {
			size_t ax = (size_t)axis_arg(at, a, x.ten.shape.size(), 0);
			int64_t len = x.ten.shape[ax], i0 = int_arg(at, a.pos[1], "slice(x, start, n): start"), n = int_arg(at, a.pos[2], "slice(x, start, n): n");
			if (i0 >= 0 && n >= 0) {
				std::vector<int64_t> pos;
				for (int64_t i = i0; i < len && i < i0 + n; i++) pos.push_back(i);
				return Value::tensor(take_axis_any(x.ten, ax, pos));
			}
		}
		Args f; f.pos = { a.pos[0], a.pos[1] }; f.named = a.named;
		Value from = select(at, "from", f);
		Args g; g.pos = { from, a.pos[2] }; g.named = a.named;
		return select(at, "first", g);
	}
	Value length(Node *at, const Value &x)
	{
		if (x.t == Value::Arr) return Value::num_i((int64_t)x.arr->size());
		if (x.t != Value::Tensor || x.ten.shape.empty()) fail("build", at, "x.length is the size of the first axis: " + describe(x) + " has none");
		if (x.ten.mask) not_lowered(at, "the length of a conditional yield (it depends on the data)");
		return Value::num_i(x.ten.shape[0]);
	}
	Value transpose(Node *at, const Value &o)
	{
		if (o.t != Value::Tensor || o.ten.shape.size() < 2) fail("build", at, "x.T swaps the last two axes; " + describe(o) + " has fewer than two");
		std::vector<int64_t> p;
		for (size_t i = 0; i < o.ten.shape.size(); i++) p.push_back((int64_t)i);
		std::swap(p[p.size() - 1], p[p.size() - 2]);
		return prim(at, { o }, [&](std::vector<Opd> &op) { std::vector<int64_t> q; for (int i = 0; i < lb; i++) q.push_back(i); for (int64_t x : p) q.push_back(x + lb); return B->permute(op[0].e, q); }, false);
	}
	/* the first position of the largest along an axis (the last by default), Int64; a NaN: the first NaN (NumPy's). Written as skein-std's
	 * Argmax, the pattern a backend runs as its argmax (ggml_argmax) */
	Value argmax(Node *at, Args &a, bool smallest)
	{
		std::string fn = smallest ? "argmin" : "argmax";
		Value x = a.pos[0];
		if (x.t != Value::Tensor || x.ten.shape.size() != 1) fail("build", at, fn + "() takes a 1-axis tensor, got " + describe(x) + (x.t == Value::Tensor && x.ten.shape.size() > 1 ? ": per row, foreach (x as row) => row." + fn + "()" : ""));
		if (x.ten.mask) not_lowered(at, fn + "() of a conditional yield");
		int64_t nd = (int64_t)x.ten.shape.size(), ax = axis_arg(at, a, (size_t)nd, -1), n = x.ten.shape[(size_t)ax];
		if (n == 0) fail("run", at, fn + "() of no elements");
		if (x.ten.dt == SK_BOOL) x = prim(at, { x }, [&](std::vector<Opd> &o) { return B->cast(o[0], SK_INT8); });
		/* argmin: argmax of the order reversed (the negation of floats, a NaN still first; the complement of integers) */
		if (smallest) x = is_float(x.ten.dt) ? prim1(at, "neg", x) : bitnot(at, x);
		std::vector<int64_t> is((size_t)nd, 1);
		is[(size_t)ax] = n;
		Ten io = make(SK_INT32, { n });
		for (int64_t k = 0; k < n; k++) ((int32_t *)wdata(io))[k] = (int32_t)k;
		auto first = [&](const Value &v) {   /* cast(min(where(v == max(v), iota, n))) */
			return prim(at, { v }, [&](std::vector<Opd> &o) {
				/* (round 94) the positions as arange(0, n), as skein-std's Argmax writes them: ggml-cuda's argmax kernel claims that form */
				Ref idx = reshape(lowering ? B->arange(Opd((int64_t)0), Opd(n), Opd((int64_t)1), SK_INT32) : constant(io), cat(std::vector<int64_t>((size_t)lb, 1), is));
				std::vector<int64_t> a1{ ax + lb };
				Ref w = B->where(B->equal(o[0], Opd(B->reduce("max", o[0].e, &a1, true))), Opd(idx), Opd((int64_t)n));
				return B->cast(Opd(B->un("neg", Opd(B->reduce("max", B->un("neg", Opd(w)), &a1, false)))), SK_INT64);
			}, false);
		};
		Value r = first(x);
		if (!is_float(x.ten.dt)) return r;
		/* (round 95) isnan as skein-std's IsNan writes it, equal(cast(equal(x, x), Bool), false): ggml-cuda's argmax kernel then gives the
		 * NaN rows' position from its one pass over x (bitwise_xor(x == x, true) ran a second argmax: 4% of a 0.8B decode step at 8 rows) */
		Value nanf = prim(at, { x }, [&](std::vector<Opd> &o) { return B->cast(Opd(B->equal(Opd(B->cast(B->equal(o[0], o[0]), SK_BOOL)), Opd(false))), SK_FLOAT32); });
		Value cond = prim2(at, "equal", r, Value::num_i(n));
		Value rn = first(nanf);
		return prim(at, { cond, rn, r }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
	}
	/* a / b of integers, truncated toward zero (PHP's intdiv); by zero a run error */
	Value intdiv(Node *at, const Value &a, const Value &b)
	{
		auto integral = [](const Value &v) { return (v.t == Value::Num && v.isint) || (v.t == Value::Tensor && is_int(v.ten.dt)); };
		if (!integral(a) || !integral(b)) fail("build", at, "intdiv(a, b) divides integers, got " + describe(a) + " and " + describe(b));
		if (a.t == Value::Num && b.t == Value::Num) {
			if (b.i == 0) fail("run", at, "intdiv() by zero");
			if (b.i == -1) return Value::num_i((int64_t)(0 - (uint64_t)a.i));
			return Value::num_i(a.i / b.i);
		}
		if (lowering) modulo_check(at, a, b);
		/* (a - fmod(a, b)) is a multiple of b: its floor division is exact */
		Value r = prim(at, { a, b }, [&](std::vector<Opd> &o) { return B->bin("floor_divide", Opd(B->sub(o[0], Opd(B->bin("fmod", o[0], o[1])))), o[1]); });
		/* (compiler round 3) a loop's position divided by a built-time integer is still known for every element: (a * i + b) \ div */
		if (lowering && r.t == Value::Tensor && a.t == Value::Tensor && a.ten.affine.loop >= 0 && a.ten.affine.a > 0 && a.ten.affine.b >= 0 && b.t == Value::Num && b.i > 0) {
			r.ten.affine = a.ten.affine;
			r.ten.affine.div *= b.i;
		}
		if (lowering && r.t == Value::Tensor && a.t == Value::Tensor && a.ten.affine.tloop >= 0 && b.t == Value::Num && b.isint && b.i > 0) {
			auto tb = std::make_shared<std::vector<int64_t>>(*a.ten.affine.table);
			for (int64_t &v : *tb) v = (v - (((v % b.i) + b.i) % b.i)) / b.i;   /* (floor) */
			r.ten.affine.tloop = a.ten.affine.tloop; r.ten.affine.table = tb;
		}
		return r;
	}

	/* ---- places: what assignments and & loops write to ---- */

	struct Place { std::string var; std::vector<std::string> fields; Node *chain_start = nullptr; };

	/* a view of its first argument: a call of the standard library's take, rows, first ... (std.f, or the name no declaration shadows) */
	static bool view_call(const Node *x)
	{
		static const std::set<std::string> views = { "rows", "columns", "tiles", "first", "last", "from", "reverse", "step", "slice", "take", "compress" };
		if (x->k != K::Call || x->v.empty() || x->v[0]->k == K::NamedArg) return false;
		const Node *c = x->x;
		return (c->k == K::Std || (c->k == K::Name && !c->decl)) && views.count(c->s);
	}
	/* the variable and fields at the start of a chain (fields, then views), and the chain's outermost field node */
	Node *place_of(Node *t, Place &p)
	{
		std::vector<Node *> chain;
		Node *x = t;
		while (x->k == K::Field || view_call(x)) { chain.push_back(x); x = x->k == K::Field ? x->x : x->v[0]; }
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
		if (r.t == Value::Rec) {
			for (auto &kv : *r.rec) if (kv.first == f) {
				if (kv.second.t == Value::Void && !kv.second.str.empty()) {   /* (a JSON null: the field's name underlined, as the checker does) */
					const Node *u = user_at(at);
					bool br = u->s2 == "[]";
					int line, col;
					if (u == at && u->k == K::Field && after_pos(u->x, br ? "[" : "." + f, line, col)) {
						if (!br) col++;
						Diag d;
						d.severity = "error"; d.phase = "load"; d.file = u->file ? u->file->path : ""; d.line = line; d.col = col;
						d.message = kv.second.str + underline(u->file, line, col, col + (int)f.size() + (br ? 4 : 0));
						throw Error{ d };
					}
					fail("load", at, kv.second.str);
				}
				return resolved(at, kv.second, f);
			}
			fail("build", at, "the record has no field '" + f + "' (" + key_hint(r, f) + ")");
		}
		if (at->s2 == "[]") need("build", at, at->x, "[\"" + f + "\"]", "a record (a string key reads a record's field; the index of a tensor or a string is an integer)", r);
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

	/* the flat positions in the root tensor that a chain of views selects: the chain applied, step for step, to the positions (an Int64 tensor
	 * of the root's shape holding 0, 1, 2 ...) */
	Value chain_offsets(Node *n, Node *top, const Ten &root, Env &env)
	{
		Value off = Value::tensor(iota(root.shape));
		std::vector<Node *> steps;
		for (Node *x = n; x != top; x = x->k == K::Field ? x->x : x->v[0]) steps.push_back(x);
		for (size_t i = steps.size(); i-- > 0;) {
			Node *st = steps[i];
			if (st->k != K::Call) fail("build", st, "a field after a view: write back through fields first, then views");
			std::vector<Node *> rest(st->v.begin() + 1, st->v.end());
			Args a = args(st, env, rest, &off);
			off = builtin(st, st->x->s, a);
			if (off.t != Value::Tensor && !(off.t == Value::Tiles && i == 0)) fail("build", st, off.t == Value::Tiles ? "a view of tiles with a shorter last tile: they can only be looped over (tiles() last)" : "a view must be a tensor");
		}
		return off;
	}

	Value field(Node *n, const Value &o)
	{
		if (o.t == Value::Tensor || o.weak()) {   /* .shape and .dtype are a tensor's only properties (round 76: no .T, no .length) */
			Ten t = o.t == Value::Tensor ? o.ten : materialise(o);
			if (n->s == "shape") { std::vector<Value> d; for (int64_t k : t.shape) d.push_back(Value::num_i(k)); return list_literal(n, d); }   /* (the sizes, as the literal [a, b] is: a weak integer tensor; round 76) */
			if (n->s == "dtype") { Value d; d.t = Value::DType; d.dt = t.dt; return d; }
			if (n->s == "T") fail("build", n, "a tensor has no property 'T': write x.transpose() (properties: shape, dtype)");
			if (n->s == "length") fail("build", n, "a tensor has no property 'length': write length(x), the size of the first axis (properties: shape, dtype)");
			fail("build", n, "a tensor has no property '" + n->s + "' (properties: shape, dtype)");
		}
		if (o.t == Value::Arr && n->s == "length") fail("build", n, "a list has no property 'length': write length(x)");
		return get_field(n, o, n->s);
	}

	/* target = v: a variable or a field of one (brackets and op= are put, scatter and the operators' functions by now) */
	Value assign(Node *n, Env &env)
	{
		Value v = eval(n->y, env);
		Place p;
		place_of(n->x, p);
		place_set(n, env, p, v);
		return v;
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
		if (c.t == Value::Tiles) return c.runs->n;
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
		std::vector<Node *> yield_ats;   /* (each yield's statement) */
		Ten written;                   /* & loops over a tensor view: the source's root after the write-backs */
		std::vector<Value> arr_written;   /* & loops over an array: its elements after the loop */
		std::vector<Value> state;      /* the state variables after the loop (Node::state order) */
	};

	/* the elements [b, e) of a loop, the state starting from what env holds */
	LoopOut run_elements(Node *n, Env &env, const Source &src, int64_t b, int64_t e, const Ten *ref_off, const Ten *ref_root)
	{
		LoopOut out;
		Collector col;
		bool own = !n->passes;   /* (a statement loop's yields go to the enclosing loop's collector) */
		if (own) collectors.push_back(&col);
		if (ref_root) { out.written = *ref_root; out.written.buf = std::make_shared<std::vector<uint8_t>>(*ref_root->buf); }
		try {
			for (int64_t i = b; i < e; i++) {
				env.scopes.emplace_back();
				std::map<std::string, int> tvars;
				{ Ten k = make(SK_INT64, {}); memcpy(wdata(k), &i, 8); k.known = known_positions == n; env.scopes.back()[n->s2] = Value::tensor(k); }   /* (an i64 position, not known when building: as lowered, round 76; known in a loop run element by element to decide its ifs, round 78) */
				Ten eoff;
				if (ref_off) eoff = element(*ref_off, i);
				exec(n->z, env);   /* let v = #s[k] (the checker's one loop form) */
				if (const std::vector<int64_t> *keys = keys_of(n)) {   /* (partial tiles: element i of this run is tile keys[i] of them all) */
					Ten k = make(SK_INT64, {}); memcpy(wdata(k), &(*keys)[(size_t)i], 8); k.known = known_positions == n; env.scopes.back()[n->s2] = Value::tensor(k);
				}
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
		} catch (...) { if (own) collectors.pop_back(); throw; }
		if (own) collectors.pop_back();
		for (const Ten &mk : col.masks) if (mk.sym) not_lowered(n, "a conditional yield in a loop over an array (its length depends on the data)");
		for (size_t k = 0; k < col.plain.size(); k++) {   /* (a statement loop's yields passed on: one value each) */
			if (!col.spread[k]) { out.yields.push_back(col.plain[k]); out.yield_ats.push_back(col.ats[k]); continue; }
			for (int64_t i = 0; i < col.spread[k]; i++) { out.yields.push_back(Value::tensor(element_any(col.plain[k].ten, i))); out.yield_ats.push_back(col.ats[k]); }
		}
		for (auto &s : n->state) { Value *v = env.find(s.name); out.state.push_back(v ? *v : Value()); }
		return out;
	}

	/* a reduction's identity (Node::State op) */
	Value identity_of(const std::string &op, const Value &like)
	{
		bool b = like.t == Value::Boolw || (like.t == Value::Tensor && like.ten.dt == SK_BOOL);
		if (op == "+" || op == "|" || op == "^") return b ? Value::boolean(false) : Value::num_i(0);
		if (op == "*") return Value::num_i(1);
		if (op == "&") return b ? Value::boolean(true) : Value::num_i(-1);
		bool flt = (like.t == Value::Num && !like.isint) || (like.t == Value::Tensor && is_float(like.ten.dt));
		if (op == "max" || op == "if>" || op == "if>=") return flt ? Value::num_d(-INFINITY) : Value::num_i(INT64_MIN);
		return flt ? Value::num_d(INFINITY) : Value::num_i(INT64_MAX);
	}
	/* two partial values of a reduction combined (a before b): the operator, or for if (e > s) { s = e; } b where b > a, else a (NaN never
	 * wins: it compares false) */
	Value combine_state(Node *at, const std::string &op, const Value &a, const Value &b)
	{
		if (op.compare(0, 2, "if") != 0) return binop(at, op, a, b);
		Value c = binop(at, op.substr(2), b, a);
		if (c.t == Value::Boolw) return c.b ? b : a;
		return prim(at, { c, b, a }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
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
			int64_t b = 0;
			for (size_t c = 0; c < sizes.size(); c++) {
				std::vector<Value> start;
				for (size_t s = 0; s < n->state.size(); s++) start.push_back(n->state[s].op == "merge" ? initial[s] : identity_of(n->state[s].op, initial[s]));
				set_state(start);
				LoopOut o = run_elements(n, env, src, b, b + sizes[c], ref_off, ref_root);
				b += sizes[c];
				ys.insert(ys.end(), o.yields.begin(), o.yields.end());
				if (c == 0) {
					acc = o.state;
					for (size_t s = 0; s < n->state.size(); s++)
						if (n->state[s].op != "merge") acc[s] = combine_state(n, n->state[s].op, initial[s], o.state[s]);
					continue;
				}
				for (size_t s = 0; s < n->state.size(); s++) {
					if (n->state[s].op == "merge") acc[s] = merge(s, acc[s], o.state[s]);
					else acc[s] = combine_state(n, n->state[s].op, acc[s], o.state[s]);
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

	Value foreach(Node *n, Env &env, const Value *given = nullptr)
	{
		env.scopes.emplace_back();   /* (the hidden source #s, n->w) */
		try { Value r = foreach_in(n, env, given); env.scopes.pop_back(); return r; } catch (...) { env.scopes.pop_back(); throw; }
	}
	/* (partial tiles) the keys of the run a loop is being built for, by loop; none: its elements are 0, 1, 2 ... */
	std::map<const Node *, const std::vector<int64_t> *> run_keys;
	const std::vector<int64_t> *keys_of(const Node *n) const { auto it = run_keys.find(n); return it == run_keys.end() ? nullptr : it->second; }
	/* the runs of a source that is tiles with a shorter last tile (or a zip of such tiles, all of the same counts); null: an ordinary source */
	std::shared_ptr<const TileRuns> tile_runs(Node *at, const Value &v)
	{
		if (v.t == Value::Tiles) return v.runs;
		if (v.t != Value::Zip) return nullptr;
		std::shared_ptr<const TileRuns> r;
		for (const Value &c : *v.arr) if (c.t == Value::Tiles) { r = c.runs; break; }
		if (!r) return nullptr;
		for (const Value &c : *v.arr) {
			if (c.t != Value::Tiles) fail("build", at, std::string("zip() of tiles with a shorter last tile and ") + (c.t == Value::Tensor ? describe(c) : kind_name(c)) + ": every part must be tiles of the same counts and shapes' pattern");
			if (!c.runs->same(*r)) fail("build", at, "zip() of tiles that do not line up: " + std::to_string(r->n) + " tiles and " + std::to_string(c.runs->n) + " (or their short tiles are at different places)");
		}
		return r;
	}
	Value foreach_in(Node *n, Env &env, const Value *given)
	{
		Node *orig = n->w->x;   /* the source as written */
		Place rp;
		Value srcv, off;
		bool by_offsets = false;
		const uint64_t src0 = given || n->ref ? UINT64_MAX : expr_serial_now();   /* (the source built here: its tiles are views made after this) */
		if (n->ref) {
			Node *top = place_of(orig, rp);
			Value root = place_value(n, env, rp);
			if (root.t == Value::Tensor) {
				off = chain_offsets(orig, top, root.ten, env);
				std::set<int64_t> seen;
				for (const Value &o : off.t == Value::Tiles ? *off.arr : std::vector<Value>{ off }) {
					if (o.ten.sym) not_lowered(orig, "& over a view chosen by the data");
					for (int64_t k = 0; k < o.ten.n(); k++) if (!seen.insert(((const int64_t *)o.ten.data())[k]).second) fail("run", orig, "& over a view that holds one position twice: the write-backs would collide");
				}
				by_offsets = true;
			} else if (root.t == Value::Arr && top == orig) {
				srcv = root;
			} else fail("build", orig, std::string("& needs a tensor or an array variable, got ") + kind_name(root));
		} else srcv = given ? *given : eval(orig, env);
		std::shared_ptr<const TileRuns> R = tile_runs(orig, by_offsets ? off : srcv);
		if (!R) {
			Ten ref_off, ref_root;
			if (by_offsets) { ref_root = place_value(n, env, rp).ten; ref_off = off.ten; srcv = Value::tensor(gather_any(ref_root, ref_off)); }
			return foreach_run(n, env, srcv, by_offsets, ref_off, ref_root, rp, true);
		}
		/* (decision 42) tiles of several shapes: the loop built once per run of same-shaped tiles, each as the loop over a tensor it
		 * always was, its elements' keys those of the run's tiles; then the runs' yields joined in the tiles' order. A loop whose
		 * state depends on the order (sequential, merge) needs the runs in the tiles' order: when two tiled axes put a short tile
		 * at the end of every row, it is built tile by tile */
		struct Piece { Value v; TileRuns::Run run; };
		std::vector<Piece> pieces;
		auto part = [&](const Value &v, size_t r) {
			if (v.t == Value::Tiles) return (*v.arr)[r];
			std::vector<Value> ps;
			for (const Value &c : *v.arr) ps.push_back((*c.arr)[r]);
			Value z; z.t = Value::Zip; z.arr = std::make_shared<const std::vector<Value>>(ps);
			return z;
		};
		const Value &tv = by_offsets ? off : srcv;
		bool ordered = n->flag, ascending = true;
		for (auto &st : n->state) if (st.op == "merge" || st.op.empty()) ordered = true;
		for (size_t r = 0; r < R->runs.size(); r++) for (size_t q = 0; q < R->runs[r].keys.size(); q++) {
			const int64_t prev = q ? R->runs[r].keys[q - 1] : r ? R->runs[r - 1].keys.back() : -1;
			if (R->runs[r].keys[q] <= prev) ascending = false;
		}
		if (!ordered || ascending) {
			for (size_t r = 0; r < R->runs.size(); r++) pieces.push_back({ part(tv, r), R->runs[r] });
		} else {
			std::vector<std::pair<int64_t, std::pair<size_t, int64_t>>> order;
			for (size_t r = 0; r < R->runs.size(); r++) for (size_t q = 0; q < R->runs[r].keys.size(); q++) order.push_back({ R->runs[r].keys[q], { r, (int64_t)q } });
			std::sort(order.begin(), order.end());
			auto one = [&](const Value &v, int64_t q) { Args a; a.pos = { v, Value::num_i(q), Value::num_i(1) }; return slice(orig, a); };
			for (auto &o : order) {
				Value run = part(tv, o.second.first), v;
				if (run.t == Value::Zip) { std::vector<Value> ps; for (const Value &c : *run.arr) ps.push_back(one(c, o.second.second)); v.t = Value::Zip; v.arr = std::make_shared<const std::vector<Value>>(ps); }
				else v = one(run, o.second.second);
				TileRuns::Run t; t.group = (int)pieces.size(); t.rows = 1; t.cols = 1; t.keys = { o.first };
				pieces.push_back({ v, t });
			}
		}
		std::vector<Value> results;
		/* (compiler round 10, design step 5) the runs' kernels are not formed one by one: when every run is a kernel, they are formed
		 * as ONE over the joined value (kgen::form_joined); where that is not possible, each as before */
		std::vector<KDefer> deferred, *outer_defer = defer_kernels;
		std::vector<size_t> ndef;
		defer_kernels = pieces.size() > 1 ? &deferred : nullptr;
		struct Undefer { Interp *s; std::vector<KDefer> *o; ~Undefer() { s->defer_kernels = o; } } undefer{ this, outer_defer };
		for (Piece &pc : pieces) {
			Ten ref_off, ref_root;
			Value sv = pc.v;
			if (by_offsets) { ref_root = place_value(n, env, rp).ten; ref_off = pc.v.ten; sv = Value::tensor(gather_any(ref_root, ref_off)); }   /* (the root as the runs before left it) */
			auto was = run_keys.find(n);
			const std::vector<int64_t> *outer = was == run_keys.end() ? nullptr : was->second;
			run_keys[n] = &pc.run.keys;
			Value r;
			try { r = foreach_run(n, env, sv, by_offsets, ref_off, ref_root, rp, false, &pc == &pieces[0]); }
			catch (...) { if (outer) run_keys[n] = outer; else run_keys.erase(n); throw; }
			if (outer) run_keys[n] = outer; else run_keys.erase(n);
			results.push_back(r);
			ndef.push_back(deferred.size());
		}
		defer_kernels = outer_defer;
		if (n->passes || n->yields == 0) return Value();
		/* the yields in the tiles' order: a group's runs lie side by side in its tile rows (joined along the row), the groups one after another.
		 * jp: per piece, where its rows lie in the joined value (elements; kernel.h JoinPart) */
		auto join = [&](const std::vector<Value> &results, std::vector<kgen::JoinPart> *jp) -> Value {
		std::vector<Value> rows;
		std::vector<Value> parts;
		Value first;
		int64_t group0 = 0, across = 0;
		size_t gfirst = 0;
		for (size_t k = 0; k < pieces.size(); k++) {
			Value r = results[k];
			if (r.t != Value::Tensor) fail("build", n, std::string("a foreach over tiles with a shorter last tile that yields ") + kind_name(r) + ": its yields must be tensors");
			if (r.ten.mask) not_lowered(n, "a conditional yield in a foreach over tiles with a shorter last tile");
			const int64_t cnt = pc_count(pieces[k].run);
			if (!n->concat) { std::vector<int64_t> sh{ cnt, 1 }; sh.insert(sh.end(), r.ten.shape.begin() + 1, r.ten.shape.end()); r = reshaped(n, r, sh); }
			else if (r.ten.shape.size() < 2) no_first_axis(n, r);
			if (k == 0) first = r;
			bool same = r.ten.shape.size() == first.ten.shape.size() && r.ten.dt == first.ten.dt;
			for (size_t d = 2; same && d < r.ten.shape.size(); d++) if (r.ten.shape[d] != first.ten.shape[d]) same = false;
			auto yshape = [&](const Value &v) { Ten e = v.ten; e.shape.erase(e.shape.begin(), e.shape.begin() + (n->concat ? 1 : 2)); return describe(Value::tensor(e)); };
			if (!same) fail("build", n, n->concat
				? "`concat` joins the yields along their first axis, and the tiles' yields differ on another: " + yshape(first) + " and " + yshape(r)
				: "the tiles are of different shapes and so are this foreach's yields (" + yshape(first) + " and " + yshape(r) + "): they cannot be stacked; write `foreach (...) concat { ... }` to join them along their first axis");
			std::vector<int64_t> sh{ pieces[k].run.rows, pieces[k].run.cols * r.ten.shape[1] };
			sh.insert(sh.end(), r.ten.shape.begin() + 2, r.ten.shape.end());
			parts.push_back(reshaped(n, r, sh));
			int64_t inner = 1;
			for (size_t d = 2; d < r.ten.shape.size(); d++) inner *= r.ten.shape[d];
			if (jp) jp->push_back({ 0, nullptr, cnt, pieces[k].run.cols, across * inner, 0 });   /* (base: within the group for now) */
			across += pieces[k].run.cols * r.ten.shape[1];
			if (k + 1 == pieces.size() || pieces[k + 1].run.group != pieces[k].run.group) {
				Value row = parts.size() == 1 ? parts[0] : joined(n, parts, 1);
				std::vector<int64_t> fl{ row.ten.shape[0] * row.ten.shape[1] };
				fl.insert(fl.end(), row.ten.shape.begin() + 2, row.ten.shape.end());
				rows.push_back(reshaped(n, row, fl));
				parts.clear();
				if (jp) for (size_t q = gfirst; q <= k; q++) { (*jp)[q].base += group0; (*jp)[q].stride = across * inner; }
				group0 += pieces[k].run.rows * across * inner;
				across = 0;
				gfirst = k + 1;
			}
		}
		if (rows.empty()) return stack_yields(n, {}, srcv);
		return rows.size() == 1 ? rows[0] : joined(n, rows, 0);
		};
		bool all = pieces.size() > 1;
		for (size_t k = 0; k < pieces.size(); k++) if (ndef[k] != k + 1) all = false;   /* (every run a kernel-to-be, one each) */
		if (all) {
			std::string at = (n->file ? n->file->path : std::string("<input>")) + ":" + std::to_string(n->line) + ":" + std::to_string(n->col), w;
			auto note = [&](const std::string &m) { kernel_notes.push_back("the foreach at " + at + ": " + m); if (getenv("SKEIN_KERNEL_DEBUG")) fprintf(stderr, "kernel note: the foreach at %s: %s\n", at.c_str(), m.c_str()); };
			/* the value with a kernel per run (what a backend runs where it does not take the joined kernel: its decomposition), and the
			 * runs as one kernel over the same value joined from the runs as they were lowered */
			std::vector<Value> raw = results;
			const uint64_t js = expr_serial_now();
			std::vector<kgen::JoinPart> jp;
			Value j = getenv("SKEIN_KERNEL_NO_JOIN") ? Value() : join(raw, &jp);   /* (SKEIN_KERNEL_NO_JOIN=1: a kernel per run, as before; measuring) */
			const size_t notes0 = kernel_notes.size();
			for (size_t k = 0; k < pieces.size(); k++) kernel_make(n, results[k], deferred[k].made0, deferred[k].N);
			Value apart = join(results, nullptr);
			if (j.t == Value::Tensor && j.ten.sym && !j.ten.mask && j.ten.batch.empty() && jp.size() == pieces.size() && apart.t == Value::Tensor && apart.ten.sym) {
				for (size_t k = 0; k < jp.size(); k++) { jp[k].start = deferred[k].made0; jp[k].out = raw[k].ten.sym.p; }
				sk_expr *e = j.ten.sym.p;
				sk_expr_retain(e);
				if (kgen::form_joined(ctx, jp, src0, js, e, apart.ten.sym.p, at, w)) { j.ten.sym = Ref(e); kernel_notes.resize(notes0); note(w); return j; }   /* (the runs' own kernels: its decomposition only) */
				sk_expr_release(e);
				note("not one kernel for its " + std::to_string(pieces.size()) + " runs of tiles: " + w);
			}
			return apart;
		} else for (size_t q = 0; q < pieces.size(); q++) if (ndef[q] == (q ? ndef[q - 1] : 0) + 1) kernel_make(n, results[q], deferred[ndef[q] - 1].made0, deferred[ndef[q] - 1].N);
		return join(results, nullptr);
	}
	struct KDefer { uint64_t made0; int64_t N; };
	std::vector<KDefer> *defer_kernels = nullptr;
	static int64_t pc_count(const TileRuns::Run &r) { return (int64_t)r.keys.size(); }
	Value reshaped(Node *at, const Value &v, const std::vector<int64_t> &shape)
	{
		std::vector<Value> d;
		for (int64_t k : shape) d.push_back(Value::num_i(k));
		Args a; a.pos = { v, list_literal(at, d) };
		return builtin(at, "reshape", a);
	}
	Value joined(Node *at, const std::vector<Value> &parts, int64_t axis)
	{
		Args a; a.pos = { Value::array(parts) }; a.named.push_back({ "axis", Value::num_i(axis) });
		return builtin(at, "concat", a);
	}
	[[noreturn]] void no_first_axis(Node *n, const Value &stacked)
	{
		Ten e = stacked.ten; e.shape.erase(e.shape.begin());
		fail("build", n, "`concat` joins the yields along their first axis, and a yield of " + describe(Value::tensor(e)) + " has none; remove `concat` to stack them");
	}
	/* `concat`: the stacked yields [elements, y0, ...] as [elements * y0, ...] */
	Value concat_whole(Node *n, const Value &r)
	{
		if (!n->concat || n->passes || r.t == Value::Void) return r;
		if (r.t != Value::Tensor) fail("build", n, std::string("`concat` joins tensors, and this foreach yields ") + kind_name(r));
		if (r.ten.mask) not_lowered(n, "`concat` of conditional yields");
		if (r.ten.shape.size() < 2) { if (r.ten.shape.size() == 1 && r.ten.shape[0] == 0) return r; no_first_axis(n, r); }
		std::vector<int64_t> fl{ r.ten.shape[0] * r.ten.shape[1] };
		fl.insert(fl.end(), r.ten.shape.begin() + 2, r.ten.shape.end());
		return reshaped(n, r, fl);
	}
	/* a foreach over one collection (a tensor, an array, a zip of them): `whole`: the loop's whole source (not one run of tiles) */
	Value foreach_run(Node *n, Env &env, const Value &srcv, bool by_offsets, const Ten &ref_off, const Ten &ref_root, const Place &rp, bool whole, bool first = true)
	{
		Node *orig = n->w->x;
		Source src;
		env.scopes.back()[n->w->s] = srcv;
		src = source(orig, srcv);
		bool unrolled = false;   /* (round 78: a loop with state run element by element to decide its ifs on positions) */
		if (lowering) {
			bool arrays = true, tensors = true;
			for (const Value &c : src.parts) { if (c.t == Value::Tensor) arrays = false; else tensors = false; }
			if (tensors && src.n == 0 && n->yields == 1 && !n->ref) { Value e; if (empty_shape(n, env, srcv, e)) { e.ten = to_sym(e.ten); return whole ? concat_whole(n, e) : e; } }
			bool seq = n->flag;
			for (auto &st : n->state) if (st.op == "merge") seq = true;
			/* round 78: a loop with state whose body has an if on its position (FlashAttention's j <= i) runs element by element, its
			 * positions known when building, so that the if is decided per element and the tiles it does not take are not built
			 * (if_rows); otherwise one scan. Round 79: per target, by what it does well: pjrt keeps such a loop one scan (XLA runs the
			 * unrolled loop slower than the scan computing every tile: runs/r78/flashbench, r79/flashbench); at most 4096 elements */
			if (tensors && seq && opt.prune && src.n > 1 && !n->ref && position_if(n->y, n->s2)) {
				std::string at = std::to_string(n->line) + ":" + std::to_string(n->col);
				if (opt.lower.rfind("pjrt", 0) == 0) unroll_notes.push_back("the loop at " + at + " kept one scan (pjrt)");
				/* (compiler round 3) lowered with kernels, inside a loop over rows: one scan too. The loop is then the kernel's own, and a step
				 * whose new state is where(c, .., the old state) with c one value a row is skipped in the kernel where c does not hold
				 * (kgen: group_scan): the tiles a row does not take are not computed, and the loop is not unrolled into the graph */
				else if (opt.kernels && !loops.empty()) unroll_notes.push_back("the loop at " + at + " kept one scan (kernels: the kernel skips the steps a row does not take)");
				else if (src.n > 4096) unroll_notes.push_back("the loop at " + at + " kept one scan (" + std::to_string(src.n) + " elements, past the cap of 4096)");
				else { unrolled = true; unroll_notes.push_back("the loop at " + at + " run element by element (" + std::to_string(src.n) + ")"); }
			}
			if (tensors && !unrolled && src.n <= 4096 && position_needed(n)) {   /* (round 81: decided statically, round 80 tried the scan first) */
				unrolled = true;
				if (getenv("SKEIN_KERNEL_DEBUG")) fprintf(stderr, "kernel note: the loop at %d:%d run element by element (%lld): its position is used where a value known when building is required\n", n->line, n->col, (long long)src.n);
				unroll_notes.push_back("the loop at " + std::to_string(n->line) + ":" + std::to_string(n->col) + " run element by element (" + std::to_string(src.n) + "): its position is used where a value known when building is required");
			}
			if (unrolled) decided.push_back({ n, src.n, true });
			if (tensors && !unrolled) {
				const uint64_t made0 = expr_serial_now();
				const size_t nchecks = checks.size();
				Value r = seq ? loop_scan(n, env, src, srcv, by_offsets, ref_off, ref_root, rp) : loop_batched(n, env, src, srcv, by_offsets, ref_off, ref_root, rp);
				sequential_check(n, env);
				if (opt.kernels && !seq && loops.empty()) kernel_of(n, r, made0, src.n, nchecks);
				return whole ? concat_whole(n, r) : r;
			}
			if (!arrays && !unrolled) not_lowered(orig, "zip() of an array and a tensor");
		}

		std::vector<Value> initial;
		for (auto &s : n->state) { Value *v = env.find(s.name); initial.push_back(v ? *v : Value()); }
		const Node *saved_known = known_positions;
		if (unrolled) known_positions = n;
		LoopOut out;
		if (!lowering && src.n <= 4096 && position_needed(n)) known_positions = n;   /* (interpreted: the same rule as lowered) */
		try { out = run_elements(n, env, src, 0, src.n, by_offsets ? &ref_off : nullptr, by_offsets ? &ref_root : nullptr); }
		catch (...) { known_positions = saved_known; throw; }
		known_positions = saved_known;
		bool merged = false;
		for (auto &s : n->state) if (s.op == "merge") merged = true;
		/* (a later run of tiles starts from the runs before it, not from the initial state the check splits from: checked on the first) */
		if (opt.merge_check && merged && !n->flag && !lowering && first) merge_check(n, env, src, out, initial, by_offsets ? &ref_off : nullptr, by_offsets ? &ref_root : nullptr);

		if (n->ref) {
			if (by_offsets) place_set(n, env, rp, Value::tensor(out.written));
			else place_set(n, env, rp, Value::array(out.arr_written));
		}
		sequential_check(n, env);
		if (n->passes) return Value();
		if (n->yields == 0) return Value();
		if (out.yields.empty() && src.n >= 0) { Value e; if (empty_shape(n, env, srcv, e)) return whole ? concat_whole(n, e) : e; }   /* (an empty source, or a filter that kept nothing) */
		if (whole && n->concat && !out.yields.empty()) {   /* (element by element, the yields need not be of one length: joined as they are) */
			for (const Value &y : out.yields) {
				if (y.t != Value::Tensor) fail("build", n, std::string("`concat` joins tensors, and this foreach yields ") + (y.weak() ? describe(y) : kind_name(y)));
				if (y.ten.shape.empty()) { Value st = Value::tensor(y.ten); st.ten.shape = { 1 }; no_first_axis(n, st); }
			}
			return joined(n, out.yields, 0);
		}
		return stack_yields(n, out.yields, srcv, &out.yield_ats);
	}
	/* an empty loop's result keeps the yield's shape (round 76): the body built once on an element of zeros (a scratch copy of the
	 * variables; its run errors mean nothing: the element is not real), its yields' shape and dtype with 0 rows in front. Not known (an
	 * array source, a run error, no yield reached): false */
	bool empty_shape(Node *n, Env &env, const Value &srcv, Value &res)
	{
		std::vector<Value> parts = srcv.t == Value::Zip ? *srcv.arr : std::vector<Value>{ srcv };
		for (Value &c : parts) {
			if (c.t != Value::Tensor || c.ten.shape.empty() || !c.ten.batch.empty() || c.ten.mask) return false;
			Ten z = make(c.ten.dt, cat({ 1 }, std::vector<int64_t>(c.ten.shape.begin() + 1, c.ten.shape.end())));
			z.weak = c.ten.weak;
			c = Value::tensor(z);
		}
		Value dummy = parts[0];
		if (srcv.t == Value::Zip) { dummy.t = Value::Zip; dummy.arr = std::make_shared<const std::vector<Value>>(parts); }
		Env saved = env;
		auto saved_unused = failed_unused;
		auto saved_checks = checks;
		bool saved_lowering = lowering, saved_probing = probing;
		auto saved_seen = set_seen;
		lowering = false;   /* (the element is a constant: run on the host, values from the data stay expressions) */
		probing = true;     /* (both branches of an if on the data yield: the body built symbolically) */
		LoopOut out;
		bool ok = true;
		try {
			env.scopes.back()[n->w->s] = dummy;
			Source d = source(n->w->x, dummy);
			out = run_elements(n, env, d, 0, 1, nullptr, nullptr);
		} catch (Error &f) {
			env = saved; failed_unused = saved_unused; checks = saved_checks; lowering = saved_lowering; probing = saved_probing; set_seen = saved_seen;
			if (f.d.phase != "run") throw;
			ok = false;
		}
		env = saved;
		failed_unused = saved_unused;
		checks = saved_checks;
		lowering = saved_lowering;
		probing = saved_probing;
		set_seen = saved_seen;
		if (!ok || out.yields.empty()) return false;
		Value one = stack_yields(n, out.yields, dummy, &out.yield_ats);
		if (one.t != Value::Tensor || one.ten.shape.empty()) return false;
		Ten e = make(one.ten.dt, cat({ 0 }, std::vector<int64_t>(one.ten.shape.begin() + 1, one.ten.shape.end())));
		e.weak = one.ten.weak;
		res = Value::tensor(e);
		return true;
	}

	/* (compiler round 1) a parallel foreach over rows, not inside another loop, its result r just lowered: the part of the graph it made as one
	 * generated kernel (kernel.cpp), whose decomposition is that part. Only a loop whose value is its yields (no state, no &, no checks) */
	void kernel_of(Node *n, Value &r, uint64_t made0, int64_t N, size_t nchecks)
	{
		std::string at = (n->file ? n->file->path : std::string("<input>")) + ":" + std::to_string(n->line) + ":" + std::to_string(n->col);
		auto note = [&](const std::string &w) { kernel_notes.push_back("the foreach at " + at + ": " + w); if (getenv("SKEIN_KERNEL_DEBUG")) fprintf(stderr, "kernel note: the foreach at %s: %s\n", at.c_str(), w.c_str()); };
		if (!n->state.empty() || n->ref || n->passes || n->yields != 1) return note("not a kernel: it has state, & or passes its yields on");
		if (checks.size() != nchecks) return note("not a kernel: its positions are checked when it runs");
		if (r.t != Value::Tensor || !r.ten.sym || r.ten.mask || !r.ten.batch.empty() || r.ten.shape.empty() || r.ten.shape[0] != N) return note("not a kernel: its value is not one tensor of a row per element");
		if (defer_kernels) { defer_kernels->push_back({ made0, N }); return; }   /* (a run of tiles: foreach_in forms it, with the other runs) */
		kernel_make(n, r, made0, N);
	}
	void kernel_make(Node *n, Value &r, uint64_t made0, int64_t N)
	{
		std::string at = (n->file ? n->file->path : std::string("<input>")) + ":" + std::to_string(n->line) + ":" + std::to_string(n->col);
		auto note = [&](const std::string &w) { kernel_notes.push_back("the foreach at " + at + ": " + w); if (getenv("SKEIN_KERNEL_DEBUG")) fprintf(stderr, "kernel note: the foreach at %s: %s\n", at.c_str(), w.c_str()); };
		std::vector<sk_expr *> outs{ r.ten.sym.p };
		sk_expr_retain(outs[0]);
		std::string w;
		if (!kgen::form_rows(ctx, made0, outs, N, at, w)) { sk_expr_release(outs[0]); return note("not a kernel: " + w); }
		r.ten.sym = Ref(outs[0]);
		note(w);
	}

	/* `sequential` with only integer reductions as state: exact in any order, so it has no effect (a build error: the dtypes are known now) */
	void sequential_check(Node *n, Env &env)
	{
		if (!n->flag || n->state.empty()) return;
		for (auto &st : n->state) {
			if (st.op.empty() || st.op == "merge") return;
			Value *v = env.find(st.name);
			bool integral = v && (v->t == Value::Boolw || (v->t == Value::Num && v->isint) || (v->t == Value::Tensor && (is_int(v->ten.dt) || v->ten.dt == SK_BOOL)));
			if (!integral) return;
		}
		fail("build", n, "`sequential` has no effect here: the loop's only state is reductions of integers, exact in any order; remove it");
	}
	/* a statement loop's yields (lowered: stacked, with the loop's axis) passed on to the enclosing loop's collector */
	void pass_on(Node *n, Collector &col, size_t D, int64_t N, const Value &srcv)
	{
		Collector *out = collectors.back();
		if (n->yields == 0 || col.plain.empty()) return;
		Value st = stack_loop(n, col.plain, col.masks, col.spread, D, N, srcv, &col.ats);
		Ten mk;
		if (st.ten.mask) { mk = of_expr(st.ten.mask, D); st.ten.mask = Ref(); }
		out->plain.push_back(st);
		out->masks.push_back(mk);
		out->spread.push_back(st.ten.shape[0]);
		out->ats.push_back(col.ats.empty() ? n : col.ats[0]);
	}

	/* two yields that do not fit one shape (one yield shape per expression foreach: its own and those its statement loops pass on) */
	[[noreturn]] void yield_mismatch(Node *n, const std::vector<Node *> *ats, size_t a, size_t b, const std::string &what)
	{
		std::string pa, pb;
		if (ats && a < ats->size() && b < ats->size() && (*ats)[a] && (*ats)[b]) { pa = " (the yield at " + std::to_string((*ats)[a]->line) + ":" + std::to_string((*ats)[a]->col) + ")"; pb = " (the yield at " + std::to_string((*ats)[b]->line) + ":" + std::to_string((*ats)[b]->col) + ")"; }
		std::string m = what;
		size_t q = m.find('\x01'); if (q != std::string::npos) m.replace(q, 1, pa);
		q = m.find('\x02'); if (q != std::string::npos) m.replace(q, 1, pb);
		fail("build", ats && b < ats->size() && (*ats)[b] ? (*ats)[b] : n, m + "; every yield that reaches one foreach has one shape and dtype");
	}
	static std::string rec_shape(const Value &v)
	{
		std::string r = "{";
		for (auto &f : *v.rec) r += (r.size() > 1 ? ", " : " ") + f.first + ": " + (f.second.t == Value::Tensor ? std::string(dt_short(f.second.ten.dt)) + shape_str(f.second.ten.shape) : kind_name(f.second));
		return r + " }";
	}
	Value stack_yields(Node *n, const std::vector<Value> &ys, const Value &srcv, const std::vector<Node *> *ats = nullptr)
	{
		if (ys.empty()) {   /* nothing yielded: an empty tensor (shape [0], the source's dtype; the element's shape is not known) */
			int dt = srcv.t == Value::Tensor ? srcv.ten.dt : SK_FLOAT64;
			return Value::tensor(make(dt, { 0 }));
		}
		bool tensors = true;
		for (const Value &y : ys) if (y.t != Value::Tensor && !y.weak()) tensors = false;
		if (!tensors) {
			for (size_t k = 0; k < ys.size(); k++) if (ys[k].t == Value::Tensor || ys[k].weak()) {
				size_t o = 0; while (o < ys.size() && (ys[o].t == Value::Tensor || ys[o].weak())) o++;
				yield_mismatch(n, ats, o, k, std::string(kind_name(ys[o])) + "\x01 and a tensor\x02 yielded into one foreach");
			}
			for (size_t k = 1; k < ys.size(); k++) {   /* records: the same fields, each of one shape and dtype */
				if (ys[k].t != ys[0].t) yield_mismatch(n, ats, 0, k, std::string(kind_name(ys[0])) + "\x01 and " + kind_name(ys[k]) + "\x02 yielded into one foreach");
				if (ys[k].t == Value::Rec && rec_shape(ys[k]) != rec_shape(ys[0])) yield_mismatch(n, ats, 0, k, "records of different fields or shapes, " + rec_shape(ys[0]) + "\x01 and " + rec_shape(ys[k]) + "\x02, yielded into one foreach");
			}
			return Value::array(ys);
		}
		int dt = -1, weakk = 0;
		std::vector<int64_t> eshape;
		bool have = false;
		size_t first = 0;
		for (size_t k = 0; k < ys.size(); k++) {
			const Value &y = ys[k];
			if (y.t == Value::Tensor) {
				if (have && y.ten.shape != eshape) yield_mismatch(n, ats, first, k, "yields of different shapes, " + shape_str(eshape) + "\x01 and " + shape_str(y.ten.shape) + "\x02");
				if (!have) first = k;
				eshape = y.ten.shape; have = true;
				if (y.ten.weak) { weakk = std::max(weakk, y.ten.dt == SK_BOOL ? 1 : is_int(y.ten.dt) ? 2 : 3); continue; }   /* (weak: as a number) */
				if (dt >= 0 && y.ten.dt != dt) yield_mismatch(n, ats, first, k, std::string("yields of different dtypes, ") + dt_short(dt) + "\x01 and " + dt_short(y.ten.dt) + "\x02");
				dt = y.ten.dt;
			} else weakk = std::max(weakk, y.t == Value::Boolw ? 1 : y.isint ? 2 : 3);
		}
		bool all_weak = dt < 0;   /* (only numbers and weak tensors: the result is weak too, so the rows of an outer loop unify; round 76) */
		if (dt < 0) dt = weakk == 1 ? SK_BOOL : weakk == 2 ? SK_INT64 : SK_FLOAT64;
		if (have && !eshape.empty()) for (size_t k = 0; k < ys.size(); k++) if (ys[k].weak()) yield_mismatch(n, ats, first, k, "yields of different shapes, " + shape_str(eshape) + "\x01 and a number ([])\x02");
		std::vector<Ten> parts;
		bool syms = false;
		/* (round 94) yields all known when building (a count over a config's layer types): stacked on the host, the result known too */
		bool known = lowering;
		for (const Value &y : ys) if (!(y.weak() || (y.t == Value::Tensor && !y.ten.mask && y.ten.batch.empty() && (y.ten.sym ? y.ten.known && y.ten.host : (bool)y.ten.buf)))) known = false;
		if (known) {
			std::vector<Value> hy;
			for (const Value &y : ys) { Value h = y; if (h.t == Value::Tensor && h.ten.sym) { h.ten.buf = y.ten.host; h.ten.sym = Ref(); h.ten.host = nullptr; } hy.push_back(h); }
			lowering = false;
			Ten h;
			try { for (const Value &y : hy) parts.push_back(conform(n, y, dt, eshape, "a yielded value")); h = stack(parts, dt, eshape); } catch (...) { lowering = true; throw; }
			lowering = true;
			Ten q = to_sym(h); q.known = true; q.host = h.buf; q.weak = all_weak;
			return Value::tensor(q);
		}
		for (const Value &y : ys) { parts.push_back(conform(n, y, dt, eshape, "a yielded value")); if (parts.back().sym) syms = true; }
		Ten r = syms ? stack_sym(parts, eshape) : stack(parts, dt, eshape);
		r.weak = all_weak;
		return Value::tensor(r);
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
		if (s->dead) {   /* nothing uses its value: its run errors do not occur (lowered, nothing reads it: not computed) */
			size_t nc = checks.size();
			try { exec_live(s, env); } catch (Error &e) {
				if (e.d.phase != "run") throw;
				if (s->k == K::Let) {   /* (its names: read only by other unused values, which then fail too) */
					if (s->binds.empty()) failed_unused.insert(s->s);
					for (Node *b : s->binds) failed_unused.insert(b->s);
				}
			}
			checks.resize(nc);
			return;
		}
		exec_live(s, env);
	}
	void exec_live(Node *s, Env &env)
	{
		switch (s->k) {
		case K::Let: {
			Value v = s->lazy_let ? eval_lazy(s->x, env) : eval(s->x, env);
			std::map<std::string, int> tvars;
			bind(s, s->y, v, env, tvars, "the variable");
			break;
		}
		case K::Yield: {
			if (collectors.empty()) fail("build", s, "yield outside a foreach body");
			Value v = eval(s->x, env);
			if (v.t == Value::Void && v.str.empty()) fail("build", s->x, "nothing to yield: this has no value");   /* (round 79: was an array of no values, which lowering refused) */
			Ten mask = path.empty() ? Ten() : path.back();
			collectors.back()->plain.push_back(v); collectors.back()->masks.push_back(mask); collectors.back()->spread.push_back(0); collectors.back()->ats.push_back(s);
			break;
		}
		case K::ExprStmt: eval(s->x, env); break;
		case K::Func: env.scopes.back()[s->s] = closure(s, env); break;   /* let f = (a) => ...: bound once, after it is made (no recursion) */
		case K::Use: {
			File *g = env.file ? env.file->used(s) : nullptr;
			if (!g) fail("load", s, "cannot use \"" + s->s + "\"");
			const std::map<std::string, Value> &mod = module(g);
			if (s->flag) { for (const std::string &nm : s->strs) { auto it = mod.find(nm); if (it != mod.end()) env.scopes.back()[nm] = it->second; } }
			else for (auto &kv : mod) if (kv.first[0] != '_' && !env.scopes.back().count(kv.first)) env.scopes.back()[kv.first] = kv.second;   /* (the scope's own names win) */
			break;
		}
		default: eval(s, env); break;
		}
	}

	bool condition(Node *at, const Value &c)
	{
		if (c.t == Value::Boolw) return c.b;
		if (c.t == Value::Tensor && c.ten.dt == SK_BOOL && c.ten.shape.empty()) return c.ten.data()[0] != 0;
		if (c.t == Value::Tensor && c.ten.dt == SK_BOOL) fail("build", at, "a tensor has no truth value: use all(), any() or ?: (the condition is " + describe(c) + ")");
		fail("build", at, "a condition must be a Bool (a 0-d Bool tensor or true/false), got " + describe(c));
	}

	/* [a, b, ...] (round 76): elements of one shape make a tensor (plain numbers unify as a weak int or a weak float, Bools as a weak Bool;
	 * typed tensors of one dtype stack, weak ones taking it); anything else (records, strings, different shapes, dtypes or kinds) is a
	 * list. [] is an empty weak tensor that takes its dtype from where it is used */
	Value list_literal(Node *at, const std::vector<Value> &v)
	{
		if (v.empty()) { Ten t = make(SK_BOOL, { 0 }); t.weak = true; t.anykind = true; t.known = true; if (lowering) { Ten q = to_sym(t); q.weak = q.anykind = q.known = true; q.host = t.buf; t = q; } return Value::tensor(t); }
		std::vector<int64_t> shape;
		int typed = -1, kind = -1;
		bool first = true;
		for (const Value &x : v) {
			std::vector<int64_t> sh;
			int k;
			if (x.t == Value::Num) { if (x.big) return Value::array(v); k = x.isint ? 1 : 2; }
			else if (x.t == Value::Boolw) k = 0;
			else if (x.t == Value::Tensor && !x.ten.mask) { sh = x.ten.shape; k = kind_of_dt(x.ten.dt); if (!x.ten.weak) { if (typed >= 0 && typed != x.ten.dt) return Value::array(v); typed = x.ten.dt; } }
			else return Value::array(v);
			if (!first && sh != shape) return Value::array(v);
			if (kind >= 0 && (kind == 0) != (k == 0)) return Value::array(v);
			shape = sh; first = false;
			kind = std::max(kind, k);
		}
		if (typed >= 0) {   /* (weak elements must suit the typed ones' dtype) */
			int tk = kind_of_dt(typed);
			for (const Value &x : v) {
				bool weak = x.weak() || (x.t == Value::Tensor && x.ten.weak);
				if (!weak) continue;
				int k = x.t == Value::Boolw ? 0 : x.t == Value::Num ? (x.isint ? 1 : 2) : kind_of_dt(x.ten.dt);
				if (!(k == 0 ? tk == 0 : k == 1 ? tk != 0 : tk == 2)) return Value::array(v);
				std::string why;
				if (x.t == Value::Num && !weak_fits(x, typed, why)) fail("build", at, why);
			}
		}
		int dt = typed >= 0 ? typed : kind == 0 ? SK_BOOL : kind == 1 ? SK_INT64 : SK_FLOAT64;
		bool any_sym = false;
		for (const Value &x : v) if (x.t == Value::Tensor && x.ten.sym) any_sym = true;
		if (!any_sym) {   /* (known now: stacked on the host) */
			Ten r = make(dt, cat({ (int64_t)v.size() }, shape));
			int64_t per = numel(shape);
			for (size_t i = 0; i < v.size(); i++) {
				Ten e = v[i].t == Value::Tensor ? v[i].ten : materialise(v[i]);
				if (e.dt != dt) { Ten c = make(dt, e.shape); sk_convert((sk_dtype)e.dt, e.data(), 1, (sk_dtype)dt, wdata(c), 1, (uint64_t)e.n()); e = c; }
				memcpy(wdata(r) + i * per * esize(dt), e.data(), (size_t)(per * (int64_t)esize(dt)));
			}
			r.weak = typed < 0;
			r.known = true;
			for (const Value &x : v) if (x.t == Value::Tensor && !x.ten.known) r.known = false;
			if (!lowering) return Value::tensor(r);
			Ten q = to_sym(r);
			q.weak = r.weak; q.known = r.known; if (r.known) q.host = r.buf;
			return Value::tensor(q);
		}
		std::vector<Value> ops;
		for (const Value &x : v) {
			Value e = x.t == Value::Tensor ? x : Value::tensor(materialise(x));
			if (e.ten.dt != dt) e = prim(at, { e }, [&](std::vector<Opd> &o) { return B->cast(o[0], dt); });
			ops.push_back(e);
		}
		Value r = prim(at, ops, [&](std::vector<Opd> &o) {
			std::vector<Ref> parts;
			std::vector<int64_t> full(lb, 1);   /* (the loop axes: an element the same in every iteration broadcast to them, as concat needs) */
			for (Opd &x : o) { std::vector<int64_t> d = dims_of_ref(x.e); for (int k = 0; k < lb; k++) full[k] = std::max(full[k], d[k]); }
			for (Opd &x : o) {
				std::vector<int64_t> d = dims_of_ref(x.e);
				Ref e = x.e;
				if (!std::equal(full.begin(), full.end(), d.begin())) { std::copy(full.begin(), full.end(), d.begin()); bld::Items it; for (int64_t q : d) it.push_back(bld::Item(q)); e = B->broadcast_to(Opd(e), it); }
				d.insert(d.begin() + lb, 1);
				parts.push_back(reshape(e, d));
			}
			return B->concat(parts, lb);
		}, false);
		if (r.t == Value::Tensor) r.ten.weak = typed < 0;
		return r;
	}
	std::vector<int64_t> dims_of_ref(const Ref &e) { sk_expr_info i; sk_expr_get_info(e.p, &i); std::vector<int64_t> d; for (int k = 0; k < i.ndim; k++) d.push_back(i.dims[k].value); return d; }
	/* a list of integers known when building: a list, or a 1-axis integer tensor (a list literal) */
	std::vector<int64_t> int_list(Node *at, const Value &v, const std::string &what)
	{
		std::vector<int64_t> s;
		if (v.t == Value::Arr) for (const Value &x : *v.arr) s.push_back(int_arg(at, x, what));
		else if (v.t == Value::Tensor && v.ten.sym && v.ten.host && v.ten.shape.size() == 1 && (is_int(v.ten.dt) || v.ten.anykind)) { Ten h = v.ten; h.buf = v.ten.host; for (int64_t k = 0; k < h.n(); k++) s.push_back(geti(h, k)); }
		else if (v.t == Value::Tensor && v.ten.sym && v.ten.shape.size() == 1 && v.ten.affine.loop == -2) for (int64_t k = 0; k < v.ten.shape[0]; k++) s.push_back(v.ten.affine.b + v.ten.affine.a * k);
		else if (v.t == Value::Tensor && v.ten.sym) not_lowered(at, what + " that depends on the data (it must be known when the program is built)");
		else if (v.t == Value::Tensor && v.ten.shape.size() == 1 && (is_int(v.ten.dt) || v.ten.anykind)) for (int64_t k = 0; k < v.ten.n(); k++) s.push_back(geti(v.ten, k));
		else fail("build", at, what + " must be a list of integers, got " + describe(v));
		return s;
	}

	Value number(Node *n)
	{
		std::string t;
		for (char c : n->s) if (c != '_') t += c;
		bool hex = t.size() > 1 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X');
		if (!hex && t.find_first_of(".eE") != std::string::npos) return Value::num_d(strtod(t.c_str(), nullptr));
		errno = 0;
		unsigned long long u = strtoull(t.c_str(), nullptr, hex ? 16 : 10);
		if (errno == ERANGE) fail("build", n, "the integer " + n->s + " does not fit in 64 bits");
		Value v = Value::num_i((int64_t)u);
		v.big = u > (unsigned long long)INT64_MAX;   /* (it works until it meets its dtype: only u64 holds it) */
		return v;
	}

	Value eval(Node *n, Env &env)
	{
		switch (n->k) {
		case K::Number: return number(n);
		case K::String: { Value v; v.t = Value::Str; v.str = n->s; return v; }
		case K::Bool: return Value::boolean(n->flag);
		case K::Name: return name(n, env);
		case K::Std: {
			if (n->s == "#null") { Value v; v.str = n->s2; return v; }   /* (a JSON null: no value; reading it is an error, its message in str) */
			Value r; if (!std_value(n->s, r)) fail("build", n, "the standard library has no '" + n->s + "'"); return r;
		}
		case K::Binary: {   /* x is T (an annotation's type): decided when building, a Bool; nothing is narrowed */
			Value x = eval(n->x, env);
			Env scratch = env;
			scratch.scopes.emplace_back();
			std::map<std::string, int> tvars;
			try { check_type(n->y, x, scratch, tvars, "the value"); } catch (Error &e) { if (e.d.phase != "build") throw; return Value::boolean(false); }
			return Value::boolean(true);
		}
		case K::Array: { std::vector<Value> v; for (Node *i : n->v) v.push_back(eval(i, env)); return list_literal(n, v); }
		case K::Record: { std::vector<std::pair<std::string, Value>> f; for (Node *fi : n->v) f.push_back({ fi->s, eval(fi->x, env) }); return Value::record(f); }
		case K::Block: if (n->v.empty() && !n->x) return Value::record({}); return eval_block(n, env);   /* (round 95: `{}` as a value is the empty record) */
		case K::If: {
			Value c = eval(n->x, env);
			if (c.t == Value::Tensor && c.ten.sym && c.ten.known && c.ten.host && c.ten.batch.empty() && c.ten.dt == SK_BOOL && c.ten.shape.empty()) {
				Ten h = c.ten; h.sym = Ref(); h.buf = c.ten.host; c = Value::tensor(h);   /* (lowering: a condition known when building decides as interpreted) */
			}
			if (c.t == Value::Tensor && c.ten.sym) return if_sym(n, env, c);
			bool cv = condition(n->x, c);
			auto branch = [&](Node *b) { return !b ? Value() : b->k == K::If ? eval(b, env) : eval_block(b, env); };
			if (c.t != Value::Tensor || c.ten.known) { decided.push_back({ n, cv }); return branch(cv ? n->y : n->z); }   /* decided when building: only that branch is built */
			/* decided by the data (round 77): both branches are part of the build, as lowered; the one not taken is built for its build
			 * errors (then before else, build errors before run errors), its values and effects dropped */
			if (!cv) { build_untaken(n->y, env); return branch(n->z); }
			Value r;
			try { r = branch(n->y); } catch (Error &e) { if (e.d.phase == "run") build_untaken(n->z, env); throw; }
			build_untaken(n->z, env);
			return r;
		}
		case K::Ternary: {
			Value c = eval(n->x, env);
			if (c.t == Value::Boolw) { decided.push_back({ n, c.b }); return eval(c.b ? n->y : n->z, env); }
			if (c.t == Value::Tensor && c.ten.dt == SK_BOOL) {
				Value a = eval(n->y, env), b = eval(n->z, env);
				return prim(n, { c, a, b }, [&](std::vector<Opd> &o) { return B->where(o[0], o[1], o[2]); });
			}
			fail("build", n->x, "the condition of ?: must be a Bool or a Bool tensor, got " + describe(c));
		}
		case K::Assign: return assign(n, env);
		case K::Lambda: return closure(n, env);
		case K::To: return to_range(n, env);
		case K::Foreach: return foreach(n, env);
		case K::Field: return field(n, eval(n->x, env));
		case K::Call: {
			Node *c = n->x;
			Value f;
			if (c->k == K::Std && c->s == "scatter" && c->decl) return loop_scatter(n, env);   /* (the loop form: its decl the loop) */
			if (c->k == K::Std && (c->s == "logicalAnd" || c->s == "logicalOr") && n->v.size() == 2 && n->v[0]->k != K::NamedArg) {
				/* && and || short-circuit on a Bool known when building: the other side is not built (round 76) */
				Value l = eval(n->v[0], env);
				if (l.t == Value::Boolw && l.b == (c->s == "logicalOr")) return l;
				Value r = eval(n->v[1], env);
				if (l.t == Value::Boolw && r.t == Value::Boolw) return r;
				Args a; a.pos = { l, r };
				return builtin(n, c->s, a);
			}
			if (c->k == K::Std) { if (!std_value(c->s, f)) fail("build", c, "the standard library has no '" + c->s + "'"); }
			else f = eval(c, env);
			if (f.t == Value::DType) {   /* f32(x): a conversion */
				Args a = args(n, env, n->v);
				only(n, dt_short(f.dt), a, 1, 1, {});
				return convert(n, a.pos[0], f.dt);
			}
			if (f.t != Value::Fn) {
				if (c->k == K::Name && c->decl)   /* (a variable hides the function of that name: round 77) */
					need("build", c, c, c->s + "()", "a function", f, "the variable declared at " + std::to_string(c->decl->line) + ":" + std::to_string(c->decl->col) + " hides " + c->s + (is_builtin(c->s) || m.std_func(c->s) ? " (std." + c->s + "(...) still calls the standard library's)" : ""));
				fail("build", n, std::string("cannot call ") + kind_name(f));
			}
			if (opt.pushdown && !f.fn->builtin.empty() && reading_forms().count(f.fn->builtin) && !n->v.empty() && n->v[0]->k != K::NamedArg && could_be_lazy(n->v[0], env)) {
				Value x = eval_lazy(n->v[0], env);
				std::vector<Node *> rest(n->v.begin() + 1, n->v.end());
				Args a = args(n, env, rest, &x);
				if (x.t == Value::Later) {
					Value r;
					if (read_part(n, f.fn->builtin, a, r)) return r;
					a.pos[0] = force(x);
				}
				return call_value(n, f, a);
			}
			Args a = args(n, env, n->v);
			return call_value(n, f, a);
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
	Ref reshape(const Ref &e, const std::vector<int64_t> &s2)
	{
		sk_expr_info i; sk_expr_get_info(e.p, &i);   /* (round 94) to the shape it has: e itself (a backend's patterns read the operand, not a reshape of it) */
		bool same = i.ndim == (int)s2.size();
		for (int d = 0; same && d < i.ndim; d++) same = i.dims[d].value >= 0 && i.dims[d].value == s2[(size_t)d];
		if (same) return e;
		bld::Items it; for (int64_t d : s2) it.push_back(bld::Item(d)); return B->reshape(Opd(e), it);
	}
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
			/* (round 94) without loop axes the operands as they are: libskein's matmul broadcasts the leading axes itself, and a weight [in, out]
			 * read through its transpose stays a view a backend reads as it is (lifted to [1, in, out] it was copied at every run) */
			if (nb == 0) return B->matmul(o[0], o[1]);   /* (its activation's Q8_1 quantisation, under numerics llama.cpp/mixed/auto: libskein's when the graph is bound) */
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
		if (t.known && t.host && t.batch.empty() && t.n() <= 4096) {   /* (round 95) lowering, small values known when building stay known (x.shape.from(1) as a shape) */
			Ten h = t; h.sym = Ref(); h.buf = t.host;
			Ten r = take_axis(h, axis, pos);
			Ten q = to_sym(r); q.weak = t.weak; q.anykind = t.anykind; q.known = true; q.host = r.buf;
			return q;
		}
		size_t nb = t.batch.size();
		/* (round 94) positions in arithmetic progression (first, from, slice, last, step: views in the language) are a strided slice, not a
		 * gather of a constant index list: the backends' views and their fusions apply (a gather copies) */
		int64_t len = axis < t.shape.size() ? t.shape[axis] : -1, st = pos.size() > 1 ? pos[1] - pos[0] : 1;
		bool run = !pos.empty() && st > 0 && pos[0] >= 0 && len >= 0 && pos.back() < len;
		for (size_t i = 1; run && i < pos.size(); i++) run = pos[i] - pos[i - 1] == st;
		if (run) {
			std::vector<bld::Range> rs;
			for (size_t k = 0; k < nb + t.shape.size(); k++) {
				bld::Range r;
				if (k == nb + axis) { r.start = bld::Bound(pos[0]); r.stop = bld::Bound(pos.back() + 1); r.step = st; }
				rs.push_back(r);
			}
			return of_expr(B->slice(t.sym, rs), nb);
		}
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
			if (op.empty() || op == "=!") {   /* (=!: distinct positions already checked by the caller) */
				if (off.sym && op.empty()) {   /* distinct positions: checked when the program runs */
					Ref cnt = B->apply("scatter_add", { Opd(B->full({ bld::Item(Bt * N) }, Opd((int64_t)0), SK_INT64)), Opd(idx), Opd(B->full({ bld::Item(Bt * M) }, Opd((int64_t)1), SK_INT64)) }, { Builder::a_int("axis", 0) });
					add_check(at, of_expr(B->less(Opd((int64_t)1), Opd(cnt)), 0), Ten(), [](int64_t) { return std::string("x[...] = v selects one position twice: brackets outside a parallel foreach need distinct positions (duplicates combine only in a reduction in a parallel foreach: foreach (i as k) { x[k] += v; })"); });
				}
				nr = B->apply("set_rows", { Opd(rf), Opd(idx), Opd(vf) });
			} else if (root.dt == SK_BOOL && (op == "|" || op == "&")) {   /* (on Bools: | is max, & is min) */
				return scatter_into(at, root, off, val, op == "|" ? "max" : "min");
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
		n = user_at(n);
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
	/* the positions checked when the program runs; returned with the bad ones 0, so the take itself never reads outside (the check reports
	 * it: round 76, a backend's own take error came first) */
	/* an index that is a table of one loop's positions (Affine::table), every value inside [0, len) */
	static bool table_index(const Ten &idx, int64_t len)
	{
		const Ten::Affine &af = idx.affine;
		if (af.tloop < 0 || !idx.sym || !idx.shape.empty() || idx.mask || (size_t)af.tloop >= idx.batch.size() || idx.batch[(size_t)af.tloop] != (int64_t)af.table->size()) return false;
		for (size_t k = 0; k < idx.batch.size(); k++) if ((int)k != af.tloop && idx.batch[k] != 1) return false;
		for (int64_t v : *af.table) if (v < 0 || v >= len) return false;
		return true;
	}
	Ten check_positions(const Node *n, const Ten &idx, int64_t len)
	{
		Value iv = Value::tensor(idx);
		Value bad = binop(n, "||", prim2(n, "less", iv, Value::num_i(0)), not_(n, prim2(n, "less", iv, Value::num_i(len))));
		add_check(n, bad.ten, idx, [len](int64_t p) { return oob_msg(p, len); });
		Ten safe = prim(n, { bad, iv, Value::num_i(0) }, [&](std::vector<Opd> &o) { return B->where(o[0], o[2], o[1]); }).ten;
		safe.affine = idx.affine;
		return safe;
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
		case Value::Later: return a.lazy == b.lazy;
		case Value::Void: return true;
		case Value::Num: return a.isint == b.isint && (a.isint ? a.i == b.i : (a.d == b.d || (std::isnan(a.d) && std::isnan(b.d))));
		case Value::Boolw: return a.b == b.b;
		case Value::Tensor: return a.ten.sym ? a.ten.sym.p == b.ten.sym.p && a.ten.mask.p == b.ten.mask.p : a.ten.buf == b.ten.buf && a.ten.dt == b.ten.dt && a.ten.shape == b.ten.shape;
		case Value::Str: return a.str == b.str;
		case Value::DType: return a.dt == b.dt;
		case Value::Arr: case Value::Zip: case Value::Tiles:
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
	/* a branch of an if decided by the data that is not taken, built for its build errors: a scratch copy of the variables, its yields
	 * dropped (kept while probing an empty loop's yield shape), its run errors meaning nothing (lowered, they are checks under a condition
	 * that does not hold) */
	bool probing = false;
	void build_untaken(Node *b, Env &env)
	{
		if (!b) return;
		Env scratch = env;
		auto saved_seen = set_seen;
		auto saved_checks = checks;
		auto saved_unused = failed_unused;
		Collector drop;
		bool own = !probing && !collectors.empty();
		if (own) collectors.push_back(&drop);
		try {
			if (b->k == K::If) eval(b, scratch); else eval_block(b, scratch);
		} catch (Error &e) {
			if (own) collectors.pop_back();
			set_seen = saved_seen; checks = saved_checks; failed_unused = saved_unused;
			if (e.d.phase != "run") throw;
			return;
		}
		if (own) collectors.pop_back();
		set_seen = saved_seen; checks = saved_checks; failed_unused = saved_unused;
	}
	/* ---- ifs on loop positions (round 78): an if whose condition compares a batched loop's position with a value known when building holds
	 * on a range of that loop's positions; only those rows are built (the branch on the rows sliced out, then put back), the rest is not
	 * computed. FlashAttention's tiles past the query are skipped this way ---- */
	const Node *known_positions = nullptr;   /* the loop whose positions are known when building (run element by element) */
	int prunes = 0;                          /* (explain: ifs on positions built only on their rows) */
	std::vector<std::string> unroll_notes;   /* (explain: loops with state and an if on their position: unrolled or kept a scan, and why) */
	std::vector<std::string> kernel_notes;   /* (compiler round 1, explain: the loops formed into generated kernels, or why not) */
	/* the body has an if whose condition reads the loop's position (key) */
	static bool position_if(const Node *b, const std::string &key)
	{
		if (!b || key.empty()) return false;
		if (b->k == K::If && reads_name(b->x, key)) return true;
		for (const Node *c : { b->x, b->y, b->z }) if (c && c->k != K::Lambda && c->k != K::Func && position_if(c, key)) return true;
		for (const Node *c : b->v) if (position_if(c, key)) return true;
		return false;
	}
	static bool reads_name(const Node *e, const std::string &key)
	{
		if (!e) return false;
		if (e->k == K::Name && e->s == key) return true;
		for (const Node *c : { e->x, e->y, e->z }) if (reads_name(c, key)) return true;
		for (const Node *c : e->v) if (reads_name(c, key)) return true;
		return false;
	}
	/* the positions [lo, hi) of the batched loop axis A where the condition c (a comparison of an affine position and a known integer) holds */
	bool position_range(Node *cond, Env &env, size_t &A, int64_t &lo, int64_t &hi)
	{
		if (cond->k != K::Call || !cond->x || cond->x->k != K::Std || cond->v.size() != 2 || cond->v[0]->k == K::NamedArg || cond->v[1]->k == K::NamedArg) return false;
		const std::string &op = cond->x->s;
		if (op != "less" && op != "lessEqual" && op != "greater" && op != "greaterEqual" && op != "equal" && op != "notEqual") return false;
		Value a = eval(cond->v[0], env), b = eval(cond->v[1], env);
		auto known_int = [](const Value &v, int64_t &k) {
			if (v.t == Value::Num && v.isint) { k = v.i; return true; }
			if (v.t == Value::Tensor && v.ten.shape.empty() && is_int(v.ten.dt) && v.ten.batch.empty() && v.ten.known) {
				if (!v.ten.sym && v.ten.buf) { k = geti(v.ten, 0); return true; }
				if (v.ten.sym && v.ten.host) { Ten h = v.ten; h.buf = v.ten.host; k = geti(h, 0); return true; }
			}
			return false;
		};
		auto pos = [&](const Value &v) { return v.t == Value::Tensor && v.ten.sym && v.ten.affine.loop >= 0 && v.ten.affine.div == 1 && v.ten.affine.a != 0 && v.ten.shape.empty() && !v.ten.mask; };
		int64_t k = 0;
		bool left;
		const Value *p;
		if (pos(a) && known_int(b, k)) { left = true; p = &a; }
		else if (pos(b) && known_int(a, k)) { left = false; p = &b; }
		else return false;
		A = (size_t)p->ten.affine.loop;
		if (A >= loops.size()) return false;
		int64_t L = loops[A], ca = p->ten.affine.a, cb = p->ten.affine.b;
		lo = -1; hi = -1;
		for (int64_t q = 0; q < L; q++) {
			int64_t v = ca * q + cb, x = left ? v : k, y = left ? k : v;
			bool t = op == "less" ? x < y : op == "lessEqual" ? x <= y : op == "greater" ? x > y : op == "greaterEqual" ? x >= y : op == "equal" ? x == y : x != y;
			if (t) { if (lo < 0) lo = q; else if (hi >= 0) return false; }   /* (not one range: not handled) */
			else if (lo >= 0 && hi < 0) hi = q;
		}
		if (lo < 0) { lo = hi = 0; return true; }
		if (hi < 0) hi = L;
		return true;
	}
	/* v with its rows [lo, hi) of loop axis A (values that do not vary along it unchanged); false: a value it cannot slice */
	bool slice_rows(Value &v, size_t A, int64_t lo, int64_t hi, int64_t L)
	{
		if (v.t == Value::Tensor) {
			if (!v.ten.sym || v.ten.batch.size() <= A || v.ten.batch[A] == 1) return true;
			if (v.ten.mask || v.ten.batch[A] != L) return false;
			std::vector<bld::Range> rs(A + 1);
			rs[A].start = bld::Bound(lo); rs[A].stop = bld::Bound(hi);
			Ten t = of_expr(B->slice(v.ten.sym, rs), v.ten.batch.size(), v.ten.weak);
			t.anykind = v.ten.anykind;
			if (v.ten.affine.loop == (int)A) { t.affine = v.ten.affine; t.affine.b += t.affine.a * lo; }   /* (the position, on the rows from lo) */
			if (v.ten.affine.tloop == (int)A) { t.affine.tloop = (int)A; t.affine.table = std::make_shared<std::vector<int64_t>>(v.ten.affine.table->begin() + lo, v.ten.affine.table->begin() + hi); }
			v = Value::tensor(t);
			return true;
		}
		if (v.t == Value::Rec || v.t == Value::Arr || v.t == Value::Zip) {
			auto &src = v.t == Value::Rec ? *v.rec : std::vector<std::pair<std::string, Value>>();
			if (v.t == Value::Rec) {
				auto r = std::make_shared<std::vector<std::pair<std::string, Value>>>(src);
				for (auto &kv : *r) if (!slice_rows(kv.second, A, lo, hi, L)) return false;
				v.rec = r;
			} else {
				auto r = std::make_shared<std::vector<Value>>(*v.arr);
				for (Value &x : *r) if (!slice_rows(x, A, lo, hi, L)) return false;
				v.arr = r;
			}
			return true;
		}
		return true;
	}
	/* old (all L rows of axis A) with its rows [lo, hi) replaced by nv's; false: values that cannot be put together */
	bool merge_rows(const Value &old, const Value &nv, size_t A, int64_t lo, int64_t hi, int64_t L, Value &out)
	{
		if (old.t == Value::Rec && nv.t == Value::Rec) {
			if (old.rec->size() != nv.rec->size()) return false;
			auto r = std::make_shared<std::vector<std::pair<std::string, Value>>>();
			for (size_t k = 0; k < old.rec->size(); k++) {
				if ((*old.rec)[k].first != (*nv.rec)[k].first) return false;
				Value m;
				if (!merge_rows((*old.rec)[k].second, (*nv.rec)[k].second, A, lo, hi, L, m)) return false;
				r->push_back({ (*old.rec)[k].first, m });
			}
			out = old; out.rec = r;
			return true;
		}
		if ((old.t != Value::Tensor && !old.weak()) || (nv.t != Value::Tensor && !nv.weak())) { if (same(old, nv)) { out = old; return true; } return false; }
		Ten o = old.t == Value::Tensor ? to_sym(old.ten) : to_sym(materialise(old)), w = nv.t == Value::Tensor ? to_sym(nv.ten) : to_sym(materialise(nv));
		if (old.t != Value::Tensor) o.weak = true;   /* (a number: weak, as it was) */
		if (nv.t != Value::Tensor) w.weak = true;
		if (o.mask || w.mask) return false;
		if (w.dt != o.dt && o.weak && !w.weak) o = of_expr(B->cast(Opd(o.sym), w.dt), o.batch.size());
		else if (w.dt != o.dt) { if (!w.weak) return false; w = of_expr(B->cast(Opd(w.sym), o.dt), w.batch.size()); }
		if (w.shape != o.shape) return false;
		std::vector<int64_t> tb = batch_of(o.batch, w.batch);
		if (tb.size() <= A) tb.resize(A + 1, 1);
		std::vector<int64_t> to = tb, tw = tb;
		to[A] = L; tw[A] = hi - lo;
		Ref of = bcast(lifted(o, tb.size(), o.shape.size()), cat(to, o.shape));
		Ref wf = bcast(lifted(w, tb.size(), w.shape.size()), cat(tw, w.shape));
		std::vector<Ref> parts;
		auto piece = [&](int64_t a, int64_t b) { std::vector<bld::Range> rs(A + 1); rs[A].start = bld::Bound(a); rs[A].stop = bld::Bound(b); return B->slice(of, rs); };
		if (lo > 0) parts.push_back(piece(0, lo));
		parts.push_back(wf);
		if (hi < L) parts.push_back(piece(hi, L));
		Ten t = of_expr(parts.size() == 1 ? parts[0] : B->concat(parts, (int64_t)A), tb.size(), o.weak && w.weak);
		out = Value::tensor(t);
		return true;
	}
	static bool has_yield_or_scatter(const Node *b)
	{
		if (!b) return false;
		if (b->k == K::Yield || (b->k == K::Foreach && b->ref)) return true;
		if (b->k == K::Call && b->x && b->x->k == K::Std && b->x->s == "scatter" && b->x->decl) return true;
		for (const Node *c : { b->x, b->y, b->z }) if (has_yield_or_scatter(c)) return true;
		for (const Node *c : b->v) if (has_yield_or_scatter(c)) return true;
		return false;
	}
	/* the if n on the rows [lo, hi) of loop axis A only: true when done (its effects in env), false when it cannot (nothing changed) */
	bool if_rows(Node *n, Env &env, size_t A, int64_t lo, int64_t hi, Value &res)
	{
		int64_t L = loops[A];
		Node *body = n->y;
		if (lo == 0 && hi == L) { res = body->k == K::If ? eval(body, env) : eval_block(body, env); return true; }   /* (taken by every row) */
		if (lo >= hi) {   /* taken by none: the else, by every row */
			res = !n->z ? Value() : n->z->k == K::If ? eval(n->z, env) : eval_block(n->z, env);
			return true;
		}
		if (n->z || has_yield_or_scatter(body)) return false;
		auto snap = env.scopes;
		std::vector<std::map<std::string, Value>> sliced = env.scopes;
		for (auto &sc : sliced) for (auto &kv : sc) if (!slice_rows(kv.second, A, lo, hi, L)) return false;
		std::vector<Ten> spath = path;
		for (Ten &t : path) { Value pv = Value::tensor(t); if (!slice_rows(pv, A, lo, hi, L)) { path = spath; return false; } t = pv.ten; }
		std::vector<int64_t> sloops = loops;
		env.scopes = sliced;
		loops[A] = hi - lo;
		try { if (body->k == K::If) eval(body, env); else eval_block(body, env); }
		catch (...) { env.scopes = snap; loops = sloops; path = spath; throw; }
		loops = sloops; path = spath;
		auto after = env.scopes;
		env.scopes = snap;
		for (size_t s = 0; s < snap.size() && s < after.size(); s++)
			for (auto &kv : snap[s]) {
				auto it = after[s].find(kv.first);
				if (it == after[s].end() || same(it->second, sliced[s][kv.first])) continue;
				Value m;
				if (!merge_rows(kv.second, it->second, A, lo, hi, L, m)) { env.scopes = snap; return false; }
				env.scopes[s][kv.first] = m;
			}
		return true;
	}

	Value if_sym(Node *n, Env &env, const Value &c)
	{
		if (opt.prune) {   /* (an if on a loop's position: only the rows that take it are built) */
			size_t A; int64_t lo, hi;
			Value res;
			if (position_range(n->x, env, A, lo, hi) && if_rows(n, env, A, lo, hi, res)) { prunes++; return res; }
		}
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
		/* (if (e > s) { s = e; }: a NaN or a smaller e left s at the identity, so the largest of the contributions) */
		std::string o = op == "if>" || op == "if>=" ? "max" : op == "if<" || op == "if<=" ? "min" : op;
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
	/* the position of each element of a batched loop: 0, 1, 2 ...; (partial tiles) or the keys of the run the loop is built for */
	Value loop_key(int64_t N, size_t D, const std::vector<int64_t> *keys = nullptr)
	{
		std::vector<int64_t> s2(D, 1);
		s2.push_back(N);
		if (!keys) {
			Ten k = of_expr(reshape(constant(iota({ N })), s2), D + 1, true);
			k.affine.loop = (int)D;
			return Value::tensor(k);
		}
		Ten ks = make(SK_INT64, { N });
		memcpy(wdata(ks), keys->data(), (size_t)N * 8);
		Ten k = of_expr(reshape(constant(ks), s2), D + 1, true);
		const int64_t step = N > 1 ? (*keys)[1] - (*keys)[0] : 1;
		bool line = step > 0;
		for (int64_t i = 1; line && i < N; i++) if ((*keys)[(size_t)i] - (*keys)[(size_t)i - 1] != step) line = false;
		if (line) { k.affine.loop = (int)D; k.affine.a = step; k.affine.b = (*keys)[0]; }
		else { k.affine.tloop = (int)D; k.affine.table = std::make_shared<std::vector<int64_t>>(*keys); }
		return Value::tensor(k);
	}
	int source_dt(const Value &srcv)
	{
		if (srcv.t == Value::Tensor) return srcv.ten.dt;
		if (srcv.t == Value::Zip && !srcv.arr->empty() && (*srcv.arr)[0].t == Value::Tensor) return (*srcv.arr)[0].ten.dt;
		return SK_FLOAT64;
	}

	/* the yields of a loop: per statement k (in order) a value with the loop axis D (size N) or the loop axes of the scan, stacked into
	 * [.., N * k, element] (the element's yields next to each other); masks make it a selection whose length depends on the data */
	Value stack_loop(Node *n, const std::vector<Value> &ys, const std::vector<Ten> &masks, const std::vector<int64_t> &spread, size_t D, int64_t N, const Value &srcv,
	                 const std::vector<Node *> *ats = nullptr)
	{
		if (N == 0 || ys.empty()) return Value::tensor(to_sym(make(source_dt(srcv), { 0 })));
		bool recs = false;
		for (const Value &y : ys) if (y.t == Value::Rec) recs = true;
		if (recs) {   /* (round 79) records yielded: as interpreted, an array of records, the same fields each of one shape and dtype; each field
		               * stacked as a yield of its own, then a record per row (a loop not nested in another, no conditional yields) */
			for (size_t k = 0; k < ys.size(); k++) if (ys[k].t == Value::Tensor || ys[k].weak()) {
				size_t o = 0; while (o < ys.size() && (ys[o].t == Value::Tensor || ys[o].weak())) o++;
				yield_mismatch(n, ats, o, k, std::string(kind_name(ys[o])) + "\x01 and a tensor\x02 yielded into one foreach");
			}
			for (size_t k = 1; k < ys.size(); k++) {
				if (ys[k].t != ys[0].t) yield_mismatch(n, ats, 0, k, std::string(kind_name(ys[0])) + "\x01 and " + kind_name(ys[k]) + "\x02 yielded into one foreach");
				if (rec_shape(ys[k]) != rec_shape(ys[0])) yield_mismatch(n, ats, 0, k, "records of different fields or shapes, " + rec_shape(ys[0]) + "\x01 and " + rec_shape(ys[k]) + "\x02, yielded into one foreach");
			}
			bool masked = false;
			for (const Ten &m : masks) if (m.sym) masked = true;
			if (D > 0) not_lowered(n, "a loop over a tensor that yields a record, inside another loop");
			if (masked) not_lowered(n, "a loop over a tensor that yields a record conditionally (its length depends on the data)");
			std::vector<std::pair<std::string, Value>> cols;
			for (size_t f = 0; f < ys[0].rec->size(); f++) {
				std::vector<Value> fv;
				for (const Value &y : ys) {
					const Value &x = (*y.rec)[f].second;
					if (x.t != Value::Tensor && !x.weak()) not_lowered(n, std::string("a loop over a tensor that yields a record holding ") + kind_name(x));
					fv.push_back(x);
				}
				cols.push_back({ (*ys[0].rec)[f].first, stack_loop(n, fv, masks, spread, D, N, srcv, ats) });
			}
			int64_t rows = 0;
			for (size_t k = 0; k < ys.size(); k++) rows += N * (k < spread.size() && spread[k] ? spread[k] : 1);
			std::vector<Value> out;
			for (int64_t r = 0; r < rows; r++) {
				std::vector<std::pair<std::string, Value>> rec;
				for (auto &c : cols) { Args none; rec.push_back({ c.first, take(n, c.second, Value::num_i(r), none) }); }
				out.push_back(Value::record(rec));
			}
			return Value::array(out);
		}
		int dt = -1, weakk = 0;
		std::vector<int64_t> eshape;
		bool have = false;
		auto sp = [&](size_t k) { return k < spread.size() ? spread[k] : 0; };   /* (a statement loop's yields: [count, element]) */
		size_t first = 0;
		for (size_t k = 0; k < ys.size(); k++) {
			const Value &y = ys[k];
			if (y.t == Value::Tensor && !y.ten.weak) {
				if (dt >= 0 && y.ten.dt != dt) yield_mismatch(n, ats, first, k, std::string("yields of different dtypes, ") + dt_short(dt) + "\x01 and " + dt_short(y.ten.dt) + "\x02");
				std::vector<int64_t> es = sp(k) ? std::vector<int64_t>(y.ten.shape.begin() + 1, y.ten.shape.end()) : y.ten.shape;
				if (have && es != eshape) yield_mismatch(n, ats, first, k, "yields of different shapes, " + shape_str(eshape) + "\x01 and " + shape_str(es) + "\x02");
				if (!have) first = k;
				dt = y.ten.dt;
				eshape = es; have = true;
			} else if (y.t == Value::Tensor) weakk = std::max(weakk, y.ten.dt == SK_BOOL ? 1 : is_int(y.ten.dt) ? 2 : 3);
			else if (y.weak()) weakk = std::max(weakk, y.t == Value::Boolw ? 1 : y.isint ? 2 : 3);
			else not_lowered(n, std::string("a loop over a tensor that yields ") + kind_name(y));
		}
		if (dt < 0) dt = weakk == 1 ? SK_BOOL : weakk == 2 ? SK_INT64 : SK_FLOAT64;
		std::vector<int64_t> bt(D + 1, 1);
		for (size_t k = 0; k < D; k++) bt[k] = loops[k];
		bt[D] = N;
		std::vector<Ref> vals, mks;
		bool any_mask = false;
		int64_t per = 0;
		for (size_t k = 0; k < ys.size(); k++) {
			int64_t c = sp(k) ? sp(k) : 1;
			std::vector<int64_t> es = sp(k) ? cat({ c }, eshape) : eshape;
			Ten t = conform(n, ys[k], dt, es, "a yielded value");
			vals.push_back(reshape(bcast(lifted(t, D + 1, es.size()), cat(bt, es)), cat(cat(bt, { c }), eshape)));
			if (masks[k].sym) any_mask = true;
			per += c;
		}
		for (size_t k = 0; k < ys.size(); k++) {
			int64_t c = sp(k) ? sp(k) : 1;
			mks.push_back(masks[k].sym ? reshape(bcast(lifted(masks[k], D + 1, masks[k].shape.size()), cat(bt, sp(k) ? std::vector<int64_t>{ c } : std::vector<int64_t>{})), cat(bt, { c }))
			                           : B->full([&] { bld::Items it; for (int64_t d : cat(bt, { c })) it.push_back(bld::Item(d)); return it; }(), Opd(true), SK_BOOL));
		}
		std::vector<int64_t> out(bt.begin(), bt.begin() + (long)D);
		out.push_back(N * per);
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
		if (srcv.t == Value::Tensor && srcv.ten.affine.loop == -2 && el.t == Value::Tensor && el.ten.shape.empty()) el.ten.affine = { (int)D, srcv.ten.affine.a, srcv.ten.affine.b };   /* (foreach (a to b step c as i)) */
		Collector col;
		collectors.push_back(&col);
		loop_axis[n] = D;
		loops.push_back(N);
		env.scopes.emplace_back();
		Value written;
		try {
			std::map<std::string, int> tvars;
			if (!n->s2.empty()) env.scopes.back()[n->s2] = loop_key(N, D, keys_of(n));
			bind(n, nullptr, el, env, tvars, "the element");
			eval_block(n->y, env, false);
			if (by_ref) written = env.scopes.back()[n->s];
		} catch (...) {
			env.scopes.pop_back(); loops.pop_back(); collectors.pop_back(); loop_axis.erase(n); pending.erase(n);
			for (size_t i = 0; i < n->state.size(); i++) if (Value *v = env.find(n->state[i].name)) *v = initial[i];
			throw;
		}
		env.scopes.pop_back(); loops.pop_back(); collectors.pop_back(); loop_axis.erase(n);
		scatter_pending(n, env);
		for (size_t i = 0; i < n->state.size(); i++) {
			Value *v = env.find(n->state[i].name);
			if (!v) continue;
			Value c = *v;
			if (same(c, ident[i])) { *v = initial[i]; continue; }
			*v = combine_state(n, n->state[i].op, initial[i], reduce_loop(n, n->state[i].op, c, D, N));
		}
		if (by_ref) write_back(n, rp, ref_root, ref_off, written, D, env);
		if (n->passes) { pass_on(n, col, D, N, srcv); return Value(); }
		if (n->yields == 0) return Value();
		return stack_loop(n, col.plain, col.masks, col.spread, D, N, srcv, &col.ats);
	}

	/* the variables a body assigns (its targets' names; & sources) */
	void assigned(Node *x, std::set<std::string> &out)
	{
		if (!x || x->k == K::Lambda || x->k == K::Func) return;
		auto base = [&](Node *t) { while (t && (t->k == K::Field || t->k == K::Index || t->k == K::Method)) t = t->x; if (t && t->k == K::Name) out.insert(t->s); };
		if (x->k == K::Assign) base(x->x);
		if (x->k == K::Foreach && x->ref) base(x->w->x);
		assigned(x->x, out); assigned(x->y, out); assigned(x->z, out); assigned(x->w, out);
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
			return n->yields == 0 ? Value() : Value::tensor(to_sym(make(source_dt(srcv), { 0 })));
		}
		auto element_at = [&](int64_t i) {
			std::vector<Value> e;
			for (const Value &c : src.parts) { if (c.ten.mask) not_lowered(n->w->x, "a conditional yield as a foreach source"); e.push_back(Value::tensor(element_any(c.ten, i))); }
			return src.zip ? Value::array(e) : e[0];
		};
		/* iteration 0, as the interpreter runs it */
		Collector col0;
		collectors.push_back(&col0);
		env.scopes.emplace_back();
		Value w0;
		try {
			std::map<std::string, int> tvars;
			if (!n->s2.empty()) env.scopes.back()[n->s2] = Value::num_i(keys_of(n) ? (*keys_of(n))[0] : 0);
			bind(n, nullptr, element_at(0), env, tvars, "the element");
			eval_block(n->y, env, false);
			if (by_ref) w0 = env.scopes.back()[n->s];
		} catch (...) { env.scopes.pop_back(); collectors.pop_back(); throw; }
		env.scopes.pop_back(); collectors.pop_back();
		std::vector<Value> c0;
		for (const std::string &nm : carries) c0.push_back(*env.find(nm));
		/* per yield statement: its values over the iterations, and masks */
		size_t ny = col0.plain.size();
		std::vector<Ten> yv(ny), ym(ny);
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
			not_lowered(n, std::string("a loop over a tensor that yields ") + kind_name(v));
			(void)k;
		};
		for (size_t k = 0; k < ny; k++) { Ten t = y_type(k, col0.plain[k]); ydt[k] = t.dt; yshape[k] = t.shape; yv[k] = first_row(t); ym[k] = first_row(col0.masks[k].sym ? col0.masks[k] : bool_true()); }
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
				for (int64_t i = 1; i < N; i++) ((int64_t *)wdata(ks))[i - 1] = keys_of(n) ? (*keys_of(n))[(size_t)i] : i;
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
			if (col.plain.size() != ny) not_lowered(n, "a loop whose first iteration yields a different number of times than the others");
			for (const Ten &mk : col.masks) if (mk.sym) body_masked = true;
			auto as_type = [&](const Value &v, int dt, const std::vector<int64_t> &shape, const char *what) {
				Ten t = conform(n, v.weak() ? v : (v.t == Value::Tensor && v.ten.weak ? v : v), dt, shape, what);
				return full_batch(t);
			};
			for (size_t k = 0; k < ny; k++) {
				body.push_back(as_type(col.plain[k], ydt[k], yshape[k], "a yielded value"));
				body.push_back(full_batch(col.masks[k].sym ? col.masks[k] : bool_true()));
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
			if (by_ref) wv = rows_after(wv, res[q++]);
			for (Check ch : body_checks) { ch.bad = res[q++]; ch.val = res[q++]; checks.push_back(ch); }
		}
		/* the results: rows of [loops.., N, element] with the loop axis D */
		auto as_loop = [&](const Ten &t) { return of_expr(t.sym, D + 1); };
		if (by_ref) {
			Ten w = as_loop(wv);
			write_back(n, rp, ref_root, ref_off, Value::tensor(w), D, env);
		}
		if (n->yields == 0) return Value();
		Collector col;
		bool any_mask = body_masked;
		for (size_t k = 0; k < ny; k++) if (col0.masks[k].sym) any_mask = true;
		for (size_t k = 0; k < ny; k++) { col.plain.push_back(Value::tensor(as_loop(yv[k]))); col.masks.push_back(any_mask ? as_loop(ym[k]) : Ten()); col.spread.push_back(col0.spread[k]); col.ats.push_back(col0.ats[k]); }
		if (n->passes) { pass_on(n, col, D, N, srcv); return Value(); }
		return stack_loop(n, col.plain, col.masks, col.spread, D, N, srcv, &col.ats);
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
	std::vector<Decision> decided;   /* (round 95) the choices made when building (build_dims) */
	bool named_op(Node *at, const std::string &f, Env &env, Value &out)
	{
		auto get = [&](const char *n) -> const Value * { auto it = env.scopes.back().find(n); return it == env.scopes.back().end() ? nullptr : &it->second; };
		auto flt = [](const Value *v) { return v && v->t == Value::Tensor && !v->ten.mask && !v->ten.weak && (v->ten.dt == SK_FLOAT32 || v->ten.dt == SK_FLOAT64); };
		/* (round 94) a floating point tensor of any width: the named operations that compute half precision in Float32 and round once, as their definitions do */
		auto anyf = [](const Value *v) { return v && v->t == Value::Tensor && !v->ten.mask && !v->ten.weak && is_float(v->ten.dt); };
		auto plain = [](const Value *v) { return v->ten.batch.empty() && !v->ten.mask; };   /* no loop axes in front */
		auto boolv = [](const Value *v, bool &b) { if (!v || v->t != Value::Boolw) return false; b = v->b; return true; };
		auto num = [&](const Value *v, double &d) {
			if (v && v->t == Value::Tensor && v->ten.shape.empty() && v->ten.known && (v->ten.host || !v->ten.sym) && !v->ten.mask) {   /* (round 94) a 0-d tensor known when building: i64(trunc(d * factor)) */
				Ten h = v->ten; if (h.sym) h.buf = v->ten.host;
				d = is_float(h.dt) ? getd(h, 0) : (double)geti(h, 0);
				return true;
			}
			if (!v || v->t != Value::Num) return false;
			d = v->isint ? (double)v->i : v->d;
			return true;
		};
		const Value *x = get("x");
		double d = 0;
		if (f == "flatten" || f == "unflatten" || f == "reshape") {   /* (the C reshape; a shape it rejects: the definition, and its error) */
			const Value *v = f == "unflatten" ? get("v") : x, *s = get("shape");
			if (!v || v->t != Value::Tensor || v->ten.mask || (f != "flatten" && !s)) return false;
			Args ra;
			ra.pos = { *v, f == "flatten" ? Value::array({ Value::num_i(v->ten.n()) }) : *s };
			try { out = builtin(at, "reshape", ra); } catch (Error &) { return false; }
			return true;
		}
		if (f == "silu") {
			if (!flt(x)) return false;
			out = prim(at, { *x }, [&](std::vector<Opd> &o) { return B->apply("silu", { o[0] }); });
		} else if (f == "softmax") {
			if (!flt(x) || !num(get("axis"), d) || x->ten.shape.empty()) return false;
			int64_t ax = (int64_t)d, nd = (int64_t)x->ten.shape.size();
			if (ax < -nd || ax >= nd) return false;   /* (the definition's error) */
			out = prim(at, { *x }, [&](std::vector<Opd> &o) { return B->apply("softmax", { o[0] }, { Builder::a_int("axis", ax < 0 ? ax : ax + lb) }); }, false);
		} else if (f == "rmsNorm") {   /* (round 94: offset; a weight of another float dtype, x of any float dtype: rms_norm converts and rounds as the definition) */
			const Value *w = get("weight");
			bool off = false;
			if (!anyf(x) || !anyf(w) || !w->ten.batch.empty() || !num(get("eps"), d) || !boolv(get("offset"), off)) return false;
			if (w->ten.dt != x->ten.dt && !(x->ten.dt != SK_FLOAT64 && w->ten.dt != SK_FLOAT64)) return false;   /* (Float64 against another width: the definition) */
			/* (round 95: not elementwise: the weight as it is, not lifted to x's rank, so a backend reads the captured tensor (ggml folds 1 + w once)) */
			Value r = prim(at, { *x, *w }, [&](std::vector<Opd> &o) { return B->apply("rms_norm", { o[0], o[1] }, { Builder::a_float("eps", d), Builder::a_bool("offset", off) }); }, false);
			r.ten.dt = x->ten.dt;   /* (prim promotes the operands' dtypes; rms_norm's result is x's) */
			out = r;
		} else if (f == "linear4") {   /* (round 95) matmul_nbits: q and zeros UInt4 (the host's views of a compressed-tensors checkpoint), block k / g */
			const Value *q = get("q"), *sc = get("scales"), *z = get("zeros");
			if (!anyf(x) || !anyf(sc) || !q || !z || q->t != Value::Tensor || z->t != Value::Tensor || q->ten.dt != SK_UINT4 || z->ten.dt != SK_UINT4) return false;
			if (!x->ten.batch.empty() || !q->ten.batch.empty() || !z->ten.batch.empty() || !sc->ten.batch.empty() || q->ten.shape.size() != 2 || sc->ten.shape.size() != 2) return false;
			int64_t N = q->ten.shape[0], K = q->ten.shape[1], G = sc->ten.shape[1];
			if (!G || K % G || z->ten.shape != sc->ten.shape || sc->ten.shape[0] != N) return false;
			Ref xa = expr_of(to_sym(x->ten));
			if (x->ten.dt != SK_FLOAT32) xa = B->cast(Opd(xa), SK_FLOAT32);
			Ref r = B->apply("matmul_nbits", { Opd(xa), Opd(expr_of(q->ten)), Opd(expr_of(to_sym(sc->ten))), Opd(expr_of(z->ten)) },
				{ Builder::a_int("N", N), Builder::a_int("K", K), Builder::a_int("bits", 4), Builder::a_int("block_size", K / G) });
			out = Value::tensor(of_expr(r, 0));
		} else if (f == "softplus") {
			if (!anyf(x)) return false;
			out = prim(at, { *x }, [&](std::vector<Opd> &o) { return B->apply("softplus", { o[0] }); });
		} else if (f == "rope") {   /* (round 94: rotaryDim, positions with leading axes, half-precision x) */
			const Value *p = get("positions");
			double rdv = 0;
			if (!anyf(x) || !p || p->t != Value::Tensor || p->ten.weak || !is_int(p->ten.dt) || !p->ten.batch.empty() || p->ten.mask || !num(get("theta"), d) || !num(get("rotaryDim"), rdv)) return false;
			int64_t dd = x->ten.shape.empty() ? -1 : x->ten.shape.back(), rd = (int64_t)rdv;
			if (dd < 0 || rd <= 0 || rd > dd || rd % 2 || p->ten.shape.size() > x->ten.shape.size() - 1) return false;
			out = prim(at, { *x, *p }, [&](std::vector<Opd> &o) { return B->apply("rope", { o[0], o[1] }, { Builder::a_float("theta", d), Builder::a_int("rotary_dim", rd == dd ? 0 : rd) }); }, false);
			out.ten.dt = x->ten.dt;
		} else if (f == "ropeScaled") {   /* (archs round 12) rope with freq_factors [rotary_dim / 2] (Float32) and attn_factor */
			const Value *p = get("positions"), *ff = get("freqFactors");
			double rdv = 0, af = 1.0;
			if (!anyf(x) || !p || p->t != Value::Tensor || p->ten.weak || !is_int(p->ten.dt) || !p->ten.batch.empty() || p->ten.mask || !num(get("theta"), d) || !num(get("rotaryDim"), rdv) || !num(get("attnFactor"), af)) return false;
			int64_t dd = x->ten.shape.empty() ? -1 : x->ten.shape.back(), rd = (int64_t)rdv;
			if (dd < 0 || rd <= 0 || rd > dd || rd % 2 || p->ten.shape.size() > x->ten.shape.size() - 1) return false;
			if (!ff || ff->t != Value::Tensor || ff->ten.weak || ff->ten.mask || !ff->ten.batch.empty() || ff->ten.dt != SK_FLOAT32 || ff->ten.shape.size() != 1 || ff->ten.shape[0] != rd / 2) return false;
			out = prim(at, { *x, *p, *ff }, [&](std::vector<Opd> &o) { return B->apply("rope", { o[0], o[1], o[2] }, { Builder::a_float("theta", d), Builder::a_int("rotary_dim", rd == dd ? 0 : rd), Builder::a_float("attn_factor", af) }); }, false);
			out.ten.dt = x->ten.dt;
		} else if (f == "attentionSlots") {   /* (round 94) attention_kv over pools with its slots operand (cache_layout 1): q, k, v merged to [b, t, heads * d] */
			const Value *q = get("q"), *k = get("k"), *v = get("v"), *kp = get("kPool"), *vp = get("vPool"), *p = get("positions"), *sl = get("slots");
			if (!anyf(q) || !anyf(k) || !anyf(v) || !anyf(kp) || !anyf(vp)) return false;
			for (const Value *t : { q, k, v, kp, vp }) if (!plain(t) || t->ten.shape.size() != 4) return false;
			for (const Value *t : { p, sl }) if (!t || t->t != Value::Tensor || t->ten.weak || !is_int(t->ten.dt) || !plain(t) || t->ten.shape.size() != 1) return false;
			if (k->ten.dt != v->ten.dt || vp->ten.dt != kp->ten.dt) return false;
			int64_t b = q->ten.shape[0], t = q->ten.shape[1], hq = q->ten.shape[2], dd = q->ten.shape[3], hk = k->ten.shape[2], dv = v->ten.shape[3];
			if (dv != dd || kp->ten.shape[2] != hk || kp->ten.shape[3] != dd || vp->ten.shape != kp->ten.shape || hk <= 0 || hq % hk) return false;
			auto merged = [&](const Value *x, int64_t h) { return reshape(expr_of(x->ten), { b, t, h * dd }); };
			auto i64 = [&](const Value *x) { Ref e = expr_of(to_sym(x->ten)); return x->ten.dt == SK_INT64 ? e : B->cast(Opd(e), SK_INT64); };
			Ref kn = expr_of(k->ten), vn = expr_of(v->ten);
			if (k->ten.dt != kp->ten.dt) { kn = B->cast(Opd(kn), kp->ten.dt); vn = B->cast(Opd(vn), kp->ten.dt); }   /* (written in the pools' dtype, as the definition) */
			std::vector<Ref> r = B->apply_n("attention_kv", { Opd(merged(q, hq)), Opd(reshape(kn, { b, t, hk * dd })), Opd(reshape(vn, { b, t, hk * dd })), Opd(expr_of(kp->ten)), Opd(expr_of(vp->ten)),
			                                  Opd(i64(p)), Opd(i64(sl)) },
			                                { Builder::a_int("heads", hq), Builder::a_int("kv_heads", hk), Builder::a_int("cache_layout", 1) }, 3);
			out = Value::record({ { "out", Value::tensor(of_expr(reshape(r[0], { b, t, hq, dd }), 0)) }, { "k", Value::tensor(of_expr(r[1], 0)) }, { "v", Value::tensor(of_expr(r[2], 0)) } });
		} else if (f == "attentionFlat") {   /* (compiler 4, item 1+4) attention_kv over a flat token batch (varlen: starts after the slots), cache_layout 1 */
			const Value *q = get("q"), *k = get("k"), *v = get("v"), *kp = get("kPool"), *vp = get("vPool"), *p = get("positions"), *sl = get("slots"), *ss = get("starts");
			if (!anyf(q) || !anyf(k) || !anyf(v) || !anyf(kp) || !anyf(vp)) return false;
			for (const Value *t : { q, k, v, kp, vp }) if (!plain(t) || t->ten.shape.size() != 4) return false;
			for (const Value *t : { p, sl, ss }) if (!t || t->t != Value::Tensor || t->ten.weak || !is_int(t->ten.dt) || !plain(t) || t->ten.shape.size() != 1) return false;
			if (k->ten.dt != v->ten.dt || vp->ten.dt != kp->ten.dt || q->ten.shape[0] != 1) return false;
			int64_t n = q->ten.shape[1], hq = q->ten.shape[2], dd = q->ten.shape[3], hk = k->ten.shape[2], dv = v->ten.shape[3];
			if (dv != dd || kp->ten.shape[2] != hk || kp->ten.shape[3] != dd || vp->ten.shape != kp->ten.shape || hk <= 0 || hq % hk) return false;
			if (p->ten.shape[0] != sl->ten.shape[0] || ss->ten.shape[0] != p->ten.shape[0] + 1) return false;
			auto i64 = [&](const Value *x) { Ref e = expr_of(to_sym(x->ten)); return x->ten.dt == SK_INT64 ? e : B->cast(Opd(e), SK_INT64); };
			Ref kn = expr_of(k->ten), vn = expr_of(v->ten);
			if (k->ten.dt != kp->ten.dt) { kn = B->cast(Opd(kn), kp->ten.dt); vn = B->cast(Opd(vn), kp->ten.dt); }   /* (written in the pools' dtype, as the definition) */
			std::vector<Ref> r = B->apply_n("attention_kv", { Opd(reshape(expr_of(q->ten), { 1, n, hq * dd })), Opd(reshape(kn, { 1, n, hk * dd })), Opd(reshape(vn, { 1, n, hk * dd })),
			                                  Opd(expr_of(kp->ten)), Opd(expr_of(vp->ten)), Opd(i64(p)), Opd(i64(sl)), Opd(i64(ss)) },
			                                { Builder::a_int("heads", hq), Builder::a_int("kv_heads", hk), Builder::a_int("cache_layout", 1), Builder::a_bool("varlen", true) }, 3);
			out = Value::record({ { "out", Value::tensor(of_expr(reshape(r[0], { 1, n, hq, dd }), 0)) }, { "k", Value::tensor(of_expr(r[1], 0)) }, { "v", Value::tensor(of_expr(r[2], 0)) } });
		} else if (f == "causalConv1dFlat") {   /* (compiler 4, item 1+4) causal_conv1d with starts: { y, state } */
			const Value *st = get("state"), *w = get("weight"), *ss = get("starts");
			bool act = false;
			if (!anyf(x) || !anyf(st) || !anyf(w) || !plain(x) || !plain(st) || !plain(w) || st->ten.dt != x->ten.dt || w->ten.dt != x->ten.dt || !boolv(get("silu"), act)) return false;
			if (!ss || ss->t != Value::Tensor || ss->ten.weak || !is_int(ss->ten.dt) || !plain(ss) || ss->ten.shape.size() != 1) return false;
			if (x->ten.shape.size() != 3 || st->ten.shape.size() != 3 || w->ten.shape.size() != 2 || x->ten.shape[0] != 1) return false;
			Ref sts = expr_of(to_sym(ss->ten));
			if (ss->ten.dt != SK_INT64) sts = B->cast(Opd(sts), SK_INT64);
			std::vector<Ref> r = B->apply_n("causal_conv1d", { Opd(expr_of(x->ten)), Opd(expr_of(st->ten)), Opd(expr_of(w->ten)), Opd(sts) }, { Builder::a_bool("silu", act) }, 2);
			out = Value::record({ { "y", Value::tensor(of_expr(r[0], 0)) }, { "state", Value::tensor(of_expr(r[1], 0)) } });
		} else if (f == "gatedDeltaRuleFlat") {   /* (compiler 4, item 1+4) gated_delta_rule with starts: { y, state } */
			const Value *q = get("q"), *k = get("k"), *v = get("v"), *g = get("g"), *bt = get("beta"), *st = get("state"), *ss = get("starts");
			bool l2 = true;
			if (!anyf(q) || !anyf(k) || !anyf(v) || !anyf(g) || !anyf(bt) || !anyf(st) || !num(get("scale"), d) || !boolv(get("l2"), l2)) return false;
			for (const Value *t : { q, k, v, g, bt, st }) if (!plain(t)) return false;
			if (!ss || ss->t != Value::Tensor || ss->ten.weak || !is_int(ss->ten.dt) || !plain(ss) || ss->ten.shape.size() != 1 || q->ten.shape.size() != 4 || q->ten.shape[0] != 1) return false;
			int c = q->ten.dt == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32;
			if (k->ten.dt != q->ten.dt || v->ten.dt != q->ten.dt || !(st->ten.dt == c || (c == SK_FLOAT32 && st->ten.dt == SK_FLOAT16))) return false;
			Ref sts = expr_of(to_sym(ss->ten));
			if (ss->ten.dt != SK_INT64) sts = B->cast(Opd(sts), SK_INT64);
			std::vector<Ref> r = B->apply_n("gated_delta_rule", { Opd(expr_of(q->ten)), Opd(expr_of(k->ten)), Opd(expr_of(v->ten)), Opd(expr_of(g->ten)), Opd(expr_of(bt->ten)), Opd(expr_of(st->ten)), Opd(sts) },
			                                { Builder::a_float("scale", d), Builder::a_bool("l2", l2) }, 2);
			Ref y = r[0];
			if (bld::Info(y).i.dtype != c) y = B->cast(Opd(y), c);   /* (the definition's y is in the compute dtype) */
			out = Value::record({ { "y", Value::tensor(of_expr(y, 0)) }, { "state", Value::tensor(of_expr(r[1], 0)) } });
		} else if (f == "causalConv1d") {   /* (round 94) causal_conv1d: { y, state } */
			const Value *st = get("state"), *w = get("weight");
			bool act = false;
			if (!anyf(x) || !anyf(st) || !anyf(w) || !plain(x) || !plain(st) || !plain(w) || st->ten.dt != x->ten.dt || w->ten.dt != x->ten.dt || !boolv(get("silu"), act)) return false;
			if (x->ten.shape.size() != 3 || st->ten.shape.size() != 3 || w->ten.shape.size() != 2) return false;
			std::vector<Ref> r = B->apply_n("causal_conv1d", { Opd(expr_of(x->ten)), Opd(expr_of(st->ten)), Opd(expr_of(w->ten)) }, { Builder::a_bool("silu", act) }, 2);
			out = Value::record({ { "y", Value::tensor(of_expr(r[0], 0)) }, { "state", Value::tensor(of_expr(r[1], 0)) } });
		} else if (f == "gatedDeltaRule") {   /* (round 94) gated_delta_rule: { y, state } */
			const Value *q = get("q"), *k = get("k"), *v = get("v"), *g = get("g"), *bt = get("beta"), *st = get("state");
			bool l2 = true;
			if (!anyf(q) || !anyf(k) || !anyf(v) || !anyf(g) || !anyf(bt) || !anyf(st) || !num(get("scale"), d) || !boolv(get("l2"), l2)) return false;
			for (const Value *t : { q, k, v, g, bt, st }) if (!plain(t)) return false;
			int c = q->ten.dt == SK_FLOAT64 ? SK_FLOAT64 : SK_FLOAT32;
			if (k->ten.dt != q->ten.dt || v->ten.dt != q->ten.dt || !(st->ten.dt == c || (c == SK_FLOAT32 && st->ten.dt == SK_FLOAT16))) return false;
			std::vector<Ref> r = B->apply_n("gated_delta_rule", { Opd(expr_of(q->ten)), Opd(expr_of(k->ten)), Opd(expr_of(v->ten)), Opd(expr_of(g->ten)), Opd(expr_of(bt->ten)), Opd(expr_of(st->ten)) },
			                                { Builder::a_float("scale", d), Builder::a_bool("l2", l2) }, 2);
			Ref y = r[0];
			if (bld::Info(y).i.dtype != c) y = B->cast(Opd(y), c);   /* (the definition's y is in the compute dtype) */
			out = Value::record({ { "y", Value::tensor(of_expr(y, 0)) }, { "state", Value::tensor(of_expr(r[1], 0)) } });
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
		std::set<std::string> unread;           /* inputs only unused values read: not the graph's, not bound */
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
		/* the inputs the outputs read (an input only an unused value read is not one of the graph's) */
		std::set<const sk_expr *> seen, reached;
		std::vector<const sk_expr *> todo;
		for (const Ref &r : exprs) todo.push_back(r.p);
		while (!todo.empty()) {
			const sk_expr *e = todo.back(); todo.pop_back();
			if (!seen.insert(e).second) continue;
			reached.insert(e);
			sk_expr_info info; sk_expr_get_info(e, &info);
			for (size_t k = 0; k < info.noperands; k++) { sk_operand v; if (sk_expr_operand(e, k, &v) == SK_OK && v.kind == SK_OPERAND_EXPR) todo.push_back(v.u.expr); }
		}
		std::vector<sk_expr *> ins;
		L.unread.clear();
		for (const Ref &r : inputs) {
			if (reached.count(r.p)) { ins.push_back(r.p); continue; }
			sk_expr_info info; sk_expr_get_info(r.p, &info);
			L.unread.insert(info.name ? info.name : "");
		}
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
			if (L.unread.count(h.first)) continue;   /* (read only by unused values) */
			held.push_back(host_dl(h.second));
			sk_binding b; memset(&b, 0, sizeof b);
			b.name = h.first.c_str(); b.value.kind = SK_OPERAND_TENSOR; b.value.u.tensor = held.back();
			binds.push_back(b);
		}
		/* the states: a run without the input reads the kept value and writes the output into it (in place); with the input (the first run, or
		 * a new value from the host), the output becomes the kept value. Either way it is not returned */
		std::vector<DLManagedTensorVersioned *> into(L.names.size(), nullptr);
		std::vector<bool> is_state(L.names.size(), false);
		std::vector<bool> from_host(L.names.size(), false);   /* (a state given from the host this run) */
		bool any_into = false;
		for (const std::string &s : opt.states) {
			size_t k = 0;
			while (k < L.nout && L.names[k] != s) k++;
			if (k == L.nout) fail("run", at, "the state '" + s + "' is not an output of the script");
			is_state[k] = true;
			bool given = false;
			for (auto &h : host) if (h.first == s) given = true;
			if (given) { from_host[k] = true; continue; }
			auto it = kept.find(s);
			if (it == kept.end() || !it->second->t) fail("run", at, "the state '" + s + "' has no value yet: give it as an input in the first run");
			sk_binding b; memset(&b, 0, sizeof b);
			b.name = s.c_str(); b.value.kind = SK_OPERAND_TENSOR; b.value.u.tensor = it->second->t;
			binds.push_back(b);
			into[k] = it->second->t;
			any_into = true;
		}
		std::vector<const char *> onames;
		for (const std::string &nm : L.names) onames.push_back(nm.c_str());
		sk_run_options ro;
		memset(&ro, 0, sizeof ro);
		ro.struct_size = sizeof ro; ro.outputs = onames.data(); ro.noutputs = onames.size(); ro.async_min_ns = -1;
		if (any_into) { ro.into = into.data(); ro.ninto = into.size(); }
		const sk_run_options *rop = opt.states.empty() ? nullptr : &ro;
		std::vector<DLManagedTensorVersioned *> res(L.names.size(), nullptr);
		/* explain=true: which standard-library calls became named operations, and the operations of each stage of the placement */
		auto explain = [&](sk_graph *gx) {
			if (!opt.explain) return;
			std::string msg = "lowered onto " + opt.lower + "; the standard library's calls that became libskein's named operations:";
			if (named_used.empty()) msg += " none";
			for (auto &kv : named_used) msg += " " + kv.first + " " + std::to_string(kv.second);
			msg += "; brackets in batched loops: " + std::to_string(affine_slices) + " strided slices (affine indices), " + std::to_string(gathers) + " gathers";
			msg += "; reading part of a foreach's result:";
			if (pushed.empty()) msg += " none";
			for (size_t k = 0; k < pushed.size(); k++) msg += (k ? ", " : " ") + pushed[k];
			msg += "; ifs on a loop's position built only on their rows: " + std::to_string(prunes);
			for (size_t k = 0; k < unroll_notes.size(); k++) msg += (k ? ", " : "; loops run element by element or kept one scan: ") + unroll_notes[k];
			for (size_t k = 0; k < kernel_notes.size(); k++) msg += (k ? "; " : "; generated kernels: ") + kernel_notes[k];
			if (!opt.states.empty()) {
				msg += "; states kept on the device:";
				for (size_t k = 0; k < L.nout; k++) if (is_state[k]) msg += " " + L.names[k] + (into[k] ? " (read there, written into it in place)" : " (from the host this run, kept there after)");
			}
			char *pj = nullptr;
			if (sk_graph_placement(gx, binds.data(), binds.size(), &pj) == SK_OK && pj) {
				tf::Json j;
				if (j.parse(pj)) {
					for (skj *m = j.v->child; m; m = m->next) {
						if (opt.kernels && m->key && !strcmp(m->key, "ran"))   /* (compiler round 1) the generated kernels of the stages that ran: as code, or why not */
							for (skj *st = m->child; st; st = st->next) {
								std::string tg;
								for (skj *f = st->child; f; f = f->next) if (f->key && !strcmp(f->key, "target") && f->str) tg = f->str;
								for (skj *f = st->child; f; f = f->next)
									if (f->key && !strcmp(f->key, "named"))
										for (skj *o = f->child; o; o = o->next) if (o->str && !strncmp(o->str, "generated kernel", 16)) msg += "; on " + tg + ": " + o->str;
							}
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
			if ((msg.find("; stage ") == std::string::npos || (opt.kernels && !kernel_notes.empty())) && sk_graph_stats(gx, &sj) == SK_OK && sj)
				msg += std::string("; the plans: ") + sj;   /* (compiler round 1: with generated kernels, the plans too: their gen_kernels say which ran as code) */
			sk_free_string(sj);
			Diag d = diag_at(at, "run", msg);
			d.severity = "info";
			notes.push_back(d);
		};
		sk_status st;
		if (L.gp) st = sk_run_sync(L.gp, binds.data(), binds.size(), rop, res.data(), res.size());
		else {   /* the first run: the target alone, or, when it can't run the graph, over it and the host */
			bool ok = on(false, &L.gp);
			st = ok ? sk_run_sync(L.gp, binds.data(), binds.size(), rop, res.data(), res.size()) : SK_E_VALUE;
			if (st != SK_OK && opt.lower != "reference" && opt.lower != "pjrt" && strstr(sk_last_error()->message ? sk_last_error()->message : "", "cannot run this graph")) {
				std::string why = sk_last_error()->message;
				size_t a = why.find("cannot run this graph: "), b2 = why.find(". To run it anyway");
				why = a == std::string::npos ? why : why.substr(a + 23, b2 == std::string::npos ? std::string::npos : b2 - a - 23);
				if (L.gp) sk_graph_release(L.gp);
				L.gp = nullptr;
				ok = on(true, &L.gp);
				L.split = true;
				st = ok ? sk_run_sync(L.gp, binds.data(), binds.size(), rop, res.data(), res.size()) : SK_E_VALUE;
				Diag d = diag_at(at, "run", "the lowered program ran partly on reference:cpu: " + opt.lower + " cannot run " + why);
				d.severity = "warning";
				notes.push_back(d);
			}
			if (st == SK_OK) explain(L.gp);
			else if (L.gp) { sk_graph_release(L.gp); L.gp = nullptr; }
		}
		if (st != SK_OK) failed("the lowered program failed");
		std::vector<Ten> got;
		for (size_t k = 0; k < res.size(); k++) {
			DLManagedTensorVersioned *r = res[k];
			if (k < L.nout && is_state[k]) {   /* kept where it is */
				if (r && from_host[k] && (r->dl_tensor.device.device_type == kDLCPU || r->dl_tensor.device.device_type == kDLCUDAHost) && !L.split && opt.lower != "reference") {
					/* (round 86) a state given from the host that the run returned in host memory (an output that is its input, as `{ q: q }`): moved
					 * to the target's memory, where it is kept; else every run uploaded it again (kflash: q, k and v, 12.6 MB a run) */
					DLManagedTensorVersioned *d = nullptr;
					if (sk_transfer(ctx, r, opt.lower.c_str(), &d) == SK_OK && d && d->dl_tensor.device.device_type != kDLCPU) { if (r->deleter) r->deleter(r); r = d; }
					else { if (d && d->deleter) d->deleter(d); sk::clear_error(); }   /* (a target in host memory: kept as it is) */
				}
				if (r && from_host[k] && (r->dl_tensor.device.device_type == kDLCPU || r->dl_tensor.device.device_type == kDLCUDAHost) && dl_contiguous(r->dl_tensor)) {
					/* (round 87) kept in host memory: a copy of its own. The result of `{ q: q }` is the run's input, whose memory (`held`) goes when the run
					 * ends: the next run read freed memory (lower=reference: a segmentation fault from 16384 keys of 8 heads on; ggml-cuda before round
					 * 86 moved the state: cuMemcpyHtoDAsync in Xfer::set; smaller: stale values) */
					const DLTensor &t = r->dl_tensor;
					DLHold *x = new DLHold;
					memset(&x->t, 0, sizeof x->t);
					x->shape.assign(t.shape, t.shape + t.ndim);
					size_t n = (size_t)((t.dtype.bits * t.dtype.lanes + 7) / 8);
					for (int a = 0; a < t.ndim; a++) n *= (size_t)t.shape[a];
					x->data.assign((const uint8_t *)t.data + t.byte_offset, (const uint8_t *)t.data + t.byte_offset + n);
					if (x->data.empty()) x->data.resize(1);
					x->t.version.major = DLPACK_MAJOR_VERSION; x->t.version.minor = DLPACK_MINOR_VERSION;
					x->t.manager_ctx = x; x->t.deleter = dl_delete;
					x->t.dl_tensor.data = x->data.data();
					x->t.dl_tensor.device.device_type = kDLCPU;
					x->t.dl_tensor.ndim = t.ndim;
					x->t.dl_tensor.dtype = t.dtype;
					x->t.dl_tensor.shape = x->shape.empty() ? nullptr : x->shape.data();
					if (r->deleter) r->deleter(r);
					r = &x->t;
				}
				if (r) { auto x = std::make_shared<Held>(); x->t = r; res[k] = nullptr; auto it = kept.find(L.names[k]); if (it != kept.end()) std::swap(it->second->t, x->t); else kept[L.names[k]] = x; }
				if (opt.explain) {   /* (every run: where the state is kept, host memory or the device's) */
					auto it = kept.find(L.names[k]);
					bool hostmem = it != kept.end() && it->second->t && (it->second->t->dl_tensor.device.device_type == kDLCPU || it->second->t->dl_tensor.device.device_type == kDLCUDAHost);
					Diag d = diag_at(at, "run", "the state '" + L.names[k] + "' is kept in " + (hostmem ? "host memory" : "device memory"));
					d.severity = "info";
					notes.push_back(d);
				}
				got.push_back(Ten());
				continue;
			}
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
			if (is_state[k] || L.names[k].compare(0, 6, "#mask:") == 0) continue;
			HostTensor h; h.dtype = got[k].dt; h.shape = got[k].shape; h.data = *got[k].buf;
			if (k + 1 < L.nout && L.names[k + 1] == "#mask:" + L.names[k]) {   /* a filter's result: the rows where its mask holds, in order */
				const Ten &m = got[k + 1];
				int64_t rows = h.shape.empty() ? 0 : h.shape[0];
				size_t rb = rows ? h.data.size() / (size_t)rows : 0, q = 0;
				for (int64_t r = 0; r < rows && r < m.n(); r++) if (m.data()[r]) { memmove(h.data.data() + q * rb, h.data.data() + (size_t)r * rb, rb); q++; }
				h.data.resize(q * rb);
				h.shape[0] = (int64_t)q;
			}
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
		case Value::Tensor: {
			if (!v.ten.mask) { out.push_back({ name, v.ten }); return; }
			/* a filter as a result (round 77): its rows and the mask, an output of its own; the rows where it holds are compacted in order on
			 * the host after the run (the result's length depends on the data) */
			if (!v.ten.batch.empty()) not_lowered(at, "a conditional yield as a result inside a loop");
			Ten c = v.ten;
			c.mask = Ref();
			out.push_back({ name, c });
			out.push_back({ "#mask:" + name, of_expr(v.ten.mask, 0) });
			return;
		}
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

	const Node *argn(const Node *at, size_t k) { return at && at->k == K::Call && k < at->v.size() && at->v[k]->k != K::NamedArg ? at->v[k] : nullptr; }

	Value bind_value(Node *at, const std::string &name, const std::string &path)
	{
		auto bad = [&](const std::string &why) { fail("build", at, "the input '" + name + "' bound to " + path + ": " + why); };
		if (path.size() > 5 && path.compare(path.size() - 5, 5, ".json") == 0) bad("a JSON file is source, not an input: use \"" + path + "\" as " + name + "; in the program (round 76)");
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
		/* a record keyed by each tensor's literal name in the file; the dots mean nothing (round 80: no longer nested records by the dots) */
		std::vector<std::pair<std::string, Value>> r;
		for (size_t i = 0; i < n; i++) r.push_back({ outs[i].name, Value::tensor(vals[i]) });
		sk_graph_release(g);
		return Value::record(r);
	}

	/* (round 94) sk_lang_build: the script's value called with the caller's expressions (a plain argument: a tensor; arguments with a key: the
	 * fields of one record, a checkpoint's tensors by name) and its result's tensors returned as expressions of the caller's context, with the
	 * run checks the program carries (each a Bool expression that must be false everywhere, the value its message names, the message with
	 * "{value}" where that value goes) */
	Built build_script(const std::vector<BuildArg> &args)
	{
		File *f = m.main;
		Node *p = f->prog;
		Env env;
		env.file = f;
		env.scopes.emplace_back();
		for (Node *it : p->v) exec(it, env);
		if (!p->x) fail("build", p, "the script has no value (its last item is not an expression)");
		Value v = eval(p->x, env);
		if (v.t == Value::Fn && v.fn->def) {
			Args a;
			std::vector<std::pair<std::string, std::vector<std::pair<std::string, Value>>>> recs;
			for (const BuildArg &x : args) {
				Value t;
				if (x.expr) t = Value::tensor(of_expr(Ref::borrow(x.expr), 0));
				else {
					t.field = std::make_shared<Value::Field>();
					auto res = x.resolve; void *c = x.ctx; std::string nm = x.name, ky = x.key;
					t.field->make = [res, c, nm, ky]() { return res(c, nm.c_str(), ky.c_str()); };
				}
				if (x.key.empty()) { a.named.push_back({ x.name, t }); continue; }
				size_t k = 0;
				while (k < recs.size() && recs[k].first != x.name) k++;
				if (k == recs.size()) recs.push_back({ x.name, {} });
				recs[k].second.push_back({ x.key, t });
			}
			for (auto &r : recs) a.named.push_back({ r.first, Value::record(r.second) });
			v = call_value(p->x, v, a);
		} else if (!args.empty()) {
			fail("build", p->x, "arguments were given, but the script's value is " + std::string(kind_name(v)) + ", not a function of them");
		}
		std::vector<std::pair<std::string, Ten>> outs;
		flatten_sym(p->x, "", v, outs);
		Built b;
		for (auto &o : outs) b.outs.push_back({ o.first, expr_of(o.second) });
		for (Check &c : checks) {
			const int64_t mark = INT64_MIN;
			std::string msg = c.msg(mark), num = std::to_string(mark);
			size_t at = msg.find(num);
			if (at != std::string::npos) msg.replace(at, num.size(), "{value}");
			b.checks.push_back({ c.d, c.bad, c.val, msg });
		}
		if (opt.explain) {   /* (round 94) which standard-library calls became named operations, and the loops run element by element */
			Diag d;
			d.severity = "info"; d.phase = "build"; d.file = m.main->path;
			d.message = "built; the standard library's calls that became libskein's named operations:";
			if (named_used.empty()) d.message += " none";
			for (auto &kv : named_used) d.message += " " + kv.first + " " + std::to_string(kv.second);
			for (const std::string &u : unroll_notes) d.message += "; " + u;
			for (const std::string &u : kernel_notes) d.message += "; " + u;
			notes.push_back(d);
		}
		b.notes = notes;
		return b;
	}

	std::vector<std::pair<std::string, HostTensor>> script(const std::vector<std::pair<std::string, HostTensor>> &inputs)
	{
		File *f = m.main;
		Node *p = f->prog;
		Env env;
		env.file = f;
		env.scopes.emplace_back();
		for (Node *it : p->v) exec(it, env);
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
	if (inputs.size() > p.ins.size()) throw Error{ { "error", "run", p.m->main->path, 0, 0, "the program takes " + std::to_string(p.ins.size()) + " inputs, got " + std::to_string(inputs.size()) } };
	std::vector<std::pair<std::string, HostTensor>> in;
	for (auto &want : p.ins) {   /* (by name, in the order the program was compiled with; the same dtype and shape) */
		const HostTensor *h = nullptr;
		for (auto &x : inputs) if (x.first == want.first) h = &x.second;
		if (!h && std::find(p.I->opt.states.begin(), p.I->opt.states.end(), want.first) != p.I->opt.states.end()) continue;   /* (the kept value) */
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
void share_states(Program &to, Program &from)
{
	if (to.I->ctx != from.I->ctx) throw Error{ { "error", "run", "", 0, 0, "sk_lang_program_share_states(): both programs need states (state=<name>)" } };
	for (const std::string &s : to.I->opt.states) {
		auto it = from.I->kept.find(s);
		if (it != from.I->kept.end()) to.I->kept[s] = it->second;
	}
}
Built build(Module &m, sk_context *ctx, const std::vector<BuildArg> &args, const RunOptions &opt)
{
	if (!m.main || m.failed()) throw Error{ { "error", "load", m.main ? m.main->path : "", 0, 0, "the script did not load" } };
	RunOptions o = opt;
	if (o.lower.empty()) o.lower = "build";
	Interp I(m, o, ctx);
	Built b = I.build_script(args);
	b.decisions = std::move(I.decided);
	m.diags.insert(m.diags.end(), I.notes.begin(), I.notes.end());
	return b;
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
