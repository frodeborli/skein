// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang's checker: every load-phase error of LANGUAGE.md, found from the source text alone, in every function (used or not), and the
 * desugaring of every piece of syntax into its canonical form (LANGUAGE.md, "Syntax and its canonical forms"), so that the interpreter and
 * the lowering see only canonical forms.
 *
 *   - the language version (`skein 1;`) missing or unsupported;
 *   - names, in order: a name is usable only after its declaration (a named function also in its own body: build-time recursion, round 76;
 *     no mutual recursion); declared twice in one scope;
 *     used in a scope above a later declaration of it there (one meaning per name per scope); unknown; a reserved word; private names
 *     imported; a function's name assigned; a call of a name that a declaration that is not a function shadows;
 *   - assignments: to something that is not a variable, a field of one or brackets of one; to a loop variable without `&`; to the source
 *     of a `&` loop inside it; to an outer variable from a function or lambda;
 *   - foreach: state in a parallel loop that is neither a reduction (recognised from its shape: s op= e, s = s op e, s = maximum(s, e),
 *     s = maximum(s, e), if (e > s) { s = e; } ..., e not reading s and s read nowhere else in the loop) nor named in a merge rule; `sequential` that
 *     certainly has no effect; a loop without yield used as a value; yields that go nowhere; `yield` outside a foreach body; `&` on
 *     something that is not a variable or a view of one;
 *   - expressions: comparison chains; a predicate in brackets; an `if` without `else` used as a value; unknown dtypes in annotations;
 *     a named function's block body after `=>`.
 * It annotates names with their declarations and each foreach with what it yields, whether it passes its yields on, and its state. */
#include "lang.h"
#include <algorithm>
#include <cstring>
#include <functional>

namespace sk {
namespace lang {

static const std::set<std::string> &builtins()
{
	static const std::set<std::string> b = {
		/* element-wise */
		"exp", "log", "sqrt", "sin", "cos", "tanh", "erf", "sigmoid", "abs", "floor", "ceil", "round", "trunc", "isNan", "isInf", "fma",
		"maximum", "minimum", "intdiv", "where",
		/* the operators' canonical forms (LANGUAGE.md, "Syntax and its canonical forms") */
		"add", "subtract", "multiply", "divide", "fmod", "pow", "matmul", "equal", "notEqual", "less", "lessEqual", "greater", "greaterEqual",
		"bitwiseAnd", "bitwiseOr", "bitwiseXor", "leftShift", "rightShift", "logicalAnd", "logicalOr", "negative", "logicalNot", "bitwiseNot",
		/* reductions */
		"sum", "max", "min", "mean", "prod", "put", "argmax", "argmin",
		/* construction */
		"zeros", "zip", "bitcast", "#count", "equals", "assert", "topk", "has",
		/* selections and views (along an axis: the first by default) */
		"take", "scatter", "slice", "length", "transpose", "rows", "columns", "tiles", "first", "last", "from", "firstElement", "lastElement",
		"reverse", "step", "unsqueeze", "compress", "broadcastTo", "reshape", "permute", "concat",
		/* constants */
		"inf", "nan", "pi", "e", "?",
	};
	return b;
}

static const std::set<std::string> &dtype_names()
{
	static const std::set<std::string> d = { "bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "f32", "f64", "bf16" };
	return d;
}

bool is_dtype_name(const std::string &n) { return dtype_names().count(n) != 0; }
bool is_builtin(const std::string &n) { return builtins().count(n) != 0 || is_dtype_name(n); }
bool is_reserved(const std::string &n)
{
	static const std::set<std::string> r = { "let", "true", "false", "foreach", "yield", "if", "else", "use", "std",   /* (with a meaning) */
		"this", "interface", "is", "return", "match", "enum", "const", "null", "extends", "class", "struct", "new", "break", "continue", "for" };
	return r.count(n) != 0;
}

/* the edit distance of two names (did you mean) */
size_t edit_distance(const std::string &a, const std::string &b)
{
	std::vector<size_t> d(b.size() + 1);
	for (size_t j = 0; j <= b.size(); j++) d[j] = j;
	for (size_t i = 1; i <= a.size(); i++) {
		size_t prev = d[0]; d[0] = i;
		for (size_t j = 1; j <= b.size(); j++) { size_t t = d[j]; d[j] = std::min({ d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]) }); prev = t; }
	}
	return d[b.size()];
}

namespace {

const std::set<std::string> view_fns = { "rows", "columns", "tiles", "first", "last", "from", "reverse", "step", "slice", "take", "compress" };
/* the canonical forms of the operators */
const std::map<std::string, std::string> binary_fns = {
	{ "+", "add" }, { "-", "subtract" }, { "*", "multiply" }, { "/", "divide" }, { "%", "fmod" }, { "**", "pow" }, { "@", "matmul" },
	{ "==", "equal" }, { "!=", "notEqual" }, { "<", "less" }, { "<=", "lessEqual" }, { ">", "greater" }, { ">=", "greaterEqual" },
	{ "&", "bitwiseAnd" }, { "|", "bitwiseOr" }, { "^", "bitwiseXor" }, { "<<", "leftShift" }, { ">>", "rightShift" },
	{ "&&", "logicalAnd" }, { "||", "logicalOr" }, { "\\", "intdiv" },
};
const std::map<std::string, std::string> unary_fns = { { "-", "negative" }, { "!", "logicalNot" }, { "~", "bitwiseNot" } };
/* the reductions a state's assignment may be: the operator's canonical function -> the reduction */
const std::map<std::string, std::string> reduction_fns = {
	{ "add", "+" }, { "multiply", "*" }, { "bitwiseAnd", "&" }, { "bitwiseOr", "|" }, { "bitwiseXor", "^" },
	{ "maximum", "max" }, { "minimum", "min" },
};

struct Decl {
	enum Kind { Local, Param, LoopValue, LoopRef, LoopKey, Dim, Func, Import } kind;
	std::string name;
	Node *node;
	size_t depth;     /* the number of enclosing foreach loops where it is declared: outside loops[depth..] */
	int lambda;       /* the function nesting where it is declared */
	bool notfn;       /* certainly not a function (a number, a string, an array, a record, a loop's result, an operator's) */
};

struct Read { Node *at; Node *in_func; };   /* a read of a name not (yet) declared in a scope, and the named function being checked then */

struct Scope {
	std::map<std::string, Decl *> names;
	std::map<std::string, Decl *> wild;        /* names from wildcard imports (use "f.skein";): just outside the scope, shadowed by its own */
	std::map<std::string, Read> read_before;   /* names read in this scope before any declaration of them here */
};

struct Event { Decl *d; Node *at; std::string red; };   /* an assignment of a state variable, and the reduction its shape is ("": none) */

struct LoopInfo {
	Node *n;
	std::vector<Event> assigns;
	std::map<Decl *, int> reads;
	Decl *ref_root = nullptr;    /* the variable a & loop writes back to */
};

/* a loop nest: a foreach whose value is used and the statement loops inside it that pass their yields to it */
struct Nest {
	Node *root;
	bool orphan = false;          /* a statement loop with no loop around it: its yields would go nowhere */
	Node *level = nullptr;        /* the loop of the nest's first yield */
	Node *first_yield = nullptr;
	int kind = 0;
	std::vector<Node *> chain;    /* the loops of the nest around the code being checked, outermost first */
};

struct Checker {
	Module &m;
	File *f = nullptr;
	bool quiet_unknown = false;   /* a use of this file failed: unknown names would only repeat it */
	std::vector<std::unique_ptr<Decl>> decls;
	std::vector<Scope> scopes;
	std::vector<LoopInfo> loops;
	std::vector<std::unique_ptr<Nest>> nest_arena;
	std::vector<Nest *> nests;    /* the nest a yield belongs to; null: none (a function or lambda body, the script) */
	int lambda = 0;
	std::vector<Node *> funcs_checking;
	std::vector<std::pair<Node *, bool>> pending;  /* names read (true: called) and not found: unknown unless a later declaration explains them */

	explicit Checker(Module &mm) : m(mm) {}

	void err(Node *n, const std::string &msg, const char *sev = "error")
	{
		Diag d;
		d.severity = sev; d.phase = "load"; d.file = n && n->file ? n->file->path : f ? f->path : "";
		d.line = n ? n->line : 0; d.col = n ? n->col : 0; d.message = msg;
		m.diags.push_back(d);
	}
	static std::string at(const Node *n) { return std::to_string(n->line) + ":" + std::to_string(n->col); }
	/* an error in the one format: at [col, col + len) of line, that span underlined */
	void err_span(Node *n, int line, int col, int len, const std::string &msg, const char *sev = "error")
	{
		Diag d;
		d.severity = sev; d.phase = "load"; d.file = n && n->file ? n->file->path : f ? f->path : "";
		d.line = line; d.col = col; d.message = msg + underline(n ? n->file : nullptr, line, col, col + len);
		m.diags.push_back(d);
	}

	Node *mk(K k, const Node *at)
	{
		at->file->arena.emplace_back(new Node);
		Node *n = at->file->arena.back().get();
		n->k = k; n->file = at->file; n->line = at->line; n->col = at->col;
		return n;
	}
	Node *clone(const Node *x)
	{
		if (!x) return nullptr;
		x->file->arena.emplace_back(new Node(*x));
		Node *n = x->file->arena.back().get();
		n->x = clone(x->x); n->y = clone(x->y); n->z = clone(x->z); n->w = clone(x->w);
		for (Node *&c : n->v) c = clone(c);
		for (Node *&c : n->binds) c = clone(c);
		return n;
	}
	Node *std_ref(const std::string &name, const Node *at) { Node *s = mk(K::Std, at); s->s = name; return s; }
	/* n becomes the call std.fn(args) in place (its parents keep pointing at it) */
	void to_std_call(Node *n, const std::string &fn, std::vector<Node *> args)
	{
		Node *callee = std_ref(fn, n);
		n->k = K::Call; n->x = callee; n->y = nullptr; n->z = nullptr; n->v = std::move(args); n->s.clear();
	}

	/* ---- names ---- */

	/* a name of the standard library: a built-in, or one of std.skein's functions */
	bool in_std(const std::string &name) { return is_builtin(name) || (f != m.std && m.std_func(name)); }

	/* the declaration a name has here; a read (at) not found in a scope is remembered there */
	Decl *lookup(const std::string &name, Node *readat)
	{
		for (size_t i = scopes.size(); i-- > 0;) {
			auto it = scopes[i].names.find(name);
			if (it != scopes[i].names.end()) return it->second;
			auto w = scopes[i].wild.find(name);
			if (w != scopes[i].wild.end()) {
				if (readat && !scopes[i].read_before.count(name)) scopes[i].read_before[name] = { readat, funcs_checking.empty() ? nullptr : funcs_checking.back() };
				return w->second;
			}
			if (readat && !scopes[i].read_before.count(name)) scopes[i].read_before[name] = { readat, funcs_checking.empty() ? nullptr : funcs_checking.back() };
		}
		return nullptr;
	}

	Decl *declare(Node *at, const std::string &name, Decl::Kind kind, bool notfn = false)
	{
		if (name.empty()) return nullptr;
		if (is_reserved(name)) err(at, "'" + name + "' is a reserved word: choose another name");
		Scope &sc = scopes.back();
		auto here = sc.names.find(name);
		if (here != sc.names.end()) {
			err(at, "'" + name + "' is declared twice in one scope (first at " + Checker::at(here->second->node) + ")");
			return here->second;
		}
		auto rb = sc.read_before.find(name);
		if (rb != sc.read_before.end()) {
			const Read &r = rb->second;
			if (kind == Decl::Func)
				err(r.at, "'" + name + "' is used at " + Checker::at(r.at) + " before its declaration at " + Checker::at(at) + ": a function is usable only after its declaration (no hoisting, so no recursion)");
			else
				err(r.at, "'" + name + "' is used at " + Checker::at(r.at) + " above its declaration at " + Checker::at(at) + " in the same scope: a name has one meaning in a scope (declare it first, or use another name)");
			pending.erase(std::remove_if(pending.begin(), pending.end(), [&](const std::pair<Node *, bool> &p) { return p.first->s == name; }), pending.end());
			sc.read_before.erase(rb);
		}
		decls.emplace_back(new Decl{ kind, name, at, loops.size(), lambda, notfn });
		Decl *d = decls.back().get();
		sc.names[name] = d;
		return d;
	}

	void type(Node *t, bool declare_dims)
	{
		if (!t) return;
		if (!t->s.empty() && islower((unsigned char)t->s[0]) && !is_dtype_name(t->s) && t->s != "float" && t->s != "int")
			err(t, "unknown type '" + t->s + "': a lowercase type must be a dtype (bool, i8 .. i64, u8 .. u64, f16, f32, f64, bf16) or a family (float, int); a capitalised name is a type variable; no dtype at all means any");
		int dots = 0;
		for (const std::string &d : t->strs) {
			if (d == "...") { if (++dots == 2) err(t, "'...' may appear once in a shape"); continue; }
			if (d == "?" || isdigit((unsigned char)d[0])) continue;
			if (declare_dims && !lookup(d, nullptr)) declare(t, d, Decl::Dim, true);
		}
	}

	/* a binding: a name or a destructuring list */
	void bind(Node *n, Node *ty, Decl::Kind kind, bool notfn = false)
	{
		if (n->binds.empty()) { type(ty, true); declare(n, n->s, kind, notfn); return; }
		for (Node *b : n->binds) { type(b->y, true); declare(b, b->s, kind, notfn); }
	}

	void name_read(Node *n)
	{
		const std::string &nm = n->s;
		if (is_reserved(nm)) { err(n, "'" + nm + "' is a reserved word, not a name"); return; }
		if (Decl *d = lookup(nm, n)) {
			n->decl = d->node;
			for (size_t i = d->depth; i < loops.size(); i++) loops[i].reads[d]++;
			return;
		}
		n->decl = nullptr;
		if (in_std(nm)) return;
		if (!quiet_unknown) pending.push_back({ n, false });
	}

	/* ---- the shapes of reductions ---- */

	/* the standard-library function a callee names (std.f, or a name no declaration shadows), or "" */
	static std::string std_callee(const Node *c)
	{
		if (!c) return "";
		if (c->k == K::Std) return c->s;
		if (c->k == K::Name && !c->decl) return c->s;
		return "";
	}
	static bool is_var(const Node *x, const Decl *d) { return x && x->k == K::Name && x->decl == d->node && !x->paren; }
	static bool reads(const Node *x, const Decl *d)
	{
		if (!x) return false;
		if (x->k == K::Name && x->decl == d->node) return true;
		if (reads(x->x, d) || reads(x->y, d) || reads(x->z, d)) return true;
		for (const Node *c : x->v) if (reads(c, d)) return true;
		return false;
	}
	static bool same_expr(const Node *a, const Node *b)
	{
		if (!a || !b) return a == b;
		if (a->k != b->k || a->s != b->s || a->s2 != b->s2 || a->flag != b->flag || a->decl != b->decl || a->v.size() != b->v.size()) return false;
		if (a->k == K::Lambda || a->k == K::Foreach || a->k == K::Block) return false;
		if (!same_expr(a->x, b->x) || !same_expr(a->y, b->y) || !same_expr(a->z, b->z)) return false;
		for (size_t i = 0; i < a->v.size(); i++) if (!same_expr(a->v[i], b->v[i])) return false;
		return true;
	}
	/* s = std.op(s, e) / std.op(e, s) / maximum(s, e) ...: the reduction ("" if the value is not of that shape) */
	static std::string reduction_of(const Decl *d, const Node *value)
	{
		if (!value || value->k != K::Call || value->v.size() != 2) return "";
		auto r = reduction_fns.find(std_callee(value->x));
		if (r == reduction_fns.end()) return "";
		const Node *a = value->v[0], *b = value->v[1];
		if (a->k == K::NamedArg || b->k == K::NamedArg) return "";
		if (is_var(a, d) && !reads(b, d)) return r->second;
		if (is_var(b, d) && !reads(a, d)) return r->second;
		return "";
	}

	/* ---- assignments ---- */

	/* x[k] op= v, x[k] = x[k] op v (either order) and x[k] = maximum(x[k], v) (minimum): the reduction op ("+", "max" ...), the value v
	 * (null: another form) */
	Node *index_reduction(Node *n, std::string &op)
	{
		Node *t = n->x;
		std::string o = n->s.substr(0, n->s.size() - 1);
		static const std::set<std::string> comm = { "+", "*", "&", "|", "^" };
		if (!o.empty()) { if (!comm.count(o)) return nullptr; op = o; return n->y; }
		Node *y = n->y, *a = nullptr, *b = nullptr;
		if (y->k == K::Binary && !y->paren && comm.count(y->s)) { a = y->x; b = y->y; o = y->s; }
		else if (y->k == K::Call && y->v.size() == 2 && ((y->x->k == K::Std) || (y->x->k == K::Name && !lookup(y->x->s, nullptr)))
		         && (y->x->s == "maximum" || y->x->s == "minimum")) { a = y->v[0]; b = y->v[1]; o = y->x->s == "maximum" ? "max" : "min"; }
		if (a && b && a->k != K::NamedArg && b->k != K::NamedArg) {
			if (same_expr(a, t) && !same_expr(b, t)) { op = o; return b; }
			if (same_expr(b, t) && !same_expr(a, t)) { op = o; return a; }
		}
		op = "=";   /* x[k] = v: a write into position k; a position written twice is a run error (round 77) */
		return n->y;
	}

	/* inside a parallel foreach, x[k] op= v (and the shapes index_reduction knows) of a variable declared outside the loop is a reduction
	 * into position k: duplicates combine (x[k] = v: a position written twice is a run error). Its canonical form is x = std.scatter(x, k, v, "op") over every
	 * iteration's k and v, once after the loop; here it becomes the call std.scatter("x", k, v, "op") whose callee's decl is
	 * the loop after which the contributions are combined into x (the outermost of the parallel loops around it inside x's scope) */
	bool bracket_reduction(Node *n)
	{
		Node *t = n->x;
		if (t->k != K::Index || t->x->k != K::Name || t->x->paren || loops.empty()) return false;
		std::string op;
		Node *v = index_reduction(n, op);
		if (!v) return false;
		Decl *d = lookup(t->x->s, nullptr);
		if (!d || (d->kind != Decl::Local && d->kind != Decl::Param) || d->depth >= loops.size() || loops.back().n->flag) return false;
		size_t target = loops.size() - 1;
		while (target > d->depth && !loops[target - 1].n->flag) target--;
		Node *key = t->y;
		ex(key, true); ex(v, true);
		t->x->decl = d->node;
		assigned_decls.insert(d->node);
		Node *callee = mk(K::Std, n); callee->s = "scatter"; callee->decl = loops[target].n;
		Node *nm = mk(K::String, t->x); nm->s = t->x->s;
		Node *o = mk(K::String, n); o->s = op;
		n->k = K::Call; n->x = callee; n->y = nullptr; n->z = nullptr; n->v = { nm, key, v, o }; n->s.clear();
		for (size_t i = d->depth; i < loops.size(); i++) {
			if (i >= target) { loops[i].assigns.push_back({ d, n, "[" + op }); loops[i].reads[d]++; }
			else loops[i].assigns.push_back({ d, n, "" });
		}
		return true;
	}

	/* x[i] = v is x = std.put(x, i, v) and x[i] op= v is x = std.put(x, i, std.op(x[i], v)) (outside a parallel loop's reduction: duplicate
	 * positions are put's run error); s op= e is s = std.op(s, e) (a field likewise) */
	void desugar_assign(Node *n)
	{
		std::string op = n->s.substr(0, n->s.size() - 1);   /* "+=" -> "+", "=" -> "" */
		Node *t = n->x;
		if (t->k == K::Index) {
			Node *v = n->y;
			if (!op.empty()) {
				auto fn = binary_fns.find(op);
				if (fn == binary_fns.end()) { err(n, "there is no operator " + op + "="); return; }
				v = mk(K::Call, n);
				v->x = std_ref(fn->second, n); v->v = { clone(t), n->y };
			}
			for (; t->k == K::Index; t = t->x) {   /* x[i][j] = v is x = std.put(x, i, std.put(x[i], j, v)) */
				Node *put = mk(K::Call, t->y);   /* (its errors at the index) */
				put->x = std_ref("put", t); put->v = { clone(t->x), t->y, v };
				v = put;
			}
			n->x = t; n->y = v; n->s = "=";
			return;
		}
		if (op.empty()) return;
		auto fn = binary_fns.find(op);
		if (fn == binary_fns.end()) return;
		Node *v = mk(K::Call, n);
		v->x = std_ref(fn->second, n); v->v = { clone(t), n->y };
		n->y = v; n->s = "=";
	}

	/* the base name of a target (field chains), or null with an error */
	Node *target_base(Node *t, bool &plain)
	{
		plain = t->k == K::Name;
		Node *x = t;
		while (x->k == K::Field) x = x->x;
		if (x->k != K::Name || x->paren) {
			err(t, "cannot assign to this expression: only a variable, a & binding, a field of one or brackets of one (x[i] = v) can be assigned");
			return nullptr;
		}
		return x;
	}

	/* a record's fields where the checker knows them (round 76): a record literal, a let of one (or of a known record's field), a known
	 * record's field; records have the fields of their literal, so x.f of another field is a load error (null: not known here) */
	Node *record_of(Node *e, int depth = 0)
	{
		if (!e || depth > 16) return nullptr;
		if (e->k == K::Record) return e;
		if (e->k == K::Name) {
			Decl *d = lookup(e->s, nullptr);
			if (!d || d->kind != Decl::Local || !d->node || d->node->k != K::Let || !d->node->binds.empty()) return nullptr;
			return record_of(d->node->x, depth + 1);
		}
		if (e->k == K::Field) {
			Node *r = record_of(e->x, depth + 1);
			if (r) for (Node *fi : r->v) if (fi->s == e->s) return record_of(fi->x, depth + 1);
		}
		return nullptr;
	}
	void field_known(Node *n, bool assigning)
	{
		Node *r = record_of(n->x);
		if (!r) return;
		std::string have;
		std::string best;
		size_t bd = SIZE_MAX, n_ = 0;
		for (Node *fi : r->v) {
			if (fi->s == n->s) {
				if (!assigning && fi->x && fi->x->k == K::Std && fi->x->s == "#null") field_err(n, fi->x->s2);   /* (a JSON null read) */
				return;
			}
			size_t e = edit_distance(n->s, fi->s);
			if (e < bd) { bd = e; best = fi->s; }
			if (n_++ < 6) have += (have.empty() ? "" : ", ") + fi->s; else if (n_ == 7) have += ", ...";
		}
		std::string hint = !best.empty() && bd < n->s.size() && bd <= std::max<size_t>(1, n->s.size() / 3) ? "did you mean '" + best + "'?" : "its fields: " + (have.empty() ? std::string("none") : have);
		std::string msg = "the record has no field '" + n->s + "' (" + hint + ")" + (assigning ? "; assignment does not add fields" : "");
		field_err(n, msg);
	}
	/* an error at a field read r.f or r["f"]: the field's name underlined */
	void field_err(Node *n, const std::string &msg)
	{
		bool br = n->s2 == "[]";
		int line, col;
		if (after_pos(n->x, br ? "[" : "." + n->s, line, col)) err_span(n, line, br ? col : col + 1, (int)n->s.size() + (br ? 4 : 0), msg);
		else err(n, msg);
	}

	void assign(Node *n)
	{
		if (bracket_reduction(n)) return;
		desugar_assign(n);
		ex(n->y, true);
		for (Node *t = n->x; t && (t->k == K::Field || t->k == K::Index); t = t->x) if (t->k == K::Field) { field_known(t, true); break; }
		bool plain;
		Node *b = target_base(n->x, plain);
		if (!b) return;
		if (is_reserved(b->s)) { err(b, "'" + b->s + "' is a reserved word, not a name"); return; }
		Decl *d = lookup(b->s, nullptr);
		if (!d) {
			if (in_std(b->s)) err(b, "cannot assign to '" + b->s + "': it is a standard-library name, not a variable (declare one with let)");
			else if (!quiet_unknown) err(b, "unknown name '" + b->s + "' (declare variables with let)");
			return;
		}
		b->decl = d->node;
		assigned_decls.insert(d->node);
		switch (d->kind) {
		case Decl::LoopValue:
			err(b, "cannot assign to the loop variable '" + b->s + "': it is a copy of the element; write `as &" + b->s + "` to write it back into the source");
			return;
		case Decl::LoopKey: err(b, "cannot assign to '" + b->s + "': it is the element's position"); return;
		case Decl::Dim: err(b, "cannot assign to '" + b->s + "': it is a dimension size"); return;
		case Decl::Func: case Decl::Import: err(b, "cannot assign to '" + b->s + "': it names a function (declared at " + at(d->node) + "), bound once"); return;
		default: break;
		}
		if (d->lambda < lambda) { err(b, "a function or lambda cannot assign '" + b->s + "', a variable outside it (it captured its value when it was made)"); return; }
		for (size_t i = 0; i < loops.size(); i++) {
			if (loops[i].ref_root == d) { err(b, "'" + b->s + "' is the source of the & loop at " + at(loops[i].n) + ": it is read-only inside that loop"); return; }
		}
		if (!plain) for (size_t i = d->depth; i < loops.size(); i++) loops[i].reads[d]++;   /* s.m = e: the rest of s is kept */
		std::string red = plain ? reduction_of(d, n->y) : "";
		for (size_t i = d->depth; i < loops.size(); i++) loops[i].assigns.push_back({ d, n, red });
	}

	/* if (e > s) { s = e; } (> >= < <=, either side): a reduction of s; marks the assignment's events */
	void if_reduction(Node *n)
	{
		if (n->z || !n->y || n->y->x || n->y->v.size() != 1) return;
		Node *st = n->y->v[0];
		Node *as = st->k == K::ExprStmt ? st->x : st;
		if (!as || as->k != K::Assign || as->s != "=" || as->x->k != K::Name || !as->x->decl) return;
		Node *c = n->x;
		std::string fn = c && c->k == K::Call ? std_callee(c->x) : "";
		static const std::map<std::string, std::pair<std::string, std::string>> forms = {   /* e op s, s op e */
			{ "greater", { "if>", "if<" } }, { "greaterEqual", { "if>=", "if<=" } }, { "less", { "if<", "if>" } }, { "lessEqual", { "if<=", "if>=" } },
		};
		auto fm = forms.find(fn);
		if (fm == forms.end() || c->v.size() != 2) return;
		Decl *d = nullptr;
		for (auto &dd : decls) if (dd->node == as->x->decl) d = dd.get();
		if (!d) return;
		const Node *e;
		std::string red;
		if (is_var(c->v[1], d)) { e = c->v[0]; red = fm->second.first; }
		else if (is_var(c->v[0], d)) { e = c->v[1]; red = fm->second.second; }
		else return;
		if (reads(e, d) || !same_expr(e, as->y)) return;
		for (LoopInfo &li : loops) for (Event &ev : li.assigns) if (ev.at == as) ev.red = red;
	}

	/* ---- foreach ---- */

	/* the variable a & source writes back to: names, fields and views (brackets, rows(), first() ...) only */
	Decl *ref_source(Node *s)
	{
		Node *x = s;
		for (;;) {
			if (x->k == K::Field) { x = x->x; continue; }
			if (x->k == K::Call && !x->v.empty() && x->v[0]->k != K::NamedArg && view_fns.count(std_callee(x->x))) { x = x->v[0]; continue; }
			break;
		}
		if (x->k != K::Name) {
			err(s, "& needs a variable or a view of one (brackets, rows(), columns(), tiles(), first(), last(), from(), slice(), a field) as the source: there is nothing to write back to");
			return nullptr;
		}
		Decl *d = lookup(x->s, nullptr);
		if (!d) return nullptr;   /* reported as unknown */
		assigned_decls.insert(d->node);
		if (d->kind == Decl::LoopValue || d->kind == Decl::LoopKey || d->kind == Decl::Dim || d->kind == Decl::Func || d->kind == Decl::Import) {
			err(x, "& writes back into '" + x->s + "', which is not a variable that can be assigned");
			return nullptr;
		}
		return d;
	}

	Nest *new_nest(Node *root, bool orphan)
	{
		nest_arena.emplace_back(new Nest);
		Nest *ns = nest_arena.back().get();
		ns->root = root; ns->orphan = orphan;
		return ns;
	}

	/* foreach (src as [k =>] [&]v) body is, after the checks, the one loop form the interpreter and the lowering see:
	 *     let #s = src;                                    (n->w: evaluated once, before the loop; for & also the place written back)
	 *     foreach (0 to std.#count(#s) - 1 as k) {         (n->x; k is "#i" without a key; #count is the length, an error for a 0-d tensor)
	 *         let v = #s[k];                               (n->z; v a name or a destructuring list; a zip's element is the array of its parts')
	 *         body                                         (n->y; with &, v is written back to #s's place at position k after it)
	 *     }
	 * The # names cannot be written in a program, so they never collide with the user's. */
	int hidden = 0;
	void desugar_foreach(Node *n)
	{
		std::string id = std::to_string(++hidden), sn = "#s" + id, kn = n->s2.empty() ? "#i" + id : n->s2;
		Node *let = mk(K::Let, n->x);
		let->s = sn; let->x = n->x;
		auto name = [&](const std::string &nm, Node *decl) { Node *r = mk(K::Name, n->x); r->s = nm; r->decl = decl; return r; };
		Node *cnt = mk(K::Call, n->x);
		cnt->x = std_ref("#count", n->x); cnt->v = { name(sn, let) };
		Node *one = mk(K::Number, n->x); one->s = "1";
		Node *hi = mk(K::Call, n->x); hi->x = std_ref("subtract", n->x); hi->v = { cnt, one };
		Node *zero = mk(K::Number, n->x); zero->s = "0";
		Node *to = mk(K::To, n->x); to->x = zero; to->y = hi; to->flag = true;   /* (positions: i64, not weak) */
		Node *el = mk(K::Let, n);
		el->s = n->s; el->binds = n->binds;
		Node *ix = mk(K::Call, n->x); ix->x = std_ref("take", n->x); ix->v = { name(sn, let), name(kn, n) };
		el->x = ix;
		n->w = let; n->x = to; n->z = el; n->s2 = kn;
	}

	void foreach(Node *n, bool used)
	{
		size_t errors_before = errors();   /* (a loop with errors of its own gets no warning about its effect) */
		ex(n->x, true);
		for (Node *r : n->v) {
			ex(r->x, true);
			Decl *d = lookup(r->s, nullptr);
			if (!d) { if (!quiet_unknown) err(r, "merge rule for '" + r->s + "', which is not a variable declared before the loop"); }
		}
		LoopInfo li;
		li.n = n;
		if (n->ref) {
			if (!n->binds.empty()) err(n, "& with a destructuring list is not specified (LANGUAGE.md): write back a whole element (as &x)");
			li.ref_root = ref_source(n->x);
		}
		/* the nest: a loop whose value is used starts one; a statement loop passes its yields to the enclosing loop's */
		Nest *outer = nests.empty() ? nullptr : nests.back();
		bool starts = used || !outer;
		Nest *ns = starts ? new_nest(n, !used) : outer;
		n->passes = !starts;
		ns->chain.push_back(n);
		nests.push_back(ns);
		loops.push_back(li);
		scopes.emplace_back();
		if (!n->s2.empty()) declare(n, n->s2, Decl::LoopKey, true);
		bind(n, nullptr, n->ref ? Decl::LoopRef : Decl::LoopValue);
		block(n->y, false);
		scopes.pop_back();
		LoopInfo info = loops.back();
		loops.pop_back();
		nests.pop_back();
		ns->chain.pop_back();

		/* the variables this loop changes (declared outside it) */
		std::vector<Decl *> changed;
		for (const Event &e : info.assigns) if (std::find(changed.begin(), changed.end(), e.d) == changed.end()) changed.push_back(e.d);
		std::string names;
		for (Decl *d : changed) names += (names.empty() ? "" : ", ") + d->name;
		if (info.ref_root) names += (names.empty() ? "" : ", ") + info.ref_root->name + " (&)";

		if (ns->root == n) {
			if (ns->kind == 0 && used)
				err(n, "this foreach is used as a value but yields nothing: it is a statement" + (names.empty() ? std::string() : " that changes " + names) + "; use it as one, or yield values");
			if (ns->orphan && ns->kind)
				err(ns->first_yield, "these yields go nowhere: the value of the foreach at " + at(n) + " is not used, and no foreach whose value is used encloses it (a statement foreach passes its yields to the enclosing one); use it as a value (let s = foreach ...) or remove the yields");
		}

		/* a statement foreach with no effect at all (round 77: a warning, never a failure): it yields nothing, changes nothing declared
		 * outside it, writes nothing back and asserts nothing */
		if (!used && n->yields == 0 && changed.empty() && !info.ref_root && !n->ref && !asserts(n->y) && errors() == errors_before)
			err_span(n, n->line, n->col, 7, "this foreach has no effect: it yields nothing and changes no variable declared outside it" +
				std::string(assigns(n->y) ? " (what it assigns is declared inside it)" : "") + "; remove it, or assign to a variable declared before it", "warning");

		/* its state */
		for (Node *r : n->v) {
			Decl *d = lookup(r->s, nullptr);
			if (d && std::find(changed.begin(), changed.end(), d) == changed.end())
				err(r, "merge rule for '" + r->s + "', which the loop does not assign");
		}
		bool all_bits = !changed.empty();
		for (Decl *d : changed) {
			bool merged = false;
			for (Node *r : n->v) if (r->s == d->name) merged = true;
			if (merged) { n->state.push_back({ d->name, "merge" }); all_bits = false; continue; }
			std::string red;
			bool reduction = true;
			const Event *first = nullptr;
			int count = 0;
			for (const Event &e : info.assigns) {
				if (e.d != d) continue;
				if (!first) first = &e;
				count++;
				if (e.red.empty() || (!red.empty() && red != e.red)) reduction = false;
				red = e.red;
			}
			auto rd = info.reads.find(d);
			if ((rd != info.reads.end() ? rd->second : 0) != count) reduction = false;
			if (!reduction) red.clear();
			if (red != "&" && red != "|" && red != "^") all_bits = false;
			if (reduction && red[0] == '[') continue;   /* (x[k] op= v: combined after the loop from its contributions, not state) */
			n->state.push_back({ d->name, red });
			if (reduction || n->flag) continue;
			{   /* (round 79) x[k] op= v with an op that does not combine in any order (-=, /=, ...): say so, not "make it a reduction" */
				Node *a = first->at;
				/* (x[k] op= v outside the combining ops is x = std.put(x, k, x[k] op v) by now) */
				const Node *y = a && a->k == K::Assign && a->s == "=" && a->x && a->x->k == K::Name ? a->y : nullptr;
				const Node *c = y && y->k == K::Call && y->x && y->x->k == K::Std && y->x->s == "put" && y->v.size() == 3 ? y->v[2] : nullptr;
				std::string o = !c ? "" : c->k == K::Binary ? c->s : c->k == K::Call && c->x && c->x->k == K::Std ? c->x->s : "";
				for (auto &f : binary_fns) if (c && c->k == K::Call && f.second == o) o = f.first;   /* (the operator of x[k] op= v) */
				if (!o.empty() && o.size() <= 2 && !isalpha((unsigned char)o[0])) {
					err(a, d->name + "[k] " + o + "= v (or " + d->name + "[k] = " + d->name + "[k] " + o + " v) in the parallel foreach at " + at(n) + ": " + o + " does not combine in any order, so the positions it "
						"writes would depend on the order of the elements; only + * & | ^ (and maximum, minimum) combine into positions (" +
						(o == "-" ? d->name + "[k] += -v" : o == "/" ? d->name + "[k] *= 1 / v" : std::string("a combining op")) + "), or mark the loop `foreach sequential`");
					continue;
				}
			}
			err(first->at, "'" + d->name + "' is state of the parallel foreach at " + at(n) + ": each element would depend on the one before; mark the loop `foreach sequential`, "
				"make '" + d->name + "' a reduction (" + d->name + " op= e or " + d->name + " = " + d->name + " op e with op one of + * & | ^, " + d->name + " = maximum(" + d->name + ", e), "
				"if (e > " + d->name + ") { " + d->name + " = e; }; e not reading it, and no other use of it in the loop), or add `merge (" + d->name + ": (a, b) => ...)`");
		}
		if (n->flag) {
			if (!n->v.empty()) err(n, "`sequential` has no effect on a loop with a merge rule: the rule already says how its parts combine (remove one of them)");
			else if (changed.empty()) err(n, "`sequential` has no effect here: this loop has no state, and its yields are always in source order (sequential is only about state); remove it");
			else if (all_bits) err(n, "`sequential` has no effect here: the loop's only state is reductions by & | ^, which the order cannot change; remove it");
		}
		if (n->concat && n->passes) err(n, "`concat` on a foreach statement: its yields go to the enclosing foreach, which decides how they are joined; write `concat` there, or use this foreach as a value");
		else if (n->concat && n->yields == 0 && errors() == errors_before) err(n, "`concat` has no effect here: this foreach yields nothing; remove it");
		n->pure = !n->passes && !n->ref && changed.empty();
		Node *only = nullptr;
		int ny = n->passes ? 0 : count_yields(n->y, only);
		n->one_yield = ny == 1 && only->y == nullptr && std::find(n->y->v.begin(), n->y->v.end(), only) != n->y->v.end();
		if (ny == 1 && only->y == nullptr) {   /* foreach (...) { if (c) { yield v; } }: a filter */
			Node *iff = n->y->v.size() == 1 && !n->y->x && n->y->v[0]->k == K::ExprStmt ? n->y->v[0]->x : n->y->v.empty() ? n->y->x : nullptr;
			n->filter = iff && iff->k == K::If && !iff->z && iff->y && iff->y->v.size() == 1 && iff->y->v[0] == only && !iff->y->x;
		}
		if (n->concat) n->one_yield = n->filter = false;   /* (row k of a concat's result is not element k's yield: never read in part) */
		desugar_foreach(n);
	}
	/* the yields that reach a loop from its body (not those of expression loops inside it, which are their own) */
	static int count_yields(const Node *x, Node *&only)
	{
		if (!x || x->k == K::Lambda || x->k == K::Func || (x->k == K::Foreach && !x->passes)) return 0;
		int c = 0;
		if (x->k == K::Yield) { only = (Node *)x; c = 1; }
		for (const Node *k : { x->x, x->y, x->z, x->w }) c += count_yields(k, only);
		for (const Node *k : x->v) c += count_yields(k, only);
		return c;
	}
	std::set<const Node *> assigned_decls;   /* variables some assignment, & loop or bracket reduction writes */
	/* ---- statements, blocks, expressions ---- */

	void block(Node *b, bool used)
	{
		if (!b) return;
		scopes.emplace_back();
		for (Node *s : b->v) stmt(s);
		if (b->x) ex(b->x, used);
		scopes.pop_back();
	}

	void use(Node *u)
	{
		File *g = f->used(u);
		if (!g) return;   /* (unreadable or a cycle: reported by the loader) */
		if (u->flag) {
			for (const std::string &nm : u->strs) {
				if (!nm.empty() && nm[0] == '_') { err(u, "'" + nm + "' is private to \"" + u->s + "\" (names starting with _ are not imported)"); continue; }
				auto it = g->funcs.find(nm);
				if (it == g->funcs.end()) { err(u, "\"" + u->s + "\" defines no function '" + nm + "'"); continue; }
				declare(u, nm, Decl::Import);
			}
		} else {
			for (auto &kv : g->funcs) {   /* (in the scope's wildcard layer: a declaration of the scope shadows them) */
				if (kv.first[0] == '_' || scopes.back().names.count(kv.first) || scopes.back().wild.count(kv.first)) continue;
				decls.emplace_back(new Decl{ Decl::Import, kv.first, u, loops.size(), lambda, false });
				scopes.back().wild[kv.first] = decls.back().get();
			}
		}
	}

	void stmt(Node *s)
	{
		switch (s->k) {
		case K::Let: {
			type(s->y, false);
			ex(s->x, true);
			Node *v = s->x;
			bool notfn = v && (v->k == K::Number || v->k == K::String || v->k == K::Bool || v->k == K::Array || v->k == K::Record || v->k == K::Foreach
				|| (v->k == K::Call && v->x && v->x->k == K::Std));
			if (s->binds.empty()) { type(s->y, true); declare(s, s->s, Decl::Local, notfn); }
			else for (Node *b : s->binds) { type(b->y, true); declare(b, b->s, Decl::Local); }
			break;
		}
		case K::Use: use(s); break;
		case K::Func: err(s, "named functions are declared at the top level; inside a block, let " + s->s + " = (...) => ... (a lambda)"); break;
		case K::Yield: {
			Nest *t = nests.empty() ? nullptr : nests.back();
			ex(s->x, true);
			if (!t) { err(s, "yield outside a foreach body"); break; }
			Node *here = t->chain.back();
			/* (yields at several levels of a nest interleave in program order; their one shape is checked when building) */
			if (!t->level) { t->level = here; t->kind = 1; t->first_yield = s; }
			for (Node *l : t->chain) l->yields = 1;
			break;
		}
		case K::ExprStmt: ex(s->x, false); break;
		default: ex(s, false); break;
		}
	}

	/* a function's or lambda's parameters and body, in a scope of its own; its yields are its own */
	void function_body(Node *n)
	{
		lambda++;
		scopes.emplace_back();
		nests.push_back(nullptr);
		for (Node *p : n->v) { if (p->z) ex(p->z, true); bind(p, p->y, Decl::Param); }   /* (a default sees the parameters before it) */
		ex(n->x, true);
		nests.pop_back();
		scopes.pop_back();
		lambda--;
	}

	size_t errors() const { size_t e = 0; for (const Diag &d : m.diags) if (d.severity == "error") e++; return e; }
	static bool assigns(const Node *x)
	{
		if (!x) return false;
		if (x->k == K::Assign) return true;
		for (const Node *c : { x->x, x->y, x->z }) if (assigns(c)) return true;
		for (const Node *c : x->v) if (assigns(c)) return true;
		return false;
	}
	static bool asserts(const Node *x)
	{
		if (!x) return false;
		if (x->k == K::Call && x->x && (x->x->k == K::Std || x->x->k == K::Name) && x->x->s == "assert") return true;
		for (const Node *c : { x->x, x->y, x->z }) if (asserts(c)) return true;
		for (const Node *c : x->v) if (asserts(c)) return true;
		return false;
	}
	static bool is_cmp(Node *n) { return n && n->k == K::Binary && (n->s == "<" || n->s == "<=" || n->s == ">" || n->s == ">=" || n->s == "==" || n->s == "!="); }

	void call(Node *n)
	{
		Node *c = n->x;
		if (c->k == K::Name) {
			if (is_reserved(c->s)) { err(c, "'" + c->s + "' is a reserved word, not a name"); return; }
			Decl *d = lookup(c->s, c);
			if (d) {
				c->decl = d->node;
				for (size_t i = d->depth; i < loops.size(); i++) loops[i].reads[d]++;
				if (d->notfn)   /* (a variable hides the function of that name, as a variable hides a variable: round 77) */
					err_span(c, c->line, c->col, (int)c->s.size(), c->s + " is not a function here: the variable declared at " + at(d->node) + " hides it" +
						(in_std(c->s) ? std::string(" (std." + c->s + "(...) still calls the standard library's)") : std::string()));
			} else if (!in_std(c->s)) {
				if (!quiet_unknown) pending.push_back({ c, true });
			}
		} else if (c->k == K::Std) {
			ex(c, true);
		} else ex(c, true);
		std::string sf = std_callee(c);
		for (Node *a : n->v) ex(a->k == K::NamedArg ? a->x : a, true);
		if (sf == "has" && n->v.size() == 2 && n->v[1]->k == K::String) {   /* has(r, "k") of a record the checker sees: a Bool when loading (true for a null key) */
			if (Node *r = record_of(n->v[0])) {
				bool found = false;
				for (Node *fi : r->v) if (fi->s == n->v[1]->s) found = true;
				n->k = K::Bool; n->flag = found; n->x = nullptr; n->v.clear();
				return;
			}
		}
		if (sf == "zeros") {   /* no Float32 default: the dtype is said */
			bool dt = false;
			for (Node *a : n->v) if (a->k == K::NamedArg && a->s == "dtype") dt = true;
			if (n->v.size() >= 2 && n->v[1]->k != K::NamedArg) dt = true;   /* (by position: zeros([3], f32)) */
			if (!dt) err(n, "zeros() needs its dtype: zeros(shape, f32) (there is no default; zerosLike(t) takes t's)");
		}
		if (sf == "put" && n->v.size() == 2)
			err(n, "put(x, i, v) writes v at i (x[i] = v); a reduction into positions is x[k] += v in a parallel foreach");
	}

	void ex(Node *n, bool used)
	{
		if (!n) return;
		switch (n->k) {
		case K::Number: case K::String: case K::Bool: break;
		case K::Name: name_read(n); break;
		case K::Std: if (n->s != "#null" && !in_std(n->s) && !m.std_func(n->s)) err(n, "the standard library has no '" + n->s + "'"); break;   /* (#null: a JSON null, an error when read) */
		case K::Array: for (Node *i : n->v) ex(i, true); break;
		case K::Record: {
			std::set<std::string> seen;
			for (Node *fi : n->v) {
				if (!seen.insert(fi->s).second) err_span(fi, fi->line, fi->col, (int)fi->s.size() + (fi->flag ? 2 : 0), "the field '" + fi->s + "' appears twice in the record" + (fi->flag ? " (a string key that is a name is that field: \"" + fi->s + "\" is " + fi->s + ")" : ""));
				ex(fi->x, true);
			}
			break;
		}
		case K::Block: block(n, used); break;
		case K::If:
			ex(n->x, true);
			block(n->y, used);
			if (n->z) { if (n->z->k == K::If) ex(n->z, used); else block(n->z, used); }
			else if (used) err(n, "an if without else used as a value: it has no value when the condition is false (add an else)");
			if (!used) if_reduction(n);
			break;
		case K::Ternary: ex(n->x, true); ex(n->y, true); ex(n->z, true); break;
		case K::To: {   /* a to b step c: integers known when building (a float literal: linspace; step 0: no grid) */
			if ((n->x->k == K::To && !n->x->paren) || (n->y->k == K::To && !n->y->paren)) { err(n, "ranges do not chain: a to b to c has no meaning (a step is a to b step c)"); break; }
			ex(n->x, true); ex(n->y, true); ex(n->z, true);
			for (Node *p : { n->x, n->y, n->z }) {
				const Node *q = p && p->k == K::Unary && p->s == "-" ? p->x : p;
				if (q && q->k == K::Number && q->s.find_first_of(".eE") != std::string::npos && q->s.compare(0, 2, "0x") != 0)
					err(p, "a to b [step c] counts in integers: " + q->s + " is not one (evenly spaced floats: linspace(a, b, count, dtype))");
			}
			if (n->z && n->z->k == K::Number && n->z->s.find_first_not_of("0_") == std::string::npos) err(n->z, "step 0: a to b step c needs a step that is not 0");
			break;
		}
		case K::Binary: {
			if (n->s == "is") { ex(n->x, true); type(n->y, false); break; }   /* x is f32[n]: decided when loading or building, no narrowing */
			if (is_cmp(n) && ((is_cmp(n->x) && !n->x->paren) || (is_cmp(n->y) && !n->y->paren)))
				err(n, "comparisons do not chain: write a < b && b < c");
			ex(n->x, true); ex(n->y, true);
			to_std_call(n, binary_fns.at(n->s), { n->x, n->y });
			break;
		}
		case K::Unary: ex(n->x, true); to_std_call(n, unary_fns.at(n->s), { n->x }); break;
		case K::Assign: assign(n); break;
		case K::Lambda: function_body(n); break;
		case K::Foreach: foreach(n, used); break;
		case K::Field: ex(n->x, true); field_known(n, false); break;
		case K::Index:
			if (n->y && n->y->k == K::Lambda) {
				err(n->y, "brackets take one integer index; a predicate selects nothing (filter with foreach (x as v) { if (...) { yield v; } })");
				break;
			}
			if (n->y && n->y->k == K::String) {   /* r["rope-type"]: a field written as a string (a key that is not a name), checked as r.f is */
				n->k = K::Field; n->s = n->y->s; n->s2 = "[]"; n->y = nullptr;   /* (s2: written with brackets, for its error) */
				ex(n->x, true); field_known(n, false);
				break;
			}
			ex(n->x, true); ex(n->y, true);
			n->line = n->y->line; n->col = n->y->col;   /* (its errors at the index, in the brackets) */
			to_std_call(n, "take", { n->x, n->y });
			break;
		case K::Call: call(n); break;
		case K::Method: {   /* x.f(a) is f(x, a) */
			Node *callee = mk(K::Name, n);
			callee->s = n->s;
			{ int l, c; if (after_pos(n->x, "." + n->s, l, c)) { callee->line = l; callee->col = c + 1; } }   /* (at the method's name) */
			std::vector<Node *> args{ n->x };
			args.insert(args.end(), n->v.begin(), n->v.end());
			n->k = K::Call; n->x = callee; n->v = args; n->s.clear();
			call(n);
			break;
		}
		case K::NamedArg: ex(n->x, true); break;
		default: err(n, "unexpected syntax here"); break;
		}
	}

	/* ---- files ---- */

	/* a file's named functions, what a use of it imports (before any file is checked) */
	void functions(File *ff)
	{
		for (Node *it : ff->prog->v) if (it->k == K::Func && !ff->funcs.count(it->s)) ff->funcs[it->s] = it;
	}

	void file(File *ff)
	{
		f = ff;
		quiet_unknown = false;
		for (auto &u : f->uses) if (!u.second) quiet_unknown = true;
		Node *p = f->prog;
		if (p->s2.empty()) err(p, "the file does not say its language version: start it with `skein 1;`");
		else if (p->s2 != "1") err(p, "language version " + p->s2 + " is not supported (this interpreter knows version 1)");
		scopes.clear();
		scopes.emplace_back();
		nests.clear();
		nests.push_back(nullptr);
		pending.clear();
		for (Node *it : p->v) {
			if (it->k == K::Func) {   /* f(a) => e; is let f = (a) => e;, bound once at its declaration */
				if (it->flag && it->x && it->x->k == K::Block && !it->x->paren)
					err(it->x, "a named function's block body has no =>: write " + it->s + "(...) { ... } (with =>, braces are a record: " + it->s + "(a) => { m: a })");
				/* a named function sees its own name (round 76: build-time structural recursion; each recursive call must shrink a
				 * measure known when building, checked when it is built: Interp::call_def). Not the names after it: no mutual recursion */
				declare(it, it->s, Decl::Func);
				funcs_checking.push_back(it);
				function_body(it);
				funcs_checking.pop_back();
				continue;
			}
			stmt(it);
		}
		if (p->x) ex(p->x, true);
		for (auto &p : pending) err(p.first, std::string(p.second ? "unknown function '" : "unknown name '") + p.first->s + "'");
		pending.clear();
		liveness(p);
	}

	/* ---- unused values: a let none of whose names a used statement or the block's value reads, and an expression statement, are dead
	 * unless they have an effect (an assignment, a yield, a & loop, a bracket reduction); a dead one is not computed and its run errors
	 * do not occur (load and build errors are still reported) ---- */
	static void reads_of(const Node *x, std::set<const Node *> &out, bool &effect)
	{
		if (!x) return;
		if (x->k == K::Name && x->decl) out.insert(x->decl);
		if (x->k == K::Call && x->x && x->x->decl && x->x->k == K::Name) out.insert(x->x->decl);
		if (x->k == K::Assign || x->k == K::Yield || (x->k == K::Foreach && x->ref) || (x->k == K::Call && x->x && x->x->k == K::Std && x->x->s == "scatter" && x->x->decl)) effect = true;
		if (x->k == K::Call && x->x && (x->x->k == K::Std || (x->x->k == K::Name && !x->x->decl)) && x->x->s == "assert") effect = true;   /* (an assertion is never unused) */
		for (const Node *c : { x->x, x->y, x->z, x->w }) reads_of(c, out, effect);
		for (const Node *c : x->v) reads_of(c, out, effect);
		for (const Node *c : x->binds) reads_of(c, out, effect);
	}
	static void has_scatter(const Node *x, bool &out)
	{
		if (!x) return;
		if (x->k == K::Call && x->x && x->x->k == K::Std && x->x->s == "scatter" && x->x->decl) out = true;
		for (const Node *c : { x->x, x->y, x->z, x->w }) has_scatter(c, out);
		for (const Node *c : x->v) has_scatter(c, out);
	}
	static void live_list(std::vector<Node *> &stmts, const Node *value)
	{
		std::set<const Node *> live;
		bool e = false;
		reads_of(value, live, e);
		for (size_t i = stmts.size(); i-- > 0;) {
			Node *s = stmts[i];
			std::set<const Node *> r;
			bool eff = false;
			reads_of(s, r, eff);
			bool keep = true;
			if (s->k == K::Let) {
				keep = eff;
				if (s->binds.empty()) keep = keep || live.count(s);
				for (const Node *b : s->binds) keep = keep || live.count(b);
			} else if (s->k == K::ExprStmt) keep = eff;
			if (keep) live.insert(r.begin(), r.end());
			else s->dead = true;
		}
		/* a scan whose state nothing reads after it: let s = 0; let c = foreach sequential (...) { s += x; yield s; }; ... (no s) */
		for (size_t i = 0; i < stmts.size(); i++) {
			Node *s = stmts[i];
			if (s->k != K::Let || !s->binds.empty() || !s->x || s->x->k != K::Foreach) continue;
			Node *f = s->x;
			if (f->state.empty() || f->ref || f->passes) continue;
			bool ok = true;
			for (auto &st : f->state) {
				if (st.op == "merge") { ok = false; break; }
				const Node *decl = nullptr;
				for (size_t j = 0; j < i; j++) if (stmts[j]->k == K::Let && stmts[j]->binds.empty() && stmts[j]->s == st.name) decl = stmts[j];
				if (!decl) { ok = false; break; }
				std::set<const Node *> r;
				bool e = false;
				for (size_t j = i + 1; j < stmts.size(); j++) reads_of(stmts[j], r, e);
				reads_of(value, r, e);
				if (r.count(decl)) { ok = false; break; }
			}
			f->state_dead = ok;
		}
	}
	void liveness(Node *x)
	{
		if (!x) return;
		if (x->k == K::Program || x->k == K::Block) live_list(x->v, x->x);
		if (x->k == K::Let && x->binds.empty() && !x->y && !assigned_decls.count(x)) x->lazy_let = true;
		if (x->k == K::Block && x->x && x->x->k == K::Foreach && !x->x->ref && !x->x->passes) {   /* { let s = 0; foreach sequential (...) { s += ...; yield s; } } */
			std::set<std::string> lets;
			bool ok = true;
			for (Node *st : x->v) {
				std::set<const Node *> r;
				bool eff = false;
				reads_of(st, r, eff);
				if (st->k != K::Let || !st->binds.empty() || eff) ok = false;
				else lets.insert(st->s);
			}
			for (auto &stv : x->x->state) if (!lets.count(stv.name) || stv.op == "merge") ok = false;
			std::set<const Node *> r;
			bool eff = false;
			reads_of(x->x->y, r, eff);
			bool scat = false;
			has_scatter(x->x->y, scat);
			x->pure = ok && !scat;
		}
		for (Node *c : { x->x, x->y, x->z, x->w }) liveness(c);
		for (Node *c : x->v) liveness(c);
	}
};

} // namespace

void check(Module &m)
{
	Checker c(m);
	for (auto &f : m.files) if (f->prog) c.functions(f.get());
	for (auto &f : m.files) if (f->prog) c.file(f.get());
}

} // namespace lang
} // namespace sk
