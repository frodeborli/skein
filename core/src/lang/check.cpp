// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang's checker: every load-phase error of LANGUAGE.md, found from the source text alone, in every function (used or not).
 *
 *   - the language version (`skein 1;`) missing or unsupported;
 *   - names: undefined, defined twice, private names imported, a variable shadowing a variable or one of your functions (standard-library
 *     names may be shadowed, with a warning);
 *   - recursion among named functions, direct or indirect (the cycles of the call graph);
 *   - assignments: to something that is not a variable, a `&` binding or a view; to a loop variable without `&`; to the source of a `&`
 *     loop inside it; to an outer variable from a lambda;
 *   - foreach: state in a parallel loop that is neither a reduction (`v op= e`, op associative, e not mentioning v, v read nowhere else in
 *     the loop) nor named in a merge rule; unkeyed and keyed yields mixed; keyed yields not consumed by .sum/.max/.min/.put(n); a loop
 *     without yield used as a value; `yield` outside a foreach body; `&` on something that is not a variable or a view of one;
 *   - expressions: comparison chains; LAST outside brackets; ranges among other indices; an `if` without `else` used
 *     as a value; unknown dtypes in annotations.
 * It annotates each foreach with what it yields and its state (the interpreter's merge check uses it). */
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
		/* reductions (and, with a keyed foreach, its reduction by key) */
		"sum", "max", "min", "mean", "put", "maximum", "minimum",
		/* construction */
		"zeros", "range", "zip", "bitcast",
		/* views and selections (first axis by default) */
		"rows", "columns", "tiles", "first", "last", "from", "firstElement", "lastElement", "reverse", "step", "unsqueeze",
		"compress", "broadcastTo", "reshape", "permute", "concat",
		/* constants */
		"inf", "nan", "pi", "e",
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

namespace {

const std::set<std::string> view_methods = { "rows", "columns", "tiles", "first", "last", "from", "reverse", "step", "compress" };
const std::set<std::string> reduction_ops = { "+=", "*=", "&=", "|=", "^=", "max=", "min=" };
const std::set<std::string> keyed_consumers = { "sum", "max", "min", "put" };

struct Decl {
	enum Kind { Local, Param, LoopValue, LoopRef, LoopKey, Dim } kind;
	std::string name;
	Node *node;
	size_t depth;     /* the number of enclosing foreach loops where it is declared: outside loops[depth..] */
	int lambda;       /* the lambda nesting where it is declared */
};

struct Event { Decl *d; Node *at; std::string op; bool plain; };   /* an assignment: op, and whether the target is the bare name */

struct LoopInfo {
	Node *n;
	std::vector<Event> assigns;
	std::map<Decl *, int> reads;
	Decl *ref_root = nullptr;    /* the variable a & loop writes back to */
};

struct Checker {
	Module &m;
	File *f = nullptr;
	bool quiet_unknown = false;   /* a use of this file failed: unknown names would only repeat it */
	std::vector<std::unique_ptr<Decl>> decls;
	std::vector<std::map<std::string, Decl *>> scopes;
	std::vector<LoopInfo> loops;
	std::vector<Node *> yield_target;   /* the foreach a yield belongs to; null: none (a function or lambda body) */
	int lambda = 0;
	int index_depth = 0;
	Node *cur_func = nullptr;
	std::map<Node *, std::set<Node *>> calls;   /* named function -> named functions it calls */
	std::set<Node *> consumed;                  /* keyed foreach loops consumed by .sum/.max/.min/.put */

	explicit Checker(Module &mm) : m(mm) {}

	void err(Node *n, const std::string &msg, const char *sev = "error")
	{
		Diag d;
		d.severity = sev; d.phase = "load"; d.file = n && n->file ? n->file->path : f ? f->path : "";
		d.line = n ? n->line : 0; d.col = n ? n->col : 0; d.message = msg;
		m.diags.push_back(d);
	}
	static std::string at(Node *n) { return std::to_string(n->line) + ":" + std::to_string(n->col); }

	Decl *lookup(const std::string &name)
	{
		for (size_t i = scopes.size(); i-- > 0;) {
			auto it = scopes[i].find(name);
			if (it != scopes[i].end()) return it->second;
		}
		return nullptr;
	}
	/* a named function visible in f: its own or imported */
	Node *func(const std::string &name)
	{
		auto it = f->funcs.find(name);
		if (it != f->funcs.end()) return it->second;
		auto im = f->imported.find(name);
		return im != f->imported.end() ? im->second.first : nullptr;
	}
	/* a name of the standard library: a built-in, or one of std.skein's functions */
	bool builtin(const std::string &name) { return is_builtin(name) || (f != m.std && m.std_func(name)); }

	Decl *declare(Node *at, const std::string &name, Decl::Kind kind)
	{
		if (name.empty()) return nullptr;
		auto here = scopes.back().find(name);
		if (here != scopes.back().end()) {
			Decl *old = here->second;
			err(at, "'" + name + "' is declared twice in one scope (first at " + std::to_string(old->node->line) + ":" + std::to_string(old->node->col) + ")");
		} else if (lookup(name)) {
			/* an inner scope may shadow an outer variable (LANGUAGE.md's own FlashAttention declares `let m` inside a function whose
			 * annotation names the dimension m) */
		} else if (Node *fn = func(name)) {
			err(at, "'" + name + "' is the name of a function (" + fn->file->path + " " + Checker::at(fn) + "): choose another name for the variable");
		} else if (builtin(name)) {
			err(at, "'" + name + "' shadows the standard library's " + name, "warning");
		}
		decls.emplace_back(new Decl{ kind, name, at, loops.size(), lambda });
		Decl *d = decls.back().get();
		scopes.back()[name] = d;
		return d;
	}

	void type(Node *t, bool declare_dims)
	{
		if (!t) return;
		if (!t->s.empty() && islower((unsigned char)t->s[0]) && !is_dtype_name(t->s) && t->s != "float" && t->s != "int" && t->s != "any")
			err(t, "unknown type '" + t->s + "': a lowercase type must be a dtype (bool, i8 .. i64, u8 .. u64, f16, f32, f64, bf16) or a family (float, int, any); a capitalised name is a type variable");
		int dots = 0;
		for (const std::string &d : t->strs) {
			if (d == "...") { if (++dots == 2) err(t, "'...' may appear once in a shape"); continue; }
			if (d == "?" || isdigit((unsigned char)d[0])) continue;
			if (declare_dims && !lookup(d)) declare(t, d, Decl::Dim);
		}
	}

	/* a binding: a name or a destructuring list */
	void bind(Node *n, Node *ty, Decl::Kind kind)
	{
		if (n->binds.empty()) { type(ty, true); declare(n, n->s, kind); return; }
		for (Node *b : n->binds) { type(b->y, true); declare(b, b->s, kind); }
	}

	/* ---- names ---- */

	void name_read(Node *n)
	{
		const std::string &nm = n->s;
		if (Decl *d = lookup(nm)) {
			for (size_t i = d->depth; i < loops.size(); i++) loops[i].reads[d]++;
			return;
		}
		if (func(nm) || builtin(nm)) return;
		if (!quiet_unknown) err(n, "unknown name '" + nm + "'");
	}

	void call_edge(Node *callee)
	{
		if (cur_func && callee) calls[cur_func].insert(callee);
	}

	/* ---- assignments ---- */

	/* the base name of a target (name, field and index chains), or null with an error */
	Node *target_base(Node *t, bool &plain)
	{
		plain = t->k == K::Name;
		Node *x = t;
		while (x->k == K::Field || x->k == K::Index || (x->k == K::Method && x->s2 == "range")) {   /* x[a..b] is a view, as brackets are */
			if (x->k == K::Index) for (Node *it : x->v) item(it);
			if (x->k == K::Method) { index_depth++; args(x); index_depth--; }
			x = x->x;
		}
		if (x->k != K::Name) {
			err(t, "cannot assign to this expression: only a variable, a & binding, a field of one or a selection by brackets of one can be assigned");
			return nullptr;
		}
		return x;
	}

	void assign(Node *n)
	{
		ex(n->y, true);
		bool plain;
		Node *b = target_base(n->x, plain);
		if (!b) return;
		Decl *d = lookup(b->s);
		if (!d) {
			if (func(b->s)) err(b, "cannot assign to '" + b->s + "': it is a function, not a variable");
			else if (builtin(b->s)) err(b, "cannot assign to '" + b->s + "': it is a standard-library name, not a variable (declare one with let)");
			else if (!quiet_unknown) err(b, "unknown name '" + b->s + "' (declare variables with let)");
			return;
		}
		switch (d->kind) {
		case Decl::LoopValue:
			err(b, "cannot assign to the loop variable '" + b->s + "': it is a copy of the element; write `as &" + b->s + "` to write it back into the source");
			return;
		case Decl::LoopKey: err(b, "cannot assign to '" + b->s + "': it is the element's position"); return;
		case Decl::Dim: err(b, "cannot assign to '" + b->s + "': it is a dimension size"); return;
		default: break;
		}
		if (d->lambda < lambda) { err(b, "a lambda cannot assign '" + b->s + "', a variable outside it (lambdas may only read outer variables)"); return; }
		for (size_t i = 0; i < loops.size(); i++) {
			if (loops[i].ref_root == d) { err(b, "'" + b->s + "' is the source of the & loop at " + at(loops[i].n) + ": it is read-only inside that loop"); return; }
		}
		if (!plain) for (size_t i = d->depth; i < loops.size(); i++) loops[i].reads[d]++;   /* s.m = e: the rest of s is kept */
		for (size_t i = d->depth; i < loops.size(); i++) loops[i].assigns.push_back({ d, n, n->s, plain });
	}

	/* ---- foreach ---- */

	/* the variable a & source writes back to: names, fields, brackets and view methods only */
	Decl *ref_source(Node *s)
	{
		Node *x = s;
		for (;;) {
			if (x->k == K::Field || x->k == K::Index) { x = x->x; continue; }
			if (x->k == K::Method && view_methods.count(x->s)) { x = x->x; continue; }
			break;
		}
		if (x->k != K::Name) {
			err(s, "& needs a variable or a view of one (rows(), columns(), tiles(), first(), last(), from(), a field, brackets) as the source: there is nothing to write back to");
			return nullptr;
		}
		Decl *d = lookup(x->s);
		if (!d) return nullptr;   /* reported as unknown */
		if (d->kind == Decl::LoopValue || d->kind == Decl::LoopKey || d->kind == Decl::Dim) {
			err(x, "& writes back into '" + x->s + "', which is not a variable that can be assigned");
			return nullptr;
		}
		return d;
	}

	void foreach(Node *n, bool used, bool keyed_ok)
	{
		ex(n->x, true);
		for (Node *r : n->v) {
			ex(r->x, true);
			Decl *d = lookup(r->s);
			if (!d) { if (!quiet_unknown) err(r, "merge rule for '" + r->s + "', which is not a variable declared before the loop"); }
		}
		LoopInfo li;
		li.n = n;
		if (n->ref) {
			if (!n->binds.empty()) err(n, "& with a destructuring list is not specified (LANGUAGE.md): write back a whole element (as &x)");
			li.ref_root = ref_source(n->x);
		}
		loops.push_back(li);
		scopes.emplace_back();
		if (!n->s2.empty()) declare(n, n->s2, Decl::LoopKey);
		bind(n, nullptr, n->ref ? Decl::LoopRef : Decl::LoopValue);
		yield_target.push_back(n);
		block(n->y, false);
		yield_target.pop_back();
		scopes.pop_back();
		LoopInfo info = loops.back();
		loops.pop_back();

		/* the variables this loop changes (declared outside it) */
		std::vector<Decl *> changed;
		for (const Event &e : info.assigns) if (std::find(changed.begin(), changed.end(), e.d) == changed.end()) changed.push_back(e.d);
		std::string names;
		for (Decl *d : changed) names += (names.empty() ? "" : ", ") + d->name;
		if (info.ref_root) names += (names.empty() ? "" : ", ") + info.ref_root->name + " (&)";

		if (n->yields == 0 && used)
			err(n, "this foreach yields nothing, so it has no value: it is a statement" + (names.empty() ? std::string() : " that changes " + names) + "; use it as one, or yield values");
		if (n->yields == 2 && !keyed_ok)
			err(n, "keyed yields (yield k => v) must be combined by .sum(n), .max(n), .min(n) or .put(n) applied to the loop");

		/* state of a parallel loop */
		for (Node *r : n->v) {
			Decl *d = lookup(r->s);
			if (d && std::find(changed.begin(), changed.end(), d) == changed.end())
				err(r, "merge rule for '" + r->s + "', which the loop does not assign");
		}
		if (n->flag) return;
		for (Decl *d : changed) {
			bool merged = false;
			for (Node *r : n->v) if (r->s == d->name) merged = true;
			if (merged) { n->state.push_back({ d->name, "merge" }); continue; }
			std::string op;
			bool reduction = true;
			const Event *first = nullptr;
			for (const Event &e : info.assigns) {
				if (e.d != d) continue;
				if (!first) first = &e;
				if (!e.plain || !reduction_ops.count(e.op) || (!op.empty() && op != e.op)) reduction = false;
				op = e.op;
			}
			auto rd = info.reads.find(d);
			if (rd != info.reads.end() && rd->second > 0) reduction = false;
			if (reduction) { n->state.push_back({ d->name, op }); continue; }
			err(first->at, "'" + d->name + "' is state of the parallel foreach at " + at(n) + ": each element would depend on the one before; mark the loop `foreach sequential`, "
				"make '" + d->name + "' a reduction (" + d->name + " op= e with op one of += *= &= |= ^= max= min= and e not mentioning it, and no other use in the loop), or add `merge (" + d->name + ": (a, b) => ...)`");
		}
	}

	/* ---- statements, blocks, expressions ---- */

	void block(Node *b, bool used)
	{
		if (!b) return;
		scopes.emplace_back();
		for (Node *s : b->v) stmt(s);
		if (b->x) ex(b->x, used);
		scopes.pop_back();
	}

	void stmt(Node *s)
	{
		switch (s->k) {
		case K::Let:
			type(s->y, false);
			ex(s->x, true);
			if (s->binds.empty()) { type(s->y, true); declare(s, s->s, Decl::Local); }
			else for (Node *b : s->binds) { type(b->y, true); declare(b, b->s, Decl::Local); }
			break;
		case K::Yield: {
			Node *t = yield_target.empty() ? nullptr : yield_target.back();
			if (s->y) ex(s->y, true);
			ex(s->x, true);
			if (!t) { err(s, "yield outside a foreach body"); break; }
			int kind = s->y ? 2 : 1;
			if (t->yields && t->yields != kind) err(s, "unkeyed and keyed yields are mixed in one foreach body (the loop at " + at(t) + ")");
			else t->yields = kind;
			break;
		}
		case K::ExprStmt: ex(s->x, false); break;
		default: ex(s, false); break;
		}
	}

	void lambda_(Node *n)
	{
		lambda++;
		scopes.emplace_back();
		yield_target.push_back(nullptr);
		for (Node *p : n->v) { if (p->z) ex(p->z, true); }
		for (Node *p : n->v) bind(p, p->y, Decl::Param);
		ex(n->x, true);
		yield_target.pop_back();
		scopes.pop_back();
		lambda--;
	}

	void item(Node *it)
	{
		if (it->k == K::Range) {
			err(it, "a range must be the only index in brackets (x[a..b] is x.from(a).first(b - a)); with other indices, select first, then take the range");
			index_depth++;
			ex(it->x, true); ex(it->y, true);
			index_depth--;
			return;
		}
		if (it->k == K::At) { index_depth++; ex(it->x, true); index_depth--; }
	}

	static bool is_cmp(Node *n) { return n && n->k == K::Binary && (n->s == "<" || n->s == "<=" || n->s == ">" || n->s == ">=" || n->s == "==" || n->s == "!="); }

	void args(Node *n) { for (Node *a : n->v) ex(a->k == K::NamedArg ? a->x : a, true); }

	void ex(Node *n, bool used, bool keyed_ok = false)
	{
		if (!n) return;
		switch (n->k) {
		case K::Number: case K::String: case K::Bool: case K::Ellipsis: break;
		case K::Last: if (!index_depth) err(n, "LAST is only meaningful inside brackets (x[LAST])"); break;
		case K::Name: name_read(n); break;
		case K::Array: for (Node *i : n->v) ex(i, true); break;
		case K::Record: {
			std::set<std::string> seen;
			for (Node *fi : n->v) { if (!seen.insert(fi->s).second) err(fi, "the field '" + fi->s + "' appears twice in the record"); ex(fi->x, true); }
			break;
		}
		case K::Block: block(n, used); break;
		case K::If:
			ex(n->x, true);
			block(n->y, used);
			if (n->z) { if (n->z->k == K::If) ex(n->z, used); else block(n->z, used); }
			else if (used) err(n, "an if without else used as a value: it has no value when the condition is false (add an else)");
			break;
		case K::Ternary: ex(n->x, true); ex(n->y, true); ex(n->z, true); break;
		case K::Binary:
			if (is_cmp(n) && ((is_cmp(n->x) && !n->x->paren) || (is_cmp(n->y) && !n->y->paren)))
				err(n, "comparisons do not chain: write a < b && b < c");
			ex(n->x, true); ex(n->y, true);
			break;
		case K::Unary: ex(n->x, true); break;
		case K::Assign: assign(n); break;
		case K::Lambda: lambda_(n); break;
		case K::Foreach: foreach(n, used, keyed_ok); break;
		case K::Field: ex(n->x, true); break;
		case K::Index: ex(n->x, true); for (Node *it : n->v) item(it); break;
		case K::Call: {
			Node *c = n->x;
			if (c->k == K::Name) {
				Decl *d = lookup(c->s);
				if (d) name_read(c);
				else if (Node *fn = func(c->s)) call_edge(fn);
				else if (!builtin(c->s)) { if (!quiet_unknown) err(c, "unknown function '" + c->s + "'"); }
				bool kc = !d && !func(c->s) && keyed_consumers.count(c->s);
				for (size_t i = 0; i < n->v.size(); i++) {
					Node *a = n->v[i];
					if (a->k == K::NamedArg) ex(a->x, true);
					else ex(a, true, kc && i == 0);
				}
				if (c->s == "put" && !d && !func(c->s) && (n->v.empty() || n->v[0]->k != K::Foreach || n->v[0]->yields != 2))
					err(n, "put(n) combines the keyed yields of a foreach (foreach (...) { yield k => v; }.put(n))");
			} else {
				ex(c, true);
				args(n);
			}
			break;
		}
		case K::Method: {
			if (n->s2 == "range") {   /* x[a..b], desugared: the standard library's from and first, LAST is x's last position */
				ex(n->x, true);
				index_depth++; args(n); index_depth--;
				break;
			}
			if (Node *fn = func(n->s)) call_edge(fn);
			else if (!builtin(n->s)) { if (!quiet_unknown) err(n, "unknown function '" + n->s + "' (x." + n->s + "(...) means " + n->s + "(x, ...))"); }
			bool kc = !func(n->s) && keyed_consumers.count(n->s);
			ex(n->x, true, kc);
			args(n);
			if (n->s == "put" && !func(n->s) && (n->x->k != K::Foreach || n->x->yields != 2))
				err(n, "put(n) combines the keyed yields of a foreach (foreach (...) { yield k => v; }.put(n))");
			break;
		}
		case K::NamedArg: ex(n->x, true); break;
		default: err(n, "unexpected syntax here"); break;
		}
	}

	/* ---- files ---- */

	void file(File *ff)
	{
		f = ff;
		quiet_unknown = false;
		for (auto &u : f->uses) if (!u.second) quiet_unknown = true;
		Node *p = f->prog;
		if (p->s2.empty()) err(p, "the file does not say its language version: start it with `skein 1;`");
		else if (p->s2 != "1") err(p, "language version " + p->s2 + " is not supported (this interpreter knows version 1)");

	}

	/* the named functions of a file (before any file's imports read them) */
	void functions(File *ff)
	{
		f = ff;
		for (Node *it : f->prog->v) {
			if (it->k != K::Func) continue;
			auto old = f->funcs.find(it->s);
			if (old != f->funcs.end()) { err(it, "'" + it->s + "' is defined twice (first at " + at(old->second) + ")"); continue; }
			if (builtin(it->s)) err(it, "'" + it->s + "' shadows the standard library's " + it->s, "warning");
			f->funcs[it->s] = it;
		}
	}

	/* the names a file imports */
	void imports(File *ff)
	{
		f = ff;
		for (auto &u : f->uses) {
			if (!u.second) continue;
			Node *un = u.first;
			File *g = u.second;
			auto import = [&](const std::string &name, Node *fn) {
				auto mine = f->funcs.find(name);
				if (mine != f->funcs.end()) { err(un, "'" + name + "' from \"" + un->s + "\" collides with the function defined at " + at(mine->second)); return; }
				auto other = f->imported.find(name);
				if (other != f->imported.end() && other->second.first != fn) { err(un, "'" + name + "' is imported twice (also from " + other->second.second->path + ")"); return; }
				f->imported[name] = { fn, g };
			};
			if (un->flag) {
				for (const std::string &nm : un->strs) {
					if (!nm.empty() && nm[0] == '_') { err(un, "'" + nm + "' is private to \"" + un->s + "\" (names starting with _ are not imported)"); continue; }
					auto it = g->funcs.find(nm);
					if (it == g->funcs.end()) { err(un, "\"" + un->s + "\" defines no function '" + nm + "'"); continue; }
					import(nm, it->second);
				}
			} else {
				for (auto &kv : g->funcs) if (kv.first[0] != '_') import(kv.first, kv.second);
			}
		}
	}

	void bodies(File *ff)
	{
		f = ff;
		quiet_unknown = false;
		for (auto &u : f->uses) if (!u.second) quiet_unknown = true;
		Node *p = f->prog;
		for (Node *it : p->v) {
			if (it->k != K::Func) continue;
			cur_func = it;
			scopes.clear();
			scopes.emplace_back();
			yield_target.clear();
			yield_target.push_back(nullptr);
			for (Node *prm : it->v) if (prm->z) ex(prm->z, true);
			for (Node *prm : it->v) bind(prm, prm->y, Decl::Param);
			ex(it->x, true);
			cur_func = nullptr;
		}
		/* the script: its statements and its value */
		scopes.clear();
		scopes.emplace_back();
		yield_target.clear();
		yield_target.push_back(nullptr);
		for (Node *it : p->v) if (it->k != K::Func && it->k != K::Use) stmt(it);
		if (p->x) ex(p->x, true);
	}

	/* cycles among named functions (all files) */
	void recursion()
	{
		std::map<Node *, int> state;   /* 0 new, 1 on the stack, 2 done */
		std::vector<Node *> st;
		std::set<std::set<Node *>> reported;
		std::function<void(Node *)> dfs = [&](Node *fn) {
			state[fn] = 1;
			st.push_back(fn);
			for (Node *g : calls[fn]) {
				if (state[g] == 1) {
					auto it = std::find(st.begin(), st.end(), g);
					std::set<Node *> cyc(it, st.end());
					if (reported.insert(cyc).second) {
						std::string path;
						for (auto j = it; j != st.end(); ++j) path += (*j)->s + " -> ";
						path += g->s;
						err(g, "recursion: " + path + " (the call graph of named functions must be acyclic; every recipe terminates)");
					}
				} else if (state[g] == 0) dfs(g);
			}
			st.pop_back();
			state[fn] = 2;
		};
		for (auto &file : m.files) for (auto &kv : file->funcs) if (state[kv.second] == 0) dfs(kv.second);
	}
};

} // namespace

void check(Module &m)
{
	Checker c(m);
	for (auto &f : m.files) if (f->prog) c.file(f.get());
	for (auto &f : m.files) if (f->prog) c.functions(f.get());
	for (auto &f : m.files) if (f->prog) c.imports(f.get());
	for (auto &f : m.files) if (f->prog) c.bodies(f.get());
	c.recursion();
}

} // namespace lang
} // namespace sk
