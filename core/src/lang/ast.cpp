// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang: the generated parser's tree as Nodes, and the loader (`use`: files relative to the importing file, read once each, cycles
 * found over the import graph before anything is evaluated). */
#include "lang.h"
#include "lang_std.h"
#include "skl.h"
#include "../tensorfile.h"
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace sk {
namespace lang {

namespace {

std::string str_of(const skl_value *v) { return v && v->kind == SKL_STRING ? std::string(v->str, v->len) : std::string(); }

std::string unescape(const std::string &t)
{
	std::string o;
	for (size_t i = 0; i < t.size(); i++) {
		if (t[i] != '\\' || i + 1 == t.size()) { o += t[i]; continue; }
		char c = t[++i];
		size_t e;
		if (c == 'u' && i + 1 < t.size() && t[i + 1] == '{' && (e = t.find('}', i + 2)) != std::string::npos && e > i + 2 && e - i - 2 <= 6
			&& t.find_first_not_of("0123456789abcdefABCDEF", i + 2) == e) {   /* \u{hex}: the code point as UTF-8 (round 82) */
			unsigned long cp = std::stoul(t.substr(i + 2, e - i - 2), nullptr, 16);
			if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) cp = 0xFFFD;   /* (not a code point UTF-8 can carry: U+FFFD, the replacement character) */
			if (cp < 0x80) o += (char)cp;
			else if (cp < 0x800) { o += (char)(0xC0 | cp >> 6); o += (char)(0x80 | (cp & 63)); }
			else if (cp < 0x10000) { o += (char)(0xE0 | cp >> 12); o += (char)(0x80 | (cp >> 6 & 63)); o += (char)(0x80 | (cp & 63)); }
			else { o += (char)(0xF0 | cp >> 18); o += (char)(0x80 | (cp >> 12 & 63)); o += (char)(0x80 | (cp >> 6 & 63)); o += (char)(0x80 | (cp & 63)); }
			i = e;
			continue;
		}
		o += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c;
	}
	return o;
}

const std::map<std::string, K> &kinds()
{
	static const std::map<std::string, K> m = {
		{ "program", K::Program }, { "use", K::Use }, { "func", K::Func }, { "let", K::Let }, { "bind", K::Bind }, { "lambda", K::Lambda },
		{ "param", K::Param }, { "type", K::Type }, { "foreach", K::Foreach }, { "merge_rule", K::MergeRule }, { "yield", K::Yield },
		{ "assign", K::Assign }, { "expr_stmt", K::ExprStmt }, { "if", K::If }, { "block", K::Block }, { "ternary", K::Ternary }, { "to", K::To },
		{ "binary", K::Binary }, { "unary", K::Unary }, { "call", K::Call }, { "named_arg", K::NamedArg }, { "method", K::Method },
		{ "field", K::Field }, { "index", K::Index }, { "std", K::Std },
		{ "number", K::Number }, { "string", K::String }, { "bool", K::Bool }, { "name", K::Name },
		{ "array", K::Array }, { "record", K::Record }, { "field_init", K::FieldInit },
	};
	return m;
}

/* (round 102) a parse error at or inside the body of an if, else or foreach: a hint that writes the fix out, from the source. The
 * nearest head (foreach (…) [merge (…)], if (…), else) whose body starts at or before the error with no `;`, `{` or `}` between */
std::string body_hint(const std::string &src, size_t off, const std::string &expected)
{
	auto word = [&](size_t i, const char *w) {
		size_t n = strlen(w);
		auto id = [](char c) { return isalnum((unsigned char)c) || c == '_'; };
		return src.compare(i, n, w) == 0 && (i == 0 || !id(src[i - 1])) && (i + n >= src.size() || !id(src[i + n]));
	};
	auto ws = [&](size_t i) { while (i < src.size() && isspace((unsigned char)src[i])) i++; return i; };
	auto parens = [&](size_t i) -> size_t {   /* past the balanced (…) at i, or npos */
		if (i >= src.size() || src[i] != '(') return std::string::npos;
		for (int d = 0; i < src.size(); i++) { if (src[i] == '(') d++; else if (src[i] == ')' && --d == 0) return i + 1; }
		return std::string::npos;
	};
	size_t best = std::string::npos, head = 0, head_end = 0; std::string kw;
	for (size_t i = 0; i < off && i < src.size(); i++) {
		const char *k = word(i, "foreach") ? "foreach" : word(i, "if") ? "if" : word(i, "else") ? "else" : nullptr;
		if (!k) continue;
		size_t h = i + strlen(k);
		if (strcmp(k, "else")) {
			h = ws(h);
			if (!strcmp(k, "foreach") && word(h, "sequential")) h = ws(h + 10);
			h = parens(h);
			if (h == std::string::npos) continue;
			if (!strcmp(k, "foreach") && word(ws(h), "merge")) { h = parens(ws(ws(h) + 5)); if (h == std::string::npos) continue; }
		}
		size_t b = ws(h);
		if (b > off) continue;
		bool clean = true;
		for (size_t j = b; j < off; j++) if (src[j] == ';' || src[j] == '{' || src[j] == '}') { clean = false; break; }
		if (clean && (best == std::string::npos || b >= best)) { best = b; head = i; head_end = h; kw = k; }
	}
	if (best == std::string::npos) return "";
	std::string hd;   /* the head on one line */
	for (size_t j = head; j < head_end; j++) { char c = isspace((unsigned char)src[j]) ? ' ' : src[j]; if (!(c == ' ' && !hd.empty() && hd.back() == ' ')) hd += c; }
	size_t e = best;   /* the body: to its `;` at depth 0, or to the end of its line or block */
	for (int d = 0; e < src.size(); e++) {
		char c = src[e];
		if (c == '(' || c == '[' || c == '{') d++;
		else if (c == ')' || c == ']' || c == '}') { if (d == 0) break; d--; }
		else if (d == 0 && (c == ';' || c == '\n')) break;
	}
	std::string body = src.substr(best, e - best);
	while (!body.empty() && isspace((unsigned char)body.back())) body.pop_back();
	bool semi = e < src.size() && src[e] == ';';
	auto starts = [&](const char *w) { size_t n = strlen(w); return body.compare(0, n, w) == 0 && (body.size() == n || !(isalnum((unsigned char)body[n]) || body[n] == '_')); };
	if (expected.find("a foreach used as a value") != std::string::npos) {
		std::string val = starts("yield") ? body.substr(6) : body;
		bool expr = starts("yield") || !(starts("if") || starts("foreach") || body.find('=') != std::string::npos);
		return "!a foreach used as a value takes { … } or => value, not a bare statement: write `" + hd + " { " + (expr ? "yield " + val : body) + "; }`" +
			(expr ? " or `" + hd + " => " + val + "`" : "");
	}
	if (starts("let") || starts("use"))
		return "!the body of `" + hd + "` is one statement (a yield, an assignment, an expression, an if or a foreach) or a block: write `" + hd + " { " +
			body + (semi ? ";" : "") + " … }`";
	if (!semi && !body.empty() && expected.find("\";\"") != std::string::npos && src.compare(off, 1, ";") != 0) {
		bool expr = !(starts("yield") || starts("if") || starts("foreach"));
		if (kw == "foreach" && expr) return "; a body without braces is one statement ending in `;`: write `" + hd + " { yield " + body + "; }` or `" + hd + " => " + body + "`";
		return "; a body without braces is one statement ending in `;`: write `" + hd + " " + body + ";` or `" + hd + " { " + body + "; }`";
	}
	return "";
}

struct Conv {
	File *f;

	Node *node(const skl_value *v)
	{
		if (!v || v->kind != SKL_MAP) return nullptr;
		std::string kind = str_of(skl_get(v, "kind"));
		if (kind == "paren") {   /* ( e ): e itself, marked */
			Node *e = node(skl_get(v, "expr"));
			if (e) e->paren = true;
			return e;
		}
		if (kind == "template") {   /* `a ${e} b` (round 82): concat(["a", std.__text(e), " b"]); without ${ }, the string itself */
			const skl_value *l = skl_get(v, "line"), *c = skl_get(v, "col"), *ps = skl_get(v, "parts");
			Node at; at.line = l && l->kind == SKL_INT ? (int)l->num : 0; at.col = c && c->kind == SKL_INT ? (int)c->num : 0;
			auto mk = [&](K k, const Node *pos) {
				f->arena.emplace_back(new Node);
				Node *n = f->arena.back().get();
				n->k = k; n->file = f; n->line = pos->line; n->col = pos->col;
				return n;
			};
			std::vector<Node *> parts;
			bool exprs = false;
			if (ps && ps->kind == SKL_LIST) for (size_t i = 0; i < ps->len; i++) {
				const skl_value *p = ps->items[i];
				Node *e = node(p);
				if (!e) continue;
				if (e->k == K::String && !parts.empty() && parts.back()->k == K::String) { parts.back()->s += e->s; continue; }
				if (e->k != K::String) {
					Node *call = mk(K::Call, e), *callee = mk(K::Std, e);
					callee->s = "__text"; call->x = callee; call->v = { e };
					e = call;
					exprs = true;
				}
				parts.push_back(e);
			}
			if (!exprs) {
				Node *s = mk(K::String, &at);
				for (Node *p : parts) s->s += p->s;
				return s;
			}
			Node *arr = mk(K::Array, &at), *call = mk(K::Call, &at), *callee = mk(K::Std, &at);
			arr->v = parts; callee->s = "concat"; call->x = callee; call->v = { arr };
			return call;
		}
		auto it = kinds().find(kind);
		if (it == kinds().end()) return nullptr;
		f->arena.emplace_back(new Node);
		Node *n = f->arena.back().get();
		n->k = it->second;
		n->file = f;
		const skl_value *l = skl_get(v, "line"), *c = skl_get(v, "col");
		n->line = l && l->kind == SKL_INT ? (int)l->num : 0;
		n->col = c && c->kind == SKL_INT ? (int)c->num : 0;
		auto ch = [&](const char *k) { return node(skl_get(v, k)); };
		auto list = [&](const char *k) {
			std::vector<Node *> o;
			const skl_value *x = skl_get(v, k);
			if (x && x->kind == SKL_LIST) for (size_t i = 0; i < x->len; i++) if (Node *e = node(x->items[i])) o.push_back(e);
			return o;
		};
		auto strs = [&](const char *k, bool *has) {
			std::vector<std::string> o;
			const skl_value *x = skl_get(v, k);
			if (has) *has = x && x->kind == SKL_LIST;
			if (x && x->kind == SKL_LIST) for (size_t i = 0; i < x->len; i++) o.push_back(str_of(x->items[i]));
			return o;
		};
		/* a name or a destructuring list of bind nodes */
		auto binding = [&](const char *k) {
			const skl_value *x = skl_get(v, k);
			if (x && x->kind == SKL_LIST) n->binds = list(k);
			else n->s = str_of(x);
		};
		switch (n->k) {
		case K::Program: n->s2 = str_of(skl_get(v, "version")); n->v = list("items"); n->x = ch("value"); break;
		case K::Use: n->s = unescape(str_of(skl_get(v, "path"))); n->s2 = str_of(skl_get(v, "as")); n->strs = strs("only", &n->flag); break;
		case K::Func: { n->s = str_of(skl_get(v, "name")); n->v = list("params"); n->x = ch("body"); const skl_value *a = skl_get(v, "arrow"); n->flag = a && a->num != 0; break; }
		case K::Let: binding("name"); n->y = ch("type"); n->x = ch("value"); break;
		case K::Bind: n->s = str_of(skl_get(v, "name")); n->y = ch("type"); break;
		case K::Lambda: n->v = list("params"); n->x = ch("body"); break;
		case K::Param: binding("name"); n->y = ch("type"); n->z = ch("default"); break;
		case K::Type: n->s = str_of(skl_get(v, "dtype")); n->strs = strs("dims", &n->flag); break;
		case K::Foreach:
			n->flag = !str_of(skl_get(v, "sequential")).empty();
			n->s2 = str_of(skl_get(v, "key"));
			n->ref = !str_of(skl_get(v, "ref")).empty();
			binding("value");
			n->x = ch("source"); n->v = list("merge"); n->y = ch("body");
			break;
		case K::MergeRule: n->s = str_of(skl_get(v, "name")); n->x = ch("rule"); break;
		case K::Yield: n->y = ch("key"); n->x = ch("value"); break;   /* (y: a keyed yield, removed in round 77: a parse error, see removed()) */
		case K::Assign: n->s = str_of(skl_get(v, "op")); n->x = ch("target"); n->y = ch("value"); break;
		case K::ExprStmt: n->x = ch("expr"); break;
		case K::If: case K::Ternary: n->x = ch("cond"); n->y = ch("then"); n->z = ch("else"); break;
		case K::To: n->x = ch("from"); n->y = ch("to"); n->z = ch("step"); break;
		case K::Block: n->v = list("stmts"); n->x = ch("value"); break;
		case K::Binary: n->s = str_of(skl_get(v, "op")); n->x = ch("left"); n->y = ch("right"); break;
		case K::Unary: n->s = str_of(skl_get(v, "op")); n->x = ch("operand"); break;
		case K::Call: n->x = ch("callee"); n->v = list("args"); break;
		case K::NamedArg: n->s = str_of(skl_get(v, "name")); n->x = ch("value"); break;
		case K::Method: n->x = ch("receiver"); n->s = str_of(skl_get(v, "name")); n->v = list("args"); break;
		case K::Field: n->x = ch("object"); n->s = str_of(skl_get(v, "name")); break;
		case K::Index: n->x = ch("tensor"); n->y = ch("index"); break;
		case K::Std: n->s = str_of(skl_get(v, "name")); break;
		case K::Number: n->s = str_of(skl_get(v, "text")); break;
		case K::String: n->s = unescape(str_of(skl_get(v, "text"))); break;
		case K::Bool: { const skl_value *b = skl_get(v, "value"); n->flag = b && b->num != 0; break; }
		case K::Name: n->s = str_of(skl_get(v, "name")); break;
		case K::Array: n->v = list("items"); break;
		case K::Record: n->v = list("fields"); break;
		case K::FieldInit: n->s = str_of(skl_get(v, "name")); if (skl_get(v, "quoted")) { n->s = unescape(n->s); n->flag = true; }   /* (flag: written as a string) */ n->x = ch("value"); break;
		}
		return n;
	}
};

bool read_file(const std::string &path, std::string &out)
{
	std::ifstream in(path, std::ios::binary);
	if (!in) return false;
	std::stringstream ss;
	ss << in.rdbuf();
	out = ss.str();
	return !in.bad();
}

std::string dir_of(const std::string &path)
{
	size_t p = path.rfind('/');
	return p == std::string::npos ? std::string(".") : p == 0 ? std::string("/") : path.substr(0, p);
}

std::string canonical(const std::string &path)
{
	char buf[PATH_MAX];
	return realpath(path.c_str(), buf) ? std::string(buf) : std::string();
}

struct Loader {
	Module &m;
	std::map<std::string, File *> by_path;   /* canonical path -> file */
	std::vector<std::string> stack;          /* canonical paths being loaded */
	std::vector<std::string> stack_names;

	Diag diag(const char *phase, const File *f, int line, int col, const std::string &msg)
	{
		Diag d;
		d.severity = "error"; d.phase = phase; d.file = f ? f->path : ""; d.line = line; d.col = col; d.message = msg;
		return d;
	}

	/* parse src into a new file; null on a parse error (reported) */
	File *parse(const std::string &path, const std::string &src)
	{
		m.files.emplace_back(new File);
		File *f = m.files.back().get();
		f->path = path;
		f->dir = dir_of(path);
		f->src = src;
		skl_error err;
		memset(&err, 0, sizeof err);
		skl_result *r = skl_parse(f->src.data(), f->src.size(), &err);
		if (!r) {
			std::string msg = err.kind == SKL_ERR_NOMEM ? "out of memory while parsing" : err.kind == SKL_ERR_DEPTH ? "the source is nested too deeply" :
				std::string("expected ") + err.expected + ", found " + err.found;
			if (err.kind != SKL_ERR_NOMEM && err.kind != SKL_ERR_DEPTH) {
				std::string h = body_hint(f->src, err.offset, err.expected);
				size_t p = err.offset;   /* (a statement after a block, without its `;`) */
				while (p > 0 && isspace((unsigned char)f->src[p - 1])) p--;
				if (h.empty() && p > 0 && f->src[p - 1] == '}' && strstr(err.expected, "\";\"") && p < err.offset)
					h = "; a statement ends with `;`, also when it ends with a block: `let z = foreach (…) { … };`";
				if (!h.empty() && h[0] == '!') msg = h.substr(1); else msg += h;
			}
			m.diags.push_back(diag("parse", f, (int)err.line, (int)err.column, msg));
			return nullptr;
		}
		Conv c{ f };
		f->prog = c.node(skl_result_value(r));
		skl_result_free(r);
		if (!f->prog || f->prog->k != K::Program) { m.diags.push_back(diag("parse", f, 1, 1, "the parser returned no program")); return nullptr; }
		size_t before = m.diags.size();
		removed(f, f->prog);
		return m.diags.size() == before ? f : nullptr;
	}
	/* syntax that is recognised only to say it is gone: yield k => v (keyed yields, removed in round 77) */
	void removed(File *f, Node *n)
	{
		if (!n) return;
		if (n->k == K::Yield && n->y) {
			m.diags.push_back(diag("parse", f, n->line, n->col, "yield k => v: keyed yields were removed (round 77); write positions through brackets: "
				"x[k] += v (or x[k] = v, x[k] = maximum(x[k], v)) inside a parallel foreach, x declared before the loop with its size and starting values"));
			return;
		}
		removed(f, n->x); removed(f, n->y); removed(f, n->z);
		for (Node *c : n->v) removed(f, c);
	}

	/* the use statements of a tree, at any scope level, in source order */
	static void use_nodes(Node *n, std::vector<Node *> &out)
	{
		if (!n) return;
		if (n->k == K::Use) { out.push_back(n); return; }
		use_nodes(n->x, out); use_nodes(n->y, out); use_nodes(n->z, out);
		for (Node *c : n->v) use_nodes(c, out);
	}
	/* ---- use "config.json" as cfg; (round 76): the document as source, a record literal: `let cfg = { ... };` at the use ---- */
	Node *mk(File *f, K k, const Node *at)
	{
		f->arena.emplace_back(new Node);
		Node *n = f->arena.back().get();
		n->k = k; n->file = f; n->line = at->line; n->col = at->col;
		return n;
	}
	/* a JSON value as a literal: numbers as written (weak int or weak float), strings, Bools, arrays (the list-literal rule makes them
	 * tensors or lists), objects as records (every key, null ones too: reading a null is an error naming the key and the file) */
	Node *json_node(File *f, const Node *at, const skj *v, const std::string &key, const std::string &file)
	{
		Node *n;
		switch (v->kind) {
		case SKJ_NUM: {
			n = mk(f, K::Number, at);
			char b[64];
			if (!v->b && v->num == std::floor(v->num) && std::fabs(v->num) < 9007199254740992.0) snprintf(b, sizeof b, "%lld", (long long)v->num);
			else { snprintf(b, sizeof b, "%.17g", v->num); if (!strpbrk(b, ".en")) strcat(b, ".0"); }
			n->s = b;
			if (n->s[0] == '-') {   /* (a negative number: the literal's negation, as the program would write it) */
				Node *u = mk(f, K::Unary, at); u->s = "-"; n->s.erase(0, 1); u->x = n; return u;
			}
			return n;
		}
		case SKJ_STR: n = mk(f, K::String, at); n->s = v->str ? v->str : ""; return n;
		case SKJ_BOOL: n = mk(f, K::Bool, at); n->flag = v->b; return n;
		case SKJ_ARR: {
			n = mk(f, K::Array, at);
			int k = 0;
			for (const skj *c = v->child; c; c = c->next, k++) {
				Node *e = json_node(f, at, c, key + "[" + std::to_string(k) + "]", file);
				if (e->k == K::Std && e->s == "#null") return e;   /* (a list holding a null: reading the list reads the null) */
				n->v.push_back(e);
			}
			return n;
		}
		case SKJ_OBJ: {
			n = mk(f, K::Record, at);
			for (const skj *c = v->child; c; c = c->next) {
				Node *fi = mk(f, K::FieldInit, at);
				fi->s = c->key ? c->key : "";
				fi->x = json_node(f, at, c, key.empty() ? fi->s : key + "." + fi->s, file);
				n->v.push_back(fi);
			}
			return n;
		}
		default:   /* null: std.#null, which says so when read */
			n = mk(f, K::Std, at); n->s = "#null"; n->s2 = key + " is null in " + file + "; Skein has no null value";
			return n;
		}
	}
	bool json_use(File *f, Node *it, const std::string &p, const std::string &c, const std::string &src)
	{
		bool json = p.size() > 5 && p.compare(p.size() - 5, 5, ".json") == 0;
		if (!json && it->s2.empty()) return false;
		if (!json) { m.diags.push_back(diag("load", f, it->line, it->col, "use \"" + it->s + "\" as " + it->s2 + ": only a JSON file is imported as a value (a .skein file's names are imported, use \"f.skein\" a, b;)")); return true; }
		if (it->s2.empty() || it->flag) { m.diags.push_back(diag("load", f, it->line, it->col, "use \"" + it->s + "\": a JSON file is imported as one value, named: use \"" + it->s + "\" as cfg;")); return true; }
		tf::Json j;
		if (!j.parse(src.c_str())) { m.diags.push_back(diag("load", f, it->line, it->col, "use \"" + it->s + "\": not JSON")); return true; }
		m.files.emplace_back(new File);   /* (one of the build's inputs, as a used .skein file is) */
		File *g = m.files.back().get();
		g->path = p; g->dir = dir_of(p); g->src = src;
		by_path[c] = g;
		Node *value = json_node(f, it, j.v, "", it->s);
		it->k = K::Let; it->s = it->s2; it->s2.clear(); it->strs.clear(); it->x = value;   /* let cfg = { ... }; */
		return true;
	}

	/* the files f uses, loaded depth first */
	void uses_of(File *f)
	{
		std::vector<Node *> all;
		use_nodes(f->prog, all);
		for (Node *it : all) {
			std::string p = it->s.empty() || it->s[0] == '/' ? it->s : f->dir + "/" + it->s;
			std::string c = canonical(p);
			std::string src;
			if (c.empty() || !read_file(c, src)) {
				m.diags.push_back(diag("load", f, it->line, it->col, "cannot read \"" + it->s + "\" (" + p + ")"));
				f->uses.push_back({ it, nullptr });
				continue;
			}
			if (json_use(f, it, p, c, src)) continue;
			for (size_t i = 0; i < stack.size(); i++) {
				if (stack[i] != c) continue;
				std::string cyc;
				for (size_t j = i; j < stack.size(); j++) cyc += stack_names[j] + " -> ";
				cyc += it->s;
				m.diags.push_back(diag("load", f, it->line, it->col, "use cycle: " + cyc));
				f->uses.push_back({ it, nullptr });
				goto next;
			}
			{
				auto known = by_path.find(c);
				if (known != by_path.end()) { f->uses.push_back({ it, known->second }); continue; }
				File *g = parse(p, src);
				if (!g) { f->uses.push_back({ it, nullptr }); continue; }
				by_path[c] = g;
				f->uses.push_back({ it, g });
				stack.push_back(c); stack_names.push_back(it->s);
				uses_of(g);
				stack.pop_back(); stack_names.pop_back();
			}
		next:;
		}
	}
};

} // namespace

Node *Module::std_func(const std::string &name) const
{
	if (!std) return nullptr;
	auto it = std->funcs.find(name);
	return it == std->funcs.end() ? nullptr : it->second;
}

std::unique_ptr<Module> load(const char *path, const char *src, size_t len)
{
	std::unique_ptr<Module> m(new Module);
	Loader L{ *m, {}, {}, {} };
	m->std = L.parse("<std>", std::string(SKL_STD_SOURCE, sizeof SKL_STD_SOURCE - 1));
	std::string p = path ? path : "<input>";
	File *f = L.parse(p, std::string(src, len));
	m->main = f;
	if (!f) return m;
	std::string c = path ? canonical(path) : std::string();
	if (!c.empty()) L.by_path[c] = f;
	L.stack.push_back(c.empty() ? std::string("<input>") : c);
	L.stack_names.push_back(p);
	L.uses_of(f);
	for (const Diag &d : m->diags) if (d.phase == "parse") return m;   /* a later phase never starts while an earlier one has errors */
	check(*m);
	return m;
}

static std::string jstr(const std::string &s)
{
	std::string o = "\"";
	for (unsigned char c : s) {
		if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
		else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
		else o += (char)c;
	}
	return o + "\"";
}

std::string diags_json(const std::vector<Diag> &ds)
{
	std::string o = "[";
	for (size_t i = 0; i < ds.size(); i++) {
		const Diag &d = ds[i];
		if (i) o += ",";
		o += "{\"severity\":" + jstr(d.severity) + ",\"phase\":" + jstr(d.phase) + ",\"file\":" + jstr(d.file) + ",\"line\":" + std::to_string(d.line) +
			",\"column\":" + std::to_string(d.col) + ",\"message\":" + jstr(d.message) + "}";
	}
	return o + "]";
}

/* (round 94) the main file's named functions as JSON, for the generators of typed facades: name, the comment lines right above it, the
 * parameters (name, the declared type as written, whether it has a default) and, for a function whose body is a lambda (a model of a config:
 * decoder(cfg) => (tokens: i64[b, t], ...) => ...), the lambda's parameters; "doc" at the top: the file's leading comment after the licence line */
static std::string type_text(const Node *t)
{
	if (!t) return "";
	std::string o = t->s;
	if (t->flag) { o += "["; for (size_t i = 0; i < t->strs.size(); i++) o += (i ? ", " : "") + t->strs[i]; o += "]"; }
	return o;
}
static std::vector<std::string> lines_of(const std::string &src)
{
	std::vector<std::string> v;
	size_t a = 0;
	while (a <= src.size()) { size_t e = src.find('\n', a); if (e == std::string::npos) e = src.size(); v.push_back(src.substr(a, e - a)); a = e + 1; }
	return v;
}
static std::string comment_above(const std::vector<std::string> &ls, int line)
{
	std::vector<std::string> got;
	for (int i = line - 2; i >= 0 && i < (int)ls.size(); i--) {
		size_t k = ls[(size_t)i].find_first_not_of(" \t");
		if (k == std::string::npos || ls[(size_t)i].compare(k, 2, "//") != 0) break;
		std::string c = ls[(size_t)i].substr(k + 2);
		if (!c.empty() && c[0] == ' ') c.erase(0, 1);
		got.insert(got.begin(), c);
	}
	std::string o;
	for (size_t i = 0; i < got.size(); i++) o += (i ? "\n" : "") + got[i];
	return o;
}
static std::string params_json(const std::vector<Node *> &ps)
{
	std::string o = "[";
	for (size_t i = 0; i < ps.size(); i++) {
		const Node *p = ps[i];
		o += (i ? "," : "") + std::string("{\"name\":") + jstr(p->s) + ",\"type\":" + jstr(type_text(p->y)) + ",\"default\":" + (p->z ? "true" : "false") + "}";
	}
	return o + "]";
}
std::string signatures_json(const Module &m)
{
	const File *f = m.main;
	std::vector<std::string> ls = lines_of(f->src);
	std::string doc;
	{
		std::vector<std::string> got;
		size_t i = 0;
		if (i < ls.size() && ls[i].find("SPDX") != std::string::npos) i++;
		for (; i < ls.size() && ls[i].compare(0, 2, "//") == 0; i++) { std::string c = ls[i].substr(2); if (!c.empty() && c[0] == ' ') c.erase(0, 1); got.push_back(c); }
		for (size_t k = 0; k < got.size(); k++) doc += (k ? "\n" : "") + got[k];
	}
	std::string o = "{\"doc\":" + jstr(doc) + ",\"functions\":[";
	bool first = true;
	for (const Node *it : f->prog->v) {
		if (it->k != K::Func || it->s.empty() || it->s[0] == '_') continue;
		o += (first ? "" : ",") + std::string("{\"name\":") + jstr(it->s) + ",\"line\":" + std::to_string(it->line) + ",\"doc\":" + jstr(comment_above(ls, it->line)) +
			",\"params\":" + params_json(it->v);
		if (it->x && it->x->k == K::Lambda) o += ",\"returns\":{\"params\":" + params_json(it->x->v) + "}";
		o += "}";
		first = false;
	}
	return o + "]}";
}

/* ---- the one error format's excerpt (round 76; shared by the checker and the interpreter, round 77) ---- */
int tok_end(const Node *n)   /* the column after n's text, on its first line (approximate for strings with escapes) */
{
	if (!n) return 0;
	int c = n->col;
	int e;
	switch (n->k) {
	case K::Name: case K::Number: e = c + (int)n->s.size(); break;
	case K::String: e = c + (int)n->s.size() + 2; break;
	case K::Bool: e = c + (n->flag ? 4 : 5); break;
	case K::Std: e = c + 4 + (int)n->s.size(); break;
	case K::Index: e = tok_end(n->y) + 1; break;
	case K::Call: e = n->v.empty() ? tok_end(n->x) + 2 : tok_end(n->v.back()) + 1; break;
	case K::Field: e = tok_end(n->x) + (n->s2 == "[]" ? 4 : 1) + (int)n->s.size(); break;   /* (r.f, or r["f"]) */
	case K::Binary: case K::NamedArg: e = tok_end(n->y ? n->y : n->x); break;
	case K::Unary: e = tok_end(n->x); break;
	case K::Ternary: e = tok_end(n->z); break;
	case K::Array: case K::Record: e = n->v.empty() ? c + 2 : tok_end(n->v.back()) + 1; break;
	case K::FieldInit: e = tok_end(n->x); break;
	default: e = c + 1; break;
	}
	return n->paren ? e + 1 : e;
}
void span_start(const Node *n, int &line, int &col)
{
	if (!n) return;
	if (n->line > 0 && (n->line < line || (n->line == line && n->col < col))) { line = n->line; col = n->col; }
	for (const Node *c : { n->x, n->y, n->z }) if (c && n->k != K::Foreach && n->k != K::Lambda) span_start(c, line, col);
	if (n->k == K::Call || n->k == K::Array || n->k == K::Record) for (const Node *c : n->v) span_start(c, line, col);
}
/* the source line `line` of f with columns [col, end) underlined ("" when the line is not in f) */
std::string underline(const File *f, int line, int col, int end)
{
	if (!f || line <= 0) return "";
	const std::string &src = f->src;
	size_t p = 0;
	for (int l = 1; l < line && p != std::string::npos; l++) { p = src.find('\n', p); if (p != std::string::npos) p++; }
	if (p == std::string::npos) return "";
	size_t q = src.find('\n', p);
	std::string text = src.substr(p, q == std::string::npos ? std::string::npos : q - p);
	if (end <= col || end > (int)text.size() + 1) end = (int)text.size() + 1;
	std::string under(col > 1 ? (size_t)(col - 1) : 0, ' ');
	for (size_t k = 0; k < under.size() && k < text.size(); k++) if (text[k] == '\t') under[k] = '\t';
	return "\n  " + text + "\n  " + under + std::string((size_t)std::max(1, end - col), '^');
}
std::string excerpt(const Node *operand)
{
	if (!operand || !operand->file || operand->line <= 0) return "";
	int line = INT_MAX, col = INT_MAX;
	span_start(operand, line, col);
	if (operand->paren && col > 1) col--;
	return underline(operand->file, line, col, operand->line == line ? tok_end(operand) : INT_MAX / 2);
}

/* where needle first appears after the text of `after` (a method's or field's name after its object): false when not found */
bool after_pos(const Node *after, const std::string &needle, int &line, int &col)
{
	if (!after || !after->file || after->line <= 0) return false;
	const std::string &src = after->file->src;
	size_t p = 0;
	for (int l = 1; l < after->line && p != std::string::npos; l++) { p = src.find('\n', p); if (p != std::string::npos) p++; }
	if (p == std::string::npos) return false;
	size_t q = src.find(needle, p + (size_t)std::max(0, tok_end(after) - 1));
	if (q == std::string::npos) return false;
	line = 1; size_t ls = 0;
	for (size_t k = 0; k < q; k++) if (src[k] == '\n') { line++; ls = k + 1; }
	col = (int)(q - ls) + 1;
	return true;
}

} // namespace lang
} // namespace sk
