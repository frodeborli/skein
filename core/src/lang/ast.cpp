// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang: the generated parser's tree as Nodes, and the loader (`use`: files relative to the importing file, read once each, cycles
 * found over the import graph before anything is evaluated). */
#include "lang.h"
#include "lang_std.h"
#include "skl.h"
#include <climits>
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
		o += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c;
	}
	return o;
}

const std::map<std::string, K> &kinds()
{
	static const std::map<std::string, K> m = {
		{ "program", K::Program }, { "use", K::Use }, { "func", K::Func }, { "let", K::Let }, { "bind", K::Bind }, { "lambda", K::Lambda },
		{ "param", K::Param }, { "type", K::Type }, { "foreach", K::Foreach }, { "merge_rule", K::MergeRule }, { "yield", K::Yield },
		{ "assign", K::Assign }, { "expr_stmt", K::ExprStmt }, { "if", K::If }, { "block", K::Block }, { "ternary", K::Ternary },
		{ "binary", K::Binary }, { "unary", K::Unary }, { "call", K::Call }, { "named_arg", K::NamedArg }, { "method", K::Method },
		{ "field", K::Field }, { "index", K::Index }, { "at", K::At }, { "range", K::Range }, { "ellipsis", K::Ellipsis },
		{ "number", K::Number }, { "string", K::String }, { "bool", K::Bool }, { "name", K::Name }, { "last", K::Last },
		{ "array", K::Array }, { "record", K::Record }, { "field_init", K::FieldInit },
	};
	return m;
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
		case K::Use: n->s = unescape(str_of(skl_get(v, "path"))); n->strs = strs("only", &n->flag); break;
		case K::Func: n->s = str_of(skl_get(v, "name")); n->v = list("params"); n->x = ch("body"); break;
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
		case K::Yield: n->y = ch("key"); n->x = ch("value"); break;
		case K::Assign: n->s = str_of(skl_get(v, "op")); n->x = ch("target"); n->y = ch("value"); break;
		case K::ExprStmt: n->x = ch("expr"); break;
		case K::If: case K::Ternary: n->x = ch("cond"); n->y = ch("then"); n->z = ch("else"); break;
		case K::Block: n->v = list("stmts"); n->x = ch("value"); break;
		case K::Binary: n->s = str_of(skl_get(v, "op")); n->x = ch("left"); n->y = ch("right"); break;
		case K::Unary: n->s = str_of(skl_get(v, "op")); n->x = ch("operand"); break;
		case K::Call: n->x = ch("callee"); n->v = list("args"); break;
		case K::NamedArg: n->s = str_of(skl_get(v, "name")); n->x = ch("value"); break;
		case K::Method: n->x = ch("receiver"); n->s = str_of(skl_get(v, "name")); n->v = list("args"); break;
		case K::Field: n->x = ch("object"); n->s = str_of(skl_get(v, "name")); break;
		case K::Index:
			n->x = ch("tensor"); n->v = list("items");
			if (n->v.size() == 1 && n->v[0]->k == K::Range) return range(n, n->v[0]);
			break;
		case K::At: n->x = ch("expr"); break;
		case K::Range: n->x = ch("start"); n->y = ch("stop"); break;
		case K::Number: n->s = str_of(skl_get(v, "text")); break;
		case K::String: n->s = unescape(str_of(skl_get(v, "text"))); break;
		case K::Bool: { const skl_value *b = skl_get(v, "value"); n->flag = b && b->num != 0; break; }
		case K::Name: n->s = str_of(skl_get(v, "name")); break;
		case K::Array: n->v = list("items"); break;
		case K::Record: n->v = list("fields"); break;
		case K::FieldInit: n->s = str_of(skl_get(v, "name")); n->x = ch("value"); break;
		case K::Ellipsis: case K::Last: break;
		}
		return n;
	}

	Node *make(K k, const Node *at)
	{
		f->arena.emplace_back(new Node);
		Node *n = f->arena.back().get();
		n->k = k; n->file = f; n->line = at->line; n->col = at->col;
		return n;
	}
	Node *clone(const Node *x)
	{
		if (!x) return nullptr;
		f->arena.emplace_back(new Node(*x));
		Node *n = f->arena.back().get();
		n->x = clone(x->x); n->y = clone(x->y); n->z = clone(x->z);
		for (Node *&c : n->v) c = clone(c);
		for (Node *&c : n->binds) c = clone(c);
		return n;
	}

	/* x[a..b] is x.from(a).first(b - a) (LANGUAGE.md): two method nodes at the range's position, marked (s2 "range") so that LAST inside a
	 * and b means the last position of x's first axis */
	Node *range(Node *index, Node *r)
	{
		Node *from = make(K::Method, r);
		from->s = "from"; from->s2 = "range"; from->x = index->x; from->v = { r->x };
		Node *len = make(K::Binary, r);
		len->s = "-"; len->x = r->y; len->y = clone(r->x); len->paren = true;
		Node *first = make(K::Method, r);
		first->s = "first"; first->s2 = "range"; first->x = from; first->v = { len };
		first->paren = index->paren;
		return first;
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
			m.diags.push_back(diag("parse", f, (int)err.line, (int)err.column, msg));
			return nullptr;
		}
		Conv c{ f };
		f->prog = c.node(skl_result_value(r));
		skl_result_free(r);
		if (!f->prog || f->prog->k != K::Program) { m.diags.push_back(diag("parse", f, 1, 1, "the parser returned no program")); return nullptr; }
		return f;
	}

	/* the files f uses, loaded depth first */
	void uses_of(File *f)
	{
		for (Node *it : f->prog->v) {
			if (it->k != K::Use) continue;
			std::string p = it->s.empty() || it->s[0] == '/' ? it->s : f->dir + "/" + it->s;
			std::string c = canonical(p);
			std::string src;
			if (c.empty() || !read_file(c, src)) {
				m.diags.push_back(diag("load", f, it->line, it->col, "cannot read \"" + it->s + "\" (" + p + ")"));
				f->uses.push_back({ it, nullptr });
				continue;
			}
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

} // namespace lang
} // namespace sk
