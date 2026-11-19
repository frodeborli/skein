// SPDX-License-Identifier: MIT OR Apache-2.0
/* A model directory: the weights as safetensors and config.json, whose "skein" section is the graph (sk_save to a directory, sk_load of one).
 *
 * The graph is written as libskein builds it: a list of nodes in topological order, each the operation's name, its operands (indices of earlier
 * nodes), its type and the integer and float arguments of the node ("iv", "fv"), or for a named operation its attributes. Captured tensors are
 * weights: a reference by name into the safetensors files (the name of the tensor in the checkpoint it was mapped from, its label, or a made-up
 * one). Nodes with a decomposition (an imported ONNX operator) are written as their decomposition; opaque ones cannot be written. A scan, a
 * while_loop and a cond are written with their bodies (the body's nodes are in the same list; its parameters are "param" nodes; a while_loop as
 * its caller made it: its carries, without the iteration counter and the stacks of a bounded loop, which loading makes again; a custom_vjp is
 * written as its function). Loading rebuilds every node and checks its type
 * against the type inference of this libskein: the same graph, or an error. The version of the section ("version": 1) changes when the encoding of
 * a node does. Also kept: the graph's settings (sk_graph_config), its metadata and dimension bounds; its backend is recorded, not restored. */
#include "tensorfile.h"
#include "graph.h"
#include "mapped.h"
#include "build.h"
#include "place/json.h"
#include <cinttypes>
#include <cmath>
#include <set>
#include <sys/stat.h>
#include <cerrno>
#include <unordered_map>

namespace sk {
namespace tf {

namespace {

constexpr int VERSION = 1;

const char *dt_or_null(int dt, std::string &buf) { buf = dt < 0 ? "null" : jstr(sk_dtype_name((sk_dtype)dt)); return buf.c_str(); }

int dt_parse(const skj *v)
{
	if (!v || v->kind != SKJ_STR) return -1;
	for (int t = 0; t < SK_DTYPE_COUNT; t++) if (!strcmp(sk_dtype_name((sk_dtype)t), v->str)) return t;
	return -2;
}

std::string hexf(double d) { char b[64]; snprintf(b, sizeof b, "%a", d); return b; }
double unhexf(const char *s) { return strtod(s, nullptr); }

std::string ivs(const int64_t *v, size_t n)
{
	std::string o;
	for (size_t i = 0; i < n; i++) { if (i) o += ","; o += std::to_string(v[i]); }
	return o;
}
std::vector<int64_t> univs(const char *s)
{
	std::vector<int64_t> v;
	while (s && *s) { char *e; v.push_back(strtoll(s, &e, 10)); s = *e == ',' ? e + 1 : e; if (e == s && *e != ',') break; }
	return v;
}

std::string attr_json(const sk_attr &a)
{
	std::string t;
	switch (a.kind) {
	case SK_ATTR_INT: return "{\"int\":\"" + std::to_string(a.u.i) + "\"}";
	case SK_ATTR_FLOAT: return "{\"float\":\"" + hexf(a.u.f) + "\"}";
	case SK_ATTR_BOOL: return std::string("{\"bool\":") + (a.u.b ? "true" : "false") + "}";
	case SK_ATTR_STRING: return "{\"string\":" + jstr(a.u.s) + "}";
	case SK_ATTR_DTYPE: return "{\"dtype\":" + jstr(sk_dtype_name(a.u.dtype)) + "}";
	case SK_ATTR_INTS: return "{\"ints\":\"" + ivs(a.u.ints.data, a.u.ints.count) + "\"}";
	default: return "";
	}
}

struct Writer {
	sk_context *ctx;
	std::string nodes;
	size_t count = 0;
	std::unordered_map<const sk_expr *, size_t> idx;
	std::unordered_map<const sk_expr *, size_t> param_of;     /* a scan body's hoisted parameter -> the node of its operand */
	std::map<const sk_expr *, std::vector<bld::Ref>> decomposed;   /* external nodes -> their decomposition */
	std::vector<const sk_expr *> tensors;                     /* the captured tensors, in order */
	std::map<const sk_expr *, std::string> tensor_name;
	std::set<std::string> taken;
	std::map<std::string, std::shared_ptr<Source>> origins;

	size_t emit(const std::string &body, const sk_expr *x)
	{
		std::string s = "{" + body;
		if (x && x->label) s += ",\"label\":" + jstr(x->label);
		nodes += (count ? ",\n" : "") + s + "}";
		return count++;
	}

	std::string type_json(const Type &t)
	{
		std::string b;
		std::string o = std::string(",\"dtype\":") + dt_or_null(t.dtype, b);
		if (t.weak) o += ",\"weak\":" + std::to_string(t.weak);
		if (t.ndim < 0) return o + ",\"shape\":null";
		return o + ",\"shape\":" + jints(std::vector<int64_t>(t.dims, t.dims + t.ndim));
	}

	/* a name for a captured tensor: its label, the name it has in the safetensors file it maps, or a made-up one */
	std::string name_for(const sk_expr *x)
	{
		std::string n;
		if (x->label) n = x->label;
		if (n.empty() && x->origin_path) {
			std::string path = x->origin_path, err;
			auto it = origins.find(path);
			if (it == origins.end()) {
				std::shared_ptr<Source> s;
				if (!ends_with_(path, ".npy") && !ends_with_(path, ".npz")) s = source(path, err);
				it = origins.emplace(path, s).first;
			}
			if (it->second) for (const Rec &r : it->second->recs) if (r.file == path && r.off == x->origin_off && !r.method) { n = r.name; break; }
		}
		if (n.empty()) n = "skein.tensor." + std::to_string(tensors.size());
		std::string base = n;
		for (int k = 2; taken.count(n); k++) n = base + "#" + std::to_string(k);
		taken.insert(n);
		return n;
	}
	static bool ends_with_(const std::string &s, const char *suf) { size_t n = strlen(suf); return s.size() >= n && !s.compare(s.size() - n, n, suf); }

	/* the decomposition of an external node with one */
	const std::vector<bld::Ref> &decompose(const sk_expr *x)
	{
		auto it = decomposed.find(x);
		if (it != decomposed.end()) return it->second;
		if (x->op == SKOP_CUSTOM_VJP) {   /* its function (the gradient it carries is not written) */
			std::vector<sk_expr *> ops(x->in, x->in + x->n), outs;
			if (!ctl_decompose(ctx, x, ops, outs)) bld::raise_last();
			std::vector<bld::Ref> r;
			for (sk_expr *e : outs) r.push_back(bld::Ref(e));
			return decomposed[x] = r;
		}
		if (!x->ext || !x->ext->decompose) bld::raise(SK_E_UNSUPPORTED, "save(): the graph has the opaque node '%s' (only the backend that claims it runs it): it cannot be written", x->ext ? x->ext->name.c_str() : "?");
		std::vector<sk_expr *> outs(x->ext->outputs.size() ? x->ext->outputs.size() : 1, nullptr);
		if (x->ext->decompose(x->ext->user_data, ctx, (const sk_expr *const *)x->in, x->n, x->ext->attrs.v.data(), x->ext->attrs.v.size(), outs.data(), x->ext->outputs.size()) != SK_OK) bld::raise_last();
		std::vector<bld::Ref> r;
		for (sk_expr *e : outs) r.push_back(bld::Ref(e));
		return decomposed[x] = r;
	}

	/* a node written as its decomposition (an external node; custom_vjp: its function) */
	static bool is_opaque(const sk_expr *x) { return x->op == SKOP_EXTERNAL || x->op == SKOP_CUSTOM_VJP; }

	/* a node with a body (scan, while_loop, cond): its explicit parameters (written as "param" nodes), the hoisted ones (the node's last nf
	 * operands stand for them), the body's roots that are written; false: no body */
	struct Body { std::vector<sk_expr *> params, hoisted, roots; uint32_t nf = 0; };
	static bool body_of(const sk_expr *x, Body &b)
	{
		if (x->op == SKOP_SCAN) {
			ScanView v;
			scan_view(x, v);
			if (v.nf != x->n - v.nc - v.nx) bld::raise(SK_E_INTERNAL, "save(): a scan's operands do not match its body");
			b.params.assign(v.params.begin(), v.params.begin() + v.nc + v.nx);
			b.hoisted.assign(v.params.begin() + v.nc + v.nx, v.params.end());
			b.roots.assign(v.roots.begin(), v.roots.begin() + v.nc + v.ny);
			b.nf = v.nf;
			return true;
		}
		if (x->op != SKOP_WHILE_LOOP && x->op != SKOP_COND) return false;
		CtlView v;
		ctl_view(x, v);
		uint32_t nu = x->op == SKOP_WHILE_LOOP && v.counter >= 0 ? (uint32_t)v.counter : v.n0;   /* (a while_loop's carries before the counter) */
		b.params.assign(v.params.begin(), v.params.begin() + nu);
		b.hoisted.assign(v.params.begin() + v.n0, v.params.end());
		b.roots.assign(v.roots.begin(), v.roots.begin() + (x->op == SKOP_WHILE_LOOP ? 1 + nu : 2 * v.nout));
		b.nf = v.nf;
		return true;
	}

	size_t visit(const sk_expr *root)
	{
		/* iterative depth first: operands (and a scan's body) before the node */
		std::vector<std::pair<const sk_expr *, int>> st{ { root, 0 } };
		while (!st.empty()) {
			const sk_expr *x = st.back().first;
			int &phase = st.back().second;
			if (idx.count(x)) { st.pop_back(); continue; }
			if (x->op == SKOP_CALLBACK) bld::raise(SK_E_UNSUPPORTED, "save(): the graph has a callback (the program's own code): it cannot be saved");
			if (phase == 0) {
				phase = 1;
				std::vector<const sk_expr *> deps;
				if (x->op == SKOP_RESULT && is_opaque(x->in[0])) deps.push_back(decompose(x->in[0])[x->iv[0]].p);
				else if (is_opaque(x)) { /* reached through its results only */ }
				else {
					for (uint32_t k = 0; k < x->n; k++) deps.push_back(x->in[k]);
					Body bd;
					if (body_of(x, bd)) deps.insert(deps.end(), bd.roots.begin(), bd.roots.end());
				}
				for (auto it = deps.rbegin(); it != deps.rend(); ++it) if (!idx.count(*it)) st.push_back({ *it, 0 });
				continue;
			}
			st.pop_back();
			idx[x] = node(x);
		}
		return idx.at(root);
	}

	std::string ins_json(const sk_expr *x, uint32_t n)
	{
		std::string o = ",\"in\":[";
		for (uint32_t k = 0; k < n; k++) { if (k) o += ","; o += std::to_string(idx.at(x->in[k])); }
		return o + "]";
	}

	size_t node(const sk_expr *x)
	{
		auto pf = param_of.find(x);
		if (pf != param_of.end()) return pf->second;
		const char *name = op_names[x->op];
		if (x->op == SKOP_RESULT && is_opaque(x->in[0])) return idx.at(decompose(x->in[0])[x->iv[0]].p);
		if (x->op == SKOP_INPUT) {
			std::string o = "\"op\":\"input\",\"name\":" + jstr(x->name ? x->name : "") + type_json(x->t);
			if (x->dim_names) {
				o += ",\"dim_names\":[";
				for (int a = 0; a < x->t.ndim; a++) o += (a ? "," : "") + (x->dim_names[a] ? jstr(x->dim_names[a]) : std::string("null"));
				o += "]";
			}
			return emit(o, x);
		}
		if (x->op == OP_TENSOR) {
			std::string n = name_for(x);
			tensor_name[x] = n;
			tensors.push_back(x);
			return emit("\"op\":\"tensor\",\"weight\":" + jstr(n) + type_json(x->t), x);
		}
		if (x->op == SKOP_EXTERNAL) bld::raise(SK_E_INTERNAL, "save(): an external node outside its results");
		if (x->op == SKOP_SCAN) {
			ScanView v;
			scan_view(x, v);
			std::string o = "\"op\":\"scan\"" + ins_json(x, x->n) + ",\"length\":" + std::to_string(v.length) + ",\"reverse\":" + (v.reverse ? "true" : "false") +
				",\"checkpoint\":" + (v.checkpoint ? "true" : "false") + ",\"ncarry\":" + std::to_string(v.nc) + ",\"nxs\":" + std::to_string(v.nx) + ",\"params\":[";
			for (uint32_t k = 0; k < v.nc + v.nx; k++) o += (k ? "," : "") + std::to_string(idx.at(v.params[k]));
			o += "],\"roots\":[";
			for (uint32_t k = 0; k < v.nc + v.ny; k++) o += (k ? "," : "") + std::to_string(idx.at(v.roots[k]));
			return emit(o + "]", x);
		}
		if (x->op == SKOP_WHILE_LOOP || x->op == SKOP_COND) {
			CtlView v;
			ctl_view(x, v);
			Body bd;
			body_of(x, bd);
			std::string o = "\"op\":" + jstr(name), in = ",\"in\":[", ps, rs;   /* in: while_loop's initial carries; cond's predicate and operands */
			for (size_t k = 0; k < (x->op == SKOP_WHILE_LOOP ? 0 : 1) + bd.params.size(); k++) in += (k ? "," : "") + std::to_string(idx.at(x->in[k]));
			for (size_t k = 0; k < bd.params.size(); k++) ps += (k ? "," : "") + std::to_string(idx.at(bd.params[k]));
			for (size_t k = 0; k < bd.roots.size(); k++) rs += (k ? "," : "") + std::to_string(idx.at(bd.roots[k]));
			o += in + "]";
			if (x->op == SKOP_WHILE_LOOP) o += ",\"max_trips\":" + std::to_string(v.max_trips);
			else o += ",\"nout\":" + std::to_string(v.nout);
			return emit(o + ",\"params\":[" + ps + "],\"roots\":[" + rs + "]", x);
		}
		if (SKOP_IS_NAMED(x->op)) {
			std::string o = "\"op\":" + jstr(name) + ins_json(x, x->n) + ",\"attrs\":{";
			bool first = true;
			for (const sk_attr &a : x->ext->attrs.v) {
				std::string j = attr_json(a);
				if (j.empty()) bld::raise(SK_E_UNSUPPORTED, "save(): the attribute '%s' of %s has a kind that is not written", a.name, name);
				o += (first ? "" : ",") + jstr(a.name) + ":" + j;
				first = false;
			}
			return emit(o + "}" + type_json(x->t), x);
		}
		if (x->op == SKOP_RESULT && x->in[0]->op == SKOP_SCAN) {
			ScanView v;
			scan_view(x->in[0], v);
			if (x->iv[0] >= (int64_t)(v.nc + v.ny)) bld::raise(SK_E_UNSUPPORTED, "save(): the graph reads the residuals of a scan (a gradient's): save the forward graph");
		}
		if (x->op == SKOP_RESULT && x->in[0]->op == SKOP_WHILE_LOOP) {
			CtlView v;
			ctl_view(x->in[0], v);
			if (v.counter >= 0 && x->iv[0] >= v.counter) bld::raise(SK_E_UNSUPPORTED, "save(): the graph reads the saved states of a while_loop (a gradient's): save the forward graph");
		}
		return emit("\"op\":" + jstr(name) + ins_json(x, x->n) + ",\"iv\":\"" + ivs(x->iv.data(), x->iv.size()) + "\",\"fv\":\"" + hexf(x->fv) + "\"" + type_json(x->t), x);
	}

	/* the bodies (scan, while_loop, cond): their parameters become "param" nodes, the hoisted ones the node's operands, before a body is visited */
	void prepare_scans(const std::vector<const sk_expr *> &roots)
	{
		std::vector<const sk_expr *> st(roots.begin(), roots.end());
		std::set<const sk_expr *> seen;
		std::vector<const sk_expr *> owners;
		while (!st.empty()) {
			const sk_expr *x = st.back();
			st.pop_back();
			if (!seen.insert(x).second) continue;
			for (uint32_t k = 0; k < x->n; k++) st.push_back(x->in[k]);
			Body bd;
			if (!body_of(x, bd)) continue;
			owners.push_back(x);
			st.insert(st.end(), bd.roots.begin(), bd.roots.end());
		}
		for (const sk_expr *x : owners) {
			Body bd;
			body_of(x, bd);
			for (const sk_expr *p : bd.params) if (!idx.count(p)) idx[p] = emit("\"op\":\"param\"" + type_json(p->t), nullptr);
		}
		for (const sk_expr *x : owners) {
			Body bd;
			body_of(x, bd);
			for (uint32_t k = 0; k < bd.nf; k++) idx[bd.hoisted[k]] = visit(x->in[x->n - bd.nf + k]);
		}
	}
};

} // namespace

/* the bytes of the captured tensors as host tensors for the writer */
static bool tensor_outs(sk_context *ctx, Writer &w, std::vector<Out> &outs, std::vector<DLManagedTensorVersioned *> &held)
{
	for (const sk_expr *x : w.tensors) {
		DLManagedTensorVersioned *t = x->tensor;
		std::vector<int64_t> shape(x->t.dims, x->t.dims + x->t.ndim);
		bool cont = true;
		if (t->dl_tensor.strides && !is_quant(x->t.dtype)) {
			int64_t acc = 1;
			for (int k = t->dl_tensor.ndim - 1; k >= 0; k--) { if (t->dl_tensor.shape[k] > 1 && t->dl_tensor.strides[k] != acc) cont = false; acc *= t->dl_tensor.shape[k]; }
		}
		if (!device_is_host(t->dl_tensor.device)) {
			DLManagedTensorVersioned *h = nullptr;
			if (sk_transfer(ctx, t, "cpu", &h) != SK_OK) return false;
			held.push_back(h);
			t = h;
		} else if (!cont) {
			ConstTensor *c = const_new(x->t.dtype, shape);
			size_t n = bytes_of(x->t.dtype, [&] { int64_t e = 1; for (int64_t d : shape) e *= d; return e; }());
			c->own = (uint8_t *)malloc(n ? n : 1);
			c->m.dl_tensor.data = c->own;
			c->m.flags = 0;
			if (copy_host(&c->m, t, "save()") != SK_OK) { const_deleter(&c->m); return false; }
			held.push_back(&c->m);
			t = &c->m;
		}
		outs.push_back({ w.tensor_name[x], t, x->t.dtype, shape });
	}
	return true;
}

sk_status model_save(const sk_graph *g, const std::string &dir, const std::map<std::string, std::string> &opts)
{
	Writer w;
	w.ctx = g->ctx;
	std::string ins, outs;
	try {
		std::vector<const sk_expr *> roots(g->outs.begin(), g->outs.end());
		w.prepare_scans(roots);
		for (size_t i = 0; i < g->outs.size(); i++) { size_t k = w.visit(g->outs[i]); outs += (i ? "," : "") + std::string("{\"name\":") + jstr(g->out_names[i]) + ",\"node\":" + std::to_string(k) + "}"; }
		/* the inputs the written nodes use, in the graph's order (an input only an ONNX node used, not its decomposition, is gone: GroupQueryAttention's total_sequence_length) */
		for (size_t i = 0; i < g->ins.size(); i++) {
			auto it = w.idx.find(g->ins[i]);
			if (it != w.idx.end()) ins += (ins.empty() ? "" : ",") + std::string("{\"name\":") + jstr(g->in_names[i]) + ",\"node\":" + std::to_string(it->second) + "}";
		}
	} catch (const bld::Fail &f) {
		return fail(f.st, "%s", f.msg.c_str());
	}
	struct stat st;
	if (stat(dir.c_str(), &st) != 0) {   /* (the directory and its missing parents, as mkdir -p and Python's os.makedirs) */
		for (size_t k = 1; k <= dir.size(); k++) {
			if (k < dir.size() && dir[k] != '/') continue;
			std::string part = dir.substr(0, k);
			if (stat(part.c_str(), &st) != 0 && mkdir(part.c_str(), 0777) != 0 && errno != EEXIST) return fail(SK_E_IO, "save(): cannot make the directory '%s'", part.c_str());
		}
	}
	/* the weights */
	std::vector<Out> touts;
	std::vector<DLManagedTensorVersioned *> held;
	std::vector<std::string> files;
	bool ok = tensor_outs(g->ctx, w, touts, held);
	auto ms = opts.find("max_shard_size");
	uint64_t max_shard = ms != opts.end() ? (uint64_t)strtoull(ms->second.c_str() + (ms->second[0] == '"'), nullptr, 10) : 0;
	if (ms != opts.end()) {   /* "5GB" as Hugging Face writes it */
		std::string v = ms->second;
		if (v.size() >= 2 && v[0] == '"') v = v.substr(1, v.size() - 2);
		char *end;
		double d = strtod(v.c_str(), &end);
		std::string u(end);
		for (char &c : u) c = (char)toupper((unsigned char)c);
		double m = u == "" || u == "B" ? 1 : u == "KB" ? 1e3 : u == "MB" ? 1e6 : u == "GB" ? 1e9 : u == "KIB" ? 1024.0 : u == "MIB" ? 1048576.0 : u == "GIB" ? 1073741824.0 : 0;
		max_shard = (uint64_t)(d * m);
	}
	if (ok) ok = write_safetensors(dir + "/model.safetensors", touts, {}, max_shard, &files);
	for (DLManagedTensorVersioned *t : held) if (t->deleter) t->deleter(t);
	if (!ok) return last_status();
	/* config.json: the Hugging Face fields given (option config, or the graph's metadata config.json), then the graph */
	std::string top;
	auto cfg = opts.find("config");
	std::string given = cfg != opts.end() ? cfg->second : "";
	for (const std::string &m : g->metadata) if (given.empty() && !m.compare(0, 12, "config.json=")) given = m.substr(12);
	if (!given.empty()) {
		Json j;
		if (!j.parse(given.c_str()) || j.v->kind != SKJ_OBJ) return fail(SK_E_INVALID_ARGUMENT, "save(): the option config must be a JSON object (the Hugging Face config.json fields)");
		size_t a = given.find('{'), b = given.rfind('}');
		std::string inner = given.substr(a + 1, b - a - 1);
		while (!inner.empty() && isspace((unsigned char)inner.back())) inner.pop_back();
		if (!inner.empty() && inner.find_first_not_of(" \t\r\n") != std::string::npos) top = inner + ",\n";
		if (skj_get(j.v, "skein")) return fail(SK_E_VALUE, "save(): the config has a section \"skein\" of its own");
	}
	std::string settings = "{\"kv\":[", stages;
	{
		std::lock_guard<std::mutex> l(g->config->mu);
		for (size_t i = 0; i < g->config->kv.size(); i++) settings += (i ? "," : "") + jstr(g->config->kv[i]);
		settings += "],\"stages\":{";
		bool first = true;
		for (auto &s : g->config->stage) {
			settings += (first ? "" : ",") + jstr(s.first) + ":[";
			for (size_t i = 0; i < s.second.size(); i++) settings += (i ? "," : "") + jstr(s.second[i]);
			settings += "]";
			first = false;
		}
		settings += "}}";
	}
	std::string meta = "[", dims = "[", bopts = "[";
	for (size_t i = 0; i < g->metadata.size(); i++) meta += (i ? "," : "") + jstr(g->metadata[i]);
	for (size_t i = 0; i < g->dims.size(); i++) dims += (i ? "," : "") + std::string("{\"name\":") + jstr(g->dims[i].name) + ",\"min\":" + std::to_string(g->dims[i].min) + ",\"typical\":" + std::to_string(g->dims[i].typical) + ",\"max\":" + std::to_string(g->dims[i].max) + "}";
	for (size_t i = 0; i < g->options.size(); i++) bopts += (i ? "," : "") + jstr(g->options[i]);
	std::string weights = files.size() > 1 ? "model.safetensors.index.json" : "model.safetensors";
	std::string doc = "{\n" + top + "\"skein\": {\"version\":" + std::to_string(VERSION) + ",\"libskein\":" + jstr(sk_version()) + ",\"weights\":" + jstr(weights) +
		",\"settings\":" + settings + ",\"metadata\":" + meta + "],\"dimensions\":" + dims + "],\"backend\":{\"name\":" + jstr(g->backend) + ",\"options\":" + bopts + "]}" +
		",\n\"graph\":{\"inputs\":[" + ins + "],\"outputs\":[" + outs + "],\"nodes\":[\n" + w.nodes + "\n]}}\n}\n";
	std::string path = dir + "/config.json";
	FILE *f = fopen(path.c_str(), "wb");
	ok = f && fwrite(doc.data(), 1, doc.size(), f) == doc.size();
	if (f && fclose(f) != 0) ok = false;
	return ok ? SK_OK : fail(SK_E_IO, "save(): could not write '%s'", path.c_str());
}

/* ---- loading ---- */

namespace {

struct Reader {
	sk_context *ctx;
	std::vector<sk_expr *> nodes;                            /* new references (NULL: a scan or a multi-output named node, see outs) */
	std::map<size_t, std::vector<sk_expr *>> outs;           /* the results of scans and named operations with several (new references) */
	std::map<std::string, sk_expr *> weights;                /* borrowed from the weights graph */
	int param_serial = 0;
	~Reader()
	{
		for (sk_expr *e : nodes) if (e) release(e);
		for (auto &o : outs) for (sk_expr *e : o.second) if (e) release(e);
	}

	[[noreturn]] void bad(size_t i, const char *what) { bld::raise(SK_E_VALUE, "load(): node %zu of the graph: %s", i, what); }

	sk_expr *at(size_t i, size_t k)
	{
		if (k >= i) bad(i, "an operand that is not an earlier node");
		if (!nodes[k]) bad(i, "an operand that is a node with several results (not one of them)");
		return nodes[k];
	}

	Type type_of(size_t i, const skj *n)
	{
		Type t;
		skj *d = skj_get(n, "dtype"), *s = skj_get(n, "shape"), *w = skj_get(n, "weak");
		t.dtype = d && d->kind == SKJ_STR ? dt_parse(d) : -1;
		if (t.dtype == -2) bad(i, "an unknown dtype");
		t.weak = (int)skj_int(w, 0);
		if (!s || s->kind != SKJ_ARR) { t.ndim = -1; return t; }
		if (s->n > MAX_NDIM) bad(i, "too many dimensions");
		t.ndim = (int)s->n;
		int a = 0;
		for (skj *e = s->child; e; e = e->next) t.dims[a++] = (int64_t)e->num;
		return t;
	}

	static bool same(const Type &a, const Type &b)
	{
		if (a.dtype != b.dtype || a.ndim != b.ndim) return false;
		for (int k = 0; k < a.ndim; k++) if (a.dims[k] != b.dims[k]) return false;
		return true;
	}

	void node(size_t i, const skj *n)
	{
		skj *op = skj_get(n, "op"), *in = skj_get(n, "in"), *label = skj_get(n, "label");
		if (!op || op->kind != SKJ_STR) bad(i, "no op");
		std::string o = op->str;
		std::vector<sk_expr *> ops;
		std::vector<size_t> opi;
		for (skj *e = in ? in->child : nullptr; e; e = e->next) { opi.push_back((size_t)e->num); }
		Type t = type_of(i, n);
		sk_expr *x = nullptr;
		if (o == "input" || o == "param") {
			char nb[64];
			std::string name = o == "param" ? (snprintf(nb, sizeof nb, "_scan_param.%d", param_serial++), std::string(nb)) : std::string(skj_get(n, "name") && skj_get(n, "name")->kind == SKJ_STR ? skj_get(n, "name")->str : "");
			std::vector<sk_dim> d(t.ndim > 0 ? t.ndim : 0);
			skj *dn = skj_get(n, "dim_names");
			skj *de = dn && dn->kind == SKJ_ARR ? dn->child : nullptr;
			for (int a = 0; a < t.ndim; a++) {
				memset(&d[a], 0, sizeof d[a]);
				d[a].value = t.dims[a];
				if (de) { if (de->kind == SKJ_STR) d[a].name = de->str; de = de->next; }
			}
			if (sk_input(ctx, name.c_str(), (sk_dtype)t.dtype, t.ndim, d.data(), &x) != SK_OK) bld::raise_last();
		} else if (o == "tensor") {
			skj *wn = skj_get(n, "weight");
			if (!wn || wn->kind != SKJ_STR) bad(i, "a tensor without a weight name");
			auto it = weights.find(wn->str);
			if (it == weights.end()) bld::raise(SK_E_IO, "load(): the weight '%s' of the graph is not in the safetensors files", wn->str);
			if (!same(it->second->t, t)) bld::raise(SK_E_IO, "load(): the weight '%s' has another dtype or shape than the graph says", wn->str);
			x = retain(it->second);
		} else if (o == "scan") {
			skj *pr = skj_get(n, "params"), *ro = skj_get(n, "roots");
			int64_t length = skj_int(skj_get(n, "length"), 0), nc = skj_int(skj_get(n, "ncarry"), 0), nx = skj_int(skj_get(n, "nxs"), 0);
			std::vector<sk_expr *> params, roots, init, xs;
			for (skj *e = pr ? pr->child : nullptr; e; e = e->next) params.push_back(at(i, (size_t)e->num));
			for (skj *e = ro ? ro->child : nullptr; e; e = e->next) roots.push_back(at(i, (size_t)e->num));
			if ((int64_t)params.size() != nc + nx || (int64_t)opi.size() < nc + nx) bad(i, "a scan whose parameters do not match its operands");
			for (int64_t k = 0; k < nc; k++) init.push_back(at(i, opi[k]));
			for (int64_t k = 0; k < nx; k++) xs.push_back(at(i, opi[nc + k]));
			uint32_t flags = (skj_true(skj_get(n, "reverse")) ? SK_SCAN_REVERSE : 0) | (skj_true(skj_get(n, "checkpoint")) ? SK_SCAN_CHECKPOINT : 0);
			std::vector<sk_expr *> res(roots.size(), nullptr);
			if (sk_scan(ctx, roots.data(), roots.size(), params.data(), (size_t)nc, params.data() + nc, (size_t)nx, init.data(), xs.data(), length, flags, res.data()) != SK_OK) bld::raise_last();
			outs[i] = res;
			nodes[i] = nullptr;
			return;
		} else if (o == "while_loop" || o == "cond") {
			skj *pr = skj_get(n, "params"), *ro = skj_get(n, "roots");
			std::vector<sk_expr *> params, roots, ins;
			for (skj *e = pr ? pr->child : nullptr; e; e = e->next) params.push_back(at(i, (size_t)e->num));
			for (skj *e = ro ? ro->child : nullptr; e; e = e->next) roots.push_back(at(i, (size_t)e->num));
			for (size_t k : opi) ins.push_back(at(i, k));
			std::vector<sk_expr *> res;
			if (o == "while_loop") {
				if (ins.size() != params.size() || roots.size() != 1 + params.size()) bad(i, "a while_loop whose parameters do not match its operands");
				res.assign(params.size(), nullptr);
				if (sk_while_loop(ctx, roots[0], roots.data() + 1, params.data(), params.size(), ins.data(), skj_int(skj_get(n, "max_trips"), -1), res.data()) != SK_OK) bld::raise_last();
			} else {
				size_t no = (size_t)skj_int(skj_get(n, "nout"), 0);
				if (ins.size() != 1 + params.size() || roots.size() != 2 * no) bad(i, "a cond whose parameters do not match its operands");
				res.assign(no, nullptr);
				if (sk_cond(ctx, ins[0], roots.data(), roots.data() + no, no, params.data(), params.size(), ins.data() + 1, res.data()) != SK_OK) bld::raise_last();
			}
			outs[i] = res;
			nodes[i] = nullptr;
			return;
		} else if (o == "result") {
			if (opi.size() != 1) bad(i, "a result of no node");
			std::vector<int64_t> iv = univs(skj_get(n, "iv") && skj_get(n, "iv")->kind == SKJ_STR ? skj_get(n, "iv")->str : "");
			auto it = outs.find(opi[0]);
			if (it == outs.end() || iv.size() != 1 || iv[0] < 0 || iv[0] >= (int64_t)it->second.size()) bad(i, "a result of a node that has no such result");
			x = retain(it->second[(size_t)iv[0]]);
		} else {
			sk_op_id id;
			if (sk_op_lookup(ctx, o.c_str(), &id) != SK_OK) bld::raise(SK_E_VALUE, "load(): node %zu: the operation '%s' is not known to this libskein", i, o.c_str());
			for (size_t k : opi) ops.push_back(at(i, k));
			if (SKOP_IS_NAMED(id)) {
				std::vector<sk_attr> attrs;
				std::vector<std::vector<int64_t>> intss;
				skj *as = skj_get(n, "attrs");
				for (skj *a = as ? as->child : nullptr; a; a = a->next) {
					sk_attr v;
					memset(&v, 0, sizeof v);
					v.name = a->key;
					skj *c = a->child;
					if (!c || !c->key) bad(i, "a malformed attribute");
					if (!strcmp(c->key, "int")) { v.kind = SK_ATTR_INT; v.u.i = strtoll(c->str ? c->str : "0", nullptr, 10); }
					else if (!strcmp(c->key, "float")) { v.kind = SK_ATTR_FLOAT; v.u.f = unhexf(c->str ? c->str : "0"); }
					else if (!strcmp(c->key, "bool")) { v.kind = SK_ATTR_BOOL; v.u.b = c->b; }
					else if (!strcmp(c->key, "string")) { v.kind = SK_ATTR_STRING; v.u.s = c->str ? c->str : ""; }
					else if (!strcmp(c->key, "dtype")) { v.kind = SK_ATTR_DTYPE; int d = dt_parse(c); if (d < 0) bad(i, "an unknown dtype"); v.u.dtype = (sk_dtype)d; }
					else if (!strcmp(c->key, "ints")) { v.kind = SK_ATTR_INTS; intss.push_back(univs(c->str)); }
					else bad(i, "an attribute of an unknown kind");
					attrs.push_back(v);
				}
				for (size_t a = 0, k = 0; a < attrs.size(); a++) if (attrs[a].kind == SK_ATTR_INTS) { attrs[a].u.ints.data = intss[k].data(); attrs[a].u.ints.count = intss[k].size(); k++; }
				uint32_t no = named_noutputs(id);
				if (no > 1) {
					std::vector<sk_expr *> res(no, nullptr);
					if (apply_named(ctx, id, ops.data(), (uint32_t)ops.size(), attrs.data(), attrs.size(), res.data(), no) != SK_OK) bld::raise_last();
					outs[i] = res;
					nodes[i] = nullptr;
					return;
				}
				if (!(x = named_node(ctx, id, ops.data(), (uint32_t)ops.size(), attrs.data(), attrs.size()))) bld::raise_last();
			} else {
				std::vector<int64_t> iv = univs(skj_get(n, "iv") && skj_get(n, "iv")->kind == SKJ_STR ? skj_get(n, "iv")->str : "");
				skj *fvj = skj_get(n, "fv");
				double fv = fvj && fvj->kind == SKJ_STR ? unhexf(fvj->str) : 0;
				if (id == SKOP_INPUT || id == OP_TENSOR || id == SKOP_EXTERNAL || id == SKOP_SCAN) bad(i, "an operation that is not written this way");
				if (id != SKOP_CONSTANT && id != SKOP_FULL && id != SKOP_ARANGE && id != SKOP_DIM) {   /* the type this libskein infers must be the one written */
					std::vector<Type> ts;
					for (sk_expr *e : ops) ts.push_back(e->t);
					Type got;
					Err err;
					if (!infer(id, iv.data(), (uint32_t)iv.size(), id == SKOP_CAST || id == SKOP_BITCAST ? t.dtype : -1, ts.data(), (uint32_t)ts.size(), &got, &err))
						bld::raise(SK_E_VALUE, "load(): node %zu (%s) does not type-check: %s", i, o.c_str(), err.msg);
					if (!same(got, t)) bld::raise(SK_E_VALUE, "load(): node %zu (%s) has another type than the graph says", i, o.c_str());
				}
				std::vector<sk_expr *> held;
				for (sk_expr *e : ops) held.push_back(retain(e));
				x = expr_new(ctx, id, t, held.data(), (uint32_t)held.size(), iv.data(), (uint32_t)iv.size(), fv);
			}
		}
		if (x && !same(x->t, t) && o != "tensor") { release(x); bld::raise(SK_E_VALUE, "load(): node %zu (%s) has another type than the graph says", i, o.c_str()); }
		if (label && label->kind == SKJ_STR) sk_expr_set_label(x, label->str);
		nodes[i] = x;
	}
};

} // namespace

sk_status model_load(sk_context *ctx, const std::string &dir, const std::string &config, sk_graph **out)
{
	Json j;
	if (!j.parse(config.c_str())) return fail(SK_E_IO, "load(): '%s/config.json' is not JSON", dir.c_str());
	skj *sk = skj_get(j.v, "skein"), *gr = skj_get(sk, "graph");
	if (skj_int(skj_get(sk, "version"), 0) != VERSION) return fail(SK_E_UNSUPPORTED, "load(): the graph in '%s' is of version %lld; this libskein reads version %d", dir.c_str(), skj_int(skj_get(sk, "version"), 0), VERSION);
	skj *wf = skj_get(sk, "weights"), *nodes = skj_get(gr, "nodes");
	if (!nodes || nodes->kind != SKJ_ARR) return fail(SK_E_IO, "load(): '%s/config.json' has no graph nodes", dir.c_str());
	/* the weights as stored (no conversion: they are what the graph captured) */
	std::string err;
	std::shared_ptr<Source> src;
	sk_graph *wg = nullptr;
	if (wf && wf->kind == SKJ_STR) {
		src = source(dir + "/" + wf->str, err);
		if (!src) return fail(SK_E_IO, "load(): %s", err.c_str());
	}
	Reader r;
	r.ctx = ctx;
	std::vector<std::pair<std::string, sk_expr *>> wv;
	if (src && !load(ctx, *src, nullptr, false, wv)) return last_status();
	for (auto &w : wv) r.weights[w.first] = w.second;
	sk_status st = SK_OK;
	try {
		r.nodes.assign(nodes->n, nullptr);
		size_t i = 0;
		for (skj *n = nodes->child; n; n = n->next, i++) r.node(i, n);
		std::vector<sk_named_expr> outs;
		std::vector<sk_expr *> ins;
		auto pick = [&](skj *list, bool input) {
			for (skj *e = list ? list->child : nullptr; e; e = e->next) {
				skj *nm = skj_get(e, "name"), *k = skj_get(e, "node");
				size_t at = (size_t)skj_int(k, -1);
				if (!nm || nm->kind != SKJ_STR || at >= r.nodes.size() || !r.nodes[at]) bld::raise(SK_E_VALUE, "load(): a malformed graph input or output");
				if (input) ins.push_back(r.nodes[at]); else outs.push_back({ nm->str, r.nodes[at] });
			}
		};
		pick(skj_get(gr, "inputs"), true);
		pick(skj_get(gr, "outputs"), false);
		if (sk_graph_create(ctx, outs.data(), outs.size(), ins.data(), ins.size(), &wg) != SK_OK) bld::raise_last();
	} catch (const bld::Fail &f) {
		st = fail(f.st, "%s", f.msg.c_str());
	}
	for (auto &w : wv) sk_expr_release(w.second);
	if (st != SK_OK) return st;
	/* metadata, dimension bounds, settings */
	std::vector<std::string> meta;
	for (skj *e = skj_get(sk, "metadata") ? skj_get(sk, "metadata")->child : nullptr; e; e = e->next) if (e->kind == SKJ_STR) meta.push_back(e->str);
	if (!meta.empty()) {
		std::vector<const char *> mv;
		for (auto &m : meta) mv.push_back(m.c_str());
		sk_graph *g2 = nullptr;
		st = sk_graph_with_metadata(wg, mv.data(), mv.size(), &g2);
		sk_graph_release(wg);
		if (st != SK_OK) return st;
		wg = g2;
	}
	std::vector<sk_dim_bound> bounds;
	for (skj *e = skj_get(sk, "dimensions") ? skj_get(sk, "dimensions")->child : nullptr; e; e = e->next) {
		skj *nm = skj_get(e, "name");
		if (nm && nm->kind == SKJ_STR) bounds.push_back({ nm->str, skj_int(skj_get(e, "min"), 0), skj_int(skj_get(e, "typical"), 0), skj_int(skj_get(e, "max"), 0) });
	}
	if (!bounds.empty()) {
		sk_graph *g2 = nullptr;
		st = sk_graph_with_dimensions(wg, bounds.data(), bounds.size(), &g2);
		sk_graph_release(wg);
		if (st != SK_OK) return st;
		wg = g2;
	}
	skj *set = skj_get(sk, "settings");
	std::vector<std::string> kv;
	for (skj *e = skj_get(set, "kv") ? skj_get(set, "kv")->child : nullptr; e; e = e->next) if (e->kind == SKJ_STR) kv.push_back(e->str);
	skj *stg = skj_get(set, "stages");
	for (skj *s = stg ? stg->child : nullptr; s; s = s->next) for (skj *e = s->child; e; e = e->next) if (e->kind == SKJ_STR) kv.push_back(std::string("stage.") + s->key + "." + e->str);
	if (!kv.empty()) {
		std::vector<const char *> kvv;
		for (auto &k : kv) kvv.push_back(k.c_str());
		if ((st = sk_graph_config(wg, kvv.data(), kvv.size())) != SK_OK) { sk_graph_release(wg); return st; }
	}
	*out = wg;
	return SK_OK;
}

} // namespace tf
} // namespace sk
