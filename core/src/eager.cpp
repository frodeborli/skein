// SPDX-License-Identifier: MIT OR Apache-2.0
/* Debugging: labels, eager execution (one operation at a time) and the NaN/Inf finder.
 *
 * Eager execution computes a graph's values in topological order, each operation as a graph of its own whose operands are Inputs bound to the
 * values computed before it (scalars stay scalars, captured tensors stay captured), on the backend asked for: the same meaning as the compiled
 * graph, and every intermediate value at hand. A named operation is one step (its kernel or decomposition, as the backend runs it); a node of
 * several results is computed once for all of them. */
#include "core.h"
#include "graph.h"
#include <cmath>
#include <functional>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace sk {

namespace {

/* operands first, every node once */
std::vector<sk_expr *> order_of(const std::vector<sk_expr *> &roots)
{
	std::vector<sk_expr *> order;
	std::unordered_set<const sk_expr *> seen;
	std::vector<std::pair<sk_expr *, uint32_t>> st;
	for (sk_expr *r : roots) {
		if (!r || !seen.insert(r).second) continue;
		st.push_back({ r, 0 });
		while (!st.empty()) {
			auto &f = st.back();
			if (f.second < f.first->n) {
				sk_expr *c = f.first->in[f.second++];
				if (seen.insert(c).second) st.push_back({ c, 0 });
			} else { order.push_back(f.first); st.pop_back(); }
		}
	}
	return order;
}

bool multi(const sk_expr *x) { return x->ext && x->op != SKOP_RESULT && (x->op == SKOP_EXTERNAL || (SKOP_IS_NAMED(x->op) && x->ext->outputs.size() != 1)); }
/* a node whose values are read through RESULT nodes: one of several results, or of an operation whose number of results varies (scan, while_loop,
 * cond, custom_vjp, callback), which is also a value itself when it has one (grad() gives such nodes): never a graph's output itself */
static bool parts(const sk_expr *x) { return multi(x) || (x->ext && x->op != SKOP_RESULT && SKOP_IS_NAMED(x->op) && named_noutputs(x->op) == 0); }

struct Run {
	sk_context *ctx;
	sk_graph *g;
	const sk_backend_spec *spec;
	std::vector<sk_expr *> order;
	std::unordered_map<const sk_expr *, DLManagedTensorVersioned *> val;     /* owned: computed values */
	std::unordered_map<const sk_expr *, const DLManagedTensorVersioned *> given;   /* borrowed: inputs, captured tensors */
	std::unordered_map<const sk_expr *, std::vector<DLManagedTensorVersioned *>> parts;   /* owned: the results of a node of several results */
	uint64_t ops = 0, fallbacks = 0;
	uint64_t gen = 0;   /* sk_expr_eager: the values kept on the nodes for this generation are values too */
	~Run()
	{
		for (auto &kv : val) if (kv.second && kv.second->deleter) kv.second->deleter(kv.second);
		for (auto &kv : parts) for (DLManagedTensorVersioned *t : kv.second) if (t && t->deleter) t->deleter(t);
	}
	const DLManagedTensorVersioned *value(const sk_expr *x) const
	{
		auto g2 = given.find(x);
		if (g2 != given.end()) return g2->second;
		auto v = val.find(x);
		if (v != val.end()) return v->second;
		if (gen && x->eager_gen == gen && x->eager_value) return x->eager_value;
		return nullptr;
	}
};

bool type_from(const DLManagedTensorVersioned *t, Type &ty) { return type_of_tensor(t, &ty); }

/* one operation (x, or every result of x) on the run's backend: its operands bound to their values */
bool compute_one(Run &r, sk_expr *x, std::vector<DLManagedTensorVersioned *> &out)
{
	std::map<const sk_expr *, sk_expr *> repl;
	std::vector<sk_expr *> held, roots, res;
	std::vector<sk_binding> bind;
	std::vector<std::string> names;
	bool ok = true;
	names.reserve(x->n);
	for (uint32_t k = 0; k < x->n && ok; k++) {
		sk_expr *o = x->in[k];
		if (o->op == SKOP_CONSTANT || o->op == OP_TENSOR || repl.count(o)) continue;
		const DLManagedTensorVersioned *t = r.value(o);
		Type ty;
		if (!t || !type_from(t, ty)) { fail(SK_E_INTERNAL, "eager: operand %u of %s has no value", k, op_names[x->op]); ok = false; break; }
		sk_dim d[MAX_NDIM];
		for (int a = 0; a < ty.ndim; a++) { memset(&d[a], 0, sizeof d[a]); d[a].value = ty.dims[a]; }
		names.push_back("#" + std::to_string(k));
		sk_expr *in = nullptr;
		if (sk_input(r.ctx, names.back().c_str(), (sk_dtype)ty.dtype, ty.ndim, d, &in) != SK_OK) { ok = false; break; }
		held.push_back(in);
		repl[o] = in;
		sk_binding b;
		memset(&b, 0, sizeof b);
		b.name = names.back().c_str();
		b.value.kind = SK_OPERAND_TENSOR;
		b.value.u.tensor = (DLManagedTensorVersioned *)t;
		bind.push_back(b);
	}
	if (ok) {
		std::vector<sk_expr *> top{ x };
		if (!substitute(r.ctx, nullptr, 0, top, res, nullptr, nullptr, &repl)) ok = false;
	}
	sk_expr *nx = ok ? res[0] : nullptr;
	if (ok) {
		if (parts(x)) {
			for (size_t k = 0; k < x->ext->outputs.size(); k++) {
				int64_t iv = (int64_t)k;
				sk_expr *in1[1] = { retain(nx) };
				roots.push_back(expr_new(r.ctx, SKOP_RESULT, nx->ext->outputs[k], in1, 1, &iv, 1, 0));
			}
		} else roots.push_back(retain(nx));
	}
	sk_graph *g = nullptr, *gb = nullptr;
	if (ok) {
		std::vector<sk_named_expr> outs(roots.size());
		std::vector<std::string> on(roots.size());
		for (size_t k = 0; k < roots.size(); k++) { on[k] = "o" + std::to_string(k); outs[k].name = on[k].c_str(); outs[k].expr = roots[k]; }
		std::vector<sk_expr *> ins;
		for (auto &kv : repl) ins.push_back(kv.second);
		ok = sk_graph_create(r.ctx, outs.data(), outs.size(), ins.data(), ins.size(), &g) == SK_OK;
	}
	if (ok && r.spec) ok = sk_graph_with_backend(g, r.spec, &gb) == SK_OK;
	if (ok) {
		out.assign(roots.size(), nullptr);
		ok = sk_run_sync(gb ? gb : g, bind.data(), bind.size(), nullptr, out.data(), out.size()) == SK_OK;
		if (!ok && gb) {   /* an operation the backend cannot run on its own (a Bool result on ggml): the reference backend's value */
			clear_error();
			for (auto *&t : out) { if (t && t->deleter) t->deleter(t); t = nullptr; }
			static const char *ref = "reference";
			sk_backend_spec rs{};
			rs.struct_size = sizeof rs; rs.backend = ref;
			sk_graph *gr = nullptr;
			std::vector<DLManagedTensorVersioned *> hosts;   /* (the operands in host memory: the reference backend reads those) */
			std::vector<sk_binding> hb = bind;
			for (sk_binding &b2 : hb) {
				const DLManagedTensorVersioned *t = b2.value.u.tensor;
				if (device_is_host(t->dl_tensor.device)) continue;
				DLManagedTensorVersioned *h = nullptr;
				if (sk_transfer(r.ctx, t, "cpu", &h) != SK_OK) { ok = false; break; }
				hosts.push_back(h);
				b2.value.u.tensor = h;
			}
			ok = sk_graph_with_backend(g, &rs, &gr) == SK_OK && sk_run_sync(gr, hb.data(), hb.size(), nullptr, out.data(), out.size()) == SK_OK;
			if (gr) sk_graph_release(gr);
			for (auto *h : hosts) if (h->deleter) h->deleter(h);
			r.fallbacks++;
		}
		r.ops++;
	}
	if (gb) sk_graph_release(gb);
	if (g) sk_graph_release(g);
	for (sk_expr *e : roots) release(e);
	for (sk_expr *e : res) release(e);
	for (sk_expr *e : held) release(e);
	return ok;
}

/* the run: each value in turn; each(x, value) after each operation (false: stop) */
sk_status run_eager(Run &r, const sk_binding *inputs, size_t ninputs, const std::function<bool(sk_expr *, const DLManagedTensorVersioned *)> &each)
{
	r.order = order_of(r.g->outs);
	for (sk_expr *x : r.order) {
		if (x->op == SKOP_INPUT) {
			const sk_binding *b = nullptr;
			for (size_t i = 0; i < ninputs; i++) if (inputs[i].name && !strcmp(inputs[i].name, x->name)) b = &inputs[i];
			if (!b) return fail(SK_E_VALUE, "eager: no value for the input '%s'", x->name);
			if (b->value.kind != SK_OPERAND_TENSOR || !b->value.u.tensor) return fail(SK_E_TYPE, "eager: the input '%s' must be bound to a tensor", x->name);
			r.given[x] = b->value.u.tensor;
			continue;
		}
		if (x->op == OP_TENSOR) { r.given[x] = x->tensor; continue; }
		if (x->op == SKOP_CONSTANT) continue;   /* (scalars stay scalars of the operations that read them) */
		if (x->op == SKOP_RESULT && x->n == 1 && r.parts.count(x->in[0])) {
			auto &pv = r.parts[x->in[0]];
			size_t k = (size_t)x->iv[0];
			if (k >= pv.size() || !pv[k]) return fail(SK_E_INTERNAL, "eager: result %zu missing", k);
			r.val[x] = pv[k]; pv[k] = nullptr;
			if (!each(x, r.val[x])) return fail(SK_E_CANCELLED, "eager: stopped");
			continue;
		}
		std::vector<DLManagedTensorVersioned *> out;
		clear_error();
		if (!compute_one(r, x, out)) {
			for (DLManagedTensorVersioned *t : out) if (t && t->deleter) t->deleter(t);
			const sk_error *e = last_error();
			return fail(e->status != SK_OK ? e->status : SK_E_INTERNAL, "eager: %s%s%s: %s", op_names[x->op], x->label ? " " : "", x->label ? x->label : "", e->message ? e->message : "failed");
		}
		if (multi(x)) { r.parts[x] = out; continue; }
		r.val[x] = out[0];
		if (!each(x, out[0])) return fail(SK_E_CANCELLED, "eager: stopped");
	}
	return SK_OK;
}

/* the values of a tensor as doubles (host; any strides) */
bool doubles(sk_context *ctx, const DLManagedTensorVersioned *t, std::vector<double> &v, int *dtype)
{
	DLManagedTensorVersioned *h = nullptr;
	if (!device_is_host(t->dl_tensor.device)) {
		if (sk_transfer(ctx, t, "cpu", &h) != SK_OK) return false;
		t = h;
	}
	sk_dtype dt;
	bool ok = sk_dtype_from_dlpack(t->dl_tensor.dtype, &dt) == SK_OK;
	*dtype = ok ? (int)dt : -1;
	if (ok) {
		const DLTensor &d = t->dl_tensor;
		int64_t n = 1, st[SK_MAX_NDIM], acc = 1, idx[SK_MAX_NDIM] = { 0 };
		for (int a = d.ndim - 1; a >= 0; a--) { st[a] = d.strides ? d.strides[a] : acc; acc *= d.shape[a]; n *= d.shape[a]; }
		size_t es = sk_dtype_bytes(dt, 1);
		const uint8_t *base = (const uint8_t *)d.data + d.byte_offset;
		v.resize((size_t)n);
		for (int64_t k = 0; k < n; k++) {
			int64_t off = 0;
			for (int a = 0; a < d.ndim; a++) off += idx[a] * st[a];
			sk_convert(dt, base + off * (int64_t)es, 0, SK_FLOAT64, &v[(size_t)k], 0, 1);
			for (int a = d.ndim - 1; a >= 0; a--) { if (++idx[a] < d.shape[a]) break; idx[a] = 0; }
		}
	}
	if (h && h->deleter) h->deleter(h);
	return ok;
}

bool is_floaty(int dt) { return dt >= 0 && is_float(dt) && !is_quant(dt); }

void json_str(std::string &s, const char *v)
{
	s += '"';
	for (const char *p = v ? v : ""; *p; p++) {
		if (*p == '"' || *p == '\\') { s += '\\'; s += *p; }
		else if ((unsigned char)*p < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", *p); s += b; }
		else s += *p;
	}
	s += '"';
}

void json_num(std::string &s, double v)
{
	if (std::isnan(v)) s += "\"nan\"";
	else if (std::isinf(v)) s += v > 0 ? "\"inf\"" : "\"-inf\"";
	else { char b[40]; snprintf(b, sizeof b, "%.9g", v); s += b; }
}

/* {"op", "label", "dtype", "shape", "min", "max", "nonfinite"} of a value */
void describe(sk_context *ctx, std::string &s, const sk_expr *x, const DLManagedTensorVersioned *t)
{
	std::vector<double> v;
	int dt = -1;
	s += "{\"op\":"; json_str(s, op_names[x->op]);
	s += ",\"label\":"; if (x->label) json_str(s, x->label); else s += "null";
	if (x->op == SKOP_CONSTANT) { s += ",\"value\":"; json_num(s, x->t.weak == 3 || is_floaty(x->t.dtype) ? x->fv : (double)x->iv[0]); s += "}"; return; }
	if (!t || !doubles(ctx, t, v, &dt)) { s += "}"; return; }
	s += ",\"dtype\":"; json_str(s, dt >= 0 ? sk_dtype_name((sk_dtype)dt) : "?");
	s += ",\"shape\":[";
	for (int a = 0; a < t->dl_tensor.ndim; a++) { if (a) s += ","; s += std::to_string(t->dl_tensor.shape[a]); }
	s += "]";
	double lo = INFINITY, hi = -INFINITY;
	uint64_t bad = 0;
	for (double d : v) { if (!std::isfinite(d)) { bad++; continue; } lo = std::min(lo, d); hi = std::max(hi, d); }
	s += ",\"min\":"; if (bad == v.size()) s += "null"; else json_num(s, lo);
	s += ",\"max\":"; if (bad == v.size()) s += "null"; else json_num(s, hi);
	s += ",\"nonfinite\":" + std::to_string(bad) + ",\"elements\":" + std::to_string(v.size()) + "}";
}

bool finite(sk_context *ctx, const sk_expr *x, const DLManagedTensorVersioned *t)
{
	if (x->op == SKOP_CONSTANT) return x->t.weak == 3 || is_floaty(x->t.dtype) ? std::isfinite(x->fv) : true;
	if (!t || !is_floaty(x->t.dtype)) return true;
	std::vector<double> v;
	int dt;
	if (!doubles(ctx, t, v, &dt)) return true;
	for (double d : v) if (!std::isfinite(d)) return false;
	return true;
}

}   // namespace

}   // namespace sk

using namespace sk;

extern "C" SK_API sk_status sk_expr_set_label(sk_expr *e, const char *label)
{
	if (!e) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_set_label(): NULL expression");
	free(e->label);
	e->label = label && *label ? strdup(label) : nullptr;
	return SK_OK;
}

extern "C" SK_API const char *sk_expr_label(const sk_expr *e) { return e ? e->label : nullptr; }

extern "C" SK_API sk_status sk_graph_labels(const sk_graph *g, char **json_out)
{
	if (!g || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_labels(): NULL argument");
	std::string s = "[";
	std::set<std::string> seen;
	for (sk_expr *x : order_of(g->outs)) if (x->label && seen.insert(x->label).second) { if (s.size() > 1) s += ","; json_str(s, x->label); }
	s += "]";
	*json_out = strdup(s.c_str());
	return SK_OK;
}

extern "C" SK_API sk_status sk_graph_find_label(const sk_graph *g, const char *label, sk_expr **out)
{
	if (!g || !label || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_find_label(): NULL argument");
	*out = nullptr;
	for (sk_expr *x : order_of(g->outs)) if (x->label && !strcmp(x->label, label)) { *out = x; break; }
	return SK_OK;
}

extern "C" SK_API sk_status sk_graph_eager(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_eager_options *opts, DLManagedTensorVersioned **results, size_t nresults)
{
	if (!g || (ninputs && !inputs) || (nresults && !results)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_eager(): NULL argument");
	for (size_t i = 0; i < nresults; i++) results[i] = nullptr;
	std::vector<size_t> want;
	if (opts && opts->noutputs) {
		for (size_t i = 0; i < opts->noutputs; i++) {
			size_t k = 0;
			while (k < g->out_names.size() && g->out_names[k] != opts->outputs[i]) k++;
			if (k == g->out_names.size()) return fail(SK_E_VALUE, "Unknown output '%s'", opts->outputs[i]);
			want.push_back(k);
		}
	} else for (size_t k = 0; k < g->outs.size(); k++) want.push_back(k);
	if (nresults < want.size()) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_eager(): room for %zu results, %zu computed", nresults, want.size());
	static const char *ref = "reference";
	sk_backend_spec rs{};
	rs.struct_size = sizeof rs; rs.backend = ref;
	Run r;
	r.ctx = g->ctx; r.g = g; r.spec = opts && opts->backend ? opts->backend : &rs;
	sk_status st = run_eager(r, inputs, ninputs, [&](sk_expr *x, const DLManagedTensorVersioned *t) {
		return !(opts && opts->on_value && opts->on_value(opts->user, x, x->label, t));
	});
	if (st != SK_OK) return st;
	std::unordered_map<const sk_expr *, int> uses;
	for (size_t k : want) uses[g->outs[k]]++;
	std::unordered_map<const sk_expr *, std::vector<DLManagedTensorVersioned *>> views;
	for (size_t i = 0; i < want.size(); i++) {
		sk_expr *o = g->outs[want[i]];
		const DLManagedTensorVersioned *gv = r.given.count(o) ? r.given[o] : nullptr;
		if (gv) { results[i] = view_of(gv, nullptr, nullptr); continue; }   /* an input or a captured tensor: a view of it */
		if (o->op == SKOP_CONSTANT) return fail(SK_E_UNSUPPORTED, "eager: an output that is a scalar constant");
		auto &vs = views[o];
		if (vs.empty()) {
			DLManagedTensorVersioned *t = r.val[o];
			r.val[o] = nullptr;
			if (!t) return fail(SK_E_INTERNAL, "eager: output %zu has no value", i);
			shared_view(t, uses[o], vs);
		}
		results[i] = vs.back(); vs.pop_back();
	}
	return SK_OK;
}

extern "C" SK_API sk_status sk_expr_eager(sk_expr *e, const sk_binding *inputs, size_t ninputs, const sk_backend_spec *backend, uint64_t generation, const DLManagedTensorVersioned **value)
{
	if (!e || !value || (ninputs && !inputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_expr_eager(): NULL argument");
	static const char *ref = "reference";
	sk_backend_spec rs{};
	rs.struct_size = sizeof rs; rs.backend = ref;
	Run r;
	r.ctx = e->ctx; r.g = nullptr; r.spec = backend ? backend : &rs; r.gen = generation ? generation : 1;
	*value = nullptr;
	if (e->op == SKOP_INPUT || e->op == OP_TENSOR || e->op == SKOP_CONSTANT) {
		if (e->op == OP_TENSOR) { *value = e->tensor; return SK_OK; }
		if (e->op == SKOP_CONSTANT) return fail(SK_E_UNSUPPORTED, "eager: a scalar constant has no tensor");
		for (size_t i = 0; i < ninputs; i++) if (inputs[i].name && !strcmp(inputs[i].name, e->name) && inputs[i].value.kind == SK_OPERAND_TENSOR) { *value = inputs[i].value.u.tensor; return SK_OK; }
		return fail(SK_E_VALUE, "eager: no value for the input '%s'", e->name);
	}
	if (e->eager_gen == r.gen && e->eager_value) { *value = e->eager_value; return SK_OK; }
	std::vector<sk_expr *> order;
	{   /* the nodes not computed yet (a node with a value of this generation is a leaf) */
		std::unordered_set<const sk_expr *> seen;
		std::vector<std::pair<sk_expr *, uint32_t>> st{ { e, 0 } };
		seen.insert(e);
		while (!st.empty()) {
			auto &f = st.back();
			bool leaf = f.first != e && f.first->eager_gen == r.gen && f.first->eager_value;
			if (!leaf && f.second < f.first->n) {
				sk_expr *c = f.first->in[f.second++];
				if (seen.insert(c).second) st.push_back({ c, 0 });
			} else { order.push_back(f.first); st.pop_back(); }
		}
	}
	for (sk_expr *x : order) {
		if (x->eager_gen == r.gen && x->eager_value) continue;
		if (x->op == SKOP_INPUT) {
			const sk_binding *b = nullptr;
			for (size_t i = 0; i < ninputs; i++) if (inputs[i].name && !strcmp(inputs[i].name, x->name)) b = &inputs[i];
			if (!b || b->value.kind != SK_OPERAND_TENSOR) return fail(SK_E_VALUE, "eager: no value for the input '%s' (Skein\\eager(): bind it)", x->name);
			r.given[x] = b->value.u.tensor;
			continue;
		}
		if (x->op == OP_TENSOR) { r.given[x] = x->tensor; continue; }
		if (x->op == SKOP_CONSTANT) continue;
		std::vector<DLManagedTensorVersioned *> out;
		sk_expr *node = x->op == SKOP_RESULT && parts(x->in[0]) ? x->in[0] : x;
		if (node != x && r.parts.count(node)) {
			auto &pv = r.parts[node];
			size_t k = (size_t)x->iv[0];
			if (x->eager_value && x->eager_value->deleter) x->eager_value->deleter(x->eager_value);
			x->eager_value = k < pv.size() ? pv[k] : nullptr;
			if (k < pv.size()) pv[k] = nullptr;
			x->eager_gen = r.gen;
			continue;
		}
		if (node != x) {   /* (the node of several results: computed once, its results taken by the RESULT nodes) */
			clear_error();
			if (!compute_one(r, node, out)) { for (auto *t : out) if (t && t->deleter) t->deleter(t); const sk_error *er = last_error(); return fail(er->status != SK_OK ? er->status : SK_E_INTERNAL, "eager: %s: %s", op_names[node->op], er->message ? er->message : "failed"); }
			r.parts[node] = out;
			auto &pv = r.parts[node];
			size_t k = (size_t)x->iv[0];
			if (x->eager_value && x->eager_value->deleter) x->eager_value->deleter(x->eager_value);
			x->eager_value = k < pv.size() ? pv[k] : nullptr;
			if (k < pv.size()) pv[k] = nullptr;
			x->eager_gen = r.gen;
			continue;
		}
		if (multi(x)) continue;   /* (computed by its RESULT nodes) */
		clear_error();
		if (!compute_one(r, x, out)) { for (auto *t : out) if (t && t->deleter) t->deleter(t); const sk_error *er = last_error(); return fail(er->status != SK_OK ? er->status : SK_E_INTERNAL, "eager: %s%s%s: %s", op_names[x->op], x->label ? " " : "", x->label ? x->label : "", er->message ? er->message : "failed"); }
		if (x->eager_value && x->eager_value->deleter) x->eager_value->deleter(x->eager_value);
		x->eager_value = out[0];
		x->eager_gen = r.gen;
	}
	if (multi(e)) return fail(SK_E_VALUE, "eager: a node of several results: take one of them");
	*value = e->eager_value;
	return SK_OK;
}

extern "C" SK_API sk_status sk_graph_find_nonfinite(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_eager_options *opts, char **json_out)
{
	if (!g || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_find_nonfinite(): NULL argument");
	static const char *ref = "reference";
	sk_backend_spec rs{};
	rs.struct_size = sizeof rs; rs.backend = ref;
	Run r;
	r.ctx = g->ctx; r.g = g; r.spec = opts && opts->backend ? opts->backend : &rs;
	sk_expr *found = nullptr;
	std::string why;
	sk_status st = run_eager(r, inputs, ninputs, [&](sk_expr *x, const DLManagedTensorVersioned *t) {
		if (finite(r.ctx, x, t)) return true;
		for (uint32_t k = 0; k < x->n; k++) {   /* its operands finite: x is where it starts (a RESULT: its node's operands) */
			const sk_expr *o = x->op == SKOP_RESULT ? nullptr : x->in[k];
			if (o && !finite(r.ctx, o, r.value(o))) return true;
		}
		if (x->op == SKOP_RESULT) for (uint32_t k = 0; k < x->in[0]->n; k++) if (!finite(r.ctx, x->in[0]->in[k], r.value(x->in[0]->in[k]))) return true;
		found = x;
		return false;
	});
	if (st != SK_OK && !found) return st;
	clear_error();
	std::string s = "{\"found\":";
	s += found ? "true" : "false";
	s += ",\"operations\":" + std::to_string(r.ops);
	if (found) {
		const sk_expr *x = found->op == SKOP_RESULT ? found->in[0] : found;
		s += ",\"op\":"; json_str(s, op_names[x->op]);
		if (x->ext && SKOP_IS_NAMED(x->op)) { s += ",\"name\":"; json_str(s, x->ext->name.c_str()); }
		s += ",\"label\":"; if (found->label) json_str(s, found->label); else s += "null";
		/* the model's name of the place: the first label downstream of it (its module) */
		const char *module = nullptr;
		{
			std::unordered_map<const sk_expr *, size_t> pos;
			for (size_t i = 0; i < r.order.size(); i++) pos[r.order[i]] = i;
			size_t at = pos[found];
			for (size_t i = at; i < r.order.size() && !module; i++) {
				const sk_expr *l = r.order[i];
				if (!l->label) continue;
				std::vector<const sk_expr *> st2{ l };
				std::unordered_set<const sk_expr *> seen{ l };
				while (!st2.empty() && !module) {
					const sk_expr *e = st2.back(); st2.pop_back();
					if (e == found) { module = l->label; break; }
					for (uint32_t k = 0; k < e->n; k++) if (pos[e->in[k]] >= at && seen.insert(e->in[k]).second) st2.push_back(e->in[k]);
				}
			}
		}
		s += ",\"module\":"; if (module) json_str(s, module); else s += "null";
		s += ",\"operands\":[";
		for (uint32_t k = 0; k < x->n; k++) { if (k) s += ","; describe(r.ctx, s, x->in[k], r.value(x->in[k])); }
		s += "],\"value\":";
		describe(r.ctx, s, found, r.value(found));
	}
	s += "}";
	*json_out = strdup(s.c_str());
	return SK_OK;
}
