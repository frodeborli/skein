// SPDX-License-Identifier: MIT OR Apache-2.0
/* Control flow: while_loop and cond (JAX's lax.while_loop and lax.cond), and custom_vjp (a function with a gradient of its own).
 *
 * Like a scan (scan.cpp), each node holds its body: expressions over Inputs of its own (the explicit parameters, then the values it reads from
 * outside, hoisted out as operands). while_loop's body computes the predicate of the carries and the next carries; cond's the results of both
 * branches; custom_vjp's the function, whose application to the operands is its decomposition.
 *
 * A backend that claims while_loop or cond compiles the body (pjrt: stablehlo.while, stablehlo.if). Elsewhere (ggml, the reference backend) the
 * graph runs in parts (ctl_run): the parts before a loop or a branch are graphs of their own, then libskein drives the loop (a graph for one
 * iteration and the predicate of its result, run until the predicate is false: one small read per iteration) or runs the chosen branch, and the
 * rest of the graph reads the results as inputs. The parts are made once per graph and set of outputs; their plans are cached like any other.
 *
 * Gradients. cond: a cond of the branches' gradients (the taken branch's forward computed again inside it). while_loop: reverse mode needs the
 * states of every iteration, so a loop has a gradient only with a bound max_trips (JAX's while_loop has none; its fori_loop with static bounds is
 * a scan). A bounded loop carries, besides the caller's carries, an iteration counter and per carry a stack [max_trips, ...] of the carries as
 * they came into each iteration (set_rows at the counter). These are results of the node like the others, but computed only where something reads
 * them (grad()): a graph without the gradient neither keeps nor allocates them (the parts the runner makes leave them out; the StableHLO loop does
 * not carry them). grad() is a second while_loop that runs the recorded number of iterations backwards: iteration t reads the carries of
 * iteration t from the stacks, computes the body's forward again from them and its vector-Jacobian product. Memory: max_trips times the carries
 * (not the body's intermediate values); time: the body twice. The backward loop is bounded as well, so it has a gradient of its own.
 * custom_vjp: the user's gradient expressions, with the function's parameters, results and cotangents bound. */
#include "core.h"
#include "graph.h"
#include "build.h"
#include <atomic>
#include <unordered_map>
#include <unordered_set>

namespace sk {

thread_local bool tl_ctl_unclaimed = false;

/* a callback (sk_callback): the binding's function, and the types of its results as declared (unknown parts: the first operand's) */
struct CbDef {
	sk_callback_fn fn = nullptr;
	void *user_data = nullptr;
	void (*free_user_data)(void *) = nullptr;
	std::vector<int32_t> dtype, ndim;             /* per result: SK_DTYPE_UNKNOWN / -1: the first operand's */
	std::vector<std::vector<int64_t>> dims;
	~CbDef() { if (free_user_data) free_user_data(user_data); }
	std::vector<Type> outputs(sk_expr *const *ops, uint32_t n) const
	{
		std::vector<Type> r;
		for (size_t k = 0; k < dtype.size(); k++) {
			Type t;
			t.dtype = dtype[k] >= 0 ? dtype[k] : n ? ops[0]->t.dtype : -1;
			t.ndim = ndim[k] >= 0 ? ndim[k] : n ? ops[0]->t.ndim : -1;
			for (int a = 0; a < t.ndim && a < MAX_NDIM; a++) t.dims[a] = ndim[k] >= 0 ? dims[k][a] : ops[0]->t.dims[a];
			r.push_back(t);
		}
		return r;
	}
};

struct CtlDef {
	int kind = 0;
	std::shared_ptr<CbDef> cb;       /* CALLBACK: the function */
	std::vector<sk_expr *> params;   /* held: n0 explicit parameters, then nf hoisted values */
	std::vector<sk_expr *> roots;    /* held: WHILE_LOOP: predicate, next carries (n0); COND: true results, false results; CUSTOM_VJP: results */
	uint32_t n0 = 0, nf = 0;
	uint32_t nout = 0;               /* the results the caller sees: WHILE_LOOP: its carries (the first nout of n0), else the results */
	int64_t max_trips = -1;
	int32_t counter = -1;            /* WHILE_LOOP with max_trips > 0: the carry that counts the iterations (Int64); the carries after it are the stacks
	                                  * [max_trips, ...] of the caller's carries as they came into each iteration (what grad() reads) */
	/* custom_vjp: the function as given (its parameters and results), the cotangents' Inputs and the gradient expressions (NULL: none); held */
	std::vector<sk_expr *> uparams, uroots, cot, grads;
	std::unique_ptr<sk::Bound> body;
	~CtlDef()
	{
		for (auto *v : { &params, &roots, &uparams, &uroots, &cot, &grads }) for (sk_expr *e : *v) if (e) release(e);
	}
};

/* a graph run in parts around its loops and branches (ctl_run) */
struct CtlStep {
	const sk_expr *x = nullptr;                 /* the loop or branch (held by the plan's roots) */
	sk_graph *ops = nullptr;                    /* its operands, as outputs "o<k>" (the predicate of a cond as Float32 1/0): the live ones */
	sk_graph *a = nullptr, *b = nullptr;        /* COND: the branches; WHILE_LOOP: the predicate of the first carries, one iteration (the next carries, then their predicate) */
	std::vector<uint32_t> live;                 /* WHILE_LOOP: the carries the graph reads (the stacks only for a gradient) */
	std::vector<std::string> res;               /* the Inputs that stand for its results in the later parts */
	~CtlStep() { for (sk_graph *g : { ops, a, b }) if (g) sk_graph_release(g); }
};
struct CtlPlan {
	std::vector<std::unique_ptr<CtlStep>> steps;
	sk_graph *last = nullptr;                   /* the requested outputs */
	std::vector<sk_expr *> held;
	~CtlPlan()
	{
		if (last) sk_graph_release(last);
		for (sk_expr *e : held) release(e);
	}
};

namespace {

using namespace bld;

std::atomic<uint64_t> serial{ 0 };

sk_expr *new_input(sk_context *ctx, const Type &t, const char *role, uint64_t id)
{
	char name[64];
	sk_dim d[MAX_NDIM];
	sk_expr *e = nullptr;

	snprintf(name, sizeof name, "ctl.%llu.%s", (unsigned long long)id, role);
	for (int a = 0; a < t.ndim; a++) { memset(&d[a], 0, sizeof d[a]); d[a].value = t.dims[a]; }
	if (sk_input(ctx, name, (sk_dtype)t.dtype, t.ndim, d, &e) != SK_OK) return nullptr;
	return e;
}

bool diffable(int dt) { return dt >= 0 && is_float(dt) && !is_quant(dt); }

bool same_type(const Type &a, const Type &b)
{
	if (a.dtype != b.dtype || a.ndim != b.ndim) return false;
	for (int i = 0; i < a.ndim; i++) if (a.dims[i] != b.dims[i]) return false;
	return true;
}

bool known(const Type &t)
{
	if (t.dtype < 0 || t.ndim < 0) return false;
	for (int a = 0; a < t.ndim; a++) if (t.dims[a] < 0) return false;
	return true;
}

Type stacked(const Type &t, int64_t n)
{
	Type s = t;
	s.ndim = t.ndim + 1;
	s.dims[0] = n;
	for (int a = 0; a < t.ndim; a++) s.dims[a + 1] = t.dims[a];
	return s;
}

Items items_of(const Type &t)
{
	Items d;
	for (int a = 0; a < t.ndim; a++) d.push_back(Item(t.dims[a]));
	return d;
}

/* operands first, every node once; stop: leaves */
std::vector<sk_expr *> topo(const std::vector<sk_expr *> &roots, const std::unordered_set<const sk_expr *> *stop = nullptr)
{
	std::vector<sk_expr *> order;
	std::unordered_set<const sk_expr *> seen;
	std::vector<std::pair<sk_expr *, uint32_t>> st;
	for (sk_expr *r : roots) {
		if (!r || !seen.insert(r).second) continue;
		st.push_back({ r, 0 });
		while (!st.empty()) {
			auto &f = st.back();
			bool leaf = stop && stop->count(f.first);
			if (!leaf && f.second < f.first->n) {
				sk_expr *c = f.first->in[f.second++];
				if (seen.insert(c).second) st.push_back({ c, 0 });
			} else { order.push_back(f.first); st.pop_back(); }
		}
	}
	return order;
}

const char *kind_name(int k) { return k == SKOP_WHILE_LOOP ? "while_loop" : k == SKOP_COND ? "cond" : k == SKOP_CALLBACK ? "callback" : "custom_vjp"; }

sk_expr *result_of(sk_context *ctx, sk_expr *x, uint32_t k)
{
	int64_t iv = k;
	sk_expr *in[1] = { retain(x) };
	return expr_new(ctx, SKOP_RESULT, x->ext->outputs[k], in, 1, &iv, 1, 0);
}

/* the body's program: INPUT steps numbered as the parameters, every root an output, the scalars fixed */
void patch_body(sk::Bound *b, const CtlDef &sd)
{
	Prog &pg = *b->prog;
	for (uint32_t i = 0; i < pg.steps.size(); i++) {
		sk_step &s = pg.steps[i];
		if (s.kind != SK_STEP_INPUT) continue;
		const sk_expr *x = pg.step_expr.size() > i ? pg.step_expr[i] : nullptr;
		for (uint32_t k = 0; x && k < sd.params.size(); k++) if (sd.params[k] == x) s.index = (int32_t)k;
	}
	pg.p.outputs = b->out_slot.data();
	pg.p.noutputs = (uint32_t)b->out_slot.size();
	pg.p.scalar_values = b->scalars.empty() ? nullptr : b->scalars.data();
	pg.p.params = pg.params.empty() ? nullptr : pg.params.data();
}

/* the node: sd (kind, nout, max_trips, counter, custom_vjp's fields set), roots over params (borrowed), applied to ops (borrowed; a cond's
 * predicate first). Values the body reads from outside become further parameters and operands (a node that depends on no parameter but on an
 * input or a tensor; constants stay in the body). */
sk_expr *make_ctl(sk_context *ctx, std::shared_ptr<CtlDef> sd, std::vector<sk_expr *> roots, const std::vector<sk_expr *> &params, const std::vector<sk_expr *> &ops)
{
	int kind = sd->kind;
	std::unordered_set<const sk_expr *> pset;
	for (sk_expr *p : params) { pset.insert(p); sd->params.push_back(retain(p)); }
	std::vector<sk_expr *> fops;
	std::vector<sk_expr *> order = topo(roots, &pset);
	std::unordered_map<const sk_expr *, bool> outer, pdep;
	std::map<const sk_expr *, sk_expr *> repl;
	for (sk_expr *e : order) {
		bool o = !pset.count(e) && (e->op == SKOP_INPUT || e->op == OP_TENSOR), d = pset.count(e) > 0;
		if (!pset.count(e)) for (uint32_t k = 0; k < e->n; k++) { o = o || outer[e->in[k]]; d = d || pdep[e->in[k]]; }
		outer[e] = o && !d;
		pdep[e] = d;
	}
	auto hoist = [&](sk_expr *h) {
		if (repl.count(h)) return true;
		if (!known(h->t)) { fail(SK_E_VALUE, "%s(): the body reads a value of unknown type or shape from outside", kind_name(kind)); return false; }
		sk_expr *f = new_input(ctx, h->t, "f", serial.fetch_add(1));
		if (!f) return false;
		repl[h] = f;
		sd->params.push_back(f);   /* (owned by sd) */
		fops.push_back(h);
		return true;
	};
	for (sk_expr *e : order) {
		if (!pdep[e] || pset.count(e)) continue;
		for (uint32_t k = 0; k < e->n; k++) if (outer[e->in[k]] && !hoist(e->in[k])) return nullptr;
	}
	for (sk_expr *r : roots) if (outer[r] && !hoist(r)) return nullptr;
	if (!repl.empty()) {
		std::vector<sk_expr *> nr;
		if (!substitute(ctx, nullptr, 0, roots, nr, nullptr, nullptr, &repl)) return nullptr;
		roots = nr;   /* new references */
	} else for (sk_expr *r : roots) retain(r);
	sd->roots = roots;
	sd->n0 = (uint32_t)params.size();
	sd->nf = (uint32_t)fops.size();

	auto ext = std::make_shared<Ext>();
	ext->name = kind_name(kind);
	ext->ctl = sd;
	ext->ctx = ctx;
	{
		sk_attr a[3];
		uint32_t na = 0;
		memset(a, 0, sizeof a);
		if (kind == SKOP_WHILE_LOOP) {
			a[0].name = "ncarry"; a[0].kind = SK_ATTR_INT; a[0].u.i = sd->n0;
			a[1].name = "max_trips"; a[1].kind = SK_ATTR_INT; a[1].u.i = sd->max_trips;
			a[2].name = "counter"; a[2].kind = SK_ATTR_INT; a[2].u.i = sd->counter;
			na = 3;
		} else { a[0].name = "nout"; a[0].kind = SK_ATTR_INT; a[0].u.i = sd->nout; na = 1; }
		ext->attrs.copy_from(a, na);
	}
	if (kind == SKOP_WHILE_LOOP) for (uint32_t j = 0; j < sd->n0; j++) ext->outputs.push_back(sd->params[j]->t);
	else for (uint32_t j = 0; j < sd->nout; j++) ext->outputs.push_back(sd->roots[j]->t);
	sd->body.reset(bound_build(sd->roots, {}));
	if (!sd->body) return nullptr;
	patch_body(sd->body.get(), *sd);
	ext->key = ext->name;
	ext->key.append(sd->body->key);
	for (const sk_step &s : sd->body->prog->steps) if (s.kind == SK_STEP_INPUT) ext->key.append((const char *)&s.index, sizeof s.index);
	for (const sk_scalar &v : sd->body->scalars) ext->key.append((const char *)&v, sizeof v);   /* (the body's scalars are fixed values) */
	{
		int64_t h[5] = { sd->n0, sd->nf, sd->nout, sd->max_trips, sd->counter };
		ext->key.append((const char *)h, sizeof h);
	}
	std::vector<sk_expr *> in;
	for (sk_expr *e : ops) in.push_back(retain(e));
	for (sk_expr *e : fops) in.push_back(retain(e));
	Type t;   /* (results: RESULT nodes) */
	sk_expr *x = expr_new(ctx, kind, t, in.data(), (uint32_t)in.size(), nullptr, 0, 0);
	x->ext = ext;
	return x;
}

/* a while_loop node: pred and next (one per carry) over params (the carries; borrowed), from init (borrowed). max_trips > 0 adds the iteration
 * counter and the stacks of the carries (see the top of the file) */
sk_expr *while_node(sk_context *ctx, sk_expr *pred, const std::vector<sk_expr *> &next, const std::vector<sk_expr *> &params, const std::vector<sk_expr *> &init, int64_t max_trips)
{
	uint32_t n = (uint32_t)params.size();
	std::vector<sk_expr *> roots{ pred }, ps(params), ops(init);
	roots.insert(roots.end(), next.begin(), next.end());
	std::vector<Ref> keep;
	auto sd = std::make_shared<CtlDef>();
	sd->kind = SKOP_WHILE_LOOP;
	sd->nout = n;
	sd->max_trips = max_trips;
	if (max_trips > 0) {
		try {
			Builder b(ctx);
			uint64_t id = serial.fetch_add(1);
			Type it;
			it.dtype = SK_INT64; it.ndim = 0;
			Ref ip(new_input(ctx, it, "trip", id));
			if (!ip) raise_last();
			keep.push_back(ip); ps.push_back(ip.p);
			Ref inc = b.add(ip, 1);
			keep.push_back(inc); roots.push_back(inc.p);
			Ref z = b.full({}, 0, SK_INT64);
			keep.push_back(z); ops.push_back(z.p);
			Ref at = b.reshape(ip, { Item(1) });
			for (uint32_t j = 0; j < n; j++) {
				const Type &t = params[j]->t;
				char role[32];
				snprintf(role, sizeof role, "stack%u", j);
				Ref sp(new_input(ctx, stacked(t, max_trips), role, id));
				if (!sp) raise_last();
				keep.push_back(sp); ps.push_back(sp.p);
				Items rs{ Item(1) };
				for (int a = 0; a < t.ndim; a++) rs.push_back(Item(t.dims[a]));
				Ref w = b.apply("set_rows", { sp, at, b.reshape(Ref::borrow(params[j]), rs) });
				keep.push_back(w); roots.push_back(w.p);
				Ref zs = b.full(items_of(stacked(t, max_trips)), t.dtype == SK_BOOL ? Opd(false) : Opd(0), t.dtype);
				keep.push_back(zs); ops.push_back(zs.p);
			}
			sd->counter = (int32_t)n;
		} catch (const Fail &f) {
			fail(f.st, "while_loop(): %s", f.msg.c_str());
			return nullptr;
		}
	}
	return make_ctl(ctx, sd, roots, ps, ops);
}

/* a 0-d Bool expression */
bool is_pred(const sk_expr *p) { return p && p->t.dtype == SK_BOOL && p->t.ndim == 0; }

}   // namespace

bool ctl_retype(const sk_expr *like, sk_expr *const *ops, uint32_t n, std::vector<Type> &outs)
{
	if (like->op == SKOP_CALLBACK) {   /* (its results follow its operands where they are not declared: a hole filled later) */
		outs = like->ext->ctl->cb->outputs(ops, n);
		return true;
	}
	if (n != like->n) { fail(SK_E_VALUE, "%s(): %u operands, the node has %u", like->ext->name.c_str(), n, like->n); return false; }
	for (uint32_t k = 0; k < n; k++) if (!same_type(ops[k]->t, like->in[k]->t)) { fail(SK_E_TYPE, "%s(): operand %u has another type than the node was made for", like->ext->name.c_str(), k); return false; }
	outs = like->ext->outputs;
	return true;
}

sk::Bound *ctl_body(const sk_expr *x) { return x && x->ext && x->ext->ctl ? x->ext->ctl->body.get() : nullptr; }
void ctl_patch(sk::Bound *b, const sk_expr *x) { patch_body(b, *x->ext->ctl); }

bool ctl_view(const sk_expr *x, CtlView &v)
{
	if (!x->ext || !x->ext->ctl) return false;
	const CtlDef &sd = *x->ext->ctl;
	v.kind = sd.kind; v.params = sd.params; v.roots = sd.roots; v.n0 = sd.n0; v.nf = sd.nf; v.nout = sd.nout; v.max_trips = sd.max_trips; v.counter = sd.counter;
	return true;
}

/* custom_vjp: the function applied to ops. while_loop and cond have no decomposition: a backend that does not claim them gets the graph in parts */
bool ctl_decompose(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs)
{
	const CtlDef &sd = *x->ext->ctl;
	if (sd.kind != SKOP_CUSTOM_VJP) {   /* (a callback likewise: libskein calls it between the parts) */
		tl_ctl_unclaimed = true;
		fail(SK_E_UNSUPPORTED, "%s() has no decomposition: the backend does not claim it (libskein runs the graph in parts around it)", kind_name(sd.kind));
		return false;
	}
	std::map<const sk_expr *, sk_expr *> repl;
	for (size_t k = 0; k < sd.params.size() && k < ops.size(); k++) repl[sd.params[k]] = ops[k];
	return substitute(ctx, nullptr, 0, sd.roots, outs, nullptr, nullptr, &repl);
}

/* whether the node, or a body inside it, holds a while_loop or a cond (memo: per node) */
bool ctl_inside(const sk_expr *x, std::unordered_map<const sk_expr *, bool> &memo)
{
	auto it = memo.find(x);
	if (it != memo.end()) return it->second;
	bool r = x->op == SKOP_WHILE_LOOP || x->op == SKOP_COND || x->op == SKOP_CALLBACK;
	memo[x] = r;
	if (!r && (x->op == SKOP_SCAN || x->op == SKOP_CUSTOM_VJP)) {
		std::vector<sk_expr *> roots;
		if (x->op == SKOP_SCAN) { ScanView v; scan_view(x, v); roots = v.roots; } else roots = x->ext->ctl->roots;
		for (sk_expr *e : topo(roots)) if (e != x && (e->op == SKOP_WHILE_LOOP || e->op == SKOP_COND || e->op == SKOP_CALLBACK || ((e->op == SKOP_SCAN || e->op == SKOP_CUSTOM_VJP) && ctl_inside(e, memo)))) { r = true; break; }
		memo[x] = r;
	}
	return r;
}

/* ---- gradients ---- */

namespace {

/* the backward cond: the branches' gradients with respect to the parameters, given the cotangents of the results */
bool cond_vjp(sk_context *ctx, sk_expr *x, const std::vector<sk_expr *> &gk, const std::vector<bool> &need, std::vector<sk_expr *> &share)
{
	const CtlDef &sd = *x->ext->ctl;
	uint32_t np = (uint32_t)sd.params.size(), no = sd.nout;
	std::vector<sk_expr *> held;
	auto own = [&](sk_expr *e) { held.push_back(e); return e; };
	bool ok = false;
	try {
		Builder b(ctx);
		auto zeros = [&](const Type &t) {
			Ref z = b.full(items_of(t), 0.0, t.dtype);
			sk_expr *e = z.p; z.p = nullptr;
			return own(e);
		};
		uint64_t id = serial.fetch_add(1);
		std::vector<sk_expr *> cot(no, nullptr), wrt;
		std::vector<std::pair<sk_expr *, sk_expr *>> st, sf;
		for (uint32_t j = 0; j < no; j++) {
			if (!diffable(x->ext->outputs[j].dtype) || !gk[j]) continue;
			char role[32];
			snprintf(role, sizeof role, "ct%u", j);
			cot[j] = own(new_input(ctx, x->ext->outputs[j], role, id));
			if (!cot[j]) raise_last();
			st.push_back({ sd.roots[j], cot[j] });
			sf.push_back({ sd.roots[no + j], cot[j] });
		}
		std::vector<uint32_t> want;   /* the parameters whose gradients are wanted (operand k + 1) */
		for (uint32_t k = 0; k < np; k++) if (need[k + 1] && diffable(sd.params[k]->t.dtype)) { want.push_back(k); wrt.push_back(sd.params[k]); }
		if (!want.empty() && !st.empty()) {
			std::vector<sk_expr *> gt, gf, roots, params(sd.params), ops;
			if (!grad_seeds(ctx, st, wrt, gt) || !grad_seeds(ctx, sf, wrt, gf)) raise_last();
			for (sk_expr *e : gt) if (e) own(e);
			for (sk_expr *e : gf) if (e) own(e);
			for (size_t i = 0; i < want.size(); i++) roots.push_back(gt[i] ? gt[i] : zeros(sd.params[want[i]]->t));
			for (size_t i = 0; i < want.size(); i++) roots.push_back(gf[i] ? gf[i] : zeros(sd.params[want[i]]->t));
			ops.push_back(x->in[0]);
			for (uint32_t k = 0; k < np; k++) ops.push_back(x->in[k + 1]);
			for (uint32_t j = 0; j < no; j++) if (cot[j]) { params.push_back(cot[j]); ops.push_back(gk[j]); }
			auto bd = std::make_shared<CtlDef>();
			bd->kind = SKOP_COND;
			bd->nout = (uint32_t)want.size();
			sk_expr *bw = make_ctl(ctx, bd, roots, params, ops);
			if (!bw) raise_last();
			own(bw);
			for (size_t i = 0; i < want.size(); i++) share[want[i] + 1] = result_of(ctx, bw, (uint32_t)i);
		}
		ok = true;
	} catch (const Fail &f) {
		fail(f.st, "grad() of cond(): %s", f.msg.c_str());
	}
	for (sk_expr *e : held) release(e);
	return ok;
}

/* the bounded while_loop backwards: a while_loop over (t, the cotangents of the differentiable carries, the sums of the gradients of the
 * differentiable values read from outside) from t = the number of iterations - 1 down to 0; iteration t reads the carries of forward iteration t
 * from the stacks and applies the body's vector-Jacobian product there */
bool while_vjp(sk_context *ctx, sk_expr *x, const std::vector<sk_expr *> &gk, const std::vector<bool> &need, std::vector<sk_expr *> &share)
{
	const CtlDef &sd = *x->ext->ctl;
	uint32_t nc = sd.nout, n0 = sd.n0;
	if (sd.counter < 0)
		return fail(SK_E_UNSUPPORTED, "grad() of while_loop(): the loop has no max_trips: reverse mode needs the states of every iteration, give the most iterations it may run (max_trips) to keep them") == SK_OK;
	std::vector<uint32_t> dc, df;   /* the differentiable carries; the differentiable hoisted values that are wanted */
	for (uint32_t j = 0; j < nc; j++) if (diffable(sd.params[j]->t.dtype)) dc.push_back(j);
	for (uint32_t k = 0; k < sd.nf; k++) if (need[n0 + k] && diffable(sd.params[n0 + k]->t.dtype)) df.push_back(k);
	bool any = false;
	for (uint32_t j : dc) any = any || gk[j];
	if (!any) return true;   /* (no cotangent reaches a differentiable carry) */
	std::vector<sk_expr *> held;
	auto own = [&](sk_expr *e) { held.push_back(e); return e; };
	bool ok = false;
	try {
		Builder b(ctx);
		uint64_t id = serial.fetch_add(1);
		auto zeros = [&](const Type &ty) { Ref z = b.full(items_of(ty), 0.0, ty.dtype); sk_expr *e = own(z.p); z.p = nullptr; return e; };
		/* the backward loop's carries */
		Type it;
		it.dtype = SK_INT64; it.ndim = 0;
		sk_expr *t = own(new_input(ctx, it, "t", id));
		if (!t) raise_last();
		std::vector<sk_expr *> gc, acc;
		for (uint32_t j : dc) {
			char role[32];
			snprintf(role, sizeof role, "gc%u", j);
			gc.push_back(own(new_input(ctx, sd.params[j]->t, role, id)));
			if (!gc.back()) raise_last();
		}
		for (uint32_t k : df) {
			char role[32];
			snprintf(role, sizeof role, "acc%u", k);
			acc.push_back(own(new_input(ctx, sd.params[n0 + k]->t, role, id)));
			if (!acc.back()) raise_last();
		}
		/* the body's vector-Jacobian product, over its carries and hoisted values */
		std::vector<std::pair<sk_expr *, sk_expr *>> seeds;
		for (size_t i = 0; i < dc.size(); i++) seeds.push_back({ sd.roots[1 + dc[i]], gc[i] });
		std::vector<sk_expr *> wrt, gw;
		for (uint32_t j : dc) wrt.push_back(sd.params[j]);
		for (uint32_t k : df) wrt.push_back(sd.params[n0 + k]);
		if (!grad_seeds(ctx, seeds, wrt, gw)) raise_last();
		for (sk_expr *e : gw) if (e) own(e);
		/* at iteration t: the carries of forward iteration t (rows of the stacks); the hoisted values: the loop's own operands */
		std::map<const sk_expr *, sk_expr *> repl;
		Ref at = b.reshape(Ref::borrow(t), { Item(1) });
		for (uint32_t j = 0; j < nc; j++) {
			sk_expr *stack = own(result_of(ctx, x, (uint32_t)sd.counter + 1 + j));
			Ref row = b.reshape(b.take(Ref::borrow(stack), at, 0), items_of(sd.params[j]->t));
			repl[sd.params[j]] = own(row.p); row.p = nullptr;
		}
		for (uint32_t k = 0; k < sd.nf; k++) repl[sd.params[n0 + k]] = x->in[n0 + k];
		std::vector<sk_expr *> nn, sub;
		for (sk_expr *e : gw) if (e) nn.push_back(e);
		if (!nn.empty() && !substitute(ctx, nullptr, 0, nn, sub, nullptr, nullptr, &repl)) raise_last();
		for (sk_expr *e : sub) own(e);
		std::vector<sk_expr *> next, params{ t }, init;
		size_t q = 0;
		auto take_g = [&](size_t i) { return gw[i] ? sub[q++] : nullptr; };
		Ref tn = b.sub(Ref::borrow(t), 1);
		next.push_back(own(tn.p)); tn.p = nullptr;
		Ref t0 = b.sub(Ref::borrow(own(result_of(ctx, x, (uint32_t)sd.counter))), 1);
		init.push_back(own(t0.p)); t0.p = nullptr;
		for (size_t i = 0; i < dc.size(); i++) {
			const Type &ty = sd.params[dc[i]]->t;
			sk_expr *g = take_g(i);
			next.push_back(g ? g : zeros(ty));
			params.push_back(gc[i]);
			init.push_back(gk[dc[i]] ? gk[dc[i]] : zeros(ty));
		}
		for (size_t i = 0; i < df.size(); i++) {
			sk_expr *g = take_g(dc.size() + i);
			Ref s = g ? b.add(Ref::borrow(acc[i]), Ref::borrow(g)) : Ref::borrow(acc[i]);
			next.push_back(own(s.p)); s.p = nullptr;
			params.push_back(acc[i]);
			init.push_back(zeros(sd.params[n0 + df[i]]->t));
		}
		Ref pr = b.less(-1, Ref::borrow(t));
		sk_expr *bw = while_node(ctx, pr.p, next, params, init, sd.max_trips);
		if (!bw) raise_last();
		own(bw);
		for (size_t i = 0; i < dc.size(); i++) if (need[dc[i]]) share[dc[i]] = result_of(ctx, bw, (uint32_t)(1 + i));
		for (size_t i = 0; i < df.size(); i++) share[n0 + df[i]] = result_of(ctx, bw, (uint32_t)(1 + dc.size() + i));
		ok = true;
	} catch (const Fail &f) {
		fail(f.st, "grad() of while_loop(): %s", f.msg.c_str());
	}
	for (sk_expr *e : held) release(e);
	return ok;
}

/* custom_vjp: the user's gradients with the parameters, the results and the cotangents bound */
bool custom_vjp(sk_context *ctx, sk_expr *x, const std::vector<sk_expr *> &gk, const std::vector<bool> &need, std::vector<sk_expr *> &share)
{
	const CtlDef &sd = *x->ext->ctl;
	std::vector<sk_expr *> held;
	bool ok = false;
	try {
		Builder b(ctx);
		std::map<const sk_expr *, sk_expr *> repl;
		for (uint32_t k = 0; k < sd.n0; k++) repl[sd.uparams[k]] = x->in[k];
		for (uint32_t j = 0; j < sd.nout; j++) {
			sk_expr *r = result_of(ctx, x, j);
			held.push_back(r);
			repl[sd.uroots[j]] = r;
			sk_expr *g = gk[j];
			if (!g) {
				const Type &ct = sd.cot[j]->t;
				Ref z = b.full(items_of(ct), 0.0, ct.dtype);
				g = z.p; z.p = nullptr;
				held.push_back(g);
			}
			repl[sd.cot[j]] = g;
		}
		for (uint32_t k = 0; k < sd.n0; k++) {
			if (!need[k] || !sd.grads[k]) continue;
			std::vector<sk_expr *> r;
			if (!substitute(ctx, nullptr, 0, { sd.grads[k] }, r, nullptr, nullptr, &repl)) raise_last();
			share[k] = r[0];
		}
		ok = true;
	} catch (const Fail &f) {
		fail(f.st, "grad() of custom_vjp(): %s", f.msg.c_str());
	}
	for (sk_expr *e : held) release(e);
	return ok;
}

}   // namespace

bool ctl_vjp(sk_context *ctx, sk_expr *x, const std::vector<sk_expr *> &gk, const std::vector<bool> &need, std::vector<sk_expr *> &share)
{
	share.assign(x->n, nullptr);
	if (x->op == SKOP_CALLBACK) return true;   /* gradients stop at a callback: its operands get none from it */
	bool ok = x->op == SKOP_COND ? cond_vjp(ctx, x, gk, need, share) : x->op == SKOP_WHILE_LOOP ? while_vjp(ctx, x, gk, need, share) : custom_vjp(ctx, x, gk, need, share);
	if (!ok) for (sk_expr *&e : share) if (e) { release(e); e = nullptr; }
	return ok;
}

/* ---- running a graph in parts around its loops and branches ---- */

namespace {

using TV = std::shared_ptr<DLManagedTensorVersioned>;
TV owned(DLManagedTensorVersioned *t) { return TV(t, [](DLManagedTensorVersioned *m) { if (m && m->deleter) m->deleter(m); }); }
TV borrowed(DLManagedTensorVersioned *t) { return TV(t, [](DLManagedTensorVersioned *) {}); }

sk_graph *part(const sk_graph *g, const std::vector<sk_expr *> &outs)   /* outs: new references, taken */
{
	std::vector<std::string> names;
	for (size_t k = 0; k < outs.size(); k++) names.push_back("o" + std::to_string(k));
	return graph_with_outputs(g, names, outs);
}

/* a Float32 1/0 of a predicate (every backend returns a Float32; a Bool result is not every backend's) */
sk_expr *pred_value(sk_context *ctx, sk_expr *p)
{
	try {
		Builder b(ctx);
		Ref r = b.where(Ref::borrow(p), b.full({}, 1.0, SK_FLOAT32), b.full({}, 0.0, SK_FLOAT32));
		sk_expr *e = r.p; r.p = nullptr;
		return e;
	} catch (const Fail &f) { fail(f.st, "%s", f.msg.c_str()); return nullptr; }
}

std::shared_ptr<CtlPlan> make_plan(sk_graph *g, const std::vector<uint32_t> &req)
{
	sk_context *ctx = g->ctx;
	auto pl = std::make_shared<CtlPlan>();
	std::vector<sk_expr *> roots;
	std::vector<std::string> names;
	for (uint32_t k : req) { roots.push_back(retain(g->outs[k])); names.push_back(g->out_names[k]); }
	/* scans and custom_vjps that hold a loop or a branch: their decompositions (the loops and branches come out) */
	for (int round = 0; round < 16; round++) {
		std::unordered_map<const sk_expr *, bool> memo;
		std::set<const sk_expr *> ex;
		for (sk_expr *e : topo(roots)) if ((e->op == SKOP_SCAN || e->op == SKOP_CUSTOM_VJP) && ctl_inside(e, memo)) ex.insert(e);
		if (ex.empty()) break;
		std::vector<sk_expr *> nr;
		bool ok = substitute(ctx, nullptr, 0, roots, nr, nullptr, &ex);
		for (sk_expr *e : roots) release(e);
		roots = nr;
		if (!ok) return nullptr;
	}
	for (sk_expr *e : roots) pl->held.push_back(e);
	std::map<const sk_expr *, sk_expr *> repl;   /* the results of the parts made so far -> their Inputs */
	std::vector<sk_expr *> order = topo(roots);
	std::unordered_map<const sk_expr *, std::vector<sk_expr *>> results;   /* a node -> its RESULT nodes in the graph */
	for (sk_expr *e : order) if (e->op == SKOP_RESULT && (e->in[0]->op == SKOP_WHILE_LOOP || e->in[0]->op == SKOP_COND || e->in[0]->op == SKOP_CALLBACK)) results[e->in[0]].push_back(e);
	for (sk_expr *x : order) {
		if (x->op != SKOP_WHILE_LOOP && x->op != SKOP_COND && x->op != SKOP_CALLBACK) continue;
		const CtlDef &sd = *x->ext->ctl;
		auto st = std::make_unique<CtlStep>();
		st->x = x;
		uint64_t id = serial.fetch_add(1);
		if (x->op == SKOP_CALLBACK) {   /* its operands (a part of their own, if it has any), then the call; its results inputs of the later parts */
			if (x->n) {
				std::vector<sk_expr *> ops(x->in, x->in + x->n), r;
				if (!substitute(ctx, nullptr, 0, ops, r, nullptr, nullptr, &repl)) return nullptr;
				if (!(st->ops = part(g, r))) return nullptr;
			}
			for (uint32_t j = 0; j < x->ext->outputs.size(); j++) {
				char role[32];
				snprintf(role, sizeof role, "r%u", j);
				sk_expr *in = new_input(ctx, x->ext->outputs[j], role, id);
				if (!in) return nullptr;
				pl->held.push_back(in);
				st->res.push_back(in->name);
				for (sk_expr *r : results[x]) if ((uint32_t)r->iv[0] == j) repl[r] = in;
			}
			pl->steps.push_back(std::move(st));
			continue;
		}
		if (x->op == SKOP_WHILE_LOOP) {   /* the carries the graph reads: the caller's, the counter, a stack only where a result reads it */
			std::vector<bool> lv(sd.n0, false);
			for (uint32_t j = 0; j < sd.n0; j++) lv[j] = j < sd.nout || (int32_t)j == sd.counter;
			for (sk_expr *r : results[x]) lv[(size_t)r->iv[0]] = true;
			for (uint32_t j = 0; j < sd.n0; j++) if (lv[j]) st->live.push_back(j);
		}
		/* the operands */
		{
			std::vector<sk_expr *> ops, r;
			if (x->op == SKOP_COND) ops.assign(x->in, x->in + x->n);
			else {
				for (uint32_t j : st->live) ops.push_back(x->in[j]);
				for (uint32_t k = 0; k < sd.nf; k++) ops.push_back(x->in[sd.n0 + k]);
			}
			if (!substitute(ctx, nullptr, 0, ops, r, nullptr, nullptr, &repl)) return nullptr;
			if (x->op == SKOP_COND) {
				sk_expr *pv = pred_value(ctx, r[0]);
				if (!pv) { for (sk_expr *e : r) release(e); return nullptr; }
				release(r[0]);
				r[0] = pv;
			}
			if (!(st->ops = part(g, r))) return nullptr;
		}
		if (x->op == SKOP_COND) {
			std::vector<sk_expr *> t, f;
			for (uint32_t j = 0; j < sd.nout; j++) { t.push_back(retain(sd.roots[j])); f.push_back(retain(sd.roots[sd.nout + j])); }
			if (!(st->a = part(g, t)) || !(st->b = part(g, f))) return nullptr;
		} else {
			sk_expr *p0 = pred_value(ctx, sd.roots[0]);
			if (!p0 || !(st->a = part(g, { p0 }))) return nullptr;
			std::map<const sk_expr *, sk_expr *> nx;
			for (uint32_t j = 0; j < sd.n0; j++) nx[sd.params[j]] = sd.roots[1 + j];
			std::vector<sk_expr *> pn;
			if (!substitute(ctx, nullptr, 0, { sd.roots[0] }, pn, nullptr, nullptr, &nx)) return nullptr;
			sk_expr *p1 = pred_value(ctx, pn[0]);
			release(pn[0]);
			if (!p1) return nullptr;
			std::vector<sk_expr *> o;
			for (uint32_t j : st->live) o.push_back(retain(sd.roots[1 + j]));
			o.push_back(p1);
			if (!(st->b = part(g, o))) return nullptr;
		}
		/* its results become inputs of the later parts */
		for (uint32_t j = 0; j < x->ext->outputs.size(); j++) {
			char role[32];
			snprintf(role, sizeof role, "r%u", j);
			sk_expr *in = new_input(ctx, x->ext->outputs[j], role, id);
			if (!in) return nullptr;
			pl->held.push_back(in);
			st->res.push_back(in->name);
			for (sk_expr *r : results[x]) if ((uint32_t)r->iv[0] == j) repl[r] = in;
		}
		pl->steps.push_back(std::move(st));
	}
	std::vector<sk_expr *> last;
	if (!substitute(ctx, nullptr, 0, roots, last, nullptr, nullptr, &repl)) return nullptr;
	if (!(pl->last = graph_with_outputs(g, names, last))) return nullptr;
	return pl;
}

/* the bindings of a part's inputs: values of this call (mine), else the caller's */
std::vector<sk_binding> bindings(const sk_graph *pg, const std::map<std::string, sk_binding> &caller, const std::map<std::string, TV> &mine)
{
	std::vector<sk_binding> b;
	for (const std::string &n : pg->in_names) {
		auto it = mine.find(n);
		if (it != mine.end()) {
			sk_binding x;
			memset(&x, 0, sizeof x);
			x.name = n.c_str();
			x.value.kind = SK_OPERAND_TENSOR;
			x.value.u.tensor = it->second.get();
			b.push_back(x);
			continue;
		}
		auto ic = caller.find(n);
		if (ic != caller.end()) b.push_back(ic->second);
	}
	return b;
}

/* a part run on the values at hand: its outputs (an output that is an input: that value itself) */
bool run_part(sk_graph *pg, const std::map<std::string, sk_binding> &caller, const std::map<std::string, TV> &mine, std::vector<TV> &out)
{
	std::vector<sk_binding> b = bindings(pg, caller, mine);
	std::vector<DLManagedTensorVersioned *> r(pg->outs.size(), nullptr);
	if (sk_run_sync(pg, b.data(), b.size(), nullptr, r.data(), r.size()) != SK_OK) return false;
	out.clear();
	for (size_t k = 0; k < r.size(); k++) {
		sk_expr *o = pg->outs[k];
		if (o->op == SKOP_INPUT) {
			auto it = mine.find(o->name);
			if (it != mine.end()) { if (r[k] && r[k]->deleter) r[k]->deleter(r[k]); out.push_back(it->second); continue; }
			auto ic = caller.find(o->name);
			if (ic != caller.end() && ic->second.value.kind == SK_OPERAND_TENSOR) { if (r[k] && r[k]->deleter) r[k]->deleter(r[k]); out.push_back(borrowed(ic->second.value.u.tensor)); continue; }
		}
		out.push_back(owned(r[k]));
	}
	return true;
}

/* the value of a 0-d predicate (Float32 1/0) */
bool truth(sk_context *ctx, const TV &t, bool *v)
{
	const DLManagedTensorVersioned *m = t.get();
	DLManagedTensorVersioned *h = nullptr;
	if (!device_is_host(m->dl_tensor.device)) {
		if (sk_transfer(ctx, m, "cpu", &h) != SK_OK) return false;
		m = h;
	}
	const uint8_t *p = (const uint8_t *)m->dl_tensor.data + m->dl_tensor.byte_offset;
	const DLDataType &d = m->dl_tensor.dtype;
	if (d.code == kDLFloat && d.bits == 32) { float f; memcpy(&f, p, 4); *v = f != 0; }
	else if (d.code == kDLFloat && d.bits == 64) { double f; memcpy(&f, p, 8); *v = f != 0; }
	else *v = p[0] != 0;
	if (h && h->deleter) h->deleter(h);
	return true;
}

/* an owning tensor of a value (a view that holds it) */
void tv_release(void *p) { delete (TV *)p; }

}   // namespace

bool graph_has_ctl(sk_graph *g)
{
	{ std::lock_guard<std::mutex> hl(g->hit_mu); if (g->ctl >= 0) return g->ctl > 0; }   /* (item ii: every run asks; not under g->mu, which a compile may hold) */
	std::lock_guard<std::recursive_mutex> l(g->mu);
	int ctl = 0;
	std::unordered_map<const sk_expr *, bool> memo;
	for (sk_expr *e : topo(g->outs)) if (SKOP_IS_NAMED(e->op) && (e->op == SKOP_WHILE_LOOP || e->op == SKOP_COND || e->op == SKOP_CALLBACK || ((e->op == SKOP_SCAN || e->op == SKOP_CUSTOM_VJP) && ctl_inside(e, memo)))) { ctl = 1; break; }
	std::lock_guard<std::mutex> hl(g->hit_mu);
	g->ctl = ctl;
	return ctl > 0;
}

sk_status ctl_run(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, const sk_run_options *opts, sk_job **out)
{
	std::shared_ptr<CtlPlan> pl;
	{
		std::lock_guard<std::recursive_mutex> l(g->mu);
		auto it = g->ctl_plans.find(req);
		if (it != g->ctl_plans.end()) pl = it->second;
		else {
			clear_error();
			if (!(pl = make_plan(g, req))) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "The parts of a graph with control flow");
			g->ctl_plans[req] = pl;
		}
	}
	std::map<std::string, sk_binding> caller;
	for (size_t i = 0; i < ninputs; i++) if (inputs[i].name) caller[inputs[i].name] = inputs[i];
	std::map<std::string, TV> mine;
	sk_context *ctx = g->ctx;
	for (auto &stp : pl->steps) {
		CtlStep &st = *stp;
		const CtlDef &sd = *st.x->ext->ctl;
		std::vector<TV> ops, res;
		if (st.x->op == SKOP_CALLBACK) {
			if (st.ops && !run_part(st.ops, caller, mine, ops)) return last_status();
			std::vector<TV> host;   /* (the function reads them on the host) */
			std::vector<const DLManagedTensorVersioned *> in;
			for (TV &t : ops) {
				if (device_is_host(t->dl_tensor.device)) host.push_back(t);
				else {
					DLManagedTensorVersioned *h = nullptr;
					if (sk_transfer(ctx, t.get(), "cpu", &h) != SK_OK) return last_status();
					host.push_back(owned(h));
				}
				in.push_back(host.back().get());
			}
			size_t no = sd.cb->dtype.size();
			std::vector<DLManagedTensorVersioned *> out(no, nullptr);
			clear_error();
			sk_status cs = sd.cb->fn(sd.cb->user_data, in.data(), in.size(), out.data(), no);
			for (size_t j = 0; j < no; j++) {
				if (cs == SK_OK && !out[j]) cs = fail(SK_E_VALUE, "callback: result %zu was not given", j);
				if (out[j]) res.push_back(owned(out[j]));
			}
			if (cs != SK_OK) return last_status() != SK_OK ? last_status() : fail(cs, "callback: the function failed");
			for (size_t j = 0; j < st.res.size() && j < res.size(); j++) mine[st.res[j]] = res[j];
			continue;
		}
		if (!run_part(st.ops, caller, mine, ops)) return last_status();
		std::map<std::string, TV> p;   /* the body's parameters */
		if (st.x->op == SKOP_COND) {
			for (size_t k = 0; k < sd.params.size(); k++) p[sd.params[k]->name] = ops[1 + k];
			bool v;
			if (!truth(ctx, ops[0], &v)) return last_status();
			if (!run_part(v ? st.a : st.b, caller, p, res)) return last_status();
		} else {
			size_t nl = st.live.size();
			for (size_t i = 0; i < nl; i++) p[sd.params[st.live[i]]->name] = ops[i];
			for (uint32_t k = 0; k < sd.nf; k++) p[sd.params[sd.n0 + k]->name] = ops[nl + k];
			std::vector<TV> pv;
			bool v;
			if (!run_part(st.a, caller, p, pv) || !truth(ctx, pv[0], &v)) return last_status();
			for (int64_t trips = 0; v && (sd.max_trips < 0 || trips < sd.max_trips); trips++) {
				std::vector<TV> nx;
				if (!run_part(st.b, caller, p, nx)) return last_status();
				for (size_t i = 0; i < nl; i++) p[sd.params[st.live[i]]->name] = nx[i];
				if (!truth(ctx, nx[nl], &v)) return last_status();
			}
			res.assign(sd.n0, nullptr);
			for (size_t i = 0; i < nl; i++) res[st.live[i]] = p[sd.params[st.live[i]]->name];
		}
		for (size_t j = 0; j < st.res.size() && j < res.size(); j++) if (res[j]) mine[st.res[j]] = res[j];
	}
	/* the rest, synchronously (its inputs are values of this call); an output that is one of those values: an owning view of it */
	std::vector<sk_binding> b = bindings(pl->last, caller, mine);
	sk_run_options o = opts ? *opts : sk_run_options{ sizeof(sk_run_options), nullptr, 0, nullptr, 0, -1 };
	std::vector<const char *> on;
	for (const std::string &n : pl->last->out_names) on.push_back(n.c_str());
	o.outputs = on.data();
	o.noutputs = on.size();
	o.async_min_ns = INT64_MAX;
	sk_status s = sk_run(pl->last, b.data(), b.size(), &o, out);
	if (s != SK_OK) return s;
	/* waited for here: async_min_ns alone does not make the run synchronous. A run whose lease waits (the device's memory or its turn is not there
	 * yet, as under another process's load) or that is queued in a batch comes back unfinished, bound to the values of `mine`, which are freed
	 * when this returns: it then read freed tensors when it started (control.phpt's intermittent segfault in view_of(), at its alias of an input).
	 * A failure stays the job's, as a run's does */
	sk_job_state js;
	(void)sk_job_wait(*out, -1, &js);
	ctl_own_results(*out, [&](const DLManagedTensorVersioned *t) -> DLManagedTensorVersioned * {
		for (auto &kv : mine) if (kv.second.get() == t) return view_of(t, tv_release, new TV(kv.second));
		return nullptr;
	});
	return SK_OK;
}

}   // namespace sk

using namespace sk;

namespace {
sk_status check_params(const char *what, sk_expr *const *p, size_t n, std::unordered_set<const sk_expr *> &ps)
{
	for (size_t j = 0; j < n; j++) {
		if (!p[j] || p[j]->op != SKOP_INPUT) return fail(SK_E_VALUE, "%s(): the body's parameters must be Inputs (parameter %zu is not)", what, j);
		if (!ps.insert(p[j]).second) return fail(SK_E_VALUE, "%s(): parameter %zu is given twice", what, j);
		if (!known(p[j]->t)) return fail(SK_E_VALUE, "%s(): parameter %zu has no known type or shape", what, j);
	}
	return SK_OK;
}
}

extern "C" SK_API sk_status sk_callback(sk_context *ctx, const sk_callback_def *def, const sk_operand *operands, size_t n, sk_expr **out, size_t nout)
{
	if (!ctx || !def || !def->fn || !out || (n && !operands)) return fail(SK_E_INVALID_ARGUMENT, "sk_callback(): NULL argument");
	if (def->noutputs == 0) return fail(SK_E_VALUE, "callback(): no results");
	if (nout < def->noutputs) return fail(SK_E_INVALID_ARGUMENT, "callback() has %zu results: no room for them", def->noutputs);
	std::vector<sk_expr *> ops;
	for (size_t k = 0; k < n; k++) {
		if (operands[k].kind != SK_OPERAND_EXPR || !operands[k].u.expr) return fail(SK_E_INVALID_ARGUMENT, "callback(): operand %zu must be an expression", k);
		ops.push_back(operands[k].u.expr);
	}
	auto cb = std::make_shared<CbDef>();
	for (size_t j = 0; j < def->noutputs; j++) {
		int32_t nd = def->output_ndims ? def->output_ndims[j] : -1;
		if (nd > MAX_NDIM) return fail(SK_E_VALUE, "callback(): result %zu has %d dimensions (at most %d)", j, nd, MAX_NDIM);
		cb->dtype.push_back(def->output_dtypes ? (int32_t)def->output_dtypes[j] : -1);
		cb->ndim.push_back(nd);
		std::vector<int64_t> d;
		for (int32_t a = 0; a < nd; a++) d.push_back(def->output_dims && def->output_dims[j] ? def->output_dims[j][a].value : -1);
		cb->dims.push_back(d);
		if (!n && (cb->dtype.back() < 0 || nd < 0))   /* (no operand to take them from: a program of unknown types is nothing a backend can claim) */
			return fail(SK_E_VALUE, "callback(): a callback without operands needs its result's dtype and rank declared (result %zu)", j);
	}
	clear_error();
	auto sd = std::make_shared<CtlDef>();
	sd->kind = SKOP_CALLBACK;
	sd->nout = (uint32_t)def->noutputs;
	sd->cb = cb;
	auto ext = std::make_shared<Ext>();
	ext->name = "callback";
	ext->ctl = sd;
	ext->ctx = ctx;
	{
		sk_attr a;
		memset(&a, 0, sizeof a);
		a.name = "nout"; a.kind = SK_ATTR_INT; a.u.i = sd->nout;
		ext->attrs.copy_from(&a, 1);
	}
	ext->outputs = cb->outputs(ops.data(), (uint32_t)ops.size());
	char key[64];
	snprintf(key, sizeof key, "callback.%p", (void *)cb.get());   /* (each function its own: plans of two never merge) */
	ext->key = key;
	cb->fn = def->fn;   /* (set last: the user data is ours to free from here on) */
	cb->user_data = def->user_data;
	cb->free_user_data = def->free_user_data;
	std::vector<sk_expr *> in;
	for (sk_expr *e : ops) in.push_back(retain(e));
	Type t;
	sk_expr *x = expr_new(ctx, SKOP_CALLBACK, t, in.data(), (uint32_t)in.size(), nullptr, 0, 0);
	x->ext = ext;
	for (size_t k = 0; k < def->noutputs; k++) out[k] = result_of(ctx, x, (uint32_t)k);
	release(x);
	return SK_OK;
}

extern "C" SK_API sk_status sk_while_loop(sk_context *ctx, sk_expr *cond_output, sk_expr *const *body_outputs, sk_expr *const *carry_params, size_t ncarry,
	sk_expr *const *init, int64_t max_trips, sk_expr **out)
{
	if (!ctx || !out || !cond_output || (ncarry && (!body_outputs || !carry_params || !init))) return fail(SK_E_INVALID_ARGUMENT, "sk_while_loop(): NULL argument");
	if (ncarry == 0) return fail(SK_E_VALUE, "while_loop(): no carries");
	if (max_trips < -1) return fail(SK_E_VALUE, "while_loop(): max_trips must be -1 (unbounded) or at least 0");
	if (!is_pred(cond_output)) return fail(SK_E_TYPE, "while_loop(): the predicate must be a 0-d Bool");
	std::unordered_set<const sk_expr *> ps;
	sk_status st = check_params("while_loop", carry_params, ncarry, ps);
	if (st != SK_OK) return st;
	for (size_t j = 0; j < ncarry; j++) {
		if (!body_outputs[j] || !init[j]) return fail(SK_E_INVALID_ARGUMENT, "sk_while_loop(): NULL argument");
		if (!same_type(init[j]->t, carry_params[j]->t)) return fail(SK_E_TYPE, "while_loop(): the initial value of carry %zu has another type than its parameter", j);
		if (!same_type(body_outputs[j]->t, carry_params[j]->t)) return fail(SK_E_TYPE, "while_loop(): the body's next value of carry %zu has another type than the carry", j);
	}
	if (max_trips == 0) {   /* no iteration: the initial carries */
		for (size_t k = 0; k < ncarry; k++) out[k] = retain(init[k]);
		return SK_OK;
	}
	clear_error();
	sk_expr *x = while_node(ctx, cond_output, std::vector<sk_expr *>(body_outputs, body_outputs + ncarry), std::vector<sk_expr *>(carry_params, carry_params + ncarry),
		std::vector<sk_expr *>(init, init + ncarry), max_trips);
	if (!x) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "while_loop(): failed");
	for (size_t k = 0; k < ncarry; k++) out[k] = result_of(ctx, x, (uint32_t)k);
	release(x);
	return SK_OK;
}

extern "C" SK_API sk_status sk_cond(sk_context *ctx, sk_expr *pred, sk_expr *const *true_outputs, sk_expr *const *false_outputs, size_t nout,
	sk_expr *const *params, size_t nparams, sk_expr *const *operands, sk_expr **out)
{
	if (!ctx || !out || !pred || (nout && (!true_outputs || !false_outputs)) || (nparams && (!params || !operands))) return fail(SK_E_INVALID_ARGUMENT, "sk_cond(): NULL argument");
	if (nout == 0) return fail(SK_E_VALUE, "cond(): the branches give no values");
	if (!is_pred(pred)) return fail(SK_E_TYPE, "cond(): the predicate must be a 0-d Bool");
	std::unordered_set<const sk_expr *> ps;
	sk_status st = check_params("cond", params, nparams, ps);
	if (st != SK_OK) return st;
	for (size_t k = 0; k < nparams; k++) {
		if (!operands[k]) return fail(SK_E_INVALID_ARGUMENT, "sk_cond(): NULL argument");
		if (!same_type(operands[k]->t, params[k]->t)) return fail(SK_E_TYPE, "cond(): operand %zu has another type than its parameter", k);
	}
	for (size_t j = 0; j < nout; j++) {
		if (!true_outputs[j] || !false_outputs[j]) return fail(SK_E_INVALID_ARGUMENT, "sk_cond(): NULL argument");
		if (!known(true_outputs[j]->t)) return fail(SK_E_VALUE, "cond(): result %zu of the true branch has no known type or shape", j);
		if (!same_type(true_outputs[j]->t, false_outputs[j]->t)) return fail(SK_E_TYPE, "cond(): result %zu has another type in the false branch than in the true one", j);
	}
	clear_error();
	std::vector<sk_expr *> roots(true_outputs, true_outputs + nout), ops{ pred };
	roots.insert(roots.end(), false_outputs, false_outputs + nout);
	ops.insert(ops.end(), operands, operands + nparams);
	auto sd = std::make_shared<CtlDef>();
	sd->kind = SKOP_COND;
	sd->nout = (uint32_t)nout;
	sk_expr *x = make_ctl(ctx, sd, roots, std::vector<sk_expr *>(params, params + nparams), ops);
	if (!x) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "cond(): failed");
	for (size_t k = 0; k < nout; k++) out[k] = result_of(ctx, x, (uint32_t)k);
	release(x);
	return SK_OK;
}

extern "C" SK_API sk_status sk_custom_vjp(sk_context *ctx, sk_expr *const *outputs, size_t nout, sk_expr *const *params, size_t nparams,
	sk_expr *const *cotangents, sk_expr *const *grads, sk_expr *const *operands, sk_expr **out)
{
	if (!ctx || !out || !nout || !outputs || (nparams && (!params || !grads || !operands)) || !cotangents) return fail(SK_E_INVALID_ARGUMENT, "sk_custom_vjp(): NULL argument");
	std::unordered_set<const sk_expr *> ps;
	sk_status st = check_params("custom_vjp", params, nparams, ps);
	if (st != SK_OK) return st;
	st = check_params("custom_vjp", cotangents, nout, ps);
	if (st != SK_OK) return st;
	for (size_t k = 0; k < nparams; k++) {
		if (!operands[k]) return fail(SK_E_INVALID_ARGUMENT, "sk_custom_vjp(): NULL argument");
		if (!same_type(operands[k]->t, params[k]->t)) return fail(SK_E_TYPE, "custom_vjp(): operand %zu has another type than its parameter", k);
		if (grads[k] && !same_type(grads[k]->t, params[k]->t)) return fail(SK_E_TYPE, "custom_vjp(): the gradient of parameter %zu has another type than the parameter", k);
	}
	for (size_t j = 0; j < nout; j++) {
		if (!outputs[j]) return fail(SK_E_INVALID_ARGUMENT, "sk_custom_vjp(): NULL argument");
		if (!known(outputs[j]->t)) return fail(SK_E_VALUE, "custom_vjp(): result %zu has no known type or shape", j);
		if (!same_type(cotangents[j]->t, outputs[j]->t) && !(diffable(cotangents[j]->t.dtype) && !diffable(outputs[j]->t.dtype)))
			return fail(SK_E_TYPE, "custom_vjp(): the cotangent of result %zu has another type than the result", j);
	}
	clear_error();
	auto sd = std::make_shared<CtlDef>();
	sd->kind = SKOP_CUSTOM_VJP;
	sd->nout = (uint32_t)nout;
	for (size_t k = 0; k < nparams; k++) { sd->uparams.push_back(retain(params[k])); sd->grads.push_back(grads[k] ? retain(grads[k]) : nullptr); }
	for (size_t j = 0; j < nout; j++) { sd->uroots.push_back(retain(outputs[j])); sd->cot.push_back(retain(cotangents[j])); }
	sk_expr *x = make_ctl(ctx, sd, std::vector<sk_expr *>(outputs, outputs + nout), std::vector<sk_expr *>(params, params + nparams),
		std::vector<sk_expr *>(operands, operands + nparams));
	if (!x) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "custom_vjp(): failed");
	for (size_t k = 0; k < nout; k++) out[k] = result_of(ctx, x, (uint32_t)k);
	release(x);
	return SK_OK;
}
