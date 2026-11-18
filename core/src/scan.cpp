// SPDX-License-Identifier: MIT OR Apache-2.0
/* scan: a loop over the leading axis of stacked tensors (sk_scan), its decomposition (the unrolled loop), its body as a program for a backend that
 * claims it, and its gradient (a reverse scan).
 *
 * A scan node holds its body: the expressions of one iteration over Inputs of its own (the carries, one row of each stacked tensor, and the values
 * that do not change from one iteration to the next: inputs, tensors and what is computed from them outside, hoisted out as operands). The body's
 * scalars are fixed values of the body (part of the plan's key). When it is made, the gradient of the body with respect to every input of it is
 * built once: the values of the forward iterations that it reads and that depend on the carries are kept per iteration (extra stacked results,
 * the "residuals"); grad() makes a reverse scan whose body is that gradient with the residuals as rows. What depends only on the rows and the
 * loop-invariant values (a weight cast to BFloat16, a transposed weight) is computed again in the backward body instead of being stored. */
#include "core.h"
#include "graph.h"
#include "build.h"
#include <atomic>
#include <unordered_map>
#include <unordered_set>

namespace sk {

struct ScanDef {
	std::vector<sk_expr *> params;   /* held: the body's Inputs: nc carries, nx rows, nf loop-invariant values */
	std::vector<sk_expr *> roots;    /* held: nc next carries, ny stacked values, nr residuals */
	uint32_t nc = 0, nx = 0, nf = 0, ny = 0, nr = 0;
	int64_t length = 0;
	bool reverse = false;
	std::vector<sk_expr *> seed_c, seed_y;   /* held (NULL: not differentiable): the gradients of the next carries and of the stacked values, as Inputs */
	std::vector<sk_expr *> dparam;           /* held (NULL: none): the gradient of the body with respect to each of params */
	std::vector<sk_expr *> res_node, res_in; /* per residual: the body's node (borrowed: roots hold it) and the Input standing for it in the backward body */
	std::unique_ptr<sk::Bound> body;             /* the program of one iteration */
	~ScanDef()
	{
		for (auto *v : { &params, &roots, &seed_c, &seed_y, &dparam, &res_in }) for (sk_expr *e : *v) if (e) release(e);
	}
};

namespace {

using namespace bld;

std::atomic<uint64_t> serial{ 0 };

sk_expr *new_input(sk_context *ctx, const Type &t, const char *role)
{
	char name[64];
	sk_dim d[MAX_NDIM];
	sk_expr *e = nullptr;

	snprintf(name, sizeof name, "scan.%llu.%s", (unsigned long long)serial.fetch_add(1), role);
	for (int a = 0; a < t.ndim; a++) { memset(&d[a], 0, sizeof d[a]); d[a].value = t.dims[a]; }
	if (sk_input(ctx, name, (sk_dtype)t.dtype, t.ndim, d, &e) != SK_OK) return nullptr;
	return e;
}

bool diffable(const sk_expr *e) { return e->t.dtype >= 0 && is_float(e->t.dtype) && !is_quant(e->t.dtype); }

/* operands first, every node once */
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

Type stacked(const Type &t, int64_t n)
{
	Type s = t;
	s.ndim = t.ndim + 1;
	s.dims[0] = n;
	for (int a = 0; a < t.ndim; a++) s.dims[a + 1] = t.dims[a];
	return s;
}

bool same_type(const Type &a, const Type &b)
{
	if (a.dtype != b.dtype || a.ndim != b.ndim) return false;
	for (int i = 0; i < a.ndim; i++) if (a.dims[i] != b.dims[i]) return false;
	return true;
}

/* the body's program: INPUT steps numbered as params, every root an output, the scalars fixed */
void patch_body(sk::Bound *b, const ScanDef &sd)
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
	pg.p.params = pg.params.empty() ? nullptr : pg.params.data();   /* (the tensors its decompositions made: constants of the body) */
}

/* the scan node: body roots over params (carries, rows, loop-invariant values; the latter's operands fops) applied to init and xs; values the
 * body reads from outside are hoisted out as further loop-invariant operands. residuals: build the gradient of the body and keep what it reads. */
sk_expr *make_scan(sk_context *ctx, std::vector<sk_expr *> roots, uint32_t nc, std::vector<sk_expr *> cparams, std::vector<sk_expr *> xparams,
	std::vector<sk_expr *> fparams, const std::vector<sk_expr *> &init, const std::vector<sk_expr *> &xs, std::vector<sk_expr *> fops, int64_t length,
	bool reverse, bool residuals, bool checkpoint = false)
{
	auto sd = std::make_shared<ScanDef>();
	std::unordered_set<const sk_expr *> pset;
	for (auto *v : { &cparams, &xparams, &fparams }) for (sk_expr *p : *v) { pset.insert(p); sd->params.push_back(retain(p)); }

	/* the loop-invariant values read from outside: hoisted out (a node that does not depend on the iteration's inputs but on an input or a tensor
	 * of the graph); constants and what is computed from constants alone stay in the body */
	std::vector<sk_expr *> order = topo(roots, &pset);
	std::unordered_map<const sk_expr *, bool> outer, pdep;
	std::map<const sk_expr *, sk_expr *> repl;
	for (sk_expr *e : order) {
		if (e->op == SKOP_SCAN) { fail(SK_E_UNSUPPORTED, "scan(): a scan inside the body of a scan"); return nullptr; }
		bool o = !pset.count(e) && (e->op == SKOP_INPUT || e->op == OP_TENSOR), d = pset.count(e) > 0;
		if (!pset.count(e)) for (uint32_t k = 0; k < e->n; k++) { o = o || outer[e->in[k]]; d = d || pdep[e->in[k]]; }
		outer[e] = o && !d;
		pdep[e] = d;
	}
	auto hoist = [&](sk_expr *h) {
		if (repl.count(h)) return true;
		if (h->t.dtype < 0 || h->t.ndim < 0) { fail(SK_E_VALUE, "scan(): the body reads a value of unknown type from outside"); return false; }
		sk_expr *f = new_input(ctx, h->t, "f");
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
	sd->nc = nc; sd->nx = (uint32_t)xparams.size(); sd->nf = (uint32_t)(sd->params.size() - nc - xparams.size()); sd->ny = (uint32_t)roots.size() - nc;
	sd->length = length; sd->reverse = reverse;
	for (sk_expr *p : sd->params) pset.insert(p);

	if (residuals) {   /* the gradient of the body, once; what it reads of the iteration that depends on the carries is kept per iteration */
		std::vector<std::pair<sk_expr *, sk_expr *>> seeds;
		for (uint32_t j = 0; j < sd->roots.size(); j++) {
			sk_expr *r = sd->roots[j], *g = diffable(r) ? new_input(ctx, r->t, j < nc ? "dc" : "dy") : nullptr;
			if (diffable(r) && !g) return nullptr;
			(j < nc ? sd->seed_c : sd->seed_y).push_back(g);
			if (g) seeds.push_back({ r, g });
		}
		std::vector<sk_expr *> wrt;
		for (sk_expr *p : sd->params) if (diffable(p)) wrt.push_back(p);
		std::vector<sk_expr *> gw;
		if (!seeds.empty() && !grad_seeds(ctx, seeds, wrt, gw)) return nullptr;
		size_t q = 0;
		for (sk_expr *p : sd->params) sd->dparam.push_back(diffable(p) && !seeds.empty() ? gw[q++] : nullptr);
		/* the nodes of the iteration that depend on the carries */
		std::unordered_set<const sk_expr *> cset(cparams.begin(), cparams.end()), cdep;
		for (sk_expr *e : topo(sd->roots, &pset)) {
			bool d = cset.count(e) > 0;
			if (!pset.count(e)) for (uint32_t k = 0; k < e->n && !d; k++) d = cdep.count(e->in[k]) > 0;
			if (d) cdep.insert(e);
		}
		std::unordered_set<const sk_expr *> seen;
		std::vector<sk_expr *> st;
		for (sk_expr *g : sd->dparam) if (g && seen.insert(g).second) st.push_back(g);
		std::vector<sk_expr *> found;
		while (!st.empty()) {   /* (depth first; order of discovery is deterministic) */
			sk_expr *e = st.back();
			st.pop_back();
			if (cdep.count(e)) { found.push_back(e); continue; }
			if (pset.count(e)) continue;
			for (uint32_t k = 0; k < e->n; k++) if (seen.insert(e->in[k]).second) st.push_back(e->in[k]);
		}
		if (checkpoint) {   /* activation checkpointing: only the carries kept per iteration; the backward body computes the rest again from them */
			found.clear();
			for (sk_expr *p : cparams) if (diffable(p)) found.push_back(p);
		}
		for (sk_expr *e : found) {
			if (e->t.dtype < 0 || e->t.ndim < 0 || e->t.ndim >= MAX_NDIM) { fail(SK_E_UNSUPPORTED, "scan(): grad() needs a value of the iteration of unknown type or of %d dimensions", MAX_NDIM); return nullptr; }
			for (int a = 0; a < e->t.ndim; a++) if (e->t.dims[a] < 0) { fail(SK_E_UNSUPPORTED, "scan(): grad() needs the shapes of the iteration's values known"); return nullptr; }
			sk_expr *in = cset.count(e) ? retain(e) : new_input(ctx, e->t, "r");
			if (!in) return nullptr;
			sd->res_node.push_back(e);
			sd->res_in.push_back(in);
			sd->roots.push_back(retain(e));
		}
		sd->nr = (uint32_t)found.size();
	}

	/* the node */
	auto ext = std::make_shared<Ext>();
	ext->name = "scan";
	ext->scan = sd;
	ext->ctx = ctx;
	{
		sk_attr a[4];
		memset(a, 0, sizeof a);
		a[0].name = "length"; a[0].kind = SK_ATTR_INT; a[0].u.i = length;
		a[1].name = "reverse"; a[1].kind = SK_ATTR_BOOL; a[1].u.b = reverse;
		a[2].name = "ncarry"; a[2].kind = SK_ATTR_INT; a[2].u.i = nc;
		a[3].name = "nxs"; a[3].kind = SK_ATTR_INT; a[3].u.i = sd->nx;
		ext->attrs.copy_from(a, 4);
	}
	for (uint32_t j = 0; j < sd->roots.size(); j++) ext->outputs.push_back(j < nc ? sd->params[j]->t : stacked(sd->roots[j]->t, length));
	sd->body.reset(bound_build(sd->roots, {}));
	if (!sd->body) return nullptr;
	patch_body(sd->body.get(), *sd);
	ext->key = "scan";
	ext->key.append(sd->body->key);
	for (const sk_step &s : sd->body->prog->steps) if (s.kind == SK_STEP_INPUT) ext->key.append((const char *)&s.index, sizeof s.index);
	for (const sk_scalar &v : sd->body->scalars) ext->key.append((const char *)&v, sizeof v);   /* (the body's scalars are fixed values) */
	{
		uint32_t h[4] = { sd->nc, sd->nx, sd->nf, sd->nr };
		ext->key.append((const char *)h, sizeof h);
	}
	std::vector<sk_expr *> ops;
	for (sk_expr *e : init) ops.push_back(retain(e));
	for (sk_expr *e : xs) ops.push_back(retain(e));
	for (sk_expr *e : fops) ops.push_back(retain(e));
	Type t;   /* (several results: RESULT nodes) */
	sk_expr *x = expr_new(ctx, SKOP_SCAN, t, ops.data(), (uint32_t)ops.size(), nullptr, 0, 0);
	x->ext = ext;
	return x;
}

sk_expr *result_of(sk_context *ctx, sk_expr *x, uint32_t k)
{
	int64_t iv = k;
	sk_expr *in[1] = { retain(x) };
	return expr_new(ctx, SKOP_RESULT, x->ext->outputs[k], in, 1, &iv, 1, 0);
}

}   // namespace

bool scan_retype(const sk_expr *like, sk_expr *const *ops, uint32_t n, std::vector<Type> &outs)
{
	if (n != like->n) { fail(SK_E_VALUE, "scan(): %u operands, the loop has %u", n, like->n); return false; }
	for (uint32_t k = 0; k < n; k++) if (!same_type(ops[k]->t, like->in[k]->t)) { fail(SK_E_TYPE, "scan(): operand %u has another type than the loop was made for", k); return false; }
	outs = like->ext->outputs;
	return true;
}

sk::Bound *scan_body(sk_context *ctx, const sk_expr *x)
{
	(void)ctx;
	if (!x || x->op != SKOP_SCAN || !x->ext || !x->ext->scan) { fail(SK_E_INTERNAL, "not a scan"); return nullptr; }
	return x->ext->scan->body.get();
}

void scan_patch(sk::Bound *b, const sk_expr *x) { patch_body(b, *x->ext->scan); }

/* the unrolled loop: the body applied to each row in turn, the stacked values concatenated */
bool scan_unroll(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs)
{
	const ScanDef &sd = *x->ext->scan;
	try {
		Builder b(ctx);
		std::vector<Ref> carry, xsr;
		for (uint32_t j = 0; j < sd.nc; j++) carry.push_back(Ref::borrow(ops[j]));
		uint32_t nys = (uint32_t)sd.roots.size() - sd.nc;
		std::vector<std::vector<Ref>> rows(nys, std::vector<Ref>((size_t)sd.length));
		for (int64_t it = 0; it < sd.length; it++) {
			int64_t i = sd.reverse ? sd.length - 1 - it : it;
			std::map<const sk_expr *, sk_expr *> repl;
			std::vector<Ref> keep;
			for (uint32_t j = 0; j < sd.nc; j++) repl[sd.params[j]] = carry[j].p;
			for (uint32_t m = 0; m < sd.nx; m++) {
				const sk_expr *p = sd.params[sd.nc + m];
				Items d;
				for (int a = 0; a < p->t.ndim; a++) d.push_back(Item(p->t.dims[a]));
				std::vector<Range> r(1);
				r[0].start = bld::Bound(i); r[0].stop = bld::Bound(i + 1);
				keep.push_back(b.reshape(b.slice(Ref::borrow(ops[sd.nc + m]), r), d));
				repl[p] = keep.back().p;
			}
			for (uint32_t k = 0; k < sd.nf; k++) repl[sd.params[sd.nc + sd.nx + k]] = ops[sd.nc + sd.nx + k];
			std::vector<sk_expr *> res;
			if (!substitute(ctx, nullptr, 0, sd.roots, res, nullptr, nullptr, &repl)) raise_last();
			for (uint32_t j = 0; j < sd.nc; j++) carry[j] = Ref(res[j]);
			for (uint32_t k = 0; k < nys; k++) {
				sk_expr *y = res[sd.nc + k];
				Items d{ Item(1) };
				for (int a = 0; a < y->t.ndim; a++) d.push_back(Item(y->t.dims[a]));
				rows[k][(size_t)i] = b.reshape(Ref(y), d);
			}
		}
		outs.clear();
		for (uint32_t j = 0; j < sd.nc; j++) { outs.push_back(carry[j].p); carry[j].p = nullptr; }
		for (uint32_t k = 0; k < nys; k++) {
			Ref s = sd.length == 1 ? rows[k][0] : b.concat(rows[k], 0);
			outs.push_back(s.p); s.p = nullptr;
		}
		return true;
	} catch (const Fail &f) {
		for (sk_expr *e : outs) if (e) release(e);
		outs.clear();
		fail(f.st, "scan(): %s", f.msg.c_str());
		return false;
	}
}

/* the reverse scan: carries the gradients of the carries (and sums of those of the loop-invariant values), reads per iteration the residuals,
 * the rows and the gradients of the stacked values, and stacks the gradients of the rows */
bool scan_vjp(sk_context *ctx, sk_expr *x, const std::vector<sk_expr *> &gk, const std::vector<bool> &need, std::vector<sk_expr *> &share)
{
	const ScanDef &sd = *x->ext->scan;
	share.assign(x->n, nullptr);
	if (sd.dparam.empty()) return true;   /* (no gradient: a body of no floating point values) */
	std::vector<sk_expr *> held;   /* references to release at the end */
	auto own = [&](sk_expr *e) { held.push_back(e); return e; };
	bool ok = false;
	try {
		Builder b(ctx);
		auto zeros = [&](const Type &t) {
			Items d;
			for (int a = 0; a < t.ndim; a++) d.push_back(Item(t.dims[a]));
			Ref z = b.full(d, 0.0, t.dtype);
			sk_expr *e = z.p; z.p = nullptr;
			return own(e);
		};
		std::vector<sk_expr *> roots, cparams, xparams, fparams, init, xs, fops;
		std::vector<int> ckind;   /* per backward carry: j (a carry), or -1 - k (the sum for loop-invariant value k) */
		/* carries: the gradients of the carries */
		for (uint32_t j = 0; j < sd.nc; j++) {
			if (!sd.seed_c[j]) continue;
			cparams.push_back(sd.seed_c[j]);
			init.push_back(gk[j] ? gk[j] : zeros(x->ext->outputs[j]));
			roots.push_back(sd.dparam[j] ? sd.dparam[j] : zeros(sd.params[j]->t));
			ckind.push_back((int)j);
		}
		for (uint32_t k = 0; k < sd.nf; k++) {
			uint32_t q = sd.nc + sd.nx + k;
			if (!need[q] || !sd.dparam[q]) continue;
			sk_expr *acc = own(new_input(ctx, sd.params[q]->t, "acc"));
			if (!acc) raise_last();
			cparams.push_back(acc);
			init.push_back(zeros(sd.params[q]->t));
			Ref s = b.add(Ref::borrow(acc), Ref::borrow(sd.dparam[q]));
			roots.push_back(own(s.p)); s.p = nullptr;
			ckind.push_back(-1 - (int)k);
		}
		uint32_t nbc = (uint32_t)cparams.size();
		/* rows: the residuals, the forward rows, the gradients of the stacked values */
		for (uint32_t r = 0; r < sd.nr; r++) {
			xparams.push_back(sd.res_in[r]);
			xs.push_back(own(result_of(ctx, x, sd.nc + sd.ny + r)));
		}
		for (uint32_t m = 0; m < sd.nx; m++) { xparams.push_back(sd.params[sd.nc + m]); xs.push_back(x->in[sd.nc + m]); }
		for (uint32_t k = 0; k < sd.ny; k++) {
			if (!sd.seed_y[k]) continue;
			xparams.push_back(sd.seed_y[k]);
			xs.push_back(gk[sd.nc + k] ? gk[sd.nc + k] : zeros(x->ext->outputs[sd.nc + k]));
		}
		for (uint32_t k = 0; k < sd.nf; k++) { fparams.push_back(sd.params[sd.nc + sd.nx + k]); fops.push_back(x->in[sd.nc + sd.nx + k]); }
		/* stacked: the gradients of the rows that are wanted */
		std::vector<uint32_t> xkind;
		for (uint32_t m = 0; m < sd.nx; m++) {
			uint32_t q = sd.nc + m;
			if (!need[q] || !sd.dparam[q]) continue;
			roots.push_back(sd.dparam[q]);
			xkind.push_back(m);
		}
		if (roots.empty()) ok = true;
		else {
		/* the residuals' nodes read through their Inputs */
		std::map<const sk_expr *, sk_expr *> repl;
		for (uint32_t r = 0; r < sd.nr; r++) if (sd.res_in[r] != sd.res_node[r]) repl[sd.res_node[r]] = sd.res_in[r];
		std::vector<sk_expr *> nr;
		if (!substitute(ctx, nullptr, 0, roots, nr, nullptr, nullptr, &repl)) raise_last();
		for (sk_expr *e : nr) own(e);
		sk_expr *bw = make_scan(ctx, nr, nbc, cparams, xparams, fparams, init, xs, fops, sd.length, !sd.reverse, false);
		if (!bw) raise_last();
		own(bw);
		for (uint32_t c = 0; c < nbc; c++) {
			sk_expr *g = result_of(ctx, bw, c);
			int k = ckind[c];
			uint32_t q = k >= 0 ? (uint32_t)k : sd.nc + sd.nx + (uint32_t)(-1 - k);
			if (need[q]) share[q] = g; else release(g);
		}
		for (size_t i = 0; i < xkind.size(); i++) share[sd.nc + xkind[i]] = result_of(ctx, bw, nbc + (uint32_t)i);
		ok = true;
		}
	} catch (const Fail &f) {
		for (sk_expr *&e : share) if (e) { release(e); e = nullptr; }
		fail(f.st, "grad() of scan(): %s", f.msg.c_str());
		ok = false;
	}
	for (sk_expr *e : held) release(e);
	return ok;
}

}   // namespace sk

using namespace sk;

extern "C" SK_API sk_status sk_scan(sk_context *ctx, sk_expr *const *body_outputs, size_t nbody_outputs, sk_expr *const *carry_params, size_t ncarry,
	sk_expr *const *x_params, size_t nxs, sk_expr *const *init, sk_expr *const *xs, int64_t length, uint32_t flags, sk_expr **out)
{
	bool reverse = (flags & SK_SCAN_REVERSE) != 0;
	if (!ctx || !out || (nbody_outputs && !body_outputs) || (ncarry && (!carry_params || !init)) || (nxs && (!x_params || !xs))) return fail(SK_E_INVALID_ARGUMENT, "sk_scan(): NULL argument");
	if (ncarry > nbody_outputs) return fail(SK_E_INVALID_ARGUMENT, "scan(): %zu carries, the body gives %zu values", ncarry, nbody_outputs);
	if (length < 1) return fail(SK_E_VALUE, "scan(): the length must be at least 1, not %" PRId64, length);
	if (nbody_outputs == 0) return fail(SK_E_VALUE, "scan(): the body gives no values");
	std::unordered_set<const sk_expr *> ps;
	for (size_t j = 0; j < ncarry + nxs; j++) {
		const sk_expr *p = j < ncarry ? carry_params[j] : x_params[j - ncarry];
		if (!p || p->op != SKOP_INPUT) return fail(SK_E_VALUE, "scan(): the body's parameters must be Inputs (parameter %zu is not)", j);
		if (!ps.insert(p).second) return fail(SK_E_VALUE, "scan(): parameter %zu is given twice", j);
		if (p->t.dtype < 0 || p->t.ndim < 0) return fail(SK_E_VALUE, "scan(): parameter %zu has no known type", j);
		for (int a = 0; a < p->t.ndim; a++) if (p->t.dims[a] < 0) return fail(SK_E_VALUE, "scan(): parameter %zu has a dimension of unknown size", j);
	}
	for (size_t j = 0; j < ncarry; j++) {
		if (!body_outputs[j] || !init[j]) return fail(SK_E_INVALID_ARGUMENT, "sk_scan(): NULL argument");
		if (!same_type(init[j]->t, carry_params[j]->t)) return fail(SK_E_TYPE, "scan(): the initial value of carry %zu has another type than its parameter", j);
		if (!same_type(body_outputs[j]->t, carry_params[j]->t)) return fail(SK_E_TYPE, "scan(): the body's next value of carry %zu has another type than the carry", j);
	}
	for (size_t m = 0; m < nxs; m++) {
		if (!xs[m]) return fail(SK_E_INVALID_ARGUMENT, "sk_scan(): NULL argument");
		if (!same_type(xs[m]->t, stacked(x_params[m]->t, length))) return fail(SK_E_TYPE, "scan(): stacked tensor %zu must be [%" PRId64 ", ...the shape of its row parameter]", m, length);
	}
	for (size_t k = ncarry; k < nbody_outputs; k++) {
		const sk_expr *y = body_outputs[k];
		if (!y) return fail(SK_E_INVALID_ARGUMENT, "sk_scan(): NULL argument");
		if (y->t.dtype < 0 || y->t.ndim < 0 || y->t.ndim >= MAX_NDIM) return fail(SK_E_VALUE, "scan(): stacked value %zu needs a known type and fewer than %d dimensions", k - ncarry, MAX_NDIM);
		for (int a = 0; a < y->t.ndim; a++) if (y->t.dims[a] < 0) return fail(SK_E_VALUE, "scan(): stacked value %zu has a dimension of unknown size", k - ncarry);
	}
	clear_error();
	std::vector<sk_expr *> roots(body_outputs, body_outputs + nbody_outputs), cp(carry_params, carry_params + ncarry), xp(x_params, x_params + nxs);
	std::vector<sk_expr *> in(init, init + ncarry), xv(xs, xs + nxs);
	sk_expr *x = make_scan(ctx, roots, (uint32_t)ncarry, cp, xp, {}, in, xv, {}, length, reverse, true, (flags & SK_SCAN_CHECKPOINT) != 0);
	if (!x) return last_status() != SK_OK ? last_status() : fail(SK_E_INTERNAL, "scan(): failed");
	for (size_t k = 0; k < nbody_outputs; k++) out[k] = result_of(ctx, x, (uint32_t)k);
	release(x);
	return SK_OK;
}

/* the body of a scan node as sk_scan() was given it (serial.cpp): the parameters (carries, rows, the hoisted values), the roots (next carries,
 * stacked values, then the residuals grad() keeps) */
bool sk::scan_view(const sk_expr *x, ScanView &v)
{
	if (x->op != SKOP_SCAN || !x->ext || !x->ext->scan) return false;
	const ScanDef &sd = *x->ext->scan;
	v.params = sd.params;
	v.roots = sd.roots;
	v.nc = sd.nc; v.nx = sd.nx; v.nf = sd.nf; v.ny = sd.ny; v.nr = sd.nr;
	v.length = sd.length;
	v.reverse = sd.reverse;
	v.checkpoint = sd.nr > 0;
	for (sk_expr *e : sd.res_node) {
		bool carry = false;
		for (uint32_t j = 0; j < sd.nc; j++) carry = carry || sd.params[j] == e;
		if (!carry) v.checkpoint = false;
	}
	return true;
}
