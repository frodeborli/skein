// SPDX-License-Identifier: MIT OR Apache-2.0
/* Shape specialisation: the dimensions of every step of a program, and the operands of reshape, broadcast_to, full, arange and slice that are shape
 * values, from the shapes of the inputs (and the small integer values that shapes are computed from: dimensions, shape_of, scalar arithmetic).
 * The placement estimates memory with it; a backend that wants static programs (SK_BACKEND_STATIC_SHAPES) gets the program specialised to
 * the shapes of each run. */
#include "core.h"
#include "graph.h"
#include <functional>
#include <cstring>
#include <algorithm>

namespace sk {

/* ---- the sizes of every step, from the sizes of the inputs ----
 * Inference at build time leaves the dimensions that depend on the inputs unknown; the planner would assume the extent for all of them
 * (a batch dimension of 1 becomes as large as the sequence). Here the shapes are propagated through the program from concrete input
 * shapes (the maximum or the typical sizes), with the small integer values that shapes are computed from (dimensions, shape_of, scalar
 * arithmetic) evaluated where they are known. What stays unknown falls back to the planner's extent. */

struct Shp {
	Type t;
	bool has_val = false;
	int nval = 0;
	int64_t val[SK_MAX_NDIM];        /* a 0-d or small 1-d integer value */
};

bool int_dtype(int dt) { return dt >= SK_INT2 && dt <= SK_UINT64; }

/* the types of the results of step i (a named operation, or an external node with a decomposition) for operands of the types `in`: the operation
 * built again over placeholders of those types (an external node: its decomposition). false when the program has no expressions; err: why the
 * named operation refuses those types */
static bool result_types(const sk_program *p, uint32_t i, const std::vector<Type> &in, std::vector<Type> &outs, Err *err = nullptr, const std::vector<std::pair<bool, int64_t>> *vals = nullptr)
{
	const Prog *g = reinterpret_cast<const Prog *>(p);
	if (g->magic != 0x50524f47) return false;
	if (g->step_expr.size() != p->nsteps) g = g->base.get();
	if (!g || g->magic != 0x50524f47 || g->step_expr.size() != p->nsteps) return false;
	const sk_expr *x = g->step_expr[i];
	if (!x || !x->ext || (!SKOP_IS_NAMED(x->op) && !x->ext->decompose)) return false;
	sk_context *ctx = x->ctx;
	std::vector<sk_expr *> ph;
	bool ok = true;
	for (size_t j = 0; j < in.size() && ok; j++) {
		sk_dim d[SK_MAX_NDIM];
		sk_expr *e = nullptr;
		for (int a = 0; a < in[j].ndim && a < SK_MAX_NDIM; a++) { d[a].value = in[j].dims[a]; d[a].symbol = nullptr; d[a].name = nullptr; }
		if (vals && j < vals->size() && (*vals)[j].first && in[j].ndim == 0 && in[j].dtype >= 0 && int_dtype(in[j].dtype)) {   /* (compiler round 4) a shape value
			 * known at these sizes: a constant, so that a size read from it is known in the rebuilt operations (a kernel's reshape to the run's tokens) */
			ph.push_back(constant_new(ctx, 2, (*vals)[j].second, (double)(*vals)[j].second, in[j].dtype));
			continue;
		}
		if (sk_input(ctx, "#", (sk_dtype)in[j].dtype, in[j].ndim, d, &e) != SK_OK) ok = false; else ph.push_back(e);
	}
	struct ConstantSizes { bool was = tl_constant_sizes; ConstantSizes(bool on) { tl_constant_sizes = was || on; } ~ConstantSizes() { tl_constant_sizes = was; } } cs(vals != nullptr);
	if (ok && SKOP_IS_NAMED(x->op)) {
		sk_expr *n = named_node(ctx, x->op, ph.data(), (uint32_t)ph.size(), x->ext->attrs.v.data(), x->ext->attrs.v.size(), x);
		if (n) { outs = n->ext->outputs; release(n); }
		else {
			ok = false;
			const sk_error *le = last_error();
			if (err && err->st == SK_OK && le && le->status != SK_OK) { err->st = le->status; snprintf(err->msg, sizeof err->msg, "%s", le->message ? le->message : "a named operation refuses the shapes of this run"); }
		}
	} else if (ok) {
		std::vector<sk_expr *> o(x->ext->outputs.size(), nullptr);
		if (x->ext->decompose(x->ext->user_data, ctx, (const sk_expr *const *)ph.data(), ph.size(), x->ext->attrs.v.data(), x->ext->attrs.v.size(), o.data(), o.size()) == SK_OK) {
			outs.clear();
			for (sk_expr *e : o) { outs.push_back(e ? e->t : Type()); if (e) release(e); }
		} else { for (sk_expr *e : o) if (e) release(e); ok = false; }
	}
	for (sk_expr *e : ph) release(e);
	if (!ok) clear_error();
	return ok;
}

void propagate(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_scalar *scalars, const std::function<int64_t(const sk_step &, int)> &input_dim, std::vector<int64_t> &out,
	std::vector<std::vector<int64_t>> *out_iv, std::vector<bool> *scalars_read, Err *err, std::vector<std::vector<int64_t>> *out_vals,
	const std::function<bool(const sk_step &, std::vector<int64_t> &)> *input_val)
{
	if (out_vals) out_vals->assign(p->nsteps, {});
	if (out_iv) out_iv->assign(p->nsteps, {});
	if (scalars_read) scalars_read->assign(p->nscalars, false);
	std::vector<Shp> v(p->nsteps);
	std::vector<std::vector<Type>> res(p->nsteps);   /* the results of named operations and decomposable external nodes */
	out.assign((size_t)p->nsteps * SK_MAX_NDIM, -1);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &s = p->steps[i];
		Shp &r = v[i];
		r.t.dtype = s.dtype;
		r.t.ndim = s.ndim;
		for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) r.t.dims[a] = s.dims[a];
		if (s.kind == SK_STEP_INPUT) {
			for (int a = 0; a < s.ndim; a++) if (r.t.dims[a] < 0) r.t.dims[a] = input_dim(s, a);
			std::vector<int64_t> iv;   /* (archs round 10) a shape value the caller knows (a placed stage's input computed by an earlier stage) */
			if (input_val && *input_val && (*input_val)(s, iv) && !iv.empty() && iv.size() <= SK_MAX_NDIM) { r.has_val = true; r.nval = (int)iv.size(); memcpy(r.val, iv.data(), iv.size() * sizeof(int64_t)); }
		} else if (s.kind == SK_STEP_PARAM) {
			const DLManagedTensorVersioned *t = params ? params[s.index] : nullptr;
			int64_t n = 1;
			for (int a = 0; a < s.ndim; a++) n *= s.dims[a];
			if (t && int_dtype(s.dtype) && s.ndim <= 1 && n >= 1 && n <= SK_MAX_NDIM && device_is_host(t->dl_tensor.device)) {   /* a shape constant */
				int64_t st = s.ndim == 1 && t->dl_tensor.strides ? t->dl_tensor.strides[0] : 1;
				sk_convert((sk_dtype)s.dtype, (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, st, SK_INT64, r.val, 1, n);
				r.has_val = true; r.nval = (int)n;
			}
		} else if (s.op == SKOP_CONSTANT) {
			if (scalars && s.niv > 1 && s.iv[1] == 1) { r.has_val = true; r.nval = 1; r.val[0] = scalars[s.index].i; if (scalars_read && (size_t)s.index < scalars_read->size()) (*scalars_read)[s.index] = true; }
		} else if (s.op == SKOP_RESULT) {
			const std::vector<Type> &o = res[s.operands[0]];
			size_t k = s.niv ? (size_t)s.iv[0] : 0;
			if (k < o.size() && o[k].ndim == s.ndim) for (int a = 0; a < s.ndim; a++) if (r.t.dims[a] < 0 && o[k].dims[a] >= 0) r.t.dims[a] = o[k].dims[a];
		} else if (s.decomposable) {   /* inferred again from the operands' sizes */
			std::vector<Type> in(s.noperands);
			std::vector<std::pair<bool, int64_t>> kv(s.noperands, { false, 0 });
			for (uint32_t j = 0; j < s.noperands; j++) { in[j] = v[s.operands[j]].t; const Shp &o = v[s.operands[j]]; if (o.has_val && o.nval == 1) kv[j] = { true, o.val[0] }; }
			if (result_types(p, i, in, res[i], err, &kv) && SKOP_IS_NAMED(s.op) && res[i].size() == 1 && res[i][0].ndim == s.ndim)
				for (int a = 0; a < s.ndim; a++) if (r.t.dims[a] < 0 && res[i][0].dims[a] >= 0) r.t.dims[a] = res[i][0].dims[a];
		} else if (s.op == SKOP_EXTERNAL) {
			/* the declared outputs */
		} else {
			std::vector<Type> in(s.noperands);
			for (uint32_t j = 0; j < s.noperands; j++) {
				in[j] = v[s.operands[j]].t;
				if (p->steps[s.operands[j]].op == SKOP_CONSTANT && p->steps[s.operands[j]].dtype < 0) { in[j].weak = p->steps[s.operands[j]].niv > 1 ? (int)p->steps[s.operands[j]].iv[1] + 1 : 2; in[j].dtype = -1; }
			}
			auto value_of = [&](int64_t opi, int64_t &x) -> bool {   /* the 0-d integer value of operand opi */
				if (opi < 0 || opi >= (int64_t)s.noperands) return false;
				const Shp &o = v[s.operands[opi]];
				if (!o.has_val || o.nval != 1) return false;
				x = o.val[0];
				return true;
			};
			std::vector<int64_t> iv(s.iv, s.iv + s.niv);
			switch (s.op) {
			case SKOP_RESHAPE: case SKOP_BROADCAST_TO: case SKOP_FULL: {
				uint32_t nd = s.op == SKOP_FULL ? (uint32_t)s.ndim : s.niv;
				for (uint32_t k = 0; k < nd && k < iv.size(); k++) { int64_t x; if (iv[k] <= -SK_DYN && value_of(-iv[k] - SK_DYN, x) && x >= 0) iv[k] = x; }
				break;
			}
			case SKOP_SLICE:
				for (size_t k = 0; k + 3 < iv.size(); k += 4) {
					int64_t f = iv[k + 3], x;
					int ds = (int)((f >> 8) & 0xff), de = (int)((f >> 16) & 0xff);
					if (ds && value_of(ds, x)) { iv[k] = x; f &= ~((int64_t)0xff << 8); }
					if (de && value_of(de, x)) { iv[k + 1] = x; f &= ~((int64_t)0xff << 16); }
					iv[k + 3] = f;
				}
				break;
			case SKOP_ARANGE:
				if (iv.size() >= 6 && iv[5] && !iv[3]) {   /* integer bounds read when computing: known now? */
					int64_t b[3] = { iv[0], iv[1], iv[2] }, x;
					int next = 0;
					bool ok = true;
					for (int k = 0; k < 3; k++) if (iv[5] & (1 << k)) { if (value_of(next++, x)) b[k] = x; else ok = false; }
					if (ok && b[2] != 0) {
						int64_t len = b[2] > 0 ? (b[1] - b[0] + b[2] - 1) / b[2] : (b[0] - b[1] - b[2] - 1) / -b[2];
						iv[4] = len > 0 ? len : 0;
						iv[0] = b[0]; iv[1] = b[1]; iv[2] = b[2];   /* (the bounds as known: iv[5] still says they were operands) */
					}
				}
				break;
			default: break;
			}
			if (out_iv && (iv.size() != s.niv || !std::equal(iv.begin(), iv.end(), s.iv))) (*out_iv)[i] = iv;   /* operands that were shape values: their values */
			Type t;
			Err e;
			if (infer(s.op, iv.data(), (uint32_t)iv.size(), s.dtype, in.data(), (uint32_t)in.size(), &t, &e) && t.ndim == s.ndim) {
				for (int a = 0; a < s.ndim; a++) if (r.t.dims[a] < 0 && t.dims[a] >= 0) r.t.dims[a] = t.dims[a];
			} else if (err && err->st == SK_OK && e.st != SK_OK && s.op != SKOP_FULL && s.op != SKOP_ARANGE) *err = e;   /* (the shapes of this run do not fit: round 57, a reshape of [2] into [4, 1]
			                                                                    * reached ggml, which aborted) */
			if (s.op == SKOP_ARANGE && s.ndim == 1 && r.t.dims[0] < 0 && iv.size() > 4 && iv[4] >= 0) r.t.dims[0] = iv[4];
			/* the values shapes are computed from */
			if (int_dtype(s.dtype) || s.op == SKOP_SHAPE_OF || s.op == SKOP_DIM) {
				auto vals = [&](uint32_t j) -> const Shp & { return v[s.operands[j]]; };
				switch (s.op) {
				case SKOP_DIM: {
					const Shp &o = vals(0);
					int64_t ax = s.niv ? s.iv[0] : 0;
					if (ax >= 0 && ax < o.t.ndim && o.t.dims[ax] >= 0) { r.has_val = true; r.nval = 1; r.val[0] = o.t.dims[ax]; }
					break;
				}
				case SKOP_SHAPE_OF: {
					const Shp &o = vals(0);
					bool ok = o.t.ndim >= 0 && o.t.ndim <= SK_MAX_NDIM;
					for (int a = 0; ok && a < o.t.ndim; a++) if (o.t.dims[a] < 0) ok = false;
					if (ok) { r.has_val = true; r.nval = o.t.ndim; for (int a = 0; a < o.t.ndim; a++) r.val[a] = o.t.dims[a]; }
					break;
				}
				case SKOP_CAST: case SKOP_RESHAPE: case SKOP_CONTIGUOUS:
					if (vals(0).has_val) { r.has_val = true; r.nval = vals(0).nval; memcpy(r.val, vals(0).val, sizeof r.val); }
					break;
				case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_FLOOR_DIVIDE: case SKOP_MAXIMUM: {
					const Shp &a = vals(0), &b = vals(1);
					if (!a.has_val || !b.has_val || (a.nval != b.nval && a.nval != 1 && b.nval != 1)) break;
					int n = std::max(a.nval, b.nval);
					bool ok = true;
					for (int k = 0; k < n; k++) {
						int64_t x = a.val[a.nval == 1 ? 0 : k], y = b.val[b.nval == 1 ? 0 : k];
						switch (s.op) {
						case SKOP_ADD: r.val[k] = (int64_t)((uint64_t)x + (uint64_t)y); break;
						case SKOP_SUB: r.val[k] = (int64_t)((uint64_t)x - (uint64_t)y); break;
						case SKOP_MUL: r.val[k] = (int64_t)((uint64_t)x * (uint64_t)y); break;
						case SKOP_MAXIMUM: r.val[k] = std::max(x, y); break;
						default: if (y == 0 || (x == INT64_MIN && y == -1)) ok = false; else { int64_t q = x / y; if ((x % y != 0) && ((x < 0) != (y < 0))) q--; r.val[k] = q; }
						}
					}
					if (ok) { r.has_val = true; r.nval = n; }
					break;
				}
				case SKOP_TAKE: {
					const Shp &a = vals(0), &b = vals(1);
					if (!a.has_val || !b.has_val || (s.niv && s.iv[0] != 0)) break;
					bool ok = true;
					for (int k = 0; k < b.nval; k++) { int64_t q = b.val[k] < 0 ? b.val[k] + a.nval : b.val[k]; if (q < 0 || q >= a.nval) ok = false; else r.val[k] = a.val[q]; }
					if (ok) { r.has_val = true; r.nval = b.nval; }
					break;
				}
				case SKOP_CONCAT: {
					int n = 0;
					bool ok = true;
					for (uint32_t j = 0; j < s.noperands && ok; j++) { const Shp &a = vals(j); if (!a.has_val || n + a.nval > SK_MAX_NDIM) ok = false; else { memcpy(r.val + n, a.val, sizeof(int64_t) * a.nval); n += a.nval; } }
					if (ok) { r.has_val = true; r.nval = n; }
					break;
				}
				default: break;
				}
			}
		}
		for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) out[(size_t)i * SK_MAX_NDIM + a] = r.t.dims[a];
		if (out_vals && r.has_val) (*out_vals)[i].assign(r.val, r.val + r.nval);
	}
}


} // namespace sk
