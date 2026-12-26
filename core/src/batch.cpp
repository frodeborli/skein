// SPDX-License-Identifier: MIT OR Apache-2.0
/* Dynamic batching, part 1: the batch axis of a graph and whether its rows are independent.
 *
 * A graph declares a batch axis by naming a dimension of its inputs "batch" (Input('x', dtype, ['batch', 16])). The axis is then followed through
 * the graph: every operation must keep the rows of the batch apart (an elementwise operation, a product whose rows are the batch, a reduction over
 * other axes, a named operation per sequence ...). A graph whose rows are independent can run several calls as one: concurrent compute() calls on
 * it are coalesced (run.cpp). Otherwise stats() says why not ("batching": {"enabled": false, "reason": ...}).
 *
 * Slot pools: a value the rows share but each row writes its own rows of (set_rows(pool, slots, rows), attention_kv with slots: a pool of per-sequence
 * state, [S, ...]) is of the class BATCH_POOL. Its rows are independent as long as the rows of a batch write distinct slots (the caller's part: a
 * sequence holds its slot). A pool value may only be written further (set_rows, attention_kv) or be a result: coalesced calls then bind the same pool
 * and the composed graph writes it once.
 *
 * Padding (run.cpp): a pass of one-row calls is padded with copies of its first call, which write the slot the first writes. That is the same values
 * for set_rows and attention_kv (pure functions of the old pool and the row's own inputs), and operations that accumulate into a slot (scatter_add,
 * scatter_max) are not known to keep rows apart: never batched, never padded. An operation added to this list that writes a pool otherwise must
 * clear BatchInfo::pad_ok. */
#include "graph.h"
#include <cinttypes>
#include <cstdio>
#include <unordered_map>

using namespace sk;

namespace sk {

namespace {

/* attention_kv over slot pools: the positions and the slots are operands 5 and 6 (and the sinks, with the attribute, the last) */
bool attention_kv_slots(const sk_expr *x)
{
	const sk_attr *a = x->ext ? x->ext->attrs.find("sinks") : nullptr;
	return x->n - (a && a->u.i ? 1 : 0) == 7;
}

struct Walk {
	std::unordered_map<const sk_expr *, int> axis;   /* the batch axis of each value, -1: none (the same for every row) */
	std::string reason;

	bool refuse(const sk_expr *x, const char *why)
	{
		char buf[300];
		const char *nm = x->ext && !x->ext->name.empty() ? x->ext->name.c_str() : x->op == SKOP_EXTERNAL ? "an external node" : nullptr;
		snprintf(buf, sizeof buf, "%s%s%s", nm ? nm : "", nm ? ": " : "", why);
		reason = buf;
		return false;
	}

	/* operand j of a broadcast_to is the batch size at the axis the broadcast value already carries the batch on (that axis is not broadcast) */
	bool bcast_size(const sk_expr *x, uint32_t j)
	{
		if (x->op != SKOP_BROADCAST_TO || j == 0 || x->n < 1) return false;
		int a = axis.at(x->in[0]), r = x->in[0]->t.ndim, R = (int)x->iv.size();
		if (a < 0 || r < 0 || r > R) return false;
		return x->iv[a + (R - r)] == -(int64_t)SK_DYN - (int64_t)j;
	}

	/* x's batch axis from its operands' (all known) */
	bool node(const sk_expr *x)
	{
		const int R = x->t.ndim;
		int oa[64];
		bool any = false, pool = false, bsize = false;

		for (uint32_t j = 0; j < x->n; j++) {
			int a = axis.at(x->in[j]);
			oa[j < 64 ? j : 63] = a;
			if (a >= 0) any = true;
			if (a == BATCH_POOL) pool = true;
			if (a == BATCH_SIZE && !(x->op == SKOP_RESHAPE && j == (uint32_t)(-x->iv[0] - SK_DYN)) && !bcast_size(x, j)) bsize = true;
		}
		if (x->op == SKOP_DIM && any) { axis[x] = x->iv[0] == oa[0] ? BATCH_SIZE : -1; return true; }   /* the batch size (a reshape's leading dimension), or another dimension (the same for every row) */
		if (bsize) return refuse(x, "reads the size of a batched value (the batch size) other than as the leading dimension of a reshape");
		if (x->op == SKOP_RESHAPE && !x->iv.empty() && x->iv[0] <= -SK_DYN && oa[-x->iv[0] - SK_DYN] == BATCH_SIZE && oa[0] != 0) return refuse(x, "a reshape of a value that is not batched to the batch size");
		if (x->op == SKOP_SET_ROWS) {   /* rows of a pool (shared, or already written per row) at batched slots: the pool written per row */
			if (oa[0] >= 0) return refuse(x, "set_rows into a batched value");
			if (oa[1] == -1 && oa[2] == -1) { axis[x] = oa[0]; return true; }
			if (oa[1] != 0 || oa[2] != 0) return refuse(x, "set_rows: the slots and the rows must both carry the batch, as their leading axis");
			axis[x] = BATCH_POOL;
			return true;
		}
		if (x->op == SKOP_ATTENTION_KV && attention_kv_slots(x)) {   /* per sequence, its cache a slot of the pools */
			for (int j : { 0, 1, 2, 5, 6 }) if (oa[j] != 0) return refuse(x, "attention_kv with slots: q, k, v, the positions and the slots carry the batch as their leading axis");
			for (int j : { 3, 4 }) if (oa[j] >= 0) return refuse(x, "attention_kv with slots: the caches are pools (shared by the rows)");
			if (x->n == 8 && oa[7] >= 0) return refuse(x, "attention_kv with slots: the sinks are shared by the rows");
			axis[x] = 0;
			return true;
		}
		if (x->op == SKOP_RESULT && x->in[0]->op == SKOP_ATTENTION_KV && attention_kv_slots(x->in[0])) { axis[x] = x->iv.empty() || x->iv[0] == 0 ? 0 : BATCH_POOL; return true; }
		if (pool) return refuse(x, "reads a slot pool that the rows write (only set_rows and attention_kv write it further)");
		if (x->op == SKOP_INPUT) {
			int a = -1;
			for (int d = 0; x->dim_names && d < x->t.ndim; d++) if (x->dim_names[d] && !strcmp(x->dim_names[d], "batch")) {
				if (a >= 0) return refuse(x, "two dimensions of one input are named batch");
				a = d;
			}
			if (a >= 0 && x->t.dims[a] >= 0) return refuse(x, "the batch dimension of an input has a fixed size (it must be symbolic)");
			axis[x] = a;
			return true;
		}
		if (!any) { axis[x] = -1; return true; }   /* nothing of the batch reaches it: one value for every row */
		if (x->n > 64) return refuse(x, "more than 64 operands");
		if (R < 0 && !(SKOP_IS_NAMED(x->op) && named_noutputs(x->op) > 1)) return refuse(x, "a value of unknown rank depends on the batch");   /* (a node of several results has none) */
		auto agree = [&](int out_rank) -> int {   /* the operands' axes, aligned from the right (broadcasting): one axis, or -2 */
			int a = -1;
			for (uint32_t j = 0; j < x->n; j++) {
				if (oa[j] < 0) continue;
				int r = x->in[j]->t.ndim, b = oa[j] + (out_rank - r);
				if (a >= 0 && a != b) return -2;
				a = b;
			}
			return a;
		};
		switch (x->op) {
		case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_RECIPROCAL: case SKOP_COS: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID:
		case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_LESS: case SKOP_EQUAL: case SKOP_FLOOR_DIVIDE: case SKOP_REMAINDER: case SKOP_FMOD:
		case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: case SKOP_BITWISE_LEFT_SHIFT: case SKOP_BITWISE_RIGHT_SHIFT:
		case SKOP_WHERE: case SKOP_CAST: case SKOP_BITCAST: case SKOP_REAL: case SKOP_IMAG: case SKOP_COMPLEX: case SKOP_CONTIGUOUS: case SKOP_SILU: case SKOP_CLAMP: case SKOP_GELU: case SKOP_SOFTPLUS: case SKOP_BROADCAST_TO: {
			int a = agree(R);
			if (a == -2) return refuse(x, "its operands carry the batch on different axes");
			axis[x] = a;
			return true;
		}
		case SKOP_PERMUTE_DIMS:
			for (int k = 0; k < (int)x->iv.size(); k++) if (x->iv[k] == oa[0]) { axis[x] = k; return true; }
			return refuse(x, "permute loses the batch axis");
		case SKOP_RESHAPE: {
			/* rows stay apart when the batch is the leading axis before and after, its size the batch dimension itself (dim(x, axis) of a batched value) */
			if (oa[0] != 0 || x->iv.empty() || x->iv[0] > -SK_DYN) return refuse(x, "a reshape that does not keep the batch as its leading dimension (dim(x, 0) of the batched value)");
			for (uint32_t j = 1; j < x->n; j++) if (oa[j] >= 0) return refuse(x, "a reshape to a batched size");
			const sk_expr *d = x->in[-x->iv[0] - SK_DYN];
			if (d->op != SKOP_DIM || d->n != 1 || axis.at(d->in[0]) != d->iv[0]) return refuse(x, "a reshape whose leading dimension is not the batch dimension");
			axis[x] = 0;
			return true;
		}
		case SKOP_SLICE: case SKOP_FLIP: case SKOP_PAD: {
			int a = oa[0];
			if (x->n > 1 && agree(R) != a) return refuse(x, "its bounds depend on the batch");
			if (x->op == SKOP_SLICE) {
				size_t k = (size_t)a * 4;
				if (k + 3 < x->iv.size() && !(x->iv[k] == 0 && (x->iv[k + 3] & 2) && x->iv[k + 2] == 1) && !((x->iv[k + 3] & 3) == 3 && x->iv[k + 2] == 1))
					return refuse(x, "a slice along the batch axis");
			} else if (x->op == SKOP_FLIP) {
				for (int64_t v : x->iv) if (v == a) return refuse(x, "flip along the batch axis");
			} else if ((size_t)a * 2 + 1 < x->iv.size() && (x->iv[2 * a] || x->iv[2 * a + 1])) return refuse(x, "padding along the batch axis");
			axis[x] = a;
			return true;
		}
		case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: {
			int r = x->in[0]->t.ndim, a = oa[0], out = 0;
			bool mask[SK_MAX_NDIM] = { false };
			if (x->iv.size() < 2 || x->iv[1]) return refuse(x, "a reduction over the batch axis");
			for (size_t i = 2; i < x->iv.size(); i++) mask[x->iv[i] < 0 ? x->iv[i] + r : x->iv[i]] = true;
			if (mask[a]) return refuse(x, "a reduction over the batch axis");
			for (int i = 0; i < a; i++) if (!mask[i] || x->iv[0]) out++;
			axis[x] = out;
			return true;
		}
		case SKOP_MATMUL: {
			const sk_expr *p = x->in[0], *q = x->in[1];
			int rp = p->t.ndim, rq = q->t.ndim, a = -1;
			if (rp < 2 || rq < 2) return refuse(x, "matmul of a vector with a batched value");
			if (oa[0] >= 0) {
				if (oa[0] == rp - 1) return refuse(x, "matmul contracts the batch axis");
				a = oa[0] + (R - rp);
			}
			if (oa[1] >= 0) {
				int b = oa[1] == rq - 2 ? -2 : oa[1] + (R - rq);
				if (b == -2) return refuse(x, "matmul contracts the batch axis");
				if (a >= 0 && a != b) return refuse(x, "matmul of two values batched on different axes");
				a = b;
			}
			axis[x] = a;
			return true;
		}
		case SKOP_TAKE: {
			int r0 = x->in[0]->t.ndim, ri = x->in[1]->t.ndim;
			int64_t t = x->iv.empty() ? 0 : x->iv[0];
			if (t < 0) t += r0;
			if (oa[0] >= 0 && oa[1] >= 0) return refuse(x, "take of a batched value at batched positions");
			if (oa[1] >= 0) { axis[x] = (int)t + oa[1]; return true; }   /* rows of a table (an embedding) per batched index */
			if (oa[0] == t) return refuse(x, "take along the batch axis");
			axis[x] = oa[0] < t ? oa[0] : oa[0] - 1 + ri;
			return true;
		}
		case SKOP_CONCAT: {
			int a = agree(R);
			if (a == -2) return refuse(x, "its operands carry the batch on different axes");
			if (!x->iv.empty() && (x->iv[0] < 0 ? x->iv[0] + R : x->iv[0]) == a) return refuse(x, "concat along the batch axis");
			for (uint32_t j = 0; j < x->n; j++) if (oa[j] < 0) return refuse(x, "concat of a batched value with an unbatched one");
			axis[x] = a;
			return true;
		}
		case SKOP_TOPK_VALUES: case SKOP_TOPK_INDICES:
			if (x->iv.size() > 1 && x->iv[1] == oa[0]) return refuse(x, "topk along the batch axis");
			axis[x] = oa[0];
			return true;
		case SKOP_TOPK: {   /* (the named node: its axis an attribute, maybe negative; its results take the axis by SKOP_RESULT) */
			const sk_attr *at = x->ext ? x->ext->attrs.find("axis") : nullptr;
			int64_t s = at ? at->u.i : -1, r = x->in[0]->t.ndim;
			if ((s < 0 ? s + r : s) == oa[0]) return refuse(x, "topk along the batch axis");
			axis[x] = oa[0];
			return true;
		}
		case SKOP_RMS_NORM: case SKOP_LAYER_NORM: case SKOP_SOFTMAX: case SKOP_MATMUL_NBITS: {
			int a = oa[0], last = x->in[0]->t.ndim - 1;
			if (x->op == SKOP_SOFTMAX && x->ext) { const sk_attr *at = x->ext->attrs.find("axis"); int64_t s = at ? at->u.i : -1; last = (int)(s < 0 ? s + x->in[0]->t.ndim : s); }
			if (a < 0 || a == last) return refuse(x, "over the batch axis (or a batched weight)");
			for (uint32_t j = 1; j < x->n; j++) if (oa[j] >= 0) return refuse(x, "a batched weight");
			axis[x] = a + (R - x->in[0]->t.ndim);
			return true;
		}
		case SKOP_ROPE: case SKOP_ATTENTION: case SKOP_CAUSAL_CONV1D: case SKOP_GATED_DELTA_RULE: case SKOP_SSM_SCAN:
			/* per sequence: the batch is the leading axis of every batched operand (and of the results) */
			for (uint32_t j = 0; j < x->n; j++) if (oa[j] > 0) return refuse(x, "the batch is not the leading axis of its operands");
			if (oa[0] != 0) return refuse(x, "its first operand is not batched");
			axis[x] = 0;
			return true;
		case SKOP_CONV2D: case SKOP_GROUP_NORM:   /* per sample: x carries the batch as its leading axis; the weight and the bias are shared */
			if (oa[0] != 0) return refuse(x, "the batch is not the leading axis of x");
			for (uint32_t j = 1; j < x->n; j++) if (oa[j] >= 0) return refuse(x, "a batched weight");
			axis[x] = 0;
			return true;
		case SKOP_RESULT:
			axis[x] = oa[0];
			return true;
		case SKOP_SHAPE_OF:
			return refuse(x, "reads the size of a batched value (the batch size)");
		case SKOP_ATTENTION_KV:
			return refuse(x, "attention_kv over a batch needs a cache per row (slot pools: its form with slots)");
		default:
			return refuse(x, "not known to keep the rows of a batch apart");
		}
	}
};

} // namespace

/* the batch axes of g (computed once): of every input (-1: shared by the rows) and every output; or why the rows of g are not independent */
const BatchInfo &batch_info(sk_graph *g)
{
	{ std::lock_guard<std::mutex> hl(g->hit_mu); if (g->batch) return *g->batch; }   /* (item ii: without g->mu, which a compile may hold) */
	std::lock_guard<std::recursive_mutex> lock(g->mu);
	{ std::lock_guard<std::mutex> hl(g->hit_mu); if (g->batch) return *g->batch; }
	auto bi = std::make_shared<BatchInfo>();
	Walk w;
	std::vector<std::pair<const sk_expr *, uint32_t>> st;
	bool ok = true, declared = false;

	for (const sk_expr *r : g->outs) {
		if (!ok) break;
		if (w.axis.count(r)) continue;
		st.push_back({ r, 0 });
		while (!st.empty() && ok) {
			auto &f = st.back();
			if (f.second < f.first->n) {
				const sk_expr *c = f.first->in[f.second++];
				if (!w.axis.count(c)) { w.axis[c] = -3; st.push_back({ c, 0 }); }   /* (-3: on the way) */
				continue;
			}
			const sk_expr *x = f.first;
			st.pop_back();
			ok = w.node(x);
			if (ok && x->op == SKOP_INPUT && w.axis[x] >= 0) declared = true;
		}
	}
	for (const sk_expr *x : g->ins) {
		auto it = w.axis.find(x);
		bi->in_axis.push_back(it == w.axis.end() ? -1 : it->second);
	}
	if (ok && !declared) { ok = false; w.reason = "no input has a dimension named batch"; }
	if (ok) for (const sk_expr *r : g->outs) bi->out_axis.push_back(w.axis.at(r));
	if (ok) bi->axis = std::move(w.axis);
	bi->ok = ok;
	bi->declared = declared;
	bi->reason = ok ? "" : w.reason;
	std::lock_guard<std::mutex> hl(g->hit_mu);
	g->batch = bi;
	return *bi;
}

} // namespace sk
