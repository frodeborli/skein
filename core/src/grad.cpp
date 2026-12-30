// SPDX-License-Identifier: MIT OR Apache-2.0
/* Reverse-mode automatic differentiation over expressions (sk_grad).
 *
 * One pass in reverse topological order: each node gives its operands their share of its gradient (the rules below), the shares of a value add up.
 * A named operation is differentiated through its decomposition, applied to its operands where it is reached (backprop() again, stopping at those
 * operands): its gradient is, by definition, the gradient of its decomposition, and the forward value stays the named node (a backend's kernel).
 * What the rules read of its inside (attention's probabilities) is recomputed from the decomposition. The gradient graph is an ordinary graph of
 * expressions over the same inputs and tensors.
 *
 * What has no gradient: integer and Bool values (comparisons, integer arithmetic, indices: argmax, topk's indices), the positions of take(),
 * scatter_add() and update_slice(), the dequantisation of a block-quantised weight (frozen). Quantising to Q8_1 passes the gradient through
 * as it is (straight-through). A value that the result does not depend on (or only through those) gets a zero gradient. */
#include "core.h"
#include "graph.h"
#include "build.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace sk {

namespace {

using namespace bld;

struct G : Builder {
	using Builder::Builder;

	Ref ref(sk_expr *e) { return Ref::borrow(e); }
	Ref zeros(const Ref &like) { return full(dims(like), 0.0, dtype(like)); }
	/* (widen round 15) the conjugate of a complex value, a real one itself. The gradients follow torch's convention for complex values (the conjugate Wirtinger derivative): a holomorphic f passes g * conj(f'(z)) */
	Ref cj(const Ref &z)
	{
		int dt = dtype(z);
		if (dt < 0 || kind_of(dt) != K_COMPLEX) return z;
		return bin("complex", un("real", z), un("neg", un("imag", z)));
	}
	Ref transpose2(const Ref &x)   /* the last two axes swapped */
	{
		int nd = ndim(x);
		std::vector<int64_t> p;
		for (int a = 0; a < nd; a++) p.push_back(a);
		std::swap(p[(size_t)nd - 1], p[(size_t)nd - 2]);
		return permute_of(x, p);
	}
	/* (compiler 4) x permuted; a permute of a permute that undoes it is the value itself (a weight's gradient through its transpose: the product
	 * made in the transpose's layout was copied back to the weight's, a copy of every weight a step) */
	Ref permute_of(const Ref &x, const std::vector<int64_t> &axes)
	{
		const sk_expr *e = x.p;
		if (e && e->op == SKOP_PERMUTE_DIMS && !SKOP_IS_NAMED(e->op) && e->n == 1 && e->iv.size() == axes.size()) {
			bool id = true;
			for (size_t a = 0; a < axes.size() && id; a++) id = axes[a] >= 0 && (size_t)axes[a] < e->iv.size() && e->iv[(size_t)axes[a]] == (int64_t)a;
			if (id) return ref(e->in[0]);
		}
		return permute(x, axes);
	}
	/* g summed down to the shape of target (the inverse of broadcasting: leading axes away, axes of 1 kept) */
	Ref unbroadcast(Ref g, const Ref &target)
	{
		Items gd = dims(g), td = dims(target);
		int extra = (int)gd.size() - (int)td.size();
		if (extra > 0) {
			std::vector<int64_t> ax;
			for (int a = 0; a < extra; a++) ax.push_back(a);
			g = sum(g, ax, false);
			gd = dims(g);
		}
		std::vector<int64_t> ax;
		for (size_t a = 0; a < td.size(); a++) if (td[a].is_int && td[a].v == 1 && !(gd[a].is_int && gd[a].v == 1)) ax.push_back((int64_t)a);
		if (!ax.empty()) g = sum(g, ax, true);
		return g;
	}
};

bool is_diff(int dt) { return dt >= 0 && (dt == SK_Q8_1 || ((is_float(dt) || kind_of(dt) == K_COMPLEX) && !is_quant(dt))); }   /* (the block formats are of the float kind) */
int grad_dtype(int dt) { return dt == SK_Q8_1 ? SK_FLOAT32 : dt; }   /* (the gradient of a Q8_1 value is a Float32 one: straight-through) */

}   // namespace

/* the gradient contract of an operation, for op_schema() and the ledger */
const char *grad_contract(int op)
{
	switch (op) {
	case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_FLIP: case SKOP_CONTIGUOUS: return "the gradient rearranged back";
	case SKOP_BROADCAST_TO: return "summed over the broadcast axes";
	case SKOP_SLICE: return "placed back into zeros (other steps: scattered; their bounds static)";
	case SKOP_PAD: return "the unpadded part";
	case SKOP_UPDATE_SLICE: return "x: the gradient with the slice zeroed; values: the slice (the positions: none)";
	case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_COS: case SKOP_RECIPROCAL: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID:
		return "the derivative (float)";
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: return "the partial derivatives, summed over broadcast axes (float)";
	case SKOP_MAXIMUM: return "to the larger operand, to x on ties";
	case SKOP_REMAINDER: return "x: the gradient; y: -gradient * floor(x / y) (float)";
	case SKOP_FMOD: return "x: the gradient; y: -gradient * trunc(x / y) (float)";
	case SKOP_WHERE: return "a where cond is true, b where false; cond: none";
	case SKOP_CAST: return "float to float: cast back; to Q8_1: straight-through; from a block-quantised weight: none (frozen); integers, Bool: none";
	case SKOP_SUM: return "broadcast back";
	case SKOP_MAX: return "split evenly over the positions of the maximum";
	case SKOP_PROD: return "the product over the others (y / x)";
	case SKOP_MATMUL: return "g b^T and a^T g, summed over broadcast batch axes";
	case SKOP_TAKE: return "x: scatter_add into zeros (the indices: none)";
	case SKOP_SCATTER_ADD: return "x: the gradient; updates: a take of it (the indices: none)";
	case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: return "x: the gradient where no index reaches, else 0; updates: the gradient of their position, split evenly over the updates equal to its result (the indices: none)";
	case SKOP_CONCAT: return "the slices of the gradient";
	case SKOP_REAL: return "complex x: g + 0i (a real x: g)";
	case SKOP_IMAG: return "0 + g i";
	case SKOP_COMPLEX: return "re: real(g); im: imag(g) (summed over broadcast axes)";
	case SKOP_TOPK_VALUES: return "scattered to the positions of the k values";
	case SKOP_LESS: case SKOP_EQUAL: case SKOP_FLOOR_DIVIDE: case SKOP_BITWISE_AND: case SKOP_BITWISE_OR: case SKOP_BITWISE_XOR: case SKOP_BITWISE_LEFT_SHIFT:
	case SKOP_BITWISE_RIGHT_SHIFT: case SKOP_TOPK_INDICES: case SKOP_BITCAST: case SKOP_FULL: case SKOP_ARANGE: case SKOP_SHAPE_OF: case SKOP_DIM:
		return "none (not differentiable)";
	case SKOP_EXTERNAL: return "the gradient of its decomposition (a generated kernel's); one with none: an error";
	default:
		if (op == SKOP_ATTENTION) return "attention_grad (a backward kernel, or the gradient of the decomposition: its definition); the mask: none";
		if (op == SKOP_RMS_NORM) return "rms_norm_grad with a weight (a backward kernel, or the gradient of the decomposition); without: the gradient of its decomposition";
		if (op == SKOP_SOFTMAX || op == SKOP_SILU || op == SKOP_GELU) return "its _grad operation (a backward kernel, or the gradient of the decomposition)";
		if (op == SKOP_LAYER_NORM) return "with a weight and a bias: layer_norm_grad (a backward kernel, or the gradient of the decomposition); else the gradient of its decomposition";
		if (op == SKOP_BATCH_NORM) return "with a weight and a bias, y alone differentiated: batch_norm_grad (backward kernels, or the gradient of the decomposition); else the gradient of its decomposition";
		if (op == SKOP_CONV2D) return "x and the weight: conv2d_grad (backward kernels, or the gradient of the decomposition); the bias: dy summed over N, Ho and Wo";
		if (op == SKOP_ROPE) return "x: rope_grad (a backward kernel, or the gradient of the decomposition); the positions and the frequency factors: none";
		if (op == SKOP_CROSS_ENTROPY) return "logits: cross_entropy_grad (a backward kernel, or the gradient of the decomposition); the targets: none";
		if (op == SKOP_COND) return "a cond of the branches' gradients (the chosen branch computed again); the predicate: none";
		if (op == SKOP_WHILE_LOOP) return "with max_trips: the reverse scan of the loop as a scan of max_trips iterations (the states kept per iteration); unbounded: an error";
		if (op == SKOP_CUSTOM_VJP) return "the gradients given with it (sk_custom_vjp); values read from outside: none";
		if (op == SKOP_CALLBACK) return "none: gradients stop at a callback (its operands get no gradient through it)";
		if (SKOP_IS_NAMED(op)) return op == SKOP_MATMUL_NBITS ? "x: through its decomposition; the 4-bit weight: none (frozen)" : "the gradient of its decomposition";
		return "";
	}
}

namespace {

/* the operands' gradients of node x with gradient g (null: none); throws Fail */
void rule(G &b, sk_expr *x, const Ref &g, std::vector<Ref> &out)
{
	out.assign(x->n, Ref());
	if (!is_diff(x->t.dtype)) return;
	auto in = [&](uint32_t k) { return b.ref(x->in[k]); };
	auto diff = [&](uint32_t k) { return k < x->n && is_diff(x->in[k]->t.dtype); };
	Ref y = b.ref(x);
	switch (x->op) {
	case SKOP_RESHAPE: if (diff(0)) out[0] = b.reshape(g, b.dims(in(0))); break;
	case SKOP_CONTIGUOUS: if (diff(0)) out[0] = g; break;
	case SKOP_PERMUTE_DIMS: {
		std::vector<int64_t> inv(x->iv.size());
		for (size_t a = 0; a < x->iv.size(); a++) inv[(size_t)x->iv[a]] = (int64_t)a;
		if (diff(0)) out[0] = b.permute_of(g, inv);
		break;
	}
	case SKOP_FLIP: {
		std::vector<int64_t> ax(x->iv.begin(), x->iv.end());
		if (diff(0)) out[0] = b.apply("flip", { g }, { Builder::a_ints("axes", ax) });
		break;
	}
	case SKOP_BROADCAST_TO: if (diff(0)) out[0] = b.unbroadcast(g, in(0)); break;
	case SKOP_SLICE: {   /* unit steps: placed into zeros; other steps: first scattered along their axes (the indices of the slice, static bounds) */
		if (!diff(0)) break;
		Items xd = b.dims(in(0)), start(xd.size(), Item(0));
		Ref cur = g;
		for (size_t a = 0; a * 4 < x->iv.size(); a++) {
			int64_t s = x->iv[4 * a], e = x->iv[4 * a + 1], step = x->iv[4 * a + 2], fl = x->iv[4 * a + 3];
			if (step != 1) {
				if (fl >> 8) raise(SK_E_UNSUPPORTED, "grad(): slice() with a step of %" PRId64 " and dynamic bounds", step);
				if (!xd[a].is_int) raise(SK_E_UNSUPPORTED, "grad(): slice() with a step of %" PRId64 " along a dynamic axis", step);
				int64_t n = xd[a].v;   /* Python's slice.indices() */
				auto norm = [&](int64_t v, bool none, bool is_start) {
					if (none) return step > 0 ? (is_start ? 0 : n) : (is_start ? n - 1 : -1);
					if (v < 0) v += n;
					return step > 0 ? std::min(std::max(v, (int64_t)0), n) : std::min(std::max(v, (int64_t)-1), n - 1);
				};
				int64_t s0 = norm(s, fl & 1, true), e0 = norm(e, fl & 2, false);
				int64_t cnt = step > 0 ? (e0 > s0 ? (e0 - s0 + step - 1) / step : 0) : (s0 > e0 ? (s0 - e0 - step - 1) / -step : 0);
				Items d = b.dims(cur);
				d[a] = xd[a];
				Ref idx = b.arange(s0, s0 + step * cnt, step, SK_INT64);
				cur = b.apply("scatter_add", { b.full(d, 0.0, dtype(cur)), idx, cur }, { Builder::a_int("axis", (int64_t)a) });
				continue;
			}
			if (fl >> 8 & 0xff) { start[a] = Item(b.ref(x->in[(fl >> 8 & 0xff)])); continue; }
			if (fl & 1) s = 0;
			if (s < 0) { if (!xd[a].is_int) raise(SK_E_UNSUPPORTED, "grad(): slice() from the end of a dynamic axis"); s += xd[a].v; }
			if (s < 0) s = 0;
			if (xd[a].is_int && s > xd[a].v) s = xd[a].v;
			start[a] = Item(s);
		}
		out[0] = b.update_slice(b.zeros(in(0)), cur, start);
		break;
	}
	case SKOP_PAD: {
		if (!diff(0)) break;
		Items xd = b.dims(in(0));
		std::vector<Range> r(xd.size());
		for (size_t a = 0; a < xd.size(); a++) {
			int64_t lo = x->iv[2 * a];
			if (lo < 0 || x->iv[2 * a + 1] < 0) raise(SK_E_UNSUPPORTED, "grad(): pad() with negative widths");
			r[a].start = bld::Bound(lo);
			r[a].stop = xd[a].is_int ? bld::Bound(lo + xd[a].v) : bld::Bound(Item(b.add(xd[a].e, lo)));
		}
		out[0] = b.slice(g, r);
		break;
	}
	case SKOP_UPDATE_SLICE: {   /* values: the slice of the gradient (a dynamic start: take() of start + 0 .. n - 1 along that axis, a static shape) */
		Items vd = b.dims(in(1)), start;
		std::vector<Range> r(vd.size());
		std::vector<std::pair<size_t, Ref>> dyn;
		for (size_t a = 0; a < vd.size(); a++) {
			int64_t s = x->iv[2 * a], oi = x->iv[2 * a + 1];
			Item st = oi ? Item(b.ref(x->in[oi])) : Item(s);
			start.push_back(st);
			if (oi) { dyn.push_back({ a, b.ref(x->in[oi]) }); continue; }   /* (whole here) */
			r[a].start = bld::Bound(st);
			r[a].stop = vd[a].is_int ? bld::Bound(st.v + vd[a].v) : bld::Bound(Item(b.add(vd[a].opd(), st.v)));
		}
		if (diff(0)) out[0] = b.update_slice(g, b.zeros(in(1)), start);
		if (diff(1)) {
			Ref gv = b.slice(g, r);
			for (auto &[a, st] : dyn) gv = b.take(gv, b.add(b.reshape(b.cast(st, SK_INT64), {}), b.arange(0, vd[a].opd(), 1, SK_INT64)), (int64_t)a);
			out[1] = b.cast(gv, grad_dtype(x->in[1]->t.dtype));
		}
		break;
	}
	case SKOP_NEG: if (diff(0)) out[0] = b.un("neg", g); break;
	case SKOP_EXP: if (diff(0)) out[0] = b.mul(g, b.cj(y)); break;
	case SKOP_LOG: if (diff(0)) out[0] = b.div(g, b.cj(in(0))); break;
	case SKOP_SQRT: if (diff(0)) out[0] = b.div(g, b.cj(b.mul(y, 2.0))); break;
	case SKOP_SIN: if (diff(0)) out[0] = b.mul(g, b.cj(b.un("cos", in(0)))); break;
	case SKOP_COS: if (diff(0)) out[0] = b.un("neg", b.mul(g, b.cj(b.un("sin", in(0))))); break;
	case SKOP_RECIPROCAL: if (diff(0)) out[0] = b.un("neg", b.mul(g, b.cj(b.mul(y, y)))); break;
	case SKOP_TANH: if (diff(0)) out[0] = b.mul(g, b.cj(b.sub(1.0, b.mul(y, y)))); break;
	case SKOP_SIGMOID: if (diff(0)) out[0] = b.mul(g, b.cj(b.mul(y, b.sub(1.0, y)))); break;
	case SKOP_ERF: if (diff(0)) out[0] = b.mul(g, b.mul(b.un("exp", b.un("neg", b.mul(in(0), in(0)))), 1.1283791670955126 /* 2 / sqrt(pi) */)); break;
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_REMAINDER: case SKOP_FMOD: {
		Ref a = in(0), c = in(1), ga, gc;
		/* (operands of another dtype than the result's: the derivatives in the result's, as the operation computed; pow's c - 1 in a Float16 c
		 * lost bits) */
		if (is_diff(x->t.dtype)) {
			if (x->in[0]->t.dtype != x->t.dtype) a = b.cast(a, x->t.dtype);
			if (x->in[1]->t.dtype != x->t.dtype) c = b.cast(c, x->t.dtype);
		}
		switch (x->op) {
		case SKOP_ADD: ga = g; gc = g; break;
		case SKOP_SUB: ga = g; gc = b.un("neg", g); break;
		case SKOP_MUL: ga = b.mul(g, b.cj(c)); gc = b.mul(g, b.cj(a)); break;
		case SKOP_DIV: ga = b.div(g, b.cj(c)); gc = b.un("neg", b.mul(g, b.cj(b.div(y, c)))); break;
		case SKOP_POW: ga = b.mul(g, b.cj(b.mul(c, b.bin("pow", a, b.sub(c, 1.0))))); gc = b.mul(g, b.cj(b.mul(y, b.un("log", a)))); break;
		case SKOP_MAXIMUM: { Ref lt = b.less(a, c); ga = b.where(lt, 0.0, g); gc = b.where(lt, g, 0.0); break; }
		case SKOP_REMAINDER: ga = g; gc = b.un("neg", b.mul(g, b.bin("floor_divide", a, c))); break;
		case SKOP_FMOD: ga = g; gc = b.un("neg", b.mul(g, b.div(b.sub(a, y), c))); break;   /* trunc(x / y) = (x - fmod(x, y)) / y */
		}
		if (diff(0)) out[0] = b.cast(b.unbroadcast(ga, a), grad_dtype(x->in[0]->t.dtype));
		if (diff(1)) out[1] = b.cast(b.unbroadcast(gc, c), grad_dtype(x->in[1]->t.dtype));
		break;
	}
	case SKOP_REAL: if (diff(0)) out[0] = kind_of(x->in[0]->t.dtype) == K_COMPLEX ? b.bin("complex", g, b.zeros(g)) : g; break;
	case SKOP_IMAG: if (diff(0)) out[0] = b.bin("complex", b.zeros(g), g); break;
	case SKOP_COMPLEX:
		if (diff(0)) out[0] = b.unbroadcast(b.un("real", g), in(0));
		if (diff(1)) out[1] = b.unbroadcast(b.un("imag", g), in(1));
		break;
	case SKOP_WHERE: {
		if (diff(1)) out[1] = b.unbroadcast(b.where(in(0), g, 0.0), in(1));
		if (diff(2)) out[2] = b.unbroadcast(b.where(in(0), 0.0, g), in(2));
		break;
	}
	case SKOP_CAST: {
		int src = x->in[0]->t.dtype;
		if (is_diff(src)) out[0] = src == SK_Q8_1 ? b.cast(g, SK_FLOAT32) : b.cast(g, src);
		break;   /* (a block-quantised weight other than Q8_1: frozen) */
	}
	case SKOP_SUM: case SKOP_MAX: case SKOP_PROD: {
		if (!diff(0)) break;
		Items xd = b.dims(in(0)), kd = xd;
		bool keep = x->iv[0] != 0, all = x->iv[1] != 0;
		for (size_t a = 0; a < xd.size(); a++) {
			bool red = all;
			for (size_t k = 2; k < x->iv.size(); k++) if (x->iv[k] == (int64_t)a) red = true;
			if (red) kd[a] = Item(1);
		}
		Ref gk = keep ? g : b.reshape(g, kd), yk = keep ? y : b.reshape(y, kd);
		Ref gb = b.broadcast_to(gk, xd);
		if (x->op == SKOP_SUM) out[0] = gb;
		else if (x->op == SKOP_PROD) {
			/* the product of the others: y / x where the reduced slice has no zero; where it has one zero, the product of the nonzero others at
			 * that zero and 0 elsewhere; 0 for two or more (y / x alone is NaN at a zero) */
			std::vector<int64_t> ax;
			for (size_t a = 0; a < xd.size(); a++) if (kd[a].is_int && kd[a].v == 1 && !(xd[a].is_int && xd[a].v == 1)) ax.push_back((int64_t)a);
			Ref zero = b.equal(in(0), (int64_t)0), zf = b.cast(zero, x->t.dtype);
			Ref nz = b.where(zero, b.cast(b.full(Items{}, (int64_t)1, x->t.dtype), x->t.dtype), in(0));
			Ref pz = ax.empty() ? nz : b.reduce("prod", nz, &ax, true), cz = ax.empty() ? zf : b.sum(zf, ax, true);
			Ref others = b.where(b.equal(cz, (int64_t)0), b.div(b.broadcast_to(yk, xd), in(0)),
				b.where(b.equal(cz, (int64_t)1), b.mul(zf, b.broadcast_to(pz, xd)), b.cast(b.full(Items{}, (int64_t)0, x->t.dtype), x->t.dtype)));
			out[0] = b.mul(gb, b.cj(others));
		}
		else {
			Ref hit = b.cast(b.equal(in(0), yk), x->t.dtype);
			std::vector<int64_t> ax;
			for (size_t a = 0; a < xd.size(); a++) if (kd[a].is_int && kd[a].v == 1 && !(xd[a].is_int && xd[a].v == 1)) ax.push_back((int64_t)a);
			Ref cnt = ax.empty() ? hit : b.sum(hit, ax, true);
			out[0] = b.mul(b.div(hit, cnt), gb);
		}
		break;
	}
	case SKOP_MATMUL: {
		Ref a = in(0), c = in(1);
		struct Prec { G &b; int64_t old; ~Prec() { b.prec = old; } } keep{ b, b.prec };   /* (the gradients' products at this product's precision) */
		b.prec = x->iv.empty() ? 0 : x->iv[0];
		int na = ndim(a), nc = ndim(c);
		if (na < 2 || nc < 2) {   /* vectors: as matrices of one row / column */
			Items ad = b.dims(a), cd = b.dims(c), gd = b.dims(g);
			Ref a2 = na == 1 ? b.reshape(a, { Item(1), ad[0] }) : a, c2 = nc == 1 ? b.reshape(c, { cd[0], Item(1) }) : c;
			Items g2 = gd;
			if (na == 1) g2.insert(g2.end() - (nc == 1 ? 0 : 1), Item(1));
			if (nc == 1) g2.push_back(Item(1));
			Ref gg = b.reshape(g, g2);
			if (diff(0)) out[0] = b.reshape(b.unbroadcast(b.matmul(gg, b.cj(b.transpose2(c2))), a2), ad);
			if (diff(1)) out[1] = b.reshape(b.unbroadcast(b.matmul(b.cj(b.transpose2(a2)), gg), c2), cd);
			break;
		}
		if (diff(0)) out[0] = b.cast(b.unbroadcast(b.matmul(g, b.cj(b.transpose2(c))), a), grad_dtype(x->in[0]->t.dtype));
		Items ad = b.dims(a), gd = b.dims(g);
		/* (compiler 4) c a matrix's transpose (x W^T, torch's Linear): its gradient made as g^T a, in W's layout, and passed back through the
		 * transpose as its transpose (permute_of() cancels the two). As a^T g it was made in the transpose's layout and copied back: the chess
		 * step's 48 copies of [512, 2048]-sized gradients */
		const sk_expr *ce = x->in[1];
		const bool wt = nc == 2 && ce->op == SKOP_PERMUTE_DIMS && !SKOP_IS_NAMED(ce->op) && ce->iv.size() == 2 && ce->iv[0] == 1 && ce->iv[1] == 0;
		bool known = true;
		for (int k = 0; k < na - 1; k++) known = known && ad[k].is_int;
		if (diff(1) && nc == 2 && na > 2 && known) {   /* (widen round 6) a matrix c (a weight) under a batched a of known sizes: the batch axes folded
			                                            * into the contraction, a^T g of [rows, K] and [rows, M], one product. As the batched product
			                                            * summed over the batch it was B weight-sized products and a weight-sized sum (ViT-B: 3/4 of
			                                            * its row reductions). (A symbolic batch keeps the sum: the reshape's size would be computed in
			                                            * the run, which a backend of static shapes cannot build) */
			int64_t rows = 1;
			for (int k = 0; k < na - 1; k++) rows = wmul(rows, ad[k].v);
			Ref a2 = b.reshape(a, { Item(rows), ad[na - 1] }), g2 = b.reshape(g, { Item(rows), gd[gd.size() - 1] });
			out[1] = wt ? b.transpose2(b.cast(b.matmul(b.transpose2(g2), b.cj(a2)), grad_dtype(x->in[1]->t.dtype)))
			            : b.cast(b.matmul(b.cj(b.transpose2(a2)), g2), grad_dtype(x->in[1]->t.dtype));
		} else if (diff(1) && wt && na == 2) out[1] = b.transpose2(b.cast(b.matmul(b.transpose2(g), b.cj(a)), grad_dtype(x->in[1]->t.dtype)));
		else if (diff(1)) out[1] = b.cast(b.unbroadcast(b.matmul(b.cj(b.transpose2(a)), g), c), grad_dtype(x->in[1]->t.dtype));
		break;
	}
	case SKOP_TAKE: if (diff(0)) out[0] = b.apply("scatter_add", { b.zeros(in(0)), in(1), g }, { Builder::a_int("axis", x->iv[0]) }); break;
	case SKOP_SCATTER_ADD:
		if (diff(0)) out[0] = g;
		if (diff(2)) out[2] = b.take(g, in(1), x->iv[0]);
		break;
	case SKOP_SCATTER_MAX: case SKOP_SCATTER_MIN: {   /* (torch's scatter_reduce amax/amin, include_self=False) */
		Ref y = Ref::borrow(x), u = in(2), idx = in(1), zg = b.zeros(g);
		std::vector<sk_attr> ax = { Builder::a_int("axis", x->iv[0]) };
		Ref hit = b.cast(b.equal(u, b.take(y, idx, x->iv[0])), dtype(g));   /* the updates that are their position's result */
		Ref cnt = b.apply("scatter_add", { zg, idx, hit }, ax);   /* per position: how many */
		Ref reached = b.less(0.0, b.apply("scatter_add", { zg, idx, b.full(b.dims(u), 1.0, dtype(g)) }, ax));
		if (diff(0)) out[0] = b.where(reached, b.zeros(g), g);
		if (diff(2)) out[2] = b.mul(hit, b.take(b.div(g, b.maximum(cnt, 1.0)), idx, x->iv[0]));
		break;
	}
	case SKOP_CONCAT: {
		int64_t ax = x->iv[0], off = 0;
		for (uint32_t k = 0; k < x->n; k++) {
			Items d = b.dims(in(k));
			if (!d[(size_t)ax].is_int) raise(SK_E_UNSUPPORTED, "grad(): concat() along a dynamic axis");
			std::vector<Range> r(d.size());
			r[(size_t)ax].start = bld::Bound(off);
			r[(size_t)ax].stop = bld::Bound(off + d[(size_t)ax].v);
			off += d[(size_t)ax].v;
			if (diff(k)) out[k] = b.cast(b.slice(g, r), grad_dtype(x->in[k]->t.dtype));
		}
		break;
	}
	case SKOP_TOPK_VALUES: {
		if (!diff(0)) break;
		sk_operand v; v.kind = SK_OPERAND_EXPR; v.u.expr = x->in[0];
		sk_attr at[3] = { Builder::a_int("k", x->iv[0]), Builder::a_int("axis", x->iv[1]), Builder::a_bool("largest", x->iv[2] != 0) };
		sk_expr *r[2] = { nullptr, nullptr };
		if (sk_apply(b.ctx, b.id("topk"), &v, 1, at, 3, r, 2) != SK_OK) raise_last();
		Ref vals(r[0]), idx(r[1]);
		int64_t ax = x->iv[1];
		const int nd = ndim(in(0));
		if (ax < 0) ax += nd;
		if (nd == 1) { out[0] = b.apply("scatter_add", { b.zeros(in(0)), idx, g }, { Builder::a_int("axis", 0) }); break; }
		/* the axis last (a permutation), the others as rows: the k positions of row r are r * n + idx in the flat x; then back */
		std::vector<int64_t> perm, inv((size_t)nd);
		for (int a = 0; a < nd; a++) if (a != ax) perm.push_back(a);
		perm.push_back(ax);
		for (int a = 0; a < nd; a++) inv[(size_t)perm[(size_t)a]] = a;
		Ref z = b.zeros(in(0)), ip = idx, gp = g;
		if (ax != nd - 1) { z = b.permute(z, perm); ip = b.permute(idx, perm); gp = b.permute(g, perm); }
		Items zd = b.dims(z);
		Ref z2 = b.reshape(z, { Item(-1), zd[(size_t)nd - 1] });
		Items d2 = b.dims(z2);
		Ref rowoff = b.mul(b.reshape(b.arange(0, d2[0].opd(), 1, SK_INT64), { d2[0], Item(1) }), d2[1].opd());
		Ref pos = b.reshape(b.add(b.cast(b.reshape(ip, { Item(-1), Item(x->iv[0]) }), SK_INT64), rowoff), { Item(-1) });
		Ref y2 = b.reshape(b.apply("scatter_add", { b.reshape(z2, { Item(-1) }), pos, b.reshape(gp, { Item(-1) }) }, { Builder::a_int("axis", 0) }), zd);
		out[0] = ax != nd - 1 ? b.permute(y2, inv) : y2;
		break;
	}
	default:
		break;   /* no gradient (comparisons, integers, full, arange, shape_of, dim, externals, the indices of topk) */
	}
}

/* The gradients of the values wrt (null: none reaches it) given the gradients (seeds) of some values. A named operation is differentiated through its
 * decomposition, applied to its operands where the gradient reaches it: the forward value stays the named node (a backend's kernel), what the rules
 * read of the inside (softmax's probabilities in attention) is recomputed from the decomposition. stop: values not to go past (the operands of the
 * named operation being differentiated; empty at the top). */
std::vector<Ref> backprop(G &b, const std::vector<std::pair<sk_expr *, Ref>> &seeds, const std::vector<sk_expr *> &wrt, const std::set<const sk_expr *> &stop, int depth = 0)
{
	if (depth > 16) raise(SK_E_INTERNAL, "grad(): named operations nested too deep");
	std::vector<sk_expr *> order;   /* topological (operands first) */
	{   /* depth first from each seed in turn: a seed that another seed reads (a scan body's next carry that the next value of another carry is
	     * computed from) comes before it, so its gradient has every part before it is passed on (all seeds on the stack at once marked it seen,
	     * and it came after its reader: round 42) */
		std::unordered_set<const sk_expr *> seen;
		std::vector<std::pair<sk_expr *, uint32_t>> st;
		for (auto &sd : seeds) {
			if (!seen.insert(sd.first).second) continue;
			st.push_back({ sd.first, 0 });
			while (!st.empty()) {
				auto &f = st.back();
				if (!stop.count(f.first) && f.second < f.first->n) {
					sk_expr *c = f.first->in[f.second++];
					if (seen.insert(c).second) st.push_back({ c, 0 });
				} else { order.push_back(f.first); st.pop_back(); }
			}
		}
	}
	std::unordered_map<const sk_expr *, Ref> grads;
	/* (widen round 5) the gradients of slices of one value (a model's layers reading their weights from one [layers, ...] stack) are kept as
	 * pieces and put together when the value's gradient is read: one concat where they tile it along one axis (each a block of that axis, the
	 * other axes whole, no two overlapping; zeros in the gaps), else their sum as before. The sum was a tensor of the stack's size per layer
	 * (zeros, the slice placed, added): SmolLM2-135M's step moved 30 GB on the device for it */
	std::unordered_set<const sk_expr *> placed;   /* update_slice(zeros, g, start) made by the slice rule */
	std::unordered_map<const sk_expr *, std::vector<Ref>> pieces;
	auto acc = [&](sk_expr *e, Ref g) {
		if (placed.count(g.p)) { pieces[e].push_back(std::move(g)); return; }
		auto it = grads.find(e);
		if (it == grads.end()) grads[e] = std::move(g);
		else it->second = b.add(it->second, g);
	};
	auto settle = [&](const sk_expr *e) {
		auto pit = pieces.find(e);
		if (pit == pieces.end()) return;
		std::vector<Ref> ps = std::move(pit->second);
		pieces.erase(pit);
		for (const Ref &p : ps) placed.erase(p.p);   /* (an address freed later may come back as another value) */
		Ref r;
		if (ps.size() > 1) {
			Items fd = b.dims(ps[0]);
			const int nd = (int)fd.size();
			int axis = -1;
			bool ok = true;
			struct Box { int64_t lo, hi; Ref v; };
			std::vector<Box> bx;
			for (const Ref &p : ps) {
				Ref v = b.ref(p.p->in[1]);
				Items vd = b.dims(v);
				if ((int)vd.size() != nd || p.p->iv.size() < 2 * (size_t)nd) { ok = false; break; }
				for (int a = 0; a < nd && ok; a++) {
					if (p.p->iv[2 * a + 1] || !vd[a].is_int || !fd[a].is_int) { ok = false; break; }
					if (p.p->iv[2 * a] == 0 && vd[a].v == fd[a].v) continue;
					if (axis < 0) axis = a;
					else if (axis != a) ok = false;
				}
				if (!ok) break;
				bx.push_back({ 0, 0, v });
			}
			if (ok && axis >= 0) {
				for (size_t k = 0; k < ps.size(); k++) { bx[k].lo = ps[k].p->iv[2 * axis]; bx[k].hi = bx[k].lo + b.dims(bx[k].v)[(size_t)axis].v; }
				std::stable_sort(bx.begin(), bx.end(), [](const Box &x, const Box &y) { return x.lo < y.lo; });
				for (size_t k = 1; k < bx.size(); k++) ok = ok && bx[k].lo >= bx[k - 1].hi;
			}
			if (ok && axis >= 0) {
				std::vector<Ref> parts;
				int64_t pos = 0;
				auto gap = [&](int64_t n) { Items d = fd; d[(size_t)axis] = Item(n); parts.push_back(b.full(d, 0.0, dtype(bx[0].v))); };
				for (Box &x : bx) { if (x.lo > pos) gap(x.lo - pos); parts.push_back(x.v); pos = x.hi; }
				if (pos < fd[(size_t)axis].v) gap(fd[(size_t)axis].v - pos);
				r = b.concat(parts, axis);
				if (dtype(r) != dtype(ps[0])) r = b.cast(r, dtype(ps[0]));
			}
		}
		if (!r.p) { r = ps[0]; for (size_t k = 1; k < ps.size(); k++) r = b.add(r, ps[k]); }
		auto it = grads.find(e);
		if (it == grads.end()) grads[e] = std::move(r);
		else it->second = b.add(it->second, r);
	};
	for (auto &sd : seeds) acc(sd.first, sd.second);
	std::unordered_map<const sk_expr *, std::vector<Ref>> parts;   /* a named operation of several results: the gradient of each */
	std::set<const sk_expr *> asked(wrt.begin(), wrt.end());
	std::unordered_set<const sk_expr *> reach;   /* the values that depend on one of wrt (a scan computes the gradients of those operands only) */
	for (sk_expr *e : order) {
		if (asked.count(e)) { reach.insert(e); continue; }
		if (stop.count(e)) continue;
		for (uint32_t k = 0; k < e->n; k++) if (reach.count(e->in[k])) { reach.insert(e); break; }
	}
	std::vector<Ref> share;
	for (size_t i = order.size(); i-- > 0;) {
		sk_expr *x = order[i];
		if (stop.count(x) || x->n == 0) continue;
		settle(x);
		if (x->op == SKOP_RESULT && (SKOP_IS_NAMED(x->in[0]->op) || x->in[0]->op == SKOP_EXTERNAL)) {
			auto it = grads.find(x);
			if (it == grads.end()) continue;
			auto &pv = parts[x->in[0]];
			pv.resize(x->in[0]->ext->outputs.size());
			size_t k = (size_t)x->iv[0];
			pv[k] = pv[k].p ? b.add(pv[k], it->second) : it->second;
			if (!asked.count(x)) grads.erase(x);
			continue;
		}
		if (x->op == SKOP_EXTERNAL && x->ext) {
			/* (compiler round 4) an external node: the gradient of its decomposition, as a named operation's. A SkeinLang loop made a
			 * generated kernel when it is built ('kernels' => true) is one, before grad() sees it: opaque, its gradients were 0, with no
			 * error (lang_kernel_grad.phpt). One with no decomposition that a gradient must pass is an error, never zeros */
			std::vector<Ref> gk;
			{ auto it = parts.find(x); if (it != parts.end()) gk = it->second; }
			bool any = false, needs = false;
			for (const Ref &r : gk) if (r.p) any = true;
			for (uint32_t k = 0; k < x->n; k++) if (reach.count(x->in[k]) && is_diff(x->in[k]->t.dtype)) needs = true;
			if (!any || !needs) { if (!asked.count(x)) grads.erase(x); continue; }
			if (!x->ext->decompose) { fail(SK_E_UNSUPPORTED, "grad(): the gradient reaches the opaque node '%s' (only the backend that claims it runs it, and it has no decomposition): it cannot be differentiated", x->ext->name.c_str()); raise_last(); }
			std::vector<sk_expr *> outs(x->ext->outputs.size(), nullptr);
			clear_error();
			if (x->ext->decompose(x->ext->user_data, b.ctx, (const sk_expr *const *)x->in, x->n, x->ext->attrs.v.data(), x->ext->attrs.v.size(), outs.data(), outs.size()) != SK_OK) raise_last();
			std::vector<Ref> owned;
			for (sk_expr *o : outs) owned.push_back(Ref(o));
			std::vector<std::pair<sk_expr *, Ref>> sd;
			for (size_t k = 0; k < gk.size() && k < owned.size(); k++) if (gk[k].p && owned[k].p && is_diff(owned[k].p->t.dtype)) sd.push_back({ owned[k].p, gk[k] });
			std::vector<sk_expr *> ops(x->in, x->in + x->n);
			std::set<const sk_expr *> st2(ops.begin(), ops.end());
			share = backprop(b, sd, ops, st2, depth + 1);
		} else if (SKOP_IS_NAMED(x->op)) {
			std::vector<Ref> gk;
			if (named_noutputs(x->op) == 1) { auto it = grads.find(x); if (it != grads.end()) gk.push_back(it->second); }
			else { auto it = parts.find(x); if (it != parts.end()) gk = it->second; }
			if (gk.empty()) continue;
			if (x->op == SKOP_ATTENTION && gk[0].p && x->in[0] != x->in[1] && x->in[0] != x->in[2] && x->in[1] != x->in[2]) {   /* (one value as two of q, k, v: its gradients
			                                                                                                                   * cannot be told apart in attention_grad's decomposition) */   /* attention_grad: a backend's backward kernel where it has one, else the gradient of the decomposition (its definition) */
				std::vector<sk_operand> v(x->n + 1);
				for (uint32_t k = 0; k < 3; k++) { v[k].kind = SK_OPERAND_EXPR; v[k].u.expr = x->in[k]; }
				v[3].kind = SK_OPERAND_EXPR; v[3].u.expr = gk[0].p;
				if (x->n > 3) { v[4].kind = SK_OPERAND_EXPR; v[4].u.expr = x->in[3]; }
				sk_expr *r[3] = { nullptr, nullptr, nullptr };
				if (sk_apply(b.ctx, b.id("attention_grad"), v.data(), v.size(), x->ext->attrs.v.data(), x->ext->attrs.v.size(), r, 3) != SK_OK) raise_last();
				share.assign(x->n, Ref());
				for (int k = 0; k < 3; k++) share[k] = Ref(r[k]);
				for (uint32_t k = 0; k < x->n && k < share.size(); k++) if (share[k].p) acc(x->in[k], share[k]);
				if (!asked.count(x)) grads.erase(x);
				continue;
			}
			if (x->op == SKOP_BATCH_NORM && x->n == 3 && gk.size() == 3 && gk[0].p && !gk[1].p && !gk[2].p && x->in[0] != x->in[1] && x->in[0] != x->in[2] && !getenv("SKEIN_NO_BATCH_NORM_GRAD")) {
				/* (widen round 11) batch_norm with a weight and a bias, only y differentiated (the running statistics are updates, not part of the
				 * loss): batch_norm_grad (a backend's backward kernels, else the gradient of the decomposition). SKEIN_NO_BATCH_NORM_GRAD=1: the latter */
				std::vector<sk_operand> v(4);
				v[0].kind = SK_OPERAND_EXPR; v[0].u.expr = gk[0].p;
				for (uint32_t k = 0; k < 3; k++) { v[k + 1].kind = SK_OPERAND_EXPR; v[k + 1].u.expr = x->in[k]; }
				sk_expr *r[3] = { nullptr, nullptr, nullptr };
				if (sk_apply(b.ctx, b.id("batch_norm_grad"), v.data(), v.size(), x->ext->attrs.v.data(), x->ext->attrs.v.size(), r, 3) != SK_OK) raise_last();
				share.assign(x->n, Ref());
				for (uint32_t k = 0; k < 3; k++) { share[k] = Ref(r[k]); if (is_diff(x->in[k]->t.dtype)) acc(x->in[k], share[k]); }
				if (!asked.count(x)) grads.erase(x);
				continue;
			}
			{   /* rms_norm (with a weight), softmax, silu, rope, cross_entropy: their gradient operation (a backend's backward kernel, else the gradient of
			     * the decomposition): dy first, then the operation's operands; results the gradients of x (and the weight), the rest none */
				int gop = x->op == SKOP_RMS_NORM && x->n == 2 && x->in[0] != x->in[1] ? SKOP_RMS_NORM_GRAD : x->op == SKOP_SOFTMAX ? SKOP_SOFTMAX_GRAD : x->op == SKOP_SILU ? SKOP_SILU_GRAD
					: x->op == SKOP_ROPE ? SKOP_ROPE_GRAD : x->op == SKOP_CROSS_ENTROPY ? SKOP_CROSS_ENTROPY_GRAD
					/* (widen round 13: layer_norm with a weight and a bias, gelu; SKEIN_NO_NORM_GELU_GRAD=1: the gradients of their decompositions) */
					: x->op == SKOP_LAYER_NORM && x->n == 3 && x->in[0] != x->in[1] && x->in[0] != x->in[2] && x->in[1] != x->in[2] && !getenv("SKEIN_NO_NORM_GELU_GRAD") ? SKOP_LAYER_NORM_GRAD
					: x->op == SKOP_GELU && !getenv("SKEIN_NO_NORM_GELU_GRAD") ? SKOP_GELU_GRAD
					: x->op == SKOP_CONV2D && x->in[0] != x->in[1] && !getenv("SKEIN_NO_CONV2D_GRAD") ? SKOP_CONV2D_GRAD : -1;   /* (widen round 11: conv2d_grad; SKEIN_NO_CONV2D_GRAD=1: the gradient of the decomposition) */
				if (gop >= 0 && gk[0].p && named_noutputs(x->op) == 1) {
					const uint32_t nin = gop == SKOP_CONV2D_GRAD ? 2 : x->n;   /* (conv2d's bias: the sum of dy over N, Ho and Wo, below) */
					std::vector<sk_operand> v(nin + 1);
					v[0].kind = SK_OPERAND_EXPR; v[0].u.expr = gk[0].p;
					for (uint32_t k = 0; k < nin; k++) { v[k + 1].kind = SK_OPERAND_EXPR; v[k + 1].u.expr = x->in[k]; }
					uint32_t ng = named_noutputs(gop);
					sk_expr *r[3] = { nullptr, nullptr, nullptr };
					std::vector<sk_attr> at(x->ext->attrs.v.begin(), x->ext->attrs.v.end());
					/* (compiler 4) softmax: its gradient from its result y, as PyTorch's (dx = y (dy - sum(y dy))): y is what the backward keeps, not x, and
					 * softmax is not run again. From x, the chess model's looks layer kept each [12, 8192, 832] Float32 input (327 MB a layer) and ran
					 * every softmax twice */
					if (gop == SKOP_SOFTMAX_GRAD) { v[1].u.expr = x; at.push_back(Builder::a_bool("of_output", true)); }
					if (sk_apply(b.ctx, b.id(named_name(gop)), v.data(), v.size(), at.data(), at.size(), r, ng) != SK_OK) raise_last();
					share.assign(x->n, Ref());
					for (uint32_t k = 0; k < ng; k++) share[k] = Ref(r[k]);
					if (gop == SKOP_CONV2D_GRAD && x->n > 2) {
						Ref db = b.sum(gk[0], { 0, 2, 3 }, false);
						share[2] = dtype(db) != x->in[2]->t.dtype ? b.cast(db, x->in[2]->t.dtype) : db;
					}
					for (uint32_t k = 0; k < x->n && k < share.size(); k++) if (share[k].p && is_diff(x->in[k]->t.dtype)) acc(x->in[k], share[k]);
					if (!asked.count(x)) grads.erase(x);
					continue;
				}
			}
			if (is_ctl(x->op)) {   /* cond, while_loop, custom_vjp (control.cpp) */
				std::vector<sk_expr *> g(x->ext->outputs.size(), nullptr), sh;
				std::vector<bool> nd(x->n, false);
				for (size_t k = 0; k < gk.size() && k < g.size(); k++) g[k] = gk[k].p;
				for (uint32_t k = 0; k < x->n; k++) nd[k] = reach.count(x->in[k]) && is_diff(x->in[k]->t.dtype);
				clear_error();
				if (!ctl_vjp(b.ctx, x, g, nd, sh)) raise_last();
				share.assign(x->n, Ref());
				for (uint32_t k = 0; k < x->n && k < sh.size(); k++) if (sh[k]) share[k] = Ref(sh[k]);
			} else if (x->op == SKOP_SCAN) {   /* a reverse scan (scan.cpp) */
				std::vector<sk_expr *> g(x->ext->outputs.size(), nullptr), sh;
				std::vector<bool> nd(x->n, false);
				for (size_t k = 0; k < gk.size() && k < g.size(); k++) g[k] = gk[k].p;
				for (uint32_t k = 0; k < x->n; k++) nd[k] = reach.count(x->in[k]) && is_diff(x->in[k]->t.dtype);
				clear_error();
				if (!scan_vjp(b.ctx, x, g, nd, sh)) raise_last();
				share.assign(x->n, Ref());
				for (uint32_t k = 0; k < x->n && k < sh.size(); k++) if (sh[k]) share[k] = Ref(sh[k]);
			} else {
			std::vector<sk_expr *> ops(x->in, x->in + x->n), outs;
			clear_error();
			if (!decompose_named(b.ctx, x, ops, outs)) raise_last();
			std::vector<Ref> owned;
			for (sk_expr *o : outs) owned.push_back(Ref(o));
			std::vector<std::pair<sk_expr *, Ref>> sd;
			for (size_t k = 0; k < gk.size() && k < owned.size(); k++) if (gk[k].p && is_diff(owned[k].p->t.dtype)) sd.push_back({ owned[k].p, gk[k] });
			std::set<const sk_expr *> st2(ops.begin(), ops.end());
			share = backprop(b, sd, ops, st2, depth + 1);
			}
		} else {
			auto it = grads.find(x);
			if (it == grads.end()) continue;
			rule(b, x, it->second, share);
			if (x->op == SKOP_SLICE && x->n && share.size() && share[0].p && share[0].p->op == SKOP_UPDATE_SLICE) placed.insert(share[0].p);
		}
		for (uint32_t k = 0; k < x->n && k < share.size(); k++) {
			if (!share[k].p) continue;
			bool dup = false;   /* (an operand given twice to a named operation: its gradient once, from the inner pass) */
			if (((SKOP_IS_NAMED(x->op) && x->op != SKOP_SCAN && !is_ctl(x->op)) || x->op == SKOP_EXTERNAL)) for (uint32_t j = 0; j < k; j++) if (x->in[j] == x->in[k]) dup = true;
			if (!dup) acc(x->in[k], share[k]);
		}
		if (!asked.count(x)) grads.erase(x);
	}
	std::vector<Ref> r;
	for (sk_expr *w : wrt) { settle(w); auto it = grads.find(w); r.push_back(it != grads.end() ? it->second : Ref()); }
	return r;
}

}   // namespace

bool grad_seeds(sk_context *ctx, const std::vector<std::pair<sk_expr *, sk_expr *>> &seeds, const std::vector<sk_expr *> &wrt, std::vector<sk_expr *> &out)
{
	out.assign(wrt.size(), nullptr);
	try {
		G b(ctx);
		std::vector<std::pair<sk_expr *, Ref>> sd;
		for (auto &s : seeds) sd.push_back({ s.first, Ref::borrow(s.second) });
		struct In { In() { backprop_depth++; } ~In() { backprop_depth--; } } in;   /* (the nodes made: sk_expr::grad) */
		std::vector<Ref> r = backprop(b, sd, wrt, {});
		for (size_t i = 0; i < wrt.size(); i++) { out[i] = r[i].p; r[i].p = nullptr; }
		return true;
	} catch (const Fail &f) {
		for (sk_expr *&e : out) if (e) { release(e); e = nullptr; }
		fail(f.st, "%s", f.msg.c_str());
		return false;
	}
}

}   // namespace sk

using namespace sk;
using namespace sk::bld;

extern "C" SK_API const char *sk_op_gradient(sk_context *ctx, sk_op_id op)
{
	(void)ctx;
	if (op < 0 || op >= OP_REGISTRY_COUNT) return "";
	if (op >= SKOP_COUNT) return "none (a constant)";
	if (op == SKOP_TOPK) return grad_contract(SKOP_TOPK_VALUES);
	return grad_contract(op);
}

extern "C" SK_API sk_status sk_grad(sk_context *ctx, sk_expr *y, sk_expr *seed, sk_expr *const *wrt, size_t n, sk_expr **out)
{
	if (!ctx || !y || (n && (!wrt || !out))) return fail(SK_E_INVALID_ARGUMENT, "sk_grad(): NULL argument");
	for (size_t i = 0; i < n; i++) out[i] = nullptr;
	if (y->t.dtype < 0) return fail(SK_E_TYPE, "grad(): the value differentiated has no known dtype yet (it reads an Input without one): declare the Input's dtype, new Input('x', DType::Float32), or fill it with a typed one");
	if (!is_diff(y->t.dtype)) return fail(SK_E_TYPE, "grad(): the value differentiated must be of a floating point dtype");
	for (size_t i = 0; i < n; i++) {
		if (!wrt[i]) return fail(SK_E_INVALID_ARGUMENT, "sk_grad(): NULL argument");
		int dt = wrt[i]->t.dtype;
		if (dt >= 0 && !is_diff(dt)) return fail(SK_E_TYPE, "grad(): no gradient with respect to a value of dtype %s (integer, Bool and block-quantised values have none)", dtname(dt));
	}
	try {
		G b(ctx);
		Ref root = Ref::borrow(y);
		Ref g0 = seed ? Ref::borrow(seed) : b.full(b.dims(root), 1.0, grad_dtype(y->t.dtype));
		std::vector<sk_expr *> w(wrt, wrt + n);
		struct In { In() { backprop_depth++; } ~In() { backprop_depth--; } } in;   /* (the nodes made: sk_expr::grad) */
		std::vector<Ref> r = backprop(b, { { y, g0 } }, w, {});
		for (size_t i = 0; i < n; i++) {
			Ref ri = r[i].p ? r[i] : b.full(b.dims(Ref::borrow(wrt[i])), 0.0, grad_dtype(wrt[i]->t.dtype < 0 ? SK_FLOAT32 : wrt[i]->t.dtype));
			out[i] = ri.p; ri.p = nullptr;
		}
		return SK_OK;
	} catch (const Fail &f) {
		for (size_t i = 0; i < n; i++) if (out[i]) { sk_expr_release(out[i]); out[i] = nullptr; }
		return fail(f.st, "%s", f.msg.c_str());
	}
}
