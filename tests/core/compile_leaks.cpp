// SPDX-License-Identifier: MIT OR Apache-2.0
// (compiler 4) fusion at a run's sizes, again and again (a server compiles a graph for batch after batch), leaves nothing behind once its
// results are released: a group whose outputs have other rows (a member read transposed by a product) is formed without that view, and the
// group's results made for the first try were leaked with it (kgen::fuse's retry, LSan in the skein-std suite: whole cloned trees a compile).
// Under LeakSanitizer (an ASan build's ctest) no leak names skein code; its own check: a kernel formed (the path under test ran).
#include "graph.h"
#include "kernel.h"
#include <cstdio>
#include <cstdlib>
#include <functional>

static int bad;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); bad++; } } while (0)

static sk_expr *op(sk_context *ctx, const char *name, sk_expr *a, sk_expr *b, const sk_attr *at = nullptr, size_t nat = 0)
{
	sk_op_id id = -1;
	sk_expr *y = nullptr;
	CHECK(sk_op_lookup(ctx, name, &id) == SK_OK);
	sk_operand ops[2] = { { SK_OPERAND_EXPR, { .expr = a } }, { SK_OPERAND_EXPR, { .expr = b } } };
	CHECK(sk_apply(ctx, id, ops, b ? 2 : 1, at, nat, &y, 1) == SK_OK);
	return y;
}

int main(int argc, char **argv)
{
	const int N = argc > 1 ? atoi(argv[1]) : 8;
	sk_context *ctx;
	CHECK(sk_context_create(nullptr, &ctx) == SK_OK);
	size_t fused = 0;
	for (int k = 0; k < N; k++) {
		sk_dim dims[2] = { { -1, nullptr, "batch" }, { 64, nullptr, nullptr } };
		sk_expr *x, *w;
		CHECK(sk_input(ctx, "x", SK_FLOAT32, 2, dims, &x) == SK_OK);
		CHECK(sk_input(ctx, "w", SK_FLOAT32, 2, dims, &w) == SK_OK);
		int64_t ax[1] = { 1 }, perm[2] = { 1, 0 };
		sk_attr at[2], pa[1];
		at[0].name = "axes"; at[0].kind = SK_ATTR_INTS; at[0].u.ints.data = ax; at[0].u.ints.count = 1;
		at[1].name = "keepdims"; at[1].kind = SK_ATTR_BOOL; at[1].u.b = true;
		pa[0].name = "axes"; pa[0].kind = SK_ATTR_INTS; pa[0].u.ints.data = perm; pa[0].u.ints.count = 2;
		// softmax(x * w + x) over the rows, and a product of (x * w + x) transposed with x
		sk_expr *m = op(ctx, "mul", x, w), *a = op(ctx, "add", m, x), *e = op(ctx, "exp", a, nullptr), *s = op(ctx, "sum", e, nullptr, at, 2), *y = op(ctx, "div", e, s);
		sk_expr *t = op(ctx, "permute", a, nullptr, pa, 1), *p = op(ctx, "matmul", t, x);
		// the sizes of a run of 3 + k rows: every node's dimensions, the batch known
		std::map<const sk_expr *, std::vector<int64_t>> sizes;
		std::function<void(const sk_expr *)> walk = [&](const sk_expr *z) {
			if (sizes.count(z)) return;
			std::vector<int64_t> d(z->t.dims, z->t.dims + (z->t.ndim > 0 ? z->t.ndim : 0));
			for (int64_t &v : d) if (v < 0) v = 3 + k;
			sizes[z] = d;
			for (uint32_t i = 0; i < z->n; i++) walk(z->in[i]);
		};
		walk(y); walk(p);
		std::map<const sk_expr *, sk_expr *> replace;
		std::vector<std::string> notes;
		sk::kgen::fuse(ctx, { y, p }, replace, notes, &sizes);
		fused += replace.size();
		for (auto &r : replace) sk_expr_release(r.second);
		sk_expr *all[] = { x, w, m, a, e, s, y, t, p };
		for (sk_expr *z : all) sk_expr_release(z);
	}
	CHECK(fused > 0);   // (the group formed: the path under test ran)
	sk_context_release(ctx);
	if (!bad) printf("compile_leaks ok (%zu results of kernels)\n", fused);
	return bad ? 1 : 0;
}
