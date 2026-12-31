// SPDX-License-Identifier: MIT OR Apache-2.0
/* DecompMemoScope (core/src/core.h; compiler 4): inside one, a gradient operation is decomposed by autodiff once for its operation, attributes
 * and operand types, and given again with the operands in place. A fusion pass decomposes the same rms_norm_grad at every try of a group, a part
 * and a split: Qwen3-0.6B's first step spent 0.2 s of its 0.64 s of group formation in 73 of them. Counted here by the nodes made: the second
 * decomposition of a node in the scope makes fewer than half the first's (only the copy); outside a scope, as many. The values are checked by
 * the fusion tests (the kernels against the reference) */
#include "core.h"
#include <cstdio>

static int bad = 0;
#define CHECK(c, what) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", what); bad = 1; } } while (0)

static uint64_t made_by(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, bool *ok)
{
	uint64_t s0 = sk::expr_serial_now();
	std::vector<sk_expr *> outs;
	*ok = sk::decompose_named(ctx, x, ops, outs) && outs.size() == 2 && outs[0] && outs[1];
	for (sk_expr *o : outs) if (o) sk_expr_release(o);
	return sk::expr_serial_now() - s0;
}

int main()
{
	sk_context *ctx = nullptr;
	if (sk_context_create(nullptr, &ctx) != SK_OK) { fprintf(stderr, "FAIL context\n"); return 1; }
	sk_dim d2[2] = { { 64, nullptr, nullptr }, { 256, nullptr, nullptr } }, d1[1] = { { 256, nullptr, nullptr } };
	sk_expr *dy = nullptr, *x = nullptr, *w = nullptr;
	sk_input(ctx, "dy", SK_FLOAT32, 2, d2, &dy);
	sk_input(ctx, "x", SK_FLOAT32, 2, d2, &x);
	sk_input(ctx, "w", SK_FLOAT32, 1, d1, &w);
	sk_op_id op;
	sk_operand o3[3];
	sk_expr *in3[3] = { dy, x, w }, *res[2] = { nullptr, nullptr };
	for (int j = 0; j < 3; j++) { o3[j] = {}; o3[j].kind = SK_OPERAND_EXPR; o3[j].u.expr = in3[j]; }
	if (sk_op_lookup(ctx, "rms_norm_grad", &op) != SK_OK || sk_apply(ctx, op, o3, 3, nullptr, 0, res, 2) != SK_OK || !res[0]) { fprintf(stderr, "FAIL rms_norm_grad: %s\n", sk_last_error()->message); return 1; }
	const sk_expr *g = res[0]->in[0];   /* (the operation; its results project it) */
	std::vector<sk_expr *> ops = { dy, x, w };
	bool ok1 = false, ok2 = false;
	uint64_t plain1 = made_by(ctx, g, ops, &ok1), plain2 = made_by(ctx, g, ops, &ok2);
	CHECK(ok1 && ok2, "decomposed outside a scope");
	CHECK(plain2 == plain1, "outside a scope: as many nodes again");
	{
		sk::DecompMemoScope scope;
		uint64_t first = made_by(ctx, g, ops, &ok1), again = made_by(ctx, g, ops, &ok2);
		CHECK(ok1 && ok2, "decomposed in a scope");
		CHECK(again * 2 < first, "in a scope: the second makes fewer than half the first's nodes");
		if (getenv("SKEIN_TEST_VERBOSE")) printf("  (nodes: %llu outside, %llu and %llu in the scope)\n", (unsigned long long)plain1, (unsigned long long)first, (unsigned long long)again);
	}
	sk_expr_release(res[0]); sk_expr_release(res[1]);
	sk_expr_release(dy); sk_expr_release(x); sk_expr_release(w);
	sk_context_release(ctx);
	if (!bad) printf("ok\n");
	return bad;
}
