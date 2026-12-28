// SPDX-License-Identifier: MIT OR Apache-2.0
// (residency) a host tensor that was offered and not made resident (no room under the budget, held by an expression, the copy failed) is not offered in
// every run after: the owner's work for it (a copy up, the budget's ask) would be paid in every run for nothing (the c2 slowdown, 25 ms a step). It is
// offered again after 2, 4, 8 ... runs, so that room freed later is used.
#include "graph.h"
#include <cstdio>
#include <cstdlib>

static int bad;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); bad++; } } while (0)

static float mem[1024];   // the one address every "new" tensor gets

static DLManagedTensorVersioned tensor_with(uint64_t identity)
{
	static int64_t shape[1] = { 1024 };
	DLManagedTensorVersioned t = {};
	t.version.major = DLPACK_MAJOR_VERSION;
	t.version.minor = DLPACK_MINOR_VERSION;
	t.manager_ctx = (void *)(uintptr_t)identity;
	t.dl_tensor.data = mem;
	t.dl_tensor.device = DLDevice{ kDLCPU, 0 };
	t.dl_tensor.ndim = 1;
	t.dl_tensor.dtype = DLDataType{ kDLFloat, 32, 1 };
	t.dl_tensor.shape = shape;
	return t;
}

int main()
{
	sk_context *ctx;
	sk_expr *x;
	sk_graph *g;
	sk_dim dims[1] = { { 1024, NULL, NULL } };
	sk_named_expr out;
	CHECK(sk_context_create(NULL, &ctx) == SK_OK);
	CHECK(sk_input(ctx, "x", SK_FLOAT32, 1, dims, &x) == SK_OK);
	out.name = "x"; out.expr = x;
	CHECK(sk_graph_create(ctx, &out, 1, NULL, 0, &g) == SK_OK);
	int plan;
	DLDevice dev{ kDLCUDA, 0 };
	DLManagedTensorVersioned t = tensor_with(7);   // the same tensor in every run, which its owner never makes resident
	const DLManagedTensorVersioned *ins[1] = { &t };
	int offered = 0, first = 0, second = 0;
	for (int run = 1; run <= 40; run++) {
		sk::residency_note({ ctx, g, &plan, (uint64_t)run, dev, "test:cuda:0" }, ins, 1, nullptr, 0);
		sk_residency r;
		if (sk_residency_take(ctx, ins, 1, &r) == 1) { offered++; if (!first) first = run; else if (!second) second = run; }
	}
	CHECK(first == 2);               // (offered at the second run, as a tensor read twice in a row)
	CHECK(second > first + 1);       // (not in the run after: backed off)
	CHECK(offered >= 3 && offered <= 8);   // (but offered again: 40 runs, and not 39 offers)
	sk_graph_release(g);
	sk_expr_release(x);
	sk_context_release(ctx);
	if (!bad) puts("residency_backoff ok");
	return bad ? 1 : 0;
}
