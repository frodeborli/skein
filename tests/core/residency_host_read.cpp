// SPDX-License-Identifier: MIT OR Apache-2.0
// (residency) a host tensor a run on the CPU read stays in host memory: it is never offered to its owner, however often a run on a device reads it (a
// tensor-parallel run over a GPU and the CPU reads one input; its CPU stage failed once the tensor was made resident on the GPU).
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
	DLManagedTensorVersioned t = tensor_with(7), u = tensor_with(8);
	u.dl_tensor.data = mem + 512;
	const DLManagedTensorVersioned *ins[1] = { &t }, *other[1] = { &u };
	const DLManagedTensorVersioned *both[2] = { &t, &u };
	sk::residency_host_read(ins, 1);   // (a run on the CPU read t)
	int offered = 0, offered_other = 0;
	for (int run = 1; run <= 40; run++) {
		sk::residency_note({ ctx, g, &plan, (uint64_t)run, dev, "test:cuda:0" }, both, 2, nullptr, 0);
		sk_residency r;
		if (sk_residency_take(ctx, ins, 1, &r) == 1) offered++;
		if (sk_residency_take(ctx, other, 1, &r) == 1) offered_other++;
	}
	CHECK(offered == 0);         // (t: never)
	CHECK(offered_other >= 3);   // (u, read by the device only: offered as before)
	sk_graph_release(g);
	sk_expr_release(x);
	sk_context_release(ctx);
	if (!bad) puts("residency_host_read ok");
	return bad ? 1 : 0;
}
