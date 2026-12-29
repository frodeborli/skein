// SPDX-License-Identifier: MIT OR Apache-2.0
// (residency) which host tensor is which: the ledger counts a tensor's runs by the identity its caller gave it (manager_ctx of a borrowed DLPack tensor), not by its
// address. Memory is freed and its address handed out again; a serving loop that makes a tensor per call has "the same tensor" there every run.
// (a) the same address under a different identity each run is never promoted; (b) the same identity run after run is; (c) a tensor without an identity never is;
// (d) an identity forgotten (its owner freed the memory) starts again; (e) a new tensor at a freed one's address inherits none of its back-off.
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
	// one run of the plan with a tensor of this identity at the one address; whether libskein hands it out for promotion
	auto run = [&](uint64_t identity) {
		DLManagedTensorVersioned t = tensor_with(identity);
		const DLManagedTensorVersioned *ins[1] = { &t };
		sk::residency_note({ ctx, g, &plan, 0, dev, "test:cuda:0" }, ins, 1, nullptr, 0);
		sk_residency r;
		return sk_residency_take(ctx, ins, 1, &r) == 1;
	};
	for (uint64_t k = 1; k <= 8; k++) CHECK(!run(k));          // (a) a new identity every run, at the same address
	CHECK(!run(100));                                           // (b) the first run of an identity: nothing yet
	CHECK(run(100));                                            //     the second: promoted
	for (int k = 0; k < 6; k++) CHECK(!run(0));                 // (c) no identity: never
	CHECK(!run(200) && run(200));                               // (b) again, another identity
	CHECK(!run(300));
	sk_residency_forget(300);                                   // (d) the owner freed it, and the next owner of the address has the same number by mistake or not:
	CHECK(!run(300));                                           //     its first run is a first run
	CHECK(run(300));
	{   // (e) a tensor that was taken back to the host (declined 3 times: its next offers 8 runs off) and freed; a new tensor at its address, another identity,
	    //     starts with nothing of it: no streak and no back-off (compiler round 4: marks and streaks die with their tensor; residency_giveback_address.phpt)
		DLManagedTensorVersioned t = tensor_with(500);
		sk_residency_declined(&t, 3);
		sk_residency_forget(500);
		int offered = 0;
		for (int k = 0; k < 4; k++) offered += run(501);
		int fresh = 0;
		for (int k = 0; k < 4; k++) fresh += run(600);
		CHECK(offered == 1 && fresh == 1);                      //     offered at its second run, as a new tensor never seen (declined, it would wait 8 runs)
	}
	sk_graph_release(g);
	sk_expr_release(x);
	sk_context_release(ctx);
	if (!bad) puts("residency_identity ok");
	return bad ? 1 : 0;
}
