// SPDX-License-Identifier: MIT OR Apache-2.0
/* (compiler 4) A plan begun on a host-made weight another plan holds, whose holder is freed before the plan is finished: the weight is still
 * the plan's. The ggml plugin makes some weights on the host (a joined product's, a dequantised or widened one) and a plan compiled later
 * maps the one an earlier plan placed (have_weight(): no bytes made again). A plan relying on it was not counted among its readers, so when
 * the last plan that read it went between the new plan's compile_begin and compile_finish (a model placed again: its old plan freed after the
 * new stages were begun), the weight was placed with no bytes: skein-std's ProjectTest step 8 generated other tokens from a joined gate and up
 * product of uninitialised memory.
 * Here on the first ggml device outside host memory (the plugin joins products there; skipped, exit 77, without one): two Float32 products of
 * one activation (joined into one product of a host-made weight), plan A compiled, plan B begun, A freed, B finished and run against the
 * products computed here */
#include "core.h"
#include "graph.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int bad = 0;
#define CHECK(c, what) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", what); bad = 1; } } while (0)

static void no_delete(DLManagedTensorVersioned *) {}
static DLManagedTensorVersioned host(std::vector<float> &v, int64_t *shape)
{
	DLManagedTensorVersioned t;
	memset(&t, 0, sizeof t);
	t.version.major = DLPACK_MAJOR_VERSION; t.version.minor = DLPACK_MINOR_VERSION; t.deleter = no_delete;
	t.dl_tensor.data = v.data(); t.dl_tensor.device.device_type = kDLCPU; t.dl_tensor.ndim = 2; t.dl_tensor.shape = shape;
	t.dl_tensor.dtype.code = kDLFloat; t.dl_tensor.dtype.bits = 32; t.dl_tensor.dtype.lanes = 1;
	return t;
}

int main()
{
	sk_context *ctx = nullptr;
	if (sk_context_create(nullptr, &ctx) != SK_OK) { fprintf(stderr, "FAIL context\n"); return 1; }
	sk::BackendRec *be = sk::backend_find("ggml");
	const sk_backend_device *ds = nullptr;
	size_t nd = 0;
	std::string dev;
	if (be && be->b.devices && be->b.devices(be->b.state, &ds, &nd) == SK_OK)
		for (size_t i = 0; i < nd && dev.empty(); i++) if (!ds[i].host_accessible && ds[i].name && strncmp(ds[i].name, "ggml-rpc", 8)) dev = ds[i].name;
	if (dev.empty() || !be->b.compile_begin || !be->b.compile_finish) { printf("no ggml device outside host memory (or no compile_begin): skipped\n"); sk_context_release(ctx); return 77; }

	const int64_t R = 3, K = 64, N1 = 96, N2 = 160;
	std::vector<float> x((size_t)(R * K)), w1((size_t)(N1 * K)), w2((size_t)(N2 * K));
	for (size_t i = 0; i < x.size(); i++) x[i] = (float)((int)(i * 7 % 13) - 6) / 8;
	for (size_t i = 0; i < w1.size(); i++) w1[i] = (float)((int)(i * 5 % 11) - 5) / 16;
	for (size_t i = 0; i < w2.size(); i++) w2[i] = (float)((int)(i * 3 % 17) - 8) / 32;
	int64_t sx[2] = { R, K }, s1[2] = { N1, K }, s2[2] = { N2, K }, so1[2] = { R, N1 }, so2[2] = { R, N2 };
	/* x [R, K]; W1 [N1, K], W2 [N2, K]; x @ W1^T, x @ W2^T */
	const int64_t dx[2] = { R, K }, d1[2] = { N1, K }, d2[2] = { N2, K }, dt1[2] = { K, N1 }, dt2[2] = { K, N2 }, dm1[2] = { R, N1 }, dm2[2] = { R, N2 };
	const int64_t perm[2] = { 1, 0 };
	const int32_t o3[1] = { 1 }, o4[1] = { 2 }, o5[2] = { 0, 3 }, o6[2] = { 0, 4 };
	sk_step st[7] = {};
	auto shape = [](sk_step &s, const int64_t *d) { s.dtype = SK_FLOAT32; s.ndim = 2; s.dims = d; };
	st[0].kind = SK_STEP_INPUT; st[0].op = SKOP_INPUT; st[0].index = 0; shape(st[0], dx);
	st[1].kind = SK_STEP_PARAM; st[1].index = 0; shape(st[1], d1);
	st[2].kind = SK_STEP_PARAM; st[2].index = 1; shape(st[2], d2);
	st[3].kind = SK_STEP_OP; st[3].op = SKOP_PERMUTE_DIMS; shape(st[3], dt1); st[3].operands = o3; st[3].noperands = 1; st[3].iv = perm; st[3].niv = 2;
	st[4].kind = SK_STEP_OP; st[4].op = SKOP_PERMUTE_DIMS; shape(st[4], dt2); st[4].operands = o4; st[4].noperands = 1; st[4].iv = perm; st[4].niv = 2;
	st[5].kind = SK_STEP_OP; st[5].op = SKOP_MATMUL; shape(st[5], dm1); st[5].operands = o5; st[5].noperands = 2;
	st[6].kind = SK_STEP_OP; st[6].op = SKOP_MATMUL; shape(st[6], dm2); st[6].operands = o6; st[6].noperands = 2;
	DLManagedTensorVersioned tw1 = host(w1, s1), tw2 = host(w2, s2), tx = host(x, sx);
	const DLManagedTensorVersioned *params[2] = { &tw1, &tw2 };
	const int32_t outs[2] = { 5, 6 };
	sk_program p = {};
	p.nsteps = 7; p.steps = st; p.nparams = 2; p.params = params; p.ninputs = 1; p.noutputs = 2; p.outputs = outs;
	p.matmul_precision = SK_PRECISION_HIGHEST; p.device = dev.c_str();
	std::string opt = "device=\"" + dev + "\"";
	const char *opts[1] = { opt.c_str() };

	void *a = nullptr, *b = nullptr;
	CHECK(be->b.compile(be->b.state, &p, opts, 1, &a) == SK_OK && a, "plan A compiles");
	CHECK(be->b.compile_begin(be->b.state, &p, opts, 1, &b) == SK_OK && b, "plan B is begun");
	if (a) be->b.free_plan(be->b.state, a);   /* (the weight's only reader goes while B is begun) */
	CHECK(b && be->b.compile_finish(be->b.state, b) == SK_OK, "plan B is finished");
	if (b && !bad) {
		std::vector<float> y1((size_t)(R * N1), NAN), y2((size_t)(R * N2), NAN);
		DLManagedTensorVersioned ty1 = host(y1, so1), ty2 = host(y2, so2);
		const DLManagedTensorVersioned *ins[1] = { &tx };
		DLManagedTensorVersioned *res[2] = { &ty1, &ty2 };
		CHECK(be->b.run(be->b.state, b, params, ins, nullptr, res) == SK_OK, "plan B runs");
		double worst = 0;
		auto cmp = [&](const std::vector<float> &w, const std::vector<float> &y, int64_t N) {
			for (int64_t r = 0; r < R; r++) for (int64_t n = 0; n < N; n++) {
				double s = 0;
				for (int64_t k = 0; k < K; k++) s += (double)x[(size_t)(r * K + k)] * w[(size_t)(n * K + k)];
				double d = std::fabs(s - y[(size_t)(r * N + n)]);
				if (!(d <= worst)) worst = std::isnan(d) ? INFINITY : d;
			}
		};
		cmp(w1, y1, N1);
		cmp(w2, y2, N2);
		char what[160];
		snprintf(what, sizeof what, "plan B's products are x @ W^T (the largest difference %g)", worst);
		CHECK(worst < 1e-3, what);
		std::vector<char> info(1 << 16);
		if (be->b.plan_info) { be->b.plan_info(be->b.state, b, info.data(), info.size()); CHECK(strstr(info.data(), "\"joined_products\":2"), "the two products are joined (the weight is host-made)"); }
	}
	if (b) be->b.free_plan(be->b.state, b);
	sk_context_release(ctx);
	if (!bad) printf("shared_weight_begun on %s: ok\n", dev.c_str());
	return bad;
}
