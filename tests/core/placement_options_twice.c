// SPDX-License-Identifier: MIT OR Apache-2.0
/* A placed graph whose placement options name a key twice: sk_graph_with_backend() takes the spec's options as given and adds the spec's
 * devices as an option of their own, so "devices" given in both (and any option given twice) reaches the placement's compile twice. The
 * later one counts and the earlier parsed value is freed: it leaked at every compile of such a graph (under LeakSanitizer, tools/asan.sh's
 * build or liblsan: no leak names skein code). */
#include "skein.h"
#include <stdio.h>
#include <stdlib.h>

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: CHECK(%s) failed: %s\n", __FILE__, __LINE__, #c, sk_last_error()->message); failures++; } } while (0)

typedef struct { DLManagedTensorVersioned m; int64_t shape[1]; float data[8]; } host_t;
static void host_deleter(DLManagedTensorVersioned *m) { free(m->manager_ctx); }
static DLManagedTensorVersioned *tensor(void)
{
	host_t *h = calloc(1, sizeof *h);
	h->m.version.major = DLPACK_MAJOR_VERSION;
	h->m.manager_ctx = h;
	h->m.deleter = host_deleter;
	h->shape[0] = 8;
	for (int i = 0; i < 8; i++) h->data[i] = (float)i;
	h->m.dl_tensor.data = h->data;
	h->m.dl_tensor.device.device_type = kDLCPU;
	h->m.dl_tensor.ndim = 1;
	h->m.dl_tensor.dtype.code = kDLFloat; h->m.dl_tensor.dtype.bits = 32; h->m.dl_tensor.dtype.lanes = 1;
	h->m.dl_tensor.shape = h->shape;
	return &h->m;
}

int main(void)
{
	sk_context *ctx;
	sk_op_id add = -1;
	CHECK(sk_context_create(NULL, &ctx) == SK_OK);
	CHECK(sk_op_lookup(ctx, "add", &add) == SK_OK);
	for (int k = 0; k < 4; k++) {
		sk_dim dims[1] = { { 8, NULL, NULL } };
		sk_expr *x, *y;
		CHECK(sk_input(ctx, "x", SK_FLOAT32, 1, dims, &x) == SK_OK);
		sk_operand ops[2] = { { SK_OPERAND_EXPR, { .expr = x } }, { SK_OPERAND_EXPR, { .expr = x } } };
		CHECK(sk_apply(ctx, add, ops, 2, NULL, 0, &y, 1) == SK_OK);
		sk_named_expr out = { "y", y };
		sk_graph *g0, *g;
		CHECK(sk_graph_create(ctx, &out, 1, NULL, 0, &g0) == SK_OK);
		const char *devs[1] = { "reference:cpu" };
		const char *opts[3] = { "devices=[\"reference:cpu\"]", "keep_apart=false", "keep_apart=true" };   /* (devices here and in the spec's devices) */
		sk_backend_spec spec = { sizeof spec, NULL, devs, 1, NULL, opts, 3 };
		CHECK(sk_graph_with_backend(g0, &spec, &g) == SK_OK);
		DLManagedTensorVersioned *xt = tensor(), *res[1] = { NULL };
		sk_binding b = { "x", { SK_OPERAND_TENSOR, { .tensor = xt } } };
		CHECK(sk_run_sync(g, &b, 1, NULL, res, 1) == SK_OK);
		if (res[0]) { CHECK(((const float *)res[0]->dl_tensor.data)[7] == 14.0f); if (res[0]->deleter) res[0]->deleter(res[0]); }
		xt->deleter(xt);
		sk_graph_release(g);
		sk_graph_release(g0);
		sk_expr_release(y);
		sk_expr_release(x);
	}
	sk_context_release(ctx);
	sk_shutdown();
	if (!failures) puts("placement_options_twice ok");
	return failures ? 1 : 0;
}
