// SPDX-License-Identifier: MIT OR Apache-2.0
/* A plan shared by two graphs of one structure (a backend that does not bake the captured tensors, the reference: the plan cache keeps a small plan
 * after its graph is gone) reads the captured tensors of the graph that runs, never those of the graph that made it. Graph A captures a tensor
 * whose DLPack struct and data are alone on a page that A's deleter makes unreadable; A runs in a project (whose runs count each plan's
 * memory: rows_of()), is released, and graph B of the same structure with its own tensor runs, reports its stats and its memory. A read of A's
 * tensor through the shared plan (c->prog->params: 4af52930, a read of freed memory ASan found in the split tests) faults without ASan too. */
#include "skein.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: CHECK(%s) failed: %s\n", __FILE__, __LINE__, #c, sk_last_error()->message); failures++; } } while (0)

typedef struct { DLManagedTensorVersioned m; int64_t shape[1]; float data[4]; } own_t;
static long page;
static void poison(DLManagedTensorVersioned *m) { mprotect(m->manager_ctx, (size_t)page, PROT_NONE); }   /* (the struct and its data unreadable from now on) */
static void plain(DLManagedTensorVersioned *m) { free(m->manager_ctx); }

static DLManagedTensorVersioned *tensor(float v, int poisoned)
{
	own_t *h = poisoned ? mmap(NULL, (size_t)page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : calloc(1, sizeof *h);
	memset(h, 0, sizeof *h);
	h->m.version.major = DLPACK_MAJOR_VERSION;
	h->m.manager_ctx = h;
	h->m.deleter = poisoned ? poison : plain;
	h->shape[0] = 4;
	for (int i = 0; i < 4; i++) h->data[i] = v;
	h->m.dl_tensor.data = h->data;
	h->m.dl_tensor.device.device_type = kDLCPU;
	h->m.dl_tensor.ndim = 1;
	h->m.dl_tensor.dtype.code = kDLFloat; h->m.dl_tensor.dtype.bits = 32; h->m.dl_tensor.dtype.lanes = 1;
	h->m.dl_tensor.shape = h->shape;
	return &h->m;
}

/* x + w in project p, run once with x = 1: w + 1 */
static float run_once(sk_context *ctx, sk_project *p, sk_op_id add, float wv, int poisoned)
{
	sk_dim dims[1] = { { 4, NULL, NULL } };
	sk_expr *x, *w, *y;
	sk_graph *g, *pg;
	float got = -1;
	CHECK(sk_input(ctx, "x", SK_FLOAT32, 1, dims, &x) == SK_OK);
	CHECK(sk_constant(ctx, tensor(wv, poisoned), &w) == SK_OK);
	sk_operand ops[2] = { { SK_OPERAND_EXPR, { .expr = x } }, { SK_OPERAND_EXPR, { .expr = w } } };
	CHECK(sk_apply(ctx, add, ops, 2, NULL, 0, &y, 1) == SK_OK);
	sk_named_expr out = { "y", y };
	CHECK(sk_graph_create(ctx, &out, 1, NULL, 0, &g) == SK_OK);
	CHECK(sk_project_graph(p, g, &pg) == SK_OK);
	DLManagedTensorVersioned *xt = tensor(1, 0), *res[1] = { NULL };
	sk_binding b = { "x", { SK_OPERAND_TENSOR, { .tensor = xt } } };
	CHECK(sk_run_sync(pg, &b, 1, NULL, res, 1) == SK_OK);
	if (res[0]) { got = ((const float *)res[0]->dl_tensor.data)[3]; if (res[0]->deleter) res[0]->deleter(res[0]); }
	char *js = NULL;
	CHECK(sk_graph_stats(pg, &js) == SK_OK);
	sk_free_string(js);
	js = NULL;
	CHECK(sk_graph_memory(pg, &js) == SK_OK);
	sk_free_string(js);
	xt->deleter(xt);
	sk_graph_release(pg);
	sk_graph_release(g);
	sk_expr_release(y);
	sk_expr_release(w);
	sk_expr_release(x);
	return got;
}

int main(void)
{
	sk_context *ctx;
	sk_project *p;
	sk_op_id add = -1;
	page = sysconf(_SC_PAGESIZE);
	CHECK(sk_context_create(NULL, &ctx) == SK_OK);
	CHECK(sk_project_create(&p) == SK_OK);
	CHECK(sk_op_lookup(ctx, "add", &add) == SK_OK);
	CHECK(run_once(ctx, p, add, 2, 1) == 3);   /* graph A: its tensor unreadable once A is gone */
	CHECK(run_once(ctx, p, add, 5, 0) == 6);   /* graph B: the plan A made, with B's tensor */
	sk_project_release(p);
	sk_context_release(ctx);
	if (!failures) puts("shared_plan_params ok");
	return failures ? 1 : 0;
}
