// SPDX-License-Identifier: MIT OR Apache-2.0
/* A smoke test of the C ABI: build an expression, run it on the reference backend, check the values, errors and the job API. */
#include "skein.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: CHECK(%s) failed: %s\n", __FILE__, __LINE__, #c, sk_last_error()->message); failures++; } } while (0)

typedef struct { DLManagedTensorVersioned m; int64_t shape[2], strides[2]; double data[6]; } host_t;
static int freed;
static void host_deleter(DLManagedTensorVersioned *m) { freed++; free(m->manager_ctx); }

static DLManagedTensorVersioned *tensor(int rows, int cols, double start)
{
	host_t *h = calloc(1, sizeof *h);
	h->m.version.major = DLPACK_MAJOR_VERSION;
	h->m.manager_ctx = h;
	h->m.deleter = host_deleter;
	h->shape[0] = rows; h->shape[1] = cols; h->strides[0] = cols; h->strides[1] = 1;
	for (int i = 0; i < rows * cols; i++) h->data[i] = start + i;
	h->m.dl_tensor.data = h->data;
	h->m.dl_tensor.device.device_type = kDLCPU;
	h->m.dl_tensor.ndim = 2;
	h->m.dl_tensor.dtype.code = kDLFloat; h->m.dl_tensor.dtype.bits = 64; h->m.dl_tensor.dtype.lanes = 1;
	h->m.dl_tensor.shape = h->shape;
	h->m.dl_tensor.strides = h->strides;
	return &h->m;
}

int main(void)
{
	sk_context *ctx;
	sk_expr *x, *w, *y, *s;
	sk_op_id add = -1, matmul = -1, sum = -1;   /* (set: clang warns that they are read uninitialised when a lookup fails) */
	sk_dim dims[2] = { { -1, NULL, "batch" }, { 3, NULL, NULL } };
	sk_graph *g;
	sk_named_expr outs[2];

	CHECK(sk_context_create(NULL, &ctx) == SK_OK);
	CHECK(sk_input(ctx, "x", SK_FLOAT64, 2, dims, &x) == SK_OK);
	CHECK(sk_constant(ctx, tensor(3, 2, 1), &w) == SK_OK);
	CHECK(sk_op_lookup(ctx, "add", &add) == SK_OK && sk_op_lookup(ctx, "matmul", &matmul) == SK_OK && sk_op_lookup(ctx, "sum", &sum) == SK_OK);
	{
		sk_operand ops[2] = { { SK_OPERAND_EXPR, { .expr = x } }, { SK_OPERAND_EXPR, { .expr = w } } };
		CHECK(sk_apply(ctx, matmul, ops, 2, NULL, 0, &y, 1) == SK_OK);
	}
	{
		sk_operand ops[2] = { { SK_OPERAND_EXPR, { .expr = y } }, { SK_OPERAND_INT, { .i = 1 } } };
		sk_expr *y1;
		CHECK(sk_apply(ctx, add, ops, 2, NULL, 0, &y1, 1) == SK_OK);
		sk_expr_release(y);
		y = y1;
	}
	{
		sk_attr a[1];
		sk_operand ops[1] = { { SK_OPERAND_EXPR, { .expr = y } } };
		a[0].name = "keepdims"; a[0].kind = SK_ATTR_BOOL; a[0].u.b = false;
		CHECK(sk_apply(ctx, sum, ops, 1, a, 1, &s, 1) == SK_OK);
	}
	{   /* a dtype error is reported when building */
		sk_operand ops[2] = { { SK_OPERAND_EXPR, { .expr = x } }, { SK_OPERAND_BOOL, { .b = true } } };
		sk_expr *bad;
		sk_op_id bw;
		sk_op_lookup(ctx, "bitwise_and", &bw);
		CHECK(sk_apply(ctx, bw, ops, 2, NULL, 0, &bad, 1) == SK_E_TYPE);
	}
	outs[0].name = "y"; outs[0].expr = y;
	outs[1].name = "s"; outs[1].expr = s;
	CHECK(sk_graph_create(ctx, outs, 2, NULL, 0, &g) == SK_OK);
	{
		DLManagedTensorVersioned *xt = tensor(2, 3, 0), *res[2] = { NULL, NULL };
		sk_binding b = { "x", { SK_OPERAND_TENSOR, { .tensor = xt } } };
		/* x = [[0,1,2],[3,4,5]], w = [[1,2],[3,4],[5,6]]: x@w = [[13,16],[40,52]], +1 = [[14,17],[41,53]], sum = 125 */
		CHECK(sk_run_sync(g, &b, 1, NULL, res, 2) == SK_OK);
		if (res[0] && res[1]) {
			const double *y0 = (const double *)res[0]->dl_tensor.data, *s0 = (const double *)res[1]->dl_tensor.data;
			CHECK(res[0]->dl_tensor.ndim == 2 && res[0]->dl_tensor.shape[0] == 2 && res[0]->dl_tensor.shape[1] == 2);
			CHECK(y0[0] == 14 && y0[1] == 17 && y0[2] == 41 && y0[3] == 53);
			CHECK(res[1]->dl_tensor.ndim == 0 && s0[0] == 125);
			res[0]->deleter(res[0]);
			res[1]->deleter(res[1]);
		}
		{   /* a destination for y only: s comes back as a result, y is written into its destination (round 74: sk_run_sync left the results
			 * unset when any output had a destination) */
			DLManagedTensorVersioned *yd = tensor(2, 2, 0), *into[2] = { yd, NULL };
			const char *names[2] = { "y", "s" };
			sk_run_options o = { sizeof o, names, 2, into, 2, -1 };
			res[0] = res[1] = NULL;
			CHECK(sk_run_sync(g, &b, 1, &o, res, 2) == SK_OK);
			CHECK(res[0] == NULL && res[1] != NULL);
			if (res[1]) { CHECK(((const double *)res[1]->dl_tensor.data)[0] == 125); res[1]->deleter(res[1]); }
			const double *yv = (const double *)yd->dl_tensor.data;
			CHECK(yv[0] == 14 && yv[1] == 17 && yv[2] == 41 && yv[3] == 53);
			yd->deleter(yd);
		}
		{   /* missing input */
			CHECK(sk_run_sync(g, NULL, 0, NULL, res, 2) == SK_E_VALUE);
			CHECK(strstr(sk_last_error()->message, "Missing input 'x'") != NULL);
		}
		xt->deleter(xt);
	}
	sk_graph_release(g);
	sk_expr_release(x);
	sk_expr_release(y);
	sk_expr_release(s);
	sk_expr_release(w);
	CHECK(freed == 3);
	sk_context_release(ctx);
	if (failures) { fprintf(stderr, "%d failures\n", failures); return 1; }
	printf("smoke: ok\n");
	return 0;
}
