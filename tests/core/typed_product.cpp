// SPDX-License-Identifier: MIT OR Apache-2.0
/* A product with a result dtype of its own (matmul's iv[1]; compiler 4): libskein's compute-dtypes pass writes one where the ggml plugin declares
 * a Float32 product at 'medium' as BFloat16 copies of its operands (Float32 sums, a Float32 result). Internal, never in the PHP API or SkeinLang.
 * Here: built, it has that dtype, and a result narrower than its operands is refused; a backend that does not declare compute dtypes refuses a
 * program holding one with an error naming the step, as the reference backend does (a constant part it folds, a plan made again on it), never
 * computing it in its operands' dtype */
#include "core.h"
#include "graph.h"
#include <cstdio>
#include <cstring>

static int bad = 0;
#define CHECK(c, what) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", what); bad = 1; } } while (0)

static uint32_t fake_dtypes(void *, const sk_program *, int32_t *) { return 0; }

int main()
{
	sk_context *ctx = nullptr;
	if (sk_context_create(nullptr, &ctx) != SK_OK) { fprintf(stderr, "FAIL context\n"); return 1; }
	sk_dim da[2] = { { 64, nullptr, nullptr }, { 128, nullptr, nullptr } }, db[2] = { { 128, nullptr, nullptr }, { 32, nullptr, nullptr } };
	sk_expr *a = nullptr, *b = nullptr;
	sk_input(ctx, "a", SK_BFLOAT16, 2, da, &a);
	sk_input(ctx, "b", SK_BFLOAT16, 2, db, &b);
	sk::Operand o[2]; o[0].e = a; o[1].e = b;
	const int64_t wide[2] = { 0, SK_FLOAT32 };
	sk_expr *m = sk::build(ctx, SKOP_MATMUL, o, 2, wide, 2, 0, -1);
	CHECK(m && m->t.dtype == SK_FLOAT32, "a product of BFloat16 operands with a Float32 result is Float32");
	sk_expr *plain = sk::build(ctx, SKOP_MATMUL, o, 2, nullptr, 0, 0, -1);
	CHECK(plain && plain->t.dtype == SK_BFLOAT16, "without it, the operands' dtype");
	sk_expr *fa = nullptr;
	sk_input(ctx, "fa", SK_FLOAT32, 2, da, &fa);
	sk::Operand of[2]; of[0].e = fa; of[1].e = b;
	const int64_t narrow[2] = { 0, SK_BFLOAT16 };
	sk_expr *n = sk::build(ctx, SKOP_MATMUL, of, 2, narrow, 2, 0, -1);
	CHECK(!n, "a result narrower than the operands is refused");
	/* a program of two inputs and the product, as a backend is given it */
	sk_step steps[3] = {};
	steps[0].kind = SK_STEP_INPUT; steps[1].kind = SK_STEP_INPUT;
	int32_t ops2[2] = { 0, 1 };
	steps[2].kind = SK_STEP_OP; steps[2].op = SKOP_MATMUL; steps[2].dtype = SK_FLOAT32; steps[2].operands = ops2; steps[2].noperands = 2;
	steps[2].iv = wide; steps[2].niv = 2;
	sk_program p = {};
	p.steps = steps; p.nsteps = 3;
	sk::BackendRec none{};
	none.name = "test"; none.b.struct_size = sizeof none.b;
	CHECK(!sk::typed_products_ok(&none, &p), "a backend that does not declare compute dtypes: refused");
	const sk_error *e = sk_last_error();
	CHECK(e && e->message && strstr(e->message, "step 2") && strstr(e->message, "test backend"), "the error names the step and the backend");
	sk::BackendRec decl = none;
	decl.b.compute_dtypes = fake_dtypes;
	CHECK(sk::typed_products_ok(&decl, &p), "a backend that declares them: given it");
	void *plan = nullptr;
	CHECK(sk::reference_backend.compile(nullptr, &p, nullptr, 0, &plan) != SK_OK && !plan, "the reference backend refuses it");
	e = sk_last_error();
	CHECK(e && e->message && strstr(e->message, "step 2"), "naming the step");
	for (sk_expr *x : { a, b, fa, m, plain }) if (x) sk_expr_release(x);
	sk_context_release(ctx);
	if (!bad) printf("ok\n");
	return bad;
}
