// SPDX-License-Identifier: MIT OR Apache-2.0
/* ggml_gemv <device substring> [runs]: ggml's matrix-vector product (one row of x, Float32) with Q4_1, Q4_K and F16 weights at the 27B's shapes:
 * GB/s of the weight tensor's bytes (blocks with their scales) per graph compute, and the time of a one-operation graph for the per-run cost */
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static double bench(ggml_backend_t be, enum ggml_type type, int64_t N, int64_t K, int runs, size_t *wbytes)
{
	int reps = getenv("REPS") ? atoi(getenv("REPS")) : 1;   /* products in one graph (the per-graph cost shared): REPS weights of the same shape */
	struct ggml_init_params ip = { (8 + 3 * reps) * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
	struct ggml_context *ctx = ggml_init(ip);
	struct ggml_tensor *ws[64], *w = NULL, *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
	struct ggml_cgraph *gf = ggml_new_graph(ctx);
	for (int q = 0; q < reps; q++) { ws[q] = ggml_new_tensor_2d(ctx, type, K, N); ggml_build_forward_expand(gf, ggml_mul_mat(ctx, ws[q], x)); }
	w = ws[0];
	ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
	size_t nb = ggml_nbytes(w);
	unsigned char *r = malloc(nb);
	for (size_t i = 0; i < nb; i++) r[i] = (unsigned char)(rand() & 0xff);
	if (type != GGML_TYPE_F16) {   /* finite scales: the first Float16 (and the second for Q4_1 / Q4_K) of every block */
		size_t bs = ggml_type_size(type);
		for (size_t b = 0; b < nb / bs; b++) { r[b * bs + 1] &= 0x3b; r[b * bs + 3] &= 0x3b; }
	} else for (size_t i = 1; i < nb; i += 2) r[i] &= 0x3b;
	for (int q = 0; q < reps; q++) ggml_backend_tensor_set(ws[q], r, 0, nb);
	float *xv = malloc(K * sizeof(float));
	for (int64_t i = 0; i < K; i++) xv[i] = (float)((i % 17) - 8) / 16.0f;
	ggml_backend_tensor_set(x, xv, 0, K * sizeof(float));
	for (int i = 0; i < 3; i++) ggml_backend_graph_compute(be, gf);
	double t0 = now();
	for (int i = 0; i < runs; i++) ggml_backend_graph_compute(be, gf);
	ggml_backend_synchronize(be);
	double dt = (now() - t0) / runs;
	*wbytes = nb * reps;
	ggml_backend_buffer_free(buf);
	ggml_free(ctx);
	free(r); free(xv);
	return dt;
}

int main(int argc, char **argv)
{
	ggml_backend_dev_t dev = NULL;
	int runs = argc > 2 ? atoi(argv[2]) : 50;
	for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
		ggml_backend_dev_t d = ggml_backend_dev_get(i);
		if (strstr(ggml_backend_dev_name(d), argv[1])) { dev = d; break; }
	}
	if (!dev) { fprintf(stderr, "no device %s\n", argv[1]); for (size_t i = 0; i < ggml_backend_dev_count(); i++) fprintf(stderr, "  %s: %s\n", ggml_backend_dev_name(ggml_backend_dev_get(i)), ggml_backend_dev_description(ggml_backend_dev_get(i))); return 1; }
	ggml_backend_t be = ggml_backend_dev_init(dev, NULL);
	printf("%s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
	size_t wb;
	double base = bench(be, GGML_TYPE_F16, 8, 64, 200, &wb);
	printf("  one small product: %.1f us per graph\n", base * 1e6);
	struct { const char *name; int64_t N, K; } sh[] = { { "gate|up", 17408, 5120 }, { "down", 5120, 17408 }, { "in_proj_qkv", 10240, 5120 }, { "in_proj_z", 6144, 5120 },
		{ "out/o_proj", 5120, 6144 }, { "q_proj", 12288, 5120 }, { "k|v_proj", 1024, 5120 }, { "lm_head (F16)", 248320, 5120 } };
	enum ggml_type ts[] = { GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16 };
	const char *only = getenv("ONLY_SHAPE"), *only_t = getenv("ONLY_TYPE");
	for (unsigned s = 0; s < sizeof sh / sizeof sh[0]; s++) {
		if (only && !strstr(sh[s].name, only)) continue;
		printf("  %-14s %6ldx%-6ld", sh[s].name, (long)sh[s].N, (long)sh[s].K);
		for (unsigned t = 0; t < sizeof ts / sizeof ts[0]; t++) {
			if ((s == 7) != (ts[t] == GGML_TYPE_F16)) continue;
			if (only_t && strcmp(ggml_type_name(ts[t]), only_t)) continue;
			double dt = bench(be, ts[t], sh[s].N, sh[s].K, runs, &wb);
			printf("  %s %6.1f GB/s (%.0f us)", ggml_type_name(ts[t]), wb / dt / 1e9, dt * 1e6);
		}
		printf("\n");
	}
	ggml_backend_free(be);
	return 0;
}
