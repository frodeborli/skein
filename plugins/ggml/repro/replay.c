// SPDX-License-Identifier: MIT OR Apache-2.0
/* replay <graph.skgg> <device> [exact|all]: runs a ggml graph that the skein ggml plugin wrote (SKEIN_GGML_EXPORT; format in backend.cpp,
 * export_graph) with plain ggml on the device, and on the CPU backend, and compares the graph's outputs.
 *   exact: every tensor at the buffer and offset the plugin's run had it (the buffers made anew with those sizes), no allocator
 *   all:   the allocator, with every node an output (no memory shared between nodes)
 *   (none): the allocator as the plugin used it
 * REPS=n computes n times in a row. Prints per output the largest difference (and the argmax for long rows). */
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
	int32_t op, type; int64_t ne[4]; uint64_t nb[4]; int32_t op_params[16], flags, src[10], view_src; uint64_t view_offs; char name[64];
	uint8_t is_node; int32_t group; uint64_t offs, bsize, bytes; long data_at;
} rec;

static rec *recs; static uint32_t nrec, nnodes; static int32_t *node_ids;

static void load(const char *path, FILE **fp)
{
	FILE *f = fopen(path, "rb");
	char magic[4]; uint32_t ver;
	if (!f || fread(magic, 1, 4, f) != 4 || memcmp(magic, "SKGG", 4) || fread(&ver, 4, 1, f) != 1 || ver != 3 || fread(&nrec, 4, 1, f) != 1) { fprintf(stderr, "not a version 3 graph file: %s\n", path); exit(1); }
	recs = calloc(nrec, sizeof *recs);
	for (uint32_t i = 0; i < nrec; i++) {
		rec *r = &recs[i];
		size_t ok = fread(&r->op, 4, 1, f) + fread(&r->type, 4, 1, f) + fread(r->ne, 8, 4, f) + fread(r->nb, 8, 4, f) + fread(r->op_params, 4, 16, f) + fread(&r->flags, 4, 1, f)
			+ fread(r->src, 4, 10, f) + fread(&r->view_src, 4, 1, f) + fread(&r->view_offs, 8, 1, f) + fread(r->name, 1, 64, f) + fread(&r->is_node, 1, 1, f) + fread(&r->group, 4, 1, f)
			+ fread(&r->offs, 8, 1, f) + fread(&r->bsize, 8, 1, f) + fread(&r->bytes, 8, 1, f);
		if (ok != 1 + 1 + 4 + 4 + 16 + 1 + 10 + 1 + 1 + 64 + 1 + 1 + 1 + 1 + 1) { fprintf(stderr, "truncated at record %u\n", i); exit(1); }
		r->data_at = ftell(f);
		fseek(f, (long)r->bytes, SEEK_CUR);
	}
	if (fread(&nnodes, 4, 1, f) != 1) exit(1);
	node_ids = malloc(nnodes * 4);
	if (fread(node_ids, 4, nnodes, f) != nnodes) exit(1);
	*fp = f;
}

#define NG 256

static float *run(ggml_backend_t be, FILE *f, const char *mode, int64_t *counts, int *nout)
{
	int exact = !strcmp(mode, "exact"), all = !strcmp(mode, "all");
	struct ggml_context *ctx = ggml_init((struct ggml_init_params){ (nrec + 8) * ggml_tensor_overhead() + ggml_graph_overhead_custom(nnodes + 8, false), NULL, true });
	struct ggml_context *lctx = ggml_init((struct ggml_init_params){ (nrec + 8) * ggml_tensor_overhead(), NULL, true });
	struct ggml_tensor **t = calloc(nrec, sizeof *t);
	for (uint32_t i = 0; i < nrec; i++) {
		rec *r = &recs[i];
		int leaf = !r->is_node && r->view_src < 0 && r->op == GGML_OP_NONE;
		struct ggml_tensor *x = ggml_new_tensor(!exact && leaf ? lctx : ctx, (enum ggml_type)r->type, 4, r->ne);
		for (int k = 0; k < 4; k++) x->nb[k] = r->nb[k];
		x->op = (enum ggml_op)r->op;
		memcpy(x->op_params, r->op_params, sizeof r->op_params);
		x->flags = r->flags & ~GGML_TENSOR_FLAG_OUTPUT;
		if ((r->flags & GGML_TENSOR_FLAG_OUTPUT) || (all && r->is_node)) x->flags |= GGML_TENSOR_FLAG_OUTPUT;
		for (int j = 0; j < 10 && j < GGML_MAX_SRC; j++) x->src[j] = r->src[j] >= 0 ? t[r->src[j]] : NULL;
		if (r->view_src >= 0) { x->view_src = t[r->view_src]; x->view_offs = r->view_offs; }
		ggml_set_name(x, r->name);
		t[i] = x;
	}
	ggml_backend_buffer_t bufs[NG] = {0}, lbuf = NULL;
	ggml_gallocr_t ga = NULL;
	struct ggml_cgraph *gf = ggml_new_graph_custom(ctx, nnodes + 8, false);
	for (uint32_t k = 0; k < nnodes; k++) ggml_graph_add_node(gf, t[node_ids[k]]);
	if (exact) {   /* the buffers again, with the sizes they had, and every tensor where it was */
		for (uint32_t i = 0; i < nrec; i++) {
			rec *r = &recs[i];
			if (r->group < 0) continue;
			if (r->group >= NG) { fprintf(stderr, "too many buffers\n"); exit(1); }
			if (!bufs[r->group]) bufs[r->group] = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(be), r->bsize);
			ggml_backend_tensor_alloc(bufs[r->group], t[i], (uint8_t *)ggml_backend_buffer_get_base(bufs[r->group]) + r->offs);
		}
		for (uint32_t i = 0; i < nrec; i++) if (recs[i].view_src >= 0) ggml_backend_view_init(t[i]);
	} else {
		lbuf = ggml_backend_alloc_ctx_tensors(lctx, be);
		for (uint32_t i = 0; i < nrec; i++) if (!recs[i].is_node && recs[i].view_src >= 0 && t[recs[i].view_src]->buffer) ggml_backend_view_init(t[i]);
		ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
		if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); exit(1); }
	}
	for (uint32_t i = 0; i < nrec; i++) if (recs[i].bytes) {
		void *b = malloc(recs[i].bytes);
		fseek(f, recs[i].data_at, SEEK_SET);
		if (fread(b, 1, recs[i].bytes, f) != recs[i].bytes) exit(1);
		ggml_backend_tensor_set(t[i], b, 0, recs[i].bytes);
		free(b);
	}
	int reps = getenv("REPS") ? atoi(getenv("REPS")) : 1;
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	for (int q = 0; q < reps; q++) if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); exit(1); }
	clock_gettime(CLOCK_MONOTONIC, &t1);
	if (getenv("REPS")) fprintf(stderr, "%s: %.3f ms a compute\n", ggml_backend_name(be), ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6) / reps);
	size_t total = 0; *nout = 0;
	for (uint32_t i = 0; i < nrec; i++) if (recs[i].flags & GGML_TENSOR_FLAG_OUTPUT) { counts[(*nout)++] = ggml_nelements(t[i]); total += (size_t)ggml_nelements(t[i]); }
	float *out = malloc(total * 4), *o = out;
	for (uint32_t i = 0; i < nrec; i++) if (recs[i].flags & GGML_TENSOR_FLAG_OUTPUT) {
		int64_t n = ggml_nelements(t[i]);
		void *raw = malloc(ggml_nbytes(t[i]));
		ggml_backend_tensor_get(t[i], raw, 0, ggml_nbytes(t[i]));
		for (int64_t q = 0; q < n; q++) o[q] = t[i]->type == GGML_TYPE_F32 ? ((float *)raw)[q] : t[i]->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((ggml_fp16_t *)raw)[q]) : (float)((int32_t *)raw)[q];
		free(raw);
		o += n;
	}
	if (ga) ggml_gallocr_free(ga);
	if (lbuf) ggml_backend_buffer_free(lbuf);
	for (int g = 0; g < NG; g++) if (bufs[g]) ggml_backend_buffer_free(bufs[g]);
	ggml_free(lctx); ggml_free(ctx); free(t);
	return out;
}

int main(int argc, char **argv)
{
	if (argc < 3) { fprintf(stderr, "usage: replay <graph.skgg> <device substring> [exact|all]\n"); return 2; }
	FILE *f;
	load(argv[1], &f);
	ggml_backend_dev_t dev = NULL;
	for (size_t i = 0; i < ggml_backend_dev_count(); i++) if (strstr(ggml_backend_dev_name(ggml_backend_dev_get(i)), argv[2])) { dev = ggml_backend_dev_get(i); break; }
	if (!dev) { fprintf(stderr, "no device %s\n", argv[2]); return 1; }
	const char *mode = argc > 3 ? argv[3] : "";
	int64_t ca[512], cb[512]; int na, nb;
	float *a = run(ggml_backend_dev_init(dev, NULL), f, mode, ca, &na);
	float *b = run(ggml_backend_cpu_init(), f, "", cb, &nb);
	printf("%u tensors, %u nodes; %s (%s) vs CPU:\n", nrec, nnodes, ggml_backend_dev_name(dev), *mode ? mode : "allocator");
	float *pa = a, *pb = b;
	int bad = 0;
	for (int k = 0; k < na; k++) {
		double d = 0, m = 0; int64_t ia = 0, ib = 0;
		for (int64_t q = 0; q < ca[k]; q++) { d = fmax(d, fabs(pa[q] - pb[q])); m = fmax(m, fabs(pb[q])); if (pa[q] > pa[ia]) ia = q; if (pb[q] > pb[ib]) ib = q; }
		if (!(d <= 0.05 * fmax(m, 1e-3)) || getenv("VERBOSE")) { bad++; printf("  output %d (%lld values): max difference %.4g (largest value %.4g)", k, (long long)ca[k], d, m); if (ca[k] > 1000) printf(", argmax %lld vs %lld", (long long)ia, (long long)ib); printf("\n"); }
		pa += ca[k]; pb += cb[k];
	}
	printf("%d of %d outputs differ by more than 5 %% of their largest value\n", bad, na);
	return bad != 0;
}
