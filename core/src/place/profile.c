// SPDX-License-Identifier: MIT OR Apache-2.0
/* The performance profile of the targets: what the placement uses to estimate time. A JSON document written by bin/skein-profile:
 * {"fingerprint": ..., "devices": {"<backend>:<device>": {"bw_gbps", "link_gbps", "op_latency_us", "run_overhead_us", "hop_latency_us",
 * "matmul_gflops": {"f32", "f16", "i8"}, "op_gbps": {...}, "workspace_mb"}}}. Profiles of earlier versions keyed devices by the device
 * name alone ("reference" for the reference backend): that key is read too. A target without an entry is measured the first time a placement
 * uses it (memory bandwidth, Float32 and Float16 products, the cost of a run, the host link: placement.cpp's probe_target, remembered in the
 * cache directory); what that cannot measure keeps the defaults by kind. */
#include <string.h>
#include "plc.h"
#include <math.h>

int pl_op_by_name(const char *name)
{
	for (int i = 0; i < SKOP_COUNT; i++) if (!strcmp(pl_op_name(i), name)) return i;
	return -1;
}

static double num(const skj *h, const char *k, double dflt)
{
	const skj *z = skj_get(h, k);
	return z && z->kind == SKJ_NUM ? z->num : dflt;
}

/* defaults by kind: bandwidth B/s, op latency, run overhead, host link B/s, f32/f16/i8 op/s */
static void defaults(const pl_target *d, pl_prof *p)
{
	memset(p, 0, sizeof *p);
	switch (d->kind) {
	case PL_CUDA:   p->bw = 700e9; p->link = 12e9; p->op_lat = 6e-6; p->run_ovh = 80e-6; p->hop_lat = 40e-6; p->tput[0] = 12e12; p->tput[1] = 30e12; p->tput[2] = 30e12; break;
	case PL_HIP:    p->bw = 500e9; p->link = 12e9; p->op_lat = 8e-6; p->run_ovh = 100e-6; p->hop_lat = 40e-6; p->tput[0] = 8e12; p->tput[1] = 16e12; p->tput[2] = 16e12; break;
	case PL_VULKAN: p->bw = 600e9; p->link = 10e9; p->op_lat = 12e-6; p->run_ovh = 300e-6; p->hop_lat = 60e-6; p->tput[0] = 6e12; p->tput[1] = 6e12; p->tput[2] = 6e12; break;
	case PL_METAL:  p->bw = 200e9; p->link = 40e9; p->op_lat = 8e-6; p->run_ovh = 100e-6; p->hop_lat = 30e-6; p->tput[0] = 4e12; p->tput[1] = 8e12; p->tput[2] = 8e12; break;
	default:        p->bw = 40e9; p->link = 0; p->op_lat = 1.5e-6; p->run_ovh = 30e-6; p->hop_lat = 5e-6; p->tput[0] = 0.4e12; p->tput[1] = 0.1e12; p->tput[2] = 0.4e12; break;
	}
	if (!strcmp(d->backend, "reference")) {   /* (0.1.0-beta2) the reference backend is an interpreter, whatever the CPU: measured 0.8 to 3 GFLOP/s of
		                                      * Float32 products and 0.2 to 0.9 GB/s (a Xeon, an M-series Mac); at the CPU's defaults (0.4 TFLOP/s) a
		                                      * placement put a default device's 8.6 GFLOP of products there instead of on ggml-metal (346 GFLOP/s) */
		p->bw = 1e9; p->tput[0] = 3e9; p->tput[1] = 1e9; p->tput[2] = 3e9;
	}
	if (d->link_gbps > 0) p->link = d->link_gbps * 1e9;
	if (d->unified || d->host) p->link = 0;
	/* what the backend keeps on the device for itself (context, arenas, workspaces) when the profile has no measurement (bin/skein-profile measures
	 * it: measured earlier: CUDA about 540 MB, Vulkan about 480 MB on an RTX 3090); none for the host and for simulated devices */
	switch (d->kind) {
	case PL_CUDA: case PL_HIP: p->workspace = 544.0 * 1048576.0; break;
	case PL_VULKAN: p->workspace = 480.0 * 1048576.0; break;
	case PL_METAL: p->workspace = 256.0 * 1048576.0; break;
	default: p->workspace = 0;
	}
	if (d->simulated || d->host) p->workspace = 0;
}

static void apply(const skj *e, pl_prof *p, bool graphs)
{
	const skj *m;

	p->bw = num(e, "bw_gbps", p->bw / 1e9) * 1e9;
	p->link = num(e, "link_gbps", p->link / 1e9) * 1e9;
	p->op_lat = num(e, "op_latency_us", p->op_lat * 1e6) * 1e-6;
	p->run_ovh = num(e, "run_overhead_us", p->run_ovh * 1e6) * 1e-6;
	p->hop_lat = num(e, "hop_latency_us", p->hop_lat * 1e6) * 1e-6;
	if (graphs) {   /* runs that replay a captured graph: what skein-profile measured that way, where it did */
		p->op_lat = num(e, "op_latency_graph_us", p->op_lat * 1e6) * 1e-6;
		p->run_ovh = num(e, "run_overhead_graph_us", p->run_ovh * 1e6) * 1e-6;
	}
	if ((m = skj_get(e, "matmul_gflops")) && m->kind == SKJ_OBJ) {
		p->tput[0] = num(m, "f32", p->tput[0] / 1e9) * 1e9;
		p->tput[1] = num(m, "f16", p->tput[1] / 1e9) * 1e9;
		p->tput[2] = num(m, "i8", p->tput[2] / 1e9) * 1e9;
	}
	if ((m = skj_get(e, "op_gbps")) && m->kind == SKJ_OBJ) {
		for (const skj *v = m->child; v; v = v->next) {
			int op = v->key ? pl_op_by_name(v->key) : -1;
			if (op >= 0 && v->kind == SKJ_NUM && v->num > 0) p->opbw[op] = v->num * 1e9;
		}
	}
	if (skj_get(e, "workspace_mb")) p->workspace = num(e, "workspace_mb", 0) * 1048576.0;   /* measured, or given (0 included) */
	p->measured = true;
}

void pl_profile_for(pl_target *d, const skj *doc, pl_prof *p, void (*probe)(void *ctx, pl_target *t), void *probe_ctx)
{
	const skj *devs = NULL, *e = NULL;

	defaults(d, p);
	if (doc && doc->kind == SKJ_OBJ) {
		devs = skj_get(doc, "devices");
		if (!devs) devs = doc;
		if (devs->kind == SKJ_OBJ) {
			e = skj_get(devs, d->name);
			for (int k = 0; k < 1 && !e; k++) if (d->legacy[k][0]) e = skj_get(devs, d->legacy[k]);
		}
	}
	if (e && e->kind == SKJ_OBJ) { apply(e, p, d->graphs); return; }
	/* the first time a target without a profile entry is planned for: its speeds are measured (and its link, for a GPU), once; what was not
	 * measured stays at the defaults by kind */
	if (probe && !d->simulated && !d->failed && !d->probed) probe(probe_ctx, d);
	defaults(d, p);
	if (d->probe_hop_s > 0) p->hop_lat = d->probe_hop_s;
	if (d->probe_bw > 0) p->bw = d->probe_bw;
	if (d->probe_mv > 0) p->opbw[SKOP_MATMUL] = d->probe_mv;   /* (archs round 13) a product reads its matrix at the rate a matrix times a vector does */
	if (d->probe_tput[0] > 0) p->tput[0] = d->probe_tput[0];
	if (d->probe_tput[1] > 0) p->tput[1] = p->tput[2] = d->probe_tput[1];
	if (d->probe_ovh > 0) p->run_ovh = d->probe_ovh;
}
