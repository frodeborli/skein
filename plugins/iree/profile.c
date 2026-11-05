/* The performance profile of the devices: what the placement uses to estimate time. It is a JSON file written by bin/skein-profile, keyed by device name; devices without an entry
 * (or a machine without a profile) get defaults by kind, which are rough: they make the placement choose sensibly between a GPU and the CPU, not between two similar GPUs. */
#include "ir.h"
#include <stdio.h>
#include <math.h>
#include <time.h>

int ir_op_by_name(const char *name)
{
	for (int i = 0; i < SKOP_COUNT; i++) if (!strcmp(ir_op_name(i), name)) return i;
	return -1;
}

/* The identity of the hardware and drivers the profile was measured on: a profile whose fingerprint differs is stale. */
void ir_fingerprint(smart_str *s)
{
	uint32_t n = ir_discover();

	for (uint32_t i = 0; i < n; i++) {
		const ir_dev *d = ir_dev_at(i);
		char t[400];

		snprintf(t, sizeof t, "%s|%s|%" PRIu64 ";", d->name, d->label, (uint64_t)d->mem_total >> 20);
		smart_str_appends(s, t);
	}
	smart_str_0(s);
}

static const char *profile_path(char *buf, size_t n)
{
	const char *env = getenv("SKEIN_PROFILE"), *old = getenv("BUFFERS_PROFILE"), *home = getenv("HOME"), *xdg = getenv("XDG_CACHE_HOME");

	if (env) return *env && strcmp(env, "none") ? env : NULL;   /* empty or "none": no profile (defaults by kind) */
	if (old && *old) return old;
	if (xdg && *xdg) snprintf(buf, n, "%s/buffers/profile.json", xdg);
	else if (home && *home) snprintf(buf, n, "%s/.cache/buffers/profile.json", home);
	else return NULL;
	return buf;
}

static double num(const skj *h, const char *k, double dflt)
{
	const skj *z = skj_get(h, k);

	return z && z->kind == SKJ_NUM ? z->num : dflt;
}

/* defaults by kind: bandwidth B/s, op latency, run overhead, host link B/s, f32/f16/i8 op/s */
static void defaults(const ir_dev *d, ir_prof *p)
{
	memset(p, 0, sizeof *p);
	switch (d->kind) {
	case IR_CUDA:   p->bw = 700e9; p->link = 12e9; p->op_lat = 6e-6; p->run_ovh = 80e-6; p->hop_lat = 40e-6; p->tput[0] = 12e12; p->tput[1] = 30e12; p->tput[2] = 30e12; break;
	case IR_HIP:    p->bw = 500e9; p->link = 12e9; p->op_lat = 8e-6; p->run_ovh = 100e-6; p->hop_lat = 40e-6; p->tput[0] = 8e12; p->tput[1] = 16e12; p->tput[2] = 16e12; break;
	case IR_VULKAN: p->bw = 600e9; p->link = 10e9; p->op_lat = 12e-6; p->run_ovh = 300e-6; p->hop_lat = 60e-6; p->tput[0] = 6e12; p->tput[1] = 6e12; p->tput[2] = 6e12; break;
	case IR_METAL:  p->bw = 200e9; p->link = 40e9; p->op_lat = 8e-6; p->run_ovh = 100e-6; p->hop_lat = 30e-6; p->tput[0] = 4e12; p->tput[1] = 8e12; p->tput[2] = 8e12; break;
	default:        p->bw = 40e9; p->link = 0; p->op_lat = 1.5e-6; p->run_ovh = 30e-6; p->hop_lat = 5e-6; p->tput[0] = 0.4e12; p->tput[1] = 0.1e12; p->tput[2] = 0.4e12; break;
	}
	if (d->link_gbps > 0) p->link = d->link_gbps * 1e9;
	if (d->unified) p->link = 0;
}

/* The first time a GPU without a profile entry is planned for: its link is measured (a few 32 MB copies and the latency of a small one), the rest stays at the defaults. */
static void probe_link(ir_dev *d)
{
	char err[300];
	iree_hal_buffer_view_t *v;
	int64_t shape[1] = { 32 << 20 };
	uint8_t *host;
	struct timespec a, b;
	double up = 0, down = 0, lat = 0;

	if (d->kind == IR_CPU || d->unified || d->link_gbps > 0 || !strncmp(d->phys, "sim:", 4) || d->failed) return;
	if (!ir_open(d, err, sizeof err)) return;
	v = ir_view_alloc(d, SK_UINT8, 1, shape, err, sizeof err);
	host = malloc((size_t)shape[0]);
	if (!v || !host) goto out;
	memset(host, 1, (size_t)shape[0]);   /* touched: page faults would be measured as the link */
	ir_write(d, iree_hal_buffer_view_buffer(v), 0, host, (size_t)shape[0], err, sizeof err);   /* warm up: the staging buffers, the first copy */
	ir_read(d, iree_hal_buffer_view_buffer(v), 0, host, (size_t)shape[0], err, sizeof err);
	clock_gettime(CLOCK_MONOTONIC, &a);
	for (int i = 0; i < 3; i++) if (!ir_write(d, iree_hal_buffer_view_buffer(v), 0, host, (size_t)shape[0], err, sizeof err)) goto out;
	clock_gettime(CLOCK_MONOTONIC, &b);
	up = 3.0 * (double)shape[0] / ((double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9) / 1e9;
	clock_gettime(CLOCK_MONOTONIC, &a);
	for (int i = 0; i < 3; i++) if (!ir_read(d, iree_hal_buffer_view_buffer(v), 0, host, (size_t)shape[0], err, sizeof err)) goto out;
	clock_gettime(CLOCK_MONOTONIC, &b);
	down = 3.0 * (double)shape[0] / ((double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9) / 1e9;
	clock_gettime(CLOCK_MONOTONIC, &a);
	for (int i = 0; i < 20; i++) { ir_write(d, iree_hal_buffer_view_buffer(v), 0, host, 4, err, sizeof err); ir_read(d, iree_hal_buffer_view_buffer(v), 0, host, 4, err, sizeof err); }
	clock_gettime(CLOCK_MONOTONIC, &b);
	lat = ((double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9) / 40.0;
	if (getenv("SKEIN_IREE_DEBUG")) fprintf(stderr, "probe %s: up %.2f GB/s down %.2f GB/s small transfer %.0f us\n", d->name, up, down, lat * 1e6);
	if (up > 0 && down > 0) { d->link_gbps = 2.0 / (1.0 / up + 1.0 / down); d->probe_hop_s = lat; }
out:
	if (v) iree_hal_buffer_view_release(v);
	free(host);
}

static void apply(const skj *e, ir_prof *p)
{
	const skj *m;

	p->bw = num(e, "bw_gbps", p->bw / 1e9) * 1e9;
	p->link = num(e, "link_gbps", p->link / 1e9) * 1e9;
	p->op_lat = num(e, "op_latency_us", p->op_lat * 1e6) * 1e-6;
	p->run_ovh = num(e, "run_overhead_us", p->run_ovh * 1e6) * 1e-6;
	p->hop_lat = num(e, "hop_latency_us", p->hop_lat * 1e6) * 1e-6;
	if ((m = skj_get(e, "matmul_gflops")) && m->kind == SKJ_OBJ) {
		p->tput[0] = num(m, "f32", p->tput[0] / 1e9) * 1e9;
		p->tput[1] = num(m, "f16", p->tput[1] / 1e9) * 1e9;
		p->tput[2] = num(m, "i8", p->tput[2] / 1e9) * 1e9;
	}
	if ((m = skj_get(e, "op_gbps")) && m->kind == SKJ_OBJ) {
		for (const skj *v = m->child; v; v = v->next) {
			int op = v->key ? ir_op_by_name(v->key) : -1;

			if (op >= 0 && v->kind == SKJ_NUM && v->num > 0) p->opbw[op] = v->num * 1e9;
		}
	}
	if (skj_get(e, "workspace_mb")) p->workspace = num(e, "workspace_mb", 0) * 1048576.0;
	p->measured = true;
}

/* a deep copy of a JSON tree */
static skj *skj_dup(const skj *v)
{
	skj *c = calloc(1, sizeof *c), **tail = &c->child;

	c->kind = v->kind; c->b = v->b; c->num = v->num; c->n = v->n;
	if (v->str) c->str = strdup(v->str);
	if (v->key) c->key = strdup(v->key);
	for (const skj *e = v->child; e; e = e->next) { *tail = skj_dup(e); tail = &(*tail)->next; }
	return c;
}

/* The profile document of this process: the option 'profile' of the graph if given, else the file. */
static bool stale_said;

skj *ir_profile_load(const skj *given)
{
	char path[600];
	const char *pp;
	FILE *f;
	long n;
	char *buf;
	skj *doc;

	if (given) return skj_dup(given);
	pp = profile_path(path, sizeof path);
	if (!pp || !(f = fopen(pp, "rb"))) return NULL;
	fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
	if (n <= 0 || n > (8 << 20)) { fclose(f); return NULL; }
	buf = malloc((size_t)n + 1);
	if (fread(buf, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
	fclose(f);
	buf[n] = 0;
	doc = skj_parse(buf);
	free(buf);
	if (!doc || doc->kind != SKJ_OBJ) { skj_free(doc); return NULL; }
	{
		const skj *fp = skj_get(doc, "fingerprint");
		smart_str cur = {0};

		ir_fingerprint(&cur);
		if (!stale_said && fp && fp->kind == SKJ_STR && cur.s && strcmp(fp->str, ZSTR_VAL(cur.s))) {
			stale_said = true;
			ir_warn(SK_HINT_INFO, "The device profile %s was measured on other hardware or drivers; run bin/skein-profile to refresh it (it is used as it is)", pp);
		}
		smart_str_free(&cur);
	}
	return doc;
}

void ir_profile_for(const ir_dev *d, const skj *doc, ir_prof *p)
{
	const skj *devs, *e;

	defaults(d, p);
	if (!doc || doc->kind != SKJ_OBJ) { probe_link((ir_dev *)d); defaults(d, p); if (d->probe_hop_s > 0) p->hop_lat = d->probe_hop_s; return; }
	devs = skj_get(doc, "devices");
	if (!devs) devs = doc;
	if (devs->kind != SKJ_OBJ) return;
	e = skj_get(devs, d->name);
	if (e && e->kind == SKJ_OBJ) apply(e, p);
	else { probe_link((ir_dev *)d); defaults(d, p); if (d->probe_hop_s > 0) p->hop_lat = d->probe_hop_s; }
}
