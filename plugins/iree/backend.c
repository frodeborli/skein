/* The "iree" backend: a program is cut into segments (backend.c), each translated to StableHLO (hlo.c), compiled by IREE for a device (compiler.c; the result is cached on disk) and run by the
 * IREE runtime (rt.c). A segment is a run of ordinary steps, or an external node of ours (a module made by skein_iree_compile(), module.c). Values that cross a segment boundary stay buffer views on
 * the device that made them (and are moved through host memory when the next segment runs on another device). Captured tensors, inputs and scalars are arguments of the modules, never
 * constants, so new data reuses them. Results stay on the device they were computed on. Ported from ext-buffers-iree: tensors are DLPack, options JSON, errors go through the host; runs that
 * the reference backend defines (empty tensors, the results Vulkan cannot bind) are handed back to libskein with SK_E_UNSUPPORTED. */
#include "ir.h"
#include "skein_iree.h"
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <limits.h>
#include <stdarg.h>

const sk_host_api *ir_host;

bool ir_fail(sk_status st, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	ir_host->fail(st, buf);
	return false;
}

void ir_warn(int level, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	ir_host->log(level, buf);
}

void smart_str_append_printf(smart_str *s, const char *fmt, ...)
{
	char buf[1024];
	va_list ap;
	int n;

	va_start(ap, fmt);
	n = vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (n < (int)sizeof buf) { smart_str_appendl(s, buf, (size_t)n); return; }
	{
		char *big = malloc((size_t)n + 1);

		va_start(ap, fmt);
		vsnprintf(big, (size_t)n + 1, fmt, ap);
		va_end(ap);
		smart_str_appendl(s, big, (size_t)n);
		free(big);
	}
}

/* the error status of the calling thread's last failure */
static sk_status last_st(void) { const sk_error *e = sk_last_error(); return e->status != SK_OK ? e->status : SK_E_BACKEND; }

enum { SEG_MODULE, SEG_LOADED };

typedef struct {
	ir_dev *dev;
	uint32_t narg;
	int32_t *arg_slot;                 /* the slot of each argument of the module */
	uint32_t nout;
	uint32_t nchk;
	char **chk_msg;
	ir_session *sess;
	uint8_t *vmfb;
	bool keep_vmfb;
	iree_hal_buffer_view_t **pview;    /* per argument: a device copy of a captured tensor that cannot change, made once */
	uint64_t *sbits;                   /* per argument that is a scalar: the bytes of the value of pview[i] (a scalar that repeats is not uploaded again) */
	bool *sset;
	hlo_module hm;                     /* MODULE: the translation (owns arg_slot, chk_msg) */
	bool own_hm;
	uint64_t smask;                    /* MODULE: the results (bit k: result k) written into storage the caller gives (computeInto destinations) */
	uint64_t cmask;                    /* MODULE: the inputs of the program (bit i: input i) the module may update in place (their memory is also a destination) */
} variant;

typedef struct {
	int kind;
	int32_t *steps; uint32_t nsteps;   /* MODULE: the translated steps; LOADED: the EXTERNAL step */
	int32_t *outs; uint32_t nouts;     /* the slots it makes that something later (or the program's result) needs; LOADED: the output index of each in out_idx */
	int32_t *out_idx;
	ir_module *mod;                    /* LOADED */
	ir_dev *dev;                       /* the device it is placed on; NULL: the device of the run */
	variant **vars; uint32_t nvars;
} seg;

typedef struct plan_s {
	const sk_program *prog;
	ic_opts copt;
	char *copt_store;                  /* the strings of copt */
	char *cache_dir;                   /* "-" = no disk cache */
	char *target;                      /* the device used when no tensor says otherwise */
	bool checks;
	int half_cpu;
	seg *segs; uint32_t nseg;
	bool segmented;
	int32_t *last_use;                 /* per slot: the last segment that uses it (for releasing early) */
	pthread_mutex_t lock;
} plan;

static void fnv2(const char *s, size_t n, uint64_t *a, uint64_t *b)
{
	for (size_t i = 0; i < n; i++) { *a = (*a ^ (uint8_t)s[i]) * 1099511628211ull; *b = (*b ^ (uint8_t)s[i]) * 0x100000001b3ull ^ (*b >> 29); }
}

static char *host_cpu_id(void)
{
	static char id[64];
	FILE *f;
	char line[2048];
	uint64_t a = 14695981039346656037ull, b = 1;

	if (id[0]) return id;
	f = fopen("/proc/cpuinfo", "r");
	if (f) {
		while (fgets(line, sizeof line, f)) {
			if (!strncmp(line, "model name", 10) || !strncmp(line, "flags", 5) || !strncmp(line, "Features", 8)) fnv2(line, strlen(line), &a, &b);
			if (!strncmp(line, "processor", 9) && a != 14695981039346656037ull && strstr(line, ": 1")) break;
		}
		fclose(f);
	}
	snprintf(id, sizeof id, "%016" PRIx64, a);
	return id;
}

/* the directory of the module cache when no option says otherwise: SKEIN_IREE_CACHE_DIR, else iree-modules in libskein's cache directory */
const char *ir_cache_dir(void)
{
	static char dir[700];
	const char *env = getenv("SKEIN_IREE_CACHE_DIR");

	if (env && *env) snprintf(dir, sizeof dir, "%s", env);
	else snprintf(dir, sizeof dir, "%s/iree-modules", ir_host->cache_dir());
	return dir;
}

/* ---- compile() of the plan: options only; the work is done at the first run ---- */

static plan *plan_new(const sk_program *p)
{
	plan *pl = calloc(1, sizeof *pl);

	pl->prog = p;
	pl->checks = !(getenv("SKEIN_IREE_CHECKS") && !strcmp(getenv("SKEIN_IREE_CHECKS"), "0"));   /* the option checks, or SKEIN_IREE_CHECKS=0 (to measure) */
	pl->cache_dir = strdup("");
	pl->target = strdup("");
	pl->copt_store = strdup("");
	pthread_mutex_init(&pl->lock, NULL);
	return pl;
}

static void bi_free_plan(void *state, void *p);

static sk_status bi_compile(void *state, const sk_program *p, const char *const *options, size_t noptions, void **plan_out)
{
	plan *pl = plan_new(p);
	const char *keys[] = { "cpu", "cuda_arch", "cuda_ptx", "vulkan_target", "opt", "flags" };
	const char *vals[6] = { 0 };
	char *own[6] = { 0 };
	smart_str store = {0};
	size_t off[6];

	(void)state;
	for (size_t q = 0; q < noptions; q++) {
		char key[64], tb[64];
		skj *v = skj_parse(skj_option(options[q], key, sizeof key));
		const char *t = skj_text(v, tb, sizeof tb);

		if (!strcmp(key, "checks")) pl->checks = skj_true(v);
		else if (!strcmp(key, "half") && v->kind == SKJ_STR && !strcmp(v->str, "exact")) pl->copt.exact_half = true;
		else if (!strcmp(key, "half_cpu")) pl->half_cpu = skj_true(v);
		else if (!strcmp(key, "target") || !strcmp(key, "device")) { free(pl->target); pl->target = strdup(t); }   /* device: the target of a placement stage */
		else if (!strcmp(key, "cache")) {
			if (v->kind == SKJ_STR) { free(pl->cache_dir); pl->cache_dir = strdup(v->str); }
			else if (v->kind == SKJ_BOOL && !v->b) { free(pl->cache_dir); pl->cache_dir = strdup("-"); }
		} else for (int i = 0; i < 6; i++) if (!strcmp(key, keys[i])) { free(own[i]); own[i] = strdup(t); vals[i] = own[i]; }
		skj_free(v);
	}
	if (!pl->cache_dir[0]) { free(pl->cache_dir); pl->cache_dir = strdup(ir_cache_dir()); }
	for (int i = 0; i < 6; i++) { off[i] = store.s ? ZSTR_LEN(store.s) : 0; if (vals[i]) smart_str_appends(&store, vals[i]); smart_str_appendc(&store, 0); }
	free(pl->copt_store);
	pl->copt_store = malloc(ZSTR_LEN(store.s));
	memcpy(pl->copt_store, ZSTR_VAL(store.s), ZSTR_LEN(store.s));
	pl->copt.cpu = vals[0] ? pl->copt_store + off[0] : NULL;
	pl->copt.cuda_arch = vals[1] ? pl->copt_store + off[1] : NULL;
	pl->copt.cuda_ptx = vals[2] ? pl->copt_store + off[2] : NULL;
	pl->copt.vulkan_target = vals[3] ? pl->copt_store + off[3] : NULL;
	pl->copt.opt = vals[4] ? pl->copt_store + off[4] : NULL;
	pl->copt.extra = vals[5] ? pl->copt_store + off[5] : NULL;
	smart_str_free(&store);
	for (int i = 0; i < 6; i++) free(own[i]);
	*plan_out = pl;
	return SK_OK;
}

static void variant_free(variant *v)
{
	if (v->pview) {
		for (uint32_t i = 0; i < v->narg; i++) if (v->pview[i]) iree_hal_buffer_view_release(v->pview[i]);
		efree(v->pview);
	}
	if (v->sbits) efree(v->sbits);
	if (v->sset) efree(v->sset);
	if (v->sess) ir_session_free(v->sess);
	if (v->vmfb && !v->keep_vmfb) free(v->vmfb);   /* a module in a session is never freed: IREE keeps pointers into it */
	if (v->own_hm) hlo_module_free(&v->hm);
	efree(v);
}

static void free_segs(seg *segs, uint32_t nseg, int32_t *last_use)
{
	for (uint32_t i = 0; i < nseg; i++) {
		seg *s = &segs[i];

		for (uint32_t j = 0; j < s->nvars; j++) variant_free(s->vars[j]);
		if (s->vars) efree(s->vars);
		if (s->steps) efree(s->steps);
		if (s->outs) efree(s->outs);
		if (s->out_idx) efree(s->out_idx);
		if (s->mod) ir_module_release(s->mod);
	}
	if (segs) efree(segs);
	if (last_use) efree(last_use);
}

static void plan_free_segments(plan *pl)
{
	free_segs(pl->segs, pl->nseg, pl->last_use);
	pl->segs = NULL; pl->nseg = 0; pl->last_use = NULL;
}

static void bi_free_plan(void *state, void *p)
{
	plan *pl = p;

	(void)state;
	plan_free_segments(pl);
	free(pl->cache_dir); free(pl->target); free(pl->copt_store);
	pthread_mutex_destroy(&pl->lock);
	free(pl);
}

/* ---- the disk cache ---- */

static bool read_file(const char *path, uint8_t **data, size_t *len)
{
	int fd = open(path, O_RDONLY);
	struct stat st;
	uint8_t *p;
	size_t got = 0;

	if (fd < 0) return false;
	if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return false; }
	p = malloc((size_t)st.st_size);
	while (got < (size_t)st.st_size) {
		ssize_t r = read(fd, p + got, (size_t)st.st_size - got);

		if (r <= 0) { free(p); close(fd); return false; }
		got += (size_t)r;
	}
	close(fd);
	*data = p; *len = got;
	return true;
}

static void write_cache(const char *dir, const char *name, const uint8_t *data, size_t len)
{
	char tmp[1100], fin[1100];
	int fd;
	size_t put = 0;

	if (dir[0] == '-' || !dir[0]) return;
	{   /* mkdir -p */
		char path[1000];

		snprintf(path, sizeof path, "%s", dir);
		for (char *q = path + 1; *q; q++) if (*q == '/') { *q = 0; mkdir(path, 0777); *q = '/'; }
		mkdir(path, 0777);
	}
	snprintf(fin, sizeof fin, "%s/%s.vmfb", dir, name);
	snprintf(tmp, sizeof tmp, "%s/.%s.%d.tmp", dir, name, (int)getpid());
	fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0666);
	if (fd < 0) return;
	while (put < len) {
		ssize_t w = write(fd, data + put, len - put);

		if (w <= 0) { close(fd); unlink(tmp); return; }
		put += (size_t)w;
	}
	close(fd);
	if (rename(tmp, fin) != 0) unlink(tmp);
}

/* ---- translating and compiling a program (or a part of it) for a device ---- */

void ir_built_free(built *b)
{
	hlo_module_free(&b->hm);
	if (b->flags) efree(b->flags);
	if (b->vmfb) free(b->vmfb);
	memset(b, 0, sizeof *b);
}

/* 4-bit tensors as their bytes, unpacked in the module (hlo_opts.unpack4): Vulkan (no 4-bit types); SKEIN_IREE_UNPACK4=1/0 decides for every device */
static bool unpack4_on(const ir_dev *d)
{
	const char *e = getenv("SKEIN_IREE_UNPACK4");

	if (e && *e) return *e == '1';
	return d->kind == IR_VULKAN;
}

/* Fills `b`: the module for the steps on the device (translated, then loaded from the disk cache or compiled). false after the error. */
bool ir_build(const sk_program *p, const int32_t *steps, uint32_t n, const int32_t *outs, uint32_t nout, const uint8_t *out_storage, const uint8_t *consume, ir_dev *d, bool checks, bool half_cpu, const ic_opts *copt, const char *cache_dir, built *b)
{
	bool exact_half = copt->exact_half;
	hlo_opts ho;
	char err[1200], path[1200];
	smart_str flags = {0}, named = {0};

	memset(b, 0, sizeof *b);
	ir_vulkan_check_fz(d);
	memset(&ho, 0, sizeof ho);
	ho.checks = checks;
	ho.exact_half = exact_half;
	ho.half_native = d->kind != IR_CPU || half_cpu;
	ho.soft_bf16 = d->kind == IR_CPU;
	/* one sort dispatch sorts its axis in workgroup memory on a GPU (CUDA's limit, about 160 KB on Ampere, is reached by a vocabulary of 49,152 Float32
	 * keys; Vulkan guarantees 16 KB, NVIDIA and AMD give 48 to 64 KB) and on the stack on the CPU (32 KB): longer axes are sorted in chunks (topk) */
	ho.sort_chunk = d->kind == IR_CUDA ? 16384 : d->kind == IR_CPU ? 2048 : 4096;
	ho.reduce_barrier = d->kind != IR_CPU;   /* Vulkan: the argmax fused into one dispatch does not compile (workgroup memory of indices) */
	ho.int_reduce_float = d->kind != IR_CPU;
	ho.unpack4 = unpack4_on(d);
	ho.split_k = d->kind != IR_CPU && !(getenv("SKEIN_IREE_SPLIT_K") && !strcmp(getenv("SKEIN_IREE_SPLIT_K"), "0"));
	ho.expand_unknown = d->kind != IR_CUDA;
	ho.out_storage = out_storage;
	ho.consume = consume;   /* IREE's CUDA code for an index select fused with a slice is wrong (reproduced with iree-run-module), and it crashes on a stablehlo.if: CUDA assumes equal sizes */
	if (!hlo_translate(p, steps, n, outs, nout, &ho, &b->hm, err, sizeof err)) return ir_fail(SK_E_VALUE, "The iree backend cannot translate this graph: %s", err);
	if (getenv("SKEIN_IREE_DUMP_MLIR")) {   /* debugging: every module's StableHLO, numbered in order, for iree-compile */
		static int seq;
		char dp[1100];
		FILE *df;

		snprintf(dp, sizeof dp, "%s/m%03d-%s.mlir", getenv("SKEIN_IREE_DUMP_MLIR"), seq++, d->kind == IR_CPU ? "cpu" : d->kind == IR_CUDA ? "cuda" : d->kind == IR_VULKAN ? "vulkan" : "gpu");
		if ((df = fopen(dp, "w"))) { fwrite(b->hm.text.s ? ZSTR_VAL(b->hm.text.s) : "", 1, b->hm.text.s ? ZSTR_LEN(b->hm.text.s) : 0, df); fclose(df); }
	}
	ic_flags(d, copt, &flags);
	if (d->kind == IR_CPU && b->hm.libm64) smart_str_appends(&flags, "--iree-llvmcpu-link-embedded=false\n");   /* Float64 math: needs the system's libm and linker */
	if (d->kind == IR_CPU && (!copt->cpu || !strcmp(copt->cpu, "host"))) { smart_str_appends(&flags, "#cpu="); smart_str_appends(&flags, host_cpu_id()); }
	if (exact_half) smart_str_appends(&flags, "\n#exact_half");
	smart_str_appends(&flags, "\n#runtime=" IR_RUNTIME_VERSION "\n#abi=3");
	smart_str_0(&flags);
	b->flags = estrndup(ZSTR_VAL(flags.s), ZSTR_LEN(flags.s));
	smart_str_free(&flags);
	ir_sha256_hex(b->flags, strlen(b->flags), ZSTR_VAL(b->hm.text.s), ZSTR_LEN(b->hm.text.s), b->key);
	snprintf(b->modname, sizeof b->modname, "m%.12s", b->key);
	if (getenv("SKEIN_IREE_DUMP")) {   /* debugging: the StableHLO of every module, by cache key */
		char dp[1200];
		FILE *f;

		snprintf(dp, sizeof dp, "%s/%s.mlir", getenv("SKEIN_IREE_DUMP"), b->key);
		if ((f = fopen(dp, "w"))) { fwrite(ZSTR_VAL(b->hm.text.s), 1, ZSTR_LEN(b->hm.text.s), f); fclose(f); }
	}
	snprintf(path, sizeof path, "%s/%s.vmfb", cache_dir, b->key);
	if (cache_dir[0] != '-' && read_file(path, &b->vmfb, &b->vlen)) { b->from_cache = true; return true; }
	{   /* the module is called after its key: the context of a device holds many modules */
		const char *t = ZSTR_VAL(b->hm.text.s);

		smart_str_appends(&named, "module @");
		smart_str_appends(&named, b->modname);
		smart_str_appends(&named, t + strlen("module @m"));
		smart_str_0(&named);
	}
	if (!ic_compile(ZSTR_VAL(named.s), ZSTR_LEN(named.s), b->flags, &b->vmfb, &b->vlen, err, sizeof err)) {
		char e2[1300];

		snprintf(e2, sizeof e2, "[module %.12s] %s", b->key, err);
		ir_fail(SK_E_BACKEND, "%s", e2);
		smart_str_free(&named);
		return false;
	}
	smart_str_free(&named);
	write_cache(cache_dir, b->key, b->vmfb, b->vlen);
	return true;
}

/* ---- segments ---- */

static void seg_add_slot(int32_t **arr, uint32_t *n, int32_t slot)
{
	for (uint32_t i = 0; i < *n; i++) if ((*arr)[i] == slot) return;
	*arr = erealloc(*arr, (*n + 1) * sizeof(int32_t));
	(*arr)[(*n)++] = slot;
}

/* Cuts the program into segments: runs of ordinary steps (CONSTANT steps are arguments) and the external nodes of ours. false after the error. */
static bool build_segments(plan *pl)
{
	const sk_program *p = pl->prog;
	int32_t *seg_of = emalloc((p->nsteps + 1) * sizeof(int32_t));
	int cur = -1;

	for (uint32_t i = 0; i < p->nsteps; i++) seg_of[i] = -1;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];

		if (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT) continue;
		if (s->op == SKOP_EXTERNAL) {
			ir_module *m = ir_module_of_step(s);

			if (!m) { if (sk_last_error()->status == SK_OK) ir_fail(SK_E_UNSUPPORTED, "The iree backend cannot run the external node '%s'", s->name ? s->name : "?"); efree(seg_of); return false; }
			pl->segs = erealloc(pl->segs, (pl->nseg + 1) * sizeof(seg));
			memset(&pl->segs[pl->nseg], 0, sizeof(seg));
			pl->segs[pl->nseg].kind = SEG_LOADED;
			pl->segs[pl->nseg].mod = m;
			seg_add_slot(&pl->segs[pl->nseg].steps, &pl->segs[pl->nseg].nsteps, (int32_t)i);
			seg_of[i] = (int32_t)pl->nseg++;
			cur = -1;
			continue;
		}
		if (s->op == SKOP_RESULT) { seg_of[i] = seg_of[s->operands[0]]; continue; }
		if (cur < 0) {
			pl->segs = erealloc(pl->segs, (pl->nseg + 1) * sizeof(seg));
			memset(&pl->segs[pl->nseg], 0, sizeof(seg));
			pl->segs[pl->nseg].kind = SEG_MODULE;
			cur = (int)pl->nseg++;
		}
		seg_add_slot(&pl->segs[cur].steps, &pl->segs[cur].nsteps, (int32_t)i);
		seg_of[i] = cur;
	}
	/* what each segment must hand on: slots of its steps used by a later segment, or an output of the program */
	pl->last_use = emalloc((p->nsteps + 1) * sizeof(int32_t));
	for (uint32_t i = 0; i < p->nsteps; i++) pl->last_use[i] = -1;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];

		if (seg_of[i] < 0 || s->kind != SK_STEP_OP) continue;
		if (s->op == SKOP_RESULT) continue;
		for (uint32_t j = 0; j < s->noperands; j++) {
			int32_t o = s->operands[j];

			if (seg_of[o] < 0) continue;
			if (pl->last_use[o] < seg_of[i]) pl->last_use[o] = seg_of[i];
			if (seg_of[o] != seg_of[i] || p->steps[o].op == SKOP_RESULT) {
				if (p->steps[o].op == SKOP_RESULT) { seg *os = &pl->segs[seg_of[o]]; seg_add_slot(&os->outs, &os->nouts, o); }
				else { seg *os = &pl->segs[seg_of[o]]; seg_add_slot(&os->outs, &os->nouts, o); }
			}
		}
	}
	for (uint32_t k = 0; k < p->noutputs; k++) {
		int32_t o = p->outputs[k];

		if (seg_of[o] >= 0) { seg *os = &pl->segs[seg_of[o]]; seg_add_slot(&os->outs, &os->nouts, o); pl->last_use[o] = (int32_t)pl->nseg; }
	}
	for (uint32_t i = 0; i < pl->nseg; i++) {
		seg *s = &pl->segs[i];

		if (s->kind == SEG_LOADED) {
			s->out_idx = emalloc((s->nouts ? s->nouts : 1) * sizeof(int32_t));
			for (uint32_t k = 0; k < s->nouts; k++) s->out_idx[k] = (int32_t)p->steps[s->outs[k]].iv[0];
		}
	}
	pl->segmented = pl->nseg != 1 || pl->segs[0].kind != SEG_MODULE;
	efree(seg_of);
	return true;
}

/* ---- variants ---- */

static variant *get_variant(plan *pl, seg *sg, ir_dev *d, uint64_t smask, uint64_t cmask)
{
	variant *v;
	char err[1200];
	bool reused;

	{   /* for tests of the fallback: SKEIN_IREE_FAIL_DEVICE=<device name> makes every stage on that device fail */
		const char *f = getenv("SKEIN_IREE_FAIL_DEVICE");

		if (f && !strcmp(f, d->name)) { ir_fail(SK_E_BACKEND, "%s", "simulated failure (SKEIN_IREE_FAIL_DEVICE)"); return NULL; }
	}
	pthread_mutex_lock(&pl->lock);
	for (uint32_t i = 0; i < sg->nvars; i++) if (sg->vars[i]->dev == d && sg->vars[i]->smask == smask && sg->vars[i]->cmask == cmask) { v = sg->vars[i]; pthread_mutex_unlock(&pl->lock); return v; }
	v = ecalloc(1, sizeof *v);
	v->dev = d;
	v->smask = smask;
	v->cmask = cmask;
	if (sg->kind == SEG_LOADED) {
		ir_module *m = sg->mod;
		const sk_step *es = &pl->prog->steps[sg->steps[0]];

		if (d->kind != m->kind) { ir_fail(SK_E_VALUE, "The module was compiled for %s but runs on %s", ir_kind_name(m->kind), d->name); goto fail; }
		v->sess = ir_session_new(d, m->vmfb, m->vlen, m->modname, &reused, err, sizeof err);
		if (!v->sess) { ir_fail(SK_E_BACKEND, "%s", err); goto fail; }
		v->narg = es->noperands;
		v->arg_slot = NULL;
		v->nout = m->nout;
		v->nchk = m->nchk;
		v->chk_msg = m->chk_msg;
		v->keep_vmfb = true;
	} else {
		built b;
		uint8_t sto[64];
		bool any = false;

		uint8_t *cons = NULL;

		for (uint32_t k = 0; k < sg->nouts && k < 64; k++) { sto[k] = (uint8_t)(smask >> k & 1); any |= sto[k] != 0; }
		if (cmask) {
			cons = ecalloc(pl->prog->nsteps, 1);
			for (uint32_t s = 0; s < pl->prog->nsteps; s++) if (pl->prog->steps[s].kind == SK_STEP_INPUT && pl->prog->steps[s].index < 64 && (cmask >> pl->prog->steps[s].index & 1)) cons[s] = 1;
		}
		if (!ir_build(pl->prog, sg->steps, sg->nsteps, sg->outs, sg->nouts, any ? sto : NULL, cons, d, pl->checks, pl->half_cpu, &pl->copt, pl->cache_dir, &b)) { efree(cons); goto fail; }
		efree(cons);
		v->sess = ir_session_new(d, b.vmfb, b.vlen, b.modname, &reused, err, sizeof err);
		if (!v->sess && b.from_cache) {   /* stale (another IREE version) or damaged: compile again */
			char path[1200];

			snprintf(path, sizeof path, "%s/%s.vmfb", pl->cache_dir, b.key);
			unlink(path);
			free(b.vmfb); b.vmfb = NULL;
			{
				smart_str named = {0};
				const char *t = ZSTR_VAL(b.hm.text.s);

				smart_str_appends(&named, "module @"); smart_str_appends(&named, b.modname); smart_str_appends(&named, t + strlen("module @m")); smart_str_0(&named);
				if (!ic_compile(ZSTR_VAL(named.s), ZSTR_LEN(named.s), b.flags, &b.vmfb, &b.vlen, err, sizeof err)) { smart_str_free(&named); ir_fail(SK_E_BACKEND, "%s", err); ir_built_free(&b); goto fail; }
				smart_str_free(&named);
			}
			write_cache(pl->cache_dir, b.key, b.vmfb, b.vlen);
			v->sess = ir_session_new(d, b.vmfb, b.vlen, b.modname, &reused, err, sizeof err);
		}
		if (!v->sess) { ir_fail(SK_E_BACKEND, "%s", err); ir_built_free(&b); goto fail; }
		v->hm = b.hm;
		memset(&b.hm, 0, sizeof b.hm);
		v->own_hm = true;
		v->vmfb = b.vmfb;
		v->keep_vmfb = !reused;
		if (!reused) ir_dev_keep(d, b.vmfb);   /* IREE keeps pointers into a loaded module: its bytes live as long as the device */
		b.vmfb = NULL;
		v->narg = v->hm.narg;
		v->arg_slot = v->hm.arg_slot;
		v->nout = v->hm.nout;
		v->nchk = v->hm.nchk;
		v->chk_msg = v->hm.chk_msg;
		ir_built_free(&b);
	}
	v->pview = ecalloc(v->narg ? v->narg : 1, sizeof(void *));
	v->sbits = ecalloc(v->narg ? v->narg : 1, sizeof(uint64_t));
	v->sset = ecalloc(v->narg ? v->narg : 1, 1);
	sg->vars = erealloc(sg->vars, (sg->nvars + 1) * sizeof(variant *));
	sg->vars[sg->nvars++] = v;
	pthread_mutex_unlock(&pl->lock);
	return v;
fail:
	variant_free(v);
	pthread_mutex_unlock(&pl->lock);
	return NULL;
}

/* ---- arguments ---- */

static void free_cb(void *p) { free(p); }

/* a host tensor as a contiguous, 64-byte aligned region: *tmp is a malloc'd copy where the tensor is not (else NULL) */
static void host_region(const DLManagedTensorVersioned *t, uint8_t **data, size_t *len, void **tmp)
{
	int64_t count;
	bool contiguous = ir_contiguous(t, &count);
	uint8_t *p = (uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;

	*tmp = NULL;
	*len = ir_bytes(ir_dtype_of(t), count);
	if ((contiguous || ir_packed(ir_dtype_of(t))) && ((uintptr_t)p & 63) == 0) { *data = p; return; }   /* (packed tensors are always contiguous) */
	*tmp = *data = aligned_alloc(64, ((*len ? *len : 1) + 63) & ~(size_t)63);
	ir_gather(t, *data);
}

/* the buffer view of a tensor on `d`; NULL after the error. keep: the tensor cannot change while the plan lives, its device copy is kept in *keep */
typedef struct { const uint8_t *p; size_t n; } region;
typedef struct { region r[64]; uint32_t n; bool overflow; } regions;

static iree_hal_buffer_view_t *arg_view(ir_dev *d, const DLManagedTensorVersioned *t, iree_hal_buffer_view_t **keep, uint32_t argno, regions *imported)
{
	char err[400];
	iree_hal_buffer_view_t *v;
	ir_dev *sd;
	uint8_t *data;
	size_t len;
	void *tmp;
	int dt = ir_dtype_of(t);

	if (keep && *keep) { iree_hal_buffer_view_retain(*keep); return *keep; }
	if (dt < 0 || !hlo_element_type(dt)) { ir_fail(SK_E_TYPE, "The iree backend has no kernels for dtype %s", ir_dt_name(dt)); return NULL; }
	if (ir_packed(dt) && unpack4_on(d) && t->dl_tensor.ndim > 0) {   /* the bytes, [..., n/2] UInt8: the module unpacks them */
		DLManagedTensorVersioned bt = *t;
		int64_t shape[SK_MAX_NDIM];

		for (int i = 0; i < t->dl_tensor.ndim; i++) shape[i] = t->dl_tensor.shape[i];
		shape[t->dl_tensor.ndim - 1] = (shape[t->dl_tensor.ndim - 1] + 1) / 2;
		bt.dl_tensor.shape = shape;
		bt.dl_tensor.strides = NULL;
		bt.dl_tensor.dtype = (DLDataType){ kDLUInt, 8, 1 };
		bt.deleter = NULL;
		return arg_view(d, &bt, keep, argno, imported);
	}
	sd = ir_dev_of_tensor(t);
	if (sd == d) {
		v = ir_view_of_device_tensor(d, t, err, sizeof err);
		if (!v) { ir_fail(SK_E_VALUE, "Argument %u: %s", argno, err); return NULL; }
		return v;
	}
	if (sd) {   /* another IREE device (a stage of a placement runs elsewhere): through host memory */
		iree_hal_buffer_view_t *sv = ir_view_of_device_tensor(sd, t, err, sizeof err);
		size_t n2;
		void *mem;

		if (!sv) { ir_fail(SK_E_VALUE, "Argument %u: %s", argno, err); return NULL; }
		n2 = (size_t)iree_hal_buffer_view_byte_length(sv);
		mem = aligned_alloc(64, ((n2 ? n2 : 1) + 63) & ~(size_t)63);
		if (!ir_read(sd, iree_hal_buffer_view_buffer(sv), 0, mem, n2, err, sizeof err)) { free(mem); iree_hal_buffer_view_release(sv); ir_fail(SK_E_DEVICE, "%s", err); return NULL; }
		iree_hal_buffer_view_release(sv);
		v = ir_view_host(d, mem, n2, dt, t->dl_tensor.ndim, t->dl_tensor.shape, free_cb, mem, err, sizeof err);
		if (!v) { ir_fail(SK_E_DEVICE, "%s", err); return NULL; }
		return v;
	}
	if (!ir_is_host(t)) { ir_fail(SK_E_DEVICE, "Argument %u is on a device that the iree backend does not drive: move it with Tensor::to()", argno); return NULL; }
	host_region(t, &data, &len, &tmp);
	{
		bool constant = keep && (t->flags & DLPACK_FLAG_BITMASK_READ_ONLY);

		v = ir_view_host(d, data, len, dt, t->dl_tensor.ndim, t->dl_tensor.shape, tmp ? free_cb : NULL, tmp, err, sizeof err);
		if (!v) { ir_fail(SK_E_DEVICE, "Argument %u: %s", argno, err); return NULL; }
		if (constant && (d->kind != IR_CPU || tmp)) { iree_hal_buffer_view_retain(v); *keep = v; }   /* an upload or an aligned copy: once */
		if (d->kind == IR_CPU && !tmp && len) {   /* the caller's memory, imported: a result may be that memory (a reshape), which the caller may free */
			if (imported->n < 64) imported->r[imported->n++] = (region){ data, len }; else imported->overflow = true;
		}
	}
	return v;
}

static iree_hal_buffer_view_t *scalar_view(ir_dev *d, const sk_step *s, const sk_scalar *sc, uint32_t argno, variant *var)
{
	uint8_t *mem = aligned_alloc(64, 64);
	char err[400];
	iree_hal_buffer_view_t *v;
	uint64_t bits8 = 0;

	memset(mem, 0, 64);
	if (s->dtype == SK_BOOL || (s->dtype >= SK_INT8 && s->dtype <= SK_UINT64)) ir_convert(s->dtype == SK_BOOL || s->dtype <= SK_INT64 ? SK_INT64 : SK_UINT64, &sc->i, 1, s->dtype, mem, 1, 1);
	else ir_convert(SK_FLOAT64, &sc->d, 1, s->dtype, mem, 1, 1);
	memcpy(&bits8, mem, 8);
	if (var->sset[argno] && var->sbits[argno] == bits8 && var->pview[argno]) { free(mem); iree_hal_buffer_view_retain(var->pview[argno]); return var->pview[argno]; }
	v = ir_view_host(d, mem, ir_dt_size(s->dtype), s->dtype, 0, NULL, free_cb, mem, err, sizeof err);
	if (!v) { ir_fail(SK_E_DEVICE, "Scalar %u: %s", argno, err); return NULL; }
	if (d->kind != IR_CPU) {   /* a device copy is kept for the next run with the same value */
		if (var->pview[argno]) iree_hal_buffer_view_release(var->pview[argno]);
		iree_hal_buffer_view_retain(v);
		var->pview[argno] = v; var->sbits[argno] = bits8; var->sset[argno] = true;
	}
	return v;
}

/* ---- running ---- */

typedef struct { iree_hal_buffer_view_t *view; ir_dev *dev; } val_t;


typedef struct {
	plan *pl;
	const DLManagedTensorVersioned *const *params, *const *inputs;
	const sk_scalar *scalars;
	ir_dev *dev;
	val_t *env;
	seg *segs; uint32_t nseg; int32_t *last_use;   /* the segments of the plan when the run began (a re-plan makes new ones) */
	variant **vars;                    /* per segment */
	iree_hal_buffer_view_t ***pre;     /* per segment, per argument: the view made on the calling thread (NULL: the value comes from the environment) */
	char err[1200];
	bool failed;
	sk_status err_st;
	const char *check_msg;             /* the first check that failed */
	regions imported;                  /* host memory of the caller that the CPU device uses in place */
	DLManagedTensorVersioned **dst;    /* the destinations of the program's results (computeInto), or NULL */
	iree_hal_buffer_t ***sto;          /* per segment: the storage buffers of its results written in place (variant smask order) */
	uint32_t *nsto;
	bool *inplace;                     /* per program output: its destination was written by the module itself */
	ir_dev *cur_dev;                   /* the device of the segment being prepared or run (the one a failure belongs to) */
	int64_t t_call_ns;
	int64_t t_move_ns, moved_bytes; uint32_t nmoves;   /* transfers between devices (a pipeline's hand-overs) */
} rctx;

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static ir_dev *choose_device(plan *pl, const DLManagedTensorVersioned *const *params, uint32_t np, const DLManagedTensorVersioned *const *inputs, uint32_t ni)
{
	ir_dev *d = NULL;

	for (uint32_t i = 0; i < np + ni; i++) {
		const DLManagedTensorVersioned *t = i < np ? params[i] : inputs[i - np];
		ir_dev *x = t ? ir_dev_of_tensor(t) : NULL;

		if (x) {
			if (d && d != x) { ir_fail(SK_E_VALUE, "The tensors are on different devices (%s and %s): move them with Tensor::to()", d->name, x->name); return NULL; }
			d = x;
		}
	}
	if (d) return d;
	if (pl->target[0]) {
		d = ir_dev_find(pl->target);
		if (!d) ir_fail(SK_E_VALUE, "The iree backend has no device '%s' (Skein\\iree\\devices() lists them)", pl->target);
		return d;
	}
	d = ir_cpu_dev();
	if (!d) ir_fail(SK_E_BACKEND, "The IREE runtime has no CPU driver");
	return d;
}

/* the argument `slot` of a segment on device d, from the arguments prepared earlier, or the environment (moved to d if it is elsewhere) */
static iree_hal_buffer_view_t *move_view(rctx *rc, val_t *v, ir_dev *to)
{
	size_t len;
	void *tmp;
	iree_hal_buffer_view_t *nv;
	int dt = ir_dtype_from_element(iree_hal_buffer_view_element_type(v->view)), nd = (int)iree_hal_buffer_view_shape_rank(v->view);
	int64_t shape[SK_MAX_NDIM];
	double t_start;

	if (v->dev == to) { iree_hal_buffer_view_retain(v->view); return v->view; }
	t_start = now_ms();
	len = (size_t)iree_hal_buffer_view_byte_length(v->view);
	for (int i = 0; i < nd; i++) shape[i] = (int64_t)iree_hal_buffer_view_shape_dim(v->view, (iree_host_size_t)i);
	tmp = aligned_alloc(64, ((len ? len : 1) + 63) & ~(size_t)63);
	if (!ir_read(v->dev, iree_hal_buffer_view_buffer(v->view), 0, tmp, len, rc->err, sizeof rc->err)) { free(tmp); rc->failed = true; rc->err_st = SK_E_BACKEND; return NULL; }
	nv = ir_view_host(to, tmp, len, dt, nd, shape, free_cb, tmp, rc->err, sizeof rc->err);
	if (!nv) { rc->failed = true; rc->err_st = SK_E_BACKEND; }
	rc->t_move_ns += (int64_t)((now_ms() - t_start) * 1e6); rc->moved_bytes += (int64_t)len; rc->nmoves++;
	return nv;
}

/* whether input ii is in the memory of a destination of the run (computeInto into the input itself: a KV cache) */
static bool input_is_destination(rctx *rc, uint32_t ii)
{
	const DLManagedTensorVersioned *in = rc->inputs[ii];
	const uint8_t *a;

	if (!rc->dst || !in) return false;
	a = (const uint8_t *)in->dl_tensor.data + in->dl_tensor.byte_offset;
	for (uint32_t j = 0; j < rc->pl->prog->noutputs; j++) {
		const DLManagedTensorVersioned *t = rc->dst[j];

		if (t && t->dl_tensor.device.device_type == in->dl_tensor.device.device_type && (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset == a) return true;
	}
	return false;
}

/* What must happen on the calling thread (errors are reported there): the segments' variants and their host arguments. false after the error. */
static bool prepare(rctx *rc)
{
	plan *pl = rc->pl;
	const sk_program *p = pl->prog;

	rc->vars = ecalloc(rc->nseg, sizeof(variant *));
	rc->pre = ecalloc(rc->nseg, sizeof(void *));
	rc->sto = ecalloc(rc->nseg, sizeof(void *));
	rc->nsto = ecalloc(rc->nseg, sizeof(uint32_t));
	rc->inplace = ecalloc(p->noutputs ? p->noutputs : 1, 1);
	for (uint32_t si = 0; si < rc->nseg; si++) {
		seg *sg = &rc->segs[si];
		ir_dev *d = sg->dev ? sg->dev : rc->dev;
		variant *v;
		const sk_step *es = sg->kind == SEG_LOADED ? &p->steps[sg->steps[0]] : NULL;

		uint64_t smask = 0, cmask = 0;
		int32_t sj[64];

		rc->cur_dev = d;
		if (!ir_open(d, rc->err, sizeof rc->err)) return ir_fail(SK_E_DEVICE, "%s", rc->err);
		/* results that go to a destination on this device (computeInto): the module writes them there, no copy afterwards (the KV cache of a decode
		 * step stays where it is). SKEIN_IREE_NO_INPLACE=1: always copied */
		if (rc->dst && sg->kind == SEG_MODULE && d->kind != IR_CPU && !getenv("SKEIN_IREE_NO_INPLACE")) {
			for (uint32_t k = 0; k < sg->nouts && k < 64; k++) {
				const sk_step *os = &p->steps[sg->outs[k]];
				bool st = os->ndim <= SK_MAX_NDIM;

				sj[k] = -1;
				for (int a = 0; a < os->ndim; a++) if (os->dims[a] < 0) st = false;
				for (uint32_t j = 0; j < p->noutputs && st; j++) {
					DLManagedTensorVersioned *t = rc->dst[j];
					int64_t cnt;
					bool same = t && p->outputs[j] == sg->outs[k] && !rc->inplace[j] && ir_dev_of_tensor(t) == d && ir_dtype_of(t) == os->dtype && t->dl_tensor.ndim == os->ndim && ir_contiguous(t, &cnt);

					for (int a = 0; same && a < os->ndim; a++) same = t->dl_tensor.shape[a] == os->dims[a];
					if (same) {
						/* the destination is the memory of an input (a KV cache: past in, present out): that input is given to the module to update in
						 * place, and the result comes back in it; else the module writes the result into the destination */
						int alias = -1;

						for (uint32_t ii = 0; ii < p->ninputs && ii < 64 && alias < 0; ii++) {
							const DLManagedTensorVersioned *in = rc->inputs[ii];

							if (in && ir_dev_of_tensor(in) == d && (const uint8_t *)in->dl_tensor.data + in->dl_tensor.byte_offset == (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset) alias = (int)ii;
						}
						if (alias >= 0) cmask |= 1ull << alias;
						else { smask |= 1ull << k; sj[k] = (int32_t)j; rc->inplace[j] = true; }
						break;
					}
				}
			}
		}
		v = get_variant(pl, sg, d, smask, cmask);
		if (!v) return false;
		rc->vars[si] = v;
		if (smask) {
			rc->sto[si] = ecalloc(64, sizeof(void *));
			for (uint32_t k = 0; k < sg->nouts && k < 64; k++) if (smask >> k & 1) {
				iree_hal_buffer_view_t *bv = ir_view_of_device_tensor(d, rc->dst[sj[k]], rc->err, sizeof rc->err);

				if (!bv) return ir_fail(SK_E_DEVICE, "%s", rc->err);
				rc->sto[si][rc->nsto[si]] = iree_hal_buffer_view_buffer(bv);
				iree_hal_buffer_retain(rc->sto[si][rc->nsto[si]++]);
				iree_hal_buffer_view_release(bv);
			}
		}
		rc->pre[si] = ecalloc(v->narg ? v->narg : 1, sizeof(void *));
		for (uint32_t i = 0; i < v->narg; i++) {
			int32_t slot = es ? es->operands[i] : v->arg_slot[i];
			const sk_step *s = &p->steps[slot];

			if (s->kind == SK_STEP_PARAM) rc->pre[si][i] = arg_view(d, rc->params[s->index], &v->pview[i], i, &rc->imported);
			else if (s->kind == SK_STEP_INPUT) rc->pre[si][i] = arg_view(d, rc->inputs[s->index], NULL, i, &rc->imported);
			else if (s->kind == SK_STEP_OP && s->op == SKOP_CONSTANT) rc->pre[si][i] = scalar_view(d, s, &rc->scalars[s->index], i, v);
			else continue;   /* a value of an earlier segment */
			if (!rc->pre[si][i]) return false;
			if (sg->kind == SEG_MODULE && v->hm.arg_mutable && v->hm.arg_mutable[i] && !(s->kind == SK_STEP_INPUT && input_is_destination(rc, s->index))) {
				/* IREE writes an argument that is the base of an update in place: the caller's tensor (or the kept copy of a captured one) is not
				 * to change, so the module gets a copy. An input that is also the destination of a result (a KV cache) is updated where it is. */
				iree_hal_buffer_view_t *cl = ir_view_clone(d, rc->pre[si][i], rc->err, sizeof rc->err);

				if (getenv("SKEIN_IREE_DEBUG")) fprintf(stderr, "iree: argument %u (slot %d, %s) given a copy: the module may write it\n", i, slot, s->kind == SK_STEP_PARAM ? "captured" : "input");

				iree_hal_buffer_view_release(rc->pre[si][i]);
				rc->pre[si][i] = cl;
				if (!cl) return ir_fail(SK_E_DEVICE, "%s", rc->err);
			}
		}
	}
	return true;
}

/* The IREE work: no PHP, may run on another thread. */
static void execute(rctx *rc)
{
	plan *pl = rc->pl;
	const sk_program *p = pl->prog;

	for (uint32_t si = 0; si < rc->nseg && !rc->failed; si++) {
		seg *sg = &rc->segs[si];
		variant *v = rc->vars[si];
		ir_dev *d = v->dev;

		rc->cur_dev = d;
		const sk_step *es = sg->kind == SEG_LOADED ? &p->steps[sg->steps[0]] : NULL;
		uint32_t nout = sg->kind == SEG_LOADED ? v->nout : sg->nouts, total;
		iree_hal_buffer_view_t **in = ecalloc(v->narg ? v->narg : 1, sizeof(void *)), **out;
		uint32_t got_in = 0;
		bool ok = true;

		for (uint32_t i = 0; i < v->narg && ok; i++) {
			int32_t slot = es ? es->operands[i] : v->arg_slot[i];

			if (rc->pre[si][i]) { in[i] = rc->pre[si][i]; rc->pre[si][i] = NULL; }
			else if (rc->env[slot].view) in[i] = move_view(rc, &rc->env[slot], d);
			else { snprintf(rc->err, sizeof rc->err, "iree: the value %d of the program is not available", slot); rc->failed = true; rc->err_st = SK_E_INTERNAL; ok = false; break; }
			if (!in[i]) { ok = false; break; }
			got_in++;
		}
		total = nout + (v->nchk ? 1 : 0);
		out = ecalloc(total ? total : 1, sizeof(void *));
		if (ok) {
			double t0 = now_ms();

			if (!ir_call(v->sess, in, v->narg, rc->sto[si], rc->nsto[si], out, total, rc->err, sizeof rc->err)) {
				rc->failed = true; rc->err_st = SK_E_BACKEND; ok = false;
				if (d->kind == IR_CUDA && strstr(rc->err, "CUDA error")) d->failed = true;   /* the context is poisoned */
			}
			rc->t_call_ns += (int64_t)((now_ms() - t0) * 1e6);
		}
		char shp[1500]; shp[0] = 0;
		if (getenv("SKEIN_IREE_DEBUG")) for (uint32_t i = 0; i < got_in; i++) {
			size_t n = strlen(shp); iree_host_size_t r = iree_hal_buffer_view_shape_rank(in[i]);
			n += snprintf(shp + n, sizeof shp - n, " a%u[", i);
			for (iree_host_size_t k = 0; k < r && n < sizeof shp - 40; k++) n += snprintf(shp + n, sizeof shp - n, "%s%ld", k ? "x" : "", (long)iree_hal_buffer_view_shape_dim(in[i], k));
			if (n < sizeof shp - 4) strcat(shp, "]");
		}
		for (uint32_t i = 0; i < got_in; i++) iree_hal_buffer_view_release(in[i]);
		efree(in);
		if (ok && v->nchk) {   /* the checks: a Bool vector, read back */
			iree_hal_buffer_view_t *cv = out[total - 1];
			int32_t *bits = malloc(v->nchk * sizeof(int32_t));

			if (!ir_read(d, iree_hal_buffer_view_buffer(cv), 0, bits, v->nchk * sizeof(int32_t), rc->err, sizeof rc->err)) { rc->failed = true; rc->err_st = SK_E_BACKEND; ok = false; }
			else for (uint32_t k = 0; k < v->nchk; k++) if (!bits[k]) { if (getenv("SKEIN_IREE_DEBUG")) fprintf(stderr, "iree check failed: segment %u on %s: check %u of %u: %s; args%s\n", si, d->name, k, v->nchk, v->chk_msg[k], shp); if (!rc->check_msg) rc->check_msg = v->chk_msg[k]; }
			free(bits);
			iree_hal_buffer_view_release(cv);
			out[total - 1] = NULL;
		}
		if (ok && sg->kind == SEG_MODULE) {
			for (uint32_t k = 0; k < nout; k++) { rc->env[sg->outs[k]].view = out[k]; rc->env[sg->outs[k]].dev = d; out[k] = NULL; }
		} else if (ok) {
			for (uint32_t k = 0; k < sg->nouts; k++) {
				int32_t oi = sg->out_idx[k];

				if ((uint32_t)oi < nout && out[oi]) { iree_hal_buffer_view_retain(out[oi]); rc->env[sg->outs[k]].view = out[oi]; rc->env[sg->outs[k]].dev = d; }
			}
		}
		for (uint32_t k = 0; k < total; k++) if (out[k]) iree_hal_buffer_view_release(out[k]);
		efree(out);
		if (rc->check_msg) rc->failed = true, rc->err_st = SK_E_VALUE, snprintf(rc->err, sizeof rc->err, "%s", rc->check_msg);
		/* values that nothing later needs */
		for (uint32_t k = 0; k < sg->nouts && !rc->failed; k++) {
			int32_t slot = sg->outs[k];

			if (rc->last_use[slot] >= 0 && rc->last_use[slot] <= (int32_t)si && rc->env[slot].view) { iree_hal_buffer_view_release(rc->env[slot].view); rc->env[slot].view = NULL; }
		}
	}
}

static void rc_release(rctx *rc)
{
	plan *pl = rc->pl;

	if (rc->env) {
		for (uint32_t i = 0; i < pl->prog->nsteps; i++) if (rc->env[i].view) iree_hal_buffer_view_release(rc->env[i].view);
		efree(rc->env);
	}
	if (rc->pre) {
		for (uint32_t si = 0; si < rc->nseg; si++) {
			if (rc->pre[si] && rc->vars && rc->vars[si]) for (uint32_t i = 0; i < rc->vars[si]->narg; i++) if (rc->pre[si][i]) iree_hal_buffer_view_release(rc->pre[si][i]);
			if (rc->pre[si]) efree(rc->pre[si]);
		}
		efree(rc->pre);
	}
	if (rc->vars) efree(rc->vars);
	if (rc->sto) {
		for (uint32_t si = 0; si < rc->nseg; si++) if (rc->sto[si]) { for (uint32_t i = 0; i < rc->nsto[si]; i++) iree_hal_buffer_release(rc->sto[si][i]); efree(rc->sto[si]); }
		efree(rc->sto); efree(rc->nsto);
	}
	if (rc->inplace) efree(rc->inplace);
	rc->env = NULL; rc->pre = NULL; rc->vars = NULL; rc->sto = NULL; rc->nsto = NULL; rc->inplace = NULL;
}

/* the status and message of a failed execution */
static sk_status rc_error(rctx *rc, char *msg, size_t n)
{
	if (rc->err_st == SK_E_BACKEND && strstr(rc->err, "buffer_view.assert") && strstr(rc->err, "shape dimension")) {
		/* an argument whose dimension of unknown size was assumed to equal another operand's (CUDA: see hlo.c) */
		snprintf(msg, n, "The iree backend cannot translate this graph for this device: a dimension of unknown size had to be broadcast from 1, which the compiled module assumed equal (%.600s)", rc->err);
		return SK_E_VALUE;
	}
	snprintf(msg, n, "%s", rc->err);
	return rc->err_st ? rc->err_st : SK_E_BACKEND;
}

static sk_status rc_fail(rctx *rc)
{
	char msg[1400];
	sk_status st = rc_error(rc, msg, sizeof msg);

	ir_host->fail(st, msg);
	return st;
}

/* copies a result into a destination tensor (a device copy where both are on the same device) */
static sk_status copy_view_into(DLManagedTensorVersioned *dst, iree_hal_buffer_view_t *view, ir_dev *vd)
{
	DLManagedTensorVersioned *t;
	sk_status st;

	iree_hal_buffer_view_retain(view);
	t = ir_tensor_from_view(vd, view);
	if (!t) return last_st();
	if (getenv("SKEIN_IREE_DEBUG2")) fprintf(stderr, "copy %p+%llu -> %p+%llu dev %p %p\n", t->dl_tensor.data, (unsigned long long)t->dl_tensor.byte_offset, dst->dl_tensor.data, (unsigned long long)dst->dl_tensor.byte_offset, (void *)ir_dev_of_tensor(dst), (void *)vd);
	if (ir_dev_of_tensor(dst) == vd && (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset == (const uint8_t *)dst->dl_tensor.data + dst->dl_tensor.byte_offset) {
		t->deleter(t);   /* the result is in the destination already (an input updated in place) */
		return SK_OK;
	}
	if (ir_is_host(t) && ir_is_host(dst)) {   /* both in host memory (the CPU device): element by element */
		int dt = ir_dtype_of(t);
		int64_t count;
		uint8_t *tmp;

		ir_contiguous(t, &count);
		tmp = malloc(ir_bytes(dt, count) + 1);
		ir_gather(t, tmp);
		ir_scatter(dst, tmp);
		free(tmp);
		st = SK_OK;
	} else st = ir_copy(dst, t);
	if (st == SK_E_UNSUPPORTED) st = (ir_fail(SK_E_DEVICE, "The destination is on a device that the iree backend does not drive"), SK_E_DEVICE);
	t->deleter(t);
	return st;
}

static bool overlaps(const regions *im, const DLManagedTensorVersioned *t)
{
	const uint8_t *p = (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
	int64_t count;
	size_t n;

	ir_contiguous(t, &count);
	n = ir_bytes(ir_dtype_of(t), count);
	for (uint32_t i = 0; i < im->n; i++) if (p < im->r[i].p + im->r[i].n && im->r[i].p < p + n) return true;
	return false;
}

/* the program's results: new tensors in the empty slots, copies into the given destinations */
static sk_status rc_outputs(rctx *rc, DLManagedTensorVersioned **outputs)
{
	const sk_program *p = rc->pl->prog;
	uint32_t made = 0;

	for (uint32_t k = 0; k < p->noutputs; k++) {
		val_t *v = &rc->env[p->outputs[k]];
		sk_status st = SK_OK;

		if (!v->view) st = (ir_fail(SK_E_INTERNAL, "iree: output %u of the program was not produced", k), SK_E_INTERNAL);
		else if (outputs[k] && rc->inplace[k]) st = SK_OK;   /* the module wrote it there */
		else if (outputs[k]) {
			double tc = now_ms();
			st = copy_view_into(outputs[k], v->view, v->dev);
			if (getenv("SKEIN_IREE_DEBUG") && now_ms() - tc > 0.3) fprintf(stderr, "iree: output %u copied in %.2f ms (%lld bytes)\n", k, now_ms() - tc, (long long)iree_hal_buffer_view_byte_length(v->view));
		}
		else {
			iree_hal_buffer_view_retain(v->view);
			outputs[k] = ir_tensor_from_view(v->dev, v->view);
			if (!outputs[k]) st = last_st();
			else {
				made |= k < 32 ? 1u << k : 0;
				if (ir_is_host(outputs[k]) && (rc->imported.overflow || overlaps(&rc->imported, outputs[k]))) {   /* a result in the caller's memory: a copy of its own */
					DLManagedTensorVersioned *c = ir_host_copy(outputs[k]);

					outputs[k]->deleter(outputs[k]);
					outputs[k] = c;
				}
			}
		}
		if (st != SK_OK) {   /* what was made for this run is released; the slots stay empty */
			for (uint32_t j = 0; j < k && j < 32; j++) if (made >> j & 1) { outputs[j]->deleter(outputs[j]); outputs[j] = NULL; }
			return st;
		}
	}
	return SK_OK;
}

static bool any_empty(const DLManagedTensorVersioned *const *ts, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++) {
		if (!ts[i]) continue;
		for (int a = 0; a < ts[i]->dl_tensor.ndim; a++) if (ts[i]->dl_tensor.shape[a] == 0) return true;
	}
	return false;
}

/* Builds the segments of the plan once. */
static bool ensure_segments(plan *pl)
{
	bool ok = true;

	pthread_mutex_lock(&pl->lock);
	if (!pl->nseg) ok = build_segments(pl);
	pthread_mutex_unlock(&pl->lock);
	return ok;
}

static bool rc_init(rctx *rc, plan *pl, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars)
{
	memset(rc, 0, sizeof *rc);
	rc->pl = pl; rc->params = params; rc->inputs = inputs; rc->scalars = scalars;
	if (!ensure_segments(pl)) return false;
	rc->dev = choose_device(pl, params, pl->prog->nparams, inputs, pl->prog->ninputs);
	if (!rc->dev) return false;
	rc->segs = pl->segs; rc->nseg = pl->nseg; rc->last_use = pl->last_use;
	rc->env = ecalloc(pl->prog->nsteps ? pl->prog->nsteps : 1, sizeof(val_t));
	return true;
}

static sk_status bi_run(void *state, void *plan_, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	plan *pl = plan_;
	rctx rc;
	sk_status st = SK_OK;
	double t0, t1;

	if (any_empty(params, pl->prog->nparams) || any_empty(inputs, pl->prog->ninputs)) return SK_E_UNSUPPORTED;   /* the reference backend defines empty tensors */
	if (!rc_init(&rc, pl, params, inputs, scalars)) { rc_release(&rc); return last_st(); }
	rc.dst = outputs;
	t0 = now_ms();
	if (!prepare(&rc)) {
		st = last_st();
	} else {
		t1 = now_ms();
		execute(&rc);
		if (rc.failed && strstr(rc.err, "empty buffer range")) { rc_release(&rc); return SK_E_UNSUPPORTED; }   /* a result with a zero-length dimension (the Vulkan driver refuses to bind it): nothing was written */
		double t2 = now_ms();
		st = rc.failed ? rc_fail(&rc) : rc_outputs(&rc, outputs);
		if (getenv("SKEIN_IREE_DEBUG")) fprintf(stderr, "iree run: %u segments; prepare %.2f ms, execute %.2f ms (calls %.2f ms, %u transfers between devices: %.1f KB in %.2f ms), results %.2f ms\n", rc.nseg, t1 - t0, t2 - t1, rc.t_call_ns / 1e6, rc.nmoves, rc.moved_bytes / 1024.0, rc.t_move_ns / 1e6, now_ms() - t2);
	}
	rc_release(&rc);
	return st;
}

static bool bi_supports(void *state, const sk_program *p, char *why, size_t whylen)
{
	(void)state;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];

		if (s->kind == SK_STEP_OP && s->op == SKOP_EXTERNAL) {
			ir_module *m = ir_module_of_step(s);

			if (m) { ir_module_release(m); continue; }
			snprintf(why, whylen, "'%s' is an opaque external node: only the backend that names it can run it", s->name ? s->name : "external");
			return false;
		}
		if (s->kind == SK_STEP_OP && s->op == SKOP_RESULT) continue;
		if (!hlo_step_supported(p, i, why, whylen)) return false;
	}
	return true;
}

/* ---- asynchronous runs: the IREE work on a thread of its own; the results are made there too (no binding code is involved) ---- */

typedef struct {
	rctx rc;
	DLManagedTensorVersioned **outputs;
	sk_completion *done;
} actx;

static void *async_thread(void *p)
{
	actx *a = p;
	sk_completion *done = a->done;
	char msg[1400] = "";
	sk_status st = SK_OK;

	execute(&a->rc);
	if (a->rc.failed) {
		/* what the synchronous run does something about (a stage to place again, a result Vulkan cannot bind) is run again synchronously */
		if (strstr(a->rc.err, "empty buffer range")) st = SK_E_UNSUPPORTED;
		else st = rc_error(&a->rc, msg, sizeof msg);
	} else if ((st = rc_outputs(&a->rc, a->outputs)) != SK_OK) snprintf(msg, sizeof msg, "%s", sk_last_error()->message);
	rc_release(&a->rc);
	free(a);
	ir_host->complete(done, st, msg[0] ? msg : NULL);   /* the last thing this thread does for the run */
	return NULL;
}

static sk_status bi_run_async(void *state, void *plan_, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, sk_completion *done)
{
	plan *pl = plan_;
	actx *a;
	pthread_t th;
	pthread_attr_t at;

	(void)state;
	if (any_empty(params, pl->prog->nparams) || any_empty(inputs, pl->prog->ninputs)) return SK_E_UNSUPPORTED;
	a = ecalloc(1, sizeof *a);
	if (rc_init(&a->rc, pl, params, inputs, scalars)) a->rc.dst = outputs;
	if (!a->rc.pl || !a->rc.env || !prepare(&a->rc)) {   /* the synchronous run says it */
		rc_release(&a->rc); free(a);
		return SK_E_UNSUPPORTED;
	}
	a->outputs = outputs;
	a->done = done;
	pthread_attr_init(&at);
	pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
	if (pthread_create(&th, &at, async_thread, a) != 0) {
		pthread_attr_destroy(&at);
		rc_release(&a->rc); free(a);
		return SK_E_UNSUPPORTED;
	}
	pthread_attr_destroy(&at);
	return SK_OK;
}

/* ---- devices, transfers, registration ---- */

static sk_backend_device bi_devs[32];
static char bi_dev_names[32][48], bi_dev_phys[32][48];
static size_t bi_ndevs;
static pthread_mutex_t devs_lock = PTHREAD_MUTEX_INITIALIZER;

/* The devices are listed once they have been enumerated (Skein\iree\devices(), or the first use of a device by name): enumerating starts the GPU
 * drivers, which a process that never computes on one should not pay for. The host CPU is libskein's "cpu". */
void ir_publish_devices(void)
{
	uint32_t n = ir_discover();
	size_t j = 0;

	pthread_mutex_lock(&devs_lock);
	for (uint32_t i = 0; i < n && j < 32; i++) {
		ir_dev *d = ir_dev_at(i);

		if (!d || d->kind == IR_CPU) continue;
		snprintf(bi_dev_names[j], sizeof bi_dev_names[0], "%s", d->name);
		snprintf(bi_dev_phys[j], sizeof bi_dev_phys[0], "%s", d->phys);
		bi_devs[j].name = bi_dev_names[j];
		bi_devs[j].physical_id = bi_dev_phys[j];
		bi_devs[j].dlpack_device_type = kDLExtDev;
		bi_devs[j].dlpack_device_id = d->global;
		bi_devs[j].memory_bytes = d->mem_total;
		bi_devs[j].host_accessible = false;
		j++;
	}
	bi_ndevs = j;
	pthread_mutex_unlock(&devs_lock);
}

static sk_status bi_devices(void *state, const sk_backend_device **out, size_t *count)
{
	(void)state;
	if (!ir_discovered()) ir_publish_devices();   /* the first question about devices starts the GPU drivers */
	*out = bi_devs;
	*count = bi_ndevs;
	return SK_OK;
}

static sk_status bi_transfer(void *state, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out) { (void)state; return ir_transfer(src, dst_device, out); }
static sk_status bi_copy(void *state, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src) { (void)state; return ir_copy(dst, src); }
static void bi_shutdown(void *state) { (void)state; ir_shutdown(); }

/* IREE compiles primitives: it claims no named operation (libskein gives it their decompositions), only the nodes of its own compiled modules */
static bool bi_claims(void *state, const sk_program *p, uint32_t step, char *why, size_t whylen)
{
	ir_module *m;

	(void)state;
	if ((m = ir_module_of_step(&p->steps[step]))) { ir_module_release(m); return true; }
	if (why && whylen) snprintf(why, whylen, "IREE compiles the decomposition");
	return false;
}

sk_status ir_register(sk_register_backend_fn reg)
{
	sk_backend b;

	memset(&b, 0, sizeof b);
	b.struct_size = sizeof b;
	b.name = "iree";
	b.priority = 5;
	/* SKEIN_IREE_STATIC_SHAPES=1: modules specialised to the input shapes (no shape arithmetic at run time). Not the default yet: with the
	 * run-time checks on, a static SmolLM2 module raises a false "take(): an index is out of bounds" (see plugins/iree/NOTES.md) */
	/* programs specialised to the shapes of each run (round 8: the default; a module per shape signature, no shape arithmetic on the host at run time).
	 * SKEIN_IREE_STATIC_SHAPES=0: one module with dynamic shapes */
	b.flags = SK_BACKEND_CONST_PARAMS | (getenv("SKEIN_IREE_STATIC_SHAPES") && !strcmp(getenv("SKEIN_IREE_STATIC_SHAPES"), "0") ? 0 : SK_BACKEND_STATIC_SHAPES);
	b.devices = bi_devices;
	b.supports = bi_supports;
	b.compile = bi_compile;
	b.free_plan = bi_free_plan;
	b.run = bi_run;
	b.run_async = bi_run_async;
	b.transfer = bi_transfer;
	b.copy = bi_copy;
	b.shutdown = bi_shutdown;
	b.claims = bi_claims;
	return reg(&b);
}

SK_API sk_status skein_plugin_init(const sk_host_api *host, sk_register_backend_fn reg)
{
	if (host->abi_version != SKEIN_PLUGIN_ABI_VERSION) return SK_E_UNSUPPORTED;
	ir_host = host;
	return ir_register(reg);
}

