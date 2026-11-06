/* Compiled modules on disk. skein_iree_compile() translates and compiles a graph for a target and writes one file: a header, the IREE module
 * (vmfb) and the captured tensors (weights, 64-byte aligned). skein_iree_load() maps the file and returns a graph: one external node of ours
 * whose operands are the inputs and the weights (tensors over the mapped file, so loading costs nothing and the weights are shared by the
 * processes of a server). Loading needs the runtime only: the compiler is not touched. The node names the module by its key and path
 * (attributes iree_module_key, iree_module_path); the backend finds the mapped module by the key. The file format is that of ext-buffers-iree. */
#include "ir.h"
#include "skein_iree.h"
#include <stddef.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#pragma pack(push, 1)
typedef struct {
	char magic[8];
	uint32_t version;
	uint32_t kind;
	char arch[32];
	char runtime[16];
	char compiler[96];
	char modname[32];
	uint32_t narg, nout, nchk;
	uint64_t vmfb_off, vmfb_len;
} file_head;
typedef struct { uint8_t akind, dtype, nd, pad; int64_t dims[SK_MAX_NDIM]; uint64_t off, len; char name[64]; } file_arg;   /* akind: 0 an input, 1 a constant stored in the file */
typedef struct { uint8_t dtype, nd, pad[2]; int64_t dims[SK_MAX_NDIM]; char name[64]; } file_out;
typedef struct { char msg[192]; } file_chk;
#pragma pack(pop)

#define FILE_MAGIC "BIREEMOD"
#define FILE_VERSION 2

/* ---- SHA-256 (cache keys and module identities) ---- */

typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; } sha256;

static const uint32_t K256[64] = {
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
	0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
	0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
	0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha_block(sha256 *c, const uint8_t *p)
{
	uint32_t w[64], a, b, d, e, f, g, h, cc;

	for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
	for (int i = 16; i < 64; i++) w[i] = w[i - 16] + (ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] + (ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10));
	a = c->h[0]; b = c->h[1]; cc = c->h[2]; d = c->h[3]; e = c->h[4]; f = c->h[5]; g = c->h[6]; h = c->h[7];
	for (int i = 0; i < 64; i++) {
		uint32_t t1 = h + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
		uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & b) ^ (a & cc) ^ (b & cc));
		h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
	}
	c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d; c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}

static void sha_init(sha256 *c)
{
	static const uint32_t iv[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
	memcpy(c->h, iv, sizeof iv); c->len = 0; c->n = 0;
}

static void sha_update(sha256 *c, const void *data, size_t n)
{
	const uint8_t *p = data;

	c->len += n;
	while (n) {
		size_t k = 64 - c->n < n ? 64 - c->n : n;
		memcpy(c->buf + c->n, p, k); c->n += k; p += k; n -= k;
		if (c->n == 64) { sha_block(c, c->buf); c->n = 0; }
	}
}

static void sha_final(sha256 *c, uint8_t out[32])
{
	uint64_t bits = c->len * 8;
	uint8_t pad = 0x80, z = 0, l[8];

	sha_update(c, &pad, 1);
	while (c->n != 56) sha_update(c, &z, 1);
	for (int i = 0; i < 8; i++) l[i] = (uint8_t)(bits >> (56 - 8 * i));
	sha_update(c, l, 8);
	for (int i = 0; i < 8; i++) { out[4 * i] = (uint8_t)(c->h[i] >> 24); out[4 * i + 1] = (uint8_t)(c->h[i] >> 16); out[4 * i + 2] = (uint8_t)(c->h[i] >> 8); out[4 * i + 3] = (uint8_t)c->h[i]; }
}

static void hex(const uint8_t *d, size_t n, char *out) { static const char hx[] = "0123456789abcdef"; for (size_t i = 0; i < n; i++) { out[2 * i] = hx[d[i] >> 4]; out[2 * i + 1] = hx[d[i] & 15]; } out[2 * n] = 0; }

void ir_sha256_hex(const void *a, size_t al, const void *b, size_t bl, char out[65])
{
	sha256 c;
	uint8_t d[32];

	sha_init(&c);
	sha_update(&c, a, al);
	sha_update(&c, "\0", 1);
	sha_update(&c, b, bl);
	sha_final(&c, d);
	hex(d, 32, out);
}

/* ---- loaded modules ---- */

static ir_module **mods;
static uint32_t nmods;
static pthread_mutex_t mods_lock = PTHREAD_MUTEX_INITIALIZER;

void ir_module_release(ir_module *m)
{
	pthread_mutex_lock(&mods_lock);
	if (--m->refs > 0) { pthread_mutex_unlock(&mods_lock); return; }
	for (uint32_t i = 0; i < nmods; i++) if (mods[i] == m) { mods[i] = mods[--nmods]; break; }
	pthread_mutex_unlock(&mods_lock);
	/* the mapping stays: IREE keeps pointers into the module's bytes for the life of the process */
	for (uint32_t i = 0; i < m->nchk; i++) free(m->chk_msg[i]);
	free(m->chk_msg);
	free(m->path);
	free(m);
}

/* maps and checks a module file (a new reference; *h the mapped header); NULL after the error */
static ir_module *module_open(const char *path, const file_head **hp)
{
	int fd = open(path, O_RDONLY);
	struct stat st;
	uint8_t *map;
	const file_head *h;
	const file_chk *chks;
	ir_module *m;
	sha256 sc;
	uint8_t dg[32];

	if (fd < 0 || fstat(fd, &st) != 0) { if (fd >= 0) close(fd); ir_fail(SK_E_IO, "Cannot read %s", path); return NULL; }
	if ((size_t)st.st_size < sizeof(file_head)) { close(fd); ir_fail(SK_E_IO, "%s is not a compiled module of the iree backend", path); return NULL; }
	map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (map == MAP_FAILED) { ir_fail(SK_E_IO, "Cannot map %s", path); return NULL; }
	h = (const file_head *)map;
	if (memcmp(h->magic, FILE_MAGIC, 8) || h->version != FILE_VERSION) { munmap(map, (size_t)st.st_size); ir_fail(SK_E_IO, "%s is not a compiled module of the iree backend", path); return NULL; }
	if (strcmp(h->runtime, IR_RUNTIME_VERSION)) { ir_fail(SK_E_IO, "%s was compiled for IREE %s; this plugin has the runtime %s: compile it again", path, h->runtime, IR_RUNTIME_VERSION); munmap(map, (size_t)st.st_size); return NULL; }
	if (h->nout > 64 || h->narg > 4096 || h->vmfb_off + h->vmfb_len > (uint64_t)st.st_size
		|| sizeof *h + h->narg * sizeof(file_arg) + h->nout * sizeof(file_out) + h->nchk * sizeof(file_chk) > (uint64_t)st.st_size) { munmap(map, (size_t)st.st_size); ir_fail(SK_E_IO, "%s is damaged", path); return NULL; }
	chks = (const file_chk *)(map + sizeof *h + h->narg * sizeof(file_arg) + h->nout * sizeof(file_out));
	m = calloc(1, sizeof *m);
	m->refs = 1; m->kind = (int)h->kind;
	snprintf(m->arch, sizeof m->arch, "%.31s", h->arch);
	snprintf(m->modname, sizeof m->modname, "%.31s", h->modname);
	m->file = map; m->flen = (size_t)st.st_size;
	m->vmfb = map + h->vmfb_off; m->vlen = h->vmfb_len;
	m->narg = h->narg; m->nout = h->nout; m->nchk = h->nchk;
	m->chk_msg = malloc((m->nchk ? m->nchk : 1) * sizeof(char *));
	for (uint32_t i = 0; i < m->nchk; i++) m->chk_msg[i] = strndup(chks[i].msg, sizeof chks[i].msg);
	m->path = strdup(path);
	sha_init(&sc);
	sha_update(&sc, map, (size_t)(h->vmfb_off + h->vmfb_len));
	sha_final(&sc, dg);
	memcpy(m->key, "iree:", 5);
	hex(dg, 16, m->key + 5);
	*hp = h;
	return m;
}

static const sk_attr *attr_of(const sk_step *s, const char *name)
{
	for (uint32_t i = 0; i < s->nattrs; i++) if (!strcmp(s->attrs[i].name, name)) return &s->attrs[i];
	return NULL;
}

ir_module *ir_module_of_step(const sk_step *s)
{
	const sk_attr *k, *p;
	ir_module *m = NULL;
	const file_head *h;

	if (s->kind != SK_STEP_OP || s->op != SKOP_EXTERNAL || !(k = attr_of(s, "iree_module_key")) || k->kind != SK_ATTR_STRING) return NULL;
	pthread_mutex_lock(&mods_lock);
	for (uint32_t i = 0; i < nmods; i++) if (!strcmp(mods[i]->key, k->u.s)) { m = mods[i]; m->refs++; break; }
	pthread_mutex_unlock(&mods_lock);
	if (m) return m;
	/* not mapped in this process (the node outlived its module): the file again, if it is still that module */
	if (!(p = attr_of(s, "iree_module_path")) || p->kind != SK_ATTR_STRING || !(m = module_open(p->u.s, &h))) return NULL;
	if (strcmp(m->key, k->u.s)) { ir_module_release(m); ir_fail(SK_E_IO, "%s has changed since it was loaded", p->u.s); return NULL; }
	pthread_mutex_lock(&mods_lock);
	mods = realloc(mods, (nmods + 1) * sizeof *mods);
	mods[nmods++] = m;
	m->refs++;   /* the registry's */
	pthread_mutex_unlock(&mods_lock);
	return m;
}

/* ---- load ---- */

typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM]; ir_module *mod; } weight;
static void weight_deleter(DLManagedTensorVersioned *t) { weight *w = t->manager_ctx; ir_module_release(w->mod); free(w); }

SK_API sk_status skein_iree_load(sk_context *ctx, const char *path, sk_graph **out)
{
	const file_head *h;
	const file_arg *args;
	const file_out *outs;
	ir_module *m = module_open(path, &h);
	sk_expr **ops, *outx[64];
	sk_value *vals;
	sk_dtype dts[64];
	int32_t nds[64];
	const int64_t *dims[64];
	int64_t odims[64][SK_MAX_NDIM];   /* aligned copies: the file's records are packed */
	char names[64][65];
	sk_named_expr named[64];
	sk_attr attrs[2];
	sk_external_def def;
	const char *backends[1] = { "iree" };
	sk_status st = SK_OK;
	uint32_t made = 0;

	if (!m) return sk_last_error()->status;
	args = (const file_arg *)((const uint8_t *)h + sizeof *h);
	outs = (const file_out *)(args + h->narg);
	ops = calloc(h->narg + 1, sizeof *ops);
	vals = calloc(h->narg + 1, sizeof *vals);
	for (uint32_t i = 0; i < h->narg && st == SK_OK; i++, made++) {
		const file_arg *a = &args[i];

		if (a->nd > SK_MAX_NDIM) { st = SK_E_IO; ir_fail(st, "%s is damaged", path); break; }
		if (a->akind == 0) {
			sk_dim d[SK_MAX_NDIM];
			char nm[65];

			snprintf(nm, sizeof nm, "%.64s", a->name);
			for (int k = 0; k < a->nd; k++) { int64_t v; memcpy(&v, &a->dims[k], 8); d[k].value = v; d[k].symbol = NULL; d[k].name = NULL; }
			st = sk_input(ctx, nm, (sk_dtype)a->dtype, a->nd, d, &ops[i]);
		} else {
			weight *w = calloc(1, sizeof *w);
			DLDataType dl;
			uint64_t need, cnt = 1;

			for (int k = 0; k < a->nd; k++) { int64_t v; memcpy(&v, &a->dims[k], 8); cnt *= (uint64_t)v; w->shape[k] = v; }
			need = ir_bytes(a->dtype, (int64_t)cnt);
			if (a->off + need > m->flen) { free(w); st = SK_E_IO; ir_fail(st, "%s is damaged", path); break; }
			sk_dtype_to_dlpack((sk_dtype)a->dtype, &dl);
			w->m.version.major = DLPACK_MAJOR_VERSION; w->m.version.minor = DLPACK_MINOR_VERSION;
			w->m.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
			w->m.manager_ctx = w; w->m.deleter = weight_deleter;
			w->m.dl_tensor.data = m->file; w->m.dl_tensor.byte_offset = a->off;
			w->m.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
			w->m.dl_tensor.ndim = a->nd; w->m.dl_tensor.dtype = dl; w->m.dl_tensor.shape = w->shape;
			pthread_mutex_lock(&mods_lock); m->refs++; pthread_mutex_unlock(&mods_lock);
			w->mod = m;
			st = sk_constant_file(ctx, &w->m, path, a->off, &ops[i]);
			if (st != SK_OK) weight_deleter(&w->m);
		}
		vals[i].kind = SK_VALUE_EXPR;
		vals[i].u.expr = ops[i];
	}
	for (uint32_t k = 0; k < h->nout; k++) { dts[k] = (sk_dtype)outs[k].dtype; nds[k] = outs[k].nd > SK_MAX_NDIM ? SK_MAX_NDIM : outs[k].nd; memcpy(odims[k], outs[k].dims, sizeof odims[k]); dims[k] = odims[k]; snprintf(names[k], sizeof names[k], "%.64s", outs[k].name); }
	if (st == SK_OK) {
		memset(attrs, 0, sizeof attrs);
		attrs[0].name = "iree_module_key"; attrs[0].kind = SK_ATTR_STRING; attrs[0].u.s = m->key;
		attrs[1].name = "iree_module_path"; attrs[1].kind = SK_ATTR_STRING; attrs[1].u.s = path;
		memset(&def, 0, sizeof def);
		def.struct_size = sizeof def;
		def.name = "iree_module";
		def.key = m->key;
		def.attrs = attrs; def.nattrs = 2;
		def.backends = backends; def.nbackends = 1;
		def.noutputs = h->nout; def.output_dtypes = dts; def.output_ndims = nds; def.output_dims = dims;
		st = sk_external(ctx, &def, vals, h->narg, outx, h->nout);
	}
	if (st == SK_OK) {
		for (uint32_t k = 0; k < h->nout; k++) { named[k].name = names[k]; named[k].expr = outx[k]; }
		st = sk_graph_create(ctx, named, h->nout, NULL, 0, out);
		for (uint32_t k = 0; k < h->nout; k++) sk_expr_release(outx[k]);
	}
	for (uint32_t i = 0; i < made; i++) if (ops[i]) sk_expr_release(ops[i]);
	free(ops); free(vals);
	if (st == SK_OK) {   /* registered: the backend finds it by its key */
		pthread_mutex_lock(&mods_lock);
		mods = realloc(mods, (nmods + 1) * sizeof *mods);
		mods[nmods++] = m;   /* the registry holds the reference module_open made */
		pthread_mutex_unlock(&mods_lock);
	} else ir_module_release(m);
	return st;
}

/* ---- compile ---- */

static bool parse_target(const char *spec, ir_dev *fake, ir_dev **real)
{
	const char *colon = strchr(spec, ':');
	size_t n = colon ? (size_t)(colon - spec) : strlen(spec);

	*real = NULL;
	memset(fake, 0, sizeof *fake);
	if (n == 3 && !strncmp(spec, "cpu", 3)) fake->kind = IR_CPU;
	else if (n == 8 && !strncmp(spec, "llvm-cpu", 8)) fake->kind = IR_CPU;
	else if (n == 4 && !strncmp(spec, "cuda", 4)) fake->kind = IR_CUDA;
	else if (n == 6 && !strncmp(spec, "vulkan", 6)) fake->kind = IR_VULKAN;
	else if (n == 3 && !strncmp(spec, "hip", 3)) fake->kind = IR_HIP;
	else if (n == 5 && !strncmp(spec, "metal", 5)) fake->kind = IR_METAL;
	else return false;
	if (colon && colon[1] >= '0' && colon[1] <= '9') {   /* a device: its architecture */
		*real = ir_dev_find(spec);
		return *real != NULL;
	}
	if (colon) snprintf(fake->arch, sizeof fake->arch, "%s", colon + 1);
	else if (fake->kind == IR_CPU) snprintf(fake->arch, sizeof fake->arch, "host");
	else if (fake->kind == IR_CUDA) snprintf(fake->arch, sizeof fake->arch, "sm_80");
	snprintf(fake->name, sizeof fake->name, "%s", spec);
	return true;
}

static void put_aligned(FILE *f, size_t *pos, size_t align)
{
	static const char zeros[64] = {0};

	while (*pos % align) { size_t k = align - *pos % align; if (k > sizeof zeros) k = sizeof zeros; fwrite(zeros, 1, k, f); *pos += k; }
}

SK_API sk_status skein_iree_compile(const sk_graph *g, const char *path, const char *target, const char *const *options, size_t noptions)
{
	sk_graph_program gp;
	const sk_program *p;
	ir_dev fake, *real, *d;
	ic_opts copt;
	char cache[700] = "", optbuf[6][256];
	built b;
	int32_t *steps;
	uint32_t n = 0;
	bool checks = true, ok = true;
	FILE *f;
	size_t pos = 0;
	sk_status st;

	memset(&copt, 0, sizeof copt);
	if (!parse_target(target && *target ? target : "cpu", &fake, &real)) return ir_fail(SK_E_VALUE, "The target must be cpu, cuda, vulkan, hip or metal, optionally with an architecture (cuda:sm_80, vulkan:gfx906) or a device index (cuda:0)"), SK_E_VALUE;
	d = real ? real : &fake;
	for (size_t q = 0; q < noptions; q++) {
		char key[64], tb[64];
		skj *v = skj_parse(skj_option(options[q], key, sizeof key));
		const char *t = skj_text(v, tb, sizeof tb);

		if (!strcmp(key, "cuda_ptx")) { snprintf(optbuf[0], 256, "%s", t); copt.cuda_ptx = optbuf[0]; }
		else if (!strcmp(key, "cpu")) { snprintf(optbuf[1], 256, "%s", t); copt.cpu = optbuf[1]; }
		else if (!strcmp(key, "opt")) { snprintf(optbuf[2], 256, "%s", t); copt.opt = optbuf[2]; }
		else if (!strcmp(key, "flags")) { snprintf(optbuf[3], 256, "%s", t); copt.extra = optbuf[3]; }
		else if (!strcmp(key, "checks")) checks = skj_true(v);
		else if (!strcmp(key, "cache") && v->kind == SKJ_BOOL && !v->b) snprintf(cache, sizeof cache, "-");
		skj_free(v);
	}
	if (fake.kind == IR_CPU && !copt.cpu && !real) copt.cpu = "host";
	if (fake.kind == IR_CUDA && !real) copt.cuda_arch = fake.arch;
	if (fake.kind == IR_VULKAN && !real && fake.arch[0]) copt.vulkan_target = fake.arch;
	if (fake.kind == IR_HIP && !real && !fake.arch[0]) snprintf(fake.arch, sizeof fake.arch, "gfx906");
	if (!cache[0]) snprintf(cache, sizeof cache, "%s", ir_cache_dir());
	if ((st = (ir_host->struct_size > offsetof(sk_host_api, graph_program_primitives) && ir_host->graph_program_primitives ? ir_host->graph_program_primitives : ir_host->graph_program)(g, &gp)) != SK_OK) return st;
	p = gp.program;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];

		if (s->kind == SK_STEP_OP && (s->op == SKOP_EXTERNAL || s->op == SKOP_EXTERNAL_OUTPUT)) {
			ir_fail(SK_E_VALUE, "compile(): the graph contains the external node '%s' (an operator without a decomposition into primitives): IREE compiles primitives", s->name ? s->name : "?");
			ir_host->graph_program_release(&gp);
			return SK_E_VALUE;
		}
	}
	steps = malloc((p->nsteps + 1) * sizeof(int32_t));
	for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op != SKOP_CONSTANT) steps[n++] = (int32_t)i;
	ok = ir_build(p, steps, n, p->outputs, p->noutputs, NULL, NULL, d, checks, false, &copt, cache, &b);
	free(steps);
	if (!ok) { st = sk_last_error()->status; ir_host->graph_program_release(&gp); return st; }
	f = fopen(path, "wb");
	if (!f) { ir_fail(SK_E_IO, "Cannot write %s", path); ir_built_free(&b); ir_host->graph_program_release(&gp); return SK_E_IO; }
	{
		file_head h;
		file_arg *args = calloc(b.hm.narg ? b.hm.narg : 1, sizeof(file_arg));
		file_out *outs = calloc(gp.noutputs ? gp.noutputs : 1, sizeof(file_out));
		file_chk *chks = calloc(b.hm.nchk ? b.hm.nchk : 1, sizeof(file_chk));
		size_t head_len = sizeof h + b.hm.narg * sizeof(file_arg) + gp.noutputs * sizeof(file_out) + b.hm.nchk * sizeof(file_chk);
		size_t off;

		memset(&h, 0, sizeof h);
		memcpy(h.magic, FILE_MAGIC, 8);
		h.version = FILE_VERSION;
		h.kind = (uint32_t)d->kind;
		snprintf(h.arch, sizeof h.arch, "%s", d->kind == IR_CUDA && copt.cuda_arch ? copt.cuda_arch : d->arch);
		snprintf(h.runtime, sizeof h.runtime, "%s", IR_RUNTIME_VERSION);
		snprintf(h.compiler, sizeof h.compiler, "%.95s", ic_version());
		snprintf(h.modname, sizeof h.modname, "%s", b.modname);
		h.narg = b.hm.narg; h.nout = gp.noutputs; h.nchk = b.hm.nchk;
		off = (head_len + 63) & ~(size_t)63;
		h.vmfb_off = off; h.vmfb_len = b.vlen;
		off = (off + b.vlen + 63) & ~(size_t)63;
		for (uint32_t i = 0; i < b.hm.narg; i++) {
			const sk_step *s = &p->steps[b.hm.arg_slot[i]];
			file_arg *a = &args[i];

			a->dtype = (uint8_t)s->dtype; a->nd = (uint8_t)s->ndim;
			for (int k = 0; k < s->ndim; k++) a->dims[k] = s->dims[k];
			if (s->kind == SK_STEP_INPUT) {
				a->akind = 0;
				for (uint32_t q = 0; q < gp.ninputs; q++) if (gp.input_steps[q] == b.hm.arg_slot[i]) snprintf(a->name, sizeof a->name, "%s", gp.input_names[q]);
			} else {
				size_t len;

				a->akind = 1;
				if (s->kind == SK_STEP_PARAM) {
					const DLManagedTensorVersioned *t = gp.params[s->index];
					int64_t cnt = 1;

					if (!ir_is_host(t)) { ok = false; ir_fail(SK_E_DEVICE, "compile(): a captured tensor is not in host memory"); break; }
					for (int k = 0; k < t->dl_tensor.ndim; k++) { cnt *= t->dl_tensor.shape[k]; a->dims[k] = t->dl_tensor.shape[k]; }
					a->nd = (uint8_t)t->dl_tensor.ndim; a->dtype = (uint8_t)ir_dtype_of(t);
					len = ir_bytes(a->dtype, cnt);
				} else len = ir_dt_size(s->dtype);   /* a scalar of the program: its value now */
				a->off = off; a->len = len;
				off = (off + len + 63) & ~(size_t)63;
			}
		}
		for (uint32_t k = 0; k < gp.noutputs && ok; k++) {
			const sk_step *s = &p->steps[gp.output_steps[k]];

			outs[k].dtype = (uint8_t)s->dtype; outs[k].nd = (uint8_t)s->ndim;
			for (int q = 0; q < s->ndim; q++) outs[k].dims[q] = s->dims[q];
			snprintf(outs[k].name, sizeof outs[k].name, "%s", gp.output_names[k]);
		}
		for (uint32_t k = 0; k < b.hm.nchk; k++) snprintf(chks[k].msg, sizeof chks[k].msg, "%s", b.hm.chk_msg[k]);
		if (ok) {
			fwrite(&h, sizeof h, 1, f); fwrite(args, sizeof(file_arg), b.hm.narg, f); fwrite(outs, sizeof(file_out), gp.noutputs, f); fwrite(chks, sizeof(file_chk), b.hm.nchk, f);
			pos = head_len;
			put_aligned(f, &pos, 64);
			fwrite(b.vmfb, 1, b.vlen, f); pos += b.vlen;
			for (uint32_t i = 0; i < b.hm.narg && ok; i++) {
				const sk_step *s = &p->steps[b.hm.arg_slot[i]];

				if (args[i].akind != 1) continue;
				put_aligned(f, &pos, 64);
				if (s->kind == SK_STEP_PARAM) {   /* contiguous bytes of the tensor */
					uint8_t *tmp = malloc(args[i].len ? args[i].len : 1);

					ir_gather(gp.params[s->index], tmp);
					fwrite(tmp, 1, args[i].len, f);
					free(tmp);
				} else {
					uint8_t tmp[16] = {0};
					const sk_scalar *sc = &gp.scalars[s->index];

					if (s->dtype == SK_BOOL || (s->dtype >= SK_INT8 && s->dtype <= SK_UINT64)) ir_convert(s->dtype <= SK_INT64 ? SK_INT64 : SK_UINT64, &sc->i, 1, s->dtype, tmp, 1, 1);
					else ir_convert(SK_FLOAT64, &sc->d, 1, s->dtype, tmp, 1, 1);
					fwrite(tmp, 1, args[i].len, f);
				}
				pos += args[i].len;
			}
		}
		free(args); free(outs); free(chks);
		if (fclose(f) != 0 && ok) { ok = false; ir_fail(SK_E_IO, "Cannot write %s", path); }
		if (!ok) unlink(path);
	}
	ir_built_free(&b);
	ir_host->graph_program_release(&gp);
	return ok ? SK_OK : sk_last_error()->status;
}

/* ---- the StableHLO of a graph, and what the plugin knows ---- */

SK_API sk_status skein_iree_stablehlo(const sk_graph *g, bool checks, char **out)
{
	sk_graph_program gp;
	hlo_opts o = { .half_native = true };
	hlo_module m;
	int32_t *steps;
	char err[400];
	uint32_t n = 0;
	bool ok;
	sk_status st;

	*out = NULL;
	o.checks = checks;
	if ((st = (ir_host->struct_size > offsetof(sk_host_api, graph_program_primitives) && ir_host->graph_program_primitives ? ir_host->graph_program_primitives : ir_host->graph_program)(g, &gp)) != SK_OK) return st;
	steps = malloc((gp.program->nsteps + 1) * sizeof(int32_t));
	for (uint32_t i = 0; i < gp.program->nsteps; i++) if (gp.program->steps[i].kind == SK_STEP_OP && gp.program->steps[i].op != SKOP_CONSTANT) steps[n++] = (int32_t)i;
	ok = hlo_translate(gp.program, steps, n, gp.program->outputs, gp.program->noutputs, &o, &m, err, sizeof err);
	free(steps);
	ir_host->graph_program_release(&gp);
	if (!ok) return ir_fail(SK_E_VALUE, "%s", err), SK_E_VALUE;
	*out = strdup(ZSTR_VAL(m.text.s));
	hlo_module_free(&m);
	return SK_OK;
}

static void json_str(smart_str *s, const char *v)
{
	smart_str_appendc(s, '"');
	for (; *v; v++) {
		if (*v == '"' || *v == '\\') { smart_str_appendc(s, '\\'); smart_str_appendc(s, *v); }
		else if ((unsigned char)*v < 0x20) smart_str_append_printf(s, "\\u%04x", (unsigned char)*v);
		else smart_str_appendc(s, *v);
	}
	smart_str_appendc(s, '"');
}

SK_API char *skein_iree_info(void)
{
	smart_str s = {0};
	char err[700];

	smart_str_appends(&s, "{\"runtime\":");
	json_str(&s, IR_RUNTIME_VERSION);
	if (ic_available(err, sizeof err)) { smart_str_appends(&s, ",\"compiler\":"); json_str(&s, ic_version()); }
	else { smart_str_appends(&s, ",\"compiler\":null,\"compiler_error\":"); json_str(&s, err); }
	smart_str_appends(&s, ",\"cache_dir\":");
	json_str(&s, ir_cache_dir());
	smart_str_append_printf(&s, ",\"devices\":%u}", ir_discover());
	{
		char *r = strdup(ZSTR_VAL(s.s));

		smart_str_free(&s);
		return r;
	}
}

SK_API char *skein_iree_devices(void)
{
	smart_str s = {0};
	uint32_t n = ir_discover();
	char *r;

	smart_str_appendc(&s, '[');
	for (uint32_t i = 0; i < n; i++) {
		ir_dev *d = ir_dev_at(i);

		if (!d) continue;
		smart_str_appends(&s, i ? ",{\"name\":" : "{\"name\":"); json_str(&s, d->name);
		smart_str_appends(&s, ",\"kind\":"); json_str(&s, ir_kind_name(d->kind));
		smart_str_appends(&s, ",\"label\":"); json_str(&s, d->label);
		smart_str_appends(&s, ",\"arch\":"); json_str(&s, d->arch);
		smart_str_append_printf(&s, ",\"memory\":%" PRIu64 ",\"max_allocation\":%" PRIu64 ",\"physical\":", d->mem_total, d->max_alloc);
		json_str(&s, d->phys);
		smart_str_append_printf(&s, ",\"unified\":%s,\"link_gbps\":%.17g,\"id\":%d}", d->unified ? "true" : "false", d->link_gbps, d->global);
	}
	smart_str_appendc(&s, ']');
	r = strdup(ZSTR_VAL(s.s));
	smart_str_free(&s);
	return r;
}

SK_API char *skein_iree_fingerprint(void)
{
	smart_str s = {0};
	char *r;

	ir_fingerprint(&s);
	r = strdup(s.s ? ZSTR_VAL(s.s) : "");
	smart_str_free(&s);
	return r;
}

SK_API void skein_iree_free(void *p) { free(p); }
