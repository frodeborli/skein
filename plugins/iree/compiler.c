/* The IREE compiler as a library. It is optional: a module that is already compiled (the disk cache, or skein_iree_load()) needs the runtime only. */
#include "ir.h"
#include <sys/wait.h>
#include <unistd.h>
#include <errno.h>
#include <iree/compiler/embedding_api.h>
#include <dlfcn.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static void *lib;
static bool tried;
static char load_err[2600];
static char version[200];
static char lib_dir[600];
static pthread_mutex_t clock_ = PTHREAD_MUTEX_INITIALIZER;

static void (*p_err_destroy)(iree_compiler_error_t *);
static const char *(*p_err_msg)(iree_compiler_error_t *);
static int (*p_api)(void);
static void (*p_init)(void);
static void (*p_global_cl)(int, const char **, const char *, bool);
static bool in_child;   /* compiling in the forked child: process-wide (global) compiler flags may be set */
static const char *(*p_rev)(void);
static iree_compiler_session_t *(*p_sess_create)(void);
static void (*p_sess_destroy)(iree_compiler_session_t *);
static iree_compiler_error_t *(*p_sess_flags)(iree_compiler_session_t *, int, const char *const *);
static iree_compiler_invocation_t *(*p_inv_create)(iree_compiler_session_t *);
static void (*p_inv_destroy)(iree_compiler_invocation_t *);
static void (*p_inv_diag)(iree_compiler_invocation_t *, uint32_t, void (*)(enum iree_compiler_diagnostic_severity_t, const char *, size_t, void *), void *);
static bool (*p_inv_parse)(iree_compiler_invocation_t *, iree_compiler_source_t *);
static bool (*p_inv_pipeline)(iree_compiler_invocation_t *, enum iree_compiler_pipeline_t);
static iree_compiler_error_t *(*p_inv_vm)(iree_compiler_invocation_t *, iree_compiler_output_t *);
static iree_compiler_error_t *(*p_src_wrap)(iree_compiler_session_t *, const char *, const char *, size_t, bool, iree_compiler_source_t **);
static void (*p_src_destroy)(iree_compiler_source_t *);
static iree_compiler_error_t *(*p_out_mem)(iree_compiler_output_t **);
static iree_compiler_error_t *(*p_out_map)(iree_compiler_output_t *, void **, uint64_t *);
static void (*p_out_destroy)(iree_compiler_output_t *);

#define SYM(var, name) do { *(void **)&var = dlsym(lib, name); if (!var) { snprintf(load_err, sizeof load_err, "%s lacks %s: not an IREE compiler library", path, name); dlclose(lib); lib = NULL; return false; } } while (0)

static bool load_from(const char *path)
{
	lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!lib) { snprintf(load_err, sizeof load_err, "%s", dlerror()); return false; }
	SYM(p_err_destroy, "ireeCompilerErrorDestroy"); SYM(p_err_msg, "ireeCompilerErrorGetMessage"); SYM(p_api, "ireeCompilerGetAPIVersion");
	SYM(p_init, "ireeCompilerGlobalInitialize"); SYM(p_rev, "ireeCompilerGetRevision"); SYM(p_global_cl, "ireeCompilerSetupGlobalCL");
	SYM(p_sess_create, "ireeCompilerSessionCreate"); SYM(p_sess_destroy, "ireeCompilerSessionDestroy"); SYM(p_sess_flags, "ireeCompilerSessionSetFlags");
	SYM(p_inv_create, "ireeCompilerInvocationCreate"); SYM(p_inv_destroy, "ireeCompilerInvocationDestroy");
	SYM(p_inv_diag, "ireeCompilerInvocationEnableCallbackDiagnostics"); SYM(p_inv_parse, "ireeCompilerInvocationParseSource");
	SYM(p_inv_pipeline, "ireeCompilerInvocationPipeline"); SYM(p_inv_vm, "ireeCompilerInvocationOutputVMBytecode");
	SYM(p_src_wrap, "ireeCompilerSourceWrapBuffer"); SYM(p_src_destroy, "ireeCompilerSourceDestroy");
	SYM(p_out_mem, "ireeCompilerOutputOpenMembuffer"); SYM(p_out_map, "ireeCompilerOutputMapMemory"); SYM(p_out_destroy, "ireeCompilerOutputDestroy");
	{   /* the directory of the library: iree-lld (the embedded linker) is installed next to it */
		Dl_info di;

		if (dladdr(p_init, &di) && di.dli_fname) { snprintf(lib_dir, sizeof lib_dir, "%s", di.dli_fname); char *sl = strrchr(lib_dir, '/'); if (sl) *sl = 0; else lib_dir[0] = 0; }
	}
	p_init();
	snprintf(version, sizeof version, "api %d, %s", p_api(), p_rev());
	return true;
}

bool ic_available(char *err, size_t errlen)
{
	const char *ini = getenv("SKEIN_IREE_COMPILER"), *env = getenv("BUFFERS_IREE_COMPILER");
	char home[512] = "";
	const char *home_env = getenv("HOME");

	pthread_mutex_lock(&clock_);
	if (lib) { pthread_mutex_unlock(&clock_); return true; }
	if (!tried) {
		tried = true;
		if (home_env) snprintf(home, sizeof home, "%s/.cache/buffers-iree/compiler/libIREECompiler.so", home_env);
		{
			const char *cands[5];
			int nc = 0;
			char all[2000] = "";

			if (ini && ini[0]) cands[nc++] = ini;
			if (env && env[0]) cands[nc++] = env;
			cands[nc++] = "libIREECompiler.so";
			if (home[0]) cands[nc++] = home;
			for (int i = 0; i < nc; i++) {
				if (load_from(cands[i])) break;
				snprintf(all + strlen(all), sizeof all - strlen(all), "%s%s: %.400s", all[0] ? "; " : "", cands[i], load_err);
			}
			if (!lib) snprintf(load_err, sizeof load_err, "The IREE compiler library was not found (%s). Only modules that are already compiled can be used. Install it with tools/fetch-iree-compiler.sh, or set the environment variable SKEIN_IREE_COMPILER (php: the INI skein.iree_compiler) to libIREECompiler.so.", all);
		}
	}
	if (!lib) snprintf(err, errlen, "%s", load_err);
	pthread_mutex_unlock(&clock_);
	return lib != NULL;
}

const char *ic_version(void) { return version; }
const char *ic_load_error(void) { return load_err; }

void ic_flags(const ir_dev *d, const ic_opts *o, smart_str *f)
{
	switch (d->kind) {
	case IR_CPU: {
		const char *cpu = o->cpu && o->cpu[0] ? o->cpu : "host";

		smart_str_appends(f, "--iree-hal-target-device=local\n--iree-hal-local-target-device-backends=llvm-cpu\n--iree-llvmcpu-target-cpu=");
		smart_str_appends(f, cpu);
		smart_str_appendc(f, '\n');
		break;
	}
	case IR_CUDA: {
		char arch[32];

		if (o->cuda_arch && o->cuda_arch[0]) snprintf(arch, sizeof arch, "%s", o->cuda_arch);
		else {
			int cc = atoi(d->arch[0] ? d->arch + 3 : "80");

			snprintf(arch, sizeof arch, "sm_%d", cc > 80 ? 80 : cc);
		}
		smart_str_appends(f, "--iree-hal-target-device=cuda\n--iree-cuda-target=");
		smart_str_appends(f, arch);
		smart_str_appendc(f, '\n');
		if (!o->cuda_ptx || o->cuda_ptx[0]) {   /* PTX 7.0 (a driver of 450.80 or newer) where the architecture allows it; a newer one needs a newer ISA version */
			int cc = atoi(arch + 3);
			const char *ptx = o->cuda_ptx ? o->cuda_ptx : cc >= 90 ? "+ptx78" : cc >= 89 ? "+ptx78" : cc >= 87 ? "+ptx74" : cc >= 86 ? "+ptx71" : "+ptx70";

			smart_str_appends(f, "--iree-cuda-target-features="); smart_str_appends(f, ptx); smart_str_appendc(f, '\n');
		}
		break;
	}
	case IR_VULKAN: {
		const char *t = o->vulkan_target && o->vulkan_target[0] ? o->vulkan_target : d->arch;

		/* part of the cache key: modules without the patch (from before it, or compiled in process) are not mixed with patched ones */
		smart_str_appends(f, getenv("SKEIN_IREE_COMPILE_INPROC") || getenv("SKEIN_IREE_NO_SPIRV_PATCH") ? "--iree-hal-target-device=vulkan\n#spirv-unpatched\n" : "--iree-hal-target-device=vulkan\n#spirv-signed-zero-inf-nan-preserve\n");
		/* IREE knows the AMD architectures from RDNA and CDNA on; an older one (gfx906: MI50/MI60, Vega) makes the compiler crash: such a GPU gets the
		 * generic Vulkan target */
		if (t[0] && !strncmp(t, "gfx", 3) && strtol(t + 3, NULL, 16) < 0x908) t = "";
		if (t[0]) { smart_str_appends(f, "--iree-vulkan-target="); smart_str_appends(f, t); smart_str_appendc(f, '\n'); }
		break;
	}
	case IR_HIP:
		smart_str_appends(f, "--iree-hal-target-device=hip\n--iree-rocm-target=");
		smart_str_appends(f, d->arch[0] ? d->arch : "gfx906");
		smart_str_appendc(f, '\n');
		break;
	case IR_METAL:
		smart_str_appends(f, "--iree-hal-target-device=metal\n--iree-metal-target-platform=macos\n");
		break;
	}
	smart_str_appends(f, "--iree-opt-const-eval=false\n");   /* the compile-time evaluation starts a runtime inside the compiler: it exhausts io_uring instances in a process that compiles many modules */
	smart_str_appends(f, "--iree-input-demote-f64-to-f32=false\n");   /* the default demotes Float64 to Float32 on every target: the arguments would not match */
	if (o->opt && o->opt[0]) { smart_str_appends(f, "--iree-opt-level="); smart_str_appends(f, o->opt); smart_str_appendc(f, '\n'); }
	for (int src = 0; src < 3; src++) {   /* the option flags, then SKEIN_IREE_FLAGS and SKEIN_IREE_GLOBAL_FLAGS (experiments; flags the compiler takes only globally): space separated */
		const char *x = src == 2 ? getenv("SKEIN_IREE_GLOBAL_FLAGS") : src ? getenv("SKEIN_IREE_FLAGS") : o->extra;

		if (!x || !x[0]) continue;
		for (const char *p = x; *p; ) {
			size_t n = strcspn(p, " ");

			if (n) { if (src == 2) smart_str_appends(f, "#global "); smart_str_appendl(f, p, n); smart_str_appendc(f, '\n'); }
			p += n;
			while (*p == ' ') p++;
		}
	}
}

static void diag(enum iree_compiler_diagnostic_severity_t sev, const char *msg, size_t n, void *ud)
{
	smart_str *s = ud;

	if (sev != IREE_COMPILER_DIAGNOSTIC_SEVERITY_ERROR) return;
	if (s->s && ZSTR_LEN(s->s) > 4000) return;
	smart_str_appendl(s, msg, n);
	smart_str_appendc(s, '\n');
}

static bool compile_once(const char *mlir, size_t len, const char *flags, uint8_t **out, size_t *outlen, char *err, size_t errlen)
{
	iree_compiler_session_t *sess;
	iree_compiler_invocation_t *inv;
	iree_compiler_source_t *src = NULL;
	iree_compiler_output_t *outp = NULL;
	iree_compiler_error_t *e;
	smart_str dg = {0};
	const char **argv = NULL;
	int argc = 0, cap = 0;
	char *copy = estrdup(flags), *lldflag = NULL;
	bool ok = false;
	void *data = NULL;
	uint64_t size = 0;

	const char *gargv[64];
	int gargc = 0;

	gargv[gargc++] = "skein";
	for (char *p = strtok(copy, "\n"); p; p = strtok(NULL, "\n")) {
		if (!strncmp(p, "#global ", 8) && gargc < 63) { gargv[gargc++] = p + 8; continue; }   /* a flag the compiler only takes globally (not per session) */
		if (*p == '#') continue;   /* part of the cache key only */
		if (argc == cap) { cap = cap ? cap * 2 : 16; argv = erealloc(argv, cap * sizeof(char *)); }
		argv[argc++] = p;
	}
	if (gargc > 1) { gargv[gargc] = NULL; p_global_cl(gargc, gargv, "skein", false); }
	if (strstr(flags, "llvm-cpu") && !strstr(flags, "embedded-linker-path") && lib_dir[0]) {
		char lld[700];

		snprintf(lld, sizeof lld, "%s/iree-lld", lib_dir);
		if (access(lld, X_OK) == 0) {
			char *f = emalloc(strlen(lld) + 48);

			snprintf(f, strlen(lld) + 48, "--iree-llvmcpu-embedded-linker-path=%s", lld);
			if (argc == cap) { cap = cap ? cap * 2 : 16; argv = erealloc(argv, cap * sizeof(char *)); }
			argv[argc++] = f;
			lldflag = f;
		}
	}
	sess = p_sess_create();
	if ((e = p_sess_flags(sess, argc, argv))) { snprintf(err, errlen, "compiler flags: %s", p_err_msg(e)); p_err_destroy(e); goto done; }
	inv = p_inv_create(sess);
	p_inv_diag(inv, 0, diag, &dg);
	if ((e = p_src_wrap(sess, "m.mlir", mlir, len, false, &src))) { snprintf(err, errlen, "%s", p_err_msg(e)); p_err_destroy(e); goto done_inv; }
	if (!p_inv_parse(inv, src)) { smart_str_0(&dg); snprintf(err, errlen, "the StableHLO was rejected by the IREE compiler: %s", dg.s ? ZSTR_VAL(dg.s) : "?"); goto done_inv; }
	if (!p_inv_pipeline(inv, IREE_COMPILER_PIPELINE_STD)) { smart_str_0(&dg); snprintf(err, errlen, "The iree backend cannot translate this graph for this target: IREE could not compile it: %s", dg.s ? ZSTR_VAL(dg.s) : "?"); goto done_inv; }
	if ((e = p_out_mem(&outp))) { snprintf(err, errlen, "%s", p_err_msg(e)); p_err_destroy(e); goto done_inv; }
	if ((e = p_inv_vm(inv, outp))) { snprintf(err, errlen, "%s", p_err_msg(e)); p_err_destroy(e); goto done_inv; }
	if ((e = p_out_map(outp, &data, &size))) { snprintf(err, errlen, "%s", p_err_msg(e)); p_err_destroy(e); goto done_inv; }
	*out = malloc(size);
	memcpy(*out, data, size);
	*outlen = size;
	ok = true;
done_inv:
	if (outp) p_out_destroy(outp);
	if (src) p_src_destroy(src);
	p_inv_destroy(inv);
done:
	p_sess_destroy(sess);
	smart_str_free(&dg);
	efree(copy);
	if (lldflag) efree(lldflag);
	if (argv) efree(argv);
	return ok;
}

/* ---- Vulkan: signed zeros, infinities and NaN ----
 * IREE never declares the SPIR-V execution mode SignedZeroInfNanPreserve, and without it NVIDIA's Vulkan driver folds x * 0 and 0 / x to 0 when
 * the 0 is a constant (0 * Inf must be NaN, 0 * -1 must be -0). The modules for Vulkan are therefore compiled twice: the first compilation
 * dumps every executable's SPIR-V, each is patched (the capability, and the execution mode for every float width per entry point) and the
 * second compilation substitutes the patched binaries for the executables. Other targets are compiled once. */

uint32_t *ic_spirv_preserve_fz(const uint32_t *w, size_t n, size_t *outn)
{
	static const char ext[24] = "SPV_KHR_float_controls";   /* before SPIR-V 1.4 the execution mode is this extension's */
	uint32_t entries[256], widths[4];
	size_t ne = 0, nw = 0, first_cap = 0, after_caps = 0, last_mode = 0, i, k = 0;
	bool have_cap = false, need_ext, have_ext = false;
	uint32_t *o;

	if (n < 5 || w[0] != 0x07230203u) return NULL;
	need_ext = w[1] < 0x00010400u;
	for (i = 5; i < n; ) {
		uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;

		if (!wc || i + wc > n) return NULL;
		if (op == 17) { if (!first_cap) first_cap = i; after_caps = i + wc; if (wc >= 2 && w[i + 1] == 4466) have_cap = true; }
		if (op == 10 && wc >= 7 && !memcmp(w + i + 1, ext, sizeof ext)) have_ext = true;
		if (op == 15 && wc >= 3 && ne < 256) entries[ne++] = w[i + 2];
		if (op == 15 || op == 16 || op == 331) last_mode = i + wc;
		if (op == 22 && wc >= 3) { bool seen = false; for (size_t q = 0; q < nw; q++) seen |= widths[q] == w[i + 2]; if (!seen && nw < 4) widths[nw++] = w[i + 2]; }
		i += wc;
	}
	if (!first_cap || !last_mode || !ne || !nw) return NULL;
	o = malloc((n + 2 + 7 + 4 * ne * nw) * sizeof *o);
	memcpy(o, w, 5 * sizeof *o);
	k = 5;
	for (i = 5; i < n; ) {
		uint32_t wc = w[i] >> 16;

		if (i == first_cap && !have_cap) { o[k++] = (2u << 16) | 17; o[k++] = 4466; }
		if (i == after_caps && need_ext && !have_ext) { o[k++] = (7u << 16) | 10; memcpy(o + k, ext, sizeof ext); k += 6; }
		memcpy(o + k, w + i, wc * sizeof *o);
		k += wc;
		i += wc;
		if (i == last_mode) for (size_t e = 0; e < ne; e++) for (size_t q = 0; q < nw; q++) { o[k++] = (4u << 16) | 16; o[k++] = entries[e]; o[k++] = 4461; o[k++] = widths[q]; }
	}
	*outn = k;
	return o;
}

static bool slurp(const char *path, uint8_t **data, size_t *len)
{
	FILE *f = fopen(path, "rb");
	long n;

	if (!f) return false;
	fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
	*data = malloc(n > 0 ? (size_t)n : 1);
	*len = n > 0 && fread(*data, 1, (size_t)n, f) == (size_t)n ? (size_t)n : 0;
	fclose(f);
	if (!*len) { free(*data); return false; }
	return true;
}

static void rm_tree(const char *dir)
{
	DIR *d = opendir(dir);
	struct dirent *e;
	char p[1200];
	struct stat st;

	if (d) {
		while ((e = readdir(d))) {
			if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
			snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
			if (lstat(p, &st) == 0 && S_ISDIR(st.st_mode)) rm_tree(p); else unlink(p);
		}
		closedir(d);
	}
	rmdir(dir);
}

static bool compile_inproc(const char *mlir, size_t len, const char *flags, uint8_t **out, size_t *outlen, char *err, size_t errlen)
{
	const char *tmp = getenv("TMPDIR");
	char dir[700], sub[800], mod[64] = "";
	smart_str f1 = {0}, f2 = {0};
	uint8_t *first = NULL;
	size_t firstlen = 0;
	uint32_t nsub = 0;
	DIR *d;
	struct dirent *e;
	bool ok;

	/* the substitution is a process-wide (global) flag of the compiler: it is set only in the forked child, which exits after the module */
	if (strstr(flags, "--iree-hal-target-device=vulkan") && !in_child && !getenv("SKEIN_IREE_NO_SPIRV_PATCH")) {
		static bool said;

		if (!said) {
			said = true;
			ir_warn(SK_HINT_WARNING, "SKEIN_IREE_COMPILE_INPROC: modules for Vulkan are compiled without the SPIR-V patch that declares SignedZeroInfNanPreserve, "
				"so NaN, infinities and signed zeros may not follow IEEE there (x * 0 and 0 / x may give 0)");
		}
	}
	if (!strstr(flags, "--iree-hal-target-device=vulkan") || !in_child || getenv("SKEIN_IREE_NO_SPIRV_PATCH")) return compile_once(mlir, len, flags, out, outlen, err, errlen);
	snprintf(dir, sizeof dir, "%s/skein-iree-spv-XXXXXX", tmp && *tmp ? tmp : "/tmp");
	if (!mkdtemp(dir)) return compile_once(mlir, len, flags, out, outlen, err, errlen);
	sscanf(mlir, "module @%63[A-Za-z0-9_]", mod);
	snprintf(sub, sizeof sub, "%s/bin", dir); mkdir(sub, 0700);
	snprintf(sub, sizeof sub, "%s/src", dir); mkdir(sub, 0700);
	smart_str_appends(&f1, flags);
	smart_str_append_printf(&f1, "\n--iree-hal-dump-executable-binaries-to=%s/bin\n--iree-hal-dump-executable-sources-to=%s/src", dir, dir);
	ok = compile_once(mlir, len, ZSTR_VAL(f1.s), &first, &firstlen, err, errlen);
	smart_str_free(&f1);
	if (!ok) { rm_tree(dir); return false; }
	snprintf(sub, sizeof sub, "%s/src", dir);
	if (mod[0] && (d = opendir(sub))) {   /* src/<module>_<executable>.mlir; bin/<module>_<executable>_<export>.spv */
		size_t ml = strlen(mod);

		while ((e = readdir(d))) {
			char exe[256], bdir[800], prefix[400], path[1200];
			size_t nl = strlen(e->d_name);
			DIR *bd;
			struct dirent *be;

			if (nl <= ml + 6 || strncmp(e->d_name, mod, ml) || e->d_name[ml] != '_' || strcmp(e->d_name + nl - 5, ".mlir")) continue;
			snprintf(exe, sizeof exe, "%.*s", (int)(nl - ml - 6), e->d_name + ml + 1);
			snprintf(prefix, sizeof prefix, "%s_%s_", mod, exe);
			snprintf(bdir, sizeof bdir, "%s/bin", dir);
			if (!(bd = opendir(bdir))) continue;
			while ((be = readdir(bd))) {
				uint8_t *spv;
				size_t sl, pn;
				uint32_t *patched;
				FILE *pf;

				if (strncmp(be->d_name, prefix, strlen(prefix)) || !strstr(be->d_name, ".spv")) continue;
				snprintf(path, sizeof path, "%s/%s", bdir, be->d_name);
				if (!slurp(path, &spv, &sl)) continue;
				patched = ic_spirv_preserve_fz((const uint32_t *)spv, sl / 4, &pn);
				free(spv);
				if (!patched) continue;
				snprintf(path, sizeof path, "%s/p_%s.spv", dir, exe);
				if ((pf = fopen(path, "wb"))) {
					bool w = fwrite(patched, 4, pn, pf) == pn;

					if (fclose(pf) == 0 && w) { smart_str_append_printf(&f2, "--iree-hal-substitute-executable-object=%s=%s\n", exe, path); nsub++; }
				}
				free(patched);
				break;
			}
			closedir(bd);
		}
		closedir(d);
	}
	if (getenv("SKEIN_IREE_DEBUG")) fprintf(stderr, "iree vulkan: module %s, %u executables patched (SignedZeroInfNanPreserve)\n", mod, nsub);
	if (nsub) {
		const char *argv[260];
		int argc = 0;
		char *copy = strdup(ZSTR_VAL(f2.s));

		argv[argc++] = "skein";
		for (char *t = strtok(copy, "\n"); t && argc < 259; t = strtok(NULL, "\n")) argv[argc++] = t;
		argv[argc] = NULL;
		p_global_cl(argc, argv, "skein", false);
		free(copy);
		ok = compile_once(mlir, len, flags, out, outlen, err, errlen);
		free(first);
	} else { *out = first; *outlen = firstlen; ok = true; }
	smart_str_free(&f2);
	if (!getenv("SKEIN_IREE_KEEP_SPV")) rm_tree(dir);   /* debugging: the dumped and patched executables stay in $TMPDIR/skein-iree-spv-* */
	return ok;
}

/* The compiler is a large body of C++ that crashes on some inputs (found by fuzzing the Vulkan target): it runs in a child process, so that a crash is an error of the request and not the end of the
 * server. The child compiles and writes {status, size, message} and the module into a pipe. SKEIN_IREE_COMPILE_INPROC=1 compiles in this process (valgrind, debugging). */
static bool read_all(int fd, void *buf, size_t n)
{
	size_t got = 0;

	while (got < n) {
		ssize_t r = read(fd, (char *)buf + got, n - got);

		if (r < 0 && errno == EINTR) continue;
		if (r <= 0) return false;
		got += (size_t)r;
	}
	return true;
}

static void write_all(int fd, const void *buf, size_t n)
{
	size_t put = 0;

	while (put < n) {
		ssize_t r = write(fd, (const char *)buf + put, n - put);

		if (r < 0 && errno == EINTR) continue;
		if (r <= 0) return;
		put += (size_t)r;
	}
}

bool ic_compile(const char *mlir, size_t len, const char *flags, uint8_t **out, size_t *outlen, char *err, size_t errlen)
{
	int fd[2];
	pid_t pid;
	bool ok;
	struct { int ok; uint64_t size; char err[1800]; } hdr;
	int status = 0;

	if (!ic_available(err, errlen)) return false;
	if (getenv("SKEIN_IREE_COMPILE_INPROC")) {
		pthread_mutex_lock(&clock_);
		ok = compile_inproc(mlir, len, flags, out, outlen, err, errlen);
		pthread_mutex_unlock(&clock_);
		return ok;
	}
	if (pipe(fd) != 0) { snprintf(err, errlen, "cannot start the compiler: %s", strerror(errno)); return false; }
	pthread_mutex_lock(&clock_);
	fflush(NULL);
	pid = fork();
	if (pid < 0) { pthread_mutex_unlock(&clock_); close(fd[0]); close(fd[1]); snprintf(err, errlen, "cannot start the compiler: %s", strerror(errno)); return false; }
	if (pid == 0) {
		uint8_t *o = NULL;
		size_t ol = 0;

		close(fd[0]);
		memset(&hdr, 0, sizeof hdr);
		in_child = true;
		if (!getenv("SKEIN_IREE_DEBUG")) {   /* the compiler's notes (substitutions) are not the program's output */
			int dn = open("/dev/null", O_WRONLY);

			if (dn >= 0) { dup2(dn, 1); dup2(dn, 2); close(dn); }
		}
		hdr.ok = compile_inproc(mlir, len, flags, &o, &ol, hdr.err, sizeof hdr.err);
		hdr.size = ol;
		write_all(fd[1], &hdr, sizeof hdr);
		if (hdr.ok) write_all(fd[1], o, ol);
		close(fd[1]);
		_exit(hdr.ok ? 0 : 1);
	}
	close(fd[1]);
	ok = read_all(fd[0], &hdr, sizeof hdr);
	if (ok && hdr.ok) {
		*out = malloc(hdr.size ? hdr.size : 1);
		if (!read_all(fd[0], *out, hdr.size)) { free(*out); *out = NULL; ok = false; }
		else *outlen = hdr.size;
	}
	close(fd[0]);
	while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
	pthread_mutex_unlock(&clock_);
	if (!ok) {
		if (WIFSIGNALED(status)) snprintf(err, errlen, "The iree backend cannot translate this graph for this target: the IREE compiler crashed (signal %d) while compiling it", WTERMSIG(status));
		else snprintf(err, errlen, "The iree backend cannot translate this graph for this target: the IREE compiler stopped without a result");
		return false;
	}
	if (!hdr.ok) { snprintf(err, errlen, "%s", hdr.err); return false; }
	return true;
}
