/* ONNX Runtime, loaded with dlopen: the library, its API table, the one OrtEnv, status handling and session options. */
#include "bo.h"
#include "../common/json.h"
#include <sched.h>
#include <stdarg.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <dlfcn.h>
#include <errno.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>
#include <fcntl.h>
#include <time.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdlib.h>

#define BO_MIN_API 16   /* ONNX Runtime 1.16: every function used here exists since then */

const OrtApi *bo_api;
int bo_api_version;
char bo_library_path[1024];
char bo_library_version[64];
char bo_load_error[600];
static void *lib;
static OrtEnv *env;
static pthread_mutex_t env_lock = PTHREAD_MUTEX_INITIALIZER;

const sk_host_api *bo_host;

bool bo_fail(sk_status st, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	bo_host->fail(st, buf);
	return false;
}

bool bo_ort_load(void)
{
	char *err = bo_load_error;
	size_t errlen = sizeof bo_load_error;
	const char *path = getenv("SKEIN_ONNXRUNTIME_LIBRARY");
	const OrtApiBase *(*get_base)(void);
	const OrtApiBase *base;

	if (bo_api) return true;
	if (!path || !*path) path = getenv("BUFFERS_ONNX_LIBRARY");
	if (!path || !*path) {
		snprintf(err, errlen, "ONNX Runtime not found; set the environment variable SKEIN_ONNXRUNTIME_LIBRARY (php-skein: the INI setting skein.onnxruntime_library) to the path of libonnxruntime.so; tools/fetch-onnxruntime.sh downloads it");
		return false;
	}
	lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!lib) {
		snprintf(err, errlen, "ONNX Runtime not found; the library is '%s' and dlopen says: %s", path, dlerror());
		return false;
	}
	*(void **)(&get_base) = dlsym(lib, "OrtGetApiBase");
	if (!get_base) {
		snprintf(err, errlen, "'%s' is not an ONNX Runtime library (no OrtGetApiBase)", path);
		dlclose(lib); lib = NULL;
		return false;
	}
	base = get_base();
	for (int v = ORT_API_VERSION; v >= BO_MIN_API; v--) {
		const OrtApi *api = base->GetApi((uint32_t)v);

		if (api) {
			bo_api = api;
			bo_api_version = v;
			break;
		}
	}
	snprintf(bo_library_version, sizeof bo_library_version, "%s", base->GetVersionString());
	if (!bo_api) {
		snprintf(err, errlen, "ONNX Runtime %s at '%s' is too old: this plugin needs ONNX Runtime 1.%d or newer (C API version %d)", bo_library_version, path, BO_MIN_API, BO_MIN_API);
		dlclose(lib); lib = NULL;
		return false;
	}
	snprintf(bo_library_path, sizeof bo_library_path, "%s", path);
	return true;
}

bool bo_require(void)
{
	if (!bo_api) return bo_fail(SK_E_BACKEND, "%s", bo_load_error[0] ? bo_load_error : "ONNX Runtime not found");
	return true;
}

bool bo_check(OrtStatus *st)
{
	if (!st) return true;
	bo_fail(SK_E_BACKEND, "%s", bo_api->GetErrorMessage(st));
	bo_api->ReleaseStatus(st);
	return false;
}

OrtEnv *bo_env(void)
{
	pthread_mutex_lock(&env_lock);
	if (!env && !bo_check(bo_api->CreateEnv(getenv("SKEIN_ONNXRUNTIME_LOG") ? (OrtLoggingLevel)atoi(getenv("SKEIN_ONNXRUNTIME_LOG")) : ORT_LOGGING_LEVEL_FATAL, "skein", &env))) env = NULL;
	pthread_mutex_unlock(&env_lock);
	return env;
}

void bo_opts_default(bo_session_opts *o)
{
	const char *t = getenv("SKEIN_ONNXRUNTIME_THREADS");

	memset(o, 0, sizeof *o);
	o->threads = t && *t ? atoi(t) : -1;
	o->opt_level = ORT_ENABLE_ALL;
	o->shared_weights = true;
	{
		const char *m = getenv("SKEIN_SESSION_CACHE_MAX");
		o->session_cache_max = m && *m ? bo_parse_size(m) : (uint64_t)100 << 30;
	}
}

uint64_t bo_parse_size(const char *s)
{
	char *end;
	double v = strtod(s, &end);
	int sh = 0;

	switch (*end) { case 'k': case 'K': sh = 10; break; case 'm': case 'M': sh = 20; break; case 'g': case 'G': sh = 30; break; case 't': case 'T': sh = 40; break; }
	return v > 0 ? (uint64_t)(v * (double)((uint64_t)1 << sh)) : 0;
}

static bool lower_eq(const char *s, const char *lit) { return !strcasecmp(s, lit); }

static void copy_text(char *dst, size_t n, const skj *v)
{
	char buf[64];
	snprintf(dst, n, "%s", skj_text(v, buf, sizeof buf));
}

bool bo_opts_parse(bo_session_opts *o, const char *const *options, size_t nopt)
{
	bo_opts_default(o);
	for (size_t q = 0; q < nopt; q++) {
		char key[64];
		const char *val = skj_option(options[q], key, sizeof key);
		skj *v = skj_parse(val);
		bool ok = true;

		if (!strcmp(key, "providers")) {
			for (skj *e = v->kind == SKJ_ARR ? v->child : v->kind == SKJ_STR ? v : NULL; e && ok; e = v->kind == SKJ_ARR ? e->next : NULL) {
				if (e->kind != SKJ_STR) { ok = bo_fail(SK_E_TYPE, "Providers are names such as 'cpu' or 'cuda'"); break; }
				if (lower_eq(e->str, "cpu")) o->cpu_only_listed = true;
				else if (!strncasecmp(e->str, "cuda", 4)) {
					o->cuda = true;
					if (e->str[4] == ':') o->cuda_device = atoi(e->str + 5);
				} else ok = bo_fail(SK_E_VALUE, "Unknown provider '%s' (this version knows 'cpu' and 'cuda')", e->str);
			}
		} else if (!strcmp(key, "device") && v->kind == SKJ_STR) {   /* the target device of a placement stage */
			o->device_given = true;
			if (!strncasecmp(v->str, "cuda:", 5)) { o->cuda = true; o->cuda_device = atoi(v->str + 5); }
			else if (!strcasecmp(v->str, "cpu")) { o->cuda = false; o->cpu_only_listed = true; }
			else ok = bo_fail(SK_E_VALUE, "The onnxruntime backend has no device '%s'", v->str);
		} else if (!strcmp(key, "threads")) o->threads = (int)skj_int(v, -1);
		else if (!strcmp(key, "cuda_graph")) o->cuda_graph = skj_true(v);
		else if (!strcmp(key, "cpu_arena")) o->no_cpu_arena = !skj_true(v);
		else if (!strcmp(key, "plugin_kernels")) o->no_plugin_kernels = !skj_true(v);
		else if (!strcmp(key, "optimized_cache")) o->optimized_cache = skj_true(v);
		else if (!strcmp(key, "session_dir")) copy_text(o->session_dir, sizeof o->session_dir, v);
		else if (!strcmp(key, "shared_weights")) o->shared_weights = skj_true(v);
		else if (!strcmp(key, "session_cache_max")) { char buf[64]; o->session_cache_max = bo_parse_size(skj_text(v, buf, sizeof buf)); }
		else if (!strcmp(key, "optimized_model")) copy_text(o->optimized_model, sizeof o->optimized_model, v);
		else if (!strcmp(key, "config") && v->kind == SKJ_OBJ) {
			for (skj *e = v->child; e && ok; e = e->next) {
				char buf[64];
				const char *t = skj_text(e, buf, sizeof buf);
				size_t n = strlen(o->config);

				if (n + strlen(e->key) + strlen(t) + 2 >= sizeof o->config) ok = bo_fail(SK_E_VALUE, "config must be a small map of session config entries");
				else snprintf(o->config + n, sizeof o->config - n, "%s=%s\n", e->key, t);
			}
		} else if (!strcmp(key, "optimization")) {
			if (v->kind == SKJ_STR && lower_eq(v->str, "disabled")) o->opt_level = ORT_DISABLE_ALL;
			else if (v->kind == SKJ_STR && lower_eq(v->str, "basic")) o->opt_level = ORT_ENABLE_BASIC;
			else if (v->kind == SKJ_STR && lower_eq(v->str, "extended")) o->opt_level = ORT_ENABLE_EXTENDED;
			else if (v->kind == SKJ_STR && lower_eq(v->str, "all")) o->opt_level = ORT_ENABLE_ALL;
			else ok = bo_fail(SK_E_VALUE, "optimization must be 'disabled', 'basic', 'extended' or 'all'");
		}
		skj_free(v);
		if (!ok) return false;
	}
	return true;
}

void bo_opts_key(const bo_session_opts *o, char *buf, size_t n)
{
	snprintf(buf, n, "t%d;o%d;c%d:%d;g%d;a%d;k%d;f%d;d%d;m%s;%s", o->threads, o->opt_level, o->cuda, o->cuda_device, o->cuda_graph, o->no_cpu_arena, o->no_plugin_kernels, o->no_tf32, o->deterministic, o->optimized_model, o->config);
}

/* The physical cores of the NUMA node that the process runs on (and may use): ONNX Runtime's default is one thread per core of the machine, which on a two socket box spreads a
 * memory bound model over both memory controllers (SmolLM2: 28 threads 30 % slower than 8, 14 are the best). 0 where the topology is not known: ONNX Runtime's default. */
static int node_cores(void)
{
#if defined(__linux__)
	static int cached = -1;
	cpu_set_t allowed;
	int cpu, found = 0, ncores = 0;
	char path[128], line[4096];
	int seen[1024][2], nseen = 0;
	FILE *f;

	if (cached >= 0) return cached;
	cached = 0;
	cpu = sched_getcpu();
	if (cpu < 0 || sched_getaffinity(0, sizeof allowed, &allowed) != 0) return 0;
	for (int node = 0; node < 64 && !found; node++) {
		snprintf(path, sizeof path, "/sys/devices/system/node/node%d/cpulist", node);
		if (!(f = fopen(path, "r"))) { if (node > 0) break; continue; }
		if (fgets(line, sizeof line, f)) {
			bool in_node = false;
			int lo, hi, n;
			const char *p = line;

			while (sscanf(p, "%d%n", &lo, &n) == 1) {   /* "0-13,28-41" */
				p += n; hi = lo;
				if (*p == '-') { p++; sscanf(p, "%d%n", &hi, &n); p += n; }
				if (cpu >= lo && cpu <= hi) in_node = true;
				if (*p == ',') p++; else break;
			}
			if (in_node) {
				found = 1;
				p = line;
				while (sscanf(p, "%d%n", &lo, &n) == 1) {
					p += n; hi = lo;
					if (*p == '-') { p++; sscanf(p, "%d%n", &hi, &n); p += n; }
					for (int c = lo; c <= hi && c < 1024; c++) {
						int pkg = 0, core = c;
						FILE *t;

						if (!CPU_ISSET(c, &allowed)) continue;
						snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
						if ((t = fopen(path, "r"))) { if (fscanf(t, "%d", &core) != 1) core = c; fclose(t); }
						snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
						if ((t = fopen(path, "r"))) { if (fscanf(t, "%d", &pkg) != 1) pkg = 0; fclose(t); }
						{
							bool dup = false;

							for (int i = 0; i < nseen; i++) if (seen[i][0] == pkg && seen[i][1] == core) dup = true;
							if (!dup && nseen < 1024) { seen[nseen][0] = pkg; seen[nseen++][1] = core; ncores++; }
						}
					}
					if (*p == ',') p++; else break;
				}
			}
		}
		fclose(f);
	}
	cached = ncores;
	return cached;
#else
	return 0;
#endif
}

/* A failure of the CUDA provider (at its creation or at the session's): ONNX Runtime's words and what the CUDA build needs */
static void cuda_failed(OrtStatus *st)
{
	bo_fail(SK_E_DEVICE, "The CUDA execution provider cannot be used: %s. A CPU-only build of ONNX Runtime has no CUDA provider; the CUDA build of ONNX Runtime (tools/fetch-onnxruntime.sh cuda12, or cuda13 for the 13 build) "
		"needs, on the library path (LD_LIBRARY_PATH, or the rpath of the process), the libraries it was built with: libcudart.so.12 (12.4 or newer), libcublas.so.12, libcublasLt.so.12, "
		"libcudnn.so.9, libcufft.so.11, libcurand.so.10 (the nvidia pip packages carry them: nvidia/*/lib), and a driver that supports that CUDA version (libcuda.so.1)",
		bo_api->GetErrorMessage(st));
	bo_api->ReleaseStatus(st);
}


double bo_now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

OrtSession *bo_session_create(const bo_session_opts *o, const void *model_data, size_t model_len, const char *model_path)
{
	return bo_session_create_ext(o, model_data, model_len, model_path, NULL);
}

/* ---- sessions kept on disk -------------------------------------------------------------------------------------
 * With the session_dir option, a program whose weights are large is not given to ONNX Runtime as memory (which copies every initializer once while the session is made: a 27B model
 * peaks at twice its weights in anonymous memory), but as a directory: model.onnx, the files the weights are mapped from (hard links to the weight store below) and
 * 'data.bin' for the constants that are not files. ONNX Runtime maps those files and copies them to the device straight from the mapping. The directory is named by a hash of the
 * model, the options, the ONNX Runtime version and the identity (size, modification time) of the files, so another process with the same program finds it and skips the translation's
 * file writing; the optimized graph is saved there too (optimized.onnx) and loaded instead of optimizing again. */

static bool dir_make(const char *d)
{
	char tmp[1100];

	snprintf(tmp, sizeof tmp, "%s", d);
	for (char *p = tmp + 1; *p; p++) {
		if (*p == '/') { *p = 0; mkdir(tmp, 0777); *p = '/'; }
	}
	return (mkdir(tmp, 0777) == 0 || errno == EEXIST);
}

static bool file_copy(const char *from, const char *to)
{
	FILE *a = fopen(from, "rb"), *b = a ? fopen(to, "wb") : NULL;
	char *buf = malloc(1 << 20);
	size_t n;
	bool ok = a && b && buf;

	while (ok && (n = fread(buf, 1, 1 << 20, a)) > 0) ok = fwrite(buf, 1, n, b) == n;
	if (a) fclose(a);
	if (b) fclose(b);
	free(buf);
	return ok;
}

/* the directory of the session of this model, made if it does not exist yet (*fresh) */
/* two 64-bit FNV-1a lanes with different seeds: a 128-bit name for the directory */
typedef struct { uint64_t a, b; } h128;
static void h_update(h128 *h, const void *data, size_t n)
{
	const uint8_t *p = data;
	for (size_t i = 0; i < n; i++) { h->a = (h->a ^ p[i]) * 1099511628211ULL; h->b = (h->b ^ p[i]) * 0x100000001b3ULL ^ (h->b >> 29); }
}

static bool session_dir_for(const bo_session_opts *o, const void *model_data, size_t model_len, const bo_model *m, char *dir, size_t dirlen, bool *fresh)
{
	h128 h = { 1469598103934665603ULL, 0x9e3779b97f4a7c15ULL };
	char hex[33], ok[1200];

	bo_opts_key(o, ok, sizeof ok);
	h_update(&h, model_data, model_len);
	h_update(&h, ok, strlen(ok));
	h_update(&h, bo_library_version, strlen(bo_library_version));
	for (uint32_t i = 0; i < m->nfiles; i++) {
		struct stat st;

		if (stat(m->files[i], &st) != 0) return false;
		h_update(&h, m->files[i], strlen(m->files[i]));
		h_update(&h, &st.st_size, sizeof st.st_size);
		h_update(&h, &st.st_mtime, sizeof st.st_mtime);
	}
	for (uint32_t i = 0; i < m->next; i++) if (m->ext[i].in_blob) h_update(&h, m->ext[i].ptr, m->ext[i].len);
	snprintf(hex, sizeof hex, "%016llx%016llx", (unsigned long long)h.a, (unsigned long long)h.b);
	snprintf(dir, dirlen, "%s/%s", o->session_dir, hex);
	{
		char ready[1200];

		snprintf(ready, sizeof ready, "%s/ready", dir);
		*fresh = access(ready, F_OK) != 0;
	}
	return true;
}

/* ---- the weight store of the session directories ----
 * Weight files and data.bin are kept once, in <session_dir>/blobs/<content hash>-<size>, and a session directory holds hard links to
 * them: sessions that differ only in their options or graph share the bytes. The content hash of a weight file is computed once per
 * file identity (device, inode, size, modification time) and remembered in blobs/ids/. After a new session directory is made, the
 * least recently used directories (by the time of their 'ready' file, touched on every use) are removed while the cache is larger than
 * session_cache_max, and then every blob that no directory links any more. Directories used in the last minute are never removed. */

typedef struct { uint64_t a, b; } bh;

static void bh_update(bh *h, const void *data, size_t n)
{
	const uint8_t *p = data;
	size_t i = 0;

	for (; i + 8 <= n; i += 8) {
		uint64_t w;
		memcpy(&w, p + i, 8);
		h->a = (h->a ^ w) * 0x9e3779b97f4a7c15ULL; h->a ^= h->a >> 31;
		h->b = (h->b + w) * 0xc2b2ae3d27d4eb4fULL; h->b ^= h->b >> 29;
	}
	for (; i < n; i++) { h->a = (h->a ^ p[i]) * 0x100000001b3ULL; h->b = (h->b + p[i]) * 0xc2b2ae3d27d4eb4fULL; }
}

static void bh_name(const bh *h, uint64_t size, char *out, size_t n) { snprintf(out, n, "%016llx%016llx-%llu", (unsigned long long)h->a, (unsigned long long)h->b, (unsigned long long)size); }

/* the blob name of a file's content: remembered by the file's identity */
static bool blob_name_of_file(const char *store, const char *path, char *name, size_t n)
{
	struct stat st;
	char idp[2400];
	FILE *f;
	bh h = { 0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL };
	uint8_t *buf;
	size_t got;

	if (stat(path, &st) != 0) return false;
	snprintf(idp, sizeof idp, "%s/ids/%llx-%llx-%llx-%lld.%ld", store, (unsigned long long)st.st_dev, (unsigned long long)st.st_ino, (unsigned long long)st.st_size, (long long)st.st_mtim.tv_sec, (long)st.st_mtim.tv_nsec);
	if ((f = fopen(idp, "r"))) {
		bool ok = fgets(name, (int)n, f) != NULL;
		fclose(f);
		if (ok && name[0]) return true;
	}
	if (!(f = fopen(path, "rb"))) return false;
	buf = malloc(1 << 22);
	while ((got = fread(buf, 1, 1 << 22, f)) > 0) bh_update(&h, buf, got);
	free(buf);
	fclose(f);
	bh_name(&h, (uint64_t)st.st_size, name, n);
	if ((f = fopen(idp, "w"))) { fputs(name, f); fclose(f); }
	return true;
}

/* puts tmp (a complete file) into the store as `name` (unless a blob of that name is there already) */
static bool blob_commit(const char *store, const char *tmp, const char *name, char *blob, size_t n)
{
	snprintf(blob, n, "%s/%s", store, name);
	if (access(blob, F_OK) == 0) { unlink(tmp); return true; }
	if (rename(tmp, blob) == 0) return true;
	unlink(tmp);
	return false;
}

static bool blob_of_file(const char *store, const char *path, char *blob, size_t n)
{
	char name[96], tmp[2400];
	static unsigned seq;

	if (!blob_name_of_file(store, path, name, sizeof name)) return false;
	snprintf(blob, n, "%s/%s", store, name);
	if (access(blob, F_OK) == 0) return true;
	snprintf(tmp, sizeof tmp, "%s/.tmp.%d.%u", store, (int)getpid(), __atomic_fetch_add(&seq, 1, __ATOMIC_RELAXED));
	if (link(path, tmp) != 0 && !file_copy(path, tmp)) { unlink(tmp); return false; }
	return blob_commit(store, tmp, name, blob, n);
}

/* links `to` to the blob (a copy where links do not work) */
static bool blob_place(const char *blob, const char *to)
{
	unlink(to);
	return link(blob, to) == 0 || file_copy(blob, to);
}

/* the file at path becomes a link to the blob of its content (files that ONNX Runtime wrote itself: optimized.bin) */
static void blob_adopt(const char *store, const char *path)
{
	char blob[2400], tmp[2400];

	if (!blob_of_file(store, path, blob, sizeof blob)) return;
	snprintf(tmp, sizeof tmp, "%s.adopt.%d", path, (int)getpid());
	if (link(blob, tmp) == 0 && rename(tmp, path) != 0) unlink(tmp);
}

/* ---- the size cap ---- */

typedef struct { dev_t dev; ino_t ino; uint32_t seen; nlink_t nlink; uint64_t bytes; } inode_use;
typedef struct { inode_use *v; size_t n, cap; } inode_set;

static inode_use *inode_note(inode_set *s, const struct stat *st)
{
	for (size_t i = 0; i < s->n; i++) if (s->v[i].ino == st->st_ino && s->v[i].dev == st->st_dev) { s->v[i].seen++; return &s->v[i]; }
	if (s->n == s->cap) { s->cap = s->cap ? s->cap * 2 : 256; s->v = realloc(s->v, s->cap * sizeof *s->v); }
	s->v[s->n] = (inode_use){ st->st_dev, st->st_ino, 1, st->st_nlink, (uint64_t)st->st_blocks * 512 };
	return &s->v[s->n++];
}

static void inode_walk(inode_set *s, const char *dir, int depth)
{
	DIR *d = opendir(dir);
	struct dirent *e;
	char p[2400];
	struct stat st;

	if (!d) return;
	while ((e = readdir(d))) {
		if (e->d_name[0] == '.' && (!e->d_name[1] || (e->d_name[1] == '.' && !e->d_name[2]))) continue;
		snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
		if (lstat(p, &st) != 0) continue;
		if (S_ISDIR(st.st_mode)) { if (depth < 3) inode_walk(s, p, depth + 1); }
		else if (S_ISREG(st.st_mode)) inode_note(s, &st);
	}
	closedir(d);
}

/* the bytes the cache takes: every inode once, not counting files that are also linked from outside it (a weight file the store links) */
static uint64_t cache_bytes(const char *root)
{
	inode_set s = { 0 };
	uint64_t total = 0;

	inode_walk(&s, root, 0);
	for (size_t i = 0; i < s.n; i++) if (s.v[i].seen >= s.v[i].nlink) total += s.v[i].bytes;
	free(s.v);
	return total;
}

static void tree_remove(const char *dir)
{
	DIR *d = opendir(dir);
	struct dirent *e;
	char p[2400];
	struct stat st;

	if (d) {
		while ((e = readdir(d))) {
			if (e->d_name[0] == '.' && (!e->d_name[1] || (e->d_name[1] == '.' && !e->d_name[2]))) continue;
			snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
			if (lstat(p, &st) == 0 && S_ISDIR(st.st_mode)) tree_remove(p); else unlink(p);
		}
		closedir(d);
	}
	rmdir(dir);
}

static bool is_session_name(const char *n) { size_t k = strspn(n, "0123456789abcdef"); return k == 32 && !n[k]; }

/* blobs that no session directory links any more (and their remembered names) */
static void blobs_collect(const char *store)
{
	DIR *d = opendir(store);
	struct dirent *e;
	char p[2700], ids[2400];
	struct stat st;

	if (!d) return;
	while ((e = readdir(d))) {
		if (e->d_name[0] == '.' && strncmp(e->d_name, ".tmp.", 5)) continue;
		snprintf(p, sizeof p, "%s/%s", store, e->d_name);
		if (lstat(p, &st) != 0 || !S_ISREG(st.st_mode)) continue;
		if (!strncmp(e->d_name, ".tmp.", 5)) { if (st.st_mtime < time(NULL) - 86400) unlink(p); continue; }   /* a writer that died */
		if (st.st_nlink == 1) unlink(p);
	}
	closedir(d);
	snprintf(ids, sizeof ids, "%s/ids", store);
	if ((d = opendir(ids))) {   /* names of blobs that are gone are computed again when needed: drop those of files that changed or vanished */
		while ((e = readdir(d))) {
			char name[96] = "", bp[2400];
			FILE *f;

			if (e->d_name[0] == '.') continue;
			snprintf(p, sizeof p, "%s/%s", ids, e->d_name);
			if ((f = fopen(p, "r"))) { if (!fgets(name, sizeof name, f)) name[0] = 0; fclose(f); }
			snprintf(bp, sizeof bp, "%s/%s", store, name);
			if (!name[0] || access(bp, F_OK) != 0) unlink(p);
		}
		closedir(d);
	}
}

typedef struct { char name[256]; time_t used; } sess_use;
static int sess_cmp(const void *a, const void *b) { time_t x = ((const sess_use *)a)->used, y = ((const sess_use *)b)->used; return x < y ? -1 : x > y; }

static void cache_trim(const char *root, uint64_t cap, const char *keep)
{
	DIR *d;
	struct dirent *e;
	sess_use *v = NULL;
	size_t n = 0, cap_v = 0;
	char p[2400], store[2400];
	time_t now = time(NULL);

	snprintf(store, sizeof store, "%s/blobs", root);
	blobs_collect(store);
	if (!cap || cache_bytes(root) <= cap || !(d = opendir(root))) return;
	while ((e = readdir(d))) {
		struct stat st;

		if (!is_session_name(e->d_name) || !strcmp(e->d_name, keep)) continue;
		snprintf(p, sizeof p, "%s/%s/ready", root, e->d_name);
		if (stat(p, &st) != 0) { snprintf(p, sizeof p, "%s/%s", root, e->d_name); if (stat(p, &st) != 0) continue; }   /* unfinished: by the directory's own time */
		if (st.st_mtime > now - 60) continue;
		if (n == cap_v) { cap_v = cap_v ? cap_v * 2 : 32; v = realloc(v, cap_v * sizeof *v); }
		snprintf(v[n].name, sizeof v[n].name, "%s", e->d_name);
		v[n++].used = st.st_mtime;
	}
	closedir(d);
	qsort(v, n, sizeof *v, sess_cmp);
	for (size_t i = 0; i < n && cache_bytes(root) > cap; i++) {
		snprintf(p, sizeof p, "%s/%s", root, v[i].name);
		tree_remove(p);
		blobs_collect(store);
	}
	free(v);
}

static bool session_dir_fill(const char *root, const char *dir, const void *model_data, size_t model_len, const bo_model *m)
{
	char path[1200], to[1200], store[1200], ids[2400], blob[2400];
	FILE *f;

	snprintf(store, sizeof store, "%s/blobs", root);
	snprintf(ids, sizeof ids, "%s/ids", store);
	if (!dir_make(dir) || !dir_make(ids)) return false;
	for (uint32_t i = 0; i < m->nfiles; i++) {
		snprintf(to, sizeof to, "%s/f%u", dir, i);
		if (!blob_of_file(store, m->files[i], blob, sizeof blob) || !blob_place(blob, to)) return false;
	}
	if (m->blob_len) {
		bh h = { 0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL };
		char name[96], tmp[2400];
		uint64_t at = 0;
		static const char zeros[4096];

		snprintf(tmp, sizeof tmp, "%s/.tmp.%d.data", store, (int)getpid());
		if (!(f = fopen(tmp, "wb"))) return false;
		for (uint32_t i = 0; i < m->next; i++) {   /* in file order (the hash is of the bytes as they lie in the file, gaps zero) */
			if (!m->ext[i].in_blob) continue;
			while (at < m->ext[i].blob_off) { size_t k = m->ext[i].blob_off - at > sizeof zeros ? sizeof zeros : (size_t)(m->ext[i].blob_off - at); bh_update(&h, zeros, k); at += k; }
			if (fseek(f, (long)m->ext[i].blob_off, SEEK_SET) != 0 || fwrite(m->ext[i].ptr, 1, m->ext[i].len, f) != m->ext[i].len) { fclose(f); unlink(tmp); return false; }
			bh_update(&h, m->ext[i].ptr, m->ext[i].len);
			at += m->ext[i].len;
		}
		if (fclose(f) != 0) { unlink(tmp); return false; }
		bh_name(&h, at, name, sizeof name);
		snprintf(path, sizeof path, "%s/data.bin", dir);
		if (!blob_commit(store, tmp, name, blob, sizeof blob) || !blob_place(blob, path)) return false;
	}
	snprintf(path, sizeof path, "%s/model.onnx", dir);
	if (!(f = fopen(path, "wb"))) return false;
	if (fwrite(model_data, 1, model_len, f) != model_len) { fclose(f); return false; }
	return fclose(f) == 0;
}

/* ---- weights in device memory, shared by the CUDA sessions of the process ----
 * A program translated per shape (a model over T tokens: SK_BACKEND_SPECIALIZE_SYMBOLIC) is several sessions with the same large constants. Each is
 * uploaded once (keyed by its host memory and the device) and given to every session as a pre-allocated initializer on the device, which ONNX Runtime
 * uses where it is (AddInitializer): one copy of the weights for all of them. An upload is freed with the last session that uses it. */
typedef struct { const void *ptr; size_t len; int dev; unsigned long long dptr; OrtValue *val; uint32_t rc; } dweight;
typedef struct { OrtSession *s; dweight **w; uint32_t n; } dsession;
static dweight **dws; static uint32_t ndw, capdw;
static dsession *dss; static uint32_t nds, capds;
static pthread_mutex_t dw_lock = PTHREAD_MUTEX_INITIALIZER;
static void *cu;
static int (*cu_init)(unsigned), (*cu_dev_get)(int *, int), (*cu_retain)(void **, int), (*cu_push)(void *), (*cu_pop)(void **);
static int (*cu_alloc)(unsigned long long *, size_t), (*cu_free)(unsigned long long), (*cu_htod)(unsigned long long, const void *, size_t);
static uint64_t dw_bytes;

static bool cu_load(void)
{
	if (cu) return true;
	if (!(cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL))) return false;
	*(void **)&cu_init = dlsym(cu, "cuInit"); *(void **)&cu_dev_get = dlsym(cu, "cuDeviceGet"); *(void **)&cu_retain = dlsym(cu, "cuDevicePrimaryCtxRetain");
	*(void **)&cu_push = dlsym(cu, "cuCtxPushCurrent_v2"); *(void **)&cu_pop = dlsym(cu, "cuCtxPopCurrent_v2");
	*(void **)&cu_alloc = dlsym(cu, "cuMemAlloc_v2"); *(void **)&cu_free = dlsym(cu, "cuMemFree_v2"); *(void **)&cu_htod = dlsym(cu, "cuMemcpyHtoD_v2");
	if (!cu_init || !cu_dev_get || !cu_retain || !cu_push || !cu_pop || !cu_alloc || !cu_free || !cu_htod || cu_init(0)) { dlclose(cu); cu = NULL; return false; }
	return true;
}

/* the device copy of an initializer (a new reference), or NULL (no driver, no memory: the caller gives it as host memory) */
static dweight *dw_get(const bo_ext *x, int dev)
{
	dweight *w = NULL;
	void *ctx = NULL, *old = NULL;
	int d;
	OrtMemoryInfo *mi = NULL;

	pthread_mutex_lock(&dw_lock);
	for (uint32_t i = 0; i < ndw; i++) if (dws[i]->ptr == x->ptr && dws[i]->len == x->len && dws[i]->dev == dev) { w = dws[i]; w->rc++; break; }
	if (w || !cu_load() || cu_dev_get(&d, dev) || cu_retain(&ctx, d) || cu_push(ctx)) { pthread_mutex_unlock(&dw_lock); return w; }
	w = calloc(1, sizeof *w);
	w->ptr = x->ptr; w->len = x->len; w->dev = dev; w->rc = 1;
	if (cu_alloc(&w->dptr, x->len ? x->len : 1) || (x->len && cu_htod(w->dptr, x->ptr, x->len))) { if (w->dptr) cu_free(w->dptr); free(w); w = NULL; }
	cu_pop(&old);
	if (w && (!bo_check(bo_api->CreateMemoryInfo("Cuda", OrtDeviceAllocator, dev, OrtMemTypeDefault, &mi))
		|| !bo_check(bo_api->CreateTensorWithDataAsOrtValue(mi, (void *)(uintptr_t)w->dptr, x->len, x->dims, (size_t)x->nd, (ONNXTensorElementDataType)bo_onnx_type(x->dtype), &w->val)))) {
		cu_push(ctx); cu_free(w->dptr); cu_pop(&old);
		free(w); w = NULL;
	}
	if (mi) bo_api->ReleaseMemoryInfo(mi);
	if (w) {
		if (ndw == capdw) { capdw = capdw ? 2 * capdw : 64; dws = realloc(dws, capdw * sizeof *dws); }
		dws[ndw++] = w;
		dw_bytes += x->len;
		if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "[onnxruntime] device weight %s: %zu bytes uploaded (%" PRIu64 " in all)\n", x->name, x->len, dw_bytes);
	}
	pthread_mutex_unlock(&dw_lock);
	return w;
}

static void dw_unref(dweight *w)
{
	void *ctx = NULL, *old = NULL;
	int d;

	pthread_mutex_lock(&dw_lock);
	if (--w->rc == 0) {
		for (uint32_t i = 0; i < ndw; i++) if (dws[i] == w) { dws[i] = dws[--ndw]; break; }
		bo_api->ReleaseValue(w->val);
		if (!cu_dev_get(&d, w->dev) && !cu_retain(&ctx, d) && !cu_push(ctx)) { cu_free(w->dptr); cu_pop(&old); }
		dw_bytes -= w->len;
		free(w);
	}
	pthread_mutex_unlock(&dw_lock);
}

/* releases a session, and its references to device weights */
void bo_session_release(OrtSession *s)
{
	dsession ds = { 0 };

	pthread_mutex_lock(&dw_lock);
	for (uint32_t i = 0; i < nds; i++) if (dss[i].s == s) { ds = dss[i]; dss[i] = dss[--nds]; break; }
	pthread_mutex_unlock(&dw_lock);
	bo_api->ReleaseSession(s);
	for (uint32_t i = 0; i < ds.n; i++) dw_unref(ds.w[i]);
	free(ds.w);
}

/* the bytes of the shared device weights (stats) */
uint64_t bo_device_weight_bytes(void) { return dw_bytes; }

OrtSession *bo_session_create_ext(const bo_session_opts *o, const void *model_data, size_t model_len, const char *model_path, const void *model)
{
	dweight **held = NULL;
	uint32_t nheld = 0;
	const bo_model *m = model;
	const bo_ext *ext = m ? m->ext : NULL;
	uint32_t next = m ? m->next : 0;
	char dir[1100], mpath[1200], opath[1200];
	bool fresh = false, have_opt = false, save_opt = false;
	char odir[1200], otmp[1200];
	OrtSessionOptions *so = NULL;
	OrtSession *session = NULL;
	OrtEnv *e = bo_env();
	int threads = o->threads;

	if (!e) return NULL;
	double t0 = bo_now(), t1;
	if (m && m->file_mode) {
		if (!session_dir_for(o, model_data, model_len, m, dir, sizeof dir, &fresh)) { bo_fail(SK_E_IO, "Cannot read the weight files of the session"); return NULL; }
		if (fresh && !session_dir_fill(o->session_dir, dir, model_data, model_len, m)) { bo_fail(SK_E_IO, "Cannot write the session directory '%s': %s", dir, strerror(errno)); return NULL; }
		snprintf(opath, sizeof opath, "%s/opt/optimized.onnx", dir);
		have_opt = o->optimized_cache && access(opath, F_OK) == 0;
		snprintf(mpath, sizeof mpath, "%s/%s", dir, have_opt ? "opt/optimized.onnx" : "model.onnx");
		model_path = mpath;
		model_data = NULL;
		ext = NULL;
		next = 0;
	}
	double tdir = bo_now();
	if (m && m->file_mode) {   /* the weight files are read ahead, in large sequential reads (ONNX Runtime reads them through a mapping, a page fault at a time: 300 s instead of 30 for a 27B from an SSD) */
		DIR *dd = opendir(dir);
		struct dirent *de;
		while (dd && (de = readdir(dd))) {
			char fp[1400];
			int fd;
			if (de->d_name[0] == '.') continue;
			snprintf(fp, sizeof fp, "%s/%s", dir, de->d_name);
			if ((fd = open(fp, O_RDONLY)) >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED); close(fd); }
		}
		if (dd) closedir(dd);
	}
	if (!bo_check(bo_api->CreateSessionOptions(&so))) return NULL;
	if (!bo_add_ops(so)) goto fail;   /* skein.* operators (kernels of named operations and fusions) */
	if (threads < 0) threads = node_cores();
	if (threads > 0) {
		if (!bo_check(bo_api->SetIntraOpNumThreads(so, threads)) || !bo_check(bo_api->SetInterOpNumThreads(so, 1))) goto fail;
	}
	if (!bo_check(bo_api->SetSessionGraphOptimizationLevel(so, (GraphOptimizationLevel)o->opt_level))) goto fail;
	if (o->deterministic && bo_api_version >= 17 && !bo_check(bo_api->SetDeterministicCompute(so, true))) goto fail;
	if (!bo_check(bo_api->SetSessionLogSeverityLevel(so, getenv("SKEIN_ONNXRUNTIME_LOG") ? atoi(getenv("SKEIN_ONNXRUNTIME_LOG")) : 4))) goto fail;   /* SKEIN_ONNXRUNTIME_LOG=0: verbose */
	if (o->no_cpu_arena && !bo_check(bo_api->DisableCpuMemArena(so))) goto fail;
	if (o->optimized_model[0] && !bo_check(bo_api->SetOptimizedModelFilePath(so, o->optimized_model))) goto fail;
	if (m && m->file_mode && o->optimized_cache && !have_opt) {   /* the optimized graph is kept next to the model: a later process loads it instead of optimizing again (written apart, then renamed: never half there) */
		snprintf(odir, sizeof odir, "%s/opt", dir);
		snprintf(otmp, sizeof otmp, "%s/opt.%d", dir, (int)getpid());
		if (dir_make(otmp)) {
			char tmpo[1300];

			snprintf(tmpo, sizeof tmpo, "%s/optimized.onnx", otmp);
			save_opt = true;
			if (!bo_check(bo_api->SetOptimizedModelFilePath(so, tmpo)) || !bo_check(bo_api->AddSessionConfigEntry(so, "session.optimized_model_external_initializers_file_name", "optimized.bin")) || !bo_check(bo_api->AddSessionConfigEntry(so, "session.optimized_model_external_initializers_min_size_in_bytes", "1048576"))) goto fail;
		}
	}
	for (const char *l = o->config; *l; ) {
		const char *nl = strchr(l, '\n'), *eq = memchr(l, '=', nl - l);
		char k[256], v[256];

		if (!eq) break;
		snprintf(k, sizeof k, "%.*s", (int)(eq - l), l);
		snprintf(v, sizeof v, "%.*s", (int)(nl - eq - 1), eq + 1);
		if (!bo_check(bo_api->AddSessionConfigEntry(so, k, v))) goto fail;
		l = nl + 1;
	}
	if (getenv("SKEIN_ONNXRUNTIME_PROFILE") && !bo_check(bo_api->EnableProfiling(so, getenv("SKEIN_ONNXRUNTIME_PROFILE")))) goto fail;
	if (o->cuda) {
		OrtCUDAProviderOptionsV2 *co = NULL;
		char dev[16];
		/* the arena grows by what is asked (not to the next power of two) and the weights are allocated outside it: about 200 MB less on a 27B split */
		const char *keys[4] = { "device_id", "arena_extend_strategy", "use_tf32", "enable_cuda_graph" }, *vals[4] = { dev, "kSameAsRequested", o->no_tf32 ? "0" : "1", "1" };

		snprintf(dev, sizeof dev, "%d", o->cuda_device);
		if (!bo_check(bo_api->AddSessionConfigEntry(so, "session.use_device_allocator_for_initializers", "1"))) goto fail;
		OrtStatus *pst = bo_api->CreateCUDAProviderOptions(&co);

		if (pst) { cuda_failed(pst); goto fail; }
		OrtStatus *cst = bo_api->UpdateCUDAProviderOptions(co, keys, vals, o->cuda_graph ? 4 : 3);

		if (!cst) cst = bo_api->SessionOptionsAppendExecutionProvider_CUDA_V2(so, co);
		if (cst) {
			cuda_failed(cst);
			bo_api->ReleaseCUDAProviderOptions(co);
			goto fail;
		}
		bo_api->ReleaseCUDAProviderOptions(co);
	}
	if (next && o->cuda && o->shared_weights) {   /* the large constants: uploaded once, shared by the sessions (above) */
		/* every one is given as its device copy (AddInitializer), which the session uses where it is; the host memory is given as well (below), for what
		 * the optimizer computes from a constant (a folded constant is the session's own) */
		held = calloc(next, sizeof *held);
		for (uint32_t i = 0; i < next; i++) {
			if (!(held[nheld] = dw_get(&ext[i], o->cuda_device))) { bo_fail(SK_E_DEVICE, "onnxruntime: no device memory for the weight '%s' (%zu bytes)", ext[i].name, ext[i].len); goto fail; }
			if (!bo_check(bo_api->AddInitializer(so, ext[i].name, held[nheld++]->val))) goto fail;
		}
	}
	if (next) {   /* the large constants are the caller's memory, not part of the model's bytes */
		const char **names = emalloc(next * sizeof(char *));
		const OrtValue **vals = ecalloc(next, sizeof(OrtValue *));
		OrtMemoryInfo *cmi = NULL;
		bool eok = bo_check(bo_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cmi));

		for (uint32_t i = 0; eok && i < next; i++) {
			names[i] = ext[i].name;
			eok = bo_check(bo_api->CreateTensorWithDataAsOrtValue(cmi, (void *)ext[i].ptr, ext[i].len, ext[i].dims, (size_t)ext[i].nd, (ONNXTensorElementDataType)bo_onnx_type(ext[i].dtype), (OrtValue **)&vals[i]));
		}
		if (eok) eok = bo_check(bo_api->AddExternalInitializers(so, names, vals, next));
		for (uint32_t i = 0; i < next; i++) if (vals[i]) bo_api->ReleaseValue((OrtValue *)vals[i]);
		if (cmi) bo_api->ReleaseMemoryInfo(cmi);
		efree(names); efree(vals);
		if (!eok) goto fail;
	}
	t1 = bo_now();
	{
		OrtStatus *sst = model_data ? bo_api->CreateSessionFromArray(e, model_data, model_len, so, &session) : bo_api->CreateSession(e, model_path, so, &session);
		if (getenv("SKEIN_TIMING"))
			fprintf(stderr, "[timing] onnxruntime: session directory and options (execution providers loaded) %.2f s (%s, read-ahead started after %.2f s), session creation %.2f s (%s)\n", t1 - t0, m && m->file_mode ? (fresh ? "new" : "found") : "none", tdir - t0, bo_now() - t1,
				have_opt ? "the optimized graph loaded from the cache" : save_opt ? "optimized, saved to the cache" : "optimized");

		if (sst && o->cuda && strstr(bo_api->GetErrorMessage(sst), "CUDA")) { cuda_failed(sst); goto fail; }
		if (!bo_check(sst)) goto fail;
	}
	bo_api->ReleaseSessionOptions(so);
	if (nheld) {   /* the session holds its device weights */
		pthread_mutex_lock(&dw_lock);
		if (nds == capds) { capds = capds ? 2 * capds : 16; dss = realloc(dss, capds * sizeof *dss); }
		dss[nds++] = (dsession){ session, held, nheld };
		pthread_mutex_unlock(&dw_lock);
		held = NULL;
	}
	if (save_opt && rename(otmp, odir) == 0) {
		char store[1200], ob[1300];

		snprintf(store, sizeof store, "%s/blobs", o->session_dir);
		snprintf(ob, sizeof ob, "%s/optimized.bin", odir);
		if (access(ob, F_OK) == 0) blob_adopt(store, ob);
	}
	if (m && m->file_mode) {
		FILE *rf;

		snprintf(opath, sizeof opath, "%s/ready", dir);
		if (fresh) { if ((rf = fopen(opath, "wb"))) fclose(rf); }
		else utimensat(AT_FDCWD, opath, NULL, 0);   /* the time of the last use, for the eviction */
		if (fresh || save_opt) cache_trim(o->session_dir, o->session_cache_max, strrchr(dir, '/') + 1);
	}
#if defined(__GLIBC__)
	/* creating the session copied every initializer once (ONNX Runtime does that for the memory it is given) and freed the copies when they were on the device: the heap would keep them */
	{ double tm = bo_now(); malloc_trim(0); if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] onnxruntime: malloc_trim %.2f s\n", bo_now() - tm); }
#endif
	return session;
fail:
	bo_api->ReleaseSessionOptions(so);
	for (uint32_t i = 0; i < nheld; i++) dw_unref(held[i]);
	free(held);
	return NULL;
}

/* ---- sessions of translated programs: shared by every request of the process ---------------------------------
 * A program without its weights is a small ONNX model, and the same model with the same options gives the same session: it is made once. */

typedef struct { uint8_t *bytes; size_t len; char *optkey; OrtSession *s; uint32_t rc; uint64_t used; } scache;
static scache sessions[32];
static uint32_t nsessions;
static uint64_t session_clock;
static pthread_mutex_t session_lock = PTHREAD_MUTEX_INITIALIZER;

OrtSession *bo_session_shared(const bo_session_opts *o, const uint8_t *model, size_t len)
{
	char k[1200];
	OrtSession *s = NULL;
	scache *e = NULL;

	bo_opts_key(o, k, sizeof k);
	pthread_mutex_lock(&session_lock);
	for (uint32_t i = 0; i < nsessions; i++) {
		if (sessions[i].len == len && !strcmp(sessions[i].optkey, k) && !memcmp(sessions[i].bytes, model, len)) {
			sessions[i].rc++;
			sessions[i].used = ++session_clock;
			s = sessions[i].s;
			break;
		}
	}
	if (!s) {
		s = bo_session_create(o, model, len, NULL);
		if (s) {
			if (nsessions == 32) {   /* the least recently used session that nobody runs */
				uint32_t victim = 32;

				for (uint32_t i = 0; i < nsessions; i++) if (!sessions[i].rc && (victim == 32 || sessions[i].used < sessions[victim].used)) victim = i;
				if (victim < 32) {
					bo_session_release(sessions[victim].s);
					free(sessions[victim].bytes); free(sessions[victim].optkey);
					sessions[victim] = sessions[--nsessions];
				}
			}
			if (nsessions < 32) {
				e = &sessions[nsessions++];
				e->bytes = malloc(len ? len : 1);
				memcpy(e->bytes, model, len);
				e->len = len;
				e->optkey = strdup(k);
				e->s = s;
				e->rc = 1;
				e->used = ++session_clock;
			}
		}
	}
	pthread_mutex_unlock(&session_lock);
	return s;
}

/* a session from bo_session_shared(): a cached one stays, one that did not fit in the cache is released */
void bo_session_unref(OrtSession *s)
{
	bool cached = false;

	pthread_mutex_lock(&session_lock);
	for (uint32_t i = 0; i < nsessions; i++) {
		if (sessions[i].s == s) { if (sessions[i].rc) sessions[i].rc--; cached = true; break; }
	}
	pthread_mutex_unlock(&session_lock);
	if (!cached) bo_session_release(s);
}

uint32_t bo_sessions_count(void)
{
	uint32_t n;

	pthread_mutex_lock(&session_lock);
	n = nsessions;
	pthread_mutex_unlock(&session_lock);
	return n;
}

void bo_sessions_free(void)
{
	pthread_mutex_lock(&session_lock);
	for (uint32_t i = 0; i < nsessions; i++) {
		if (bo_api && getenv("SKEIN_ONNXRUNTIME_PROFILE")) {
			OrtAllocator *al = NULL;
			char *name = NULL;

			if (!bo_api->GetAllocatorWithDefaultOptions(&al)) { OrtStatus *st = bo_api->SessionEndProfiling(sessions[i].s, al, &name); if (st) bo_api->ReleaseStatus(st); }
		}
		if (bo_api) bo_session_release(sessions[i].s);
		free(sessions[i].bytes); free(sessions[i].optkey);
	}
	nsessions = 0;
	pthread_mutex_unlock(&session_lock);
}
