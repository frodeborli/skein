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
	if (!env && !bo_check(bo_api->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "skein", &env))) env = NULL;
	pthread_mutex_unlock(&env_lock);
	return env;
}

void bo_opts_default(bo_session_opts *o)
{
	const char *t = getenv("SKEIN_ONNXRUNTIME_THREADS");

	memset(o, 0, sizeof *o);
	o->threads = t && *t ? atoi(t) : -1;
	o->opt_level = ORT_ENABLE_ALL;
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
		} else if (!strcmp(key, "threads")) o->threads = (int)skj_int(v, -1);
		else if (!strcmp(key, "cuda_graph")) o->cuda_graph = skj_true(v);
		else if (!strcmp(key, "cpu_arena")) o->no_cpu_arena = !skj_true(v);
		else if (!strcmp(key, "optimized_cache")) o->optimized_cache = skj_true(v);
		else if (!strcmp(key, "session_dir")) copy_text(o->session_dir, sizeof o->session_dir, v);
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
	snprintf(buf, n, "t%d;o%d;c%d:%d;g%d;a%d;m%s;%s", o->threads, o->opt_level, o->cuda, o->cuda_device, o->cuda_graph, o->no_cpu_arena, o->optimized_model, o->config);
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


OrtSession *bo_session_create(const bo_session_opts *o, const void *model_data, size_t model_len, const char *model_path)
{
	return bo_session_create_ext(o, model_data, model_len, model_path, NULL);
}

/* ---- sessions kept on disk -------------------------------------------------------------------------------------
 * With the session_dir option, a program whose weights are large is not given to ONNX Runtime as memory (which copies every initializer once while the session is made: a 27B model
 * peaks at twice its weights in anonymous memory), but as a directory: model.onnx, the files the weights are mapped from (hard links, or copies where that is not possible) and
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

static bool session_dir_fill(const char *dir, const void *model_data, size_t model_len, const bo_model *m)
{
	char path[1200], to[1200];
	FILE *f;

	if (!dir_make(dir)) return false;
	for (uint32_t i = 0; i < m->nfiles; i++) {
		snprintf(to, sizeof to, "%s/f%u", dir, i);
		unlink(to);
		if (link(m->files[i], to) != 0 && !file_copy(m->files[i], to)) return false;
	}
	if (m->blob_len) {
		snprintf(path, sizeof path, "%s/data.bin", dir);
		if (!(f = fopen(path, "wb"))) return false;
		for (uint32_t i = 0; i < m->next; i++) {
			if (!m->ext[i].in_blob) continue;
			if (fseek(f, (long)m->ext[i].blob_off, SEEK_SET) != 0 || fwrite(m->ext[i].ptr, 1, m->ext[i].len, f) != m->ext[i].len) { fclose(f); return false; }
		}
		if (fclose(f) != 0) return false;
	}
	snprintf(path, sizeof path, "%s/model.onnx", dir);
	if (!(f = fopen(path, "wb"))) return false;
	if (fwrite(model_data, 1, model_len, f) != model_len) { fclose(f); return false; }
	return fclose(f) == 0;
}

OrtSession *bo_session_create_ext(const bo_session_opts *o, const void *model_data, size_t model_len, const char *model_path, const void *model)
{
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
	if (m && m->file_mode) {
		if (!session_dir_for(o, model_data, model_len, m, dir, sizeof dir, &fresh)) { bo_fail(SK_E_IO, "Cannot read the weight files of the session"); return NULL; }
		if (fresh && !session_dir_fill(dir, model_data, model_len, m)) { bo_fail(SK_E_IO, "Cannot write the session directory '%s': %s", dir, strerror(errno)); return NULL; }
		snprintf(opath, sizeof opath, "%s/opt/optimized.onnx", dir);
		have_opt = o->optimized_cache && access(opath, F_OK) == 0;
		snprintf(mpath, sizeof mpath, "%s/%s", dir, have_opt ? "opt/optimized.onnx" : "model.onnx");
		model_path = mpath;
		model_data = NULL;
		ext = NULL;
		next = 0;
	}
	if (!bo_check(bo_api->CreateSessionOptions(&so))) return NULL;
	if (threads < 0) threads = node_cores();
	if (threads > 0) {
		if (!bo_check(bo_api->SetIntraOpNumThreads(so, threads)) || !bo_check(bo_api->SetInterOpNumThreads(so, 1))) goto fail;
	}
	if (!bo_check(bo_api->SetSessionGraphOptimizationLevel(so, (GraphOptimizationLevel)o->opt_level))) goto fail;
	if (!bo_check(bo_api->SetSessionLogSeverityLevel(so, 4))) goto fail;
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
		const char *keys[2] = { "device_id", "enable_cuda_graph" }, *vals[2] = { dev, "1" };

		snprintf(dev, sizeof dev, "%d", o->cuda_device);
		OrtStatus *pst = bo_api->CreateCUDAProviderOptions(&co);

		if (pst) { cuda_failed(pst); goto fail; }
		OrtStatus *cst = bo_api->UpdateCUDAProviderOptions(co, keys, vals, o->cuda_graph ? 2 : 1);

		if (!cst) cst = bo_api->SessionOptionsAppendExecutionProvider_CUDA_V2(so, co);
		if (cst) {
			cuda_failed(cst);
			bo_api->ReleaseCUDAProviderOptions(co);
			goto fail;
		}
		bo_api->ReleaseCUDAProviderOptions(co);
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
	{
		OrtStatus *sst = model_data ? bo_api->CreateSessionFromArray(e, model_data, model_len, so, &session) : bo_api->CreateSession(e, model_path, so, &session);

		if (sst && o->cuda && strstr(bo_api->GetErrorMessage(sst), "CUDA")) { cuda_failed(sst); goto fail; }
		if (!bo_check(sst)) goto fail;
	}
	bo_api->ReleaseSessionOptions(so);
	if (save_opt) rename(otmp, odir);
	if (fresh) {
		FILE *rf;

		snprintf(opath, sizeof opath, "%s/ready", dir);
		if ((rf = fopen(opath, "wb"))) fclose(rf);
	}
#if defined(__GLIBC__)
	/* creating the session copied every initializer once (ONNX Runtime does that for the memory it is given) and freed the copies when they were on the device: the heap would keep them */
	malloc_trim(0);
#endif
	return session;
fail:
	bo_api->ReleaseSessionOptions(so);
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
					bo_api->ReleaseSession(sessions[victim].s);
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
	if (!cached) bo_api->ReleaseSession(s);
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
		if (bo_api) bo_api->ReleaseSession(sessions[i].s);
		free(sessions[i].bytes); free(sessions[i].optkey);
	}
	nsessions = 0;
	pthread_mutex_unlock(&session_lock);
}
