/* The CUDA runtime, loaded with dlopen like ONNX Runtime itself (nothing is linked: a machine without CUDA only loses the CUDA devices). It copies
 * between host and device memory and allocates device memory for the scalars of CUDA graph runs. The runtime API shares the primary context with
 * ONNX Runtime's CUDA execution provider, so the memory of both is the same memory. Ported from ext-buffers-onnx (cuda.c; the PHP device class
 * lives in php-skein now). */
#include "bo.h"
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>

static void *rt;
static char rt_error[512];
static int rt_devices;
static int (*p_count)(int *), (*p_set)(int), (*p_malloc)(void **, size_t), (*p_free)(void *), (*p_memcpy)(void *, const void *, size_t, int), (*p_sync)(void);
static const char *(*p_errstr)(int);
static int (*p_props)(void *, int);
static int (*p_getdev)(int *), (*p_meminfo)(size_t *, size_t *);

static OrtMemoryInfo *infos[16];
static pthread_mutex_t info_lock = PTHREAD_MUTEX_INITIALIZER;
static bool rt_tried;
static pthread_mutex_t rt_lock = PTHREAD_MUTEX_INITIALIZER;

const char *bo_cuda_error(void) { return rt_error; }
static void ensure_runtime(void);

/* the memory and the UUID (32 hex digits: the physical identity that other backends report for the same card) of a GPU */
bool bo_cuda_device_info(int dev, uint64_t *total, char uuid[33])
{
	unsigned char props[4096];   /* cudaDeviceProp: name[256], cudaUUID_t uuid, luid[8], luidDeviceNodeMask, size_t totalGlobalMem, ... (CUDA 10 to 12) */

	ensure_runtime();
	if (!p_props || p_props(props, dev) != 0) return false;
	for (int i = 0; i < 16; i++) snprintf(uuid + 2 * i, 3, "%02x", props[256 + i]);
	memcpy(total, props + 288, sizeof *total);
	return true;
}

/* NVML (the driver's management library): the memory that this process holds on a GPU, its context included */
typedef struct { unsigned int pid; unsigned long long used; unsigned int gi, ci; } nvml_proc;
static void *nvml;
static int (*n_init)(void), (*n_by_uuid)(const char *, void **), (*n_procs)(void *, unsigned int *, nvml_proc *);

static bool process_mem(int dev, uint64_t *used)
{
	static bool tried;
	static pthread_mutex_t lk = PTHREAD_MUTEX_INITIALIZER;
	char uuid[33], u[48];
	uint64_t total;
	void *h;

	pthread_mutex_lock(&lk);
	if (!tried) {
		tried = true;
		if ((nvml = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL))) {
			*(void **)&n_init = dlsym(nvml, "nvmlInit_v2");
			*(void **)&n_by_uuid = dlsym(nvml, "nvmlDeviceGetHandleByUUID");
			*(void **)&n_procs = dlsym(nvml, "nvmlDeviceGetComputeRunningProcesses_v3");
			if (!n_procs) *(void **)&n_procs = dlsym(nvml, "nvmlDeviceGetComputeRunningProcesses_v2");
			if (!n_init || !n_by_uuid || !n_procs || n_init() != 0) n_procs = NULL;
		}
	}
	pthread_mutex_unlock(&lk);
	if (!n_procs || !bo_cuda_device_info(dev, &total, uuid)) return false;
	snprintf(u, sizeof u, "GPU-%.8s-%.4s-%.4s-%.4s-%.12s", uuid, uuid + 8, uuid + 12, uuid + 16, uuid + 20);
	if (n_by_uuid(u, &h) != 0) return false;
	nvml_proc pr[256];
	unsigned int n = 256;
	if (n_procs(h, &n, pr) != 0) return false;
	for (unsigned int i = 0; i < n; i++) if (pr[i].pid == (unsigned int)getpid()) { *used = pr[i].used; return true; }
	*used = 0;   /* no context on this GPU yet */
	return true;
}

/* the memory this process holds on a GPU (NVML; else the memory in use on it by all processes) and its size */
bool bo_cuda_mem_used(int dev, uint64_t *used, uint64_t *total)
{
	int was = 0;
	size_t fr = 0, tot = 0;

	ensure_runtime();
	if (!p_meminfo || !p_set || !p_getdev || p_getdev(&was) != 0 || p_set(dev) != 0) return false;
	bool ok = p_meminfo(&fr, &tot) == 0;
	p_set(was);
	if (!ok) return false;
	*total = (uint64_t)tot;
	if (!process_mem(dev, used)) *used = (uint64_t)(tot - fr);
	return true;
}

static bool load_runtime(void)
{
	const char *env = getenv("SKEIN_CUDART");
	const char *names[] = { env && env[0] ? env : "libcudart.so.12", "libcudart.so", NULL };

	for (int i = 0; names[i] && !rt; i++) rt = dlopen(names[i], RTLD_NOW | RTLD_GLOBAL);
	if (!rt) {
		snprintf(rt_error, sizeof rt_error, "The CUDA runtime was not found (dlopen of %s: %s). Install CUDA 12 (libcudart.so.12, with cuBLAS 12 and cuDNN 9 for ONNX Runtime) and put it on the library path (LD_LIBRARY_PATH or ldconfig), or name the library in SKEIN_CUDART",
			names[0], dlerror());
		return false;
	}
	*(void **)&p_count = dlsym(rt, "cudaGetDeviceCount");
	*(void **)&p_set = dlsym(rt, "cudaSetDevice");
	*(void **)&p_malloc = dlsym(rt, "cudaMalloc");
	*(void **)&p_free = dlsym(rt, "cudaFree");
	*(void **)&p_memcpy = dlsym(rt, "cudaMemcpy");
	*(void **)&p_sync = dlsym(rt, "cudaDeviceSynchronize");
	*(void **)&p_errstr = dlsym(rt, "cudaGetErrorString");
	*(void **)&p_getdev = dlsym(rt, "cudaGetDevice");
	*(void **)&p_meminfo = dlsym(rt, "cudaMemGetInfo");
	*(void **)&p_props = dlsym(rt, "cudaGetDeviceProperties_v2");
	if (!p_props) *(void **)&p_props = dlsym(rt, "cudaGetDeviceProperties");
	if (!p_count || !p_set || !p_malloc || !p_free || !p_memcpy || !p_sync || !p_errstr) {
		snprintf(rt_error, sizeof rt_error, "The CUDA runtime library lacks cudaMalloc/cudaMemcpy and friends: it is not a CUDA runtime");
		rt = NULL;
		return false;
	}
	if (p_count(&rt_devices) != 0 || rt_devices < 1) {
		snprintf(rt_error, sizeof rt_error, "The CUDA runtime found no GPU (driver missing or no device)");
		rt_devices = 0;
		return false;
	}
	return true;
}

/* the CUDA runtime is loaded (and the driver started: that is not free) the first time anything asks for it */
static void ensure_runtime(void)
{
	pthread_mutex_lock(&rt_lock);
	if (!rt_tried) { rt_tried = true; load_runtime(); }
	pthread_mutex_unlock(&rt_lock);
}

int bo_cuda_device_count(void) { ensure_runtime(); return rt_devices; }

static bool cuda_ok(int rc, const char *what)
{
	if (rc == 0) return true;
	return bo_fail(SK_E_DEVICE, "CUDA %s failed: %s", what, p_errstr ? p_errstr(rc) : "error");
}

static bool need_runtime(void)
{
	ensure_runtime();
	if (rt && rt_devices) return true;
	return bo_fail(SK_E_DEVICE, "%s", rt_error[0] ? rt_error : "CUDA is not available");
}

OrtMemoryInfo *bo_cuda_meminfo(int dev)
{
	OrtMemoryInfo *mi = NULL;

	if (dev < 0 || dev >= 16 || !bo_api) return NULL;
	pthread_mutex_lock(&info_lock);
	if (!infos[dev]) {
		OrtStatus *st = bo_api->CreateMemoryInfo("Cuda", OrtDeviceAllocator, dev, OrtMemTypeDefault, &infos[dev]);

		if (st) { bo_api->ReleaseStatus(st); infos[dev] = NULL; }
	}
	mi = infos[dev];
	pthread_mutex_unlock(&info_lock);
	return mi;
}

bool bo_cuda_copy(void *dst, const void *src, size_t n, int kind, int dev)
{
	if (!need_runtime()) return false;
	if (dev >= 0 && !cuda_ok(p_set(dev), "cudaSetDevice")) return false;
	return cuda_ok(p_memcpy(dst, src, n, kind), "cudaMemcpy");
}

void *bo_cuda_alloc(size_t n, int dev)
{
	void *p = NULL;

	if (!need_runtime() || !cuda_ok(p_set(dev), "cudaSetDevice") || !cuda_ok(p_malloc(&p, n ? n : 1), "cudaMalloc")) return NULL;
	return p;
}

void bo_cuda_release(void *p) { if (p && p_free) p_free(p); }

void bo_cuda_shutdown(void)
{
	for (int i = 0; i < 16; i++) if (infos[i] && bo_api) { bo_api->ReleaseMemoryInfo(infos[i]); infos[i] = NULL; }
}
