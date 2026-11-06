/* The IREE runtime (ported from ext-buffers-iree): one instance per process, the devices it can drive, sessions (a loaded module on a device) and buffers. Everything is linked in
 * statically; the GPU driver libraries (libcuda, libvulkan) are opened by IREE with dlopen, so a machine without them only has fewer devices. */
#include "ir.h"
#include <iree/hal/drivers/init.h>
#include <iree/hal/utils/allocators.h>
#include <iree/modules/hal/types.h>
#include <iree/hal/drivers/cuda/api.h>
#include <iree/async/util/proactor_pool.h>
#include <iree/base/threading/numa.h>
#include <dlfcn.h>
#include <ctype.h>
#include <unistd.h>

static iree_runtime_instance_t *inst;
static char init_err[400];
static bool init_tried;
static ir_dev devs[32];
static uint32_t ndevs;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

const char *ir_kind_name(int k) { static const char *n[] = { "cpu", "cuda", "vulkan", "hip", "metal" }; return k >= 0 && k < IR_NKINDS ? n[k] : "?"; }

const char *ir_status_text(iree_status_t st, char *buf, size_t n)
{
	iree_allocator_t a = iree_allocator_system();
	char *s = NULL;
	iree_host_size_t len = 0;

	if (iree_status_is_ok(st)) { snprintf(buf, n, "ok"); return buf; }
	if (iree_status_to_string(st, &a, &s, &len)) {
		snprintf(buf, n, "%.*s", (int)(len < n - 1 ? len : n - 1), s);
		iree_allocator_free(a, s);
	} else snprintf(buf, n, "IREE error %d", (int)iree_status_code(st));
	iree_status_ignore(st);
	return buf;
}

/* true if ok; a failed status is freed */
static bool ir_ok(iree_status_t s) { if (iree_status_is_ok(s)) return true; iree_status_ignore(s); return false; }
#define CHECK(st, what) do { iree_status_t st_ = (st); if (!iree_status_is_ok(st_)) { char b_[360]; snprintf(err, errlen, "%s: %s", what, ir_status_text(st_, b_, sizeof b_)); goto fail; } } while (0)

bool ir_init(char *err, size_t errlen)
{
	iree_runtime_instance_options_t o;
	iree_status_t st;

	pthread_mutex_lock(&g_lock);
	if (inst) { pthread_mutex_unlock(&g_lock); return true; }
	if (init_tried) { snprintf(err, errlen, "%s", init_err); pthread_mutex_unlock(&g_lock); return false; }
	init_tried = true;
	iree_runtime_instance_options_initialize(&o);
	iree_runtime_instance_options_use_all_available_drivers(&o);
	st = iree_runtime_instance_create(&o, iree_allocator_system(), &inst);
	if (!iree_status_is_ok(st)) {
		char b[360];

		snprintf(init_err, sizeof init_err, "IREE runtime: %s", ir_status_text(st, b, sizeof b));
		inst = NULL;
		snprintf(err, errlen, "%s", init_err);
		pthread_mutex_unlock(&g_lock);
		return false;
	}
	pthread_mutex_unlock(&g_lock);
	return true;
}

/* ---- device enumeration ---- */

static bool dump_text(ir_dev *d, char **out)
{
	iree_string_builder_t sb;
	iree_status_t st;

	iree_string_builder_initialize(iree_allocator_system(), &sb);
	st = iree_hal_driver_dump_device_info(d->driver, d->id, &sb);
	if (!iree_status_is_ok(st)) { iree_status_ignore(st); iree_string_builder_deinitialize(&sb); return false; }
	*out = emalloc(iree_string_builder_size(&sb) + 1);
	memcpy(*out, iree_string_builder_buffer(&sb), iree_string_builder_size(&sb));
	(*out)[iree_string_builder_size(&sb)] = 0;
	iree_string_builder_deinitialize(&sb);
	return true;
}

static const char *find_line(const char *text, const char *key)
{
	size_t kl = strlen(key);

	for (const char *p = text; *p; ) {
		const char *e = strchr(p, '\n');

		while (*p == ' ' || *p == '-' || *p == '#') p++;
		if (!strncmp(p, key, kl)) return p + kl;
		if (!e) break;
		p = e + 1;
	}
	return NULL;
}

/* the AMD GPUs by the name RADV gives them: "AMD Radeon Pro VII (RADV VEGA20)" */
static const char *amd_arch(const char *label)
{
	static const struct { const char *tok, *arch; } t[] = {
		{ "POLARIS10", "gfx803" }, { "POLARIS11", "gfx803" }, { "POLARIS12", "gfx803" }, { "VEGA10", "gfx900" }, { "VEGA20", "gfx906" }, { "RAVEN", "gfx902" },
		{ "NAVI10", "gfx1010" }, { "NAVI12", "gfx1011" }, { "NAVI14", "gfx1012" }, { "NAVI21", "gfx1030" }, { "NAVI22", "gfx1031" }, { "NAVI23", "gfx1032" },
		{ "NAVI24", "gfx1034" }, { "NAVI31", "gfx1100" }, { "NAVI32", "gfx1101" }, { "NAVI33", "gfx1102" }, { "GFX1100", "gfx1100" }, { "VANGOGH", "gfx1033" },
		{ "RENOIR", "gfx90c" }, { "GFX1030", "gfx1030" }, { "GFX1101", "gfx1101" }, { "GFX1151", "gfx1151" }, { "GFX1200", "gfx1200" }, { "GFX1201", "gfx1201" },
	};

	for (size_t i = 0; i < sizeof t / sizeof *t; i++) if (strstr(label, t[i].tok)) return t[i].arch;
	return "";
}

static void fill_vulkan(ir_dev *d, const char *txt)
{
	const char *v;
	uint64_t total = 0;

	if ((v = find_line(txt, "name: "))) { size_t n = strcspn(v, "\n"); snprintf(d->label, sizeof d->label, "%.*s", (int)(n < 127 ? n : 127), v); }
	if ((v = find_line(txt, "type: "))) d->unified = !strncmp(v, "integrated-gpu", 14) || !strncmp(v, "cpu", 3);
	if ((v = find_line(txt, "vendor_id: "))) {
		unsigned long vid = strtoul(v, NULL, 16);

		if (vid == 0x10de) {   /* "NVIDIA GeForce RTX 3090" -> rtx3090 */
			const char *g = strstr(d->label, "GeForce "), *q = strstr(d->label, "RTX ");
			char a[32] = "";
			size_t n = 0;

			if (!q) q = strstr(d->label, "GTX ");
			if (!q && g) q = g + 8;
			for (; q && *q && n < 30; q++) if (!isspace((unsigned char)*q)) a[n++] = (char)tolower((unsigned char)*q);
			a[n] = 0;
			snprintf(d->arch, sizeof d->arch, "%s", a);
		} else if (vid == 0x1002) snprintf(d->arch, sizeof d->arch, "%s", amd_arch(d->label));
	}
	/* heaps with the DEVICE_LOCAL flag (bit 0) */
	for (const char *p = strstr(txt, "memory_heaps:"); p && (p = strchr(p, '\n')); ) {
		unsigned long long sz;
		unsigned fl;

		p++;
		while (*p == ' ') p++;
		if (*p != '[') break;
		if (sscanf(p, "[%*d] size=%llu flags=0x%x", &sz, &fl) == 2 && (fl & 1)) total += sz;
	}
	d->mem_total = total;
}

static void fill_cuda(ir_dev *d, const char *txt)
{
	const char *v;

	if ((v = find_line(txt, "gpu-compute-capability: "))) {
		int major = 0, minor = 0;

		sscanf(v, "%d.%d", &major, &minor);
		snprintf(d->arch, sizeof d->arch, "sm_%d%d", major, minor);
	}
	if ((v = find_line(txt, "memory-is-integrated-memory: "))) d->unified = atoi(v) != 0;
	{   /* the size of the memory: the driver API, loaded here as IREE does */
		void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);

		if (lib) {
			int (*init)(unsigned) = dlsym(lib, "cuInit");
			int (*get)(int *, int) = dlsym(lib, "cuDeviceGet");
			int (*tot)(size_t *, int) = dlsym(lib, "cuDeviceTotalMem_v2");
			int (*nm)(char *, int, int) = dlsym(lib, "cuDeviceGetName");
			int dv;
			size_t bytes = 0;
			char name[128] = "";

			if (init && get && tot && init(0) == 0 && get(&dv, d->index) == 0) {
				if (tot(&bytes, dv) == 0) d->mem_total = bytes;
				if (nm && nm(name, sizeof name, dv) == 0) snprintf(d->label, sizeof d->label, "%s", name);
			}
			/* the library stays loaded: IREE has it open as well */
		}
	}
}

static bool cpu_done, gpus_done;

/* the host CPU: always device 0 (if the runtime has the local-task driver); enumerating it starts no GPU driver */
static void discover_cpu(void)
{
	char err[400];
	ir_dev *d;
	iree_status_t st;

	if (cpu_done) return;
	cpu_done = true;
	(void)err;
	if (!inst) return;   /* ir_init() was called by the caller */
	d = &devs[0];
	memset(d, 0, sizeof *d);
	d->kind = IR_CPU;
	snprintf(d->name, sizeof d->name, "cpu");
	snprintf(d->label, sizeof d->label, "host CPU (llvm-cpu)");
	snprintf(d->arch, sizeof d->arch, "host");
	snprintf(d->phys, sizeof d->phys, "cpu");
	{   /* the memory of the host */
		long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);

		if (pages > 0 && psz > 0) d->mem_total = (uint64_t)pages * (uint64_t)psz;
	}
	d->unified = true;
	pthread_mutex_init(&d->lock, NULL);
	st = iree_hal_driver_registry_try_create(iree_runtime_instance_driver_registry(inst), iree_make_cstring_view(getenv("SKEIN_IREE_CPU_DRIVER") ? getenv("SKEIN_IREE_CPU_DRIVER") : "local-task"), iree_allocator_system(), &d->driver);
	if (!iree_status_is_ok(st)) { iree_status_ignore(st); d->driver = NULL; return; }
	d->id = IREE_HAL_DEVICE_ID_DEFAULT;
	ndevs = 1;
}

ir_dev *ir_cpu_dev(void)
{
	char err[400];

	if (!ir_init(err, sizeof err)) return NULL;
	pthread_mutex_lock(&g_lock);
	discover_cpu();
	pthread_mutex_unlock(&g_lock);
	return ndevs ? &devs[0] : NULL;
}

uint32_t ir_discover(void)
{
	static const char *const names[] = { NULL, "cuda", "vulkan", "hip", "metal" };
	char err[400];

	if (!ir_init(err, sizeof err)) return 0;
	pthread_mutex_lock(&g_lock);
	discover_cpu();
	if (gpus_done) { pthread_mutex_unlock(&g_lock); return ndevs; }
	gpus_done = true;
	if (!ndevs) ndevs = 1;   /* keep index 0 for the CPU even if its driver is missing */
	if (getenv("SKEIN_IREE_NO_GPU")) { pthread_mutex_unlock(&g_lock); return ndevs; }   /* tests under valgrind: no GPU driver is loaded */
	for (int k = IR_CUDA; k < IR_NKINDS; k++) {
		iree_hal_driver_t *drv = NULL;
		iree_host_size_t n = 0;
		iree_hal_device_info_t *infos = NULL;
		iree_status_t st;

		if (k == IR_CUDA && (getenv("SKEIN_IREE_CUDA_MODE") || getenv("SKEIN_IREE_CUDA_SYNC_ALLOC"))) {   /* experiments: "graph" or "stream" command buffers; allocations not stream-ordered */
			iree_hal_cuda_device_params_t cp;
			iree_hal_cuda_driver_options_t co;

			iree_hal_cuda_device_params_initialize(&cp);
			iree_hal_cuda_driver_options_initialize(&co);
			if (getenv("SKEIN_IREE_CUDA_MODE")) cp.command_buffer_mode = !strcmp(getenv("SKEIN_IREE_CUDA_MODE"), "graph") ? IREE_HAL_CUDA_COMMAND_BUFFER_MODE_GRAPH : IREE_HAL_CUDA_COMMAND_BUFFER_MODE_STREAM;
			if (getenv("SKEIN_IREE_CUDA_SYNC_ALLOC")) cp.async_allocations = false;
			st = iree_hal_cuda_driver_create(iree_make_cstring_view("cuda"), &co, &cp, iree_allocator_system(), &drv);
		} else st = iree_hal_driver_registry_try_create(iree_runtime_instance_driver_registry(inst), iree_make_cstring_view(names[k]), iree_allocator_system(), &drv);

		if (!iree_status_is_ok(st)) { iree_status_ignore(st); continue; }
		st = iree_hal_driver_query_available_devices(drv, iree_allocator_system(), &n, &infos);
		if (!iree_status_is_ok(st)) { iree_status_ignore(st); iree_hal_driver_release(drv); continue; }
		for (iree_host_size_t i = 0; i < n && ndevs < 32; i++) {
			ir_dev *d = &devs[ndevs++];
			char *txt = NULL;

			memset(d, 0, sizeof *d);
			d->kind = k; d->index = (int)i; d->global = (int)(d - devs);
			snprintf(d->name, sizeof d->name, "iree-%s:%d", names[k], (int)i);
			snprintf(d->label, sizeof d->label, "%.*s", (int)infos[i].name.size, infos[i].name.data);
			{   /* "GPU-e9f18e89-3877-4774-afbb-5d05da82436e" and "GPU-e9f18e8938774774afbb5d05da82436e": the same card */
				const char *pa = infos[i].path.data;
				size_t pl = infos[i].path.size, o = 0;

				if (pl > 4 && !strncmp(pa, "GPU-", 4)) { pa += 4; pl -= 4; }
				for (size_t q = 0; q < pl && o < sizeof d->phys - 1; q++) if (pa[q] != '-') d->phys[o++] = (char)tolower((unsigned char)pa[q]);
				d->phys[o] = 0;
				if (!d->phys[0]) memcpy(d->phys, d->name, sizeof d->phys);   /* both 48 bytes */
			}
			d->driver = drv;
			d->id = infos[i].device_id;
			pthread_mutex_init(&d->lock, NULL);
			if (dump_text(d, &txt)) {
				if (k == IR_VULKAN) fill_vulkan(d, txt);
				else if (k == IR_CUDA) fill_cuda(d, txt);
				efree(txt);
			}
			if (i > 0) iree_hal_driver_retain(drv);
		}
		if (infos) iree_allocator_free(iree_allocator_system(), infos);
		if (!n) iree_hal_driver_release(drv);
	}
	pthread_mutex_unlock(&g_lock);
	ir_publish_devices();
	return ndevs;
}

bool ir_discovered(void) { return gpus_done; }

ir_dev *ir_dev_at(uint32_t i) { if (i == 0) return ir_cpu_dev(); ir_discover(); return i < ndevs ? &devs[i] : NULL; }

ir_dev *ir_dev_find(const char *spec)
{
	int kind = -1, idx = 0;
	const char *p = spec;
	size_t n;

	if (!strncmp(p, "iree-", 5)) p += 5;
	n = strcspn(p, ":");
	if ((n == 3 && !strncmp(p, "cpu", 3)) || (n == 8 && !strncmp(p, "llvm-cpu", 8))) kind = IR_CPU;
	else if (n == 4 && !strncmp(p, "cuda", 4)) kind = IR_CUDA;
	else if (n == 6 && !strncmp(p, "vulkan", 6)) kind = IR_VULKAN;
	else if (n == 3 && !strncmp(p, "hip", 3)) kind = IR_HIP;
	else if (n == 5 && !strncmp(p, "metal", 5)) kind = IR_METAL;
	if (kind < 0) return NULL;
	if (kind == IR_CPU) return ir_cpu_dev();
	ir_discover();
	if (p[n] == ':') idx = atoi(p + n + 1);
	for (uint32_t i = 0; i < ndevs; i++) if (devs[i].kind == kind && devs[i].index == idx) return &devs[i];
	return NULL;
}

bool ir_open(ir_dev *d, char *err, size_t errlen)
{
	iree_status_t st;

	if (d->failed) { snprintf(err, errlen, "The device %s failed with an earlier error that IREE cannot recover from (for CUDA an asynchronous error such as a zero-length buffer in a kernel launch); the process has to be restarted to use it again", d->name); return false; }
	pthread_mutex_lock(&d->lock);
	if (d->dev) { pthread_mutex_unlock(&d->lock); return true; }
	if (!ir_init(err, errlen)) { pthread_mutex_unlock(&d->lock); return false; }
	{
		iree_async_proactor_pool_t *pool = NULL;
		iree_hal_device_create_params_t cp = iree_hal_device_create_params_default();

		st = iree_async_proactor_pool_create(iree_numa_node_count(), NULL, iree_async_proactor_pool_options_default(), iree_allocator_system(), &pool);
		if (iree_status_is_ok(st)) {
			cp.proactor_pool = pool;
			st = iree_hal_driver_create_device_by_id(d->driver, d->id, 0, NULL, &cp, iree_allocator_system(), &d->dev);
		}
		if (pool) iree_async_proactor_pool_release(pool);
	}
	if (!iree_status_is_ok(st)) {
		char b[360];

		snprintf(err, errlen, "cannot open the device %s: %s", d->name, ir_status_text(st, b, sizeof b));
		d->dev = NULL;
		pthread_mutex_unlock(&d->lock);
		return false;
	}
	if (d->kind == IR_CUDA || d->kind == IR_HIP) {
		/* host memory that the modules allocate (the read-backs of tensor.extract, staging) comes from the driver's pinned allocations, which cost
		 * milliseconds each (CUDA: cuMemHostAlloc): kept and reused instead. SKEIN_IREE_ALLOCATOR overrides the spec ("" for none) */
		const char *spec = getenv("SKEIN_IREE_ALLOCATOR") ? getenv("SKEIN_IREE_ALLOCATOR") : "caching:host_local=*;256mib;64";

		if (*spec) {
			iree_string_view_t sv = iree_make_cstring_view(spec);
			iree_status_t cst = iree_hal_configure_allocator_from_specs(1, &sv, d->dev);

			if (!iree_status_is_ok(cst)) { char b[360]; ir_warn(SK_HINT_WARNING, "iree: the allocator spec '%s' was not applied: %s", spec, ir_status_text(cst, b, sizeof b)); }
		}
	}
	d->alloc = iree_hal_device_allocator(d->dev);
	pthread_mutex_init(&d->stg_lock, NULL);
	{   /* the Vulkan driver assigns the queues of the device when a session (a VM context) is made: transfers before that fail */
		iree_runtime_session_options_t so;

		iree_runtime_session_options_initialize(&so);
		st = iree_runtime_session_create_with_device(inst, &so, d->dev, iree_runtime_instance_host_allocator(inst), &d->sess);
		if (!iree_status_is_ok(st)) { char b[360]; snprintf(err, errlen, "creating a session: %s", ir_status_text(st, b, sizeof b)); d->sess = NULL; pthread_mutex_unlock(&d->lock); return false; }
		pthread_mutex_init(&d->call_lock, NULL);
	}
	pthread_mutex_unlock(&d->lock);
	return true;
}

/* ---- element types ---- */

static const struct { int dt; iree_hal_element_type_t et; } etypes[] = {
	{ SK_BOOL, IREE_HAL_ELEMENT_TYPE_BOOL_8 },
	{ SK_INT8, IREE_HAL_ELEMENT_TYPE_SINT_8 }, { SK_INT16, IREE_HAL_ELEMENT_TYPE_SINT_16 }, { SK_INT32, IREE_HAL_ELEMENT_TYPE_SINT_32 }, { SK_INT64, IREE_HAL_ELEMENT_TYPE_SINT_64 },
	{ SK_UINT8, IREE_HAL_ELEMENT_TYPE_UINT_8 }, { SK_UINT16, IREE_HAL_ELEMENT_TYPE_UINT_16 }, { SK_UINT32, IREE_HAL_ELEMENT_TYPE_UINT_32 }, { SK_UINT64, IREE_HAL_ELEMENT_TYPE_UINT_64 },
	{ SK_UINT4, IREE_HAL_ELEMENT_TYPE_UINT_4 }, { SK_INT4, IREE_HAL_ELEMENT_TYPE_SINT_4 },
	{ SK_FLOAT16, IREE_HAL_ELEMENT_TYPE_FLOAT_16 }, { SK_FLOAT32, IREE_HAL_ELEMENT_TYPE_FLOAT_32 }, { SK_FLOAT64, IREE_HAL_ELEMENT_TYPE_FLOAT_64 }, { SK_BFLOAT16, IREE_HAL_ELEMENT_TYPE_BFLOAT_16 },
};

int ir_dtype_from_element(iree_hal_element_type_t t)
{
	for (size_t i = 0; i < sizeof etypes / sizeof *etypes; i++) if (etypes[i].et == t) return etypes[i].dt;
	if (t == IREE_HAL_ELEMENT_TYPE_INT_8) return SK_INT8;
	if (t == IREE_HAL_ELEMENT_TYPE_INT_16) return SK_INT16;
	if (t == IREE_HAL_ELEMENT_TYPE_INT_32) return SK_INT32;
	if (t == IREE_HAL_ELEMENT_TYPE_INT_64) return SK_INT64;
	return -1;
}

iree_hal_element_type_t ir_element_of(int dt)
{
	for (size_t i = 0; i < sizeof etypes / sizeof *etypes; i++) if (etypes[i].dt == dt) return etypes[i].et;
	return IREE_HAL_ELEMENT_TYPE_NONE;
}

/* ---- buffers ---- */

static iree_hal_buffer_params_t dev_params(const ir_dev *d);

/* a copy of the view's contents in new memory of d (an argument that the module may write in place, given a buffer of its own) */
iree_hal_buffer_view_t *ir_view_clone(ir_dev *d, iree_hal_buffer_view_t *v, char *err, size_t errlen)
{
	iree_hal_dim_t dims[SK_MAX_NDIM];
	iree_host_size_t nd = iree_hal_buffer_view_shape_rank(v);
	iree_hal_buffer_t *buf = NULL;
	iree_hal_buffer_view_t *nvw = NULL;
	iree_device_size_t len = iree_hal_buffer_view_byte_length(v);

	for (iree_host_size_t i = 0; i < nd && i < SK_MAX_NDIM; i++) dims[i] = iree_hal_buffer_view_shape_dim(v, i);
	CHECK(iree_hal_allocator_allocate_buffer(d->alloc, dev_params(d), len ? len : 1, &buf), "allocating a copy of an argument");
	if (len) CHECK(iree_hal_device_transfer_d2d(d->dev, iree_hal_buffer_view_buffer(v), 0, buf, 0, len, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()), "copying an argument");
	CHECK(iree_hal_buffer_view_create(buf, nd, dims, iree_hal_buffer_view_element_type(v), iree_hal_buffer_view_encoding_type(v), iree_allocator_system(), &nvw), "creating a buffer view");
	iree_hal_buffer_release(buf);
	return nvw;
fail:
	if (buf) iree_hal_buffer_release(buf);
	return NULL;
}

/* device memory; host mapping only where the memory is the host's (a mappable allocation on a discrete GPU comes from its small host visible window: 256 MB on the RTX 3090) */
static iree_hal_buffer_params_t dev_params(const ir_dev *d)
{
	iree_hal_buffer_params_t p;

	memset(&p, 0, sizeof p);
	p.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
	p.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
	if (d->kind == IR_CPU || d->unified) p.usage |= IREE_HAL_BUFFER_USAGE_MAPPING;
	return p;
}

iree_hal_buffer_view_t *ir_view_alloc(ir_dev *d, int dtype, int nd, const int64_t *shape, char *err, size_t errlen)
{
	iree_hal_dim_t dims[SK_MAX_NDIM];
	iree_hal_buffer_t *buf = NULL;
	iree_hal_buffer_view_t *view = NULL;
	iree_hal_element_type_t et = ir_element_of(dtype);
	size_t bytes = ir_dt_size(dtype);

	if (!ir_open(d, err, errlen)) return NULL;
	for (int i = 0; i < nd; i++) { dims[i] = (iree_hal_dim_t)shape[i]; bytes *= (size_t)shape[i]; }
	CHECK(iree_hal_allocator_allocate_buffer(d->alloc, dev_params(d), bytes ? bytes : 1, &buf), "allocating device memory");
	CHECK(iree_hal_buffer_view_create(buf, (iree_host_size_t)nd, dims, et, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(), &view), "creating a buffer view");
	iree_hal_buffer_release(buf);
	return view;
fail:
	if (buf) iree_hal_buffer_release(buf);
	return NULL;
}

typedef struct { void (*cb)(void *); void *ctx; } rel_ctx;
static void rel_fn(void *user, iree_hal_buffer_t *b) { rel_ctx *r = user; (void)b; if (r->cb) r->cb(r->ctx); free(r); }

iree_hal_buffer_view_t *ir_view_host(ir_dev *d, void *data, size_t len, int dtype, int nd, const int64_t *shape, void (*release_cb)(void *), void *release_ctx, char *err, size_t errlen)
{
	iree_hal_dim_t dims[SK_MAX_NDIM];
	iree_hal_buffer_t *buf = NULL;
	iree_hal_buffer_view_t *view = NULL;
	iree_hal_element_type_t et = ir_element_of(dtype);

	if (!ir_open(d, err, errlen)) return NULL;
	for (int i = 0; i < nd; i++) dims[i] = (iree_hal_dim_t)shape[i];
	if (d->kind == IR_CPU && ((uintptr_t)data & 63) == 0 && len) {
		iree_hal_external_buffer_t ext;
		iree_hal_buffer_params_t p;
		rel_ctx *r = malloc(sizeof *r);
		iree_hal_buffer_release_callback_t cb;

		memset(&ext, 0, sizeof ext);
		memset(&p, 0, sizeof p);
		ext.type = IREE_HAL_EXTERNAL_BUFFER_TYPE_HOST_ALLOCATION;
		ext.size = len;
		ext.handle.host_allocation.ptr = data;
		p.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
		p.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
		r->cb = release_cb; r->ctx = release_ctx;
		cb.fn = rel_fn; cb.user_data = r;
		iree_status_t ist = iree_hal_allocator_import_buffer(d->alloc, p, &ext, cb, &buf);
		if (iree_status_is_ok(ist)) {
			CHECK(iree_hal_buffer_view_create(buf, (iree_host_size_t)nd, dims, et, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(), &view), "creating a buffer view");
			iree_hal_buffer_release(buf);
			return view;
		}
		iree_status_ignore(ist);
		free(r);
		buf = NULL;
	}
	/* a copy */
	{
		iree_hal_buffer_params_t p = dev_params(d);

		if (!ir_ok(iree_hal_allocator_allocate_buffer(d->alloc, p, len ? len : 1, &buf))) { snprintf(err, errlen, "allocating %zu bytes of device memory on %s failed (the device is out of memory, or the allocation is above its limit)", len, d->name); goto fail; }
		if (len) CHECK(iree_hal_device_transfer_h2d(d->dev, data, buf, 0, len, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()), "uploading");
		CHECK(iree_hal_buffer_view_create(buf, (iree_host_size_t)nd, dims, et, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(), &view), "creating a buffer view");
		iree_hal_buffer_release(buf);
		if (release_cb) release_cb(release_ctx);
		return view;
	}
fail:
	if (buf) iree_hal_buffer_release(buf);
	return NULL;
}

/* Transfers between host memory and the memory of a discrete GPU go through a pinned staging buffer that lives as long as the device: IREE's own path registers the caller's pages with the driver
 * for every copy (0.1 GB/s here); a copy into pinned memory and a DMA from it runs at the speed of the link. */
#define STG_SIZE ((size_t)16 << 20)
#define STG_MIN ((size_t)1)

/* two: reads from the memory the driver allocates write-combined (the default for a buffer that is written) are very slow, so what is read back is staged in cached memory */
static bool staging(ir_dev *d, bool write)
{
	iree_hal_buffer_params_t p;
	iree_hal_buffer_t **slot = write ? &d->stg : &d->stg_rd;

	if (*slot) return true;
	memset(&p, 0, sizeof p);
	p.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE | (write ? 0 : IREE_HAL_MEMORY_TYPE_HOST_CACHED);
	p.usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING;
	p.access = IREE_HAL_MEMORY_ACCESS_ALL;
	if (!ir_ok(iree_hal_allocator_allocate_buffer(d->alloc, p, STG_SIZE, slot))) { *slot = NULL; return false; }
	return true;
}

static bool staged(ir_dev *d, bool write, iree_hal_buffer_t *b, size_t off, void *host, size_t len)
{
	bool ok = true;

	if ((d->kind != IR_CUDA && d->kind != IR_HIP) || d->unified || len < STG_MIN || d->stg_off) return false;   /* Vulkan: its own path is faster here */
	pthread_mutex_lock(&d->stg_lock);
	if (!staging(d, write)) { d->stg_off = true; pthread_mutex_unlock(&d->stg_lock); return false; }
	for (size_t o = 0; ok && o < len; o += STG_SIZE) {
		size_t n = len - o < STG_SIZE ? len - o : STG_SIZE;
		iree_status_t st;
		iree_hal_buffer_t *sb = write ? d->stg : d->stg_rd;

		if (write) {
			st = iree_hal_buffer_map_write(sb, 0, (const uint8_t *)host + o, n);
			if (iree_status_is_ok(st)) st = iree_hal_device_transfer_d2d(d->dev, sb, 0, b, off + o, n, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout());
		} else {
			st = iree_hal_device_transfer_d2d(d->dev, b, off + o, sb, 0, n, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout());
			if (iree_status_is_ok(st)) st = iree_hal_buffer_map_read(sb, 0, (uint8_t *)host + o, n);
		}
		if (!iree_status_is_ok(st)) { iree_status_ignore(st); ok = false; if (o == 0) d->stg_off = true; }
	}
	pthread_mutex_unlock(&d->stg_lock);
	return ok;
}

bool ir_read(ir_dev *d, iree_hal_buffer_t *b, size_t off, void *dst, size_t len, char *err, size_t errlen)
{
	if (!len) return true;
	if (staged(d, false, b, off, dst, len)) return true;
	CHECK(iree_hal_device_transfer_d2h(d->dev, b, off, dst, len, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()), "downloading");
	return true;
fail:
	return false;
}

bool ir_write(ir_dev *d, iree_hal_buffer_t *b, size_t off, const void *src, size_t len, char *err, size_t errlen)
{
	if (!len) return true;
	if (staged(d, true, b, off, (void *)src, len)) return true;
	CHECK(iree_hal_device_transfer_h2d(d->dev, src, b, off, len, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()), "uploading");
	return true;
fail:
	return false;
}

/* ---- sessions ----
 * One IREE session (VM context) per device; every compiled module is appended to it under a name of its own (the Vulkan driver does not allow a second
 * context on a device, and one context shares the device's resources). Modules cannot be removed from a context: they live until the process ends. */

struct ir_session {
	ir_dev *dev;
	char fn[96];
};

ir_session *ir_session_new(ir_dev *d, const uint8_t *vmfb, size_t len, const char *modname, bool *reused, char *err, size_t errlen)
{
	ir_session *s;

	*reused = false;

	if (!ir_open(d, err, errlen)) return NULL;
	pthread_mutex_lock(&d->lock);
	for (uint32_t i = 0; i < d->nmods; i++) if (!strcmp(d->mods[i], modname)) { *reused = true; break; }
	if (!*reused) {
		/* the bytes must stay valid as long as the process runs: IREE keeps pointers into them (executables, constants) */
		iree_status_t st = iree_runtime_session_append_bytecode_module_from_memory(d->sess, iree_make_const_byte_span(vmfb, len), iree_allocator_null());

		if (!iree_status_is_ok(st)) { char b[360]; snprintf(err, errlen, "loading the module (was it compiled for this device and this IREE version?): %s", ir_status_text(st, b, sizeof b)); pthread_mutex_unlock(&d->lock); return NULL; }
		d->mods = realloc(d->mods, (d->nmods + 1) * sizeof(char *));
		d->mods[d->nmods++] = strdup(modname);
	}
	pthread_mutex_unlock(&d->lock);
	s = calloc(1, sizeof *s);
	s->dev = d;
	snprintf(s->fn, sizeof s->fn, "%s.main", modname);
	return s;
}

void ir_session_free(ir_session *s) { free(s); }

void ir_dev_keep(ir_dev *d, void *bytes)
{
	pthread_mutex_lock(&d->lock);
	d->keep = realloc(d->keep, (d->nkeep + 1) * sizeof(void *));
	d->keep[d->nkeep++] = bytes;
	pthread_mutex_unlock(&d->lock);
}

bool ir_call(ir_session *s, iree_hal_buffer_view_t **in, uint32_t nin, iree_hal_buffer_t **sto, uint32_t nsto, iree_hal_buffer_view_t **out, uint32_t nout, char *err, size_t errlen)
{
	iree_runtime_call_t call;
	uint32_t got = 0;
	bool inited = false;
	ir_dev *d = s->dev;

	pthread_mutex_lock(&d->call_lock);
	CHECK(iree_runtime_call_initialize_by_name(d->sess, iree_make_cstring_view(s->fn), &call), "looking up @main");
	inited = true;
	for (uint32_t i = 0; i < nin; i++) CHECK(iree_runtime_call_inputs_push_back_buffer_view(&call, in[i]), "passing an argument");
	for (uint32_t i = 0; i < nsto; i++) {
		iree_vm_ref_t r = iree_hal_buffer_retain_ref(sto[i]);

		CHECK(iree_vm_list_push_ref_move(iree_runtime_call_inputs(&call), &r), "passing the storage of a result");
	}
	CHECK(iree_runtime_call_invoke(&call, 0), "running the module");
	for (; got < nout; got++) CHECK(iree_runtime_call_outputs_pop_front_buffer_view(&call, &out[got]), "taking a result");
	iree_runtime_call_deinitialize(&call);
	pthread_mutex_unlock(&d->call_lock);
	return true;
fail:
	for (uint32_t i = 0; i < got; i++) iree_hal_buffer_view_release(out[i]);
	if (inited) iree_runtime_call_deinitialize(&call);
	pthread_mutex_unlock(&d->call_lock);
	return false;
}

void ir_shutdown(void)
{
	for (uint32_t i = 0; i < ndevs; i++) {
		if (devs[i].sess) iree_runtime_session_release(devs[i].sess);
		devs[i].sess = NULL;
		if (devs[i].stg) iree_hal_buffer_release(devs[i].stg);
		if (devs[i].stg_rd) iree_hal_buffer_release(devs[i].stg_rd);
		devs[i].stg = NULL; devs[i].stg_rd = NULL; devs[i].stg_off = false;
		if (devs[i].dev) iree_hal_device_release(devs[i].dev);
		devs[i].dev = NULL;
		if (devs[i].driver) iree_hal_driver_release(devs[i].driver);   /* one reference per device */
		devs[i].driver = NULL;
		for (uint32_t m = 0; m < devs[i].nmods; m++) free(devs[i].mods[m]);
		for (uint32_t m = 0; m < devs[i].nkeep; m++) free(devs[i].keep[m]);
		free(devs[i].keep);
		devs[i].keep = NULL; devs[i].nkeep = 0;
		free(devs[i].mods);
		devs[i].mods = NULL; devs[i].nmods = 0;
	}
	if (inst) iree_runtime_instance_release(inst);
	inst = NULL;
	ndevs = 0; cpu_done = false; gpus_done = false; init_tried = false;
}

/* ---- Vulkan: float controls ----
 * The modules for Vulkan declare SignedZeroInfNanPreserve (compiler.c); a driver honours it only for the float widths it reports in
 * VkPhysicalDeviceFloatControlsProperties. Queried once per device through libvulkan itself (the few structures are declared here: there is
 * no Vulkan SDK at build time); the device is matched by its UUID, else by its index. Missing support is a warning, not an error. */

typedef struct { uint32_t sType; const void *pNext; const char *app; uint32_t appv; const char *eng; uint32_t engv; uint32_t api; } vk_app_info;
typedef struct { uint32_t sType; const void *pNext; uint32_t flags; const vk_app_info *app; uint32_t nlayers; const char *const *layers; uint32_t next; const char *const *exts; } vk_inst_info;
typedef struct { uint32_t sType; void *pNext; uint8_t device_uuid[16], driver_uuid[16], luid[8]; uint32_t node_mask, luid_valid; } vk_id_props;
typedef struct { uint32_t sType; void *pNext; uint32_t denorm_indep, rounding_indep; uint32_t sz_f16, sz_f32, sz_f64; uint32_t rest[12]; } vk_fc_props;
typedef struct { uint32_t sType; void *pNext; uint8_t props[1024] __attribute__((aligned(8))); } vk_props2;

static void vk_query(void)
{
	static bool done;
	void *lib;
	int (*create)(const vk_inst_info *, const void *, void **);
	void (*destroy)(void *, const void *);
	int (*enumerate)(void *, uint32_t *, void **);
	void (*props2)(void *, vk_props2 *);
	void *(*gipa)(void *, const char *);
	void *vi = NULL, *pds[16];
	uint32_t n = 16;
	vk_app_info app = { 0, NULL, "skein", 1, "skein", 1, (1u << 22) | (2u << 12) };   /* Vulkan 1.2 */
	vk_inst_info ii = { 1, NULL, 0, &app, 0, NULL, 0, NULL };

	if (done) return;
	done = true;
	if (!(lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL))) return;
	gipa = (void *(*)(void *, const char *))dlsym(lib, "vkGetInstanceProcAddr");
	create = (int (*)(const vk_inst_info *, const void *, void **))dlsym(lib, "vkCreateInstance");
	if (!gipa || !create || create(&ii, NULL, &vi) != 0) { dlclose(lib); return; }
	destroy = (void (*)(void *, const void *))gipa(vi, "vkDestroyInstance");
	enumerate = (int (*)(void *, uint32_t *, void **))gipa(vi, "vkEnumeratePhysicalDevices");
	props2 = (void (*)(void *, vk_props2 *))gipa(vi, "vkGetPhysicalDeviceProperties2");
	if (enumerate && props2 && enumerate(vi, &n, pds) >= 0) {
		for (uint32_t i = 0; i < n; i++) {
			vk_fc_props fc; vk_id_props id; vk_props2 p;
			char uuid[40];
			ir_dev *match = NULL;

			memset(&fc, 0, sizeof fc); memset(&id, 0, sizeof id); memset(&p, 0, sizeof p);
			fc.sType = 1000197000; id.sType = 1000071004; id.pNext = &fc; p.sType = 1000059001; p.pNext = &id;
			props2(pds[i], &p);
			for (int k = 0; k < 16; k++) snprintf(uuid + 2 * k, 3, "%02x", id.device_uuid[k]);
			for (uint32_t q = 0; q < ndevs; q++) if (devs[q].kind == IR_VULKAN && !strcmp(devs[q].phys, uuid)) match = &devs[q];
			for (uint32_t q = 0; !match && q < ndevs; q++) if (devs[q].kind == IR_VULKAN && devs[q].index == (int)i) match = &devs[q];
			if (match) match->fz_checked = fc.sz_f16 && fc.sz_f32 && fc.sz_f64 ? 1 : -2 - (int)((fc.sz_f16 ? 0 : 1) | (fc.sz_f32 ? 0 : 2) | (fc.sz_f64 ? 0 : 4));
		}
	}
	if (destroy) destroy(vi, NULL);
	/* the library stays loaded: IREE's Vulkan driver has it open as well */
}

void ir_vulkan_check_fz(ir_dev *d)
{
	if (d->kind != IR_VULKAN) return;
	pthread_mutex_lock(&g_lock);
	if (!d->fz_checked) {
		vk_query();
		if (!d->fz_checked) d->fz_checked = 1;   /* not found: nothing is known, nothing is said */
		if (d->fz_checked < 0) {
			int miss = -2 - d->fz_checked;

			d->fz_checked = -1;
			ir_warn(SK_HINT_WARNING, "The Vulkan driver of %s does not preserve signed zeros, infinities and NaN for%s%s%s floats (shaderSignedZeroInfNanPreserve): results of x * 0 and 0 / x may differ from the reference backend there",
				d->name, miss & 1 ? " Float16" : "", miss & 2 ? " Float32" : "", miss & 4 ? " Float64" : "");
		}
	}
	pthread_mutex_unlock(&g_lock);
}

/* The identity of the devices and drivers IREE sees (skein_iree_fingerprint). */
void ir_fingerprint(smart_str *s)
{
	uint32_t n = ir_discover();

	for (uint32_t i = 0; i < n; i++) {
		const ir_dev *d = ir_dev_at(i);
		char t[400];

		if (!d) continue;
		snprintf(t, sizeof t, "%s|%s|%" PRIu64 ";", d->name, d->label, (uint64_t)d->mem_total >> 20);
		smart_str_appends(s, t);
	}
	smart_str_0(s);
}
