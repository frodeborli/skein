// SPDX-License-Identifier: MIT OR Apache-2.0
/* The "pjrt" backend: a program translated to StableHLO (plugins/common/hlo.c) and compiled and run by a PJRT
 * plugin, loaded with dlopen through the PJRT C API (third_party/pjrt_c_api.h, the header of the plugin's API version). The first target is
 * XLA's CUDA plugin (jax-cuda12-pjrt: xla_cuda_plugin.so); SKEIN_PJRT_PLUGIN names the plugin's file. XLA compiles whole programs: named
 * operations reach it as their decompositions, which it fuses itself, so the backend claims none.
 *
 * Programs are compiled with static shapes (one executable per input shape signature), cached in memory by the module text and the options, and
 * on disk as serialized executables (the host's cache directory, pjrt/<key>). Captured tensors that are read-only are uploaded once per plan.
 * Results are tensors in the device's memory (DLPack kDLExtDev, device id 200 + device); host tensors and our own device tensors are accepted as
 * inputs; transfer() and copy() move them. Backend options (new Project(backend: 'pjrt', options: [...])): device ("pjrt-cuda:0"), precision (legacy: the plan's matmul
 * precision, as the option matmul_precision: "highest", "high", "medium"), cache (false: no disk cache). */
#include "../common/hlo.h"
#include "../common/json.h"
#include "third_party/pjrt_c_api.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define DEV_BASE 200
#define MAXDEV 16

static const sk_host_api *host;
static const PJRT_Api *api;
static PJRT_Client *client;
static PJRT_Device *pdev[MAXDEV];
static size_t ndev;
static char platform[32] = "pjrt";
static char plugin_path[1024];
static char load_err[1400];
static bool tried;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static sk_backend_device bdevs[MAXDEV];
static char dnames[MAXDEV][48], dphys[MAXDEV][48], dkind[MAXDEV][128];   /* dkind: the device's kind ("NVIDIA GeForce RTX 3090"), part of the executable's key */
static char plugin_id[96];   /* the plugin file's size and modification time: an upgraded plugin does not load the old executables */
static bool trace;
static uint64_t uploaded;   /* bytes copied from the host (SKEIN_PJRT_TRACE: per run) */

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static sk_status failf(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static sk_status failf(sk_status st, const char *fmt, ...)
{
	char buf[1500];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (trace) fprintf(stderr, "pjrt: %s\n", buf);
	return host->fail(st, buf);
}

/* the message of a PJRT error (destroyed); NULL: none */
static const char *perr(PJRT_Error *e, char *buf, size_t n)
{
	if (!e) return NULL;
	PJRT_Error_Message_Args m = { .struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = e };
	api->PJRT_Error_Message(&m);
	snprintf(buf, n, "%.*s", (int)m.message_size, m.message);
	PJRT_Error_Destroy_Args d = { .struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE, .error = e };
	api->PJRT_Error_Destroy(&d);
	return buf;
}
#define PJ(call, what) do { char eb_[1024]; const char *em_ = perr((call), eb_, sizeof eb_); if (em_) return failf(SK_E_BACKEND, "pjrt: %s: %s", what, em_); } while (0)

static PJRT_Error *await_ev(PJRT_Event *ev)
{
	PJRT_Event_Await_Args a = { .struct_size = PJRT_Event_Await_Args_STRUCT_SIZE, .event = ev };
	PJRT_Error *e = api->PJRT_Event_Await(&a);
	PJRT_Event_Destroy_Args d = { .struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = ev };
	api->PJRT_Event_Destroy(&d);
	return e;
}

static void buf_free(PJRT_Buffer *b)
{
	if (!b) return;
	PJRT_Buffer_Destroy_Args d = { .struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE, .buffer = b };
	api->PJRT_Buffer_Destroy(&d);
}

/* a CUDA device's identity through the CUDA driver (libcuda, loaded if present): the UUID as 32 hex digits, as the ggml plugin names the card
 * (NVML's UUID, the same 16 bytes), and its memory. PJRT's C API has neither; its local hardware id is the CUDA ordinal. False: not found */
static bool cuda_identity(int ordinal, char *hex, size_t hexlen, uint64_t *bytes)
{
	typedef int (*init_fn)(unsigned);
	typedef int (*get_fn)(int *, int);
	typedef int (*uuid_fn)(unsigned char *, int);
	typedef int (*mem_fn)(size_t *, int);
	static void *cu;
	if (!cu) cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
	if (!cu) return false;
	init_fn init = (init_fn)dlsym(cu, "cuInit");
	get_fn get = (get_fn)dlsym(cu, "cuDeviceGet");
	uuid_fn uuid = (uuid_fn)dlsym(cu, "cuDeviceGetUuid_v2");
	if (!uuid) uuid = (uuid_fn)dlsym(cu, "cuDeviceGetUuid");
	mem_fn mem = (mem_fn)dlsym(cu, "cuDeviceTotalMem_v2");
	int dev;
	unsigned char u[16];
	if (!init || !get || !uuid || init(0) != 0 || get(&dev, ordinal) != 0 || uuid(u, dev) != 0 || hexlen < 33) return false;
	for (int i = 0; i < 16; i++) snprintf(hex + 2 * i, 3, "%02x", u[i]);
	size_t total = 0;
	*bytes = mem && mem(&total, dev) == 0 ? (uint64_t)total : 0;
	return true;
}

/* ---- the plugin and its client, loaded on first use ---- */

static const char *default_plugin(void)
{
	const char *e = getenv("SKEIN_PJRT_PLUGIN");
	return e && *e ? e : NULL;
}

/* loads the plugin and makes the client (once); false: load_err says why */
static bool ensure_client(void)
{
	pthread_mutex_lock(&mu);
	if (tried) { pthread_mutex_unlock(&mu); return client != NULL; }
	tried = true;
	const char *path = default_plugin();
	char eb[1024];
	if (!path) { snprintf(load_err, sizeof load_err, "no PJRT plugin: set SKEIN_PJRT_PLUGIN (php-skein: the INI setting skein.pjrt_plugin) to its file (XLA's CUDA plugin: jax_plugins/xla_cuda12/xla_cuda_plugin.so of the jax-cuda12-pjrt wheel)"); goto out; }
	snprintf(plugin_path, sizeof plugin_path, "%s", path);
	{
		struct stat sb;
		if (!stat(path, &sb)) snprintf(plugin_id, sizeof plugin_id, "%lld:%lld", (long long)sb.st_size, (long long)sb.st_mtime);
	}
	void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!h) { snprintf(load_err, sizeof load_err, "cannot load %s: %s", path, dlerror()); goto out; }
	const PJRT_Api *(*get)(void) = (const PJRT_Api *(*)(void))dlsym(h, "GetPjrtApi");
	if (!get || !(api = get())) { snprintf(load_err, sizeof load_err, "%s has no GetPjrtApi", path); goto out; }
	if (api->pjrt_api_version.major_version != PJRT_API_MAJOR || api->pjrt_api_version.minor_version < PJRT_API_MINOR) {
		snprintf(load_err, sizeof load_err, "%s has PJRT C API %d.%d, this backend is built for %d.%d (third_party/pjrt_c_api.h)", path, api->pjrt_api_version.major_version,
			api->pjrt_api_version.minor_version, PJRT_API_MAJOR, PJRT_API_MINOR);
		api = NULL;
		goto out;
	}
	PJRT_Plugin_Initialize_Args pi = { .struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE };
	if (perr(api->PJRT_Plugin_Initialize(&pi), eb, sizeof eb)) { snprintf(load_err, sizeof load_err, "PJRT_Plugin_Initialize: %s", eb); api = NULL; goto out; }
	/* the GPU's memory as it is needed (XLA takes 75% of it up front otherwise: other processes share the card) */
	PJRT_NamedValue nv[2];
	memset(nv, 0, sizeof nv);
	nv[0].struct_size = PJRT_NamedValue_STRUCT_SIZE; nv[0].name = "preallocate"; nv[0].name_size = 11; nv[0].type = PJRT_NamedValue_kBool; nv[0].bool_value = getenv("SKEIN_PJRT_PREALLOCATE") != NULL; nv[0].value_size = 1;
	size_t nopt = 1;
	const char *cd = getenv("SKEIN_PJRT_CPU_DEVICES");   /* XLA's CPU plugin: that many host devices (xla_force_host_platform_device_count: SPMD on one machine) */
	if (cd && atoi(cd) > 0) {
		nv[1].struct_size = PJRT_NamedValue_STRUCT_SIZE; nv[1].name = "cpu_device_count"; nv[1].name_size = 16; nv[1].type = PJRT_NamedValue_kInt64; nv[1].int64_value = atoi(cd); nv[1].value_size = 1;
		nopt = 2;
	}
	PJRT_Client_Create_Args cc = { .struct_size = PJRT_Client_Create_Args_STRUCT_SIZE, .create_options = nv, .num_options = nopt };
	if (perr(api->PJRT_Client_Create(&cc), eb, sizeof eb)) { snprintf(load_err, sizeof load_err, "PJRT_Client_Create: %s", eb); api = NULL; goto out; }
	client = cc.client;
	PJRT_Client_PlatformName_Args pn = { .struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE, .client = client };
	if (!api->PJRT_Client_PlatformName(&pn)) snprintf(platform, sizeof platform, "%.*s", (int)pn.platform_name_size, pn.platform_name);
	PJRT_Client_AddressableDevices_Args ad = { .struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE, .client = client };
	if (!perr(api->PJRT_Client_AddressableDevices(&ad), eb, sizeof eb))
		for (size_t i = 0; i < ad.num_addressable_devices && ndev < MAXDEV; i++) {
			pdev[ndev] = ad.addressable_devices[i];
			snprintf(dnames[ndev], sizeof dnames[0], "pjrt-%s:%zu", platform, ndev);
			snprintf(dphys[ndev], sizeof dphys[0], "%s:%zu", platform, ndev);   /* (no UUID from the C API; a CUDA card's from the driver below) */
			uint64_t dmem = 0;
			{   /* CUDA: the card's UUID (the physical id every plugin gives it, so the planner sees one card under pjrt and ggml) and memory */
				PJRT_Device_LocalHardwareId_Args lh = { .struct_size = PJRT_Device_LocalHardwareId_Args_STRUCT_SIZE, .device = pdev[ndev] };
				char hex[48];
				uint64_t b = 0;
				if (!strcmp(platform, "cuda") && !perr(api->PJRT_Device_LocalHardwareId(&lh), eb, sizeof eb) && cuda_identity(lh.local_hardware_id, hex, sizeof hex, &b)) {
					snprintf(dphys[ndev], sizeof dphys[0], "%s", hex);
					dmem = b;
				}
			}
			{
				PJRT_Device_GetDescription_Args gd = { .struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE, .device = pdev[ndev] };
				if (!perr(api->PJRT_Device_GetDescription(&gd), eb, sizeof eb)) {
					PJRT_DeviceDescription_Kind_Args dk = { .struct_size = PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE, .device_description = gd.device_description };
					if (!perr(api->PJRT_DeviceDescription_Kind(&dk), eb, sizeof eb)) snprintf(dkind[ndev], sizeof dkind[0], "%.*s", (int)dk.device_kind_size, dk.device_kind);
				}
			}
			uint64_t dfree = 0;   /* (free: the allocator's limit less what is in use, where the plugin reports both) */
			if (api->PJRT_Device_MemoryStats) {
				PJRT_Device_MemoryStats_Args m = { .struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE, .device = pdev[ndev] };
				if (!perr(api->PJRT_Device_MemoryStats(&m), eb, sizeof eb) && m.bytes_limit_is_set && m.bytes_limit > m.bytes_in_use) dfree = (uint64_t)(m.bytes_limit - m.bytes_in_use);
			}
			bool dgpu = !strcmp(platform, "cuda") || !strcmp(platform, "rocm") || !strcmp(platform, "metal");
			bdevs[ndev] = (sk_backend_device){ .struct_size = sizeof(sk_backend_device), .name = dnames[ndev], .physical_id = dphys[ndev], .memory_bytes = dmem,
				.dlpack_device_type = kDLExtDev, .dlpack_device_id = DEV_BASE + (int32_t)ndev, .host_accessible = false,
				.kind = dgpu ? SK_DEVICE_KIND_GPU : !strcmp(platform, "cpu") ? SK_DEVICE_KIND_CPU : SK_DEVICE_KIND_UNKNOWN, .free_memory = dfree };
			ndev++;
		}
out:
	pthread_mutex_unlock(&mu);
	if (trace && !client) fprintf(stderr, "pjrt: %s\n", load_err);
	return client != NULL;
}

static int dev_by_name(const char *s)
{
	if (!s || !*s || !strcmp(s, "auto")) return ndev ? 0 : -1;
	for (size_t i = 0; i < ndev; i++) if (!strcmp(dnames[i], s) || !strcmp(dphys[i], s)) return (int)i;
	return -1;
}

/* ---- dtypes ---- */

static PJRT_Buffer_Type ptype(int dt)
{
	switch (dt) {
	case SK_BOOL: return PJRT_Buffer_Type_PRED;
	case SK_INT8: return PJRT_Buffer_Type_S8; case SK_INT16: return PJRT_Buffer_Type_S16; case SK_INT32: return PJRT_Buffer_Type_S32; case SK_INT64: return PJRT_Buffer_Type_S64;
	case SK_UINT8: return PJRT_Buffer_Type_U8; case SK_UINT16: return PJRT_Buffer_Type_U16; case SK_UINT32: return PJRT_Buffer_Type_U32; case SK_UINT64: return PJRT_Buffer_Type_U64;
	case SK_FLOAT16: return PJRT_Buffer_Type_F16; case SK_FLOAT32: return PJRT_Buffer_Type_F32; case SK_FLOAT64: return PJRT_Buffer_Type_F64; case SK_BFLOAT16: return PJRT_Buffer_Type_BF16;
	case SK_INT4: return PJRT_Buffer_Type_S4; case SK_UINT4: return PJRT_Buffer_Type_U4;
	}
	return PJRT_Buffer_Type_INVALID;
}

static int dtype_of(const DLTensor *t) { sk_dtype d; return sk_dtype_from_dlpack(t->dtype, &d) == SK_OK ? (int)d : -1; }
static int64_t numel(const DLTensor *t) { int64_t n = 1; for (int i = 0; i < t->ndim; i++) n *= t->shape[i]; return n; }

/* ---- device tensors: a PJRT buffer as a DLPack tensor of ours ---- */

typedef struct {
	DLManagedTensorVersioned m;
	int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM];
	PJRT_Buffer *buf;
	int dev;
	uint32_t magic;
} PT;
#define PT_MAGIC 0x504a5254u

static void pt_deleter(DLManagedTensorVersioned *m)
{
	PT *t = (PT *)m->manager_ctx;
	buf_free(t->buf);
	t->magic = 0;
	free(t);
}

static PT *pt_of(const DLManagedTensorVersioned *m)
{
	if (!m || m->dl_tensor.device.device_type != kDLExtDev || m->dl_tensor.device.device_id < DEV_BASE || m->dl_tensor.device.device_id >= DEV_BASE + (int32_t)ndev) return NULL;
	PT *t = (PT *)m->dl_tensor.data;   /* (the data of our tensors is the PT; a binding may hand it back under a DLPack wrapper of its own) */
	return t && t->magic == PT_MAGIC ? t : NULL;
}

static DLManagedTensorVersioned *pt_new(PJRT_Buffer *b, int dev, int dt, int nd, const int64_t *shape)
{
	PT *t = calloc(1, sizeof *t);
	t->buf = b; t->dev = dev; t->magic = PT_MAGIC;
	t->m.version.major = DLPACK_MAJOR_VERSION; t->m.version.minor = DLPACK_MINOR_VERSION;
	t->m.manager_ctx = t;
	t->m.deleter = pt_deleter;
	t->m.dl_tensor.data = t;   /* (not addressable memory: only this backend reads the buffer) */
	t->m.dl_tensor.device = (DLDevice){ kDLExtDev, DEV_BASE + dev };
	t->m.dl_tensor.ndim = nd;
	sk_dtype_to_dlpack((sk_dtype)dt, &t->m.dl_tensor.dtype);
	int64_t acc = 1;
	for (int i = nd - 1; i >= 0; i--) { t->shape[i] = shape[i]; t->strides[i] = acc; acc *= shape[i]; }
	t->m.dl_tensor.shape = t->shape;
	t->m.dl_tensor.strides = t->strides;
	return &t->m;
}

/* host tensors (results moved to the host) */
typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; } HT;
static void ht_deleter(DLManagedTensorVersioned *m) { free(m->dl_tensor.data); free(m->manager_ctx); }
static DLManagedTensorVersioned *ht_new(int dt, int nd, const int64_t *shape, void *data)
{
	HT *t = calloc(1, sizeof *t);
	t->m.version.major = DLPACK_MAJOR_VERSION; t->m.version.minor = DLPACK_MINOR_VERSION;
	t->m.manager_ctx = t; t->m.deleter = ht_deleter;
	t->m.dl_tensor.data = data;
	t->m.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
	t->m.dl_tensor.ndim = nd;
	sk_dtype_to_dlpack((sk_dtype)dt, &t->m.dl_tensor.dtype);
	int64_t acc = 1;
	for (int i = nd - 1; i >= 0; i--) { t->shape[i] = shape[i]; t->strides[i] = acc; acc *= shape[i]; }
	t->m.dl_tensor.shape = t->shape; t->m.dl_tensor.strides = t->strides;
	return &t->m;
}

/* a host tensor (any strides) uploaded to device dev: a new buffer */
static sk_status upload(const DLTensor *t, int dt, int dev, PJRT_Buffer **out)
{
	int64_t bs[SK_MAX_NDIM], d4[SK_MAX_NDIM];
	if ((dt == SK_UINT4 || dt == SK_INT4) && t->ndim > 0) {   /* 4-bit values as their bytes ([..., n/2] UInt8, unpacked in the module: hlo_opts.unpack4) */
		DLTensor b = *t;
		for (int i = 0; i < t->ndim; i++) d4[i] = t->shape[i];
		d4[t->ndim - 1] /= 2;
		b.shape = d4; b.strides = NULL;
		return upload(&b, SK_UINT8, dev, out);
	}
	size_t es = sk_dtype_bytes((sk_dtype)dt, 1);
	int64_t acc = 1;
	for (int i = t->ndim - 1; i >= 0; i--) { bs[i] = (t->strides ? t->strides[i] : acc) * (int64_t)es; acc *= t->shape[i]; }
	PJRT_Client_BufferFromHostBuffer_Args a = { .struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE, .client = client,
		.data = (const uint8_t *)t->data + t->byte_offset, .type = ptype(dt), .dims = t->shape, .num_dims = (size_t)t->ndim,
		.byte_strides = t->ndim ? bs : NULL, .num_byte_strides = (size_t)t->ndim,
		.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes, .device = pdev[dev] };
	if (ptype(dt) == PJRT_Buffer_Type_INVALID) return failf(SK_E_TYPE, "pjrt: no PJRT type for %s", hlo_dt_name(dt));
	uploaded += (uint64_t)numel(t) * es;
	PJ(api->PJRT_Client_BufferFromHostBuffer(&a), "upload");
	PJ(await_ev(a.done_with_host_buffer), "upload");
	*out = a.buffer;
	return SK_OK;
}

/* a device buffer into host memory (dst: contiguous, n bytes) */
static sk_status download(PJRT_Buffer *b, void *dst, size_t n)
{
	PJRT_Buffer_ToHostBuffer_Args a = { .struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE, .src = b, .dst = dst, .dst_size = n };
	PJ(api->PJRT_Buffer_ToHostBuffer(&a), "download");
	PJ(await_ev(a.event), "download");
	return SK_OK;
}

/* contiguous bytes into a (strided) host tensor; back: the tensor's values into the contiguous bytes */
static void scatter_host(DLTensor *t, const uint8_t *src, size_t es, bool back)
{
	int nd = t->ndim;
	int64_t idx[SK_MAX_NDIM] = {0}, n = numel(t);
	uint8_t *base = (uint8_t *)t->data + t->byte_offset;
	int64_t st[SK_MAX_NDIM], acc = 1;
	for (int i = nd - 1; i >= 0; i--) { st[i] = t->strides ? t->strides[i] : acc; acc *= t->shape[i]; }
	for (int64_t k = 0; k < n; k++) {
		int64_t off = 0;
		for (int i = 0; i < nd; i++) off += idx[i] * st[i];
		if (back) memcpy((uint8_t *)src + k * (int64_t)es, base + off * (int64_t)es, es);
		else memcpy(base + off * (int64_t)es, src + k * (int64_t)es, es);
		for (int i = nd - 1; i >= 0; i--) { if (++idx[i] < t->shape[i]) break; idx[i] = 0; }
	}
}

/* ---- plans ---- */

/* read-only captured tensors on a device, by their memory: one upload for every plan that reads them (a model's step and logits graphs) */
/* (keyed by the address: the plans that read an upload hold its tensor (SK_BACKEND_CONST_PARAMS: libskein keeps a plan's captured tensors alive), so
 * no other tensor can be made at that address while the upload is cached) */
typedef struct wbuf { const void *src; size_t bytes; int dev, dt; PJRT_Buffer *buf; uint32_t refs; struct wbuf *next; } wbuf;

static wbuf *wbufs;

static void wbuf_release(wbuf *w)
{
	if (!w) return;
	pthread_mutex_lock(&mu);
	bool last = --w->refs == 0;
	if (last) { wbuf **pp = &wbufs; while (*pp && *pp != w) pp = &(*pp)->next; if (*pp) *pp = w->next; }
	pthread_mutex_unlock(&mu);
	if (last) { buf_free(w->buf); free(w); }
}

typedef struct exe_entry { char key[40]; PJRT_LoadedExecutable *exe; uint32_t refs; bool from_disk; double ms; struct exe_entry *next; } exe_entry;
static exe_entry *exes;   /* the executables of every plan, by key (programs of the same structure share one) */

typedef struct {
	const sk_program *p;
	int dev;
	char prec[64];
	bool disk_cache;
	hlo_module hm;
	exe_entry *ee;
	struct wbuf **pbuf;        /* per argument: a read-only captured tensor uploaded once (NULL: per run), shared by the plans that read it */
	PJRT_Buffer **sbuf;        /* per argument: the scalar of the last run on the device, and its value (most scalars never change: no upload) */
	uint8_t (*sval)[8];
	double compile_ms;
	const char *precv;         /* the legacy option precision: every dot_general's precision config ("HIGHEST", ...); NULL: per product (mprec) */
	int32_t mprec;             /* the program's resolved matmul precision (sk_program.matmul_precision) */
	bool det;                  /* the program's deterministic (sk_program.deterministic): XLA's deterministic ops */
	/* donation: executables where results reuse the buffers of arguments (computeInto with a destination that is also an input), by the pattern */
	struct { int32_t *alias; hlo_module hm; exe_entry *ee; } var[4];
	uint32_t nvar;
	/* a program with run-time checks (hm.nchk) that donates: the checks alone, run before the donating run, so that a failing check writes
	 * nothing (a donated buffer cannot be given back) */
	hlo_module chk;
	exe_entry *chk_ee;
	int nmesh;                 /* SPMD: the option mesh ("4", "2x2"): its axes, and the devices it runs on (0 .. nparts - 1); nmesh 0: one device */
	int64_t mesh[4], nparts;
	int dump_id;               /* SKEIN_PJRT_DUMP_DIR: the number of the module's file (the first partitioned run writes its arguments next to it); -1 none */
} plan;

static void fnv2(const void *p, size_t n, uint64_t *a, uint64_t *b)
{
	const uint8_t *s = p;
	for (size_t i = 0; i < n; i++) { *a = (*a ^ s[i]) * 1099511628211ull; *b = (*b ^ s[i]) * 0x100000001b3ull + 0x9e3779b97f4a7c15ull; }
}

static const char *cache_dir(void)
{
	static char d[1100];
	if (!d[0]) {
		const char *c = host->cache_dir ? host->cache_dir() : NULL;
		snprintf(d, sizeof d, "%s/pjrt", c && *c ? c : "/tmp");
		mkdir(d, 0755);
	}
	return d;
}

/* the serialized CompileOptionsProto (xla/pjrt/proto/compile_options.proto): executable_build_options (3) { num_replicas (4), num_partitions (5) },
 * and env_option_overrides (7): map<string, OptionOverrideProto { bool_field (2) }>, XLA's debug options by name (these replace the flags' values,
 * not the rest of DebugOptions). xla_allow_excess_precision false: a cast to BFloat16 or Float16 rounds inside a fusion too, as the reference's
 * definition says (XLA's default lets fused elementwise chains keep Float32); SKEIN_PJRT_EXCESS_PRECISION=1 gives XLA's default back (measurement). */
static bool excess_precision(void) { const char *e = getenv("SKEIN_PJRT_EXCESS_PRECISION"); return e && *e == '1'; }
static size_t pb_varint(uint8_t *o, uint64_t v) { size_t n = 0; do { o[n++] = (uint8_t)((v & 0x7f) | (v > 0x7f ? 0x80 : 0)); v >>= 7; } while (v); return n; }
/* an entry of env_option_overrides: key => OptionOverrideProto { string_field (1) | bool_field (2) | int_field (3) } */
static size_t option_override(uint8_t *o, const char *key, int kind, const char *sv, int64_t iv)
{
	uint8_t val[600], ent[700];
	size_t v = 0, k = 0, n = 0, kl = strlen(key);
	if (kind == 1) { size_t sl = strlen(sv); val[v++] = 0x0a; v += pb_varint(val + v, sl); memcpy(val + v, sv, sl); v += sl; }
	else if (kind == 2) { val[v++] = 0x10; val[v++] = iv ? 1 : 0; }
	else { val[v++] = 0x18; v += pb_varint(val + v, (uint64_t)iv); }
	ent[k++] = 0x0a; k += pb_varint(ent + k, kl); memcpy(ent + k, key, kl); k += kl;
	ent[k++] = 0x12; k += pb_varint(ent + k, v); memcpy(ent + k, val, v); k += v;
	o[n++] = 0x3a; n += pb_varint(o + n, k); memcpy(o + n, ent, k); n += k;
	return n;
}

/* XLA's per-fusion autotune results kept next to the executables (SKEIN_PJRT_AUTOTUNE_CACHE=0: none): a changed program autotunes only its new fusions */
static const char *autotune_dir(void)
{
	static char d[1200];
	const char *e = getenv("SKEIN_PJRT_AUTOTUNE_CACHE");
	if (e && *e == '0') return NULL;
	if (!d[0]) { snprintf(d, sizeof d, "%s/autotune", cache_dir()); mkdir(d, 0755); }
	return d;
}

static size_t compile_options(uint8_t *o, int64_t replicas, int64_t partitions, bool spmd, bool det)
{
	uint8_t eb[32];
	size_t n = 0, e = 0;
	eb[e++] = 0x20; e += pb_varint(eb + e, (uint64_t)replicas);
	eb[e++] = 0x28; e += pb_varint(eb + e, (uint64_t)partitions);
	if (spmd) { eb[e++] = 0x30; eb[e++] = 1; eb[e++] = 0x98; eb[e++] = 0x01; eb[e++] = 1; }   /* use_spmd_partitioning (6), use_shardy_partitioner (19) */
	o[n++] = 0x1a; n += pb_varint(o + n, e); memcpy(o + n, eb, e); n += e;
	if (!excess_precision()) n += option_override(o + n, "xla_allow_excess_precision", 2, NULL, 0);
	if (strcmp(platform, "cuda") == 0 && autotune_dir()) n += option_override(o + n, "xla_gpu_per_fusion_autotune_cache_dir", 1, autotune_dir(), 0);
	if (det) n += option_override(o + n, "xla_gpu_exclude_nondeterministic_ops", 2, NULL, 1);   /* (the policy's deterministic: XLA's deterministic algorithms, scatters without atomics) */
	return n;
}

static sk_status get_executable(plan *pl, const hlo_module *hm, exe_entry **out)
{
	const char *text = ZSTR_VAL(hm->text.s);
	size_t len = ZSTR_LEN(hm->text.s);
	uint64_t a = 1469598103934665603ull, b = 7;
	fnv2(text, len, &a, &b);
	fnv2(plugin_path, strlen(plugin_path), &a, &b);
	fnv2(plugin_id, strlen(plugin_id), &a, &b);
	fnv2(dkind[pl->dev], strlen(dkind[pl->dev]), &a, &b);
	fnv2(dnames[pl->dev], strlen(dnames[pl->dev]), &a, &b);
	uint8_t copt[2048];
	size_t coptn = compile_options(copt, 1, pl->nmesh ? pl->nparts : 1, pl->nmesh > 0, pl->det);
	fnv2(copt, coptn, &a, &b);
	if (getenv("XLA_FLAGS")) fnv2(getenv("XLA_FLAGS"), strlen(getenv("XLA_FLAGS")), &a, &b);   /* (XLA's flags change the executable) */
	char key[40];
	snprintf(key, sizeof key, "%016llx%016llx", (unsigned long long)a, (unsigned long long)b);
	pthread_mutex_lock(&mu);
	for (exe_entry *e = exes; e; e = e->next) if (!strcmp(e->key, key)) { e->refs++; *out = e; pl->compile_ms = 0; pthread_mutex_unlock(&mu); return SK_OK; }
	pthread_mutex_unlock(&mu);
	double t0 = now_ms();
	PJRT_LoadedExecutable *exe = NULL;
	char path[1300], eb[1024];
	snprintf(path, sizeof path, "%s/%s.xla", cache_dir(), key);
	if (pl->disk_cache) {   /* a serialized executable of an earlier process */
		FILE *f = fopen(path, "rb");
		if (f) {
			fseek(f, 0, SEEK_END);
			long n = ftell(f);
			fseek(f, 0, SEEK_SET);
			char *buf = malloc((size_t)n);
			if (fread(buf, 1, (size_t)n, f) == (size_t)n) {
				PJRT_Executable_DeserializeAndLoad_Args d = { .struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE, .client = client, .serialized_executable = buf, .serialized_executable_size = (size_t)n };
				if (!perr(api->PJRT_Executable_DeserializeAndLoad(&d), eb, sizeof eb)) exe = d.loaded_executable;
				else if (trace) fprintf(stderr, "pjrt: the cached executable %s does not load: %s\n", path, eb);
			}
			free(buf);
			fclose(f);
		}
	}
	bool from_disk = exe != NULL;
	if (!exe) {
		PJRT_Program pr = { .struct_size = PJRT_Program_STRUCT_SIZE, .code = (char *)text, .code_size = len, .format = "mlir", .format_size = 4 };
		PJRT_Client_Compile_Args co = { .struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE, .client = client, .program = &pr, .compile_options = (const char *)copt, .compile_options_size = coptn };
		if (perr(api->PJRT_Client_Compile(&co), eb, sizeof eb)) {
			if (getenv("SKEIN_PJRT_DUMP")) { FILE *f = fopen(getenv("SKEIN_PJRT_DUMP"), "w"); if (f) { fwrite(text, 1, len, f); fclose(f); } }
			return failf(SK_E_BACKEND, "pjrt: XLA does not compile the program: %s", eb);
		}
		exe = co.executable;
		if (pl->disk_cache) {
			PJRT_LoadedExecutable_GetExecutable_Args ge = { .struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE, .loaded_executable = exe };
			if (!perr(api->PJRT_LoadedExecutable_GetExecutable(&ge), eb, sizeof eb)) {
				PJRT_Executable_Serialize_Args se = { .struct_size = PJRT_Executable_Serialize_Args_STRUCT_SIZE, .executable = ge.executable };
				if (!perr(api->PJRT_Executable_Serialize(&se), eb, sizeof eb)) {
					char tmp[1400];
					snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
					FILE *f = fopen(tmp, "wb");
					if (f) { bool ok = fwrite(se.serialized_bytes, 1, se.serialized_bytes_size, f) == se.serialized_bytes_size; fclose(f); if (ok) rename(tmp, path); else unlink(tmp); }
					if (se.serialized_executable_deleter) se.serialized_executable_deleter(se.serialized_executable);
				}
				PJRT_Executable_Destroy_Args xd = { .struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE, .executable = ge.executable };
				api->PJRT_Executable_Destroy(&xd);
			}
		}
	}
	pl->compile_ms = now_ms() - t0;
	if (trace) fprintf(stderr, "pjrt: %s %s in %.0f ms (%zu bytes of StableHLO)\n", from_disk ? "loaded" : "compiled", key, pl->compile_ms, len);
	exe_entry *e = calloc(1, sizeof *e);
	snprintf(e->key, sizeof e->key, "%s", key);
	e->exe = exe; e->refs = 1; e->from_disk = from_disk; e->ms = pl->compile_ms;
	pthread_mutex_lock(&mu);
	e->next = exes; exes = e;
	pthread_mutex_unlock(&mu);
	*out = e;
	return SK_OK;
}

static void ee_release(exe_entry *e)
{
	if (!e) return;
	pthread_mutex_lock(&mu);
	if (--e->refs == 0) {
		exe_entry **pp = &exes;
		while (*pp && *pp != e) pp = &(*pp)->next;
		if (*pp) *pp = e->next;
		PJRT_LoadedExecutable_Destroy_Args d = { .struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE, .executable = e->exe };
		api->PJRT_LoadedExecutable_Destroy(&d);
		free(e);
	}
	pthread_mutex_unlock(&mu);
}

/* the program as StableHLO (alias: per slot, the result + 1 that may reuse that argument's buffer; NULL none; checks_only: the run-time checks
 * as the only result) */
static bool translate(plan *pl, const int32_t *alias, bool checks_only, hlo_module *hm, char *err, size_t errlen)
{
	const sk_program *p = pl->p;
	int32_t *steps = malloc((p->nsteps + 1) * sizeof *steps);
	uint32_t n = 0;
	for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op != SKOP_CONSTANT) steps[n++] = (int32_t)i;
	hlo_opts ho;
	memset(&ho, 0, sizeof ho);
	ho.exact_half = !excess_precision();   /* (the translation's own excess precision off too: every BFloat16/Float16 result rounded) */
	ho.unpack4 = true;   /* (XLA's host layout of 4-bit buffers is a byte per value: the packed bytes are passed instead) */
	ho.dot_precision = pl->precv;
	ho.dot_algorithms = true;
	ho.matmul_precision = pl->mprec;
	ho.cudnn_attention = !strcmp(platform, "cuda");
	ho.alias_output = alias;
	ho.nmesh = pl->nmesh;
	ho.mesh = pl->mesh;
	bool ok = hlo_translate(p, steps, n, p->outputs, checks_only ? 0 : p->noutputs, &ho, hm, err, errlen);
	free(steps);
	return ok;
}

static void pj_free_plan(void *state, void *p_)
{
	plan *pl = p_;
	(void)state;
	if (!pl) return;
	if (pl->pbuf) for (uint32_t i = 0; i < pl->hm.narg; i++) wbuf_release(pl->pbuf[i]);
	if (pl->sbuf) for (uint32_t i = 0; i < pl->hm.narg; i++) buf_free(pl->sbuf[i]);
	free(pl->pbuf); free(pl->sbuf); free(pl->sval);
	ee_release(pl->ee);
	for (uint32_t i = 0; i < pl->nvar; i++) { ee_release(pl->var[i].ee); hlo_module_free(&pl->var[i].hm); free(pl->var[i].alias); }
	ee_release(pl->chk_ee);
	hlo_module_free(&pl->chk);
	hlo_module_free(&pl->hm);
	free(pl);
}

static sk_status pj_compile(void *state, const sk_program *p, const char *const *options, size_t noptions, void **plan_out)
{
	(void)state;
	if (!ensure_client()) return failf(SK_E_UNSUPPORTED, "pjrt: %s", load_err);
	plan *pl = calloc(1, sizeof *pl);
	pl->p = p;
	pl->disk_cache = true;
	pl->dump_id = -1;
	snprintf(pl->prec, sizeof pl->prec, "%s", getenv("SKEIN_PJRT_PRECISION") ? getenv("SKEIN_PJRT_PRECISION") : "");
	char dev[64] = "";
	for (size_t q = 0; q < noptions; q++) {
		char key[64], tb[64];
		skj *v = skj_parse(skj_option(options[q], key, sizeof key));
		const char *t = skj_text(v, tb, sizeof tb);
		if (!strcmp(key, "device") || !strcmp(key, "target")) snprintf(dev, sizeof dev, "%s", t);
		else if (!strcmp(key, "precision")) snprintf(pl->prec, sizeof pl->prec, "%s", t);
		else if (!strcmp(key, "cache")) pl->disk_cache = !(v->kind == SKJ_BOOL && !v->b);
		else if (!strcmp(key, "mesh")) {   /* "4", "2x2": the sizes of the mesh's axes */
			const char *q2 = t;
			pl->nmesh = 0; pl->nparts = 1;
			while (*q2 && pl->nmesh < 4) { char *e2; long m = strtol(q2, &e2, 10); if (e2 == q2 || m < 1) { pl->nmesh = -1; break; } pl->mesh[pl->nmesh++] = m; pl->nparts *= m; if ((*e2 && *e2 != 'x') || (*e2 == 'x' && !e2[1])) { pl->nmesh = -1; break; } q2 = *e2 == 'x' ? e2 + 1 : e2; }
			if (pl->nmesh <= 0) { skj_free(v); free(pl); return failf(SK_E_VALUE, "pjrt: the mesh is its axes' sizes, '4' or '2x2', not '%s'", t); }
		}
		skj_free(v);
	}
	if ((pl->dev = dev_by_name(dev)) < 0) { free(pl); return failf(SK_E_VALUE, "pjrt: no device '%s' (the plugin's: %s)", dev, ndev ? dnames[0] : "none"); }
	/* the legacy option precision ('highest', 'high', 'medium'; 'default' or absent: the graph's matmul_precision): this plan's level of the
	 * products that do not say their own, as the option matmul_precision */
	sk_precision lp = SK_PRECISION_DEFAULT;
	if (*pl->prec && sk_precision_parse(pl->prec, &lp) != SK_OK) { sk_status st = failf(SK_E_VALUE, "pjrt: the precision is 'highest', 'high', 'medium' or 'default', not '%s'", pl->prec); free(pl); return st; }
	pl->precv = NULL;
	pl->mprec = lp ? (int32_t)lp : p->matmul_precision > 0 ? p->matmul_precision : SK_MATMUL_PRECISION_DEFAULT;
	pl->det = p->deterministic > 0;
	for (uint32_t i = 0; pl->nmesh && i < p->nsteps; i++) {   /* every split dimension divides evenly */
		const int64_t *ax = hlo_shard_axes(&p->steps[i]);
		for (int d = 0; ax && d < p->steps[i].ndim; d++) {
			if (ax[d] >= pl->nmesh) { sk_status st = failf(SK_E_VALUE, "pjrt: shard() along mesh axis %lld of a mesh of %d axes", (long long)ax[d], pl->nmesh); free(pl); return st; }
			if (ax[d] >= 0 && (p->steps[i].dims[d] < 0 || p->steps[i].dims[d] % pl->mesh[ax[d]])) { sk_status st = failf(SK_E_VALUE, "pjrt: shard(): dimension %d (%lld) does not split evenly over %lld devices", d, (long long)p->steps[i].dims[d], (long long)pl->mesh[ax[d]]); free(pl); return st; }
		}
	}
	char err[1200];
	if (!translate(pl, NULL, false, &pl->hm, err, sizeof err)) { free(pl); return failf(SK_E_VALUE, "pjrt: cannot translate this graph: %s", err); }
	if (getenv("SKEIN_PJRT_DUMP_DIR")) {   /* every module's text (a partitioned one too: what XLA is given) */
		char path[1200];
		static int nd;
		pl->dump_id = nd;
		snprintf(path, sizeof path, "%s/module-%d-%d.mlir", getenv("SKEIN_PJRT_DUMP_DIR"), (int)getpid(), nd++);
		FILE *f = fopen(path, "w");
		if (f) { fwrite(ZSTR_VAL(pl->hm.text.s), 1, ZSTR_LEN(pl->hm.text.s), f); fclose(f); }
	}
	if (pl->nmesh && (size_t)pl->nparts > ndev) { sk_status st = failf(SK_E_VALUE, "pjrt: a mesh of %lld devices, the plugin has %zu (XLA's CPU plugin: SKEIN_PJRT_CPU_DEVICES)", (long long)pl->nparts, ndev); pj_free_plan(NULL, pl); return st; }
	/* (the executable is compiled at the first run that needs it: a plan whose runs all donate never compiles the plain one) */
	pl->pbuf = calloc(pl->hm.narg + 1, sizeof *pl->pbuf);
	pl->sbuf = calloc(pl->hm.narg + 1, sizeof *pl->sbuf);
	pl->sval = calloc(pl->hm.narg + 1, sizeof *pl->sval);
	*plan_out = pl;
	return SK_OK;
}

/* the buffer of argument k for a run: own = a new buffer the run destroys */
static sk_status arg_buffer(plan *pl, uint32_t k, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, PJRT_Buffer **out, bool *own)
{
	const sk_step *s = &pl->p->steps[pl->hm.arg_slot[k]];
	*own = false;
	if (s->kind == SK_STEP_OP && s->op == SKOP_CONSTANT) {   /* a scalar of the run, in the step's dtype */
		int dt = s->dtype;
		uint8_t b[8] = {0};
		if (dt == SK_FLOAT32 || dt == SK_FLOAT64 || dt == SK_FLOAT16 || dt == SK_BFLOAT16) { double d = scalars[s->index].d; hlo_convert(SK_FLOAT64, &d, 8, dt, b, 8, 1); }
		else { int64_t i = scalars[s->index].i; hlo_convert(SK_INT64, &i, 8, dt, b, 8, 1); }
		if (pl->sbuf[k] && !memcmp(pl->sval[k], b, 8)) { *out = pl->sbuf[k]; return SK_OK; }
		DLTensor t = { .data = b, .device = { kDLCPU, 0 }, .ndim = 0 };
		sk_status st = upload(&t, dt, pl->dev, out);
		if (st != SK_OK) return st;
		buf_free(pl->sbuf[k]);
		pl->sbuf[k] = *out;
		memcpy(pl->sval[k], b, 8);
		return SK_OK;
	}
	const DLManagedTensorVersioned *m = s->kind == SK_STEP_PARAM ? params[s->index] : inputs[s->index];
	PT *pt = pt_of(m);
	if (pt) {
		if (pt->dev == pl->dev) { *out = pt->buf; return SK_OK; }
		PJRT_Buffer_CopyToDevice_Args c = { .struct_size = PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE, .buffer = pt->buf, .dst_device = pdev[pl->dev] };
		PJ(api->PJRT_Buffer_CopyToDevice(&c), "copy between devices");
		*out = c.dst_buffer; *own = true;
		return SK_OK;
	}
	if (m->dl_tensor.device.device_type != kDLCPU) return failf(SK_E_UNSUPPORTED, "pjrt: a tensor on another backend's device");
	bool ro = s->kind == SK_STEP_PARAM && (m->flags & DLPACK_FLAG_BITMASK_READ_ONLY);
	const void *src = (const uint8_t *)m->dl_tensor.data + m->dl_tensor.byte_offset;
	int dt = dtype_of(&m->dl_tensor);
	size_t bytes = sk_dtype_bytes((sk_dtype)dt, numel(&m->dl_tensor));
	if (ro && pl->pbuf[k] && pl->pbuf[k]->src == src && pl->pbuf[k]->bytes == bytes) { *out = pl->pbuf[k]->buf; return SK_OK; }   /* (a read-only captured tensor: uploaded once) */
	if (ro) {
		wbuf *w = NULL;
		pthread_mutex_lock(&mu);
		for (w = wbufs; w; w = w->next) if (w->src == src && w->bytes == bytes && w->dev == pl->dev && w->dt == dt) { w->refs++; break; }
		pthread_mutex_unlock(&mu);
		if (w) { wbuf_release(pl->pbuf[k]); pl->pbuf[k] = w; *out = w->buf; return SK_OK; }
	}
	sk_status st = upload(&m->dl_tensor, dt, pl->dev, out);
	if (st != SK_OK) return st;
	if (ro) {
		wbuf *w = calloc(1, sizeof *w);
		*w = (wbuf){ .src = src, .bytes = bytes, .dev = pl->dev, .dt = dt, .buf = *out, .refs = 1 };
		pthread_mutex_lock(&mu);
		w->next = wbufs; wbufs = w;
		pthread_mutex_unlock(&mu);
		wbuf_release(pl->pbuf[k]);
		pl->pbuf[k] = w;
	}
	else *own = true;
	return SK_OK;
}

/* the module's run-time checks (an index out of range, ...: hlo_module.nchk, its last result b, a Bool vector): the run fails with the message of the
 * first that is false */
static sk_status run_checks(const hlo_module *hm, PJRT_Buffer *b)
{
	uint8_t *ok = malloc(hm->nchk);
	sk_status st = download(b, ok, hm->nchk);
	for (uint32_t k = 0; k < hm->nchk && st == SK_OK; k++) if (!ok[k]) st = failf(SK_E_VALUE, "%s", hm->chk_msg[k]);
	free(ok);
	return st;
}

/* writes a result buffer into an existing tensor (ours: its buffer replaced; host: copied in) */
static sk_status write_into(DLManagedTensorVersioned *dst, PJRT_Buffer *b, int dt)
{
	PT *pt = pt_of(dst);
	if (pt) { buf_free(pt->buf); pt->buf = b; return SK_OK; }
	if (dst->dl_tensor.device.device_type != kDLCPU) { buf_free(b); return failf(SK_E_UNSUPPORTED, "pjrt: a destination on another backend's device"); }
	size_t es = sk_dtype_bytes((sk_dtype)dt, 1), n = (size_t)numel(&dst->dl_tensor) * es;
	uint8_t *tmp = malloc(n ? n : 1);
	sk_status st = download(b, tmp, n);
	buf_free(b);
	if (st == SK_OK) scatter_host(&dst->dl_tensor, tmp, es, false);
	free(tmp);
	return st;
}

/* the view of device d's shard of a tensor (split along the mesh axes ax per dimension, NULL whole): the block at d's coordinates in the mesh */
static DLTensor shard_view(const plan *pl, const DLTensor *t, const int64_t *ax, int d, int64_t *shape, int64_t *strides, size_t es)
{
	DLTensor v = *t;
	int64_t acc = 1, off = 0;
	for (int i = t->ndim - 1; i >= 0; i--) { strides[i] = t->strides ? t->strides[i] : acc; acc *= t->shape[i]; shape[i] = t->shape[i]; }
	for (int i = 0; ax && i < t->ndim; i++) {
		if (ax[i] < 0) continue;
		int64_t after = 1;
		for (int a = (int)ax[i] + 1; a < pl->nmesh; a++) after *= pl->mesh[a];
		int64_t coord = (d / after) % pl->mesh[ax[i]];
		shape[i] = t->shape[i] / pl->mesh[ax[i]];
		off += coord * shape[i] * strides[i];
	}
	v.shape = shape; v.strides = strides;
	v.byte_offset = t->byte_offset + (uint64_t)(off * (int64_t)es);
	return v;
}

/* a run of a partitioned program (the option mesh): every argument's shard uploaded to its device, the results gathered to the host from theirs */
static sk_status pj_run_spmd(plan *pl, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	uint32_t na = pl->hm.narg, no = pl->hm.nout;
	int nd = (int)pl->nparts;
	PJRT_Buffer **args = calloc((size_t)nd * (na + 1), sizeof *args), **outs = calloc((size_t)nd * (no + 1), sizeof *outs);
	sk_status st = pl->ee ? SK_OK : get_executable(pl, &pl->hm, &pl->ee);
	for (uint32_t k = 0; k < na && st == SK_OK; k++) {
		const sk_step *s = &pl->p->steps[pl->hm.arg_slot[k]];
		DLTensor h;
		void *tmp = NULL;
		uint8_t b[8] = {0};
		int dt = s->dtype;
		if (s->kind == SK_STEP_OP && s->op == SKOP_CONSTANT) {   /* a scalar of the run */
			if (dt == SK_FLOAT32 || dt == SK_FLOAT64 || dt == SK_FLOAT16 || dt == SK_BFLOAT16) { double x = scalars[s->index].d; hlo_convert(SK_FLOAT64, &x, 8, dt, b, 8, 1); }
			else { int64_t x = scalars[s->index].i; hlo_convert(SK_INT64, &x, 8, dt, b, 8, 1); }
			h = (DLTensor){ .data = b, .device = { kDLCPU, 0 }, .ndim = 0 };
		} else {
			const DLManagedTensorVersioned *m = s->kind == SK_STEP_PARAM ? params[s->index] : inputs[s->index];
			PT *pt = pt_of(m);
			h = m->dl_tensor;
			dt = dtype_of(&h);
			if (pt) {   /* a tensor on one device: through the host */
				size_t n = sk_dtype_bytes((sk_dtype)dt, numel(&h));
				tmp = malloc(n ? n : 1);
				st = download(pt->buf, tmp, n);
				h.data = tmp; h.byte_offset = 0; h.strides = NULL; h.device = (DLDevice){ kDLCPU, 0 };
			} else if (h.device.device_type != kDLCPU) st = failf(SK_E_UNSUPPORTED, "pjrt: a tensor on another backend's device");
		}
		if (pl->dump_id >= 0 && st == SK_OK) {   /* the arguments of the first run, contiguous: module-<pid>-<n>.arg<k>.bin (tools/spmd_check.py reads them) */
			char path[1200];
			size_t es = sk_dtype_bytes((sk_dtype)dt, 1), n = (size_t)numel(&h) * es;
			uint8_t *flat = malloc(n ? n : 1);
			scatter_host(&h, flat, es, true);
			snprintf(path, sizeof path, "%s/module-%d-%d.arg%u.bin", getenv("SKEIN_PJRT_DUMP_DIR"), (int)getpid(), pl->dump_id, k);
			FILE *f = fopen(path, "wb");
			if (f) { fwrite(flat, 1, n, f); fclose(f); }
			free(flat);
		}
		const int64_t *ax = hlo_arg_axes(pl->p, pl->hm.arg_slot[k]);
		for (int d = 0; d < nd && st == SK_OK; d++) {
			int64_t sh[SK_MAX_NDIM], str[SK_MAX_NDIM];
			DLTensor v = shard_view(pl, &h, ax, d, sh, str, sk_dtype_bytes((sk_dtype)dt, 1));
			st = upload(&v, dt, d, &args[(size_t)d * (na + 1) + k]);
		}
		free(tmp);
	}
	if (st == SK_OK) {
		PJRT_Buffer *const **al = calloc((size_t)nd, sizeof *al);
		PJRT_Buffer ***ol = calloc((size_t)nd, sizeof *ol);
		PJRT_Event **ev = calloc((size_t)nd, sizeof *ev);
		for (int d = 0; d < nd; d++) { al[d] = &args[(size_t)d * (na + 1)]; ol[d] = &outs[(size_t)d * (no + 1)]; }
		PJRT_ExecuteOptions eo = { .struct_size = PJRT_ExecuteOptions_STRUCT_SIZE };
		PJRT_LoadedExecutable_Execute_Args ex = { .struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE, .executable = pl->ee->exe, .options = &eo,
			.argument_lists = al, .num_devices = (size_t)nd, .num_args = na, .output_lists = ol, .device_complete_events = ev };
		char eb[1024];
		const char *em = perr(api->PJRT_LoadedExecutable_Execute(&ex), eb, sizeof eb);
		for (int d = 0; d < nd; d++) { const char *e2 = em ? NULL : perr(await_ev(ev[d]), eb, sizeof eb); if (e2) em = e2; }
		if (em) st = failf(SK_E_BACKEND, "pjrt: the partitioned run failed: %s", em);
		free(al); free(ol); free(ev);
	}
	if (st == SK_OK && pl->hm.nchk) st = run_checks(&pl->hm, outs[no]);   /* (the checks are whole on every device: device 0's) */
	pl->dump_id = -1;
	for (size_t q = 0; q < (size_t)nd * (na + 1); q++) buf_free(args[q]);
	for (uint32_t i = 0; i < no && st == SK_OK; i++) {   /* the result on the host: each device's block in its place (a whole result: device 0's) */
		const sk_step *s = &pl->p->steps[pl->hm.out_slot[i]];
		const int64_t *ax = hlo_shard_axes(s);
		size_t es = sk_dtype_bytes((sk_dtype)s->dtype, 1), n = es;
		for (int a = 0; a < s->ndim; a++) n *= (size_t)s->dims[a];
		void *full = malloc(n ? n : 1);
		DLManagedTensorVersioned *h = ht_new(s->dtype, s->ndim, s->dims, full);
		for (int d = 0; d < (ax ? nd : 1) && st == SK_OK; d++) {
			int64_t sh[SK_MAX_NDIM], str[SK_MAX_NDIM];
			DLTensor v = shard_view(pl, &h->dl_tensor, ax, d, sh, str, es);
			size_t m = es;
			for (int a = 0; a < v.ndim; a++) m *= (size_t)sh[a];
			uint8_t *blk = malloc(m ? m : 1);
			st = download(outs[(size_t)d * (no + 1) + i], blk, m);
			if (st == SK_OK) scatter_host(&v, blk, es, false);
			free(blk);
		}
		if (st == SK_OK && outputs[i]) {   /* computeInto: into the destination */
			PT *pt = pt_of(outputs[i]);
			if (pt) { PJRT_Buffer *nb = NULL; st = upload(&h->dl_tensor, s->dtype, pt->dev, &nb); if (st == SK_OK) { buf_free(pt->buf); pt->buf = nb; } }
			else if (outputs[i]->dl_tensor.device.device_type == kDLCPU) scatter_host(&outputs[i]->dl_tensor, full, es, false);
			else st = failf(SK_E_UNSUPPORTED, "pjrt: a destination on another backend's device");
			h->deleter(h);
		} else if (st == SK_OK) outputs[i] = h;
		else h->deleter(h);
	}
	for (size_t q = 0; q < (size_t)nd * (no + 1); q++) buf_free(outs[q]);
	free(args); free(outs);
	return st;
}

static sk_status pj_run(void *state, void *plan_, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	plan *pl = plan_;
	(void)state;
	if (pl->nmesh) return pj_run_spmd(pl, params, inputs, scalars, outputs);
	uint32_t na = pl->hm.narg, no = pl->hm.nout;
	PJRT_Buffer **args = calloc(na + 1, sizeof *args), **outs = calloc(no + 1, sizeof *outs);
	bool *own = calloc(na + 1, sizeof *own);
	int64_t *keep = malloc((na + 1) * sizeof *keep);
	sk_status st = SK_OK;
	double ta = now_ms(), tb = 0, tc = 0;
	for (uint32_t k = 0; k < na && st == SK_OK; k++) { st = arg_buffer(pl, k, params, inputs, scalars, &args[k], &own[k]); keep[k] = k; }
	/* donation: a destination that is also an input (computeInto's in-place update, results as if computed before anything was written): that
	 * argument's buffer is given to the result (an executable whose result aliases the argument: compiled once per pattern) */
	exe_entry *exe = NULL;
	uint32_t nkeep = na;
	int32_t *alias = NULL;
	for (uint32_t i = 0; i < no && st == SK_OK; i++) {
		PT *d = pt_of(outputs[i]);
		if (!d || getenv("SKEIN_PJRT_NO_DONATION")) continue;
		for (uint32_t k = 0; k < na; k++) {
			const sk_step *a = &pl->p->steps[pl->hm.arg_slot[k]];
			if (a->kind != SK_STEP_INPUT || pt_of(inputs[a->index]) != d || own[k] || d->dev != pl->dev) continue;
			if (!alias) alias = calloc(pl->p->nsteps, sizeof *alias);
			if (!alias[pl->hm.arg_slot[k]]) alias[pl->hm.arg_slot[k]] = (int32_t)i + 1;
			break;
		}
	}
	if (alias && st == SK_OK) {
		uint32_t v = 0;
		while (v < pl->nvar && memcmp(pl->var[v].alias, alias, pl->p->nsteps * sizeof *alias)) v++;
		if (v == pl->nvar && pl->nvar < 4) {
			char err[1200];
			pl->var[v].alias = alias; alias = NULL;
			if (translate(pl, pl->var[v].alias, false, &pl->var[v].hm, err, sizeof err) && get_executable(pl, &pl->var[v].hm, &pl->var[v].ee) == SK_OK) pl->nvar++;
			else { hlo_module_free(&pl->var[v].hm); free(pl->var[v].alias); pl->var[v].alias = NULL; }
		}
		if (v < pl->nvar) {
			exe = pl->var[v].ee;
			nkeep = 0;
			for (uint32_t k = 0; k < na; k++) if (!pl->var[v].alias[pl->hm.arg_slot[k]]) keep[nkeep++] = k;
		}
	}
	free(alias);
	if (!exe && st == SK_OK) {   /* the plain executable, compiled at its first use */
		if (!pl->ee) st = get_executable(pl, &pl->hm, &pl->ee);
		exe = pl->ee;
	}
	if (st == SK_OK && exe != pl->ee && pl->hm.nchk) {   /* donating with run-time checks: the checks first, without donation (a failed one writes nothing) */
		char err[1200];
		if (!pl->chk_ee && !pl->chk.text.s) {
			if (!translate(pl, NULL, true, &pl->chk, err, sizeof err)) st = failf(SK_E_BACKEND, "pjrt: the checks of this graph: %s", err);
			else if (pl->chk.narg > na || memcmp(pl->chk.arg_slot, pl->hm.arg_slot, pl->chk.narg * sizeof *pl->chk.arg_slot)) st = failf(SK_E_BACKEND, "pjrt: internal: the checks' arguments are not the program's");
		}
		if (st == SK_OK && !pl->chk_ee) st = get_executable(pl, &pl->chk, &pl->chk_ee);
		if (st == SK_OK) {
			PJRT_Buffer *cb[1] = { NULL };
			int64_t *all = malloc((na + 1) * sizeof *all);   /* (nothing donated) */
			for (uint32_t k = 0; k < na; k++) all[k] = k;
			PJRT_ExecuteOptions eo = { .struct_size = PJRT_ExecuteOptions_STRUCT_SIZE, .non_donatable_input_indices = all, .num_non_donatable_input_indices = pl->chk.narg };
			PJRT_Buffer *const *al[1] = { args };
			PJRT_Buffer **ol[1] = { cb };
			PJRT_Event *ev[1] = { NULL };
			PJRT_LoadedExecutable_Execute_Args ex = { .struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE, .executable = pl->chk_ee->exe, .options = &eo,
				.argument_lists = al, .num_devices = 1, .num_args = pl->chk.narg, .output_lists = ol, .device_complete_events = ev };
			char eb[1024];
			const char *em = perr(api->PJRT_LoadedExecutable_Execute(&ex), eb, sizeof eb);
			if (!em) em = perr(await_ev(ev[0]), eb, sizeof eb);
			st = em ? failf(SK_E_BACKEND, "pjrt: the run of the checks failed: %s", em) : run_checks(&pl->chk, cb[0]);
			buf_free(cb[0]);
			free(all);
		}
	}
	tb = now_ms();
	if (st == SK_OK) {
		PJRT_ExecuteOptions eo = { .struct_size = PJRT_ExecuteOptions_STRUCT_SIZE, .non_donatable_input_indices = keep, .num_non_donatable_input_indices = nkeep };
		PJRT_Buffer *const *al[1] = { args };
		PJRT_Buffer **ol[1] = { outs };
		PJRT_Event *ev[1] = { NULL };
		PJRT_LoadedExecutable_Execute_Args ex = { .struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE, .executable = exe->exe, .options = &eo,
			.argument_lists = al, .num_devices = 1, .num_args = na, .output_lists = ol, .device_complete_events = ev };
		char eb[1024];
		const char *em = perr(api->PJRT_LoadedExecutable_Execute(&ex), eb, sizeof eb);
		tc = now_ms();
		if (!em) em = perr(await_ev(ev[0]), eb, sizeof eb);
		if (em) st = failf(SK_E_BACKEND, "pjrt: the run failed: %s", em);
	}
	for (uint32_t k = 0; k < na; k++) if (own[k]) buf_free(args[k]);
	/* a failed run-time check fails the run and writes nothing (a donating run had its checks run first: see above) */
	if (st == SK_OK && pl->hm.nchk) st = run_checks(&pl->hm, outs[no]);
	buf_free(outs[no]);
	for (uint32_t i = 0; i < no; i++) {
		if (st != SK_OK) { buf_free(outs[i]); outs[i] = NULL; continue; }
		const sk_step *s = &pl->p->steps[pl->hm.out_slot[i]];
		if (outputs[i]) { st = write_into(outputs[i], outs[i], s->dtype); outs[i] = NULL; }
		else outputs[i] = pt_new(outs[i], pl->dev, s->dtype, s->ndim, s->dims);
	}
	if (st != SK_OK) for (uint32_t i = 0; i < no; i++) { buf_free(outs[i]); outs[i] = NULL; }
	free(args); free(outs); free(own); free(keep);
	if (trace) {
		static int nrun;
		double td = now_ms();
		if (nrun++ < 4 || getenv("SKEIN_PJRT_TRACE")[0] == '2') fprintf(stderr, "pjrt: run %d: %.1f MiB uploaded; arguments %.1f ms, launch %.1f ms, until done %.1f ms\n", nrun, uploaded / 1048576.0, tb - ta, tc - tb, td - tc);
		uploaded = 0;
	}
	if (trace && api->PJRT_Device_MemoryStats) {   /* the device's peak memory, when it grows */
		static int64_t peak;
		PJRT_Device_MemoryStats_Args m = { .struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE, .device = pdev[pl->dev] };
		char eb[256];
		if (!perr(api->PJRT_Device_MemoryStats(&m), eb, sizeof eb) && m.peak_bytes_in_use_is_set && m.peak_bytes_in_use > peak) {
			peak = m.peak_bytes_in_use;
			fprintf(stderr, "pjrt: peak device memory %.1f MiB (in use %.1f MiB)\n", peak / 1048576.0, m.bytes_in_use / 1048576.0);
		}
	}
	return st;
}

static bool fmha_ok(const sk_program *p, const sk_step *s, char *why, size_t whylen);

/* a scan as one stablehlo.while: every step of its body translatable, every shape known */
static bool scan_ok(const sk_step *s, char *why, size_t whylen)
{
	const sk_program *bp = s->body;
	if (getenv("SKEIN_PJRT_NO_SCAN")) { if (why && whylen) snprintf(why, whylen, "SKEIN_PJRT_NO_SCAN: the unrolled loop"); return false; }
	if (!bp) { if (why && whylen) snprintf(why, whylen, "a scan without its body"); return false; }
	for (uint32_t i = 0; i < bp->nsteps; i++) {
		const sk_step *q = &bp->steps[i];
		if (q->kind == SK_STEP_OP && q->op == SKOP_SCAN) { if (why && whylen) snprintf(why, whylen, "a scan inside a scan"); return false; }
		if (q->kind == SK_STEP_OP && (q->op == SKOP_EXTERNAL)) { if (why && whylen) snprintf(why, whylen, "an external node in a scan"); return false; }
		if (q->kind == SK_STEP_OP && SKOP_IS_NAMED(q->op) && q->dtype < 0) continue;   /* (several results: decomposed or claimed later) */
		if (q->kind == SK_STEP_OP && q->op == SKOP_RESULT) continue;
		char w[200] = "";
		if (!hlo_step_supported(bp, i, w, sizeof w)) { if (why && whylen) snprintf(why, whylen, "the scan's body: %s", w); return false; }
		for (int a = 0; a < q->ndim; a++) if (q->dims[a] < 0) { if (why && whylen) snprintf(why, whylen, "a scan whose body has a dimension of unknown size"); return false; }
	}
	return true;
}

/* a while_loop or a cond as stablehlo.while or stablehlo.if: every step of its body translatable (loops and branches inside it too), every shape known */
static bool ctl_ok(const sk_step *s, char *why, size_t whylen)
{
	const sk_program *bp = s->body;
	const char *what = s->op == SKOP_WHILE_LOOP ? "while_loop" : "cond";
	if (getenv("SKEIN_PJRT_NO_CONTROL")) { if (why && whylen) snprintf(why, whylen, "SKEIN_PJRT_NO_CONTROL: libskein drives it"); return false; }
	if (!bp) { if (why && whylen) snprintf(why, whylen, "a %s without its body", what); return false; }
	for (uint32_t i = 0; i < bp->nsteps; i++) {
		const sk_step *q = &bp->steps[i];
		if (q->kind == SK_STEP_OP && (q->op == SKOP_WHILE_LOOP || q->op == SKOP_COND)) { if (!ctl_ok(q, why, whylen)) return false; continue; }
		if (q->kind == SK_STEP_OP && q->op == SKOP_SCAN) { if (why && whylen) snprintf(why, whylen, "a scan inside a %s", what); return false; }
		if (q->kind == SK_STEP_OP && q->op == SKOP_EXTERNAL) { if (why && whylen) snprintf(why, whylen, "an external node in a %s", what); return false; }
		if (q->kind == SK_STEP_OP && (q->op == SKOP_RESULT || (SKOP_IS_NAMED(q->op) && q->dtype < 0))) continue;
		char w[200] = "";
		if (!hlo_step_supported(bp, i, w, sizeof w)) { if (why && whylen) snprintf(why, whylen, "the %s's body: %s", what, w); return false; }
		for (int a = 0; a < q->ndim; a++) if (q->dims[a] < 0) { if (why && whylen) snprintf(why, whylen, "a %s whose body has a dimension of unknown size", what); return false; }
	}
	return true;
}

static void pj_plan_info(void *state, void *plan_, char *buf, size_t n)
{
	plan *pl = plan_;
	(void)state;
	const exe_entry *e = pl ? (pl->ee ? pl->ee : pl->nvar ? pl->var[0].ee : NULL) : NULL;   /* (the plain executable, else the first donating one) */
	if (!e) return;
	int o = snprintf(buf, n, "{\"device\":\"%s\",\"precision\":\"%s\",\"executable\":\"%s\",\"xla_ms\":%.17g,\"key\":\"%s\",\"plain_compiled\":%s,\"donation_variants\":%u",
		dnames[pl->dev], sk_precision_name((sk_precision)pl->mprec), e->from_disk ? "disk cache" : "compiled", e->ms, e->key, pl->ee ? "true" : "false", pl->nvar);
	if (o > 0 && (size_t)o < n && pl->nmesh) o += snprintf(buf + o, n - (size_t)o, ",\"partitions\":%lld", (long long)pl->nparts);
	if (o > 0 && (size_t)o < n) snprintf(buf + o, n - (size_t)o, "}");
}

static bool pj_supports(void *state, const sk_program *p, char *why, size_t whylen)
{
	(void)state;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		{	/* a value of more than 2^40 elements, more than any device holds (as the ggml plugin): XLA ran out of host memory compiling such a
			 * broadcast, hung or aborted (an absl StatusOr of an overflowed shape), round 56 */
			int64_t n = 1;
			bool over = false;
			for (int a = 0; a < s->ndim; a++) if (s->dims[a] > 0 && (__builtin_mul_overflow(n, s->dims[a], &n) || n > ((int64_t)1 << 40))) over = true;
			if (over) { snprintf(why, whylen, "a value of more than 2^40 elements (more than any device holds)"); return false; }
		}
		if (s->kind == SK_STEP_OP && (s->op == SKOP_ATTENTION || s->op == SKOP_ATTENTION_GRAD)) { if (!fmha_ok(p, s, why, whylen)) return false; continue; }
		if (s->kind == SK_STEP_OP && s->op == SKOP_SCAN) { if (!scan_ok(s, why, whylen)) return false; continue; }
		if (s->kind == SK_STEP_OP && (s->op == SKOP_WHILE_LOOP || s->op == SKOP_COND)) { if (!ctl_ok(s, why, whylen)) return false; continue; }
		if (s->kind == SK_STEP_OP && s->op == SKOP_RESULT && (p->steps[s->operands[0]].op == SKOP_SCAN || p->steps[s->operands[0]].op == SKOP_WHILE_LOOP || p->steps[s->operands[0]].op == SKOP_COND)) continue;
		if (s->kind == SK_STEP_OP && s->op == SKOP_RESULT && p->steps[s->operands[0]].op == SKOP_ATTENTION_GRAD) continue;
		if (s->kind == SK_STEP_OP && (s->op == SKOP_EXTERNAL || s->op == SKOP_RESULT)) { snprintf(why, whylen, "an external node"); return false; }
		if (!hlo_step_supported(p, i, why, whylen)) return false;
		if (s->dtype >= 0 && ptype(s->dtype) == PJRT_Buffer_Type_INVALID && (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT)) { snprintf(why, whylen, "an argument of dtype %s", hlo_dt_name(s->dtype)); return false; }
	}
	return true;
}

/* attention and its gradients as XLA's cuDNN fused attention (CUDA): Float16 or BFloat16 (cuDNN's fused attention has no Float32), no mask but the causal one
 * with as many queries as keys, head sizes up to 128 in steps of 8, the same for the values (Ampere). The rest: the decomposition, which XLA fuses itself */
static bool fmha_ok(const sk_program *p, const sk_step *s, char *why, size_t whylen)
{
#define NOF(...) do { if (why && whylen) snprintf(why, whylen, __VA_ARGS__); return false; } while (0)
	const sk_step *q = &p->steps[s->operands[0]], *k = &p->steps[s->operands[1]], *v = &p->steps[s->operands[2]];
	bool causal = false;
	if (strcmp(platform, "cuda")) NOF("XLA compiles the decomposition (and fuses it)");
	if (getenv("SKEIN_PJRT_NO_FMHA")) NOF("SKEIN_PJRT_NO_FMHA: the decomposition");
	{	/* XLA 0.12 fails at run time on the cuDNN attention backward under its deterministic flags
		   ("No serialized cuDNN graph with fingerprint"), so those flags get the decomposition. */
		const char *xf = getenv("XLA_FLAGS");
		if (xf && (strstr(xf, "deterministic_ops=true") || strstr(xf, "nondeterministic_ops=true")))
			NOF("XLA_FLAGS asks for deterministic ops: the decomposition");
	}
	if (p->deterministic > 0) NOF("deterministic (the policy): the decomposition (XLA 0.12's cuDNN attention backward fails under its deterministic flags)");
	if (!p->fused_kernels) NOF("fused kernels off (prefer 'accuracy'): the decomposition");
	if (q->dtype != SK_FLOAT16 && q->dtype != SK_BFLOAT16) NOF("XLA compiles the decomposition (cuDNN's fused attention takes Float16 and BFloat16 only)");
	if (k->dtype != q->dtype || v->dtype != q->dtype) NOF("attention of mixed dtypes: the decomposition");
	if (s->noperands != (s->op == SKOP_ATTENTION ? 3u : 4u)) NOF("attention with a mask operand: the decomposition (cuDNN takes the causal mask only)");
	for (uint32_t a = 0; a < s->nattrs; a++) {
		if (!strcmp(s->attrs[a].name, "causal")) causal = s->attrs[a].u.b;
		if (!strcmp(s->attrs[a].name, "softcap") && s->attrs[a].u.f != 0) NOF("attention with a softcap: the decomposition (cuDNN has none)");
	}
	if (q->ndim != 4 || k->ndim != 4 || v->ndim != 4) NOF("attention not of [B, N, T, D]");
	int64_t d = q->dims[3];
	if (d < 8 || d > 128 || d % 8 || v->dims[3] != d || k->dims[3] != d) NOF("attention with head size %lld: cuDNN's fused attention takes up to 128 in steps of 8 (Ampere)", (long long)d);
	if (causal && q->dims[2] != k->dims[2]) NOF("causal attention with fewer queries than keys: the decomposition (cuDNN's causal mask is top-left aligned)");
	if (q->dims[1] % k->dims[1]) NOF("attention with heads not a multiple of the key heads");
	return true;
#undef NOF
}

static bool pj_claims(void *state, const sk_program *p, uint32_t step, char *why, size_t whylen)
{
	(void)state;
	const sk_step *s = &p->steps[step];
	if ((s->op == SKOP_ATTENTION || s->op == SKOP_ATTENTION_GRAD) && client) return fmha_ok(p, s, why, whylen);
	if (s->op == SKOP_SHARD) return true;   /* (the layout of the SPMD partitioning; without a mesh, x) */
	if (s->op == SKOP_SCAN) return scan_ok(s, why, whylen);
	if (s->op == SKOP_WHILE_LOOP || s->op == SKOP_COND) return ctl_ok(s, why, whylen);
	if (why && whylen) snprintf(why, whylen, "XLA compiles the decomposition (and fuses it)");
	return false;
}

static sk_status pj_devices(void *state, const sk_backend_device **out, size_t *count)
{
	(void)state;
	if (default_plugin()) ensure_client();   /* (SKEIN_PJRT_PLUGIN set: the user asked for it; the client starts the GPU) */
	*out = bdevs;
	*count = ndev;
	return SK_OK;
}

static sk_status pj_transfer(void *state, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out)
{
	(void)state;
	PT *pt = pt_of(src);
	int dt = dtype_of(&src->dl_tensor);
	if (pt && (!strcmp(dst_device, "cpu") || !*dst_device)) {
		size_t n = (size_t)numel(&src->dl_tensor) * sk_dtype_bytes((sk_dtype)dt, 1);
		void *mem = malloc(n ? n : 1);
		sk_status st = download(pt->buf, mem, n);
		if (st != SK_OK) { free(mem); return st; }
		*out = ht_new(dt, src->dl_tensor.ndim, src->dl_tensor.shape, mem);
		return SK_OK;
	}
	int d = dev_by_name(dst_device);
	if (d < 0 || !client) return SK_E_UNSUPPORTED;
	PJRT_Buffer *b;
	if (pt) {
		PJRT_Buffer_CopyToDevice_Args c = { .struct_size = PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE, .buffer = pt->buf, .dst_device = pdev[d] };
		PJ(api->PJRT_Buffer_CopyToDevice(&c), "copy between devices");
		b = c.dst_buffer;
	} else {
		if (src->dl_tensor.device.device_type != kDLCPU) return SK_E_UNSUPPORTED;
		sk_status st = upload(&src->dl_tensor, dt, d, &b);
		if (st != SK_OK) return st;
	}
	*out = pt_new(b, d, dt, src->dl_tensor.ndim, src->dl_tensor.shape);
	return SK_OK;
}

static sk_status pj_copy(void *state, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src)
{
	(void)state;
	PT *ps = pt_of(src), *pd = pt_of(dst);
	int dt = dtype_of(&src->dl_tensor);
	if (!ps && !pd) return SK_E_UNSUPPORTED;
	if (ps) {   /* into a host tensor, or into one of ours (a copy of the buffer) */
		if (pd) {
			PJRT_Buffer_CopyToDevice_Args c = { .struct_size = PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE, .buffer = ps->buf, .dst_device = pdev[pd->dev] };
			PJ(api->PJRT_Buffer_CopyToDevice(&c), "copy");
			buf_free(pd->buf); pd->buf = c.dst_buffer;
			return SK_OK;
		}
		size_t es = sk_dtype_bytes((sk_dtype)dt, 1), n = (size_t)numel(&src->dl_tensor) * es;
		uint8_t *tmp = malloc(n ? n : 1);
		sk_status st = download(ps->buf, tmp, n);
		if (st == SK_OK) scatter_host(&dst->dl_tensor, tmp, es, false);
		free(tmp);
		return st;
	}
	if (src->dl_tensor.device.device_type != kDLCPU) return SK_E_UNSUPPORTED;
	PJRT_Buffer *b;
	sk_status st = upload(&src->dl_tensor, dt, pd->dev, &b);
	if (st != SK_OK) return st;
	buf_free(pd->buf); pd->buf = b;
	return SK_OK;
}

/* ---- asynchronous runs (round 27) ----
 * run_async runs pj_run on a thread of its own and completes the job there: with Skein\setup_async() a compute() inside a Fiber returns to the
 * caller's other work (the next batch of a data loader) while XLA computes. Every entry point that touches the plugin's state (plans, executables,
 * the upload cache, the scalar buffers) holds one recursive lock, so a run on that thread and a call on the binding's thread take turns; the
 * results' deleters only destroy PJRT buffers (thread safe). A run that fails there completes with SK_E_UNSUPPORTED: libskein makes it again
 * synchronously, where the failure is reported with its message. */
static pthread_mutex_t call_mu;
static pthread_once_t call_once = PTHREAD_ONCE_INIT;
static void call_mu_init(void)
{
	pthread_mutexattr_t a;
	pthread_mutexattr_init(&a);
	pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);
	pthread_mutex_init(&call_mu, &a);
	pthread_mutexattr_destroy(&a);
}
static void lock_calls(void) { pthread_once(&call_once, call_mu_init); pthread_mutex_lock(&call_mu); }
static void unlock_calls(void) { pthread_mutex_unlock(&call_mu); }

static sk_status L_compile(void *s, const sk_program *p, const char *const *o, size_t n, void **out) { lock_calls(); sk_status st = pj_compile(s, p, o, n, out); unlock_calls(); return st; }
static void L_free_plan(void *s, void *p) { lock_calls(); pj_free_plan(s, p); unlock_calls(); }
static sk_status L_run(void *s, void *p, const DLManagedTensorVersioned *const *pa, const DLManagedTensorVersioned *const *in, const sk_scalar *sc, DLManagedTensorVersioned **out)
{ lock_calls(); sk_status st = pj_run(s, p, pa, in, sc, out); unlock_calls(); return st; }
static sk_status L_transfer(void *s, const DLManagedTensorVersioned *src, const char *d, DLManagedTensorVersioned **out) { lock_calls(); sk_status st = pj_transfer(s, src, d, out); unlock_calls(); return st; }
static sk_status L_copy(void *s, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src) { lock_calls(); sk_status st = pj_copy(s, dst, src); unlock_calls(); return st; }
static void L_plan_info(void *s, void *p, char *buf, size_t n) { lock_calls(); pj_plan_info(s, p, buf, n); unlock_calls(); }

typedef struct {
	void *plan;
	const DLManagedTensorVersioned *const *params, *const *inputs;
	const sk_scalar *scalars;
	DLManagedTensorVersioned **outputs;
	sk_completion *done;
	uint32_t nout;
	bool *was_null;
} arun;

static void *arun_main(void *a_)
{
	arun *a = a_;
	lock_calls();
	sk_status st = pj_run(NULL, a->plan, a->params, a->inputs, a->scalars, a->outputs);
	unlock_calls();
	if (st != SK_OK)   /* (what this run allocated is released; the destinations are libskein's) */
		for (uint32_t i = 0; i < a->nout; i++) if (a->was_null[i] && a->outputs[i]) { a->outputs[i]->deleter(a->outputs[i]); a->outputs[i] = NULL; }
	sk_completion *done = a->done;
	free(a->was_null);
	free(a);
	host->complete(done, st == SK_OK ? SK_OK : SK_E_UNSUPPORTED, NULL);
	return NULL;
}

static sk_status pj_run_async(void *state, void *plan_, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs,
	const sk_scalar *scalars, DLManagedTensorVersioned **outputs, sk_completion *done)
{
	(void)state;
	plan *pl = plan_;
	if (pl->nmesh || getenv("SKEIN_PJRT_NO_ASYNC")) return SK_E_UNSUPPORTED;
	arun *a = calloc(1, sizeof *a);
	*a = (arun){ plan_, params, inputs, scalars, outputs, done, pl->hm.nout, calloc(pl->hm.nout + 1, sizeof(bool)) };
	for (uint32_t i = 0; i < a->nout; i++) a->was_null[i] = outputs[i] == NULL;
	pthread_attr_t at;
	pthread_t th;
	pthread_attr_init(&at);
	pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
	int rc = pthread_create(&th, &at, arun_main, a);
	pthread_attr_destroy(&at);
	if (rc != 0) { free(a->was_null); free(a); return SK_E_UNSUPPORTED; }
	return SK_OK;
}

SK_API sk_status skein_plugin_init(const sk_host_api *h, sk_register_backend_fn reg)
{
	if (h->abi_version != SKEIN_PLUGIN_ABI_VERSION) return SK_E_UNSUPPORTED;
	host = h;
	trace = getenv("SKEIN_PJRT_TRACE") != NULL;
	sk_backend b;
	memset(&b, 0, sizeof b);
	b.struct_size = sizeof b;
	b.name = "pjrt";
	b.priority = 2;   /* (below the other backends: XLA is chosen by name, backend "pjrt") */
	b.flags = SK_BACKEND_STATIC_SHAPES | SK_BACKEND_CONST_PARAMS;   /* (CONST_PARAMS: the plan holds its captured tensors, which the upload cache relies on) */
	b.devices = pj_devices;
	b.supports = pj_supports;
	b.compile = L_compile;
	b.free_plan = L_free_plan;
	b.run = L_run;
	b.run_async = pj_run_async;
	b.transfer = L_transfer;
	b.copy = L_copy;
	b.claims = pj_claims;
	b.plan_info = L_plan_info;
	return reg(&b);
}
