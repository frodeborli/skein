/* The iree backend plugin of libskein: internal declarations. Ported from ext-buffers-iree (php_buffers_iree.h): the same translation, runtime,
 * compiler and placement code, with libskein programs and DLPack tensors in place of PHP objects, options as JSON (plugins/common/json.h) and
 * errors reported through the host. */
#ifndef IR_H
#define IR_H

#define _GNU_SOURCE 1
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <pthread.h>
#include "skein_plugin.h"
#include "../common/json.h"

/* the allocator of the code this was ported from: plain malloc here */
#define emalloc(n) malloc(n)
#define ecalloc(n, s) calloc((n), (s))
#define erealloc(p, n) realloc((p), (n))
#define safe_emalloc(n, s, o) malloc((size_t)(n) * (s) + (o))
#define efree(p) free(p)
#define estrdup(s) strdup(s)
#define estrndup(s, n) strndup((s), (n))

/* ---- a growing string (the subset of PHP's smart_str the ported code uses) ---- */
typedef struct { size_t len; char val[]; } ir_zstr;
typedef struct { ir_zstr *s; size_t a; } smart_str;
#define ZSTR_VAL(z) ((z)->val)
#define ZSTR_LEN(z) ((z)->len)
static inline void smart_str_grow_(smart_str *s, size_t add)
{
	size_t need = (s->s ? s->s->len : 0) + add + 1;

	if (!s->s || need > s->a) {
		size_t a = s->a ? s->a : 256;
		while (a < need) a *= 2;
		ir_zstr *n = (ir_zstr *)realloc(s->s, sizeof(ir_zstr) + a);
		if (!s->s) n->len = 0;
		s->s = n; s->a = a;
	}
}
static inline void smart_str_appendl(smart_str *s, const char *p, size_t n) { smart_str_grow_(s, n); memcpy(s->s->val + s->s->len, p, n); s->s->len += n; s->s->val[s->s->len] = 0; }
static inline void smart_str_appends(smart_str *s, const char *p) { smart_str_appendl(s, p, strlen(p)); }
static inline void smart_str_appendc(smart_str *s, char c) { smart_str_appendl(s, &c, 1); }
static inline void smart_str_0(smart_str *s) { smart_str_grow_(s, 0); s->s->val[s->s->len] = 0; }
static inline void smart_str_free(smart_str *s) { free(s->s); s->s = NULL; s->a = 0; }
static inline void smart_str_append_smart_str(smart_str *d, const smart_str *s) { if (s->s) smart_str_appendl(d, s->s->val, s->s->len); }
void smart_str_append_printf(smart_str *s, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

/* ---- the host, errors, dtypes ---- */
extern const sk_host_api *ir_host;
/* reports an error (formatted) as the error of the calling thread; returns false */
bool ir_fail(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
/* a warning or notice for the caller (sk_hint_level: SK_HINT_WARNING, SK_HINT_INFO) */
void ir_warn(int level, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

static inline uint32_t ir_dt_size(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.size : 0; }
static inline uint32_t ir_dt_bits(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.bits : 0; }
static inline const char *ir_dt_name(int dt) { sk_dtype_info i; return dt >= 0 && sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.name : "unknown"; }
static inline int ir_promote(int a, int b) { sk_dtype r; return sk_dtype_promote((sk_dtype)a, (sk_dtype)b, &r) == SK_OK ? (int)r : -1; }
static inline void ir_convert(int sdt, const void *s, int64_t ss, int ddt, void *d, int64_t ds, int64_t n) { sk_convert((sk_dtype)sdt, s, ss, (sk_dtype)ddt, d, ds, n); }

/* ---- hlo.c: the translation of a program to StableHLO (MLIR text). Backend neutral: nothing here knows IREE. ---- */

typedef struct {
	bool half_native;      /* Float16/BFloat16 arithmetic in the type itself (a GPU has the instructions) instead of Float32 (transcendentals are always Float32) */
	bool soft_bf16;        /* conversions to and from BFloat16 with integer bit operations (llvm-cpu without avx512bf16 has no library routine for them) */
	bool expand_unknown;   /* a dimension of unknown size that may be 1 where the other operand has n is expanded with an index select; else assumed equal (checked at run time) */
	bool exact_half;       /* round Float16/BFloat16 results after every operation (the reference semantics) instead of carrying the unrounded value into the next operation */
	bool checks;           /* emit the run-time checks (errors the program cannot raise itself: take out of range, reshape mismatch, ...) as an extra output */
} hlo_opts;

typedef struct {
	smart_str text;        /* the module: `module @m { func.func @main(args) -> (outputs, [checks]) }` */
	uint32_t narg;
	int32_t *arg_slot;     /* the slot of each argument: a captured tensor, input, scalar (CONSTANT step) or a value produced outside the translated steps */
	uint32_t nout;
	int32_t *out_slot;
	uint32_t nchk;         /* the last result is a Bool vector of nchk entries (absent when 0); entry i false = chk_msg[i] */
	char **chk_msg;
	bool *out_dynamic;     /* per output: has a dimension that is not known at build time */
	bool libm64;           /* uses Float64 math library functions (exp, sin, fmod, ...): an embedded llvm-cpu module has none, link it as a system library */
} hlo_module;

bool hlo_translate(const sk_program *p, const int32_t *steps, uint32_t n, const int32_t *out_slots, uint32_t nout, const hlo_opts *o, hlo_module *m, char *err, size_t errlen);
bool hlo_step_supported(const sk_program *p, uint32_t i, char *why, size_t whylen);
void hlo_module_free(hlo_module *m);
const char *hlo_element_type(int dtype);      /* "f32", "ui8", "i1"; NULL if the dtype has no StableHLO type here */

/* ---- rt.c: the IREE runtime (linked in): devices, sessions, buffers ---- */

#include <iree/runtime/api.h>

enum { IR_CPU, IR_CUDA, IR_VULKAN, IR_HIP, IR_METAL, IR_NKINDS };
typedef struct ir_dev ir_dev;
struct ir_dev {
	int kind;
	int index;                  /* among the devices of this kind */
	int global;                 /* the position in the list of all devices (the DLPack device id of its tensors) */
	char name[48];              /* "cpu", "iree-cuda:0", "iree-vulkan:1" ... */
	char label[128];            /* "NVIDIA GeForce RTX 3090" */
	char arch[32];              /* the compiler's name for it: cuda "sm_86", vulkan "rtx3090" / "gfx906", cpu "host" */
	char phys[48];              /* the identity of the physical device (its UUID): iree-cuda:0 and iree-vulkan:0 of one card are equal; "cpu" for the host */
	iree_hal_driver_t *driver;
	iree_hal_device_id_t id;
	iree_hal_device_t *dev;     /* created on first use */
	iree_hal_allocator_t *alloc;
	uint64_t mem_total;         /* bytes of device memory (0 unknown) */
	uint64_t max_alloc;         /* the largest single allocation (0 unknown) */
	bool unified;               /* shares memory with the host: no copies needed */
	double link_gbps;           /* host <-> device bandwidth, GB/s (0 = not measured) */
	uint64_t mem_cap;           /* a simulated limit (0 none) */
	iree_hal_buffer_t *stg, *stg_rd;   /* pinned staging buffers for transfers (see rt.c) */
	pthread_mutex_t stg_lock;
	bool stg_off;               /* staging does not work on this device: use IREE's own transfers */
	double probe_hop_s;         /* latency of a small transfer, measured with the link (0 not measured) */
	pthread_mutex_t lock;
	iree_runtime_session_t *sess;   /* the one session of the device (see ir_session_new) */
	pthread_mutex_t call_lock;
	bool failed;                    /* a device error that IREE cannot recover from (CUDA: an asynchronous error): no more work is sent to it */
	char **mods;                    /* the names of the modules in the session */
	uint32_t nmods;
	void **keep;                    /* the bytes of modules loaded into the session (malloc'd): freed when the device is released */
	uint32_t nkeep;
	int fz_checked;                 /* Vulkan: 0 not yet, 1 the driver preserves signed zeros, Inf and NaN for every float width, -1 it does not (warned once) */
};

bool ir_init(char *err, size_t errlen);
void ir_shutdown(void);
uint32_t ir_discover(void);                                /* enumerates the devices once; returns the count (the host CPU is always device 0) */
bool ir_discovered(void);                                  /* has ir_discover() run (GPU drivers started)? */
ir_dev *ir_dev_at(uint32_t i);
ir_dev *ir_cpu_dev(void);                                  /* the host CPU, without starting any GPU driver */
ir_dev *ir_dev_find(const char *spec);                     /* "cpu", "llvm-cpu", "cuda", "cuda:1", "iree-cuda:1", "vulkan:0" ...; NULL if none */
bool ir_open(ir_dev *d, char *err, size_t errlen);         /* creates the HAL device (once) */
const char *ir_status_text(iree_status_t st, char *buf, size_t n);   /* consumes the status */
const char *ir_kind_name(int kind);                        /* "cpu" "cuda" "vulkan" "hip" "metal" */
void ir_vulkan_check_fz(ir_dev *d);                        /* Vulkan: warns once when the driver does not preserve signed zeros, Inf and NaN (compiler.c asks for it) */

typedef struct ir_session ir_session;
ir_session *ir_session_new(ir_dev *d, const uint8_t *vmfb, size_t len, const char *modname, bool *reused, char *err, size_t errlen);
void ir_session_free(ir_session *s);
void ir_dev_keep(ir_dev *d, void *bytes);                  /* the device frees the bytes of a module it loaded when it is released */
bool ir_call(ir_session *s, iree_hal_buffer_view_t **in, uint32_t nin, iree_hal_buffer_view_t **out, uint32_t nout, char *err, size_t errlen);

int ir_dtype_from_element(iree_hal_element_type_t t);      /* SK_*, -1 */
iree_hal_element_type_t ir_element_of(int dtype);          /* 0 if none */
iree_hal_buffer_view_t *ir_view_host(ir_dev *d, void *data, size_t len, int dtype, int nd, const int64_t *shape, void (*release_cb)(void *), void *release_ctx, char *err, size_t errlen);
iree_hal_buffer_view_t *ir_view_alloc(ir_dev *d, int dtype, int nd, const int64_t *shape, char *err, size_t errlen);
bool ir_read(ir_dev *d, iree_hal_buffer_t *b, size_t off, void *dst, size_t len, char *err, size_t errlen);
bool ir_write(ir_dev *d, iree_hal_buffer_t *b, size_t off, const void *src, size_t len, char *err, size_t errlen);

/* ---- compiler.c: the IREE compiler (libIREECompiler), loaded with dlopen the first time something has to be compiled ---- */

typedef struct {
	const char *cpu;           /* llvm-cpu: "host" (default) or an LLVM cpu name for a portable module */
	const char *cuda_arch;     /* "sm_80"...: default min(device, sm_80) */
	const char *cuda_ptx;      /* PTX version feature, default "+ptx70" (driver 450.80 or newer); "" = the compiler's own */
	const char *vulkan_target; /* default: the device's own */
	const char *opt;           /* "O0".."O3", default the compiler's */
	const char *extra;         /* more compiler flags, space separated */
	bool exact_half;           /* option half => exact: Float16/BFloat16 results rounded after every operation */
} ic_opts;

bool ic_available(char *err, size_t errlen);
const char *ic_version(void);
const char *ic_load_error(void);
void ic_flags(const ir_dev *d, const ic_opts *o, smart_str *flags);
bool ic_compile(const char *mlir, size_t len, const char *flags, uint8_t **out, size_t *outlen, char *err, size_t errlen);   /* *out is malloc'd */
/* Vulkan: adds SignedZeroInfNanPreserve to a SPIR-V module (the capability, and the execution mode for each float width per entry point).
 * Returns a malloc'd module, or NULL when the input is not SPIR-V. */
uint32_t *ic_spirv_preserve_fz(const uint32_t *w, size_t nwords, size_t *outwords);

/* ---- device.c: tensors over IREE buffer views, transfers ---- */

#define IR_RUNTIME_VERSION "3.13.0"     /* the runtime that tools/build-runtime.sh builds; modules from another version are not loaded */

ir_dev *ir_dev_of_tensor(const DLManagedTensorVersioned *t);   /* the IREE device whose memory the tensor is in, NULL if it is not one of ours */
/* A DLPack tensor over an IREE buffer view (device memory, or for the CPU device host memory it maps); consumes `view` (also on failure). NULL after the error. */
DLManagedTensorVersioned *ir_tensor_from_view(ir_dev *d, iree_hal_buffer_view_t *view);
/* a contiguous device tensor of ours as a buffer view */
iree_hal_buffer_view_t *ir_view_of_device_tensor(ir_dev *d, const DLManagedTensorVersioned *t, char *err, size_t errlen);
sk_status ir_transfer(const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out);
sk_status ir_copy(DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src);
/* host tensors: helpers shared by the backend and the module writer */
int ir_dtype_of(const DLManagedTensorVersioned *t);
bool ir_is_host(const DLManagedTensorVersioned *t);
bool ir_contiguous(const DLManagedTensorVersioned *t, int64_t *count);
void ir_gather(const DLManagedTensorVersioned *t, uint8_t *dst);   /* the elements of a host tensor, contiguous, in order */
void ir_scatter(DLManagedTensorVersioned *t, const uint8_t *src);
DLManagedTensorVersioned *ir_host_copy(const DLManagedTensorVersioned *t);   /* a contiguous copy in memory of its own */  /* and back into a (strided) host tensor */

/* ---- module.c: compiled modules on disk (skein_iree_compile / skein_iree_load) ---- */

typedef struct ir_module ir_module;
struct ir_module {
	int refs;
	int kind;                       /* the IR_* of the device it was compiled for */
	char arch[32];
	char modname[32];
	uint8_t *file; size_t flen;     /* the mapped file */
	const uint8_t *vmfb; size_t vlen;
	uint32_t narg, nout, nchk;
	char **chk_msg;
	char key[72];                   /* identifies the module: programs that use it share plans */
	char *path;
};
/* the module of an external node of ours (attributes iree_module_key and iree_module_path): a new reference, NULL if the step is not one */
ir_module *ir_module_of_step(const sk_step *s);
void ir_module_release(ir_module *m);

/* a program (or part of it) translated and compiled for a device (backend.c) */
typedef struct {
	hlo_module hm;
	char *flags;                       /* the compiler flags and what else belongs to the key */
	char key[65];
	char modname[32];
	uint8_t *vmfb; size_t vlen;
	bool from_cache;
} built;
bool ir_build(const sk_program *p, const int32_t *steps, uint32_t n, const int32_t *outs, uint32_t nout, ir_dev *d, bool checks, bool half_cpu, const ic_opts *copt, const char *cache_dir, built *b);
void ir_built_free(built *b);
const char *ir_cache_dir(void);
void ir_sha256_hex(const void *a, size_t al, const void *b, size_t bl, char out[65]);   /* of a, a NUL byte and b */

/* ---- profile.c: what the placement knows about the speed of the devices ---- */

typedef struct {
	double bw;                         /* device memory bandwidth, B/s */
	double link;                       /* host <-> device, B/s; 0: shares the host's memory (the CPU, a unified device) */
	double op_lat, run_ovh, hop_lat;   /* seconds: per operation, per module run, per transfer */
	double tput[3];                    /* matmul op/s for f32, f16, i8 */
	double workspace;                  /* bytes the backend keeps for itself on the device (context, pools, libraries); 0: the default */
	double opbw[SKOP_COUNT];           /* effective B/s of operations that differ from the plain bandwidth (exp, take...), 0: bw */
	bool measured;                     /* from a profile (else defaults by kind) */
} ir_prof;
void ir_fingerprint(smart_str *s);
/* the profile document (the option 'profile', else the file): a new tree to skj_free, or NULL for none */
skj *ir_profile_load(const skj *given);
void ir_profile_for(const ir_dev *d, const skj *doc, ir_prof *p);

/* ---- place.c: which device runs which part of a program ---- */

enum { IR_PLACE_AUTO, IR_PLACE_PIPELINE, IR_PLACE_SINGLE, IR_PLACE_REPLICATE };
typedef struct {
	const sk_program *p;
	const DLManagedTensorVersioned *const *params, *const *inputs;   /* the actual tensors (inputs or its entries may be NULL: plan from the declared shapes and the bounds) */
	bool have_actual;
	ir_dev **devs; const uint64_t *caps; uint32_t ndev;   /* the candidate devices in order, their caps in bytes (0: what the device has) */
	const sk_dim_range *dims; uint32_t ndims;   /* the bounds */
	const skj *pins;                   /* operation name => device name */
	const skj *profile;                /* the option 'profile' (else the profile file) */
	const skj *workload;               /* the option 'workload': a list of {"<dimension>": size, ..., "weight": w} */
	uint64_t extent;                   /* 0, or the size to assume for dimensions of unknown size (a re-plan) */
	int mode;
} ir_place_in;
typedef struct {
	const char *backend;
	ir_dev *dev;
	uint32_t first, last, nsteps;
	uint64_t weights, state, acts, cross_out;
	uint64_t usable;
	double time;
	bool host_take;
} ir_stage;
typedef struct {
	ir_stage *st; uint32_t n; int32_t *step_stage; uint64_t E_typ, E_max; char *report;
	bool *host_take;
	double time_s;
	uint64_t cpu_weights; uint32_t cpu_ops;
	bool measured;
	char *fit_detail;                  /* a plan that does not fit: the breakdown as JSON (sk_error.detail) */
} ir_plan_out;
bool ir_place(const ir_place_in *in, ir_plan_out *out, char *err, size_t errlen);
void ir_place_free(ir_plan_out *o);
void ir_place_report(const ir_place_in *in, const ir_plan_out *o, smart_str *s);
uint64_t ir_parse_cap(const skj *z, const char *dev);   /* 0 after the error */
const char *ir_op_name(int op);
int ir_op_by_name(const char *name);
bool ir_resolve_devices(const skj *devices_opt, ir_dev **devs, uint64_t *caps, uint32_t *n);   /* names (list) or name => cap (map): false after the error */

/* ---- backend.c ---- */
sk_status ir_register(sk_register_backend_fn reg);
void ir_publish_devices(void);

#endif
