/* The onnxruntime backend plugin of libskein: internal declarations. Ported from ext-buffers-onnx (php_buffers_onnx.h): the same
 * translation and runtime code, with libskein programs and DLPack tensors in place of PHP objects, and errors reported through the host. */
#ifndef BO_H
#define BO_H

#define _GNU_SOURCE 1
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "skein_plugin.h"
#include "onnxruntime/onnxruntime_c_api.h"

/* the allocator of the code this was ported from: plain malloc here */
#define emalloc(n) malloc(n)
#define ecalloc(n, s) calloc((n), (s))
#define erealloc(p, n) realloc((p), (n))
#define safe_emalloc(n, s, o) malloc((size_t)(n) * (s) + (o))
#define safe_erealloc(p, n, s, o) realloc((p), (size_t)(n) * (s) + (o))
#define efree(p) free(p)
#define estrdup(s) strdup(s)
#define estrndup(s, n) strndup((s), (n))

extern const sk_host_api *bo_host;
/* reports an error of a synchronous call (formatted) and returns false */
bool bo_fail(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#define bo_value_error(...) bo_fail(SK_E_VALUE, __VA_ARGS__)
#define bo_error(...) bo_fail(SK_E_BACKEND, __VA_ARGS__)

static inline uint32_t bo_dt_size(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.size : 0; }
static inline uint32_t bo_dt_bits(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.bits : 0; }
static inline const char *bo_dt_name(int dt) { sk_dtype_info i; return dt >= 0 && sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.name : "unknown"; }
static inline int bo_promote(int a, int b) { sk_dtype r; return sk_dtype_promote((sk_dtype)a, (sk_dtype)b, &r) == SK_OK ? (int)r : -1; }
static inline void bo_convert(int sdt, const void *s, int ddt, void *d) { sk_convert((sk_dtype)sdt, s, 1, (sk_dtype)ddt, d, 1, 1); }

/* ---- ort.c: the library, loaded with dlopen ---- */

extern const OrtApi *bo_api;          /* NULL until the library has been loaded */
extern int bo_api_version;
extern char bo_library_path[1024];
extern char bo_library_version[64];
extern char bo_load_error[600];
bool bo_ort_load(void);               /* SKEIN_ONNXRUNTIME_LIBRARY (or BUFFERS_ONNX_LIBRARY); bo_load_error says why not */
OrtEnv *bo_env(void);
bool bo_check(OrtStatus *st);         /* false after reporting the status message (releases the status) */
bool bo_require(void);

typedef struct {
	int threads;                      /* -1: the physical cores of the NUMA node (SKEIN_ONNXRUNTIME_THREADS overrides) */
	int opt_level;
	bool cuda;
	bool cuda_graph;
	bool no_tf32;
	bool deterministic;                /* SetDeterministicCompute (ONNX Runtime 1.17): run to run identical results (the policy's deterministic) */                     /* the CUDA provider without TF32 (use_tf32 0): a Float32 product at matmul precision 'highest' in the program */
	int cuda_device;
	bool device_given;                /* the option device (placement): it decides the providers */
	bool cpu_only_listed;
	bool no_cpu_arena;
	bool no_plugin_kernels;           /* plugin_kernels => false: the CUDA-only operators of ops.c are not used (ONNX Runtime's own kernels instead) */
	char config[512];                 /* config => {"key": "value"}: session config entries, as lines 'key=value' */
	bool optimized_cache;
	char session_dir[512];
	uint64_t session_cache_max;       /* bytes the session_dir cache may hold (least recently used sessions are evicted); 0: no cap */
	char optimized_model[512];
	bool shared_weights;              /* CUDA sessions: the large constants uploaded once and shared by every session (default true; shared_weights => false: each session its own) */
} bo_session_opts;
void bo_opts_default(bo_session_opts *o);
/* the options of sk_backend_spec ("key=<json>"); unknown keys are ignored (they may be another layer's) */
uint64_t bo_parse_size(const char *s);   /* "100G", "512M", "123456": bytes */
bool bo_opts_parse(bo_session_opts *o, const char *const *options, size_t n);
void bo_opts_key(const bo_session_opts *o, char *buf, size_t n);
OrtSession *bo_session_shared(const bo_session_opts *o, const uint8_t *model, size_t len);
void bo_session_release(OrtSession *s);   /* ReleaseSession, and the session's references to shared device weights */
uint64_t bo_device_weight_bytes(void);
void bo_session_unref(OrtSession *s);
void bo_sessions_free(void);
uint32_t bo_sessions_count(void);
struct bo_ext;
OrtSession *bo_session_create(const bo_session_opts *o, const void *model_data, size_t model_len, const char *model_path);
OrtSession *bo_session_create_ext(const bo_session_opts *o, const void *model_data, size_t model_len, const char *model_path, const void *model);

/* ---- the ONNX translation: libskein's writer, through the host API ---- */
typedef sk_onnx_model bo_model;
typedef sk_onnx_ext bo_ext;
typedef sk_onnx_consts bo_consts;
typedef sk_onnx_job bo_job;
#define bo_translate(p, job, out, err, errlen) bo_host->onnx_translate((p), (job), (out), (err), (errlen))
#define bo_model_free(m) bo_host->onnx_model_free(m)
#define bo_step_supported(p, i, why, whylen) bo_host->onnx_step_supported((p), (i), (why), (whylen))
int bo_onnx_type(int dtype);              /* ONNX Runtime's element type of a dtype, 0 if none */
int bo_dtype_from_onnx(int onnx_type);

/* ---- node.c: element types, and ONNX operators carried by external nodes (attributes onnx_node, onnx_op, onnx_domain, onnx_opset, onnx_present, onnx_noutputs) ---- */
typedef struct {
	const uint8_t *raw; size_t rawlen;
	const char *op, *domain;
	int64_t opset;
	uint32_t nin;
	const int64_t *present;
	uint32_t nout;
} bo_node;
bool bo_node_of(const sk_step *s, bo_node *out);     /* false if the step is not an ONNX operator */
const sk_attr *bo_attr(const sk_step *s, const char *name);
int64_t bo_attr_int(const sk_step *s, const char *name, int64_t def);
double bo_attr_dbl(const sk_step *s, const char *name, double def);

/* ---- cuda.c: the CUDA runtime (dlopen), for transfers and the memory of plans on a GPU ---- */
const char *bo_cuda_error(void);
double bo_now(void);
bool bo_add_ops(OrtSessionOptions *so);   /* ops.c: the custom operator domain "skein" */
bool bo_have_cuda_ops(void);   /* seconds, monotonic */
bool bo_cuda_mem_used(int dev, uint64_t *used, uint64_t *total);
bool bo_cuda_device_info(int dev, uint64_t *total, char uuid[33]);
int bo_cuda_device_count(void);
OrtMemoryInfo *bo_cuda_meminfo(int dev);
void *bo_cuda_alloc(size_t n, int dev);
void bo_cuda_release(void *p);
bool bo_cuda_copy(void *dst, const void *src, size_t n, int kind, int dev);   /* kind: 1 host to device, 2 device to host, 3 device to device */
void bo_cuda_shutdown(void);

/* ---- model.c: whole models run as one node (load(..., ['import' => false])) ---- */
typedef struct bo_loaded bo_loaded;
bo_loaded *bo_loaded_of(const sk_step *s, const bo_session_opts *opts);   /* a new reference, NULL (with the error) if the step is not one */
bool bo_loaded_run(bo_loaded *m, OrtValue **in, OrtValue **out);
void bo_loaded_release(bo_loaded *m);
uint32_t bo_loaded_nout(bo_loaded *m);
void bo_models_free(void);

/* ---- backend.c ---- */
extern OrtMemoryInfo *bo_cpu_info;
OrtValue *bo_value_from_tensor(const DLManagedTensorVersioned *t, void **tmp);   /* zero-copy where contiguous; *tmp is a copy to free after the run */
DLManagedTensorVersioned *bo_tensor_from_value(OrtValue *v);                     /* takes v; NULL after the error */
bool bo_is_ours(const DLManagedTensorVersioned *t);
sk_status bo_register(sk_register_backend_fn reg);
void bo_backend_shutdown(void);

#endif
