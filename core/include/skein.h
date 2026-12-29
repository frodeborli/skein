// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * skein.h — the C ABI of libskein (version 0.1, 2026-11-04).
 *
 * libskein builds lazy tensor expressions, collects them into graphs, plans them onto (backend, device) targets and
 * runs them. Bindings (PHP, Python, Node, Rust) are written against this header; backends against skein_plugin.h.
 *
 * Foundational rule: every operation has one defined meaning. Primitives establish the numerical foundation; the named
 * operations (rms_norm, attention, gated_delta_rule ...) are defined by their decompositions into primitives. A backend may run a
 * named operation as a kernel of its own (it claims it); every other target runs the decomposition. Accelerated implementations
 * may change how computation happens, never what it means.
 *
 * Conventions
 *  - Every function returns sk_status (SK_OK = 0) unless it cannot fail. On failure, sk_last_error() describes it
 *    (thread-local, valid until the next call on that thread). libskein never aborts the process.
 *  - Handles are opaque and reference-counted: *_retain / *_release. Functions that hand out a handle hand out a new
 *    reference the caller owns. Expressions and graphs are immutable and may be shared between threads.
 *  - Tensors cross the boundary as DLPack (DLManagedTensorVersioned): inputs are borrowed for the duration of the call
 *    that uses them unless stated otherwise; outputs are handed over (the caller calls the deleter).
 *  - Strings are UTF-8, NUL-terminated, borrowed unless stated otherwise.
 *  - Nothing in libskein calls back into a language runtime from a thread the binding did not ask it to run on. That includes
 *    the deleters of DLPack tensors the binding hands in: they run on the thread that releases the last reference (an expression,
 *    a graph, a job, or sk_context_quiesce), never on a backend thread.
 *  - Functions marked "not implemented in 0.1" exist so that the ABI does not change when they are; they return SK_E_UNSUPPORTED.
 */
#ifndef SKEIN_H
#define SKEIN_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "dlpack.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
# if defined(SKEIN_BUILDING)
#  define SK_API __declspec(dllexport)
# else
#  define SK_API __declspec(dllimport)
# endif
#else
# define SK_API __attribute__((visibility("default")))
#endif

#define SKEIN_ABI_VERSION 1     /* incremented on incompatible changes; additions keep it */

/* ===================================================================================================================
 * Status and errors
 * =================================================================================================================== */

typedef enum sk_status {
	SK_OK = 0,
	SK_E_INVALID_ARGUMENT,   /* malformed call: NULL where a value is required, unknown name, out-of-range enum */
	SK_E_TYPE,               /* dtype rules: no promotion, wrong dtype for an operation (message names both dtypes and the fix) */
	SK_E_SHAPE,              /* shape rules: mismatch, rank, bounds exceeded */
	SK_E_VALUE,              /* a value is out of range (e.g. an int scalar outside the dtype it adopts) */
	SK_E_UNBOUND,            /* an input has no value */
	SK_E_UNSUPPORTED,        /* no target can run this (after planning and fallbacks) */
	SK_E_OUT_OF_MEMORY,      /* host or device memory, after re-planning */
	SK_E_DOES_NOT_FIT,       /* the plan cannot fit the given devices; sk_last_error() carries the breakdown */
	SK_E_DEVICE,             /* a device or driver failed */
	SK_E_BACKEND,            /* a backend reported an error (message includes it) */
	SK_E_CANCELLED,
	SK_E_IO,                 /* files: weights, caches, profiles */
	SK_E_STATE,              /* a call made in the wrong state (e.g. results of an unfinished job) */
	SK_E_INTERNAL
} sk_status;

typedef struct sk_error {
	sk_status status;
	const char *message;     /* human-readable, includes the fix where one is known */
	const char *op;          /* operation involved, or NULL */
	const char *file;        /* call site in the binding's language (see sk_set_call_site), or NULL */
	int32_t line;
	const char *detail;      /* structured detail as JSON, or NULL: SK_E_DOES_NOT_FIT carries the memory breakdown
	                            {"devices": [{"device", "needed", "available", "weights", "activations", "state", "workspace"}, ...]} */
} sk_error;

SK_API const sk_error *sk_last_error(void);        /* never NULL; status SK_OK if there was no error */
/* Error ownership:
 *  - a failing synchronous call populates sk_last_error() on the calling thread;
 *  - an asynchronous failure (a backend worker, a callback) is stored IN THE JOB, independent of any thread's state;
 *    sk_job_error() returns it at any time, from any thread, as often as needed; when sk_job_poll/wait/results report
 *    the failure, they also copy it into the calling thread's sk_last_error() for convenience. */
SK_API uint32_t sk_abi_version(void);
#define SKEIN_VERSION "0.1.0-beta2"    /* the release (semantic version; sk_version() is the library's at run time) */
SK_API const char *sk_version(void);                /* SKEIN_VERSION of the library loaded, e.g. "0.1.0-beta2" */

/* ===================================================================================================================
 * Element types (the order and names of ext-buffers' DType; DLPack mapping available)
 * =================================================================================================================== */

typedef enum sk_dtype {
	SK_DTYPE_UNKNOWN = -1,
	SK_BOOL = 0,
	SK_INT2, SK_INT4, SK_INT8, SK_INT16, SK_INT32, SK_INT64,
	SK_UINT2, SK_UINT4, SK_UINT8, SK_UINT16, SK_UINT32, SK_UINT64,
	SK_FLOAT16, SK_FLOAT32, SK_FLOAT64, SK_BFLOAT16,
	SK_FLOAT8_E3M4, SK_FLOAT8_E4M3, SK_FLOAT8_E4M3B11FNUZ, SK_FLOAT8_E4M3FN, SK_FLOAT8_E4M3FNUZ,
	SK_FLOAT8_E5M2, SK_FLOAT8_E5M2FNUZ, SK_FLOAT8_E8M0FNU,
	SK_FLOAT6_E2M3FN, SK_FLOAT6_E3M2FN, SK_FLOAT4_E2M1FN,
	SK_COMPLEX32, SK_COMPLEX64, SK_COMPLEX128, SK_BCOMPLEX32,
	/* block-quantised formats (GGUF's, bit for bit; not in ext-buffers' DType): a tensor of logical elements whose last dimension is a whole
	 * number of blocks, stored block after block. Only cast() reads them: the dequantisation to a floating point dtype, whose values are
	 * llama.cpp's to_float() (Float32) converted to the target. DLPack: code SK_DLPACK_QUANT + (dtype - SK_Q4_0), bits as below, lanes 1.
	 * Q8_1 (ggml's: blocks of 32 int8 q, the scale d and s = d * sum(q), both Float16) is also made: cast(x, Q8_1) quantises a Float32 x as
	 * llama.cpp's quantize_row_q8_1_ref (d = max|x| / 127, q = round(x * (1 / d)), half away from zero); its value is q * d. The activation of
	 * llama.cpp's integer products (skein-std: a GGUF model with numerics "llama.cpp"). sk_convert() also writes Q8_0, Q5_0 and Q4_K by whole blocks, as
 * llama.cpp's quantize_row_q8_0_ref, quantize_row_q5_0_ref and quantize_row_q4_K_ref (llama-quantize without an importance matrix), bit for bit: GGUF export.
 * MXFP4 and NVFP4 are ggml's blocks of the OCP microscaling FP4 formats: MXFP4 blocks of 32 Float4E2M1FN with one Float8E8M0FNU scale (1 + 16 bytes);
 * NVFP4 blocks of 64 in four sub-blocks of 16, each with an unsigned E4M3 scale (4 + 32 bytes). In both a block's (or sub-block's) bytes hold element j
 * in the low nibble of byte j and element j + half in the high nibble. Their value: the FP4 element times the scale (exact in Float32).
 * Q2_0, Q1_0 and IQ4_NL are ggml's too (ggml 1.0 and later): Q2_0 blocks of 64 with one Float16 scale d and 2 bits a value (element j in bits
 * 2 (j % 4) of byte j / 4), the value (q - 1) d, q 0..3, so -d, 0, d, 2d: ternary weights (-1, 0, +1) are q 0..2. Q1_0 blocks of 128 with d and
 * one bit a value (bit j % 8 of byte j / 8): +d or -d. IQ4_NL blocks of 32 with d and nibbles laid out as Q4_0's, the value
 * kvalues_iq4nl[q] d (a fixed table of 16 int8).
 * IQ4_XS and IQ3_S are ggml's blocks of 256: IQ4_XS d, 16 bits of high scale bits, 4 bytes of low scale nibbles and 128 bytes of nibbles (136 bytes; 8 sub-blocks of 32
 * with a 6-bit scale, (ls - 32) d kvalues_iq4nl[q]); IQ3_S d, 64 bytes qs, 8 qh, 32 signs and 4 scale bytes (110 bytes; 3-bit magnitudes from a codebook of 512 entries of 4, signs in bits). */
	SK_Q4_0, SK_Q4_1, SK_Q5_0, SK_Q8_0, SK_Q4_K, SK_Q5_K, SK_Q6_K, SK_Q8_1, SK_MXFP4, SK_NVFP4, SK_Q2_0, SK_Q1_0, SK_IQ4_NL, SK_IQ4_XS, SK_IQ3_S,
	SK_DTYPE_COUNT
} sk_dtype;
#define SK_DLPACK_QUANT 0xC0
#define SK_DTYPE_IS_QUANT(t) ((t) >= SK_Q4_0 && (t) <= SK_IQ3_S)

SK_API const char *sk_dtype_name(sk_dtype t);                       /* "float8_e4m3fn" */
SK_API sk_status sk_dtype_from_dlpack(DLDataType d, sk_dtype *out);
SK_API sk_status sk_dtype_to_dlpack(sk_dtype t, DLDataType *out);
SK_API sk_status sk_dtype_promote(sk_dtype a, sk_dtype b, sk_dtype *out);   /* the library's promotion table */

typedef enum sk_dtype_kind { SK_KIND_BOOL, SK_KIND_INT, SK_KIND_UINT, SK_KIND_FLOAT, SK_KIND_COMPLEX } sk_dtype_kind;
typedef struct sk_dtype_info {
	const char *name;                     /* "Float8E4M3FN" */
	const char *value;                    /* "float8_e4m3fn" (= sk_dtype_name) */
	sk_dtype_kind kind;
	uint32_t bits;                        /* of one element */
	uint32_t size;                        /* bytes of one element; 0 for the packed sub-byte formats (int2, int4, uint2, uint4, float6, float4) */
	uint32_t block_elems, block_bytes;    /* the block-quantised formats: elements and bytes of one block (Q4_0: 32, 18); else 0 */
} sk_dtype_info;
/* bytes of n elements of t (a row: the packed formats start every row on a byte, the block formats are whole blocks) */
SK_API uint64_t sk_dtype_bytes(sk_dtype t, int64_t n);
SK_API sk_status sk_dtype_describe(sk_dtype t, sk_dtype_info *out);

/* Element conversion between any two dtypes, the rounding every backend matches: element k is read at src + k * src_stride and
 * written at dst + k * dst_stride (strides in elements; a packed dtype ignores its stride: its elements are consecutive from bit 0 of
 * the pointer). Integers wrap; floats to integers truncate toward zero (out of range and NaN: unspecified); floats round to nearest
 * even in the target format (ml_dtypes' rules); complex to real drops the imaginary part. Cannot fail. */
SK_API void sk_convert(sk_dtype src_dtype, const void *src, int64_t src_stride, sk_dtype dst_dtype, void *dst, int64_t dst_stride, int64_t n);

/* ===================================================================================================================
 * Context: allocator, plugins, caches, profile, hints
 * =================================================================================================================== */

typedef struct sk_context sk_context;

typedef enum sk_hint_level { SK_HINT_INFO, SK_HINT_HINT, SK_HINT_WARNING } sk_hint_level;

/* Called on the thread that made the call producing the hint (never on a backend thread). The binding maps it:
 * PHP: SK_HINT_WARNING → E_WARNING once per call site; SK_HINT_HINT → stderr when it is a terminal. */
typedef void (*sk_hint_fn)(void *user_data, sk_hint_level level, const char *code, const char *message,
                           const char *file, int32_t line);

/* Optional host allocator for libskein's own host allocations. MUST be thread-safe (libskein allocates on backend
 * threads); bindings whose runtime allocator is not thread-safe pass NULL and query sk_memory_stats() instead. */
typedef struct sk_allocator {
	void *(*alloc)(void *user_data, size_t size, size_t alignment);
	void (*free)(void *user_data, void *ptr, size_t size);
	void *user_data;
} sk_allocator;

typedef struct sk_context_options {
	uint32_t struct_size;                 /* sizeof(sk_context_options): lets the struct grow compatibly */
	const sk_allocator *allocator;        /* NULL: libskein's default */
	sk_hint_fn hint;                      /* NULL: hints are dropped, warnings remain readable via sk_last_error */
	void *hint_user_data;
	const char *const *plugin_paths;      /* NULL-terminated; NULL: built-in search path + SKEIN_PLUGIN_PATH */
	const char *cache_dir;                /* compiled modules, optimised sessions, converted weights; NULL: platform cache dir */
	const char *profile_path;             /* device profile; NULL: <cache_dir>/profile.json */
} sk_context_options;

SK_API sk_status sk_context_create(const sk_context_options *options, sk_context **out);
SK_API void sk_context_retain(sk_context *ctx);
SK_API void sk_context_release(sk_context *ctx);
/* Process end: calls every backend's shutdown (devices, drivers and runtimes are released while the process can still do it; a GPU driver's
 * own exit handlers may otherwise run first). Call it once, after the last context is released; libskein is not used afterwards. */
SK_API void sk_shutdown(void);

/* The binding's current source location, used in errors, hints and plan explanations (cheap; per thread). */
SK_API void sk_set_call_site(sk_context *ctx, const char *file, int32_t line);

typedef struct sk_memory_stats {
	uint64_t host_bytes;                  /* host memory libskein holds (excluding mapped files) */
	uint64_t host_peak_bytes;
	uint64_t mapped_bytes;                /* memory-mapped weights and caches */
} sk_memory_stats;
SK_API void sk_memory_stats_get(sk_context *ctx, sk_memory_stats *out);

/* ===================================================================================================================
 * Devices and backends
 * =================================================================================================================== */

typedef struct sk_device_info {
	const char *name;                     /* "cuda:0", "vulkan:1", "cpu", "spark1/cuda:0" (remote) */
	const char *backend;                  /* "ggml", "pjrt", "reference", ... */
	const char *physical_id;              /* PCI bus id or equivalent; equal for two names on one physical device */
	int32_t dlpack_device_type;           /* DLDeviceType, or -1 if DLPack has none */
	int32_t dlpack_device_id;
	uint64_t memory_bytes;                /* usable, from the profile if available */
	bool host_accessible;                 /* unified / mapped memory */
	bool remote;
	const char *kind;                     /* "cpu", "gpu" or "" (not known): what computes there (0.1.0-beta1) */
	uint64_t free_memory_bytes;           /* free now (read at each sk_devices() call); 0: not known (0.1.0-beta1) */
	bool is_default;                      /* (cleanup round 1) the device libskein picks for its backend's work: a GPU (the one with the most free
	                                       * memory, one per card), else the backend's CPU device; at most one a backend. The default project's
	                                       * device, where nothing is named, is the marked one of the best backend */
	bool is_preferred;                    /* (cleanup 9) the one device libskein picks where nothing names a backend or a device (the default project's):
	                                       * the marked device of the best backend; at most one in all; none: only the reference backend runs */
	bool deferred_runs;                   /* (cleanup round 1) its backend defers runs there (SK_DEVICE_DEFERRED_RUNS): a run whose results stay on
	                                       * the device returns once queued, and the next reads them there */
} sk_device_info;

SK_API sk_status sk_devices(sk_context *ctx, const sk_device_info **out, size_t *count);   /* valid until the context changes */
SK_API sk_status sk_backends(sk_context *ctx, const char *const **names, size_t *count);

/* Device profile: measure (quick or thorough) and save; placement reads it. */
typedef enum sk_profile_mode { SK_PROFILE_QUICK, SK_PROFILE_THOROUGH } sk_profile_mode;
SK_API sk_status sk_profile_run(sk_context *ctx, sk_profile_mode mode, const char *path_or_null);   /* not implemented in 0.1 */

/* Moves a tensor between devices named as sk_devices() names them ("cpu" for host memory). The backend that owns the device (or, for
 * a download to "cpu", the backend that owns the source tensor) does the work. The result is a new tensor (handed over). */
SK_API sk_status sk_transfer(sk_context *ctx, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out);
/* Copies the elements of src into the existing tensor dst (same dtype and shape, any device a backend owns, any overlap: as if src were
 * read first). */
SK_API sk_status sk_copy(sk_context *ctx, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src);

/* A function a plugin exports for its own, backend-specific API (an AOT compiler, a model loader): dlsym() on the plugin that
 * registered `backend`, or, when no backend of that name is registered, on any loaded plugin that exports the symbol (a plugin
 * whose runtime library is missing registers no backend but can still say why). NULL with SK_E_UNSUPPORTED when there is none.
 * The plugin documents its symbols in its own header. */
SK_API sk_status sk_plugin_symbol(sk_context *ctx, const char *backend, const char *symbol, void **out);

/* ===================================================================================================================
 * Expressions
 * =================================================================================================================== */

typedef struct sk_expr sk_expr;
typedef int32_t sk_op_id;                 /* valid within ONE context only: bindings resolve names with sk_op_lookup
                                             and cache the ids per context; never assume numeric ids are global */

typedef enum sk_effect {
	SK_EFFECT_PURE = 0,                   /* may be deduplicated, reordered, cached, sent to nodes */
	SK_EFFECT_RANDOM,                     /* depends on a seed/state; equal only with equal seeds */
	SK_EFFECT_CALLBACK,                   /* host code; never merged, never leaves the host process */
	SK_EFFECT_STATEFUL                    /* observable state; ordered */
} sk_effect;

/* A dimension: known (value >= 0) or symbolic (value < 0, name optional). As an argument (an attribute of kind SK_ATTR_DIMS),
 * symbol may be a 0-d integer expression whose value is the dimension at run time (a dynamic dimension); in the attributes that
 * sk_expr_attr() returns it is that operand (borrowed). In sk_expr_get_info() dims symbol is always NULL: sk_expr_dim() makes the 0-d
 * Int64 expression of a dimension (a symbol cached in the expression would be a reference cycle). */
/* The errors that only the values of a run reveal in integer arithmetic, worded as PHP's (and ext-buffers'): a run fails with SK_E_VALUE and
 * exactly this message, which bindings may map to their own error classes (PHP: ValueError, DivisionByZeroError, ArithmeticError). */
#define SK_MSG_NEGATIVE_POWER "Negative exponent in an integer power; convert() to a float dtype first"
#define SK_MSG_MODULO_BY_ZERO "Modulo by zero"
#define SK_MSG_NEGATIVE_SHIFT "Bit shift by negative number"

#define SK_MAX_NDIM 8   /* the most dimensions a tensor of libskein has */

typedef struct sk_dim {
	int64_t value;
	sk_expr *symbol;                      /* borrowed; NULL when known */
	const char *name;                     /* "batch", "total_sequence_length", or NULL */
} sk_dim;

/* An operand: an expression, a tensor (becomes a constant; captured by reference) or a weak scalar. */
typedef enum sk_operand_kind { SK_OPERAND_EXPR, SK_OPERAND_TENSOR, SK_OPERAND_INT, SK_OPERAND_FLOAT, SK_OPERAND_BOOL } sk_operand_kind;
typedef struct sk_operand {
	sk_operand_kind kind;
	union {
		sk_expr *expr;
		DLManagedTensorVersioned *tensor; /* retained by the expression via its deleter contract (see sk_constant) */
		int64_t i;
		double f;
		bool b;
	} u;
} sk_operand;

/* cross_entropy()'s ignore_index when no target is ignored (its default) */
#define SK_NO_IGNORE_INDEX INT64_MIN

/* An attribute: the non-tensor arguments of an operation, typed. */
typedef enum sk_attr_kind {
	SK_ATTR_INT, SK_ATTR_FLOAT, SK_ATTR_BOOL, SK_ATTR_STRING, SK_ATTR_DTYPE,
	SK_ATTR_INTS, SK_ATTR_DIMS,               /* DIMS: shapes that may contain symbolic dimensions */
	SK_ATTR_BYTES                             /* opaque bytes (e.g. the NodeProto of an ONNX operator) */
} sk_attr_kind;
/* The precision of Float32 products (PyTorch's torch.set_float32_matmul_precision levels): matmul's attribute `precision`, the attribute
 * `precision` of the named operations that contain products (attention, attention_kv, gated_delta_rule, matmul_nbits, attention_grad), the
 * project's setting matmul_precision for the recipe (sk_project_add, sk_project_set_setting); otherwise what prefer implies (SK_MATMUL_PRECISION_DEFAULT under speed). Only products of two
 * Float32 operands are concerned (other dtypes have one meaning). The tolerances (relative to S = sum_k |a_ik b_kj|, the summands' magnitudes):
 *   HIGHEST  Float32 products and accumulation: |error| <= K 2^-24 S
 *   HIGH     at least TF32 (inputs rounded to 10 mantissa bits, or BFloat16x3), Float32 accumulation: |error| <= (2^-10 + K 2^-24) S
 *   MEDIUM   inputs rounded to BFloat16, Float32 accumulation: |error| <= (2^-8 + 2^-17 + K 2^-24) S
 * A backend runs a product only at a level whose tolerance it meets: an implementation of HIGHEST satisfies all three. A named operation's
 * contract (op_schema) is stated at HIGHEST; at a lower level the tolerance of its Float32 products adds to it (gated_delta_rule's or matmul_nbits'
 * Float32 results at HIGH: 1e-4 .. 1e-3 of the largest on XLA). */
typedef enum sk_precision { SK_PRECISION_DEFAULT = 0, SK_PRECISION_MEDIUM = 1, SK_PRECISION_HIGH = 2, SK_PRECISION_HIGHEST = 3 } sk_precision;
#define SK_MATMUL_PRECISION_DEFAULT SK_PRECISION_MEDIUM   /* the level of the default, prefer SPEED (round 27: measured within PyTorch's bfloat16-autocast deviation) */
SK_API const char *sk_precision_name(sk_precision p);           /* "medium", "high", "highest"; "default" for 0 */
SK_API sk_status sk_precision_parse(const char *name, sk_precision *out);   /* the inverse (also "default") */

/* What a graph's settings prefer (a project's, a recipe's: the policy key `prefer`): a soft choice among defined meanings, resolved
 * per backend and device; its resolution may change in later versions as faster methods with stated contracts appear, so the RESOLVED settings are
 * recorded (sk_graph_stats: "policy") and can be pinned (policy keys matmul_precision, deterministic, fused_kernels).
 *   SPEED     matmul precision 'medium', fused kernels with a tolerance contract allowed (cuDNN's fused attention), not deterministic
 *   BALANCE   'high', fused kernels allowed, not deterministic
 *   ACCURACY  'highest', no fused kernels, deterministic (run to run identical results where a backend can promise it) */
typedef enum sk_prefer { SK_PREFER_UNSET = 0, SK_PREFER_SPEED = 1, SK_PREFER_BALANCE = 2, SK_PREFER_ACCURACY = 3 } sk_prefer;
#define SK_PREFER_DEFAULT SK_PREFER_SPEED   /* the one place the default is chosen */
SK_API const char *sk_prefer_name(sk_prefer p);             /* "speed", "balance", "accuracy"; "default" for 0 */
SK_API sk_status sk_prefer_parse(const char *name, sk_prefer *out);
/* (cleanup round 1) the numerics ("exact", "llama.cpp", "mixed") a graph whose setting numerics is `numerics` ("exact", "llama.cpp", "mixed",
 * "auto") runs with on target ("backend:device") under prefer (NULL or "": the default): libskein's resolution per device. *out is static */
SK_API sk_status sk_numerics_resolved(const char *numerics, const char *prefer, const char *target, const char **out);

typedef struct sk_attr {
	const char *name;
	sk_attr_kind kind;
	union {
		int64_t i; double f; bool b; const char *s; sk_dtype dtype;
		struct { const int64_t *data; size_t count; } ints;
		struct { const sk_dim *data; size_t count; } dims;
		struct { const void *data; size_t size; } bytes;
	} u;
} sk_attr;

/* Placeholders. ndim < 0: unknown rank. dims may be NULL when ndim <= 0. */
SK_API sk_status sk_input(sk_context *ctx, const char *name, sk_dtype dtype, int32_t ndim, const sk_dim *dims, sk_expr **out);

/* A tensor as a constant expression (pseudo-op "tensor"). On success the expression owns the tensor (its deleter runs when the
 * expression is released); on failure the caller still does. Read-only tensors may be folded, uploaded once and cached; writable
 * ones are re-read on every run. */
SK_API sk_status sk_constant(sk_context *ctx, DLManagedTensorVersioned *tensor, sk_expr **out);
/* The same for a tensor whose bytes are a mapped file: `path` and the offset of the tensor's first byte in it. A backend may then hand
 * the file to its runtime instead of the memory. */
SK_API sk_status sk_constant_file(sk_context *ctx, DLManagedTensorVersioned *tensor, const char *path, uint64_t offset, sk_expr **out);

SK_API sk_status sk_op_lookup(sk_context *ctx, const char *name, sk_op_id *out);   /* "matmul", "attention", "topk" */

/* Apply an operation. Most operations have one output; some (topk) have several: out has room for `nout` and
 * receives exactly the operation's output count (query it with sk_op_describe). Inference runs immediately:
 * dtype/shape errors are reported here, with the call site. Operands of kind SK_OPERAND_TENSOR are wrapped as sk_constant()
 * would (and owned on success); scalars are weak (they take the dtype of the other operands). The attributes of each operation
 * are listed by sk_op_describe(); dynamic dimensions are SK_ATTR_DIMS entries with a symbol. */
SK_API sk_status sk_apply(sk_context *ctx, sk_op_id op, const sk_operand *operands, size_t noperands,
                          const sk_attr *attrs, size_t nattrs, sk_expr **out, size_t nout);

SK_API void sk_expr_retain(sk_expr *e);
SK_API void sk_expr_release(sk_expr *e);
/* One pointer a binding may keep in each expression (e.g. its own object for the node, so that identity is kept without a lookup
 * table). libskein never touches it; it is not part of the structure. NULL until set. */
SK_API void sk_expr_set_binding_data(sk_expr *e, void *data);
SK_API void *sk_expr_binding_data(const sk_expr *e);

typedef struct sk_expr_info {
	sk_op_id op;                          /* includes the pseudo-ops "input", "constant" (a scalar), "tensor" (sk_constant), "dim",
	                                         "external" and "external_output" (sk_external) */
	const char *op_name;
	const char *name;                     /* inputs and external nodes: their name; others NULL */
	sk_dtype dtype;                       /* SK_DTYPE_UNKNOWN for an untyped placeholder */
	int32_t ndim;                         /* -1 unknown rank */
	const sk_dim *dims;                   /* ndim entries; valid while the expression lives */
	size_t noperands;
	size_t nattrs;
	sk_effect effect;
	uint64_t structural_hash;             /* equal structure ⇒ equal hash (hash-consing, plan caches) */
	bool decomposable;                    /* a named operation, or an external node with a decomposition (an ONNX node of an imported model) */
	const DLManagedTensorVersioned *tensor;   /* "tensor": the tensor (borrowed) */
} sk_expr_info;

SK_API sk_status sk_expr_get_info(const sk_expr *e, sk_expr_info *out);
SK_API sk_status sk_expr_operand(const sk_expr *e, size_t index, sk_operand *out);       /* borrowed; always SK_OPERAND_EXPR */
SK_API sk_status sk_expr_attr(const sk_expr *e, size_t index, sk_attr *out);           /* borrowed */

/* Substitute placeholders by name (values: expressions, tensors or scalars). Returns a new expression. */
typedef struct sk_binding { const char *name; sk_operand value; } sk_binding;
SK_API sk_status sk_expr_with_inputs(const sk_expr *e, const sk_binding *bindings, size_t n, sk_expr **out);
/* Dimension `axis` of e as a 0-d Int64 expression (pseudo-op "dim"): a new expression. */
SK_API sk_status sk_expr_dim(const sk_expr *e, int32_t axis, sk_expr **out);
/* A scalar as a node of its own (pseudo-op "constant", weak like a scalar operand of sk_apply): v of kind SK_OPERAND_INT, _FLOAT or _BOOL. */
SK_API sk_status sk_expr_scalar(sk_context *ctx, const sk_operand *v, sk_expr **out);
/* The same operation and attributes over other operands (n of them, as many as e has): a new expression, inferred again. A "result" expression
 * stands for its node: the node is rebuilt and the result of the same index returned. A leaf (no operands) is returned itself. */
SK_API sk_status sk_expr_with_operands(const sk_expr *e, sk_expr *const *operands, size_t n, sk_expr **out);
/* The results of the node e stands for (a "result" expression stands for its node; any other expression is its one result): their number, and
 * result k (e itself when it is that result, else a new "result" expression of the node). */
SK_API sk_status sk_expr_results(const sk_expr *e, size_t *n);
SK_API sk_status sk_expr_result(const sk_expr *e, size_t k, sk_expr **out);
/* A label: a name of the value for debugging (Skein\tap(): taps, sk_graph_eager's callback, the NaN finder's module names). It is metadata: not part of
 * the structure (plans do not differ by it), kept where a substitution rebuilds the node. NULL clears it. */
SK_API sk_status sk_expr_set_label(sk_expr *e, const char *label);
SK_API const char *sk_expr_label(const sk_expr *e);   /* NULL: none */

/* ---- host callbacks: run binding code on real data inside a graph ----
 * fn runs on the thread that runs the graph (sk_run, sk_run_sync: the binding's), between the parts of the graph. Inputs are read-only host tensors
 * (borrowed for the call); the callback returns its outputs as DLPack tensors (handed over). Never sent to a node. */
typedef sk_status (*sk_callback_fn)(void *user_data, const DLManagedTensorVersioned *const *inputs, size_t ninputs,
                                    DLManagedTensorVersioned **outputs, size_t noutputs);
typedef struct sk_callback_def {
	sk_callback_fn fn;
	void *user_data;
	void (*free_user_data)(void *user_data);   /* called when the last node using it is released */
	size_t noutputs;
	const sk_dtype *output_dtypes;              /* noutputs entries; SK_DTYPE_UNKNOWN = same as the first operand */
	const int32_t *output_ndims;                /* noutputs entries; -1 = same as the first operand */
	const sk_dim *const *output_dims;
} sk_callback_def;
SK_API sk_status sk_callback(sk_context *ctx, const sk_callback_def *def, const sk_operand *operands, size_t n,
                             sk_expr **out, size_t nout);   /* its results: RESULT expressions (out[0 .. noutputs)); the graph runs in parts around it (control.cpp); gradients stop at it */

/* ===================================================================================================================
 * Operation registry (the schema that bindings are generated from; also queryable at run time)
 * =================================================================================================================== */

typedef enum sk_op_kind { SK_OP_PRIMITIVE, SK_OP_NAMED, SK_OP_PSEUDO } sk_op_kind;   /* SK_OP_NAMED: defined by its decomposition into primitives */

typedef struct sk_param_schema {
	const char *name;
	const char *doc;
	bool optional;
	bool variadic;                        /* e.g. concat's list of tensors */
	const char *dtype_constraint;         /* e.g. "float|complex", "integer", "any" */
	int32_t min_rank, max_rank;           /* -1 = unconstrained */
} sk_param_schema;

typedef struct sk_attr_schema {
	const char *name;
	const char *doc;
	sk_attr_kind kind;
	bool has_default;
	sk_attr default_value;
} sk_attr_schema;

typedef struct sk_op_schema {
	sk_op_id id;
	const char *name;                     /* "attention" */
	const char *doc;                      /* summary + examples (Markdown) */
	sk_op_kind kind;
	sk_effect effect;
	size_t noperands; const sk_param_schema *operands;
	size_t nattrs;    const sk_attr_schema *attrs;
	size_t noutputs;  const char *const *output_names;
	const char *numerical_contract;       /* "exact" or tolerances per dtype class, machine-readable (see docs) */
	bool deterministic;
	const char *onnx;                     /* mapping summary, e.g. "MatMul" or "function: com.example.Attention" */
	const char *stablehlo;
	const char *since;                    /* library version that added it */
} sk_op_schema;

SK_API sk_status sk_op_count(sk_context *ctx, size_t *out);
/* the gradient of y (floating point) with respect to each of wrt[0 .. n): new expressions over the same inputs and tensors (reverse mode; the
 * named operations through their decompositions). seed: the gradient of y itself (NULL: ones). A value y does not depend on gets zeros;
 * integer and Bool values, indices and frozen block-quantised weights pass no gradient (sk_op_gradient() says each operation's rule). */
SK_API sk_status sk_grad(sk_context *ctx, sk_expr *y, sk_expr *seed, sk_expr *const *wrt, size_t n, sk_expr **out);
SK_API const char *sk_op_gradient(sk_context *ctx, sk_op_id op);
/* A loop (a scan, JAX's lax.scan): body_outputs is one iteration as expressions of its own inputs carry_params (ncarry) and x_params (nxs, one row
 * of each stacked tensor); its first ncarry outputs are the next carries, the rest are stacked over the iterations. init: the first carries
 * (the types of carry_params), xs: tensors of [length, ...] (row i the value of x_params at iteration i). Other inputs, tensors and values the
 * body reads that do not change from one iteration to the next become operands of the loop. out: the final carries, then the stacked results
 * ([length, ...]). flags: SK_SCAN_REVERSE (iterations length-1 .. 0), SK_SCAN_CHECKPOINT (activation checkpointing: grad() keeps only the carries
 * of each iteration and computes the rest of it again in the backward loop). Its meaning is its unrolling (the decomposition); a backend that claims it runs one
 * loop (XLA: stablehlo.while), so the iteration compiles once. grad() of it is a reverse scan over the values the forward loop keeps per
 * iteration (those that depend on the carries; the rest are computed again from the rows). */
SK_API sk_status sk_scan(sk_context *ctx, sk_expr *const *body_outputs, size_t nbody_outputs, sk_expr *const *carry_params, size_t ncarry,
	sk_expr *const *x_params, size_t nxs, sk_expr *const *init, sk_expr *const *xs, int64_t length, uint32_t flags, sk_expr **out);
/* A loop while a predicate holds (JAX's lax.while_loop): cond_output is a 0-d Bool of the carries, body_outputs the next carries (the types of
 * carry_params), both expressions of the Inputs carry_params (ncarry) and of values from outside (inputs, tensors, what is computed from them:
 * they become operands of the loop). init: the first carries. out: the final carries. max_trips > 0: the loop also stops after that many
 * iterations, and grad() of it is a while_loop that runs the iterations backwards: the loop keeps its carries per iteration (max_trips x their size;
 * only when the gradient is computed) and the backward loop computes the body again from them. 0: no iteration (out = init). -1: unbounded; grad()
 * of it is an error. A backend that claims it compiles it (pjrt: stablehlo.while); elsewhere libskein runs the graph in parts and drives the loop,
 * reading the predicate between the parts (one small read per iteration). */
SK_API sk_status sk_while_loop(sk_context *ctx, sk_expr *cond_output, sk_expr *const *body_outputs, sk_expr *const *carry_params, size_t ncarry,
	sk_expr *const *init, int64_t max_trips, sk_expr **out);
/* One of two branches (JAX's lax.cond): pred a 0-d Bool; true_outputs and false_outputs (nout each, the same types) expressions of the Inputs
 * params (nparams) and of values from outside; operands the values of params. Only the chosen branch runs. out: nout results. grad() of it is a
 * cond of the branches' gradients. */
SK_API sk_status sk_cond(sk_context *ctx, sk_expr *pred, sk_expr *const *true_outputs, sk_expr *const *false_outputs, size_t nout,
	sk_expr *const *params, size_t nparams, sk_expr *const *operands, sk_expr **out);
/* A function with a gradient of its own (JAX's custom_vjp): outputs (nout) are expressions of the Inputs params (nparams) and of values from
 * outside; its value at operands is theirs. cotangents: nout Inputs standing for the gradients of the outputs (the outputs' types; Float32 for a
 * result that is not floating point); grads: per parameter its gradient (NULL: none) as an expression of params, outputs and cotangents. grad()
 * uses grads instead of differentiating outputs; values read from outside get no gradient through it. out: nout results. */
SK_API sk_status sk_custom_vjp(sk_context *ctx, sk_expr *const *outputs, size_t nout, sk_expr *const *params, size_t nparams,
	sk_expr *const *cotangents, sk_expr *const *grads, sk_expr *const *operands, sk_expr **out);
#define SK_SCAN_REVERSE 1u
#define SK_SCAN_CHECKPOINT 2u   /* the gradient contract of an operation, static text */
SK_API sk_status sk_op_describe(sk_context *ctx, sk_op_id op, const sk_op_schema **out);   /* valid for the context's life */


/* An external node: an opaque operation with declared output types (pseudo-op "external"; its outputs are "result" expressions), such as
 * a compiled module or a whole model of a backend's own format. Only a backend that claims it (sk_backend.claims, from its name and
 * attributes) can run it. `key` identifies the behaviour (equal keys and attributes: shared plans; NULL: the name). Everything is copied
 * except user_data, freed with free_user_data when the last node is released. */
typedef struct sk_external_def {
	uint32_t struct_size;
	const char *name;
	const char *key;
	const sk_attr *attrs; size_t nattrs;  /* the attributes a backend reads to run it (and introspection shows) */
	size_t noutputs;
	const sk_dtype *output_dtypes;        /* noutputs entries */
	const int32_t *output_ndims;          /* noutputs entries; -1 unknown rank */
	const int64_t *const *output_dims;    /* noutputs arrays of output_ndims[k] entries, -1 for an unknown dimension */
	void *user_data;
	void (*free_user_data)(void *user_data);
} sk_external_def;
SK_API sk_status sk_external(sk_context *ctx, const sk_external_def *def, const sk_operand *operands, size_t n, sk_expr **out, size_t nout);

/* ===================================================================================================================
 * Graphs
 * =================================================================================================================== */

typedef struct sk_graph sk_graph;

typedef struct sk_named_expr { const char *name; sk_expr *expr; } sk_named_expr;

/* Inputs are discovered by walking the outputs (deterministic order) unless `inputs` lists them explicitly. Two
 * distinct inputs with one name are an error. Outputs may be constants (a weights file is a graph without inputs). */
SK_API sk_status sk_graph_create(sk_context *ctx, const sk_named_expr *outputs, size_t noutputs,
                                 sk_expr *const *inputs, size_t ninputs, sk_graph **out);
SK_API void sk_graph_retain(sk_graph *g);
SK_API void sk_graph_release(sk_graph *g);

SK_API sk_status sk_graph_inputs(const sk_graph *g, const sk_named_expr **out, size_t *count);    /* borrowed */
SK_API sk_status sk_graph_outputs(const sk_graph *g, const sk_named_expr **out, size_t *count);   /* borrowed */
SK_API sk_status sk_graph_metadata(const sk_graph *g, const char *const **kv, size_t *count);      /* "key=value" */
/* A copy with metadata ("key=value", replacing keys it has): a description of the graph (a model's numerics ...), not part of its plans; shown by
 * sk_graph_stats() and sk_graph_placement() ("metadata") */
SK_API sk_status sk_graph_with_metadata(const sk_graph *g, const char *const *kv, size_t n, sk_graph **out);

/* A model used as a function inside another graph: like with_inputs, but keeps a call boundary (the unit of
 * residency, result caching and explanations). */
SK_API sk_status sk_graph_call(const sk_graph *g, const sk_binding *inputs, size_t ninputs, sk_named_expr **outputs, size_t *noutputs);   /* not implemented in 0.1 */

SK_API sk_status sk_graph_with_inputs(const sk_graph *g, const sk_binding *bindings, size_t n, sk_graph **out);

/* Bounds on named symbolic dimensions: min/typical/max (typical guides optimisation, max sizes memory). */
typedef struct sk_dim_bound { const char *name; int64_t min, typical, max; } sk_dim_bound;
SK_API sk_status sk_graph_with_dimensions(const sk_graph *g, const sk_dim_bound *bounds, size_t n, sk_graph **out);

/* Execution target selection. devices: "name" or "name=20G" (memory cap); placement: "auto" | "pipeline" |
 * "replicate" | "adaptive"; options: backend-specific "key=value" where the value is JSON (a string, number, bool, array or
 * object; a bare word is taken as a string). All optional. Plans are cached per backend and options. */
typedef struct sk_backend_spec {
	uint32_t struct_size;
	const char *backend;                  /* NULL: automatic (input devices, then default, then the backends' order) */
	const char *const *devices; size_t ndevices;
	const char *placement;
	const char *const *options; size_t noptions;
} sk_backend_spec;
SK_API sk_status sk_graph_with_backend(const sk_graph *g, const sk_backend_spec *spec, sk_graph **out);
/* A copy of the graph with policy keys ("key=value", as a context's options: prefer, matmul_precision, deterministic, fused_kernels,
 * require_kernels) that replace its own; the backend and its options stay. A key not set here or in the graph comes from what prefer implies. The resolved policy of each plan: sk_graph_stats(), "policy". */
SK_API sk_status sk_graph_with_policy(const sk_graph *g, const char *const *kv, size_t n, sk_graph **out);
/* The graph's shared settings, changed in place: whoever holds the graph configures it, and every call on it (concurrent calls of several threads
 * or fibers included) runs under the same settings. A change applies from the next batch: runs in flight finish under the old settings; one that
 * needs another plan (a matmul precision) compiles it at its next run. Keys "key=value": batching ('dynamic' | 'off'), max_batch (rows per
 * coalesced run), max_batch_tokens (tokens per run, 0 no cap), prefer, matmul_precision, deterministic, fused_kernels; and per pipeline stage
 * "stage.<index or device>.max_batch" / ".max_batch_tokens" (a stage's own limits; the plain keys apply to every stage). An empty value (or
 * "default") unsets a key. They win over the graph's options (sk_graph_with_backend). A graph derived from this one starts with
 * a copy of its settings. sk_graph_config_json: the resolved settings as JSON {"prefer", "matmul_precision", "deterministic", "fused_kernels",
 * "batching", "max_batch", "max_batch_tokens", "stages": {selector: {key: value}}}; handed over, sk_free_string. */
SK_API sk_status sk_graph_config(sk_graph *g, const char *const *kv, size_t n);
SK_API sk_status sk_graph_config_json(sk_graph *g, char **json_out);

/* The plan before running, as JSON: a diagnostic and introspection document, not something to manipulate.
 * Top level: {"schema_version": N, "devices": [...], "chunks": [...], "transfers": [...], "estimates": {...},
 * "alternatives": [...], "changes": [...]} — chunk → (backend, device), memory per device, transfers, rejected
 * alternatives with reasons, adaptive changes with reasons. "schema_version" is independent of SKEIN_ABI_VERSION and
 * documented with a JSON Schema; every quantity states its provenance explicitly ("estimated" | "measured" |
 * "profile"), never left to inference. Handed over; free with sk_free_string. */
SK_API sk_status sk_graph_plan(sk_graph *g, char **json_out);   /* not implemented in 0.1 */
SK_API void sk_free_string(char *s);

/* Placement: a graph whose backend spec lists devices (spec->devices, or the option "devices": a list of targets, or a map of targets
 * to memory caps; a target is "<backend>:<device>", or a device of spec->backend) runs as stages, each on its target. A cap is the device memory
 * the placement may take in total: what the device holds for its backend (its fixed part, a CUDA context, and its temporaries: the backend's
 * measures, sk_backend.device_memory; none where it cannot say) comes out of it. A run's plan takes at most what is free on the device when it is
 * made and what its own earlier stages there give back. A state that a run writes into the memory it
 * read it from (a key/value cache given as the output of itself) is updated in place on its stage's device: keep it there (the "inputs" of the
 * plan say where each input is read), and a one-stage plan runs as its backend runs (in-place caches, CUDA graphs). Options:
 * "placement" (auto | pipeline | single | replicate), "dimensions" (name => [min, opt, max]), "pins" (operation => target),
 * "profile" (the device profile, else the file: SKEIN_PROFILE, empty or "none" for none), "workload" (a list of {dimension: size,
 * "weight": w}), "simulate" (targets that do not exist: name => {"kind", "memory", "backend", ...}; planning only).
 * sk_graph_placement: the plan for these inputs (they decide the unknown dimensions when there are no bounds; any may be missing) as
 * JSON {"stages": [{"backend", "device", "target", "first_step", "operations", "weights", "state", "activations", "passed_on",
 * "workspace", "available", "available_now", "seconds", "host_in_place", "op_counts", "temporaries", "fixed"}], "inputs": {name: {"stage", "backend", "device"}}, "seconds",
 * "measured_profile", "extent", "handover": {"runs", "transfers_per_run", "bytes_per_run", "ms_per_run", "run_ms", "host_device_bytes_per_run"},
 * "report"}. Weights include constants converted when loading (a cast of weights counts in its new dtype, not as an activation).
 * "temporaries" and "fixed" (cleanup 3): what the stage's device holds besides the plans' buffers as its backend says it of the compiled stage
 * (sk_plan_memory): the device's temporaries (pools, libraries' workspaces, kernels' scratch; shared by its plans) and the backend's fixed part
 * (a CUDA context; once a device); null: not known, or not compiled.
 * Two figures of a stage's room, for two uses:
 * - "available", for planning: what the plan was made against. A report or an estimate is planned against the device's memory, so it is the
 *   same whatever other processes hold at that instant; once the graph runs, the report is of the plan it runs and this is that plan's room.
 * - "available_now" (cleanup), for sizing a live run: what a run's plan made now would have there, within the same cap: what is free on the
 *   device now and what this placement's own stages hold there, less the backend's fixed part and temporaries (where the backend does not say
 *   what is free: "available"). Size what runs next by it (skein-std's Generator::sizing(): its pools and a run's tokens), never by "available".
 * A placement that does not fit fails with SK_E_DOES_NOT_FIT, the breakdown in sk_error.detail. Handed over; sk_free_string. */
SK_API sk_status sk_graph_placement(sk_graph *g, const sk_binding *inputs, size_t ninputs, char **json_out);
/* sk_graph_placement_into: the plan of a run that writes the outputs named by `into` (tensor bindings) into those tensors, as sk_run with
 * destinations would: a destination that is the memory of an input (a training step's new weights and optimizer state) counts as that input's
 * memory, not as state of its own, before any run has shown it (widen round 15). ninto 0: sk_graph_placement. */
SK_API sk_status sk_graph_placement_into(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_binding *into, size_t ninto, char **json_out);
/* The plans the graph has compiled (a plan per set of outputs computed, per input shape signature for backends with static shapes), as JSON
 * {"plans": [{"backend", "outputs", "operations", "compile_ms" (the backend's compile()), "plan_cache_hits" (later builds that found the plan),
 * "runs", "ms_per_run" (synchronous runs), "bounded" (true: one plan for every count of its free dimension, compiler 4), "backend_info" (the backend's own: sk_backend.plan_info; a placed plan: "stage_info", the list of its stages' own)}]}. Handed over; sk_free_string. */
SK_API sk_status sk_graph_stats(sk_graph *g, char **json_out);
/* (round 104) A caller of the graph's dynamic batching makes no more calls (its sequence ended): the batcher stops expecting it back at once.
 * A graph on one device waits for the callers of its passes to come back with their next calls (decode), and gives up a caller that does not
 * only far past its due time (a failure guard: about 10 to 60 ms), so a caller that leaves without saying so holds the others that long,
 * once. Called after the caller's last call returned (or before: the next caller's results taken are not expected back). A graph that is
 * not batched: nothing. */
SK_API sk_status sk_graph_batch_leave(sk_graph *g);
/* (round 99) The graph's plans as recorded: what a deterministic graph planned, fixed for good, which the policy key "plan" replays (the
 * project setting "plan", PHP Project::replay()). JSON {"fingerprint" (a hash of all that follows but the profiles: the same plan on the same
 * hardware and builds gives the same one, in any process), "deterministic", "skein": {"version", "build"}, "plugins": {name: build} (builds:
 * the shared objects' contents hashed), "batching": {"batching", "max_batch", "max_batch_tokens"} (the batcher's policy: under deterministic
 * calls may still coalesce, and the composition of a batch is an input), "plans": [{"key" (the program's structure and shapes, hashed),
 * "backend", "device": {"target", "physical", "memory"} | null, "policy", "options" (sorted: autoTune's kernel choices among them), "caps"
 * (a project's budgets), "placement": {"stages": [{"target", "steps": "0-11,14"}], "devices": [...]} | null, "info" (the backend's plan_info
 * without its counters: the kernels in effect), "profile" (per target the speeds the placement used)}]}. A placed plan is recorded once it
 * has run (it is placed at its first run). Handed over; sk_free_string. */
SK_API sk_status sk_graph_plan_json(sk_graph *g, char **json_out);
/* The labels of a graph's values (sk_expr_set_label), each once, in topological order: a JSON array of names. find_label: the value labelled so
 * (borrowed; NULL if none). */
SK_API sk_status sk_graph_labels(const sk_graph *g, char **json_out);
SK_API sk_status sk_graph_find_label(const sk_graph *g, const char *label, sk_expr **out);

/* Eager execution (debugging): every value of the graph computed in turn, one operation at a time, on a backend (each operation a graph of its own,
 * operands bound to the values before it): the same meaning as the compiled graph, every intermediate available. on_value, if set, sees each
 * operation's value as it is computed (node, its label or NULL, the tensor: borrowed for the call); a nonzero return stops the run
 * (SK_E_CANCELLED). The results are the graph's outputs (outputs/noutputs as in sk_run_options; none: all). */
typedef int (*sk_value_fn)(void *user, const sk_expr *node, const char *label, const DLManagedTensorVersioned *value);
typedef struct sk_eager_options {
	uint32_t struct_size;
	const sk_backend_spec *backend;                 /* NULL: the reference backend */
	const char *const *outputs; size_t noutputs;
	sk_value_fn on_value; void *user;
} sk_eager_options;
SK_API sk_status sk_graph_eager(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_eager_options *opts, DLManagedTensorVersioned **results, size_t nresults);
/* The NaN/Inf finder: computes the graph eagerly (opts->backend; NULL: the reference) and stops at the first operation whose value is not finite
 * while its operands are: a JSON report {"found": bool, "op", "label", "module" (the nearest label downstream: the model's name of the place),
 * "operands": [{"op", "label", "dtype", "shape", "min", "max", "nonfinite"}], "value": {...}, "operations": computed}. */
/* Eager values of expressions (Skein\eager()): e's value computed now from its operands' (computed in turn, kept on each node for `generation`: a
 * new generation, new input values, computes them again), inputs bound by name. *value is borrowed: valid while e lives and the generation is
 * current. An input without a binding: SK_E_VALUE. */
SK_API sk_status sk_expr_eager(sk_expr *e, const sk_binding *inputs, size_t ninputs, const sk_backend_spec *backend, uint64_t generation, const DLManagedTensorVersioned **value);
SK_API sk_status sk_graph_find_nonfinite(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_eager_options *opts, char **json_out);
/* The identity of the devices of all loaded backends and of the drivers (the kernel release, NVIDIA's module version): a device profile carries
 * it, and is stale when it differs. sk_free_string. */
SK_API sk_status sk_devices_fingerprint(sk_context *ctx, char **out);

/* ONNX import/export (the importer lives in libskein). */
/* An ONNX model as a graph of expressions: primitives, external nodes that carry an ONNX node with its decomposition into primitives
 * (LayerNormalization, RotaryEmbedding, GroupQueryAttention ...: a backend may claim them, the others run the decomposition) and
 * opaque external nodes (no backend runs them) for operators without a mapping. Constant subgraphs are computed
 * once at import (fold); initializers of 4 KiB or more stay views of the mapped model or external data files (sk_constant_file).
 * spec: NULL, or options for the importer, "fold=false" and "kv_cache=\"shared\"" (GroupQueryAttention with one key/value buffer
 * for past and present), and when spec->backend is set the graph is returned with that backend and the remaining options. */
SK_API sk_status sk_onnx_load(sk_context *ctx, const char *path, const sk_backend_spec *spec_or_null, sk_graph **out);
/* The program of a graph as an ONNX model file (opset 21; libskein's writer, no plugin needed): named operations and nodes with a decomposition are
 * written as the ONNX operators they are or as their decompositions; large constants go to <path>.data. */
SK_API sk_status sk_onnx_save(const sk_graph *g, const char *path);

/* Tensor and model files (no other library needed).
 * sk_load: path is
 *  - an .npy file (one output, named by the file's name without .npy), an .npz archive (an output per member; stored or deflated members);
 *  - a .safetensors file, a model.safetensors.index.json (the shards it names), or a directory with model.safetensors, the index, or *.safetensors;
 *  - a directory that sk_save wrote a graph into (config.json with a section "skein"): that graph, rebuilt node by node (its weights mapped from its
 *    safetensors), with its metadata, dimension bounds and settings (sk_graph_config). Option graph=false loads only its weights.
 * Weights are the outputs of a graph without inputs; tensors that need no conversion are views of the mapped file. The quantised layouts of a
 * safetensors checkpoint become one tensor under the dense name ("<layer>.weight", [out, in]; MXFP4 "<name>_blocks" as "<name>"): AWQ and GPTQ
 * (qweight, qzeros, scales, g_idx), compressed-tensors (pack-quantized, int-quantized, float-quantized, nvfp4- and mxfp4-pack-quantized), FP8 with
 * scales per tensor, channel or block (weight_scale_inv), MXFP4 (gpt-oss), NVFP4 (ModelOpt), MLX (scales, biases). Where a block format of libskein
 * holds the values they are converted to it (4-bit with a zero point of 8: Q4_0, exact; 4-bit with zero points or MLX biases: Q4_1, exact but for
 * the Float16 rounding of the scale and offset; 8-bit symmetric: Q8_0; MXFP4: SK_MXFP4 and NVFP4: SK_NVFP4, exact (NVFP4's global scale a
 * multiplication after)); otherwise the tensor is an expression over the packed constants that is the layout's dequantisation (Float32).
 * Options ("key=value", JSON values): names=[...] (only these), convert=false (always the dequantisation expressions, exact in Float32).
 * sk_tensors_info: the tensors of a file or checkpoint without reading their data, as JSON {"format", "path", "metadata": {file: {key: value}},
 * "tensors": {name: {"layout", "shape", "dtype" (dense: the stored dtype), "file", "offset", "length", "compressed", "mapped" (dense), "parts",
 * "bits", "group_size" (a quantised layout)}}}. Handed over; sk_free_string. */
SK_API sk_status sk_load(sk_context *ctx, const char *path, const char *const *options, size_t noptions, sk_graph **out);
SK_API sk_status sk_tensors_info(sk_context *ctx, const char *path, char **json_out);
/* sk_save: path ending .npy (a graph of one output), .npz (option compress=true: deflated members), .safetensors (options metadata={...},
 * max_shard_size=N or "5GB": shards <stem>-0000k-of-0000n.safetensors and <stem>.safetensors.index.json), or else a directory: a model, its captured
 * tensors as model.safetensors (sharded by max_shard_size) and config.json with the Hugging Face fields of the option config={...} (or of the graph's
 * metadata "config.json=<json>") and the section "skein": the graph (version 1), its settings, metadata and dimension bounds. A tensor file holds the
 * values of the outputs (a graph without inputs; outputs that are not constants are computed). Block-quantised and other dtypes that safetensors
 * has no name for are stored as UInt8 bytes with their dtype and shape in the file's metadata ("skein"). */
SK_API sk_status sk_save(const sk_graph *g, const char *path, const char *const *options, size_t noptions);

/* ===================================================================================================================
 * Running: jobs
 * =================================================================================================================== */

typedef struct sk_job sk_job;

/* Something a binding can wait on: a file descriptor (POSIX: eventfd or pipe read end) or a Windows socket. It becomes
 * readable when the job needs attention (finished, failed, or has host work such as a callback). */
typedef struct sk_waitable { int64_t handle; int32_t kind; } sk_waitable;   /* kind: 0 POSIX fd, 1 Windows SOCKET */

typedef struct sk_run_options {
	uint32_t struct_size;
	const char *const *outputs; size_t noutputs;          /* names to compute; none = all, in declared order */
	DLManagedTensorVersioned *const *into; size_t ninto;  /* optional destinations (borrowed, writable), parallel to
	                                                         outputs: results are written there (computeInto); a
	                                                         destination may alias an input (in-place update) */
	int64_t async_min_ns;                                 /* run synchronously below this estimated duration; <0 default (the graph's backend option async_min_ns, else 200 us) */
	uint32_t flags;                                       /* SK_RUN_* (round 96; a caller of an older struct_size has none) */
} sk_run_options;
/* (round 96) a synchronous run (async_min_ns INT64_MAX) whose results all stay on one device may end before its work does: the backend queues it
 * and returns, and whatever later reads or writes those tensors outside the device's own queue waits for it (a backend's run_deferred; others run
 * as always). A decode step that feeds its token to the next on the device: the next step is queued while this one computes */
#define SK_RUN_DEFER 1u
/* (round 97) a call that would start a run alone on an idle device (dynamic batching; the run would take fewer rows than it may) is queued and
 * holds the device instead: sk_job_gathering() says so, its caller lets other callers add their calls (a fiber scheduler's turn), then
 * sk_job_gather_end() runs the queued calls as one. Ignored for runs that do not batch, synchronous runs, pipelines of several stages, and when
 * the device is busy or others wait already (they coalesce anyway) */
#define SK_RUN_GATHER 2u
/* (compiler 4) sk_graph_ready_async() only: the backend's preparation without its runs (sk_backend.ready with runs 0: on ggml, the plan of the count,
 * no CUDA graph). For sizes whose graphs would hold memory that their runs do not need: a Generator's prompt counts on Qwen4-35B-A3B made ready with
 * their runs held 2.4 GB more than serving ever needed */
#define SK_READY_PLAN_ONLY 4u
/* (round 96) a waitable readable once the deferred runs that write t are done (out->handle -1: nothing to wait for; else the caller closes it), so
 * that a fiber can wait for a device tensor's value without blocking its thread */
/* (residency) The host tensors among these (the caller's, by their data) that a plan on a device has read or written in consecutive runs, run after
 * run: out[i].device is the device each could live on (device_type 0: not one); each is handed out once per run it is seen again in. libskein
 * moves nothing: the tensor's owner (a binding that knows its object) makes the device copy and keeps it as the tensor's memory where the room
 * (below) holds it: what stays resident costs memory, and what a plan reads from the host every run costs the crossing every run (directions: 1 an input,
 * 2 a destination the run writes). A tensor that was not made resident is handed out again after 2, 4, 8 ... runs. Call it after a run is done, with the tensors it was bound to */
typedef struct sk_residency {
	DLDevice device; int32_t directions;
	uint64_t bytes;   /* the tensor's size */
	uint64_t room;    /* what the device may still give it under its project's budget (UINT64_MAX: no budget): promote only if bytes <= room */
	uint64_t token;   /* for sk_residency_charge() */
} sk_residency;
/* The tensor was made resident: the project counts its bytes on that device (they reduce the room of the next promotion and of the project's graphs)
 * until sk_residency_release(charge) is called (a graph's state row that names the same tensor counts it, and then it is counted once), which the tensor's storage does when it is freed (buffers_buffer_on_release): from whichever thread
 * frees it, it is one atomic subtraction. NULL: the token is gone (nothing to count) */
SK_API void sk_residency_prepare(uint64_t token);   /* before the device copy is made: the stages' own copies of the tensor are freed */
SK_API void *sk_residency_charge(uint64_t token, const void *key);   /* key: the tensor's data address on the device (the address a graph's state row names it by) */
SK_API void sk_residency_release(void *charge);
/* (residency) A compile ran out of device memory and the project asked for promoted tensors back (they take the room before any model's weights move): the device
 * addresses (the `key` given to sk_residency_charge) of those to put back on the host, each handed out once. The owner does it on its own thread, then
 * runs again what failed. libskein never calls the owner: a compile may be on its compile thread */
SK_API size_t sk_residency_giveback(const void **keys, size_t cap);
/* (residency) Which tensor is which: a host tensor bound to a run (a DLManagedTensorVersioned with no deleter, borrowed for the call) says it by its manager_ctx, an
 * identity of the caller's making that is the same for as long as the tensor's memory is the same memory and never given to other memory (the binding: a number
 * per Buffer object). libskein counts a tensor's runs by (identity, address), not by address, which a freed allocation's successor has too. A tensor without an
 * identity (0) is never made resident: nothing can tell it from the next one at its address. When the owner frees the memory it says so, and what was noted
 * of the identity is dropped */
SK_API void sk_residency_forget(uint64_t identity);
/* (residency) a tensor made resident was taken back to the host because the owner's code asked for host memory: `t`, its host tensor now, is offered again only after 2, 4, 8 ... runs
 * (`times` declined so far), so that plans and eager operations in turn do not copy it both ways at every step */
SK_API void sk_residency_declined(const DLManagedTensorVersioned *t, int times);
SK_API size_t sk_residency_take(sk_context *ctx, const DLManagedTensorVersioned *const *tensors, size_t n, sk_residency *out);
SK_API sk_status sk_tensor_ready(sk_context *ctx, const DLManagedTensorVersioned *t, sk_waitable *out);

/* Start a computation. Always yields a job; inputs (tensors: bindings of kind SK_OPERAND_TENSOR) are borrowed until the job finishes.
 * An output that is itself an input or a constant is returned as a view of that tensor (valid while the tensor is); an output
 * requested twice is the same memory twice.
 * Synchronous fast path — a latency optimisation, never a guarantee: sk_run may finish the job before returning only
 * if (a) the plan is already compiled and its data resident (no compilation, no migration, no transfers of note) and
 * (b) the MEASURED execution time on its targets is below the threshold (async_min_ns; per-target defaults: CPU work
 * favours synchronous completion, GPU submission favours returning at once so device work overlaps the caller, remote
 * nodes never run synchronously). Preparation: a run of input shapes prepared before is found without the graph's lock (its
 * outputs, binding names, dtypes, devices and shapes, and the settings generation). A run of shapes not prepared yet compiles:
 * when the caller may get the job back unfinished (async_min_ns not INT64_MAX: a fiber with a waiter) and the run is not batched,
 * placed or tensor-parallel, the compile is handed to libskein's compile thread and the job is returned at once (it waits on its
 * channel; sk_job_poll()/sk_job_wait() on the caller's thread then start the run, and give the compile's hints to the context's
 * hint function there). Otherwise it compiles on the calling thread under the graph's lock, as before. sk_graph_compile()
 * compiles ahead, through the same preparation; sk_graph_compile_async() does it on the compile thread. */
SK_API sk_status sk_run(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_run_options *opts, sk_job **out);
/* (compiler round 4, item 0) Compile the plan a run of these inputs would use, and compute nothing: the preparation sk_run does (the same
 * function: a run of the same input shapes and outputs then compiles nothing), without a job. outputs/noutputs name the outputs the run will ask
 * for, in its order (sk_run_options.outputs: a plan is per set of outputs); noutputs 0: all of them. Inputs give the shapes (their values are not
 * read). Blocking: it compiles on the calling thread under the graph's lock, as sk_run does. A graph whose runs are batched across a pipeline of
 * several stages compiles its stages at their runs. Errors as sk_run's preparation (SK_E_DOES_NOT_FIT, a backend's compile failure). */
SK_API sk_status sk_graph_compile(sk_graph *g, const sk_binding *inputs, size_t ninputs, const char *const *outputs, size_t noutputs);
/* (compiler 4, item ii) sk_graph_compile() on libskein's compile thread: a job that ends (SK_JOB_DONE, no results) when the plan is compiled, or
 * fails with the compile's error. The inputs are borrowed until it ends. The compile thread runs its tasks one at a time, in order. sk_job_cancel()
 * drops it if it has not begun (a compile that has begun ends first); sk_job_release() of a job that has not ended waits for a compile that has
 * begun. */
SK_API sk_status sk_graph_compile_async(sk_graph *g, const sk_binding *inputs, size_t ninputs, const char *const *outputs, size_t noutputs, sk_job **out);
/* (compiler 4) sk_graph_compile_async(), then the runs of these inputs and destinations made as fast from the first as later ones: the backend's own
 * preparation for their sizes (sk_backend.ready: the plan of a run's count of a plan for a bound; on ggml-cuda the runs that capture its CUDA graph).
 * It may run the graph with these inputs and destinations (opts: outputs and into as sk_run's), so the caller gives ones whose runs change nothing it
 * reads (a flat batch's padding rows); SK_READY_PLAN_ONLY in opts->flags: without its runs. On libskein's compile thread (the backend orders its runs with others); the job ends (SK_JOB_DONE) when the runs are ready, or
 * fails with the error. The inputs and destinations are borrowed until it ends. The compile's hints are given on the caller's thread as
 * sk_graph_compile_async()'s are */
SK_API sk_status sk_graph_ready_async(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_run_options *opts, sk_job **out);

typedef enum sk_job_state { SK_JOB_RUNNING, SK_JOB_NEEDS_HOST, SK_JOB_DONE, SK_JOB_FAILED, SK_JOB_CANCELLED } sk_job_state;

/* The job's waitable: readable when it wants attention. On Linux it is an eventfd that libskein keeps open for the life of the process (reused,
 * drained, by later jobs): a handle number names the same eventfd every time it is given, so a binding may keep its own handle over it (the PHP
 * extension keeps one stream per number). Elsewhere it is a pipe of the job's own, closed with the job. */
SK_API sk_status sk_job_waitable(sk_job *job, sk_waitable *out);
/* Pump: on the binding's thread, run pending host work (callbacks), drain the waitable, return the state. Never blocks. */
SK_API sk_status sk_job_poll(sk_job *job, sk_job_state *state);
/* Block until done (pumping host work); timeout_ns < 0 = forever. */
SK_API sk_status sk_job_wait(sk_job *job, int64_t timeout_ns, sk_job_state *state);
/* Results after SK_JOB_DONE, in requested order (handed over). Not used for outputs written `into`. */
SK_API sk_status sk_job_results(sk_job *job, DLManagedTensorVersioned **out, size_t n);
/* The backend that runs the job (valid while the job lives). */
SK_API const char *sk_job_backend(const sk_job *job);
/* The job's failure (status SK_E_*, message, op, call site of the sk_run that started it). SK_OK while running or
 * after success. Strings stay valid until the job is released. */
SK_API sk_status sk_job_error(const sk_job *job, sk_error *out);
/* Best effort; the job still finishes (state CANCELLED) and must still be released. */
SK_API void sk_job_cancel(sk_job *job);
/* (round 97) SK_RUN_GATHER: whether the job is queued holding the device (1), and its end: the calls queued meanwhile and it run as one. A job
 * released while it holds the device lets the others go */
SK_API int sk_job_gathering(const sk_job *job);
SK_API sk_status sk_job_gather_end(sk_job *job);
/* Releasing an unfinished job cancels it if its results are unobservable (no `into`), else lets it finish; libskein
 * keeps everything the job touches alive until the backend has completed. */
SK_API void sk_job_release(sk_job *job);

/* Convenience: run and wait (pumping host work on this thread). With destinations (opts->into), results holds the outputs that have none
 * and NULL for those written into theirs (round 74: it was left unset when any output had a destination). */
SK_API sk_status sk_run_sync(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_run_options *opts,
                             DLManagedTensorVersioned **results, size_t nresults);

/* Process lifecycle helpers for bindings: cancel and wait for everything and drop the cached plans (request end, shutdown);
 * mark all jobs invalid in a forked child. */
SK_API void sk_context_quiesce(sk_context *ctx);
SK_API void sk_context_after_fork_child(sk_context *ctx);

/* ===================================================================================================================
 * Projects (docs/design/project.md): the devices and memory a set of graphs may use
 * =================================================================================================================== */

typedef struct sk_project sk_project;
enum { SK_ROLE_COMPUTE = 0, SK_ROLE_OVERFLOW = 1 };
enum { SK_RANK_BACKGROUND = 0, SK_RANK_NORMAL = 1, SK_RANK_INTERACTIVE = 2 };   /* a graph's scheduling rank in its project */
enum { SK_RESIDE_DEVICE = 0, SK_RESIDE_HOST = 1, SK_RESIDE_DROP = 2, SK_RESIDE_SPILL = 3 };

/* A new project: no devices listed, so no budgets: its graphs run where their backend options say, as without a project. */
SK_API sk_status sk_project_create(sk_project **out);
/* The process' default project (retained): every device found, default settings, no budgets; nothing changes it. Graphs not attached to another belong to it. */
SK_API sk_status sk_project_default(sk_project **out);
/* (0.1.0-beta1) The default project runs a graph that names no device on the best device found (the GPU with the most free memory, else the CPU
 * device of a backend other than the reference backend). A binding whose host code cannot read results on a device calls this before the first
 * run: the default project then keeps to the reference backend, and explain() gives `reason` (copied). */
SK_API void sk_default_device_off(const char *reason);
SK_API void sk_project_retain(sk_project *p);
SK_API void sk_project_release(sk_project *p);
/* A device the project may use ("ggml:ggml-cuda:0", or a device name): at most budget bytes, or the fraction of the device's memory (0: no
 * limit of that kind; both: the smaller), never the last reserve bytes of the device; role SK_ROLE_*. Two names of one physical device share
 * one budget (the smaller). */
SK_API sk_status sk_project_set_device(sk_project *p, const char *target, uint64_t budget, double fraction, uint64_t reserve, int role);
/* The project as JSON: its devices and budgets, the graphs that hold memory on each (weights, state, working memory, running or not) and
 * its lease counts. Handed over; sk_free_string. */
SK_API sk_status sk_project_json(sk_project *p, char **json_out);
/* The project in plain words (p NULL: the default): its devices and settings and where each came from, per device its budget and what each model
 * holds there (or where its weights went), the leases waiting now, measured restore rates and the events (what moved off a device, when, why, at
 * what cost to bring back; long waits; refusals); with a recipe g, then its name, rank and settings with their sources. Handed over; sk_free_string. */
SK_API sk_status sk_project_explain(sk_project *p, const sk_graph *g, char **text_out);
/* How long a lease waits for its turn or for memory before the run fails with SK_E_DOES_NOT_FIT (default 30 s; 0: refused at once). A waiting
 * run is a job that is not done yet: sk_job_waitable() becomes readable when it should be polled again, so a waiting fiber does not block others. */
SK_API sk_status sk_project_set_lease_timeout(sk_project *p, double seconds);
/* The hold window: how long the device is kept for a model after one of its runs, for its next run (seconds; negative: automatic, the default:
 * for a model of a higher rank that runs again and again, twice its usual gap, at most 50 ms). Set, it applies to every model, against models of
 * its rank or lower: a pipeline's steps keep their device, and the order of turns does not depend on how fast the machine gets to the next run.
 * The device is kept for the model that ran there last (another model's lease ends its window); the others wait out the window after its last
 * run, so a long one suits models that run in a sequence. 
 * sk_project_hold_window: the window set (negative: automatic). */
SK_API sk_status sk_project_set_hold_window(sk_project *p, double seconds);
SK_API double sk_project_hold_window(const sk_project *p);
/* Step 10, the project folder (docs/design/project.md §7). sk_project_add_model: a model the project loaded from `path`, under `name` with a
 * rank: what a saved project refers to (bindings call it when they load a model into a project). sk_project_models: name => {"path", "rank",
 * "devices": "any" (movable), "runs_per_round"} as JSON (handed over; sk_free_string). sk_project_save: the project into the folder `dir` (NULL:
 * the one it was opened from or saved to): project.json (its devices and budgets, lease timeout, hold window, spill, the models by path (copied
 * into models/ when copy_models), ranks, runs per round, movable), and the project's cache (device profile, learned speeds, tune.json) when that
 * is elsewhere; a project with no cache directory keeps its measurements in the folder from then on. sk_project_open: a project from a folder;
 * its cache directory is the folder. On other drivers or devices than it was saved with, the measurements in the folder are moved to stale/
 * (they are made again here); a device that is not here is replaced by one of its family (ggml-cuda), else of its kind (a GPU, the CPU), else
 * left out; sk_project_explain() says what opening it found. sk_project_folder: the folder ("": none). */
SK_API sk_status sk_project_add_model(sk_project *p, const char *name, const char *path, int rank);
SK_API sk_status sk_project_models(sk_project *p, char **json_out);
SK_API sk_status sk_project_save(sk_project *p, const char *dir, int copy_models);
SK_API sk_status sk_project_open(const char *dir, sk_project **out);
SK_API const char *sk_project_folder(sk_project *p);
/* Where eviction writes weights that have nowhere else to go (host memory full under the overflow device's budget, or a device that shares host
 * memory); NULL or "": none. */
SK_API sk_status sk_project_set_spill(sk_project *p, const char *dir);
/* Step 8: how often the graphs of the model `name` run per round of the workflow (a hint; 0: unset, their runs are counted instead). The
 * placed graphs of a project (several devices each) are arranged together: the most-run gets the fast devices' budgets first. */
SK_API sk_status sk_project_set_runs_per_round(sk_project *p, const char *name, double runs);
/* Step 8: whether models pinned to one device may be placed over the project's devices (name NULL: every model; else that model). Bindings
 * that make single-device graphs (skein-std's Generator) ask sk_project_movable() and place them over the project's devices instead. */
SK_API sk_status sk_project_set_movable(sk_project *p, const char *name, int movable);
SK_API int sk_project_movable(sk_project *p, const char *name);
/* Step 9: the project's own cache directory (created if missing): the device profile is read there first, the placement's learned memory
 * corrections are read and written there (keyed by the project's caps as well), and bindings keep their tuning there (skein-std's tune.json).
 * "" or NULL: the context's cache. */
SK_API sk_status sk_project_set_cache_dir(sk_project *p, const char *dir);
SK_API const char *sk_project_cache_dir(sk_project *p);

/* Round 60: the project is the runtime of recipes (graphs) and the one place for devices and settings (docs/design/project.md, "Settings").
 * Where a setting comes from, in order: an operation's own (a MatMul's precision) > the recipe's in the project (sk_project_add) > the
 * project's (sk_project_set_setting) > what `prefer` implies.
 *
 * sk_project_set_setting: key prefer, matmul_precision, deterministic, fused_kernels, require_kernels, numerics, batching, max_batch,
 * max_batch_tokens (the policy: every graph that runs in the project gets them), backend, placement, "option.<key>" (a backend option, its
 * value JSON: where its recipes run); value NULL or "": unset. source: where the value came from, in words ("new Project()"); a malformed value
 * fails with SK_E_VALUE, the message beginning with the source and naming the bad part.
 * sk_project_set_devices: the devices in one string, replacing the project's: entries separated by commas, each target[=budget][:role], target
 * a device ("cuda:0", "ggml:ggml-cuda:0", "vulkan:1", "cpu") or "rpc://host:port" (the device of a ggml-rpc server the ggml plugin connected:
 * SKEIN_GGML_RPC), budget a size ("20G": at most that), a share ("90%" of the device's memory) or "-2G" (all but that), role "compute" (the
 * default) or "overflow". With compute devices (other than the host), the project's recipes run there: one pinned to it, several placed over.
 * The default project (every device found, default settings) refuses these and every other setter of its devices and settings (SK_E_STATE).
 *
 * sk_project_add: recipe g in p (NULL: the default) under a name (for messages and explain(); NULL: as before, else the graph's metadata
 * "model", else "graph"), a rank (SK_RANK_*; -1: as before) and settings of its own, "key=value" (empty value: unset): the policy keys,
 * backend, placement, option.<key>, devices (names, "a, b": budgets are the project's), stage.<index or device>.<max_batch | max_batch_tokens
 * | numerics>, runs_per_round (sk_project_set_runs_per_round for its name). Not needed to run a recipe: sk_project_graph attaches it by itself.
 * The entry goes with the recipe (not held). source: as sk_project_set_setting's.
 * sk_project_graph: the graph p (NULL: the default) runs for recipe g, retained: made on first use and kept with the recipe (made again when
 * the project's devices or settings or the recipe's change): g under where it runs and its settings, attached to p, so that its runs take
 * leases there (its turn on each device of its plan, granted by rank, then first come; its memory checked against the budgets; idle models'
 * weights moved off when short; the run waits sk_project_set_lease_timeout, then fails with SK_E_DOES_NOT_FIT naming every graph that holds
 * memory there). In the default project, a recipe nothing was said about runs as itself.
 * sk_project_settings: {"devices": {"value": the devices string, "source", "targets": [compute devices]}, "<key>": {"value", "source"}...}:
 * the keys set; with a recipe also its own (their source as given to sk_project_add) and what the policy keys set nowhere resolve to for it
 * (source "what prefer implies"). Handed over, sk_free_string. */
SK_API sk_status sk_project_set_setting(sk_project *p, const char *key, const char *value, const char *source);
SK_API sk_status sk_project_set_devices(sk_project *p, const char *devices, const char *source);
SK_API sk_status sk_project_add(sk_project *p, sk_graph *g, const char *name, int rank, const char *const *kv, size_t n, const char *source);
SK_API sk_status sk_project_graph(sk_project *p, const sk_graph *g, sk_graph **out);
SK_API sk_status sk_project_settings(sk_project *p, const sk_graph *g, char **json_out);

/* The memory of the graph's last run per device, by kind: {"<target>": {"weights", "state", "working", "total", "source": "plan" |
 * "estimate", "plan_memory" (what the backend reports for its plans there), "estimate": {...} (a placed graph: the placement's own estimate
 * of its stages there)}}. Handed over; sk_free_string. */
SK_API sk_status sk_graph_memory(sk_graph *g, char **json_out);
/* Where the weights of the graph's compiled plans are: SK_RESIDE_HOST (copied to host memory, the device memory freed), SK_RESIDE_DROP (the
 * device memory freed; weights read from captured tensors, such as a mapped model file, are read from them again, the others kept in host
 * memory), SK_RESIDE_DEVICE (back on the device; the next run does this itself). Plans that share the weights follow. Backends without the
 * capability keep their weights where they are (SK_OK; sk_graph_memory says "resident"). */
SK_API sk_status sk_graph_reside(sk_graph *g, int where);

/* ===================================================================================================================
 * Compute nodes (remote devices)
 * =================================================================================================================== */

SK_API sk_status sk_node_register(sk_context *ctx, const char *address, const char *token, const char *const *options);   /* not implemented in 0.1 */
SK_API sk_status sk_node_unregister(sk_context *ctx, const char *address);   /* not implemented in 0.1 */

/* ===================================================================================================================
 * SkeinLang: EXPERIMENTAL. The reference interpreter of skeinlang/LANGUAGE.md (version 1, a draft): slow, plain, the oracle; and a
 * first lowering onto libskein's expression graphs. These entry points may change or go away; the API the bindings get is not decided yet.
 * =================================================================================================================== */

typedef struct sk_lang_tensor {
	const char *name;
	DLManagedTensorVersioned *tensor;     /* host memory */
} sk_lang_tensor;

/* Check a SkeinLang source: parse errors, then every load-phase error of every file it uses (LANGUAGE.md, "Termination, purity, privacy
 * and errors"). path: the file (messages, and `use` relative to it); source NULL: read path. json_out (optional; sk_free_string) receives
 * the diagnostics: [{"severity": "error" | "warning", "phase": "parse" | "load", "file", "line", "column", "message"}]. SK_E_VALUE when there
 * is an error (the thread's error message is the first one). */
SK_API sk_status sk_lang_check(const char *path, const char *source, size_t len, char **json_out);
/* Check and run a script on host tensors. When the script's value is a function, it is called with the inputs bound to its parameters by
 * name. The outputs are the value's tensors (allocated; sk_lang_free_outputs): "" for a single value, the field names of a record ("a",
 * "a.b"), "0", "1" ... for an array's elements; numbers and bools become 0-d tensors (Int64, Float64, Bool). options: "merge_check=true"
 * also runs every parallel loop with a merge rule split into chunks and checks the result against the in-order one, and the initial state
 * as the rule's identity. "lower=<target>" lowers the program onto libskein's expressions instead (a parallel foreach batched, a sequential
 * one or one with a merge rule an sk_scan, ifs on data selected) and runs it as one graph on the target: "reference", "pjrt" or a ggml
 * device ("ggml-cuda:0" ...; when that device can't run every step, the graph is placed over it and reference:cpu, and json_out has a
 * warning that says so); its checks of the data (positions, keys, put) run with it. What can't be lowered yet is a build error that
 * starts "not lowered yet". On an error (phase parse, load, build or run, with its file, line and column): SK_E_VALUE, the diagnostics in
 * json_out as for sk_lang_check. */
/* (round 94) The main file's named functions (not the _private ones) as JSON, for generators of typed facades:
 * {"doc": the file's leading comment, "functions": [{"name", "line", "doc": the comment lines above it, "params": [{"name", "type" (as
 * written: "i64[b, t]", "" none), "default": bool}], "returns": {"params": [...]} when its body is a lambda (a model of a config)}]}.
 * On a load error: SK_E_VALUE with the diagnostics in json_out. Free json_out with sk_free_string. */
SK_API sk_status sk_lang_signatures(const char *path, const char *source, size_t len, char **json_out);
SK_API sk_status sk_lang_run(const char *path, const char *source, size_t len, const sk_lang_tensor *inputs, size_t ninputs,
                             const char *const *options, size_t noptions, sk_lang_tensor **outputs, size_t *noutputs, char **json_out);
SK_API void sk_lang_free_outputs(sk_lang_tensor *outputs, size_t n);
/* A script lowered once and run many times (round 73): sk_lang_compile() checks, lowers (options as sk_lang_run's; "lower=<target>" is
 * required) and builds the graph for inputs of these names, dtypes and shapes (their values are not read; bind.<input>=<path> inputs are
 * bound here, once). sk_lang_program_run() binds new values of the same dtypes and shapes and runs that graph: it is placed and planned at
 * the first run and reused, so a run costs the run alone (a decode step: the token, its position and the caches as inputs, the next token
 * and the new caches as outputs; the loop stays in the host). Outputs and json_out as sk_lang_run's (json_out of a run: that run's
 * diagnostics; of compile: the load's and the build's). sk_lang_program_free releases it. */
typedef struct sk_lang_program sk_lang_program;
SK_API sk_status sk_lang_compile(const char *path, const char *source, size_t len, const sk_lang_tensor *inputs, size_t ninputs,
                                 const char *const *options, size_t noptions, sk_lang_program **out, char **json_out);
SK_API sk_status sk_lang_program_run(sk_lang_program *p, const sk_lang_tensor *inputs, size_t ninputs, sk_lang_tensor **outputs, size_t *noutputs,
                                     char **json_out);
/* States kept on the device (round 74): with the compile option "state=<name>" (repeatable), the input <name> is also the output <name> of
 * the script (a key/value cache). The first run takes it as an input (host memory); its output stays on the target's device and is not
 * returned. A later run without that input reads the kept value and writes the output into it, in place, with no copy through the host;
 * a run with it replaces the kept value. Programs with states share one context; sk_lang_program_share_states makes `to` read and update
 * the states of `from` (a prefill program, then a decode program: the same device memory). */
SK_API sk_status sk_lang_program_share_states(sk_lang_program *to, sk_lang_program *from);
SK_API void sk_lang_program_free(sk_lang_program *p);
/* A script built into the caller's graph (round 94): the script's value is called with expressions of ctx as its arguments, and the tensors of
 * its result are returned as expressions of ctx (outputs: allocated, each expression retained; sk_lang_free_built), named as sk_lang_run names
 * outputs. Nothing runs and nothing is placed: the caller computes, differentiates or trains the expressions as any others (a weight given as a
 * trainable parameter of the caller stays one). args: a plain argument (key NULL) is a tensor parameter of that name; arguments with a key are
 * the fields of one record of that name (a checkpoint's tensors by their literal names: w["model.layers.0.mlp.up_proj.weight"]). Options as
 * sk_lang_run's except lower= and state=. The program's run checks (a position out of bounds, a key written twice ...) cannot fail inside the
 * caller's graph: they come back as checks, each a Bool expression that must be false everywhere and the Int64 value its message names at the
 * first true element; message holds "{value}" where that value goes, file, line and column where the program fails. On an error: SK_E_VALUE,
 * the diagnostics in json_out as for sk_lang_check. */
typedef struct sk_lang_arg {
	const char *name;
	const char *key;      /* NULL: a plain argument; otherwise a field of the record `name` */
	sk_expr *expr;        /* borrowed; NULL for a field given by resolve */
	/* (a field only) when expr is NULL: called the first time the program reads the field, with ctx, name and key; returns a new reference (NULL
	 * with sk_last_error() set: the build fails there). A checkpoint's tensors are given this way, so only those the program reads are made */
	sk_expr *(*resolve)(void *ctx, const char *name, const char *key);
	void *ctx;
} sk_lang_arg;
typedef struct sk_lang_run_check {
	sk_expr *bad;
	sk_expr *value;
	char *message;
	char *file;
	int32_t line, column;
} sk_lang_run_check;
SK_API sk_status sk_lang_build(sk_context *ctx, const char *path, const char *source, size_t len, const sk_lang_arg *args, size_t nargs,
                               const char *const *options, size_t noptions, sk_named_expr **outputs, size_t *noutputs, sk_lang_run_check **checks,
                               size_t *nchecks, char **json_out);
SK_API void sk_lang_free_built(sk_named_expr *outputs, size_t noutputs, sk_lang_run_check *checks, size_t nchecks);

#ifdef __cplusplus
}
#endif
#endif /* SKEIN_H */
