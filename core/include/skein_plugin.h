/*
 * skein_plugin.h — the backend plugin ABI of libskein (DRAFT, 2026-11-04; not implemented).
 *
 * A backend is a shared library exporting `skein_plugin_init`. libskein loads it, passes the host API, and the
 * plugin registers one or more backends. Plugins see programs (a flat, typed SSA form of a plan's chunk), never
 * language objects. Kernels are accelerations: a backend may claim composites, but must match their canonical
 * decomposition within the operation's numerical contract (verified by CI against the reference).
 */
#ifndef SKEIN_PLUGIN_H
#define SKEIN_PLUGIN_H

#include "skein.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SKEIN_PLUGIN_ABI_VERSION 1

/* ---- programs: what a backend compiles ---- */

typedef enum sk_step_kind { SK_STEP_OP, SK_STEP_INPUT, SK_STEP_PARAM, SK_STEP_SCALAR } sk_step_kind;

typedef struct sk_step {
	sk_step_kind kind;
	sk_op_id op;                          /* SK_STEP_OP: a primitive, or a composite the backend claimed */
	const char *op_name;
	int32_t index;                        /* INPUT: position in run inputs; PARAM: in params; SCALAR: in scalars */
	sk_dtype dtype;
	int32_t ndim;                         /* -1 unknown */
	const int64_t *dims;                  /* -1 unknown; ndim entries */
	const char *const *dim_names;         /* ndim entries or NULL */
	const int32_t *operands; uint32_t noperands;   /* earlier step indices */
	const sk_attr *attrs; uint32_t nattrs;
	int32_t output_index;                 /* for multi-output ops: which output this step is */
} sk_step;

typedef struct sk_dim_range { const char *name; int64_t min, typical, max; } sk_dim_range;

typedef struct sk_program {
	uint32_t nsteps; const sk_step *steps;
	uint32_t nparams;                     /* captured constants */
	const DLManagedTensorVersioned *const *params;   /* during compile only, for backends that bake constants (read-only ones) */
	const bool *param_read_only;
	uint32_t ninputs, nscalars;
	uint32_t noutputs; const int32_t *outputs;       /* step indices */
	uint32_t ndim_ranges; const sk_dim_range *dim_ranges;
} sk_program;

/* ---- completion signalling for asynchronous runs ---- */
typedef struct sk_completion sk_completion;

/* ---- lifetimes and races (the contract for run_async, cancel, complete and free_plan) ----
 *
 *  Ownership during an asynchronous run
 *   - libskein owns the `params`, `inputs`, `scalars` and `outputs` ARRAYS and every tensor they point to, and keeps
 *     all of them valid and unmodified from the call to run_async until complete() has been called. The backend
 *     may keep the pointers it was given; it must not keep any of them after calling complete().
 *   - outputs[i] == NULL: the backend allocates the result and stores the DLManagedTensorVersioned* into
 *     outputs[i] (the slot, owned by libskein) before calling complete(). Ownership of those allocated tensors
 *     transfers to libskein AT the call complete(c, SK_OK, ...).
 *   - complete() with any status other than SK_OK: the backend must first release whatever it allocated for the
 *     run and leave those slots NULL; libskein takes ownership of nothing. Destinations given by libskein
 *     (outputs[i] != NULL on entry) may contain partial data and are reported as unspecified.
 *   - The plan stays valid while any of its runs is in flight: libskein calls free_plan() only after every run of
 *     that plan has completed.
 *
 *  Completion
 *   - complete() is called exactly once per run_async, from any thread, as the backend's last action for that run.
 *     After it returns, `done` and everything listed above are invalid for the backend.
 *   - A run_async that returns an error status does not start a run and must not call complete().
 *
 *  Cancellation (best effort, racy by nature)
 *   - libskein may call cancel(plan, done) at most once per run, from any thread, and only before it has observed
 *     that run's completion. The backend's completion may still happen concurrently with, or just before, cancel.
 *     Therefore the backend keeps whatever per-run state cancel needs alive until BOTH its complete() call and any
 *     cancel() call for that run have returned (e.g. a reference count it owns), and cancel() must never touch
 *     `done` after complete() has been called.
 *   - cancel() never releases anything and does not complete the run: the run still ends with exactly one
 *     complete() call (status SK_E_CANCELLED if it was cut short, or its real status if it had already finished).
 *   - Cancellation does not imply device resources are free: libskein releases inputs, destinations and the plan
 *     only after complete(), whatever cancel() did.
 */

/* ---- what libskein offers plugins ---- */
typedef struct sk_host_api {
	uint32_t struct_size;
	uint32_t abi_version;
	void (*complete)(sk_completion *c, sk_status status, const char *message);   /* exactly once, any thread, last */
	sk_status (*infer)(sk_op_id op, const sk_attr *attrs, uint32_t nattrs, const sk_dtype *in_dtypes,
	                   const int32_t *in_ndims, const int64_t *const *in_dims, uint32_t n,
	                   sk_dtype *out_dtype, int32_t *out_ndim, int64_t *out_dims);    /* shared shape/dtype inference */
	const sk_op_schema *(*op_schema)(sk_op_id op);
	void (*log)(int level, const char *message);
	const char *(*cache_dir)(void);       /* where the plugin may keep compiled artefacts (keyed by its own hashes) */
} sk_host_api;

/* ---- a backend ---- */
typedef struct sk_backend_device {
	const char *name;                     /* "cuda:0" (libskein prefixes remote nodes) */
	const char *physical_id;
	int32_t dlpack_device_type, dlpack_device_id;
	uint64_t memory_bytes;
	bool host_accessible;
} sk_backend_device;

typedef struct sk_backend {
	uint32_t struct_size;
	const char *name;                     /* "iree", "onnxruntime", "ggml", ... */
	int32_t priority;
	void *state;

	sk_status (*devices)(void *state, const sk_backend_device **out, size_t *count);

	/* Which composites this backend accelerates, and where (capability predicate, e.g. dtypes/head_dim/mask kinds;
	 * called during planning; must be cheap and deterministic). */
	bool (*claims)(void *state, const char *composite_name, const sk_attr *attrs, uint32_t nattrs,
	               const sk_dtype *dtypes, const int32_t *ndims, const int64_t *const *dims, uint32_t n);

	/* Compile a chunk for one device. Options: "key=value" from sk_backend_spec. Returns an opaque plan. */
	sk_status (*compile)(void *state, const char *device, const sk_program *program,
	                     const char *const *options, size_t noptions, void **plan_out);
	void (*free_plan)(void *state, void *plan);   /* only when no run of the plan is in flight */

	/* Memory the plan needs on its device beyond inputs/outputs (weights, workspace, arenas): for honest placement. */
	sk_status (*plan_memory)(void *state, void *plan, uint64_t *bytes);

	/* Run. Tensors are DLPack (on the plan's device, or host-accessible). outputs[i] NULL: the backend allocates and
	 * hands the result over; non-NULL: write into it (may alias an input). run_async may be NULL. */
	sk_status (*run)(void *state, void *plan, const DLManagedTensorVersioned *const *params,
	                 const DLManagedTensorVersioned *const *inputs, const sk_value *scalars,
	                 DLManagedTensorVersioned **outputs);
	sk_status (*run_async)(void *state, void *plan, const DLManagedTensorVersioned *const *params,
	                       const DLManagedTensorVersioned *const *inputs, const sk_value *scalars,
	                       DLManagedTensorVersioned **outputs, sk_completion *done);
	void (*cancel)(void *state, void *plan, sk_completion *done);   /* best effort; may be NULL; see the contract above */

	/* Transfers between this backend's devices and host memory (NULL: libskein copies via host-accessible memory). */
	sk_status (*transfer)(void *state, const DLManagedTensorVersioned *src, const char *dst_device,
	                      DLManagedTensorVersioned **dst_out);

	void (*shutdown)(void *state);
} sk_backend;

/* The plugin entry point. Return SK_OK after registering zero or more backends via `register_backend`. */
typedef sk_status (*sk_register_backend_fn)(const sk_backend *backend);
typedef sk_status (*skein_plugin_init_fn)(const sk_host_api *host, sk_register_backend_fn register_backend);
/* exported symbol name: "skein_plugin_init" */

#ifdef __cplusplus
}
#endif
#endif /* SKEIN_PLUGIN_H */
