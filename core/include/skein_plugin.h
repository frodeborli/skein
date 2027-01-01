// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * skein_plugin.h — the backend plugin ABI of libskein (version 0.1, 2026-11-04).
 *
 * A backend is a shared library exporting `skein_plugin_init`. libskein loads it once per process, passes the host API, and the
 * plugin registers one or more backends. Plugins see programs (a flat, typed SSA form of a graph), never language objects. They
 * may call the public API of skein.h (dtype descriptions, sk_convert, sk_external for nodes of their own) and link libskein for it.
 * Kernels are accelerations: a backend may claim a named operation and run it as one kernel (or fuse it with its neighbours), but must
 * match the operation's decomposition within its numerical contract (verified against the reference backend, which runs decompositions).
 */
#ifndef SKEIN_PLUGIN_H
#define SKEIN_PLUGIN_H

#include "skein.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SKEIN_PLUGIN_ABI_VERSION 8   /* 8 (0.1.0-beta1): sk_backend_device's struct_size, kind and free_memory */


/* ---- programs: what a backend compiles ----
 *
 * A program is the DAG of a graph flattened into steps in topological order. Step i is steps[i]: a named input (SK_STEP_INPUT), a
 * captured tensor (SK_STEP_PARAM), or an operation whose operands are earlier steps (SK_STEP_OP). The program describes structure
 * only: the tensors and scalar values come with run(), which is why one compiled plan serves every graph of the same structure.
 *
 * Operations and their encoding (op codes below; iv/fv per operation; "dyn" means an operand index, >= 1: the position in the
 * step's operand list):
 *   RESHAPE        iv = target shape: >= 0 literal, -1 the one inferred dimension, <= -1000 a dynamic dimension: the 0-d integer
 *                  operand with index -v - 1000 (read at run time, must be >= 0)
 *   PERMUTE_DIMS   iv = axes (normalised, a permutation)
 *   BROADCAST_TO   iv = target shape: >= 0 literal, <= -1000 a dynamic dimension as in RESHAPE (operands: x, then the dimensions)
 *   SLICE          iv = 4 values per leading axis: start, stop, step, flags; flags bit 0: start is None, bit 1: stop is None,
 *                  bits 8-15: operand index of a dynamic start (0 = static), bits 16-23: operand index of a dynamic stop.
 *                  Python slice semantics (negative values count from the end, clamping); axes not listed are taken whole
 *   PAD            iv = lo0, hi0, lo1, hi1, ..., value as int64 bits (Bool, integers); fv = the value for floating and complex dtypes
 *   FLIP           iv = axes (normalised, sorted, unique)
 *   UPDATE_SLICE   operands x, values, then dynamic starts; iv = 2 values per axis: static start, operand index of a dynamic start (0 = static)
 *   SUM, MAX, PROD iv[0] = keepdims, iv[1] = 1 if all axes are reduced, else the axes follow (iv[2..], normalised, sorted)
 *   TAKE           iv[0] = axis
 *   CAST           the dtype of the step is the target
 *   FULL           iv = shape (entries as in BROADCAST_TO; the operands are the dynamic dimensions, from index 0), then the value as int64
 *                  bits (Bool, integers); fv = the value for floating and complex dtypes
 *   ARANGE         iv = start, stop, step as IEEE double bits if iv[3] = 1, else as int64; iv[3] = is_float; iv[4] = length (-1 if a
 *                  bound is dynamic); iv[5] = bit mask of the dynamic bounds (1 start, 2 stop, 4 step): 0-d integer operands, in order
 *   CONSTANT       a scalar: iv[1] = kind (0 bool, 1 int, 2 float). The VALUE is not part of the program (one plan serves every value):
 *                  run() passes it in scalars[step.index]. dtype -1 (SK_DTYPE_UNKNOWN) is a weak scalar: it takes the dtype of the
 *                  other operand of the operation that uses it
 *   SCATTER_ADD    operands x, indices, updates; iv[0] = axis: x with updates[o][t][p] added at [o][indices[t]][p] (negative indices
 *                  count from the end, duplicates accumulate); updates has the shape of take(x, indices, axis)
 *   SHAPE_OF       the 1-D Int64 tensor of the dimensions of the operand
 *   CONCAT         iv[0] = axis (not negative); the dtype of the step is the promotion of the operands
 *   EXTERNAL       an external node (sk_external): step.name and step.attrs describe it. Its operands are its inputs. It has no tensor
 *                  value of its own (dtype -1): its results are RESULT steps. A backend runs it only if it claims it (sk_backend.claims);
 *                  supports() must be false for programs with an EXTERNAL step the backend cannot run
 *   RESULT         result iv[0] of the step that is its only operand: an EXTERNAL node, or a named operation with several results
 *   named operations (SKOP_FIRST_NAMED ..)  step.name is the operation's name, step.attrs its attributes (the schema: sk_op_describe). One
 *                  result: the step is that value; several (attention_kv, gated_delta_rule, causal_conv1d): dtype -1 and RESULT steps.
 *                  A backend gets them only where it claims them; elsewhere libskein substitutes their decompositions
 *   DIM            iv[0] = axis; the result is a 0-d Int64 tensor holding that dimension of the operand
 *   TOPK_VALUES, TOPK_INDICES   iv = k, axis (not negative), largest (0 or 1): the k largest (smallest) along the axis, best first,
 *                  ties by the lower index, NaN greater than every number; the two results of topk() are two steps over one operand
 *   MATMUL         niv 0, or iv[0] = an sk_precision (1 .. 3): this product's precision; absent or 0: the program's matmul_precision
 *   All other operations have no attributes. dtype, ndim and dims entries of -1 are unknown at build time.
 */
typedef enum sk_program_op {
	SKOP_RESHAPE, SKOP_PERMUTE_DIMS, SKOP_BROADCAST_TO, SKOP_SLICE, SKOP_PAD, SKOP_FLIP, SKOP_UPDATE_SLICE,
	SKOP_NEG, SKOP_EXP, SKOP_LOG, SKOP_SQRT, SKOP_SIN, SKOP_RECIPROCAL,
	SKOP_ADD, SKOP_SUB, SKOP_MUL, SKOP_DIV, SKOP_POW, SKOP_MAXIMUM, SKOP_LESS, SKOP_EQUAL, SKOP_FLOOR_DIVIDE, SKOP_REMAINDER, SKOP_FMOD,
	SKOP_BITWISE_AND, SKOP_BITWISE_OR, SKOP_BITWISE_XOR, SKOP_BITWISE_LEFT_SHIFT, SKOP_BITWISE_RIGHT_SHIFT,
	SKOP_WHERE, SKOP_CAST, SKOP_SUM, SKOP_MAX, SKOP_PROD, SKOP_MATMUL, SKOP_TAKE, SKOP_FULL, SKOP_ARANGE, SKOP_CONTIGUOUS,
	SKOP_SCATTER_ADD, SKOP_SHAPE_OF, SKOP_CONCAT, SKOP_COS, SKOP_TANH, SKOP_ERF, SKOP_SIGMOID,
	SKOP_EXTERNAL, SKOP_RESULT, SKOP_INPUT, SKOP_CONSTANT, SKOP_DIM, SKOP_TOPK_VALUES, SKOP_TOPK_INDICES,
	SKOP_SCATTER_MAX, SKOP_SCATTER_MIN,   /* as SCATTER_ADD (iv[0] = axis), each position an index reaches the largest (smallest) of its updates, the others x's */
	SKOP_BITCAST,   /* x's bytes read as step.dtype, a dtype of the same size (round 78) */
	SKOP_REAL, SKOP_IMAG,   /* the real (imaginary) part of a complex x, in its component dtype; real of a real x: x (widen round 15) */
	SKOP_COMPLEX,   /* re + i im of two real floating point operands (broadcast), the complex dtype of their promotion (widen round 15) */
	/* the named operations (SKOP_FIRST_NAMED ..): attributes in step.attrs, each with a decomposition into the primitives above */
	SKOP_RMS_NORM, SKOP_LAYER_NORM, SKOP_SOFTMAX, SKOP_SILU, SKOP_GELU, SKOP_SOFTPLUS, SKOP_ROPE, SKOP_ROPE_TABLES,
	SKOP_ATTENTION, SKOP_ATTENTION_KV, SKOP_GATED_DELTA_RULE, SKOP_CAUSAL_CONV1D, SKOP_MATMUL_NBITS,
	SKOP_ATTENTION_GRAD,                  /* the gradients of attention (what grad() writes for it): a backend's backward kernel, else its decomposition */
	SKOP_RMS_NORM_GRAD, SKOP_SOFTMAX_GRAD, SKOP_SILU_GRAD, SKOP_ROPE_GRAD,   /* likewise: the gradients of these named operations, dy first */
	SKOP_CROSS_ENTROPY, SKOP_CROSS_ENTROPY_GRAD,   /* the cross-entropy of logits [..., V] against class indices [...] (attributes reduction, ignore_index), and its gradient */
	SKOP_ADAMW,                           /* one AdamW update of a parameter: (p, g, m, v, t) -> (p, m, v) */
	SKOP_SHARD,                           /* x itself, laid out over a device mesh: attribute axes, per dimension the mesh axis it is split along (-1: whole) */
	SKOP_PHILOX,                          /* random bits: Philox4x32-10 of a seed and a counter offset (UInt32 [shape]); one meaning on every backend */
	SKOP_SET_ROWS,                        /* pool [S, ...] with rows idx[b] replaced by rows[b] (slot pools: per-sequence state, written per row) */
	SKOP_SCAN,                            /* a loop over the leading axis of stacked tensors (sk_scan): step.body is the program of one iteration (below) */
	SKOP_WHILE_LOOP,                      /* a loop while a predicate holds (sk_while_loop): step.body computes the predicate and the next carries (below) */
	SKOP_COND,                            /* one of two branches (sk_cond): step.body computes both branches' results (below); only the chosen one runs */
	SKOP_CUSTOM_VJP,                      /* a function with a gradient of its own (sk_custom_vjp): its decomposition is the function itself */
	SKOP_CLAMP,                           /* x limited to [min, max] (attributes; NaN stays NaN): where(x < min, min, where(max < x, max, x)) */
	SKOP_CALLBACK,                        /* the binding's code on real numbers (sk_callback): no decomposition, no backend claims it; libskein runs the graph
	                                       * in parts around it and calls it between them, on the binding's thread; its results are RESULT steps */
	SKOP_TOPK,                            /* the k largest (smallest) along an axis and their indices (attributes k, axis, largest): one node of two results;
	                                       * its decomposition is TOPK_VALUES and TOPK_INDICES over the operand, which a backend computes with one sort */
	SKOP_CONV2D,                          /* x [N, C, H, W] convolved with w [O, C / groups, KH, KW] (+ bias [O]): attributes stride_h, stride_w, pad_h, pad_w,
	                                       * dilation_h, dilation_w, groups; its products at the step's matmul precision (sk_step_precision) */
	SKOP_GROUP_NORM,                      /* x [N, C, ...] normalised per sample over each of `groups` groups of channels (+ weight [C], bias [C]); attribute eps */
	SKOP_SSM_SCAN,                        /* the Mamba2 state space recurrence over T tokens: x [B, T, H, P], dt [B, T, H] (before softplus), A [H], B and C [B, T, G, N], the state [B, H, P, N] -> y [B, T, H, P], the new state */
	SKOP_CONV2D_GRAD,                     /* the gradients of conv2d (what grad() writes for it, widen round 11): dy, x, w -> dx, dw (conv2d's attributes); a backend's
	                                       * backward kernels, else the gradient of conv2d's decomposition (its definition) */
	SKOP_BATCH_NORM,                      /* (widen round 11) x [N, C, ...] normalised per channel with the batch's statistics (+ weight [C], bias [C]); attribute eps;
	                                       * results y, the mean [C] and the biased variance [C] (Float32; Float64 for Float64) */
	SKOP_BATCH_NORM_GRAD,                 /* its gradients: dy, x, weight, bias -> dx, dweight, dbias (eps); else the gradient of batch_norm's decomposition */
	SKOP_LAYER_NORM_GRAD,                 /* (widen round 13) layer_norm's gradients with a weight and a bias: dy, x, weight, bias -> dx, dweight, dbias (eps); else
	                                       * the gradient of layer_norm's decomposition (its definition) */
	SKOP_GELU_GRAD,                       /* (widen round 13) gelu's gradient: dy, x -> dx (approximate); else the gradient of gelu's decomposition */
	SKOP_COUNT
} sk_program_op;
#define SKOP_FIRST_NAMED SKOP_RMS_NORM
/* the case labels of the ten float unary operations (one operand, one float result, a derivative that is float): written once here; every switch that
 * classes them (the reference backend's evaluation, shape inference, grad, fusion, bf16 staging, the placement's and the plugins' lowering) takes
 * these, so a new unary operation is added in one place. Used as `SKOP_CASES_UNARY_FLOAT case SKOP_ADD: ...` */
#define SKOP_CASES_UNARY_FLOAT case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_COS: case SKOP_RECIPROCAL: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID:
/* the operations whose kernels in a backend take Float32 and Float16 (the unary ones, add sub mul div pow maximum, where): a BFloat16 value goes through
 * them in Float32, so graph.cpp's decomposition costs and place.c's staging count the copies of those operations alike */
#define SKOP_CASES_FLOAT_KERNEL SKOP_CASES_UNARY_FLOAT case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_WHERE:
#define SKOP_IS_NAMED(op) ((op) >= SKOP_FIRST_NAMED && (op) < SKOP_COUNT)

#define SK_DYN 1000          /* shape codes <= -SK_DYN: a dynamic dimension, the operand -v - SK_DYN */

typedef enum sk_step_kind { SK_STEP_OP, SK_STEP_INPUT, SK_STEP_PARAM } sk_step_kind;

typedef struct sk_step {
	sk_step_kind kind;
	int32_t op;                           /* SK_STEP_OP: an sk_program_op (INPUT steps say SKOP_INPUT) */
	const char *op_name;
	int32_t index;                        /* INPUT: position in run inputs; PARAM: in params; CONSTANT: in scalars */
	int32_t dtype;                        /* an sk_dtype, -1 unknown */
	int32_t ndim;                         /* -1 unknown */
	const int64_t *dims;                  /* ndim entries, -1 unknown */
	const char *const *dim_names;         /* INPUT steps with named symbolic dimensions: ndim entries (NULL for an unnamed one); else NULL */
	const int32_t *operands; uint32_t noperands;   /* earlier step indices */
	const int64_t *iv; uint32_t niv;      /* the encoding above */
	double fv;
	const char *name;                     /* EXTERNAL: the name of the node; a named operation: its name */
	const sk_attr *attrs; uint32_t nattrs;           /* EXTERNAL and the named operations: the attributes */
	bool decomposable;                    /* a named operation, or an EXTERNAL node with a decomposition (an ONNX node of an imported model): libskein
	                                         substitutes the decomposition wherever the backend does not claim the step (sk_backend.claims) */
	/* SCAN (a backend that claims it): the program of one iteration. Its INPUT steps are the iteration's values: index k < ncarry the carries, then
	 * nxs slices of the stacked operands (row i of each), then the loop-invariant operands; outputs[0 .. noutputs) are the new carries, then the
	 * values stacked into results (outputs may be INPUT steps here: a value passed through). Its CONSTANT steps are fixed values:
	 * body->scalar_values[step.index]; its PARAM steps are tensors the decompositions made (small constants): body->params[step.index]. The named operations in it are those the backend claims (libskein decomposes the others).
	 * Attributes: length, reverse (iterations length-1 .. 0; row i of a stacked result is iteration i's either way), ncarry, nxs. Operands:
	 * the initial carries, the stacked tensors ([length, ...]), the loop-invariant values. Results (RESULT steps): the final carries, then
	 * the stacked values ([length, ...]).
	 * WHILE_LOOP: the body's INPUT steps are the carries (index < ncarry), then the loop-invariant operands; outputs[0] is the predicate (a 0-d
	 * Bool) of the carries as they come in, outputs[1 .. ncarry] the next carries. The loop: while the predicate holds (and, with max_trips > 0,
	 * fewer than max_trips iterations have run), carries = the next carries. Attributes: ncarry, max_trips (-1: unbounded), counter: the carry
	 * that counts the iterations (Int64, from 0; -1: none, else the bound is that carry < max_trips). The carries after the counter are stacks
	 * that a gradient reads (set_rows of the carries at the counter): a backend may leave out of the loop every carry that no RESULT step reads
	 * but the caller's (those before the counter) and the counter. A backend translates the predicate and the next carries as two regions of one
	 * program (stablehlo.while's cond and body). Operands: the initial carries, the loop-invariant values. Results: the final carries.
	 * COND: operands: the predicate (a 0-d Bool), then the branches' operands; the body's INPUT steps are those operands (index 0 the first
	 * after the predicate); outputs[0 .. nout) are the true branch's results, outputs[nout .. 2 nout) the false branch's (attribute nout).
	 * Only the chosen branch may run (stablehlo.if). Results: the chosen branch's.
	 * A backend that does not claim WHILE_LOOP or COND never gets them: libskein runs the program in parts and drives the loop (or picks the
	 * branch) itself between the parts. */
	const struct sk_program *body;
	/* the step's place in the order the program was written (its expressions made one after another; the steps themselves are in an order of
	 * their dependencies). A backend that schedules may run the steps in this order: it keeps a gradient next to what it reads, and a layer
	 * computed again for the backward pass (activation checkpointing) next to its use */
	uint32_t made;
	/* integer and Bool steps (has_range 1): every value lies in [lo, hi]. libskein's static analysis (value_ranges(), round 73) from the shapes,
	 * the program's literal values (FULL, ARANGE) and the dtype bounds; an integer CONSTANT (a value passed at run time) by its sign and bit
	 * length, which the plan key says for a backend with SK_BACKEND_CONST_PARAMS (its plan serves 5 and 6, not 9; another backend's plan
	 * serves every value and must not rely on a CONSTANT's range). has_range 2: the arithmetic's own values lie in [lo, hi],
	 * which leaves the dtype's range (the result wraps: its values are the dtype's). 0: not an integer or Bool step. In a stage's program an
	 * operand computed elsewhere keeps the range of the step it comes from */
	int32_t has_range;
	int64_t lo, hi;
	/* (compiler round 4) a program of a plan made for a bound (SK_BACKEND_BOUNDED_SHAPES): its sizes are those at the bound, and these say which
	 * of them follow the program's token count N (sk_program.dim_classes): dim_class[a] the class of axis a's size (-1: fixed; ndim entries),
	 * iv_class[k] that of the encoding's entry k (-1: fixed; niv entries). NULL: every size of the step is fixed. sk_program_sized() gives the
	 * program at another N */
	const int32_t *dim_class;
	const int32_t *iv_class;
} sk_step;

typedef struct sk_dim_range { const char *name; int64_t min, typical, max; } sk_dim_range;

/* (compiler round 4) a class of sizes of a plan made for a bound: every size of the class is c0 + c1 N + c2 N^2 for the run's token count N
 * (the one named dimension of the program left free), lo .. hi over the runs the plan serves (N from the program's n_lo to n_hi) */
typedef struct sk_dim_class { int64_t c0, c1, c2; int64_t lo, hi; } sk_dim_class;

typedef struct sk_program {
	uint32_t nsteps; const sk_step *steps;
	uint32_t nparams;                     /* captured tensors */
	/* compile() of a backend with SK_BACKEND_CONST_PARAMS only (else NULL): the captured tensors (borrowed; read-only ones may become
	 * constants of the plan), and the mapped file each one comes from (NULL entries when it does not). */
	const DLManagedTensorVersioned *const *params;
	const char *const *param_paths; const uint64_t *param_offsets;
	uint32_t ninputs, nscalars;
	uint32_t noutputs; const int32_t *outputs;       /* steps whose values the run returns (operations only) */
	uint32_t ndim_ranges; const sk_dim_range *dim_ranges;   /* sk_graph_with_dimensions() */
	/* (compiler round 4) a plan made for a bound (SK_BACKEND_BOUNDED_SHAPES): the classes the steps' dim_class and iv_class name, and the token
	 * count's range: the program is at n_hi (the bound); a run gives N in n_lo .. n_hi. 0 classes: a program of fixed sizes */
	uint32_t ndim_classes; const sk_dim_class *dim_classes;
	int64_t n_lo, n_hi;
	const struct sk_scalar *scalar_values;           /* the body of a SCAN step: the values of its CONSTANT steps (fixed); else NULL */
	/* compile(): the precision (sk_precision, 1 .. 3, resolved) of the Float32 products that do not say their own (MATMUL iv[0], a named operation's
	 * attribute `precision`); a scan's body has the enclosing program's. A backend that cannot meet it for a product does not support (or claim) it. */
	int32_t matmul_precision;
	/* compile(): the rest of the resolved policy (sk_prefer; deterministic: run to run identical results asked for; fused_kernels: kernels with a
	 * tolerance contract instead of the decomposition's exact steps are allowed, e.g. cuDNN's fused attention). A scan's body: the enclosing program's. */
	int32_t prefer;
	int32_t deterministic;
	int32_t fused_kernels;
	/* the numerics of the program's activation quantisations (a cast to Q8_1 that casts read back: llama.cpp's numerics): SK_NUMERICS_*, resolved
	 * for the device the program runs on. libskein applies them before compile(): with SK_NUMERICS_EXACT the backend gets the program without those
	 * casts (each read-back is the quantised value's source); otherwise the casts are there (SK_NUMERICS_LLAMACPP: as they say; SK_NUMERICS_MIXED:
	 * a product may also read the quantised value's source instead). */
	int32_t numerics;
	/* (compiler round 1) claims() and compile(): the device the program will run on (one of the backend's device names: "ggml-cuda:0"), when
	 * libskein knows it (a stage of a placement, a graph bound to one device); NULL: the backend's default device. A claim may depend on it
	 * (a generated kernel runs only where the backend can launch it) */
	const char *device;
	/* (cleanup 6) compile(), for a device with SK_DEVICE_MAPPED_LOOKUPS: per captured tensor (nparams entries) 1 where libskein keeps it in host
	 * memory and the backend reads the rows its takes look up where they are (a table the program only looks rows up in, at indices that are the
	 * program's inputs: libskein's decision, mapped_params()); 0: the backend holds it as it holds the other weights. NULL: none. A backend that
	 * cannot read one so (its dtype, its size) holds it as a weight */
	const uint8_t *param_mapped;
} sk_program;

#define SK_NUMERICS_AS_WRITTEN 0   /* the casts as the graph has them (the default) */
#define SK_NUMERICS_EXACT 1        /* removed */
#define SK_NUMERICS_LLAMACPP 2     /* kept */
#define SK_NUMERICS_AUTO 3         /* under the prefer 'speed' on a device with SK_DEVICE_Q8_1_PRODUCTS: mixed (below); elsewhere exact (resolved per device) */
#define SK_NUMERICS_MIXED 4        /* kept, and the backend may run each product of a quantised activation with whatever kernel is fastest for its weight
                                    * type, shape and rows, under any contract (llama.cpp's integer products, or a float product of the activation's
                                    * source): results may depend on the rows a run has */

/* the precision of a product step (MATMUL, or a named operation with the attribute `precision`) in program p (the enclosing program for a scan's body) */
static inline int32_t sk_step_precision(const sk_program *p, const sk_step *s)
{
	int32_t v = 0;
	if (s->op == SKOP_MATMUL && s->niv > 0) v = (int32_t)s->iv[0];
	for (uint32_t i = 0; i < s->nattrs; i++) if (s->attrs[i].kind == SK_ATTR_INT && s->attrs[i].name && s->attrs[i].name[0] == 'p' && !strcmp(s->attrs[i].name, "precision")) v = (int32_t)s->attrs[i].u.i;
	return v > 0 ? v : (p && p->matmul_precision > 0 ? p->matmul_precision : SK_MATMUL_PRECISION_DEFAULT);
}

/* (compiler 4) autocast's lower precision, libskein's one rule: Float16 where the model's low-precision weights are Float16 (values of two and more
 * dimensions that the graph is given, its inputs and captured tensors: a Float16 one and no BFloat16 one), as torch computes a model loaded in
 * float16 (torch_dtype=float16); BFloat16 otherwise (torch's autocast default). f16, bf16: whether such a value of that dtype is there. A backend's
 * lower-precision kernels follow it (ggml-cuda's attention at 'medium': BFloat16 as flash, or the Float16 kernels) */
static inline int32_t sk_low_dtype(int f16, int bf16) { return f16 && !bf16 ? SK_FLOAT16 : SK_BFLOAT16; }
/* the rule for program p: its inputs and captured tensors */
static inline int32_t sk_program_low_dtype(const sk_program *p)
{
	int f16 = 0, bf16 = 0;
	for (uint32_t i = 0; p && i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		if (s->kind == SK_STEP_OP || s->ndim < 2) continue;
		f16 = f16 || s->dtype == SK_FLOAT16;
		bf16 = bf16 || s->dtype == SK_BFLOAT16;
	}
	return sk_low_dtype(f16, bf16);
}

/* The value of a CONSTANT step for one run: i for Bool and integer dtypes (and kinds), d for floating and complex dtypes. */
typedef struct sk_scalar { int64_t i; double d; } sk_scalar;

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
 *     run and leave those slots NULL; libskein takes ownership of nothing. complete(c, SK_E_UNSUPPORTED, ...) asks libskein to make
 *     the run again synchronously with run() on the thread that collects the job (a backend words some errors there, or hands the
 *     run to the reference backend). Destinations given by libskein
 *     (outputs[i] != NULL on entry) may contain partial data and are reported as unspecified.
 *   - The plan stays valid while any of its runs is in flight: libskein calls free_plan() only after every run of
 *     that plan has completed.
 *
 *  Completion
 *   - complete() is called exactly once per run_async that returned SK_OK, from any thread, as the backend's last action for that run.
 *     After it returns, `done` and everything listed above are invalid for the backend.
 *   - A run_async that returns another status does not start a run and must not call complete(); SK_E_UNSUPPORTED means "not a run
 *     this backend does asynchronously": libskein runs it with run() instead.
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
	/* Reports the failure of a synchronous call (compile, run, transfer ...): stores status and message as the error of the calling
	 * thread and returns status, so `return host->fail(SK_E_BACKEND, msg);`. */
	sk_status (*fail)(sk_status status, const char *message);
	/* A warning or notice for the user (level: an sk_hint_level). During a call that libskein makes for sk_run() it goes to the hint
	 * function of that context (PHP: E_WARNING / E_NOTICE), otherwise it is dropped (SKEIN_DEBUG=1: stderr). */
	void (*log)(int level, const char *message);
	const char *(*cache_dir)(void);       /* where the plugin may keep compiled artefacts (keyed by its own hashes) */
	/* fail() with a structured detail (JSON, see sk_error.detail) */
	sk_status (*fail_detail)(sk_status status, const char *message, const char *detail);
	/* The value ranges of p's steps (sk_step.has_range, lo, hi) computed again with p's integer inputs and CONSTANT scalars of no range but
	 * their dtype's taken within [-input_bound, input_bound] (a backend that checks them when a run passes them: ggml's Float32 integers), and
	 * captured integer tensors in host memory by their values (p->params); has, lo, hi: nsteps entries */
	void (*value_ranges)(const sk_program *p, int64_t input_bound, int32_t *has, int64_t *lo, int64_t *hi);
	/* (archs round 10) the bytes of host memory the process may still take (its cgroup's cap or the machine's, less what it holds), as the
	 * placement reads it; UINT64_MAX: unknown. A backend in host memory checks a plan's allocations against it before it makes them */
	uint64_t (*host_memory_left)(void);
	/* (tp round 1) the bytes a plan being compiled on this thread may still allocate on a device (backend name, the backend's device name) under
	 * the budget of the project it is compiled for: the budget of the device's physical device less what the project's graphs hold there;
	 * UINT64_MAX: no budget. A backend checks the weights and the temporaries it is about to allocate against it (and against what is free on
	 * the device: its own reading) before it allocates them: a budget is a limit on what the process takes from the device (on a GPU shared with
	 * other processes, more than the budget may well be free) */
	uint64_t (*device_memory_left)(const char *backend, const char *device);
	/* (cleanup round 1) the threads a computation on the host takes: the physical cores among the processors the process may run on (its affinity:
	 * numactl, taskset, a container's cpuset), at most what its cgroup's CPU quota gives. A backend's default for its host threads */
	uint32_t (*host_threads)(void);
	/* the project the call being made belongs to, as an opaque id (0: none known): a backend that keeps an error of a deferred run for the project whose run it was (one plan serves
	 * the projects that run a graph) reads it in the calls libskein makes (a run), and keeps it with what the run wrote for the reads that come without one */
	uint64_t (*run_owner)(void);
} sk_host_api;

/* ---- a backend ---- */
typedef enum sk_device_kind { SK_DEVICE_KIND_UNKNOWN = 0, SK_DEVICE_KIND_CPU = 1, SK_DEVICE_KIND_GPU = 2 } sk_device_kind;

/* A backend's device. struct_size: sizeof(sk_backend_device) as the plugin was built (libskein reads the fields the plugin has and takes
 * the others as 0, so fields can be added at the end). The array a backend's devices() hands out has elements of struct_size bytes. */
typedef struct sk_backend_device {
	uint32_t struct_size;
	const char *name;                     /* "ggml-cuda:0", "ggml-vulkan:0" (unique among the devices of all backends, "cpu" for the host) */
	const char *physical_id;
	int32_t dlpack_device_type, dlpack_device_id;
	uint64_t memory_bytes;
	bool host_accessible;
	uint32_t flags;                       /* SK_DEVICE_* */
	uint32_t kind;                        /* sk_device_kind: what computes there (the DLPack type says whose memory: a plugin's own devices are
	                                       * kDLExtDev whatever they are). The default project runs a graph that names no device on a GPU, else
	                                       * on a CPU device of a backend other than the reference backend (round 97) */
	uint64_t free_memory;                 /* bytes free when the backend found the device (0: not known) */
	uint32_t max_in_flight;               /* (round 104) the runs a project may have in flight on it at once (0, 1: one; it waits for the run to
	                                       * end before the next starts). More: the backend queues them itself, in order (the node backend: a
	                                       * skein-node's device, its runs sent while it computes one, so the link's latency overlaps its compute) */
	uint32_t value_alignment;             /* (widen round 12) the bytes each value a compiled plan makes on the device is rounded up to (ggml: its buffer
	                                       * type's alignment, 128 on ggml-cuda, 32 on ggml-cpu); the placement counts it per value (0: not known) */
	uint64_t max_value_elements;          /* (cleanup) the most elements one value a plan makes on the device may have (ggml: 2^31 - 1, which its kernels index
	                                       * with 32 bits); 0: no limit. A step no target can run whose result is that large is a plan that does not fit */
} sk_backend_device;

#define SK_DEVICE_EMULATED_F32_PRODUCTS 2u  /* its Float32 products above matmul precision 'medium' are emulated (operands split into parts and several
                                              products, or products in parts of a few rows): temporaries of the operands' and the result's size that the
                                              placement's estimate counts for each such product (round 59) */
#define SK_DEVICE_MAPPED_LOOKUPS 4u         /* (round 96) the backend reads a table that a program only looks rows up in where it is in host memory (mapped
                                              for the device; the rows gathered there by indices on the device): libskein keeps no lookup front for it,
                                              for a table of SK_MAPPED_LOOKUP_MIN_BYTES or more */
#define SK_MAPPED_LOOKUP_MIN_BYTES (64ull << 20)   /* (round 96) the smallest table mapped: registering a table maps whole pages, and a smaller
                                              one shares its pages with other allocations of the heap (an input that starts in them and ends past
                                              them makes CUDA's copies of it fail: "invalid argument"); a table this large is in a mapping of its own
                                              (a file's, or an allocator's mmap). Smaller tables keep libskein's lookup front */
#define SK_DEVICE_UNAVAILABLE 32u           /* (compiler 4) the device did not start (its first plan or buffer: a backend starts a device then, not when it lists
                                              it). Set by the backend once, never cleared within the process; the backend's error of the start says why.
                                              libskein's automatic choices leave it out (the default device, the default project's device, a placement's
                                              targets, the budgets' devices); a device named explicitly still reaches the backend, whose compile and
                                              buffers fail with that error. (An added flag: SKEIN_PLUGIN_ABI_VERSION unchanged, an older libskein
                                              ignores it, an older plugin never sets it) */
#define SK_DEVICE_HOLDS_64BIT_AS_32 16u     /* a Float64 or Complex128 value on this device is held as Float32 (Complex64): not exactly (ggml); a tensor of those dtypes stays where it
                                              * is in host memory: libskein never makes it resident there. Not set: the device holds them exactly */
#define SK_DEVICE_DEFERRED_RUNS 8u          /* (cleanup round 1) run_deferred() defers runs on this device: a run whose results stay there returns once
                                              it is queued, so a run queued after it reads them there without the host waiting (a decode loop keeps its
                                              token on the device). Without it run_deferred() is run() there */
#define SK_DEVICE_Q8_1_PRODUCTS 1u         /* the device multiplies block-quantised weights by Q8_1-quantised activations with integer kernels, faster
                                              than its exact products: under the prefer 'speed', the numerics 'auto' keep a program's activation
                                              quantisations (sk_program.numerics) on it */

#define SK_BACKEND_STATIC_SHAPES 2u        /* compile() gets the program specialised to the input shapes of the runs: every dimension that follows from
                                              them is known, and the shape operands of reshape, broadcast_to, full, arange and slice that were values
                                              computed from shapes are constants. One plan per input shape signature (a backend that compiles static
                                              code: no shape arithmetic and no values read back at run time; ggml) */
#define SK_BACKEND_SPECIALIZE_SYMBOLIC 4u  /* as SK_BACKEND_STATIC_SHAPES, for programs with symbolic dimensions only (a fixed-shape program is compiled
                                              as it is): the backend runs dynamic shapes, but chooses its kernels by the shapes, so a model over T tokens gets a plan per T; the plans share the weights */
#define SK_BACKEND_BOUNDED_SHAPES 8u        /* (compiler round 4) with SK_BACKEND_STATIC_SHAPES: a program whose one free symbolic dimension is named and bounded
                                              (sk_graph_with_dimensions(); another named dimension of size 1 in a run is specialised) is compiled ONCE, at the
                                              bound: compile() gets it with every size at the bound and the classes of the sizes that follow the token count
                                              (sk_step.dim_class, iv_class); run() gets inputs of any count within the bounds, and the backend makes what it
                                              needs for that count itself from sk_program_sized() (ggml: the graph built again, no compile). Its plan_memory
                                              is the memory at the bound. Without the flag such a program is specialised per input shape signature */
#define SK_BACKEND_CONST_PARAMS 1u         /* compile() may bake the values of read-only captured tensors into the plan: plans are then shared
                                              only by programs that capture the same memory, and the plan holds those tensors */

struct sk_plan_memory;
typedef struct sk_backend {
	uint32_t struct_size;
	const char *name;                     /* "ggml", "pjrt", "reference", ... */
	int32_t priority;                     /* the highest priority that can run a graph wins when nothing else decides */
	uint32_t flags;                       /* SK_BACKEND_* */
	void *state;

	sk_status (*devices)(void *state, const sk_backend_device **out, size_t *count);

	/* Optional: can this backend run the program as it is (dtypes, operations, external nodes)? Called during selection; must be cheap
	 * and deterministic. false: libskein falls back to another backend unless this one was named explicitly (then an error with `why`). */
	bool (*supports)(void *state, const sk_program *program, char *why, size_t whylen);

	/* Compile a program. Options: "key=<json>" from sk_backend_spec. Returns an opaque plan; the program stays valid until free_plan(). */
	sk_status (*compile)(void *state, const sk_program *program, const char *const *options, size_t noptions, void **plan_out);
	void (*free_plan)(void *state, void *plan);   /* only when no run of the plan is in flight */

	/* Optional: memory the plan needs on its device beyond inputs/outputs (weights, workspace, arenas): for honest placement. */
	sk_status (*plan_memory)(void *state, void *plan, uint64_t *bytes);

	/* Run. Tensors are DLPack (host memory or the backend's devices). outputs[i] NULL: the backend allocates and hands the result over;
	 * non-NULL: it writes the result into that tensor (may be strided, may alias an input or a param: the result must be the one a
	 * computation that finished before anything was written gives). SK_E_UNSUPPORTED before doing anything: libskein runs this call on
	 * the reference backend instead (host tensors only), e.g. for empty tensors. run_async may be NULL. */
	sk_status (*run)(void *state, void *plan, const DLManagedTensorVersioned *const *params,
	                 const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars,
	                 DLManagedTensorVersioned **outputs);
	sk_status (*run_async)(void *state, void *plan, const DLManagedTensorVersioned *const *params,
	                       const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars,
	                       DLManagedTensorVersioned **outputs, sk_completion *done);
	void (*cancel)(void *state, void *plan, sk_completion *done);   /* best effort; may be NULL; see the contract above */

	/* Optional transfers: a new tensor on dst_device (one of this backend's devices, or "cpu"); and copies into an existing tensor.
	 * SK_E_UNSUPPORTED when the tensors are not this backend's (libskein then asks the next backend that lists the device). */
	sk_status (*transfer)(void *state, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **dst_out);
	sk_status (*copy)(void *state, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src);

	void (*shutdown)(void *state);


	/* Optional: does this backend run the step (a named operation or an EXTERNAL node) whole, as a kernel of its own or as part of a fusion
	 * with the steps around it? Called with the program the backend will get, for each such step; must be deterministic. A named operation
	 * that is not claimed is replaced by its decomposition before compile() (and claims are asked again on the result); an EXTERNAL node
	 * without a decomposition that no backend claims cannot run. false: why says the reason (no kernel, attributes or dtypes out of
	 * range, a fusion partner missing). NULL: the backend claims nothing. */
	bool (*claims)(void *state, const sk_program *program, uint32_t step, char *why, size_t whylen);
	/* Optional: the groups of steps the backend runs as one pattern (an argmax written in primitives, a fusion): unit_of[i] = an id shared by the
	 * steps of a group, -1 for the others (the array arrives filled with -1). A placement keeps a group in one stage and asks supports() about the
	 * group as a whole, never about one of its steps alone. NULL: no groups. */
	void (*units)(void *state, const sk_program *program, int32_t *unit_of);
	/* Optional: what the backend knows of a plan, as a JSON object (sk_graph_stats' "backend_info"): written into buf (n bytes), NUL-terminated.
	 * (compiler 4) An object longer than n - 1 bytes is cut there (buf filled): libskein then asks again with more room, so a backend never
	 * leaves parts out to fit */
	void (*plan_info)(void *state, void *plan, char *buf, size_t n);
	/* Optional: the part of plan_memory that the plan shares with this backend's other plans on the same device (one buffer that each plan
	 * uses in turn while it runs): a device holds the largest of these once, not their sum. NULL: nothing is shared. */
	sk_status (*plan_memory_shared)(void *state, void *plan, uint64_t *bytes);
	/* Optional: plan_memory by kind (projects: docs/design/project.md). weights + working = plan_memory. The arrays stay valid until the
	 * calling thread's next call. Called before each run of a graph in a project with budgets, possibly while the plan runs on another thread. */
	sk_status (*plan_memory_kinds)(void *state, void *plan, struct sk_plan_memory *out);
	/* Optional: move the plan's weights (and those of every plan that shares them) to where (SK_RESIDE_*; SK_RESIDE_SPILL: as DROP, then the
	 * bytes kept in host memory written to a file in spill_dir and freed). A run of any of those plans brings them back to the device first. */
	sk_status (*plan_reside)(void *state, void *plan, int where, const char *spill_dir);
	/* Optional: move a device tensor of this backend (its DLPack data pointer, as a run was given it) to host memory, freeing its device memory
	 * (where SK_RESIDE_HOST), or back (SK_RESIDE_DEVICE); *bytes: what moved. Any later use of the tensor brings it back first. SK_E_UNSUPPORTED: not
	 * one of its device tensors, or one whose memory is the host's. Projects (step 7): the idle state of a lower-ranked graph. */
	sk_status (*tensor_reside)(void *state, const void *data, int where, uint64_t *bytes);
	/* Optional (round 96): run, as run(), for a call with SK_RUN_DEFER: when every result stays on a device of this backend, return once the work
	 * is queued there; the tensors it reads and writes are then the backend's to wait for (a read or write of them from the host, a copy, freeing
	 * them waits for this run). Otherwise exactly run(). NULL: run() */
	sk_status (*run_deferred)(void *state, void *plan, const DLManagedTensorVersioned *const *params,
	                          const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars,
	                          DLManagedTensorVersioned **outputs);
	/* Optional (round 96): a waitable that becomes readable when the deferred runs that write the tensor (its DLPack data pointer, as a run was
	 * given it) are done: *fd an eventfd or pipe end the caller closes, or -1 (nothing pending). SK_E_UNSUPPORTED: not this backend's tensor */
	sk_status (*tensor_ready)(void *state, const void *data, int64_t *fd);
	/* Optional (archs round 10): whether the device multiplies a captured block-quantised weight of dtype (an SK_* block type) as it is, in its
	 * blocks, for program p's products of it (p's numerics, prefer and deterministic): 1 yes, 0 it holds a dequantised copy (the cast's dtype),
	 * -1 unknown. The placement counts the weight's dequantisation at its block size under the numerics that keep activation quantisations
	 * (llama.cpp, mixed, auto under speed) only where this does not say 0 (ggml-cpu held a K-quant model as Float32 where 4.9 of 32 GB were
	 * estimated: killed by the memory cap while compiling). NULL: as -1 */
	int32_t (*weight_as_is)(void *state, const char *device, int32_t dtype, const sk_program *p);
	/* Optional (widen round 12): for the placement's estimate, what the backend uses on `device` (one of its device names) beyond the program's
	 * values while it runs each step (program->nsteps of them): bytes[i] the most memory of values that are no step's results alive while step
	 * i runs (its lowering's copies, index conversions and intermediates, as the backend's allocator lays them out), scratch[i] what its own
	 * kernels keep for step i outside that memory (a device's one buffer, kept: a stage needs the largest of its steps'). UINT64_MAX in bytes:
	 * not known (a step it cannot run as it is: libskein's own rules count it). At the program's shapes and the backend's default options.
	 * *graph_bytes (may be NULL): what the backend's allocator lays out the values of a plan of the whole program in on the device (its own
	 * figure, not a re-derivation), 0 if not known; a stage of the whole program is estimated at least that plus its scratch.
	 * *own_bytes (may be NULL; widen round 15): what such a plan holds besides its weights, the program's values and inputs: tensors of its own
	 * (small constants it makes), alive while every step runs; counted in *graph_bytes too.
	 * SK_E_UNSUPPORTED: none known */
	sk_status (*step_workspace)(void *state, const sk_program *program, const char *device, uint64_t *bytes, uint64_t *scratch, uint64_t *graph_bytes,
		uint64_t *own_bytes);
	/* Optional (memory limits are guidance): give back the memory the backend keeps for the graph's values between runs (plan_memory_shared and the
	 * plan's own part of working memory), now that no run of the plan is in flight: the device holds only the weights and state until the next run, which
	 * allocates it again. Called after a run on a device whose cap the plan's weights, state and working memory together exceed. */
	sk_status (*release_working)(void *state, void *plan);
	/* Optional (compiler round 3): whether the backend runs generated kernels ("skein.kernel" steps, below) on `device` (NULL: a program that
	 * names none) as things are now: false, and libskein forms no fusion groups for a program there (they would each be refused by claims() and
	 * decomposed again: the same program, made the long way); true: it may claim them (claims() still decides for each). Without the function
	 * libskein forms the groups and asks. *why (may be NULL, whylen bytes): when false, the reason */
	bool (*runs_kernels)(void *state, const char *device, char *why, size_t whylen);
	/* Optional (may be NULL; a struct too small to hold it has none): the steps of `program` (its sizes known, its device named or not) that the
	 * backend computes inside an operation of its own that spans several steps (the argmax skein-std writes with max, equal and where, which
	 * ggml computes in one pass, or together with the product before it). taken[i] is set to 1 for each such step (nsteps bytes, zero on entry);
	 * returns how many. libskein's fusion leaves those steps as they are: a generated kernel over some of them would hide the operation from the
	 * backend, which would then compute the rest step by step (a decode step of 16 rows lost a third of its speed that way). Without the
	 * function fusion takes every step it can. */
	uint32_t (*own_steps)(void *state, const sk_program *program, uint8_t *taken);
	/* Optional (compiler round 8; both or neither): compile() in two halves, for a placement that fits memory budgets with the plan's own figures
	 * and not with an estimate of them. compile_begin() makes the plan and lays it out as compile() would, with the same options, and takes no
	 * memory on the device for it: plan_memory_kinds() of that plan says what the finished plan will hold (its weights, and its working memory
	 * as the backend's allocator lays it out), and nothing else may be asked of it. compile_finish() completes it (the plan is then compile()'s);
	 * free_plan() drops it, begun or finished. The program (and its params, for a backend of SK_BACKEND_CONST_PARAMS) must be the same and alive
	 * at both calls. Errors as compile()'s. */
	sk_status (*compile_begin)(void *state, const sk_program *program, const char *const *options, size_t noptions, void **plan);
	sk_status (*compile_finish)(void *state, void *plan);
	/* Optional (compiler round 11): the revision of the backend's copies between host and device memory (transfer()), raised whenever that
	 * path changes speed. The rates libskein measures over it and remembers (a placement's link, up and down) are kept under this number,
	 * so a rate measured with another path is not read: it is measured again. 0 or absent: unversioned (remembered as before). */
	uint32_t transfer_revision;
	/* Optional (cleanup 4): a device's memory as it is now, read when asked (a placement asks before a run's plan, not at every run): *free_now the
	 * bytes free on it (0: not known; free_now NULL: not asked, reading it is a driver call: a backend reads it the cheapest way it has),
	 * *temporaries and *fixed what it holds for the temporaries of its plans' runs and for the backend itself (sk_plan_memory's fields, the
	 * device's figures, no plan needed; SK_MEMORY_UNKNOWN where the backend cannot say). libskein's room for a plan (memory.cpp device_room()) is
	 * what is free and what the plan's own stages there give back; without the function, the device's memory */
	sk_status (*device_memory)(void *state, const char *device, uint64_t *free_now, uint64_t *temporaries, uint64_t *fixed);
	/* Optional (compiler 4): make the plan's runs of these sizes fast from the first one (sk_graph_ready_async()), with the arguments of run().
	 * What a backend needs for that is its own: the plan of a run's count made (a plan for a bound, SK_BACKEND_BOUNDED_SHAPES), and where runs are
	 * captured and replayed (CUDA graphs) the runs that capture it. It may run the plan with these arguments: libskein's caller gives inputs and
	 * destinations whose runs change nothing it reads; with runs 0 it runs nothing (only what it makes without running: a count's plan). Without
	 * the function libskein only compiles the plan. Errors as run()'s */
	sk_status (*ready)(void *state, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs,
	                   const sk_scalar *scalars, DLManagedTensorVersioned **outputs, int runs);
	/* Optional (cleanup): the option keys compile() reads, NULL-terminated, the array static. A project's option no backend names (and libskein and
	 * the policy do not read) is an error that names the key and the accepted ones, as an unexpected keyword is in PyTorch. NULL, or a struct too
	 * small to hold it: the backend's options are not checked (a backend that forwards them, as the node's). */
	const char *const *option_keys;
	/* Optional (compiler 4): the dtype each step of `program` is computed in by the backend's implementation, where it is another than the step's
	 * own: dtypes[i] (nsteps entries, -1 on entry) set to it, the operands read and the result written in that dtype and rounded to the step's
	 * own after (ggml's element-wise operations compute a BFloat16 step in Float32). Returns how many it set. libskein makes those conversions
	 * steps of the program before fusion (the operands cast to the dtype, the step computed in it, its result cast back), so that fusion and the
	 * folds of casts see them, as PyTorch Inductor sees autocast's casts; the backend then finds the operands it computes from. A fact about the
	 * backend's kernels on the program's device: nothing is set where it computes a step as written. Without the function, steps as written */
	uint32_t (*compute_dtypes)(void *state, const sk_program *program, int32_t *dtypes);
} sk_backend;

typedef struct sk_plan_memory {
	uint32_t struct_size;
	const char *device;                   /* the plan's device: one of the backend's device names */
	uint64_t weights;                     /* weight memory the plan reads on the device (whether another plan holds it too or not) */
	uint64_t working;                     /* the rest of plan_memory: its graph's values (plan_memory_shared) and small inputs of its own */
	const uint64_t *weight_ids;           /* the weight buffers it reads: an id each (never reused in the process), and their bytes: */
	const uint64_t *weight_bytes;         /* the same buffer in two plans has the same id (counted once on a device) */
	size_t nweights;
	bool resident;                        /* every one of them is on the device now */
	const uint64_t *weight_droppable;     /* per buffer: its bytes that SK_RESIDE_DROP reads again from a captured tensor (a mapped file) */
	const uint64_t *weight_host;          /* per buffer: the bytes it keeps in host memory while away (0: on the device, or spilled) */
	/* (cleanup 3) what the device holds besides the plans' buffers; the caller sets both to SK_MEMORY_UNKNOWN before asking, and a backend that
	 * cannot say leaves them so. Measured where the backend can, its own bound where it cannot */
	uint64_t temporaries;                 /* what the device holds for the temporaries of its plans' runs (pools, libraries' workspaces, kernels' scratch,
	                                       * CUDA graphs), kept between runs: the device's figure, shared by its plans (counted once a device, the largest
	                                       * of its plans'), and for a plan that has not run there at least its own bound */
	uint64_t fixed;                       /* what the device holds for the backend itself before any plan (a CUDA context): once a device */
} sk_plan_memory;
#define SK_MEMORY_UNKNOWN UINT64_MAX

/* ---- generated kernels (compiler round 1; skeinlang/LANGUAGE.md, "Code generation for the kernel level") ----
 *
 * libskein forms kernels from parts of a graph (a SkeinLang foreach over rows, lowered): an EXTERNAL step named "skein.kernel" with a
 * decomposition (the part as primitives, which every backend that does not claim the step runs). A backend that claims it launches the kernel
 * itself, on the device the program runs on. Its attributes:
 *   source   (string) the kernel in Slang, one compute entry point `entry`; it reads operand i through LD_<i>(offset) and writes result j through
 *            ST_<j>(offset, value), and declares its parameters with SK_PARAMS: sk_kernel_compile() defines those for the target and for the
 *            dtypes the backend holds the values in
 *   entry    (string) the entry point's name
 *   threads  (int) threads of a group (one group per row); rows (int) the groups (the rows of the foreach)
 *   shared   (int) the bytes of shared memory a group uses (a device with less cannot run it)
 *   out_elems (ints) the elements of each result; out_dtypes (ints) the dtype of each result
 *   label    (string) what it is, for explain() ("8 rows, 256 threads a row, from file.skein:3:9: 2 reductions, 0 scans, 4 operands")
 * Operands: the step's operands, contiguous and row-major (dense, in the dtype the backend holds each in); results: the RESULT steps, contiguous.
 * Each result is a value of its own: the backend frees it after its own last reader, not the last reader of any of them (libskein's rule
 * for the memory a group may take, and its estimate of a plan's memory, count them so).
 * The kernel's parameters are pointers, in that order: the operands, then the results. */
typedef struct sk_kernel_target {
	uint32_t struct_size;
	const char *target;                   /* "cuda" (PTX), "spirv" (a Vulkan compute shader, entry point "main", its parameters a push constant block of 64-bit
	                                       * device addresses, 8 bytes each in order), later "metal" */
	const char *arch;                     /* the device's architecture as the target names it ("sm_86"); for "spirv" the numerics the device keeps, a comma separated
	                                       * list: "denorm" (Float32 denormals preserved), "infnan" (infinity, NaN and signed zero preserved); NULL: the target's default */
	const char *device_key;               /* identifies the device for the cache (its name and driver); NULL: none */
	const int32_t *held;                  /* per operand, then per result: the sk_dtype the backend holds the value in (Bool as Float32 ...) */
	size_t nheld;
} sk_kernel_target;
typedef struct sk_kernel_code {
	void *code; size_t size;              /* the compiled kernel (PTX text, NUL-terminated, for "cuda"); freed with sk_kernel_code_free() */
	double compile_ms;                    /* the time Slang took (0: from the cache) */
	bool cached;                          /* read from the on-disk cache (SKEIN_CACHE_DIR/kernels) */
} sk_kernel_code;
/* the kernel `source` (the step's attribute) compiled for the target. SK_E_UNSUPPORTED: libskein was built without Slang, or Slang's library is not
 * found at run time (bundled beside libskein; SKEIN_SLANG_LIB overrides), or the target is not one Slang compiles for here; the error message says which */
SK_API sk_status sk_kernel_compile(const char *source, const char *entry, const sk_kernel_target *target, sk_kernel_code *out);
SK_API void sk_kernel_code_free(sk_kernel_code *code);
/* whether kernels can be compiled for the target here (Slang found and it has the target): SK_OK, else why (the thread's error) */
SK_API sk_status sk_kernel_available(const char *target);

/* (round 104) A registered backend by name ("ggml"), for a process that hosts programs itself (skein-node runs the programs a remote libskein
 * sends it with the backends here); the first call loads the plugins (SKEIN_PLUGIN_PATH). NULL: no such backend. Valid until sk_shutdown(). */
SK_API const sk_backend *sk_backend_get(const char *name);

/* The plugin entry point. Return SK_OK after registering zero or more backends via `register_backend` (the structure and the strings
 * it points to are copied). */
typedef sk_status (*sk_register_backend_fn)(const sk_backend *backend);
typedef sk_status (*skein_plugin_init_fn)(const sk_host_api *host, sk_register_backend_fn register_backend);
/* exported symbol name: "skein_plugin_init" */

/* (ternary round 5) A captured tensor that libskein folded (computed once from read-only weights and constants: a derived weight) keeps the
 * program it was computed from: sk_fold_recipe gives it (NULL for any other tensor), with one output, its params, param_paths and
 * param_offsets set (the weights it reads and the files they are views of), and scalar_values (its constants). A backend that cannot read
 * the tensor itself (a skein-node, another machine) sends the recipe instead, and sk_program_evaluate there computes the same value from its
 * own copy of the files: on the host, by the reference backend, bit for bit what libskein computed. *out: a host tensor, handed over. */
/* (compiler round 4) a plan's program made for a bound (sk_program.ndim_classes > 0) at the token count of a run: the token count from the inputs'
 * sizes (inputs[k] for INPUT step index k; their axes of a class), every size of a class evaluated at it, the integer ranges made again (those of
 * CONSTANT steps kept). *n_out (may be NULL): that count. SK_E_VALUE: the inputs' sizes are no count of the program's range,
 * or disagree. The result is valid until sk_program_sized_free(); it points into p for everything else (p must stay alive) */
typedef struct sk_sized_program { sk_program p; void *internal; } sk_sized_program;
SK_API sk_status sk_program_sized(const sk_program *p, const DLManagedTensorVersioned *const *inputs, int64_t *n_out, sk_sized_program **out);
SK_API void sk_program_sized_free(sk_sized_program *sp);
/* (compiler round 4) the token count of a run of such a program (as sk_program_sized() finds it), without making the program */
SK_API sk_status sk_program_count(const sk_program *p, const DLManagedTensorVersioned *const *inputs, int64_t *n_out);
SK_API const sk_program *sk_fold_recipe(const DLManagedTensorVersioned *t);
SK_API sk_status sk_program_evaluate(const sk_program *p, const DLManagedTensorVersioned *const *params, DLManagedTensorVersioned **out);

#ifdef __cplusplus
}
#endif
#endif /* SKEIN_PLUGIN_H */
