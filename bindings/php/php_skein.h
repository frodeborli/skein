// SPDX-License-Identifier: MIT OR Apache-2.0
/* php-skein: the PHP binding of libskein (namespace Skein). A thin layer over the C ABI of skein.h: PHP objects wrap expressions and
 * graphs, tensors cross as DLPack, errors become exceptions. */
#ifndef PHP_SKEIN_H
#define PHP_SKEIN_H

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "php.h"
#include <ext/buffers/php_buffers_api.h>
#include "skein.h"

extern zend_module_entry skein_module_entry;
#define phpext_skein_ptr &skein_module_entry
#define PHP_SKEIN_VERSION "0.1.0-beta2"

#if defined(ZTS) && defined(COMPILE_DL_SKEIN)
ZEND_TSRMLS_CACHE_EXTERN()
#endif

/* the operations, in the order of the cases of Skein\Op (the program op codes of skein_plugin.h), then topk */
#define PS_OPS(X) \
	X(Reshape, "reshape") X(Permute, "permute") X(BroadcastTo, "broadcast_to") X(Slice, "slice") X(Pad, "pad") X(Flip, "flip") \
	X(UpdateSlice, "update_slice") X(Neg, "neg") X(Exp, "exp") X(Log, "log") X(Sqrt, "sqrt") X(Sin, "sin") X(Reciprocal, "reciprocal") \
	X(Add, "add") X(Sub, "sub") X(Mul, "mul") X(Div, "div") X(Pow, "pow") X(Maximum, "maximum") X(Less, "less") X(Equal, "equal") \
	X(FloorDivide, "floor_divide") X(Remainder, "remainder") X(Fmod, "fmod") X(BitwiseAnd, "bitwise_and") X(BitwiseOr, "bitwise_or") X(BitwiseXor, "bitwise_xor") \
	X(BitwiseLeftShift, "bitwise_left_shift") X(BitwiseRightShift, "bitwise_right_shift") X(Where, "where") X(Cast, "cast") X(Sum, "sum") \
	X(Max, "max") X(Prod, "prod") X(Matmul, "matmul") X(Take, "take") X(Full, "full") X(Arange, "arange") X(Contiguous, "contiguous") \
	X(ScatterAdd, "scatter_add") X(ShapeOf, "shape_of") X(Concat, "concat") X(Cos, "cos") X(Tanh, "tanh") X(Erf, "erf") X(Sigmoid, "sigmoid") \
	X(External, "external") X(Result, "result") X(Input, "input") X(Constant, "constant") X(Dim, "dim") \
	X(TopkValues, "topk_values") X(TopkIndices, "topk_indices") X(ScatterMax, "scatter_max") X(ScatterMin, "scatter_min") X(Bitcast, "bitcast") X(Real, "real") X(Imag, "imag") X(Complex, "complex") \
	X(RmsNorm, "rms_norm") X(LayerNorm, "layer_norm") X(Softmax, "softmax") X(Silu, "silu") X(Gelu, "gelu") X(Softplus, "softplus") X(Rope, "rope") X(RopeTables, "rope_tables") \
	X(Attention, "attention") X(AttentionKv, "attention_kv") X(GatedDeltaRule, "gated_delta_rule") X(CausalConv1d, "causal_conv1d") X(MatmulNbits, "matmul_nbits") X(AttentionGrad, "attention_grad") X(RmsNormGrad, "rms_norm_grad") X(SoftmaxGrad, "softmax_grad") X(SiluGrad, "silu_grad") X(RopeGrad, "rope_grad") \
	X(CrossEntropy, "cross_entropy") X(CrossEntropyGrad, "cross_entropy_grad") X(Adamw, "adamw") X(Shard, "shard") X(Philox, "philox") X(SetRows, "set_rows") X(Scan, "scan") X(WhileLoop, "while_loop") X(Cond, "cond") X(CustomVjp, "custom_vjp") \
	X(Clamp, "clamp") X(Callback, "callback") X(Topk, "topk") X(Conv2d, "conv2d") X(GroupNorm, "group_norm") X(SsmScan, "ssm_scan") X(Conv2dGrad, "conv2d_grad") X(BatchNorm, "batch_norm") X(BatchNormGrad, "batch_norm_grad") X(LayerNormGrad, "layer_norm_grad") X(GeluGrad, "gelu_grad") \
	X(Tensor, "tensor")

enum {
#define X(c, n) PS_OP_##c,
	PS_OPS(X)
#undef X
	PS_OP_COUNT
};

extern const char *const ps_op_names[PS_OP_COUNT];
extern zend_class_entry *ps_ce_expression, *ps_ce_input, *ps_ce_parameter, *ps_ce_graph, *ps_ce_op, *ps_ce_operation, *ps_ce_callback, *ps_ce_quantized, *ps_ce_tensor;
/* the operation classes (ops_gen.h, made by tools/gen-ops.php): per class its op, the function that builds it, the required operands that may be
 * holes (a bit per parameter), its methods; and the enums of settings with fixed values */
/* results: an operation of several, its results' names (camelCase), NULL-terminated; groups: control flow's, the arrays its builder gives
 * (['carries' => [...], 'values' => [...]]), NULL-terminated; both NULL: one result */
typedef struct { const char *cls; int op; zif_handler build; uint32_t holes; const zend_function_entry *methods; const char *const *results; const char *const *groups; } ps_op_class;
typedef struct { const char *name; const char *cases[8]; const char *values[8]; } ps_op_enum;
extern const ps_op_class ps_op_classes[];
extern const size_t ps_nop_classes;
extern const ps_op_enum ps_op_enums[];
extern const size_t ps_nop_enums;
void ps_op_construct(INTERNAL_FUNCTION_PARAMETERS, size_t cls);

typedef struct {
	sk_expr *e;                       /* owned */
	sk_graph *g;                      /* compute(): the graph of this expression alone, made once */
	HashTable *keep;                  /* the Parameters and Layers (objects of user classes) it is computed from, or objects that keep such: held so
	                                   * that they live as long as it (a layer dropped after it was built on: its Parameters' numbers stay) */
	zend_string *pname;               /* a Parameter: its name, if it has one (its input's name in the graph is made unique: "<name>#<n>") */
	zend_string *rkey;                /* compute(): its recipe (structure, scalars, the identity of its Parameters and tensors), made once */
	zval dflt;                        /* an Input: the value that fills it when compute() is not given one (UNDEF: none) */
	sk_expr **res;                    /* an operation of several results made by its class's constructor: every result (retained), in order */
	uint32_t nres;
	HashTable *layout;                /* control flow's results keyed as the caller's arrays: group ('carries', 'values', 'results') => [key => index] */
	zend_object std;
} ps_expr;

static inline ps_expr *ps_expr_from(zend_object *o) { return (ps_expr *)((char *)o - XtOffsetOf(ps_expr, std)); }
static inline bool ps_is_expr(const zend_object *o) { return o && instanceof_function(o->ce, ps_ce_expression); }
static inline bool ps_is_parameter(const zend_object *o) { return o && o->ce == ps_ce_parameter; }
zval *ps_parameter_value(zend_object *p);   /* its numbers (the property value: a Tensor, or UNDEF) */
/* the bindings of g's Parameters: a name given that is a Parameter's name (and no hole's) stands for it (one Parameter of g has it), and with
 * values, every Parameter not bound gets its numbers. *out: a new array, or NULL when g has no Parameters (bindings as they are). false: an
 * error (thrown) */
bool ps_bindings_with_parameters(sk_graph *g, HashTable *bindings, bool values, HashTable **out);

typedef void *ps_dl_ptr;   /* (ps_dl *: defined below) */
ZEND_BEGIN_MODULE_GLOBALS(skein)
	sk_context *ctx;
	sk_op_id ops[PS_OP_COUNT];
	HashTable leaves;                 /* Tensor object -> the sk_expr that captures it (not counted) */
	HashTable snapshots;              /* Tensor object -> its latest snapshot (the captured DLPack tensor, which holds the Tensor); the request's */
	bool snapshots_on;
	bool by_reference;                /* Project::placement(): tensors are bound where they are (placement reads shapes, never data: no snapshot copy) */
	HashTable devbufs;                /* device memory a result Buffer wraps (its base address) -> the result's ps_devbuf (tensor.c), for host copies */
	bool devbufs_on;
	uint32_t devcopies;               /* of them, those PHP read (a host copy that PHP may write: uploaded before a run, ps_upload_dirty()) */
	zval waiter;
	zval gather;                      /* (round 97) Skein\setup_async()'s second closure: called before a partial run on an idle device */
	bool defer_runs;                  /* (round 96) Skein\defer_runs() */
	zval default_project;             /* Skein\Project::default()'s object (the request's) */
	void **in_waiter;                    /* the fibers (or 1: no fiber) whose waiter is running: compute() there blocks; other fibers go async. A set, not a
	                                      * stack: fibers enter and leave their waiters in any order (a saved-and-restored pointer left a fiber marked that had
	                                      * left; a later fiber at its address then ran every compute() synchronously: the chat server's calls stopped coalescing) */
	uint32_t n_in_waiter, cap_in_waiter;
	HashTable *job_streams;              /* (round 88, Linux) a PHP stream per job waitable (libskein's eventfds stay open, numbers name the same one): fd -> stream */
	bool ready;
	/* Skein\eager(): the backend (NULL: off) and its options; the inputs' values (an array of Tensors) and their bindings; the generation */
	zend_string *eager_backend;
	char **eager_opts; size_t neager_opts;
	zval eager_inputs;
	sk_binding *eager_b; ps_dl_ptr eager_dl; uint32_t eager_n;
	uint64_t eager_gen;
	bool eager_busy;
	HashTable expr_graphs;            /* Expression::compute(): recipe (and default spec) -> its graph, one per recipe, so that fibers computing one
	                                   * recipe share its plan and its batching queue (round 58); the request's */
	HashTable callbacks;              /* Skein\Callback: id -> its function and what it saw (ps_callback); the request's */
	uint64_t callback_serial;
	void *scan_rows;                  /* Scan's bodies being traced (fn.c: a stack; the row closure finds its own by its Scan object) */
	uint64_t ctl_serial;              /* the names of control flow's stand-in Inputs */
	int vjp_depth;                    /* CustomVjp's nesting while its callables are traced */
ZEND_END_MODULE_GLOBALS(skein)
ZEND_EXTERN_MODULE_GLOBALS(skein)
#ifdef ZTS
#define PSG(v) ZEND_MODULE_GLOBALS_ACCESSOR(skein, v)
#else
#define PSG(v) (skein_globals.v)
#endif

/* skein.c */
sk_context *ps_ctx(void);
/* throws the error of the last failed call (unless a PHP exception is pending already: it is the cause) */
void ps_throw(void);
zend_object_iterator *ps_not_iterable(zend_class_entry *ce, zval *object, int by_ref);   /* the get_iterator of Expression, Graph, Project: throws */
void ps_throw_status(sk_status st, const char *msg);

/* expr.c */
void ps_expr_minit(void);
bool ps_unnamed_input(const char *name);
bool ps_source_input(const char *name);
bool ps_defaulted_input(const zend_object *o);
bool ps_source_value(const char *name, zval *out);
zend_string *ps_recipe_key(sk_expr *e);   /* (Expression::compute()'s graphs, keyed by it) */   /* an Input node made without a name (internally "#<n>") */
void ps_callbacks_rinit(void);
void ps_callbacks_rshutdown(void);
/* the PHP value of an expression: the same object for the same node while it lives; a captured tensor gives its Tensor (new reference in rv) */
void ps_expr_to_zval(sk_expr *e, zval *rv);
zend_object *ps_expr_object(sk_expr *e);   /* new reference; e is borrowed */
zend_object *ps_expr_object_as(sk_expr *e, int op);   /* the same, the op (PS_OP_*) known: no lookup */

/* tensor.c */
/* an operand from a PHP value: a Tensor or Expression (an sk_expr reference in *out, kind 0) or a scalar (kind 1 bool, 2 int, 3 float) */
typedef struct { sk_expr *e; int kind; zend_long i; double d; } ps_operand;
bool ps_operand_from_zval(zval *arg, int argno, ps_operand *out);   /* false after throwing (argno > 0) or without (argno 0) */
void ps_operand_release(ps_operand *o);
sk_operand ps_operand_value(const ps_operand *o);
sk_expr *ps_tensor_leaf(zend_object *tensor);                     /* new reference, NULL after throwing */
void ps_snapshots_rshutdown(void);
void ps_devbufs_rshutdown(void);
bool ps_upload_dirty(void);   /* before a run: the host copies PHP wrote of device results, uploaded (an expression that captured one reads it); false after throwing */
sk_expr *ps_quantized_leaf(zend_object *tensor, int dt, const int64_t *shape, int nd);   /* the same, of a block-quantised dtype over its bytes */
/* a borrowed DLPack view of a Tensor, for the duration of a call (filled into *m, shape/strides into the arrays) */
typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; } ps_dl;
bool ps_tensor_dlpack(zend_object *tensor, ps_dl *out);           /* false after throwing */
int ps_buffer_ready(zend_object *buffer, const uint8_t *base);    /* a buffer exported at base: 1 ready, 0 moved, -1 after throwing */

/* ext-buffers C API 4 (host access to device buffers), looked up at MINIT so that skein also loads with API 3: all NULL there. Skein registers
 * ps_buffer_host_copy() for its device classes; a PHP read of a device result downloads it once into a host copy that ext-buffers keeps, a PHP
 * write marks the copy dirty and ps_tensor_dlpack() uploads it before the tensor is used, and a run that writes a tensor invalidates its copy */
typedef struct {
	zend_result (*register_host_access)(zend_class_entry *device_ce, buffers_host_copy_fn fn);
	void (*invalidate)(zend_object *buffer);
	void (*uploaded)(zend_object *buffer);
	uint64_t (*copies)(zend_object *buffer);
} ps_buffers4_api;
extern ps_buffers4_api ps_b4;
zend_result ps_buffer_host_copy(zend_object *buffer, void **data, void (**dtor)(void *));
void ps_tensor_written(zend_object *tensor);
void ps_residency_rshutdown(void);
void ps_residency_reserve(size_t n);   /* (residency) the tensors a run offers: the table of those held for a second offer is twice that */
bool ps_residency_giveback(void);   /* (residency) promoted tensors a failed compile asked for back, put back on the host: the run is worth making again */
void ps_tensor_promote(zend_object *tensor, const sk_residency *res);   /* (residency) a host Tensor a plan on a device crosses with in every run: its memory becomes the device's */   /* a run or a copy wrote the tensor's memory: its buffer's host copy is stale */
/* the host copies made and the uploads of PHP writes (this process): for explain() */
typedef struct { uint64_t downloads, download_bytes, uploads, upload_bytes; } ps_host_counts;
ps_host_counts ps_host_counts_get(void);
/* waits until the deferred runs that write t are done: in a fiber with the async setup through its readable-suspend closure, else blocking;
 * false after throwing */
bool ps_wait_tensor(const DLManagedTensorVersioned *t);
void ps_too_many_dims(int ndim);                                   /* the ValueError of a tensor of more than SK_MAX_NDIM dimensions */
/* graph.c: Skein\eager(): the backend spec of eager mode (false: off); an expression's eager value now (NULL: not computable: an input without a
 * value; NULL after throwing when it failed otherwise) */
bool ps_eager_spec(sk_backend_spec *spec);
void ps_eager_rshutdown(void);
const DLManagedTensorVersioned *ps_eager_value(sk_expr *e, bool quiet);
DLManagedTensorVersioned *ps_host_copy(const DLManagedTensorVersioned *v);   /* a new host tensor with v's values; NULL after throwing */
zend_object *ps_tensor_from_dlpack(DLManagedTensorVersioned *m, const char *backend);   /* takes m; NULL after throwing */
zend_object *ps_leaf_tensor(sk_expr *leaf);                       /* the Tensor of a "tensor" expression, new reference */
zend_object *ps_leaf_tensor_read_only(sk_expr *leaf);             /* the same as a read-only Tensor (Skein\Tensor::getTensor()); NULL after throwing */
bool ps_type_of(zval *operand, int *dtype, int *ndim, int64_t *dims);   /* Tensor or Expression */

/* fn.c */
void ps_fn_minit(void);
zend_result ps_operator(uint8_t opcode, zval *result, zval *op1, zval *op2);   /* PHP's operators on an Expression (its do_operation) */
bool ps_hole_name_ok(const char *s, size_t len, uint32_t argno);   /* an identifier, else a ValueError (of argument argno when not 0) */
sk_expr *ps_aggregate_leaf(zend_object *aggregate);              /* a userland TensorAggregate: a hole filled by its getTensor() at each compute; new reference, NULL after throwing */
zend_object *ps_index(zend_object *self, zend_long i);
sk_expr *ps_apply1(int op, const ps_operand *ops, uint32_t n, const sk_attr *attrs, size_t nattrs);   /* NULL after throwing */

/* graph.c */
void ps_graph_minit(void);
void ps_compute_expr(zend_object *self, HashTable *bindings, zend_object *into, zval *return_value);
sk_expr *ps_expr_with_inputs(sk_expr *e, HashTable *bindings);   /* NULL after throwing */
/* bindings for sk_with_inputs: from a PHP array (values: Tensor, Expression, int, float, bool) */
zend_object *ps_graph_wrap(sk_graph *g);    /* takes g */
sk_graph *ps_graph_handle(zend_object *o);   /* borrowed; NULL if o is not a Skein\Graph */
/* "key=<json>" options for sk_backend_spec and plugin APIs, from a PHP array (free with ps_free_options); false after throwing */
bool ps_encode_options(HashTable *options, char ***out, size_t *n);
void ps_free_options(char **o, size_t n);
bool ps_bindings(HashTable *ht, sk_binding **out, uint32_t *n, zend_string ***names, ps_operand **ops);
void ps_bindings_free(sk_binding *b, uint32_t n, zend_string **names, ps_operand *ops);

/* job.c */
void ps_job_rshutdown(void);
zval *ps_waiter(void);
/* project.c */
extern zend_class_entry *ps_ce_project;
void ps_project_minit(void);
sk_project *ps_project_handle(zend_object *o);
int ps_rank_of(zend_string *s);   /* SK_RANK_*, -1 after throwing */
/* compute() and computeInto() of a project (NULL: the default) for a Graph or an Expression; into: computeInto()'s outputs */
void ps_project_compute(zend_object *project, zend_object *recipe, HashTable *inputs, zval *names, int nnames, zval *into, zval *return_value);
/* graph.c: running recipes for projects */
sk_graph *ps_recipe_graph(zend_object *o);
void ps_run_recipe(zend_object *o, sk_graph *rt, HashTable *bindings, zval *names, int nnames, zval *into, zval *return_value);
bool ps_compile_recipe(sk_graph *g, HashTable *bindings, const char *const *names, uint32_t n);
bool ps_compiling_new(sk_graph *g, HashTable *bindings, const char *const *names, uint32_t n, zval *return_value);
bool ps_ready_new(sk_graph *g, HashTable *bindings, const char *const *names, zend_object *const *into, uint32_t n, bool runs, zval *return_value);   /* (compiler 4) Project::readyInBackground() */   /* (compiler 4, item ii) Project::compileInBackground() */
extern zend_class_entry *ps_ce_compiling;   /* (compiler round 4, item 0) Project::compile() */
sk_graph *ps_project_runtime(zend_object *project, zend_object *recipe);   /* the graph a project runs for a recipe (new reference; NULL after throwing) */
void ps_call_new(zend_object *project, zend_object *recipe, HashTable *into, HashTable *inputs, zval *return_value);   /* Project::prepare() */
extern zend_class_entry *ps_ce_call;
extern zend_class_entry *ps_ce_graph;

/* waits for a job with the waiter ($waiter($stream)); false with an exception pending */
bool ps_job_wait_with(sk_job *job, zval *waiter);
/* (round 97) whether setup_async() has a gather closure; and, for a job queued holding the device (SK_RUN_GATHER), the call of it and the end of
 * the hold (false with an exception pending) */
bool ps_gather_set(void);
bool ps_job_gather(sk_job *job);

/* ggml/ggml.c */
void ps_ggml_minit(void);


#endif
