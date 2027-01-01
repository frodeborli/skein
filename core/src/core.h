// SPDX-License-Identifier: MIT OR Apache-2.0
/* libskein internals: expressions, inference, programs, plans, backends, jobs. */
#pragma once

#define SKEIN_BUILDING 1
#include "skein.h"
#include "skein_plugin.h"
#include "dtype.h"

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sk {

constexpr int MAX_NDIM = SK_MAX_NDIM;
constexpr int64_t DYN = SK_DYN;

/* the pseudo-op beyond the program ops: a captured tensor (a PARAM step) */
constexpr int OP_TENSOR = SKOP_COUNT;
constexpr int OP_REGISTRY_COUNT = SKOP_COUNT + 1;
extern const char *const op_names[OP_REGISTRY_COUNT];

/* what is known about a value at build time (or exactly, when running) */
struct Type {
	int dtype = -1;          /* -1 unknown */
	int ndim = -1;           /* -1 unknown rank */
	int64_t dims[MAX_NDIM] = {0};
	int weak = 0;            /* 0, or 1 bool, 2 int, 3 float: a scalar that has not got its dtype yet (dtype -1) */
};

/* the bytes of a value of type t, for a plan's memory measure: an unknown dimension counts 1, a sub-byte element rounds up, and an unknown dtype (-1: a weak scalar
 * that has not got its dtype yet, or a value nothing typed) counts 4 bytes an element (desc(-1) read the table's element before the first: UBSan) */
inline double type_bytes(const Type &t)
{
	double n = 1;
	for (int a = 0; a < t.ndim; a++) n *= t.dims[a] > 0 ? (double)t.dims[a] : 1.0;
	return n * (t.dtype >= 0 && t.dtype < SK_DTYPE_COUNT ? (double)((desc(t.dtype).bits + 7) / 8) : 4.0);
}

/* ---- errors ---- */

struct Err {
	sk_status st = SK_OK;
	char msg[400] = {0};
};
#define ETYPE(e, ...) do { (e)->st = SK_E_TYPE; snprintf((e)->msg, sizeof (e)->msg, __VA_ARGS__); } while (0)
#define EVALUE(e, ...) do { (e)->st = SK_E_VALUE; snprintf((e)->msg, sizeof (e)->msg, __VA_ARGS__); } while (0)

/* the thread's last error */
sk_status fail(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
sk_status fail_err(const Err &e);
sk_status fail_detail(sk_status st, const char *message, const char *detail);   /* detail: JSON or NULL */
void clear_error();
const sk_error *last_error();
sk_status last_status();
void default_project_event(const std::string &text);
const char *host_cache_dir();   /* (backend.cpp) SKEIN_CACHE_DIR, else $XDG_CACHE_HOME/skein, else ~/.cache/skein */
const char *interned(const std::string &s);
const char *kernel_label(const sk_step &s);   /* (kernel.cpp) a generated kernel's label attribute: what it is, for explain() */   /* (common.cpp) a copy that lives as long as the process: a device's name in sk_program.device */   /* (project.cpp) an event of the default project, which explain() lists */

/* ---- inference (infer.cpp) ---- */

int promote(int a, int b, Err *e);                         /* -2 after filling e */
int default_dtype(int weak);
int resolve(const Type *ts, int n, Err *e);                /* the dtype all operands of an elementwise op are brought to: -2 error, -1 unknown */
bool infer(int op, const int64_t *iv, uint32_t niv, int attr_dtype, const Type *in, uint32_t n, Type *out, Err *e);
bool int_fits(int dt, int64_t v);
int64_t slice_range(int64_t dim, int64_t start, int64_t stop, int64_t step, int flags, int64_t *first);
void shape_fmt(char *buf, size_t n, const int64_t *dims, int ndim);

/* ---- attributes: an owned, deep-copied list of sk_attr ---- */

struct AttrList {
	std::vector<sk_attr> v;
	std::vector<std::unique_ptr<char[]>> blobs;   /* strings, arrays, bytes */
	void add(const sk_attr &a);                     /* copies */
	void copy_from(const sk_attr *a, size_t n) { for (size_t i = 0; i < n; i++) add(a[i]); }
	const sk_attr *find(const char *name) const;
	void key(std::string &k) const;                 /* a byte string of the attributes, for plan keys */
};

/* ---- external nodes and the named operations: name, attributes, the types of the results ---- */

/* the decomposition of an external node (the ONNX importer's nodes): builds the outputs from the operands with the public API */
typedef sk_status (*sk_decompose_fn)(void *user_data, sk_context *ctx, const sk_expr *const *operands, size_t noperands,
                                     const sk_attr *attrs, size_t nattrs, sk_expr **outputs, size_t noutputs);

struct ScanDef;   /* scan.cpp */
struct CtlDef;    /* control.cpp */
struct Ext {
	std::shared_ptr<ScanDef> scan;   /* a scan node: its body */
	std::shared_ptr<CtlDef> ctl;     /* while_loop, cond, custom_vjp: the body */
	std::string name, key;
	AttrList attrs;
	std::vector<Type> outputs;
	sk_decompose_fn decompose = nullptr;   /* external nodes only: NULL for an opaque one; the named operations decompose in ops.cpp */
	void *user_data = nullptr;
	void (*free_user_data)(void *) = nullptr;
	sk_context *ctx = nullptr;
	~Ext() { if (free_user_data) free_user_data(user_data); }
};

} // namespace sk

namespace sk {
/* a vector with room for N elements inside the object: nodes and operand lists are made by the hundred thousand */
template <typename T, size_t N> struct SmallVec {
	T inl[N];
	T *p = inl;
	size_t n = 0, cap = N;
	SmallVec() = default;
	SmallVec(const SmallVec &) = delete;
	SmallVec &operator=(const SmallVec &) = delete;
	~SmallVec() { if (p != inl) delete[] p; }
	void reserve(size_t c) { if (c <= cap) return; T *q = new T[c]; for (size_t i = 0; i < n; i++) q[i] = p[i]; if (p != inl) delete[] p; p = q; cap = c; }
	void push_back(const T &v) { if (n == cap) reserve(cap * 2); p[n++] = v; }
	void assign(const T *a, const T *b) { n = 0; reserve((size_t)(b - a)); for (; a < b; a++) p[n++] = *a; }
	T *data() { return p; }
	const T *data() const { return p; }
	size_t size() const { return n; }
	bool empty() const { return n == 0; }
	T &operator[](size_t i) { return p[i]; }
	const T &operator[](size_t i) const { return p[i]; }
	T *begin() { return p; }
	T *end() { return p + n; }
	const T *begin() const { return p; }
	const T *end() const { return p + n; }
	T &back() { return p[n - 1]; }
};
}

/* ---- an expression ---- */

struct sk_expr {
	std::atomic<uint32_t> rc{1};
	uint64_t serial = 0;             /* creation order: operands always have smaller serials */
	uint64_t made = 0;               /* the place a step of it has among a plan's steps: its serial, but a node a rewrite rebuilt keeps the place its original had (else a rewritten graph runs in another order than the model's, and a checkpointed step holds twice its memory) */
	int op = SKOP_CONSTANT;
	sk::Type t;
	uint32_t n = 0;
	sk_expr **in = nullptr;          /* operands, owned references (in_inline for up to 4) */
	sk_expr *in_inline[4];
	sk::SmallVec<int64_t, 6> iv;
	double fv = 0;
	char *name = nullptr;            /* inputs */
	char **dim_names = nullptr;      /* inputs: t.ndim entries, NULL for an unnamed dimension; or NULL */
	std::shared_ptr<sk::Ext> ext;    /* EXTERNAL and the named operations */
	DLManagedTensorVersioned *tensor = nullptr;   /* OP_TENSOR: owned */
	char *origin_path = nullptr; uint64_t origin_off = 0;
	sk_context *ctx = nullptr;
	void *binding = nullptr;         /* sk_expr_set_binding_data() */
	char *label = nullptr;           /* sk_expr_set_label(): a name for debugging (taps, the NaN finder); not part of the structure */
	DLManagedTensorVersioned *eager_value = nullptr;   /* sk_expr_eager(): the value computed for generation eager_gen (owned) */
	uint64_t eager_gen = 0;
	/* introspection, built on first use */
	std::atomic<sk::AttrList *> info_attrs{nullptr};
	std::atomic<sk_dim *> info_dims{nullptr};
	/* a node of several results: its Result nodes, not owned (each holds the node; it takes itself out when it goes), so that a result asked for
	 * again is the same node (sk_expr_result(); round 61: grad()'s attention_grad gave a new node for each read of a result) */
	std::vector<sk_expr *> *results = nullptr;
	bool grad = false;                /* (compiler 4) made by grad()'s backprop: a node of a training graph's backward pass (autocast's region) */
};

namespace sk {

sk_expr *expr_new(sk_context *ctx, int op, const Type &t, sk_expr **operands, uint32_t n, const int64_t *iv, uint32_t niv, double fv);   /* takes the operand references */
extern thread_local int backprop_depth;   /* (compiler 4) > 0 while grad()'s backprop builds: the nodes it makes are sk_expr::grad */
sk_expr *constant_new(sk_context *ctx, int kind, int64_t i, double d, int dtype);
SK_API uint64_t expr_serial_now();   /* the serial of the last node made: a node made later has a larger one (compiler round 1: a foreach's part of a graph) */    /* kind 1 bool, 2 int, 3 float */
sk_expr *tensor_new(sk_context *ctx, DLManagedTensorVersioned *t);                   /* takes the tensor */
inline sk_expr *retain(sk_expr *e) { e->rc.fetch_add(1, std::memory_order_relaxed); return e; }
void release(sk_expr *e);
bool type_of_tensor(const DLManagedTensorVersioned *t, Type *out);
/* builds an operation node (scalars among ops get their dtype); ops are borrowed, scalars are given by kinds[] (0: a node) */
struct Operand { sk_expr *e = nullptr; int kind = 0; int64_t i = 0; double d = 0; };
SK_API sk_expr *build(sk_context *ctx, int op, const Operand *ops, uint32_t n, const int64_t *iv, uint32_t niv, double fv, int attr_dtype);   /* NULL after fail() */
/* (compiler round 4) set while specialize.cpp's result_types() builds an operation again over the sizes of a run: build() then infers a reshape's or a
 * broadcast's size read from an integer constant operand (the run's shape values, given as constants). Only there: in a model's graph as written such
 * a size stays the operand's, and the fusion of a bounded plan was decided with it unknown (inferred everywhere, Qwen4-35B-A3B's bounded prefill plan
 * formed 2 kernels in place of 62, and its decode in a slot pool ran 6% slower) */
extern thread_local bool tl_constant_sizes;
int scalar_info(const Operand &o, int64_t *i, double *d);   /* 0 if a tensor */

/* ---- the named operations (ops.cpp) ---- */
const char *named_name(int op);
uint32_t named_noutputs(int op);
sk_expr *named_node(sk_context *ctx, int op, sk_expr *const *ops, uint32_t n, const sk_attr *attrs, size_t nattrs, const sk_expr *like = nullptr);   /* ops borrowed; NULL after fail();
	like: the node rebuilt (a scan takes its body from it) */
/* ---- scan (scan.cpp) ---- */
bool scan_unroll(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs);   /* its decomposition */
bool scan_retype(const sk_expr *like, sk_expr *const *ops, uint32_t n, std::vector<Type> &outs);   /* the operands fit like's body: its result types */
struct ScanView { std::vector<sk_expr *> params, roots; uint32_t nc, nx, nf, ny, nr; int64_t length; bool reverse, checkpoint; };   /* borrowed */
bool scan_view(const sk_expr *x, ScanView &v);
/* the gradients of a scan's operands (share, per operand; need: which ones are wanted) given those of its results (gk) */
bool scan_vjp(sk_context *ctx, sk_expr *x, const std::vector<sk_expr *> &gk, const std::vector<bool> &need, std::vector<sk_expr *> &share);
/* ---- while_loop, cond, custom_vjp (control.cpp) ---- */
inline bool is_ctl(int op) { return op == SKOP_WHILE_LOOP || op == SKOP_COND || op == SKOP_CUSTOM_VJP || op == SKOP_CALLBACK; }
bool ctl_retype(const sk_expr *like, sk_expr *const *ops, uint32_t n, std::vector<Type> &outs);
/* the body of a control flow node (serial.cpp, the ONNX writer): params (n0 explicit: a while_loop's carries, the counter and the stacks included;
 * then nf hoisted values = the operands after the explicit ones), roots (as CtlDef has them) */
struct CtlView { int kind = 0; std::vector<sk_expr *> params, roots; uint32_t n0 = 0, nf = 0, nout = 0; int64_t max_trips = -1; int32_t counter = -1; };
bool ctl_view(const sk_expr *x, CtlView &v);
bool ctl_decompose(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs);   /* custom_vjp's; the others fail (tl_ctl_unclaimed) */
bool ctl_vjp(sk_context *ctx, sk_expr *x, const std::vector<sk_expr *> &gk, const std::vector<bool> &need, std::vector<sk_expr *> &share);
extern thread_local bool tl_ctl_unclaimed;   /* set when a while_loop or cond was to be decomposed (its backend does not claim it) */
/* grad.cpp: the gradients of several values with respect to wrt (new references; NULL where none reaches) */
bool grad_seeds(sk_context *ctx, const std::vector<std::pair<sk_expr *, sk_expr *>> &seeds, const std::vector<sk_expr *> &wrt, std::vector<sk_expr *> &out);
sk_status apply_named(sk_context *ctx, int op, sk_expr *const *ops, uint32_t n, const sk_attr *attrs, size_t nattrs, sk_expr **out, size_t nout);
int64_t attention_std_chunks(int64_t s, int tpp);   /* (compiler round 10) flashDecoding's parts for s keys at tpp tiles a part: ops.cpp */
extern thread_local const std::map<const sk_expr *, int> *tl_attention_impl;   /* (compiler round 4) attention nodes decomposed as the standard library's flashAttention (1) or flashDecoding (2, + its tiles a part << 8): ops.cpp */
bool attention_std_tiles_differ(int64_t t, int64_t s);   /* (compiler round 12) flashAttention's dividing tiles are not the library's 32 */
bool attention_std_fits(const sk_expr *x);
SK_API bool decompose_named(sk_context *ctx, const sk_expr *x, const std::vector<sk_expr *> &ops, std::vector<sk_expr *> &outs);   /* new references */
/* while one lives (one expansion of a graph's named operations: substitute()), rope's decompositions share their tables (ops.cpp) */
struct RopeMemoScope { RopeMemoScope(); ~RopeMemoScope(); bool outer; };
/* (compiler 4) while one is alive on the thread, the gradient operations' decompositions (rms_norm_grad, silu_grad, ...: autodiff of the
 * operation's decomposition, about 3 ms each) are made once for each operation, attributes and operand types, over inputs, and given again
 * with the operands in their place (decompose_named()): a fusion pass decomposes the same node at every try of a group, a part and a split */
struct SK_API DecompMemoScope { DecompMemoScope(); ~DecompMemoScope(); bool outer; };   /* (SK_API, with expr_serial_now and decompose_named: tests/core/decomp_memo.cpp) */
/* an external node made by the ONNX importer: with a decomposition (no backend list: a backend claims it) */
sk_status external_decomposable(sk_context *ctx, const sk_external_def *def, sk_decompose_fn decompose, const sk_operand *operands, size_t n, sk_expr **out, size_t nout);

/* ---- backends (backend.cpp) ---- */

struct BackendRec {
	sk_backend b;
	std::string name;
	void *dl = nullptr;                    /* the plugin's handle */
	bool builtin = false;
};
void backends_init(const char *const *paths);
size_t backend_count();
void backends_shutdown();
BackendRec *backend_at(size_t i);         /* by priority, highest first */
SK_API BackendRec *backend_find(const char *name);
/* copies libskein makes by itself so that a computation can read its inputs (round 97, Frode's rule: results stay where they were computed,
 * whatever needs them elsewhere gets a copy): a device tensor read by the reference backend; an input on a device other than its plan's
 * (through host memory). Counted for explain() (the process's) */
struct AutoCopies { std::atomic<uint64_t> to_host_for_reference{0}, to_host_for_reference_bytes{0}, between_devices{0}, between_devices_bytes{0}; };
AutoCopies &auto_copies();
/* (memory.cpp, cleanup round 1) host memory, one owner: what the process may hold in all (its cgroup's limit, the memory nodes it is bound to,
 * else the machine's; UINT64_MAX: not known, or the test hook SKEIN_TEST_HOST_LEFT), what it may still take (trim: give the allocator's free
 * memory back first), and the host's memory as a device has it (the limit, else the machine's; 0: not known) */
/* a physical id of another machine's memory (a skein-node's device, an rpc server's): not this process's host memory */
inline bool remote_phys(const char *ph) { return ph && (!strncmp(ph, "node:", 5) || !strncmp(ph, "rpc://", 6)); }
/* a device of this process's host memory: kind cpu, not another machine's */
inline bool local_host_device(const sk_backend_device &d) { return d.kind == SK_DEVICE_KIND_CPU && !remote_phys(d.physical_id); }
uint64_t host_memory_cap();
/* the machine's memory: a host device's identity (the device profile's fingerprint, a measured speed's key), not what the process may hold */
uint64_t host_memory_machine();
uint64_t host_memory_left(bool trim);
uint64_t host_memory_total();
/* (memory.cpp) the threads a computation on the host takes: the physical cores among the processors the process may run on, within its cgroup's CPU quota */
uint32_t host_threads();
/* (project.cpp, cleanup 8b) the device the core picks for a backend's work ("ggml:ggml-cuda:0"; "": none): a GPU, the one with the most free memory, else its CPU device */
std::string default_device_of(const std::string &be);
/* (memory.cpp, cleanup 4) a device's memory now, by its backend (sk_backend.device_memory): free_now 0 where not known or not asked (free_now:
 * a driver call); temporaries and fixed 0 where the backend cannot say. The placement's room on a device is free_now and what its own stages there give back (placement.cpp set_rooms()) */
struct DeviceRoom { uint64_t free_now = 0, temporaries = 0, fixed = 0; };
DeviceRoom device_room(const BackendRec *be, const char *device, bool free_now);
/* be's devices in this libskein's layout of sk_backend_device (its devices() through struct_size: the fields a plugin built before them lacks
 * are 0); the array is the plugin's, or this thread's copy until the next call for be on this thread. A device of host memory of this
 * process (kind cpu, not a node's or an rpc server's) has at most host_memory_total() as its memory_bytes (cleanup round 1: the plugin
 * reports the machine's) */
sk_status backend_devices(BackendRec *be, const sk_backend_device **out, size_t *count);
/* whether backend be says what its plans hold (sk_backend.plan_memory_kinds) */
inline bool has_kinds(const BackendRec *be) { return be->b.struct_size >= offsetof(sk_backend, plan_memory_kinds) + sizeof be->b.plan_memory_kinds && be->b.plan_memory_kinds; }
/* (cleanup 3) what a compiled or begun plan of be holds, as be says it: m set up (struct_size; temporaries and fixed SK_MEMORY_UNKNOWN until be says
 * them) and filled. false: be does not say (no plan_memory_kinds, or it failed) */
inline bool plan_memory_of(const BackendRec *be, void *plan, sk_plan_memory &m)
{
	memset(&m, 0, sizeof m);
	m.struct_size = sizeof m;
	m.resident = true;
	m.temporaries = m.fixed = SK_MEMORY_UNKNOWN;
	return plan && has_kinds(be) && be->b.plan_memory_kinds(be->b.state, plan, &m) == SK_OK;
}
/* the device a policy or option names among be's devices (ds, n from backend_devices): empty is the first that is not SK_DEVICE_UNAVAILABLE, else its
 * name as the backend lists it or qualified by the backend ("node:black/ggml-cuda:0" for the node backend's "black/ggml-cuda:0"), available or not
 * (its backend says why not); -1: none */
inline int device_index(const BackendRec *be, const sk_backend_device *ds, size_t n, const std::string &dev)
{
	if (dev.empty()) { for (size_t i = 0; i < n; i++) if (!(ds[i].flags & SK_DEVICE_UNAVAILABLE)) return (int)i; return -1; }
	for (size_t i = 0; i < n; i++) if (ds[i].name && (dev == ds[i].name || (be && dev == be->name + ":" + ds[i].name))) return (int)i;
	return -1;
}
std::string device_name_of(const DLDevice &d);   /* "cpu" for host memory */
bool device_is_host(const DLDevice &d);
extern const sk_host_api host_api;
/* The whole program of a graph (every output, in declared order) with its tensors and names (sk_onnx_save). Valid until
 * graph_program_release(). */
typedef struct sk_graph_program {
	const sk_program *program;
	uint32_t ninputs; const char *const *input_names; const int32_t *input_steps;
	const DLManagedTensorVersioned *const *params;   /* program->nparams */
	const sk_scalar *scalars;                        /* program->nscalars */
	uint32_t noutputs; const char *const *output_names; const int32_t *output_steps;   /* any step: an operation, an input or a param */
	void *priv;
} sk_graph_program;
sk_status graph_program(const sk_graph *g, sk_graph_program *out);
sk_status graph_program_primitives(const sk_graph *g, sk_graph_program *out);   /* the same with the named operations as their decompositions */
void graph_program_release(sk_graph_program *p);
extern SK_API const sk_backend reference_backend;   /* (SK_API: tests/core/typed_product.cpp) */

/* ---- copies between tensors (graph.cpp) ---- */
sk_status copy_host(DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src, const char *what);
DLManagedTensorVersioned *view_of(const DLManagedTensorVersioned *t, void (*release)(void *), void *ctx);   /* a view of t's memory; release(ctx) when deleted */

} // namespace sk

/* ---- the context ---- */

struct sk_context {
	std::atomic<uint32_t> rc{1};
	std::mutex mu;
	std::string cache_dir;
	sk_hint_fn hint = nullptr;
	void *hint_user_data = nullptr;
	struct PlanCache *plans = nullptr;     /* graph.cpp */
	struct JobList *jobs = nullptr;        /* job.cpp */
	std::vector<sk_device_info> devinfo;   /* sk_devices() */
	std::vector<std::string> devstrings;
	std::vector<const char *> backend_names;
	std::vector<sk_op_schema> schemas;     /* sk_op_describe() */
};

namespace sk {
void plans_clear(sk_context *ctx);
/* the context whose hint function receives plugins' log messages on this thread (set for the duration of sk_run()) */
extern thread_local sk_context *tl_hint_ctx;
/* (compiler 4, item ii) set on libskein's compile thread: hints (host_log, hint()) are collected there, and the caller's thread gives them to its
 * context's hint function (a binding's, PHP's, which only its own thread may call) */
struct HintRec { int level; std::string code, msg; };
extern thread_local std::vector<HintRec> *tl_hint_sink;
/* bumped by whatever can change which backend and plan a run gets (a context option, a backend registered): a remembered preparation (Bound::Memo) is checked against it */
extern std::atomic<uint64_t> selection_gen;
void hint_code(int level, const char *code, const char *message);   /* the same with a stable code a hint function can tell it by ("compile") */
void hint(int level, const char *message);   /* a warning or notice (sk_hint_level) for the context of the running sk_run() */
struct HintScope {
	sk_context *prev;
	explicit HintScope(sk_context *c) : prev(tl_hint_ctx) { tl_hint_ctx = c; }
	~HintScope() { tl_hint_ctx = prev; }
};
void jobs_quiesce(sk_context *ctx);
void jobs_after_fork(sk_context *ctx);
void schemas_init(sk_context *ctx);
}
