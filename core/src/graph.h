// SPDX-License-Identifier: MIT OR Apache-2.0
/* Programs (a DAG flattened for backends), compiled plans, bound programs (a program with the tensors and scalars of one set of
 * outputs) and graphs. */
#pragma once

#include <atomic>
#include "core.h"
#include "place/json.h"
#include <set>
#include <deque>
#include <map>
#include <functional>
#include <unordered_map>
#include <string_view>
#include <tuple>
#include <mutex>

namespace sk {

struct Prog {
	sk_program p{};
	uint32_t magic = 0x50524f47;               /* "PROG": libskein's own backends (the placer) find the Prog of a program they compile */
	std::vector<sk_expr *> step_expr;          /* per step: the expression it comes from (borrowed: the Bound's roots hold them; a specialised copy has its base's) */
	std::vector<sk_step> steps;
	std::vector<int32_t> slots;
	std::vector<int64_t> ivs;
	std::vector<int64_t> dims;                 /* MAX_NDIM per step */
	std::vector<std::unique_ptr<std::string>> strs;
	std::vector<std::vector<const char *>> dimnames;
	std::vector<std::shared_ptr<Ext>> exts;
	std::vector<int32_t> outs;
	std::vector<sk_dim_range> ranges;
	std::vector<const DLManagedTensorVersioned *> params;
	std::vector<const char *> param_paths;
	std::vector<uint64_t> param_offsets;
	std::shared_ptr<Prog> base;                /* a program specialised to input shapes: the one whose storage its steps still point into */
	std::vector<std::vector<int64_t>> spec_ivs;
	/* (compiler round 4) a program made for a bound (bounded_prog()): per step and axis its size's class (-1 fixed), per step its encoding's
	 * entries' classes, the classes (sk_dim_class) */
	std::vector<int32_t> dimcls;
	std::vector<std::vector<int32_t>> ivcls;
	std::vector<sk_dim_class> classes;
};

struct StateRef { const void *data; uint64_t bytes; DLDevice device; uint64_t id = 0; };   /* a tensor bound to a run, and where it is; id: its owner's identity (residency_identity, 0: none known) */
uint64_t residency_identity(const DLManagedTensorVersioned *t);   /* (graph.cpp) */

struct LookupFront;
struct Compiled {
	BackendRec *be = nullptr;
	void *plan = nullptr;
	std::atomic<int64_t> pass_rows{ -1 };       /* (round 87) the rows of a batched pass its backend prefers (plan_info's "pass_rows"; 0: none; -1: not asked yet) */
	LookupFront *front = nullptr;              /* round 67: the tables only looked up in kept in host memory (placement.cpp): plan is of its program */
	std::string lookup_kept;                   /* round 67: the tables looked up in that stay with the work on the device, and why (words, made at compile) */
	std::shared_ptr<Prog> prog;
	std::vector<sk_expr *> held;               /* the captured tensors a CONST_PARAMS plan was built from */
	std::mutex ref_mu;
	/* the reference backend's plans, for runs the backend hands back (SK_E_UNSUPPORTED): one per program (bounds of one structure share a Compiled,
	 * each with its own decomposed chain), the program held (the plan points into it) */
	std::vector<std::pair<std::shared_ptr<Prog>, void *>> ref_plans;
	double compile_ms = 0;                     /* the backend's compile() (sk_graph_stats) */
	bool bounded = false;                      /* (compiler 4, item 1+4) the plan of a bound: every count of its free dimension (sk_graph_stats' "bounded") */
	uint64_t made = next_made();               /* (compiler round 4) when it was made: sk_graph_stats lists a graph's plans in this order */
	static uint64_t next_made() { static std::atomic<uint64_t> n{ 0 }; return ++n; }
	std::string policy;                        /* the resolved policy, JSON (sk_graph_stats: "policy") */
	std::string rkey;                          /* (round 99) the program's structure (and shapes), hashed: its entry in a recorded plan (sk_graph_plan_json) */
	std::vector<std::string> opts;             /* (round 99) the options its backend compiled it with */
	std::vector<std::string> kernels_declined; /* (compiler round 4) the fusion groups that are not kernels in it and why (sk_graph_stats: "kernels_declined"), as its bound has them */
	double fusion_peak[2] = { -1, -1 };        /* (compiler 4) the most bytes its program holds at once by fusion's measure, unfused and its groups formed (sk_graph_stats: "fusion_peak_bytes"; -1: not fused) */
	std::vector<std::string> attention_choices; /* (compiler round 4) the attentions of its program that run as an implementation of the standard library, chosen by measurement, and why (sk_graph_stats: "attention_choices") */
	std::atomic<bool> keep_checked{ false };   /* a placed plan: asked once after a run whether it holds nothing on a device (PlanCache::keep) */
	std::atomic<uint64_t> hits{0}, runs{0}, run_ns{0};   /* plan cache hits after the first; synchronous runs and their time */
	int32_t dev_type = -1, dev_id = 0;         /* (round 97) the DLPack device its backend runs it on (-1: not known): an input on another
	                                            * device is copied to host memory for the run (run_sync), not refused */
	/* (ternary round 6) its outputs' dtypes and shapes in one array (run.cpp: a destination of the same is written as it is): read from the
	 * program's steps, one cache miss each a call (the 27B's 129 outputs: 17 us) */
	struct OutType { int32_t dtype, ndim; uint8_t code, bits; int64_t dims[SK_MAX_NDIM]; };
	std::once_flag out_once;
	std::vector<OutType> out_types;
	~Compiled();
};

enum { ALIAS_COMPUTED, ALIAS_INPUT, ALIAS_PARAM };
struct Alias { int kind; int32_t idx; };

struct Bound {
	std::shared_ptr<Prog> prog;
	std::string key;                           /* the structure of the program, without the backend */
	std::vector<sk_expr *> params;             /* held */
	std::vector<std::string> names;            /* input names, per program input */
	std::vector<sk_expr *> input_nodes;        /* borrowed (the roots hold them) */
	std::vector<int32_t> in_step;
	std::vector<sk_scalar> scalars;
	std::vector<Alias> amap;                   /* per requested output */
	std::vector<int32_t> out_slot;
	std::vector<sk_expr *> roots;              /* held */
	BackendRec *be = nullptr;
	std::shared_ptr<Compiled> compiled;
	std::string policy_key;                   /* the resolved policy `compiled` (and spec) were made for: another (a changed default context) makes new ones */
	std::string caps;                         /* a placed graph: the project's budgets `compiled` was placed within (project_caps()) */
	bool has_named = false;                    /* named operations or decomposable external nodes */
	bool fused = false;                        /* (compiler round 2) made by fusion, or a decomposition of such a bound: not fused again */
	bool typed = false;                        /* (compiler 4) made by bound_typed(), or from such a bound: not typed again */
	bool has_q8_1 = false;                     /* activation quantisations: a cast to Q8_1 read back by casts (the policy's numerics may remove them) */
	int q8_level = 0;                          /* (cleanup round 1) the activation quantisations libskein inserted when it was bound: quantised_level() */
	int autocast = 0;                          /* (compiler 4) autocast_level() when it was bound */
	std::atomic<uint64_t> avg_ns{0};
	std::atomic<uint32_t> nruns{0};
	std::map<std::string, std::unique_ptr<Bound>> expanded;   /* per backend: the steps it does not claim decomposed ("*": all of them) */
	std::map<std::string, Bound *> resolved;  /* per backend: the bound it runs (this one, or the end of the chain of expansions) */
	std::vector<std::string> decomposed;      /* this bound as an expansion: "op on backend: reason" for every named step it decomposed */
	std::vector<std::string> last_shapes;      /* the input shapes of the last compile of this program ("x[1,4]", per input; empty: not compiled yet): the compile hint says which changed */
	double fusion_peak[2] = { -1, -1 };        /* (compiler 4) fusion's measure of the most bytes it holds at once, unfused and its groups formed (-1: fusion did not see it) */
	std::vector<std::string> kernels_declined; /* (compiler round 4) the fusion groups formed for this bound that are not kernels in it: "<what the group is> on <backend>: <why>" (the backend did not claim it, or it was measured slower than its operations) */
	std::map<std::string, std::shared_ptr<Compiled>> spec;   /* SK_BACKEND_STATIC_SHAPES: per input shape signature */
	std::vector<bool> spec_sread; bool spec_sread_known = false;   /* the scalars that shape values are computed from (structural: found once) */
	std::string unbounded_why;                 /* (compiler round 4) why no plan for its bound was made (the program is planned per shape) */
	bool bounded_tried = false;                /* (compiler round 4) bounded_prog() asked of this bound (its answer: bounded_sp, or unbounded_why) */
	std::shared_ptr<Prog> bounded_sp;
	/* the last run's preparation (prepare_bound()): bindings of the same names in the same places, tensors of the same dtypes, shapes and devices,
	 * the same policy: the same bound, backend and plan, found without going through the names, the backend's choice and the shapes again (a decode
	 * step of a model with a hundred states: 0.5 ms a call) */
	std::vector<int> place_map;   /* (prepare_bound_full(): where each input was among the bindings of the last run that made a table of them; a run with them there again makes none) */
	struct Memo { bool valid = false; size_t nb = 0; uint64_t gen = 0; std::vector<const char *> name_ptrs; std::vector<int> map; std::vector<int64_t> key; std::vector<const DLManagedTensorVersioned *> params; Bound *eb = nullptr; std::shared_ptr<Compiled> c; std::string pkey; } memo[2];
	int memo_next = 0;   /* (compiler round 4) two: a prompt's runs (a plan for a bound) and the decode steps between them (the program at size 1) take turns */
	~Bound();
};

/* control.cpp: the body of a while_loop, cond or custom_vjp node (NULL: none), and a program of it expanded for a backend, renumbered as the body */
Bound *ctl_body(const sk_expr *x);
void ctl_patch(Bound *b, const sk_expr *x);
struct CtlPlan;
/* scan.cpp */
Bound *scan_body(sk_context *ctx, const sk_expr *x);   /* the program of one iteration (NULL after fail()) */

void scan_patch(Bound *b, const sk_expr *x);   /* a program of x's body (expanded for a backend): its inputs numbered as the body's, its outputs every value */

/* specialize.cpp: the dimensions of every step (nsteps x SK_MAX_NDIM, -1 unknown) from input_dim (a step and an axis: its size, or -1),
 * and per step the operand codes rewritten to known shape values (empty: unchanged); scalars_read: the scalars the values came from; err: the first
 * step whose operands' shapes do not fit it (with the dimensions given, an error of the run) */
void propagate(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_scalar *scalars, const std::function<int64_t(const sk_step &, int)> &input_dim,
	std::vector<int64_t> &out, std::vector<std::vector<int64_t>> *out_iv = nullptr, std::vector<bool> *scalars_read = nullptr, Err *err = nullptr,
	std::vector<std::vector<int64_t>> *out_vals = nullptr, const std::function<bool(const sk_step &, std::vector<int64_t> &)> *input_val = nullptr);
/* (archs round 10) out_vals: per step its shape value when known (a 0-d or small 1-d integer); input_val: the values of inputs the caller knows */

/* fold.cpp (ternary round 5): b with its parts that only read read-only weights and constants computed once, as captured tensors of their own
 * (derived weights); b itself when it has none (or SKEIN_NO_FOLD=1). Owned by b. */
Bound *bound_folded(sk_context *ctx, Bound *b, bool stage = false);   /* stage: a placed stage's (parts that read a weight only) */
const sk_program *fold_recipe_of(const DLManagedTensorVersioned *t);   /* a folded tensor's recipe (sk_fold_recipe); NULL for any other */
uint64_t fold_evaluations();   /* the parts computed so far in this process */
uint64_t fold_loads();         /* the parts read from the fold cache so far in this process */
uint64_t fold_swept();         /* (ternary round 7) the fold cache's files this process removed (weights gone or changed, leftovers) */
std::string skein_build();     /* the version of libskein and a hash of its shared object (graph.cpp) */
Bound *folded_of(Bound *b);   /* b folded, when bound_folded() made it; else b */

/* (compiler round 4) a program made for a bound: its token count in a run of these inputs (inputs[k] for INPUT step index k) */
sk_status program_count(const sk_program *p, const DLManagedTensorVersioned *const *inputs, int64_t *n);
inline int64_t class_at(const sk_dim_class &k, int64_t n) { return k.c0 + k.c1 * n + k.c2 * n * n; }

/* the program of these roots; NULL after fail() */
Bound *bound_build(const std::vector<sk_expr *> &roots, const std::vector<sk_dim_range> &ranges);
/* (compiler round 2) a graph as its caller built it, bound with equal values shared (bound_build of the graph with common subexpressions once).
 * Only for the caller's graph: an expansion (a checkpointed loop unrolled computes its layers again on purpose) is not */
/* (cleanup round 1) the activation quantisations a graph's numerics settings ask libskein to write into its products (one owner: which products
 * read a Q8_1 activation): 0 none (exact, as written), 1 the products of block-quantised weights (a setting llama.cpp), 2 those and matmul_nbits
 * (a setting mixed or auto, of the graph, its project or recipe, or a stage). bound_graph() writes them: every product x @ w whose w is read,
 * through views, casts and takes, from a block-quantised tensor reads x as cast(cast(f32(x), Q8_1), x.dtype) (llama.cpp's integer products'
 * activation), once per x; the numerics resolved per device remove them again where they are exact (for_backend(), a placement's stages) */
int quantised_level(const sk_graph *g);
Bound *bound_graph(const std::vector<sk_expr *> &roots, const std::vector<sk_dim_range> &ranges, int q8_level = 0, int autocast = 0);
int autocast_level(const sk_graph *g);   /* (compiler 4) 1: a training step's values in autocast's dtypes (autocast_values()); 0: as written (matmul_precision 'highest') */
Bound *bound_decomposed(sk_context *ctx, Bound *b);   /* every named operation (and decomposable external node) replaced by primitives (NULL after the error) */
Bound *bound_expand(sk_context *ctx, Bound *b, const std::set<const sk_expr *> &nodes);
extern thread_local int tl_cost_known_only;              /* (compiler round 8) the cost model measures nothing (graph.cpp) */
extern thread_local bool tl_cost_assumed;
bool fusion_wanted();                                    /* (compiler round 2) */
SK_API bool typed_products_ok(const BackendRec *be, const sk_program *p);   /* (compiler 4) graph.cpp; SK_API: tests/core/typed_product.cpp */
SK_API std::string plan_info_of(const sk_backend &b, void *plan);   /* (compiler 4) a plan's plan_info(), whole (graph.cpp; SK_API: tests/core/plan_info_whole.cpp) */
Bound *bound_typed(sk_context *ctx, Bound *b, BackendRec *be, const sk_program *p);   /* (compiler 4) the backend's compute dtypes made steps (graph.cpp) */
Bound *bound_fused(sk_context *ctx, Bound *b, const std::map<const sk_expr *, std::vector<int64_t>> *sizes = nullptr, BackendRec *be = nullptr, const sk_program *sized = nullptr, const std::vector<std::vector<const sk_expr *>> *groups = nullptr, std::map<const void *, std::vector<const sk_expr *>> *members = nullptr);   /* (be, sized: b's program as be is asked about it; the steps be computes inside operations of its own are left as they are) */     /* b's fusion groups formed into generated kernels (kernel.cpp; sizes: its nodes' at a run's); null: none */
int fused_kernels_in(const Bound *b);                    /* the generated kernels among b's steps */   /* those nodes replaced by their decompositions (one level) */
std::shared_ptr<Prog> prog_specialised(const Bound *b, const std::function<int64_t(const sk_step &, int)> &input_dim, const std::function<bool(const sk_step &, std::vector<int64_t> &)> &input_val);   /* (archs round 10) b's program at its inputs' sizes */
/* replaces inputs (bindings) and/or the nodes in `expand` by their decompositions (one level: a decomposition may contain named operations)
 * in the trees of roots; results get new references. known_inputs: the input names that bindings may name (NULL: the inputs of the trees). */
bool substitute(sk_context *ctx, const sk_binding *bindings, size_t nb, const std::vector<sk_expr *> &roots, std::vector<sk_expr *> &results, const std::vector<std::string> *known_inputs,
	const std::set<const sk_expr *> *expand, const std::map<const sk_expr *, sk_expr *> *replace = nullptr, bool placed = false);   /* replace: nodes by other ones (borrowed); placed: a rebuilt node keeps its place among the steps */
/* the nodes of b that read an activation quantisation back (a cast of a cast to Q8_1): what substitute() with them in `expand` removes (each one
 * becomes the quantised value's source, cast to its dtype) */
std::set<const sk_expr *> q8_1_readbacks(const Bound *b);
/* the numerics a program under `num` (SK_NUMERICS_*) and prefer `prio` runs with on backend be's device (empty: the backend's first):
 * SK_NUMERICS_EXACT where its activation quantisations go (libskein removes them), 'auto' as 'mixed' where they stay, else num. (cleanup) The
 * one resolution: a stage, a bound graph, the stages' listing, a stage's claims and units() are given it (keeps_q8_1() and four resolutions
 * that differed: 'mixed' on a device without integer products stayed 'mixed' in a bound graph's program and became 'exact' in a stage's) */
int32_t numerics_for(int32_t num, int32_t prio, BackendRec *be, const std::string &device);
/* does the backend claim step i of p (a named operation or an external node)? why: the reason when not */
bool backend_claims(BackendRec *be, const sk_program *p, uint32_t i, char *why, size_t whylen);
int attention_choice(BackendRec *be, const sk_program *p, uint32_t i, const sk_expr *x, char *why, size_t whylen, std::vector<std::string> *declined = nullptr);   /* (compiler round 4) 0: the backend's attention; 1, 2: the standard library's flashAttention, flashDecoding, measured faster on the program's device */
bool kernel_cost_declines(BackendRec *be, const sk_program *p, uint32_t i, const sk_expr *x, char *why, size_t whylen, bool known_only);
bool retime_one();                 /* (compiler 4, item ii) a measurement refused under load timed now, if no run is live; true while any wait */
bool retime_waiting();
void timing_counts(uint64_t *timed, uint64_t *waiting);
extern std::atomic<uint64_t> g_fusion_passes, g_kernel_compiles;   /* (compiler 4, item 1+4: explain()) fusion passes run and kernel sources compiled in this process */   /* (explain()) measurements made, and waiting (Pending), in this process */
void compile_thread_wake();        /* (run.cpp) the compile thread started if it is not, and woken: it times the waiting measurements when idle */   /* (compiler round 4) fusion's cost model: the kernel of step i is measured slower than its operations on the program's device */
bool backend_runs_kernels(BackendRec *be, const char *device);   /* whether fusion groups are worth forming for a program on be's device (sk_backend.runs_kernels; a backend that claims nothing: no) */
/* what the decomposition of the node x (a named operation or a decomposable external node) costs for operands of the types `in`, down to primitives:
 * its operations, the bytes of their results, the largest of them */
bool decomposition_stats(const sk_expr *x, const std::vector<Type> &in, uint32_t *ops, uint64_t *bytes, uint64_t *peak, BackendRec *be = nullptr, const sk_program *policy = nullptr, int depth = 0,
	uint64_t *peak_emulated = nullptr, uint64_t align = 1);
/* the option that makes the decomposition of a named operation an error (require_kernels=true) */
bool kernels_required(const std::vector<std::string> &options);

struct DimBound { std::string name; int64_t min, typical, max; };

} // namespace sk

struct PlanCache {
	std::mutex mu;
	std::map<std::string, std::weak_ptr<sk::Compiled>> m;   /* (not held: a plan lives as long as the graphs that use it; cleanup 12) */
	/* the plans that hold nothing on a device and no captured tensors (the reference backend's, a backend's that keeps only its own bookkeeping), the last 512 made: they
	 * are held, so that a graph made again for the same structure (a Graph built in a loop, a test's temporary one) finds its plan instead of compiling it again.
	 * A plan with device memory is not: it goes with its graphs (plans_released_with_project.phpt) */
	std::deque<std::pair<std::shared_ptr<sk::Compiled>, uint64_t>> keep;   /* (each with the bytes it holds: what it captured, what its stages hold) */
	uint64_t keep_bytes = 0;
	/* (mu held) holds c, the oldest first out: at most 512 plans and 64 MiB between them, so that a long session making graphs cannot pin memory without limit */
	void hold(std::shared_ptr<sk::Compiled> c, uint64_t bytes)
	{
		keep.emplace_back(std::move(c), bytes);
		keep_bytes += bytes;
		while (keep.size() > 512 || keep_bytes > (64u << 20)) { keep_bytes -= keep.front().second; keep.pop_front(); }
	}
};

struct JobList {
	std::mutex mu;
	std::set<sk_job *> jobs;
};

namespace sk {
struct Batcher;   /* run.cpp: the calls of a graph waiting to run as one */
struct BatchInfo {   /* batch.cpp */
	bool ok = false, declared = false;   /* declared: an input has a dimension named batch */
	bool pad_ok = true;             /* a pass may be padded with copies of its first call (run.cpp, launch): true while every op that writes a slot pool is a pure function of the old pool and its own row's
	                                 * inputs (set_rows, attention_kv with slots), so that a copy writes what the call writes. An op that accumulates into a slot must clear it (batch.cpp) */
	std::string reason;             /* why the rows are not independent */
	std::vector<int> in_axis, out_axis;   /* per input and output: the batch axis (-1: shared by the rows; BATCH_POOL: a slot pool the rows write) */
	std::unordered_map<const sk_expr *, int> axis;   /* of every value of the graph (a pipeline's hand-overs between stages) */
};
constexpr int BATCH_POOL = -4;   /* (and BATCH_SIZE -5: the batch dimension of a batched value, inside batch.cpp only) */
constexpr int BATCH_SIZE = -5;
/* sk_graph_config(): the graph's shared settings, changed in place (the holder of the graph configures it; every call sees the change from its next
 * batch). kv: policy keys "key=value" (they win over the graph's options); stage: per stage selector (its index or its device), "max_batch=..." */
/* a graph's pipeline (run.cpp): its stages, each a graph of its own with its own coalescing queue (one stage: the graph itself) */
struct PStage {
	sk_graph *g = nullptr;
	bool own = false;                          /* held (a stage of a split; not the graph itself) */
	std::string device;                        /* the stage's device: config "stage.<device>.<key>" */
};
struct Pipeline {
	std::vector<PStage> st;
	std::map<std::string, size_t> last_reader;   /* a hand-over between stages ("#<step>"): the last stage that reads it */
	std::string why;                           /* a placed graph run as one stage: why it is not split into a pipeline */
	std::mutex mu;
	/* per set of requested outputs of the graph: per stage, the outputs of its graph to compute: (index, the requested output it is, -1: a hand-over) */
	std::map<std::vector<uint32_t>, std::vector<std::vector<std::pair<uint32_t, int>>>> outs;
	~Pipeline();
};
struct GraphConfig {
	std::mutex mu;
	std::vector<std::string> kv;
	std::map<std::string, std::vector<std::string>> stage;
};
}

struct sk_graph {
	std::atomic<uint32_t> rc{1};
	std::atomic<bool> fuse_strict{ false };    /* (compiler 4) a plan of it did not fit its device: fusion's memory rule without its margin from then on (run.cpp prepare_fitting()) */
	sk_context *ctx = nullptr;
	std::vector<std::string> out_names;
	std::vector<sk_expr *> outs;               /* held */
	std::vector<std::string> in_names;
	std::vector<sk_expr *> ins;                /* held */
	std::vector<sk_named_expr> outs_view, ins_view;
	std::string backend;
	bool where_named = false;                  /* sk_graph_with_backend() said where it runs (a backend, devices or a placement; backend is "" for
	                                            * an automatic one): the default project then leaves it there (round 97) */
	bool default_soft = false;                 /* the default project chose its device (nothing named one): a graph that device's backend does not
	                                            * run (an operation or dtype it declines) falls back instead of failing (prepare(): default_stage) */
	std::string default_dev, default_cpu;      /* that device ("ggml:ggml-cuda:0") and its backend's CPU device ("ggml:ggml-cpu:0", or "") */
	int default_stage = 0;                     /* 0 the device; 1 placed over it, its backend's CPU device and the reference backend; 2 that CPU
	                                            * device; 3 the reference backend */
	std::vector<std::string> options;
	std::string opt_key;
	std::vector<std::string> metadata;         /* sk_graph_with_metadata(): "key=value" (not part of plans: a description) */
	std::vector<const char *> metadata_view;
	std::vector<sk::DimBound> dims;
	std::recursive_mutex mu;                   /* its bound programs and their plans (cache below): held by a compile, and by what reads the plans */
	std::map<std::vector<uint32_t>, std::unique_ptr<sk::Bound>> cache;
	/* (compiler 4, item ii) what a run of a shape compiled before needs, read without mu (a compile holds mu for seconds, on libskein's compile
	 * thread or another fiber's): the prepared runs (hits), last_req, the in-place answer, batch, batcher and pipeline. Written under both locks
	 * where mu is held too (mu first, then hit_mu) */
	std::mutex hit_mu;
	struct Hit {
		std::vector<uint32_t> req;
		uint64_t gen = 0;                        /* options_gen() it was prepared at (0: never a hit: a placed graph's options carry its budgets) */
		size_t nb = 0;
		std::vector<const char *> name_ptrs;     /* (as Bound::Memo's) */
		std::vector<int> map;
		std::vector<int64_t> key;                /* memo_key(): dtypes, devices and shapes of the inputs */
		bool any_shape = false;                  /* the plan is not per shape (the backend's plan of the symbolic program): the key's sizes are not compared */
		bool bounded = false;                    /* (compiler 4, item 1+4) the plan of a bound: every count from 2 (a count of 1 has a plan of its own) */
		std::vector<const DLManagedTensorVersioned *> params;
		sk::Bound *eb = nullptr;                 /* (owned by cache: the list is cleared wherever a Bound of it is replaced or freed) */
		std::weak_ptr<sk::Compiled> c;           /* (not held: the plan lives as long as the graphs that use it) */
	};
	std::vector<Hit> hits;                     /* most recent last; at most 64 */
	std::vector<uint32_t> last_req;            /* the outputs the last run computed (placement() reports that run's plan) */
	std::vector<char> last_in_place;           /* (widen round 10) per output of that run's program: written into the memory of one of its inputs */
	std::set<std::string> last_in_place_on;    /* (the devices of that memory, device_name_of()) */
	std::vector<std::pair<int32_t, std::string>> last_in_place_at;   /* (compiler round 14) per such output: the program input whose memory it is, and that memory's device */
	std::vector<std::tuple<const char *, int32_t, int32_t>> in_place_scratch;   /* (place_dst(): the key it builds each run, kept for the next: no allocation per run; swapped with in_place_key when it differs) */
	std::vector<std::tuple<const char *, int32_t, int32_t>> in_place_key;   /* (ternary round 6) the inputs' and destinations' memory that last_in_place was found from */
	std::shared_ptr<sk::Compiled> last_placed; /* the placement of the last run when it is made per shape (placement_specialises()), and its input names */
	std::vector<std::string> last_placed_names;
	std::vector<std::vector<int64_t>> pipe_at;  /* (backlog sprint) its pipeline's placement (pipeline_split()): the sizes of the program's inputs it was
	                                            * planned at (one row), dtype bits 0 where an input was not given; placement() with no inputs reports
	                                            * that plan at them (its runs go through the stages' graphs, which record nothing here). Empty: none */
	std::vector<DLDataType> pipe_dt;
	std::shared_ptr<sk::BatchInfo> batch;      /* batch_info(): computed on first use */
	std::shared_ptr<sk::Batcher> batcher;      /* run.cpp: dynamic batching of concurrent runs */
	std::mutex bp_mu;                          /* (round 85) batch_policy()'s last answer, by the options it was resolved from */
	std::string bp_key;
	int64_t bp_rows = 0, bp_tokens = 0;
	bool bp_on = false;
	uint64_t q8_gen = 0; int q8l = 0;          /* (cleanup round 1) quantised_level() at that settings generation (options_gen()) */
	uint64_t bp_gen = 0, pk_gen = 0;           /* (round 88) the settings generation of bp_* and pk (settings_gen + selection_gen; 0: none): a graph that is not
	                                            * placed reads them without making its options again (two vectors of strings a call) */
	std::string pk;                            /* its policy's key (graph.cpp: policy_key_of) */
	std::mutex out_ix_mu;                      /* (round 88) out_names by name (sk_run: the outputs asked for, found without comparing every name) */
	std::unordered_map<std::string_view, uint32_t> out_ix;
	std::vector<uint32_t> last_out;            /* (ternary round 6) the outputs the last call asked for by name: the next asks for the same (checked by name) */
	std::shared_ptr<sk::Pipeline> pipeline;    /* run.cpp: the stages its batched calls go through (made at the first) */
	bool batch_member = false;                 /* a graph that runs coalesced calls (it is not batched again) */
	std::shared_ptr<sk::GraphConfig> config = std::make_shared<sk::GraphConfig>();   /* sk_graph_config(): shared with the graphs it runs internally */
	int stage = -1;                            /* a pipeline stage's graph: its index (its configured stage settings are its policy's: graph_options()) */
	int ctl = -1;                              /* control.cpp: whether it holds a while_loop or cond (-1: not known yet) */
	std::atomic<int> ctl_host{0};              /* 0: not known yet; 1: its backend does not claim them, it runs in parts (ctl_run); 2: claimed */
	std::map<std::vector<uint32_t>, std::shared_ptr<sk::CtlPlan>> ctl_plans;   /* per set of outputs: its parts */
	std::map<std::vector<uint32_t>, std::shared_ptr<void>> tp_plans;   /* tp.cpp: per set of outputs, its tensor-parallel plan (the shard graphs) */
	/* projects (project.cpp) */
	sk_project *project = nullptr;             /* held: sk_project_attach() (copied to derived graphs); NULL: the default project */
	std::string proj_name;                     /* its name there ("": the metadata's "model", else "graph") */
	int proj_rank = 1;                         /* SK_RANK_* */
	std::atomic<bool> in_default{false};       /* the default project counts it (its holder goes with the graph) */
	std::mutex rt_mu;                          /* (runtimes, added_in) */
	std::map<std::pair<const sk_project *, uint64_t>, sk_graph *> runtimes;   /* a recipe's: the graphs projects run for it (sk_project_graph; held) */
	const sk_project *rt_last_p = nullptr;     /* (ternary round 6) sk_project_graph()'s last answer for this recipe: in project rt_last_p at its
	                                            * generation rt_last_pgen, the runtime of key rt_last_gen (or, rt_last_self, the recipe itself) */
	uint64_t rt_last_pgen = 0, rt_last_gen = 0;
	bool rt_last_self = false;
	std::vector<sk_project *> added_in;        /* the projects it was added to (sk_project_add; not held) */
	std::mutex last_mu;
	std::weak_ptr<sk::Compiled> last_c;        /* the plan of its last run, and the tensors bound to it (sk_graph_memory()) */
	std::vector<sk::StateRef> last_state;
	std::vector<const void *> last_params;     /* the data of the captured tensors of its last run (not the plan's program's: project.cpp rows_of()) */
	void views();
};

namespace sk {

/* sk_run's preparation: everything a run needs, resolved on the calling thread */
struct RunPrep {
	const sk_graph *g = nullptr;               /* the graph (archs round 9: its project's accounting, for a placement made at the run) */
	Bound *b = nullptr;                        /* the bound that runs (possibly an expansion) */
	sk_context *ctx = nullptr;
	std::shared_ptr<Compiled> c;
	std::vector<const DLManagedTensorVersioned *> ins;
	std::vector<const DLManagedTensorVersioned *> params;
	std::vector<const char *> names;           /* requested output names, for messages (the graph's strings) */
	std::shared_ptr<struct FrontRun> fr;       /* a run through a lookup front: the backend's arrays and the rows looked up (held until the run completes) */
	bool defer = false;                        /* (round 96) SK_RUN_DEFER: the backend's run_deferred */
	bool any_shape = false;                    /* (item ii) the plan and bound are those of every shape of these dtypes and ranks (prepare_hit()) */
	bool bounded = false;                      /* (compiler 4, item 1+4) the plan of a bound (ones_specialised() has the count 1's) */
};
const BatchInfo &batch_info(sk_graph *g);
bool batch_policy(sk_graph *g, int64_t *max_rows, int64_t *max_tokens = nullptr, int stage = 0, const char *device = nullptr);
std::vector<std::string> graph_options(const sk_graph *g, bool with_caps = true);   /* its options, then its configured policy keys (which win); with_caps: and a placed graph's project budgets (project_caps(): its arrangement) */
void batch_counts(sk_graph *g, uint64_t *runs, uint64_t *calls, uint64_t *passes = nullptr, uint64_t *rows = nullptr);
/* (round 103) a stage's queue measured: JSON members (",\"busy_share\":..." ...) for stats, and the graphs its coalesced runs ran (held: release them) */
std::string batch_detail(sk_graph *g, std::vector<sk_graph *> *composed);
sk_graph *graph_with_outputs(const sk_graph *g, std::vector<std::string> names, std::vector<sk_expr *> outs);
sk_status prepare(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, RunPrep &rp);
bool prepare_hit(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, RunPrep &rp);   /* (item ii) a prepared run, without g->mu */
void hits_clear(sk_graph *g);
bool hits_possible(const sk_graph *g);
sk_status run_sync(RunPrep &rp, DLManagedTensorVersioned **dst, DLManagedTensorVersioned **outs, bool *wrote);   /* dst/outs per program output; *wrote: the backend wrote into dst */
/* control.cpp: a graph with a while_loop or cond that its backend does not claim, run in parts (synchronously) */
bool graph_has_ctl(sk_graph *g);
/* tp.cpp (tp round 3): a graph placed tensor-parallel (the placement option "tensor" over its devices) and its run */
bool tp_wanted(const sk_graph *g);
sk_status tp_placement(sk_graph *g, const sk_binding *inputs, size_t n, char **json_out);
sk_status tp_run(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, const sk_run_options *opts, sk_job **out);
sk_status ctl_run(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, const sk_run_options *opts, sk_job **out);
/* run.cpp: a finished job's results that are views of an input: f(input) gives an owning tensor instead (NULL: keep the view) */
void ctl_own_results(sk_job *j, const std::function<DLManagedTensorVersioned *(const DLManagedTensorVersioned *)> &f);
sk_status copy_any(sk_context *ctx, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src, const char *what);
DLManagedTensorVersioned *shared_view(DLManagedTensorVersioned *t, int uses, std::vector<DLManagedTensorVersioned *> &views);

/* projects (project.cpp): around each run of sk_run, after prepare(); *lease: the project to give it back to (NULL: none taken) */
struct Lease { sk_project *p = nullptr; std::vector<std::string> phys; bool turn = false; };
/* *wait: not granted yet; the job (job, given) waits: lease_wake(job) when it should look again (sk_run's lease pump calls lease_begin again);
 * *token is its place in the queue (lease_unwait() when it goes before) */
sk_status lease_begin(sk_graph *g, RunPrep &rp, Lease &lease, void *job, std::shared_ptr<void> *token, bool *wait);
void lease_end(Lease &lease, const sk_graph *g);
void lease_unwait(sk_graph *g, std::shared_ptr<void> &token);
extern void (*lease_wake)(void *job);
void project_forget(sk_graph *g);          /* (sk_graph_release) */
void project_forget_recipe(sk_graph *g);   /* (sk_graph_release: a recipe's projects and graphs) */
sk_status project_compile_failed(sk_graph *g, sk_status st);   /* a plan that did not fit its device when compiled: in a project, the holders */
/* (residency) a run of a plan on a device: where it ran and what it was bound to (graph.cpp's ledger) */
/* (residency) a tensor made resident on a device and counted against its project until its storage is freed: key is its data address on the device (the
 * address a graph's state row names it by: a live row counts it already) */
struct ResCharge { uint64_t bytes; const void *key; std::atomic<bool> alive{ true }, give_back{ false }; };   /* give_back: a compile ran out of memory: the owner is asked to put it back on the host */
struct ResCharges { std::mutex mu; std::vector<std::weak_ptr<ResCharge>> v; };   /* per project and physical device */
struct ResSite { sk_context *ctx; const sk_graph *g; const void *plan; uint64_t run; DLDevice dev; std::string target; };
void placement_release_input_copies(const void *host);   /* (placement.cpp) */
SK_API void residency_host_read(const DLManagedTensorVersioned *const *ins, size_t nin);   /* (residency) a run on the CPU read these host tensors: they stay in host memory */
SK_API void residency_note(const ResSite &s, const DLManagedTensorVersioned *const *ins, size_t nin, const DLManagedTensorVersioned *const *outs, size_t nout);   /* (SK_API: tests/core/residency_identity.cpp) */
bool device_of_name(const std::string &name, DLDevice *out);
uint32_t device_flags_of_name(const std::string &name);   /* the sk_backend_device flags of a device by name (0: not found) */
size_t residency_mark_giveback(struct sk_project *p);   /* (project.cpp) marks every live promoted tensor of the project to be given back; how many are live */
void residency_register_list(const std::shared_ptr<ResCharges> &l);
SK_API uint64_t residency_room(uint64_t cap, uint64_t weights, uint64_t state, const std::map<const void *, uint64_t> &rows, const std::vector<std::pair<const void *, uint64_t>> &charges);   /* (the arithmetic of the room, tests/core/residency_room.cpp) */
uint64_t project_promote_room(const sk_graph *g, const std::string &target, std::shared_ptr<ResCharges> *list);   /* (residency) what a host tensor made resident on a device may take under the project's budget */
bool project_make_room(sk_graph *g);       /* a compile ran out of device memory: an idle model's weights moved off a device (false: none) */
std::string project_caps(const sk_graph *g);
std::string project_cache(const sk_graph *g);   /* an explicit project's own cache directory ("": none) */
std::vector<std::string> project_policy(const sk_graph *g);
/* (round 88) bumped by every change of a project's or a graph's settings (sk_project_set_setting, sk_graph_config) */
extern std::atomic<uint64_t> settings_gen;
/* (compiler 4, item ii) runs started and not yet freed in this process (run.cpp: run_start() to job_free()), and runs started: a kernel timed while
 * either moved was timed beside other work and does not choose a lowering (kernel_cost_declines()) */
extern std::atomic<int64_t> runs_live;
extern thread_local bool tl_compile_thread;   /* (compiler 4) libskein's compile thread: a measurement there may wait for a quiet moment (quiet_wait()) */
extern std::atomic<uint64_t> run_starts;
/* (compiler 4, item ii) this thread is timing a kernel or an attention (kernel_measure(), attention_measure()): the runs it starts are the measurement's
 * own, not other work beside it (run_start() counts them in neither) */
extern thread_local bool tl_measuring;
/* (perf2) the live runs this thread runs synchronously (run.cpp run_start()). A run that compiles its plan inside itself (a placement's stages,
 * made by the placement's first run) does not use a device meanwhile: it is not live for that while (CompilingInRun), so that the kernels the
 * compile forms are measured for the plan it makes. Counted live, it kept every one of them unmeasured, queued for the compile thread, whose
 * answer only a later plan reads (a Trainer's step on one GPU: all its kernels, for the whole training) */
extern thread_local int64_t tl_runs_here;
struct CompilingInRun {
	int64_t n = tl_runs_here;
	CompilingInRun() { runs_live -= n; }
	~CompilingInRun() { runs_live += n; }
};
void timing_stop();                       /* (compiler 4, item ii) no measurement begins from now on, and one under way has ended (sk_shutdown(), exit) */
void devices_rpc_env();                   /* SKEIN_DEVICES' rpc:// servers into SKEIN_GGML_RPC, before the plugins load */   /* the policy settings of the project g runs in, "key=value" (round 60) */

/* placement (placement.cpp) */
struct PlacedStage { std::string target, device, phys; uint64_t total = 0; BackendRec *be = nullptr; void *plan = nullptr; uint64_t w = 0, s = 0, a = 0, ws = 0;
	std::vector<const void *> params; };   /* (archs round 9) params: the captured tensors a compiled stage reads (their data pointers) */
/* try_only: false (nothing given) when another thread holds the plan (a placement asking about the other plans of its project) */
bool placed_stages(void *plan, std::vector<PlacedStage> &out, bool try_only = false);
/* (archs round 9) per target ("backend:device"), the captured tensors (data pointers) that the graphs of g's project (g's own plans too) hold there now, as
 * the project's accounting has them (their compiled plans, the weights on the device); a placement of g's program counts them as held already */
std::map<std::string, std::set<const void *>> project_resident(const sk_graph *g);   /* (and g's own plans of other programs: same_placement()) */
void project_placed(const sk_graph *g, const std::shared_ptr<Compiled> &c);   /* (archs round 9) g's placement made by Project::placement(): it holds what its stages hold */
/* (archs round 9) the graph whose run is placing its program on this thread (set around a run: the placement is made at its first run) */
extern thread_local const sk_graph *tl_run_graph;
struct RunGraph { const sk_graph *was; explicit RunGraph(const sk_graph *g) : was(tl_run_graph) { tl_run_graph = g; } ~RunGraph() { tl_run_graph = was; } };
/* (archs round 10) whether a plan of the graph's is a placement of the program being placed on this thread: that plan itself (make_placement()
 * frees its stages before it makes the new ones), or another of the same steps on the same captured tensors (the plan Project::placement() places
 * to report, a copy of the recipe). project_resident() leaves such plans out: counted as held, a placement made again after a stage needed more
 * than estimated took the weights of the stages it had just freed as free, cut the program around them and ended in another plan
 * (Qwen2.5-0.5B under a 1500M budget: two stages on the GPU instead of one), and Project::placement() showed another plan than the one that runs */
bool same_placement(void *plan);
/* (archs round 10) set around Project::placement()'s report: project_resident() leaves out all of the graph's own plans. The report places a plan
 * of its own (another program object than the one its runs compiled), and the plan its runs use was made before any of the graph's stages held
 * anything; counted as held, those stages made the report another plan than the one that runs */
extern thread_local bool tl_report;
struct ReportScope { bool was; ReportScope() : was(tl_report) { tl_report = true; } ~ReportScope() { tl_report = was; } };
/* the policy the options resolve to (prefer, matmul_precision, deterministic, fused_kernels, numerics: what plan_for() gives a program it compiles)
 * written into p; false when an option's value is not valid */
bool apply_policy_of(std::vector<std::string> opts, sk_program &p);
sk_status placement_estimate(const Prog &prog, const std::vector<sk_scalar> &scalars, const std::vector<std::string> &opts, const std::string &caps, double *seconds,
	std::map<std::string, double> *links, std::map<std::string, uint64_t> *bytes = nullptr, std::map<std::string, uint64_t> *workspace = nullptr, std::map<std::string, uint64_t> *working = nullptr);   /* step 8: seconds per run of a placement planned with caps (nothing compiled) */   /* the stages of the current placement (on the host: left out) */

/* the stages of a placed graph as graphs of their own (its pipeline, made from the placement for these inputs); none: it runs as one stage
 * (pl.why says why); false after fail() */
bool pipeline_split(sk_graph *g, const sk_binding *inputs, size_t n, Pipeline &pl);
struct SplitStage { std::string backend, device; std::vector<std::string> options; };
sk_status placement_split(void *plan, const DLManagedTensorVersioned *const *inputs, std::vector<int32_t> &step_stage, std::vector<SplitStage> &stages);
extern BackendRec placer_rec;
bool placement_requested(const std::vector<std::string> &options);
bool placement_specialises(const std::vector<std::string> &options);
std::string placement_backend(const std::vector<std::string> &options);
/* in_place, on (optional): per output of the program, a result the run writes into the memory of one of its inputs, and that memory's devices;
 * at (compiler round 14): per such output, the program input it is written into and the device of its memory */
sk_status placement_json(void *plan, const DLManagedTensorVersioned *const *inputs, const std::vector<std::string> &names, std::string &json,
	const std::vector<char> *in_place = nullptr, const std::set<std::string> *on = nullptr, const std::vector<std::pair<int32_t, std::string>> *at = nullptr);
std::string profile_fingerprint();
/* (placement.cpp, cleanup round 1) a device's identity, one owner: its name and its hardware, what its measured speeds belong to (an entry of the
 * fingerprint, a probed speed's key). A device of this process's host memory is the host, the same for every such device: "<name>|host|<the
 * machine's memory, MiB>" (not the process's limit, and not what its plugin reports); another device is "<name>|<physical id>|<memory, MiB>" */
std::string device_identity(const std::string &name, const char *phys, bool local_host, uint64_t memory_bytes);
/* the first identity of fingerprint now that fingerprint saved lacks ("": none), the drivers' and those of the devices named in devices (nullptr:
 * every device). The one comparison of fingerprints: a device profile's (load_profile) and a saved project's (sk_project_load) */
std::string fingerprint_lacks(const std::string &saved, const std::string &now, const std::set<std::string> *devices);
/* round 67 (placement.cpp): a program's tables only looked up in, kept in host memory for a backend whose device is not (a front: the program
 * without those lookups, and the rows each run reads); NULL when there is none */
struct FrontRun { std::vector<const DLManagedTensorVersioned *> params, ins; std::vector<sk_scalar> scalars; std::vector<DLManagedTensorVersioned *> rows; ~FrontRun(); };
LookupFront *lookup_front_make(BackendRec *be, const sk_program *p, const DLManagedTensorVersioned *const *params, const std::vector<std::string> &options);
void lookup_front_free(LookupFront *f);
const sk_program *lookup_front_program(LookupFront *f);
std::string lookup_front_key(const LookupFront *f);
const DLManagedTensorVersioned *const *lookup_front_params(LookupFront *f);
const char *const *lookup_front_param_paths(LookupFront *f);
const uint64_t *lookup_front_param_offsets(LookupFront *f);
sk_status lookup_front_prepare(LookupFront *f, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *ins, const sk_scalar *scalars, std::shared_ptr<FrontRun> &out, bool count = true);   /* count false: a report's rows (no run of the tables) */
const std::vector<int32_t> &lookup_front_inputs(const LookupFront *f);   /* (cleanup) per input of its program: the program's input, or -1 (a lookup's rows) */
std::string lookup_front_words(const LookupFront *f);   /* a line per table: where, why, the reading rate measured */
std::string lookup_front_json(const LookupFront *f);
std::vector<uint8_t> mapped_params(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_backend_device *d);   /* (cleanup 6) the tables d reads where they are: sk_program.param_mapped */
std::string placement_lookup_words(void *plan);
/* (round 99) a placed plan as recorded (sk_graph_plan_json): {"stages": [{"target", "steps": "0-11,14"}], "devices": [{"target", "physical",
 * "memory"}]}, the stages' backends' plan_info in *info (one per stage), the targets' profiles as the placement used them in *profile; "" if
 * it has not been placed yet */
std::string placement_record(void *plan, std::string *info, std::string *profile, bool counters = false);   /* counters: the stages' info with their run_ counters (stats), not as recorded (fingerprinted) */
bool placement_holds_nothing(void *plan);   /* a placed plan whose stages are made and hold next to nothing (plan_memory of at most a megabyte each): it may be kept for a graph made again (PlanCache::keep) */
uint64_t placement_whole_runs(void *plan);   /* the runs of a placed plan that its one stage took as the whole program */
uint64_t placement_in_place_searches(void *plan);   /* (compiler 4) the runs of a placed plan that searched their binding for results written into inputs' memory */
std::string skj_json(const skj *v, const char *skip);   /* a JSON value written out, without the object members whose names start with skip */
const sk_backend_device *backend_device(BackendRec *be, const std::vector<std::string> &options);
std::string lookup_kept_words(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_backend_device *d);   /* the tables that stay with the work, and why */   /* a placed plan's tables looked up on the host, measured */

} // namespace sk
