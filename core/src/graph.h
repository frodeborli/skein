/* Programs (a DAG flattened for backends), compiled plans, bound programs (a program with the tensors and scalars of one set of
 * outputs) and graphs. */
#pragma once

#include "core.h"
#include <set>
#include <map>
#include <functional>

namespace sk {

struct Prog {
	sk_program p{};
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
};

struct Compiled {
	BackendRec *be = nullptr;
	void *plan = nullptr;
	std::shared_ptr<Prog> prog;
	std::vector<sk_expr *> held;               /* the captured tensors a CONST_PARAMS plan was built from */
	std::mutex ref_mu;
	void *ref_plan = nullptr;                  /* the reference backend's plan, for runs the backend hands back (SK_E_UNSUPPORTED) */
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
	bool has_decomp = false, has_unnamed = false;
	std::atomic<uint64_t> avg_ns{0};
	std::atomic<uint32_t> nruns{0};
	std::unique_ptr<Bound> expanded, expanded_u;
	std::map<std::string, std::shared_ptr<Compiled>> spec;   /* SK_BACKEND_STATIC_SHAPES: per input shape signature */
	std::vector<bool> spec_sread; bool spec_sread_known = false;   /* the scalars that shape values are computed from (structural: found once) */
	~Bound();
};

/* specialize.cpp: the dimensions of every step (nsteps x SK_MAX_NDIM, -1 unknown) from input_dim (a step and an axis: its size, or -1),
 * and per step the operand codes rewritten to known shape values (empty: unchanged); scalars_read: the scalars the values came from */
void propagate(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_scalar *scalars, const std::function<int64_t(const sk_step &, int)> &input_dim,
	std::vector<int64_t> &out, std::vector<std::vector<int64_t>> *out_iv = nullptr, std::vector<bool> *scalars_read = nullptr);

/* the program of these roots; NULL after fail() */
Bound *bound_build(const std::vector<sk_expr *> &roots, const std::vector<sk_dim_range> &ranges);
Bound *bound_decomposed(sk_context *ctx, Bound *b);   /* every composite with a decomposition replaced by it (NULL after the error) */
/* replaces inputs (bindings) and/or composites (expand: 1 every composite, 2 those that no backend names) in the trees of roots;
 * results get new references. known_inputs: the input names that bindings may name (NULL: the inputs of the trees). */
bool substitute(sk_context *ctx, const sk_binding *bindings, size_t nb, const std::vector<sk_expr *> &roots, std::vector<sk_expr *> &results, const std::vector<std::string> *known_inputs, int expand);

struct DimBound { std::string name; int64_t min, typical, max; };

} // namespace sk

struct PlanCache {
	std::mutex mu;
	std::map<std::string, std::shared_ptr<sk::Compiled>> m;
};

struct JobList {
	std::mutex mu;
	std::set<sk_job *> jobs;
};

struct sk_graph {
	std::atomic<uint32_t> rc{1};
	sk_context *ctx = nullptr;
	std::vector<std::string> out_names;
	std::vector<sk_expr *> outs;               /* held */
	std::vector<std::string> in_names;
	std::vector<sk_expr *> ins;                /* held */
	std::vector<sk_named_expr> outs_view, ins_view;
	std::string backend;
	std::vector<std::string> options;
	std::string opt_key;
	std::vector<sk::DimBound> dims;
	std::recursive_mutex mu;
	std::map<std::vector<uint32_t>, std::unique_ptr<sk::Bound>> cache;
	std::vector<uint32_t> last_req;            /* the outputs the last run computed (placement() reports that run's plan) */
	void views();
};

namespace sk {

/* sk_run's preparation: everything a run needs, resolved on the calling thread */
struct RunPrep {
	Bound *b = nullptr;                        /* the bound that runs (possibly an expansion) */
	std::shared_ptr<Compiled> c;
	std::vector<const DLManagedTensorVersioned *> ins;
	std::vector<const DLManagedTensorVersioned *> params;
	std::vector<const char *> names;           /* requested output names, for messages (the graph's strings) */
};
sk_status prepare(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, RunPrep &rp);
sk_status run_sync(RunPrep &rp, DLManagedTensorVersioned **dst, DLManagedTensorVersioned **outs, bool *wrote);   /* dst/outs per program output; *wrote: the backend wrote into dst */
sk_status copy_any(sk_context *ctx, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src, const char *what);
DLManagedTensorVersioned *shared_view(DLManagedTensorVersioned *t, int uses, std::vector<DLManagedTensorVersioned *> &views);

/* placement (placement.cpp) */
extern BackendRec placer_rec;
bool placement_requested(const std::vector<std::string> &options);
std::vector<std::string> placement_backends(const std::vector<std::string> &options, const std::string &deflt);
sk_status placement_json(void *plan, const DLManagedTensorVersioned *const *inputs, const std::vector<std::string> &names, std::string &json);
std::string profile_fingerprint();

} // namespace sk
