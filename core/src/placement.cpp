// SPDX-License-Identifier: MIT OR Apache-2.0
/* Placement in libskein: a graph whose backend options list "devices" runs on several targets, (backend, device) pairs of any loaded
 * plugin. The planner (place/place.c) cuts the program into stages along its order; each stage is a program
 * of its own, compiled by its target's backend for its device (the compile option "device") and run with run(). Values that cross a
 * stage boundary are DLPack tensors: a stage on another device receives them through host memory (sk_transfer to "cpu"; the backend
 * uploads), one on the same device as it is. A zero-copy hand-over between two backends on one physical device is not done yet.
 *
 * The placement is made at the first run (the sizes of the inputs decide the unknown dimensions when there are no bounds), again when an
 * input outgrows what it assumed, and again without a target whose stage failed at run time (with a warning). "placement": "replicate"
 * makes one single-target placement per device and sends each run to the least busy one. The placer is a backend of libskein's own,
 * not in the registry: graph.cpp selects it when the options ask for placement. */
#include "graph.h"
#include "place/plc.h"
#include "mapped.h"

#include <algorithm>
#include <thread>
#include <chrono>
#include <cmath>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <cctype>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <cstddef>
#include <functional>
#include <map>
#include <set>
#include <unordered_set>
#include <unistd.h>
#include <condition_variable>
namespace sk { namespace bld { extern thread_local std::map<const sk_expr *, std::vector<int64_t>> *tl_dim_hint; } }   /* (ops.cpp: the decompositions' sizes) */
namespace sk { extern thread_local const sk_graph *tl_compiling; }   /* (graph.cpp: the graph prepared on this thread) */

namespace sk {

namespace {

static std::string lk_rate(uint64_t runs, uint64_t rows, uint64_t sent, int64_t first, int64_t last, uint64_t ns);

static std::string lk_bytes(double b)
{
	char o[64];
	if (b >= 1073741824.0) snprintf(o, sizeof o, "%.2f GB", b / 1073741824.0);
	else if (b >= 1048576.0) snprintf(o, sizeof o, "%.1f MB", b / 1048576.0);
	else if (b >= 1024.0) snprintf(o, sizeof o, "%.1f KB", b / 1024.0);
	else snprintf(o, sizeof o, "%.0f bytes", b);
	return o;
}

/* one table's line: where it is, why, and its reading rate as measured (runs, rows read and bytes sent per run, per second over the runs) */
static std::string lk_line(const std::string &what, uint64_t bytes, const std::string &device, uint64_t runs, uint64_t rows, uint64_t sent, int64_t first, int64_t last, uint64_t ns)
{
	std::string s = "A table only looked up in (" + what + ", " + lk_bytes((double)bytes) + ") stays in host memory and is looked up there; " + device
		+ " gets only the rows each run reads (the graph uses the table for nothing else).";
	return s + lk_rate(runs, rows, sent, first, last, ns);
}

/* the measured reading rate of a table looked up on the host, in words (" Measured over ...") */
static std::string lk_rate(uint64_t runs, uint64_t rows, uint64_t sent, int64_t first, int64_t last, uint64_t ns)
{
	std::string s;
	char b[300];
	if (!runs) return " No run yet.";
	double secs = last > first ? (double)(last - first) / 1e9 : 0;
	snprintf(b, sizeof b, " Measured over %" PRIu64 " run%s: %.1f rows and %s sent per run, %.1f us per lookup", runs, runs == 1 ? "" : "s", (double)rows / (double)runs, lk_bytes((double)sent / (double)runs).c_str(), (double)ns / (double)runs / 1e3);
	s += b;
	if (secs > 0 && runs > 1) { snprintf(b, sizeof b, "; %.0f rows/s, %s/s", (double)(rows) / secs, lk_bytes((double)sent / secs).c_str()); s += b; }
	return s + ".";
}

static std::string lk_json(const std::string &what, uint64_t bytes, const std::string &device, uint64_t runs, uint64_t rows, uint64_t sent, int64_t first, int64_t last, uint64_t ns)
{
	char b[600];
	double secs = last > first ? (double)(last - first) / 1e9 : 0;
	snprintf(b, sizeof b, "{\"table\":\"%s\",\"bytes\":%" PRIu64 ",\"where\":\"host\",\"for\":\"%s\",\"runs\":%" PRIu64 ",\"rows_read\":%" PRIu64 ",\"bytes_sent\":%" PRIu64 ",\"rows_per_run\":%.17g,\"bytes_per_run\":%.17g,\"rows_per_second\":%.17g,\"bytes_per_second\":%.17g,\"us_per_lookup\":%.17g}",
		what.c_str(), bytes, device.c_str(), runs, rows, sent, runs ? (double)rows / (double)runs : 0.0, runs ? (double)sent / (double)runs : 0.0,
		secs > 0 && runs > 1 ? (double)rows / secs : 0.0, secs > 0 && runs > 1 ? (double)sent / secs : 0.0, runs ? (double)ns / (double)runs / 1e3 : 0.0);
	return b;
}

/* "248320 x 5120 Float16": a table's dimensions and dtype, for explain() */
static std::string tensor_what(const DLManagedTensorVersioned *t)
{
	std::string w;
	if (!t) return w;
	for (int a = 0; a < t->dl_tensor.ndim; a++) w += (a ? " x " : "") + std::to_string(t->dl_tensor.shape[a]);
	sk_dtype dt;
	sk_dtype_info di{};
	if (sk_dtype_from_dlpack(t->dl_tensor.dtype, &dt) == SK_OK && sk_dtype_describe(dt, &di) == SK_OK && di.name) w += std::string(" ") + di.name;
	return w;
}

const char *const PLACE_KEYS[] = { "devices", "placement", "pins", "profile", "workload", "simulate", "dimensions", "stage_options", "keep_apart", "project_caps", "project_cache" };
/* a project's own cache directory while a placement of it is resolved and planned (step 9): its profile and learned measurements there */
thread_local std::string tl_cache_dir;
struct CacheDirScope { std::string was; CacheDirScope(const std::string &d) : was(tl_cache_dir) { if (!d.empty()) tl_cache_dir = d; } ~CacheDirScope() { tl_cache_dir = was; } };

bool is_place_key(const std::string &k) { for (const char *p : PLACE_KEYS) if (k == p) return true; return false; }

std::string opt_key_of(const std::string &o) { size_t e = o.find('='); return e == std::string::npos ? o : o.substr(0, e); }
std::string opt_val_of(const std::string &o) { size_t e = o.find('='); return e == std::string::npos ? "" : o.substr(e + 1); }

/* (round 99) whether a target is a GPU is what its backend says (sk_backend_device.kind, ABI 8), never its name: a device that is not one
 * (a CPU device, one of unknown kind, the host) plans as a CPU. The name only picks, among GPUs, the defaults of a device without a
 * profile entry (the API it is reached through: CUDA, Vulkan, HIP, Metal; another API: Vulkan's) */
/* (widen round 10, 11) the host memory of a host target: memory.cpp (host_memory_cap(), host_memory_left()). The plan is made against the
 * limit, the same on every run of one program under one cap; what the process still has only refuses a plan whose host stages need more */
static std::atomic<uint64_t> host_checks{0}, host_trims{0};   /* (process-wide, in placement()'s "host_memory": plans checked against what is left, and of these the
                                                             * ones that trimmed the allocator first; a trim per plan made grad_fd.phpt's small plans 5 times slower) */
struct PPlan;
static bool gpu_memory(const PPlan *pl, const DLDevice &d);
uint64_t dl_bytes(const DLManagedTensorVersioned *t);
/* (archs round 8) a target whose memory is this process's host memory: a CPU target here, not another machine's CPU (a skein-node's ggml-cpu, an
 * rpc server's), whose memory the node's budget bounds there */
static bool local_host(const pl_target *t) { return t->kind == PL_CPU && !remote_phys(t->phys); }

int kind_of(const sk_backend_device *d, const std::string &dev, bool host)
{
	if (host || !d || d->kind != SK_DEVICE_KIND_GPU) return PL_CPU;
	if (dev.find("cuda") != std::string::npos) return PL_CUDA;
	if (dev.find("hip") != std::string::npos || dev.find("rocm") != std::string::npos) return PL_HIP;
	if (dev.find("metal") != std::string::npos) return PL_METAL;
	return PL_VULKAN;
}

/* ---- a stage: a program of its own over a part of the full program ---- */

struct SubProg {
	sk_program p{};
	std::vector<sk_step> steps;
	std::vector<std::vector<int32_t>> ops;
	std::vector<std::vector<int64_t>> dims;
	std::vector<int32_t> outputs;
	std::vector<const DLManagedTensorVersioned *> params;
	std::vector<const char *> param_paths;
	std::vector<uint64_t> param_offsets;
	std::vector<int32_t> param_src;            /* per param: the index of the full program's param; -1 - k: own_params[k] (a tensor of a decomposition) */
	std::vector<uint8_t> mapped;               /* (cleanup 6) p.param_mapped: the tables its device reads where they are (mapped_params(), give_mapped()) */
	std::vector<const DLManagedTensorVersioned *> own_params;
	std::vector<int32_t> in_src;               /* per input: the full program's step (an INPUT step, or a value of an earlier stage) */
	std::vector<int32_t> scalar_src;           /* per scalar: the full program's scalar; -1 - k: fixed[k] (a constant of a decomposition) */
	std::vector<sk_scalar> fixed;
	std::vector<int32_t> out_slot;             /* per output: the full program's step */
	std::vector<int32_t> step_src;             /* per step: the full program's step it comes from */
};

/* the program of the op steps `set` of p (in program order); outs: the full program's steps the stage hands on */
void build_sub(const sk_program *p, const std::vector<int32_t> &set, const std::vector<int32_t> &outs, SubProg &s)
{
	std::vector<int32_t> map(p->nsteps, -1);
	std::vector<int32_t> order;
	std::vector<bool> in_set(p->nsteps, false);

	for (int32_t i : set) in_set[i] = true;
	for (uint32_t i = 0; i < p->nsteps; i++) {   /* the results of an external node go with it */
		const sk_step &st = p->steps[i];
		if (st.kind == SK_STEP_OP && st.op == SKOP_RESULT && in_set[st.operands[0]]) in_set[i] = true;
	}
	s.steps.reserve(p->nsteps);
	auto add_leaf = [&](int32_t o) -> int32_t {   /* an operand that is not computed here */
		if (map[o] >= 0) return map[o];
		const sk_step &os = p->steps[o];
		sk_step n = os;
		n.operands = nullptr; n.noperands = 0;
		if (os.kind == SK_STEP_PARAM) {
			n.index = (int32_t)s.param_src.size();
			s.param_src.push_back(os.index);
		} else if (os.kind == SK_STEP_OP && os.op == SKOP_CONSTANT) {
			n.index = (int32_t)s.scalar_src.size();
			s.scalar_src.push_back(os.index);
		} else {   /* an input of the full program, or a value of an earlier stage */
			n.kind = SK_STEP_INPUT;
			n.op = SKOP_INPUT;
			n.op_name = "input";
			n.iv = nullptr; n.niv = 0; n.iv_class = nullptr;
			n.name = nullptr; n.attrs = nullptr; n.nattrs = 0; n.decomposable = false;
			if (os.kind != SK_STEP_INPUT) n.dim_names = nullptr;
			n.index = (int32_t)s.in_src.size();
			s.in_src.push_back(o);
		}
		map[o] = (int32_t)s.steps.size();
		s.steps.push_back(n);
		s.ops.emplace_back();
		s.step_src.push_back(o);
		return map[o];
	};
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (!in_set[i]) continue;
		const sk_step &st = p->steps[i];
		std::vector<int32_t> ops;
		for (uint32_t j = 0; j < st.noperands; j++) {
			int32_t o = st.operands[j];
			ops.push_back(in_set[o] ? map[o] : add_leaf(o));
		}
		map[i] = (int32_t)s.steps.size();
		s.steps.push_back(st);
		s.ops.push_back(ops);
		s.step_src.push_back((int32_t)i);
	}
	for (int32_t o : outs) {
		if (map[o] < 0) continue;
		s.outputs.push_back(map[o]);
		s.out_slot.push_back(o);
	}
	s.dims.resize(s.steps.size());
	for (size_t k = 0; k < s.steps.size(); k++) {
		sk_step &st = s.steps[k];
		st.operands = s.ops[k].empty() ? nullptr : s.ops[k].data();
		st.noperands = (uint32_t)s.ops[k].size();
		if (st.ndim > 0) { s.dims[k].assign(st.dims, st.dims + st.ndim); st.dims = s.dims[k].data(); }
	}
	s.p.nsteps = (uint32_t)s.steps.size();
	s.p.steps = s.steps.data();
	s.p.nparams = (uint32_t)s.param_src.size();
	s.p.ninputs = (uint32_t)s.in_src.size();
	s.p.nscalars = (uint32_t)s.scalar_src.size();
	s.p.noutputs = (uint32_t)s.outputs.size();
	s.p.outputs = s.outputs.data();
	s.p.ndim_ranges = p->ndim_ranges;
	s.p.dim_ranges = p->dim_ranges;
	s.p.ndim_classes = p->ndim_classes;   /* (compiler round 4) a program made for a bound: its steps keep their classes */
	s.p.dim_classes = p->dim_classes;
	s.p.n_lo = p->n_lo; s.p.n_hi = p->n_hi;
}

struct Stage {
	pl_target *t = nullptr;
	BackendRec *be = nullptr;
	SubProg sub;
	struct Alias { int32_t out, kind, src; };
	std::vector<Alias> alias;                  /* (compiler round 20) decompose_stage(): results the stage would hand on that are no computation on its device (out: the
	                                            * program's step; an input of the stage itself, src: the program's step it comes from, or a captured tensor, src: its param) */
	std::unique_ptr<Bound> bound;              /* the stage with the named operations its backend does not claim decomposed (sub.p is its program) */
	std::vector<std::shared_ptr<Prog>> specs;  /* (archs round 10) its decompositions' programs at its inputs' sizes (sub.p points into the last) */
	std::vector<std::string> named;            /* per named operation of the stage: "op: kernel" or "op: decomposed (reason)" */
	std::atomic<uint64_t> ns{0}, runs{0};      /* wall time of its runs after the first (inputs brought over included) */
	void *plan = nullptr;
	void *ref_plan = nullptr;
	double compile_ms = -1;                    /* how long its backend took to compile it (-1: not compiled yet) */
	bool host_take = false;
	/* (compiler round 8, decision 45) a stage is made before it is compiled (prepare_stage(): its program as its backend will be given it, the
	 * decompositions made and the kernels formed), so that the fit check lays out the plan that will run. w_own, w_gone: the weights the
	 * decompositions hold of their own, and the program's they read no more; dry: what the backend's allocator lays that program out in, with its
	 * scratch (0: not asked); as_planned: made at the plan's typical sizes where the program has none (not the program a run compiles) or without
	 * its decompositions (they failed): never compiled */
	uint64_t w_own = 0, w_gone = 0, dry = 0;
	uint64_t dry_w = 0;   /* (of a plan begun: the weights it holds, the ones it made of its own included) */
	bool whole = false;   /* (gate fix) the plan's one stage on a device, prepared as the one-device compile it stands for (decompose_stage()) */
	bool dried = false, as_planned = false, at_typical = false, assumed = false;   /* (assumed: prepared with a cost-model answer nothing measured) */   /* (at_typical: sizes the program does not have were taken from the plan's typical ones) */
	/* a host gather (round 67): per take of the stage (in its order) the table's param, the runs, the rows read and the bytes sent on, measured */
	struct Lk { int32_t param = -1; std::atomic<uint64_t> runs{0}, rows{0}, bytes{0}, ns{0}; std::atomic<int64_t> first{0}, last{0}; };
	std::vector<std::unique_ptr<Lk>> lk;
	/* a GPU stage's inputs that come through host memory and its outputs of known shape that the next stages (or a destination) take: kept in its
	 * device memory from run to run, so that every run has the same addresses (a backend can then replay it, CUDA graphs) and allocates nothing */
	std::vector<DLManagedTensorVersioned *> keep_in, keep_out;
	std::vector<const void *> keep_src;   /* per keep_in: the host memory it was last copied from (residency: a host tensor made resident needs no copy) */
	~Stage()
	{
		for (DLManagedTensorVersioned *t : keep_in) if (t && t->deleter) t->deleter(t);
		for (DLManagedTensorVersioned *t : keep_out) if (t && t->deleter) t->deleter(t);
		if (plan && be) be->b.free_plan(be->b.state, plan);
		if (ref_plan) reference_backend.free_plan(nullptr, ref_plan);
	}
};

/* ---- the plan of a placed program ---- */

/* (residency) the live placed plans: a host tensor made resident drops the stages' copies of it (placement_release_input_copies) */
struct PPlan;
static std::mutex plans_mu;
static std::vector<PPlan *> plans_live;
static void plans_remove(PPlan *p) { std::lock_guard<std::mutex> l(plans_mu); plans_live.erase(std::remove(plans_live.begin(), plans_live.end(), p), plans_live.end()); }
struct PPlan {
	const sk_program *prog = nullptr;
	/* (widen round 10) per step: a result the first run wrote into the memory of one of its inputs (computeInto() with a state as its own
	 * destination); in_place_on: the devices of that memory (device_name_of(): "cpu" for host memory); per target, made by plan_placement() */
	std::unique_ptr<bool[]> in_place, in_place_dev;
	std::set<std::string> in_place_on;
	/* (compiler round 14) per such result (its step): the input (its step) whose memory it is written into, and that memory's device. A stage
	 * that makes the result from that input on that device is compiled knowing it (stage_options(): in_place), so that its plan is laid out
	 * before the first run as the run will bind it */
	std::map<int32_t, std::pair<int32_t, std::string>> in_place_in;
	/* (the run's binding as the last run that found these results as they were: where each input and result is. The same again: the memory the results are written
	 * into is the same, and the work of finding it (a map of the inputs by address, a map of the pairs, 120 us of a Trainer's step) is not done) */
	uint64_t in_place_sig = 0;
	bool in_place_sig_ok = false;
	/* (the program's inputs with a symbolic dimension, found once: observed_extent() looked at every step of the program in every run, some 25 us each of two calls) */
	std::once_flag sym_once;
	std::vector<uint32_t> sym_inputs;
	/* (widen round 10) per step, a result whose destination at the first run was in a GPU's memory; per input and per target, made by plan_placement() */
	std::unique_ptr<bool[]> out_away, input_away, host_dev;
	/* (widen round 11) per program output step: the device of its destination at the first run ("" host memory); per input and per output step:
	 * where that memory is (plc.h's input_home, out_home), made by plan_placement() */
	std::map<int32_t, std::string> out_dev;
	std::unique_ptr<int32_t[]> input_home, out_home;
	std::vector<const DLManagedTensorVersioned *> params;
	std::vector<const char *> param_paths;
	std::vector<uint64_t> param_offsets;
	std::string deflt;                         /* the backend that targets without one belong to */
	std::vector<std::string> rest;             /* the options that are not the placement's: for stages of the default backend */
	std::map<std::string, std::vector<std::string>> stage_opts;   /* stage_options {"<backend>": {key: value}}: options for that backend's stages */
	skj *devices = nullptr, *pins = nullptr, *profile_opt = nullptr, *workload = nullptr, *simulate = nullptr, *dims_doc = nullptr;
	skj *project_caps = nullptr;               /* {"<physical device>": bytes}: a project's budgets (project.cpp), caps of the targets there */
	std::string cache_dir;                     /* a project's own cache directory ("": the context's) */
	skj *profile_doc = nullptr;                /* the profile in use (the option, else the file); owned */
	std::vector<sk_dim_range> dims;
	int mode = PL_PLACE_AUTO;
	std::vector<std::unique_ptr<pl_target>> targets;
	std::vector<uint64_t> caps;
	std::unique_ptr<pl_target> host;
	bool resolved = false;
	std::recursive_mutex mu;
	pl_plan_out out{};
	bool placed = false, warned = false;
	int8_t outs_unique = -1;   /* (compiler 4) whether no step is two of the program's outputs (whole_program_stage(): found once; -1 not yet) */
	uint64_t out_sig = 0; bool out_sig_ok = false;   /* (compiler 4) the last run's destinations (their addresses and devices) */
	std::unordered_set<const void *> out_at;      /* (compiler 4) and their addresses: the inputs at one of them are the binding's in-place part */
	uint64_t planned_extent = 0;
	std::vector<std::unique_ptr<Stage>> stages;
	std::vector<std::vector<std::unique_ptr<Stage>>> retired;   /* stages of earlier placements: a run may still use them */
	std::vector<int32_t> last_use;             /* per step: the last stage that reads it (program outputs: past the end) */
	/* (compiler round 20) steps of no stage: a step that is no computation on the device the plan gave it (a Q8_1 activation's cast pair where the
	 * numerics resolve to exact: its operand itself) is computed again by the stages that read it, on their devices, from its operands (as a Bool
	 * is, recomputed()), and a stage left with nothing to hand on is no stage. out_alias: a result of the program that is such a step: the step it
	 * is (ALIAS_INPUT) or the captured tensor (ALIAS_PARAM) */
	std::set<int32_t> nostage;
	std::map<int32_t, std::pair<int, int32_t>> out_alias;
	std::map<std::pair<BackendRec *, uint32_t>, bool> allow_cache;
	BackendRec *refused_be = nullptr;          /* build_stages(): the backend that refused a stage it was given (supports()), and the stage's steps */
	std::vector<int32_t> refused_steps;
	bool units_asked = false;                  /* a target's backend has units(): its groups decide which gathers of weights run in place (archs round 6) */
	std::vector<int32_t> unit_of;              /* per step: the group it stays with (units of the targets' backends, Q8_1 pairs), -1 none */
	bool require_kernels = false;              /* the decomposition of a named operation is an error */
	std::string replay;                        /* (round 99) a recorded plan's stages (sk_graph_plan_json): the placement must give them again */
	bool replan = false;                       /* (round 99) the policy key replan: a failed target left out (with a warning) even when deterministic */
	bool keep_apart = true;                    /* option keep_apart: weights, tables and state may live on another device than the main work */
	std::vector<uint32_t> dc_ops;              /* the planner's costs of decompositions (decomp_costs) */
	std::vector<uint64_t> dc_bytes, dc_peak, dc_scratch, dc_graph, dc_own;   /* (dc_graph, dc_own: per device, step_workspace()'s graph_bytes and own_bytes) */
	bool dc_unknown = false;                   /* (cleanup 4 fix) an operation whose step_workspace() answer is "not known" on a device that answers */
	std::vector<uint8_t> resident;            /* (archs round 9) targets x params: held on the target for another graph of the project (project_resident()) */
	std::vector<uint8_t> dequant;             /* (archs round 10) targets x params: a block-quantised captured tensor the target holds dequantised (weight_as_is()) */
	std::vector<uint64_t> made_caps;   /* (compiler round 8) the devices' limits the compiled plan (out) was made within */
	const pl_plan_out *fit_out = nullptr;      /* (gate fix) the plan stage_fit() lays out (pl->out is the last one made): its stages, for decompose_stage() */
	std::vector<pl_stage_extra> stage_extra;   /* (widen round 13) plan_placement()'s fit check: blocks the backend lays out in more than the estimate */
	/* (compiler round 8, decision 45) the stages the fit check made (stage_key(): target, steps, what it hands on): build_stages() compiles the ones
	 * the plan kept, so a stage's decompositions and fusion are made once; emptied when the stages are built (and at 32 candidates) */
	std::map<std::string, std::unique_ptr<Stage>> prepared;
	/* (memory round) temporary memory: what a compiled stage needed above what it holds between runs (the backend's own figure), per "<target>|<first step>|<last step>|<size bucket>":
	 * the plan uses it in place of the guess whenever it is made again. relaxed: the guess of temporary memory did not fit, and the plan counts only what stays between
	 * runs (a real shortage is the backend's, and recovered from by planning again with what the device has free) */
	std::map<std::string, uint64_t> measured;
	std::map<std::string, uint64_t> laid;   /* (compiler round 8, decision 45) the same key: the dry run's figure of a stage that was built (the guess its measure is reported beside) */
	bool relaxed = false;
	/* replicas */
	std::vector<std::unique_ptr<PPlan>> reps;
	std::unique_ptr<std::atomic<int>[]> busy;
	std::atomic<uint32_t> rep_next{0};
	/* hand-overs between stages, for the report */
	std::atomic<uint64_t> runs{0}, moves{0}, moved_bytes{0}, move_ns{0}, run_ns{0};
	std::atomic<uint64_t> hd_bytes{0};
	/* the backend's own memory, learned around the first run of a placement */
	int32_t failed_stage = -1;                 /* build_stages(): the stage whose compile failed */
	std::atomic<uint64_t> in_place_searches{0};   /* (compiler 4) runs that searched their binding for results written into inputs' memory (stats: in_place_searches) */
	std::atomic<uint64_t> whole_runs{0};   /* runs taken by the whole-program stage's own run (stats: whole_program_runs) */
	uint64_t async_runs = 0;         /* bytes between host and device memory: hand-overs, host inputs of GPU stages (the backend uploads them), results copied across */

	PPlan();
	~PPlan()
	{
		plans_remove(this);
		pl_place_free(&out);
		skj_free(devices); skj_free(pins); skj_free(profile_opt); skj_free(workload); skj_free(simulate); skj_free(dims_doc); skj_free(profile_doc); skj_free(project_caps);
	}
};

PPlan::PPlan() { std::lock_guard<std::mutex> l(plans_mu); plans_live.push_back(this); }
sk_status pfail(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
sk_status pfail(sk_status st, const char *fmt, ...)
{
	char buf[1500];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	return fail(st, "%s", buf);
}

void phint(int level, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void phint(int level, const char *fmt, ...)
{
	char buf[1500];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	hint(level, buf);
}

/* ---- the profile: the option, else the file (SKEIN_PROFILE; empty or "none": none) ---- */

/* the drivers' identity: the kernel's release (the GPU drivers in the kernel: amdgpu, i915/xe), on macOS the OS build (Metal's driver), and the version of
 * NVIDIA's own kernel module where it is loaded. A driver upgrade changes measured speeds, so it makes a profile stale; nothing that changes
 * from run to run is in it. (Not seen: a userland Vulkan driver's own version, Mesa's.) */
static std::string drivers_identity()
{
	std::string s = "drivers|";
	struct utsname u;
	if (uname(&u) == 0) s += u.release;
#ifdef __APPLE__
	char build[64];
	size_t bl = sizeof build;
	if (sysctlbyname("kern.osversion", build, &bl, nullptr, 0) == 0) s += std::string("|macos-") + build;   /* the OS build: Metal's driver comes with it (a point update keeps the kernel release) */
#endif
	if (FILE *f = fopen("/proc/driver/nvidia/version", "r")) {
		char line[512];
		while (fgets(line, sizeof line, f)) {
			const char *m = strstr(line, "Kernel Module");
			if (!m) continue;
			for (m += 13; *m && !isdigit((unsigned char)*m); m++) {}
			std::string v;
			for (; *m && (isdigit((unsigned char)*m) || *m == '.'); m++) v += *m;
			s += "|nvidia-" + v;
			break;
		}
		fclose(f);
	}
	return s + ";";
}

std::string fingerprint_all()
{
	std::string s = drivers_identity();
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds;
		size_t n = 0;
		if (!r->b.devices || backend_devices(r, &ds, &n) != SK_OK) continue;
		for (size_t k = 0; k < n; k++) s += device_identity(r->name + ":" + ds[k].name, ds[k].physical_id, local_host_device(ds[k]), ds[k].memory_bytes) + ";";
	}
	return s;
}

/* a fingerprint's identities, each with its device ("": the drivers, its first entry). A host device's entry "<device>|host|<MiB>" is two: the device on the host and the
 * host ("host|<MiB>"), which every host device names. So the host is matched once, by any host device of the saved fingerprint: one written before
 * 12-25 has the reference device as "reference:cpu|host|0" (its plugin reported no memory) and the host in ggml-cpu's entry */
static std::vector<std::pair<std::string, std::string>> identities(const std::string &fp)
{
	std::vector<std::pair<std::string, std::string>> v;
	for (size_t a = 0, b; (b = fp.find(';', a)) != std::string::npos; a = b + 1) {
		std::string e = fp.substr(a, b - a);
		size_t h = e.find('|');
		if (a == 0) v.push_back({ "", ";" + e });   /* (the drivers: the first entry only, so that a device's entry equal to it is not taken for it) */
		else if (h != std::string::npos && e.compare(h, 6, "|host|") == 0) { v.push_back({ e.substr(0, h), e.substr(0, h + 5) }); v.push_back({ e.substr(0, h), e.substr(h + 1) }); }
		else v.push_back({ e.substr(0, h), e });
	}
	return v;
}


skj *skj_copy(const skj *v)
{
	skj *c = (skj *)calloc(1, sizeof *c), **tail = &c->child;
	c->kind = v->kind; c->b = v->b; c->num = v->num; c->n = v->n;
	if (v->str) c->str = strdup(v->str);
	if (v->key) c->key = strdup(v->key);
	for (const skj *e = v->child; e; e = e->next) { *tail = skj_copy(e); tail = &(*tail)->next; }
	return c;
}

std::string profile_path()
{
	/* one place (round 54: the old $BUFFERS_PROFILE and ~/.cache/buffers/profile.json of bin/buffers-profile are no longer read): $SKEIN_PROFILE,
	 * else a project's own cache directory's, else the cache directory's (bin/skein-profile writes it) */
	const char *env = getenv("SKEIN_PROFILE");
	if (env) return *env && strcmp(env, "none") ? env : "";
	if (!tl_cache_dir.empty() && access((tl_cache_dir + "/profile.json").c_str(), R_OK) == 0) return tl_cache_dir + "/profile.json";   /* (a project's own) */
	return std::string(host_api.cache_dir()) + "/profile.json";
}

skj *load_profile(const skj *given)
{
	static bool stale_said;
	if (given) return skj_copy(given);
	std::string path = profile_path();
	if (path.empty()) return nullptr;
	FILE *f = fopen(path.c_str(), "rb");
	if (!f) return nullptr;
	std::string buf;
	char chunk[65536];
	size_t n;
	while ((n = fread(chunk, 1, sizeof chunk, f)) > 0 && buf.size() < (8u << 20)) buf.append(chunk, n);
	fclose(f);
	skj *doc = skj_parse(buf.c_str());
	if (!doc || doc->kind != SKJ_OBJ) { skj_free(doc); return nullptr; }
	const skj *fp = skj_get(doc, "fingerprint");
	/* the first identity of this machine's fingerprint the profile lacks: other drivers, or a loaded device it was not measured with (other plugins may be loaded or not) */
	std::string missing = fp && fp->kind == SKJ_STR ? fingerprint_lacks(fp->str, fingerprint_all(), nullptr) : "";
	if (!stale_said && !missing.empty()) {
		stale_said = true;
		phint(SK_HINT_INFO, "The device profile %s was measured on other hardware or drivers (it has no '%s'); run bin/skein-profile to refresh it (it is used as it is)", path.c_str(), missing.c_str());
	}
	return doc;
}

/* the link of a GPU target: copies of 32 MB and of 160 MB each way and the latency of a small one (once, when the profile has no entry
 * for it). Float32: a backend may hold other dtypes converted (ggml holds UInt8 as Float32), and that conversion measured the link 100
 * times too slow.
 * (compiler round 13) The rate of a direction is the MARGINAL one between the two sizes, the least time of two copies each: the
 * planner's hand-over is its latency + bytes / rate, and what a rate must get right is the large ones. Before, it was the mean of
 * three 32 MB copies: ggml reads a tensor of under 64 MiB from the card as one piece (nothing overlaps) at 3.9-5 GB/s where 256 MB
 * and more run 6.3-6.4, so a hand-over of 512 MB was planned 29 ms slow of its 78, and more with size. Measured on an RTX 3090:
 * card -> host is 1.5 ms + bytes / 6.67 GB/s from 32 MB up. A card with less than 2 GB, or times that give no sane marginal rate:
 * the rate of the larger copy that was timed */
#define SK_LINK_PROBE 2   /* (the probe's own revision: a remembered rate of another one is measured again) */
void probe_link(void *, pl_target *t)
{
	const size_t nb = (size_t)32 << 20, nbig = t->mem_total >= ((uint64_t)2 << 30) ? (size_t)160 << 20 : 0;
	std::vector<float> host(std::max(nb, nbig) / 4, 1.0f), small(4, 1.0f);
	int64_t shape[1] = { (int64_t)(nb / 4) }, sshape[1] = { 4 };
	DLManagedTensorVersioned h{}, s{};
	auto mk = [](DLManagedTensorVersioned &m, void *data, int64_t *shape) {
		m.dl_tensor.data = data; m.dl_tensor.device = { kDLCPU, 0 }; m.dl_tensor.ndim = 1;
		m.dl_tensor.dtype = { kDLFloat, 32, 1 }; m.dl_tensor.shape = shape;
	};
	mk(h, host.data(), shape);
	mk(s, small.data(), sshape);
	auto now = [] { return std::chrono::steady_clock::now(); };
	auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
	/* the least time of copies of `bytes` each way, after one of each untimed; false: a copy failed. (compiler round 15) As many copies as
	 * it takes for the two least times of each direction to agree within 5%, at most eight; on a quiet host that is two, as before. It
	 * was the least of two whatever they were, and the rate is remembered: probed beside a process that used the host's memory, 9 of 20
	 * probes came out 0.4 to 1.4 times what 256 MB then ran at (3.4 GB/s to a card that takes 7.1) */
	auto timed = [&](size_t bytes, double &up_s, double &down_s) {
		shape[0] = (int64_t)(bytes / 4);
		up_s = down_s = 0;
		double up2 = 0, down2 = 0;   /* (the second least) */
		auto take = [](double v, double &least, double &second) {
			if (least <= 0 || v < least) { second = least; least = v; }
			else if (second <= 0 || v < second) second = v;
		};
		for (int i = 0; i < 9; i++) {
			DLManagedTensorVersioned *d = nullptr, *back = nullptr;
			auto a = now();
			if (sk_transfer(nullptr, &h, t->device, &d) != SK_OK) { clear_error(); return false; }
			const double u = secs(a, now());
			a = now();
			if (sk_transfer(nullptr, d, "cpu", &back) != SK_OK) { clear_error(); d->deleter(d); return false; }
			const double dn = secs(a, now());
			back->deleter(back);
			d->deleter(d);
			if (!i) continue;
			take(u, up_s, up2);
			take(dn, down_s, down2);
			if (i >= 2 && up2 <= 1.05 * up_s && down2 <= 1.05 * down_s) break;
		}
		return up_s > 0 && down_s > 0;
	};
	double u1, d1, u2 = 0, d2 = 0;
	if (!timed(nb, u1, d1)) return;
	const bool big = nbig && timed(nbig, u2, d2);
	/* the marginal rate, where it lies between the smaller copy's rate and four times it; else the larger copy's own */
	auto rate = [&](double t1, double t2) {
		if (!big) return (double)nb / t1 / 1e9;
		const double r1 = (double)nb / t1 / 1e9, r2 = (double)nbig / t2 / 1e9, m = t2 > t1 ? (double)(nbig - nb) / (t2 - t1) / 1e9 : 0;
		return m >= std::min(r1, r2) && m <= 4 * std::max(r1, r2) ? m : r2;
	};
	const double up = rate(u1, u2), down = rate(d1, d2);
	/* (the latency of a hand-over: the least of 20 small round trips, halved. It was their mean: measured while other processes used
	 * the card it came out 232 us for ggml-vulkan:0 where a quiet probe gives 50, and a remembered 232 us turns a plan of two GPUs
	 * into one stage on the slower one) */
	double hop = 0;
	for (int i = 0; i < 20; i++) {
		DLManagedTensorVersioned *x = nullptr, *y = nullptr;
		auto a = now();
		if (sk_transfer(nullptr, &s, t->device, &x) != SK_OK) { clear_error(); return; }
		if (sk_transfer(nullptr, x, "cpu", &y) == SK_OK) y->deleter(y); else clear_error();
		const double rt = secs(a, now());
		x->deleter(x);
		if (hop <= 0 || rt < hop) hop = rt;
	}
	if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: link of %s: up %.2f GB/s, down %.2f GB/s (32 MB in %.2f / %.2f ms, %zu MB in %.2f / %.2f ms)\n", t->name, up, down, u1 * 1e3, d1 * 1e3, nbig >> 20, u2 * 1e3, d2 * 1e3);
	if (up > 0 && down > 0) { t->link_up_gbps = up; t->link_down_gbps = down; t->link_gbps = 2.0 / (1.0 / up + 1.0 / down); t->probe_hop_s = hop / 2.0; }
}

void probe_target(void *, pl_target *t);

/* ---- targets ---- */

/* a target by name: "backend:device", or a device of the default backend ("cuda:0" may name "ggml-cuda:0") */
sk_status make_target(PPlan *pl, const std::string &spec, std::unique_ptr<pl_target> &out)
{
	std::string name = spec, bname = pl->deflt;
	size_t colon = spec.find(':');
	if (colon != std::string::npos && backend_find(spec.substr(0, colon).c_str())) { bname = spec.substr(0, colon); name = spec.substr(colon + 1); }
	BackendRec *be = bname.empty() ? nullptr : backend_find(bname.c_str());
	if (!be) {
		if (bname.empty()) return pfail(SK_E_VALUE, "The placement target '%s' names no backend: write it as '<backend>:<device>' (e.g. 'ggml:ggml-cuda:0', 'ggml:ggml-vulkan:0', 'reference:cpu') or give the project a backend (new Project(backend: ...))", spec.c_str());
		return pfail(SK_E_VALUE, "Unknown backend '%s' in the placement target '%s'", bname.c_str(), spec.c_str());
	}
	std::unique_ptr<pl_target> t(new pl_target());
	memset(t.get(), 0, sizeof *t);
	snprintf(t->backend, sizeof t->backend, "%s", be->name.c_str());
	t->user = be;
	std::string dev;
	const sk_backend_device *ds = nullptr;
	size_t n = 0;
	if (be->b.devices) backend_devices(be, &ds, &n);
	const sk_backend_device *found = nullptr;
	if (name == "cpu" || name == "host") dev = "cpu";
	else {
		for (size_t k = 0; k < n && !found; k++) if (name == ds[k].name) found = &ds[k];
		for (size_t k = 0; k < n && !found; k++) {   /* "cuda:0" for "ggml-cuda:0" */
			std::string dn = ds[k].name;
			if (dn.size() > name.size() && dn.compare(dn.size() - name.size(), name.size(), name) == 0 && dn[dn.size() - name.size() - 1] == '-') found = &ds[k];
		}
		if (!found) return pfail(SK_E_VALUE, "The backend '%s' has no device '%s' (Skein\\devices() lists them)", be->name.c_str(), name.c_str());
		dev = found->name;
	}
	snprintf(t->device, sizeof t->device, "%s", dev.c_str());
	snprintf(t->name, sizeof t->name, "%s:%s", be->name.c_str(), dev.c_str());
	t->host = dev == "cpu";
	t->unified = t->host || (found && found->host_accessible);
	t->kind = kind_of(found, dev, t->host);
	if (pl->stage_opts.count(be->name))
		for (const std::string &o : pl->stage_opts[be->name]) if (o == "cuda_graph=true") t->graphs = true;
	if (found) {
		t->mem_total = found->memory_bytes;
		t->emulated_f32 = (found->flags & SK_DEVICE_EMULATED_F32_PRODUCTS) != 0;
		t->answers = be->b.struct_size >= offsetof(sk_backend, step_workspace) + sizeof be->b.step_workspace && be->b.step_workspace;   /* (cleanup 4) */
		t->shares = be->b.struct_size >= offsetof(sk_backend, plan_memory_shared) + sizeof be->b.plan_memory_shared && be->b.plan_memory_shared;   /* (cleanup 7) */
		t->value_alignment = found->value_alignment;
		t->max_value_elements = found->max_value_elements;
		snprintf(t->phys, sizeof t->phys, "%s", found->physical_id && *found->physical_id ? found->physical_id : found->name);
	} else {
		t->mem_total = host_memory_total();
		snprintf(t->phys, sizeof t->phys, "host");
	}
	snprintf(t->label, sizeof t->label, "%s", t->name);
	/* the keys of profiles of earlier versions */
	if (be->name == "reference") snprintf(t->legacy[0], sizeof t->legacy[0], "reference");
	out = std::move(t);
	return SK_OK;
}

/* a simulated target (planning only): name => {"kind", "memory", "phys", "unified", "backend", + profile keys} */
sk_status sim_target(PPlan *pl, const std::string &name, const skj *d, std::unique_ptr<pl_target> &out)
{
	static const struct { const char *n; int kind; } kinds[] = { { "cpu", PL_CPU }, { "cuda", PL_CUDA }, { "vulkan", PL_VULKAN }, { "hip", PL_HIP }, { "metal", PL_METAL } };
	std::unique_ptr<pl_target> t(new pl_target());
	const skj *f;

	memset(t.get(), 0, sizeof *t);
	snprintf(t->name, sizeof t->name, "%s", name.c_str());
	snprintf(t->device, sizeof t->device, "%s", name.c_str());
	snprintf(t->label, sizeof t->label, "%s (simulated)", name.c_str());
	snprintf(t->phys, sizeof t->phys, "sim:%s", name.c_str());
	snprintf(t->backend, sizeof t->backend, "%s", (f = skj_get(d, "backend")) && f->kind == SKJ_STR ? f->str : pl->deflt.c_str());
	t->simulated = true;
	t->kind = PL_CPU;
	if ((f = skj_get(d, "kind")) && f->kind == SKJ_STR) {
		bool ok = false;
		for (auto &k : kinds) if (!strcmp(k.n, f->str)) { t->kind = k.kind; ok = true; }
		if (!ok) return pfail(SK_E_VALUE, "Simulated device '%s': unknown kind '%s'", name.c_str(), f->str);
	}
	t->host = t->kind == PL_CPU;
	if ((f = skj_get(d, "phys")) && f->kind == SKJ_STR) snprintf(t->phys, sizeof t->phys, "%s", f->str);
	if ((f = skj_get(d, "memory")) && !(t->mem_total = pl_parse_cap(f))) return pfail(SK_E_VALUE, "The memory of the simulated device '%s' must be a number of bytes or a string like '20G'", name.c_str());
	if ((f = skj_get(d, "unified"))) t->unified = skj_true(f);
	{   /* (cleanup 7) as its backend's plans would: one buffer for the values of a device's stages */
		const BackendRec *be = backend_find(t->backend);
		t->shares = be && be->b.struct_size >= offsetof(sk_backend, plan_memory_shared) + sizeof be->b.plan_memory_shared && be->b.plan_memory_shared;
	}
	out = std::move(t);
	return SK_OK;
}

sk_status resolve(PPlan *pl)
{
	CacheDirScope cds(pl->cache_dir);
	if (pl->resolved) return SK_OK;
	const skj *devs = pl->devices;
	if (!devs || (devs->kind != SKJ_ARR && devs->kind != SKJ_OBJ) || !devs->n) return pfail(SK_E_VALUE, "The option 'devices' is a list of targets, or a map of targets to memory caps");
	for (const skj *z = devs->child; z; z = z->next) {
		std::string name;
		uint64_t cap = 0;
		bool listed = devs->kind == SKJ_ARR || (z->key && *z->key && strspn(z->key, "0123456789") == strlen(z->key));   /* PHP: a list entry of a mixed array */
		if (!listed) {
			name = z->key;
			if (!(cap = pl_parse_cap(z))) return pfail(SK_E_VALUE, "The memory cap of the device '%s' must be a number of bytes or a string like '20G' or '512M'", name.c_str());
		} else if (z->kind == SKJ_STR) name = z->str;
		else return pfail(SK_E_VALUE, "The option 'devices' is a list of targets, or a map of targets to memory caps");
		std::unique_ptr<pl_target> t;
		const skj *sd = pl->simulate ? skj_get(pl->simulate, name.c_str()) : nullptr;
		sk_status st = pl->simulate ? (sd && sd->kind == SKJ_OBJ ? sim_target(pl, name, sd, t) : pfail(SK_E_VALUE, "The option 'simulate' does not describe the device '%s'", name.c_str())) : make_target(pl, name, t);
		if (st != SK_OK) return st;
		for (auto &o : pl->targets) if (!strcmp(o->name, t->name)) return pfail(SK_E_VALUE, "The device '%s' is listed twice", name.c_str());
		if (pl->targets.size() >= 31) return pfail(SK_E_VALUE, "At most 31 targets");
		if (const skj *pc = pl->project_caps ? skj_get(pl->project_caps, t->phys) : nullptr)   /* a project's budget on its physical device */
			if (pc->kind == SKJ_NUM && pc->num > 0 && (!cap || (uint64_t)pc->num < cap)) cap = (uint64_t)pc->num;
		pl->targets.push_back(std::move(t));
		pl->caps.push_back(cap);
	}
	/* the host: gathers in place on mapped tables run there, on the reference backend */
	pl->host.reset(new pl_target());
	memset(pl->host.get(), 0, sizeof(pl_target));
	snprintf(pl->host->name, sizeof pl->host->name, "reference:cpu");
	snprintf(pl->host->backend, sizeof pl->host->backend, "reference");
	snprintf(pl->host->device, sizeof pl->host->device, "cpu");
	snprintf(pl->host->legacy[0], sizeof pl->host->legacy[0], "reference");
	snprintf(pl->host->phys, sizeof pl->host->phys, "host");
	pl->host->host = pl->host->unified = true;
	pl->host->user = backend_find("reference");
	pl->profile_doc = load_profile(pl->profile_opt ? pl->profile_opt : (pl->simulate ? pl->simulate : nullptr));
	pl->resolved = true;
	return SK_OK;
}

/* ---- planning ---- */

/* a value no stage hands over to another: a Bool (ggml has no Bool tensors to hand over: its comparisons are Float32 inside a plan) or a Q8_1
 * activation (ggml holds it as Q8_0 and cannot copy it out: "does not run CPY"). A stage that reads one of an earlier stage computes it again
 * from its operands (build_stages, pipeline_split), which are handed over instead (or computed again in turn, when they are such values too). */
bool recomputed(const sk_program *p, uint32_t i)
{
	const sk_step &s = p->steps[i];
	if (s.kind == SK_STEP_OP && s.op != SKOP_RESULT && (s.dtype == SK_BOOL || s.dtype == SK_Q8_1)) return true;
	/* (archs round 10) a converted captured tensor (casts, reshapes and permutes of a param): the planner counts it in the stage that reads it,
	 * converted when that stage is made, and never as a value handed over. Handed over, gpt-oss-20b's decode step converted its token table (Q8_0,
	 * held on ggml-cuda for the prefill) to Float32 in a stage of its own on the GPU (2.93 GB, estimated 0) and sent the 2.32 GB to the CPU stage
	 * that takes one row of it, every token */
	uint32_t k = i;
	for (int depth = 0; depth < 16; depth++) {
		const sk_step &x = p->steps[k];
		if (x.kind == SK_STEP_PARAM) return k != i;
		if (x.kind != SK_STEP_OP || x.noperands != 1 || (x.op != SKOP_CAST && x.op != SKOP_RESHAPE && x.op != SKOP_PERMUTE_DIMS) || x.dtype == SK_Q8_1) return false;
		k = (uint32_t)x.operands[0];
	}
	return false;
}

struct AllowCtx {
	PPlan *pl; std::vector<pl_target *> devs;
	/* the typical sizes of every step and its shape values (what a backend that compiles per shape is asked about: it cannot say whether it runs an
	 * operation of unknown sizes) */
	std::vector<int64_t> typ;
	std::vector<std::vector<int64_t>> typ_iv;
};

bool allow_step(void *ctx, uint32_t step, uint32_t d)
{
	AllowCtx *a = (AllowCtx *)ctx;
	pl_target *t = a->devs[d];
	BackendRec *be = (BackendRec *)t->user;
	if (!be) return true;   /* simulated */
	auto key = std::make_pair(be, step);
	auto it = a->pl->allow_cache.find(key);
	if (it != a->pl->allow_cache.end()) return it->second;
	const sk_step &s = a->pl->prog->steps[step];
	bool ok;
	if (s.kind == SK_STEP_OP && s.decomposable) ok = true;   /* a named operation (or an ONNX node): claimed, or decomposed for the stage (a stage whose
	                                                         * decomposition its backend refuses: placed again without it there, make_placement()) */
	else if (s.kind == SK_STEP_OP && s.op == SKOP_EXTERNAL) ok = backend_claims(be, a->pl->prog, step, nullptr, 0);   /* an opaque external node: only where it is claimed */
	else if (!be->b.supports) ok = true;
	else {
		SubProg sp;
		std::vector<int32_t> steps{ (int32_t)step }, outs{ (int32_t)step };
		const std::vector<int32_t> &u = a->pl->unit_of;
		const sk_program *pp = a->pl->prog;
		if (recomputed(pp, step) && !(step < u.size() && u[step] >= 0)) {   /* a Bool value is never handed over (the stages that read it compute it again): asked with its readers */
			outs.clear();
			std::vector<bool> in(pp->nsteps, false);
			in[step] = true;
			bool decomposed = false;   /* (read by a named operation: claimed, or decomposed for the stage, which computes the value with it) */
			for (uint32_t j = step + 1; j < pp->nsteps; j++) {   /* its readers, and theirs where those are such values too */
				const sk_step &r = pp->steps[j];
				bool reads = false;
				for (uint32_t o = 0; o < r.noperands && !reads; o++) reads = in[r.operands[o]] && recomputed(pp, (uint32_t)r.operands[o]);
				if (!reads || r.kind != SK_STEP_OP) continue;
				if (r.decomposable) { decomposed = true; continue; }
				in[j] = true;
				steps.push_back((int32_t)j);
				if (!recomputed(pp, j)) outs.push_back((int32_t)j);
			}
			if (outs.empty() && decomposed && steps.size() == 1) { a->pl->allow_cache[key] = true; return true; }   /* (only named operations read it) */
			if (outs.empty()) outs.push_back((int32_t)step);
		}
		if (step < u.size() && u[step] >= 0) {   /* a group that stays together: the whole of it, its results those read outside it */
			const sk_program *p = a->pl->prog;
			steps.clear(); outs.clear();
			for (uint32_t i = 0; i < p->nsteps; i++) if (u[i] == u[step]) steps.push_back((int32_t)i);
			for (int32_t i : steps) {
				bool out = false;
				for (uint32_t k = 0; k < p->noutputs && !out; k++) out = p->outputs[k] == i;
				for (uint32_t j = 0; j < p->nsteps && !out; j++) if (u[j] != u[step]) for (uint32_t o = 0; o < p->steps[j].noperands; o++) if (p->steps[j].operands[o] == i) out = true;
				if (out) outs.push_back(i);
			}
		}
		const std::vector<int32_t> members = steps;
		{   /* the Bool values (and Q8_1 activations) the steps read: computed with them, as a stage computes them again */
			std::vector<bool> in(pp->nsteps, false);
			for (int32_t i : steps) in[i] = true;
			uint32_t hi = 0;
			for (int32_t i : steps) hi = std::max(hi, (uint32_t)i);
			for (uint32_t j = hi + 1; j-- > 0;) {
				if (!in[j]) continue;
				for (uint32_t o = 0; o < pp->steps[j].noperands; o++) { int32_t q = pp->steps[j].operands[o]; if (!in[q] && recomputed(pp, (uint32_t)q)) { in[q] = true; steps.push_back(q); } }
			}
			std::sort(steps.begin(), steps.end());
		}
		build_sub(a->pl->prog, steps, outs, sp);
		if ((be->b.flags & SK_BACKEND_CONST_PARAMS) && !a->pl->params.empty()) {   /* (the captured tensors, as the stage's compile() gets them: their values may decide) */
			for (int32_t ps_i : sp.param_src) sp.params.push_back(a->pl->params[ps_i]);
			sp.p.params = sp.params.data();
		}
		if ((be->b.flags & SK_BACKEND_STATIC_SHAPES) && !a->typ.empty())   /* (the sizes the plan assumes) */
			for (size_t k = 0; k < sp.steps.size(); k++) {
				sk_step &x = sp.steps[k];
				size_t src = (size_t)sp.step_src[k];
				for (int d = 0; d < x.ndim && d < SK_MAX_NDIM; d++) if (sp.dims[k][d] < 0 && a->typ[src * SK_MAX_NDIM + d] >= 0) sp.dims[k][d] = a->typ[src * SK_MAX_NDIM + d];
				if (src < a->typ_iv.size() && !a->typ_iv[src].empty()) { x.iv = a->typ_iv[src].data(); x.niv = (uint32_t)a->typ_iv[src].size(); }
			}
		char why[200] = "";
		ok = be->b.supports(be->b.state, &sp.p, why, sizeof why);
		if (!ok && getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s does not run step %u (%s): %s\n", t->name, step, s.op_name, why);
		if (step < u.size() && u[step] >= 0) { for (int32_t i : members) a->pl->allow_cache[std::make_pair(be, (uint32_t)i)] = ok; return ok; }
	}
	a->pl->allow_cache[key] = ok;
	return ok;
}

pl_target *find_target(void *ctx, const char *name)
{
	AllowCtx *a = (AllowCtx *)ctx;
	for (pl_target *t : a->devs) if (!strcmp(t->name, name) || !strcmp(t->device, name)) return t;
	if (!strcmp(name, "cpu") || !strcmp(name, "reference:cpu") || !strcmp(name, "host")) return a->pl->host.get();
	return nullptr;
}

uint64_t observed_extent(PPlan *pl, const DLManagedTensorVersioned *const *inputs)
{
	const sk_program *p = pl->prog;
	std::call_once(pl->sym_once, [&] { for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_INPUT) for (int a = 0; a < p->steps[i].ndim; a++) if (p->steps[i].dims[a] < 0) { pl->sym_inputs.push_back(i); break; } });
	uint64_t m = 1;
	for (uint32_t i : pl->sym_inputs) {
		const sk_step &s = p->steps[i];
		if (!inputs || !inputs[s.index]) continue;
		for (int a = 0; a < s.ndim && a < inputs[s.index]->dl_tensor.ndim; a++) if (s.dims[a] < 0 && (uint64_t)inputs[s.index]->dl_tensor.shape[a] > m) m = (uint64_t)inputs[s.index]->dl_tensor.shape[a];
	}
	return m;
}

/* (archs round 10) the plan being placed on this thread (same_placement()) */
static thread_local const PPlan *tl_placing = nullptr;
struct PlacingNow { const PPlan *was; explicit PlacingNow(const PPlan *pl) : was(tl_placing) { tl_placing = pl; } ~PlacingNow() { tl_placing = was; } };


/* the placement into out (targets that failed left out); report: the input of the planner for pl_place_report */
/* the Prog of a program libskein built (the placer is compiled with one), or NULL */
static const Prog *prog_of(const sk_program *p)
{
	const Prog *g = reinterpret_cast<const Prog *>(p);
	return g->magic == 0x50524f47 && g->step_expr.size() == p->nsteps ? g : nullptr;
}

/* per step and target: what running the decomposition of a named operation there costs (the planner's time and memory) */
static void decomp_costs(PPlan *pl, AllowCtx &ac, const std::vector<int64_t> &dmax, const std::vector<int64_t> &dtyp, std::vector<uint32_t> &ops, std::vector<uint64_t> &bytes, std::vector<uint64_t> &peak,
	std::vector<uint64_t> &scratch, std::vector<uint64_t> &graph, std::vector<uint64_t> &own)
{
	const sk_program *p = pl->prog;
	const Prog *g = prog_of(p);
	size_t nd = ac.devs.size();

	ops.assign((size_t)p->nsteps * nd, 0); bytes.assign((size_t)p->nsteps * nd, 0); peak.assign((size_t)p->nsteps * nd, 0); scratch.assign((size_t)p->nsteps * nd, 0);
	if (!g) return;
	/* (round 103) a backend of static shapes is asked whether it claims a step at the typical sizes, as the program it compiles will have
	 * them: asked with the symbolic dimensions unknown, ggml claimed no gated_delta_rule, causal_conv1d, rope or set_rows of a Generator's
	 * step, and their decompositions at the maximum sizes made a one-token decode step of Qwen3.8-27B 3.2 GB of activations and 1 s */
	std::vector<sk_step> sized(p->steps, p->steps + p->nsteps);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		bool known = sized[i].ndim >= 0 && sized[i].ndim <= SK_MAX_NDIM;
		for (int a = 0; known && a < sized[i].ndim; a++) known = dtyp[(size_t)i * SK_MAX_NDIM + a] >= 0;
		if (known) sized[i].dims = &dtyp[(size_t)i * SK_MAX_NDIM];
	}
	sk_program sp = *p;
	sp.steps = sized.data();
	/* (widen round 12) per device, what its backend's lowering of each step makes beyond the program's values (sk_backend.step_workspace: the ggml
	 * plugin's check translation of the program, each value as its allocator lays it out, and its own kernels' scratch). Round 11 counted nothing
	 * for the plugin's own Float32 convolution's staged columns (up to 128 MB) and no copy of a lowering: the memory gate's CNN held 1.47 times its
	 * estimate on the card (a take()'s operand copied twice with its axis moved, a select() as a concatenation of both operands) */
	std::vector<uint64_t> stepws((size_t)p->nsteps * nd, UINT64_MAX), one(p->nsteps), sc(p->nsteps);
	scratch.assign((size_t)p->nsteps * nd, 0);
	graph.assign(nd, 0);
	own.assign(nd, 0);
	std::vector<char> have_ws(nd, 0);
		for (size_t d = 0; d < nd; d++) {
			BackendRec *be = (BackendRec *)ac.devs[d]->user;
			if (!be || be->b.struct_size < offsetof(sk_backend, step_workspace) + sizeof be->b.step_workspace || !be->b.step_workspace) continue;
			std::fill(sc.begin(), sc.end(), 0);
			uint64_t gb = 0, ob = 0;
			if (be->b.step_workspace(be->b.state, be->b.flags & SK_BACKEND_STATIC_SHAPES ? &sp : p, ac.devs[d]->device, one.data(), sc.data(), &gb, &ob) != SK_OK) continue;
			have_ws[d] = 1;
			graph[d] = gb;
			own[d] = ob;
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s: the whole program's values laid out in %" PRIu64 " bytes\n", ac.devs[d]->name, gb);
			for (uint32_t i = 0; i < p->nsteps; i++) { stepws[(size_t)i * nd + d] = one[i]; scratch[(size_t)i * nd + d] = sc[i]; pl->dc_unknown |= one[i] == UINT64_MAX && p->steps[i].kind == SK_STEP_OP; }
			if (getenv("SKEIN_PLACE_DEBUG"))
				for (uint32_t i = 0; i < p->nsteps; i++) if (one[i] || sc[i]) fprintf(stderr, "placement: %s step %u (%s): workspace %s, scratch %" PRIu64 "\n", ac.devs[d]->name, i, p->steps[i].op_name ? p->steps[i].op_name : "?", one[i] == UINT64_MAX ? "not known" : std::to_string(one[i]).c_str(), sc[i]);
		}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &s = p->steps[i];
		/* (widen round 12) what a backend says a step uses beyond the program's values on a device while it runs (its step_workspace(), above),
		 * for an operation it claims or a primitive */
		auto workspace = [&](size_t d, uint64_t *ws) {
			if (!have_ws[d] || stepws[(size_t)i * nd + d] == UINT64_MAX) return false;
			BackendRec *be = (BackendRec *)ac.devs[d]->user;
			const sk_program *ask = be->b.flags & SK_BACKEND_STATIC_SHAPES ? &sp : p;
			*ws = stepws[(size_t)i * nd + d];
			return !s.decomposable || backend_claims(be, ask, i, nullptr, 0);
		};
		bool have = false;
		uint32_t o = 0, o2;
		uint64_t b = 0, pk = 0, b2, pk2, pke = 0;
		if (s.kind == SK_STEP_OP && s.op == SKOP_MATMUL && s.noperands == 2 && p->steps[s.operands[0]].dtype == SK_FLOAT32 && p->steps[s.operands[1]].dtype == SK_FLOAT32
			&& sk_step_precision(p, &s) > SK_PRECISION_MEDIUM) {
			/* a Float32 product above 'medium' on a device that emulates it (ggml's GPUs: each operand split in a high and a low part, three products,
			 * their sum, the finite check and the plain product it falls back to; or products in parts of a few rows): while it runs, about three
			 * times each operand and five times the result, beyond the program's values. Round 59: ggml-cuda's products at 'highest' became
			 * emulated (they had been TF32) and the memory gate's CUDA rows at the prefer 'accuracy' held up to 1.44 times the estimate */
			auto sz = [&](int32_t k) { const sk_step &x = p->steps[k]; uint64_t n = 4; for (int a = 0; a < x.ndim && a < SK_MAX_NDIM; a++) n *= (uint64_t)(dmax[(size_t)k * SK_MAX_NDIM + a] > 0 ? dmax[(size_t)k * SK_MAX_NDIM + a] : 1); return n; };
			/* (archs round 6) an operand that is a gather of weights (a take from a weight, cast, reshaped and permuted: ggml's mul_mat_id) is never made, the product
			 * reads the selected rows where they are (the stage's own estimate leaves it out, round 103); counted here, a 128-expert MoE's 512-token chunk came to
			 * 21.5 GB of activations on a Float32 'highest' project on a card whose Float32 products are emulated, and Nemotron-H 30B "did not fit" 40 GB */
			auto gathered = [&](int32_t k) {
				for (int g = 0; g < 8; g++) {
					const sk_step &x = p->steps[k];
					if (x.kind != SK_STEP_OP) return false;
					if (x.op == SKOP_TAKE) return x.noperands >= 2 && p->steps[x.operands[0]].kind == SK_STEP_PARAM && (!pl->units_asked || pl->unit_of[k] >= 0);   /* (with a plugin's units(): only a group it runs as an indexed product) */
					if (x.op != SKOP_CAST && x.op != SKOP_RESHAPE && x.op != SKOP_PERMUTE_DIMS) return false;
					k = x.operands[0];
				}
				return false;
			};
			/* and an indexed product (an operand that is such a gather) is one kernel of ggml's, mul_mat_id, over the weights as they are: no emulation, nothing beyond its values
			 * (measured, a mixture of 64 experts: about 0.3 of the estimate at 512 tokens with the emulated extra) */
			uint64_t extra = gathered(s.operands[0]) || gathered(s.operands[1]) ? 0 : 3 * (sz(s.operands[0]) + sz(s.operands[1])) + 5 * sz((int32_t)i);
			for (size_t d = 0; d < nd; d++) {
				uint64_t ws = 0;
				if (workspace(d, &ws)) peak[(size_t)i * nd + d] = ws;   /* (cleanup 4: what the backend's lowering measures, in place of the rule) */
				else if (ac.devs[d]->emulated_f32) peak[(size_t)i * nd + d] = extra;
			}
			continue;
		}
		if (s.kind == SK_STEP_OP && !s.decomposable) {
			for (size_t d = 0; d < nd; d++) { uint64_t ws = 0; if (workspace(d, &ws)) peak[(size_t)i * nd + d] = ws; }
			continue;
		}
		if (s.kind != SK_STEP_OP) continue;
		/* a Float32 conv2d above 'medium' on a backend that claims it: no kernel multiplies it in 16 bits there, so the backend computes it as its
		 * columns (results x C / groups x KH x KW values, Float32) times the weight, a Float32 product as matmul's above (emulated: three times
		 * the columns and the weight and five times the result more). A project at the prefer 'accuracy' held 292 MB more than the estimate for a
		 * small UNet (the compiled stage's need was learned as the device's workspace, 907 MB against 615) */
		/* (0.1.0-beta2) and at every precision, on every device that claims it but the reference backend's (it computes the sums as they are):
		 * a backend stages a convolution's columns (im2col; the memory gate's UNet on ggml-cpu held 3.4 times the estimate once conv2d was a named
		 * operation). (cleanup 4) Only for a backend that does not say what its lowering makes (pl_target.answers): ggml's step_workspace() says
		 * it, and the rule's exception for ggml-cuda's implicit kernel (a plugin's rule repeated here) is gone with it */
		uint64_t conv_extra = 0, conv_emul = 0;
		bool conv_high = false;
		if (s.op == SKOP_CONV2D && s.noperands >= 2 && s.ndim == 4 && p->steps[s.operands[1]].ndim == 4) {
			auto dm = [&](int32_t k, int a) { int64_t v = dmax[(size_t)k * SK_MAX_NDIM + a]; return (uint64_t)(v > 0 ? v : 1); };
			const int32_t w = s.operands[1];
			const uint64_t es = std::max<uint64_t>(1, sk_dtype_bytes((sk_dtype)p->steps[s.operands[0]].dtype, 1));
			conv_extra = es * dm((int32_t)i, 0) * dm((int32_t)i, 2) * dm((int32_t)i, 3) * dm(w, 1) * dm(w, 2) * dm(w, 3);
			conv_high = p->steps[s.operands[0]].dtype == SK_FLOAT32 && p->steps[w].dtype == SK_FLOAT32 && sk_step_precision(p, &s) > SK_PRECISION_MEDIUM;
			if (conv_high) {
				const uint64_t res = 4 * dm((int32_t)i, 0) * dm((int32_t)i, 1) * dm((int32_t)i, 2) * dm((int32_t)i, 3), wsz = 4 * dm(w, 0) * dm(w, 1) * dm(w, 2) * dm(w, 3);
				conv_emul = 3 * (conv_extra + wsz) + 5 * res;
			}
		}
		if (s.op == SKOP_CONV2D_GRAD && s.noperands == 3 && p->steps[s.operands[0]].ndim == 4 && p->steps[s.operands[2]].ndim == 4) {
			auto dm = [&](int32_t k, int a) { int64_t v = dmax[(size_t)k * SK_MAX_NDIM + a]; return (uint64_t)(v > 0 ? v : 1); };
			const int32_t dy = s.operands[0], w = s.operands[2];
			conv_extra = 2 * 4 * dm(dy, 0) * dm(dy, 2) * dm(dy, 3) * dm(w, 1) * dm(w, 2) * dm(w, 3);
		}
		BackendRec *had = nullptr;
		uint64_t had_al = 0;
		for (size_t d = 0; d < nd; d++) {
			BackendRec *be = (BackendRec *)ac.devs[d]->user;
			sk_program askd = be && (be->b.flags & SK_BACKEND_STATIC_SHAPES) ? sp : *p;
			askd.device = ac.devs[d]->device;   /* (compiler round 1: the device asked about: a generated kernel is claimed per device) */
			const sk_program *ask = &askd;
			if (be && conv_extra && !ac.devs[d]->answers && strcmp(ac.devs[d]->backend, "reference") && backend_claims(be, ask, i, nullptr, 0))
				peak[(size_t)i * nd + d] = conv_extra + (ac.devs[d]->emulated_f32 ? conv_emul : 0);
			/* (widen round 12) what the backend says the step uses beyond the program's values on that device (the ggml plugin: its own kernels'
			 * scratch on ggml-cuda, vision.cu's: a staged convolution's columns of whole samples up to its staging bound, conv2d_grad's, batch
			 * norm's partial sums), in place of the rules above. Round 11 counted nothing for the own Float32 convolution, and its plan reported
			 * none of the scratch either: up to 128 MB a convolution and 256 MB a gradient that neither side saw */
			uint64_t ws = 0;
			if (workspace(d, &ws)) peak[(size_t)i * nd + d] = ws;
			if (!be || backend_claims(be, ask, i, nullptr, 0)) continue;
			const uint64_t al = ac.devs[d]->value_alignment > 1 ? ac.devs[d]->value_alignment : 1;
			if (!have || (s.op == SKOP_SCAN && be != had) || al != had_al) {   /* (a loop: per backend, which claims the named operations in it or not; per alignment) */
				had = be; had_al = al;   /* the decomposition at the typical and the maximum sizes of its operands */
				std::vector<Type> ti(s.noperands), tm(s.noperands);
				for (uint32_t j = 0; j < s.noperands; j++) {
					const sk_step &os = p->steps[s.operands[j]];
					ti[j].dtype = tm[j].dtype = os.dtype; ti[j].ndim = tm[j].ndim = os.ndim;
					for (int a = 0; a < os.ndim && a < SK_MAX_NDIM; a++) {
						ti[j].dims[a] = dtyp[(size_t)s.operands[j] * SK_MAX_NDIM + a];
						tm[j].dims[a] = dmax[(size_t)s.operands[j] * SK_MAX_NDIM + a];
					}
				}
				decomposition_stats(g->step_expr[i], ti, &o, &b, &pk2, be, ask, 0, nullptr, al);
				decomposition_stats(g->step_expr[i], tm, &o2, &b2, &pk, be, ask, 0, &pke, al);
				have = true;
			}
			ops[(size_t)i * nd + d] = o > 1 ? o - 1 : 0;
			bytes[(size_t)i * nd + d] = b;
			if (getenv("SKEIN_PLACE_DEBUG")) {
				char why[256] = "";
				backend_claims(be, ask, i, why, sizeof why);
				fprintf(stderr, "placement: %s decomposes step %u (%s): %u operations, %" PRIu64 " bytes, peak %" PRIu64 " (%s)\n", ac.devs[d]->name, i, s.op_name, o, b, (uint64_t)pk, why);
			}
			peak[(size_t)i * nd + d] = ac.devs[d]->emulated_f32 ? std::max(pk, pke) : pk;   /* (a loop's Float32 products, emulated on that device) */
		}
	}
}

uint64_t learned_load(const std::string &key);

/* (widen round 10) memory of a device that is not the host's: a target's of a GPU kind, or a device no host target is */
static bool gpu_memory(const PPlan *pl, const DLDevice &d)
{
	if (device_is_host(d)) return false;
	std::string n = device_name_of(d);
	for (const auto &t : pl->targets) if (n == t->device) return t->kind != PL_CPU;
	return true;
}

static bool stage_fit(PPlan *pl, const AllowCtx &ac, const pl_plan_out &out, const std::vector<int64_t> &dtyp, const std::vector<uint64_t> &caps);
static uint64_t extent_bucket(uint64_t e) { uint64_t b = 1; while (b < e) b <<= 1; return b; }   /* (memory round) the size bucket measured temporary memory is kept for */

extern thread_local int tl_making_placement;
/* (cleanup 4) the room of target t for a plan of pl (pl_target.room): on a device whose backend says what is free (sk_backend.device_memory), what is
 * free on its card now (the most any target there says), what pl's stages there hold now (they are given back before the new ones are made:
 * make_placement(); the weights other graphs hold too are not given back, ps.reused) and what the card holds for its backends (fixed parts and
 * temporaries, measured: they are not free, and the plan's sum counts them). 0 elsewhere (host memory, a simulated device, a backend that does not
 * say): the device's memory is the room. Read again before every plan of a run: one owner of "what this plan may use there", in place of a
 * fraction of the device's memory and of a free figure remembered from an earlier failure */
static uint64_t room_of(PPlan *pl, const pl_target *t)
{
	if (!t->user || t->simulated || t->host || t->unified) return 0;
	uint64_t fr = 0, kept = 0, own = 0;
	for (auto &x : pl->targets) {
		if (!x->user || x->simulated || strcmp(x->phys, t->phys)) continue;
		const DeviceRoom r = device_room((const BackendRec *)x->user, x->device, true);
		fr = std::max(fr, r.free_now);
		kept += r.fixed + r.temporaries;
	}
	if (!fr) return 0;
	for (uint32_t i = 0; i < pl->out.n && i < pl->stages.size(); i++) {
		Stage *sg = pl->stages[i].get();
		const pl_stage &ps = pl->out.st[i];
		uint64_t need = 0;
		if (!sg || ps.host_take || !sg->plan || !ps.dev || strcmp(ps.dev->phys, t->phys) || !sg->be->b.plan_memory || sg->be->b.plan_memory(sg->be->b.state, sg->plan, &need) != SK_OK) { clear_error(); continue; }
		own += need - std::min(need, ps.reused);
	}
	return fr + own + kept;
}
static void set_rooms(PPlan *pl, const std::vector<pl_target *> &devs, bool live)
{
	for (pl_target *t : devs) {
		const DeviceRoom r = t->user && !t->simulated ? device_room((const BackendRec *)t->user, t->device, false) : DeviceRoom();
		t->fixed = r.fixed;
		t->temps = r.temporaries;
		t->room = live ? room_of(pl, t) : 0;
		if (t->room && getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s: room %" PRIu64 " bytes (fixed %" PRIu64 ", temporaries %" PRIu64 ")\n", t->name, t->room, t->fixed, t->temps);
	}
}
sk_status plan_placement(PPlan *pl, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, pl_plan_out &out, AllowCtx &ac, pl_place_in &in, std::vector<uint64_t> &caps, int mode,
	std::vector<int64_t> &dmax, std::vector<int64_t> &dtyp)
{
	CacheDirScope cds(pl->cache_dir);
	ac.pl = pl;
	ac.devs.clear();
	caps.clear();
	for (size_t i = 0; i < pl->targets.size(); i++) if (!pl->targets[i]->failed) { ac.devs.push_back(pl->targets[i].get()); caps.push_back(pl->caps[i]); }
	if (ac.devs.empty()) return pfail(SK_E_DEVICE, "Every target of the placement failed at run time (%zu of them): there is nothing left to run on", pl->targets.size());
	set_rooms(pl, ac.devs, tl_making_placement > 0);   /* (cleanup 4: a run's plan, on what is free now; a report or an estimate, on the devices' memory) */
	/* (widen round 10) a host target: what the process may take, and the program's inputs already in host memory (counted by the plan as the
	 * stage's state). (widen round 11) The plan is made against the cgroup's limit, so that it is the same on every run of one program under one
	 * cap; what the process still has (host_memory_left()) only refuses a plan whose host stages need more (below) */
	std::vector<uint64_t> host_in(ac.devs.size(), 0);
	{
		const uint64_t cap = host_memory_cap();
		for (size_t d = 0; d < ac.devs.size(); d++) {
			if (!local_host(ac.devs[d])) continue;
			for (uint32_t j = 0; inputs && j < pl->prog->ninputs; j++) {
				const DLManagedTensorVersioned *x = inputs[j];
				if (!x || (!device_is_host(x->dl_tensor.device) && device_name_of(x->dl_tensor.device) != ac.devs[d]->device)) continue;
				uint64_t n = (x->dl_tensor.dtype.bits * (uint64_t)x->dl_tensor.dtype.lanes + 7) / 8;
				for (int a = 0; a < x->dl_tensor.ndim; a++) n *= (uint64_t)x->dl_tensor.shape[a];
				host_in[d] += n;
			}
			if (cap != UINT64_MAX && (!caps[d] || cap < caps[d])) caps[d] = cap;
		}
	}
	memset(&in, 0, sizeof in);
	in.p = pl->prog;
	in.params = pl->params.data();
	in.inputs = inputs;
	in.have_actual = inputs != nullptr;
	in.devs = ac.devs.data();
	in.caps = caps.data();
	in.ndev = (uint32_t)ac.devs.size();
	in.host = pl->host.get();
	in.dims = pl->dims.empty() ? pl->prog->dim_ranges : pl->dims.data();
	in.ndims = pl->dims.empty() ? pl->prog->ndim_ranges : (uint32_t)pl->dims.size();
	in.pins = pl->pins;
	in.profile = pl->profile_doc;
	in.workload = pl->workload;
	in.mode = mode;
	in.no_apart = !pl->keep_apart;
	in.allow = allow_step;
	in.allow_ctx = &ac;
	if (pl->unit_of.size() != pl->prog->nsteps) {   /* the groups that stay together: a Q8_1 quantisation with the casts that read it, and every target backend's units, merged */
		const sk_program *p = pl->prog;
		std::vector<int32_t> parent(p->nsteps);
		for (uint32_t i = 0; i < p->nsteps; i++) parent[i] = (int32_t)i;
		std::function<int32_t(int32_t)> root = [&](int32_t x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; };
		std::vector<bool> grouped(p->nsteps, false);
		auto join = [&](int32_t x, int32_t y) { grouped[x] = grouped[y] = true; parent[root(x)] = root(y); };
		for (uint32_t j = 0; j < p->nsteps; j++) {
			const sk_step &r = p->steps[j];
			if (r.kind == SK_STEP_OP && r.op == SKOP_CAST && r.noperands == 1) {
				const sk_step &q = p->steps[r.operands[0]];
				if (q.kind == SK_STEP_OP && q.op == SKOP_CAST && SK_DTYPE_IS_QUANT(q.dtype)) join(r.operands[0], (int32_t)j);
			}
		}
		std::set<std::pair<BackendRec *, std::string>> seen;
		for (pl_target *t : ac.devs) {
			BackendRec *be = (BackendRec *)t->user;
			if (!be || be->b.struct_size < offsetof(sk_backend, units) + sizeof be->b.units || !be->b.units || !seen.insert({ be, t->device }).second) continue;
			pl->units_asked = true;
			/* (cleanup) asked per device, as a stage there is compiled: its device and the numerics resolved for it (whether a product's activation stays
			 * quantised decides its lowering: the ggml plugin's indexed products). The groups of every device are merged: a group one device runs whole
			 * stays in one stage everywhere (one unit_of per program; per target is piece 4's, with place.c's own detector) */
			sk_program q = *p;
			q.device = interned(t->device);
			q.numerics = numerics_for(p->numerics, p->prefer, be, t->device);
			std::vector<int32_t> uo(p->nsteps, -1);
			be->b.units(be->b.state, &q, uo.data());
			std::map<int32_t, int32_t> first;
			for (uint32_t i = 0; i < p->nsteps; i++) if (uo[i] >= 0) { auto f = first.emplace(uo[i], (int32_t)i); if (!f.second) join((int32_t)i, f.first->second); else grouped[i] = true; }
		}
		pl->unit_of.assign(p->nsteps, -1);
		std::map<int32_t, uint32_t> members;
		for (uint32_t i = 0; i < p->nsteps; i++) if (grouped[i]) members[root((int32_t)i)]++;
		for (uint32_t i = 0; i < p->nsteps; i++) if (grouped[i] && members[root((int32_t)i)] > 1) pl->unit_of[i] = root((int32_t)i);   /* (not a group of one) */
	}
	in.unit = pl->unit_of.data();
	in.units_asked = pl->units_asked;
	in.find = find_target;
	in.probe = probe_target;
	in.ctx = &ac;
	if (!in.ndims) { uint64_t o = observed_extent(pl, inputs), e = 64; while (e < o * 2) e *= 2; in.extent = e; }
	{   /* the sizes of every step at the maximum and the typical sizes of the inputs */
		auto bound = [&](const sk_step &s, int a, bool mx) -> int64_t {
			if (s.dim_names && s.dim_names[a])
				for (uint32_t k = 0; k < in.ndims; k++) if (!strcmp(in.dims[k].name, s.dim_names[a])) return mx ? in.dims[k].max : in.dims[k].typical;
			if (inputs && inputs[s.index] && a < inputs[s.index]->dl_tensor.ndim) {
				int64_t x = inputs[s.index]->dl_tensor.shape[a];
				return mx && in.extent && (uint64_t)x < in.extent ? (int64_t)in.extent : x;
			}
			return -1;
		};
		propagate(pl->prog, pl->params.empty() ? nullptr : pl->params.data(), scalars, [&](const sk_step &s, int a) { return bound(s, a, true); }, dmax);
		propagate(pl->prog, pl->params.empty() ? nullptr : pl->params.data(), scalars, [&](const sk_step &s, int a) { return bound(s, a, false); }, dtyp, &ac.typ_iv);
		ac.typ = dtyp;
		in.dims_max = dmax.data();
		in.dims_typ = dtyp.data();
	}
	{   /* (widen round 10) inputs and destinations in a GPU's memory, held twice by a stage on a host target */
		pl->host_dev.reset(new bool[ac.devs.size() + 1]());
		bool anyh = false;
		for (size_t d = 0; d < ac.devs.size(); d++) anyh |= pl->host_dev[d] = local_host(ac.devs[d]);
		pl->input_away.reset();
		if (anyh && inputs) {
			pl->input_away.reset(new bool[pl->prog->ninputs + 1]());
			for (uint32_t j = 0; j < pl->prog->ninputs; j++)
				pl->input_away[j] = inputs[j] && !device_is_host(inputs[j]->dl_tensor.device) && gpu_memory(pl, inputs[j]->dl_tensor.device);
		}
		if (anyh) { in.host_dev = pl->host_dev.get(); in.input_away = pl->input_away.get(); in.out_away = pl->out_away.get(); }
	}
	if (!getenv("SKEIN_PLACE_NO_HOME_COST")) {   /* (widen round 11) where the inputs and the destinations are: a stage elsewhere moves them every run */
		auto named = [&](const std::string &n) -> int32_t { for (size_t d = 0; d < ac.devs.size(); d++) if (n == ac.devs[d]->device) return (int32_t)d; return PL_HOME_OTHER; };
		pl->input_home.reset(); pl->out_home.reset();
		if (inputs) {
			pl->input_home.reset(new int32_t[pl->prog->ninputs + 1]);
			for (uint32_t j = 0; j < pl->prog->ninputs; j++)
				pl->input_home[j] = !inputs[j] || !inputs[j]->dl_tensor.data ? PL_HOME_NONE : device_is_host(inputs[j]->dl_tensor.device) ? PL_HOME_HOST : named(device_name_of(inputs[j]->dl_tensor.device));
			in.input_home = pl->input_home.get();
		}
		if (!pl->out_dev.empty()) {
			pl->out_home.reset(new int32_t[pl->prog->nsteps + 1]);
			for (uint32_t i = 0; i <= pl->prog->nsteps; i++) pl->out_home[i] = PL_HOME_NONE;
			for (const auto &o : pl->out_dev) pl->out_home[o.first] = o.second.empty() ? PL_HOME_HOST : named(o.second);
			in.out_home = pl->out_home.get();
		}
	}
	if (pl->in_place) {
		pl->in_place_dev.reset(new bool[ac.devs.size() + 1]());
		for (size_t d = 0; d < ac.devs.size(); d++)
			pl->in_place_dev[d] = pl->in_place_on.count(ac.devs[d]->device) || (ac.devs[d]->kind == PL_CPU && pl->in_place_on.count("cpu"));
		in.in_place = pl->in_place.get(); in.in_place_dev = pl->in_place_dev.get();
	}
	{   /* (archs round 10) the block-quantised captured tensors a target holds dequantised (its backend's weight_as_is() says 0): their conversion
		 * counts at the converted size there (folded_bytes()). ggml-cpu held a K-quant model's weights as Float32 where their blocks were counted:
		 * qwen3-8b Q4_K_M, about 4.9 GB estimated and 32 GB made, was killed by the 40G memory cap while it compiled */
		const sk_program *pp = pl->prog;
		const uint32_t np = pp->nparams;
		std::vector<int32_t> pdt(np, -1);
		for (uint32_t i = 0; i < pp->nsteps; i++) if (pp->steps[i].kind == SK_STEP_PARAM && (uint32_t)pp->steps[i].index < np) pdt[pp->steps[i].index] = pp->steps[i].dtype;
		bool anyq = false;
		for (int32_t dt : pdt) anyq |= dt >= 0 && SK_DTYPE_IS_QUANT(dt);
		pl->dequant.assign(anyq ? ac.devs.size() * np : 0, 0);
		bool any = false;
		for (size_t d = 0; anyq && d < ac.devs.size(); d++) {
			BackendRec *be = (BackendRec *)ac.devs[d]->user;
			if (!be || be->b.struct_size < offsetof(sk_backend, weight_as_is) + sizeof be->b.weight_as_is || !be->b.weight_as_is) continue;
			for (uint32_t k = 0; k < np; k++)
				if (pdt[k] >= 0 && SK_DTYPE_IS_QUANT(pdt[k]) && be->b.weight_as_is(be->b.state, ac.devs[d]->device, pdt[k], pp) == 0) { pl->dequant[d * np + k] = 1; any = true; }
		}
		if (any) in.dequant = (const bool *)pl->dequant.data();
	}
	if (!tl_run_graph && getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: made for no graph (what its project holds not asked)\n");
	if (tl_run_graph && !pl->params.empty()) {   /* (archs round 9) the weights the project's other graphs hold on a target now, as its accounting has
		 * them (a graph of the same weights placed before): they cost this plan nothing there, and they take their part of the target's memory
		 * whether this plan reads them or not. gpt-oss-120b's decode and prefill graphs were cut at different layers, and the second's 2.17 GB of
		 * weights not held by the first did not fit the full 3090 ("no memory on ggml-cuda:0 for the weights"). Host targets: unchanged */
		const uint32_t np = pl->prog->nparams;
		std::map<std::string, std::set<const void *>> held;
		{
			PlacingNow now(pl);
			held = project_resident(tl_run_graph);
		}
		if (getenv("SKEIN_PLACE_DEBUG")) { size_t n = 0; for (auto &h : held) n += h.second.size(); fprintf(stderr, "placement: the project's other graphs hold %zu captured tensors on %zu targets\n", n, held.size()); }
		pl->resident.assign((size_t)ac.devs.size() * np, 0);
		bool any = false;
		for (size_t d = 0; d < ac.devs.size(); d++) {
			auto h = held.find(ac.devs[d]->name);
			if (h == held.end() || ac.devs[d]->kind == PL_CPU) continue;
			uint64_t b = 0;
			for (uint32_t k = 0; k < np && k < pl->params.size(); k++)
				if (pl->params[k] && h->second.count((const uint8_t *)pl->params[k]->dl_tensor.data + pl->params[k]->dl_tensor.byte_offset)) { pl->resident[d * np + k] = 1; any = true; b += dl_bytes(pl->params[k]); }
			if (b && getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s holds %.2f GB of these weights for the project's other graphs\n", ac.devs[d]->name, b / 1e9);
		}
		if (any) in.resident = (const bool *)pl->resident.data();
	}
	pl->dc_unknown = false;
	decomp_costs(pl, ac, dmax, dtyp, pl->dc_ops, pl->dc_bytes, pl->dc_peak, pl->dc_scratch, pl->dc_graph, pl->dc_own);
	in.decomp_ops = pl->dc_ops.data(); in.decomp_bytes = pl->dc_bytes.data(); in.decomp_peak = pl->dc_peak.data(); in.step_scratch = pl->dc_scratch.data(); in.graph_bytes = pl->dc_graph.data(); in.own_bytes = pl->dc_own.data(); in.step_unknown = pl->dc_unknown;
	char err[1500], err0[1500] = "";
	char *detail0 = nullptr;
	memset(&out, 0, sizeof out);
	pl->stage_extra.clear();
	pl->relaxed = false;
	/* (memory round) stages a run measured, at this size: their temporary memory is what was measured; (decision 45) before them, what their
	 * dry runs said: the guess the measure is reported beside (the measure, entered after it, is what the plan counts) */
	for (const auto *mm : { &pl->laid, &pl->measured }) for (const auto &m : *mm) {
		const std::string k = m.first;
		size_t a = k.find('|'), b = k.find('|', a + 1), c2 = k.find('|', b + 1);
		if (a == std::string::npos || b == std::string::npos || c2 == std::string::npos || (uint64_t)std::stoull(k.substr(c2 + 1)) != extent_bucket(in.extent)) continue;
		if (mm == &pl->laid && !pl->measured.count(k)) continue;
		for (uint32_t d = 0; d < ac.devs.size(); d++)
			if (k.substr(0, a) == ac.devs[d]->name) pl->stage_extra.push_back({ d, (uint32_t)std::stoul(k.substr(a + 1, b - a - 1)), (uint32_t)std::stoul(k.substr(b + 1, c2 - b - 1)), m.second, mm == &pl->measured, false });
	}
	if (!pl->stage_extra.empty()) { in.stage_extra = pl->stage_extra.data(); in.nstage_extra = (uint32_t)pl->stage_extra.size(); }
	bool strict_again = false;
	for (int round = 0;; round++) {
		if (!pl_place(&in, &out, err, sizeof err)) {
			if (out.fit_detail && !in.temp_free) {   /* (memory round) the guess of temporary memory does not refuse a run: planned again by what stays between runs, and tried */
				memcpy(err0, err, sizeof err0);   /* (and when that does not fit either, the refusal is worded by the full figures: this one) */
				free(detail0); detail0 = out.fit_detail; out.fit_detail = nullptr;
				pl_place_free(&out);
				memset(&out, 0, sizeof out);
				in.temp_free = true; pl->relaxed = true;
				if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: no plan fits the estimate of temporary memory; planned by what stays between runs (the run is tried)\n");
				round--;
				continue;
			}
			if (detail0) { free(out.fit_detail); out.fit_detail = detail0; detail0 = nullptr; memcpy(err, err0, sizeof err); }
			sk_status st = out.fit_detail || out.too_large ? SK_E_DOES_NOT_FIT : SK_E_UNSUPPORTED;   /* (no target runs it: SK_E_UNSUPPORTED, a ValueError for the callers; a value too large for a device: a fit reason) */
			fail_detail(st, err, out.fit_detail ? out.fit_detail : out.too_large ? "{\"too_large\":true}" : nullptr);   /* (too_large: which fit reason it is, for a caller that moves the step to another device) */
			pl_place_free(&out);
			return st;
		}
		/* (widen round 13) the fit check: a stage of part of the program is estimated by what its backend's allocator lays the stage's own program
		 * out in, as a whole-program stage is (graph_bytes); a stage without that figure yet gets it and the plan is made again (at most four more
		 * times: a new plan may choose other stages) */
		if (round == 4) break;
		const bool raised = stage_fit(pl, ac, out, dtyp, caps);
		/* (decision 45) a plan the walk's figures refused and that was planned by what stays between runs: its stages are laid out now, and it is
		 * planned once more by the full figures. The walk said 18.1 MB for a checkpointed training step whose plan holds 8.9: under a limit of 14
		 * it was reported as over its temporary memory (relaxed), and the Trainer saw no gain in checkpointing */
		if (raised && pl->relaxed && !strict_again) { strict_again = true; in.temp_free = false; pl->relaxed = false; }
		else if (!raised) break;
		in.stage_extra = pl->stage_extra.data(); in.nstage_extra = (uint32_t)pl->stage_extra.size();
		pl_place_free(&out);
		memset(&out, 0, sizeof out);
	}
	free(detail0);
	bool have_left = false, trimmed = false;   /* (one reading per plan, whatever the number of host stages) */
	uint64_t left = UINT64_MAX;
	/* (compiler round 16) asked about the plan that runs (placement_json(): its stages compiled under these limits at these sizes), nothing is
	 * allocated, and what the process holds is that plan's own memory: counted as held AND as needed, the report of a training step whose CPU
	 * stage needs 37 GB was refused after its first step ("the process may still take 24.47 GB"), in a process that goes on running it */
	const bool runs_already = !tl_making_placement && pl->placed && !pl->stages.empty() && caps == pl->made_caps && in.extent == pl->planned_extent;
	if (!runs_already) for (size_t d = 0; d < ac.devs.size(); d++) {   /* (widen round 11) the host stages against what the process still has */
		if (!local_host(ac.devs[d])) continue;
		uint64_t need = 0;
		for (uint32_t k = 0; k < out.n; k++) if (out.st[k].dev == ac.devs[d]) need += out.st[k].weights + out.st[k].state + out.st[k].acts;
		if (!need) continue;
		if (!have_left) { left = host_memory_left(false); have_left = true; host_checks++; }
		if (left != UINT64_MAX && need > left + host_in[d] && !trimmed) { left = host_memory_left(true); trimmed = true; host_trims++; }   /* (only when it would refuse) */
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s needs %.2f GB of host memory; the process may still take %.2f GB (and its inputs there, %.2f GB)\n", ac.devs[d]->name, need / 1e9, left == UINT64_MAX ? -1.0 : left / 1e9, host_in[d] / 1e9);
		if (left == UINT64_MAX || need <= left + host_in[d]) continue;
		snprintf(err, sizeof err, "The program does not fit: its stages on %s need %.2f GB of host memory, and the process may still take %.2f GB (the limit of its cgroup, or of the memory nodes it is bound to, less what it holds) beside its inputs there (%.2f GB)",
			ac.devs[d]->name, need / 1e9, left / 1e9, host_in[d] / 1e9);
		fail_detail(SK_E_DOES_NOT_FIT, err, nullptr);
		pl_place_free(&out);
		return SK_E_DOES_NOT_FIT;
	}
	return SK_OK;
}

/* the stages of the placement: their programs, compiled by their targets' backends */

/* a stage whose backend does not claim some of its named operations: the stage's expressions (its inputs as placeholders "#<step>"), those operations
 * replaced by their decompositions (again on the result until the backend claims every named step left), and the stage's program made from that */
uint64_t dl_bytes(const DLManagedTensorVersioned *t);
static sk_status decompose_stage(PPlan *pl, Stage *st, uint32_t si, const std::vector<int64_t> *typ = nullptr, bool whole_prog = false)
{
	const sk_program *p = pl->prog, *sp = &st->sub.p;
	std::vector<uint32_t> unclaimed;

	for (uint32_t i = 0; i < sp->nsteps; i++) {   /* the report, and whether there is anything to do */
		const sk_step &s = sp->steps[i];
		char why[200];
		if (!s.decomposable) continue;
		bool ok = backend_claims(st->be, sp, i, why, sizeof why);
		if (SKOP_IS_NAMED(s.op)) st->named.push_back(std::string(s.op_name) + (ok ? ": kernel" : std::string(": decomposed (") + why + ")"));
		else if (s.op == SKOP_EXTERNAL && s.name && !strcmp(s.name, "skein.kernel"))   /* (compiler round 1) a generated kernel: run as one, or why not */
			st->named.push_back(std::string("generated kernel (") + kernel_label(s) + (ok ? "): generated code" : std::string("): decomposed (") + why + ")"));
		if (!ok) {
			if (pl->require_kernels && SKOP_IS_NAMED(s.op)) return pfail(SK_E_VALUE, "require_kernels: %s in stage %u would be decomposed on %s: %s", s.op_name, si, st->t->name, why);
			unclaimed.push_back(i);
		}
	}
	const Prog *g = prog_of(p);
	SubProg &sb = st->sub;
	if (g && numerics_for(p->numerics, p->prefer, st->be, st->t->device) == SK_NUMERICS_EXACT) {   /* the numerics resolved for the stage's device: exact, its activation quantisations removed */
		std::set<const sk_expr *> ins;
		for (int32_t src : sb.in_src) ins.insert(g->step_expr[src]);
		for (uint32_t i = 0; i < sp->nsteps; i++) {
			const sk_expr *x = sp->steps[i].kind == SK_STEP_OP ? g->step_expr[sb.step_src[i]] : nullptr;
			if (x && x->op == SKOP_CAST && x->n == 1 && x->in[0]->op == SKOP_CAST && x->in[0]->t.dtype == SK_Q8_1 && !ins.count(x->in[0])) unclaimed.push_back(i);
		}
	}
	for (uint32_t i = 0; i < sp->nsteps; i++) {   /* casts the backend absorbs into the operation that reads or makes the value (formats converted on load or store) */
		const sk_step &s = sp->steps[i];
		char why[200] = "";
		if (s.kind == SK_STEP_OP && s.op == SKOP_CAST && backend_claims(st->be, sp, i, why, sizeof why))
			st->named.push_back(std::string("cast to ") + sk_dtype_name((sk_dtype)s.dtype) + ": fused" + (why[0] ? std::string(" (") + why + ")" : std::string()));
	}
	const bool fuse = fusion_wanted() && backend_runs_kernels(st->be, st->t->device);   /* (compiler round 3: only where the stage's device runs generated kernels) */
	if (unclaimed.empty() && !fuse) return SK_OK;   /* (compiler round 2: fusion makes the stage's expressions too) */
	if (!g) { if (unclaimed.empty()) return SK_OK; return pfail(SK_E_INTERNAL, "placement: stage %u on %s needs decompositions, but its program has no expressions", si, st->t->name); }
	sk_context *ctx = nullptr;
	for (sk_expr *e : g->step_expr) if (e) { ctx = e->ctx; break; }
	/* the stage's expressions: its outputs, with the values it takes from outside as named placeholders */
	std::map<const sk_expr *, sk_expr *> repl;
	std::vector<sk_expr *> made, roots, res;
	for (int32_t src : sb.in_src) {
		const sk_step &s = p->steps[src];
		sk_dim dims[SK_MAX_NDIM];
		char nm[24];
		sk_expr *x = nullptr;
		for (int a = 0; a < s.ndim && a < SK_MAX_NDIM; a++) { dims[a].value = s.dims[a]; dims[a].symbol = nullptr; dims[a].name = s.dim_names ? s.dim_names[a] : nullptr; }
		snprintf(nm, sizeof nm, "#%d", src);
		if (sk_input(ctx, nm, (sk_dtype)s.dtype, s.ndim, dims, &x) != SK_OK) { for (sk_expr *m : made) release(m); return last_status(); }
		made.push_back(x);
		repl[g->step_expr[src]] = x;
	}
	for (int32_t o : sb.out_slot) roots.push_back(g->step_expr[o]);
	std::set<const sk_expr *> nodes;
	for (uint32_t i : unclaimed) nodes.insert(g->step_expr[sb.step_src[i]]);
	/* (gate fix) decomposed at the stage's sizes, as the compile decomposes (decomposed_chain(): bld::tl_dim_hint), at the typical ones for a
	 * plan made before the sizes are known: a size the expressions keep symbolic (a reshape to 'seq') failed a decomposition that needs it
	 * ("the number of tokens of gated_delta_rule() must be known"), and the fit check laid the stage out without its decompositions, short of
	 * the constants they make */
	std::map<const sk_expr *, std::vector<int64_t>> hint0;
	for (uint32_t i = 0; i < p->nsteps && i < g->step_expr.size(); i++) {
		const sk_step &q = p->steps[i];
		if (!g->step_expr[i] || q.ndim <= 0 || !q.dims) continue;
		std::vector<int64_t> d(q.dims, q.dims + q.ndim);
		for (int a = 0; a < q.ndim && a < SK_MAX_NDIM; a++) if (d[a] < 0 && typ) d[a] = (*typ)[(size_t)i * SK_MAX_NDIM + a];
		hint0[g->step_expr[i]] = d;
	}
	bld::tl_dim_hint = &hint0;
	bool ok = substitute(ctx, nullptr, 0, roots, res, nullptr, &nodes, &repl);
	bld::tl_dim_hint = nullptr;
	for (sk_expr *m : made) release(m);
	if (!ok) return last_status();
	std::vector<sk_dim_range> ranges(p->dim_ranges, p->dim_ranges + p->ndim_ranges);
	std::unique_ptr<Bound> b(bound_build(res, ranges));
	for (sk_expr *r : res) release(r);
	if (!b) return last_status();
	Bound *cur = b.get();
	const size_t named0 = st->named.size();
	/* (archs round 10) the decomposition is made from the base's expressions, whose dimensions are symbolic where the program has any; a stage of a
	 * program placed per shape (its steps' dimensions known) is claimed and compiled at its inputs' sizes, as the stage was: gpt-oss-20b's prefill
	 * over ggml-cuda (capped at 6G) and ggml-cpu:0 decomposed attention_kv into a rope and an arange of unknown length, which ggml refused ("No target
	 * of the placement can run the operation 'dim'") */
	std::vector<std::vector<int64_t>> vals;   /* the shape values of the program's steps (a stage input computed by an earlier stage: a reshape's sizes) */
	{
		std::vector<int64_t> dd;
		propagate(p, pl->params.empty() ? nullptr : pl->params.data(), nullptr, [](const sk_step &, int) -> int64_t { return -1; }, dd, nullptr, nullptr, nullptr, &vals);
	}
	auto src_of = [](Bound *x, const sk_step &s) -> int32_t {
		const std::string &nm = s.index >= 0 && (size_t)s.index < x->names.size() ? x->names[s.index] : std::string();
		return nm.size() < 2 || nm[0] != '#' ? -1 : (int32_t)atoi(nm.c_str() + 1);
	};
	auto at_size = [&](Bound *x) -> const Prog * {
		std::shared_ptr<Prog> sp = prog_specialised(x, [&](const sk_step &s, int a) -> int64_t {
			int32_t src = src_of(x, s);
			if (src < 0 || (uint32_t)src >= p->nsteps) return -1;
			const sk_step &o = p->steps[src];
			if (a >= o.ndim || !o.dims) return -1;
			return o.dims[a] < 0 && typ ? (*typ)[(size_t)src * SK_MAX_NDIM + a] : o.dims[a];   /* (decision 45: a plan made before the sizes are known, at its typical sizes) */
		}, [&](const sk_step &s, std::vector<int64_t> &v) -> bool {
			int32_t src = src_of(x, s);
			if (src < 0 || (size_t)src >= vals.size() || vals[src].empty()) return false;
			v = vals[src];
			return true;
		});
		if (!sp) return x->prog.get();
		st->specs.push_back(sp);
		return sp.get();
	};
	const Prog *cp_prog = at_size(cur);
	auto settle = [&]() -> sk_status {
	for (int round = 0; round < 16; round++) {   /* what the decompositions brought: claimed, or decomposed in turn */
		std::set<const sk_expr *> more;
		std::map<const sk_expr *, int> attn;
		/* (widen round 8) the claims under the stage's policy: a bound made here has none (prefer unset, fused kernels off), so an unrolled loop's
		 * attention and attention_grad (a checkpointed model's layers) ran as their decompositions: a LoRA step with checkpointing 0.84 s, 0.31 s without */
		for (sk_program *cpp : { &cur->prog->p, const_cast<sk_program *>(&cp_prog->p) }) {
			sk_program &cp = *cpp;
			cp.prefer = p->prefer; cp.matmul_precision = p->matmul_precision; cp.deterministic = p->deterministic; cp.fused_kernels = p->fused_kernels;
			cp.numerics = numerics_for(p->numerics, p->prefer, st->be, st->t->device);   /* (cleanup: as the stage is compiled; a claim may depend on it, mul_mat_id_of()) */
			cp.device = interned(st->t->device);   /* (compiler round 2: a generated kernel is claimed for the stage's device, not the plugin's first) */
		}
		for (uint32_t i = 0; i < cp_prog->p.nsteps; i++) {
			const sk_step &s = cp_prog->steps[i];
			char why[200];
			if (!s.decomposable) continue;
			const sk_expr *kx = i < cp_prog->step_expr.size() ? cp_prog->step_expr[i] : nullptr;
			bool ok = !kernel_cost_declines(st->be, &cp_prog->p, i, kx, why, sizeof why, true) && backend_claims(st->be, &cp_prog->p, i, why, sizeof why) && !kernel_cost_declines(st->be, &cp_prog->p, i, kx, why, sizeof why, false);   /* (compiler round 4: a fusion group measured slower than its operations on the stage's device is not a kernel there) */
			if (SKOP_IS_NAMED(s.op)) {   /* (the report: the named operations a decomposition brought that the stage had not, once per operation and outcome) */
				std::string r = std::string(s.op_name) + (ok ? ": kernel (in a decomposition)" : std::string(": decomposed (in a decomposition: ") + why + ")"), own = std::string(s.op_name) + ": ";
				bool had = false;
				for (size_t k = 0; k < named0 && !had; k++) had = st->named[k].compare(0, own.size(), own) == 0;
				if (!had && std::find(st->named.begin(), st->named.end(), r) == st->named.end()) st->named.push_back(r);
				if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u round %d: %s\n", si, round, r.c_str());
			}
			/* (compiler round 4, item 3) an attention whose implementation in the standard library measures faster on the stage's device */
			if (s.op == SKOP_ATTENTION) {
				char aw[300];
				std::vector<std::string> ad;   /* (compiler round 13: what the measurement timed without its kernel, in the stage's report) */
				const int impl = attention_choice(st->be, &cp_prog->p, i, cur->prog->step_expr[i], aw, sizeof aw, &ad);
				for (const std::string &w : ad) if (std::find(st->named.begin(), st->named.end(), w) == st->named.end()) st->named.push_back(w);
				if (impl) {
					attn[cur->prog->step_expr[i]] = impl;
					more.insert(cur->prog->step_expr[i]);
					st->named.push_back(std::string("attention: ") + aw);
					continue;
				}
			}
			if (ok) continue;
			if (pl->require_kernels && SKOP_IS_NAMED(s.op)) return pfail(SK_E_VALUE, "require_kernels: %s in stage %u would be decomposed on %s: %s", s.op_name, si, st->t->name, why);
			more.insert(cur->prog->step_expr[i]);
		}
		if (more.empty()) break;
		std::unique_ptr<Bound> &slot = cur->expanded[st->be->name];
		tl_attention_impl = attn.empty() ? nullptr : &attn;
		/* (gate fix) the decompositions at the stage's sizes, as the compile's (decomposed_chain(): bld::tl_dim_hint): a size the expressions
		 * keep symbolic (a reshape to 'seq') failed a decomposition that needs it ("the number of tokens of gated_delta_rule() must be known"),
		 * and the fit check laid the stage out without its decompositions, short of the constants they make */
		std::map<const sk_expr *, std::vector<int64_t>> hint;
		for (uint32_t i = 0; i < cp_prog->p.nsteps && i < cur->prog->step_expr.size(); i++) {
			const sk_step &q = cp_prog->steps[i];
			if (cur->prog->step_expr[i] && q.ndim > 0 && q.dims) hint[cur->prog->step_expr[i]] = std::vector<int64_t>(q.dims, q.dims + q.ndim);
		}
		bld::tl_dim_hint = &hint;
		if (!slot) slot.reset(bound_expand(ctx, cur, more));
		bld::tl_dim_hint = nullptr;
		tl_attention_impl = nullptr;
		if (!slot) return last_status();
		slot->fused = cur->fused; slot->typed = cur->typed;
		cur = slot.get();
		cp_prog = at_size(cur);
	}
	return SK_OK;
	};
	if (sk_status r = settle()) return r;
	/* (gate fix) a stage of the whole program is the one-device compile it stands for (a Generator's sizing probe): folded below as that
	 * compile folds, the tables made from nothing too (a decomposition's masks: weights there, uploaded with the rest). (compiler 4) Decided by
	 * the stage alone (whole_prog: its operations, prepare_stage()), not by the plan in hand: a placement with the CPU listed prepared its whole-
	 * step candidate while the plan in hand was a split, folded it as a placed stage (SmolLM2's causal mask made in each of 30 layers, against one
	 * captured table), and its plan laid out 1079 MiB where the one-device compile's took 715: TrainerTest's "checkpointed step with the CPU
	 * listed" sized its budget from the one and was refused by the other */
	const bool one_stage = whole_prog && !unclaimed.empty();
	st->whole = one_stage;
	/* (compiler round 2) the element-wise and row-wise operations left fused into generated kernels where the stage's backend launches them (those
	 * it does not claim decomposed again: the operations they were) */
	int fused = 0;
	if (fusion_wanted() && !cur->fused && !cur->typed) {   /* (compiler 4) the conversions the backend computes its steps with, steps before fusion
	                                                        * (bound_typed()), on every device it declares them for, as for_backend() */
		std::unique_ptr<Bound> &slot = cur->expanded["\x03typed" + st->be->name + '\0' + st->t->device];   /* (by device: their declarations differ) */
		if (!slot && (slot.reset(bound_typed(ctx, cur, st->be, &cp_prog->p)), slot)) slot->typed = true;
		if (slot) {
			cur = slot.get();
			cp_prog = at_size(cur);
			if (sk_status r = settle()) return r;
		}
	}
	if (fuse && !cur->fused) {
		std::unique_ptr<Bound> &slot = cur->expanded[(tl_compiling && tl_compiling->fuse_strict ? "\x02fused\x01strict" : "\x02fused") + st->be->name + '\0' + st->t->device];   /* (the memory rule without its margin: graph.cpp for_backend()) */   /* (by device, as the typed bound) */
		std::map<const sk_expr *, std::vector<int64_t>> sizes;   /* (the stage's nodes at its inputs' sizes: kernels made for them) */
		for (uint32_t i = 0; i < cp_prog->p.nsteps && i < cur->prog->step_expr.size(); i++) {
			const sk_step &q = cp_prog->steps[i];
			if (cur->prog->step_expr[i] && q.ndim > 0 && q.dims) sizes[cur->prog->step_expr[i]] = std::vector<int64_t>(q.dims, q.dims + q.ndim);
		}
		const auto tf = std::chrono::steady_clock::now();
		const bool made = !slot;
		if (!slot && (slot.reset(bound_fused(ctx, cur, &sizes, st->be, &cp_prog->p)), slot)) slot->fused = true;
		const auto ts = std::chrono::steady_clock::now();
		if (slot) {
			Bound *c0 = cur;
			const Prog *p0 = cp_prog;
			cur = slot.get();
			cp_prog = at_size(cur);
			if (sk_status r = settle()) return r;
			if (!(fused = fused_kernels_in(cur))) { cur = c0; cp_prog = p0; }
			else st->named.push_back("generated kernels: " + std::to_string(fused) + " fused");
		}
		if (made && getenv("SKEIN_TIMING"))   /* (compiler 4) as for_backend()'s: a placed stage's fusion */
			fprintf(stderr, "[timing] libskein: fusion of a stage's %u steps for %s: groups formed in %.1f ms, claimed and measured in %.1f ms (%d kernels)\n", (unsigned)cp_prog->p.nsteps, st->be->name.c_str(),
				std::chrono::duration<double, std::milli>(ts - tf).count(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count(), fused);
	}
	if (unclaimed.empty() && !fused) return SK_OK;
	/* (ternary round 8) the parts of weights only that the decompositions made, folded into weights of their own, as on one device (an
	 * rms_norm's 1 + w ran at every step of a stage that decomposed it): one captured tensor per value, counted with the stage's weights below.
	 * Not the tables made from nothing (an attention's causal mask: per shape, not a weight) */
	std::set<int32_t> read_before;   /* (the program's params the stage read before: those it reads no more are not its weights) */
	for (sk_expr *pe : cur->params)
		for (uint32_t q = 0; q < p->nsteps; q++) if (p->steps[q].kind == SK_STEP_PARAM && g->step_expr[q] == pe) { read_before.insert(p->steps[q].index); break; }
	if (Bound *fb = bound_folded(ctx, cur, !one_stage); fb != cur) { cur = fb; cp_prog = at_size(cur); }
	/* the stage's program: the bound's (at its inputs' sizes), with where its inputs, params and scalars come from */
	const Prog *bp = cp_prog;
	SubProg n;
	n.p = bp->p;
	n.p.param_mapped = nullptr;   /* (give_mapped() says it for the program compiled) */
	for (size_t k = 0; k < cur->names.size(); k++) {
		const std::string &nm = cur->names[k];
		if (nm.size() < 2 || nm[0] != '#') return pfail(SK_E_INTERNAL, "placement: stage %u reads '%s'", si, nm.c_str());
		n.in_src.push_back((int32_t)atoi(nm.c_str() + 1));
	}
	for (sk_expr *pe : cur->params) {
		int32_t src = -1;
		for (uint32_t q = 0; q < p->nsteps && src < 0; q++) if (p->steps[q].kind == SK_STEP_PARAM && g->step_expr[q] == pe) src = p->steps[q].index;
		if (src < 0) {   /* a tensor a decomposition captured (the bound holds it) */
			n.param_src.push_back(-1 - (int32_t)n.own_params.size());
			n.own_params.push_back(pe->tensor);
			n.params.push_back(pe->tensor);
			n.param_paths.push_back(nullptr);
			n.param_offsets.push_back(0);
			continue;
		}
		n.param_src.push_back(src);
		n.params.push_back(pl->params.empty() ? nullptr : pl->params[src]);
		n.param_paths.push_back(pl->param_paths.empty() ? nullptr : pl->param_paths[src]);
		n.param_offsets.push_back(pl->param_offsets.empty() ? 0 : pl->param_offsets[src]);
	}
	{   /* scalars: the program's own (the same constant node) carry the value of each run; those of the decompositions are fixed */
		std::map<const sk_expr *, int32_t> full_scalar;
		for (uint32_t q = 0; q < p->nsteps; q++) if (p->steps[q].kind == SK_STEP_OP && p->steps[q].op == SKOP_CONSTANT) full_scalar[g->step_expr[q]] = p->steps[q].index;
		n.scalar_src.assign(cur->scalars.size(), 0);
		for (uint32_t i = 0; i < bp->p.nsteps; i++) {
			const sk_step &s = bp->steps[i];
			if (s.kind != SK_STEP_OP || s.op != SKOP_CONSTANT) continue;
			auto it = full_scalar.find(bp->step_expr[i]);
			if (it != full_scalar.end()) n.scalar_src[s.index] = it->second;
			else { n.scalar_src[s.index] = -1 - (int32_t)n.fixed.size(); n.fixed.push_back(cur->scalars[s.index]); }
		}
	}
	st->alias.clear();
	for (size_t k = 0; k < cur->amap.size(); k++) {   /* (compiler round 20) results that are an input or a captured tensor as it is: build_stages() gives them to their readers */
		const auto &al = cur->amap[k];
		if (al.kind == ALIAS_INPUT) st->alias.push_back({ sb.out_slot[k], ALIAS_INPUT, n.in_src[al.idx] });
		else if (al.kind == ALIAS_PARAM && n.param_src[al.idx] >= 0) st->alias.push_back({ sb.out_slot[k], ALIAS_PARAM, n.param_src[al.idx] });
		else if (al.kind != ALIAS_COMPUTED) return pfail(SK_E_INTERNAL, "placement: an output of stage %u is not computed by it after the decompositions", si);
	}
	if (!st->alias.empty()) return pfail(SK_E_VALUE, "placement: an output of stage %u is not computed by it after the decompositions", si);
	for (size_t k = 0; k < cur->amap.size(); k++) {
		n.outputs.push_back(bp->p.outputs[cur->amap[k].idx]);
		n.out_slot.push_back(sb.out_slot[k]);
	}
	n.p.outputs = n.outputs.data();
	n.p.noutputs = (uint32_t)n.outputs.size();
	{   /* (ternary round 8) the stage's weights: its own tensors (folded values, a decomposition's constants) held besides the program's params,
	     * less the params the folding replaced (read no more) */
		uint64_t own = 0, gone = 0;
		for (const DLManagedTensorVersioned *t : n.own_params) own += dl_bytes(t);
		for (int32_t src : read_before) if (std::find(n.param_src.begin(), n.param_src.end(), src) == n.param_src.end()) gone += dl_bytes(pl->params.empty() ? nullptr : pl->params[src]);
		st->w_own = own; st->w_gone = gone;   /* (build_stages() counts them in the plan's stage) */
	}
	st->sub = std::move(n);
	st->sub.p.outputs = st->sub.outputs.data();
	st->bound = std::move(b);
	return SK_OK;
}

/* per stage of a placement (step_stage: each program step's stage, nst stages): its op steps in program order (with the values of earlier stages it
 * computes again, recomputed()) and the steps it hands on; last: per step, the last stage that reads it (nst: a result of the program). Shared by
 * build_stages() and the fit check (stage_fit()) */
static void stage_sets(const sk_program *p, const int32_t *step_stage, uint32_t nst, std::vector<std::vector<int32_t>> &sets, std::vector<std::vector<int32_t>> &outs, std::vector<int32_t> &last, const PPlan *pl = nullptr)
{
	std::vector<bool> is_out(p->nsteps, false);
	std::vector<int32_t> results;   /* the steps the program's results are (compiler round 20: PPlan::out_alias; -1: an input or a captured tensor itself) */

	last.assign(p->nsteps, -1);
	for (uint32_t k = 0; k < p->noutputs; k++) {
		int32_t o = p->outputs[k];
		while (pl && o >= 0) { auto it = pl->out_alias.find(o); if (it == pl->out_alias.end()) break; o = it->second.first == ALIAS_INPUT ? it->second.second : -1; }
		if (o >= 0) { is_out[o] = true; results.push_back(o); }
	}
	/* per stage: the values of earlier stages it computes again (recomputed()), with what they are made of that is such a value too */
	std::vector<std::set<int32_t>> again(nst);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		int32_t si = step_stage[i];
		if (si < 0 || p->steps[i].kind != SK_STEP_OP) continue;
		std::vector<int32_t> todo(p->steps[i].operands, p->steps[i].operands + p->steps[i].noperands);
		while (!todo.empty()) {
			int32_t o = todo.back();
			todo.pop_back();
			int32_t so = step_stage[o];
			if (!(pl && pl->nostage.count(o)) && (so < 0 || so >= si || !recomputed(p, (uint32_t)o))) continue;   /* (a step of no stage: computed where it is read) */
			if (!again[si].insert(o).second) continue;
			todo.insert(todo.end(), p->steps[o].operands, p->steps[o].operands + p->steps[o].noperands);
		}
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &s = p->steps[i];
		int32_t si = step_stage[i];
		if (si < 0 || s.kind != SK_STEP_OP) continue;
		for (uint32_t j = 0; j < s.noperands; j++) if (last[s.operands[j]] < si && !again[si].count(s.operands[j])) last[s.operands[j]] = si;
	}
	for (uint32_t si = 0; si < nst; si++)   /* (what the values computed again read: handed over) */
		for (int32_t i : again[si])
			for (uint32_t j = 0; j < p->steps[i].noperands; j++) { int32_t o = p->steps[i].operands[j]; if (!again[si].count(o) && last[o] < (int32_t)si) last[o] = (int32_t)si; }
	for (int32_t o : results) last[o] = (int32_t)nst;
	sets.assign(nst, {}); outs.assign(nst, {});
	for (uint32_t si = 0; si < nst; si++) {
		for (uint32_t i = 0; i < p->nsteps; i++) {
			const sk_step &s = p->steps[i];
			if ((step_stage[i] != (int32_t)si && !again[si].count((int32_t)i)) || s.kind != SK_STEP_OP || s.op == SKOP_CONSTANT || s.op == SKOP_RESULT) continue;
			sets[si].push_back((int32_t)i);
		}
		for (uint32_t i = 0; i < p->nsteps; i++) if (step_stage[i] == (int32_t)si && p->steps[i].op != SKOP_EXTERNAL && (last[i] > (int32_t)si || is_out[i])) outs[si].push_back((int32_t)i);
	}
}

/* the program of a stage (its op steps and the steps it hands on, stage_sets()), with the whole program's resolved policy and its parameters */
static void stage_program(PPlan *pl, const std::vector<int32_t> &set, const std::vector<int32_t> &outs, SubProg &sub, const char *device)
{
	const sk_program *p = pl->prog;
	build_sub(p, set, outs, sub);
	sub.p.matmul_precision = p->matmul_precision; sub.p.prefer = p->prefer; sub.p.deterministic = p->deterministic; sub.p.fused_kernels = p->fused_kernels;
	sub.p.device = interned(device);   /* (compiler round 1: claims may depend on the device) */
	for (int32_t ps_i : sub.param_src) {
		sub.params.push_back(pl->params.empty() ? nullptr : pl->params[ps_i]);
		sub.param_paths.push_back(pl->param_paths.empty() ? nullptr : pl->param_paths[ps_i]);
		sub.param_offsets.push_back(pl->param_offsets.empty() ? 0 : pl->param_offsets[ps_i]);
	}
}

thread_local int tl_making_placement = 0;   /* (compiler round 8) inside make_placement(): the plan of a run, whose stages may be measured (the cost model) */

/* (cleanup 6) the stage's program as its backend compiles it says which tables its device reads where they are in host memory (libskein's decision:
 * the ggml plugin had its own copy of the rule, and of the option that turned it off) */
static void give_mapped(Stage *st)
{
	st->sub.mapped = st->be && st->t ? mapped_params(&st->sub.p, st->sub.params.data(), backend_device(st->be, { std::string("device=\"") + st->t->device + "\"" })) : std::vector<uint8_t>();
	st->sub.p.param_mapped = st->sub.mapped.empty() ? nullptr : st->sub.mapped.data();
}

static std::string stage_key(const pl_target *t, const std::vector<int32_t> &set, const std::vector<int32_t> &outs)
{
	std::string k = t->name;
	k += '|';
	k.append((const char *)set.data(), set.size() * sizeof(int32_t));
	k += '|';
	k.append((const char *)outs.data(), outs.size() * sizeof(int32_t));
	return k;
}

/* the policy a stage's program is compiled and laid out under: the whole program's, resolved for the stage's device */
static void stage_policy(PPlan *pl, Stage *st)
{
	const sk_program *p = pl->prog;
	st->sub.p.matmul_precision = p->matmul_precision; st->sub.p.prefer = p->prefer; st->sub.p.deterministic = p->deterministic; st->sub.p.fused_kernels = p->fused_kernels;
	st->sub.p.device = interned(st->t->device);
	st->sub.p.numerics = numerics_for(p->numerics, p->prefer, st->be, st->t->device);
}

/* the options a stage is compiled with: the default backend's for its stages, the stage's backend's own, and the device */
static std::vector<std::string> stage_options(PPlan *pl, const Stage *st)
{
	std::vector<std::string> opts;
	if (st->be->name == pl->deflt) opts = pl->rest;
	if (pl->stage_opts.count(st->be->name)) for (const std::string &o : pl->stage_opts[st->be->name]) opts.push_back(o);
	opts.push_back(std::string("device=\"") + st->t->device + "\"");
	/* (compiler round 14) the stage's results that the run writes into the memory of one of the stage's inputs on its device (a state updated in
	 * place: an optimizer's weights and moments), as "<output>:<input>" of the stage's program. Its backend may lay the plan out with them
	 * bound, as the first run will bind them: AdamW's stage of Qwen3-0.6B was laid out 6 GB larger before its first run than it ever held */
	if (!pl->in_place_in.empty()) {
		std::string v;
		for (size_t k = 0; k < st->sub.out_slot.size(); k++) {
			auto it = pl->in_place_in.find(st->sub.out_slot[k]);
			if (it == pl->in_place_in.end() || (!it->second.second.empty() && it->second.second != st->t->device)) continue;   /* ("": host memory a report was given, cleanup) */
			for (size_t q = 0; q < st->sub.in_src.size(); q++) if (st->sub.in_src[q] == it->second.first) { v += (v.empty() ? "" : ",") + std::to_string(k) + ":" + std::to_string(q); break; }
		}
		if (!v.empty()) opts.push_back("in_place=\"" + v + "\"");
	}
	return opts;
}

static bool compiles_in_halves(const BackendRec *be) { return be->b.struct_size >= offsetof(sk_backend, compile_finish) + sizeof be->b.compile_finish && be->b.compile_begin && be->b.compile_finish && has_kinds(be); }

/* (compiler round 8, decision 45) a stage (st->t, st->be set) as its backend will be given it: its program, the named operations its backend does
 * not claim decomposed and the generated kernels formed, under the stage's policy. typ: the plan's typical sizes, for a program whose sizes are
 * not known yet (the stage is then for the fit check only: as_planned) */
static sk_status prepare_stage(PPlan *pl, Stage *st, const std::vector<int32_t> &set, const std::vector<int32_t> &outs, uint32_t si, const std::vector<int64_t> *typ, bool decompose = true)
{
	stage_program(pl, set, outs, st->sub, st->t->device);
	if (typ && (st->be->b.flags & SK_BACKEND_STATIC_SHAPES))   /* at the typical sizes, as decomp_costs() asks of the whole program */
		for (size_t k = 0; k < st->sub.steps.size(); k++) {
			sk_step &x = st->sub.steps[k];
			const int32_t src = st->sub.step_src[k];
			bool known = src >= 0 && x.ndim > 0 && x.ndim <= SK_MAX_NDIM, differs = false;
			for (int a = 0; known && a < x.ndim; a++) known = (*typ)[(size_t)src * SK_MAX_NDIM + a] >= 0;
			if (known) for (int a = 0; a < x.ndim; a++) { differs |= st->sub.dims[k][a] != (*typ)[(size_t)src * SK_MAX_NDIM + a]; st->sub.dims[k][a] = (*typ)[(size_t)src * SK_MAX_NDIM + a]; }
			st->as_planned |= differs; st->at_typical |= differs;
		}
	/* (compiler 4) the stage has every operation of the program, but for a lookup front's gathers on the host (host_take: by the graph's rule, the
	 * same in every plan of it): decompose_stage() then prepares it as the one-device compile */
	bool whole_prog = true;
	{
		const pl_plan_out &po = pl->fit_out ? *pl->fit_out : pl->out;
		std::vector<char> in(pl->prog->nsteps, 0);
		for (int32_t i : set) if (i >= 0 && (size_t)i < in.size()) in[(size_t)i] = 1;
		for (uint32_t i = 0; i < pl->prog->nsteps && whole_prog; i++) {
			const sk_step &x = pl->prog->steps[i];
			if (x.kind != SK_STEP_OP || x.op == SKOP_RESULT || in[i]) continue;
			const int32_t k = po.step_stage ? po.step_stage[i] : -1;
			if (k >= 0 && (uint32_t)k < po.n && !po.st[k].host_take) whole_prog = false;   /* (a step of no stage: a constant each stage makes its own) */
		}
	}
	if (decompose) if (sk_status r = decompose_stage(pl, st, si, typ, whole_prog)) return r;
	stage_policy(pl, st);
	return SK_OK;
}

sk_status build_stages(PPlan *pl)
{
	const sk_program *p = pl->prog;
	std::vector<std::unique_ptr<Stage>> stages;
	std::vector<int32_t> last;
	std::vector<std::vector<int32_t>> sets, outss;

	/* (compiler round 20) the stages are made first, all of them, and compiled after: a stage that would hand on a value it does not compute (its
	 * operations are none on its device: decompose_stage()'s alias) gives those steps to the stages that read them (PPlan::nostage), a result of the
	 * program that is such a step is the value it is (PPlan::out_alias), and a stage left with nothing to hand on is taken out of the plan; then the
	 * stages are made again. It was an error ("an output of stage N is not computed by it after the decompositions": Qwen4-35B-A3B over ggml-cuda
	 * and the reference backend, a quantised activation's two casts alone in a stage of the reference backend) */
	std::vector<std::unique_ptr<Stage>> pre;
	for (bool again = true; again;) {
		again = false;
		pre.clear();
		stage_sets(p, pl->out.step_stage, pl->out.n, sets, outss, last, pl);
		for (uint32_t si = 0; si < pl->out.n; ) {   /* stages with nothing to hand on (and no node that is run for what it does) */
			bool external = false;
			for (int32_t i : sets[si]) external |= p->steps[i].op == SKOP_EXTERNAL;
			if (!outss[si].empty() || external || pl->nostage.empty()) { si++; continue; }
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s computes nothing there: taken out of the plan\n", si, pl->out.st[si].dev ? pl->out.st[si].dev->name : "host");
			for (uint32_t q = 0; q < p->nsteps; q++) {
				if (pl->out.step_stage[q] == (int32_t)si) { pl->out.step_stage[q] = -1; if (p->steps[q].kind == SK_STEP_OP) pl->nostage.insert((int32_t)q); }
				else if (pl->out.step_stage[q] > (int32_t)si) pl->out.step_stage[q]--;
			}
			for (uint32_t j = si + 1; j < pl->out.n; j++) pl->out.st[j - 1] = pl->out.st[j];
			pl->out.n--;
			/* (cleanup 7) the stages it stood between, on one device: one stage (round 20's tanh | exp on ggml-cpu around the reference backend's
			 * cast pair). What the device holds is as the two counted it (their sum; the largest activations where its stages share their values'
			 * buffer), the weights both read counted twice (an upper bound); the merged program is laid out again (laid: no) */
			if (si > 0 && si < pl->out.n && pl->out.st[si - 1].dev == pl->out.st[si].dev && !pl->out.st[si - 1].host_take && !pl->out.st[si].host_take) {
				pl_stage &a = pl->out.st[si - 1];
				const pl_stage &b = pl->out.st[si];
				const bool sh = a.dev && a.dev->shares;
				if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stages %u and %u on %s are neighbours now: one stage\n", si - 1, si, a.dev ? a.dev->name : "host");
				a.last = b.last; a.last_step = b.last_step; a.nsteps += b.nsteps; a.nops += b.nops;
				a.weights += b.weights; a.state += b.state; a.pstate += b.pstate; a.reused += b.reused;
				a.acts = sh ? std::max(a.acts, b.acts) : a.acts + b.acts;
				a.acts_guess = sh ? std::max(a.acts_guess, b.acts_guess) : a.acts_guess + b.acts_guess;
				a.decomp = sh ? std::max(a.decomp, b.decomp) : a.decomp + b.decomp;
				a.live = std::max(a.live, b.live); a.exec = std::max(a.exec, b.exec); a.largest = std::max(a.largest, b.largest); a.named = std::max(a.named, b.named);
				a.workspace = std::max(a.workspace, b.workspace);
				a.cross_out = b.cross_out; a.time += b.time; a.measured = a.measured && b.measured; a.laid = false;
				for (uint32_t q = 0; q < p->nsteps; q++) if (pl->out.step_stage[q] >= (int32_t)si) pl->out.step_stage[q]--;
				for (uint32_t j = si + 1; j < pl->out.n; j++) pl->out.st[j - 1] = pl->out.st[j];
				pl->out.n--;
			}
			stage_sets(p, pl->out.step_stage, pl->out.n, sets, outss, last, pl);
		}
		for (uint32_t si = 0; si < pl->out.n && !again; si++) {
			std::unique_ptr<Stage> st(new Stage());
			const pl_stage &ps = pl->out.st[si];
			if (!ps.host_take) {
				st->t = ps.dev;
				st->be = (BackendRec *)st->t->user;
				if (!st->be) return pfail(SK_E_VALUE, "The simulated device '%s' cannot run a graph (it is for placement() only)", st->t->name);
				/* the named operations its backend does not claim: their decompositions, for this stage only, and its kernels (decision 45: the stage
				 * the fit check made and laid out, where it made this one) */
				auto it = pl->prepared.find(stage_key(st->t, sets[si], outss[si]));
				if (it != pl->prepared.end() && !it->second->as_planned) { st = std::move(it->second); pl->prepared.erase(it); }
				else if (sk_status dst = prepare_stage(pl, st.get(), sets[si], outss[si], si, nullptr)) {
					if (st->alias.empty()) return dst;
					clear_error();
					for (const Stage::Alias &a : st->alias) {
						bool result = false;
						for (uint32_t k = 0; k < p->noutputs; k++) result |= p->outputs[k] == a.out;
						for (const auto &oa : pl->out_alias) result |= oa.second.first == ALIAS_INPUT && oa.second.second == a.out;
						if (result) pl->out_alias[a.out] = { a.kind, a.src };
						else if (a.kind != ALIAS_INPUT) return pfail(SK_E_INTERNAL, "placement: an output of stage %u is not computed by it after the decompositions", si);
						if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: step %d of stage %u on %s is no computation there (%s %d as it is): given to its readers\n", a.out, si, st->t->name, a.kind == ALIAS_INPUT ? "step" : "captured tensor", a.src);
						pl->nostage.insert(a.out);
						pl->out.step_stage[a.out] = -1;
					}
					again = true;
				}
			}
			pre.push_back(std::move(st));
		}
	}
	for (uint32_t si = 0; si < pl->out.n; si++) {
		std::unique_ptr<Stage> st = std::move(pre[si]);
		pl_stage &ps = pl->out.st[si];
		const std::vector<int32_t> &set = sets[si], &outs = outss[si];

		st->t = ps.host_take ? pl->host.get() : ps.dev;
		st->host_take = ps.host_take;
		st->be = (BackendRec *)st->t->user;
		if (!st->be) return pfail(SK_E_VALUE, "The simulated device '%s' cannot run a graph (it is for placement() only)", st->t->name);
		if (getenv("SKEIN_PLACE_DEBUG")) {
			std::string d;
			for (size_t q = 0; q < set.size() && q < 12; q++) { const sk_step &x = p->steps[set[q]]; d += std::to_string(x.kind) + "/" + std::to_string(x.kind == SK_STEP_OP ? x.op : -1) + " "; }
			fprintf(stderr, "placement: build stage %u on %s: %zu steps (kind/op: %s), %zu outputs, host_take %d\n", si, st->t->name, set.size(), d.c_str(), outs.size(), (int)ps.host_take);
		}
		if (st->host_take) stage_program(pl, set, outs, st->sub, st->t->device);
		if (st->host_take) {   /* a gather in place: libskein copies the rows itself (run_host_take) */
			for (const sk_step &x : st->sub.steps) if (x.kind == SK_STEP_OP && x.op == SKOP_TAKE) {
				st->lk.emplace_back(new Stage::Lk());
				if (st->sub.steps[x.operands[0]].kind == SK_STEP_PARAM) st->lk.back()->param = st->sub.param_src[st->sub.steps[x.operands[0]].index];
			}
			stages.push_back(std::move(st));
			continue;
		}
		{
			/* (ternary round 8) the stage's weights: its own tensors (folded values, a decomposition's constants) held besides the program's
			 * params, less the params the folding replaced (read no more) */
			ps.weights = ps.weights + st->w_own > st->w_gone ? ps.weights + st->w_own - st->w_gone : 0;
		}
		/* compile: the default backend's options for its stages, and the device */
		std::vector<std::string> opts = stage_options(pl, st.get());
		std::vector<const char *> ov;
		for (const std::string &o : opts) ov.push_back(o.c_str());
		char why[300] = "";
		if (st->be->b.flags & SK_BACKEND_CONST_PARAMS) {   /* (before supports(): a captured tensor's values may decide, as when the placement asked) */
			st->sub.p.params = st->sub.params.data();
			st->sub.p.param_paths = st->sub.param_paths.data();
			st->sub.p.param_offsets = st->sub.param_offsets.data();
		}
		if (st->be->b.supports && !st->be->b.supports(st->be->b.state, &st->sub.p, why, sizeof why)) {
			/* (round 86) what the steps one by one were allowed, the stage as a whole is not (an integer sum of a value computed in the stage, which the
			 * step alone read as an input checked at run time): make_placement() places again without the stage's steps on that backend */
			pl->failed_stage = (int32_t)si; pl->refused_be = st->be; pl->refused_steps = set;
			return pfail(SK_E_VALUE, "Stage %u of the placement (on %s) cannot run there: %s", si, st->t->name, why[0] ? why : "the backend does not support it");
		}
		clear_error();
		auto tc = std::chrono::steady_clock::now();
		/* (decision 45) the stage the fit check began (its plan laid out, nothing on the device): finished; else compiled */
		if (!st->plan) give_mapped(st.get());
		sk_status cst = !typed_products_ok(st->be, &st->sub.p) ? last_status() : st->plan ? st->be->b.compile_finish(st->be->b.state, st->plan) : st->be->b.compile(st->be->b.state, &st->sub.p, ov.data(), ov.size(), &st->plan);
		st->compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
		st->sub.p.params = nullptr; st->sub.p.param_paths = nullptr; st->sub.p.param_offsets = nullptr;
		if (cst != SK_OK || !st->plan) {
			if (st->plan) { st->be->b.free_plan(st->be->b.state, st->plan); st->plan = nullptr; }
			pl->failed_stage = (int32_t)si;
			if (last_status() == SK_OK) fail(cst != SK_OK ? cst : SK_E_BACKEND, "Backend '%s' could not compile stage %u of the placement", st->be->name.c_str(), si);
			return last_status();
		}
		if (st->be->b.plan_memory) {   /* what the backend says the stage needs: a warning when it is more than the placement allowed */
			uint64_t need = 0;
			if (getenv("SKEIN_PLACE_DEBUG") && st->be->b.plan_memory(st->be->b.state, st->plan, &need) == SK_OK)
				fprintf(stderr, "placement: stage %u on %s compiled: %u steps, the backend needs %.2f GB, estimated weights %.2f + state %.2f + activations %.2f GB (live %.2f, exec %.2f, largest %.2f, param-sized %.2f, decompositions %.2f, %u operations)\n", si, st->t->name,
					st->sub.p.nsteps, need / 1e9, ps.weights / 1e9, ps.state / 1e9, ps.acts / 1e9, ps.live / 1e9, ps.exec / 1e9, ps.largest / 1e9, ps.named / 1e9, ps.decomp / 1e9, ps.nops);
			if (!pl->relaxed && st->be->b.plan_memory(st->be->b.state, st->plan, &need) == SK_OK && ps.usable && need > ps.usable + ps.reused)   /* (archs round 13: the weights held for another graph are in the backend's figure, and not in what the placement allows it) */
				phint(SK_HINT_WARNING, "Stage %u on %s needs %" PRIu64 " bytes by the backend's own estimate, more than the %" PRIu64 " the placement allows it", si, st->t->name, need, ps.usable + ps.reused);
		}
		stages.push_back(std::move(st));
	}
	if (!pl->stages.empty()) pl->retired.push_back(std::move(pl->stages));
	pl->stages = std::move(stages);
	pl->last_use = last;
	return SK_OK;
}

/* (widen round 13) plan_placement()'s fit check: per stage on a backend that answers step_workspace(), its own program laid out by the backend's
 * allocator, with the largest of its steps' scratch: that figure is the block's entry in pl->stage_extra, which the planner takes as the block's
 * working memory in place of its walk of the values. Round 12 had the allocator's figure only for a stage of the whole program: ggml's gallocr
 * fragments (Float16 experts gathered on ggml-cpu: 160 MB laid out where the walk of the values peaks at 128), and a stage of a split plan held
 * more than its estimate.
 * (compiler round 8, decision 45) The program laid out is the one that will be compiled: prepare_stage(), the decompositions made and the generated
 * kernels formed, kept for build_stages(), and every stage is laid out, a stage of the whole program too. Until then the dry run was of the
 * stage before fusion, the compiled plan another graph: a UNet's dry run said 97.5 MB where its plan held 90.2, and a card budget between the
 * two sent its convolutions to the CPU.
 * True: an entry is new or changed (the plan is made again) */
/* (decision 45) the weights a plan holds beyond those the placement counts for its stage: the tensors it makes of its own when it is made
 * (a mask, a table of positions, an optimizer's constants: 16 KB in a training step of qwen3_5-tiny, whose weights are state). They are
 * part of the stage's figure, so that weights + state + the figure is what the plan holds */
static uint64_t beyond_counted(uint64_t held, uint64_t counted) { return held > counted ? held - counted : 0; }

static uint64_t stage_dry_run(PPlan *pl, pl_target *t, const std::vector<int32_t> &set, const std::vector<int32_t> &outs, uint32_t si, const std::vector<int64_t> &dtyp, bool *at_typical, uint64_t counted)
{
	*at_typical = false;
	BackendRec *be = (BackendRec *)t->user;
	const std::string key = stage_key(t, set, outs);
	auto it = pl->prepared.find(key);
	/* a stage an estimate prepared with an assumed answer, asked about by the plan a run makes: prepared again, measuring. Its figure is not
	 * the compiled plan's (a training step of qwen3_5-tiny: 15,488 bytes under what the stage then held) */
	if (it != pl->prepared.end() && it->second->assumed && tl_making_placement) { pl->prepared.erase(it); it = pl->prepared.end(); }
	if (it == pl->prepared.end()) {
		if (pl->prepared.size() >= 32) pl->prepared.clear();   /* (candidates no plan kept) */
		std::unique_ptr<Stage> st(new Stage());
		st->t = t; st->be = be;
		/* a plan that is no run's (an estimate for a project's arrangement, made under its lock; placement()): the cost model's known answers,
		 * nothing measured; a stage with an answer assumed is not the one a run compiles */
		const bool known_only = !tl_making_placement;
		if (known_only) { tl_cost_known_only++; tl_cost_assumed = false; }
		sk_status pst = prepare_stage(pl, st.get(), set, outs, si, &dtyp);
		if (known_only) { tl_cost_known_only--; st->as_planned |= tl_cost_assumed; st->assumed = tl_cost_assumed; }
		if (pst != SK_OK) {   /* (what build_stages() will refuse, it reports: the stage as the plan has it) */
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s could not be prepared for its dry run (%s): laid out without its decompositions\n", si, t->name, last_error() && last_error()->message ? last_error()->message : "?");
			clear_error();
			st.reset(new Stage());
			st->t = t; st->be = be;
			prepare_stage(pl, st.get(), set, outs, si, &dtyp, false);
			st->as_planned = true;
		}
		it = pl->prepared.emplace(key, std::move(st)).first;
	}
	Stage *st = it->second.get();
	*at_typical = st->at_typical;
	if (st->dried) return st->dry ? st->dry + beyond_counted(st->dry_w, counted) : 0;
	st->dried = true;
	if (be->b.flags & SK_BACKEND_CONST_PARAMS) { st->sub.p.params = st->sub.params.data(); st->sub.p.param_paths = st->sub.param_paths.data(); st->sub.p.param_offsets = st->sub.param_offsets.data(); }
	/* the first half of its compile, where the backend has one: the plan made and laid out with the stage's options, no memory taken on the
	 * device. Its working memory is the plan's own figure (what measure_stages() reads of the finished plan). A check translation
	 * (step_workspace(), below) is another lowering: the ggml plugin makes none of its own CUDA operations in one and knows no option, and a
	 * VAE's dry run said 10.0 MiB where its plan held 9.0 */
	if (compiles_in_halves(be)) {
		std::vector<std::string> opts = stage_options(pl, st);
		std::vector<const char *> ov;
		for (const std::string &o : opts) ov.push_back(o.c_str());
		sk_plan_memory k;
		void *plan = nullptr;
		give_mapped(st);
		sk_status r = typed_products_ok(be, &st->sub.p) ? be->b.compile_begin(be->b.state, &st->sub.p, ov.data(), ov.size(), &plan) : last_status();
		if (r == SK_OK && plan && !plan_memory_of(be, plan, k)) r = SK_E_UNSUPPORTED;
		st->sub.p.params = nullptr; st->sub.p.param_paths = nullptr; st->sub.p.param_offsets = nullptr;
		if (r == SK_OK && plan) {
			if (st->as_planned) be->b.free_plan(be->b.state, plan);   /* (not the stage a run compiles: its figure only) */
			else st->plan = plan;
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s: its plan (%u steps) begun and laid out: working memory %" PRIu64 " bytes, weights %" PRIu64 " (%" PRIu64 " counted)\n", si, t->name, st->sub.p.nsteps, (uint64_t)k.working, (uint64_t)k.weights, counted);
			st->dry_w = k.weights;
			st->dry = k.working ? k.working : 1;   /* (a plan of no working memory is a figure too) */
			return st->dry + beyond_counted(st->dry_w, counted);
		}
		if (plan) be->b.free_plan(be->b.state, plan);
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s: its plan could not be begun (%s): a check translation's layout\n", si, t->name, last_error() && last_error()->message ? last_error()->message : "?");
		clear_error();
		if (be->b.flags & SK_BACKEND_CONST_PARAMS) { st->sub.p.params = st->sub.params.data(); st->sub.p.param_paths = st->sub.param_paths.data(); st->sub.p.param_offsets = st->sub.param_offsets.data(); }
	}
	if (!(be->b.struct_size >= offsetof(sk_backend, step_workspace) + sizeof be->b.step_workspace && be->b.step_workspace)) { st->sub.p.params = nullptr; st->sub.p.param_paths = nullptr; st->sub.p.param_offsets = nullptr; return 0; }
	std::vector<uint64_t> one(st->sub.p.nsteps), sc(st->sub.p.nsteps, 0);
	uint64_t gb = 0, ms = 0;
	give_mapped(st);
	sk_status r = be->b.step_workspace(be->b.state, &st->sub.p, t->device, one.data(), sc.data(), &gb, nullptr);
	st->sub.p.params = nullptr; st->sub.p.param_paths = nullptr; st->sub.p.param_offsets = nullptr;
	if (r != SK_OK || !gb) { clear_error(); return 0; }
	for (uint64_t v : sc) if (v > ms) ms = v;
	if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s: its program as it will be compiled (%u steps) laid out in %" PRIu64 " bytes (+ %" PRIu64 " scratch)\n", si, t->name, st->sub.p.nsteps, gb, ms);
	return st->dry = gb + ms;
}

static bool stage_fit(PPlan *pl, const AllowCtx &ac, const pl_plan_out &out, const std::vector<int64_t> &dtyp, const std::vector<uint64_t> &caps)
{
	const sk_program *p = pl->prog;
	std::vector<int32_t> last;
	std::vector<std::vector<int32_t>> sets, outs;
	bool raised = false;
	auto lays_out = [](const BackendRec *be) { return be && (compiles_in_halves(be) || (be->b.struct_size >= offsetof(sk_backend, step_workspace) + sizeof be->b.step_workspace && be->b.step_workspace)); };
	/* the block [first, last] on device d: its entry, from its dry run; true: new or changed */
	auto entry = [&](uint32_t d, uint32_t first, uint32_t last_step, uint64_t bytes, bool at_least) {
		pl_stage_extra *e = nullptr;
		for (pl_stage_extra &x : pl->stage_extra) if (!x.measured && x.dev == d && x.first == first && x.last == last_step) e = &x;
		if (!bytes || (e && e->bytes == bytes)) return false;   /* (this plan already has it) */
		if (!e) { pl->stage_extra.push_back({ d, first, last_step, 0, false, at_least }); e = &pl->stage_extra.back(); }
		e->bytes = bytes;
		return true;
	};
	bool typ = false;
	auto known = [&](uint32_t d, uint32_t first, uint32_t last_step, bool measured_only) {
		for (const pl_stage_extra &x : pl->stage_extra) if ((x.measured || !measured_only) && x.dev == d && x.first == first && x.last == last_step) return true;
		return false;
	};

	stage_sets(p, out.step_stage, out.n, sets, outs, last);
	struct FitOut { PPlan *pl; FitOut(PPlan *p, const pl_plan_out *o) : pl(p) { pl->fit_out = o; } ~FitOut() { pl->fit_out = nullptr; } } fit_out(pl, &out);
	uint32_t placed = 0;
	for (uint32_t si = 0; si < out.n; si++) {
		const pl_stage &ps = out.st[si];
		if (ps.host_take || !ps.dev) continue;
		placed++;
		BackendRec *be = (BackendRec *)ps.dev->user;
		uint32_t d = 0;
		while (d < ac.devs.size() && ac.devs[d] != ps.dev) d++;
		if (d == ac.devs.size() || !lays_out(be)) continue;
		if (known(d, ps.first, ps.last_step, true)) continue;   /* (memory round) a stage a run measured keeps its measure */
		const uint64_t bytes = stage_dry_run(pl, ps.dev, sets[si], outs[si], si, dtyp, &typ, ps.weights);
		if (getenv("SKEIN_PLACE_DEBUG") && bytes) fprintf(stderr, "placement: stage %u on %s: laid out in %" PRIu64 " bytes%s, the walk's estimate %" PRIu64 "\n", si, ps.dev->name, bytes, typ ? " at its typical sizes (a lower bound)" : "", ps.acts);
		raised |= entry(d, ps.first, ps.last_step, bytes, typ);
	}
	/* (decision 45) the whole program on each device the plan did not give all of it: laid out there as it would be compiled. The planner's
	 * figure for that block is its walk of the values bounded by a check translation of the operations (graph_bytes, decomp_costs()): the cheap
	 * first filter, and one that cut or moved a model that fits (a UNet whose plan holds 90.2 MB against 97.5 by the filter: its convolutions
	 * on the CPU; a graph of 3 MB of working memory run on the CPU under a budget 4 MB above what its plan holds on the card). Asked only of a
	 * device the planner estimates faster for the whole program than the plan it made (pl_plan_out.alone_s: only its memory kept it out; a
	 * model that fits its GPU is not laid out on the CPU listed beside it), not of one whose cap the program's weights alone exceed, nor of
	 * one a check says cannot run it all (graph_bytes 0) */
	std::vector<int32_t> one_stage(p->nsteps, -1), last1;
	std::vector<std::vector<int32_t>> set1, out1;
	bool any = false;
	const pl_target *only = nullptr;   /* (the device that has the whole program in this plan) */
	for (uint32_t si = 0; si < out.n; si++) if (!out.st[si].host_take && out.st[si].dev) only = placed == 1 ? out.st[si].dev : nullptr;
	for (uint32_t i = 0; i < p->nsteps; i++) if (out.step_stage[i] >= 0) { one_stage[i] = 0; any = true; }
	if (any) stage_sets(p, one_stage.data(), 1, set1, out1, last1);
	uint64_t weights = 0, counted_all = 0;   /* (counted_all: the weights this plan counts, over its stages) */
	for (const DLManagedTensorVersioned *t : pl->params) weights += dl_bytes(t);
	for (uint32_t si = 0; si < out.n; si++) counted_all += out.st[si].weights;
	for (uint32_t d = 0; any && out.n && !set1[0].empty() && d < ac.devs.size(); d++) {
		BackendRec *be = (BackendRec *)ac.devs[d]->user;
		const uint32_t first = out.st[0].first, last_step = out.st[out.n - 1].last_step;   /* (the planner's block of every operation) */
		/* (round 9) a device whose compile is in halves is asked whatever its check said: the figure is its own plan's (stage_dry_run
		 * begins the compile; a program it cannot compile gives 0 and nothing changes). The check says 0 for a program with a
		 * loop it decomposes (a checkpointed training step's scan), and that kept the whole step from ever being laid out on the
		 * card: with the CPU listed beside it, the embedding's AdamW ran there (qwen3-0.6b, 2048 tokens: 4.9 s a step measured
		 * against 0.47 s for the card alone) */
		if (ac.devs[d] == only || !lays_out(be) || known(d, first, last_step, false) || d >= pl->dc_graph.size() || (!pl->dc_graph[d] && !compiles_in_halves(be))) continue;
		if (d < caps.size() && caps[d] && weights > caps[d]) continue;
		if (d >= 32 || !(out.alone_s[d] > 0) || out.alone_s[d] >= out.time_s) continue;   /* (no faster there than the plan made: its memory did not keep it out) */
		const uint64_t bytes = stage_dry_run(pl, ac.devs[d], set1[0], out1[0], 0, dtyp, &typ, counted_all);
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: the whole program on %s: laid out in %" PRIu64 " bytes as it would be compiled, %" PRIu64 " in a check of its operations\n", ac.devs[d]->name, bytes, pl->dc_graph[d]);
		raised |= entry(d, first, last_step, bytes, typ);
	}
	return raised;
}

/* ---- what a backend keeps for itself, learned: <cache dir>/placement-learned.json {"<program hash>|<target>": bytes} ---- */


std::string learned_dir() { return tl_cache_dir.empty() ? std::string(host_api.cache_dir()) : tl_cache_dir; }
std::string learned_path() { return learned_dir() + "/placement-learned.json"; }

skj *learned_doc()
{
	FILE *f = fopen(learned_path().c_str(), "rb");
	if (!f) return nullptr;
	std::string buf;
	char chunk[8192];
	size_t n;
	while ((n = fread(chunk, 1, sizeof chunk, f)) > 0 && buf.size() < (1u << 20)) buf.append(chunk, n);
	fclose(f);
	skj *d = skj_parse(buf.c_str());
	if (d && d->kind != SKJ_OBJ) { skj_free(d); d = nullptr; }
	return d;
}

uint64_t learned_load(const std::string &key)
{
	skj *d = learned_doc();
	const skj *v = d ? skj_get(d, key.c_str()) : nullptr;
	uint64_t r = v && v->kind == SKJ_NUM && v->num > 0 ? (uint64_t)v->num : 0;
	skj_free(d);
	return r;
}

void learned_store(const std::string &key, uint64_t bytes)
{
	skj *d = learned_doc();
	std::string out = "{";
	bool first = true;
	for (const skj *e = d ? d->child : nullptr; e; e = e->next) {
		if (!e->key || key == e->key || e->kind != SKJ_NUM) continue;
		char b[64];
		snprintf(b, sizeof b, "%.0f", e->num);
		out += (first ? "\n\"" : ",\n\"") + std::string(e->key) + "\": " + b;
		first = false;
	}
	skj_free(d);
	char b[64];
	snprintf(b, sizeof b, "%" PRIu64, bytes);
	out += (first ? "\n\"" : ",\n\"") + key + "\": " + b + "\n}\n";
	std::string dir = learned_dir(), tmp = learned_path() + ".tmp" + std::to_string(getpid());
	mkdir(dir.c_str(), 0777);
	FILE *f = fopen(tmp.c_str(), "wb");
	if (!f) return;
	bool ok = fwrite(out.data(), 1, out.size(), f) == out.size();
	if (fclose(f) != 0 || !ok || rename(tmp.c_str(), learned_path().c_str()) != 0) unlink(tmp.c_str());
}

/* the time of the best of `reps` runs of a program of two inputs [n] or [n, n] and one operation on target t (its backend, its device), in seconds;
 * 0 when it cannot run there */
/* (compiler 4) the placement's test hooks for its backends (options whose key ends in _delay_us: the ggml plugin's add_delay_us), given to the
 * probes' plans too: probe_target() sets them from the placement's options */
static thread_local std::vector<std::string> tl_probe_hooks;
static double probe_op(pl_target *t, int op, sk_dtype dt, int64_t n, bool square, int reps)
{
	BackendRec *be = (BackendRec *)t->user;
	int64_t dims[2] = { n, n };
	int32_t ops[2] = { 0, 1 }, outs[1] = { 2 };
	sk_step st[3];
	sk_program prog{};
	sk_dtype_info di;
	if (!be || sk_dtype_describe(dt, &di) != SK_OK) return 0;
	memset(st, 0, sizeof st);
	for (int k = 0; k < 3; k++) { st[k].dtype = dt; st[k].ndim = square ? 2 : 1; st[k].dims = dims; }
	for (int k = 0; k < 2; k++) { st[k].kind = SK_STEP_INPUT; st[k].op = SKOP_INPUT; st[k].op_name = "input"; st[k].index = k; }
	st[2].kind = SK_STEP_OP; st[2].op = op; st[2].op_name = op == SKOP_MATMUL ? "matmul" : "add"; st[2].operands = ops; st[2].noperands = 2;
	prog.nsteps = 3; prog.steps = st; prog.ninputs = 2; prog.noutputs = 1; prog.outputs = outs;
	prog.matmul_precision = SK_MATMUL_PRECISION_DEFAULT; prog.prefer = SK_PREFER_DEFAULT;
	std::string dopt = std::string("device=\"") + t->device + "\"";
	std::vector<const char *> ov{ dopt.c_str() };
	for (const std::string &h : tl_probe_hooks) ov.push_back(h.c_str());
	void *plan = nullptr;
	char why[200];
	if (be->b.supports && !be->b.supports(be->b.state, &prog, why, sizeof why)) return 0;
	if (be->b.compile(be->b.state, &prog, ov.data(), ov.size(), &plan) != SK_OK || !plan) { clear_error(); return 0; }
	size_t elems = (size_t)(square ? n * n : n);
	std::vector<uint8_t> host(elems * di.size, 0);
	int64_t shape[2] = { n, n };
	DLManagedTensorVersioned h{};
	h.dl_tensor.data = host.data(); h.dl_tensor.device = { kDLCPU, 0 }; h.dl_tensor.ndim = square ? 2 : 1; h.dl_tensor.shape = shape;
	sk_dtype_to_dlpack(dt, &h.dl_tensor.dtype);
	DLManagedTensorVersioned *a = nullptr, *b = nullptr;
	double best = 0;
	if (sk_transfer(nullptr, &h, t->device, &a) == SK_OK && sk_transfer(nullptr, &h, t->device, &b) == SK_OK) {
		const DLManagedTensorVersioned *ins[2] = { a, b };
		for (int r = 0; r <= reps; r++) {   /* (the first run: warm-up) */
			DLManagedTensorVersioned *out[1] = { nullptr };
			auto t0 = std::chrono::steady_clock::now();
			sk_status rs = be->b.run(be->b.state, plan, nullptr, ins, nullptr, out);
			double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			if (out[0] && out[0]->deleter) out[0]->deleter(out[0]);
			if (rs != SK_OK) { best = 0; break; }
			if (r > 0 && (best == 0 || s < best)) best = s;
		}
	}
	clear_error();
	if (a && a->deleter) a->deleter(a);
	if (b && b->deleter) b->deleter(b);
	be->b.free_plan(be->b.state, plan);
	return best;
}

/* (archs round 13) the time of a row times a weight matrix as a model holds it ([out, in], used transposed: a permute that is a view), Float32, on target t,
 * in seconds: a decode step's products read their weights at this rate, not at the rate of an addition. 0 when it cannot run there */
static double probe_rowproduct(pl_target *t, int64_t n, int reps)
{
	BackendRec *be = (BackendRec *)t->user;
	int64_t dx[2] = { 1, n }, dw[2] = { n, n }, dy[2] = { 1, n };
	int64_t perm[2] = { 1, 0 };
	int32_t o2[1] = { 1 }, o3[2] = { 0, 2 }, outs[1] = { 3 };
	sk_step st[4];
	sk_program prog{};
	if (!be) return 0;
	memset(st, 0, sizeof st);
	for (int k = 0; k < 4; k++) { st[k].dtype = SK_FLOAT32; st[k].ndim = 2; }
	st[0].dims = dx; st[1].dims = dw; st[2].dims = dw; st[3].dims = dy;
	for (int k = 0; k < 2; k++) { st[k].kind = SK_STEP_INPUT; st[k].op = SKOP_INPUT; st[k].op_name = "input"; st[k].index = k; }
	st[2].kind = SK_STEP_OP; st[2].op = SKOP_PERMUTE_DIMS; st[2].op_name = "permute_dims"; st[2].operands = o2; st[2].noperands = 1; st[2].iv = perm; st[2].niv = 2;
	st[3].kind = SK_STEP_OP; st[3].op = SKOP_MATMUL; st[3].op_name = "matmul"; st[3].operands = o3; st[3].noperands = 2;
	prog.nsteps = 4; prog.steps = st; prog.ninputs = 2; prog.noutputs = 1; prog.outputs = outs;
	prog.matmul_precision = SK_MATMUL_PRECISION_DEFAULT; prog.prefer = SK_PREFER_DEFAULT;
	std::string dopt = std::string("device=\"") + t->device + "\"";
	std::vector<const char *> ov{ dopt.c_str() };
	for (const std::string &h : tl_probe_hooks) ov.push_back(h.c_str());
	void *plan = nullptr;
	char why[200];
	if (be->b.supports && !be->b.supports(be->b.state, &prog, why, sizeof why)) return 0;
	if (be->b.compile(be->b.state, &prog, ov.data(), ov.size(), &plan) != SK_OK || !plan) { clear_error(); return 0; }
	std::vector<float> hx((size_t)n, 1.0f), hw((size_t)n * (size_t)n, 1.0f);
	DLManagedTensorVersioned x{}, w{};
	x.dl_tensor.data = hx.data(); x.dl_tensor.device = { kDLCPU, 0 }; x.dl_tensor.ndim = 2; x.dl_tensor.shape = dx;
	w.dl_tensor.data = hw.data(); w.dl_tensor.device = { kDLCPU, 0 }; w.dl_tensor.ndim = 2; w.dl_tensor.shape = dw;
	sk_dtype_to_dlpack(SK_FLOAT32, &x.dl_tensor.dtype); sk_dtype_to_dlpack(SK_FLOAT32, &w.dl_tensor.dtype);
	DLManagedTensorVersioned *a = nullptr, *b = nullptr;
	double best = 0;
	if (sk_transfer(nullptr, &x, t->device, &a) == SK_OK && sk_transfer(nullptr, &w, t->device, &b) == SK_OK) {
		const DLManagedTensorVersioned *ins[2] = { a, b };
		for (int r = 0; r <= reps; r++) {
			DLManagedTensorVersioned *out[1] = { nullptr };
			auto t0 = std::chrono::steady_clock::now();
			sk_status rs = be->b.run(be->b.state, plan, nullptr, ins, nullptr, out);
			double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			if (out[0] && out[0]->deleter) out[0]->deleter(out[0]);
			if (rs != SK_OK) { best = 0; break; }
			if (r > 0 && (best == 0 || s < best)) best = s;
		}
	}
	clear_error();
	if (a && a->deleter) a->deleter(a);
	if (b && b->deleter) b->deleter(b);
	be->b.free_plan(be->b.state, plan);
	return best;
}

/* a target's speeds, the first time a placement uses it without a profile entry: memory bandwidth (an addition of two large vectors),
 * Float32 and Float16 products, the cost of one run (an addition of one element), and for a GPU the host link (probe_link). Remembered in the
 * cache directory per device identity (device_identity()); bin/skein-profile measures more (per-operation bandwidths, latencies) */
void probe_target(void *ctx, pl_target *t)
{
	t->probed = true;
	tl_probe_hooks.clear();
	if (const AllowCtx *ac = (const AllowCtx *)ctx; ac && ac->pl)
	{
		auto take = [](const std::vector<std::string> &os) { for (const std::string &o : os) { const size_t e = o.find('='); if (e != std::string::npos && e >= 9 && !o.compare(e - 9, 9, "_delay_us")) tl_probe_hooks.push_back(o); } };
		take(ac->pl->rest);   /* (and the stage options of the target's backend: stage_options {"ggml": {...}}) */
		auto it = ac->pl->stage_opts.find(t->backend);
		if (it != ac->pl->stage_opts.end()) take(it->second);
	}
	std::string k = "speed|" + device_identity(t->name, t->phys, local_host(t), t->mem_total) + "|";
	uint64_t bw = learned_load(k + "bw"), f32 = learned_load(k + "f32"), f16 = learned_load(k + "f16"), ovh = learned_load(k + "run_ns"), hop = learned_load(k + "hop_ns"), mv = learned_load(k + "rowmv");
	bool gpu = !t->unified && !t->host && t->kind != PL_CPU;
	/* (compiler round 11) the link is remembered per direction, under the revision of the backend's copy path (sk_backend.transfer_revision):
	 * a rate measured with another path is not read. ggml's read to the host went from 1.2 to 6.3 GB/s, and the one number remembered
	 * before (link_mbps, the two directions' harmonic mean) made every hand-over look 2.5 times slower than it had become. A backend
	 * without a revision keeps the old key */
	const BackendRec *lbe = t->simulated ? nullptr : (const BackendRec *)t->user;
	const uint32_t lrev = lbe && lbe->b.struct_size >= offsetof(sk_backend, transfer_revision) + sizeof lbe->b.transfer_revision ? lbe->b.transfer_revision : 0;
	const std::string kup = k + "link_up_mbps@" + std::to_string(lrev) + "p" + std::to_string(SK_LINK_PROBE), kdown = k + "link_down_mbps@" + std::to_string(lrev) + "p" + std::to_string(SK_LINK_PROBE);   /* (and of the probe's: round 13) */
	uint64_t lup = lrev ? learned_load(kup) : 0, ldown = lrev ? learned_load(kdown) : 0;
	uint64_t link = lrev ? (lup > 1 && ldown > 1 ? (uint64_t)(2.0 / (1.0 / (double)lup + 1.0 / (double)ldown)) : 0) : learned_load(k + "link_mbps");
	auto link_store = [&] {
		if (!(t->link_gbps > 0)) return;
		if (lrev) { learned_store(kup, std::max<uint64_t>(2, (uint64_t)(t->link_up_gbps * 1e3))); learned_store(kdown, std::max<uint64_t>(2, (uint64_t)(t->link_down_gbps * 1e3))); }
		else learned_store(k + "link_mbps", (uint64_t)(t->link_gbps * 1e3));
		learned_store(k + "hop_ns", t->probe_hop_s > 0 ? (uint64_t)(t->probe_hop_s * 1e9) : 1);
	};
	/* (cleanup 9 fix) load only ever adds time: a remembered speed is the best of its samples, not the one it was first measured at. Each process
	 * takes a fresh sample of a target's run cost (one-element additions, the best of 20: cheap on every backend) and keeps the smaller of the two;
	 * a fresh cost under half the remembered one says the remembered speeds were measured on a busy machine, and they are measured again, each
	 * figure the better of the two. Before, the first measure was kept for good: ggml-cpu's run cost learned under a gate's load (6.7 ms, 0.1 ms
	 * idle) made a one-token step cheaper on reference:cpu for every later process (the Generator's sizing fell to its floor of 64 tokens) */
	static std::set<std::string> run_seen;   /* (once a process) */
	bool again = false;
	const uint64_t was_bw = bw, was_f32 = f32, was_f16 = f16, was_mv = mv;
	if (bw && !t->simulated && run_seen.insert(k).second) {
		const double s = probe_op(t, SKOP_ADD, SK_FLOAT32, 1, false, 20);
		const uint64_t fresh = s > 0 ? std::max<uint64_t>(1, (uint64_t)(s * 1e9)) : 0;
		if (fresh && ovh > 1 && 2 * fresh < ovh) again = true;
		else if (fresh && fresh < ovh) { ovh = fresh; learned_store(k + "run_ns", ovh); }
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s: a run %.0f us now, %.0f us remembered%s\n", t->name, fresh / 1e3, ovh / 1e3, again ? ": measured again" : "");
	}
	if (!bw || again) {
		const int64_t nb = gpu ? (int64_t)16 << 20 : (int64_t)4 << 20, nm = gpu ? 2048 : 512;
		double s;
		if ((s = probe_op(t, SKOP_ADD, SK_FLOAT32, 1, false, 20)) > 0) ovh = again ? std::min<uint64_t>(ovh, (uint64_t)(s * 1e9)) : (uint64_t)(s * 1e9);
		/* (compiler 4) the best of 10 runs, not of 3: on a card another process shares (black's chess training) the best of 3 came to 42 to 75 GB/s
		 * against 1011, a step estimated 0.24 s against 0.047 s, and a placement moved two AdamW stages to the CPU */
		if ((s = probe_op(t, SKOP_ADD, SK_FLOAT32, nb, false, 10)) > 0) bw = std::max<uint64_t>(again ? was_bw : 0, (uint64_t)(3.0 * 4.0 * (double)nb / s));
		if ((s = probe_op(t, SKOP_MATMUL, SK_FLOAT32, nm, true, 3)) > 0) f32 = std::max<uint64_t>(again ? was_f32 : 0, (uint64_t)(2.0 * (double)nm * nm * nm / s));
		if ((s = probe_op(t, SKOP_MATMUL, SK_FLOAT16, nm, true, 3)) > 0) f16 = std::max<uint64_t>(again ? was_f16 : 0, (uint64_t)(2.0 * (double)nm * nm * nm / s));
		if (again) mv = 0;   /* (measured again below, the better of the two kept) */
		bool linked = false;   /* (the link measured here: a link remembered is kept when the rest is measured again) */
		if (gpu && (!again || link <= 1)) {
			probe_link(ctx, t);
			link = (uint64_t)(t->link_gbps * 1e3); hop = (uint64_t)(t->probe_hop_s * 1e9);
			linked = true;
		} else if (gpu) { t->link_gbps = link / 1e3; t->link_up_gbps = lup / 1e3; t->link_down_gbps = ldown / 1e3; t->probe_hop_s = hop > 1 ? hop / 1e9 : 0; }
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: measured %s: %.0f GB/s, Float32 products %.0f Gop/s, Float16 %.0f Gop/s, a run %.0f us, link %.1f GB/s\n", t->name, bw / 1e9, f32 / 1e9, f16 / 1e9, ovh / 1e3, link / 1e3);
		if (bw) { learned_store(k + "bw", bw); learned_store(k + "f32", f32 ? f32 : 1); learned_store(k + "f16", f16 ? f16 : 1); learned_store(k + "run_ns", ovh ? ovh : 1); }
		if (gpu && link && linked) link_store();
	} else if (gpu && link > 1) { t->link_gbps = link / 1e3; t->link_up_gbps = lup / 1e3; t->link_down_gbps = ldown / 1e3; t->probe_hop_s = hop > 1 ? hop / 1e9 : 0; }
	else if (gpu && !link) { probe_link(ctx, t); link_store(); }   /* (the rest remembered, the link not, or under another revision: measured and kept) */
	static std::map<std::string, uint64_t> mv_seen;   /* (once a process, failures too: a profile that is not kept (SKEIN_PROFILE=none) measured it again for every project; the reference backend runs a 4096-square product in seconds) */
	if (again) mv_seen.erase(k);
	if (!mv) { auto it = mv_seen.find(k); if (it != mv_seen.end()) mv = it->second; }
	if (!mv && !t->simulated && bw > 0 && !mv_seen.count(k)) {   /* (archs round 13) a product of a matrix by a vector reads the matrix once: the rate of the products of a decode step, apart from an addition's */
		const int64_t nv = gpu ? 8192 : 4096;
		double s = probe_rowproduct(t, nv, 5);
		if (s > 0) { mv = std::max<uint64_t>(was_mv, (uint64_t)(4.0 * (double)nv * (double)nv / s)); learned_store(k + "rowmv", mv); }
		mv_seen[k] = mv;
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: measured %s: a matrix times a vector reads %.1f GB/s\n", t->name, mv / 1e9);
	}
	/* (compiler 4) thin evidence: an addition's bandwidth far below what a matrix times a vector reads on the same device (both read its memory) was
	 * measured while another process used the card: black's chess training, 42 to 75 GB/s against the product's 1449 (1011 when quiet). Measured
	 * again, the better kept; still that far below, not remembered, so that the next process measures it again */
	if (gpu && !t->simulated && bw > 0 && mv > 4 * bw) {
		const int64_t nb = (int64_t)16 << 20;
		const double s = probe_op(t, SKOP_ADD, SK_FLOAT32, nb, false, 10);
		if (s > 0) bw = std::max<uint64_t>(bw, (uint64_t)(3.0 * 4.0 * (double)nb / s));
		learned_store(k + "bw", mv > 4 * bw ? 0 : bw);
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s: an addition's %.0f GB/s against a product's %.0f: measured again%s\n", t->name, bw / 1e9, mv / 1e9, mv > 4 * bw ? ", not remembered" : "");
	}
	t->probe_mv = (double)mv;
	t->probe_bw = (double)bw;
	t->probe_tput[0] = f32 > 1 ? (double)f32 : 0;
	t->probe_tput[1] = f16 > 1 ? (double)f16 : 0;
	t->probe_ovh = ovh > 1 ? ovh / 1e9 : 0;
}


/* (memory round) temporary memory MEASURED: what each compiled stage's backend holds besides the weights (its graph's values as its allocator laid them out, its
 * kernels' scratch, its small inputs: sk_plan_memory.working: what its allocator reports, the same in every process, not what the device's pools grew by). It is kept
 * per target, stage and size bucket, and a plan made again at that size counts it in place of the guess; this plan's own figures are the measured ones from here on (the
 * guess stays in acts_guess, for the report). Done after the compile and again after the first run: a backend lays a graph out again for the destinations of the first
 * run's results (ggml: 1793 MiB at the compile, 868 MiB after the first run of a training step) */
static void measure_stages(PPlan *pl, bool after_run)
{
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: measuring %u stages (%zu compiled)%s\n", pl->out.n, pl->stages.size(), after_run ? " after the first run" : "");
	for (uint32_t i = 0; i < pl->out.n && i < pl->stages.size(); i++) {
		Stage *sg = pl->stages[i].get();
		pl_stage &ps = pl->out.st[i];
		sk_plan_memory k;
		if (ps.host_take || !sg->plan || (ps.measured && !after_run) || !plan_memory_of(sg->be, sg->plan, k)) continue;
		k.working += beyond_counted(k.weights, ps.weights);
		pl->measured[std::string(ps.dev->name) + "|" + std::to_string(ps.first) + "|" + std::to_string(ps.last_step) + "|" + std::to_string(extent_bucket(pl->planned_extent))] = k.working;
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s measured%s: working %.1f MB (guess %.1f MB)\n", i, ps.dev->name, after_run ? " after its first run" : " at its compile", k.working / 1048576.0, ps.acts / 1048576.0);
		if (!ps.measured) {
			ps.acts_guess = ps.acts;
			if (ps.laid) pl->laid[std::string(ps.dev->name) + "|" + std::to_string(ps.first) + "|" + std::to_string(ps.last_step) + "|" + std::to_string(extent_bucket(pl->planned_extent))] = ps.acts;
		}
		ps.measured = true;
		ps.acts = k.working;
	}
	/* (compiler 4) a stage's workspace as its device holds it now (the device's fixed part, its temporaries, the placement's correction: place.c's
	 * device_reserve()): at the placement the temporaries were what the device knew before the stages compiled (none, in a new process), and the
	 * next placement on that device counted those the runs grew it by. Trainer's "checkpointed step with the CPU listed" sized a budget from the
	 * first and was refused by the second's figure: 784 against 862 MB on black */
	for (uint32_t i = 0; i < pl->out.n; i++) {
		pl_stage &ps = pl->out.st[i];
		if (ps.host_take || !ps.dev || !ps.dev->user || ps.dev->simulated) continue;
		const DeviceRoom r = device_room((const BackendRec *)ps.dev->user, ps.dev->device, false);
		ps.workspace = r.fixed + r.temporaries + ps.dev->plan_extra;
	}
}

/* (memory limits are guidance) after a run: a device with a cap (a user's, a project's budget) that the stages on it hold more than between runs (their weights, the
 * state that stays, and the backend's working memory it keeps allocated: ggml's one graph buffer per device) is let go of that working memory, so that it does not
 * stay over the cap; the next run allocates it again. A cap that even the weights and state exceed is refused when planned, not here.
 * (compiler 4) Only a cap: the host's (the process's memory limit) or one given for the device. A device without one was planned in what it had free then, which
 * did not count what the caller held there already (a Trainer's weights and moments, written in place: they are the stage's state): its stages held more than
 * that figure while within the device, and the graph buffer of Qwen3-0.6B's training step (8.5 GB) was given back after every run, made again at the next (203
 * ms a step on the 3090) at other addresses, so that its CUDA graph was never replayed */
static void release_over_cap(PPlan *pl)
{
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	auto cap_of = [&](const pl_target *t) -> uint64_t {
		uint64_t c = 0;
		for (size_t i = 0; i < pl->targets.size() && i < pl->caps.size(); i++) if (pl->targets[i].get() == t) c = pl->caps[i];
		if (local_host(t)) { const uint64_t h = host_memory_cap(); if (h != UINT64_MAX && (!c || h < c)) c = h; }
		return c;
	};
	std::map<const pl_target *, uint64_t> held;
	for (uint32_t i = 0; i < pl->out.n && i < pl->stages.size(); i++) {
		Stage *sg = pl->stages[i].get();
		const pl_stage &ps = pl->out.st[i];
		sk_plan_memory k;
		if (ps.host_take || !sg->plan || ps.usable == UINT64_MAX || !ps.usable || !plan_memory_of(sg->be, sg->plan, k)) continue;
		held[ps.dev] += k.weights + ps.pstate + k.working;
		for (const auto *kept : { &sg->keep_in, &sg->keep_out })   /* (compiler round 17) and the stage's own copies of what it takes from and hands to other stages, in its device's memory */
			for (const DLManagedTensorVersioned *t : *kept) if (t && !device_is_host(t->dl_tensor.device)) held[ps.dev] += dl_bytes(t);
	}
	for (uint32_t i = 0; i < pl->out.n && i < pl->stages.size(); i++) {
		Stage *sg = pl->stages[i].get();
		const pl_stage &ps = pl->out.st[i];
		auto h = held.find(ps.dev);
		const uint64_t cap = cap_of(ps.dev), lim = cap > ps.workspace ? cap - ps.workspace : 0;   /* (what the device may hold for these stages under it, as the plan's usable) */
		if (!cap || h == held.end() || h->second <= lim + ps.reused || !sg->plan || sg->be->b.struct_size < offsetof(sk_backend, release_working) + sizeof sg->be->b.release_working || !sg->be->b.release_working) continue;
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s holds %.2f GB, over its cap (%.2f GB): the working memory is given back\n", ps.dev->name, h->second / 1e9, lim / 1e9);
		sg->be->b.release_working(sg->be->b.state, sg->plan);
	}
}

/* the placement, its stages compiled. What a compiled stage needs on its device (the backend's plan_memory, or what a compile that ran out of
 * memory said it needs) is compared with the plan's estimate for it; where it is more, the difference is reserved on that device and the
 * program planned again (at most 4 times: what is reserved only grows). So the plan holds what the backends really allocate, the same every
 * time for the same program and devices, and is not learned from what else the process holds on a device */
sk_status make_placement(PPlan *pl, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars)
{
	AllowCtx ac;
	pl_place_in in;
	std::vector<uint64_t> caps;
	std::vector<int64_t> dmax, dtyp;
	pl_plan_out out;
	sk_status st;
	bool replan = pl->placed;
	const auto replan_t0 = std::chrono::steady_clock::now();
	uint64_t was = pl->planned_extent;
	struct Making { Making() { tl_making_placement++; } ~Making() { tl_making_placement--; } } making;
	/* (archs round 9) out of memory on a device after every attempt: the program does not fit the devices as they are now, a refusal with the
	 * backend's numbers (DoesNotFitException), not a run-time error. gpt-oss-120b's second graph failed so on the full 3090 */
	auto give_up = [&](sk_status s) -> sk_status {
		pl->placed = false;
		if (s != SK_E_OUT_OF_MEMORY) return s;
		const sk_error *e = last_error();
		std::string m = e && e->message ? e->message : "out of memory", d = e && e->detail ? e->detail : "";
		return fail_detail(SK_E_DOES_NOT_FIT, ("The program does not fit the devices as they are now: " + m + ". The placement found no plan within the memory they have free").c_str(), d.empty() ? nullptr : d.c_str());
	};

	for (int attempt = 0;; attempt++) {
		if ((st = plan_placement(pl, inputs, scalars, out, ac, in, caps, pl->mode == PL_PLACE_REPLICATE ? PL_PLACE_SINGLE : pl->mode, dmax, dtyp)) != SK_OK) return st;
		pl_place_free(&pl->out);
		pl->out = out;
		pl->nostage.clear(); pl->out_alias.clear();
		pl->made_caps = caps;
		pl->planned_extent = in.extent;
		pl->placed = true;
		pl->stages.clear(); pl->retired.clear();   /* (the old stages' memory given back before the new ones are made; runs hold no stage between calls) */
		pl->failed_stage = -1; pl->refused_be = nullptr; pl->refused_steps.clear();
		st = build_stages(pl);
		std::map<pl_target *, uint64_t> more;
		if (st == SK_OK) {   /* per device: what its stages hold each (their weights, inputs and results), and the largest of what they share */
			std::map<pl_target *, uint64_t> est, held, shared;
			for (uint32_t i = 0; i < pl->out.n && i < pl->stages.size(); i++) {
				Stage *sg = pl->stages[i].get();
				const pl_stage &ps = pl->out.st[i];
				uint64_t need = 0, sh = 0;
				if (ps.host_take || !sg->plan || !sg->be->b.plan_memory || sg->be->b.plan_memory(sg->be->b.state, sg->plan, &need) != SK_OK) continue;
				if (sg->be->b.struct_size < offsetof(sk_backend, plan_memory_shared) + sizeof sg->be->b.plan_memory_shared || !sg->be->b.plan_memory_shared
					|| sg->be->b.plan_memory_shared(sg->be->b.state, sg->plan, &sh) != SK_OK || sh > need) sh = 0;
				if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s holds %" PRIu64 " bytes (%" PRIu64 " of them shared); estimated weights %" PRIu64 " + activations %" PRIu64 "\n", i, ps.dev->name, need, sh, ps.weights, ps.acts);
				est[ps.dev] += ps.weights + ps.state + ps.acts;
				held[ps.dev] += need - sh + ps.state;   /* (the inputs it is given and the results it keeps: not the backend's) */
				if (sh > shared[ps.dev]) shared[ps.dev] = sh;
			}
			for (auto &e : est) if (held[e.first] + shared[e.first] > e.second) more[e.first] = held[e.first] + shared[e.first] - e.second;
		} else if (pl->refused_be && attempt < 64) {   /* a stage its backend refuses: its steps elsewhere */
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s refused stage %d (%s); placed again without its %zu steps there\n", pl->refused_be->name.c_str(), pl->failed_stage, last_error()->message, pl->refused_steps.size());
			for (int32_t i : pl->refused_steps) pl->allow_cache[std::make_pair(pl->refused_be, (uint32_t)i)] = false;
			pl->refused_be = nullptr; pl->refused_steps.clear();
			clear_error();
			continue;
		} else if (last_status() == SK_E_OUT_OF_MEMORY && pl->failed_stage >= 0 && (uint32_t)pl->failed_stage < pl->out.n) {
			const pl_stage &ps = pl->out.st[pl->failed_stage];
			const sk_error *e = last_error();
			skj *d = e->detail ? skj_parse(e->detail) : nullptr;
			const skj *nz = d ? skj_get(d, "needs") : nullptr;
			uint64_t need = nz && nz->kind == SKJ_NUM ? (uint64_t)nz->num + ps.state : 0;
			skj_free(d);
			if (need > ps.weights + ps.state + ps.acts) more[ps.dev] += need - (ps.weights + ps.state + ps.acts);
			/* (cleanup 4) planned again with what it said it needs, or with the room as it is now if that is less (another process took memory meanwhile:
			 * the next plan reads it again); neither: it does not fit */
			const uint64_t was_room = ps.dev->room, now = room_of(pl, ps.dev);
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: out of memory on %s: its room was %.2f GB, it is %.2f GB now\n", ps.dev->name, was_room / 1e9, now / 1e9);
			if (!(now && was_room && now < was_room) && more.empty()) return give_up(st);
		} else if (pl->failed_stage >= 0 && (uint32_t)pl->failed_stage < pl->out.n && last_error()->detail && strstr(last_error()->detail, "\"split\"")) {
			/* the backend cannot lay out a graph that large at once: stages of at most half as many operations on that device */
			pl_stage &ps = pl->out.st[pl->failed_stage];
			uint32_t half = ps.nsteps / 2;
			if (half < 16 || attempt >= 8) return give_up(st);
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: %s cannot run %u operations as one graph: at most %u per stage\n", ps.dev->name, ps.nsteps, half);
			ps.dev->max_stage_ops = ps.dev->max_stage_ops && ps.dev->max_stage_ops <= half ? ps.dev->max_stage_ops / 2 : half;
			clear_error();
			continue;
		} else return give_up(st);
		bool grew = false;
		for (auto &m : more) {
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: the stages on %s need %.0f MB more than estimated (attempt %d)\n", m.first->name, m.second / 1048576.0, attempt);
			if (m.second > m.first->plan_extra) { m.first->plan_extra = m.second; grew = true; }
		}
		if (st == SK_OK && (!grew || attempt >= 3)) break;
		if (st != SK_OK && attempt >= 3) return give_up(st);
		if (st == SK_OK && grew) {   /* planned again only when a device now holds more than it may */
			bool over = false;
			std::map<pl_target *, uint64_t> used;
			std::map<pl_target *, uint64_t> run;   /* (cleanup 7) a device whose stages share their values' buffer: the largest of their activations */
			for (uint32_t i = 0; i < pl->out.n; i++) {
				const pl_stage &ps = pl->out.st[i];
				if (ps.host_take) continue;
				used[ps.dev] += ps.weights - ps.reused + ps.state + (ps.dev->shares ? 0 : ps.acts);   /* (the weights held already: out of its usable memory) */
				if (ps.dev->shares) run[ps.dev] = std::max(run[ps.dev], ps.acts);
			}
			for (auto &r : run) used[r.first] += r.second;
			for (uint32_t i = 0; i < pl->out.n; i++) {
				const pl_stage &ps = pl->out.st[i];
				if (!ps.host_take && ps.usable != UINT64_MAX && more.count(ps.dev) && used[ps.dev] + more[ps.dev] > ps.usable) over = true;
			}
			if (!over) break;
		}
		clear_error();
	}
	if (replan) {   /* (a placement made again, its stages compiled again: another program, as when the weights made resident are updated in place; graph.cpp's hint is of the first one only) */
		char m[160];
		snprintf(m, sizeof m, "compile: graph on placement, %zu stages, placed again, %.2f s", pl->stages.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - replan_t0).count());
		hint_code(SK_HINT_HINT, "compile", m);
	}
	pl->prepared.clear();   /* (decision 45: the candidates the plan did not keep) */
	measure_stages(pl, false);   /* (memory round) what the compiled stages hold now: again after the first run, when the backend has laid them out for it */
	if (!pl->warned && pl->out.cpu_ops && !pl->project_caps) {   /* (a project's caps: its explain() says why a model runs on the CPU) */
		bool gpu = false;
		for (pl_target *t : ac.devs) if (t->kind != PL_CPU) gpu = true;
		if (gpu) {
			char b[32];
			pl->warned = true;
			if (pl->out.cpu_weights >= (1ull << 30)) snprintf(b, sizeof b, "%.1f GB", (double)pl->out.cpu_weights / (double)(1ull << 30));
			else snprintf(b, sizeof b, "%.0f MB", (double)pl->out.cpu_weights / (double)(1ull << 20));
			phint(SK_HINT_WARNING, "The placement runs %u matrix multiplications with %s of weights on the CPU although GPUs are listed: no GPU listed runs them or holds their weights. See Graph::placement() for the plan; "
				"to put more on the GPUs, give them more memory, use smaller weights or bound the dimensions with Graph::withDimensions()", pl->out.cpu_ops, b);
		}
	}
	if (replan && !pl->dims.size() && !pl->prog->ndim_ranges && in.extent > was)
		phint(SK_HINT_INFO, "The placement was planned again: an input outgrew the size of its unknown dimensions that the plan assumed (%" PRIu64 "). Bound the dimensions with Graph::withDimensions() to plan once, for the largest size", was);
	return SK_OK;
}

/* ---- running ---- */

bool on_device(const DLManagedTensorVersioned *t, const pl_target *dst)
{
	if (device_is_host(t->dl_tensor.device)) return true;   /* every backend takes host memory */
	return device_name_of(t->dl_tensor.device) == dst->device;
}

struct Env {
	std::vector<DLManagedTensorVersioned *> v;   /* per step: a value made by a stage (owned) */
	~Env() { for (DLManagedTensorVersioned *t : v) if (t && t->deleter) t->deleter(t); }
};

/* a gather from a mapped table in place: only the selected rows are copied (the reference backend would read the whole table) */
struct HostOut { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM]; uint8_t *mem; };
void host_out_deleter(DLManagedTensorVersioned *m) { HostOut *h = (HostOut *)m->manager_ctx; free(h->mem); delete h; }
uint64_t dl_bytes(const DLManagedTensorVersioned *t);

/* the rows ix of the table tab (axis 0) in host memory, as a new host tensor of `shape` (nd dimensions; NULL: ix's dimensions, then the row's):
 * the indices are read where they are (moved to host memory when they are on a device). *rows_out: the rows copied.
 * (tp round 2) ix: the indices in parts, concatenated along their first axis (a coalesced run's: one part per call); NULL shape: the first
 * part's dimensions, its first the parts' sum */
sk_status gather_rows(const DLManagedTensorVersioned *tab, const std::vector<const DLManagedTensorVersioned *> &parts, const int64_t *shape, int nshape, DLManagedTensorVersioned **out, uint64_t *rows_out, int to_dtype = -1)
{
	if (parts.empty()) return pfail(SK_E_INTERNAL, "placement: the indices of a host gather are not available");
	std::vector<DLManagedTensorVersioned *> moved_parts;
	struct Moved { std::vector<DLManagedTensorVersioned *> &v; ~Moved() { for (auto *m : v) m->deleter(m); } } moved_guard{ moved_parts };
	std::vector<const DLManagedTensorVersioned *> ixs;
	for (const DLManagedTensorVersioned *x : parts) {
		if (!x) return pfail(SK_E_INTERNAL, "placement: the indices of a host gather are not available");
		if (!device_is_host(x->dl_tensor.device)) { DLManagedTensorVersioned *m = nullptr; if (sk_transfer(nullptr, x, "cpu", &m) != SK_OK) return last_status(); moved_parts.push_back(m); x = m; }
		ixs.push_back(x);
	}
	const DLManagedTensorVersioned *ix = ixs[0];
	/* to_dtype >= 0: each row converted to it as it is copied (round 68: a table read through a cast, a block-quantised one dequantised as
	 * libskein's conversion does it, llama.cpp's values; the reference backend's cast) */
	sk_dtype tdt, idt;
	sk_dtype_from_dlpack(tab->dl_tensor.dtype, &tdt);
	sk_dtype_from_dlpack(ix->dl_tensor.dtype, &idt);
	sk_dtype_info ti;
	sk_dtype_describe(tdt, &ti);
	int64_t rows = tab->dl_tensor.ndim ? tab->dl_tensor.shape[0] : 1, rowelems = 1, n = 0, first = 0;
	for (int a = 1; a < tab->dl_tensor.ndim; a++) rowelems *= tab->dl_tensor.shape[a];
	for (const DLManagedTensorVersioned *x : ixs) {
		int64_t m = 1;
		for (int a = 0; a < x->dl_tensor.ndim; a++) m *= x->dl_tensor.shape[a];
		n += m;
		first += x->dl_tensor.ndim ? x->dl_tensor.shape[0] : 1;
	}
	int nd = shape ? nshape : ix->dl_tensor.ndim + tab->dl_tensor.ndim - 1;
	sk_dtype odt = to_dtype >= 0 ? (sk_dtype)to_dtype : tdt;
	sk_dtype_info oi;
	sk_dtype_describe(odt, &oi);
	/* (archs round 6) a block-quantised table's rows without a conversion (to_dtype < 0: the experts of an MoE gathered to a device that cannot index them in place): whole blocks, copied as they are */
	const bool whole_blocks = ti.block_elems && rowelems % ti.block_elems == 0;
	if (nd > SK_MAX_NDIM || (oi.size == 0 && !(to_dtype < 0 && whole_blocks)) || (ti.size == 0 && (!whole_blocks))) { return pfail(SK_E_VALUE, "placement: a gather of this shape or dtype cannot run in place (table %s, %d dimensions, rows of %lld elements, into %s, %d dimensions of the result)", ti.name, tab->dl_tensor.ndim, (long long)rowelems, to_dtype >= 0 ? oi.name : "no conversion", nd); }
	std::vector<int64_t> id((size_t)(n ? n : 1));
	int64_t k = 0;
	for (const DLManagedTensorVersioned *x : ixs) {   /* the indices, contiguous, as int64 (part after part) */
		int64_t idx[SK_MAX_NDIM] = { 0 }, off = 0, acc = 1, strd[SK_MAX_NDIM], m = 1;
		sk_dtype xdt;
		sk_dtype_info ii;
		sk_dtype_from_dlpack(x->dl_tensor.dtype, &xdt);
		sk_dtype_describe(xdt, &ii);
		for (int a = x->dl_tensor.ndim - 1; a >= 0; a--) { strd[a] = x->dl_tensor.strides ? x->dl_tensor.strides[a] : acc; acc *= x->dl_tensor.shape[a] ? x->dl_tensor.shape[a] : 1; m *= x->dl_tensor.shape[a]; }
		const uint8_t *base = (const uint8_t *)x->dl_tensor.data + x->dl_tensor.byte_offset;
		for (int64_t e = 0; e < m; e++, k++) {
			sk_convert(xdt, base + off * (int64_t)ii.size, 1, SK_INT64, &id[k], 1, 1);
			for (int a = x->dl_tensor.ndim - 1; a >= 0; a--) { off += strd[a]; if (++idx[a] < x->dl_tensor.shape[a]) break; off -= strd[a] * x->dl_tensor.shape[a]; idx[a] = 0; }
		}
	}
	HostOut *h = new HostOut();
	size_t rowbytes = (size_t)sk_dtype_bytes(tdt, rowelems), outbytes = odt == tdt ? rowbytes : (size_t)rowelems * oi.size;
	h->mem = (uint8_t *)malloc((size_t)n * outbytes + 1);
	const uint8_t *tb = (const uint8_t *)tab->dl_tensor.data + tab->dl_tensor.byte_offset;
	for (int64_t k = 0; k < n; k++) {
		int64_t r = id[k] < 0 ? id[k] + rows : id[k];
		if (r < 0 || r >= rows) {
			free(h->mem); delete h;
			return pfail(SK_E_VALUE, "take(): index %" PRId64 " is out of bounds for axis 0 with size %" PRId64, id[k], rows);
		}
		id[k] = r;
	}
	/* the rows, converted as they are copied: (round 101) a prompt's rows over threads, a block-quantised row's conversion about 0.1 ms (a
	 * 512-token chunk of an 8B Q4_K_M model: 63 ms on one thread, the GPU idle meanwhile) */
	prefetch_rows(tb, rowbytes, id.data(), n);   /* (cleanup round 1: a mapped table's rows read from the disk together, not fault by fault) */
	auto copy_rows = [&](int64_t k0, int64_t k1) {
		for (int64_t k = k0; k < k1; k++) {
			if (odt == tdt) memcpy(h->mem + (size_t)k * outbytes, tb + (size_t)id[k] * rowbytes, rowbytes);
			else sk_convert(tdt, tb + (size_t)id[k] * rowbytes, 1, odt, h->mem + (size_t)k * outbytes, 1, rowelems);
		}
	};
	const int64_t work = odt == tdt ? n * (int64_t)rowbytes / 64 : n * rowelems * 30;   /* (about the nanoseconds of one thread's copy: a converted element ~30) */
	const int nt = (int)std::min<int64_t>({ (int64_t)host_threads(), 16, work / 1000000 });   /* (a thread a millisecond of it) */
	if (nt <= 1) copy_rows(0, n);
	else {
		std::vector<std::thread> th;
		for (int t = 1; t < nt; t++) th.emplace_back(copy_rows, n * t / nt, n * (t + 1) / nt);
		copy_rows(0, n / nt);
		for (auto &x : th) x.join();
	}
	if (shape) for (int a = 0; a < nd; a++) h->shape[a] = shape[a];
	else {
		for (int a = 0; a < ix->dl_tensor.ndim; a++) h->shape[a] = ix->dl_tensor.shape[a];
		if (ix->dl_tensor.ndim) h->shape[0] = first;
		for (int a = 1; a < tab->dl_tensor.ndim; a++) h->shape[ix->dl_tensor.ndim + a - 1] = tab->dl_tensor.shape[a];
	}
	memset(&h->m, 0, sizeof h->m);
	h->m.version.major = DLPACK_MAJOR_VERSION; h->m.version.minor = DLPACK_MINOR_VERSION;
	h->m.manager_ctx = h; h->m.deleter = host_out_deleter;
	h->m.dl_tensor.data = h->mem; h->m.dl_tensor.device = { kDLCPU, 0 };
	h->m.dl_tensor.ndim = nd; h->m.dl_tensor.shape = h->shape;
	if (odt == tdt) h->m.dl_tensor.dtype = tab->dl_tensor.dtype;
	else if (sk_dtype_to_dlpack(odt, &h->m.dl_tensor.dtype) != SK_OK) { free(h->mem); delete h; return pfail(SK_E_VALUE, "placement: a gather into a dtype without a DLPack code"); }
	*out = &h->m;
	if (rows_out) *rows_out = (uint64_t)n;
	return SK_OK;
}

sk_status run_host_take(PPlan *pl, Stage *st, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, Env &env)
{
	/* every take of the stage (round 67: consecutive lookups in host memory share a stage; it computed only the last of them) */
	const sk_program *p = pl->prog;
	SubProg &sp = st->sub;
	bool any = false;
	size_t ti = 0;
	for (size_t k = 0; k < sp.steps.size(); k++) {
		const sk_step &x = sp.steps[k];
		if (x.kind != SK_STEP_OP || x.op != SKOP_TAKE) continue;
		any = true;
		Stage::Lk *L = ti < st->lk.size() ? st->lk[ti].get() : nullptr;
		ti++;
		const sk_step &tab_s = sp.steps[x.operands[0]], &idx_s = sp.steps[x.operands[1]];
		if (tab_s.kind != SK_STEP_PARAM || idx_s.kind != SK_STEP_INPUT) return pfail(SK_E_INTERNAL, "placement: a host gather from a value that is not a captured tensor, or at indices computed in its stage");
		const DLManagedTensorVersioned *tab = params[sp.param_src[tab_s.index]];
		int32_t isrc = sp.in_src[idx_s.index];
		const DLManagedTensorVersioned *ix = p->steps[isrc].kind == SK_STEP_INPUT ? inputs[p->steps[isrc].index] : env.v[isrc];
		DLManagedTensorVersioned *out = nullptr;
		uint64_t n = 0;
		auto t0 = std::chrono::steady_clock::now();
		sk_status s = gather_rows(tab, { ix }, nullptr, 0, &out, &n);
		if (s != SK_OK) return s;
		if (L) {
			L->runs++; L->rows += n; L->bytes += dl_bytes(out);
			L->ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
			int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(), z = 0;
			L->first.compare_exchange_strong(z, now); L->last = now;
		}
		int32_t slot = sp.step_src[k];
		if (env.v[slot] && env.v[slot]->deleter) env.v[slot]->deleter(env.v[slot]);
		env.v[slot] = out;
	}
	if (!any || sp.outputs.empty()) return pfail(SK_E_INTERNAL, "placement: a host gather without its take");
	return SK_OK;
}

/* the bytes of a tensor's elements (packed) */
uint64_t dl_bytes(const DLManagedTensorVersioned *t)
{
	if (!t) return 0;
	uint64_t n = 1;
	for (int i = 0; i < t->dl_tensor.ndim; i++) n *= (uint64_t)t->dl_tensor.shape[i];
	sk_dtype dt;
	if (sk_dtype_from_dlpack(t->dl_tensor.dtype, &dt) == SK_OK) return sk_dtype_bytes(dt, (int64_t)n);
	return (n * t->dl_tensor.dtype.bits * t->dl_tensor.dtype.lanes + 7) / 8;
}

/* the program output a stage result can be written into directly: preallocated by the caller on the stage's device, the only output of that value,
 * and read by no later stage (a state such as a key/value cache is then updated in place where the backend does that, and never copied) */
int32_t direct_output(PPlan *pl, const std::vector<Stage *> &stages, uint32_t si, int32_t slot, DLManagedTensorVersioned *const *outputs, const std::unordered_map<int32_t, int32_t> &out_of, std::string &dev_name, DLDevice &named)
{
	auto f = out_of.find(slot);   /* (the output that is this step: -1 when two are) */
	const int32_t found = f == out_of.end() ? -1 : f->second;
	if (found < 0 || !outputs[found]) return -1;
	const DLManagedTensorVersioned *o = outputs[found];
	if (!device_is_host(o->dl_tensor.device) && (dev_name.empty() || named.device_type != o->dl_tensor.device.device_type || named.device_id != o->dl_tensor.device.device_id)) { named = o->dl_tensor.device; dev_name = device_name_of(named); }
	if (device_is_host(o->dl_tensor.device) ? stages[si]->t->kind != PL_CPU : dev_name != stages[si]->t->device) return -1;
	for (uint32_t j = si + 1; j < stages.size(); j++)
		for (int32_t src : stages[j]->sub.in_src) if (src == slot) return -1;
	return found;
}

/* same dtype and shape (both contiguous) */
bool same_layout(const DLManagedTensorVersioned *a, const DLManagedTensorVersioned *b)
{
	const DLTensor &x = a->dl_tensor, &y = b->dl_tensor;
	if (x.ndim != y.ndim || x.dtype.code != y.dtype.code || x.dtype.bits != y.dtype.bits || x.dtype.lanes != y.dtype.lanes) return false;
	for (int i = 0; i < x.ndim; i++) if (x.shape[i] != y.shape[i]) return false;
	return true;
}

/* a reference to t that does not own it (its deleter frees only the reference): a kept output in the values of a run */
DLManagedTensorVersioned *borrowed(DLManagedTensorVersioned *t)
{
	DLManagedTensorVersioned *r = new DLManagedTensorVersioned(*t);
	r->manager_ctx = r;
	r->deleter = [](DLManagedTensorVersioned *m) { delete m; };
	return r;
}

/* (compiler round 17) host memory for a stage's result of step s (its dtype and sizes; the same memory every run: Stage::keep_out), or NULL
 * where the sizes are not known or the dtype is not whole bytes an element */
static DLManagedTensorVersioned *host_result(const sk_step &s)
{
	struct HostOut { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM]; };
	sk_dtype_info di;
	if (s.ndim < 0 || s.ndim > SK_MAX_NDIM || sk_dtype_describe((sk_dtype)s.dtype, &di) != SK_OK || !di.size || di.block_elems) return nullptr;
	uint64_t n = 1;
	for (int a = 0; a < s.ndim; a++) { if (s.dims[a] < 0) return nullptr; n *= (uint64_t)s.dims[a]; }
	HostOut *h = new HostOut();
	memset(&h->m, 0, sizeof h->m);
	if (!(h->m.dl_tensor.data = malloc((size_t)std::max<uint64_t>(n * di.size, 1)))) { delete h; return nullptr; }
	for (int a = 0; a < s.ndim; a++) h->shape[a] = s.dims[a];
	h->m.version.major = DLPACK_MAJOR_VERSION; h->m.version.minor = DLPACK_MINOR_VERSION;
	h->m.dl_tensor.device = { kDLCPU, 0 }; h->m.dl_tensor.ndim = s.ndim; h->m.dl_tensor.shape = h->shape;
	sk_dtype_to_dlpack((sk_dtype)s.dtype, &h->m.dl_tensor.dtype);
	h->m.manager_ctx = h;
	h->m.deleter = [](DLManagedTensorVersioned *m) { free(m->dl_tensor.data); delete (HostOut *)m->manager_ctx; };
	return &h->m;
}

sk_status run_stage(PPlan *pl, const std::vector<Stage *> &stages, uint32_t si, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars,
	DLManagedTensorVersioned **outputs, std::vector<bool> &done_out, Env &env)
{
	Stage *st = stages[si];
	const sk_program *p = pl->prog;
	SubProg &sp = st->sub;
	std::vector<const DLManagedTensorVersioned *> ins(sp.in_src.size()), ps(sp.param_src.size());
	std::vector<sk_scalar> sc(sp.scalar_src.size());
	std::vector<DLManagedTensorVersioned *> moved, outs(sp.outputs.size(), nullptr);
	sk_status rs = SK_OK;

	if (st->host_take) {
		if ((rs = run_host_take(pl, st, params, inputs, env)) != SK_OK) return rs;
		for (uint32_t i = 0; i < p->nsteps; i++) if (env.v[i] && pl->last_use[i] == (int32_t)si) { env.v[i]->deleter(env.v[i]); env.v[i] = nullptr; }
		return SK_OK;
	}

	for (size_t k = 0; k < ps.size(); k++) ps[k] = sp.param_src[k] >= 0 ? params[sp.param_src[k]] : sp.own_params[(size_t)(-1 - sp.param_src[k])];
	for (size_t k = 0; k < sc.size(); k++) sc[k] = sp.scalar_src[k] >= 0 ? scalars[sp.scalar_src[k]] : sp.fixed[(size_t)(-1 - sp.scalar_src[k])];
	std::vector<int32_t> direct(outs.size(), -1);
	{   /* (perf2) the program's outputs by their step, and the last device's name, found once: searched for each of the stage's results, a Trainer's
		 * step of 461 compared 212K and asked the backends for their devices 461 times (0.2 ms of every step) */
		std::unordered_map<int32_t, int32_t> out_of;
		for (uint32_t k = 0; k < p->noutputs; k++) { auto r = out_of.emplace((int32_t)p->outputs[k], (int32_t)k); if (!r.second) r.first->second = -1; }
		std::string dev_name;
		DLDevice named{};
		for (size_t k = 0; k < outs.size(); k++) if ((direct[k] = direct_output(pl, stages, si, sp.out_slot[k], outputs, out_of, dev_name, named)) >= 0) outs[k] = outputs[direct[k]];
	}
	std::vector<const DLManagedTensorVersioned *> res_in, res_out;
	for (size_t k = 0; k < ins.size() && rs == SK_OK; k++) {
		int32_t src = sp.in_src[k];
		const sk_step &s = p->steps[src];
		const DLManagedTensorVersioned *t = s.kind == SK_STEP_INPUT ? inputs[s.index] : env.v[src];
		if (!t) { rs = pfail(SK_E_INTERNAL, "placement: the value %d of the program is not available for stage %u", src, si); break; }
		if (s.kind == SK_STEP_INPUT && device_is_host(t->dl_tensor.device)) res_in.push_back(t);   /* (residency: the caller's host tensors, not the stage's copies of them below) */
		if (!on_device(t, st->t)) {   /* through host memory */
			DLManagedTensorVersioned *h = nullptr;
			auto a = std::chrono::steady_clock::now();
			if ((rs = sk_transfer(nullptr, t, "cpu", &h)) != SK_OK) break;
			int64_t n = 1;
			sk_dtype dt;
			for (int i = 0; i < h->dl_tensor.ndim; i++) n *= h->dl_tensor.shape[i];
			sk_dtype_from_dlpack(h->dl_tensor.dtype, &dt);
			sk_dtype_info di;
			sk_dtype_describe(dt, &di);
			pl->moves++;
			if (getenv("SKEIN_PLACE_DEBUG") && pl->runs == 1) fprintf(stderr, "placement: stage %u (%s) takes value %d (%s, %" PRId64 " bytes) from %s through the host\n", si, st->t->name, src, s.kind == SK_STEP_INPUT ? "an input" : s.op_name, n * (int64_t)di.size, device_name_of(t->dl_tensor.device).c_str());
			pl->moved_bytes += (uint64_t)n * di.size;
			pl->hd_bytes += (uint64_t)n * di.size;
			pl->move_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count();
			moved.push_back(h);
			t = h;
		}
		if (st->t->kind != PL_CPU && device_is_host(t->dl_tensor.device)) {   /* into the stage's own copy in its device memory (the same address every run) */
			{
				if (st->keep_in.size() < ins.size()) st->keep_in.resize(ins.size(), nullptr);
				DLManagedTensorVersioned *&kb = st->keep_in[k];
				if (kb && !same_layout(kb, t)) { kb->deleter(kb); kb = nullptr; }
				if (kb) { if ((rs = copy_any(nullptr, kb, t, "a stage input")) != SK_OK) break; }
				else if (sk_transfer(nullptr, t, st->t->device, &kb) != SK_OK) { clear_error(); kb = nullptr; }
				pl->hd_bytes += dl_bytes(t);   /* (the stage's own copy of a host input is made with every run: counted where it is made) */
				if (kb) { if (st->keep_src.size() < ins.size()) st->keep_src.resize(ins.size(), nullptr); st->keep_src[k] = t->dl_tensor.data; t = kb; }
			}
		} else if (st->t->kind != PL_CPU && k < st->keep_in.size() && st->keep_in[k]) {   /* the input is in device memory now (libskein made a host tensor resident): the stage's copy of it is not needed, and the card would hold it twice */
			st->keep_in[k]->deleter(st->keep_in[k]);
			st->keep_in[k] = nullptr;
		}
		ins[k] = t;
	}
	if (st->t->kind != PL_CPU && st->keep_out.size() < outs.size()) st->keep_out.resize(outs.size(), nullptr);
	std::vector<bool> keep(outs.size(), false);   /* outputs kept in the stage's memory: known shapes, read by later stages or copied into a destination */
	for (size_t k = 0; k < outs.size() && st->t->kind != PL_CPU; k++) {
		if (direct[k] >= 0) continue;
		const sk_step &os = sp.p.steps[sp.p.outputs[k]];
		bool known = os.ndim >= 0;
		for (int a = 0; a < os.ndim; a++) if (os.dims[a] < 0) known = false;
		for (uint32_t j = 0; j < p->noutputs && known; j++) if (p->outputs[j] == sp.out_slot[k] && !outputs[j]) known = false;   /* handed to the caller: its own */
		keep[k] = known;
		/* (compiler round 17) a result that only stages on other devices read is computed into host memory, where they take it from (a later
		 * GPU stage uploads it as any host input): kept in this device's memory it was held there between runs beside the stage's working
		 * memory, which no plan counted (a capped Qwen3-0.6B training step whose updates run on the CPU: 1.5 GB of gradients on a card planned
		 * to hold 9.5 GB), and each run copied it once more on the device before it went down */
		bool away = known && !st->keep_out[k], read = false;
		for (uint32_t j = si + 1; j < stages.size() && away; j++)
			for (int32_t src : stages[j]->sub.in_src) if (src == sp.out_slot[k]) { read = true; if (stages[j]->t == st->t) away = false; }
		for (uint32_t j = 0; j < p->noutputs && away; j++) if (p->outputs[j] == sp.out_slot[k] && !device_is_host(outputs[j]->dl_tensor.device)) away = false;   /* (copied to a destination on a device: from the device's memory) */
		if (away && read) st->keep_out[k] = host_result(os);
		if (known && st->keep_out[k]) outs[k] = st->keep_out[k];
		if (getenv("SKEIN_PLACE_DEBUG") && pl->runs == 1 && !known) fprintf(stderr, "placement: stage %u output %zu (%s, %d dims) is not kept\n", si, k, os.op_name ? os.op_name : "?", os.ndim);
	}
	if (rs == SK_OK) {
		if (st->t->kind != PL_CPU) {   /* host memory a GPU stage takes (its backend uploads it) and results it hands to host memory */
			for (const DLManagedTensorVersioned *t : ins) if (device_is_host(t->dl_tensor.device)) pl->hd_bytes += dl_bytes(t);
			for (size_t k = 0; k < outs.size(); k++) if (outs[k] && device_is_host(outs[k]->dl_tensor.device)) {
				pl->hd_bytes += dl_bytes(outs[k]);
				if (direct[k] < 0 && outs[k] == st->keep_out[k]) { pl->moves++; pl->moved_bytes += dl_bytes(outs[k]); }   /* (a hand-over, made by the stage's run: its time is the stage's) */
			}
		}
		clear_error();
		for (size_t k = 0; k < outs.size(); k++) if (direct[k] >= 0 && outputs[direct[k]] && device_is_host(outputs[direct[k]]->dl_tensor.device)) res_out.push_back(outputs[direct[k]]);   /* (residency: the caller's destinations the stage writes) */
		rs = st->be->b.run(st->be->b.state, st->plan, ps.data(), ins.data(), sc.data(), outs.data());
		if (rs == SK_OK && st->t->kind == PL_CPU && tl_run_graph) residency_host_read(res_in.data(), res_in.size());   /* (residency: a tensor a CPU stage reads stays in host memory) */
		if (rs == SK_OK && st->t->kind != PL_CPU && tl_run_graph) {   /* (residency) */
			DLDevice dev;
			if (device_of_name(st->t->device, &dev))
				residency_note({ tl_run_graph->ctx, tl_run_graph, st, st->runs.load() + 1, dev, st->t->name }, res_in.data(), res_in.size(), res_out.data(), res_out.size());
		}
		bool named = false;   /* the reference backend runs no named operation: a stage with one keeps its backend's error */
		for (uint32_t i = 0; i < sp.p.nsteps && !named; i++) named = sp.p.steps[i].kind == SK_STEP_OP && SKOP_IS_NAMED(sp.p.steps[i].op);
		const bool elsewhere = rs == SK_E_VALUE && last_error()->detail && strstr(last_error()->detail, "\"elsewhere\"");   /* (round 86: values the device cannot
		                                                                                                                  * run, another can: ggml's integers past 2^22) */
		if ((rs == SK_E_UNSUPPORTED || elsewhere) && st->be->b.run != reference_backend.run && !named) {   /* the reference backend defines this run (empty tensors ...): on the host */
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u on %s: %s; on the host instead\n", si, st->t->name, last_error()->message);
			for (size_t k = 0; k < outs.size(); k++) outs[k] = direct[k] >= 0 ? outputs[direct[k]] : nullptr;
			clear_error();
			for (size_t k = 0; k < ins.size() && rs != SK_OK; k++) {
				if (device_is_host(ins[k]->dl_tensor.device)) continue;
				DLManagedTensorVersioned *h = nullptr;
				if (sk_transfer(nullptr, ins[k], "cpu", &h) != SK_OK) goto done;
				moved.push_back(h);
				ins[k] = h;
			}
			if (!st->ref_plan && reference_backend.compile(nullptr, &sp.p, nullptr, 0, &st->ref_plan) != SK_OK) goto done;
			rs = reference_backend.run(nullptr, st->ref_plan, ps.data(), ins.data(), sc.data(), outs.data());
		}
		if (rs != SK_OK && last_status() == SK_OK) fail(rs, "Stage %u of the placement (on %s) failed", si, st->t->name);
	}
done:
	for (DLManagedTensorVersioned *h : moved) h->deleter(h);
	if (rs != SK_OK) { for (size_t k = 0; k < outs.size(); k++) if (direct[k] < 0 && outs[k] && outs[k]->deleter && !(k < st->keep_out.size() && outs[k] == st->keep_out[k])) outs[k]->deleter(outs[k]); return rs; }
	for (size_t k = 0; k < outs.size(); k++) {
		int32_t slot = sp.out_slot[k];
		if (direct[k] >= 0) { done_out[direct[k]] = true; continue; }
		if (env.v[slot] && env.v[slot]->deleter) env.v[slot]->deleter(env.v[slot]);
		if (keep[k] && outs[k] && !st->keep_out[k] && on_device(outs[k], st->t)) st->keep_out[k] = outs[k];
		env.v[slot] = keep[k] && outs[k] == st->keep_out[k] ? borrowed(outs[k]) : outs[k];
	}
	/* values that nothing later needs */
	for (uint32_t i = 0; i < p->nsteps; i++) if (env.v[i] && pl->last_use[i] == (int32_t)si) { env.v[i]->deleter(env.v[i]); env.v[i] = nullptr; }
	return SK_OK;
}

/* the stage of a one-stage plan when it is the whole program with the same numbering of params, inputs, scalars and outputs (the arrays of a run
 * then pass through to its backend as they are), and the inputs are where it takes them; else NULL. Called with pl->mu held or from the run. */
/* the scalars a stage's plan is run with: the program's, in the plan's order (the plan's own constants are those of its decompositions: AdamW's lowering adds some, which come
 * first), made for the run when that is not the program's order */
/* (the same for the parameters: a program's parameter that no step of the stage reads is not the plan's) */
bool params_in_order(const Stage *st, const sk_program *p)
{
	const SubProg &sp = st->sub;
	if (sp.param_src.size() != p->nparams) return false;
	for (size_t k = 0; k < sp.param_src.size(); k++) if (sp.param_src[k] != (int32_t)k) return false;
	return true;
}
const DLManagedTensorVersioned *const *params_of(const Stage *st, const sk_program *p, const DLManagedTensorVersioned *const *params, std::vector<const DLManagedTensorVersioned *> &own)
{
	if (params_in_order(st, p)) return params;
	const SubProg &sp = st->sub;
	own.resize(sp.param_src.size());
	for (size_t k = 0; k < own.size(); k++) own[k] = sp.param_src[k] >= 0 ? params[sp.param_src[k]] : sp.own_params[(size_t)(-1 - sp.param_src[k])];
	return own.data();
}
bool scalars_in_order(const Stage *st, const sk_program *p)
{
	const SubProg &sp = st->sub;
	if (sp.scalar_src.size() != p->nscalars) return false;
	for (size_t k = 0; k < sp.scalar_src.size(); k++) if (sp.scalar_src[k] != (int32_t)k) return false;
	return true;
}
const sk_scalar *scalars_of(const Stage *st, const sk_program *p, const sk_scalar *scalars, std::vector<sk_scalar> &own)
{
	if (scalars_in_order(st, p)) return scalars;
	const SubProg &sp = st->sub;
	own.resize(sp.scalar_src.size());
	for (size_t k = 0; k < own.size(); k++) own[k] = sp.scalar_src[k] >= 0 ? scalars[sp.scalar_src[k]] : sp.fixed[(size_t)(-1 - sp.scalar_src[k])];
	return own.data();
}
Stage *whole_program_stage(PPlan *pl, const DLManagedTensorVersioned *const *inputs)
{
	auto no = [&](const char *why, long k = -1) -> Stage * { if (getenv("SKEIN_PLACE_DEBUG") && pl->runs < 3) fprintf(stderr, "placement: not the whole program of one stage: %s (%ld)\n", why, k); return nullptr; };
	if (!pl->placed || pl->stages.size() != 1) return no("placed or stage count", (long)pl->stages.size());
	const sk_program *p = pl->prog;
	if (pl->dims.empty() && !p->ndim_ranges && observed_extent(pl, inputs) > pl->planned_extent) return no("observed extent");   /* to plan again */
	Stage *st = pl->stages[0].get();
	const SubProg &sp = st->sub;
	if (st->host_take) return no("the host takes steps", (long)st->host_take);
	if (sp.in_src.size() != p->ninputs) return no("the stage reads fewer inputs than the program has", (long)sp.in_src.size() - (long)p->ninputs);
	if (sp.out_slot.size() != p->noutputs) return no("the stage makes fewer outputs than the program has", (long)sp.out_slot.size() - (long)p->noutputs);
	for (size_t k = 0; k < sp.in_src.size(); k++) {
		const sk_step &s = p->steps[sp.in_src[k]];
		if (s.kind != SK_STEP_INPUT || s.index != (int32_t)k || !inputs[k] || !on_device(inputs[k], st->t)) return no("input", (long)k);
	}
	for (size_t k = 0; k < sp.out_slot.size(); k++) if (sp.out_slot[k] != p->outputs[k]) return no("out_slot", (long)k);
	if (pl->outs_unique < 0) {   /* (compiler 4) the program's outputs do not change: looked at once, not each output against those before it at every run */
		std::unordered_set<uint32_t> seen;
		pl->outs_unique = 1;
		for (uint32_t k = 0; k < p->noutputs && pl->outs_unique; k++) if (!seen.insert(p->outputs[k]).second) pl->outs_unique = 0;
	}
	if (!pl->outs_unique) return no("an output twice");
	return st;
}

/* (p_run_deferred(): this call's whole-program stage is run deferred; a placement that runs stages one by one has them wait) */
static thread_local bool tl_defer_placed = false;
sk_status run_placed(PPlan *pl, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	const sk_program *p = pl->prog;
	std::vector<Stage *> stages;
	sk_status st;

	if (pl->mode == PL_PLACE_REPLICATE) {   /* the replica with the fewest runs in flight (ties: round robin) */
		{
			std::lock_guard<std::recursive_mutex> g(pl->mu);
			if ((st = resolve(pl)) != SK_OK) return st;
			if (pl->reps.empty()) {
				for (size_t i = 0; i < pl->targets.size(); i++) {
					std::unique_ptr<PPlan> r(new PPlan());
					r->prog = pl->prog; r->params = pl->params; r->param_paths = pl->param_paths; r->param_offsets = pl->param_offsets;
					r->deflt = pl->deflt; r->rest = pl->rest; r->dims = pl->dims; r->mode = PL_PLACE_SINGLE;
					r->devices = skj_parse(("[\"" + std::string(pl->targets[i]->name) + "\"]").c_str());
					if (pl->caps[i]) { skj_free(r->devices); char b[300]; snprintf(b, sizeof b, "{\"%s\": %" PRIu64 "}", pl->targets[i]->name, pl->caps[i]); r->devices = skj_parse(b); }
					if (pl->profile_opt) r->profile_opt = skj_copy(pl->profile_opt);
					if ((st = resolve(r.get())) != SK_OK) { pl->reps.clear(); return st; }
					pl->reps.push_back(std::move(r));
				}
				pl->busy.reset(new std::atomic<int>[pl->reps.size()]);
				for (size_t i = 0; i < pl->reps.size(); i++) pl->busy[i] = 0;
			}
		}
		uint32_t start = pl->rep_next.fetch_add(1), best = 0;
		int bl = INT32_MAX;
		for (uint32_t k = 0; k < pl->reps.size(); k++) {
			uint32_t i = (start + k) % (uint32_t)pl->reps.size();
			int l = pl->busy[i].load();
			if (l < bl) { bl = l; best = i; }
		}
		pl->busy[best]++;
		st = run_placed(pl->reps[best].get(), params, inputs, scalars, outputs);
		pl->busy[best]--;
		return st;
	}
	{
		std::lock_guard<std::recursive_mutex> g(pl->mu);
		if ((st = resolve(pl)) != SK_OK) return st;
		bool need = !pl->placed;
		{   /* (widen round 10) the results this run writes into the memory of its inputs: a plan made for other such results (another
			 * caller of the same program, compute() instead of computeInto()) is made again */
			const sk_program *pp = pl->prog;
			uint64_t sig = 0x9e3779b97f4a7c15ull;
			{
				auto fold = [&](const DLManagedTensorVersioned *t) {
					sig = (sig ^ (t && t->dl_tensor.data ? (uint64_t)(uintptr_t)((const char *)t->dl_tensor.data + t->dl_tensor.byte_offset) : 0)) * 0xc2b2ae3d27d4eb4full;
					sig = (sig ^ (t ? (uint64_t)(uint32_t)t->dl_tensor.device.device_type << 32 | (uint32_t)t->dl_tensor.device.device_id : ~0ull)) * 0x165667b19e3779f9ull;
					sig ^= sig >> 29;
				};
				/* (compiler 4) the destinations, then of the inputs only those at a destination's address (what the search below finds pairs
				 * of): a training step's batch, new host tensors each step, made every binding a new one, and the search ran at every step
				 * (0.17 ms of the chess model's host time a step on the 3090) */
				for (uint32_t k = 0; outputs && k < pp->noutputs; k++) fold(outputs[k]);
				sig ^= outputs ? 1 : 0;
				if (sig != pl->out_sig || !pl->out_sig_ok) {
					pl->out_at.clear();
					for (uint32_t k = 0; outputs && k < pp->noutputs; k++)
						if (outputs[k] && outputs[k]->dl_tensor.data) pl->out_at.insert((const char *)outputs[k]->dl_tensor.data + outputs[k]->dl_tensor.byte_offset);
					pl->out_sig = sig; pl->out_sig_ok = true;
				}
				for (uint32_t j = 0; j < pp->ninputs; j++) {
					const DLManagedTensorVersioned *t = inputs ? inputs[j] : nullptr;
					if (!t || !t->dl_tensor.data || !pl->out_at.count((const char *)t->dl_tensor.data + t->dl_tensor.byte_offset)) continue;
					sig = (sig ^ j) * 0x9e3779b97f4a7c15ull;
					fold(t);
				}
			}
			const bool known = pl->in_place_sig_ok && pl->in_place_sig == sig;
			std::unique_ptr<bool[]> ip;
			std::set<std::string> on;
			std::map<int32_t, std::pair<int32_t, std::string>> pairs;
			if (outputs && !known) {
				pl->in_place_searches++;
				/* (perf2) the name of the last device met: device_name_of() asks every backend for its devices, twice for each result written in
				 * place (a Trainer's step: some 900 calls, 0.5 ms of every step) */
				DLDevice named_dev{};
				bool named = false;
				std::string dev_name;
				std::unordered_map<const void *, uint32_t> at;
				std::vector<int32_t> in_step(pp->ninputs, -1);
				for (uint32_t i = 0; i < pp->nsteps; i++) if (pp->steps[i].kind == SK_STEP_INPUT && pp->steps[i].index >= 0 && (uint32_t)pp->steps[i].index < pp->ninputs) in_step[pp->steps[i].index] = (int32_t)i;
				for (uint32_t j = 0; j < pp->ninputs; j++) if (inputs && inputs[j] && inputs[j]->dl_tensor.data) at.emplace((const char *)inputs[j]->dl_tensor.data + inputs[j]->dl_tensor.byte_offset, j);
				for (uint32_t k = 0; k < pp->noutputs && !at.empty(); k++) {
					const DLManagedTensorVersioned *o = outputs[k];
					if (!o || !o->dl_tensor.data) continue;
					auto it = at.find((const char *)o->dl_tensor.data + o->dl_tensor.byte_offset);
					if (it == at.end()) continue;
					const DLDevice &a = inputs[it->second]->dl_tensor.device, &b = o->dl_tensor.device;
					if (a.device_type != b.device_type || a.device_id != b.device_id) continue;
					if (!ip) ip.reset(new bool[pp->nsteps + 1]());
					ip[pp->outputs[k]] = true;
					if (!named || named_dev.device_type != b.device_type || named_dev.device_id != b.device_id) { named_dev = b; dev_name = device_name_of(b); named = true; }
					on.insert(dev_name);
					pairs[(int32_t)pp->outputs[k]] = { in_step[it->second], dev_name };
				}
			}
			if (getenv("SKEIN_PLACE_DEBUG") && !pl->placed) { uint32_t nd = 0; for (uint32_t k = 0; outputs && k < pp->noutputs; k++) nd += outputs[k] != nullptr; fprintf(stderr, "placement: first run, %u of %u results with destinations\n", nd, pp->noutputs); }
			if (outputs && pl->out_dev.empty()) {   /* (widen round 11) where the destinations are (a stage elsewhere moves its results there every run) */
				for (uint32_t k = 0; k < pp->noutputs; k++) {
					const DLManagedTensorVersioned *o = outputs[k];
					if (o && o->dl_tensor.data) pl->out_dev[(int32_t)pp->outputs[k]] = device_is_host(o->dl_tensor.device) ? std::string() : device_name_of(o->dl_tensor.device);
				}
			}
			if (outputs && !pl->out_away) {   /* (destinations in a GPU's memory: a host stage makes those results and copies them through the host) */
				std::unique_ptr<bool[]> aw(new bool[pp->nsteps + 1]());
				bool anyw = false;
				for (uint32_t k = 0; k < pp->noutputs; k++) {
					const DLManagedTensorVersioned *o = outputs[k];
					if (!o || device_is_host(o->dl_tensor.device) || !gpu_memory(pl, o->dl_tensor.device)) continue;
					aw[pp->outputs[k]] = anyw = true;
				}
				if (anyw) pl->out_away = std::move(aw);
			}
			bool same = known || (!ip == !pl->in_place && on == pl->in_place_on && pairs == pl->in_place_in);
			for (uint32_t i = 0; !known && same && ip && i < pp->nsteps; i++) same = ip[i] == pl->in_place[i];
			pl->in_place_sig = sig; pl->in_place_sig_ok = same;
			if (!same) {
				if (getenv("SKEIN_PLACE_DEBUG")) { std::string w; for (const std::string &d : on) w += " " + d; fprintf(stderr, "placement: results written into inputs' memory: %s%s%s\n", ip ? "on" : "none", w.c_str(), pl->placed ? " (placed again)" : ""); }
				pl->in_place = std::move(ip); pl->in_place_on = on; pl->in_place_in = std::move(pairs);
				pl->prepared.clear();   /* (the stages an estimate prepared were begun without these results: stage_options()) */
				need = true;
			}
		}
		if (!need && pl->dims.empty() && !p->ndim_ranges && observed_extent(pl, inputs) > pl->planned_extent) need = true;
		if (need) { CompilingInRun cr; st = make_placement(pl, inputs, scalars); }
		if (need && st != SK_OK) return st;
		if (need && !pl->replay.empty()) {   /* (round 99) a recorded plan replayed: the stages it had, on the same targets */
			skj *d = skj_parse(placement_record(pl, nullptr, nullptr).c_str());
			std::string now = d ? skj_json(skj_get(d, "stages"), nullptr) : "";
			skj_free(d);
			if (now != pl->replay) return pfail(SK_E_STATE, "deterministic: the recorded plan was not reproduced: its stages were %.500s; placed now %.500s", pl->replay.c_str(), now.c_str());
		}
		for (auto &s : pl->stages) stages.push_back(s.get());
	}
	auto t0 = std::chrono::steady_clock::now();
	if (Stage *one = whole_program_stage(pl, inputs)) {
		if (one->t->kind != PL_CPU) {
			for (uint32_t k = 0; k < p->ninputs; k++) if (device_is_host(inputs[k]->dl_tensor.device)) pl->hd_bytes += dl_bytes(inputs[k]);
			for (uint32_t k = 0; k < p->noutputs; k++) if (outputs[k] && device_is_host(outputs[k]->dl_tensor.device)) pl->hd_bytes += dl_bytes(outputs[k]);
		}
		clear_error();
		std::vector<sk_scalar> own_scalars;
		std::vector<const DLManagedTensorVersioned *> own_params;
		const bool defer = tl_defer_placed && one->be->b.struct_size >= offsetof(sk_backend, run_deferred) + sizeof(one->be->b.run_deferred) && one->be->b.run_deferred;   /* (a deferred call: the backend returns once the work is queued, when its results stay on its device) */
		st = (defer ? one->be->b.run_deferred : one->be->b.run)(one->be->b.state, one->plan, params_of(one, p, params, own_params), inputs, scalars_of(one, p, scalars, own_scalars), outputs);
		if (st == SK_OK) {
			if (one->t->kind != PL_CPU && tl_run_graph) {   /* (residency) the host tensors this run was bound to */
				DLDevice dev;
				if (device_of_name(one->t->device, &dev))
					residency_note({ tl_run_graph->ctx, tl_run_graph, pl, pl->runs.load() + 1, dev, one->t->name }, inputs, p->ninputs, outputs, p->noutputs);
			}
			pl->whole_runs++;
			if (!pl->runs++) measure_stages(pl, true);
			release_over_cap(pl);
			pl->run_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
			return SK_OK;
		}
		/* the general path below: what the backend does not run (empty tensors ...) on the host, a failed device left out. Not an error of the
		 * run's values (an index out of range, an integer past what the device computes exactly): the general path ran the stage again with
		 * its inputs uploaded first, where the backend's checks of host inputs did not see them (round 73: take() of index 254 gave 0) */
		if (st != SK_E_UNSUPPORTED && st != SK_E_BACKEND && st != SK_E_DEVICE && st != SK_E_OUT_OF_MEMORY) return st;
		clear_error();
	}
	std::vector<bool> done_out(p->noutputs, false);
	uint64_t moves0 = pl->moves.load(), bytes0 = pl->moved_bytes.load(), ns0 = pl->move_ns.load();
	Env env;
	env.v.assign(p->nsteps, nullptr);
	for (uint32_t si = 0; si < stages.size(); si++) {
		auto ts = std::chrono::steady_clock::now();
		if ((st = run_stage(pl, stages, si, params, inputs, scalars, outputs, done_out, env)) == SK_OK) {
			if (stages[si]->runs++)   /* the first run (compiling, warming up) is not counted */
				stages[si]->ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ts).count();
			continue;
		}
		/* a stage that failed on a GPU: the placement without it, and the run again */
		pl_target *t = stages[si]->t;
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: stage %u of %zu on %s failed (%d): %s\n", si, stages.size(), t->name, (int)st, last_error()->message);
		std::lock_guard<std::recursive_mutex> g(pl->mu);
		size_t alive = 0;
		for (auto &x : pl->targets) if (!x->failed) alive++;
		if ((st == SK_E_BACKEND || st == SK_E_DEVICE || st == SK_E_OUT_OF_MEMORY) && t->kind != PL_CPU && alive > 1 && !stages[si]->host_take && p->deterministic > 0 && !pl->replan)
		{
			std::string msg = last_error()->message;
			return fail(st, "deterministic: a stage on %s failed (%s); the plan is not placed again without it (the policy key replan allows that, with a warning)", t->name, msg.c_str());
		}
		if ((st == SK_E_BACKEND || st == SK_E_DEVICE || st == SK_E_OUT_OF_MEMORY) && t->kind != PL_CPU && alive > 1 && !stages[si]->host_take) {
			std::string msg = last_error()->message;
			sk_status orig = st;
			/* out of memory: every target on that physical device (the same card through another backend has the same memory) */
			std::vector<pl_target *> out_now;
			for (auto &x : pl->targets)
				if (!x->failed && (x.get() == t || (orig == SK_E_OUT_OF_MEMORY && t->phys[0] && strcmp(t->phys, "host") && !strcmp(x->phys, t->phys)))) { x->failed = true; out_now.push_back(x.get()); }
			if (make_placement(pl, inputs, scalars) != SK_OK) {   /* nothing fits without it: the first failure is the error */
				for (pl_target *x : out_now) x->failed = false;
				if (orig == SK_E_OUT_OF_MEMORY) return fail(SK_E_DOES_NOT_FIT, "The program does not fit the devices as they are now: %s", msg.c_str());   /* (archs round 9) */
				return fail(orig, "%s", msg.c_str());
			}
			phint(SK_HINT_WARNING, "A stage of the placement failed on %s (%.300s); the model is placed again without it%s", t->name, msg.c_str(),
				out_now.size() > 1 ? " and without the other targets on the same physical device" : "");
			return run_placed(pl, params, inputs, scalars, outputs);
		}
		if (st == SK_E_OUT_OF_MEMORY) { std::string m = last_error()->message; return fail(SK_E_DOES_NOT_FIT, "The program does not fit the devices as they are now: %s", m.c_str()); }   /* (memory round) no other device to place it on: a refusal, not a run-time error */
		return st;
	}
	{
		std::map<int32_t, std::vector<DLManagedTensorVersioned *>> shared;   /* a value returned as several outputs: views that share it */
		std::vector<int32_t> oslot(p->outputs, p->outputs + p->noutputs);   /* (compiler round 20) the step each result is (PPlan::out_alias); -1: an input or a captured tensor as it is (as_is) */
		std::vector<const DLManagedTensorVersioned *> as_is(p->noutputs, nullptr);
		for (uint32_t k = 0; k < p->noutputs; k++)
			for (auto it = pl->out_alias.find(oslot[k]); it != pl->out_alias.end() && !as_is[k]; it = pl->out_alias.find(oslot[k])) {
				if (it->second.first == ALIAS_PARAM) as_is[k] = params[it->second.second];
				else if (p->steps[oslot[k] = it->second.second].kind == SK_STEP_INPUT) as_is[k] = inputs[p->steps[oslot[k]].index];
				if (as_is[k]) oslot[k] = -1;
			}
		for (uint32_t k = 0; k < p->noutputs; k++) {
			if (done_out[k]) continue;   /* written in place by its stage */
			if (as_is[k]) {   /* (the caller's own tensor: copied into a destination, else a view of it, as a plan of one backend returns it) */
				if (!outputs[k]) outputs[k] = view_of(as_is[k], [](void *) {}, nullptr);
				else if ((st = copy_any(nullptr, outputs[k], as_is[k], "output")) != SK_OK) return st;
				continue;
			}
			int32_t slot = oslot[k];
			DLManagedTensorVersioned *v = env.v[slot];
			if (!v && !shared.count(slot)) return pfail(SK_E_INTERNAL, "placement: output %u of the program was not produced", k);
			if (outputs[k]) {
				const DLManagedTensorVersioned *src = v ? v : shared[slot].back();
				if (device_is_host(src->dl_tensor.device) != device_is_host(outputs[k]->dl_tensor.device)) pl->hd_bytes += dl_bytes(src);
				if ((st = copy_any(nullptr, outputs[k], src, "output")) != SK_OK) return st;
				continue;
			}
			if (!shared.count(slot)) {
				int uses = 0;
				for (uint32_t j = 0; j < p->noutputs; j++) if (oslot[j] == slot && !outputs[j]) uses++;
				shared_view(v, uses, shared[slot]);
				env.v[slot] = nullptr;
			}
			outputs[k] = shared[slot].back();
			shared[slot].pop_back();
		}
	}
	if (!pl->runs++) measure_stages(pl, true);
	release_over_cap(pl);
	pl->run_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
	if (getenv("SKEIN_PLACE_DEBUG"))
		fprintf(stderr, "placement run: %zu stages, %.2f ms; %" PRIu64 " hand-overs through the host, %.1f KB, %.3f ms\n", stages.size(),
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), pl->moves.load() - moves0, (double)(pl->moved_bytes.load() - bytes0) / 1024.0, (double)(pl->move_ns.load() - ns0) / 1e6);
	return SK_OK;
}

/* ---- the placer as a backend ---- */

sk_status p_compile(void *, const sk_program *p, const char *const *options, size_t n, void **plan_out)
{
	/* (0.1.0-beta2) an output no stage computes (an input, a captured tensor or a constant as it is): declined, as no stage would hand it back
	 * ("output 0 of the program was not produced"); a default device falls back to its CPU device or the reference backend */
	for (uint32_t k = 0; k < p->noutputs; k++) {
		const sk_step &o = p->steps[p->outputs[k]];
		if (o.kind != SK_STEP_OP || o.op == SKOP_CONSTANT)
			return fail(SK_E_UNSUPPORTED, "placement: output %u is %s as it is, which no stage computes", k, o.kind == SK_STEP_INPUT ? "an input" : o.kind == SK_STEP_PARAM ? "a captured tensor" : "a constant");
	}
	std::unique_ptr<PPlan> pl(new PPlan());

	pl->prog = p;
	for (uint32_t i = 0; i < p->nparams && p->params; i++) {
		pl->params.push_back(p->params[i]);
		pl->param_paths.push_back(p->param_paths ? p->param_paths[i] : nullptr);
		pl->param_offsets.push_back(p->param_offsets ? p->param_offsets[i] : 0);
	}
	for (size_t i = 0; i < n; i++) {
		std::string o = options[i], k = opt_key_of(o), v = opt_val_of(o);
		if (k == "__backend") { skj *x = skj_parse(v.c_str()); pl->deflt = x->kind == SKJ_STR ? x->str : ""; skj_free(x); continue; }
		if (k == "__default_fallback") { pl->warned = true; continue; }   /* (0.1.0-beta2: a default device's fallback: explain()'s event says what moved; no warning about the CPU) */
		if (k == "__replay") { skj *x = skj_parse(v.c_str()); pl->replay = skj_json(x, nullptr); skj_free(x); continue; }   /* (round 99: the stages a recorded plan had) */
		if (k == "__replan") { pl->replan = true; continue; }   /* (round 99: the policy key replan) */
		if (k == "require_kernels") { pl->require_kernels = v == "true" || v == "1"; continue; }
		if (!is_place_key(k)) { pl->rest.push_back(o); continue; }
		skj *x = skj_parse(v.c_str());
		/* (a key given twice, the spec's devices and its options (sk_graph_with_backend()): the later counts, the earlier freed; it leaked at every compile, LSan) */
		auto keep = [x](skj *&slot) { skj_free(slot); slot = x; };
		if (k == "project_caps") { keep(pl->project_caps); continue; }
		if (k == "project_cache") { pl->cache_dir = x->kind == SKJ_STR ? x->str : ""; skj_free(x); continue; }
		if (k == "devices") keep(pl->devices);
		else if (k == "pins") keep(pl->pins);
		else if (k == "stage_options") {
			for (skj *b = x->kind == SKJ_OBJ ? x->child : nullptr; b; b = b->next)
				for (skj *e = b->kind == SKJ_OBJ ? b->child : nullptr; e; e = e->next) {
					char num[64];
					snprintf(num, sizeof num, "%.17g", e->num);
					std::string v = e->kind == SKJ_BOOL ? (e->b ? "true" : "false") : e->kind == SKJ_NUM ? num : e->kind == SKJ_STR ? "\"" + std::string(e->str) + "\"" : "null";
					pl->stage_opts[b->key].push_back(std::string(e->key) + "=" + v);
				}
			skj_free(x);
		}
		else if (k == "profile") keep(pl->profile_opt);
		else if (k == "workload") keep(pl->workload);
		else if (k == "simulate") keep(pl->simulate);
		else if (k == "keep_apart") { pl->keep_apart = skj_true(x); skj_free(x); }
		else if (k == "dimensions") {
			if (x->kind != SKJ_OBJ) { skj_free(x); return pfail(SK_E_VALUE, "The option 'dimensions' maps names to [min, opt, max]"); }
			keep(pl->dims_doc);
			for (skj *e = x->child; e; e = e->next) {
				int64_t r[3] = { 0, 0, 0 };
				int q = 0;
				for (skj *y = e->kind == SKJ_ARR ? e->child : nullptr; y && q < 3; y = y->next) r[q++] = (int64_t)y->num;
				pl->dims.push_back({ e->key, r[0], r[1], r[2] });
			}
		} else if (k == "placement") {
			std::string m = x->kind == SKJ_STR ? x->str : "";
			skj_free(x);
			if (m == "auto") pl->mode = PL_PLACE_AUTO; else if (m == "pipeline") pl->mode = PL_PLACE_PIPELINE; else if (m == "single") pl->mode = PL_PLACE_SINGLE; else if (m == "replicate") pl->mode = PL_PLACE_REPLICATE;
			else return pfail(SK_E_VALUE, "The option 'placement' must be auto, pipeline, single or replicate, got '%s'", m.c_str());
		} else skj_free(x);
	}
	*plan_out = pl.release();
	return SK_OK;
}

void p_free(void *, void *plan) { delete (PPlan *)plan; }

sk_status p_run_deferred(void *, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	struct Flag { Flag() { tl_defer_placed = true; } ~Flag() { tl_defer_placed = false; } } flag;
	return run_placed((PPlan *)plan, params, inputs, scalars, outputs);
}

sk_status p_run(void *, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	return run_placed((PPlan *)plan, params, inputs, scalars, outputs);
}

/* asynchronous: the same run on a thread of its own */
/* Asynchronous runs: a plan of one stage (a replica, or one target) is the run of that stage's backend, asynchronous as it makes it
 * (a backend may upload on the caller's thread and execute on its own: device memory cannot be allocated from any thread). Plans of
 * several stages run synchronously (pipelining is not done). */
sk_status p_run_async(void *, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, sk_completion *done)
{
	PPlan *pl = (PPlan *)plan;
	Stage *st = nullptr;
	{
		std::lock_guard<std::recursive_mutex> g(pl->mu);
		if (!pl->resolved) return SK_E_UNSUPPORTED;   /* the first run plans (warnings and errors belong to the synchronous run) */
		if (pl->mode == PL_PLACE_REPLICATE) {
			if (pl->reps.empty()) return SK_E_UNSUPPORTED;
			uint32_t i = pl->rep_next.fetch_add(1) % (uint32_t)pl->reps.size();
			pl = pl->reps[i].get();
		}
	}
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	if (!pl->placed || !(st = whole_program_stage(pl, inputs)) || !st->be->b.run_async || !scalars_in_order(st, pl->prog) || !params_in_order(st, pl->prog)) return SK_E_UNSUPPORTED;   /* (the call returns before the run: no scalars of its own to keep) */
	pl->async_runs++;
	return st->be->b.run_async(st->be->b.state, st->plan, params, inputs, scalars, outputs, done);
}

} // namespace

/* the stages of the current placement of a placed plan, for the memory accounting of projects (project.cpp): per stage its target, its compiled
 * plan (NULL: not compiled yet) and the placement's estimate of what it holds there; stages the host takes over are left out */
/* projects (step 8): what a placement of the program would take per run with `caps` ({"<physical device>": bytes}) in place of a project's,
 * planned only (no stage compiled): seconds by the placement's own estimate (its transfers included); per physical device its link, B/s, and
 * the bytes the plan puts there (the workspace, of which: the backend's own memory there, once per device; working: the largest activations of
 * a stage there, what a backend that shares its working memory between plans holds once) */
sk_status placement_estimate(const Prog &prog, const std::vector<sk_scalar> &scalars, const std::vector<std::string> &opts, const std::string &caps, double *seconds,
	std::map<std::string, double> *links, std::map<std::string, uint64_t> *bytes, std::map<std::string, uint64_t> *workspace, std::map<std::string, uint64_t> *working)
{
	RunGraph rg(nullptr);   /* (archs round 9) an estimate of the program as such, not of what the project holds now (and project_caps() asks for it under the project's lock) */
	std::vector<std::string> o;
	for (const std::string &x : opts) if (x.compare(0, 13, "project_caps=") != 0) o.push_back(x);
	if (!caps.empty()) o.push_back("project_caps=" + caps);
	std::vector<const char *> ov;
	for (const std::string &x : o) ov.push_back(x.c_str());
	Prog q;   /* (a Prog, not a bare sk_program: the planner finds the steps' expressions through it, prog_of(); its steps stay prog's) */
	q.p = prog.p;
	q.step_expr = prog.step_expr;
	q.p.params = prog.params.data();
	q.p.param_paths = prog.param_paths.data();
	q.p.param_offsets = prog.param_offsets.data();
	q.p.nparams = (uint32_t)prog.params.size();
	/* (widen round 7) the policy of the graph's options, as plan_for() applies it: prog's own is that of whichever plan was made of it last, or
	 * none (prefer unset, fused kernels off). Without it, the claims that depend on it (attention and attention_grad need fused kernels) were
	 * refused here, and the arrangement counted a LoRA step's attention as its decomposition over [B, H, T, T] */
	if (!apply_policy_of(opts, q.p)) return last_status();
	void *plan = nullptr;
	sk_status st = p_compile(nullptr, &q.p, ov.data(), ov.size(), &plan);
	if (st != SK_OK) return st;
	std::unique_ptr<PPlan> pl((PPlan *)plan);
	if ((st = resolve(pl.get())) != SK_OK) return st;
	AllowCtx ac;
	pl_place_in in;
	std::vector<uint64_t> cp;
	std::vector<int64_t> dmax, dtyp;
	pl_plan_out out;
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	if ((st = plan_placement(pl.get(), nullptr, scalars.empty() ? nullptr : scalars.data(), out, ac, in, cp, pl->mode == PL_PLACE_REPLICATE ? PL_PLACE_SINGLE : pl->mode, dmax, dtyp)) != SK_OK) return st;
	*seconds = out.time_s;
	if (bytes) {   /* what the plan puts on each physical device: its stages' weights, state and activations, the values kept there, and the
		            * workspace once per device (the backend's own memory there, not one per stage: round 53) */
		std::map<std::string, uint64_t> ws;
		for (uint32_t i = 0; i < out.n; i++) if (out.st[i].dev && !out.st[i].host_take) {
			(*bytes)[out.st[i].dev->phys] += out.st[i].weights + out.st[i].state + out.st[i].acts;
			uint64_t &w = ws[out.st[i].dev->phys];
			if (out.st[i].workspace > w) w = out.st[i].workspace;
			if (working) { uint64_t &a = (*working)[out.st[i].dev->phys]; if (out.st[i].acts > a) a = out.st[i].acts; }
		}
		for (auto &w : ws) (*bytes)[w.first] += w.second;
		if (workspace) *workspace = ws;
		for (uint32_t i = 0; i < out.nres; i++) if (out.res[i].dev) (*bytes)[out.res[i].dev->phys] += out.res[i].bytes;
	}
	if (links) for (auto &t : pl->targets) { pl_prof pf; pl_profile_for(t.get(), pl->profile_doc, &pf, nullptr, nullptr); (*links)[t->phys] = pf.link; }
	pl_place_free(&out);
	return SK_OK;
}

bool same_placement(void *plan)
{
	const PPlan *o = (const PPlan *)plan, *me = tl_placing;
	if (!o || !me || !o->prog || !me->prog) return false;
	if (o == me) return true;   /* (make_placement() frees its stages before it makes the new ones: nothing of them is held then) */
	const sk_program *a = o->prog, *b = me->prog;   /* (a plan of its own, Project::placement()'s, or another copy of the recipe: the same steps on the same captured tensors) */
	if (a == b) return true;
	if (a->nsteps != b->nsteps || a->nparams != b->nparams || a->noutputs != b->noutputs || o->params.size() != me->params.size()) return false;
	for (size_t k = 0; k < o->params.size(); k++) {
		const DLManagedTensorVersioned *x = o->params[k], *y = me->params[k];
		if (!x != !y || (x && (const uint8_t *)x->dl_tensor.data + x->dl_tensor.byte_offset != (const uint8_t *)y->dl_tensor.data + y->dl_tensor.byte_offset)) return false;
	}
	for (uint32_t i = 0; i < a->nsteps; i++) {
		const sk_step &x = a->steps[i], &y = b->steps[i];
		if (x.kind != y.kind || x.op != y.op || x.index != y.index || x.dtype != y.dtype || x.ndim != y.ndim || x.noperands != y.noperands || x.niv != y.niv) return false;
		if (x.ndim > 0 && (!x.dims != !y.dims || (x.dims && memcmp(x.dims, y.dims, x.ndim * sizeof(int64_t))))) return false;
		if (x.noperands && memcmp(x.operands, y.operands, x.noperands * sizeof(int32_t))) return false;
		if (x.niv && memcmp(x.iv, y.iv, x.niv * sizeof(int64_t))) return false;
	}
	return true;
}

bool placed_stages(void *plan, std::vector<PlacedStage> &out, bool try_only)
{
	PPlan *pl = (PPlan *)plan;
	out.clear();
	std::unique_lock<std::recursive_mutex> g(pl->mu, std::defer_lock);
	if (try_only) { if (!g.try_lock()) return false; } else g.lock();
	if (!pl->placed) return true;
	for (uint32_t i = 0; i < pl->out.n; i++) {
		const pl_stage &ps = pl->out.st[i];
		if (ps.host_take || !ps.dev) continue;
		PlacedStage x;
		x.target = ps.dev->name;
		x.device = ps.dev->device;
		x.phys = ps.dev->phys;
		x.total = ps.dev->mem_total;
		x.w = ps.weights; x.s = ps.state; x.a = ps.acts; x.ws = ps.workspace;
		if (i < pl->stages.size() && pl->stages.size() == pl->out.n) {
			x.be = pl->stages[i]->be; x.plan = pl->stages[i]->plan;
			if (x.plan) for (int32_t k : pl->stages[i]->sub.param_src)
				if (k >= 0 && (size_t)k < pl->params.size() && pl->params[k]) x.params.push_back((const uint8_t *)pl->params[k]->dl_tensor.data + pl->params[k]->dl_tensor.byte_offset);
		}
		out.push_back(x);
	}
	return true;
}

BackendRec placer_rec = [] {
	BackendRec r;
	memset(&r.b, 0, sizeof r.b);
	r.name = "placement";
	r.b.struct_size = sizeof r.b;
	r.b.name = "placement";
	r.b.flags = SK_BACKEND_CONST_PARAMS;
	r.b.compile = p_compile;
	r.b.free_plan = p_free;
	r.b.run = p_run;
	r.b.run_async = p_run_async;
	r.b.run_deferred = p_run_deferred;
	r.builtin = true;
	return r;
}();

bool placement_requested(const std::vector<std::string> &options)
{
	for (const std::string &o : options) if (opt_key_of(o) == "devices") return true;
	return false;
}

/* whether a placed program with symbolic dimensions is placed (and its stages compiled) for the shapes of each run: the backends of most devices
 * (ggml) compile fixed shapes only. Not a pipeline: its stages take the rows of a symbolic batch as they come */
bool placement_specialises(const std::vector<std::string> &options)
{
	for (const std::string &o : options) if (opt_key_of(o) == "placement" && opt_val_of(o).find("pipeline") != std::string::npos) return false;
	return true;
}

/* the backend of every device the option "devices" lists ("ggml:ggml-cuda:0", ...), when they share one and none is simulated; "" otherwise */
std::string placement_backend(const std::vector<std::string> &options)
{
	std::string one;
	bool ok = true;
	for (const std::string &o : options) {
		if (opt_key_of(o) == "simulate") return "";
		if (opt_key_of(o) != "devices") continue;
		skj *x = skj_parse(opt_val_of(o).c_str());
		for (skj *e = x && (x->kind == SKJ_OBJ || x->kind == SKJ_ARR) ? x->child : nullptr; e && ok; e = e->next) {
			std::string n = x->kind == SKJ_OBJ ? (e->key ? e->key : "") : e->kind == SKJ_STR ? e->str : "";
			size_t c = n.find(':');
			std::string b = c == std::string::npos ? "" : n.substr(0, c);
			if (b.empty() || !backend_find(b.c_str()) || (!one.empty() && b != one)) ok = false; else one = b;
		}
		skj_free(x);
	}
	return ok ? one : "";
}

/* placement(): the plan for these inputs (by program input; entries may be NULL) as JSON */
sk_status placement_json(void *plan, const DLManagedTensorVersioned *const *inputs, const std::vector<std::string> &names, std::string &json,
	const std::vector<char> *in_place, const std::set<std::string> *on, const std::vector<std::pair<int32_t, std::string>> *at)
{
	PPlan *pl = (PPlan *)plan;
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	sk_status st;
	if ((st = resolve(pl)) != SK_OK) return st;
	if (in_place && on && in_place->size() == pl->prog->noutputs) {   /* (widen round 10) a graph run on one device: its last run's results written into inputs */
		bool any = false;
		std::unique_ptr<bool[]> ip(new bool[pl->prog->nsteps + 1]());
		for (uint32_t k = 0; k < pl->prog->noutputs; k++) if ((*in_place)[k]) ip[pl->prog->outputs[k]] = any = true;
		pl->in_place = any ? std::move(ip) : nullptr;
		pl->in_place_on = any ? *on : std::set<std::string>();
		/* (cleanup) a report counts an input the run writes into as kept where the stage that reads it runs ("keep a state there and it is updated
		 * in place, never moved": its state is that stage's): host memory given for it (a caller sizing what it runs before its pools exist, the
		 * Generator's probe of zero-filled stand-ins) is written in place on that stage's device too. Before, only a stage on the host wrote it in
		 * place, and a card's stage of a slot pool's set_rows was laid out with a pool-sized copy of its result (qwen3_5-tiny, 16 slots: +0.5 MB of
		 * its 5.4 MB at a piece of 64 tokens) that the run, its pools on the card, never makes */
		const bool host_given = any && on->count("cpu");
		if (host_given) for (auto &t : pl->targets) if (!t->host) pl->in_place_on.insert(t->device);
		std::map<int32_t, std::pair<int32_t, std::string>> pairs;   /* (compiler round 14) and into which input each: stage_options() */
		if (any && at && at->size() == pl->prog->noutputs) {
			const sk_program *pp = pl->prog;
			std::vector<int32_t> in_step(pp->ninputs, -1);
			for (uint32_t i = 0; i < pp->nsteps; i++) if (pp->steps[i].kind == SK_STEP_INPUT && pp->steps[i].index >= 0 && (uint32_t)pp->steps[i].index < pp->ninputs) in_step[pp->steps[i].index] = (int32_t)i;
			for (uint32_t k = 0; k < pp->noutputs; k++) {
				const int32_t q = (*in_place)[k] ? (*at)[k].first : -1;
				if (q >= 0 && (uint32_t)q < pp->ninputs && in_step[q] >= 0) pairs[(int32_t)pp->outputs[k]] = { in_step[q], (*at)[k].second == "cpu" ? std::string() : (*at)[k].second };
			}
		}
		if (pairs != pl->in_place_in) { pl->in_place_in = std::move(pairs); pl->prepared.clear(); }   /* (stages prepared for other pairs: begun with other options) */
	}
	AllowCtx ac;
	pl_place_in in;
	std::vector<uint64_t> caps;
	std::vector<int64_t> dmax, dtyp;
	pl_plan_out out;
	std::vector<const char *> in_names;
	for (const std::string &n : names) in_names.push_back(n.c_str());
	st = plan_placement(pl, inputs, nullptr, out, ac, in, caps, pl->mode == PL_PLACE_REPLICATE ? PL_PLACE_SINGLE : pl->mode, dmax, dtyp);
	if (st != SK_OK) return st;
	/* (cleanup) what a run's plan made now would have on each stage's device ("available_now"): the plan above is a report's, made against the
	 * devices' memory (deterministic: not what other processes hold at this instant), and a caller that sizes what it runs next (the Generator's
	 * pools and a run's tokens) needs the room a run gets: room_of(), as set_rooms() gives a run's plan, within the cap (the report's "available"
	 * is at most that), less the device's fixed part, temporaries and the estimate's corrections. Asked before the compiled plan is swapped in:
	 * room_of() reads this placement's own stages (given back before a run's new ones are made). 0: the device does not say what is free */
	std::vector<std::pair<const pl_target *, uint64_t>> rooms_now;
	for (uint32_t i = 0; i < out.n; i++) {
		const pl_target *t = out.st[i].host_take ? pl->host.get() : out.st[i].dev;
		bool seen = false;
		for (const auto &r : rooms_now) seen |= r.first == t;
		if (!seen) rooms_now.emplace_back(t, room_of(pl, t));
	}
	/* (compiler round 8) a graph that has its stages compiled, asked under the limits and at the sizes they were made for: the report is of
	 * that plan, with what its stages measured. A plan made again after a run can differ (the measure of a stage after its first run is
	 * below its layout at compile, and a part of a measured block is taken as no larger than it: a checkpointed training step of
	 * Qwen3-0.6B at 2048 tokens was then cut in three), and the report was of stages that do not exist, their memory a guess beside what
	 * the devices held. Runs keep their compiled plan until the sizes or the limits change, and so does the report */
	const bool compiled = pl->placed && pl->out.n && !pl->stages.empty() && caps == pl->made_caps && in.extent == pl->planned_extent;
	if (compiled) std::swap(out, pl->out);
	else if (out.n) {   /* (gate fix) a plan not compiled yet whose one stage on a device is the one-device compile it stands for (a Generator's
		             * sizing probe): its weights are what that stage's plan, begun by the fit check, holds (the backend's figure: the decompositions'
		             * folded constants and the tables it makes of its own with the model's), out of the working memory its layout counted them in.
		             * The chunked gated delta rule's 80 KB of constants were in no figure of the weights */
		std::vector<int32_t> lst;
		std::vector<std::vector<int32_t>> sets, outs;
		stage_sets(pl->prog, out.step_stage, out.n, sets, outs, lst);
		for (uint32_t i = 0; i < out.n && i < sets.size(); i++) {
			if (out.st[i].host_take || !out.st[i].dev) continue;
			auto it = pl->prepared.find(stage_key(out.st[i].dev, sets[i], outs[i]));
			if (it == pl->prepared.end() || !it->second->whole || it->second->dry_w <= out.st[i].weights) continue;
			const uint64_t more = it->second->dry_w - out.st[i].weights;
			out.st[i].weights += more;
			out.st[i].acts -= std::min(out.st[i].acts, more);
		}
	}
	smart_str rep = {}, s = {}, ex = {};
	const sk_program *p = pl->prog;
	in.input_names = in_names.empty() ? nullptr : in_names.data();
	pl_place_report(&in, &out, &rep);
	pl_place_explain(&in, &out, &ex);
	for (auto &stp : pl->stages) for (auto &L : stp->lk) {   /* (round 67: the reading rate of each table looked up on the host, measured) */
		std::string r = "Its lookups in the table of " + tensor_what(L->param >= 0 && !pl->params.empty() ? pl->params[L->param] : nullptr) + " so far:" + lk_rate(L->runs, L->rows, L->bytes, L->first, L->last, L->ns) + "\n";
		smart_str_appends(&ex, r.c_str());
	}
	smart_str_appends(&s, "{\"stages\":[");
	for (uint32_t i = 0; i < out.n; i++) {
		std::vector<uint32_t> cnt(SKOP_COUNT, 0);
		bool first = true;
		const pl_target *t = out.st[i].host_take ? pl->host.get() : out.st[i].dev;
		smart_str_append_printf(&s, "%s{\"backend\":\"%s\",\"device\":\"%s\",\"target\":\"%s\",\"first_step\":%u,\"operations\":%u,\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 ",\"passed_on\":%" PRIu64 ",\"workspace\":%" PRIu64 ",\"available\":%" PRIu64 ",\"seconds\":%.17g,\"host_in_place\":%s,\"acts_live\":%" PRIu64 ",\"acts_exec\":%" PRIu64 ",\"acts_largest\":%" PRIu64 ",\"acts_largest_param_sized\":%" PRIu64 ",\"acts_decomp\":%" PRIu64 ",\"operations_counted\":%u",
			i ? "," : "", t->backend, t->simulated ? t->name : t->device, t->name, out.st[i].first, out.st[i].nsteps, out.st[i].weights, out.st[i].state, out.st[i].acts, out.st[i].cross_out, out.st[i].workspace,
			out.st[i].usable == UINT64_MAX ? (uint64_t)0 : out.st[i].usable, out.st[i].time, out.st[i].host_take ? "true" : "false", out.st[i].live, out.st[i].exec, out.st[i].largest, out.st[i].named, out.st[i].decomp, out.st[i].nops);
		smart_str_append_printf(&s, ",\"stable\":%" PRIu64 ",\"stable_state\":%" PRIu64 ",\"temporary\":%" PRIu64, out.st[i].weights + out.st[i].pstate, out.st[i].pstate, out.st[i].state - out.st[i].pstate + out.st[i].acts);   /* (memory round) what the stage holds between runs, and what only a run holds */
		{
			uint64_t now = out.st[i].usable == UINT64_MAX ? 0 : out.st[i].usable, room = 0;
			for (const auto &r : rooms_now) if (r.first == t) room = r.second;
			const uint64_t reserve = t->fixed + t->temps + t->plan_extra;
			if (room) now = std::min(now, room > reserve ? room - reserve : 0);
			smart_str_append_printf(&s, ",\"available_now\":%" PRIu64, now);
		}
		/* (memory round) 'temporary' is the guess until the stage is compiled, then what its backend measured ('temporary_guess' is the guess the plan was made with); relaxed: no plan fit the guess, the run was tried */
		smart_str_append_printf(&s, ",\"temporary_source\":\"%s\",\"temporary_guess\":%" PRIu64 ",\"relaxed\":%s", out.st[i].measured ? "measured" : "guess",
			out.st[i].state - out.st[i].pstate + out.st[i].acts_guess, pl->relaxed ? "true" : "false");
		{   /* (cleanup 3) what the stage's device holds besides the plans' buffers, as its backend says it of the stage's plan (null: not known, or not
			 * compiled yet): temporaries (the device's, shared by its plans) and the backend's fixed part (once a device) */
			sk_plan_memory k;
			const bool has = compiled && i < pl->stages.size() && pl->stages[i]->plan && plan_memory_of(pl->stages[i]->be, pl->stages[i]->plan, k);
			auto num = [](bool h, uint64_t v) { return h && v != SK_MEMORY_UNKNOWN ? std::to_string(v) : std::string("null"); };
			smart_str_append_printf(&s, ",\"temporaries\":%s,\"fixed\":%s", num(has, k.temporaries).c_str(), num(has, k.fixed).c_str());
		}
		if (out.st[i].reused) smart_str_append_printf(&s, ",\"weights_held\":%" PRIu64, out.st[i].reused);   /* (archs round 9) of its weights: held there for the project's other graphs already */
		/* (the compile time of the stage as the graph runs it: when the plan it runs is this one, after its first run) */
		if (i < pl->stages.size() && pl->stages.size() == out.n && pl->stages[i]->compile_ms >= 0) smart_str_append_printf(&s, ",\"compile_ms\":%.17g", pl->stages[i]->compile_ms);
		smart_str_appends(&s, ",\"op_counts\":{");
		for (uint32_t q = 0; q < p->nsteps; q++) if (out.step_stage[q] == (int32_t)i && p->steps[q].kind == SK_STEP_OP && p->steps[q].op != SKOP_RESULT) cnt[p->steps[q].op]++;
		for (int o = 0; o < SKOP_COUNT; o++) if (cnt[o]) { smart_str_append_printf(&s, "%s\"%s\":%u", first ? "" : ",", pl_op_name(o), cnt[o]); first = false; }
		smart_str_appends(&s, "}}");
	}
	/* per input: the stage that reads it first (where a caller keeps it: a state such as a key/value cache is then never moved) */
	smart_str_appends(&s, "],\"inputs\":{");
	{
		bool firsti = true;
		for (uint32_t i = 0; i < p->nsteps; i++) {
			const sk_step &in_s = p->steps[i];
			if (in_s.kind != SK_STEP_INPUT || in_s.index < 0 || (size_t)in_s.index >= names.size()) continue;
			int32_t stage = -1;
			for (uint32_t q = i + 1; q < p->nsteps && stage < 0; q++) {
				if (out.step_stage[q] < 0) continue;
				for (uint32_t j = 0; j < p->steps[q].noperands; j++) if (p->steps[q].operands[j] == (int32_t)i) { stage = out.step_stage[q]; break; }
			}
			if (stage < 0) continue;
			const pl_target *t = out.st[stage].host_take ? pl->host.get() : out.st[stage].dev;
			smart_str_append_printf(&s, "%s\"%s\":{\"stage\":%d,\"backend\":\"%s\",\"device\":\"%s\"}", firsti ? "" : ",", names[in_s.index].c_str(), stage, t->backend, t->simulated ? t->name : t->device);
			firsti = false;
		}
	}
	/* the stages that ran (the plan above is made again for these inputs): measured time, and how each named operation ran there */
	smart_str_appends(&s, "},\"ran\":[");
	for (size_t i = 0; i < pl->stages.size(); i++) {
		Stage *st = pl->stages[i].get();
		uint64_t r = st->runs.load() > 1 ? st->runs.load() - 1 : 0;
		uint64_t need = 0;   /* what the backend says the compiled stage needs on its device (its weights, its values; the tensors it is given aside) */
		uint64_t shared = 0;   /* of which shared with the other stages of the device (it holds the largest of these once) */
		if (st->plan && st->be->b.plan_memory && st->be->b.plan_memory(st->be->b.state, st->plan, &need) != SK_OK) need = 0;
		if (!st->plan || st->be->b.struct_size < offsetof(sk_backend, plan_memory_shared) + sizeof st->be->b.plan_memory_shared || !st->be->b.plan_memory_shared
			|| st->be->b.plan_memory_shared(st->be->b.state, st->plan, &shared) != SK_OK) shared = 0;
		uint64_t wup = 0, wsh = 0;   /* (memory round) what the backend's plan wrote to the device as weights, and the weights it shares with the device's other plans: the stable estimate's weights are held so */
		if (st->plan) {
			const std::string buf = plan_info_of(st->be->b, st->plan);
			if (skj *d = !buf.empty() ? skj_parse(buf.c_str()) : nullptr) {
				const skj *u = skj_get(d, "weights_uploaded"), *h = skj_get(d, "weights_shared");
				if (u && u->kind == SKJ_NUM) wup = (uint64_t)u->num;
				if (h && h->kind == SKJ_NUM) wsh = (uint64_t)h->num;
				skj_free(d);
			}
		}
		smart_str_append_printf(&s, "%s{\"target\":\"%s\",\"runs\":%" PRIu64 ",\"ms_per_run\":%.17g,\"backend_bytes\":%" PRIu64 ",\"backend_shared_bytes\":%" PRIu64 ",\"weights\":%" PRIu64 ",\"weights_uploaded\":%" PRIu64 ",\"weights_shared\":%" PRIu64 ",\"own_tensors\":%zu,\"named\":[", i ? "," : "", st->t->name, r, r ? (double)st->ns.load() / r / 1e6 : 0.0, need, shared,
			pl->stages.size() == pl->out.n ? pl->out.st[i].weights : (uint64_t)0, wup, wsh, st->sub.own_params.size());   /* (ternary round 8: its weights as estimated, its own tensors counted) */
		for (size_t k = 0; k < st->named.size(); k++) {
			smart_str_appends(&s, k ? ",\"" : "\"");
			for (const char *c = st->named[k].c_str(); *c; c++) { if (*c == '"' || *c == '\\') smart_str_appendc(&s, '\\'); smart_str_appendc(&s, (unsigned char)*c < 0x20 ? ' ' : *c); }
			smart_str_appendc(&s, '"');
		}
		smart_str_appends(&s, "]}");
	}
	uint64_t runs = pl->runs.load();
	smart_str_append_printf(&s, "],\"seconds\":%.17g,\"measured_profile\":%s,\"extent\":{\"typical\":%" PRIu64 ",\"max\":%" PRIu64 "},\"handover\":{\"runs\":%" PRIu64 ",\"transfers_per_run\":%.17g,\"bytes_per_run\":%.17g,\"ms_per_run\":%.17g,\"run_ms\":%.17g,\"host_device_bytes_per_run\":%.17g},\"report\":\"",
		out.time_s, out.measured ? "true" : "false", out.E_typ, out.E_max, runs, runs ? (double)pl->moves.load() / runs : 0.0, runs ? (double)pl->moved_bytes.load() / runs : 0.0,
		runs ? (double)pl->move_ns.load() / runs / 1e6 : 0.0, runs ? (double)pl->run_ns.load() / runs / 1e6 : 0.0, runs ? (double)pl->hd_bytes.load() / runs : 0.0);
	for (const char *c = rep.s ? ZSTR_VAL(rep.s) : ""; *c; c++) {
		if (*c == '"' || *c == '\\') { smart_str_appendc(&s, '\\'); smart_str_appendc(&s, *c); }
		else if (*c == '\n') smart_str_appends(&s, "\\n");
		else if ((unsigned char)*c < 0x20) smart_str_append_printf(&s, "\\u%04x", (unsigned char)*c);
		else smart_str_appendc(&s, *c);
	}
	smart_str_append_printf(&s, "\",\"host_memory\":{\"checks\":%" PRIu64 ",\"trims\":%" PRIu64 "}", host_checks.load(), host_trims.load());
	smart_str_appends(&s, ",\"explain\":[");
	{   /* one string per line */
		const char *c = ex.s ? ZSTR_VAL(ex.s) : "";
		bool open = false, any = false;
		for (; *c; c++) {
			if (!open) { smart_str_appends(&s, any ? ",\"" : "\""); open = any = true; }
			if (*c == '\n') { smart_str_appendc(&s, '"'); open = false; }
			else if (*c == '"' || *c == '\\') { smart_str_appendc(&s, '\\'); smart_str_appendc(&s, *c); }
			else if ((unsigned char)*c < 0x20) smart_str_append_printf(&s, "\\u%04x", (unsigned char)*c);
			else smart_str_appendc(&s, *c);
		}
		if (open) smart_str_appendc(&s, '"');
	}
	smart_str_appends(&s, "],\"lookups\":[");   /* round 67: the tables looked up on the host, with their reading rate as measured */
	{
		bool firstl = true;
		std::string dev;
		for (auto &o2 : pl->stages) if (!o2->host_take) { dev = o2->t->name; break; }
		for (auto &stp : pl->stages) for (auto &L : stp->lk) {
			const DLManagedTensorVersioned *tab = L->param >= 0 && !pl->params.empty() ? pl->params[L->param] : nullptr;
			smart_str_appends(&s, firstl ? "" : ",");
			smart_str_appends(&s, lk_json(tensor_what(tab), dl_bytes(tab), dev, L->runs, L->rows, L->bytes, L->first, L->last, L->ns).c_str());
			firstl = false;
		}
	}
	smart_str_appends(&s, "],\"beyond_estimate\":{");   /* per target: what its compiled stages needed beyond the plan's estimate (0: the estimate held) */
	for (size_t k = 0; k < pl->targets.size(); k++) smart_str_append_printf(&s, "%s\"%s\":%" PRIu64, k ? "," : "", pl->targets[k]->name, pl->targets[k]->plan_extra);
	smart_str_appends(&s, "},\"speeds\":{");   /* what the plan assumed of each target: the profile's, measured on first use, or the defaults by kind */
	for (size_t k = 0; k < pl->targets.size(); k++) {
		pl_target *t = pl->targets[k].get();
		pl_prof pf;
		pl_profile_for(t, pl->profile_doc, &pf, nullptr, nullptr);
		smart_str_append_printf(&s, "%s\"%s\":{\"source\":\"%s\",\"memory_gbps\":%.4g,\"link_gbps\":%.4g,\"f32_gflops\":%.4g,\"f16_gflops\":%.4g,\"run_us\":%.4g}", k ? "," : "", t->name,
			pf.measured ? "profile" : t->probe_bw > 0 ? "measured" : "defaults", pf.bw / 1e9, pf.link / 1e9, pf.tput[0] / 1e9, pf.tput[1] / 1e9, pf.run_ovh * 1e6);
	}
	smart_str_appends(&s, "},\"kept_apart\":[");
	for (uint32_t r = 0; r < out.nres; r++) {
		const sk_step &rs = p->steps[out.res[r].step];
		static const char *const roles[] = { "lookup", "updated", "converted", "other" };
		const char *nm = rs.kind == SK_STEP_INPUT && rs.index >= 0 && (size_t)rs.index < names.size() ? names[rs.index].c_str() : "";
		smart_str_append_printf(&s, "%s{\"name\":\"", r ? "," : "");
		for (const char *c = nm; *c; c++) { if (*c == '"' || *c == '\\') smart_str_appendc(&s, '\\'); smart_str_appendc(&s, (unsigned char)*c < 0x20 ? ' ' : *c); }
		smart_str_append_printf(&s, "\",\"kind\":\"%s\",\"target\":\"%s\",\"bytes\":%" PRIu64 ",\"role\":\"%s\"}", rs.kind == SK_STEP_PARAM ? "weight" : "input", out.res[r].dev->name, out.res[r].bytes, roles[out.res[r].role]);
	}
	{
		double wo = out.nres ? out.base_time_s : out.time_s;
		if (std::isfinite(wo)) smart_str_append_printf(&s, "],\"without_kept_apart_seconds\":%.17g", wo); else smart_str_appends(&s, "],\"without_kept_apart_seconds\":null");
		smart_str_append_printf(&s, ",\"moved_bytes_per_run\":%" PRIu64 "}", out.moved_per_run);
	}
	json = ZSTR_VAL(s.s);
	smart_str_free(&s);
	smart_str_free(&rep);
	smart_str_free(&ex);
	if (compiled) std::swap(out, pl->out);   /* (the compiled plan back in its place; the one made now is freed) */
	pl_place_free(&out);
	return SK_OK;
}

std::string profile_fingerprint() { return fingerprint_all(); }
std::string device_identity(const std::string &name, const char *phys, bool local_host, uint64_t memory_bytes)
{
	return name + "|" + (local_host ? "host|" + std::to_string(host_memory_machine() >> 20) : std::string(phys ? phys : "") + "|" + std::to_string(memory_bytes >> 20));
}

std::string fingerprint_lacks(const std::string &saved, const std::string &now, const std::set<std::string> *devices)
{
	std::set<std::string> have;
	for (auto &d : identities(saved)) have.insert(d.second);
	for (auto &d : identities(now))
		if ((d.first.empty() || !devices || devices->count(d.first)) && !have.count(d.second)) return d.first.empty() ? d.second.substr(1) : d.second;   /* (the drivers' as written) */
	return "";
}

/* the stages of a placement for these inputs (by program input), for a pipeline (graph.cpp, pipeline_split): per step its stage (a gather in place on the
 * host goes with the stage after it), per stage its target's backend, device and compile options */
sk_status placement_split(void *plan, const DLManagedTensorVersioned *const *inputs, std::vector<int32_t> &step_stage, std::vector<SplitStage> &out_stages)
{
	PPlan *pl = (PPlan *)plan;
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	sk_status st;
	if ((st = resolve(pl)) != SK_OK) return st;
	if (pl->mode == PL_PLACE_REPLICATE) return pfail(SK_E_UNSUPPORTED, "replicate: a replica per device, no stages");
	AllowCtx ac;
	pl_place_in in;
	std::vector<uint64_t> caps;
	std::vector<int64_t> dmax, dtyp;
	pl_plan_out out;
	if ((st = plan_placement(pl, inputs, nullptr, out, ac, in, caps, pl->mode, dmax, dtyp)) != SK_OK) return st;
	std::vector<int32_t> to(out.n, -1);   /* plan stage -> pipeline stage */
	for (uint32_t i = 0; i < out.n; i++) {
		if (out.st[i].host_take) continue;
		const pl_target *t = out.st[i].dev;
		BackendRec *be = (BackendRec *)t->user;
		if (!be) { pl_place_free(&out); return pfail(SK_E_VALUE, "The simulated device '%s' cannot run a graph (it is for placement() only)", t->name); }
		SplitStage ss;
		ss.backend = be->name;
		ss.device = t->device;
		if (be->name == pl->deflt) ss.options = pl->rest;
		if (pl->stage_opts.count(be->name)) for (const std::string &o : pl->stage_opts[be->name]) ss.options.push_back(o);
		ss.options.push_back(std::string("device=\"") + t->device + "\"");
		to[i] = (int32_t)out_stages.size();
		out_stages.push_back(ss);
	}
	for (int32_t i = (int32_t)out.n - 1, next = (int32_t)out_stages.size() - 1; i >= 0; i--) { if (to[i] < 0) to[i] = next; else next = to[i]; }   /* (a gather on the host: with the stage after it) */
	step_stage.assign(pl->prog->nsteps, -1);
	for (uint32_t q = 0; q < pl->prog->nsteps; q++) if (out.step_stage[q] >= 0) step_stage[q] = to[out.step_stage[q]] >= 0 ? to[out.step_stage[q]] : 0;
	pl_place_free(&out);
	return SK_OK;
}


/* ---- round 67: lookup-only tables in host memory, for every graph ----
 *
 * Frode's rule: a captured tensor that a program only looks rows up in (pl_lookup_only(): every use a take along axis 0 with indices from the
 * inputs) stays in host memory, read where it is (a mapped file stays mapped); each run sends only the rows it looks up to the device. A rule
 * of the graph, not of the placement's estimate (which would keep the table with the work). A graph placed over several devices has it in the
 * planner (place.c); a graph compiled for one backend gets a front here: the program without those takes is what the backend compiles (each
 * take's value becomes an input of it), and before every run libskein copies the rows from the table into a host tensor that the backend
 * uploads with the other inputs. A backend whose device is host memory (the CPU, unified memory) has no front: there is nothing to keep out.
 * Per table the rows read and the bytes sent are counted as they happen. */

struct LookupFront {
	SubProg sub;                               /* what the backend compiles */
	struct Take { int32_t step, param, dtype = -1; std::vector<int32_t> inputs; std::vector<int64_t> shape; std::vector<int32_t> shape_cls; int32_t derived = -1; };   /* (compiler round 4) shape_cls: per axis of shape its class (-1 fixed) in a program made for a bound */   /* derived >= 0: the indices are an output of pre (the integer subgraph the front computes), not an input */   /* inputs: of its indices, concatenated along their first axis (tp round 2: a coalesced run's) */   /* dtype >= 0: the rows converted to it (a table read through a cast) */   /* per input of sub that is a lookup: the program's take, its table, the input of its indices */
	std::vector<int32_t> in_take;              /* per input of sub: an index into takes, or -1 (a program input) */
	std::vector<int32_t> in_index;             /* per input of sub: the program input (-1: a lookup) */
	std::vector<Take> takes;
	std::string device;                        /* the backend's device */
	struct Table { int32_t param; uint64_t bytes = 0, row_bytes = 0; int64_t rows = 0; std::string what; std::atomic<uint64_t> runs{0}, rows_read{0}, sent{0}, ns{0}; std::atomic<int64_t> first{0}, last{0}; std::atomic<bool> advised{false}; };   /* (advised: advise_random() given) */
	std::vector<std::unique_ptr<Table>> tables;
	std::vector<int32_t> table_of;             /* per take: its table */
	std::shared_ptr<Prog> prog;                /* (cleanup) sub as a Prog: each step with the expression of the program's step it comes from (a placement of one
	                                            * target plans this program: named operations' shapes and a stage's decompositions are made from them) */
	/* (archs2) indices computed from the inputs, constants and integer captured tensors alone (pl_lookup_only(): derived_ints): the subgraph that
	 * makes them is run here on the host by the reference backend (Int64 as the reference defines it: exact) before the rows are gathered. The device's
	 * program has none of it */
	SubProg pre;
	std::vector<int32_t> pre_in;               /* per input of pre: the program's input */
	void *pre_plan = nullptr;
	/* (compiler round 4) a program made for a bound: the program (its token count from a run's inputs), and pre's plans per count (pre at the bound
	 * is pre_plan; the reference backend runs the sizes of its program) */
	const sk_program *full = nullptr;
	std::mutex pre_mu;
	std::map<int64_t, std::pair<sk_sized_program *, void *>> pre_at;
	~LookupFront() { if (pre_plan) reference_backend.free_plan(nullptr, pre_plan); for (auto &kv : pre_at) { reference_backend.free_plan(nullptr, kv.second.second); sk_program_sized_free(kv.second.first); } }
};

FrontRun::~FrontRun() { for (DLManagedTensorVersioned *t : rows) if (t && t->deleter) t->deleter(t); }

/* the device a backend compiles for with these options (the option device, else its first); NULL: none */
const sk_backend_device *backend_device(BackendRec *be, const std::vector<std::string> &options)
{
	if (!be->b.devices) return nullptr;
	std::string dev;
	for (const std::string &o : options) if (opt_key_of(o) == "device") { dev = opt_val_of(o); if (dev.size() >= 2 && dev.front() == '"') dev = dev.substr(1, dev.size() - 2); }
	const sk_backend_device *ds = nullptr;
	size_t nd = 0;
	if (backend_devices(be, &ds, &nd) != SK_OK || !nd) { clear_error(); return nullptr; }
	int d = device_index(be, ds, nd, dev);
	return d >= 0 ? &ds[d] : nullptr;
}

/* (round 96) take step i reads a table that a device with SK_DEVICE_MAPPED_LOOKUPS reads where it is: a matrix of Float32, Float16 or BFloat16 (or
 * one cast to another of these) */
static bool mapped_table(const sk_program *p, int32_t i)
{
	int32_t tb = p->steps[i].operands[0];
	if (p->steps[tb].kind == SK_STEP_OP && p->steps[tb].op == SKOP_CAST && p->steps[tb].noperands == 1) tb = p->steps[tb].operands[0];
	const sk_step &t = p->steps[tb];
	/* (ternary round 3) a block-quantised table too, read through its dequantisation (the device's lookup dequantises the rows it takes) */
	if (!(t.kind == SK_STEP_PARAM && t.ndim == 2 && (t.dtype == SK_FLOAT32 || t.dtype == SK_FLOAT16 || t.dtype == SK_BFLOAT16 || (is_quant(t.dtype) && tb != p->steps[i].operands[0])))) return false;
	if (t.dims[0] < 0 || t.dims[1] < 0) return false;
	return (uint64_t)t.dims[0] * bytes_of(t.dtype, t.dims[1]) >= SK_MAPPED_LOOKUP_MIN_BYTES;   /* (smaller: the front) */
}

/* (archs2) the indices of a take are inputs of the program (reshaped, or a concatenation of inputs along the first axis: a coalesced run's), as opposed to a value the graph computes from them */
static bool indices_are_inputs(const sk_program *p, int32_t ix)
{
	while (p->steps[ix].kind == SK_STEP_OP && p->steps[ix].op == SKOP_RESHAPE) ix = p->steps[ix].operands[0];
	const sk_step &c = p->steps[ix];
	if (c.kind == SK_STEP_INPUT) return true;
	if (!(c.kind == SK_STEP_OP && c.op == SKOP_CONCAT && c.niv >= 1 && c.ndim >= 1 && (c.iv[0] == 0 || c.iv[0] + c.ndim == 0))) return false;
	for (uint32_t j = 0; j < c.noperands; j++) {
		int32_t q = c.operands[j];
		while (p->steps[q].kind == SK_STEP_OP && p->steps[q].op == SKOP_RESHAPE) q = p->steps[q].operands[0];
		if (p->steps[q].kind != SK_STEP_INPUT) return false;
	}
	return true;
}

/* (cleanup 6) take step i is read where its table is by a device with SK_DEVICE_MAPPED_LOOKUPS: a table it maps, at indices that are inputs (indices
 * computed in the graph: the front makes them) */
static bool mapped_take(const sk_program *p, int32_t i) { return mapped_table(p, i) && indices_are_inputs(p, p->steps[i].operands[1]); }

/* (cleanup 6) the one decision of which lookup-only tables device d reads where they are in host memory (sk_program.param_mapped): per captured
 * tensor 1 where the program only looks rows up in it (pl_lookup_only()) and every take of it is a mapped_take(); empty: none (a device without
 * SK_DEVICE_MAPPED_LOOKUPS, a device of host memory). The front (lookup_front_make), explain()'s words (lookup_kept_words) and the backend's
 * compile (graph.cpp, placement.cpp: set on the program it compiles) all read it; the ggml plugin had a copy of the rule */
std::vector<uint8_t> mapped_params(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_backend_device *d)
{
	std::vector<uint8_t> m;
	if (!p || !p->nparams || !params || !d || d->host_accessible || !(d->flags & SK_DEVICE_MAPPED_LOOKUPS)) return m;
	std::vector<uint8_t> take(p->nsteps + 1, 0), bad(p->nparams, 0);
	if (!pl_lookup_only(p, params, true, (bool *)take.data())) return m;
	m.assign(p->nparams, 0);
	auto table = [&](int32_t i) { int32_t tb = p->steps[i].operands[0]; if (p->steps[tb].kind == SK_STEP_OP && p->steps[tb].op == SKOP_CAST && p->steps[tb].noperands == 1) tb = p->steps[tb].operands[0]; return p->steps[tb].kind == SK_STEP_PARAM ? p->steps[tb].index : -1; };
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &st = p->steps[i];
		if (st.kind != SK_STEP_OP || st.op != SKOP_TAKE || st.noperands != 2) continue;
		const int32_t k = table((int32_t)i);
		if (k < 0 || (uint32_t)k >= p->nparams) continue;
		if (take[i] && mapped_take(p, (int32_t)i)) m[k] = 1; else bad[k] = 1;
	}
	bool any = false;
	for (uint32_t k = 0; k < p->nparams; k++) { if (bad[k]) m[k] = 0; any = any || m[k]; }
	if (!any) m.clear();
	return m;
}

/* the front of p for backend be (NULL: no table to keep out; on a device of host memory, none unless indices are derived from the inputs) */
LookupFront *lookup_front_make(BackendRec *be, const sk_program *p, const DLManagedTensorVersioned *const *params, const std::vector<std::string> &options)
{
	if (!p->nparams || !params) return nullptr;
	const sk_backend_device *d = backend_device(be, options);
	if (!d) return nullptr;
	std::vector<uint8_t> take(p->nsteps + 1, 0);
	if (!pl_lookup_only(p, params, true, (bool *)take.data())) return nullptr;
	/* (cleanup) a device of host memory reads its tables where they are, but not the indices a graph derives from its inputs by integer arithmetic (an
	 * n-gram hash's products and xors: ggml-cpu cannot prove them within Float32's 2^24, "mul of integers not proven"): the front makes those on the
	 * host by the reference backend, as for a card. Qwen4Exp on a CPU-only machine failed its slot of a failed sequence for want of it */
	if (d->host_accessible) {
		bool any_derived = false;
		for (uint32_t i = 0; i < p->nsteps; i++) {
			if (!take[i]) continue;
			if (indices_are_inputs(p, p->steps[i].operands[1])) take[i] = 0; else any_derived = true;
		}
		if (!any_derived) return nullptr;
	}
	const std::vector<uint8_t> mapped = mapped_params(p, params, d);   /* (round 96) the tables the backend reads where they are itself: no front for their takes */
	if (!mapped.empty())
		for (uint32_t i = 0; i < p->nsteps; i++) {
			if (!take[i]) continue;
			int32_t tb = p->steps[i].operands[0];
			if (p->steps[tb].kind == SK_STEP_OP && p->steps[tb].op == SKOP_CAST && p->steps[tb].noperands == 1) tb = p->steps[tb].operands[0];
			if (p->steps[tb].kind == SK_STEP_PARAM && mapped[p->steps[tb].index]) take[i] = 0;
		}
	/* the program without the takes: the steps the outputs need, not through a take */
	std::vector<bool> live(p->nsteps, false);
	for (uint32_t k = 0; k < p->noutputs; k++) live[p->outputs[k]] = true;
	for (int32_t i = (int32_t)p->nsteps - 1; i >= 0; i--) {
		if (!live[i] || take[i]) continue;
		const sk_step &st = p->steps[i];
		for (uint32_t j = 0; j < st.noperands; j++) live[st.operands[j]] = true;
		if (st.kind == SK_STEP_OP && st.op == SKOP_RESULT && st.noperands) live[st.operands[0]] = true;
	}
	bool any = false;
	for (uint32_t i = 0; i < p->nsteps; i++) if (take[i] && live[i]) any = true;
	if (!any) return nullptr;
	std::vector<int32_t> set, outs(p->outputs, p->outputs + p->noutputs);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &st = p->steps[i];
		if (!live[i] || take[i] || st.kind != SK_STEP_OP || st.op == SKOP_CONSTANT || st.op == SKOP_RESULT) continue;
		set.push_back((int32_t)i);
	}
	std::unique_ptr<LookupFront> f(new LookupFront());
	f->device = d->name;
	build_sub(p, set, outs, f->sub);
	if (p->ndim_classes) f->full = p;   /* (compiler round 4: the program made for a bound, alive while the plan is) */
	if (f->sub.outputs.size() != p->noutputs) return nullptr;   /* (an output the front would not produce: none should be) */
	SubProg &s = f->sub;
	std::vector<int32_t> pre_out;               /* the program's steps that are the derived indices (deduplicated below) */
	s.p.matmul_precision = p->matmul_precision; s.p.prefer = p->prefer; s.p.deterministic = p->deterministic; s.p.fused_kernels = p->fused_kernels; s.p.numerics = p->numerics;
	s.p.scalar_values = p->scalar_values;
	s.p.device = interned(d->name);
	for (int32_t ps : s.param_src) {
		s.params.push_back(params[ps]);
		s.param_paths.push_back(p->param_paths ? p->param_paths[ps] : nullptr);
		s.param_offsets.push_back(p->param_offsets ? p->param_offsets[ps] : 0);
	}
	for (int32_t src : s.in_src) {
		const sk_step &st = p->steps[src];
		if (st.kind == SK_STEP_INPUT) { f->in_take.push_back(-1); f->in_index.push_back(st.index); continue; }
		if (!take[src]) return nullptr;   /* (only the takes are left out) */
		LookupFront::Take t;
		t.step = src;
		int32_t tab = st.operands[0];
		if (p->steps[tab].kind == SK_STEP_OP && p->steps[tab].op == SKOP_CAST) { t.dtype = p->steps[tab].dtype; tab = p->steps[tab].operands[0]; }   /* (read through a cast: the rows converted) */
		t.param = p->steps[tab].index;
		int32_t ix = st.operands[1];
		bool reshaped = false;
		while (p->steps[ix].kind == SK_STEP_OP && p->steps[ix].op == SKOP_RESHAPE) { ix = p->steps[ix].operands[0]; reshaped = true; }
		if (!indices_are_inputs(p, st.operands[1])) {   /* (archs2) indices the graph computes from its inputs: made on the host first */
			t.derived = -1;
			for (size_t k = 0; k < pre_out.size(); k++) if (pre_out[k] == st.operands[1]) t.derived = (int32_t)k;
			if (t.derived < 0) { t.derived = (int32_t)pre_out.size(); pre_out.push_back(st.operands[1]); }
			reshaped = false;
		} else if (p->steps[ix].kind == SK_STEP_OP && p->steps[ix].op == SKOP_CONCAT) {   /* (tp round 2) a coalesced run's indices: one input per call (lookup_input()) */
			for (uint32_t j = 0; j < p->steps[ix].noperands; j++) {
				int32_t q = p->steps[ix].operands[j];
				while (p->steps[q].kind == SK_STEP_OP && p->steps[q].op == SKOP_RESHAPE) { q = p->steps[q].operands[0]; reshaped = true; }
				t.inputs.push_back(p->steps[q].index);
			}
		} else t.inputs.push_back(p->steps[ix].index);
		if (t.derived >= 0 && !t.inputs.empty()) return nullptr;
		bool known = st.ndim >= 0;
		for (int a = 0; known && a < st.ndim; a++) if (st.dims[a] < 0) known = false;
		if (known) t.shape.assign(st.dims, st.dims + st.ndim);
		if (known && st.dim_class) t.shape_cls.assign(st.dim_class, st.dim_class + st.ndim);
		else if (reshaped) return nullptr;   /* (reshaped indices of sizes not known here: the take stays in the program) */
		f->in_take.push_back((int32_t)f->takes.size());
		f->in_index.push_back(-1);
		int32_t tb = -1;
		for (size_t k = 0; k < f->tables.size(); k++) if (f->tables[k]->param == t.param) tb = (int32_t)k;
		if (tb < 0) {
			tb = (int32_t)f->tables.size();
			f->tables.emplace_back(new LookupFront::Table());
			LookupFront::Table &T = *f->tables.back();
			const DLManagedTensorVersioned *x = params[t.param];
			T.param = t.param;
			T.bytes = dl_bytes(x);
			T.rows = x->dl_tensor.ndim ? x->dl_tensor.shape[0] : 1;
			T.row_bytes = T.rows ? T.bytes / (uint64_t)T.rows : 0;
			T.what = tensor_what(x);
		}
		f->table_of.push_back(tb);
		f->takes.push_back(t);
	}
	if (!pre_out.empty()) {   /* the integer subgraph of the derived indices: every operation they depend on, run by the reference backend */
		std::vector<bool> need(p->nsteps, false);
		for (int32_t o : pre_out) need[o] = true;
		for (int32_t i = (int32_t)p->nsteps - 1; i >= 0; i--) if (need[i]) for (uint32_t j = 0; j < p->steps[i].noperands; j++) need[p->steps[i].operands[j]] = true;
		std::vector<int32_t> set;
		for (uint32_t i = 0; i < p->nsteps; i++) if (need[i] && p->steps[i].kind == SK_STEP_OP && p->steps[i].op != SKOP_CONSTANT && p->steps[i].op != SKOP_RESULT) set.push_back((int32_t)i);
		SubProg &q = f->pre;
		build_sub(p, set, pre_out, q);
		if (q.outputs.size() != pre_out.size()) return nullptr;
		q.p.matmul_precision = p->matmul_precision; q.p.prefer = p->prefer; q.p.deterministic = p->deterministic; q.p.fused_kernels = p->fused_kernels; q.p.numerics = p->numerics;
		q.p.scalar_values = p->scalar_values;
		for (int32_t ps : q.param_src) {
			q.params.push_back(params[ps]);
			q.param_paths.push_back(p->param_paths ? p->param_paths[ps] : nullptr);
			q.param_offsets.push_back(p->param_offsets ? p->param_offsets[ps] : 0);
		}
		for (int32_t src : q.in_src) {
			if (p->steps[src].kind != SK_STEP_INPUT) return nullptr;
			f->pre_in.push_back(p->steps[src].index);
		}
		if (reference_backend.compile(nullptr, &q.p, nullptr, 0, &f->pre_plan) != SK_OK) { clear_error(); return nullptr; }
	}
	if (const Prog *g = prog_of(p)) {
		auto fp = std::make_shared<Prog>();
		fp->p = s.p;
		fp->steps = s.steps;
		fp->p.steps = fp->steps.data();
		for (int32_t src : s.step_src) fp->step_expr.push_back(src >= 0 && (size_t)src < g->step_expr.size() ? g->step_expr[src] : nullptr);
		fp->params = s.params; fp->param_paths = s.param_paths; fp->param_offsets = s.param_offsets;
		f->prog = fp;
	}
	return f.release();
}

void lookup_front_free(LookupFront *f) { delete f; }
/* (cleanup) per input of the front's program: the program's input it is, or -1 (the rows of a lookup) */
const std::vector<int32_t> &lookup_front_inputs(const LookupFront *f) { return f->in_index; }
const sk_program *lookup_front_program(LookupFront *f) { return f->prog ? &f->prog->p : &f->sub.p; }
std::string lookup_front_key(const LookupFront *f)
{
	std::string k = "lookups:";
	for (const LookupFront::Take &t : f->takes) k += std::to_string(t.step) + ",";
	return k;
}
const DLManagedTensorVersioned *const *lookup_front_params(LookupFront *f) { return f->sub.params.data(); }
const char *const *lookup_front_param_paths(LookupFront *f) { return f->sub.param_paths.data(); }
const uint64_t *lookup_front_param_offsets(LookupFront *f) { return f->sub.param_offsets.data(); }

/* a run's arrays for the backend: the program's params, inputs and scalars as the front's program has them, with the rows looked up now */
sk_status lookup_front_prepare(LookupFront *f, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *ins, const sk_scalar *scalars, std::shared_ptr<FrontRun> &out, bool count)
{
	auto r = std::make_shared<FrontRun>();
	const SubProg &s = f->sub;
	for (int32_t ps : s.param_src) r->params.push_back(params[ps]);
	for (int32_t sc : s.scalar_src) r->scalars.push_back(scalars[sc]);
	std::vector<DLManagedTensorVersioned *> pre_vals;   /* the derived indices of this run */
	struct FreeVals { std::vector<DLManagedTensorVersioned *> &v; ~FreeVals() { for (auto *m : v) if (m && m->deleter) m->deleter(m); } } free_vals{ pre_vals };
	int64_t n_run = -1;   /* (compiler round 4) a program made for a bound: the run's token count */
	if (f->full && f->full->ndim_classes) { if (sk_status cs = program_count(f->full, ins, &n_run); cs != SK_OK) return cs; }
	if (f->pre_plan) {
		const SubProg &q = f->pre;
		std::vector<const DLManagedTensorVersioned *> pp(q.params.begin(), q.params.end()), pi;
		std::vector<DLManagedTensorVersioned *> moved;
		struct FreeMoved { std::vector<DLManagedTensorVersioned *> &v; ~FreeMoved() { for (auto *m : v) m->deleter(m); } } free_moved{ moved };
		std::vector<sk_scalar> sc;
		for (int32_t k : f->pre_in) {
			const DLManagedTensorVersioned *x = ins[k];
			if (!x) return pfail(SK_E_INTERNAL, "placement: an input of the integer subgraph of a lookup's indices is not available");
			if (!device_is_host(x->dl_tensor.device)) { DLManagedTensorVersioned *m = nullptr; if (sk_transfer(nullptr, x, "cpu", &m) != SK_OK) return last_status(); moved.push_back(m); x = m; }
			pi.push_back(x);
		}
		for (int32_t k : q.scalar_src) sc.push_back(scalars[k]);
		pre_vals.assign(q.outputs.size(), nullptr);
		void *plan = f->pre_plan;
		if (n_run >= 0 && n_run != q.p.n_hi && q.p.ndim_classes) {   /* (compiler round 4) pre at this run's count: made once per count */
			std::lock_guard<std::mutex> lk(f->pre_mu);
			auto it = f->pre_at.find(n_run);
			if (it == f->pre_at.end()) {
				sk_sized_program *sz = nullptr;
				void *pl = nullptr;
				if (sk_program_sized(&q.p, pi.data(), nullptr, &sz) != SK_OK) return last_status();
				if (reference_backend.compile(nullptr, &sz->p, nullptr, 0, &pl) != SK_OK) { sk_program_sized_free(sz); return last_status(); }
				it = f->pre_at.emplace(n_run, std::make_pair(sz, pl)).first;
			}
			plan = it->second.second;
		}
		sk_status rs = reference_backend.run(nullptr, plan, pp.data(), pi.data(), sc.data(), pre_vals.data());
		if (rs != SK_OK) return rs;
	}
	for (size_t k = 0; k < s.in_src.size(); k++) {
		int32_t t = f->in_take[k];
		if (t < 0) { r->ins.push_back(ins[f->in_index[k]]); continue; }
		const LookupFront::Take &tk = f->takes[t];
		LookupFront::Table &T = *f->tables[f->table_of[t]];
		auto t0 = std::chrono::steady_clock::now();
		DLManagedTensorVersioned *rows = nullptr;
		uint64_t n = 0;
		std::vector<const DLManagedTensorVersioned *> parts;
		for (int32_t i : tk.inputs) parts.push_back(ins[i]);
		if (tk.derived >= 0) parts.push_back(pre_vals[tk.derived]);
		if (count && !T.advised.exchange(true)) {   /* (cleanup round 1) a lookup-only table: read row by row where it is (no readahead around a row) */
			const DLManagedTensorVersioned *tab = params[tk.param];
			advise_random((const uint8_t *)tab->dl_tensor.data + tab->dl_tensor.byte_offset, (size_t)dl_bytes(tab));
		}
		std::vector<int64_t> shape = tk.shape;   /* (compiler round 4: at the run's count) */
		for (size_t a = 0; a < tk.shape_cls.size() && a < shape.size() && n_run >= 0; a++) if (tk.shape_cls[a] >= 0) shape[a] = class_at(f->full->dim_classes[tk.shape_cls[a]], n_run);
		sk_status st = gather_rows(params[tk.param], parts, shape.empty() ? nullptr : shape.data(), (int)shape.size(), &rows, &n, tk.dtype);
		if (st != SK_OK) return st;
		r->rows.push_back(rows);
		r->ins.push_back(rows);
		if (!count) continue;   /* (a report's rows: no run of the table) */
		T.runs++; T.rows_read += n; T.sent += dl_bytes(rows);
		T.ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
		int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(), z = 0;
		T.first.compare_exchange_strong(z, now);
		T.last = now;
	}
	out = r;
	return SK_OK;
}


std::string lookup_front_words(const LookupFront *f)
{
	std::string s;
	for (auto &T : f->tables) s += lk_line(T->what, T->bytes, f->device, T->runs, T->rows_read, T->sent, T->first, T->last, T->ns) + "\n";
	return s;
}

std::string lookup_front_json(const LookupFront *f)
{
	std::string s = "[";
	for (auto &T : f->tables) s += (s.size() > 1 ? "," : "") + lk_json(T->what, T->bytes, f->device, T->runs, T->rows_read, T->sent, T->first, T->last, T->ns);
	return s + "]";
}


/* a placed plan's tables looked up on the host (round 67), a line each with the reading rate measured (Project::explain()) */
/* (round 99) a JSON value written back out, without the members whose names start with skip (a backend's counters, "run_") */
std::string skj_json(const skj *v, const char *skip)
{
	if (!v) return "null";
	auto str = [](const char *t) { std::string r = "\""; for (; t && *t; t++) { if (*t == '"' || *t == '\\') r += '\\'; r += *t; } return r + "\""; };
	char b[40];
	switch (v->kind) {
	case SKJ_NULL: return "null";
	case SKJ_BOOL: return v->b ? "true" : "false";
	case SKJ_NUM: snprintf(b, sizeof b, "%.17g", v->num); return b;
	case SKJ_STR: return str(v->str);
	case SKJ_ARR: case SKJ_OBJ: {
		std::string r(1, v->kind == SKJ_ARR ? '[' : '{');
		bool first = true;
		for (const skj *e = v->child; e; e = e->next) {
			if (v->kind == SKJ_OBJ && skip && *skip && e->key && !strncmp(e->key, skip, strlen(skip))) continue;
			if (!first) r += ',';
			first = false;
			if (v->kind == SKJ_OBJ) r += str(e->key) + ":";
			r += skj_json(e, skip);
		}
		return r + (v->kind == SKJ_ARR ? ']' : '}');
	}
	}
	return "null";
}

/* the stage copies of a host tensor (at this address) that was made resident: freed now, not at the next run, so that the card does not hold it twice meanwhile (a plan that is
 * running keeps its copy until its next run, which finds the input in device memory) */
void placement_release_input_copies(const void *host)
{
	std::lock_guard<std::mutex> l(plans_mu);
	for (PPlan *pl : plans_live) {
		std::unique_lock<std::recursive_mutex> g(pl->mu, std::try_to_lock);
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: the stage copies of %p: plan %p %s\n", host, (void *)pl, g.owns_lock() ? "looked at" : "busy");
		if (!g.owns_lock()) continue;
		for (auto &sg : pl->stages)
			for (size_t k = 0; k < sg->keep_in.size() && k < sg->keep_src.size(); k++)
				if (sg->keep_in[k] && sg->keep_src[k] == host) { if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: the stage's copy %zu of %p (%" PRIu64 " bytes, device %d) is freed\n", k, host, dl_bytes(sg->keep_in[k]), (int)sg->keep_in[k]->dl_tensor.device.device_type); if (sg->keep_in[k]->deleter) sg->keep_in[k]->deleter(sg->keep_in[k]); sg->keep_in[k] = nullptr; }
	}
}
bool placement_holds_nothing(void *plan)   /* (at most a megabyte on its stages' devices) */
{
	PPlan *pl = (PPlan *)plan;
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	if (!pl->placed || pl->stages.empty()) return false;
	for (const auto &sp : pl->stages) {
		const Stage &st = *sp;
		uint64_t need = 0;
		if (!st.plan || !st.be) return false;
		if (st.be->b.run == reference_backend.run) continue;   /* (host memory: nothing on a device) */
		if (!st.t || st.t->kind != PL_CPU) return false;   /* (a device's plan goes with its graph: graph.cpp KEEP_CAPTURED) */
		if (!st.be->b.plan_memory || st.be->b.plan_memory(st.be->b.state, st.plan, &need) != SK_OK || need > (1u << 20)) return false;   /* (graph.cpp KEEP_DEVICE) */
	}
	return true;
}

uint64_t placement_whole_runs(void *plan) { return ((PPlan *)plan)->whole_runs.load(); }
uint64_t placement_in_place_searches(void *plan) { return ((PPlan *)plan)->in_place_searches.load(); }

std::string placement_record(void *plan, std::string *info, std::string *profile, bool counters)
{
	PPlan *pl = (PPlan *)plan;
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	if (!pl->placed || pl->stages.empty()) return "";
	auto str = [](const char *t) { std::string r = "\""; for (; t && *t; t++) { if (*t == '"' || *t == '\\') r += '\\'; r += *t; } return r + "\""; };
	std::string s = "{\"stages\":[", inf = "[";
	char b[96];
	for (size_t i = 0; i < pl->stages.size(); i++) {
		const Stage &st = *pl->stages[i];
		const pl_target *t = st.host_take ? pl->host.get() : st.t;
		std::vector<int32_t> steps;   /* (the program's operations the stage runs, in order; a decomposition's own steps left out) */
		for (size_t k = 0; k < st.sub.steps.size() && k < st.sub.step_src.size(); k++)
			if (st.sub.steps[k].kind == SK_STEP_OP && st.sub.step_src[k] >= 0) steps.push_back(st.sub.step_src[k]);
		std::sort(steps.begin(), steps.end());
		steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
		std::string rl;
		for (size_t a = 0; a < steps.size();) {
			size_t z = a;
			while (z + 1 < steps.size() && steps[z + 1] == steps[z] + 1) z++;
			if (z > a) snprintf(b, sizeof b, "%s%d-%d", rl.empty() ? "" : ",", steps[a], steps[z]);
			else snprintf(b, sizeof b, "%s%d", rl.empty() ? "" : ",", steps[a]);
			rl += b;
			a = z + 1;
		}
		s += std::string(i ? "," : "") + "{\"target\":" + str(t ? t->name : "?") + ",\"steps\":" + str(rl.c_str()) + "}";
		std::string one = "null";
		if (st.plan && st.be) {
			const std::string buf = plan_info_of(st.be->b, st.plan);
			if (skj *d = !buf.empty() ? skj_parse(buf.c_str()) : nullptr) { one = skj_json(d, counters ? nullptr : "run_"); skj_free(d); }
		}
		inf += (i ? "," : "") + one;
	}
	s += "],\"devices\":[";
	std::string pr = "{";
	for (size_t i = 0; i < pl->targets.size(); i++) {
		const pl_target *t = pl->targets[i].get();
		snprintf(b, sizeof b, ",\"memory\":%" PRIu64 "}", t->mem_total);
		s += std::string(i ? "," : "") + "{\"target\":" + str(t->name) + ",\"physical\":" + str(t->phys) + b;
		pl_prof pf;
		pl_profile_for(pl->targets[i].get(), pl->profile_doc, &pf, nullptr, nullptr);   /* (as the placement used it: its entry, else what was measured, else the defaults) */
		char e[512];
		snprintf(e, sizeof e, "%s%s:{\"bw_gbps\":%.17g,\"link_gbps\":%.17g,\"op_latency_us\":%.17g,\"op_latency_graph_us\":%.17g,\"run_overhead_us\":%.17g,\"run_overhead_graph_us\":%.17g,"
			"\"hop_latency_us\":%.17g,\"matmul_gflops\":{\"f32\":%.17g,\"f16\":%.17g,\"i8\":%.17g}", i ? "," : "", str(t->name).c_str(),
			pf.bw / 1e9, pf.link / 1e9, pf.op_lat * 1e6, pf.op_lat * 1e6, pf.run_ovh * 1e6, pf.run_ovh * 1e6, pf.hop_lat * 1e6, pf.tput[0] / 1e9, pf.tput[1] / 1e9, pf.tput[2] / 1e9);
		pr += e;
		std::string ob;
		for (int op = 0; op < SKOP_COUNT; op++) if (pf.opbw[op] > 0) { snprintf(e, sizeof e, "%s\"%s\":%.17g", ob.empty() ? "" : ",", pl_op_name(op), pf.opbw[op] / 1e9); ob += e; }
		if (!ob.empty()) pr += ",\"op_gbps\":{" + ob + "}";
		pr += "}";
	}
	s += "]}";
	if (info) *info = inf + "]";
	if (profile) *profile = pr + "}";
	return s;
}

std::string placement_lookup_words(void *plan)
{
	PPlan *pl = (PPlan *)plan;
	std::lock_guard<std::recursive_mutex> g(pl->mu);
	std::string s, dev;
	for (auto &o2 : pl->stages) if (!o2->host_take) { dev = o2->t->name; break; }
	for (auto &stp : pl->stages) for (auto &L : stp->lk) {
		const DLManagedTensorVersioned *tab = L->param >= 0 && !pl->params.empty() ? pl->params[L->param] : nullptr;
		s += "A table (" + tensor_what(tab) + ", " + lk_bytes((double)dl_bytes(tab)) + ") stays in host memory and is looked up there; " + dev + " gets the rows each run reads." + lk_rate(L->runs, L->rows, L->bytes, L->first, L->last, L->ns) + "\n";
	}
	return s;
}


/* the tables a program looks rows up in that stay with the work, and why (round 67: explain() says where each table is): a table also read by
 * another operation (tied input and output embeddings: the output's product), indices computed in the graph, a table already on a device; and
 * those device d reads where they are (mapped_params()) */
std::string lookup_kept_words(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_backend_device *d)
{
	if (!p || !params || !d) return "";
	const std::string device = d->name;
	std::vector<uint8_t> take(p->nsteps + 1, 0);
	pl_lookup_only(p, params, true, (bool *)take.data());
	const std::vector<uint8_t> mapped = mapped_params(p, params, d);
	std::string s;
	std::set<int32_t> seen;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &st = p->steps[i];
		if (st.kind != SK_STEP_OP || st.op != SKOP_TAKE || st.noperands != 2) continue;
		int32_t tstep = st.operands[0];   /* (the table, or a cast of it: a block-quantised table is read through its dequantisation) */
		if (p->steps[tstep].kind == SK_STEP_OP && p->steps[tstep].op == SKOP_CAST && p->steps[tstep].noperands == 1) tstep = p->steps[tstep].operands[0];
		if (p->steps[tstep].kind != SK_STEP_PARAM) continue;
		int32_t k = p->steps[tstep].index;
		const DLManagedTensorVersioned *t = params[k];
		if (!t || !seen.insert(k).second) continue;
		std::string what = tensor_what(t), why;
		if (!mapped.empty() && mapped[k]) {   /* (round 96) no front: the backend reads the table where it is */
			s += "A table only looked up in (" + what + ", " + lk_bytes((double)dl_bytes(t)) + ") stays in host memory: " + device + " reads the rows each run takes where they are (the table mapped for the device; the indices may be on the device, nothing goes through the host).\n";
			continue;
		}
		if (take[i]) continue;   /* (kept on the host: the front's words say so) */
		{
			for (uint32_t j = 0; j < p->nsteps && why.empty(); j++) {
				const sk_step &u = p->steps[j];
				for (uint32_t q = 0; q < u.noperands && why.empty(); q++) {
					int32_t o = u.operands[q];
					bool via_cast = p->steps[o].kind == SK_STEP_OP && p->steps[o].op == SKOP_CAST && p->steps[o].noperands == 1 && p->steps[o].operands[0] == tstep;
					if (o != tstep && !via_cast) continue;
					if (o == tstep && u.kind == SK_STEP_OP && u.op == SKOP_CAST && u.noperands == 1) continue;   /* (its conversion: what reads that counts) */
					if (u.kind == SK_STEP_OP && u.op == SKOP_TAKE && q == 0) {
						int32_t ix = u.operands[1];
						while (p->steps[ix].kind == SK_STEP_OP && p->steps[ix].op == SKOP_RESHAPE) ix = p->steps[ix].operands[0];
						if (p->steps[ix].kind != SK_STEP_INPUT) why = "the indices of a lookup in it are computed in the graph, not given as inputs";
						continue;
					}
					why = std::string("the graph also reads it in a ") + (u.kind == SK_STEP_OP && u.op == SKOP_EXTERNAL && u.name ? u.name : u.kind == SK_STEP_OP ? pl_op_name(u.op) : "value") + " (a weight used for more than lookups, such as tied input and output embeddings, stays with the work)";
				}
			}
			if (why.empty()) why = device_is_host(t->dl_tensor.device) ? "it is not a table of whole elements or whole blocks per row in one piece (a packed sub-byte, block-quantised but read without a conversion, or strided tensor)" : "it is already in device memory";
		}
		s += "A table looked up in (" + what + ", " + lk_bytes((double)dl_bytes(t)) + ") is on " + device + " with the work: " + why + ".\n";
	}
	return s;
}


} // namespace sk
