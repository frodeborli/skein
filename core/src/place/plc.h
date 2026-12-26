// SPDX-License-Identifier: MIT OR Apache-2.0
/* The placement planner of libskein: which target runs which part of a program. A target is a (backend, device) pair of any loaded
 * plugin. Plain C. */
#ifndef SK_PLC_H
#define SK_PLC_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include "skein_plugin.h"
#include "json.h"

#ifdef __cplusplus
extern "C" {
#endif

#define emalloc(n) malloc(n)
#define ecalloc(n, s) calloc((n), (s))
#define erealloc(p, n) realloc((p), (n))
#define efree(p) free(p)
#define estrdup(s) strdup(s)

/* ---- a growing string ---- */
typedef struct { size_t len; char val[]; } pl_zstr;
typedef struct { pl_zstr *s; size_t a; } smart_str;
#define ZSTR_VAL(z) ((z)->val)
#define ZSTR_LEN(z) ((z)->len)
static inline void smart_str_grow_(smart_str *s, size_t add)
{
	size_t need = (s->s ? s->s->len : 0) + add + 1;
	if (!s->s || need > s->a) {
		size_t a = s->a ? s->a : 256;
		while (a < need) a *= 2;
		pl_zstr *n = (pl_zstr *)realloc(s->s, sizeof(pl_zstr) + a);
		if (!s->s) n->len = 0;
		s->s = n; s->a = a;
	}
}
static inline void smart_str_appendl(smart_str *s, const char *p, size_t n) { smart_str_grow_(s, n); memcpy(s->s->val + s->s->len, p, n); s->s->len += n; s->s->val[s->s->len] = 0; }
static inline void smart_str_appends(smart_str *s, const char *p) { smart_str_appendl(s, p, strlen(p)); }
static inline void smart_str_appendc(smart_str *s, char c) { smart_str_appendl(s, &c, 1); }
static inline void smart_str_0(smart_str *s) { smart_str_grow_(s, 0); s->s->val[s->s->len] = 0; }
static inline void smart_str_free(smart_str *s) { free(s->s); s->s = NULL; s->a = 0; }
void smart_str_append_printf(smart_str *s, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

static inline uint32_t pl_dt_size(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.size : 0; }
static inline uint32_t pl_dt_bits(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.bits : 0; }

/* ---- targets ---- */
enum { PL_CPU, PL_CUDA, PL_VULKAN, PL_HIP, PL_METAL, PL_NKINDS };

typedef struct pl_target {
	char name[128];             /* "ggml:ggml-cuda:0", "ggml:ggml-vulkan:0", "reference:cpu" (a simulated one: its own name) */
	char backend[48];
	char device[64];            /* the backend's device name */
	char legacy[1][64];         /* profile key of earlier versions: "reference" for the reference backend ("": none) */
	char label[128];
	char phys[64];              /* the physical device: targets on one card share one memory budget */
	int kind;                   /* PL_* (defaults of the profile) */
	uint64_t mem_total;         /* bytes, 0 unknown */
	bool unified;               /* shares the host's memory */
	bool host;                  /* host memory: no transfer into it */
	double link_gbps;           /* measured link (0: not measured): the harmonic mean of the two directions */
	double link_up_gbps, link_down_gbps;   /* host -> device and device -> host as measured (0: not measured) */
	double probe_hop_s;
	/* measured on first use when the profile has no entry for it (probe; remembered in the cache directory): memory bandwidth B/s, Float32 and
	 * Float16 product op/s, the cost of one run in seconds (0: not measured) */
	double probe_bw, probe_mv, probe_tput[2], probe_ovh;
	bool probed;
	bool failed;                /* left out after a failure at run time */
	bool simulated;
	bool graphs;                /* its stages replay captured graphs (stage_options cuda_graph): the profile's *_graph_us times apply */
	uint32_t max_stage_ops;     /* the most operations of the program one stage on it may have (0: any): its backend could not lay out a larger
	                             * graph at once (ggml's memory planner), so the placement runs it as several stages on the device */
	uint64_t max_value_elements; /* (cleanup) the most elements one value of a plan on the device may have (sk_backend_device; 0: no limit known): a step no target
	                              * can run whose result has that many or more is a plan that does not fit (SK_E_DOES_NOT_FIT), not a graph nobody runs */
	uint32_t value_alignment;   /* (widen round 12) each value's memory rounded up to this many bytes on the device (sk_backend_device; 0 not known) */
	bool emulated_f32;          /* its Float32 products above 'medium' are emulated (SK_DEVICE_EMULATED_F32_PRODUCTS): their temporaries are estimated
	                             * where its backend does not say them (answers) */
	bool shares;                /* (cleanup 7) its backend's plans on the device lay their values out in one buffer they use in turn (sk_backend.plan_memory_shared):
	                             * the device holds the largest of its stages' activations, not their sum */
	bool answers;               /* (cleanup 4) its backend says what its lowering of each step makes beyond the program's values (sk_backend.step_workspace)
	                             * and lays a plan out before it is compiled (compile_begin): the planner asks it, and its rules of what a backend makes
	                             * (margins, BFloat16 staging, emulated products, convolutions' columns) are not counted for it */
	/* (cleanup 4) the device's room for this plan, set before each plan (placement.cpp set_rooms(), from memory.cpp device_room()): room, what the
	 * plan's stages there, its backend's fixed part and its temporaries may take together: what is free on it now and what this plan's own stages
	 * hold there (they go before the new ones are made), with the fixed part and the temporaries it holds already; 0: the backend does not say
	 * what is free, the device's memory (less what the project's other graphs hold there) is the room. fixed and temps: the backend's figures
	 * (0: not known; the first run measures them), counted in the plan's sum once a device */
	uint64_t room, fixed, temps;
	uint64_t plan_extra;        /* what the compiled stages of this placement need on this device beyond the plan's estimate (the backend's plan_memory, or
	                             * what a compile that ran out of memory said it needs): reserved when planning again (0: none) */
	void *user;                 /* libskein's backend record (NULL when simulated) */
} pl_target;

typedef struct {
	double bw;                         /* device memory bandwidth, B/s */
	double link;                       /* host <-> device, B/s; 0: shares the host's memory */
	double op_lat, run_ovh, hop_lat;   /* seconds: per operation, per run, per transfer */
	double tput[3];                    /* matmul op/s for f32, f16, i8 */
	double opbw[SKOP_COUNT];           /* effective B/s of operations that differ from the plain bandwidth, 0: bw */
	bool measured;
} pl_prof;

const char *pl_op_name(int op);
int pl_op_by_name(const char *name);
/* the profile of a target: its entry in the profile document (by name, then the legacy keys), else defaults by kind (with a measured link
 * when probe is given) */
void pl_profile_for(pl_target *t, const skj *doc, pl_prof *p, void (*probe)(void *ctx, pl_target *t), void *probe_ctx);

/* ---- the planner ---- */
enum { PL_PLACE_AUTO, PL_PLACE_PIPELINE, PL_PLACE_SINGLE, PL_PLACE_REPLICATE };
enum { PL_HOME_NONE = -1, PL_HOME_HOST = -2, PL_HOME_OTHER = -3 };

struct pl_stage_extra { uint32_t dev, first, last; uint64_t bytes; bool measured; bool at_least; };   /* (widen round 13) pl_place_in.stage_extra: a block and its allocator's figure; (memory round) measured: bytes is what a run of that block
                                                                                 * needed above what it holds between runs, used as its temporary memory in place of any estimate */

typedef struct {
	const sk_program *p;
	const DLManagedTensorVersioned *const *params, *const *inputs;   /* the actual tensors (inputs or its entries may be NULL) */
	bool have_actual;
	pl_target **devs; const uint64_t *caps; uint32_t ndev;   /* the candidate targets in order, their caps (0: what the device has) */
	pl_target *host;                   /* the target of gathers in place on the host (a reference backend on the CPU) */
	const sk_dim_range *dims; uint32_t ndims;
	const skj *pins;                   /* operation name => target name */
	const skj *profile;                /* the profile document (NULL: defaults) */
	const skj *workload;
	uint64_t extent;
	/* optional: the dimensions of every step at the maximum and the typical sizes, propagated from the inputs by libskein
	 * (nsteps x SK_MAX_NDIM, -1 unknown): the estimates use them before the extent */
	const int64_t *dims_max, *dims_typ;
	int mode;
	/* optional, nsteps x ndev: a named operation that target d does not claim runs as its decomposition: the operations of that beyond one, the
	 * bytes their results take (at the typical sizes), the largest of them (at the maximum sizes). NULL: every target runs every step whole */
	const uint32_t *decomp_ops; const uint64_t *decomp_bytes, *decomp_peak;
	const uint64_t *step_scratch;      /* (widen round 12) per step and device: scratch memory the backend's own kernels keep for it (one buffer a device, kept:
	                                    * a stage needs the largest of its steps' on top of decomp_peak's largest); NULL: none */
	const uint64_t *own_bytes;         /* (widen round 15) per device: the tensors a backend's plan of the whole program makes of its own (small
	                                    * constants), alive while it runs: counted in graph_bytes, and added to the rules' activations (the memory gate's MLP
	                                    * training step on ggml-cuda held 1.04 times its estimate, 384 bytes of them over a walk at the allocator's
	                                    * figure); NULL: none known */
	const uint64_t *graph_bytes;       /* (widen round 12) per device: what its backend's allocator lays the whole program's values out in (0: not known); a
	                                    * stage of the whole program needs at least that and its scratch */
	bool step_unknown;                 /* (cleanup 4 fix) a device whose backend answers step_workspace() said "not known" for an operation of the program
	                                    * (a step its check translation does not make: the chosen experts of a mixture gathered under the numerics exact on
	                                    * ggml-cuda): the rules' margins are counted (pctx.rules), as for a backend that does not answer */
	/* (widen round 13) optional: blocks whose own program a backend's allocator has laid out (placement.cpp's fit check, after a plan): a target's
	 * index, the program steps of the block's first and last operation, and that figure (with the stage's scratch). It is the block's working
	 * memory, in place of the walk's (compiler round 8, decision 45: the layout of the stage as it will be compiled; it had been max(the walk, the
	 * figure)). at_least: the figure is of the program at its typical sizes where the plan is made for sizes up to their bounds (a program not yet
	 * placed for a shape): a lower bound only, max(the rules, the figure) as before */
	const struct pl_stage_extra *stage_extra;
	uint32_t nstage_extra;
	/* (memory round) the plan counts only what stays between runs (weights and persistent state), not temporary memory: the estimate of temporary memory is
	 * a guess and does not refuse a run (the backend's recovery from running out of memory does); set when no plan fits with it */
	bool temp_free;
	/* can target d run step i (a program of that one step)? NULL: every target runs everything */
	bool (*allow)(void *ctx, uint32_t step, uint32_t d);
	void *allow_ctx;
	/* optional, nsteps: steps with the same id >= 0 stay in one stage (a pattern a backend runs as one, a quantisation and its reader); NULL: none */
	const int32_t *unit;
	pl_target *(*find)(void *ctx, const char *name);   /* a target by name (pins) */
	const char *const *input_names;    /* optional, ninputs: the inputs' names (the explanation of the plan names them) */
	bool no_apart;                     /* program-order stages only: nothing kept apart (the option keep_apart => false) */
	bool units_asked;                  /* a target's backend answered units(): a gather of weights is folded out of the estimate only where it says a group (an indexed product) */
	/* optional (widen round 10), nsteps: a result the run writes into the memory of one of its inputs (computeInto() with a state as its own
	 * destination: an optimizer's new weights and moments), and ndev: the targets that memory is on. On such a target the result takes no memory
	 * beyond the input's (the backend computes it there); elsewhere it is made and copied back. NULL: none */
	const bool *in_place; const bool *in_place_dev;
	/* optional (widen round 10): ninputs, an input in a GPU's memory; nsteps, a result whose destination is in a GPU's memory; ndev, a host
	 * target (its stage takes such an input through a host copy that its backend copies again, and makes such a result in its own memory
	 * before it goes through the host: each held twice there). NULL: none */
	const bool *input_away, *out_away, *host_dev;
	/* optional (archs round 9), ndev x nparams: captured tensors held on target d for another graph of the project now (a graph of the same weights
	 * placed before): they take no new memory there, and that target's usable memory is less all of them (read by this plan or not). NULL: none */
	const bool *resident;
	/* optional (archs round 10), ndev x nparams: block-quantised captured tensors target d holds dequantised (sk_backend.weight_as_is): their
	 * conversion counts at its converted size there under every numerics. NULL: none */
	const bool *dequant;
	/* optional (widen round 11): where the memory of an input (ninputs) and of a result's destination (nsteps, the program's outputs) is: a target's
	 * index, PL_HOME_HOST (host memory), PL_HOME_OTHER (a device no target is), PL_HOME_NONE (not known: no cost). A stage on another target moves
	 * it every run (an input in, a result out): its time counts that, so an optimizer update is not kept on the CPU while its state lives on the GPU
	 * (the state went both ways every step). NULL: not known */
	const int32_t *input_home, *out_home;
	const bool *off;                   /* internal (pl_place): nsteps, steps that another stage of the plan computes (the planner leaves them out) */
	void (*probe)(void *ctx, pl_target *t);
	void *ctx;
} pl_place_in;

typedef struct {
	pl_target *dev;
	uint32_t first, last, nsteps;
	uint32_t last_step;                /* (widen round 13) the program step of its last operation (first is that of its first) */
	bool laid;                         /* (compiler round 8, decision 45) acts is what its backend's allocator laid its program out in, as it will be compiled (a stage_extra entry) */
	uint64_t weights, state, acts, cross_out;
	uint64_t acts_guess;               /* (memory round) acts as the planner guessed it; acts is what a run measured when measured */
	bool measured;
	uint64_t pstate;                   /* (memory round) of state: what stays between runs (slot pools, inputs the run writes new values into); weights + pstate is the stage's stable memory, the rest temporary */
	uint64_t reused;                   /* (archs round 9) of weights: those held on the device already (pl_place_in.resident), no new memory */
	uint64_t usable, workspace;
	double time;
	bool host_take;
	uint64_t live, exec, largest, named, decomp;   /* of acts: the most values alive at once, the most alive while an operation runs (its result included), the largest value, the largest of a weight's or a training state's size, what its decompositions need (0: not known) */
	uint32_t nops;
} pl_stage;

/* a value the plan keeps on a device other than the one doing most of the work (where it lives is chosen apart from where the rest is
 * computed): an embedding table looked up there, the optimizer's state and the Float32 weights updated there */
enum { PL_RES_LOOKUP, PL_RES_UPDATED, PL_RES_CONVERTED, PL_RES_OTHER };
typedef struct {
	int32_t step;                      /* the PARAM or INPUT step */
	pl_target *dev;
	uint64_t bytes;
	int role;                          /* PL_RES_*: what is done with it there */
} pl_resident;

typedef struct {
	pl_stage *st; uint32_t n; int32_t *step_stage; uint64_t E_typ, E_max;
	pl_resident *res; uint32_t nres;   /* the values kept apart from the main work (empty: none) */
	double base_time_s;                /* the estimate of the plan without them (program-order stages only), when res is not empty */
	uint64_t moved_per_run;            /* bytes that go between those values' device and the rest per run */
	double fixed_s;                    /* of time_s: the work done once per run whatever its sizes (updates of weights and state, their conversions) */
	char why[300];                     /* when nothing is kept apart: why, in plain words ("" when there is a single device) */
	bool *host_take;
	double time_s;
	uint64_t cpu_weights; uint32_t cpu_ops;   /* matrix multiplications on a CPU device although GPUs are listed: none could run them or hold their weights */
	uint32_t cpu_ops_speed;            /* and those a GPU could have run: the CPU estimated faster (small products) */
	bool measured;
	bool too_large;                    /* (cleanup) a step no target runs: its result has more elements than some target's max_value_elements: a fit reason, no detail */
	char *fit_detail;                  /* a plan that does not fit: the breakdown as JSON (sk_error.detail) */
	double alone_s[32];                /* (compiler round 8) per device: the estimate of the whole program on it alone, its memory not asked (0: it cannot run it all, or not searched) */
} pl_plan_out;

bool pl_place(const pl_place_in *in, pl_plan_out *out, char *err, size_t errlen);
uint32_t pl_lookup_only(const sk_program *p, const DLManagedTensorVersioned *const *params, bool front, bool *take);   /* round 67: the takes of tables only looked up in (nsteps entries) */
void pl_place_free(pl_plan_out *o);
void pl_place_report(const pl_place_in *in, const pl_plan_out *o, smart_str *s);
/* the plan in plain words, one line each (what lives where and why), for Graph::placement()['explain'] */
void pl_place_explain(const pl_place_in *in, const pl_plan_out *o, smart_str *s);
uint64_t pl_parse_cap(const skj *z);   /* "20G", "512M", 123456: bytes; 0 if it is not one */

#ifdef __cplusplus
}
#endif
#endif
