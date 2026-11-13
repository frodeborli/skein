/* Placement: which device runs which part of a program. A program that does not fit one device is cut along the program order into stages, each on a device, activations move between
 * devices through host memory. The plan is a pure function of the program, the candidate devices with their memory (or the caps the caller gave), their profile (measured, or the defaults by
 * kind), the bounds of the symbolic dimensions (or the shapes of the first inputs) and the pins: the same arguments give the same plan.
 *
 * The choice is a dynamic programme over the cut positions of the program and the devices: the cheapest sequence of blocks (a device each) by the estimated time of the blocks (a roofline per operation
 * from the profile) plus what it costs to move the activations between devices, with every block within the memory of its device. A device may appear twice (cpu -> vulkan -> cuda -> vulkan -> cuda -> cpu),
 * but only when that is at least 10% faster than the best plan that uses each device once.
 *
 * A placement target is a (backend, device) pair of any loaded plugin: cost data is kept per pair (profile keys "iree:iree-cuda:0",
 * "onnxruntime:cuda:0", ...), each stage carries its target, and what a target's backend cannot run (supports() of a program of one step,
 * the allow callback) is never placed on it. Hand-overs between targets go through host memory (hop_time()); a zero-copy hand-over between
 * targets on one physical device (equal `phys`) would make hop_time() return only the synchronisation cost for such a pair.
 *
 * Memory of a stage = the weights it reads (captured tensors, once per stage) + the activations (its largest intermediate plus what crosses out of it) + the state: the inputs it consumes (a KV cache) and the
 * program outputs it produces, all at the maximum size of the symbolic dimensions. Devices that are the same physical GPU (equal `phys`, e.g. iree-cuda:0 and iree-vulkan:0 on one card) share
 * one budget. Where a stage ends is chosen among the cut positions of the last fifth of what fits, by the least activation bytes that have to cross. */
#include "plc.h"
#include <stdarg.h>
#include <math.h>

/* the bytes of n elements (sub-byte dtypes such as int4 are packed) */
static uint64_t elems_bytes(uint64_t n, int dt)
{
	return sk_dtype_bytes((sk_dtype)dt, (int64_t)n);   /* packed sub-byte formats; block-quantised formats by whole blocks */
}

typedef struct {
	const pl_place_in *in;
	uint64_t E_typ, E_max;             /* the size assumed for dimensions of unknown size (typical: time and transfers; maximum: memory) */
	uint32_t n;                        /* ops */
	int32_t *op_step;                  /* position -> program step */
	int32_t *step_pos;                 /* program step -> position (-1: not an op in the list) */
	uint64_t *bytes_max, *bytes_typ;   /* per position: bytes of the result */
	uint64_t *cross_typ;               /* per cut position p (0..n): activation bytes alive across a cut before position p (typical sizes) */
	uint64_t *cross_max;
	uint64_t *param_bytes;             /* per param index */
	uint64_t *param_extra;             /* scratch */
	bool *folded;                      /* per program step: a constant converted when loading (a cast, reshape or permute_dims of weights; backends fold it) */
} pctx;

/* the size of dimension `ax` of `s`: its declared size, the named bound, or what the actual input had, or the assumed extent */
static uint64_t dim_size(const pctx *c, const sk_step *s, int ax, bool maximum)
{
	if (s->dims[ax] >= 0) return (uint64_t)s->dims[ax];
	{   /* propagated from the inputs */
		const int64_t *pd = maximum ? c->in->dims_max : c->in->dims_typ;
		size_t i = (size_t)(s - c->in->p->steps);

		if (pd && ax < SK_MAX_NDIM && pd[i * SK_MAX_NDIM + ax] >= 0) return (uint64_t)pd[i * SK_MAX_NDIM + ax];
	}
	if (s->kind == SK_STEP_INPUT) {
		uint64_t actual = 0;

		if (c->in->inputs && c->in->inputs[s->index] && ax < c->in->inputs[s->index]->dl_tensor.ndim) actual = (uint64_t)c->in->inputs[s->index]->dl_tensor.shape[ax];
		if (s->dim_names && s->dim_names[ax]) {
			for (uint32_t k = 0; k < c->in->ndims; k++) if (!strcmp(c->in->dims[k].name, s->dim_names[ax])) return (uint64_t)(maximum ? c->in->dims[k].max : c->in->dims[k].typical);
		}
		if (actual) return maximum && actual < c->E_max ? c->E_max : actual;
	}
	return maximum ? c->E_max : c->E_typ;
}

static uint64_t step_bytes(const pctx *c, const sk_step *s, bool maximum)
{
	uint64_t n = 1;

	if (s->dtype < 0 || s->ndim < 0) return 0;
	for (int a = 0; a < s->ndim; a++) n *= dim_size(c, s, a, maximum);
	return elems_bytes(n, s->dtype);
}

static uint64_t tensor_bytes(const DLManagedTensorVersioned *t)
{
	uint64_t n = 1;
	int dt;

	sk_dtype sd;
	if (!t || sk_dtype_from_dlpack(t->dl_tensor.dtype, &sd) != SK_OK) return 0;
	dt = (int)sd;
	for (int a = 0; a < t->dl_tensor.ndim; a++) n *= (uint64_t)t->dl_tensor.shape[a];
	return elems_bytes(n, dt);
}

static bool op_in_list(const sk_step *s) { return s->kind == SK_STEP_OP && s->op != SKOP_CONSTANT && s->op != SKOP_RESULT; }

static void pctx_init(pctx *c, const pl_place_in *in)
{
	const sk_program *p = in->p;
	uint64_t typ = 1, mx = 1;

	memset(c, 0, sizeof *c);
	c->in = in;
	/* the extent of unknown dimensions: the largest actual input dimension that is unknown at build time, and the largest bound */
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];

		if (s->kind != SK_STEP_INPUT || !in->inputs || !in->inputs[s->index]) continue;
		{
			const DLTensor *ti = &in->inputs[s->index]->dl_tensor;

			for (int a = 0; a < s->ndim && a < ti->ndim; a++) if (s->dims[a] < 0 && (uint64_t)ti->shape[a] > typ) typ = (uint64_t)ti->shape[a];
		}
	}
	mx = typ;
	for (uint32_t k = 0; k < in->ndims; k++) {
		if ((uint64_t)in->dims[k].max > mx) mx = (uint64_t)in->dims[k].max;
		if (!in->have_actual && (uint64_t)in->dims[k].typical > typ) typ = (uint64_t)in->dims[k].typical;
	}
	c->E_typ = typ;
	c->E_max = mx;
	c->step_pos = emalloc((p->nsteps + 1) * sizeof(int32_t));
	c->op_step = emalloc((p->nsteps + 1) * sizeof(int32_t));
	/* the operations in program order, except for a slot pool's write (set_rows, a result nothing reads) and what only it reads (the rows it
	 * writes): that comes right after the last operation it reads, with the layer that made it. In program order the results come after
	 * everything, and every pool's write would be planned into the last stage, away from the pool and the layer. */
	{
		int32_t *readers = ecalloc(p->nsteps + 1, sizeof(int32_t)), *pulled_by = ecalloc(p->nsteps + 1, sizeof(int32_t)), *anchor = emalloc((p->nsteps + 1) * sizeof(int32_t));
		bool *pulled = ecalloc(p->nsteps + 1, 1);

		for (uint32_t i = 0; i < p->nsteps; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) readers[p->steps[i].operands[j]]++;
		for (uint32_t i = p->nsteps; i-- > 0;) {   /* pulled: a set_rows that nothing reads, and an operation that only pulled ones read; one that reads an operation */
			bool op_operand = false;
			if (!op_in_list(&p->steps[i]) || pulled_by[i] != readers[i] || (!readers[i] && p->steps[i].op != SKOP_SET_ROWS)) continue;
			for (uint32_t j = 0; j < p->steps[i].noperands; j++) if (p->steps[p->steps[i].operands[j]].kind == SK_STEP_OP && p->steps[p->steps[i].operands[j]].op != SKOP_CONSTANT) op_operand = true;
			if (!op_operand) continue;
			pulled[i] = true;
			for (uint32_t j = 0; j < p->steps[i].noperands; j++) pulled_by[p->steps[i].operands[j]]++;
		}
		for (uint32_t i = 0; i < p->nsteps; i++) {   /* its place: after the latest operation it reads that stays where it is */
			anchor[i] = -1;
			if (!pulled[i]) continue;
			for (uint32_t j = 0; j < p->steps[i].noperands; j++) {
				int32_t o = p->steps[i].operands[j], a;
				if (p->steps[o].kind == SK_STEP_OP && p->steps[o].op == SKOP_RESULT) o = p->steps[o].operands[0];   /* (a result of a node of several: that node) */
				a = pulled[o] ? anchor[o] : (p->steps[o].kind == SK_STEP_OP && p->steps[o].op != SKOP_CONSTANT ? o : -1);
				if (a > anchor[i]) anchor[i] = a;
			}
		}
		{
			int32_t *head = emalloc((p->nsteps + 1) * sizeof(int32_t)), *tail = emalloc((p->nsteps + 1) * sizeof(int32_t)), *next = emalloc((p->nsteps + 1) * sizeof(int32_t));
			for (uint32_t i = 0; i < p->nsteps; i++) { head[i] = tail[i] = next[i] = -1; c->step_pos[i] = -1; }
			for (uint32_t i = 0; i < p->nsteps; i++) if (pulled[i]) { int32_t a = anchor[i]; if (tail[a] < 0) head[a] = (int32_t)i; else next[tail[a]] = (int32_t)i; tail[a] = (int32_t)i; }
			for (uint32_t i = 0; i < p->nsteps; i++) {
				if (pulled[i]) continue;
				if (op_in_list(&p->steps[i])) { c->step_pos[i] = (int32_t)c->n; c->op_step[c->n++] = (int32_t)i; }
				for (int32_t x = head[i]; x >= 0; x = next[x]) { c->step_pos[x] = (int32_t)c->n; c->op_step[c->n++] = x; }
			}
			efree(head); efree(tail); efree(next);
		}
		efree(readers); efree(pulled_by); efree(anchor); efree(pulled);
	}
	c->bytes_max = ecalloc(c->n + 1, sizeof(uint64_t));
	c->bytes_typ = ecalloc(c->n + 1, sizeof(uint64_t));
	c->cross_typ = ecalloc(c->n + 2, sizeof(uint64_t));
	c->cross_max = ecalloc(c->n + 2, sizeof(uint64_t));
	c->param_bytes = ecalloc(p->nparams + 1, sizeof(uint64_t));
	c->param_extra = ecalloc(p->nparams + 1, sizeof(uint64_t));
	for (uint32_t k = 0; k < p->nparams; k++) c->param_bytes[k] = in->params ? tensor_bytes(in->params[k]) : 0;
	c->folded = ecalloc(p->nsteps + 1, 1);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		bool f = s->kind == SK_STEP_OP && (s->op == SKOP_CAST || s->op == SKOP_RESHAPE || s->op == SKOP_PERMUTE_DIMS) && s->noperands >= 1;

		for (uint32_t j = 0; f && j < s->noperands; j++) {
			const sk_step *o = &p->steps[s->operands[j]];
			if (!(o->kind == SK_STEP_PARAM || c->folded[s->operands[j]] || (o->kind == SK_STEP_OP && o->op == SKOP_CONSTANT))) f = false;
		}
		c->folded[i] = f && s->dtype >= 0 && s->ndim >= 0;
	}
	for (uint32_t q = 0; q < c->n; q++) {
		const sk_step *s = &p->steps[c->op_step[q]];

		c->bytes_max[q] = step_bytes(c, s, true);
		c->bytes_typ[q] = step_bytes(c, s, false);
	}
	{   /* the activation bytes alive across each cut: produced before it, used at or after it */
		int64_t *dt = ecalloc(c->n + 2, sizeof(int64_t)), *dm = ecalloc(c->n + 2, sizeof(int64_t));
		int32_t *last = emalloc((p->nsteps + 1) * sizeof(int32_t));

		for (uint32_t i = 0; i < p->nsteps; i++) last[i] = -1;
		for (uint32_t q = 0; q < c->n; q++) {
			const sk_step *s = &p->steps[c->op_step[q]];

			for (uint32_t j = 0; j < s->noperands; j++) {
				int32_t o = s->operands[j], po = c->step_pos[o];

				if (po < 0 && p->steps[o].op == SKOP_RESULT && c->step_pos[p->steps[o].operands[0]] >= 0) po = c->step_pos[p->steps[o].operands[0]];
				if (po >= 0 && !c->folded[o] && last[o] < (int32_t)q) last[o] = (int32_t)q;   /* a folded constant is a weight of the stage that uses it, not an activation */
			}
		}
		for (uint32_t q = 0; q < c->n; q++) {
			int32_t slot = c->op_step[q];

			if (last[slot] > (int32_t)q) {   /* alive across the cuts q+1 .. last */
				dt[q + 1] += (int64_t)c->bytes_typ[q]; dt[last[slot] + 1] -= (int64_t)c->bytes_typ[q];
				dm[q + 1] += (int64_t)c->bytes_max[q]; dm[last[slot] + 1] -= (int64_t)c->bytes_max[q];
			}
		}
		{
			int64_t at = 0, am = 0;

			for (uint32_t q = 0; q <= c->n; q++) { at += dt[q]; am += dm[q]; c->cross_typ[q] = (uint64_t)at; c->cross_max[q] = (uint64_t)am; }
		}
		efree(dt); efree(dm); efree(last);
	}
}

static void pctx_free(pctx *c)
{
	efree(c->step_pos); efree(c->op_step); efree(c->bytes_max); efree(c->bytes_typ); efree(c->cross_typ); efree(c->cross_max); efree(c->param_bytes); efree(c->param_extra); efree(c->folded);
}

/* ---- the memory of a stage ---- */

typedef struct {
	uint64_t weights, state, maxstep;
	uint64_t acts;                     /* 2 * maxstep + the bytes that cross out of it */
	bool *param_in;                    /* params (then folded constants, at nparams + step) already counted in this stage */
	bool *input_in;
} sacc;

static void sacc_init(sacc *a, const sk_program *p)
{
	memset(a, 0, sizeof *a);
	a->param_in = ecalloc(p->nparams + p->nsteps + 1, 1);
	a->input_in = ecalloc(p->ninputs + 1, 1);
}
static void sacc_free(sacc *a) { efree(a->param_in); efree(a->input_in); }
static void sacc_reset(sacc *a, const sk_program *p)
{
	memset(a->param_in, 0, p->nparams + p->nsteps + 1);
	memset(a->input_in, 0, p->ninputs + 1);
	a->weights = a->state = a->maxstep = a->acts = 0;
}

/* the bytes of a converted constant (folded) on the device: a block-quantised weight's dequantisation (a cast to a float type, reshaped or
 * permuted) stays in its blocks where the products read it so: under the numerics llama.cpp, and auto with the priority 'fastest' (each
 * device then multiplies it as it is: integer products of quantised activations, or a float product that dequantises on load) */
static uint64_t folded_bytes(const pctx *c, int32_t i)
{
	const sk_program *p = c->in->p;
	int32_t k = i;
	bool dq = false;
	while (k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].noperands >= 1) {
		const sk_step *o = &p->steps[p->steps[k].operands[0]];
		if (p->steps[k].op == SKOP_CAST && SK_DTYPE_IS_QUANT(o->dtype)) dq = true;
		k = p->steps[k].operands[0];
	}
	if (dq && k >= 0 && p->steps[k].kind == SK_STEP_PARAM && (p->numerics == SK_NUMERICS_LLAMACPP || p->numerics == SK_NUMERICS_MIXED || (p->numerics == SK_NUMERICS_AUTO && p->priority == 1)))
		return c->param_bytes[p->steps[k].index];
	return step_bytes(c, &p->steps[i], true);
}

/* adds the op at position q to the stage: its weights, inputs and (if the program returns it) its result */
static void sacc_add(sacc *a, const pctx *c, uint32_t q, const bool *is_output, const bool *host_take)
{
	const sk_program *p = c->in->p;
	int32_t slot = c->op_step[q];
	const sk_step *s = &p->steps[slot];

	if (c->folded[slot] && !is_output[slot]) return;   /* converted when loading: counted, in its dtype, where it is used */
	for (uint32_t j = 0; j < s->noperands; j++) {
		const sk_step *o = &p->steps[s->operands[j]];

		if (c->folded[s->operands[j]]) {   /* a converted constant: its converted size, once per stage (the original counts only where it is used as it is) */
			if (!a->param_in[p->nparams + s->operands[j]]) { a->param_in[p->nparams + s->operands[j]] = true; a->weights += folded_bytes(c, s->operands[j]); }
			continue;
		}
		if (host_take && host_take[slot] && o->kind == SK_STEP_PARAM) continue;   /* mapped, used in place */
		if (o->kind == SK_STEP_PARAM && !a->param_in[o->index]) { a->param_in[o->index] = true; a->weights += c->param_bytes[o->index]; }
		else if (o->kind == SK_STEP_INPUT && !a->input_in[o->index]) { a->input_in[o->index] = true; a->state += step_bytes(c, o, true); }
	}
	if (is_output[slot]) a->state += c->bytes_max[q];
	if (c->bytes_max[q] > a->maxstep) a->maxstep = c->bytes_max[q];
}

static uint64_t sacc_total(const sacc *a, const pctx *c, uint32_t end_cut)
{
	return a->weights + a->state + a->maxstep + c->cross_max[end_cut];
}

/* ---- devices ---- */

typedef struct {
	pl_target *dev;
	uint64_t usable;                   /* bytes this plan may use (the cap, or what the device has) */
	int group;                         /* physical device: devices with the same group share one budget */
	uint64_t workspace;                /* what the backend keeps on the device for itself (not usable by the plan) */
} pdev;


/* the memory the plan's tensors may use on a device: a cap is the device memory the placement may take in total, so the backend's own
 * memory (the workspace) comes out of it as it comes out of what the device has */
static uint64_t device_usable_ws(const pl_target *d, uint64_t cap, uint64_t reserve)
{
	uint64_t have = d->mem_total ? (uint64_t)((double)d->mem_total * 0.96) : UINT64_MAX;

	if (cap && cap < have) have = cap;
	if (have == UINT64_MAX) return have;
	return have > reserve ? have - reserve : 0;
}


static void fmt_bytes(char *o, size_t n, uint64_t b)
{
	if (b == UINT64_MAX) snprintf(o, n, "unlimited");
	else if (b >= (1ull << 30)) snprintf(o, n, "%.2f GB", (double)b / (double)(1ull << 30));
	else if (b >= (1ull << 20)) snprintf(o, n, "%.1f MB", (double)b / (double)(1ull << 20));
	else snprintf(o, n, "%.1f KB", (double)b / 1024.0);
}

/* ---- the plan ---- */

static const char *const op_names[] = {
	"reshape", "permute_dims", "broadcast_to", "slice", "pad", "flip", "update_slice", "neg", "exp", "log", "sqrt", "sin", "reciprocal", "add", "sub", "mul", "div", "pow", "maximum", "less",
	"equal", "floor_divide", "remainder", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift", "where", "cast", "sum", "max", "prod", "matmul", "take",
	"full", "arange", "contiguous", "scatter_add", "shape_of", "concat", "cos", "tanh", "erf", "sigmoid", "external", "result", "input", "constant", "dim", "topk_values", "topk_indices",
	"rms_norm", "layer_norm", "softmax", "silu", "gelu", "softplus", "rope", "rope_tables", "attention", "attention_kv", "gated_delta_rule", "causal_conv1d", "matmul_nbits", "attention_grad", "rms_norm_grad", "softmax_grad", "silu_grad", "rope_grad", "cross_entropy", "cross_entropy_grad", "adamw", "shard", "philox", "set_rows", "scan", "while_loop", "cond", "custom_vjp"
};
_Static_assert(sizeof(op_names) / sizeof(op_names[0]) == SKOP_COUNT, "op_names follows the Op enum");

const char *pl_op_name(int op) { return op >= 0 && op < SKOP_COUNT ? op_names[op] : "?"; }
static const char *op_name(int op) { return op >= 0 && op < SKOP_COUNT ? op_names[op] : "?"; }

void pl_place_free(pl_plan_out *o)
{
	if (o->st) efree(o->st);
	if (o->step_stage) efree(o->step_stage);
	if (o->host_take) efree(o->host_take);
	free(o->fit_detail);
	memset(o, 0, sizeof *o);
}

/* the breakdown that goes into the error of a plan that does not fit */
static void fit_error(const pctx *c, const pdev *devs, uint32_t nd, const bool *is_output, const bool *host_take, const uint32_t *allow, char *err, size_t errlen, char **detail)
{
	const sk_program *p = c->in->p;
	uint64_t w = 0, st = 0, mx = 0, avail = 0, outb = 0, need;
	bool *seen = ecalloc(p->nparams + 1, 1), *iseen = ecalloc(p->ninputs + 1, 1), *fseen = ecalloc(p->nsteps + 1, 1);
	char b1[32], b2[32], b3[32], b4[32], b5[32], list[600] = "";
	size_t lp = 0;

	for (uint32_t q = 0; q < c->n; q++) {
		const sk_step *s = &p->steps[c->op_step[q]];

		if (c->folded[c->op_step[q]] && !is_output[c->op_step[q]]) continue;
		for (uint32_t j = 0; j < s->noperands; j++) {
			const sk_step *o = &p->steps[s->operands[j]];

			if (c->folded[s->operands[j]]) { if (!fseen[s->operands[j]]) { fseen[s->operands[j]] = true; w += folded_bytes(c, s->operands[j]); } continue; }
			if (host_take[c->op_step[q]] && o->kind == SK_STEP_PARAM) continue;
			if (o->kind == SK_STEP_PARAM && !seen[o->index]) { seen[o->index] = true; w += c->param_bytes[o->index]; }
			else if (o->kind == SK_STEP_INPUT && !iseen[o->index]) { iseen[o->index] = true; st += step_bytes(c, o, true); }
		}
		if (is_output[c->op_step[q]]) outb += c->bytes_max[q];
		if (c->bytes_max[q] > mx) mx = c->bytes_max[q];
	}
	efree(seen); efree(iseen); efree(fseen);
	for (uint32_t i = 0; i < nd; i++) {
		char b[32];

		fmt_bytes(b, sizeof b, devs[i].usable);
		lp += (size_t)snprintf(list + lp, sizeof list - lp, "%s%s %s", i ? ", " : "", devs[i].dev->name, b);
		if (devs[i].usable != UINT64_MAX) avail += devs[i].usable;
	}
	need = w + st + outb + 2 * mx;
	fmt_bytes(b1, sizeof b1, w); fmt_bytes(b2, sizeof b2, st + outb); fmt_bytes(b3, sizeof b3, 2 * mx); fmt_bytes(b4, sizeof b4, avail);
	fmt_bytes(b5, sizeof b5, need > avail ? need - avail : 0);
	snprintf(err, errlen, "The program does not fit the devices: weights %s, state (inputs such as a KV cache, and results) %s at the maximum sizes of the symbolic dimensions (%" PRIu64 "), activations about %s; "
		"available: %s (total %s, short by about %s). Reduce the bounds of the dimensions (Graph::withDimensions(), e.g. the context length), add a device or raise a cap (e.g. 'cpu' => '16G' as the last resort), "
		"or use smaller weights (a quantised model, Float16).",
		b1, b2, c->E_max, b3, list, b4, b5);
	{   /* the same as data (sk_error.detail): what the program needs on a device that would run it alone, and what each device has */
		smart_str d = {0};

		smart_str_append_printf(&d, "{\"needed\":%" PRIu64 ",\"available\":%" PRIu64 ",\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 ",\"extent\":%" PRIu64 ",\"devices\":[",
			need, avail, w, st + outb, 2 * mx, c->E_max);
		for (uint32_t i = 0; i < nd; i++) {
			smart_str_append_printf(&d, "%s{\"device\":\"%s\",\"needed\":%" PRIu64 ",\"available\":", i ? "," : "", devs[i].dev->name, need);
			if (devs[i].usable == UINT64_MAX) smart_str_appends(&d, "null"); else smart_str_append_printf(&d, "%" PRIu64, devs[i].usable);
			smart_str_append_printf(&d, ",\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 ",\"workspace\":%" PRIu64 "}", w, st + outb, 2 * mx, devs[i].workspace);
		}
		/* the stages a pass over the targets in their order would make (each filled up to what it has, the last one takes the rest): where it does not fit */
		smart_str_appends(&d, "],\"stages\":[");
		{
			sacc a;
			uint32_t dv = 0, first = 0, ns = 0;

			sacc_init(&a, p);
			for (uint32_t q = 0; q <= c->n && nd; q++) {
				bool close = q == c->n;

				if (!close && dv + 1 < nd) {   /* would this op overflow the current target, or is it not allowed there? */
					sacc t = a;
					uint64_t need_q;

					t.param_in = ecalloc(p->nparams + p->nsteps + 1, 1); t.input_in = ecalloc(p->ninputs + 1, 1);
					memcpy(t.param_in, a.param_in, p->nparams + p->nsteps + 1); memcpy(t.input_in, a.input_in, p->ninputs + 1);
					sacc_add(&t, c, q, is_output, host_take);
					need_q = sacc_total(&t, c, q + 1) + devs[dv].workspace;
					sacc_free(&t);
					if ((q > first && devs[dv].usable != UINT64_MAX && need_q > devs[dv].usable + devs[dv].workspace) || !(allow[q] >> dv & 1u)) close = q > first;
				}
				if (close) {
					uint64_t acts = a.maxstep + c->cross_max[q], need_s = a.weights + a.state + acts;

					smart_str_append_printf(&d, "%s{\"target\":\"%s\",\"first_step\":%d,\"operations\":%u,\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 ",\"workspace\":%" PRIu64 ",\"needed\":%" PRIu64 ",\"available\":",
						ns ? "," : "", devs[dv].dev->name, first < c->n ? c->op_step[first] : -1, q - first, a.weights, a.state, acts, devs[dv].workspace, need_s);
					if (devs[dv].usable == UINT64_MAX) smart_str_appends(&d, "null"); else smart_str_append_printf(&d, "%" PRIu64, devs[dv].usable);
					smart_str_append_printf(&d, ",\"fits\":%s}", devs[dv].usable == UINT64_MAX || need_s <= devs[dv].usable ? "true" : "false");
					ns++;
					if (q == c->n) break;
					sacc_reset(&a, p);
					first = q;
					if (dv + 1 < nd) dv++;
				}
				sacc_add(&a, c, q, is_output, host_take);
			}
			sacc_free(&a);
		}
		smart_str_appends(&d, "]}");
		free(*detail);
		*detail = strdup(ZSTR_VAL(d.s));
		smart_str_free(&d);
	}
}

/* ---- the search ---- */

typedef struct {
	uint32_t first, last;              /* indices into cand[] */
	int dev;                           /* 0..nd-1, nd = the host (a gather in place) */
} blk;

typedef struct {
	const pctx *c;
	const bool *is_output, *host_take;
	uint32_t nd, M;                    /* real devices; cut candidates */
	uint32_t *cand;                    /* positions */
	uint64_t *mem;                     /* M x M: memory of the block between two candidates, UINT64_MAX: nothing holds it */
	uint64_t *xmem;                    /* nd x M x M: what the decompositions of the block need beyond that on device d (NULL: nothing) */
	uint32_t *bad;                     /* (nd+1) x (n+1): positions before q that do not allow the device */
	double *tp;                        /* (nd+1) x (n+1): prefix sums of the time of the operations on the device */
	const pl_prof *pr;                 /* nd profiles */
	double pen;                        /* what a block costs besides its time: a gain has to be worth it */
} dpc;

static double hop_time(const dpc *x, int a, int b, uint64_t bytes)
{
	double h = 0;

	if (a < (int)x->nd) h += x->pr[a].hop_lat + (x->pr[a].link > 0 ? (double)bytes / x->pr[a].link : 0);
	if (b < (int)x->nd) h += x->pr[b].hop_lat + (x->pr[b].link > 0 ? (double)bytes / x->pr[b].link : 0);
	return h;
}

static double block_time(const dpc *x, int d, uint32_t i, uint32_t j)
{
	size_t W = (size_t)x->c->n + 1;
	double t = x->tp[(size_t)d * W + x->cand[j]] - x->tp[(size_t)d * W + x->cand[i]];

	return d < (int)x->nd ? t + x->pr[d].run_ovh : t;
}

static bool block_allowed(const dpc *x, int d, uint32_t i, uint32_t j)
{
	size_t W = (size_t)x->c->n + 1;

	return x->bad[(size_t)d * W + x->cand[j]] == x->bad[(size_t)d * W + x->cand[i]];
}

/* the cheapest chain of blocks; usable: the memory each device may use in this attempt. monotone: a device appears at most once, in the order listed */
static bool run_dp(const dpc *x, bool monotone, const uint64_t *usable, const double *weight, blk *out, uint32_t *nout, double *cost_out)
{
	size_t M = x->M, D = (size_t)x->nd + 1;
	double *f = emalloc(M * D * sizeof(double));
	int32_t *pi = emalloc(M * D * sizeof(int32_t)), *pd = emalloc(M * D * sizeof(int32_t));
	bool ok = false;
	double best = INFINITY;
	int bd = -1;

	for (size_t k = 0; k < M * D; k++) { f[k] = INFINITY; pi[k] = -1; pd[k] = -1; }
	for (uint32_t j = 1; j < M; j++) {
		for (uint32_t i = 0; i < j; i++) {
			uint64_t mm = x->mem[(size_t)i * M + j];

			if (mm == UINT64_MAX) continue;
			for (int d = 0; d < (int)D; d++) {
				double bc;

				if (!block_allowed(x, d, i, j)) continue;
				if (d < (int)x->nd && mm + (x->xmem ? x->xmem[((size_t)d * M + i) * M + j] : 0) > usable[d]) continue;
				bc = block_time(x, d, i, j) * (weight && d < (int)x->nd ? weight[d] : 1.0);
				if (i == 0) {
					if (bc < f[(size_t)j * D + d]) { f[(size_t)j * D + d] = bc; pi[(size_t)j * D + d] = -1; pd[(size_t)j * D + d] = -1; }
					continue;
				}
				for (int q = 0; q < (int)D; q++) {
					double cost;
					double fp = f[(size_t)i * D + q];

					if (q == d || fp == INFINITY) continue;
					if (monotone && q < (int)x->nd && d < (int)x->nd && q > d) continue;
					cost = fp + bc + x->pen + hop_time(x, q, d, x->c->cross_typ[x->cand[i]]);
					if (cost < f[(size_t)j * D + d]) { f[(size_t)j * D + d] = cost; pi[(size_t)j * D + d] = (int32_t)i; pd[(size_t)j * D + d] = q; }
				}
			}
		}
	}
	for (int d = 0; d < (int)D; d++) if (f[(M - 1) * D + d] < best) { best = f[(M - 1) * D + d]; bd = d; }
	if (bd >= 0) {
		blk tmp[256];
		uint32_t nt = 0, j = (uint32_t)(M - 1);
		int d = bd;

		for (;;) {
			int32_t i = pi[(size_t)j * D + d], q = pd[(size_t)j * D + d];

			if (nt == 256) { best = INFINITY; break; }
			tmp[nt].first = i < 0 ? 0 : (uint32_t)i; tmp[nt].last = j; tmp[nt].dev = d; nt++;
			if (i < 0) break;
			j = (uint32_t)i; d = q;
		}
		if (best < INFINITY) {
			for (uint32_t k = 0; k < nt; k++) out[k] = tmp[nt - 1 - k];
			*nout = nt; *cost_out = best; ok = true;
		}
	}
	efree(f); efree(pi); efree(pd);
	return ok;
}

/* the plan under the memory limits of the devices that share a physical device and of a device that holds several blocks: the chain is searched with the limits made smaller until it fits */
typedef struct { uint64_t *usable; int *group; uint64_t *group_cap; uint32_t nd; int ngroups; } limits;

/* does the chain fit the devices and the physical devices they share? bad[d]: device d holds more than it may */
static bool chain_fits(const dpc *x, const limits *lim, const blk *out, uint32_t nout, bool *bad, bool debug, const char *what, int attempt)
{
	uint64_t used[32] = {0}, gused[32] = {0};
	bool fits = true;

	for (uint32_t k = 0; k < nout; k++) {
		if (out[k].dev >= (int)lim->nd) continue;
		uint64_t xm = x->xmem ? x->xmem[((size_t)out[k].dev * x->M + out[k].first) * x->M + out[k].last] : 0;
		used[out[k].dev] += x->mem[(size_t)out[k].first * x->M + out[k].last] + xm;
		gused[lim->group[out[k].dev]] += x->mem[(size_t)out[k].first * x->M + out[k].last] + xm;
	}
	for (uint32_t d = 0; d < lim->nd; d++) {
		bad[d] = used[d] > lim->usable[d] || gused[lim->group[d]] > lim->group_cap[lim->group[d]];
		if (bad[d]) fits = false;
	}
	if (debug) {
		fprintf(stderr, "placement search %s %d: %u blocks;", what, attempt, nout);
		for (uint32_t d = 0; d < lim->nd; d++) fprintf(stderr, " dev %u %.2f / %.2f GB", d, used[d] / 1e9, lim->usable[d] / 1e9);
		fprintf(stderr, "%s\n", fits ? " fits" : "");
	}
	return fits;
}

static double chain_cost(const dpc *x, const blk *out, uint32_t nout);

/* a chain that fits, made faster by moving the boundaries between its blocks (the weighted search moves whole regions of equal layers
 * at once: this gives back to the faster device what still fits on it) */
static void refine(const dpc *x, const limits *lim, blk *out, uint32_t nout)
{
	bool bad[33];
	double cur = chain_cost(x, out, nout);
	for (int round = 0; round < 64; round++) {
		bool better = false;
		for (uint32_t k = 0; k + 1 < nout; k++) {
			uint32_t keep = out[k].last, best = keep;
			for (uint32_t m = out[k].first + 1; m < out[k + 1].last; m++) {
				if (m == keep) continue;
				if (x->mem[(size_t)out[k].first * x->M + m] == UINT64_MAX || x->mem[(size_t)m * x->M + out[k + 1].last] == UINT64_MAX) continue;
				if (!block_allowed(x, out[k].dev, out[k].first, m) || !block_allowed(x, out[k + 1].dev, m, out[k + 1].last)) continue;
				out[k].last = m; out[k + 1].first = m;
				double c = chain_cost(x, out, nout);
				if (c < cur - 1e-12 && chain_fits(x, lim, out, nout, bad, false, "", 0)) { cur = c; best = m; better = true; }
				out[k].last = keep; out[k + 1].first = keep;
			}
			out[k].last = best; out[k + 1].first = best;
		}
		if (!better) break;
	}
}

/* the time of a chain (unweighted) */
static double chain_cost(const dpc *x, const blk *out, uint32_t nout)
{
	double c = 0;
	for (uint32_t k = 0; k < nout; k++) {
		c += block_time(x, out[k].dev, out[k].first, out[k].last);
		if (k) c += x->pen + hop_time(x, out[k - 1].dev, out[k].dev, x->c->cross_typ[x->cand[out[k].first]]);
	}
	return c;
}

/* the plan under the memory limits of the devices that share a physical device and of a device that holds several blocks. The chain of the
 * cheapest blocks can put more on a fast device than it holds (each block fits, their sum does not): the time of the blocks on the devices
 * that were over is weighted up, by the smallest factor (bisected) with which the chain fits, so the least work moves off them. If no factor
 * does, the per-block limits of those devices are made smaller, as before */
static bool search(const dpc *x, bool monotone, const limits *lim, blk *out, uint32_t *nout, double *cost)
{
	uint64_t *u = emalloc((lim->nd + 1) * sizeof(uint64_t));
	double *w = emalloc((lim->nd + 1) * sizeof(double));
	bool *bad = ecalloc(lim->nd + 1, sizeof(bool)), *over = ecalloc(lim->nd + 1, sizeof(bool));
	blk *best = emalloc(256 * sizeof(blk));
	uint32_t nbest = 0;
	bool ok = false, dbg = getenv("SKEIN_PLACE_DEBUG") != NULL;
	const char *what = monotone ? "monotone" : "free";

	memcpy(u, lim->usable, lim->nd * sizeof(uint64_t));
	for (uint32_t d = 0; d < lim->nd; d++) w[d] = 1.0;
	if (!run_dp(x, monotone, u, w, out, nout, cost)) goto done;
	if (chain_fits(x, lim, out, *nout, over, dbg, what, 0)) { ok = true; goto done; }
	{   /* f: the weight of the devices that were over. Below the factor they stay over, above it the work lands elsewhere (which may then be
		 * over itself): bisected to where both sides fit */
		double lo = 1.0, hi = 0;
		bool found = false;
		for (double f = 2.0; f <= 1e6 && hi == 0; f *= 2) {
			for (uint32_t d = 0; d < lim->nd; d++) w[d] = over[d] ? f : 1.0;
			if (!run_dp(x, monotone, u, w, out, nout, cost)) { lo = f; continue; }
			bool fits = chain_fits(x, lim, out, *nout, bad, dbg, what, (int)f), still = false;
			for (uint32_t d = 0; d < lim->nd; d++) if (over[d] && bad[d]) still = true;
			if (fits) { found = true; memcpy(best, out, *nout * sizeof(blk)); nbest = *nout; }
			if (still) lo = f; else hi = f;
		}
		for (int it = 0; it < 16 && hi > 0 && !found; it++) {
			double mid = (lo + hi) / 2;
			for (uint32_t d = 0; d < lim->nd; d++) w[d] = over[d] ? mid : 1.0;
			if (!run_dp(x, monotone, u, w, out, nout, cost)) { lo = mid; continue; }
			bool fits = chain_fits(x, lim, out, *nout, bad, dbg, what, (int)(mid * 1000)), still = false;
			for (uint32_t d = 0; d < lim->nd; d++) if (over[d] && bad[d]) still = true;
			if (fits) { found = true; memcpy(best, out, *nout * sizeof(blk)); nbest = *nout; break; }
			if (still) lo = mid; else hi = mid;
		}
		if (found) refine(x, lim, best, nbest);
	}
	/* and the per-block limits of the devices that are over made smaller (that keeps several devices of one card in use where the weights move
	 * all at once): the faster of the two plans */
	{
		bool shrunk = false;
		for (uint32_t d = 0; d < lim->nd; d++) w[d] = 1.0;
		memcpy(u, lim->usable, lim->nd * sizeof(uint64_t));
		bool *ov = ecalloc(lim->nd + 1, sizeof(bool));
		memcpy(ov, over, lim->nd * sizeof(bool));
		for (int attempt = 1; attempt < 12; attempt++) {
			for (uint32_t d = 0; d < lim->nd; d++) if (ov[d]) u[d] = u[d] / 10 * 7;
			if (!run_dp(x, monotone, u, w, out, nout, cost)) break;
			if (chain_fits(x, lim, out, *nout, ov, dbg, what, attempt)) { shrunk = true; break; }
		}
		efree(ov);
		if (shrunk && (nbest == 0 || chain_cost(x, out, *nout) <= chain_cost(x, best, nbest))) ok = true;
		else if (nbest) { memcpy(out, best, nbest * sizeof(blk)); *nout = nbest; ok = true; }
	}
done:
	if (ok) *cost = chain_cost(x, out, *nout);
	efree(u); efree(w); efree(bad); efree(over); efree(best);
	return ok;
}

static int find_op(const char *name)
{
	for (int i = 0; i < SKOP_COUNT; i++) if (!strcmp(op_names[i], name)) return i;
	return -1;
}

static bool param_on_host(const DLManagedTensorVersioned *t)
{
	int64_t acc = 1;
	int dt;

	if (!t || (t->dl_tensor.device.device_type != kDLCPU && t->dl_tensor.device.device_type != kDLCUDAHost)) return false;
	for (int i = t->dl_tensor.ndim - 1; i >= 0; i--) {
		int64_t st = t->dl_tensor.strides ? t->dl_tensor.strides[i] : acc;
		if (t->dl_tensor.shape[i] > 1 && st != acc) return false;
		acc *= t->dl_tensor.shape[i] ? t->dl_tensor.shape[i] : 1;
	}
	(void)dt;
	return true;
}

#define HOST_TAKE_MIN (16ull << 20)

/* Plans the placement. false: err says why (a ValueError is thrown by the caller). */
bool pl_place(const pl_place_in *in, pl_plan_out *out, char *err, size_t errlen)
{
	const sk_program *p = in->p;
	pctx c;
	pdev devs[32];
	pl_prof pr[32], pr_host;
	uint32_t nd = 0;
	bool *is_output = ecalloc(p->nsteps + 1, 1), *host_take = ecalloc(p->nsteps + 1, 1);
	int32_t *stage_of_pos = NULL;
	uint64_t group_cap[32], usable[32];
	int group[32];
	char *phys_seen[32];
	int ngroups = 0;
	const skj *profdoc = NULL;
	bool ok = false;
	uint32_t *allow = NULL, *cand = NULL;
	uint64_t *mem = NULL;
	uint32_t *bad = NULL;
	double *tp = NULL;
	blk blks[256], blks_m[256], blks_f[256];
	uint32_t nb = 0, nb_m = 0, nb_f = 0, M = 0;
	pl_stage *st = NULL;

	memset(out, 0, sizeof *out);
	for (uint32_t k = 0; k < p->noutputs; k++) is_output[p->outputs[k]] = true;
	pctx_init(&c, in);
	profdoc = in->profile;
	pl_profile_for(in->host, profdoc, &pr_host, NULL, NULL);
	for (uint32_t i = 0; i < in->ndev && nd < 32; i++) {
		int g = -1;

		devs[nd].dev = in->devs[i];
		pl_profile_for(in->devs[i], profdoc, &pr[nd], in->probe, in->ctx);
		{ uint64_t ws = in->devs[i]->learned_ws ? in->devs[i]->learned_ws : pr[nd].workspace > 0 ? (uint64_t)pr[nd].workspace : 0;   /* learned, else the profile's or the default */
		devs[nd].usable = device_usable_ws(in->devs[i], in->caps ? in->caps[i] : 0, ws);
		devs[nd].workspace = ws;
		for (int q = 0; q < ngroups; q++) if (!strcmp(phys_seen[q], in->devs[i]->phys)) g = q;
		if (g < 0) { g = ngroups; phys_seen[ngroups] = in->devs[i]->phys; group_cap[ngroups] = device_usable_ws(in->devs[i], 0, ws); ngroups++; } }
		devs[nd].group = g; group[nd] = g;
		usable[nd] = devs[nd].usable < group_cap[g] ? devs[nd].usable : group_cap[g];
		nd++;
	}
	/* which operations are gathers in place on the host, and what is pinned where */
	allow = emalloc((c.n + 1) * sizeof(uint32_t));
	{
		const uint32_t all = nd >= 32 ? 0xffffffffu : (1u << nd) - 1;
		int pin_dev[SKOP_COUNT];
		bool pin_host[SKOP_COUNT];

		for (int i = 0; i < SKOP_COUNT; i++) { pin_dev[i] = -1; pin_host[i] = false; }
		if (in->pins && in->pins->kind == SKJ_OBJ) {
			for (const skj *z = in->pins->child; z; z = z->next) {
				int op = z->key ? find_op(z->key) : -1;
				pl_target *pd;

				if (op < 0) { snprintf(err, errlen, "The option 'pins' names an operation that does not exist: '%s'", z->key ? z->key : "?"); goto done; }
				pd = NULL;
				if (z->kind == SKJ_STR) for (uint32_t d = 0; d < nd; d++) if (!strcmp(devs[d].dev->name, z->str)) pd = devs[d].dev;
				if (!pd && z->kind == SKJ_STR) pd = in->find ? in->find(in->ctx, z->str) : NULL;
				if (!pd) { snprintf(err, errlen, "The option 'pins' maps '%s' to a device that does not exist", z->key); goto done; }
				for (uint32_t d = 0; d < nd; d++) if (devs[d].dev == pd) pin_dev[op] = (int)d;
				if (pin_dev[op] < 0) {
					if (pd == in->host) pin_host[op] = true;
					else { snprintf(err, errlen, "The option 'pins' puts '%s' on %s, which is not among the devices", z->key, pd->name); goto done; }
				}
			}
		}
		/* a large table in host memory is gathered on the host (only the selected rows move) when no GPU holds all the weights: the plan has several
		 * stages anyway and the table stays out of GPU memory. When one does, the table goes there too: one stage (in-place state, CUDA graphs). */
		bool gpu_holds_all = false;
		{
			uint64_t wall = 0;
			for (uint32_t k = 0; k < p->nparams; k++) wall += c.param_bytes[k];
			for (uint32_t d = 0; d < nd; d++) if (devs[d].dev->kind != PL_CPU && (devs[d].usable == UINT64_MAX || devs[d].usable >= wall + wall / 10)) gpu_holds_all = true;
		}
		for (uint32_t q = 0; q < c.n; q++) {
			const sk_step *s = &p->steps[c.op_step[q]];
			uint32_t m = all;

			if (s->op == SKOP_TAKE && s->noperands >= 1 && p->steps[s->operands[0]].kind == SK_STEP_PARAM && in->params) {
				const sk_step *tab = &p->steps[s->operands[0]];
				int ax = (int)s->iv[0];

				if (ax < 0) ax += tab->ndim;
				if (ax == 0 && tab->ndim >= 1 && param_on_host(in->params[tab->index]) && ((c.param_bytes[tab->index] >= HOST_TAKE_MIN && !gpu_holds_all) || pin_host[s->op] || (pin_dev[s->op] >= 0 && devs[pin_dev[s->op]].dev == in->host && c.param_bytes[tab->index] >= (1ull << 20)))) {
					host_take[c.op_step[q]] = true;
					m = 1u << nd;
					allow[q] = m;
					continue;
				}
			}
			if (pin_dev[s->op] >= 0) m = 1u << pin_dev[s->op];
			else if (pin_host[s->op]) { snprintf(err, errlen, "The option 'pins' puts '%s' on the host, which only a take from a mapped table can do (the operation here is not one)", op_name(s->op)); goto done; }
			if (in->allow) for (uint32_t d = 0; d < nd; d++) if ((m >> d & 1u) && !in->allow(in->allow_ctx, (uint32_t)c.op_step[q], d)) m &= ~(1u << d);
			if (!m) {
				snprintf(err, errlen, "No target of the placement can run the operation '%s' (step %d)%s", s->op == SKOP_EXTERNAL && s->name ? s->name : op_name(s->op), c.op_step[q],
					pin_dev[s->op] >= 0 ? ": it is pinned to a target whose backend does not run it" : "");
				goto done;
			}
			allow[q] = m;
		}
	}
	stage_of_pos = emalloc((c.n + 1) * sizeof(int32_t));
	for (uint32_t q = 0; q < c.n; q++) stage_of_pos[q] = -1;
	if (!c.n) {   /* nothing to compute: no stage */
		out->step_stage = emalloc((p->nsteps + 1) * sizeof(int32_t));
		for (uint32_t i = 0; i < p->nsteps; i++) out->step_stage[i] = -1;
		out->host_take = host_take; host_take = NULL;
		out->E_typ = c.E_typ; out->E_max = c.E_max;
		ok = true;
		goto done;
	}
	{
		const size_t W = (size_t)c.n + 1, D = (size_t)nd + 1;
		sacc a;
		uint64_t maxcap = 0;
		bool *isc = ecalloc(c.n + 2, 1);
		double t0 = INFINITY;

		for (uint32_t d = 0; d < nd; d++) if (usable[d] > maxcap) maxcap = usable[d];
		/* the time of every operation on every device, averaged over the workloads (the sizes the program is used with, by weight), then prefix sums; the allowed-device counts */
		tp = ecalloc(D * W, sizeof(double));
		bad = ecalloc(D * W, sizeof(uint32_t));
		{
			const skj *wl = in->workload && in->workload->kind == SKJ_ARR ? in->workload : NULL;
			uint32_t nw = wl ? (uint32_t)wl->n : 0;
			uint64_t *cross_acc = nw ? ecalloc(c.n + 2, sizeof(uint64_t)) : NULL;
			double wtotal = 0;
			const skj *entry = wl ? wl->child : NULL;

			for (const skj *wz = entry; wz; wz = wz->next) {
				const skj *wt = skj_get(wz, "weight");

				wtotal += wt && wt->kind == SKJ_NUM ? wt->num : 1.0;
			}
			for (uint32_t wi = 0; wi < (nw ? nw : 1); wi++, entry = entry ? entry->next : NULL) {
				pctx cw;
				pl_place_in iw;
				sk_dim_range *dw = NULL;
				uint32_t ndw = 0;
				pctx *cc = &c;
				double weight = 1.0;

				if (nw) {   /* this workload's sizes of the named dimensions, instead of the typical ones */
					const skj *wt;

					if (!entry || entry->kind != SKJ_OBJ) { snprintf(err, errlen, "The option 'workload' is a list of arrays: ['<dimension>' => size, ..., 'weight' => w]"); goto done; }
					wt = skj_get(entry, "weight");
					if (wt && wt->kind == SKJ_NUM) weight = wt->num;
					weight /= wtotal > 0 ? wtotal : 1;
					dw = ecalloc(in->ndims + entry->n + 1, sizeof *dw);
					for (uint32_t k = 0; k < in->ndims; k++) dw[ndw++] = in->dims[k];
					for (const skj *v = entry->child; v; v = v->next) {
						int64_t sz, mx;
						uint32_t k;

						if (!v->key || !strcmp(v->key, "weight") || v->kind != SKJ_NUM) continue;
						sz = (int64_t)v->num; mx = sz;
						for (k = 0; k < ndw; k++) if (!strcmp(dw[k].name, v->key)) break;
						if (k < ndw && dw[k].max > mx) mx = dw[k].max;
						if (k == ndw) ndw++;
						dw[k].name = v->key; dw[k].min = sz; dw[k].typical = sz; dw[k].max = mx;
					}
					iw = *in; iw.dims = dw; iw.ndims = ndw; iw.inputs = NULL; iw.have_actual = false; iw.dims_typ = NULL;
					pctx_init(&cw, &iw);
					cc = &cw;
				}
				for (uint32_t q = 0; q < c.n; q++) {
					const sk_step *s = &p->steps[c.op_step[q]];
					uint64_t touch = cc->bytes_typ[q];
					double flops = 0;
					int cls = 0;

					for (uint32_t j = 0; j < s->noperands; j++) {
						const sk_step *o = &p->steps[s->operands[j]];

						if (s->op == SKOP_TAKE && j == 0) continue;   /* only the selected rows are read */
						touch += o->kind == SK_STEP_PARAM ? cc->param_bytes[o->index] : (o->kind == SK_STEP_INPUT || (o->kind == SK_STEP_OP && cc->step_pos[s->operands[j]] >= 0)) ? step_bytes(cc, o, false) : 0;
					}
					if (s->op == SKOP_MATMUL && s->noperands >= 2) {
						const sk_step *a0 = &p->steps[s->operands[0]];
						uint64_t k = a0->ndim > 0 ? dim_size(cc, a0, a0->ndim - 1, false) : 1, oe = s->dtype >= 0 ? cc->bytes_typ[q] * 8 / (pl_dt_bits(s->dtype) ? pl_dt_bits(s->dtype) : 8) : 0;

						flops = 2.0 * (double)oe * (double)k;
						cls = s->dtype == SK_FLOAT16 || s->dtype == SK_BFLOAT16 ? 1 : (s->dtype == SK_INT8 || s->dtype == SK_UINT8) ? 2 : 0;
					}
					for (uint32_t d = 0; d <= nd; d++) {
						const pl_prof *pf = d < nd ? &pr[d] : &pr_host;
						double bw = pf->opbw[s->op] > 0 ? pf->opbw[s->op] : pf->bw;
						double tc = flops > 0 && pf->tput[cls] > 0 ? flops / pf->tput[cls] : 0, tm = bw > 0 ? (double)touch / bw : 0;

						tp[d * W + q + 1] += weight * ((tc > tm ? tc : tm) + pf->op_lat);
						if (in->decomp_ops && d < nd) {   /* the target runs the step's decomposition: its operations and what they move */
							size_t k = (size_t)c.op_step[q] * nd + d;
							tp[d * W + q + 1] += weight * ((double)in->decomp_ops[k] * pf->op_lat + (bw > 0 ? (double)in->decomp_bytes[k] / bw : 0));
						}
						if (wi == 0) bad[d * W + q + 1] = bad[d * W + q] + ((allow[q] >> d) & 1u ? 0u : 1u);
					}
				}
				if (nw) {
					for (uint32_t q = 0; q <= c.n; q++) cross_acc[q] += (uint64_t)(weight * (double)cc->cross_typ[q]);
					pctx_free(&cw);
					efree(dw);
				}
			}
			for (uint32_t d = 0; d <= nd; d++) for (uint32_t q = 0; q < c.n; q++) tp[d * W + q + 1] += tp[d * W + q];
			if (nw) { memcpy(c.cross_typ, cross_acc, (c.n + 1) * sizeof(uint64_t)); efree(cross_acc); }
		}
		for (uint32_t d = 0; d < nd; d++) { double t = tp[d * W + c.n] + pr[d].run_ovh; if (t < t0) t0 = t; }
		/* where a block may end: where least has to cross, and where what is allowed changes */
		isc[0] = isc[c.n] = true;
		for (uint32_t q = 1; q < c.n; q++) {
			uint64_t lo = UINT64_MAX;

			for (uint32_t k = q > 24 ? q - 24 : 1; k <= q + 24 && k < c.n; k++) if (c.cross_typ[k] < lo) lo = c.cross_typ[k];
			if (c.cross_typ[q] <= lo + lo / 8) isc[q] = true;
			if (allow[q] != allow[q - 1]) isc[q] = true;
		}
		for (uint32_t q = 0; q <= c.n; q++) if (isc[q]) M++;
		if (M > 1500) {   /* thin out: every k-th, keeping the forced ones */
			uint32_t keep = (M + 1499) / 1500, seen = 0;

			for (uint32_t q = 1; q < c.n; q++) if (isc[q] && allow[q] == allow[q - 1]) { if (seen++ % keep) isc[q] = false; }
			M = 0;
			for (uint32_t q = 0; q <= c.n; q++) if (isc[q]) M++;
		}
		if (in->unit) {   /* no block ends inside a group that stays together: between its first and its last position */
			for (uint32_t q = 0; q < c.n; q++) {
				int32_t u = in->unit[c.op_step[q]];
				if (u < 0) continue;
				for (uint32_t r = q + 1; r < c.n; r++) if (in->unit[c.op_step[r]] == u) for (uint32_t k = q + 1; k <= r; k++) isc[k] = false;
			}
			for (uint32_t q = 0; q < c.n; q++) {   /* the places either side of a group are candidates instead (the cut inside may have been the only one near) */
				int32_t u = in->unit[c.op_step[q]];
				if (u < 0) continue;
				if (q == 0 || in->unit[c.op_step[q - 1]] != u) { bool first = true; for (uint32_t k = 0; k < q && first; k++) if (in->unit[c.op_step[k]] == u) first = false; if (first) isc[q] = true; }
				bool last = true;
				for (uint32_t k = q + 1; k < c.n && last; k++) if (in->unit[c.op_step[k]] == u) last = false;
				if (last) isc[q + 1] = true;
			}
			M = 0;
			for (uint32_t q = 0; q <= c.n; q++) if (isc[q]) M++;
		}
		/* a slot pool (an input that set_rows writes) is read and written in one stage: no block ends between its first reader and its write (the
		 * pool lives on that stage's device and is written in place there) */
		for (uint32_t q = 0; q < c.n; q++) {
			const sk_step *w = &p->steps[c.op_step[q]];
			uint32_t r0 = q;
			if (w->op != SKOP_SET_ROWS || w->noperands < 1 || p->steps[w->operands[0]].kind != SK_STEP_INPUT) continue;
			for (uint32_t r = 0; r < q && r0 == q; r++) for (uint32_t j = 0; j < p->steps[c.op_step[r]].noperands; j++) if (p->steps[c.op_step[r]].operands[j] == w->operands[0]) { r0 = r; break; }
			for (uint32_t k = r0 + 1; k <= q; k++) isc[k] = false;
			isc[r0] = true; isc[q + 1] = true;
		}
		M = 0;
		for (uint32_t q = 0; q <= c.n; q++) if (isc[q]) M++;
		cand = emalloc((M + 1) * sizeof(uint32_t));
		{ uint32_t m = 0; for (uint32_t q = 0; q <= c.n; q++) if (isc[q]) cand[m++] = q; }
		efree(isc);
		mem = emalloc((size_t)M * M * sizeof(uint64_t));
		sacc_init(&a, p);
		for (uint32_t i = 0; i < M; i++) {
			uint32_t j = i + 1;

			sacc_reset(&a, p);
			for (uint32_t k = 0; k < M; k++) mem[(size_t)i * M + k] = UINT64_MAX;
			for (uint32_t q = cand[i]; q < c.n && j < M; q++) {
				sacc_add(&a, &c, q, is_output, host_take);
				while (j < M && cand[j] == q + 1) { mem[(size_t)i * M + j] = sacc_total(&a, &c, q + 1); j++; }
				if (a.weights + a.state + a.maxstep > (maxcap ? maxcap : UINT64_MAX) && !host_take[c.op_step[q]]) break;   /* no device holds more */
			}
		}
		sacc_free(&a);
		{
			dpc x;
			limits lim;
			double cost_f = INFINITY, cost_m = INFINITY, best_single = INFINITY;
			bool have_free = false, have_mono = false, single = false;
			blk bs[256];
			uint32_t nbs = 0;
			uint64_t *u1 = emalloc((nd + 1) * sizeof(uint64_t));

			memset(&x, 0, sizeof x);
			x.c = &c; x.is_output = is_output; x.host_take = host_take; x.nd = nd; x.M = M; x.cand = cand; x.mem = mem; x.bad = bad; x.tp = tp; x.pr = pr;
			x.xmem = NULL;
			if (in->decomp_peak) {   /* per device and block: the largest intermediate of a decomposition that device runs in it */
				x.xmem = ecalloc((size_t)nd * M * M + 1, sizeof(uint64_t));
				for (uint32_t d = 0; d < nd; d++) for (uint32_t i = 0; i < M; i++) {
					uint64_t mx = 0;
					uint32_t j = i + 1;
					for (uint32_t q = cand[i]; q < c.n && j < M; q++) {
						uint64_t v = in->decomp_peak[(size_t)c.op_step[q] * nd + d];
						if (v > mx) mx = v;
						while (j < M && cand[j] == q + 1) { x.xmem[((size_t)d * M + i) * M + j] = mx; j++; }
					}
				}
			}
			x.pen = t0 * 0.03 > 20e-6 ? t0 * 0.03 : 20e-6;
			lim.usable = usable; lim.group = group; lim.group_cap = group_cap; lim.nd = nd; lim.ngroups = ngroups;
			if (in->mode != PL_PLACE_PIPELINE) {   /* one device: the cheapest of those that hold it (the gathers in place aside) */
				for (uint32_t d = 0; d < nd; d++) {
					blk tb[256];
					uint32_t nt = 0;
					double cs;

					for (uint32_t k = 0; k < nd; k++) u1[k] = k == d ? usable[k] : 0;
					if (!run_dp(&x, true, u1, NULL, tb, &nt, &cs)) continue;
					if (cs < best_single) { best_single = cs; memcpy(bs, tb, nt * sizeof(blk)); nbs = nt; single = true; }
				}
			}
			if (!single && in->mode == PL_PLACE_SINGLE) { efree(u1); fit_error(&c, devs, nd, is_output, host_take, allow, err, errlen, &out->fit_detail); goto done_dp; }
			if (in->mode != PL_PLACE_SINGLE) {
				have_mono = search(&x, true, &lim, blks_m, &nb_m, &cost_m);
				have_free = nd > 1 && search(&x, false, &lim, blks_f, &nb_f, &cost_f);
			}
			if (!single && !have_mono && !have_free) { efree(u1); fit_error(&c, devs, nd, is_output, host_take, allow, err, errlen, &out->fit_detail); goto done_dp; }
			{   /* the plan that uses one device, if there is one; another plan has to be at least 10% faster to replace it, and interleaving 10% faster than one pass over the devices */
				int pick = single ? 0 : have_mono ? 1 : 2;
				double cur = single ? best_single : have_mono ? cost_m : cost_f;

				if (have_mono && pick == 0 && cost_m < 0.9 * cur) { pick = 1; cur = cost_m; }
				if (have_free && pick != 2 && cost_f < 0.9 * cur) { pick = 2; cur = cost_f; }
				if (pick == 0) { memcpy(blks, bs, nbs * sizeof(blk)); nb = nbs; }
				else if (pick == 1) { memcpy(blks, blks_m, nb_m * sizeof(blk)); nb = nb_m; }
				else { memcpy(blks, blks_f, nb_f * sizeof(blk)); nb = nb_f; }
			}
			efree(u1);
			ok = true;
done_dp:
			if (x.xmem) efree(x.xmem);
		}
	}
	if (!ok) goto done;
	ok = false;
	/* the stages */
	{
		sacc a;
		double total = 0;

		st = emalloc((nb ? nb : 1) * sizeof *st);
		memset(st, 0, (nb ? nb : 1) * sizeof *st);
		sacc_init(&a, p);
		for (uint32_t s = 0; s < nb; s++) {
			uint32_t first = cand[blks[s].first], last = cand[blks[s].last];
			bool host = blks[s].dev >= (int)nd;
			size_t W = (size_t)c.n + 1;
			const pl_prof *pf = host ? &pr_host : &pr[blks[s].dev];

			sacc_reset(&a, p);
			for (uint32_t k = first; k < last; k++) { sacc_add(&a, &c, k, is_output, host_take); stage_of_pos[k] = (int32_t)s; }
			st[s].dev = host ? in->host : devs[blks[s].dev].dev;
			st[s].first = first; st[s].last = last; st[s].host_take = host;
			st[s].usable = host ? 0 : usable[blks[s].dev];
			st[s].workspace = host ? 0 : devs[blks[s].dev].workspace;
			st[s].weights = a.weights; st[s].state = a.state; st[s].acts = a.maxstep + c.cross_max[last];
			st[s].cross_out = last < c.n ? c.cross_typ[last] : 0;
			st[s].time = tp[(size_t)blks[s].dev * W + last] - tp[(size_t)blks[s].dev * W + first] + (host ? 0 : pf->run_ovh);
			if (s > 0) st[s].time += hop_time(&(dpc){ .nd = nd, .pr = pr }, blks[s - 1].dev, blks[s].dev, c.cross_typ[first]);
			total += st[s].time;
			if (!host && st[s].dev->kind == PL_CPU) {
				out->cpu_weights += a.weights;
				for (uint32_t k = first; k < last; k++) if (p->steps[c.op_step[k]].op == SKOP_MATMUL) out->cpu_ops++;
			}
		}
		sacc_free(&a);
		out->time_s = total;
		out->measured = profdoc != NULL;
	}
	/* the program step of every op to its stage; results of external nodes with their node */
	out->step_stage = emalloc((p->nsteps + 1) * sizeof(int32_t));
	for (uint32_t i = 0; i < p->nsteps; i++) out->step_stage[i] = -1;
	for (uint32_t q = 0; q < c.n; q++) out->step_stage[c.op_step[q]] = stage_of_pos[q];
	for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_RESULT) out->step_stage[i] = out->step_stage[p->steps[i].operands[0]];
	for (uint32_t s = 0; s < nb; s++) {   /* the stage list refers to program steps now */
		st[s].nsteps = st[s].last - st[s].first;
		st[s].first = (uint32_t)c.op_step[st[s].first];
	}
	out->st = st; out->n = nb; st = NULL;
	out->host_take = host_take; host_take = NULL;
	out->E_typ = c.E_typ; out->E_max = c.E_max;
	ok = true;
done:
	if (st) efree(st);
	if (stage_of_pos) efree(stage_of_pos);
	if (allow) efree(allow);
	if (cand) efree(cand);
	if (mem) efree(mem);
	if (bad) efree(bad);
	if (tp) efree(tp);
	if (host_take) efree(host_take);
	efree(is_output);
	pctx_free(&c);
	return ok;
}

void smart_str_append_printf(smart_str *s, const char *fmt, ...)
{
	char buf[1024];
	va_list ap;
	int n;

	va_start(ap, fmt);
	n = vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (n < (int)sizeof buf) { smart_str_appendl(s, buf, (size_t)n); return; }
	{
		char *big = malloc((size_t)n + 1);
		va_start(ap, fmt);
		vsnprintf(big, (size_t)n + 1, fmt, ap);
		va_end(ap);
		smart_str_appendl(s, big, (size_t)n);
		free(big);
	}
}

uint64_t pl_parse_cap(const skj *z)
{
	if (z && z->kind == SKJ_NUM && z->num > 0) return (uint64_t)z->num;
	if (z && z->kind == SKJ_STR) {
		char *end;
		double v = strtod(z->str, &end);

		if (end != z->str && v > 0) {
			while (*end == ' ') end++;
			switch (*end) {
			case 0: case 'b': case 'B': return (uint64_t)v;
			case 'k': case 'K': return (uint64_t)(v * 1024);
			case 'm': case 'M': return (uint64_t)(v * 1048576.0);
			case 'g': case 'G': return (uint64_t)(v * 1073741824.0);
			case 't': case 'T': return (uint64_t)(v * 1099511627776.0);
			}
		}
	}
	return 0;
}

/* ---- the report ---- */

static void fmt_time(char *o, size_t n, double s)
{
	if (s >= 1) snprintf(o, n, "%.2f s", s);
	else if (s >= 1e-3) snprintf(o, n, "%.2f ms", s * 1e3);
	else snprintf(o, n, "%.0f us", s * 1e6);
}

void pl_place_report(const pl_place_in *in, const pl_plan_out *o, smart_str *s)
{
	const sk_program *p = in->p;
	char b1[32], b2[32], b3[32], b4[32], tt[32];
	uint64_t used[32] = {0};
	pl_target *dv[32];
	uint32_t nd = 0;

	smart_str_appends(s, "placement: ");
	{
		char t[240];

		fmt_time(tt, sizeof tt, o->time_s);
		snprintf(t, sizeof t, "%u stage%s, estimated %s per run at the typical sizes (%s); unknown dimensions assumed %" PRIu64 " (typical) and %" PRIu64 " (for memory)\n", o->n, o->n == 1 ? "" : "s", tt, o->measured ? "from the device profile" : "from default speeds: run bin/skein-profile", o->E_typ, o->E_max);
		smart_str_appends(s, t);
	}
	for (uint32_t i = 0; i < o->n; i++) {
		const pl_stage *st = &o->st[i];
		char line[700], ops[260] = "";
		uint32_t k, cnt[SKOP_COUNT] = {0}, total = 0;
		size_t op = 0;

		for (uint32_t q = 0; q < p->nsteps; q++) if (o->step_stage[q] == (int32_t)i && p->steps[q].kind == SK_STEP_OP && p->steps[q].op != SKOP_RESULT) { cnt[p->steps[q].op]++; total++; }
		for (int rounds = 0; rounds < 4; rounds++) {   /* the most frequent operations */
			int bo = -1;

			for (int k2 = 0; k2 < SKOP_COUNT; k2++) if (cnt[k2] && (bo < 0 || cnt[k2] > cnt[bo])) bo = k2;
			if (bo < 0) break;
			op += (size_t)snprintf(ops + op, sizeof ops - op, "%s%s %u", op ? ", " : "", op_names[bo], cnt[bo]);
			cnt[bo] = 0;
		}
		fmt_bytes(b1, sizeof b1, st->weights); fmt_bytes(b2, sizeof b2, st->state); fmt_bytes(b3, sizeof b3, st->acts); fmt_bytes(b4, sizeof b4, st->cross_out);
		fmt_time(tt, sizeof tt, st->time);
		snprintf(line, sizeof line, "  stage %u: %s%s: %u operations (%s), weights %s, state %s, activations %s, about %s%s%s\n", i, st->host_take ? "host, in place (only the selected rows move)" : st->dev->name, st->host_take ? "" : "", total, ops, b1, b2, b3, tt, i + 1 < o->n ? ", passes on " : "", i + 1 < o->n ? b4 : "");
		smart_str_appends(s, line);
		if (st->host_take) continue;
		for (k = 0; k < nd; k++) if (dv[k] == st->dev) break;
		if (k == nd) { dv[nd] = st->dev; nd++; }
		used[k] += st->weights + st->state + st->acts;
	}
	for (uint32_t k = 0; k < nd; k++) {
		char line[200];
		uint64_t cap = 0, usable_k = 0;

		for (uint32_t i = 0; i < in->ndev; i++) if (in->devs[i] == dv[k]) cap = in->caps ? in->caps[i] : 0;
		(void)cap;
		for (uint32_t i2 = 0; i2 < o->n; i2++) if (o->st[i2].dev == dv[k] && !o->st[i2].host_take) usable_k = o->st[i2].usable;
		fmt_bytes(b1, sizeof b1, used[k]); fmt_bytes(b2, sizeof b2, usable_k);
		snprintf(line, sizeof line, "  %s: %s of %s\n", dv[k]->name, b1, b2);
		smart_str_appends(s, line);
	}
}
