// SPDX-License-Identifier: MIT OR Apache-2.0
/* Placement: which device runs which part of a program. A program that does not fit one device is cut along the program order into stages, each on a device, activations move between
 * devices through host memory. The plan is a pure function of the program, the candidate devices with their memory (or the caps the caller gave), their profile (measured, or the defaults by
 * kind), the bounds of the symbolic dimensions (or the shapes of the first inputs) and the pins: the same arguments give the same plan.
 *
 * The choice is a dynamic programme over the cut positions of the program and the devices: the cheapest sequence of blocks (a device each) by the estimated time of the blocks (a roofline per operation
 * from the profile) plus what it costs to move the activations between devices, with every block within the memory of its device. A device may appear twice (cpu -> vulkan -> cuda -> vulkan -> cuda -> cpu),
 * but only when that is at least 10% faster than the best plan that uses each device once.
 *
 * A placement target is a (backend, device) pair of any loaded plugin: cost data is kept per pair (profile keys "ggml:ggml-cuda:0",
 * "ggml:ggml-vulkan:0", ...), each stage carries its target, and what a target's backend cannot run (supports() of a program of one step,
 * the allow callback) is never placed on it. Hand-overs between targets go through host memory (hop_time()); a zero-copy hand-over between
 * targets on one physical device (equal `phys`) would make hop_time() return only the synchronisation cost for such a pair.
 *
 * Memory of a stage = the weights it reads (captured tensors, once per stage) + the activations (its largest intermediate plus the most bytes alive at once inside it or crossing out of it: a training step keeps the forward's values for the backward) + the state: the inputs it consumes (a KV cache) and the
 * program outputs it produces, all at the maximum size of the symbolic dimensions. Devices that are the same physical GPU (equal `phys`, e.g. ggml-cuda:0 and ggml-vulkan:0 on one card) share
 * one budget. Where a stage ends is chosen among the cut positions of the last fifth of what fits, by the least activation bytes that have to cross. */
#include "plc.h"
#include <stdarg.h>
#include <math.h>


uint32_t pl_lookup_only(const sk_program *p, const DLManagedTensorVersioned *const *params, bool front, bool *take);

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
	uint64_t *pel; uint32_t npel;      /* the element counts of the inputs given back (training state), sorted (a value of one of these sizes: a gradient, an optimizer's new state) */
	uint64_t *wel; uint32_t nwel;      /* the weights' count_key()s, sorted (their element count in as many dimensions other than 1) */
	uint64_t *cross_typ;               /* per cut position p (0..n): activation bytes alive across a cut before position p (typical sizes) */
	uint64_t *cross_max;
	uint64_t *out_res;                 /* per step: the bytes of its results the program returns that are steps of their own (SKOP_RESULT: an optimizer's update, a node of several results) */
	uint64_t *param_bytes;             /* per param index (rounded up to align) */
	uint64_t align;                    /* (widen round 12) the largest value_alignment of the placement's devices: every value's bytes rounded up to it */
	bool rules;                        /* (cleanup 4) a device of the placement whose backend does not say what its lowering makes beyond the program's
	                                    * values (pl_target.answers): the margins for it (sacc_acts()) and the rules for the staging of BFloat16 operations and
	                                    * an add fused with its norm (sacc_add()) are counted. A backend that says it is asked instead */
	uint64_t *param_extra;             /* scratch */
	bool *folded;                      /* per program step: a constant converted when loading (a cast, reshape or permute of weights; backends fold it) */
	int32_t *view_of;                  /* per program step: the INPUT step it is a view of (a reshape or permute of an input that no loop or callback
	                                    * reads: the backend makes a view, no memory of its own; round 58: weights passed as Parameters, inputs of the run,
	                                    * counted their transposes as activations), else -1. A loop takes its operands into buffers of its own */
	bool *to_off;                      /* per program step: read by a step of a stage apart (in->off): handed over like a result */
	bool *prod_only;                   /* per folded step: read only by products, directly or through folded permutes and reshapes (fold_param) */
	uint64_t *in_place_res;            /* per step: the part of out_res written into inputs' memory (in->in_place) */
	uint64_t *away_res;                /* per step: the part of out_res whose destinations are in a GPU's memory (in->out_away) */
	bool host_stage;                   /* (widen round 10) a stage on a host target: in->input_away and in->out_away held twice */
	bool in_place_on;                  /* (widen round 10) the results written into an input's memory (in->in_place) are not state: a stage on the device of that memory */
	const bool *res_now;               /* (archs round 9) nparams: the captured tensors held on the stage's device already (in->resident's row), or NULL */
	const bool *dq_now;                /* (archs round 10) nparams: the block-quantised ones the stage's device holds dequantised (in->dequant's row), or NULL */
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

/* (round 103) a result that is a slot pool's write: set_rows of an input pool, the pool's size. Its caller gives the pool itself as the
 * destination (a Generator's pools are updated in place), so it takes no memory beyond the input's: counted once, as the input. Counted twice,
 * the pools of Qwen3.8-27B at 8 slots planned 2.8 GB on the 3090 for 1.4 GB of pools */
static bool pool_write(const pctx *c, const sk_step *s, uint64_t bytes)
{
	const sk_program *p = c->in->p;
	return s->kind == SK_STEP_OP && s->op == SKOP_SET_ROWS && s->noperands >= 1 && p->steps[s->operands[0]].kind == SK_STEP_INPUT
		&& step_bytes(c, &p->steps[s->operands[0]], true) == bytes;
}

/* (widen round 10) a result whose destination is the memory of one of the run's inputs (computeInto() with a state as its own destination),
 * on the device of the stage: no memory of the caller's beyond the input, so not state; the graph still makes it (ggml lays out its values
 * before the run binds the destination, and its buffer does not shrink: measured, Qwen3-0.6B's step held its new weights and moments in the
 * graph's memory at the end of the step, runs/widen/r10/q-dump.out). Counted as state too, that step was estimated at 31 GB on the 3090
 * alone, 9 GB of new weights and moments twice, and was placed over the card and the CPU */
static bool in_place_write(const pctx *c, int32_t step) { return c->in_place_on && c->in->in_place && c->in->in_place[step]; }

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

static int cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }

/* whether a value has the element count of a weight or of training state passed in */
/* a value's element count, and with with_nd its number of dimensions other than 1 too (the low 3 bits; 0 when the count does not fit above them) */
static uint64_t count_key(const pctx *c, const sk_step *s, bool with_nd)
{
	uint64_t n = 1, nd = 0;
	for (int a = 0; a < s->ndim; a++) { uint64_t d = dim_size(c, s, a, true); n *= d; nd += d != 1; }
	if (!with_nd) return n;
	return n >> 60 ? 0 : (n << 3) | (nd & 7);
}

/* a value of the element count of an input given back (training state: a gradient, an optimizer's new state), or of a weight's in as many
 * dimensions other than 1. (widen round 8) A weight's count alone took a LoRA step's logits [4, 512, 128256] for the frozen embedding
 * [128256, 2048] (B T = hidden), and five times their 1.05 GB went into Llama 3.2 1B's estimate: 13.5 GB of activations, about 7 GB held */
static bool param_sized(const pctx *c, const sk_step *s)
{
	if (s->ndim < 0 || (!c->npel && !c->nwel)) return false;
	uint64_t n = count_key(c, s, false), k = count_key(c, s, true);
	return bsearch(&n, c->pel, c->npel, sizeof(uint64_t), cmp_u64) || (k && bsearch(&k, c->wel, c->nwel, sizeof(uint64_t), cmp_u64));
}


/* whether step i is a product of an activation with a constant weight (x @ W^T: W a param, maybe cast, permuted [1, 0]) */
static bool const_product(const sk_program *p, int32_t i)
{
	const sk_step *s = &p->steps[i], *w;
	if (s->kind != SK_STEP_OP || s->op != SKOP_MATMUL || s->noperands < 2) return false;
	w = &p->steps[s->operands[1]];
	if (w->kind != SK_STEP_OP || w->op != SKOP_PERMUTE_DIMS || w->noperands < 1) return false;
	w = &p->steps[w->operands[0]];
	if (w->kind == SK_STEP_OP && w->op == SKOP_CAST && w->noperands >= 1) w = &p->steps[w->operands[0]];
	return w->kind == SK_STEP_PARAM;
}

static bool rows_cast(const pctx *c, int32_t i);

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
			if (!op_in_list(&p->steps[i]) || (in->off && in->off[i]) || pulled_by[i] != readers[i] || (!readers[i] && p->steps[i].op != SKOP_SET_ROWS)) continue;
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
			/* round 67: the lookups in tables kept in host memory first (they read a captured tensor and an input, nothing computed): one host stage
			 * before the work, not a stage boundary wherever the program happens to look a table up */
			bool *lk = ecalloc(p->nsteps + 1, 1);
			if (in->params) pl_lookup_only(p, in->params, false, lk);
			for (uint32_t i = 0; i < p->nsteps; i++) { head[i] = tail[i] = next[i] = -1; c->step_pos[i] = -1; }
			for (uint32_t i = 0; i < p->nsteps; i++) if (pulled[i]) { int32_t a = anchor[i]; if (tail[a] < 0) head[a] = (int32_t)i; else next[tail[a]] = (int32_t)i; tail[a] = (int32_t)i; }
			for (uint32_t i = 0; i < p->nsteps; i++) if (lk[i] && !pulled[i] && op_in_list(&p->steps[i]) && !(in->off && in->off[i])) { c->step_pos[i] = (int32_t)c->n; c->op_step[c->n++] = (int32_t)i; }
			for (uint32_t i = 0; i < p->nsteps; i++) {
				if (pulled[i] || c->step_pos[i] >= 0) continue;
				if (op_in_list(&p->steps[i]) && !(in->off && in->off[i])) { c->step_pos[i] = (int32_t)c->n; c->op_step[c->n++] = (int32_t)i; }
				for (int32_t x = head[i]; x >= 0; x = next[x]) { c->step_pos[x] = (int32_t)c->n; c->op_step[c->n++] = x; }
			}
			efree(head); efree(tail); efree(next); efree(lk);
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
	c->to_off = ecalloc(p->nsteps + 1, 1);
	for (uint32_t i = 0; in->off && i < p->nsteps; i++) {
		if (!in->off[i]) continue;
		for (uint32_t j = 0; j < p->steps[i].noperands; j++) {
			int32_t o = p->steps[i].operands[j];
			c->to_off[o] = true;
			if (p->steps[o].kind == SK_STEP_OP && p->steps[o].op == SKOP_RESULT) c->to_off[p->steps[o].operands[0]] = true;
		}
	}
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
	c->prod_only = emalloc(p->nsteps + 1);
	for (uint32_t i = 0; i < p->nsteps; i++) c->prod_only[i] = c->folded[i];
	for (uint32_t i = p->nsteps; i-- > 0;) {   /* (readers come after what they read) */
		const sk_step *s = &p->steps[i];
		for (uint32_t j = 0; j < s->noperands; j++) {
			int32_t o = s->operands[j];
			if (o < 0 || !c->folded[o]) continue;
			bool ok = s->kind == SK_STEP_OP && (s->op == SKOP_MATMUL || (c->folded[i] && c->prod_only[i] && (s->op == SKOP_PERMUTE_DIMS || s->op == SKOP_RESHAPE)));
			if (!ok) c->prod_only[o] = false;
		}
	}
	c->view_of = emalloc((p->nsteps + 1) * sizeof(int32_t));
	bool *to_loop = ecalloc(p->nsteps + 1, sizeof(bool));   /* read by a loop or a callback: it takes its operands into buffers of its own (no view) */
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		if (s->kind == SK_STEP_OP && (s->op == SKOP_SCAN || s->op == SKOP_WHILE_LOOP || s->op == SKOP_COND || s->op == SKOP_CALLBACK))
			for (uint32_t j = 0; j < s->noperands; j++) to_loop[s->operands[j]] = true;
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		int32_t v = -1;

		if (s->kind == SK_STEP_OP && (s->op == SKOP_RESHAPE || s->op == SKOP_PERMUTE_DIMS) && s->noperands >= 1 && !c->folded[i] && !to_loop[i]) {
			int32_t o = s->operands[0];
			v = p->steps[o].kind == SK_STEP_INPUT ? o : c->view_of[o];
		}
		c->view_of[i] = v;
	}
	efree(to_loop);
	c->pel = ecalloc(p->nsteps + 1, sizeof(uint64_t)); c->npel = 0;
	c->wel = ecalloc(p->nsteps + 1, sizeof(uint64_t)); c->nwel = 0;
	{   /* the weights, and the inputs given back as an output of their size (training state: a weight passed in, an optimizer's moments; not
		 * a batch, whose activations are of its size) */
		uint64_t *oel = ecalloc(p->noutputs + 1, sizeof(uint64_t));
		uint32_t no = 0;
		for (uint32_t k = 0; k < p->noutputs; k++) {
			const sk_step *s = &p->steps[p->outputs[k]];
			uint64_t n = 1;
			if (s->ndim < 0) continue;
			for (int a = 0; a < s->ndim; a++) n *= dim_size(c, s, a, true);
			oel[no++] = n;
		}
		qsort(oel, no, sizeof(uint64_t), cmp_u64);
		for (uint32_t i = 0; i < p->nsteps; i++) {
			const sk_step *s = &p->steps[i];
			uint64_t n = 1;
			if ((s->kind != SK_STEP_PARAM && s->kind != SK_STEP_INPUT) || s->ndim < 0) continue;
			for (int a = 0; a < s->ndim; a++) n *= dim_size(c, s, a, true);
			if (s->kind == SK_STEP_INPUT && !bsearch(&n, oel, no, sizeof(uint64_t), cmp_u64)) continue;
			if (s->kind == SK_STEP_PARAM) c->wel[c->nwel++] = count_key(c, s, true);
			else c->pel[c->npel++] = n;
		}
		efree(oel);
	}
	qsort(c->pel, c->npel, sizeof(uint64_t), cmp_u64);
	qsort(c->wel, c->nwel, sizeof(uint64_t), cmp_u64);
	{   /* (widen round 12) each value a backend makes takes its bytes rounded up to the device's alignment (sk_backend_device.value_alignment: ggml's
		 * allocator pads every tensor to its buffer type's, 128 bytes on ggml-cuda): the largest of the placement's devices. A small graph's values
		 * are mostly a few bytes each (the memory gate's CNN: 51 values of 4 bytes, 80 of 128, on the card), where the padding is most of them */
		uint64_t al = 1;
		for (uint32_t d = 0; d < in->ndev; d++) if (in->devs[d] && in->devs[d]->value_alignment > al) al = in->devs[d]->value_alignment;
		c->align = al;
		c->rules = false;
		for (uint32_t d = 0; d < in->ndev; d++) if (in->devs[d] && !in->devs[d]->answers) c->rules = true;
		if (in->step_unknown) c->rules = true;   /* (cleanup 4 fix: an answer that is "not known" is no answer) */
		for (uint32_t k = 0; k < p->nparams; k++) c->param_bytes[k] = (c->param_bytes[k] + al - 1) / al * al;   /* (a weight's tensor too: a 4-byte constant takes 32 on ggml-cpu) */
		for (uint32_t q = 0; q < c->n; q++) {
			const sk_step *s = &p->steps[c->op_step[q]];

			c->bytes_max[q] = (step_bytes(c, s, true) + al - 1) / al * al;
			c->bytes_typ[q] = (step_bytes(c, s, false) + al - 1) / al * al;
			if (c->folded[c->op_step[q]] && rows_cast(c, c->op_step[q])) c->bytes_max[q] = c->bytes_typ[q] = 0;   /* (archs round 10) never made */
		}
	}
	{   /* (round 103) a gather of weights (a take from a weight, or its converted copy) read only through casts, reshapes and permutes by products:
		 * an indexed product (ggml's mul_mat_id) reads the selected weights where they are, and the gathered copy is never made. Counted, it
		 * came to 16 GB for one MoE layer of Qwen3.8-35B-A3B on a 512-token prompt (8 experts a token, cast to Float32): 48 GB of activations,
		 * 385 GB with 8 slots, and the model "did not fit" a 3090 and a 46 GB remote device that runs it alone */
		int32_t *chain = emalloc((p->nsteps + 1) * sizeof(int32_t));
		bool *lk = ecalloc(p->nsteps + 1, 1);   /* (a lookup in a table kept in host memory: its rows are copied and sent) */
		if (in->params) pl_lookup_only(p, in->params, false, lk);
		for (uint32_t q = 0; q < c->n; q++) {
			int32_t t = c->op_step[q];
			const sk_step *s = &p->steps[t];
			if (s->kind != SK_STEP_OP || s->op != SKOP_TAKE || s->noperands < 2 || lk[t] || (in->units_asked && (!in->unit || in->unit[t] < 0))) continue;   /* (with a backend's units(): only a gather it runs as an indexed product) */
			int32_t w = s->operands[0];
			if (!(p->steps[w].kind == SK_STEP_PARAM || c->folded[w])) continue;
			uint32_t n = 0, done = 0;
			bool ok = true;
			chain[n++] = t;
			while (ok && done < n) {   /* every reader of the chain: a cast, reshape or permute (the chain goes on), or a product */
				int32_t x = chain[done++];
				bool read = false;
				for (int32_t r = x + 1; ok && r < (int32_t)p->nsteps; r++) {
					const sk_step *rs = &p->steps[r];
					for (uint32_t j = 0; ok && j < rs->noperands; j++) {
						if (rs->operands[j] != x) continue;
						read = true;
						if (rs->kind == SK_STEP_OP && rs->op == SKOP_MATMUL) continue;
						if (rs->kind == SK_STEP_OP && (rs->op == SKOP_CAST || rs->op == SKOP_RESHAPE || rs->op == SKOP_PERMUTE_DIMS) && c->step_pos[r] >= 0 && n < p->nsteps) { chain[n++] = r; break; }
						ok = false;
					}
				}
				for (uint32_t k = 0; ok && k < p->noutputs; k++) if (p->outputs[k] == x) ok = false;
				if (!read) ok = false;
			}
			if (!ok) continue;
			for (uint32_t k = 0; k < n; k++) { int32_t pq = c->step_pos[chain[k]]; if (pq >= 0) c->bytes_max[pq] = c->bytes_typ[pq] = 0; }
		}
		efree(chain); efree(lk);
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
				if (po >= 0 && !c->folded[o] && c->view_of[o] < 0 && last[o] < (int32_t)q) last[o] = (int32_t)q;   /* a folded constant is a weight of the stage that uses it, not an activation */
			}
		}
		/* (round 83) products of one activation with constant weights (x @ W1^T, x @ W2^T: a weight a param, maybe cast, permuted): a backend may
		 * compute them as one product (the ggml plugin joins them), whose result is there from the first of them until the last of them is read.
		 * Each counted so */
		int32_t *born = emalloc((p->nsteps + 1) * sizeof(int32_t));
		for (uint32_t q = 0; q < c->n; q++) born[c->op_step[q]] = (int32_t)q;
		for (uint32_t q = 0; q < c->n; q++) {
			int32_t a = c->op_step[q], g0 = -1, gl = -1;
			if (!const_product(p, a)) continue;
			for (uint32_t r = 0; r < c->n; r++) {   /* (the products of its activation: few per activation) */
				int32_t b = c->op_step[r];
				if (b == a || !const_product(p, b) || p->steps[b].operands[0] != p->steps[a].operands[0]) continue;
				if (g0 < 0 || (int32_t)r < g0) g0 = (int32_t)r;
				if (last[b] > gl) gl = last[b];
			}
			if (g0 < 0) continue;
			if (g0 < born[a]) born[a] = g0;
			if (gl > last[a]) last[a] = gl;
		}
		for (uint32_t q = 0; q < c->n; q++) {
			int32_t slot = c->op_step[q], b0 = born[slot];

			if (last[slot] > b0) {   /* alive across the cuts born+1 .. last */
				dt[b0 + 1] += (int64_t)c->bytes_typ[q]; dt[last[slot] + 1] -= (int64_t)c->bytes_typ[q];
				dm[b0 + 1] += (int64_t)c->bytes_max[q]; dm[last[slot] + 1] -= (int64_t)c->bytes_max[q];
			}
		}
		efree(born);
		{
			int64_t at = 0, am = 0;

			for (uint32_t q = 0; q <= c->n; q++) { at += dt[q]; am += dm[q]; c->cross_typ[q] = (uint64_t)at; c->cross_max[q] = (uint64_t)am; }
		}
		efree(dt); efree(dm); efree(last);
	}
}

static void pctx_free(pctx *c)
{
	efree(c->step_pos); efree(c->op_step); efree(c->bytes_max); efree(c->bytes_typ); efree(c->cross_typ); efree(c->cross_max); if (c->out_res) efree(c->out_res); if (c->in_place_res) efree(c->in_place_res); if (c->away_res) efree(c->away_res); efree(c->param_bytes); efree(c->param_extra); efree(c->folded); efree(c->prod_only); efree(c->view_of); efree(c->to_off); efree(c->pel); efree(c->wel);
}

/* ---- the memory of a stage ---- */

typedef struct {
	uint64_t weights, state, maxstep;
	uint64_t pool;                     /* (memory round) of pstate: the slot pools only (a decode step writes a token into one) */
	uint64_t pstate;                   /* (memory round) of state: what stays between runs, from the program's shapes and dtypes: slot pools (set_rows into an input) and the inputs
	                                    * the run writes new values into (computeInto(): a training step's weights and moments). The rest of state (a batch, the results returned) is temporary */
	uint64_t reused;                   /* (archs round 9) weights held on the device already (pctx.res_now): no new memory, not in weights */
	uint64_t peak;                     /* the most activation bytes alive at once inside the stage (a training step keeps the forward's values for the backward),
	                                    * the results it has made so far included */
	uint64_t outs;                     /* the results it makes (returned, or handed to a stage apart): a backend computes them in its own memory
	                                    * before it hands them over, so they count twice, as state and as values alive until the stage ends */
	uint32_t nops;                     /* its operations */
	uint64_t named;                    /* the largest value of a weight's or a training state's size (a training step's gradients and an optimizer's new state; training state: an input given back as an output of its size) */
	uint64_t fused;                    /* (round 96) four times the largest add whose rms_norm a backend may fuse with it (a margin: sacc_add()) */
	uint64_t exec;                     /* the most bytes alive while one of its operations runs: what goes into it and is still needed, the result it
	                                    * makes, and the results made so far */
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
	a->weights = a->reused = a->state = a->pstate = a->maxstep = a->acts = a->peak = a->outs = a->exec = a->named = a->fused = 0;
	a->nops = 0;
}

/* (archs round 10) whether folded step i is a cast of a block-quantised param that only takes along its first axis read (a GGUF file's token
 * embeddings): a backend gathers the rows from the table as it is and converts those (ggml's get_rows), the converted table is never made. Counted
 * as made, gpt-oss-20b's embedding stage on ggml-cpu:0 had 16.22 GB of activations (7 x its 201088 x 2880 Float32 table: the value, the largest
 * one and the margin of a param-sized value five times) where the backend needed 0.62 GB */
static bool rows_cast(const pctx *c, int32_t i)
{
	const sk_program *p = c->in->p;
	const sk_step *s = &p->steps[i];
	bool any = false;
	if (s->kind != SK_STEP_OP || s->op != SKOP_CAST || s->noperands != 1 || p->steps[s->operands[0]].kind != SK_STEP_PARAM || !SK_DTYPE_IS_QUANT(p->steps[s->operands[0]].dtype)) return false;
	for (uint32_t k = 0; k < p->noutputs; k++) if (p->outputs[k] == i) return false;
	for (uint32_t r = (uint32_t)i + 1; r < p->nsteps; r++) {
		const sk_step *x = &p->steps[r];
		for (uint32_t j = 0; j < x->noperands; j++) {
			if (x->operands[j] != i) continue;
			if (x->kind != SK_STEP_OP || x->op != SKOP_TAKE || j != 0 || x->niv < 1 || x->iv[0] != 0) return false;
			any = true;
		}
	}
	return any;
}

/* the bytes of a converted constant (folded) on the device: a block-quantised weight's dequantisation (a cast to a float type, reshaped or
 * permuted) stays in its blocks where the products read it so: under the numerics llama.cpp, and auto with the prefer 'speed' (each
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
	if (dq && k >= 0 && p->steps[k].kind == SK_STEP_PARAM && (p->numerics == SK_NUMERICS_LLAMACPP || p->numerics == SK_NUMERICS_MIXED || (p->numerics == SK_NUMERICS_AUTO && p->prefer == 1))
		&& !(c->dq_now && c->dq_now[p->steps[k].index]))   /* (archs round 10: not where the device holds it dequantised, in->dequant) */
		return c->param_bytes[p->steps[k].index];
	if (rows_cast(c, i)) return c->param_bytes[p->steps[p->steps[i].operands[0]].index];   /* (archs round 10) only its rows are converted */
	return step_bytes(c, &p->steps[i], true);
}

/* (archs round 12) the share of a step's bytes that a backend really reads when the step is part of a quantised weight's chain (take of rows, cast to a
 * float type, reshape, permute) that its products read as the blocks (the numerics where folded_bytes() keeps them so): the quantised bits over the
 * float type's, else 1. A Float32 result of the cast is never made there, so counting it at its Float32 size made the experts of a mixture on a CPU
 * seven times too costly for the cost model (gpt-oss-20b: 4.25 bits against 32), and the placement that keeps them on the CPU look slower than it is */
static double quant_read_share(const pctx *c, int32_t i)
{
	const sk_program *p = c->in->p;
	int32_t k = i;
	int qdt = -1;
	if (!(p->numerics == SK_NUMERICS_LLAMACPP || p->numerics == SK_NUMERICS_MIXED || (p->numerics == SK_NUMERICS_AUTO && p->prefer == 1))) return 1.0;
	for (int depth = 0; depth < 16 && k >= 0 && p->steps[k].kind == SK_STEP_OP && p->steps[k].noperands >= 1; depth++) {
		const sk_step *s = &p->steps[k];
		const sk_step *o = &p->steps[s->operands[0]];
		if (s->op == SKOP_CAST && SK_DTYPE_IS_QUANT(o->dtype)) qdt = o->dtype;
		else if (s->op != SKOP_CAST && s->op != SKOP_RESHAPE && s->op != SKOP_PERMUTE_DIMS && s->op != SKOP_TAKE) return 1.0;
		k = s->operands[0];
	}
	if (qdt < 0 || k < 0 || p->steps[k].kind != SK_STEP_PARAM) return 1.0;
	{
		uint32_t qb = pl_dt_bits(qdt), fb = pl_dt_bits(p->steps[i].dtype);
		return qb && fb && qb < fb ? (double)qb / (double)fb : 1.0;
	}
}

/* (widen round 6) the param a folded step i is, as the products that read it hold it: permutes and reshapes of a param, with at most one widening of
 * a Float16 or BFloat16 param to Float32, read only by products (directly or through such steps). A backend's products read the weight as it is
 * held (ggml: the narrow weight, or a transposed copy for the run); counted as the param, once. -1: another constant. Counted at the size of
 * each folded step, LoRA's frozen BFloat16 base of Llama 3.2 1B in a Float32 training step (its forward's widened weights, its backward's, their
 * permutes) was 9.67 GB of weights for a model of 2.47 GB, and the step did not fit a 24 GB card */
static int32_t fold_param(const pctx *c, int32_t i)
{
	const sk_program *p = c->in->p;
	int32_t k = i;
	bool widened = false;
	if (!c->prod_only[i]) return -1;
	while (k >= 0 && p->steps[k].kind == SK_STEP_OP) {
		const sk_step *s = &p->steps[k];
		if (s->noperands != 1) return -1;
		const sk_step *o = &p->steps[s->operands[0]];
		if (s->op == SKOP_CAST && s->dtype != o->dtype) {
			if (widened || s->dtype != SK_FLOAT32 || (o->dtype != SK_FLOAT16 && o->dtype != SK_BFLOAT16)) return -1;
			widened = true;
		} else if (s->op != SKOP_CAST && s->op != SKOP_PERMUTE_DIMS && s->op != SKOP_RESHAPE) return -1;
		k = s->operands[0];
	}
	return k >= 0 && p->steps[k].kind == SK_STEP_PARAM ? (int32_t)p->steps[k].index : -1;
}

/* (archs round 10) the param a folded constant is made of (casts, reshapes and permutes of it), or -1 */
static int32_t fold_src(const pctx *c, int32_t i)
{
	const sk_program *p = c->in->p;
	int32_t k = i;
	for (int depth = 0; depth < 16 && k >= 0 && p->steps[k].kind == SK_STEP_OP; depth++) {
		if (p->steps[k].noperands != 1) return -1;
		k = p->steps[k].operands[0];
	}
	return k >= 0 && p->steps[k].kind == SK_STEP_PARAM ? (int32_t)p->steps[k].index : -1;
}

/* (archs round 10) per param: the bytes it takes on a device as this program reads it there, its largest folded conversion (a Q8_0 weight
 * dequantised to Float32) or itself. Held on a device for another graph of the project (in->resident), it is held so: the plugin's weight cache
 * gives every plan the same conversion of a captured tensor (one copy), so it costs this plan nothing there and takes that much of the device.
 * Counted as the param's own bytes, a graph that reads gpt-oss's dequantised weights another graph made took them as new weights (charged again)
 * and the device's usable memory as larger by the difference */
static void held_forms(const pctx *c, uint64_t *out)
{
	const sk_program *p = c->in->p;
	for (uint32_t k = 0; k < p->nparams; k++) out[k] = c->param_bytes[k];
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (!c->folded[i] || fold_param(c, (int32_t)i) >= 0) continue;
		int32_t k = fold_src(c, (int32_t)i);
		if (k < 0) continue;
		uint64_t b = folded_bytes(c, (int32_t)i);
		if (b > out[k]) out[k] = b;
	}
}

/* what a BFloat16 elementwise operation needs while it runs beyond its values: a backend without BFloat16 kernels for it (ggml-cuda's
 * binary, unary and activation kernels take Float32 and Float16) computes it in Float32, its operands and result copied to Float32 first and
 * the result rounded back, so twice their bytes. Round 63: a BFloat16 training step of SmolLM2-135M held 906 MB more on ggml-cuda than the
 * Float16 one (5835 MB where 5740 MB were estimated: these copies, and the allocator's arrangement of them) */
static uint64_t bf16_staging(const pctx *c, const sk_step *s, uint32_t q)
{
	const sk_program *p = c->in->p;
	uint64_t b;

	if (s->kind != SK_STEP_OP || s->dtype != SK_BFLOAT16) return 0;
	switch (s->op) {
	case SKOP_NEG: case SKOP_EXP: case SKOP_LOG: case SKOP_SQRT: case SKOP_SIN: case SKOP_COS: case SKOP_RECIPROCAL: case SKOP_TANH: case SKOP_ERF: case SKOP_SIGMOID:
	case SKOP_ADD: case SKOP_SUB: case SKOP_MUL: case SKOP_DIV: case SKOP_POW: case SKOP_MAXIMUM: case SKOP_WHERE: break;
	default: if (!SKOP_IS_NAMED(s->op)) return 0;   /* (a named operation's kernel: silu, rms_norm ... the same) */
	}
	b = c->bytes_max[q];
	for (uint32_t j = 0; j < s->noperands; j++) if (p->steps[s->operands[j]].dtype == SK_BFLOAT16) b += step_bytes(c, &p->steps[s->operands[j]], true);
	return 2 * b;
}

/* adds the op at position q to the stage: its weights, inputs and (if the program returns it) its result */
static void sacc_add(sacc *a, const pctx *c, uint32_t q, const bool *is_output, const bool *host_take)
{
	const sk_program *p = c->in->p;
	int32_t slot = c->op_step[q];
	const sk_step *s = &p->steps[slot];

	if ((c->folded[slot] || c->view_of[slot] >= 0) && !is_output[slot]) return;   /* converted when loading, or a view of an input: counted where it is used */
	a->nops++;
	for (uint32_t j = 0; j < s->noperands; j++) {
		const sk_step *o = &p->steps[c->view_of[s->operands[j]] >= 0 ? c->view_of[s->operands[j]] : s->operands[j]];   /* (a view: the input it shows) */

		if (c->folded[s->operands[j]]) {   /* a converted constant: its converted size, once per stage (the original counts only where it is used as it is) */
			int32_t fp = fold_param(c, s->operands[j]);
			if (fp >= 0) { if (!a->param_in[fp]) { a->param_in[fp] = true; if (c->res_now && c->res_now[fp]) a->reused += c->param_bytes[fp]; else a->weights += c->param_bytes[fp]; } continue; }
			if (!a->param_in[p->nparams + s->operands[j]]) {
				a->param_in[p->nparams + s->operands[j]] = true;
				int32_t src = fold_src(c, s->operands[j]);   /* (archs round 10) held so for another graph: held_forms() */
				if (src >= 0 && c->res_now && c->res_now[src]) a->reused += folded_bytes(c, s->operands[j]);
				else a->weights += (folded_bytes(c, s->operands[j]) + c->align - 1) / c->align * c->align;
			}
			continue;
		}
		if (host_take && host_take[slot] && o->kind == SK_STEP_PARAM) continue;   /* mapped, used in place */
		if (o->kind == SK_STEP_PARAM && !a->param_in[o->index]) { a->param_in[o->index] = true; if (c->res_now && c->res_now[o->index]) a->reused += c->param_bytes[o->index]; else a->weights += c->param_bytes[o->index]; }
		else if (o->kind == SK_STEP_INPUT && !a->input_in[o->index]) {
			a->input_in[o->index] = true;
			a->state += step_bytes(c, o, true) * (c->host_stage && c->in->input_away && c->in->input_away[o->index] ? 2 : 1);
		}
		else if (c->in->off && c->in->off[s->operands[j]] && !a->param_in[p->nparams + s->operands[j]]) {   /* computed by a stage apart: it comes in as an input */
			a->param_in[p->nparams + s->operands[j]] = true;
			a->state += step_bytes(c, o, true);
		}
	}
	{
		uint64_t e = c->cross_max[q] + c->bytes_max[q] + a->outs + (c->rules ? bf16_staging(c, s, q) : 0);
		/* (round 96) an rms_norm of a Float32 add, computed with it in one operation (the ggml plugin's add_norm, not in place: ggml computes an add
		 * or a norm in its operand's memory, not an own operation): the add's two operands are read then too, besides the sum and the norm */
		/* (round 96) an rms_norm of a Float32 add, which a backend may compute with it in one operation (the ggml plugin's add_norm): its result
		 * holds the sum and the norm, twice the add, and is not made in an operand's memory as ggml makes an add or a norm: while it runs, the
		 * add's two operands, the sum and the norm are held at once (four times the add). The largest such counted as a margin of the stage */
		if (c->rules && s->kind == SK_STEP_OP && s->op == SKOP_RMS_NORM && s->noperands >= 1 && s->dtype == SK_FLOAT32) {
			const sk_step *xs = &p->steps[s->operands[0]];
			int32_t px = c->step_pos[s->operands[0]];
			if (xs->kind == SK_STEP_OP && xs->op == SKOP_ADD && xs->dtype == SK_FLOAT32 && px >= 0 && 4 * c->bytes_max[px] > a->fused) a->fused = 4 * c->bytes_max[px];
		}
		if (e > a->exec) a->exec = e;
	}
	if (c->bytes_max[q] > a->named && param_sized(c, s)) a->named = c->bytes_max[q];
	/* (widen round 11) a result written into an input's memory on its device is computed there: the ggml plugin binds it before it lays out the
	 * graph (an optimizer's copies of the weights and moments made nothing), so it is no value of the graph's either */
	if (is_output[slot] && pool_write(c, s, c->bytes_max[q])) { a->pstate += c->bytes_max[q]; a->pool += c->bytes_max[q]; }   /* (the pool, counted once as the input: it stays) */
	if ((is_output[slot] && !pool_write(c, s, c->bytes_max[q])) || c->to_off[slot]) { a->state += in_place_write(c, slot) ? 0 : c->bytes_max[q]; a->outs += c->bytes_max[q]; }   /* (widen round 11: a result written into an input's memory counted among the activations too: the plugin remakes its graph memory without them when it can, not always: llama-tiny held 75 KB over its estimate without) */
	if (is_output[slot] && c->in->in_place && c->in->in_place[slot]) a->pstate += c->bytes_max[q];   /* (written into an input's memory, on this device or in a GPU's memory a host stage reads: stays) */
	if (c->host_stage && c->in->out_away && is_output[slot] && c->in->out_away[slot]) a->state += c->bytes_max[q];
	if (c->out_res) {
		uint64_t ip = c->in_place_on && c->in_place_res ? c->in_place_res[slot] : 0;
		a->state += c->out_res[slot] - ip;
		if (c->in_place_res) a->pstate += c->in_place_res[slot];   /* (written into an input's memory: that input stays) */
		if (c->host_stage && c->away_res) a->state += c->away_res[slot];
		a->outs += c->out_res[slot];
	}
	if (c->bytes_max[q] > a->maxstep) a->maxstep = c->bytes_max[q];
	if (c->cross_max[q] + a->outs > a->peak) a->peak = c->cross_max[q] + a->outs;
}

/* the stage's activations: the most memory alive while one operation runs (the values alive across it, its result and the stage's outputs),
 * or the most alive at the stage's end if more, and a margin for what a backend makes beyond the program's values: the stage's largest value
 * once more (a backend lowers an operation to kernels of its own, a one-hot as a concatenation, a convolution through an im2col buffer, with
 * intermediates of about that size), five times its largest value of a weight's or a training state's size (an optimizer update or a gather's gradient
 * runs as several kernels, each with a result of that size). Fitted in round 53 against what ggml holds (runs/r53/memory.sh: the seven model
 * families, the UNet pipeline and the language models, on the card and the CPU): the estimate stays above it and within twice it (held / estimate
 * 0.52 .. 0.99). Before, the margin was the largest value three times more and 256 bytes per operation, and the estimate came to up to six
 * times what was held on small graphs, 2.5 times on convolutions. (widen round 12) Round 53's 24 bytes per operation for the alignment of each
 * value's address is now each value's bytes rounded up to the device's alignment (pctx_init), and what a backend's lowering makes beyond the
 * program's values its step_workspace(). (cleanup 4) The margins only where a device's backend says neither (pctx.rules) */
#define SK_PLACE_MARGIN_LARGEST 1
#define SK_PLACE_MARGIN_PARAM_SIZED 5
static uint64_t sacc_acts(const sacc *a, const pctx *c, uint32_t end_cut)
{
	uint64_t live = a->peak > c->cross_max[end_cut] + a->outs ? a->peak : c->cross_max[end_cut] + a->outs;
	return (a->exec > live ? a->exec : live) + (c->rules ? a->fused + SK_PLACE_MARGIN_LARGEST * a->maxstep + SK_PLACE_MARGIN_PARAM_SIZED * a->named : 0);
}
/* (memory round) the temporary memory of a block before any run of it has been measured: the rules' activations (the values alive across the
 * layers and the largest operation's working memory), but at least a fifth of what the block holds between runs when its per-step work is small and it
 * writes into a slot pool (a decode step: one token; the rules only see its few small values, and the kernels' own scratch
 * and the allocator's slack are not small) */
#define SK_PLACE_GUESS_SMALL_STEP 0.2
static uint64_t sacc_guess(const sacc *a, const pctx *c, uint32_t end_cut)
{
	const uint64_t rules = sacc_acts(a, c, end_cut), floor_ = a->pool ? (uint64_t)(SK_PLACE_GUESS_SMALL_STEP * (double)(a->weights + a->pstate)) : 0;
	return rules > floor_ ? rules : floor_;
}
static uint64_t sacc_total(const sacc *a, const pctx *c, uint32_t end_cut) { return a->weights + a->state + sacc_guess(a, c, end_cut); }

/* ---- devices ---- */

typedef struct {
	pl_target *dev;
	uint64_t usable;                   /* bytes this plan may use (the cap, or what the device has) */
	int group;                         /* physical device: devices with the same group share one budget */
	uint64_t workspace;                /* what the backend keeps on the device for itself (not usable by the plan) */
} pdev;


/* (cleanup 4) what the plan's tensors may use on a device: its room (pl_target.room: what is free there now and what this plan's stages give back,
 * with what the device holds for its backend; else its memory, less held: what the project's other graphs hold there), at most a cap (the device
 * memory the project's graphs may take there in total: a user's, the project's budget; what the other graphs hold comes out of it), less what the
 * device holds for its backend and the corrections of the estimate (reserve: the device's fixed part and temporaries, and plan_extra) */
static uint64_t device_usable_ws(const pl_target *d, uint64_t cap, uint64_t held, uint64_t reserve)
{
	uint64_t have = d->room ? d->room : d->mem_total ? (d->mem_total > held ? d->mem_total - held : 0) : UINT64_MAX;

	if (cap) { uint64_t c = cap > held ? cap - held : 0; if (c < have) have = c; }
	if (have == UINT64_MAX) return have;
	return have > reserve ? have - reserve : 0;
}

/* (cleanup 4) what a device holds for its backend besides the plan (its fixed part and temporaries: the backend's figures) and what the compiled
 * stages needed beyond the estimate: counted in the plan's sum there */
static uint64_t device_reserve(const pl_target *d) { return d->fixed + d->temps + d->plan_extra; }


static void fmt_bytes(char *o, size_t n, uint64_t b)
{
	if (b == UINT64_MAX) snprintf(o, n, "unlimited");
	else if (b >= (1ull << 30)) snprintf(o, n, "%.2f GB", (double)b / (double)(1ull << 30));
	else if (b >= (1ull << 20)) snprintf(o, n, "%.1f MB", (double)b / (double)(1ull << 20));
	else snprintf(o, n, "%.1f KB", (double)b / 1024.0);
}

/* ---- the plan ---- */

static const char *const op_names[] = {
	"reshape", "permute", "broadcast_to", "slice", "pad", "flip", "update_slice", "neg", "exp", "log", "sqrt", "sin", "reciprocal", "add", "sub", "mul", "div", "pow", "maximum", "less",
	"equal", "floor_divide", "remainder", "fmod", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift", "where", "cast", "sum", "max", "prod", "matmul", "take",
	"full", "arange", "contiguous", "scatter_add", "shape_of", "concat", "cos", "tanh", "erf", "sigmoid", "external", "result", "input", "constant", "dim", "topk_values", "topk_indices", "scatter_max", "scatter_min", "bitcast", "real", "imag", "complex",
	"rms_norm", "layer_norm", "softmax", "silu", "gelu", "softplus", "rope", "rope_tables", "attention", "attention_kv", "gated_delta_rule", "causal_conv1d", "matmul_nbits", "attention_grad", "rms_norm_grad", "softmax_grad", "silu_grad", "rope_grad", "cross_entropy", "cross_entropy_grad", "adamw", "shard", "philox", "set_rows", "scan", "while_loop", "cond", "custom_vjp", "clamp", "callback", "topk", "conv2d", "group_norm", "ssm_scan", "conv2d_grad", "batch_norm", "batch_norm_grad", "layer_norm_grad", "gelu_grad"
};
_Static_assert(sizeof(op_names) / sizeof(op_names[0]) == SKOP_COUNT, "op_names follows the Op enum");

const char *pl_op_name(int op) { return op >= 0 && op < SKOP_COUNT ? op_names[op] : "?"; }
static const char *op_name(int op) { return op >= 0 && op < SKOP_COUNT ? op_names[op] : "?"; }

void pl_place_free(pl_plan_out *o)
{
	if (o->st) efree(o->st);
	if (o->step_stage) efree(o->step_stage);
	if (o->host_take) efree(o->host_take);
	if (o->res) efree(o->res);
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

		if ((c->folded[c->op_step[q]] || c->view_of[c->op_step[q]] >= 0) && !is_output[c->op_step[q]]) continue;
		for (uint32_t j = 0; j < s->noperands; j++) {
			const sk_step *o = &p->steps[c->view_of[s->operands[j]] >= 0 ? c->view_of[s->operands[j]] : s->operands[j]];

			if (c->folded[s->operands[j]] && fold_param(c, s->operands[j]) >= 0) { int32_t fp = fold_param(c, s->operands[j]); if (!seen[fp]) { seen[fp] = true; w += c->param_bytes[fp]; } continue; }
			if (c->folded[s->operands[j]]) { if (!fseen[s->operands[j]]) { fseen[s->operands[j]] = true; w += folded_bytes(c, s->operands[j]); } continue; }
			if (host_take[c->op_step[q]] && o->kind == SK_STEP_PARAM) continue;
			if (o->kind == SK_STEP_PARAM && !seen[o->index]) { seen[o->index] = true; w += c->param_bytes[o->index]; }
			else if (o->kind == SK_STEP_INPUT && !iseen[o->index]) { iseen[o->index] = true; st += step_bytes(c, o, true); }
		}
		if (is_output[c->op_step[q]] && !pool_write(c, s, c->bytes_max[q]) && !in_place_write(c, c->op_step[q])) outb += c->bytes_max[q];
		if (c->bytes_max[q] > mx) mx = c->bytes_max[q];
	}
	efree(seen); efree(iseen); efree(fseen);
	for (uint32_t i = 0; c->out_res && i < p->nsteps; i++) outb += c->out_res[i] - (c->in_place_on && c->in_place_res ? c->in_place_res[i] : 0);
	{   /* the activations as a stage of the whole program would be estimated (sacc_acts, and what its decompositions need while they run) */
		sacc a;
		uint64_t xm = 0, ms = 0;
		sacc_init(&a, p);
		for (uint32_t q = 0; q < c->n; q++) {
			sacc_add(&a, c, q, is_output, host_take);
			if (c->in->decomp_peak && nd && c->in->decomp_peak[(size_t)c->op_step[q] * nd] > xm) xm = c->in->decomp_peak[(size_t)c->op_step[q] * nd];
			if (c->in->step_scratch && nd && c->in->step_scratch[(size_t)c->op_step[q] * nd] > ms) ms = c->in->step_scratch[(size_t)c->op_step[q] * nd];
		}
		mx = sacc_acts(&a, c, c->n) + xm + ms + (c->in->own_bytes && nd ? c->in->own_bytes[0] : 0);   /* (widen round 15: the backend's own tensors) */
		if (c->in->graph_bytes && nd && c->in->graph_bytes[0]) {   /* (widen round 12: the allocator's own figure, in place of the walk's) */
			const uint64_t rules = mx - xm - ms;
			mx = rules > c->in->graph_bytes[0] + ms ? rules : c->in->graph_bytes[0] + ms;
		}
		if (getenv("SKEIN_PLACE_DEBUG"))
			fprintf(stderr, "placement: does not fit: weights %" PRIu64 ", state %" PRIu64 " + results %" PRIu64 ", activations %" PRIu64 " = exec %" PRIu64 " peak %" PRIu64 " end %" PRIu64 " fused %" PRIu64 " largest %" PRIu64 " param-sized %" PRIu64 " (x%d) ops %u decompositions %" PRIu64 "\n",
				w, st, outb, mx, a.exec, a.peak, c->cross_max[c->n] + a.outs, a.fused, a.maxstep, a.named, SK_PLACE_MARGIN_PARAM_SIZED, a.nops, xm);
		sacc_free(&a);
	}
	for (uint32_t i = 0; i < nd; i++) {
		char b[32];

		fmt_bytes(b, sizeof b, devs[i].usable);
		lp += (size_t)snprintf(list + lp, sizeof list - lp, "%s%s %s", i ? ", " : "", devs[i].dev->name, b);
		if (devs[i].usable != UINT64_MAX) avail += devs[i].usable;
	}
	need = w + st + outb + mx;
	fmt_bytes(b1, sizeof b1, w); fmt_bytes(b2, sizeof b2, st + outb); fmt_bytes(b3, sizeof b3, mx); fmt_bytes(b4, sizeof b4, avail);
	fmt_bytes(b5, sizeof b5, need > avail ? need - avail : 0);
	snprintf(err, errlen, "The program does not fit the devices: weights %s, state (inputs such as a KV cache, and results) %s at the maximum sizes of the symbolic dimensions (%" PRIu64 "), activations about %s; "
		"available: %s (total %s, short by about %s). Reduce the bounds of the dimensions (Graph::withDimensions(), e.g. the context length), add a device or raise a cap (e.g. 'cpu' => '16G' as the last resort), "
		"or use smaller weights (a quantised model, Float16).",
		b1, b2, c->E_max, b3, list, b4, b5);
	{   /* the same as data (sk_error.detail): what the program needs on a device that would run it alone, and what each device has */
		smart_str d = {0};

		smart_str_append_printf(&d, "{\"needed\":%" PRIu64 ",\"available\":%" PRIu64 ",\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 ",\"extent\":%" PRIu64 ",\"devices\":[",
			need, avail, w, st + outb, mx, c->E_max);
		for (uint32_t i = 0; i < nd; i++) {
			smart_str_append_printf(&d, "%s{\"device\":\"%s\",\"needed\":%" PRIu64 ",\"available\":", i ? "," : "", devs[i].dev->name, need);
			if (devs[i].usable == UINT64_MAX) smart_str_appends(&d, "null"); else smart_str_append_printf(&d, "%" PRIu64, devs[i].usable);
			smart_str_append_printf(&d, ",\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 ",\"workspace\":%" PRIu64 "}", w, st + outb, mx, devs[i].workspace);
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
					uint64_t acts = sacc_acts(&a, c, q), need_s = a.weights + a.state + acts;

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
	uint64_t *xfig;                    /* (compiler round 8, decision 45) nd x M x M: the block's working memory on device d as its backend laid its program
	                                    * out or a run measured it (pl_place_in.stage_extra), in place of the walk's (macts) and of xmem; UINT64_MAX: none */
	uint64_t *xcap;                    /* (decision 45) nd x M x M: where the block has no figure of its own, the smallest figure of a laid-out block on
	                                    * d that contains it (UINT64_MAX: none). The walk of a part is taken as no more than the layout of the whole:
	                                    * a first filter still, an optimistic one (the fit check lays the plan's stages out and the plan is made again),
	                                    * where the walk alone refused a plan that keeps the state apart and fits */
	bool relaxed[32];                  /* (memory round) per device: only what the block holds between runs counts there, not its temporary memory (pl_place_in.temp_free, on a device without a cap) */
	uint64_t *mnp;                     /* M x M: of mem, the block's state that is not persistent (inputs and results that only a run holds) */
	uint64_t *macts;                   /* (widen round 13) M x M: of mem, the block's activations by the rules (sacc_acts(): no weights, no state) */
	uint64_t *mem_ip;                  /* (widen round 10) M x M: mem on a device that holds the destinations of in->in_place (ip_dev) */
	const bool *ip_dev;
	uint64_t *mem_host;                /* (widen round 10) M x M: mem on a host target (in->host_dev) */
	const bool *host_dev;
	uint64_t *mem_dev[32];             /* (archs round 9) per device with weights held already (in->resident): mem on it, those weights free; NULL: mem as above */
	uint32_t *bad;                     /* (nd+1) x (n+1): positions before q that do not allow the device */
	double *tp;                        /* (nd+1) x (n+1): prefix sums of the time of the operations on the device */
	double *xt;                        /* (widen round 11) nd x M x M: moving the inputs and results of the block whose memory is elsewhere (NULL: none) */
	const pl_prof *pr;                 /* nd profiles */
	uint32_t maxops[33];               /* per device: the most operations a block may have (0: any) */
	double pen;                        /* what a block costs besides its time: a gain has to be worth it */
	bool rev;                          /* (archs round 13) the monotone order is the devices' reverse: the last listed device runs the first block */
} dpc;

static double hop_time(const dpc *x, int a, int b, uint64_t bytes)
{
	double h = 0;

	if (a == b) return 0;   /* (cleanup 7) a cut on one device: the value stays where it is */
	if (a < (int)x->nd) h += x->pr[a].hop_lat + (x->pr[a].link > 0 ? (double)bytes / x->pr[a].link : 0);
	if (b < (int)x->nd) h += x->pr[b].hop_lat + (x->pr[b].link > 0 ? (double)bytes / x->pr[b].link : 0);
	return h;
}

/* (widen round 11) what a stage on target d pays every run for a value of `bytes` whose memory is at `home` (plc.h's input_home): nothing
 * there or between host memory and a host target, else a hand-over through the host on each side that is a GPU's. Without it a plan kept an
 * optimizer update on the CPU while its state lived on the GPU: the state went down and back up every step, and the estimate did not see it */
static double home_cost(const pl_place_in *in, const pl_prof *pr, uint32_t nd, int32_t home, uint32_t d, uint64_t bytes)
{
	bool dh = in->devs[d]->kind == PL_CPU, hh = home == PL_HOME_HOST || (home >= 0 && (uint32_t)home < nd && in->devs[home]->kind == PL_CPU);
	double t = 0, link = 0, lat = 0;

	if (home == PL_HOME_NONE || (home >= 0 && (uint32_t)home == d) || (dh && hh)) return 0;
	if (!dh) t += pr[d].hop_lat + (pr[d].link > 0 ? (double)bytes / pr[d].link : 0);
	if (home >= 0 && (uint32_t)home < nd) { if (!hh) t += pr[home].hop_lat + (pr[home].link > 0 ? (double)bytes / pr[home].link : 0); return t; }
	if (home != PL_HOME_OTHER) return t;
	for (uint32_t e = 0; e < nd; e++) if (in->devs[e]->kind != PL_CPU && pr[e].link > link) { link = pr[e].link; lat = pr[e].hop_lat; }   /* (a device no target is: as the best link listed) */
	return t + (link > 0 ? lat + (double)bytes / link : 0);
}

/* (widen round 11) per device and position: what the results the operation at the position makes cost to move to their destinations
 * (nd x n; NULL when no destination is known) */
static double *home_results(const pctx *c, const pl_prof *pr, uint32_t nd)
{
	const pl_place_in *in = c->in;
	const sk_program *p = in->p;
	double *rt;

	if (!in->out_home || !c->n) return NULL;
	rt = ecalloc((size_t)nd * c->n + 1, sizeof(double));
	for (uint32_t k = 0; k < p->noutputs; k++) {
		int32_t st = p->outputs[k], q;
		const sk_step *o = &p->steps[st];
		if (in->out_home[st] == PL_HOME_NONE) continue;
		q = c->step_pos[o->kind == SK_STEP_OP && o->op == SKOP_RESULT && o->noperands == 1 ? o->operands[0] : st];
		if (q < 0) continue;
		for (uint32_t d = 0; d < nd; d++) rt[(size_t)d * c->n + q] += home_cost(in, pr, nd, in->out_home[st], d, step_bytes(c, o, false));
	}
	return rt;
}

/* (widen round 11) adds to acc[d] what the operation at position q costs on each device for its inputs whose memory is elsewhere (each input
 * once per stage: seen[] == stamp once taken) and for its results (rt of home_results()) */
static void home_visit(const pctx *c, const pl_prof *pr, uint32_t nd, const double *rt, uint32_t q, uint32_t *seen, uint32_t stamp, double *acc)
{
	const pl_place_in *in = c->in;
	const sk_program *p = in->p;
	const sk_step *s = &p->steps[c->op_step[q]];

	for (uint32_t j = 0; in->input_home && j < s->noperands; j++) {
		const sk_step *o = &p->steps[s->operands[j]];
		if (o->kind != SK_STEP_INPUT || in->input_home[o->index] == PL_HOME_NONE || seen[o->index] == stamp) continue;
		seen[o->index] = stamp;
		for (uint32_t d = 0; d < nd; d++) acc[d] += home_cost(in, pr, nd, in->input_home[o->index], d, step_bytes(c, o, false));
	}
	for (uint32_t d = 0; rt && d < nd; d++) acc[d] += rt[(size_t)d * c->n + q];
}

static double block_time(const dpc *x, int d, uint32_t i, uint32_t j)
{
	size_t W = (size_t)x->c->n + 1;
	double t = x->tp[(size_t)d * W + x->cand[j]] - x->tp[(size_t)d * W + x->cand[i]];

	if (x->xt && d < (int)x->nd) t += x->xt[((size_t)d * x->M + i) * x->M + j];

	return d < (int)x->nd ? t + x->pr[d].run_ovh : t;
}

static bool block_allowed(const dpc *x, int d, uint32_t i, uint32_t j)
{
	size_t W = (size_t)x->c->n + 1;

	return x->bad[(size_t)d * W + x->cand[j]] == x->bad[(size_t)d * W + x->cand[i]];
}

/* the memory of the block between candidates i and j on device d (d = nd: the host's gathers in place) */
/* what the decompositions of the block need beyond its walk on device d, as the walk counts it (blk_x() less the figures that hold it) */
static uint64_t blk_xraw(const dpc *x, int d, size_t i, size_t j)
{
	return x->xmem && !(d >= 0 && d < (int)x->nd && x->relaxed[d]) ? x->xmem[((size_t)d * x->M + i) * x->M + j] : 0;
}
/* (decision 45; cleanup 4 fix) the block has no figure of its own on device d and a laid-out block that contains it is smaller than its walk and its
 * decompositions' needs together: that layout bounds both (a layout holds its decompositions' values and its scratch). It bounded the walk alone and
 * blk_x() added the needs on top, bounded against the walk: once the rules' margins were out of the walk where every device answers (cleanup 4b), a
 * part of a training step was charged up to the whole program's figure (SplitTest: the fast card ran nothing, 1.16 s a step on the CPU for 0.02 s) */
static bool blk_capped(const dpc *x, int d, size_t i, size_t j)
{
	if (!x->xcap || d < 0 || d >= (int)x->nd || x->relaxed[d] || (x->xfig && x->xfig[((size_t)d * x->M + i) * x->M + j] != UINT64_MAX)) return false;
	return x->xcap[((size_t)d * x->M + i) * x->M + j] < x->macts[i * x->M + j] + blk_xraw(x, d, i, j);
}
static uint64_t blk_mem(const dpc *x, int d, size_t i, size_t j)
{
	uint64_t v;

	if (d >= 0 && d < (int)x->nd && x->mem_dev[d]) v = x->mem_dev[d][i * x->M + j];   /* (archs round 9) a device with weights held already */
	else if (x->mem_ip && d < (int)x->nd && x->ip_dev[d]) v = x->mem_ip[i * x->M + j];
	else if (x->mem_host && d < (int)x->nd && x->host_dev[d]) v = x->mem_host[i * x->M + j];
	else v = x->mem[i * x->M + j];
	if (v != UINT64_MAX && d >= 0 && d < (int)x->nd && x->relaxed[d]) { const uint64_t g = x->macts[i * x->M + j] + x->mnp[i * x->M + j]; v -= g < v ? g : v; }   /* (memory round) without temporary memory: its activations by the guess, and the state only a run holds */
	else if (v != UINT64_MAX && x->xfig && d >= 0 && d < (int)x->nd && x->xfig[((size_t)d * x->M + i) * x->M + j] != UINT64_MAX) {
		const uint64_t g = x->macts[i * x->M + j];
		v = v - (g < v ? g : v) + x->xfig[((size_t)d * x->M + i) * x->M + j];
	}
	else if (v != UINT64_MAX && blk_capped(x, d, i, j))
		v = v - (x->macts[i * x->M + j] < v ? x->macts[i * x->M + j] : v) + x->xcap[((size_t)d * x->M + i) * x->M + j];
	return v;
}

/* what the decompositions of the block need beyond its memory on device d (not on a device the guess of temporary memory does not count on) */
static uint64_t blk_x(const dpc *x, int d, size_t i, size_t j)
{
	if (x->xfig && d >= 0 && d < (int)x->nd && x->xfig[((size_t)d * x->M + i) * x->M + j] != UINT64_MAX) return 0;   /* (the figure holds its decompositions' values and its scratch) */
	if (blk_capped(x, d, i, j)) return 0;   /* (cleanup 4 fix: so does the layout that bounds it) */
	return blk_xraw(x, d, i, j);
}

/* (cleanup 7) of blk_mem() + blk_x(), what only a run of the block holds: its activations as blk_mem() counts them (the figure of its layout, the
 * walk's, bounded by a layout) and its decompositions' needs. A device whose stages lay their values out in one buffer (pl_target.shares)
 * holds the largest of them, not the sum (chain_fits(), device_need()) */
static uint64_t blk_run(const dpc *x, int d, size_t i, size_t j)
{
	const uint64_t v = blk_mem(x, d, i, j);
	uint64_t a;
	if (v == UINT64_MAX || d < 0 || d >= (int)x->nd || x->relaxed[d]) return 0;   /* (relaxed: blk_mem() has none of it) */
	if (x->xfig && x->xfig[((size_t)d * x->M + i) * x->M + j] != UINT64_MAX) a = x->xfig[((size_t)d * x->M + i) * x->M + j];
	else if (blk_capped(x, d, i, j)) a = x->xcap[((size_t)d * x->M + i) * x->M + j];
	else a = x->macts[i * x->M + j];
	return (a < v ? a : v) + blk_x(x, d, i, j);
}

/* (widen round 13) a block's workspace on device d beyond its rules (walk: the largest decomposition's values and scratch), before the fit check has
 * its own figure: the whole program's figure (graph_bytes, what its backend's allocator lays every value out in, with the block's scratch) bounds it
 * (a part's values are among the whole's): the figure less the block's activations by the rules (macts; its memory, mem, holds its weights too, and
 * the figure less those came to nothing for a block with a looked-up table: skein-std ProjectTest's chat took its 593 MB table onto a card it then
 * did not fit). The
 * stages (pl_place's conversion) bound a part the same way; the whole program there takes the figure (e8a2e88). Without the bound the DP measured a part on the card by its walk while the whole program on the card had come down to the allocator's
 * figure (e8a2e88), and a card capped from that never got the part (skein-std SplitTest's capped training step ran on the CPU) */
static uint64_t part_ws(const dpc *x, const pl_place_in *in, uint32_t d, size_t i, size_t j, uint64_t walk, uint64_t ms)
{
	if (in->own_bytes) walk += in->own_bytes[d];   /* (widen round 15) the backend's own tensors, alive while the block runs (in the figure already) */
	if (!in->graph_bytes || !in->graph_bytes[d]) return walk;
	const uint64_t rules = x->macts[i * x->M + j], fig = in->graph_bytes[d] + ms, w = fig > rules ? fig - rules : 0;
	return w < walk ? w : walk;
}


/* the cheapest chain of blocks; usable: the memory each device may use in this attempt. monotone: a device appears at most once, in the order listed
 * (cleanup 7: once as a run of blocks: a device may have several blocks in a row, a cut of its work on it, where its stages share their values'
 * buffer (pl_target.shares). Such a run is held as one: the weights and state of all of it and the largest of its blocks' run memory, blk_run(),
 * checked against the device's usable memory as the run grows (rs, rm: per state the run's first candidate and its largest run memory). Before,
 * the only cut that bought memory was one to another device: round 20's 3/5/7/9 light operations of the 35B sent to reference:cpu) */
static bool run_dp(const dpc *x, bool monotone, const uint64_t *usable, const double *weight, blk *out, uint32_t *nout, double *cost_out)
{
	size_t M = x->M, D = (size_t)x->nd + 1;
	double *f = emalloc(M * D * sizeof(double));
	int32_t *pi = emalloc(M * D * sizeof(int32_t)), *pd = emalloc(M * D * sizeof(int32_t)), *rs = emalloc(M * D * sizeof(int32_t));
	uint64_t *rm = emalloc(M * D * sizeof(uint64_t));
	bool ok = false;
	double best = INFINITY;
	int bd = -1;

	for (size_t k = 0; k < M * D; k++) { f[k] = INFINITY; pi[k] = -1; pd[k] = -1; rs[k] = 0; rm[k] = 0; }
	for (uint32_t j = 1; j < M; j++) {
		for (uint32_t i = 0; i < j; i++) {
			uint64_t mm = x->mem[(size_t)i * M + j];

			if (mm == UINT64_MAX) continue;
			for (int d = 0; d < (int)D; d++) {
				double bc;
				const bool real = d < (int)x->nd, run_on = real && x->c->in->devs[d]->shares;
				bool alone;

				if (!block_allowed(x, d, i, j)) continue;
				if (real && x->maxops[d] && x->cand[j] - x->cand[i] > x->maxops[d]) continue;
				alone = !real || blk_mem(x, d, i, j) + blk_x(x, d, i, j) <= usable[d];
				if (!alone && !run_on) continue;
				bc = block_time(x, d, i, j) * (weight && real ? weight[d] : 1.0);
				if (i == 0) {
					if (alone && bc < f[(size_t)j * D + d]) { f[(size_t)j * D + d] = bc; pi[(size_t)j * D + d] = -1; pd[(size_t)j * D + d] = -1; rs[(size_t)j * D + d] = 0; rm[(size_t)j * D + d] = run_on ? blk_run(x, d, i, j) : 0; }
					continue;
				}
				for (int q = 0; q < (int)D; q++) {
					double cost;
					double fp = f[(size_t)i * D + q];
					int32_t s0 = (int32_t)i;
					uint64_t r = 0;

					if (fp == INFINITY) continue;
					if (q == d) {
						if (run_on) {   /* the run of blocks on d grows: held as one */
							const uint64_t mw = x->mem[(size_t)rs[(size_t)i * D + d] * M + j];
							uint64_t part = blk_run(x, d, i, j), whole;
							s0 = rs[(size_t)i * D + d];
							if (mw == UINT64_MAX) continue;
							whole = blk_mem(x, d, (size_t)s0, j) + blk_x(x, d, (size_t)s0, j);
							r = rm[(size_t)i * D + d] > part ? rm[(size_t)i * D + d] : part;
							whole -= blk_run(x, d, (size_t)s0, j) < whole ? blk_run(x, d, (size_t)s0, j) : whole;
							if (whole + r > usable[d]) continue;
						} else if (!(real && x->maxops[d]) || !alone) continue;   /* (one device twice in a row otherwise only when its blocks are bounded: the backend's "split") */
					} else {
						if (!alone) continue;
						if (monotone && q < (int)x->nd && real && (x->rev ? q < d : q > d)) continue;
						r = run_on ? blk_run(x, d, i, j) : 0;
					}
					cost = fp + bc + x->pen + hop_time(x, q, d, x->c->cross_typ[x->cand[i]]);
					if (cost < f[(size_t)j * D + d]) { f[(size_t)j * D + d] = cost; pi[(size_t)j * D + d] = (int32_t)i; pd[(size_t)j * D + d] = q; rs[(size_t)j * D + d] = s0; rm[(size_t)j * D + d] = r; }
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
	efree(f); efree(pi); efree(pd); efree(rs); efree(rm);
	return ok;
}

/* the plan under the memory limits of the devices that share a physical device and of a device that holds several blocks: the chain is searched with the limits made smaller until it fits */
typedef struct { uint64_t *usable; int *group; uint64_t *group_cap; uint32_t nd; int ngroups; } limits;

/* does the chain fit the devices and the physical devices they share? bad[d]: device d holds more than it may */
static bool chain_fits(const dpc *x, const limits *lim, const blk *out, uint32_t nout, bool *bad, bool debug, const char *what, int attempt)
{
	uint64_t used[32] = {0}, gused[32] = {0};
	bool fits = true;

	uint64_t run[32] = {0};   /* (cleanup 7) per device whose stages share their values' buffer: the largest of its blocks' run memory */
	for (uint32_t k = 0; k < nout; k++) {
		const int d = out[k].dev;
		if (d >= (int)lim->nd) continue;
		uint64_t m = blk_mem(x, d, out[k].first, out[k].last) + blk_x(x, d, out[k].first, out[k].last);
		if (x->c->in->devs[d]->shares) { const uint64_t r = blk_run(x, d, out[k].first, out[k].last); m -= r; if (r > run[d]) run[d] = r; }
		used[d] += m;
		gused[lim->group[d]] += m;
	}
	for (uint32_t d = 0; d < lim->nd; d++) { used[d] += run[d]; gused[lim->group[d]] += run[d]; }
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
				if ((out[k].dev < (int)x->nd && x->maxops[out[k].dev] && x->cand[m] - x->cand[out[k].first] > x->maxops[out[k].dev]) ||
					(out[k + 1].dev < (int)x->nd && x->maxops[out[k + 1].dev] && x->cand[out[k + 1].last] - x->cand[m] > x->maxops[out[k + 1].dev])) continue;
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

/* the indices of a lookup: a program input, or reshapes of one (the same elements in the same order); -1: computed from something else */
static int32_t lookup_input(const sk_program *p, int32_t i)
{
	while (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_RESHAPE && p->steps[i].noperands >= 1) i = p->steps[i].operands[0];
	/* (tp round 2) a concatenation along the first axis of such inputs: a coalesced run's indices, one input per call (run.cpp). Their rows
	 * looked up part after part are the concatenation's; before, a coalesced prompt chunk of a Generator over three L4s took its 1 GB
	 * embedding table onto the first GPU, past the project's budget there */
	if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_CONCAT && p->steps[i].noperands >= 1 && p->steps[i].niv >= 1 && p->steps[i].ndim >= 1) {
		int64_t ax = p->steps[i].iv[0];
		if (ax < 0) ax += p->steps[i].ndim;
		if (ax != 0) return -1;
		for (uint32_t j = 0; j < p->steps[i].noperands; j++) {   /* (inputs or their reshapes: one level) */
			int32_t q = p->steps[i].operands[j];
			while (p->steps[q].kind == SK_STEP_OP && p->steps[q].op == SKOP_RESHAPE && p->steps[q].noperands >= 1) q = p->steps[q].operands[0];
			if (p->steps[q].kind != SK_STEP_INPUT) return -1;
		}
		return i;
	}
	return p->steps[i].kind == SK_STEP_INPUT ? i : -1;
}

/* Round 67 (Frode's rule): the tables the program only looks rows up in. take[i] (nsteps entries) is set for each TAKE step i whose table is
 * a captured tensor in host memory (params NULL: wherever it is) that the program uses for nothing else: every use of it is a take along
 * axis 0 whose indices are a program input, and no such take is itself a program output. Graph analysis alone: no names, no sizes, no
 * estimate. A table also read by anything else (tied input and output embeddings: the output's product) is not one.
 * front (a single backend's front, placement.cpp): the indices may also be reshapes of an input (the rows are gathered from the input as it
 * is), and the table may be read through a conversion, a cast that only such takes read (round 68: a block-quantised table, GGUF's, is
 * dequantised that way; the front converts the rows it copies). The planner takes inputs as they are and tables as they are (a reshape or a
 * cast would be a step of some device stage). Returns the number of such takes. */
static bool lookup_take(const sk_program *p, const bool *is_out, const bool *dv, uint32_t i, int32_t table, bool front)
{
	const sk_step *s = &p->steps[i], *t = &p->steps[table];
	int ax;

	if (s->kind != SK_STEP_OP || s->op != SKOP_TAKE || s->noperands != 2 || s->operands[0] != table || s->operands[1] == table || s->niv < 1 || is_out[i] || t->ndim < 1) return false;
	ax = (int)s->iv[0];
	if (ax < 0) ax += t->ndim;
	return ax == 0 && (front ? lookup_input(p, s->operands[1]) >= 0 || (dv && dv[s->operands[1]]) : p->steps[s->operands[1]].kind == SK_STEP_INPUT);
}

/* (archs round 6) a take from a weight read only through casts, reshapes and permutes by products (and no output): an indexed product (ggml's mul_mat_id) reads the
 * chosen rows where the weights are, wherever the backend computes. Not a lookup to do on the host: copying the rows of the experts a mixture chose (the indices
 * computed on the device, a stage before) to the host and back sent a 30B model's experts over a node's link and filled the node's memory */
static bool indexed_product_take(const sk_program *p, uint32_t take)
{
	int32_t *chain = emalloc((p->nsteps + 1) * sizeof(int32_t));
	uint32_t n = 0, done = 0;
	bool ok = true;

	chain[n++] = (int32_t)take;
	while (ok && done < n) {
		int32_t x = chain[done++];
		bool read = false;

		for (uint32_t k = 0; ok && k < p->noutputs; k++) if (p->outputs[k] == x) ok = false;
		for (int32_t r = x + 1; ok && r < (int32_t)p->nsteps; r++) {
			const sk_step *rs = &p->steps[r];
			for (uint32_t j = 0; ok && j < rs->noperands; j++) {
				if (rs->operands[j] != x) continue;
				read = true;
				if (rs->kind == SK_STEP_OP && rs->op == SKOP_MATMUL) continue;
				if (rs->kind == SK_STEP_OP && (rs->op == SKOP_CAST || rs->op == SKOP_RESHAPE || rs->op == SKOP_PERMUTE_DIMS) && n < p->nsteps) { chain[n++] = r; break; }
				ok = false;
			}
		}
		if (!read) ok = false;
	}
	efree(chain);
	return ok;
}

/* (archs2) the values the front can compute on the host before it gathers: integers and booleans that are a function of program inputs (at least one),
 * constants and captured integer tensors in host memory alone, by operations the reference backend runs (no loop, no callback, no named operation,
 * no node of several results). dv[i] is set for such a step: a lookup at those indices is a lookup the front serves (the hashed n-gram rows of Qwen4: Int64
 * products, xor and remainders of the tokens, which no float-computing device may do exactly), and the device never sees the integer operations */
static bool *derived_ints(const sk_program *p, const DLManagedTensorVersioned *const *params)
{
	bool *d = ecalloc(p->nsteps + 1, 1), *has_in = ecalloc(p->nsteps + 1, 1), *ok = ecalloc(p->nsteps + 1, 1);

	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		sk_dtype_info di;

		if (s->dtype < 0 || s->dtype >= SK_DTYPE_COUNT || sk_dtype_describe((sk_dtype)s->dtype, &di) != SK_OK || (di.kind != SK_KIND_INT && di.kind != SK_KIND_UINT && di.kind != SK_KIND_BOOL) || di.size == 0) continue;
		if (s->kind == SK_STEP_INPUT) { d[i] = has_in[i] = 1; continue; }
		if (s->kind == SK_STEP_PARAM) { d[i] = s->index >= 0 && (uint32_t)s->index < p->nparams && params && params[s->index] && param_on_host(params[s->index]); continue; }
		if (s->kind != SK_STEP_OP || s->op == SKOP_RESULT || s->op == SKOP_SCAN || s->op == SKOP_WHILE_LOOP || s->op == SKOP_COND || s->op == SKOP_CALLBACK || SKOP_IS_NAMED(s->op)) continue;
		if (s->op == SKOP_CONSTANT || s->op == SKOP_FULL || s->op == SKOP_ARANGE) {   /* (values of their attributes alone; an arange or full may also read operands: a size) */
			bool all = true;
			for (uint32_t j = 0; all && j < s->noperands; j++) all = d[s->operands[j]];
			d[i] = all;
			continue;
		}
		bool all = s->noperands > 0, in = false;
		for (uint32_t j = 0; all && j < s->noperands; j++) { all = d[s->operands[j]]; in = in || has_in[s->operands[j]]; }
		d[i] = all;
		has_in[i] = all && in;
	}
	for (uint32_t i = 0; i < p->nsteps; i++) ok[i] = d[i] && has_in[i] && p->steps[i].kind == SK_STEP_OP;
	efree(d); efree(has_in);
	return ok;
}

uint32_t pl_lookup_only(const sk_program *p, const DLManagedTensorVersioned *const *params, bool front, bool *take)
{
	uint8_t *bad = ecalloc(p->nparams + 1, 1), *used = ecalloc(p->nparams + 1, 1), *direct = ecalloc(p->nparams + 1, 1), *cbad = ecalloc(p->nsteps + 1, 1), *cused = ecalloc(p->nsteps + 1, 1);
	bool *is_out = ecalloc(p->nsteps + 1, 1), *dv = front ? derived_ints(p, params) : NULL;
	uint32_t n = 0;

	for (uint32_t k = 0; k < p->noutputs; k++) is_out[p->outputs[k]] = true;
	/* the casts of a captured tensor that only lookups read */
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		for (uint32_t j = 0; j < s->noperands; j++) {
			int32_t o = s->operands[j];
			if (p->steps[o].kind != SK_STEP_OP || p->steps[o].op != SKOP_CAST) continue;
			cused[o] = 1;
			if (!(j == 0 && lookup_take(p, is_out, dv, i, o, front))) cbad[o] = 1;
		}
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		take[i] = false;
		if (s->kind == SK_STEP_PARAM && is_out[i] && s->index >= 0 && (uint32_t)s->index < p->nparams) bad[s->index] = 1;
		for (uint32_t j = 0; j < s->noperands; j++) {
			const sk_step *o = &p->steps[s->operands[j]];

			if (o->kind != SK_STEP_PARAM || o->index < 0 || (uint32_t)o->index >= p->nparams) continue;
			used[o->index] = 1;
			if (j == 0 && lookup_take(p, is_out, dv, i, s->operands[j], front)) { direct[o->index] = 1; continue; }
			if (front && s->kind == SK_STEP_OP && s->op == SKOP_CAST && s->noperands == 1 && cused[i] && !cbad[i] && !is_out[i] && s->ndim == o->ndim) continue;
			bad[o->index] = 1;
		}
	}
	for (uint32_t k = 0; k < p->nparams; k++) {
		const DLManagedTensorVersioned *t = params ? params[k] : NULL;
		sk_dtype dt;
		sk_dtype_info di;

		if (bad[k] || !used[k]) { bad[k] = 1; continue; }
		if (params && (!t || !param_on_host(t))) { bad[k] = 1; continue; }
		if (!t) continue;
		if (sk_dtype_from_dlpack(t->dl_tensor.dtype, &dt) != SK_OK || sk_dtype_describe(dt, &di) != SK_OK) { bad[k] = 1; continue; }
		/* rows copied as they are: whole elements; read through a cast, also rows of whole blocks (a block-quantised table, converted per row).
		 * Packed sub-byte formats (int4 ...) are not copied by row */
		if (di.size == 0) {
			int64_t row = 1;
			for (int a = 1; a < t->dl_tensor.ndim; a++) row *= t->dl_tensor.shape[a];
			if (direct[k] || !di.block_elems || row % (int64_t)di.block_elems) bad[k] = 1;
		}
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		int32_t tb;
		if (s->kind != SK_STEP_OP || s->op != SKOP_TAKE || s->noperands != 2) continue;
		tb = s->operands[0];
		if (front && p->steps[tb].kind == SK_STEP_OP && p->steps[tb].op == SKOP_CAST && cused[tb] && !cbad[tb] && p->steps[tb].noperands == 1) tb = p->steps[tb].operands[0];
		else if (!lookup_take(p, is_out, dv, i, tb, front)) continue;
		if (p->steps[tb].kind == SK_STEP_PARAM && !bad[p->steps[tb].index]) { take[i] = true; n++; }
	}
	efree(bad); efree(used); efree(direct); efree(cbad); efree(cused); efree(is_out); efree(dv);
	return n;
}

/* Plans the placement. false: err says why (a ValueError is thrown by the caller). */
/* (archs round 9) the resident cut: each block of operations on the device that already holds its weights (in->resident: held there for
 * another graph of the project; weights held nowhere: the first CPU target, where the other graph left them), operations without weights with
 * the block before them (the first ones with the block after). For a model's second shape this is the first graph's split. false: no such
 * chain (nothing held, no CPU target for the rest, or a block its device does not allow) */
static bool resident_cut(const dpc *x, const pl_place_in *in, blk *out, uint32_t *nout)
{
	const pctx *c = x->c;
	const sk_program *p = in->p;
	int cpu = -1;
	int *iv = NULL;
	uint32_t n = 0;
	bool ok = false;

	if (!in->resident || x->M < 2) return false;
	for (uint32_t d = 0; d < x->nd; d++) if (in->devs[d]->kind == PL_CPU) { cpu = (int)d; break; }
	iv = emalloc(x->M * sizeof(int));
	bool *own = ecalloc(x->M, 1);
	for (uint32_t k = 0; k + 1 < x->M; k++) {   /* per interval between two cut candidates: the device of its weights (-1: none) */
		int dev = -1;
		for (uint32_t q = x->cand[k]; q < x->cand[k + 1] && q < c->n && dev < 0; q++) {
			const sk_step *st = &p->steps[c->op_step[q]];
			for (uint32_t j = 0; j < st->noperands && dev < 0; j++) {
				int32_t o = st->operands[j], pi = -1;
				if (c->folded[o]) pi = fold_param(c, o);
				else if (p->steps[o].kind == SK_STEP_PARAM) pi = p->steps[o].index;
				if (pi < 0) continue;
				for (uint32_t d = 0; d < x->nd && dev < 0; d++) if (in->resident[(size_t)d * p->nparams + pi]) dev = (int)d;
				/* (tp round 2) a weight held nowhere decides nothing without a CPU target: it goes with its neighbours (a small tensor the other
				 * graph does not read: the decode step's own constants). It failed the cut, and a Generator over three L4s placed its decode step
				 * apart from its prefill's split: 16 interleaved stages holding layers twice, and its next prompt length did not fit */
				if (dev < 0 && cpu >= 0) dev = cpu;
			}
		}
		iv[k] = dev;
		own[k] = dev >= 0;
	}
	{
		int last = -1;
		for (uint32_t k = 0; k + 1 < x->M; k++) { if (iv[k] < 0) iv[k] = last; else last = iv[k]; }
		for (uint32_t k = x->M - 1; k-- > 0;) { if (iv[k] < 0) iv[k] = last; else last = iv[k]; }
		if (last < 0) goto done;   /* (no weights at all) */
	}
	/* (tp round 2) an interval without weights of its own that its neighbours' device may not run (the token lookup the host does in place,
	 * before the first layer) goes where it may run: the host's gathers (x->nd) first, else the first device that runs it. The cut failed
	 * there before, on every model whose first block is such a lookup, and its second shape was placed apart from the first */
	for (uint32_t k = 0; k + 1 < x->M; k++) {
		if (own[k] || block_allowed(x, iv[k], k, k + 1)) continue;
		int alt = block_allowed(x, (int)x->nd, k, k + 1) ? (int)x->nd : -1;
		for (uint32_t d = 0; d < x->nd && alt < 0; d++) if (block_allowed(x, (int)d, k, k + 1)) alt = (int)d;
		if (alt >= 0) iv[k] = alt;
	}
	for (uint32_t k = 0; k + 1 < x->M; k++) {
		if (n && out[n - 1].dev == iv[k]) { out[n - 1].last = k + 1; continue; }
		if (n == 256) goto done;
		out[n].first = k; out[n].last = k + 1; out[n].dev = iv[k]; n++;
	}
	for (uint32_t k = 0; k < n; k++) {
		int d = out[k].dev;
		const char *dn = d < (int)x->nd ? in->devs[d]->name : "the host";
		if (!block_allowed(x, d, out[k].first, out[k].last)) { if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: no resident cut: block %u on %s not allowed\n", k, dn); goto done; }
		if (d < (int)x->nd && x->maxops[d] && x->cand[out[k].last] - x->cand[out[k].first] > x->maxops[d]) { if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: no resident cut: block %u on %s has more operations than it may\n", k, dn); goto done; }
	}
	*nout = n;
	ok = true;
done:
	efree(iv);
	efree(own);
	return ok;
}

static bool place_main(const pl_place_in *in, pl_plan_out *out, char *err, size_t errlen)
{
	const sk_program *p = in->p;
	pctx c;
	pdev devs[32];
	pl_prof pr[32], pr_host;
	uint32_t nd = 0;
	bool *is_output = ecalloc(p->nsteps + 1, 1), *host_take = ecalloc(p->nsteps + 1, 1);
	bool *lookup = NULL;
	int32_t *stage_of_pos = NULL;
	uint64_t group_cap[32], group_ws[32], usable[32];
	int group[32];
	char *phys_seen[32];
	int ngroups = 0;
	const skj *profdoc = NULL;
	bool ok = false;
	uint32_t *allow = NULL, *cand = NULL;
	uint64_t *mem = NULL, *mem_ip = NULL, *mem_host = NULL, *macts = NULL, *mnp = NULL, *mem_dev[32] = { NULL }, *reused_dev[32] = { NULL };
	uint32_t *bad = NULL;
	double *tp = NULL, *xt = NULL;
	blk blks[256], blks_m[256], blks_f[256];
	uint32_t nb = 0, nb_m = 0, nb_f = 0, M = 0;
	pl_stage *st = NULL;

	memset(out, 0, sizeof *out);
	for (uint32_t k = 0; k < p->noutputs; k++) is_output[p->outputs[k]] = true;
	pctx_init(&c, in);
	c.out_res = ecalloc(p->nsteps + 1, sizeof(uint64_t));
	for (uint32_t k = 0; k < p->noutputs; k++) {
		const sk_step *o = &p->steps[p->outputs[k]];
		if (o->kind == SK_STEP_OP && o->op == SKOP_RESULT && o->noperands == 1) c.out_res[o->operands[0]] += step_bytes(&c, o, true);
	}
	if (in->out_away) {
		c.away_res = ecalloc(p->nsteps + 1, sizeof(uint64_t));
		for (uint32_t k = 0; k < p->noutputs; k++) {
			const sk_step *o = &p->steps[p->outputs[k]];
			if (in->out_away[p->outputs[k]] && o->kind == SK_STEP_OP && o->op == SKOP_RESULT && o->noperands == 1) c.away_res[o->operands[0]] += step_bytes(&c, o, true);
		}
	}
	if (in->in_place) {
		c.in_place_res = ecalloc(p->nsteps + 1, sizeof(uint64_t));
		for (uint32_t k = 0; k < p->noutputs; k++) {
			const sk_step *o = &p->steps[p->outputs[k]];
			if (in->in_place[p->outputs[k]] && o->kind == SK_STEP_OP && o->op == SKOP_RESULT && o->noperands == 1) c.in_place_res[o->operands[0]] += step_bytes(&c, o, true);
		}
	}
	profdoc = in->profile;
	pl_profile_for(in->host, profdoc, &pr_host, NULL, NULL);
	uint64_t *forms = NULL;   /* (archs round 10) held_forms(), when a device holds weights already */
	for (uint32_t i = 0; i < in->ndev && nd < 32; i++) {
		int g = -1;

		devs[nd].dev = in->devs[i];
		pl_profile_for(in->devs[i], profdoc, &pr[nd], in->probe, in->ctx);
		{ uint64_t ws = device_reserve(in->devs[i]), held = 0;
		if (in->resident) {   /* (archs round 9) weights held there for another graph of the project: they cost this plan nothing, and they take their part of
			               * the device's memory (or of its cap) whether this plan reads them or not (cleanup 4: what is free there now is without them) */
			if (!forms) { forms = emalloc((in->p->nparams + 1) * sizeof(uint64_t)); held_forms(&c, forms); }
			for (uint32_t k = 0; k < in->p->nparams; k++) if (in->resident[(size_t)i * in->p->nparams + k]) held += forms[k];
		}
		devs[nd].usable = device_usable_ws(in->devs[i], in->caps ? in->caps[i] : 0, held, ws);
		devs[nd].workspace = ws;
		for (int q = 0; q < ngroups; q++) if (!strcmp(phys_seen[q], in->devs[i]->phys)) g = q;
		if (g < 0) { g = ngroups; phys_seen[ngroups] = in->devs[i]->phys; group_cap[ngroups] = UINT64_MAX; group_ws[ngroups] = 0; ngroups++; }
		/* one physical device, several targets (ggml-cuda:0 and ggml-vulkan:0 on one card): one memory, the smallest size any of them reports
		 * (they differ), less what each backend keeps there for itself */
		{ uint64_t have = device_usable_ws(in->devs[i], 0, 0, 0); if (have < group_cap[g]) group_cap[g] = have; group_ws[g] += ws; } }
		devs[nd].group = g; group[nd] = g;
		nd++;
	}
	if (forms) efree(forms);
	for (int q = 0; q < ngroups; q++) if (group_cap[q] != UINT64_MAX) group_cap[q] = group_cap[q] > group_ws[q] ? group_cap[q] - group_ws[q] : 0;
	for (uint32_t d = 0; d < nd; d++) usable[d] = devs[d].usable < group_cap[group[d]] ? devs[d].usable : group_cap[group[d]];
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
		/* round 67: a table the program only looks rows up in stays in host memory and is looked up there, whatever its size and whatever
		 * the devices hold (a rule, not the estimate's choice) */
		lookup = ecalloc(p->nsteps + 1, 1);
		if (in->params) pl_lookup_only(p, in->params, false, lookup);
		for (uint32_t q = 0; q < c.n; q++) {
			const sk_step *s = &p->steps[c.op_step[q]];
			uint32_t m = all;

			if (lookup[c.op_step[q]]) {
				host_take[c.op_step[q]] = true;
				allow[q] = 1u << nd;
				continue;
			}
			if (s->op == SKOP_TAKE && s->noperands >= 1 && p->steps[s->operands[0]].kind == SK_STEP_PARAM && in->params) {
				const sk_step *tab = &p->steps[s->operands[0]];
				int ax = (int)s->iv[0];

				if (ax < 0) ax += tab->ndim;
				if (ax == 0 && tab->ndim >= 1 && param_on_host(in->params[tab->index]) && ((c.param_bytes[tab->index] >= HOST_TAKE_MIN && !gpu_holds_all && !indexed_product_take(p, c.op_step[q])) || pin_host[s->op] || (pin_dev[s->op] >= 0 && devs[pin_dev[s->op]].dev == in->host && c.param_bytes[tab->index] >= (1ull << 20)))) {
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
				uint64_t n = 1;
				for (int a = 0; a < s->ndim; a++) n *= dim_size(&c, s, a, true);
				for (uint32_t d = 0; d < nd; d++) {
					if (!devs[d].dev->max_value_elements || n <= devs[d].dev->max_value_elements) continue;
					snprintf(err, errlen, "The operation '%s' (step %d) makes a value of %" PRIu64 " elements, too large for %s (at most %" PRIu64 ")", op_name(s->op), c.op_step[q], n, devs[d].dev->name, devs[d].dev->max_value_elements);
					out->too_large = true;
					goto done;
				}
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
					const double own_share = quant_read_share(cc, c.op_step[q]);   /* (a step of a quantised weight's chain: its rows' blocks are what is read) */
					uint64_t touch = (uint64_t)((double)cc->bytes_typ[q] * own_share);
					double flops = 0;
					int cls = 0;

					for (uint32_t j = 0; j < s->noperands; j++) {
						const sk_step *o = &p->steps[s->operands[j]];

						if (s->op == SKOP_TAKE && j == 0) continue;   /* only the selected rows are read */
						touch += o->kind == SK_STEP_PARAM ? cc->param_bytes[o->index] : (o->kind == SK_STEP_INPUT || (o->kind == SK_STEP_OP && (cc->step_pos[s->operands[j]] >= 0 || (in->off && in->off[s->operands[j]])))) ? (uint64_t)((double)step_bytes(cc, o, false) * (o->kind == SK_STEP_OP ? quant_read_share(cc, s->operands[j]) : 1.0)) : 0;
					}
					if ((s->op == SKOP_MATMUL || s->op == SKOP_CONV2D) && s->noperands >= 2) {   /* (conv2d: a product of K = C / groups x KH x KW per result) */
						const sk_step *a0 = &p->steps[s->operands[0]], *w1 = &p->steps[s->operands[1]];
						uint64_t k = s->op == SKOP_CONV2D ? (w1->ndim == 4 ? dim_size(cc, w1, 1, false) * dim_size(cc, w1, 2, false) * dim_size(cc, w1, 3, false) : 1)
							: a0->ndim > 0 ? dim_size(cc, a0, a0->ndim - 1, false) : 1, oe = s->dtype >= 0 ? cc->bytes_typ[q] * 8 / (pl_dt_bits(s->dtype) ? pl_dt_bits(s->dtype) : 8) : 0;

						flops = 2.0 * (double)oe * (double)k;
						cls = s->dtype == SK_FLOAT16 || s->dtype == SK_BFLOAT16 ? 1 : (s->dtype == SK_INT8 || s->dtype == SK_UINT8) ? 2 : 0;
					}
					/* (archs round 13) a step of a quantised weight's chain that the products read as blocks (cast to a float type, permute, reshape of
					 * the rows taken) is never run: the product reads the blocks, once. Counted as steps that move the rows, a mixture's expert products
					 * cost three times their reads and the plan that keeps them on the host looked 20 times slower than it is */
					const bool folded_chain = own_share < 1.0 && (s->op == SKOP_CAST || s->op == SKOP_PERMUTE_DIMS || s->op == SKOP_RESHAPE);
					for (uint32_t d = 0; d <= nd; d++) {
						const pl_prof *pf = d < nd ? &pr[d] : &pr_host;
						double bw = pf->opbw[s->op] > 0 ? pf->opbw[s->op] : pf->bw;
						if (folded_chain) { if (wi == 0) bad[d * W + q + 1] = bad[d * W + q] + ((allow[q] >> d) & 1u ? 0u : 1u); continue; }
						double tc = flops > 0 && pf->tput[cls] > 0 ? flops / pf->tput[cls] : 0, tm = bw > 0 ? (double)touch / bw : 0;

						tp[d * W + q + 1] += weight * ((tc > tm ? tc : tm) + pf->op_lat);
						if (d < nd && wi == 0 && getenv("SKEIN_PLACE_DEBUG") && getenv("SKEIN_PLACE_DEBUG")[0] == '3' && q >= 57 && q < 86 && (tc > tm ? tc : tm) > 5e-4)
							fprintf(stderr, "placement: op %u (%s) dev %u: touch %.1f MB, out %.1f MB, flops %.2g, tc %.3f ms, tm %.3f ms (bw %.1f GB/s)\n", q, pl_op_name(s->op), d, touch / 1e6, cc->bytes_typ[q] / 1e6, flops, tc * 1e3, tm * 1e3, bw / 1e9);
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
		macts = ecalloc((size_t)M * M, sizeof(uint64_t));
		mnp = ecalloc((size_t)M * M, sizeof(uint64_t));
		if (in->in_place && in->in_place_dev) mem_ip = emalloc((size_t)M * M * sizeof(uint64_t));
		if (in->host_dev && (in->input_away || in->out_away)) mem_host = emalloc((size_t)M * M * sizeof(uint64_t));
		sacc_init(&a, p);
		for (int ip = 0; ip < 3; ip++) {   /* (and with the results written into inputs' memory as nothing: on their device; and on a host target) */
			uint64_t *t = ip == 0 ? mem : ip == 1 ? mem_ip : mem_host;
			if (!t) continue;
			c.in_place_on = ip == 1;
			c.host_stage = ip == 2;
			for (uint32_t i = 0; i < M; i++) {
				uint32_t j = i + 1;

				sacc_reset(&a, p);
				for (uint32_t k = 0; k < M; k++) t[(size_t)i * M + k] = UINT64_MAX;
				for (uint32_t q = cand[i]; q < c.n && j < M; q++) {
					sacc_add(&a, &c, q, is_output, host_take);
					while (j < M && cand[j] == q + 1) { t[(size_t)i * M + j] = sacc_total(&a, &c, q + 1); if (ip == 0) { macts[(size_t)i * M + j] = sacc_guess(&a, &c, q + 1); mnp[(size_t)i * M + j] = a.state - a.pstate; } j++; }
					if (a.weights + (in->temp_free ? a.pstate : a.state + a.maxstep) > (maxcap ? maxcap : UINT64_MAX) && !host_take[c.op_step[q]]) break;   /* no device holds more */
				}
			}
		}
		for (uint32_t d = 0; (in->resident || in->dequant) && d < nd && d < 32; d++) {   /* (archs round 9) a device with weights held already: its own table, those weights free there;
			 * (archs round 10) one that holds block-quantised weights dequantised: its own table, their conversions at the converted size */
			const bool *row = in->resident ? in->resident + (size_t)d * p->nparams : NULL;
			const bool *dqr = in->dequant ? in->dequant + (size_t)d * p->nparams : NULL;
			bool any = false;
			for (uint32_t k = 0; k < p->nparams && !any; k++) any = (row && row[k]) || (dqr && dqr[k]);
			if (!any) continue;
			c.dq_now = dqr;
			mem_dev[d] = emalloc((size_t)M * M * sizeof(uint64_t));
			reused_dev[d] = ecalloc((size_t)M * M, sizeof(uint64_t));
			c.in_place_on = in->in_place && in->in_place_dev && in->in_place_dev[d];
			c.host_stage = !c.in_place_on && in->host_dev && in->host_dev[d] && (in->input_away || in->out_away);
			c.res_now = row;
			for (uint32_t i = 0; i < M; i++) {
				uint32_t j = i + 1;
				sacc_reset(&a, p);
				for (uint32_t k = 0; k < M; k++) mem_dev[d][(size_t)i * M + k] = UINT64_MAX;
				for (uint32_t q = cand[i]; q < c.n && j < M; q++) {
					sacc_add(&a, &c, q, is_output, host_take);
					while (j < M && cand[j] == q + 1) { mem_dev[d][(size_t)i * M + j] = sacc_total(&a, &c, q + 1); reused_dev[d][(size_t)i * M + j] = a.reused; j++; }
					if (a.weights + (in->temp_free ? a.pstate : a.state + a.maxstep) > (maxcap ? maxcap : UINT64_MAX) && !host_take[c.op_step[q]]) break;
				}
			}
			c.res_now = NULL; c.dq_now = NULL;
		}
		c.in_place_on = c.host_stage = false;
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
			memcpy(x.mem_dev, mem_dev, sizeof x.mem_dev);
			x.c = &c; x.is_output = is_output; x.host_take = host_take; x.nd = nd; x.M = M; x.cand = cand; x.mem = mem; x.macts = macts; x.mnp = mnp; x.mem_ip = mem_ip; x.ip_dev = in->in_place_dev; x.mem_host = mem_host; x.host_dev = in->host_dev; x.bad = bad; x.tp = tp; x.pr = pr;
			for (uint32_t d = 0; d < nd; d++) { x.maxops[d] = in->devs[d]->max_stage_ops; x.relaxed[d] = in->temp_free && d < 32; }
			x.xmem = NULL; x.xfig = NULL; x.xcap = NULL;
			if (in->decomp_peak) {   /* per device and block: the largest intermediate of a decomposition that device runs in it (and the largest scratch) */
				x.xmem = ecalloc((size_t)nd * M * M + 1, sizeof(uint64_t));
				for (uint32_t d = 0; d < nd; d++) for (uint32_t i = 0; i < M; i++) {
					uint64_t mx = 0, ms = 0;
					uint32_t j = i + 1;
					for (uint32_t q = cand[i]; q < c.n && j < M; q++) {
						uint64_t v = in->decomp_peak[(size_t)c.op_step[q] * nd + d];
						if (v > mx) mx = v;
						if (in->step_scratch && in->step_scratch[(size_t)c.op_step[q] * nd + d] > ms) ms = in->step_scratch[(size_t)c.op_step[q] * nd + d];
						while (j < M && cand[j] == q + 1) { x.xmem[((size_t)d * M + i) * M + j] = part_ws(&x, in, d, i, j, mx + ms, ms); j++; }
					}
				}
			}
			for (uint32_t e = 0; e < in->nstage_extra; e++) {   /* (widen round 13) a block whose own program its backend's allocator has laid out, or (memory
			                                                  * round) that a run measured: that figure is the block's working memory on that device, in place
			                                                  * of the walk's (blk_mem()). (compiler round 8, decision 45) The laid-out figure too: it had been
			                                                  * max(the walk, the figure), and it is the layout of the plan that will be compiled; and a
			                                                  * figure is its device's: a run's measure on one device had replaced the block's on all */
				const struct pl_stage_extra *ex = &in->stage_extra[e];
				uint32_t i = M, j = M;
				if (ex->dev >= nd) continue;
				for (uint32_t k = 0; k < M && i == M; k++) if (cand[k] < c.n && (uint32_t)c.op_step[cand[k]] == ex->first) i = k;
				for (uint32_t k = i + 1; k < M && j == M; k++) if ((uint32_t)c.op_step[cand[k] - 1] == ex->last) j = k;
				if (j == M) continue;
				if (ex->at_least && !ex->measured) {   /* (a figure at the typical sizes: a lower bound, as before decision 45) */
					if (!x.xmem) x.xmem = ecalloc((size_t)nd * M * M + 1, sizeof(uint64_t));
					/* (backlog sprint) against the block's walk with the weights held for another graph counted (reused_dev): the figure is what the
					 * block's program needs, which does not know what is held. Against the walk without them, the bound took their credit back: a
					 * graph reading a Q8_0 weight another graph holds dequantised needed exactly what one reading another such weight needs, while
					 * the held copy was taken off its room, and it ran on the CPU where the other fitted (black, place_held_conversion.phpt) */
					const uint64_t walk = blk_mem(&x, (int)ex->dev, i, j), held = reused_dev[ex->dev] && walk != UINT64_MAX ? reused_dev[ex->dev][(size_t)i * M + j] : 0;
					const uint64_t rules = walk == UINT64_MAX ? walk : walk + held;
					x.xmem[((size_t)ex->dev * M + i) * M + j] = ex->bytes > rules ? ex->bytes - rules : 0;
					continue;
				}
				if (!x.xfig) { x.xfig = emalloc(((size_t)nd * M * M + 1) * sizeof(uint64_t)); for (size_t k = 0; k < (size_t)nd * M * M; k++) x.xfig[k] = UINT64_MAX; }
				x.xfig[((size_t)ex->dev * M + i) * M + j] = ex->bytes;
			}
			for (uint32_t e = 0; e < in->nstage_extra; e++) {   /* (xcap: the blocks inside a laid-out block; by steps, so also where the operations are fewer: a plan with values kept apart) */
				const struct pl_stage_extra *ex = &in->stage_extra[e];
				if (ex->dev >= nd || (ex->at_least && !ex->measured)) continue;
				if (!x.xcap) { x.xcap = emalloc(((size_t)nd * M * M + 1) * sizeof(uint64_t)); for (size_t k = 0; k < (size_t)nd * M * M; k++) x.xcap[k] = UINT64_MAX; }
				for (uint32_t i = 0; i < M; i++) {
					if (cand[i] >= c.n || (uint32_t)c.op_step[cand[i]] < ex->first) continue;
					for (uint32_t j = i + 1; j < M && (uint32_t)c.op_step[cand[j] - 1] <= ex->last; j++) {
						uint64_t *q = &x.xcap[((size_t)ex->dev * M + i) * M + j];
						if (ex->bytes < *q) *q = ex->bytes;
					}
				}
			}
			if ((in->input_home || in->out_home) && !getenv("SKEIN_PLACE_NO_HOME_COST")) {   /* (widen round 11) per device and block: moving what lives elsewhere */
				double *rt = home_results(&c, pr, nd), acc[32];
				uint32_t *seen = ecalloc(p->ninputs + 1, sizeof(uint32_t));
				x.xt = xt = ecalloc((size_t)nd * M * M + 1, sizeof(double));
				for (uint32_t i = 0; i < M; i++) {
					uint32_t j = i + 1;
					memset(acc, 0, sizeof acc);
					for (uint32_t q = cand[i]; q < c.n && j < M; q++) {
						home_visit(&c, pr, nd, rt, q, seen, i + 1, acc);
						while (j < M && cand[j] == q + 1) { for (uint32_t d = 0; d < nd; d++) x.xt[((size_t)d * M + i) * M + j] = acc[d]; j++; }
					}
				}
				efree(seen);
				if (rt) efree(rt);
			}
			x.pen = t0 * 0.03 > 20e-6 ? t0 * 0.03 : 20e-6;
			lim.usable = usable; lim.group = group; lim.group_cap = group_cap; lim.nd = nd; lim.ngroups = ngroups;
			if (in->mode != PL_PLACE_PIPELINE) {   /* one device: the cheapest of those that hold it (the gathers in place aside) */
				for (uint32_t d = 0; d < nd; d++) {
					blk tb[256];
					uint32_t nt = 0;
					double cs;

					bool bad1[33];
					for (uint32_t k = 0; k < nd; k++) u1[k] = k == d ? usable[k] : 0;
					/* (cleanup 7) its blocks together on it, now that one device may have several in a row: their weights add up */
					if (!run_dp(&x, true, u1, NULL, tb, &nt, &cs) || !chain_fits(&x, &lim, tb, nt, bad1, false, "", 0)) {
						/* (compiler round 8, decision 45) what the whole program would take on this device alone if its memory held it: the fit
						 * check lays the program out there when that is faster than the plan made (alone_s), and only then */
						u1[d] = UINT64_MAX;
						if (d < 32 && run_dp(&x, true, u1, NULL, tb, &nt, &cs)) out->alone_s[d] = cs;
						continue;
					}
					if (d < 32) out->alone_s[d] = cs;
					if (cs < best_single) { best_single = cs; memcpy(bs, tb, nt * sizeof(blk)); nbs = nt; single = true; }
				}
			}
			if (!single && in->mode == PL_PLACE_SINGLE) { efree(u1); c.in_place_on = true; fit_error(&c, devs, nd, is_output, host_take, allow, err, errlen, &out->fit_detail); goto done_dp; }
			if (in->mode != PL_PLACE_SINGLE) {
				have_mono = search(&x, true, &lim, blks_m, &nb_m, &cost_m);
				if (nd > 1) {   /* (archs round 13) the devices in the other order too: the cheapest of two chains of two blocks is as often the one that starts on the host (gpt-oss-20b: the half of the layers whose experts do not fit the GPU first, the other half and the head on the GPU) */
					dpc xr = x;
					blk br2[256];
					uint32_t nr2 = 0;
					double cr2 = INFINITY;

					xr.rev = true;
					bool found = search(&xr, true, &lim, br2, &nr2, &cr2);
					if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: the devices in the other order: %s %.6f s (%u blocks); listed order %s %.6f s\n", found ? "costs" : "none", found ? cr2 : INFINITY, nr2, have_mono ? "costs" : "none", have_mono ? cost_m : INFINITY);
					if (found && (!have_mono || cr2 < 0.9 * cost_m)) { memcpy(blks_m, br2, nr2 * sizeof(blk)); nb_m = nr2; cost_m = cr2; have_mono = true; }
				}
				have_free = nd > 1 && search(&x, false, &lim, blks_f, &nb_f, &cost_f);
			}
			blk br[256];
			uint32_t nbr = 0;
			double cost_r = INFINITY;
			bool rbad[33] = { false };
			bool have_res = in->mode != PL_PLACE_SINGLE && resident_cut(&x, in, br, &nbr) && chain_fits(&x, &lim, br, nbr, rbad, getenv("SKEIN_PLACE_DEBUG") != NULL, "resident", 0);
			if (have_res) cost_r = chain_cost(&x, br, nbr);
			if (!single && !have_mono && !have_free && !have_res) { efree(u1); c.in_place_on = true; fit_error(&c, devs, nd, is_output, host_take, allow, err, errlen, &out->fit_detail); goto done_dp; }
			{   /* the plan that uses one device, if there is one; another plan has to be at least 10% faster to replace it, and interleaving 10% faster than one pass over the devices */
				int pick = single ? 0 : have_mono ? 1 : have_free ? 2 : 3;
				double cur = single ? best_single : have_mono ? cost_m : have_free ? cost_f : cost_r;

				if (have_mono && pick == 0 && cost_m < 0.9 * cur) { pick = 1; cur = cost_m; }
				if (have_free && pick != 2 && cost_f < 0.9 * cur) { pick = 2; cur = cost_f; }
				/* (archs round 9) the split the held weights already have, when it costs no more; (tp merge) the cost model since widen round 13 prices another split of
				 * the same weights at up to a third less (5/7 layers against the held 8/4), but any other split newly places and holds weights the devices have
				 * already (a second copy of up to a device's share, the lw1 failure), which the plan's cost does not see: the held split is kept within 1.5 times */
				if (have_res && pick != 3 && cost_r <= 1.5 * cur) { pick = 3; cur = cost_r; }
				if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "placement: costs (E_typ %llu, %u ops): one device %.6f s, monotone %.6f s (%u blocks), interleaved %.6f s (%u blocks), picked %s\n", (unsigned long long)c.E_typ, c.n, single ? best_single : INFINITY, have_mono ? cost_m : INFINITY, nb_m, have_free ? cost_f : INFINITY, nb_f, pick == 0 ? "one device" : pick == 1 ? "monotone" : pick == 2 ? "interleaved" : "resident");
				if (getenv("SKEIN_PLACE_DEBUG") && getenv("SKEIN_PLACE_DEBUG")[0] == '2') {   /* the blocks of the candidates */
					for (int w = 0; w < 2; w++) {
						const blk *bb = w ? blks_f : blks_m;
						uint32_t nn = w ? nb_f : nb_m;
						if (!(w ? have_free : have_mono)) continue;
						fprintf(stderr, "placement: %s plan:", w ? "interleaved" : "monotone");
						for (uint32_t k = 0; k < nn && k < 12; k++) fprintf(stderr, " [dev %d ops %u-%u %.2f GB %.1f ms]", bb[k].dev, cand[bb[k].first], cand[bb[k].last], bb[k].dev < (int)nd ? blk_mem(&x, bb[k].dev, bb[k].first, bb[k].last) / 1e9 : 0.0, block_time(&x, bb[k].dev, bb[k].first, bb[k].last) * 1e3);
						fprintf(stderr, "%s\n", nn > 12 ? " ..." : "");
					}
				}
				if (getenv("SKEIN_PLACE_DEBUG") && have_res) fprintf(stderr, "placement: the resident cut (%u blocks) costs %.6f s, the best other plan %.6f s%s\n", nbr, cost_r, single ? best_single : have_mono ? cost_m : cost_f, pick == 3 ? ": taken" : "");
				if (pick == 0) { memcpy(blks, bs, nbs * sizeof(blk)); nb = nbs; }
				else if (pick == 1) { memcpy(blks, blks_m, nb_m * sizeof(blk)); nb = nb_m; }
				else if (pick == 2) { memcpy(blks, blks_f, nb_f * sizeof(blk)); nb = nb_f; }
				else { memcpy(blks, br, nbr * sizeof(blk)); nb = nbr; }
			}
			efree(u1);
			ok = true;
done_dp:
			if (x.xmem) efree(x.xmem);
			if (x.xfig) efree(x.xfig);
			if (x.xcap) efree(x.xcap);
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
			c.in_place_on = !host && in->in_place && in->in_place_dev && in->in_place_dev[blks[s].dev];
			c.host_stage = !host && in->host_dev && !c.in_place_on && in->host_dev[blks[s].dev];
			c.res_now = !host && in->resident ? in->resident + (size_t)blks[s].dev * p->nparams : NULL;
			c.dq_now = !host && in->dequant ? in->dequant + (size_t)blks[s].dev * p->nparams : NULL;
			for (uint32_t k = first; k < last; k++) { sacc_add(&a, &c, k, is_output, host_take); stage_of_pos[k] = (int32_t)s; }
			st[s].dev = host ? in->host : devs[blks[s].dev].dev;
			st[s].first = first; st[s].last = last; st[s].host_take = host;
			st[s].usable = host ? 0 : usable[blks[s].dev];
			st[s].workspace = host ? 0 : devs[blks[s].dev].workspace;
			st[s].weights = a.weights + a.reused; st[s].reused = a.reused; st[s].state = a.state; st[s].pstate = a.pstate; st[s].acts = sacc_guess(&a, &c, last);
			st[s].live = a.peak > c.cross_max[last] + a.outs ? a.peak : c.cross_max[last] + a.outs; st[s].largest = a.maxstep; st[s].nops = a.nops; st[s].decomp = 0; st[s].exec = a.exec; st[s].named = a.named;
			if (!host && in->decomp_peak) {   /* what its decompositions need while they run (the largest: one runs at a time) */
				uint64_t xm = 0, ms = 0;
				for (uint32_t k = first; k < last; k++) if (in->decomp_peak[(size_t)c.op_step[k] * nd + blks[s].dev] > xm) xm = in->decomp_peak[(size_t)c.op_step[k] * nd + blks[s].dev];
				for (uint32_t k = first; in->step_scratch && k < last; k++) if (in->step_scratch[(size_t)c.op_step[k] * nd + blks[s].dev] > ms) ms = in->step_scratch[(size_t)c.op_step[k] * nd + blks[s].dev];
				xm += ms;
				st[s].acts += xm;
				st[s].decomp = xm;
				if (in->own_bytes) st[s].acts += in->own_bytes[blks[s].dev];   /* (widen round 15) the backend's own tensors (its small constants): among the rules' activations */
				/* (widen round 12) the whole program on one device: at least what its backend's allocator lays it out in (ggml's gallocr, whose free
				 * blocks fragment: Float16 experts gathered on ggml-cpu took 160 MB where its values' walk peaks at 128) */
				uint64_t fig = in->graph_bytes && in->graph_bytes[blks[s].dev] ? in->graph_bytes[blks[s].dev] + ms : 0;
				bool own = first == 0 && last == c.n, laid = false;
				/* (widen round 13) a stage of part of the program: the figure the fit check had its backend's allocator give for the stage's own program
				 * (placement.cpp's stage_fit(), its scratch included), by the same rule; until it has one, the whole program's figure bounds the walk
				 * (as part_ws() in the DP) */
				for (uint32_t e = 0; e < in->nstage_extra; e++)
					if (in->stage_extra[e].dev == (uint32_t)blks[s].dev && in->stage_extra[e].first == (uint32_t)c.op_step[first] && in->stage_extra[e].last == (uint32_t)c.op_step[last - 1] && !in->stage_extra[e].measured)
						fig = in->stage_extra[e].bytes, own = true, laid = !in->stage_extra[e].at_least;
				if (fig) {   /* (its figure covers every value the lowering makes: it takes the place of the walk's, xm, not added to it) */
					const uint64_t rules = st[s].acts - xm;
					uint64_t w = fig > rules ? fig - rules : 0;
					if (!own && w > xm) w = xm;
					st[s].acts = laid ? fig : rules + w;
					st[s].laid = laid;   /* (decision 45: the stage's own program laid out as it will be compiled is its working memory; the walk only until then) */
					st[s].decomp = w;
				}
			}
			st[s].acts_guess = st[s].acts;   /* (memory round) the guess, before a run's measure takes its place */
			if (!host) for (uint32_t e = 0; e < in->nstage_extra; e++)
				if (in->stage_extra[e].measured && in->stage_extra[e].dev == (uint32_t)blks[s].dev && in->stage_extra[e].first == (uint32_t)c.op_step[first] && in->stage_extra[e].last == (uint32_t)c.op_step[last - 1]) { st[s].acts = in->stage_extra[e].bytes; st[s].measured = true; }
			st[s].cross_out = last < c.n ? c.cross_typ[last] : 0;
			st[s].time = tp[(size_t)blks[s].dev * W + last] - tp[(size_t)blks[s].dev * W + first] + (host ? 0 : pf->run_ovh);
			if (s > 0) st[s].time += hop_time(&(dpc){ .nd = nd, .pr = pr }, blks[s - 1].dev, blks[s].dev, c.cross_typ[first]);
			if (xt && !host) st[s].time += xt[((size_t)blks[s].dev * M + blks[s].first) * M + blks[s].last];
			total += st[s].time;
			if (st[s].dev && st[s].dev->kind == PL_CPU) {   /* (a host stage too: its products are a choice the report states) */
				if (!host) out->cpu_weights += a.weights;
				for (uint32_t k = first; k < last; k++) {
					if (p->steps[c.op_step[k]].op != SKOP_MATMUL) continue;
					bool gpu_could = false;   /* (0.1.0-beta2) a GPU that runs it and holds the stage's weights: the CPU was the faster choice, no warning */
					for (uint32_t d = 0; d < nd && !gpu_could; d++)
						gpu_could = devs[d].dev->kind != PL_CPU && (!in->allow || in->allow(in->allow_ctx, c.op_step[k], d)) && a.weights <= usable[d];
					if (gpu_could) out->cpu_ops_speed++; else if (!host) out->cpu_ops++;
				}
			}
		}
		sacc_free(&a);
		c.in_place_on = c.host_stage = false;
		c.res_now = NULL; c.dq_now = NULL;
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
		st[s].last_step = (uint32_t)c.op_step[st[s].last - 1];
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
	if (macts) efree(macts);
	if (mnp) efree(mnp);
	if (mem_ip) efree(mem_ip);
	for (uint32_t d = 0; d < 32; d++) { if (mem_dev[d]) efree(mem_dev[d]); if (reused_dev[d]) efree(reused_dev[d]); }
	if (mem_host) efree(mem_host);
	if (bad) efree(bad);
	if (tp) efree(tp);
	if (xt) efree(xt);
	if (host_take) efree(host_take);
	if (lookup) efree(lookup);
	efree(is_output);
	pctx_free(&c);
	return ok;
}

/* ---- values kept apart: where a value lives, chosen apart from where the main work runs ----
 *
 * The program-order stages above put each operation with its neighbours. A slower device added for its memory serves better as a store: an
 * embedding table looked up there (only the rows move), the optimizer's state and the Float32 weights updated there once per step (the
 * gradients go over, the new weights come back), while the fastest device keeps the heavy work and the memory it frees for more of it.
 *
 * Which values and which of their operations go apart is a minimum cut: every large weight or input pulls towards the store device with its
 * size times a factor below 1 (the memory it frees), every value that would then cross between the store and the rest costs its size, and
 * the operations that do the heavy work (products, attention, anything that is not a light elementwise step, a lookup, a conversion or an
 * optimizer update) stay with the rest. The operations kept apart run in two stages of their own on the store device: one before the main
 * stages (lookups, conversions of weights, which need nothing the main stages make) and one after them (updates, which feed nothing that the
 * main stages read). The main stages are then planned again without them, and the plan with them is used only when it is estimated faster
 * than the plan without (or when that does not fit at all). */

static bool light_op(int op)
{
	if (op == SKOP_ADAMW) return true;
	if (op < 0 || op >= SKOP_FIRST_NAMED) return false;
	return op != SKOP_MATMUL && op != SKOP_EXTERNAL && op != SKOP_RESULT && op != SKOP_INPUT && op != SKOP_CONSTANT && op != SKOP_SCATTER_ADD && op != SKOP_SCATTER_MAX && op != SKOP_SCATTER_MIN;
}

/* the time of the operation at position q on a device of profile pf at the typical sizes (place_main's roofline, without decompositions) */
static double op_time(const pctx *c, const pl_prof *pf, uint32_t q)
{
	const sk_program *p = c->in->p;
	const sk_step *s = &p->steps[c->op_step[q]];
	uint64_t touch = c->bytes_typ[q];
	double flops = 0, bw, tc, tm;
	int cls = 0;

	for (uint32_t j = 0; j < s->noperands; j++) {
		const sk_step *o = &p->steps[s->operands[j]];
		if (s->op == SKOP_TAKE && j == 0) continue;
		touch += o->kind == SK_STEP_PARAM ? c->param_bytes[o->index] : (o->kind == SK_STEP_INPUT || (o->kind == SK_STEP_OP && c->step_pos[s->operands[j]] >= 0)) ? step_bytes(c, o, false) : 0;
	}
	if ((s->op == SKOP_MATMUL || s->op == SKOP_CONV2D) && s->noperands >= 2) {
		const sk_step *a0 = &p->steps[s->operands[0]], *w1 = &p->steps[s->operands[1]];
		uint64_t k = s->op == SKOP_CONV2D ? (w1->ndim == 4 ? dim_size(c, w1, 1, false) * dim_size(c, w1, 2, false) * dim_size(c, w1, 3, false) : 1)
			: a0->ndim > 0 ? dim_size(c, a0, a0->ndim - 1, false) : 1, oe = s->dtype >= 0 ? c->bytes_typ[q] * 8 / (pl_dt_bits(s->dtype) ? pl_dt_bits(s->dtype) : 8) : 0;
		flops = 2.0 * (double)oe * (double)k;
		cls = s->dtype == SK_FLOAT16 || s->dtype == SK_BFLOAT16 ? 1 : (s->dtype == SK_INT8 || s->dtype == SK_UINT8) ? 2 : 0;
	}
	bw = pf->opbw[s->op] > 0 ? pf->opbw[s->op] : pf->bw;
	tc = flops > 0 && pf->tput[cls] > 0 ? flops / pf->tput[cls] : 0;
	tm = bw > 0 ? (double)touch / bw : 0;
	return (tc > tm ? tc : tm) + pf->op_lat;
}

/* a maximum flow (Dinic's, without recursion: a program has long chains) */
typedef struct { int to, next; double cap; } fl_edge;
typedef struct { fl_edge *e; int ne, ae, n; int *head, *level, *it, *q, *path; } fl_net;

static void fl_init(fl_net *f, int n)
{
	memset(f, 0, sizeof *f);
	f->n = n;
	f->head = emalloc((size_t)n * sizeof(int)); f->level = emalloc((size_t)n * sizeof(int)); f->it = emalloc((size_t)n * sizeof(int));
	f->q = emalloc((size_t)n * sizeof(int)); f->path = emalloc((size_t)n * sizeof(int));
	for (int i = 0; i < n; i++) f->head[i] = -1;
}
static void fl_free(fl_net *f) { efree(f->e); efree(f->head); efree(f->level); efree(f->it); efree(f->q); efree(f->path); }
static void fl_add(fl_net *f, int a, int b, double cap)
{
	if (cap <= 0 || a == b) return;
	if (f->ne + 2 > f->ae) { f->ae = f->ae ? f->ae * 2 : 1024; f->e = erealloc(f->e, (size_t)f->ae * sizeof(fl_edge)); }
	f->e[f->ne] = (fl_edge){ b, f->head[a], cap }; f->head[a] = f->ne++;
	f->e[f->ne] = (fl_edge){ a, f->head[b], 0 }; f->head[b] = f->ne++;
}
static bool fl_bfs(fl_net *f, int s, int t)
{
	int qh = 0, qt = 0;
	for (int i = 0; i < f->n; i++) f->level[i] = -1;
	f->level[s] = 0; f->q[qt++] = s;
	while (qh < qt) {
		int u = f->q[qh++];
		for (int k = f->head[u]; k >= 0; k = f->e[k].next) if (f->e[k].cap > 1e-9 && f->level[f->e[k].to] < 0) { f->level[f->e[k].to] = f->level[u] + 1; f->q[qt++] = f->e[k].to; }
	}
	return f->level[t] >= 0;
}
static void fl_run(fl_net *f, int s, int t)
{
	while (fl_bfs(f, s, t)) {
		int depth = 0, u = s;
		for (int i = 0; i < f->n; i++) f->it[i] = f->head[i];
		for (;;) {
			if (u == t) {   /* augment along the path by its bottleneck, then start again from the source */
				double b = INFINITY;
				for (int k = 0; k < depth; k++) if (f->e[f->path[k]].cap < b) b = f->e[f->path[k]].cap;
				for (int k = 0; k < depth; k++) { f->e[f->path[k]].cap -= b; f->e[f->path[k] ^ 1].cap += b; }
				depth = 0; u = s;
				continue;
			}
			int k = f->it[u];
			while (k >= 0 && !(f->e[k].cap > 1e-9 && f->level[f->e[k].to] == f->level[u] + 1)) k = f->e[k].next;
			f->it[u] = k;
			if (k >= 0) { f->path[depth++] = k; u = f->e[k].to; continue; }
			if (u == s) break;
			f->level[u] = -1;   /* a dead end: back one edge */
			u = f->e[f->path[--depth] ^ 1].to;
			f->it[u] = f->e[f->it[u]].next;
		}
	}
}

/* the memory the plan may use on device d of the input, and what its backend keeps there */
static uint64_t usable_of(const pl_place_in *in, uint32_t d, uint64_t *ws_out)
{
	uint64_t ws = device_reserve(in->devs[d]);
	if (ws_out) *ws_out = ws;
	return device_usable_ws(in->devs[d], in->caps ? in->caps[d] : 0, 0, ws);
}

typedef struct {
	bool *off;                 /* nsteps: the steps kept apart (operations and their results) */
	bool *res;                 /* nsteps: the PARAM and INPUT steps that live on the store device */
	bool *early;               /* nsteps: of off, the ones of the stage before the main stages */
	uint64_t mem, saved;
} apart;

/* the memory of the two stages apart ([0] before the main stages, [1] after): weights and inputs each reads (once per stage), the values it
 * gets from elsewhere and the ones it hands on or returns (state; cross_out: what it hands on), and its activations as sacc_acts() counts a
 * stage's: the values it hands on or returns once more (the backend makes them in its own memory before they are copied out, as a main
 * stage's outputs are counted), the most of its own values alive at once, and the margins (its largest value once, five times its largest of
 * a weight's size; widen round 12: each value rounded to the device's alignment). Round 63: counting its largest value alone estimated a BFloat16 model's optimizer update on the
 * CPU at 19.2 GB where it held 28.2 GB (the 9.0 GB of new weights and moments it hands on, in ggml's memory too) */
static void apart_mem(const pctx *c, const apart *a, const uint32_t *cstart, const uint32_t *clist, pl_stage two[2], bool host)
{
	/* host: the store device is a host target, which holds an input in a GPU's memory and a result going to one twice (widen round 10: sacc_add()) */
	const sk_program *p = c->in->p;
	uint8_t *counted = ecalloc(p->nsteps + 1, 1);
	uint64_t *drop = ecalloc(p->nsteps + 1, sizeof *drop);   /* bytes of the stage's own values last used by step i (of i's stage) */
	uint64_t outs[2] = { 0, 0 }, live[2] = { 0, 0 };

	memset(two, 0, 2 * sizeof *two);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];
		int k = a->early[i] ? 0 : 1;
		uint64_t bm;
		uint32_t last = i;
		bool leaves = false;
		if (!a->off[i] || s->op == SKOP_RESULT) continue;
		bm = step_bytes(c, s, true);
		two[k].nops++;
		if (bm > two[k].largest) two[k].largest = bm;
		if (bm > two[k].named && param_sized(c, s)) two[k].named = bm;
		for (uint32_t j = 0; j < s->noperands; j++) {
			int32_t o = s->operands[j];
			const sk_step *os = &p->steps[o];
			if ((counted[o] >> k & 1) || (a->off[o] && (a->early[o] ? 0 : 1) == k) || (os->kind == SK_STEP_OP && os->op == SKOP_CONSTANT)) continue;
			counted[o] |= (uint8_t)(1 << k);
			if (os->kind == SK_STEP_PARAM) two[k].weights += c->param_bytes[os->index]; else two[k].state += step_bytes(c, os, true) * (host && os->kind == SK_STEP_INPUT && c->in->input_away && c->in->input_away[os->index] ? 2 : 1);
		}
		for (uint32_t q = cstart[i]; q < cstart[i + 1]; q++) {
			uint32_t w = clist[q];
			if (p->steps[w].op == SKOP_RESULT) { uint64_t r = step_bytes(c, &p->steps[w], true); two[k].state += r + (host && c->in->out_away && c->in->out_away[w] ? r : 0); if (c->in->in_place && c->in->in_place[w]) two[k].pstate += r; outs[k] += r; two[k].cross_out += step_bytes(c, &p->steps[w], false); continue; }   /* (its results: returned, or read elsewhere) */
			if (!a->off[w] || (a->early[w] ? 0 : 1) != k) leaves = true;
			else if (w > last) last = w;
		}
		for (uint32_t q = 0; q < p->noutputs; q++) if (p->outputs[q] == (int32_t)i) leaves = true;
		if (leaves) { if (c->in->in_place && c->in->in_place[i]) two[k].pstate += bm; two[k].state += bm; outs[k] += bm; two[k].cross_out += step_bytes(c, s, false); }
		else if (last > i) { live[k] += bm; drop[last] += bm; }   /* (its own value: alive to its last use, a step of the same stage) */
		if (two[k].live < live[k]) two[k].live = live[k];
		live[k] -= drop[i];
	}
	for (int k = 0; k < 2; k++)
		two[k].acts = outs[k] + two[k].live + SK_PLACE_MARGIN_LARGEST * two[k].largest + SK_PLACE_MARGIN_PARAM_SIZED * two[k].named;
	efree(drop);
	efree(counted);
}

bool pl_place(const pl_place_in *in, pl_plan_out *out, char *err, size_t errlen)
{
	const sk_program *p = in->p;
	const uint32_t N = p->nsteps, nd = in->ndev < 32 ? in->ndev : 32;
	bool base_ok = place_main(in, out, err, errlen);
	pctx c;
	pl_prof pr[32];
	double whole[32], base_t;
	int fast = -1;
	uint32_t *cstart, *clist;
	uint64_t *vb;
	bool *cand, *heavy, *pool, *took;
	apart best = { 0 };
	pl_plan_out bo;
	int best_s = -1;
	double best_t = INFINITY;
	char ebuf[1500];

	if (in->off || in->no_apart || nd < 2 || in->pins || (in->mode != PL_PLACE_AUTO && in->mode != PL_PLACE_PIPELINE)) return base_ok;
	memset(&bo, 0, sizeof bo);
	pctx_init(&c, in);
	for (uint32_t d = 0; d < nd; d++) {
		pl_profile_for(in->devs[d], in->profile, &pr[d], NULL, NULL);
		whole[d] = pr[d].run_ovh;
		for (uint32_t q = 0; q < c.n; q++) whole[d] += op_time(&c, &pr[d], q);
		if (fast < 0 || whole[d] < whole[fast]) fast = (int)d;
	}
	base_t = base_ok ? out->time_s : INFINITY;
	if (base_ok) {   /* one device, the fastest: nothing to gain */
		int only = -2;
		for (uint32_t k = 0; k < out->n; k++) if (!out->st[k].host_take) { int d = -1; for (uint32_t e = 0; e < nd; e++) if (in->devs[e] == out->st[k].dev) d = (int)e; only = only == -2 || only == d ? d : -1; }
		if (only == fast) {
			snprintf(out->why, sizeof out->why, "everything fits on %s, the device estimated fastest for this program", in->devs[fast]->name);
			pctx_free(&c);
			return true;
		}
	}
	/* the readers of every step; the size of every value at the typical sizes */
	cstart = ecalloc(N + 2, sizeof(uint32_t));
	{
		uint32_t *fill = ecalloc(N + 1, sizeof(uint32_t));
		for (uint32_t i = 0; i < N; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) cstart[p->steps[i].operands[j] + 1]++;
		for (uint32_t i = 0; i < N; i++) cstart[i + 1] += cstart[i];
		clist = emalloc((cstart[N] + 1) * sizeof(uint32_t));
		for (uint32_t i = 0; i < N; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) { uint32_t o = (uint32_t)p->steps[i].operands[j]; clist[cstart[o] + fill[o]++] = i; }
		efree(fill);
	}
	vb = ecalloc(N + 1, sizeof(uint64_t));
	cand = ecalloc(N + 1, 1); heavy = ecalloc(N + 1, 1); pool = ecalloc(N + 1, 1); took = ecalloc(N + 1, 1);
	for (uint32_t i = 0; i < N; i++) {
		const sk_step *s = &p->steps[i];
		if (s->kind == SK_STEP_PARAM) vb[i] = c.param_bytes[s->index];
		else if (s->kind == SK_STEP_INPUT || (s->kind == SK_STEP_OP && s->op != SKOP_CONSTANT)) vb[i] = c.step_pos[i] >= 0 ? c.bytes_typ[c.step_pos[i]] : step_bytes(&c, s, false);
		if (s->kind == SK_STEP_OP && s->op == SKOP_SET_ROWS && s->noperands >= 1) pool[s->operands[0]] = true;
		if (base_ok && out->host_take && out->host_take[i]) for (uint32_t j = 0; j < s->noperands; j++) took[s->operands[j]] = true;
	}
	for (uint32_t i = 0; i < N; i++) {
		const sk_step *s = &p->steps[i];
		if ((s->kind == SK_STEP_PARAM || s->kind == SK_STEP_INPUT) && vb[i] >= (64u << 10) && !pool[i] && !took[i] && cstart[i + 1] > cstart[i]) cand[i] = true;
		if (s->kind == SK_STEP_OP && s->op != SKOP_RESULT && s->op != SKOP_CONSTANT)
			heavy[i] = !light_op(s->op) || (in->unit && in->unit[i] >= 0) || (base_ok && out->host_take && out->host_take[i]);
	}
	for (uint32_t sd = 0; sd < nd; sd++) {
		static const double lambdas[] = { 0.5, 0.95 };
		uint64_t ws_s, use_s;
		bool shared = false;
		if ((int)sd == fast) continue;
		for (uint32_t e = 0; e < nd; e++) if (e != sd && !strcmp(in->devs[e]->phys, in->devs[sd]->phys)) shared = true;
		if (shared) continue;   /* (a store on a card that another target also uses frees no memory there) */
		use_s = usable_of(in, sd, &ws_s);
		for (size_t li = 0; li < sizeof lambdas / sizeof lambdas[0]; li++) {
			const int S = 0, T = 1, NN = 2 + 3 * (int)N;
			fl_net f;
			bool *side = ecalloc(N + 1, 1), any = false, changed;
			apart a = { 0 };

			fl_init(&f, NN);
			for (uint32_t i = 0; i < N; i++) {
				const sk_step *s = &p->steps[i];
				int u = 2 + (int)i, av = 2 + (int)N + (int)i, zv = 2 + 2 * (int)N + (int)i;
				bool vals = false;
				if (cand[i]) { fl_add(&f, S, u, lambdas[li] * (double)vb[i]); any = true; }
				if (s->kind == SK_STEP_OP && s->op != SKOP_RESULT && s->op != SKOP_CONSTANT && (heavy[i] || (in->allow && !in->allow(in->allow_ctx, i, sd)))) fl_add(&f, u, T, INFINITY);
				if (s->kind == SK_STEP_OP && s->op == SKOP_RESULT) { fl_add(&f, u, 2 + s->operands[0], INFINITY); fl_add(&f, 2 + s->operands[0], u, INFINITY); }
				if (!(s->kind == SK_STEP_OP && s->op != SKOP_CONSTANT) && !cand[i]) continue;   /* (small weights and inputs: wherever they are read) */
				for (uint32_t k = cstart[i]; k < cstart[i + 1]; k++) {
					const sk_step *w = &p->steps[clist[k]];
					if (w->kind == SK_STEP_OP && w->op == SKOP_RESULT) continue;
					fl_add(&f, av, 2 + (int)clist[k], INFINITY); fl_add(&f, 2 + (int)clist[k], zv, INFINITY);
					vals = true;
				}
				if (vals) { fl_add(&f, u, av, (double)vb[i] + 1); fl_add(&f, zv, u, (double)vb[i] + 1); }
			}
			if (!any) { fl_free(&f); efree(side); break; }
			fl_run(&f, S, T);
			fl_bfs(&f, S, T);   /* the source side of the cut: what the source still reaches */
			for (uint32_t i = 0; i < N; i++) side[i] = f.level[2 + i] >= 0 && (cand[i] || (p->steps[i].kind == SK_STEP_OP && p->steps[i].op != SKOP_CONSTANT));
			fl_free(&f);
			/* only what can run before the main stages (reads nothing they make) or after them (feeds nothing they read) */
			a.early = ecalloc(N + 1, 1);
			bool *late = ecalloc(N + 1, 1);
			do {
				changed = false;
				for (uint32_t i = 0; i < N; i++) {
					const sk_step *s = &p->steps[i];
					bool e = side[i] && s->kind == SK_STEP_OP;
					for (uint32_t j = 0; e && j < s->noperands; j++) {
						const sk_step *o = &p->steps[s->operands[j]];
						if (o->kind == SK_STEP_OP && o->op != SKOP_CONSTANT && !(side[s->operands[j]] && a.early[s->operands[j]])) e = false;
					}
					a.early[i] = e;
				}
				for (uint32_t i = N; i-- > 0;) {
					bool l = side[i] && p->steps[i].kind == SK_STEP_OP;
					for (uint32_t k = cstart[i]; l && k < cstart[i + 1]; k++) if (!(side[clist[k]] && late[clist[k]])) l = false;
					late[i] = l;
				}
				for (uint32_t i = 0; i < N; i++) if (side[i] && p->steps[i].kind == SK_STEP_OP && !a.early[i] && !late[i]) { side[i] = false; changed = true; }
				for (uint32_t i = 0; i < N; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_RESULT && side[i] != side[p->steps[i].operands[0]]) { side[i] = side[i] && side[p->steps[i].operands[0]]; side[p->steps[i].operands[0]] = side[i]; changed = true; }
			} while (changed);
			efree(late);
			/* what lives there: a weight or input all of whose readers are there; the memory of both stages */
			a.off = ecalloc(N + 1, 1); a.res = ecalloc(N + 1, 1);
			for (uint32_t i = 0; i < N; i++) if (side[i] && p->steps[i].kind == SK_STEP_OP) a.off[i] = true;
			for (uint32_t i = 0; i < N; i++) {
				const sk_step *s = &p->steps[i];
				bool all = cstart[i + 1] > cstart[i];
				if (!cand[i]) continue;
				for (uint32_t k = cstart[i]; all && k < cstart[i + 1]; k++) if (!a.off[clist[k]]) all = false;
				if (all) { a.res[i] = true; a.saved += s->kind == SK_STEP_PARAM ? c.param_bytes[s->index] : step_bytes(&c, s, true); }
			}
			{
				pl_stage two[2];
				apart_mem(&c, &a, cstart, clist, two, in->host_dev && in->host_dev[sd]);
				a.mem = two[0].weights + two[0].state + two[0].acts + two[1].weights + two[1].state + two[1].acts;
			}
			efree(side);
			if (!a.saved || a.mem >= use_s) { efree(a.off); efree(a.res); efree(a.early); continue; }
			if (best.off && !memcmp(best.off, a.off, N) && best_s == (int)sd) { efree(a.off); efree(a.res); efree(a.early); continue; }
			{   /* the main stages without it, the store device's memory less what it holds */
				pl_place_in i2 = *in;
				pl_plan_out o2;
				uint64_t *caps2 = emalloc(nd * sizeof(uint64_t));
				double t;
				for (uint32_t d = 0; d < nd; d++) caps2[d] = in->caps ? in->caps[d] : 0;
				caps2[sd] = use_s - a.mem + ws_s;
				if (!caps2[sd]) caps2[sd] = 1;
				i2.caps = caps2; i2.off = a.off;
				memset(&o2, 0, sizeof o2);
				if (!place_main(&i2, &o2, ebuf, sizeof ebuf)) { efree(caps2); pl_place_free(&o2); efree(a.off); efree(a.res); efree(a.early); continue; }
				efree(caps2);
				t = o2.time_s;
				{   /* the stages apart: their operations, a run each, and what crosses (each value its own hand-over) */
					bool pre = false, post = false;
					for (uint32_t q = 0; q < c.n; q++) if (a.off[c.op_step[q]]) { t += op_time(&c, &pr[sd], q); if (a.early[c.op_step[q]]) pre = true; else post = true; }
					if ((in->input_home || in->out_home) && !getenv("SKEIN_PLACE_NO_HOME_COST")) {   /* (widen round 11) the inputs and results of the stages apart whose memory is elsewhere */
						double *rt = home_results(&c, pr, nd), acc[32] = { 0 };
						uint32_t *seen = ecalloc(p->ninputs + 1, sizeof(uint32_t));
						for (uint32_t q = 0; q < c.n; q++) if (a.off[c.op_step[q]]) home_visit(&c, pr, nd, rt, q, seen, a.early[c.op_step[q]] ? 1 : 2, acc);
						t += acc[sd];
						efree(seen);
						if (rt) efree(rt);
					}
					t += (pre ? pr[sd].run_ovh : 0) + (post ? pr[sd].run_ovh : 0);
					for (uint32_t i = 0; i < N; i++) {
						const sk_step *s = &p->steps[i];
						int other = -1;
						bool cross = false;
						if (!(s->kind == SK_STEP_OP && s->op != SKOP_CONSTANT)) continue;
						for (uint32_t k = cstart[i]; k < cstart[i + 1]; k++) {
							uint32_t w = clist[k];
							if (a.off[w] != a.off[i] && p->steps[w].op != SKOP_RESULT) {
								int32_t ms = a.off[i] ? o2.step_stage[w] : o2.step_stage[i];
								cross = true;
								if (ms >= 0 && !o2.st[ms].host_take) for (uint32_t e = 0; e < nd; e++) if (in->devs[e] == o2.st[ms].dev) other = (int)e;
							}
						}
						if (!cross) continue;
						t += pr[sd].hop_lat + (pr[sd].link > 0 ? (double)vb[i] / pr[sd].link : 0);
						if (other >= 0 && other != (int)sd) t += pr[other].hop_lat + (pr[other].link > 0 ? (double)vb[i] / pr[other].link : 0);
					}
				}
				if (t < best_t) {
					if (best.off) { efree(best.off); efree(best.res); efree(best.early); }
					pl_place_free(&bo);
					best = a; bo = o2; best_t = t; best_s = (int)sd;
				} else { pl_place_free(&o2); efree(a.off); efree(a.res); efree(a.early); }
			}
		}
	}
	if (best_s >= 0 && (!base_ok || best_t < 0.99 * base_t)) {   /* the plan with values kept apart: [before] + the main stages + [after] */
		uint32_t npre = 0, npost = 0, n;
		pl_stage *st;
		pl_resident *res;
		uint64_t moved = 0;
		double fixed = 0, tpre = 0, tpost = 0;
		uint64_t ws_s, use_s = usable_of(in, (uint32_t)best_s, &ws_s);
		for (uint32_t i = 0; i < N; i++) if (best.off[i] && p->steps[i].op != SKOP_RESULT) { if (best.early[i]) npre = 1; else npost = 1; }
		n = npre + bo.n + npost;
		st = ecalloc(n, sizeof *st);
		memcpy(st + npre, bo.st, bo.n * sizeof *st);
		for (uint32_t i = 0; i < N; i++) {
			if (bo.step_stage[i] >= 0) bo.step_stage[i] += (int32_t)npre;
			if (best.off[i]) bo.step_stage[i] = best.early[i] ? 0 : (int32_t)(npre + bo.n);
		}
		for (uint32_t i = 0; i < N; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_RESULT) bo.step_stage[i] = bo.step_stage[p->steps[i].operands[0]];
		for (uint32_t k = 0; k < npre + npost; k++) {
			pl_stage *x = &st[k == 0 && npre ? 0 : n - 1];
			bool want_early = k == 0 && npre;
			x->dev = in->devs[best_s]; x->usable = use_s; x->workspace = ws_s; x->first = UINT32_MAX;
			for (uint32_t i = 0; i < N; i++) if (best.off[i] && best.early[i] == want_early && p->steps[i].op != SKOP_RESULT) {
				if (x->first == UINT32_MAX) x->first = i;
				x->nsteps++;
			}
		}
		for (uint32_t q = 0; q < c.n; q++) {
			uint32_t i = (uint32_t)c.op_step[q];
			double tq;
			if (!best.off[i]) continue;
			tq = op_time(&c, &pr[best_s], q);
			if (best.early[i]) tpre += tq; else tpost += tq;
			if (p->steps[i].op != SKOP_TAKE) fixed += tq;
		}
		if ((in->input_home || in->out_home) && !getenv("SKEIN_PLACE_NO_HOME_COST")) {   /* (widen round 11) as in the search above, per stage */
			double *rt = home_results(&c, pr, nd), acc[32];
			uint32_t *seen = ecalloc(p->ninputs + 1, sizeof(uint32_t));
			for (int k = 0; k < 2; k++) {
				memset(acc, 0, sizeof acc);
				for (uint32_t q = 0; q < c.n; q++) if (best.off[c.op_step[q]] && best.early[c.op_step[q]] == (k == 0)) home_visit(&c, pr, nd, rt, q, seen, (uint32_t)k + 1, acc);
				if (k == 0) tpre += acc[best_s]; else tpost += acc[best_s];
			}
			efree(seen);
			if (rt) efree(rt);
		}
		if (npre) st[0].time = tpre + pr[best_s].run_ovh;
		if (npost) st[n - 1].time = tpost + pr[best_s].run_ovh;
		{   /* memory per stage: what it reads that it does not make, what it makes that leaves it, its largest value */
			pl_stage two[2];
			apart_mem(&c, &best, cstart, clist, two, in->host_dev && in->host_dev[best_s]);
			for (int k = 0; k < 2; k++) {
				pl_stage *x = k == 0 ? (npre ? &st[0] : NULL) : (npost ? &st[n - 1] : NULL);
				if (!x) continue;
				x->weights = two[k].weights; x->state = two[k].state; x->pstate = two[k].pstate; x->acts = two[k].acts; x->cross_out = two[k].cross_out; x->live = two[k].live; x->largest = two[k].largest; x->named = two[k].named; x->nops = two[k].nops;
			}
		}
		for (uint32_t i = 0; i < N; i++) {   /* the bytes between the store device and the rest */
			const sk_step *s = &p->steps[i];
			if (!(s->kind == SK_STEP_OP && s->op != SKOP_CONSTANT)) continue;
			for (uint32_t k = cstart[i]; k < cstart[i + 1]; k++) if (best.off[clist[k]] != best.off[i] && p->steps[clist[k]].op != SKOP_RESULT) { moved += vb[i]; break; }
		}
		res = ecalloc(N + 1, sizeof *res);
		out->nres = 0;
		for (uint32_t i = 0; i < N; i++) {
			const sk_step *s = &p->steps[i];
			pl_resident *r;
			bool lookup = true, conv = true, upd = false;
			if (!best.res[i]) continue;
			r = &res[out->nres++];
			r->step = (int32_t)i; r->dev = in->devs[best_s];
			r->bytes = s->kind == SK_STEP_PARAM ? c.param_bytes[s->index] : step_bytes(&c, s, true);
			for (uint32_t k = cstart[i]; k < cstart[i + 1]; k++) {
				const sk_step *w = &p->steps[clist[k]];
				if (!(w->op == SKOP_TAKE && w->operands[0] == (int32_t)i)) lookup = false;
				if (w->op != SKOP_CAST || !best.early[clist[k]]) conv = false;
				if (!best.early[clist[k]]) upd = true;
			}
			r->role = lookup ? PL_RES_LOOKUP : upd ? PL_RES_UPDATED : conv ? PL_RES_CONVERTED : PL_RES_OTHER;
		}
		{   /* the main plan's own fields, the stages apart around them */
			pl_resident *keep_res = res;
			uint32_t keep_n = out->nres;
			pl_place_free(out);
			*out = bo;
			memset(&bo, 0, sizeof bo);
			efree(out->st);
			out->st = st; out->n = n;
			out->res = keep_res; out->nres = keep_n;
			out->base_time_s = base_t;
			out->time_s = best_t;
			out->moved_per_run = moved;
			out->fixed_s = fixed;
			out->why[0] = 0;
		}
	} else if (base_ok) {
		if (best_s < 0) snprintf(out->why, sizeof out->why, "no large weight, table or state that could be kept on another device without moving more than it saves");
		else if (best_t <= 1.01 * base_t) snprintf(out->why, sizeof out->why, "keeping weights or state on %s gives the same estimate as this plan (%.4g ms per run)", in->devs[best_s]->name, base_t * 1e3);
		else snprintf(out->why, sizeof out->why, "keeping weights or state on %s was estimated slower (%.4g ms against %.4g ms per run: what would move between the devices costs more than it saves)", in->devs[best_s]->name, best_t * 1e3, base_t * 1e3);
	}
	if (best.off) { efree(best.off); efree(best.res); efree(best.early); }
	pl_place_free(&bo);
	efree(cstart); efree(clist); efree(vb); efree(cand); efree(heavy); efree(pool); efree(took);
	pctx_free(&c);
	if (!base_ok && out->n) { err[0] = 0; return true; }
	return base_ok;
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
	char b1[32], b2[32], b3[32], b4[32], b5[32], b6[32], tt[32];
	uint64_t used[32] = {0}, run[32] = {0};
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
		fmt_bytes(b5, sizeof b5, st->weights + st->pstate); fmt_bytes(b6, sizeof b6, st->state - st->pstate + st->acts);
		fmt_time(tt, sizeof tt, st->time);
		snprintf(line, sizeof line, "  stage %u: %s%s: %u operations (%s), weights %s, state %s, activations %s (stable %s, temporary %s), about %s%s%s\n", i, st->host_take ? "host, in place (only the selected rows move)" : st->dev->name, st->host_take ? "" : "", total, ops, b1, b2, b3, b5, b6, tt, i + 1 < o->n ? ", passes on " : "", i + 1 < o->n ? b4 : "");
		smart_str_appends(s, line);
		if (st->host_take) continue;
		for (k = 0; k < nd; k++) if (dv[k] == st->dev) break;
		if (k == nd) { dv[nd] = st->dev; nd++; }
		used[k] += st->weights + st->state + (st->dev->shares ? 0 : st->acts);
		if (st->dev->shares && st->acts > run[k]) run[k] = st->acts;   /* (cleanup 7: its stages' values in one buffer) */
	}
	for (uint32_t k = 0; k < nd; k++) used[k] += run[k];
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

/* the plan in plain words: where the main work runs, what lives elsewhere and what is looked up or updated there, how much moves */
void pl_place_explain(const pl_place_in *in, const pl_plan_out *o, smart_str *s)
{
	const sk_program *p = in->p;
	char b1[32], b2[32], t1[32], t2[32];
	static const char *const what[] = { "looked up once per token there (only the rows it needs move)", "updated there once per step (the gradient comes in, the new values go out)",
		"converted there once per step and sent over in the dtype the work uses", "read there" };
	uint32_t shown[4] = {0}, count[4] = {0};
	uint64_t total[4] = {0};

	{   /* the main work: the device that runs the most operations */
		pl_target *dv[32];
		uint32_t cnt[32], nd = 0, best = 0;
		for (uint32_t i = 0; i < o->n; i++) {
			uint32_t k;
			if (o->st[i].host_take) continue;
			for (k = 0; k < nd && dv[k] != o->st[i].dev; k++) {}
			if (k == nd && nd < 32) { dv[nd] = o->st[i].dev; cnt[nd] = 0; nd++; }
			if (k < nd) cnt[k] += o->st[i].nsteps;
		}
		for (uint32_t k = 1; k < nd; k++) if (cnt[k] > cnt[best]) best = k;
		fmt_time(t1, sizeof t1, o->time_s);
		if (nd) smart_str_append_printf(s, "The work runs %s%s; estimated %s per run.\n", nd == 1 ? "on " : "mostly on ", dv[best]->name, t1);
		/* (round 103) a candidate device (not host memory) that runs nothing: said, with what a stage there would cost (its measured link) */
		for (uint32_t c = 0; c < in->ndev; c++) {
			pl_target *t = in->devs[c];
			uint32_t k;
			for (k = 0; k < nd && dv[k] != t; k++) {}
			if (k < nd || t->host || t->unified || t->simulated) continue;
			pl_prof pf;
			pl_profile_for(t, in->profile, &pf, NULL, NULL);
			char l1[32];
			fmt_time(l1, sizeof l1, pf.hop_lat);
			if (pf.link > 0) smart_str_append_printf(s, "%s is a candidate and runs nothing: the devices used hold the work, and a stage there would add at least two transfers a run over its link (%.3g GB/s, %s each, measured) and a run of its own; with the estimate %s per run without it, that did not pay.\n",
				t->name, pf.link / 1e9, l1, t1);
			else smart_str_append_printf(s, "%s is a candidate and runs nothing: the devices used hold the work, and a stage there did not pay (the estimate is %s per run without it).\n", t->name, t1);
		}
	}
	{   /* tables looked up in place in host memory: the ones only looked up in by the rule (round 67), others because no GPU holds every weight */
		bool *lk = ecalloc(p->nsteps + 1, 1);
		if (in->params) pl_lookup_only(p, in->params, false, lk);
		for (uint32_t i = 0; o->host_take && i < p->nsteps; i++) {
			const sk_step *t = &p->steps[i];
			if (!o->host_take[i] || t->noperands < 1 || p->steps[t->operands[0]].kind != SK_STEP_PARAM) continue;
			fmt_bytes(b1, sizeof b1, in->params ? tensor_bytes(in->params[p->steps[t->operands[0]].index]) : 0);
			if (lk[i]) smart_str_append_printf(s, "A table only looked up in (%s) stays in host memory and is looked up there: only the rows each run reads go to the device (the graph uses the table for nothing else).\n", b1);
			else smart_str_append_printf(s, "A table (%s) stays in host memory and is looked up there, once per token: no GPU holds every weight, and only the rows it needs move.\n", b1);
		}
		efree(lk);
	}
	for (uint32_t r = 0; r < o->nres; r++) { count[o->res[r].role]++; total[o->res[r].role] += o->res[r].bytes; }
	for (uint32_t r = 0; r < o->nres; r++) {
		const pl_resident *x = &o->res[r];
		const sk_step *st = &p->steps[x->step];
		char name[160];
		static const char *const kind[] = { "An embedding table", "Training state", "A weight", "A value" };
		if (st->kind == SK_STEP_INPUT && in->input_names && in->input_names[st->index]) snprintf(name, sizeof name, "%s '%s'", kind[x->role], in->input_names[st->index]);
		else snprintf(name, sizeof name, "%s", kind[x->role]);
		fmt_bytes(b1, sizeof b1, x->bytes);
		if (shown[x->role] < 4) {
			smart_str_append_printf(s, "%s on %s: %s, %s.\n", name, x->dev->name, b1, what[x->role]);
		} else if (shown[x->role] == 4) {
			fmt_bytes(b2, sizeof b2, total[x->role]);
			smart_str_append_printf(s, "... and %u more of the same kind (%s for all %u together).\n", count[x->role] - 4, b2, count[x->role]);
		}
		shown[x->role]++;
	}
	if (o->nres) {
		fmt_bytes(b1, sizeof b1, o->moved_per_run);
		fmt_time(t1, sizeof t1, o->fixed_s);
		fmt_time(t2, sizeof t2, o->base_time_s);
		smart_str_append_printf(s, "These live on %s to leave memory for the main work; %s moves between the devices per run", o->res[0].dev->name, b1);
		if (o->fixed_s > 0) smart_str_append_printf(s, ", and the work done there once per step takes about %s", t1);
		smart_str_appends(s, ".\n");
		if (o->base_time_s == INFINITY) smart_str_appends(s, "Without keeping them there, the program does not fit the devices.\n");
		else smart_str_append_printf(s, "Without keeping them there, the estimate is %s per run.\n", t2);
	} else if (o->why[0]) smart_str_append_printf(s, "Nothing is kept on another device: %s.\n", o->why);
	for (uint32_t d = 0; d < in->ndev; d++) if (in->devs[d]->plan_extra) {   /* the estimate was short (make_placement measured the compiled stages) */
		fmt_bytes(b1, sizeof b1, in->devs[d]->plan_extra);
		smart_str_append_printf(s, "The compiled work on %s needs %s more than estimated; the plan keeps that much free there.\n", in->devs[d]->name, b1);
	}
	if (o->cpu_ops_speed)   /* (0.1.0-beta2) a choice, not a warning */
		smart_str_append_printf(s, "%u matrix multiplications run on the CPU although a GPU could run them: the plan estimated the CPU faster for them (small products, where moving the values to a GPU costs more).\n", o->cpu_ops_speed);
}

