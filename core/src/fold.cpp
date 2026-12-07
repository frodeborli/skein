// SPDX-License-Identifier: MIT OR Apache-2.0
/* (ternary round 5) Parameter and constant folding.
 *
 * A part of a program whose values come only from read-only captured tensors (weights) and constants (CONSTANT, FULL, ARANGE) is the same at
 * every run. bound_folded() computes each such part once and puts its value in the program as a captured tensor of its own, a derived weight:
 * placement, compile and run then see an ordinary weight (the memory estimate counts it as one, a backend uploads it once), and the part no
 * longer runs at every step (an index table made by arange, a weight reordered by a take: Qwen3.5's tiled value heads).
 *
 * What folds: the largest such part below a step that reads a value of the run (an input), when it has a real operation (not only reshapes,
 * permutations, broadcasts, slices and casts of a weight, which the backends read as they are: a block-quantised weight under a cast is what
 * a product reads), reads a weight or makes a table (FULL, ARANGE), and its result is no larger than the weights it reads (or 1 MiB for a table
 * made from nothing). Else the largest parts below it that are. Products (MATMUL) and the named operations stay: their precision is the
 * policy's and the device's. A captured tensor that may change between runs (writable) or that is not in host memory is not a constant here.
 *
 * Where it is computed: on the host, by the reference backend (the definition of every operation), one part at a time, from the weights as
 * they are mapped. That is deterministic (the same bits on every machine: a skein-node computes the same value from its own copy of the file)
 * and needs no device memory beyond the result; the parts are copies and index arithmetic, where the host is not slower than an upload of
 * the inputs would be (runs/ternary/round5.md has the measurements). A value is computed once per process for the same part and the same
 * weights (the key: the part's structure, its constants and the identity of the tensors it reads), however many graphs hold it.
 *
 * A folded tensor keeps its recipe (sk_fold_recipe): the part's program over the original weights. A skein-node gets the recipe instead of
 * the bytes and computes the tensor from its own files (sk_program_evaluate): nothing derived crosses the link, no cache files are needed.
 *
 * SKEIN_NO_FOLD=1 turns folding off. */
#include "core.h"
#include "graph.h"
#include "dtype.h"
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>

namespace sk {

namespace {

struct Folded {
	DLManagedTensorVersioned *t = nullptr;   /* the value (owned) */
	std::unique_ptr<Bound> recipe;           /* the part it was computed from (its program's params, paths, offsets and scalars set) */
	std::vector<sk_scalar> scalars;
	std::string key;
	~Folded();
};

std::mutex fold_mu;
std::unordered_map<std::string, std::weak_ptr<Folded>> by_key;
std::unordered_map<const void *, Folded *> by_data;
std::atomic<uint64_t> evaluations{0}, evaluated_bytes{0};

Folded::~Folded()
{
	{
		std::lock_guard<std::mutex> l(fold_mu);
		auto it = by_key.find(key);
		if (it != by_key.end() && it->second.expired()) by_key.erase(it);
		auto d = by_data.find(t ? t->dl_tensor.data : nullptr);
		if (d != by_data.end() && d->second == this) by_data.erase(d);
	}
	if (t && t->deleter) t->deleter(t);
}

bool no_fold() { static const bool off = getenv("SKEIN_NO_FOLD") && strcmp(getenv("SKEIN_NO_FOLD"), "0"); return off; }
bool fold_debug() { static const bool on = getenv("SKEIN_FOLD_DEBUG") != nullptr; return on; }

bool trivial(int op)   /* what a backend reads a weight through as it is */
{
	switch (op) {
	case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_CAST: case SKOP_BITCAST: case SKOP_CONTIGUOUS:
	case SKOP_DIM: case SKOP_SHAPE_OF: case SKOP_CONSTANT:
		return true;
	}
	return false;
}

bool foldable_op(int op)
{
	return op < SKOP_FIRST_NAMED && op != SKOP_EXTERNAL && op != SKOP_RESULT && op != SKOP_INPUT && op != SKOP_MATMUL;
}

uint64_t step_bytes(const sk_step &s)
{
	int64_t n = 1;
	for (int a = 0; a < s.ndim; a++) n *= s.dims[a];
	return s.dtype >= 0 ? bytes_of(s.dtype, n) : 0;
}

void identity(std::string &k, const DLManagedTensorVersioned *m)
{
	const DLTensor &t = m->dl_tensor;
	uintptr_t p = (uintptr_t)t.data;
	k.append((const char *)&p, sizeof p);
	k.append((const char *)&t.byte_offset, sizeof t.byte_offset);
	k.append((const char *)&t.dtype, sizeof t.dtype);
	k.append((const char *)&t.ndim, sizeof t.ndim);
	if (t.ndim > 0) {
		k.append((const char *)t.shape, sizeof(int64_t) * t.ndim);
		if (t.strides) k.append((const char *)t.strides, sizeof(int64_t) * t.ndim);
	}
}

uint64_t tbytes(const DLManagedTensorVersioned *m)
{
	Type t;
	if (!m || !type_of_tensor(m, &t) || t.dtype < 0) return 0;
	int64_t n = 1;
	for (int a = 0; a < t.ndim; a++) n *= t.dims[a];
	return bytes_of(t.dtype, n);
}

void folded_release(void *p) { delete (std::shared_ptr<Folded> *)p; }

/* the part's value on the host (the reference backend); NULL after fail() */
DLManagedTensorVersioned *evaluate(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_scalar *scalars)
{
	void *plan = nullptr;
	if (p->noutputs != 1) { fail(SK_E_INVALID_ARGUMENT, "A folded part has one result (this program has %u)", p->noutputs); return nullptr; }
	if (reference_backend.compile(nullptr, p, nullptr, 0, &plan) != SK_OK) return nullptr;
	DLManagedTensorVersioned *out[1] = { nullptr };
	sk_status st = reference_backend.run(nullptr, plan, params, nullptr, scalars, out);
	reference_backend.free_plan(nullptr, plan);
	if (st != SK_OK) { if (out[0] && out[0]->deleter) out[0]->deleter(out[0]); return nullptr; }
	out[0]->flags |= DLPACK_FLAG_BITMASK_READ_ONLY;   /* (a weight: a backend may bake it into its plan) */
	evaluations++;
	evaluated_bytes += tbytes(out[0]);
	return out[0];
}

/* the folded value of the part whose root is x (a part of b's program), shared by every graph that folds the same part of the same weights;
 * nullptr when it cannot be computed (the part then stays in the program) */
std::shared_ptr<Folded> fold_part(sk_expr *x)
{
	std::unique_ptr<Bound> rb(bound_build({ x }, {}));
	if (!rb) { clear_error(); return nullptr; }
	std::string key = rb->key;
	key.push_back(0);
	for (const DLManagedTensorVersioned *t : rb->prog->params) identity(key, t);
	key.push_back(0);
	key.append((const char *)rb->scalars.data(), rb->scalars.size() * sizeof(sk_scalar));
	{
		std::lock_guard<std::mutex> l(fold_mu);
		auto it = by_key.find(key);
		if (it != by_key.end()) if (std::shared_ptr<Folded> f = it->second.lock()) return f;
	}
	auto t0 = std::chrono::steady_clock::now();
	Prog &rp = *rb->prog;
	DLManagedTensorVersioned *v = evaluate(&rp.p, rp.params.data(), rb->scalars.data());
	if (!v) {
		if (fold_debug()) fprintf(stderr, "fold: a part of %u steps is not folded: %s\n", rp.p.nsteps, last_error() && last_error()->message ? last_error()->message : "?");
		clear_error();
		return nullptr;
	}
	auto f = std::make_shared<Folded>();
	f->t = v;
	f->key = key;
	f->scalars = rb->scalars;
	rp.p.params = rp.params.data();   /* (the recipe: complete, as a skein-node reads it) */
	rp.p.param_paths = rp.param_paths.data();
	rp.p.param_offsets = rp.param_offsets.data();
	rp.p.scalar_values = f->scalars.data();
	f->recipe = std::move(rb);
	if (fold_debug()) {
		char sh[96];
		shape_fmt(sh, sizeof sh, v->dl_tensor.shape, v->dl_tensor.ndim);
		fprintf(stderr, "fold: %s of %u steps (%u weights) computed once: %s, %.2f MB, %.1f ms\n", x->op < SKOP_COUNT ? op_names[x->op] : "?", rp.p.nsteps, rp.p.nparams, sh,
			tbytes(v) / 1e6, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
	}
	std::lock_guard<std::mutex> l(fold_mu);
	auto it = by_key.find(key);
	if (it != by_key.end()) if (std::shared_ptr<Folded> g = it->second.lock()) return g;   /* (made by another thread meanwhile) */
	by_key[key] = f;
	by_data[v->dl_tensor.data] = f.get();
	return f;
}

} // namespace

uint64_t fold_evaluations() { return evaluations.load(); }

Bound *folded_of(Bound *b)
{
	auto it = b->expanded.find("\x01fold");
	return it != b->expanded.end() && it->second ? it->second.get() : b;
}

const sk_program *fold_recipe_of(const DLManagedTensorVersioned *t)
{
	if (!t) return nullptr;
	std::lock_guard<std::mutex> l(fold_mu);
	auto it = by_data.find(t->dl_tensor.data);
	return it == by_data.end() ? nullptr : &it->second->recipe->prog->p;
}

Bound *bound_folded(sk_context *ctx, Bound *b)
{
	if (no_fold()) return b;
	auto have = b->expanded.find("\x01fold");
	if (have != b->expanded.end()) return have->second ? have->second.get() : b;
	const Prog &P = *b->prog;
	const uint32_t n = (uint32_t)P.steps.size();
	std::vector<char> cst(n, 0), real(n, 0), leaf(n, 0), used_live(n, 0), out(n, 0);
	for (int32_t o : P.outs) if (o >= 0 && (uint32_t)o < n) out[o] = 1;
	for (uint32_t i = 0; i < n; i++) {
		const sk_step &s = P.steps[i];
		bool known = s.dtype >= 0 && s.ndim >= 0;
		for (int a = 0; known && a < s.ndim; a++) if (s.dims[a] < 0) known = false;
		if (s.kind == SK_STEP_PARAM) {
			const DLManagedTensorVersioned *t = P.params[s.index];
			cst[i] = known && t && (t->flags & DLPACK_FLAG_BITMASK_READ_ONLY) && device_is_host(t->dl_tensor.device);
			leaf[i] = cst[i];
		} else if (s.kind == SK_STEP_OP && s.op == SKOP_CONSTANT) {
			cst[i] = 1;
		} else if (s.kind == SK_STEP_OP && foldable_op(s.op) && known && i < P.step_expr.size() && P.step_expr[i]) {
			bool all = true;
			for (uint32_t j = 0; j < s.noperands && all; j++) all = cst[s.operands[j]];
			cst[i] = all;
			if (all) {
				real[i] = !trivial(s.op);
				leaf[i] = s.op == SKOP_FULL || s.op == SKOP_ARANGE;
				for (uint32_t j = 0; j < s.noperands; j++) { real[i] |= real[s.operands[j]]; leaf[i] |= leaf[s.operands[j]]; }
			}
		}
		if (s.kind == SK_STEP_OP && !cst[i]) for (uint32_t j = 0; j < s.noperands; j++) used_live[s.operands[j]] = 1;
	}
	/* the weights a part reads, each once */
	auto in_bytes = [&](uint32_t r) {
		std::vector<char> seen(n, 0);
		std::vector<uint32_t> st{ r };
		uint64_t sum = 0;
		seen[r] = 1;
		while (!st.empty()) {
			uint32_t i = st.back(); st.pop_back();
			const sk_step &s = P.steps[i];
			if (s.kind == SK_STEP_PARAM) { sum += tbytes(P.params[s.index]); continue; }
			for (uint32_t j = 0; j < s.noperands; j++) if (!seen[s.operands[j]]) { seen[s.operands[j]] = 1; st.push_back((uint32_t)s.operands[j]); }
		}
		return sum;
	};
	std::vector<char> tried(n, 0);
	std::vector<uint32_t> roots;
	std::function<void(uint32_t)> choose = [&](uint32_t i) {
		if (tried[i]) return;
		tried[i] = 1;
		const sk_step &s = P.steps[i];
		if (s.kind != SK_STEP_OP || s.op == SKOP_CONSTANT || !cst[i]) return;
		if (real[i] && leaf[i] && step_bytes(s) <= std::max(in_bytes(i), (uint64_t)1 << 20)) { roots.push_back(i); return; }
		for (uint32_t j = 0; j < s.noperands; j++) choose((uint32_t)s.operands[j]);
	};
	for (uint32_t i = 0; i < n; i++) if (cst[i] && used_live[i] && !out[i]) choose(i);
	if (roots.empty()) { b->expanded["\x01fold"].reset(); return b; }
	std::map<const sk_expr *, sk_expr *> rep;
	std::vector<sk_expr *> made;
	for (uint32_t r : roots) {
		sk_expr *x = P.step_expr[r];
		std::shared_ptr<Folded> f = fold_part(x);
		if (!f) continue;
		DLManagedTensorVersioned *v = view_of(f->t, folded_release, new std::shared_ptr<Folded>(f));
		sk_expr *e = tensor_new(ctx, v);
		if (!e) { v->deleter(v); clear_error(); continue; }
		rep[x] = e;
		made.push_back(e);
	}
	Bound *nb = nullptr;
	if (!rep.empty()) {
		std::vector<sk_expr *> res;
		if (substitute(ctx, nullptr, 0, b->roots, res, nullptr, nullptr, &rep)) nb = bound_build(res, P.ranges);
		for (sk_expr *r : res) release(r);
		if (!nb) clear_error();
	}
	for (sk_expr *e : made) release(e);
	if (!nb) { b->expanded["\x01fold"].reset(); return b; }
	nb->decomposed = b->decomposed;
	nb->expanded["\x01fold"].reset();   /* (folded: nothing more, until a decomposition makes new parts) */
	b->expanded["\x01fold"].reset(nb);
	return nb;
}

} // namespace sk

using namespace sk;

extern "C" SK_API const sk_program *sk_fold_recipe(const DLManagedTensorVersioned *t) { return fold_recipe_of(t); }

extern "C" SK_API sk_status sk_program_evaluate(const sk_program *p, const DLManagedTensorVersioned *const *params, DLManagedTensorVersioned **out)
{
	if (!p || !out || (p->nparams && !params)) return fail(SK_E_INVALID_ARGUMENT, "sk_program_evaluate(): NULL argument");
	clear_error();
	std::vector<sk_scalar> sc(p->scalar_values ? p->scalar_values : nullptr, p->scalar_values ? p->scalar_values + p->nscalars : nullptr);
	if (!p->scalar_values && p->nscalars) return fail(SK_E_INVALID_ARGUMENT, "sk_program_evaluate(): a program of %u constants without their values", p->nscalars);
	if (p->ninputs) return fail(SK_E_INVALID_ARGUMENT, "sk_program_evaluate(): a program with inputs (a folded part has none)");
	*out = evaluate(p, params, sc.data());
	return *out ? SK_OK : last_status();
}
