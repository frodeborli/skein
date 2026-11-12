/* Running: jobs, their completion channel (an eventfd on Linux, a pipe elsewhere), synchronous and asynchronous runs, results.
 *
 * A job's channel and atomic done flag are the only things a backend thread touches (through sk_host_api.complete); results,
 * copies into destinations and every release happen on the thread that polls, waits for or releases the job. */
#include "graph.h"
#include <cerrno>
#include <chrono>
#include <algorithm>
#include <unordered_map>
#include <string_view>
#include <cstdio>
#include <set>
#include <deque>
#include <map>
#include <mutex>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <unistd.h>
#include <pthread.h>
#ifdef __linux__
#include <sys/eventfd.h>
#endif

using namespace sk;

struct sk_completion { sk_job *job; };

struct sk_job {
	sk_context *ctx = nullptr;
	sk_graph *graph = nullptr;         /* held: it owns the bound program the job runs */
	sk_completion done_c{ this };
	std::atomic<int> done{0};
	int rfd = -1, wfd = -1;
	bool one_fd = false;
	pid_t pid = 0;
	bool async = false, finished = false, cancelled = false;
	sk_job_state state = SK_JOB_RUNNING;
	sk_status status = SK_OK;          /* written by the completing thread before `done` */
	std::string message;
	std::string err_msg, err_detail;
	sk_error err{ SK_OK, "", nullptr, nullptr, 0, nullptr };
	RunPrep rp;
	std::vector<DLManagedTensorVersioned *> into;   /* per requested output, or empty */
	std::vector<DLManagedTensorVersioned *> dst;    /* per program output */
	std::vector<DLManagedTensorVersioned *> outs;   /* per program output: what the backend returned */
	std::vector<DLManagedTensorVersioned *> results;   /* per requested output, handed over by sk_job_results */
	bool results_taken = false;
	std::string backend;
	/* dynamic batching */
	std::shared_ptr<sk::Batcher> bat;  /* a run that holds the graph's device (its end lets the waiting calls go), or a call that waits */
	bool queued = false;               /* a call that waits to run with others (its results come from `parent`) */
	bool owes = false;                 /* a call of a run of a batcher whose results its caller has not taken yet (Batcher::owed) */
	std::vector<uint32_t> req;
	std::vector<std::string> bnames;   /* its bindings (the tensors are the caller's, borrowed until the job ends) */
	std::vector<sk_binding> binds;
	std::vector<int> bix;              /* per input of the graph: its place in binds, or -1 (made once: a launch looks up every input of every call) */
	int64_t rows = 0;
	int64_t tokens = 0;                /* rows times the sizes of its batched inputs' other symbolic dimensions (max_batch_tokens) */
	sk_job *parent = nullptr;          /* the coalesced run this call is part of */
	size_t member = 0;                 /* its place in it */
	std::vector<sk_job *> members;     /* a coalesced run: its calls */
	size_t live = 0;                   /* a coalesced run: the calls that have not taken their results yet */
	/* a call of more rows than max_batch: run in parts (start, rows) one after another, then its results concatenated */
	std::vector<std::pair<int64_t, int64_t>> parts;
	size_t part_next = 0;
	std::vector<DLManagedTensorVersioned *> part_results;   /* per part, per requested output */
};

namespace sk {

struct Batcher {
	std::recursive_mutex mu;
	bool busy = false;                 /* a run of the graph is on the device */
	std::deque<sk_job *> q;            /* the calls waiting, first come first */
	std::map<std::string, sk_graph *> graphs;   /* per composition (outputs, rows per call): the graph that runs the calls as one (held) */
	int64_t max_rows = 8;              /* rows per run (policy max_batch) */
	int64_t max_tokens = 0;            /* tokens per run (policy max_batch_tokens; 0: no cap) */
	uint64_t runs = 0, calls = 0;      /* coalesced runs and the calls they ran (stats) */
	int64_t owed = 0;                  /* calls of runs whose callers have not taken their results: no run starts until they have (a caller that takes
	                                    * its results goes on to its next call, which then runs with the waiting ones; else they leapfrog one at a time) */
	~Batcher() { for (auto &e : graphs) sk_graph_release(e.second); }
};

}

/* sk_run's job of a coalesced run: its batcher and calls (set before the backend can finish it) */
static thread_local std::shared_ptr<Batcher> *tl_bat = nullptr;
static thread_local std::vector<sk_job *> *tl_members = nullptr;


/* ---- channels ---- */

static bool chan_open(sk_job *j)
{
#ifdef __linux__
	int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	if (fd < 0) return false;
	j->rfd = j->wfd = fd;
	j->one_fd = true;
	return true;
#else
	int p[2];
	if (pipe(p) != 0) return false;
	for (int i = 0; i < 2; i++) { fcntl(p[i], F_SETFL, fcntl(p[i], F_GETFL) | O_NONBLOCK); fcntl(p[i], F_SETFD, FD_CLOEXEC); }
	j->rfd = p[0]; j->wfd = p[1];
	return true;
#endif
}

static void chan_signal(sk_job *j)
{
	ssize_t r;
	if (j->one_fd) { uint64_t one = 1; r = write(j->wfd, &one, sizeof one); }
	else { char c = 'x'; r = write(j->wfd, &c, 1); }
	(void)r;
}

static void chan_drain(sk_job *j)
{
	uint8_t buf[64];
	while (read(j->rfd, buf, j->one_fd ? 8 : sizeof buf) > 0) {}
}

static bool chan_wait(sk_job *j, int64_t timeout_ns)
{
	struct pollfd p = { j->rfd, POLLIN, 0 };
	int ms = timeout_ns < 0 ? -1 : (int)(timeout_ns / 1000000);
	int r;

	while ((r = poll(&p, 1, ms)) < 0 && errno == EINTR) {}
	return r > 0;
}

/* getpid() is a system call: the pid is kept and renewed in a forked child */
static pid_t cur_pid;
static std::once_flag pid_once;
static void pid_refresh() { cur_pid = getpid(); }
static pid_t my_pid()
{
	std::call_once(pid_once, [] { cur_pid = getpid(); pthread_atfork(nullptr, nullptr, pid_refresh); });
	return cur_pid;
}

static inline bool job_done(const sk_job *j) { return j->done.load(std::memory_order_acquire) != 0; }

/* j's caller has its results (or gave up the call): when no call is owed any more, the waiting calls go */
static void owe_paid(sk_job *j)
{
	if (!j->owes) return;
	std::lock_guard<std::recursive_mutex> g(j->bat->mu);
	j->owes = false;
	if (--j->bat->owed == 0) for (sk_job *q : j->bat->q) chan_signal(q);
}

static void job_complete(sk_completion *c, sk_status status, const char *message)
{
	sk_job *j = c->job;

	j->status = status;
	if (status != SK_OK) j->message = message ? message : "";
	chan_signal(j);
	if (j->bat) {   /* the device is free: the waiting calls go (their waiters run the next batch), a coalesced run's calls take their results */
		/* done before the signals: a call woken earlier drains its channel, sees the run not done and waits again, and no signal would come (a hang
		 * under load). Under the lock, so its calls (member_pump(), which holds it) neither take the results nor release this job before the signals;
		 * the Batcher held here, for the unlock after this job may be gone */
		std::shared_ptr<Batcher> b = j->bat;
		std::vector<sk_job *> ms = j->members;
		std::lock_guard<std::recursive_mutex> g(b->mu);
		b->busy = false;
		j->done.store(1, std::memory_order_release);   /* the job may be released from here on */
		for (sk_job *m : ms) if (m) chan_signal(m);
		for (sk_job *q : b->q) chan_signal(q);
		return;
	}
	j->done.store(1, std::memory_order_release);   /* the job may be released from here on */
}

namespace sk {

void complete_from_host(sk_completion *c, sk_status status, const char *message) { job_complete(c, status, message); }

}

/* ---- results ---- */

static void noop_release(void *) {}
static void leaf_release(void *p) { release((sk_expr *)p); }

/* on the polling thread, after the backend's work: copies into destinations, the results per requested output */
static sk_status job_finish(sk_job *j)
{
	Bound *b = j->rp.b;
	uint32_t nc = j->rp.c->prog->p.noutputs;
	char what[200];

	if (!j->into.empty()) {
		for (size_t i = 0; i < b->amap.size(); i++) {
			const Alias &al = b->amap[i];
			const DLManagedTensorVersioned *src;

			snprintf(what, sizeof what, "output '%s'", i < j->rp.names.size() ? j->rp.names[i] : "result");
			if (al.kind == ALIAS_COMPUTED) {
				if (j->into[i] == j->dst[al.idx]) continue;
				src = j->dst[al.idx] ? j->dst[al.idx] : j->outs[al.idx];
			} else src = al.kind == ALIAS_INPUT ? j->rp.ins[al.idx] : j->rp.params[al.idx];
			if (src != j->into[i] && copy_any(j->ctx, j->into[i], src, what) != SK_OK) return last_status();
		}
		return SK_OK;
	}
	{
		bool simple = b->amap.size() == nc;   /* the common case: every requested output computed, once */
		for (size_t i = 0; simple && i < b->amap.size(); i++) if (b->amap[i].kind != ALIAS_COMPUTED || b->amap[i].idx != (int32_t)i) simple = false;
		if (simple) {
			for (uint32_t k = 0; k < nc; k++) { j->results.push_back(j->outs[k]); j->outs[k] = nullptr; }
			return SK_OK;
		}
	}
	{
		std::vector<int> uses(nc, 0);
		std::vector<std::vector<DLManagedTensorVersioned *>> views(nc);

		for (const Alias &al : b->amap) if (al.kind == ALIAS_COMPUTED) uses[al.idx]++;
		for (uint32_t k = 0; k < nc; k++) {
			if (uses[k]) shared_view(j->outs[k], uses[k], views[k]);
			else if (j->outs[k] && j->outs[k]->deleter) j->outs[k]->deleter(j->outs[k]);
			j->outs[k] = nullptr;
		}
		std::vector<size_t> next(nc, 0);
		for (const Alias &al : b->amap) {
			if (al.kind == ALIAS_COMPUTED) j->results.push_back(views[al.idx][next[al.idx]++]);
			else if (al.kind == ALIAS_INPUT) j->results.push_back(view_of(j->rp.ins[al.idx], noop_release, nullptr));
			else j->results.push_back(view_of(j->rp.params[al.idx], leaf_release, retain(b->params[al.idx])));
		}
	}
	return SK_OK;
}

static void set_failed(sk_job *j, sk_status st, const char *msg, const char *detail = nullptr)
{
	j->state = st == SK_E_CANCELLED ? SK_JOB_CANCELLED : SK_JOB_FAILED;
	j->status = st;
	j->err_msg = msg ? msg : "";
	j->err.status = st;
	j->err.message = j->err_msg.c_str();
	j->err_detail = detail ? detail : "";
	j->err.detail = detail ? j->err_detail.c_str() : nullptr;
}

/* the polling thread sees the end of an asynchronous run */
static void job_collect(sk_job *j)
{
	if (j->finished) return;
	j->finished = true;
	if (j->status == SK_E_UNSUPPORTED) {   /* the backend asks for this run to be made synchronously (it words errors there, or hands it to the reference) */
		bool wrote = false;
		sk_status st;

		for (auto &o : j->outs) o = nullptr;
		st = run_sync(j->rp, j->into.empty() ? nullptr : j->dst.data(), j->outs.data(), &wrote);
		if (st != SK_OK) { set_failed(j, st, last_error()->message, last_error()->detail); return; }
		if (!wrote) for (auto &d : j->dst) d = nullptr;
		for (size_t k = 0; k < j->outs.size(); k++) if (j->outs[k] && j->outs[k] == j->dst[k]) j->outs[k] = nullptr;
		if (job_finish(j) != SK_OK) { set_failed(j, last_status(), last_error()->message, last_error()->detail); return; }
		j->state = SK_JOB_DONE;
		return;
	}
	if (j->status != SK_OK) {
		for (auto &o : j->outs) o = nullptr;   /* the backend released what it made */
		set_failed(j, j->status, j->message.c_str());
		return;
	}
	if (job_finish(j) != SK_OK) { set_failed(j, last_status(), last_error()->message, last_error()->detail); return; }
	j->state = SK_JOB_DONE;
}

static void report(const sk_job *j)
{
	if (j->state == SK_JOB_FAILED || j->state == SK_JOB_CANCELLED) fail_detail(j->err.status, j->err.message, j->err.detail);
}

/* ---- the job registry of a context ---- */

static void register_job(sk_context *ctx, sk_job *j)
{
	if (!ctx->jobs) {
		std::lock_guard<std::mutex> g(ctx->mu);
		if (!ctx->jobs) ctx->jobs = new JobList;
	}
	std::lock_guard<std::mutex> g(ctx->jobs->mu);
	ctx->jobs->jobs.insert(j);
}

static void job_free(sk_job *j)
{
	for (DLManagedTensorVersioned *o : j->outs) if (o && o->deleter) o->deleter(o);
	if (!j->results_taken) for (DLManagedTensorVersioned *r : j->results) if (r && r->deleter) r->deleter(r);
	if (j->rfd >= 0) close(j->rfd);
	if (!j->one_fd && j->wfd >= 0) close(j->wfd);
	if (j->async && j->ctx && j->ctx->jobs) {
		std::lock_guard<std::mutex> g(j->ctx->jobs->mu);
		j->ctx->jobs->jobs.erase(j);
	}
	sk_context *ctx = j->ctx;
	sk_graph *g = j->graph;
	delete j;
	sk_graph_release(g);
	sk_context_release(ctx);
}

static void member_pump(sk_job *j);

static void job_wait_done(sk_job *j)
{
	while (!job_done(j)) {
		if (j->queued) { member_pump(j); if (job_done(j)) break; }
		chan_wait(j, -1);
		if (!job_done(j)) sched_yield();   /* readable: the flag follows the write by a few instructions */
	}
}

static void job_cancel(sk_job *j)
{
	if (j->async && !job_done(j) && !j->cancelled && j->rp.c->be->b.cancel && j->pid == my_pid()) {
		j->cancelled = true;
		j->rp.c->be->b.cancel(j->rp.c->be->b.state, j->rp.c->plan, &j->done_c);
	}
}

namespace sk {

void jobs_quiesce(sk_context *ctx)
{
	std::vector<sk_job *> v;

	if (ctx->jobs) {
		std::lock_guard<std::mutex> g(ctx->jobs->mu);
		v.assign(ctx->jobs->jobs.begin(), ctx->jobs->jobs.end());
	}
	for (sk_job *j : v) job_cancel(j);
	for (sk_job *j : v) if (j->pid == my_pid()) job_wait_done(j);
}

void jobs_after_fork(sk_context *ctx)
{
	if (!ctx->jobs) return;
	std::lock_guard<std::mutex> g(ctx->jobs->mu);
	ctx->jobs->jobs.clear();   /* the parent's jobs: never waited for, never released here */
}

} // namespace sk

/* ---- dynamic batching ----
 * Concurrent runs of a graph whose rows are independent (batch.cpp) are coalesced: the first starts at once and holds the device; calls that come
 * while it runs wait in a queue (first come, first served) and, when the device is free, the waiter that polls first runs the waiting calls that
 * fit (max_batch rows) as one: a graph per composition (the calls' rows) with an input per call and batched input, concatenated along the batch
 * axis, and an output per call and requested output, sliced back. The calls' results are their own tensors (or written into their destinations).
 * Off for batching 'off' and deterministic runs (priority 'accurate'): a row's numerics would depend on the rows it ran with.
 * Slot pools (batch.cpp): an output the rows write their slots of is written into a destination, the same for every call (with the same pool as
 * input): the composed graph computes it once, into that destination. */

static bool batching_on(sk_graph *g, const std::vector<uint32_t> &req, bool into, int64_t *max_rows, int64_t *max_tokens)
{
	if (g->batch_member) return false;
	const BatchInfo &bi = batch_info(g);
	if (!bi.ok) return false;
	bool pool = false;
	for (uint32_t k : req) {
		if (bi.out_axis[k] == BATCH_POOL && into) pool = true;
		else if (bi.out_axis[k] < 0) return false;   /* (an output the rows share: not split per call) */
	}
	if (batch_policy(g, max_rows, max_tokens)) return true;
	if (pool) *max_rows = 1;   /* batching off: the runs that write slot pools still take turns, one call at a time (a run writes a pool as a whole) */
	return pool;
}

/* a requested output is a slot pool (written whole by every run) */
static bool has_pool(sk_graph *g, const std::vector<uint32_t> &req)
{
	const BatchInfo &bi = batch_info(g);
	for (uint32_t k : req) if (bi.out_axis[k] == BATCH_POOL) return true;
	return false;
}

static const sk_binding *binding_of(const std::vector<sk_binding> &b, const std::string &name)
{
	for (const sk_binding &x : b) if (name == x.name) return &x;
	return nullptr;
}

/* a queued call's binding of the graph's input i */
static const sk_binding *job_binding(const sk_job *j, size_t i) { return i < j->bix.size() && j->bix[i] >= 0 ? &j->binds[(size_t)j->bix[i]] : nullptr; }

/* the rows of a call: the batch dimension of its batched inputs (all the same), or -1 */
static int64_t call_rows(sk_graph *g, const std::vector<sk_binding> &b)
{
	const BatchInfo &bi = batch_info(g);
	int64_t rows = -1;
	for (size_t i = 0; i < g->ins.size(); i++) {
		if (bi.in_axis[i] < 0) continue;
		const sk_binding *x = binding_of(b, g->in_names[i]);
		if (!x || x->value.kind != SK_VALUE_TENSOR || bi.in_axis[i] >= x->value.u.tensor->dl_tensor.ndim) return -1;
		int64_t r = x->value.u.tensor->dl_tensor.shape[bi.in_axis[i]];
		if (rows >= 0 && r != rows) return -1;
		rows = r;
	}
	return rows;
}

/* the tokens of a call: its rows times the sizes of the other symbolic dimensions of a batched input (a sequence's tokens), the largest over them */
static int64_t call_tokens(sk_graph *g, const std::vector<sk_binding> &b, int64_t rows)
{
	const BatchInfo &bi = batch_info(g);
	int64_t best = rows;
	for (size_t i = 0; i < g->ins.size(); i++) {
		if (bi.in_axis[i] < 0) continue;
		const sk_binding *x = binding_of(b, g->in_names[i]);
		if (!x || x->value.kind != SK_VALUE_TENSOR) continue;
		const DLTensor &t = x->value.u.tensor->dl_tensor;
		int64_t n = rows;
		for (int d = 0; d < t.ndim && d < g->ins[i]->t.ndim; d++) if (d != bi.in_axis[i] && g->ins[i]->t.dims[d] < 0) n *= t.shape[d];
		best = std::max(best, n);
	}
	return best;
}

static bool same_tensor(const DLTensor &a, const DLTensor &b, int skip_axis)
{
	if (a.ndim != b.ndim || a.dtype.code != b.dtype.code || a.dtype.bits != b.dtype.bits || a.dtype.lanes != b.dtype.lanes) return false;
	if (a.device.device_type != b.device.device_type || a.device.device_id != b.device.device_id) return false;
	for (int d = 0; d < a.ndim; d++) if (d != skip_axis && a.shape[d] != b.shape[d]) return false;
	return true;
}

/* can c run with h: the same outputs and destinations, batched inputs alike but for the rows, the inputs the rows share the same */
static bool compatible(sk_graph *g, const sk_job *h, const sk_job *c)
{
	const BatchInfo &bi = batch_info(g);
	if (c->req != h->req || c->into.empty() != h->into.empty()) return false;
	for (size_t k = 0; k < c->req.size(); k++) {   /* a slot pool: written into the same tensor */
		if (bi.out_axis[c->req[k]] != BATCH_POOL) continue;
		const DLTensor &a = h->into[k]->dl_tensor, &b = c->into[k]->dl_tensor;
		if ((char *)a.data + a.byte_offset != (char *)b.data + b.byte_offset || !same_tensor(a, b, -1)) return false;
	}
	for (size_t i = 0; i < g->ins.size(); i++) {
		const sk_binding *x = job_binding(h, i), *y = job_binding(c, i);
		if (!x || !y || x->value.kind != y->value.kind) return false;
		if (x->value.kind != SK_VALUE_TENSOR) {
			if (x->value.u.i != y->value.u.i) return false;   /* (the union's bytes: a scalar the rows share) */
			continue;
		}
		const DLTensor &a = x->value.u.tensor->dl_tensor, &b = y->value.u.tensor->dl_tensor;
		if (!same_tensor(a, b, bi.in_axis[i])) return false;
		if (bi.in_axis[i] < 0 && ((char *)a.data + a.byte_offset != (char *)b.data + b.byte_offset)) return false;
	}
	return true;
}

/* the graph that runs calls of these rows as one (made once per composition); NULL after fail() */
static sk_graph *composed(sk_graph *g, Batcher *b, const std::vector<uint32_t> &req, const std::vector<int64_t> &rows)
{
	std::string key;
	for (uint32_t k : req) key += std::to_string(k) + ",";
	key += ";";
	for (int64_t r : rows) key += std::to_string(r) + ",";
	auto it = b->graphs.find(key);
	if (it != b->graphs.end()) return it->second;

	const BatchInfo &bi = batch_info(g);
	sk_context *ctx = g->ctx;
	sk_op_id slice_op, concat_op;
	std::vector<std::string> names;
	std::vector<sk_expr *> outs;
	if (sk_op_lookup(ctx, "slice", &slice_op) != SK_OK || sk_op_lookup(ctx, "concat", &concat_op) != SK_OK) return nullptr;
	/* the outputs: per call, per requested output, the call's rows */
	for (size_t m = 0, off = 0; m < rows.size(); off += (size_t)rows[m], m++) {
		for (size_t k = 0; k < req.size(); k++) {
			sk_expr *o = g->outs[req[k]], *r = nullptr;
			int a = bi.out_axis[req[k]];
			if (a == BATCH_POOL) {   /* a slot pool: once, whole */
				if (m == 0) { outs.push_back(retain(o)); names.push_back("o0." + g->out_names[req[k]]); }
				continue;
			}
			std::vector<sk_dim> start(a + 1, sk_dim{ 0, nullptr, nullptr }), stop(a + 1, sk_dim{ 0, nullptr, nullptr });
			std::vector<int64_t> step(a + 1, 1), omit(a + 1, 3);
			start[a].value = (int64_t)off; stop[a].value = (int64_t)off + rows[m]; omit[a] = 0;
			sk_attr at[4];
			at[0].name = "start"; at[0].kind = SK_ATTR_DIMS; at[0].u.dims.data = start.data(); at[0].u.dims.count = start.size();
			at[1].name = "stop"; at[1].kind = SK_ATTR_DIMS; at[1].u.dims.data = stop.data(); at[1].u.dims.count = stop.size();
			at[2].name = "step"; at[2].kind = SK_ATTR_INTS; at[2].u.ints.data = step.data(); at[2].u.ints.count = step.size();
			at[3].name = "omit"; at[3].kind = SK_ATTR_INTS; at[3].u.ints.data = omit.data(); at[3].u.ints.count = omit.size();
			sk_value v; v.kind = SK_VALUE_EXPR; v.u.expr = o;
			if (sk_apply(ctx, slice_op, &v, 1, at, 4, &r, 1) != SK_OK) { for (sk_expr *x : outs) release(x); return nullptr; }
			outs.push_back(r);
			names.push_back("o" + std::to_string(m) + "." + g->out_names[req[k]]);
		}
	}
	sk_graph *g1 = graph_with_outputs(g, names, outs);
	if (!g1) return nullptr;
	/* the batched inputs: one per call, concatenated */
	std::vector<sk_binding> binds;
	std::vector<sk_expr *> made;
	bool ok = true;
	for (size_t i = 0; i < g->ins.size() && ok; i++) {
		int a = bi.in_axis[i];
		if (a < 0) continue;
		const sk_expr *x = g->ins[i];
		std::vector<sk_value> parts;
		for (size_t m = 0; m < rows.size() && ok; m++) {
			std::vector<sk_dim> dims(x->t.ndim);
			for (int d = 0; d < x->t.ndim; d++) dims[d] = sk_dim{ x->t.dims[d], nullptr, x->dim_names ? x->dim_names[d] : nullptr };
			sk_expr *in = nullptr;
			std::string nm = g->in_names[i] + "#" + std::to_string(m);
			ok = sk_input(ctx, nm.c_str(), (sk_dtype)x->t.dtype, x->t.ndim, dims.data(), &in) == SK_OK;
			if (ok) { made.push_back(in); sk_value v; v.kind = SK_VALUE_EXPR; v.u.expr = in; parts.push_back(v); }
		}
		sk_expr *cat = nullptr;
		if (ok && parts.size() == 1) cat = retain(parts[0].u.expr);
		else if (ok) {
			sk_attr at; at.name = "axis"; at.kind = SK_ATTR_INT; at.u.i = a;
			ok = sk_apply(ctx, concat_op, parts.data(), parts.size(), &at, 1, &cat, 1) == SK_OK;
		}
		if (ok) { made.push_back(cat); sk_binding bd; bd.name = g->in_names[i].c_str(); bd.value.kind = SK_VALUE_EXPR; bd.value.u.expr = cat; binds.push_back(bd); }
	}
	sk_graph *g2 = nullptr;
	if (ok) ok = sk_graph_with_inputs(g1, binds.data(), binds.size(), &g2) == SK_OK;
	for (sk_expr *e : made) release(e);
	sk_graph_release(g1);
	if (!ok) return nullptr;
	g2->batch_member = true;
	g2->config = g->config;   /* (the graph's settings: its precision) */
	b->graphs[key] = g2;
	return g2;
}

/* one sk_apply of slice along axis a: rows [start, start + n) */
static sk_expr *slice_rows(sk_context *ctx, sk_op_id slice_op, sk_expr *x, int a, int64_t start, int64_t n)
{
	std::vector<sk_dim> st(a + 1, sk_dim{ 0, nullptr, nullptr }), sp(a + 1, sk_dim{ 0, nullptr, nullptr });
	std::vector<int64_t> step(a + 1, 1), omit(a + 1, 3);
	st[a].value = start; sp[a].value = start + n; omit[a] = 0;
	sk_attr at[4];
	at[0].name = "start"; at[0].kind = SK_ATTR_DIMS; at[0].u.dims.data = st.data(); at[0].u.dims.count = st.size();
	at[1].name = "stop"; at[1].kind = SK_ATTR_DIMS; at[1].u.dims.data = sp.data(); at[1].u.dims.count = sp.size();
	at[2].name = "step"; at[2].kind = SK_ATTR_INTS; at[2].u.ints.data = step.data(); at[2].u.ints.count = step.size();
	at[3].name = "omit"; at[3].kind = SK_ATTR_INTS; at[3].u.ints.data = omit.data(); at[3].u.ints.count = omit.size();
	sk_value v; v.kind = SK_VALUE_EXPR; v.u.expr = x;
	sk_expr *r = nullptr;
	return sk_apply(ctx, slice_op, &v, 1, at, 4, &r, 1) == SK_OK ? r : nullptr;
}

/* the graph that runs rows [start, start + n) of a call: its batched inputs (named "<name>#all") sliced (made once per part); NULL after fail() */
static sk_graph *part_graph(sk_graph *g, Batcher *b, const std::vector<uint32_t> &req, int64_t start, int64_t n)
{
	std::string key = "part:";
	for (uint32_t k : req) key += std::to_string(k) + ",";
	key += ";" + std::to_string(start) + "," + std::to_string(n);
	auto it = b->graphs.find(key);
	if (it != b->graphs.end()) return it->second;
	const BatchInfo &bi = batch_info(g);
	sk_context *ctx = g->ctx;
	sk_op_id slice_op;
	if (sk_op_lookup(ctx, "slice", &slice_op) != SK_OK) return nullptr;
	std::vector<std::string> names;
	std::vector<sk_expr *> outs;
	for (uint32_t k : req) { outs.push_back(retain(g->outs[k])); names.push_back(g->out_names[k]); }
	sk_graph *g1 = graph_with_outputs(g, names, outs);
	if (!g1) return nullptr;
	std::vector<sk_binding> binds;
	std::vector<sk_expr *> made;
	bool ok = true;
	for (size_t i = 0; i < g->ins.size() && ok; i++) {
		int a = bi.in_axis[i];
		if (a < 0) continue;
		const sk_expr *x = g->ins[i];
		std::vector<sk_dim> dims(x->t.ndim);
		for (int d = 0; d < x->t.ndim; d++) dims[d] = sk_dim{ x->t.dims[d], nullptr, x->dim_names ? x->dim_names[d] : nullptr };
		sk_expr *in = nullptr, *sl = nullptr;
		std::string nm = g->in_names[i] + "#all";
		ok = sk_input(ctx, nm.c_str(), (sk_dtype)x->t.dtype, x->t.ndim, dims.data(), &in) == SK_OK;
		if (ok) { made.push_back(in); ok = (sl = slice_rows(ctx, slice_op, in, a, start, n)) != nullptr; }
		if (ok) { made.push_back(sl); sk_binding bd; bd.name = g->in_names[i].c_str(); bd.value.kind = SK_VALUE_EXPR; bd.value.u.expr = sl; binds.push_back(bd); }
	}
	sk_graph *g2 = nullptr;
	if (ok) ok = sk_graph_with_inputs(g1, binds.data(), binds.size(), &g2) == SK_OK;
	for (sk_expr *e : made) release(e);
	sk_graph_release(g1);
	if (!ok) return nullptr;
	g2->batch_member = true;
	g2->config = g->config;   /* (the graph's settings: its precision) */
	b->graphs[key] = g2;
	return g2;
}

/* the results of a call run in parts: per requested output the parts concatenated along its batch axis (a graph of its own on the graph's backend,
 * run here), into the call's destinations or as its results; false after fail() */
static bool join_parts(sk_graph *g, sk_job *j)
{
	const BatchInfo &bi = batch_info(g);
	sk_context *ctx = g->ctx;
	size_t nr = j->req.size(), np = j->parts.size();
	sk_op_id concat_op;
	if (sk_op_lookup(ctx, "concat", &concat_op) != SK_OK) return false;
	std::vector<std::string> names, inames;
	std::vector<sk_expr *> outs, made;
	std::vector<sk_binding> binds;
	inames.reserve(nr * np);
	bool ok = true;
	for (size_t k = 0; k < nr && ok; k++) {
		std::vector<sk_value> vs;
		for (size_t q = 0; q < np && ok; q++) {
			const DLTensor &t = j->part_results[q * nr + k]->dl_tensor;
			sk_dtype dt;
			std::vector<sk_dim> dims(t.ndim);
			for (int d = 0; d < t.ndim; d++) dims[d] = sk_dim{ t.shape[d], nullptr, nullptr };
			inames.push_back("p" + std::to_string(q) + "." + std::to_string(k));
			sk_expr *in = nullptr;
			ok = sk_dtype_from_dlpack(t.dtype, &dt) == SK_OK && sk_input(ctx, inames.back().c_str(), dt, t.ndim, dims.data(), &in) == SK_OK;
			if (!ok) break;
			made.push_back(in);
			sk_value v; v.kind = SK_VALUE_EXPR; v.u.expr = in; vs.push_back(v);
			sk_binding bd; bd.name = inames.back().c_str(); bd.value.kind = SK_VALUE_TENSOR; bd.value.u.tensor = j->part_results[q * nr + k]; binds.push_back(bd);
		}
		sk_expr *cat = nullptr;
		sk_attr at; at.name = "axis"; at.kind = SK_ATTR_INT; at.u.i = bi.out_axis[j->req[k]];
		if (ok) ok = sk_apply(ctx, concat_op, vs.data(), vs.size(), &at, 1, &cat, 1) == SK_OK;
		if (ok) { outs.push_back(cat); names.push_back(g->out_names[j->req[k]]); }
	}
	sk_graph *gc = ok ? graph_with_outputs(g, names, outs) : nullptr;
	if (!gc) for (sk_expr *e : outs) release(e);
	for (sk_expr *e : made) release(e);
	if (!gc) return false;
	gc->batch_member = true;
	gc->config = g->config;
	sk_run_options o{ sizeof(sk_run_options), nullptr, 0, j->into.empty() ? nullptr : j->into.data(), j->into.size(), INT64_MAX };
	sk_job *cj = nullptr;
	sk_job_state cs;
	ok = sk_run(gc, binds.data(), binds.size(), &o, &cj) == SK_OK && sk_job_wait(cj, -1, &cs) == SK_OK && cs == SK_JOB_DONE;
	if (ok && j->into.empty()) {
		std::vector<DLManagedTensorVersioned *> rs(nr, nullptr);
		ok = sk_job_results(cj, rs.data(), nr) == SK_OK;
		if (ok) j->results = rs;
	}
	if (cj) sk_job_release(cj);
	sk_graph_release(gc);
	return ok;
}

static void member_fail(sk_job *m, const char *msg)
{
	set_failed(m, last_status() != SK_OK ? last_status() : SK_E_BACKEND, msg);
	m->finished = true;
	chan_signal(m);
	m->done.store(1, std::memory_order_release);
}

/* runs the waiting calls that fit as one, when the device is free (b->mu held, on the polling thread) */
static void launch(sk_graph *g, const std::shared_ptr<Batcher> &bp)
{
	Batcher *b = bp.get();
	if (b->busy || b->q.empty() || b->owed > 0) return;
	std::vector<sk_job *> ms;
	std::vector<int64_t> rows;
	int64_t total = 0, tokens = 0;
	for (sk_job *c : b->q) {   /* first come, first served: the batch ends at the first call that does not fit (a call in parts runs alone) */
		if (!ms.empty() && (total + c->rows > b->max_rows || (b->max_tokens > 0 && tokens + c->tokens > b->max_tokens) || !compatible(g, ms[0], c) || !c->parts.empty() || !ms[0]->parts.empty())) break;
		ms.push_back(c); rows.push_back(c->rows); total += c->rows; tokens += c->tokens;
	}
	b->q.erase(b->q.begin(), b->q.begin() + (long)ms.size());
	bool part = !ms[0]->parts.empty();
	sk_graph *g2 = part ? part_graph(g, b, ms[0]->req, ms[0]->parts[ms[0]->part_next].first, ms[0]->parts[ms[0]->part_next].second)
	                    : ms.size() == 1 ? g : composed(g, b, ms[0]->req, rows);   /* (one call: the graph itself) */
	if (!g2) {
		std::string msg = std::string("dynamic batching: ") + last_error()->message;
		for (sk_job *m : ms) member_fail(m, msg.c_str());
		return;
	}
	/* the bindings: per call its batched inputs (renamed), the shared ones of the first call */
	const BatchInfo &bi = batch_info(g);
	std::vector<std::string> nm;
	std::vector<sk_binding> binds;
	nm.reserve(g->ins.size() * ms.size());
	if (part) {   /* a part: the batched inputs whole, under the part graph's names */
		for (size_t i = 0; i < g->ins.size(); i++) {
			const sk_binding *x = job_binding(ms[0], i);
			if (!x) continue;
			sk_binding bd = *x;
			if (bi.in_axis[i] >= 0) { nm.push_back(g->in_names[i] + "#all"); bd.name = nm.back().c_str(); }
			binds.push_back(bd);
		}
	} else if (ms.size() == 1) binds = ms[0]->binds;
	else for (size_t i = 0; i < g->ins.size(); i++) {
		if (bi.in_axis[i] < 0) {
			const sk_binding *x = job_binding(ms[0], i);
			if (x) binds.push_back(*x);
			continue;
		}
		for (size_t m = 0; m < ms.size(); m++) {
			const sk_binding *x = job_binding(ms[m], i);
			nm.push_back(g->in_names[i] + "#" + std::to_string(m));
			sk_binding bd = *x;
			bd.name = nm.back().c_str();
			binds.push_back(bd);
		}
	}
	std::vector<DLManagedTensorVersioned *> into;
	if (!ms[0]->into.empty() && !part)
		for (size_t m = 0; m < ms.size(); m++)
			for (size_t k = 0; k < ms[m]->req.size(); k++) if (m == 0 || bi.out_axis[ms[m]->req[k]] != BATCH_POOL) into.push_back(ms[m]->into[k]);
	std::vector<const char *> onames;   /* (one call: its outputs of the graph itself) */
	if (ms.size() == 1 && !part) for (uint32_t k : ms[0]->req) onames.push_back(g->out_names[k].c_str());
	sk_run_options o{ sizeof(sk_run_options), onames.empty() ? nullptr : onames.data(), onames.size(), into.empty() ? nullptr : into.data(), into.size(), 0 };
	sk_job *p = nullptr;
	std::shared_ptr<Batcher> hold = bp;
	b->busy = true;
	tl_bat = &hold; tl_members = &ms;
	sk_status st = sk_run(g2, binds.data(), binds.size(), &o, &p);
	tl_bat = nullptr; tl_members = nullptr;
	if (st != SK_OK) {
		b->busy = false;
		std::string msg = last_error()->message;
		for (sk_job *m : ms) member_fail(m, msg.c_str());
		for (sk_job *q : b->q) chan_signal(q);
		return;
	}
	b->runs++; b->calls += ms.size();
	for (size_t m = 0; m < ms.size(); m++) { ms[m]->parent = p; ms[m]->member = m; ms[m]->owes = true; }
	b->owed += (int64_t)ms.size();
	if (!p->async) {   /* it ran here: the device is free again, the calls take their results */
		b->busy = false;
		for (sk_job *q : b->q) chan_signal(q);
		for (sk_job *m : ms) chan_signal(m);
	}
}

/* a waiting call: run the next batch when the device is free; take this call's results when its batch has run */
static void member_pump(sk_job *j)
{
	if (!j->queued || job_done(j)) return;
	std::shared_ptr<Batcher> bp = j->bat;
	std::unique_lock<std::recursive_mutex> lk(bp->mu);
	chan_drain(j);   /* (readable again when there is something new: the device free, its run done) */
	if (!j->parent) launch(j->graph, bp);
	if (job_done(j)) return;   /* (failed in launch) */
	sk_job *p = j->parent;
	if (!p || !job_done(p)) return;
	if (!p->finished) { sk_job_state ps; sk_job_poll(p, &ps); clear_error(); }
	if (p->state == SK_JOB_DONE && !j->parts.empty()) {   /* a part of a call run in parts: its results kept; the next part goes first in the queue */
		for (size_t k = 0; k < j->req.size(); k++) { j->part_results.push_back(p->results[k]); p->results[k] = nullptr; }
		p->members[0] = nullptr;
		j->parent = nullptr;
		owe_paid(j);
		bool last = --p->live == 0;
		if (++j->part_next < j->parts.size()) {
			bp->q.push_front(j);
			if (last) sk_job_release(p);
			launch(j->graph, bp);
			return;
		}
		bool ok = join_parts(j->graph, j);
		for (DLManagedTensorVersioned *&r : j->part_results) if (r) { if (r->deleter) r->deleter(r); r = nullptr; }
		if (ok) j->state = SK_JOB_DONE; else set_failed(j, last_status() != SK_OK ? last_status() : SK_E_BACKEND, last_error()->message);
		j->finished = true;
		j->done.store(1, std::memory_order_release);
		lk.unlock();
		if (last) sk_job_release(p);
		return;
	}
	if (p->state == SK_JOB_DONE) {
		size_t nr = j->req.size();
		if (j->into.empty()) for (size_t k = 0; k < nr; k++) { j->results.push_back(p->results[j->member * nr + k]); p->results[j->member * nr + k] = nullptr; }
		j->state = SK_JOB_DONE;
	} else set_failed(j, p->err.status, p->err.message, p->err.detail);
	j->finished = true;
	p->members[j->member] = nullptr;
	j->parent = nullptr;
	owe_paid(j);
	bool last = --p->live == 0;
	j->done.store(1, std::memory_order_release);
	lk.unlock();
	if (last) sk_job_release(p);
}

namespace sk {

/* the coalesced runs of g and the calls they ran (stats) */
void batch_counts(sk_graph *g, uint64_t *runs, uint64_t *calls)
{
	std::shared_ptr<Batcher> b;
	{ std::lock_guard<std::recursive_mutex> gl(g->mu); b = g->batcher; }
	*runs = *calls = 0;
	if (!b) return;
	std::lock_guard<std::recursive_mutex> bl(b->mu);
	*runs = b->runs; *calls = b->calls;
}

}

/* ---- the C API ---- */

extern "C" {

SK_API sk_status sk_run(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_run_options *opts, sk_job **out)
{
	std::vector<uint32_t> req;
	sk_job *j;
	sk_status st;
	int64_t min_ns = 200000;

	if (!g || !out || (ninputs && !inputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_run(): NULL argument");
	*out = nullptr;
	HintScope hs(g->ctx);
	if (opts && opts->noutputs) {
		for (size_t i = 0; i < opts->noutputs; i++) {
			bool found = false;
			for (uint32_t k = 0; k < g->out_names.size(); k++) if (g->out_names[k] == opts->outputs[i]) { req.push_back(k); found = true; break; }
			if (!found) return fail(SK_E_VALUE, "Unknown output '%s'", opts->outputs[i]);
		}
	} else {
		for (uint32_t k = 0; k < g->outs.size(); k++) req.push_back(k);
	}
	if (opts && opts->ninto && opts->ninto != req.size()) return fail(SK_E_INVALID_ARGUMENT, "sk_run(): %zu destinations for %zu outputs", opts->ninto, req.size());
	if (opts && opts->async_min_ns >= 0) min_ns = opts->async_min_ns;
	j = new sk_job;
	if (tl_bat) {   /* a coalesced run (launch()): it holds the device, its calls take their results from it */
		j->bat = *tl_bat;
		j->members = *tl_members;
		j->live = j->members.size();
		tl_bat = nullptr; tl_members = nullptr;
	}
	j->ctx = g->ctx;
	sk_context_retain(g->ctx);
	j->pid = my_pid();
	j->graph = g;
	sk_graph_retain(g);
	if ((st = prepare(g, inputs, ninputs, req, j->rp)) != SK_OK) { j->rp = RunPrep(); job_free(j); return st; }
	j->backend = j->rp.c->be->name;
	{
		uint32_t nc = j->rp.c->prog->p.noutputs;
		j->dst.assign(nc, nullptr);
		j->outs.assign(nc, nullptr);
		if (opts && opts->ninto) {
			j->into.assign(opts->into, opts->into + opts->ninto);
			for (size_t i = 0; i < j->rp.b->amap.size(); i++) {
				const Alias &al = j->rp.b->amap[i];
				if (al.kind == ALIAS_COMPUTED && !j->dst[al.idx]) j->dst[al.idx] = j->into[i];
			}
		}
	}
	std::shared_ptr<Batcher> hold;   /* dynamic batching: this run holds the device while it runs asynchronously */
	{
		int64_t max_rows = 0, max_tokens = 0;
		if (!j->bat && batching_on(g, req, opts && opts->ninto, &max_rows, &max_tokens)) {
			{
				std::lock_guard<std::recursive_mutex> gl(g->mu);
				if (!g->batcher) g->batcher = std::make_shared<Batcher>();
				hold = g->batcher;
			}
			std::lock_guard<std::recursive_mutex> bl(hold->mu);
			hold->max_rows = max_rows;
			hold->max_tokens = max_tokens;
			std::vector<sk_binding> bs(inputs, inputs + ninputs);
			int64_t rows = call_rows(g, bs);
			bool split = rows > max_rows && max_rows > 0 && !has_pool(g, req);   /* more rows than a run takes: in parts (also for a caller that blocks: its wait runs them) */
			if (hold->busy || !hold->q.empty() || hold->owed > 0 || split) {   /* the device is taken: this call waits for the next batch */
				if (rows > 0 && (min_ns != INT64_MAX || split)) {
					for (int64_t s = 0; split && s < rows; s += max_rows) j->parts.push_back({ s, std::min(max_rows, rows - s) });
					if (!chan_open(j)) { job_free(j); return fail(SK_E_IO, "Cannot create the completion channel of a job"); }
					j->queued = true;
					j->async = true;
					j->bat = hold;
					j->req = req;
					j->rows = rows;
					j->tokens = call_tokens(g, bs, rows);
					j->bnames.reserve(ninputs);
					for (size_t i = 0; i < ninputs; i++) { j->bnames.push_back(inputs[i].name); j->binds.push_back(inputs[i]); j->binds.back().name = j->bnames.back().c_str(); }
					{
						std::unordered_map<std::string_view, int> at;
						for (size_t i = 0; i < j->bnames.size(); i++) at.emplace(j->bnames[i], (int)i);
						j->bix.assign(g->ins.size(), -1);
						for (size_t i = 0; i < g->ins.size(); i++) { auto it = at.find(g->in_names[i]); if (it != at.end()) j->bix[i] = it->second; }
					}
					register_job(g->ctx, j);
					hold->q.push_back(j);
					*out = j;
					return SK_OK;
				}
			}
		}
	}
	{
		const sk_backend &b = j->rp.c->be->b;
		bool go_async = b.run_async && j->rp.c->prog->p.noutputs && j->rp.b->nruns.load() > 0 && (uint64_t)j->rp.b->avg_ns.load() >= (uint64_t)min_ns && min_ns != INT64_MAX;

		if (go_async && !chan_open(j)) { job_free(j); return fail(SK_E_IO, "Cannot create the completion channel of a job"); }
		if (go_async) register_job(g->ctx, j);   /* only work in flight needs finding at request end or fork */
		if (go_async) {
			j->async = true;
			clear_error();
			for (size_t k = 0; k < j->outs.size(); k++) j->outs[k] = j->dst[k];   /* the slots the backend fills (or the destinations it writes) */
			if (hold) { std::lock_guard<std::recursive_mutex> bl(hold->mu); hold->busy = true; j->bat = hold; j->owes = true; hold->owed++; }
			st = b.run_async(b.state, j->rp.c->plan, j->rp.params.data(), j->rp.ins.data(), j->rp.b->scalars.data(), j->outs.data(), &j->done_c);
			if (st == SK_OK) {
				*out = j;
				return SK_OK;
			}
			for (auto &o : j->outs) o = nullptr;
			if (j->bat) {   /* it did not start: the device is free */
				std::lock_guard<std::recursive_mutex> bl(j->bat->mu);
				j->bat->busy = false;
				if (j->owes) { j->owes = false; j->bat->owed--; }
				for (sk_job *q : j->bat->q) chan_signal(q);
				if (!j->members.empty()) j->bat = nullptr;   /* (a coalesced run: launch() fails its calls) */
			}
			{
				std::lock_guard<std::mutex> g2(j->ctx->jobs->mu);
				j->ctx->jobs->jobs.erase(j);
			}
			j->async = false;
			if (st != SK_E_UNSUPPORTED) {
				set_failed(j, st, last_status() != SK_OK ? last_error()->message : "the backend could not start the run");
				j->finished = true;
				j->done = 1;
				*out = j;
				return SK_OK;
			}
		}
		/* synchronously: the job is done when sk_run returns */
		bool wrote = false;
		st = run_sync(j->rp, j->into.empty() ? nullptr : j->dst.data(), j->outs.data(), &wrote);
		j->finished = true;
		j->done = 1;
		if (st == SK_OK) {
			if (!wrote) for (auto &d : j->dst) d = nullptr;   /* fresh results: job_finish copies them into the destinations */
			for (size_t k = 0; k < j->outs.size(); k++) if (j->outs[k] && j->outs[k] == j->dst[k]) j->outs[k] = nullptr;   /* written into a destination: not ours */
			if (job_finish(j) == SK_OK) j->state = SK_JOB_DONE;
			else set_failed(j, last_status(), last_error()->message, last_error()->detail);
		} else {
			set_failed(j, st, last_error()->message, last_error()->detail);
		}
	}
	*out = j;
	return SK_OK;
}

SK_API sk_status sk_job_waitable(sk_job *job, sk_waitable *out)
{
	if (job->rfd < 0) {   /* a job that finished synchronously has no channel yet: one that is readable at once */
		if (!chan_open(job)) return fail(SK_E_IO, "Cannot create the completion channel of a job");
		chan_signal(job);
	}
	out->handle = job->rfd;
	out->kind = 0;
	return SK_OK;
}

static sk_status check_pid(sk_job *j)
{
	if (j->pid != my_pid()) return fail(SK_E_STATE, "This computation was started before fork() and is not valid in this process");
	return SK_OK;
}

SK_API sk_status sk_job_poll(sk_job *job, sk_job_state *state)
{
	if (check_pid(job) != SK_OK) return last_status();
	if (job->queued) {   /* a call waiting for (or in) a coalesced run */
		member_pump(job);
		if (!job_done(job)) { *state = SK_JOB_RUNNING; return SK_OK; }
		*state = job->state;
		report(job);
		return job->state == SK_JOB_FAILED || job->state == SK_JOB_CANCELLED ? job->err.status : SK_OK;
	}
	if (job->async && !job->finished && job_done(job)) {
		chan_drain(job);
		if (job->async) {
			/* outputs the backend wrote into destinations are not ours */
			for (size_t k = 0; k < job->outs.size(); k++) if (job->outs[k] == job->dst[k]) job->outs[k] = nullptr;
		}
		job_collect(job);
		if (job->owes) owe_paid(job);
	}
	*state = job->state;
	report(job);
	return job->state == SK_JOB_FAILED || job->state == SK_JOB_CANCELLED ? job->err.status : SK_OK;
}

SK_API sk_status sk_job_wait(sk_job *job, int64_t timeout_ns, sk_job_state *state)
{
	auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns < 0 ? 0 : timeout_ns);

	if (check_pid(job) != SK_OK) return last_status();
	while (job->async && !job_done(job)) {
		int64_t left = -1;
		if (job->queued) { member_pump(job); if (job_done(job)) break; }
		if (timeout_ns >= 0) {
			left = std::chrono::duration_cast<std::chrono::nanoseconds>(end - std::chrono::steady_clock::now()).count();
			if (left <= 0) break;
		}
		chan_wait(job, left);
	}
	return sk_job_poll(job, state);
}

SK_API sk_status sk_job_results(sk_job *job, DLManagedTensorVersioned **out, size_t n)
{
	if (job->state != SK_JOB_DONE) return fail(SK_E_STATE, "The job has not finished");
	if (job->results_taken) return fail(SK_E_STATE, "The results of the job were taken already");
	if (!job->into.empty()) return fail(SK_E_STATE, "The job wrote its results into the destinations it was given");
	if (n != job->results.size()) return fail(SK_E_INVALID_ARGUMENT, "The job has %zu results, %zu requested", job->results.size(), n);
	for (size_t i = 0; i < n; i++) out[i] = job->results[i];
	job->results_taken = true;
	return SK_OK;
}

SK_API const char *sk_job_backend(const sk_job *job) { return job->backend.c_str(); }

SK_API sk_status sk_job_error(const sk_job *job, sk_error *out)
{
	*out = job->err;
	return SK_OK;
}

SK_API void sk_job_cancel(sk_job *job) { job_cancel(job); }

SK_API void sk_job_release(sk_job *job)
{
	if (!job) return;
	if (job->pid != my_pid()) return;   /* a job of the parent process: nothing is released that would wait for threads that do not exist here */
	if (job->queued && !job_done(job)) {
		std::unique_lock<std::recursive_mutex> lk(job->bat->mu);
		if (!job->parent) {   /* not started: it leaves the queue */
			for (auto it = job->bat->q.begin(); it != job->bat->q.end(); ++it) if (*it == job) { job->bat->q.erase(it); break; }
			job->finished = true;
			job->done.store(1, std::memory_order_release);
		}
	}
	if (job->async && !job_done(job)) {
		if (job->into.empty()) job_cancel(job);   /* its results cannot be observed */
		job_wait_done(job);
	}
	if (job->async && !job->finished) {
		for (size_t k = 0; k < job->outs.size(); k++) if (job->outs[k] == job->dst[k]) job->outs[k] = nullptr;
		if (job->status != SK_OK) for (auto &o : job->outs) o = nullptr;
	}
	if (job->owes) owe_paid(job);   /* (released without its results taken) */
	job_free(job);
}

SK_API sk_status sk_run_sync(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_run_options *opts, DLManagedTensorVersioned **results, size_t nresults)
{
	sk_run_options o = opts ? *opts : sk_run_options{ sizeof(sk_run_options), nullptr, 0, nullptr, 0, -1 };
	sk_job *j;
	sk_job_state s;
	sk_status st;

	o.async_min_ns = INT64_MAX;
	if ((st = sk_run(g, inputs, ninputs, &o, &j)) != SK_OK) return st;
	st = sk_job_wait(j, -1, &s);
	if (st == SK_OK && j->into.empty()) st = sk_job_results(j, results, nresults);
	sk_job_release(j);
	return st;
}

SK_API void sk_context_quiesce(sk_context *ctx)
{
	jobs_quiesce(ctx);
	plans_clear(ctx);
}

SK_API void sk_context_after_fork_child(sk_context *ctx) { jobs_after_fork(ctx); }

}
