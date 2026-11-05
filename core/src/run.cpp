/* Running: jobs, their completion channel (an eventfd on Linux, a pipe elsewhere), synchronous and asynchronous runs, results.
 *
 * A job's channel and atomic done flag are the only things a backend thread touches (through sk_host_api.complete); results,
 * copies into destinations and every release happen on the thread that polls, waits for or releases the job. */
#include "graph.h"
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <set>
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
};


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

static void job_complete(sk_completion *c, sk_status status, const char *message)
{
	sk_job *j = c->job;

	j->status = status;
	if (status != SK_OK) j->message = message ? message : "";
	chan_signal(j);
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

static void job_wait_done(sk_job *j)
{
	while (!job_done(j)) {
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
	{
		const sk_backend &b = j->rp.c->be->b;
		bool go_async = b.run_async && j->rp.c->prog->p.noutputs && j->rp.b->nruns.load() > 0 && (uint64_t)j->rp.b->avg_ns.load() >= (uint64_t)min_ns && min_ns != INT64_MAX;

		if (go_async && !chan_open(j)) { job_free(j); return fail(SK_E_IO, "Cannot create the completion channel of a job"); }
		if (go_async) register_job(g->ctx, j);   /* only work in flight needs finding at request end or fork */
		if (go_async) {
			j->async = true;
			clear_error();
			for (size_t k = 0; k < j->outs.size(); k++) j->outs[k] = j->dst[k];   /* the slots the backend fills (or the destinations it writes) */
			st = b.run_async(b.state, j->rp.c->plan, j->rp.params.data(), j->rp.ins.data(), j->rp.b->scalars.data(), j->outs.data(), &j->done_c);
			if (st == SK_OK) {
				*out = j;
				return SK_OK;
			}
			for (auto &o : j->outs) o = nullptr;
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
	if (job->async && !job->finished && job_done(job)) {
		chan_drain(job);
		if (job->async) {
			/* outputs the backend wrote into destinations are not ours */
			for (size_t k = 0; k < job->outs.size(); k++) if (job->outs[k] == job->dst[k]) job->outs[k] = nullptr;
		}
		job_collect(job);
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
	if (job->async && !job_done(job)) {
		if (job->into.empty()) job_cancel(job);   /* its results cannot be observed */
		job_wait_done(job);
	}
	if (job->async && !job->finished) {
		for (size_t k = 0; k < job->outs.size(); k++) if (job->outs[k] == job->dst[k]) job->outs[k] = nullptr;
		if (job->status != SK_OK) for (auto &o : job->outs) o = nullptr;
	}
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
