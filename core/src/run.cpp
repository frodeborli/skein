// SPDX-License-Identifier: MIT OR Apache-2.0
/* Running: jobs, their completion channel (an eventfd on Linux, a pipe elsewhere), synchronous and asynchronous runs, results.
 *
 * A job's channel and atomic done flag are the only things a backend thread touches (through sk_host_api.complete); results,
 * copies into destinations and every release happen on the thread that polls, waits for or releases the job. */
#include "graph.h"
#include "callers_back.h"
#include <cerrno>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <tuple>
#include <unordered_map>
#include <string_view>
#include <cstdio>
#include <set>
#include <cassert>
#include <cmath>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <condition_variable>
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

namespace sk {

/* rows of a tensor that pieces of a pipeline call share (a hand-over between stages, a result): the tensor, kept while a piece refers to it */
struct RcT {
	DLManagedTensorVersioned *t;
	std::atomic<int> rc{1};
	explicit RcT(DLManagedTensorVersioned *x) : t(x) {}
};
static void rct_release(void *p)
{
	RcT *r = (RcT *)p;
	if (r->rc.fetch_sub(1) == 1) { if (r->t && r->t->deleter) r->t->deleter(r->t); delete r; }
}
struct Rows {
	RcT *b = nullptr;
	int axis = 0;
	int64_t off = 0, n = 0;
};

/* a pipeline call's rows [start, start + rows) on their way through the stages: the values they hand to the next stage and their results */
struct Piece {
	int64_t start = 0, rows = 0;
	size_t stage = 0;
	std::map<std::string, Rows> vals;       /* by name: a hand-over ("#<step>") or a requested output */
	sk_job *sub = nullptr;                  /* its run in the stage (a call of the stage's graph) */
	std::shared_ptr<struct Batcher> owed_to;   /* its run was part of a coalesced run that is done: owed to the next stage until it gets there */
	std::vector<DLManagedTensorVersioned *> views;   /* the bindings and destinations of that run (deleted after it) */
	std::vector<std::string> names;         /* the run's outputs */
	~Piece() { for (auto &e : vals) rct_release(e.second.b); }
};

struct Pipeline;

/* (compiler 4, item ii) a run whose preparation compiles, handed to libskein's compile thread (compile_loop()) so that the caller's thread goes on
 * (a fiber waits on the job's channel; the other fibers run). The thread prepares the job's RunPrep under the graph's lock; the caller's thread,
 * polling the job, does the rest of sk_run (compile_pump()) */
struct CompileTask {
	sk_job *j = nullptr;
	std::mutex mu;
	std::condition_variable cv;
	int state = 0;                          /* 0 queued, 1 compiling, 2 compiled (j->rp written), 3 dropped before it began (the job cancelled or freed) */
	bool signalled = false;                 /* the job's channel written after state 2 (the job is not freed before) */
	sk_status st = SK_OK;
	std::string msg, detail;
	std::vector<HintRec> hints;   /* (given to the context's hint function on the caller's thread) */
	std::vector<uint32_t> req;
	bool only = false;                      /* sk_graph_compile_async(): compiled, nothing run (the job ends when the plan is there) */
	bool ready = false;                     /* (compiler 4) sk_graph_ready_async(): then the backend's preparation of runs of these sizes (ready_runs()) */
	bool plan_only = false;                 /* (compiler 4) SK_READY_PLAN_ONLY: the preparation without its runs, at once (no quiet moment needed) */
	bool compiled = false;                  /* (its plan prepared: queued again for its preparation, which waits for a quiet moment) */
	std::chrono::steady_clock::time_point deferred{};   /* (when it was first queued again so: after 2 s it runs anyway, a caller waiting for it never waits forever) */
	std::string name_buf;                   /* the bindings' names, NUL after each (binds[i].name points into it); the tensors are the caller's */
	std::vector<sk_binding> binds;
};

}

struct sk_job {
	sk_context *ctx = nullptr;
	sk_graph *graph = nullptr;         /* held: it owns the bound program the job runs */
	Lease lease;                       /* its run's lease (project.cpp), given back at the end of the run */
	bool lease_wait = false;           /* it waits for its lease: lease_pump() asks again when its channel is readable */
	std::shared_ptr<void> lease_tok;   /* (its place among the waiting leases) */
	std::shared_ptr<sk::Batcher> lease_hold;   /* (sk_run's state for the run's start: the batcher a piece's run holds, its rows) */
	int64_t lease_rows = 0, lease_tokens = 0;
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
	std::string bname_buf;             /* (round 88) a queued call's binding names, each ended by a NUL (binds[i].name points into it) */
	std::vector<std::string> bnames;   /* its bindings (the tensors are the caller's, borrowed until the job ends) */
	std::vector<sk_binding> binds;
	std::vector<int> bix;              /* per input of the graph: its place in binds, or -1 (made once: a launch looks up every input of every call) */
	int64_t rows = 0;
	int64_t tokens = 0;                /* rows times the sizes of its batched inputs' other symbolic dimensions (max_batch_tokens) */
	uint64_t serial = 0;               /* (unique per waiting call: compat_with names the call it was found compatible with, or not) */
	uint64_t compat_with = 0;
	bool compat_ok = false;
	sk_job *parent = nullptr;          /* the coalesced run this call is part of */
	bool gathering = false;            /* (round 97) queued with the device held (SK_RUN_GATHER), until sk_job_gather_end() */
	size_t member = 0;                 /* its place in it */
	std::vector<sk_job *> members;     /* a coalesced run: its calls */
	size_t live = 0;                   /* a coalesced run: the calls that have not taken their results yet */
	bool borrowed_chan = false;        /* the channel is its pipeline call's (the run of a piece): not closed here */
	sk_job *call = nullptr;            /* the run of a piece: its pipeline call, and the piece */
	sk::Piece *piece = nullptr;
	bool passed_on = false;            /* a coalesced run that is done: its pieces are owed to their next stage (member_pump()) */
	/* a pipeline call (dynamic batching): its rows go through the stages of the graph in pieces, joined at the exit */
	std::shared_ptr<sk::Pipeline> pipe;
	std::vector<std::unique_ptr<sk::Piece>> pieces;    /* on their way, or held by a stage */
	std::vector<std::vector<sk::Piece *>> held;         /* per stage: pieces that wait there for the rest of the call */
	std::vector<int64_t> arrived;                       /* per stage: the call's rows that reached it */
	std::vector<std::unique_ptr<sk::Piece>> out;       /* pieces through the last stage */
	std::vector<std::string> onames;                    /* the requested outputs */
	std::unordered_map<std::string_view, const sk_binding *> bind_at;   /* its bindings by name (made at the first piece that needs them) */
	int64_t min_ns = 0;
	int64_t t_start = 0;                                /* (round 103) a run's start (steady ns) and its rows and tokens: the pass its batcher measures */
	int64_t pass_rows = 0, pass_tokens = 0;
	/* (compiler 4, item ii) a run handed to the compile thread: compile_wait until compile_pump() has finished sk_run's part on the caller's thread */
	std::shared_ptr<sk::CompileTask> compile;
	bool compile_wait = false;
	bool compile_direct = false;       /* (compiler 4, item ii) a direct call handed to the compile thread: once compiled it goes through its graph's batcher */
	std::string compile_dev;           /* (its device, as batching_on() takes it) */
	bool live_counted = false;         /* (item ii) counted in runs_live from run_start() until job_free() */
};

namespace sk {

static int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Batcher : CallersBack {
	std::recursive_mutex mu;
	bool busy = false;                 /* a run of the graph is on the device */
	int gathering = 0;                 /* (round 97) calls holding the idle device while their callers gather others (SK_RUN_GATHER): the calls
	                                    * that come meanwhile wait in q, and sk_job_gather_end() runs them as one */
	std::deque<sk_job *> q;            /* the calls waiting, first come first */
	bool after_prompt = false;         /* (ternary round 12) the last pass was a prompt's (more tokens than rows): the next takes the decode rows first */
	int64_t fit_tokens = 0;            /* (ternary round 12) the tokens of a coalesced pass the device's memory refused; passes compose fewer (0: none refused) */
	uint64_t refused_splits = 0;       /* (stats) coalesced passes refused for memory and run as smaller ones */
	uint64_t decode_first = 0;         /* (stats) passes of decode rows run before a prompt's call that came earlier */
	std::map<std::string, sk_graph *> graphs;   /* per composition (outputs, rows per call): the graph that runs the calls as one (held) */
	int64_t max_rows = 8;              /* rows per run (policy max_batch) */
	int64_t max_tokens = 0;            /* tokens per run (policy max_batch_tokens; 0: no cap) */
	std::vector<std::deque<std::string>> renamed;   /* (round 88) per input of the graph, its name in a composed run per call: "<name>#<m>" (a deque: the
	                                                 * names of runs in flight stay where they are) */
	std::string bix_buf;               /* (round 85, 88) the last queued call's binding names (bname_buf), and its bix */
	std::vector<int> bix;
	uint64_t runs = 0, calls = 0;      /* coalesced runs and the calls they ran (stats) */
	uint64_t padded_rows = 0;           /* (archs round 6) the rows of padding a pass added (copies of its first call, outputs dropped) */
	uint64_t passes = 0, rows_run = 0; /* every run of the graph's batched calls (coalesced or alone) and their rows (stats: a pipeline stage's passes) */
	int64_t owed = 0;                  /* calls and rows on their way to this queue (Owe): the gather rule (gather()) may wait for them */
	/* (round 103) what is on its way, by its key (a call, a piece): when it is expected (steady ns), its rows and tokens. Kinds: a call of a run
	 * of this queue whose caller has not taken its results (it comes back with its next call: expected at the run's end and the callers'
	 * turnaround), the rows of a done pass of the stage before (expected now), a pipeline call through the first stage (expected when it has
	 * been through the later stages and back) */
	struct Owe { int64_t eta = 0, rows = 0, tokens = 0, ready = 0, until = 0; bool onward = false, ring = false, live = true; };   /* (onward: a piece's run, whose rows go on to the next
	                                                                                           * stage, not back here: not expected) */
	std::unordered_map<const void *, Owe> owe_at;
	/* (round 103) the measured passes: per bucket of tokens (exact up to 64, then powers of two) the time of a pass, an average of the last ones */
	struct PassTime { double ns = 0; uint64_t n = 0; };
	std::map<int64_t, PassTime> pass_ns;
	int64_t policy_rows = 8;           /* the policy's max_batch (0: 'auto', measured: cap_auto) and the backend's pass_rows (0: none) */
	int64_t pass_rows_cap = 0;
	int64_t cap_auto = 8;              /* 'auto': the rows a pass, doubled while the queue holds more and a pass of twice the rows was more than 5% cheaper a token */
	bool saturated = false;            /* 'auto': a pass of cap_auto rows is as cheap a token as one of twice as many (measured): the cap stays */
	bool beyond = false;               /* the last pass left calls in the queue (a fuller pass would have run them) */
	double turn_ns = 0;                /* the callers' turnaround: from a run's end until they take its results (an average) */
	int64_t first_ns = 0, busy_ns = 0, link_ns = 0, wait_ns = 0;   /* stats: the first pass's start, the time with a pass on the device, hand-overs, gathering */
	uint64_t waits = 0, gathers = 0;   /* stats: passes the gather rule held back for coming rows, and how many of those got them */
	std::map<int64_t, uint64_t> sizes; /* stats: passes by rows */
	int64_t wait_from = 0;             /* (a pass held back since) */
	std::weak_ptr<Batcher> next;       /* (round 103) the queue of the stage after (what this one's passes hand over to) */
	int64_t last_end = 0;              /* (round 104) the last pass's end */
	/* (round 104) the callers of a graph on one device expected back, in the order they come (those back with their results taken first, then
	 * those taking them), each due as back_due() until back_until(); nothing before the first turnaround is measured */
	void backs(int64_t now, std::vector<Owe> &v) const
	{
		if (back_ns <= 0) return;
		/* (a pass's callers are given up together, when the last of them is: given up one by one, a round of calls that came soon after the round
		 * before had ended found some of its callers expected and some not, by the timing: its first pass ran 2, 4 or 1 of 16 rows) */
		std::map<int64_t, int64_t> i, n;
		for (const Back &k : back_q) n[k.ready]++;
		for (auto &e : owe_at) if (!e.second.onward && e.second.live && e.second.ready > 0) n[e.second.ready]++;
		auto add = [&](Owe o, int64_t ready) {
			double d = back_due(ready, i[ready]++), u = back_until(ready, back_due(ready, n[ready] - 1));
			if ((double)now <= u) { o.eta = (int64_t)d; o.until = (int64_t)u; v.push_back(o); }
		};
		for (const Back &k : back_q) add(Owe{ 0, k.rows, k.tokens, 0 }, k.ready);
		for (auto &e : owe_at) if (!e.second.onward && e.second.live && e.second.ready > 0) add(e.second, e.second.ready);
	}
	uint64_t rows_given_up = 0;        /* (stats) the rows of callers whose results were ready and who were not waited for any longer: back_until() */
	uint64_t rows_unexpected = 0;      /* (stats) the rows of a pipeline call that ran in a pass without the next stage being told they were coming: their piece was not known (owe_next()) */
	uint64_t gather_with_other = 0;    /* (round 103) decisions to wait while the stage before or after was waiting too (never, by the rule: stats) */
	std::weak_ptr<Batcher> prev;       /* (round 103) the queue of the stage before, in a pipeline: what is on its way there comes here after its pass */
	bool staged = false;               /* (round 104) a stage of a pipeline of several (its links to the stages before and after come later) */
	bool det = false;                  /* (round 104) a deterministic plan's: round 103's rules (a composition must not depend on the history: the first
	                                    * round of calls ran before the callers' turnaround was measured, the second waited for them; other bits on Metal) */
	bool alone() const { return !staged && !det && prev.expired() && next.expired(); }   /* (round 104) a graph on one device, its rules for callers coming back */
	int64_t busy_since = 0;            /* (the pass on the device started then) */
	~Batcher() { for (auto &e : graphs) sk_graph_release(e.second); }

	static int64_t bucket(int64_t t) { if (t <= 64) return std::max<int64_t>(1, t); int64_t b = 64; while (b < t) b *= 2; return b; }
	/* the time of a pass of t tokens: measured, else from the nearest measured ones (between two: on the line through them; past the largest:
	 * its time per token; below the smallest: its time); 0 when nothing is measured */
	/* the time of a pass of t tokens: a + b t, fitted (least squares, each size weighted by how often it ran, at most 8) to the passes it ran;
	 * from one size alone, a pass is taken to cost the same at any size (b = 0: a decode step is mostly its fixed cost). Until round 103's
	 * fit, a size past the largest measured was extrapolated in proportion: a stage measured at 1 row (120 ms on ggml-rpc) took 15 rows
	 * to cost 1.8 s and never waited for them */
	double est(int64_t t) const
	{
		if (pass_ns.empty()) return 0;
		t = std::max<int64_t>(1, t);
		double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
		for (auto &e : pass_ns) {
			double w = (double)std::min<int64_t>(8, e.second.n), x = (double)e.first, y = e.second.ns;
			sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
		}
		double den = sw * sxx - sx * sx, b = den > 0 ? (sw * sxy - sx * sy) / den : 0, a;
		if (b < 0) b = 0;
		a = (sy - b * sx) / sw;
		if (a < 0) { a = 0; b = sxx > 0 ? sxy / sxx : 0; }
		return a + b * (double)t;
	}
	void record(int64_t rows, int64_t tokens, int64_t start, int64_t end)
	{
		if (start <= 0 || end <= start) return;
		double d = (double)(end - start);
		PassTime &pt = pass_ns[bucket(tokens)];
		pt.ns = pt.n == 0 ? d : 0.7 * pt.ns + 0.3 * d;
		pt.n++;
		busy_ns += end - start;
		if (!first_ns) first_ns = start;
		sizes[rows]++;
		if (policy_rows == 0 && !saturated && beyond && rows >= cap_auto) {   /* 'auto': a full pass and more waiting: twice the rows, unless measured no cheaper */
			auto a = pass_ns.find(bucket(tokens / 2)), b = pass_ns.find(bucket(tokens));
			if (cap_auto >= 2 && a != pass_ns.end() && b != pass_ns.end() && a->first < b->first && b->second.n >= 2 && a->second.n >= 2
				&& (b->second.ns / (double)b->first) > 0.95 * (a->second.ns / (double)a->first)) saturated = true;
			else cap_auto *= 2;
			max_rows = cap();
		}
	}
	/* the rows a pass takes: the policy's max_batch, or (auto) cap_auto; at most the backend's pass_rows */
	int64_t cap() const
	{
		int64_t r = policy_rows > 0 ? policy_rows : cap_auto;
		if (pass_rows_cap > 0 && pass_rows_cap < r) r = pass_rows_cap;
		return std::max<int64_t>(1, r);
	}
	void owe(const void *k, int64_t eta, int64_t rows, int64_t tokens) { owed++; owe_at[k] = Owe{ eta, rows, tokens, 0 }; }
	/* k is here or gone: true when nothing more is on its way */
	bool paid(const void *k)
	{
		auto it = owe_at.find(k);
		if (it != owe_at.end()) {
			if (it->second.ready > 0) { double t = (double)(now_ns() - it->second.ready); turn_ns = turn_ns == 0 ? t : 0.8 * turn_ns + 0.2 * t; }
			owe_at.erase(it);
		}
		return --owed == 0;
	}
	/* the gather rule (round 103): a stage with rows to run and its device idle runs them now, unless rows on their way are expected within about
	 * the time of this pass and waiting for them is cheaper a token: the time until the last of them comes plus a pass of all, over all their
	 * tokens, against this pass's time over its own. Nothing measured yet: it waits for what is on its way (the first passes measure) */
	/* what is on its way here: its own owes, and through the stages before, what waits or is on its way there, expected after their passes
	 * (each stage's queue a pass, a FIFO) */
	/* (round 103) what may be waited for: rows inside a pass that is running (or done, its callers taking the results), with a known end; the
	 * callers of a pipeline's done calls coming back; and the stage before's queue. Never rows in a later stage's queue (a pipeline call on its
	 * way back to the first stage counts once it is in a pass of the last stage): the first stage waiting for rows in the second's queue, the
	 * second for rows in the first's, idled both (the Mac: two stages of 100 ms ran 72 rows a second against 140). The waits point back along
	 * the pipeline and end at passes that run and callers: no cycle */
	void coming(std::vector<Owe> &v, int64_t now)
	{
		bool one = alone();
		/* (round 104) a graph on one device: a pass done whose callers have not taken their results yet; they are expected back with their next
		 * call (backs()). Overdue by a pass, they were never waited for: the first caller back of a step of 16 ran alone while 15 took their results */
		for (auto &e : owe_at) if (!e.second.onward && e.second.live && !(one && e.second.ready > 0 && back_ns > 0)) v.push_back(e.second);
		if (one) { backs(now, v); return; }
		/* (callers whose results are ready: due at the measured turnaround; given up as a graph on one device gives up its callers, back_until(), or
		 * after a second unmeasured. At twice the mean, on a Mac the last callers of a pass of 32 were given up, ran in a pass of their own, and
		 * the groups split: 120 rows a second against 146. At the mean, four deviations and a millisecond, a caller held up by the host for a
		 * millisecond (black, 8 callers, 20 ms passes) was given up as well: its row went to the next group, a pass late, and the groups changed
		 * sizes from then on (pipeline_launcher_row)) */
		while (!back_q.empty() && now - back_q.front().ready > 1000000000) back_q.pop_front();
		for (Back &k : back_q) {
			if (back_ns <= 0) continue;
			if ((double)now <= back_until(k.ready, (double)k.ready + back_ns)) v.push_back(Owe{ k.ready + (int64_t)back_ns, k.rows, k.tokens, 0 });
			else if (!k.given) { k.given = true; rows_given_up += (uint64_t)k.rows; }   /* (once: the rows of a caller no longer waited for) */
		}
		/* the stage before's queue: its pass starts now, when the running one ends, or when its own wait ends (that stage waits only for passes
		 * that run, callers, or the queue before it, never for this stage: the waits point back along the pipeline and end). Tried: never two
		 * batchers' locks in an order that could deadlock */
		std::shared_ptr<Batcher> u = prev.lock();
		if (!u || u.get() == this || !u->mu.try_lock()) return;
		std::lock_guard<std::recursive_mutex> ul(u->mu, std::adopt_lock);
		if (u->q.empty()) return;
		int64_t r = 0, t = 0;
		for (sk_job *c : u->q) { r += c->rows; t += c->tokens > 0 ? c->tokens : c->rows; }
		double start = u->busy && u->busy_since ? std::max<double>((double)now, (double)u->busy_since + u->est(1)) : u->wait_from && u->wake > now ? (double)u->wake : (double)now;
		v.push_back(Owe{ (int64_t)(start + u->est(t)), r, t, 0 });
	}
	/* (round 103) rows expected here within ns from now */
	bool due_within(double ns)
	{
		std::vector<Owe> v;
		int64_t now = now_ns();
		coming(v, now);
		for (const Owe &o : v) if ((double)(o.eta - now) <= ns && (double)(now - o.eta) <= ns) return true;
		return false;
	}
	/* (round 103) the stage before has rows in its queue or a pass running: a call that finds this stage idle queues, and the gather rule
	 * decides (it ran at once: the first row of 16 through a fast stage ran alone in a 100 ms stage, which then took the other 15 in two) */
	bool up_pending()
	{
		std::shared_ptr<Batcher> u = prev.lock();
		if (!u || !u->mu.try_lock()) return false;
		std::lock_guard<std::recursive_mutex> ul(u->mu, std::adopt_lock);
		return u->busy || !u->q.empty();
	}
	bool should_wait(int64_t tokens, int64_t room_rows, int64_t room_tokens)
	{
		std::shared_ptr<Batcher> up = prev.lock();
		if (owed <= 0 && back_q.empty() && !up) return false;
		/* (round 104) a graph on one device: the callers of its passes expected back are waited for, all of them, while there is room (until
		 * each is given up: back_until(), a failure guard). Not weighed by the times measured: a composition chosen by them changed with the
		 * timing, run to run. Rows of a pass that runs are weighed as below */
		if (alone() && room_rows > 0 && tokens <= max_rows - room_rows) {   /* (decode rows only: hold path) */
			std::vector<Owe> v;
			int64_t now = now_ns();
			backs(now, v);
			if (!v.empty()) {
				/* (woken when the first is given up: each caller back decides again. Woken at their due times as well, the queue's calls were
				 * resumed a few times a step, host time taken from the callers coming back: the 0.8B's decode step 6.3 -> 7.0 ms) */
				int64_t w = INT64_MAX;
				for (const Owe &o : v) w = std::min(w, o.until);
				/* (a timer already set to go before it stays: a timer each caller back (its give-up time moves with each measurement) woke the
				 * calls queued in later steps, each a resumed fiber on the host: the 0.8B's step 6.3 -> 6.9 ms) */
				w = std::max<int64_t>(w, now + 200000);
				wake = wake_set > now && wake_set <= w ? wake_set : w;
				static const bool trace_backs = getenv("SKEIN_BATCH_TRACE") && atoi(getenv("SKEIN_BATCH_TRACE")) >= 2;   /* (=2: each decision to wait too) */
				if (trace_backs) fprintf(stderr, "wait %p at %.3f ms: %lld rows here, %zu callers expected back, the first due in %.1f ms, given up in %.1f ms\n", (void *)this, now / 1e6, (long long)tokens, v.size(), (v[0].eta - now) / 1e6, (v[0].until - now) / 1e6);
				return true;
			}
		}
		double tn = est(tokens);
		if (tn <= 0) {   /* (nothing measured: it waits for rows in a pass that is running, here or in the stage before) */
			for (auto &e : owe_at) if (!e.second.onward && e.second.live) return true;
			if (!up || !up->mu.try_lock()) return false;
			std::lock_guard<std::recursive_mutex> ul(up->mu, std::adopt_lock);
			return up->busy;
		}
		if (owe_at.size() < (size_t)owed) return true;   /* (something on its way without an entry: as before round 103, it waits) */
		int64_t now = now_ns();
		std::vector<Owe> all;
		coming(all, now);
		if (all.empty()) return false;
		std::sort(all.begin(), all.end(), [](const Owe &a, const Owe &b) { return a.eta < b.eta; });
		int64_t kr = 0, kt = 0;
		/* the cost rule alone (no fixed window): waiting for the next m rows, due in d, pays when it finishes the k rows here and those m sooner,
		 * summed: (k+m)(d + T(k+m)) against k T(k) + m (max(d, T(k)) + T(m)), T a pass's measured time. A fixed cost a pass (T = a): a straggler
		 * (k = 1) waits for 31 rows 40 ms behind it; two equal groups merge only when the other is due within half a pass (d < a/2), so groups
		 * a pass apart in a two-stage pipeline stay apart; rows due after this pass would end are never waited for; a stage of no fixed cost
		 * (T = b t) never waits ((k+m) d + b k m > 0) */
		for (const Owe &o : all) {
			assert(o.live);
			if ((double)(now - o.eta) > tn) continue;   /* (overdue by more than a pass: a pass that runs long, or callers that do not come back) */
			double d = std::max<double>(0, (double)(o.eta - now));
			int64_t r = o.rows, t = o.tokens;
			if (kr + r > room_rows) { int64_t f = std::max<int64_t>(0, room_rows - kr); t = r > 0 ? t * f / r : 0; r = f; }
			if (room_tokens > 0 && kt + t > room_tokens) { int64_t f = std::max<int64_t>(0, room_tokens - kt); r = t > 0 ? r * f / t : 0; t = f; }
			if (r <= 0 || t <= 0) break;
			kr += r; kt += t;
			bool last = r < o.rows;
			/* the rows' completion times summed, both ways: waiting, all of them after the wait and a pass of all; running now, these after this pass
			 * and those after theirs, which starts when they are due or when this pass ends, whichever is later */
			double wait_sum = (double)(tokens + kt) * (d + est(tokens + kt)), run_sum = (double)tokens * tn + (double)kt * (std::max(d, tn) + est(kt));
			/* (round 104) a graph on one device (no stage before or after): two groups of rows that come back every step (decode) cost a pass
			 * each, every step. Merged, a step is the wait and one pass of all; apart, two passes. The sums above weigh one step only and keep
			 * them apart (the 35B on a 3090: groups of 12 and 21 rows, 25 + 33 ms a step against 47 ms for 33 rows; 23% of its decode rate, and
			 * the split's sizes changed from run to run: B=32 ran at 347 to 637 tokens a second). The wait is less than the pass it saves */
			if (alone() && d + est(tokens + kt) < tn + est(kt)) wait_sum = 0;
			if (wait_sum < run_sum) {
				wake = std::max<int64_t>(o.eta, now) + std::max<int64_t>(1000000, (int64_t)(tn / 16));   /* (until the rows are due) */
				static const bool trace_waits = getenv("SKEIN_BATCH_TRACE") && atoi(getenv("SKEIN_BATCH_TRACE")) >= 2;   /* (=2: each decision to wait too) */
				if (trace_waits) fprintf(stderr, "wait %p at %.3f ms: %lld rows here, %lld due in %.1f ms (ring %d), a pass %.1f ms\n", (void *)this, now / 1e6, (long long)tokens, (long long)o.rows, d / 1e6, (int)o.ring, tn / 1e6);
				return true;
			}
			if (last) break;
		}
		return false;
	}
	int64_t wake = 0, wake_set = 0;    /* (should_wait()'s answer holds until then: the queue is woken to decide again) */
};

}

/* sk_run's job of a coalesced run: its batcher and calls (set before the backend can finish it) */
static thread_local std::shared_ptr<Batcher> *tl_bat = nullptr;
static thread_local std::vector<sk_job *> *tl_members = nullptr;
static thread_local int64_t tl_pass_rows = 0, tl_pass_tokens = 0;   /* (round 103) launch()'s pass: its rows and tokens (the run's job measures it) */
/* sk_run's job of a piece of a pipeline call (pipe_submit()): the call whose channel it shares, the piece, its stage, and whether it must queue (a
 * group of pieces that are to run as one) */
static thread_local sk_job *tl_call = nullptr;
static thread_local Piece *tl_piece = nullptr;
static thread_local int tl_stage = 0;
static thread_local const char *tl_device = nullptr;
static thread_local bool tl_queue = false;


/* ---- channels ---- */

static bool chan_open_own(sk_job *j);
/* the job's channel: its own, or (the run of a piece) its pipeline call's, which wakes the caller that waits for the call */
static bool chan_open(sk_job *j)
{
	if (tl_call) {
		if (tl_call->rfd < 0 && !chan_open_own(tl_call)) return false;
		j->rfd = tl_call->rfd; j->wfd = tl_call->wfd; j->one_fd = tl_call->one_fd;
		j->borrowed_chan = true;
		return true;
	}
	return chan_open_own(j);
}

#ifdef __linux__
/* (round 86) eventfds of finished jobs, drained, for the next jobs: a batched decode made and closed one per call (two system calls a row) */
static std::mutex chan_pool_mu;
static std::vector<int> chan_pool;
static pid_t chan_pool_pid = 0;
static pid_t my_pid();
static void chan_give_back(int fd)
{
	uint64_t v;
	while (read(fd, &v, sizeof v) > 0) {}
	std::lock_guard<std::mutex> l(chan_pool_mu);
	if (chan_pool_pid != my_pid()) { chan_pool.clear(); chan_pool_pid = my_pid(); }   /* (a forked child: the parent's are not its to reuse) */
	chan_pool.push_back(fd);   /* (round 88: never closed, so that a handle number names the same eventfd for the life of the process: skein.h, sk_job_waitable;
	                            * the pool is as large as the most jobs at once) */
}
#endif

static bool chan_open_own(sk_job *j)
{
#ifdef __linux__
	int fd = -1;
	{
		std::lock_guard<std::mutex> l(chan_pool_mu);
		if (chan_pool_pid == my_pid() && !chan_pool.empty()) { fd = chan_pool.back(); chan_pool.pop_back(); }
	}
	if (fd < 0) fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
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
	if (j->borrowed_chan) return;   /* (its pipeline call drains it, before it looks at its pieces)*/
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
/* (round 104) the caller expected back that this thread's last results taken made (sk_graph_batch_leave(): the caller that leaves is the one
 * that took them, unless another fiber of the thread took results since) */
static thread_local const void *tl_back_bat = nullptr;
static thread_local uint64_t tl_back_id = 0;

static void owe_paid(sk_job *j)
{
	if (!j->owes) return;
	std::lock_guard<std::recursive_mutex> g(j->bat->mu);
	j->owes = false;
	{   /* (round 104) a graph on one device: its callers are expected back with their next call (decode), as a pipeline's are at its first stage */
		Batcher *b = j->bat.get();
		auto it = b->owe_at.find(j);
		if (!j->call && !(j->pipe && j->pipe->st.size() > 1) && b->alone() && it != b->owe_at.end() && it->second.rows > 0) {
			if (b->leaving > 0) b->leaving--;   /* (a caller that said it leaves: not expected back) */
			else {
			if (b->back_q.size() > 4096) b->back_q.pop_front();
			/* (from its pass's end: the owe's, else the last pass's (a coalesced pass's calls had none: each caller back was measured from when it
			 * took its results, its own pass of one, and the spacing of a pass's callers was never measured)) */
			static std::atomic<uint64_t> back_ids{ 0 };
			uint64_t id = ++back_ids;
			b->back_q.push_back({ it->second.ready > 0 ? it->second.ready : b->last_end > 0 ? b->last_end : now_ns(), it->second.rows, it->second.tokens, id });
			tl_back_bat = b; tl_back_id = id;
			}
		}
	}
	if (j->bat->paid(j) || !j->bat->q.empty()) { if (!j->bat->q.empty()) chan_signal(j->bat->q.front()); }   /* (round 103: every arrival may change the gather
	                                                                                                        * rule's answer; the first waiting call decides, launch()) */
}

static void job_complete(sk_completion *c, sk_status status, const char *message)
{
	sk_job *j = c->job;

	if (j->lease.p) lease_end(j->lease, j->graph);   /* (before the job may be released) */
	j->status = status;
	if (status != SK_OK) j->message = message ? message : "";
	if (j->bat) {   /* the device is free: the waiting calls go (their waiters run the next batch), a coalesced run's calls take their results */
		/* done before the signals: a call woken earlier drains its channel, sees the run not done and waits again, and no signal would come (a hang
		 * under load). Under the lock, so its calls (member_pump(), which holds it) neither take the results nor release this job before the signals;
		 * the Batcher held here, for the unlock after this job may be gone */
		std::shared_ptr<Batcher> b = j->bat;
		std::vector<sk_job *> ms = j->members;
		std::lock_guard<std::recursive_mutex> g(b->mu);
		b->busy = false;
		{   /* (round 103) the pass measured; its calls are expected back after their callers' turnaround */
			int64_t t = now_ns();
			b->record(j->pass_rows, j->pass_tokens, j->t_start, t);
			b->last_end = t;
			auto back = [&](const void *k) { auto it = b->owe_at.find(k); if (it != b->owe_at.end()) { it->second.ready = t; it->second.eta = t + (int64_t)b->turn_ns; } };
			if (ms.empty()) back(j);
			for (sk_job *m : ms) if (m) back(m);
		}
		j->done.store(1, std::memory_order_release);   /* the job may be released from here on (its own signal after it, as its calls': its caller,
		                                                * woken before, would see it running and wait for a signal that does not come) */
		chan_signal(j);
		for (sk_job *m : ms) if (m) chan_signal(m);
		for (sk_job *q : b->q) chan_signal(q);
		return;
	}
	chan_signal(j);
	j->done.store(1, std::memory_order_release);   /* the job may be released from here on */
}

SK_API sk_status sk_graph_batch_leave(sk_graph *g)
{
	if (!g) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_batch_leave: no graph");
	std::shared_ptr<Batcher> b;
	{ std::lock_guard<std::mutex> gl(g->hit_mu); b = g->batcher; }
	if (!b) return SK_OK;
	std::lock_guard<std::recursive_mutex> bl(b->mu);
	/* (the one this thread's last results taken made, if it is still expected: a caller a step ahead of the others left, the newest of theirs went
	 * instead, and they waited for it until its guard. Else the callers of a pass are alike: the newest expected one goes, else the next whose
	 * results are taken) */
	auto mine = tl_back_bat == b.get() ? std::find_if(b->back_q.begin(), b->back_q.end(), [](const CallersBack::Back &k) { return k.id == tl_back_id; }) : b->back_q.end();
	tl_back_bat = nullptr;
	if (mine != b->back_q.end()) {
		if (mine->rows > 1) { mine->rows--; mine->tokens = std::max<int64_t>(mine->rows, mine->tokens - 1); } else b->back_q.erase(mine);
	} else if (!b->back_q.empty()) {
		CallersBack::Back &k = b->back_q.back();
		if (k.rows > 1) { k.rows--; k.tokens = std::max<int64_t>(k.rows, k.tokens - 1); } else b->back_q.pop_back();
	} else b->leaving++;
	if (!b->q.empty()) chan_signal(b->q.front());   /* (the waiting calls decide again: launch()) */
	return SK_OK;
}

namespace sk {

void complete_from_host(sk_completion *c, sk_status status, const char *message) { job_complete(c, status, message); }

}

/* ---- results ---- */

static void noop_release(void *) {}
static void leaf_release(void *p) { release((sk_expr *)p); }

/* on the polling thread, after the backend's work: copies into destinations, the results per requested output (those without a destination; the
 * others' places in `results` are NULL) */
static sk_status job_finish(sk_job *j)
{
	Bound *b = j->rp.b;
	uint32_t nc = j->rp.c->prog->p.noutputs;
	char what[200];
	auto to_dst = [&](size_t i) { return !j->into.empty() && j->into[i]; };
	bool fresh = false;

	for (size_t i = 0; i < b->amap.size(); i++) {
		const Alias &al = b->amap[i];
		const DLManagedTensorVersioned *src;

		if (!to_dst(i)) { fresh = true; continue; }
		snprintf(what, sizeof what, "output '%s'", i < j->rp.names.size() ? j->rp.names[i] : "result");
		if (al.kind == ALIAS_COMPUTED) {
			if (j->into[i] == j->dst[al.idx]) continue;
			src = j->dst[al.idx] ? j->dst[al.idx] : j->outs[al.idx];
		} else src = al.kind == ALIAS_INPUT ? j->rp.ins[al.idx] : j->rp.params[al.idx];
		if (src != j->into[i] && copy_any(j->ctx, j->into[i], src, what) != SK_OK) return last_status();
	}
	if (!fresh) return SK_OK;
	if (j->into.empty()) {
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

		for (size_t i = 0; i < b->amap.size(); i++) if (!to_dst(i) && b->amap[i].kind == ALIAS_COMPUTED) uses[b->amap[i].idx]++;
		for (uint32_t k = 0; k < nc; k++) {
			if (uses[k] && j->outs[k]) shared_view(j->outs[k], uses[k], views[k]);
			else if (j->outs[k] && j->outs[k]->deleter) j->outs[k]->deleter(j->outs[k]);
			else if (uses[k] && j->dst[k]) for (int u = 0; u < uses[k]; u++) views[k].push_back(view_of(j->dst[k], noop_release, nullptr));   /* (written into another output's destination) */
			j->outs[k] = nullptr;
		}
		std::vector<size_t> next(nc, 0);
		for (size_t i = 0; i < b->amap.size(); i++) {
			const Alias &al = b->amap[i];
			if (to_dst(i)) j->results.push_back(nullptr);
			else if (al.kind == ALIAS_COMPUTED) j->results.push_back(next[al.idx] < views[al.idx].size() ? views[al.idx][next[al.idx]++] : nullptr);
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
		const int64_t own = j->live_counted ? 1 : 0;
		tl_runs_here += own;
		st = run_sync(j->rp, j->into.empty() ? nullptr : j->dst.data(), j->outs.data(), &wrote);
		tl_runs_here -= own;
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
	if (j->compile) {   /* (item ii) queued: dropped; compiling: its end waited for, the thread writes the job until it has signalled it */
		std::unique_lock<std::mutex> l(j->compile->mu);
		if (j->compile->state == 0) j->compile->state = 3;
		j->compile->cv.wait(l, [&] { return j->compile->state == 3 || j->compile->signalled; });
	}
	if (j->live_counted) runs_live--;
	if (j->lease_tok) lease_unwait(j->graph, j->lease_tok);
	if (j->lease.p) lease_end(j->lease, j->graph);
	for (DLManagedTensorVersioned *o : j->outs) if (o && o->deleter) o->deleter(o);
	if (!j->results_taken) for (DLManagedTensorVersioned *r : j->results) if (r && r->deleter) r->deleter(r);
#ifdef __linux__
	if (j->rfd >= 0 && !j->borrowed_chan && j->one_fd) chan_give_back(j->rfd);
	else
#endif
	if (j->rfd >= 0 && !j->borrowed_chan) close(j->rfd);
	if (!j->one_fd && j->wfd >= 0 && !j->borrowed_chan) close(j->wfd);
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
namespace sk { static void pipe_pump(sk_job *j); static void owe_next(sk_job *m, int64_t eta); }
static void lease_pump(sk_job *j);
static void lease_fail(sk_job *j, sk_status st, const char *msg, const char *detail);

static void compile_pump(sk_job *j);
static void job_wait_done(sk_job *j)
{
	while (!job_done(j)) {
		if (j->compile_wait) { compile_pump(j); if (job_done(j)) break; }
		if (j->lease_wait) { lease_pump(j); if (job_done(j)) break; }
		if (j->queued) { member_pump(j); if (job_done(j)) break; }
		if (j->pipe) { pipe_pump(j); if (job_done(j)) break; }
		chan_wait(j, -1);
		if (!job_done(j)) sched_yield();   /* readable: the flag follows the write by a few instructions */
	}
}

static void job_cancel(sk_job *j)
{
	if (j->compile_wait && !job_done(j) && j->pid == my_pid()) {   /* (item ii) not compiled yet: dropped if it has not begun; else it fails when the compile ends */
		bool dropped;
		{ std::lock_guard<std::mutex> l(j->compile->mu); dropped = j->compile->state == 0; if (dropped) j->compile->state = 3; }
		j->cancelled = true;
		if (dropped) { j->compile_wait = false; lease_fail(j, SK_E_CANCELLED, "cancelled before its plan was compiled", nullptr); }
		return;
	}
	if (j->lease_wait && !job_done(j) && j->pid == my_pid()) { lease_fail(j, SK_E_CANCELLED, "cancelled while it waited for its lease", nullptr); return; }
	if (j->async && !job_done(j) && !j->cancelled && j->rp.c && j->rp.c->be->b.cancel && j->pid == my_pid()) {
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
 * Off for batching 'off'. Deterministic runs coalesce too (round 99): a row's numerics depend on the rows it ran with, so the composition of a
 * batch is one of its inputs (the same batch, the same bits).
 * Slot pools (batch.cpp): an output the rows write their slots of is written into a destination, the same for every call (with the same pool as
 * input): the composed graph computes it once, into that destination. */

/* dynamic batching of g's calls for these outputs and destinations: the rows and tokens of a run (of stage `stage` of a pipeline, on `device`);
 * *off: batching 'off', and runs that write a slot pool still take turns (one call a run: a run writes a pool as a whole) */
static bool batching_on(sk_graph *g, const std::vector<uint32_t> &req, const std::vector<DLManagedTensorVersioned *> &into, int64_t *max_rows, int64_t *max_tokens,
	bool *off, int stage, const char *device)
{
	if (g->batch_member) return false;
	const BatchInfo &bi = batch_info(g);
	if (!bi.ok) return false;
	bool pool = false;
	for (size_t i = 0; i < req.size(); i++) {
		int a = bi.out_axis[req[i]];
		if (a == BATCH_POOL && !into.empty() && into[i]) pool = true;
		else if (a < 0) return false;   /* (an output the rows share, or a pool returned: not split per call) */
	}
	*off = false;
	if (batch_policy(g, max_rows, max_tokens, stage, device)) return true;
	*off = true;
	*max_rows = 1;
	if (max_tokens) *max_tokens = 0;
	return pool;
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
		if (!x || x->value.kind != SK_OPERAND_TENSOR || bi.in_axis[i] >= x->value.u.tensor->dl_tensor.ndim) return -1;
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
		if (!x || x->value.kind != SK_OPERAND_TENSOR) continue;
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
	if (c->req != h->req || c->into.size() != h->into.size()) return false;
	for (size_t k = 0; k < c->into.size(); k++) {
		if (!c->into[k] != !h->into[k]) return false;
		if (!c->into[k] || bi.out_axis[c->req[k]] != BATCH_POOL) continue;   /* a slot pool: written into the same tensor */
		const DLTensor &a = h->into[k]->dl_tensor, &b = c->into[k]->dl_tensor;
		if ((char *)a.data + a.byte_offset != (char *)b.data + b.byte_offset || !same_tensor(a, b, -1)) return false;
	}
	for (size_t i = 0; i < g->ins.size(); i++) {
		const sk_binding *x = job_binding(h, i), *y = job_binding(c, i);
		if (!x || !y || x->value.kind != y->value.kind) return false;
		if (x->value.kind != SK_OPERAND_TENSOR) {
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
			sk_operand v; v.kind = SK_OPERAND_EXPR; v.u.expr = o;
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
		std::vector<sk_operand> parts;
		for (size_t m = 0; m < rows.size() && ok; m++) {
			std::vector<sk_dim> dims(x->t.ndim);
			for (int d = 0; d < x->t.ndim; d++) dims[d] = sk_dim{ x->t.dims[d], nullptr, x->dim_names ? x->dim_names[d] : nullptr };
			sk_expr *in = nullptr;
			std::string nm = g->in_names[i] + "#" + std::to_string(m);
			ok = sk_input(ctx, nm.c_str(), (sk_dtype)x->t.dtype, x->t.ndim, dims.data(), &in) == SK_OK;
			if (ok) { made.push_back(in); sk_operand v; v.kind = SK_OPERAND_EXPR; v.u.expr = in; parts.push_back(v); }
		}
		sk_expr *cat = nullptr;
		if (ok && parts.size() == 1) cat = retain(parts[0].u.expr);
		else if (ok) {
			sk_attr at; at.name = "axis"; at.kind = SK_ATTR_INT; at.u.i = a;
			ok = sk_apply(ctx, concat_op, parts.data(), parts.size(), &at, 1, &cat, 1) == SK_OK;
		}
		if (ok) { made.push_back(cat); sk_binding bd; bd.name = g->in_names[i].c_str(); bd.value.kind = SK_OPERAND_EXPR; bd.value.u.expr = cat; binds.push_back(bd); }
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

static void member_fail(sk_job *m, const char *msg)
{
	set_failed(m, last_status() != SK_OK ? last_status() : SK_E_BACKEND, msg);
	m->finished = true;
	chan_signal(m);
	m->done.store(1, std::memory_order_release);
}

/* (round 103) a queue that the gather rule held back is woken when what it waits for is due (its callers poll and decide again): one thread
 * for every queue, a timer */
namespace {
struct Waker {
	std::mutex mu;
	std::condition_variable cv;
	std::multimap<int64_t, std::weak_ptr<Batcher>> at;
	pid_t pid = 0;
};
Waker &waker() { static Waker *w = new Waker(); return *w; }   /* (never destroyed: the detached thread waits on it until the process ends) */
void waker_loop()
{
	Waker &w = waker();
	std::unique_lock<std::mutex> lk(w.mu);
	for (;;) {
		if (w.at.empty()) { w.cv.wait(lk); continue; }
		int64_t t = w.at.begin()->first, now = now_ns();
		if (t > now) { w.cv.wait_for(lk, std::chrono::nanoseconds(t - now)); continue; }
		std::weak_ptr<Batcher> wb = w.at.begin()->second;
		w.at.erase(w.at.begin());
		lk.unlock();
		if (std::shared_ptr<Batcher> b = wb.lock()) { std::lock_guard<std::recursive_mutex> bl(b->mu); for (sk_job *q : b->q) chan_signal(q); }
		lk.lock();
	}
}
void wake_at(const std::shared_ptr<Batcher> &b, int64_t when)
{
	Waker &w = waker();
	std::lock_guard<std::mutex> lk(w.mu);
	if (w.pid != my_pid()) {   /* (the first time, and in a forked child: its own thread) */
		try { std::thread(waker_loop).detach(); } catch (...) { return; }
		w.pid = my_pid();
	}
	w.at.emplace(when, b);
	w.cv.notify_one();
}
}

/* runs the waiting calls that fit as one, when the device is free (b->mu held, on the polling thread) */
static void launch(sk_graph *g, const std::shared_ptr<Batcher> &bp)
{
	Batcher *b = bp.get();
	if (b->busy || b->gathering > 0 || b->q.empty()) return;
	std::vector<sk_job *> ms;
	std::vector<int64_t> rows;
	int64_t total = 0, tokens = 0;
	bool full = false;
	if (b->policy_rows == 0 && !b->saturated && b->alone()) {   /* (round 104) 'auto', a graph on one device: the cap goes straight to the rows waiting (the next
		 * power of two), not up from 8 in doublings, one measured pass at a time: a user's first run at 64 sequences ran passes of 8, 16, 32. (A
		 * pipeline's stages keep the doublings: the first stage's pass of all 15 rows left the slow stage a first row alone, pipeline_fixed_cost) */
		int64_t waiting = 0;
		for (sk_job *c : b->q) waiting += c->rows;
		if (waiting > b->cap_auto) {
			int64_t c = b->cap_auto;
			while (c < waiting && c < (int64_t(1) << 20)) c *= 2;
			b->cap_auto = c;
			b->max_rows = b->cap();
		}
	}
	/* (ternary round 12, issue #7) a graph on one device: decode steps and prompts' pieces take turns. After a prompt's pass the head is the
	 * oldest decode call (a token a row) if one waits, and a pass takes every call compatible with its head, past those that are not: a step's
	 * rows are not split by a prompt's call that came between them, and a decode step waits for one prompt piece at most, not for every piece
	 * queued (16 sequences decoding while prompts came: tokens 1.6 to 2.7 s apart at p99). Calls of different sequences are independent (a
	 * sequence has one call at a time), so their order is free. Elsewhere (a pipeline's stages): first come, first served, the batch ending at
	 * the first call that does not fit */
	auto decode_call = [](const sk_job *c) { return c->tokens <= std::max<int64_t>(1, c->rows); };
	const bool turns = b->alone();
	size_t head = 0;
	if (turns && b->after_prompt)
		for (size_t i = 0; i < b->q.size(); i++) if (decode_call(b->q[i])) { head = i; break; }
	std::vector<size_t> taken;
	bool skipped = head > 0;
	/* (a prompt's pass while sequences decode, the last pass theirs or their calls waiting: its piece alone, not the pieces of other prompts
	 * with it (a pass of max_batch_tokens: several seconds a decode step would wait); with none decoding, prompts' pieces of a size run together.
	 * Decoding callers of the last pass are not back yet when the next starts: their results are taken after it ends) */
	bool decoding = false;
	if (turns) {
		decoding = !b->after_prompt && b->passes > 0;
		for (size_t i = 0; i < b->q.size() && !decoding; i++) decoding = decode_call(b->q[i]);
	}
	for (size_t i = head; i < b->q.size(); i++) {
		sk_job *c = b->q[i];
		if (turns && decoding && !ms.empty() && !decode_call(ms[0])) { skipped = true; break; }
		if (!ms.empty() && (total + c->rows > b->max_rows || (b->max_tokens > 0 && tokens + c->tokens > b->max_tokens) || (b->fit_tokens > 0 && tokens + c->tokens >= b->fit_tokens))) {
			if (turns && !decode_call(ms[0]) && decode_call(c)) { skipped = true; continue; }   /* (a prompt's head: other prompts' calls of its size only) */
			full = true; break;
		}
		if (!ms.empty() && c->compat_with != ms[0]->serial) {   /* (once per head: every poll of a waiting call comes here, and the calls of a step
			                                                     * arrive one at a time; compatible() compares every input. Round 84: at 32 calls a step
			                                                     * that was a third of the host's time) */
			c->compat_ok = compatible(g, ms[0], c);
			c->compat_with = ms[0]->serial;
		}
		if (!ms.empty() && !c->compat_ok) {
			if (turns) { skipped = true; continue; }
			full = true; break;
		}
		ms.push_back(c); taken.push_back(i); rows.push_back(c->rows); total += c->rows; tokens += c->tokens;
	}
	if (skipped && !decode_call(ms[0])) full = true;   /* (a prompt's pass with other calls waiting: no gathering for it) */
	if (!full && total < b->max_rows && !(b->max_tokens > 0 && tokens >= b->max_tokens)
		&& b->should_wait(tokens, b->max_rows - total, b->max_tokens > 0 ? b->max_tokens - tokens : 0)) {   /* (round 103: the gather rule) */
		if (!b->wait_from) {
			b->wait_from = now_ns(); b->waits++;
			for (std::shared_ptr<Batcher> o : { b->prev.lock(), b->next.lock() })   /* (round 103: never, by the rule; counted for the tests) */
				if (o && o.get() != b && o->mu.try_lock()) { if (o->wait_from && !o->busy && !o->q.empty()) b->gather_with_other++; o->mu.unlock(); }
		}
		if (b->wake > 0 && b->wake != b->wake_set) { b->wake_set = b->wake; wake_at(bp, b->wake); }
		return;
	}
	if (b->wait_from) { b->wait_ns += now_ns() - b->wait_from; b->wait_from = 0; if (b->owed == 0 || ms.size() > 1) b->gathers++; }
	static const bool trace = getenv("SKEIN_BATCH_TRACE") != nullptr;   /* (stderr: each pass a queue starts, its rows, what it left waiting) */
	if (trace) { int64_t left = -total; for (sk_job *c : b->q) left += c->rows; std::shared_ptr<Batcher> u = b->prev.lock(); fprintf(stderr, "batch %p at %.3f ms: %lld rows (cap %lld), %lld left, %lld on their way; the stage before %p%s\n", (void *)b, now_ns() / 1e6, (long long)total, (long long)b->max_rows, (long long)left, (long long)b->owed, (void *)u.get(), u && b->up_pending() ? " has rows" : ""); }
	/* (round 103) or a full pass with rows due before it would end: they come to a remainder's pass of their own (a stage of 16 rows a pass in a
	 * pipeline of 17-row groups never left rows in its queue, never grew, and ran a 1-row pass a step) */
	b->beyond = full || (total >= b->max_rows && b->due_within(b->est(tokens)));
	if (head > 0) b->decode_first++;
	b->after_prompt = turns && !decode_call(ms[0]);
	for (size_t k = taken.size(); k-- > 0;) b->q.erase(b->q.begin() + (long)taken[k]);
	/* (archs round 6) rows padded up to the next power of two (at most the cap): a decode step's compositions of 1..8 calls compile (a node: 650 ms
	 * each) one plan per power of two, not one per count. Calls of one row and one token each (a decode step); the padding is copies of the first
	 * call, its outputs made and dropped, so that a pass of 3 calls and a padding row is the pass of 4 (a copy writes the slot the first writes, the same values: rows do not depend on each other) */
	const size_t real = ms.size();
	size_t padded = 0;
	if (real > 1 && total == (int64_t)real && tokens == total && batch_info(g).pad_ok) {
		int64_t bk = 1;
		while (bk < total) bk *= 2;
		if (bk <= b->max_rows) padded = (size_t)(bk - total);
	}
	if (padded) { rows.insert(rows.end(), padded, 1); b->padded_rows += padded; }
	sk_graph *g2 = ms.size() == 1 ? g : composed(g, b, ms[0]->req, rows);   /* (one call: the graph itself) */
	if (!g2) {
		std::string msg = std::string("dynamic batching: ") + last_error()->message;
		for (sk_job *m : ms) member_fail(m, msg.c_str());
		return;
	}
	/* the bindings: per call its batched inputs (renamed), the shared ones of the first call */
	const BatchInfo &bi = batch_info(g);
	std::vector<sk_binding> binds;
	if (ms.size() == 1) binds = ms[0]->binds;
	else for (size_t i = 0; i < g->ins.size(); i++) {
		if (bi.in_axis[i] < 0) {
			const sk_binding *x = job_binding(ms[0], i);
			if (x) binds.push_back(*x);
			continue;
		}
		if (b->renamed.size() < g->ins.size()) b->renamed.resize(g->ins.size());
		std::deque<std::string> &rn = b->renamed[i];
		while (rn.size() < ms.size() + padded) rn.push_back(g->in_names[i] + "#" + std::to_string(rn.size()));   /* (round 88: made once, not per launch) */
		for (size_t m = 0; m < ms.size() + padded; m++) {
			const sk_binding *x = job_binding(ms[m < ms.size() ? m : 0], i);
			sk_binding bd = *x;
			bd.name = rn[m].c_str();
			binds.push_back(bd);
		}
	}
	std::vector<DLManagedTensorVersioned *> into;   /* per call and output (a slot pool once): its destination, or NULL (a result) */
	if (!ms[0]->into.empty())
		for (size_t m = 0; m < ms.size(); m++)
			for (size_t k = 0; k < ms[m]->req.size(); k++) if (m == 0 || bi.out_axis[ms[m]->req[k]] != BATCH_POOL) into.push_back(ms[m]->into[k]);
	if (!into.empty())   /* (the padding's outputs: results, dropped) */
		for (size_t m = 0; m < padded; m++)
			for (size_t k = 0; k < ms[0]->req.size(); k++) if (bi.out_axis[ms[0]->req[k]] != BATCH_POOL) into.push_back(nullptr);
	std::vector<const char *> onames;   /* (one call: its outputs of the graph itself) */
	if (ms.size() == 1) for (uint32_t k : ms[0]->req) onames.push_back(g->out_names[k].c_str());
	sk_run_options o{ sizeof(sk_run_options), onames.empty() ? nullptr : onames.data(), onames.size(), into.empty() ? nullptr : into.data(), into.size(), 0 };
	sk_job *p = nullptr;
	std::shared_ptr<Batcher> hold = bp;
	b->busy = true;
	b->busy_since = now_ns();
	tl_bat = &hold; tl_members = &ms; tl_pass_rows = total; tl_pass_tokens = tokens;
	sk_status st = sk_run(g2, binds.data(), binds.size(), &o, &p);
	tl_pass_rows = tl_pass_tokens = 0;
	tl_bat = nullptr; tl_members = nullptr;
	if ((st == SK_E_OUT_OF_MEMORY || st == SK_E_DOES_NOT_FIT) && ms.size() > 1) {   /* (in a project the plan's refusal is SK_E_DOES_NOT_FIT: project_compile_failed()) */
		/* (ternary round 12, issue #7) a coalesced pass the device has not the memory for (its plan refused before it ran): its calls go back to
		 * the front of the queue, and passes of this queue compose fewer tokens from now on (half of it, each refusal halving again). A pass of
		 * eight prompts' chunks of the 27B (5325 tokens) failed every call with it: each caller's request ended with the error */
		b->busy = false;
		b->fit_tokens = std::max<int64_t>(1, tokens / 2 + 1);
		b->refused_splits++;
		b->q.insert(b->q.begin(), ms.begin(), ms.end());
		for (sk_job *q : b->q) chan_signal(q);
		return;
	}
	if (st != SK_OK) {
		b->busy = false;
		std::string msg = last_error()->message;
		for (sk_job *m : ms) member_fail(m, msg.c_str());
		for (sk_job *q : b->q) chan_signal(q);
		return;
	}
	b->runs++; b->calls += ms.size(); b->passes++; b->rows_run += (uint64_t)total;
	{
		int64_t done_at = now_ns() + (int64_t)b->est(tokens), eta = done_at + (int64_t)b->turn_ns;
		for (size_t m = 0; m < ms.size(); m++) {
			ms[m]->parent = p; ms[m]->member = m; ms[m]->owes = true; b->owe(ms[m], eta, ms[m]->rows, ms[m]->tokens);
			if (ms[m]->call) b->owe_at[ms[m]].onward = true;
		}
		for (sk_job *m : ms) {
			if (m->call && m->call->pipe && !m->piece) b->rows_unexpected += (uint64_t)m->rows;
			owe_next(m, done_at);   /* (round 103: the next stage expects these rows when this pass ends) */
		}
	}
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
	if (p && p->lease_wait) {   /* its run waits for its lease (a project's turn or memory): the calls' polls ask for it, as its own poll would. Round 60:
		                         * nobody polls the run itself, and two fibers on Stable Diffusion's graphs in a project waited for ever */
		lk.unlock();
		lease_pump(p);
		lk.lock();
		if (job_done(j)) return;
		p = j->parent;
	}
	if (!p || !job_done(p)) return;
	if (!p->passed_on) {   /* its pieces go on to the next stage as one: owed to it until each gets there (else the first one there runs alone) */
		p->passed_on = true;
		for (sk_job *m : p->members) {
			sk_job *c = m ? m->call : nullptr;
			if (!c || !c->pipe || !m->piece || m->piece->stage + 1 >= c->pipe->st.size()) continue;
			sk_graph *gn = c->pipe->st[m->piece->stage + 1].g;
			std::shared_ptr<Batcher> bn;
			{ std::lock_guard<std::mutex> gl(gn->hit_mu); bn = gn->batcher; }
			if (!bn) continue;
			std::lock_guard<std::recursive_mutex> bl(bn->mu);
			if (m->piece->owed_to == bn) { auto it = bn->owe_at.find(m->piece); if (it != bn->owe_at.end()) it->second.eta = now_ns(); continue; }   /* (expected since its pass started) */
			m->piece->owed_to = bn; bn->owe(m->piece, now_ns(), m->piece->rows, m->tokens > 0 ? m->tokens : m->piece->rows);
		}
	}
	if (!p->finished) { sk_job_state ps; sk_job_poll(p, &ps); clear_error(); }
	if (p->state == SK_JOB_DONE) {
		/* its results among the run's: one call, the graph's own outputs; several, per call its outputs (a slot pool once, among the first's) */
		const BatchInfo &bi = batch_info(j->graph);
		size_t nr = j->req.size(), np = 0, base = 0;
		for (uint32_t k : j->req) if (bi.out_axis[k] == BATCH_POOL && !j->into.empty()) np++;
		if (j->member > 0) base = nr + (j->member - 1) * (nr - np);
		for (size_t k = 0, q = 0; k < nr; k++) {
			bool pool = bi.out_axis[j->req[k]] == BATCH_POOL && !j->into.empty();
			if (j->member > 0 && pool) { j->results.push_back(nullptr); continue; }
			size_t at = base + (j->member > 0 ? q++ : k);
			DLManagedTensorVersioned *r = at < p->results.size() ? p->results[at] : nullptr;
			if (r) p->results[at] = nullptr;
			j->results.push_back(r);
		}
		if (!j->into.empty() && std::find(j->into.begin(), j->into.end(), nullptr) == j->into.end()) j->results.clear();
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
void batch_counts(sk_graph *g, uint64_t *runs, uint64_t *calls, uint64_t *passes, uint64_t *rows)
{
	std::shared_ptr<Batcher> b;
	{ std::lock_guard<std::mutex> gl(g->hit_mu); b = g->batcher; }
	*runs = *calls = 0;
	if (passes) *passes = 0;
	if (rows) *rows = 0;
	if (!b) return;
	std::lock_guard<std::recursive_mutex> bl(b->mu);
	*runs = b->runs; *calls = b->calls;
	if (passes) *passes = b->passes;
	if (rows) *rows = b->rows_run;
}

}

/* (round 103) a stage's queue measured, for stats: the share of the time since its first pass with a pass on the device, held back by the gather
 * rule, and neither (idle); its passes by rows; its measured pass times; its rows a pass now and where that comes from */
namespace sk {

std::string batch_detail(sk_graph *g, std::vector<sk_graph *> *composed)
{
	std::shared_ptr<Batcher> b;
	{ std::lock_guard<std::mutex> gl(g->hit_mu); b = g->batcher; }
	if (!b) return "";
	std::lock_guard<std::recursive_mutex> bl(b->mu);
	if (composed) for (auto &e : b->graphs) { sk_graph_retain(e.second); composed->push_back(e.second); }
	int64_t now = now_ns(), span = b->first_ns ? now - b->first_ns : 0, wait = b->wait_ns + (b->wait_from ? now - b->wait_from : 0);
	char buf[512];
	double busy = span > 0 ? std::min(1.0, (double)b->busy_ns / (double)span) : 0, held = span > 0 ? std::min(1.0 - busy, (double)wait / (double)span) : 0;
	snprintf(buf, sizeof buf, ",\"busy_share\":%.4f,\"gather_share\":%.4f,\"idle_share\":%.4f,\"busy_ms\":%.3f,\"span_ms\":%.3f,\"gather_waits\":%llu,\"gathered\":%llu,\"gathered_with_neighbour\":%llu", busy, held,
		span > 0 ? std::max(0.0, 1.0 - busy - held) : 0.0, b->busy_ns / 1e6, span / 1e6, (unsigned long long)b->waits, (unsigned long long)b->gathers, (unsigned long long)b->gather_with_other);
	std::string s = buf;
	s += ",\"batch_rows\":{";
	uint64_t np = 0, nr = 0;
	bool first = true;
	for (auto &e : b->sizes) { s += (first ? "\"" : ",\"") + std::to_string(e.first) + "\":" + std::to_string(e.second); first = false; np += e.second; nr += e.second * (uint64_t)e.first; }
	snprintf(buf, sizeof buf, "},\"mean_rows\":%.3f,\"compositions\":%zu,\"padded_rows\":%llu,\"rows_given_up\":%llu,\"rows_unexpected\":%llu,\"callers_expected\":%zu,\"pass_ms\":{", np ? (double)nr / (double)np : 0.0, b->graphs.size(), (unsigned long long)b->padded_rows, (unsigned long long)b->rows_given_up, (unsigned long long)b->rows_unexpected, b->back_q.size());   /* (callers_expected: the callers whose results were taken and who are waited for to come back: one that said it leaves is not (Project::leave())) */
	s += buf;
	first = true;
	for (auto &e : b->pass_ns) { snprintf(buf, sizeof buf, "%s\"%lld\":%.4f", first ? "" : ",", (long long)e.first, e.second.ns / 1e6); s += buf; first = false; }
	snprintf(buf, sizeof buf, "},\"rows_a_pass\":%lld,\"rows_a_pass_source\":\"%s\",\"turnaround_ms\":%.4f,\"decode_first\":%llu,\"refused_splits\":%llu,\"fit_tokens\":%lld", (long long)b->cap(),
		b->policy_rows > 0 ? (b->pass_rows_cap > 0 && b->pass_rows_cap < b->policy_rows ? "pass_rows" : "max_batch") : b->pass_rows_cap > 0 && b->pass_rows_cap < b->cap_auto ? "pass_rows" : b->saturated ? "measured" : "measured, growing",
		b->turn_ns / 1e6, (unsigned long long)b->decode_first, (unsigned long long)b->refused_splits, (long long)b->fit_tokens);
	return s + buf;
}

}

/* ---- pipelines ----
 * Dynamic batching runs at the level of pipeline stages. A graph whose calls are batched (batch.cpp) runs them through its pipeline: its stages in
 * order, each a graph of its own (a share of the model on one device) with its own coalescing queue (the Batcher of that graph) and its own limits
 * (max_batch, max_batch_tokens: the graph's settings, and the stage's own, config "stage.<index or device>.<key>"). A model on one device is a
 * pipeline of one stage, the graph itself.
 *
 * A call is a pipeline call: its rows travel in pieces, each piece carrying the call, its first row and its number of rows. At each stage:
 *   - a call that fits the stage's limits whole is held there until all its rows have arrived, then its pieces run as one pass (decode is
 *     memory-bound: one pass of 16 rows costs about what a pass of 2 does);
 *   - a larger call runs in passes of at most the limit, a piece handed on to the next stage as soon as its pass is done;
 *   - the stage's queue merges whatever is waiting, pieces of any calls, first come first served, within its limits;
 *   - holding never idles the stage: the pieces of other calls run meanwhile.
 * The rows come together only at the exit: per requested output, by their place in the call, in the caller's order. A sequence has at most one
 * step in flight (token n + 1 needs token n), so per-stage FIFO queues suffice; one sequence's decode never overlaps across stages, only prefill
 * chunks and other sequences fill the gaps. Slot pools are per stage (each stage's graph reads and writes the pools of its own layers). */

namespace sk {

Pipeline::~Pipeline() { for (PStage &s : st) if (s.own) sk_graph_release(s.g); }

/* the value of a backend option (quotes removed), or "" */
static std::string option_value(const sk_graph *g, const char *key)
{
	size_t n = strlen(key);
	for (const std::string &o : g->options) if (!o.compare(0, n, key) && o.size() > n && o[n] == '=') {
		std::string v = o.substr(n + 1);
		if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
		return v;
	}
	return "";
}

/* g's pipeline, made at its first batched call (the inputs decide a placement's unknown sizes): the stages of its placement, or g itself */
static std::shared_ptr<Pipeline> pipeline_of(sk_graph *g, const sk_binding *inputs, size_t n)
{
	{ std::lock_guard<std::mutex> hl(g->hit_mu); if (g->pipeline) return g->pipeline; }   /* (item ii: without g->mu, which a compile may hold) */
	std::lock_guard<std::recursive_mutex> lk(g->mu);
	{ std::lock_guard<std::mutex> hl(g->hit_mu); if (g->pipeline) return g->pipeline; }
	auto pl = std::make_shared<Pipeline>();
	if (placement_requested(g->options) && !pipeline_split(g, inputs, n, *pl)) return nullptr;
	if (pl->st.empty()) pl->st.push_back(PStage{ g, false, option_value(g, "device") });
	std::lock_guard<std::mutex> hl(g->hit_mu);
	g->pipeline = pl;
	return pl;
}

/* a view of rows [start, start + n) of t along `axis` (axis < 0: all of t); keep: the shared tensor the view holds a reference to */
static DLManagedTensorVersioned *row_view(const DLManagedTensorVersioned *t, int axis, int64_t start, int64_t n, RcT *keep)
{
	if (keep) keep->rc++;
	DLManagedTensorVersioned *v = view_of(t, keep ? rct_release : noop_release, keep);
	if (axis >= 0 && axis < v->dl_tensor.ndim) {
		DLTensor &d = v->dl_tensor;
		d.byte_offset += (uint64_t)(start * d.strides[axis]) * ((d.dtype.bits * d.dtype.lanes + 7) / 8);
		d.shape[axis] = n;
	}
	return v;
}

/* a piece's rows [k, rows) as a new piece; p keeps [0, k) */
static Piece *piece_split(sk_job *j, Piece *p, int64_t k)
{
	j->pieces.emplace_back(new Piece());
	Piece *q = j->pieces.back().get();
	q->start = p->start + k; q->rows = p->rows - k; q->stage = p->stage;
	for (auto &e : p->vals) {
		Rows r = e.second;
		r.b->rc++;
		r.off += k; r.n -= k;
		q->vals[e.first] = r;
		e.second.n = k;
	}
	p->rows = k;
	return q;
}

/* the outputs of each stage's graph that a call of these requested outputs computes (made once per set) */
static const std::vector<std::vector<std::pair<uint32_t, int>>> &stage_outputs(sk_graph *g, Pipeline &pl, const std::vector<uint32_t> &req)
{
	std::lock_guard<std::mutex> lk(pl.mu);
	auto it = pl.outs.find(req);
	if (it != pl.outs.end()) return it->second;
	std::vector<std::vector<std::pair<uint32_t, int>>> v(pl.st.size());
	for (size_t s = 0; s < pl.st.size(); s++) {
		sk_graph *sg = pl.st[s].g;
		if (sg == g) { for (size_t k = 0; k < req.size(); k++) v[s].push_back({ req[k], (int)k }); continue; }
		for (uint32_t o = 0; o < sg->out_names.size(); o++) {
			const std::string &nm = sg->out_names[o];
			if (nm[0] == '#') { auto lr = pl.last_reader.find(nm); if (lr != pl.last_reader.end() && lr->second > s) v[s].push_back({ o, -1 }); continue; }
			for (size_t k = 0; k < req.size(); k++) if (g->out_names[req[k]] == nm) { v[s].push_back({ o, (int)k }); break; }
		}
	}
	return pl.outs.emplace(req, std::move(v)).first->second;
}

/* (round 103) m, the run of a piece of a pipeline call, started its pass: the next stage expects its rows at `eta` (the gather rule there may wait
 * for them); paid when the piece arrives there (piece_done) */
static void owe_next(sk_job *m, int64_t eta)
{
	sk_job *c = m ? m->call : nullptr;
	if (c && c->pipe && m->piece && c->pipe->st.size() > 1 && m->piece->stage + 1 == c->pipe->st.size() && c->owes && c->bat) {
		/* (round 103) a pipeline call in a pass of its last stage: the first stage may wait for it from now (its rows' end known). Tried, not
		 * taken: the last stage's lock is held here, and the first stage's is taken before a later one's elsewhere */
		Batcher *b0 = c->bat.get();
		if (b0->mu.try_lock()) {
			std::lock_guard<std::recursive_mutex> l0(b0->mu, std::adopt_lock);
			auto it = b0->owe_at.find(c);
			if (it != b0->owe_at.end() && it->second.ring) { it->second.live = true; it->second.eta = std::max(it->second.live ? it->second.eta : 0, eta); }
		}
	}
	if (!c || !c->pipe || !m->piece || m->piece->stage + 1 >= c->pipe->st.size() || m->piece->owed_to) return;
	sk_graph *gn = c->pipe->st[m->piece->stage + 1].g;
	std::shared_ptr<Batcher> bn;
	{ std::lock_guard<std::mutex> gl(gn->hit_mu); bn = gn->batcher; }
	if (!bn) return;
	std::lock_guard<std::recursive_mutex> bl(bn->mu);
	if (bn->prev.expired()) {
		sk_graph *gs = c->pipe->st[m->piece->stage].g;
		std::shared_ptr<Batcher> bs;
		{ std::lock_guard<std::mutex> gl(gs->hit_mu); bs = gs->batcher; }
		bn->prev = bs;
		if (bs && bs.get() != bn.get() && bs->mu.try_lock()) { bs->next = bn; bs->mu.unlock(); }
	}
	m->piece->owed_to = bn;
	bn->owe(m->piece, eta, m->piece->rows, m->tokens > 0 ? m->tokens : m->piece->rows);
}

/* the run of piece p in its stage (a call of the stage's graph); `queue`: it waits in the stage's queue even when the device is free (a group of
 * pieces that are to run as one) */
static sk_status piece_submit(sk_job *j, Piece *p, bool queue)
{
	Pipeline &pl = *j->pipe;
	const PStage &ps = pl.st[p->stage];
	sk_graph *sg = ps.g;
	const BatchInfo &bi = batch_info(sg);
	bool whole = p->start == 0 && p->rows == j->rows;
	std::vector<sk_binding> binds;
	if (sg == j->graph && whole) binds = j->binds;   /* (a call through one stage: its own bindings; a model has hundreds) */
	else if (j->bind_at.empty()) for (const sk_binding &b : j->binds) j->bind_at.emplace(b.name, &b);
	binds.reserve(sg->ins.size());
	for (size_t i = 0; i < sg->ins.size() && !(sg == j->graph && whole); i++) {
		const std::string &nm = sg->in_names[i];
		sk_binding bd;
		bd.name = nm.c_str();
		if (nm[0] == '#') {   /* a hand-over from an earlier stage */
			auto it = p->vals.find(nm);
			if (it == p->vals.end()) return fail(SK_E_INTERNAL, "pipeline: stage %zu reads %s, which no earlier stage handed over", p->stage, nm.c_str());
			const Rows &r = it->second;
			bool all = r.off == 0 && r.axis < r.b->t->dl_tensor.ndim && r.n == r.b->t->dl_tensor.shape[r.axis];
			bd.value.kind = SK_OPERAND_TENSOR;
			if (all) bd.value.u.tensor = r.b->t;
			else { p->views.push_back(row_view(r.b->t, r.axis, r.off, r.n, r.b)); bd.value.u.tensor = p->views.back(); }
		} else {
			auto at = j->bind_at.find(nm);
			const sk_binding *x = at == j->bind_at.end() ? nullptr : at->second;
			if (!x) continue;   /* (missing: the stage's run says so) */
			bd = *x;
			if (!whole && x->value.kind == SK_OPERAND_TENSOR && bi.in_axis[i] >= 0) { p->views.push_back(row_view(x->value.u.tensor, bi.in_axis[i], p->start, p->rows, nullptr)); bd.value.u.tensor = p->views.back(); }
		}
		binds.push_back(bd);
	}
	const auto &outs = stage_outputs(j->graph, pl, j->req)[p->stage];
	std::vector<const char *> on;
	std::vector<DLManagedTensorVersioned *> into;
	bool any = false;
	p->names.clear();
	for (const auto &o : outs) {
		p->names.push_back(sg->out_names[o.first]);
		DLManagedTensorVersioned *d = o.second >= 0 && !j->into.empty() ? j->into[(size_t)o.second] : nullptr;
		int a = bi.out_axis[o.first];
		if (d && a >= 0 && !whole) { p->views.push_back(row_view(d, a, p->start, p->rows, nullptr)); d = p->views.back(); }
		into.push_back(d);
		if (d) any = true;
	}
	for (const std::string &s : p->names) on.push_back(s.c_str());
	sk_run_options o{ sizeof(sk_run_options), on.data(), on.size(), any ? into.data() : nullptr, any ? into.size() : 0, j->min_ns };
	tl_call = j; tl_piece = p; tl_stage = (int)p->stage; tl_device = ps.device.empty() ? nullptr : ps.device.c_str(); tl_queue = queue;
	sk_status st = sk_run(sg, binds.data(), binds.size(), &o, &p->sub);
	tl_call = nullptr; tl_piece = nullptr; tl_stage = 0; tl_device = nullptr; tl_queue = false;
	if (st == SK_OK && !p->sub->queued) {   /* (round 103) it runs now: the next stage expects its rows when its pass ends */
		std::shared_ptr<Batcher> b;
		{ std::lock_guard<std::mutex> gl(sg->hit_mu); b = sg->batcher; }
		double t = 0;
		if (b) { std::lock_guard<std::recursive_mutex> bl(b->mu); t = b->est(p->sub->tokens > 0 ? p->sub->tokens : p->rows); }
		owe_next(p->sub, now_ns() + (int64_t)t);
	}
	if (st == SK_OK && j->backend.empty()) j->backend = sk_job_backend(p->sub);
	return st;
}

/* (round 103) max_batch 'auto': the rows a pass of g's queue takes now (measured), 8 before its first pass */
static int64_t auto_rows(sk_graph *g)
{
	std::shared_ptr<Batcher> b;
	{ std::lock_guard<std::mutex> gl(g->hit_mu); b = g->batcher; }
	if (!b) return 8;
	std::lock_guard<std::recursive_mutex> bl(b->mu);
	return b->cap();
}

/* the rows a stage takes in one pass (its limits), and whether its runs coalesce at all */
static int64_t stage_cap(sk_job *j, size_t s)
{
	const PStage &ps = j->pipe->st[s];
	int64_t rows = 0, tokens = 0;
	if (!batch_policy(ps.g, &rows, &tokens, (int)s, ps.device.empty() ? nullptr : ps.device.c_str())) return INT64_MAX;   /* (off: a call runs whole) */
	if (rows == 0) rows = auto_rows(ps.g);
	int64_t per = j->rows > 0 ? std::max<int64_t>(1, j->tokens / j->rows) : 1;
	if (tokens > 0) rows = std::min(rows, std::max<int64_t>(1, tokens / per));
	return std::max<int64_t>(1, rows);
}

/* piece p reached its stage: held until the rest of its call has (a call that fits the stage whole: one pass), else run in passes of the stage's
 * limit as soon as there are that many rows; false after fail() */
static bool piece_arrive(sk_job *j, Piece *p)
{
	size_t s = p->stage;
	int64_t cap = stage_cap(j, s);
	std::vector<Piece *> &h = j->held[s];
	j->arrived[s] += p->rows;
	h.push_back(p);
	std::vector<std::vector<Piece *>> groups;
	bool last = j->arrived[s] == j->rows;
	if (j->rows <= cap) {
		if (last) { groups.push_back(h); h.clear(); }
	} else {
		int64_t n = 0;
		for (Piece *x : h) n += x->rows;
		while (n >= cap) {   /* a pass of exactly `cap` rows: the held pieces in order, the last one split */
			std::vector<Piece *> g;
			int64_t got = 0;
			while (got < cap) {
				Piece *x = h.front();
				if (got + x->rows > cap) h.front() = piece_split(j, x, cap - got);
				else h.erase(h.begin());
				got += x->rows;
				g.push_back(x);
			}
			groups.push_back(g);
			n -= cap;
		}
		if (last && !h.empty()) { groups.push_back(h); h.clear(); }
	}
	for (auto &g : groups) {
		for (Piece *x : g) if (piece_submit(j, x, g.size() > 1) != SK_OK) return false;
		if (g.size() > 1 && g[0]->sub && g[0]->sub->queued) member_pump(g[0]->sub);   /* (the group runs as one when the device is free) */
	}
	return true;
}

static void piece_done(Piece *p)
{
	if (p->owed_to) {
		std::shared_ptr<Batcher> b = std::move(p->owed_to);
		std::lock_guard<std::recursive_mutex> bl(b->mu);
		b->paid(p);
		if (!b->q.empty()) chan_signal(b->q.front());
	}
	if (p->sub) { sk_job_release(p->sub); p->sub = nullptr; }
	for (DLManagedTensorVersioned *v : p->views) v->deleter(v);
	p->views.clear();
}

/* the results of the call: per requested output without a destination, its pieces' rows in order (one piece of all rows: its tensor) */
static bool pipe_assemble(sk_job *j)
{
	std::vector<Piece *> ps;
	for (auto &p : j->pieces) ps.push_back(p.get());
	std::sort(ps.begin(), ps.end(), [](Piece *a, Piece *b) { return a->start < b->start; });
	for (size_t k = 0; k < j->req.size(); k++) {
		if (!j->into.empty() && j->into[k]) { j->results.push_back(nullptr); continue; }
		const std::string &nm = j->onames[k];
		std::vector<Rows> rs;
		for (Piece *p : ps) { auto it = p->vals.find(nm); if (it == p->vals.end()) return fail(SK_E_INTERNAL, "pipeline: no rows of output '%s'", nm.c_str()), false; rs.push_back(it->second); }
		if (rs.size() == 1 || rs[0].axis < 0) {
			const Rows &r = rs[0];
			bool all = r.axis < 0 || (r.off == 0 && r.n == r.b->t->dl_tensor.shape[r.axis]);
			if (all && r.b->rc.load() == 1) { j->results.push_back(r.b->t); r.b->t = nullptr; }   /* (its own: handed over) */
			else j->results.push_back(row_view(r.b->t, all ? -1 : r.axis, r.off, r.n, r.b));
			continue;
		}
		/* the rows of several pieces: concatenated along the output's batch axis (a graph of its own, on the backend of the stage that made them) */
		sk_graph *last = j->pipe->st.back().g;
		sk_context *ctx = last->ctx;
		sk_op_id concat_op;
		if (sk_op_lookup(ctx, "concat", &concat_op) != SK_OK) return false;
		std::vector<sk_operand> vs;
		std::vector<sk_expr *> made;
		std::vector<std::string> inames;
		std::vector<sk_binding> binds;
		std::vector<DLManagedTensorVersioned *> views;
		inames.reserve(rs.size());
		bool ok = true;
		for (size_t q = 0; q < rs.size() && ok; q++) {
			DLManagedTensorVersioned *t = row_view(rs[q].b->t, rs[q].axis, rs[q].off, rs[q].n, rs[q].b);
			views.push_back(t);
			const DLTensor &d = t->dl_tensor;
			sk_dtype dt;
			std::vector<sk_dim> dims(d.ndim);
			for (int a = 0; a < d.ndim; a++) dims[a] = sk_dim{ d.shape[a], nullptr, nullptr };
			inames.push_back("p" + std::to_string(q));
			sk_expr *in = nullptr;
			ok = sk_dtype_from_dlpack(d.dtype, &dt) == SK_OK && sk_input(ctx, inames.back().c_str(), dt, d.ndim, dims.data(), &in) == SK_OK;
			if (!ok) break;
			made.push_back(in);
			sk_operand v; v.kind = SK_OPERAND_EXPR; v.u.expr = in; vs.push_back(v);
			sk_binding bd; bd.name = inames.back().c_str(); bd.value.kind = SK_OPERAND_TENSOR; bd.value.u.tensor = t; binds.push_back(bd);
		}
		sk_expr *cat = nullptr;
		sk_attr at; at.name = "axis"; at.kind = SK_ATTR_INT; at.u.i = rs[0].axis;
		if (ok) ok = sk_apply(ctx, concat_op, vs.data(), vs.size(), &at, 1, &cat, 1) == SK_OK;
		sk_graph *gc = ok ? graph_with_outputs(last, { nm }, { cat }) : nullptr;
		for (sk_expr *e : made) release(e);
		DLManagedTensorVersioned *r = nullptr;
		if (gc) {
			gc->batch_member = true;
			gc->config = last->config;
			sk_run_options o{ sizeof(sk_run_options), nullptr, 0, nullptr, 0, INT64_MAX };
			ok = sk_run_sync(gc, binds.data(), binds.size(), &o, &r, 1) == SK_OK;
			sk_graph_release(gc);
		} else ok = false;
		for (DLManagedTensorVersioned *v : views) v->deleter(v);
		if (!ok) return false;
		j->results.push_back(r);
	}
	return true;
}

static void pipe_fail(sk_job *j, sk_status st, const char *msg, const char *detail)
{
	std::string m = msg ? msg : "", d = detail ? detail : "";
	for (auto &p : j->pieces) piece_done(p.get());
	set_failed(j, st != SK_OK ? st : SK_E_BACKEND, m.c_str(), detail ? d.c_str() : nullptr);
	j->finished = true;
	if (j->owes) owe_paid(j);
	j->done.store(1, std::memory_order_release);
	if (j->rfd >= 0) chan_signal(j);
}

/* a pipeline call: its pieces whose runs are done go on to the next stage (or out); the results when every row is out. On the polling thread */
static void pipe_pump(sk_job *j)
{
	if (j->finished) return;
	if (j->rfd >= 0) {   /* drained before the pieces are looked at: a signal after this leaves it readable */
		uint8_t buf[64];
		while (read(j->rfd, buf, j->one_fd ? 8 : sizeof buf) > 0) {}
	}
	size_t S = j->pipe->st.size();
	for (bool progress = true; progress;) {
		progress = false;
		std::vector<Piece *> on;
		for (auto &p : j->pieces) if (p->sub) on.push_back(p.get());
		for (Piece *p : on) {
			sk_job_state st;
			sk_job_poll(p->sub, &st);
			clear_error();
			if (st == SK_JOB_RUNNING || st == SK_JOB_NEEDS_HOST) continue;
			progress = true;
			if (st != SK_JOB_DONE) { pipe_fail(j, p->sub->err.status, p->sub->err.message, p->sub->err.detail); return; }
			/* its results: hand-overs and outputs without a destination, kept as rows of the call */
			bool fresh = false;
			for (DLManagedTensorVersioned *d : p->sub->into) if (!d) fresh = true;
			if (p->sub->into.empty() || fresh) {
				std::vector<DLManagedTensorVersioned *> rs(p->names.size(), nullptr);
				if (sk_job_results(p->sub, rs.data(), rs.size()) != SK_OK) { pipe_fail(j, last_status(), last_error()->message, nullptr); return; }
				const BatchInfo &bi = batch_info(j->pipe->st[p->stage].g);
				const auto &outs = stage_outputs(j->graph, *j->pipe, j->req)[p->stage];
				for (size_t k = 0; k < rs.size(); k++) {
					if (!rs[k]) continue;
					if (p->names[k][0] == '#' && !device_is_host(rs[k]->dl_tensor.device)) {   /* a hand-over in device memory (a backend without host results): through the host */
						DLManagedTensorVersioned *h = nullptr;
						if (sk_transfer(nullptr, rs[k], "cpu", &h) != SK_OK) { for (size_t q = k; q < rs.size(); q++) if (rs[q] && rs[q]->deleter) rs[q]->deleter(rs[q]); pipe_fail(j, last_status(), last_error()->message, nullptr); return; }
						if (rs[k]->deleter) rs[k]->deleter(rs[k]);
						rs[k] = h;
					}
					Rows r;
					r.b = new RcT(rs[k]);
					r.axis = bi.out_axis[outs[k].first];
					r.n = p->rows;
					auto old = p->vals.find(p->names[k]);
					if (old != p->vals.end()) rct_release(old->second.b);
					p->vals[p->names[k]] = r;
				}
			}
			piece_done(p);
			p->stage++;
			if (p->stage == 1 && S > 1 && !j->owes && j->arrived[0] == j->rows && std::all_of(j->pieces.begin(), j->pieces.end(), [](const std::unique_ptr<Piece> &q) { return q->stage > 0; })) {
				/* the call is through the first stage: owed to it until its caller takes the results. The caller comes back with its next call, and
				 * the first stage waits for the calls on their way (unless it has a full pass): they run as one, rather than in groups that chase each
				 * other through the stages and never join again (Batcher::owed, across the pipeline) */
				sk_graph *g0 = j->pipe->st[0].g;
				std::shared_ptr<Batcher> b0;
				{ std::lock_guard<std::mutex> gl(g0->hit_mu); b0 = g0->batcher; }
				if (b0) {   /* (round 103) expected back when it has been through the later stages (their measured passes) and its caller's turnaround */
					double rest = 0;
					for (size_t s = 1; s < S; s++) {
						sk_graph *gs = j->pipe->st[s].g;
						std::shared_ptr<Batcher> bs;
						{ std::lock_guard<std::mutex> gl(gs->hit_mu); bs = gs->batcher; }
						if (bs) { std::lock_guard<std::recursive_mutex> bl(bs->mu); rest += bs->est(j->tokens); }
					}
					std::lock_guard<std::recursive_mutex> bl(b0->mu);
					j->bat = b0; j->owes = true;
					b0->owe(j, now_ns() + (int64_t)(rest + b0->turn_ns), j->rows, j->tokens);
					b0->owe_at[j].ring = true;
					b0->owe_at[j].live = false;   /* (waited for once its rows are in a pass of the last stage: owe_next()) */
				}
			}
			for (auto it = p->vals.begin(); it != p->vals.end();) {   /* hand-overs that no later stage reads */
				auto lr = it->first[0] == '#' ? j->pipe->last_reader.find(it->first) : j->pipe->last_reader.end();
				if (it->first[0] == '#' && (lr == j->pipe->last_reader.end() || lr->second < p->stage)) { rct_release(it->second.b); it = p->vals.erase(it); }
				else ++it;
			}
			if (p->stage < S && !piece_arrive(j, p)) { pipe_fail(j, last_status(), last_error()->message, last_error()->detail); return; }
		}
	}
	for (auto &p : j->pieces) if (p->stage < S) return;
	if (!pipe_assemble(j)) { pipe_fail(j, last_status() != SK_OK ? last_status() : SK_E_BACKEND, last_error()->message, last_error()->detail); return; }
	j->state = SK_JOB_DONE;
	j->finished = true;
	if (j->owes && j->bat && j->pipe && j->pipe->st.size() > 1) {   /* (round 103) its caller is expected back at the first stage with its next call */
		std::lock_guard<std::recursive_mutex> bl(j->bat->mu);
		auto it = j->bat->owe_at.find(j);
		if (it != j->bat->owe_at.end() && it->second.ring) j->bat->back_q.push_back({ now_ns(), j->rows, j->tokens });
	}
	if (j->owes) owe_paid(j);   /* (its caller polls: it has the results) */
	j->done.store(1, std::memory_order_release);
	if (j->rfd >= 0) chan_signal(j);
}

/* a call of g whose rows are batched: through g's pipeline */
static sk_status pipe_start(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, const std::vector<DLManagedTensorVersioned *> &into,
	int64_t min_ns, sk_job **out)
{
	std::shared_ptr<Pipeline> pl = pipeline_of(g, inputs, ninputs);
	if (!pl) return last_status();
	sk_job *j = new sk_job;
	j->ctx = g->ctx;
	sk_context_retain(g->ctx);
	j->pid = my_pid();
	j->graph = g;
	sk_graph_retain(g);
	j->async = true;
	j->pipe = pl;
	j->req = req;
	j->into = into;
	j->min_ns = min_ns;
	for (uint32_t k : req) j->onames.push_back(g->out_names[k]);
	j->bnames.reserve(ninputs);
	for (size_t i = 0; i < ninputs; i++) { j->bnames.push_back(inputs[i].name ? inputs[i].name : ""); j->binds.push_back(inputs[i]); j->binds.back().name = j->bnames.back().c_str(); }
	j->rows = call_rows(g, j->binds);
	if (j->rows < 0) {   /* (the batched inputs disagree, or one is missing: the run of the graph says how) */
		j->rows = 1;
		j->tokens = 1;
	} else j->tokens = call_tokens(g, j->binds, j->rows);
	j->held.resize(pl->st.size());
	j->arrived.assign(pl->st.size(), 0);
	j->pieces.emplace_back(new Piece());
	Piece *p = j->pieces.back().get();
	p->rows = j->rows;
	register_job(g->ctx, j);
	if (pl->st.size() > 1) {   /* (round 103) a caller back: the oldest call expected back is here (its turnaround measured) */
		sk_graph *g0 = pl->st[0].g;
		std::shared_ptr<Batcher> b0;
		{ std::lock_guard<std::mutex> gl(g0->hit_mu); b0 = g0->batcher; }
		if (b0) {
			std::lock_guard<std::recursive_mutex> bl(b0->mu);
			if (!b0->back_q.empty()) {
				double t = (double)(now_ns() - b0->back_q.front().ready);
				b0->back_dev = b0->back_ns == 0 ? 0 : 0.8 * b0->back_dev + 0.2 * std::fabs(t - b0->back_ns);
				b0->back_ns = b0->back_ns == 0 ? t : 0.8 * b0->back_ns + 0.2 * t;
				b0->back_q.pop_front();
			}
		}
	}
	if (!piece_arrive(j, p)) {   /* (the first stage's run did not start: the error of sk_run) */
		sk_status st = last_status();
		std::string m = last_error()->message, d = last_error()->detail ? last_error()->detail : "";
		bool hd = last_error()->detail != nullptr;
		for (auto &q : j->pieces) piece_done(q.get());
		job_free(j);
		return fail_detail(st != SK_OK ? st : SK_E_BACKEND, m.c_str(), hd ? d.c_str() : nullptr);
	}
	pipe_pump(j);
	*out = j;
	return SK_OK;
}

void ctl_own_results(sk_job *j, const std::function<DLManagedTensorVersioned *(const DLManagedTensorVersioned *)> &f)
{
	if (!j->finished || !j->rp.b) return;
	for (size_t i = 0; i < j->results.size() && i < j->rp.b->amap.size(); i++) {
		const Alias &al = j->rp.b->amap[i];
		if (al.kind != ALIAS_INPUT || !j->results[i]) continue;
		DLManagedTensorVersioned *v = f(j->rp.ins[(size_t)al.idx]);
		if (!v) continue;
		if (j->results[i]->deleter) j->results[i]->deleter(j->results[i]);
		j->results[i] = v;
	}
}

}

/* ---- the C API ---- */

extern "C" {

/* a run whose lease was granted: started asynchronously when it is worth it, else run here (the job is done on return); SK_OK with the job's state
 * set, or an error before anything started (the job is not freed) */
static sk_status run_start(sk_job *j)
{
	if (!tl_measuring && !j->live_counted) { j->live_counted = true; runs_live++; run_starts++; }   /* (item ii: kernel timing waits for a quiet moment; a measurement's own runs are not other work) */
	sk_graph *g = j->graph;
	std::shared_ptr<Batcher> hold = j->lease_hold;
	int64_t min_ns = j->min_ns;
	sk_status st;
	if (hold) {   /* (a call run straight away, the device idle: a pass as launch()'s; ternary round 12: a prompt's, the decode rows go next) */
		std::lock_guard<std::recursive_mutex> bl(hold->mu);
		hold->passes++; hold->rows_run += (uint64_t)j->lease_rows;
		hold->after_prompt = hold->alone() && j->lease_tokens > std::max<int64_t>(1, j->lease_rows);
	}
	if (hold || j->bat) { j->t_start = now_ns(); if (!j->pass_rows) { j->pass_rows = j->lease_rows; j->pass_tokens = j->lease_tokens; } }
	{
		const sk_backend &b = j->rp.c->be->b;
		bool go_async = b.run_async && j->rp.c->prog->p.noutputs && j->rp.b->nruns.load() > 0 && (uint64_t)j->rp.b->avg_ns.load() >= (uint64_t)min_ns && min_ns != INT64_MAX;

		if (go_async && j->rfd < 0 && !chan_open(j)) return fail(SK_E_IO, "Cannot create the completion channel of a job");
		if (go_async) register_job(g->ctx, j);   /* only work in flight needs finding at request end or fork */
		if (go_async) {
			j->async = true;
			clear_error();
			for (size_t k = 0; k < j->outs.size(); k++) j->outs[k] = j->dst[k];   /* the slots the backend fills (or the destinations it writes) */
			if (hold && !j->owes) { std::lock_guard<std::recursive_mutex> bl(hold->mu); hold->busy = true; hold->busy_since = j->t_start; j->bat = hold; j->owes = true; hold->owe(j, j->t_start + (int64_t)(hold->est(j->pass_tokens) + hold->turn_ns), j->pass_rows, j->pass_tokens); if (j->call) hold->owe_at[j].onward = true; }
			RunGraph rg(j->rp.g);
			if (j->rp.c->front) {   /* round 67: the rows looked up now; held by the job until the run completes */
				if ((st = lookup_front_prepare(j->rp.c->front, j->rp.params.data(), j->rp.ins.data(), j->rp.b->scalars.data(), j->rp.fr)) == SK_OK)
					st = b.run_async(b.state, j->rp.c->plan, j->rp.fr->params.data(), j->rp.fr->ins.data(), j->rp.fr->scalars.data(), j->outs.data(), &j->done_c);
			} else
			st = b.run_async(b.state, j->rp.c->plan, j->rp.params.data(), j->rp.ins.data(), j->rp.b->scalars.data(), j->outs.data(), &j->done_c);
			if (st == SK_OK) return SK_OK;
			for (auto &o : j->outs) o = nullptr;
			if (j->lease.p && st != SK_E_UNSUPPORTED) lease_end(j->lease, g);   /* (handed back, SK_E_UNSUPPORTED: kept, it runs synchronously below) */
			if (j->bat) {   /* it did not start: the device is free */
				std::lock_guard<std::recursive_mutex> bl(j->bat->mu);
				j->bat->busy = false;
				if (j->owes) { j->owes = false; j->bat->paid(j); }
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
				return SK_OK;
			}
		}
		/* synchronously: the job is done when sk_run returns */
		bool wrote = false;
		const int64_t own = j->live_counted ? 1 : 0;   /* (perf2: a compile inside it is not beside other work, CompilingInRun) */
		tl_runs_here += own;
		st = run_sync(j->rp, j->into.empty() ? nullptr : j->dst.data(), j->outs.data(), &wrote);
		tl_runs_here -= own;
		if (Batcher *bb = hold ? hold.get() : j->bat.get()) { std::lock_guard<std::recursive_mutex> bl(bb->mu); int64_t t = now_ns(); bb->record(j->pass_rows, j->pass_tokens, j->t_start, t); bb->last_end = t; }
		if (j->lease.p) lease_end(j->lease, g);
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
	return SK_OK;
}

extern "C++" {
/* a waiting job's run went here (synchronously) or will not run: the device it held for its calls is free again, and they look */
static void lease_settled(sk_job *j)
{
	if (j->bat) {
		std::lock_guard<std::recursive_mutex> bl(j->bat->mu);
		j->bat->busy = false;
		if (j->owes && j->members.empty()) { j->owes = false; j->bat->paid(j); }   /* (a piece's run: it owes nothing now) */
		for (sk_job *q : j->bat->q) chan_signal(q);
		for (sk_job *m : j->members) if (m) chan_signal(m);
	}
	chan_signal(j);
}

static void lease_fail(sk_job *j, sk_status st, const char *msg, const char *detail)
{
	if (j->lease_tok) lease_unwait(j->graph, j->lease_tok);
	j->lease_wait = false;
	set_failed(j, st, msg, detail);
	j->finished = true;
	j->done.store(1, std::memory_order_release);
	lease_settled(j);
}

/* a job that waits for its lease, when its channel was readable: asks again; granted, its run starts (or runs here) */
static void lease_pump(sk_job *j)
{
	if (!j->lease_wait || job_done(j)) return;
	chan_drain(j);
	bool wait = false;
	sk_status st = lease_begin(j->graph, j->rp, j->lease, j, &j->lease_tok, &wait);
	if (st == SK_OK && wait) return;
	if (st != SK_OK) { lease_fail(j, st, last_error()->message, last_error()->detail); return; }
	lease_unwait(j->graph, j->lease_tok);   /* (no wake reaches it from here on) */
	j->lease_wait = false;
	st = run_start(j);
	if (st != SK_OK) { if (j->lease.p) lease_end(j->lease, j->graph); lease_fail(j, st, last_error()->message, last_error()->detail); return; }
	if (j->finished) lease_settled(j);   /* (it ran here) */
}

/* the project wakes a waiting job (any thread, the job held alive by its wake token): its channel, and its coalesced run's calls, which poll it
 * (while it waits its calls wait for it: they are there; not under the batcher's lock, which a poll that gives the token back may hold) */
static void lease_wake_job(void *p)
{
	sk_job *j = (sk_job *)p;
	for (sk_job *m : j->members) if (m) chan_signal(m);
	chan_signal(j);
}
static const bool lease_wake_set = (sk::lease_wake = lease_wake_job, true);
}

extern "C++" {
/* (ternary round 9) the destinations a backend writes as they are, and which results go into the memory of the inputs (item ii: a function of the
 * job, so that a run prepared on the compile thread places them on the caller's thread too) */
static void place_dst(sk_graph *g, sk_job *j)
{
	uint32_t nc = j->rp.c->prog->p.noutputs;
	if (!j->into.empty()) {
		Compiled *cc = j->rp.c.get();
		std::call_once(cc->out_once, [cc] {
			const sk_program &pp = cc->prog->p;
			cc->out_types.resize(pp.noutputs);
			for (uint32_t k = 0; k < pp.noutputs; k++) {
				const sk_step &os = pp.steps[pp.outputs[k]];
				Compiled::OutType &t = cc->out_types[k];
				t.dtype = os.dtype; t.ndim = os.ndim;
				/* (the DLPack dtype that names this dtype: one that names another first never matches, as type_of_tensor() found) */
				bool named = os.dtype >= 0 && dtype_from_dlpack(desc(os.dtype).dlpack_code, desc(os.dtype).bits, 1) == os.dtype;
				t.code = named ? desc(os.dtype).dlpack_code : 0xff; t.bits = named ? desc(os.dtype).bits : 0;
				for (int a = 0; a < os.ndim && a < SK_MAX_NDIM; a++) t.dims[a] = os.dim_class && os.dim_class[a] >= 0 ? -1 : os.dims[a];   /* (compiler round 4: a size of a plan for a bound is the run's) */
			}
		});
		for (size_t i = 0; i < j->rp.b->amap.size(); i++) {
			const Alias &al = j->rp.b->amap[i];
			if (al.kind != ALIAS_COMPUTED || j->dst[al.idx]) continue;
			/* a backend writes a destination it is given as it is: only one of the result's dtype and shape (else the result is copied, and the copy
			 * says how they differ) */
			const Compiled::OutType &os = cc->out_types[(size_t)al.idx];
			const DLTensor *dt = j->into[i] ? &j->into[i]->dl_tensor : nullptr;   /* (its DLPack dtype and shape compared as they are: type_of_tensor() per output cost more) */
			bool same = dt && os.code != 0xff && dt->dtype.code == os.code && dt->dtype.bits == os.bits && dt->dtype.lanes == 1 && dt->ndim == os.ndim && dt->ndim <= SK_MAX_NDIM;
			for (int a = 0; same && a < dt->ndim; a++) same = dt->shape[a] == os.dims[a];
			if (same) j->dst[al.idx] = j->into[i];
		}
	}
	{   /* (widen round 10) which results this run writes into the memory of its inputs: placement() of a graph run on one device counts them
		 * as the inputs' memory, not state of their own (computeInto() with a state as its own destination: a training step's new weights) */
		std::lock_guard<std::mutex> gl(g->hit_mu);   /* (item ii: not g->mu, which a compile may hold) */
		/* (ternary round 6) the same memory as the last call's inputs and destinations (a Generator's states, every step): the same answer */
		using At = std::tuple<const char *, int32_t, int32_t>;
		std::vector<At> &key = g->in_place_scratch;
		key.clear();
		key.reserve(j->rp.ins.size() + nc + 1);
		for (const DLManagedTensorVersioned *in : j->rp.ins)
			key.emplace_back(in ? (const char *)in->dl_tensor.data + in->dl_tensor.byte_offset : nullptr, in ? (int32_t)in->dl_tensor.device.device_type : -1, in ? in->dl_tensor.device.device_id : -1);
		key.emplace_back(nullptr, -2, -2);
		for (uint32_t k = 0; k < nc; k++) {
			const DLManagedTensorVersioned *o = j->dst[k];
			key.emplace_back(o ? (const char *)o->dl_tensor.data + o->dl_tensor.byte_offset : nullptr, o ? (int32_t)o->dl_tensor.device.device_type : -1, o ? o->dl_tensor.device.device_id : -1);
		}
		if (g->last_in_place.size() != nc || key != g->in_place_key) {
			g->last_in_place.assign(nc, 0);
			g->last_in_place_on.clear();
			g->last_in_place_at.assign(nc, { -1, std::string() });
			/* the inputs by address, sorted: each destination looked up, not compared with every input (129 x 131 a call of the 27B's) */
			std::vector<std::pair<At, int32_t>> at;   /* (and which input: compiler round 14) */
			for (size_t q = 0; q < j->rp.ins.size(); q++) at.emplace_back(key[q], (int32_t)q);
			std::sort(at.begin(), at.end());
			int32_t named_type = -1, named_id = -1;
			std::string named;
			for (uint32_t k = 0; k < nc; k++) {
				const DLManagedTensorVersioned *o = j->dst[k];
				if (!o || !o->dl_tensor.data) continue;
				const At &ok = key[j->rp.ins.size() + 1 + k];
				auto it = std::lower_bound(at.begin(), at.end(), std::make_pair(ok, (int32_t)-1));
				if (it == at.end() || it->first != ok) continue;
				g->last_in_place[k] = 1;
				if (std::get<1>(ok) != named_type || std::get<2>(ok) != named_id) {   /* (a device's name once, not once per output: 128 strings made and inserted) */
					named = device_name_of(o->dl_tensor.device);
					g->last_in_place_on.insert(named);
					named_type = std::get<1>(ok); named_id = std::get<2>(ok);
				}
				g->last_in_place_at[k] = { it->second, named };
			}
			g->in_place_key.swap(key);
		}
	}
}

/* (compiler 4, item ii) libskein's compile thread: one per process, started at its first task, runs the queued preparations in order (one compile at a
 * time: a second run of the same shape queued behind the first finds its plan made, prepare()'s caches). Inductor compiles in workers off the main
 * thread and torch.compile's guarded cache is read per call; vLLM and SGLang never let a compile stop decode steps. Here the caller's thread keeps
 * running its other fibers: a run of a shape compiled before is a hit read without the graph's lock (prepare_hit()) */
namespace {
/* (never destroyed: the thread waits on them until the process ends, and glibc's destruction of a condition variable waits for its waiters, so the
 * process hung at exit) */
struct CompileQueue { std::mutex mu; std::condition_variable cv; std::deque<std::shared_ptr<sk::CompileTask>> q; pid_t pid = 0; };
CompileQueue &cqs() { static CompileQueue *q = new CompileQueue(); return *q; }

/* (compiler 4) sk_graph_ready_async()'s part after the compile, on the compile thread: the backend's ready() with the
 * arguments a run of the job's inputs and destinations would have (a backend without it: nothing more). Results the backend makes, for outputs
 * without a destination, are freed. A plan whose tables are looked up on the host (a lookup front: the 35B's) gets its rows looked up for these
 * inputs, as a run's are */
static sk_status ready_runs(sk_graph *g, sk_job *j, bool runs)
{
	Compiled *c = j->rp.c.get();
	if (!c || c->be->b.struct_size < offsetof(sk_backend, ready) + sizeof c->be->b.ready || !c->be->b.ready) return SK_OK;
	const uint32_t nc = c->prog->p.noutputs;
	j->dst.assign(nc, nullptr);
	place_dst(g, j);
	std::vector<DLManagedTensorVersioned *> outs(j->dst.begin(), j->dst.end());
	clear_error();
	const auto t0 = std::chrono::steady_clock::now();
	sk_status st;
	if (c->front) {
		std::shared_ptr<FrontRun> fr;
		if ((st = lookup_front_prepare(c->front, j->rp.params.data(), j->rp.ins.data(), j->rp.b->scalars.data(), fr)) == SK_OK)
			st = c->be->b.ready(c->be->b.state, c->plan, fr->params.data(), fr->ins.data(), fr->scalars.data(), outs.data(), runs);
	} else st = c->be->b.ready(c->be->b.state, c->plan, j->rp.params.data(), j->rp.ins.data(), j->rp.b->scalars.data(), outs.data(), runs);
	for (uint32_t k = 0; k < nc; k++) if (outs[k] && outs[k] != j->dst[k] && outs[k]->deleter) outs[k]->deleter(outs[k]);
	if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] libskein: runs made ready on %s in %.1f ms%s\n", c->be->name.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), runs ? "" : " (the plan only: the device was busy)");
	return st;
}


/* prepare(), where the device is short: the plans of graphs that are gone freed and an idle model's weights moved off, a few times at most; then
 * (compiler 4) once more with fusion's memory rule without its margin (kernel.h FUSE_MEMORY_MARGIN), for the graph from then on: the margin is
 * the compiler's guess of what it cannot know, and a plan within it that does not fit may fit strict. Either refusal is the caller's
 * (project_compile_failed()). Without a hint: a plan that does not fit either way is refused as before, and one that fits strict is what the
 * graph holds (its stats' fusion_peak_bytes say so) */
static sk_status prepare_fitting(sk_graph *g, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, RunPrep &rp)
{
	sk_status st;
	for (int tries = 0; (st = prepare(g, inputs, ninputs, req, rp)) == SK_E_OUT_OF_MEMORY && tries < 4 && project_make_room(g); tries++) rp = RunPrep();
	if ((st == SK_E_OUT_OF_MEMORY || st == SK_E_DOES_NOT_FIT) && !g->fuse_strict.exchange(true)) {
		rp = RunPrep();
		clear_error();
		st = prepare(g, inputs, ninputs, req, rp);
	}
	return st;
}
void compile_loop()
{
	sk::tl_compile_thread = true;
	for (;;) {
		std::shared_ptr<sk::CompileTask> t;
		{
			CompileQueue &c = cqs();
			std::unique_lock<std::mutex> l(c.mu);
			/* (idle: the measurements refused under load are timed here, one at a time, when no run is live: retime_one()) */
			while (c.q.empty()) {
				if (!sk::retime_waiting()) { c.cv.wait(l, [&] { return !c.q.empty() || sk::retime_waiting(); }); continue; }
				if (c.cv.wait_for(l, std::chrono::milliseconds(200), [&] { return !c.q.empty(); })) break;
				l.unlock();
				sk::retime_one();
				l.lock();
			}
			/* a run waiting for its plan before any compile asked ahead (sk_graph_compile_async(): a Generator's piece sizes): FIFO within each.
			 * On the 35B, 16 streams' first decode step waited behind five queued piece sizes (TTFT 51 s against 14 s compiling on the caller) */
			auto it = std::find_if(c.q.begin(), c.q.end(), [](const std::shared_ptr<sk::CompileTask> &x) { return !x->only; });
			/* (compiler 4) then the compiles asked ahead, then the preparations waiting for a quiet moment (each look at one waits up to 50 ms) */
			if (it == c.q.end()) it = std::find_if(c.q.begin(), c.q.end(), [](const std::shared_ptr<sk::CompileTask> &x) { return !x->compiled; });
			if (it == c.q.end()) it = c.q.begin();
			t = *it;
			c.q.erase(it);
		}
		{
			std::lock_guard<std::mutex> l(t->mu);
			if (t->state == 3) { t->cv.notify_all(); continue; }
			t->state = 1;
		}
		sk_job *j = t->j;
		sk_graph *g = j->graph;
		std::vector<HintRec> hints;
		tl_hint_sink = &hints;
		clear_error();
		sk_status st = SK_OK;
		if (!t->compiled)
			st = prepare_fitting(g, t->binds.data(), t->binds.size(), t->req, j->rp);
		if (st != SK_OK) { st = project_compile_failed(g, st); j->rp = RunPrep(); }
		else if (t->ready && t->plan_only) st = ready_runs(g, j, false);
		else if (t->ready) {
			/* (compiler 4) the preparation's runs take the device: background work, run at a quiet moment (no run live, none begun for 50 ms), as the
			 * measurements retime_one() takes. Until then the task waits at the queue's end, and a run's compile goes first. Made at once, the 8B's 70
			 * counts of a Generator's ladder stalled the first 16 streams' passes (ITL p99 119 to 143 ms; 79 without the preparations, 8.2 with them made
			 * at quiet moments). A device busy without a pause for 2 s: the backend's preparation without its runs (the plan of the count, 4 ms on the
			 * 8B: its captures come at the count's first passes, as without it), so that a caller waiting for it does not wait forever. Run then, a
			 * preparation of the 8B's largest count held the device 177 to 246 ms, and the 16 streams' passes waited for it. (A window of 5 ms
			 * was taken for quiet between decode passes: a deferred run is not live once queued, and passes begin about 6 ms apart) */
			const uint64_t s0 = sk::run_starts.load();
			bool quiet = false, late = false;
			{
				CompileQueue &c = cqs();
				std::unique_lock<std::mutex> l(c.mu);
				auto run_queued = [&] { return std::any_of(c.q.begin(), c.q.end(), [](const std::shared_ptr<sk::CompileTask> &x) { return !x->only || !x->compiled; }); };
				c.cv.wait_for(l, std::chrono::milliseconds(50), run_queued);
				quiet = !run_queued() && sk::runs_live.load() == 0 && sk::run_starts.load() == s0;
				if (!quiet && t->compiled && std::chrono::steady_clock::now() - t->deferred > std::chrono::seconds(2) && !run_queued()) late = true;
				if (!quiet && !late) {
					tl_hint_sink = nullptr;
					std::lock_guard<std::mutex> tl(t->mu);
					for (auto &h : hints) t->hints.push_back(std::move(h));
					if (!t->compiled) t->deferred = std::chrono::steady_clock::now();
					t->compiled = true;
					t->state = 0;   /* (queued again: a job cancelled or freed meanwhile drops it) */
					c.q.push_back(t);
					continue;
				}
			}
			st = ready_runs(g, j, quiet);
		}
		tl_hint_sink = nullptr;
		{
			std::lock_guard<std::mutex> l(t->mu);
			t->st = st;
			if (st != SK_OK) { t->msg = last_error() && last_error()->message ? last_error()->message : "the compile failed"; t->detail = last_error() && last_error()->detail ? last_error()->detail : ""; }
			for (auto &h : hints) t->hints.push_back(std::move(h));
			t->state = 2;
		}
		chan_signal(j);
		{
			std::lock_guard<std::mutex> l(t->mu);
			t->signalled = true;
		}
		t->cv.notify_all();
	}
}

static void compile_thread_start(CompileQueue &c)   /* (c.mu held) */
{
	if (c.pid != my_pid()) {   /* (first use, or a child after fork(): the parent's thread is not here) */
		c.q.clear();
		c.pid = my_pid();
		std::thread(compile_loop).detach();
	}
}

void compile_queue(const std::shared_ptr<sk::CompileTask> &t)
{
	CompileQueue &c = cqs();
	std::lock_guard<std::mutex> l(c.mu);
	compile_thread_start(c);
	c.q.push_back(t);
	c.cv.notify_one();
}
}
void sk::compile_thread_wake()
{
	CompileQueue &c = cqs();
	std::lock_guard<std::mutex> l(c.mu);
	compile_thread_start(c);
	c.cv.notify_one();
}

/* (compiler 4, item ii) the compile thread's task of job j: its bindings' names copied (the tensors stay the caller's, borrowed until the job ends) */
static std::shared_ptr<sk::CompileTask> compile_task(sk_job *j, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req)
{
	auto t = std::make_shared<sk::CompileTask>();
	t->j = j;
	t->req = req;
	size_t nbuf = 0;
	for (size_t i = 0; i < ninputs; i++) nbuf += (inputs[i].name ? strlen(inputs[i].name) : 0) + 1;
	t->name_buf.reserve(nbuf);
	for (size_t i = 0; i < ninputs; i++) { const char *nm = inputs[i].name ? inputs[i].name : ""; t->name_buf.append(nm, strlen(nm) + 1); }
	t->binds.assign(inputs, inputs + ninputs);
	for (size_t i = 0, at = 0; i < ninputs; i++) { const bool named = inputs[i].name != nullptr; t->binds[i].name = named ? t->name_buf.data() + at : nullptr; at += (named ? strlen(inputs[i].name) : 0) + 1; }
	return t;
}

/* job j queued in its graph's batcher hold (locked) for the next pass, $rows rows of $tokens tokens: its bindings copied (the tensors stay the caller's) */
static void batch_enqueue(sk_graph *g, const std::shared_ptr<Batcher> &hold, sk_job *j, const sk_binding *inputs, size_t ninputs, const std::vector<uint32_t> &req, int64_t rows, int64_t tokens)
{
	static std::atomic<uint64_t> serials{ 0 };
	j->serial = ++serials;
	j->queued = true;
	j->async = true;
	j->bat = hold;
	j->req = req;
	j->rows = rows;
	j->tokens = tokens;
	/* (round 88) the names in one buffer of the job's, NUL after each: one allocation a call, not one a name (about 50 of a slot decode's) */
	size_t nb = 0;
	for (size_t i = 0; i < ninputs; i++) nb += strlen(inputs[i].name) + 1;
	j->bname_buf.clear();
	j->bname_buf.reserve(nb);
	for (size_t i = 0; i < ninputs; i++) j->bname_buf.append(inputs[i].name, strlen(inputs[i].name) + 1);
	std::vector<sk_binding> binds(inputs, inputs + ninputs);
	for (size_t i = 0, at = 0; i < ninputs; i++) { binds[i].name = j->bname_buf.data() + at; at += strlen(binds[i].name) + 1; }
	j->binds.swap(binds);
	if (hold->bix_buf == j->bname_buf) j->bix = hold->bix;   /* (round 85: the same bindings as the last call, as a Generator's are: its map again) */
	else {
		std::unordered_map<std::string_view, int> at;
		for (size_t i = 0; i < ninputs; i++) at.emplace(j->binds[i].name, (int)i);
		j->bix.assign(g->ins.size(), -1);
		for (size_t i = 0; i < g->ins.size(); i++) { auto it = at.find(g->in_names[i]); if (it != at.end()) j->bix[i] = it->second; }
		hold->bix_buf = j->bname_buf; hold->bix = j->bix;
	}
	hold->q.push_back(j);
}

/* (compiler 4, item ii) a job whose preparation the compile thread has finished: the rest of sk_run, on the caller's thread (its hints given to
 * its context's hint function there; then the destinations, the lease and the run, as sk_run does for a run that is not batched) */
static void compile_pump(sk_job *j)
{
	if (!j->compile_wait || job_done(j)) return;
	sk::CompileTask *t = j->compile.get();
	{
		std::lock_guard<std::mutex> l(t->mu);
		if (t->state != 2) return;
	}
	chan_drain(j);
	j->compile_wait = false;
	if (!t->hints.empty()) {
		HintScope hs(j->ctx);
		for (auto &h : t->hints) hint_code(h.level, h.code.c_str(), h.msg.c_str());
		t->hints.clear();
	}
	if (j->cancelled) { j->rp = RunPrep(); lease_fail(j, SK_E_CANCELLED, "cancelled while its plan was compiled", nullptr); return; }
	if (t->st != SK_OK) { lease_fail(j, t->st, t->msg.c_str(), t->detail.empty() ? nullptr : t->detail.c_str()); return; }
	if (t->only) {   /* (sk_graph_compile_async(): the plan is there; nothing runs) */
		j->rp = RunPrep();
		j->finished = true;
		j->state = SK_JOB_DONE;
		j->done.store(1, std::memory_order_release);
		chan_signal(j);
		return;
	}
	sk_graph *g = j->graph;
	j->rp.defer = false;   /* (a deferred run is not handed off: its caller does not wait in a fiber) */
	j->backend = j->rp.c->be->name;
	const uint32_t nc = j->rp.c->prog->p.noutputs;
	j->dst.assign(nc, nullptr);
	j->outs.assign(nc, nullptr);
	place_dst(g, j);
	/* a direct call: through its graph's batcher as sk_run's (the device held while it runs, its run a pass), queued when the device is taken. Run
	 * outside it, a handed-off call ran beside the batcher's passes and was no pass of its: more leases than passes (ProjectTest) */
	std::shared_ptr<Batcher> hold;
	if (j->compile_direct) {
		int64_t max_rows = 0, max_tokens = 0;
		bool off = false;
		if (batching_on(g, t->req, j->into, &max_rows, &max_tokens, &off, 0, j->compile_dev.empty() ? nullptr : j->compile_dev.c_str())) {
			{
				std::lock_guard<std::mutex> hl(g->hit_mu);
				if (!g->batcher) g->batcher = std::make_shared<Batcher>();
				hold = g->batcher;
			}
			std::lock_guard<std::recursive_mutex> bl(hold->mu);
			const int64_t rows = call_rows(g, t->binds);
			if (rows >= 0 && (hold->busy || hold->gathering > 0 || !hold->q.empty() || hold->owed > 0)) {
				batch_enqueue(g, hold, j, t->binds.data(), t->binds.size(), t->req, rows, call_tokens(g, t->binds, rows));
				j->rp = RunPrep();   /* (the pass prepares its own) */
				if (!hold->busy && hold->gathering == 0) launch(g, hold);
				return;
			}
			j->lease_rows = std::max<int64_t>(0, rows);
			j->lease_tokens = j->lease_rows ? call_tokens(g, t->binds, j->lease_rows) : 0;
		}
	}
	j->lease_hold = hold;
	bool wait = false;
	sk_status st = lease_begin(g, j->rp, j->lease, j, &j->lease_tok, &wait);
	if (st != SK_OK) { lease_fail(j, st, last_error()->message, last_error()->detail); return; }
	if (wait) { j->lease_wait = true; return; }   /* (its channel is open: lease_pump() starts it) */
	st = run_start(j);
	if (st != SK_OK) { if (j->lease.p) lease_end(j->lease, g); lease_fail(j, st, last_error()->message, last_error()->detail); return; }
	if (j->finished) lease_settled(j);   /* (it ran here) */
}

}

SK_API sk_status sk_graph_compile(sk_graph *g, const sk_binding *inputs, size_t ninputs, const char *const *outputs, size_t noutputs)
{
	if (!g || (ninputs && !inputs) || (noutputs && !outputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_compile(): NULL argument");
	HintScope hs(g->ctx);
	std::vector<uint32_t> req;
	if (noutputs) {
		std::lock_guard<std::mutex> l(g->out_ix_mu);
		if (g->out_ix.empty()) for (uint32_t k = g->out_names.size(); k-- > 0;) g->out_ix[g->out_names[k]] = k;   /* (as sk_run's: the first of a name) */
		for (size_t i = 0; i < noutputs; i++) {
			auto it = outputs[i] ? g->out_ix.find(outputs[i]) : g->out_ix.end();
			if (it == g->out_ix.end()) return fail(SK_E_VALUE, "Unknown output '%s'", outputs[i] ? outputs[i] : "(null)");
			req.push_back(it->second);
		}
	} else {
		for (uint32_t k = 0; k < g->outs.size(); k++) req.push_back(k);
	}
	RunPrep rp;
	sk_status st;
	st = prepare_fitting(g, inputs, ninputs, req, rp);
	return st == SK_OK ? SK_OK : project_compile_failed(g, st);
}

/* sk_graph_compile_async(), and sk_graph_ready_async() with ready_into (its destinations, parallel to the outputs; NULL: none) and ready set */
static sk_status compile_async(sk_graph *g, const sk_binding *inputs, size_t ninputs, const char *const *outputs, size_t noutputs, sk_job **out, bool ready,
                               DLManagedTensorVersioned *const *ready_into, bool plan_only = false)
{
	if (!g || !out || (ninputs && !inputs) || (noutputs && !outputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_compile_async(): NULL argument");
	*out = nullptr;
	std::vector<uint32_t> req;
	if (noutputs) {
		std::lock_guard<std::mutex> l(g->out_ix_mu);
		if (g->out_ix.empty()) for (uint32_t k = g->out_names.size(); k-- > 0;) g->out_ix[g->out_names[k]] = k;
		for (size_t i = 0; i < noutputs; i++) {
			auto it = outputs[i] ? g->out_ix.find(outputs[i]) : g->out_ix.end();
			if (it == g->out_ix.end()) return fail(SK_E_VALUE, "Unknown output '%s'", outputs[i] ? outputs[i] : "(null)");
			req.push_back(it->second);
		}
	} else {
		for (uint32_t k = 0; k < g->outs.size(); k++) req.push_back(k);
	}
	sk_job *j = new sk_job;
	j->ctx = g->ctx;
	sk_context_retain(g->ctx);
	j->pid = my_pid();
	j->graph = g;
	sk_graph_retain(g);
	if (!chan_open(j)) { job_free(j); return fail(SK_E_IO, "Cannot create the completion channel of a job"); }
	auto t = compile_task(j, inputs, ninputs, req);
	t->only = true;
	t->ready = ready;
	t->plan_only = plan_only;
	if (ready_into) j->into.assign(ready_into, ready_into + noutputs);
	j->compile = t;
	j->compile_wait = true;
	j->async = true;
	register_job(g->ctx, j);
	compile_queue(t);
	*out = j;
	return SK_OK;
}

SK_API sk_status sk_graph_compile_async(sk_graph *g, const sk_binding *inputs, size_t ninputs, const char *const *outputs, size_t noutputs, sk_job **out)
{
	return compile_async(g, inputs, ninputs, outputs, noutputs, out, false, nullptr);
}

SK_API sk_status sk_graph_ready_async(sk_graph *g, const sk_binding *inputs, size_t ninputs, const sk_run_options *opts, sk_job **out)
{
	if (!opts || (opts->ninto && opts->ninto != opts->noutputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_ready_async(): the destinations (into) parallel to the outputs");
	const bool plan_only = opts->struct_size >= offsetof(sk_run_options, flags) + sizeof(uint32_t) && (opts->flags & SK_READY_PLAN_ONLY);
	return compile_async(g, inputs, ninputs, opts->outputs, opts->noutputs, out, true, opts->ninto ? opts->into : nullptr, plan_only);
}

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
		std::lock_guard<std::mutex> l(g->out_ix_mu);
		if (g->out_ix.empty()) for (uint32_t k = g->out_names.size(); k-- > 0;) g->out_ix[g->out_names[k]] = k;   /* (the first of a name, as the search found) */
		/* (ternary round 6) the outputs of the last call again (a Generator's, every step): checked by name, not looked up (the 27B's 129 names) */
		bool same = g->last_out.size() == opts->noutputs;
		for (size_t i = 0; same && i < opts->noutputs; i++) {
			const std::string &nm = g->out_names[g->last_out[i]];
			same = opts->outputs[i] && !strcmp(opts->outputs[i], nm.c_str());   /* (last_out holds the first output of each name, as the search finds) */
		}
		if (same) req = g->last_out;
		else {
			req.reserve(opts->noutputs);
			for (size_t i = 0; i < opts->noutputs; i++) {
				auto it = opts->outputs[i] ? g->out_ix.find(opts->outputs[i]) : g->out_ix.end();
				if (it == g->out_ix.end()) return fail(SK_E_VALUE, "Unknown output '%s'", opts->outputs[i] ? opts->outputs[i] : "(null)");
				req.push_back(it->second);
			}
			g->last_out = req;
		}
	} else {
		for (uint32_t k = 0; k < g->outs.size(); k++) req.push_back(k);
	}
	if (opts && opts->ninto && opts->ninto != req.size()) return fail(SK_E_INVALID_ARGUMENT, "sk_run(): %zu destinations for %zu outputs", opts->ninto, req.size());
	if (opts && opts->async_min_ns >= 0) min_ns = opts->async_min_ns;
	else if (opts && opts->async_min_ns == -1)   /* (the graph's backend option async_min_ns, when it has one: a project's or a recipe's option) */
		for (const std::string &o : g->options) if (!o.compare(0, 13, "async_min_ns=")) min_ns = strtoll(o.c_str() + 13, nullptr, 10);
	std::vector<DLManagedTensorVersioned *> into;
	if (opts && opts->ninto) into.assign(opts->into, opts->into + opts->ninto);
	if (tp_wanted(g)) return tp_run(g, inputs, ninputs, req, opts, out);   /* (tp round 3) one graph over a group of devices, its products split */
	if (graph_has_ctl(g)) {   /* a while_loop or cond: compiled where the backend claims it, else the graph runs in parts (control.cpp) */
		if (g->ctl_host.load() == 0) {
			RunPrep rp;
			tl_ctl_unclaimed = false;
			st = prepare(g, inputs, ninputs, req, rp);
			if (st == SK_OK) g->ctl_host = 2;
			else if (tl_ctl_unclaimed) g->ctl_host = 1;
			else return st;
		}
		if (g->ctl_host.load() == 1) {
			sk_run_options o = opts ? *opts : sk_run_options{ sizeof(sk_run_options), nullptr, 0, nullptr, 0, -1 };
			o.outputs = nullptr; o.noutputs = 0;
			return ctl_run(g, inputs, ninputs, req, &o, out);
		}
	}
	bool direct = false;   /* (round 86) a call of a pipeline of one stage, the graph itself, that fits its limits: queued in the graph's own batcher as a
	                        * piece of it would be, without the pipeline's call and piece (a second sk_run, names and bindings copied again) */
	const char *direct_dev = nullptr;
	if (!tl_bat && !tl_call) {   /* a call of the caller's: through the graph's pipeline when its rows are batched */
		int64_t mr = 0, mt = 0;
		bool off = false;
		if (batching_on(g, req, into, &mr, &mt, &off, 0, nullptr)) {
			std::shared_ptr<Pipeline> pl = pipeline_of(g, inputs, ninputs);
			if (!pl) return last_status();
			if (pl->st.size() == 1 && pl->st[0].g == g) {
				std::vector<sk_binding> bs(inputs, inputs + ninputs);
				int64_t rows = call_rows(g, bs), cap = mr ? mr : auto_rows(g);
				if (rows > 0 && mt > 0) cap = std::min(cap, std::max<int64_t>(1, mt / std::max<int64_t>(1, call_tokens(g, bs, rows) / rows)));
				direct = rows > 0 && rows <= std::max<int64_t>(1, cap);
				direct_dev = pl->st[0].device.empty() ? nullptr : pl->st[0].device.c_str();
			}
			if (!direct) return pipe_start(g, inputs, ninputs, req, into, min_ns, out);
		}
	}
	j = new sk_job;
	j->call = tl_call;
	if (!tl_bat) j->piece = tl_piece;   /* (a piece's run: set before it can be a member of a pass. The pass its own arrival starts, inside sk_run,
	                                     * found no piece in owe_next(): neither the next stage nor, from the last stage, the first expected its rows.
	                                     * The first stage ran the rest of the row's group without it and the row joined the next group, a pass late:
	                                     * a pipeline of two 100 ms stages, 32 callers, steps of 300 ms instead of 200 a few times a run, 122-137
	                                     * rows a second against 159 in 3 runs of 10 on black (pipeline_groups); 8 callers on 20 ms stages, the
	                                     * groups changed every few steps (pipeline_launcher_row)) */
	if (tl_bat) {   /* a coalesced run (launch()): it holds the device, its calls take their results from it */
		j->bat = *tl_bat;
		j->members = *tl_members;
		j->pass_rows = tl_pass_rows; j->pass_tokens = tl_pass_tokens;
		j->live = j->members.size();
		tl_bat = nullptr; tl_members = nullptr;
	}
	j->ctx = g->ctx;
	sk_context_retain(g->ctx);
	j->pid = my_pid();
	j->graph = g;
	sk_graph_retain(g);
	/* (the plans of graphs that are gone freed; then, in a project, an idle model's weights moved off; compiled again. Round 103: a few times at
	 * most. Unbounded, a run whose memory never came free (the 3090 out of memory under a Generator of 64 slots of Qwen3.8-27B, after the
	 * placement trial's candidates over the same weights) moved weights off and compiled again for 2.5 days) */
	/* (compiler 4, item ii) a caller that may get its job back unfinished (a fiber with a waiter: async_min_ns is not INT64_MAX), a run that is not
	 * batched, of a graph whose runs are found without its lock: a shape not prepared before is handed to the compile thread, and the thread goes on
	 * with its other fibers. A direct call (a pipeline of one stage, queued in the graph's batcher) too: it runs alone once its plan is made, the
	 * calls after it of that shape batched (on the 35B the first prompt's plan, 5.7 s, was made here and every stream waited). Coalesced runs,
	 * pipeline pieces, placed graphs (their options carry the project's budgets) and synchronous callers prepare here, as before */
	if (min_ns != INT64_MAX && !j->bat && !tl_call && !tl_queue && hits_possible(g) && !prepare_hit(g, inputs, ninputs, req, j->rp)) {
		for (size_t i = 0; i < into.size(); i++) if (into[i] && (into[i]->flags & DLPACK_FLAG_BITMASK_READ_ONLY)) {
			std::string nm = i < req.size() ? g->out_names[req[i]] : std::string("result");
			job_free(j);
			return fail(SK_E_STATE, "output '%s' cannot be written: the buffer of the tensor is read-only", nm.c_str());
		}
		if (!chan_open(j)) { job_free(j); return fail(SK_E_IO, "Cannot create the completion channel of a job"); }
		auto t = compile_task(j, inputs, ninputs, req);
		j->into = into;
		j->min_ns = min_ns;
		j->compile_direct = direct;
		if (direct_dev) j->compile_dev = direct_dev;
		/* (SK_RUN_GATHER, sk_run's rule below: a direct call that finds the device idle and does not fill a run alone holds it while its caller gathers
		 * others, here while its plan is made. Without it a call handed to the compile thread never gathered: the calls made meanwhile ran without
		 * it, and setup_async.phpt's throwing gather closure was never called) */
		if (direct && opts && opts->struct_size >= offsetof(sk_run_options, flags) + sizeof(uint32_t) && (opts->flags & SK_RUN_GATHER)) {
			int64_t max_rows = 0, max_tokens = 0;
			bool off = false;
			if (batching_on(g, req, into, &max_rows, &max_tokens, &off, 0, direct_dev)) {
				std::shared_ptr<Batcher> hold;
				{
					std::lock_guard<std::mutex> hl(g->hit_mu);
					if (!g->batcher) g->batcher = std::make_shared<Batcher>();
					hold = g->batcher;
				}
				std::lock_guard<std::recursive_mutex> bl(hold->mu);
				hold->policy_rows = max_rows;   /* (as sk_run's: 0, 'auto': measured) */
				std::vector<sk_binding> bs(inputs, inputs + ninputs);
				const int64_t rows = call_rows(g, bs);
				if (rows > 0 && rows < hold->cap() && !hold->busy && hold->gathering == 0 && hold->q.empty() && hold->owed == 0) { j->bat = hold; j->gathering = true; hold->gathering++; }
			}
		}
		j->compile = t;
		j->compile_wait = true;
		j->async = true;
		register_job(g->ctx, j);
		if (getenv("SKEIN_TIMING")) {
			std::string sh;
			for (size_t i = 0; i < ninputs; i++) if ((inputs[i].value.kind == SK_OPERAND_TENSOR ? inputs[i].value.u.tensor : nullptr)) { sh += " "; sh += inputs[i].name ? inputs[i].name : "?"; sh += "["; for (int a = 0; a < inputs[i].value.u.tensor->dl_tensor.ndim; a++) sh += (a ? "," : "") + std::to_string(inputs[i].value.u.tensor->dl_tensor.shape[a]); sh += "]"; }
			fprintf(stderr, "[timing] libskein: a run of graph %p handed to the compile thread (no plan for it yet):%s\n", (void *)g, sh.c_str());
		}
		compile_queue(t);
		*out = j;
		return SK_OK;
	}
	if (!j->rp.c) {
		st = prepare_fitting(g, inputs, ninputs, req, j->rp);
		if (st != SK_OK) { st = project_compile_failed(g, st); j->rp = RunPrep(); job_free(j); return st; }
	}
	j->rp.defer = min_ns == INT64_MAX && opts && opts->struct_size >= offsetof(sk_run_options, flags) + sizeof(uint32_t) && (opts->flags & SK_RUN_DEFER);
	j->backend = j->rp.c->be->name;
	{
		uint32_t nc = j->rp.c->prog->p.noutputs;
		j->dst.assign(nc, nullptr);
		j->outs.assign(nc, nullptr);
		if (!into.empty()) {
			j->into = into;
			for (size_t i = 0; i < into.size(); i++) if (into[i] && (into[i]->flags & DLPACK_FLAG_BITMASK_READ_ONLY)) {
				std::string nm = i < j->rp.names.size() && j->rp.names[i] ? j->rp.names[i] : "result";
				j->rp = RunPrep(); job_free(j);
				return fail(SK_E_STATE, "output '%s' cannot be written: the buffer of the tensor is read-only", nm.c_str());   /* (as copy_any()'s: before any backend writes it) */
			}
		}
	}
	/* (ternary round 9) the destinations a backend writes as they are, and which results go into the memory of the inputs: for a run of the
	 * call's own. A call that queues for a batched run takes neither (that run finds its own), but the in-place answer the first time: 7 of
	 * 8 calls of a decode step queue, and this was about 25 us of each */
	std::shared_ptr<Batcher> hold;   /* dynamic batching: this run holds the device while it runs asynchronously */
	{
		int64_t max_rows = 0, max_tokens = 0;
		bool off = false;
		if (!j->bat && (tl_call || direct) && batching_on(g, req, into, &max_rows, &max_tokens, &off, direct ? 0 : tl_stage, direct ? direct_dev : tl_device)) {   /* a piece of a pipeline call, in its stage (or a direct call) */
			{
				std::lock_guard<std::mutex> hl(g->hit_mu);
				if (!g->batcher) g->batcher = std::make_shared<Batcher>();
				hold = g->batcher;
			}
			int64_t pr = j->rp.c->pass_rows.load();   /* (round 87) a pass no larger than the rows its backend's products take in one part: a larger
			                                           * pass costs as much as two (ggml-cuda: Float16 weights in parts of 16 rows), and two passes let the
			                                           * calls of one take their results while the other runs (Qwen3.5-0.8B at 32 sequences: 1,890 -> 2,606
			                                           * tok/s) */
			if (pr < 0) {
				pr = 0;
				Compiled *c = j->rp.c.get();
				if (c->be->b.struct_size >= offsetof(sk_backend, plan_info) + sizeof(c->be->b.plan_info) && c->be->b.plan_info) {
					char info[1024] = "";
					c->be->b.plan_info(c->be->b.state, c->plan, info, sizeof info);
					const char *at = strstr(info, "\"pass_rows\":");
					if (at) pr = std::max<int64_t>(0, atoll(at + 12));
				}
				j->rp.c->pass_rows.store(pr);
			}
			std::lock_guard<std::recursive_mutex> bl(hold->mu);
			hold->policy_rows = max_rows;   /* (round 103: 0, 'auto': measured) */
			hold->det = j->rp.c->prog && j->rp.c->prog->p.deterministic > 0;
			hold->pass_rows_cap = pr;
			hold->max_rows = max_rows = hold->cap();
			hold->max_tokens = max_tokens;
			std::vector<sk_binding> bs(inputs, inputs + ninputs);
			int64_t rows = call_rows(g, bs);
			/* (round 97) SK_RUN_GATHER: a direct call that finds the device idle and does not fill a run alone is queued, holding the device, while
			 * its caller lets others add theirs (sk_job_gather_end() runs them) */
			bool gather = direct && opts && opts->struct_size >= offsetof(sk_run_options, flags) + sizeof(uint32_t) && (opts->flags & SK_RUN_GATHER)
				&& min_ns != INT64_MAX && rows > 0 && rows < max_rows && !hold->busy && hold->gathering == 0 && hold->q.empty() && hold->owed == 0;
			if (tl_call && tl_stage > 0 && hold->prev.expired() && tl_call->pipe && (size_t)tl_stage < tl_call->pipe->st.size()) {   /* (the stage before's queue:
				 * known from the first piece that comes, not only from a pass queued there) */
				sk_graph *gp = tl_call->pipe->st[(size_t)tl_stage - 1].g;
				std::shared_ptr<Batcher> pb;
				{ std::lock_guard<std::mutex> pl(gp->hit_mu); pb = gp->batcher; }
				if (pb && pb != hold) hold->prev = pb;
			}
			/* (round 104) a graph on one device: a caller back, its turnaround measured (the oldest rows expected back are its); callers expected back
			 * soon: the call queues and the gather rule decides (the first caller back ran alone: a pass of one row a step) */
			if (tl_call && tl_call->pipe && tl_call->pipe->st.size() > 1) hold->staged = true;
			/* (decode calls only, a token a row: a prompt's call (a prefill) comes once, not back every step. Prefills that waited for callers
			 * expected back ran in compositions of other token counts from run to run, other kernels: the AWQ 27B's tokens differed) */
			bool alone = !tl_call && hold->alone() && rows >= 0 && call_tokens(g, bs, rows) <= std::max<int64_t>(1, rows);
			bool expected = false;
			if (alone && !hold->back_q.empty()) {
				int64_t now = now_ns();
				hold->arrive(now, rows);
				/* (callers still expected: as coming() gives them up) */
				std::vector<Batcher::Owe> v;
				hold->backs(now, v);
				expected = !v.empty();
			}
			if (hold->busy || hold->gathering > 0 || !hold->q.empty() || hold->owed > 0 || tl_queue || gather || (tl_call && hold->up_pending()) || expected) {   /* the device is taken (or a group of pieces): this call waits for the next batch */
				if (rows >= 0 && (min_ns != INT64_MAX || tl_queue)) {
					{ bool fresh; { std::lock_guard<std::mutex> hl(g->hit_mu); fresh = g->last_in_place.size() != j->dst.size(); } if (fresh) place_dst(g, j); }
					if (!chan_open(j)) { job_free(j); return fail(SK_E_IO, "Cannot create the completion channel of a job"); }
					batch_enqueue(g, hold, j, inputs, ninputs, req, rows, call_tokens(g, bs, rows));
					register_job(g->ctx, j);
					if (gather) { j->gathering = true; hold->gathering++; }
					*out = j;
					if (!hold->busy && hold->gathering == 0 && !tl_queue && !gather) launch(g, hold);   /* (round 103: the gather rule decides here, from the call that
					                                                                                  * came; round 88 did it for a call that filled a pass) */
					return SK_OK;
				}
			}
		}
	}
	place_dst(g, j);
	j->lease_hold = hold;
	j->min_ns = min_ns;
	if (hold) {
		std::vector<sk_binding> bs(inputs, inputs + ninputs);
		j->lease_rows = std::max<int64_t>(0, call_rows(g, bs));
		j->lease_tokens = j->lease_rows ? call_tokens(g, bs, j->lease_rows) : 0;
	}
	{
		bool wait = false;
		if ((st = lease_begin(g, j->rp, j->lease, j, &j->lease_tok, &wait)) != SK_OK) { job_free(j); return st; }
		if (wait) {   /* its turn or its memory is not there yet: a job that waits (lease_pump() starts it) */
			if (!chan_open(j)) { lease_unwait(g, j->lease_tok); job_free(j); return fail(SK_E_IO, "Cannot create the completion channel of a job"); }
			j->lease_wait = true;
			j->async = true;
			register_job(g->ctx, j);
			if (hold) { std::lock_guard<std::recursive_mutex> bl(hold->mu); hold->busy = true; j->bat = hold; j->owes = true; hold->owe(j, now_ns() + (int64_t)(hold->est(j->lease_tokens) + hold->turn_ns), j->lease_rows, j->lease_tokens); if (j->call) hold->owe_at[j].onward = true; }
			*out = j;
			return SK_OK;
		}
	}
	if ((st = run_start(j)) != SK_OK) { job_free(j); return st; }
	*out = j;
	return SK_OK;
}

SK_API sk_status sk_job_waitable(sk_job *job, sk_waitable *out)
{
	if (job->rfd < 0) {   /* a job that finished synchronously has no channel yet: one that is readable at once */
		if (!chan_open_own(job)) return fail(SK_E_IO, "Cannot create the completion channel of a job");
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
	if (job->compile_wait) {
		compile_pump(job);
		if (job->compile_wait) { *state = SK_JOB_RUNNING; return SK_OK; }
	}
	if (job->lease_wait) {
		lease_pump(job);
		if (job->lease_wait) { *state = SK_JOB_RUNNING; return SK_OK; }
	}
	if (job->queued || job->pipe) {   /* a call waiting for (or in) a coalesced run; a pipeline call */
		if (job->pipe) pipe_pump(job); else member_pump(job);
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
		if (job->compile_wait) { compile_pump(job); if (job_done(job)) break; }
		if (job->lease_wait) { lease_pump(job); if (job_done(job)) break; }
		if (job->queued) { member_pump(job); if (job_done(job)) break; }
		if (job->pipe) { pipe_pump(job); if (job_done(job)) break; }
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
	if (!job->into.empty() && std::find(job->into.begin(), job->into.end(), nullptr) == job->into.end()) return fail(SK_E_STATE, "The job wrote its results into the destinations it was given");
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

SK_API int sk_job_gathering(const sk_job *job) { return job && job->gathering ? 1 : 0; }

SK_API sk_status sk_job_gather_end(sk_job *job)
{
	if (!job || !job->gathering) return SK_OK;
	std::shared_ptr<Batcher> b = job->bat;
	std::lock_guard<std::recursive_mutex> lk(b->mu);
	job->gathering = false;
	if (--b->gathering == 0) {
		launch(job->graph, b);   /* the queued calls as one run (this one first) */
		for (sk_job *q : b->q) chan_signal(q);   /* (those that did not fit: their waiters poll again) */
	}
	return SK_OK;
}

SK_API void sk_job_release(sk_job *job)
{
	if (!job) return;
	if (job->pid != my_pid()) return;   /* a job of the parent process: nothing is released that would wait for threads that do not exist here */
	if (job->pipe) {   /* its pieces' runs (each released as a run is: an unfinished one cancelled or waited for) */
		for (auto &p : job->pieces) piece_done(p.get());
		job->pieces.clear();
		if (job->owes) owe_paid(job);
		job_free(job);
		return;
	}
	if (job->gathering) {   /* released while it held the device (its caller's gather failed): the others go */
		std::lock_guard<std::recursive_mutex> lk(job->bat->mu);
		job->gathering = false;
		if (--job->bat->gathering == 0) for (sk_job *q : job->bat->q) chan_signal(q);
	}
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
	/* (the results of the outputs without a destination; those written into theirs are NULL) */
	if (st == SK_OK && (j->into.empty() || std::find(j->into.begin(), j->into.end(), nullptr) != j->into.end())) st = sk_job_results(j, results, nresults);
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
