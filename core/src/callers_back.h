// SPDX-License-Identifier: MIT OR Apache-2.0
/* (cleanup round 1, issue #30) the callers a graph's batcher expects back with their next call, and their measured timing: run.cpp's Batcher is one
 * (the state and the rule were its members; here they are what a unit test, tests/core/callers_back.cpp, can drive by itself) */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>

namespace sk {

struct CallersBack {
	/* (round 103) pipeline calls whose results are ready and whose callers are expected back with their next call (first stage): when the results
	 * were ready, rows, tokens; consumed one a call, oldest first. back_ns: the time from results to the next call (an average) */
	struct Back { int64_t ready, rows, tokens; uint64_t id = 0; bool given = false; };   /* (id: round 104, sk_graph_batch_leave()) */
	std::deque<Back> back_q;
	double back_ns = 0, back_dev = 0;  /* (and its mean deviation: callers of one pass come back spread out, one host thread resuming them in turn) */
	/* (round 104) a graph on one device: the callers of a pass come back one after another (one host thread resumes them in turn, each with its
	 * host work): the i-th at the pass's end + back_ns (the first's turnaround) + i back_gap, back_dev the deviation from that. With one
	 * turnaround for all, the Mac's 16 callers coming back over 17 ms were given up after 4 ms, the first ran alone and the groups split.
	 * arr_*: the pass whose callers are coming back (its end), how many have (given up ones too) */
	double back_gap = 0;
	/* (cleanup round 1, issue #30) arr_last, arr_last_i: the last caller back of the pass arr_ready, when and its place (0: none yet). The spacing is
	 * measured between two callers of one pass only, per place between them (callers given up between take theirs). It was measured from the last
	 * caller back of whatever pass came before when the callers given up began another pass's count: after a phase of prompts (20.7 s without a
	 * decode call), a caller back following some given up gave a spacing of 20 s, back_gap became 4 s, and the next pass's 14 callers were waited
	 * for, the first due in 7.4 s, given up after 301 s, the device idle */
	int64_t arr_ready = 0, arr_n = 0, arr_last = 0, arr_last_i = 0;
	int64_t leaving = 0;               /* (round 104) callers that said they leave before their results were taken (sk_graph_batch_leave): not expected back */
	/* (round 104) when the i-th caller of a pass that ended at ready is due back (i counted from the callers already back) */
	double back_due(int64_t ready, int64_t i) const { return (double)ready + back_ns + (double)((ready == arr_ready ? arr_n : 0) + i) * back_gap; }
	/* (round 104) a caller due back at due (its pass ended at ready) is given up then: a failure guard (a caller that has gone: its sequence
	 * ended), far past its due time (five times its turnaround, four times the deviation and 10 ms), never a race with a caller that comes.
	 * Given up within the deviation, the same calls ran in other compositions from run to run (other bits: the Generator's tokens of a BF16
	 * model differed between runs) */
	double back_until(int64_t ready, double due) const { return due + 4 * (due - (double)ready) + 4 * back_dev + 1e7; }
	/* a call of rows rows at now from a caller back (a decode call of a graph on one device): the callers given up are dropped, and this one is
	 * measured as the next of the newest pass's and taken from it */
	void arrive(int64_t now, int64_t rows)
	{
		while (!back_q.empty() && now - back_q.front().ready > 1000000000) back_q.pop_front();
		/* (callers given up, back_until(): gone; a call now is not theirs. A lone call long after the callers had gone was measured as their
		 * turnaround, its 300 ms gap became the deviation and the window, and a call queued for callers long gone) */
		auto last_of = [&](int64_t ready) { int64_t c = 0; for (const Back &k : back_q) c += k.ready == ready; return back_due(ready, c - 1); };
		while (!back_q.empty() && back_ns > 0 && (double)now > back_until(back_q.front().ready, last_of(back_q.front().ready))) {
			if (back_q.front().ready != arr_ready) { arr_ready = back_q.front().ready; arr_n = 0; arr_last = 0; }
			arr_n++;
			back_q.pop_front();
		}
		if (back_q.empty()) return;
		/* (the caller back is the next of the newest pass's: its turnaround measured, the first's or the spacing after the one before;
		 * a sample at most at its give-up time. Of the newest: taken oldest first, a caller expected that never came (one that left
		 * unsaid) was replaced each step by the newest pass's last, and the next pass waited for it until its guard, every step) */
		Back &k = back_q.back();
		if (k.ready != arr_ready) { arr_ready = k.ready; arr_n = 0; arr_last = 0; }
		double due = back_due(k.ready, 0), t = (double)now;
		if (back_ns > 0) t = std::min(t, back_until(k.ready, due));
		if (back_ns == 0) back_ns = t - (double)k.ready;
		else {
			/* (cleanup round 1, #30) a spacing sample: from the pass's last caller back, per place between; at most the spacing and its guard (four
			 * deviations and a millisecond) more, so that one caller late within its give-up time (a host stall, a client's slow read) moves the
			 * spacing by a fifth of that guard, not by a fifth of the time it was late. A lasting change still comes through, a sample at a time,
			 * as the deviation follows it */
			if (arr_n > 0 && arr_last > 0)
				back_gap = 0.8 * back_gap + 0.2 * std::min(std::max(0.0, (t - (double)arr_last) / (double)(arr_n - arr_last_i)), back_gap + 4 * back_dev + 1e6);
			back_dev = 0.8 * back_dev + 0.2 * std::fabs(t - due);
			if (arr_n == 0) back_ns = 0.8 * back_ns + 0.2 * (t - (double)k.ready);
		}
		arr_last_i = arr_n++;
		arr_last = (int64_t)t;
		int64_t r = std::max<int64_t>(1, rows);
		if ((k.rows -= r) <= 0) back_q.pop_back(); else k.tokens = std::max<int64_t>(k.rows, k.tokens - r);
	}
};

}
