// SPDX-License-Identifier: MIT OR Apache-2.0
/* (cleanup round 1, issue #30) the batcher's callers back (core/src/callers_back.h): their spacing is measured between two callers of one pass only.
 * Regression: the callers of one pass, then a long phase of prompts (no decode call for 20 s), then a pass whose callers are all given up, then a
 * caller of that pass that took its results late, then a caller back: its spacing was measured from the last caller back before the phase of
 * prompts (back_gap 4 s), and the next pass's callers were waited for minutes (SkeinApp: 14 callers, given up after 301 s, the device idle). Also:
 * one caller late within its guard moves the spacing by a bounded amount, and a lasting change of the spacing comes through */
#include "callers_back.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)
using sk::CallersBack;

static const int64_t us = 1000, ms = 1000000, s = 1000000000;

/* a pass of n callers that ended at ready: each takes its results (an entry each) */
static void pass(CallersBack &cb, int64_t ready, int n) { for (int i = 0; i < n; i++) cb.back_q.push_back({ ready, 1, 1 }); }
/* when the last of a pass's n callers is given up, from its end */
static double guard(const CallersBack &cb, int64_t ready, int n) { return cb.back_until(ready, cb.back_due(ready, n - 1)) - (double)ready; }

int main()
{
	/* decode steps: 16 callers back 200 us after the pass, 50 us apart */
	CallersBack cb;
	int64_t t = 1 * s;
	for (int step = 0; step < 8; step++) {
		pass(cb, t, 16);
		for (int i = 0; i < 16; i++) cb.arrive(t + 200 * us + i * 50 * us, 1);
		t += 5 * ms;
	}
	CHECK(cb.back_gap > 30 * us && cb.back_gap < 70 * us, "steady steps: back_gap %.1f us, not about 50", cb.back_gap / us);
	const double steady = guard(cb, t, 16);
	/* a phase of prompts: no decode call for 20 s; then a pass of 15 whose callers do not come back within its guard, a caller of the pass after it
	 * back 100 ms later (all 15 given up) */
	t += 20 * s;
	const int64_t r1 = t;
	pass(cb, r1, 15);
	cb.arrive(r1 + 100 * ms, 1);
	CHECK(cb.back_q.empty(), "the 15 callers given up 100 ms after their pass (%zu left)", cb.back_q.size());
	/* the next pass of 14, then one of the 15 takes its results late (its entry the newest); a caller back 200 us after that pass */
	const int64_t r2 = r1 + 101 * ms;
	pass(cb, r2, 14);
	cb.back_q.push_back({ r1, 1, 1 });
	cb.arrive(r2 + 200 * us, 1);
	CHECK(cb.back_gap < 1 * ms, "after the prompts: back_gap %.3f ms (measured across the 20 s without decode calls)", cb.back_gap / ms);
	CHECK(guard(cb, r2, 14) < 100 * ms, "after the prompts: the next pass's callers given up after %.1f ms (steady: %.1f ms)", guard(cb, r2, 14) / ms, steady / ms);

	/* one caller late within its guard: the spacing moves by a fifth of the guard at most */
	CallersBack c2;
	t = 1 * s;
	for (int step = 0; step < 8; step++) { pass(c2, t, 16); for (int i = 0; i < 16; i++) c2.arrive(t + 200 * us + i * 50 * us, 1); t += 5 * ms; }
	const double before = c2.back_gap;
	pass(c2, t, 16);
	for (int i = 0; i < 16; i++) {
		c2.arrive(t + 200 * us + i * 50 * us + (i == 3 ? 4 * ms : 0), 1);   /* (the 4th 4 ms late: a host stall) */
		if (i == 3) CHECK(c2.back_gap < before + 0.3 * ms, "one caller 4 ms late: back_gap %.3f ms from %.3f", c2.back_gap / ms, before / ms);
	}
	/* a lasting change: callers 2 ms apart from now on; the spacing follows within a few steps */
	for (int step = 0; step < 6; step++) { t += 40 * ms; pass(c2, t, 16); for (int i = 0; i < 16; i++) c2.arrive(t + 200 * us + i * 2 * ms, 1); }
	CHECK(c2.back_gap > 1.5 * ms && c2.back_gap < 2.5 * ms, "callers 2 ms apart for 6 steps: back_gap %.3f ms", c2.back_gap / ms);
	CHECK(c2.back_q.empty(), "every caller back taken (%zu left)", c2.back_q.size());

	if (fails) return 1;
	printf("callers_back: ok\n");
	return 0;
}
