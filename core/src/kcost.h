// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <utility>
#include <vector>
namespace sk {
/* (compiler 4) whether a measurement of n programs has run enough: after `rounds` rounds (each program once a round), least[w] the least run of
 * program w so far and ms the time taken. At 4 rounds, one program more than twice another: a far call that more runs will not turn (the q norm's
 * kernel at 3.8 ms against 0.16 for its operations ran its 16 rounds of the three programs, 190 ms of a first step). At every 16th, two of
 * them more than 15% apart, or past a tenth of a second (perf2: then the least of 16 runs or more each stands). The caller stops at 96 */
inline bool kcost_enough(const std::vector<double> &least, int rounds, double ms)
{
	if (least.size() < 2) return rounds >= 16;
	double lo = least[0], next = least[1], hi = least[0];   /* (the least, the next least, the most) */
	if (next < lo) std::swap(lo, next);
	hi = std::max(lo, next);
	for (size_t w = 2; w < least.size(); w++) {
		const double v = least[w];
		hi = std::max(hi, v);
		if (v < lo) { next = lo; lo = v; } else if (v < next) next = v;
	}
	if (rounds == 4 && hi > 2 * lo) return true;
	if (rounds % 16) return false;
	return next > 1.15 * lo || ms > 100;
}
}
