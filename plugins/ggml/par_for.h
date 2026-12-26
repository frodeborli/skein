// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
/* the ggml plugin's parallel loop (its own header since widen round 4: tests/core/ggml_par_for.cpp) */
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

/* f(lo, hi) over [0, n) in parts of whole multiples of `grain`, on up to 16 threads: the weights a plan makes on the host when it is compiled
 * (dequantised, widened, repacked). One thread converted a stage of the 27B for 11 s. `per`: the elements of one of the n (a row's), so that
 * small work stays on the calling thread by its size, not by n (widen round 4: calls over rows, n in the thousands, ran on one thread: the 27B's
 * Q4_K range check alone took 12 s of its first plan) */
/* (cleanup round 1) the threads a host computation takes, as libskein decides them (sk_host_api.host_threads: the cores the process may run
 * on); the plugin sets it at its start. Unset (a test of this header alone): the hardware threads */
inline unsigned (*par_for_threads)() = nullptr;
template <class F> void par_for(int64_t n, int64_t grain, F f, int64_t per = 1)
{
	const unsigned hw = par_for_threads ? par_for_threads() : std::thread::hardware_concurrency();
	int64_t units = grain > 0 ? n / grain : 0, T = std::min<int64_t>({ 16, (int64_t)std::max(1u, hw), units });
	if (T <= 1 || n * std::max<int64_t>(per, 1) < (1 << 20)) { f(0, n); return; }
	std::vector<std::thread> ts;
	for (int64_t k = 0; k < T; k++) {
		int64_t lo = units * k / T * grain, hi = k == T - 1 ? n : units * (k + 1) / T * grain;
		try { ts.emplace_back([=] { f(lo, hi); }); } catch (...) { f(lo, hi); }
	}
	for (std::thread &t : ts) t.join();
}
