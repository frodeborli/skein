// SPDX-License-Identifier: MIT OR Apache-2.0
// (widen round 4) the ggml plugin's par_for (plugins/ggml/par_for.h): work over rows runs on several threads by its size, not by the count of
// rows. Regression: calls over rows (n = 5120 rows of 5120 elements) stayed on one thread, as n was below 2^20; the 27B's Q4_K range check took
// 12 s of its first plan. Also: every index is covered once, and small work stays on the calling thread.
#include "par_for.h"
#include <atomic>
#include <cstdio>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

static size_t threads_used(int64_t n, int64_t grain, int64_t per)
{
	std::mutex mu;
	std::set<std::thread::id> ids;
	std::vector<std::atomic<int>> seen(n);
	par_for(n, grain, [&](int64_t lo, int64_t hi) {
		{ std::lock_guard<std::mutex> lk(mu); ids.insert(std::this_thread::get_id()); }
		for (int64_t i = lo; i < hi; i++) seen[i]++;
	}, per);
	for (int64_t i = 0; i < n; i++) CHECK(seen[i] == 1, "n %lld grain %lld: index %lld covered %d times", (long long)n, (long long)grain, (long long)i, seen[i].load());
	return ids.size();
}

int main()
{
	const bool many = std::thread::hardware_concurrency() > 1;
	size_t t = threads_used(5120, 1, 5120);   // a 27B projection's rows
	CHECK(!many || t > 1, "5120 rows of 5120 elements ran on %zu thread(s)", t);
	t = threads_used(100, 1, 100);            // 10,000 elements: on the calling thread
	CHECK(t == 1, "100 rows of 100 elements ran on %zu threads", t);
	t = threads_used(3 << 20, 4096, 1);       // elements in whole parts of 4096
	CHECK(!many || t > 1, "3M elements ran on %zu thread(s)", t);
	threads_used(1000003, 7, 3);              // a count that is no multiple of the grain: covered once
	printf("%s\n", fails ? "failed" : "ok");
	return fails ? 1 : 0;
}
