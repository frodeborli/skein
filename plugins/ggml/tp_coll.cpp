// SPDX-License-Identifier: MIT OR Apache-2.0
// Tensor parallelism's device collectives (tp_coll.h): the groups' host memory, and the protocol on a CPU device (ggml-cpu's custom operation).
#include "tp_coll.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

namespace {
std::mutex g_tp_mu;
std::map<int64_t, TpGroup *> g_tp_groups;

size_t tp_bytes(int k) { return 4096 + sizeof(int64_t) * (size_t)k * TP_NB + sizeof(float) * 2 * (size_t)k * TP_NB * (size_t)TP_CB; }
}

TpGroup *tp_group(int64_t id, int k)
{
	std::lock_guard<std::mutex> l(g_tp_mu);
	auto it = g_tp_groups.find(id);
	if (it != g_tp_groups.end()) return it->second->k == k ? it->second : nullptr;
	if (k < 1 || k > TP_MAX) return nullptr;
	size_t bytes = tp_bytes(k);
	void *base = nullptr;
	bool pinned = false;
#ifdef SKEIN_GGML_CUDA_KERNELS
	base = skein_tp_pinned_alloc(bytes);   /* (pinned and mapped: every GPU of the group reads and writes it) */
	pinned = base != nullptr;
#endif
	if (!base && posix_memalign(&base, 4096, bytes)) base = nullptr;
	if (!base) return nullptr;
	memset(base, 0, bytes);
	TpGroup *g = new TpGroup();
	g->id = id; g->k = k; g->base = base; g->pinned = pinned;
	g->err = (TpErr *)base;
	g->flags = (volatile int64_t *)((char *)base + 4096);
	g->staging = (float *)((char *)base + 4096 + sizeof(int64_t) * (size_t)k * TP_NB);
	g_tp_groups[id] = g;
	return g;
}

bool tp_arrive(const TpColl &c, int64_t n, bool wait)
{
	TpGroup *g = tp_group(c.id, c.k);
	if (!g) return false;
	const int64_t mine = g->arrived[c.rank].fetch_add(n) + n;
	if (!wait) return true;
	auto t0 = std::chrono::steady_clock::now();
	for (int q = 0; q < c.k; q++)
		for (int spin = 0; g->arrived[q].load() < mine; spin++) {
			if (g->err->code) return false;
			if ((spin & 255) == 255) {
				int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
				if (ms > c.timeout_ms) {
					std::lock_guard<std::mutex> l(g_tp_mu);
					if (!g->err->code) { g->err->waiting = c.rank; g->err->missing = q; g->err->point = c.point; g->err->round = mine; g->err->ms = c.timeout_ms; std::atomic_thread_fence(std::memory_order_seq_cst); g->err->code = 1; }
					return false;
				}
			}
			std::this_thread::yield();
		}
	return true;
}

bool tp_group_error(int64_t id, char *msg, size_t n)
{
	std::lock_guard<std::mutex> l(g_tp_mu);
	auto it = g_tp_groups.find(id);
	if (it == g_tp_groups.end()) return false;
	const TpErr *e = it->second->err;
	std::atomic_thread_fence(std::memory_order_acquire);
	if (!e->code) return false;
	if (e->code == 2) { snprintf(msg, n, "device %d failed (its own error ends its run), so the group stopped", e->missing); return true; }
	snprintf(msg, n, "device %d waited %lld ms at collective %d (round %lld) for device %d, which never arrived (option tp_timeout_ms)", e->waiting, (long long)e->ms, e->point,
	         (long long)e->round, e->missing);
	return true;
}

extern "C" __attribute__((visibility("default"))) void skein_ggml_tp_reset(int64_t id)
{
	std::lock_guard<std::mutex> l(g_tp_mu);
	auto it = g_tp_groups.find(id);
	if (it == g_tp_groups.end()) return;
	TpGroup *g = it->second;
	memset(g->base, 0, 4096 + sizeof(int64_t) * (size_t)g->k * TP_NB);
	memset(g->host_rounds, 0, sizeof g->host_rounds);
	for (auto &a : g->arrived) a.store(0);
	std::atomic_thread_fence(std::memory_order_seq_cst);
#ifdef SKEIN_GGML_CUDA_KERNELS
	skein_tp_dev_reset(id);
#endif
}

/* a device of the group failed on its own: the group's error, so that the others stop waiting for it (the group made here when no device has
 * reached a collective yet: a device that fails before its first run would otherwise leave the others waiting out their timeout) */
extern "C" __attribute__((visibility("default"))) void skein_ggml_tp_fail(int64_t id, int k, int rank)
{
	TpGroup *g = tp_group(id, k);
	if (!g) return;
	std::lock_guard<std::mutex> l(g_tp_mu);
	TpErr *e = g->err;
	if (e->code) return;
	e->waiting = -1; e->missing = rank; e->point = -1; e->round = 0; e->ms = 0;
	std::atomic_thread_fence(std::memory_order_seq_cst);
	e->code = 2;
}

extern "C" __attribute__((visibility("default"))) void skein_ggml_tp_release(int64_t id)
{
	std::lock_guard<std::mutex> l(g_tp_mu);
	auto it = g_tp_groups.find(id);
	if (it == g_tp_groups.end()) return;
	TpGroup *g = it->second;
#ifdef SKEIN_GGML_CUDA_KERNELS
	skein_tp_dev_release(id);
	if (g->pinned) skein_tp_pinned_free(g->base);
#endif
	if (!g->pinned) free(g->base);
	delete g;
	g_tp_groups.erase(it);
}

/* the protocol on the host: each block's rounds in turn, the waits bounded */
bool tp_cpu_collective(const TpColl &c, const TpShape &sh, const float *x, float *out)
{
	TpGroup *g = tp_group(c.id, c.k);
	if (!g) return false;
	g->arrived[c.rank].fetch_add(1);   /* (a CPU rank's host is its device: the count only, for the GPU ranks' tp_arrive) */
	const int k = c.k, me = c.rank;
	int64_t span = 0;   /* the floats of the payload a rank sends: the largest */
	if (c.kind == 0) span = sh.n;
	else for (int q = 0; q < k; q++) span = std::max<int64_t>(span, sh.outer * c.sizes[q] * sh.inner);
	const int64_t per = (int64_t)TP_NB * TP_CB, rounds = (span + per - 1) / per;
	const int64_t mine = c.kind == 0 ? sh.n : sh.outer * c.sizes[me] * sh.inner;
	auto t0 = std::chrono::steady_clock::now();
	for (int64_t rr = 0; rr < rounds; rr++) {
		for (int b = 0; b < TP_NB; b++) {
			const int64_t r = g->host_rounds[me][b] + 1, base = rr * per + (int64_t)b * TP_CB;
			const int64_t len = std::max<int64_t>(0, std::min<int64_t>(TP_CB, mine - base));
			if (len) memcpy(g->stage((int)(r & 1), me, b), x + base, (size_t)len * sizeof(float));
			std::atomic_thread_fence(std::memory_order_seq_cst);
			g->flags[(size_t)me * TP_NB + b] = r;
		}
		for (int b = 0; b < TP_NB; b++) {
			const int64_t r = g->host_rounds[me][b] + 1, base = rr * per + (int64_t)b * TP_CB;
			for (int q = 0; q < k; q++)
				for (int spin = 0; g->flags[(size_t)q * TP_NB + b] < r; spin++) {
					if (g->err->code) return false;
					if ((spin & 1023) == 1023) {
						int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
						if (ms > c.timeout_ms) {
							if (!g->err->code) { g->err->waiting = me; g->err->missing = q; g->err->point = c.point; g->err->round = r; g->err->ms = c.timeout_ms; std::atomic_thread_fence(std::memory_order_seq_cst); g->err->code = 1; }
							return false;
						}
						std::this_thread::yield();
					}
				}
			std::atomic_thread_fence(std::memory_order_seq_cst);
			const int par = (int)(r & 1);
			if (c.kind == 0) {
				const int64_t len = std::max<int64_t>(0, std::min<int64_t>(TP_CB, sh.n - base));
				for (int64_t i = 0; i < len; i++) {   /* (rank 0 first: the sum in device order) */
					float acc = me == 0 ? x[base + i] : g->stage(par, 0, b)[i];
					for (int q = 1; q < k; q++) acc += q == me ? x[base + i] : g->stage(par, q, b)[i];
					out[base + i] = acc;
				}
			} else {
				for (int q = 0; q < k; q++) {
					const int64_t rowq = c.sizes[q] * sh.inner, mq = sh.outer * rowq;
					const int64_t len = std::max<int64_t>(0, std::min<int64_t>(TP_CB, mq - base));
					const float *src = q == me ? x + base : g->stage(par, q, b);
					for (int64_t i = 0; i < len; i++) {
						const int64_t e = base + i, row = e / rowq, rem = e % rowq;
						out[row * sh.total * sh.inner + sh.off[q] * sh.inner + rem] = src[i];
					}
				}
			}
			g->host_rounds[me][b] = r;
		}
	}
	return true;
}
