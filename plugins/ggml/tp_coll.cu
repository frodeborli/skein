// SPDX-License-Identifier: MIT OR Apache-2.0
// Tensor parallelism's device collectives on ggml-cuda (tp_coll.h: the protocol): one kernel of TP_NB blocks on the backend's stream, through the
// group's pinned host memory (mapped: no copy is launched), its waits bounded by the device's clock (%globaltimer). A device's rounds are counted
// in its own memory, so that a captured run (run_graph.cu) replays them right.
#include "dev_oom.h"
#include "common.cuh"
#include "pdl.cuh"
#include "ggml-backend-impl.h"
#include "tp_coll.h"
#include <map>
#include <mutex>

struct TpArgs {
	const float *x;
	float *out;
	volatile int64_t *flags;
	float *staging;
	TpErr *err;
	int64_t *rounds;   /* this device's counters (TP_NB) */
	int k, rank, kind, point;
	int64_t n, outer, inner, total;
	int64_t sizes[TP_MAX], off[TP_MAX];
	int64_t timeout_ns, timeout_ms;
};

static __device__ __forceinline__ uint64_t tp_now() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

__global__ void tp_coll_kernel(TpArgs a)
{
	ggml_cuda_pdl_sync();
	const int b = blockIdx.x, tid = threadIdx.x;
	__shared__ int64_t r0;
	__shared__ int stop;
	if (tid == 0) { r0 = a.rounds[b]; stop = 0; }
	__syncthreads();
	int64_t span = 0;
	if (a.kind == 0) span = a.n;
	else for (int q = 0; q < a.k; q++) span = max(span, a.outer * a.sizes[q] * a.inner);
	const int64_t per = (int64_t)TP_NB * TP_CB, rounds = (span + per - 1) / per;
	const int64_t mine = a.kind == 0 ? a.n : a.outer * a.sizes[a.rank] * a.inner;
	auto stage = [&](int par, int q) { return a.staging + (((size_t)par * a.k + q) * TP_NB + b) * TP_CB; };
	for (int64_t rr = 0; rr < rounds; rr++) {
		const int64_t r = r0 + rr + 1, base = rr * per + (int64_t)b * TP_CB;
		const int par = (int)(r & 1);
		const int64_t len = max((int64_t)0, min(TP_CB, mine - base));
		float *dst = stage(par, a.rank);
		for (int64_t i = tid; i < len; i += blockDim.x) dst[i] = a.x[base + i];
		__syncthreads();
		if (tid == 0) {
			__threadfence_system();
			a.flags[(size_t)a.rank * TP_NB + b] = r;
			const uint64_t t0 = tp_now();
			for (int q = 0; q < a.k && !stop; q++)
				while (a.flags[(size_t)q * TP_NB + b] < r) {
					if (a.err->code) { stop = 1; break; }
					if (tp_now() - t0 > (uint64_t)a.timeout_ns) {
						if (!a.err->code) {
							a.err->waiting = a.rank; a.err->missing = q; a.err->point = a.point; a.err->round = r; a.err->ms = a.timeout_ms;
							__threadfence_system();
							a.err->code = 1;
							__threadfence_system();
						}
						stop = 1;
						break;
					}
				}
			__threadfence_system();
		}
		__syncthreads();
		if (stop) return;   /* (the counters are left: the group is reset before its next run) */
		if (a.kind == 0) {
			const int64_t n = max((int64_t)0, min(TP_CB, a.n - base));
			for (int64_t i = tid; i < n; i += blockDim.x) {   /* (rank 0 first: the sum in device order) */
				float acc = a.rank == 0 ? a.x[base + i] : ((volatile float *)stage(par, 0))[i];
				for (int q = 1; q < a.k; q++) acc += q == a.rank ? a.x[base + i] : ((volatile float *)stage(par, q))[i];
				a.out[base + i] = acc;
			}
		} else {
			for (int q = 0; q < a.k; q++) {
				const int64_t rowq = a.sizes[q] * a.inner, mq = a.outer * rowq;
				const int64_t n = max((int64_t)0, min(TP_CB, mq - base));
				const float *src = q == a.rank ? a.x + base : stage(par, q);
				for (int64_t i = tid; i < n; i += blockDim.x) {
					const int64_t e = base + i, row = e / rowq, rem = e % rowq;
					a.out[row * a.total * a.inner + a.off[q] * a.inner + rem] = q == a.rank ? src[i] : ((volatile const float *)src)[i];
				}
			}
		}
		__syncthreads();
	}
	if (tid == 0) a.rounds[b] = r0 + rounds;
}

namespace {
struct DevCounters { int device; int64_t *p; };
std::mutex g_dev_mu;
std::map<std::pair<int64_t, int>, DevCounters> g_dev_counters;   /* (group, rank) -> its counters on its device */
}

extern "C" void *skein_tp_pinned_alloc(size_t bytes)
{
	void *p = nullptr;
	if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) { cudaGetLastError(); return nullptr; }
	return p;
}
extern "C" void skein_tp_pinned_free(void *p) { if (p) cudaFreeHost(p); }

extern "C" void skein_tp_dev_reset(int64_t id)
{
	std::lock_guard<std::mutex> l(g_dev_mu);
	for (auto &e : g_dev_counters)
		if (e.first.first == id) { ggml_cuda_set_device(e.second.device); cudaMemset(e.second.p, 0, TP_NB * sizeof(int64_t)); cudaDeviceSynchronize(); }
}

extern "C" void skein_tp_dev_release(int64_t id)
{
	std::lock_guard<std::mutex> l(g_dev_mu);
	for (auto it = g_dev_counters.begin(); it != g_dev_counters.end();) {
		if (it->first.first != id) { ++it; continue; }
		ggml_cuda_set_device(it->second.device);
		cudaFree(it->second.p);
		it = g_dev_counters.erase(it);
	}
}

/* one collective of rank c.rank on the backend's stream; 0 when launched */
extern "C" int skein_tp_collective(ggml_backend_t be, const TpColl *c, const TpShape *sh, const float *x, float *out)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	TpGroup *g = tp_group(c->id, c->k);
	if (!g) return 1;
	int64_t *rounds = nullptr;
	{
		std::lock_guard<std::mutex> l(g_dev_mu);
		auto it = g_dev_counters.find({ c->id, c->rank });
		if (it == g_dev_counters.end()) {
			if (skein_dev_malloc((void **)&rounds, TP_NB * sizeof(int64_t)) != 0) { return 1; }
			cudaMemsetAsync(rounds, 0, TP_NB * sizeof(int64_t), ctx->stream());
			g_dev_counters[{ c->id, c->rank }] = { ctx->device, rounds };
		} else rounds = it->second.p;
	}
	TpArgs a{};
	a.x = x; a.out = out;
	void *dp = nullptr;
	if (cudaHostGetDevicePointer(&dp, g->base, 0) != cudaSuccess) { cudaGetLastError(); return 1; }
	char *db = (char *)dp;
	a.err = (TpErr *)db;
	a.flags = (volatile int64_t *)(db + ((char *)g->flags - (char *)g->base));
	a.staging = (float *)(db + ((char *)g->staging - (char *)g->base));
	a.rounds = rounds;
	a.k = c->k; a.rank = c->rank; a.kind = c->kind; a.point = c->point;
	a.n = sh->n; a.outer = sh->outer; a.inner = sh->inner; a.total = sh->total;
	for (int q = 0; q < c->k; q++) { a.sizes[q] = c->sizes[q]; a.off[q] = sh->off[q]; }
	a.timeout_ms = c->timeout_ms;
	a.timeout_ns = c->timeout_ms * 1000000;
	cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
	if (cudaStreamIsCapturing(ctx->stream(), &cs) != cudaSuccess) { cudaGetLastError(); return 1; }
	if (cs == cudaStreamCaptureStatusNone && !tp_arrive(*c, 1, true)) return 1;   /* (a capture runs nothing: its graph's launch counts, backend.cpp) */
	tp_coll_kernel<<<dim3(TP_NB), dim3(256), 0, ctx->stream()>>>(a);   /* (not skein_launch: that takes ggml-cuda's launch mutex, tp_arrive()) */
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
