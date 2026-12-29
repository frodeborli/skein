// SPDX-License-Identifier: MIT OR Apache-2.0
// One CUDA graph for a whole run of a plan (round 88): ggml's parts and the plugin's own kernels, launched on the backend's one stream, captured
// together and replayed. ggml-cuda keeps a CUDA graph per part otherwise, and every own kernel cuts the run into one more part (a launch of its
// own: 12-15 us of the host's time each, round 87). Used when the plugin starts with SKEIN_GGML_RUN_GRAPHS=1, which turns ggml's own graphs off
// (GGML_CUDA_DISABLE_GRAPHS: they cannot be captured inside another capture).
#include "common.cuh"
#include "mmvq.cuh"
#if __has_include("graph.cuh")
#include "graph.cuh"   /* (ggml 1.0: ggml_cuda_graph is defined there) */
#endif
#include "ggml-backend-impl.h"

/* whether ggml-cuda runs this MUL_MAT_ID without synchronizing its stream (ggml_cuda_graph_check_compability's rule, the same function) */
extern "C" bool skein_mmid_capturable(const ggml_tensor *node, int device)
{
	const int cc = ggml_cuda_info().devices[device].cc;
	return ggml_is_quantized(node->src[0]->type) && node->ne[2] <= get_mmvq_mmid_max_batch(node->src[0]->type, cc);
}

/* (round 91) ggml-cuda's own CUDA graph of the part whose first node is key on (off false) or off, for a plan whose whole run is captured while ggml's
 * graphs are on for the others: a part cannot be captured inside the run's capture. ggml keeps the flag per part (disable_due_to_gpu_arch, which
 * nothing clears); an entry ggml evicts after 10 s unused comes back with it clear, so it is set before every compute of the part */
extern "C" void skein_ggml_graph_off(ggml_backend_t be, const void *key, bool off)
{
#ifdef USE_CUDA_GRAPH
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ctx->cuda_graph(key)->disable_due_to_gpu_arch = off;
#else
	(void)be; (void)key; (void)off;
#endif
}

/* (issue #6, the test hook pool_test) a request of bytes to ggml-cuda's pool of temporary memory, given back at once: past what the device has, ggml aborts */
extern "C" void skein_pool_alloc_test(ggml_backend_t be, size_t bytes)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	ggml_cuda_pool_alloc<char> a(ctx->pool(), bytes);
}

extern "C" int skein_backend_device(ggml_backend_t be) { return ((ggml_backend_cuda_context *)be->context)->device; }

/* the stream captured from here on (relaxed: ggml's pools may allocate meanwhile, as in ggml's own capture). 0 on success */
extern "C" int skein_capture_begin(ggml_backend_t be)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	return cudaStreamBeginCapture(ctx->stream(), cudaStreamCaptureModeRelaxed) == cudaSuccess ? 0 : (cudaGetLastError(), 1);
}

/* (ternary round 11) a test hook: the next instantiation fails as out of memory; and where set, the device memory the last instantiation took (with
 * its upload) is written there (measured: SKEIN_GGML_TRACE) */
extern "C" { bool skein_graph_fail_next = false; size_t *skein_graph_bytes_seen = nullptr; }

/* the capture ended; ok: what was captured is good (else it is dropped). *exec: the executable graph, updated in place when it has the same
 * topology, else made anew (the old one destroyed). 0 on success; nonzero: no graph (*exec NULL), the run's work was not done (2: the device's memory ran out
 * making it) */
extern "C" int skein_capture_end(ggml_backend_t be, bool ok, void **exec)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	cudaGraph_t graph = nullptr;
	cudaError_t e = cudaStreamEndCapture(ctx->stream(), &graph);
	if (e != cudaSuccess || !ok || !graph) {
		cudaGetLastError();
		if (graph) cudaGraphDestroy(graph);
		return 1;
	}
	cudaGraphExec_t x = (cudaGraphExec_t)*exec;
	if (x) {
		cudaGraphExecUpdateResultInfo info;
		if (cudaGraphExecUpdate(x, graph, &info) != cudaSuccess) { cudaGetLastError(); cudaGraphExecDestroy(x); x = nullptr; }
	}
	int r = 0;
	if (!x) {
		size_t f0 = 0, f1 = 0, tot = 0;
		if (skein_graph_bytes_seen) cudaMemGetInfo(&f0, &tot);
		cudaError_t ie = skein_graph_fail_next ? cudaErrorMemoryAllocation : cudaGraphInstantiate(&x, graph, 0);
		skein_graph_fail_next = false;
		if (ie != cudaSuccess) { cudaGetLastError(); x = nullptr; r = ie == cudaErrorMemoryAllocation ? 2 : 1; }
		else if (skein_graph_bytes_seen) { cudaGraphUpload(x, ctx->stream()); cudaStreamSynchronize(ctx->stream()); cudaMemGetInfo(&f1, &tot); *skein_graph_bytes_seen = f0 > f1 ? f0 - f1 : 0; }
	}
	cudaGraphDestroy(graph);
	*exec = x;
	return x ? 0 : r ? r : 1;
}

/* (a deferred run's guard flags) whether the event of a queued run has happened: queried, not waited for */
extern "C" bool skein_event_done(ggml_backend_event_t e) { const cudaError_t q = cudaEventQuery((cudaEvent_t)e->context); if (q == cudaErrorNotReady) { cudaGetLastError(); return false; } return true; }

extern "C" int skein_graph_launch(ggml_backend_t be, void *exec)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	return cudaGraphLaunch((cudaGraphExec_t)exec, ctx->stream()) == cudaSuccess ? 0 : (cudaGetLastError(), 1);
}

extern "C" void skein_graph_free(void *exec) { if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec); }

/* (round 96) a table read where it is in host memory: its pages registered with the driver, mapped and read-only, so that the device reads its rows
 * over the bus (a lookup-only table: the rows a run takes, gathered on the device from the token ids on the device, with no copy through the host).
 * Counted per page range: a range registered once however many plans read it, released by its last. 0 on success */
#include <map>
#include <mutex>
#include <unistd.h>
static std::mutex host_map_mu;
static std::map<uintptr_t, std::pair<size_t, int>> host_maps;   /* page-aligned base -> its bytes, its users */
static void host_range(const void *p, size_t n, uintptr_t &b, size_t &len)
{
	const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
	b = (uintptr_t)p & ~(pg - 1);
	len = (((uintptr_t)p + n + pg - 1) & ~(pg - 1)) - b;
}
extern "C" int skein_host_map(const void *p, size_t n)
{
	uintptr_t b; size_t len;
	host_range(p, n, b, len);
	std::lock_guard<std::mutex> lk(host_map_mu);
	auto it = host_maps.find(b);
	if (it != host_maps.end() && it->second.first == len) { it->second.second++; return 0; }
	for (auto &e : host_maps) if (b < e.first + e.second.first && e.first < b + len) return 1;   /* (overlaps another range: not registered twice) */
	int dev = 0;
	int ro = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, dev);
	if (cudaHostRegister((void *)b, len, cudaHostRegisterMapped | cudaHostRegisterPortable | (ro ? cudaHostRegisterReadOnly : 0)) != cudaSuccess) { cudaGetLastError(); return 1; }
	void *d = nullptr;
	if (cudaHostGetDevicePointer(&d, (void *)b, 0) != cudaSuccess || d != (void *)b) {   /* (the device reads it at the host's address: unified addressing) */
		cudaGetLastError();
		cudaHostUnregister((void *)b);
		return 1;
	}
	host_maps[b] = { len, 1 };
	return 0;
}
/* (round 96) how many bytes from p (of n) a copy may take in one piece: up to the first edge of a registered range inside [p, p + n). A copy
 * from or to host memory that starts in a registered range and ends past it fails (CUDA takes the whole copy for pinned memory: "invalid
 * argument"), and a registered table's pages hold its neighbours too (other weights of a file, the heap's allocations) */
extern "C" size_t skein_host_cut(const void *p, size_t n)
{
	const uintptr_t a = (uintptr_t)p, e = a + n;
	uintptr_t cut = e;
	std::lock_guard<std::mutex> lk(host_map_mu);
	for (auto &m : host_maps) {
		const uintptr_t b = m.first, be = m.first + m.second.first;
		if (b > a && b < cut) cut = b;
		if (be > a && be < cut) cut = be;
	}
	return (size_t)(cut - a);
}

extern "C" void skein_host_unmap(const void *p, size_t n)
{
	uintptr_t b; size_t len;
	host_range(p, n, b, len);
	std::lock_guard<std::mutex> lk(host_map_mu);
	auto it = host_maps.find(b);
	if (it == host_maps.end() || --it->second.second > 0) return;
	cudaHostUnregister((void *)b);
	cudaGetLastError();
	host_maps.erase(it);
}
