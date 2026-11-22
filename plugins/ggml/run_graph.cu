// SPDX-License-Identifier: MIT OR Apache-2.0
// One CUDA graph for a whole run of a plan (round 88): ggml's parts and the plugin's own kernels, launched on the backend's one stream, captured
// together and replayed. ggml-cuda keeps a CUDA graph per part otherwise, and every own kernel cuts the run into one more part (a launch of its
// own: 12-15 us of the host's time each, round 87). Used when the plugin starts with SKEIN_GGML_RUN_GRAPHS=1, which turns ggml's own graphs off
// (GGML_CUDA_DISABLE_GRAPHS: they cannot be captured inside another capture).
#include "common.cuh"
#include "mmvq.cuh"
#include "ggml-backend-impl.h"

/* whether ggml-cuda runs this MUL_MAT_ID without synchronizing its stream (ggml_cuda_graph_check_compability's rule, the same function) */
extern "C" bool skein_mmid_capturable(const ggml_tensor *node, int device)
{
	const int cc = ggml_cuda_info().devices[device].cc;
	return ggml_is_quantized(node->src[0]->type) && node->ne[2] <= get_mmvq_mmid_max_batch(node->src[0]->type, cc);
}

extern "C" int skein_backend_device(ggml_backend_t be) { return ((ggml_backend_cuda_context *)be->context)->device; }

/* the stream captured from here on (relaxed: ggml's pools may allocate meanwhile, as in ggml's own capture). 0 on success */
extern "C" int skein_capture_begin(ggml_backend_t be)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	return cudaStreamBeginCapture(ctx->stream(), cudaStreamCaptureModeRelaxed) == cudaSuccess ? 0 : (cudaGetLastError(), 1);
}

/* the capture ended; ok: what was captured is good (else it is dropped). *exec: the executable graph, updated in place when it has the same
 * topology, else made anew (the old one destroyed). 0 on success; nonzero: no graph (*exec NULL), the run's work was not done */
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
	if (!x && cudaGraphInstantiate(&x, graph, 0) != cudaSuccess) { cudaGetLastError(); x = nullptr; }
	cudaGraphDestroy(graph);
	*exec = x;
	return x ? 0 : 1;
}

extern "C" int skein_graph_launch(ggml_backend_t be, void *exec)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	return cudaGraphLaunch((cudaGraphExec_t)exec, ctx->stream()) == cudaSuccess ? 0 : (cudaGetLastError(), 1);
}

extern "C" void skein_graph_free(void *exec) { if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec); }
