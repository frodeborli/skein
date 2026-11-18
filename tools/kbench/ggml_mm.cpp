// SPDX-License-Identifier: MIT OR Apache-2.0
// ggml_mm: ggml's own product of a block-quantised weight by B activation columns on one device, timed per call.
//   ggml_mm <device: CUDA0|Vulkan0|...> <type: q4_K|q8_0|...> <K> <N> <B list, e.g. 1,2,4,8,16,32> [iterations 200]
// Prints one JSON line per B: microseconds per product (the median of the batches of iterations) and the weight bandwidth that is. The kernel
// ggml chooses is ggml's (on CUDA: MMVQ up to its crossover, then MMQ; a build with the crossover patch reads GGML_CUDA_MMVQ_MAX_<type>).
// Build: c++ -O2 -std=c++17 ggml_mm.cpp -I<ggml/include> -L<ggml lib dir> -lggml -lggml-base -Wl,-rpath,<ggml lib dir>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main(int argc, char **argv)
{
	if (argc < 6) { fprintf(stderr, "usage: ggml_mm <device> <type> <K> <N> <B,B,...> [iterations]\n"); return 2; }
	const char *devname = argv[1];
	ggml_type type = GGML_TYPE_COUNT;
	for (int t = 0; t < GGML_TYPE_COUNT; t++) if (ggml_type_name((ggml_type)t) && !strcmp(ggml_type_name((ggml_type)t), argv[2])) type = (ggml_type)t;
	if (type == GGML_TYPE_COUNT) { fprintf(stderr, "unknown type %s\n", argv[2]); return 2; }
	int64_t K = atoll(argv[3]), N = atoll(argv[4]);
	std::vector<int> Bs;
	for (char *s = argv[5]; *s;) { Bs.push_back(atoi(s)); while (*s && *s != ',') s++; if (*s) s++; }
	int iters = argc > 6 ? atoi(argv[6]) : 200;
	ggml_backend_dev_t dev = ggml_backend_dev_by_name(devname);
	if (!dev) { fprintf(stderr, "no device %s\n", devname); return 2; }
	ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
	// the weight: random Float32 values quantised by ggml (valid blocks: scales and minimums as a real model's)
	std::mt19937 rng(7);
	std::normal_distribution<float> nd(0.0f, 0.02f);
	std::vector<float> wf((size_t)(K * N));
	for (float &x : wf) x = nd(rng);
	size_t wbytes = ggml_row_size(type, K) * N;
	std::vector<uint8_t> wq(wbytes);
	ggml_quantize_chunk(type, wf.data(), wq.data(), 0, N, K, nullptr);
	for (int B : Bs) {
		ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
		ggml_context *ctx = ggml_init(ip);
		ggml_tensor *w = ggml_new_tensor_2d(ctx, type, K, N);
		ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
		ggml_tensor *y = ggml_mul_mat(ctx, w, x);
		ggml_cgraph *gf = ggml_new_graph(ctx);
		ggml_build_forward_expand(gf, y);
		ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
		ggml_backend_tensor_set(w, wq.data(), 0, wbytes);
		std::vector<float> xf((size_t)(K * B));
		for (float &v : xf) v = nd(rng) * 50;
		ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
		for (int i = 0; i < 10; i++) ggml_backend_graph_compute(be, gf);
		ggml_backend_synchronize(be);
		std::vector<double> per;
		for (int r = 0; r < 5; r++) {
			auto t0 = std::chrono::steady_clock::now();
			for (int i = 0; i < iters / 5; i++) ggml_backend_graph_compute(be, gf);
			ggml_backend_synchronize(be);
			per.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (iters / 5));
		}
		std::sort(per.begin(), per.end());
		double us = per[per.size() / 2];
		printf("{\"device\":\"%s\",\"type\":\"%s\",\"K\":%lld,\"N\":%lld,\"B\":%d,\"us\":%.2f,\"weight_GBps\":%.1f}\n", devname, argv[2], (long long)K, (long long)N, B, us, wbytes / us / 1e3);
		fflush(stdout);
		ggml_backend_buffer_free(buf);
		ggml_free(ctx);
	}
	ggml_backend_free(be);
	return 0;
}
