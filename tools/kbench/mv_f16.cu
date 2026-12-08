// SPDX-License-Identifier: MIT OR Apache-2.0
// mv_f16: the plugin's product of a Float16 weight of few rows by 2 to 16 Float32 activation rows (plugins/ggml/mv_f16.cuh), checked and timed.
//   mv_f16 <K> <N> <M list, e.g. 2,4,8,16> [iterations 200]
// Checked against a Float64 product (|error| / sum |w x|); one JSON line per M and K slices S: us a product (cudaEvents, the median of 5
// batches), GB/s on the weight's bytes; per K slice count S (1, the rule's, 4, 10, 20).
// Build: nvcc -O3 -std=c++17 -arch=sm_86 mv_f16.cu
#include "../../plugins/ggml/mv_f16.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char **argv)
{
	if (argc < 4) { fprintf(stderr, "usage: mv_f16 <K> <N> <M list> [iterations]\n"); return 2; }
	const int K = atoi(argv[1]), N = atoi(argv[2]), iters = argc > 4 ? atoi(argv[4]) : 200;
	std::vector<int> Ms; for (std::string a = argv[3]; !a.empty();) { size_t p = a.find(','); Ms.push_back(std::stoi(a.substr(0, p))); a = p == std::string::npos ? "" : a.substr(p + 1); }
	std::mt19937 rng(1); std::uniform_real_distribution<float> u(-1.0f, 1.0f);
	std::vector<half> w((size_t)N * K); std::vector<float> x((size_t)16 * K);
	for (auto &v : w) v = __float2half(u(rng) * 0.05f);
	for (auto &v : x) v = u(rng) * 4.0f;
	half *dw; float *dx, *dy, *dpart;
	CK(cudaMalloc(&dw, w.size() * 2)); CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dy, (size_t)16 * N * 4)); CK(cudaMalloc(&dpart, (size_t)16 * N * 4 * (K / 256 + 1)));
	int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
	CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
	cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
	bool all = true;
	for (int M : Ms)
		for (int S : { 1, 0, 4, 10, 20 }) {
			if (S == 0) S = skein_mv16_slices(K, N, nsm);
			skein_mv16(dw, dx, dy, dpart, K, N, M, S, 0);
			CK(cudaDeviceSynchronize());
			std::vector<float> y((size_t)M * N); CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
			double err = 0;
			for (int m = 0; m < M; m++)
				for (int n = 0; n < N; n += std::max(1, N / 64)) {   // (up to 64 rows checked)
					double s = 0, a = 0;
					for (int k = 0; k < K; k++) { const double p = (double)__half2float(w[(size_t)n * K + k]) * x[(size_t)m * K + k]; s += p; a += std::fabs(p); }
					err = std::max(err, std::fabs(s - y[(size_t)m * N + n]) / (a > 0 ? a : 1));
				}
			const bool ok = err < 1e-6; all = all && ok;
			std::vector<float> t;
			for (int b = 0; b < 5; b++) {
				CK(cudaEventRecord(e0));
				for (int i = 0; i < iters; i++) skein_mv16(dw, dx, dy, dpart, K, N, M, S, 0);
				CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
				float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1e3f / iters);
			}
			std::sort(t.begin(), t.end());
			printf("{\"K\":%d,\"N\":%d,\"M\":%d,\"S\":%d,\"ok\":%s,\"max_rel_err\":%.2g,\"us\":%.2f,\"GBs\":%.0f}\n", K, N, M, S, ok ? "true" : "false", err, t[2],
			       (double)N * K * 2 / t[2] / 1e3);
		}
	puts(all ? "all ok" : "FAILED");
	return all ? 0 : 1;
}
