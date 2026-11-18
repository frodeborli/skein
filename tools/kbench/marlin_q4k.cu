// SPDX-License-Identifier: MIT OR Apache-2.0
// marlin_q4k: a Marlin-style Q4_K product (docs/design/marlin-q4k.md), its reference check and its timing.
//   marlin_q4k <K> <N> <B list, e.g. 1,2,4,8,16,32> [iterations 200] [config name or "all"] [row groups per block, list (2)]
// The kernel and the repack are the plugin's (plugins/ggml/marlin_q4k.cuh); configs are its template instances (m tiles a warp, n tiles, warps,
// H: fp16 sums of a chunk, minimum blocks an SM). The plugin's choice: mt1_nt1_w4 (B <= 8), mt1_nt2_w8_htrue_m2 (16), mt1_nt4_w8_htrue_m2 (32).
// MQ_NOSTAGE=1: the product kernel's time alone (the activation staged once, for the check).
// The weight: random Float32 values quantised by ggml (as tools/kbench/ggml_mm.cpp, same seed), repacked once into the A-fragment order of
// ggml-cuda/mma.cuh's tile<16,8,half2>. Checks each config against ggml's dequantisation followed by a Float64 product (|error| / S, S = sum_k |w x|)
// and prints one JSON line per config and B: microseconds per product (median of 5 batches, the staging kernel included).
// Build: nvcc -O3 -std=c++17 -arch=sm_86 marlin_q4k.cu -I<llama.cpp>/ggml/include -I<llama.cpp>/ggml/src -I<llama.cpp>/ggml/src/ggml-cuda
//          -L<ggml lib dir> -lggml-base -Xlinker -rpath,<ggml lib dir>
#include "../../plugins/ggml/marlin_q4k.cuh"
#include <algorithm>
#include <chrono>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// ---- reference: Float64 dot products of ggml's dequantised weight -------------------------------------------------------------------------
static __global__ void ref_kernel(const float *w, const float *x, double *y, double *s, int K, int N, int B)
{
	const int row = blockIdx.x * blockDim.x + threadIdx.x, col = blockIdx.y;
	if (row >= N) return;
	double acc = 0, mag = 0;
	for (int k = 0; k < K; k++) { double p = (double)w[(size_t)row * K + k] * x[(size_t)col * K + k]; acc += p; mag += fabs(p); }
	y[(size_t)col * N + row] = acc;
	s[(size_t)col * N + row] = mag;
}

// ---- driver ---------------------------------------------------------------------------------------------------------------------------------
struct Config {
	const char *name;
	int rows_per_block;   // WARPS * MT * 16
	int nt_max;           // largest B / 8 this instance serves
	void (*launch)(dim3, size_t, const uint4 *, const half *, const int *, float *, int, int, int, int);
	void (*setup)(size_t);
};

template <int MT, int NT, int WARPS, bool H, int MINB> static void launch_t(dim3 grid, size_t smem, const uint4 *qw, const half *xh, const int *xe, float *y, int K, int N, int B, int rpt)
{
	q4k_mma_kernel<MT, NT, WARPS, H, MINB><<<grid, dim3(32, WARPS), smem>>>(qw, xh, xe, y, K, N, B, rpt);
}
template <int MT, int NT, int WARPS, bool H, int MINB> static void setup_t(size_t smem)
{
	CK(cudaFuncSetAttribute(q4k_mma_kernel<MT, NT, WARPS, H, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
}
#define CFG(MT, NT, W) { "mt" #MT "_nt" #NT "_w" #W, (W) * (MT) * 16, NT, launch_t<MT, NT, W, false, 1>, setup_t<MT, NT, W, false, 1> }
#define CFGH(MT, NT, W) { "mt" #MT "_nt" #NT "_w" #W "_h", (W) * (MT) * 16, NT, launch_t<MT, NT, W, true, 1>, setup_t<MT, NT, W, true, 1> }
#define CFGM(MT, NT, W, H, M) { "mt" #MT "_nt" #NT "_w" #W "_h" #H "_m" #M, (W) * (MT) * 16, NT, launch_t<MT, NT, W, H, M>, setup_t<MT, NT, W, H, M> }

static const Config configs[] = {
	CFG(1, 1, 8), CFG(2, 1, 8), CFG(1, 1, 4), CFG(2, 1, 4), CFG(4, 1, 4),
	CFG(1, 2, 8), CFG(2, 2, 8), CFG(1, 2, 4), CFG(2, 2, 4),
	CFG(1, 4, 8), CFG(2, 4, 8), CFG(1, 4, 4), CFG(2, 4, 4),
	CFGH(1, 2, 8), CFGH(2, 2, 8), CFGH(2, 2, 4), CFGH(1, 4, 8), CFGH(2, 4, 8), CFGH(2, 4, 4),
	CFGM(1, 1, 8, false, 2), CFGM(2, 1, 8, false, 2), CFGM(1, 1, 4, false, 4), CFGM(2, 1, 4, false, 3),
	CFGM(1, 2, 8, true, 2), CFGM(1, 4, 8, true, 2), CFGM(2, 2, 4, true, 2), CFGM(2, 4, 4, true, 2), CFGM(1, 4, 4, true, 4),
};

int main(int argc, char **argv)
{
	if (argc < 4) { fprintf(stderr, "usage: marlin_q4k <K> <N> <B,B,...> [iterations] [config|all] [row groups per block, list (2)]\n"); return 2; }
	const int64_t K = atoll(argv[1]), N = atoll(argv[2]);
	std::vector<int> Bs;
	for (char *s = argv[3]; *s;) { Bs.push_back(atoi(s)); while (*s && *s != ',') s++; if (*s) s++; }
	const int iters = argc > 4 ? atoi(argv[4]) : 200;
	const std::string which = argc > 5 ? argv[5] : "all";
	auto ints = [](const char *s) { std::vector<int> v; while (*s) { v.push_back(atoi(s)); while (*s && *s != ',') s++; if (*s) s++; } return v; };
	const std::vector<int> rpt_list = ints(argc > 6 ? argv[6] : "2");
	const int nb = (int)(K / 256);

	std::mt19937 rng(7);
	std::normal_distribution<float> nd(0.0f, 0.02f);
	std::vector<float> wf((size_t)(K * N));
	for (float &v : wf) v = nd(rng);
	std::vector<block_q4_K> wq((size_t)(N * nb));
	ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), wq.data(), 0, N, K, nullptr);
	std::vector<float> wd((size_t)(K * N));
	ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(wq.data(), wd.data(), K * N);
	std::vector<uint8_t> qw(q4k_mma_bytes(K, N));
	if (!q4k_mma_repack(wq.data(), K, N, qw.data(), 0, N / 16)) fprintf(stderr, "a scale out of the kernel's range\n");

	int bmax = *std::max_element(Bs.begin(), Bs.end());
	std::vector<float> xf((size_t)(K * bmax));
	for (float &v : xf) v = nd(rng) * 50;

	uint4 *d_qw; float *d_x, *d_y, *d_wd; double *d_ry, *d_rs;
	CK(cudaMalloc(&d_qw, qw.size()));
	half *d_xh; int *d_xe;
	CK(cudaMalloc(&d_xh, (size_t)K * bmax * 2)); CK(cudaMalloc(&d_xe, (size_t)nb * bmax * 4));
	CK(cudaMalloc(&d_x, xf.size() * 4)); CK(cudaMalloc(&d_y, (size_t)N * bmax * 4));
	CK(cudaMalloc(&d_wd, wd.size() * 4)); CK(cudaMalloc(&d_ry, (size_t)N * bmax * 8)); CK(cudaMalloc(&d_rs, (size_t)N * bmax * 8));
	CK(cudaMemcpy(d_qw, qw.data(), qw.size(), cudaMemcpyHostToDevice));
	CK(cudaMemcpy(d_x, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
	CK(cudaMemcpy(d_wd, wd.data(), wd.size() * 4, cudaMemcpyHostToDevice));
	ref_kernel<<<dim3((unsigned)((N + 127) / 128), bmax), 128>>>(d_wd, d_x, d_ry, d_rs, (int)K, (int)N, bmax);
	CK(cudaDeviceSynchronize());
	std::vector<double> ry((size_t)N * bmax), rs((size_t)N * bmax);
	CK(cudaMemcpy(ry.data(), d_ry, ry.size() * 8, cudaMemcpyDeviceToHost));
	CK(cudaMemcpy(rs.data(), d_rs, rs.size() * 8, cudaMemcpyDeviceToHost));
	CK(cudaFree(d_wd));
	const double wbytes = (double)qw.size();

	cudaEvent_t e0, e1;
	CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
	std::vector<float> y((size_t)N * bmax);
	for (const Config &cf : configs) {
		if (which != "all" && which != cf.name) continue;
		if (N % cf.rows_per_block) continue;
		for (int B : Bs) for (int rpt : rpt_list) {
			if (B > cf.nt_max * 8 || (cf.nt_max > 1 && B <= cf.nt_max * 4)) continue;   // each instance serves B in (nt/2*8, nt*8]
			const int rb = (int)(N / cf.rows_per_block), slices = nb;   // (a block per superblock of K)
			const size_t smem = cf.nt_max == 1 ? q4k_mma_smem<1>() : cf.nt_max == 2 ? q4k_mma_smem<2>() : q4k_mma_smem<4>();
			cf.setup(smem);
			if (rpt > rb) continue;
			dim3 grid((rb + rpt - 1) / rpt, slices);
			static const bool nostage = getenv("MQ_NOSTAGE") != nullptr;   // (timing of the product kernel alone: after the check)
			bool checked = false;
			auto run = [&]() {
				if (!nostage || !checked) q4k_mma_stage_x<<<dim3(nb, B), 32>>>(d_x, d_xh, d_xe, d_y, (int)K, (int)N);
				cf.launch(grid, smem, (const uint4 *)d_qw, d_xh, d_xe, d_y, (int)K, (int)N, B, rpt);
			};
			run();
			CK(cudaDeviceSynchronize());
			CK(cudaGetLastError());
			CK(cudaMemcpy(y.data(), d_y, (size_t)N * B * 4, cudaMemcpyDeviceToHost));
			checked = true;
			double maxe = 0;
			for (int b = 0; b < B; b++) for (int64_t r = 0; r < N; r++) {
				const size_t i = (size_t)b * N + r;
				maxe = std::max(maxe, fabs(y[i] - ry[i]) / rs[i]);
			}
			const double tol = 1.0 / 256 + 1.0 / 131072 + K / 16777216.0;   // 'medium': (2^-8 + 2^-17 + K 2^-24) S
			for (auto t0 = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(300);) { run(); CK(cudaDeviceSynchronize()); }   // (clocks up)
			std::vector<double> per;
			for (int r = 0; r < 5; r++) {
				CK(cudaEventRecord(e0));
				for (int i = 0; i < iters / 5; i++) run();
				CK(cudaEventRecord(e1));
				CK(cudaEventSynchronize(e1));
				float ms = 0;
				CK(cudaEventElapsedTime(&ms, e0, e1));
				per.push_back(ms * 1000.0 / (iters / 5));
			}
			std::sort(per.begin(), per.end());
			const double us = per[per.size() / 2];
			printf("{\"config\":\"%s\",\"K\":%lld,\"N\":%lld,\"B\":%d,\"rpt\":%d,\"blocks\":%d,\"us\":%.2f,\"weight_GBps\":%.1f,\"max_err_over_S\":%.3g,\"ok\":%s}\n",
			       cf.name, (long long)K, (long long)N, B, rpt, (int)(grid.x * grid.y), us, wbytes / us / 1e3, maxe, maxe <= tol ? "true" : "false");
			fflush(stdout);
		}
	}
	return 0;
}
