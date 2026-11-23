// SPDX-License-Identifier: MIT OR Apache-2.0
// awq_qmv: the plugin's AWQ products (plugins/ggml/qmv_awq.cuh, docs/design/quant-matvec.md), checked and timed.
//   awq_qmv <K> <N> <B list, e.g. 1,2,4,8,16> [iterations 200]
// A random AWQ weight (q, z uniform 4-bit, s Float16 in [2^-10, 2^-6)) and activation (Float16 values in [-4, 4)); each kernel and geometry checked
// against a Float64 product of (q - z) s (|error| / S, S = sum |w x|) and, on exact inputs (small integer activations, power-of-two scales: every
// product and sum exact in Float32), for identical bits with the Float32 reference. One JSON line per kernel, geometry and B: µs a product
// (median of 5 batches, the staging included), GB/s (the AWQ bytes, 4.625 bits a weight, over that time).
// Environment: MV_KS (mat-vec warps splitting K, list), MMA (list of SL:rpt geometries).
// Build: nvcc -O3 -std=c++17 -arch=sm_86 awq_qmv.cu -I<llama.cpp>/ggml/include -I<llama.cpp>/ggml/src -I<llama.cpp>/ggml/src/ggml-cuda
//          -L<ggml lib dir> -lggml-base -Xlinker -rpath,<ggml lib dir>
#include "../../plugins/ggml/qmv_awq.cuh"
#include <algorithm>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static std::vector<int> list(const char *s) { std::vector<int> v; for (std::string a = s; !a.empty();) { size_t p = a.find(','); v.push_back(std::stoi(a.substr(0, p))); a = p == std::string::npos ? "" : a.substr(p + 1); } return v; }

static uint16_t f2h(float f) { __half h = __float2half_rn(f); return *(uint16_t *)&h; }
static float h2f(uint16_t u) { return __half2float(*(__half *)&u); }

struct Weight { std::vector<uint8_t> q, z; std::vector<uint16_t> s; };

static Weight make(int64_t K, int64_t N, bool exact, std::mt19937 &rng)
{
	Weight w; const int64_t nb = K / 32;
	w.q.assign((size_t)(N * K + 1) / 2, 0); w.z.assign((size_t)(N * nb + 1) / 2, 0); w.s.resize((size_t)(N * nb));
	std::uniform_int_distribution<int> q4(0, 15), e(-10, -7);
	std::uniform_real_distribution<float> m(1.0f, 2.0f);
	for (int64_t i = 0; i < N * K; i++) w.q[i / 2] |= (uint8_t)(q4(rng) << (4 * (i & 1)));
	for (int64_t i = 0; i < N * nb; i++) { w.z[i / 2] |= (uint8_t)(q4(rng) << (4 * (i & 1))); w.s[i] = f2h(exact ? std::ldexp(1.0f, e(rng)) : std::ldexp(m(rng), e(rng))); }
	return w;
}

static float wval(const Weight &w, int64_t K, int64_t n, int64_t k)
{
	const int64_t e = n * K + k, idx = n * (K / 32) + k / 32;
	return (float)(((w.q[e / 2] >> (4 * (e & 1))) & 15) - ((w.z[idx / 2] >> (4 * (idx & 1))) & 15)) * h2f(w.s[idx]);
}

int main(int argc, char **argv)
{
	if (argc < 4) { fprintf(stderr, "usage: awq_qmv K N B-list [iterations]\n"); return 2; }
	const int64_t K = atoll(argv[1]), N = atoll(argv[2]);
	const std::vector<int> Bs = list(argv[3]);
	const int iters = argc > 4 ? atoi(argv[4]) : 200;
	const std::vector<int> kss = list(getenv("MV_KS") ? getenv("MV_KS") : "1,2,4,8");
	std::vector<std::pair<int, int>> mmas;
	for (std::string a = getenv("MMA") ? getenv("MMA") : "1:2,2:2,2:4,4:2"; !a.empty();) {
		size_t p = a.find(','); std::string g = a.substr(0, p); a = p == std::string::npos ? "" : a.substr(p + 1);
		mmas.push_back({ std::stoi(g.substr(0, g.find(':'))), std::stoi(g.substr(g.find(':') + 1)) });
	}
	const int Bmax = *std::max_element(Bs.begin(), Bs.end());
	const awq_layout L = awq_layout_of(K, N);
	const double bytes = (double)N * K / 2 + (double)N * (K / 32) * 2 + (double)N * (K / 32) / 2;
	std::mt19937 rng(7);
	uint8_t *dw; float *dx, *dy, *dpart; half *dxh; int *dxe;
	const int maxS = (int)L.C;
	CK(cudaMalloc(&dw, L.bytes)); CK(cudaMalloc(&dx, (size_t)Bmax * K * 4)); CK(cudaMalloc(&dy, (size_t)Bmax * N * 4));
	CK(cudaMalloc(&dxh, (size_t)Bmax * L.C * 128 * 2)); CK(cudaMalloc(&dxe, (size_t)Bmax * maxS * 4)); CK(cudaMalloc(&dpart, (size_t)maxS * Bmax * N * 4));
	cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
	int fails = 0;
	for (int exact = 1; exact >= 0; exact--) {
		Weight w = make(K, N, exact, rng);
		std::vector<uint8_t> host(L.bytes);
		awq_repack(L, w.q.data(), w.s.data(), w.z.data(), host.data(), 0, L.Np);
		CK(cudaMemcpy(dw, host.data(), L.bytes, cudaMemcpyHostToDevice));
		std::vector<float> x((size_t)Bmax * K);
		std::uniform_int_distribution<int> xi(-3, 3); std::uniform_real_distribution<float> xr(-4.0f, 4.0f);
		for (auto &v : x) v = exact ? (float)xi(rng) : h2f(f2h(xr(rng)));
		CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
		std::vector<double> ref((size_t)Bmax * N), mag((size_t)Bmax * N);
		std::vector<float> wf((size_t)K);
		for (int64_t n = 0; n < N; n++) {
			for (int64_t k = 0; k < K; k++) wf[k] = wval(w, K, n, k);
			for (int b = 0; b < Bmax; b++) { double a = 0, m = 0; for (int64_t k = 0; k < K; k++) { double p = (double)wf[k] * x[(size_t)b * K + k]; a += p; m += fabs(p); } ref[(size_t)b * N + n] = a; mag[(size_t)b * N + n] = m; }
		}
		auto check = [&](const char *what, int B) {
			std::vector<float> y((size_t)B * N);
			CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
			double worst = 0; int64_t diff = 0;
			for (size_t i = 0; i < y.size(); i++) {
				if (exact && y[i] != (float)ref[i]) diff++;
				worst = std::max(worst, fabs(y[i] - ref[i]) / std::max(mag[i], 1e-30));
			}
			const bool ok = exact ? diff == 0 : worst < 1e-3;
			if (!ok) fails++;
			return std::make_pair(ok, exact ? (double)diff : worst);
		};
		auto timeit = [&](auto launch) {
			std::vector<float> ts;
			for (int rep = 0; rep < 5; rep++) {
				CK(cudaEventRecord(e0));
				for (int i = 0; i < iters; i++) launch();
				CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
				float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms * 1000 / iters);
			}
			std::sort(ts.begin(), ts.end());
			return ts[2];
		};
		for (int B : Bs) {
			if (B <= 4) for (int ks : kss) {
				const int R = getenv("MV_R") ? atoi(getenv("MV_R")) : 4;
				auto launch = [&]() {
					dim3 grid((unsigned)(L.Np / R)), blk(32, ks);
#define MV(nb, r) awq_mv_kernel<nb, r><<<grid, blk>>>(dw, dx, dy, (int)K, (int)N, (int)L.C, (int)L.Np)
#define MVR(nb) do { if (R == 2) MV(nb, 2); else if (R == 8) MV(nb, 8); else MV(nb, 4); } while (0)
					if (B == 1) MVR(1); else if (B == 2) MVR(2); else if (B == 3) MVR(3); else MVR(4);
				};
				CK(cudaMemset(dy, 0xff, (size_t)B * N * 4)); launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
				auto ce = check("mv", B); const bool ok = ce.first; const double err = ce.second;
				const float us = exact ? 0 : timeit(launch);
				printf("{\"K\":%lld,\"N\":%lld,\"B\":%d,\"kernel\":\"mv\",\"r\":%d,\"ks\":%d,\"exact_inputs\":%s,\"ok\":%s,\"%s\":%.3g,\"us\":%.2f,\"GBs\":%.0f}\n", (long long)K, (long long)N, B, R, ks,
				       exact ? "true" : "false", ok ? "true" : "false", exact ? "differing" : "max_rel_err", err, us, us > 0 ? bytes / us / 1e3 : 0.0);
			}
			for (auto gm : mmas) for (int det = 0; det < 2; det++) {
				const int SL = gm.first, rpt = gm.second;
				const int S = (int)((L.C + SL - 1) / SL), NT = B <= 8 ? 1 : 2, W = 4;
				const size_t smem = awq_mma_smem(NT, SL);
				auto launch = [&]() {
					{ awq_outs ys{}; ys.y[0] = dy; ys.N[0] = (int)N; ys.n = 1; awq_stage_x<<<dim3(S, B), 32 * SL>>>(dx, dxh, dxe, ys, (int)K, (int)L.C, SL); }
					dim3 grid(S, (unsigned)((L.Np / 16 + W * rpt - 1) / (W * rpt))), blk(32, W);
					if (NT == 1) awq_mma_kernel<1, 4><<<grid, blk, smem>>>(dw, dxh, dxe, dy, (int)K, (int)N, (int)L.C, (int)L.Np, B, SL, rpt, det ? dpart : nullptr);
					else awq_mma_kernel<2, 4><<<grid, blk, smem>>>(dw, dxh, dxe, dy, (int)K, (int)N, (int)L.C, (int)L.Np, B, SL, rpt, det ? dpart : nullptr);
					if (det) awq_mma_reduce<<<(unsigned)((B * N + 255) / 256), 256>>>(dpart, dy, S, (int)(B * N));
				};
				CK(cudaMemset(dy, 0xff, (size_t)B * N * 4)); launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
				auto ce = check("mma", B); const bool ok = ce.first; const double err = ce.second;
				const float us = exact ? 0 : timeit(launch);
				printf("{\"K\":%lld,\"N\":%lld,\"B\":%d,\"kernel\":\"mma\",\"sl\":%d,\"rpt\":%d,\"det\":%d,\"exact_inputs\":%s,\"ok\":%s,\"%s\":%.3g,\"us\":%.2f,\"GBs\":%.0f}\n", (long long)K, (long long)N, B,
				       SL, rpt, det, exact ? "true" : "false", ok ? "true" : "false", exact ? "differing" : "max_rel_err", err, us, us > 0 ? bytes / us / 1e3 : 0.0);
			}
		}
	}
	printf("%s\n", fails ? "FAILED" : "all ok");
	return fails ? 1 : 0;
}
