// SPDX-License-Identifier: MIT OR Apache-2.0
// attn_decode: the plugin's decode attention over slot pools (plugins/ggml/attn_decode.cuh), checked and timed, and ggml-cuda's flash_attn_ext on
// the same keys and values (contiguous per row, as the plugin's gather made them; the gather not counted) for comparison.
//   attn_decode <D> <H> <Hk> <B> <T> <filled lengths, e.g. 256,2048,8192,32768> [iterations 100]
// Environment: SPLITS (list; default: the plugin's rule, ad_splits), AD_NO_MMA=1 (the CUDA-core form for Float16 pools too), F32=1 (Float32 pools), UNEVEN=1 (row b filled to L - b * L / (2 B): uneven lengths),
// NOGGML=1. Pools of B + 3 slots, the rows' slots permuted; the head layout [slot][Hk][MAX][D], MAX = the largest length rounded up to 256.
// Each run checked against a Float64 reference (|error| / largest |output|). One JSON line a length and split count.
// Build: nvcc -O3 -std=c++17 -arch=sm_86 attn_decode.cu -I<ggml/include> -L<ggml lib dir> -lggml -lggml-base -Xlinker -rpath,<ggml lib dir>
#include "../../plugins/ggml/attn_decode.cuh"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static std::vector<int> list(const char *s) { std::vector<int> v; for (std::string a = s; !a.empty();) { size_t p = a.find(','); v.push_back(std::stoi(a.substr(0, p))); a = p == std::string::npos ? "" : a.substr(p + 1); } return v; }

int main(int argc, char **argv)
{
	if (argc < 7) { fprintf(stderr, "usage: attn_decode D H Hk B T lengths [iterations]\n"); return 2; }
	const int D = atoi(argv[1]), H = atoi(argv[2]), Hk = atoi(argv[3]), B = atoi(argv[4]), T = atoi(argv[5]);
	const std::vector<int> Ls = list(argv[6]);
	const int iters = argc > 7 ? atoi(argv[7]) : 100;
	const bool f16 = !getenv("F32"), uneven = getenv("UNEVEN") != nullptr, noggml = getenv("NOGGML") != nullptr;
	int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
	ggml_backend_t be = nullptr;
	if (!noggml) { ggml_backend_load_all(); ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0"); be = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr; }
	std::mt19937 rng(3);
	std::normal_distribution<float> nd(0.0f, 1.0f);
	int fails = 0;
	cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
	for (int Lmax : Ls) {
		const int MAX = (Lmax + 255) / 256 * 256, S = B + 3;
		std::vector<int> lens(B), slots(B);
		for (int b = 0; b < B; b++) lens[b] = uneven ? std::max(T, Lmax - (int)((int64_t)b * Lmax / (2 * B))) : Lmax;
		for (int b = 0; b < B; b++) slots[b] = (b * 5 + 2) % S;
		const size_t pool_n = (size_t)S * Hk * MAX * D, es = f16 ? 2 : 4;
		std::vector<float> kf(pool_n), vf(pool_n), q((size_t)B * T * H * D);
		for (auto &x : kf) x = nd(rng); for (auto &x : vf) x = nd(rng); for (auto &x : q) x = nd(rng);
		std::vector<uint16_t> kh, vh;
		if (f16) { kh.resize(pool_n); vh.resize(pool_n); for (size_t i = 0; i < pool_n; i++) { __half a = __float2half(kf[i]), c = __float2half(vf[i]); kf[i] = __half2float(a); vf[i] = __half2float(c); kh[i] = *(uint16_t *)&a; vh[i] = *(uint16_t *)&c; } }
		void *dk, *dv; float *dq, *dout, *dpart; int32_t *dsp;
		CK(cudaMalloc(&dk, pool_n * es)); CK(cudaMalloc(&dv, pool_n * es)); CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dout, q.size() * 4));
		CK(cudaMemcpy(dk, f16 ? (void *)kh.data() : (void *)kf.data(), pool_n * es, cudaMemcpyHostToDevice));
		CK(cudaMemcpy(dv, f16 ? (void *)vh.data() : (void *)vf.data(), pool_n * es, cudaMemcpyHostToDevice));
		CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
		std::vector<int32_t> sp(2 * B);
		for (int b = 0; b < B; b++) { sp[2 * b] = slots[b]; sp[2 * b + 1] = lens[b] - T; }
		CK(cudaMalloc(&dsp, sp.size() * 4)); CK(cudaMemcpy(dsp, sp.data(), sp.size() * 4, cudaMemcpyHostToDevice));
		// the reference (Float64), the plugin's scale 1 / sqrt(D)
		const double scale = 1.0 / std::sqrt((double)D);
		std::vector<double> ref(q.size());
		double big = 0;
		const int G = H / Hk;
		for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) for (int h = 0; h < H; h++) {
			const int hk = h / G, p = lens[b] - T + t;
			const float *qr = &q[(((size_t)b * T + t) * H + h) * D];
			std::vector<double> s(p + 1);
			double mx = -1e300;
			for (int m = 0; m <= p; m++) { const float *kr = &kf[(((size_t)slots[b] * Hk + hk) * MAX + m) * D]; double a = 0; for (int d = 0; d < D; d++) a += (double)qr[d] * kr[d]; s[m] = a * scale; mx = std::max(mx, s[m]); }
			double sum = 0; for (int m = 0; m <= p; m++) { s[m] = std::exp(s[m] - mx); sum += s[m]; }
			double *o = &ref[(((size_t)b * T + t) * H + h) * D];
			for (int d = 0; d < D; d++) o[d] = 0;
			for (int m = 0; m <= p; m++) { const float *vr = &vf[(((size_t)slots[b] * Hk + hk) * MAX + m) * D]; for (int d = 0; d < D; d++) o[d] += s[m] / sum * vr[d]; }
			for (int d = 0; d < D; d++) big = std::max(big, std::fabs(o[d]));
		}
		ad_args a{};
		a.q = dq; a.k = dk; a.v = dv; a.sp = dsp; a.out = dout;
		a.s_slot = (int64_t)Hk * MAX * D; a.s_head = (int64_t)MAX * D; a.s_pos = D;
		a.T = T; a.H = H; a.Hk = Hk; a.window = 0; a.scale_log2 = (float)(scale * 1.4426950408889634);
		const bool mma = !getenv("AD_NO_MMA");
		const int qgroups = ad_qgroups(G * T, f16 && mma);
		std::vector<int> sps;
		if (getenv("SPLITS")) sps = list(getenv("SPLITS"));
		else sps.push_back(ad_splits(B, Hk, qgroups, MAX, nsm));
		const int maxsp = *std::max_element(sps.begin(), sps.end());
		CK(cudaMalloc(&dpart, (size_t)B * T * H * maxsp * 4 * (D + 2) * 4));
		a.part = dpart;
		for (int spl : sps) {
			a.splits = spl;
			CK(cudaMemset(dout, 0xff, q.size() * 4));
			ad_launch(a, D, f16, B, 0, mma); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
			std::vector<float> out(q.size());
			CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
			double err = 0; for (size_t i = 0; i < out.size(); i++) err = std::max(err, std::fabs(out[i] - ref[i]));
			const bool ok = err <= 1e-3 * big && std::isfinite(err);
			if (!ok) fails++;
			std::vector<float> ts;
			for (int r = 0; r < 5; r++) {
				CK(cudaEventRecord(e0)); for (int i = 0; i < iters; i++) ad_launch(a, D, f16, B, 0, mma); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
				float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms * 1000 / iters);
			}
			std::sort(ts.begin(), ts.end());
			double kvbytes = 0; for (int b = 0; b < B; b++) kvbytes += 2.0 * lens[b] * Hk * D * es;
			printf("{\"D\":%d,\"H\":%d,\"Hk\":%d,\"B\":%d,\"T\":%d,\"L\":%d,\"uneven\":%s,\"kernel\":\"skein\",\"splits\":%d,\"ok\":%s,\"rel_err\":%.2g,\"us\":%.2f,\"GBs\":%.0f}\n", D, H, Hk, B, T, Lmax,
			       uneven ? "true" : "false", spl, ok ? "true" : "false", err / big, ts[2], kvbytes / ts[2] / 1e3);
		}
		if (be && f16) {   // ggml's flash_attn_ext over [D, MAX, Hk, B] (each row's slot contiguous), the mask -inf past the row's length; 8 in one graph
			const int R = 8;
			ggml_init_params ip = { ggml_tensor_overhead() * (8 + 2 * R) + ggml_graph_overhead(), nullptr, true };
			ggml_context *ctx = ggml_init(ip);
			ggml_tensor *gq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, H, B), *gk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, MAX, Hk, B),
			            *gv = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, MAX, Hk, B), *gm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, MAX, T, 1, B);
			ggml_cgraph *gf = ggml_new_graph(ctx);
			ggml_tensor *kl = ggml_view_4d(ctx, gk, D, (Lmax + 255) / 256 * 256, Hk, B, gk->nb[1], gk->nb[2], gk->nb[3], 0), *vl = ggml_view_4d(ctx, gv, D, (Lmax + 255) / 256 * 256, Hk, B, gv->nb[1], gv->nb[2], gv->nb[3], 0);
			ggml_tensor *ml = ggml_view_4d(ctx, gm, (Lmax + 255) / 256 * 256, T, 1, B, gm->nb[1], gm->nb[2], gm->nb[3], 0);
			for (int r = 0; r < R; r++) { ggml_tensor *o = ggml_flash_attn_ext(ctx, gq, kl, vl, ml, (float)scale, 0.0f, 0.0f); ggml_flash_attn_ext_set_prec(o, GGML_PREC_F32); ggml_build_forward_expand(gf, o); }
			ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
			std::vector<uint16_t> kk((size_t)D * MAX * Hk * B), vv(kk.size()), mm((size_t)MAX * T * B);
			for (int b = 0; b < B; b++) for (int h = 0; h < Hk; h++) for (int m = 0; m < MAX; m++) for (int d = 0; d < D; d++) {
				const size_t src = (((size_t)slots[b] * Hk + h) * MAX + m) * D + d, dst = (((size_t)b * Hk + h) * MAX + m) * D + d;
				kk[dst] = f16 ? kh[src] : 0; vv[dst] = f16 ? vh[src] : 0;
			}
			const __half z = __float2half(0.0f), ni = __float2half(-INFINITY);
			for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) for (int m = 0; m < MAX; m++) { const __half x = m <= lens[b] - T + t ? z : ni; mm[((size_t)b * T + t) * MAX + m] = *(const uint16_t *)&x; }
			std::vector<float> gqv(q.size());   // ggml's q is [D, T, H, B]: ours [B][T][H][D] permuted
			for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) for (int h = 0; h < H; h++) for (int d = 0; d < D; d++) gqv[(((size_t)b * H + h) * T + t) * D + d] = q[(((size_t)b * T + t) * H + h) * D + d];
			ggml_backend_tensor_set(gq, gqv.data(), 0, gqv.size() * 4); ggml_backend_tensor_set(gk, kk.data(), 0, kk.size() * 2);
			ggml_backend_tensor_set(gv, vv.data(), 0, vv.size() * 2); ggml_backend_tensor_set(gm, mm.data(), 0, mm.size() * 2);
			for (int i = 0; i < 3; i++) ggml_backend_graph_compute(be, gf);
			ggml_backend_synchronize(be);
			std::vector<float> ts;
			for (int r = 0; r < 5; r++) {
				CK(cudaEventRecord(e0)); for (int i = 0; i < std::max(1, iters / R); i++) ggml_backend_graph_compute(be, gf); ggml_backend_synchronize(be); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
				float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms * 1000 / (std::max(1, iters / R) * R));
			}
			std::sort(ts.begin(), ts.end());
			printf("{\"D\":%d,\"H\":%d,\"Hk\":%d,\"B\":%d,\"T\":%d,\"L\":%d,\"uneven\":%s,\"kernel\":\"ggml_flash_attn_ext\",\"us\":%.2f}\n", D, H, Hk, B, T, Lmax, uneven ? "true" : "false", ts[2]);
			ggml_backend_buffer_free(buf); ggml_free(ctx);
		}
		cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dpart); cudaFree(dsp);
	}
	printf("%s\n", fails ? "FAILED" : "all ok");
	return fails ? 1 : 0;
}
