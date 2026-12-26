// SPDX-License-Identifier: MIT OR Apache-2.0
// The plugin's decode attention over slot pools (attn_decode.cuh) on ggml-cuda's stream: what backend.cpp calls, extern "C".
#include "dev_oom.h"
#include "attn_decode.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"
#include <map>
#include <mutex>
#include <vector>

extern "C" {

/* out [B][T][H][D] (Float32) = attention of q [B][T][H][D] (Float32) over the keys and values of each row's slot up to its filled length (sp [B][2]:
 * slot, position of its first query, on the device). Pools of Float16 (f16) or Float32, element (slot, position, head, d) at slot * s_slot +
 * position * s_pos + head * s_head + d; MAX positions a slot. The stretches' partial sums: a buffer per device, grown as needed and never freed (a
 * CUDA graph of the run may hold it). 0 on success; 1: no kernel for this head dimension (64, 128 and 256 have one); 2: CUDA failed */
int skein_attn_decode(ggml_backend_t be, const float *q, const void *k, const void *v, const int32_t *sp, float *out, int B, int T, int H, int Hk, int D,
                      int64_t MAX, int64_t s_slot, int64_t s_pos, int64_t s_head, bool f16, float scale, int window)
{
	if (D != 64 && D != 128 && D != 256) return 1;
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	static std::mutex mu;
	static std::map<int, std::pair<void *, size_t>> parts;
	static std::map<int, int> sms;
	const int GT = H / Hk * T, qgroups = ad_qgroups(GT, f16);
	int nsm;
	{
		std::lock_guard<std::mutex> lk(mu);
		auto it = sms.find(ctx->device);
		if (it == sms.end()) {
			int n = 0;
			if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, ctx->device) != cudaSuccess) { cudaGetLastError(); n = 1; }
			it = sms.emplace(ctx->device, std::max(1, n)).first;
		}
		nsm = it->second;
	}
	ad_args a{};
	a.q = q; a.k = k; a.v = v; a.sp = sp; a.out = out;
	a.s_slot = s_slot; a.s_pos = s_pos; a.s_head = s_head;
	a.T = T; a.H = H; a.Hk = Hk; a.window = window; a.scale_log2 = scale * 1.4426950408889634f;
	a.splits = ad_splits(B, Hk, qgroups, MAX, nsm);
	const size_t need = (size_t)B * T * H * a.splits * 4 * (D + 2) * sizeof(float);
	{
		std::lock_guard<std::mutex> lk(mu);
		static std::vector<void *> retired;
		auto &e = parts[ctx->device];
		if (e.second < need) {
			if (e.first) retired.push_back(e.first);
			const size_t grown = std::max(need, e.second + e.second / 2);
			e = { nullptr, 0 };
			if (skein_dev_malloc((void **)&e.first, grown) != 0) { return 2; }
			e.second = grown;
		}
		a.part = (float *)e.first;
	}
	ad_launch(a, D, f16, B, ctx->stream());
	return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}
