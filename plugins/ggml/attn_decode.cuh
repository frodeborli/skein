// SPDX-License-Identifier: MIT OR Apache-2.0
// Skein's own decode attention over slot pools (round 93): a few query rows (T, a decode step or an MTP check) of B sequences, each against the
// keys and values of its own cache slot up to its filled length, read where they sit (no gather). Written from the attention definition and the
// online-softmax rescaling (Milakov and Gimelshein, "Online normalizer calculation for softmax"); no FlashAttention, FlashInfer or vLLM source.
//
// Work split: a block takes one sequence b, one key head hk and up to NQ of its G * T queries (G = H / Hk query heads read that key head:
// each key and value row is read once for the group), and one stretch of the sequence's keys (split-KV: `splits` stretches, fewer when the
// sequence is short: at least 128 keys a stretch). Its 4 warps take tiles of 32 keys in turn: lane i scores key i against every query (q in
// shared memory, scaled by scale * log2 e), the tile's softmax is kept online per query (running max and sum, Float32), and the value rows are
// added with each lane owning D / 32 of the dimensions. The warps' partial results are merged in shared memory and the stretch's (max, sum,
// sum of p v) stored; attn_decode_fold merges the stretches of each query in order (deterministic) and writes the output.
//
// Numerics: scores, exponentials, sums and the weighted values in Float32; keys and values as stored (Float16 or Float32); exp2 of scores
// prescaled by log2 e. Masks: key m is seen by query t of a row at position p when m <= p + t and (window = 0 or p + t - m < window).
#pragma once
#include <cuda_fp16.h>
#include "pdl.cuh"
#include <cstdint>
#include <algorithm>

static __device__ __forceinline__ float ad_f(float a) { return a; }
static __device__ __forceinline__ float ad_f(half a) { return __half2float(a); }

// 8 consecutive values of a row (Float16: one 16-byte load; Float32: two)
template <typename KT> static __device__ __forceinline__ void ad_load8(const KT *p, float *v);
template <> __device__ __forceinline__ void ad_load8<half>(const half *p, float *v)
{
	const uint4 u = *(const uint4 *)p;
	const half2 *h = (const half2 *)&u;
#pragma unroll
	for (int i = 0; i < 4; i++) { const float2 f = __half22float2(h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
}
template <> __device__ __forceinline__ void ad_load8<float>(const float *p, float *v)
{
	const float4 a = *(const float4 *)p, b = *(const float4 *)(p + 4);
	v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// the number of key stretches a sequence of L keys uses (at most splits, at least 128 keys each: round 93 measured): the same in both kernels
static __device__ __forceinline__ int ad_nsplit(int L, int splits) { return max(1, min(splits, (L + 127) / 128)); }

struct ad_args {
	const float *q;            // [B][T][H][D] Float32
	const void *k, *v;         // pools; element (slot s, position m, head h, d) at s * s_slot + m * s_pos + h * s_head + d
	const int32_t *sp;         // [B][2]: slot, position of the row's first query
	float *part;               // [B * T * H][splits][D + 2]: a stretch's sum of p v, then its max (log2 units) and sum of p
	float *out;                // [B][T][H][D] Float32
	int64_t s_slot, s_pos, s_head;
	int T, H, Hk, splits, window, qgroups;
	int stretch;               // stretches a block writes (1; the tensor-core form: 4, one a warp)
	float scale_log2;          // scale * log2 e
};

template <int D, int NQ, typename KT> static __global__ void __launch_bounds__(128) attn_decode_kernel(const ad_args a)
{
	ggml_cuda_pdl_sync();
	constexpr int VPL = D / 32;                         // dimensions a lane owns for the values
	const int lane = threadIdx.x, warp = threadIdx.y;
	const int G = a.H / a.Hk, qg = blockIdx.y % a.qgroups, hk = (blockIdx.y / a.qgroups) % a.Hk, b = blockIdx.y / (a.qgroups * a.Hk);
	const int j0 = qg * NQ, nq = min(NQ, G * a.T - j0);
	const int slot = a.sp[2 * b], pos = a.sp[2 * b + 1], L = pos + a.T;
	const int ns = ad_nsplit(L, a.splits), split = blockIdx.x;
	if (split >= ns) return;
	const int per = (L + ns - 1) / ns, k0 = split * per, k1 = min(L, k0 + per);
	__shared__ __align__(16) float qs[NQ][D];
	__shared__ int qt[NQ];
	for (int i = warp * 32 + lane; i < NQ * D; i += 128) {
		const int jq = i / D, d = i % D, j = j0 + jq;
		float x = 0.0f;
		if (jq < nq) { const int t = j / G, h = hk * G + j % G; x = a.q[(((int64_t)b * a.T + t) * a.H + h) * D + d] * a.scale_log2; }
		qs[jq][d] = x;
	}
	if (warp == 0 && lane < NQ) qt[lane] = lane < nq ? (j0 + lane) / G : 1 << 30;
	__syncthreads();
	const KT *kb = (const KT *)a.k + slot * a.s_slot + hk * a.s_head, *vb = (const KT *)a.v + slot * a.s_slot + hk * a.s_head;
	float m[NQ], l[NQ], o[NQ][VPL];
#pragma unroll
	for (int jq = 0; jq < NQ; jq++) { m[jq] = -INFINITY; l[jq] = 0.0f;
#pragma unroll
		for (int i = 0; i < VPL; i++) o[jq][i] = 0.0f; }
	for (int base = k0 + warp * 32; base < k1; base += 128) {
		const int key = base + lane;
		float s[NQ];
#pragma unroll
		for (int jq = 0; jq < NQ; jq++) s[jq] = 0.0f;
		if (key < k1) {
			const KT *kr = kb + key * a.s_pos;
#pragma unroll 4
			for (int d = 0; d < D; d += 8) {
				float kv[8];
				ad_load8<KT>(kr + d, kv);
#pragma unroll
				for (int jq = 0; jq < NQ; jq++) {
					const float4 x0 = *(const float4 *)&qs[jq][d], x1 = *(const float4 *)&qs[jq][d + 4];
					s[jq] += x0.x * kv[0] + x0.y * kv[1] + x0.z * kv[2] + x0.w * kv[3] + x1.x * kv[4] + x1.y * kv[5] + x1.z * kv[6] + x1.w * kv[7];
				}
			}
		}
		float p[NQ];
#pragma unroll
		for (int jq = 0; jq < NQ; jq++) {
			const int qp = pos + qt[jq];   // (padding queries: no key seen)
			const bool seen = key < k1 && key <= qp && (a.window == 0 || qp - key < a.window) && jq < nq;
			float sv = seen ? s[jq] : -INFINITY, tm = sv;
#pragma unroll
			for (int sh = 16; sh > 0; sh >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, sh));
			const float mn = fmaxf(m[jq], tm);
			const float corr = mn == -INFINITY ? 1.0f : exp2f(m[jq] - mn);
			p[jq] = seen ? exp2f(sv - mn) : 0.0f;
			float ps = p[jq];
#pragma unroll
			for (int sh = 16; sh > 0; sh >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, sh);
			l[jq] = l[jq] * corr + ps;
			m[jq] = mn;
#pragma unroll
			for (int i = 0; i < VPL; i++) o[jq][i] *= corr;
		}
		const int nk = min(32, k1 - base);
		for (int kk = 0; kk < nk; kk++) {
			const KT *vr = vb + (base + kk) * a.s_pos + lane * VPL;
			float vv[VPL];
			if constexpr (VPL == 8) ad_load8<KT>(vr, vv);
			else {
#pragma unroll
				for (int i = 0; i < VPL; i++) vv[i] = ad_f(vr[i]);
			}
#pragma unroll
			for (int jq = 0; jq < NQ; jq++) {
				const float pk = __shfl_sync(0xffffffffu, p[jq], kk);
#pragma unroll
				for (int i = 0; i < VPL; i++) o[jq][i] = fmaf(pk, vv[i], o[jq][i]);
			}
		}
	}
	// the 4 warps merged: their maxima, then each warp's sums rescaled to the block's, added in warp order
	__shared__ float wm[4][NQ], wl[4][NQ];
	__shared__ __align__(16) float wo[4][NQ][D];
	if (lane == 0) {
#pragma unroll
		for (int jq = 0; jq < NQ; jq++) { wm[warp][jq] = m[jq]; wl[warp][jq] = l[jq]; }
	}
#pragma unroll
	for (int jq = 0; jq < NQ; jq++)
#pragma unroll
		for (int i = 0; i < VPL; i++) wo[warp][jq][lane * VPL + i] = o[jq][i];
	__syncthreads();
	const int tid = warp * 32 + lane;
	for (int i = tid; i < NQ * D; i += 128) {
		const int jq = i / D, d = i % D;
		if (jq >= nq) continue;
		float M = -INFINITY;
		for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][jq]);
		float sum = 0.0f, ov = 0.0f;
		for (int w = 0; w < 4; w++) {
			const float f = wm[w][jq] == -INFINITY ? 0.0f : exp2f(wm[w][jq] - M);
			sum += wl[w][jq] * f; ov += wo[w][jq][d] * f;
		}
		const int j = j0 + jq, t = j / G, h = hk * G + j % G;
		float *pr = a.part + ((((int64_t)b * a.T + t) * a.H + h) * a.splits + split) * (D + 2);   // (stretch 1)
		pr[d] = ov;
		if (d == 0) { pr[D] = M; pr[D + 1] = sum; }
	}
}

// out[q] = the stretches of query q merged in order. Grid B * T * H, D threads
template <int D> static __global__ void attn_decode_fold(const ad_args a)
{
	ggml_cuda_pdl_sync();
	const int qi = blockIdx.x, d = threadIdx.x, b = qi / (a.T * a.H);
	const int L = a.sp[2 * b + 1] + a.T, ns = ad_nsplit(L, a.splits) * a.stretch;
	const float *pr = a.part + (int64_t)qi * a.splits * a.stretch * (D + 2);
	float M = -INFINITY;
	for (int s = 0; s < ns; s++) M = fmaxf(M, pr[s * (D + 2) + D]);
	float sum = 0.0f, ov = 0.0f;
	for (int s = 0; s < ns; s++) {
		const float ms = pr[s * (D + 2) + D];
		const float f = ms == -INFINITY ? 0.0f : exp2f(ms - M);
		sum += pr[s * (D + 2) + D + 1] * f; ov += pr[s * (D + 2) + d] * f;
	}
	a.out[(int64_t)qi * D + d] = ov / sum;
}

// ---- the tensor-core form (Float16 pools) -------------------------------------------------------------------------------------------------------
// The same work split with 16 queries a block (A rows of mma.sync m16n8k16; fewer padded with zeros) and each warp taking 16 keys at a time:
// S = Q K^T as two m16n8 tiles summed over D in k16 steps (Q in Float16, from shared memory; K read straight from the pool, 16 bytes a lane: a
// lane's 8 dimensions serve two k16 steps, the dimensions of Q permuted alike, which a dot product allows), the scores scaled to log2 units in
// Float32 and the softmax kept online per query row (Float32), P rounded to Float16 as the A operand of P V (the S tiles' layout is the A
// layout), V staged per warp in shared memory and read transposed with ldmatrix. Each warp's partial result is a stretch of its own for the
// fold (no merge in the block: 4 x the stretches). (Folding in the group's last block to finish, with a counter, was slower: round 93.)
static __device__ __forceinline__ void ad_ldsm_x4(uint32_t *r, const void *p)
{
	const unsigned a = (unsigned)__cvta_generic_to_shared(p);
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void ad_ldsm_x4_t(uint32_t *r, const void *p)
{
	const unsigned a = (unsigned)__cvta_generic_to_shared(p);
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// D(16x8, Float32) += A(16x16, Float16) B(16x8, Float16)
static __device__ __forceinline__ void ad_mma(float *d, const uint32_t *a, uint32_t b0, uint32_t b1)
{
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
	             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t ad_h2(float x, float y) { const half2 h = __floats2half2_rn(x, y); return *(const uint32_t *)&h; }

// the physical dimension of logical column k (0..15) of k16 step s (the lane loads of K: lane t of a quad holds dimensions 32c + 8t .. + 7)
static __device__ __forceinline__ int ad_phys(int s, int k) { return 32 * (s / 2) + 8 * ((k % 8) / 2) + 4 * (s % 2) + 2 * (k / 8) + k % 2; }

template <int D> static __global__ void __launch_bounds__(128) attn_decode_mma(const ad_args a)
{
	ggml_cuda_pdl_sync();
	constexpr int SR = D + 8;   // shared rows padded by 16 bytes: ldmatrix's 8 rows in 8 different bank groups
	const int lane = threadIdx.x, warp = threadIdx.y, g = lane / 4, t = lane % 4;
	const int G = a.H / a.Hk, qg = blockIdx.y % a.qgroups, hk = (blockIdx.y / a.qgroups) % a.Hk, b = blockIdx.y / (a.qgroups * a.Hk);
	const int j0 = qg * 16, nq = min(16, G * a.T - j0);
	const int slot = a.sp[2 * b], pos = a.sp[2 * b + 1], L = pos + a.T;
	const int ns = ad_nsplit(L, a.splits), split = blockIdx.x;
	if (split >= ns) return;
	const int per = (L + ns - 1) / ns, k0 = split * per, k1 = min(L, k0 + per);
	__shared__ __align__(16) half qs[16 * SR];
	__shared__ __align__(16) half vs[4][16 * SR];
	{   // Q in the permuted order of the k16 steps: 4 consecutive dimensions a load (every load issued first), written where ad_phys puts them
		constexpr int NL = 16 * D / 4 / 128;
		float4 qv[NL];
#pragma unroll
		for (int u = 0; u < NL; u++) {
			const int i = (u * 128 + warp * 32 + lane) * 4, r = i / D, j = j0 + r;
			qv[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
			if (r < nq) { const int tq = j / G, h = hk * G + j % G; qv[u] = *(const float4 *)(a.q + (((int64_t)b * a.T + tq) * a.H + h) * D + i % D); }
		}
#pragma unroll
		for (int u = 0; u < NL; u++) {
			const int i = (u * 128 + warp * 32 + lane) * 4, r = i / D, p0 = i % D;
			const float x[4] = { qv[u].x, qv[u].y, qv[u].z, qv[u].w };
#pragma unroll
			for (int e = 0; e < 4; e++) {   // (the inverse of ad_phys)
				const int p = p0 + e, c = p / 32, w = p % 32, tt = w / 8, ww = w % 8;
				qs[r * SR + 16 * (2 * c + ww / 4) + 8 * ((ww % 4) / 2) + 2 * tt + ww % 2] = __float2half(x[e]);
			}
		}
	}
	__syncthreads();
	const half *kb = (const half *)a.k + slot * a.s_slot + hk * a.s_head, *vb = (const half *)a.v + slot * a.s_slot + hk * a.s_head;
	const int qa = pos + (j0 + g < j0 + nq ? (j0 + g) / G : 0), qb = pos + (j0 + g + 8 < j0 + nq ? (j0 + g + 8) / G : 0);   // rows g, g + 8: their positions
	float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
	float o[D / 8][4];
#pragma unroll
	for (int n = 0; n < D / 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
	half *vw = vs[warp];
	for (int base = k0 + warp * 16; base < k1; base += 64) {
		// V rows of the tile into this warp's shared rows, copied asynchronously while S is computed (zeros past k1)
		__syncwarp();
#pragma unroll
		for (int i = lane; i < 16 * (D / 8); i += 32) {
			const int r = i / (D / 8), c = (i % (D / 8)) * 8, key = base + r;
			const unsigned dst = (unsigned)__cvta_generic_to_shared(&vw[r * SR + c]);
			if (key < k1) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(vb + (int64_t)key * a.s_pos + c));
			else *(uint4 *)&vw[r * SR + c] = make_uint4(0, 0, 0, 0);
		}
		asm volatile("cp.async.commit_group;");
		// S = Q K^T: keys base + g (tile a) and base + 8 + g (tile b)
		float sa[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, sb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		const int ka = base + g, kb2 = base + 8 + g;
		uint4 kra[D / 32], krb[D / 32];   // (every load of the tile issued before the products)
#pragma unroll
		for (int c = 0; c < D / 32; c++) {
			kra[c] = ka < k1 ? __ldcs((const uint4 *)(kb + (int64_t)ka * a.s_pos + 32 * c + 8 * t)) : make_uint4(0, 0, 0, 0);
			krb[c] = kb2 < k1 ? __ldcs((const uint4 *)(kb + (int64_t)kb2 * a.s_pos + 32 * c + 8 * t)) : make_uint4(0, 0, 0, 0);
		}
#pragma unroll
		for (int c = 0; c < D / 32; c++) {
			const uint4 ua = kra[c], ub = krb[c];
			uint32_t qf[4];
			ad_ldsm_x4(qf, &qs[(lane % 16) * SR + 32 * c + (lane / 16) * 8]);
			ad_mma(sa, qf, ua.x, ua.y); ad_mma(sb, qf, ub.x, ub.y);
			ad_ldsm_x4(qf, &qs[(lane % 16) * SR + 32 * c + 16 + (lane / 16) * 8]);
			ad_mma(sa, qf, ua.z, ua.w); ad_mma(sb, qf, ub.z, ub.w);
		}
		// online softmax per row (g: sa[0..1], sb[0..1]; g + 8: sa[2..3], sb[2..3]); columns: keys base + 2t, + 1, base + 8 + 2t, + 1
		const int c0 = base + 2 * t, c1 = base + 8 + 2 * t;
		auto seen = [&](int key, int qp) { return key < k1 && key <= qp && (a.window == 0 || qp - key < a.window); };
		float x[8] = { sa[0], sa[1], sb[0], sb[1], sa[2], sa[3], sb[2], sb[3] };
		const int keys[4] = { c0, c0 + 1, c1, c1 + 1 };
#pragma unroll
		for (int i = 0; i < 4; i++) { x[i] = seen(keys[i], qa) ? x[i] * a.scale_log2 : -INFINITY; x[4 + i] = seen(keys[i], qb) ? x[4 + i] * a.scale_log2 : -INFINITY; }
		float t0 = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), t1 = fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]));
		t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
		t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
		const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
		const float f0 = n0 == -INFINITY ? 1.0f : exp2f(m0 - n0), f1 = n1 == -INFINITY ? 1.0f : exp2f(m1 - n1);
#pragma unroll
		for (int i = 0; i < 4; i++) { x[i] = x[i] == -INFINITY ? 0.0f : exp2f(x[i] - n0); x[4 + i] = x[4 + i] == -INFINITY ? 0.0f : exp2f(x[4 + i] - n1); }
		l0 = l0 * f0 + (x[0] + x[1] + x[2] + x[3]); l1 = l1 * f1 + (x[4] + x[5] + x[6] + x[7]);
		m0 = n0; m1 = n1;
		const uint32_t pa[4] = { ad_h2(x[0], x[1]), ad_h2(x[4], x[5]), ad_h2(x[2], x[3]), ad_h2(x[6], x[7]) };
		asm volatile("cp.async.wait_group 0;");
		__syncwarp();
#pragma unroll
		for (int n = 0; n < D / 16; n++) {
			uint32_t vf[4];
			ad_ldsm_x4_t(vf, &vw[((lane / 8) % 2 * 8 + lane % 8) * SR + 16 * n + (lane / 16) * 8]);
			o[2 * n][0] *= f0; o[2 * n][1] *= f0; o[2 * n][2] *= f1; o[2 * n][3] *= f1;
			o[2 * n + 1][0] *= f0; o[2 * n + 1][1] *= f0; o[2 * n + 1][2] *= f1; o[2 * n + 1][3] *= f1;
			ad_mma(o[2 * n], pa, vf[0], vf[1]);
			ad_mma(o[2 * n + 1], pa, vf[2], vf[3]);
		}
	}
	// this warp's stretch: rows g and g + 8, the sums of the quad added
	l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
	l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
	const int st = split * 4 + warp, S4 = a.splits * 4;
#pragma unroll
	for (int hr = 0; hr < 2; hr++) {
		const int jq = g + 8 * hr;
		if (jq >= nq) continue;
		const int j = j0 + jq, tq = j / G, h = hk * G + j % G;
		float *pr = a.part + ((((int64_t)b * a.T + tq) * a.H + h) * S4 + st) * (D + 2);
#pragma unroll
		for (int n = 0; n < D / 8; n++) { pr[8 * n + 2 * t] = o[n][2 * hr]; pr[8 * n + 2 * t + 1] = o[n][2 * hr + 1]; }
		if (t == 0) { pr[D] = hr ? m1 : m0; pr[D + 1] = hr ? l1 : l0; }
	}
}

// queries a block (NQ) for G * T queries of a key head: the next of 1, 2, 4, 6, 8
static inline int ad_nq(int GT) { return GT <= 1 ? 1 : GT <= 2 ? 2 : GT <= 4 ? 4 : GT <= 6 ? 6 : 8; }

// both kernels on st; a.qgroups and a.splits set. Returns false for a head dimension without a kernel (64, 128, 256 have one)
template <int D, typename KT> static inline bool ad_launch_d(const ad_args &a, int B, int NQ, cudaStream_t st)
{
	dim3 grid(a.splits, B * a.Hk * a.qgroups), blk(32, 4);
	switch (NQ) {
	case 1: skein_launch(attn_decode_kernel<D, 1, KT>, grid, blk, 0, st, a); break;
	case 2: skein_launch(attn_decode_kernel<D, 2, KT>, grid, blk, 0, st, a); break;
	case 4: skein_launch(attn_decode_kernel<D, 4, KT>, grid, blk, 0, st, a); break;
	case 6: skein_launch(attn_decode_kernel<D, 6, KT>, grid, blk, 0, st, a); break;
	default: skein_launch(attn_decode_kernel<D, 8, KT>, grid, blk, 0, st, a); break;
	}
	skein_launch(attn_decode_fold<D>, B * a.T * a.H, D, 0, st, a);
	return true;
}
template <int D> static inline bool ad_launch_mma(ad_args a, int B, cudaStream_t st)
{
	skein_launch(attn_decode_mma<D>, dim3(a.splits, B * a.Hk * a.qgroups), dim3(32, 4), 0, st, a);
	skein_launch(attn_decode_fold<D>, B * a.T * a.H, D, 0, st, a);
	return true;
}
// the blocks a key stretch has (B * Hk * query groups) for a launch's split rule
static inline int ad_qgroups(int GT, bool mma) { const int NQ = mma ? 16 : ad_nq(GT); return (GT + NQ - 1) / NQ; }
// mma: the tensor-core form (Float16 pools only); else the CUDA-core one
static inline bool ad_launch(ad_args a, int D, bool f16, int B, cudaStream_t st, bool mma = true)
{
	const int GT = a.H / a.Hk * a.T;
	if (mma && f16 && (D == 64 || D == 128 || D == 256)) {
		a.qgroups = ad_qgroups(GT, true); a.stretch = 4;
		return D == 64 ? ad_launch_mma<64>(a, B, st) : D == 128 ? ad_launch_mma<128>(a, B, st) : ad_launch_mma<256>(a, B, st);
	}
	a.stretch = 1;
	const int NQ = ad_nq(GT);
	a.qgroups = (GT + NQ - 1) / NQ;
	if (D == 64) return f16 ? ad_launch_d<64, half>(a, B, NQ, st) : ad_launch_d<64, float>(a, B, NQ, st);
	if (D == 128) return f16 ? ad_launch_d<128, half>(a, B, NQ, st) : ad_launch_d<128, float>(a, B, NQ, st);
	if (D == 256) return f16 ? ad_launch_d<256, half>(a, B, NQ, st) : ad_launch_d<256, float>(a, B, NQ, st);
	return false;
}


// the key stretches a block launch has: about 1.5 blocks an SM over all of them (round 93's sweep on the 27B's shapes, B = 1 to 16, 256 to 32k
// keys: B = 1 best at 8-16, 2 at 8, 8 at 4, 16 at 2), at most one a 128 keys of the cache
static inline int ad_splits(int B, int Hk, int qgroups, int64_t MAX, int nsm)
{
	const int64_t blocks = (int64_t)B * Hk * qgroups, want = (3 * (int64_t)nsm / 2 + blocks - 1) / blocks;
	return (int)std::max<int64_t>(1, std::min<int64_t>((MAX + 127) / 128, want));
}
