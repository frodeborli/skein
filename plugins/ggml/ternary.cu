// SPDX-License-Identifier: MIT OR Apache-2.0
// The plugin's own product of a Q2_0 weight (ternary models: bonsai-2) on ggml-cuda's stream, for a few activation rows: the integer sums on
// the int8 tensor cores (mma m16n8k32), in a fixed order, so that a row's bits do not depend on how many rows the product has. Skein's own code
// (ternary round 1's runs/ternary/r2/tbench.cu, kernel q2s), from the PTX ISA's fragment layouts; no other kernel source read.
//
// The definition (the product under numerics 'llama.cpp': llama.cpp's Q2_0 x Q8_1 product, its sums in this order). The activation row x is
// quantised per 32 as ggml's Q8_1: d = max |x| / 127, q = round(x / d) (0 where d is 0), s = sum q (an integer); the block keeps d as Float16
// (Q8_1's), and the sums take that d. The weight: per 64 a Float16
// scale w_d and 2-bit codes t (value t - 1, Q2_0's). For each 64-block k: i_h = sum over its half h of (t - 1) q, exact in int32;
//   p_k = w_d * (d_{2k} * i_0 + d_{2k+1} * i_1)            (Float32, round to nearest, no contraction)
// y = the K/64 blocks in S chunks of `chunk` (S and chunk a rule of the shape: q2s_split()), each chunk's p_k added in order from 0, the chunks'
// sums added in order. Nothing depends on the device or on the number of rows.
#include "ggml-backend-impl.h"
#include "common.cuh"
#include <cuda_fp16.h>
#include <vector>
#include <map>
#include <mutex>
#include <algorithm>

namespace {

/* the device copy: rows in groups of 32; per group and 64-block, 32 x 16 bytes (row r's block, Q2_0's code order), then all the scales
 * [group][block][32] (Float16) */
struct Q2sLayout { int64_t groups, nb; size_t codes, bytes; };
Q2sLayout layout_of(int64_t K, int64_t N)
{
	Q2sLayout L;
	L.groups = (N + 31) / 32;
	L.nb = K / 64;
	L.codes = (size_t)L.groups * L.nb * 32 * 16;
	L.bytes = L.codes + (size_t)L.groups * L.nb * 32 * 2;
	return L;
}
/* the chunks of K: about 2048 (group, chunk) pairs, at most 32 blocks a chunk; a rule of the shape only */
void q2s_split(int64_t K, int64_t N, int &S, int &chunk)
{
	const int64_t nb = K / 64, groups = (N + 31) / 32;
	S = (int)std::max<int64_t>(1, std::min<int64_t>(nb, (2048 + groups - 1) / groups));
	chunk = (int)std::min<int64_t>(32, (nb + S - 1) / S);   /* (at most 32 blocks: the staged activations of 32 rows fit in 99 KB of shared memory) */
	S = (int)((nb + chunk - 1) / chunk);
}

/* Q8_1 as ggml-cuda's quantize_q8_1: a warp per 32 values */
__global__ void k_quant(const float *__restrict__ x, int8_t *__restrict__ xq, float *__restrict__ dx, int32_t *__restrict__ sx, int64_t n32)
{
	const int64_t j = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
	if (j >= n32) return;
	const int lane = threadIdx.x & 31;
	const float v = x[j * 32 + lane];
	float amax = fabsf(v);
	#pragma unroll
	for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
	const float d = amax / 127;
	const int q = amax == 0.0f ? 0 : (int)roundf(v / d);
	int s = q;
	#pragma unroll
	for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
	xq[j * 32 + lane] = (int8_t)q;
	if (lane == 0) { dx[j] = __half2float(__float2half_rn(d)); sx[j] = s; }   /* (Q8_1 keeps d as Float16: q is made with the Float32 d, the sums use the Float16 one) */
}

__device__ __forceinline__ uint32_t spread4(uint32_t b) { uint32_t x = b | (b << 6); x |= x << 12; return x & 0x03030303u; }

/* a CTA: W warps, 16 rows each (W/2 32-row groups), one K chunk; the chunk's activations (q, d, s of NT*8 rows) staged in shared memory,
 * padded; the next block's codes loaded while this one is multiplied. More than 8 rows: 8 or 16 warps share the staging (its shared
 * memory then allows one CTA an SM; 4 warps an SM left the 3090's 16 and 32 rows at 284 and 106 GB/s on the 27B's gate/up, 16 warps 430
 * and 229: runs/ternary/r2/tbench6.out). The order of the sums is the warp's, whatever W */
template <int NT, int W>
__global__ void __launch_bounds__(W * 32) k_q2s(const uint4 *__restrict__ wq, const __half *__restrict__ dw, const int8_t *__restrict__ xq,
	const float *__restrict__ dx, const int32_t *__restrict__ sx, float *__restrict__ part, int N, int K, int S, int chunk, int B)
{
	extern __shared__ int4 smem[];
	const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
	const int ctas = (N + W * 16 - 1) / (W * 16), cta = blockIdx.x % ctas, c = blockIdx.x / ctas;
	const int nb = K / 64, k0 = c * chunk, k1 = min(nb, k0 + chunk), kn = k1 - k0;
	const int XS = chunk * 64 + 16, DS = chunk * 2 + 1;
	int8_t *xs = (int8_t *)smem;
	float *dxs = (float *)(xs + (size_t)NT * 8 * XS);
	int *sxs = (int *)(dxs + (size_t)NT * 8 * DS);
	for (int i = threadIdx.x; i < NT * 8 * kn * 4; i += blockDim.x) {
		const int col = i / (kn * 4), o = i % (kn * 4);
		((int4 *)(xs + (size_t)col * XS))[o] = col < B ? ((const int4 *)(xq + (size_t)col * K + (size_t)k0 * 64))[o] : make_int4(0, 0, 0, 0);
	}
	for (int i = threadIdx.x; i < NT * 8 * kn * 2; i += blockDim.x) {
		const int col = i / (kn * 2), o = i % (kn * 2);
		dxs[col * DS + o] = col < B ? dx[(size_t)col * (K / 32) + k0 * 2 + o] : 0.f;
		sxs[col * DS + o] = col < B ? sx[(size_t)col * (K / 32) + k0 * 2 + o] : 0;
	}
	__syncthreads();
	const int gid = lane >> 2, tig = lane & 3;
	const int tile = cta * W + wid, grp = tile >> 1, r0 = (tile & 1) * 16 + gid;
	if (grp * 32 >= N) return;
	const uint4 *wp = wq + (size_t)grp * nb * 32;
	const __half *dp = dw + (size_t)grp * nb * 32;
	float acc[NT][4];
	#pragma unroll
	for (int j = 0; j < NT; j++) for (int q = 0; q < 4; q++) acc[j][q] = 0.f;
	uint4 wa = __ldcs(wp + (size_t)k0 * 32 + r0), wb = __ldcs(wp + (size_t)k0 * 32 + r0 + 8);
	__half ha = dp[(size_t)k0 * 32 + r0], hb = dp[(size_t)k0 * 32 + r0 + 8];
	for (int k = k0; k < k1; k++) {
		const uint4 ca = wa, cb = wb;
		const float da = __half2float(ha), db = __half2float(hb);
		if (k + 1 < k1) { wa = __ldcs(wp + (size_t)(k + 1) * 32 + r0); wb = __ldcs(wp + (size_t)(k + 1) * 32 + r0 + 8); ha = dp[(size_t)(k + 1) * 32 + r0]; hb = dp[(size_t)(k + 1) * 32 + r0 + 8]; }
		/* (m16n8k32 .s8 A fragment: a0/a2 row gid, a1/a3 row gid + 8, k = tig*4 .. +3 and 16 + tig*4 .. +3; in Q2_0's code order those four
		 * values are byte tig of word 2h (and 2h + 1) of the row's 16 bytes for the half h of the block, spread to four bytes) */
		const uint32_t A[2][4] = {
			{ spread4((ca.x >> (8 * tig)) & 0xff), spread4((cb.x >> (8 * tig)) & 0xff), spread4((ca.y >> (8 * tig)) & 0xff), spread4((cb.y >> (8 * tig)) & 0xff) },
			{ spread4((ca.z >> (8 * tig)) & 0xff), spread4((cb.z >> (8 * tig)) & 0xff), spread4((ca.w >> (8 * tig)) & 0xff), spread4((cb.w >> (8 * tig)) & 0xff) } };
		const int kk = k - k0;
		#pragma unroll
		for (int j = 0; j < NT; j++) {
			const int8_t *xp = xs + (size_t)(j * 8 + gid) * XS + kk * 64 + tig * 4;
			int ci[2][4];
			#pragma unroll
			for (int h = 0; h < 2; h++) {
				const int b0 = *(const int *)(xp + h * 32), b1 = *(const int *)(xp + h * 32 + 16);
				int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
				asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
					: "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(A[h][0]), "r"(A[h][1]), "r"(A[h][2]), "r"(A[h][3]), "r"(b0), "r"(b1));
				ci[h][0] = d0; ci[h][1] = d1; ci[h][2] = d2; ci[h][3] = d3;
			}
			#pragma unroll
			for (int e = 0; e < 2; e++) {
				const int cc = j * 8 + 2 * tig + e;
				const float x0 = dxs[cc * DS + 2 * kk], x1 = dxs[cc * DS + 2 * kk + 1];
				const int s0 = sxs[cc * DS + 2 * kk], s1 = sxs[cc * DS + 2 * kk + 1];
				#pragma unroll
				for (int rr = 0; rr < 2; rr++) {
					const int q = rr * 2 + e;   /* (t - 1) q = t q - q: the codes' sum less the activation's */
					const float t = __fmul_rn(rr ? db : da, __fadd_rn(__fmul_rn(x0, (float)(ci[0][q] - s0)), __fmul_rn(x1, (float)(ci[1][q] - s1))));
					acc[j][q] = __fadd_rn(acc[j][q], t);
				}
			}
		}
	}
	#pragma unroll
	for (int j = 0; j < NT; j++)
		#pragma unroll
		for (int q = 0; q < 4; q++) {
			const int n = grp * 32 + r0 + (q < 2 ? 0 : 8), cc = j * 8 + 2 * tig + (q & 1);
			if (n < N && cc < B) part[((size_t)c * B + cc) * N + n] = acc[j][q];
		}
}
__global__ void k_chunks(const float *__restrict__ part, float *__restrict__ y, int64_t NB, int S)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= NB) return;
	float a = part[i];
	for (int c = 1; c < S; c++) a = __fadd_rn(a, part[(size_t)c * NB + i]);
	y[i] = a;
}

}   // namespace

extern "C" {

/* the bytes of the device copy of a Q2_0 weight of N rows and K columns (K a multiple of 64) */
size_t skein_q2s_bytes(int64_t K, int64_t N) { return layout_of(K, N).bytes; }

/* row groups [g0, g1) of the device copy written into dst from the weight's Q2_0 blocks (row-major, K/64 blocks a row: Float16 d, 16 code bytes) */
void skein_q2s_repack(const uint8_t *blocks, uint8_t *dst, int64_t K, int64_t N, int64_t g0, int64_t g1)
{
	const Q2sLayout L = layout_of(K, N);
	uint16_t *scales = (uint16_t *)(dst + L.codes);
	for (int64_t g = g0; g < g1; g++)
		for (int64_t k = 0; k < L.nb; k++)
			for (int r = 0; r < 32; r++) {
				const int64_t n = g * 32 + r;
				uint8_t *o = dst + (((size_t)g * L.nb + k) * 32 + r) * 16;
				uint16_t *so = scales + ((size_t)g * L.nb + k) * 32 + r;
				if (n >= N) { memset(o, 0x55, 16); *so = 0; continue; }   /* (padding rows: codes 1 (value 0), scale 0) */
				const uint8_t *b = blocks + ((size_t)n * L.nb + k) * 18;
				memcpy(so, b, 2);
				memcpy(o, b + 2, 16);
			}
}
int64_t skein_q2s_groups(int64_t N) { return (N + 31) / 32; }

/* y[B][N] = x[B][K] W^T on be's stream (not waited for), W the device copy; B up to 32. The activation's Q8_1, the chunks' sums: a buffer per
 * device, grown as needed and never freed (a CUDA graph of the run may hold it) */
int skein_q2s_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B)
{
	if (B < 1 || B > 32 || K % 64 != 0) return 1;
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const Q2sLayout L = layout_of(K, N);
	int S, chunk;
	q2s_split(K, N, S, chunk);
	const size_t xq_b = ((size_t)B * K + 255) / 256 * 256, d_b = ((size_t)B * (K / 32) * 4 + 255) / 256 * 256, part_b = S > 1 ? (size_t)S * B * N * 4 : 0;
	const size_t need = xq_b + 2 * d_b + part_b;
	static std::mutex mu;
	static std::map<int, std::pair<void *, size_t>> stage;
	void *buf;
	{
		std::lock_guard<std::mutex> lk(mu);
		auto &e = stage[ctx->device];
		if (e.second < need) {
			static std::vector<void *> retired;
			if (e.first) retired.push_back(e.first);
			const size_t grown = std::max<size_t>(need, 2 * e.second);
			e = { nullptr, 0 };
			if (cudaMalloc(&e.first, grown) != cudaSuccess) { cudaGetLastError(); return 1; }
			e.second = grown;
		}
		buf = e.first;
	}
	int8_t *xq = (int8_t *)buf;
	float *dx = (float *)((char *)buf + xq_b);
	int32_t *sx = (int32_t *)((char *)buf + xq_b + d_b);
	float *part = (float *)((char *)buf + xq_b + 2 * d_b);
	const int64_t n32 = B * K / 32;
	k_quant<<<(unsigned)((n32 + 7) / 8), 256, 0, st>>>(x, xq, dx, sx, n32);
	const uint4 *wq = (const uint4 *)w;
	const __half *dw = (const __half *)((const char *)w + L.codes);
	float *out = S > 1 ? part : y;
	auto launch = [&](auto kern, int NT, int W) {
		const size_t sm = (size_t)NT * 8 * ((size_t)chunk * 64 + 16 + ((size_t)chunk * 2 + 1) * 8);
		if (sm > 48 * 1024 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) { cudaGetLastError(); return false; }
		kern<<<(unsigned)(((N + W * 16 - 1) / (W * 16)) * S), W * 32, sm, st>>>(wq, dw, xq, dx, sx, out, (int)N, (int)K, S, chunk, (int)B);
		return true;
	};
	const bool wide = N >= 16384;   /* (16 warps where there are rows for them: 8 below, which held 357-402 GB/s where 16 gave 349-394) */
	const bool ok = B <= 8 ? launch(k_q2s<1, 4>, 1, 4)
	              : B <= 16 ? (wide ? launch(k_q2s<2, 16>, 2, 16) : launch(k_q2s<2, 8>, 2, 8))
	              : (wide ? launch(k_q2s<4, 16>, 4, 16) : launch(k_q2s<4, 8>, 4, 8));
	if (!ok) return 1;
	if (S > 1) k_chunks<<<(unsigned)((N * B + 255) / 256), 256, 0, st>>>(part, y, N * B, S);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

}   // extern "C"
