// SPDX-License-Identifier: MIT OR Apache-2.0
// Skein's own product of a 4-bit AWQ weight (group 32: w = (q - z) s, q and z 4-bit, s Float16) by 1 to 16 activation rows on CUDA
// (docs/design/quant-matvec.md): a mat-vec on the CUDA cores for a few rows and a tensor-core kernel (mma.sync m16n8k16, Float16 inputs, Float32
// sums) above, both reading one repacked device copy of 4.625 bits a weight. Needs ggml-cuda's common.cuh and mma.cuh (ggml/src/ggml-cuda);
// the fragments follow get_i/get_j of ggml's NVIDIA tiles.
//
// Numerics (both kernels): q - z is exact (Float32 on the CUDA cores, Float16 on the tensor cores); each group's sum of (q - z) x is formed in
// Float32 and multiplied by its s in Float32: no dequantised weight is rounded. The mat-vec multiplies the Float32 activation as it is. The
// tensor-core kernel takes the activation scaled by a power of two per row and K slice (largest magnitude in [1, 2)) and rounded to Float16
// (exact for an activation of Float16 values within 2^24 of that largest). Sums in any order: the mat-vec's in a fixed one (deterministic);
// the tensor-core kernel adds its K slices with atomicAdd, or (part != nullptr) stores them and adds them in slice order (deterministic).
#pragma once
#include "common.cuh"
#include "mma.cuh"
#include <cstdint>
#include <cstring>

// ---- the layout --------------------------------------------------------------------------------------------------------------------------------
// K is padded to C = ceil(K / 128) chunks of 128 values (4 groups), N to Np = a multiple of 16 rows; padded groups and rows have q = z = s = 0.
// One buffer of three parts:
//   quants [Np][C][64 bytes]: in chunk c the 32-bit word at byte 16t + 4G holds the values k = 128c + 32G + 8t + v (v = 0..7) of group G, value v's
//          nibble at bit 4 (v / 2) + 16 (v % 2): (w >> 4p) & 0x000f000f is the pair (v = 2p, 2p + 1) at bits 0 and 16. A lane t of a quad reads
//          its part of 4 groups with one 16-byte load.
//   scales [Np][4C] Float16, s of group 4c + G.
//   zeros  [Np][C] uint16, z of group 4c + G at bit 4G.
struct awq_layout {
	int64_t K, N, C, Np;
	size_t q_off, s_off, z_off, bytes;
};
static inline awq_layout awq_layout_of(int64_t K, int64_t N)
{
	awq_layout l;
	l.K = K; l.N = N; l.C = (K + 127) / 128; l.Np = (N + 15) / 16 * 16;
	l.q_off = 0;
	l.s_off = (size_t)(l.Np * l.C) * 64;
	l.z_off = l.s_off + (size_t)(l.Np * l.C) * 8;
	l.bytes = (l.z_off + (size_t)(l.Np * l.C) * 2 + 255) / 256 * 256;
	return l;
}

// rows [r0, r1) of the AWQ weight into dst (the layout's buffer): qb UInt4 [N][K] (element e in the low nibble of byte e / 2 when e is even),
// sb Float16 bits [N][K/32], zb UInt4 [N][K/32] (element n K/32 + b; nullptr: z = 8). Padded rows and groups are written as zero. off: the
// rows are those of a part of the weight, row n going to row off + n (a joined weight: the parts' rows one after another).
static inline void awq_repack(const awq_layout &l, const uint8_t *qb, const uint16_t *sb, const uint8_t *zb, uint8_t *dst, int64_t r0, int64_t r1, int64_t off = 0)
{
	const int64_t nb = l.K / 32;
	for (int64_t n = r0; n < r1; n++) {
		const int64_t nd = n + off;
		uint8_t *qd = dst + l.q_off + (size_t)(nd * l.C) * 64;
		uint16_t *sd = (uint16_t *)(dst + l.s_off) + (size_t)(nd * l.C) * 4;
		uint16_t *zd = (uint16_t *)(dst + l.z_off) + (size_t)(nd * l.C);
		memset(qd, 0, (size_t)l.C * 64); memset(sd, 0, (size_t)l.C * 8); memset(zd, 0, (size_t)l.C * 2);
		if (nd >= l.N) continue;
		for (int64_t b = 0; b < nb; b++) {
			const int64_t c = b / 4, G = b % 4, idx = n * nb + b;
			const int z = zb ? (zb[idx / 2] >> (4 * (idx & 1))) & 15 : 8;
			sd[c * 4 + G] = sb[idx];
			zd[c] |= (uint16_t)(z << (4 * G));
			for (int t = 0; t < 4; t++) {
				uint32_t w = 0;
				for (int v = 0; v < 8; v++) {
					const int64_t e = n * l.K + b * 32 + 8 * t + v;
					const uint32_t q = (qb[e / 2] >> (4 * (e & 1))) & 15;
					w |= q << (4 * (v / 2) + 16 * (v % 2));
				}
				memcpy(qd + c * 64 + 16 * t + 4 * G, &w, 4);
			}
		}
	}
}

// ---- many rows (prefill): the weight as ggml's Q5_0 blocks, for ggml's MMQ -----------------------------------------------------------------------
// The device copy's group b of row n as a Q5_0 block (22 bytes: d, qh, qs; ggml-common.h) in dst [N][K/32]: d = s, the 5-bit value q - z + 16 in
// [1, 31], so d (value - 16) = (q - z) s exactly. Value j of the group: low nibble of qs[j] (j < 16; else the high nibble of qs[j - 16]), fifth
// bit at bit j of qh. One thread a block; a thread block's 256 blocks (5632 bytes, a multiple of 16 from dst) written together as 16-byte words.
static __global__ void __launch_bounds__(256) awq_to_q5_0(const uint8_t *__restrict__ w, uint8_t *__restrict__ dst, const int K, const int N, const int C, const int Np)
{
	/* (a thread a block of 32 values; the 256 blocks' 22 bytes each staged in shared memory and written as 16-byte words: written by the
	 * threads directly, 11 two-byte stores 22 bytes apart, the copy ran at 270-310 GB/s on the 3090 against 790-950 so, bytes equal) */
	__shared__ uint4 sh4[256 * 22 / 16];
	uint16_t *sh = (uint16_t *)sh4;
	const int nb = K / 32;
	const int64_t total = (int64_t)N * nb, base = (int64_t)blockIdx.x * 256, i = base + threadIdx.x;
	if (i < total) {
		const int n = (int)(i / nb), b = (int)(i % nb), c = b / 4, G = b % 4;
		const uint8_t *qd = w + ((size_t)n * C + c) * 64;
		const uint16_t s = ((const uint16_t *)(w + (size_t)Np * C * 64))[((size_t)n * C + c) * 4 + G];
		const int z = (((const uint16_t *)(w + (size_t)Np * C * 72))[(size_t)n * C + c] >> (4 * G)) & 15;
		uint32_t qh = 0, lo[4];
#pragma unroll
		for (int t = 0; t < 4; t++) {
			const uint32_t wd = *(const uint32_t *)(qd + 16 * t + 4 * G);
			uint32_t p = 0;
#pragma unroll
			for (int v = 0; v < 8; v++) {
				const uint32_t e = (uint32_t)((int)((wd >> (4 * (v / 2) + 16 * (v % 2))) & 15) - z + 16);
				qh |= (e >> 4) << (8 * t + v);
				p |= (e & 15) << (4 * v);
			}
			lo[t] = p;   /* nibbles of values 8t .. 8t + 7, value 8t + v at bit 4v */
		}
		/* Q5_0: byte j (0..15) = low nibble of value j | low nibble of value j + 16 << 4 */
		uint16_t *o = sh + threadIdx.x * 11;
		o[0] = s; o[1] = (uint16_t)qh; o[2] = (uint16_t)(qh >> 16);
#pragma unroll
		for (int j = 0; j < 8; j++) {
			const int a = 2 * j, bb = 2 * j + 1;   /* values a, a + 16, bb, bb + 16 */
			const uint32_t va = (lo[a / 8] >> (4 * (a % 8))) & 15, va2 = (lo[2 + a / 8] >> (4 * (a % 8))) & 15;
			const uint32_t vb = (lo[bb / 8] >> (4 * (bb % 8))) & 15, vb2 = (lo[2 + bb / 8] >> (4 * (bb % 8))) & 15;
			o[3 + j] = (uint16_t)((va | va2 << 4) | (vb | vb2 << 4) << 8);
		}
	}
	__syncthreads();
	const int64_t cnt = total - base < 256 ? total - base : 256;
	uint8_t *d = dst + (size_t)base * 22;
	if (cnt == 256) {
		uint4 *d4 = (uint4 *)d;   /* (256 blocks of 22 bytes = 352 16-byte words; base * 22 is a multiple of 16) */
		for (int k = threadIdx.x; k < 352; k += 256) d4[k] = sh4[k];
	} else {
		for (int k = threadIdx.x; k < cnt * 11; k += 256) ((uint16_t *)d)[k] = sh[k];
	}
}

// ---- the mat-vec (CUDA cores), NB activation rows (1..4) -------------------------------------------------------------------------------------
// A block: KS warps on R (2, 4 or 8, dividing 16) consecutive output rows, splitting K: quad qi = warp * 8 + lane / 4 takes chunks qi, qi + 8 KS, ...; lane t of a quad
// reads its 16 bytes of each row's chunk (evict-first: the weights are read once) and the activation values of those columns (Float32, through
// L1: the rows share them). Sums per lane, a warp's lanes added with shuffles, the warps in shared memory in order. y[b][n] written (not added).
template <int NB, int R = 4> static __global__ void __launch_bounds__(256) awq_mv_kernel(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                                                         const int K, const int N, const int C, const int Np)
{
	const int lane = threadIdx.x, warp = threadIdx.y, KS = blockDim.y, t = lane % 4;
	const int n0 = blockIdx.x * R;
	const uint8_t *qd = w;
	const uint16_t *sd = (const uint16_t *)(w + (size_t)Np * C * 64), *zd = (const uint16_t *)(w + (size_t)Np * C * 72);
	float acc[R][NB];
#pragma unroll
	for (int r = 0; r < R; r++)
#pragma unroll
		for (int b = 0; b < NB; b++) acc[r][b] = 0.0f;
	for (int c = warp * 8 + lane / 4; c < C; c += 8 * KS) {
		uint4 q[R]; uint2 s[R]; uint32_t z[R];
#pragma unroll
		for (int r = 0; r < R; r++) {
			const size_t row = (size_t)(n0 + r) * C + c;
			q[r] = __ldcs((const uint4 *)(qd + row * 64 + 16 * t));
			s[r] = __ldg((const uint2 *)(sd + row * 4));
			z[r] = __ldg(zd + row);
		}
		const int ng = min(4, (K - 128 * c) / 32);   // (the groups of this chunk within K; K is a multiple of 32)
#pragma unroll
		for (int G = 0; G < 4; G++) {
			if (G >= ng) break;
			float xv[NB][8];
#pragma unroll
			for (int b = 0; b < NB; b++) {
				const float4 *xp = (const float4 *)(x + (size_t)b * K + 128 * c + 32 * G + 8 * t);
				const float4 a = __ldg(xp), e = __ldg(xp + 1);
				xv[b][0] = a.x; xv[b][1] = a.y; xv[b][2] = a.z; xv[b][3] = a.w; xv[b][4] = e.x; xv[b][5] = e.y; xv[b][6] = e.z; xv[b][7] = e.w;
			}
#pragma unroll
			for (int r = 0; r < R; r++) {
				const uint32_t wd = G == 0 ? q[r].x : G == 1 ? q[r].y : G == 2 ? q[r].z : q[r].w;
				const float zf = 8388608.0f + (float)((z[r] >> (4 * G)) & 15);
				const uint32_t sh = G < 2 ? s[r].x : s[r].y;
				const float sc = __half2float(__ushort_as_half((unsigned short)(sh >> (16 * (G & 1)))));
				float p[NB];
#pragma unroll
				for (int b = 0; b < NB; b++) p[b] = 0.0f;
#pragma unroll
				for (int v = 0; v < 8; v++) {
					const float qf = __int_as_float(0x4b000000 | ((wd >> (4 * (v / 2) + 16 * (v % 2))) & 15)) - zf;   // q - z, exactly
#pragma unroll
					for (int b = 0; b < NB; b++) p[b] = fmaf(qf, xv[b][v], p[b]);
				}
#pragma unroll
				for (int b = 0; b < NB; b++) acc[r][b] = fmaf(sc, p[b], acc[r][b]);
			}
		}
	}
	__shared__ float red[8][R][NB];
#pragma unroll
	for (int r = 0; r < R; r++)
#pragma unroll
		for (int b = 0; b < NB; b++) {
			float v = acc[r][b];
#pragma unroll
			for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
			if (lane == 0) red[warp][r][b] = v;
		}
	__syncthreads();
	if (warp == 0 && lane < R * NB) {
		const int r = lane / NB, b = lane % NB;
		float v = 0.0f;
		for (int i = 0; i < KS; i++) v += red[i][r][b];
		if (n0 + r < N) y[(size_t)b * N + n0 + r] = v;
	}
}

// ---- the tensor-core kernel, up to 8 NT activation rows ---------------------------------------------------------------------------------------
// The activation x[B][K] (Float32) for awq_mma_kernel: per row and K slice of SL chunks the exponent e of its largest magnitude (xe[B][S], clamped to
// [-126, 126]) and the values times 2^-e in Float16 (xh[B][128 C], zero beyond K); y[B][N] zeroed. Grid (S, B), a block of 32 SL threads (4 values each).
// (round 93) the outputs a staging zeroes: its own product's and those of the products after it that read the same staged activation
struct awq_outs { float *y[4]; int N[4]; int n; };

static __global__ void awq_stage_x(const float *__restrict__ x, half *__restrict__ xh, int *__restrict__ xe, const awq_outs ys, const int K,
                                   const int C, const int SL)
{
	const int S = gridDim.x, slice = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
	for (int j = 0; j < ys.n; j++) {
		const int N = ys.N[j], per = (N + S - 1) / S;
		for (int n = slice * per + tid; n < min(N, (slice + 1) * per); n += nt) ys.y[j][(size_t)row * N + n] = 0.0f;
	}
	const int k0 = slice * SL * 128 + 4 * tid;
	float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
	if (k0 < K) a = *(const float4 *)(x + (size_t)row * K + k0);   // (K is a multiple of 32)
	int m = __float_as_int(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
#pragma unroll
	for (int s = 16; s > 0; s >>= 1) m = max(m, __shfl_xor_sync(0xffffffff, m, s));   // (non-negative floats order as their bits)
	__shared__ int wm[32];
	if (tid % 32 == 0) wm[tid / 32] = m;
	__syncthreads();
	if (tid < 32) {
		int v = tid < nt / 32 ? wm[tid] : 0;
#pragma unroll
		for (int s = 16; s > 0; s >>= 1) v = max(v, __shfl_xor_sync(0xffffffff, v, s));
		if (tid == 0) wm[0] = v;
	}
	__syncthreads();
	const int e = min(max(((wm[0] >> 23) & 0xff) - 127, -126), 126);
	const float s = __int_as_float((127 - e) << 23);
	const half2 h[2] = { __floats2half2_rn(a.x * s, a.y * s), __floats2half2_rn(a.z * s, a.w * s) };
	if (k0 < C * 128) *(uint2 *)(xh + (size_t)row * C * 128 + k0) = *(const uint2 *)h;   // (the last slice may reach past the row's C chunks)
	if (tid == 0) xe[(size_t)row * S + slice] = e;
}

// shared memory of awq_mma_kernel: NT * 8 activation rows of SL * 128 + 32 halves (rows 64 bytes apart modulo 128: the 16-byte B loads of a
// quarter warp, rows g and g + 1, are conflict free), and their exponents
static inline size_t awq_mma_smem(int NT, int SL) { return (size_t)NT * 8 * (SL * 128 + 32) * 2 + NT * 8 * 4; }

// (q - z) of a pair of values (bits 0 and 16 of u) as half2, zz = (1024 + z, 1024 + z)
static __device__ __forceinline__ half2 awq_pair(const uint32_t u, const half2 zz)
{
	const uint32_t h = (u & 0x000f000fu) | 0x64006400u;
	return __hsub2(*(const half2 *)&h, zz);
}

// y[B][N] (+)= x[B][K] W^T for B <= 8 NT. A block: WARPS warps of one m16 tile each, rpt consecutive groups of 16 WARPS rows (blockIdx.y), the K
// slice of SL chunks (blockIdx.x). The slice of the staged activation is put in shared memory once and serves all the block's row groups; each warp
// loads the next chunk's weights while it multiplies this one. Per group: its two k16 steps into fresh Float32 sums, added to the row's times s.
// blockDim (32, WARPS).
template <int NT, int WARPS> static __global__ void __launch_bounds__(WARPS * 32) awq_mma_kernel(const uint8_t *__restrict__ w, const half *__restrict__ xh,
                                                                                            const int *__restrict__ xe, float *__restrict__ y, const int K, const int N,
                                                                                            const int C, const int Np, const int B, const int SL, const int rpt,
                                                                                            float *__restrict__ part)
{
	using namespace ggml_cuda_mma;
	extern __shared__ __align__(16) half xs[];
	const int stride = SL * 128 + 32;
	int *xexp = (int *)(xs + NT * 8 * stride);
	const uint8_t *qd = w;
	const uint16_t *sd = (const uint16_t *)(w + (size_t)Np * C * 64), *zd = (const uint16_t *)(w + (size_t)Np * C * 72);
	const int lane = threadIdx.x, warp = threadIdx.y, g = lane / 4, t = lane % 4, tid = warp * 32 + lane;
	const int S = gridDim.x, slice = blockIdx.x, c0 = slice * SL, cn = min(SL, C - c0);
	const int tiles = Np / 16, rg0 = blockIdx.y * rpt;
	const int nr = min(rpt, (tiles - rg0 * WARPS + WARPS - 1) / WARPS);
	if (tid < NT * 8) xexp[tid] = tid < B ? xe[(size_t)tid * S + slice] : 0;
	for (int i = tid; i < NT * 8 * SL * 16; i += WARPS * 32) {   // (16 uint4s a chunk and row)
		const int n = i / (SL * 16), k8 = i % (SL * 16);
		const uint4 v = n < B && k8 < cn * 16 ? *(const uint4 *)(xh + (size_t)n * C * 128 + (size_t)c0 * 128 + k8 * 8) : make_uint4(0, 0, 0, 0);
		*(uint4 *)(xs + n * stride + k8 * 8) = v;
	}
	__syncthreads();
	for (int r = 0; r < nr; r++) {
		const int tl = (rg0 + r) * WARPS + warp;
		if (tl >= tiles) break;
		const size_t ra = (size_t)(tl * 16 + g) * C, rb = ra + (size_t)8 * C;
		tile<16, 8, float> D[NT];
#pragma unroll
		for (int nt = 0; nt < NT; nt++)
#pragma unroll
			for (int l = 0; l < 4; l++) D[nt].x[l] = 0.0f;
		uint4 qa = __ldcs((const uint4 *)(qd + (ra + c0) * 64 + 16 * t)), qb = __ldcs((const uint4 *)(qd + (rb + c0) * 64 + 16 * t));
		uint2 sa = __ldg((const uint2 *)(sd + (ra + c0) * 4)), sb2 = __ldg((const uint2 *)(sd + (rb + c0) * 4));
		uint32_t za = __ldg(zd + ra + c0), zb = __ldg(zd + rb + c0);
		for (int ci = 0; ci < cn; ci++) {
			uint4 qa1, qb1; uint2 sa1, sb1; uint32_t za1, zb1;
			if (ci + 1 < cn) {
				const int c = c0 + ci + 1;
				qa1 = __ldcs((const uint4 *)(qd + (ra + c) * 64 + 16 * t)); qb1 = __ldcs((const uint4 *)(qd + (rb + c) * 64 + 16 * t));
				sa1 = __ldg((const uint2 *)(sd + (ra + c) * 4)); sb1 = __ldg((const uint2 *)(sd + (rb + c) * 4));
				za1 = __ldg(zd + ra + c); zb1 = __ldg(zd + rb + c);
			}
#pragma unroll
			for (int G = 0; G < 4; G++) {
				const uint32_t wa = G == 0 ? qa.x : G == 1 ? qa.y : G == 2 ? qa.z : qa.w;
				const uint32_t wb = G == 0 ? qb.x : G == 1 ? qb.y : G == 2 ? qb.z : qb.w;
				const uint32_t zza = (((za >> (4 * G)) & 15) * 0x00010001u) | 0x64006400u, zzb = (((zb >> (4 * G)) & 15) * 0x00010001u) | 0x64006400u;
				const half2 hza = *(const half2 *)&zza, hzb = *(const half2 *)&zzb;
				const float s_a = __half2float(__ushort_as_half((unsigned short)((G < 2 ? sa.x : sa.y) >> (16 * (G & 1)))));
				const float s_b = __half2float(__ushort_as_half((unsigned short)((G < 2 ? sb2.x : sb2.y) >> (16 * (G & 1)))));
				uint4 xb[NT];
#pragma unroll
				for (int nt = 0; nt < NT; nt++) xb[nt] = *(const uint4 *)(xs + (nt * 8 + g) * stride + ci * 128 + 32 * G + 8 * t);
				tile<16, 8, float> Dg[NT];
#pragma unroll
				for (int nt = 0; nt < NT; nt++)
#pragma unroll
					for (int l = 0; l < 4; l++) Dg[nt].x[l] = 0.0f;
#pragma unroll
				for (int h = 0; h < 2; h++) {
					tile<16, 8, half2> A;
					A.x[0] = awq_pair(wa >> (8 * h), hza);       // row g, values 4h, 4h + 1 (columns 2t, 2t + 1)
					A.x[1] = awq_pair(wb >> (8 * h), hzb);       // row g + 8
					A.x[2] = awq_pair(wa >> (8 * h + 4), hza);   // row g, values 4h + 2, 4h + 3 (columns 2t + 8, 2t + 9)
					A.x[3] = awq_pair(wb >> (8 * h + 4), hzb);
#pragma unroll
					for (int nt = 0; nt < NT; nt++) {
						tile<8, 8, half2> Bt;
						const uint32_t b0 = h ? xb[nt].z : xb[nt].x, b1 = h ? xb[nt].w : xb[nt].y;
						Bt.x[0] = *(const half2 *)&b0;
						Bt.x[1] = *(const half2 *)&b1;
						mma(Dg[nt], A, Bt);
					}
				}
#pragma unroll
				for (int nt = 0; nt < NT; nt++) {
					D[nt].x[0] = fmaf(s_a, Dg[nt].x[0], D[nt].x[0]); D[nt].x[1] = fmaf(s_a, Dg[nt].x[1], D[nt].x[1]);
					D[nt].x[2] = fmaf(s_b, Dg[nt].x[2], D[nt].x[2]); D[nt].x[3] = fmaf(s_b, Dg[nt].x[3], D[nt].x[3]);
				}
			}
			if (ci + 1 < cn) { qa = qa1; qb = qb1; sa = sa1; sb2 = sb1; za = za1; zb = zb1; }
		}
#pragma unroll
		for (int nt = 0; nt < NT; nt++)
#pragma unroll
			for (int l = 0; l < 4; l++) {
				const int row = tl * 16 + D[nt].get_i(l), col = nt * 8 + D[nt].get_j(l);
				if (col < B && row < N) {
					const float v = D[nt].x[l] * __int_as_float((127 + xexp[col]) << 23);
					if (part) part[((size_t)slice * B + col) * N + row] = v;
					else atomicAdd(y + (size_t)col * N + row, v);
				}
			}
	}
}

// y[B][N] = the sum of part[S][B][N] over its S slices in slice order (the deterministic form). One thread an element.
static __global__ void awq_mma_reduce(const float *__restrict__ part, float *__restrict__ y, const int S, const int BN)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= BN) return;
	float v = 0.0f;
	for (int s = 0; s < S; s++) v += part[(size_t)s * BN + i];
	y[i] = v;
}
