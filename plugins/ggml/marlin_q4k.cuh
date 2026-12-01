// SPDX-License-Identifier: MIT OR Apache-2.0
// A Marlin-style product of a Q4_K weight by up to 32 activation rows on ggml-cuda (docs/design/marlin-q4k.md): the weight read in ggml's own
// block_q4_K rows (ORIG, what the plugin uses since round 34) or repacked into the A-fragment order of ggml-cuda/mma.cuh's tile<16,8,half2>
// (round 32; tools/kbench/marlin_q4k.cu), unpacked in registers, the activation staged as fp16 in shared memory. Needs ggml-cuda's common.cuh
// and mma.cuh (include ggml/src and ggml/src/ggml-cuda); NVIDIA's mma layouts only (the fragments follow get_i/get_j of the NVIDIA tiles).
//
// Numerics (per output y = sum_k w_k x_k, S = sum_k |w_k x_k|):
//   - the weight: each value d*sc*q - dmin*m in fp16 (one rounding of an fma: relative 2^-11; fp16 subnormals below 6.1e-5);
//   - the activation: per row and per K slice of one superblock (256 values) scaled by a power of two so that its largest magnitude is in [1, 2)
//     (no overflow whatever the range), then rounded to fp16 (relative 2^-11 for values within 2^14 of that largest);
//   - products by the tensor cores, accumulated in fp32; with H (more than 8 rows) the 64 products of a chunk are summed in fp16 first;
//   - the K slices' partial sums (unscaled exactly) added into y with atomicAdd: not deterministic. Deterministic instead (part != nullptr): each
//     slice's sums stored in part[slice][B][N] and added in slice order by q4k_mma_reduce (round 34: its cost in docs/design/marlin-q4k.md).
//   The weight's scales must leave |w| <= 256 (q4k_mma_repack checks it): no fp16 overflow, also not in H's sums (64 * 2 * 256 < 65504).
//   Measured against a Float64 product of the dequantised weight: |error| / S about 1e-4; the matmul precision 'medium' allows 2^-8 + 2^-17 + K 2^-24.
#pragma once
#include "common.cuh"
#include "mma.cuh"

// ---- the layout -------------------------------------------------------------------------------------------------------------------------------
// One buffer: the quants, then the scales.
// quants: [N/16][K/64][32 lanes] uint4. Lane (g = lane/4, t = lane%4) of 64-column chunk c holds the columns c*64 + 16t .. +15 of rows g and g+8
//         (one lane touches one 32-column sub-block per chunk). Word s is mma step s: the A fragment x[l] (row (l%2)*8 + g) holds the columns
//         c*64 + 16t + 4s + (l/2)*2 + {0,1}, nibbles at bits 4l and 16 + 4l. The activation is read with the same permutation of k (lane t's B
//         fragment of step s: columns 16t + 4s + {0..3}, one 8-byte shared load).
// scales: [N/16][K/256][16 rows] of 16 bytes: the first 16 bytes of each row's block_q4_K (d, dmin, the 12 packed 6-bit scale/min bytes) as they are.
static inline size_t q4k_mma_bytes(int64_t K, int64_t N) { return (size_t)(N * K / 2 + N * K / 16); }

static inline int q4k_mma_nibble(const block_q4_K *row, int64_t k)
{
	const block_q4_K &b = row[k / 256];
	const int kk = (int)(k % 256), j = kk / 64, l = kk % 32;
	const uint8_t q = b.qs[32 * j + l];
	return (kk % 64) >= 32 ? q >> 4 : q & 15;
}

// Repacks the 16-row tiles [T0, T1) of the Q4_K weight w (N rows of K) into dst (q4k_mma_bytes(K, N)). False if a dequantised value could exceed
// 256 in magnitude (the kernel's fp16 range; the bytes are then incomplete).
static inline bool q4k_mma_repack(const block_q4_K *w, int64_t K, int64_t N, uint8_t *dst, int64_t T0, int64_t T1)
{
	const int64_t nb = K / 256, nc = K / 64;
	uint32_t *qw = (uint32_t *)dst;
	uint8_t *meta = dst + (size_t)(N * K / 2);
	bool ok = true;
	for (int64_t T = T0; T < T1; T++) {
		for (int r = 0; r < 16; r++) {   // the scales: as they are, and their range
			const block_q4_K *row = w + (T * 16 + r) * nb;
			for (int64_t sb = 0; sb < nb; sb++) {
				memcpy(meta + (size_t)(((T * nb + sb) * 16 + r) * 16), &row[sb], 16);
				ggml_fp16_t dd[2];
				memcpy(dd, &row[sb], 4);   // (d, dmin)
				const float d = fabsf(ggml_fp16_to_fp32(dd[0])), dm = fabsf(ggml_fp16_to_fp32(dd[1]));
				const uint8_t *q = row[sb].scales;
				for (int j = 0; j < 8; j++) {
					const int sc = j < 4 ? q[j] & 63 : (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
					const int mn = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
					if (!(d * sc * 15 + dm * mn <= 256.0f)) ok = false;
				}
			}
		}
		for (int64_t c = 0; c < nc; c++) for (int lane = 0; lane < 32; lane++) {
			const int g = lane / 4, t = lane % 4;
			const block_q4_K *r0 = w + (T * 16 + g) * nb, *r1 = w + (T * 16 + g + 8) * nb;
			for (int s = 0; s < 4; s++) {
				uint32_t word = 0;
				for (int l = 0; l < 4; l++) {
					const block_q4_K *row = l % 2 ? r1 : r0;
					const int64_t k = c * 64 + 16 * t + 4 * s + (l / 2) * 2;
					word |= (uint32_t)q4k_mma_nibble(row, k) << (4 * l);
					word |= (uint32_t)q4k_mma_nibble(row, k + 1) << (16 + 4 * l);
				}
				qw[(size_t)(((T * nc + c) * 32 + lane) * 4 + s)] = word;
			}
		}
	}
	return ok;
}

// ---- the kernel -------------------------------------------------------------------------------------------------------------------------------
// get_scale_min_k4 for sub-block j of the 12 scale bytes (words y, z, w of a scale record): scale and minimum, 6 bits each
template <int j> static __device__ __forceinline__ void q4k_mma_scale_min(uint32_t y, uint32_t z, uint32_t w, int &sc, int &mn)
{
	const uint32_t q[3] = { y, z, w };
	auto byte = [&](int i) { return (int)((q[i / 4] >> (8 * (i % 4))) & 0xff); };
	if constexpr (j < 4) { sc = byte(j) & 63; mn = byte(j + 4) & 63; }
	else { sc = (byte(j + 4) & 0xF) | ((byte(j - 4) >> 6) << 4); mn = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4); }
}

// the scale (d*sc) and the negated minimum (-dmin*mn) of sub-block 2c + hi of one row, as half2 pairs
template <int c> static __device__ __forceinline__ void q4k_mma_row_scales(const uint4 m, const int hi, half2 &s2, half2 &nm2)
{
	int sc0, mn0, sc1, mn1;
	q4k_mma_scale_min<2 * c>(m.y, m.z, m.w, sc0, mn0);
	q4k_mma_scale_min<2 * c + 1>(m.y, m.z, m.w, sc1, mn1);
	const int sc = hi ? sc1 : sc0, mn = hi ? mn1 : mn0;
	const float2 df = __half22float2(*(const half2 *)&m.x);   // (d, dmin)
	s2 = __float2half2_rn(df.x * sc);
	nm2 = __float2half2_rn(-df.y * mn);
}

// nibble pair l of an A word -> half2 (q0, q1) * s - m: (w >> 4l) & 0x000f000f | 0x64006400 is half2 (1024 + q0, 1024 + q1)
template <int l> static __device__ __forceinline__ half2 q4k_mma_pair(const uint32_t w, const half2 s2, const half2 nm2)
{
	const uint32_t u = ((w >> (4 * l)) & 0x000f000fu) | 0x64006400u;
	const half2 h = __hsub2(*(const half2 *)&u, __float2half2_rn(1024.0f));
	return __hfma2(h, s2, nm2);
}

// The activation x[B][K] (Float32) for q4k_mma_kernel: per row and superblock of K the exponent e of its largest magnitude (xe[B][K/256]; clamped to
// [-126, 126]: 2^-e and 2^e are normal floats) and the values times 2^-e (largest in [1, 2)) in fp16 (xh[B][K]); and y[B][N] zeroed for the
// product's sums. Grid (K/256, B), one warp a block.
static __global__ void __launch_bounds__(32) q4k_mma_stage_x(const float *__restrict__ x, half *__restrict__ xh, int *__restrict__ xe, float *__restrict__ y,
                                                             const int K, const int N)
{
	const int per = (N + gridDim.x - 1) / gridDim.x;
	for (int n = blockIdx.x * per + threadIdx.x; n < min(N, (int)(blockIdx.x + 1) * per); n += 32) y[(size_t)blockIdx.y * N + n] = 0.0f;
	const size_t o = (size_t)blockIdx.y * K + (size_t)blockIdx.x * 256 + threadIdx.x * 8;
	const float4 a = *(const float4 *)(x + o), b = *(const float4 *)(x + o + 4);
	int m = __float_as_int(fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)))));
#pragma unroll
	for (int s = 16; s > 0; s >>= 1) m = max(m, __shfl_xor_sync(0xffffffff, m, s));   // (non-negative floats order as their bits; NaN above infinity)
	const int e = min(max(((m >> 23) & 0xff) - 127, -126), 126);
	const float s = __int_as_float((127 - e) << 23);
	half2 h[4] = { __floats2half2_rn(a.x * s, a.y * s), __floats2half2_rn(a.z * s, a.w * s), __floats2half2_rn(b.x * s, b.y * s), __floats2half2_rn(b.z * s, b.w * s) };
	*(uint4 *)(xh + o) = *(const uint4 *)h;
	if (threadIdx.x == 0) xe[(size_t)blockIdx.y * (K / 256) + blockIdx.x] = e;
}

// y[B][N] (+)= x[B][K] W^T for B <= 8 NT. A block: WARPS warps of MT m16 tiles each, rpt consecutive groups of WARPS*MT*16 rows (blockIdx.x), the
// slice of one superblock of K (blockIdx.y). Its slice of x (q4k_mma_stage_x) is staged in shared memory once and serves all its row groups; each
// warp streams its weight tiles with the next tile's loads in flight. The slices' sums are added into y with atomicAdd (y zeroed by q4k_mma_stage_x).
// blockDim (32, WARPS) (mma.cuh's tiles index lanes by threadIdx.x). N: a multiple of WARPS*MT*16. Dynamic shared memory: q4k_mma_smem().
//
// ORIG (round 34): the weight as ggml holds it (block_q4_K rows, no repacking: the same memory serves ggml's MMVQ/MMQ, so a model whose products
// use both needs it once). Lane (g, t) of 64-column chunk c reads, of rows g and g+8, the bytes 4t..4t+3 and 16+4t..16+4t+3 of the chunk's 32
// quant bytes (4-byte loads; a warp reads whole 32-byte sectors): the low nibbles of word w are the columns L = 64c + 4t + 16w + {0..3} (sub-block
// 2c), the high nibbles L + 32 (sub-block 2c + 1). mma step s takes word s % 2, low nibbles for s < 2, high for s >= 2: A x[0], x[1] (rows g,
// g+8) are the columns (L, L+2), x[2], x[3] (L+1, L+3) (nibble pairs 0 and 2, or 1 and 3), and its B fragment the activation's L..L+3 permuted
// alike. The activation rows in shared memory are 256 + 16 halves apart: the 8-byte B loads of a half-warp (4 rows, 4 lanes t) are conflict free.
template <int NT, bool ORIG = false> static inline size_t q4k_mma_smem(int G = 1) { return (size_t)NT * 8 * (G * 256 + (ORIG ? 16 : 8)) * 2 + (size_t)NT * 8 * 4 * G; }

template <int MT, int NT, int WARPS, bool H, int MINB, bool ORIG = false>
static __global__ void __launch_bounds__(WARPS * 32, MINB) q4k_mma_kernel(const uint4 *__restrict__ qw, const half *__restrict__ xh, const int *__restrict__ xe,
                                                                         float *__restrict__ y, const int K, const int N, const int B, const int rpt,
                                                                         float *__restrict__ part = nullptr, const int G = 1)
{
	const int sb_slice = G;   // (round 101) superblocks a block's K slice: the ordered sums' partials G times fewer
	using namespace ggml_cuda_mma;
	extern __shared__ __align__(16) half xs[];
	const int stride = sb_slice * 256 + (ORIG ? 16 : 8);   // halves; repacked: bytes = 16 mod 128, the 8-lane phases of the 8-byte B loads are conflict free
	int *xexp = (int *)(xs + NT * 8 * stride);   // per activation row: the largest magnitude's bits, then its exponent
	const uint4 *__restrict__ meta = qw + (size_t)N * K / 32;
	const int lane = threadIdx.x, warp = threadIdx.y, g = lane / 4, t = lane % 4, tid = warp * 32 + lane;
	const int nsb = K / 256, nc = K / 64;
	const int kslice = ORIG ? blockIdx.x : blockIdx.y, rgroup = ORIG ? blockIdx.y : blockIdx.x;   // (ORIG: the K slices of a row group run together)
	const int sb0 = kslice * sb_slice, sbn = min(sb_slice, nsb - sb0);
	const int rg0 = rgroup * rpt, nr = min(rpt, N / (16 * MT * WARPS) - rg0);
	auto tile_of = [&](int r) { return ((rg0 + r) * WARPS + warp) * MT; };

	uint4 wq[MT][4], mq[MT][2];
	auto load_sb = [&](int it, uint4 (&w)[MT][4], uint4 (&m)[MT][2]) {
		const int tile0 = tile_of(it / sbn), sb = it % sbn;
		if constexpr (ORIG) {
#pragma unroll
			for (int mt = 0; mt < MT; mt++) {
				const uint8_t *b0 = (const uint8_t *)qw + ((size_t)((tile0 + mt) * 16 + g) * nsb + sb0 + sb) * 144, *b1 = b0 + (size_t)8 * nsb * 144;
				m[mt][0] = __ldg((const uint4 *)b0);
				m[mt][1] = __ldg((const uint4 *)b1);
#pragma unroll
				for (int c = 0; c < 4; c++) {
					const uint2 u0 = __ldg((const uint2 *)(b0 + 16 + 32 * c + 8 * t)), u1 = __ldg((const uint2 *)(b1 + 16 + 32 * c + 8 * t));
					w[mt][c] = make_uint4(u0.x, u0.y, u1.x, u1.y);
				}
			}
		} else {
#pragma unroll
			for (int mt = 0; mt < MT; mt++) {
				const uint4 *p = qw + ((size_t)(tile0 + mt) * nc + (size_t)(sb0 + sb) * 4) * 32 + lane;
#pragma unroll
				for (int c = 0; c < 4; c++) w[mt][c] = __ldg(p + c * 32);
				const uint4 *pm = meta + ((size_t)(tile0 + mt) * nsb + sb0 + sb) * 16;
				m[mt][0] = __ldg(pm + g);
				m[mt][1] = __ldg(pm + g + 8);
			}
		}
	};
	load_sb(0, wq, mq);   // (the first weights in flight while the activation is staged)

	// the activation's slice, as q4k_mma_stage_x made it
	for (int i = tid; i < NT * 8 * G; i += WARPS * 32) { const int n = i % (NT * 8), s2 = i / (NT * 8); xexp[i] = n < B && s2 < sbn ? xe[(size_t)n * nsb + sb0 + s2] : 0; }   // (per superblock)
	for (int i = tid; i < NT * 8 * 32 * G; i += WARPS * 32) {   // (32 uint4s a row and superblock)
		const int n = i / (32 * G), k8 = i % (32 * G);
		const uint4 v = n < B && k8 / 32 < sbn ? *(const uint4 *)(xh + (size_t)n * K + (size_t)sb0 * 256 + k8 * 8) : make_uint4(0, 0, 0, 0);
		*(uint4 *)(xs + n * stride + k8 * 8) = v;
	}
	__syncthreads();

	tile<16, 8, float> D[MT][NT];
	float acc[MT][NT][4];   // the slice's superblocks' sums, each scaled by its activation exponent, in order
#pragma unroll
	for (int mt = 0; mt < MT; mt++)
#pragma unroll
		for (int nt = 0; nt < NT; nt++)
#pragma unroll
			for (int l = 0; l < 4; l++) acc[mt][nt][l] = 0.0f;
	for (int it = 0; it < nr * sbn; it++) {
		const int sb = it % sbn;
		uint4 wn[MT][4], mn[MT][2];
		if (it + 1 < nr * sbn) load_sb(it + 1, wn, mn);
#pragma unroll
		for (int c = 0; c < 4; c++) {
			tile<8, 8, half2> Bt[NT][4];
#pragma unroll
			for (int nt = 0; nt < NT; nt++) {
				if constexpr (ORIG) {
#pragma unroll
					for (int s = 0; s < 4; s++) {
						const uint2 v = *(const uint2 *)(xs + (nt * 8 + g) * stride + sb * 256 + c * 64 + 8 * t + 4 * (s % 2) + 32 * (s / 2));
						const uint32_t lo = __byte_perm(v.x, v.y, 0x5410), hi = __byte_perm(v.x, v.y, 0x7632);
						Bt[nt][s].x[0] = *(const half2 *)&lo;
						Bt[nt][s].x[1] = *(const half2 *)&hi;
					}
					continue;
				}
				const half *xb = xs + (nt * 8 + g) * stride + sb * 256 + c * 64 + 16 * t;
				const uint4 v0 = *(const uint4 *)(xb), v1 = *(const uint4 *)(xb + 8);
				Bt[nt][0].x[0] = *(const half2 *)&v0.x; Bt[nt][0].x[1] = *(const half2 *)&v0.y;
				Bt[nt][1].x[0] = *(const half2 *)&v0.z; Bt[nt][1].x[1] = *(const half2 *)&v0.w;
				Bt[nt][2].x[0] = *(const half2 *)&v1.x; Bt[nt][2].x[1] = *(const half2 *)&v1.y;
				Bt[nt][3].x[0] = *(const half2 *)&v1.z; Bt[nt][3].x[1] = *(const half2 *)&v1.w;
			}
#pragma unroll
			for (int mt = 0; mt < MT; mt++) {
				half2 s0, m0, s1, m1, s0h, m0h, s1h, m1h;   // (ORIG: rows g and g+8, sub-blocks 2c (s0, s1) and 2c + 1 (s0h, s1h))
				const int hsel = ORIG ? 0 : t >> 1;
				if (c == 0) { q4k_mma_row_scales<0>(mq[mt][0], hsel, s0, m0); q4k_mma_row_scales<0>(mq[mt][1], hsel, s1, m1); }
				if (c == 1) { q4k_mma_row_scales<1>(mq[mt][0], hsel, s0, m0); q4k_mma_row_scales<1>(mq[mt][1], hsel, s1, m1); }
				if (c == 2) { q4k_mma_row_scales<2>(mq[mt][0], hsel, s0, m0); q4k_mma_row_scales<2>(mq[mt][1], hsel, s1, m1); }
				if (c == 3) { q4k_mma_row_scales<3>(mq[mt][0], hsel, s0, m0); q4k_mma_row_scales<3>(mq[mt][1], hsel, s1, m1); }
				if constexpr (ORIG) {
					if (c == 0) { q4k_mma_row_scales<0>(mq[mt][0], 1, s0h, m0h); q4k_mma_row_scales<0>(mq[mt][1], 1, s1h, m1h); }
					if (c == 1) { q4k_mma_row_scales<1>(mq[mt][0], 1, s0h, m0h); q4k_mma_row_scales<1>(mq[mt][1], 1, s1h, m1h); }
					if (c == 2) { q4k_mma_row_scales<2>(mq[mt][0], 1, s0h, m0h); q4k_mma_row_scales<2>(mq[mt][1], 1, s1h, m1h); }
					if (c == 3) { q4k_mma_row_scales<3>(mq[mt][0], 1, s0h, m0h); q4k_mma_row_scales<3>(mq[mt][1], 1, s1h, m1h); }
				}
				const uint32_t ws[4] = { wq[mt][c].x, wq[mt][c].y, wq[mt][c].z, wq[mt][c].w };
				tile<16, 8, half2> Dh[NT / 2 > 0 ? NT / 2 : 1];   // H: fp16 sums of one 64-column chunk, 16 activation rows a tile
#pragma unroll
				for (int s = 0; s < 4; s++) {
					tile<16, 8, half2> A;
					if constexpr (ORIG) {
						const uint32_t w0 = ws[s % 2], w1 = ws[2 + s % 2];   // rows g and g+8, word s % 2
						if (s < 2) {
							A.x[0] = q4k_mma_pair<0>(w0, s0, m0); A.x[1] = q4k_mma_pair<0>(w1, s1, m1);
							A.x[2] = q4k_mma_pair<2>(w0, s0, m0); A.x[3] = q4k_mma_pair<2>(w1, s1, m1);
						} else {
							A.x[0] = q4k_mma_pair<1>(w0, s0h, m0h); A.x[1] = q4k_mma_pair<1>(w1, s1h, m1h);
							A.x[2] = q4k_mma_pair<3>(w0, s0h, m0h); A.x[3] = q4k_mma_pair<3>(w1, s1h, m1h);
						}
					} else {
					A.x[0] = q4k_mma_pair<0>(ws[s], s0, m0);
					A.x[1] = q4k_mma_pair<1>(ws[s], s1, m1);
					A.x[2] = q4k_mma_pair<2>(ws[s], s0, m0);
					A.x[3] = q4k_mma_pair<3>(ws[s], s1, m1);
					}
					if constexpr (H) {
#pragma unroll
						for (int np = 0; np < NT / 2; np++) {
							tile<16, 8, half2> Bh;   // rows of Bh are activation rows: x[0], x[2] for g, x[1], x[3] for g + 8
							Bh.x[0] = Bt[2 * np][s].x[0]; Bh.x[1] = Bt[2 * np + 1][s].x[0];
							Bh.x[2] = Bt[2 * np][s].x[1]; Bh.x[3] = Bt[2 * np + 1][s].x[1];
							mma(Dh[np], A, Bh);
						}
					} else {
#pragma unroll
						for (int nt = 0; nt < NT; nt++) mma(D[mt][nt], A, Bt[nt][s]);
					}
				}
				if constexpr (H) {
#pragma unroll
					for (int np = 0; np < NT / 2; np++) {
						const float2 a = __half22float2(Dh[np].x[0]), b = __half22float2(Dh[np].x[1]);
						const float2 e = __half22float2(Dh[np].x[2]), f = __half22float2(Dh[np].x[3]);
						D[mt][2 * np].x[0] += a.x; D[mt][2 * np].x[1] += a.y; D[mt][2 * np].x[2] += b.x; D[mt][2 * np].x[3] += b.y;
						D[mt][2 * np + 1].x[0] += e.x; D[mt][2 * np + 1].x[1] += e.y; D[mt][2 * np + 1].x[2] += f.x; D[mt][2 * np + 1].x[3] += f.y;
					}
				}
			}
		}
		if (G == 1) {   // one superblock a slice (atomicAdd's sums; the ordered ones of one superblock): its sums, unscaled, into y as they are
			const int tile0 = tile_of(it);
#pragma unroll
			for (int mt = 0; mt < MT; mt++)
#pragma unroll
				for (int nt = 0; nt < NT; nt++)
#pragma unroll
					for (int l = 0; l < 4; l++) {
						const int row = (tile0 + mt) * 16 + D[mt][nt].get_i(l), col = nt * 8 + D[mt][nt].get_j(l);
						if (col < B) {
							const float v = D[mt][nt].x[l] * __int_as_float((127 + xexp[col]) << 23);
							if (part) part[((size_t)kslice * B + col) * N + row] = v;
							else atomicAdd(y + (size_t)col * N + row, v);
						}
						D[mt][nt].x[l] = 0.0f;
					}
		} else {   // the superblock done: its sums scaled (exact: a power of two) into the slice's; the slice done: those into y
			const int tile0 = tile_of(it / sbn);
#pragma unroll
			for (int mt = 0; mt < MT; mt++)
#pragma unroll
				for (int nt = 0; nt < NT; nt++)
#pragma unroll
					for (int l = 0; l < 4; l++) {
						const int col = nt * 8 + D[mt][nt].get_j(l);
						acc[mt][nt][l] += D[mt][nt].x[l] * __int_as_float((127 + xexp[sb * NT * 8 + col]) << 23);
						D[mt][nt].x[l] = 0.0f;
						if (sb == sbn - 1) {
							const int row = (tile0 + mt) * 16 + D[mt][nt].get_i(l);
							if (col < B) {
								if (part) part[((size_t)kslice * B + col) * N + row] = acc[mt][nt][l];
								else atomicAdd(y + (size_t)col * N + row, acc[mt][nt][l]);
							}
							acc[mt][nt][l] = 0.0f;
						}
					}
		}
		if (it + 1 < nr * sbn) {
#pragma unroll
			for (int mt = 0; mt < MT; mt++) {
#pragma unroll
				for (int c = 0; c < 4; c++) wq[mt][c] = wn[mt][c];
				mq[mt][0] = mn[mt][0]; mq[mt][1] = mn[mt][1];
			}
		}
	}
}

// y[B][N] = the sum of part[S][B][N] over its S slices in slice order (q4k_mma_kernel's deterministic form). One thread an element.
static __global__ void q4k_mma_reduce(const float *__restrict__ part, float *__restrict__ y, const int S, const int BN)
{
	const int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= BN) return;
	float acc = 0.0f;
	for (int s = 0; s < S; s++) acc += part[(size_t)s * BN + e];
	y[e] = acc;
}

// whether the Q4_K rows [R0, R1) of w (K columns) are within the kernel's range: no dequantised value beyond 256 in magnitude (fp16)
static inline bool q4k_mma_in_range(const block_q4_K *w, int64_t K, int64_t R0, int64_t R1)
{
	const int64_t nb = K / 256;
	for (int64_t r = R0; r < R1; r++) for (int64_t sb = 0; sb < nb; sb++) {
		const block_q4_K &b = w[r * nb + sb];
		ggml_fp16_t dd[2];
		memcpy(dd, &b, 4);   // (d, dmin)
		const float d = fabsf(ggml_fp16_to_fp32(dd[0])), dm = fabsf(ggml_fp16_to_fp32(dd[1]));
		for (int j = 0; j < 8; j++) {
			const uint8_t *q = b.scales;
			const int sc = j < 4 ? q[j] & 63 : (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
			const int mn = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
			if (!(d * sc * 15 + dm * mn <= 256.0f)) return false;
		}
	}
	return true;
}
