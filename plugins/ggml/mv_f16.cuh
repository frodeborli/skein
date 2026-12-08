// SPDX-License-Identifier: MIT OR Apache-2.0
// A Float16, BFloat16 or Float32 weight of few rows times 2 to 16 Float32 activation rows (ternary round 7): y[M][N] = x[M][K] w[N][K]^T, each product
// w x in Float32 (a 16-bit weight widened exactly, the activation as it is) and summed in Float32 in a fixed order (deterministic). ggml-cuda gives
// such a product to its tile kernel (mmf.cu), one block per 32 weight rows: Qwen3.5's joined in_proj_a/b (96 rows, K 5120) ran on 3 blocks of a
// 3090's 82 SMs, 28 us for 1 MB at 8 rows. Here K is split into slices as well (grid: 32-row groups x slices): a block puts its slice of the
// activation in shared memory once for its 32 rows (8 warps of 4 rows, a lane 8 values of a 256-value tile), and the slices' sums are added
// in slice order by a second kernel. Needs K a multiple of 8 and rows 16-byte aligned.
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>

// the 8 values of row n from k (Float16, BFloat16 or Float32) as Float32
static __device__ __forceinline__ void mv16_widen(const uint4 &u, float f[8], const half *)
{
	const half2 *h = (const half2 *)&u;
#pragma unroll
	for (int j = 0; j < 4; j++) { const float2 v = __half22float2(h[j]); f[2 * j] = v.x; f[2 * j + 1] = v.y; }
}
static __device__ __forceinline__ void mv16_widen(const uint4 &u, float f[8], const __nv_bfloat16 *)
{
	const uint32_t *p = (const uint32_t *)&u;   /* (a BFloat16 is the high half of its Float32) */
#pragma unroll
	for (int j = 0; j < 4; j++) { f[2 * j] = __uint_as_float(p[j] << 16); f[2 * j + 1] = __uint_as_float(p[j] & 0xffff0000u); }
}

template <typename T> static __device__ __forceinline__ void mv16_load(const T *w, size_t at, bool in, float f[8])
{
	mv16_widen(in ? __ldcs((const uint4 *)(w + at)) : make_uint4(0, 0, 0, 0), f, w);
}
static __device__ __forceinline__ void mv16_load(const float *w, size_t at, bool in, float f[8])
{
	const float4 a = in ? __ldcs((const float4 *)(w + at)) : make_float4(0, 0, 0, 0), b = in ? __ldcs((const float4 *)(w + at) + 1) : make_float4(0, 0, 0, 0);
	f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

#define MV16_THREADS 256
#define MV16_TILE 256
// part[S][M][N] (S = gridDim.y; y itself where S is 1): the sums of K slice blockIdx.y (slice values, a multiple of MV16_TILE) for weight rows
// 32 blockIdx.x .. + 31. MB: the most activation rows (M <= MB)
template <typename T, int MB> static __global__ void __launch_bounds__(MV16_THREADS) skein_mv16_kernel(const T *__restrict__ w, const float *__restrict__ x,
                                                                                                  float *__restrict__ part, const int K, const int N, const int M, const int slice)
{
	__shared__ __align__(16) float xs[MB][MV16_TILE];
	const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, n0 = blockIdx.x * 32 + warp * 4;
	const int k0 = blockIdx.y * slice, k1 = min(K, k0 + slice);
	float acc[4][MB];
#pragma unroll
	for (int r = 0; r < 4; r++)
#pragma unroll
		for (int m = 0; m < MB; m++) acc[r][m] = 0.0f;
	for (int kt = k0; kt < k1; kt += MV16_TILE) {
		__syncthreads();
		for (int i = tid; i < M * MV16_TILE; i += MV16_THREADS) {
			const int m = i / MV16_TILE, k = kt + i % MV16_TILE;
			xs[m][i % MV16_TILE] = k < k1 ? __ldg(x + (size_t)m * K + k) : 0.0f;
		}
		__syncthreads();
		const int k = kt + lane * 8;
		if (k >= k1) continue;
		float wf[4][8];
#pragma unroll
		for (int r = 0; r < 4; r++) mv16_load(w, (size_t)(n0 + r) * K + k, n0 + r < N, wf[r]);
#pragma unroll
		for (int m = 0; m < MB; m++) {
			if (m >= M) continue;   /* (continue, not break: the loop unrolled, acc in registers) */
			const float4 a = *(const float4 *)&xs[m][lane * 8], b = *(const float4 *)&xs[m][lane * 8 + 4];
#pragma unroll
			for (int r = 0; r < 4; r++) {
				float s = acc[r][m];
				s = fmaf(wf[r][0], a.x, s); s = fmaf(wf[r][1], a.y, s); s = fmaf(wf[r][2], a.z, s); s = fmaf(wf[r][3], a.w, s);
				s = fmaf(wf[r][4], b.x, s); s = fmaf(wf[r][5], b.y, s); s = fmaf(wf[r][6], b.z, s); s = fmaf(wf[r][7], b.w, s);
				acc[r][m] = s;
			}
		}
	}
#pragma unroll
	for (int r = 0; r < 4; r++)
#pragma unroll
		for (int m = 0; m < MB; m++) {
			if (m >= M) continue;
			float v = acc[r][m];
#pragma unroll
			for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
			if (lane == 0 && n0 + r < N) part[((size_t)blockIdx.y * M + m) * N + n0 + r] = v;
		}
}

// y[i] = the sum of part[S][i] in slice order (i < MN)
static __global__ void skein_mv16_sum(const float *__restrict__ part, float *__restrict__ y, const int S, const int MN)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= MN) return;
	float v = 0.0f;
	for (int s = 0; s < S; s++) v += part[(size_t)s * MN + i];
	y[i] = v;
}

// the K slices: about two blocks an SM over the 32-row groups, a slice at least one tile
static inline int skein_mv16_slices(int K, int N, int nsm)
{
	const int groups = (N + 31) / 32, tiles = (K + MV16_TILE - 1) / MV16_TILE;
	return std::max(1, std::min(tiles, (2 * nsm + groups - 1) / groups));
}

// y[M][N] = x w^T; part: room for S M N floats (S = skein_mv16_slices()), unused when S is 1
template <typename T> static inline void skein_mv16(const T *w, const float *x, float *y, float *part, int K, int N, int M, int S, cudaStream_t st)
{
	const int tiles = (K + MV16_TILE - 1) / MV16_TILE, slice = (tiles + S - 1) / S * MV16_TILE;
	S = (K + slice - 1) / slice;
	float *out = S == 1 ? y : part;
	const dim3 grid((unsigned)((N + 31) / 32), (unsigned)S);
	if (M <= 4) skein_mv16_kernel<T, 4><<<grid, MV16_THREADS, 0, st>>>(w, x, out, K, N, M, slice);
	else if (M <= 8) skein_mv16_kernel<T, 8><<<grid, MV16_THREADS, 0, st>>>(w, x, out, K, N, M, slice);
	else skein_mv16_kernel<T, 16><<<grid, MV16_THREADS, 0, st>>>(w, x, out, K, N, M, slice);
	if (S > 1) skein_mv16_sum<<<(unsigned)((M * N + 255) / 256), 256, 0, st>>>(part, y, S, M * N);
}
