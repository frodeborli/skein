// SPDX-License-Identifier: MIT OR Apache-2.0
// (archs round 14) Float32 activations staged in Float16 for a tensor-core product: each row is scaled by a power of two first, so its largest finite
// |x| lands in [2^7, 2^8), and the Float32 result row is scaled back. Exact (powers of two), and the staged operand has Float32's range: an activation
// above 65504 no longer becomes inf, a row of values near 1e-6 is lifted out of Float16's subnormals and keeps its relative precision. A row without
// a finite nonzero value (all zero, or only inf and NaN) is not scaled; inf and NaN stay what they are. (llama.cpp rounds unscaled.)
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

/* block b stages row b of x [rows][K] in a [rows][K] (Float16) and sets sc[b] = 2^-s, the factor to apply to the row's Float32 result */
static __global__ void skein_row_scale16(const float *x, __half *a, float *sc, int64_t K)
{
	const float *xr = x + (int64_t)blockIdx.x * K;
	float m = 0.0f;
	for (int64_t j = threadIdx.x; j < K; j += blockDim.x) { const float v = fabsf(xr[j]); if (v <= 3.4028234e38f) m = fmaxf(m, v); }   /* (NaN and inf: not counted) */
	__shared__ float red[32];
	for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
	if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
	__syncthreads();
	m = 0.0f;
	for (int i = 0; i < (int)((blockDim.x + 31) >> 5); i++) m = fmaxf(m, red[i]);
	int s = 0;
	if (m > 0.0f) { int ex; frexpf(m, &ex); s = min(100, max(-120, 8 - ex)); }
	for (int64_t j = threadIdx.x; j < K; j += blockDim.x) a[(int64_t)blockIdx.x * K + j] = __float2half(ldexpf(xr[j], s));
	if (threadIdx.x == 0) sc[blockIdx.x] = ldexpf(1.0f, -s);
}

/* y [rows][N] *= sc[row] */
static __global__ void skein_row_unscale(float *y, const float *sc, int64_t N, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] *= sc[i / N];
}

/* block b scales row b of x [rows][n] by a power of two as skein_row_scale16 does, to Float32 in xs (a Float16 weight's convolution: its kernels round
 * the activation to Float16 as they read it); sc[b] = the factor to apply to the row's result */
static __global__ void skein_row_scale32(const float *x, float *xs, float *sc, int64_t n)
{
	const float *xr = x + (int64_t)blockIdx.x * n;
	float m = 0.0f;
	for (int64_t j = threadIdx.x; j < n; j += blockDim.x) { const float v = fabsf(xr[j]); if (v <= 3.4028234e38f) m = fmaxf(m, v); }
	__shared__ float red[32];
	for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
	if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
	__syncthreads();
	m = 0.0f;
	for (int i = 0; i < (int)((blockDim.x + 31) >> 5); i++) m = fmaxf(m, red[i]);
	int s = 0;
	if (m > 0.0f) { int ex; frexpf(m, &ex); s = min(100, max(-120, 8 - ex)); }
	for (int64_t j = threadIdx.x; j < n; j += blockDim.x) xs[(int64_t)blockIdx.x * n + j] = ldexpf(xr[j], s);
	if (threadIdx.x == 0) sc[blockIdx.x] = ldexpf(1.0f, -s);
}

/* y [N][O][HW] = y sc[sample] + bias[channel] (bias may be null) */
static __global__ void skein_conv_finish(float *y, const float *sc, const float *bias, int O, int64_t HW, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const int64_t po = i / HW;
	y[i] = y[i] * sc[po / O] + (bias ? bias[po % O] : 0.0f);
}
