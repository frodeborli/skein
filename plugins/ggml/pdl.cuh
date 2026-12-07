// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
/* (ternary round 3) The plugin's own kernels launched as ggml launches its own: with programmatic dependent launch where ggml uses it (Hopper and
 * later, GGML_CUDA_PDL not 0: ggml_cuda_kernel_can_use_pdl()), so that a kernel's launch overlaps the end of the one before it. Each kernel launched
 * this way calls ggml_cuda_pdl_sync() before it reads or writes global memory, and takes its pointers without __restrict__ (a restricted load
 * may be moved above the wait, as ggml's GGML_CUDA_RESTRICT says). Before, every own kernel ended ggml's chain of dependent launches: bonsai-2 27B decode on the RTX
 * PRO 6000 trailed llama.cpp by what llama.cpp loses without it (GGML_CUDA_PDL=0: 119.8 -> 112.7 tok/s at B = 1) */
#include "common.cuh"
#include <utility>
template <typename K, typename... A> static inline void skein_launch(K kernel, dim3 grid, dim3 block, size_t shmem, cudaStream_t st, A &&...args)
{
	ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(grid, block, shmem, st), std::forward<A>(args)...);
}
