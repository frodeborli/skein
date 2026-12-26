// SPDX-License-Identifier: MIT OR Apache-2.0
// (compiler 4) the plugin's own kernels' device memory: a scratch buffer, a cuBLAS handle of theirs. A failure for memory is noted on the thread
// (cublas_ready.cu), and the run that hit it fails as out of memory (run_plan(), backend.cpp), not as "the graph failed": a full card during a run
// is a doesn't-fit the sizing knows, whatever kernel found it.
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
int skein_dev_malloc(void **p, size_t n);   /* cudaMalloc; on a failure 1, *p null, the error cleared and noted */
void skein_dev_oom_note(void);              /* a failure for memory that was not skein_dev_malloc's (cublasCreate) */
int skein_dev_oom_take(void);               /* 1 if a failure was noted on this thread since the last call; clears it */
#ifdef __cplusplus
}
#endif
