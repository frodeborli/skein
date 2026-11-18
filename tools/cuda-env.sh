# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: . tools/cuda-env.sh [site-packages dir]   - puts the CUDA 12 libraries of the nvidia pip packages (cudnn, cufft, cublas, cuda_runtime,
# curand) on LD_LIBRARY_PATH (the pjrt backend's XLA CUDA plugin loads them).
site=${1:-${NVIDIA_SITE:-$HOME/vllm-env/lib/python3.12/site-packages}}
for d in cudnn cufft cublas cuda_runtime curand; do LD_LIBRARY_PATH=$site/nvidia/$d/lib:${LD_LIBRARY_PATH:-}; done
export LD_LIBRARY_PATH
