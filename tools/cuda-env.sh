# usage: . tools/cuda-env.sh [site-packages dir]   - puts the CUDA 12 libraries of the nvidia pip packages (cudnn, cufft, cublas, cuda_runtime,
# curand) on LD_LIBRARY_PATH and selects the CUDA build of ONNX Runtime from ~/.cache/buffers-onnx (SKEIN_ONNXRUNTIME_LIBRARY).
site=${1:-${NVIDIA_SITE:-$HOME/vllm-env/lib/python3.12/site-packages}}
for d in cudnn cufft cublas cuda_runtime curand; do LD_LIBRARY_PATH=$site/nvidia/$d/lib:${LD_LIBRARY_PATH:-}; done
export LD_LIBRARY_PATH
SKEIN_ONNXRUNTIME_LIBRARY=$(ls "${ONNXRUNTIME_CACHE:-$HOME/.cache/buffers-onnx}"/onnxruntime-linux-*-gpu_cuda12-[0-9]*/lib/libonnxruntime.so 2>/dev/null | head -1)
export SKEIN_ONNXRUNTIME_LIBRARY
