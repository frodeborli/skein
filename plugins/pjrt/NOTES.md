# pjrt backend: notes

## Setup (round 19)

- The plugin: XLA's CUDA PJRT plugin from the `jax-cuda12-pjrt` wheel (0.12.0.1, `jax_plugins/xla_cuda12/xla_cuda_plugin.so`), with the CUDA 12.9 / cuDNN 9.28
  libraries of the `jax-cuda12-plugin[with-cuda]` wheels (nvidia-*-cu12), in a venv on /home-lvm (`/home-lvm/frode/pjrt-venv`; nothing system-wide, XLA not built).
  The 3090's driver is 570.211 (CUDA 12.8): XLA reports "Driver 12.8, Runtime 12.9" and runs (the runtime's minor-version compatibility).
- Its PJRT C API is 0.116; `third_party/pjrt_c_api.h` is openxla/xla's header at that version (commit 0bfeeb47). The backend refuses a plugin of another major
  version or an older minor (the structs grow at the end: a newer minor is fine).
- `SKEIN_PJRT_PLUGIN=<file>` turns the backend on (the client is made on first use; it starts the GPU). XLA does not preallocate memory here
  (client option `preallocate` false; `SKEIN_PJRT_PREALLOCATE=1` for XLA's 75 %). `SKEIN_PJRT_TRACE=1`: compile and load times, peak device memory.
  `TF_CPP_MIN_LOG_LEVEL=3` quiets XLA's own log.
- Compile options: the serialized `CompileOptionsProto` is written by hand (6 bytes: `executable_build_options { num_replicas: 1, num_partitions: 1 }`); an
  empty one aborts XLA (`replica_count > 0`).

## What it does

- Whole programs, static shapes (`SK_BACKEND_STATIC_SHAPES`), translated by `plugins/common/hlo.c` (the iree backend's translation, shared). No named
  operation is claimed: XLA gets the decompositions and fuses them itself. 4-bit tensors are passed as their bytes and unpacked in the module (XLA's host
  layout of U4 is a byte per value). Every named operation is within its contract (tests/pjrt/named_ops.phpt); gradients within 1e-5 of the reference
  (tests/pjrt/grad.phpt).
- Precision of the products: the StableHLO `precision_config` of every `dot_general` (option `precision`: `highest` default, `high`, `default`). XLA's
  default on Ampere is TF32. On the tiny Llama's gradients: `highest` 7.4e-7 from PyTorch Float64 (as the reference backend), `default` 1.3e-3.
- Executables: in memory by a hash of the module text, the plugin file and the device; on disk as serialized executables (`<cache dir>/pjrt/<key>.xla`).
  The LoRA step of Llama 3.2 1B (1.5 MB of StableHLO): compiled in 66 s (`highest`; 20 s at `default`), loaded from the disk cache in 0.4 s.
- Captured tensors that are read-only (a model's mapped weights) are uploaded once, shared by every plan that reads them (a model's step graph with and without
  logits: 4.5 GB on the device for Llama 3.2 1B in Float32, not twice that); results stay on the device (Skein\pjrt\Device; DLPack
  kDLExtDev, id 200 + device) and are passed back without copies (a training loop's parameters and moments).

## Measured (round 19)

LoRA of Llama 3.2 1B (q_proj, v_proj, rank 8, alpha 16; Float32 base from the bf16 checkpoint; AdamW lr 2e-4, no weight decay; tiny Shakespeare, 300 steps
of 512 tokens, batch 1; the same tokens and initial adapter as PyTorch + PEFT):

| | loss step 1 -> 300 | max \|loss - PyTorch\| | tokens/s | peak memory |
|---|---|---|---|---|
| PyTorch 2.11 + PEFT 0.21, Float32 (TF32 off), eager, SDPA | 3.3879 -> 2.6395 | | 3009 | 7404 MiB allocated |
| Skein on XLA, `highest` | 3.3879 -> 2.6396 | 2.8e-4 (mean 4.9e-5) | 2006 (2051 with the cached executable) | 7036 MiB (PJRT peak) |
| Skein on XLA, `default` (TF32) | 3.3879 -> 2.6398 | 7.8e-4 (mean 1.5e-4) | 2568 | 6972 MiB |

Where the time goes against PyTorch (not profiled further yet): attention reaches XLA as its decomposition (a batched product, the mask, softmax, a product),
not as a fused attention kernel (PyTorch: SDPA's flash / memory-efficient kernels); the key/value caches of `forward()` are written and read (a training step
needs no cache).

Inference of the trained model (base + the adapter trained on XLA, merged into the bf16 weights; tests/tools/lora_infer.php): 48 greedy tokens from
"ROMEO:\n" are the same on XLA (`highest`), ggml-vulkan, ggml-cuda and ggml-cpu, and in transformers with the same adapter merged.

## What PJRT gives that is not used yet

- Sharding and several devices: compile options with `num_partitions` / `num_replicas` > 1, `use_spmd_partitioning`, and `mhlo.sharding` attributes on the
  module's arguments and results (GSPMD / Shardy); `PJRT_LoadedExecutable_Execute` over several devices' argument lists. Data parallel training (replicas and
  an all-reduce of the gradients) and tensor parallel layers are the natural first uses.
- Other plugins through the same C API: ROCm (`jax-rocm-pjrt`), TPU (`libtpu`), Intel/Apple (Metal) plugins: no code here is CUDA-specific; the device kind
  comes from the plugin's platform name.
- Asynchronous execution (events, `run_async`), donation of input buffers (in-place parameter updates: the optimizer's outputs could reuse its inputs),
  memory spaces (host offloading), layouts, cross-host transfers.
