# pjrt backend: notes

## Setup (round 19)

- The plugin: XLA's CUDA PJRT plugin from the `jax-cuda12-pjrt` wheel (0.12.0.1, `jax_plugins/xla_cuda12/xla_cuda_plugin.so`), with the CUDA 12.9 / cuDNN 9.28
  libraries of the `jax-cuda12-plugin[with-cuda]` wheels (nvidia-*-cu12), in a venv on /home-lvm (`/home-lvm/frode/pjrt-venv`; nothing system-wide, XLA not built).
  The 3090's driver is 570.211 (CUDA 12.8): XLA reports "Driver 12.8, Runtime 12.9" and runs (the runtime's minor-version compatibility).
- Its PJRT C API is 0.116; `third_party/pjrt_c_api.h` is openxla/xla's header at that version (commit 0bfeeb47). The backend refuses a plugin of another major
  version or an older minor (the structs grow at the end: a newer minor is fine).
- `SKEIN_PJRT_PLUGIN=<file>` (php-skein: the INI setting `skein.pjrt_plugin`) turns the backend on (the client is made on first use; it starts the GPU). XLA does not preallocate memory here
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

## Round 20: training speed

Profile of the round-19 LoRA step (nsys; XLA's command buffers off, `XLA_FLAGS=--xla_gpu_enable_command_buffer=`, so that every kernel is traced; 40 steps):
the GPU did 160 ms of work per step, PyTorch's 166 ms (its kernels: the same cuBLAS / CUTLASS SIMT sgemm, 75 % of the time on both sides: F32 products
at 'highest' are SIMT kernels, not tensor cores). The step took 245 ms: 62 ms were the arguments, uploaded and waited for one by one: the 32 key/value
caches of forward() (1 MiB each, zero) and ~400 scalars (every scalar of the program is an argument, and each upload waited for its copy), and 10-20 ms
the launch.

| kernels per LoRA step (Float32, 'highest') | round 19 | round 20 | PyTorch |
|---|---|---|---|
| GPU time | 160 ms | 161 ms | 166 ms |
| cutlass simt sgemm 256x128 nn | 40 ms (25 %) | 41 ms | 50 ms (30 %) |
| ampere sgemm 128x64 tn | 31 ms (19 %) | 44 ms | 37 ms (22 %) |
| ampere sgemm 128x128 tn | 27 ms (17 %) | 14 ms | 30 ms (18 %) |
| gemm_fusion_dot (XLA's Triton GEMM: the logits' product, 128256 wide) | 16 ms (10 %) | 15 ms | (in the sgemms) |
| arguments (host) | 62 ms | 0.5 ms | |
| launch (host) | 10-20 ms | 7-10 ms | |

What changed:
- forward() of a model for training has no key/value caches: the tokens attend to each other with attention()'s `causal` attribute (the same attention;
  a new attribute of the named operation, decomposed elsewhere), recurrent states start as constant zeros (Qwen3.5); its only input is `tokens`.
- A scalar argument stays on the device while its value is the same (`plan.sbuf`); the read-only weights were shared already.
- attention and attention_grad (the new named operation grad() writes for attention: dq, dk, dv) are claimed for Float16 / BFloat16 and become XLA's cuDNN
  fused attention, `__cudnn$fmhaSoftmax` (training: with the softmax statistics) and `__cudnn$fmhaSoftmaxBackward`, the backend config of JAX's
  `dot_product_attention(implementation='cudnn')` (XLA 0.12 / jax 0.12.0, layout BNTH). cuDNN's fused attention has no Float32: the Float32 LoRA runs
  the decomposition still (its attention is ~5 % of the step). Within attention's tolerance (tests/pjrt/fmha.phpt).
- Not done: buffer donation of the parameters and moments (the step's outputs replace its inputs; donation would save their second copy, 3 x 6.8 MB
  here: nothing at this size, and a donated input tensor becomes invalid for its holder: a change of meaning for the caller).

| LoRA, Llama 3.2 1B, 300 steps of 512 tokens | tokens/s | of PyTorch's | max \|loss - PyTorch (same precision)\| | peak memory |
|---|---|---|---|---|
| PyTorch + PEFT, Float32, TF32 off | 3009 | | | 7404 MiB |
| Skein on XLA, 'highest' (round 19) | 2006 | 67 % | 2.8e-4 | 7036 MiB |
| Skein on XLA, 'highest' (round 20) | 2970 | 99 % | 2.8e-4 (mean 4.9e-5) | 6903 MiB |
| PyTorch + PEFT, TF32 on | 4239 | | | 7404 MiB |
| Skein on XLA, 'default' (round 19) | 2568 | 61 % | | 6972 MiB |
| Skein on XLA, 'default' (round 20) | 4331 | 102 % | 1.4e-3 (PyTorch's own TF32 curve is 1.1e-3 from its Float32 one) | 6903 MiB |

The compile time of a stage is in the placement report (`compile_ms`) and in SKEIN_PJRT_TRACE; the LoRA step compiles in 55 s ('highest') and 23 s ('default'),
and loads from the disk cache in 0.4-0.6 s.

## Round 21: BF16, full fine-tuning, donation

**BF16 LoRA** (Llama 3.2 1B, the same run; PEFT's standard path: the base loaded in bfloat16, the adapters Float32 (`autocast_adapter_dtype`), the
cross-entropy of the logits cast to Float32; Skein: `load($dir, DType::BFloat16)` with `Lora`, the adapters' products in Float32 cast to the
base's dtype as PEFT does). cuDNN's fused attention is claimed (forward and backward).

| | tokens/s | max \|loss - PyTorch bf16\| (mean) | max \|loss - PyTorch Float32\| | peak memory |
|---|---|---|---|---|
| PyTorch 2.11 + PEFT, bf16 | 5564 | | 2.6e-2 | 3985 MiB allocated |
| Skein on XLA, bf16 | 8041 (145 %) | 2.6e-2 (2.6e-3) | 4.7e-3 | 3580 MiB |

The bf16 curves differ by what bf16 itself does: PyTorch's bf16 curve is 2.6e-2 from its Float32 one. XLA keeps the unrounded value inside a
fusion (excess precision), PyTorch rounds after every operation: Skein's bf16 curve is closer to the Float32 one (4.7e-3).

**Full fine-tuning in BF16 mixed precision** (SmolLM2-135M, 200 steps of 512 tokens of tiny Shakespeare, AdamW lr 1e-4; PyTorch: Float32 master
weights and torch.autocast(bfloat16); Skein: `Parameters` (Float32) and `CausalLM::$productDtype = BFloat16`, the linear layers' products in
BFloat16 as autocast has them, the rest Float32):

| | tokens/s | max \|loss - PyTorch\| (mean) | peak memory |
|---|---|---|---|
| PyTorch, autocast bf16 | 2865 | | 3100 MiB allocated |
| Skein on XLA | 8581 | 5.3e-3 (1.5e-3) | 3398 MiB |
| Skein on XLA, computeInto (donation) | 9020 | 5.3e-3 | 2336 MiB |

**Donation**: computeInto() with a destination that is also an input is an in-place update (its results are those of a computation that
finished before anything was written); there the backend gives that argument's buffer to the result (`tf.aliasing_output` on the argument, an
executable per aliasing pattern, `non_donatable_input_indices` without it). The full fine-tune's parameters and moments (1.6 GB) are then not
held twice: peak 3398 -> 2336 MiB (-31 %), below PyTorch's. No new API: the donation is invisible but in memory.

**Graph::stats()**: compile_ms, plan cache hits, runs and ms per run of each compiled plan, and the backend's own: pjrt says whether the
executable came from its disk cache, XLA's own time, the number of donating variants.

## What PJRT gives that is not used yet

- Sharding and several devices: compile options with `num_partitions` / `num_replicas` > 1, `use_spmd_partitioning`, and `mhlo.sharding` attributes on the
  module's arguments and results (GSPMD / Shardy); `PJRT_LoadedExecutable_Execute` over several devices' argument lists. Data parallel training (replicas and
  an all-reduce of the gradients) and tensor parallel layers are the natural first uses.
- Other plugins through the same C API: ROCm (`jax-rocm-pjrt`), TPU (`libtpu`), Intel/Apple (Metal) plugins: no code here is CUDA-specific; the device kind
  comes from the plugin's platform name.
- Asynchronous execution (events, `run_async`), donation of input buffers (in-place parameter updates: the optimizer's outputs could reuse its inputs),
  memory spaces (host offloading), layouts, cross-host transfers.
