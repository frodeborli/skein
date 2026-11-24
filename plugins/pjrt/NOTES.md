# pjrt backend: notes

Operations are written here by their name in the operation table (`take`, `scatter_add`, `scan`, ...): the name `$e->op` and `op_schema()` give. Since round 61
each is a class, `Op::Take` being `Skein\Take`; no function of that name exists any more. Notes of earlier rounds keep their wording.

## Setup (round 19)

- The plugin: XLA's CUDA PJRT plugin from the `jax-cuda12-pjrt` wheel (0.12.0.1, `jax_plugins/xla_cuda12/xla_cuda_plugin.so`), with the CUDA 12.9 / cuDNN 9.28
  libraries of the `jax-cuda12-plugin[with-cuda]` wheels (nvidia-*-cu12), in a venv on /home-lvm (`/home-lvm/frode/skein/venvs/pjrt`; nothing system-wide, XLA not built).
  The 3090's driver is 570.211 (CUDA 12.8): XLA reports "Driver 12.8, Runtime 12.9" and runs (the runtime's minor-version compatibility).
- Its PJRT C API is 0.116; `third_party/pjrt_c_api.h` is openxla/xla's header at that version (commit 0bfeeb47). The backend refuses a plugin of another major
  version or an older minor (the structs grow at the end: a newer minor is fine).
- `SKEIN_PJRT_PLUGIN=<file>` (php-skein: the INI setting `skein.pjrt_plugin`) turns the backend on (the client is made on first use; it starts the GPU). XLA does not preallocate memory here
  (client option `preallocate` false; `SKEIN_PJRT_PREALLOCATE=1` for XLA's 75 %). `SKEIN_PJRT_TRACE=1`: compile and load times, peak device memory.
  `TF_CPP_MIN_LOG_LEVEL=3` quiets XLA's own log.
- Compile options: the serialized `CompileOptionsProto` is written by hand (6 bytes: `executable_build_options { num_replicas: 1, num_partitions: 1 }`); an
  empty one aborts XLA (`replica_count > 0`).

## What it does

- Whole programs, static shapes (`SK_BACKEND_STATIC_SHAPES`), translated by `plugins/common/hlo.c` (the translation of the removed iree backend, now used by pjrt alone). No named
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

**Project::stats($graph)** (Graph::stats() before round 60): compile_ms, plan cache hits, runs and ms per run of each compiled plan, and the backend's own: pjrt says whether the
executable came from its disk cache, XLA's own time, the number of donating variants.

## Round 22: determinism, casts, sharding

**Donation is not a numerics difference; XLA's GPU kernels are.** The full fine-tune (above) run twice with the same executable diverges
from step 8 (max 5.3e-3 over 200 steps); the computeInto run (the donating executable) likewise from step 9. Without cuDNN's attention
(SKEIN_PJRT_NO_FMHA=1) it diverges from step 2. With autotuning off (`--xla_gpu_autotune_level=0`) runs still diverge (from step 1-4):
not autotuning but operations that accumulate in a run-dependent order (atomics: the embedding's gradient is a scatter-add, and reductions
XLA splits across blocks). Autotuning explains the other part: the plain and the donating executable are two compiles, and they differed at
step 0 already (3.3750 against 3.3790) because each picked its own GEMM algorithms; with autotuning off both start at 3.3790.

With `XLA_FLAGS=--xla_gpu_deterministic_ops=true` (or `--xla_gpu_exclude_nondeterministic_ops=true`) all four runs (plain and donating,
twice each) are bit-identical over the 200 steps: donation changes nothing. The cost (SmolLM2 full fine-tune, tokens/s):

| | plain | computeInto (donating) |
|---|---|---|
| default (cuDNN attention, nondeterministic) | 8415, 8761 | 9299, 9256 |
| deterministic_ops (the decomposed attention) | 7662, 7679 (-10 %) | 8042, 7976 (-14 %) |
| exclude_nondeterministic_ops | 7265, 7685 | 7948, 7973 |
| no cuDNN attention, nondeterministic | 8889, 8973 | 9820, 9775 |

XLA 0.12's cuDNN attention backward fails at run time under the deterministic flags ("No serialized cuDNN graph with fingerprint"), so the
backend does not claim attention when XLA_FLAGS asks for deterministic ops. XLA_FLAGS is part of the executable cache key now. Determinism
stays XLA's flag (a numerics decision, not a default).

**Casts are honoured by default.** XLA's `xla_allow_excess_precision` (on by default) lets a fusion carry Float32 through a cast to BFloat16
or Float16; the backend now compiles with it off (the compile options' `env_option_overrides`), and the StableHLO emitter rounds every
half-precision result (`exact_half`). A chain of BFloat16 multiplies, adds and exps over 4096 values: 0 differences from the reference
definition, 4096 with XLA's default. SKEIN_PJRT_EXCESS_PRECISION=1 gives XLA's default back (for measurements). The cost and the curves
(200 steps; PyTorch: the runs above):

| | tokens/s, casts honoured | tokens/s, excess precision | max \|loss - PyTorch\| (mean), honoured | the same, excess |
|---|---|---|---|---|
| BF16 LoRA, Llama 3.2 1B | 8161 | 8137 | 9.8e-3 (2.3e-3) | 2.1e-2 (2.5e-3) |
| full fine-tune BF16 mixed, SmolLM2 | 8280 | 8505 | 6.0e-3 (1.8e-3) | 6.4e-3 (1.6e-3) |

No measurable cost on the LoRA, -2.6 % on the full fine-tune (inside its run-to-run range, 8415-8761 above). The reference backend is too slow
for these steps (three steps of the 135M model did not finish in 40 minutes), so "the reference definition" is checked on the elementwise
chain above.

**AdamW::step() updates in place** (computeInto into the parameters' and moments' own tensors): every training loop donates when its tensors are
on the device. The tools now move them there.

| | tokens/s | peak device memory | in use |
|---|---|---|---|
| BF16 LoRA, step() returning new tensors (host adapters) | 8220 | 3238 MiB | 2449 MiB |
| BF16 LoRA, in place, adapters on the device | 8996 (+9 %) | 3478 MiB | 2410 MiB |
| full fine-tune, step() returning new tensors | 8546 | 3396 MiB | 3127 MiB |
| full fine-tune, in place | 9194 (+8 %) | 2228 MiB (-34 %) | 1563 MiB |

The LoRA's peak grows by 240 MiB although less is in use: the plan compiles the plain executable when it is made and the donating one at the
first in-place run, and the second compile's autotuning has the peak (the adapters themselves are 23 MB). Compiling the plain executable only
when a run needs it would remove that.

**Sharding** (SPMD, Shardy). `new Skein\Shard($x, $axes)` is a named operation: x itself, laid out over a device mesh, `$axes` per dimension the
mesh axis it is split along (or null). It is the identity on every backend but this one, with the option `mesh` (`'4'`, `'2x2'`: the axes'
sizes). The module gets `sdy.mesh @mesh = <["a0"=2, "a1"=2]>` and `mhlo.num_partitions`; a shard of an argument (an input or a captured
tensor) is that argument's `sdy.sharding`, a shard that is a result is that result's, any other is an `sdy.sharding_constraint`; arguments
and results without one are whole on every device (`[{}, {}]`, closed). The compile options get num_partitions, `use_spmd_partitioning` and
`use_shardy_partitioner`; XLA's partitioner propagates the layouts and inserts the collectives. A run uploads each argument's block to its
device (a strided view of the host tensor, no copy), executes over the mesh's devices (`num_devices` argument lists), and gathers each result
on the host from its devices' blocks (a whole result: device 0's). The plan checks that every split dimension divides evenly and that the
plugin has the devices. Project::stats() says `partitions`.

Checked: the graphs of `tests/pjrt-cpu/sharding.phpt` (data parallel loss and gradient, a column split, a row split with its all-reduce,
Megatron's SwiGLU MLP (gate and up by columns, down by rows), a 2x2 mesh with a constraint inside) and one data-parallel training step of the
tiny Llama (forward, backward, AdamW; `CausalLM::forward($t, $batch)`, the batch of 8 split over 4 devices by `withInputs()` of `Shard`s of
the tokens and targets). Each module, as the backend writes it (SKEIN_PJRT_DUMP_DIR, with the arguments of its first run), compiled by XLA's
CPU client with 4 host devices (JAX's `xla_force_host_platform_device_count`) and with one, on the same arguments (`tools/spmd_check.py`):

| module | collectives XLA inserted | largest relative difference, 4 devices against 1 |
|---|---|---|
| data parallel: loss and dL/dw | 1 all-reduce | 1.3e-7 |
| column split (result split) | none | 0 |
| row split | 1 all-reduce | 1.2e-7 |
| Megatron MLP | 1 all-reduce | 6.6e-8 |
| 2x2 mesh | 2 all-reduce, 2 collective-permute | 0 |
| tiny Llama training step, batch over 4 devices (61 results: loss, 20 parameters, their moments) | 1 all-reduce (the gradients, combined) | 1.3e-5 |

The backend's own run path (upload of the blocks, execution over the devices, the gather, computeInto) runs with a mesh of one device on the
CUDA plugin: the phpt's graphs and 20 steps of the data-parallel training (`tests/tools/dp_train.php`) give the values of the plain plan
(losses within 9.5e-7). Running the 4-device path itself needs a PJRT C API plugin with several devices: XLA's CPU plugin
(`libpjrt_c_api_cpu_plugin.so`, `SKEIN_PJRT_CPU_DEVICES=4`, create option `cpu_device_count`) is not in any wheel here (jaxlib links its CPU
client in without the C API); a prebuilt one (ZML's pjrt-artifacts) is downloaded at /home-lvm/frode/pjrt-cpu but running it was not allowed
here, and building it is XLA's Bazel build. `tests/pjrt-cpu/sharding.phpt` (run by tools/run-phpt-pjrt.sh when SKEIN_PJRT_CPU_PLUGIN is set)
waits for one.

For real multi-GPU: a second GPU here or the Blackwell box (one 96 GB GPU: the same one-device limit; several devices need several cards,
or a multi-GPU host). Then measure: data-parallel step time and scaling against one GPU (the all-reduce of the gradients over PCIe or NVLink;
NCCL comes with the CUDA plugin's wheel), tensor-parallel layers (Megatron MLP and attention by heads) for a model that does not fit one card,
the device memory per GPU, and whether results should stay on the devices sharded (now every result comes back to the host: a training loop
would want its parameters and moments to stay split on the devices, which needs a tensor of several device buffers).

## Round 23: compile time

Measured on the RTX 3090 (driver 570, CUDA 12.8), jax-cuda12-pjrt 0.12.0.1. "Cold": no executable in the disk cache (the option `cache`
off) and an empty autotune cache; "warm": the executable from the disk cache. tokens/s from step 10 on; peak: the device's peak memory (PJRT).

**The plain executable compiled at its first use.** A plan whose runs all donate (AdamW::step(): computeInto) compiled the plain executable
for nothing; it is now compiled when a run needs it. The BF16 LoRA's peak: 3478 -> 3205 MiB (round 21: 3580).

**Repeated layers as one loop: scan.** A named operation (`sk_scan`, `new Skein\Scan(...)`; before round 61 `Skein\scan_loop()` and skein-std's `Skein\scan()`): the body is one
iteration's expressions over its own Inputs (carries, a row of each stacked tensor, the values read from outside, hoisted out as operands). Its
meaning is its unrolling (the decomposition: every other backend runs that); this backend claims it and emits one `stablehlo.while` (counter,
carries, the stacked operands, the invariants, the stacked results; rows by `dynamic_slice`, results by `dynamic_update_slice`). grad() of it is a
reverse scan: when the scan is made, the gradient of its body with respect to every input is built once; the values of the iteration that
gradient reads and that depend on the carries are kept per iteration (extra stacked results, JAX's residuals), what depends only on the rows
(a weight cast to BFloat16, a transposed weight) is computed again in the backward body. The body's program comes to the backend in
`sk_step.body` (its named operations decomposed where the backend does not claim them, its scalars fixed values, small tensors of its
decompositions as `dense<"0x...">` constants). `CausalLM::$scanLayers` makes Llama's forward() a scan over the layers' weights stacked
([layers, ...]): `Weights::stacked()` copies them once into the cache directory and maps them (the device holds the stacked copy instead of the
layers': no extra device memory; the first build of a stack takes 40 s for the 1B in BFloat16, 56 s in Float32, later builds map it),
`Parameters::stacked()` makes one trainable parameter per kind of weight, `Lora(stack: true)` one adapter per kind.

The trained weights stacked are a win of their own: `Parameters` now stacks the layers' weights for unrolled layers too (each layer reads its
row): AdamW updates 11 tensors instead of 273 (SmolLM2), which is most of the full fine-tune's gain below. LoRA's adapters stay one Input per
layer when the layers are unrolled (the gradients of the rows of a stacked tensor add up as tensors of its whole shape: the 1B's compile took
twice as long), stacked when they are a scan.

| XLA compile, cold | round 22 | layers unrolled (now) | layers as a scan |
|---|---|---|---|
| LoRA 1B Float32 | 59.5 s | 56.3 s | 33.9 s |
| LoRA 1B BFloat16 | 11.8 s | 11.7 s | 8.3 s |
| SmolLM2 full fine-tune | 25.4 s | 15.5 s | 6.5 s |

| tokens/s | round 22 | layers unrolled (now) | layers as a scan |
|---|---|---|---|
| LoRA 1B Float32 | 3096 | 3077 | 2750 (-11 %) |
| LoRA 1B BFloat16 | 8975 | 8909 | 7329 (-18 %) |
| SmolLM2 full fine-tune | 9324 | 21508 (+131 %) | 16631 |

The StableHLO is 7-12 times smaller with the scan (the 1B LoRA's 0.97 MB -> 0.13 MB, SmolLM2's 2.0 MB -> 0.17 MB). The scan is slower to run here: XLA 0.12 puts a
while loop into a CUDA graph only if its body has no loop-dependent dynamic-slice fusion, or with CUDA 12.9 drivers (child command nodes):
"WhileThunk is not convertible to command buffers because its body contains loop-dependent DynamicSliceFusionV2Thunk", "child command nodes
require CUDA 12.9+". So every kernel of every iteration is launched by the host (the run's launch takes 20-23 ms against 2-3 ms unrolled, and
the GPU waits for it). `--xla_gpu_enable_command_buffer=...,WHILE,DYNAMIC_SLICE_FUSION`, dynamic-slice fusion off, double buffering and
XLA's loop unrolling did not change it. The scan is therefore off by default (`$scanLayers = false`): faster compiles, slower steps. With a
driver of CUDA 12.9 or later it should be measured again (the Blackwell box).

The losses agree with the unrolled ones (TrainTest: the tiny Llama, 4 steps, 1e-6; SmolLM2 200 steps: 3.8810 against 3.8860 at the end, the
run-to-run range of round 22; against PyTorch, max |loss difference| unrolled / scan: LoRA Float32 2.8e-4 / 2.8e-4, BFloat16 1.2e-2 / 1.2e-2,
the full fine-tune 7.5e-3 / 5.7e-3, as before); the reference backend runs the unrolled decomposition exactly as the layers written out (scan.phpt). The scan's
residual stacks cost SmolLM2's full fine-tune 127 MiB of peak memory.

**No recompiles for hyperparameters.** adamw takes lr, beta1, beta2, eps and weight_decay as 0-d operands too (values of the run, not
part of the plan; its scalar arithmetic in their dtype, Float64 as PyTorch's Python floats); `Skein\train\AdamW` feeds `adamw.lr`, ...
with `adamw.step` from its (now writable) properties, so a schedule changes them between steps on the one compiled plan
(TrainTest; pjrt/hyperparameters.phpt: three sets of values, one plan, one executable, the reference's values). There is no loss scale in
Skein's training yet (BFloat16 needs none); when there is, it is an input the same way.

**XLA's persistent autotune cache.** The compile options set `xla_gpu_per_fusion_autotune_cache_dir` to `<cache>/pjrt/autotune` (next to
the executables; SKEIN_PJRT_AUTOTUNE_CACHE=0: none). A changed program (here: the loss's reduction 'mean' -> 'sum') compiled after another
one autotuned:

| XLA compile of the changed program | autotune cache empty | warm (from the first program) | warm, layers as a scan |
|---|---|---|---|
| LoRA 1B Float32 | 57.0 s | 10.8 s | 5.9 s |
| LoRA 1B BFloat16 | 12.4 s | 7.4 s | 3.0 s |
| SmolLM2 full fine-tune | 16.0 s | 9.7 s | 1.8 s |

**A development compile mode** (measured here; the option was removed in round 24: the development mode is the scan with the autotune cache):
the option `compile` => `'fast'`: `xla_gpu_autotune_level` 0 and `xla_backend_optimization_level` 1. It compiles sooner and runs much slower (without autotuning XLA's GEMMs are poor: level 1 instead of 0
keeps the speed but saves little):

| cold, compile / tokens/s | full | fast | full, scan | fast, scan |
|---|---|---|---|---|
| LoRA 1B Float32 | 53.7 s / 3097 | 14.8 s / 438 | 42.4 s / 2768 | 9.8 s / 428 |
| LoRA 1B BFloat16 | 12.1 s / 9083 | 8.0 s / 1051 | 8.0 s / 7393 | 3.7 s / 1019 |
| SmolLM2 full fine-tune | 15.7 s / 20855 | 11.6 s / 7998 | 7.3 s / 16481 | 3.5 s / 7235 |

For iterating on a model the better trade is the scan with a warm autotune cache (the table above: 2-6 s, the step 11-20 % slower); `'fast'`
is for checking that a graph compiles and runs at all.

**Against torch.compile** (the same runs: 60 steps of 512 tokens; PyTorch 2.11, TorchInductor; caches TORCHINDUCTOR_CACHE_DIR and
TRITON_CACHE_DIR, emptied for "cold"; PyTorch's peak is torch.cuda.max_memory_allocated (reserved in parentheses), Skein's is the device's):

| LoRA 1B Float32 | tokens/s | first step, cold | first step, warm | peak |
|---|---|---|---|---|
| PyTorch eager | 3025 | 0.6 s | | 7403 MiB (7450) |
| torch.compile | 3175 | 74.9 s | 7.9 s | 6705 MiB (6730) |
| torch.compile max-autotune | 3153 | 163.0 s | 14.2 s | 6689 MiB (7022) |
| Skein on XLA | 3122 | 56.5 s | 3.9 s | 6616 MiB |
| Skein on XLA, layers as a scan | 2772 | 34.8 s | 3.2 s | 6439 MiB |

| LoRA 1B TF32 ('default' precision) | tokens/s | first step, cold | first step, warm | peak |
|---|---|---|---|---|
| PyTorch eager | 4276 | 0.7 s | | 7403 MiB (7450) |
| torch.compile | 4533 | 45.7 s | 8.0 s | 6705 MiB (6730) |
| torch.compile max-autotune | 4667 | 135.2 s | 28.6 s | 6689 MiB (7198) |
| Skein on XLA | 4581 | 21.0 s | 3.7 s | 6616 MiB |
| Skein on XLA, layers as a scan | 3872 | 16.0 s | 3.1 s | 6439 MiB |

| LoRA 1B BFloat16 | tokens/s | first step, cold | first step, warm | peak |
|---|---|---|---|---|
| PyTorch eager | 5453 | 1.0 s | | 3984 MiB (4268) |
| torch.compile | 9061 | 51.9 s | 7.8 s | 3776 MiB (4050) |
| torch.compile max-autotune | 9135 | 131.7 s | 26.1 s | 3760 MiB (4024) |
| Skein on XLA | 9020 | 13.4 s | 2.5 s | 3478 MiB |
| Skein on XLA, layers as a scan | 7395 | 8.6 s | 1.8 s | 3495 MiB |

| SmolLM2 full fine-tune, BF16 mixed | tokens/s | first step, cold | first step, warm | peak |
|---|---|---|---|---|
| PyTorch eager | 2966 | 0.8 s | | 3089 MiB (3284) |
| torch.compile | 6462 | 87.6 s | 8.9 s | 2941 MiB (3178) |
| torch.compile max-autotune | 15622 | 174.4 s | 28.1 s | 2666 MiB (3246) |
| Skein on XLA | 20653 | 16.8 s | 1.6 s | 2340 MiB |
| Skein on XLA, layers as a scan | 16729 | 7.3 s | 0.2 s | 2467 MiB |

(torch.compile compiles the model's forward and, through AOTAutograd, its backward; the optimizer step stays eager. max-autotune adds
CUDA graphs, which is most of its gain on the full fine-tune's many small kernels.)

## Round 24: two leftovers, and debugging

**The named_ops flake** (rope Float16 rd=32 off by 2.3, once in round 23). Not reproduced in 160 runs of named_ops alone (40 serial, 88 four
at a time beside a LoRA training on the same GPU, 32 compiling every time) nor in 30 runs of the whole pjrt suite three at a time; the pjrt
tests under ASan (libasan preloaded, cuDNN off: XLA cannot load cuDNN under ASan) ten times: no report naming skein code. What it can have been:
the backend found a read-only captured tensor's upload by its host address. A tensor freed and another one made at the same address (malloc
reuses blocks of the same size) found the old upload: rope's decomposition makes its frequency table as such a tensor (64 bytes), and the
named_ops cases build ropes of other thetas with tables of the same size one after another, their plans kept in the plan cache. Shown with a
read-only view whose memory is rewritten (tests/pjrt/shared_uploads.phpt: the old values came back). Round 25: the backend now declares SK_BACKEND_CONST_PARAMS, so libskein keeps a plan's captured tensors alive while the plan lives;
the uploads, which only those plans read, are keyed by the address again, with no samples and no hole (tests/pjrt/shared_uploads.phpt:
300 tensors made and dropped in turn under live plans, all right; 299 wrong without the hold). Plans are shared only by graphs that capture the
same tensors (the executable still is, by its text). The other places checked: the executable
cache key (the StableHLO text: dtypes, shapes, attributes, the precision config; the compile options: excess precision, the autotune cache,
partitions; XLA_FLAGS; the plugin's path; now also the plugin file's size and modification time and the device's kind), the scalar cache
(by value, per plan argument), donation (inputs only, never scalars or captured tensors), lazy compilation (one thread). core's plan cache
for backends that bake captured tensors (ggml) keys them by address too, but those plans hold the tensors, so their memory
cannot be reused while the plan lives.

**The 27B gate** (rounds 21-23 40.93-40.98 tok/s, rounds 17-20 41.0-41.2). Five runs each, back to back: HEAD 40.95-41.04, round 16
(2db1c4c) 41.17-41.26. Bisected to 202be74 (round 17, "Qwen3.5: parametric rope"): every rope of the step computes its own cos/sin
tables (q and k of 16 attention layers; the onnxruntime plugin did not merge the equal subgraphs, their tables being different initializers).
rope's decomposition now makes the tables once per positions and parameters (a memo on the context): 41.18, 41.22, 41.23 tok/s, tokens
identical, MTP k=3 55.05.

**Development mode.** The option compile ('fast': autotune level 0, 2.6-9x slower steps) is gone. The development mode is the scan
(`CausalLM::$scanLayers`) with the autotune cache (on by default): a changed model compiles in 2-6 s (round 23's table), steps 11-20 %
slower on this driver. Optimisation level 1 cost 7 % of the BF16 LoRA's speed (8479 against 9083 tokens/s), so it is not part of it.

**Debugging** (README-PHP.md, Debugging). Eager execution (`sk_graph_eager`, `Skein\eager()`, `Graph::eager()`): every value computed in turn,
each operation a graph of its own on the backend named, operands bound to the values before it; an operation the backend cannot run on its
own (a Bool result on ggml) gets the reference backend's value. The tiny Llama's training step: compiled on the reference 47 ms, eagerly 89 ms;
on ggml-cpu 56 ms and 118 ms; the losses identical to the compiled ones on each backend. Labels (`Skein\tap()`), `Graph::withTaps()`,
`Graph::findNonFinite()` (the first operation that makes a non-finite value from finite operands, with the nearest label downstream).

Taps on XLA: a graph with taps is another program for XLA, which may fuse it otherwise. On the reference and on ggml (cpu, cuda, vulkan) the
outputs with 60 taps are bit-identical to those without. On pjrt the forward of SmolLM2 in BFloat16 is not even the same twice (the default:
not deterministic, round 22); with `--xla_gpu_deterministic_ops=true` it is, and one tap leaves the logits identical, while 60 taps (every
layer's attention and MLP output) change them by up to 0.625 (about two BFloat16 steps at their size): other fusions, other GEMM algorithms.

Two ggml bugs found on the way (tests/ggml/bound_inputs.phpt): a plan run with a ggml tensor as an input and then with a host tensor read
the old memory through the input's views (on every device; the compiled path too); training on ggml failed since round 23 because AdamW's
Float64 hyperparameter inputs had no ggml type (now held as Float32).

## What PJRT gives that is not used yet

- Results that stay on several devices (a sharded tensor of device buffers), replicas (`num_replicas`) besides partitions, meshes over several hosts.
- Other plugins through the same C API: ROCm (`jax-rocm-pjrt`), TPU (`libtpu`), Intel/Apple (Metal) plugins: no code here is CUDA-specific; the device kind
  comes from the plugin's platform name.
- Asynchronous execution (events, `run_async`),
  memory spaces (host offloading), layouts, cross-host transfers.

## Round 27: asynchronous runs

`run_async` runs `pj_run` on a thread of its own (detached, one per run) and completes the job there, so with `Skein\setup_async()` a
`compute()`/`computeInto()` inside a Fiber returns control to the caller's other work while XLA computes: a data loader prepares the next batch
during the training step. Every entry point that touches the plugin's state (compile, free_plan, run, transfer, copy, plan_info) holds one
recursive lock, so a run on that thread and a call from the binding's thread take turns; the results' deleters only destroy PJRT buffers. A
run that fails on that thread completes with SK_E_UNSUPPORTED and libskein makes it again synchronously, where the failure gets its message.
SPMD plans (a mesh) stay synchronous; `SKEIN_PJRT_NO_ASYNC=1` turns it off. The inputs must not change until the job completes (libskein's
contract): a loader writes the next batch into another buffer. `tests/pjrt/async.phpt`.

## The translation without the IREE debt (2026-11-14)

`plugins/common/hlo.c` was written for two consumers, IREE and this backend; IREE's plugin is gone (tag `pre-ort-iree-removal`), and the
translation now serves XLA alone. Removed: the options pjrt never set (soft BFloat16 conversions, broadcasts of unknown sizes, reduction
barriers, integer reductions through Float64, split-K products, sort chunking, IREE's ABI attributes: `iree.abi.output`, `iree.abi.consume`,
the mutable-argument tracking), every dynamic-shape path (`tensor.dim`, `dynamic_broadcast_in_dim`, `real_dynamic_slice`, host i64 arithmetic
in the `arith` dialect, which XLA does not take), and the workarounds of always-on paths: C's `pow` emulated from `power` of the absolute value,
64-bit reductions as trees of elementwise operations, Bool -> number as a select, Bool scalars through Int64, `torch_index_select`, the
transpose before a scatter, Int32 positions and optimization barriers in topk, a 32-bit arange, host-scalar starts of `dynamic_update_slice`,
the barrier between a reduction and a comparison, the signless bitcast around the reverse of unsigned values. XLA takes the plain lowering of
each (tests/pjrt/lowerings.phpt checks them against the reference backend).

Refusals lifted, each checked against the reference: integer `pow` (XLA's wraps as the reference does), a flip of a strided slice, matmuls of
unsigned operands or of integer operands of other dtypes than the result, topk of unsigned integers (the comparison is now UNSIGNED for them).
What is refused now, with the reason (`hlo_step_supported`, so `supports()` says so before XLA's parser does): a dimension whose size depends on
the values of the run (a slice from a position that is an input, `arange()` to an input), which used to fail in XLA's parser
("'arith.constant' op can't be translated to XLA HLO").

Run-time checks are on: an index out of range in `take()` and `scatter_add()`, an `update_slice()` region that does not fit at a start that is a
value of the run, an integer to a negative power. Each kind is a 0-d Bool, the module's last result is the vector of them, and `pj_run` fails
the run with the message of the first that is false (SK_E_VALUE, as the reference backend). Before, XLA clamped the index or moved the start
and the result was silently wrong. A check inside a `Scan`, a `WhileLoop` body or a `Cond` branch is a carry of the loop
(and-ed per iteration) or a result of the `stablehlo.if` (the branch that does not run gives true); a while_loop's predicate that needs one is
refused (a cond region has no results). A failed check writes no destination of computeInto (round 40). A donating run (computeInto in
place) of a program with checks first runs the checks alone (the same module with the checks as its only result, which XLA cuts down to
what they read; compiled once per plan), without donation: a donated buffer could not be given back. Cost: one more result of a few bytes
per run, read back after it; a donating run with checks also one small extra launch. Programs without checks run as before.

Three defects found on the way: the emulated `pow` gave wrong values, pow(-0, -3) = +inf and pow(-inf, 0.5) = NaN (C: -inf, +inf); topk of
Int8 or Int16 on a long axis (k <= 16 over more than 256: the reductions) did not compile (its sentinel was a 32-bit constant); take() and
scatter_add() along an axis of size 0 did not compile (a gather of a slice of 1; the linalg decompositions over an empty batch hit it).
`tests/pjrt/runtime_checks.phpt`, `tests/pjrt/lowerings.phpt`.
