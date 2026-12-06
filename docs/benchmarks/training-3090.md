# Training throughput on one RTX 3090: Skein against PyTorch

Widen round 5, 2026-12-05/06. Before this round there were correctness checks of training against torch (diffops, ToolkitTest, the
families), but no speed numbers. This round measured four workloads against PyTorch eager and `torch.compile`. It fixed what was cheap: on
the language model, 1.95 to 0.72 s a step, and two faults that made batched or checkpointed steps abort. The rest is ranked at the end.

## Setup

- **Card and host**: RTX 3090 (24 GB, driver 580.196.07) on a Xeon E5-2697 v3. Every run took the GPU lock, NUMA node 0 and MemoryMax 40G.
- **Skein**:
  - ggml-cuda:0, the default plan settings (prefer `speed`, matmul precision `medium`), through `Skein\train\Trainer` (full fine-tune) and
    `Optimizer::graph()` (LoRA, as `examples/finetune_lora.php`).
  - "Before" is main a5bfff0, built from a worktree into `build/widen-base` (`runs/widen/r5/base.sh`). "After" is the widen branch
    with this round's changes.
- **PyTorch**:
  - 2.11.0+cu128, torchvision 0.26.0, transformers 5.14.1, cuDNN 9.19, from `~/vllm-env`.
  - Each workload runs eagerly and under `torch.compile` (default mode).
  - LLMs: autocast to bf16 or fp16 (fp16 with `GradScaler`), Float32 master weights, fused AdamW, SDPA attention.
  - Vision: fp32 (TF32 off everywhere), tf32 (TF32 products and convolutions), and bf16 autocast.
- **The same step on both sides**:
  - AdamW, cross entropy, a fixed batch, the loss read back every step (`loss.item()`, as the Skein step returns it).
  - One run per row. The first step (compile, upload) is timed alone; 2 warm-up steps follow, then 10 steps timed.
  - Throughput is tokens (or images) per second of the 10 steps. "Card" is the card's memory peak over idle, sampled every 100 ms from
    nvidia-smi, the same measure for both frameworks; "torch" is `max_memory_allocated()`.
- **Harness**: `tools/benchmarks/training/` (`bench.sh`, `matrix.sh`, `lm.php`, `lm.py`, `vision.php`, `vision.py`). Logs are in
  `runs/widen/r5/m/`, tables in `runs/widen/r5/matrix-b.out` and `base.out`.

Workloads:
- **SmolLM2-135M full fine-tune**: B = 4, T = 1024 (4096 tokens a step), Float32 master weights, compute in BF16, FP16 or Float32,
  activation checkpointing off and on.
- **LoRA on Llama 3.2 1B**: rank 8, alpha 16, on q_proj and v_proj. The base weights are BF16 and frozen. B = 4, T = 512.
- **ResNet-50** (torchvision's, v1.5) and **ViT-B/16** (224 px, 12 × 768, MLP 3072, exact GELU): batch 32 of 224 × 224 random images and
  1000 classes. Skein builds both from `Skein\nn` layers (`vision.php`). Its ViT patch embedding is the reshape and product that a 16/16
  convolution is.

## Results

SmolLM2-135M, B = 4, T = 1024 (s/step, tokens/s; card memory over idle):

| Compute | Checkpointing | Skein before | Skein after | torch eager | torch.compile |
|---|---|---|---|---|---|
| BF16 | off | 1.952 s, 2,098 tok/s, 9.6 GB | **0.722 s, 5,677 tok/s**, 9.7 GB | 0.169 s, 24,227, 8.3 GB | 0.126 s, 32,634, 7.1 GB |
| BF16 | on | aborts (illegal memory access) | **0.803 s, 5,099**, 7.8 GB | 0.302 s, 13,578, 5.0 GB | 0.148 s, 27,660, 4.9 GB |
| FP16 | off | | 0.685 s, 5,979, 8.9 GB | 0.169 s, 24,212, 8.3 GB | 0.127 s, 32,309, 7.1 GB |
| FP16 | on | | 0.745 s, 5,501, 8.1 GB | 0.298 s, 13,731, 5.0 GB | 0.151 s, 27,106, 4.9 GB |
| Float32 | off | aborts (illegal memory access) | **0.565 s, 7,244**, 10.4 GB | 0.319 s, 12,851, 14.9 GB | 0.299 s, 13,686, 9.4 GB |
| Float32 | on | | 0.607 s, 6,743, 7.6 GB | 0.425 s, 9,648, 5.5 GB | 0.368 s, 11,133, 5.0 GB |

Llama 3.2 1B LoRA, B = 4, T = 512:

| Checkpointing | Skein before | Skein after | torch eager | torch.compile |
|---|---|---|---|---|
| off | | does not fit (estimate: weights 9.67 GB, activations 18.45 GB) | 0.220 s, 9,299 tok/s, 9.3 GB | 0.197 s, 10,418, 8.1 GB |
| on | 1.031 s, 1,987 tok/s, 8.7 GB | 1.015 s, 2,018, 8.3 GB | 0.287 s, 7,131, 6.5 GB | 0.250 s, 8,200, 6.5 GB |

ResNet-50 and ViT-B/16, batch 32 (images/s; Skein computes an `Expression`'s layers in their Parameters' dtype: Float32, TF32 products):

| Model | Skein before | Skein after | torch fp32 eager / compile | torch tf32 eager / compile | torch bf16 eager / compile |
|---|---|---|---|---|---|
| ResNet-50 | 41.5, 9.6 GB | **51.3**, 9.6 GB | 395 / 369, 5.5 GB | 489 / 562, 4.5 GB | 768 / 992, 2.4 GB |
| ViT-B/16 | 38.5, 6.7 GB | **65.5**, 6.3 GB | 139 / 150, 5.5 GB | 182 / 203, 5.5 GB | 363 / 428, 4.0 GB |

The first step of a model: Skein 1.2 to 10 s (the plan's compile and the upload); torch eager 0.7 to 29 s (cuDNN's autotune on the
vision models); torch.compile 9 to 107 s.

Where Skein stands after the round:
- **Language model**: BF16 is 4.3 times slower than torch eager and 5.7 times slower than torch.compile. Float32 is Skein's fastest
  setting here, 1.8 times slower than torch eager at Float32.
- **LoRA**: about 4 times slower than torch with checkpointing. Without checkpointing it does not fit: torch needs 9.3 GB for that step.
- **ResNet-50**: 7.7 times slower than torch at Float32.
- **ViT-B**: 2.1 times slower than torch at Float32.

## Correctness alongside

The losses after 13 steps (the first, 2 warm-up, 10 timed) of the same data:

| | Skein | torch eager |
|---|---|---|
| SmolLM2 Float32 | 11.8066 (checkpointing off and on) | 11.8060 |
| SmolLM2 BF16 | 12.4119 (off and on) | 12.3671 |
| SmolLM2 FP16 | 11.9836 off, 12.2840 on | 11.8480 |
| LoRA BF16, checkpointing on | 12.3201 | 12.3622 |

The first-step losses agree to 2e-3 everywhere (SmolLM2 BF16 12.7619 against 12.7601).

The Float32 rows agree after 13 AdamW steps. The BF16 rows differ as two BF16 implementations do. Skein rounds after every operation, while
autocast keeps some reductions in Float32.

FP16 with checkpointing differs from FP16 without, but BF16 and Float32 do not. The dynamic loss scaler skipped a different number of steps
in the two runs. This is listed below.

The vision models start from different weights than torchvision's (Skein's own initialisation, its ViT head not zeroed), so their losses are
not comparable. Both train: Skein's ResNet-50 goes from 7.02 to 0.014 on the fixed batch.

## Fixed in this round

Each fix has a test that fails without it.

1. **The optimizer's state lived in host memory.**
   - `Optimizer::state()` made AdamW's moments as host buffers, so every step uploaded them and downloaded them again: 1.6 GB each way
     for SmolLM2. The state is now made where its value is.
   - The `Trainer` on one device keeps an Expression's Parameters there too. They were host tensors that went to the device and back
     with every step.
   - SmolLM2 at 256 tokens: 0.716 to 0.49 s a step. Test: TrainerTest "Trainer on one GPU (widen round 5)", which compares the step's
     losses with the reference backend.
2. **The gradient of a stacked weight was a stack-sized tensor per layer.**
   - A model reads its layers' weights from one `[layers, ...]` stack (the Parameters are stacked, one AdamW update per kind of weight).
     The gradient of each layer's slice was `update_slice(zeros(stack), g, l)`, and the 30 of them were added.
   - That is 30 stack-sized zeros, copies and adds per kind of weight: 30 GB moved on the device per SmolLM2 step, 537 conversions of
     26.5M elements.
   - `grad()` now keeps the slices' gradients of one value as pieces. Where they tile it along one axis it makes one concat, with zeros
     in the gaps; otherwise it adds them as before (core/src/grad.cpp).
   - The ggml plugin makes a concat of more than two parts by padding the first and setting the others into it in place. Before, it chained
     two-part concats, which copied the first parts again with each.
   - SmolLM2 at 256 tokens: 0.49 to 0.178 s a step, with identical losses. Test: tests/grad_stacked_slices.phpt, exact values on the
     reference and every ggml device, one concat and no update_slice.
3. **attention_grad ran as its decomposition**: dozens of element-wise passes over `[B, H, T, S]` per layer. The plugin now claims it:
   - the probabilities again (the scores' product, ggml's softmax with the causal mask);
   - `SOFT_MAX_BACK`;
   - four products, and a key head's gradients summed over its query heads.

   It applies to causal or no mask and to grouped key heads; a mask operand keeps the decomposition. SmolLM2 at 4096 tokens: 1.40 to
   0.82 s a step. Test: tests/ggml/attention_grad.phpt (`require_kernels`, causal and not, grouped heads, against the reference).
4. **The embedding table's gradient**: ggml-cuda's `GET_ROWS_BACK` runs one thread per column over every index: 93 ms for 4096 rows into
   the 49152-row table. The plugin's own kernel adds the rows with atomicAdd (plans with `deterministic` keep ggml's): 0.82 to 0.72 s.
   tests/ggml/attention_grad.phpt and backward_kernels.phpt run through it, and the training rows' losses are unchanged.
5. **ggml-cuda's flash attention read past the mask** for the second and later sequences of a batch.
   - Its mask scan (`flash_attn_mask_to_KV_max`) steps by the mask's `nb[3]` per sequence, even for a mask that every sequence
     shares (ne[3] = 1).
   - A checkpointed SmolLM2 step at B ≥ 2, T = 1024 aborted with "illegal memory access", and so did main's Float32 step at B = 4.
     Elsewhere it read whatever lay after the mask, from which flash attention decides which key tiles to skip.
   - The plugin now hands flash attention a view of the mask whose stride along the sequences is 0. Test:
     tests/ggml/attention_batch_mask.phpt faults on main's plugin and passes now.

## Where the time goes now, and what is not fixed

SmolLM2 BF16 at 4096 tokens, 0.72 s a step (nsys, `runs/widen/r5/prof/`), largest first:
1. **BFloat16 rounding between operations**: about 135 ms of `cpy f32 ↔ bf16`, 4,300 conversions a step. ggml-cuda computes element-wise
   operations in Float32, and the plugin rounds each result to BF16 to keep the BF16 graph's meaning. Torch's autocast keeps activations
   in BF16 kernels. Float32 compute is faster than BF16 for this reason (0.565 s). The fix is element-wise kernels in BF16, or a relaxed
   contract that rounds only where a value is stored. Not cheap.
2. **Row reductions**: about 120 ms of `reduce_rows_f32`: the norms' weight gradients and bias-like sums over 4096 rows. Their layout
   (a transpose, then a sum per row) is the cost.
3. **The attention gradient's transposes**: about 48 ms making P^T and dS^T contiguous for the dk and dv products. A fused backward kernel
   would avoid them, and the [B, H, T, T] probabilities too: the flash-attention backward algorithm, written from the paper.
4. **The vocabulary-sized passes**: 30 to 80 ms over the 4096 × 49152 logits: cross entropy, its gradient and the checks around them.
   Torch's logits are BF16 and its cross entropy one kernel each way.
5. **Float32 products of the weight gradients** (TF32 cutlass, about 70 ms) where torch uses BF16 tensor cores.

ResNet-50 (0.62 s a step): 241 ms of strided copies (`cpy_scalar`), plus 18 GB of device-to-device copies a step, from the layouts around
the convolutions and their gradients (im2col, permutes made contiguous). There are also 64 ms of products in the broadcast multiply of
batch norm's backward, and the `where` of ReLU's gradient. A convolution backward that reads its operands where they are (implicit GEMM,
as the forward has on ggml-cuda for diffusion) is the lever.

ViT-B/16 (0.49 s): 128 ms of strided copies (the heads' permutes), 65 ms of row reductions (layer norm and bias gradients), and Float32 TF32
products, 1.6 times torch's at tf32.

LoRA on Llama 3.2 1B:
- Unchanged by the round (1.03 s). Its gradients do not reach the frozen stacked weights, and it is dominated by the full-vocabulary logits
  (B × T × 128256) and the BF16 rounding.
- Without checkpointing the plan estimates 9.67 GB of weights for a 2.5 GB BF16 model and does not fit; torch needs 9.3 GB in all. The
  weights term is the first thing to read. Not looked into yet.

Also open:
- **FP16 training with checkpointing** gives different losses than without (12.284 against 11.984 after 13 steps), while BF16 and Float32
  give identical ones. The loss scaler's overflow decisions differ between the two.
- **Mixed precision for Expressions**: the `Trainer` computes an `Expression` in its Parameters' dtype. There is no BF16 autocast for the
  vision models, which is where torch gains most (2 to 2.5 times over Float32).
- **The Trainer's placement()** on one device (`devices: ['ggml:ggml-cuda:0']`) throws "the graph's backend options list no 'devices'".
  The Trainer runs such a step on one backend, without a placement.
- pjrt (XLA) was not measured for training in this round.
