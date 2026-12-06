# Training throughput on one RTX 3090: Skein against PyTorch

Widen round 5, 2026-12-05/06. Before this round there were correctness checks of training against torch (diffops, ToolkitTest, the
families), but no speed numbers. This round measured four workloads against PyTorch eager and `torch.compile`. It fixed what was cheap: on
the language model, 1.95 to 0.72 s a step, and two faults that made batched or checkpointed steps abort. The rest is ranked at the end.

Widen round 6, 2026-12-06, fixed round 5's open correctness items (Float16 with checkpointing, the LoRA estimate, `Trainer::placement()`
on one device) and made general speed fixes: SmolLM2 BF16 0.72 to 0.51 s a step, ResNet-50 51 to 64 images/s, ViT-B/16 66 to 111. Its
numbers are on main 12ec955 (ggml 1.0); logs in `runs/widen/r6/m/`, the table in `runs/widen/r6/matrix-f.out`.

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

| Compute | Checkpointing | Skein before | Skein round 5 | Skein round 6 | torch eager | torch.compile |
|---|---|---|---|---|---|---|
| BF16 | off | 1.952 s, 2,098 tok/s, 9.6 GB | 0.722 s, 5,677 tok/s, 9.7 GB | **0.510 s, 8,034**, 9.8 GB | 0.169 s, 24,227, 8.3 GB | 0.126 s, 32,634, 7.1 GB |
| BF16 | on | aborts (illegal memory access) | 0.803 s, 5,099, 7.8 GB | **0.565 s, 7,247**, 7.7 GB | 0.302 s, 13,578, 5.0 GB | 0.148 s, 27,660, 4.9 GB |
| FP16 | off | | 0.685 s, 5,979, 8.9 GB | **0.551 s, 7,437**, 9.0 GB | 0.169 s, 24,212, 8.3 GB | 0.127 s, 32,309, 7.1 GB |
| FP16 | on | | 0.745 s, 5,501, 8.1 GB | **0.601 s, 6,811**, 6.8 GB | 0.298 s, 13,731, 5.0 GB | 0.151 s, 27,106, 4.9 GB |
| Float32 | off | aborts (illegal memory access) | 0.565 s, 7,244, 10.4 GB | **0.445 s, 9,199**, 10.3 GB | 0.319 s, 12,851, 14.9 GB | 0.299 s, 13,686, 9.4 GB |
| Float32 | on | | 0.607 s, 6,743, 7.6 GB | **0.492 s, 8,328**, 7.5 GB | 0.425 s, 9,648, 5.5 GB | 0.368 s, 11,133, 5.0 GB |

Llama 3.2 1B LoRA, B = 4, T = 512:

| Checkpointing | Skein before | Skein round 5 | Skein round 6 | torch eager | torch.compile |
|---|---|---|---|---|---|
| off | | does not fit (estimate: weights 9.67 GB, activations 18.45 GB) | **0.824 s, 2,485 tok/s**, 12.1 GB | 0.220 s, 9,299 tok/s, 9.3 GB | 0.197 s, 10,418, 8.1 GB |
| on | 1.031 s, 1,987 tok/s, 8.7 GB | 1.015 s, 2,018, 8.3 GB | **0.963 s, 2,128**, 8.2 GB | 0.287 s, 7,131, 6.5 GB | 0.250 s, 8,200, 6.5 GB |

ResNet-50 and ViT-B/16, batch 32 (images/s; Skein computes an `Expression`'s layers in their Parameters' dtype: Float32, TF32 products):

| Model | Skein before | Skein round 5 | Skein round 6 | torch fp32 eager / compile | torch tf32 eager / compile | torch bf16 eager / compile |
|---|---|---|---|---|---|---|
| ResNet-50 | 41.5, 9.6 GB | 51.3, 9.6 GB | **64.4**, 9.6 GB | 395 / 369, 5.5 GB | 489 / 562, 4.5 GB | 768 / 992, 2.4 GB |
| ViT-B/16 | 38.5, 6.7 GB | 65.5, 6.3 GB | **111.4**, 5.9 GB | 139 / 150, 5.5 GB | 182 / 203, 5.5 GB | 363 / 428, 4.0 GB |

The first step of a model: Skein 1.2 to 10 s (the plan's compile and the upload); torch eager 0.7 to 29 s (cuDNN's autotune on the
vision models); torch.compile 9 to 107 s.

Where Skein stands after round 6:
- **Language model**: BF16 is 3.0 times slower than torch eager and 4.1 times slower than torch.compile. Float32 is still Skein's fastest
  setting here, 1.4 times slower than torch eager at Float32.
- **LoRA**: 3.4 times slower than torch with checkpointing, 3.7 times without (and 12.1 GB of card memory against torch's 9.3 GB).
- **ResNet-50**: 6.1 times slower than torch at Float32.
- **ViT-B**: 1.25 times slower than torch at Float32.

## Correctness alongside

The losses after 13 steps (the first, 2 warm-up, 10 timed) of the same data:

| | Skein round 5 | Skein round 6 | torch eager |
|---|---|---|---|
| SmolLM2 Float32 | 11.8066 (checkpointing off and on) | 11.8067 (off and on) | 11.8060 |
| SmolLM2 BF16 | 12.4119 (off and on) | 12.4109 off, 12.4084 on | 12.3671 |
| SmolLM2 FP16 | 11.9836 off, 12.2840 on | 12.2835 off, 12.2836 on | 11.8480 |
| LoRA BF16 | 12.3201 (on) | 12.3203 (off and on) | 12.3622 |

The first-step losses agree to 2e-3 everywhere (SmolLM2 BF16 12.7619 against 12.7601).

The Float32 rows agree after 13 AdamW steps. The BF16 rows differ as two BF16 implementations do. Skein rounds after every operation, while
autocast keeps some reductions in Float32.

Round 5: FP16 with checkpointing differed from FP16 without (11.98 against 12.28), but BF16 and Float32 did not. Round 6 found the cause:
ggml-cuda's GLU kernel kept the silu unrounded in the checkpointed program only (see "Fixed in round 6"). With and without checkpointing
now agree within Float16's (or BF16's) rounding, not exactly: the two programs round different values. The BF16 rows of round 6 differ by
2.5e-3 after 13 steps, where round 5's were identical, from BF16 products whose shapes differ between the two programs (item 8 below).

The vision models start from different weights than torchvision's (Skein's own initialisation, its ViT head not zeroed), so their losses are
not comparable. Both train: Skein's ResNet-50 goes from 7.02 to 0.014 on the fixed batch.

## Fixed in round 5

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

## Fixed in round 6

Widen round 6, 2026-12-06: the open correctness items of round 5 first, then general speed fixes (no hand kernels). Each fix has a test
that fails without it.

1. **FP16 with and without checkpointing.**
   - Checkpointing decides which values a layer keeps for the backward pass, and the plugin rounds a kept value to Float16. Checkpointed,
     silu(gate) was read only once, so ggml-cuda's GLU kernel took silu and the product together and kept the silu unrounded. Without
     checkpointing it was kept, so it was rounded.
   - The GLU fusion now applies to Float16 only under fused kernels. Under prefer 'accuracy', a Float16 or BFloat16 silu is marked as an
     output, which ggml does not fuse.
   - Losses after 13 steps of SmolLM2 FP16: 12.2835 without checkpointing, 12.2836 with (round 5: 11.984 and 12.284).
   - Tests: tests/ggml/f16_glu_accuracy.phpt (under 'accuracy', silu × b is the same whether the silu is kept or not; 1,117 of 4,099
     values differed). TrainerTest "Trainer in Float16 on a GPU (widen round 6)" checks 4 steps of llama-tiny under 'speed' and 'accuracy':
     the first loss within 1e-5, the rest within 5e-3. Exact equality does not hold. The two programs round different values to Float16,
     and one step's gradients with and without checkpointing differ by 0.6% at most. Each is as far from Float32 as the other (2.6% and
     2.7% for the embedding).
2. **LoRA without checkpointing was estimated at 9.67 GB of weights.**
   - The placement estimate counted every widened copy of a frozen BF16 weight (the forward's permuted Float32 cast and the backward's
     cast) at its own size. The plugin reads such a weight narrow, or as a per-run cast that is not held.
   - core/src/place/place.c now counts a cast or permute chain of a parameter that only products read as the parameter itself, once.
     LoRA's weights are estimated at 2.47 GB, and the step without checkpointing plans and runs (0.824 s a step, 12.1 GB of card memory).
   - Test: tests/ggml/placement_widened_weights.phpt. Three BF16 weights through casts, permutes and grad() count as their own 655,360
     bytes; the old estimate gave 2,621,440.
   - Not fixed: the activations estimate still counts the decompositions of cross_entropy and its gradient over the full-vocabulary
     logits (peaks of 5.5 and 6.3 GB in the plan's debug output), which the plugin runs as its own kernels. The plan fits regardless.
3. **Trainer::placement() on one device** threw "the graph's backend options list no 'devices'". A graph pinned to one device
   (option `device`) now gets the one-stage placement of that device. Test: TrainerTest "Trainer on one device (widen round 6)".
4. **PlacementMemoryTest "times the placement's plan"** depended on the machine's load: its first Generator timed the GPU against the
   CPU. The test now hands it the trial's rate (`_trial_rates`, internal), as round 3 did for its other timing test.
5. **The weight gradient of a batched product** (x [B, N, K] @ w [K, M]) was B products of weight size and a sum over the batch: a
   reduce_rows pass of `[B, K, M]` for every linear layer of a ViT. grad() now folds the batch into the contraction when the batch sizes
   are known: one product, `x^T [K, B·N] @ g [B·N, M]`. Test: tests/grad_matmul_batch.phpt (one matmul and no sum; values on every
   target, also with a symbolic batch, which keeps the sum).
6. **Transposed copies.** ggml-cuda copies a transposed view with its tiled transpose kernel only when the view is a plain 2-D
   (or batched) transpose; the plugin's permutes came as 4-D views and took the element-by-element copy. The plugin now presents a permute
   that swaps two blocks of axes as such a view (`cont_transposed`). Test: tests/ggml/permute_transposed.phpt (7 permutes, 4 dtypes).
   - The first version viewed the tensor at the root of the view chain instead of the node that writes it. For a cast's result (a
     copy into a new tensor) that skipped the copy in the graph's order, which gave zeros in the ONNX convolutions and wrong gradients of
     take. The gate caught it (r38_regressions.phpt, onnx_ops.phpt, grad.phpt), and the fix views the producing node.
7. **BF16 element-wise chains** are computed in Float32 and rounded once, as autocast does, under fused kernels. A Float32 reader of a
   value rounded to BF16 reads the unrounded value. Under prefer 'accuracy' each step still rounds. Float16 keeps rounding every step
   (ggml runs its element-wise operations natively). Test: tests/ggml/bf16_fused_chain.phpt.
8. **Large activation products in BF16 at matmul precision 'medium'.**
   - 'medium' (the default under prefer 'speed') is documented as BFloat16 inputs and Float32 sums. The plugin gave every product
     Float32 precision, and so TF32 for products of two activations: the attention gradient's, and the weight gradients.
   - On ggml-cuda, a product of activations of at least 64 × 64 × 64 now runs as cuBLAS's BF16 product.
   - Float32 training keeps Float32 products: the `Trainer` sets 'high' for a Float32 step unless the project or its settings name a
     precision. At 'medium', SmolLM2's 13-step Float32 loss went from 11.807 to 12.365 (torch: 11.806). Test: TrainerTest "Float32
     training keeps Float32 products".
   - attention_many.phpt: the head dimensions its kernel does not claim (32, 48, 160) run as the decomposition. At 'medium', D 160's output
     was 3e-3 of the largest value off, so the test runs those cases at 'high'.
   - Float32 inference at the default settings computes such products in BF16 now, as documented.
9. **Sums over the innermost axes and others** (batch norm's per-channel sum over N, H and W) copied the whole value into the reduced
   axes' order first. The plugin now sums the innermost axes as rows where the value lies, then the rest on the smaller result.
   ResNet-50: 57.0 to 64.9 (in round 6's own runs before and after this change; 51.3 in round 5's table) images/s. Test: tests/ggml/sum_inner_first.phpt.

## Where the time goes now, and what is not fixed

After round 6 (nsys, `runs/widen/r6/prof/f-*`, on the final build; per step, largest first).

SmolLM2 BF16 at 4096 tokens, 0.51 s a step, 504 ms of kernels:
1. **Element-wise operations in Float32**: about 107 ms of multiplies, adds, subtracts and scales (1,800 launches), mostly the backward
   pieces of the norms, rope and SwiGLU. Fusing those chains into fewer kernels is the general lever.
2. **BFloat16 conversions**: 61 ms (2,150 `cpy f32 ↔ bf16`), down from about 135 ms. The rest are the casts at stored values.
3. **The attention's [B, H, T, T] passes**: softmax 30 ms and SOFT_MAX_BACK 24 ms, plus the products around them. A fused
   flash-attention backward (a plugin kernel, the decomposition as its reference) removes them: next round.
4. **Row reductions**: 41 ms of `reduce_rows_f32` (the norms' weight gradients).
5. **Transposes**: 35 ms, now through ggml-cuda's tiled kernel (`cpy_scalar_transpose`).
6. **Products**: about 33 ms still in TF32 (products with a weight at Float32 precision) and 46 ms in BF16.
7. **The vocabulary-sized passes**: the cross entropy and its gradient over the 4096 × 49152 logits, and their checks. Next round.

ResNet-50 (0.50 s, 447 ms of kernels): element-by-element copies 75 ms (147 ms before the two-stage sums), batch norm's broadcast
multiplies and adds 104 ms, transposes 45 ms, row reductions 35 ms, ReLU's gradient (`where`) 21 ms. A convolution backward that reads its
operands where they lie (implicit GEMM) and fused batch norm are the levers.

ViT-B/16 (0.29 s, 279 ms of kernels): element-wise multiplies and adds 83 ms (layer norm and GELU backward), copies 34 ms, transposes
16 ms; its products now run in BF16 at 'medium' (55 ms). It is 1.25 times slower than torch at Float32.

LoRA on Llama 3.2 1B: dominated by the full-vocabulary logits (B × T × 128256) and its cross entropy, the same vocabulary passes as above.

Also open:
- **The LoRA plan's activation estimate** counts cross_entropy's decomposition over the logits (5.5 and 6.3 GB peaks), though the plugin
  runs it as its own kernels. Next round.
- **Mixed precision for Expressions**: the `Trainer` computes an `Expression` in its Parameters' dtype. There is no BF16 autocast for the
  vision models. At 'medium' their large activation products now run in BF16, which is part of it.
- **FP16 with and without checkpointing** agree within the dtype's rounding, not exactly (see above).
- pjrt (XLA) was not measured for training.
