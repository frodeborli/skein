# Training throughput on one RTX 3090: Skein against PyTorch

Widen round 5, 2026-12-05/06. Before this round there were correctness checks of training against torch (diffops, ToolkitTest, the
families), but no speed numbers. This round measured four workloads against PyTorch eager and `torch.compile`. It fixed what was cheap: on
the language model, 1.95 to 0.72 s a step, and two faults that made batched or checkpointed steps abort. The rest is ranked at the end.

Widen round 6, 2026-12-06, fixed round 5's open correctness items (Float16 with checkpointing, the LoRA estimate, `Trainer::placement()`
on one device) and made general speed fixes: SmolLM2 BF16 0.72 to 0.51 s a step, ResNet-50 51 to 64 images/s, ViT-B/16 66 to 111. Its
numbers are on main 12ec955 (ggml 1.0); logs in `runs/widen/r6/m/`, the table in `runs/widen/r6/matrix-f.out`.

Widen round 7, 2026-12-06: the attention's backward as one fused kernel, cross_entropy as the plugin's kernels from the targets as they
are, rope of a batch claimed by the plugin: SmolLM2 BF16 0.51 to 0.30 s a step, Float32 0.45 to 0.23, the LoRA step 0.82 to 0.31 s. Logs
in `runs/widen/r7/m/`, the table in `runs/widen/r7/matrix-f.out` (main 21af4bd plus the round).

Widen round 12, 2026-12-07: profiles of both vision steps against torch's (below, "Where the time goes after round 11"); erf as one kernel on
ggml-cuda (ViT-B/16 120.2 to 156.4 images/s) and one AdamW parameter vector per step (ResNet-50 158.7 to 161.5 with both).

Widen round 11, 2026-12-07: the vision step. conv2d's gradient and batch norm (forward and gradient) became named operations with kernels
of the plugin's on ggml-cuda, and a Float32 conv2d runs the plugin's staged kernel: ResNet-50 71.9 to 159.4 images/s (torch 395 at
Float32). An AdamW step computes its new weights and moments in the state's own memory. Logs in `runs/widen/r11/t/exp6.out`; see
"Fixed in round 11" below.

Training round 9, 2026-12-16: SmolLM2 BF16 0.297 to 0.191 s a step (13.8k to 21.4k tokens/s; torch eager 23.8k, torch.compile 32.9k), checkpointed
0.353 to 0.239 s, the LoRA step 0.310 to 0.285 s and with checkpointing 0.361 to 0.371 s; Float32 0.233 to 0.163 s. Three general fixes (below,
"Fixed in round 9"): a fused kernel without reductions spread over groups, BFloat16 products on their BFloat16 operands, and `x - x` no longer
folded away (which had turned a Float16 step's weights to NaN since fusion). Logs in `runs/merge/train/t/` (base.out, final.out,
final-other.out), profiles in `runs/merge/train/prof/` (main 39c165d7 plus the round).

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

| Compute | Checkpointing | Skein before | Skein round 5 | Skein round 6 | Skein round 7 | Skein round 9 | torch eager | torch.compile |
|---|---|---|---|---|---|---|---|---|
| BF16 | off | 1.952 s, 2,098 tok/s, 9.6 GB | 0.722 s, 5,677 tok/s, 9.7 GB | 0.510 s, 8,034, 9.8 GB | **0.297 s, 13,782**, 8.4 GB | **0.191 s, 21,399**, 8.4 GB | 0.169 s, 24,227, 8.3 GB | 0.126 s, 32,634, 7.1 GB |
| BF16 | on | aborts (illegal memory access) | 0.803 s, 5,099, 7.8 GB | 0.565 s, 7,247, 7.7 GB | **0.353 s, 11,609**, 7.0 GB | **0.239 s, 17,134**, 4.9 GB | 0.302 s, 13,578, 5.0 GB | 0.148 s, 27,660, 4.9 GB |
| FP16 | off | | 0.685 s, 5,979, 8.9 GB | 0.551 s, 7,437, 9.0 GB | **0.337 s, 12,162**, 7.5 GB | **0.320 s, 12,813**, 8.1 GB (on main before this round the loss was NaN from the second step: fixed below) | 0.169 s, 24,212, 8.3 GB | 0.127 s, 32,309, 7.1 GB |
| FP16 | on | | 0.745 s, 5,501, 8.1 GB | 0.601 s, 6,811, 6.8 GB | **0.386 s, 10,616**, 6.3 GB | **0.378 s, 10,838**, 4.8 GB | 0.298 s, 13,731, 5.0 GB | 0.151 s, 27,106, 4.9 GB |
| Float32 | off | aborts (illegal memory access) | 0.565 s, 7,244, 10.4 GB | 0.445 s, 9,199, 10.3 GB | **0.233 s, 17,552**, 9.3 GB | **0.163 s, 25,161**, 8.3 GB | 0.319 s, 12,851, 14.9 GB | 0.299 s, 13,686, 9.4 GB |
| Float32 | on | | 0.607 s, 6,743, 7.6 GB | 0.492 s, 8,328, 7.5 GB | **0.276 s, 14,823**, 4.7 GB | **0.199 s, 20,598**, 4.9 GB | 0.425 s, 9,648, 5.5 GB | 0.368 s, 11,133, 5.0 GB |

Llama 3.2 1B LoRA, B = 4, T = 512:

| Checkpointing | Skein before | Skein round 5 | Skein round 6 | Skein round 7 | Skein round 8 | Skein round 9 | torch eager | torch.compile |
|---|---|---|---|---|---|---|---|---|
| off | | does not fit (estimate: weights 9.67 GB, activations 18.45 GB) | 0.824 s, 2,485 tok/s, 12.1 GB | 0.309 s, 6,618 tok/s, 10.1 GB | **0.310 s, 6,599**, 10.1 GB | **0.285 s, 7,177**, 10.1 GB | 0.220 s, 9,299 tok/s, 9.3 GB | 0.197 s, 10,418, 8.1 GB |
| on | 1.031 s, 1,987 tok/s, 8.7 GB | 1.015 s, 2,018, 8.3 GB | 0.963 s, 2,128, 8.2 GB | 0.842 s, 2,432, 6.5 GB | **0.361 s, 5,671**, 6.2 GB | **0.371 s, 5,519**, 6.2 GB | 0.287 s, 7,131, 6.5 GB | 0.250 s, 8,200, 6.5 GB |

ResNet-50 and ViT-B/16, batch 32 (images/s; Skein computes an `Expression`'s layers in their Parameters' dtype, Float32; since round 14 the
`Trainer`'s default is BF16 autocast, matmul precision 'medium': the default column is the autocast one, 'high' the opt-out):

| Model | Skein before | Skein round 5 | Skein round 6 | Skein round 7 | Skein round 11 | Skein round 12 | Skein round 13 | torch fp32 eager / compile | torch tf32 eager / compile | torch bf16 eager / compile |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 41.5, 9.6 GB | 51.3, 9.6 GB | 64.4, 9.6 GB | 64.1, 9.6 GB | 159.4 | 161.5 | **176.6** (BF16 autocast, the default since round 14; 161.8 at 'high') | 395 / 369, 5.5 GB | 489 / 562, 4.5 GB | 768 / 992, 2.4 GB |
| ViT-B/16 | 38.5, 6.7 GB | 65.5, 6.3 GB | 111.4, 5.9 GB | 116.6, 5.9 GB | 119.2 | 156.4 | **214.7** (BF16 autocast, the default since round 14; 178.1 at 'high') | 139 / 150, 5.5 GB | 182 / 203, 5.5 GB | 363 / 428, 4.0 GB |

The first step of a model: Skein 1.2 to 10 s (the plan's compile and the upload); torch eager 0.7 to 29 s (cuDNN's autotune on the
vision models); torch.compile 9 to 107 s.

Round 11's vision rows were measured without the card's memory (runs/widen/r11/t/exp6.out); round 10's path gave ResNet-50 71.9 images/s
in the same session.

Where Skein stands after round 12:
- **ResNet-50**: 2.4 times slower than torch at Float32 (161.5 against 395 images/s), 3.0 times against torch's TF32 (481 in round 12's
  profile run), which is the precision Skein's products have there.
- **ViT-B**: faster than torch at Float32 (156.4 against 139), 1.16 times slower than torch's TF32 (181.8).

Where Skein stood after round 11: ResNet-50 2.5 times slower than torch at Float32 (159.4), ViT-B 1.17 times (119.2).

Where Skein stood after round 7:
- **Language model**: BF16 is 1.8 times slower than torch eager and 2.4 times slower than torch.compile. Float32 (0.233 s) is faster than
  torch eager at Float32 (0.319 s) and torch.compile (0.299 s).
- **LoRA**: 1.4 times slower than torch without checkpointing (10.1 GB of card memory against 9.3 GB), 2.9 times with.
- **SmolLM2 BF16 at 4096 tokens in one sequence** (B = 1, T = 4096, not in the table): 0.733 s with the attention's decomposition, 0.395 s
  fused, 0.369 s with the cross entropy kernels as well.

Where Skein stood after round 6:
- **Language model**: BF16 is 3.0 times slower than torch eager and 4.1 times slower than torch.compile. Float32 is still Skein's fastest
  setting here, 1.4 times slower than torch eager at Float32.
- **LoRA**: 3.4 times slower than torch with checkpointing, 3.7 times without (and 12.1 GB of card memory against torch's 9.3 GB).
- **ResNet-50**: 6.1 times slower than torch at Float32.
- **ViT-B**: 1.25 times slower than torch at Float32.

## Correctness alongside

The losses after 13 steps (the first, 2 warm-up, 10 timed) of the same data:

| | Skein round 5 | Skein round 6 | Skein round 7 | torch eager |
|---|---|---|---|---|
| SmolLM2 Float32 | 11.8066 (checkpointing off and on) | 11.8067 (off and on) | 11.8068 (off and on) | 11.8060 |
| SmolLM2 BF16 | 12.4119 (off and on) | 12.4109 off, 12.4084 on | 12.4111 off, 12.4106 on | 12.3671 |
| SmolLM2 FP16 | 11.9836 off, 12.2840 on | 12.2835 off, 12.2836 on | 12.2837 off, 12.2836 on | 11.8480 |
| LoRA BF16 | 12.3201 (on) | 12.3203 (off and on) | 12.3204 off, 12.3205 on | 12.3622 |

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

## Fixed in round 7

Each has a test that fails without it.

1. **The attention's backward as one fused kernel** (plugins/ggml/vision.cu, ggml-cuda). FlashAttention-2's backward, written from the
   paper: the tensor cores (m16n8k16, Float16 operands, Float32 sums), the probabilities never in memory. The forward's output is not an
   operand of attention_grad, so rowsum(dO∘O) is computed as sum P dP in the pass that finds each row's log-sum-exp. dy is scaled by a power
   of two per key head before it is rounded to Float16: a loss's dy (a mean over many tokens) would otherwise fall into Float16's subnormals.
   dk and dv are summed over a key head's query heads in registers. dq has its own pass instead of atomic sums, so every run gives the same
   bits. Causal or no mask, head dimensions 32 to 128; a mask operand or a softcap runs as the decomposition, which stays the reference
   (option `attention_grad_kernel=off`). SmolLM2 BF16 0.445 to 0.326 s a step at B 4, T 1024, and 0.733 to 0.395 s at B 1, T 4096; LoRA
   0.385 to 0.327 s. Test: tests/ggml/attention_grad_fused.phpt (against the reference and the decomposition, a dy of 1e-7, the same bits).
2. **rope and rope_grad of a batch** whose sequences share their positions ([T]): the plugin declined them for B > 1, so every batched
   training step ran each as a 14-operation decomposition. Test: tests/ggml/rope_batched.phpt.
3. **cross_entropy as the plugin's kernels** on ggml-cuda: a block a row reads the logits (Float32 or BFloat16) and the targets as they
   are. ggml's kernels take one-hot labels, which the graph built in five passes over the logits' size. 16-bit logits are claimed now (they
   ran as the decomposition). SmolLM2 BF16 0.326 to 0.300 s; LoRA 0.329 to 0.294 s and 11.1 to 10.1 GB. Option `cross_entropy_kernel=off`.
   Test: tests/ggml/cross_entropy_kernel.phpt.
4. **The project arrangement's estimate had no policy.** `placement_estimate()` planned a copy of the program whose policy fields were
   whatever the last plan made of it wrote, or nothing (fused kernels off). attention and attention_grad were then counted as their
   decompositions over [B, H, T, T] (a 4096-token attention gradient: 4.63 GB). This was the "decomposes" lines in the LoRA plan's
   SKEIN_PLACE_DEBUG output; the stage's own placement was right. `SKEIN_PLACE_DEBUG` now says why each step is decomposed. Test:
   tests/ggml/project_estimate_policy.phpt.
5. **A Trainer on one named device dropped its backend options** (`Trainer::target()`). Test: TrainerTest "Trainer on one device keeps its
   backend options".

## Where the time goes after round 11 (round 12's profiles)

nsys, `runs/widen/r12/prof/`, per step over the timed steps (`runs/widen/r12/tools/kern.py`); torch is torchvision's model in TF32 eager.

ResNet-50, N=32: Skein 0.211 s a step, 177.5 ms of kernels in 5,826 launches; torch 0.067 s, 65.8 ms in 690.

| | Skein ms | torch ms |
|---|---|---|
| products (convolutions) | 40.3 | about 32 |
| element-wise passes (adds and products 25.2, ReLU's select 12.1, scales 10.6, unary 8.5, aranges 4.5, scatters 3.1) | 65 | 12.6 |
| copies (17.0 ms of device-to-device memcpy in 486 calls, transposes 13.1, strided copies 9.0) | 39 | 4.9 (layout changes) |
| im2col, col2im, dy transposed (the staged convolutions) | 28 | none (implicit GEMM) |
| batch norm | 17.8 | 14.3 |

The step's graph (`SKEIN_GGML_TRACE`): each of the 161 AdamW updates made its own parameter vector (about 2,250 launches; one per step since
round 12), and the 483 copies of the weights and moments are about as many as the memcpys. The 3 x 3 max pool and the ReLUs are written
as slices, maxima and selects, with scatters in the backward pass: most of the transposes and strided copies. What is left, by size: an
implicit-GEMM convolution and its gradient (no staged columns), fused element-wise chains, a pooling operation.

ViT-B/16, N=32: Skein 0.271 s a step (before the erf kernel), 263.5 ms of kernels in 5,196 launches; torch 0.176 s, 173 ms in 722. Skein's
products (BFloat16 at 'medium') and attention took about 60 ms against torch's 129 (TF32 products, cutlass's attention); the rest was
element-wise work and copies, about 190 ms against 35: the products of activations 91 ms (1,604 launches), strided copies 34, unary 17,
scales 16, transposes 11. By bytes written (`SKEIN_GGML_TRACE`): erf's polynomial in GELU's gradient 24 GB of the step's (round 12: one
kernel, 0.265 to 0.205 s), products 11.5 GB, adds 6.0 GB, the permutes' copies 3.8 GB, the sums' transposes 2.9 GB. Next: layer norm's
gradient and GELU's as kernels of their own (each about ten passes now).

## Where the time goes after round 9

nsys, `runs/merge/train/prof/` (per step of the timed steps, the card idle otherwise; `runs/widen/r12/tools/kern.py`). SmolLM2 BF16, B 4, T 1024.
Kernel time a step: main 304 ms (0.301 s), after round 9 188 ms (0.191 s); torch.compile 132 ms (1,891 launches), eager 125 ms (3,850).

| | main 39c165d7 | round 9 | torch.compile |
|---|---|---|---|
| generated kernels (`skein_kernel`: 4 groups of 256 threads each) | 65 ms, 69 launches | 2.7 ms | the triton kernels, about 15 ms |
| copies and casts, contiguous (`cpy_scalar_contiguous`, `vis_to16`) | 69 ms, 2,565 | 33.5 ms, 1,299 | none of this size |
| strided copies (`cpy_scalar`) and transposes | 32 ms, 1,338 | 21 ms, 863 | 1 ms |
| element-wise passes (`k_bin_bcast` adds and products) | 18 ms, 554 | 17.8 ms, 541 | in the fused kernels |
| products (cuBLAS, `Kernel2`, the BFloat16 gemms) | about 62 ms | about 60 ms | about 62 ms |
| attention's backward (`vag_rows`, `vag_cols`) | 21 ms | 21 ms | 26 ms (fmha) |
| AdamW, rope, norms, cross entropy | about 21 ms | about 15 ms | about 15 ms |

What is left, in order: (1) 1,299 contiguous copies and 863 strided copies and transposes a step: the casts around the float32 norms and residuals (an
add, RMS norm, scale and casts that fusion declines, below), the permutes of q, k, v to heads and back (`permute > CONT`, 14 ms) and the
stacked gradients' concat (`concat > CPY`, `SET`, 10 ms); (2) 541 element-wise launches of ggml's own kernels, the groups fusion declines;
(3) the weights' gradients one product each, the attention's backward at 21 ms against fmha's 26 (nothing to gain).

Why fusion leaves the rest (`SKEIN_FUSE_DEBUG=1`, one step): 2 groups a layer are formed (and 7 more a step); about 210
are declined by the memory rule (its results held until the last reader of any: `add rms_norm` 58, `add cast reshape` 48, `mul cast` and
`cast mul` 60, `add cast add` 29, others 11) and 7 along concat's rows. Measured, not a lever as it stands: lifting the rule for the groups without
reductions fused them all and changed the step by 0.2 ms; lifting it for all groups made the step 0.386 s, because a group with a row
reduction takes its outermost dimension as its rows (a [4, 1024, 576] norm is 4 groups of 256 threads: 2.5 ms each, 58 of them). Rows over
the product of the leading dimensions are the next compiler change, with a rule for the memory of results read far apart.

## Fixed in round 9

1. **A fused kernel without reductions is spread over groups.** A generated kernel ran one group of 256 threads for each row, a row being its
   results' outermost dimension above 1: the backward's element-wise chains over [4, 1024, 576] were 4 groups, 0.76 to 1.36 ms each, two a
   layer (63 ms of the 304). With no reduction or scan the elements of a row are independent: the kernel takes a group for every 4,096
   elements of a row (the launch's `splits`; the same values bit for bit). 13.6k to 16.4k tokens/s. `SKEIN_FUSE_NO_SPLIT=1`: as before.
   Test: tests/ggml/fusion_split_rows.phpt (`backend_info` `gen_split`, the values against the reference).
2. **Products of BFloat16 values on their BFloat16 operands.** A BFloat16 step's products (its activations, the weights cast from their
   masters and the gradients are BFloat16 in the graph) were translated by widening both operands to Float32 (a copy of each, a transposing
   one for the weight), ggml's product rounding the activation back to BFloat16 inside, then a cast of the Float32 result: 663 casts to
   BFloat16, 393 to Float32 and 211 transposing copies a step, 62 ms. They are now `own_matmul`'s product of views on the operands as they
   are (a transposed view as it is), Float32 sums, the result written as BFloat16 by cuBLAS: 16.4k to 21.4k tokens/s. The sums run in
   another kernel than ggml's, so the loss trajectory moves in the fourth decimal (below). At matmul precision 'medium' and below;
   `SKEIN_GGML_NO_BF16_MATMUL=1`: as before. Test: tests/ggml/matmul_bf16.phpt (the contract of the matmul, the plan's `matmul_views`).
3. **`x - x` is computed.** Slang folds a float `x - x` to 0 (at every floating point mode), so `IsFinite` (`x - x == 0`) of a value a
   generated kernel computes said every value was finite: the Float16 step's loss scaler never skipped an overflowing step, and its weights
   were NaN from the second step (SKEIN_FUSE=0 trained). The generator writes `x - x` as an opaque intrinsic. The Float16 loss trajectory is
   now the one of SKEIN_FUSE=0, to the digit. Test: tests/ggml/fusion_isfinite.phpt.

| tokens/s (`runs/merge/train/t/`) | SmolLM2 BF16 | SmolLM2 BF16, checkpointed | LoRA | LoRA, checkpointed |
|---|---|---|---|---|
| main 39c165d7 (base.out) | 13,626 | 11,647 | 5,640 | 2,827 |
| fix 1 | 16,438 | | | |
| fixes 1, 2 | 21,399 | | | |
| round 9 (final.out) | 21,329 | 17,134 | 7,177 | 5,519 |
| torch eager / compile (base.out) | 23,782 / 32,895 | 14,644 / 27,657 | 9,271 / 10,413 | 7,171 / 8,238 |

Loss trajectories (SmolLM2 BF16, B 4, T 1024, steps 1 to 10; `runs/merge/train/traj.php`), main (`SKEIN_FUSE_NO_SPLIT=1`,
`SKEIN_GGML_NO_BF16_MATMUL=1`) and round 9:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| main | 12.7614 | 12.7553 | 12.7384 | 12.7329 | 12.6768 | 12.6610 | 12.6564 | 12.4978 | 12.4854 | 12.4806 |
| fix 1 | the same, to 6 decimals | | | | | | | | | |
| round 9 | 12.7606 | 12.7543 | 12.7388 | 12.7305 | 12.6762 | 12.6622 | 12.6556 | 12.4985 | 12.4863 | 12.4801 |

The round's largest difference is 2.4e-3 (step 4); torch eager and compile differ from each other by 1.1e-3 on the same data (12.3679,
12.3668 at step 13), so BFloat16 rounding of the sums accounts for it. Float16: 12.7602 four times (the scaler backing off), then 12.7212,
12.6356, 12.6049, 12.5900, 12.4010, 12.3773, 12.3619, 12.3029, 12.2834, equal to SKEIN_FUSE=0's.

## Fixed in round 13

1. **BF16 autocast of convolutions, an opt-in.** The `Trainer` computes a Float32 step at 'high' by default (accurate by default); at matmul
   precision 'medium' (settings `matmulPrecision: 'medium'`, or prefer 'speed' set by the user) a conv2d whose Float32 weight is a training step's (not a captured tensor) rounds the weight to BFloat16
   in the graph and stages its columns in BFloat16 with Float32 sums; conv2d_grad does the same for dy, x's columns and the weight, the
   columns' gradient in Float32. Both were Float32 columns and TF32 products. The weights and AdamW stay Float32 (master weights); no loss
   scaling (BFloat16 has Float32's range). The 16-bit staged convolution takes whole samples side by side with one batched product, as
   round 11's Float32 path. `SKEIN_GGML_NO_BF16_CONV=1`: as before. Convergence: skein-std FamiliesTest 'BF16 autocast' (the families'
   CNN, 30 AdamW steps against prefer 'accuracy'); numerics: tests/ggml/conv2d_bf16_medium.phpt (the BFloat16-rounded operands' result at
   'highest' within 1e-5 of the absolute sums).
2. **layer_norm_grad and gelu_grad**, named operations (the gradients of the decompositions are their definition): on ggml-cuda a warp a
   row for dx and banded column sums for the weight and bias, gelu's in one pass; elsewhere ggml's sums and broadcasts.
   `SKEIN_NO_NORM_GELU_GRAD=1`: the decompositions' gradients. Test: tests/ggml/layer_norm_gelu_grad.phpt.
3. Matmul's 'medium' contract is now (2^-7 + 2^-16 + K 2^-24) S, both operands rounded to BFloat16 (it said 2^-8 + 2^-17, one operand's
   rounding; conv2d_grad at 'medium' measured up to 4.5e-3 S).

| images/s (`runs/widen/r13/t/exp1.out`, `exp2.out`) | ResNet-50 | ViT-B/16 |
|---|---|---|
| round 13 | 176.6 (again 176.4, 176.2) | 214.7 |
| no BF16 convolutions | 161.8 (again 161.5) | 216.4 |
| no layer_norm_grad / gelu_grad | 176.7 | 156.3 |
| the tip: Trainer default 'high' / opt-in 'medium' | 161.5 / 176.8 | 178.1 / 217.5 |

## Fixed in round 12

1. **erf on ggml-cuda** as one kernel (CUDA's erff, within the 2e-7 of `tests/ggml/primitives.phpt`); the polynomial was about ten passes and
   two full-size constants. `SKEIN_GGML_NO_OWN_ERF=1` turns it off.
2. **AdamW's parameter vector** once per step and hyperparameters, not per update. `SKEIN_GGML_NO_ADAMW_SHARE=1` turns it off.

| images/s (back to back, `runs/widen/r12/t/exp2.out`) | ResNet-50 | ViT-B/16 |
|---|---|---|
| round 12 | 161.5 (again 160.3) | 156.4 (again 156.7) |
| no AdamW sharing | 158.8 | 154.1 |
| no own erf | 161.2 | 120.2 |
| neither (round 11) | 158.7 | 119.3 |

## Fixed in round 11

ResNet-50, batch 32, Float32 (TF32 products), 0.445 to 0.201 s a step. Each change had a switch that turned it off (most were removed in
cleanup round 1, 2026-12-25; the rows are the measurements as taken); back to back in one session (`runs/widen/r11/t/exp6.out`):

| | images/s |
|---|---|
| round 11 | 159.4 (again: 158.4) |
| `SKEIN_GGML_NO_CONST_SHARE=1` (small constants made once per graph) | 158.2 |
| `SKEIN_GGML_NO_F32_CONV=1` (the plugin's staged Float32 conv2d) | 155.3 |
| `SKEIN_NO_BATCH_NORM_OP=1` (batch_norm and its gradient as named operations) | 111.5 |
| `SKEIN_NO_CONV2D_GRAD=1` (conv2d_grad as a named operation) | 90.9 |
| all four off (round 10's path) | 71.9 |

1. **conv2d_grad** (dy, x, w -> dx, dw): grad() writes it for a conv2d. Before, the gradient was the decomposition's, whose strided slices,
   scatters into zeros and constants were most of the step's 1037 element copies and 1123 aranges. On ggml-cuda the plugin's kernels
   (im2col of x, dw and the columns' gradient as two products, col2im as a gather: deterministic); on ggml-cpu im2col, products and
   IM2COL_BACK. Option `conv2d_grad_kernel=off`. Tests: tests/ggml/conv2d_grad.phpt, grad.inc's conv2d case.
2. **batch_norm, batch_norm_grad**: the statistics per channel from partial sums in Float64, y in one pass, dx in one pass; skein-std's
   BatchNorm uses them in training. Option `batch_norm_kernel=off`. Test: tests/ggml/batch_norm.phpt.
3. **A Float32 conv2d on ggml-cuda** runs the plugin's staged kernel (cuBLAS over whole samples' columns), with no transposed copy of the
   output.
4. **AdamW in place**: ggml's optimizer step updates copies of the weights and moments. Where a result's destination is that input, the
   copy is bound to the input's memory, and the graph's memory is laid out again without it. On a step of one 1024 × 1024 weight the graph
   memory went from 4.1 weights to 1.5 on ggml-cuda and 2.1 on ggml-cpu, with the same values (tests/ggml/adamw_in_place_memory.phpt).
   Qwen3-0.6B's step had held 9 GB of new weights and moments there. `SKEIN_GGML_NO_COPY_IN_PLACE=1` turns it off.

Profile of the round-11 step (nsys, before the constants change: 211 ms of kernels a step): transposes 15 ms (290 launches), select
14 ms, scale 13 ms (1071 launches), adds and subtracts 25 ms, col2im 12 ms, im2col 11 ms, products about 35 ms, aranges 5.8 ms (670
launches).

## Fixed in round 8

1. **LoRA with checkpointing ran its attention as the decomposition** (0.842 s against 0.309 s without): a checkpointed model is a scan,
   which ggml has no loop for, so the placed stage unrolls it and decomposes in turn what the body brings that ggml does not claim. The
   bound made for that had no policy (fused kernels off), and the plugin claims attention and attention_grad only with fused kernels: 16
   layers' attention forward, recomputation and backward ran over [B, H, T, T] (nsys: no flash_attn_ext, no vag_*, but 176 exp, 224 div,
   99 abs and 48 argmax launches a step). The bound now gets the stage's policy: **0.842 -> 0.361 s** (losses unchanged, 12.3204).
   tests/ggml/scan_checkpoint_kernels.phpt; placement()'s `ran` lists what a decomposition brought and how it ran.
2. **The activation estimate of the LoRA step** (13.5 GB against about 7 GB held): the margin for weight-sized values (five times the
   largest) took the logits [4, 512, 128256] for the frozen embedding [128256, 2048] by element count (B T = hidden). A weight's count now
   counts in as many dimensions other than 1: **8.25 GB** estimated (3.98 GB with checkpointing, 3.7 GB held).
   tests/ggml/estimate_param_sized.phpt.

The memory gate (runs/r67/memory.sh) has two rows that fail on main as well: SmolLM2 with checkpointing at 4096 tokens holds 7.45 GB
against 6.59 GB estimated (round 100: 9.18 GB estimated, when its scan's attention and cross entropy were counted as decompositions), and
Qwen3-0.6B with checkpointing at 2048 tokens is killed at the 40 GB host cap. Open.

## Where the time goes after round 7

nsys, `runs/widen/r7/prof/f-*` (per step: the trace's 7 steps divided by 7).

SmolLM2 BF16, B 4, T 1024, 0.297 s a step, 294 ms of kernels:
1. **Element-wise passes in Float32**: multiplies 36 ms (1,024 launches), adds 12 ms; the backward pieces of the norms and SwiGLU.
2. **Copies and casts**: 34 ms of Float32 and 31 ms of BFloat16 contiguous copies, 15 ms of single-value casts, 16 ms of `concat` (the
   stacked weights' gradients), 14 ms of transposes. Fusing the element-wise chains is the general lever, as after round 6.
3. **Products**: about 52 ms in BF16.
4. **The attention's backward**: 13.4 ms (dk, dv) and 5.7 ms (the statistics, dq); with the decomposition the step took 0.119 s more.
5. **The vocabulary-sized work left**: the cross entropy kernels 4.1 ms (forward 1.0, gradient 3.1: two reads and a write of the
   4096 × 49152 Float32 logits, at the card's bandwidth), the LM head's three products, and the logits' casts to and from Float32. The
   one-hot labels are gone.

LoRA on Llama 3.2 1B (0.309 s): the products are 161 ms of 295 (the frozen weights' forward and the activations' gradients in BF16;
the 128256-wide head 17.6 ms once a step), copies and casts about 55 ms, the cross entropy 5.5 ms. With checkpointing it is 0.842 s: the
recomputation costs more than the step without; not looked into this round.

Open:
- **BF16 autocast for Expressions** (the vision models compute in their Parameters' dtype).
- **ResNet-50**: the strided convolutions' gradient copies; batch norm's broadcast passes.
- **The activation estimate**: 13.6 GB on the LoRA step against about 7 GB held (fixed in round 8: 8.25 GB).

## Where the time went after round 6, and what was not fixed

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
